##########################################################################################
# tests/test_filter_memory.py
##########################################################################################
"""Tests of the memory limit on windowed filters and the cost model enforcing it."""

import threading
import tracemalloc
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import psiops
from psiops import _filter
from psiops._filter import (
    _apply_op_as_filter_estimate,
    _apply_op_as_filter_info,
    _CostModel,
    _largest,
    _use_shortcuts,
)
from psiops.maximum import _MAXIMUM_FILTER_COST

UNLIMITED = 2**62

FILTERS = [psiops.maximum_filter, psiops.mean_filter, psiops.median_filter,
           psiops.minimum_filter, psiops.stdev_filter, psiops.variance_filter]

##########################################################################################
# Settings API
##########################################################################################

def test_default_limit_is_half_available(monkeypatch: pytest.MonkeyPatch) -> None:

    class FakeMemory:
        available = 1000

    monkeypatch.setattr(_filter.psutil, 'virtual_memory', lambda: FakeMemory())
    psiops.set_memory_limit(None)
    assert psiops.get_memory_limit() == 500


def test_set_memory_limit() -> None:

    psiops.set_memory_limit(12345)
    assert psiops.get_memory_limit() == 12345

    psiops.set_memory_limit(np.int64(678))      # type: ignore[arg-type]
    assert psiops.get_memory_limit() == 678

    # Values above the system memory are honored, not capped
    psiops.set_memory_limit(2**60)
    assert psiops.get_memory_limit() == 2**60


def test_memory_limit_context() -> None:

    psiops.set_memory_limit(1000)
    with psiops.memory_limit(2000):
        assert psiops.get_memory_limit() == 2000
        with psiops.memory_limit(3000):
            assert psiops.get_memory_limit() == 3000
        assert psiops.get_memory_limit() == 2000
    assert psiops.get_memory_limit() == 1000


def test_memory_limit_context_restored_on_error() -> None:

    psiops.set_memory_limit(1000)
    with pytest.raises(KeyError), psiops.memory_limit(2000):
        raise KeyError
    assert psiops.get_memory_limit() == 1000


def test_memory_limit_context_is_thread_local() -> None:

    psiops.set_memory_limit(1000)
    seen: list[int] = []

    with psiops.memory_limit(2000):
        thread = threading.Thread(target=lambda: seen.append(psiops.get_memory_limit()))
        thread.start()
        thread.join()
        assert psiops.get_memory_limit() == 2000

    # The other thread sees the process-wide setting, not this thread's override
    assert seen == [1000]


@pytest.mark.parametrize('nbytes', [1.5, '100', True])
def test_memory_limit_type_errors(nbytes: Any) -> None:

    with pytest.raises(TypeError, match='memory limit must be an integer or None'):
        psiops.set_memory_limit(nbytes)
    with (pytest.raises(TypeError, match='memory limit must be an integer or None'),
          psiops.memory_limit(nbytes)):
        pass


@pytest.mark.parametrize('nbytes', [0, -1])
def test_memory_limit_value_errors(nbytes: int) -> None:

    with pytest.raises(ValueError, match='memory limit must be positive'):
        psiops.set_memory_limit(nbytes)
    with pytest.raises(ValueError, match='memory limit must be positive'):
        psiops.mean_filter(np.ones((5, 5)), 3, mask=np.zeros((5, 5), bool),
                           max_bytes=nbytes)


def test_on_exceed_value_error() -> None:

    with pytest.raises(ValueError, match="unrecognized value for on_exceed: 'ignore'"):
        psiops.set_memory_limit(1000, on_exceed='ignore')

##########################################################################################
# Precedence
##########################################################################################

def test_max_bytes_overrides_context() -> None:

    rng = np.random.default_rng(1)
    image = rng.random((60, 60))
    mask = rng.random((60, 60)) < 0.1

    psiops.median_filter(image, 7, mask=mask, max_bytes=UNLIMITED)
    full = _apply_op_as_filter_estimate()

    # The context limit forces tiling...
    with psiops.memory_limit(full // 4):
        psiops.median_filter(image, 7, mask=mask)
        assert _apply_op_as_filter_info()[1] > 1

        # ...unless the call says otherwise
        psiops.median_filter(image, 7, mask=mask, max_bytes=UNLIMITED)
        assert _apply_op_as_filter_info() == (1, 1)

    # The process-wide setting applies outside any context
    psiops.set_memory_limit(full // 4)
    psiops.median_filter(image, 7, mask=mask)
    assert _apply_op_as_filter_info()[1] > 1

##########################################################################################
# Peak memory stays within the limit
##########################################################################################

def _peak(func: Callable[..., Any], *args: Any, **kwargs: Any) -> tuple[Any, int]:
    """The result of a call and the peak bytes it allocated."""

    tracemalloc.start()
    try:
        result = func(*args, **kwargs)
        return (result, tracemalloc.get_traced_memory()[1])
    finally:
        tracemalloc.stop()


def _first(result: Any) -> np.ndarray:
    return np.asarray(result if isinstance(result, np.ndarray) else result[0])


@pytest.mark.parametrize('func', FILTERS, ids=lambda f: f.__name__)
@pytest.mark.parametrize('aux', ['none', 'mask', 'weights'])
@pytest.mark.parametrize('dtype', ['float64', 'float32', 'int16'])
def test_peak_within_limit(func: Callable[..., Any], aux: str, dtype: str) -> None:

    _use_shortcuts(False)
    rng = np.random.default_rng(2)
    image = (rng.random((2, 80, 90)) * 100).astype(dtype)
    mask = rng.random((80, 90)) < 0.1
    kwargs: dict[str, Any] = {}
    if aux == 'mask':
        kwargs['mask'] = mask
    elif aux == 'weights':
        kwargs['weights'] = rng.random((80, 90)) * ~mask

    footprint = psiops.circle(5.5)
    (reference, peak) = _peak(func, image, footprint, max_bytes=UNLIMITED, **kwargs)
    full = _apply_op_as_filter_estimate()
    assert peak <= full

    # Layer groups, row bands, and rectangular tiles
    for fraction in (0.6, 0.3, 0.1, 0.04):
        limit = int(full * fraction)
        (result, peak) = _peak(func, image, footprint, max_bytes=limit, **kwargs)
        assert peak <= limit
        assert _apply_op_as_filter_estimate() <= limit
        assert np.allclose(_first(result), _first(reference), equal_nan=True)


def test_row_bands_not_limited_to_footprint_height() -> None:

    # The previous implementation always used bands as tall as the footprint once a single
    # layer did not fit; bands are now as tall as the limit allows. (A median filter is
    # used because a mean filter with a rectangular footprint uses box sums instead.)
    rng = np.random.default_rng(3)
    image = rng.random((200, 200))
    mask = rng.random((200, 200)) < 0.1

    psiops.median_filter(image, 3, mask=mask, max_bytes=UNLIMITED)
    full = _apply_op_as_filter_estimate()

    psiops.median_filter(image, 3, mask=mask, max_bytes=full // 4)
    (layers, tiles) = _apply_op_as_filter_info()
    assert layers == 1
    assert 4 < tiles <= 20              # far fewer than 200/3


def test_reshape_copy_is_counted() -> None:

    # Weights that broadcast along one leading axis but not another cannot be reshaped to
    # 3-D without a copy; that copy counts against the limit.
    rng = np.random.default_rng(4)
    image = rng.random((3, 2, 40, 40))
    weights = rng.random((3, 1, 40, 40))

    psiops.median_filter(image, 5, weights=weights, max_bytes=UNLIMITED)
    full = _apply_op_as_filter_estimate()
    reference = psiops.median_filter(image, 5, weights=weights, returns='i')

    result = psiops.median_filter(image, 5, weights=weights, returns='i',
                                max_bytes=full // 2)
    copy_bytes = 3 * 2 * 40 * 40 * weights.itemsize
    assert _apply_op_as_filter_estimate() >= copy_bytes
    assert np.allclose(result, reference)

##########################################################################################
# Rectangular tiles and limits that cannot be met
##########################################################################################

def _minimum_bytes(image: np.ndarray, size: int) -> tuple[int, int]:
    """The reserve and the cost of a 1x1-output tile for maximum_filter with a mask."""

    footprint = np.ones((size, size), bool)
    model = _CostModel(_MAXIMUM_FILTER_COST, image, footprint, None)
    return (model.reserve(image.size), model.block(1, size, size))


def test_rectangular_tiles() -> None:

    _use_shortcuts(False)
    rng = np.random.default_rng(5)
    image = rng.random((12, 600))
    mask = rng.random((12, 600)) < 0.1
    reference = psiops.maximum_filter(image, 5, mask=mask, returns='i')

    # Room for roughly a 4x4-output tile, far less than one full-width row
    (reserve, unit) = _minimum_bytes(image, 5)
    limit = reserve + 4 * unit
    result = psiops.maximum_filter(image, 5, mask=mask, returns='i', max_bytes=limit)
    (layers, tiles) = _apply_op_as_filter_info()
    assert layers == 1
    assert tiles > 600 // 5             # columns were split
    assert _apply_op_as_filter_estimate() <= limit
    assert np.array_equal(result, reference)


def test_limit_too_small_raises() -> None:

    _use_shortcuts(False)
    rng = np.random.default_rng(6)
    image = rng.random((20, 20))
    mask = rng.random((20, 20)) < 0.1
    (reserve, unit) = _minimum_bytes(image, 5)

    with pytest.raises(MemoryError, match='filter requires at least'):
        psiops.maximum_filter(image, 5, mask=mask, max_bytes=reserve + unit - 1)

    with (pytest.raises(MemoryError, match=r'see psiops\.set_memory_limit'),
          psiops.memory_limit(100)):
        psiops.median_filter(image, 5, mask=mask)

    # One 1x1-output tile is the smallest unit of work
    psiops.maximum_filter(image, 5, mask=mask, max_bytes=reserve + unit)
    assert _apply_op_as_filter_info() == (1, 400)


def test_limit_too_small_warns() -> None:

    rng = np.random.default_rng(7)
    image = rng.random((20, 20))
    mask = rng.random((20, 20)) < 0.1
    reference = psiops.median_filter(image, 5, mask=mask, returns='i')

    with (psiops.memory_limit(100, on_exceed='warn'),
          pytest.warns(RuntimeWarning, match='proceeding one row at a time')):
        result = psiops.median_filter(image, 5, mask=mask, returns='i')

    assert _apply_op_as_filter_info() == (1, 20)
    assert np.array_equal(result, reference)

    # The policy carries over to a per-call max_bytes
    psiops.set_memory_limit(None, on_exceed='warn')
    with pytest.warns(RuntimeWarning, match='proceeding one row at a time'):
        psiops.median_filter(image, 5, mask=mask, max_bytes=100)

##########################################################################################
# Helpers
##########################################################################################

def test_largest() -> None:

    assert _largest(10, lambda n: n <= 7) == 7
    assert _largest(10, lambda n: True) == 10
    assert _largest(10, lambda n: False) == 0
    assert _largest(0, lambda n: True) == 0

##########################################################################################
