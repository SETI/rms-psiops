##########################################################################################
# tests/test_box_filter.py
##########################################################################################
"""Tests of the box-sum implementation of mean, variance, and stdev filters.

With a rectangular footprint and shortcuts enabled, these filters use box sums, which need
memory proportional to the image size rather than to the image size times the footprint
size. With shortcuts disabled, they use the general windowed implementation, which serves
as the reference here.
"""

import itertools
import tracemalloc
import zlib
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

import psiops
from psiops._filter import (
    _apply_op_as_filter_estimate,
    _apply_op_as_filter_info,
    _apply_op_as_filter_used_box,
    _box_sum,
    _CostModel,
    _use_shortcuts,
)
from psiops.mean import _MEAN_BOX_COST
from psiops.stdev import _STDEV_BOX_COST
from psiops.variance import _VARIANCE_BOX_COST

UNLIMITED = 2**62
BOX_FILTERS = [psiops.mean_filter, psiops.variance_filter, psiops.stdev_filter]


def _both(func: Callable[..., Any], image: np.ndarray, footprint: Any,
          **kwargs: Any) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """The results of the box-sum and windowed paths, each as a list of arrays."""

    _use_shortcuts(True)
    box = func(image, footprint, **kwargs)
    assert _apply_op_as_filter_used_box()

    _use_shortcuts(False)
    windowed = func(image, footprint, **kwargs)
    assert not _apply_op_as_filter_used_box()

    _use_shortcuts(True)
    return (_as_list(box), _as_list(windowed))


def _as_list(result: Any) -> list[np.ndarray]:
    if isinstance(result, np.ndarray):
        return [result]
    return [np.asarray(x) for x in result]

##########################################################################################
# Path selection
##########################################################################################

@pytest.mark.parametrize('func', BOX_FILTERS, ids=lambda f: f.__name__)
@pytest.mark.parametrize('footprint', [3, (2, 5), np.ones((3, 4)), [[1, 1], [1, 1]]],
                         ids=['int', 'tuple', 'ones', 'list'])
def test_box_used_for_rectangles(func: Callable[..., Any], footprint: Any) -> None:

    image = np.random.default_rng(1).random((10, 12))
    func(image, footprint)
    assert _apply_op_as_filter_used_box()


@pytest.mark.parametrize('func', BOX_FILTERS, ids=lambda f: f.__name__)
def test_box_not_used_otherwise(func: Callable[..., Any]) -> None:

    image = np.random.default_rng(2).random((10, 12))

    func(image, psiops.circle(2.5))
    assert not _apply_op_as_filter_used_box()

    _use_shortcuts(False)
    func(image, 3)
    assert not _apply_op_as_filter_used_box()


def test_box_not_used_by_other_filters() -> None:

    image = np.random.default_rng(3).random((10, 12))
    mask = image < 0.2
    for func in (psiops.median_filter, psiops.maximum_filter, psiops.minimum_filter):
        func(image, 3, mask=mask)
        assert not _apply_op_as_filter_used_box()

##########################################################################################
# Agreement with the windowed implementation
##########################################################################################

def _inputs(aux: str, shape: tuple[int, ...],
            dtype: str = 'float64') -> tuple[np.ndarray, dict[str, Any]]:
    rng = np.random.default_rng(zlib.crc32(repr((aux, shape, dtype)).encode()))
    image = (rng.random(shape) * 100 + 1000).astype(dtype)
    mask = rng.random(shape[-2:]) < 0.3
    kwargs: dict[str, Any] = {}
    if aux == 'mask':
        kwargs['mask'] = mask
    elif aux == 'weights':
        kwargs['weights'] = (rng.random(shape[-2:]) + 0.5) * ~mask
    elif aux == 'nans':
        image[..., mask] = np.nan
        kwargs['nans'] = True
    return (image, kwargs)


@pytest.mark.parametrize(('func', 'options'),
                         [(psiops.mean_filter, {})]
                         + [(psiops.variance_filter, {'vartype': v})
                            for v in ('reliability', 'biased', 'unbiased', 'frequency')]
                         + [(psiops.stdev_filter, {'stdtype': 'reliability'})],
                         ids=['mean', 'var-rel', 'var-biased', 'var-unbiased',
                              'var-freq', 'stdev'])
@pytest.mark.parametrize('aux', ['none', 'mask', 'weights', 'nans'])
@pytest.mark.parametrize('shape', [(23, 31), (2, 3, 17, 19)])
@pytest.mark.parametrize('footprint', [1, 3, (4, 7), (6, 2), (1, 5), (40, 40)])
def test_box_matches_windowed(func: Callable[..., Any], options: dict[str, Any],
                              aux: str, shape: tuple[int, ...], footprint: Any) -> None:

    (image, kwargs) = _inputs(aux, shape)
    (box, windowed) = _both(func, image, footprint, returns='imw', **kwargs,
                            **options)

    (b_image, b_mask, b_weights) = box
    (w_image, w_mask, w_weights) = windowed

    # In the windowed path, the "reliability" estimate for a window with one unmasked,
    # weighted pixel is masked or not depending on rounding; the box path masks it.
    if 'weights' in kwargs and 'reliability' in options.values():
        counts = psiops.mean_filter(image, footprint, mask=kwargs['weights'] == 0,
                                    returns='iw')[1]
        assert np.all(b_mask[..., counts == 1])
        w_mask[..., counts == 1] = True

    assert np.array_equal(b_mask, w_mask)
    assert b_weights.dtype == w_weights.dtype
    assert b_image.dtype == w_image.dtype
    valid = ~w_mask
    assert np.allclose(b_image[valid], w_image[valid], rtol=1e-9, atol=1e-9)
    assert np.allclose(b_weights[valid], w_weights[valid], rtol=1e-12)


@pytest.mark.parametrize('func', BOX_FILTERS, ids=lambda f: f.__name__)
@pytest.mark.parametrize(('dtype', 'wdtype'),
                         list(itertools.product(['float64', 'float32', 'int16', 'uint8'],
                                                [None, 'float64', 'float32'])))
def test_box_dtypes(func: Callable[..., Any], dtype: str, wdtype: str | None) -> None:

    # The dtypes match those of the windowed path with shortcuts enabled, which is what a
    # non-rectangular footprint would produce
    rng = np.random.default_rng(4)
    image = (rng.random((12, 13)) * 100).astype(dtype)
    work = np.dtype(dtype) if dtype.startswith('float') else np.dtype('float64')
    kwargs: dict[str, Any] = {'returns': 'iw'}
    if wdtype is not None:
        kwargs['weights'] = (rng.random((12, 13)) + 0.5).astype(wdtype)

    (box_image, box_weights) = func(image, (3, 3), **kwargs)
    (ref_image, ref_weights) = func(image, psiops.circle(1.5), **kwargs)
    assert box_image.dtype == ref_image.dtype
    assert box_weights.dtype == ref_weights.dtype

    if wdtype is None:
        expected = np.float64 if func is psiops.mean_filter else work
        assert box_image.dtype == expected
        assert box_weights.dtype == np.int64
    else:
        assert box_image.dtype == np.result_type(work, wdtype)
        assert box_weights.dtype == wdtype


def test_box_variance_precision_with_large_offset() -> None:

    # Box-sum variances are differences of sums; subtracting the layer mean first keeps
    # them accurate even for a large constant offset.
    rng = np.random.default_rng(5)
    image = 1e8 + rng.normal(size=(2, 60, 60))
    image[1] += 1e4 * np.arange(60) / 60     # a gradient across the layer
    mask = rng.random((60, 60)) < 0.2
    (box, windowed) = _both(psiops.variance_filter, image, (5, 5), mask=mask,
                            returns='i')
    assert np.allclose(box[0], windowed[0], rtol=1e-6)


def test_box_single_pixel_windows() -> None:

    # A window containing one unmasked pixel has zero variance, or is masked when the
    # estimate is undefined, regardless of rounding of its weight.
    rng = np.random.default_rng(6)
    image = rng.random((20, 20)) * 1000
    weights = rng.random((20, 20)) + 0.01

    (var, new_weights) = psiops.variance_filter(image, 1, weights=weights,
                                                vartype='biased')
    assert np.all(var == 0)
    assert np.allclose(new_weights, weights)

    (var, new_weights) = psiops.variance_filter(image, 1, weights=weights,
                                                vartype='reliability')
    assert np.all(new_weights == 0)

##########################################################################################
# Non-finite values
##########################################################################################

@pytest.mark.parametrize('func', BOX_FILTERS, ids=lambda f: f.__name__)
@pytest.mark.parametrize('bad', [np.nan, np.inf])
def test_box_unmasked_nonfinite_stays_local(func: Callable[..., Any],
                                            bad: float) -> None:

    rng = np.random.default_rng(7)
    image = rng.random((15, 15))
    image[7, 7] = bad
    mask = rng.random((15, 15)) < 0.1
    mask[7, 7] = False

    (box, windowed) = _both(func, image, 3, mask=mask, returns='im')
    affected = np.zeros((15, 15), bool)
    affected[6:9, 6:9] = True
    assert not np.any(np.isfinite(box[0][affected]))
    assert np.array_equal(np.isnan(box[0]), np.isnan(windowed[0]))
    assert np.all(np.isfinite(box[0][~affected]))
    assert np.allclose(box[0][~affected], windowed[0][~affected])


@pytest.mark.parametrize('func', BOX_FILTERS, ids=lambda f: f.__name__)
def test_box_masked_nonfinite_ignored(func: Callable[..., Any]) -> None:

    rng = np.random.default_rng(8)
    image = rng.random((15, 15))
    mask = rng.random((15, 15)) < 0.1
    image[mask] = np.inf
    image[0, 0] = np.nan
    mask[0, 0] = True

    result = func(image, 3, mask=mask, returns='i')
    assert np.all(np.isfinite(result))

##########################################################################################
# Errors
##########################################################################################

def test_box_bad_vartype() -> None:

    image = np.ones((5, 5))
    with pytest.raises(ValueError, match="unrecognized value for vartype: 'bogus'"):
        psiops.variance_filter(image, 3, vartype='bogus')

##########################################################################################
# Memory
##########################################################################################

def _peak(func: Callable[..., Any], *args: Any, **kwargs: Any) -> tuple[Any, int]:
    tracemalloc.start()
    try:
        result = func(*args, **kwargs)
        return (result, tracemalloc.get_traced_memory()[1])
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize('func', BOX_FILTERS, ids=lambda f: f.__name__)
def test_box_memory_independent_of_footprint(func: Callable[..., Any]) -> None:

    rng = np.random.default_rng(9)
    image = rng.random((100, 100))
    mask = rng.random((100, 100)) < 0.1

    (_, small) = _peak(func, image, 3, mask=mask, max_bytes=UNLIMITED)
    (_, large) = _peak(func, image, 31, mask=mask, max_bytes=UNLIMITED)
    assert large < 1.2 * small

    # The windowed path would need about 1000 times the image size for this footprint
    assert large < 100 * image.nbytes


@pytest.mark.parametrize('func', BOX_FILTERS, ids=lambda f: f.__name__)
@pytest.mark.parametrize('aux', ['none', 'mask', 'weights'])
@pytest.mark.parametrize('dtype', ['float64', 'int16'])
def test_box_tiled_within_limit(func: Callable[..., Any], aux: str, dtype: str) -> None:

    (image, kwargs) = _inputs(aux, (2, 120, 100), dtype)
    func(image, (7, 5), max_bytes=UNLIMITED, **kwargs)
    full = _apply_op_as_filter_estimate()
    reference = func(image, (7, 5), returns='i', **kwargs)

    # Room for at most a few tiny tiles beyond the reserve, which is the most demanding
    # case for the model of what stays allocated between blocks
    box_cost = {psiops.mean_filter: _MEAN_BOX_COST, psiops.variance_filter:
                _VARIANCE_BOX_COST, psiops.stdev_filter: _STDEV_BOX_COST}[func]
    work = image.astype(np.float64)        # the image is converted before filtering
    model = _CostModel(box_cost, work, np.ones((7, 5), bool), kwargs.get('weights'))
    tightest = model.reserve(image.size) + 3 * model.block(1, 7, 5)

    for limit in (int(full * 0.7), int(full * 0.5), tightest):
        (result, peak) = _peak(func, image, (7, 5), returns='i', max_bytes=limit,
                               **kwargs)
        assert _apply_op_as_filter_used_box()
        assert _apply_op_as_filter_info() != (1, 1)
        assert peak <= limit
        assert np.allclose(result, reference, rtol=1e-9)

##########################################################################################
# _box_sum
##########################################################################################

def test_box_sum() -> None:

    rng = np.random.default_rng(10)
    array = rng.random((2, 9, 11))

    # A 1x1 window returns a copy, never the input itself
    result = _box_sum(array, (1, 1))
    assert result is not array
    assert np.array_equal(result, array)

    # Window alignment matches _image_to_4d: rows i - fshape[0]//2 and up
    for fshape in [(3, 3), (2, 4), (5, 1)]:
        expected = np.zeros_like(array)
        padded = np.zeros((2, 9 + fshape[0] - 1, 11 + fshape[1] - 1))
        (i0, j0) = (fshape[0] // 2, fshape[1] // 2)
        padded[:, i0:i0 + 9, j0:j0 + 11] = array
        for i in range(fshape[0]):
            for j in range(fshape[1]):
                expected += padded[:, i:i + 9, j:j + 11]
        assert np.allclose(_box_sum(array, fshape), expected)

##########################################################################################
