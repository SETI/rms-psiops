#!/usr/bin/env python
##########################################################################################
# scripts/calibrate_filter_costs.py
##########################################################################################
"""Fit the `_FilterCost` memory model of each windowed filter to measured peak memory.

Run this after changing a filter operation in a way that may alter its memory use, then
paste the printed coefficients into the corresponding module. Filters with a box-sum
implementation for rectangular footprints (mean, variance, stdev) get a second model,
`_<NAME>_BOX_COST`, fitted to that path alone. For each model, it measures
the peak memory of a whole call with `tracemalloc` over a range of dtypes, footprints, and
mask/weight/return options, and solves a linear program for the coefficients that bound
every measurement from above while minimizing the total overestimate.

Usage:
    python scripts/calibrate_filter_costs.py
"""

import importlib
import itertools
import math
import tracemalloc
from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.optimize import linprog

import psiops
from psiops._filter import (
    _COST_MARGIN,
    _apply_op_as_filter_estimate,
    _apply_op_as_filter_info,
    _apply_op_as_filter_used_box,
    _CostModel,
    _FilterCost,
    _use_shortcuts,
)

FILTERS: dict[str, tuple[Callable[..., Any], bool]] = {
    # name: (function, whether the image is converted to float64)
    'mean': (psiops.mean_filter, True),
    'median': (psiops.median_filter, True),
    'variance': (psiops.variance_filter, True),
    'stdev': (psiops.stdev_filter, True),
    'maximum': (psiops.maximum_filter, False),
    'minimum': (psiops.minimum_filter, False),
}

SIZE = 96
SHAPES = [(SIZE, SIZE), (2, SIZE, SIZE // 2)]
DTYPES = ['float64', 'float32', 'int64', 'int16', 'uint8', 'bool']
AUX = ['none', 'mask', 'nans', 'w64', 'w32']
RETURNS = [None, 'i', 'imw']
FOOTPRINTS = [np.ones((1, 1), bool), np.ones((3, 3), bool), np.ones((9, 9), bool),
              np.ones((7, 1), bool), np.ones((1, 7), bool), psiops.circle(4.5)]
BOX_FOOTPRINTS = [np.ones((1, 1), bool), np.ones((3, 3), bool), np.ones((9, 9), bool),
                  np.ones((7, 1), bool), np.ones((1, 7), bool), np.ones((25, 25), bool)]
BOX_FILTERS = {'mean', 'variance', 'stdev'}
UNLIMITED = 2**62


def _measure(func: Callable[..., Any], image: np.ndarray, footprint: np.ndarray,
             kwargs: dict[str, Any]) -> int:
    """Peak bytes allocated during one call."""

    tracemalloc.start()
    try:
        func(image, footprint, max_bytes=UNLIMITED, **kwargs)
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def calibrate(name: str, box: bool = False) -> tuple[list[float], float, float]:
    """Fit the coefficients of one filter.

    Parameters:
        name: The name of the filter.
        box: True to fit the box-sum path, used with rectangular footprints when shortcuts
            are enabled; False to fit the windowed path.

    Returns:
        A tuple (coefficients, worst overestimate ratio, mean overestimate ratio).
    """

    (func, floats) = FILTERS[name]
    rng = np.random.default_rng(0)
    rows = []
    peaks = []
    for (shape, dtype, aux, returns, shortcuts,
         footprint) in itertools.product(SHAPES, DTYPES, AUX, RETURNS,
                                         [True] if box else [True, False],
                                         BOX_FOOTPRINTS if box else FOOTPRINTS):
        if aux == 'none' and shortcuts and not box:     # the scipy path; not modeled
            continue
        uses_box = name in BOX_FILTERS and shortcuts and bool(footprint.all())
        if uses_box != box:
            continue

        image = (rng.random(shape) * 100).astype(dtype)
        mask = rng.random(shape) < 0.1
        kwargs: dict[str, Any] = {'returns': returns}
        if aux == 'mask':
            kwargs['mask'] = mask
        elif aux == 'nans':
            if image.dtype.kind != 'f':
                continue
            image[mask] = np.nan
            kwargs['nans'] = True
        elif aux in ('w64', 'w32'):
            kwargs['weights'] = (~mask).astype('float32' if aux == 'w32' else 'float64')

        _use_shortcuts(shortcuts)
        peak = _measure(func, image, footprint, kwargs)
        assert _apply_op_as_filter_used_box() == box

        work = np.dtype('float64') if floats and image.dtype.kind != 'f' else image.dtype
        itemsize = work.itemsize
        auxsize = {'w64': 8, 'w32': 4}.get(aux, 0)
        is_int = int(work.kind in 'iu')
        npix = int(footprint.sum())
        pixels = int(np.prod(shape))
        nlayers = pixels // (shape[-2] * shape[-1])
        padded = nlayers * ((shape[-2] + footprint.shape[0] - 1)
                            * (shape[-1] + footprint.shape[1] - 1))
        windows = pixels * npix

        rows.append([windows * itemsize, windows * auxsize, windows, windows * is_int,
                     pixels * itemsize, pixels * auxsize, pixels])
        peaks.append(max(peak - padded * (itemsize + max(auxsize, 1)), 0))

    _use_shortcuts(True)
    a = np.array(rows, dtype=float)
    y = np.array(peaks, dtype=float)
    # The box-sum path has no per-window cost
    bounds = [(0, 0)] * 4 + [(0, None)] * 3 if box else [(0, None)] * a.shape[1]
    result = linprog(a.sum(axis=0), A_ub=-a, b_ub=-y, bounds=bounds, method='highs')
    coeffs = [float(np.ceil(c * 100) / 100) for c in result.x]
    ratio = (a @ np.array(coeffs)) / np.maximum(y, 1)
    return (coeffs, float(ratio.max()), float(ratio.mean()))


def calibrate_persist(name: str, coeffs: list[float]) -> float:
    """Fit the `persist` fraction of a box-sum model, given its other coefficients.

    The filter is run in blocks with `persist` set to zero, so the estimate covers only
    the block being processed. The excess of each measured peak over that estimate must be
    covered by the reserve, which is `persist` times the margined per-pixel cost of the
    whole image.

    Returns:
        The smallest `persist` that covers every measurement, rounded up.
    """

    module = importlib.import_module(f'psiops.{name}')
    attr = f'_{name.upper()}_BOX_COST'
    saved = getattr(module, attr)
    setattr(module, attr, _FilterCost(*coeffs)._replace(persist=0.))

    (func, _) = FILTERS[name]
    rng = np.random.default_rng(0)
    required = 0.
    try:
        for (shape, dtype, aux, fshape, fraction) in itertools.product(
                [(4, 48, 48), (120, 120)], ['float64', 'float32', 'int16'],
                ['none', 'mask', 'nans', 'w64', 'w32'], [(5, 5), (9, 3)],
                [0.7, 0.4, 0.2, 0.05, 0.01]):
            image = (rng.random(shape) * 100).astype(dtype)
            mask = rng.random(shape) < 0.1
            weights = None
            kwargs: dict[str, Any] = {}
            if aux == 'mask':
                kwargs['mask'] = mask
            elif aux == 'nans':
                if image.dtype.kind != 'f':
                    continue
                image[mask] = np.nan
                kwargs['nans'] = True
            elif aux != 'none':
                weights = (~mask).astype('float32' if aux == 'w32' else 'float64')
                kwargs['weights'] = weights

            func(image, fshape, max_bytes=UNLIMITED, **kwargs)
            limit = int(_apply_op_as_filter_estimate() * fraction)
            tracemalloc.start()
            try:
                func(image, fshape, max_bytes=limit, **kwargs)
                peak = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
            assert _apply_op_as_filter_info() != (1, 1)

            work = image if image.dtype.kind == 'f' else image.astype(np.float64)
            model = _CostModel(_FilterCost(*coeffs), work, np.ones(fshape, bool),
                               weights)
            reserve = _COST_MARGIN * image.size * model.pixel
            required = max(required, (peak - _apply_op_as_filter_estimate()) / reserve)
    finally:
        setattr(module, attr, saved)

    return math.ceil(required * 100) / 100


def main() -> None:
    for name in FILTERS:
        (coeffs, worst, mean) = calibrate(name)
        values = ', '.join(f'{c:g}' for c in coeffs)
        print(f'_{name.upper()}_FILTER_COST = _FilterCost({values})')
        print(f'    # overestimate: worst {worst:.2f}x, mean {mean:.2f}x')
        if name in BOX_FILTERS:
            (coeffs, worst, mean) = calibrate(name, box=True)
            persist = calibrate_persist(name, coeffs)
            values = ', '.join(f'{c:g}' for c in coeffs)
            print(f'_{name.upper()}_BOX_COST = '
                  f'_FilterCost({values}, persist={persist:g})')
            print(f'    # overestimate: worst {worst:.2f}x, mean {mean:.2f}x')


if __name__ == '__main__':
    main()

##########################################################################################
