#!/usr/bin/env python
##########################################################################################
# scripts/calibrate_filter_costs.py
##########################################################################################
"""Fit the `_FilterCost` memory model of each windowed filter to measured peak memory.

Run this after changing a filter operation in a way that may alter its memory use, then
paste the printed coefficients into the corresponding module. For each filter, it measures
the peak memory of a whole call with `tracemalloc` over a range of dtypes, footprints, and
mask/weight/return options, and solves a linear program for the coefficients that bound
every measurement from above while minimizing the total overestimate.

Usage:
    python scripts/calibrate_filter_costs.py
"""

import itertools
import tracemalloc
from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.optimize import linprog

import psiops
from psiops._filter import _use_shortcuts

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


def calibrate(name: str) -> tuple[list[float], float, float]:
    """Fit the coefficients of one filter.

    Returns:
        A tuple (coefficients, worst overestimate ratio, mean overestimate ratio).
    """

    (func, floats) = FILTERS[name]
    rng = np.random.default_rng(0)
    rows = []
    peaks = []
    for (shape, dtype, aux, returns, shortcuts,
         footprint) in itertools.product(SHAPES, DTYPES, AUX, RETURNS, [True, False],
                                         FOOTPRINTS):
        if aux == 'none' and shortcuts:     # the scipy path, which is not modeled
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
    result = linprog(a.sum(axis=0), A_ub=-a, b_ub=-y, bounds=[(0, None)] * a.shape[1],
                     method='highs')
    coeffs = [float(np.ceil(c * 100) / 100) for c in result.x]
    ratio = (a @ np.array(coeffs)) / np.maximum(y, 1)
    return (coeffs, float(ratio.max()), float(ratio.mean()))


def main() -> None:
    for name in FILTERS:
        (coeffs, worst, mean) = calibrate(name)
        values = ', '.join(f'{c:g}' for c in coeffs)
        print(f'_{name.upper()}_FILTER_COST = _FilterCost({values})')
        print(f'    # overestimate: worst {worst:.2f}x, mean {mean:.2f}x')


if __name__ == '__main__':
    main()

##########################################################################################
