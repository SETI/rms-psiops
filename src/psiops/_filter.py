##########################################################################################
# psiops/_filter.py
##########################################################################################

import contextlib
import contextvars
import math
import warnings
from collections.abc import Callable, Iterator
from typing import Any, NamedTuple

import numpy as np
import psutil
import scipy.ndimage

from psiops._utils import _check_tuple

##########################################################################################
# Memory limit
##########################################################################################

_ON_EXCEED_OPTIONS = ('raise', 'warn')


class _MemorySettings(NamedTuple):
    """The memory limit and the policy for when it cannot be honored.

    Attributes:
        nbytes: The limit in bytes, or None for the default (half of the currently
            available system memory, queried at the time of each call).
        on_exceed: "raise" to raise MemoryError if a filter cannot be completed within
            the limit; "warn" to issue a RuntimeWarning and proceed with the smallest
            supported tile.
    """

    nbytes: int | None = None
    on_exceed: str = 'raise'


# The process-wide setting, changed by set_memory_limit(). A ContextVar override, set by
# the memory_limit() context manager, takes precedence. A ContextVar is not inherited by
# threads started outside the context, so the process-wide setting is the one that
# reaches worker threads.
_GLOBAL_SETTINGS = _MemorySettings()
_CONTEXT_SETTINGS: contextvars.ContextVar[_MemorySettings | None] = (
    contextvars.ContextVar('psiops_memory_settings', default=None))


def _check_settings(nbytes: int | None, on_exceed: str) -> _MemorySettings:
    """Validate a memory limit and on_exceed policy, returning them as _MemorySettings.

    Parameters:
        nbytes: The limit in bytes, or None for the default.
        on_exceed: "raise" or "warn".

    Returns:
        The validated settings.

    Raises:
        TypeError: If `nbytes` is not an integer or None.
        ValueError: If `nbytes` is not positive or `on_exceed` is not recognized.
    """

    if nbytes is not None:
        if isinstance(nbytes, (bool, np.bool_)) or not isinstance(nbytes,
                                                                 (int, np.integer)):
            raise TypeError(f'memory limit must be an integer or None: {nbytes!r}')
        nbytes = int(nbytes)
        if nbytes <= 0:
            raise ValueError(f'memory limit must be positive: {nbytes}')

    if on_exceed not in _ON_EXCEED_OPTIONS:
        raise ValueError(f'unrecognized value for on_exceed: {on_exceed!r}')

    return _MemorySettings(nbytes, on_exceed)


def _current_settings() -> _MemorySettings:
    """The memory settings in effect: the context override if any, else the global."""

    settings = _CONTEXT_SETTINGS.get()
    return _GLOBAL_SETTINGS if settings is None else settings


def _default_memory_limit() -> int:
    """Half of the currently available system memory."""

    return psutil.virtual_memory().available // 2


def set_memory_limit(nbytes: int | None, *, on_exceed: str = 'raise') -> None:
    """Set the process-wide memory limit for windowed filter operations.

    The limit bounds the peak memory allocated during a call to `maximum_filter`,
    `mean_filter`, `median_filter`, `minimum_filter`, `stdev_filter`, or
    `variance_filter`, including the returned arrays. When a filter would exceed it, the
    image is processed in groups of layers or in spatial tiles small enough to fit.

    The limit is enforced through a model of each operation's memory use, calibrated
    against measurements; it does not account for memory used by other code.

    Parameters:
        nbytes: The limit in bytes; None to restore the default, which is half of the
            system memory available at the time of each call.
        on_exceed: What to do when a filter cannot be completed within the limit even
            when processed one output pixel at a time: "raise" (the default) to raise
            MemoryError; "warn" to issue a RuntimeWarning and proceed using one image
            row at a time, exceeding the limit.

    Raises:
        TypeError: If `nbytes` is not an integer or None.
        ValueError: If `nbytes` is not positive or `on_exceed` is not recognized.
    """

    global _GLOBAL_SETTINGS
    _GLOBAL_SETTINGS = _check_settings(nbytes, on_exceed)


def get_memory_limit() -> int:
    """The memory limit in bytes currently in effect for windowed filter operations.

    Returns:
        The limit set by the innermost active `memory_limit` context, else by
        `set_memory_limit`, else the default of half the currently available system
        memory.
    """

    nbytes = _current_settings().nbytes
    return _default_memory_limit() if nbytes is None else nbytes


@contextlib.contextmanager
def memory_limit(nbytes: int | None, *, on_exceed: str = 'raise') -> Iterator[None]:
    """Context manager that temporarily sets the memory limit for windowed filters.

    The setting applies only to the current thread (or asyncio task) and overrides
    `set_memory_limit` until the context exits. See `set_memory_limit` for details.

    Parameters:
        nbytes: The limit in bytes; None for the default.
        on_exceed: "raise" (the default) or "warn".

    Yields:
        None.

    Raises:
        TypeError: If `nbytes` is not an integer or None.
        ValueError: If `nbytes` is not positive or `on_exceed` is not recognized.
    """

    token = _CONTEXT_SETTINGS.set(_check_settings(nbytes, on_exceed))
    try:
        yield
    finally:
        _CONTEXT_SETTINGS.reset(token)

##########################################################################################
# Memory cost model
##########################################################################################

class _FilterCost(NamedTuple):
    """Model of the peak memory used by one filter operation, in bytes.

    The cost of applying an operation to a block of `n` pixels with a footprint
    containing `npix` pixels is

        n * npix * (win_item * itemsize + win_aux * auxsize + win_const
                    + win_int * is_int)
        + n * (pix_item * itemsize + pix_aux * auxsize + pix_const)
        + (padded pixels) * (itemsize + max(auxsize, 1))

    where `itemsize` is the image's itemsize, `auxsize` is the weight array's itemsize (0
    if there are no weights), and `is_int` is 1 for an integer image. The first term
    covers the windowed arrays and the operation's temporaries; the second covers the
    outputs and the per-pixel work done before and after filtering; the third covers the
    zero-padded copies made by `_image_to_4d`.

    When the image is processed in blocks, the fraction `persist` of the second term,
    computed over the whole image, stays allocated throughout: the full outputs and the
    inputs prepared before filtering. The rest is temporary to each block. The default of
    1 suits the windowed operations, whose per-pixel cost is dominated by such arrays; the
    box-sum operations have larger per-pixel temporaries and a smaller fraction.

    The coefficients of each operation are fitted as an upper bound on peak memory
    measured with `tracemalloc` over a range of dtypes, footprints, and mask/weight
    options; tests/test_filter_memory.py verifies that the bound holds.
    """

    win_item: float
    win_aux: float
    win_const: float
    win_int: float
    pix_item: float
    pix_aux: float
    pix_const: float
    persist: float = 1.


# Safety factor applied to every estimate, to cover cases not sampled in calibration.
_COST_MARGIN = 1.15


class _CostModel:
    """A `_FilterCost` evaluated for a specific image, footprint, and weight array."""

    def __init__(self, cost: _FilterCost, image: np.ndarray, footprint: np.ndarray,
                 weights: np.ndarray | None) -> None:

        itemsize = image.dtype.itemsize
        auxsize = 0 if weights is None else weights.dtype.itemsize
        is_int = int(image.dtype.kind in 'iu')
        npix = int(np.sum(footprint))

        self.window = npix * (cost.win_item * itemsize + cost.win_aux * auxsize
                              + cost.win_const + cost.win_int * is_int)
        self.pixel = cost.pix_item * itemsize + cost.pix_aux * auxsize + cost.pix_const
        self.persist = cost.persist
        self.pad = itemsize + max(auxsize, 1)
        self.halo = (footprint.shape[0] - 1, footprint.shape[1] - 1)

    def block(self, nlayers: int, rows: int, cols: int) -> int:
        """Estimated peak bytes to apply the op to an input block of the given shape.

        Parameters:
            nlayers: Number of layers in the block.
            rows: Number of rows in the input block, including any halo.
            cols: Number of columns in the input block, including any halo.

        Returns:
            The estimated peak bytes.
        """

        padded = (rows + self.halo[0]) * (cols + self.halo[1])
        nbytes = nlayers * (rows * cols * (self.window + self.pixel) + padded * self.pad)
        return math.ceil(_COST_MARGIN * nbytes)

    def reserve(self, size: int) -> int:
        """Estimated bytes for the full outputs and per-pixel overhead of a tiled call.

        Parameters:
            size: Total number of pixels in the image, over all layers.

        Returns:
            The estimated bytes.
        """

        return math.ceil(_COST_MARGIN * size * self.persist * self.pixel)

##########################################################################################
# Filter support
##########################################################################################

# Unit test support
_LAYERS_USED = 0
_TILES_USED = 0
_ESTIMATED_BYTES = 0
_BOX_USED = False


def _apply_op_as_filter_info() -> tuple[int, int]:
    """For unit testing: call this after _apply_op_as_filter() to find out how many
    groups of layers and how many spatial tiles per layer group were used.
    """

    return (_LAYERS_USED, _TILES_USED)


def _apply_op_as_filter_estimate() -> int:
    """For unit testing: the peak bytes estimated by the last _apply_op_as_filter()."""

    return _ESTIMATED_BYTES


def _apply_op_as_filter_used_box() -> bool:
    """For unit testing: True if the last _apply_op_as_filter() used the box-sum path."""

    return _BOX_USED


class _Plan(NamedTuple):
    """How to divide a filter computation into blocks.

    Attributes:
        lstep: Number of layers per block.
        rstep: Number of output rows per block.
        cstep: Number of output columns per block.
        estimate: The estimated peak bytes.
    """

    lstep: int
    rstep: int
    cstep: int
    estimate: int


def _largest(nmax: int, fits: Callable[[int], bool]) -> int:
    """The largest n in [1, nmax] for which fits(n) is True, or 0 if there is none.

    `fits` must be monotonic: True up to some n and False beyond it.
    """

    lo, hi = 0, nmax
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if fits(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo


def _plan(model: _CostModel, shape: tuple[int, int, int], limit: int, overhead: int,
          on_exceed: str) -> _Plan:
    """Choose the largest blocks for which the estimated peak memory fits the limit.

    Parameters:
        model: The cost model.
        shape: The shape (layers, rows, columns) of the image.
        limit: The memory limit in bytes.
        overhead: Bytes already committed in addition to the model's estimates, such as
            copies made while reshaping the inputs.
        on_exceed: "raise" or "warn".

    Returns:
        The plan.

    Raises:
        MemoryError: If the filter cannot fit within the limit and `on_exceed` is
            "raise".
    """

    (nlayers, nrows, ncols) = shape
    (hrows, hcols) = model.halo

    # The caller has already handled the case where everything fits in one block. Here,
    # the full outputs are allocated up front and each block adds its own cost.
    reserve = overhead + model.reserve(nlayers * nrows * ncols)
    budget = limit - reserve

    # Groups of whole layers
    layer_cost = model.block(1, nrows, ncols)
    if layer_cost <= budget:
        lstep = min(budget // layer_cost, nlayers)
        return _Plan(lstep, nrows, ncols, reserve + lstep * layer_cost)

    # Bands of full-width rows; each input band includes the footprint's halo rows
    def row_cost(r: int) -> int:
        return model.block(1, min(r + hrows, nrows), ncols)

    rstep = _largest(nrows, lambda r: row_cost(r) <= budget)
    if rstep:
        return _Plan(1, rstep, ncols, reserve + row_cost(rstep))

    # Rectangular tiles; choose the shape that covers the most output pixels per tile
    def tile_cost(r: int, c: int) -> int:
        return model.block(1, min(r + hrows, nrows), min(c + hcols, ncols))

    best = (0, 0, 0)
    for r in range(1, nrows + 1):
        c = _largest(ncols, lambda c, r=r: tile_cost(r, c) <= budget)
        if not c:
            break
        best = max(best, (r * c, r, c))

    if best[0]:
        (_, rstep, cstep) = best
        return _Plan(1, rstep, cstep, reserve + tile_cost(rstep, cstep))

    # Nothing fits
    needed = reserve + tile_cost(1, 1)
    message = (f'filter requires at least {needed} bytes but the memory limit is '
               f'{limit} bytes')
    if on_exceed == 'raise':
        raise MemoryError(message + '; see psiops.set_memory_limit()')

    warnings.warn(message + '; proceeding one row at a time', RuntimeWarning,
                  stacklevel=4)
    return _Plan(1, 1, ncols, reserve + row_cost(1))


def _reshape_3d(array: np.ndarray, shape: tuple[int, ...]) -> tuple[np.ndarray, int]:
    """Broadcast an array to `shape` and collapse its leading axes into one.

    Returns:
        A tuple (`array3d`, `nbytes`), where `nbytes` is the number of bytes allocated by
        the reshape: zero if `array3d` is a view.
    """

    broadcasted = np.broadcast_to(array, shape)
    array3d = np.reshape(broadcasted, (-1,) + shape[-2:])
    nbytes = 0 if np.may_share_memory(array3d, array) else array3d.nbytes
    return (array3d, nbytes)


def _apply_op_as_filter(op: Callable[..., Any], image: np.ndarray, footprint: Any, *,
                        mask: np.ndarray | None, weights: np.ndarray | None, info: Any,
                        cost: _FilterCost, max_bytes: int | None = None,
                        box_op: Callable[..., Any] | None = None,
                        box_cost: _FilterCost | None = None,
                        **kwargs: Any) -> tuple[np.ndarray, np.ndarray | None,
                                                np.ndarray | None]:
    """Apply this operation as a filter on the image over the specified footprint.

    Parameters:
        op: The function performing the image operation.
        image: Image array, in which the last two axes are spatial dimensions.
        footprint: The 2-D boolean footprint array, or else an integer or tuple of two
            integers defining the rectangular shape of the footprint.
        mask: A boolean mask array, equal to True where image values are to be ignored.
            The shape is broadcasted to the shape of `image` if necessary.
        weights: Array of weight values where a weight of zero is equivalent to a mask
            value of True. Values should never be negative.
        info: The `_ImageInfo` object returned by `_check_image`.
        cost: The memory cost model of `op`.
        max_bytes: The memory limit for this call; None to use the limit set by
            `memory_limit` or `set_memory_limit`.
        box_op: Optional equivalent of `op` for a rectangular footprint, computed from
            box sums (see `_box_sum`) in memory proportional to the image size rather
            than to the image size times the footprint size. It is called as
            `box_op(image, fshape, mask=mask, weights=weights, info=info, **kwargs)`,
            where `fshape` is the footprint shape, and must return the same tuple as
            `op`. It is used if the footprint is rectangular and shortcuts are enabled.
        box_cost: The memory cost model of `box_op`; required if `box_op` is given.
        **kwargs: Any other inputs to be passed to `op` or `box_op`.

    Returns:
        A tuple (`filtered_image`, `mask`, `weights`), where:

        * `filtered_image`: The filtered image array.
        * `mask`: The mask array if `weights` is None, otherwise None.
        * `weights`: The weight array if `weights` is not None, otherwise None.

    Raises:
        ValueError: If any input is invalid.
        MemoryError: If the filter cannot be performed within the memory limit and the
            on_exceed policy is "raise".
    """

    global _LAYERS_USED, _TILES_USED, _ESTIMATED_BYTES, _BOX_USED

    # Interpret the footprint
    if isinstance(footprint, (tuple, list, np.ndarray)):
        footprint = np.asarray(footprint)
        if footprint.ndim == 2:
            if footprint.dtype.kind in 'buif':
                footprint = footprint.astype(np.bool_)
            else:
                raise ValueError(f'invalid footprint dtype: {footprint.dtype}')
        else:
            fshape = _check_tuple(footprint, 'footprint shape', floats=False, negs=False)
            footprint = np.ones(fshape, dtype=np.bool_)
    else:
        fshape = _check_tuple(footprint, 'footprint shape', floats=False, negs=False)
        footprint = np.ones(fshape, dtype=np.bool_)

    info.pixel_area = np.sum(footprint)

    # Determine the memory limit
    settings = _current_settings()
    if max_bytes is not None:
        settings = _check_settings(max_bytes, settings.on_exceed)
    limit = (_default_memory_limit() if settings.nbytes is None else settings.nbytes)

    # With a rectangular footprint, a box-sum implementation avoids the 4-D window array
    _BOX_USED = box_op is not None and _use_shortcuts() and bool(np.all(footprint))
    if _BOX_USED:
        assert box_op is not None
        assert box_cost is not None
        (fshape, box_func) = (footprint.shape, box_op)
        cost = box_cost

        def run(image: np.ndarray, mask: np.ndarray | None,
                weights: np.ndarray | None) -> Any:
            return box_func(image, fshape, mask=mask, weights=weights, info=info,
                            **kwargs)

    # Otherwise, the filtering operation will employ a "sliding window array"; see
    #   https://numpy.org/doc/stable/reference/generated/
    #       numpy.lib.stride_tricks.sliding_window_view.html
    # However, the operation then expands this array to its full 4-D size, possibly
    # occupying massive amounts of memory if the image and the footprint are large.
    else:
        def run(image: np.ndarray, mask: np.ndarray | None,
                weights: np.ndarray | None) -> Any:
            return _apply_op(op, image, footprint, mask=mask, weights=weights,
                             info=info, **kwargs)

    # If the estimated memory would exceed the limit, we break the process down into
    # smaller blocks.
    model = _CostModel(cost, image, footprint, weights)
    old_shape = image.shape
    shape = old_shape[-2:]
    nlayers = math.prod(old_shape[:-2])

    estimate = model.block(nlayers, shape[0], shape[1])
    if estimate <= limit:
        _LAYERS_USED = 1
        _TILES_USED = 1
        _ESTIMATED_BYTES = estimate
        return run(image, mask, weights)

    # Collapse the leading axes to one, tracking any copies this makes
    (image, overhead) = _reshape_3d(image, old_shape)
    if weights is not None:
        (weights, nbytes) = _reshape_3d(weights, old_shape)
        overhead += nbytes
        mask = None                     # ops ignore the mask when given weights
    elif mask is not None:
        (mask, nbytes) = _reshape_3d(mask, old_shape)
        overhead += nbytes

    plan = _plan(model, image.shape, limit, overhead, settings.on_exceed)
    _ESTIMATED_BYTES = plan.estimate

    # The outputs are allocated lazily from the first computed block, so their dtype
    # always matches what `op` actually returns. The auxiliary outputs (`new_mask` and
    # `new_weights`) remain None when `op` produces no mask or weights.
    filtered = None
    new_mask = None
    new_weights = None

    hbelow = (footprint.shape[0] // 2, footprint.shape[1] // 2)     # halo before center
    habove = (footprint.shape[0] - hbelow[0] - 1,                   # halo after center
              footprint.shape[1] - hbelow[1] - 1)

    _LAYERS_USED = 0
    for l0 in range(0, nlayers, plan.lstep):
        l1 = min(l0 + plan.lstep, nlayers)
        _LAYERS_USED += 1
        _TILES_USED = 0
        for r0 in range(0, shape[0], plan.rstep):
            r1 = min(r0 + plan.rstep, shape[0])
            i0 = max(r0 - hbelow[0], 0)
            i1 = min(r1 + habove[0], shape[0])
            for c0 in range(0, shape[1], plan.cstep):
                c1 = min(c0 + plan.cstep, shape[1])
                j0 = max(c0 - hbelow[1], 0)
                j1 = min(c1 + habove[1], shape[1])
                _TILES_USED += 1

                block = (slice(l0, l1), slice(i0, i1), slice(j0, j1))
                (temp_image, temp_mask,
                 temp_weights) = run(image[block],
                                     None if mask is None else mask[block],
                                     None if weights is None else weights[block])

                inner = (slice(None), slice(r0 - i0, r1 - i0), slice(c0 - j0, c1 - j0))
                out = (slice(l0, l1), slice(r0, r1), slice(c0, c1))
                if filtered is None:
                    filtered = np.empty(image.shape, dtype=temp_image.dtype)
                filtered[out] = temp_image[inner]
                if temp_mask is not None:
                    if new_mask is None:
                        new_mask = np.empty(image.shape, dtype=temp_mask.dtype)
                    new_mask[out] = temp_mask[inner]
                if temp_weights is not None:
                    if new_weights is None:
                        new_weights = np.empty(image.shape, dtype=temp_weights.dtype)
                    new_weights[out] = temp_weights[inner]
                del temp_image, temp_mask, temp_weights

    assert filtered is not None
    filtered = filtered.reshape(old_shape)
    new_mask = None if new_mask is None else new_mask.reshape(old_shape)
    new_weights = None if new_weights is None else new_weights.reshape(old_shape)
    return (filtered, new_mask, new_weights)


def _box_sum(array: np.ndarray, fshape: tuple[int, int]) -> np.ndarray:
    """Sum of an array over a rectangular window centered on each pixel.

    The window is aligned exactly as in `_image_to_4d`, and values outside the array are
    treated as zero. The sum is computed as two 1-D correlations, each a direct sum over
    the window rather than a running sum, so it does not accumulate rounding errors.

    Parameters:
        array: A floating-point array in which the last two axes are spatial.
        fshape: The shape of the window.

    Returns:
        The summed array, with the same shape and dtype as `array`. It is always a new
        array, never `array` itself.
    """

    result = array
    for (axis, size) in ((-2, fshape[0]), (-1, fshape[1])):
        if size > 1:
            result = scipy.ndimage.correlate1d(result, np.ones(size), axis=axis,
                                               mode='constant', cval=0.)
    return array.copy() if result is array else result


def _box_weights(image: np.ndarray, mask: np.ndarray | None,
                 weights: np.ndarray | None) -> np.ndarray:
    """The float64 weight of each pixel, broadcast to the shape of the image.

    The weights are `weights` if given; otherwise, 0 where `mask` is True and 1 elsewhere.
    As in the windowed path, `mask` is ignored when `weights` is given.
    """

    if weights is not None:
        return np.broadcast_to(weights, image.shape).astype(np.float64)
    if mask is not None:
        return np.logical_not(np.broadcast_to(mask, image.shape)).astype(np.float64)
    return np.ones(image.shape)


def _apply_op(op, image, footprint, mask, weights, info, **kwargs):
    """Same as _apply_op_as_filter() but with no memory check, layers, or tiles."""

    # Convert to 4-D using stride tricks
    image4d, mask4d, weights4d = _image_to_4d(image, footprint, mask, weights)

    # Apply the footprint (now possibly requiring lots of memory)
    if weights4d is None:
        image3d = image4d[..., footprint]
        mask3d = mask4d[..., footprint]
        weights3d = None
    else:
        image3d = image4d[..., footprint]
        weights3d = weights4d[..., footprint]
        mask3d = None

    # At this point, the new axis is last. Move it to the slot before the image axes so
    # that the trailing two axes remain the spatial axes expected by the operations.
    image3d = np.moveaxis(image3d, -1, -3)
    mask3d = None if mask3d is None else np.moveaxis(mask3d, -1, -3)
    weights3d = None if weights3d is None else np.moveaxis(weights3d, -1, -3)

    # Finally, apply the operation, reducing over the footprint axis (now at -3)
    return op(image3d, mask=mask3d, weights=weights3d, info=info, axis=-3, **kwargs)


def _image_to_4d(image, footprint, mask, weights):
    """The image and mask or weights array re-strided with a sliding window in the shape
    of the footprint.

    This is needed for applying a footprint-based operation on a 2-D image. It is
    accomplished without using the memory that would otherwise be needed for a 4-D image.

    Parameters:
        image (array): The image array.
        footprint (array): The 2-D boolean footprint array.
        mask (array, optional): The mask array if any.
        weights (array, optional): The weights array if any.

    Returns:
        A tuple (`image4d`, `mask4d`, `weights4d`):

        * `image4d`: The image as 4-D, re-strided with a sliding window. Where
          `image[...,i,j]` refers to a single pixel, `image4d[...,i,j,:,:]` is a 2-D
          array containing the pixel values in the shape of the footprint and centered on
          (i,j). The new shape is:
          `(..., image.shape[0], image.shape[1], footprint.shape[0], footprint.shape[1])`
        * `mask4d`: A mask equal to True where values should be ignored. Indexing is the
          same as for `image4d`. Provided only if `weights` is None.
        * `weights4d`: A weights array equal to 0 where values should be ignored.
          Indexing is the same as for `image4d`. Provided only if `weights` is not None.
    """

    front = image.shape[:-2]
    (im0, im1) = image.shape[-2:]
    fshape = footprint.shape
    (fp0, fp1) = fshape

    imin = fp0 // 2
    jmin = fp1 // 2
    imax = imin + im0
    jmax = jmin + im1

    # Re-stride the image to 4-D with sliding window
    buffer_shape = front + (im0 + fp0 - 1, im1 + fp1 - 1)
    buffer = np.zeros(buffer_shape, dtype=image.dtype)
    buffer[..., imin:imax, jmin:jmax] = image
    image4d = np.lib.stride_tricks.sliding_window_view(buffer, fshape, axis=(-2,-1))

    # Create or re-stride the mask with a sliding window if `weights` is None
    if weights is None:
        if mask is None:
            buffer = np.ones(buffer_shape[-2:], dtype=np.bool_)
            buffer[..., imin:imax, jmin:jmax] = False
        else:
            buffer = np.ones(mask.shape[:-2] + buffer_shape[-2:], dtype=np.bool_)
            buffer[..., imin:imax, jmin:jmax] = mask
        mask4d = np.lib.stride_tricks.sliding_window_view(buffer, fshape, axis=(-2,-1))
        weights4d = None

    # Otherwise, re-stride the weights with a sliding window
    else:
        buffer = np.zeros(weights.shape[:-2] + buffer_shape[-2:], dtype=weights.dtype)
        buffer[..., imin:imax, jmin:jmax] = weights
        weights4d = np.lib.stride_tricks.sliding_window_view(buffer, fshape, axis=(-2,-1))
        mask4d = None

    return (image4d, mask4d, weights4d)

##########################################################################################
# Unit test support
##########################################################################################

_USE_SHORTCUTS = True

def _use_shortcuts(status=None):
    """Get or set whether shortcut optimizations are used.

    Parameters:
        status (bool, optional): If None, the current setting is left unchanged. If True
            or False, the shortcut status is updated to this value.

    Returns:
        The current shortcut status, after applying any update.
    """

    global _USE_SHORTCUTS

    if status is not None:
        _USE_SHORTCUTS = bool(status)

    return _USE_SHORTCUTS

##########################################################################################
