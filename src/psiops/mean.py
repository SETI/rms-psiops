##########################################################################################
# psiops/mean.py
##########################################################################################

import numpy as np

from psiops._filter import (
    _apply_op_as_filter,
    _box_sum,
    _box_weights,
    _FilterCost,
    _use_shortcuts,
)
from psiops._utils import _check_axis, _merge_weights, _pixel_area
from psiops._validation import _check_image, _check_return

# Memory cost model of mean_filter(); see `_FilterCost`. The coefficients are fitted
# to measured peak memory by scripts/calibrate_filter_costs.py.
_MEAN_FILTER_COST = _FilterCost(2.02, 0.76, 9.81, 0, 0.97, 0, 24.15)

# Memory cost model of mean_filter() with a rectangular footprint, which uses box
# sums; also fitted by scripts/calibrate_filter_costs.py.
_MEAN_BOX_COST = _FilterCost(0, 0, 0, 0, 0.76, 0, 41.26, persist=0.59)


def mean(image, mask=None, *, maskval=None, weights=None, nans=False, axis=None,
         keepdims=False, factors=None, returns=None):
    """Mean or weighted mean of an array of images, excluding masked pixels.

    Parameters:
        image (array): Image array, in which the last two axes are the spatial
            dimensions. This can be a MaskedArray. Must be at least 3-D.
        mask (array, optional): Boolean mask array, equal to True where the values in
            `image` are to be ignored. It is broadcasted to the shape of `image` if
            necessary.
        maskval (float, optional): A value that should be masked wherever it appears in
            `image`. This can be used instead of or in addition to the `mask`.
        weights (array, optional): Weight array specifying the possibly unequal weights
            associated with the pixels in `image`. A weight of zero is equivalent to a
            `mask` value of True. This can be provided in addition to or instead of the
            `mask` or `maskval`. It is broadcasted to the shape of `image` if necessary.
            Values should never be negative.
        nans (bool, optional): True to check `image` for NaNs and interpret them as
            masked values.
        axis (int or tuple of ints, optional): The axis or axes over which to operate,
            given as an integer or tuple of integers; None to operate over all but the
            last two (spatial) axes. Note that negative axes count backwards from the
            first spatial axis, so axis=-1 actually refers to the third-to-last axis of
            the image array.
        keepdims (bool, optional): If True, the axes that are reduced are left in the
            result as dimensions with size one. With this option, the results will
            broadcast correctly against the input arrays.
        factors (array-like, optional): Array of weights to be applied to the non-spatial
            axes of the `image` array. It is broadcasted to the shape of the image after
            excluding the image's trailing two (spatial) axes.
        returns (str, optional): Used to override the default quantity or quantities to
            return, one of "i" (image only), "im" (image and mask), "iw" (image and
            weight array), or "imw" (image, mask, and weight array).

    Returns:
        `mean_image` or (`mean_image`[, `new_mask`][, `new_weights`]):

        * `mean_image`: The floating-point mean image array. If `image` is a MaskedArray,
          this will also be a MaskedArray. If `maskval` is specified, any masked pixels in
          this array will be filled with this value. Otherwise, if `nans` is True, masked
          pixels will be filled with NaN.
        * `new_mask`: The new mask array, True wherever all the image pixels along the
          specified `axis` are masked. By default, this is returned if `mask` is provided;
          use `returns` to override the default behavior.
        * `new_weights`: The weight array, equal to the sum of the weights of the elements
          that contributed to each pixel in `mean_image`. By default, this is returned if
          `weights` is provided; use `returns` to override the default behavior. If
          `weights` is not provided, this is the integer number of unmasked pixels that
          contributed to each new pixel's value.

    Raises:
        ValueError: If `image` has fewer than three dimensions, or if `axis` is invalid.
        ValueError: If `image` is empty (has zero size).
        ValueError: If `mask` or `weights` have shapes incompatible with `image`.
        ValueError: If `returns` is not a valid option.
        TypeError: If `image` dtype is not numeric.
        IndexError: If an `axis` value is out of range.
    """

    # Interpret the image inputs
    image, mask, weights, info = _check_image(image, mask, maskval, weights, nans=nans,
                                              comps=False, floats=True, three=True,
                                              returns=returns)

    # Identify the axes
    axis = _check_axis(axis, image.shape)
    if keepdims:
        info.axis = axis
    info.pixel_area = _pixel_area(axis, image.shape)

    # Evaluate and return
    (mean_image, new_mask, new_weights) = _mean(image, mask, weights, info, axis=axis,
                                                factors=factors)
    return _check_return(mean_image, new_mask, new_weights, info)


def _mean(image, mask, weights, info, axis, factors=None):
    """Internal implementation of mean().

    Parameters:
        image (array): Image array.
        mask (array, optional): Boolean mask array, or None if unmasked.
        weights (array, optional): Weight array, or None.
        info (_ImageInfo): The _ImageInfo object returned by _check_image.
        axis (tuple of ints): Tuple of axes over which to compute the mean.
        factors (array-like, optional): Optional array of per-image weight factors.

    Returns:
        Tuple of (`mean_image`, `new_mask`, `new_weights`), where `new_mask` and
        `new_weights` may each be None depending on the requested return type.
    """

    # Never leave NaNs in the array unless that's intended
    if info.fill_value is None:
        info.fill_value = 0

    # Handle the unweighted cases
    if factors is None and _use_shortcuts():
        if mask is None and weights is None:
            mean_image = np.mean(image, axis=axis)
            return (mean_image, None, None)

        if weights is None:
            if not info.image_is_copy:
                image = image.copy()
            mask = np.broadcast_to(mask, image.shape)
            image[..., mask] = 0
            image_sum = np.sum(image, axis=axis)
            new_weights = info.pixel_area - np.sum(mask, axis=axis)
            # Fully masked pixels produce 0/0 -> NaN, which is expected
            with np.errstate(invalid='ignore', divide='ignore'):
                mean_image = image_sum / new_weights
            return (mean_image, None, new_weights)

    # Combine weights, mask, and factors
    weights = _merge_weights(mask, weights, factors)

    # With no mask, weights, or factors, every pixel has uniform weight: a plain mean.
    if weights is None:
        mean_image = np.mean(image, axis=axis)
        return (mean_image, None, None)

    weights = np.broadcast_to(weights, image.shape)

    # Zero-weight elements (masked pixels, including NaNs folded into the mask by
    # `nans=True`) must not contribute. Replace them with 0 so that `0 * NaN` cannot
    # propagate NaN into the sum, matching the shortcut path which zeros masked pixels.
    image = np.where(weights == 0, 0., image)

    # Calculate the mean and weights (fully masked pixels yield expected 0/0 NaNs)
    new_weights = np.sum(weights, axis=axis)
    with np.errstate(invalid='ignore', divide='ignore'):
        mean_image = np.sum(weights * image, axis=axis) / new_weights

    return (mean_image, None, new_weights)


def _box_mean(image, fshape, mask, weights, info):
    """Implementation of mean_filter() for a rectangular footprint, using box sums.

    The memory required is proportional to the size of `image`, independent of the size
    of the footprint. The results match those of `_mean` applied to the windowed image.

    Parameters:
        image (array): Image array.
        fshape (tuple of two ints): Shape of the rectangular footprint.
        mask (array, optional): Boolean mask array, or None if unmasked.
        weights (array, optional): Weight array, or None.
        info (_ImageInfo): The _ImageInfo object returned by _check_image.

    Returns:
        Tuple of (`mean_image`, None, `new_weights`).
    """

    if info.fill_value is None:
        info.fill_value = 0

    dtype = np.result_type(image.dtype, np.float64 if weights is None else weights.dtype)

    # Masked pixels are zeroed so that NaNs and infinities among them cannot propagate
    pixel_weights = _box_weights(image, mask, weights)
    image = np.where(pixel_weights == 0, np.float64(0.), image)    # always float64

    new_weights = _box_sum(pixel_weights, fshape)
    with np.errstate(invalid='ignore', divide='ignore'):
        mean_image = _box_sum(pixel_weights * image, fshape) / new_weights

    # Match the dtypes of the windowed implementation
    if weights is None:
        return (mean_image, None, np.rint(new_weights).astype(np.int64))

    return (mean_image.astype(dtype, copy=False), None,
            new_weights.astype(weights.dtype, copy=False))


def mean_filter(image, footprint, *, mask=None, maskval=None, weights=None, nans=False,
                returns=None, max_bytes=None):
    """Filter this image such that each new pixel is the mean over the specified
    footprint.

    With a rectangular footprint (an integer, a tuple, or an array with no False values),
    the filter is computed from sums over boxes, which needs memory proportional to the
    size of `image` regardless of the size of the footprint. Other footprints need memory
    proportional to the size of `image` times the number of pixels in the footprint.

    Parameters:
        image (array): Image array, in which the last two axes are the spatial
            dimensions. This can be a MaskedArray.
        footprint (array-like, int, or tuple of two ints): The 2-D boolean footprint
            array or else an integer or tuple of two integers defining the rectangular
            shape of the footprint.
        mask (array, optional): Boolean mask array with the same shape as `image` and
            equal to True where the values in `image` are to be ignored.
        maskval (float, optional): A value that should be masked wherever it appears in
            `image`. This can be used instead of or in addition to the `mask`.
        weights (array, optional): Weight array specifying the possibly unequal weights
            associated with the pixels in `image`. A weight of zero is equivalent to a
            `mask` value of True. This can be provided in addition to or instead of the
            `mask` or `maskval`.
        nans (bool, optional): True to check `image` for NaNs and interpret them as
            masked values.
        returns (str, optional): Used to override the default quantity or quantities to
            return, one of "i" (image only), "im" (image and mask), "iw" (image and
            weight array), or "imw" (image, mask, and weight array).
        max_bytes (int, optional): Limit on the peak memory in bytes used by this call,
            overriding the limit set by `memory_limit` or `set_memory_limit`. If needed,
            the image is processed in smaller blocks to stay within the limit.

    Returns:
        `mean_image` or (`mean_image`[, `new_mask`][, `new_weights`]):

        * `mean_image`: The floating-point mean-filtered image array, with the same shape
          as `image`. If `image` contains integers or bools, then this array will have
          dtype `np.float64`; otherwise, the dtype of `image` is preserved. If `image` is
          a MaskedArray, this will also be a MaskedArray. If `maskval` is specified, any
          masked elements in this array will be filled with this value. Otherwise, if
          `nans` is True, masked pixels will be filled with NaN.
        * `new_mask`: The new mask array, True wherever all the pixels contributing to the
          image are masked. By default, this is returned if `mask` is provided; use
          `returns` to override the default behavior.
        * `new_weights`: The weight array, equal to the sum of the weights of the elements
          that contributed to each pixel in `mean_image`. By default, this is returned if
          `weights` is provided; use `returns` to override this default behavior. If
          `weights` is not provided, this is the integer number of unmasked pixels that
          contributed to each new pixel's value.

    Raises:
        ValueError: If `footprint` has invalid shape or dtype.
        ValueError: If `mask` or `weights` have shapes incompatible with `image`.
        ValueError: If `returns` is not a valid option.
        TypeError: If `image` dtype is not numeric.
        MemoryError: If the filter cannot be performed within the memory limit.
    """

    # Interpret the image inputs
    image, mask, weights, info = _check_image(image, mask, maskval, weights, nans=nans,
                                              comps=True, floats=True, returns=returns)

    # Filter
    mean_image, new_mask, new_weights = _apply_op_as_filter(_mean, image, footprint,
                                                            mask=mask, weights=weights,
                                                            info=info,
                                                            cost=_MEAN_FILTER_COST,
                                                            max_bytes=max_bytes,
                                                            box_op=_box_mean,
                                                            box_cost=_MEAN_BOX_COST)
    return _check_return(mean_image, new_mask, new_weights, info)

##########################################################################################
