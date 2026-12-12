##########################################################################################
# psiops/variance.py
##########################################################################################

import warnings

import numpy as np

from psiops._filter import (
    _apply_op_as_filter,
    _box_sum,
    _box_weights,
    _FilterCost,
    _use_shortcuts,
)
from psiops._utils import (
    _check_axis,
    _flatten_axes,
    _merge_weights,
    _pixel_area,
)
from psiops._validation import _check_image, _check_return

# Memory cost model of variance_filter(); see `_FilterCost`. The coefficients are fitted
# to measured peak memory by scripts/calibrate_filter_costs.py.
_VARIANCE_FILTER_COST = _FilterCost(2, 0.69, 10.4, 0, 2.77, 0, 41.4)

# Memory cost model of variance_filter() with a rectangular footprint, which uses box
# sums; also fitted by scripts/calibrate_filter_costs.py.
_VARIANCE_BOX_COST = _FilterCost(0, 0, 0, 0, 1.76, 0, 65.36, persist=0.35)

_VARTYPES = {'biased', 'unbiased', 'frequency', 'reliability'}


def variance(image, mask=None, *, maskval=None, weights=None, nans=False, axis=None,
             keepdims=False, factors=None, vartype='reliability', returns=None):
    """Variance among the pixels in an array of images, accounting for masked pixels
    and/or weights.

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
        nans (bool, optional): True to check `image` for NaNs and interpret them as masked
            values.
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
        vartype (str, optional): The type of the variance estimate:

            * "biased": The divisor used in the variance calculation is the number of
              unmasked items or the sum of the weights. This is equivalent to using
              `ddof=0` in `numpy.std()`.
            * "unbiased" or "frequency": The divisor is one less than that for the
              "biased" variance, providing an unbiased estimate. For uniform weights, this
              is equivalent to using `ddof=1` in `numpy.std()`. For non-uniform weights,
              this treats each weight factor as equivalent to the frequency or number of
              measurements with the associated value.
            * "reliability": This provides an unbiased estimate of the variance if
              `weights` and `factors` are interpreted as describing the relative
              trustworthiness or uncertainty in individual measurements. For an unweighted
              variance, this is equivalent to "unbiased".

            See further info here:
                https://en.wikipedia.org/wiki/Weighted_arithmetic_mean#Related_concepts

        returns (str, optional): Used to override the default quantity or quantities to
            return, one of "i" (image only), "im" (image and mask), "iw" (image and weight
            array), or "imw" (image, mask, and weight array).
        max_bytes (int, optional): Limit on the peak memory in bytes used by this call,
            overriding the limit set by `memory_limit` or `set_memory_limit`. If needed,
            the image is processed in smaller blocks to stay within the limit.

    Returns:
        `var_image` or (`var_image`[, `new_mask`][, `new_weights`]):

        * `var_image`: The floating-point variance array. If `image` is a MaskedArray,
          this will also be a MaskedArray. If `maskval` was specified, any masked
          pixels in this array will be filled with this value. Otherwise, if `nans`
          is True, masked pixels will be filled with NaN.
        * `new_mask`: The new mask array, True wherever all the image pixels along the
          specified `axis` are masked. By default, this is returned if `mask` is provided;
          use `returns` to override the default behavior.
        * `new_weights`: The weight array, equal to the sum of the weights of the elements
          that contributed to each pixel in `var_image`. By default, this is returned if
          `weights` is provided; use `returns` to override the default behavior. If
          `weights` is not provided, this is the integer number of unmasked pixels that
          contributed to each new pixel's value.

    Raises:
        ValueError: If `vartype` is not one of "biased", "unbiased", "frequency", or
            "reliability".
        ValueError: If any inputs are invalid or incompatible.
        ValueError: If `image` is empty (has zero size).
        TypeError: If `image` dtype is not numeric.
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
    (var_image, new_mask, new_weights) = _variance(image, mask, weights, info=info,
                                                   axis=axis, factors=factors,
                                                   vartype=vartype)
    return _check_return(var_image, new_mask, new_weights, info)


def _variance(image, mask, weights, info, axis, *, factors=None, vartype='reliability'):
    """Internal implementation of variance().

    Parameters:
        image (array): Image array.
        mask (array, optional): Boolean mask array, or None.
        weights (array, optional): Weight array, or None.
        info (_ImageInfo): The `_ImageInfo` object returned by `_check_image`.
        axis (tuple of ints): Resolved tuple of axis indices over which to operate.
        factors (array-like, optional): Optional extra weight factors applied along
            non-spatial axes.
        vartype (str, optional): The type of variance estimate; one of "biased",
            "unbiased", "frequency", or "reliability".

    Returns:
        A tuple (`var_image`, `new_mask`, `new_weights`).

    Raises:
        ValueError: If `vartype` is not a recognized value.
    """

    if vartype not in _VARTYPES:
        raise ValueError(f'unrecognized value for vartype: {vartype!r}')

    if info.fill_value is None:  # don't leave NaNs in the array unless that's intended
        info.fill_value = 0

    # Handle the case without leading factors
    if factors is None and _use_shortcuts():
        ddof = 0 if vartype == 'biased' else 1

        if mask is None and weights is None:
            # An under-populated reduction (count <= ddof, e.g. an unbiased variance of a
            # single sample) is undefined and yields NaN; suppress NumPy's "Degrees of
            # freedom <= 0" warning, as in the masked path below.
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                var_image = np.var(image, axis=axis, ddof=ddof)
            return (var_image, None, None)

        if weights is None:
            if not info.image_is_copy:
                image = image.copy()
            mask = np.broadcast_to(mask, image.shape)
            image[mask] = np.nan
            # Fully/under-populated slices yield NaN (expected); suppress the warning
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                var_image = np.nanvar(image, axis=axis, ddof=ddof)
            new_weights = info.pixel_area - np.sum(mask, axis=axis)
            # Under-populated slices have too few values for this estimator; mask them
            # by zeroing their weight so the result is consistent with the full path.
            new_weights[new_weights <= ddof] = 0
            return (var_image, None, new_weights)

    # Combine weights and factors, case by case...
    weights = _merge_weights(mask, weights, factors)

    # Handle the unweighted case
    if weights is None:
        denom = info.pixel_area
        mean = np.sum(image, axis=axis, keepdims=True) / denom
        sumsq = np.sum((image - mean)**2, axis=axis)
        if vartype != 'biased':
            denom -= 1
        if denom < 0:
            new_mask = np.ones(image.shape[-2:], dtype=np.bool_)
            return (sumsq, new_mask, None)
        return (sumsq / denom, None, None)

    # Move the selected axes to the front, then flatten them
    weights = _flatten_axes(weights, axis, shape=image.shape)
    image = _flatten_axes(image, axis)

    # Zero-weight elements (masked pixels, including NaNs folded into the mask by
    # `nans=True`) must not contribute. Replace them with 0 so that `0 * NaN` cannot
    # propagate NaN into the sums, matching the nanvar-based shortcut path.
    image = np.where(weights == 0, 0., image)

    # Determined the weighted variance. Zero-weight elements produce expected NaNs from
    # 0/0 divisions, so suppress the associated warnings.
    with np.errstate(invalid='ignore', divide='ignore'):
        new_weights = np.sum(weights, axis=0)
        image_sum = np.sum(image * weights, axis=0)
        mean = image_sum / new_weights              # zero-weight elements are NaN
        sumsq = np.sum(weights * (image - mean)**2, axis=0)

        if vartype == 'reliability':
            wsumsq = np.sum(weights**2, axis=0)
            denom = new_weights - wsumsq/new_weights
        elif vartype != 'biased':
            denom = new_weights - 1
        else:
            denom = new_weights

        new_weights[denom <= 0] = 0
        var_image = sumsq / denom
    return (var_image, None, new_weights)


def _box_variance(image, fshape, mask, weights, info, *, vartype='reliability'):
    """Implementation of variance_filter() for a rectangular footprint, using box sums.

    The memory required is proportional to the size of `image`, independent of the size
    of the footprint. The results match those of `_variance` applied to the windowed
    image, to within rounding error.

    The variance is computed from box sums of the weights `w`, of `w*d`, and of `w*d**2`,
    where `d` is the image minus the weighted mean of its layer. Subtracting this constant
    leaves the variance unchanged but limits the loss of precision in the difference
    `sum(w*d**2) - sum(w*d)**2 / sum(w)`. This difference, and the denominator of the
    "reliability" estimate, are set to zero where they are within rounding error of zero;
    for example, a window containing a single unmasked pixel always has zero variance, or
    is masked if the estimate is undefined.

    Parameters:
        image (array): Image array.
        fshape (tuple of two ints): Shape of the rectangular footprint.
        mask (array, optional): Boolean mask array, or None if unmasked.
        weights (array, optional): Weight array, or None.
        info (_ImageInfo): The `_ImageInfo` object returned by `_check_image`.
        vartype (str, optional): The type of variance estimate; one of "biased",
            "unbiased", "frequency", or "reliability".

    Returns:
        A tuple (`var_image`, None, `new_weights`).

    Raises:
        ValueError: If `vartype` is not a recognized value.
    """

    if vartype not in _VARTYPES:
        raise ValueError(f'unrecognized value for vartype: {vartype!r}')

    if info.fill_value is None:
        info.fill_value = 0

    dtype = image.dtype if weights is None else np.result_type(image.dtype, weights.dtype)

    # Zero the masked pixels, so NaNs and infinities among them cannot propagate, and
    # subtract the weighted mean of each layer, ignoring any unmasked non-finite values
    pixel_weights = _box_weights(image, mask, weights)
    image = np.where(pixel_weights == 0, np.float64(0.), image)    # always float64
    finite_weights = np.where(np.isfinite(image), pixel_weights, 0.)
    with np.errstate(invalid='ignore', divide='ignore'):
        offset = (np.sum(finite_weights * np.where(finite_weights == 0, 0., image),
                         axis=(-2, -1), keepdims=True)
                  / np.sum(finite_weights, axis=(-2, -1), keepdims=True))
    del finite_weights
    offset[~np.isfinite(offset)] = 0.
    image -= offset
    image[pixel_weights == 0] = 0.

    weighted = pixel_weights * image
    sum_w = _box_sum(pixel_weights, fshape)
    sum_wd = _box_sum(weighted, fshape)
    weighted *= image
    sum_wdd = _box_sum(weighted, fshape)
    del weighted

    # Each difference below is accurate to within a few rounding errors per summed pixel,
    # relative to its leading term; anything smaller is indistinguishable from zero.
    rtol = 4 * fshape[0] * fshape[1] * np.finfo(np.float64).eps
    with np.errstate(invalid='ignore', divide='ignore'):
        sumsq = sum_wdd - sum_wd * (sum_wd / sum_w)
        sumsq[sumsq <= rtol * sum_wdd] = 0.
        if vartype == 'reliability':
            denom = sum_w - _box_sum(pixel_weights**2, fshape) / sum_w
            denom[denom <= rtol * sum_w] = 0.
        elif vartype != 'biased':
            denom = sum_w - 1
        else:
            denom = sum_w
        var_image = (sumsq / denom).astype(dtype, copy=False)

    sum_w[denom <= 0] = 0
    if weights is None:
        return (var_image, None, np.rint(sum_w).astype(np.int64))
    return (var_image, None, sum_w.astype(weights.dtype, copy=False))


def variance_filter(image, footprint, *, mask=None, maskval=None, weights=None,
                    nans=False, vartype='reliability', returns=None, max_bytes=None):
    """Filter this image such that each new pixel contains the variance among the pixels
    within the specified footprint.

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
        nans (bool, optional): True to check `image` for NaNs and interpret them as masked
            values.
        vartype (str, optional): The type of the variance estimate:

            * "biased": The divisor used in the variance calculation is the number of
              unmasked items or the sum of the weights. This is equivalent to using
              `ddof=0` in `numpy.std()`.
            * "unbiased" or "frequency": The divisor is one less than that for the
              "biased" variance, providing an unbiased estimate. For uniform weights, this
              is equivalent to using `ddof=1` in `numpy.std()`. For non-uniform weights,
              this treats each weight factor as equivalent to the frequency or number of
              measurements with the associated value.
            * "reliability": This provides an unbiased estimate of the variance if
              `weights` and `factors` are interpreted as describing the relative
              trustworthiness or uncertainty in individual measurements. For an unweighted
              variance, this is equivalent to "unbiased".

            See further info here:
                https://en.wikipedia.org/wiki/Weighted_arithmetic_mean#Related_concepts

        returns (str, optional): Used to override the default quantity or quantities to
            return, one of "i" (image only), "im" (image and mask), "iw" (image and weight
            array), or "imw" (image, mask, and weight array).
        max_bytes (int, optional): Limit on the peak memory in bytes used by this call,
            overriding the limit set by `memory_limit` or `set_memory_limit`. If needed,
            the image is processed in smaller blocks to stay within the limit.

    Returns:
        `var_image` or (`var_image`[, `new_mask`][, `new_weights`]):

        * `var_image`: The floating-point variance array. If `image` is a MaskedArray,
          this will also be a MaskedArray. If `maskval` was specified, any masked
          pixels in this array will be filled with this value. Otherwise, if `nans`
          is True, masked pixels will be filled with NaN.
        * `new_mask`: The new mask array, True wherever all the pixels contributing to the
          image are masked. By default, this is returned if `mask` is provided; use
          `returns` to override the default behavior.
        * `new_weights`: The weight array, equal to the sum of the weights of the elements
          that contributed to each pixel in `var_image`. By default, this is returned if
          `weights` is provided; use `returns` to override the default behavior. If
          `weights` is not provided, this is the integer number of unmasked pixels that
          contributed to each new pixel's value.

    Raises:
        ValueError: If `vartype` is not one of "biased", "unbiased", "frequency", or
            "reliability".
        ValueError: If any inputs are invalid or incompatible.
        TypeError: If `image` dtype is not numeric.
        MemoryError: If the filter cannot be performed within the memory limit.
    """

    return _variance_filter(image, footprint, mask=mask, maskval=maskval,
                            weights=weights, nans=nans, vartype=vartype, returns=returns,
                            max_bytes=max_bytes, cost=_VARIANCE_FILTER_COST,
                            box_cost=_VARIANCE_BOX_COST)


def _variance_filter(image, footprint, *, mask, maskval, weights, nans, vartype, returns,
                     max_bytes, cost, box_cost):
    """Internal implementation of variance_filter(), with specified memory cost models
    so that callers doing extra work, such as stdev_filter(), can account for it.
    """

    image, mask, weights, info = _check_image(image, mask, maskval, weights, nans=nans,
                                              comps=False, floats=True, three=False,
                                              returns=returns)

    var_image, new_mask, new_weights = _apply_op_as_filter(_variance, image, footprint,
                                                           mask=mask, weights=weights,
                                                           info=info, cost=cost,
                                                           max_bytes=max_bytes,
                                                           box_op=_box_variance,
                                                           box_cost=box_cost,
                                                           vartype=vartype)
    return _check_return(var_image, new_mask, new_weights, info)

##########################################################################################
