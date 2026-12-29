import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Literal, cast

import numpy as np
import numpy.typing as npt
from pdslogger import PdsLogger
from scipy.fft import fft2, fftfreq, ifftshift, irfft, irfft2, next_fast_len, rfft, rfft2
from scipy.ndimage import binary_erosion, distance_transform_edt, gaussian_filter, sobel

from spindoctor.config import IMAGE_LOGGER, logged_section
from spindoctor.support.correlate_subpixel import (
    CROSS_POWER_WINDOW_HALF_WIDTH_PX,
    HIGHPASS_SIGMA_PX,
    NCC_QUADRATIC_MAX_SHIFT_PX,
    SUBPIXEL_REFINEMENTS,
    SubpixelRefinement,
    ncc_quadratic_vertex,
    ncc_vertex_window_steps,
)
from spindoctor.support.filters import read_weighted_blur
from spindoctor.support.image import crop_center, normalize_array, pad_top_left, real_ifft2
from spindoctor.support.misc import mad_std
from spindoctor.support.types import NDArrayBoolType, NDArrayComplexType, NDArrayFloatType

# Floor for masked NCC denominators and weight sums (avoid divide-by-zero).
_NCC_EPS = 1e-12

# The smallest fraction of a Gaussian's weight that must fall on read pixels for a
# blurred value to count.  Below it the blurred value rests on too little data and is
# unread.  The pyramid's decimated grid uses 0.5: a coarse pixel is read when at least
# half of its footprint is.  The sub-pixel refinement's filters use 0.25, which keeps
# a read pixel half a sigma inside a read region while still dropping one whose
# neighbors are almost all unread.  correlate.py has no configuration section of its
# own, so these two are module constants.
_PYRAMID_READ_WEIGHT_MIN = 0.5
_REFINE_READ_WEIGHT_MIN = 0.25

# ==============================================================
# Small utilities
# ==============================================================


def gradient_magnitude(arr: NDArrayFloatType) -> NDArrayFloatType:
    """Sobel gradient magnitude.

    Emphasizes edges over flat interior regions, which is what you want when
    the raw-intensity NCC has a broad plateau -- e.g., a lit body disc that
    overflows the FOV, where interior brightness is near-uniform and the only
    unique-alignment signal lies at the limb.

    Parameters:
        arr: 2-D input array.

    Returns:
        Same-shape gradient-magnitude array, as ``float64``.
    """
    a = np.asarray(arr, np.float64)
    gx = sobel(a, axis=1, mode='constant', cval=0.0)
    gy = sobel(a, axis=0, mode='constant', cval=0.0)
    return cast(NDArrayFloatType, np.hypot(gx, gy))


def sensor_gradient_magnitude(
    image: NDArrayFloatType, data_mask: NDArrayBoolType | None
) -> tuple[NDArrayFloatType, NDArrayBoolType | None]:
    """Sobel gradient magnitude of an image, measured only from sensor data.

    The Sobel kernel at a pixel reads its eight neighbors.  At the boundary of the
    sensor the neighbors on one side lie in the zero-filled margin, so the gradient
    there measures the step from the sensor's background level down to zero rather
    than any edge in the scene.  On a frame with a background above zero that step
    draws a bright line around the sensor, and a gradient template's limb can lock
    onto it: on a frame with no signal at all the line was the only structure, and a
    body's limb matched it at the shift that laid the limb on the sensor's edge.  So
    the gradient is kept only where the kernel reads sensor pixels alone, and the
    returned data mask is shrunk to match, so that the masked NCC leaves the pixels it
    drops out of its sums rather than reading them as a gradient of zero.

    Parameters:
        image: 2-D image.
        data_mask: Where ``image`` holds sensor data, the shape of ``image``, or
            ``None`` when every pixel does.

    Returns:
        The gradient magnitude, zero wherever the kernel reads a pixel outside
        ``data_mask``, and the mask of the pixels where it is measured: ``data_mask``
        shrunk by one pixel, or ``None`` when ``data_mask`` is ``None``.
    """
    grad = gradient_magnitude(image)
    if data_mask is None:
        return grad, None
    # The sensor-edge line was the disc correlation's only structure on noise-only
    # frames, which it then reported as a success (#1065).
    measured = cast(
        NDArrayBoolType,
        binary_erosion(np.asarray(data_mask, bool), structure=np.ones((3, 3), bool)),
    )
    return cast(NDArrayFloatType, np.where(measured, grad, 0.0)), measured


def ncc_at_shift(
    image: NDArrayFloatType,
    model: NDArrayFloatType,
    mask: NDArrayBoolType,
    shift_vu: tuple[int, int],
    *,
    data_mask: NDArrayBoolType,
) -> float:
    """Return the masked NCC of an image and a model at one whole-pixel shift.

    The value is the one the masked NCC surface holds at that shift: the Pearson
    correlation of the image and the model over the pixels where the shifted model
    mask meets the data mask.

    Parameters:
        image: The image surface.
        model: The model surface, the shape of ``image``.
        mask: The model mask, the shape of ``model``.
        shift_vu: The ``(dv, du)`` displacement that carries the model onto the image.
        data_mask: Where ``image`` holds data, the shape of ``image``.

    Returns:
        The correlation, or NaN when fewer than two pixels overlap or either side is
        constant over the overlap.
    """
    dv, du = shift_vu
    rows, cols = np.nonzero(mask)
    img_rows, img_cols = rows + dv, cols + du
    height, width = image.shape
    inside = (img_rows >= 0) & (img_rows < height) & (img_cols >= 0) & (img_cols < width)
    rows, cols = rows[inside], cols[inside]
    img_rows, img_cols = img_rows[inside], img_cols[inside]
    measured = data_mask[img_rows, img_cols]
    if np.count_nonzero(measured) < 2:
        return math.nan
    a = np.asarray(image, np.float64)[img_rows[measured], img_cols[measured]]
    b = np.asarray(model, np.float64)[rows[measured], cols[measured]]
    a = a - a.mean()
    b = b - b.mean()
    denom = math.sqrt(float(np.dot(a, a)) * float(np.dot(b, b)))
    if denom == 0.0:
        return math.nan
    return float(np.dot(a, b)) / denom


def int_to_signed(idx: int, size: int) -> int:
    """Map ``[0 .. size-1]`` argmax index to a signed displacement coordinate.

    Parameters:
        idx: Peak index from correlation search in ``[0, size)``.
        size: FFT / correlation length (modulus for wrapping).

    Returns:
        ``int`` signed offset equivalent to ``idx`` when ``idx < size // 2``, else
        ``idx - size`` (negative branch for peaks in the second half).
    """
    return idx if idx < size // 2 else idx - size


def quality_rank_key(quality: float) -> float:
    """Return a key that ranks a correlation quality, with NaN at the bottom.

    Every comparison with NaN is False.  If ``max()``, ``sorted()``, or ``>`` ranks
    raw qualities, a NaN wins or loses depending only on where it sits in the input.
    This key maps NaN to ``-inf``, which puts it at the bottom, level with ``-inf``.
    Every other quality keeps its own value, so the ranking among those qualities,
    ties included, does not change.  The key treats a NaN from any quality metric
    (PSR, PMR, or PER) the same way.  For example, the PSR is NaN when every valid
    shift lies within the guard radius of the peak.  A NaN quality makes a result
    spurious.

    Parameters:
        quality: A candidate's quality score (PSR, PMR, or PER).

    Returns:
        ``-inf`` when ``quality`` is NaN, else ``quality`` as a ``float``.
    """
    q = float(quality)
    return -math.inf if math.isnan(q) else q


def _crop_circular(
    surface: NDArrayFloatType,
    image_shape: tuple[int, int],
    model_shape: tuple[int, int],
) -> NDArrayFloatType:
    """Lay out a linear correlation surface at the period ``image + model``.

    ``surface`` is the circular correlation of a zero-padded image and model at a
    transform length of at least ``image + model`` on each axis.  Along an axis of
    length ``n``, index ``j`` holds lag ``j`` for small ``j`` and lag ``j - n`` near
    the far end, and only the lags from ``-(model - 1)`` to ``image - 1`` have any
    overlap.  The result holds those same values at the period ``m = image +
    model``: index ``j`` holds lag ``j`` when ``j < image`` and lag ``j - m``
    otherwise.  That is where a transform of length ``m`` puts each overlapping lag,
    so the result is the surface such a transform produces, up to rounding.

    Parameters:
        surface: Circular correlation surface, at least ``image + model`` on each
            axis.
        image_shape: Shape of the unpadded image.
        model_shape: Shape of the unpadded model.

    Returns:
        The surface at the period ``image + model``; ``surface`` itself when it is
        already that shape.
    """
    shape = (image_shape[0] + model_shape[0], image_shape[1] + model_shape[1])
    if surface.shape == shape:
        return surface
    index = [
        np.concatenate((np.arange(image_len), np.arange(full - model_len, full)))
        for full, image_len, model_len in zip(surface.shape, image_shape, model_shape, strict=True)
    ]
    return surface[np.ix_(index[0], index[1])]


# ==============================================================
# Fourier helpers
# ==============================================================


def fourier_shift(img: NDArrayFloatType, dy: float, dx: float) -> NDArrayFloatType:
    """Subpixel shift via Fourier shift theorem (positive = down/right)."""
    fy = fftfreq(img.shape[0])[:, None]
    fx = fftfreq(img.shape[1])[None, :]
    phase = np.exp(-2j * np.pi * (dy * fy + dx * fx))
    return real_ifft2(fft2(img) * phase)


def upsampled_dft(
    X: NDArrayComplexType,
    up_factor: int,
    region_sz: tuple[int, int],
    offsets: tuple[int, int],
) -> NDArrayComplexType:
    """Localized upsampled DFT.

    From Guizar-Sicairos, 2008. "Efficient subpixel image registration via cross-correlation."
    Optics Leters, 33(2):156-158
    """
    X_v_size, X_u_size = X.shape
    region_v, region_u = region_sz
    oy, ox = offsets
    ky = ifftshift(np.arange(X_v_size))
    kx = ifftshift(np.arange(X_u_size))
    a = np.arange(region_v) - oy
    b = np.arange(region_u) - ox
    j2pi = 1j * 2.0 * np.pi
    # Use +j sign to evaluate localized inverse DFT samples (consistent with ifft).
    Er = np.exp((j2pi / (X_v_size * up_factor)) * (a[:, None] @ ky[None, :]))
    Ec = np.exp((j2pi / (X_u_size * up_factor)) * (kx[:, None] @ b[None, :]))
    return cast(NDArrayComplexType, Er @ X @ Ec)


# ==============================================================
# Masked NCC (linear correlation via padding)
# ==============================================================


# Default overlap and variance floors for the bi-directional masked NCC
# (only used when ``data_mask`` is provided).  ``w_frac_min`` rejects
# shifts whose effective-overlap weight w(s) is less than this fraction of
# max(w); ``var_frac_min`` similarly rejects shifts where the image or
# model variance under the mask is a tiny fraction of the best case, which
# is where floating-point noise in the denominator would otherwise produce
# spurious |NCC| >> 1.  The overlap fraction is a ratio of integers because
# the overlap is a whole-number count and is compared against it exactly.
_NCC_BIDIR_W_FRAC_MIN: Fraction = Fraction(3, 10)
_NCC_BIDIR_VAR_FRAC_MIN: float = 0.1


def _correlate_from_spectra(
    spectrum_a: NDArrayComplexType,
    spectrum_b: NDArrayComplexType,
    shape: tuple[int, int],
) -> NDArrayFloatType:
    """Shift-wise correlation of two real fields, from their half spectra.

    ``irfft2(A * conj(B))`` is the cross-correlation of the fields ``A`` and
    ``B`` came from.  Two things about computing it this way matter as much as
    the arithmetic on a wide-margin frame, where one of these surfaces is the
    largest array in the process.

    The fields are real, so half of a full spectrum is the conjugate of the
    other half and carrying it costs a copy of every transform.  And the result
    is real by construction, so taking ``np.real`` of a full inverse transform
    yields a strided view that keeps a complex array of twice its size alive for
    as long as the surface is needed; a half-spectrum inverse returns the
    contiguous real array directly.

    Parameters:
        spectrum_a: Half spectrum of the left field.
        spectrum_b: Half spectrum of the right field, conjugated here.
        shape: Shape of the fields.  A half spectrum does not record whether
            the transformed axis had an even or odd length, so the inverse
            has to be told.

    Returns:
        The correlation surface, of ``shape``.
    """
    # The conjugate is taken into a copy and multiplied in place, so one
    # transform-sized temporary reaches the inverse rather than two.  A copy
    # is needed at all only because callers reuse the right-hand spectrum:
    # the mask's is correlated against twice and the data mask's three times.
    product = np.conj(spectrum_b)
    product *= spectrum_a
    return cast(NDArrayFloatType, irfft2(product, shape))


def masked_ncc(
    image: NDArrayFloatType,
    model: NDArrayFloatType,
    mask: NDArrayBoolType,
    data_mask: NDArrayBoolType | None = None,
) -> tuple[NDArrayFloatType, NDArrayFloatType]:
    """Masked normalized cross-correlation surface between image and model.

    Computes shift-wise NCC (Pearson r) using FFT-based sums. Also
    returns the unnormalized NCC numerator (mean-subtracted
    covariance) as a diagnostic.

    The NCC surface contains values in [-1, 1] at every shift where
    the mask overlaps non-constant image content, and is the
    primary peak-selection surface: it is invariant to the image
    variance under the shifted mask and therefore does not suffer
    from the "scale bias" that causes the numerator to prefer shifts
    where the fixed template mask straddles bright/dark boundaries
    in the image (e.g., the limb of a Lambert-shaded body disc).
    The numerator surface scales with sqrt(image-variance-under-mask)
    times the NCC, which is useful as a sanity check but must not
    be used for peak finding when the template is dense.

    Parameters:
        image: Padded image array.
        model: Padded model array (same shape as image).
        mask: Padded boolean mask (same shape as image).  True where
            model pixels are valid.
        data_mask: Optional padded boolean mask indicating where
            ``image`` contains real sensor data (True) versus
            zero-padded margin (False).  When provided, the NCC is
            computed in its bi-directional form so that pixel pairs
            where the shifted model mask straddles zero-padded image
            pixels do not bias the normalization.  This removes the
            edge-ridge artifact that otherwise appears at
            ``|dV| = extfov_margin_v`` when the body model extends
            into the extfov margin.  When ``None``, the standard
            (single-mask) NCC formula is used.

    Returns:
        Tuple of (ncc, numerator) arrays, each with the same shape
        as the inputs.  ``ncc`` is the Pearson-r surface used for
        peak localization; ``numerator`` is the mean-subtracted
        cross-covariance (unnormalized) returned as a diagnostic.
        When ``data_mask`` is provided, shifts with degenerate
        overlap or variance are set to ``-inf`` in the NCC surface.
    """
    ref_shape = image.shape
    if image.shape != model.shape or image.shape != mask.shape:
        raise ValueError(
            'masked_ncc: image, model, and mask must have the same shape; '
            f'got image {image.shape}, model {model.shape}, mask {mask.shape}.'
        )
    if data_mask is not None and data_mask.shape != ref_shape:
        raise ValueError(
            'masked_ncc: data_mask must match image shape '
            f'{ref_shape}; got data_mask {data_mask.shape}.'
        )
    if data_mask is not None:
        return _masked_ncc_bidir(image, model, mask, data_mask)

    image = np.asarray(image, np.float64)
    model = np.asarray(model, np.float64)
    mask_f = np.asarray(mask, np.float64)
    shape = cast(tuple[int, int], image.shape)

    sum_w: float = float(np.sum(mask))
    safe_w = sum_w + _NCC_EPS

    # Shift-wise sums via FFT.  Each spectrum is built where it is first needed
    # and dropped at its last use, so the transforms do not all overlap.
    mask_fft = rfft2(mask_f)
    image2_fft = rfft2(image**2)
    sum_i2w = _correlate_from_spectra(image2_fft, mask_fft, shape)
    del image2_fft
    image_fft = rfft2(image)
    sum_iw = _correlate_from_spectra(image_fft, mask_fft, shape)
    del mask_fft
    model_mask_fft = rfft2(model * mask_f)
    sum_imw = _correlate_from_spectra(image_fft, model_mask_fft, shape)
    del image_fft, model_mask_fft

    # Model stats (constant over shifts)
    sum_mw: float = float(np.sum(model * mask_f))
    mean_m: float = sum_mw / safe_w
    ssd_mw: float = float(np.sum(((model - mean_m) * mask_f) ** 2)) + _NCC_EPS

    # Shift-wise image mean
    mean_i = sum_iw / safe_w

    # Numerator: sum of (I - mean_I)(M - mean_M) * W over the mask
    num = sum_imw - mean_i * sum_mw

    # Denominator: sqrt( SSD_I(s) * SSD_M )
    # Epsilon inside the sqrt so the floor is sqrt(_NCC_EPS) rather than
    # _NCC_EPS; this prevents floating-point noise in the numerator from
    # producing |NCC| >> 1 at shifts where the image variance is zero.
    ssd_iw = sum_i2w - sum_iw**2 / safe_w
    ssd_iw[ssd_iw < 0] = 0.0
    denom = np.sqrt(ssd_iw * ssd_mw + _NCC_EPS)

    ncc = num / denom
    return ncc, num


def _masked_ncc_bidir(
    image: NDArrayFloatType,
    model: NDArrayFloatType,
    mask: NDArrayBoolType,
    data_mask: NDArrayBoolType,
) -> tuple[NDArrayFloatType, NDArrayFloatType]:
    """Bi-directional (data-mask aware) masked NCC; see :func:`masked_ncc`.

    The weight at shift s is w(s) = sum_i data_mask(i) * mask(i - s) rather
    than a constant sum(mask); image and model statistics under the mask are
    computed likewise with data_mask(i) as a per-pixel inclusion factor.
    This eliminates the zero-padding bias that drives a spurious peak at
    ``|dV| = extfov_margin_v`` when the model extends into the padded
    margin.  Shifts with small overlap or degenerate variance are set to
    ``-inf`` so that peak finding does not chase floating-point noise.
    """
    # The sums below assume the image is zero outside the data mask, so that is
    # enforced here rather than left to each caller (a downsampled pyramid
    # level or a window's nonzero exterior fill would otherwise leak in).
    image = np.where(data_mask, np.asarray(image, np.float64), 0.0)
    model = np.asarray(model, np.float64)
    mask_f = mask.astype(np.float64)
    dmask_f = data_mask.astype(np.float64)
    shape = cast(tuple[int, int], image.shape)

    # Six shift-sum surfaces have to exist together for the normalization
    # below, and on a wide-margin frame each is the largest array in the
    # process.  Everything on the way to them is therefore built where it is
    # first needed and dropped at its last use, so no spectrum outlives the
    # surface it produces.
    dmask_fft = rfft2(dmask_f)
    del dmask_f
    mask_fft = rfft2(mask_f)

    # Effective overlap weight at each shift: the number of pixels inside both
    # the shifted mask and the data mask.  The transforms deliver it with
    # rounding error (251.99999999999994 for 252), and a shift whose count sits
    # exactly on the floor would then fall on either side of it depending on
    # the FFT library, the transform length, or the CPU.  Rounding to the whole
    # count first, and taking the floor in integer arithmetic as the smallest
    # count that is at least the fraction of the largest, makes the test exact.
    # A shift whose overlap equals the floor is valid.  At least one pixel must
    # overlap, so a frame where nothing overlaps anywhere has no valid shift.
    w_d = _correlate_from_spectra(dmask_fft, mask_fft, shape)
    np.rint(w_d, out=w_d)
    w_d_max = int(w_d.max())
    w_min = max(math.ceil(_NCC_BIDIR_W_FRAC_MIN * w_d_max), 1)
    overlap_ok = w_d >= w_min

    # Shift-wise sums.  ``image`` has been zeroed outside data_mask, so the
    # I*mask and I^2*mask sums are equivalent to dmask*I*mask and
    # dmask*I^2*mask respectively.
    # The squared-image spectrum goes first and is dropped before the image's
    # own is built.  Built the other way round the two overlap, and with the
    # data-mask and mask spectra still live that is four at once rather than
    # the three this ordering exists to hold.
    image2_fft = rfft2(image * image)
    sum_i2w = _correlate_from_spectra(image2_fft, mask_fft, shape)
    del image2_fft
    image_fft = rfft2(image)
    sum_iw = _correlate_from_spectra(image_fft, mask_fft, shape)
    del mask_fft

    model_mask_fft = rfft2(model * mask_f)
    sum_imw = _correlate_from_spectra(image_fft, model_mask_fft, shape)
    del image_fft
    # Model stats are shift-dependent because dmask selects which model
    # pixels participate at each shift.
    sum_mw = _correlate_from_spectra(dmask_fft, model_mask_fft, shape)
    del model_mask_fft

    # Squared and masked in place, one field-sized temporary rather than two,
    # and dropped before the correlation rather than held across it: a name
    # bound to it here would outlive the expression that built it and stand
    # beside the six surfaces at their own peak.
    model2_mask = model * model
    model2_mask *= mask_f
    model2_fft = rfft2(model2_mask)
    del model2_mask, mask_f
    sum_m2w = _correlate_from_spectra(dmask_fft, model2_fft, shape)
    del dmask_fft, model2_fft

    # The normalization from here down writes into surfaces that have just
    # stopped being needed rather than allocating a new one per step, because
    # a step allocates as much as a whole surface and there are a dozen of
    # them.  An accepted shift divides by its exact count.  A rejected shift's
    # score is discarded, but its spreads still enter the largest spread that
    # the variance floor below is drawn from, so its divisor sets where that
    # floor sits.  Rejected shifts therefore divide by the fraction of the
    # largest overlap, which keeps the floor where it has always been;
    # dividing them by their own counts would change which shifts pass it.
    # The variance floor's dependence on rejected lags is #997.
    safe_w = w_d
    w_floor = max(float(_NCC_BIDIR_W_FRAC_MIN) * w_d_max, _NCC_EPS)
    np.copyto(safe_w, w_floor, where=~overlap_ok)

    mean_i = sum_iw / safe_w
    num = sum_imw
    num -= mean_i * sum_mw
    del mean_i

    ssd_iw = sum_i2w
    scratch = sum_iw * sum_iw
    scratch /= safe_w
    ssd_iw -= scratch
    np.maximum(ssd_iw, 0.0, out=ssd_iw)
    del sum_iw

    ssd_mw = sum_m2w
    scratch = sum_mw * sum_mw
    scratch /= safe_w
    ssd_mw -= scratch
    np.maximum(ssd_mw, 0.0, out=ssd_mw)
    del scratch, sum_mw, safe_w

    # Reject shifts where the image or model has near-constant content
    # under the effective mask; their NCC is dominated by floating-point
    # noise in the denominator.
    ssd_i_max = float(ssd_iw.max())
    ssd_m_max = float(ssd_mw.max())
    valid = (ssd_iw > _NCC_BIDIR_VAR_FRAC_MIN * ssd_i_max) & (
        ssd_mw > _NCC_BIDIR_VAR_FRAC_MIN * ssd_m_max
    )
    valid &= overlap_ok

    denom = ssd_iw
    denom *= ssd_mw
    np.sqrt(denom, out=denom)
    np.maximum(denom, _NCC_EPS, out=denom)
    del ssd_mw

    ncc = num / denom
    del denom
    # Mathematically |NCC| <= 1; floating-point error can push it slightly
    # above, so clamp before invalidating.
    np.clip(ncc, -1.0, 1.0, out=ncc)
    ncc[~valid] = -np.inf
    return ncc, num


@dataclass(frozen=True)
class _PaddedNcc:
    """The masked NCC surface of one image and model, with the padded inputs behind it.

    Parameters:
        image_pad: The image, zero-padded at the bottom and right to the transform
            shape.
        model_pad: The model, padded the same way.
        mask_pad: The model mask, padded the same way.
        corr: The NCC surface at the period ``image + model`` on each axis, laid out
            as :func:`_crop_circular` describes.
    """

    image_pad: npt.NDArray[np.float64]
    model_pad: npt.NDArray[np.float64]
    mask_pad: NDArrayBoolType
    corr: NDArrayFloatType


def _padded_ncc_surface(
    image: NDArrayFloatType,
    model: NDArrayFloatType,
    mask: NDArrayBoolType,
    *,
    data_mask: NDArrayBoolType | None,
) -> _PaddedNcc:
    """Compute the linear masked NCC surface of an image and a model.

    Parameters:
        image: The image surface, unpadded.
        model: The model surface, unpadded.
        mask: The model mask, the shape of ``model``.
        data_mask: Where ``image`` holds sensor data, the shape of ``image``, or
            ``None``; see :func:`masked_ncc`.

    Returns:
        The surface and the padded arrays it was computed from.
    """
    model_h, model_w = model.shape
    image_h, image_w = image.shape
    # The correlation is linear rather than circular once each axis is at least
    # image + model long, and padding further only adds lags at which image and
    # model do not overlap.  The NCC transforms are therefore run at the next
    # length with small prime factors, which is several times faster than an
    # arbitrary image + model length (#912), and the surface is cropped back to
    # image + model so its lags, the peak search, and the quality statistics are
    # those of an unrounded transform.  A half-spectrum transform is real only
    # along its last axis and complex along the first, and each axis gets the
    # length that is fast for its kind of transform.
    fft_h = next_fast_len(image_h + model_h)
    fft_w = next_fast_len(image_w + model_w, real=True)

    image_pad = pad_top_left(np.asarray(image, np.float64), fft_h, fft_w)
    model_pad = pad_top_left(np.asarray(model, np.float64), fft_h, fft_w)
    mask_pad = pad_top_left(mask, fft_h, fft_w)
    data_mask_pad: NDArrayBoolType | None = None
    if data_mask is not None:
        data_mask_pad = pad_top_left(data_mask.astype(bool), fft_h, fft_w)

    corr_fft, corr_num = masked_ncc(image_pad, model_pad, mask_pad, data_mask=data_mask_pad)
    # The numerator is a diagnostic that peak selection deliberately does not
    # use (see masked_ncc); holding the name would keep a full-size surface
    # alive through the candidate evaluations that follow.
    del corr_num
    corr = _crop_circular(corr_fft, (image_h, image_w), (model_h, model_w))
    return _PaddedNcc(image_pad=image_pad, model_pad=model_pad, mask_pad=mask_pad, corr=corr)


# ==============================================================
# Peak metrics & selection
# ==============================================================


def _wrapped_distance_sq(shape: tuple[int, int], rc: tuple[int, int]) -> NDArrayFloatType:
    """Squared distance of every cell of a circular surface from one cell.

    A correlation surface is circular, so the distance along each axis is taken the
    short way round: a cell in the last row is one row from a cell in the first.

    Parameters:
        shape: Shape of the surface.
        rc: Row and column of the cell distances are measured from.

    Returns:
        Array of ``shape`` holding the squared wrapped distance in pixels.
    """
    rows, cols = np.ogrid[: shape[0], : shape[1]]
    dv = np.abs(rows - rc[0])
    dv = np.minimum(dv, shape[0] - dv)
    du = np.abs(cols - rc[1])
    du = np.minimum(du, shape[1] - du)
    return cast(NDArrayFloatType, dv**2 + du**2)


def psr_metric(corr: NDArrayFloatType, rc: tuple[int, int], guard: int = 5) -> float:
    """Peak-to-sidelobe ratio of one peak of a circular correlation surface.

    The sidelobe is every finite value farther than ``guard`` pixels from the peak,
    with distances taken around the surface's edges, so a peak near zero shift has
    its whole neighborhood excluded, including the part that wraps to the far side.

    Parameters:
        corr: 2-D circular correlation surface.
        rc: Row and column of the peak.
        guard: Radius in pixels of the neighborhood excluded from the sidelobe.

    Returns:
        ``(peak - mean(sidelobe)) / std(sidelobe)``, or NaN when no finite value lies
        outside the guard radius.
    """
    row, col = rc
    peak = corr[row, col]
    # Wrapped distances: a peak within ``guard`` of zero shift would otherwise
    # leave its wrapped lobe in the sidelobe (#930).
    mask = _wrapped_distance_sq(corr.shape, rc) > guard**2
    bg = corr[mask]
    # Exclude invalidated-shift sentinels (-inf) before computing background stats;
    # otherwise ``bg.mean()`` collapses to -inf and PSR becomes NaN.
    bg = bg[np.isfinite(bg)]
    if bg.size == 0:
        return float('nan')
    return float((peak - bg.mean()) / (bg.std() + 1e-12))


def pmr_metric(corr: NDArrayFloatType, peak_val: float) -> float:
    finite = corr[np.isfinite(corr)]
    if finite.size == 0:
        return float('nan')
    return float(peak_val / (finite.mean() + 1e-12))


def per_metric(corr: NDArrayFloatType, peak_val: float) -> float:
    finite = corr[np.isfinite(corr)]
    if finite.size == 0:
        return float('nan')
    return float(peak_val / (np.sqrt(np.sum(finite**2)) + 1e-12))


def nms_topk(
    corr: NDArrayFloatType,
    k: int = 5,
    radius: int = 5,
    max_offset_vu: tuple[int, int] | None = None,
) -> list[tuple[int, int, float]]:
    """Non-maximum suppression to get top-k peaks.

    Parameters:
        corr: 2-D correlation surface (V x U).
        k: Maximum number of peaks to return.
        radius: Suppression radius around each selected peak in pixels.
        max_offset_vu: If given, only positions whose signed offset
            satisfies ``|dV| < max_offset_vu[0]`` and
            ``|dU| < max_offset_vu[1]`` are eligible (strict inequality:
            peaks at the exact window boundary are excluded because they
            signal a clipped search and cannot be trusted; the pyramid
            driver additionally marks a final peak as at the edge when a
            higher neighbor lies on or beyond the boundary; a higher
            neighbor inside the window does not count).
            Signed offsets are derived from the
            FFT-convention wrap-around used by :func:`int_to_signed`.

    The surface is circular, so the suppression distance is taken around its edges:
    a peak near zero shift suppresses its neighbors on the far side of the array too,
    and is not returned again as a separate peak there.

    Returns:
        List of ``(row, col, value)`` tuples for up to ``k`` peaks.
    """
    corr_v, corr_u = corr.shape
    work = corr.copy()
    if max_offset_vu is not None:
        max_v, max_u = max_offset_vu
        rows = np.arange(corr_v)
        cols = np.arange(corr_u)
        # Signed offsets via FFT wrap-around convention (same as int_to_signed).
        signed_rows = np.where(rows < corr_v // 2, rows, rows - corr_v)
        signed_cols = np.where(cols < corr_u // 2, cols, cols - corr_u)
        work[np.abs(signed_rows) >= max_v, :] = -np.inf
        work[:, np.abs(signed_cols) >= max_u] = -np.inf
    peaks: list[tuple[int, int, float]] = []
    if not np.any(np.isfinite(work)):
        return peaks
    for _ in range(k):
        idx = int(np.argmax(work))
        v = float(work.flat[idx])
        if not np.isfinite(v):
            break
        row_i, col_i = np.unravel_index(idx, work.shape)
        row, col = int(row_i), int(col_i)
        peaks.append((row, col, v))
        # Wrapped distances, so a peak near zero shift is not found again as its
        # own wrap-around duplicate on the far side of the surface (#930).
        work[_wrapped_distance_sq(work.shape, (row, col)) <= radius**2] = -np.inf
    return peaks


# ==============================================================
# Matched-filter (peak-curvature) covariance
# ==============================================================

# Lower bound on the number of statistically independent samples the
# residual is allowed to represent.  The residual over the template
# support is spatially correlated (camera PSF, anti-alias blur, the
# sub-pixel refine low-pass, and coherent silhouette / photometric model
# error), so a template covering thousands of pixels carries far fewer
# independent constraints than its pixel count.  The correlation-area
# inflation divides the effective sample count by the residual's
# correlation area; this floor keeps a near-constant residual (whose
# measured correlation area approaches the whole patch) from collapsing
# the effective count to a value that would drive the covariance to
# infinity.
_MIN_EFFECTIVE_SAMPLES: float = 4.0


def _residual_correlation_area(
    resid: NDArrayFloatType, read: NDArrayBoolType | None = None
) -> float:
    """Estimate the residual's spatial correlation area in pixels.

    The matched-filter Cramer-Rao bound assumes white (per-pixel
    independent) noise.  A rendered-template residual is not white: the
    camera PSF, the anti-alias and sub-pixel-refine low-pass filters, and
    -- most importantly -- coherent model error (a silhouette or
    photometric mismatch spread across the whole body) correlate
    neighboring residual pixels.  The number of statistically independent
    samples is therefore ``N_pixels / A_c`` where ``A_c`` is the
    correlation area returned here, and the white-noise covariance must be
    inflated by ``A_c`` to reflect the true information content.

    ``A_c`` is estimated as the product of per-axis correlation lengths,
    each the integral of the residual's normalized autocorrelation over
    its central positive lobe (``1 + 2 * sum_{k>=1} rho(k)`` truncated at
    the first non-positive lag).  A white residual yields ``A_c ~ 1``; a
    residual correlated over ``L`` pixels per axis yields ``A_c ~ L**2``.

    Only read pixels enter.  The mean is taken over them, and each lag's
    autocorrelation sums the products of read pairs and divides by the number of
    read pairs at that lag, so a gap in the image neither adds a zero residual to
    the statistic nor shortens the correlation length.  A lag with no read pair
    ends the lobe.

    Parameters:
        resid: 2-D residual field (image minus aligned model), any scale.  Its
            values at unread pixels are not used.
        read: Where ``resid`` was read, the shape of ``resid``, or ``None`` when
            every pixel was.

    Returns:
        Correlation area in pixels, floored at ``1.0``.
    """
    r = np.asarray(resid, np.float64)
    if read is None:
        read = np.ones(r.shape, bool)
    read_count = int(np.count_nonzero(read))
    if read_count == 0:
        return 1.0
    r = np.where(read, r - float(r[read].mean()), 0.0)
    if float(np.sum(r * r)) / read_count <= 1e-30:
        return 1.0
    read_f = read.astype(np.float64)

    def _lagged_sum(field: NDArrayFloatType, axis: int) -> NDArrayFloatType:
        """Return the circular autocorrelation sum over lags, summed along the other axis."""
        n = field.shape[axis]
        spec = rfft(field, axis=axis)
        power = (spec * np.conj(spec)).real
        return cast(NDArrayFloatType, irfft(power, n=n, axis=axis).sum(axis=1 - axis))

    def _axis_length(axis: int) -> float:
        n = r.shape[axis]
        if n < 3:
            return 1.0
        # The per-lag average over the read pairs: the sum of the products of every
        # read pair at the lag, over the number of read pairs at it.
        autocorr_1d = _lagged_sum(r, axis)
        pairs = np.rint(_lagged_sum(read_f, axis))
        if pairs[0] <= 0.0:
            return 1.0
        zero_lag = float(autocorr_1d[0]) / float(pairs[0])
        if zero_lag <= 0.0:
            return 1.0
        length = 1.0
        for k in range(1, n // 2):
            if pairs[k] <= 0.0:
                break
            rho_k = float(autocorr_1d[k]) / float(pairs[k]) / zero_lag
            if rho_k <= 0.0:
                break
            length += 2.0 * rho_k
        return max(length, 1.0)

    area = _axis_length(0) * _axis_length(1)
    # Never claim fewer than a handful of independent samples: cap the area
    # so the effective count N_pixels / A_c stays at or above the floor.
    max_area = max(read_count / _MIN_EFFECTIVE_SAMPLES, 1.0)
    return float(min(max(area, 1.0), max_area))


def matched_filter_covariance(
    model_aligned: NDArrayFloatType,
    sigma_n: float,
    *,
    correlation_area: float = 1.0,
    read: NDArrayBoolType | None = None,
) -> NDArrayFloatType:
    """Peak-curvature (matched-filter) covariance of a 2-D translation fit.

    For a template ``M`` aligned to an image ``I = M(x - s) + n`` the shift
    ``s`` maximum-likelihood estimate has Fisher information ``F_ab =
    (1 / sigma_n**2) * sum_x (dM/dx_a)(dM/dx_b)`` and covariance
    ``F**-1 = sigma_n**2 * inv(sum grad M grad M^T)``.

    Two properties are essential for the reported sigma to track the true
    error and are the reason this replaces the previous derivation:

    - **Unit consistency.**  ``sigma_n`` and the gradients of ``M`` must be
      measured on the same intensity scale, or the covariance scales with
      the (arbitrary) template amplitude.  The caller passes a residual
      noise ``sigma_n`` computed on the zero-mean, unit-std normalized
      image and model; this function must therefore receive the *same*
      normalized model so ``grad M`` shares that scale.  Passing the raw
      template here (whose amplitude can be thousands of DN) shrinks the
      covariance by the template variance and is the miscalibration this
      derivation corrects.
    - **Effective sample count.**  ``correlation_area`` inflates the
      white-noise bound by the residual's spatial correlation area so
      correlated model error is not counted as thousands of independent
      constraints (see :func:`_residual_correlation_area`).

    Parameters:
        model_aligned: The aligned template on the *same normalized scale*
            as the residual from which ``sigma_n`` was measured.
        sigma_n: Residual noise standard deviation on that normalized
            scale.
        correlation_area: Residual correlation area in pixels (``>= 1``);
            multiplies the covariance.  Default ``1.0`` reproduces the
            white-noise Cramer-Rao bound.
        read: Where the image was read, the shape of ``model_aligned``, or ``None`` when
            every pixel was.  Only the read pixels carry information about the shift,
            so the gradient sums run over them.

    Returns:
        The ``2x2`` translation covariance in pixels squared.  A degenerate
        (rank-deficient) gradient structure returns a large isotropic
        covariance so the result is de-weighted rather than trusted.
    """
    sy = np.gradient(model_aligned, axis=0)
    sx = np.gradient(model_aligned, axis=1)
    if read is not None:
        sy = np.where(read, sy, 0.0)
        sx = np.where(read, sx, 0.0)
    Sxx = float(np.sum(sx * sx))
    Syy = float(np.sum(sy * sy))
    Sxy = float(np.sum(sx * sy))
    var_n = float(sigma_n) ** 2 + 1e-18
    area = max(float(correlation_area), 1.0)
    fisher = (1.0 / var_n) * np.array([[Sxx, Sxy], [Sxy, Syy]], dtype=np.float64)
    if np.linalg.cond(fisher) > 1e10:
        # Degenerate case: return large uncertainty
        return np.diag([1e6, 1e6])
    cov_white = np.linalg.pinv(fisher + 1e-12 * np.eye(2))
    return cast(NDArrayFloatType, area * cov_white)


# ==============================================================
# Single-scale, K-peak evaluation (with optional prior)
# ==============================================================


def refinement_cross_spectrum(
    image_pad: NDArrayFloatType,
    model_pad: NDArrayFloatType,
    mask_pad: NDArrayBoolType,
    read_pad: NDArrayBoolType,
    *,
    lowpass_sigma_px: float = 0.0,
    highpass_sigma_px: float = 0.0,
) -> NDArrayComplexType:
    """Cross-power spectrum that the sub-pixel refinement interpolates.

    The spectrum is ``conj(F(model * mask)) * F(image)``, transformed at the shape of
    the inputs.  It is the same for every candidate peak of one correlation, so it is
    built once and handed to :func:`evaluate_candidate` for each.

    No value of an unread pixel reaches the spectrum.  The image is zero wherever it
    was not read, so those pixels add nothing to any product with the model.  The
    low-pass and the high-pass are normalized convolutions over the read pixels (see
    :func:`read_weighted_blur`): a blurred pixel is the mean of the read pixels around
    it, and a pixel with less than a quarter of its Gaussian's weight on read pixels
    is dropped to zero, as is every pixel that was not read itself.

    When the coarse peak is found on gradient-magnitude surfaces, pass the
    raw-intensity image and model here: the Sobel *magnitude* rectifies the signal,
    so its cross-power peak is non-smooth at the apex and the upsampled-DFT sub-pixel
    estimate is biased (largest near whole-pixel offsets), whereas raw intensity
    reaches the upsample-factor resolution.

    Parameters:
        image_pad: Zero-padded image.  Its values at unread pixels are not used.
        model_pad: Zero-padded model, the same shape as ``image_pad``.
        mask_pad: Zero-padded model mask, the same shape as ``image_pad``.
        read_pad: Where ``image_pad`` holds a read pixel, the same shape as
            ``image_pad``.  The padding is not read.
        lowpass_sigma_px: Sigma in pixels of the Gaussian low-pass applied to the
            image and to the masked model before the transform; ``0.0`` applies none.
        highpass_sigma_px: Sigma in pixels of the Gaussian blur subtracted from the
            image and from the masked model after the low-pass, which leaves each
            surface's edges and detail and removes its smooth brightness; ``0.0``
            subtracts nothing.

    Returns:
        The complex cross-power spectrum, of the inputs' shape.
    """
    read = np.asarray(read_pad, bool)
    refine_image = np.where(read, np.asarray(image_pad, np.float64), 0.0)
    refine_model_masked = model_pad * mask_pad
    # Band-limit both surfaces before the cross-power.  The sub-pixel peak of two
    # sharp, anti-aliased (but non-PSF-blurred) surfaces with differing edge
    # profiles -- a rendered body / ring vs. a Lambert template -- is aliased by a
    # sub-pixel-phase-dependent amount (a ~0.03 px odd S-curve, zero at integer and
    # half-pixel offsets).  A matched Gaussian low-pass removes the high-frequency
    # mismatch that drives it, cutting the disc / ring residual to ~0.01 px; the
    # upsampled DFT still localizes the smoothed peak.  The low-pass is applied to
    # the final surfaces (the image and the already-masked model) so the model's
    # support edge is not re-sharpened by the mask afterwards.  Default 0.0 is a
    # no-op.
    if lowpass_sigma_px > 0.0:
        refine_image, weight = read_weighted_blur(
            refine_image, read, lowpass_sigma_px, weight_min=_REFINE_READ_WEIGHT_MIN
        )
        # A blurred pixel counts only where the pixel itself was read and enough of
        # its Gaussian was; no value is made up at an unread pixel.
        read = read & (weight >= _REFINE_READ_WEIGHT_MIN)
        refine_image = np.where(read, refine_image, 0.0)
        refine_model_masked = gaussian_filter(refine_model_masked, lowpass_sigma_px)
    # Subtracting each surface's own blur removes light that varies slowly across the
    # body, such as stray light or a sloped background the model leaves out, which
    # otherwise drags the cross-power maximum away from the edges that carry the
    # alignment (#791).
    if highpass_sigma_px > 0.0:
        smooth, weight = read_weighted_blur(
            refine_image, read, highpass_sigma_px, weight_min=_REFINE_READ_WEIGHT_MIN
        )
        read = read & (weight >= _REFINE_READ_WEIGHT_MIN)
        refine_image = np.where(read, refine_image - smooth, 0.0)
        refine_model_masked = refine_model_masked - gaussian_filter(
            refine_model_masked, highpass_sigma_px
        )
    # Conjugate and multiply into the model's own transform rather than
    # building a conjugate and a product beside it: at the full-resolution
    # scale each of those is one of the largest arrays in the process, and
    # ``upsampled_dft`` needs only the product.
    spec = fft2(refine_model_masked)
    del refine_model_masked
    np.conjugate(spec, out=spec)
    spec *= fft2(refine_image)
    return cast(NDArrayComplexType, spec)


@dataclass(frozen=True)
class OutsideLightProbe:
    """How the correlation measures its answer's pull toward light the model leaves out.

    The final pass refines the winning peak once more on an image whose light farther
    than ``margin_px`` from the shifted model is replaced by the sky level (see
    :func:`replace_outside_light`), and reports how far the answer moves.

    Parameters:
        margin_px: The distance in pixels from the model's footprint within which the
            image keeps its values.
        sky_band_px: The width in pixels of the band beyond ``margin_px`` whose median
            is the sky level.
    """

    margin_px: float
    sky_band_px: float


def replace_outside_light(
    image: NDArrayFloatType,
    mask: NDArrayBoolType,
    peak_vu: tuple[int, int],
    *,
    data_mask: NDArrayBoolType | None,
    margin_px: float,
    sky_band_px: float,
) -> NDArrayFloatType:
    """Return the image with the light far from the shifted model replaced by sky.

    The model's footprint is ``mask`` moved by the whole-pixel shift ``peak_vu``, the
    ``(dv, du)`` lag that carries the model onto the image.  Every pixel farther than
    ``margin_px`` from that footprint takes the sky level, which is the median of the
    read pixels lying between ``margin_px`` and ``margin_px + sky_band_px`` from it.
    The pixels within ``margin_px`` keep their values, so the limb and the sky just
    beyond it stay as they were.  A pixel outside ``data_mask`` was not read and
    becomes ``0.0`` wherever it lies, so its value reaches nothing.  The footprint may
    reach past the image edge, and its pixels there count toward the distances.  When
    no read pixel lies in that band, the sky level is ``0.0``.

    Parameters:
        image: The image, unpadded.
        mask: The model's mask, at least the shape of ``image``.
        peak_vu: The whole-pixel shift of the model, as a signed ``(v, u)`` lag.
        data_mask: Where ``image`` was read, the shape of ``image``, or ``None`` when
            every pixel was.
        margin_px: The distance in pixels from the footprint within which the image
            keeps its values.
        sky_band_px: The width in pixels of the band beyond ``margin_px`` whose median
            is the sky level.

    Returns:
        A new array of the shape of ``image``, ``0.0`` at the pixels outside
        ``data_mask``.
    """
    if data_mask is not None:
        image = np.where(data_mask, image, 0.0)
    image_h, image_w = image.shape
    mask_h, mask_w = mask.shape
    shift_v, shift_u = peak_vu
    # The canvas holds the image and the whole shifted footprint, so a footprint pixel
    # past the image edge still counts toward the distances of the pixels near it.
    origin_v, origin_u = min(0, shift_v), min(0, shift_u)
    canvas_h = max(image_h, mask_h + shift_v) - origin_v
    canvas_w = max(image_w, mask_w + shift_u) - origin_u
    footprint = np.zeros((canvas_h, canvas_w), dtype=bool)
    footprint[
        shift_v - origin_v : shift_v - origin_v + mask_h,
        shift_u - origin_u : shift_u - origin_u + mask_w,
    ] = mask
    distance = distance_transform_edt(~footprint)[
        -origin_v : -origin_v + image_h, -origin_u : -origin_u + image_w
    ]
    band = (distance > margin_px) & (distance <= margin_px + sky_band_px)
    if data_mask is not None:
        band &= data_mask
    sky = float(np.median(image[band])) if band.any() else 0.0
    result = np.where(distance <= margin_px, image, sky)
    if data_mask is not None:
        result = np.where(data_mask, result, 0.0)
    return cast(NDArrayFloatType, result)


def evaluate_candidate(
    *,
    corr: NDArrayFloatType,
    refine_spectrum: NDArrayComplexType | None,
    rc: tuple[int, int],
    upsample_factor: int,
    logger: PdsLogger | None,
    prior_shift: tuple[float, float] | None = None,
    prior_weight: float = 0.0,
    metric: str = 'psr',
    refinement: SubpixelRefinement = 'cross_power',
) -> dict[str, Any]:
    """
    Refine one candidate peak to a sub-pixel offset and score it.

    The candidate's covariance is not measured here: the residual it needs is the most
    expensive part of a candidate, and only the winning candidate's covariance is used,
    so :func:`navigate_single_scale_kpeaks` measures it with
    :func:`_candidate_covariance` once the winner is chosen.

    Parameters:
        corr: The correlation matrix.
        refine_spectrum: The cross-power spectrum from
            :func:`refinement_cross_spectrum` that the two cross-power refinements
            interpolate, the same shape as ``corr``.  It may be ``None`` only with
            the ``'ncc_quadratic'`` refinement, which does not read it.
        rc: The row and column of the candidate.
        upsample_factor: The upsample factor.
        logger: The logger for the refinement's debug lines, or ``None`` for none.
        prior_shift: The prior shift.
        prior_weight: The prior weight.
        metric: The metric to use for the navigation.
        refinement: How the whole-pixel candidate becomes a sub-pixel offset.
            ``'cross_power'`` takes the maximum of the upsampled
            ``refine_spectrum`` within half a pixel of the candidate, on a grid of
            ``1 / upsample_factor`` px.  ``'highpass_cross_power'`` does the same within
            half a pixel of the NCC quadratic fit's maximum rounded to that grid (see
            :func:`~spindoctor.support.correlate_subpixel.ncc_vertex_window_steps`), or
            of the candidate when that fit cannot place a maximum; its
            ``refine_spectrum`` is the one :func:`refinement_cross_spectrum` builds with
            ``highpass_sigma_px``, and like ``'cross_power'`` it raises ``ValueError``
            without one.  ``'ncc_quadratic'`` takes the maximum of a
            quadratic fitted to the 3x3 block of ``corr`` around the candidate, as
            :func:`~spindoctor.support.correlate_subpixel.ncc_quadratic_vertex`
            computes it, at most one pixel from the candidate on each axis; when
            that fit cannot place a maximum, the offset is the whole-pixel
            candidate itself.  ``refine_spectrum`` and ``upsample_factor`` are not
            used by ``'ncc_quadratic'``.  The prior penalty is computed at whichever
            offset the refinement gives.

    Returns:
        A dictionary with the candidate's ``offset``, ``quality``, ``peak_quality``
        (the quality before the prior penalty is taken off), ``peak_val`` (the
        correlation at the candidate), and ``rc`` (the candidate's row and column in
        ``corr``).  The ``offset`` is the ``(dv, du)`` displacement that carries the
        model onto the image.  A displacement is a difference of two positions, so it
        belongs to no pixel coordinate system and crosses between them unchanged.
        ``window_stopped_vu`` is a ``(v, u)`` pair of booleans, each True when the
        refinement stopped at the border of its search window on that axis: the
        maximum of the upsampled cross-power lies on the border of the grid, or the
        NCC quadratic fit is limited to ``NCC_QUADRATIC_MAX_SHIFT_PX``.  The flag
        marks a sampled maximum on the border; it does not bound where the true
        maximum lies.

    Raises:
        ValueError: If ``refinement`` is not one of the names above, or when it is
            ``'cross_power'`` or ``'highpass_cross_power'`` and ``refine_spectrum`` is
            ``None``.
    """

    if refinement not in SUBPIXEL_REFINEMENTS:
        raise ValueError(
            f'refinement must be one of {", ".join(SUBPIXEL_REFINEMENTS)}, not {refinement!r}'
        )

    corr_v, corr_u = corr.shape
    p, q = rc
    dy_i, dx_i = int_to_signed(p, corr_v), int_to_signed(q, corr_u)

    if refinement == 'ncc_quadratic':
        # Refine on the NCC itself.  The raw cross-power is not normalized for the
        # image variance under the shifted mask, and on real ring frames its maximum
        # lies 0.7 to 2.1 px from the NCC peak, so the cross-power answer stops at
        # the edge of its half-pixel window (#929).
        vertex = ncc_quadratic_vertex(corr, (p, q))
        if vertex is None:
            if logger is not None:
                logger.debug(
                    f'  Candidate {p}, {q}: the NCC quadratic fit has no maximum; '
                    'keeping the whole-pixel offset'
                )
            vertex = (0.0, 0.0)
        elif logger is not None and max(abs(vertex[0]), abs(vertex[1])) >= (
            NCC_QUADRATIC_MAX_SHIFT_PX
        ):
            logger.debug(
                f'  Candidate {p}, {q}: the NCC quadratic fit reaches its '
                f'{NCC_QUADRATIC_MAX_SHIFT_PX} px limit at ({vertex[0]:.4f}, {vertex[1]:.4f})'
            )
        dy = dy_i + vertex[0]
        dx = dx_i + vertex[1]
        window_stopped = (
            abs(vertex[0]) >= NCC_QUADRATIC_MAX_SHIFT_PX,
            abs(vertex[1]) >= NCC_QUADRATIC_MAX_SHIFT_PX,
        )
    else:
        if refine_spectrum is None:
            raise ValueError(f'the {refinement} refinement needs a refine_spectrum')
        # Subpixel refinement: local upsampled DFT of the cross-power spectrum.
        # Center of the local upsampled DFT window should be the middle of the
        # evaluation region (e.g., 3x3 -> center index 1), not half the upsample
        # factor.  Using upsample_factor here caused increasing bias for large
        # factors.  Use a region size that scales with upsample_factor so the true
        # peak (which can be ~0.5*upsample_factor samples from center) is inside the
        # window.  The grid has an odd number of samples so that it reaches as far on
        # each side of its center; an even one would stop on one side a step sooner.
        region_v = 2 * int(CROSS_POWER_WINDOW_HALF_WIDTH_PX * upsample_factor) + 1
        region_u = region_v
        oy = region_v // 2
        ox = region_u // 2
        # The window's center, in steps of 1 / upsample_factor px.  The NCC picked the
        # whole pixel; on a gradient surface, or when light the model leaves out moves
        # the cross-power maximum, the true maximum can lie more than half a pixel
        # from it, so the high-pass refinement centers on the NCC's own sub-pixel
        # estimate instead (#791).
        center_v = dy_i * upsample_factor
        center_u = dx_i * upsample_factor
        if refinement == 'highpass_cross_power':
            steps_v, steps_u = ncc_vertex_window_steps(corr, (p, q), upsample_factor)
            center_v += steps_v
            center_u += steps_u
        Up = upsampled_dft(
            refine_spectrum,
            upsample_factor,
            (region_v, region_u),
            (oy - center_v, ox - center_u),
        )
        upy, upx = np.unravel_index(np.argmax(np.abs(Up)), Up.shape)
        dy = center_v / upsample_factor + (upy - oy) / upsample_factor
        dx = center_u / upsample_factor + (upx - ox) / upsample_factor
        # A maximum on the grid's border is where the search stopped, not a maximum
        # found inside it.  A grid with no interior (an upsample factor of 1 gives a
        # single sample) does not refine, so it never stops.
        window_stopped = (
            region_v > 2 and upy in (0, region_v - 1),
            region_u > 2 and upx in (0, region_u - 1),
        )

    # Quality metric
    peak_val = corr[p, q]
    if metric == 'psr':
        quality = psr_metric(corr, (p, q))
    elif metric == 'pmr':
        quality = pmr_metric(corr, peak_val)
    elif metric == 'per':
        quality = per_metric(corr, peak_val)
    else:
        raise ValueError(f"metric must be 'psr', 'pmr', or 'per', not '{metric}'")
    peak_quality = quality

    # Prior penalty (encourage pyramid consistency or external priors)
    if prior_shift is not None and prior_weight > 0.0:
        # TODO The prior penalty subtracts prior_weight * dist from quality, but the units/scale of
        # quality (PSR/PMR/PER) may not be comparable to distance. This could make the penalty
        # disproportionately strong or weak depending on the metric choice.
        # Consider normalizing the distance penalty or using a separate scoring function that
        # combines quality and distance in a principled way (e.g., weighted sum with normalized
        # components).
        dist = np.hypot(dy - prior_shift[0], dx - prior_shift[1])
        quality -= prior_weight * dist

    return {
        'offset': (float(dy), float(dx)),
        'quality': float(quality.real),
        'peak_quality': float(peak_quality.real),
        'peak_val': float(peak_val.real),
        'rc': (int(p), int(q)),
        'window_stopped_vu': window_stopped,
    }


def _higher_neighbor_beyond_window(
    corr: NDArrayFloatType, rc: tuple[int, int], max_offset_vu: tuple[int, int] | None
) -> bool:
    """Tell whether a cell beside a peak, beyond the search window, is higher.

    The surface is circular, so a neighbor past an edge of the array is read from the
    opposite edge.  A neighbor is beyond the window when its signed lag reaches
    ``max_offset_vu`` on either axis, the cells :func:`nms_topk` never offers.  A higher
    neighbor inside the window is another candidate's slope, not a clipped peak, and
    does not count.  An invalid lag reads ``-inf`` and a NaN compares False, so neither
    counts as higher.

    Parameters:
        corr: The circular correlation surface.
        rc: Row and column of the peak.
        max_offset_vu: The search window's ``(max_dV, max_dU)``, or None for no window.

    Returns:
        True when a neighbor beyond the search window is higher; always False without a
        window.
    """
    if max_offset_vu is None:
        return False
    corr_v, corr_u = corr.shape
    peak_val = corr[rc]
    for dv in (-1, 0, 1):
        for du in (-1, 0, 1):
            row = (rc[0] + dv) % corr_v
            col = (rc[1] + du) % corr_u
            beyond = (
                abs(int_to_signed(row, corr_v)) >= max_offset_vu[0]
                or abs(int_to_signed(col, corr_u)) >= max_offset_vu[1]
            )
            if beyond and corr[row, col] > peak_val:
                return True
    return False


def _candidate_covariance(
    *,
    image_pad: NDArrayFloatType,
    model_pad: NDArrayFloatType,
    offset: tuple[float, float],
    model_shape: tuple[int, int],
    image_shape: tuple[int, int],
    read: NDArrayBoolType | None = None,
) -> NDArrayFloatType:
    """Matched-filter covariance of a candidate at its refined offset.

    The model is shifted by ``offset`` with :func:`fourier_shift` and cropped to the
    image, and both are normalized to zero mean and unit standard deviation.  The
    residual noise is the MAD standard deviation of their difference (its plain
    standard deviation, at least ``1e-6``, when that is ``1e-12`` or less), and the
    covariance is :func:`matched_filter_covariance` of the normalized model at that
    noise, inflated by the residual's :func:`_residual_correlation_area`.  Every
    statistic, the normalizations, the noise, the correlation area, and the gradient
    sums, runs over the read pixels only.  The normalized image is 0.0 at unread pixels
    (so no unread image value reaches a statistic), but the normalized model keeps its
    true values there, so the model's central-difference gradient at a read pixel beside
    an unread one sees the model and not a false step to zero.

    Parameters:
        image_pad: The padded image; its top-left ``image_shape`` block is the image.
        model_pad: The padded model; its top-left ``model_shape`` block is the model,
            which must be at least as large as the image on both axes.
        offset: The candidate's refined ``(dv, du)`` offset.
        model_shape: The shape of the model.
        image_shape: The shape of the image.
        read: Where the image was read, the shape of the image, or ``None`` when every
            pixel was.

    Returns:
        The ``2x2`` translation covariance in pixels squared.
    """
    model_h, model_w = model_shape
    image_h, image_w = image_shape
    dy, dx = offset
    model_shift = fourier_shift(model_pad[:model_h, :model_w], dy, dx)
    model_crop = crop_center(model_shift, (image_h, image_w))
    image_crop = image_pad[:image_h, :image_w]
    # Normalize both surfaces to zero-mean unit-std before the residual so
    # the residual noise and the template gradients that feed the
    # matched-filter covariance share one intensity scale (a raw-DN
    # template would otherwise shrink the covariance by its own variance).
    if read is None:
        read = np.ones((image_h, image_w), bool)
    if not read.any():
        return np.diag([1e6, 1e6])
    model_norm = _normalize_whole_by_read(model_crop, read)
    resid = _normalize_over(image_crop, read) - np.where(read, model_norm, 0.0)
    sigma_n = mad_std(resid[read])
    if sigma_n <= 1e-12:
        # Near-perfect match (or a constant residual): fall back to the plain
        # std so the covariance stays finite rather than dividing by zero.
        sigma_n = max(float(resid[read].std()), 1e-6)
    # Inflate the white-noise bound by the residual correlation area: the
    # residual is spatially correlated (PSF, anti-alias / refine low-pass,
    # and coherent silhouette / photometric model error), so its pixels are
    # not independent samples.
    correlation_area = _residual_correlation_area(resid, read)
    return matched_filter_covariance(
        model_norm, sigma_n, correlation_area=correlation_area, read=read
    )


def _normalize_whole_by_read(values: NDArrayFloatType, read: NDArrayBoolType) -> NDArrayFloatType:
    """Normalize a whole array by the mean and standard deviation of its read pixels.

    Parameters:
        values: The array; it must be finite everywhere.
        read: Where ``values`` was read, the shape of ``values``, with at least one
            ``True``.

    Returns:
        The array minus the mean of its read pixels, divided by their standard
        deviation (all zeros when that is below ``1e-12``, as
        :func:`~spindoctor.support.image.normalize_array`).  Unread pixels keep their true
        values, normalized the same way.
    """
    arr = np.asarray(values, np.float64)
    read_values = arr[read]
    std = float(read_values.std())
    if std < 1e-12:
        return np.zeros(arr.shape, np.float64)
    return cast(NDArrayFloatType, (arr - read_values.mean()) / std)


def _normalize_over(values: NDArrayFloatType, read: NDArrayBoolType) -> NDArrayFloatType:
    """Normalize an array to zero mean and unit standard deviation over its read pixels.

    Parameters:
        values: The array.  Its values at unread pixels are not used.
        read: Where ``values`` was read, the shape of ``values``, with at least one
            ``True``.

    Returns:
        The array normalized by the mean and standard deviation of its read pixels (see
        :func:`~spindoctor.support.image.normalize_array`), and ``0.0`` at the unread
        pixels.
    """
    normalized = np.zeros(values.shape, np.float64)
    normalized[read] = normalize_array(np.asarray(values, np.float64)[read])
    return normalized


def navigate_single_scale_kpeaks(
    *,
    image: NDArrayFloatType,
    model: NDArrayFloatType,
    mask: NDArrayBoolType,
    logger: PdsLogger | None,
    max_peaks: int = 5,
    upsample_factor: int = 16,
    metric: str = 'psr',
    prior_shift: tuple[float, float] | None = None,
    prior_weight: float = 0.0,
    nms_radius: int = 5,
    max_offset_vu: tuple[int, int] | None = None,
    data_mask: NDArrayBoolType | None = None,
    use_gradient: bool = False,
    refine_lowpass_sigma_px: float = 0.0,
    refinement: SubpixelRefinement = 'cross_power',
    covariance: bool = True,
    outside_light: OutsideLightProbe | None = None,
) -> dict[str, Any]:
    """
    One-scale masked NCC + top-K candidate evaluation.

    Parameters:
        image: The image to navigate.
        model: The model to navigate.
        mask: The mask to use for the navigation.
        max_peaks: The number of peaks to use for the navigation.
        upsample_factor: The upsample factor to use for the navigation.
        metric: The metric to use for the navigation.
        prior_shift: The prior shift to use for the navigation.
        prior_weight: The prior weight to use for the navigation.
        nms_radius: The radius to use for the non-maximum suppression.
        logger: The logger to use for the navigation.
        max_offset_vu: If given, only correlation peaks whose signed
            (V, U) offset satisfies ``|dV| <= max_offset_vu[0]`` and
            ``|dU| <= max_offset_vu[1]`` are considered candidates.
            Typically set to the extended-FOV margins so that offsets
            outside the physically-plausible range are never evaluated.
        data_mask: Optional boolean mask (same shape as ``image``) that
            is True where the image was read and False where it was not: missing
            pixels and the extended-FOV margin.  When provided, the NCC is computed in
            its bi-directional form so that the model extending into the padded margin
            does not bias the peak toward ``|dV| = margin_v``, and no value of an
            unread pixel reaches the NCC, the sub-pixel refinement, or the covariance.
        use_gradient: When True, replace ``image`` and ``model`` with their
            Sobel gradient magnitudes before the NCC, the image's measured only
            from sensor data (:func:`sensor_gradient_magnitude`). Use this when the
            raw intensity surface has a broad plateau -- e.g., a body that fills
            or overflows the FOV, where the only unique-alignment signal is
            at the limb.
        refine_lowpass_sigma_px: Sigma in pixels of the Gaussian low-pass that
            :func:`refinement_cross_spectrum` applies before either cross-power
            refinement; ``0.0`` applies none.
        refinement: The sub-pixel refinement every candidate receives; see
            :func:`evaluate_candidate`.  With ``'ncc_quadratic'`` the cross-power
            spectrum is not built, so ``refine_lowpass_sigma_px`` has no effect.
        covariance: When True, measure the winning candidate's matched-filter
            covariance at its refined offset (see :func:`_candidate_covariance`).  When
            False, skip it, for a caller that reads only the offset and quality.
        outside_light: When given, with either cross-power refinement, also measure
            how far the winner's refined offset moves when the light far from the
            model is replaced by the sky level (see :class:`OutsideLightProbe`).

    Returns:
        A dictionary with the winning candidate's ``offset``, ``quality``,
        ``peak_quality``, ``peak_val``, and ``rc`` (see :func:`evaluate_candidate`), and
        ``all_candidates``, every evaluated candidate with those five keys, sorted by
        quality with the winner first.  It also has ``peak_vu``, the winner's
        whole-pixel peak as a signed ``(v, u)`` lag before refinement, and
        ``peak_on_slope``, True when a cell next to that peak and beyond the search
        window holds a higher correlation.  Each candidate and the winner have
        ``window_stopped_vu`` (see :func:`evaluate_candidate`).  With
        ``outside_light`` given and a cross-power refinement, it has
        ``outside_light_shift_px``, the distance in pixels the winner's offset moves;
        without them, or when no peak survives, that key is absent.  With
        ``covariance`` True it also has ``cov``, the winner's ``2x2`` covariance, and
        ``sigma_xy``, the square roots of its diagonal; the other candidates carry no
        covariance.  When no peak survives, the offset is ``(0.0, 0.0)``, the quality
        ``-inf``, ``peak_vu`` ``(0, 0)``, ``peak_on_slope`` and each ``window_stopped_vu``
        False, ``all_candidates`` empty, and the covariance
        (when requested) ``1e6`` on each axis.

    Raises:
        ValueError: If the model is smaller than the image in either dimension (the
            model must be at least image-sized; pad it with ``pad_top_left`` first),
            or as :func:`evaluate_candidate` raises.
    """

    # Use original image for correlation surfaces; masked NCC computes its own
    # normalization, and using normalized-and-then-padded images biases the
    # unnormalized numerator surface used in refinement.
    image_raw = np.asarray(image, np.float64)
    if data_mask is not None:
        image_raw = np.where(data_mask, image_raw, 0.0)
    model_raw = np.asarray(model, np.float64)
    ncc_data_mask = data_mask
    if use_gradient:
        image_orig, ncc_data_mask = sensor_gradient_magnitude(image_raw, data_mask)
        model_arr = np.asarray(gradient_magnitude(model), np.float64)
    else:
        image_orig = image_raw
        model_arr = model_raw
    model_h, model_w = model_arr.shape
    image_h, image_w = image_orig.shape
    if image_h > model_h or image_w > model_w:
        # Validated up front so the failure is a clear contract error rather than an
        # opaque ``crop_center`` error in the covariance.
        raise ValueError(
            f'model shape {(model_h, model_w)} must be at least as large as the image '
            f'shape {(image_h, image_w)} in both dimensions; a model smaller than the '
            f'image is not supported (pad the model to at least image size first)'
        )
    padded_h, padded_w = image_h + model_h, image_w + model_w
    surface = _padded_ncc_surface(image_orig, model_arr, mask, data_mask=ncc_data_mask)
    image_pad, model_pad, mask_pad = surface.image_pad, surface.model_pad, surface.mask_pad
    corr = surface.corr

    # Use the NCC (Pearson r) itself for peak localization, not the unnormalized
    # numerator.  The numerator scales with sqrt(image-variance-under-mask), and
    # for dense templates -- body discs, Lambert-shaded limbs, rings, etc. -- that
    # variance changes systematically with shift because the fixed body-shaped
    # mask straddles more or less of the bright/dark boundary at different shifts.
    # This produces a "scale bias" that can move the numerator's peak several
    # pixels away from the true alignment even though the NCC peak is correct
    # (reproduced on Enceladus N1500045859 where the numerator peak was at
    # (dV, dU) = (+11, +22) but the NCC peak -- and the correct answer -- is at
    # (dV, dU) = (-2, -6)).
    #
    # Restricting to ``max_offset_vu`` prevents the classic NCC failure mode --
    # plateaus at 1.0 over shifts where the mask covers pure noise -- because
    # such shifts are outside any physically plausible offset range.
    peaks = nms_topk(corr, k=max_peaks, radius=nms_radius, max_offset_vu=max_offset_vu)

    if not peaks:
        # TODO When no candidates are found, the function returns cov: np.diag([1e6, 1e6])
        # and quality: -np.inf. Downstream code might not check for -np.inf quality and could
        # treat this as a valid result. Consider returning None or raising an exception instead.
        # The result-shape contract matches the populated path so callers
        # (e.g. ``navigate_with_pyramid_kpeaks`` debug log) can read every
        # key without a KeyError when the search collapses.  Returning before the
        # refinement spectrum is built spares its two full-period transforms.
        no_peak: dict[str, Any] = {
            'offset': (0.0, 0.0),
            'quality': -np.inf,
            'peak_quality': -np.inf,
            'peak_val': 0.0,
            'rc': (0, 0),
            'peak_vu': (0, 0),
            'peak_on_slope': False,
            'window_stopped_vu': (False, False),
            'all_candidates': [],
        }
        if covariance:
            no_peak['cov'] = np.diag([1e6, 1e6])
            no_peak['sigma_xy'] = (1e3, 1e3)
        return no_peak

    # The sub-pixel refinement interpolates the correlation between integer lags
    # with the trigonometric interpolant at the transform's period, so its
    # transform stays at image + model: another length would move the refined
    # offset.  The gradient surfaces localize the integer peak (and drive
    # quality), but the refinement runs on the raw-intensity surfaces to avoid the
    # gradient-magnitude rectification bias.  Without gradient mode these are the
    # same arrays, so the refinement is unchanged.  The NCC quadratic refinement
    # reads only ``corr``, so it is spared the spectrum's two full-period transforms.
    refine_spectrum: NDArrayComplexType | None = None
    # The refinement reads the raw intensity, whose read pixels are those of
    # ``data_mask`` (the whole image without one); the padding is not read.
    refine_read_pad = pad_top_left(
        np.ones((image_h, image_w), bool) if data_mask is None else data_mask.astype(bool),
        padded_h,
        padded_w,
    )
    if refinement in ('cross_power', 'highpass_cross_power'):
        if use_gradient:
            refine_image_pad = pad_top_left(image_raw, padded_h, padded_w)
            refine_model_pad = pad_top_left(model_raw, padded_h, padded_w)
        else:
            refine_image_pad = image_pad[:padded_h, :padded_w]
            refine_model_pad = model_pad[:padded_h, :padded_w]
        refine_spectrum = refinement_cross_spectrum(
            refine_image_pad,
            refine_model_pad,
            mask_pad[:padded_h, :padded_w],
            refine_read_pad,
            lowpass_sigma_px=refine_lowpass_sigma_px,
            highpass_sigma_px=HIGHPASS_SIGMA_PX if refinement == 'highpass_cross_power' else 0.0,
        )
        del refine_image_pad, refine_model_pad

    if logger is not None:
        logger.debug('Correlation peaks:')

    candidates = []
    for p, q, _ in peaks:
        evaluation = evaluate_candidate(
            corr=corr,
            refine_spectrum=refine_spectrum,
            rc=(p, q),
            upsample_factor=upsample_factor,
            prior_shift=prior_shift,
            prior_weight=prior_weight,
            metric=metric,
            refinement=refinement,
            logger=logger,
        )
        candidates.append(evaluation)
        if logger is not None:
            logger.debug(
                f'  Candidate {p}, {q} results: '
                f'offset {evaluation["offset"][0]:.3f}, {evaluation["offset"][1]:.3f}; '
                f'quality {evaluation["quality"]:.3f}; '
                f'peak_val {evaluation["peak_val"]:.3f}'
            )

    # A NaN quality ranks last, level with -inf (see quality_rank_key).  A candidate
    # with a NaN PSR can survive beside other candidates only when nms_radius is
    # smaller than the PSR guard radius.
    winner = max(candidates, key=lambda r: quality_rank_key(r['quality']))
    # Carry every evaluated candidate so callers that want to inspect
    # runner-up peaks (e.g. peak-to-runner-up ratio diagnostics) can do
    # so without re-running the correlation.  Sorted by quality desc so
    # ``all_candidates[0]`` is the winner and ``[1:]`` are runner-ups.  The
    # sort is stable, so equal qualities keep their input order.  max()
    # returns the first of equal qualities, so the winner stays at index 0.
    # Return a shallow copy of the winner with the per-candidate list
    # attached separately so the returned dict is not self-referential
    # (the original winner remains an entry inside the new list).
    sorted_candidates = sorted(
        candidates, key=lambda r: quality_rank_key(r['quality']), reverse=True
    )
    result = dict(winner)
    result['all_candidates'] = sorted_candidates
    # The winner's whole-pixel peak as a signed lag, before any sub-pixel refinement;
    # the pyramid driver tests it against the search window's edge.
    corr_v, corr_u = corr.shape
    result['peak_vu'] = (
        int_to_signed(winner['rc'][0], corr_v),
        int_to_signed(winner['rc'][1], corr_u),
    )
    # Whether the winner is only the best cell inside the search window, on the slope
    # of a higher peak beyond it.
    result['peak_on_slope'] = _higher_neighbor_beyond_window(corr, winner['rc'], max_offset_vu)
    if outside_light is not None and refine_spectrum is not None:
        # The refinement reads the image some pixels beyond the model's footprint,
        # through its low-pass and high-pass filters and through the shifts it tries.
        # Bright light there that the model leaves out, such as a far body beside the
        # limb, a ring, or the spill around a saturated body, pulls the answer toward
        # it (#1050).  How far the answer moves when that light is replaced by the sky
        # measures how much of it rests on light the model does not predict.
        del refine_spectrum
        sky_spectrum = refinement_cross_spectrum(
            pad_top_left(
                replace_outside_light(
                    image_raw,
                    mask,
                    result['peak_vu'],
                    data_mask=data_mask,
                    margin_px=outside_light.margin_px,
                    sky_band_px=outside_light.sky_band_px,
                ),
                padded_h,
                padded_w,
            ),
            pad_top_left(model_raw, padded_h, padded_w),
            mask_pad[:padded_h, :padded_w],
            refine_read_pad,
            lowpass_sigma_px=refine_lowpass_sigma_px,
            highpass_sigma_px=HIGHPASS_SIGMA_PX if refinement == 'highpass_cross_power' else 0.0,
        )
        sky_offset = evaluate_candidate(
            corr=corr,
            refine_spectrum=sky_spectrum,
            rc=winner['rc'],
            upsample_factor=upsample_factor,
            refinement=refinement,
            logger=None,
        )['offset']
        del sky_spectrum
        result['outside_light_shift_px'] = math.hypot(
            sky_offset[0] - winner['offset'][0], sky_offset[1] - winner['offset'][1]
        )
        if logger is not None:
            logger.debug(
                '  Light beyond %.1f px of the model moves the winner by %.3f px',
                outside_light.margin_px,
                result['outside_light_shift_px'],
            )
    if covariance:
        # The residual behind the covariance is measured for the winner alone: no
        # caller reads another candidate's covariance, and it is the most expensive
        # part of a candidate (#945).
        cov = _candidate_covariance(
            image_pad=image_pad,
            model_pad=model_pad,
            offset=winner['offset'],
            model_shape=(model_h, model_w),
            image_shape=(image_h, image_w),
            read=ncc_data_mask,
        )
        result['cov'] = cov
        result['sigma_xy'] = (float(np.sqrt(cov[0, 0])), float(np.sqrt(cov[1, 1])))
        if logger is not None:
            logger.debug(
                '  Winning candidate %d, %d: sigma_xy %.3f, %.3f',
                winner['rc'][0],
                winner['rc'][1],
                result['sigma_xy'][0],
                result['sigma_xy'][1],
            )
    return result


# ==============================================================
# Pyramid wrapper with K-peak final selection
# ==============================================================


_MAX_PEAK_RATIO: float = 1.0e3
"""Upper bound on :func:`peak_to_runner_up_ratio`.

Any ratio at or above this represents an effectively unambiguous winner;
the downstream confidence sigmoid saturates far below it (``divisor=2``,
``cap_at=1`` in ``config_300_navigation_techniques.yaml``).  The cap keeps the
returned value -- and the diagnostic that stores it -- bounded instead of
blowing up to ``~1e9`` when the runner-up quality is near zero.
"""


def peak_to_runner_up_ratio(top_k_peaks: list[tuple[float, float, float]]) -> float:
    """Return the ratio of the winning peak's quality to the runner-up's.

    ``top_k_peaks`` is ``[(quality, dv, du), ...]`` sorted by quality
    descending (the convention :func:`navigate_with_pyramid_kpeaks` uses).
    Returns ``1.0`` when only one peak survives non-maximum suppression --
    what an unambiguous correlation looks like, so a value at or above 1.0
    is the "good" tail -- and ``0.0`` when no peaks are present.  A NaN
    runner-up quality says nothing about how far the winner stands out, so
    the ratio skips NaN runner-ups and uses the first finite one.  If every
    runner-up is NaN, the result is ``1.0``, as for a lone peak.  When the
    runner-up quality is non-positive (rare; happens with the prior
    penalty) the result is the unambiguous-winner cap ``_MAX_PEAK_RATIO``
    rather than ``winner / 1e-9`` (which scaled with the winner's
    magnitude and could reach ``~1e9``).  The ordinary ratio is likewise
    clamped to ``_MAX_PEAK_RATIO``.

    Parameters:
        top_k_peaks: Peaks sorted by quality descending.

    Returns:
        Capped peak-to-runner-up quality ratio.
    """
    if not top_k_peaks:
        return 0.0
    if len(top_k_peaks) == 1:
        return 1.0
    winner_q = float(top_k_peaks[0][0])
    finite_runners = [float(p[0]) for p in top_k_peaks[1:] if not math.isnan(float(p[0]))]
    if not finite_runners:
        return 1.0
    runner_q = finite_runners[0]
    if runner_q <= 1e-9:
        return _MAX_PEAK_RATIO if winner_q > 0.0 else 0.0
    return min(winner_q / runner_q, _MAX_PEAK_RATIO)


@logged_section('correlate', 'CORRELATE')
def navigate_with_pyramid_kpeaks(
    image: NDArrayFloatType,
    model: NDArrayFloatType,
    mask: NDArrayBoolType,
    pyramid_levels: int = 3,
    max_peaks: int = 5,
    upsample_factor: int = 128,
    metric: str = 'psr',
    quality_thresh: float = 6.0,
    consistency_tol: float = 2.0,
    nms_radius: int = 5,
    prior_weight_final: float = 0.25,
    max_offset_vu: tuple[int, int] | None = None,
    data_mask: NDArrayBoolType | None = None,
    use_gradient: bool | Literal['auto'] = False,
    refine_lowpass_sigma_px: float = 0.0,
    localization_uncertainty_scale: float = 0.0,
    logger: PdsLogger | None = None,
    *,
    final_refinement: SubpixelRefinement = 'cross_power',
    outside_light: OutsideLightProbe | None = None,
    prior_overruled_is_spurious: bool = False,
) -> dict[str, Any]:
    """TODO Clean this up
    Build class-aware effective model + mask, run coarse->fine, then evaluate K peaks at final
    scale.
    Returns dict with shift, covariance, sigma_xy, quality, consistency, spurious flag.

    Parameters:
        image: The source image to navigate, unpadded.
        model: The model to navigate against, padded as necessary to include more data around the
            edges. It does not need to be the same size as the image.
        mask: The mask indicating which pixels in the model are valid. Same size as the model.
        pyramid_levels: The number of pyramid levels to use. Each pyramid level divides the
            image and model by an additional factor of 2 (pyramid_levels=3 means to start with
            1/4, then 1/2, then 1/1 downsampling).
        max_peaks: The number of peaks to look for in the correlation at each pyramid level.
        upsample_factor: The upsample factor to use for increased FFT resolution around a peak.
        metric: The metric to use for the navigation. Can be one of 'psr', 'pmr', or 'per'.
        quality_thresh: The quality threshold to use for the navigation.  A result whose
            quality is below it, or is NaN, is spurious.
        consistency_tol: The consistency tolerance to use for the navigation.
        nms_radius: The radius to use for the non-maximum suppression.
        prior_weight_final: The prior weight to use for the final navigation.
        max_offset_vu: Maximum permitted signed offset as ``(max_dV, max_dU)`` in
            full-resolution pixels.  When given, correlation peaks outside this
            range are excluded at every pyramid level (the limit is scaled by the
            downsample factor at each level).  Pass ``obs.extfov_margin_vu`` to
            restrict the search to offsets that are physically reachable given the
            extended FOV padding.
        data_mask: Optional boolean mask (same shape as ``image``) that is True
            where the image contains real sensor data and False inside the
            zero-padded extended-FOV margin.  When provided, the NCC is computed
            in its bi-directional form at every pyramid level so that a body
            model extending into the extfov margin does not bias the peak toward
            ``|dV| = margin_v``.  Pass ``obs.extfov_data_sensor_mask()``.
        use_gradient: Controls gradient-magnitude preprocessing of the image and
            model before the NCC.

            - ``False`` (default): raw-intensity NCC at every pyramid level.
            - ``True``: gradient-magnitude NCC at every pyramid level. Use this
              when the raw surface has a broad plateau -- e.g., a body that
              fills or overflows the FOV, where only the limb carries
              unique-alignment signal.
            - ``'auto'``: run both modes, pick the more confident result.  A
              result with a peak beats one whose pass came back empty.  Next, a
              non-spurious result beats a spurious one.  Next, a peak inside the
              search window beats a peak at its edge.  Last, the higher quality
              wins, and raw wins a tie.  A NaN quality ranks last, so any finite
              quality beats it.  If both qualities are NaN, the gradient result
              is kept.  With ``prior_overruled_is_spurious``, a result whose
              prior was overruled counts as spurious in this ranking.
        localization_uncertainty_scale: Scales the inter-pyramid-level peak
            migration (``consistency``, in px) into an added translation
            uncertainty.  The peak-curvature covariance measures only the
            statistical (photon / residual) precision at the winning peak; a
            peak that walks between pyramid levels is empirically less well
            localized than a peak that does not, so
            ``(scale * consistency)**2`` is added in quadrature to the
            translation covariance diagonal.  ``0.0`` (default) disables it
            and leaves the bare peak-curvature covariance.
        logger: The logger to use for the navigation.
        final_refinement: The sub-pixel refinement of the final full-resolution
            pass (see :func:`evaluate_candidate`).  Every coarser pyramid level uses
            ``'cross_power'`` whatever this is, so the level shifts and the
            ``consistency`` computed from them do not depend on it.
        outside_light: When given, the final pass also measures how far its answer
            moves when the light far from the model is replaced by the sky level (see
            :class:`OutsideLightProbe`); only the cross-power refinements measure it.
        prior_overruled_is_spurious: Only for ``use_gradient='auto'``.  When True,
            the mode choice treats a result with ``prior_overruled`` set as spurious,
            so a mode whose answer the caller would discard loses to one it keeps.
            The returned ``spurious`` is unchanged.

    Returns:
        A dictionary containing the navigation result:
        - offset: The ``(dv, du)`` displacement that carries the model onto the
          image.  A displacement is a difference of two positions, so it belongs
          to no pixel coordinate system and crosses between them unchanged.
        - peak_vu: The final pass's winning whole-pixel peak as a signed ``(v, u)``
          lag, before the sub-pixel refinement.
        - cov: The covariance matrix, measured at the final pass's winning peak (the
          coarser levels measure none).
        - sigma_xy: The sigma_xy.
        - quality: The quality of the navigation.
        - metric: The metric used for the navigation.
        - consistency: The consistency of the navigation.
        - spurious: True if the navigation is spurious, False otherwise.  It is
          True when the quality is below ``quality_thresh`` or NaN, when the
          consistency exceeds ``consistency_tol``, or when ``at_edge`` is True.
        - at_edge: True if the winning peak may be only the best cell inside the
          search window: a cell next to its whole-pixel peak, which can lie beyond the
          window, has a higher correlation, or the refined offset reaches the
          window's bound on an axis.  Always False without ``max_offset_vu``.
        - window_stopped_vu: A ``(v, u)`` pair of booleans, each True when the final
          pass's sub-pixel refinement stopped at the border of its search window on
          that axis (see :func:`evaluate_candidate`).
        - prior_overruled: True if a final-pass candidate farther than
          ``consistency_tol`` from the winner has the higher quality before the
          prior penalty, so the full-resolution surface prefers a different answer
          from the one the coarser levels led to.  It does not set ``spurious``; each
          caller decides what the disagreement means for its own answer.
        - outside_light_shift_px: How far in pixels the final pass's answer moves
          when the light far from the model is replaced by the sky level.  Present
          only when ``outside_light`` is given, the final refinement is a cross-power
          one, and the final pass found a peak.

    Notes:
        The metrics are:

        - PSR (Peak-to-Sidelobe Ratio):
          Measures peak distinctness as (peak - mean_sidelobe) / std_sidelobe,
          where the sidelobe region excludes the peak neighborhood.

        - PMR (Peak-to-Mean Ratio):
          Ratio of the global maximum correlation value to the mean of all correlation values;
          indicates how dominant the main peak is over the average background.

        - PER (Peak-to-Energy Ratio):
          Ratio of the squared peak value to the total correlation energy (sum of squares);
          reflects how much of the total response energy is concentrated in the main peak.
    """

    # Refuse a bad name before any pass runs; otherwise it would surface only in the final
    # pass, or not at all when no level finds a peak.
    if final_refinement not in SUBPIXEL_REFINEMENTS:
        raise ValueError(
            f'final_refinement must be one of {", ".join(SUBPIXEL_REFINEMENTS)}, '
            f'not {final_refinement!r}'
        )

    if logger is None:
        logger = IMAGE_LOGGER

    if use_gradient == 'auto':

        def _tier_clean(result: dict[str, Any]) -> bool:
            """Tell whether a mode's result passes the caller's spurious test."""
            overruled = prior_overruled_is_spurious and bool(result['prior_overruled'])
            return not (result['spurious'] or overruled)

        logger.debug('Auto-gradient: running raw-intensity pass')
        result_raw = navigate_with_pyramid_kpeaks(
            image,
            model,
            mask,
            pyramid_levels=pyramid_levels,
            max_peaks=max_peaks,
            upsample_factor=upsample_factor,
            metric=metric,
            quality_thresh=quality_thresh,
            consistency_tol=consistency_tol,
            nms_radius=nms_radius,
            prior_weight_final=prior_weight_final,
            max_offset_vu=max_offset_vu,
            data_mask=data_mask,
            use_gradient=False,
            refine_lowpass_sigma_px=refine_lowpass_sigma_px,
            localization_uncertainty_scale=localization_uncertainty_scale,
            logger=logger,
            final_refinement=final_refinement,
            outside_light=outside_light,
        )
        logger.debug('Auto-gradient: running gradient-magnitude pass')
        result_grad = navigate_with_pyramid_kpeaks(
            image,
            model,
            mask,
            pyramid_levels=pyramid_levels,
            max_peaks=max_peaks,
            upsample_factor=upsample_factor,
            metric=metric,
            quality_thresh=quality_thresh,
            consistency_tol=consistency_tol,
            nms_radius=nms_radius,
            prior_weight_final=prior_weight_final,
            max_offset_vu=max_offset_vu,
            data_mask=data_mask,
            use_gradient=True,
            refine_lowpass_sigma_px=refine_lowpass_sigma_px,
            localization_uncertainty_scale=localization_uncertainty_scale,
            logger=logger,
            final_refinement=final_refinement,
            outside_light=outside_light,
        )
        # Pick the better result by ordered tiers. At-edge comes before
        # quality: a mode with no real peak will often drift to the search
        # boundary where the bidirectional NCC overlap weight maximizes, and
        # the resulting false peak can still score high quality against a
        # plateau of similar values -- so an at-edge result must lose to any
        # interior result even if the interior result has lower quality.
        #   1. A pass that found a peak beats one that found none.  A pass with no
        #      peak returns quality -inf and offset (0, 0) with at_edge False, so
        #      without this tier its empty answer beat a peak at the window edge, and
        #      the correlation came back empty although one mode had found a peak
        #      (#1044).  A NaN quality belongs to a peak whose quality cannot be
        #      measured, so it counts as found.
        #   2. Non-spurious beats spurious.
        #   3. Not-at-edge beats at-edge.
        #   4. Higher quality wins within the same tier, and raw wins a tie.  A NaN
        #      quality ranks last (quality_rank_key), so a finite quality beats it.
        #      If both are NaN, neither answer is better, and gradient wins, as it
        #      did before NaN was ranked (#943).  This matters because the winning
        #      spurious result feeds the body-witness veto and can change a frame's
        #      status.  Ranking NaN changes only the finite-versus-NaN case.
        #      A caller that discards an overruled-prior answer (the disc does) sets
        #      ``prior_overruled_is_spurious``, so tier 1 also counts that flag and
        #      the mode choice does not hand it an answer it will throw away.  The
        #      returned ``spurious`` stays caller-neutral.
        raw_tier = (
            result_raw['quality'] != -math.inf,
            _tier_clean(result_raw),
            not result_raw['at_edge'],
        )
        grad_tier = (
            result_grad['quality'] != -math.inf,
            _tier_clean(result_grad),
            not result_grad['at_edge'],
        )
        both_nan = math.isnan(result_raw['quality']) and math.isnan(result_grad['quality'])
        reason_parts = []
        if raw_tier != grad_tier:
            winner = result_raw if raw_tier > grad_tier else result_grad
            chosen = 'raw' if raw_tier > grad_tier else 'gradient'
            if raw_tier[0] != grad_tier[0]:
                reason_parts.append('a found peak beats a missing one')
            if raw_tier[1] != grad_tier[1]:
                reason_parts.append('non-spurious beats spurious')
            if raw_tier[2] != grad_tier[2]:
                reason_parts.append('interior beats at-edge')
        elif not both_nan and quality_rank_key(result_raw['quality']) >= quality_rank_key(
            result_grad['quality']
        ):
            winner = result_raw
            chosen = 'raw'
            reason_parts.append('higher quality')
        else:
            winner = result_grad
            chosen = 'gradient'
            reason_parts.append('higher quality')
        logger.debug(
            'Auto-gradient: picked %s (%s) -- '
            'raw: quality=%.3f spurious=%s at_edge=%s; '
            'grad: quality=%.3f spurious=%s at_edge=%s',
            chosen,
            ', '.join(reason_parts),
            result_raw['quality'],
            result_raw['spurious'],
            result_raw['at_edge'],
            result_grad['quality'],
            result_grad['spurious'],
            result_grad['at_edge'],
        )
        winner['used_gradient'] = chosen == 'gradient'
        return winner

    if pyramid_levels < 1:
        raise ValueError(f'pyramid_levels must be >= 1; got {pyramid_levels}')

    logger.debug('Navigating with pyramid kpeaks:')
    logger.debug(f'  Pyramid levels: {pyramid_levels}')
    logger.debug(f'  Max peaks: {max_peaks}')
    logger.debug(f'  Upsample factor: {upsample_factor}')
    logger.debug(f'  Metric: {metric}')
    logger.debug(f'  Quality threshold: {quality_thresh}')
    logger.debug(f'  Consistency tolerance: {consistency_tol}')
    logger.debug(f'  NMS radius: {nms_radius}')
    logger.debug(f'  Prior weight final: {prior_weight_final}')
    logger.debug(f'  Use gradient: {use_gradient}')
    if max_offset_vu is not None:
        logger.debug(f'  Max offset V: {max_offset_vu[0]}, U: {max_offset_vu[1]}')

    # Coarse-to-fine prior sequence.  Each level passes its result as the prior
    # for the next finer level so that a bad coarse estimate is penalized at
    # the finer scale rather than allowed to set an unconstrained starting point.
    level_shifts = []
    coarser_prior_fullres: tuple[float, float] | None = None
    for lvl in range(pyramid_levels, 0, -1):
        s = 2 ** (lvl - 1)
        # Anti-alias the image prior to decimation to avoid peak shifts at coarse levels.
        # With a data mask the blur is a normalized convolution over the read pixels,
        # so an unread pixel contributes to no coarse pixel, and a coarse pixel is
        # read where at least half of its Gaussian footprint was.
        data_mask_downsampled: NDArrayBoolType | None = None
        if data_mask is None:
            image_blurred = gaussian_filter(image, sigma=s / 2.0)
            image_downsampled = image_blurred[::s, ::s]
        else:
            image_blurred, read_weight = read_weighted_blur(
                image, data_mask, s / 2.0, weight_min=_PYRAMID_READ_WEIGHT_MIN
            )
            image_downsampled = image_blurred[::s, ::s]
            data_mask_downsampled = read_weight[::s, ::s] >= _PYRAMID_READ_WEIGHT_MIN

        # Downsample model & mask with anti-aliasing
        # First blur them both with an appropriate Gaussian kernel so that simple downsampling
        # can be used.
        sigma = s / 2.0
        model_blurred = gaussian_filter(model, sigma=sigma)
        mask_blurred = gaussian_filter(mask.astype(float), sigma=sigma)
        model_downsampled = model_blurred[::s, ::s]
        mask_downsampled = mask_blurred[::s, ::s] > 0.5

        # Scale the full-res prior down to the current pyramid level's coordinates.
        prior_at_scale: tuple[float, float] | None = (
            (coarser_prior_fullres[0] / s, coarser_prior_fullres[1] / s)
            if coarser_prior_fullres is not None
            else None
        )

        # Scale the max offset limit to the current pyramid level.  Use ceiling
        # division so a fractional full-res margin still maps to a non-zero window
        # at coarse scales; clamp each component to at least 1 pixel.
        max_offset_at_scale: tuple[int, int] | None = (
            (
                max(1, math.ceil(max_offset_vu[0] / s)),
                max(1, math.ceil(max_offset_vu[1] / s)),
            )
            if max_offset_vu is not None
            else None
        )

        # At the coarsest level (no prior), a single peak suffices.
        # At finer levels, evaluate multiple candidates so the prior
        # from the coarser level can steer selection toward the correct peak.
        level_max_peaks = 1 if coarser_prior_fullres is None else max_peaks

        res_lvl = navigate_single_scale_kpeaks(
            image=image_downsampled,
            model=model_downsampled,
            mask=mask_downsampled,
            max_peaks=level_max_peaks,
            upsample_factor=upsample_factor,
            metric=metric,
            prior_shift=prior_at_scale,
            # When ``coarser_prior_fullres`` is still None (coarsest pyramid level),
            # ``prior_at_scale`` is None: set ``prior_weight`` to 0.0 so the coarsest
            # level's quality score has no prior penalty. Finer levels pass
            # ``prior_shift`` and use ``prior_weight_final``.
            prior_weight=prior_weight_final if prior_at_scale is not None else 0.0,
            nms_radius=nms_radius,
            max_offset_vu=max_offset_at_scale,
            data_mask=data_mask_downsampled,
            use_gradient=use_gradient,
            # A level contributes only its offset (the next level's prior and the
            # consistency test) and nothing reads its covariance, so it is not measured.
            covariance=False,
            logger=logger,
        )
        logger.debug(
            f'Correlation pyramid level {lvl} results: '
            f'offset {res_lvl["offset"][0] * s:.3f}, {res_lvl["offset"][1] * s:.3f}; '
            f'quality {res_lvl["quality"]:.3f}; '
            f'peak_val {res_lvl["peak_val"]:.3f}'
        )

        # Scale shift back to full res and record for the next finer level.
        shift_fullres = (res_lvl['offset'][0] * s, res_lvl['offset'][1] * s)
        level_shifts.append(shift_fullres)
        coarser_prior_fullres = shift_fullres

    # Consistency: max deviation to last level's shift
    shifts_arr = np.array(level_shifts, dtype=np.float64)
    final_prior = shifts_arr[-1]
    consistency = float(np.max(np.linalg.norm(shifts_arr - final_prior, axis=1)))
    logger.debug(f'Correlation final prior: {final_prior}')
    logger.debug(f'Correlation consistency: {consistency}')
    logger.debug('Performing final correlation pass')

    # Final level: K-peak evaluation with prior penalty
    result = navigate_single_scale_kpeaks(
        image=image,
        model=model,
        mask=mask,
        max_peaks=max_peaks,
        upsample_factor=upsample_factor,
        metric=metric,
        prior_shift=final_prior,
        prior_weight=prior_weight_final,
        nms_radius=nms_radius,
        max_offset_vu=max_offset_vu,
        data_mask=data_mask,
        use_gradient=use_gradient,
        # Band-limit only the full-resolution sub-pixel refinement; the coarse
        # pyramid levels keep their sharp surfaces for integer-peak selection.
        refine_lowpass_sigma_px=refine_lowpass_sigma_px,
        # Only this pass takes the caller's refinement.  The coarser levels keep the
        # cross-power refinement because the consistency test compares their shifts
        # with ``consistency_tol`` (2 px by default): refining them on the NCC moved
        # Cassini WAC ring frames across it and marked good results spurious (#929).
        refinement=final_refinement,
        outside_light=outside_light,
        logger=logger,
    )

    at_edge = False
    if max_offset_vu is not None:
        # The search window ends where the model stops: the surface just beyond it is
        # computed but the candidates are drawn only from inside.  The result is at
        # the edge when the answer cannot be the surface's maximum: a higher cell
        # beside the whole-pixel peak and beyond the window, or a refined offset that
        # reaches the window's bound.  A peak that is the surface's local maximum is
        # kept even one pixel inside the window.
        at_edge = bool(
            result['peak_on_slope']
            or abs(result['offset'][0]) >= max_offset_vu[0]
            or abs(result['offset'][1]) >= max_offset_vu[1]
        )
    # Written so a NaN quality fails it: the PSR is NaN when every valid shift lies
    # within the peak's guard radius, as on a tiny frame or template.  Such a peak
    # cannot be compared with a sidelobe.  Every ranking of candidates by quality
    # puts a NaN last, level with -inf (quality_rank_key).
    quality_ok = bool(result['quality'] >= quality_thresh)
    # The coarser levels steer the final pass through the prior penalty.  When a
    # candidate farther from the winner than the consistency tolerance has the
    # higher quality before that penalty, the full-resolution surface prefers a
    # different answer from the one the coarse levels led to, and nothing in the
    # frame says which of the two is right.  On a long exposure of Iapetus the coarse
    # levels locked the template's limb onto the saturated albedo boundary 145 px
    # from the body, while the full-resolution surface peaked at the body (#1055).
    winner_peak_quality = quality_rank_key(result['peak_quality'])
    prior_overruled = any(
        quality_rank_key(c['peak_quality']) > winner_peak_quality
        and math.hypot(c['offset'][0] - result['offset'][0], c['offset'][1] - result['offset'][1])
        > consistency_tol
        for c in result['all_candidates']
    )
    spurious = (not quality_ok) or (consistency > consistency_tol) or at_edge
    if at_edge:
        logger.debug(
            'Correlation peak on the slope of a higher peak beyond the max-offset window, '
            'or refined offset at its bound; marking result spurious'
        )

    # Surface the per-peak telemetry from the final-pass single-scale
    # call so callers can derive a peak-to-runner-up ratio without
    # re-running the correlation.  Each entry is
    # ``(quality, offset_dv, offset_du)``; the winner is index 0 and
    # any runner-ups follow in descending quality order.
    all_candidates = result.get('all_candidates', [])
    top_k_peaks: list[tuple[float, float, float]] = [
        (
            float(c['quality']),
            float(c['offset'][0]),
            float(c['offset'][1]),
        )
        for c in all_candidates
    ]

    # Add the localization-spread uncertainty.  The peak-curvature
    # covariance measures the statistical precision at the winning peak
    # only; a peak that migrates across pyramid levels is empirically less
    # trustworthy than a stable one, so fold ``(scale * consistency)**2``
    # into the translation covariance diagonal (no-op when the scale is
    # 0.0 or the peak is perfectly consistent).
    cov_out = np.asarray(result['cov'], np.float64).copy()
    sigma_xy_out = result['sigma_xy']
    if localization_uncertainty_scale > 0.0 and cov_out.shape == (2, 2):
        localization_var = (localization_uncertainty_scale * consistency) ** 2
        cov_out[0, 0] += localization_var
        cov_out[1, 1] += localization_var
        sigma_xy_out = (
            float(np.sqrt(cov_out[0, 0])),
            float(np.sqrt(cov_out[1, 1])),
        )

    ret = {
        'offset': result['offset'],
        'peak_vu': result['peak_vu'],
        'cov': cov_out,
        'sigma_xy': sigma_xy_out,
        'quality': result['quality'],
        'metric': metric,
        'consistency': consistency,
        'spurious': bool(spurious),
        'at_edge': bool(at_edge),
        'window_stopped_vu': result['window_stopped_vu'],
        'prior_overruled': bool(prior_overruled),
        'used_gradient': bool(use_gradient),
        'top_k_peaks': top_k_peaks,
    }
    if 'outside_light_shift_px' in result:
        ret['outside_light_shift_px'] = result['outside_light_shift_px']

    logger.debug(
        f'Correlation result: '
        f'offset dU {result["offset"][1]:.3f}, dV {result["offset"][0]:.3f}; '
        f'sigma U {sigma_xy_out[1]:.3f}, V {sigma_xy_out[0]:.3f}; '
        f'consistency {consistency:.3f}; '
        f'spurious {spurious}'
    )

    return ret
