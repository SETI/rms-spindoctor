"""DAOPHOT-style star detection helpers.

The orchestrator never calls this module -- predicted-from-catalog star
features are emitted by ``NavModelStars.to_features`` directly.  The
detector exists so a downstream technique (``StarRefineNav`` etc.) can
sweep the image for centroidable stars when the catalog match is
ambiguous; keeping it in the same package as the catalog reduction
guarantees the matched filter, the smear-aware kernel, and the
shape-based cuts stay in sync.

The pipeline is the canonical DAOPHOT sequence in three stages:

1. **Matched filter.**  Cross-correlate the image with the smeared PSF
   kernel.  The peak amplitude at each pixel is the maximum-likelihood
   estimate of an unsmoothed star signal at that location.
2. **Local maxima.**  Find every pixel that is the local maximum in a
   window matched to the PSF support and is above the per-image
   detection threshold (``k * image_noise_sigma`` after matched
   filtering).
3. **Centroid + cuts.**  Fit a Gaussian to a small box around each
   maximum.  Stars hitting the saturation DN are centered by a fit that
   leaves out their clipped pixels (:func:`centroid_fit_masked`, which the
   star techniques share).  Hot pixels and
   asymmetric stars are rejected via classic DAOPHOT sharpness /
   roundness criteria.

CCD bloom columns are detected up-front so saturated bright stars are
not double-counted as multiple detections along the bloom trail.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.ndimage import correlate, maximum_filter
from scipy.optimize import least_squares
from scipy.special import erf

from spindoctor.nav_model.stars.predicted_snr import psf_sigma_px

if TYPE_CHECKING:  # pragma: no cover - typing-only import
    from psfmodel import PSF

    from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType

__all__ = [
    'DAOPHOT_DEFAULT_DETECTION_SIGMA',
    'DAOPHOT_DEFAULT_ROUNDNESS_BOUND',
    'DAOPHOT_DEFAULT_SHARPNESS_MAX',
    'DAOPHOT_DEFAULT_SHARPNESS_MIN',
    'DetectedSource',
    'apply_shape_cuts',
    'centroid_fit_masked',
    'centroid_gaussian_fit',
    'clipped_run_is_bleed',
    'detect_ccd_bloom_columns',
    'detect_sources',
    'masked_matched_filter_image',
    'matched_filter_image',
    'moment_follows_bleed',
]


DAOPHOT_DEFAULT_DETECTION_SIGMA: float = 4.0
"""Threshold (in image_noise_sigma) for matched-filter peaks.

Matches the DAOPHOT convention of "minimum sigma above sky for a real
source" before shape-based cuts.  Below 4 sigma the cosmic-ray-driven
false-positive rate dominates real detections.
"""


DAOPHOT_DEFAULT_SHARPNESS_MIN: float = 0.2
"""Minimum DAOPHOT sharpness for a real star.

Sharpness < 0.2 is dominated by single-pixel hot spikes; the wing
contribution is too small to be a star.
"""


DAOPHOT_DEFAULT_SHARPNESS_MAX: float = 1.0
"""Maximum DAOPHOT sharpness for a real star.

Sharpness > 1.0 indicates an extended source (galaxy / blended pair)
whose central pixel does not dominate.
"""


DAOPHOT_DEFAULT_ROUNDNESS_BOUND: float = 1.0
r"""Maximum \|roundness\| for a real star.

Computed as the per-axis Gaussian-marginal asymmetry; \> 1 in absolute
value points at a CCD bloom or one-axis trail rather than a smear-
oriented PSF.
"""


@dataclass(frozen=True)
class DetectedSource:
    """One source returned by ``detect_sources``.

    Parameters:
        v: Sub-pixel V (row) centroid.
        u: Sub-pixel U (column) centroid.
        peak_dn: Matched-filter peak amplitude at the centroid.
        sharpness: DAOPHOT sharpness statistic.
        roundness: DAOPHOT roundness statistic (signed).
        saturated: True when the central pixel hit the saturation DN.
    """

    v: float
    u: float
    peak_dn: float
    sharpness: float
    roundness: float
    saturated: bool


def matched_filter_image(image: NDArrayFloatType, *, kernel: NDArrayFloatType) -> NDArrayFloatType:
    """Return the matched-filter response of ``image`` against ``kernel``.

    Implements the standard DAOPHOT matched filter: subtract the
    kernel mean, normalize to unit-energy, and convolve.  The peak
    amplitude at each pixel is then the linear-least-squares estimate
    of the signal scale at that location.

    Parameters:
        image: 2-D float input array.
        kernel: PSF stamp produced by ``psf.eval_rect`` (smear-aware
            when smear is non-trivial).

    Returns:
        Matched-filter response array of the same shape as ``image``.

    Raises:
        ValueError: If ``kernel`` has zero norm (e.g. an all-zero
            stamp).
    """
    if image.ndim != 2:
        raise TypeError(f'matched_filter_image requires a 2-D image; got ndim={image.ndim}')
    if kernel.ndim != 2:
        raise TypeError(f'matched_filter_image kernel must be 2-D; got ndim={kernel.ndim}')
    k = kernel.astype(np.float64)
    k_mean = float(np.mean(k))
    k = k - k_mean
    norm_sq = float(np.sum(k * k))
    if norm_sq <= 0.0:
        raise ValueError('matched_filter_image kernel has zero energy after mean subtraction')
    k = k / norm_sq
    response: NDArrayFloatType = correlate(image.astype(np.float64), k, mode='reflect')
    return response


def masked_matched_filter_image(
    image: NDArrayFloatType,
    unread: NDArrayBoolType,
    *,
    kernel: NDArrayFloatType,
    min_energy_fraction: float,
) -> NDArrayFloatType:
    """Return the matched-filter response of ``image`` from its read pixels only.

    At each pixel the kernel's support is cut to the pixels that are read (the pixels
    beyond the array count as unread).  The kernel is re-mean-subtracted over that read
    support, and the amplitude is the least-squares scale of that kernel against the read
    pixels, ``sum(k' I) / sum(k'^2)``.  Where the whole support is read this is the
    response of :func:`matched_filter_image`.  No unread value enters the sums: the image
    is replaced by ``0.0`` there before any arithmetic.

    The response is valid only where the read part of the kernel carries at least
    ``min_energy_fraction`` of the kernel's energy (the sum of squares of the kernel less
    its mean) and the kernel's core, the pixels within one pixel of its center, is read
    in full.  A star's brightness is set by its core, so a response that never saw the
    core says nothing of a star.  Everywhere else the response is ``-inf``, so a local
    maximum search never selects it.

    Parameters:
        image: 2-D float input array.
        unread: ``True`` where a pixel of ``image`` is unread; same shape as ``image``.
        kernel: PSF stamp, odd on both sides.
        min_energy_fraction: Least fraction of the kernel's energy on the read pixels.

    Returns:
        Response array of the shape of ``image``, ``-inf`` where it is not valid.

    Raises:
        ValueError: If ``kernel`` has zero energy after mean subtraction, or ``unread``
            does not have the shape of ``image``.
    """
    if image.ndim != 2 or kernel.ndim != 2:
        raise TypeError('masked_matched_filter_image requires a 2-D image and kernel')
    if unread.shape != image.shape:
        raise ValueError(f'unread shape {unread.shape} differs from image shape {image.shape}')
    k = kernel.astype(np.float64)
    centered_energy = float(np.sum((k - np.mean(k)) ** 2))
    if centered_energy <= 0.0:
        raise ValueError(
            'masked_matched_filter_image kernel has zero energy after mean subtraction'
        )
    read = ~unread
    read_f = read.astype(np.float64)
    signal = np.where(read, np.asarray(image, np.float64), 0.0)
    ones = np.ones_like(k)
    count = correlate(read_f, ones, mode='constant', cval=0.0)
    sum_k = correlate(read_f, k, mode='constant', cval=0.0)
    sum_kk = correlate(read_f, k * k, mode='constant', cval=0.0)
    sum_ki = correlate(signal, k, mode='constant', cval=0.0)
    sum_i = correlate(signal, ones, mode='constant', cval=0.0)
    # Energy of the read part of the kernel, taken about the mean of the whole kernel.
    k_c = k - float(np.mean(k))
    read_energy = correlate(read_f, k_c * k_c, mode='constant', cval=0.0)
    core = np.zeros_like(k)
    cv, cu = k.shape[0] // 2, k.shape[1] // 2
    core[max(cv - 1, 0) : cv + 2, max(cu - 1, 0) : cu + 2] = 1.0
    core_read = correlate(read_f, core, mode='constant', cval=0.0)
    safe_count = np.where(count > 0.0, count, 1.0)
    mean_k = sum_k / safe_count
    centered_ki = sum_ki - mean_k * sum_i
    centered_kk = sum_kk - sum_k * mean_k
    # A footprint read in full passes whatever the fraction; the two energies are summed
    # in different orders, so the comparison alone can fail on roundoff at a fraction of 1.
    fully_read = count >= float(k.size) - 0.5
    valid = (
        ((read_energy >= min_energy_fraction * centered_energy) | fully_read)
        & (core_read >= float(core.sum()) - 0.5)
        & (centered_kk > 0.0)
    )
    response = np.full(image.shape, -np.inf)
    response[valid] = centered_ki[valid] / centered_kk[valid]
    out: NDArrayFloatType = response
    return out


def detect_ccd_bloom_columns(
    image: NDArrayFloatType, *, full_well_dn: float, min_run: int = 5
) -> NDArrayBoolType:
    """Mark CCD bloom columns where saturation runs vertically.

    A bloom column is detected when at least ``min_run`` consecutive
    saturated pixels appear in any single column.  The whole column is
    marked, not just the saturated stretch, so single-pixel detections
    on the bloom trail are correctly suppressed.

    Parameters:
        image: 2-D float input array.
        full_well_dn: Per-instrument full-well DN.
        min_run: Minimum consecutive saturated pixels to declare a
            bloom column.

    Returns:
        Boolean mask of the same shape as ``image`` with True over the
        identified bloom columns.

    Raises:
        ValueError: If ``min_run`` is < 2.
    """
    if min_run < 2:
        raise ValueError(f'min_run must be >= 2; got {min_run}')
    saturated = image >= full_well_dn
    rows, cols = image.shape
    mask = np.zeros_like(image, dtype=bool)
    for col in range(cols):
        run = 0
        max_run = 0
        for row in range(rows):
            if saturated[row, col]:
                run += 1
                if run > max_run:
                    max_run = run
            else:
                run = 0
        if max_run >= min_run:
            mask[:, col] = True
    return mask


def _local_max_mask(response: NDArrayFloatType, *, size: int, threshold: float) -> NDArrayBoolType:
    """Return a boolean mask True at pixels that are local maxima > threshold."""
    local_max = maximum_filter(response, size=size, mode='reflect')
    out: NDArrayBoolType = (response == local_max) & (response > threshold)
    return out


def centroid_gaussian_fit(
    box: NDArrayFloatType,
) -> tuple[float, float]:
    """Fit a 2-D Gaussian centroid to a small detection box.

    Uses the standard DAOPHOT moment-form: the centroid is
    ``sum(coord * (box - bg)) / sum(box - bg)`` over pixels above the
    box-median background.  The box is small enough (3-5 px on a side)
    that this matches the iterative least-squares centroid to
    sub-pixel agreement.

    Parameters:
        box: Square detection box, ``(2N+1, 2N+1)``.

    Returns:
        ``(dv, du)`` offset in pixels from the center of ``box``.
    """
    if box.ndim != 2 or box.shape[0] != box.shape[1] or box.shape[0] % 2 == 0:
        raise ValueError(f'centroid box must be square odd; got shape {box.shape}')
    n = (box.shape[0] - 1) // 2
    bg = float(np.median(box))
    sub = box - bg
    sub = np.clip(sub, 0.0, None)
    total = float(np.sum(sub))
    if total <= 0.0:
        return 0.0, 0.0
    coords = np.arange(-n, n + 1, dtype=np.float64)
    cv = float(np.sum(coords[:, None] * sub) / total)
    cu = float(np.sum(coords[None, :] * sub) / total)
    return cv, cu


_SATURATED_FIT_PARAMS = 6
"""Free parameters of the saturated-star fit: center (2), widths (2), flux, background."""

_SATURATED_FIT_MIN_SIGMA_PX = 0.05
"""Smallest Gaussian width the saturated-star fit may reach, which keeps it finite."""

_CENTER_BOUND_TOLERANCE_PX = 1.0e-6

#: A clipped region is a bleed when it extends this many times farther along one axis than
#: across it, and at least ``_BLEED_MIN_LENGTH_PX`` pixels.
_BLEED_MIN_ASPECT = 2.5
_BLEED_MIN_LENGTH_PX = 4

#: Rows of clipped pixels past the widest rows that make a bleed rather than the core's taper.
_BLEED_MIN_TAIL_ROWS = 2

#: Most rows by which a bleed's clipped run past the core on one side may outrun the other
#: for the run's middle to stay the star's center.
_BLEED_MAX_TAIL_IMBALANCE_ROWS = 1
"""How near a bound of the box a fitted center may lie and still count as at the bound.

The bounded solver keeps its solution strictly inside the bound, by a rounding error, so a
center it pins at the bound is only ever that far inside it.
"""


def _pixel_integrated_gaussian(
    shape: tuple[int, ...], params: NDArrayFloatType
) -> NDArrayFloatType:
    """Return an elliptical Gaussian integrated over each pixel, plus a background.

    Parameters:
        shape: ``(rows, cols)`` of the box.
        params: ``(v, u, sigma_v, sigma_u, flux, background)``; pixel ``(i, j)`` covers
            ``[i - 0.5, i + 0.5]`` by ``[j - 0.5, j + 0.5]``.

    Returns:
        The model box.
    """
    center_v, center_u, sigma_v, sigma_u, flux, background = (float(p) for p in params)
    edges_v = (np.arange(shape[0] + 1, dtype=np.float64) - 0.5 - center_v) / sigma_v
    edges_u = (np.arange(shape[1] + 1, dtype=np.float64) - 0.5 - center_u) / sigma_u
    share_v = np.diff(erf(edges_v / math.sqrt(2.0))) / 2.0
    share_u = np.diff(erf(edges_u / math.sqrt(2.0))) / 2.0
    model: NDArrayFloatType = flux * share_v[:, None] * share_u[None, :] + background
    return model


def _bleed_wake(clipped: NDArrayBoolType) -> NDArrayBoolType | None:
    """Return the pixels of a one-sided column bleed's wake, else None.

    A saturated star whose charge runs past the full well along a column clips a long
    narrow run beyond its core.  The core is the widest rows of the clipped region; the
    run of at least two narrower rows past it on one side is the wake, the charge the core spilled,
    which says nothing about where the core is.  The wake is those rows, the row after
    them (the unclipped skirt of the bleed), and everything in them.  A region that is
    not elongated, whose widest part is a single pixel (the core cannot be told from the
    run), or whose narrow rows lie on both sides of the core (a symmetric bleed, whose
    middle is the center) has no wake to leave out.

    Parameters:
        clipped: ``True`` where a pixel of the box is saturated.

    Returns:
        A boolean array of ``clipped``'s shape, True on the wake; ``None`` when there is
        none to leave out.
    """
    for transposed in (False, True):
        grid = clipped.T if transposed else clipped
        rows = np.flatnonzero(grid.any(axis=1))
        cols = np.flatnonzero(grid.any(axis=0))
        length = int(rows[-1] - rows[0] + 1) if rows.size else 0
        width = int(cols[-1] - cols[0] + 1) if cols.size else 0
        if length < _BLEED_MIN_LENGTH_PX or length < _BLEED_MIN_ASPECT * width:
            continue
        widths = grid.sum(axis=1)
        widest = int(widths.max())
        if widest < 2:
            return None
        core = np.flatnonzero(widths == widest)
        # A row or two of taper either side of the widest rows is the core's own roundness;
        # a run of at least two rows past it is the bleed.
        narrow_before = int(core[0] - rows[0]) >= _BLEED_MIN_TAIL_ROWS
        narrow_after = int(rows[-1] - core[-1]) >= _BLEED_MIN_TAIL_ROWS
        if narrow_before == narrow_after:
            return None
        wake = np.zeros_like(grid)
        if narrow_after:
            last = int(rows[-1])
            wake[core[-1] + 1 : min(last + 2, grid.shape[0]), :] = True
        else:
            first = int(rows[0])
            wake[max(first - 1, 0) : core[0], :] = True
        out: NDArrayBoolType = wake.T if transposed else wake
        return out
    return None


def clipped_run_is_bleed(clipped: NDArrayBoolType, max_core_px: int) -> bool:
    """Return whether the clipped pixels run as long as a bleed or a streak.

    Parameters:
        clipped: ``True`` where a pixel of the box is saturated.
        max_core_px: The shortest clipped extent, along either axis, of a bleed or a streak.

    Returns:
        True when the clipped pixels extend ``max_core_px`` or more along either axis.
    """
    rows = np.flatnonzero(clipped.any(axis=1))
    cols = np.flatnonzero(clipped.any(axis=0))
    return bool(
        rows.size
        and (rows[-1] - rows[0] + 1 >= max_core_px or cols[-1] - cols[0] + 1 >= max_core_px)
    )


def moment_follows_bleed(clipped: NDArrayBoolType, max_core_px: int) -> bool:
    """Return whether a bleed pulls a brightness moment off the star.

    The moment of a bleed is near the middle of its clipped pixels.  Along the bleed's
    longer axis the core is the widest rows; when the clipped run past the core on one
    side is the length of the run on the other, to within
    ``_BLEED_MAX_TAIL_IMBALANCE_ROWS``, the middle is the star.  When one side's run is
    longer, or no row of the run is narrower than its widest so that no core can be told
    from it, the moment is pulled along the bleed.

    Parameters:
        clipped: ``True`` where a pixel of the box is saturated.
        max_core_px: The shortest clipped extent, along either axis, of a bleed or a streak.

    Returns:
        True when the clipped pixels are a bleed or a streak (:func:`clipped_run_is_bleed`)
        whose runs past the core differ by more than ``_BLEED_MAX_TAIL_IMBALANCE_ROWS``, or
        that has no core wider than the run.
    """
    if not clipped_run_is_bleed(clipped, max_core_px):
        return False
    rows = np.flatnonzero(clipped.any(axis=1))
    cols = np.flatnonzero(clipped.any(axis=0))
    grid = clipped if rows[-1] - rows[0] >= cols[-1] - cols[0] else clipped.T
    widths = grid.sum(axis=1)
    along = np.flatnonzero(widths)
    widest = int(widths.max())
    if np.all(widths[along] == widest):
        return True
    core = np.flatnonzero(widths == widest)
    before = int(core[0] - along[0])
    after = int(along[-1] - core[-1])
    return abs(before - after) > _BLEED_MAX_TAIL_IMBALANCE_ROWS


def centroid_fit_masked(
    box: NDArrayFloatType,
    clipped: NDArrayBoolType | None,
    *,
    psf_sigma_px: float,
    ignored: NDArrayBoolType | None,
    max_core_px: int,
) -> tuple[float, float] | None:
    """Return a star's centroid from a fit that leaves out its clipped and ignored pixels.

    A saturated star's core is cut flat at the saturation level.  Its pixels show where
    the core is but not how bright it is, and a brightness-weighted moment of the box is
    pulled by which pixels happen to clip, by a few hundredths of a pixel that change
    with where the star falls inside its pixel.  The pixels around the core still follow
    the point-spread function, so this fits a Gaussian integrated over each pixel, with
    its own width along each axis, plus a constant background, to the pixels that did
    not clip.  A clipped pixel only bounds the fit from below: the model may rise above
    its value but not fall below it.  The widths start at ``psf_sigma_px`` and are free,
    so a star wider or narrower than the nominal point-spread function, or smeared along
    an axis, is still centered by its symmetry.

    A box with no clipped pixel (``clipped`` ``None``) is a star with lost pixels: the fit
    reads the pixels that remain, so the lost light does not pull the center the way a
    moment over zero-filled pixels does.

    A one-sided column bleed (a core with a longer, narrower clipped run past it on one
    side, :func:`_bleed_wake`) is fitted without that wake: the core's clipped pixels bound
    the fit and the pixels around them that follow the point-spread function center it.

    A clipped run as long as ``max_core_px`` along either axis is a column bleed, where
    charge past the full well has moved along the column into the clipped pixels and the
    unclipped ones beside them, or a streak.  No point-spread function describes the
    pixels around it, so it is left to the caller.

    Parameters:
        box: The pixels around the star, any rectangle.
        clipped: ``True`` where a pixel of ``box`` is saturated; ``None`` when none is.
        psf_sigma_px: The nominal Gaussian sigma of a star, in pixels, where the fit
            starts.
        ignored: ``True`` where a pixel of ``box`` is left out of the fit (a missing
            pixel); ``None`` when none is.
        max_core_px: The shortest clipped extent, along either axis, of a bleed or a
            streak.

    Returns:
        The ``(v, u)`` center in the box's pixel indices (pixel centers at integers), or
        ``None`` when the clipped pixels are a bleed or a streak, ``psf_sigma_px`` is below
        the fit's width floor (the fit could not start inside its bounds), fewer unclipped
        pixels than the fit has free parameters remain, the unclipped pixels lie in fewer
        than three rows or three columns, the fit fails, or its center lies at or beyond a
        bound of the box (the star is where the read pixels end, not measured by them).
    """
    data = np.asarray(box, np.float64)
    if clipped is None:
        clipped = np.zeros(data.shape, dtype=bool)
    wake = _bleed_wake(clipped)
    if wake is not None:
        # The wake of a one-sided bleed is left out of the fit and the core's clipped
        # pixels bound it, so the center is the PSF's, not the bleed's.
        ignored = wake if ignored is None else (ignored | wake)
        clipped = clipped & ~wake
    if clipped_run_is_bleed(clipped, max_core_px):
        return None
    used = np.ones(data.shape, dtype=bool) if ignored is None else ~ignored
    free = used & ~clipped
    bound = used & clipped
    if int(free.sum()) <= _SATURATED_FIT_PARAMS:
        return None
    if free.any(axis=1).sum() < 3 or free.any(axis=0).sum() < 3:
        # An axis read in fewer than three lines cannot tell its center, width and flux apart.
        return None
    background = float(np.median(data[free]))
    light = np.where(used, np.clip(data - background, 0.0, None), 0.0)
    total = float(light.sum())
    if total <= 0.0:
        return None
    rows, cols = data.shape
    vs = np.arange(rows, dtype=np.float64)
    us = np.arange(cols, dtype=np.float64)
    floor = _SATURATED_FIT_MIN_SIGMA_PX
    if psf_sigma_px < floor:
        return None
    start = np.array(
        [
            float(np.sum(vs[:, None] * light) / total),
            float(np.sum(us[None, :] * light) / total),
            psf_sigma_px,
            psf_sigma_px,
            total,
            background,
        ]
    )
    lower = np.array([-0.5, -0.5, floor, floor, 0.0, -np.inf])
    upper = np.array([rows - 0.5, cols - 0.5, np.inf, np.inf, np.inf, np.inf])

    def residuals(params: NDArrayFloatType) -> NDArrayFloatType:
        diff = _pixel_integrated_gaussian(data.shape, params) - data
        out: NDArrayFloatType = np.concatenate((diff[free], np.minimum(diff[bound], 0.0)))
        return out

    fit = least_squares(residuals, start, bounds=(lower, upper), x_scale='jac')
    if not fit.success:
        return None
    center_v, center_u = float(fit.x[0]), float(fit.x[1])
    margin = _CENTER_BOUND_TOLERANCE_PX
    if not (
        margin - 0.5 < center_v < rows - 0.5 - margin
        and margin - 0.5 < center_u < cols - 0.5 - margin
    ):
        # A center held back by the box bound is where the read pixels run out, not a
        # measurement; the bounded solver stops a rounding error inside the bound.
        return None
    return center_v, center_u


def _sharpness_roundness(
    box: NDArrayFloatType,
) -> tuple[float, float]:
    """Return DAOPHOT sharpness and roundness for a small detection box.

    ``sharpness = (peak - mean(neighbors)) / peak`` measures how much
    the central pixel dominates its neighbors.  ``roundness`` is the
    signed fractional difference between the box's two marginal
    Gaussian widths; it points to bloom or one-axis trails when its
    absolute value exceeds ``DAOPHOT_DEFAULT_ROUNDNESS_BOUND``.

    Parameters:
        box: Square detection box.

    Returns:
        ``(sharpness, roundness)`` pair.
    """
    if box.ndim != 2 or box.shape[0] != box.shape[1] or box.shape[0] % 2 == 0:
        raise ValueError(f'shape-cut box must be square odd; got shape {box.shape}')
    n = (box.shape[0] - 1) // 2
    center = float(box[n, n])
    if center <= 0.0:
        return 0.0, 0.0
    neighbor_sum = float(np.sum(box) - center)
    neighbor_count = box.size - 1
    sharp = (center - neighbor_sum / neighbor_count) / center
    col_marginal = np.sum(box, axis=0)
    row_marginal = np.sum(box, axis=1)
    col_var = _marginal_variance(col_marginal)
    row_var = _marginal_variance(row_marginal)
    if col_var + row_var == 0.0:
        return float(sharp), 0.0
    round_ = 2.0 * (col_var - row_var) / (col_var + row_var)
    return float(sharp), float(round_)


def _marginal_variance(profile: NDArrayFloatType) -> float:
    """Return the variance of a 1-D marginal profile around its center."""
    profile = np.asarray(profile, dtype=np.float64)
    n = (profile.size - 1) // 2
    coords = np.arange(-n, n + 1, dtype=np.float64)
    bg = float(np.median(profile))
    weights = np.clip(profile - bg, 0.0, None)
    total = float(np.sum(weights))
    if total <= 0.0:
        return 0.0
    mean = float(np.sum(coords * weights) / total)
    return float(np.sum((coords - mean) ** 2 * weights) / total)


def apply_shape_cuts(
    sharpness: float,
    roundness: float,
    *,
    sharp_min: float = DAOPHOT_DEFAULT_SHARPNESS_MIN,
    sharp_max: float = DAOPHOT_DEFAULT_SHARPNESS_MAX,
    round_bound: float = DAOPHOT_DEFAULT_ROUNDNESS_BOUND,
) -> bool:
    """Return True if a detection passes the DAOPHOT shape cuts.

    Parameters:
        sharpness: DAOPHOT sharpness from ``_sharpness_roundness``.
        roundness: DAOPHOT roundness from ``_sharpness_roundness``.
        sharp_min, sharp_max: Acceptance window for sharpness.
        round_bound: Maximum absolute roundness.

    Returns:
        True when the detection is keeper-quality.
    """
    if not (sharp_min <= sharpness <= sharp_max):
        return False
    return abs(roundness) <= round_bound


def detect_sources(
    image: NDArrayFloatType,
    *,
    psf: PSF,
    image_noise_sigma: float,
    full_well_dn: float,
    smear_kernel: NDArrayFloatType,
    bloom_mask: NDArrayBoolType | None = None,
    detection_sigma: float = DAOPHOT_DEFAULT_DETECTION_SIGMA,
) -> list[DetectedSource]:
    """Detect candidate stars in ``image`` and return one entry per surviving source.

    Three-stage pipeline:

    1. Matched-filter the image against ``smear_kernel``.
    2. Find local maxima above ``detection_sigma * image_noise_sigma``.
    3. For each maximum, take the fit of :func:`centroid_fit_masked` when the
       box holds a pixel at ``full_well_dn`` and the fit finds a center, and a
       moment centroid otherwise, compute DAOPHOT sharpness/roundness, and
       pass the result through ``apply_shape_cuts``.

    Parameters:
        image: 2-D float input array.
        psf: PSF used for the matched-filter shape window.  Per-pixel
            sigma is obtained via
            :func:`spindoctor.nav_model.stars.predicted_snr.psf_sigma_px`,
            which reads ``sigma_x`` / ``sigma_y`` from
            ``psfmodel.GaussianPSF`` (averaged for anisotropic PSFs)
            and falls back to a single ``sigma`` attribute or
            ``fwhm() / 2.3548`` for third-party PSF subclasses.  The
            returned sigma is in pixels.  The smear is already baked
            into ``smear_kernel``; this PSF parameter only sets the
            centroid-fit box half-width.
        image_noise_sigma: Robust per-pixel noise sigma in DN.
        full_well_dn: Saturation DN.
        smear_kernel: Pre-rendered smeared PSF kernel matched to the
            current obs's smear vector.
        bloom_mask: Optional CCD bloom column mask; when provided,
            detections falling on bloom columns are suppressed.
        detection_sigma: Threshold multiplier on
            ``image_noise_sigma``.

    Returns:
        List of ``DetectedSource`` records, one per surviving detection.
    """
    response = matched_filter_image(image, kernel=smear_kernel)
    half_window = max(smear_kernel.shape[0] // 2, smear_kernel.shape[1] // 2, 1)
    window = 2 * half_window + 1
    threshold = detection_sigma * image_noise_sigma
    candidate_mask = _local_max_mask(response, size=window, threshold=threshold)
    if bloom_mask is not None:
        candidate_mask &= ~bloom_mask

    sigma_psf = psf_sigma_px(psf)
    box_half = max(1, math.ceil(2.0 * sigma_psf))

    out: list[DetectedSource] = []
    rows = candidate_mask.shape[0]
    cols = candidate_mask.shape[1]
    candidate_indices = np.argwhere(candidate_mask)
    for v_idx, u_idx in candidate_indices:
        v_min = int(v_idx) - box_half
        v_max = int(v_idx) + box_half + 1
        u_min = int(u_idx) - box_half
        u_max = int(u_idx) + box_half + 1
        if v_min < 0 or u_min < 0 or v_max > rows or u_max > cols:
            continue
        box = image[v_min:v_max, u_min:u_max]
        clipped = box >= full_well_dn
        saturated = bool(clipped.any())
        center = (
            centroid_fit_masked(
                box, clipped, psf_sigma_px=sigma_psf, ignored=None, max_core_px=2 * box_half + 1
            )
            if saturated
            else None
        )
        if center is None:
            dv, du = centroid_gaussian_fit(box)
        else:
            dv, du = center[0] - box_half, center[1] - box_half
        sharp, round_ = _sharpness_roundness(box)
        if not apply_shape_cuts(sharp, round_):
            continue
        out.append(
            DetectedSource(
                v=float(v_idx) + dv,
                u=float(u_idx) + du,
                peak_dn=float(response[v_idx, u_idx]),
                sharpness=float(sharp),
                roundness=float(round_),
                saturated=saturated,
            )
        )
    return out
