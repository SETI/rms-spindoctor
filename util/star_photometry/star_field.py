"""Image-side measurements on a star field: noise, peaks, photometry, and PSF.

These functions take plain arrays and know nothing about any instrument, holdings layout, or
the navigator.  The per-instrument measurement programs in this package load a frame, query the
star catalog, and call them.  The pointing fix that matches catalog stars to peaks is in
:mod:`util.star_photometry.star_pointing`.  :func:`fit_psf_kernel` fits the simulator's own
core-plus-wing kernel to many stars at once, drawing each star as the simulator renders it.

Coordinates are array-index coordinates ``(v, u)``: the center of array element ``[i, j]`` is
``(i, j)``.  The navigator's pixel coordinates put that center at ``(i + 0.5, j + 0.5)``; the
caller converts.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
import scipy.ndimage
import scipy.optimize
import scipy.special
from numpy.typing import NDArray
from scipy.signal import fftconvolve
from util.sim_realism.profiles import ee_radius, encircled_energy, radial_profile

from spindoctor.sim.instruments.schema import MoffatWing, PowerLawWing, PsfKernel, PsfWing
from spindoctor.sim.render.optics.psf import psf_kernel
from spindoctor.sim.render.radiance.stars import broadening_kernel
from spindoctor.sim.render.stages import RenderGrid

__all__ = [
    'ApertureResult',
    'GaussianFit',
    'KernelFit',
    'KernelStarFit',
    'PeakList',
    'StarCutout',
    'aperture_photometry',
    'as_psf_kernel',
    'clipped_mean',
    'detect_peaks',
    'detection_test',
    'encircled_energy_radii',
    'fit_gaussian_psf',
    'fit_kernel_star',
    'fit_psf_kernel',
    'highpass',
    'integrated_gaussian',
    'kernel_star_image',
    'noise_sigma',
    'robust_sigma',
]

FloatArray = NDArray[np.float64]

#: Ratio of a normal distribution's standard deviation to its median absolute deviation.
MAD_TO_SIGMA = 1.4826


def robust_sigma(values: FloatArray) -> float:
    """Return the standard deviation of a sample estimated from its median absolute deviation.

    Parameters:
        values: The sample; non-finite values are ignored.

    Returns:
        ``1.4826 * median(|x - median(x)|)``, or NaN for an empty sample.
    """
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return float('nan')
    return float(MAD_TO_SIGMA * np.median(np.abs(finite - np.median(finite))))


#: A sample with fewer distinct values than this fraction of its size is treated as quantized.
QUANTIZED_FRACTION = 0.25

#: Clipping threshold (in standard deviations) of the clipped standard deviation and mean.
CLIP_SIGMA = 3.0

#: Iterations of the clipped standard deviation and mean.
CLIP_ITERATIONS = 5


def _noise_and_step(values: FloatArray, *, levels: FloatArray) -> tuple[float, float]:
    """Return the noise and the quantization step of a sample (see :func:`noise_sigma`).

    Parameters:
        values: The finite values of the sample; at least one.
        levels: The distinct finite values of the image the sample comes from, in
            increasing order.

    Returns:
        The noise and the step; the step is 0.0 for a sample of continuous values.
    """
    if np.unique(values).size >= QUANTIZED_FRACTION * values.size:
        return robust_sigma(values), 0.0
    kept = values
    for _ in range(CLIP_ITERATIONS):
        mean, std = float(kept.mean()), float(kept.std())
        inside = np.abs(values - mean) <= CLIP_SIGMA * std
        if std == 0.0 or inside.sum() == kept.size:
            break
        kept = values[inside]
    low = max(int(np.searchsorted(levels, kept.min())) - 1, 0)
    high = int(np.searchsorted(levels, kept.max(), side='right')) + 1
    local = levels[low:high]
    step = float(np.min(np.diff(local))) if local.size > 1 else 1.0
    return max(float(kept.std()), step / math.sqrt(12.0)), step


def noise_sigma(values: FloatArray, *, levels: FloatArray) -> float:
    """Return the noise of a sample of background pixels, robust to a few bright outliers.

    For a sample of continuous values this is :func:`robust_sigma`.  An 8-bit image whose
    noise is about one DN holds only a handful of distinct values, where the median absolute
    deviation jumps between 0 and 1 DN; for such a quantized sample (fewer distinct values than
    ``QUANTIZED_FRACTION`` of its size) the noise is instead the standard deviation after
    iteratively clipping values more than ``CLIP_SIGMA`` standard deviations from the mean,
    but never less than the quantization noise, the quantization step over the square root of
    12.

    The step is read from the whole image, since a small sample may hold too few values to
    show it: it is the smallest gap between consecutive values of ``levels`` from the one
    below the smallest kept value to the one above the largest.  So a rejected outlier far
    from the background cannot set it, and an image whose step changes with brightness (one
    decoded through a lookup table) gives the step at the background's level.

    Parameters:
        values: The sample; non-finite values are ignored.
        levels: The distinct finite values of the image the sample comes from, in
            increasing order.

    Returns:
        The noise, or NaN for an empty sample.
    """
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return float('nan')
    return _noise_and_step(finite, levels=levels)[0]


def clipped_mean(values: FloatArray, *, levels: FloatArray) -> float:
    """Return the mean of a background sample after clipping values far from its center.

    The center starts at the median and becomes the mean of the values within
    ``CLIP_SIGMA`` times :func:`noise_sigma` of it, for up to ``CLIP_ITERATIONS`` rounds.
    For a quantized sample the distance is at least one quantization step, so the level
    next to the sky's median is kept.  Unlike the median, it is not held to the levels of
    an integer image.

    Parameters:
        values: The sample; non-finite values are ignored.
        levels: The distinct finite values of the image the sample comes from, in
            increasing order (see :func:`noise_sigma`).

    Returns:
        The clipped mean, or NaN for an empty sample.
    """
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return float('nan')
    center = float(np.median(finite))
    sigma, step = _noise_and_step(finite, levels=levels)
    limit = max(CLIP_SIGMA * sigma, step)
    for _ in range(CLIP_ITERATIONS):
        kept = finite[np.abs(finite - center) <= limit]
        if kept.size == 0:
            break
        mean = float(kept.mean())
        if mean == center:
            break
        center = mean
    return center


def highpass(image: FloatArray, size: int, *, subsample: int = 1) -> FloatArray:
    """Return the image minus its running median, which removes the sky and its gradients.

    Parameters:
        image: The image.
        size: The side of the square median window in pixels; it should span several star
            widths so a star does not lift its own median.
        subsample: When above 1, the median is taken on every ``subsample``-th pixel of each
            axis with a window of ``size // subsample`` (rounded up to odd) and expanded back
            by repetition, which is much faster on a large image and changes the smooth sky
            estimate very little.

    Returns:
        The high-passed image as float64.
    """
    data = np.asarray(image, dtype=np.float64)
    if subsample <= 1:
        background = np.asarray(
            scipy.ndimage.median_filter(data, size=size, mode='nearest'), dtype=np.float64
        )
        return data - background
    small_size = max(3, (size // subsample) | 1)
    small = scipy.ndimage.median_filter(
        data[::subsample, ::subsample], size=small_size, mode='nearest'
    )
    expanded = np.repeat(np.repeat(small, subsample, axis=0), subsample, axis=1)
    return data - np.asarray(expanded[: data.shape[0], : data.shape[1]], dtype=np.float64)


@dataclass(frozen=True)
class PeakList:
    """Point sources found in a high-passed image, brightest first.

    Attributes:
        v: Centroid line of each peak (array-index coordinates).
        u: Centroid sample of each peak.
        snr: Peak height of the smoothed image over the smoothed image's noise.
    """

    v: FloatArray
    u: FloatArray
    snr: FloatArray


def detect_peaks(
    hp: FloatArray,
    *,
    smooth_sigma: float,
    threshold_snr: float,
    edge: int,
    max_peaks: int,
    mask: NDArray[np.bool_] | None = None,
    max_per_line: int = 4,
    max_elongation: float = 2.0,
    max_center_fraction: float = 0.7,
) -> PeakList:
    """Find point sources in a high-passed image.

    The image is smoothed with a Gaussian of ``smooth_sigma`` (a matched filter for a star of
    about that width, which also suppresses one-pixel cosmic-ray hits), and every local maximum
    of the smoothed image more than ``threshold_snr`` times its robust noise above zero is a
    peak.  Each peak is then centroided on the unsmoothed image, weighting by the positive
    part of the image within ``max(2, 2 * smooth_sigma)`` pixels.

    Parameters:
        hp: The high-passed image.
        smooth_sigma: The smoothing Gaussian's sigma in pixels.
        threshold_snr: The detection threshold in units of the smoothed image's noise.
        edge: Peaks closer than this many pixels to any border are ignored.
        max_peaks: At most this many peaks are returned, the highest first, counted after
            the point-source tests below drop hits and tracks.
        mask: Optional boolean image; peaks on True pixels are ignored.
        max_per_line: Peaks on an image line or column holding more than this many peaks
            are dropped: they trace a defective line, not stars.
        max_elongation: Peaks whose positive signal within the centroid box has a
            major-to-minor axis ratio (from second moments) above this are dropped as
            particle tracks or bleed trails.
        max_center_fraction: Peaks whose brightest pixel holds more than this fraction of
            the positive signal of the 3 x 3 box about it are dropped as one-pixel hits.

    Returns:
        The peaks, brightest first.
    """
    smooth = scipy.ndimage.gaussian_filter(hp, smooth_sigma, mode='nearest')
    interior = smooth[edge:-edge, edge:-edge].ravel()
    noise = robust_sigma(interior)
    if not noise > 0.0:
        # A heavily quantized image can have a zero median absolute deviation.
        noise = float(np.std(interior))
    radius = max(2, round(2 * smooth_sigma))
    local_max = scipy.ndimage.maximum_filter(smooth, size=2 * radius + 1, mode='nearest')
    is_peak = (smooth == local_max) & (smooth > threshold_snr * noise)
    is_peak[:edge, :] = False
    is_peak[-edge:, :] = False
    is_peak[:, :edge] = False
    is_peak[:, -edge:] = False
    if mask is not None:
        is_peak &= ~mask
    pv, pu = np.nonzero(is_peak)
    line_count = np.bincount(pv, minlength=hp.shape[0])
    column_count = np.bincount(pu, minlength=hp.shape[1])
    on_streak = (line_count[pv] > max_per_line) | (column_count[pu] > max_per_line)
    pv, pu = pv[~on_streak], pu[~on_streak]
    # Brightest first, keeping the first max_peaks point-like peaks, so a rejected hit or
    # track leaves its place to the next star.
    kept: list[int] = []
    for k in np.argsort(-smooth[pv, pu]):
        if len(kept) >= max_peaks:
            break
        if _is_point_like(
            hp,
            int(pv[k]),
            int(pu[k]),
            radius,
            max_elongation=max_elongation,
            max_center_fraction=max_center_fraction,
        ):
            kept.append(int(k))
    order = np.array(kept, dtype=np.intp)
    pv, pu = pv[order], pu[order]
    cv = np.empty(pv.size)
    cu = np.empty(pu.size)
    for k, (iv, iu) in enumerate(zip(pv, pu, strict=True)):
        cv[k], cu[k] = centroid(hp, float(iv), float(iu), radius)
    return PeakList(v=cv, u=cu, snr=smooth[pv, pu] / noise)


def _is_point_like(
    hp: FloatArray,
    iv: int,
    iu: int,
    radius: int,
    *,
    max_elongation: float,
    max_center_fraction: float,
) -> bool:
    """Return whether the peak at ``(iv, iu)`` looks like a star rather than a hit or a track.

    Parameters:
        hp: The high-passed image.
        iv: Peak line (a smoothed-image maximum).
        iu: Peak sample.
        radius: Half-size of the moment box.
        max_elongation: Largest major-to-minor axis ratio of the box's positive signal.
        max_center_fraction: Largest fraction of the 3 x 3 box's positive signal its
            brightest pixel may hold.

    Returns:
        True for a point-like peak.
    """
    v0, v1 = max(iv - radius, 0), min(iv + radius + 1, hp.shape[0])
    u0, u1 = max(iu - radius, 0), min(iu + radius + 1, hp.shape[1])
    box = np.clip(hp[v0:v1, u0:u1], 0.0, None)
    total = float(box.sum())
    if total <= 0.0:
        return False
    gv, gu = np.mgrid[v0:v1, u0:u1]
    mv, mu = (box * gv).sum() / total, (box * gu).sum() / total
    cvv = (box * (gv - mv) ** 2).sum() / total
    cuu = (box * (gu - mu) ** 2).sum() / total
    cvu = (box * (gv - mv) * (gu - mu)).sum() / total
    half_trace, det = 0.5 * (cvv + cuu), cvv * cuu - cvu**2
    root = math.sqrt(max(half_trace**2 - det, 0.0))
    major, minor = half_trace + root, half_trace - root
    if minor <= 0.0 or math.sqrt(major / minor) > max_elongation:
        return False
    w0, w1 = max(iv - 1, 0), min(iv + 2, hp.shape[0])
    x0, x1 = max(iu - 1, 0), min(iu + 2, hp.shape[1])
    small = np.clip(hp[w0:w1, x0:x1], 0.0, None)
    return float(small.max()) <= max_center_fraction * float(small.sum())


def centroid(image: FloatArray, v: float, u: float, radius: int) -> tuple[float, float]:
    """Return the positive-weighted centroid of ``image`` in a box about ``(v, u)``.

    Parameters:
        image: The (high-passed) image.
        v: Starting line.
        u: Starting sample.
        radius: Half-size of the box in pixels.

    Returns:
        The centroid ``(v, u)``, or the starting point when nothing in the box is positive.
    """
    iv, iu = round(v), round(u)
    v0, v1 = max(iv - radius, 0), min(iv + radius + 1, image.shape[0])
    u0, u1 = max(iu - radius, 0), min(iu + radius + 1, image.shape[1])
    box = np.clip(image[v0:v1, u0:u1], 0.0, None)
    total = float(box.sum())
    if total <= 0.0:
        return v, u
    gv, gu = np.mgrid[v0:v1, u0:u1]
    return float((box * gv).sum() / total), float((box * gu).sum() / total)


@dataclass(frozen=True)
class ApertureResult:
    """Aperture photometry of one source.

    Attributes:
        flux: Background-subtracted sum inside the aperture.
        sky: The sky level per pixel: the annulus's median, or its clipped mean.
        sky_sigma: Noise of the sky annulus per pixel (see :func:`noise_sigma`).
        flux_sigma: One-sigma uncertainty of ``flux`` from the sky noise alone.
        max_value: Largest raw pixel value inside the aperture.
        min_value: Smallest raw pixel value inside the aperture or the sky annulus.
        n_pixels: Pixels inside the aperture.
    """

    flux: float
    sky: float
    sky_sigma: float
    flux_sigma: float
    max_value: float
    min_value: float
    n_pixels: int


def aperture_photometry(
    image: FloatArray,
    v: float,
    u: float,
    *,
    radius: float,
    sky_inner: float,
    sky_outer: float,
    levels: FloatArray,
    clipped_sky: bool = False,
) -> ApertureResult | None:
    """Sum an image inside a circular aperture, less the sky of a surrounding annulus.

    A pixel is inside a circle when its center is.  The sky is the annulus's median, or with
    ``clipped_sky`` its clipped mean (:func:`clipped_mean`), which the integer levels of a
    raw image do not quantize.

    Parameters:
        image: The image.
        v: Aperture center line (array-index coordinates).
        u: Aperture center sample.
        radius: Aperture radius in pixels.
        sky_inner: Inner radius of the sky annulus.
        sky_outer: Outer radius of the sky annulus.
        levels: The image's distinct finite values, in increasing order (see
            :func:`noise_sigma`).
        clipped_sky: Take the annulus's clipped mean as the sky instead of its median.

    Returns:
        The photometry, or None when the annulus leaves the image or the center is not
        finite.
    """
    if not (math.isfinite(v) and math.isfinite(u)):
        return None
    half = math.ceil(sky_outer) + 1
    iv, iu = round(v), round(u)
    if iv - half < 0 or iu - half < 0:
        return None
    if iv + half + 1 > image.shape[0] or iu + half + 1 > image.shape[1]:
        return None
    cut = np.asarray(image[iv - half : iv + half + 1, iu - half : iu + half + 1], dtype=float)
    gv, gu = np.mgrid[iv - half : iv + half + 1, iu - half : iu + half + 1]
    r = np.hypot(gv - v, gu - u)
    inside = r <= radius
    ring = (r >= sky_inner) & (r <= sky_outer)
    sky = clipped_mean(cut[ring], levels=levels) if clipped_sky else float(np.median(cut[ring]))
    sky_sigma = noise_sigma(cut[ring], levels=levels)
    n_in = int(inside.sum())
    flux = float((cut[inside] - sky).sum())
    flux_sigma = sky_sigma * math.sqrt(n_in * (1.0 + math.pi / 2.0 * n_in / int(ring.sum())))
    return ApertureResult(
        flux=flux,
        sky=sky,
        sky_sigma=sky_sigma,
        flux_sigma=flux_sigma,
        max_value=float(cut[inside].max()),
        min_value=float(cut[inside | ring].min()),
        n_pixels=n_in,
    )


def detection_test(
    hp: FloatArray,
    v: float,
    u: float,
    *,
    search_px: float,
    noise_inner: float,
    noise_outer: float,
    box_half: int,
    levels: FloatArray,
) -> tuple[float, int, float, float] | None:
    """Measure the detection statistics of a star expected at ``(v, u)`` in a high-passed image.

    The peak is the brightest pixel within ``search_px`` of the expected position.  The noise
    is :func:`noise_sigma` of the annulus ``noise_inner``-``noise_outer`` about that peak.
    The count is the number of pixels in the ``(2 * box_half + 1)``-square box about the peak
    above three times the noise.

    Parameters:
        hp: The high-passed image.
        v: Expected line (array-index coordinates).
        u: Expected sample.
        search_px: Peak search radius (pixels).
        noise_inner: Inner radius of the noise annulus.
        noise_outer: Outer radius of the noise annulus.
        box_half: Half-size of the counting box.
        levels: The high-passed image's distinct finite values, in increasing order (see
            :func:`noise_sigma`).

    Returns:
        ``(peak_snr, n_above_3_sigma, peak_v, peak_u)``, or None near an edge.
    """
    half = math.ceil(noise_outer) + math.ceil(search_px) + 1
    iv, iu = round(v), round(u)
    if iv - half < 0 or iu - half < 0:
        return None
    if iv + half + 1 > hp.shape[0] or iu + half + 1 > hp.shape[1]:
        return None
    s = math.ceil(search_px)
    gv, gu = np.mgrid[iv - s : iv + s + 1, iu - s : iu + s + 1]
    win = hp[iv - s : iv + s + 1, iu - s : iu + s + 1]
    within = np.hypot(gv - v, gu - u) <= search_px
    masked = np.where(within, win, -np.inf)
    k = int(np.argmax(masked))
    pv, pu = int(gv.ravel()[k]), int(gu.ravel()[k])
    o = math.ceil(noise_outer)
    nv, nu = np.mgrid[pv - o : pv + o + 1, pu - o : pu + o + 1]
    r = np.hypot(nv - pv, nu - pu)
    ring = hp[pv - o : pv + o + 1, pu - o : pu + o + 1][(r >= noise_inner) & (r <= noise_outer)]
    noise = noise_sigma(ring, levels=levels)
    if not noise > 0.0:
        return None
    box = hp[pv - box_half : pv + box_half + 1, pu - box_half : pu + box_half + 1]
    return float(hp[pv, pu] / noise), int((box > 3.0 * noise).sum()), float(pv), float(pu)


@dataclass(frozen=True)
class GaussianFit:
    """A pixel-integrated Gaussian fitted to a star cutout.

    Attributes:
        sigma: The circular Gaussian's sigma (pixels).
        sigma_major: Sigma along the elliptical fit's major axis (pixels).
        sigma_minor: Sigma along the minor axis (pixels).
        angle_deg: Position angle of the major axis (degrees from +u toward +v).
        center_v: Fitted center line (array-index coordinates).
        center_u: Fitted center sample.
        amplitude: Total flux of the circular fit.
        rms_residual: RMS of the circular fit's residual over its peak value.
    """

    sigma: float
    sigma_major: float
    sigma_minor: float
    angle_deg: float
    center_v: float
    center_u: float
    amplitude: float
    rms_residual: float


def integrated_gaussian(
    gv: FloatArray, gu: FloatArray, center_v: float, center_u: float, sigma_v: float, sigma_u: float
) -> FloatArray:
    """Return a unit-flux axis-aligned Gaussian integrated over each pixel.

    Parameters:
        gv: Pixel-center lines.
        gu: Pixel-center samples.
        center_v: Gaussian center line.
        center_u: Gaussian center sample.
        sigma_v: Sigma along v.
        sigma_u: Sigma along u.

    Returns:
        The fraction of the flux falling in each pixel.
    """
    sv = math.sqrt(2.0) * sigma_v
    su = math.sqrt(2.0) * sigma_u
    fv = 0.5 * (
        scipy.special.erf((gv + 0.5 - center_v) / sv)
        - scipy.special.erf((gv - 0.5 - center_v) / sv)
    )
    fu = 0.5 * (
        scipy.special.erf((gu + 0.5 - center_u) / su)
        - scipy.special.erf((gu - 0.5 - center_u) / su)
    )
    return np.asarray(fv * fu, dtype=np.float64)


def _rotated_gaussian(
    gv: FloatArray,
    gu: FloatArray,
    center_v: float,
    center_u: float,
    sigma_a: float,
    sigma_b: float,
    angle: float,
) -> FloatArray:
    """Return a unit-flux rotated Gaussian sampled on a 5 x 5 sub-grid in each pixel.

    Parameters:
        gv: Pixel-center lines.
        gu: Pixel-center samples.
        center_v: Center line.
        center_u: Center sample.
        sigma_a: Sigma along the axis at ``angle`` from +u.
        sigma_b: Sigma along the perpendicular axis.
        angle: Axis angle in radians.

    Returns:
        The fraction of the flux falling in each pixel.
    """
    offsets = (np.arange(5) - 2) / 5.0
    total = np.zeros_like(gv, dtype=np.float64)
    c, s = math.cos(angle), math.sin(angle)
    for ov in offsets:
        for ou in offsets:
            y = gv + ov - center_v
            x = gu + ou - center_u
            a = x * c + y * s
            b = -x * s + y * c
            total += np.exp(-0.5 * ((a / sigma_a) ** 2 + (b / sigma_b) ** 2))
    return total / (25.0 * 2.0 * math.pi * sigma_a * sigma_b)


def fit_gaussian_psf(image: FloatArray, v: float, u: float, *, half: int) -> GaussianFit | None:
    """Fit pixel-integrated Gaussians to the star near ``(v, u)``.

    The cutout is ``(2 * half + 1)`` pixels square about the rounded position.  Two models are
    fitted with a constant background: a circular pixel-integrated Gaussian (the navigator's
    PSF model) and an elliptical Gaussian, whose axes measure asymmetry.

    Parameters:
        image: The image.
        v: Approximate center line (array-index coordinates).
        u: Approximate center sample.
        half: Half-size of the cutout.

    Returns:
        The fit, or None near an edge or when either fit fails to converge.
    """
    iv, iu = round(v), round(u)
    if iv - half < 0 or iu - half < 0:
        return None
    if iv + half + 1 > image.shape[0] or iu + half + 1 > image.shape[1]:
        return None
    cut = np.asarray(image[iv - half : iv + half + 1, iu - half : iu + half + 1], dtype=float)
    gv, gu = np.mgrid[iv - half : iv + half + 1, iu - half : iu + half + 1].astype(float)
    edge = np.concatenate([cut[0, :], cut[-1, :], cut[:, 0], cut[:, -1]])
    bkg0 = float(np.median(edge))
    flux0 = float(max((cut - bkg0).sum(), 1e-9))

    def circular(p: FloatArray) -> FloatArray:
        model = p[0] * integrated_gaussian(gv, gu, p[1], p[2], p[3], p[3]) + p[4]
        return np.asarray((model - cut).ravel(), dtype=np.float64)

    p0 = np.array([flux0, v, u, 1.0, bkg0])
    lower = [0.0, v - 3.0, u - 3.0, 0.15, -np.inf]
    upper = [np.inf, v + 3.0, u + 3.0, float(half), np.inf]
    res = scipy.optimize.least_squares(circular, p0, bounds=(lower, upper))
    if not res.success:
        return None
    pc = res.x
    peak = float(np.max(cut - pc[4]))
    rms = float(np.sqrt(np.mean(res.fun**2)) / peak) if peak > 0 else float('nan')

    def elliptical(p: FloatArray) -> FloatArray:
        model = p[0] * _rotated_gaussian(gv, gu, p[1], p[2], p[3], p[4], p[5]) + p[6]
        return np.asarray((model - cut).ravel(), dtype=np.float64)

    qlo = np.array([0.0, v - 3.0, u - 3.0, 0.15, 0.15, -np.pi, -np.inf])
    qhi = np.array([np.inf, v + 3.0, u + 3.0, float(half), float(half), np.pi, np.inf])
    q0 = np.array([pc[0], pc[1], pc[2], pc[3] * 1.1, pc[3] * 0.9, 0.3, pc[4]])
    # Keep the starting point strictly inside the bounds the circular fit may have reached.
    span = qhi - qlo
    q0 = np.clip(
        q0,
        qlo + 1e-6 * np.where(np.isfinite(span), span, 1.0),
        qhi - 1e-6 * np.where(np.isfinite(span), span, 1.0),
    )
    res2 = scipy.optimize.least_squares(elliptical, q0, bounds=(qlo, qhi))
    if not res2.success:
        return None
    sa, sb, ang = float(res2.x[3]), float(res2.x[4]), float(res2.x[5])
    if sb > sa:
        sa, sb, ang = sb, sa, ang + math.pi / 2.0
    ang_deg = (math.degrees(ang) + 90.0) % 180.0 - 90.0
    return GaussianFit(
        sigma=float(pc[3]),
        sigma_major=sa,
        sigma_minor=sb,
        angle_deg=ang_deg,
        center_v=float(pc[1]),
        center_u=float(pc[2]),
        amplitude=float(pc[0]),
        rms_residual=rms,
    )


def encircled_energy_radii(
    image: FloatArray, v: float, u: float, *, r_max: float, n_bins: int
) -> tuple[float, float]:
    """Return the radii holding 50% and 80% of a star's light inside ``r_max``.

    The estimator is the one the simulator-realism comparison used on Cassini (an azimuthally
    averaged profile with the median of the annulus ``r_max``-``r_max + 3`` subtracted,
    accumulated as ``intensity * 2 pi r dr`` and normalized at ``r_max``).

    Parameters:
        image: The image.
        v: Star center line (array-index coordinates).
        u: Star center sample.
        r_max: Outer radius of the profile (pixels).
        n_bins: Radial bins between 0 and ``r_max``.

    Returns:
        ``(ee50, ee80)`` in pixels; NaN where the curve does not reach the fraction.
    """
    radius, intensity = radial_profile(image, (v, u), r_max=r_max, n_bins=n_bins)
    r, ee = encircled_energy(radius, intensity)
    return ee_radius(r, ee, 0.5), ee_radius(r, ee, 0.8)


#: The render grid's oversampling, which the simulator uses for every scene with a PSF.
KERNEL_OVERSAMPLE = 4

#: A pixel is left out of a kernel fit when its residual from the star's model lies this
#: many noise sigmas from the median residual of the pixels at its distance from the
#: star (see ``_without_outliers``) ...
OUTLIER_SIGMA = 5.0

#: ... and it lies at least this far (pixels) from the star's center, so a hit or a hot
#: pixel goes and the star's own core stays.
OUTLIER_MIN_RADIUS_PX = 2.5

#: The width (pixels) of each ring of pixels whose median residual a pixel is compared
#: with.  A wing the kernel misfits leaves about the same residual all around a ring, so
#: the comparison keeps it, while a hit or a neighbor's light stands out of its ring.
OUTLIER_RING_PX = 1.0

#: The variance of rounding to whole DN, the least sky variance a kernel fit assumes.
QUANTIZATION_VARIANCE_DN2 = 1.0 / 12.0

#: How far (pixels) a star's fitted center may move from where its fit starts.
CENTER_SEARCH_PX = 2.0

#: Relative step of the finite-difference derivatives of a kernel fit.
_KERNEL_FIT_STEP = 1e-3

#: The kernel parameters a fit varies: the circular core's sigma and the wing fraction.
_KERNEL_FIT_LOWER = (0.1, 0.0)
_KERNEL_FIT_UPPER = (2.0, 0.95)


@dataclass(frozen=True)
class StarCutout:
    """One star's cutout, for fitting a PSF kernel of the simulator's form.

    Attributes:
        image: The square cutout, in DN.
        valid: True where a pixel may be used.
        v: Where the star's center line is thought to be, in the cutout's array-index
            coordinates.
        u: Where its center sample is thought to be.
        sky_var: The variance of the sky, in DN squared.
        gain_e_per_dn: Electrons per DN, which sets the shot noise of the star's light.
    """

    image: FloatArray
    valid: NDArray[np.bool_]
    v: float
    u: float
    sky_var: float
    gain_e_per_dn: float


@dataclass(frozen=True)
class KernelStarFit:
    """One star fitted with a fixed kernel.

    Attributes:
        center_v: Fitted center line (the cutout's array-index coordinates).
        center_u: Fitted center sample.
        flux: Total flux of the star, in DN.
        background: Constant background, in DN per pixel.
        residuals: Residual of each valid pixel over its noise sigma.
        converged: Whether the center fit converged.  When it stopped at its evaluation
            limit, the other fields hold where it stopped.
    """

    center_v: float
    center_u: float
    flux: float
    background: float
    residuals: FloatArray
    converged: bool


@dataclass(frozen=True)
class KernelFit:
    """A core-plus-wing kernel fitted to many stars at once.

    Attributes:
        kernel: The fitted kernel, with the keys of the simulator's catalog kernel
            (``sigma_v``, ``sigma_u``, ``w``, ``r0``, ``n``).
        sigma_err: One-sigma formal uncertainty of the core sigma.
        w_err: One-sigma formal uncertainty of the wing fraction.
        reduced_chi2: The residuals' sum of squares over the degrees of freedom.
        stars: Each star's fit with the fitted kernel, in the order of the cutouts.
        outlier_pixels: How many pixels, over all the stars, the second fit leaves out
            as hits, hot pixels, or a neighbor's light.
    """

    kernel: dict[str, float]
    sigma_err: float
    w_err: float
    reduced_chi2: float
    stars: list[KernelStarFit]
    outlier_pixels: int


#: The keys of a power-law wing in a kernel mapping.
_POWER_LAW_KEYS = ('index', 'r_inner', 'r_outer')


def as_psf_kernel(kernel: Mapping[str, float]) -> PsfKernel:
    """Return the simulator's kernel of a kernel mapping.

    A mapping with ``index``, ``r_inner``, and ``r_outer`` holds a power-law wing; any
    other holds a Moffat wing, with ``r0`` and ``n``.

    Parameters:
        kernel: ``sigma_v``, ``sigma_u``, and ``w``, with the wing's keys, and the core's
            ``angle_deg`` when it is not 0.

    Returns:
        The kernel.
    """
    wing: PsfWing
    if all(key in kernel for key in _POWER_LAW_KEYS):
        wing = PowerLawWing(
            form='power_law',
            index=float(kernel['index']),
            r_inner=float(kernel['r_inner']),
            r_outer=float(kernel['r_outer']),
        )
    else:
        wing = MoffatWing(form='moffat', r0=float(kernel['r0']), n=float(kernel['n']))
    return PsfKernel(
        sigma_v=float(kernel['sigma_v']),
        sigma_u=float(kernel['sigma_u']),
        w=float(kernel['w']),
        wing=wing,
        angle_deg=float(kernel.get('angle_deg', 0.0)),
    )


@lru_cache(maxsize=16)
def _block_response(kernel: PsfKernel, truncation_px: int, oversample: int) -> FloatArray:
    """Return the kernel on the render grid, summed over one detector pixel's block.

    Parameters:
        kernel: The kernel.
        truncation_px: The kernel's half-width in detector pixels.
        oversample: The render grid's oversampling.

    Returns:
        The kernel convolved with an ``oversample``-square box of ones.
    """
    span = 2 * truncation_px + 1
    image = psf_kernel(
        kernel, truncation_px=truncation_px, grid=RenderGrid((span, span), oversample)
    )
    response: FloatArray = fftconvolve(image, np.ones((oversample, oversample)))
    return response


def kernel_star_image(
    kernel: dict[str, float],
    size: int,
    center_v: float,
    center_u: float,
    *,
    truncation_px: int,
    oversample: int = KERNEL_OVERSAMPLE,
    broadening_variance_px2: float = 0.0,
) -> FloatArray:
    """Return a star of unit flux on a square grid, as the simulator renders it.

    The simulator samples the kernel on its render grid, ``oversample`` times finer than
    the detector's.  It shares a star's light between the four render-grid points around
    it, convolves, and averages each block of render-grid points into one detector
    pixel.  The image here is the same: the kernel summed over one block, interpolated
    bilinearly at the star's place.  A sub-pixel of the render grid has its center at
    ``(k + 0.5) / oversample - 0.5`` in the detector pixel's array-index coordinates.

    Parameters:
        kernel: The kernel, with the keys read by :func:`as_psf_kernel`.
        size: The grid's side, in detector pixels.
        center_v: The star's line, in the grid's array-index coordinates.
        center_u: The star's sample.
        truncation_px: The kernel's half-width in detector pixels.
        oversample: The render grid's oversampling.
        broadening_variance_px2: The variance, in detector pixels squared along each axis,
            of the spread a bright star's deposit is drawn with before the kernel (the
            simulator's core broadening, :func:`broadening_kernel`), which the kernel's core
            and wing both convolve.  0 deposits the bare point mass.

    Returns:
        The ``(size, size)`` image, summing to 1 when the star and the kernel lie wholly
        inside it.
    """
    response = _block_response(as_psf_kernel(kernel), int(truncation_px), int(oversample))
    middle = int(truncation_px) * int(oversample) + (oversample - 1) / 2.0
    if broadening_variance_px2 > 0.0:
        # The spread acts on the render grid, as the simulator's deposit does.  The response
        # grows by the spread's reach on each side, so light carried past the response's
        # edge by the spread stays in the image, and the origin moves with it.
        taps = broadening_kernel(broadening_variance_px2 * int(oversample) ** 2)
        reach = (len(taps) - 1) // 2
        response = np.pad(response, reach)
        for axis in (0, 1):
            response = scipy.ndimage.convolve1d(response, taps, axis=axis, mode='constant')
        middle += reach
    index = np.arange(size, dtype=np.float64)
    iv = oversample * (index - center_v) + middle
    iu = oversample * (index - center_u) + middle
    gv, gu = np.meshgrid(iv, iu, indexing='ij')
    image: FloatArray = scipy.ndimage.map_coordinates(
        response, [gv, gu], order=1, mode='grid-constant', cval=0.0
    )
    return image


def fit_kernel_star(
    cutout: StarCutout,
    kernel: dict[str, float],
    *,
    truncation_px: int,
    oversample: int = KERNEL_OVERSAMPLE,
) -> KernelStarFit:
    """Fit one star's center, flux, and background with the kernel held fixed.

    For each trial center the flux and background are solved linearly, weighted by each
    pixel's noise: the sky variance, at least the rounding variance, plus the star's shot
    noise.  The center may move up to :data:`CENTER_SEARCH_PX` from the cutout's.

    Parameters:
        cutout: The star.
        kernel: The kernel, with the keys of the simulator's catalog kernel.
        truncation_px: The kernel's half-width in detector pixels.
        oversample: The render grid's oversampling.

    Returns:
        The fit, with ``converged`` false when the center fit stopped at its evaluation
        limit.  The kernel fit evaluates every star at each trial kernel and needs the
        residuals either way; a caller that reports the star itself refuses such a fit.
    """
    size = cutout.image.shape[0]
    data = cutout.image[cutout.valid]
    sky_var = max(cutout.sky_var, QUANTIZATION_VARIANCE_DN2)

    def solve(center: FloatArray) -> tuple[FloatArray, FloatArray]:
        star = kernel_star_image(
            kernel,
            size,
            float(center[0]),
            float(center[1]),
            truncation_px=truncation_px,
            oversample=oversample,
        )[cutout.valid]
        design = np.column_stack([star, np.ones_like(star)])
        coeffs, *_ = np.linalg.lstsq(design, data, rcond=None)
        shot = np.clip(star * coeffs[0], 0.0, None) / cutout.gain_e_per_dn
        weight = 1.0 / np.sqrt(sky_var + shot)
        coeffs, *_ = np.linalg.lstsq(design * weight[:, None], data * weight, rcond=None)
        return coeffs, (design @ coeffs - data) * weight

    start = np.array([cutout.v, cutout.u])
    res = scipy.optimize.least_squares(
        lambda center: solve(center)[1],
        start,
        bounds=(start - CENTER_SEARCH_PX, start + CENTER_SEARCH_PX),
        x_scale=0.3,
    )
    coeffs, residuals = solve(res.x)
    return KernelStarFit(
        center_v=float(res.x[0]),
        center_u=float(res.x[1]),
        flux=float(coeffs[0]),
        background=float(coeffs[1]),
        residuals=residuals,
        converged=bool(res.success),
    )


def _without_outliers(
    cutout: StarCutout, kernel: dict[str, float], *, truncation_px: int, oversample: int
) -> StarCutout:
    """Return the cutout with its hits, hot pixels, and neighbors' light marked invalid.

    A pixel is an outlier when it lies at least :data:`OUTLIER_MIN_RADIUS_PX` from the
    star's center and its residual from the star's model lies :data:`OUTLIER_SIGMA`
    noise sigmas from the residual of the star's profile at its distance.  That profile
    residual is the median residual of each ring of valid pixels
    :data:`OUTLIER_RING_PX` wide, interpolated between the rings' mean radii.  A wing
    the kernel draws too faint or too bright raises or lowers a whole ring, so it stays.
    The noise counts the shot noise of the model's light or the pixel's, whichever is
    larger, so a wing brighter than the model is not judged against too small a noise.
    Each outlier's neighbors that are as far from the center go with it, so a hit's
    skirt goes too.  A pixel already invalid is not an outlier, so a hit there takes
    none of its neighbors.

    Parameters:
        cutout: The star.
        kernel: The kernel the star's model is drawn with.
        truncation_px: The kernel's half-width in detector pixels.
        oversample: The render grid's oversampling.

    Returns:
        A copy of the cutout with a narrower ``valid``, or with the same ``valid`` when
        the star's center fit did not converge, since the distances would be measured
        from the wrong center.
    """
    fit = fit_kernel_star(cutout, kernel, truncation_px=truncation_px, oversample=oversample)
    if not fit.converged:
        return replace(cutout, valid=cutout.valid.copy())
    size = cutout.image.shape[0]
    star = fit.flux * kernel_star_image(
        kernel,
        size,
        fit.center_v,
        fit.center_u,
        truncation_px=truncation_px,
        oversample=oversample,
    )
    residual = cutout.image - star - fit.background
    light = np.clip(np.maximum(star, star + residual), 0.0, None)
    sigma = np.sqrt(max(cutout.sky_var, QUANTIZATION_VARIANCE_DN2) + light / cutout.gain_e_per_dn)
    gv, gu = np.mgrid[:size, :size]
    radius = np.hypot(gv - fit.center_v, gu - fit.center_u)
    ring = np.floor(radius / OUTLIER_RING_PX).astype(np.int64)
    members = [cutout.valid & (ring == k) for k in np.unique(ring[cutout.valid])]
    profile = np.interp(
        radius,
        [float(np.mean(radius[m])) for m in members],
        [float(np.median(residual[m])) for m in members],
    )
    far = radius >= OUTLIER_MIN_RADIUS_PX
    off = np.abs(residual - profile) > OUTLIER_SIGMA * sigma
    outliers = scipy.ndimage.binary_dilation(far & off & cutout.valid) & far
    return replace(cutout, valid=cutout.valid & ~outliers)


def fit_psf_kernel(
    cutouts: Sequence[StarCutout],
    *,
    r0: float,
    n: float,
    start_sigma: float,
    start_w: float,
    truncation_px: int,
    oversample: int = KERNEL_OVERSAMPLE,
) -> KernelFit:
    """Fit a circular core and its wing fraction to many stars at once.

    The kernel is the simulator's (see :func:`kernel_star_image`), with its wing radius
    ``r0`` and index ``n`` held fixed: those two trade off against the core sigma and
    the wing fraction on stars a pixel or so wide, so they are chosen by the caller.
    Every star keeps its own center, flux, and background, fitted anew for each trial
    kernel (:func:`fit_kernel_star`), and the core sigma and wing fraction minimize the
    sum of all the stars' squared, noise-weighted residuals.  The fit runs twice: the
    first fit finds each star's hits, hot pixels, and neighbors' light, which the second
    leaves out, and the result counts the pixels left out.

    Parameters:
        cutouts: The stars.
        r0: The wing's Moffat radius, in detector pixels.
        n: The wing's Moffat index.
        start_sigma: The core sigma the fit starts from.
        start_w: The wing fraction the fit starts from.
        truncation_px: The kernel's half-width in detector pixels.
        oversample: The render grid's oversampling.

    Returns:
        The fit, whose ``sigma_err`` and ``w_err`` are NaN when the kernel does not move
        the residuals.

    Raises:
        ValueError: If there is no star, a star has no valid pixel, or too few pixels are
            valid to constrain the free parameters.
        RuntimeError: If either fit stops before it converges, or a star's center fit
            with the fitted kernel does.
    """
    if not cutouts:
        raise ValueError('no stars to fit')
    for k, s in enumerate(cutouts):
        if not s.valid.any():
            raise ValueError(f'cutout {k} of {len(cutouts)} has no valid pixels to fit')

    def kernel_of(p: FloatArray) -> dict[str, float]:
        return {'sigma_v': float(p[0]), 'sigma_u': float(p[0]), 'w': float(p[1]), 'r0': r0, 'n': n}

    def run(stars: Sequence[StarCutout], start: FloatArray) -> scipy.optimize.OptimizeResult:
        result = scipy.optimize.least_squares(
            lambda p: np.concatenate(
                [
                    fit_kernel_star(
                        s, kernel_of(p), truncation_px=truncation_px, oversample=oversample
                    ).residuals
                    for s in stars
                ]
            ),
            start,
            bounds=(_KERNEL_FIT_LOWER, _KERNEL_FIT_UPPER),
            diff_step=_KERNEL_FIT_STEP,
            x_scale='jac',
        )
        if not result.success:
            raise RuntimeError(f'the kernel fit did not converge: {result.message}')
        return result

    first = run(cutouts, np.array([start_sigma, start_w]))
    cleaned = [
        _without_outliers(s, kernel_of(first.x), truncation_px=truncation_px, oversample=oversample)
        for s in cutouts
    ]
    final = run(cleaned, first.x)
    n_free = 2 + 4 * len(cleaned)
    if final.fun.size <= n_free:
        raise ValueError(f'{final.fun.size} valid pixels cannot constrain {n_free} free parameters')
    reduced_chi2 = float(np.sum(final.fun**2)) / (final.fun.size - n_free)
    if np.linalg.matrix_rank(final.jac) < 2:
        # The kernel does not change the residuals (a zero truncation, for one), so
        # neither parameter has a formal error.
        errors = np.full(2, math.nan)
    else:
        covariance = np.linalg.pinv(final.jac.T @ final.jac) * reduced_chi2
        errors = np.sqrt(np.clip(np.diag(covariance), 0.0, None))
    kernel = kernel_of(final.x)
    stars = [
        fit_kernel_star(s, kernel, truncation_px=truncation_px, oversample=oversample)
        for s in cleaned
    ]
    stalled = [k for k, star in enumerate(stars) if not star.converged]
    if stalled:
        raise RuntimeError(
            f'the center fit of cutout {stalled[0]} of {len(stars)} did not converge '
            'with the fitted kernel'
        )
    return KernelFit(
        kernel=kernel,
        sigma_err=float(errors[0]),
        w_err=float(errors[1]),
        reduced_chi2=reduced_chi2,
        stars=stars,
        outlier_pixels=sum(
            int(np.count_nonzero(s.valid & ~c.valid)) for s, c in zip(cutouts, cleaned, strict=True)
        ),
    )
