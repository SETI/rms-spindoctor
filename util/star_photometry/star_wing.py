"""Measure a star's encircled light and PSF wing about its own fitted center.

Each star is cut out of its frame, its sky (the clipped mean between :data:`SKY_INNER_PX`
and :data:`SKY_OUTER_PX`) subtracted, and its center fitted anew with the simulator's kernel
(:func:`util.star_photometry.star_field.fit_kernel_star`).  Beyond
:data:`REFERENCE_RADIUS_PX`, each pixel that stands :data:`OUTLIER_SIGMA` noise sigmas out
of its 1 px ring (a hit, a hot pixel, or a fainter neighbor's light) is replaced by the
ring's level, and so are its four neighbors.  The star's encircled light ``L(r)`` is the
sum of the pixels whose centers lie within ``r`` of that center, and its wing is the mean
pixel in rings between :data:`RING_EDGES_PX`, both over ``L(4 px)``.  A kernel's model is
drawn at the same center as the simulator renders a star
(:func:`util.star_photometry.star_field.kernel_star_image`) and measured by the same code,
so a star and its model compare like for like.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.ndimage
from numpy.typing import NDArray
from util.star_photometry.star_field import (
    CLIP_SIGMA,
    OUTLIER_RING_PX,
    OUTLIER_SIGMA,
    QUANTIZATION_VARIANCE_DN2,
    KernelStarFit,
    StarCutout,
    clipped_mean,
    encircled_energy_radii,
    fit_kernel_star,
    kernel_star_image,
    noise_sigma,
)

__all__ = [
    'CENTER_HALF_PX',
    'EE_RADII_PX',
    'HALF_PX',
    'LEVEL_RING_PX',
    'MIN_SKY_SIGMA_DN',
    'MIN_SKY_SIGMA_DN',
    'REALISM_N_BINS',
    'REALISM_R_MAX_PX',
    'REFERENCE_RADIUS_PX',
    'RING_EDGES_PX',
    'RING_RADII_PX',
    'SKY_INNER_PX',
    'SKY_OUTER_PX',
    'SLOPE_RANGE_PX',
    'StarProfile',
    'model_curves',
    'star_profile',
    'wing_level_and_slope',
]

FloatArray = NDArray[np.float64]


#: Half-size (pixels) of each star's cutout; a star this close to an edge is left out.
HALF_PX = 48

#: The sky annulus (pixels), outside the simulator kernel's 32 px window.
SKY_INNER_PX, SKY_OUTER_PX = 36.0, 46.0

#: The least noise (DN) at which the sky clip keeps a pixel; a quantized sky can report less.
MIN_SKY_SIGMA_DN = 0.5

#: The radius (pixels) whose encircled light every profile is divided by.
REFERENCE_RADIUS_PX = 4.0

#: The radii (pixels) of the encircled-light curve.
EE_RADII_PX = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 24.0)

#: The edges (pixels) of the wing's rings.
RING_EDGES_PX = (2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 24.0, 32.0)

#: The ring whose mean is the wing's level, and the radii whose rings set its slope.
LEVEL_RING_PX = (6.0, 8.0)
SLOPE_RANGE_PX = (4.0, 16.0)

#: Half-size (pixels) of the cutout on which a star's center is fitted.
CENTER_HALF_PX = 8

#: The realism comparison's star profile: outer radius (pixels) and radial bins.
REALISM_R_MAX_PX, REALISM_N_BINS = 8.0, 16


@dataclass(frozen=True)
class StarProfile:
    """One star's encircled light and wing, measured at its fitted center.

    Attributes:
        image_id: The frame.
        index: The star's index in the frame's record.
        vmag: The catalog magnitude.
        center_v: The fitted center line, in the cutout's array-index coordinates.
        center_u: The fitted center sample.
        fix_v: The star's place from the pointing fix, in the same coordinates.
        fix_u: Its sample.
        ee: ``L(r) / L(4)`` at :data:`EE_RADII_PX`.
        ee_var: The variance of each ``ee`` value from the sky and the star's noise.
        rings: The mean pixel of each ring over ``L(4)``.
        rings_var: The variance of each ring value.
        ee50: EE50 at the fitted center by the realism comparison's estimator.
        ee80: EE80 at the fitted center.
        ee50_fix: EE50 at the pointing fix's place.
        ee80_fix: EE80 at the pointing fix's place.
        n_replaced: Pixels replaced as hits, hot pixels, or neighbors' light.
    """

    image_id: str
    index: int
    vmag: float
    center_v: float
    center_u: float
    fix_v: float
    fix_u: float
    ee: FloatArray
    ee_var: FloatArray
    rings: FloatArray
    rings_var: FloatArray
    ee50: float
    ee80: float
    ee50_fix: float
    ee80_fix: float
    n_replaced: int


def _ring_radius(a: float, b: float) -> float:
    """Return the area-weighted mean radius of the ring between ``a`` and ``b``."""
    return (2.0 / 3.0) * (b**3 - a**3) / (b**2 - a**2)


RING_RADII_PX = np.array([_ring_radius(a, b) for a, b in itertools.pairwise(RING_EDGES_PX)])


def _curves(
    image: FloatArray,
    center_v: float,
    center_u: float,
    *,
    pixel_var: FloatArray | None,
    sky_mean_var: float,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Return a sky-subtracted star's encircled-light curve and rings over ``L(4)``.

    Parameters:
        image: The star, its sky subtracted.
        center_v: Its center line, in array-index coordinates.
        center_u: Its center sample.
        pixel_var: Each pixel's variance, or None for a noise-free model.
        sky_mean_var: The variance of the subtracted sky level.

    Returns:
        ``(ee, ee_var, rings, rings_var)``, the variances zero for a model.
    """
    gv, gu = np.indices(image.shape, dtype=np.float64)
    radius = np.hypot(gv - center_v, gu - center_u)
    var = np.zeros_like(image) if pixel_var is None else pixel_var

    def light(mask: NDArray[np.bool_]) -> tuple[float, float]:
        """Return the light in a mask and its variance.

        The variance is the pixels' own plus ``count**2`` times the variance of the sky
        mean, since one sky error shifts every pixel of the mask by the same amount.
        """
        count = float(np.count_nonzero(mask))
        return float(image[mask].sum()), float(var[mask].sum()) + count**2 * sky_mean_var

    inner = radius <= REFERENCE_RADIUS_PX
    l4, v4 = light(inner)
    ee = np.empty(len(EE_RADII_PX))
    ee_var = np.empty(len(EE_RADII_PX))
    for k, r in enumerate(EE_RADII_PX):
        if r <= REFERENCE_RADIUS_PX:
            part, vpart = light(radius <= r)
            rest, vrest = l4 - part, v4 - vpart
            ee[k] = part / l4
            ee_var[k] = (rest**2 * vpart + part**2 * max(vrest, 0.0)) / l4**4
        else:
            extra, vextra = light((radius > REFERENCE_RADIUS_PX) & (radius <= r))
            ee[k] = 1.0 + extra / l4
            ee_var[k] = vextra / l4**2 + (extra / l4) ** 2 * v4 / l4**2
    rings = np.empty(len(RING_RADII_PX))
    rings_var = np.empty(len(RING_RADII_PX))
    for k, (a, b) in enumerate(itertools.pairwise(RING_EDGES_PX)):
        mask = (radius >= a) & (radius < b)
        count = float(np.count_nonzero(mask))
        total, vtotal = light(mask)
        rings[k] = total / count / l4
        rings_var[k] = vtotal / count**2 / l4**2 + rings[k] ** 2 * v4 / l4**2
    return ee, ee_var, rings, rings_var


def _sky(image: FloatArray, center_v: float, center_u: float) -> tuple[float, float, int]:
    """Return the clipped mean of the sky annulus, its pixel variance, and its pixel count.

    The pixels kept for the variance and the count lie within :data:`CLIP_SIGMA` robust noise
    sigmas of the mean (:func:`noise_sigma`, at least half a DN), so bright contamination
    cannot widen the limit it is judged by.  The variance is at least
    :data:`QUANTIZATION_VARIANCE_DN2`, so a sky that reads one DN level has a positive
    variance.

    Parameters:
        image: The cutout.
        center_v: The star's line.
        center_u: The star's sample.

    Returns:
        ``(sky, pixel_variance, n_pixels)``.
    """
    gv, gu = np.indices(image.shape, dtype=np.float64)
    radius = np.hypot(gv - center_v, gu - center_u)
    values = image[(radius >= SKY_INNER_PX) & (radius < SKY_OUTER_PX)]
    levels = np.unique(image[np.isfinite(image)])
    sky = clipped_mean(values, levels=levels)
    sigma = noise_sigma(values, levels=levels)
    kept = values[np.abs(values - sky) <= CLIP_SIGMA * max(sigma, MIN_SKY_SIGMA_DN)]
    return sky, max(float(np.var(kept)), QUANTIZATION_VARIANCE_DN2), int(kept.size)


def _replace_outliers(
    image: FloatArray,
    model: FloatArray,
    center_v: float,
    center_u: float,
    *,
    sky_var: float,
    gain_e_per_dn: float,
) -> tuple[FloatArray, NDArray[np.bool_]]:
    """Return a star with its hits, hot pixels, and fainter neighbors replaced.

    A pixel more than :data:`REFERENCE_RADIUS_PX` from the center is an outlier when it lies
    :data:`OUTLIER_SIGMA` noise sigmas from its ring's level: the star's model plus the
    median residual of the pixels in its ring, :data:`OUTLIER_RING_PX` wide, interpolated
    between the rings' mean radii.  A wing that the model draws too faint raises a whole
    ring, so it stays.  Each outlier's four neighbors beyond the reference radius go with
    it, so a hit's skirt goes too, and each replaced pixel takes its ring's level.  The
    light within the reference radius, which every profile is divided by, is kept.

    Parameters:
        image: The star, its sky subtracted.
        model: The star's model, drawn at its fitted center and flux.
        center_v: Its center line, in array-index coordinates.
        center_u: Its center sample.
        sky_var: The sky's pixel variance, in DN squared.
        gain_e_per_dn: Electrons per DN, which sets the shot noise of the star's light.

    Returns:
        ``(image, replaced)``, a copy with the outliers replaced and the mask of the pixels
        replaced.
    """
    gv, gu = np.indices(image.shape, dtype=np.float64)
    radius = np.hypot(gv - center_v, gu - center_u)
    residual = image - model
    ring = np.floor(radius / OUTLIER_RING_PX).astype(np.int64)
    members = [ring == k for k in np.unique(ring)]
    level = model + np.interp(
        radius,
        [float(np.mean(radius[m])) for m in members],
        [float(np.median(residual[m])) for m in members],
    )
    light = np.clip(np.maximum(model, image), 0.0, None)
    noise = np.sqrt(max(sky_var, QUANTIZATION_VARIANCE_DN2) + light / gain_e_per_dn)
    far = radius > REFERENCE_RADIUS_PX
    off = np.abs(image - level) > OUTLIER_SIGMA * noise
    outliers = scipy.ndimage.binary_dilation(far & off) & far
    return np.where(outliers, level, image), outliers


def model_curves(
    kernel: dict[str, float], center_v: float, center_u: float, *, truncation_px: int
) -> tuple[FloatArray, FloatArray]:
    """Return a kernel star's ``ee`` and ``rings``, drawn and measured as a real star is.

    Parameters:
        kernel: The kernel, with the keys of the simulator's catalog kernel.
        center_v: The star's center line, in the cutout's array-index coordinates.
        center_u: Its center sample.
        truncation_px: The kernel's half-width in pixels.

    Returns:
        ``(ee, rings)``.
    """
    size = 2 * HALF_PX + 1
    image = kernel_star_image(kernel, size, center_v, center_u, truncation_px=truncation_px)
    gv, gu = np.indices(image.shape, dtype=np.float64)
    radius = np.hypot(gv - center_v, gu - center_u)
    image = image - float(image[(radius >= SKY_INNER_PX) & (radius < SKY_OUTER_PX)].mean())
    ee, _, rings, _ = _curves(image, center_v, center_u, pixel_var=None, sky_mean_var=0.0)
    return ee, rings


def star_profile(
    cutout: FloatArray,
    star: dict[str, Any],
    *,
    image_id: str,
    gain_e_per_dn: float,
    kernel: dict[str, float],
    truncation_px: int,
) -> StarProfile | None:
    """Measure one star's encircled light and wing at its own fitted center.

    The hits, hot pixels, and fainter neighbors in its wing are replaced first (see
    :func:`_replace_outliers`), and the center is fitted again on the cleaned star, so a hit
    inside the center-fit cutout does not pull it.

    Parameters:
        cutout: The raw cutout, ``2 * HALF_PX + 1`` pixels square and centered on the
            pixel nearest the star's place from the pointing fix.
        star: The star's record (``v`` and ``u`` its place from the pointing fix).
        image_id: The frame.
        gain_e_per_dn: The frame's gain.
        kernel: The kernel used to fit the center.
        truncation_px: The kernel's half-width in pixels.

    Returns:
        The profile, or None when the center fit does not converge.
    """
    fix_v = HALF_PX + float(star['v']) - round(float(star['v']))
    fix_u = HALF_PX + float(star['u']) - round(float(star['u']))
    sky, sky_var, n_sky = _sky(cutout, fix_v, fix_u)
    image = cutout - sky
    lo, hi = HALF_PX - CENTER_HALF_PX, HALF_PX + CENTER_HALF_PX + 1

    def center_fit(valid: NDArray[np.bool_]) -> KernelStarFit:
        """Return the kernel fit of the center-fit cutout, over its valid pixels."""
        return fit_kernel_star(
            StarCutout(
                image=image[lo:hi, lo:hi],
                valid=valid[lo:hi, lo:hi],
                v=fix_v - lo,
                u=fix_u - lo,
                sky_var=sky_var,
                gain_e_per_dn=gain_e_per_dn,
            ),
            kernel,
            truncation_px=truncation_px,
        )

    def clean(fit: KernelStarFit) -> tuple[float, float, FloatArray, NDArray[np.bool_]]:
        """Return a fit's center and the star with the outliers about that center replaced."""
        cv, cu = fit.center_v + lo, fit.center_u + lo
        model = fit.flux * kernel_star_image(
            kernel, image.shape[0], cv, cu, truncation_px=truncation_px
        )
        cleaned, replaced = _replace_outliers(
            image, model, cv, cu, sky_var=sky_var, gain_e_per_dn=gain_e_per_dn
        )
        return cv, cu, cleaned, replaced

    fit = center_fit(np.ones(image.shape, dtype=bool))
    if not fit.converged:
        return None
    cv, cu, cleaned, replaced = clean(fit)
    # A hit inside the center-fit cutout pulls the first center; the second is fitted without
    # the first pass's outliers, and the outliers are found again about it.
    refit = center_fit(~replaced)
    if not refit.converged:
        return None
    cv, cu, cleaned, replaced = clean(refit)
    n_replaced = int(np.count_nonzero(replaced))
    pixel_var = sky_var + np.clip(cleaned, 0.0, None) / gain_e_per_dn
    ee, ee_var, rings, rings_var = _curves(
        cleaned, cv, cu, pixel_var=pixel_var, sky_mean_var=sky_var / max(n_sky, 1)
    )
    ee50, ee80 = encircled_energy_radii(
        cutout, cv, cu, r_max=REALISM_R_MAX_PX, n_bins=REALISM_N_BINS
    )
    ee50_fix, ee80_fix = encircled_energy_radii(
        cutout, fix_v, fix_u, r_max=REALISM_R_MAX_PX, n_bins=REALISM_N_BINS
    )
    return StarProfile(
        image_id=image_id,
        index=int(star['index']),
        vmag=float(star['vmag']),
        center_v=cv,
        center_u=cu,
        fix_v=fix_v,
        fix_u=fix_u,
        ee=ee,
        ee_var=ee_var,
        rings=rings,
        rings_var=rings_var,
        ee50=ee50,
        ee80=ee80,
        ee50_fix=ee50_fix,
        ee80_fix=ee80_fix,
        n_replaced=n_replaced,
    )


def wing_level_and_slope(rings: FloatArray) -> tuple[float, float]:
    """Return the wing's level and power-law index from ring values.

    Parameters:
        rings: Ring values at :data:`RING_RADII_PX`.

    Returns:
        ``(level, slope)``: the ring at :data:`LEVEL_RING_PX`, and minus the slope of
        ``log(ring)`` against ``log(radius)`` over the rings inside :data:`SLOPE_RANGE_PX`
        (NaN when one of them is not positive).
    """
    level = float(rings[RING_EDGES_PX.index(LEVEL_RING_PX[0])])
    lo, hi = SLOPE_RANGE_PX
    first, last = RING_EDGES_PX.index(lo), RING_EDGES_PX.index(hi)
    values = rings[first:last]
    if np.any(values <= 0.0):
        return level, math.nan
    slope = np.polyfit(np.log(RING_RADII_PX[first:last]), np.log(values), 1)[0]
    return level, float(-slope)
