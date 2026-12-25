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

import csv
import itertools
import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy.ndimage
import scipy.optimize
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
    'FIT_BOUNDS',
    'HALF_PX',
    'LEVEL_RING_PX',
    'MIN_BOOTSTRAP',
    'MIN_EE_VAR',
    'MIN_RING_VAR',
    'MIN_SKY_SIGMA_DN',
    'REALISM_N_BINS',
    'REALISM_R_MAX_PX',
    'REFERENCE_RADIUS_PX',
    'REGISTRATION_SIGMAS_PX',
    'RING_EDGES_PX',
    'RING_RADII_PX',
    'SKY_INNER_PX',
    'SKY_OUTER_PX',
    'SLOPE_RANGE_PX',
    'WING_PARAMS',
    'Stack',
    'StarProfile',
    'finite_or_none',
    'fit_kernel_to_stack',
    'kernel_report',
    'model_curves',
    'model_stack',
    'plot_wing',
    'registration_widening',
    'stack_profiles',
    'star_profile',
    'wing_level_and_slope',
    'write_csv',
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
        n_replaced: Pixels replaced as hits, hot pixels, neighbors' light, or unusable.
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


def _sky(
    image: FloatArray, center_v: float, center_u: float, *, valid: NDArray[np.bool_]
) -> tuple[float, float, int]:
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
        valid: The pixels that hold the sky's light.

    Returns:
        ``(sky, pixel_variance, n_pixels)``.
    """
    gv, gu = np.indices(image.shape, dtype=np.float64)
    radius = np.hypot(gv - center_v, gu - center_u)
    values = image[(radius >= SKY_INNER_PX) & (radius < SKY_OUTER_PX) & valid]
    levels = np.unique(image[np.isfinite(image) & valid])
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
    valid: NDArray[np.bool_],
) -> tuple[FloatArray, NDArray[np.bool_]]:
    """Return a star with its hits, hot pixels, fainter neighbors, and unread pixels replaced.

    A pixel more than :data:`REFERENCE_RADIUS_PX` from the center is an outlier when it lies
    :data:`OUTLIER_SIGMA` noise sigmas from its ring's level: the star's model plus the
    median residual of the pixels in its ring, :data:`OUTLIER_RING_PX` wide, interpolated
    between the rings' mean radii.  A wing drawn too faint by the model raises a whole
    ring, so it stays.  Each outlier's four neighbors beyond the reference radius go with
    it, so a hit's skirt goes too, and each replaced pixel takes its ring's level.  The
    light within the reference radius, the divisor of every profile, is kept.  A
    pixel outside ``valid`` does not hold the star's light: it does not set a ring's level and
    takes its ring's level, wherever it lies.

    Parameters:
        image: The star, its sky subtracted.
        model: The star's model, drawn at its fitted center and flux.
        center_v: Its center line, in array-index coordinates.
        center_u: Its center sample.
        sky_var: The sky's pixel variance, in DN squared.
        gain_e_per_dn: Electrons per DN, which sets the shot noise of the star's light.
        valid: The pixels that hold the star's light.

    Returns:
        ``(image, replaced)``, a copy with the outliers replaced and the mask of the pixels
        replaced.
    """
    gv, gu = np.indices(image.shape, dtype=np.float64)
    radius = np.hypot(gv - center_v, gu - center_u)
    residual = image - model
    ring = np.floor(radius / OUTLIER_RING_PX).astype(np.int64)
    members = [(ring == k) & valid for k in np.unique(ring[valid])]
    level = model + np.interp(
        radius,
        [float(np.mean(radius[m])) for m in members],
        [float(np.median(residual[m])) for m in members],
    )
    light = np.clip(np.maximum(model, image), 0.0, None)
    noise = np.sqrt(max(sky_var, QUANTIZATION_VARIANCE_DN2) + light / gain_e_per_dn)
    far = radius > REFERENCE_RADIUS_PX
    off = np.abs(image - level) > OUTLIER_SIGMA * noise
    outliers = (scipy.ndimage.binary_dilation(far & off & valid) & far) | ~valid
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
    valid: NDArray[np.bool_] | None = None,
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
        valid: The pixels that hold light, or None when every pixel does.  A pixel outside
            it (a reseau mark, a spike, an unread pixel) is left out of the sky and the
            center fit and takes its ring's level, as a hit does.

    Returns:
        The profile, or None when the center fit does not converge.
    """
    fix_v = HALF_PX + float(star['v']) - round(float(star['v']))
    fix_u = HALF_PX + float(star['u']) - round(float(star['u']))
    usable = np.ones(cutout.shape, dtype=bool) if valid is None else valid
    sky, sky_var, n_sky = _sky(cutout, fix_v, fix_u, valid=usable)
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
            image, model, cv, cu, sky_var=sky_var, gain_e_per_dn=gain_e_per_dn, valid=usable
        )
        return cv, cu, cleaned, replaced

    fit = center_fit(usable)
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
    # An unusable pixel reads its ring's level, so the realism radii see the star's light.
    filled = np.where(usable, cutout, cleaned + sky)
    ee50, ee80 = encircled_energy_radii(
        filled, cv, cu, r_max=REALISM_R_MAX_PX, n_bins=REALISM_N_BINS
    )
    ee50_fix, ee80_fix = encircled_energy_radii(
        filled, fix_v, fix_u, r_max=REALISM_R_MAX_PX, n_bins=REALISM_N_BINS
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


#: The fewest bootstrap resamples whose scatter is taken as an uncertainty.
MIN_BOOTSTRAP = 20

#: The smallest variances (squared units) of a star's encircled light and of its rings
#: that set a stacking weight, so a star with a zero variance cannot take an unbounded weight.
MIN_EE_VAR = 1e-12
MIN_RING_VAR = 1e-18

#: The per-axis registration errors (pixels) whose widening is measured.
REGISTRATION_SIGMAS_PX = (0.25, 0.5, 1.0)

#: The fitted wing parameters of each form, after the core sigma and the wing fraction.
WING_PARAMS = {'moffat': ('r0', 'n'), 'power_law': ('index', 'r_inner', 'r_outer')}

#: The lower and upper bounds of the fitted ``(sigma, w, *wing)`` of each form; a
#: power-law wing's outer radius is bounded above by the kernel's half-width.
FIT_BOUNDS = {
    'moffat': ((0.3, 0.0, 0.2, 2.2), (1.5, 0.9, 20.0, 8.0)),
    'power_law': ((0.3, 0.0, 1.0, 0.1, 4.0), (1.5, 0.9, 5.0, 4.0, math.inf)),
}


@dataclass
class Stack:
    """Stacked profiles with bootstrap uncertainties over frames.

    Attributes:
        ee: The weighted mean of ``L(r) / L(4)``.
        ee_err: Its bootstrap standard deviation.
        rings: The weighted mean ring values.
        rings_err: Their bootstrap standard deviations.
        level: The wing's level (the ring at :data:`util.star_photometry.star_wing.LEVEL_RING_PX`).
        level_err: Its bootstrap standard deviation.
        slope: The wing's power-law index over
            :data:`util.star_photometry.star_wing.SLOPE_RANGE_PX`.
        slope_err: Its bootstrap standard deviation.
        n_stars: Stars stacked.
        n_frames: Frames they lie on.
    """

    ee: FloatArray
    ee_err: FloatArray
    rings: FloatArray
    rings_err: FloatArray
    level: float
    level_err: float
    slope: float
    slope_err: float
    n_stars: int
    n_frames: int


def _weighted(values: FloatArray, weights: FloatArray) -> FloatArray:
    """Return the weighted mean over the first axis."""
    mean: FloatArray = np.sum(values * weights, axis=0) / np.sum(weights, axis=0)
    return mean


def stack_profiles(
    profiles: Sequence[StarProfile], *, n_boot: int, seed: int = 1306
) -> tuple[Stack, FloatArray, FloatArray]:
    """Stack stars' profiles, weighting each value by its inverse variance.

    The variances set only the weights, and they treat the sky and the pixels shared with
    the 4 px aperture as independent; the uncertainties come from the bootstrap.

    Parameters:
        profiles: The stars.
        n_boot: Bootstrap resamples of whole frames.
        seed: The bootstrap's seed.

    Returns:
        ``(stack, ee_weights, ring_weights)``, the weights per star and radius, for
        stacking the stars' models the same way.

    Raises:
        ValueError: If the stars lie on fewer than 2 frames or ``n_boot`` is under
            :data:`MIN_BOOTSTRAP`, so the bootstrap cannot give an uncertainty.
    """
    ee = np.array([p.ee for p in profiles])
    rings = np.array([p.rings for p in profiles])
    w_ee = 1.0 / np.maximum(np.array([p.ee_var for p in profiles]), MIN_EE_VAR)
    w_rings = 1.0 / np.maximum(np.array([p.rings_var for p in profiles]), MIN_RING_VAR)
    frames: dict[str, list[int]] = defaultdict(list)
    for k, p in enumerate(profiles):
        frames[p.image_id].append(k)
    groups = list(frames.values())
    if len(groups) < 2 or n_boot < MIN_BOOTSTRAP:
        raise ValueError(
            f'a bootstrap needs 2 frames and {MIN_BOOTSTRAP} draws: {len(groups)}, {n_boot}'
        )
    rng = np.random.default_rng(seed)
    boots_ee, boots_rings, boots_ls = [], [], []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[g] for g in pick])
        boots_ee.append(_weighted(ee[idx], w_ee[idx]))
        boots_rings.append(_weighted(rings[idx], w_rings[idx]))
        boots_ls.append(wing_level_and_slope(boots_rings[-1]))
    ls = np.array(boots_ls)
    mean_rings = _weighted(rings, w_rings)
    level, slope = wing_level_and_slope(mean_rings)
    stack = Stack(
        ee=_weighted(ee, w_ee),
        ee_err=np.std(boots_ee, axis=0),
        rings=mean_rings,
        rings_err=np.std(boots_rings, axis=0),
        level=level,
        level_err=float(np.std(ls[:, 0])),
        slope=slope,
        slope_err=float(np.nanstd(ls[:, 1])),
        n_stars=len(profiles),
        n_frames=len(groups),
    )
    return stack, w_ee, w_rings


def model_stack(
    kernel: dict[str, float],
    profiles: Sequence[StarProfile],
    w_ee: FloatArray,
    w_rings: FloatArray,
    *,
    truncation_px: int,
) -> tuple[FloatArray, FloatArray]:
    """Return a kernel's ``ee`` and ``rings``, stacked over the stars' centers and weights.

    Parameters:
        kernel: The kernel.
        profiles: The stars, at whose centers the kernel is drawn.
        w_ee: The stars' ``ee`` weights from :func:`stack_profiles`.
        w_rings: Their ring weights.
        truncation_px: The kernel's half-width in pixels.

    Returns:
        ``(ee, rings)``.
    """
    curves = [
        model_curves(kernel, p.center_v, p.center_u, truncation_px=truncation_px) for p in profiles
    ]
    ee = np.array([c[0] for c in curves])
    rings = np.array([c[1] for c in curves])
    return _weighted(ee, w_ee), _weighted(rings, w_rings)


def _residuals(ee: FloatArray, rings: FloatArray, stack: Stack) -> FloatArray:
    """Return a model's ``ee`` and rings less the stack's, over the stack's errors.

    The reference radius, where every ``ee`` is 1, is left out.
    """
    keep = np.array([r != REFERENCE_RADIUS_PX for r in EE_RADII_PX])
    return np.concatenate(
        [(ee[keep] - stack.ee[keep]) / stack.ee_err[keep], (rings - stack.rings) / stack.rings_err]
    )


def _form(kernel: dict[str, float]) -> str:
    """Return the wing form of a kernel mapping: ``power_law`` or ``moffat``."""
    return 'power_law' if all(k in kernel for k in WING_PARAMS['power_law']) else 'moffat'


def _kernel(p: Sequence[float] | FloatArray, form: str, aspect: float) -> dict[str, float]:
    """Return the kernel of fitted parameters ``(sigma, w, *wing)``.

    Parameters:
        p: The fitted parameters, ``sigma`` the geometric mean of the core's two sigmas.
        form: The wing's form, ``'moffat'`` or ``'power_law'``.
        aspect: The core's ratio of ``sigma_v`` to ``sigma_u``, held fixed (1 for a circular
            core).

    Returns:
        The kernel.
    """
    sigma, w, *wing = (float(x) for x in p)
    root = math.sqrt(aspect)
    return {
        'sigma_v': sigma * root,
        'sigma_u': sigma / root,
        'w': w,
        **dict(zip(WING_PARAMS[form], wing, strict=True)),
    }


def fit_kernel_to_stack(
    profiles: Sequence[StarProfile],
    stack: Stack,
    w_ee: FloatArray,
    w_rings: FloatArray,
    *,
    start: dict[str, float],
    truncation_px: int,
    hold_core: bool = False,
) -> tuple[dict[str, float], dict[str, float], float]:
    """Fit a kernel's core sigma, wing fraction, and wing to a stack.

    The wing's form is the starting kernel's: a Moffat wing fits its radius and index, and a
    power-law wing its index and inner and outer radii, the outer at most
    ``truncation_px``.

    The residuals are the stacked stars' ``ee`` (less the reference radius, where it is 1)
    and rings, less the kernel's stacked over the same stars, over the bootstrap
    uncertainties.

    Parameters:
        profiles: The stars.
        stack: Their stack.
        w_ee: Their ``ee`` weights.
        w_rings: Their ring weights.
        start: The starting kernel of the fit, which sets the wing's form and the core's
            ratio of ``sigma_v`` to ``sigma_u``, which is held fixed.
        truncation_px: The kernel's half-width in pixels.
        hold_core: Whether to hold the core's two sigmas at the starting kernel's, fitting
            only ``w`` and the wing.

    Returns:
        ``(kernel, errors, chi2_per_point)``, ``errors`` the formal one-sigma errors of
        ``sigma`` (the geometric mean of the core's two sigmas, left out when the core is
        held), ``w``, and the wing's parameters scaled by the reduced chi-square.  The ``ee``
        values are cumulative and share pixels with the rings, so the formal errors
        understate the true ones.

    Raises:
        ValueError: If an uncertainty of the stack, other than ``ee`` at the reference
            radius, is not finite and positive.
        RuntimeError: If the fit does not converge.
    """
    keep = np.array([r != REFERENCE_RADIUS_PX for r in EE_RADII_PX])
    errors_in = np.concatenate([stack.ee_err[keep], stack.rings_err])
    if not np.all(np.isfinite(errors_in) & (errors_in > 0.0)):
        raise ValueError('the stack needs finite, positive uncertainties to be fitted')

    form = _form(start)
    aspect = start['sigma_v'] / start['sigma_u']
    sigma0 = math.sqrt(start['sigma_v'] * start['sigma_u'])
    first = 1 if hold_core else 0
    fitted = ('sigma', 'w', *WING_PARAMS[form])[first:]
    lower, upper = (np.array(b, dtype=np.float64) for b in FIT_BOUNDS[form])
    if form == 'power_law':
        upper[-1] = float(truncation_px)
    lower, upper = lower[first:], upper[first:]

    def full(p: FloatArray) -> FloatArray:
        """Return ``(sigma, w, *wing)`` of the fitted parameters."""
        return np.concatenate([[sigma0], p]) if hold_core else p

    def residuals(p: FloatArray) -> FloatArray:
        """Return the model-minus-data vector of the stack for the fitted parameters."""
        ee, rings = model_stack(
            _kernel(full(p), form, aspect), profiles, w_ee, w_rings, truncation_px=truncation_px
        )
        return _residuals(ee, rings, stack)

    p0 = np.array([sigma0, start['w'], *(start[k] for k in WING_PARAMS[form])])[first:]
    p0 = np.clip(p0, lower, upper)
    result = scipy.optimize.least_squares(
        residuals, p0, bounds=(lower, upper), diff_step=1e-3, x_scale='jac'
    )
    if not result.success:
        raise RuntimeError(f'the kernel fit did not converge: {result.message}')
    dof = max(result.fun.size - result.x.size, 1)
    reduced = float(np.sum(result.fun**2)) / dof
    covariance = np.linalg.pinv(result.jac.T @ result.jac) * reduced
    errors = np.sqrt(np.clip(np.diag(covariance), 0.0, None))
    return (
        _kernel(full(result.x), form, aspect),
        dict(zip(fitted, (float(e) for e in errors), strict=True)),
        float(np.mean(result.fun**2)),
    )


def registration_widening(
    kernel: dict[str, float],
    profiles: Sequence[StarProfile],
    sigma_px: float,
    *,
    truncation_px: int,
    draws: int = 8,
    seed: int = 343,
) -> tuple[float, float]:
    """Return the median EE50 and EE80 of kernel stars measured about a displaced center.

    Each star is drawn noise-free at a real star's fitted center and measured with the
    realism comparison's estimator about a center moved by a Gaussian error of
    ``sigma_px`` on each axis.

    Parameters:
        kernel: The kernel.
        profiles: The stars, at whose centers the kernel is drawn.
        sigma_px: The per-axis registration error (pixels); 0 measures at the true center.
        truncation_px: The kernel's half-width in pixels.
        draws: Displaced centers per star.
        seed: The seed of the displacements.

    Returns:
        ``(ee50, ee80)``, the medians over every star and draw.
    """
    rng = np.random.default_rng(seed)
    size = 2 * HALF_PX + 1
    ee50, ee80 = [], []
    for p in profiles:
        image = kernel_star_image(kernel, size, p.center_v, p.center_u, truncation_px=truncation_px)
        for _ in range(draws if sigma_px > 0.0 else 1):
            dv, du = rng.normal(0.0, sigma_px, 2) if sigma_px > 0.0 else (0.0, 0.0)
            a, b = encircled_energy_radii(
                image,
                p.center_v + dv,
                p.center_u + du,
                r_max=REALISM_R_MAX_PX,
                n_bins=REALISM_N_BINS,
            )
            ee50.append(a)
            ee80.append(b)
    return float(np.nanmedian(ee50)), float(np.nanmedian(ee80))


def kernel_report(
    kernel: dict[str, float],
    profiles: Sequence[StarProfile],
    stack: Stack,
    w_ee: FloatArray,
    w_rings: FloatArray,
    *,
    truncation_px: int,
) -> dict[str, Any]:
    """Return a kernel's stacked curves, ratios, wing, and realism radii beside the stars'.

    Parameters:
        kernel: The kernel.
        profiles: The stars.
        stack: Their stack.
        w_ee: Their ``ee`` weights.
        w_rings: Their ring weights.
        truncation_px: The kernel's half-width in pixels.

    Returns:
        The report, JSON-serializable.
    """
    ee, rings = model_stack(kernel, profiles, w_ee, w_rings, truncation_px=truncation_px)
    level, slope = wing_level_and_slope(rings)
    i8, i12 = EE_RADII_PX.index(8.0), EE_RADII_PX.index(12.0)
    widening = {
        str(s): registration_widening(kernel, profiles, s, truncation_px=truncation_px)
        for s in (0.0, *REGISTRATION_SIGMAS_PX)
    }
    return {
        'kernel': kernel,
        'ee': ee.tolist(),
        'rings': rings.tolist(),
        'ratio_8_4': float(ee[i8]),
        'ratio_12_8': float(ee[i12] / ee[i8]),
        'wing_level': level,
        'wing_slope': slope,
        'chi2_per_point': float(np.mean(_residuals(ee, rings, stack) ** 2)),
        'realism_ee50_ee80_by_registration_sigma': widening,
    }


def ring_axis_floor(stack: Stack) -> float:
    """Return the lower bound of the log ring axis, a tenth of the stack's small uncertainties.

    A kernel truncated inside the outer rings is zero or negative there, so the models'
    minimum cannot bound a log axis; the measured noise does.

    Parameters:
        stack: The stars' stack.

    Returns:
        The 5th percentile of the positive ring uncertainties, divided by 10.
    """
    error = np.asarray(stack.rings_err, dtype=np.float64)
    return float(np.percentile(error[np.isfinite(error) & (error > 0.0)], 5.0)) / 10.0


def plot_wing(
    path: Path,
    camera: str,
    stack: Stack,
    models: dict[str, dict[str, Any]],
    *,
    drawn: Sequence[str],
) -> None:
    """Write the stars' stacked wing and encircled light against kernels'.

    Parameters:
        path: The PNG to write.
        camera: The camera, for the title.
        stack: The stars' stack.
        models: Each kernel's report by label.
        drawn: The labels of the kernels drawn, at most four.
    """
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    panels = (
        ('rings', RING_RADII_PX, 'mean pixel / light within 4 px', 'log'),
        ('ee', np.array(EE_RADII_PX), 'light within r / light within 4 px', 'linear'),
    )
    for axis, (key, radii, ylabel, yscale) in zip(axes, panels, strict=True):
        error = getattr(stack, f'{key}_err')
        axis.errorbar(radii, getattr(stack, key), yerr=error, fmt='ko', label='real stars')
        colors = ('tab:blue', 'tab:red', 'tab:green', 'tab:orange')
        for label, color in zip(drawn, colors, strict=False):
            axis.plot(radii, models[label][key], '-', color=color, label=label)
        axis.set(xscale='log', yscale=yscale, xlabel='radius (px)', ylabel=ylabel)
        axis.grid(True, which='both', alpha=0.3)
        axis.legend()
    axes[0].set_ylim(bottom=ring_axis_floor(stack))
    axes[0].set_title(f'{camera} wing: {stack.n_stars} stars on {stack.n_frames} frames')
    axes[1].set_title('Encircled light')
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def write_csv(path: Path, rows: Sequence[dict[str, Any]], *, fields: Sequence[str]) -> None:
    """Write rows to CSV under a header of ``fields``, kept for an empty table."""
    with path.open('w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fields), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def finite_or_none(value: Any) -> Any:
    """Return a summary with every non-finite float replaced by None, for strict JSON."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: finite_or_none(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [finite_or_none(v) for v in value]
    return value
