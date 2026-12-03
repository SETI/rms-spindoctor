"""Measure the Cassini NAC star PSF wing on real star fields.

The simulator's narrow angle PSF (``psf.kernel`` of ``coiss_nac``) is a Gaussian core plus a
Moffat wing; this program measures the wing on real stars and fits the kernel's form to them.

**Frames.**  ``measure`` draws full-resolution narrow angle sky frames through ``CL1+CL2``
with the sampler of :mod:`util.star_photometry.cassini_iss_star_zero_points` (seed 1294,
so the zero-point frames are among them) and measures each with that program's frame
measurement: the pointing fixed on the frame's own stars, and each catalog star's place,
smear, blend, and aperture sums.

**Stars.**  ``fit`` keeps the frames accepted by the zero-point fit's frame rules and, on
them, the stars that are clean by its rules (unblended, clear of bodies and rings,
unsmeared, on data), measured at a flux SNR of at least :data:`MIN_SNR` within 8 px,
smeared by less than :data:`MAX_SMEAR_PX`, whose brightest pixel stays under
:data:`MAX_PEAK_FRACTION` of saturation, whose catalog neighbors within :data:`ISOLATION_PX`
are all at least :data:`ISOLATION_DMAG` magnitudes fainter than the star, and
at least :data:`HALF_PX` from the frame's edges.  Every frame and star is written to CSV
with the reason for leaving it out, or an empty reason when it was used.

**Profiles.**  Each star is cut out of the raw product, its sky (the clipped mean between
:data:`SKY_INNER_PX` and :data:`SKY_OUTER_PX`) subtracted, and its center fitted anew with
the simulator's kernel (:func:`util.star_photometry.star_field.fit_kernel_star`).  Its
encircled light ``L(r)`` is the sum of the pixels whose centers lie within ``r`` of that
center, and its wing is the mean pixel in rings between :data:`RING_EDGES_PX`, both over
``L(4 px)``.  Each star's model is the kernel drawn at the same center as the simulator
renders a star (:func:`util.star_photometry.star_field.kernel_star_image`) and measured by
the same code, so the comparison is like for like.  The stack is the weighted mean over
stars; its uncertainty is the scatter of bootstrap resamples of whole frames, since the
stars of one frame share its sky and pointing.

**Fit.**  The kernel's core sigma, wing fraction, Moffat radius, and Moffat index are
fitted to the stacked curves, the model stacked over the same stars with the same weights.
The wing's level (the ring at 6 to 8 px) and slope (the power-law index of the rings from 4
to 16 px) are reported, with bootstrap uncertainties for the stars, in ``summary.json``
beside ``frames.csv``, ``stars.csv``, and the plot ``wing.png``.

**Registration.**  The encircled-energy radii of the simulator-realism comparison
(:func:`util.star_photometry.star_field.encircled_energy_radii`, 8 px, 16 bins) are taken
on each star at its fitted center and at its place from the pointing fix, and on kernel
stars whose centers are moved by a Gaussian error of :data:`REGISTRATION_SIGMAS_PX` on
each axis.  The difference bounds how much of a wing fitted on stars placed by a pointing
offset can be registration error.

Usage::

    python -m util.star_photometry.cassini_iss_star_psf measure OUT.jsonl [--per-group 20]
    python -m util.star_photometry.cassini_iss_star_psf fit RECORDS.jsonl OUT_DIR [--bootstrap 400]
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import multiprocessing
import os
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy.optimize
from filecache import FCPath
from numpy.typing import NDArray
from util.star_photometry.cassini_iss_star_zero_points import (
    CLEAR,
    _clean,
    _frame_stars,
    _usable_frame,
    cassini_frames,
    measure,
)
from util.star_photometry.frame_measure import run_frames
from util.star_photometry.star_field import (
    StarCutout,
    clipped_mean,
    encircled_energy_radii,
    fit_kernel_star,
    kernel_star_image,
)
from vicar import VicarImage

from spindoctor.sim.instruments.catalog import instrument_entry

__all__ = [
    'HALF_PX',
    'ISOLATION_DMAG',
    'ISOLATION_PX',
    'MAX_PEAK_FRACTION',
    'MAX_SMEAR_PX',
    'MIN_SNR',
    'REFERENCE_RADIUS_PX',
    'REGISTRATION_SIGMAS_PX',
    'RING_EDGES_PX',
    'SKY_INNER_PX',
    'SKY_OUTER_PX',
    'Stack',
    'StarProfile',
    'fit_kernel_to_stack',
    'main',
    'registration_widening',
    'select_stars',
    'stack_profiles',
    'star_profile',
    'wing_level_and_slope',
]

FloatArray = NDArray[np.float64]

#: The simulator's instrument entry whose kernel is measured.
SIM_INSTRUMENT = 'coiss_nac'

#: The readout mode measured: full resolution, the kernel's own pixels.
MODE = 'FULL'

#: Half-size (pixels) of each star's cutout; a star this close to an edge is left out.
HALF_PX = 48

#: The sky annulus (pixels), outside the simulator kernel's 32 px window.
SKY_INNER_PX, SKY_OUTER_PX = 36.0, 46.0

#: The radius (pixels) whose encircled light every profile is divided by.
REFERENCE_RADIUS_PX = 4.0

#: The radii (pixels) of the encircled-light curve.
EE_RADII_PX = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 24.0)

#: The edges (pixels) of the wing's rings.
RING_EDGES_PX = (2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 24.0, 32.0)

#: The ring whose mean is the wing's level, and the radii whose rings set its slope.
LEVEL_RING_PX = (6.0, 8.0)
SLOPE_RANGE_PX = (4.0, 16.0)

#: The least flux SNR within 8 px that a star needs to be used.
MIN_SNR = 100.0

#: The largest predicted smear (pixels) that a used star may have.
MAX_SMEAR_PX = 0.5

#: A star's brightest pixel, less the sky, stays under this fraction of saturation.
MAX_PEAK_FRACTION = 0.6

#: A catalog neighbor within this distance (pixels) ...
ISOLATION_PX = 24.0

#: ... leaves a star out unless it is this many magnitudes fainter.
ISOLATION_DMAG = 6.0

#: Half-size (pixels) of the cutout on which a star's center is fitted.
CENTER_HALF_PX = 8

#: The per-axis registration errors (pixels) whose widening is measured.
REGISTRATION_SIGMAS_PX = (0.25, 0.5, 1.0)

#: The realism comparison's star profile: outer radius (pixels) and radial bins.
REALISM_R_MAX_PX, REALISM_N_BINS = 8.0, 16

#: The bounds of the fitted ``(sigma, w, r0, n)``.
_FIT_LOWER = (0.3, 0.0, 0.2, 2.2)
_FIT_UPPER = (1.5, 0.9, 20.0, 8.0)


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


@dataclass
class Stack:
    """Stacked profiles with bootstrap uncertainties over frames.

    Attributes:
        ee: The weighted mean of ``L(r) / L(4)``.
        ee_err: Its bootstrap standard deviation.
        rings: The weighted mean ring values.
        rings_err: Their bootstrap standard deviations.
        level: The wing's level (the ring at :data:`LEVEL_RING_PX`).
        level_err: Its bootstrap standard deviation.
        slope: The wing's power-law index over :data:`SLOPE_RANGE_PX`.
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


def nac_frames(holdings: str | Path | FCPath, *, per_group: int) -> list[Any]:
    """Return the sampled full-resolution narrow angle clear-filter sky frames.

    Parameters:
        holdings: The PDS3 holdings root.
        per_group: The most frames drawn from one sampling group.

    Returns:
        The frames, as :class:`util.star_photometry.frame_measure.FrameInput`.
    """
    frames = cassini_frames(holdings, filters=frozenset([CLEAR]), per_group=per_group)
    return [f for f in frames if f.camera == 'NAC' and f.mode == MODE]


def _star_reason(star: dict[str, Any], neighbors: Sequence[dict[str, Any]], size: int) -> str:
    """Return why a star is left out of the wing measurement, or ``''`` when it is used.

    Parameters:
        star: The star's record, from ``_frame_stars``.
        neighbors: Every catalog star of its frame.
        size: The frame's side, in pixels.

    Returns:
        The first reason that applies, in the order of the checks.
    """
    if not _clean(star):
        for key in ('blended', 'smeared', '_saturated'):
            if star.get(key):
                return key.lstrip('_')
        off = star['conflict'] or star.get('no_data', True)
        return 'conflict_or_off_data' if off else 'unmeasured'
    if star['_snr2r'] < MIN_SNR:
        return 'low_snr'
    if float(star['smear_px']) >= MAX_SMEAR_PX:
        return 'smear_over_limit'
    if star['raw_max'] - star['raw_sky'] >= MAX_PEAK_FRACTION * star['_saturation_dn']:
        return 'near_saturation'
    v, u = float(star['v']), float(star['u'])
    if min(v, u, size - 1 - v, size - 1 - u) < HALF_PX:
        return 'near_edge'
    for other in neighbors:
        if other is star or other['index'] == star['index']:
            continue
        if math.hypot(float(other['v']) - v, float(other['u']) - u) >= ISOLATION_PX:
            continue
        if float(other['vmag']) < float(star['vmag']) + ISOLATION_DMAG:
            return 'neighbor'
    return ''


def select_stars(
    records: Sequence[dict[str, Any]],
) -> tuple[list[tuple[dict[str, Any], dict[str, Any]]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Choose the frames and stars of the measurement, with a reason for each left out.

    Parameters:
        records: Frame records from ``measure``.

    Returns:
        ``(chosen, frame_rows, star_rows)``: each chosen ``(record, star)`` pair, one row per
        frame, and one row per clean star measured at SNR 30 or more (the fainter stars are
        counted in their frame's row).
    """
    chosen: list[tuple[dict[str, Any], dict[str, Any]]] = []
    frame_rows: list[dict[str, Any]] = []
    star_rows: list[dict[str, Any]] = []
    for record in records:
        frame = record['frame']
        row: dict[str, Any] = {
            'image_id': frame['image_id'],
            'gain': frame['gain_state'],
            'texp': frame['texp'],
            'n_used': 0,
        }
        if 'error' in record:
            row['reason'] = 'frame_error'
        elif frame['camera'] != 'NAC' or frame['mode'] != MODE or frame['filter_name'] != CLEAR:
            row['reason'] = 'frame_not_nac_full_clear'
        elif 'stars' not in record:
            row['reason'] = 'frame_fix_refused'
        else:
            stars = _frame_stars(record)
            row['reason'] = _usable_frame(record, stars)
            if not row['reason']:
                size = int(record['shape'][0])
                for star in stars:
                    reason = _star_reason(star, stars, size)
                    if reason == '':
                        chosen.append((record, star))
                        row['n_used'] += 1
                    if star.get('_snr2r', 0.0) >= 30.0 or reason == '':
                        star_rows.append(
                            {
                                'image_id': frame['image_id'],
                                'index': star['index'],
                                'vmag': star['vmag'],
                                'v': star['v'],
                                'u': star['u'],
                                'snr_8px': star['_snr2r'],
                                'smear_px': star['smear_px'],
                                'reason': reason,
                            }
                        )
                if row['n_used'] == 0:
                    row['reason'] = 'frame_no_star_used'
        frame_rows.append(row)
    return chosen, frame_rows, star_rows


def _frame_cutouts(job: tuple[str, list[tuple[float, float]]]) -> list[FloatArray]:
    """Cut each star out of one raw frame (the pool worker).

    Parameters:
        job: The raw product's path and each star's ``(v, u)``.

    Returns:
        The ``(2 * HALF_PX + 1)``-square cutouts, centered on each star's nearest pixel.
    """
    path, places = job
    raw = np.asarray(VicarImage(path, strict=False).data_2d, dtype=np.float64)
    out = []
    for v, u in places:
        iv, iu = round(v), round(u)
        out.append(raw[iv - HALF_PX : iv + HALF_PX + 1, iu - HALF_PX : iu + HALF_PX + 1].copy())
    return out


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
    kept = values[np.abs(values - sky) <= 3.0 * max(float(np.std(values)), 0.5)]
    return sky, float(np.var(kept)), int(kept.size)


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

    Parameters:
        cutout: The raw cutout from :func:`_frame_cutouts`.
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
    sub = image[lo:hi, lo:hi]
    fit = fit_kernel_star(
        StarCutout(
            image=sub,
            valid=np.ones(sub.shape, dtype=bool),
            v=fix_v - lo,
            u=fix_u - lo,
            sky_var=sky_var,
            gain_e_per_dn=gain_e_per_dn,
        ),
        kernel,
        truncation_px=truncation_px,
    )
    if not fit.converged:
        return None
    cv, cu = fit.center_v + lo, fit.center_u + lo
    pixel_var = sky_var + np.clip(image, 0.0, None) / gain_e_per_dn
    ee, ee_var, rings, rings_var = _curves(
        image, cv, cu, pixel_var=pixel_var, sky_mean_var=sky_var / max(n_sky, 1)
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
        ValueError: If the stars lie on fewer than 2 frames or ``n_boot`` is under 2, so
            the bootstrap cannot give an uncertainty.
    """
    ee = np.array([p.ee for p in profiles])
    rings = np.array([p.rings for p in profiles])
    w_ee = 1.0 / np.maximum(np.array([p.ee_var for p in profiles]), 1e-12)
    w_rings = 1.0 / np.maximum(np.array([p.rings_var for p in profiles]), 1e-18)
    frames: dict[str, list[int]] = defaultdict(list)
    for k, p in enumerate(profiles):
        frames[p.image_id].append(k)
    groups = list(frames.values())
    if len(groups) < 2 or n_boot < 2:
        raise ValueError(
            f'{len(groups)} frames and {n_boot} resamples cannot give a bootstrap error'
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


def _kernel(p: Sequence[float] | FloatArray) -> dict[str, float]:
    """Return the circular kernel of fitted parameters ``(sigma, w, r0, n)``."""
    sigma, w, r0, n = (float(x) for x in p)
    return {'sigma_v': sigma, 'sigma_u': sigma, 'w': w, 'r0': r0, 'n': n}


def fit_kernel_to_stack(
    profiles: Sequence[StarProfile],
    stack: Stack,
    w_ee: FloatArray,
    w_rings: FloatArray,
    *,
    start: dict[str, float],
    truncation_px: int,
) -> tuple[dict[str, float], dict[str, float], float]:
    """Fit the kernel's core sigma, wing fraction, Moffat radius, and index to a stack.

    The residuals are the stacked stars' ``ee`` (less the reference radius, where it is 1)
    and rings, less the kernel's stacked over the same stars, over the bootstrap
    uncertainties.

    Parameters:
        profiles: The stars.
        stack: Their stack.
        w_ee: Their ``ee`` weights.
        w_rings: Their ring weights.
        start: The starting kernel of the fit.
        truncation_px: The kernel's half-width in pixels.

    Returns:
        ``(kernel, errors, chi2_per_point)``, ``errors`` the formal one-sigma errors of
        ``sigma``, ``w``, ``r0``, and ``n`` scaled by the reduced chi-square.  The ``ee``
        values are cumulative and share pixels with the rings, so the formal errors
        understate the true ones.

    Raises:
        RuntimeError: If the fit does not converge.
    """

    def residuals(p: FloatArray) -> FloatArray:
        ee, rings = model_stack(_kernel(p), profiles, w_ee, w_rings, truncation_px=truncation_px)
        return _residuals(ee, rings, stack)

    p0 = np.array([start['sigma_v'], start['w'], start['r0'], start['n']])
    p0 = np.clip(p0, _FIT_LOWER, _FIT_UPPER)
    result = scipy.optimize.least_squares(
        residuals, p0, bounds=(_FIT_LOWER, _FIT_UPPER), diff_step=1e-3, x_scale='jac'
    )
    if not result.success:
        raise RuntimeError(f'the kernel fit did not converge: {result.message}')
    dof = max(result.fun.size - result.x.size, 1)
    reduced = float(np.sum(result.fun**2)) / dof
    covariance = np.linalg.pinv(result.jac.T @ result.jac) * reduced
    errors = np.sqrt(np.clip(np.diag(covariance), 0.0, None))
    return (
        _kernel(result.x),
        dict(zip(('sigma', 'w', 'r0', 'n'), (float(e) for e in errors), strict=True)),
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


def sim_kernel() -> tuple[dict[str, float], int]:
    """Return the simulator's narrow angle kernel and its half-width in pixels."""
    psf = instrument_entry(SIM_INSTRUMENT).psf
    k = psf.kernel
    if k is None:
        raise ValueError(f'{SIM_INSTRUMENT} lacks a PSF kernel')
    kernel = {'sigma_v': k.sigma_v, 'sigma_u': k.sigma_u, 'w': k.w, 'r0': k.r0, 'n': k.n}
    return kernel, int(psf.truncation_px)


def measure_profiles(
    records: Sequence[dict[str, Any]], *, workers: int
) -> tuple[list[StarProfile], list[dict[str, Any]], list[dict[str, Any]]]:
    """Select the stars, cut them out of their raw frames, and measure their profiles.

    Parameters:
        records: Frame records from ``measure``.
        workers: Frames read at once; at most 4 on the holdings share.

    Returns:
        ``(profiles, frame_rows, star_rows)``, a star whose center fit fails marked
        ``center_fit_failed`` in its row and left out of its frame's count.
    """
    chosen, frame_rows, star_rows = select_stars(records)
    kernel, truncation = sim_kernel()
    by_frame: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for record, star in chosen:
        by_frame[record['frame']['image_id']].append((record, star))
    jobs = [
        (pairs[0][0]['frame']['extra']['raw_path'], [(s['v'], s['u']) for _, s in pairs])
        for pairs in by_frame.values()
    ]
    with multiprocessing.get_context('spawn').Pool(workers) as pool:
        cutouts = pool.map(_frame_cutouts, jobs, chunksize=1)
    failed: set[tuple[str, int]] = set()
    profiles = []
    for (image_id, pairs), frame_cutouts in zip(by_frame.items(), cutouts, strict=True):
        for (record, star), cutout in zip(pairs, frame_cutouts, strict=True):
            profile = star_profile(
                cutout,
                star,
                image_id=image_id,
                gain_e_per_dn=float(record['gain_e_per_dn']),
                kernel=kernel,
                truncation_px=truncation,
            )
            if profile is None:
                failed.add((image_id, int(star['index'])))
            else:
                profiles.append(profile)
    for row in star_rows:
        if (row['image_id'], int(row['index'])) in failed:
            row['reason'] = 'center_fit_failed'
    for row in frame_rows:
        row['n_used'] -= sum(1 for image_id, _ in failed if image_id == row['image_id'])
        if not row['reason'] and row['n_used'] == 0:
            row['reason'] = 'frame_no_star_used'
    return profiles, frame_rows, star_rows


def _kernel_report(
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


def _plot(path: Path, stack: Stack, models: dict[str, dict[str, Any]]) -> None:
    """Write the stars' stacked wing and encircled light against each kernel's.

    Parameters:
        path: The PNG to write.
        stack: The stars' stack.
        models: Each kernel's report by label.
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
        for (label, report), color in zip(models.items(), ('tab:blue', 'tab:red'), strict=False):
            axis.plot(radii, report[key], '-', color=color, label=label)
        axis.set(xscale='log', yscale=yscale, xlabel='radius (px)', ylabel=ylabel)
        axis.grid(True, which='both', alpha=0.3)
        axis.legend()
    axes[0].set_title(f'NAC wing: {stack.n_stars} stars on {stack.n_frames} frames')
    axes[1].set_title('Encircled light')
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    """Write rows to CSV, the first row's keys as the header."""
    with path.open('w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def _main_fit(args: argparse.Namespace) -> None:
    """Run the ``fit`` subcommand: write the tables, the summary, and the plot.

    A frame measured again after an error keeps its measurement.

    Parameters:
        args: The parsed arguments.
    """
    by_id: dict[str, dict[str, Any]] = {}
    for line in args.records.open():
        record = json.loads(line)
        if 'error' not in record or record['frame']['image_id'] not in by_id:
            by_id[record['frame']['image_id']] = record
    records = list(by_id.values())
    out: Path = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    profiles, frame_rows, star_rows = measure_profiles(records, workers=args.workers)
    if not profiles:
        raise ValueError('no star qualifies for the wing measurement')
    used = {(p.image_id, p.index): p for p in profiles}
    for row in star_rows:
        p = used.get((row['image_id'], int(row['index'])))
        row['center_v'] = '' if p is None else round(p.center_v - p.fix_v, 3)
        row['center_u'] = '' if p is None else round(p.center_u - p.fix_u, 3)
    _write_csv(out / 'frames.csv', frame_rows)
    _write_csv(out / 'stars.csv', star_rows)
    stack, w_ee, w_rings = stack_profiles(profiles, n_boot=args.bootstrap)
    current, truncation = sim_kernel()
    fitted, errors, _ = fit_kernel_to_stack(
        profiles, stack, w_ee, w_rings, start=current, truncation_px=truncation
    )
    models = {
        label: _kernel_report(kernel, profiles, stack, w_ee, w_rings, truncation_px=truncation)
        for label, kernel in (('simulator kernel', current), ('fitted kernel', fitted))
    }
    i8, i12 = EE_RADII_PX.index(8.0), EE_RADII_PX.index(12.0)
    fix_error = [math.hypot(p.center_v - p.fix_v, p.center_u - p.fix_u) for p in profiles]

    def median(name: str) -> float:
        """Return the median of one profile field over the stars."""
        return float(np.nanmedian([getattr(p, name) for p in profiles]))

    stars = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in vars(stack).items()}
    stars.update(
        ratio_8_4=float(stack.ee[i8]),
        ratio_8_4_err=float(stack.ee_err[i8]),
        ratio_12_8=float(stack.ee[i12] / stack.ee[i8]),
        realism_ee50_ee80_fitted_center=[median('ee50'), median('ee80')],
        realism_ee50_ee80_fix_place=[median('ee50_fix'), median('ee80_fix')],
        fix_error_rms_px=float(np.sqrt(np.mean(np.square(fix_error)))),
    )
    summary = {
        'ee_radii_px': list(EE_RADII_PX),
        'ring_radii_px': RING_RADII_PX.tolist(),
        'stars': stars,
        'kernels': models,
        'fitted_kernel_errors': errors,
    }
    (out / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    _plot(out / 'wing.png', stack, models)
    print(json.dumps({k: v for k, v in summary.items() if k != 'kernels'}, indent=1))
    for label, report in models.items():
        print(label, json.dumps({k: v for k, v in report.items() if k not in ('ee', 'rings')}))


def main() -> None:
    """Measure narrow angle star fields, or fit the PSF wing from the measurements."""
    parser = argparse.ArgumentParser(description=(__doc__ or '').splitlines()[0])
    sub = parser.add_subparsers(dest='command', required=True)
    m = sub.add_parser('measure', help='Measure frames into a JSON-lines file (resumes)')
    m.add_argument('out', type=Path)
    m.add_argument('--per-group', type=int, default=20)
    m.add_argument('--workers', type=int, default=4, help='At most 4 on the holdings share')
    f = sub.add_parser('fit', help='Measure the stars and fit the kernel')
    f.add_argument('records', type=Path)
    f.add_argument('out_dir', type=Path)
    f.add_argument('--workers', type=int, default=4, help='At most 4 on the holdings share')
    f.add_argument('--bootstrap', type=int, default=400)
    args = parser.parse_args()
    if args.command == 'measure':
        frames = nac_frames(FCPath(os.environ['PDS3_HOLDINGS_DIR']), per_group=args.per_group)
        run_frames(frames, measure, args.out, workers=args.workers)
    else:
        _main_fit(args)


if __name__ == '__main__':
    main()
