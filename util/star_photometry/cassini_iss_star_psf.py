"""Measure a Cassini ISS camera's star PSF wing on real star fields.

The simulator's PSF of each camera (``psf.kernel`` of ``coiss_nac`` or ``coiss_wac``) is a
Gaussian core plus a wing; this program measures one camera's wing on that camera's real
stars and fits kernels with a Moffat wing and with a power-law wing to them.  ``--camera``
chooses the camera, and the camera's star cuts are its entry in :data:`CUTS`.

**Frames.**  ``measure`` draws the camera's full-resolution sky frames through the filter
combination of ``--filter`` (``CL1+CL2`` by default) with the sampler of
:mod:`util.star_photometry.cassini_iss_star_zero_points` (seed 1294, so the zero-point
frames of the default clear-filter sample are among them) and measures each with that
program's frame measurement: the pointing fixed on the frame's own stars, and each
catalog star's place, smear, blend, and aperture sums.

**Stars.**  ``fit`` keeps the frames accepted by the zero-point fit's frame rules and, on
them, the stars that are clean by its rules (unblended, clear of bodies and rings,
unsmeared, on data) and pass the camera's :class:`WingCuts`: a flux SNR within 8 px, a
predicted smear, a brightest pixel under a fraction of saturation, a magnitude margin over
every catalog neighbor within an inner radius, and another over every neighbor within
:data:`OUTER_ISOLATION_PX`.  A star also lies at least :func:`edge_margin_px` from the
frame's edges (so that the record lists every catalog star within ``OUTER_ISOLATION_PX``
of it), and every pixel of its cutout holds data (a pixel of an unread row reads exactly
zero).  ``frames.csv`` lists
every frame with the reason it was left out, or an empty reason when it was used;
``stars.csv`` lists every star on an accepted frame that was used, or that is clean by the
zero-point fit's rules and measured at an SNR of :data:`TABLE_MIN_SNR` or more, with its
reason.

**Profiles.**  Each star's encircled light and wing rings are measured about its own fitted
center, with hits and fainter neighbors replaced, by :mod:`util.star_photometry.star_wing`.
The stack is the weighted mean over stars; its uncertainty is the scatter of bootstrap
resamples of whole frames, since the stars of one frame share its sky and pointing.

**Fit.**  Two kernels are fitted to the stacked curves, the model stacked over the same
stars with the same weights: the core sigma and wing fraction with a Moffat wing's radius
and index, and with a power-law wing's index and inner and outer radii.  Each star's
center is fitted with the camera's entry of :data:`CENTER_KERNELS`, held fixed, so the
measured profiles do not move with the simulator's entry.
The wing's level (the ring at 6 to 8 px) and slope (the power-law index of the rings from 4
to 16 px) are reported, with bootstrap uncertainties for the stars, in ``summary.json``
beside ``frames.csv``, ``stars.csv``, and the plot ``wing.png``.

**Registration.**  The encircled-energy radii of the simulator-realism comparison
(:func:`util.star_photometry.star_field.encircled_energy_radii`, 8 px, 16 bins) are taken
on each star at its fitted center and at its place from the pointing fix, and on kernel
stars whose centers are moved by a Gaussian error of :data:`REGISTRATION_SIGMAS_PX` on
each axis.  The comparison shows how much a pointing offset's error widens the profile
of a star placed by it.  A difference between cohorts measured on other frames does not
bound registration error.

Usage::

    python -m util.star_photometry.cassini_iss_star_psf measure OUT.jsonl --camera WAC
        [--per-group 20]
    python -m util.star_photometry.cassini_iss_star_psf fit RECORDS.jsonl OUT_DIR --camera WAC
        [--bootstrap 400]
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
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
    PARAMS,
    SIM_INSTRUMENT,
    _clean,
    _frame_stars,
    _usable_frame,
    cassini_frames,
    measure,
)
from util.star_photometry.frame_measure import run_frames
from util.star_photometry.star_field import encircled_energy_radii, kernel_star_image
from util.star_photometry.star_wing import (
    EE_RADII_PX,
    HALF_PX,
    REALISM_N_BINS,
    REALISM_R_MAX_PX,
    REFERENCE_RADIUS_PX,
    RING_RADII_PX,
    SKY_OUTER_PX,
    StarProfile,
    model_curves,
    star_profile,
    wing_level_and_slope,
)
from vicar import VicarImage
from vicar.vicarlabel import VicarError

from spindoctor.sim.instruments.catalog import instrument_entry

__all__ = [
    'CAMERAS',
    'CENTER_KERNELS',
    'CUTS',
    'MIN_BOOTSTRAP',
    'MIN_EE_VAR',
    'MIN_RING_VAR',
    'OUTER_ISOLATION_PX',
    'POWER_LAW_START',
    'REGISTRATION_SIGMAS_PX',
    'TABLE_MIN_SNR',
    'Stack',
    'WingCuts',
    'camera_frames',
    'edge_margin_px',
    'fit_kernel_to_stack',
    'main',
    'registration_widening',
    'select_stars',
    'stack_profiles',
]

FloatArray = NDArray[np.float64]

#: The cameras measured.
CAMERAS = ('NAC', 'WAC')

#: The readout mode measured: full resolution, the kernel's own pixels.
MODE = 'FULL'

#: The DN of a pixel the product does not hold; the reader fills unread rows with it.
MISSING_DN = 0.0

#: The least flux SNR within 8 px that puts an unused clean star in ``stars.csv``.
TABLE_MIN_SNR = 30.0

#: A catalog neighbor whose light lands in a star's outer rings or its sky annulus is
#: checked against :attr:`WingCuts.outer_isolation_dmag`.
OUTER_ISOLATION_PX = SKY_OUTER_PX


@dataclass(frozen=True)
class WingCuts:
    """One camera's star cuts, each chosen on that camera's own stars.

    Attributes:
        min_snr: The least flux SNR within 8 px that a star needs to be used.
        max_smear_px: The largest predicted smear (pixels) that a used star may have.
        max_peak_fraction: A star's brightest pixel, less the sky, stays under this
            fraction of saturation.
        isolation_px: A catalog neighbor within this distance (pixels) ...
        isolation_dmag: ... leaves a star out unless it is this many magnitudes fainter.
        outer_isolation_dmag: A neighbor within :data:`OUTER_ISOLATION_PX` leaves a star
            out unless it is this many magnitudes fainter.
    """

    min_snr: float
    max_smear_px: float
    max_peak_fraction: float
    isolation_px: float
    isolation_dmag: float
    outer_isolation_dmag: float


#: The cuts by camera.
CUTS: dict[str, WingCuts] = {
    # NAC: of the 423 stars that passed the other cuts, measured with hits replaced, the
    # outer rings (16 to 32 px) lay more than 3 robust sigmas high for 5 of the 59 stars
    # with a neighbor at 24 to 46 px brighter than themselves, and for 1 of the 364 others.
    # The outer margin of 1 magnitude allows for the catalog magnitude differing from the
    # clear-filter brightness.  A fainter neighbor's core stands out of its ring and is
    # replaced with the hits.
    'NAC': WingCuts(
        min_snr=100.0,
        max_smear_px=0.5,
        max_peak_fraction=0.6,
        isolation_px=24.0,
        isolation_dmag=6.0,
        outer_isolation_dmag=1.0,
    ),
    # WAC: chosen on the 10,241 stars of 239 frames that passed the other rules at an SNR of
    # 30 or more, stacked by class, where the median star has 94 catalog stars within 46 px.
    # With an inner margin of 2 magnitudes, the ring at 4 to 5 px falls from 720e-6 at SNR
    # 200 to 400 to 640e-6 at SNR 400 to 800, since a faint star's neighbor may stay under
    # the replacement threshold; with 4 magnitudes both bins give 678e-6.  At SNR 100 to 200
    # that ring lies 6 sigma higher than at SNR 200 to 400, so the least SNR is 200.  Stars
    # whose peak reaches 60% to 75% of saturation stack within 2.5 sigma of those below 60%
    # from 4 to 24 px, and those at 75% to 90% lie 8 sigma lower at 8 to 10 px, so the peak
    # limit is 75%.  With those cuts, stars whose brightest neighbor at 24 to 46 px is
    # brighter than themselves stack below zero beyond 10 px, those at 1 to 2 magnitudes
    # fainter beyond 20 px, and those at 2 to 3 magnitudes at -9e-6 +- 1e-6 at 24 to 32 px
    # (the 77 stars at 0 to 1 magnitudes stack above zero).  Those at 3 magnitudes or more
    # stack above zero at every ring, so the outer margin is 3 magnitudes.
    'WAC': WingCuts(
        min_snr=200.0,
        max_smear_px=0.5,
        max_peak_fraction=0.75,
        isolation_px=24.0,
        isolation_dmag=4.0,
        outer_isolation_dmag=3.0,
    ),
}


def edge_margin_px(camera: str) -> int:
    """Return the margin (pixels) from the frame's edges that a camera's star needs.

    The frame measurement records stars only outside a border, so a star needs that border
    plus :data:`OUTER_ISOLATION_PX` for every catalog star near it to lie in the record,
    where the isolation check sees it.

    Parameters:
        camera: ``'NAC'`` or ``'WAC'``.

    Returns:
        The margin, at least the cutout's half-size.
    """
    return max(HALF_PX, PARAMS[camera, 1].edge_px + int(OUTER_ISOLATION_PX))


#: The columns of ``frames.csv`` and ``stars.csv``, which an empty selection keeps.
FRAME_FIELDS = ('image_id', 'gain', 'texp', 'n_used', 'reason')
STAR_FIELDS = (
    'image_id',
    'index',
    'vmag',
    'v',
    'u',
    'snr_8px',
    'smear_px',
    'reason',
    'center_v',
    'center_u',
    'n_replaced',
)

#: The fewest bootstrap resamples whose scatter is taken as an uncertainty.
MIN_BOOTSTRAP = 20

#: The smallest variances (squared units) of a star's encircled light and of its rings
#: that set a stacking weight, so a star with a zero variance cannot take an unbounded weight.
MIN_EE_VAR = 1e-12
MIN_RING_VAR = 1e-18

#: The per-axis registration errors (pixels) whose widening is measured.
REGISTRATION_SIGMAS_PX = (0.25, 0.5, 1.0)

#: The kernel that fits each star's center, by camera: each camera's cohort-fitted kernel,
#: fitted by the realism match to the library cohort's encircled-energy radii.
CENTER_KERNELS = {
    'NAC': {'sigma_v': 0.70, 'sigma_u': 0.70, 'w': 0.12, 'r0': 3.0, 'n': 4.0},
    'WAC': {'sigma_v': 1.05, 'sigma_u': 1.05, 'w': 0.12, 'r0': 3.0, 'n': 4.0},
}

#: The starting power-law kernel of the fit.  A start with the wing's flat core wider than
#: about 1 px converges to a poorer minimum (chi-square 5.9 per point against 4.1), where the
#: wing's core sits outside the Gaussian's.
POWER_LAW_START = {
    'sigma_v': 0.74,
    'sigma_u': 0.74,
    'w': 0.6,
    'index': 2.7,
    'r_inner': 0.3,
    'r_outer': 20.0,
}

#: The fitted wing parameters of each form, after the core sigma and the wing fraction.
_WING_PARAMS = {'moffat': ('r0', 'n'), 'power_law': ('index', 'r_inner', 'r_outer')}

#: The lower and upper bounds of the fitted ``(sigma, w, *wing)`` of each form; a
#: power-law wing's outer radius is bounded above by the kernel's half-width.
_FIT_BOUNDS = {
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


def camera_frames(
    holdings: str | Path | FCPath, camera: str, *, per_group: int, filter_name: str = CLEAR
) -> list[Any]:
    """Return a camera's sampled full-resolution sky frames through one filter combination.

    Parameters:
        holdings: The PDS3 holdings root.
        camera: ``'NAC'`` or ``'WAC'``.
        per_group: The most frames drawn from one sampling group.
        filter_name: The filter combination sampled.

    Returns:
        The frames, as :class:`util.star_photometry.frame_measure.FrameInput`.
    """
    frames = cassini_frames(holdings, filters=frozenset([filter_name]), per_group=per_group)
    return [f for f in frames if f.camera == camera and f.mode == MODE]


def _star_reason(
    star: dict[str, Any],
    neighbors: Sequence[dict[str, Any]],
    size: int,
    camera: str,
    cuts: WingCuts,
) -> str:
    """Return why a star is left out of the wing measurement, or ``''`` when it is used.

    Parameters:
        star: The star's record, from ``_frame_stars``.
        neighbors: Every catalog star of its frame.
        size: The frame's side, in pixels.
        camera: ``'NAC'`` or ``'WAC'``.
        cuts: The star cuts that apply.

    Returns:
        The first reason that applies, in the order of the checks.
    """
    if not _clean(star):
        for key in ('blended', 'smeared', '_saturated'):
            if star.get(key):
                return key.lstrip('_')
        off = star['conflict'] or star.get('no_data', True)
        return 'conflict_or_off_data' if off else 'unmeasured'
    if star['_snr2r'] < cuts.min_snr:
        return 'low_snr'
    if float(star['smear_px']) >= cuts.max_smear_px:
        return 'smear_over_limit'
    if star['raw_max'] - star['raw_sky'] >= cuts.max_peak_fraction * star['_saturation_dn']:
        return 'near_saturation'
    v, u = float(star['v']), float(star['u'])
    if min(v, u, size - 1 - v, size - 1 - u) < edge_margin_px(camera):
        return 'near_edge'
    outer = ''
    for other in neighbors:
        if other is star or other['index'] == star['index']:
            continue
        distance = math.hypot(float(other['v']) - v, float(other['u']) - u)
        dmag = float(other['vmag']) - float(star['vmag'])
        if distance < cuts.isolation_px and dmag < cuts.isolation_dmag:
            return 'neighbor'
        if distance < OUTER_ISOLATION_PX and dmag < cuts.outer_isolation_dmag:
            outer = 'outer_neighbor'
    return outer


def select_stars(
    records: Sequence[dict[str, Any]],
    camera: str,
    *,
    filter_name: str = CLEAR,
    cuts: WingCuts | None = None,
) -> tuple[list[tuple[dict[str, Any], dict[str, Any]]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Choose the frames and stars of the measurement, with a reason for each left out.

    Parameters:
        records: Frame records from ``measure``.
        camera: ``'NAC'`` or ``'WAC'``; a frame of the other camera is left out.
        filter_name: The filter combination; a frame through another is left out.
        cuts: The star cuts; the camera's entry in :data:`CUTS` when None.

    Returns:
        ``(chosen, frame_rows, star_rows)``: each chosen ``(record, star)`` pair, one row per
        frame, and one row for each star on an accepted frame that is chosen, or that is
        clean by the zero-point fit's rules and measured at an SNR of :data:`TABLE_MIN_SNR`
        or more.  Stars that are blended, saturated, smeared, or off data, and the stars of a
        frame that is left out, are not listed.
    """
    cuts = CUTS[camera] if cuts is None else cuts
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
        elif (
            frame['camera'] != camera
            or frame['mode'] != MODE
            or frame['filter_name'] != filter_name
        ):
            row['reason'] = 'frame_not_camera_full_filter'
        elif 'stars' not in record:
            row['reason'] = 'frame_fix_refused'
        else:
            stars = _frame_stars(record)
            row['reason'] = _usable_frame(record, stars)
            if not row['reason']:
                size = int(record['shape'][0])
                for star in stars:
                    reason = _star_reason(star, stars, size, camera, cuts)
                    if reason == '':
                        chosen.append((record, star))
                        row['n_used'] += 1
                    listed = _clean(star) and star.get('_snr2r', 0.0) >= TABLE_MIN_SNR
                    if listed or reason == '':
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


def _frame_cutouts(job: tuple[str, list[tuple[float, float]]]) -> list[FloatArray] | None:
    """Cut each star out of one raw frame (the pool worker).

    Parameters:
        job: The raw product's path and each star's ``(v, u)``.

    Returns:
        The ``(2 * HALF_PX + 1)``-square cutouts, centered on each star's nearest pixel, or
        None when the product cannot be opened or its data is not a 2-D image.
    """
    path, places = job
    try:
        raw = np.asarray(VicarImage(path, strict=False).data_2d, dtype=np.float64)
    except (OSError, VicarError):
        return None
    out = []
    for v, u in places:
        iv, iu = round(v), round(u)
        out.append(raw[iv - HALF_PX : iv + HALF_PX + 1, iu - HALF_PX : iu + HALF_PX + 1].copy())
    return out


def has_missing_pixel(cutout: FloatArray) -> bool:
    """Return whether a cutout holds a pixel the product does not (:data:`MISSING_DN`)."""
    return bool(np.any(cutout == MISSING_DN))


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
    return 'power_law' if all(k in kernel for k in _WING_PARAMS['power_law']) else 'moffat'


def _kernel(p: Sequence[float] | FloatArray, form: str) -> dict[str, float]:
    """Return the circular kernel of fitted parameters ``(sigma, w, *wing)``."""
    sigma, w, *wing = (float(x) for x in p)
    return {
        'sigma_v': sigma,
        'sigma_u': sigma,
        'w': w,
        **dict(zip(_WING_PARAMS[form], wing, strict=True)),
    }


def fit_kernel_to_stack(
    profiles: Sequence[StarProfile],
    stack: Stack,
    w_ee: FloatArray,
    w_rings: FloatArray,
    *,
    start: dict[str, float],
    truncation_px: int,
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
        start: The starting kernel of the fit, which sets the wing's form.
        truncation_px: The kernel's half-width in pixels.

    Returns:
        ``(kernel, errors, chi2_per_point)``, ``errors`` the formal one-sigma errors of
        ``sigma``, ``w``, and the wing's parameters scaled by the reduced chi-square.  The ``ee``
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
    names = ('sigma', 'w', *_WING_PARAMS[form])
    lower, upper = (np.array(b, dtype=np.float64) for b in _FIT_BOUNDS[form])
    if form == 'power_law':
        upper[-1] = float(truncation_px)

    def residuals(p: FloatArray) -> FloatArray:
        """Return the model-minus-data vector of the stack for ``(sigma, w, *wing)``."""
        ee, rings = model_stack(
            _kernel(p, form), profiles, w_ee, w_rings, truncation_px=truncation_px
        )
        return _residuals(ee, rings, stack)

    p0 = np.array([start['sigma_v'], start['w'], *(start[k] for k in _WING_PARAMS[form])])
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
        _kernel(result.x, form),
        dict(zip(names, (float(e) for e in errors), strict=True)),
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


def sim_kernel(camera: str) -> tuple[dict[str, float], int]:
    """Return the simulator's kernel of a camera (``'NAC'`` or ``'WAC'``) and its half-width."""
    name = SIM_INSTRUMENT[camera]
    psf = instrument_entry(name).psf
    k = psf.kernel
    if k is None:
        raise ValueError(f'{name} lacks a PSF kernel')
    wing = {key: float(v) for key, v in dataclasses.asdict(k.wing).items() if key != 'form'}
    kernel = {'sigma_v': k.sigma_v, 'sigma_u': k.sigma_u, 'w': k.w, **wing}
    return kernel, int(psf.truncation_px)


def measure_profiles(
    records: Sequence[dict[str, Any]],
    camera: str,
    *,
    workers: int,
    filter_name: str = CLEAR,
    cuts: WingCuts | None = None,
) -> tuple[list[StarProfile], list[dict[str, Any]], list[dict[str, Any]]]:
    """Select the stars, cut them out of their raw frames, and measure their profiles.

    Parameters:
        records: Frame records from ``measure``.
        camera: ``'NAC'`` or ``'WAC'``.
        workers: Frames read at once; at most 4 on the holdings share.
        filter_name: The filter combination measured.
        cuts: The star cuts; the camera's entry in :data:`CUTS` when None.

    Returns:
        ``(profiles, frame_rows, star_rows)``, a star whose cutout holds a missing pixel marked
        ``missing_data`` in its row, one whose center fit fails marked ``center_fit_failed``,
        and each star of a frame whose product cannot be read marked ``frame_unreadable``,
        each left out of its frame's count.
    """
    chosen, frame_rows, star_rows = select_stars(
        records, camera, filter_name=filter_name, cuts=cuts
    )
    _, truncation = sim_kernel(camera)
    by_frame: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for record, star in chosen:
        by_frame[record['frame']['image_id']].append((record, star))
    jobs = [
        (pairs[0][0]['frame']['extra']['raw_path'], [(s['v'], s['u']) for _, s in pairs])
        for pairs in by_frame.values()
    ]
    with multiprocessing.get_context('spawn').Pool(workers) as pool:
        cutouts = pool.map(_frame_cutouts, jobs, chunksize=1)
    failed: dict[tuple[str, int], str] = {}
    profiles = []
    unreadable: set[str] = set()
    for (image_id, pairs), frame_cutouts in zip(by_frame.items(), cutouts, strict=True):
        if frame_cutouts is None:
            unreadable.add(image_id)
            for _, star in pairs:
                failed[(image_id, int(star['index']))] = 'frame_unreadable'
            continue
        for (record, star), cutout in zip(pairs, frame_cutouts, strict=True):
            key = (image_id, int(star['index']))
            if has_missing_pixel(cutout):
                failed[key] = 'missing_data'
                continue
            profile = star_profile(
                cutout,
                star,
                image_id=image_id,
                gain_e_per_dn=float(record['gain_e_per_dn']),
                kernel=CENTER_KERNELS[camera],
                truncation_px=truncation,
            )
            if profile is None:
                failed[key] = 'center_fit_failed'
            else:
                profiles.append(profile)
    for row in star_rows:
        reason = failed.get((row['image_id'], int(row['index'])))
        if reason:
            row['reason'] = reason
    for row in frame_rows:
        row['n_used'] -= sum(1 for image_id, _ in failed if image_id == row['image_id'])
        if not row['reason'] and row['image_id'] in unreadable:
            row['reason'] = 'frame_unreadable'
        elif not row['reason'] and row['n_used'] == 0:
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


def _plot(path: Path, camera: str, stack: Stack, models: dict[str, dict[str, Any]]) -> None:
    """Write the stars' stacked wing and encircled light against each kernel's.

    Parameters:
        path: The PNG to write.
        camera: ``'NAC'`` or ``'WAC'``, for the title.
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
        # The fitted kernels lie on the simulator kernel at this scale, so the figure draws
        # the cohort-fitted kernel and the simulator kernel only.
        for label, color in (('tuned kernel', 'tab:blue'), ('simulator kernel', 'tab:red')):
            axis.plot(radii, models[label][key], '-', color=color, label=label)
        axis.set(xscale='log', yscale=yscale, xlabel='radius (px)', ylabel=ylabel)
        axis.grid(True, which='both', alpha=0.3)
        axis.legend()
    # Outer rings near zero would stretch the log axis down to the noise.
    axes[0].set_ylim(bottom=0.5 * min(min(report['rings']) for report in models.values()))
    axes[0].set_title(f'{camera} wing: {stack.n_stars} stars on {stack.n_frames} frames')
    axes[1].set_title('Encircled light')
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _write_csv(path: Path, rows: Sequence[dict[str, Any]], *, fields: Sequence[str]) -> None:
    """Write rows to CSV under a header of ``fields``, which an empty table keeps."""
    with path.open('w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fields), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def _finite_or_none(value: Any) -> Any:
    """Return a summary with every non-finite float replaced by None, for strict JSON."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _finite_or_none(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_finite_or_none(v) for v in value]
    return value


def _main_fit(args: argparse.Namespace) -> None:
    """Run the ``fit`` subcommand: write the tables, the summary, and the plot.

    A frame measured again after an error keeps its measurement.

    Parameters:
        args: The parsed arguments.
    """
    cuts = CUTS[args.camera]
    if args.min_snr is not None:
        cuts = dataclasses.replace(cuts, min_snr=args.min_snr)
    by_id: dict[str, dict[str, Any]] = {}
    with args.records.open() as records_file:
        for line in records_file:
            record = json.loads(line)
            if 'error' not in record or record['frame']['image_id'] not in by_id:
                by_id[record['frame']['image_id']] = record
    records = [by_id[image_id] for image_id in sorted(by_id)]
    out: Path = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    profiles, frame_rows, star_rows = measure_profiles(
        records, args.camera, workers=args.workers, filter_name=args.filter, cuts=cuts
    )
    used = {(p.image_id, p.index): p for p in profiles}
    for row in star_rows:
        p = used.get((row['image_id'], int(row['index'])))
        row['center_v'] = '' if p is None else round(p.center_v - p.fix_v, 3)
        row['center_u'] = '' if p is None else round(p.center_u - p.fix_u, 3)
        row['n_replaced'] = '' if p is None else p.n_replaced
    # A failed fit must not leave an earlier run's summary and plot beside the new tables.
    for stale in ('summary.json', 'wing.png'):
        (out / stale).unlink(missing_ok=True)
    _write_csv(out / 'frames.csv', frame_rows, fields=FRAME_FIELDS)
    _write_csv(out / 'stars.csv', star_rows, fields=STAR_FIELDS)
    if not profiles:
        raise ValueError(
            'no star qualifies for the wing measurement; see the tables in ' + str(out)
        )
    stack, w_ee, w_rings = stack_profiles(profiles, n_boot=args.bootstrap)
    current, truncation = sim_kernel(args.camera)
    center = CENTER_KERNELS[args.camera]
    fits = {
        form: fit_kernel_to_stack(
            profiles, stack, w_ee, w_rings, start=start, truncation_px=truncation
        )
        for form, start in (('moffat', center), ('power_law', POWER_LAW_START))
    }
    models = {
        label: _kernel_report(kernel, profiles, stack, w_ee, w_rings, truncation_px=truncation)
        for label, kernel in (
            ('tuned kernel', center),
            ('simulator kernel', current),
            ('fitted kernel', fits['moffat'][0]),
            ('fitted power-law kernel', fits['power_law'][0]),
        )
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
        replaced_px_median=median('n_replaced'),
    )
    summary = {
        'ee_radii_px': list(EE_RADII_PX),
        'ring_radii_px': RING_RADII_PX.tolist(),
        'stars': stars,
        'kernels': models,
        'fitted_kernel_errors': fits['moffat'][1],
        'fitted_power_law_kernel_errors': fits['power_law'][1],
    }
    safe = _finite_or_none(summary)
    (out / 'summary.json').write_text(json.dumps(safe, indent=1, allow_nan=False) + '\n')
    _plot(out / 'wing.png', args.camera, stack, models)
    print(json.dumps({k: v for k, v in safe.items() if k != 'kernels'}, indent=1, allow_nan=False))
    for label, report in safe['kernels'].items():
        shown = {k: v for k, v in report.items() if k not in ('ee', 'rings')}
        print(label, json.dumps(shown, allow_nan=False))


def main() -> None:
    """Measure a camera's star fields, or fit its PSF wing from the measurements."""
    parser = argparse.ArgumentParser(description=(__doc__ or '').splitlines()[0])
    sub = parser.add_subparsers(dest='command', required=True)
    m = sub.add_parser('measure', help='Measure frames into a JSON-lines file (resumes)')
    m.add_argument('out', type=Path)
    m.add_argument('--camera', choices=CAMERAS, required=True)
    m.add_argument('--per-group', type=int, default=20)
    m.add_argument('--filter', default=CLEAR, help='Filter combination, e.g. CL1+IR3')
    m.add_argument('--workers', type=int, default=4, help='At most 4 on the holdings share')
    f = sub.add_parser('fit', help='Measure the stars and fit the kernel')
    f.add_argument('records', type=Path)
    f.add_argument('out_dir', type=Path)
    f.add_argument('--camera', choices=CAMERAS, required=True)
    f.add_argument('--filter', default=CLEAR, help='Filter combination of the records')
    f.add_argument('--min-snr', type=float, help="Replaces the camera's least flux SNR")
    f.add_argument('--workers', type=int, default=4, help='At most 4 on the holdings share')
    f.add_argument('--bootstrap', type=int, default=400)
    args = parser.parse_args()
    if args.command == 'measure':
        holdings = FCPath(os.environ['PDS3_HOLDINGS_DIR'])
        frames = camera_frames(
            holdings, args.camera, per_group=args.per_group, filter_name=args.filter
        )
        run_frames(frames, measure, args.out, workers=args.workers)
    else:
        _main_fit(args)


if __name__ == '__main__':
    main()
