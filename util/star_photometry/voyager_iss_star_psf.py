"""Measure a Voyager ISS camera's star PSF wing, and its zero point's factors, on raw frames.

The simulator's PSF of each Voyager camera (``psf.kernel`` of ``vgiss_2_nac`` or
``vgiss_2_wac``) is a Gaussian core plus a wing.  ``fit`` measures one camera's wing on that
camera's real stars and fits kernels with a Moffat wing and with a power-law wing to them;
``stretch`` measures the GEOMED resample's stretch, which carries a raw kernel and a raw
aperture sum to the GEOMED grid rendered by the simulator.

**Product.**  The stars are measured on the raw product (``*_RAW.IMG``, 800 x 800 8-bit DN),
the vidicon's own signal before any resampling.  The archive's despike step, which makes the
cleaned product (the source of the calibrated and GEOMED products), takes the sharp core of a
faint star for a spike, so the light within the 4 px reference radius, the divisor of every
profile, would be short there; and the GEOMED resample stretches the frame by a factor that
varies over it and blurs it with its bilinear interpolation.  A pixel changed by the cleaning
outside :data:`REFERENCE_RADIUS_PX` held a spike, so it is left out, and so are the pixels
within :data:`util.star_photometry.voyager_iss_star_limits.RESEAU_MASK_PX` of a reseau mark
(``*_RESLOC.TAB``) and the pixels that read zero.  The vidicon has no electron domain, so a
star's noise is its sky's own (:data:`VIDICON_GAIN_E_PER_DN`).

**Frames and stars.**  The frames are the records of
:mod:`util.star_photometry.voyager_iss_star_limits` runs whose pointing fix was accepted
and whose catalog search ran to its requested depth (not ``budget_reached``), of one
spacecraft and camera, through one filter, exposed at most
:attr:`WingCuts.max_texp_s`.  Each catalog star is carried to the raw frame by the frame's
``*_GEOMA.TAB`` tiepoints.  A star is used when it was detected and is not blended,
saturated, in conflict, occluded, or off the data; when it passes the camera's
:class:`WingCuts` (its peak above the sky, and a magnitude margin over every catalog neighbor
within an inner and an outer radius); when its cutout lies inside the raw frame; and when no
reseau mark lies within :data:`RESEAU_CLEAR_PX`, so the light within the reference radius is
the star's own.  ``frames.csv`` lists every frame with the reason it was left out, or an empty
reason when it was used; ``stars.csv`` lists every detected star of a used frame with its
reason, or an empty reason when it was used.

**Profiles and fit.**  Each star's encircled light and wing rings are measured about its own
fitted center by :mod:`util.star_photometry.star_wing`, with the camera's kernel of the earlier
raw fit (:data:`CENTER_KERNELS`) placing the center, and stacked with frame-bootstrap
uncertainties.  Kernels with a Moffat wing and with a power-law wing are fitted to the stack
with the simulator's half-width in raw pixels (:data:`TRUNCATION_RAW_PX`), and the form is
chosen by :func:`adopted_form`.  Each star's 6 px over 3 px aperture sum, less the median of
an 8 to 13 px annulus, is also taken about its fitted center and about its place from the
frame's GEOMED pointing, the measure the star-limit records carry.

**Zero point.**  A Voyager 2 zero point is a raw-pixel sum in a 6 px aperture less the median
of an 8 to 13 px annulus; the simulator draws the whole light of a star on the GEOMED grid.
:func:`aperture_factor` is the factor from the first to the total of a kernel truncated as the
simulator truncates it, and the area factor is the square of the frame's median stretch
(``stretch``).

Usage::

    python -m util.star_photometry.voyager_iss_star_psf fit OUT_DIR RECORDS.jsonl ...
        --camera NAC [--filter CLEAR] [--max-texp S] [--bootstrap 400] [--workers 2]
    python -m util.star_photometry.voyager_iss_star_psf stretch OUT.json [--per-camera 40]
    python -m util.star_photometry.voyager_iss_star_psf response OUT_DIR --camera NAC
        [--filter CLEAR]

**Response at high signal.**  ``response`` reads the ``stars.csv`` and ``frames.csv`` of a
``fit`` run in ``OUT_DIR`` and measures, on the raw product, every star whose reason is empty
or ``peak_out_of_range`` (an isolated star, whatever its peak) in one filter: its peak above
the sky (the brightest pixel within 2.5 px), its 3 px and its 6 px aperture sum, each less
the median of the 8 to 13 px annulus.  A star's linear prediction is
``exposure * 10**(-0.4 * vmag)`` times a rate, taken for each measure as the median over the
stars whose peak lies in :data:`RESPONSE_LINEAR_PEAK_DN`.  Observed over predicted, binned by the
predicted peak, is the camera's response to a point source (:func:`response_summary`);
``response.csv`` lists the stars and ``response.json`` the summary.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import itertools
import json
import math
import multiprocessing
import os
import warnings
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy.stats
from numpy.typing import NDArray
from pdstable import PdsTable
from util.cohort_curation.pdsmeta import _label_widened_to_formats
from util.star_photometry.star_field import aperture_photometry, kernel_star_image
from util.star_photometry.star_wing import (
    EE_RADII_PX,
    HALF_PX,
    REFERENCE_RADIUS_PX,
    RING_RADII_PX,
    SKY_INNER_PX,
    SKY_OUTER_PX,
    WING_PARAMS,
    StarProfile,
    finite_or_none,
    fit_kernel_to_stack,
    kernel_report,
    plot_wing,
    stack_profiles,
    star_profile,
    write_csv,
)
from util.star_photometry.voyager_iss_star_limits import (
    _CLEANED,
    _GEOMA,
    _GEOMED,
    _RAW,
    _RESLOC,
    PARAMS,
    RESEAU_MASK_PX,
    VOLUME_SETS,
    _image,
    geoma_map,
    geomed_stretch_grid,
    reseau_mask,
)

__all__ = [
    'CAMERAS',
    'CENTER_KERNELS',
    'CUTS',
    'POWER_LAW_START',
    'RESEAU_CLEAR_PX',
    'RESPONSE_LINEAR_PEAK_DN',
    'TRUNCATION_RAW_PX',
    'VIDICON_GAIN_E_PER_DN',
    'WingCuts',
    'adopted_form',
    'aperture_factor',
    'aperture_ratio',
    'main',
    'replaces_current',
    'star_reason',
    'stretch_summary',
]

FloatArray = NDArray[np.float64]

#: The peaks, in DN above the sky, of the stars that set the linear rate of the response.
RESPONSE_LINEAR_PEAK_DN = (15.0, 50.0)

#: Edges of the bins of the predicted peak, in DN, of the response summary.
RESPONSE_PREDICTED_EDGES_DN = (0.0, 50.0, 100.0, 150.0, 250.0, 400.0, 1000.0, math.inf)

#: Reasons of a star that is isolated and measured whatever its peak.
RESPONSE_REASONS = ('', 'peak_out_of_range')

RESPONSE_FIELDS = ('image_id', 'vmag', 'texp', 'peak_dn', 'ap3_dn', 'ap6_dn', 'sky_dn')

#: The cameras measured.
CAMERAS = ('NAC', 'WAC')

#: The spacecraft whose frames are measured; Voyager 1's star frames too rarely lock.
SPACECRAFT = '2'

#: The simulator's kernel half-width, 16 GEOMED pixels, in raw pixels at the frame's median
#: stretch of 1.175 to 1.180 GEOMED pixels per raw pixel.
TRUNCATION_RAW_PX = 14

#: A gain so large that a star's shot noise is negligible: the vidicon has no electron
#: domain, so a star's noise is its sky's own.
VIDICON_GAIN_E_PER_DN = 1.0e6

#: A star needs every reseau mark this far (raw pixels) from it, so that no masked pixel lies
#: within the reference radius.
RESEAU_CLEAR_PX = REFERENCE_RADIUS_PX + RESEAU_MASK_PX

#: The raw frame's side (pixels).
RAW_SIZE = 800


@dataclass(frozen=True)
class WingCuts:
    """One camera's star cuts.

    Attributes:
        max_texp_s: The longest exposure (seconds) of a frame used.
        min_peak_dn: The least peak above the sky (DN) of a star used ...
        max_peak_dn: ... and the most, where the vidicon responds linearly.
        isolation_px: A catalog neighbor within this distance (raw pixels) ...
        isolation_dmag: ... leaves a star out unless it is this many magnitudes fainter.
        outer_isolation_dmag: A neighbor within the sky annulus's outer radius leaves a star
            out unless it is this many magnitudes fainter.
    """

    max_texp_s: float
    min_peak_dn: float
    max_peak_dn: float
    isolation_px: float
    isolation_dmag: float
    outer_isolation_dmag: float


#: The cuts by camera.  The exposure limit is that of the earlier raw kernel fit's frames
#: (15.36 s): the star-limit records' narrow angle frames of 100 s and longer hold stars of
#: GEOMED sigma near 3.6 px, smeared by the platform's motion.  The peak range is the fit's,
#: 15 to 100 DN, below the 140 to 200 DN where the vidicon compresses.  A neighbor within
#: 24 px must be 3 magnitudes fainter, as within the fit's 14 px; one within the sky
#: annulus's outer radius 1 magnitude fainter, where its core stands out of its ring and is
#: replaced with the hits.
CUTS: dict[str, WingCuts] = {
    camera: WingCuts(
        max_texp_s=16.0,
        min_peak_dn=15.0,
        max_peak_dn=100.0,
        isolation_px=24.0,
        isolation_dmag=3.0,
        outer_isolation_dmag=1.0,
    )
    for camera in CAMERAS
}

#: The kernel that fits each star's center, in raw pixels: each camera's kernel of the
#: earlier raw fit (#1259), held fixed so the measured profiles do not move with the fit.
CENTER_KERNELS = {
    'NAC': {'sigma_v': 0.679, 'sigma_u': 0.679, 'w': 0.093, 'r0': 2.0, 'n': 3.0},
    'WAC': {'sigma_v': 0.643, 'sigma_u': 0.643, 'w': 0.604, 'r0': 2.0, 'n': 5.0},
}

#: The starting power-law kernel of the fit, in raw pixels.
POWER_LAW_START = {
    'sigma_v': 0.65,
    'sigma_u': 0.65,
    'w': 0.3,
    'index': 3.0,
    'r_inner': 1.0,
    'r_outer': 12.0,
}

#: The columns of ``frames.csv`` and ``stars.csv``.
FRAME_FIELDS = ('image_id', 'filter', 'texp', 'mode', 'target', 'n_used', 'reason')
STAR_FIELDS = (
    'image_id',
    'index',
    'vmag',
    'raw_v',
    'raw_u',
    'peak_dn',
    'reason',
    'center_dv',
    'center_du',
    'n_replaced',
    'ratio_6_3_center',
    'ratio_6_3_fix',
)


def star_reason(
    star: dict[str, Any],
    raw_vu: FloatArray,
    index: int,
    vmag: FloatArray,
    reseau_vu: FloatArray,
    cuts: WingCuts,
) -> str:
    """Return why a star is left out before its cutout is read, or ``''``.

    Parameters:
        star: The star's record.
        raw_vu: Every catalog star's raw ``(v, u)``, one row per star of the record.
        index: This star's row.
        vmag: Every catalog star's magnitude.
        reseau_vu: The reseau marks' raw ``(v, u)``.
        cuts: The camera's cuts.

    Returns:
        The reason, or ``''`` when the star goes on to its cutout.
    """
    for flag in ('blended', 'saturated', 'conflict', 'occluded', 'no_data'):
        if star.get(flag):
            return flag
    if not star.get('detected'):
        return 'not_detected'
    v, u = raw_vu[index]
    if not (math.isfinite(v) and math.isfinite(u)):
        return 'off_tiepoints'
    if min(v, u) < HALF_PX or max(v, u) > RAW_SIZE - 1 - HALF_PX:
        return 'near_edge'
    if np.any(np.hypot(reseau_vu[:, 0] - v, reseau_vu[:, 1] - u) < RESEAU_CLEAR_PX):
        return 'near_reseau'
    distance = np.hypot(raw_vu[:, 0] - v, raw_vu[:, 1] - u)
    distance[index] = np.inf
    margin = vmag - vmag[index]
    if np.any((distance < cuts.isolation_px) & (margin < cuts.isolation_dmag)):
        return 'neighbor'
    if np.any((distance < SKY_OUTER_PX) & (margin < cuts.outer_isolation_dmag)):
        return 'outer_neighbor'
    return ''


def aperture_ratio(image: FloatArray, valid: NDArray[np.bool_], v: float, u: float) -> float:
    """Return a star's 6 px over 3 px aperture sum, each less the 8 to 13 px annulus median.

    Parameters:
        image: The cutout.
        valid: Its usable pixels.
        v: The apertures' center line, in the cutout's array-index coordinates.
        u: Their center sample.

    Returns:
        The ratio, NaN when the 3 px sum is not positive.
    """
    gv, gu = np.indices(image.shape, dtype=np.float64)
    radius = np.hypot(gv - v, gu - u)
    sky = float(
        np.median(image[(radius >= PARAMS.sky_inner) & (radius < PARAMS.sky_outer) & valid])
    )
    small = float(np.sum((image - sky)[(radius <= PARAMS.aperture_px) & valid]))
    big = float(np.sum((image - sky)[(radius <= PARAMS.big_aperture_px) & valid]))
    return big / small if small > 0.0 else math.nan


def aperture_factor(
    kernel: dict[str, float], *, truncation_px: int, draws: int = 200, seed: int = 1317
) -> float:
    """Return a kernel's total light over the zero point's raw aperture sum.

    The kernel is drawn as the simulator renders a star at ``draws`` sub-pixel centers and
    measured as the zero points were, in a 6 px aperture less the median of an 8 to 13 px
    annulus.

    Parameters:
        kernel: The kernel, in raw pixels.
        truncation_px: Its half-width in raw pixels.
        draws: The centers drawn.
        seed: Their seed.

    Returns:
        One over the mean light the aperture keeps.
    """
    size = 2 * (truncation_px + int(PARAMS.sky_outer)) + 3
    middle = (size - 1) / 2.0
    kept = []
    for dv, du in np.random.default_rng(seed).uniform(-0.5, 0.5, size=(draws, 2)):
        v, u = middle + dv, middle + du
        image = kernel_star_image(kernel, size, v, u, truncation_px=truncation_px)
        result = aperture_photometry(
            image,
            v,
            u,
            radius=PARAMS.big_aperture_px,
            sky_inner=PARAMS.sky_inner,
            sky_outer=PARAMS.sky_outer,
            levels=np.unique(image),
        )
        assert result is not None  # The grid holds the annulus by construction.
        kept.append(result.flux)
    return 1.0 / float(np.mean(kept))


def adopted_form(chi2: dict[str, float]) -> str:
    """Return the wing form supported by a camera's stars, by the Akaike information criterion.

    Each form's chi-square against the stack is charged two for each free parameter (the
    core sigma, the wing fraction, and the wing's own), so the power law's extra parameter
    must lower the chi-square by more than two.

    Parameters:
        chi2: Each form's chi-square against the stack, by form.

    Returns:
        The form whose charged chi-square is lower, ``'moffat'`` on a tie.
    """
    charged = {form: chi2[form] + 2.0 * (2 + len(WING_PARAMS[form])) for form in chi2}
    return 'power_law' if charged['power_law'] < charged['moffat'] else 'moffat'


def kernel_form(best_form: str, *, replaced: bool) -> str:
    """Return the wing form of a camera's adopted kernel.

    A fitted kernel that does not replace the earlier raw kernel leaves that kernel in
    place, and the earlier raw kernel is a Moffat.

    Parameters:
        best_form: The form supported by the stars, from :func:`adopted_form`.
        replaced: Whether that form's fitted kernel replaces the earlier raw kernel.

    Returns:
        ``best_form`` when the fitted kernel is adopted, else ``'moffat'``.
    """
    return best_form if replaced else 'moffat'


def replaces_current(chi2_current: float, chi2_fitted: float, *, form: str, reduced: float) -> bool:
    """Return whether a fitted kernel is a better account of the stars than the current one.

    The fitted kernel replaces the current one when it lowers the chi-square by more than the
    95% point of chi-square with its number of free parameters, after the difference is
    divided by the fit's reduced chi-square when that exceeds one, which allows for a model
    that misfits the stars.

    Parameters:
        chi2_current: The current kernel's chi-square against the stack.
        chi2_fitted: The fitted kernel's.
        form: The fitted kernel's wing form.
        reduced: The fit's reduced chi-square.

    Returns:
        True when the fitted kernel replaces the current one.
    """
    limit = float(scipy.stats.chi2.ppf(0.95, 2 + len(WING_PARAMS[form])))
    return (chi2_current - chi2_fitted) / max(reduced, 1.0) > limit


def _frame_reason(record: dict[str, Any], camera: str, filter_name: str, cuts: WingCuts) -> str:
    """Return why a record's frame is left out, or ``''`` when its stars are measured."""
    frame = record['frame']
    if 'error' in record:
        return 'measure_error'
    if str(record.get('spacecraft')) != SPACECRAFT or frame['camera'] != camera:
        return 'other_camera'
    if not record.get('fix', {}).get('accepted'):
        return 'not_fixed'
    if frame['filter_name'] != filter_name:
        return 'other_filter'
    if float(frame['texp']) > cuts.max_texp_s:
        return 'exposure_over_limit'
    if record['budget_reached']:
        # The catalog search stopped short of the requested depth, so its blend flags and
        # neighbor lists can miss stars.
        return 'budget_reached'
    return ''


def _frame_profiles(
    job: tuple[dict[str, Any], str, WingCuts],
) -> tuple[list[StarProfile], list[dict[str, Any]]]:
    """Measure one frame's stars (the pool worker).

    Parameters:
        job: The frame's record, the camera, and its cuts.

    Returns:
        ``(profiles, star_rows)``.
    """
    record, camera, cuts = job
    path = record['frame']['path']
    image_id = record['frame']['image_id']
    raw = _image(path.replace(_GEOMED, _RAW))
    changed = raw != _image(path.replace(_GEOMED, _CLEANED))
    mapping = geoma_map(Path(path.replace(_GEOMED, _GEOMA)))
    reseau_vu = np.loadtxt(path.replace(_GEOMED, _RESLOC), delimiter=',')[:, 1:3] - 1.0
    reseau = reseau_mask(reseau_vu, size=RAW_SIZE, radius_px=RESEAU_MASK_PX)
    stars = record['stars']
    vmag = np.array([s['vmag'] for s in stars], dtype=np.float64)
    raw_vu = mapping(np.array([[s['v'], s['u']] for s in stars], dtype=np.float64))
    size = 2 * HALF_PX + 1
    gv, gu = np.indices((size, size), dtype=np.float64)
    profiles, rows = [], []
    for k, star in enumerate(stars):
        if not star.get('detected'):
            continue
        reason = star_reason(star, raw_vu, k, vmag, reseau_vu, cuts)
        v, u = float(raw_vu[k, 0]), float(raw_vu[k, 1])
        row: dict[str, Any] = {
            'image_id': image_id,
            'index': int(star['index']),
            'vmag': round(float(star['vmag']), 3),
            'raw_v': round(v, 3),
            'raw_u': round(u, 3),
        }
        rows.append(row)
        if reason:
            row['reason'] = reason
            continue
        iv, iu = round(v), round(u)
        window = (slice(iv - HALF_PX, iv + HALF_PX + 1), slice(iu - HALF_PX, iu + HALF_PX + 1))
        cut = raw[window]
        fix_v, fix_u = HALF_PX + v - iv, HALF_PX + u - iu
        radius = np.hypot(gv - fix_v, gu - fix_u)
        valid = (cut > 0) & ~reseau[window] & ~(changed[window] & (radius > REFERENCE_RADIUS_PX))
        annulus = (radius >= SKY_INNER_PX) & (radius < SKY_OUTER_PX) & valid
        core = (radius < 2.5) & valid
        if not core.any() or not annulus.any():
            row['reason'] = 'no_data'
            continue
        peak = float(cut[core].max() - np.median(cut[annulus]))
        row['peak_dn'] = round(peak, 1)
        if not cuts.min_peak_dn <= peak <= cuts.max_peak_dn:
            row['reason'] = 'peak_out_of_range'
            continue
        profile = star_profile(
            cut,
            {'index': star['index'], 'vmag': star['vmag'], 'v': v, 'u': u},
            image_id=image_id,
            gain_e_per_dn=VIDICON_GAIN_E_PER_DN,
            kernel=CENTER_KERNELS[camera],
            truncation_px=TRUNCATION_RAW_PX,
            valid=valid,
        )
        if profile is None:
            row['reason'] = 'center_fit_failed'
            continue
        row.update(
            reason='',
            center_dv=round(profile.center_v - fix_v, 3),
            center_du=round(profile.center_u - fix_u, 3),
            n_replaced=profile.n_replaced,
            ratio_6_3_center=round(
                aperture_ratio(cut, valid, profile.center_v, profile.center_u), 4
            ),
            ratio_6_3_fix=round(aperture_ratio(cut, valid, fix_v, fix_u), 4),
        )
        profiles.append(profile)
    return profiles, rows


def _read_records(paths: Sequence[Path]) -> list[dict[str, Any]]:
    """Return one record per frame from star-limit runs, a measured record over an error."""
    by_id: dict[str, dict[str, Any]] = {}
    for path in paths:
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            image_id = record['frame']['image_id']
            if 'error' not in record or image_id not in by_id:
                by_id[image_id] = record
    return [by_id[image_id] for image_id in sorted(by_id)]


def _main_fit(args: argparse.Namespace) -> None:
    """Run the ``fit`` subcommand: write the tables, the summary, and the plot.

    Parameters:
        args: The parsed arguments.
    """
    cuts = CUTS[args.camera]
    if args.max_texp is not None:
        cuts = dataclasses.replace(cuts, max_texp_s=args.max_texp)
    frame_rows, jobs = [], []
    for record in _read_records(args.records):
        frame = record['frame']
        reason = _frame_reason(record, args.camera, args.filter, cuts)
        if reason in ('other_camera', 'measure_error'):
            continue
        frame_rows.append(
            {
                'image_id': frame['image_id'],
                'filter': frame['filter_name'],
                'texp': frame['texp'],
                'mode': frame['mode'],
                'target': frame['extra']['target'],
                'n_used': 0,
                'reason': reason,
            }
        )
        if not reason:
            jobs.append((record, args.camera, cuts))
    with multiprocessing.get_context('spawn').Pool(args.workers) as pool:
        results = pool.map(_frame_profiles, jobs, chunksize=1)
    profiles = [p for frame_profiles, _ in results for p in frame_profiles]
    star_rows = [row for _, rows in results for row in rows]
    used: dict[str, int] = defaultdict(int)
    for p in profiles:
        used[p.image_id] += 1
    for row in frame_rows:
        row['n_used'] = used[row['image_id']]
        if not row['reason'] and not row['n_used']:
            row['reason'] = 'frame_no_star_used'
    out: Path = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / 'frames.csv', frame_rows, fields=FRAME_FIELDS)
    write_csv(out / 'stars.csv', star_rows, fields=STAR_FIELDS)
    stack, w_ee, w_rings = stack_profiles(profiles, n_boot=args.bootstrap)
    center = CENTER_KERNELS[args.camera]
    starts = {'moffat': center, 'power_law': POWER_LAW_START}
    fits = {
        form: fit_kernel_to_stack(
            profiles, stack, w_ee, w_rings, start=start, truncation_px=TRUNCATION_RAW_PX
        )
        for form, start in starts.items()
    }
    models = {
        label: kernel_report(
            kernel, profiles, stack, w_ee, w_rings, truncation_px=TRUNCATION_RAW_PX
        )
        for label, kernel in (
            ('earlier raw kernel', center),
            ('fitted kernel', fits['moffat'][0]),
            ('fitted power-law kernel', fits['power_law'][0]),
        )
    }
    n_points = len(EE_RADII_PX) - 1 + len(RING_RADII_PX)
    chi2 = {form: fit[2] * n_points for form, fit in fits.items()}
    reduced = {form: chi2[form] / (n_points - 2 - len(WING_PARAMS[form])) for form in fits}
    form = adopted_form(chi2)
    chi2_current = models['earlier raw kernel']['chi2_per_point'] * n_points
    replaced = replaces_current(chi2_current, chi2[form], form=form, reduced=reduced[form])
    adopted = fits[form][0] if replaced else center
    i3, i6 = EE_RADII_PX.index(3.0), EE_RADII_PX.index(6.0)
    used_rows = [r for r in star_rows if r.get('reason') == '']
    stars = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in vars(stack).items()}
    stars.update(
        ratio_6_3_stack=float(stack.ee[i6] / stack.ee[i3]),
        ratio_6_3_center_median=float(np.nanmedian([r['ratio_6_3_center'] for r in used_rows])),
        ratio_6_3_fix_median=float(np.nanmedian([r['ratio_6_3_fix'] for r in used_rows])),
        fix_error_median_px=float(
            np.median([math.hypot(r['center_dv'], r['center_du']) for r in used_rows])
        ),
        peak_dn_median=float(np.median([r['peak_dn'] for r in used_rows])),
    )
    summary = {
        'camera': args.camera,
        'filter': args.filter,
        'cuts': dataclasses.asdict(cuts),
        'truncation_raw_px': TRUNCATION_RAW_PX,
        'ee_radii_px': list(EE_RADII_PX),
        'ring_radii_px': RING_RADII_PX.tolist(),
        'stars': stars,
        'kernels': models,
        'fitted_kernel_errors': fits['moffat'][1],
        'fitted_power_law_kernel_errors': fits['power_law'][1],
        'chi2': chi2,
        'reduced_chi2': reduced,
        'best_candidate_form': form,
        'adopted_form': kernel_form(form, replaced=replaced),
        'chi2_earlier_raw_kernel': chi2_current,
        'replaces_earlier_raw_kernel': replaced,
        'adopted_kernel': adopted,
        'aperture_factor': {
            'earlier raw kernel': aperture_factor(center, truncation_px=TRUNCATION_RAW_PX),
            'adopted kernel': aperture_factor(adopted, truncation_px=TRUNCATION_RAW_PX),
        },
    }
    safe = finite_or_none(summary)
    (out / 'summary.json').write_text(json.dumps(safe, indent=1, allow_nan=False) + '\n')
    drawn = ('earlier raw kernel', 'fitted kernel', 'fitted power-law kernel')
    plot_wing(out / 'wing.png', f'Voyager 2 {args.camera}', stack, models, drawn=drawn)
    print(json.dumps({k: v for k, v in safe.items() if k != 'kernels'}, indent=1))


def stretch_summary(stretch: FloatArray, *, step_px: float) -> dict[str, float]:
    """Return a camera's GEOMED stretch at the center, over the frame, and far from the center.

    The stretch of each grid point is first taken as its median over the frames, then
    summarized over the points covered by the tiepoints.

    Parameters:
        stretch: GEOMED pixels per raw pixel, ``(frames, n, n)`` on a square grid over the
            1000 px GEOMED frame, NaN off the tiepoints, the first point ``step_px / 2``
            from the frame's edge.
        step_px: The grid's spacing (GEOMED pixels).

    Returns:
        ``center``, the median over every frame's points within 50 px of the frame's center
        along both axes; ``median`` and ``p90``, the median and 90th percentile of the
        per-point medians; ``outer``, their median 500 px or more from the center;
        ``coverage``, the fraction of the points covered by the tiepoints; and ``area_factor``,
        the square of ``median``.
    """
    axis = step_px / 2.0 + step_px * np.arange(stretch.shape[1])
    gv, gu = np.meshgrid(axis, axis, indexing='ij')
    box = (np.abs(gv - 500.0) <= 50.0) & (np.abs(gu - 500.0) <= 50.0)
    with warnings.catch_warnings():
        # A point off the tiepoints on every frame has no median and is marked NaN.
        warnings.simplefilter('ignore', RuntimeWarning)
        per_point = np.nanmedian(stretch, axis=0)
    covered = np.isfinite(per_point)
    median = float(np.median(per_point[covered]))
    return {
        'center': float(np.nanmedian(stretch[:, box])),
        'median': median,
        'p90': float(np.percentile(per_point[covered], 90.0)),
        'outer': float(np.median(per_point[covered & (np.hypot(gv - 500.0, gu - 500.0) >= 500.0)])),
        'coverage': float(covered.mean()),
        'area_factor': median**2,
    }


def _geomed_products(holdings: Path) -> dict[str, list[str]]:
    """Return every GEOMED product's path in the PDS3 indexes, by simulator camera name."""
    out: dict[str, list[str]] = defaultdict(list)
    for volume_set in VOLUME_SETS:
        stem = volume_set.replace('xxx', '999')
        label = holdings / 'metadata' / volume_set / stem / f'{stem}_index.lbl'
        text = label.read_text()
        host = 'INSTRUMENT_HOST_NAME' if 'INSTRUMENT_HOST_NAME' in text else 'SPACECRAFT_NAME'
        table = PdsTable(
            label,
            label_contents=_label_widened_to_formats(label),
            columns=['VOLUME_NAME', 'PRODUCT_ID', 'INSTRUMENT_NAME', host],
        )
        for row in table.dicts_by_row():
            product = str(row['PRODUCT_ID']).strip()
            if not product.endswith(_GEOMED):
                continue
            camera = 'nac' if str(row['INSTRUMENT_NAME']).strip().startswith('NARROW') else 'wac'
            name = f'vgiss_{str(row[host]).strip()[-1]}_{camera}'
            image_id = product.split('_')[0]
            volume = str(row['VOLUME_NAME']).strip()
            path = holdings / 'volumes' / volume_set / volume / 'DATA' / f'{image_id[:6]}XX'
            out[name].append(str(path / product))
    return out


#: The spacing (GEOMED pixels) of the grid of the stretch measurement.
STRETCH_STEP_PX = 10.0


def _frame_stretch(path: str) -> FloatArray:
    """Return a GEOMED product's stretch on the :data:`STRETCH_STEP_PX` grid (pool worker)."""
    axis = STRETCH_STEP_PX / 2.0 + STRETCH_STEP_PX * np.arange(int(1000 / STRETCH_STEP_PX))
    gv, gu = np.meshgrid(axis, axis, indexing='ij')
    mapping = geoma_map(Path(path.replace(_GEOMED, _GEOMA)))
    return geomed_stretch_grid(mapping, gv, gu)


def _main_stretch(args: argparse.Namespace) -> None:
    """Run the ``stretch`` subcommand: each camera's stretch over evenly spaced frames.

    Parameters:
        args: The parsed arguments.
    """
    products = _geomed_products(Path(os.environ['PDS3_HOLDINGS_DIR']))
    result = {}
    for name in sorted(products):
        paths = products[name]
        picks = sorted(set(np.linspace(0, len(paths) - 1, args.per_camera).round().astype(int)))
        chosen = [paths[i] for i in picks]
        with multiprocessing.get_context('spawn').Pool(args.workers) as pool:
            grids = pool.map(_frame_stretch, chosen, chunksize=1)
        summary = stretch_summary(np.stack(grids), step_px=STRETCH_STEP_PX)
        result[name] = {'frames': [Path(p).name for p in chosen], **summary}
        print(name, json.dumps(summary))
    args.out.write_text(json.dumps(result, indent=1) + '\n')


def response_star(raw: FloatArray, v: float, u: float) -> dict[str, float] | None:
    """Return a star's peak and aperture sums on a raw frame, or None when its cutout is cut.

    Parameters:
        raw: The raw frame.
        v: The star's line in raw pixels.
        u: Its sample.

    Returns:
        ``sky_dn`` (the 8 to 13 px annulus median), ``peak_dn`` (the brightest pixel within
        2.5 px, less the sky), ``ap3_dn`` and ``ap6_dn`` (the sums within 3 and 6 px, less the
        sky), or None when the cutout reaches past the frame, a zero pixel lies within 6 px, or
        every pixel of the sky annulus is zero.  Zero pixels of the annulus are missing data and
        are left out of the median.
    """
    iv, iu = round(v), round(u)
    reach = int(PARAMS.sky_outer) + 1
    if iv < reach or iu < reach or iv + reach >= raw.shape[0] or iu + reach >= raw.shape[1]:
        return None
    cut = raw[iv - reach : iv + reach + 1, iu - reach : iu + reach + 1]
    gv, gu = np.indices(cut.shape, dtype=np.float64)
    radius = np.hypot(gv - (reach + v - iv), gu - (reach + u - iu))
    if (cut[radius <= PARAMS.big_aperture_px] <= 0.0).any():
        return None
    annulus = cut[(radius >= PARAMS.sky_inner) & (radius < PARAMS.sky_outer)]
    annulus = annulus[annulus > 0.0]
    if annulus.size == 0:
        return None
    sky = float(np.median(annulus))
    return {
        'sky_dn': sky,
        'peak_dn': float(cut[radius < 2.5].max() - sky),
        'ap3_dn': float((cut - sky)[radius <= PARAMS.aperture_px].sum()),
        'ap6_dn': float((cut - sky)[radius <= PARAMS.big_aperture_px].sum()),
    }


def response_summary(stars: Sequence[dict[str, float]]) -> dict[str, Any]:
    """Return observed over linear-predicted light for stars of one camera and filter.

    A star's linear prediction of a measure (``peak_dn``, ``ap3_dn``, ``ap6_dn``) is its
    ``texp * 10**(-0.4 * vmag)`` times that measure's rate, the median of the measure over
    the stars whose peak lies in :data:`RESPONSE_LINEAR_PEAK_DN`.

    Parameters:
        stars: Rows with ``vmag``, ``texp``, ``peak_dn``, ``ap3_dn``, and ``ap6_dn``.

    Returns:
        The rates, and for each bin of the predicted peak the star count and the median
        observed-over-predicted ratio of each measure and of the peak over the 3 px sum.
    """
    measures = ('peak_dn', 'ap3_dn', 'ap6_dn')
    flux = np.array([s['texp'] * 10.0 ** (-0.4 * s['vmag']) for s in stars])
    value = {m: np.array([s[m] for s in stars]) for m in measures}
    low, high = RESPONSE_LINEAR_PEAK_DN
    linear = (value['peak_dn'] >= low) & (value['peak_dn'] < high)
    rate = {m: float(np.median(value[m][linear] / flux[linear])) for m in measures}
    predicted = rate['peak_dn'] * flux
    bins = []
    for lo, hi in itertools.pairwise(RESPONSE_PREDICTED_EDGES_DN):
        use = (predicted >= lo) & (predicted < hi)
        entry: dict[str, Any] = {
            'low': lo,
            'high': None if math.isinf(hi) else hi,
            'stars': int(use.sum()),
        }
        if use.any():
            for m in measures:
                entry[f'{m}_over_predicted'] = float(
                    np.median(value[m][use] / (rate[m] * flux[use]))
                )
            entry['peak_over_ap3'] = float(np.median(value['peak_dn'][use] / value['ap3_dn'][use]))
        bins.append(entry)
    return {
        'linear_stars': int(linear.sum()),
        'rate_dn_per_s_at_vmag0': rate,
        'bins': bins,
    }


def _main_response(args: argparse.Namespace) -> None:
    """Measure the raw stars of a ``fit`` run's ``stars.csv`` and write the response."""
    out_dir: Path = args.out_dir
    fitted = json.loads((out_dir / 'summary.json').read_text())
    if (fitted['camera'], fitted['filter']) != (args.camera, args.filter):
        raise SystemExit(
            f'{out_dir} holds the fit of {fitted["camera"]} {fitted["filter"]}, '
            f'not {args.camera} {args.filter}'
        )
    with open(out_dir / 'frames.csv', newline='') as handle:
        frames = {r['image_id']: r for r in csv.DictReader(handle)}
    with open(out_dir / 'stars.csv', newline='') as handle:
        listed = [
            r
            for r in csv.DictReader(handle)
            if r['reason'] in RESPONSE_REASONS and frames[r['image_id']]['filter'] == args.filter
        ]
    holdings = Path(os.environ['PDS3_HOLDINGS_DIR'])
    rows: list[dict[str, float | str]] = []
    cache: dict[str, FloatArray] = {}
    for star in listed:
        image_id = star['image_id']
        if image_id not in cache:
            cache = {
                image_id: _image(
                    str(
                        next(
                            holdings.glob(
                                f'volumes/VGISS_*xxx/VGISS_*/DATA/{image_id[:6]}XX/{image_id}_RAW.IMG'
                            )
                        )
                    )
                )
            }
        measured = response_star(cache[image_id], float(star['raw_v']), float(star['raw_u']))
        if measured is not None:
            rows.append(
                {
                    'image_id': image_id,
                    'vmag': float(star['vmag']),
                    'texp': float(frames[image_id]['texp']),
                    **measured,
                }
            )
    write_csv(out_dir / 'response.csv', rows, fields=RESPONSE_FIELDS)
    summary = response_summary(rows)  # type: ignore[arg-type]
    summary = {'camera': args.camera, 'filter': args.filter, 'stars': len(rows), **summary}
    (out_dir / 'response.json').write_text(json.dumps(finite_or_none(summary), indent=1) + '\n')
    print(json.dumps(summary, indent=1))


def main() -> None:
    """Fit a Voyager camera's PSF wing, or measure the GEOMED stretch."""
    parser = argparse.ArgumentParser(description=(__doc__ or '').splitlines()[0])
    sub = parser.add_subparsers(dest='command', required=True)
    f = sub.add_parser('fit', help='Measure the stars and fit the kernel')
    f.add_argument('out_dir', type=Path)
    f.add_argument('records', type=Path, nargs='+')
    f.add_argument('--camera', choices=CAMERAS, required=True)
    f.add_argument('--filter', default='CLEAR')
    f.add_argument('--max-texp', type=float, help="Replaces the camera's longest exposure")
    f.add_argument('--workers', type=int, default=2, help='At most 4 on the holdings share')
    f.add_argument('--bootstrap', type=int, default=400)
    s = sub.add_parser('stretch', help='Measure the GEOMED stretch of each camera')
    s.add_argument('out', type=Path)
    s.add_argument('--per-camera', type=int, default=40)
    s.add_argument('--workers', type=int, default=2, help='At most 4 on the holdings share')
    r = sub.add_parser(
        'response', help="Measure bright stars' light against the camera's linear rate"
    )
    r.add_argument('out_dir', type=Path)
    r.add_argument('--camera', choices=CAMERAS, required=True)
    r.add_argument('--filter', default='CLEAR')
    args = parser.parse_args()
    if args.command == 'fit':
        _main_fit(args)
    elif args.command == 'response':
        _main_response(args)
    else:
        _main_stretch(args)


if __name__ == '__main__':
    main()
