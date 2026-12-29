"""Measure the New Horizons LORRI star PSF wing on real star fields.

The simulator's PSF of LORRI (``psf.kernel`` of ``nhlorri``) is a Gaussian core plus a wing;
this program measures the wing on LORRI's real stars and fits kernels with a Moffat wing and
with a power-law wing to them, as :mod:`util.star_photometry.cassini_iss_star_psf` does for the
Cassini cameras.  The measurement is made on the full-resolution (``1x1``) mode, whose pixels
are the kernel's own.  The binned (``4x4``) mode is only counted (``select``): a binned
pixel holds 16 native ones, so its rings at 2 to 32 px lie at 8 to 128 native px, beyond the
kernel's window, and a star's core is narrower than its pixel.

**Frames.**  ``measure`` draws frames from the cumulative supplemental index of the calibrated
volumes with the sampler of :mod:`util.star_photometry.newhorizons_lorri_star_limits` (which
leaves out the targets that fill the field, Pluto and Charon once they are resolved, and the
cover-closed and bias tests) and measures each with that program's frame measurement: the
pointing fixed on the frame's own stars, and each catalog star's place, smear, blend, and aperture
sums.  The image is the calibrated science product (``*_sci.fit``), which is bias-subtracted
and flat-fielded and linear in DN; LORRI has one gain state and no filter.

**Stars.**  ``fit`` keeps the frames whose pointing fix passes the shared rules of
:func:`util.star_photometry.frame_measure.fix_reason` and whose stars are not elongated, and
leaves out a frame sent down through the lossy 12-to-8-bit compression.  On them it keeps the
stars that are unblended, clear of bodies and rings, unsmeared, unsaturated, and that pass
:data:`CUTS`: a flux SNR within 8 px, a predicted smear, a brightest pixel under a fraction of
saturation, a magnitude margin over every catalog neighbor within an inner radius, and another
over every neighbor within :data:`OUTER_ISOLATION_PX`.  A star also lies at least
:func:`edge_margin_px` from the frame's edges, so that the record lists every catalog star
within ``OUTER_ISOLATION_PX`` of it, and every pixel of its cutout is finite.  ``frames.csv``
lists every frame with the reason it was left out, or an empty reason when it was used;
``stars.csv`` lists every star on an accepted frame that was used, or that is clean and
measured at an SNR of :data:`TABLE_MIN_SNR` or more, with its reason.

**Profiles, stack, and fit.**  Each star's encircled light and wing rings are measured about
its own fitted center by :mod:`util.star_photometry.star_wing`, and stacked and fitted by
:mod:`util.star_photometry.star_wing_fit`: the stack is the weighted mean over stars, its
uncertainty the scatter of bootstrap resamples of whole frames.  Each star's center is fitted
with :data:`CENTER_KERNEL`, held fixed, so the measured profiles do not move with the
simulator's entry.  The kernels are fitted with a core whose ``sigma_v`` to ``sigma_u`` ratio
is the starting kernel's, and a half-width of :data:`FIT_TRUNCATION_PX`, the outer edge of the
measured rings, so a wing that runs past the simulator's 16 px window is not cut by the fit.

Usage::

    python -m util.star_photometry.newhorizons_lorri_star_psf measure OUT.jsonl
        [--per-group 100000] [--mode 1x1] [--workers 4]
    python -m util.star_photometry.newhorizons_lorri_star_psf fit RECORDS.jsonl OUT_DIR
        [--bootstrap 400] [--min-snr N] [--hold-core]
    python -m util.star_photometry.newhorizons_lorri_star_psf select RECORDS.jsonl OUT_DIR
        [--mode 4x4]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import multiprocessing
import os
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from util.star_photometry.frame_measure import elongation_reason, fix_reason, run_frames
from util.star_photometry.newhorizons_lorri_star_limits import (
    PARAMS_BY_BINNING,
    SATURATION_DN,
    lorri_frames,
    measure,
)
from util.star_photometry.star_wing import HALF_PX, StarProfile
from util.star_photometry.star_wing_fit import (
    OUTER_ISOLATION_PX,
    WingCuts,
    add_center_columns,
    fit_wing,
    latest_records,
    mark_failures,
    neighbor_reason,
    profile_chosen,
    simulator_kernel,
    write_tables,
    write_wing,
)

from spindoctor.config import DEFAULT_CONFIG
from spindoctor.navigate_image_files import _IMAGE_LOAD_ERRORS
from spindoctor.obs import ObsNewHorizonsLORRI

__all__ = [
    'CENTER_KERNEL',
    'CUTS',
    'FIT_TRUNCATION_PX',
    'LORRI_POWER_LAW_START',
    'MODE',
    'TABLE_MIN_SNR',
    'edge_margin_px',
    'lorri_psf_frames',
    'main',
    'measure_profiles',
    'select_stars',
    'snr_column',
]

FloatArray = NDArray[np.float64]

#: The readout mode fitted: full resolution, the kernel's own pixels.
MODE = '1x1'

#: The simulator instrument.
SIM_INSTRUMENT = 'nhlorri'

#: The least flux SNR within 8 px that puts an unused clean star in ``stars.csv``.
TABLE_MIN_SNR = 5.0

#: The half-width (pixels) of the kernels fitted: the outer edge of the measured rings.
FIT_TRUNCATION_PX = 32

#: The compression type of the frames left out: the lossy 12-to-8-bit table changes a star's
#: wing and noise.
LOSSY = 'LOSSY'

#: The star cuts, chosen on LORRI's own stars.  Of the 147 frames with a usable pointing fix,
#: 7128 stars are clean (unblended, unsaturated, unsmeared), but their flux SNR within 8 px
#: has a median of 0.3: 192 reach 5, 52 reach 10, 9 reach 30, and 2 reach 100, the cut of the
#: Cassini NAC, of which one clears the isolation cuts.  A cut at 100 leaves one star, too
#: few to stack, so the SNR cut is the lowest that leaves a stack with an uncertainty, and
#: the inverse-variance weights of the stack give a faint star little say.  The other cuts
#: are the Cassini NAC's, and no class of LORRI stars can test them: the stars are too few
#: to stack by peak fraction, neighbor margin, or exposure.  They are a smear under half a
#: pixel, a peak under 0.6 of saturation, no star within 24 px that is not 6 magnitudes
#: fainter, and none from 24 px to the outer radius within 1 magnitude.
CUTS = WingCuts(
    min_snr=5.0,
    max_smear_px=0.5,
    max_peak_fraction=0.6,
    isolation_px=24.0,
    isolation_dmag=6.0,
    outer_isolation_dmag=1.0,
)

#: The kernel that fits each star's center: the simulator's interim entry (the published
#: in-flight FWHMs over 2.355, Weaver et al. 2020, and a Moffat wing), copied here and held
#: fixed so that the measured profiles do not move with the simulator's entry.
CENTER_KERNEL = {'sigma_v': 1.13, 'sigma_u': 0.87, 'w': 1.2e-2, 'r0': 2.0, 'n': 3.0}

#: The starting power-law kernel of the fit, with the center kernel's core.
LORRI_POWER_LAW_START = {
    'sigma_v': 1.13,
    'sigma_u': 0.87,
    'w': 0.5,
    'index': 2.7,
    'r_inner': 0.5,
    'r_outer': 20.0,
}

#: The columns of ``frames.csv``, kept by an empty selection.
FRAME_FIELDS = ('image_id', 'target', 'mode', 'texp', 'n_used', 'reason')


def snr_column(mode: str = MODE) -> str:
    """Return the name of the SNR column of ``stars.csv``, from the mode's big aperture.

    Parameters:
        mode: ``'1x1'`` or ``'4x4'``.

    Returns:
        ``snr_8px`` for ``'1x1'`` and ``snr_4px`` for ``'4x4'``.
    """
    return f'snr_{PARAMS_BY_BINNING[mode].big_aperture_px:g}px'


def edge_margin_px(mode: str = MODE) -> int:
    """Return the margin (pixels) from the frame's edges needed by a star.

    The frame measurement records stars only outside a border, so a star needs that border
    plus :data:`OUTER_ISOLATION_PX` for every catalog star near it to lie in the record,
    where the isolation check sees it.

    Parameters:
        mode: ``'1x1'`` or ``'4x4'``.

    Returns:
        The margin, at least the cutout's half-size.
    """
    return max(HALF_PX, PARAMS_BY_BINNING[mode].edge_px + int(OUTER_ISOLATION_PX))


def lorri_psf_frames(holdings: Path, *, per_group: int, mode: str = MODE) -> list[Any]:
    """Return the sampled frames of one readout mode.

    Parameters:
        holdings: The PDS3 holdings root.
        per_group: The most frames drawn from one sampling group (target, mode, exposure
            octave).
        mode: ``'1x1'`` or ``'4x4'``.

    Returns:
        The frames, as :class:`util.star_photometry.frame_measure.FrameInput`.
    """
    return [f for f in lorri_frames(holdings, per_group) if f.mode == mode]


def _is_finite(value: float | None) -> bool:
    """Return whether a measured value is present and finite."""
    return value is not None and math.isfinite(value)


def _frame_stars(record: dict[str, Any]) -> list[dict[str, Any]]:
    """Return a frame's star records with the derived values attached.

    Parameters:
        record: The frame's record.

    Returns:
        The stars, each a copy with ``_snr2r``, the flux SNR within the mode's big aperture.
    """
    stars = []
    for s in record.get('stars', []):
        star = dict(s)
        flux, sigma = star.get('flux_big'), star.get('flux_big_sigma')
        valid = _is_finite(flux) and _is_finite(sigma) and sigma > 0
        star['_snr2r'] = flux / sigma if valid else 0.0
        stars.append(star)
    return stars


def _clean(star: dict[str, Any]) -> bool:
    """Return whether a star is isolated, unsaturated, unsmeared, and measured.

    Parameters:
        star: The star's record.

    Returns:
        True when the star can be measured.
    """
    return (
        not star['blended']
        and star['conflict'] == ''
        and not star['smeared']
        and not star.get('saturated', True)
        and not star.get('no_data', False)
        and _is_finite(star.get('flux_big'))
        and _is_finite(star.get('max_dn'))
        and _is_finite(star.get('flux_big_sigma'))
        and star['flux_big_sigma'] > 0
    )


def _usable_frame(record: dict[str, Any], stars: list[dict[str, Any]]) -> str:
    """Return why a frame's stars cannot be fitted, or ``''`` when they can.

    Parameters:
        record: The frame's record.
        stars: Its stars, from :func:`_frame_stars`.

    Returns:
        A reason of :func:`util.star_photometry.frame_measure.fix_reason`,
        ``'frame_lossy_compression'`` for a frame sent down through the lossy table,
        ``'frame_elongated'`` for a frame whose stars are elongated, else ``''``.
    """
    reason = fix_reason(record)
    if reason:
        return reason
    if record['frame']['extra']['compression'] == LOSSY:
        return 'frame_lossy_compression'
    return elongation_reason(stars)


def _star_reason(
    star: dict[str, Any],
    neighbors: Sequence[dict[str, Any]],
    size: int,
    mode: str,
    cuts: WingCuts,
) -> str:
    """Return why a star is left out of the wing measurement, or ``''`` when it is used.

    Parameters:
        star: The star's record, from :func:`_frame_stars`.
        neighbors: Every catalog star of its frame.
        size: The frame's side, in pixels.
        mode: ``'1x1'`` or ``'4x4'``.
        cuts: The star cuts that apply.

    Returns:
        The first reason that applies, in the order of the checks.
    """
    if not _clean(star):
        for key in ('blended', 'smeared', 'saturated'):
            if star.get(key):
                return key
        off = star['conflict'] or star.get('no_data', False)
        return 'conflict_or_off_data' if off else 'unmeasured'
    if star['_snr2r'] < cuts.min_snr:
        return 'low_snr'
    if float(star['smear_px']) >= cuts.max_smear_px:
        return 'smear_over_limit'
    if star['max_dn'] - star['sky'] >= cuts.max_peak_fraction * SATURATION_DN:
        return 'near_saturation'
    v, u = float(star['v']), float(star['u'])
    if min(v, u, size - 1 - v, size - 1 - u) < edge_margin_px(mode):
        return 'near_edge'
    return neighbor_reason(star, neighbors, cuts)


def select_stars(
    records: Sequence[dict[str, Any]],
    *,
    mode: str = MODE,
    cuts: WingCuts = CUTS,
) -> tuple[list[tuple[dict[str, Any], dict[str, Any]]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Choose the frames and stars of the measurement, with a reason for each left out.

    Parameters:
        records: Frame records from :func:`measure`.
        mode: The readout mode; a frame of the other is left out.
        cuts: The star cuts.

    Returns:
        ``(chosen, frame_rows, star_rows)``: each chosen ``(record, star)`` pair, one row per
        frame, and one row for each star on an accepted frame that is chosen, or that is
        clean and measured at an SNR of :data:`TABLE_MIN_SNR` or more.  Stars that are
        blended, saturated, or smeared, and the stars of a frame that is left out, are not
        listed.
    """
    chosen: list[tuple[dict[str, Any], dict[str, Any]]] = []
    frame_rows: list[dict[str, Any]] = []
    star_rows: list[dict[str, Any]] = []
    for record in records:
        frame = record['frame']
        row: dict[str, Any] = {
            'image_id': frame['image_id'],
            'target': frame['extra']['target'],
            'mode': frame['mode'],
            'texp': frame['texp'],
            'n_used': 0,
        }
        if 'error' in record:
            row['reason'] = 'frame_error'
        elif frame['mode'] != mode:
            row['reason'] = 'frame_not_mode'
        elif 'stars' not in record:
            row['reason'] = 'frame_fix_refused'
        else:
            stars = _frame_stars(record)
            row['reason'] = _usable_frame(record, stars)
            if not row['reason']:
                size = int(record['shape'][0])
                for star in stars:
                    reason = _star_reason(star, stars, size, mode, cuts)
                    if reason == '':
                        chosen.append((record, star))
                        row['n_used'] += 1
                    listed = _clean(star) and star['_snr2r'] >= TABLE_MIN_SNR
                    if listed or reason == '':
                        star_rows.append(
                            {
                                'image_id': frame['image_id'],
                                'index': star['index'],
                                'vmag': star['vmag'],
                                'v': star['v'],
                                'u': star['u'],
                                snr_column(mode): star['_snr2r'],
                                'smear_px': star['smear_px'],
                                'reason': reason,
                            }
                        )
                if row['n_used'] == 0:
                    row['reason'] = 'frame_no_star_used'
        frame_rows.append(row)
    return chosen, frame_rows, star_rows


def _frame_cutouts(job: tuple[str, list[tuple[float, float]]]) -> list[FloatArray] | None:
    """Cut each star out of one frame, as the navigator reads it (the pool worker).

    Parameters:
        job: The product's path and each star's ``(v, u)``.

    Returns:
        The ``(2 * HALF_PX + 1)``-square cutouts, centered on each star's nearest pixel, or
        None when the product cannot be read or its data is not a 2-D image.
    """
    path, places = job
    try:
        data = np.asarray(ObsNewHorizonsLORRI.from_file(path).data, dtype=np.float64)
    except (*_IMAGE_LOAD_ERRORS, ValueError, KeyError):
        return None
    if data.ndim != 2:
        return None
    out = []
    for v, u in places:
        iv, iu = round(v), round(u)
        out.append(data[iv - HALF_PX : iv + HALF_PX + 1, iu - HALF_PX : iu + HALF_PX + 1].copy())
    return out


def has_unusable_pixel(cutout: FloatArray) -> bool:
    """Return whether a cutout holds a pixel that is not finite."""
    return not bool(np.all(np.isfinite(cutout)))


def _gain_e_per_dn(record: dict[str, Any]) -> float:
    """Return a frame's electrons per DN, from the navigator's table of its readout mode."""
    gain = DEFAULT_CONFIG.camera_block('newhorizons_lorri').star_photometry
    assert gain is not None
    return float(gain.gain[record['frame']['mode'].upper()])


def measure_profiles(
    records: Sequence[dict[str, Any]],
    *,
    workers: int,
    mode: str = MODE,
    cuts: WingCuts = CUTS,
) -> tuple[list[StarProfile], list[dict[str, Any]], list[dict[str, Any]]]:
    """Select the stars, cut them out of their frames, and measure their profiles.

    Parameters:
        records: Frame records from :func:`measure`.
        workers: Frames read at once; at most 4 on the holdings share.
        mode: The readout mode.
        cuts: The star cuts.

    Returns:
        ``(profiles, frame_rows, star_rows)``, a star whose cutout holds a pixel that is not
        finite marked ``missing_data`` in its row, one whose center fit fails marked
        ``center_fit_failed``, one whose fitted center reaches the center search's bound marked
        ``center_at_bound``, and each star of a frame whose product cannot be read marked
        ``frame_unreadable``, each left out of its frame's count.
    """
    chosen, frame_rows, star_rows = select_stars(records, mode=mode, cuts=cuts)
    by_frame: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for record, star in chosen:
        by_frame[record['frame']['image_id']].append((record, star))
    jobs = [
        (pairs[0][0]['frame']['path'], [(s['v'], s['u']) for _, s in pairs])
        for pairs in by_frame.values()
    ]
    with multiprocessing.get_context('spawn').Pool(workers) as pool:
        cutouts = pool.map(_frame_cutouts, jobs, chunksize=1)
    profiles, failed, unreadable = profile_chosen(
        by_frame,
        cutouts,
        gain_of=_gain_e_per_dn,
        bad_cutout=has_unusable_pixel,
        kernel=CENTER_KERNEL,
        truncation_px=FIT_TRUNCATION_PX,
    )
    mark_failures(frame_rows, star_rows, failed, unreadable)
    return profiles, frame_rows, star_rows


def _cuts(args: argparse.Namespace) -> WingCuts:
    """Return the star cuts, with the command line's least SNR when given."""
    if args.min_snr is None:
        return CUTS
    return dataclasses.replace(CUTS, min_snr=args.min_snr)


def _main_fit(args: argparse.Namespace) -> None:
    """Run the ``fit`` subcommand: write the tables, the summary, and the plot.

    Parameters:
        args: The parsed arguments.
    """
    out: Path = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    profiles, frame_rows, star_rows = measure_profiles(
        latest_records(args.records), workers=args.workers, mode=MODE, cuts=_cuts(args)
    )
    add_center_columns(star_rows, profiles)
    write_tables(out, frame_rows, star_rows, frame_fields=FRAME_FIELDS, snr_field=snr_column(MODE))
    if not profiles:
        raise ValueError(
            'no star qualifies for the wing measurement; see the tables in ' + str(out)
        )
    current, sim_truncation = simulator_kernel(SIM_INSTRUMENT)
    fit = fit_wing(
        profiles,
        center_kernel=CENTER_KERNEL,
        sim_kernel=current,
        truncation_px=FIT_TRUNCATION_PX,
        sim_truncation_px=sim_truncation,
        n_boot=args.bootstrap,
        power_law_start=LORRI_POWER_LAW_START,
        hold_core=args.hold_core,
    )
    write_wing(
        out,
        'LORRI',
        fit,
        drawn=('fitted kernel', 'simulator kernel', 'fitted power-law kernel'),
    )


def _main_select(args: argparse.Namespace) -> None:
    """Run the ``select`` subcommand: write the tables and print the counts.

    Parameters:
        args: The parsed arguments.
    """
    out: Path = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    chosen, frame_rows, star_rows = select_stars(
        latest_records(args.records), mode=args.mode, cuts=_cuts(args)
    )
    write_tables(
        out, frame_rows, star_rows, frame_fields=FRAME_FIELDS, snr_field=snr_column(args.mode)
    )
    counts = {
        'mode': args.mode,
        'frames_in_mode': sum(1 for r in frame_rows if r['mode'] == args.mode),
        'frames_used': sum(1 for r in frame_rows if r['n_used'] > 0),
        'stars_used': len(chosen),
    }
    print(json.dumps(counts))


def main() -> None:
    """Measure LORRI's star fields, fit its PSF wing, or count the stars offered by a mode."""
    parser = argparse.ArgumentParser(description=(__doc__ or '').splitlines()[0])
    sub = parser.add_subparsers(dest='command', required=True)
    m = sub.add_parser('measure', help='Measure frames into a JSON-lines file (resumes)')
    m.add_argument('out', type=Path)
    m.add_argument('--per-group', type=int, default=100000)
    m.add_argument('--mode', choices=('1x1', '4x4'), default=MODE)
    m.add_argument('--workers', type=int, default=4, help='At most 4 on the holdings share')
    f = sub.add_parser('fit', help='Measure the stars and fit the kernel')
    f.add_argument('records', type=Path)
    f.add_argument('out_dir', type=Path)
    f.add_argument('--min-snr', type=float, help='Replaces the least flux SNR')
    f.add_argument('--workers', type=int, default=4, help='At most 4 on the holdings share')
    f.add_argument('--bootstrap', type=int, default=400)
    f.add_argument(
        '--hold-core',
        action='store_true',
        help="Holds the core at the center kernel's sigmas and fits only the wing",
    )
    s = sub.add_parser('select', help='Write the tables and count the stars of a mode')
    s.add_argument('records', type=Path)
    s.add_argument('out_dir', type=Path)
    s.add_argument('--mode', choices=('1x1', '4x4'), default=MODE)
    s.add_argument('--min-snr', type=float, help='Replaces the least flux SNR')
    args = parser.parse_args()
    if args.command == 'measure':
        frames = lorri_psf_frames(
            Path(os.environ['PDS3_HOLDINGS_DIR']), per_group=args.per_group, mode=args.mode
        )
        run_frames(frames, measure, args.out, workers=args.workers)
    elif args.command == 'fit':
        _main_fit(args)
    else:
        _main_select(args)


if __name__ == '__main__':
    main()
