"""Split the Voyager dark-sky noise into its frame-to-frame part and its fixed pixel pattern.

Usage::

    python -m util.vgiss_dn_scale.measure_noise_split [--out-dir DIR]

Two measurements of the same quantity disagree.  ``measure_dn_scale.py --read-noise`` takes
the difference of two consecutive RAW dark frames of one setting (``read_noise.json``), and
``measure_sky.py`` takes the difference of horizontally adjacent pixels inside one frame's dark
patches (``sky.json``).  The first cancels whatever the two frames share; the second cancels the
level, the line offset, and the gradient of one frame, and keeps a pattern that is fixed from
pixel to pixel.  This script runs both estimators on the same pixels and reads the difference.

Source: the RAW, CLEANED, and CALIB products of the Voyager ISS PDS3 volumes
(``$PDS3_HOLDINGS_DIR/volumes/VGISS_*``), found through each volume's ``INDEX.LBL`` with the
helpers of ``measure_dn_scale.py``.  The dark pairs are the pairs listed in the committed
``results/read_noise.json``; the lit frames are the usable lit frames of the committed
``results/sky_frames.csv``, with the DN scale of ``results/dn_scale.json``.

Dark pairs (:func:`split_pair`).  The patches are the 32 by 32 dark patches of
``measure_sky.py`` that are dark in both frames of a pair.  On those patches:

* the frame-to-frame sigma is the variance of the pair's difference (each patch's mean
  removed), halved and inverted through the exact 8-bit rounding of ``measure_dn_scale.py``;
* the same difference, differenced again between horizontal neighbors, gives the frame-to-frame
  sigma a second way (its variance is four times the pixel variance plus the rounding), and the
  two agree only if the frame-to-frame noise is uncorrelated between neighbors;
* the single-frame sigma is ``measure_sky.py``'s estimator on each frame, averaged over the two;
* the fixed-pattern sigma is the part of one frame's pixel-to-pixel scatter that its partner
  repeats.  It compares like with like.  It takes half the difference between the single-frame
  horizontal-difference variance and half the doubly differenced pair's variance.  Both cancel
  the line offsets, and their rounding parts cancel in the difference.  The pair difference with
  only its patch mean removed keeps the frame-to-frame line noise, which the single-frame
  estimator cancels, so it is not used here.

Each pair's raw level is the mean of its patches' medians.  A camera's values are medians over
pairs, and the dependence on the raw level is the rank correlation over pairs and a straight
line fitted to each variance against the level.

Persistence (:func:`pattern_correlation`).  The correlation of the horizontal differences of
two frames, over the pixels usable in both, is the fixed pattern's share of a frame's
difference variance.  It is taken for the two frames of a pair (minutes apart) and for frames
of different pairs (months or years apart), on ``PERSISTENCE_PAIRS`` pairs per camera spread
over the list.

Lit frames (:func:`raw_and_calibrated`).  On each usable lit frame's dark patches, the
horizontal-neighbor variance of the RAW DN and of the CALIB product in calibrated DN (CALIB I/F
times the frame's DN per unit I/F) give the sky noise before and after the archive's dark
subtraction and flat field.  The CALIB sigma removes the raw rounding, which the calibration
carries off the integer lattice (:func:`calibrated_sigma`).  One raw DN is ``1 / k`` in CALIB
I/F, where ``k`` is the frame's own raw DN per unit I/F (``k_dn_per_if`` of
``results/frames.csv``, fitted on its lit pixels), so the rounding step in calibrated DN is the
frame's modeled DN per unit I/F over ``k``, and its variance is that step squared over 12.  A
lit frame without a fitted ``k`` cannot take the correction and is left out of both columns;
the summary counts those frames.  The CALIB variance is fitted against the frame's raw
level by a Theil-Sen line, the median of the slopes between every two frames, with the 95%
interval of its slope.  A few frames far from the trend do not move it.  Two other
quantities might set the rise: the exposure and the sky.  The summary gives the rank
correlations of the CALIB sigma with the frame's exposure and with its calibrated sky
level, and of the variance's residuals about the line with the exposure.

Output, in ``--out-dir`` (default ``util/vgiss_dn_scale/results``): ``noise_split.json``,
per camera, the summaries and the per-pair and per-frame values.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pdsparser
from scipy import stats
from util.vgiss_dn_scale.measure_dn_scale import (
    BORDER_PX,
    REFERENCE_SUN_DISTANCE_AU,
    SATURATION_MARGIN_DN,
    _load_rows,
    _read,
    _unquantized_sigma,
)
from util.vgiss_dn_scale.measure_sky import (
    MIN_PATCHES,
    PATCH_PX,
    STEP_DN,
    _clipped_variance,
    _scale_table,
    dark_patches,
    sigma_from_pair_variance,
    tercile_bins,
    usable_mask,
)

#: The pairs per camera whose frames are correlated with each other for the persistence test.
PERSISTENCE_PAIRS = 6

#: A horizontal difference larger than this many DN is left out of a pattern correlation (a
#: hot pixel or a hit would set it).
CORRELATION_LIMIT_DN = 6.0

#: The workers that read the holdings at once.
WORKERS = 4

_RESULTS = Path(__file__).parent / 'results'


def _windows(corners: list[tuple[int, int]]) -> list[tuple[slice, slice]]:
    """The array windows of the patches with these corners."""
    return [(slice(y, y + PATCH_PX), slice(x, x + PATCH_PX)) for y, x in corners]


def split_pair(
    first: np.ndarray, second: np.ndarray, first_cleaned: np.ndarray, second_cleaned: np.ndarray
) -> dict[str, Any]:
    """The frame-to-frame and single-frame variances of a dark pair on its shared dark patches.

    Parameters:
        first: The first RAW frame, as floats.
        second: The second RAW frame of the same setting.
        first_cleaned: The first frame's CLEANED product.
        second_cleaned: The second frame's CLEANED product.

    Returns:
        ``patches``, the count of patches dark in both frames, and, when there are at least
        ``MIN_PATCHES``, the mean over patches of: ``var_pair`` (the pair difference, patch
        mean removed), ``var_pair_h`` (the pair difference differenced between horizontal
        neighbors), ``var_single_h`` (each frame's horizontal-neighbor difference, the mean of
        the two frames), and ``level_dn``, the mean of the patch medians.
    """
    shared = set(dark_patches(first, usable_mask(first, first_cleaned, None), None))
    shared &= set(dark_patches(second, usable_mask(second, second_cleaned, None), None))
    windows = _windows(sorted(shared))
    if len(windows) < MIN_PATCHES:
        return {'patches': len(windows)}
    pair, pair_h, single, level = [], [], [], []
    for w in windows:
        diff = first[w] - second[w]
        pair.append(_clipped_variance(diff - diff.mean()))
        pair_h.append(_clipped_variance(np.diff(diff, axis=1)))
        single.append(
            0.5
            * (
                _clipped_variance(np.diff(first[w], axis=1))
                + _clipped_variance(np.diff(second[w], axis=1))
            )
        )
        level.append(0.5 * float(np.median(first[w]) + np.median(second[w])))
    return {
        'patches': len(windows),
        'var_pair': float(np.mean(pair)),
        'var_pair_h': float(np.mean(pair_h)),
        'var_single_h': float(np.mean(single)),
        'level_dn': float(np.mean(level)),
    }


def pair_sigmas(split: dict[str, Any]) -> dict[str, float]:
    """The sigmas, in raw DN before the 8-bit rounding, of one pair's :func:`split_pair`.

    Returns:
        ``frame_to_frame_dn`` (the pair difference through the exact rounding),
        ``frame_to_frame_h_dn`` (the doubly differenced pair, Sheppard-corrected),
        ``single_frame_dn`` (``measure_sky.py``'s exact estimator), and ``fixed_pattern_dn``,
        the root of half the difference of ``var_single_h`` and half of ``var_pair_h``: one
        frame's horizontal-difference variance less the part not repeated by its partner, both
        free of line offsets, so a frame-to-frame line noise does not hide the pattern.
    """
    temporal = _unquantized_sigma(split['var_pair'] / 2.0)
    temporal_h = math.sqrt(max(split['var_pair_h'] / 4.0 - STEP_DN**2 / 12.0, 0.0))
    single = sigma_from_pair_variance(split['var_single_h'])[1]
    fixed_var = 0.5 * (split['var_single_h'] - 0.5 * split['var_pair_h'])
    return {
        'frame_to_frame_dn': temporal,
        'frame_to_frame_h_dn': temporal_h,
        'single_frame_dn': single,
        'fixed_pattern_dn': math.sqrt(max(fixed_var, 0.0)),
    }


def _horizontal_differences(raw: np.ndarray) -> np.ndarray:
    """A frame's horizontal-neighbor differences, NaN off the usable pixels or past the limit."""
    ok = (raw > 0) & (raw < SATURATION_MARGIN_DN)
    ok[:BORDER_PX] = ok[-BORDER_PX:] = False
    ok[:, :BORDER_PX] = ok[:, -BORDER_PX:] = False
    diff = np.diff(raw, axis=1)
    keep = ok[:, 1:] & ok[:, :-1] & (np.abs(diff) <= CORRELATION_LIMIT_DN)
    return np.where(keep, diff, np.nan)


def pattern_correlation(first: np.ndarray, second: np.ndarray) -> float:
    """The correlation of two frames' horizontal-neighbor differences on the pixels both keep.

    A pattern fixed from frame to frame gives the share of one frame's difference variance
    held by that pattern; frames without a shared pattern give 0.
    """
    a = _horizontal_differences(first)
    b = _horizontal_differences(second)
    both = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[both], b[both])[0, 1])


def raw_and_calibrated(
    raw: np.ndarray, cleaned: np.ndarray, counts: np.ndarray, *, if_scale: float, dn_per_if: float
) -> dict[str, Any]:
    """The horizontal-neighbor variance of one lit frame's dark patches in RAW and in CALIB.

    Parameters:
        raw: The RAW DN image, as floats.
        cleaned: The CLEANED DN image.
        counts: The CALIB counts.
        if_scale: The CALIB counts' I/F per count.
        dn_per_if: The frame's raw DN per unit I/F.

    Returns:
        ``patches`` and, with at least ``MIN_PATCHES`` dark patches, the mean over patches of
        ``var_raw`` and ``var_calibrated`` (calibrated DN), and ``level_dn``, the median of the
        patches' raw medians.
    """
    sky_dn = counts * if_scale * dn_per_if
    windows = _windows(dark_patches(raw, usable_mask(raw, cleaned, counts), sky_dn))
    if len(windows) < MIN_PATCHES:
        return {'patches': len(windows)}
    return {
        'patches': len(windows),
        'var_raw': float(np.mean([_clipped_variance(np.diff(raw[w], axis=1)) for w in windows])),
        'var_calibrated': float(
            np.mean([_clipped_variance(np.diff(sky_dn[w], axis=1)) for w in windows])
        ),
        'level_dn': float(np.median([np.median(raw[w]) for w in windows])),
    }


def calibrated_sigma(var_calibrated: float, *, dn_per_if: float, fitted_dn_per_if: float) -> float:
    """The CALIB sky sigma, in calibrated DN, from its horizontal-neighbor variance.

    The variance holds twice the pixel variance and twice the variance of the raw rounding as
    the calibration carries it.  One raw DN is ``1 / fitted_dn_per_if`` in CALIB I/F, so its
    step in calibrated DN is ``dn_per_if / fitted_dn_per_if``.

    Parameters:
        var_calibrated: The mean horizontal-neighbor variance of the dark patches, in
            calibrated DN squared.
        dn_per_if: The frame's modeled raw DN per unit I/F, the unit of calibrated DN.
        fitted_dn_per_if: The frame's own raw DN per unit I/F, fitted on its lit pixels.

    Returns:
        The sigma, 0 when the rounding accounts for the whole variance.
    """
    step = STEP_DN * dn_per_if / fitted_dn_per_if
    return math.sqrt(max(var_calibrated / 2.0 - step**2 / 12.0, 0.0))


def _pair_job(job: tuple[str, str, Path, str, Path, str]) -> dict[str, Any]:
    """Read one dark pair and split its noise (a picklable wrapper for the worker pool)."""
    camera, scan, first_dir, first, second_dir, second = job
    split = split_pair(
        _read(first_dir, first, 'RAW').astype(float),
        _read(second_dir, second, 'RAW').astype(float),
        _read(first_dir, first, 'CLEANED').astype(float),
        _read(second_dir, second, 'CLEANED').astype(float),
    )
    out = {'camera': camera, 'scan': scan, 'first': first, 'second': second, **split}
    if 'var_pair' in split:
        out.update(pair_sigmas(split))
    return out


def _load_job(job: tuple[Path, str]) -> tuple[str, np.ndarray]:
    """Read one RAW frame (a picklable wrapper for the worker pool)."""
    return job[1], _read(job[0], job[1], 'RAW').astype(float)


def _lit_job(job: tuple[dict[str, Any], float, float]) -> dict[str, Any]:
    """Read one lit frame and measure its RAW and CALIB sky noise."""
    row, dn_per_if, fitted_dn_per_if = job
    directory, frame = row['path'], row['frame']
    label = pdsparser.PdsLabel.from_file(directory / f'{frame}_CALIB.LBL')
    result = raw_and_calibrated(
        _read(directory, frame, 'RAW').astype(float),
        _read(directory, frame, 'CLEANED').astype(float),
        _read(directory, frame, 'CALIB').astype(float),
        if_scale=float(label['IMAGE']['REFLECTANCE_SCALING_FACTOR']),
        dn_per_if=dn_per_if,
    )
    out = {
        'camera': row['camera'],
        'frame': frame,
        'filter': row['filter'],
        'exposure_sec': float(row['exposure_sec']),
        'sky_cal_dn': float(row['sky_cal_dn']),
        'dn_per_if': dn_per_if,
        'fitted_dn_per_if': fitted_dn_per_if,
        **result,
    }
    if 'var_raw' in result:
        out['raw_dn'] = sigma_from_pair_variance(result['var_raw'])[1]
        out['calibrated_dn'] = calibrated_sigma(
            result['var_calibrated'], dn_per_if=dn_per_if, fitted_dn_per_if=fitted_dn_per_if
        )
    return out


def _median(values: list[float]) -> float:
    """The median of the values."""
    return float(np.median(values))


def _rank(x: list[float], y: list[float]) -> float:
    """The Spearman rank correlation of y with x."""
    return float(stats.spearmanr(x, y).statistic)


def _line(x: list[float], y: list[float]) -> dict[str, float]:
    """The straight line fitted to y against x."""
    slope, intercept = np.polyfit(x, y, 1)
    return {'per_dn': float(slope), 'at_0_dn': float(intercept)}


def _robust_line(x: list[float], y: list[float]) -> dict[str, Any]:
    """The Theil-Sen line of y against x, with the 95% interval of its slope."""
    fit = stats.theilslopes(y, x)
    return {
        'per_dn': float(fit.slope),
        'at_0_dn': float(fit.intercept),
        'per_dn_95': [float(fit.low_slope), float(fit.high_slope)],
    }


def _terciles(level: list[float], values: dict[str, list[float]]) -> list[dict[str, Any]]:
    """The count and the medians of each list of values in three disjoint bins of the raw level.

    The bins are those of ``measure_sky.py``'s :func:`tercile_bins`; an empty bin's medians are
    None.
    """
    return [
        {
            'level_dn_range': [low, high],
            'count': len(chosen),
            **{k: _median([v[i] for i in chosen]) if chosen else None for k, v in values.items()},
        }
        for low, high, chosen in tercile_bins(level)
    ]


def _pair_summary(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    """A camera's dark-pair summary."""
    names = ('frame_to_frame_dn', 'frame_to_frame_h_dn', 'single_frame_dn', 'fixed_pattern_dn')
    level = [p['level_dn'] for p in pairs]
    temporal_var = [p['frame_to_frame_dn'] ** 2 for p in pairs]
    fixed_var = [p['fixed_pattern_dn'] ** 2 for p in pairs]
    return {
        'pairs': len(pairs),
        'patches': int(sum(p['patches'] for p in pairs)),
        **{name: _median([p[name] for p in pairs]) for name in names},
        'level_dn': _median(level),
        'level_dn_range': [float(min(level)), float(max(level))],
        'rank_correlation_with_level': {
            'frame_to_frame_dn': _rank(level, [p['frame_to_frame_dn'] for p in pairs]),
            'single_frame_dn': _rank(level, [p['single_frame_dn'] for p in pairs]),
            'fixed_pattern_variance': _rank(level, fixed_var),
        },
        'variance_against_level_dn2': {
            'frame_to_frame': _line(level, temporal_var),
            'fixed_pattern': _line(level, fixed_var),
        },
    }


def _persistence(pairs: list[dict[str, Any]], frames: dict[str, np.ndarray]) -> dict[str, Any]:
    """The pattern correlations within the chosen pairs and across them."""
    within, across = [], []
    names = [(p['first'], p['second']) for p in pairs]
    for i, (a1, a2) in enumerate(names):
        within.append(pattern_correlation(frames[a1], frames[a2]))
        for b1, b2 in names[i + 1 :]:
            across += [
                pattern_correlation(frames[a], frames[b]) for a in (a1, a2) for b in (b1, b2)
            ]
    return {
        'pairs': [list(n) for n in names],
        'within_pair': within,
        'within_pair_median': _median(within),
        'across_pairs_median': _median(across),
        'across_pairs_p10_p90': [float(np.percentile(across, q)) for q in (10, 90)],
    }


def _lit_summary(frames: list[dict[str, Any]], unfitted: int) -> dict[str, Any]:
    """A camera's lit-frame RAW against CALIB summary.

    ``unfitted`` counts the camera's usable lit frames left out for want of a fitted DN scale.
    """
    level = [f['level_dn'] for f in frames]
    raw = [f['raw_dn'] for f in frames]
    calibrated = [f['calibrated_dn'] for f in frames]
    exposure = [f['exposure_sec'] for f in frames]
    line = _robust_line(level, [c**2 for c in calibrated])
    residual = [
        c**2 - line['at_0_dn'] - line['per_dn'] * x for c, x in zip(calibrated, level, strict=True)
    ]
    return {
        'frames': len(frames),
        'frames_without_fitted_scale': unfitted,
        'calibrated_at_0': sum(c == 0.0 for c in calibrated),
        'patches': int(sum(f['patches'] for f in frames)),
        'level_dn': _median(level),
        'raw_dn': _median(raw),
        'calibrated_dn': _median(calibrated),
        'calibrated_over_raw': _median([c / r for c, r in zip(calibrated, raw, strict=True)]),
        'rank_correlation_with_level': {
            'raw_dn': _rank(level, raw),
            'calibrated_dn': _rank(level, calibrated),
        },
        'rank_correlation_with_exposure': {'calibrated_dn': _rank(exposure, calibrated)},
        'rank_correlation_with_sky_level': {
            'calibrated_dn': _rank([f['sky_cal_dn'] for f in frames], calibrated)
        },
        'calibrated_variance_against_level_dn2': {
            **line,
            'residual_rank_correlation_with_exposure': _rank(exposure, residual),
        },
        'by_level_tercile': _terciles(
            level, {'level_dn': level, 'raw_dn': raw, 'calibrated_dn': calibrated}
        ),
    }


def _spread(items: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    """``count`` items spread evenly over the list."""
    idx = np.linspace(0, len(items) - 1, min(count, len(items))).round().astype(int)
    return [items[i] for i in dict.fromkeys(idx.tolist())]


def main() -> None:
    """Measure the dark pairs, the persistence, and the lit frames, and write the summary."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out-dir', type=Path, default=_RESULTS)
    args = parser.parse_args()
    rows, _skipped = _load_rows(Path(os.environ['PDS3_HOLDINGS_DIR']))
    path = {r['frame']: r['path'] for r in rows}
    listed = json.loads((_RESULTS / 'read_noise.json').read_text())['pairs']
    pair_jobs = [
        (p['camera'], p['scan'], path[p['first']], p['first'], path[p['second']], p['second'])
        for p in listed
    ]
    scales = _scale_table(_RESULTS / 'dn_scale.json')
    with open(_RESULTS / 'sky_frames.csv', newline='') as handle:
        lit_rows = [
            {**r, 'path': path[r['frame']]}
            for r in csv.DictReader(handle)
            if r['status'] == 'ok' and r['kind'] == 'lit'
        ]
    with open(_RESULTS / 'frames.csv', newline='') as handle:
        fitted = {
            r['frame']: float(r['k_dn_per_if'])
            for r in csv.DictReader(handle)
            if r['status'] == 'ok'
        }
    unfitted: dict[str, int] = defaultdict(int)
    for r in lit_rows:
        if r['frame'] not in fitted:
            unfitted[r['camera']] += 1
    lit_jobs = [
        (
            r,
            scales[(r['camera'], r['filter'])]
            * float(r['exposure_sec'])
            * (REFERENCE_SUN_DISTANCE_AU / float(r['sun_au'])) ** 2,
            fitted[r['frame']],
        )
        for r in lit_rows
        if r['frame'] in fitted
    ]
    with multiprocessing.Pool(WORKERS) as pool:
        pairs = [p for p in pool.map(_pair_job, pair_jobs, chunksize=1) if 'var_pair' in p]
        by_camera: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for p in pairs:
            by_camera[p['camera']].append(p)
        chosen = {
            camera: _spread(sorted(group, key=lambda p: p['first']), PERSISTENCE_PAIRS)
            for camera, group in by_camera.items()
        }
        load = [(path[p[k]], p[k]) for g in chosen.values() for p in g for k in ('first', 'second')]
        frames = dict(pool.map(_load_job, load, chunksize=1))
        lit = [f for f in pool.map(_lit_job, lit_jobs, chunksize=1) if 'var_raw' in f]
    summary: dict[str, Any] = {
        'unit_notes': (
            'sigmas in raw DN before the 8-bit rounding; calibrated DN is CALIB I/F times the '
            'frame DN per unit I/F'
        ),
        'cameras': {},
    }
    for camera in sorted(by_camera):
        lit_camera = [f for f in lit if f['camera'] == camera]
        summary['cameras'][camera] = {
            'dark_pairs': _pair_summary(by_camera[camera]),
            'persistence': _persistence(chosen[camera], frames),
            'lit_frames': _lit_summary(lit_camera, unfitted[camera]),
            'pair_values': sorted(by_camera[camera], key=lambda p: p['first']),
            'lit_values': sorted(lit_camera, key=lambda f: f['frame']),
        }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    text = json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + '\n'
    (args.out_dir / 'noise_split.json').write_text(text)
    print(
        json.dumps(
            {
                c: {k: v for k, v in e.items() if not k.endswith('_values')}
                for c, e in summary['cameras'].items()
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == '__main__':
    main()
