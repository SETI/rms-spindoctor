"""Measure the large-scale pattern of the Voyager dark sky on real calibrated frames.

Usage::

    python -m util.vgiss_dn_scale.measure_sky_pattern [--out-dir DIR] [--workers N]

The realism match states a frame's sky level as the median of the darkest quarter of its
near-uniform tiles.  A flat sky puts that quarter at the frame's level, and the real sky
puts it a few tenths of a DN below, because the real sky is not flat.  This script
measures that pattern for each camera, so the simulator can draw it.

Frames.  The lit frames of ``measure_sky.py`` that it used for the sky level (the ``lit``
rows of ``results/sky_frames.csv`` with status ``ok``), read again from their RAW,
CLEANED, and CALIB products.  A frame's dark 32 by 32 patches are those of
``measure_sky.py`` (:func:`~util.vgiss_dn_scale.measure_sky.dark_patches`), on the same 24
by 24 grid of the 800 by 800 raw frame, with the same DN per unit I/F.  A frame needs at
least 30 dark patches (``MIN_PATCHES``) to be fitted.

Patch level.  The mean of the patch's calibrated DN (CALIB I/F times the frame's DN per
unit I/F) over the pixels whose RAW value lies within the patch's outlier limit
(:func:`~util.vgiss_dn_scale.measure_sky.outlier_limit`), so a hot pixel does not move it.
The mean is used because the median of the quantized CALIB counts moves in steps.  The
noise of a patch mean is about the sky noise over 32, near 0.02 DN.

Pattern.  The coordinates ``v`` and ``u`` run from -1 to 1 across the raw frame's lines
and samples (``v = (line + 0.5) / 400 - 1`` at a patch center).  Each frame's patch levels
are fitted by least squares with a constant and five terms: ``v``, ``u``, ``P2(v)``,
``P2(u)``, and ``v u``, where ``P2(x) = (3 x^2 - 1) / 2``.  Every term but the constant
averages to 0 over the frame, so the constant is the frame's mean level.  The camera's
values are, per term, the median of the frames' coefficients and their robust spread
(1.4826 times the median absolute deviation).  The fraction of each frame's patch variance
taken by the fit, and by a plane alone, is reported, with the robust spread of the patches
about the fit.

Two checks say whether the pattern is fixed to the detector or drawn anew on each frame.
The frames' residuals about their own median level, mapped onto the patch grid and
averaged over the frames, give a fixed map.  The frames are split at random into two
halves (``SPLIT_SEED``).  The correlation of the two halves' maps, over the cells that
both cover, is near 1 for a fixed pattern and near 0 for a pattern drawn per frame.  The
correlation of the residuals of two patches a lag of 1 to 16 patches apart, along the
lines and the samples, gives the pattern's scale.

Darkest quarter.  A frame's darkest-quarter offset is the median of its patches at or
below their 25th percentile, less the median of all its patches.  It is the realism
match's statistic, taken on the dark patches.  It is reported on the patch levels, on each
frame's fitted surface alone, and on surfaces drawn with the camera's spreads, ``DRAWS``
per frame at that frame's patch centers (``DRAW_SEED``), each coefficient drawn from a
normal of zero mean and the term's spread.  The camera's value is the median over frames.

Outputs, in ``--out-dir`` (default ``util/vgiss_dn_scale/results``): ``sky_pattern.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pdsparser
from util.vgiss_dn_scale.measure_dn_scale import REFERENCE_SUN_DISTANCE_AU, _load_rows, _read
from util.vgiss_dn_scale.measure_sky import (
    GRID_PATCHES,
    GRID_START_PX,
    PATCH_PX,
    _json_ready,
    _robust,
    _scale_table,
    dark_patches,
    outlier_limit,
    usable_mask,
)

#: The fewest dark patches a frame needs for its pattern to be fitted.
MIN_PATCHES = 30

#: The half side of the raw frame, in pixels: ``v`` and ``u`` are -1 and 1 at its edges.
HALF_FRAME_PX = 400.0

#: The fitted terms after the constant, in the order of :func:`pattern_basis`'s columns.
TERMS = ('line', 'sample', 'line_squared', 'sample_squared', 'line_sample')

#: The lags, in patches, of the residuals' correlation.
LAGS = (1, 2, 4, 8, 12, 16)

#: The fewest frames covering a patch cell for it to enter the fixed map's spread.
MIN_CELL_FRAMES = 20

#: The seeds of the random split of the frames and of the drawn surfaces.
SPLIT_SEED = 0
DRAW_SEED = 1

#: The surfaces drawn per frame for the darkest-quarter check.
DRAWS = 20


def pattern_basis(v: np.ndarray, u: np.ndarray) -> np.ndarray:
    """The fitted columns at positions ``(v, u)``: a constant, then the terms of :data:`TERMS`.

    Parameters:
        v: The line coordinate, -1 to 1 across the frame.
        u: The sample coordinate, -1 to 1 across the frame.

    Returns:
        An array of one row per position and six columns: 1, ``v``, ``u``, ``P2(v)``,
        ``P2(u)``, and ``v u``.
    """
    return np.stack([np.ones_like(v), v, u, 1.5 * v * v - 0.5, 1.5 * u * u - 0.5, v * u], axis=1)


def patch_coordinates(corners: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The ``(v, u)`` coordinates of the centers of patches with the given corners.

    Parameters:
        corners: One row per patch, its first line and first sample.

    Returns:
        The line and the sample coordinates, -1 to 1 across the raw frame.
    """
    center = corners + PATCH_PX / 2.0
    return center[:, 0] / HALF_FRAME_PX - 1.0, center[:, 1] / HALF_FRAME_PX - 1.0


def darkest_quarter_offset(levels: np.ndarray) -> float:
    """The median of the levels at or below their 25th percentile, less their median."""
    cutoff = float(np.quantile(levels, 0.25))
    return float(np.median(levels[levels <= cutoff]) - np.median(levels))


def fit_frame(corners: np.ndarray, levels: np.ndarray) -> dict[str, Any]:
    """Fit one frame's patch levels with the constant and the five terms.

    Parameters:
        corners: One row per dark patch, its first line and first sample.
        levels: Each patch's level, in calibrated DN.

    Returns:
        The coefficients of :data:`TERMS` with the constant as ``level``, the fractions of
        the patch variance taken by the fit (``r2_quadratic``) and by a plane alone
        (``r2_plane``), the robust spread of the patches about the fit, and the
        darkest-quarter offsets of the patch levels and of the fitted surface at the patches.
    """
    v, u = patch_coordinates(corners)
    basis = pattern_basis(v, u)
    coefficients = np.linalg.lstsq(basis, levels, rcond=None)[0]
    plane = np.linalg.lstsq(basis[:, :3], levels, rcond=None)[0]
    surface = basis @ coefficients
    total = float(np.sum((levels - levels.mean()) ** 2))
    residual = levels - surface
    spread = 1.4826 * float(np.median(np.abs(residual - np.median(residual))))
    return {
        'level': float(coefficients[0]),
        **{term: float(c) for term, c in zip(TERMS, coefficients[1:], strict=True)},
        'r2_quadratic': 1.0 - float(np.sum(residual**2)) / total,
        'r2_plane': 1.0 - float(np.sum((levels - basis[:, :3] @ plane) ** 2)) / total,
        'residual_robust_sigma_dn': spread,
        'darkest_quarter_dn': darkest_quarter_offset(levels),
        'darkest_quarter_of_fit_dn': darkest_quarter_offset(surface),
    }


def residual_map(corners: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """The patch levels less their median, on the patch grid, NaN where no dark patch lies."""
    grid = np.full((GRID_PATCHES, GRID_PATCHES), np.nan)
    row = (corners[:, 0] - GRID_START_PX) // PATCH_PX
    col = (corners[:, 1] - GRID_START_PX) // PATCH_PX
    grid[row, col] = levels - np.median(levels)
    return grid


def lag_correlations(maps: list[np.ndarray]) -> dict[str, float | None]:
    """The median over frames of the correlation of residuals ``LAGS`` patches apart.

    Pairs are taken along the lines and along the samples together.  A frame with fewer than
    ``MIN_PATCHES`` pairs at a lag is left out at that lag.

    Parameters:
        maps: Each frame's :func:`residual_map`.

    Returns:
        The median correlation at each lag, keyed by the lag, None without any frame.
    """
    out: dict[str, float | None] = {}
    for lag in LAGS:
        values = []
        for grid in maps:
            first = np.concatenate([grid[:, :-lag].ravel(), grid[:-lag, :].ravel()])
            second = np.concatenate([grid[:, lag:].ravel(), grid[lag:, :].ravel()])
            both = np.isfinite(first) & np.isfinite(second)
            if both.sum() >= MIN_PATCHES:
                values.append(float(np.corrcoef(first[both], second[both])[0, 1]))
        out[str(lag)] = float(np.median(values)) if values else None
    return out


def fixed_map_check(maps: list[np.ndarray]) -> dict[str, Any]:
    """Whether the residual pattern is fixed to the detector.

    Parameters:
        maps: Each frame's :func:`residual_map`.

    Returns:
        The correlation of the mean maps of two random halves of the frames over the cells
        both cover, and the spread (standard deviation) of the mean map of all frames over the
        cells covered by at least ``MIN_CELL_FRAMES`` frames, in DN.
    """
    stack = np.array(maps)
    order = np.random.default_rng(SPLIT_SEED).permutation(len(stack))
    halves = [_nan_mean(stack[order[k::2]]) for k in (0, 1)]
    both = np.isfinite(halves[0]) & np.isfinite(halves[1])
    covered = np.sum(np.isfinite(stack), axis=0) >= MIN_CELL_FRAMES
    return {
        'split_half_correlation': float(np.corrcoef(halves[0][both], halves[1][both])[0, 1]),
        'mean_map_spread_dn': float(np.std(_nan_mean(stack)[covered])),
    }


def _nan_mean(stack: np.ndarray) -> np.ndarray:
    """The mean over the first axis of the finite values, NaN where there are none."""
    count = np.sum(np.isfinite(stack), axis=0)
    total = np.nansum(stack, axis=0)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def drawn_darkest_quarter(corners_by_frame: list[np.ndarray], spreads: dict[str, float]) -> float:
    """The median darkest-quarter offset of surfaces drawn with the camera's spreads.

    Parameters:
        corners_by_frame: Each frame's dark-patch corners.
        spreads: Each term's spread, keyed as in :data:`TERMS`, in DN.

    Returns:
        The median, over the frames, of the median over ``DRAWS`` draws of the offset of
        the drawn surface at the frame's patch centers.
    """
    rng = np.random.default_rng(DRAW_SEED)
    sigma = np.array([spreads[term] for term in TERMS])
    medians = []
    for corners in corners_by_frame:
        v, u = patch_coordinates(corners)
        basis = pattern_basis(v, u)[:, 1:]
        offsets = [
            darkest_quarter_offset(basis @ (sigma * rng.standard_normal(len(TERMS))))
            for _ in range(DRAWS)
        ]
        medians.append(float(np.median(offsets)))
    return float(np.median(medians))


def frame_patches(
    raw: np.ndarray, cleaned: np.ndarray, counts: np.ndarray, sky_dn: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """One frame's dark-patch corners and levels.

    Parameters:
        raw: The RAW DN image.
        cleaned: The CLEANED DN image.
        counts: The CALIB counts, whose clipped pixels are unusable.
        sky_dn: The CALIB frame in calibrated DN.

    Returns:
        The corners, one row of first line and first sample per dark patch of
        :func:`~util.vgiss_dn_scale.measure_sky.dark_patches`, and each patch's level: the
        mean calibrated DN of its pixels within its outlier limit.
    """
    usable = usable_mask(raw, cleaned, counts)
    corners = np.array(dark_patches(raw, usable, sky_dn), dtype=int).reshape(-1, 2)
    levels = []
    for y, x in corners:
        window = (slice(y, y + PATCH_PX), slice(x, x + PATCH_PX))
        median, limit = outlier_limit(raw[window])
        kept = np.abs(raw[window] - median) <= limit
        levels.append(float(np.mean(sky_dn[window][kept])))
    return corners, np.array(levels)


def _process(job: tuple[dict[str, Any], float]) -> dict[str, Any]:
    """Read one frame's products and measure its dark patches."""
    row, scale = job
    directory, frame = Path(row['path']), row['frame']
    raw = _read(directory, frame, 'RAW').astype(float)
    cleaned = _read(directory, frame, 'CLEANED').astype(float)
    label = pdsparser.PdsLabel.from_file(directory / f'{frame}_CALIB.LBL')
    counts = _read(directory, frame, 'CALIB').astype(float)
    if_scale = float(label['IMAGE']['REFLECTANCE_SCALING_FACTOR'])
    dn_per_if = scale * row['exposure_sec'] * (REFERENCE_SUN_DISTANCE_AU / row['sun_au']) ** 2
    corners, levels = frame_patches(raw, cleaned, counts, counts * if_scale * dn_per_if)
    return {
        'camera': row['camera'],
        'frame': frame,
        'corners': corners.tolist(),
        'levels': levels.tolist(),
    }


def camera_summary(frames: list[dict[str, Any]]) -> dict[str, Any]:
    """One camera's pattern values from its measured frames.

    Parameters:
        frames: Each frame's ``corners`` and ``levels``; frames with fewer than
            ``MIN_PATCHES`` patches are left out.

    Returns:
        The frames and patches used, each term's robust summary over the frames, the
        medians of the fit fractions and of the spread about the fit, the lag correlations,
        the fixed-map check, and the darkest-quarter offsets of the patches, of the fitted
        surfaces, and of drawn surfaces.
    """
    used = [f for f in frames if len(f['levels']) >= MIN_PATCHES]
    corners = [np.asarray(f['corners'], dtype=int) for f in used]
    levels = [np.asarray(f['levels'], dtype=float) for f in used]
    fits = [fit_frame(c, lv) for c, lv in zip(corners, levels, strict=True)]
    maps = [residual_map(c, lv) for c, lv in zip(corners, levels, strict=True)]
    terms = {term: _robust([fit[term] for fit in fits]) for term in TERMS}
    spreads = {term: terms[term]['robust_sigma'] for term in TERMS}
    return {
        'frames': len(used),
        'patches': int(sum(len(lv) for lv in levels)),
        'terms_dn': terms,
        'r2_quadratic_median': float(np.median([fit['r2_quadratic'] for fit in fits])),
        'r2_plane_median': float(np.median([fit['r2_plane'] for fit in fits])),
        'residual_robust_sigma_dn_median': float(
            np.median([fit['residual_robust_sigma_dn'] for fit in fits])
        ),
        'lag_correlation_by_patches': lag_correlations(maps),
        'fixed_map': fixed_map_check(maps),
        'darkest_quarter_dn': {
            'patches': float(np.median([fit['darkest_quarter_dn'] for fit in fits])),
            'fitted_surfaces': float(np.median([fit['darkest_quarter_of_fit_dn'] for fit in fits])),
            'drawn_surfaces': drawn_darkest_quarter(corners, spreads),
        },
    }


def _jobs(holdings: Path, results: Path) -> list[tuple[dict[str, Any], float]]:
    """The lit frames used by ``measure_sky.py``, with their index rows and DN scales."""
    rows, _ = _load_rows(holdings)
    by_frame = {(r['volume'], r['frame']): r for r in rows}
    scales = _scale_table(results / 'dn_scale.json')
    jobs = []
    with open(results / 'sky_frames.csv', newline='') as handle:
        for entry in csv.DictReader(handle):
            if entry['kind'] != 'lit' or entry['status'] != 'ok':
                continue
            row = {
                **by_frame[(entry['volume'], entry['frame'])],
                'camera': entry['camera'],
                'sun_au': float(entry['sun_au']),
                'exposure_sec': float(entry['exposure_sec']),
            }
            jobs.append((row, scales[(entry['camera'], entry['filter'])]))
    return jobs


def main() -> None:
    """Measure every frame, then write each camera's summary."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out-dir', type=Path, default=Path(__file__).parent / 'results')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    jobs = _jobs(Path(os.environ['PDS3_HOLDINGS_DIR']), Path(__file__).parent / 'results')
    with multiprocessing.Pool(args.workers) as pool:
        measured = pool.map(_process, jobs)
    by_camera: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for frame in measured:
        by_camera[frame['camera']].append(frame)
    summary = {
        'unit_notes': (
            'DN are calibrated DN: CALIB I/F times the frame DN per unit I/F of measure_sky.py. '
            'Coordinates v and u run from -1 to 1 across the raw frame lines and samples; the '
            'terms are v, u, (3 v^2 - 1) / 2, (3 u^2 - 1) / 2, and v u.'
        ),
        'cameras': {camera: camera_summary(frames) for camera, frames in sorted(by_camera.items())},
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_json_ready(summary), indent=2, sort_keys=True, allow_nan=False) + '\n'
    (args.out_dir / 'sky_pattern.json').write_text(text)
    print(text)


if __name__ == '__main__':
    main()
