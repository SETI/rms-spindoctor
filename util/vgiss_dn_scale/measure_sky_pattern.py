"""Measure the large-scale pattern of the Voyager dark sky on real calibrated frames.

Usage::

    python -m util.vgiss_dn_scale.measure_sky_pattern [--out-dir DIR] [--workers N]
    python -m util.vgiss_dn_scale.measure_sky_pattern --matched [--out-dir DIR] [--workers N]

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

Frames.  Each fitted frame is listed with its target and time from ``sky_frames.csv``, its
patch count, its coefficient of ``v``, and its darkest-quarter offset.  Two summaries use
the list.

* Close pairs: over the pairs of frames of one camera taken at most ``CLOSE_SEC`` apart,
  the quartiles of the difference of their coefficients of ``v``, without sign, and the
  median difference over the other pairs of one camera.
* Moon frames: a frame whose target is a planet (``PLANETS``) or ends in ``RINGS`` is a
  planet frame, and every other frame is a moon frame.  For each camera, the count and
  the median darkest-quarter offset of each group, and a one-sided permutation test of
  whether the moon frames' darkest quarter is shallower.  The statistic is the mean rank
  of the moon frames' offsets less that of the planet frames', with ranks over the
  camera's frames divided by their count plus 1.  ``PERMUTATIONS`` shuffles of the labels
  within each camera (``PERMUTATION_SEED``) give each camera's p, and the sum of the
  cameras' statistics gives the pooled p.

Matched frames (``--matched``).  The realism match reads a frame's darkest quarter on
its own tiles, and the pattern is measured on the dark patches of other frames.  This
stage takes the steps between the two on the matched frames of
``measure_matched_sky.py``.  It reads ``matched_sky.json`` and ``sky_pattern.json`` from
``--out-dir``, and renders each frame's twin as the realism match does.  Every offset is
:func:`darkest_quarter_offset`, in DN.

* Per frame, on the real frame: its dark patches and their levels on CALIB, as above,
  with the fit's coefficient of ``v`` (``line_dn``) and the offset
  (``dark_patches_dn``) for a frame with at least ``MIN_PATCHES`` patches.  The offset
  of the same patches read on the GEOMED pixels that map into each through the
  tiepoints (``geomed_footprints_dn``), and on the 32 by 32 GEOMED tile centered where
  each patch's center maps (``geomed_tiles_dn``).  ``realism_dn`` is the realism
  match's darkest quarter less the far-sky level, from ``matched_sky.json``.
* Per frame, on the twin: the status of the realism match's sky pair
  (``pair_status``), the twin's darkest quarter less the far-sky level (``twin_dn``),
  its uniform tiles (``tiles``), and the offset of the twin's dark patches read on the
  raw grid through the camera's map less that on their GEOMED footprints
  (``twin_resample_dn``).  ``noise_offset_dn`` is the realism match's darkest quarter
  of the twin rendered without the pattern, less the far-sky level.
* ``population_deeper`` is the fraction of the camera's frames of ``sky_pattern.json``
  whose dark patches give a deeper offset than the frame's.
* Per camera, over the frames whose pair is compared (the compared frames): surfaces
  are drawn with the camera's spreads at the raw-grid positions of each frame's dark
  patches and of its twin's tiles.  A frame's value is the median over ``FRAME_DRAWS``
  surfaces of the offset from the median of the surface's values, or from its level
  (``drawn_tiles_from_level_dn``), and the camera's value the median over frames.  In
  ``SETS`` simulated sets of the compared frames, each twin draws one surface and adds
  its noise offset, and ``one_draw_per_frame`` gives the percentiles of the camera's
  median offset and the fraction of them deeper than the twins' median
  (``twin_shallower_than``).  ``one_draw_per_sequence`` does the same with the twins of
  one sequence sharing one surface, and gives the fraction of the simulated medians
  deeper than the real median (``real_shallower_than``).  A sequence is a chain of
  frames of one camera each taken at most ``CLOSE_SEC`` after the one before.  The
  frames' surfaces and the sets draw from two streams of ``MATCHED_DRAW_SEED``.

Outputs, in ``--out-dir`` (default ``util/vgiss_dn_scale/results``):
``sky_pattern.json``, or ``sky_pattern_matched.json`` with ``--matched``.
"""

from __future__ import annotations

# The package applies its NumPy SIMD pin on import, so it comes before NumPy.
import tests  # noqa: F401  # isort: skip

import argparse
import contextlib
import csv
import json
import math
import multiprocessing
import os
from collections import defaultdict
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pdsparser
from scipy import ndimage, stats
from tests.integration.sidecar import Sidecar
from util.sim_realism.sim_realism import (
    FrameRecord,
    _border_marker,
    _frame_samples_real,
    _resolve_image_url,
    _sim_obs_for_record,
    discover_cohort,
    twin_saturation_level,
)
from util.sim_realism.sim_realism_sky import pair_sky
from util.sim_realism.sim_realism_support import (
    FrameSamples,
    _sky_and_signal_patches,
    extract_pixel_samples,
)
from util.vgiss_dn_scale.measure_dn_scale import REFERENCE_SUN_DISTANCE_AU, _load_rows, _read
from util.vgiss_dn_scale.measure_matched_sky import (
    TILE_PX,
    calib_to_geomed,
    geomed_to_calib,
    read_tiepoints,
)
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

from spindoctor.obs import ObsVoyagerISS
from spindoctor.sim.render.detector import chain
from spindoctor.sim.render.driver import clear_render_caches
from spindoctor.sim.render.raw_grid import raw_grid_map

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

#: The longest time, in seconds, between two frames of one camera taken close together.
#: Over a day apart, two frames' coefficients of ``v`` differ by about as much as any two.
CLOSE_SEC = 5400.0

#: The targets, as the PDS3 index spells them, that are planets.
PLANETS = frozenset({'JUPITER', 'SATURN', 'URANUS', 'NEPTUNE'})

#: The label shuffles of the moon-frame test, and their seed.
PERMUTATIONS = 100_000
PERMUTATION_SEED = 2

#: The surfaces drawn for each matched frame's median darkest-quarter offset.
FRAME_DRAWS = 4000

#: The simulated sets of the compared frames.
SETS = 20000

#: The seed of the surfaces drawn for the compared frames.
MATCHED_DRAW_SEED = 3

#: The side of the raw grid and of the GEOMED grid, in pixels.
RAW_PX = 800
GEOMED_PX = 1000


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
        offsets = drawn_offsets(pattern_basis(v, u)[:, 1:], sigma, draws=DRAWS, rng=rng)
        medians.append(float(np.median(offsets)))
    return float(np.median(medians))


def drawn_offsets(
    basis: np.ndarray,
    sigma: np.ndarray,
    *,
    draws: int,
    rng: np.random.Generator,
    from_level: bool = False,
    coefficients: np.ndarray | None = None,
) -> np.ndarray:
    """The darkest-quarter offsets of surfaces drawn at a set of positions.

    Parameters:
        basis: The five terms at each position, one row per position (the columns of
            :func:`pattern_basis` after the constant).
        sigma: Each term's spread, in DN.
        draws: The number of surfaces.
        rng: The generator of the coefficients, read one surface's five terms at a time.
        from_level: Whether the offset is taken from the surface's level, 0, instead of
            the median of its values at the positions.
        coefficients: Standard normal coefficients, one row of five per surface, to use
            instead of drawing them; ``draws`` and ``rng`` are then unused.

    Returns:
        Each surface's offset: the median of its values at or below their 25th
        percentile, less their median or the level, in DN.
    """
    if coefficients is None:
        coefficients = rng.standard_normal((draws, len(TERMS)))
    values = (sigma * coefficients) @ basis.T
    cutoff = np.quantile(values, 0.25, axis=1, keepdims=True)
    darkest = np.nanmedian(np.where(values <= cutoff, values, np.nan), axis=1)
    return np.asarray(darkest if from_level else darkest - np.median(values, axis=1))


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
        'target': row['target'],
        'time_utc': row['time_utc'],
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


def frame_table(frames: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each fitted frame's target, time, patch count, coefficient of ``v``, and offset.

    Parameters:
        frames: Each frame's ``camera``, ``frame``, ``target``, ``time_utc``,
            ``corners``, and ``levels``; frames with fewer than ``MIN_PATCHES`` patches
            are left out.

    Returns:
        One entry per fitted frame, ordered by camera and frame.
    """
    out = []
    for f in sorted(frames, key=lambda f: (f['camera'], f['frame'])):
        if len(f['levels']) < MIN_PATCHES:
            continue
        fit = fit_frame(np.asarray(f['corners'], dtype=int), np.asarray(f['levels'], dtype=float))
        out.append(
            {
                **{key: f[key] for key in ('camera', 'frame', 'target', 'time_utc')},
                'patches': len(f['levels']),
                'line': fit['line'],
                'darkest_quarter_dn': fit['darkest_quarter_dn'],
            }
        )
    return out


def close_pairs(table: list[dict[str, Any]]) -> dict[str, Any]:
    """How alike the coefficients of ``v`` of frames taken close together are.

    Parameters:
        table: The entries of :func:`frame_table`.

    Returns:
        The count of the pairs of one camera taken at most ``CLOSE_SEC`` apart, the
        quartiles of their difference of the coefficient of ``v`` without sign, and the
        count and the median difference of the other pairs of one camera, in DN.
    """
    close: list[float] = []
    other: list[float] = []
    for first, second in combinations(table, 2):
        if first['camera'] != second['camera']:
            continue
        gap = datetime.fromisoformat(first['time_utc']) - datetime.fromisoformat(second['time_utc'])
        difference = abs(first['line'] - second['line'])
        (close if abs(gap.total_seconds()) <= CLOSE_SEC else other).append(difference)
    return {
        'pairs': len(close),
        'line_difference_dn': {
            'p25': float(np.percentile(close, 25)),
            'median': float(np.median(close)),
            'p75': float(np.percentile(close, 75)),
        },
        'other_pairs': len(other),
        'other_line_difference_dn_median': float(np.median(other)),
    }


def is_moon_target(target: str) -> bool:
    """Whether a measured frame's target is a moon: a target other than a planet or rings."""
    return target not in PLANETS and not target.endswith('RINGS')


def moon_frames(table: list[dict[str, Any]]) -> dict[str, Any]:
    """Whether the moon frames' darkest quarter is shallower than the planet frames'.

    Parameters:
        table: The entries of :func:`frame_table`.

    Returns:
        For each camera, the count and the median darkest-quarter offset of the moon and
        of the planet frames and the one-sided p of the permutation test; and the pooled
        p.  See the module docstring.
    """
    rng = np.random.default_rng(PERMUTATION_SEED)
    by_camera: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in table:
        by_camera[entry['camera']].append(entry)
    cameras = {}
    pooled_observed = 0.0
    pooled_null = np.zeros(PERMUTATIONS)
    for camera, entries in sorted(by_camera.items()):
        offsets = np.array([e['darkest_quarter_dn'] for e in entries])
        moon = np.array([is_moon_target(e['target']) for e in entries])
        ranks = stats.rankdata(offsets) / (len(offsets) + 1)
        shuffled = rng.permuted(np.tile(moon, (PERMUTATIONS, 1)), axis=1)
        null = _rank_gap(ranks, shuffled)
        observed = float(_rank_gap(ranks, moon[np.newaxis, :])[0])
        cameras[camera] = {
            'moon_frames': int(moon.sum()),
            'moon_darkest_quarter_dn': float(np.median(offsets[moon])),
            'planet_frames': int((~moon).sum()),
            'planet_darkest_quarter_dn': float(np.median(offsets[~moon])),
            'p_one_sided': float(np.mean(null >= observed - 1e-12)),
        }
        pooled_observed += observed
        pooled_null += null
    return {
        'cameras': cameras,
        'pooled_p_one_sided': float(np.mean(pooled_null >= pooled_observed - 1e-12)),
    }


def _rank_gap(ranks: np.ndarray, moon: np.ndarray) -> np.ndarray:
    """The moon frames' mean rank less the planet frames', for each row of labels."""
    count = moon.sum(axis=1)
    return np.asarray((moon @ ranks) / count - ((~moon) @ ranks) / (moon.shape[1] - count))


def footprint_levels(
    image: np.ndarray, raw_v: np.ndarray, raw_u: np.ndarray, corners: np.ndarray
) -> np.ndarray:
    """The mean of the image pixels whose raw-grid position lies inside each raw patch.

    Parameters:
        image: The GEOMED image.
        raw_v: Each GEOMED pixel's raw line, 0-based, NaN off the raw grid.
        raw_u: Each GEOMED pixel's raw sample, the same shape.
        corners: One row per raw patch, its first line and first sample.

    Returns:
        Each patch's mean, NaN for a patch without such a pixel.
    """
    out = []
    for y, x in corners:
        inside = (
            (raw_v >= y - 0.5)
            & (raw_v < y + PATCH_PX - 0.5)
            & (raw_u >= x - 0.5)
            & (raw_u < x + PATCH_PX - 0.5)
        )
        out.append(float(image[inside].mean()) if inside.any() else np.nan)
    return np.array(out)


def centered_tile_levels(
    image: np.ndarray, geo_v: np.ndarray, geo_u: np.ndarray, corners: np.ndarray
) -> np.ndarray:
    """The mean of the GEOMED tile centered where each raw patch's center maps.

    Parameters:
        image: The GEOMED image.
        geo_v: Each raw pixel's GEOMED row, 0-based, NaN off the GEOMED grid.
        geo_u: Each raw pixel's GEOMED column, the same shape.
        corners: One row per raw patch, its first line and first sample.

    Returns:
        Each patch's tile mean, NaN where the tile leaves the image.
    """
    out = []
    half = TILE_PX // 2
    for y, x in corners:
        v, u = (
            geo_v[y + PATCH_PX // 2, x + PATCH_PX // 2],
            geo_u[y + PATCH_PX // 2, x + PATCH_PX // 2],
        )
        if not (np.isfinite(v) and np.isfinite(u)):
            out.append(np.nan)
            continue
        v0, u0 = round(float(v)) - half, round(float(u)) - half
        if min(v0, u0) < 0 or max(v0, u0) + TILE_PX > image.shape[0]:
            out.append(np.nan)
            continue
        out.append(float(image[v0 : v0 + TILE_PX, u0 : u0 + TILE_PX].mean()))
    return np.array(out)


def _finite_offset(levels: np.ndarray) -> float:
    """The darkest-quarter offset of the finite levels."""
    return darkest_quarter_offset(levels[np.isfinite(levels)])


def _no_pattern(*args: Any, **kwargs: Any) -> None:
    """Leave a frame's DN plane without a sky pattern."""


def render_twin(record: FrameRecord, *, pattern: bool) -> tuple[np.ndarray, FrameSamples]:
    """Render a real frame's twin as the realism match does, with or without its pattern.

    Parameters:
        record: The real frame's record.
        pattern: Whether the twin draws the camera's sky pattern.  Without it, the
            renderer's pattern step leaves the plane as it is, and every other step is the
            realism match's.

    Returns:
        The twin in I/F, and its samples as the realism match extracts them.
    """
    clear_render_caches()
    # The pattern is the renderer's own step, so the twin without it replaces that step.
    leave_out = mock.patch.object(chain, 'add_sky_pattern', _no_pattern)
    with contextlib.nullcontext() if pattern else leave_out:
        obs, _ = _sim_obs_for_record(record)
        data = np.asarray(obs.data, dtype=float)
    samples, _ = extract_pixel_samples(
        data,
        exposure_stratum=record.stratum,
        saturation_level=twin_saturation_level(record),
        marker_value=_border_marker(obs, record.instrument),
    )
    return data, samples


def measure_matched_frame(job: dict[str, Any]) -> dict[str, Any]:
    """Measure one matched frame's darkest quarter step by step (module docstring)."""
    sidecar: Sidecar = job['sidecar']
    camera, frame, dn_per_if, far = job['camera'], job['frame'], job['dn_per_if'], job['far_dn']
    real = _frame_samples_real(sidecar, camera)
    if real is None:
        raise ValueError(f'{frame}: the realism match leaves the frame out')
    samples_real, record, _ = real
    frame_dir = Path(str(_resolve_image_url(sidecar.image_url).get_local_path())).parent
    obs = ObsVoyagerISS.from_file(frame_dir / f'{frame}_GEOMED.IMG')
    raw = _read(frame_dir, frame, 'RAW').astype(float)
    cleaned = _read(frame_dir, frame, 'CLEANED').astype(float)
    counts = _read(frame_dir, frame, 'CALIB').astype(float)
    label = pdsparser.PdsLabel.from_file(frame_dir / f'{frame}_CALIB.LBL')
    calib_dn = counts * float(label['IMAGE']['REFLECTANCE_SCALING_FACTOR']) * dn_per_if
    corners, levels = frame_patches(raw, cleaned, counts, calib_dn)
    out: dict[str, Any] = {
        'camera': camera,
        'frame': frame,
        'target': job['target'],
        'time_sec': float(obs.midtime),
        'realism_dn': job['realism_dn'],
        'patches': len(levels),
        'patch_vu': None,
    }
    twin_if, samples_twin = render_twin(record, pattern=True)
    pair = pair_sky(record, samples_real, samples_twin, twins_with_sky=True)
    out['pair_status'] = pair.status.value
    out['twin_dn'] = pair.sim_level * dn_per_if - far
    twin_dn = np.nan_to_num(twin_if * dn_per_if)
    rmap = raw_grid_map(camera, RAW_PX, GEOMED_PX)
    if len(levels) >= MIN_PATCHES:
        fit = fit_frame(corners, levels)
        out['line_dn'] = fit['line']
        out['dark_patches_dn'] = fit['darkest_quarter_dn']
        tiepoints = read_tiepoints(frame_dir, frame)
        real_dn = np.asarray(obs.data, dtype=float) * dn_per_if
        grid = np.mgrid[0:GEOMED_PX, 0:GEOMED_PX].astype(float)
        raw_v, raw_u = geomed_to_calib(tiepoints, grid[0], grid[1])
        geo_v, geo_u = calib_to_geomed(tiepoints, counts.shape)
        out['geomed_footprints_dn'] = _finite_offset(
            footprint_levels(real_dn, raw_v, raw_u, corners)
        )
        out['geomed_tiles_dn'] = _finite_offset(
            centered_tile_levels(real_dn, geo_v, geo_u, corners)
        )
        twin_raw = ndimage.map_coordinates(twin_dn, rmap.raw_to_geo, order=1, mode='nearest')
        on_raw = [twin_raw[y : y + PATCH_PX, x : x + PATCH_PX].mean() for y, x in corners]
        out['twin_resample_dn'] = darkest_quarter_offset(np.array(on_raw)) - _finite_offset(
            footprint_levels(twin_dn, rmap.geo_to_raw[0], rmap.geo_to_raw[1], corners)
        )
        out['patch_vu'] = np.column_stack(patch_coordinates(corners)).tolist()
    sky, signal = _sky_and_signal_patches(twin_if)
    centers = np.array([[p.v0, p.u0] for p in sky + signal], dtype=float) + (TILE_PX - 1) / 2.0
    tile_raw = rmap.geo_to_raw_at(centers)
    tile_vu = (tile_raw + 0.5) / HALF_FRAME_PX - 1.0
    out['tiles'] = len(centers)
    out['tile_vu'] = tile_vu[np.isfinite(tile_vu).all(axis=1)].tolist()
    _, samples_flat = render_twin(record, pattern=False)
    flat = pair_sky(record, samples_real, samples_flat, twins_with_sky=True)
    out['noise_offset_dn'] = flat.sim_level * dn_per_if - far
    return out


def sequences(frames: list[dict[str, Any]]) -> list[list[str]]:
    """Chain one camera's frames into sequences by time.

    Parameters:
        frames: Each frame's ``frame`` and ``time_sec``.

    Returns:
        The frames of each sequence, in time order: a frame joins the sequence of the
        frame before it when it is taken at most ``CLOSE_SEC`` later.
    """
    out: list[list[str]] = []
    last = -math.inf
    for f in sorted(frames, key=lambda f: f['time_sec']):
        if f['time_sec'] - last > CLOSE_SEC:
            out.append([])
        out[-1].append(f['frame'])
        last = f['time_sec']
    return out


def matched_summary(
    frames: list[dict[str, Any]], spreads: list[float], population: list[float]
) -> dict[str, Any]:
    """One camera's darkest-quarter values over its compared frames.

    Parameters:
        frames: Each frame's result of :func:`measure_matched_frame`.
        spreads: The camera's spread of each term of :data:`TERMS`, in DN.
        population: The darkest-quarter offset of each of the camera's frames of
            ``sky_pattern.json``, in DN.

    Returns:
        The values of the module docstring; each frame also receives its
        ``population_deeper``.
    """
    frame_rng, set_rng = np.random.default_rng(MATCHED_DRAW_SEED).spawn(2)
    sigma = np.asarray(spreads)
    frames = sorted(frames, key=lambda f: f['frame'])
    fitted = [f for f in frames if f['patch_vu'] is not None]
    for f in fitted:
        f['population_deeper'] = float(np.mean(np.asarray(population) < f['dark_patches_dn']))

    def basis(vu: list[list[float]]) -> np.ndarray:
        array = np.asarray(vu)
        return np.asarray(pattern_basis(array[:, 0], array[:, 1])[:, 1:])

    def frame_median(vu: list[list[float]], *, from_level: bool = False) -> float:
        offsets = drawn_offsets(
            basis(vu), sigma, draws=FRAME_DRAWS, rng=frame_rng, from_level=from_level
        )
        return float(np.median(offsets))

    tiles = [basis(f['tile_vu']) for f in frames]
    noise = np.array([f['noise_offset_dn'] for f in frames])
    per_frame = np.array(
        [drawn_offsets(b, sigma, draws=SETS, rng=set_rng, from_level=True) for b in tiles]
    )
    by_frame = np.median(per_frame + noise[:, np.newaxis], axis=0)
    groups = sequences(frames)
    shared = {name: set_rng.standard_normal((SETS, len(TERMS))) for name in (g[0] for g in groups)}
    first = {name: g[0] for g in groups for name in g}
    per_sequence = np.array(
        [
            drawn_offsets(
                b,
                sigma,
                draws=SETS,
                rng=set_rng,
                from_level=True,
                coefficients=shared[first[f['frame']]],
            )
            for b, f in zip(tiles, frames, strict=True)
        ]
    )
    by_sequence = np.median(per_sequence + noise[:, np.newaxis], axis=0)
    real_median = float(np.median([f['realism_dn'] for f in frames]))
    twins = [f['twin_dn'] for f in frames]
    return {
        'frames': len(frames),
        'frames_with_dark_patches': len(fitted),
        'tiles_median': float(np.median([f['tiles'] for f in frames])),
        'dark_patches_median': float(np.median([f['patches'] for f in fitted])),
        'geomed_footprints_max_dn': max(
            abs(f['geomed_footprints_dn'] - f['dark_patches_dn']) for f in fitted
        ),
        'geomed_tiles_max_dn': max(
            abs(f['geomed_tiles_dn'] - f['dark_patches_dn']) for f in fitted
        ),
        'twin_resample_max_dn': max(abs(f['twin_resample_dn']) for f in fitted),
        'drawn_dark_patches_dn': float(np.median([frame_median(f['patch_vu']) for f in fitted])),
        'drawn_tiles_dn': float(np.median([frame_median(f['tile_vu']) for f in frames])),
        'drawn_tiles_from_level_dn': float(
            np.median([frame_median(f['tile_vu'], from_level=True) for f in frames])
        ),
        'real_dark_patches_dn': float(np.median([f['dark_patches_dn'] for f in fitted])),
        'real_dn': real_median,
        'twin_dn': float(np.median(twins)),
        'noise_offset_median_dn': float(np.median(noise)),
        'one_draw_per_frame': {
            'p16': float(np.percentile(by_frame, 16)),
            'median': float(np.median(by_frame)),
            'p84': float(np.percentile(by_frame, 84)),
            'twin_shallower_than': float(np.mean(by_frame < np.median(twins))),
        },
        'sequences': groups,
        'one_draw_per_sequence': {
            'p16': float(np.percentile(by_sequence, 16)),
            'median': float(np.median(by_sequence)),
            'p84': float(np.percentile(by_sequence, 84)),
            'real_shallower_than': float(np.mean(by_sequence < real_median)),
        },
    }


def _matched_jobs(out_dir: Path) -> list[dict[str, Any]]:
    """The matched frames of ``matched_sky.json``, each with its sidecar and levels."""
    matched = json.loads((out_dir / 'matched_sky.json').read_text())
    cohort = discover_cohort()
    jobs = []
    for f in matched['frames']:
        if 'matched' not in f['roles'] or f.get('far_sky_dn') is None:
            continue
        camera, frame = f['camera'], f['frame']
        sidecar = next(s for s in cohort[camera] if s.image_id.split('_')[0] == frame)
        jobs.append(
            {
                'sidecar': sidecar,
                'camera': camera,
                'frame': frame,
                'target': f['target'],
                'dn_per_if': f['dn_per_if'],
                'far_dn': f['far_sky_dn'],
                'realism_dn': f['realism_dq_dn'] - f['far_sky_dn'],
            }
        )
    return jobs


def run_matched(out_dir: Path, workers: int) -> None:
    """Measure the matched frames and write ``sky_pattern_matched.json``."""
    pattern = json.loads((out_dir / 'sky_pattern.json').read_text())
    jobs = _matched_jobs(out_dir)
    # Each render holds its caches, so a worker takes one frame.
    with multiprocessing.get_context('spawn').Pool(min(workers, 4), maxtasksperchild=1) as pool:
        results = pool.map(measure_matched_frame, jobs, chunksize=1)
    compared = [r for r in results if r['pair_status'] == 'compared']
    by_camera: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in compared:
        by_camera[r['camera']].append(r)
    cameras = {}
    for camera, frames in sorted(by_camera.items()):
        terms = pattern['cameras'][camera]['terms_dn']
        population = [e['darkest_quarter_dn'] for e in pattern['frames'] if e['camera'] == camera]
        spreads = [terms[term]['robust_sigma'] for term in TERMS]
        cameras[camera] = matched_summary(frames, spreads, population)
    drawn = [(c['drawn_tiles_dn'], c['drawn_tiles_from_level_dn']) for c in cameras.values()]
    summary = {
        'unit_notes': (
            'DN are raw 8-bit DN, as in matched_sky.json. Each offset is the median of the '
            'levels at or below their 25th percentile, less the median of all the levels or, '
            'where stated, less the level.'
        ),
        'cameras': cameras,
        'compared_frames': len(compared),
        'noise_offset_median_dn': float(np.median([r['noise_offset_dn'] for r in compared])),
        'reference_max_dn': max(abs(a - b) for a, b in drawn),
        'frames': [
            {k: v for k, v in r.items() if k not in ('patch_vu', 'tile_vu')}
            for r in sorted(results, key=lambda r: (r['camera'], r['frame']))
        ],
    }
    text = json.dumps(_json_ready(summary), indent=2, sort_keys=True, allow_nan=False) + '\n'
    (out_dir / 'sky_pattern_matched.json').write_text(text)
    print(json.dumps(_json_ready(cameras), indent=1))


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
                'target': entry['target'],
                'time_utc': entry['time_utc'],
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
    parser.add_argument(
        '--matched', action='store_true', help='measure the compared frames of the realism match'
    )
    args = parser.parse_args()
    if args.matched:
        run_matched(args.out_dir, args.workers)
        return
    jobs = _jobs(Path(os.environ['PDS3_HOLDINGS_DIR']), Path(__file__).parent / 'results')
    with multiprocessing.Pool(args.workers) as pool:
        measured = pool.map(_process, jobs)
    by_camera: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for frame in measured:
        by_camera[frame['camera']].append(frame)
    summary: dict[str, Any] = {
        'unit_notes': (
            'DN are calibrated DN: CALIB I/F times the frame DN per unit I/F of measure_sky.py. '
            'Coordinates v and u run from -1 to 1 across the raw frame lines and samples; the '
            'terms are v, u, (3 v^2 - 1) / 2, (3 u^2 - 1) / 2, and v u.'
        ),
        'cameras': {camera: camera_summary(frames) for camera, frames in sorted(by_camera.items())},
    }
    table = frame_table(measured)
    summary['frames'] = table
    summary['close_pairs'] = close_pairs(table)
    summary['moon_frames'] = moon_frames(table)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_json_ready(summary), indent=2, sort_keys=True, allow_nan=False) + '\n'
    (args.out_dir / 'sky_pattern.json').write_text(text)
    print(text)


if __name__ == '__main__':
    main()
