"""Measure the Voyager sky pattern's darkest quarter on the realism match's compared frames.

Usage::

    python -m util.vgiss_dn_scale.measure_sky_pattern_matched [--out-dir DIR] [--workers N]

The realism match reads a frame's darkest quarter on its own tiles, and the pattern of
``measure_sky_pattern.py`` is measured on the dark patches of other frames.  This script
goes from one to the other a step at a time on the matched frames of
``measure_matched_sky.py``.  It reads ``matched_sky.json`` and ``sky_pattern.json`` from
``--out-dir``, and renders each frame's twin as the realism match does, at the far-sky
level recorded in ``matched_sky.json``.
Every offset is :func:`~util.vgiss_dn_scale.measure_sky_pattern.darkest_quarter_offset`,
in DN.

* Per frame, on the real frame: its dark patches and their levels on CALIB, as in
  ``measure_sky_pattern.py``, with the fit's coefficient of ``v`` (``line_dn``) and the
  offset (``dark_patches_dn``) for a frame with at least ``MIN_PATCHES`` patches.  The
  offset of the same patches with every pixel in each patch's mean
  (``calib_untrimmed_dn``), read on the GEOMED pixels that map into each through the
  tiepoints (``geomed_footprints_dn``), and on the 32 by 32 GEOMED tile centered where
  each patch's center maps (``geomed_tiles_dn``).  ``realism_dn`` is the realism match's
  darkest quarter less the far-sky level, from ``matched_sky.json``, and ``real_tiles``
  the count of the uniform tiles from which the realism match takes it.
* Per frame, on the twin: the status of the realism match's sky pair (``pair_status``),
  the twin's darkest quarter less the far-sky level (``twin_dn``), its uniform tiles
  (``tiles``), and the difference between the offset of the twin's dark patches read on
  the raw grid through the camera's map and their offset on their GEOMED footprints
  (``twin_resample_dn``).
  ``noise_offset_dn`` is the realism match's darkest quarter of the twin rendered without
  the pattern, less the far-sky level, and ``ceiling_dn`` the dark-sky ceiling less the
  far-sky level.
* ``population_deeper`` is the fraction of the camera's frames of ``sky_pattern.json``
  whose dark patches give a deeper offset than the frame's.
* Per camera, the largest change of a frame's offset at each step, without sign:
  ``outlier_rejection_max_dn`` from ``dark_patches_dn`` to ``calib_untrimmed_dn``,
  ``geomed_footprints_max_dn`` from there to ``geomed_footprints_dn``, and
  ``geomed_tiles_max_dn`` from there to ``geomed_tiles_dn``.
* Per camera, over the frames whose pair is compared (the compared frames): 4000 surfaces
  (``FRAME_DRAWS``) are drawn per frame with the camera's spreads, and each is read at the
  raw-grid positions of the frame's dark patches, of its twin's tiles, and of the real
  frame's tiles.  A frame's value is the median over the surfaces of the offset of their
  darkest quarter from a reference, and the camera's value is the median over frames.  For
  ``drawn_dark_patches_dn``, ``drawn_tiles_dn``, and ``drawn_real_tiles_dn``, the
  reference is the median of the surface's values at the positions read.  For
  ``drawn_tiles_from_level_dn`` it is the surface's level, its mean over the field.  For
  ``drawn_tiles_from_far_sky_dn`` it is the surface's median over the real frame's far-sky
  pixels of ``measure_matched_sky.py``, taken every 16 pixels along each axis
  (``FAR_SKY_STEP_PX``).
* Per camera, 20000 simulated sets (``SETS``) of the compared frames.  In each set every
  twin draws one surface, which is added to the uniform tiles of the twin rendered without
  the pattern, and the darkest quarter is taken on the sums as the realism match takes it
  (:func:`simulated_levels`).  ``one_draw_per_frame`` gives the percentiles of the
  camera's median offset and the fraction of them deeper than the twins' median
  (``twin_shallower_than``).  ``one_draw_per_sequence`` does the same with the twins of
  one sequence sharing one surface, and gives the fraction of the simulated medians deeper
  than the real median (``real_shallower_than``).  A sequence is a chain of frames of one
  camera each taken at most 90 minutes (``CLOSE_SEC``) after the one before.  The frames'
  surfaces and the sets draw from two streams of ``MATCHED_DRAW_SEED``.

The summary's ``reference_max_dn`` is the largest difference over the cameras between
``drawn_tiles_from_level_dn`` and ``drawn_tiles_from_far_sky_dn``.

For the twin without the pattern, the script replaces the renderer's pattern step for the
length of the render.  A scene can turn the pattern off only together with the rest of the
camera's noise, and that noise's offset is what this twin measures.

Outputs, in ``--out-dir`` (default ``util/vgiss_dn_scale/results``):
``sky_pattern_matched.json``.
"""

from __future__ import annotations

# The package applies its NumPy SIMD pin on import, so it comes before NumPy.
import tests  # noqa: F401  # isort: skip

import argparse
import contextlib
import dataclasses
import json
import multiprocessing
from collections import defaultdict
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pdsparser
from scipy import ndimage
from tests.integration.sidecar import Sidecar
from util.sim_realism.noise import SkyPatch
from util.sim_realism.sim_realism import (
    FrameRecord,
    _border_marker,
    _frame_samples_real,
    _resolve_image_url,
    _sim_obs_for_record,
    discover_cohort,
    twin_saturation_level,
)
from util.sim_realism.sim_realism_sky import _dark_sky_ceiling_level, pair_sky
from util.sim_realism.sim_realism_support import (
    FrameSamples,
    _sky_and_signal_patches,
    extract_pixel_samples,
)
from util.vgiss_dn_scale.measure_dn_scale import _read
from util.vgiss_dn_scale.measure_matched_sky import (
    FAR_SKY_PX,
    TILE_PX,
    body_discs,
    calib_to_geomed,
    geomed_to_calib,
    read_geomed_counts,
    read_tiepoints,
    sky_and_distance,
)
from util.vgiss_dn_scale.measure_sky import PATCH_PX, _json_ready
from util.vgiss_dn_scale.measure_sky_pattern import (
    HALF_FRAME_PX,
    MIN_PATCHES,
    TERMS,
    darkest_quarter_offset,
    darkest_quarters,
    drawn_values,
    fit_frame,
    frame_patches,
    patch_coordinates,
    pattern_basis,
    sequences,
)

from spindoctor.obs import ObsVoyagerISS
from spindoctor.sim.render.detector import chain
from spindoctor.sim.render.driver import clear_render_caches
from spindoctor.sim.render.raw_grid import RawGridMap, raw_grid_map

#: The surfaces drawn for each matched frame's median darkest-quarter offset.
FRAME_DRAWS = 4000

#: The simulated sets of the compared frames.
SETS = 20000

#: The seed of the surfaces drawn for the compared frames.
MATCHED_DRAW_SEED = 3

#: The side of the raw grid and of the GEOMED grid, in pixels.
RAW_PX = 800
GEOMED_PX = 1000

#: The step, in GEOMED pixels along each axis, between the far-sky pixels at which a drawn
#: surface's median is taken.  A coefficient of ``v`` of 0.60 DN, the largest spread of a
#: Voyager camera, changes a surface by 0.02 DN over a step.
FAR_SKY_STEP_PX = 16

#: The per-frame positions and levels used by the summary, left out of the written frames.
_POSITION_KEYS = ('patch_vu', 'tile_vu', 'real_tile_vu', 'far_vu', 'flat_tile_dn', 'flat_tile_vu')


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
    # The pattern is the renderer's own step, so for the twin without it the script
    # replaces that step.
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
    # The twin takes the far-sky level of the job's matched_sky.json.
    record = dataclasses.replace(record, calibrated_sky_dn=far)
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
    real_dn = np.asarray(obs.data, dtype=float) * dn_per_if
    if len(levels) >= MIN_PATCHES:
        fit = fit_frame(corners, levels)
        out['line_dn'] = fit['line']
        out['dark_patches_dn'] = fit['darkest_quarter_dn']
        untrimmed = [calib_dn[y : y + PATCH_PX, x : x + PATCH_PX].mean() for y, x in corners]
        out['calib_untrimmed_dn'] = darkest_quarter_offset(np.array(untrimmed))
        tiepoints = read_tiepoints(frame_dir, frame)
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
    out['tiles'] = len(sky) + len(signal)
    out['tile_vu'] = _tile_vu(rmap, sky + signal)
    real_sky, real_signal = _sky_and_signal_patches(np.asarray(obs.data, dtype=float))
    out['real_tiles'] = len(real_sky) + len(real_signal)
    out['real_tile_vu'] = _tile_vu(rmap, real_sky + real_signal)
    truth = sidecar.ground_truth
    discs = body_discs(obs, (truth.offset_dv_px, truth.offset_du_px))
    _, sky_px, distance = sky_and_distance(
        real_dn, read_geomed_counts(frame_dir, frame), job['realism_dq_dn'], discs
    )
    step = FAR_SKY_STEP_PX
    rows, cols = np.nonzero((sky_px & (distance >= FAR_SKY_PX))[::step, ::step])
    far_vu = (rmap.geo_to_raw[:, rows * step, cols * step].T + 0.5) / HALF_FRAME_PX - 1.0
    out['far_vu'] = far_vu[np.isfinite(far_vu).all(axis=1)].tolist()
    flat_if, samples_flat = render_twin(record, pattern=False)
    flat = pair_sky(record, samples_real, samples_flat, twins_with_sky=True)
    out['noise_offset_dn'] = flat.sim_level * dn_per_if - far
    flat_sky, flat_signal = _sky_and_signal_patches(flat_if)
    out['flat_tile_dn'] = [p.mean * dn_per_if - far for p in flat_sky + flat_signal]
    out['flat_tile_vu'] = _tile_vu(rmap, flat_sky + flat_signal)
    ceiling = _dark_sky_ceiling_level(record.instrument)
    out['ceiling_dn'] = None if ceiling is None else ceiling * dn_per_if - far
    return out


def _tile_vu(rmap: RawGridMap, tiles: list[SkyPatch]) -> list[list[float]]:
    """The raw-grid ``(v, u)`` coordinates of the centers of GEOMED tiles, -1 to 1."""
    centers = np.array([[p.v0, p.u0] for p in tiles], dtype=float) + (TILE_PX - 1) / 2.0
    vu: list[list[float]] = ((rmap.geo_to_raw_at(centers) + 0.5) / HALF_FRAME_PX - 1.0).tolist()
    return vu


def simulated_levels(
    tile_dn: np.ndarray,
    basis: np.ndarray,
    sigma: np.ndarray,
    coefficients: np.ndarray,
    ceiling_dn: float,
) -> np.ndarray:
    """A twin's darkest quarter, as the realism match takes it, under drawn surfaces.

    Each surface is added to the levels of the twin rendered without the pattern, and the
    darkest quarter is taken on the sums.  The darkest quarter is the tiles at or below
    their 25th percentile.  Of those, the tiles at or below the dark-sky ceiling are kept.
    The result is the median of the kept tiles, or the median of the whole darkest quarter
    when no tile is kept.

    Parameters:
        tile_dn: The level of each uniform tile of the twin rendered without the pattern,
            less the far-sky level, in DN.
        basis: The five terms at each tile's raw-grid center, one row per tile.
        sigma: Each term's spread, in DN.
        coefficients: Standard normal coefficients, one row of five per surface.
        ceiling_dn: The dark-sky ceiling less the far-sky level, in DN.

    Returns:
        Each surface's darkest quarter less the far-sky level, in DN.
    """
    values = tile_dn + (sigma * coefficients) @ basis.T
    darkest = values <= np.quantile(values, 0.25, axis=1, keepdims=True)
    kept = darkest & (values <= ceiling_dn)
    chosen = np.where(kept.any(axis=1, keepdims=True), kept, darkest)
    return np.asarray(np.nanmedian(np.where(chosen, values, np.nan), axis=1))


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

    # One set of draws per frame gives each of the frame's drawn statistics, so the two
    # references are compared on the same surfaces.
    drawn: dict[str, list[float]] = defaultdict(list)
    for f in frames:
        unit = frame_rng.standard_normal((FRAME_DRAWS, len(TERMS)))
        tiles = drawn_values(basis(f['tile_vu']), sigma, unit)
        from_level = darkest_quarters(tiles)
        far_sky = np.median(drawn_values(basis(f['far_vu']), sigma, unit), axis=1)
        drawn['tiles'].append(float(np.median(from_level - np.median(tiles, axis=1))))
        drawn['tiles_from_level'].append(float(np.median(from_level)))
        drawn['tiles_from_far_sky'].append(float(np.median(from_level - far_sky)))
        real_tiles = drawn_values(basis(f['real_tile_vu']), sigma, unit)
        real_offsets = darkest_quarters(real_tiles) - np.median(real_tiles, axis=1)
        drawn['real_tiles'].append(float(np.median(real_offsets)))
        if f['patch_vu'] is not None:
            patches = drawn_values(basis(f['patch_vu']), sigma, unit)
            offsets = darkest_quarters(patches) - np.median(patches, axis=1)
            drawn['dark_patches'].append(float(np.median(offsets)))

    def simulate(coefficients: list[np.ndarray]) -> np.ndarray:
        """The compared frames' median simulated darkest quarter in each set."""
        per_frame = [
            simulated_levels(
                np.asarray(f['flat_tile_dn']), basis(f['flat_tile_vu']), sigma, c, f['ceiling_dn']
            )
            for f, c in zip(frames, coefficients, strict=True)
        ]
        return np.asarray(np.median(per_frame, axis=0))

    by_frame = simulate([set_rng.standard_normal((SETS, len(TERMS))) for _ in frames])
    groups = sequences(frames)
    shared = {g[0]: set_rng.standard_normal((SETS, len(TERMS))) for g in groups}
    first = {name: g[0] for g in groups for name in g}
    by_sequence = simulate([shared[first[f['frame']]] for f in frames])
    real_median = float(np.median([f['realism_dn'] for f in frames]))
    twins = [f['twin_dn'] for f in frames]
    return {
        'frames': len(frames),
        'frames_with_dark_patches': len(fitted),
        'tiles_median': float(np.median([f['tiles'] for f in frames])),
        'real_tiles_median': float(np.median([f['real_tiles'] for f in frames])),
        'dark_patches_median': float(np.median([f['patches'] for f in fitted])),
        'outlier_rejection_max_dn': max(
            abs(f['calib_untrimmed_dn'] - f['dark_patches_dn']) for f in fitted
        ),
        'geomed_footprints_max_dn': max(
            abs(f['geomed_footprints_dn'] - f['calib_untrimmed_dn']) for f in fitted
        ),
        'geomed_tiles_max_dn': max(
            abs(f['geomed_tiles_dn'] - f['geomed_footprints_dn']) for f in fitted
        ),
        'twin_resample_max_dn': max(abs(f['twin_resample_dn']) for f in fitted),
        **{f'drawn_{name}_dn': float(np.median(values)) for name, values in drawn.items()},
        'real_dark_patches_dn': float(np.median([f['dark_patches_dn'] for f in fitted])),
        'real_dn': real_median,
        'twin_dn': float(np.median(twins)),
        'noise_offset_median_dn': float(np.median([f['noise_offset_dn'] for f in frames])),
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
                'realism_dq_dn': f['realism_dq_dn'],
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
    drawn = [
        (c['drawn_tiles_from_level_dn'], c['drawn_tiles_from_far_sky_dn']) for c in cameras.values()
    ]
    summary = {
        'unit_notes': (
            'DN are raw 8-bit DN, as in matched_sky.json. Each offset is the median of the '
            'levels at or below their 25th percentile, less the median of all the levels or, '
            "where stated, less the surface's level (its mean over the field) or its median "
            'over the far-sky pixels.'
        ),
        'cameras': cameras,
        'compared_frames': len(compared),
        'noise_offset_median_dn': float(np.median([r['noise_offset_dn'] for r in compared])),
        'reference_max_dn': max(abs(a - b) for a, b in drawn),
        'frames': [
            {k: v for k, v in r.items() if k not in _POSITION_KEYS}
            for r in sorted(results, key=lambda r: (r['camera'], r['frame']))
        ],
    }
    text = json.dumps(_json_ready(summary), indent=2, sort_keys=True, allow_nan=False) + '\n'
    (out_dir / 'sky_pattern_matched.json').write_text(text)
    print(json.dumps(_json_ready(cameras), indent=1))


def main() -> None:
    """Measure the compared frames and write ``sky_pattern_matched.json``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out-dir', type=Path, default=Path(__file__).parent / 'results')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    run_matched(args.out_dir, args.workers)


if __name__ == '__main__':
    main()
