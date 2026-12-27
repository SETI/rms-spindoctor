"""Measure the archive despike's damage to the stars drawn by the simulator, on the raw grid.

Usage::

    python -m util.vgiss_dn_scale.simulate_despike [--out-dir DIR]

``measure_despike.py`` measures how the archive's despike step treats real stars: the fraction
of a camera's isolated stars with a changed pixel within 2.5 raw pixels of the center, and the
light the step leaves, by bin of the star's raw peak above the sky.  This tool puts the same
questions to the simulator's stars, so the two can be compared.

For each camera, the tool renders full-frame scenes of identical stars on a grid, one scene
per level of brightness, at random sub-pixel positions.  The render stops where the archive's
despike acts: after the detector stage, on the camera's 800 by 800 raw grid, in DN.  The tool
applies the camera's despike mode to a copy of that frame.  It measures each star on the frame
before and after the step, as the real measurement does (``response_star`` of
``util.star_photometry.voyager_iss_star_psf``, and the changed-pixel rule of
``measure_despike.changed_pixels``).  The stars are tabulated by the same bins of the raw peak.
The levels of brightness span the peaks :data:`TARGET_PEAKS_DN`.  They are scaled from a first
render of a star of a stated total flux, by the rule that a faint star's peak is proportional
to its flux.  Grid positions within :data:`RESEAU_CLEAR_PX` of a reseau mark are left out.

Outputs in ``--out-dir``: ``despike_simulated.json``.
"""

from __future__ import annotations

# The package applies its NumPy SIMD pin on import, so it comes before NumPy.
import tests  # noqa: F401  # isort: skip

import argparse
import itertools
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from util.star_photometry.voyager_iss_star_psf import response_star
from util.vgiss_dn_scale.measure_despike import (
    PEAK_EDGES_DN,
    STAR_CORE_PX,
    changed_pixels,
)

from spindoctor.schema import parse
from spindoctor.sim.instruments.catalog import instrument_entry
from spindoctor.sim.instruments.navigator_link import navigator_marker
from spindoctor.sim.render.detector import apply_detector
from spindoctor.sim.render.detector.params import calibration_map
from spindoctor.sim.render.feature_loci import FeatureLoci
from spindoctor.sim.render.optics.distortion import drawn_positions
from spindoctor.sim.render.optics.stage import apply_optics
from spindoctor.sim.render.radiance.compose import compose_scene_radiance
from spindoctor.sim.render.raw_grid import raw_grid_map
from spindoctor.sim.render.settings import resolve_render_settings
from spindoctor.sim.render.stages import SimFrame, downsample_to_detector, new_sim_frame
from spindoctor.sim.render.telemetry.artifacts import apply_despike
from spindoctor.sim.render.telemetry.loss import TelemetryContext
from spindoctor.sim.scene.truth import Scene
from spindoctor.support.constants import PIXEL_CENTER_TO_CORNER_PX

#: The cameras measured.
CAMERAS = ('vgiss_1_nac', 'vgiss_1_wac', 'vgiss_2_nac', 'vgiss_2_wac')

#: The raw peaks above the sky, in DN, aimed for by the levels of brightness under the linear
#: rule.  A bright star's core broadens, so its peak falls below the aim.  The last two levels
#: reach the bins of 100 DN and more on the cameras whose stars broaden most.
TARGET_PEAKS_DN = (12.0, 20.0, 28.0, 40.0, 55.0, 80.0, 120.0, 160.0, 220.0)

#: The total flux, in DN, of a star of the first render, which sets the scale of the levels.
REFERENCE_TOTAL_DN = 300.0

#: The grid spacing, in GEOMED pixels, and the margin kept from the frame's edge.
GRID_SPACING_PX = 90
GRID_MARGIN_PX = 80

#: A grid position this close, in raw pixels, to a reseau mark is left out.
RESEAU_CLEAR_PX = 10.0

#: The raw and the GEOMED grids' sides, in pixels.
RAW_SIZE_PX = 800
GEOMED_SIZE_PX = 1000

#: The exposure of the scenes, in seconds.
EXPOSURE_SEC = 0.96

#: The magnitude of the star of the scene that resolves a frame's grid and distortion, which
#: do not depend on the star.
REFERENCE_VMAG = 10.0


def _scene(camera: str, vmag: float, positions: np.ndarray) -> dict[str, Any]:
    """The scene of one level: identical stars at the given GEOMED positions."""
    return {
        'schema_version': 2,
        'scene_name': f'{camera}_despike_level',
        'instrument': camera,
        'size_v': 1000,
        'size_u': 1000,
        'random_seed': 11,
        'exposure_sec': EXPOSURE_SEC,
        'artifacts': {'instrument_defaults': True, 'despike': {'probability': 1.0}},
        'sky_counts': {},
        'bodies': [],
        'sun': {'distance_au': 30.359},
        'stars': [
            {'name': f'S{i}', 'v': float(v), 'u': float(u), 'vmag': float(vmag)}
            for i, (v, u) in enumerate(positions)
        ],
    }


def _new_frame(scene_dict: dict[str, Any]) -> SimFrame:
    """The frame of a scene, before any stage has drawn on it."""
    scene = parse(Scene, scene_dict, source='simulate_despike')
    return new_sim_frame(settings=resolve_render_settings(scene), scene=scene)


def _raw_frame(scene_dict: dict[str, Any]) -> SimFrame:
    """Render a scene through the detector stage, where its frame is on the raw grid."""
    frame = _new_frame(scene_dict)
    for stage in (compose_scene_radiance, apply_optics, downsample_to_detector, apply_detector):
        stage(frame)
    if frame.raw_grid is None:
        raise RuntimeError(f'{scene_dict["instrument"]} does not draw on a raw grid')
    return frame


def _positions(rng: np.random.Generator, camera: str) -> Any:
    """Grid positions at random sub-pixel offsets, less those beside a reseau mark.

    The scene places each star at a pixel corner coordinate.  The drawn star sits half a pixel
    inside that, in pixel centric coordinates, moved by the residual distortion the scene's
    optics draw and then carried to the raw grid through the camera's map, all at the star's
    actual fractional position.

    Parameters:
        rng: The generator of the sub-pixel offsets.
        camera: The instrument entry's name.

    Returns:
        The scene positions of the stars covered by the raw frame, and the raw positions at
        which they are drawn.
    """
    rmap = raw_grid_map(camera, RAW_SIZE_PX, GEOMED_SIZE_PX)
    axis = np.arange(GRID_MARGIN_PX, 1000 - GRID_MARGIN_PX, GRID_SPACING_PX, dtype=np.float64)
    grid = np.array(list(itertools.product(axis, axis)))
    grid += rng.uniform(-0.5, 0.5, size=grid.shape)
    frame = _new_frame(_scene(camera, REFERENCE_VMAG, grid[:1]))
    drawn = drawn_positions(
        frame,
        grid - PIXEL_CENTER_TO_CORNER_PX,
        random_seed=frame.scene.random_seed,
        distortion=frame.settings.distortion,
    )
    raw = rmap.geo_to_raw_at(drawn)
    near = np.hypot(*(raw[:, None, :] - rmap.marks_raw[None, :, :]).transpose(2, 0, 1)).min(axis=1)
    keep = np.isfinite(raw[:, 0]) & (near > RESEAU_CLEAR_PX)
    return grid[keep], raw[keep]


def _measure_level(
    camera: str, vmag: float, rng: np.random.Generator
) -> tuple[list[dict[str, float]], int]:
    """Render one level and measure its stars before and after the despike."""
    rmap = raw_grid_map(camera, RAW_SIZE_PX, GEOMED_SIZE_PX)
    positions, raw_positions = _positions(rng, camera)
    frame = _raw_frame(_scene(camera, vmag, positions))
    assert frame.raw_grid is rmap
    dp = frame.settings.detector
    ctx = TelemetryContext(
        marker_dn=navigator_marker(frame.scene),
        dn_ceiling=dp.saturation_dn,
        calibration=calibration_map(dp, size_u=frame.signal.shape[1]),
        loci=FeatureLoci(
            rows=np.empty(0, dtype=np.int64),
            pixel_v=np.empty(0, dtype=np.int64),
            pixel_u=np.empty(0, dtype=np.int64),
        ),
        adversarial=False,
        binning=dp.binning,
        raw_grid=True,
    )
    assert ctx.calibration is not None
    after = frame.signal.copy()
    apply_despike(after, frame.settings.telemetry_modes['despike'], np.random.default_rng(5), ctx)
    raw_dn = ctx.calibration.to_dn(frame.signal)
    cleaned_dn = ctx.calibration.to_dn(after)
    changed = changed_pixels(raw_dn, cleaned_dn)
    gv, gu = np.indices(raw_dn.shape)
    rows = []
    for v, u in raw_positions:
        before = response_star(raw_dn, v, u)
        kept = response_star(cleaned_dn, v, u)
        if before is None or kept is None:
            continue
        core = np.hypot(gv - v, gu - u) <= STAR_CORE_PX
        rows.append(
            {
                'peak_dn': before['peak_dn'],
                'peak_cleaned': kept['peak_dn'],
                'ap6_raw': before['ap6_dn'],
                'ap6_cleaned': kept['ap6_dn'],
                'changed': float(changed[core].any()),
            }
        )
    return rows, len(positions)


def _summarize(rows: list[dict[str, float]]) -> list[dict[str, Any]]:
    """Per bin of raw peak: stars, fraction changed, and the light kept by the changed stars."""
    bins = []
    for low, high in itertools.pairwise(PEAK_EDGES_DN):
        use = [r for r in rows if low <= r['peak_dn'] < high]
        entry: dict[str, Any] = {'low_dn': low, 'high_dn': high, 'stars': len(use)}
        if use:
            hit = [r for r in use if r['changed']]
            entry['fraction_changed'] = len(hit) / len(use)
            kept = [r['ap6_cleaned'] / r['ap6_raw'] for r in hit if r['ap6_raw'] > 0]
            entry['median_ap6_kept_of_changed'] = float(np.median(kept)) if kept else None
            entry['median_peak_kept_of_changed'] = (
                float(np.median([r['peak_cleaned'] / r['peak_dn'] for r in hit])) if hit else None
            )
        bins.append(entry)
    return bins


def simulate_camera(camera: str) -> dict[str, Any]:
    """Measure the despike's damage to one camera's simulated stars.

    Parameters:
        camera: The instrument entry's name.

    Returns:
        The levels (magnitude and median raw peak) and the table by bin of raw peak.
    """
    rng = np.random.default_rng(3)
    zero_point = instrument_entry(camera).star_flux.dn_per_s_vmag0
    assert zero_point is not None
    reference_vmag = 2.5 * math.log10(zero_point * EXPOSURE_SEC / REFERENCE_TOTAL_DN)
    reference, _ = _measure_level(camera, reference_vmag, np.random.default_rng(3))
    scale = float(np.median([r['peak_dn'] for r in reference]))
    rows: list[dict[str, float]] = []
    levels = []
    for target in TARGET_PEAKS_DN:
        vmag = reference_vmag - 2.5 * math.log10(target / scale)
        level_rows, drawn = _measure_level(camera, vmag, rng)
        rows += level_rows
        levels.append(
            {
                'vmag': round(vmag, 2),
                'stars_drawn': drawn,
                'stars_measured': len(level_rows),
                'median_peak_dn': float(np.median([r['peak_dn'] for r in level_rows])),
            }
        )
    return {'reference_median_peak_dn': scale, 'levels': levels, 'stars': _summarize(rows)}


def main() -> None:
    """Measure each camera and write the table."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out-dir', type=Path, default=Path(__file__).parent / 'results')
    args = parser.parse_args()
    summary = {camera: simulate_camera(camera) for camera in CAMERAS}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / 'despike_simulated.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
