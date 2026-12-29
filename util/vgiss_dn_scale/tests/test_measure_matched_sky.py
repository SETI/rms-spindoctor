"""Unit tests for the helpers of the matched-frame sky measurement."""

from __future__ import annotations

# The package applies its NumPy SIMD pin on import, so it comes before NumPy.
import tests  # noqa: F401  # isort: skip

from typing import Any

import numpy as np
import pytest
from util.sim_realism.noise import SkyPatch
from util.vgiss_dn_scale import measure_matched_sky
from util.vgiss_dn_scale.measure_matched_sky import (
    BLOCK_PX,
    BORDER_PX,
    DISTANCE_EDGES_PX,
    FAR_SKY_PX,
    LIT_ABOVE_SKY_DN,
    NO_SKY_BLOCK,
    TILE_PX,
    _jobs,
    _summary,
    _unmeasurable,
    block_medians,
    block_statistics,
    calib_to_geomed,
    covered_sky,
    darkest_quarter_levels,
    distance_profile,
    far_sky_level,
    geomed_to_calib,
    lit_pixels,
)


def _tiepoints() -> np.ndarray:
    """Tiepoints of a GEOMED grid that is the CALIB grid scaled by 1.25 and shifted."""
    lines, samples = np.meshgrid(np.linspace(1, 800, 9), np.linspace(1, 800, 9), indexing='ij')
    calib = np.column_stack([lines.ravel(), samples.ravel()])
    geomed = 1.25 * calib + np.array([2.0, -3.0])
    return np.column_stack([geomed, calib])


def test_geomed_to_calib_inverts_a_linear_map() -> None:
    """A GEOMED pixel maps back through a linear tiepoint set exactly."""
    rows = np.array([[400.0]])
    cols = np.array([[300.0]])
    line, sample = geomed_to_calib(_tiepoints(), rows, cols)
    assert line[0, 0] == pytest.approx((400.0 + 1.0 - 2.0) / 1.25 - 1.0)
    assert sample[0, 0] == pytest.approx((300.0 + 1.0 + 3.0) / 1.25 - 1.0)


def test_calib_to_geomed_is_the_forward_map() -> None:
    """Every CALIB pixel inside the tiepoints maps forward through the linear map."""
    row, col = calib_to_geomed(_tiepoints(), (800, 800))
    assert row[399, 199] == pytest.approx(1.25 * 400.0 + 2.0 - 1.0)
    assert col[399, 199] == pytest.approx(1.25 * 200.0 - 3.0 - 1.0)


def test_covered_sky_drops_the_border_and_its_margin() -> None:
    """The uncovered border and ``BORDER_PX`` beyond it are left out; an inner zero stays."""
    frame = np.ones((200, 200))
    frame[:10] = 0.0
    frame[100, 100] = 0.0
    sky = covered_sky(frame)
    assert not sky[10 + BORDER_PX - 1, 50]
    assert sky[10 + BORDER_PX, 50]
    assert sky[100, 100]


def test_distance_profile_bins_by_distance() -> None:
    """Each bin holds the median of the sky pixels at its distances."""
    level = np.zeros((10, 10))
    level[:, 5:] = 2.0
    distance = np.zeros((10, 10))
    distance[:, 5:] = 15.0
    profile = distance_profile(level, np.ones((10, 10), dtype=bool), distance)
    assert len(profile) == len(DISTANCE_EDGES_PX) - 1
    assert profile[0]['median_dn'] == 0.0
    assert profile[1]['median_dn'] == 2.0
    assert profile[2]['median_dn'] is None


def test_far_sky_leaves_out_the_sky_near_a_lit_pixel() -> None:
    """Only the sky pixels at least ``FAR_SKY_PX`` from a lit pixel set the far-sky level."""
    distance = np.tile(np.arange(100.0), (4, 1))
    level = np.where(distance < FAR_SKY_PX, 5.0, 1.0)
    sky = np.ones(level.shape, dtype=bool)
    assert far_sky_level(level, sky, distance) == 1.0


def test_a_frame_without_far_sky_has_no_far_sky_level() -> None:
    """Sky that lies wholly within ``FAR_SKY_PX`` of a lit pixel gives None."""
    distance = np.full((4, 4), FAR_SKY_PX - 1.0)
    assert far_sky_level(np.zeros((4, 4)), np.ones((4, 4), dtype=bool), distance) is None


def test_block_medians_skip_blocks_less_than_half_sky() -> None:
    """A block that is mostly not sky has no median."""
    level = np.full((2 * BLOCK_PX, BLOCK_PX), 1.0)
    level[BLOCK_PX:] = 3.0
    sky = np.ones(level.shape, dtype=bool)
    sky[BLOCK_PX : BLOCK_PX + BLOCK_PX * 3 // 4] = False
    assert block_medians(level, sky) == [1.0]


def test_lit_pixels_take_the_threshold_from_the_sky_level() -> None:
    """A level just above the sky plus the margin is lit; one just below is not."""
    level = np.zeros((20, 20))
    level[:, 10:] = 1.0 + LIT_ABOVE_SKY_DN + 0.1
    level[:, :10] = 1.0 + LIT_ABOVE_SKY_DN - 0.1
    lit = lit_pixels(level, np.ones(level.shape, dtype=bool), 1.0, None)
    assert lit[10, 15]
    assert not lit[10, 4]


def test_lit_pixels_count_a_dim_disc_as_lit() -> None:
    """A disc pixel below the threshold is lit, and an uncovered one is not."""
    discs = np.zeros((20, 20), dtype=bool)
    discs[5:15, 5:15] = True
    covered = np.ones((20, 20), dtype=bool)
    covered[5] = False
    lit = lit_pixels(np.zeros((20, 20)), covered, 1.0, discs)
    assert lit[10, 10]
    assert not lit[5, 10]
    assert not lit[2, 2]


def test_a_frame_without_a_half_sky_block_has_no_block_statistics() -> None:
    """A field that is sky only in a narrow strip reports zero blocks instead of raising."""
    sky = np.zeros((4 * BLOCK_PX, 4 * BLOCK_PX), dtype=bool)
    sky[:, :20] = True
    assert block_statistics(np.zeros(sky.shape), sky) == {'blocks': 0}


def test_a_frame_without_a_half_sky_block_is_listed_unmeasurable() -> None:
    """A frame whose status is not ok is listed with its status."""
    results = [
        {'camera': 'vgiss_2_nac', 'frame': 'C1', 'status': 'ok'},
        {'camera': 'vgiss_2_nac', 'frame': 'C2', 'status': NO_SKY_BLOCK},
    ]
    assert _unmeasurable(results) == [
        {'camera': 'vgiss_2_nac', 'frame': 'C2', 'status': NO_SKY_BLOCK}
    ]


def test_the_geomed_difference_is_the_darkest_quarter_on_identical_tiles() -> None:
    """Sparse bright GEOMED pixels move the tile means and leave the pixel medians.

    The GEOMED product is the CALIB one on the same grid plus 4 pixels of 256 counts in each
    tile, which raises each tile mean by 1 count and leaves the median pixel difference at 0.
    """
    size = 4 * TILE_PX
    rng = np.random.default_rng(5)
    calib = 10.0 + rng.normal(size=(size, size))
    geomed = calib.copy()
    tiles = [SkyPatch(v0, u0, TILE_PX, 0.0, 1.0) for v0, u0 in ((32, 32), (32, 64), (64, 32))]
    for p in tiles:
        geomed[p.v0 + 3 : p.v0 + 5, p.u0 + 3 : p.u0 + 5] += 256.0
    lines, samples = np.meshgrid(np.linspace(1, size, 5), np.linspace(1, size, 5), indexing='ij')
    grid = np.column_stack([lines.ravel(), samples.ravel()])
    levels = darkest_quarter_levels(geomed, calib, np.column_stack([grid, grid]), tiles)
    difference = np.median(levels['geomed']) - np.median(levels['resampled'])
    assert difference == pytest.approx(1.0, abs=1e-9)


def _row(frame: str, time_utc: str) -> dict[str, Any]:
    """An index row of a Voyager 2 narrow-angle frame of one setting."""
    return {
        'host': 'VOYAGER 2',
        'instrument': 'NARROW ANGLE CAMERA',
        'frame': frame,
        'filter': 'CLEAR',
        'exposure_sec': 1.92,
        'target': 'NEPTUNE',
        'volume': 'VGISS_8207',
        'gain': 'LOW',
        'edit': '1:1',
        'time_utc': time_utc,
    }


def test_a_sequence_shared_by_two_matched_frames_keeps_both(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A sequence frame of two matched frames of one setting is measured once, in both roles."""
    monkeypatch.setattr(
        measure_matched_sky, '_matched_frames', lambda: {'vgiss_2_nac': ['C1', 'C2']}
    )
    rows = [_row('C1', '1'), _row('C2', '2'), _row('S1', '3'), _row('S2', '4')]
    jobs, _ = _jobs(rows, {('vgiss_2_nac', 'CLEAR'): 1.0}, {'C1': (0.0, 0.0), 'C2': (0.0, 0.0)})
    roles = {job['frame']: job['roles'] for job in jobs}
    assert roles['S1'] == ['sequence of C1', 'sequence of C2']


def test_the_summary_counts_a_shared_sequence_frame_in_each_sequence() -> None:
    """Each role of a frame gives a summary group."""
    result = {
        'camera': 'vgiss_2_nac',
        'status': 'ok',
        'roles': ['sequence of C1', 'sequence of C2'],
        'distance_profile': [{'median_dn': None}] * (len(DISTANCE_EDGES_PX) - 1),
    }
    summary = _summary([result])
    assert sorted(summary) == ['vgiss_2_nac sequence of C1', 'vgiss_2_nac sequence of C2']
