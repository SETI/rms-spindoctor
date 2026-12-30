"""Unit tests for the Voyager sky pattern's measurement on the realism match's frames."""

from __future__ import annotations

# The package applies its NumPy SIMD pin on import, so it comes before NumPy.
import tests  # noqa: F401  # isort: skip

from typing import Any

import numpy as np
import pytest
from util.vgiss_dn_scale import measure_sky_pattern_matched
from util.vgiss_dn_scale.measure_sky import GRID_PATCHES, GRID_START_PX, PATCH_PX
from util.vgiss_dn_scale.measure_sky_pattern import TERMS, patch_coordinates, pattern_basis
from util.vgiss_dn_scale.measure_sky_pattern_matched import (
    centered_tile_levels,
    footprint_levels,
    matched_summary,
    simulated_levels,
)


def _grid_vu() -> list[list[float]]:
    """The ``(v, u)`` coordinates of the centers of every patch of the 24 by 24 grid."""
    starts = GRID_START_PX + PATCH_PX * np.arange(GRID_PATCHES)
    lines, samples = np.meshgrid(starts, starts, indexing='ij')
    corners = np.column_stack([lines.ravel(), samples.ravel()])
    vu: list[list[float]] = np.column_stack(patch_coordinates(corners)).tolist()
    return vu


def test_footprint_levels_average_the_pixels_inside_each_patch() -> None:
    """On an identity map, a patch's footprint is the patch itself."""
    image = np.arange(100.0 * 100.0).reshape(100, 100)
    rows, cols = np.mgrid[0:100, 0:100].astype(float)
    levels = footprint_levels(image, rows, cols, np.array([[10, 40]]))
    assert levels[0] == pytest.approx(image[10 : 10 + PATCH_PX, 40 : 40 + PATCH_PX].mean())


def test_a_centered_tile_off_the_image_has_no_level() -> None:
    """A tile that would leave the image gives NaN, and one inside gives its mean."""
    image = np.ones((100, 100))
    rows, cols = np.mgrid[0:100, 0:100].astype(float) - 10.0
    levels = centered_tile_levels(image, rows, cols, np.array([[0, 0], [30, 30]]))
    assert np.isnan(levels[0])
    assert levels[1] == 1.0


def _flat_tiles() -> np.ndarray:
    """Tile levels spread evenly from -0.4 to 0.4 DN about the far-sky level."""
    return np.linspace(-0.4, 0.4, 9)


def test_without_spread_the_simulated_level_is_the_flat_twin_s() -> None:
    """Zero spreads leave each set at the median of the flat twin's darkest quarter."""
    basis = pattern_basis(np.zeros(9), np.linspace(-1.0, 1.0, 9))[:, 1:]
    levels = simulated_levels(
        _flat_tiles(), basis, np.zeros(len(TERMS)), np.ones((2, len(TERMS))), 1.0
    )
    assert levels.tolist() == pytest.approx([-0.3, -0.3])


def test_the_surface_joins_the_tiles_before_the_darkest_quarter() -> None:
    """A gradient that lifts the darkest tiles moves others into the darkest quarter."""
    basis = pattern_basis(np.zeros(9), np.linspace(-1.0, 1.0, 9))[:, 1:]
    sigma = np.array([0.0, 1.0, 0.0, 0.0, 0.0])
    unit = np.array([[0.0, -1.0, 0.0, 0.0, 0.0]])
    levels = simulated_levels(_flat_tiles(), basis, sigma, unit, 1.0)
    sums = _flat_tiles() - np.linspace(-1.0, 1.0, 9)
    assert levels[0] == pytest.approx(float(np.median(np.sort(sums)[:3])))


def test_tiles_above_the_ceiling_leave_the_darkest_quarter() -> None:
    """Of the darkest quarter, only the tiles at or below the ceiling give the level."""
    basis = pattern_basis(np.zeros(9), np.zeros(9))[:, 1:]
    levels = simulated_levels(
        _flat_tiles(), basis, np.zeros(len(TERMS)), np.ones((1, len(TERMS))), -0.25
    )
    assert levels[0] == pytest.approx(-0.35)


def _matched(name: str, time_sec: float, flat: list[float], real: float) -> dict[str, Any]:
    """A compared frame's result with dark patches and tiles on the patch grid."""
    vu = _grid_vu()
    tiles = np.resize(np.asarray(flat), len(vu)).tolist()
    return {
        'frame': name,
        'time_sec': time_sec,
        'patches': len(vu),
        'patch_vu': vu,
        'tile_vu': vu,
        'real_tile_vu': vu,
        'real_tiles': len(vu),
        'far_vu': vu,
        'flat_tile_vu': vu,
        'flat_tile_dn': tiles,
        'ceiling_dn': 1.0,
        'tiles': len(vu),
        'line_dn': 0.0,
        'dark_patches_dn': -0.2,
        'calib_untrimmed_dn': -0.2,
        'geomed_footprints_dn': -0.2,
        'geomed_tiles_dn': -0.2,
        'twin_resample_dn': 0.0,
        'noise_offset_dn': -0.02,
        'realism_dn': real,
        'twin_dn': -0.3,
    }


@pytest.fixture
def few_draws(monkeypatch: pytest.MonkeyPatch) -> None:
    """Draw a few surfaces and sets.  With zero spreads, they are identical."""
    monkeypatch.setattr(measure_sky_pattern_matched, 'FRAME_DRAWS', 4)
    monkeypatch.setattr(measure_sky_pattern_matched, 'SETS', 4)


@pytest.mark.usefixtures('few_draws')
def test_a_flat_pattern_leaves_each_simulated_median_at_the_flat_twins() -> None:
    """Without spreads, the simulated medians are the median of the flat twins' levels."""
    frames = [_matched('C1', 0.0, [-0.1, 0.1], -0.5), _matched('C2', 1e5, [-0.3, 0.3], -0.5)]
    summary = matched_summary(frames, [0.0] * len(TERMS), [-0.3, -0.1])
    assert summary['one_draw_per_frame']['median'] == pytest.approx(-0.2)
    assert summary['one_draw_per_sequence']['real_shallower_than'] == 0.0


@pytest.mark.usefixtures('few_draws')
def test_the_population_fraction_counts_the_deeper_frames() -> None:
    """A frame at -0.2 DN has one of the two population frames deeper."""
    frames = [_matched('C1', 0.0, [-0.1, 0.1], -0.1)]
    matched_summary(frames, [0.0] * len(TERMS), [-0.3, -0.1])
    assert frames[0]['population_deeper'] == 0.5


@pytest.mark.usefixtures('few_draws')
def test_drawn_surfaces_are_read_at_the_real_frame_s_tiles() -> None:
    """A gradient down the lines is flat across real tiles on one line, so their darkest
    quarter lies at their median."""
    frame = _matched('C1', 0.0, [-0.1, 0.1], -0.1)
    frame['real_tile_vu'] = [[0.5, u] for u in np.linspace(-0.9, 0.9, 20)]
    spreads = [0.5] + [0.0] * (len(TERMS) - 1)
    summary = matched_summary([frame], spreads, [-0.3, -0.1])
    assert summary['drawn_real_tiles_dn'] == pytest.approx(0.0)
