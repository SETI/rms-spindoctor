"""Unit tests for the Voyager dark-sky pattern estimators."""

from __future__ import annotations

# The package applies its NumPy SIMD pin on import, so it comes before NumPy.
import tests  # noqa: F401  # isort: skip

from typing import Any

import numpy as np
import pytest
from util.vgiss_dn_scale.measure_sky import GRID_PATCHES, GRID_START_PX, PATCH_PX
from util.vgiss_dn_scale.measure_sky_pattern import (
    CLOSE_SEC,
    MIN_PATCHES,
    TERMS,
    centered_tile_levels,
    close_pairs,
    darkest_quarter_offset,
    drawn_darkest_quarter,
    drawn_offsets,
    fit_frame,
    fixed_map_check,
    footprint_levels,
    frame_patches,
    frame_table,
    is_moon_target,
    lag_correlations,
    matched_summary,
    moon_frames,
    patch_coordinates,
    pattern_basis,
    residual_map,
    sequences,
)

_SIZE = 800


def _grid_corners() -> np.ndarray:
    """The corners of every patch of the 24 by 24 grid."""
    starts = GRID_START_PX + PATCH_PX * np.arange(GRID_PATCHES)
    lines, samples = np.meshgrid(starts, starts, indexing='ij')
    return np.column_stack([lines.ravel(), samples.ravel()])


def _surface(corners: np.ndarray, coefficients: list[float]) -> np.ndarray:
    """The levels of a constant plus the five terms at the patch centers."""
    v, u = patch_coordinates(corners)
    return np.asarray(pattern_basis(v, u) @ np.array(coefficients))


def test_patch_coordinates_span_the_frame() -> None:
    """A patch at the grid's first corner lies 0.92 of the half frame from the center, and
    one at corner 768 lies 0.96."""
    v, u = patch_coordinates(np.array([[GRID_START_PX, 768]]))
    assert (v[0], u[0]) == pytest.approx((-0.92, 0.96))


def test_every_term_but_the_constant_averages_to_zero_over_the_frame() -> None:
    """The constant of a fit is the frame's mean level."""
    v, u = np.meshgrid(np.linspace(-1, 1, 2001), np.linspace(-1, 1, 2001), indexing='ij')
    means = pattern_basis(v.ravel(), u.ravel())[:, 1:].mean(axis=0)
    assert means == pytest.approx(np.zeros(len(TERMS)), abs=1e-3)


def test_the_fit_recovers_a_planted_surface() -> None:
    """Each coefficient of a noise-free surface comes back."""
    corners = _grid_corners()
    planted = [0.3, 0.6, -0.2, 0.15, -0.1, 0.25]
    fit = fit_frame(corners, _surface(corners, planted))
    assert [fit['level'], *[fit[term] for term in TERMS]] == pytest.approx(planted)


def test_a_plane_takes_all_of_a_planted_plane() -> None:
    """The plane's fraction of the variance of a planted plane is 1."""
    corners = _grid_corners()
    fit = fit_frame(corners, _surface(corners, [0.0, 0.5, 0.2, 0.0, 0.0, 0.0]))
    assert fit['r2_plane'] == pytest.approx(1.0)


def test_the_darkest_quarter_of_a_uniform_ramp() -> None:
    """The darkest quarter of levels spread evenly over [-1, 1] lies 0.75 below their median."""
    assert darkest_quarter_offset(np.linspace(-1.0, 1.0, 4001)) == pytest.approx(-0.75, abs=1e-3)


def test_a_flat_sky_has_a_darkest_quarter_at_its_level() -> None:
    """A constant level has no darkest-quarter offset."""
    assert darkest_quarter_offset(np.full(50, 1.3)) == 0.0


def test_drawn_surfaces_without_spread_are_flat() -> None:
    """Zero spreads draw a flat sky, whose darkest quarter is at its level."""
    spreads = dict.fromkeys(TERMS, 0.0)
    assert drawn_darkest_quarter([_grid_corners()], spreads) == 0.0


def test_a_pattern_shared_by_every_frame_correlates_across_halves() -> None:
    """Frames that carry one fixed pattern give a split-half correlation of 1."""
    corners = _grid_corners()
    grid = residual_map(corners, _surface(corners, [0.0, 0.4, 0.1, 0.2, 0.0, 0.0]))
    assert fixed_map_check([grid] * 40)['split_half_correlation'] == pytest.approx(1.0)


def test_patterns_of_opposite_signs_leave_no_fixed_map() -> None:
    """A gradient that flips sign between frames averages to a flat mean map."""
    corners = _grid_corners()
    up = residual_map(corners, _surface(corners, [0.0, 0.4, 0.0, 0.0, 0.0, 0.0]))
    assert fixed_map_check([up, -up] * 20)['mean_map_spread_dn'] == pytest.approx(0.0)


def test_a_gradient_correlates_over_the_whole_frame_at_a_short_lag() -> None:
    """Residuals of a plane one patch apart are almost perfectly correlated."""
    corners = _grid_corners()
    grid = residual_map(corners, _surface(corners, [0.0, 0.4, 0.4, 0.0, 0.0, 0.0]))
    assert lag_correlations([grid])['1'] == pytest.approx(1.0, abs=0.01)


def test_patch_levels_leave_out_a_hot_pixel() -> None:
    """A hot pixel inside a dark patch does not move its level."""
    rng = np.random.default_rng(3)
    raw = np.round(12.0 + 0.8 * rng.normal(size=(_SIZE, _SIZE)))
    raw[GRID_START_PX + 5, GRID_START_PX + 5] = 80.0
    sky_dn = np.full((_SIZE, _SIZE), 0.5)
    sky_dn[GRID_START_PX + 5, GRID_START_PX + 5] = 60.0
    _, levels = frame_patches(raw, raw, np.zeros_like(raw), sky_dn)
    assert levels[0] == pytest.approx(0.5)


def test_drawn_offsets_take_each_surface_s_darkest_quarter() -> None:
    """A surface of given coefficients gives the darkest-quarter offset of its values."""
    v, u = patch_coordinates(_grid_corners())
    basis = pattern_basis(v, u)[:, 1:]
    sigma = np.array([0.5, 0.2, 0.1, 0.1, 0.1])
    unit = np.array([[1.0, -0.5, 0.3, 0.2, -1.0]])
    rng = np.random.default_rng(0)
    offsets = drawn_offsets(basis, sigma, draws=1, rng=rng, coefficients=unit)
    assert offsets[0] == pytest.approx(darkest_quarter_offset(basis @ (sigma * unit[0])))


def test_drawn_offsets_from_the_level_add_the_surface_s_median() -> None:
    """The offset from the level is the offset from the median plus the median."""
    v = np.linspace(0.0, 1.0, 101)
    basis = pattern_basis(v, np.zeros_like(v))[:, 1:]
    sigma = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
    unit = np.array([[1.0, 0.0, 0.0, 0.0, 0.0]])
    rng = np.random.default_rng(0)
    from_median = drawn_offsets(basis, sigma, draws=1, rng=rng, coefficients=unit)
    from_level = drawn_offsets(basis, sigma, draws=1, rng=rng, from_level=True, coefficients=unit)
    assert from_level[0] - from_median[0] == pytest.approx(0.5)


def _frame(name: str, patches: int, *, line: float = 0.4, target: str = 'SATURN') -> dict[str, Any]:
    """A measured frame whose patch levels are a plane of the given coefficient of ``v``."""
    corners = _grid_corners()[:patches]
    return {
        'camera': 'vgiss_1_nac',
        'frame': name,
        'target': target,
        'time_utc': '1980-11-12T00:00:00',
        'corners': corners.tolist(),
        'levels': _surface(corners, [0.0, line, 0.0, 0.0, 0.0, 0.0]).tolist(),
    }


def test_the_frame_table_leaves_out_a_frame_with_too_few_patches() -> None:
    """Only a frame with at least ``MIN_PATCHES`` patches is listed."""
    table = frame_table([_frame('C1', MIN_PATCHES), _frame('C2', MIN_PATCHES - 1)])
    assert [entry['frame'] for entry in table] == ['C1']


def test_the_frame_table_gives_the_coefficient_of_v() -> None:
    """A frame's line coefficient is the fit's."""
    assert frame_table([_frame('C1', 100, line=0.3)])[0]['line'] == pytest.approx(0.3)


def _entry(time_utc: str, line: float) -> dict[str, Any]:
    """A frame-table entry of one camera."""
    return {'camera': 'vgiss_1_nac', 'time_utc': time_utc, 'line': line}


def test_close_pairs_split_the_pairs_by_time() -> None:
    """Frames 5 minutes apart form the close pair; the frame a day later forms the others."""
    table = [
        _entry('1980-11-12T00:00:00', 0.1),
        _entry('1980-11-12T00:05:00', 0.2),
        _entry('1980-11-13T00:00:00', 1.0),
    ]
    pairs = close_pairs(table)
    assert pairs['pairs'] == 1
    assert pairs['line_difference_dn']['median'] == pytest.approx(0.1)
    assert pairs['other_line_difference_dn_median'] == pytest.approx(0.85)


@pytest.mark.parametrize(
    ('target', 'moon'), [('SATURN', False), ('S RINGS', False), ('GANYMEDE', True)]
)
def test_a_moon_target_is_one_other_than_a_planet_or_rings(target: str, moon: bool) -> None:
    """Planets and ring systems are planet frames, and every other target is a moon."""
    assert is_moon_target(target) is moon


def test_shallower_moon_frames_give_a_small_p() -> None:
    """Moon frames that are all shallower than the planet frames give a p below 0.001."""
    table = [
        {'camera': 'vgiss_1_nac', 'target': 'IO', 'darkest_quarter_dn': -0.1 - 0.001 * k}
        for k in range(10)
    ] + [
        {'camera': 'vgiss_1_nac', 'target': 'SATURN', 'darkest_quarter_dn': -0.3 - 0.001 * k}
        for k in range(30)
    ]
    result = moon_frames(table)
    assert result['cameras']['vgiss_1_nac']['p_one_sided'] < 0.001
    assert result['pooled_p_one_sided'] < 0.001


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


def test_sequences_chain_frames_taken_close_together() -> None:
    """Frames each within ``CLOSE_SEC`` of the one before form one sequence."""
    frames = [
        {'frame': 'C1', 'time_sec': 0.0},
        {'frame': 'C2', 'time_sec': CLOSE_SEC},
        {'frame': 'C3', 'time_sec': 2 * CLOSE_SEC},
        {'frame': 'C4', 'time_sec': 4 * CLOSE_SEC},
    ]
    assert sequences(frames) == [['C1', 'C2', 'C3'], ['C4']]


def _matched(name: str, time_sec: float, noise: float, real: float) -> dict[str, Any]:
    """A compared frame's result with dark patches and tiles on the patch grid."""
    vu = np.column_stack(patch_coordinates(_grid_corners())).tolist()
    return {
        'frame': name,
        'time_sec': time_sec,
        'patches': len(vu),
        'patch_vu': vu,
        'tile_vu': vu,
        'tiles': len(vu),
        'line_dn': 0.0,
        'dark_patches_dn': -0.2,
        'geomed_footprints_dn': -0.2,
        'geomed_tiles_dn': -0.2,
        'twin_resample_dn': 0.0,
        'noise_offset_dn': noise,
        'realism_dn': real,
        'twin_dn': -0.3,
    }


def test_a_flat_pattern_leaves_each_simulated_median_at_the_noise_offset() -> None:
    """Without spreads, the simulated medians are the median noise offset."""
    frames = [_matched('C1', 0.0, -0.02, -0.1), _matched('C2', 1e5, -0.04, -0.1)]
    summary = matched_summary(frames, [0.0] * len(TERMS), [-0.3, -0.1])
    assert summary['one_draw_per_frame']['median'] == pytest.approx(-0.03)
    assert summary['one_draw_per_sequence']['real_shallower_than'] == 0.0


def test_the_population_fraction_counts_the_deeper_frames() -> None:
    """A frame at -0.2 DN has one of the two population frames deeper."""
    frames = [_matched('C1', 0.0, -0.02, -0.1)]
    matched_summary(frames, [0.0] * len(TERMS), [-0.3, -0.1])
    assert frames[0]['population_deeper'] == 0.5
