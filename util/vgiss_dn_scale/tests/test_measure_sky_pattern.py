"""Unit tests for the Voyager dark-sky pattern estimators."""

from __future__ import annotations

import numpy as np
import pytest
from util.vgiss_dn_scale.measure_sky import GRID_PATCHES, GRID_START_PX, PATCH_PX
from util.vgiss_dn_scale.measure_sky_pattern import (
    TERMS,
    darkest_quarter_offset,
    drawn_darkest_quarter,
    fit_frame,
    fixed_map_check,
    frame_patches,
    lag_correlations,
    patch_coordinates,
    pattern_basis,
    residual_map,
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
