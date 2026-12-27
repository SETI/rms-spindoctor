"""Unit tests for the Voyager sky-noise, sky-level, and banding estimators."""

from __future__ import annotations

import numpy as np
import pytest
from util.vgiss_dn_scale.measure_sky import (
    GRID_START_PX,
    PATCH_PX,
    RUN_PATCHES,
    banding_summary,
    dark_patches,
    dark_strips,
    is_dark_patch,
    paired_difference_variances,
    sigma_from_pair_variance,
    usable_mask,
)

_SIZE = 800


def _sky(sigma: float = 0.8, level: float = 12.3, seed: int = 1) -> np.ndarray:
    """A flat RAW sky of the given level, with Gaussian noise rounded to integer DN."""
    rng = np.random.default_rng(seed)
    return np.round(level + sigma * rng.normal(size=(_SIZE, _SIZE)))


def _grid_origin() -> int:
    """The first line and sample of the patch grid."""
    return GRID_START_PX


def test_sheppard_sigma_recovers_a_planted_noise_through_rounding() -> None:
    """The variance of adjacent differences minus 1/12 DN^2 gives the planted sigma."""
    block = _sky(0.8)
    var_h, _ = paired_difference_variances(block)
    sheppard, _ = sigma_from_pair_variance(var_h)
    assert sheppard == pytest.approx(0.8, rel=0.03)


def test_exact_sigma_recovers_a_planted_noise_below_half_a_step() -> None:
    """The exact inversion is right where the Sheppard correction is not."""
    rng = np.random.default_rng(6)
    block = np.round(12.0 + rng.uniform(size=(_SIZE, 1)) + 0.4 * rng.normal(size=(_SIZE, _SIZE)))
    var_h, _ = paired_difference_variances(block)
    sheppard, exact = sigma_from_pair_variance(var_h)
    assert exact == pytest.approx(0.4, rel=0.05)
    assert abs(sheppard - 0.4) > abs(exact - 0.4)


def test_the_vertical_difference_sees_a_line_offset_the_horizontal_one_cancels() -> None:
    """A per-line offset adds to the vertical variance and leaves the horizontal one."""
    rng = np.random.default_rng(4)
    block = _sky(0.8) + np.round(2.0 * rng.normal(size=(_SIZE, 1)))
    var_h, var_v = paired_difference_variances(block)
    assert sigma_from_pair_variance(var_h)[0] == pytest.approx(0.8, rel=0.03)
    assert var_v > 3.0 * var_h


def test_a_pair_variance_with_no_noise_gives_zero_sigma() -> None:
    """A constant block holds no noise, by either estimate."""
    assert sigma_from_pair_variance(0.0) == (0.0, 0.0)


def test_a_flat_sky_patch_is_dark_sky() -> None:
    """A flat, usable patch near zero calibrated DN is dark sky."""
    raw = _sky()
    usable = usable_mask(raw, raw, np.zeros_like(raw))
    origin = _grid_origin()
    assert is_dark_patch(raw, usable, np.zeros_like(raw), origin, origin)


def test_a_patch_on_a_body_is_refused() -> None:
    """A patch whose calibrated level is far from zero is not dark sky."""
    raw = _sky()
    usable = usable_mask(raw, raw, np.zeros_like(raw))
    body = np.full_like(raw, 40.0)
    origin = _grid_origin()
    assert not is_dark_patch(raw, usable, body, origin, origin)


def test_a_patch_across_a_body_edge_is_refused() -> None:
    """A patch half on a faint body fails the flatness test though its median is near zero."""
    raw = _sky()
    origin = _grid_origin()
    raw[origin : origin + PATCH_PX, origin + 20 : origin + PATCH_PX] += 4.0
    usable = usable_mask(raw, raw, np.zeros_like(raw))
    assert not is_dark_patch(raw, usable, np.zeros_like(raw), origin, origin)


def test_a_patch_on_a_reseau_mark_is_refused() -> None:
    """A patch where the cleaned product differs from the raw one is not dark sky."""
    raw = _sky()
    cleaned = raw.copy()
    origin = _grid_origin()
    cleaned[origin + 10 : origin + 14, origin + 10 : origin + 14] += 9.0
    usable = usable_mask(raw, cleaned, np.zeros_like(raw))
    assert not is_dark_patch(raw, usable, np.zeros_like(raw), origin, origin)


def test_the_halo_of_an_edited_mark_is_left_out_of_the_neighbor_patch() -> None:
    """A patch that touches the margin around an edit is refused."""
    raw = _sky()
    cleaned = raw.copy()
    origin = _grid_origin()
    cleaned[origin + 5, origin + PATCH_PX + 1] += 9.0
    usable = usable_mask(raw, cleaned, np.zeros_like(raw))
    assert not is_dark_patch(raw, usable, np.zeros_like(raw), origin, origin)


def test_a_star_in_a_patch_is_refused() -> None:
    """A cluster of bright pixels makes the patch an outlier and refuses it."""
    raw = _sky()
    origin = _grid_origin()
    raw[origin + 7 : origin + 12, origin + 9 : origin + 14] += 30.0
    usable = usable_mask(raw, raw, np.zeros_like(raw))
    assert not is_dark_patch(raw, usable, np.zeros_like(raw), origin, origin)


def test_a_lone_hot_pixel_leaves_the_patch_dark_sky() -> None:
    """One hot pixel is clipped out of the noise and does not refuse the patch."""
    raw = _sky()
    origin = _grid_origin()
    raw[origin + 7, origin + 9] += 30.0
    usable = usable_mask(raw, raw, np.zeros_like(raw))
    assert is_dark_patch(raw, usable, np.zeros_like(raw), origin, origin)


def test_a_lone_hot_pixel_does_not_change_the_pair_variance() -> None:
    """The clipped variance of adjacent differences ignores a single hot pixel."""
    clean = _sky()[:32, :32]
    hot = clean.copy()
    hot[7, 9] += 30.0
    assert paired_difference_variances(hot)[0] == pytest.approx(
        paired_difference_variances(clean)[0], rel=0.02
    )


def test_a_clean_sky_has_every_patch_of_the_grid() -> None:
    """Every patch of a flat sky is dark sky."""
    raw = _sky()
    usable = usable_mask(raw, raw, np.zeros_like(raw))
    assert len(dark_patches(raw, usable, np.zeros_like(raw))) == 24 * 24


def _profiles(amplitude: float, count: int = 40, seed: int = 2) -> list[np.ndarray]:
    """Column-mean profiles of 32-line strips: pixel noise 0.8 DN plus a planted 8-pixel band."""
    rng = np.random.default_rng(seed)
    columns = np.arange(RUN_PATCHES * PATCH_PX)
    return [
        amplitude * np.cos(2 * np.pi * columns / 8.0 + rng.uniform(0, 2 * np.pi))
        + 0.8 / np.sqrt(PATCH_PX) * rng.normal(size=columns.size)
        for _ in range(count)
    ]


def test_the_column_spectrum_recovers_a_planted_eight_pixel_band() -> None:
    """A planted band of 0.25 DN is recovered through random phases."""
    summary = banding_summary(_profiles(0.25))
    assert summary['amplitude_dn'] == pytest.approx(0.25, rel=0.1)
    assert summary['peak_frequency_cycles_per_px'] == pytest.approx(0.125, abs=0.003)


def test_the_column_spectrum_recovers_a_band_of_fixed_phase_coherently() -> None:
    """Strips that share a phase give the same amplitude from the coherent average."""
    columns = np.arange(RUN_PATCHES * PATCH_PX)
    rng = np.random.default_rng(3)
    profiles = [
        0.25 * np.cos(2 * np.pi * columns / 8.0)
        + 0.8 / np.sqrt(PATCH_PX) * rng.normal(size=columns.size)
        for _ in range(40)
    ]
    assert banding_summary(profiles)['coherent_amplitude_dn'] == pytest.approx(0.25, rel=0.1)


def test_a_band_free_field_is_bounded_well_below_the_planted_band() -> None:
    """A field of noise alone has a bound under a tenth of a DN and no detection."""
    summary = banding_summary(_profiles(0.0))
    assert summary['amplitude_upper_bound_dn'] < 0.1
    assert summary['amplitude_dn'] < summary['amplitude_upper_bound_dn']


def test_no_strips_give_no_banding_summary() -> None:
    """An empty list of profiles reports zero strips."""
    assert banding_summary([]) == {'strips': 0}


def test_banding_windows_follow_runs_of_dark_patches() -> None:
    """A sky with one reseau mark yields windows on the strips and runs that avoid it."""
    raw = _sky()
    cleaned = raw.copy()
    cleaned[40:44, 300:304] += 9.0
    usable = usable_mask(raw, cleaned, None)
    windows = dark_strips(raw, usable, None)
    assert len(windows) > 20
    assert all(
        not (y <= 44 and y + PATCH_PX >= 40 and x <= 304 and x + 256 >= 300) for y, x in windows
    )
