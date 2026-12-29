"""Unit tests for FOM 5 dynamic-range stats and exposure stratification."""

from __future__ import annotations

import numpy as np
import pytest
from util.sim_realism.dynamic_range import (
    SIGNAL_PERCENTILES,
    covered_pixel_mask,
    frame_dynamic_range,
    stratify_by_exposure,
)

# A marker value that no pixel holds, so the frame has no border.
NO_MARKER = float('nan')


def test_frame_dynamic_range_saturation_fraction() -> None:
    """Pixels at or above the saturation level are counted exactly."""
    image = np.zeros((10, 10))
    image[:2, :5] = 4095.0
    stats = frame_dynamic_range(
        image, saturation_level=4095.0, noise_sigma=1.0, marker_value=NO_MARKER
    )
    assert stats.frac_saturated == pytest.approx(0.1)


def test_frame_dynamic_range_near_floor_fraction() -> None:
    """The near-floor fraction counts pixels within one sigma of the floor."""
    rng = np.random.default_rng(21)
    image = rng.normal(20.0, 2.0, (100, 100))
    image[:50] += 500.0  # upper half far from floor
    stats = frame_dynamic_range(
        image, saturation_level=4095.0, noise_sigma=2.0, marker_value=NO_MARKER
    )
    assert 0.0 < stats.frac_near_floor < 0.5


def test_a_frame_without_a_noise_sigma_takes_the_band_of_its_robust_sigma() -> None:
    """With a NaN sigma the band is 1.4826 times the median absolute deviation of the pixels."""
    image = np.tile(np.arange(100.0), (10, 1))
    band = 1.4826 * 25.0
    stats = frame_dynamic_range(
        image, saturation_level=1000.0, noise_sigma=float('nan'), marker_value=NO_MARKER
    )
    assert stats.frac_near_floor == pytest.approx((np.floor(1.0 + band) + 1) / 100.0)


def test_frame_dynamic_range_percentile_count() -> None:
    """One percentile value per configured level."""
    stats = frame_dynamic_range(
        np.arange(100.0).reshape(10, 10),
        saturation_level=99.0,
        noise_sigma=0.0,
        marker_value=NO_MARKER,
    )
    assert len(stats.percentiles) == len(SIGNAL_PERCENTILES)
    assert stats.percentiles[3] == pytest.approx(49.5)


def test_frame_dynamic_range_empty_is_nan() -> None:
    """An all-NaN frame yields NaN statistics."""
    stats = frame_dynamic_range(
        np.full((4, 4), np.nan), saturation_level=1.0, noise_sigma=1.0, marker_value=NO_MARKER
    )
    assert np.isnan(stats.frac_saturated)


def test_stratify_by_exposure_default_edges() -> None:
    """Frames land in the documented strata; None goes to 'unknown'."""
    strata = stratify_by_exposure([0.01, 0.1, 1.0, 10.0, None, 0.4])
    assert strata['lt_0.05s'] == [0]
    assert strata['0.05s_to_0.5s'] == [1, 5]
    assert strata['0.5s_to_5s'] == [2]
    assert strata['ge_5s'] == [3]
    assert strata['unknown'] == [4]


def test_stratify_by_exposure_boundary_goes_up() -> None:
    """An exposure exactly on an edge lands in the higher stratum."""
    strata = stratify_by_exposure([0.5])
    assert strata == {'0.5s_to_5s': [0]}


def test_stratify_by_exposure_omits_empty_strata() -> None:
    """Only populated strata appear in the mapping."""
    strata = stratify_by_exposure([10.0])
    assert list(strata) == ['ge_5s']


def _bordered_frame() -> np.ndarray:
    """A noisy 60 x 60 interior inside a 10-px border of zeros."""
    rng = np.random.default_rng(5)
    image = np.zeros((80, 80))
    image[10:70, 10:70] = rng.normal(50.0, 2.0, (60, 60))
    return image


def test_the_floor_comes_from_the_covered_interior() -> None:
    """A zero border reaching the frame's edge leaves the 1st percentile at the interior's."""
    image = _bordered_frame()
    stats = frame_dynamic_range(image, saturation_level=1000.0, noise_sigma=2.0, marker_value=0.0)
    assert stats.percentiles[0] == pytest.approx(np.percentile(image[10:70, 10:70], 1.0))


def test_the_near_floor_fraction_counts_covered_pixels_only() -> None:
    """The border is left out of the near-floor count and of the pixel total."""
    image = _bordered_frame()
    stats = frame_dynamic_range(image, saturation_level=1000.0, noise_sigma=2.0, marker_value=0.0)
    interior = image[10:70, 10:70]
    expected = np.count_nonzero(interior <= np.percentile(interior, 1.0) + 2.0) / interior.size
    assert stats.frac_near_floor == pytest.approx(expected)


def test_a_zero_region_inside_the_frame_stays_covered() -> None:
    """Zeros that do not touch the frame's edge keep the floor at the marker."""
    image = np.random.default_rng(6).normal(50.0, 2.0, (80, 80))
    image[30:40, 30:40] = 0.0
    stats = frame_dynamic_range(image, saturation_level=1000.0, noise_sigma=2.0, marker_value=0.0)
    assert stats.percentiles[0] == 0.0


def test_the_covered_mask_drops_only_the_marker_region_at_the_edge() -> None:
    """A marker component at the border is excluded, and one in the interior is kept."""
    image = _bordered_frame()
    image[30:32, 30:32] = 0.0
    mask = covered_pixel_mask(image, 0.0)
    assert not mask[0, 0]
    assert mask[30, 30]
    assert int(np.count_nonzero(~mask)) == 80 * 80 - 60 * 60


def test_a_frame_without_the_marker_loses_no_pixel() -> None:
    """A frame without a pixel at the marker is wholly covered."""
    assert covered_pixel_mask(np.full((8, 8), 3.0), 0.0).all()


def test_a_full_width_missing_row_and_a_truncated_row_stay_covered() -> None:
    """Lost lines that reach the edge are thinner than the border, so the frame keeps them."""
    image = _bordered_frame()
    image[40, :] = 0.0
    image[50, 45:] = 0.0
    mask = covered_pixel_mask(image, 0.0)
    assert mask[40, 10:70].all()
    assert mask[50, 45:70].all()
    assert int(np.count_nonzero(~mask)) == 80 * 80 - 60 * 60
