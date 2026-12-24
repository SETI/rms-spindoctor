"""Tests for the brightness that a twin's ring regions take from the real frame.

The fit's arithmetic and its minimums are checked on arrays.  The measurement on real ring
frames is an integration test in the twin tests.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from spindoctor.sim.twin_ring_brightness import (
    MIN_CLEAN_PIXELS,
    _model_scene,
    _outliers,
    fit_region,
    tukey_scale,
)


def test_the_scale_of_a_clean_model_is_recovered_exactly() -> None:
    """Data that are 0.37 times the model give 0.37."""
    model = np.linspace(0.01, 1.0, 400)
    assert tukey_scale(0.37 * model, model) == pytest.approx(0.37, rel=1e-9)


def test_the_scale_is_recovered_to_one_percent_through_noise_and_outliers() -> None:
    """Noise and 5 percent of pixels at ten times their value leave the scale within 1 percent."""
    rng = np.random.default_rng(5)
    model = rng.uniform(0.05, 1.0, 4000)
    data = 0.42 * model + rng.normal(0.0, 0.002, model.size)
    data[:200] *= 10.0
    assert tukey_scale(data, model) == pytest.approx(0.42, rel=0.01)


def test_outliers_would_bias_a_plain_fit() -> None:
    """The same data's least-squares scale is far above 0.42, so the weights do the work."""
    rng = np.random.default_rng(5)
    model = rng.uniform(0.05, 1.0, 4000)
    data = 0.42 * model + rng.normal(0.0, 0.002, model.size)
    data[:200] *= 10.0
    plain = float(np.sum(data * model) / np.sum(model * model))
    assert plain > 0.5


def _clean_region(count: int, bins: int) -> tuple[Any, Any, Any, Any]:
    """A region of ``count`` clean pixels spread over ``bins`` radial bins of 20 km."""
    rng = np.random.default_rng(2)
    model = rng.uniform(0.2, 1.0, count)
    radius = 100000.0 + 20.0 * (np.arange(count) % bins) + 10.0
    return 0.3 * model, model, radius, np.ones(count, dtype=bool)


def test_a_region_with_enough_clean_pixels_is_measured() -> None:
    """A region with the minimum pixels in two bins gives its albedo and no reason."""
    observed, model, radius, clean = _clean_region(MIN_CLEAN_PIXELS, 2)
    albedo, count, reason = fit_region(observed, model, radius, clean)
    assert albedo == pytest.approx(0.3)
    assert count == MIN_CLEAN_PIXELS
    assert reason is None


def test_a_region_with_too_few_clean_pixels_is_not_measured() -> None:
    """One pixel under the minimum gives no albedo, and the reason counts the pixels."""
    observed, model, radius, clean = _clean_region(MIN_CLEAN_PIXELS - 1, 2)
    albedo, count, reason = fit_region(observed, model, radius, clean)
    assert albedo is None
    assert count == MIN_CLEAN_PIXELS - 1
    assert (
        reason == f'it has {MIN_CLEAN_PIXELS - 1} clean pixels, and {MIN_CLEAN_PIXELS} are needed'
    )


def test_a_region_in_one_radial_bin_is_not_measured() -> None:
    """A single ring edge, all in one 20 km bin, cannot give a region mean."""
    observed, model, radius, clean = _clean_region(2000, 1)
    albedo, _count, reason = fit_region(observed, model, radius, clean)
    assert albedo is None
    assert reason == 'its clean pixels fill 1 radial bins of 20 km, and 2 are needed'


def test_an_isolated_bright_pixel_is_an_outlier_and_a_smooth_ramp_is_not() -> None:
    """A star-like pixel on a ramp is flagged and grown by two pixels; the ramp is not."""
    image = np.tile(np.linspace(1.0, 2.0, 64), (64, 1))
    clean = _outliers(image)
    assert not clean.any()
    image[30, 30] = 50.0
    flagged = _outliers(image)
    assert flagged[30, 30]
    assert flagged[32, 30]
    assert not flagged[34, 30]


def test_a_missing_pixel_is_not_an_outlier() -> None:
    """A NaN pixel is not flagged as bright."""
    image = np.ones((16, 16))
    image[8, 8] = np.nan
    assert not _outliers(image)[8, 8]


def test_the_model_scene_leaves_out_stars_and_noise_and_keeps_the_psf() -> None:
    """The model has no stars, the camera's optics only, and the given ring features."""
    scene = {
        'stars': [{'name': 'x'}],
        'artifacts': {'instrument_defaults': True},
        'ring_system': {'planet': 'SATURN', 'features': [{'name': 'old'}]},
    }
    model = _model_scene(scene, {'features': [{'name': 'new'}]})
    assert model['stars'] == []
    assert model['artifacts'] == {'instrument_defaults': ['optics']}
    assert model['ring_system']['features'] == [{'name': 'new'}]
    assert scene['stars'] == [{'name': 'x'}]


def test_the_model_scene_without_rings_leaves_the_planet() -> None:
    """The drawing without rings keeps the ring system's plane and planet and drops its features."""
    scene = {'ring_system': {'planet': 'SATURN', 'features': [{'name': 'old'}]}}
    model = _model_scene(scene, None)
    assert model['ring_system'] == {'planet': 'SATURN'}
