"""Tests for the brightness taken by a twin's ring regions from the real frame.

The fit's arithmetic and its minimums are checked on arrays.  The measurement on real ring
frames is an integration test in the twin tests.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from spindoctor.config import DEFAULT_CONFIG
from spindoctor.sim import twin_ring_brightness
from spindoctor.sim.twin_ring_brightness import (
    MIN_CLEAN_PIXELS,
    RingBrightness,
    _clip_levels,
    _dilate,
    _erode,
    _model_scene,
    _outliers,
    _sky_scene,
    fit_region,
    measure_ring_factors,
    stand_in_factors,
    stand_in_notes,
    tukey_scale,
)
from spindoctor.sim.twin_rings import SATURN_RING_REGIONS, RingFeatures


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


def test_a_quantized_plateau_gives_the_scale_of_the_majority() -> None:
    """A plateau of 950 pixels and 50 outliers gives the plateau's scale of 0.2."""
    model = np.full(1000, 100.0)
    data = np.where(np.arange(1000) < 950, 20.0, 200.0)
    assert tukey_scale(data, model) == pytest.approx(0.2, rel=1e-12)


def test_outliers_would_bias_a_plain_fit() -> None:
    """A plain least-squares fit of the same data lands far above 0.42, unlike the Tukey fit."""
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
    """A region with the minimum pixels in two bins is measured, with a reason of None."""
    observed, model, radius, clean = _clean_region(MIN_CLEAN_PIXELS, 2)
    albedo, count, reason = fit_region(observed, model, radius, clean)
    assert albedo == pytest.approx(0.3)
    assert count == MIN_CLEAN_PIXELS
    assert reason is None


def test_a_region_with_too_few_clean_pixels_is_not_measured() -> None:
    """One pixel under the minimum gives a factor of None and a reason that counts the pixels."""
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
    assert reason == 'its clean pixels fill only 1 of the 2 radial bins of 20 km needed'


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
    """The model has no stars, keeps only the camera's optical artifacts, and has the
    given ring features."""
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


def test_the_model_scene_takes_the_catalogs_ring_epoch() -> None:
    """Both reference drawings place the rings at the epoch used by the twin's scene."""
    model = _model_scene({'ring_epoch': 0.0, 'ring_system': {'planet': 'SATURN'}}, None, 2.5e8)
    assert model['ring_epoch'] == 2.5e8


def test_the_model_scene_leaves_out_the_faint_star_sky() -> None:
    """The model leaves out the faint stars of the ``sky_counts`` block."""
    model = _model_scene({'sky_counts': {'fit': 1}, 'ring_system': {'planet': 'SATURN'}}, None)
    assert 'sky_counts' not in model


_C_LOW = SATURN_RING_REGIONS['C'][0] + 1000.0


_SKY_COLUMNS = 80


def _ring_frame(level: float) -> np.ndarray[Any, Any]:
    """A 100 by 100 model that holds the level over the C ring and 0 over the empty sky."""
    frame = np.zeros((100, 100))
    frame[:, :_SKY_COLUMNS] = level
    return frame


def _measure(
    monkeypatch: pytest.MonkeyPatch,
    *,
    with_rings: np.ndarray[Any, Any],
    real: np.ndarray[Any, Any],
    without_rings: np.ndarray[Any, Any] | None = None,
    unknown_offset: bool = False,
    model_clip_dn: float = 1e9,
    real_clip_dn: float | None = None,
    full_well_dn: float = 1e9,
    marker: float = float('nan'),
    sky_level: float = 0.0,
    radius_start_km: float = _C_LOW,
    calls: list[dict[str, float]] | None = None,
    b_ring_edge: dict[str, Any] | None = None,
    light_time_s: float = 0.0,
    light_times: list[float] | None = None,
    clipped: np.ndarray[Any, Any] | None = None,
    renders: list[str] | None = None,
    stored: np.ndarray[Any, Any] | None = None,
    linear_error: str | None = None,
) -> Any:
    """Measure the C ring on synthetic frames: a ring model over the C ring, a real frame.

    The model's detector is a CCD of unit gain.  The drawing without bodies is blank sky.
    Each column of the frames lies 1 km farther out than the one before.

    Parameters:
        monkeypatch: Replaces the drawings, the radius map, and the detector settings.
        with_rings: The drawing of the rings at a factor of 1, in DN, before the model's
            clip.
        real: The real frame, in DN.
        without_rings: The drawing without rings, in DN, or None, the default, for blank
            sky.
        unknown_offset: Whether the real frame's pointing error is unknown, which widens
            the margins.  The default is False.
        model_clip_dn: The model's ADC ceiling, in DN.  The default is 1e9.
        real_clip_dn: The real frame's saturation level, in DN, or None, the default, for
            a frame without one.
        full_well_dn: The model's full well, in DN.  The default is 1e9.
        marker: The camera's missing-data marker.  The default is NaN.
        sky_level: The level of the blank sky, in DN.  The default is 0.
        radius_start_km: The ring radius of the first column, in km.  The default is
            1000 km outside the C ring's inner radius.
        calls: A list to which the factors of each request for features are added, or
            None, the default.
        b_ring_edge: The orbit of the B ring's drawn outer edge, or None, the default, for
            the B ring's fixed outer radius.
        light_time_s: The light time from the rings to the camera, in seconds.  The
            default is 0.
        light_times: A list to which the light time of each request for features is
            added, or None, the default.
        clipped: The pixels clipped as recorded by the frame's raw product, or None, the
            default, when the raw product does not record them.
        renders: A list to which each drawing, radius map, and read of the raw clipping is
            added, or None, the default.
        stored: The real frame's pixels as its product stores them, or None, the default,
            for ``real``.  The frame's linear data is ``real`` either way.
        linear_error: Why the frame's pixels cannot be put on a linear scale, or None, the
            default, when they can.

    Returns:
        The region factors, pixel counts, and reasons measured.
    """
    rows, cols = real.shape
    radius = np.broadcast_to(
        radius_start_km + np.arange(cols, dtype=np.float64), (rows, cols)
    ).copy()
    module = twin_ring_brightness

    def features(**kw: Any) -> RingFeatures:
        """A feature for each region, holding its factor, and a record of the factors."""
        if calls is not None:
            calls.append(dict(kw['factors']))
        if light_times is not None:
            light_times.append(kw['light_time_s'])
        return RingFeatures(
            features=[
                {'region': region, 'factor': factor} for region, factor in kw['factors'].items()
            ],
            ring_epoch=1.0,
            notes=[],
            regions=tuple(kw['factors']),
            b_ring_edge=b_ring_edge,
        )

    monkeypatch.setattr(module, 'ring_features_for_view', features)
    blank = np.full_like(with_rings, sky_level)
    planet_only = blank if without_rings is None else without_rings
    ceiling = min(model_clip_dn, full_well_dn)

    def render(model: dict[str, Any], _obs: Any) -> tuple[Any, dict[str, Any]]:
        """The drawing requested by the scene: rings, the planet alone, or blank sky.

        The rings' light scales with the factor of the region at each column, and the
        drawing clips at the model's ceiling.  The B ring ends at its drawn edge when one
        is given.
        """
        ring_system = model.get('ring_system')
        drawn = None if ring_system is None else ring_system.get('features')
        if renders is not None:
            kind = 'sky' if ring_system is None else 'planet' if drawn is None else 'rings'
            renders.append(f'{kind} {len(drawn or ())}')
        if ring_system is None:
            return blank, {}
        if drawn is None:
            return planet_only, {}
        factor = {feature['region']: feature['factor'] for feature in drawn}
        scale = np.ones_like(radius)
        spans = dict(SATURN_RING_REGIONS)
        if b_ring_edge is not None:
            spans['B'] = (spans['B'][0], b_ring_edge['a_km'])
            spans['CD'] = (b_ring_edge['a_km'], spans['CD'][1])
        for region, (low, high) in spans.items():
            scale[(radius >= low) & (radius < high)] = factor[region]
        return np.minimum(planet_only + scale * (with_rings - planet_only), ceiling), {}

    def radius_map(
        *_a: Any,
    ) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]]:
        """The radius and longitude of each pixel, and a record of the map's computation."""
        if renders is not None:
            renders.append('radius map')
        return radius, np.ones_like(radius), np.zeros_like(radius)

    def clipped_pixels() -> np.ndarray[Any, Any] | None:
        """The raw product's clipped pixels, and a record of their read."""
        if renders is not None:
            renders.append('raw clipping')
        return clipped

    monkeypatch.setattr(module, 'render_navigated_frame', render)
    monkeypatch.setattr(module, '_ring_radius_map', radius_map)
    monkeypatch.setattr(module, 'parse', lambda _cls, model, **_kw: model, raising=False)
    detector = SimpleNamespace(
        detector_model='ccd',
        data_units='raw_dn',
        saturation_dn=model_clip_dn,
        full_well_e=full_well_dn,
        binning=1,
        gain_e_per_dn=1.0,
        bias_dn=0.0,
    )
    monkeypatch.setattr(
        module,
        'resolve_render_settings',
        lambda *_a, **_kw: SimpleNamespace(detector=detector),
        raising=False,
    )

    def linear_data() -> np.ndarray[Any, Any]:
        """The real frame on a linear scale, or the refusal asked for."""
        if linear_error is not None:
            raise ValueError(linear_error)
        return real

    obs = SimpleNamespace(
        data=real if stored is None else stored,
        linear_data=linear_data,
        data_shape_vu=real.shape,
        saturation_level=lambda: real_clip_dn,
        clipped_pixels=clipped_pixels,
        is_sim_twin=False,
        inst_config=SimpleNamespace(noise=SimpleNamespace(marker=lambda: marker)),
    )
    return measure_ring_factors(
        obs,  # type: ignore[arg-type]
        {'ring_system': {'planet': 'SATURN'}},
        planet='SATURN',
        time=0.0,
        radii_km=(radius_start_km, radius_start_km + cols),
        planted_offset_vu=(0.0, 0.0),
        offset_known=not unknown_offset,
        config=DEFAULT_CONFIG,
        light_time_s=light_time_s,
    )


def test_the_fit_reads_the_real_frame_on_its_linear_scale(monkeypatch: pytest.MonkeyPatch) -> None:
    """A frame stored in codes that compress its DN is fitted in its decoded DN."""
    with_rings = _ring_frame(400.0)
    real = 0.5 * with_rings
    result = _measure(monkeypatch, with_rings=with_rings, real=real, stored=np.sqrt(real))
    assert result.factors['C'] == pytest.approx(0.5, rel=1e-6)


def test_a_frame_whose_pixels_cannot_be_made_linear_has_no_region_measured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every region takes the frame's reason, and no model is drawn."""
    renders: list[str] = []
    with_rings = _ring_frame(400.0)
    result = _measure(
        monkeypatch,
        with_rings=with_rings,
        real=0.5 * with_rings,
        renders=renders,
        linear_error='the frame kept only the low 8 bits of each pixel',
    )
    assert result.factors == {}
    assert result.reasons['C'] == (
        'the real frame cannot be compared with the model: the frame kept only the low 8 '
        'bits of each pixel'
    )
    assert renders == []


def test_a_twin_clips_where_the_model_does() -> None:
    """A twin of a raw frame clips at the renderer's full well of 100 DN.

    The camera's own level is 4095 DN.  Both levels are scaled by 0.999.
    """
    detector = SimpleNamespace(
        detector_model='ccd', data_units='raw_dn', saturation_dn=4095.0, full_well_e=100.0,
        binning=1, gain_e_per_dn=1.0, bias_dn=0.0,
    )  # fmt: skip
    twin = SimpleNamespace(is_sim_twin=True, saturation_level=lambda: 4095.0)
    _model, real = _clip_levels(twin, detector, (1, 2))  # type: ignore[arg-type]
    assert real is not None
    np.testing.assert_allclose(real, np.full((1, 2), 99.9))


def test_a_region_whose_rings_clip_the_model_is_drawn_dimmer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A plateau that clips the model at a factor of 1 is drawn at 0.25 and fitted whole."""
    true_model = _ring_frame(40.0)
    true_model[:, :40] = 200.0
    calls: list[dict[str, float]] = []
    result = _measure(
        monkeypatch, with_rings=true_model, real=0.2 * true_model, model_clip_dn=100.0, calls=calls
    )
    assert [call['C'] for call in calls] == [1.0, 0.25]
    assert result.factors['C'] == pytest.approx(0.2, rel=1e-6)


def test_a_region_drawn_dimmer_keeps_its_clipped_pixels(monkeypatch: pytest.MonkeyPatch) -> None:
    """The plateau's pixels, clipped at a factor of 1, are fitted at the dimmer factor."""
    true_model = _ring_frame(40.0)
    true_model[:, :40] = 200.0
    unclipped = _measure(monkeypatch, with_rings=true_model, real=0.2 * true_model)
    clipped = _measure(
        monkeypatch, with_rings=true_model, real=0.2 * true_model, model_clip_dn=100.0
    )
    assert clipped.pixels['C'] == unclipped.pixels['C']


def test_a_model_that_clips_after_three_dimmings_leaves_those_pixels_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A plateau 100 times the clip clips at 1/64 too, so it leaves the fit.

    The rest of the ring, at 10 times the clip, is fitted at 1/64.
    """
    true_model = _ring_frame(1000.0)
    true_model[:, :40] = 10000.0
    calls: list[dict[str, float]] = []
    result = _measure(
        monkeypatch, with_rings=true_model, real=0.2 * true_model, model_clip_dn=100.0, calls=calls
    )
    assert [call['C'] for call in calls] == [1.0, 0.25, 0.0625, 0.015625]
    assert result.factors['C'] == pytest.approx(0.2, rel=1e-6)


def test_the_model_floor_counts_the_regions_saturated_peak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A wing at 3 percent of a saturated peak stays below the 5 percent floor and is not fitted."""
    model = _ring_frame(30.0)
    model[:, :40] = 1000.0
    real = 0.2 * model
    result = _measure(monkeypatch, with_rings=model, real=real, real_clip_dn=200.0)
    assert 'C' not in result.factors


def test_a_real_plateau_below_the_adc_ceiling_is_left_out(monkeypatch: pytest.MonkeyPatch) -> None:
    """A real frame that fills its well below the ADC ceiling has its pixels at the
    frame's own saturation level left out."""
    true_model = _ring_frame(60.0)
    true_model[:, :40] = 400.0
    real = np.minimum(0.5 * true_model, 50.0)
    result = _measure(
        monkeypatch, with_rings=true_model, real=real, model_clip_dn=4095.0, real_clip_dn=50.0
    )
    assert result.factors['C'] == pytest.approx(0.5, rel=1e-6)


def test_a_plateau_clipped_in_the_raw_product_is_left_out(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pixels clipped in the raw product leave the fit, though they lie below the model's
    and the frame's saturation levels."""
    true_model = _ring_frame(60.0)
    true_model[:, :50] = 400.0
    real = np.minimum(0.5 * true_model, 150.0)
    result = _measure(
        monkeypatch, with_rings=true_model, real=real, model_clip_dn=4095.0, clipped=real >= 150.0
    )
    assert result.factors['C'] == pytest.approx(0.5, rel=1e-6)


def test_a_region_whose_clipped_pixels_contradict_its_fit_is_not_measured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When half the region is clipped at 2.5 times its model, above the 0.5 fitted to the
    rest, the region is not measured."""
    model = _ring_frame(60.0)
    real = 0.5 * model
    real[:, :40] = 150.0
    result = _measure(
        monkeypatch, with_rings=model, real=real, model_clip_dn=4095.0, clipped=real >= 150.0
    )
    assert result.reasons['C'] == (
        'the real frame clipped 3478 of the 6956 pixels that pass every other test (50%), '
        'and their values put its factor at no less than 2.5, above the 0.5 fitted to the rest'
    )


def test_a_region_whose_few_clipped_pixels_agree_with_its_fit_is_measured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A region whose clipped strip lies below the fitted factor times the model is
    measured."""
    true_model = _ring_frame(60.0)
    true_model[:, 20:30] = 200.0
    real = np.minimum(0.5 * true_model, 80.0)
    result = _measure(
        monkeypatch, with_rings=true_model, real=real, model_clip_dn=4095.0, clipped=real >= 80.0
    )
    assert result.factors['C'] == pytest.approx(0.5, rel=1e-6)


def test_a_model_plateau_at_the_full_well_below_the_adc_ceiling_is_drawn_dimmer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The model clips at the full well when it is lower than the ADC ceiling."""
    true_model = _ring_frame(40.0)
    true_model[:, :40] = 200.0
    calls: list[dict[str, float]] = []
    result = _measure(
        monkeypatch,
        with_rings=true_model,
        real=0.2 * true_model,
        model_clip_dn=4095.0,
        full_well_dn=100.0,
        calls=calls,
    )
    assert [call['C'] for call in calls] == [1.0, 0.25]
    assert result.factors['C'] == pytest.approx(0.2, rel=1e-6)


def test_a_frame_with_no_empty_sky_takes_the_blank_sky_drawing_as_its_background(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rings filling the frame leave too little sky, so the blank-sky drawing is the background."""
    model = np.full((100, 100), 20.0)
    result = _measure(monkeypatch, with_rings=3.0 + model, real=3.0 + 0.5 * model, sky_level=3.0)
    assert result.factors['C'] == pytest.approx(0.5, rel=1e-6)


def test_missing_data_markers_are_not_measured(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pixels that carry the missing-data marker leave the fit, so the factor is the true 0.2."""
    model = _ring_frame(100.0)
    real = 0.2 * model + 5.0
    real[:, :40] = 0.0
    result = _measure(monkeypatch, with_rings=model, real=real, marker=0.0)
    assert result.factors['C'] == pytest.approx(0.2, rel=1e-6)


def test_isolated_bad_pixels_do_not_widen_by_the_boundary_margin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A flagged pixel removes the pixels around it, and the boundary margin does not
    erode them a second time."""
    real = np.zeros((100, 100))
    real[:, :_SKY_COLUMNS] = 20.0
    real[2::5, 2::5] = 1000.0
    result = _measure(monkeypatch, with_rings=_ring_frame(100.0), real=real)
    assert result.pixels['C'] >= MIN_CLEAN_PIXELS


def test_a_planet_that_fills_most_of_the_frame_is_not_read_as_sky(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The background comes from the blank sky, though most of the frame is a lit planet.

    The planet covers 65 percent of the frame, in a ramp, so its dim half lies under the
    median of the drawing.  It would be read as sky if the background came from the
    drawing's median.
    """
    rows, cols = 100, 200
    planet = np.zeros((rows, cols))
    planet[:, 70:] = np.linspace(1.0, 60.0, cols - 70)
    ring = np.zeros((rows, cols))
    ring[:, :50] = 100.0
    real = planet + 0.2 * ring + 5.0
    result = _measure(monkeypatch, with_rings=planet + ring, without_rings=planet, real=real)
    assert result.factors['C'] == pytest.approx(0.2, rel=1e-6)


def test_the_background_stays_clear_of_ring_light_within_the_pointing_margin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A real ring 20 pixels past the model, inside the 25 pixel margin, is kept out of the sky."""
    rows, cols = 100, 132
    ring = np.zeros((rows, cols))
    ring[:, :100] = 100.0
    real = 0.2 * ring + 5.0
    real[:, 100:120] += 20.0
    result = _measure(monkeypatch, with_rings=ring, real=real, unknown_offset=True)
    assert result.factors['C'] == pytest.approx(0.2, rel=1e-6)


def test_the_pointing_margin_reaches_the_same_distance_along_a_diagonal() -> None:
    """A displacement of (17, 17) pixels is 24 pixels away, inside a 25 pixel margin."""
    mask = np.zeros((101, 101), dtype=bool)
    mask[30, 30] = True
    grown = _dilate(mask, 25)
    assert grown[47, 47]
    assert not grown[56, 56]


def test_the_erosion_margin_reaches_the_same_distance_along_a_diagonal() -> None:
    """A pixel at (17, 17) pixels from a dark one is 24 pixels away, inside a 25 pixel margin."""
    bright = np.ones((151, 151), dtype=bool)
    bright[50, 50] = False
    kept = _erode(bright, 25)
    assert not kept[67, 67]
    assert kept[76, 76]


def test_the_sky_scene_has_no_body_and_no_ring_system() -> None:
    """The blank-sky drawing keeps the camera and leaves out every body and the ring system."""
    scene = {'bodies': [{'name': 'SATURN'}], 'ring_system': {'planet': 'SATURN'}, 'stars': [1]}
    sky = _sky_scene(scene, 2.5e8)
    assert 'bodies' not in sky
    assert 'ring_system' not in sky
    assert sky['stars'] == []


def test_the_model_takes_the_rings_light_time(monkeypatch: pytest.MonkeyPatch) -> None:
    """The model is drawn with the ring plane's light time of 4 s."""
    light_times: list[float] = []
    _measure(
        monkeypatch,
        with_rings=_ring_frame(40.0),
        real=_ring_frame(20.0),
        light_time_s=4.0,
        light_times=light_times,
    )
    assert light_times == [4.0]


def test_the_model_draws_every_region_and_the_planet_and_the_sky_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without a clip, the fit draws every region, the planet, and the sky once each."""
    renders: list[str] = []
    _measure(monkeypatch, with_rings=_ring_frame(40.0), real=_ring_frame(20.0), renders=renders)
    every = f'rings {len(SATURN_RING_REGIONS)}'
    assert renders == ['radius map', every, 'planet 0', 'sky 0', 'raw clipping']


def test_a_ring_in_front_of_the_planets_disc_has_no_clean_pixel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The planet's light behind the ring does not scale with the ring's albedo.

    Every pixel of the ring lies on the planet, so the fit leaves out every one.
    """
    planet = np.full((100, 100), 50.0)
    ring = _ring_frame(100.0)
    result = _measure(
        monkeypatch, with_rings=planet + ring, without_rings=planet, real=planet + 0.2 * ring
    )
    assert result.reasons['C'] == 'it has 0 clean pixels, and 500 are needed'


def test_the_b_ring_ends_at_its_drawn_outer_edge(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Cassini Division starts at the B ring's drawn edge at 117,600 km.

    The B ring's material reaches 117,600 km at a factor of 0.5, and the Cassini Division
    outside it has a factor of 0.2.  Counted from the fixed radius of 117,507 km, the
    Cassini Division would hold the B ring's material.
    """
    start = 117400.0
    radius = start + np.arange(300.0)
    model = np.broadcast_to(np.where(radius < 117600.0, 40.0, 10.0), (100, 300)).copy()
    real = model * np.where(radius < 117600.0, 0.5, 0.2)
    result = _measure(
        monkeypatch,
        with_rings=model,
        real=real,
        radius_start_km=start,
        b_ring_edge={'a_km': 117600.0},
    )
    assert result.factors['CD'] == pytest.approx(0.2, rel=1e-6)


def test_a_clipped_b_ring_outside_its_fixed_radius_is_drawn_dimmer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A close-up from 117,510 to 117,570 km, inside the B ring's drawn edge at 117,600
    km, clips the model, and the B ring is drawn dimmer.

    Every pixel lies outside the B ring's fixed outer radius of 117,507 km.
    """
    start = 117510.0
    model = np.full((100, 60), 200.0)
    calls: list[dict[str, float]] = []
    result = _measure(
        monkeypatch,
        with_rings=model,
        real=0.2 * model,
        model_clip_dn=100.0,
        radius_start_km=start,
        b_ring_edge={'a_km': 117600.0},
        calls=calls,
    )
    assert [call['B'] for call in calls] == [1.0, 0.25]
    assert [call['CD'] for call in calls] == [1.0, 1.0]
    assert result.factors['B'] == pytest.approx(0.2, rel=1e-6)


def test_an_unmeasured_region_stands_in_at_the_median_of_the_measured_factors() -> None:
    """With C, CD, and A measured at 0.2, 0.6, and 0.9, the B ring takes 0.6."""
    factors = stand_in_factors({'C': 0.2, 'CD': 0.6, 'A': 0.9})
    assert factors == {'C': 0.2, 'B': 0.6, 'CD': 0.6, 'A': 0.9}


def test_every_region_stands_in_at_a_factor_of_1_when_none_is_measured() -> None:
    """No measured region leaves every region at its packaged albedo."""
    assert stand_in_factors({}) == dict.fromkeys(SATURN_RING_REGIONS, 1.0)


def test_a_stood_in_region_is_noted_with_its_reason_and_its_factor() -> None:
    """The note gives the fit's reason, the factor drawn, and the rule."""
    brightness = RingBrightness(
        factors={'B': 0.4}, reasons={'CD': 'it has 3 clean pixels'}, pixels={'B': 900}
    )
    notes = stand_in_notes(brightness, stand_in_factors(brightness.factors), ('B', 'CD', 'A'))
    assert notes == [
        'ring region CD is not measured (it has 3 clean pixels), and it is drawn at 0.4000 '
        'times its packaged albedo, the median of the factors measured on the frame',
        'ring region A is not measured (it lies outside the frame), and it is drawn at '
        '0.4000 times its packaged albedo, the median of the factors measured on the frame',
    ]


def test_a_frame_without_a_measured_region_notes_the_packaged_albedo() -> None:
    """A region drawn at a factor of 1 is noted as drawn at its packaged albedo."""
    brightness = RingBrightness(factors={}, reasons={'A': 'it has 0 clean pixels'}, pixels={})
    notes = stand_in_notes(brightness, stand_in_factors({}), ('A',))
    assert notes == [
        'ring region A is not measured (it has 0 clean pixels), and it is drawn at its '
        'packaged albedo, since no region of the frame is measured'
    ]
