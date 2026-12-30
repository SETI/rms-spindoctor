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
from spindoctor.schema import parse as schema_parse
from spindoctor.sim import twin_ring_brightness
from spindoctor.sim.scene.truth import Scene
from spindoctor.sim.shared.ring_projection import RingProjection
from spindoctor.sim.twin_ring_brightness import (
    MIN_CLEAN_PIXELS,
    RingBrightness,
    _outliers,
    _side_ringlet_pixels,
    _sky_scene,
    fit_region,
    measure_ring_factors,
    stand_in_factors,
    stand_in_notes,
    tukey_scale,
)
from spindoctor.sim.twin_rings import SATURN_RING_REGIONS, RingFeatures, SideRinglet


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


def _clean_region(count: int) -> tuple[Any, Any, Any]:
    """A region of ``count`` clean pixels whose real values are 0.3 times the model."""
    rng = np.random.default_rng(2)
    model = rng.uniform(0.2, 1.0, count)
    return 0.3 * model, model, np.ones(count, dtype=bool)


def test_a_region_with_enough_clean_pixels_is_measured() -> None:
    """A region with the minimum pixels is measured, with a reason of None."""
    observed, model, clean = _clean_region(MIN_CLEAN_PIXELS)
    albedo, count, reason = fit_region(observed, model, clean)
    assert albedo == pytest.approx(0.3)
    assert count == MIN_CLEAN_PIXELS
    assert reason is None


def test_a_region_with_too_few_clean_pixels_is_not_measured() -> None:
    """One pixel under the minimum gives a factor of None and a reason that counts the pixels."""
    observed, model, clean = _clean_region(MIN_CLEAN_PIXELS - 1)
    albedo, count, reason = fit_region(observed, model, clean)
    assert albedo is None
    assert count == MIN_CLEAN_PIXELS - 1
    assert (
        reason == f'it has {MIN_CLEAN_PIXELS - 1} clean pixels, and {MIN_CLEAN_PIXELS} are needed'
    )


def test_a_region_darker_than_the_background_is_not_measured() -> None:
    """Real values below the background give a negative factor, and the region is not
    measured."""
    observed, model, clean = _clean_region(MIN_CLEAN_PIXELS)
    albedo, _count, reason = fit_region(-observed, model, clean)
    assert albedo is None
    assert reason == 'its fitted factor is -0.3, which is not positive'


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


_C_LOW = SATURN_RING_REGIONS['C'][0] + 1000.0
_BEYOND_F_RING_KM = 2.0e5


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
    twin_clip_dn: float = 1e9,
    real_clip_dn: float | None = None,
    marker: float = float('nan'),
    sky_level: float = 0.0,
    radius_start_km: float = _C_LOW,
    sky_radius_km: np.ndarray[Any, Any] | None = None,
    windows: list[tuple[float, float]] | None = None,
    sides: list[SideRinglet] | None = None,
    light_time_s: float = 0.0,
    light_times: list[float] | None = None,
    clipped: np.ndarray[Any, Any] | None = None,
    models: list[dict[str, Any]] | None = None,
    stored: np.ndarray[Any, Any] | None = None,
    linear_error: str | None = None,
    scene: dict[str, Any] | None = None,
) -> Any:
    """Measure the C ring on synthetic frames: a ring model over the C ring, a real frame.

    The twin's detector is a CCD of unit gain.  The drawing without bodies is blank sky.
    Each column of the frames lies 1 km farther out than the one before.

    Parameters:
        monkeypatch: Replaces the drawings, the radius map, and the detector settings.
        with_rings: The drawing of the rings at a factor of 1, in DN, before any clip.
        real: The real frame, in DN.
        without_rings: The drawing without rings, in DN, or None, the default, for blank
            sky.
        unknown_offset: Whether the real frame's pointing error is unknown, which widens
            the margins.  The default is False.
        twin_clip_dn: The twin's ADC ceiling and full well, in DN, at which a drawing that
            does not raise them clips.  The default is 1e9.
        real_clip_dn: The real frame's saturation level, in DN, or None, the default, for
            a frame without one.
        marker: The camera's missing-data marker.  The default is NaN.
        sky_level: The level of the blank sky, in DN.  The default is 0.
        radius_start_km: The ring radius of the first column, in km.  The default is
            1000 km outside the C ring's inner radius.
        sky_radius_km: The ring radius, in km, of each column where the rings model
            matches the drawing without rings in every row.  None, the default, puts those
            columns beyond the F ring's outer limit.
        windows: The bands' windows, in km, or None, the default, for none.
        sides: The side ringlets in the windows, or None, the default, for none.
        light_time_s: The light time from the rings to the camera, in seconds.  The
            default is 0.
        light_times: A list to which the light time of each request for features is
            added, or None, the default.
        clipped: The pixels clipped as recorded by the frame's raw product, or None, the
            default, when the raw product does not record them.
        models: A list to which the scene of each drawing is added, or None, the default.
        stored: The real frame's pixels as its product stores them, or None, the default,
            for ``real``.  The frame's linear data is ``real`` either way.
        linear_error: Why the frame's pixels cannot be put on a linear scale, or None, the
            default, when they can.
        scene: The twin's scene, or None, the default, for a scene that holds only the
            ring system.

    Returns:
        The region factors, pixel counts, and reasons measured.
    """
    rows, cols = real.shape
    radius = np.broadcast_to(
        radius_start_km + np.arange(cols, dtype=np.float64), (rows, cols)
    ).copy()
    module = twin_ring_brightness

    def features(**kw: Any) -> RingFeatures:
        """A feature for each region at its factor, and a record of the light time."""
        if light_times is not None:
            light_times.append(kw['light_time_s'])
        return RingFeatures(
            features=[{'region': region, 'factor': f} for region, f in kw['factors'].items()],
            ring_epoch=1.0,
            notes=[],
            windows=windows or [],
            sides=sides or [],
        )

    monkeypatch.setattr(module, 'ring_features_for_view', features)
    blank = np.full_like(with_rings, sky_level)
    planet_only = blank if without_rings is None else without_rings
    sky = np.all(with_rings == planet_only, axis=0)
    radius[:, sky] = _BEYOND_F_RING_KM if sky_radius_km is None else sky_radius_km[sky]

    def render(model: dict[str, Any], _obs: Any) -> tuple[Any, dict[str, Any]]:
        """The drawing requested by the scene: rings, the planet alone, or blank sky.

        The rings' light is scaled by the factor of their features.  The drawing rounds to
        whole DN, as the exact quantization does, and clips at the scene's ADC ceiling, or
        at the twin's when the scene does not state one.
        """
        if models is not None:
            models.append(model)
        ring_system = model.get('ring_system')
        drawn = None if ring_system is None else ring_system.get('features')
        ceiling = model.get('detector', {}).get('saturation_dn', twin_clip_dn)
        if ring_system is None:
            image = blank
        elif drawn is None:
            image = planet_only
        else:
            image = planet_only + drawn[0]['factor'] * (with_rings - planet_only)
        return np.minimum(np.rint(image), ceiling), {}

    monkeypatch.setattr(module, 'render_navigated_frame', render)
    monkeypatch.setattr(module, '_ring_radius_map', lambda *_a: (radius, np.zeros_like(radius)))

    def parse(cls: type[Any], data: Any, **kw: Any) -> Any:
        """The twin's scene as it is, and any other type parsed."""
        return data if cls is Scene else schema_parse(cls, data, **kw)

    monkeypatch.setattr(module, 'parse', parse)
    detector = SimpleNamespace(
        detector_model='ccd',
        data_units='raw_dn',
        saturation_dn=twin_clip_dn,
        full_well_e=twin_clip_dn,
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
        clipped_pixels=lambda: clipped,
        inst_config=SimpleNamespace(noise=SimpleNamespace(marker=lambda: marker)),
        midtime=0.0,
    )
    view = SimpleNamespace(
        obs=obs,
        radii=np.array([radius_start_km, radius_start_km + cols]),
        planted_offset_vu=(0.0, 0.0),
    )
    plane = SimpleNamespace(
        planet='SATURN',
        catalog_longitude_deg=0.0,
        light_time_s=light_time_s,
        opening_deg=30.0,
        node_deg=0.0,
        range_km=1.0e6,
    )
    return measure_ring_factors(
        view,  # type: ignore[arg-type]
        {'ring_system': {'planet': 'SATURN'}} if scene is None else scene,
        plane,  # type: ignore[arg-type]
        offset_known=not unknown_offset,
        config=DEFAULT_CONFIG,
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
    models: list[dict[str, Any]] = []
    with_rings = _ring_frame(400.0)
    result = _measure(
        monkeypatch,
        with_rings=with_rings,
        real=0.5 * with_rings,
        models=models,
        linear_error='the frame kept only the low 8 bits of each pixel',
    )
    assert result.factors == {}
    assert result.reasons['C'] == (
        'the real frame cannot be compared with the model: the frame kept only the low 8 '
        'bits of each pixel'
    )
    assert models == []


def test_a_region_bright_enough_to_clip_the_twin_is_fitted_whole(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A plateau at twice the twin's clip is drawn without the clip and fitted with every
    pixel, as a ring below the clip is."""
    true_model = _ring_frame(40.0)
    true_model[:, :40] = 200.0
    clipping = _measure(
        monkeypatch, with_rings=true_model, real=0.2 * true_model, twin_clip_dn=100.0
    )
    below = _measure(monkeypatch, with_rings=true_model, real=0.2 * true_model)
    assert clipping.factors['C'] == pytest.approx(0.2, rel=1e-6)
    assert clipping.pixels['C'] == below.pixels['C']


def test_a_region_fainter_than_1_dn_is_measured(monkeypatch: pytest.MonkeyPatch) -> None:
    """A ring 0.4 DN above a pedestal of 100 DN is measured.

    A drawing at a factor of 1 would round the ring away.  The fit recovers the real
    frame's factor of 0.5.
    """
    model = 100.0 + _ring_frame(0.4)
    real = 100.0 + 0.5 * _ring_frame(0.4)
    result = _measure(monkeypatch, with_rings=model, real=real, sky_level=100.0)
    assert result.factors['C'] == pytest.approx(0.5, rel=1e-3)


def test_the_pixels_of_a_bands_window_are_left_out_of_the_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A window 20 km wide, where the real frame is three times brighter than the rest of
    the region, leaves the factor at the rest's 0.5 and removes its columns and the margin
    beside them."""
    model = _ring_frame(60.0)
    real = 0.5 * model
    real[:, 30:51] *= 3.0
    window = (_C_LOW + 30.0, _C_LOW + 50.0)
    whole = _measure(monkeypatch, with_rings=model, real=0.5 * model)
    result = _measure(monkeypatch, with_rings=model, real=real, windows=[window])
    assert result.factors['C'] == pytest.approx(0.5, rel=1e-6)
    # The frame's edges erode the region to 94 rows, and the window takes the 25 columns
    # less than 3 pixels from its radii or inside them.
    assert result.pixels['C'] == whole.pixels['C'] - 94 * 25


def test_the_pixels_of_a_side_ringlet_count_for_its_regions_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A B ring seen mostly beside the Huygens gap is measured on its side ringlet.

    The frame starts 67 km inside the B ring's outer radius.  The window starts 57 km
    inside it, and the side ringlet runs out to an edge 3 km past it.  The B ring's
    pixels from the frame's edge to the side ringlet's outer edge, less the margin at each
    end, are 64 columns of 94 rows.  They give the real frame's factor of 0.8.
    """
    start = SATURN_RING_REGIONS['B'][1] - 67.0
    model = _ring_frame(60.0)
    real = 0.5 * model
    real[:, :70] = 0.8 * model[:, :70]
    side = SideRinglet(
        region='B', entry=_side_entry({'a_km': start + 10.0}, {'a_km': start + 70.0})
    )
    result = _measure(
        monkeypatch,
        with_rings=model,
        real=real,
        radius_start_km=start,
        windows=[(start + 10.0, start + 75.0)],
        sides=[side],
    )
    assert result.factors['B'] == pytest.approx(0.8, rel=1e-6)
    assert result.pixels['B'] == 64 * 94


def _side_entry(orbit: dict[str, Any], outer_orbit: dict[str, Any]) -> dict[str, Any]:
    """A side ringlet's scene entry between two orbits."""
    return {
        'kind': 'ringlet',
        'name': 'GAP-INNER',
        'navigable': False,
        'tau': 0.5,
        'orbit': orbit,
        'outer_orbit': outer_orbit,
    }


def test_a_side_ringlet_reaches_its_inclined_edge_where_the_view_shows_it() -> None:
    """An edge 5.5 km above the ring plane, seen 45 degrees above the plane, is drawn 5.5 km
    farther out, and the side ringlet's pixels reach it there.

    Each column lies 1 km farther out than the one before, and every pixel lies 90 degrees
    from the edge's ascending node.  The ringlet runs from 10 km past the first column's
    radius to the edge 70 km past it, plus the shift, so its pixels are the 66 columns
    from 10 to 75.
    """
    start = SATURN_RING_REGIONS['B'][1] - 67.0
    radius = np.broadcast_to(start + np.arange(100, dtype=np.float64), (4, 100))
    longitude = np.full(radius.shape, 0.5 * np.pi)
    tilt = {'m': 1, 'amp_km': 5.5, 'node_deg': 0.0, 'pattern_speed_deg_per_day': 0.0}
    side = SideRinglet(
        region='B',
        entry=_side_entry(
            {'a_km': start + 10.0}, {'a_km': start + 70.0, 'inclination_modes': [tilt]}
        ),
    )
    drawn = _side_ringlet_pixels(
        radius,
        longitude,
        side,
        height_shift=RingProjection(45.0, 0.0, distance=1.0e12).height_shift(),
        epoch=0.0,
        time=0.0,
    )
    assert np.flatnonzero(drawn[0]).tolist() == list(range(10, 76))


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
    result = _measure(monkeypatch, with_rings=true_model, real=real, real_clip_dn=50.0)
    assert result.factors['C'] == pytest.approx(0.5, rel=1e-6)


def test_a_plateau_clipped_in_the_raw_product_is_left_out(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pixels clipped in the raw product leave the fit, though they lie below the model's
    and the frame's saturation levels."""
    true_model = _ring_frame(60.0)
    true_model[:, :50] = 400.0
    real = np.minimum(0.5 * true_model, 150.0)
    result = _measure(monkeypatch, with_rings=true_model, real=real, clipped=real >= 150.0)
    assert result.factors['C'] == pytest.approx(0.5, rel=1e-6)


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


def test_the_radii_of_a_ring_left_out_of_the_model_are_not_read_as_sky(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The F ring, left out of the model, lights 30 columns beside the A ring at 10 DN.
    The background comes from the 17 columns beyond the F ring's outer limit and the
    3-pixel margin, at 0 DN, and the A ring's factor is the real frame's 0.5."""
    model = np.zeros((100, 100))
    model[:, :50] = 60.0
    real = 0.5 * model
    real[:, 50:80] = 10.0
    sky_radius = np.full(100, _BEYOND_F_RING_KM)
    sky_radius[50:80] = 140000.0
    result = _measure(
        monkeypatch,
        with_rings=model,
        real=real,
        radius_start_km=SATURN_RING_REGIONS['A'][1] - 600.0,
        sky_radius_km=sky_radius,
    )
    assert result.factors['A'] == pytest.approx(0.5, rel=1e-6)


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


def test_the_sky_scene_has_no_body_and_no_ring_system() -> None:
    """The blank-sky drawing keeps the camera and leaves out every body and the ring system."""
    scene = {'bodies': [{'name': 'SATURN'}], 'ring_system': {'planet': 'SATURN'}, 'stars': [1]}
    sky = _sky_scene(scene, 2.5e8)
    assert 'bodies' not in sky
    assert 'ring_system' not in sky
    assert sky['stars'] == []


def test_the_models_leave_out_the_stars_and_every_artifact_but_the_optics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each drawing leaves out the twin's stars, its faint-star sky, and every artifact
    but the camera's optics, and takes the ring catalog's epoch."""
    models: list[dict[str, Any]] = []
    scene = {
        'ring_system': {'planet': 'SATURN'},
        'stars': [{'name': 'x'}],
        'sky_counts': {'fit': 1},
        'artifacts': {'instrument_defaults': True},
        'ring_epoch': 0.0,
    }
    _measure(
        monkeypatch,
        with_rings=_ring_frame(40.0),
        real=_ring_frame(20.0),
        models=models,
        scene=scene,
    )
    assert all(model['stars'] == [] for model in models)
    assert all('sky_counts' not in model for model in models)
    assert all(model['artifacts'] == {'instrument_defaults': ['optics']} for model in models)
    assert all(model['ring_epoch'] == 1.0 for model in models)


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


def test_an_unmeasured_region_stands_in_at_the_median_of_the_measured_factors() -> None:
    """With C, CD, and A measured at 0.2, 0.6, and 0.9, the B ring takes 0.6."""
    factors = stand_in_factors({'C': 0.2, 'CD': 0.6, 'A': 0.9})
    assert factors == {'C': 0.2, 'B': 0.6, 'CD': 0.6, 'A': 0.9}


def test_every_region_stands_in_at_a_factor_of_1_when_none_is_measured() -> None:
    """When no region is measured, every region keeps its packaged albedo."""
    assert stand_in_factors({}) == dict.fromkeys(SATURN_RING_REGIONS, 1.0)


def test_a_stood_in_region_is_noted_with_its_reason_and_its_factor() -> None:
    """The note gives the fit's reason, the factor drawn, and the rule."""
    brightness = RingBrightness(
        factors={'B': 0.4}, reasons={'CD': 'it has 3 clean pixels'}, pixels={'B': 900}
    )
    notes = stand_in_notes(brightness, stand_in_factors(brightness.factors))
    assert notes == [
        'ring region CD is not measured (it has 3 clean pixels), and it is drawn at 0.4000 '
        'times its packaged albedo, the median of the factors measured on the frame'
    ]


def test_a_frame_without_a_measured_region_notes_the_packaged_albedo() -> None:
    """A region drawn at a factor of 1 is noted as drawn at its packaged albedo."""
    brightness = RingBrightness(factors={}, reasons={'A': 'it has 0 clean pixels'}, pixels={})
    notes = stand_in_notes(brightness, stand_in_factors({}))
    assert notes == [
        'ring region A is not measured (it has 0 clean pixels), and it is drawn at its '
        'packaged albedo, since no region of the frame is measured'
    ]
