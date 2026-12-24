"""Unit tests for Titan's haze as a function of wavelength and its resolution."""

import math
from typing import Any

import numpy as np
import pytest
from tests.spindoctor.sim.scenes import apparent_body, disc_body, frame_scene, stage_frame

from spindoctor.sim.instruments.passbands import Passband
from spindoctor.sim.render.bodies import atmosphere
from spindoctor.sim.render.bodies import render as body_render
from spindoctor.sim.render.bodies.titan_haze import (
    TITAN_MEAN_RADIUS_KM,
    effective_titan_haze,
    resolve_model_atmosphere,
    tangent_depth_at_reference,
)
from spindoctor.sim.render.bodies.titan_haze_table import TITAN_HAZE_ROWS
from spindoctor.sim.render.driver import render_scene
from spindoctor.sim.render.radiance import compose
from spindoctor.sim.render.roll import scene_pointing
from spindoctor.sim.scene.declare import set_mapping
from spindoctor.sim.scene.rules_body import TITAN_HAZE_SPAN_NM
from spindoctor.sim.scene.truth_atmosphere import HAZE_MODEL_KEYS
from spindoctor.sim.scene.truth_body import Body
from spindoctor.sim.scene.validate import parse_body
from spindoctor.sim.shared.body_view import BodyView


def _passband(wavelengths: list[float], weights: list[float]) -> Passband:
    """A passband of the given bins, its weights normalized."""
    weight = np.array(weights, dtype=np.float64)
    return Passband(
        filter_name='TEST',
        wavelength_nm=np.array(wavelengths, dtype=np.float64),
        weight=weight / weight.sum(),
    )


def _titan_params(**extra: Any) -> dict[str, Any]:
    """The scene entry of a spherical body of radius 85 px that takes Titan's haze."""
    return {
        'name': 'HAZEMOON',
        'range_km': 1.0,
        'semi_a_km': 85.0,
        'semi_b_km': 85.0,
        'semi_c_km': 85.0,
        'atmosphere': {'haze_model': 'titan'},
        **extra,
    }


def _titan_body(**extra: Any) -> Body:
    """A spherical body of radius 85 px that takes Titan's haze by name."""
    return parse_body(_titan_params(**extra))


def _resolve(
    body: Body,
    *,
    instrument: str | None,
    filter_name: str | None,
    km_per_pixel: float | None = None,
) -> Body:
    """Resolve a haze body at a stated scale, or at Titan's mean radius over its semi-axes."""
    if km_per_pixel is None:
        axes = body.semi_axes_km()
        km_per_pixel = TITAN_MEAN_RADIUS_KM / (sum(axes) / len(axes))
    return resolve_model_atmosphere(
        body, instrument=instrument, filter_name=filter_name, km_per_pixel=km_per_pixel
    )


def _scale_height(body: Body) -> float | None:
    """The scale height of a body's atmosphere block."""
    assert body.atmosphere is not None
    return body.atmosphere.scale_height_px


def test_the_tangent_depth_at_650_nm_follows_the_disr_power_law() -> None:
    """At 650 nm the haze's tangent optical depth at 140 km is 14.3.

    The optical depth above 80 km, 1.012e7 * 650**-2.339 = 2.66, falls with a 65 km
    scale height to 140 km and is integrated along a tangent path through a 45 km
    scale height.
    """
    depth = float(tangent_depth_at_reference(np.array([650.0]))[0])
    expected = (
        1.012e7
        * 650.0**-2.339
        / 65.0
        * math.exp(-60.0 / 65.0)
        * math.sqrt(2.0 * math.pi * (2575.0 + 140.0) * 45.0)
    )
    assert depth == pytest.approx(expected, rel=1e-12)


def test_a_one_bin_passband_takes_the_table_row() -> None:
    """A passband at one tabulated wavelength takes that row's phase function and albedo."""
    wavelength, g, g2, fraction, albedo = TITAN_HAZE_ROWS[2]
    haze = effective_titan_haze(_passband([wavelength], [1.0]))
    assert (haze.g, haze.g2, haze.g2_fraction, haze.albedo) == pytest.approx(
        (g, g2, fraction, albedo), rel=1e-12
    )


def test_the_optical_depth_averages_in_its_logarithm() -> None:
    """Over two equally weighted bins the optical depth is their geometric mean."""
    depths = tangent_depth_at_reference(np.array([500.0, 800.0]))
    haze = effective_titan_haze(_passband([500.0, 800.0], [1.0, 1.0]))
    assert haze.tangent_depth == pytest.approx(math.sqrt(depths[0] * depths[1]), rel=1e-12)


def test_the_table_spans_the_wavelengths_validation_covers() -> None:
    """The haze table runs over the span the scene validation takes as modeled."""
    assert (TITAN_HAZE_ROWS[0][0], TITAN_HAZE_ROWS[-1][0]) == TITAN_HAZE_SPAN_NM


def test_a_body_without_a_model_is_returned_unchanged() -> None:
    """A body whose atmosphere states its own keys comes back as the same body."""
    body = parse_body(
        {
            'name': 'MOON',
            'range_km': 1.0,
            'semi_a_km': 10.0,
            'semi_b_km': 10.0,
            'atmosphere': {'scale_height_px': 4.0, 'tau_ref': 1.0},
        }
    )
    assert _resolve(body, instrument='coiss_nac', filter_name=None) is body


def test_a_titan_body_stands_for_titan_at_its_own_size() -> None:
    """Without km_per_pixel the 85 px radius stands for 2575 km, so 45 km is 1.49 px."""
    resolved = _resolve(_titan_body(), instrument='coiss_nac', filter_name=None)
    expected = 45.0 * 85.0 / TITAN_MEAN_RADIUS_KM
    assert _scale_height(resolved) == pytest.approx(expected, rel=1e-12)


def test_an_omitted_axis_scales_the_haze_as_its_stated_default_does() -> None:
    """Leaving out semi-axis c gives the haze the scale of stating c as min(a, b)."""
    omitted_params = _titan_params(semi_a_km=100.0, semi_b_km=50.0)
    del omitted_params['semi_c_km']
    omitted = parse_body(omitted_params)
    stated = _titan_body(semi_a_km=100.0, semi_b_km=50.0, semi_c_km=50.0)
    resolved_omitted = _resolve(omitted, instrument='coiss_nac', filter_name=None)
    resolved_stated = _resolve(stated, instrument='coiss_nac', filter_name=None)
    assert _scale_height(resolved_omitted) == pytest.approx(
        _scale_height(resolved_stated), rel=1e-12
    )


def test_a_titan_body_uses_its_stated_scale() -> None:
    """A stated km per pixel sets the reference altitude in pixels."""
    body = _titan_body()
    resolved = _resolve(body, instrument='coiss_nac', filter_name=None, km_per_pixel=20.0)
    assert resolved.atmosphere is not None
    assert resolved.atmosphere.ref_altitude_px == pytest.approx(140.0 / 20.0, rel=1e-12)


def test_the_haze_limb_sits_higher_in_the_blue() -> None:
    """A blue filter sees a thicker haze than a red one, so its tangent depth is larger."""
    blue = _resolve(_titan_body(), instrument='coiss_wac', filter_name='CL1+BL1')
    red = _resolve(_titan_body(), instrument='coiss_wac', filter_name='CL1+RED')
    assert blue.atmosphere is not None
    assert red.atmosphere is not None
    assert blue.atmosphere.tau_ref is not None
    assert red.atmosphere.tau_ref is not None
    assert blue.atmosphere.tau_ref > 2.0 * red.atmosphere.tau_ref


def test_the_recorded_haze_has_the_column_keys_and_no_model_name() -> None:
    """A body that took Titan's haze by name is recorded with the column's seven keys."""
    resolved = _resolve(_titan_body(), instrument='coiss_nac', filter_name=None)
    recorded = set_mapping(resolved)['atmosphere']
    assert 'haze_model' not in recorded
    assert set(recorded) == set(HAZE_MODEL_KEYS)


def _haze_scene(*, titan: bool, **keys: Any) -> dict[str, Any]:
    """A frame with a body of radius 85 px.  The body takes Titan's haze when ``titan`` is set."""
    body = {
        'name': 'B',
        'center_v': 200.0,
        'center_u': 200.0,
        **apparent_body(85.0, range_km=1.0e6, instrument='coiss_wac', sky_pixel_scale_arcsec=2.29),
    }
    if titan:
        body['atmosphere'] = {'haze_model': 'titan'}
    return frame_scene(
        instrument='coiss_wac',
        size=400,
        detector={'sky_pixel_scale_arcsec': 2.29},
        bodies=[body],
        **keys,
    )


def _placed_view(scene: dict[str, Any]) -> Any:
    """The view that the renderer draws the scene's one body through."""
    frame = stage_frame(scene)
    return compose._place_bodies(frame, scene_pointing(frame.scene, frame.grid))[0].body.view


def test_auto_counts_titans_haze_in_the_reach_of_the_body() -> None:
    """The haze that Titan's model adds to a body takes the body past the auto cutoff."""
    assert _placed_view(_haze_scene(titan=False)) is None
    assert _placed_view(_haze_scene(titan=True)) is not None


def test_titans_haze_is_drawn_through_the_bodys_view(monkeypatch: pytest.MonkeyPatch) -> None:
    """The haze of a body in perspective receives the body's own view.

    The renderer's haze call is wrapped to record the view it is given.  A body that
    the scene draws in perspective hands its pinhole view to the haze.  One drawn
    orthographically hands it none.
    """
    seen: list[BodyView | None] = []
    real = atmosphere.apply_atmosphere

    def recording(*args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs['view'])
        return real(*args, **kwargs)

    monkeypatch.setattr(body_render, 'apply_atmosphere', recording)
    near = {'sky_pixel_scale_arcsec': 500.0}
    for projection in ('perspective', 'orthographic'):
        body = disc_body(120.0, 60.0, 30.0, range_km=1.0e6)
        body['atmosphere'] = {'haze_model': 'titan'}
        scene = frame_scene(
            bodies=[body],
            camera_projection=projection,
            instrument='coiss_wac',
            size=160,
            detector=near,
        )
        render_scene(scene, source='test')
    assert isinstance(seen[0], BodyView)
    assert seen[-1] is None
