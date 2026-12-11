"""The shared Henyey-Greenstein phase function the rings and the haze both call.

The function takes the phase angle in radians, is 1 at every phase for an
isotropic scatterer, peaks at opposition for a backscatterer and toward phase pi
for a forward scatterer, and holds its denominator at a caller's floor.
"""

import math
from typing import Any

import pytest

from spindoctor.sim.scene.idealized import IdealizedBody, SceneSun
from spindoctor.sim.shared.lighting import (
    BodyLight,
    body_light,
    camera_frame_light,
    henyey_greenstein_phase,
    illumination_vector,
)


def test_henyey_greenstein_backscatter_peak() -> None:
    """P(g, phase) at opposition matches (1 - g^2)/(1 + g)^3 for g < 0."""
    g = -0.3
    assert henyey_greenstein_phase(g, 0.0) == pytest.approx((1 - g * g) / (1 + g) ** 3)


def test_henyey_greenstein_forward_scatter() -> None:
    """A dusty positive g brightens strongly toward phase pi."""
    assert henyey_greenstein_phase(0.6, math.pi) > 10.0 * henyey_greenstein_phase(0.6, 0.0)


def test_henyey_greenstein_is_unity_when_isotropic() -> None:
    """The phase function is 1 at every phase when g = 0."""
    assert henyey_greenstein_phase(0.0, math.radians(75.0)) == pytest.approx(1.0)


def test_henyey_greenstein_takes_radians() -> None:
    """At phase pi/2 radians cos(phase) is 0, so P is (1 - g^2)/(1 + g^2)^1.5."""
    g = 0.5
    expected = (1 - g * g) / (1 + g * g) ** 1.5
    assert henyey_greenstein_phase(g, math.pi / 2) == pytest.approx(expected, rel=1e-12)


def test_henyey_greenstein_denominator_floor_caps_the_value() -> None:
    """Near g = 1 at phase pi the denominator (1 - g)^3 sits below the floor."""
    g = 0.99999
    floor = 1e-12
    expected = (1 - g * g) / floor
    assert henyey_greenstein_phase(g, math.pi, denominator_floor=floor) == pytest.approx(expected)


def test_body_light_on_the_boresight_is_the_sun() -> None:
    """A body with no angular scale takes the Sun's angles unchanged."""
    light = body_light(40.0, 35.0, offset_v_px=300.0, offset_u_px=-200.0)
    assert light.illumination_angle_deg == 40.0
    assert light.phase_angle_deg == 35.0


def test_body_light_off_axis_changes_the_phase_angle() -> None:
    """A body 0.1 rad off the boresight, with the Sun lighting it from the side, gains phase."""
    # A pixel spans 1e-3 rad; the body is 100 px along +v, so it is 0.1 rad down the frame.
    # With the Sun in the +v direction (illumination 180, phase 90) the Sun-observer
    # angle seen from the body is 90 deg plus the tilt of the observer line.
    light = body_light(180.0, 90.0, offset_v_px=100.0, rad_per_px=1e-3)
    assert light.phase_angle_deg == pytest.approx(90.0 + math.degrees(math.atan(0.1)), abs=1e-9)


def test_body_light_off_axis_front_sun_gains_the_tilt_as_phase() -> None:
    """A Sun behind the observer lights an off-axis body at the angle of its tilt."""
    light = body_light(0.0, 0.0, offset_v_px=100.0, offset_u_px=50.0, rad_per_px=1e-3)
    assert light.phase_angle_deg == pytest.approx(
        math.degrees(math.atan(math.hypot(0.1, 0.05))), abs=1e-9
    )
    assert light.illumination_angle_deg == pytest.approx(math.degrees(math.atan2(50.0, -100.0)))


def _moon(**keys: float) -> IdealizedBody:
    """A moon 100 px below the center of a 200 px frame, unless a key moves it."""
    entry: dict[str, Any] = {
        'name': 'MOON',
        'center_v': 200.0,
        'center_u': 100.0,
        'semi_a_px': 5.0,
        'semi_b_px': 5.0,
    }
    entry.update(keys)
    return IdealizedBody(**entry)


def test_body_light_method_gives_the_sun_to_a_body_without_a_scale() -> None:
    """A body that leaves its physical scale unset is lit by the Sun's angles as they are."""
    light = _moon().light(SceneSun(illumination_angle=70.0, phase_angle=50.0), (200, 200))
    assert light.phase_angle_deg == 50.0


def test_body_light_method_follows_the_bodys_position() -> None:
    """A body with a range and a scale stands at its angular offset from the center."""
    sun = SceneSun(illumination_angle=180.0, phase_angle=90.0)
    near_center = _moon(range_km=1.0e5, km_per_pixel=100.0, center_v=100.0).light(sun, (200, 200))
    off_center = _moon(range_km=1.0e5, km_per_pixel=100.0).light(sun, (200, 200))
    assert off_center.phase_angle_deg == pytest.approx(90.0 + math.degrees(math.atan(0.1)))
    assert near_center.phase_angle_deg == 90.0


def test_body_light_method_without_a_sun_is_front_lit() -> None:
    """A scene with no Sun block lights a body from behind the observer."""
    assert _moon().light(None, (200, 200)).phase_angle_deg == 0.0


@pytest.mark.parametrize(
    ('keys', 'expected'),
    [
        ({'illumination_angle': 30.0}, BodyLight(30.0, 0.0)),
        ({'phase_angle': 40.0}, BodyLight(0.0, 40.0)),
        ({'illumination_angle': 30.0, 'phase_angle': 40.0}, BodyLight(30.0, 40.0)),
        ({'illumination_angle': 0.0, 'phase_angle': 0.0}, BodyLight(0.0, 0.0)),
    ],
)
def test_body_light_method_keeps_the_stated_angles(
    keys: dict[str, float], expected: BodyLight
) -> None:
    """A body that states either angle keeps it and takes 0 for the other, not the Sun's."""
    sun = SceneSun(illumination_angle=70.0, phase_angle=50.0)
    assert _moon(**keys).light(sun, (200, 200)) == expected


def test_camera_frame_light_undoes_the_body_light_turn() -> None:
    """The camera-frame direction is the Sun's own direction for any body position."""
    offsets = {'offset_v_px': 100.0, 'offset_u_px': -60.0, 'rad_per_px': 1e-3}
    light = body_light(40.0, 35.0, **offsets)
    expected = illumination_vector(
        illumination_angle=math.radians(40.0), phase_angle=math.radians(35.0)
    )
    assert camera_frame_light(light, **offsets) == pytest.approx(expected, abs=1e-12)


def test_camera_frame_light_on_the_boresight_is_the_light() -> None:
    """A body with no angular offset keeps its light direction."""
    expected = illumination_vector(
        illumination_angle=math.radians(40.0), phase_angle=math.radians(35.0)
    )
    light = BodyLight(40.0, 35.0)
    result = camera_frame_light(light, offset_v_px=0.0, offset_u_px=0.0, rad_per_px=1e-3)
    assert result == pytest.approx(expected, abs=1e-12)
