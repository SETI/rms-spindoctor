"""The shared Henyey-Greenstein phase function the rings and the haze both call.

The function takes the phase angle in radians, is 1 at every phase for an
isotropic scatterer, peaks at opposition for a backscatterer and toward phase pi
for a forward scatterer, and holds its denominator at a caller's floor.
"""

import math
from dataclasses import replace
from functools import lru_cache
from typing import Any

import numpy as np
import pytest

from spindoctor.sim.scene.idealized import IdealizedBody, SceneSun
from spindoctor.sim.shared.lighting import (
    FramePlace,
    body_light,
    camera_frame_light,
    henyey_greenstein_phase,
    illumination_vector,
    irradiance_table,
    planet_light,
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
    assert body_light(40.0, 35.0, offset_v_px=300.0, offset_u_px=-200.0) == (40.0, 35.0)


def test_body_light_off_axis_changes_the_phase_angle() -> None:
    """A body 0.1 rad off the boresight, with the Sun lighting it from the side, gains phase."""
    # A pixel spans 1e-3 rad; the body is 100 px along +v, so it is 0.1 rad down the frame.
    # With the Sun in the +v direction (illumination 180, phase 90) the Sun-observer
    # angle seen from the body is 90 deg plus the tilt of the observer line.
    _illumination, phase = body_light(180.0, 90.0, offset_v_px=100.0, rad_per_px=1e-3)
    assert phase == pytest.approx(90.0 + math.degrees(math.atan(0.1)), abs=1e-9)


def test_body_light_off_axis_front_sun_gains_the_tilt_as_phase() -> None:
    """A Sun behind the observer lights an off-axis body at the angle of its tilt."""
    illumination, phase = body_light(0.0, 0.0, offset_v_px=100.0, offset_u_px=50.0, rad_per_px=1e-3)
    assert phase == pytest.approx(math.degrees(math.atan(math.hypot(0.1, 0.05))), abs=1e-9)
    assert illumination == pytest.approx(math.degrees(math.atan2(50.0, -100.0)))


def _moon(**keys: float) -> IdealizedBody:
    """A moon 100 px below the center of a 200 px frame, unless a key moves it."""
    entry: dict[str, Any] = {
        'name': 'MOON',
        'center_v': 200.0,
        'center_u': 100.0,
        'semi_a_km': 5.0,
        'semi_b_km': 5.0,
    }
    entry.update(keys)
    return IdealizedBody(**entry)


def test_light_angles_give_the_sun_at_zero_angular_scale() -> None:
    """A frame angular scale of zero lights the body by the Sun's angles as they are."""
    sun = SceneSun(illumination_angle=70.0, phase_angle=50.0)
    assert _moon().light_angles(sun, (200, 200), 0.0) == (70.0, 50.0)


def test_light_angles_follow_the_bodys_position() -> None:
    """A nonzero frame angular scale puts the body at its angular offset from the center."""
    sun = SceneSun(illumination_angle=180.0, phase_angle=90.0)
    near = _moon(center_v=100.0).light_angles(sun, (200, 200), 1.0e-3)
    off = _moon().light_angles(sun, (200, 200), 1.0e-3)
    assert off[1] == pytest.approx(90.0 + math.degrees(math.atan(0.1)))
    assert near[1] == 90.0


def test_light_angles_without_a_sun_is_front_lit() -> None:
    """A scene with no Sun block lights a body from behind the observer."""
    assert _moon().light_angles(None, (200, 200), 0.0) == (0.0, 0.0)


def test_camera_frame_light_undoes_the_body_light_turn() -> None:
    """The camera-frame direction is the Sun's own direction for any body position."""
    offsets = {'offset_v_px': 100.0, 'offset_u_px': -60.0, 'rad_per_px': 1e-3}
    illumination, phase = body_light(40.0, 35.0, **offsets)
    expected = illumination_vector(
        illumination_angle=math.radians(40.0), phase_angle=math.radians(35.0)
    )
    assert camera_frame_light(illumination, phase, **offsets) == pytest.approx(expected, abs=1e-12)


def test_camera_frame_light_on_the_boresight_is_the_light() -> None:
    """A body with no angular offset keeps its light direction."""
    expected = illumination_vector(
        illumination_angle=math.radians(40.0), phase_angle=math.radians(35.0)
    )
    result = camera_frame_light(40.0, 35.0, offset_v_px=0.0, offset_u_px=0.0, rad_per_px=1e-3)
    assert result == pytest.approx(expected, abs=1e-12)


def _sphere_view_factor(psi: float, angular_radius: float) -> float:
    """The closed-form view factor of a sphere from an element tilted ``psi`` from it.

    While the whole sphere lies above the element's horizon it is ``sin(theta)**2
    cos(psi)``; while the horizon cuts the sphere it is the closed form of the
    configuration factor between a tilted planar element and a sphere.
    """
    sin_theta, cos_theta = math.sin(angular_radius), math.cos(angular_radius)
    cos_psi, sin_psi = math.cos(psi), math.sin(psi)
    if cos_psi >= sin_theta:
        return sin_theta**2 * cos_psi
    if cos_psi <= -sin_theta:
        return 0.0
    x = cos_theta / sin_theta
    y = -x * cos_psi / sin_psi
    root = math.sqrt(1.0 - y * y)
    return (
        sin_theta**2 * (cos_psi * math.acos(y) - x * sin_psi * root) + math.atan(sin_psi * root / x)
    ) / math.pi


@lru_cache(maxsize=2)
def _uniform_sphere_table(angular_radius: float) -> Any:
    """The irradiance table of a sphere of unit radiance about +z, sampled in rings."""
    count = 60
    ring = (np.arange(count) + 0.5) * (angular_radius / count)
    azimuth = (np.arange(4 * count) + 0.5) * (2.0 * math.pi / (4 * count))
    off, around = (grid.ravel() for grid in np.meshgrid(ring, azimuth, indexing='ij'))
    directions = np.stack(
        [np.sin(off) * np.cos(around), np.sin(off) * np.sin(around), np.cos(off)], axis=1
    )
    solid_angle = np.sin(off) * (angular_radius / count) * (2.0 * math.pi / (4 * count))
    return irradiance_table(
        directions, solid_angle / math.pi, center=(0.0, 0.0, 1.0), psi_count=91, phi_count=180
    )


@pytest.mark.parametrize('psi_deg', [0.0, 60.0, 80.0, 90.0, 100.0])
def test_irradiance_table_of_a_uniform_sphere_is_its_view_factor(psi_deg: float) -> None:
    """A uniformly bright sphere of 19 degrees, Saturn from Mimas, lights a tilted element
    by the closed-form view factor, horizon cut included."""
    angular_radius = math.radians(19.0)
    table, largest = _uniform_sphere_table(angular_radius)
    psi = math.radians(psi_deg)
    value = table.cosines(
        np.array([math.sin(psi) * 0.6]), np.array([math.sin(psi) * 0.8]), np.array([math.cos(psi)])
    )
    assert largest * float(value[0]) == pytest.approx(
        _sphere_view_factor(psi, angular_radius), abs=2e-5
    )


def _tilted_normal(psi: float, *, length: float = 1.0) -> tuple[np.ndarray, ...]:
    """A normal tilted ``psi`` from +z, of the given length."""
    return (
        np.array([length * math.sin(psi) * 0.6]),
        np.array([length * math.sin(psi) * 0.8]),
        np.array([length * math.cos(psi)]),
    )


def test_an_irradiance_table_is_dark_just_past_the_horizons_reach() -> None:
    """An element whose horizon the light has just set below takes no light, though the
    table's next row lies 2 degrees farther."""
    table, _ = _uniform_sphere_table(math.radians(19.0))
    psi = 0.5 * math.pi + table.reach + math.radians(0.25)
    assert float(table.cosines(*_tilted_normal(psi))[0]) == 0.0


def test_a_normals_length_scales_its_irradiance() -> None:
    """A relief normal left shorter than unit length, with the horizon cutting the light,
    takes its direction's value scaled by its length, as a point source's cosine is."""
    table, _ = _uniform_sphere_table(math.radians(19.0))
    psi = math.radians(100.0)
    unit = float(table.cosines(*_tilted_normal(psi))[0])
    assert float(table.cosines(*_tilted_normal(psi, length=0.9))[0]) == pytest.approx(
        0.9 * unit, rel=1e-12
    )


def test_a_turned_irradiance_table_follows_the_light() -> None:
    """The table turned into a body's frame and by the roll centers on the light there."""
    table, _ = _uniform_sphere_table(math.radians(10.0))
    sun = np.array(
        illumination_vector(illumination_angle=math.radians(40.0), phase_angle=math.radians(35.0))
    )
    lit = replace(table, center=(float(sun[0]), float(sun[1]), float(sun[2])))
    offsets = {'offset_v_px': 100.0, 'offset_u_px': -60.0, 'rad_per_px': 1e-3}
    illumination, phase = body_light(40.0, 35.0, **offsets)
    expected = illumination_vector(
        illumination_angle=math.radians(illumination - 30.0), phase_angle=math.radians(phase)
    )
    assert lit.turned(**offsets, roll_deg=30.0).center == pytest.approx(expected, abs=1e-12)


def test_irradiance_tables_of_the_same_light_are_one_cache_key() -> None:
    """Two tables built alike from one light are equal and hash alike, so a body drawn in
    that light twice reuses its cached drawing."""
    table, _ = _uniform_sphere_table(math.radians(10.0))
    copy = replace(table, values=table.values.copy())
    assert copy == table
    assert hash(copy) == hash(table)


def test_irradiance_tables_of_different_lights_differ() -> None:
    """A table of another light is a different cache key."""
    table, _ = _uniform_sphere_table(math.radians(10.0))
    assert replace(table, values=table.values * 0.5) != table


def test_planet_light_to_the_right_of_a_boresight_body() -> None:
    """A planet to the right of a boresight body, at its range, lights it from +u."""
    light = planet_light(
        0.0,
        0.0,
        body=FramePlace(0.0, 0.0, 1.0e6),
        planet=FramePlace(0.0, 1.0e5, 1.0e6),
        planet_radius_km=1.0e4,
        rad_per_px=1.0e-6,
    )
    assert light.illumination_angle == pytest.approx(90.0)


def test_planet_light_inside_the_planet_is_refused() -> None:
    """A body whose center lies inside the planet has no planetshine."""
    with pytest.raises(ValueError, match='lies inside the planet'):
        planet_light(
            0.0,
            0.0,
            body=FramePlace(0.0, 0.0, 1.0e6),
            planet=FramePlace(0.0, 0.0, 1.01e6),
            planet_radius_km=1.0e5,
            rad_per_px=1.0e-6,
        )
