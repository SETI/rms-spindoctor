"""Planetshine: the sunlight reflected by a scene's planet onto the other bodies.

The scenes here hold a moon at the frame center, lit from behind by the Sun so that its
visible face is night but for a thin crescent at the top, and a planet far outside the
frame to its right.  The planet and the moon are white Lambert spheres.  The light taken
by the moon's night side is checked against the planet's sunlit face integrated over the
planet's surface, point by point.

The planet's sampling is checked against two closed forms: the irradiance of a Lambert
sphere at full phase seen from a finite distance, and the share of that irradiance removed
by an opaque ring plane, seen from far away.
"""

import math
import re
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from scipy import integrate
from tests.spindoctor.sim.scenes import disc_body, frame_scene, stage_frame

from spindoctor.sim.instruments.resolvers import resolve_frame_rad_per_px
from spindoctor.sim.render.bodies.planetshine import PlanetSpheroid, _planet_axes, planet_sky
from spindoctor.sim.render.radiance.compose import _ring_planet_twist_deg, compose_scene_radiance
from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.validate import parse_scene, validate_sim_params
from spindoctor.sim.shared.body_view import BodyView
from spindoctor.sim.shared.lighting import irradiance_table
from spindoctor.sim.shared.ring_projection import RingProjection, ring_view_twist_deg

_SIZE = 64
_CENTER = 32.0
_MOON_RADIUS_PX = 20.0
_RANGE_KM = 1.0e6
# The planet stands 30000 px to the right of the moon at the moon's range, about 0.18 rad
# off the boresight, and has a radius of 60000 km.
_PLANET_OFFSET_PX = 30000.0
_PLANET_RADIUS_KM = 60000.0
_SUN = {'illumination_angle': 0.0, 'phase_angle': 170.0}
# A night-side pixel on the planet's side, 8.5 px from the center along u, and one on the
# far side, 16.5 px from it, whose horizon lies about 31 degrees above the planet's
# nearest limb.  Both lie on the row through the center.
_NEAR_PIXEL = (32, 40)
_FAR_PIXEL = (32, 15)


def _moon(**keys: Any) -> dict[str, Any]:
    """The moon at the frame center: a white sphere, shaded by the Lambert law by default."""
    return disc_body(
        _CENTER,
        _CENTER,
        _MOON_RADIUS_PX,
        name='MOON',
        range_km=_RANGE_KM,
        normal_albedo=1.0,
        **keys,
    )


def _planet() -> dict[str, Any]:
    """The planet outside the frame: a white Lambert sphere."""
    return {
        'name': 'PLANET',
        'center_v': _CENTER,
        'center_u': _CENTER + _PLANET_OFFSET_PX,
        'range_km': _RANGE_KM,
        'semi_a_km': _PLANET_RADIUS_KM,
        'semi_b_km': _PLANET_RADIUS_KM,
        'semi_c_km': _PLANET_RADIUS_KM,
        'photometric_law': 'lambert',
        'normal_albedo': 1.0,
        'navigable': False,
    }


def _signal(moon: dict[str, Any], **blocks: Any) -> np.ndarray:
    """The radiance of a noiseless frame holding the moon and the planet."""
    return _signal_with([moon, _planet()], **blocks)


def _signal_with(bodies: list[dict[str, Any]], **blocks: Any) -> np.ndarray:
    """The radiance of a noiseless frame holding the bodies."""
    scene = validate_sim_params(
        frame_scene(size=_SIZE, seed=3, exposure_sec=1.0, bodies=bodies, sun=_SUN, **blocks)
    )
    frame = stage_frame(scene)
    compose_scene_radiance(frame)
    return np.asarray(frame.signal)


def _expected_near_pixel() -> float:
    """The planetshine at the near pixel's center, integrated over the planet's surface.

    The planet's surface is divided into cells of equal latitude and longitude steps.  A
    cell that faces both the Sun and the moon has the I/F of the Lambert law, ``mu0``, and
    adds ``I/F cos(e) cos(n) dA / (pi s**2)`` to the irradiance, ``e`` its emission angle
    toward the moon, ``n`` the angle at the moon between the surface normal and the cell,
    and ``s`` the cell's distance.  The moon's white Lambert surface reflects that
    irradiance as its I/F.
    """
    rad_per_px = resolve_frame_rad_per_px('coiss_nac', 1)
    # Camera-frame positions in (v, u, z) with z toward the camera.
    line = np.array([0.0, _PLANET_OFFSET_PX * rad_per_px, -1.0])
    planet = line / np.linalg.norm(line) * _RANGE_KM
    moon = np.array([0.0, 0.0, -_RANGE_KM])
    phase = math.radians(_SUN['phase_angle'])
    sun = np.array([-math.sin(phase), 0.0, math.cos(phase)])
    dv = (_NEAR_PIXEL[0] + 0.5 - _CENTER) / _MOON_RADIUS_PX
    du = (_NEAR_PIXEL[1] + 0.5 - _CENTER) / _MOON_RADIUS_PX
    normal = np.array([dv, du, math.sqrt(1.0 - dv * dv - du * du)])
    count = 300
    latitude = (np.arange(count) + 0.5) * (math.pi / count) - 0.5 * math.pi
    longitude = (np.arange(2 * count) + 0.5) * (math.pi / count)
    lat, lon = np.meshgrid(latitude, longitude, indexing='ij')
    outward = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)
    area = _PLANET_RADIUS_KM**2 * np.cos(lat) * (math.pi / count) ** 2
    to_cell = planet + _PLANET_RADIUS_KM * outward - moon
    distance = np.linalg.norm(to_cell, axis=-1)
    toward = to_cell / distance[..., np.newaxis]
    cos_incidence = np.maximum(outward @ sun, 0.0)
    cos_emission = np.maximum(-np.sum(outward * toward, axis=-1), 0.0)
    cos_normal = np.maximum(toward @ normal, 0.0)
    terms = cos_incidence * cos_emission * cos_normal * area / distance**2
    return float(np.sum(terms)) / math.pi


def test_the_planet_facing_night_side_takes_the_planets_light() -> None:
    """A night-side pixel facing the planet reads the planet's integrated light."""
    signal = _signal(_moon(photometric_law='lambert'), planet='PLANET')
    assert signal[_NEAR_PIXEL] == pytest.approx(_expected_near_pixel(), rel=1e-3)


def test_the_far_hemisphere_stays_black() -> None:
    """A night-side pixel on the hemisphere facing away from the planet is 0."""
    signal = _signal(_moon(photometric_law='lambert'), planet='PLANET')
    assert signal[_FAR_PIXEL] == 0.0


def _ring_system(features: list[dict[str, Any]]) -> dict[str, Any]:
    """A ring system about the planet, opened 20 degrees toward the observer.

    The Sun stands 10 degrees south of its plane, and the moon lies in it.
    """
    return {
        'planet': 'PLANET',
        'range_km': _RANGE_KM,
        'geometry': {
            'center_v': _CENTER,
            'center_u': _CENTER + _PLANET_OFFSET_PX,
            'opening_deg_obs': 20.0,
            'node_deg': 0.0,
        },
        'features': features,
    }


def test_the_rings_shadow_on_the_planet_dims_the_moons_light() -> None:
    """A dense ring around the planet shades its north, which the moon sees, and so dims the
    moon's planet-facing night side."""
    planet = {**_planet(), 'sub_observer_lat_deg': 20.0, 'rotation_z': 180.0}
    ring = {
        'name': 'RING',
        'kind': 'ringlet',
        'tau': 3.0,
        'width_km': 40000.0,
        'orbit': {
            'a_km': 80000.0,
            'ae_km': 0.0,
            'long_peri_deg': 0.0,
            'rate_peri_deg_per_day': 0.0,
        },
    }
    signals = [
        np.asarray(
            _signal_with(
                [_moon(photometric_law='lambert'), planet],
                planet='PLANET',
                ring_system=_ring_system(features),
            )
        )[_NEAR_PIXEL]
        for features in ([ring], [])
    ]
    assert signals[0] < signals[1]


def test_a_ring_planet_off_the_axis_takes_the_axes_of_its_drawing() -> None:
    """A ring system's planet far off the optical axis is sampled with the pole and node of
    the planet drawn by the renderer, whose rotation is the stated one plus the turn of the
    rings' view."""
    offset = 3.0 * _PLANET_OFFSET_PX
    planet = {
        **_planet(),
        'center_v': _CENTER + offset,
        'center_u': _CENTER + offset,
        'sub_observer_lat_deg': 20.0,
        'rotation_z': 150.0,
    }
    ring_system = _ring_system([])
    ring_system['geometry'] = {
        'center_v': _CENTER + offset,
        'center_u': _CENTER + offset,
        'opening_deg_obs': 20.0,
        'node_deg': 30.0,
    }
    scene = parse_scene(
        frame_scene(
            size=_SIZE,
            bodies=[_moon(), planet],
            sun=_SUN,
            planet='PLANET',
            ring_system=ring_system,
        ),
        source='probe',
    )
    rad_per_px = resolve_frame_rad_per_px('coiss_nac', 1)
    entry = replace((scene.bodies or ())[1], name='PLANET')
    place = entry.frame_place((_SIZE, _SIZE))
    twist = _ring_planet_twist_deg(
        scene,
        1,
        BodyView(1.0 / rad_per_px, axis_dv=place.offset_v_px, axis_du=place.offset_u_px),
        roll_deg=0.0,
    )
    drawn = replace(entry, rotation_z=150.0 + twist)
    sampled = _planet_axes(scene, entry, place, rad_per_px)
    expected = _planet_axes(replace(scene, ring_system=None), drawn, place, rad_per_px)
    assert np.array(sampled) == pytest.approx(np.array(expected), abs=1e-12)


def test_the_ring_planet_test_is_off_the_axis_enough_to_turn() -> None:
    """The off-axis ring planet's place turns the rings' view by more than a degree, so the
    off-axis test tells the drawing's axes from those of the stated rotation."""
    rad_per_px = resolve_frame_rad_per_px('coiss_nac', 1)
    offset = 3.0 * _PLANET_OFFSET_PX
    twist = ring_view_twist_deg(
        RingProjection(20.0, 30.0, distance=1.0 / rad_per_px, axis_dv=offset, axis_du=offset)
    )
    assert abs(twist) > 1.0


def test_a_mesh_moon_takes_the_planets_light() -> None:
    """A polyhedral-mesh moon's planet-facing night side is lit."""
    signal = _signal(_moon(shape_model='polyhedral_mesh'), planet='PLANET')
    assert signal[_NEAR_PIXEL] > 0.0


def test_a_planet_that_is_not_a_body_is_refused() -> None:
    """The planet is one of the scene's bodies."""
    scene = frame_scene(size=_SIZE, bodies=[_moon()], sun=_SUN, planet='PLANET')
    with pytest.raises(SimSceneValidationError, match=re.escape("planet: 'PLANET' is not one")):
        parse_scene(scene, source='probe')


def test_a_planet_other_than_the_closest_planet_is_refused() -> None:
    """The lighting planet is the planet reported as closest by the frame."""
    scene = frame_scene(
        size=_SIZE,
        bodies=[_moon(), _planet()],
        sun=_SUN,
        planet='PLANET',
        closest_planet='SATURN',
    )
    with pytest.raises(SimSceneValidationError, match=re.escape("planet: must be 'SATURN'")):
        parse_scene(scene, source='probe')


def _lambert(cos_incidence: np.ndarray, cos_emission: np.ndarray, phase: np.ndarray) -> np.ndarray:
    """The I/F of a white Lambert surface."""
    return np.asarray(cos_incidence, dtype=np.float64)


def _sphere_seen_along_the_sun(
    distance_radii: float, *, sun_elevation_deg: float, ring_tau: Any = None
) -> float:
    """The irradiance of a white Lambert sphere of unit radius on a body facing it.

    The body stands ``distance_radii`` from the sphere's center in the direction of the
    Sun, which stands ``sun_elevation_deg`` above the sphere's equator: the sphere is at
    full phase.
    """
    elevation = math.radians(sun_elevation_deg)
    sun = (0.0, math.cos(elevation), math.sin(elevation))
    sky = planet_sky(
        PlanetSpheroid(
            to_planet_km=(
                -distance_radii * sun[0],
                -distance_radii * sun[1],
                -distance_radii * sun[2],
            ),
            node_axis=(1.0, 0.0, 0.0),
            plane_axis=(0.0, 1.0, 0.0),
            pole=(0.0, 0.0, 1.0),
            equatorial_km=1.0,
            polar_km=1.0,
        ),
        sun,
        reflectance=_lambert,
        ring_tau=ring_tau,
    )
    tabulated = irradiance_table(
        sky.directions,
        sky.weights,
        center=(-sun[0], -sun[1], -sun[2]),
        psi_count=91,
        phi_count=180,
    )
    assert tabulated is not None
    table, largest = tabulated
    return largest * float(table.values[0, 0])


def _full_phase_lambert_irradiance(distance_radii: float) -> float:
    """The closed-form irradiance of a white Lambert sphere at full phase.

    With ``H`` the distance in radii and ``c`` the cosine of a surface point's angle from
    the sub-body point, the irradiance is ``2 int c (Hc - 1)(H - c) / (1 + H**2 - 2Hc)**2``
    over ``c`` from ``1/H`` to 1.  With ``t = 1 + H**2 - 2Hc`` the integrand is a rational
    function of ``t``, whose antiderivative is ``F`` below.
    """
    h = distance_radii
    a = 1.0 + h * h
    b = (h * h - 1.0) ** 2

    def antiderivative(t: float) -> float:
        return -a * b / t - a * t - b * math.log(t) + 0.5 * t * t

    return 2.0 / (16.0 * h**3) * (antiderivative(h * h - 1.0) - antiderivative((h - 1.0) ** 2))


@pytest.mark.parametrize('distance_radii', [1.5, 3.0, 100.0])
def test_a_lambert_sphere_at_full_phase_gives_its_closed_form(distance_radii: float) -> None:
    """The sampled planet at full phase lights a body as the closed form in perspective
    gives, from near, where the body sees less than a hemisphere, to far away."""
    assert _sphere_seen_along_the_sun(distance_radii, sun_elevation_deg=30.0) == pytest.approx(
        _full_phase_lambert_irradiance(distance_radii), rel=2e-3
    )


def _opaque_share(sun_elevation_deg: float) -> float:
    """The share of a far Lambert sphere's full-phase light from below its equator.

    Seen from far away along the Sun, a point ``gamma`` from the sub-Sun point contributes
    in proportion to ``cos(gamma)**2``, and the azimuths about the sub-Sun point that lie
    below the equator span ``2 arccos(tan(elevation) cot(gamma))``.
    """
    tan_elevation = math.tan(math.radians(sun_elevation_deg))

    def term(gamma: float) -> float:
        reach = min(1.0, max(-1.0, tan_elevation / math.tan(gamma)))
        return math.cos(gamma) ** 2 * math.sin(gamma) * 2.0 * math.acos(reach)

    total, _ = integrate.quad(term, 1e-9, 0.5 * math.pi, limit=200)
    return float(total) / (2.0 * math.pi / 3.0)


def test_an_opaque_ring_plane_removes_the_light_below_the_equator() -> None:
    """Rings opaque at every radius shade the whole sunlit face below the equator."""

    def opaque(radius: np.ndarray, longitude: np.ndarray) -> np.ndarray:
        return np.full_like(radius, 1.0e3)

    clear = _sphere_seen_along_the_sun(1000.0, sun_elevation_deg=30.0)
    shaded = _sphere_seen_along_the_sun(1000.0, sun_elevation_deg=30.0, ring_tau=opaque)
    assert shaded / clear == pytest.approx(1.0 - _opaque_share(30.0), abs=2e-3)
