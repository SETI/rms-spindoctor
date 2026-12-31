"""Planetshine: the sunlight a scene's planet reflects onto the other bodies.

The scenes here hold a moon at the frame center, lit from behind by the Sun so that its
visible face is night but for a thin crescent at the top, and a planet far outside the
frame to its right.  The planet and the moon are white Lambert spheres, so the light the
moon's night side takes has a closed form: the planet's disc-integrated reflectance at its
phase, two thirds of the Lambert phase function, times the square of the sine of its
angular radius, times the cosine of the angle between the surface normal and the planet.
"""

import math
import re
from typing import Any

import numpy as np
import pytest
from tests.spindoctor.sim.scenes import disc_body, frame_scene, stage_frame

from spindoctor.sim.instruments.resolvers import resolve_frame_rad_per_px
from spindoctor.sim.render.radiance.compose import compose_scene_radiance
from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.validate import parse_scene, validate_sim_params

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
# far side, 16.5 px from it, whose normal lies 40 degrees past the planet's horizon.  Both
# lie on the row through the center.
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
    scene = validate_sim_params(
        frame_scene(
            size=_SIZE, seed=3, exposure_sec=1.0, bodies=[moon, _planet()], sun=_SUN, **blocks
        )
    )
    frame = stage_frame(scene)
    compose_scene_radiance(frame)
    return np.asarray(frame.signal)


def _expected_near_pixel() -> float:
    """The closed-form planetshine at the near pixel's center."""
    rad_per_px = resolve_frame_rad_per_px('coiss_nac', 1)
    # Camera-frame positions in (v, u, z) with z toward the camera.
    line = np.array([0.0, _PLANET_OFFSET_PX * rad_per_px, -1.0])
    planet = line / np.linalg.norm(line) * _RANGE_KM
    moon = np.array([0.0, 0.0, -_RANGE_KM])
    to_planet = planet - moon
    distance = float(np.linalg.norm(to_planet))
    toward = to_planet / distance
    phase = math.radians(_SUN['phase_angle'])
    sun = np.array([-math.sin(phase), 0.0, math.cos(phase)])
    beta = math.acos(float(sun @ -toward))
    lambert_phase = (math.sin(beta) + (math.pi - beta) * math.cos(beta)) / math.pi
    dv = (_NEAR_PIXEL[0] + 0.5 - _CENTER) / _MOON_RADIUS_PX
    du = (_NEAR_PIXEL[1] + 0.5 - _CENTER) / _MOON_RADIUS_PX
    normal = np.array([dv, du, math.sqrt(1.0 - dv * dv - du * du)])
    return 2.0 / 3.0 * lambert_phase * (_PLANET_RADIUS_KM / distance) ** 2 * float(normal @ toward)


def test_the_planet_facing_night_side_takes_the_planets_light() -> None:
    """A night-side pixel facing the planet reads the closed-form planetshine."""
    signal = _signal(_moon(photometric_law='lambert'), planet='PLANET')
    assert signal[_NEAR_PIXEL] == pytest.approx(_expected_near_pixel(), rel=1e-3)


def test_the_far_hemisphere_stays_black() -> None:
    """A night-side pixel on the hemisphere facing away from the planet is 0."""
    signal = _signal(_moon(photometric_law='lambert'), planet='PLANET')
    assert signal[_FAR_PIXEL] == 0.0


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
    """The planet that lights the bodies is the planet the frame reports as closest."""
    scene = frame_scene(
        size=_SIZE,
        bodies=[_moon(), _planet()],
        sun=_SUN,
        planet='PLANET',
        closest_planet='SATURN',
    )
    with pytest.raises(SimSceneValidationError, match=re.escape("planet: must be 'SATURN'")):
        parse_scene(scene, source='probe')
