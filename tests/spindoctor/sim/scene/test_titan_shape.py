"""A body that the navigator reads as TITAN may not be a polyhedral mesh.

The navigator's haze model takes Titan's radius from oops, which holds ellipsoids alone.
The check reads each body as the navigator is given it, so a ``nav_override`` that renames
a body or changes its shape counts.
"""

import re
from typing import Any

import pytest
from tests.spindoctor.sim.scenes import body_scene

from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.validate import parse_scene


def _titan_scene(**body_keys: Any) -> dict[str, Any]:
    """A scene whose only body carries the given keys."""
    return body_scene(body={'range_km': 1.0e6, 'rotation_z': 160.0, **body_keys})


def test_a_titan_that_is_a_mesh_is_refused() -> None:
    """A body named TITAN is an ellipsoid, because the haze envelope extends from one radius."""
    scene = _titan_scene(name='titan', shape_model='polyhedral_mesh')
    message = 'probe: bodies[0].shape_model: is named TITAN, whose haze envelope extends'
    with pytest.raises(SimSceneValidationError, match=re.escape(message)):
        parse_scene(scene, source='probe')


def test_a_titan_made_a_mesh_by_its_nav_override_is_refused() -> None:
    """The navigator's view of an ellipsoid TITAN may not be a mesh."""
    scene = _titan_scene(name='TITAN', nav_override={'shape_model': 'polyhedral_mesh'})
    message = 'probe: bodies[0].nav_override.shape_model: is named TITAN, whose haze'
    with pytest.raises(SimSceneValidationError, match=re.escape(message)):
        parse_scene(scene, source='probe')


def test_a_mesh_renamed_titan_by_its_nav_override_is_refused() -> None:
    """A mesh that the navigator is told is TITAN is refused as a TITAN mesh is."""
    scene = _titan_scene(name='RHEA', shape_model='polyhedral_mesh', nav_override={'name': 'TITAN'})
    message = 'probe: bodies[0].shape_model: is named TITAN, whose haze'
    with pytest.raises(SimSceneValidationError, match=re.escape(message)):
        parse_scene(scene, source='probe')


def test_a_titan_mesh_given_to_the_navigator_as_an_ellipsoid_is_accepted() -> None:
    """A TITAN mesh that its override gives the navigator as an ellipsoid is valid."""
    scene = _titan_scene(
        name='TITAN', shape_model='polyhedral_mesh', nav_override={'shape_model': 'ellipsoid'}
    )
    assert parse_scene(scene, source='probe').bodies is not None


def test_a_withheld_titan_mesh_is_accepted() -> None:
    """A TITAN mesh that the scene withholds from the navigator is valid."""
    scene = _titan_scene(name='TITAN', shape_model='polyhedral_mesh', navigable=False)
    assert parse_scene(scene, source='probe').bodies is not None
