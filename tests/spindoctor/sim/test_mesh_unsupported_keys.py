"""The ellipsoid-only keys a polyhedral-mesh body refuses are one table.

The scene validator refuses every key in the schema's ``MESH_UNSUPPORTED_KEYS``
on a ``shape_model: polyhedral_mesh`` body, with the sentence
``mesh_unsupported_message`` builds.  The sim editor reads the same table and the
same sentence (``test_sim_editor_mesh_keys``), and the developer guide and the
scene README name every key in it.
"""

import re
from pathlib import Path
from typing import Any

import pytest
from tests.spindoctor.sim.scenes import frame_scene

from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.fields import (
    MESH_UNSUPPORTED_KEYS,
    ellipsoid_override_unsupported_message,
    mesh_override_unsupported_message,
    mesh_unsupported_message,
)
from spindoctor.sim.scene.validate import validate_sim_params

_REPO = Path(__file__).resolve().parents[3]
_DEV_GUIDE = _REPO / 'docs' / 'dev_guide' / 'dev_guide_simulator.rst'
_SCENE_README = _REPO / 'tests' / 'integration' / 'sim_scenes' / 'README.txt'

# The full table, pinned so a key cannot slip in or out of it unnoticed.
_EXPECTED_KEYS = {
    'atmosphere',
    'photometric_law',
    'minnaert_k',
    'opposition_surge',
    'albedo_texture',
    'disc_texture',
    'transits',
    'crater_fill',
    'crater_min_radius',
    'crater_max_radius',
    'crater_power_law_exponent',
    'crater_relief_scale',
    'limb_roughness_rms',
    'rotation_z',
    'sub_observer_lat_deg',
    'sub_observer_lon_deg',
}

# A valid value for each refused key, so only the mesh rule can refuse it.
_VALID_VALUES: dict[str, Any] = {
    'atmosphere': {'scale_height_km': 4.0, 'tau_ref': 1.0},
    'photometric_law': 'minnaert',
    'minnaert_k': 0.6,
    'opposition_surge': {'amplitude': 0.4, 'width_deg': 5.0},
    'albedo_texture': {'rms': 0.05, 'corr_km': 10.0},
    'disc_texture': {'band_amplitude': 0.1},
    'transits': [{'moon': {'radius_km': 3.0}}],
    'crater_fill': 0.5,
    'crater_min_radius': 0.06,
    'crater_max_radius': 0.2,
    'crater_power_law_exponent': 2.5,
    'crater_relief_scale': 0.5,
    'limb_roughness_rms': 0.002,
    'rotation_z': 12.0,
    'sub_observer_lat_deg': 20.0,
    'sub_observer_lon_deg': 30.0,
}


def _scene(body: dict[str, Any]) -> dict[str, Any]:
    """A minimal valid scene holding ``body`` as its only body."""
    return frame_scene(size=128, seed=7, bodies=[body])


def _mesh_body(**extra: Any) -> dict[str, Any]:
    """A minimal valid polyhedral-mesh body entry plus ``extra`` keys."""
    return {
        'name': 'LUMPY',
        'center_v': 64.0,
        'center_u': 64.0,
        'shape_model': 'polyhedral_mesh',
        'semi_a_km': 15.0,
        'semi_b_km': 13.0,
        'semi_c_km': 12.0,
        **extra,
    }


def test_the_table_holds_exactly_the_sixteen_ellipsoid_only_keys() -> None:
    """MESH_UNSUPPORTED_KEYS is the pinned sixteen-key table, without duplicates."""
    assert set(MESH_UNSUPPORTED_KEYS) == _EXPECTED_KEYS
    assert len(MESH_UNSUPPORTED_KEYS) == len(_EXPECTED_KEYS)


def test_every_refused_key_validates_on_an_ellipsoid() -> None:
    """Each table key, with its test value, is a valid ellipsoid key."""
    body = {
        key: value
        for key, value in _VALID_VALUES.items()
        if key not in {'minnaert_k', 'sub_observer_lon_deg'}
    }
    body.update(
        name='ROUND', center_v=64.0, center_u=64.0, semi_a_km=15.0, semi_b_km=15.0, minnaert_k=0.6
    )
    validate_sim_params(_scene(body))


@pytest.mark.parametrize('key', sorted(_EXPECTED_KEYS))
def test_the_validator_refuses_the_key_with_the_shared_sentence(key: str) -> None:
    """A mesh body carrying the key fails with mesh_unsupported_message's sentence."""
    scene = _scene(_mesh_body(**{key: _VALID_VALUES[key]}))
    with pytest.raises(SimSceneValidationError) as excinfo:
        validate_sim_params(scene, source='scene.yaml')
    assert str(excinfo.value) == f'scene.yaml: bodies[0]: {mesh_unsupported_message([key])}'


def test_the_validator_refuses_an_orientation_override_on_a_mesh_body() -> None:
    """A mesh body's nav_override carrying rotation_z fails with the override sentence."""
    scene = _scene(_mesh_body(nav_override={'rotation_z': 12.0}))
    with pytest.raises(SimSceneValidationError) as excinfo:
        validate_sim_params(scene, source='scene.yaml')
    expected = f'bodies[0].nav_override: {mesh_override_unsupported_message(["rotation_z"])}'
    assert str(excinfo.value) == f'scene.yaml: {expected}'


def test_the_validator_refuses_a_pose_override_on_an_ellipsoid_body() -> None:
    """An ellipsoid body's nav_override carrying pose_euler_deg fails with the override sentence."""
    body = {
        'name': 'ROUND',
        'center_v': 64.0,
        'center_u': 64.0,
        'semi_a_km': 15.0,
        'semi_b_km': 15.0,
        'nav_override': {'pose_euler_deg': [1.0, 2.0, 3.0]},
    }
    with pytest.raises(SimSceneValidationError) as excinfo:
        validate_sim_params(_scene(body), source='scene.yaml')
    expected = (
        f'bodies[0].nav_override: {ellipsoid_override_unsupported_message(["pose_euler_deg"])}'
    )
    assert str(excinfo.value) == f'scene.yaml: {expected}'


def test_the_sentence_lists_the_keys_sorted() -> None:
    """mesh_unsupported_message names its keys in sorted order."""
    message = mesh_unsupported_message(['photometric_law', 'minnaert_k'])
    assert message.startswith("['minnaert_k', 'photometric_law'] are not supported on")


def _paragraph(text: str, anchor: str) -> str:
    """The blank-line-delimited paragraph of ``text`` that contains ``anchor``."""
    for paragraph in re.split(r'\n\s*\n', text):
        if anchor in paragraph:
            return paragraph
    raise AssertionError(f'no paragraph contains {anchor!r}')


@pytest.mark.parametrize(
    ('path', 'anchor'),
    [
        (_DEV_GUIDE, 'MESH_UNSUPPORTED_KEYS'),
        (_SCENE_README, 'ellipsoid-only appearance keys'),
    ],
    ids=['dev_guide', 'scene_readme'],
)
def test_the_docs_name_every_refused_key(path: Path, anchor: str) -> None:
    """The documented mesh rule names every key in the table."""
    paragraph = _paragraph(path.read_text(), anchor)
    missing = [key for key in MESH_UNSUPPORTED_KEYS if key not in paragraph]
    assert missing == []


def test_a_body_turned_about_its_pole_refuses_craters() -> None:
    """A turn about the pole refuses a key whose drawing follows the unturned pole."""
    body = {
        'name': 'TURNED',
        'center_v': 64.0,
        'center_u': 64.0,
        'semi_a_km': 15.0,
        'semi_b_km': 20.0,
        'sub_observer_lon_deg': 30.0,
        'crater_fill': 0.5,
    }
    with pytest.raises(SimSceneValidationError, match='does not draw crater_fill'):
        validate_sim_params(_scene(body), source='scene.yaml')
