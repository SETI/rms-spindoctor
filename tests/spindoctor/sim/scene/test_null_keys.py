"""Scene keys the validator refuses or defaults: nulls, absent keys, and overrides.

A scene leaves a key out to take its default, so a null is refused anywhere in a
scene.  Each null test plants one and checks that validation refuses it with a message
that gives the key's path.  The absent-key tests leave one key out, or set one
to a value of the wrong kind, and check the validator's answer: the bound that reads an
absent key as its default, the entries of a fixed-length list, and the names the
navigator's view and the renderer give the bodies.  The values inside a body's
``nav_override`` pass the checks the body's own values do, because the navigator reads
an override value in place of the body's and the override is typed by the body's
idealized type.
"""

import re
from pathlib import Path
from typing import get_type_hints

import pytest
from tests.spindoctor.sim.scenes import (
    body_scene,
    frame_scene,
    ring_frame_scene,
    ring_system_block,
    star_entry,
)

from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.idealized import IdealizedBody
from spindoctor.sim.scene.io import load_sim_scene
from spindoctor.sim.scene.truth_body import Body
from spindoctor.sim.scene.validate import validate_sim_params

_LEAVE_OUT = 'is null. Leave the key out to take its default.'


def test_a_null_top_level_number_is_refused() -> None:
    """A null top-level number is refused with the way to take its default."""
    with pytest.raises(
        SimSceneValidationError, match=re.escape(f'probe: exposure_sec {_LEAVE_OUT}')
    ):
        validate_sim_params(frame_scene(exposure_sec=None), source='probe')


def test_a_null_key_in_a_block_is_refused() -> None:
    """A null key of a top-level block is refused."""
    with pytest.raises(SimSceneValidationError, match=re.escape(f'noise.poisson {_LEAVE_OUT}')):
        validate_sim_params(frame_scene(noise={'poisson': None}), source='probe')


def test_a_null_key_in_a_nested_block_is_refused() -> None:
    """A null noise value inside instrument_config is refused before a render reads it."""
    scene = frame_scene(instrument_config={'noise': {'saturation_dn': None}})
    path = 'instrument_config.noise.saturation_dn'
    with pytest.raises(SimSceneValidationError, match=re.escape(f'{path} {_LEAVE_OUT}')):
        validate_sim_params(scene, source='probe')


def test_a_null_key_in_a_list_entry_is_refused() -> None:
    """A null key of a mapping inside a list is refused, and its path gives the index."""
    scene = frame_scene(stars=[star_entry(20.0, 20.0, 8.0, catalog_error_v=None)])
    with pytest.raises(
        SimSceneValidationError, match=re.escape(f'stars[0].catalog_error_v {_LEAVE_OUT}')
    ):
        validate_sim_params(scene, source='probe')


def test_a_null_list_entry_is_refused() -> None:
    """A null entry of a list is refused, and its path gives the entry's index."""
    scene = body_scene(body={'pose_euler_deg': [10.0, None, 5.0]})
    message = 'bodies[0].pose_euler_deg[1] is null. Give the list entry a value or remove it.'
    with pytest.raises(SimSceneValidationError, match=re.escape(message)):
        validate_sim_params(scene, source='probe')


def test_a_null_key_in_a_nav_override_is_refused() -> None:
    """A null key inside a body's nav_override is refused like a null anywhere else."""
    scene = body_scene(body={'nav_override': {'mesh_lumpiness': None}})
    path = 'bodies[0].nav_override.mesh_lumpiness'
    with pytest.raises(SimSceneValidationError, match=re.escape(f'{path} {_LEAVE_OUT}')):
        validate_sim_params(scene, source='probe')


def test_a_null_inside_a_tuple_is_refused() -> None:
    """A null entry of a tuple is refused like one of a list, with the entry's path."""
    scene = body_scene(body={'pose_euler_deg': (10.0, None, 5.0)})
    message = 'bodies[0].pose_euler_deg[1] is null. Give the list entry a value or remove it.'
    with pytest.raises(SimSceneValidationError, match=re.escape(message)):
        validate_sim_params(scene, source='probe')


def test_a_null_scene_name_in_a_file_is_refused_as_a_null(tmp_path: Path) -> None:
    """A file's null header key is refused as a null, before the header checks read it."""
    path = tmp_path / 'probe.yaml'
    path.write_text('schema_version: 2\nscene_name: null\ninstrument: coiss_nac\n')
    with pytest.raises(SimSceneValidationError, match=re.escape(f'scene_name {_LEAVE_OUT}')):
        load_sim_scene(path)


def test_a_non_number_pose_entry_is_refused() -> None:
    """An entry of ``pose_euler_deg`` that isn't a number is refused."""
    scene = body_scene(body={'shape_model': 'polyhedral_mesh', 'pose_euler_deg': [10.0, 'x', 5.0]})
    message = "bodies[0].pose_euler_deg[1]: expected a number, got str 'x'"
    with pytest.raises(SimSceneValidationError, match=re.escape(message)):
        validate_sim_params(scene, source='probe')


def test_a_non_number_cloud_center_entry_is_refused() -> None:
    """An entry of a cloud's ``center_vu`` that isn't a number is refused."""
    blob = {'center_vu': ['x', 1.0], 'sigma_km': 2.0, 'amplitude': 0.2}
    atmosphere = {'scale_height_km': 2.0, 'tau_ref': 0.5, 'cloud_blobs': [blob]}
    scene = body_scene(body={'atmosphere': atmosphere})
    message = "bodies[0].atmosphere.cloud_blobs[0].center_vu[0]: expected a number, got str 'x'"
    with pytest.raises(SimSceneValidationError, match=re.escape(message)):
        validate_sim_params(scene, source='probe')


def test_the_orbit_error_bound_reads_an_absent_ae_as_zero() -> None:
    """With ``ae_km`` left out of the orbit, the bound counts it as 0 km."""
    feature = {
        'name': 'F1',
        'kind': 'ringlet',
        'tau': 1.0,
        'width_km': 10.0,
        'orbit': {'a_km': 40.0},
        'orbit_error': {'delta_ae_km': 61.0},
    }
    scene = ring_frame_scene(ring_system=ring_system_block(32.0, 32.0, [feature]))
    with pytest.raises(SimSceneValidationError, match=r'effective eccentric amplitude to 61\.0 km'):
        validate_sim_params(scene, source='probe')


def test_a_nav_override_name_that_collides_is_refused() -> None:
    """Two bodies whose navigator names match are refused, as for the bodies' own names."""
    scene = body_scene(body={'name': 'RHEA', 'nav_override': {'name': 'DIONE'}})
    scene['bodies'].append({**scene['bodies'][0], 'name': 'DIONE', 'center_v': 5.0})
    scene['bodies'][1].pop('nav_override')
    with pytest.raises(SimSceneValidationError, match=r'share the navigator-side effective name'):
        validate_sim_params(scene, source='probe')


def test_the_override_is_typed_by_the_idealized_body() -> None:
    """A nav_override holds exactly the keys, and the ranges, of the idealized body."""
    assert get_type_hints(Body)['nav_override'] == IdealizedBody | None


def test_a_latitude_past_the_pole_is_refused() -> None:
    """A sub-observer latitude beyond 90 degrees is refused inside the override."""
    scene = body_scene(body={'nav_override': {'sub_observer_lat_deg': 120.0}})
    message = (
        'bodies[0].nav_override.sub_observer_lat_deg: expected a number in [-90, 90], got 120.0'
    )
    with pytest.raises(SimSceneValidationError, match=re.escape(message)):
        validate_sim_params(scene, source='probe')


def test_a_mesh_key_is_refused_inside_the_override() -> None:
    """The navigator has no mesh, so a mesh key is not a key of the override."""
    scene = body_scene(body={'nav_override': {'mesh_lumpiness': 0.0}})
    with pytest.raises(SimSceneValidationError, match=re.escape('bodies[0].nav_override')):
        validate_sim_params(scene, source='probe')


def test_an_override_needs_no_size() -> None:
    """An override that leaves the semi-axes out keeps the body's, so it is accepted."""
    scene = body_scene(body={'nav_override': {'sub_observer_lat_deg': 10.0}})
    assert validate_sim_params(scene, source='probe') is scene
