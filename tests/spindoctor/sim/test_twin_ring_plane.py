"""Tests for the ring plane of a simulated twin of a real frame."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from oops.fov import FlatFOV

from spindoctor.obs.sim_oops_ring import _ring_axes
from spindoctor.obs.sim_real_frame import FlatCamera
from spindoctor.sim import twin_ring_plane
from spindoctor.sim.instruments.resolvers import resolve_frame_rad_per_px
from spindoctor.sim.render.driver import render_scene
from spindoctor.sim.scene.boundary import build_nav_params
from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.truth import drawn_body
from spindoctor.sim.scene.validate import parse_scene, validate_sim_params
from spindoctor.sim.shared.ring_projection import RingProjection, ring_planet_rotation_z_deg
from spindoctor.sim.twin_ring_plane import (
    fit_ring_plane,
    ring_plane_geometry,
    ring_planet_entry,
    ring_system_entry,
)


def off_frame_planet_scene() -> dict[str, Any]:
    """A 64 by 64 frame whose ring planet lies far off the detector, as in a ring twin."""
    return {
        'instrument': 'coiss_nac',
        'size_v': 64,
        'size_u': 64,
        'random_seed': 1,
        'exposure_sec': 1.0,
        'time': 0.0,
        'camera_projection': 'perspective',
        'sun': {'illumination_angle': 270.0, 'phase_angle': 50.0},
        'bodies': [
            {
                'name': 'SATURN',
                'center_v': -20000.0,
                'center_u': 226548.0,
                'semi_a_km': 55636.0,
                'semi_b_km': 61678.0,
                'semi_c_km': 61678.0,
                'range_km': 163084.0,
                'sub_observer_lat_deg': 25.0,
            }
        ],
        'ring_system': {
            'planet': 'SATURN',
            'range_km': 163084.0,
            'geometry': {
                'center_v': -20000.0,
                'center_u': 226548.0,
                'opening_deg_obs': 25.0,
                'node_deg': -60.0,
            },
            'features': [
                {
                    'kind': 'edge',
                    'tau': 0.5,
                    'side': 'in',
                    'orbit': {'a_km': 133423.0},
                    'name': 'EDGE',
                }
            ],
        },
    }


def test_a_ring_planet_far_off_the_detector_validates_and_renders() -> None:
    """A planet 6e4 px in radius, centered 2e5 px away, draws a finite frame with its rings."""
    image, _meta = render_scene(off_frame_planet_scene(), source='off_frame_planet')
    assert image.shape == (64, 64)
    assert np.all(np.isfinite(image))


_FLAT = FlatCamera(size_v=1000, size_u=1000, rad_per_px=1.0e-5)


@pytest.mark.parametrize(
    ('offset_vu', 'opening_deg', 'node_deg'),
    [
        ((0.0, 0.0), 30.0, 0.0),
        ((120.0, -300.0), 25.0, -61.7),
        ((2.0e4, 2.2e5), -12.0, 143.0),
        ((-1.5e5, 4.0e4), 3.0, 90.0),
    ],
)
def test_a_ring_plane_round_trips_through_the_scenes_ring_axes(
    offset_vu: tuple[float, float], opening_deg: float, node_deg: float
) -> None:
    """The opening and node recovered from a center and pole rebuild that pole in the scene."""
    center = _FLAT.los_from_flat(
        np.array([_FLAT.size_v / 2 + offset_vu[0], _FLAT.size_u / 2 + offset_vu[1]])
    )
    # The scene's sight is the unnormalized pinhole direction through the center pixel.
    pole = _ring_axes(opening_deg, node_deg, center)[2]
    plane = ring_plane_geometry(1.0e5 * center, pole, flat=_FLAT, planet='saturn')
    assert plane.opening_deg == pytest.approx(opening_deg, abs=1e-9)
    assert plane.node_deg == pytest.approx(node_deg, abs=1e-6)
    assert plane.center_v == pytest.approx(_FLAT.size_v / 2 + offset_vu[0], abs=1e-6)
    assert plane.center_u == pytest.approx(_FLAT.size_u / 2 + offset_vu[1], abs=1e-6)
    assert plane.range_km == pytest.approx(1.0e5)
    assert plane.planet == 'SATURN'


def test_the_catalogs_longitude_origin_is_read_from_the_ring_frames_x_axis() -> None:
    """A ring frame whose x axis lies 37 degrees behind the scene's node puts the scene's
    longitude origin at 37 degrees in the catalog's longitudes."""
    center = _FLAT.los_from_flat(np.array([_FLAT.size_v / 2 + 120.0, _FLAT.size_u / 2 - 300.0]))
    axis_x, axis_y, pole = _ring_axes(25.0, -61.7, center)
    turn = math.radians(37.0)
    ring_x = math.cos(turn) * axis_x - math.sin(turn) * axis_y
    plane = ring_plane_geometry(1.0e5 * center, pole, flat=_FLAT, planet='saturn', ring_x=ring_x)
    assert plane.catalog_longitude_deg == pytest.approx(37.0, abs=1e-6)


def test_a_face_on_ring_plane_puts_its_node_at_an_angle_of_0() -> None:
    """A plane whose pole points along the line of sight takes a node angle of 0, and the
    scene's longitude origin lies where the scene's ring axes put that node: a ring frame
    whose x axis lies 37 degrees behind it puts the origin at 37 degrees."""
    center = _FLAT.los_from_flat(np.array([_FLAT.size_v / 2 + 120.0, _FLAT.size_u / 2 - 300.0]))
    axis_x, axis_y, _pole = _ring_axes(90.0, 0.0, center)
    turn = math.radians(37.0)
    ring_x = math.cos(turn) * axis_x - math.sin(turn) * axis_y
    plane = ring_plane_geometry(1.0e5 * center, -center, flat=_FLAT, planet='saturn', ring_x=ring_x)
    assert plane.node_deg == pytest.approx(0.0, abs=1e-9)
    assert plane.catalog_longitude_deg == pytest.approx(37.0, abs=1e-6)


def test_a_ring_planet_states_the_pose_the_scene_requires() -> None:
    """The planet entry of a ring plane agrees with the ring system as the validator reads it."""
    scene = off_frame_planet_scene()
    flat = FlatCamera(
        size_v=scene['size_v'],
        size_u=scene['size_u'],
        rad_per_px=resolve_frame_rad_per_px(scene['instrument'], 1),
    )
    plane = ring_plane_geometry(
        np.array([2.0e4, -3.0e3, 1.0e5]), np.array([0.1, -0.2, -0.97]), flat=flat, planet='SATURN'
    )
    scene['ring_system'] = {**ring_system_entry(plane), 'features': []}
    scene['bodies'] = [
        ring_planet_entry(
            {
                'name': 'SATURN',
                'center_v': 1.0,
                'center_u': 2.0,
                'semi_a_km': 5.0e4,
                'semi_b_km': 6.0e4,
                'semi_c_km': 6.0e4 * (1.0 + 1e-9),
                'range_km': 1.0,
                'rotation_z': 7.0,
                'sub_observer_lat_deg': 1.0,
                'sub_observer_lon_deg': 12.0,
            },
            plane,
        )
    ]
    scene['bodies'][0]['normal_albedo'] = 0.5
    validate_sim_params(scene, source='ring_planet_pose')
    assert 'sub_observer_lon_deg' not in scene['bodies'][0]


def test_a_ring_planet_entry_states_no_rotation() -> None:
    """A twin is drawn in perspective, where the planet's rotation comes from the geometry."""
    scene = off_frame_planet_scene()
    flat = FlatCamera(
        size_v=scene['size_v'],
        size_u=scene['size_u'],
        rad_per_px=resolve_frame_rad_per_px(scene['instrument'], 1),
    )
    plane = ring_plane_geometry(
        np.array([2.0e4, -3.0e3, 1.0e5]), np.array([0.1, -0.2, -0.97]), flat=flat, planet='SATURN'
    )
    body = {'name': 'SATURN', 'semi_b_km': 6.0e4, 'rotation_z': 7.0}
    assert 'rotation_z' not in ring_planet_entry(body, plane)


def _off_frame_perspective_turn(scene: dict[str, Any]) -> float:
    """The rotation that puts the off-frame planet's pole on the ring pole in perspective."""
    geometry = scene['ring_system']['geometry']
    detector = scene.get('detector', {})
    return ring_planet_rotation_z_deg(
        RingProjection(
            geometry['opening_deg_obs'],
            geometry['node_deg'],
            distance=1.0
            / resolve_frame_rad_per_px(
                scene['instrument'],
                detector.get('binning', 1),
                detector.get('sky_pixel_scale_arcsec'),
            ),
            axis_dv=geometry['center_v'] - scene['size_v'] / 2.0,
            axis_du=geometry['center_u'] - scene['size_u'] / 2.0,
        )
    )


def test_a_perspective_scene_stays_valid_when_its_plate_scale_changes() -> None:
    """The planet's turn follows the plate scale, so changing the scale leaves the scene valid."""
    scene = off_frame_planet_scene()
    scene['bodies'][0]['rotation_z'] = _off_frame_perspective_turn(scene)
    scene['detector'] = {'sky_pixel_scale_arcsec': 1.3}
    validate_sim_params(scene, source='plate_scale_edit')


def test_a_perspective_ring_planet_is_drawn_with_the_turn_onto_the_ring_pole() -> None:
    """The drawn planet takes the perspective turn at the ring center, whatever it states."""
    scene = off_frame_planet_scene()
    scene['bodies'][0]['rotation_z'] = 240.0
    drawn = drawn_body(parse_scene(scene, source='drawn_turn'), 0)
    assert drawn.rotation_z == pytest.approx(_off_frame_perspective_turn(scene), abs=1e-9)


def test_the_navigator_sees_the_perspective_ring_planet_as_it_is_drawn() -> None:
    """The navigator's view of the planet carries the drawn turn in place of the stated one."""
    scene = off_frame_planet_scene()
    scene['bodies'][0]['rotation_z'] = 240.0
    view = build_nav_params(parse_scene(scene, source='navigator_turn'))
    assert (view.bodies or ())[0].rotation_z == pytest.approx(
        _off_frame_perspective_turn(scene), abs=1e-9
    )


def test_an_automatic_scene_refuses_a_rotation_other_than_the_node_turn() -> None:
    """Outside a perspective scene, the planet's rotation is 180 minus the node angle."""
    scene = off_frame_planet_scene()
    scene['camera_projection'] = 'auto'
    scene['bodies'][0]['rotation_z'] = _off_frame_perspective_turn(scene)
    with pytest.raises(SimSceneValidationError, match=r'180 minus the node angle, 240\.0'):
        validate_sim_params(scene, source='auto_turn')


def test_a_centered_symmetric_ring_plane_keeps_its_origin() -> None:
    """Points all around the center, at the radius given by oops, leave the origin where it
    is."""
    points = np.array(
        [[100.0, 0.0, 0.0], [-100.0, 0.0, 0.0], [0.0, 100.0, 0.0], [0.0, -100.0, 0.0]]
    )
    origin, normal = fit_ring_plane(
        points, np.full(4, 100.0), center_km=np.zeros(3), pole=np.array([0.0, 0.0, 1.0])
    )
    assert np.all(np.isfinite(origin))
    assert np.allclose(origin, 0.0)
    assert np.allclose(normal, [0.0, 0.0, 1.0])


def test_the_ring_samples_are_read_where_the_planted_offset_puts_the_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The twin's pixel q shows the pointing's prediction at q - d, where d is the planted
    offset, so q - d is sampled."""
    monkeypatch.setattr(twin_ring_plane, '_RING_SAMPLE_STEP_PX', 8)
    obs = SimpleNamespace(fov=FlatFOV((1.0e-3, 1.0e-3), (32, 32)))
    plain = twin_ring_plane._ring_sample_meshgrid(obs, (0.0, 0.0))  # type: ignore[arg-type]
    moved = twin_ring_plane._ring_sample_meshgrid(obs, (3.0, -2.0))  # type: ignore[arg-type]
    delta = np.asarray(moved.uv.vals) - np.asarray(plain.uv.vals)
    assert np.allclose(delta, [2.0, -3.0])


def test_a_ring_point_hidden_behind_the_planet_is_not_in_view(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Of three samples, the ring point behind the planet's disc is left out, and the one in
    front of the disc and the one off it stay."""
    calls: list[tuple[Any, Any]] = []

    class _Backplane:
        """Three samples: in front of the disc, behind it, and off it."""

        def __init__(self, *_a: Any) -> None:
            pass

        def ring_radius(self, _key: Any) -> Any:
            return SimpleNamespace(vals=np.array([120000.0, 100000.0, 80000.0]), mask=False)

        def where_in_front(self, event_key: Any, surface_key: Any) -> Any:
            calls.append((event_key, surface_key))
            return SimpleNamespace(vals=np.array([False, True, False]))

    monkeypatch.setattr(twin_ring_plane, 'Backplane', _Backplane)
    monkeypatch.setattr(twin_ring_plane, '_ring_sample_meshgrid', lambda *_a: None)
    obs = SimpleNamespace(
        closest_planet='SATURN',
        has_oops_rings=True,
        oops_ring_key=lambda _planet: 'saturn:ring',
        oops_key=lambda name: name,
    )
    radii = twin_ring_plane.RingView(obs).radii  # type: ignore[arg-type]
    np.testing.assert_array_equal(radii, [120000.0, 80000.0])
    assert calls == [('saturn', 'saturn:ring')]
