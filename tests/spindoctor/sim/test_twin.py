"""Tests for the scene file of a simulated twin of a real frame.

The camera choice, the plate scale, and the star placement are checked on plain stand-ins.
The one integration test writes the twin of a real star frame, plants a pointing error in
it, and navigates it with the production navigator.
"""

import copy
import math
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from oops import Meshgrid, Pair
from oops.backplane import Backplane
from oops.fov import FlatFOV
from scipy.ndimage import map_coordinates
from tests.config import REQUIRES_EXTERNAL_DATA

from spindoctor.config import DEFAULT_CONFIG
from spindoctor.nav_model import build_models_for_obs
from spindoctor.nav_orchestrator import NavOrchestrator
from spindoctor.obs.obs_inst_sim import ObsSim
from spindoctor.obs.obs_snapshot_inst import ObsSnapshotInst
from spindoctor.obs.sim_real_frame import (
    FlatCamera,
    load_real_frame,
    on_axis_plate_scale_arcsec,
    render_navigated_frame,
)
from spindoctor.sim import twin
from spindoctor.sim.instruments.sun_distance import KM_PER_AU
from spindoctor.sim.render.detector.params import calibration_map
from spindoctor.sim.render.settings import resolve_render_settings
from spindoctor.sim.scene.idealized import SceneSun
from spindoctor.sim.scene.ring_catalog import catalog_ring_features
from spindoctor.sim.scene.truth import RealFrame
from spindoctor.sim.scene.validate import parse_body, parse_scene, validate_sim_params
from spindoctor.sim.shared.body_view import sight_turn
from spindoctor.sim.twin import (
    body_entry,
    body_orientation_deg,
    build_twin_scene,
    sim_instrument_for_camera,
    sun_angles_deg,
)
from spindoctor.sim.twin_ring_brightness import RingBrightness
from spindoctor.sim.twin_rings import load_saturn_tau

_STAR_FRAME = {'dataset': 'coiss_saturn', 'image': 'W1580760393'}
_PLANTED_OFFSET = (5.0, -3.0)
# A camera turn of 5 px leaves up to about 0.055 px of field-dependent shift on this
# camera (step 2's measurement), and the navigator's star fit adds its own noise on a
# noiseless frame well below that, so the planted offset must be recovered within 0.1 px.
_RECOVERY_TOLERANCE_PX = 0.1
#: How far, in pixels, a ring twin's navigated offset may lie from the planted one.
_RING_RECOVERY_TOLERANCE_PX = 1.0


@pytest.mark.parametrize(
    ('camera', 'instrument'),
    [
        (('cassini_iss_calib', 'wac'), 'coiss_calib_wac'),
        (('cassini_iss', 'nac'), 'coiss_nac'),
        (('newhorizons_lorri', None), 'nhlorri'),
        (('voyager_iss', 'vgiss_2_wac'), 'vgiss_2_wac'),
    ],
)
def test_a_real_camera_is_emulated_by_the_instrument_that_names_it(
    camera: tuple[str, str | None], instrument: str
) -> None:
    """The instrument is the one whose navigator link identifies the camera's section and name."""
    assert sim_instrument_for_camera(camera) == instrument


def test_a_camera_no_instrument_emulates_is_refused() -> None:
    """A camera without a simulated instrument is named in the refusal."""
    with pytest.raises(ValueError, match=r'no simulated instrument emulates camera nowhere\.x'):
        sim_instrument_for_camera(('nowhere', 'x'))


def test_an_unidentified_camera_is_refused() -> None:
    """A frame whose camera block is not a configured camera's has no instrument."""
    with pytest.raises(ValueError, match='an unidentified camera'):
        sim_instrument_for_camera(None)


def test_the_plate_scale_is_per_native_pixel() -> None:
    """A binned frame's pixel spans the binning times the native pixel's angle."""
    obs = SimpleNamespace(fov=FlatFOV((2e-5, 2e-5), (256, 256)), boresight_vu=(128.0, 128.0))
    native = math.degrees(2e-5) * 3600.0 / 4.0
    assert on_axis_plate_scale_arcsec(obs, binning=4) == pytest.approx(native, rel=1e-6)  # type: ignore[arg-type]


@dataclass
class _Star:
    """A navigator catalog star record carrying the fields from which a twin places a star."""

    v: float
    u: float
    ra_pm: float
    dec_pm: float
    ra: float = 0.0
    dec: float = 0.0
    vmag: float | None = 9.0
    unique_number: int | None = 7
    catalog_name: str = 'ucac4'
    spectral_class: str | None = 'K0'


def _place(
    stars: list[_Star],
    offset_vu: tuple[float, float] = (0.0, 0.0),
    *,
    proper_motion: bool = True,
) -> list[dict[str, Any]]:
    """The scene's entries for ``stars`` in a 1000 px frame, where each line of sight is known."""
    flat = FlatCamera(size_v=1000, size_u=1000, rad_per_px=1e-4)
    # The line of sight of star ``i`` is its ra_pm / dec_pm read as small angles about +Z
    # (u from ra_pm, v from dec_pm), or its ra / dec when proper motion is off.
    return twin._star_entries(
        SimpleNamespace(),  # type: ignore[arg-type]
        stars,
        flat=flat,
        planted_offset_vu=offset_vu,
        proper_motion=proper_motion,
    )


def _small_angle_los(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace the line-of-sight lookup by one that reads RA and Dec as small angles."""

    def los(obs: object, ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
        vectors = np.stack([ra, dec, np.ones_like(ra)], axis=-1)
        unit: np.ndarray = vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)
        return unit

    monkeypatch.setattr(twin, '_camera_los', los)


def test_a_star_is_drawn_at_the_flat_camera_position_of_its_line_of_sight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The entry's position is the flat projection, without an offset or distortion in it."""
    _small_angle_los(monkeypatch)
    star = _Star(v=480.0, u=530.0, ra_pm=0.002, dec_pm=-0.003)
    (entry,) = _place([star], offset_vu=(5.0, -3.0))
    assert (entry['v'], entry['u']) == (470.0, 520.0)


def test_a_star_keeps_its_name_magnitude_and_spectral_class(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The entry carries the catalog's identity, magnitude, and class."""
    _small_angle_los(monkeypatch)
    (entry,) = _place([_Star(v=500.0, u=500.0, ra_pm=0.0, dec_pm=0.0, vmag=7.123)])
    assert entry['name'] == 'UCAC4-7'
    assert entry['vmag'] == 7.12
    assert entry['spectral_class'] == 'K0'


def test_a_star_with_no_class_leaves_the_key_out(monkeypatch: pytest.MonkeyPatch) -> None:
    """A catalog star without a spectral class takes the scene's default."""
    _small_angle_los(monkeypatch)
    (entry,) = _place([_Star(v=500.0, u=500.0, ra_pm=0.0, dec_pm=0.0, spectral_class=None)])
    assert 'spectral_class' not in entry


def test_a_star_the_real_frame_shows_off_the_frame_is_left_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A star is kept by where the real frame shows it, which is its prediction plus the offset."""
    _small_angle_los(monkeypatch)
    inside = _Star(v=2.0, u=500.0, ra_pm=0.0, dec_pm=0.0, unique_number=1)
    pushed_out = _Star(v=2.0, u=500.0, ra_pm=0.0, dec_pm=0.0, unique_number=2)
    assert [e['name'] for e in _place([inside], offset_vu=(-1.0, 0.0))] == ['UCAC4-1']
    assert _place([pushed_out], offset_vu=(-3.0, 0.0)) == []


def test_proper_motion_chooses_the_catalog_position(monkeypatch: pytest.MonkeyPatch) -> None:
    """With proper motion off a star is placed by its epoch position."""
    _small_angle_los(monkeypatch)
    star = _Star(v=500.0, u=500.0, ra_pm=0.001, dec_pm=0.0, ra=0.002, dec=0.0)
    (entry,) = _place([star], proper_motion=False)
    assert entry['u'] == 520.0


def test_a_scene_with_no_stars_has_no_entries() -> None:
    """Without a star in the frame the star list is empty and no star is projected."""
    assert _place([]) == []


@REQUIRES_EXTERNAL_DATA
@pytest.mark.integration
def test_a_twin_with_a_planted_offset_is_navigated_back_to_it() -> None:
    """The twin of a real star frame, planted at (5, -3) px, navigates back to that offset."""
    real = load_real_frame(RealFrame(**_STAR_FRAME), config=DEFAULT_CONFIG)
    written = build_twin_scene(
        real,
        RealFrame(**_STAR_FRAME),
        config=DEFAULT_CONFIG,
        planted_offset_vu=_PLANTED_OFFSET,
    )
    scene = written.scene
    scene['scene_name'] = 'twin_test'
    scene['schema_version'] = 2
    validate_sim_params(scene)
    assert len(scene['stars']) > 10
    obs = ObsSim.from_file('/tmp/twin_test.yaml', sim_params=scene)
    result = NavOrchestrator(
        build_models_for_obs(obs), config=obs.config, only_models='*', only_techniques='*'
    ).navigate(obs)
    assert result.offset_px is not None
    error = math.hypot(
        result.offset_px[0] - _PLANTED_OFFSET[0], result.offset_px[1] - _PLANTED_OFFSET[1]
    )
    print(f'{len(scene["stars"])} stars, offset {result.offset_px}, error {error:.4f} px')
    assert error <= _RECOVERY_TOLERANCE_PX


_SCALE = 1.0e-4
_DETECTOR_FLAT = FlatCamera(size_v=1024, size_u=1024, rad_per_px=_SCALE)


@dataclass
class _Inventory:
    """A stand-in observation whose inventory reports the bodies it was told are inside."""

    inside: tuple[str, ...]
    expand: float | None = None

    def candidate_bodies(self, config: Any) -> list[str]:
        return ['SATURN', 'TITAN', 'RHEA']

    def inventory(self, bodies: list[str], *, expand: float, return_type: str) -> dict[str, Any]:
        self.expand = expand
        return {name: {'inside': name in self.inside} for name in bodies}


def test_the_twin_draws_the_bodies_the_inventory_finds_inside() -> None:
    """The bodies drawn are those oops's angular inventory finds inside, in candidate order."""
    obs = _Inventory(inside=('RHEA', 'SATURN'))
    names = twin.bodies_on_detector(
        cast(ObsSnapshotInst, obs),
        DEFAULT_CONFIG,
        flat=_DETECTOR_FLAT,
        planted_offset_vu=(0.0, 0.0),
    )
    assert names == ['SATURN', 'RHEA']


def test_the_planted_offset_widens_the_inventory() -> None:
    """The inventory's field of view is widened by the planted offset's angle."""
    obs = _Inventory(inside=())
    twin.bodies_on_detector(
        cast(ObsSnapshotInst, obs),
        DEFAULT_CONFIG,
        flat=_DETECTOR_FLAT,
        planted_offset_vu=(3.0, 4.0),
    )
    assert obs.expand == pytest.approx(5.0 * _SCALE)


def test_the_rings_of_a_planet_with_no_stored_profile_are_reported_as_undrawn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Jupiter's main ring in view is listed, though the configuration lacks its catalog."""
    monkeypatch.setattr(twin, 'ring_radii_in_view', lambda obs, **_kw: np.array([125000.0]))
    obs = SimpleNamespace(closest_planet='JUPITER')
    assert 'JUPITER' not in DEFAULT_CONFIG.sky.rings.ring_features
    assert twin.undrawn_in_view(obs, DEFAULT_CONFIG) == [  # type: ignore[arg-type]
        'JUPITER rings (no optical-depth profile is stored for the planet)'
    ]


def test_a_planet_with_no_rings_in_view_leaves_nothing_undrawn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A frame of Jupiter that sees its ring plane only past the ring limit gets an empty list."""
    monkeypatch.setattr(twin, 'ring_radii_in_view', lambda obs, **_kw: np.array([300000.0]))
    obs = SimpleNamespace(closest_planet='JUPITER')
    assert twin.undrawn_in_view(obs, DEFAULT_CONFIG) == []  # type: ignore[arg-type]


def test_the_ring_samples_are_read_where_the_planted_offset_puts_the_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The twin's pixel q shows the pointing's prediction at q - d, where d is the planted
    offset, so q - d is sampled."""
    monkeypatch.setattr(twin, '_RING_SAMPLE_STEP_PX', 8)
    obs = SimpleNamespace(fov=FlatFOV((1.0e-3, 1.0e-3), (32, 32)))
    plain = twin._ring_sample_meshgrid(obs, (0.0, 0.0))  # type: ignore[arg-type]
    moved = twin._ring_sample_meshgrid(obs, (3.0, -2.0))  # type: ignore[arg-type]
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

    monkeypatch.setattr(twin, 'Backplane', _Backplane)
    monkeypatch.setattr(twin, '_ring_sample_meshgrid', lambda *_a: None)
    obs = SimpleNamespace(
        closest_planet='SATURN',
        has_oops_rings=True,
        oops_ring_key=lambda _planet: 'saturn:ring',
        oops_key=lambda name: name,
    )
    radii = twin.ring_radii_in_view(obs)  # type: ignore[arg-type]
    np.testing.assert_array_equal(radii, [120000.0, 80000.0])
    assert calls == [('saturn', 'saturn:ring')]


def test_rings_at_the_inner_edge_of_the_profile_are_drawable_below_the_catalog(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A view of 74,500 to 74,600 km, in the table and below the catalog's edge, is drawn."""
    monkeypatch.setattr(twin, 'ring_radii_in_view', lambda obs, **_kw: np.array([74500.0, 74600.0]))
    obs = SimpleNamespace(closest_planet='Saturn')
    assert twin.ring_planet(obs, DEFAULT_CONFIG) == 'SATURN'  # type: ignore[arg-type]


def test_saturn_rings_without_a_configured_catalog_are_undrawn_with_the_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without Saturn's ring catalog, the twin leaves out every ring and lists the reason."""
    monkeypatch.setattr(twin, 'ring_radii_in_view', lambda obs, **_kw: np.array([100000.0]))
    config = SimpleNamespace(sky=SimpleNamespace(rings=SimpleNamespace(ring_features={})))
    obs = SimpleNamespace(closest_planet='Saturn')
    assert twin.ring_planet(obs, config) is None  # type: ignore[arg-type]
    assert twin.undrawn_in_view(obs, config) == [  # type: ignore[arg-type]
        'ring region B (91,975 to 117,507 km): the configuration has no ring catalog for SATURN'
    ]


_FLAT = FlatCamera(size_v=1000, size_u=1000, rad_per_px=1.0e-5)


def _scene_axes(rotation_z: float, latitude: float, longitude: float) -> np.ndarray:
    """The camera-frame axes a, b, and c of an on-axis body with the scene's angles in degrees."""
    rz, lat, lon = (math.radians(value) for value in (rotation_z, latitude, longitude))
    in_plane = np.array(
        [[math.cos(rz), math.sin(rz), 0.0], [-math.sin(rz), math.cos(rz), 0.0], [0.0, 0.0, 1.0]]
    )
    tilt = np.array(
        [[math.cos(lat), 0.0, -math.sin(lat)], [0.0, 1.0, 0.0], [math.sin(lat), 0.0, math.cos(lat)]]
    )
    spin = np.array(
        [[1.0, 0.0, 0.0], [0.0, math.cos(lon), -math.sin(lon)], [0.0, math.sin(lon), math.cos(lon)]]
    )
    full = in_plane @ tilt @ spin
    # Rows v, u, and toward the observer, to the camera's x (u), y (v), and z (optical axis).
    return np.stack([full[1], full[0], -full[2]])


def test_a_bodys_angles_are_recovered_from_its_axes() -> None:
    """The angles that built an on-axis body's axes come back from the axes."""
    angles = body_orientation_deg(
        _scene_axes(130.0, -35.0, 70.0), center_vu=(500.0, 500.0), flat=_FLAT
    )
    np.testing.assert_allclose(angles, (130.0, -35.0, 70.0), atol=1.0e-9)


def test_an_off_axis_bodys_angles_are_read_in_its_own_observer_frame() -> None:
    """Axes carried off the axis by the shortest turn give the on-axis angles back."""
    center_vu = (200.0, 900.0)
    turn = sight_turn(center_vu[1] - 500.0, center_vu[0] - 500.0, 1.0 / _FLAT.rad_per_px)
    axes = turn @ _scene_axes(20.0, 10.0, -50.0)
    angles = body_orientation_deg(axes, center_vu=center_vu, flat=_FLAT)
    np.testing.assert_allclose(angles, (20.0, 10.0, -50.0), atol=1.0e-9)


def test_the_sun_behind_the_observer_is_at_phase_zero() -> None:
    """A Sun toward the observer, against the optical axis, lights the scene head-on."""
    assert sun_angles_deg(np.array([0.0, 0.0, -1.0]))[1] == pytest.approx(0.0)


def test_the_sun_off_to_plus_u_lights_from_the_right() -> None:
    """A Sun along +u in the image plane lights from 90 degrees at a phase of 90."""
    np.testing.assert_allclose(sun_angles_deg(np.array([2.0, 0.0, 0.0])), (90.0, 90.0))


def test_an_off_axis_body_takes_its_own_phase_from_the_scene_sun() -> None:
    """The scene's Sun, shifted to a body off the axis, gives that body's real phase angle."""
    sun = np.array([0.3, -0.5, 0.4])
    center_vu = (150.0, 880.0)
    los = _FLAT.los_from_flat(np.array(center_vu))
    illumination, phase = sun_angles_deg(sun)
    body = parse_body(
        {
            'center_v': center_vu[0],
            'center_u': center_vu[1],
            'semi_a_km': 5.0,
            'range_km': 166000.0,
            'semi_b_km': 5.0,
        }
    )
    _light, body_phase = body.light_angles(
        SceneSun(illumination_angle=illumination, phase_angle=phase), (1000, 1000), _FLAT.rad_per_px
    )
    expected = math.degrees(math.acos(float(np.dot(sun, -los)) / float(np.linalg.norm(sun))))
    assert body_phase == pytest.approx(expected, abs=1.0e-9)


def test_the_scene_sun_is_at_the_bodys_own_distance() -> None:
    """A body 5.2 AU from the Sun gives the scene that Sun distance."""
    sun = np.array([0.3, -0.5, 0.4])
    sun_km = sun / np.linalg.norm(sun) * 5.2 * KM_PER_AU
    assert twin.sun_entry(sun_km, sun_scaled=True)['distance_au'] == pytest.approx(5.2, abs=1.0e-6)


def test_a_camera_without_a_sun_scale_states_no_sun_distance() -> None:
    """The Sun of a camera whose surface scale ignores the Sun distance leaves it out."""
    sun_km = np.array([0.3, -0.5, 0.4]) * KM_PER_AU
    assert 'distance_au' not in twin.sun_entry(sun_km, sun_scaled=False)


def test_a_bodyless_twin_states_the_spacecrafts_sun_distance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A star-field twin of a Neptune-distance Voyager frame states 30 AU, not the default."""
    monkeypatch.setattr(
        twin, 'observation_camera', lambda obs, config: ('voyager_iss', 'vgiss_2_nac')
    )
    monkeypatch.setattr(
        twin, 'select_twin_stars', lambda *a, **k: SimpleNamespace(stars=[], sky_counts=None)
    )
    monkeypatch.setattr(twin, 'bodies_on_detector', lambda *a, **k: [])
    monkeypatch.setattr(twin, 'undrawn_in_view', lambda *a, **k: [])
    monkeypatch.setattr(twin, 'on_axis_plate_scale_arcsec', lambda *a, **k: 1.0)
    obs = SimpleNamespace(
        data_shape_vu=(800, 800),
        texp=1.0,
        midtime=0.0,
        twin_frame_settings=lambda: SimpleNamespace(filter_name=None, gain_state=None),
        sun_distance_au=lambda: 30.0,
        closest_planet=None,
    )
    scene = build_twin_scene(
        obs,  # type: ignore[arg-type]
        RealFrame(dataset='vgiss', image='C1205021'),
        config=DEFAULT_CONFIG,
    ).scene
    assert scene['sun']['distance_au'] == 30.0


def test_rings_seen_with_saturn_behind_the_camera_are_undrawn_with_the_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A planet behind the camera is not drawn, and the undrawn list gives the reason."""
    monkeypatch.setattr(
        twin, 'observation_camera', lambda obs, config: ('voyager_iss', 'vgiss_2_nac')
    )
    monkeypatch.setattr(
        twin, 'select_twin_stars', lambda *a, **k: SimpleNamespace(stars=[], sky_counts=None)
    )
    monkeypatch.setattr(twin, 'bodies_on_detector', lambda *a, **k: [])
    monkeypatch.setattr(twin, 'ring_planet', lambda *a, **k: 'SATURN')
    behind = twin.BodyGeometry(
        name='SATURN',
        center_km=np.array([0.0, 0.0, -1.0e5]),
        radii_km=(60268.0, 60268.0, 54364.0),
        axes=np.eye(3),
    )
    monkeypatch.setattr(twin, 'observed_bodies', lambda obs, names: [behind])
    seen: dict[str, Any] = {}
    monkeypatch.setattr(twin, 'undrawn_in_view', lambda *a, **k: seen.update(k) or [])
    monkeypatch.setattr(twin, 'on_axis_plate_scale_arcsec', lambda *a, **k: 1.0)
    obs = SimpleNamespace(
        data_shape_vu=(800, 800),
        texp=1.0,
        midtime=0.0,
        twin_frame_settings=lambda: SimpleNamespace(filter_name=None, gain_state=None),
        sun_distance_au=lambda: 9.5,
        closest_planet='Saturn',
    )
    scene = build_twin_scene(
        obs,  # type: ignore[arg-type]
        RealFrame(dataset='vgiss', image='C1205021'),
        config=DEFAULT_CONFIG,
    ).scene
    assert 'ring_system' not in scene
    assert 'bodies' not in scene
    assert 'behind the camera' in seen['reasons']['B']


def _triaxial(radii: tuple[float, float, float]) -> twin.BodyGeometry:
    """A body 1e6 km away on the optical axis, its pole toward -v, seen at longitude 0."""
    axes = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]]).T
    return twin.BodyGeometry(
        name='MIMAS', center_km=np.array([0.0, 0.0, 1.0e6]), radii_km=radii, axes=axes
    )


def test_a_bodys_semi_axes_are_its_radii() -> None:
    """Each semi-axis is a radius of the body, in km."""
    entry = body_entry(_triaxial((207.8, 196.7, 190.6)), flat=_FLAT)
    sizes = (entry['semi_a_km'], entry['semi_b_km'], entry['semi_c_km'])
    np.testing.assert_allclose(sizes, (190.6, 207.8, 196.7), atol=1.0e-9)


def test_an_off_axis_body_takes_the_distance_to_its_center_as_its_range() -> None:
    """A body 5 degrees off the axis has the range of its center's distance."""
    body = _triaxial((207.8, 196.7, 190.6))
    angle = math.radians(5.0)
    off_axis = twin.BodyGeometry(
        name=body.name,
        center_km=np.array([1.0e6 * math.sin(angle), 0.0, 1.0e6 * math.cos(angle)]),
        radii_km=body.radii_km,
        axes=body.axes,
    )
    entry = body_entry(off_axis, flat=_FLAT)
    assert entry['range_km'] == pytest.approx(1.0e6, rel=1.0e-9)
    assert entry['semi_b_km'] == pytest.approx(207.8)


def test_a_small_moon_keeps_its_radii() -> None:
    """A 0.3 km moon 1e9 km away keeps its semi-axes of 0.3 km."""
    body = twin.BodyGeometry(
        name='AEGAEON',
        center_km=np.array([0.0, 0.0, 1.0e9]),
        radii_km=(0.3, 0.3, 0.3),
        axes=_triaxial((1.0, 1.0, 1.0)).axes,
    )
    entry = body_entry(body, flat=_FLAT)
    assert entry['semi_c_km'] == pytest.approx(0.3)


def test_a_planet_keeps_its_radius() -> None:
    """A planet's semi-axis is its radius in km."""
    radius_km = 100000.49 * 1.0e6 * _FLAT.rad_per_px
    body = twin.BodyGeometry(
        name='SATURN',
        center_km=np.array([0.0, 0.0, 1.0e6]),
        radii_km=(radius_km, radius_km, radius_km),
        axes=_triaxial((1.0, 1.0, 1.0)).axes,
    )
    assert body_entry(body, flat=_FLAT)['semi_a_km'] == pytest.approx(radius_km)


def test_a_triaxial_body_states_its_turn_about_the_pole() -> None:
    """A body with unequal equatorial radii carries the sub-observer longitude."""
    assert 'sub_observer_lon_deg' in body_entry(_triaxial((207.8, 196.7, 190.6)), flat=_FLAT)


def test_a_body_round_about_its_pole_leaves_the_longitude_out() -> None:
    """A body with equal equatorial radii draws the same at any turn about its pole."""
    assert 'sub_observer_lon_deg' not in body_entry(
        _triaxial((60268.0, 60268.0, 54364.0)), flat=_FLAT
    )


_BODY_FRAME = {'dataset': 'coiss_saturn', 'image': 'N1488823805'}
# The limb targets are set before measuring: the warp resamples the drawing once, and the
# flat camera places a body by the same line of sight oops gives the navigator.
_LIMB_TOLERANCE_PX = 0.1
# The fitted center and size of the drawn limb against oops's true coverage.
_FIT_TOLERANCE_PX = 0.03
_LIMB_DIRECTIONS = 36
_LIMB_STEP_PX = 0.01
# The pixels within this distance of the limb are sampled finely for the predicted limb.
_LIMB_BAND_PX = 4.0
# The twin's own render oversampling, and the finer grid taken as oops's true coverage.
_DRAWN_SUBSAMPLES = 4
_TRUE_SUBSAMPLES = 8


@pytest.fixture(scope='module')
def body_twin() -> tuple[Any, dict[str, Any]]:
    """The real Dione frame and its twin's scene, without a planted error."""
    real = load_real_frame(RealFrame(**_BODY_FRAME), config=DEFAULT_CONFIG)
    scene = build_twin_scene(real, RealFrame(**_BODY_FRAME), config=DEFAULT_CONFIG).scene
    return real, scene


def _uniform_disc(scene: dict[str, Any]) -> dict[str, Any]:
    """A copy of a twin scene whose bodies are flat discs, without stars or artifacts.

    The Lommel-Seeliger law at phase 0 lights every point of a disc alike, so a pixel's
    value is the body's coverage of it, and the limb lies where that coverage is one half.
    The drawing is made at oversampling 4, set here because a scene without a PSF would
    render at 1, so the coverage of each pixel comes from 4 x 4 points.
    """
    measured = copy.deepcopy(scene)
    measured['oversample'] = _DRAWN_SUBSAMPLES
    measured['stars'] = []
    measured.pop('artifacts')
    measured['sun'] = {'illumination_angle': 0.0, 'phase_angle': 0.0}
    for body in measured['bodies']:
        body.update(photometric_law='lommel_seeliger', limb_roughness_rms=0.0)
    return measured


def _predicted_limb_coverage(
    real: Any, name: str, center_vu: np.ndarray, *, subsamples: int
) -> np.ndarray:
    """The body's coverage of each pixel as oops sees it through the real camera model.

    Each pixel near the limb is sampled on a grid of ``subsamples`` x ``subsamples`` points,
    each point on the body where oops's line of sight through it meets the body, as the
    body model's backplanes find it; a pixel well inside the limb is covered and one well
    outside is not.
    """
    shape = (int(real.data_shape_vu[0]), int(real.data_shape_vu[1]))
    rows, cols = np.mgrid[0 : shape[0], 0 : shape[1]]
    distance = np.hypot(rows + 0.5 - center_vu[0], cols + 0.5 - center_vu[1])
    # The probe along the u axis bounds the limb radius to a pixel for the annulus.
    radius = _limb_radius_along_u(real, name, center_vu)
    coverage = (distance < radius - _LIMB_BAND_PX).astype(np.float64)
    band = np.flatnonzero(np.abs(distance - radius).ravel() <= _LIMB_BAND_PX)
    offsets = (np.arange(subsamples) + 0.5) / subsamples
    sub_v, sub_u = (axis.ravel() for axis in np.meshgrid(offsets, offsets, indexing='ij'))
    band_v, band_u = np.divmod(band, shape[1])
    v = (band_v[:, np.newaxis] + sub_v).ravel()
    u = (band_u[:, np.newaxis] + sub_u).ravel()
    backplane = Backplane(real, Meshgrid(real.fov, np.stack([u, v], axis=-1)))
    hit = np.asarray(backplane.where_intercepted(name).vals, dtype=np.float64).ravel()
    coverage.ravel()[band] = hit.reshape(band.size, -1).mean(axis=1)
    return np.asarray(coverage, dtype=np.float64)


def _limb_radius_along_u(real: Any, name: str, center_vu: np.ndarray) -> float:
    """The limb's distance from a center along +u, bisected with oops to 1e-3 px."""
    low, high = 0.0, 1000.0
    while high - low > 1.0e-3:
        middle = (low + high) / 2.0
        point = np.array([[center_vu[1] + middle, center_vu[0]]])
        backplane = Backplane(real, Meshgrid(real.fov, point))
        if bool(np.asarray(backplane.where_intercepted(name).vals).ravel()[0]):
            low = middle
        else:
            high = middle
    return (low + high) / 2.0


def _drawn_limb_radii(image: np.ndarray, center_vu: np.ndarray, *, level: float) -> np.ndarray:
    """The distance from a center to where the image falls through ``level`` in each direction."""
    angles = np.linspace(0.0, 2.0 * math.pi, _LIMB_DIRECTIONS, endpoint=False)
    radii = np.arange(0.0, 200.0, _LIMB_STEP_PX)
    found = np.empty(_LIMB_DIRECTIONS)
    for index, angle in enumerate(angles):
        vu = center_vu + radii[:, np.newaxis] * np.array([math.cos(angle), math.sin(angle)])
        # Pixel (i, j) has its center at (i + 0.5, j + 0.5) in pixel corner coordinates.
        values = map_coordinates(image, (vu - 0.5).T, order=1)
        below = int(np.flatnonzero(values < level)[0])
        fraction = (values[below - 1] - level) / (values[below - 1] - values[below])
        found[index] = radii[below - 1] + fraction * _LIMB_STEP_PX
    return found


def _fitted_center_and_size(errors: np.ndarray) -> tuple[float, float, float]:
    """The (v, u) center shift and the size change that best explain limb radius errors.

    A center shift (dv, du) moves the limb radius at angle a by dv cos a + du sin a, and a
    change of size moves it by the same amount in every direction.
    """
    angles = np.linspace(0.0, 2.0 * math.pi, _LIMB_DIRECTIONS, endpoint=False)
    terms = np.stack([np.ones_like(angles), np.cos(angles), np.sin(angles)], axis=1)
    size, shift_v, shift_u = np.linalg.lstsq(terms, errors, rcond=None)[0]
    return float(shift_v), float(shift_u), float(size)


@pytest.mark.integration
@REQUIRES_EXTERNAL_DATA
def test_a_body_twins_limb_lies_where_the_body_model_predicts_it(
    body_twin: tuple[Any, dict[str, Any]],
) -> None:
    """Without a planted error, the drawn limb matches oops's limb in placement and fit.

    The limb is found the same way in the drawing and in oops's coverage of the pixels:
    where each image falls through half its level along each of 36 directions from the
    body center.  The drawing is made at oversampling 4, so its coverage of a pixel comes
    from 4 x 4 points.  Against oops's coverage sampled on the same 4 x 4 points, the limb
    differs by at most 0.1 px, which isolates where the body is placed from the ripple
    that point sampling puts in the limb.  Against oops's true coverage, sampled on 8 x 8
    points, that ripple has a mean near zero, and the center and size fitted to the limb
    agree within 0.03 px.
    """
    real, scene = body_twin
    obs, _truth = ObsSim.from_file_with_truth('/tmp/twin.yaml', sim_params=_uniform_disc(scene))
    (body,) = scene['bodies']
    inventory = real.inventory([body['name']], return_type='full')[body['name']]
    center_vu = np.array([inventory['center_uv'][1], inventory['center_uv'][0]])
    image = np.asarray(obs.data, dtype=np.float64)
    row, col = int(center_vu[0]), int(center_vu[1])
    level = float(np.median(image[row - 20 : row + 20, col - 20 : col + 20])) / 2.0
    drawn = _drawn_limb_radii(image, center_vu, level=level)
    same_points = _drawn_limb_radii(
        _predicted_limb_coverage(real, body['name'], center_vu, subsamples=_DRAWN_SUBSAMPLES),
        center_vu,
        level=0.5,
    )
    true_coverage = _drawn_limb_radii(
        _predicted_limb_coverage(real, body['name'], center_vu, subsamples=_TRUE_SUBSAMPLES),
        center_vu,
        level=0.5,
    )
    errors = drawn - same_points
    shift_v, shift_u, size = _fitted_center_and_size(drawn - true_coverage)
    print(
        f'limb error over {_LIMB_DIRECTIONS} directions: largest {np.max(np.abs(errors)):.4f} px, '
        f'mean {np.mean(errors):+.4f} px; against true coverage: center '
        f'({shift_v:+.4f}, {shift_u:+.4f}) px, size {size:+.4f} px'
    )
    assert float(np.max(np.abs(errors))) <= _LIMB_TOLERANCE_PX
    assert abs(shift_v) <= _FIT_TOLERANCE_PX
    assert abs(shift_u) <= _FIT_TOLERANCE_PX
    assert abs(size) <= _FIT_TOLERANCE_PX


def _navigator_view(obs: Any, body: str) -> dict[str, Any]:
    """What the navigator reads from an observation, apart from its pixels."""
    inventory = obs.inventory([body], return_type='full')[body]
    return {
        'class': type(obs).__name__,
        'midtime': float(obs.midtime),
        'texp': float(obs.texp),
        'shape': tuple(obs.data_shape_vu),
        'closest_planet': obs.closest_planet,
        'candidates': tuple(obs.candidate_bodies(DEFAULT_CONFIG)),
        'center_uv': tuple(float(value) for value in inventory['center_uv']),
        'los': tuple(
            np.asarray(
                obs.fov.los_from_uv(Pair([[100.5, 200.5], [700.5, 900.5]])).vals, dtype=np.float64
            ).ravel()
        ),
        'camera': obs.camera,
        'star_vmag': (obs.star_min_usable_vmag(), obs.star_max_usable_vmag()),
        'saturation': obs.saturation_level(),
        'mask': np.asarray(obs.extfov_data_sensor_mask()).tobytes(),
        'label': repr(sorted(obs.dict.items())),
    }


@pytest.mark.integration
@REQUIRES_EXTERNAL_DATA
def test_a_body_twin_changes_only_the_pixels_the_navigator_reads(
    body_twin: tuple[Any, dict[str, Any]],
) -> None:
    """The navigator reads the real frame's geometry, label, and settings from the twin."""
    real, scene = body_twin
    obs = ObsSim.from_file('/tmp/twin.yaml', sim_params=scene)
    name = scene['bodies'][0]['name']
    assert _navigator_view(obs, name) == _navigator_view(real, name)


@pytest.mark.integration
@REQUIRES_EXTERNAL_DATA
def test_the_pixels_are_the_only_thing_a_body_twin_does_not_share(
    body_twin: tuple[Any, dict[str, Any]],
) -> None:
    """The twin's pixels are its own drawing, unlike the real frame's."""
    real, scene = body_twin
    obs = ObsSim.from_file('/tmp/twin.yaml', sim_params=scene)
    assert not np.array_equal(obs.data, real.data)


@pytest.mark.integration
@REQUIRES_EXTERNAL_DATA
def test_moving_a_body_in_the_scene_moves_only_its_drawing(
    body_twin: tuple[Any, dict[str, Any]],
) -> None:
    """An edited body changes the pixels and leaves the rest of the navigator's inputs alone."""
    _real, scene = body_twin
    moved = copy.deepcopy(scene)
    moved['bodies'][0]['center_v'] += 5.0
    obs = ObsSim.from_file('/tmp/twin.yaml', sim_params=scene)
    edited = ObsSim.from_file('/tmp/twin_moved.yaml', sim_params=moved)
    name = scene['bodies'][0]['name']
    assert not np.array_equal(obs.data, edited.data)
    assert _navigator_view(edited, name) == _navigator_view(obs, name)


@pytest.mark.integration
@REQUIRES_EXTERNAL_DATA
def test_a_body_twin_renders_byte_for_byte_again(body_twin: tuple[Any, dict[str, Any]]) -> None:
    """The same scene file and seed give the same image twice."""
    _real, scene = body_twin
    first = ObsSim.from_file('/tmp/twin.yaml', sim_params=copy.deepcopy(scene))
    second = ObsSim.from_file('/tmp/twin.yaml', sim_params=copy.deepcopy(scene))
    assert np.asarray(first.data).tobytes() == np.asarray(second.data).tobytes()


_RING_FRAME = {'dataset': 'coiss_saturn', 'image': 'N1867601758'}


@pytest.fixture(scope='module')
def ring_twin() -> tuple[Any, twin.TwinScene]:
    """The real ring frame N1867601758, whose planet is far off the detector, and its twin."""
    real = load_real_frame(RealFrame(**_RING_FRAME), config=DEFAULT_CONFIG)
    return real, build_twin_scene(real, RealFrame(**_RING_FRAME), config=DEFAULT_CONFIG)


@REQUIRES_EXTERNAL_DATA
@pytest.mark.integration
def test_a_ring_twin_draws_its_planet_though_the_planet_is_off_the_detector(
    ring_twin: tuple[Any, twin.TwinScene],
) -> None:
    """The ring system's planet is a drawn body 2e5 px off the frame, and the scene validates."""
    _real, written = ring_twin
    planet = next(body for body in written.scene['bodies'] if body['name'] == 'SATURN')
    assert planet['center_u'] > 1.0e5
    assert written.scene['ring_system']['planet'] == 'SATURN'
    validate_sim_params(written.scene)


@REQUIRES_EXTERNAL_DATA
@pytest.mark.integration
def test_the_ring_openings_equals_the_planets_own_sub_observer_latitude(
    ring_twin: tuple[Any, twin.TwinScene],
) -> None:
    """The opening angle read from oops's ring frame is the planet's own sub-observer latitude.

    Saturn's ring pole is the planet's pole, so the two readings of the angle agree to 5
    millidegrees.  The residual comes from the plane fitted to oops's ring points, whose
    normal differs from oops's pole by tens of microradians.  The planet's rotation about
    the line of sight is not compared.  The planet's frame turns the optical axis onto the
    line of sight by the shortest rotation.  The ring plane's node is measured another
    way, so the two rotations differ by a turn that grows with the planet's distance from
    the optical axis.
    """
    real, written = ring_twin
    flat = FlatCamera.of_scene(written.scene)
    own = body_entry(twin.observed_bodies(real, ['SATURN'])[0], flat=flat)
    opening = written.scene['ring_system']['geometry']['opening_deg_obs']
    assert opening == pytest.approx(own['sub_observer_lat_deg'], abs=5e-3)


@REQUIRES_EXTERNAL_DATA
@pytest.mark.integration
def test_the_ring_planes_light_time_is_its_range_over_the_speed_of_light(
    ring_twin: tuple[Any, twin.TwinScene],
) -> None:
    """The light time from the ring center is its distance over c, to 1 part in 10,000.

    The plane's range is the distance to the fitted origin, a few km from the planet's
    apparent center, so the two agree to a few parts in a million.
    """
    real, written = ring_twin
    flat = FlatCamera.of_scene(written.scene)
    plane = twin.observed_ring_plane(real, 'SATURN', flat=flat)
    speed_of_light_km_s = 299792.458
    assert plane.light_time_s == pytest.approx(plane.range_km / speed_of_light_km_s, rel=1e-4)


#: The radii of the Encke gap's edges, from the navigator's ring catalog, in km.
_ENCKE_EDGES_KM = (133423.23793, 133744.84)
#: How far a catalog edge drawn by the twin may lie from the production ring model's, in
#: pixels.
_EDGE_PLACEMENT_TOLERANCE_PX = 0.1
#: How far the crossing of half an Encke edge's full step may lie from the production ring
#: model's radius, in pixels.
_FULL_STEP_TOLERANCE_PX = 0.25


@dataclass(frozen=True)
class _EdgeMeasurement:
    """An edge's residuals, in pixels, and how many rows the clip removed.

    Parameters:
        residuals: One residual for each row (or column) kept.
        clipped: The number of rows that reached the clip level and were dropped.
    """

    residuals: list[float]
    clipped: int

    @property
    def kept(self) -> int:
        """The number of rows kept by the measurement."""
        return len(self.residuals)


def _clip_level(scene: dict[str, Any], real: Any) -> Any:
    """The value read by a clipped pixel of the scene's render, in the frame's units, per pixel.

    A pixel clips at the full well or at the ADC ceiling, whichever is lower.  A
    calibrated frame maps that DN to I/F as the render does.
    """
    dp = resolve_render_settings(parse_scene(scene)).detector
    rows, cols = (int(n) for n in real.data_shape_vu)
    ceiling_dn = min(
        float(dp.saturation_dn), dp.bias_dn + dp.full_well_e * dp.binning**2 / dp.gain_e_per_dn
    )
    mapping = calibration_map(dp, size_u=cols)
    level = ceiling_dn if mapping is None else mapping.to_if(np.full(cols, ceiling_dn))
    return np.broadcast_to(level, (rows, cols))


def _edge_residuals_px(
    image: Any,
    radius_km: Any,
    edge_km: float,
    *,
    axis: int,
    min_gradient: float,
    clip_level: Any,
) -> _EdgeMeasurement:
    """Where the rendered edge crosses its half level, as pixels from the model's radius.

    Each row (``axis`` 1) or column (``axis`` 0) gives one residual.  The crossing of the
    half level between the edge's two sides is found by linear interpolation.  The model's
    radius is read at the crossing, and its difference from the edge's radius is converted
    to pixels by the local gradient.

    The detector clips a bright plateau at the full well or the ADC ceiling.  The half
    level of a clipped plateau is lower than the edge's true half level, so the crossing
    moves toward the dark side of the edge, and the row does not measure where the edge
    was drawn.  A row is therefore dropped, and counted in ``clipped``, when a pixel near
    the edge reaches ``clip_level``.  That array has the image's dimensions and holds the
    value read by a clipped pixel.  On the A ring's outer edge in ``N1492091163``, drawn
    at a factor of 1, every row clips, and the clip moves the median crossing outward by
    0.41 px.
    """
    gradient = np.gradient(radius_km, axis=axis)
    residuals: list[float] = []
    clipped = 0
    for k in range(10, image.shape[1 - axis] - 10):
        line = image[:, k] if axis == 0 else image[k, :]
        radius = radius_km[:, k] if axis == 0 else radius_km[k, :]
        slope = gradient[:, k] if axis == 0 else gradient[k, :]
        near = np.flatnonzero(np.abs(radius - edge_km) < 3.0 * np.abs(slope).clip(1e-9))
        if near.size < 2 or np.abs(slope[near]).min() < min_gradient:
            continue
        low, high = max(int(near.min()) - 4, 0), min(int(near.max()) + 5, line.size)
        segment = line[low:high]
        if segment.max() - segment.min() < 1e-3 * np.abs(image).max():
            continue
        clip_line = clip_level[:, k] if axis == 0 else clip_level[k, :]
        if np.any(segment >= clip_line[low:high] * (1.0 - 1e-6)):
            clipped += 1
            continue
        centered = segment - 0.5 * (np.percentile(segment, 5) + np.percentile(segment, 95))
        # A sample at the half level is a crossing, and a run of them is one crossing.
        sign = np.sign(centered)
        crossings: list[float] = []
        j = 0
        while j < sign.size - 1:
            if sign[j] != 0.0 and sign[j] * sign[j + 1] < 0.0:
                crossings.append(j + centered[j] / (centered[j] - centered[j + 1]))
            elif sign[j] != 0.0 and sign[j + 1] == 0.0:
                end = j + 1
                while end < sign.size - 1 and sign[end + 1] == 0.0:
                    end += 1
                if end < sign.size - 1 and sign[end + 1] != sign[j]:
                    crossings.append(0.5 * (j + 1 + end))
                j = end
            j += 1
        if len(crossings) != 1:
            continue
        at = int(crossings[0])
        frac = crossings[0] - at
        at += low
        model_km = radius[at] * (1.0 - frac) + radius[at + 1] * frac
        local = slope[at] * (1.0 - frac) + slope[at + 1] * frac
        residuals.append(float((model_km - edge_km) / abs(local)))
    return _EdgeMeasurement(residuals, clipped)


def _full_step_residuals_px(
    image: Any, radius_km: Any, edge_km: float, *, ring_side: float
) -> list[float]:
    """Where each row crosses half of an edge's full step, as pixels from the model's radius.

    The full step runs from the gap's level to the ring's level.  The gap's level is the
    median from 5 to 15 km inside the gap.  The ring's level is the median from 20 to 30
    km outside the edge.  The crossing is the first sample above half the step, coming
    from the gap, found by linear interpolation.  Its distance from the edge's radius is
    converted to pixels by the local gradient along the row.

    Parameters:
        image: The rendered image.
        radius_km: The model's ring radius at each pixel, in km.
        edge_km: The edge's radius, in km.
        ring_side: 1 when the ring lies outward of the edge, and -1 when it lies inward.

    Returns:
        One residual for each row that has samples in both spans.  A residual is positive
        toward the ring.
    """
    gradient = np.abs(np.gradient(radius_km, axis=1))
    residuals: list[float] = []
    for k in range(10, image.shape[0] - 10):
        distance = (radius_km[k] - edge_km) * ring_side
        gap = (distance > -15.0) & (distance < -5.0)
        ring = (distance > 20.0) & (distance < 30.0)
        if gap.sum() < 3 or ring.sum() < 3:
            continue
        half = 0.5 * (float(np.median(image[k][gap])) + float(np.median(image[k][ring])))
        order = np.argsort(distance)
        span = (distance[order] > -15.0) & (distance[order] < 30.0)
        along = distance[order][span]
        values = image[k][order][span]
        slope = gradient[k][order][span]
        above = np.flatnonzero(values > half)
        if above.size == 0 or above[0] == 0:
            continue
        j = int(above[0])
        crossing = along[j - 1] + (half - values[j - 1]) * (along[j] - along[j - 1]) / (
            values[j] - values[j - 1]
        )
        residuals.append(float(crossing / slope[j]))
    return residuals


def _synthetic_edge(rows: int = 60) -> tuple[Any, Any]:
    """A radius ramp over 24 columns and 60 rows (40 are read), with an edge at 12.5 px."""
    radius = np.tile(np.arange(24, dtype=np.float64), (rows, 1)) + 100.0
    image = np.where(radius < 112.5, 10.0, 0.0)
    return image, radius


def test_an_edge_centered_on_a_pixel_is_measured() -> None:
    """A sample exactly at the half level is the crossing, so all 40 rows read are kept."""
    image, radius = _synthetic_edge()
    image = np.where(radius < 112.0, 10.0, np.where(radius == 112.0, 5.0, 0.0))
    measured = _edge_residuals_px(
        image, radius, 112.0, axis=1, min_gradient=0.2, clip_level=np.full(image.shape, 100.0)
    )
    assert measured.kept == image.shape[0] - 20
    assert float(np.abs(measured.residuals).max()) < 1e-9


def test_a_row_whose_plateau_reaches_the_clip_level_is_dropped_and_counted() -> None:
    """Of the 40 rows read, the 10 that reach the clip level are dropped and 30 are kept."""
    image, radius = _synthetic_edge()
    clip = np.full(image.shape, 100.0)
    clip[10:20] = 10.0
    measured = _edge_residuals_px(image, radius, 112.5, axis=1, min_gradient=0.2, clip_level=clip)
    assert measured.clipped == 10
    assert measured.kept == 30


def test_a_row_below_the_clip_level_is_measured() -> None:
    """With the clip level above the plateau every row is kept, and the edge is where drawn."""
    image, radius = _synthetic_edge()
    measured = _edge_residuals_px(
        image, radius, 112.5, axis=1, min_gradient=0.2, clip_level=np.full(image.shape, 100.0)
    )
    assert measured.clipped == 0
    assert measured.kept == image.shape[0] - 20
    assert float(np.median(measured.residuals)) == pytest.approx(0.0, abs=1e-9)


@pytest.fixture(scope='module')
def ring_edge_render(ring_twin: tuple[Any, twin.TwinScene]) -> tuple[Any, Any, Any]:
    """The twin's drawing of the Encke gap, the model's radius, and the clip level.

    The twin is the zero-offset twin cut down to its A sheet and catalog gaps, without
    stars, PSF, or noise.  The model's radius is oops's ring radius at the real frame's
    pixels, in km.
    """
    real, _written = ring_twin
    frame = RealFrame(**_RING_FRAME)
    scene = build_twin_scene(real, frame, config=DEFAULT_CONFIG, ring_factors={'A': 1.0}).scene
    scene['stars'] = []
    scene['artifacts'] = {'instrument_defaults': False}
    image, _meta = render_navigated_frame(scene, real)
    rows, cols = (int(n) for n in real.data_shape_vu)
    v, u = np.mgrid[0:rows, 0:cols].astype(np.float64)
    ring_key = real.oops_ring_key('SATURN')
    radius = Backplane(real, Meshgrid(real.fov, np.stack([u + 0.5, v + 0.5], axis=-1))).ring_radius(
        ring_key
    )
    return image, np.asarray(radius.vals, dtype=np.float64), _clip_level(scene, real)


@pytest.fixture(scope='module')
def ring_edge_placement(ring_edge_render: tuple[Any, Any, Any]) -> dict[float, _EdgeMeasurement]:
    """Each Encke edge's residuals, in pixels, as drawn in the twin.

    A residual is the drawn edge's distance from oops's ring radius at the real frame's
    pixels.
    """
    image, radius, clip = ring_edge_render
    return {
        edge: _edge_residuals_px(image, radius, edge, axis=1, min_gradient=0.2, clip_level=clip)
        for edge in _ENCKE_EDGES_KM
    }


@REQUIRES_EXTERNAL_DATA
@pytest.mark.integration
@pytest.mark.parametrize('edge_km', _ENCKE_EDGES_KM)
def test_a_catalog_edge_the_twin_draws_lies_where_the_ring_model_predicts_it(
    ring_edge_placement: dict[float, _EdgeMeasurement], edge_km: float
) -> None:
    """The Encke gap's edges, drawn from the catalog, are within 0.1 px of the model's."""
    measured = ring_edge_placement[edge_km]
    assert measured.kept > 500
    assert abs(float(np.median(measured.residuals))) <= _EDGE_PLACEMENT_TOLERANCE_PX


@REQUIRES_EXTERNAL_DATA
@pytest.mark.integration
@pytest.mark.parametrize(
    ('edge_km', 'ring_side'), [(_ENCKE_EDGES_KM[0], -1.0), (_ENCKE_EDGES_KM[1], 1.0)]
)
def test_a_catalog_edge_crosses_half_its_full_step_where_the_ring_model_predicts_it(
    ring_edge_render: tuple[Any, Any, Any], edge_km: float, ring_side: float
) -> None:
    """Each Encke edge crosses half its full step within 0.25 px of the model's radius.

    The full step runs from the gap's level to the ring's level beyond the gap's window,
    which reaches about 11 km outside the edge.  If the ring inside the window were drawn
    darker than the ring beyond it, the crossing would move into the ring.
    """
    image, radius, _clip = ring_edge_render
    residuals = _full_step_residuals_px(image, radius, edge_km, ring_side=ring_side)
    assert len(residuals) > 500
    assert abs(float(np.median(residuals))) <= _FULL_STEP_TOLERANCE_PX


@REQUIRES_EXTERNAL_DATA
@pytest.mark.integration
def test_the_encke_edges_lie_where_the_ring_model_predicts_them_on_a_wide_frame() -> None:
    """On a frame 51 km per pixel across, a flat sheet puts both edges within 0.1 px.

    The sheet is one level, so the table's own structure beside the gap does not move the
    measured edge.  The frame is ``N1747232897``, which shows all of the main rings.
    """
    frame = RealFrame(dataset='coiss_saturn', image='N1747232897')
    real = load_real_frame(frame, config=DEFAULT_CONFIG)
    scene = build_twin_scene(real, frame, config=DEFAULT_CONFIG, ring_factors={'A': 1.0}).scene
    scene['stars'] = []
    scene['artifacts'] = {'instrument_defaults': False}
    system = scene['ring_system']
    system['features'] = [f for f in system['features'] if not f['name'].endswith('-LOW')]
    for feature in system['features']:
        if feature['name'].startswith('SHEET'):
            feature['tau'] = 2.0
            for point in feature['profile']:
                point['level'] = 1.0
    image, _meta = render_navigated_frame(scene, real)
    rows, cols = (int(n) for n in real.data_shape_vu)
    v, u = np.mgrid[0:rows, 0:cols].astype(np.float64)
    ring_key = real.oops_ring_key('SATURN')
    assert ring_key is not None
    radius = Backplane(real, Meshgrid(real.fov, np.stack([u + 0.5, v + 0.5], axis=-1))).ring_radius(
        ring_key
    )
    values = np.asarray(radius.vals, dtype=np.float64)
    for edge in _ENCKE_EDGES_KM:
        measured = _edge_residuals_px(
            image, values, edge, axis=1, min_gradient=0.2, clip_level=_clip_level(scene, real)
        )
        assert measured.kept > 200
        assert abs(float(np.median(measured.residuals))) <= _EDGE_PLACEMENT_TOLERANCE_PX


@REQUIRES_EXTERNAL_DATA
@pytest.mark.integration
def test_an_eccentric_catalog_edge_lies_where_the_ring_model_predicts_it() -> None:
    """The eccentric inner edge of the Maxwell ringlet lies where the model predicts it.

    The median residual is within 0.1 px, and 90 percent of rows lie within 0.3 px.

    The frame is ``N1467344214``, 0.18 km per pixel across the C ring, where the catalog's
    longitudes, which count from the ring frame's x axis, differ from the scene's by 19
    degrees.  The model's radius is oops's ring radius moved by the edge's eccentricity,
    from the catalog's epoch to the light's departure from each ring point, as in the
    production ring model.
    """
    frame = RealFrame(dataset='coiss_saturn', image='N1467344214')
    real = load_real_frame(frame, config=DEFAULT_CONFIG)
    scene = build_twin_scene(real, frame, config=DEFAULT_CONFIG, ring_factors={'C': 1.0}).scene
    scene['stars'] = []
    scene['artifacts'] = {'instrument_defaults': False}
    system = scene['ring_system']
    system['features'] = [f for f in system['features'] if not f['name'].endswith('-LOW')]
    image, _meta = render_navigated_frame(scene, real)
    rows, cols = (int(n) for n in real.data_shape_vu)
    v, u = np.mgrid[0:rows, 0:cols].astype(np.float64)
    backplane = Backplane(real, Meshgrid(real.fov, np.stack([u + 0.5, v + 0.5], axis=-1)))
    ring_key = real.oops_ring_key('SATURN')
    assert ring_key is not None
    catalog = catalog_ring_features(
        'SATURN',
        time=float(real.midtime),
        ringlet_tau=1.0,
        gap_tau=1.0,
        edge_tau=1.0,
        config=DEFAULT_CONFIG,
    )
    orbit = next(f for f in catalog.features if f['name'] == 'MAXWELL_RINGLET')['orbit']
    seconds_per_day = 86400.0
    radius = backplane.radial_mode(
        backplane.standardize_backplane_key(backplane.ring_radius(ring_key)),
        1,
        catalog.ring_epoch,
        orbit['ae_km'],
        math.radians(orbit['long_peri_deg']),
        math.radians(orbit['rate_peri_deg_per_day']) / seconds_per_day,
        a0=orbit['a_km'],
    )
    values = np.asarray(radius.vals, dtype=np.float64)
    measured = _edge_residuals_px(
        image,
        np.nan_to_num(values, nan=0.0),
        orbit['a_km'],
        axis=1,
        min_gradient=0.02,
        clip_level=_clip_level(scene, real),
    )
    assert measured.kept > 500
    assert abs(float(np.median(measured.residuals))) <= _EDGE_PLACEMENT_TOLERANCE_PX
    assert float(np.percentile(np.abs(measured.residuals), 90)) <= 3.0 * (
        _EDGE_PLACEMENT_TOLERANCE_PX
    )


@REQUIRES_EXTERNAL_DATA
@pytest.mark.integration
def test_a_ring_twin_scene_is_the_same_twice(ring_twin: tuple[Any, twin.TwinScene]) -> None:
    """The same frame, offset, and ring factors give the same scene, key for key."""
    real, _written = ring_twin
    frame = RealFrame(**_RING_FRAME)
    first = build_twin_scene(real, frame, config=DEFAULT_CONFIG, ring_factors={'A': 0.5})
    second = build_twin_scene(real, frame, config=DEFAULT_CONFIG, ring_factors={'A': 0.5})
    assert first.scene == second.scene


@REQUIRES_EXTERNAL_DATA
@pytest.mark.integration
def test_a_ring_twin_renders_byte_for_byte_again(ring_twin: tuple[Any, twin.TwinScene]) -> None:
    """The same frame, offset, and ring factors give the same image bytes twice."""
    real, _written = ring_twin
    frame = RealFrame(**_RING_FRAME)
    images = []
    for _ in range(2):
        scene = build_twin_scene(
            real,
            frame,
            config=DEFAULT_CONFIG,
            planted_offset_vu=_PLANTED_OFFSET,
            ring_factors={'A': 0.5},
        ).scene
        scene['scene_name'] = 'twin_ring_bytes'
        scene['schema_version'] = 2
        obs = ObsSim.from_file('/tmp/twin_ring_bytes.yaml', sim_params=scene)
        images.append(np.asarray(obs.data).tobytes())
    assert len(images[0]) > 0
    assert images[0] == images[1]


@REQUIRES_EXTERNAL_DATA
@pytest.mark.integration
def test_a_ring_twin_with_a_planted_offset_is_navigated_back_to_it() -> None:
    """The twin of a real ring frame, planted at (5, -3) px, navigates back to that offset."""
    frame = RealFrame(**_RING_FRAME)
    real = load_real_frame(frame, config=DEFAULT_CONFIG)
    scene = build_twin_scene(
        real, frame, config=DEFAULT_CONFIG, planted_offset_vu=_PLANTED_OFFSET
    ).scene
    scene['scene_name'] = 'twin_ring_test'
    scene['schema_version'] = 2
    validate_sim_params(scene)
    obs = ObsSim.from_file('/tmp/twin_ring_test.yaml', sim_params=scene)
    result = NavOrchestrator(
        build_models_for_obs(obs), config=obs.config, only_models='*', only_techniques='*'
    ).navigate(obs)
    assert result.offset_px is not None
    error = math.hypot(
        result.offset_px[0] - _PLANTED_OFFSET[0], result.offset_px[1] - _PLANTED_OFFSET[1]
    )
    assert error <= _RING_RECOVERY_TOLERANCE_PX


def test_a_frame_of_an_unmeasured_filter_has_no_twin(monkeypatch: pytest.MonkeyPatch) -> None:
    """A filter without a measured DN scale refuses the twin, and the message gives the filters."""
    monkeypatch.setattr(
        twin, 'observation_camera', lambda obs, config: ('voyager_iss', 'vgiss_2_wac')
    )
    monkeypatch.setattr(twin, 'on_axis_plate_scale_arcsec', lambda *a, **k: 1.0)
    obs = SimpleNamespace(
        data_shape_vu=(800, 800),
        texp=1.0,
        midtime=0.0,
        twin_frame_settings=lambda: SimpleNamespace(filter_name='SODIUM', gain_state=None),
    )
    with pytest.raises(ValueError, match=r'SODIUM.*not cataloged.*vgiss_2_wac.*CLEAR'):
        build_twin_scene(
            obs,  # type: ignore[arg-type]
            RealFrame(dataset='vgiss', image='C1204825'),
            config=DEFAULT_CONFIG,
        )


def _stub_saturn_twin(
    monkeypatch: pytest.MonkeyPatch,
    *,
    light_time_s: float = 0.0,
    view_km: tuple[float, ...] = (100000.0, 101000.0),
    shadow_km: tuple[float, ...] = (),
) -> SimpleNamespace:
    """Stub a Voyager frame of Saturn and its rings.

    Parameters:
        monkeypatch: The fixture that stubs the twin's geometry.
        light_time_s: The ring plane's light time, in seconds.
        view_km: The ring-plane radii in view, in km.  The default is 100,000 and
            101,000 km.
        shadow_km: The radii at which the sunlight reaching Saturn's visible surface
            crosses the ring plane, in km.  The default is an empty tuple.

    Returns:
        The stub observation.
    """
    monkeypatch.setattr(
        twin, 'observation_camera', lambda obs, config: ('voyager_iss', 'vgiss_2_nac')
    )
    monkeypatch.setattr(
        twin, 'select_twin_stars', lambda *a, **k: SimpleNamespace(stars=[], sky_counts=None)
    )
    monkeypatch.setattr(twin, 'on_axis_plate_scale_arcsec', lambda *a, **k: 1.0)
    monkeypatch.setattr(twin, 'bodies_on_detector', lambda *a, **k: ['SATURN'])
    monkeypatch.setattr(twin, 'ring_planet', lambda *a, **k: 'SATURN')
    monkeypatch.setattr(twin, 'undrawn_in_view', lambda *a, **k: [])
    monkeypatch.setattr(twin, '_sun_direction', lambda *a, **k: np.array([1.0, 0.0, 0.0]))
    saturn = twin.BodyGeometry(
        name='SATURN',
        center_km=np.array([0.0, 0.0, 1.0e6]),
        radii_km=(60268.0, 60268.0, 54364.0),
        axes=np.eye(3),
    )
    monkeypatch.setattr(twin, 'observed_bodies', lambda obs, names: [saturn])
    monkeypatch.setattr(
        twin,
        'observed_ring_plane',
        lambda *a, **k: SimpleNamespace(
            planet='SATURN',
            catalog_longitude_deg=0.0,
            light_time_s=light_time_s,
            height_shift=lambda: (0.0, 0.0),
        ),
    )
    monkeypatch.setattr(
        twin, 'ring_planet_entry', lambda entry, plane, **_kw: {**entry, 'center_v': 99.0}
    )
    monkeypatch.setattr(twin, 'ring_system_entry', lambda plane: {'planet': 'SATURN'})
    monkeypatch.setattr(twin, 'ring_radii_in_view', lambda obs, **_kw: np.array(view_km))
    monkeypatch.setattr(twin, 'ring_shadow_radii', lambda obs, **_kw: np.array(shadow_km))
    return SimpleNamespace(
        data_shape_vu=(800, 800),
        texp=1.0,
        midtime=0.0,
        twin_frame_settings=lambda: SimpleNamespace(filter_name=None, gain_state=None),
        sun_distance_au=lambda: 9.5,
        closest_planet='Saturn',
    )


def test_no_surviving_ring_feature_leaves_the_planet_at_its_observed_pose(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When the twin does not draw any ring, Saturn keeps its observed body entry.

    The scene then has no ring system.
    """
    obs = _stub_saturn_twin(monkeypatch)
    scene = build_twin_scene(
        obs,  # type: ignore[arg-type]
        RealFrame(dataset='vgiss', image='C1205021'),
        config=DEFAULT_CONFIG,
        ring_factors={},
    ).scene
    assert 'ring_system' not in scene
    assert scene['bodies'][0]['center_v'] == pytest.approx(400.0)


def test_a_ring_twins_orbits_turn_to_the_lights_departure_from_the_rings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A light time of 4 s moves the scene's ring epoch 4 s past the catalog's epoch."""
    obs = _stub_saturn_twin(monkeypatch, light_time_s=4.0)
    scene = build_twin_scene(
        obs,  # type: ignore[arg-type]
        RealFrame(dataset='vgiss', image='C1205021'),
        config=DEFAULT_CONFIG,
        ring_factors={'B': 1.0},
    ).scene
    catalog = catalog_ring_features(
        'SATURN', time=0.0, ringlet_tau=1.0, gap_tau=1.0, edge_tau=1.0, config=DEFAULT_CONFIG
    )
    assert scene['ring_epoch'] == pytest.approx(catalog.ring_epoch + 4.0, abs=1e-6)


def test_a_ring_twin_keeps_the_rings_that_shadow_the_planet(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A view of 74,500 to 81,500 km keeps the table's depth near 91,000 km.

    The sunlight reaching the planet crosses the rings there.
    """
    obs = _stub_saturn_twin(
        monkeypatch, view_km=(74500.0, 81500.0), shadow_km=(90900.0, 91000.0, 91100.0)
    )
    scene = build_twin_scene(
        obs,  # type: ignore[arg-type]
        RealFrame(dataset='vgiss', image='C1205021'),
        config=DEFAULT_CONFIG,
        ring_factors={'C': 1.0},
    ).scene
    sheets = [
        feature
        for feature in scene['ring_system']['features']
        if feature['name'].startswith('SHEET-C')
    ]
    base = sheets[0]['orbit']['a_km']
    radii = np.array([base + point['offset_km'] for point in sheets[0]['profile']])
    levels = np.sum([[point['level'] for point in sheet['profile']] for sheet in sheets], axis=0)
    profile = load_saturn_tau()
    assert np.interp(91000.0, radii, levels, right=0.0) == pytest.approx(
        np.interp(91000.0, profile.radius_km, profile.tau), rel=1e-3
    )


def test_rings_out_of_view_are_drawn_for_their_shadow_on_the_planet(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When no ring is in view, the regions crossed by the sunlight take a factor of 1.

    No region is measured on the real frame, and a note says why the rings are drawn.
    """

    def measure(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError('no region is in view to measure')

    monkeypatch.setattr(twin, 'measure_ring_factors', measure)
    obs = _stub_saturn_twin(monkeypatch, view_km=(), shadow_km=(99000.0, 100000.0, 101000.0))
    written = build_twin_scene(
        obs,  # type: ignore[arg-type]
        RealFrame(dataset='vgiss', image='C1205021'),
        config=DEFAULT_CONFIG,
    )
    sheets = [
        feature
        for feature in written.scene['ring_system']['features']
        if feature['name'].startswith('SHEET-B')
    ]
    base = sheets[0]['orbit']['a_km']
    radii = np.array([base + point['offset_km'] for point in sheets[0]['profile']])
    assert radii.min() <= 99000.0
    assert radii.max() >= 101000.0
    assert (
        'no drawable ring of SATURN is in view, and the rings are drawn at their packaged '
        'albedo for their shadow on the planet alone'
    ) in written.notes


def _measured_twin(monkeypatch: pytest.MonkeyPatch, brightness: RingBrightness) -> Any:
    """The twin of a stub frame of Saturn's B ring and Cassini Division, from 117,000 to
    118,000 km, whose fit returns ``brightness``."""
    monkeypatch.setattr(twin, 'measure_ring_factors', lambda *_a, **_kw: brightness)
    obs = _stub_saturn_twin(monkeypatch, view_km=(117000.0, 118000.0))
    return build_twin_scene(
        obs,  # type: ignore[arg-type]
        RealFrame(dataset='vgiss', image='C1205021'),
        config=DEFAULT_CONFIG,
    )


def _sheet_albedo(written: Any, region: str) -> float:
    """The largest albedo of a region's sheets in a written twin."""
    return max(
        float(feature['albedo'])
        for feature in written.scene['ring_system']['features']
        if feature['name'].startswith(f'SHEET-{region}')
    )


def test_an_unmeasured_region_is_drawn_at_the_median_of_the_measured_factors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the B ring measured at 0.5 and the Cassini Division unmeasured, both are drawn
    at 0.5, and a note gives the reason."""
    measured = _measured_twin(
        monkeypatch,
        RingBrightness(
            factors={'B': 0.5}, reasons={'CD': 'it has 3 clean pixels'}, pixels={'B': 900}
        ),
    )
    packaged = _measured_twin(
        monkeypatch,
        RingBrightness(factors={'B': 1.0, 'CD': 1.0}, reasons={}, pixels={'B': 900, 'CD': 900}),
    )
    assert _sheet_albedo(measured, 'CD') == pytest.approx(0.5 * _sheet_albedo(packaged, 'CD'))
    assert any(
        note.startswith('ring region CD is not measured (it has 3 clean pixels)')
        for note in measured.notes
    )


def test_a_frame_without_a_measured_region_draws_its_rings_at_the_packaged_albedo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fit that does not measure any region draws every region at a factor of 1.

    A ring in front of the planet's disc has no clean pixel, so its region is drawn at a
    factor of 1.
    """
    unmeasured = _measured_twin(
        monkeypatch,
        RingBrightness(
            factors={},
            reasons={'B': 'it has 0 clean pixels', 'CD': 'it has 0 clean pixels'},
            pixels={},
        ),
    )
    packaged = _measured_twin(
        monkeypatch,
        RingBrightness(factors={'B': 1.0, 'CD': 1.0}, reasons={}, pixels={'B': 900, 'CD': 900}),
    )
    assert _sheet_albedo(unmeasured, 'B') == pytest.approx(_sheet_albedo(packaged, 'B'))


def test_a_planet_under_the_rings_shadow_draws_its_rings_with_none_in_view(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Saturn's rings are drawn when the sunlight reaching its lit surface crosses them."""
    monkeypatch.setattr(twin, 'ring_radii_in_view', lambda obs, **_kw: np.array([300000.0]))
    monkeypatch.setattr(twin, 'ring_shadow_radii', lambda obs, **_kw: np.array([100000.0]))
    obs = SimpleNamespace(closest_planet='Saturn')
    assert twin.ring_planet(obs, DEFAULT_CONFIG) == 'SATURN'  # type: ignore[arg-type]


def test_a_planet_outside_the_rings_shadow_with_none_in_view_draws_no_rings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without a ring in view or a crossing of the main rings, no rings are drawn."""
    monkeypatch.setattr(twin, 'ring_radii_in_view', lambda obs, **_kw: np.array([300000.0]))
    monkeypatch.setattr(twin, 'ring_shadow_radii', lambda obs, **_kw: np.array([150000.0]))
    obs = SimpleNamespace(closest_planet='Saturn')
    assert twin.ring_planet(obs, DEFAULT_CONFIG) is None  # type: ignore[arg-type]


_SHADOW_FRAME = {'dataset': 'coiss_saturn', 'image': 'N1485648039'}


@REQUIRES_EXTERNAL_DATA
@pytest.mark.integration
def test_a_saturn_close_up_under_the_ring_shadow_draws_the_shadow() -> None:
    """The twin of N1485648039 darkens the planet where the rings' shadow falls.

    The frame shows Saturn's northern hemisphere from 0.08 degrees below the ring plane.
    Every main ring lies outside the frame.  The sunlight reaching the lit surface crosses
    the ring plane from 97,000 to 141,000 km, through the B ring and the A ring.  Over the
    planet's lit pixels in the twin drawn without rings, the median ratio of the twin to
    that drawing is 0.22.
    """
    real = load_real_frame(RealFrame(**_SHADOW_FRAME), config=DEFAULT_CONFIG)
    written = build_twin_scene(real, RealFrame(**_SHADOW_FRAME), config=DEFAULT_CONFIG)
    bare_scene = copy.deepcopy(written.scene)
    bare_scene.pop('ring_system')
    bare_scene.pop('ring_epoch')
    shaded = np.asarray(
        ObsSim.from_file('/tmp/twin.yaml', sim_params=copy.deepcopy(written.scene)).data,
        dtype=np.float64,
    )
    bare = np.asarray(
        ObsSim.from_file('/tmp/twin.yaml', sim_params=bare_scene).data, dtype=np.float64
    )
    lit = bare > 0.5 * np.median(bare)
    assert float(np.median(shaded[lit] / bare[lit])) < 0.5
