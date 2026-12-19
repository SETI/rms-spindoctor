"""A simulated twin: the scene-to-frame check, the flat camera, and the camera map.

The check is a pure function of plain values, and the camera map's tests build their
own oops fields of view, so none of them needs real data.  The one integration test
draws a real Cassini frame's stars into a twin and finds each where the production star
model predicts it on the real frame.
"""

import math
from types import SimpleNamespace
from typing import Any, ClassVar

import numpy as np
import pytest
from oops import Event, Vector3
from oops.fov import FlatFOV, PolynomialFOV
from tests.config import REQUIRES_EXTERNAL_DATA
from tests.spindoctor.sim.scenes import frame_scene

import spindoctor.obs
from spindoctor.config import DEFAULT_CONFIG
from spindoctor.nav_model.stars.nav_model_stars import NavModelStars
from spindoctor.obs import sim_real_frame
from spindoctor.obs.obs_inst_cassini_iss import ObsCassiniISS
from spindoctor.obs.obs_inst_sim import ObsSim
from spindoctor.obs.sim_real_frame import (
    FlatCamera,
    TwinCameraMap,
    frame_differences,
    load_real_frame,
    planted_turn,
    scene_camera,
)
from spindoctor.sim.render.roll import turn_vector
from spindoctor.sim.scene.truth import RealFrame

_NAC = ('cassini_iss_calib', 'nac')


def _differences(**changes: object) -> list[str]:
    """The differences of a scene that matches its frame, with some values changed."""
    values: dict[str, object] = {
        'scene_camera': _NAC,
        'observation_camera': _NAC,
        'scene_shape_vu': (1024, 1024),
        'observation_shape_vu': (1024, 1024),
        'scene_binning': 1,
        'observation_binning': 1,
    }
    values.update(changes)
    return frame_differences(**values)  # type: ignore[arg-type]


def test_a_scene_that_describes_its_frame_has_no_differences() -> None:
    """A matching camera, size, and binning give no differences."""
    assert _differences() == []


def test_a_different_camera_is_named_on_both_sides() -> None:
    """A scene of another camera gives the scene's camera and the frame's."""
    differences = _differences(scene_camera=('cassini_iss_calib', 'wac'))
    assert differences == [
        'the scene emulates camera cassini_iss_calib.wac, but the frame was taken by '
        'cassini_iss_calib.nac'
    ]


def test_an_unidentified_frame_camera_is_a_difference() -> None:
    """A frame whose camera block is not a configured camera's is a difference."""
    assert 'an unidentified camera' in _differences(observation_camera=None)[0]


def test_a_different_frame_size_is_named() -> None:
    """A scene of another size gives both sizes."""
    differences = _differences(scene_shape_vu=(512, 512))
    assert differences == ['the scene is 512 x 512 pixels (v x u), but the frame is 1024 x 1024']


def test_a_different_binning_is_named() -> None:
    """A scene binned differently from the frame gives both binnings."""
    assert _differences(scene_binning=2) == ['the scene is binned 2, but the frame is binned 1']


def test_an_unknown_frame_binning_is_not_a_difference() -> None:
    """A frame whose binning cannot be derived is checked by its size alone."""
    assert _differences(observation_binning=None, scene_binning=2) == []


def test_every_difference_is_named_in_one_message() -> None:
    """A scene that differs in camera and size reports both."""
    differences = _differences(scene_camera=('cassini_iss_calib', 'wac'), scene_shape_vu=(1, 1))
    assert len(differences) == 2


def test_the_scene_camera_is_the_catalog_navigator_camera() -> None:
    """A Cassini calibrated narrow-angle scene emulates the calibrated block's nac camera."""
    camera, native_size = scene_camera('coiss_calib_nac')
    assert camera == _NAC
    assert native_size == 1024


def _plate_scale_check(monkeypatch: pytest.MonkeyPatch, detector: dict[str, float]) -> None:
    """Check a calibrated narrow-angle scene against a frame whose plate scale is 1e-4 rad."""
    monkeypatch.setattr(sim_real_frame, 'observation_camera', lambda obs, config: _NAC)
    obs = SimpleNamespace(
        fov=FlatFOV((1e-4, 1e-4), (64, 64)), boresight_vu=(32.0, 32.0), data_shape_vu=(1024, 1024)
    )
    scene = {'instrument': 'coiss_calib_nac', 'size_v': 1024, 'size_u': 1024, 'detector': detector}
    sim_real_frame.check_scene_matches_frame(scene, obs, DEFAULT_CONFIG)  # type: ignore[arg-type]


def test_a_scene_with_the_frames_plate_scale_is_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    """A plate scale stated by the scene within a millionth of the frame's is not a difference."""
    _plate_scale_check(monkeypatch, {'sky_pixel_scale_arcsec': round(math.degrees(1e-4) * 3600, 6)})


def test_a_scene_with_another_plate_scale_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """A plate-scale override differing from the frame's is refused with both values named."""
    with pytest.raises(
        ValueError, match=r'plate scale of 1\.500000 .* on-axis plate scale is 20\.6'
    ):
        _plate_scale_check(monkeypatch, {'sky_pixel_scale_arcsec': 1.5})


# A 64-pixel test camera: 1e-4 rad per pixel, its optical axis at the frame center.
_SCALE = 1e-4
_SIZE = 64
_FLAT = FlatCamera(size_v=_SIZE, size_u=_SIZE, rad_per_px=_SCALE)


def _distorted_fov() -> PolynomialFOV:
    """A camera whose forward direction bends the field and whose inverse is only linear.

    ``uv_from_xy`` carries a cubic and a non-radial term, about half a pixel at the edge,
    and ``xy_from_uv`` is the undistorted scale, so the two directions disagree as a real
    camera model's can, and only an inversion of the forward direction is exact.
    """
    to_uv = np.zeros((4, 4, 2))
    to_uv[1, 0, 0] = 1.0 / _SCALE
    to_uv[0, 1, 1] = 1.0 / _SCALE
    to_uv[3, 0, 0] = 1.5e7
    to_uv[1, 2, 0] = 1.0e7
    to_uv[2, 1, 1] = -0.8e7
    to_xy = np.zeros((2, 2, 2))
    to_xy[1, 0, 0] = _SCALE
    to_xy[0, 1, 1] = _SCALE
    return PolynomialFOV(
        (_SIZE, _SIZE), coefft_xy_from_uv=to_xy, coefft_uv_from_xy=to_uv, uv_los=(30.0, 33.0)
    )


def _uv_of_los(fov: Any, los: np.ndarray) -> np.ndarray:
    """The navigator's detector positions ``(v, u)`` of camera-frame lines of sight."""
    uv = np.asarray(fov.uv_from_los(Vector3(los)).vals, dtype=np.float64)
    return uv[..., ::-1]


def _pixel_grid() -> tuple[np.ndarray, np.ndarray]:
    """Detector positions over the test frame and past its edge, as (v, u) arrays."""
    v, u = np.meshgrid(np.linspace(-8.0, 72.0, 17), np.linspace(-8.0, 72.0, 13), indexing='ij')
    return v, u


def _optical_axis_image(fov: Any, turn: np.ndarray) -> np.ndarray:
    """Where the turned camera images the unturned optical axis, as (v, u)."""
    return _uv_of_los(fov, turn.T @ np.array([0.0, 0.0, 1.0]))


def test_the_flat_projection_round_trips() -> None:
    """A drawing position taken to its line of sight and back returns to itself."""
    vu = np.array([[0.0, 0.0], [12.25, 50.5], [-30.0, 90.0], [32.0, 32.0]])
    assert np.allclose(_FLAT.flat_from_los(_FLAT.los_from_flat(vu)), vu, rtol=0.0, atol=1e-11)


def test_the_flat_camera_puts_the_optical_axis_at_the_frame_center() -> None:
    """The +Z axis lands on the frame center, and +X and +Y point toward +u and +v."""
    landed = _FLAT.flat_from_los(np.array([[0.0, 0.0, 1.0], [_SCALE, 2.0 * _SCALE, 1.0]]))
    assert np.allclose(landed, [[32.0, 32.0], [34.0, 33.0]], rtol=0.0, atol=1e-9)


@pytest.mark.parametrize(
    ('offset_v', 'offset_u', 'roll_deg'),
    [
        pytest.param(0.0, 0.0, 0.0, id='no_error'),
        pytest.param(6.5, -4.25, 0.3, id='offset_and_roll'),
    ],
)
def test_the_map_inverts_the_navigators_direction(
    offset_v: float, offset_u: float, roll_deg: float
) -> None:
    """Each mapped source's line of sight lands on its own detector pixel."""
    fov = _distorted_fov()
    turn = planted_turn(fov, offset_v=offset_v, offset_u=offset_u, roll_deg=roll_deg)
    v, u = _pixel_grid()
    flat_v, flat_u = TwinCameraMap(fov=fov, turn=turn, flat=_FLAT)(v, u)
    los = _FLAT.los_from_flat(np.stack([flat_v, flat_u], axis=-1)) @ turn
    landed = _uv_of_los(fov, los)
    assert float(np.max(np.abs(landed - np.stack([v, u], axis=-1)))) < 1e-4


def test_a_flat_camera_with_no_error_maps_each_pixel_to_itself() -> None:
    """A real camera equal to the flat camera, unturned, gives the identity map."""
    fov = FlatFOV((_SCALE, _SCALE), (_SIZE, _SIZE))
    turn = planted_turn(fov, offset_v=0.0, offset_u=0.0, roll_deg=0.0)
    v, u = _pixel_grid()
    flat_v, flat_u = TwinCameraMap(fov=fov, turn=turn, flat=_FLAT)(v, u)
    assert np.allclose(np.stack([flat_v, flat_u]), np.stack([v, u]), rtol=0.0, atol=1e-9)


def test_a_planted_offset_moves_the_boresight_by_exactly_the_offset() -> None:
    """The optical axis's image moves by the planted (offset_v, offset_u)."""
    fov = _distorted_fov()
    turn = planted_turn(fov, offset_v=6.5, offset_u=-4.25, roll_deg=0.0)
    moved = _optical_axis_image(fov, turn) - _optical_axis_image(fov, np.eye(3))
    assert np.allclose(moved, [6.5, -4.25], rtol=0.0, atol=1e-6)


def test_a_planted_roll_turns_about_the_boresight_with_the_scorers_sign() -> None:
    """A roll carries a point beside the boresight the way the simulator's roll does."""
    fov = FlatFOV((_SCALE, _SCALE), (_SIZE, _SIZE))
    turn = planted_turn(fov, offset_v=0.0, offset_u=0.0, roll_deg=30.0)
    beside = np.array([10.0 * _SCALE, 0.0, 1.0])
    landed = _uv_of_los(fov, turn.T @ beside) - [32.0, 32.0]
    assert np.allclose(landed, turn_vector(0.0, 10.0, roll_deg=30.0), rtol=0.0, atol=1e-9)


def test_an_offset_with_a_roll_moves_the_boresight_as_the_navigator_states() -> None:
    """The boresight moves by the offset turned by the roll: B + R (x - B + d) at x = B."""
    fov = FlatFOV((_SCALE, _SCALE), (_SIZE, _SIZE))
    turn = planted_turn(fov, offset_v=6.0, offset_u=-4.0, roll_deg=20.0)
    moved = _optical_axis_image(fov, turn) - [32.0, 32.0]
    assert np.allclose(moved, turn_vector(6.0, -4.0, roll_deg=20.0), rtol=0.0, atol=1e-6)


# A Cassini wide-angle star frame of the image library (CL1+CL2, 26 s).
_WAC_FRAME = {'dataset': 'coiss_saturn', 'image': 'W1580760393'}
# A 26 s exposure draws a magnitude 7 star well above the calibrated frame's floor and
# below its ceiling.
_STAR_EXPOSURE_SEC = 26.0
_STAR_VMAG = 7.0
# Drawn stars stay this many pixels inside the frame and apart from one another, so each
# centroid box holds one whole star.
_STAR_EDGE_PX = 12.0
_STAR_SEPARATION_PX = 12.0
_STAR_COUNT = 40
_CENTROID_HALF_PX = 5
_PLACEMENT_TOLERANCE_PX = 0.1


def _camera_los(obs: Any, ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
    """The camera-frame lines of sight of apparent star directions at the midtime."""
    event = Event(obs.midtime, Vector3.ZERO, obs.path, obs.frame)
    event.neg_arr_ap_j2000 = Vector3.from_ra_dec_length(ra, dec)
    los = event.neg_arr_ap
    assert los is not None
    return np.asarray(los.vals, dtype=np.float64)


def _isolated_stars(stars: list[Any], size: int) -> list[Any]:
    """The brightest stars well inside the frame and far from every other star."""
    inside = [
        star
        for star in stars
        if _STAR_EDGE_PX <= star.v <= size - _STAR_EDGE_PX
        and _STAR_EDGE_PX <= star.u <= size - _STAR_EDGE_PX
    ]
    isolated = [
        star
        for star in inside
        if all(
            other is star or math.hypot(other.v - star.v, other.u - star.u) > _STAR_SEPARATION_PX
            for other in stars
        )
    ]
    return sorted(isolated, key=lambda star: star.vmag)[:_STAR_COUNT]


def _centroid(image: np.ndarray, v: float, u: float) -> tuple[float, float]:
    """The centroid above the frame's floor, in pixel corner coordinates, around a position."""
    row, col = int(v), int(u)
    half = _CENTROID_HALF_PX
    box = image[row - half : row + half + 1, col - half : col + half + 1] - np.median(image)
    rows, cols = np.mgrid[row - half : row + half + 1, col - half : col + half + 1]
    total = float(box.sum())
    return float((box * rows).sum()) / total + 0.5, float((box * cols).sum()) / total + 0.5


@pytest.mark.integration
@REQUIRES_EXTERNAL_DATA
def test_a_twins_stars_land_where_the_star_model_predicts_them() -> None:
    """A noiseless, unturned twin of a WAC frame draws each star at its predicted pixel.

    The scene places each star at the flat camera's image of its own line of sight in the
    real camera frame, so only the camera map moves it onto the real camera's pixels.
    """
    real = load_real_frame(RealFrame(**_WAC_FRAME), config=DEFAULT_CONFIG)
    model = NavModelStars('stars', real)
    model.create_model()
    size = int(real.data_shape_vu[0])
    stars = _isolated_stars(model.stars, size)
    proper_motion = DEFAULT_CONFIG.sky.stars.proper_motion
    ra = np.array([star.ra_pm if proper_motion else star.ra for star in stars])
    dec = np.array([star.dec_pm if proper_motion else star.dec for star in stars])
    flat = FlatCamera.of_scene(frame_scene(instrument='coiss_calib_wac', size=size))
    drawn_at = flat.flat_from_los(_camera_los(real, ra, dec))
    scene = frame_scene(
        instrument='coiss_calib_wac',
        size=size,
        real_frame=_WAC_FRAME,
        exposure_sec=_STAR_EXPOSURE_SEC,
        artifacts={'instrument_defaults': ['optics']},
        stars=[
            {'name': f'T{index}', 'v': float(v), 'u': float(u), 'vmag': _STAR_VMAG}
            for index, (v, u) in enumerate(drawn_at)
        ],
    )
    obs, _truth = ObsSim.from_file_with_truth('/tmp/twin.yaml', sim_params=scene)
    assert isinstance(obs, ObsCassiniISS)
    assert len(stars) >= 10
    errors = np.array(
        [
            math.hypot(found[0] - star.v, found[1] - star.u)
            for star in stars
            for found in [_centroid(obs.data, star.v, star.u)]
        ]
    )
    print(
        f'{len(stars)} stars: largest {errors.max():.4f} px, '
        f'rms {math.sqrt(float(np.mean(errors**2))):.4f} px'
    )
    assert float(errors.max()) <= _PLACEMENT_TOLERANCE_PX


class _FakeDataset:
    """A dataset that does not select an image and records the arguments it is parsed with."""

    seen: ClassVar[list[Any]] = []

    def __init__(self, *, config: Any) -> None:
        pass

    def add_selection_arguments(self, parser: Any) -> None:
        parser.add_argument('img_name', nargs='*')
        parser.add_argument('--choose-random-images', type=int)

    def yield_image_files_from_arguments(self, arguments: Any) -> Any:
        _FakeDataset.seen.append(arguments)
        return iter(())


@pytest.mark.parametrize('name', ['-h', '--help', '--choose-random-images=1'])
def test_an_image_name_is_never_read_as_an_option(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A name that looks like an option is not taken as an option and is refused as unknown."""
    monkeypatch.setattr(sim_real_frame, 'dataset_name_to_class', lambda dataset: _FakeDataset)
    _FakeDataset.seen = []
    with pytest.raises(ValueError, match='holds 0 images named'):
        load_real_frame(RealFrame(dataset='fake', image=name), config=DEFAULT_CONFIG)
    assert _FakeDataset.seen[0].img_name == [name]
    assert _FakeDataset.seen[0].choose_random_images is None


def test_the_extended_fov_margin_reaches_the_real_observation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A caller that asks for a margin gets it, and one that does not leaves it unset."""
    calls: list[dict[str, Any]] = []

    class _Obs:
        @classmethod
        def from_file(cls, path: Any, **kwargs: Any) -> '_Obs':
            calls.append(kwargs)
            return cls()

    image_file = SimpleNamespace(
        resolve_image_url=lambda: SimpleNamespace(absolute=lambda: 'x'),
        label_file_url=None,
        extra_params={},
    )
    monkeypatch.setattr(sim_real_frame, 'select_image_files', lambda *a, **k: [image_file])
    monkeypatch.setattr(sim_real_frame, 'dataset_name_to_inst_name', lambda name: 'inst')
    monkeypatch.setattr(sim_real_frame, 'ObsSnapshotInst', object)
    monkeypatch.setattr(spindoctor.obs, 'inst_name_to_obs_class', lambda name: _Obs)
    frame = RealFrame(dataset='fake', image='N1')
    load_real_frame(frame, config=DEFAULT_CONFIG, extfov_margin_vu=(0, 0))
    load_real_frame(frame, config=DEFAULT_CONFIG)
    assert calls[0]['extfov_margin_vu'] == (0, 0)
    assert 'extfov_margin_vu' not in calls[1]
