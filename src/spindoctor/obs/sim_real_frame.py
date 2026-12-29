"""The real frame through which a simulated twin is navigated.

A scene that sets a ``real_frame`` is the simulated twin of that frame: the navigator
reads the real image through its own observation class, with ordinary oops geometry and
the production models, and is handed the scene's drawing in place of the frame's pixels.
:func:`load_real_frame` finds and reads the frame, :func:`check_scene_matches_frame`
refuses a scene that does not describe the frame's camera, size, and binning, and
:func:`twin_camera_map` builds the map through which the renderer warps the drawing.

The scene is drawn through the simulator's flat camera (:class:`FlatCamera`), without
the planted offset or roll.  The renderer's optics stage then resamples the drawing
once, before the PSF and every detector step: each detector pixel takes the drawing's
value where its own line of sight through the real camera model, turned by the planted
pointing error, falls in the flat camera.  That one resampling applies the camera's
distortion, the planted offset, and the planted roll together.

The navigator predicts a detector position from a line of sight with the field of
view's ``uv_from_los``, and a camera model's two directions need not agree: a pixel
taken to its line of sight with ``los_from_uv`` and back lands up to 0.057 pixels away
for the Cassini wide-angle camera.  The map therefore inverts the navigator's own
direction: for a detector pixel ``p`` it finds the line of sight ``L`` with
``uv_from_los(L) == p`` by Newton's method, starting from ``los_from_uv(p)``, and turns
``L`` into the drawing.

The planted error is a turn of the camera (:func:`planted_turn`).  A tilt moves the
optical axis's image, the boresight, by exactly the planted ``(offset_v, offset_u)``,
and a roll about the real optical axis, the camera's +Z axis, then turns the frame about
the boresight by ``offset_rotation_deg``, from +v toward +u.  That is the navigator's
convention for an offset with a rotation, a feature predicted at ``x`` found at
``B + R (x - B + d)``, and the navigator is graded against the scene's planted
values.
"""

import argparse
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from oops import Pair

from spindoctor.config import Config
from spindoctor.dataset import dataset_name_to_class, dataset_name_to_inst_name
from spindoctor.dataset.dataset import ImageFile
from spindoctor.obs.obs_snapshot_inst import ObsSnapshotInst
from spindoctor.sim.instruments.catalog import load_instrument_catalog
from spindoctor.sim.instruments.resolvers import resolve_frame_rad_per_px
from spindoctor.sim.render.driver import render_scene
from spindoctor.sim.scene.truth import RealFrame
from spindoctor.support.stable_math import stable_matmul3
from spindoctor.support.types import NDArrayFloatType

__all__ = [
    'FlatCamera',
    'TwinCameraMap',
    'check_scene_matches_frame',
    'frame_differences',
    'load_real_frame',
    'los_inverting_fov',
    'observation_camera',
    'on_axis_plate_scale_arcsec',
    'planted_turn',
    'render_navigated_frame',
    'scene_camera',
    'select_image_files',
    'twin_camera_map',
]

# Newton's method stops once every pixel lands within this distance of its target; a
# camera model's polynomial is evaluated to a precision of about 1e-12 pixels.
_NEWTON_TOLERANCE_PX = 1e-9
_NEWTON_ITERATIONS = 12
# The numerical Jacobian steps by this fraction of a pixel's angular size.
_JACOBIAN_STEP_PX = 1e-3
# The map evaluates at most this many positions at a time, which bounds its memory.
_MAP_CHUNK = 1 << 20
# A scene's plate scale matches the frame's when it is within this fraction; the twin writes
# the value rounded to six decimals of an arcsecond.
_PLATE_SCALE_RTOL = 1e-6

#: A camera as the configuration identifies it: its section, and its name inside a section that
#: holds several cameras (None for a section that is one camera's block).
CameraKey = tuple[str, str | None]


def frame_differences(
    *,
    scene_camera: CameraKey,
    observation_camera: CameraKey | None,
    scene_shape_vu: tuple[int, int],
    observation_shape_vu: tuple[int, int],
    scene_binning: int,
    observation_binning: int | None,
) -> list[str]:
    """Each way a scene fails to describe a real frame.

    Parameters:
        scene_camera: The camera the scene's simulated instrument emulates.
        observation_camera: The camera of the real observation, or None when no camera
            block of the configuration is the observation's.
        scene_shape_vu: The scene's frame size, as (rows, columns).
        observation_shape_vu: The real frame's pixel array shape, as (rows, columns).
        scene_binning: The scene's readout binning.
        observation_binning: The real frame's binning, or None when the observation's
            camera does not state a native frame size to derive it from.

    Returns:
        One sentence per difference; empty when the scene describes the frame.
    """
    differences: list[str] = []
    if observation_camera != scene_camera:
        taken_by = (
            'an unidentified camera'
            if observation_camera is None
            else _camera_name(observation_camera)
        )
        differences.append(
            f'the scene emulates camera {_camera_name(scene_camera)}, but the frame was '
            f'taken by {taken_by}'
        )
    if observation_shape_vu != scene_shape_vu:
        differences.append(
            f'the scene is {scene_shape_vu[0]} x {scene_shape_vu[1]} pixels (v x u), but the '
            f'frame is {observation_shape_vu[0]} x {observation_shape_vu[1]}'
        )
    if observation_binning is not None and observation_binning != scene_binning:
        differences.append(
            f'the scene is binned {scene_binning}, but the frame is binned {observation_binning}'
        )
    return differences


def _camera_name(camera: CameraKey) -> str:
    """A camera as ``section.name``, or the section alone for a one-camera section."""
    return camera[0] if camera[1] is None else f'{camera[0]}.{camera[1]}'


def scene_camera(instrument: str | None) -> tuple[CameraKey, int | None]:
    """The camera a simulated instrument emulates, and its native frame size.

    Parameters:
        instrument: The scene's ``instrument``, or None for the generic one.

    Returns:
        The camera's section and name in the configuration, and the instrument's native
        full-frame size in pixels, or None when the instrument does not state one.
    """
    entry = load_instrument_catalog().entry(instrument)
    navigator = entry.navigator
    return (navigator.section, navigator.detector or None), entry.native_frame_size_px


def observation_camera(obs: ObsSnapshotInst, config: Config) -> CameraKey | None:
    """The configuration section and camera name whose block is the observation's.

    Parameters:
        obs: A real observation.
        config: The configuration the observation was built with.

    Returns:
        The section and camera name, or None when no camera block is the observation's.
    """
    block = obs.inst_config
    for section in config.nav_config.instruments.CAMERA_SECTIONS:
        for name in config.camera_names(section):
            if config.camera_block(section, name) is block:
                return section, name
    return None


def check_scene_matches_frame(
    sim_params: Mapping[str, Any], obs: ObsSnapshotInst, config: Config
) -> None:
    """Refuse a scene that does not describe the real frame it refers to.

    Parameters:
        sim_params: The scene mapping, which sets its instrument and frame size.
        obs: The real observation the scene's ``real_frame`` identifies.
        config: The configuration the observation was built with.

    Raises:
        ValueError: If the camera, the frame size, the binning, or a plate scale set by
            the scene differs; the message gives each difference.
    """
    camera, native_size = scene_camera(sim_params.get('instrument'))
    scene_binning = int((sim_params.get('detector') or {}).get('binning') or 1)
    shape_vu = (int(obs.data_shape_vu[0]), int(obs.data_shape_vu[1]))
    observation_binning = None
    if native_size is not None and native_size % shape_vu[0] == 0:
        observation_binning = native_size // shape_vu[0]
    differences = frame_differences(
        scene_camera=camera,
        observation_camera=observation_camera(obs, config),
        scene_shape_vu=(int(sim_params['size_v']), int(sim_params['size_u'])),
        observation_shape_vu=shape_vu,
        scene_binning=scene_binning,
        observation_binning=observation_binning,
    )
    # The twin's stars are drawn at the frame's own plate scale, and the renderer carries
    # each star's flux through the camera map as a per-pixel value, so a different drawing
    # scale would change the stars' summed signal.
    scene_scale = (sim_params.get('detector') or {}).get('sky_pixel_scale_arcsec')
    if scene_scale is not None:
        frame_scale = on_axis_plate_scale_arcsec(obs, binning=observation_binning or 1)
        if abs(float(scene_scale) - frame_scale) > _PLATE_SCALE_RTOL * frame_scale:
            differences.append(
                f'the scene sets a plate scale of {float(scene_scale):.6f} arcsec per pixel, '
                f"but the frame's on-axis plate scale is {frame_scale:.6f}"
            )
    if differences:
        raise ValueError('the scene does not describe its real frame: ' + '; '.join(differences))


def select_image_files(real_frame: RealFrame, *, config: Config) -> list[ImageFile]:
    """The images a dataset holds under the name given by a scene's ``real_frame``.

    The name is selected as ``sd_offset`` selects an image named on its command line.

    Parameters:
        real_frame: The scene's ``real_frame`` block.
        config: The navigation configuration.

    Returns:
        The selected images, which are one when the name picks out one image.
    """
    dataset = dataset_name_to_class(real_frame.dataset)(config=config)
    parser = argparse.ArgumentParser()
    dataset.add_selection_arguments(parser)
    arguments = parser.parse_args(['--', real_frame.image])
    batches = list(dataset.yield_image_files_from_arguments(arguments))
    return [file for batch in batches for file in batch.image_files]


def load_real_frame(
    real_frame: RealFrame,
    *,
    config: Config,
    extfov_margin_vu: tuple[int, int] | None = None,
) -> ObsSnapshotInst:
    """Read the real frame that a scene refers to, as ``sd_offset`` reads it.

    The dataset finds the image by name from its holdings, and the dataset's observation
    class reads it.

    Parameters:
        real_frame: The scene's ``real_frame`` block.
        config: The navigation configuration.
        extfov_margin_vu: The extended field of view margin to give the observation, or
            None for the camera's configured margin.

    Returns:
        The real observation, with its own pixels.

    Raises:
        ValueError: If the dataset does not hold exactly one image of that name.
    """
    image_files = select_image_files(real_frame, config=config)
    if len(image_files) != 1:
        raise ValueError(
            f'dataset {real_frame.dataset!r} holds {len(image_files)} images named '
            f'{real_frame.image!r}; exactly one is required'
        )
    return read_image_file(
        image_files[0],
        dataset_name=real_frame.dataset,
        config=config,
        extfov_margin_vu=extfov_margin_vu,
    )


def read_image_file(
    image_file: ImageFile,
    *,
    dataset_name: str,
    config: Config,
    extfov_margin_vu: tuple[int, int] | None = None,
) -> ObsSnapshotInst:
    """Read one image of a dataset with the dataset's observation class.

    Parameters:
        image_file: The image, as the dataset enumerated it.
        dataset_name: The dataset's name.
        config: The navigation configuration.
        extfov_margin_vu: The extended field of view margin to give the observation, or
            None for the camera's configured margin.

    Returns:
        The real observation, with its own pixels.
    """
    # The registry lives in the package that imports this module, so it cannot be
    # imported at the top.
    from spindoctor.obs import inst_name_to_obs_class

    obs_class = inst_name_to_obs_class(dataset_name_to_inst_name(dataset_name))
    margin: dict[str, Any] = {}
    if extfov_margin_vu is not None:
        margin['extfov_margin_vu'] = extfov_margin_vu
    obs = obs_class.from_file(
        image_file.resolve_image_url().absolute(),
        config=config,
        label=image_file.label_file_url,
        **margin,
        **image_file.extra_params,
    )
    if not isinstance(obs, ObsSnapshotInst):
        raise TypeError(f'Expected ObsSnapshotInst, got {type(obs).__name__}')
    return obs


@dataclass(frozen=True)
class FlatCamera:
    """The simulator's flat camera, through which a twin's scene is drawn.

    The renderer's camera map and the twin generator both use it to go between a line
    of sight and a position in the drawing.  It is a pinhole camera with these
    conventions:

    - The camera frame is the oops camera frame: +Z is the optical axis, +X points
      toward increasing u, and +Y toward increasing v.
    - Positions are ``(v, u)`` in pixel corner coordinates of the frame, as a scene
      states positions: the first pixel spans 0 to 1 along each axis, and its center is
      at 0.5.
    - The optical axis falls on the frame center, ``(size_v / 2, size_u / 2)``.
    - A line of sight ``(x, y, z)`` lands at ``u = size_u / 2 + (x / z) / rad_per_px``
      and ``v = size_v / 2 + (y / z) / rad_per_px``, so one pixel spans ``rad_per_px``
      radians at the optical axis.

    Parameters:
        size_v: The frame's rows.
        size_u: The frame's columns.
        rad_per_px: The angle one frame pixel spans at the optical axis, in radians.
    """

    size_v: int
    size_u: int
    rad_per_px: float

    @classmethod
    def of_scene(cls, sim_params: Mapping[str, Any]) -> 'FlatCamera':
        """The flat camera of a scene: its frame size and its plate scale.

        Parameters:
            sim_params: The scene mapping.

        Returns:
            The flat camera.
        """
        detector = sim_params.get('detector') or {}
        return cls(
            size_v=int(sim_params['size_v']),
            size_u=int(sim_params['size_u']),
            rad_per_px=resolve_frame_rad_per_px(
                sim_params.get('instrument'),
                int(detector.get('binning') or 1),
                detector.get('sky_pixel_scale_arcsec'),
            ),
        )

    def flat_from_los(self, los: NDArrayFloatType) -> NDArrayFloatType:
        """Project lines of sight into the drawing.

        Parameters:
            los: Lines of sight in the camera frame, shaped ``(..., 3)``, each with a
                positive ``z``; they need not be unit vectors.

        Returns:
            The positions ``(v, u)``, shaped ``(..., 2)``.
        """
        los = np.asarray(los, dtype=np.float64)
        vu = np.empty((*los.shape[:-1], 2))
        vu[..., 0] = self.size_v / 2.0 + los[..., 1] / los[..., 2] / self.rad_per_px
        vu[..., 1] = self.size_u / 2.0 + los[..., 0] / los[..., 2] / self.rad_per_px
        return vu

    def los_from_flat(self, vu: NDArrayFloatType) -> NDArrayFloatType:
        """The lines of sight of positions in the drawing.

        Parameters:
            vu: Positions ``(v, u)``, shaped ``(..., 2)``.

        Returns:
            Unit lines of sight in the camera frame, shaped ``(..., 3)``.
        """
        vu = np.asarray(vu, dtype=np.float64)
        los = np.ones((*vu.shape[:-1], 3))
        los[..., 0] = (vu[..., 1] - self.size_u / 2.0) * self.rad_per_px
        los[..., 1] = (vu[..., 0] - self.size_v / 2.0) * self.rad_per_px
        unit: NDArrayFloatType = los / np.linalg.norm(los, axis=-1, keepdims=True)
        return unit


def _xy_from_uv_inverting(fov: Any, uv: NDArrayFloatType) -> NDArrayFloatType:
    """The camera-frame ``(x, y)`` that the field of view's ``uv_from_xy`` maps to ``uv``.

    The navigator's forward direction, ``uv_from_los``, goes through ``uv_from_xy``, so
    this solves it rather than taking ``xy_from_uv``, which need not be its inverse.
    Newton's method starts from ``xy_from_uv`` with a forward-difference Jacobian.

    Parameters:
        fov: The oops field of view.
        uv: Detector positions ``(u, v)``, shaped ``(N, 2)``, in oops pixel corner
            coordinates.

    Returns:
        The ``(x, y)`` coordinates at ``z = 1``, shaped ``(N, 2)``.

    Raises:
        ValueError: If Newton's method does not converge.
    """
    xy = np.array(fov.xy_from_uv(Pair(uv)).vals, dtype=np.float64)
    scale = np.asarray(fov.uv_scale.vals, dtype=np.float64)
    step = _JACOBIAN_STEP_PX * float(np.mean(np.abs(scale)))
    jacobian = np.empty((uv.shape[0], 2, 2))
    for _ in range(_NEWTON_ITERATIONS):
        landed = np.asarray(fov.uv_from_xy(Pair(xy)).vals, dtype=np.float64)
        residual = landed - uv
        if float(np.max(np.abs(residual), initial=0.0)) <= _NEWTON_TOLERANCE_PX:
            return xy
        for axis in range(2):
            nudged = xy.copy()
            nudged[:, axis] += step
            jacobian[:, :, axis] = (
                np.asarray(fov.uv_from_xy(Pair(nudged)).vals, dtype=np.float64) - landed
            ) / step
        xy -= np.linalg.solve(jacobian, residual[..., np.newaxis])[..., 0]
    raise ValueError(
        f'the camera model did not invert within {_NEWTON_TOLERANCE_PX} px in '
        f'{_NEWTON_ITERATIONS} iterations'
    )


def los_inverting_fov(fov: Any, vu: NDArrayFloatType) -> NDArrayFloatType:
    """The camera-frame lines of sight that the navigator maps to detector positions.

    For each position ``p`` this is the line of sight ``L`` with ``fov.uv_from_los(L)``
    equal to ``p``, the exact inverse of the navigator's forward direction.

    Parameters:
        fov: The oops field of view.
        vu: Detector positions ``(v, u)``, shaped ``(N, 2)``, in pixel corner
            coordinates.

    Returns:
        The lines of sight ``(x, y, 1)``, shaped ``(N, 3)``.
    """
    los = np.ones((vu.shape[0], 3))
    for start in range(0, vu.shape[0], _MAP_CHUNK):
        chunk = vu[start : start + _MAP_CHUNK]
        los[start : start + _MAP_CHUNK, :2] = _xy_from_uv_inverting(fov, chunk[:, ::-1])
    return los


def on_axis_plate_scale_arcsec(obs: ObsSnapshotInst, *, binning: int) -> float:
    """The real camera's plate scale at its optical axis, per native detector pixel.

    The scale is the angle between the lines of sight half a frame pixel either side of
    the boresight, averaged over the two axes, taken through the navigator's own
    direction from pixel to line of sight (see :func:`los_inverting_fov`).

    Parameters:
        obs: The real observation.
        binning: The readout binning of the frame, so that a binned pixel's angle is divided
            by it.

    Returns:
        The plate scale in arcseconds per native pixel.
    """
    v0, u0 = obs.boresight_vu
    samples = np.array(
        [[v0 - 0.5, u0], [v0 + 0.5, u0], [v0, u0 - 0.5], [v0, u0 + 0.5]], dtype=np.float64
    )
    los = los_inverting_fov(obs.fov, samples)
    along_v = _angle_between(los[0], los[1])
    along_u = _angle_between(los[2], los[3])
    rad_per_px = (along_v + along_u) / 2.0
    return math.degrees(rad_per_px) * 3600.0 / float(binning)


def _angle_between(a: NDArrayFloatType, b: NDArrayFloatType) -> float:
    """The angle between two directions, in radians, whether or not they are unit vectors."""
    return float(np.arctan2(np.linalg.norm(np.cross(a, b)), stable_matmul3(a[None, :], b)[0]))


def _rotation_between(start: NDArrayFloatType, end: NDArrayFloatType) -> NDArrayFloatType:
    """The smallest rotation that carries one direction onto another.

    Parameters:
        start: The direction to turn, a 3-vector.
        end: The direction it is turned onto, a 3-vector.

    Returns:
        The ``(3, 3)`` rotation matrix ``M`` with ``M @ start`` along ``end``.
    """
    a = start / np.linalg.norm(start)
    b = end / np.linalg.norm(end)
    axis = np.cross(a, b)
    sin_angle = float(np.linalg.norm(axis))
    cos_angle = float(np.dot(a, b))
    if sin_angle == 0.0:
        return np.eye(3)
    k = axis / sin_angle
    cross = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    rotation: NDArrayFloatType = np.eye(3) + sin_angle * cross + (1.0 - cos_angle) * (cross @ cross)
    return rotation


def planted_turn(
    fov: Any, *, offset_v: float, offset_u: float, roll_deg: float
) -> NDArrayFloatType:
    """The planted pointing error as a turn of the camera.

    A direction seen along ``L`` by the unturned camera is seen along ``M.T @ L`` by the
    turned camera, where ``M`` is the returned matrix.  The turn is a tilt, followed by a
    roll about the turned camera's optical axis.  The tilt carries the optical axis to the
    line of sight that the navigator maps to the boresight plus ``(offset_v, offset_u)``.
    The roll turns the image about the boresight by ``roll_deg`` from +v toward +u: in
    the camera frame, whose +X is +u and +Y is +v, that is a turn about +Z by
    ``-roll_deg``.

    Parameters:
        fov: The real camera's oops field of view.
        offset_v: The planted offset along v, in pixels.
        offset_u: The planted offset along u, in pixels.
        roll_deg: The planted roll in degrees, from +v toward +u.

    Returns:
        The ``(3, 3)`` matrix ``M`` that takes a line of sight in the turned camera's
        frame to the unturned camera's frame.
    """
    boresight_u, boresight_v = (
        float(value) for value in np.asarray(fov.uv_from_xy(Pair((0.0, 0.0))).vals)
    )
    moved = np.array([[boresight_v + offset_v, boresight_u + offset_u]])
    tilt = _rotation_between(np.array([0.0, 0.0, 1.0]), los_inverting_fov(fov, moved)[0])
    angle = math.radians(-roll_deg)
    cos_r = math.cos(angle)
    sin_r = math.sin(angle)
    roll = np.array([[cos_r, -sin_r, 0.0], [sin_r, cos_r, 0.0], [0.0, 0.0, 1.0]])
    # The unturned camera's L appears in the turned camera along roll @ tilt @ L.
    return np.asarray((roll @ tilt).T, dtype=np.float64)


@dataclass(frozen=True)
class TwinCameraMap:
    """The map through which a twin's drawing is warped, from detector to drawing position.

    A detector position ``p`` takes the line of sight that the navigator maps to it (see
    :func:`los_inverting_fov`), turned into the unturned camera by the planted turn, and
    projected into the drawing by the flat camera.

    Parameters:
        fov: The real camera's oops field of view.
        turn: The planted turn, from the turned camera's frame to the unturned one's
            (see :func:`planted_turn`).
        flat: The flat camera through which the scene is drawn.
    """

    fov: Any
    turn: NDArrayFloatType
    flat: FlatCamera

    def __call__(
        self, v: NDArrayFloatType, u: NDArrayFloatType
    ) -> tuple[NDArrayFloatType, NDArrayFloatType]:
        """The drawing positions seen by the real camera at detector positions.

        Parameters:
            v: Detector rows, in pixel corner coordinates.
            u: Detector columns, the same shape as ``v``.

        Returns:
            The drawing's ``(v, u)`` positions, each the shape of ``v``.
        """
        v = np.asarray(v, dtype=np.float64)
        u = np.asarray(u, dtype=np.float64)
        vu = np.stack([v.ravel(), np.broadcast_to(u, v.shape).ravel()], axis=-1)
        los = los_inverting_fov(self.fov, vu) @ self.turn.T
        flat = self.flat.flat_from_los(los)
        return flat[:, 0].reshape(v.shape), flat[:, 1].reshape(v.shape)


def twin_camera_map(obs: ObsSnapshotInst, sim_params: Mapping[str, Any]) -> TwinCameraMap:
    """The camera map of a twin: the real frame's camera, turned by the planted error.

    Parameters:
        obs: The real observation, whose field of view is the camera model.
        sim_params: The twin's scene, with its planted ``offset_v``, ``offset_u``, and
            ``offset_rotation_deg`` and its flat camera's size and plate scale.

    Returns:
        The camera map.
    """
    return TwinCameraMap(
        fov=obs.fov,
        turn=planted_turn(
            obs.fov,
            offset_v=float(sim_params.get('offset_v') or 0.0),
            offset_u=float(sim_params.get('offset_u') or 0.0),
            roll_deg=float(sim_params.get('offset_rotation_deg') or 0.0),
        ),
        flat=FlatCamera.of_scene(sim_params),
    )


def render_navigated_frame(
    sim_params: dict[str, Any],
    twin: ObsSnapshotInst | None,
    *,
    source: str = 'sim_params',
) -> tuple[NDArrayFloatType, dict[str, Any]]:
    """Render the frame read by the navigator, for an ordinary scene or a twin.

    An ordinary scene renders with its planted offset and roll.  A twin renders without
    them and is warped through its real camera model turned by them (see
    :func:`twin_camera_map`).  The loader of a twin and the scene editor's navigated
    frame both render through this function, so they cannot disagree.

    Parameters:
        sim_params: The scene mapping.
        twin: The real observation the scene's ``real_frame`` identifies, or None to render
            the scene as an ordinary one.
        source: The label under which the scene's validation reports and caches.

    Returns:
        The image and the renderer's metadata, as
        :func:`~spindoctor.sim.render.driver.render_scene` returns them.
    """
    return render_scene(
        sim_params,
        source=source,
        ignore_offset=twin is not None,
        camera_map=None if twin is None else twin_camera_map(twin, sim_params),
    )
