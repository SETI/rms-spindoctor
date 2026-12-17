"""The real frame a simulated twin is navigated through.

A scene that names a ``real_frame`` is the simulated twin of that frame: the navigator
reads the real image through its own observation class, with ordinary oops geometry and
the production models, and is handed the scene's drawing in place of the frame's pixels.
:func:`load_real_frame` finds and reads the frame, :func:`check_scene_matches_frame`
refuses a scene that does not describe the frame's camera, size, and binning, and
:func:`draw_twin_pixels` is the one place the drawing becomes the frame's pixels.
"""

import argparse
from collections.abc import Mapping
from typing import Any

from spindoctor.config import Config
from spindoctor.dataset import dataset_name_to_class, dataset_name_to_inst_name
from spindoctor.obs.obs_snapshot_inst import ObsSnapshotInst
from spindoctor.sim.instruments.catalog import load_instrument_catalog
from spindoctor.sim.scene.truth import RealFrame
from spindoctor.support.types import NDArrayFloatType

__all__ = [
    'check_scene_matches_frame',
    'draw_twin_pixels',
    'frame_differences',
    'load_real_frame',
    'observation_camera',
    'scene_camera',
]

#: A camera as the configuration names it: its section, and its name inside a section that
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
            camera states no native frame size to derive it from.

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
        full-frame size in pixels, or None when it states none.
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
    """Refuse a scene that does not describe the real frame it names.

    Parameters:
        sim_params: The scene mapping, which names its instrument and frame size.
        obs: The real observation the scene's ``real_frame`` names.
        config: The configuration the observation was built with.

    Raises:
        ValueError: If the camera, the frame size, or the binning differs; the message
            names each difference.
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
    if differences:
        raise ValueError('the scene does not describe its real frame: ' + '; '.join(differences))


def load_real_frame(real_frame: RealFrame, *, config: Config) -> ObsSnapshotInst:
    """Read the real frame a scene names, as ``sd_offset`` reads it.

    The dataset finds the image by name from its holdings, and the dataset's observation
    class reads it.

    Parameters:
        real_frame: The scene's ``real_frame`` block.
        config: The navigation configuration.

    Returns:
        The real observation, with its own pixels.

    Raises:
        ValueError: If the dataset does not hold exactly one image of that name.
    """
    # The registry lives in the package that imports this module, so it cannot be
    # imported at the top.
    from spindoctor.obs import inst_name_to_obs_class

    dataset = dataset_name_to_class(real_frame.dataset)(config=config)
    parser = argparse.ArgumentParser()
    dataset.add_selection_arguments(parser)
    arguments = parser.parse_args([real_frame.image])
    batches = list(dataset.yield_image_files_from_arguments(arguments))
    image_files = [file for batch in batches for file in batch.image_files]
    if len(image_files) != 1:
        raise ValueError(
            f'dataset {real_frame.dataset!r} holds {len(image_files)} images named '
            f'{real_frame.image!r}, not one'
        )
    image_file = image_files[0]
    obs_class = inst_name_to_obs_class(dataset_name_to_inst_name(real_frame.dataset))
    obs = obs_class.from_file(
        image_file.resolve_image_url().absolute(),
        config=config,
        label=image_file.label_file_url,
        **image_file.extra_params,
    )
    if not isinstance(obs, ObsSnapshotInst):
        raise TypeError(f'Expected ObsSnapshotInst, got {type(obs).__name__}')
    return obs


def draw_twin_pixels(rendered: NDArrayFloatType, obs: ObsSnapshotInst) -> NDArrayFloatType:
    """The pixels the navigator is given in place of the real frame's own.

    The drawing is not yet warped through the real camera: the scene is rendered
    through the simulator's own flat camera and its pixels are handed over as drawn,
    so a real camera's distortion and pointing are not in them.  The warp through the
    real camera model goes here, and nowhere else.

    Parameters:
        rendered: The scene as the ordinary simulated path renders it, with the
            scene's planted offset.
        obs: The real observation, whose camera model the warp will use.

    Returns:
        The array that replaces the frame's pixels, with the frame's shape.
    """
    return rendered
