"""The real frame behind the editor's picture: loading it, checking it, and blending it.

A scene that names a ``real_frame`` is the simulated twin of a real image.  The editor
can show that image behind the picture, as a display aid: a checkbox turns it on, and a
slider sets how much of it shows through the simulated image.  The simulated image
covers every pixel, so the real frame is mixed into it, not drawn under it.

The frame is read through its dataset and observation class
(:func:`~spindoctor.obs.sim_real_frame.load_real_frame`), which reads SPICE and takes
seconds, so :class:`RealFrameLoader` runs it on a worker thread, as a
:class:`~spindoctor.ui.sim_editor.worker.LatestRequestRunner`.  The loader keeps every
frame it has read, by dataset and image name, so a frame is read once per editing
session however often the scene changes.

Nothing here changes a scene key or a saved product: the background is on screen only.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from PyQt6.QtCore import QObject

from spindoctor.config import DEFAULT_CONFIG
from spindoctor.obs.obs_snapshot_inst import ObsSnapshotInst
from spindoctor.obs.sim_real_frame import check_scene_matches_frame, load_real_frame
from spindoctor.schema import parse
from spindoctor.sim.scene.truth import RealFrame
from spindoctor.support.types import NDArrayFloatType, NDArrayUint8Type
from spindoctor.ui.sim_editor.worker import LatestRequestRunner

__all__ = [
    'LoadedFrame',
    'RealFrameKey',
    'RealFrameLoader',
    'blend_images',
    'frame_mismatch',
    'load_background',
    'real_frame_key',
]

#: A real frame's identity: the dataset's name and the image's name.
RealFrameKey = tuple[str, str]


@dataclass(frozen=True)
class LoadedFrame:
    """A real frame the editor has read.

    Parameters:
        obs: The real observation, with its camera model and pointing.
        image: The frame's pixels, which the editor only reads.
    """

    obs: ObsSnapshotInst
    image: NDArrayFloatType


def real_frame_key(scene: Mapping[str, Any]) -> RealFrameKey | None:
    """The real frame a scene names, as the editor keys its cache.

    Parameters:
        scene: The scene mapping, which may be incomplete.

    Returns:
        The dataset and image names, or None when the scene's ``real_frame`` block is
        unset or lacks either name.
    """
    block = scene.get('real_frame')
    if not isinstance(block, Mapping):
        return None
    dataset = block.get('dataset')
    image = block.get('image')
    if not dataset or not image:
        return None
    return str(dataset), str(image)


def load_background(sim_params: dict[str, Any]) -> LoadedFrame:
    """Read the real frame a scene names, through its dataset and observation class.

    This is the loader's work function, so it runs on a worker thread.

    Parameters:
        sim_params: The scene mapping, whose ``real_frame`` block names the frame.

    Returns:
        The frame.

    Raises:
        ValueError: If the scene names no frame, or the dataset does not hold exactly
            one image of that name.
        RuleError: If the scene's ``real_frame`` block is refused.
    """
    if real_frame_key(sim_params) is None:
        raise ValueError('the scene names no real frame')
    block = parse(RealFrame, sim_params['real_frame'], source='real_frame')
    obs = load_real_frame(block, config=DEFAULT_CONFIG)
    return LoadedFrame(obs=obs, image=np.asarray(obs.data, dtype=np.float64))


def frame_mismatch(scene: Mapping[str, Any], loaded: LoadedFrame) -> str | None:
    """Say how a scene fails to describe the frame it names.

    Parameters:
        scene: The scene mapping.
        loaded: The frame the scene names.

    Returns:
        A sentence naming each camera, size, or binning difference, or None when the
        scene describes the frame.
    """
    try:
        check_scene_matches_frame(scene, loaded.obs, DEFAULT_CONFIG)
    except ValueError as exc:
        return str(exc)
    return None


def blend_images(
    simulated: NDArrayUint8Type, real: NDArrayUint8Type, weight: float
) -> NDArrayUint8Type:
    """Mix two stretched images, each already scaled to 0 through 255.

    The two images are stretched separately before they are mixed, because the real
    frame and the simulated image need not share units.

    Parameters:
        simulated: The simulated image's display stretch.
        real: The real frame's display stretch, the same shape.
        weight: How much of the real frame shows, 0 for none and 1 for all of it.

    Returns:
        The linear mix, ``(1 - weight) * simulated + weight * real``, as 8-bit values.
    """
    mixed = (1.0 - weight) * np.asarray(simulated, dtype=np.float64) + weight * np.asarray(
        real, dtype=np.float64
    )
    return np.clip(np.rint(mixed), 0.0, 255.0).astype(np.uint8)


class RealFrameLoader(LatestRequestRunner):
    """Reads real frames on a worker thread, latest request wins, and keeps each one.

    ``ready`` carries the request's scene and its :class:`LoadedFrame`.  The loaded
    frame is stored before ``ready`` reaches any other slot, so a slot may read
    :meth:`cached` for it.
    """

    def __init__(
        self,
        parent: QObject | None = None,
        *,
        work: Callable[[dict[str, Any]], LoadedFrame] = load_background,
    ) -> None:
        """Create an idle loader with an empty cache.

        Parameters:
            parent: The owning Qt object (the editor window).
            work: The function that reads the frame the worker's copy of the scene
                names.
        """
        super().__init__(parent, work=work, description='Real frame load')
        self._frames: dict[RealFrameKey, LoadedFrame] = {}
        self.ready.connect(self._store)

    def cached(self, scene: Mapping[str, Any]) -> LoadedFrame | None:
        """The frame a scene names, if it has been read.

        Parameters:
            scene: The scene mapping.

        Returns:
            The frame, or None when the scene names none or it has not been read.
        """
        key = real_frame_key(scene)
        return None if key is None else self._frames.get(key)

    def _store(self, scene: dict[str, Any], loaded: LoadedFrame) -> None:
        """Keep a finished load under the frame its scene named."""
        key = real_frame_key(scene)
        if key is not None:
            self._frames[key] = loaded
