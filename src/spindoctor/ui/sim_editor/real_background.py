"""The real frame behind the editor's picture: loading it, checking it, and blending it.

A scene that sets a ``real_frame`` is the simulated twin of a real image.  The editor
can show that image behind the picture, as a display aid: a checkbox turns it on, and a
slider sets how much of it shows through the simulated image.  The simulated image
covers every pixel, so the real frame is mixed into it, not drawn under it.

The frame is read through its dataset and observation class
(:func:`~spindoctor.obs.sim_real_frame.load_real_frame`), which reads SPICE and takes
seconds, so :class:`RealFrameLoader` runs it on a worker thread, as a
:class:`~spindoctor.ui.sim_editor.worker.LatestRequestRunner`.  The loader keeps every
frame that it has read, by dataset and image name, so a frame is read once per editing
session however often the scene changes.

:class:`RealBackground` is what the picture panel owns: whether the real frame is on, its
weight, the loader, the real observation through which a twin's navigated frame is
drawn, and
the blend.  It reaches the panel only through callbacks, so it does not hold a widget.

This module does not change any scene key or saved product: the background is on screen only.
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
from spindoctor.ui.sim_editor.frame_status import short_error
from spindoctor.ui.sim_editor.worker import LatestRequestRunner

__all__ = [
    'LoadedFrame',
    'RealBackground',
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
    """A real frame that the editor has read.

    Parameters:
        obs: The real observation, with its camera model and pointing.
        image: The frame's pixels, which the editor only reads.
    """

    obs: ObsSnapshotInst
    image: NDArrayFloatType


def real_frame_key(scene: Mapping[str, Any]) -> RealFrameKey | None:
    """The real frame that a scene refers to, as the editor keys its cache.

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
    """Read the real frame that a scene refers to, through its dataset and observation class.

    This is the loader's work function, so it runs on a worker thread.

    Parameters:
        sim_params: The scene mapping, whose ``real_frame`` block identifies the frame.

    Returns:
        The frame.

    Raises:
        ValueError: If the scene has no real frame, or the dataset does not hold exactly
            one image of that name.
        RuleError: If the scene's ``real_frame`` block is refused.
    """
    if real_frame_key(sim_params) is None:
        raise ValueError('the scene has no real frame')
    block = parse(RealFrame, sim_params['real_frame'], source='real_frame')
    obs = load_real_frame(block, config=DEFAULT_CONFIG)
    return LoadedFrame(obs=obs, image=np.asarray(obs.data, dtype=np.float64))


def frame_mismatch(scene: Mapping[str, Any], loaded: LoadedFrame) -> str | None:
    """Say how a scene fails to describe the frame it refers to.

    Parameters:
        scene: The scene mapping.
        loaded: The frame that the scene refers to.

    Returns:
        A sentence listing each camera, size, or binning difference, or None when the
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
    """Mix two stretched images, each scaled to 0 through 255 beforehand.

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
            work: The function that reads the frame that the worker's copy of
                the scene refers to.
        """
        super().__init__(parent, work=work, description='Real frame load')
        self._frames: dict[RealFrameKey, LoadedFrame] = {}
        self._pending: RealFrameKey | None = None
        #: The frame whose read failed last, or None before any failure.
        self.failed_key: RealFrameKey | None = None
        self.ready.connect(self._store)
        self.failed.connect(self._clear_pending)

    def request(self, sim_params: dict[str, Any]) -> None:
        """Ask for the frame that a scene refers to, unless that frame is being read.

        A request supersedes the running one, whose result is then discarded, so a
        second request for the frame in flight would only start its read over.

        Parameters:
            sim_params: The scene mapping.
        """
        key = real_frame_key(sim_params)
        if key is not None and key == self._pending:
            return
        self._pending = key
        super().request(sim_params)

    def cancel(self) -> None:
        """Drop the waiting request and the result of the running one."""
        self._pending = None
        super().cancel()

    def _clear_pending(self, *args: Any) -> None:
        """Forget the frame in flight, because its read has ended.

        This slot is connected to ``failed`` before any other, so by the time another
        slot of ``failed`` runs, :attr:`failed_key` identifies the frame whose read failed.
        """
        self.failed_key = self._pending
        self._pending = None

    def cached(self, scene: Mapping[str, Any]) -> LoadedFrame | None:
        """The frame that a scene refers to, if it has been read.

        Parameters:
            scene: The scene mapping.

        Returns:
            The frame, or None when the scene has no real frame or it has not been read.
        """
        key = real_frame_key(scene)
        return None if key is None else self._frames.get(key)

    def _store(self, scene: dict[str, Any], loaded: LoadedFrame) -> None:
        """Keep a finished load under the frame set by its scene."""
        key = real_frame_key(scene)
        self._pending = None
        if key is not None:
            self._frames[key] = loaded


class RealBackground:
    """The state and rules of the real frame behind the picture, for the picture panel.

    The panel owns one.  It keeps whether the real frame is on, how much of it shows,
    the loader, the real observation through which the latest navigated-frame request
    warps a twin, and the navigated frame with which the real frame blends.  It asks the panel,
    through the callbacks given at construction, for the edited scene and the scene on
    screen, to start the navigated-frame render, to say something in the status bar, to
    redraw, and to tell the window when it turned itself off.
    """

    def __init__(
        self,
        parent: QObject | None,
        *,
        work: Callable[[dict[str, Any]], LoadedFrame],
        scene: Callable[[], dict[str, Any]],
        displayed_scene: Callable[[], dict[str, Any]],
        start_verdict: Callable[[dict[str, Any]], None],
        show_message: Callable[[str], None],
        on_refused: Callable[[], None],
        redraw: Callable[[], None],
    ) -> None:
        """Create the background, off, before any frame is read.

        Parameters:
            parent: The owning Qt object (the editor window).
            work: The function that the loader's worker thread calls with its copy of the
                scene.
            scene: Returns the edited scene.
            displayed_scene: Returns the scene that produced the picture on screen.
            start_verdict: Starts the navigated-frame render of a scene.
            show_message: Shows a sentence in the status bar.
            on_refused: Called when the background turns itself off, so the window can
                clear its checkbox.
            redraw: Redraws the picture.
        """
        self._scene = scene
        self._displayed_scene = displayed_scene
        self._start_verdict = start_verdict
        self._show_message = show_message
        self._on_refused = on_refused
        self._redraw = redraw
        self.shown = False
        self.weight = 0.5
        self.loader = RealFrameLoader(parent, work=work)
        self.loader.ready.connect(self._loaded)
        self.loader.failed.connect(self._failed)
        #: The real observation through which the latest request warps a twin, or None.
        self.verdict_obs: ObsSnapshotInst | None = None
        self._navigated: NDArrayFloatType | None = None
        self._navigated_scene: dict[str, Any] | None = None
        self._navigated_with_real = False

    def set_shown(self, shown: bool) -> None:
        """Show or hide the real frame behind the picture.

        Turning it on starts the load if the frame has not been read, and the navigated
        frame's render; the real frame shows when both are in.  A scene that has no
        real frame refuses it.  Turning it off forgets the real camera and renders the
        navigated frame again without it, and the status line then reports that.

        Parameters:
            shown: True to show the real frame.
        """
        self.shown = shown
        if not shown:
            # The picture does not use the real camera, so the camera state goes, and
            # the status line is rebuilt from a render drawn without it.
            self.verdict_obs = None
            self._navigated = None
            self._navigated_scene = None
            self._navigated_with_real = False
            self._redraw()
            if real_frame_key(self._scene()) is not None and (
                self._displayed_scene() == self._scene()
            ):
                self.request_verdict()
            return
        if real_frame_key(self._scene()) is None:
            self._refuse('The scene has no real frame.')
            return
        if self._displayed_scene() == self._scene():
            self.request_verdict()

    def set_weight(self, weight: float) -> None:
        """Set how much of the real frame shows through the picture.

        Parameters:
            weight: 0 for none of it and 1 for all of it.
        """
        self.weight = weight
        self._redraw()

    def wants_real(self, scene: Mapping[str, Any]) -> bool:
        """Whether the real frame is on for a scene that has one.

        Parameters:
            scene: The scene mapping.

        Returns:
            True when the real frame is on and the scene has a frame.
        """
        return self.shown and real_frame_key(scene) is not None

    def note_navigated(self, scene: dict[str, Any], image: NDArrayFloatType) -> None:
        """Keep a finished navigated frame, to blend the real frame into.

        Parameters:
            scene: The worker's copy of the scene that it rendered.
            image: The navigated frame.
        """
        self._navigated = image
        self._navigated_scene = scene
        self._navigated_with_real = self.verdict_obs is not None

    def request_verdict(self) -> None:
        """Render the navigated frame, loading the real frame first if it is needed.

        With the real frame on and not yet read, its load starts and the render goes
        ahead without the real camera; the load's end renders it again.  Until the
        navigated frame arrives, the picture stays as it is and the real frame waits.
        """
        scene = self._scene()
        loaded = self._usable_frame(scene) if self.shown else None
        if self.shown and loaded is None and self.loader.cached(scene) is None:
            self._show_message('Loading the real frame...')
            self.loader.request(scene)
        self.verdict_obs = None if loaded is None else loaded.obs
        if loaded is not None:
            self._show_message(
                'Rendering the navigated frame; the real frame shows when it is done.'
            )
        self._start_verdict(scene)

    def blended(
        self, stretch: Callable[[Any], NDArrayUint8Type]
    ) -> tuple[NDArrayUint8Type, NDArrayFloatType] | None:
        """The real frame mixed into the navigated frame, when both are ready.

        Parameters:
            stretch: Turns an image into its 8-bit display stretch.

        Returns:
            The 8-bit mix and the navigated frame it was made from, or None when the
            real frame is off, is not loaded, was not used for the latest navigated
            frame, or the navigated frame is not that of the scene on screen.
        """
        navigated = self._navigated
        displayed = self._displayed_scene()
        if (
            not self.shown
            or navigated is None
            or self._navigated_scene != displayed
            or not self._navigated_with_real
        ):
            return None
        real = self.real_pixels(navigated)
        if real is None:
            return None
        mixed = blend_images(stretch(navigated), stretch(real), self.weight)
        return mixed, navigated

    def real_pixels(self, navigated: NDArrayFloatType) -> NDArrayFloatType | None:
        """The loaded real frame's pixels, with non-finite values set to zero.

        Parameters:
            navigated: The navigated frame with which the real frame is shown.

        Returns:
            The pixels of the frame that the scene on screen refers to, or None when it is not
            loaded or has another shape than the navigated frame.
        """
        loaded = self.loader.cached(self._displayed_scene())
        if loaded is None or loaded.image.shape != navigated.shape:
            return None
        real: NDArrayFloatType = np.nan_to_num(loaded.image, nan=0.0, posinf=0.0, neginf=0.0)
        return real

    def _usable_frame(self, scene: dict[str, Any]) -> LoadedFrame | None:
        """The loaded real frame for a scene, if the scene describes it.

        A mismatch of camera, size, or binning is reported in the status bar.

        Parameters:
            scene: The scene mapping.

        Returns:
            The cached frame, or None when none is loaded or the scene does not
            describe it.
        """
        loaded = self.loader.cached(scene)
        if loaded is None:
            return None
        mismatch = frame_mismatch(scene, loaded)
        if mismatch is not None:
            self._show_message(f'Real frame not shown: {mismatch}')
            return None
        return loaded

    def _refuse(self, text: str) -> None:
        """Turn the real frame off, and say why in the status bar.

        Parameters:
            text: The reason.
        """
        self.shown = False
        self._show_message(text)
        self._on_refused()
        self._redraw()

    def _loaded(self, scene: dict[str, Any], loaded: LoadedFrame) -> None:
        """Render the navigated frame again, once the real frame is read.

        Parameters:
            scene: The worker's copy of the scene whose frame it read.
            loaded: The frame.
        """
        if self.shown and self._displayed_scene() == self._scene():
            self.request_verdict()

    def _failed(self, error: str) -> None:
        """Turn the real frame off, and say in the status bar why it could not be read.

        A failure of a frame other than the one that the edited scene refers to is ignored: the
        user has moved on to another frame, and its background is not affected.

        Parameters:
            error: ``'<ExceptionType>: <message>'`` from the failed load.
        """
        if self.loader.failed_key != real_frame_key(self._scene()):
            return
        self._refuse(f'Real frame not loaded: {short_error(error)}')
