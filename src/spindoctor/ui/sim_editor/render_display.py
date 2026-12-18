"""The picture panel, :class:`RenderDisplay`: render, display, selection, and image save.

The picture is drawn in two passes.  Each edit draws the simulator's fast preview
on the UI thread, which takes a fraction of a second.  Once the editor has been idle
for a moment, the full render runs on a worker thread
(:mod:`spindoctor.ui.sim_editor.full_render`).  When it finishes, it replaces the
preview, provided the scene has not changed since it started.  A new edit discards a
full render that is still running.  The status bar says which of the two images is
on screen.

Every render validates the scene first.  The panel stretches DN to a grayscale
pixmap (with an optional saturation overlay and visual aids), pans and zooms it,
hit-tests right-clicks to select and drag scene objects, and saves the full render to
PNG.  The status bar gives the
frame's units and range, the share of pixels at the missing-data marker, and the
navigator's verdict when it would not call the frame clean, because the display
stretch hides all of them: a ``vgiss`` frame in I/F looks the same as a
``coiss_nac`` frame in DN.  That summary, the saturation overlay, and a saved PNG
all come from the full render, never from the preview.

The picture is offset-free, but the summary reads the frame the navigator reads,
with the planted offset applied.  When a scene plants an offset, that frame is a
render of its own, which runs off the UI thread beside the full render
(:mod:`spindoctor.ui.sim_editor.verdict`).  Until the summary arrives, the status
bar says the verdict is pending.  When validation refuses a scene, the last valid
picture stays on screen and the status bar shows the reason in place of a verdict.

For a scene that names a ``real_frame``, the picture can show the real frame mixed in
(:mod:`spindoctor.ui.sim_editor.real_background`).  The real frame lines up with the
navigated frame, not with the offset-free picture, so with the real frame on the panel
shows the navigated frame, which the verdict render hands back, and mixes the real
frame into it.  Each is stretched on its own.  A twin's verdict render goes through
the real camera model once the real frame is loaded.

A preview that fails on a valid scene opens an error dialog.
"""

import copy
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer
from PyQt6.QtGui import QColor, QImage, QMouseEvent, QPainter, QPen, QPixmap, QWheelEvent
from PyQt6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from spindoctor.config import DEFAULT_CONFIG
from spindoctor.config.sections_camera import CameraBlock
from spindoctor.obs.obs_snapshot_inst import ObsSnapshotInst
from spindoctor.schema import parse
from spindoctor.sim.instruments.navigator_link import scene_camera_block
from spindoctor.sim.render.driver import render_scene
from spindoctor.sim.render.settings import resolve_render_settings
from spindoctor.sim.scene.boundary import PLANTED_POINTING_KEYS
from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.fields import default_body_name
from spindoctor.sim.scene.truth import Scene
from spindoctor.sim.scene.validate import parse_scene, validate_scene
from spindoctor.support.constants import PIXEL_CENTER_TO_CORNER_PX
from spindoctor.ui.common import ZoomPanController
from spindoctor.ui.sim_editor.frame_status import frame_units_name, has_planted_offset
from spindoctor.ui.sim_editor.full_render import FullRender, FullRenderRunner, render_full_frame
from spindoctor.ui.sim_editor.real_background import (
    LoadedFrame,
    RealFrameLoader,
    blend_images,
    frame_mismatch,
    real_frame_key,
)
from spindoctor.ui.sim_editor.ring import scene_ring_features
from spindoctor.ui.sim_editor.scene_panel import ScenePanel
from spindoctor.ui.sim_editor.star import star_position
from spindoctor.ui.sim_editor.verdict import NavigatedFrame, VerdictRunner
from spindoctor.ui.sim_editor.widgets import ImageLabel

# The status line's words before the cursor is over the picture.
NO_CURSOR_TEXT = 'V, U: --------, --------  Value: --'
# The status bar's words for the image on screen.
PREVIEW_TEXT = 'Fast preview'
PREVIEW_FULL_RUNNING_TEXT = 'Fast preview (full render running)'
FULL_RENDER_TEXT = 'Full render'
# The saturation overlay's status while the fast preview is on screen: waiting for
# the full render, or after that render has failed.
SATURATION_WAITING_TEXT = 'Saturated: waiting for the full render'
SATURATION_FAILED_TEXT = 'Saturated: unknown, the full render failed'
# The units line's words, after the units name, once an offset-free scene's full
# render has failed: that render was the one its verdict would have come from.
NO_VERDICT_TEXT = 'no verdict, the full render failed'
# The most characters of a failure message the status bar shows.  A traceback's
# message can be long, and a permanent status-bar widget grows to fit its text.
FAILURE_TEXT_MAX_CHARS = 80
# What the units line adds for a twin whose frame was drawn without its real camera.
NO_REAL_CAMERA_TEXT = 'drawn without the real camera'


def _short_error(error: str) -> str:
    """Return the first line of a failure message, shortened to fit the status bar.

    Parameters:
        error: The failure message.

    Returns:
        Its first line, cut to :data:`FAILURE_TEXT_MAX_CHARS` characters, ending in
        ``...`` when cut.
    """
    lines = error.splitlines()
    line = lines[0] if lines else ''
    if len(line) <= FAILURE_TEXT_MAX_CHARS:
        return line
    return line[: FAILURE_TEXT_MAX_CHARS - 3] + '...'


def _dn_to_display_uint8(image: Any) -> Any:
    """Stretch a DN image to 8-bit grayscale for display, scaling by its peak.

    The renderer emits detector counts (DN), whose range depends on the signal
    full-scale and any cosmic-ray spikes, so a peak-relative stretch keeps the
    preview legible regardless of absolute DN.

    Parameters:
        image: The DN image array to stretch.

    Returns:
        A uint8 array in [0, 255].
    """
    arr = np.asarray(image, dtype=np.float64)
    peak = float(arr.max()) if arr.size else 0.0
    scale = 255.0 / peak if peak > 0 else 0.0
    return np.clip(arr * scale, 0.0, 255.0).astype(np.uint8)


def _center_vu(block: Mapping[str, Any], frame: Mapping[str, Any]) -> tuple[float, float]:
    """The center of a body or of the ring system's geometry, as the renderer reads it.

    An absent ``center_v`` or ``center_u`` reads as the center of the frame on that axis.

    Parameters:
        block: A ``bodies`` entry, or the ring system's ``geometry`` block.
        frame: The scene that the block belongs to, which gives the frame size.

    Returns:
        The ``(v, u)`` center in pixel corner coordinates.
    """
    return (
        float(block.get('center_v', frame['size_v'] / 2.0)),
        float(block.get('center_u', frame['size_u'] / 2.0)),
    )


class RenderDisplay:
    """The picture panel: renders the scene, shows it, and selects and drags its objects.

    It owns the picture, its zoom and pan, the status-bar labels that describe it, the
    full render and verdict runners, and the idle timer that starts them.
    """

    def __init__(
        self,
        parent: QWidget,
        *,
        scene: Callable[[], dict[str, Any]],
        panels: Callable[[], list[ScenePanel]],
        on_select: Callable[[str, int], None],
        on_moved: Callable[[str, int], None],
        full_render_delay_sec: float,
        full_render_work: Callable[[dict[str, Any]], FullRender],
        verdict_work: Callable[[dict[str, Any], ObsSnapshotInst | None], NavigatedFrame],
        real_frame_work: Callable[[dict[str, Any]], LoadedFrame],
        show_message: Callable[[str], None],
        on_background_refused: Callable[[], None],
    ) -> None:
        """Build the picture panel and its status-bar labels, without rendering.

        Parameters:
            parent: The window, the owner of the runners and the timer, and the parent
                of the dialogs.
            scene: Returns the edited scene.
            panels: Returns every scene panel, each of which shows the refusal lines
                about its block and the renderer's value of each key left out.
            on_select: Shows the tab of the object selected by a right click, given its
                kind and list index.
            on_moved: Called with the kind and list index of an object after a drag
                moves it in the scene; the window then reloads its panel and redraws.
            full_render_delay_sec: How long, in seconds, the editor waits after the last
                edit before it starts the full render.
            full_render_work: The function that the full render's worker thread calls
                with its copy of the scene.
            verdict_work: The function that the verdict's worker thread calls with its
                copy of the scene and the real observation to warp a twin through, or
                None.
            real_frame_work: The function that the real-frame loader's worker thread
                calls with its copy of the scene.
            show_message: Shows a sentence in the status bar.
            on_background_refused: Called when the real-frame background turns itself
                off, so the window can clear its checkbox.
        """
        self._parent = parent
        self._show_message = show_message
        self._on_background_refused = on_background_refused
        self._scene = scene
        self._panels = panels
        self._on_select = on_select
        self._on_moved = on_moved

        # The picture on screen, and the renderer's metadata for it.
        self.current_image: np.ndarray | None = None
        self.last_meta: dict[str, Any] = {}
        # The scene that produced current_image.  While the edited scene is refused,
        # the overlays and the hit test read this copy, so they match the picture.
        self.displayed_params: dict[str, Any] = {}
        # Whether current_image is the full render, rather than the fast preview.
        self._showing_full_render = False
        # Whether the full render of the preview on screen has failed.
        self._full_render_failed = False
        self.base_pixmap: QPixmap | None = None

        # View state.
        self.zoom_factor = 1.0
        self._right_drag_active = False
        # The kind ('body', 'ring', or 'star') and list index of the selected object.
        self.selected_model_key: tuple[str, int] | None = None
        self.last_drag_img_vu: tuple[float, float] | None = None
        self.show_visual_aids = True
        self.show_saturation_overlay = False
        self._zoom_sharp = True

        # The navigated frame's verdict renders off the UI thread (see verdict.py).
        self._verdict_work = verdict_work
        self.verdict_runner = VerdictRunner(parent, work=self._run_verdict)
        self.verdict_runner.ready.connect(self._show_verdict)
        self.verdict_runner.failed.connect(self._show_verdict_failure)
        # The real frame behind the picture (see real_background.py): whether it is on,
        # how much of it shows, the frames read so far, the real observation the latest
        # verdict request warps a twin through, and the navigated frame it blends with.
        self._background_on = False
        self._real_weight = 0.5
        self.real_frame_loader = RealFrameLoader(parent, work=real_frame_work)
        self.real_frame_loader.ready.connect(self._real_frame_loaded)
        self.real_frame_loader.failed.connect(self._real_frame_failed)
        self._verdict_obs: ObsSnapshotInst | None = None
        self._navigated: np.ndarray | None = None
        self._navigated_scene: dict[str, Any] | None = None
        self._navigated_with_real = False
        # Each edit draws the fast preview.  Once the editor has been idle for the
        # delay, the full render runs off the UI thread (see full_render.py).
        self.full_render_runner = FullRenderRunner(parent, work=full_render_work)
        self.full_render_runner.ready.connect(self._show_full_render)
        self.full_render_runner.failed.connect(self._show_full_render_failure)
        self._idle_timer = QTimer(parent)
        self._idle_timer.setSingleShot(True)
        self._idle_timer.setInterval(round(full_render_delay_sec * 1000.0))
        self._idle_timer.timeout.connect(self.start_full_renders)

        # The status-bar labels, placed in the status bar by the window.
        self.status_label = QLabel(NO_CURSOR_TEXT)
        self.saturation_label = QLabel('')
        self.units_label = QLabel('')
        self.image_kind_label = QLabel('')
        self.zoom_label = QLabel('Zoom: 1.00x')

        # The picture, with the zoom buttons above it.
        self.widget = QWidget()
        layout = QVBoxLayout(self.widget)
        layout.setContentsMargins(0, 0, 0, 0)
        zoom_row = QHBoxLayout()
        zoom_row.addStretch()
        for text, handler in (
            ('Zoom -', self._zoom_out),
            ('Zoom +', self._zoom_in),
            ('Reset View', self._reset_view),
        ):
            button = QPushButton(text)
            button.clicked.connect(handler)
            zoom_row.addWidget(button)
        zoom_row.addStretch()
        layout.addLayout(zoom_row)
        self._scroll_area = QScrollArea()
        self._scroll_area.setWidgetResizable(False)
        self._scroll_area.setMinimumSize(700, 700)
        self._scroll_area.setStyleSheet('background-color: #303000;')
        self._scroll_area.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._image_label = ImageLabel(
            parent,
            self._on_press,
            self._on_move,
            self._on_release,
            self._on_wheel,
        )
        self._image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._image_label.setStyleSheet('background-color: #800000;')
        self._image_label.setMouseTracking(True)
        self._scroll_area.setWidget(self._image_label)
        layout.addWidget(self._scroll_area)
        # Left-button pan and wheel zoom.
        self._zoom_ctl = ZoomPanController(
            label=self._image_label,
            scroll_area=self._scroll_area,
            get_zoom=lambda: self.zoom_factor,
            set_zoom=self._set_zoom,
            update_display=self._update_display,
            set_zoom_label_text=self.zoom_label.setText,
        )

    def _set_zoom(self, zoom: float) -> None:
        """Store the zoom factor set by the pan / zoom controller."""
        self.zoom_factor = float(zoom)

    # ---- Rendering ----
    def update_image(self) -> None:
        """Draw the fast preview, refresh the display, and update the status bar.

        The scene is validated first, on the UI thread.  If validation refuses it,
        the last valid picture stays on screen and the status bar shows the reason in
        place of a verdict.  A valid scene renders its offset-free fast preview, which
        replaces the picture.  Any full render or verdict render still on its way is
        discarded, the status bar shows the units with ``verdict pending``, and the
        idle timer restarts.  When it fires, :meth:`start_full_renders` runs.  Each
        scene panel then shows the renderer's value of every key left out of the scene.

        A rule checked only by the render, such as two overlapping bodies at one
        range, refuses the scene the same way validation does.  Any other failure, of the
        render or of the validator itself, opens an error dialog that reports it.
        """
        try:
            if self._report_refusal():
                return
            for panel in self._panels():
                panel.show_refusal(None)
                panel.show_effective(self._scene())
            # The check above stored this scene in the shared validation cache, so
            # the render's own validation finds it there.
            img, meta = render_scene(self._scene(), ignore_offset=True, preview=True)
            self.full_render_runner.cancel()
            self.verdict_runner.cancel()
            self._show_picture(img, meta, copy.deepcopy(self._scene()), full_render=False)
            units = frame_units_name(self._inst_config(self._scene()))
            self.units_label.setText(f'{units}: verdict pending')
            self._idle_timer.start()
        except SimSceneValidationError as e:
            self._show_refusal(e)
        except Exception as e:
            self.stop_full_renders()
            self.units_label.setText('')
            for panel in self._panels():
                panel.show_refusal(None)
            QMessageBox.critical(self._parent, 'Error', f'Failed to preview the scene:\n{e!s}')

    def _report_refusal(self) -> bool:
        """Validate the scene and, if validation refuses it, say why in the status bar.

        A refused scene starts no full render or verdict render, and any already on
        their way are dropped.  An exception other than
        :class:`~spindoctor.sim.scene.errors.SimSceneValidationError` propagates to
        the caller.

        Returns:
            True if validation refused the scene, False if it passed.
        """
        try:
            validate_scene(self._scene())
        except SimSceneValidationError as e:
            self._show_refusal(e)
            return True
        return False

    def _show_refusal(self, error: SimSceneValidationError) -> None:
        """Say in the status bar why the scene is refused, keeping the last picture.

        Each scene panel also shows the lines of the refusal about its block.

        Parameters:
            error: The refusal, from validation or from a rule checked only by the
                render.
        """
        self.stop_full_renders()
        self.units_label.setText(f'scene would be refused: {error}')
        for panel in self._panels():
            panel.show_refusal(error)

    def _show_picture(
        self,
        image: Any,
        meta: dict[str, Any],
        scene: dict[str, Any],
        *,
        full_render: bool,
    ) -> None:
        """Put a rendered image on screen and say in the status bar which image it is.

        Parameters:
            image: The rendered image.
            meta: The renderer's output metadata for the image.
            scene: The editor's own copy of the scene that produced the image.
            full_render: True for the full render, False for the fast preview.
        """
        self.current_image = image
        self.last_meta = meta
        self.displayed_params = scene
        self._showing_full_render = full_render
        self._full_render_failed = False
        # The status line's tooltip lists what this image's render resolved.
        # Both images are offset-free renders, so the settings resolve from the scene
        # without its planted pointing, as the driver does for them.
        unshifted = {**scene, **dict.fromkeys(PLANTED_POINTING_KEYS, 0.0)}
        settings = resolve_render_settings(
            parse(Scene, unshifted, source='sim_params'), preview=not full_render
        )
        self.units_label.setToolTip('\n'.join(settings.log_lines()))
        self._set_image_kind(FULL_RENDER_TEXT if full_render else PREVIEW_TEXT)
        self.display_image()

    def _set_image_kind(self, text: str, *, detail: str = '') -> None:
        """Say in the status bar which image is on screen.

        Parameters:
            text: The status bar's words for the image.
            detail: Longer text shown as the words' tooltip, such as the whole
                message of a failed full render.  Empty for no tooltip.
        """
        self.image_kind_label.setText(text)
        self.image_kind_label.setToolTip(detail)

    def stop_full_renders(self) -> None:
        """Stop the idle timer and drop any full render or verdict render on its way."""
        self._idle_timer.stop()
        self.full_render_runner.cancel()
        self.verdict_runner.cancel()
        if not self._showing_full_render and self.current_image is not None:
            self._set_image_kind(PREVIEW_TEXT)

    def start_full_renders(self) -> None:
        """Start the full render, and the verdict render if the scene plants an offset.

        The idle timer calls this once the editor has been idle for its delay.  If the
        scene on screen is no longer the edited scene, nothing starts, because a new
        preview is on its way and restarts the timer.  If the full render of the
        scene is already on screen, because saving a PNG drew it, only the verdict
        render starts.
        """
        if self.displayed_params != self._scene():
            return
        if self._reads_navigated_frame(self._scene()):
            self._request_verdict()
        if self._showing_full_render:
            return
        self.full_render_runner.request(self._scene())
        self._set_image_kind(PREVIEW_FULL_RUNNING_TEXT)

    def _show_full_render(self, scene: dict[str, Any], result: FullRender) -> None:
        """Replace the preview with a finished full render, if its scene is current.

        Without a planted offset, the status bar then describes the full render.  With
        one, the verdict runner describes the navigated frame instead.

        Parameters:
            scene: The worker's copy of the scene it rendered.
            result: The full render.
        """
        if scene != self._scene():
            # The scene changed after the render started.  The edit's own preview
            # is on its way, or already on screen.
            self._set_image_kind(PREVIEW_TEXT)
            return
        self._show_picture(result.image, result.meta, scene, full_render=True)
        if not self._reads_navigated_frame(scene):
            self.units_label.setText(self._with_camera_note(result.units_summary, scene))

    def _show_full_render_failure(self, error: str) -> None:
        """Report a failed full render in the status bar.

        The preview stays on screen.  The status bar gives the first line of the
        error, shortened, with the whole message as its tooltip.  Without a planted
        offset, the units line can no longer expect a verdict, so it says the full
        render failed, and so does the saturation overlay's status.

        Parameters:
            error: ``'<ExceptionType>: <message>'`` from the failed render.
        """
        self._full_render_failed = True
        self._set_image_kind(
            f'{PREVIEW_TEXT} (full render failed: {_short_error(error)})', detail=error
        )
        if not self._reads_navigated_frame(self.displayed_params):
            units = frame_units_name(self._inst_config(self.displayed_params))
            self.units_label.setText(f'{units}: {NO_VERDICT_TEXT}')
        self.display_image()

    @staticmethod
    def _inst_config(scene: dict[str, Any]) -> CameraBlock:
        """Return the navigator block a scene's frame is read with.

        Parameters:
            scene: The scene mapping.

        Returns:
            The scene's navigator block.
        """
        return scene_camera_block(DEFAULT_CONFIG, scene)

    def _show_verdict(self, scene: dict[str, Any], frame: NavigatedFrame) -> None:
        """Show the navigated frame's summary, if its scene is current.

        With the real frame on, the navigated frame also becomes what the real frame
        blends with, and the picture redraws.

        Parameters:
            scene: The worker's copy of the scene it rendered.
            frame: The scene's navigated frame and its status text.
        """
        if scene != self._scene():
            return
        self.units_label.setText(self._with_camera_note(frame.summary, scene))
        self._navigated = frame.image
        self._navigated_scene = scene
        self._navigated_with_real = self._verdict_obs is not None
        if self._background_on:
            self.display_image()

    # ---- The real frame behind the picture ----
    def _reads_navigated_frame(self, scene: dict[str, Any]) -> bool:
        """Whether the status line comes from the navigated frame's own render.

        That is the case when the scene plants an offset, and when the real frame is on
        for a scene that names one, since the real frame blends with that render.

        Parameters:
            scene: The scene mapping.

        Returns:
            True if the verdict runner describes the frame.
        """
        wants_real = self._background_on and real_frame_key(scene) is not None
        return has_planted_offset(scene) or wants_real

    def _with_camera_note(self, text: str, scene: dict[str, Any]) -> str:
        """Add that a twin's frame is drawn without its real camera, when it is.

        Parameters:
            text: The status line.
            scene: The scene the line describes.

        Returns:
            The line, with the note after it for a scene that names a real frame while
            the real camera is not in the render.
        """
        if real_frame_key(scene) is None or self._verdict_obs is not None:
            return text
        return f'{text}; {NO_REAL_CAMERA_TEXT}'

    def _run_verdict(self, sim_params: dict[str, Any]) -> NavigatedFrame:
        """Render the navigated frame, on the worker thread.

        Parameters:
            sim_params: The worker's copy of the scene.

        Returns:
            The navigated frame, drawn through the real camera when a loaded real frame
            was set for the request.
        """
        return self._verdict_work(sim_params, self._verdict_obs)

    def _usable_frame(self, scene: dict[str, Any]) -> LoadedFrame | None:
        """The loaded real frame for a scene, if the scene describes it.

        A mismatch of camera, size, or binning is reported in the status bar.

        Parameters:
            scene: The scene mapping.

        Returns:
            The cached frame, or None when none is loaded or the scene does not
            describe it.
        """
        loaded = self.real_frame_loader.cached(scene)
        if loaded is None:
            return None
        mismatch = frame_mismatch(scene, loaded)
        if mismatch is not None:
            self._show_message(f'Real frame not shown: {mismatch}')
            return None
        return loaded

    def _request_verdict(self) -> None:
        """Render the navigated frame, loading the real frame first if it is needed.

        With the real frame on and not yet read, its load starts and the render goes
        ahead without the real camera; the load's end renders it again.  Until the
        navigated frame arrives, the picture stays as it is and the real frame waits.
        """
        scene = self._scene()
        loaded = self._usable_frame(scene) if self._background_on else None
        if self._background_on and loaded is None and self.real_frame_loader.cached(scene) is None:
            self._show_message('Loading the real frame...')
            self.real_frame_loader.request(scene)
        self._verdict_obs = None if loaded is None else loaded.obs
        if loaded is not None:
            self._show_message(
                'Rendering the navigated frame; the real frame shows when it is done.'
            )
        self.verdict_runner.request(scene)

    def set_real_background(self, shown: bool) -> None:
        """Show or hide the real frame behind the picture.

        Turning it on starts the load if the frame has not been read, and the navigated
        frame's render; the real frame shows when both are in.  A scene that names no
        real frame refuses it.

        Parameters:
            shown: True to show the real frame.
        """
        self._background_on = shown
        if not shown:
            self.display_image()
            return
        if real_frame_key(self._scene()) is None:
            self._refuse_background('The scene names no real frame.')
            return
        if self.displayed_params == self._scene():
            self._request_verdict()

    def set_real_weight(self, weight: float) -> None:
        """Set how much of the real frame shows through the picture.

        Parameters:
            weight: 0 for none of it and 1 for all of it.
        """
        self._real_weight = weight
        self.display_image()

    def _refuse_background(self, text: str) -> None:
        """Turn the real frame off, and say why in the status bar.

        Parameters:
            text: The reason.
        """
        self._background_on = False
        self._show_message(text)
        self._on_background_refused()
        self.display_image()

    def _real_frame_loaded(self, scene: dict[str, Any], loaded: LoadedFrame) -> None:
        """Render the navigated frame again, now that the real frame is read.

        Parameters:
            scene: The worker's copy of the scene it read the frame for.
            loaded: The frame.
        """
        if self._background_on and self.displayed_params == self._scene():
            self._request_verdict()

    def _real_frame_failed(self, error: str) -> None:
        """Turn the real frame off, and say in the status bar why it could not be read.

        Parameters:
            error: ``'<ExceptionType>: <message>'`` from the failed load.
        """
        self._refuse_background(f'Real frame not loaded: {_short_error(error)}')

    def _blended_stretch(self) -> tuple[np.ndarray, np.ndarray] | None:
        """The real frame mixed into the navigated frame, when both are ready.

        Returns:
            The 8-bit mix and the navigated frame it was made from, or None when the
            real frame is off, is not loaded, was not used for the latest navigated
            frame, or the navigated frame is not that of the scene on screen.
        """
        navigated = self._navigated
        if (
            not self._background_on
            or navigated is None
            or self._navigated_scene != self.displayed_params
            or not self._navigated_with_real
        ):
            return None
        loaded = self.real_frame_loader.cached(self.displayed_params)
        if loaded is None or loaded.image.shape != navigated.shape:
            return None
        real = np.nan_to_num(loaded.image, nan=0.0, posinf=0.0, neginf=0.0)
        mixed = blend_images(
            _dn_to_display_uint8(navigated), _dn_to_display_uint8(real), self._real_weight
        )
        return mixed, navigated

    def _show_verdict_failure(self, error: str) -> None:
        """Report a failed navigated-frame render in the status bar.

        The status bar gives the first line of the error, shortened.  The whole
        message and its traceback go to standard error.

        Parameters:
            error: ``'<ExceptionType>: <message>'`` from the failed render.
        """
        self.units_label.setText(f'verdict render failed: {_short_error(error)}')

    def set_saturation_overlay(self, shown: bool) -> None:
        """Show or hide the saturation overlay, redrawing the picture without a render.

        Parameters:
            shown: True to show the overlay.
        """
        self.show_saturation_overlay = shown
        self.display_image()

    def current_saturation_dn(self) -> float | None:
        """The ADC ceiling the displayed frame was clipped at, or None if it is not in DN."""
        dp = resolve_render_settings(parse_scene(self.displayed_params)).detector
        return dp.saturation_dn if dp.data_units == 'raw_dn' else None

    def display_image(self) -> None:
        """Compose the displayed pixmap from the current DN image and redraw.

        The marks for bodies, stars, and the ring center come from the scene that
        produced the picture, so they stay on the picture while an edit leaves the
        scene refused.  The saturation overlay is drawn only on the full render.
        While the fast preview is on screen, the overlay's status says it is waiting
        for the full render, or that the full render failed.
        """
        if self.current_image is None:
            return
        shown = self.displayed_params
        # With the real frame ready, the picture is the navigated frame (the one that
        # carries the planted error and a twin's camera) mixed with the real frame.
        blended = self._blended_stretch()
        if blended is None:
            img_uint8 = _dn_to_display_uint8(self.current_image)
            source = self.current_image
        else:
            img_uint8, source = blended
        height, width = img_uint8.shape
        saturation_dn = self.current_saturation_dn()
        overlay = self.show_saturation_overlay and saturation_dn is not None
        if overlay and self._showing_full_render:
            rgb = np.repeat(img_uint8[:, :, np.newaxis], 3, axis=2)
            sat_mask = source >= saturation_dn
            rgb[sat_mask] = (255, 0, 0)
            rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
            qimage = QImage(
                rgb.tobytes(),
                width,
                height,
                3 * width,
                QImage.Format.Format_RGB888,
            ).copy()
            self.saturation_label.setText(f'Saturated: {float(sat_mask.mean()) * 100:.2f}%')
        else:
            img_uint8 = np.ascontiguousarray(img_uint8.copy())
            qimage = QImage(
                img_uint8.tobytes(),
                width,
                height,
                width,
                QImage.Format.Format_Grayscale8,
            ).copy()
            if not overlay:
                self.saturation_label.setText('')
            elif self._full_render_failed:
                self.saturation_label.setText(SATURATION_FAILED_TEXT)
            else:
                self.saturation_label.setText(SATURATION_WAITING_TEXT)
        pixmap = QPixmap(width, height)
        pixmap.fill(QColor(0, 0, 0))
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.drawImage(0, 0, qimage)
        if self.show_visual_aids:
            # A scene states every position as a pixel corner and a QPainter
            # coordinate is the same measure, so these marks take the scene value
            # itself: no conversion, and no rounding either, or the mark for a
            # center at 12.5 would be drawn at 12.
            pen = QPen(QColor(255, 0, 0), 2)
            painter.setPen(pen)
            # Draw centers for bodies
            for b in shown.get('bodies') or []:
                center_v, center_u = _center_vu(b, shown)
                painter.drawEllipse(QRectF(center_u - 4.0, center_v - 4.0, 8.0, 8.0))
            # Draw stars as small crosses
            pen = QPen(QColor(255, 255, 0), 1)
            painter.setPen(pen)
            for s in shown.get('stars') or []:
                v, u = star_position(s, shown)
                painter.drawLine(QPointF(u - 4.0, v), QPointF(u + 4.0, v))
                painter.drawLine(QPointF(u, v - 4.0), QPointF(u, v + 4.0))
            # Draw the ring system's shared center as a small circle
            ring_system = shown.get('ring_system')
            if isinstance(ring_system, dict):
                pen = QPen(QColor(0, 255, 255), 2)
                painter.setPen(pen)
                geometry = ring_system.get('geometry') or {}
                center_v, center_u = _center_vu(geometry, shown)
                painter.drawEllipse(QRectF(center_u - 4.0, center_v - 4.0, 8.0, 8.0))
        painter.end()
        self.base_pixmap = pixmap
        self._update_display()
        self._image_label.repaint()
        viewport = self._scroll_area.viewport()
        if viewport is not None:
            viewport.repaint()

    def _update_display(self) -> None:
        """Rescale the base pixmap to the current zoom and show it."""
        if self.base_pixmap is None:
            return
        scaled_width = int(self.base_pixmap.width() * self.zoom_factor)
        scaled_height = int(self.base_pixmap.height() * self.zoom_factor)
        transform_mode = (
            Qt.TransformationMode.FastTransformation
            if self._zoom_sharp
            else Qt.TransformationMode.SmoothTransformation
        )
        scaled_pixmap = self.base_pixmap.scaled(
            scaled_width,
            scaled_height,
            Qt.AspectRatioMode.KeepAspectRatio,
            transform_mode,
        )
        self._image_label.setPixmap(scaled_pixmap)
        self._image_label.resize(scaled_width, scaled_height)

    # ---- Selection / drag-move ----
    def select_model_at(self, img_v: float, img_u: float) -> None:
        """Select the topmost model at the given image coordinates based on range ordering.

        Checks bodies and rings together, sorted by range (near to far), and selects
        the first match (topmost object).

        Parameters:
            img_v: Cursor V position in pixel corner coordinates.
            img_u: Cursor U position in pixel corner coordinates.
        """
        # The masks belong to the displayed picture, so the hit test reads the
        # scene that produced it.
        shown = self.displayed_params
        if not shown:
            self.selected_model_key = None
            return
        # While an edit leaves the scene refused, the picture shows an earlier scene.
        # Its objects can sit at other indices in the edited scene, which a drag
        # changes, so a click leaves the selection empty until the scene validates.
        if shown != self._scene():
            self.selected_model_key = None
            return
        height = int(shown['size_v'])
        width = int(shown['size_u'])
        if not (0.0 <= img_v < height and 0.0 <= img_u < width):
            self.selected_model_key = None
            return
        # The mask pixel a click lands in is the one CONTAINING the pixel corner
        # position, which is its floor; rounding would credit the click to the
        # next pixel over for the whole upper half of every pixel.
        v_i = int(img_v)
        u_i = int(img_u)

        # Collect all objects (bodies and rings) with their ranges and masks
        objects: list[tuple[float, str, int, Any]] = []  # (range, kind, index, mask)

        # Add bodies
        body_masks = self.last_meta.get('body_masks', [])
        bodies = shown.get('bodies', [])
        inv = self.last_meta.get('inventory', {})
        if body_masks and bodies:
            # body_masks is in the original order of bodies_params, so match by index
            for idx, body in enumerate(bodies):
                if idx < len(body_masks):
                    body_name = str(body.get('name', default_body_name(idx))).upper()
                    range_val = inv.get(body_name, {}).get('range', float('inf'))
                    objects.append((range_val, 'body', idx, body_masks[idx]))

        # Add the ring system.  range_km is the only depth key; a system
        # without one has no depth relation to bodies, so it hit-tests as
        # farthest here.  A hit selects the first feature's tab (the one
        # carrying the shared system controls).
        ring_masks = self.last_meta.get('ring_masks', [])
        ring_system = shown.get('ring_system')
        if ring_masks and isinstance(ring_system, dict) and scene_ring_features(self._scene()):
            range_val = float(ring_system.get('range_km') or float('inf'))
            objects.append((range_val, 'ring', 0, ring_masks[0]))

        # Sort by range (near to far = ascending range)
        objects.sort(key=lambda x: x[0])

        # Check objects in order (near to far), select first match
        for _, kind, idx, mask in objects:
            if mask is not None and bool(mask[v_i, u_i]):
                self.selected_model_key = (kind, idx)
                self._on_select(kind, idx)
                return

        # Stars: evaluate PSF contribution approx via Gaussian envelope
        # Stars are always behind bodies and rings
        star_info = self.last_meta.get('star_info', [])
        if star_info:
            # A hit-test entry states the RENDERED position pixel centric, while
            # the cursor arrives pixel corner, so the cursor crosses to the
            # renderer's system once before the two are differenced.
            centric_v = img_v - PIXEL_CENTER_TO_CORNER_PX
            centric_u = img_u - PIXEL_CENTER_TO_CORNER_PX
            for j, info in enumerate(star_info):
                cv = info['center_v']
                cu = info['center_u']
                sigma = info['sigma']
                dv = centric_v - cv
                du = centric_u - cu
                r2 = dv * dv + du * du
                # Gaussian threshold ~ 3 sigma circle, floored so a
                # PSF-free star (recorded sigma 0, a 1-px spike) still
                # offers a clickable 1-px-radius target.
                if r2 <= max(3.0 * sigma, 1.0) ** 2:
                    self.selected_model_key = ('star', j)
                    self._on_select('star', j)
                    return

        self.selected_model_key = None

    def move_selected_by(self, img_v: float, img_u: float) -> None:
        """Drag the currently selected object to follow the cursor."""
        if self.last_drag_img_vu is None or self.selected_model_key is None:
            self.last_drag_img_vu = (img_v, img_u)
            return
        prev_v, prev_u = self.last_drag_img_vu
        dv = img_v - prev_v
        du = img_u - prev_u
        kind, idx = self.selected_model_key
        if kind == 'body' and 0 <= idx < len(self._scene()['bodies']):
            body = self._scene()['bodies'][idx]
            center_v, center_u = _center_vu(body, self._scene())
            body['center_v'] = center_v + dv
            body['center_u'] = center_u + du
        elif kind == 'ring' and isinstance(self._scene().get('ring_system'), dict):
            # Dragging any ring feature moves the whole system's shared center.
            geometry = self._scene()['ring_system'].setdefault('geometry', {})
            center_v, center_u = _center_vu(geometry, self._scene())
            geometry['center_v'] = center_v + dv
            geometry['center_u'] = center_u + du
        elif kind == 'star' and 0 <= idx < len(self._scene()['stars']):
            star_v, star_u = star_position(self._scene()['stars'][idx], self._scene())
            self._scene()['stars'][idx]['v'] = star_v + dv
            self._scene()['stars'][idx]['u'] = star_u + du
        else:
            raise AssertionError(f'Unknown kind: {kind}')
        self._on_moved(kind, idx)
        self.last_drag_img_vu = (img_v, img_u)

    # ---- Save image ----
    def _full_render_image(self) -> Any:
        """Return the full render of the scene behind the picture on screen.

        If the preview is on screen, the full render is drawn now, on the UI thread.
        When the preview's scene is still the edited scene, the new render then
        replaces the preview, as a finished background render would, and the
        background render of that scene, if one is on its way, is dropped.

        Returns:
            The image on screen if it is the full render, and otherwise a new full
            render of the same scene.
        """
        if self._showing_full_render:
            return self.current_image
        scene = copy.deepcopy(self.displayed_params)
        full = render_full_frame(scene)
        if scene == self._scene():
            self.full_render_runner.cancel()
            self._show_full_render(scene, full)
        return full.image

    def save_image(self) -> None:
        """Save the full render of the picture on screen to a PNG file.

        The PNG is the full render's stretched image, without the marks or the
        saturation overlay.  If the fast preview is on screen, the full render of the
        same scene is rendered now, on the UI thread, before the file is written, and
        shown (see :meth:`_full_render_image`).
        """
        if self.current_image is None:
            QMessageBox.warning(self._parent, 'No Image', 'No image to save.')
            return
        filename, _ = QFileDialog.getSaveFileName(
            self._parent,
            'Save Image',
            'simulated_model.png',
            'PNG Images (*.png)',
        )
        if filename:
            try:
                from PIL import Image

                img_uint8 = _dn_to_display_uint8(self._full_render_image())
                Image.fromarray(img_uint8, mode='L').save(filename)
            except Exception as e:
                QMessageBox.critical(self._parent, 'Error', f'Failed to save image:\n{e!s}')

    # ---- Pan / zoom / cursor ----
    def _on_press(self, event: QMouseEvent) -> None:
        """Start a left-button pan or right-button object selection."""
        if event.button() == Qt.MouseButton.LeftButton:
            self._zoom_ctl.on_mouse_press(event)
            self._image_label.setCursor(Qt.CursorShape.ClosedHandCursor)
        elif event.button() == Qt.MouseButton.RightButton:
            img_v, img_u = self.label_pos_to_image_vu(event.position())
            self.select_model_at(img_v, img_u)
            self._right_drag_active = True
            self.last_drag_img_vu = (img_v, img_u)

    def _on_move(self, event: QMouseEvent) -> None:
        """Pan or drag the selected object and update the status bar."""
        self._zoom_ctl.on_mouse_move(event)
        self.update_status_bar(event.position())
        if self._right_drag_active and self.selected_model_key is not None:
            img_v, img_u = self.label_pos_to_image_vu(event.position())
            self.move_selected_by(img_v, img_u)

    def _on_release(self, event: QMouseEvent) -> None:
        """End a left-button pan or right-button drag."""
        if event.button() == Qt.MouseButton.LeftButton:
            self._zoom_ctl.on_mouse_release(event)
        elif event.button() == Qt.MouseButton.RightButton:
            self._right_drag_active = False
            self.last_drag_img_vu = None

    def _on_wheel(self, event: QWheelEvent) -> None:
        """Zoom the picture on a wheel event."""
        self._zoom_ctl.on_wheel(event)

    def _zoom_in(self) -> None:
        """Zoom in about the viewport center."""
        if self.base_pixmap is not None:
            self._zoom_ctl.zoom_in_center()

    def _zoom_out(self) -> None:
        """Zoom out about the viewport center."""
        if self.base_pixmap is not None:
            self._zoom_ctl.zoom_out_center()

    def _reset_view(self) -> None:
        """Reset the zoom to 1x and refresh the display."""
        self.zoom_factor = 1.0
        self.zoom_label.setText(f'Zoom: {self.zoom_factor:.2f}x')
        self._update_display()

    def label_pos_to_image_vu(self, label_pos: QPointF) -> tuple[float, float]:
        """Convert a label position to an image (v, u) position.

        A Qt event position is a continuous pixel corner coordinate, the same measure
        used by a scene for every position, and the zoom divide keeps it continuous.
        Taking the whole number first would quantize the result to multiples of
        ``1 / zoom``, and at zoom 1 no cursor position could then give a pixel's
        center at all.

        Parameters:
            label_pos: Cursor position in label coordinates.

        Returns:
            ``(v, u)`` in image pixel corner coordinates.
        """
        img_u = float(label_pos.x()) / self.zoom_factor
        img_v = float(label_pos.y()) / self.zoom_factor
        return img_v, img_u

    def update_status_bar(self, label_pos: QPointF) -> None:
        """Update the status bar with the cursor's (v, u) and pixel value.

        The printed position is the continuous pixel corner one; the sampled pixel
        is the one containing it, which is its floor.

        Parameters:
            label_pos: Cursor position in label coordinates.
        """
        self.zoom_label.setText(f'Zoom: {self.zoom_factor:.2f}x')
        if self.current_image is None:
            self.status_label.setText(NO_CURSOR_TEXT)
            return
        img_v, img_u = self.label_pos_to_image_vu(label_pos)
        height, width = self.current_image.shape
        if 0 <= img_v < height and 0 <= img_u < width:
            val = self.current_image[int(img_v), int(img_u)]
            self.status_label.setText(f'V, U: {img_v:8.2f}, {img_u:8.2f}  Value: {val:9.6f}')
        else:
            self.status_label.setText(NO_CURSOR_TEXT)

    # ---- Visual toggles ----
    def set_visual_aids(self, shown: bool) -> None:
        """Show or hide the marks for the body, star, and ring centers.

        Parameters:
            shown: True to show the marks.
        """
        self.show_visual_aids = shown
        if self.current_image is not None:
            self.base_pixmap = None
            self.display_image()

    def set_zoom_sharp(self, sharp: bool) -> None:
        """Choose nearest-neighbor (sharp) or smooth zoom scaling.

        Parameters:
            sharp: True for nearest-neighbor scaling.
        """
        self._zoom_sharp = sharp
        self._update_display()
