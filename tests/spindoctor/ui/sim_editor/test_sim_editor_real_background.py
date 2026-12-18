"""The scene editor's real-frame background: its checkbox, loader, cache, and blend.

A scene that names a ``real_frame`` can show that real frame mixed into the picture.
These tests replace the loader and the navigated-frame render with stand-ins, so no
holdings are read and no real scene renders; the blend is a pure function on arrays.

Qt runs headless (offscreen platform).
"""

import os
import threading
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

try:
    from PyQt6.QtWidgets import QApplication, QMessageBox
except (ImportError, OSError) as exc:
    pytest.skip(
        f'PyQt6/QtWidgets not available: {exc}',
        allow_module_level=True,
    )

from scipy.ndimage import maximum_filter
from tests.config import REQUIRES_EXTERNAL_DATA
from tests.spindoctor.ui.sim_editor.sim_editor_waits import (
    NEVER_IDLE_SEC,
    process_until,
    render_fully,
    wait_for_background_renders,
)

from spindoctor.config import DEFAULT_CONFIG
from spindoctor.obs.sim_real_frame import load_real_frame, scene_camera
from spindoctor.sim.render.driver import render_scene
from spindoctor.sim.scene.truth import RealFrame
from spindoctor.sim.twin import build_twin_scene
from spindoctor.ui.sim_editor import CreateSimulatedImageModel
from spindoctor.ui.sim_editor.real_background import (
    LoadedFrame,
    RealFrameLoader,
    blend_images,
    real_frame_key,
)
from spindoctor.ui.sim_editor.render_display import NO_REAL_CAMERA_TEXT, _dn_to_display_uint8
from spindoctor.ui.sim_editor.verdict import NavigatedFrame, navigated_frame

SIZE = 256
BINNING = 4


def _twin_scene(**extra: Any) -> dict[str, Any]:
    """A small scene of a Cassini NAC frame that names its real frame."""
    return {
        'instrument': 'coiss_nac',
        'size_v': SIZE,
        'size_u': SIZE,
        'random_seed': 1,
        'detector': {'binning': BINNING},
        'real_frame': {'dataset': 'coiss_saturn', 'image': 'N1634226853'},
        **extra,
    }


def _fake_loaded(shape: tuple[int, int] = (SIZE, SIZE), *, camera_block: Any = None) -> LoadedFrame:
    """A real frame whose pixels are a ramp, taken by the scene's camera unless told otherwise."""
    section, name = scene_camera('coiss_nac')[0]
    if camera_block is None:
        camera_block = DEFAULT_CONFIG.camera_block(section, name)
    obs = SimpleNamespace(data_shape_vu=shape, inst_config=camera_block)
    image = np.arange(shape[0] * shape[1], dtype=np.float64).reshape(shape)
    return LoadedFrame(obs=obs, image=image)  # type: ignore[arg-type]


class _Stubs:
    """Stand-ins for the loader and the navigated-frame render that record their calls."""

    def __init__(self, loaded: LoadedFrame | BaseException) -> None:
        """Create the stand-ins; the loader returns ``loaded`` or raises it."""
        self.loaded = loaded
        self.loads: list[dict[str, Any]] = []
        self.verdict_obs: list[Any] = []
        self.verdict_thread: threading.Thread | None = None

    def load(self, sim_params: dict[str, Any]) -> LoadedFrame:
        """Record the load, then answer or raise."""
        self.loads.append(sim_params['real_frame'])
        if isinstance(self.loaded, BaseException):
            raise self.loaded
        return self.loaded

    def verdict(self, sim_params: dict[str, Any], real_obs: Any) -> NavigatedFrame:
        """Record the real observation the render was given; return a ramp frame."""
        self.verdict_obs.append(real_obs)
        self.verdict_thread = threading.current_thread()
        ramp = np.arange(SIZE * SIZE, dtype=np.float64).reshape(SIZE, SIZE)
        return NavigatedFrame(summary='stub summary', image=ramp[::-1].copy())


@pytest.fixture(autouse=True)
def _no_error_dialog(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail on an error dialog, which would otherwise wait offscreen for a click."""

    def _raise(*args: Any, **kwargs: Any) -> None:
        raise AssertionError(f'error dialog raised: {args[1:]!r}')

    monkeypatch.setattr(QMessageBox, 'critical', staticmethod(_raise))


def _editor(qapp: QApplication, stubs: _Stubs) -> Any:
    """An editor on a twin scene, with the stand-ins in place of the loader and render."""
    model = CreateSimulatedImageModel(
        full_render_delay_sec=NEVER_IDLE_SEC,
        verdict_work=stubs.verdict,
        real_frame_work=stubs.load,
    )
    model.apply_scene(_twin_scene())
    return model


def _message(model: Any) -> str:
    """The status bar's current message."""
    return str(model.statusBar().currentMessage())


def _turn_on(model: Any) -> None:
    """Check the real-frame box and wait for the load and the navigated frame."""
    model.display.update_image()
    model._real_background_check.setChecked(True)
    wait_for_background_renders(model)
    process_until(lambda: not model.display.real_frame_loader.is_busy)
    wait_for_background_renders(model)


def test_the_checkbox_is_disabled_while_the_scene_names_no_real_frame(qapp: QApplication) -> None:
    """A new scene has no real frame, so the checkbox is not offered."""
    model = CreateSimulatedImageModel(full_render_delay_sec=NEVER_IDLE_SEC)
    assert not model._real_background_check.isEnabled()


def test_the_checkbox_is_enabled_once_the_scene_names_a_real_frame(qapp: QApplication) -> None:
    """Loading a scene with a real_frame offers the checkbox."""
    model = _editor(qapp, _Stubs(_fake_loaded()))
    assert model._real_background_check.isEnabled()


def test_the_checkbox_goes_off_and_disabled_when_the_real_frame_is_cleared(
    qapp: QApplication,
) -> None:
    """A scene that loses its real_frame turns the background off and disables the box."""
    model = _editor(qapp, _Stubs(_fake_loaded()))
    _turn_on(model)
    model.apply_scene({k: v for k, v in _twin_scene().items() if k != 'real_frame'})
    assert not model._real_background_check.isEnabled()
    assert not model._real_background_check.isChecked()


def test_a_frame_that_cannot_be_loaded_turns_the_checkbox_off_with_the_reason(
    qapp: QApplication,
) -> None:
    """A loader that raises leaves the box unchecked and the status bar giving the reason."""
    model = _editor(qapp, _Stubs(FileNotFoundError('no holdings here')))
    _turn_on(model)
    assert not model._real_background_check.isChecked()
    assert 'Real frame not loaded: FileNotFoundError: no holdings here' in _message(model)


def test_a_frame_of_another_size_is_reported(qapp: QApplication) -> None:
    """A frame whose size differs from the scene's is named in the status bar."""
    model = _editor(qapp, _Stubs(_fake_loaded((SIZE * 2, SIZE * 2))))
    _turn_on(model)
    assert 'the scene is 256 x 256 pixels (v x u), but the frame is 512 x 512' in _message(model)


def test_a_frame_of_another_camera_is_reported(qapp: QApplication) -> None:
    """A frame taken by a camera other than the scene's is named in the status bar."""
    model = _editor(qapp, _Stubs(_fake_loaded(camera_block=object())))
    _turn_on(model)
    assert 'but the frame was taken by an unidentified camera' in _message(model)


def test_the_blend_at_zero_is_the_simulated_stretch() -> None:
    """With none of the real frame showing, the mix is the simulated image's stretch."""
    simulated = _dn_to_display_uint8(np.arange(16.0).reshape(4, 4))
    real = _dn_to_display_uint8(np.arange(16.0).reshape(4, 4)[::-1] * 7.0)
    assert np.array_equal(blend_images(simulated, real, 0.0), simulated)


def test_the_blend_at_one_is_the_real_stretch() -> None:
    """With all of the real frame showing, the mix is the real frame's stretch."""
    simulated = _dn_to_display_uint8(np.arange(16.0).reshape(4, 4))
    real = _dn_to_display_uint8(np.arange(16.0).reshape(4, 4)[::-1] * 7.0)
    assert np.array_equal(blend_images(simulated, real, 1.0), real)


def test_the_blend_between_is_the_linear_mix() -> None:
    """Between the two, the mix is the weighted sum of the two stretches."""
    simulated = np.array([[0, 100], [200, 255]], dtype=np.uint8)
    real = np.array([[255, 100], [0, 55]], dtype=np.uint8)
    assert blend_images(simulated, real, 0.25).tolist() == [[64, 100], [150, 205]]


def test_the_background_mixes_the_real_frame_into_the_navigated_frame(
    qapp: QApplication,
) -> None:
    """At the slider's two ends, the picture is each frame's own stretch."""
    stubs = _Stubs(_fake_loaded())
    model = _editor(qapp, stubs)
    _turn_on(model)
    navigated = stubs.verdict(_twin_scene(), None).image
    model._real_weight_slider.setValue(0)
    low, _ = model.display._blended_stretch()
    model._real_weight_slider.setValue(100)
    high, _ = model.display._blended_stretch()
    assert np.array_equal(low, _dn_to_display_uint8(navigated))
    assert np.array_equal(high, _dn_to_display_uint8(_fake_loaded().image))


def test_the_navigated_render_is_given_the_real_observation_once_it_is_loaded(
    qapp: QApplication,
) -> None:
    """The render after the load is handed the real observation, to warp a twin through."""
    stubs = _Stubs(_fake_loaded())
    model = _editor(qapp, stubs)
    _turn_on(model)
    assert stubs.verdict_obs[-1] is stubs.loaded.obs  # type: ignore[union-attr]


def test_the_navigated_render_runs_off_the_ui_thread(qapp: QApplication) -> None:
    """The render the background waits for runs on the worker thread."""
    stubs = _Stubs(_fake_loaded())
    model = _editor(qapp, stubs)
    _turn_on(model)
    assert stubs.verdict_thread is not threading.current_thread()


def test_a_frame_is_loaded_once_per_dataset_and_image(qapp: QApplication) -> None:
    """Switching the background off and on, and editing the scene, read the frame once."""
    stubs = _Stubs(_fake_loaded())
    model = _editor(qapp, stubs)
    _turn_on(model)
    model._real_background_check.setChecked(False)
    _turn_on(model)
    model.sim_params['offset_u'] = 2.0
    render_fully(model)
    wait_for_background_renders(model)
    assert len(stubs.loads) == 1


def test_a_twin_without_its_frame_is_drawn_without_the_real_camera(qapp: QApplication) -> None:
    """With the background off, the status line says the real camera is not in the render."""
    model = _editor(qapp, _Stubs(_fake_loaded()))
    model.sim_params['offset_u'] = 2.0
    render_fully(model)
    wait_for_background_renders(model)
    assert model.display.units_label.text() == f'stub summary; {NO_REAL_CAMERA_TEXT}'


def test_the_status_line_drops_the_note_once_the_real_camera_is_in_the_render(
    qapp: QApplication,
) -> None:
    """With the real frame loaded and on, the render carries the camera and no note."""
    model = _editor(qapp, _Stubs(_fake_loaded()))
    _turn_on(model)
    assert model.display.units_label.text() == 'stub summary'


def test_the_background_changes_no_scene_key(qapp: QApplication) -> None:
    """Showing the real frame leaves the scene as it was."""
    model = _editor(qapp, _Stubs(_fake_loaded()))
    before = dict(model.sim_params)
    _turn_on(model)
    assert model.sim_params == before


def test_the_loader_keeps_each_frame_under_its_dataset_and_image(qapp: QApplication) -> None:
    """The cache answers for the frame a scene names, and for no other."""
    stubs = _Stubs(_fake_loaded())
    loader = RealFrameLoader(None, work=stubs.load)
    loader.request(_twin_scene())
    process_until(lambda: not loader.is_busy)
    other = _twin_scene(real_frame={'dataset': 'coiss_saturn', 'image': 'N0000000000'})
    assert loader.cached(_twin_scene()) is stubs.loaded
    assert loader.cached(other) is None


def test_the_key_of_a_scene_without_a_real_frame_is_none() -> None:
    """A scene with no real_frame block, or a half-set one, names no frame."""
    assert real_frame_key({'real_frame': {'dataset': 'coiss_saturn'}}) is None


def _peak_centroids(image: np.ndarray, count: int) -> np.ndarray:
    """The (v, u) centroids of an image's ``count`` brightest local maxima, brightest first."""
    background = np.median(image)
    peaks = (image == maximum_filter(image, size=7)) & (image > background)
    vs, us = np.nonzero(peaks)
    order = np.argsort(image[vs, us])[::-1][:count]
    centroids = []
    for v, u in zip(vs[order], us[order], strict=True):
        if 3 <= v < image.shape[0] - 3 and 3 <= u < image.shape[1] - 3:
            window = image[v - 2 : v + 3, u - 2 : u + 3] - background
            window = np.clip(window, 0.0, None)
            grid_v, grid_u = np.mgrid[-2:3, -2:3]
            centroids.append(
                [
                    v + (window * grid_v).sum() / window.sum() + 0.5,
                    u + (window * grid_u).sum() / window.sum() + 0.5,
                ]
            )
    return np.array(centroids)


def _stars_matching_the_real_frame(drawn: np.ndarray, real_peaks: np.ndarray) -> int:
    """How many of a drawing's brightest stars sit within 0.5 px of a real star.

    The twin is drawn where the catalog predicts the stars, and the real frame has its
    own pointing error, a shift common to every star.  The shift is the most voted for
    difference between a drawn star and a real one, and is taken out before matching.
    """
    drawn_peaks = _peak_centroids(drawn, 40)
    gaps = (real_peaks[None, :, :] - drawn_peaks[:, None, :]).reshape(-1, 2)
    near = gaps[np.hypot(*gaps.T) < 12.0]
    edges = np.arange(-12.0, 12.5, 0.5)
    votes, v_edges, u_edges = np.histogram2d(near[:, 0], near[:, 1], bins=[edges, edges])
    v_bin, u_bin = np.unravel_index(np.argmax(votes), votes.shape)
    shift = np.array([v_edges[v_bin] + 0.25, u_edges[u_bin] + 0.25])
    count = 0
    for peak in drawn_peaks:
        remaining = real_peaks - peak - shift
        count += int(np.min(np.hypot(*remaining.T)) <= 0.5)
    return count


@REQUIRES_EXTERNAL_DATA
@pytest.mark.integration
def test_a_twins_navigated_frame_lines_up_with_its_real_frame() -> None:
    """With no planted error, the camera warp puts more drawn stars on real ones."""
    frame = RealFrame(dataset='coiss_saturn', image='W1580760393')
    real = load_real_frame(frame, config=DEFAULT_CONFIG)
    scene = build_twin_scene(real, frame, config=DEFAULT_CONFIG, planted_offset_vu=(0.0, 0.0)).scene
    scene['scene_name'] = 'twin_background_test'
    scene['schema_version'] = 2
    real_peaks = _peak_centroids(np.asarray(real.data, dtype=np.float64), 300)
    warped = _stars_matching_the_real_frame(navigated_frame(scene, real).image, real_peaks)
    flat = _stars_matching_the_real_frame(navigated_frame(scene, None).image, real_peaks)
    assert warped >= 20
    assert warped > flat


def test_the_navigated_frame_is_the_render_with_the_planted_offset() -> None:
    """The render hands back the frame the navigator reads, not just its summary."""
    scene = {
        'instrument': 'generic',
        'size_v': 64,
        'size_u': 64,
        'random_seed': 1,
        'offset_v': 3.0,
        'offset_u': -2.0,
    }
    frame = navigated_frame(scene, None)
    expected, _ = render_scene(scene, ignore_offset=False)
    assert np.array_equal(frame.image, expected)
