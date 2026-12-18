"""The scene editor's navigated-frame verdict, rendered off the UI thread.

With a planted offset, the status bar first names the units with ``verdict
pending`` and then shows the navigated frame's summary when the worker's render
finishes.  The editor asks for that render once it has been idle for a moment; these
tests ask for it directly, as the idle timer would.  Most tests replace the worker's
render with a gated stand-in, so they decide when each render finishes; one renders a
real scene end to end.

Qt runs headless (offscreen platform).
"""

import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

try:
    from PyQt6 import sip
    from PyQt6.QtWidgets import QApplication, QMessageBox
except (ImportError, OSError) as exc:
    pytest.skip(
        f'PyQt6/QtWidgets not available: {exc}',
        allow_module_level=True,
    )

from tests.spindoctor.ui.sim_editor.sim_editor_waits import (
    NEVER_IDLE_SEC,
    TIMEOUT_SEC,
    process_until,
    render_fully,
    wait_for_background_renders,
)

from spindoctor.config import DEFAULT_CONFIG
from spindoctor.sim.instruments.navigator_link import resolve_sim_inst_config
from spindoctor.sim.render.driver import render_scene
from spindoctor.sim.render.settings import resolve_render_settings
from spindoctor.sim.scene.validate import parse_scene
from spindoctor.ui.sim_editor import CreateSimulatedImageModel
from spindoctor.ui.sim_editor import verdict as verdict_module
from spindoctor.ui.sim_editor import worker as worker_module
from spindoctor.ui.sim_editor.frame_status import frame_units_summary
from spindoctor.ui.sim_editor.verdict import NavigatedFrame


@pytest.fixture
def model(qapp: QApplication, request: pytest.FixtureRequest) -> Any:
    """A freshly constructed simulated-image editor model on its default scene.

    Its verdict is the test's ``gated`` stand-in when the test takes one.
    """
    if 'gated' in request.fixturenames:
        return CreateSimulatedImageModel(
            full_render_delay_sec=NEVER_IDLE_SEC, verdict_work=request.getfixturevalue('gated')
        )
    return CreateSimulatedImageModel(full_render_delay_sec=NEVER_IDLE_SEC)


def _wait_for_verdict(model: Any) -> None:
    """Run the Qt event loop until no verdict render is running or waiting."""
    process_until(lambda: not model.display.verdict_runner.is_busy)


class _GatedSummary:
    """A stand-in for the worker's render that finishes only when released.

    Each call records the scene's ``offset_u`` and the scene itself, and blocks on
    its own gate; the released call returns ``'summary of offset_u <value>'``, or
    raises ``error``.
    """

    def __init__(self, error: BaseException | None = None) -> None:
        """Create the stand-in, optionally failing every call with ``error``."""
        self.calls: list[float] = []
        self.scenes: list[dict[str, Any]] = []
        self.threads: list[threading.Thread] = []
        self._gates: list[threading.Event] = []
        self._lock = threading.Lock()
        self._error = error

    def __call__(self, sim_params: dict[str, Any], real_obs: Any = None) -> NavigatedFrame:
        """Record the call, wait for its gate, then answer or raise."""
        gate = threading.Event()
        with self._lock:
            self.calls.append(float(sim_params['offset_u']))
            self.scenes.append(sim_params)
            self.threads.append(threading.current_thread())
            self._gates.append(gate)
        if not gate.wait(TIMEOUT_SEC):
            raise TimeoutError('the test never released this render')
        if self._error is not None:
            raise self._error
        return NavigatedFrame(
            summary=f'summary of offset_u {sim_params["offset_u"]:g}', image=np.zeros((2, 2))
        )

    def release(self, index: int) -> None:
        """Let call ``index`` finish, running the event loop until it has started."""
        process_until(lambda: len(self._gates) > index)
        self._gates[index].set()


@pytest.fixture(autouse=True)
def _no_error_dialog(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail on an error dialog, which would otherwise wait offscreen for a click."""

    def _raise(*args: Any, **kwargs: Any) -> None:
        raise AssertionError(f'error dialog raised: {args[1:]!r}')

    monkeypatch.setattr(QMessageBox, 'critical', staticmethod(_raise))


@pytest.fixture
def gated() -> _GatedSummary:
    """A gated stand-in for the verdict's worker render."""
    return _GatedSummary()


def _edit_offset(model: Any, offset_u: float) -> None:
    """Plant ``offset_u``, draw the preview, and start the background renders."""
    model.sim_params['offset_u'] = offset_u
    model.display.update_image()
    model.display.start_full_renders()


def _shown_summary(model: Any) -> str:
    """The status text of the image on screen, under the scene's instrument."""
    inst_config = resolve_sim_inst_config(DEFAULT_CONFIG, model.sim_params['instrument'])
    return frame_units_summary(model.display.current_image, inst_config)


def _set_offscreen_body_scene(model: Any) -> None:
    """A 128 x 128 ``coiss_calib_nac`` frame whose planted offset moves its only body out."""
    model.sim_params.pop('noise', None)
    model.sim_params.update(
        {
            'size_v': 128,
            'size_u': 128,
            'instrument': 'coiss_calib_nac',
            'offset_u': 20.0,
            'bodies': [
                {
                    'name': 'RHEA',
                    'center_v': 64.0,
                    'center_u': 118.0,
                    'semi_a_px': 3.0,
                    'semi_b_px': 3.0,
                    'semi_c_px': 3.0,
                }
            ],
            'sun': {'illumination_angle': 0.0, 'phase_angle': 0.0},
        }
    )


def test_units_label_says_the_verdict_is_pending_after_the_preview(model: Any) -> None:
    """The preview's render leaves the units and a pending verdict on the label."""
    _set_offscreen_body_scene(model)
    model.display.update_image()
    assert model.display.units_label.text() == 'I/F: verdict pending'


def test_units_label_reads_the_navigated_frame(model: Any) -> None:
    """The label says blank when the planted offset moves the only body out of the frame."""
    _set_offscreen_body_scene(model)
    render_fully(model)
    assert (
        '(peak below 0.0001: the navigator classifies it blank)' in model.display.units_label.text()
    )


def test_units_label_tooltip_lists_the_render_settings(model: Any) -> None:
    """After the full render, the label's tooltip lists what the render resolved."""
    _set_offscreen_body_scene(model)
    render_fully(model)
    assert 'Seeds: random_seed' in model.display.units_label.toolTip()


def test_units_label_tooltip_describes_the_preview_on_screen(model: Any) -> None:
    """A preview replacing the full render replaces the tooltip with its own settings."""
    _set_offscreen_body_scene(model)
    render_fully(model)
    model.sim_params['random_seed'] = 8
    model.display.update_image()
    assert 'Seeds: random_seed 8' in model.display.units_label.toolTip()


def test_a_stale_verdict_never_reaches_the_label(model: Any, gated: _GatedSummary) -> None:
    """A render that finishes after a newer edit leaves the label pending."""
    _edit_offset(model, 5.0)
    _edit_offset(model, 7.0)
    gated.release(0)
    # The newer request starts only once the stale render has been collected.
    process_until(lambda: len(gated.calls) == 2)
    assert model.display.units_label.text() == 'DN: verdict pending'
    gated.release(1)


def test_a_verdict_for_a_changed_scene_never_reaches_the_label(
    model: Any, gated: _GatedSummary
) -> None:
    """A render finishing after an edit, before the edit's preview, leaves the label pending."""
    _edit_offset(model, 5.0)
    model.sim_params['offset_u'] = 7.0
    gated.release(0)
    _wait_for_verdict(model)
    assert model.display.units_label.text() == 'DN: verdict pending'


def test_the_latest_edit_gets_its_verdict(model: Any, gated: _GatedSummary) -> None:
    """After the stale render, the newest edit's render runs and its summary is shown."""
    _edit_offset(model, 5.0)
    _edit_offset(model, 7.0)
    gated.release(0)
    gated.release(1)
    _wait_for_verdict(model)
    assert model.display.units_label.text() == 'summary of offset_u 7'


def test_rapid_edits_render_only_the_running_and_the_latest_scene(
    model: Any, gated: _GatedSummary
) -> None:
    """Edits made during a render replace each other; only the last one renders next."""
    _edit_offset(model, 5.0)
    for offset_u in (6.0, 7.0, 8.0):
        _edit_offset(model, offset_u)
    gated.release(0)
    gated.release(1)
    _wait_for_verdict(model)
    assert gated.calls == [5.0, 8.0]


def test_the_worker_gets_its_own_copy_of_the_scene(model: Any, gated: _GatedSummary) -> None:
    """Edits to the editor's scene after the request, nested ones included, miss the worker."""
    model.sim_params['noise'] = {'read_noise_dn': 4.0}
    _edit_offset(model, 5.0)
    model.sim_params['offset_u'] = 9.0
    model.sim_params['noise']['read_noise_dn'] = 77.0
    model.sim_params['noise']['dark_current_e_per_sec'] = 3.0
    gated.release(0)
    _wait_for_verdict(model)
    worker_scene = gated.scenes[0]
    assert worker_scene['offset_u'] == 5.0
    assert worker_scene['noise'] == {'read_noise_dn': 4.0}


def test_the_render_runs_off_the_ui_thread(model: Any, gated: _GatedSummary) -> None:
    """The navigated render runs on a thread other than the one driving the editor."""
    _edit_offset(model, 5.0)
    gated.release(0)
    _wait_for_verdict(model)
    assert gated.threads[0] is not threading.current_thread()


def test_the_label_is_written_only_on_the_ui_thread(
    model: Any, gated: _GatedSummary, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every write to the status label happens on the UI thread, the result's included."""
    label = model.display.units_label
    writers: list[threading.Thread] = []
    real_set_text = label.setText

    def _recording_set_text(text: str) -> None:
        writers.append(threading.current_thread())
        real_set_text(text)

    monkeypatch.setattr(label, 'setText', _recording_set_text)
    _edit_offset(model, 5.0)
    gated.release(0)
    _wait_for_verdict(model)
    assert label.text() == 'summary of offset_u 5'
    assert {thread.name for thread in writers} == {threading.current_thread().name}


def test_a_failed_verdict_render_reaches_the_label(qapp: QApplication) -> None:
    """An exception in the worker's render is reported on the status label."""
    failing = _GatedSummary(error=RuntimeError('verdict boom'))
    model = CreateSimulatedImageModel(full_render_delay_sec=NEVER_IDLE_SEC, verdict_work=failing)
    _edit_offset(model, 5.0)
    failing.release(0)
    _wait_for_verdict(model)
    assert model.display.units_label.text() == 'verdict render failed: RuntimeError: verdict boom'


def test_a_failed_verdict_render_prints_its_traceback(
    qapp: QApplication, capsys: pytest.CaptureFixture[str]
) -> None:
    """An exception in the worker's render is printed to standard error with its traceback."""
    failing = _GatedSummary(error=RuntimeError('verdict boom'))
    model = CreateSimulatedImageModel(full_render_delay_sec=NEVER_IDLE_SEC, verdict_work=failing)
    _edit_offset(model, 5.0)
    failing.release(0)
    _wait_for_verdict(model)
    err = capsys.readouterr().err
    assert 'Navigated-frame verdict render failed' in err
    assert 'Traceback' in err
    assert 'RuntimeError: verdict boom' in err


def test_a_base_exception_in_the_worker_reaches_the_label(qapp: QApplication) -> None:
    """An exception outside Exception still reports, so the label never goes blank."""
    failing = _GatedSummary(error=SystemExit('worker exit'))
    model = CreateSimulatedImageModel(full_render_delay_sec=NEVER_IDLE_SEC, verdict_work=failing)
    _edit_offset(model, 5.0)
    failing.release(0)
    _wait_for_verdict(model)
    assert model.display.units_label.text() == 'verdict render failed: SystemExit: worker exit'


class _UnstartableThread(threading.Thread):
    """A thread whose start fails, as it does when the process can't make threads."""

    def start(self) -> None:
        """Fail the way ``threading.Thread.start`` does without a free thread."""
        raise RuntimeError("can't start new thread")


def test_a_thread_that_fails_to_start_reaches_the_label(
    model: Any, gated: _GatedSummary, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A worker thread that can't start reports the failure and leaves the runner idle."""
    monkeypatch.setattr(threading, 'Thread', _UnstartableThread)
    _edit_offset(model, 5.0)
    assert (
        model.display.units_label.text()
        == "verdict render failed: RuntimeError: can't start new thread"
    )
    assert model.display.verdict_runner.is_busy is False


def test_a_scene_without_an_offset_starts_no_verdict_render(
    model: Any, gated: _GatedSummary
) -> None:
    """An offset-free scene's status text comes from the full render, with no verdict."""
    render_fully(model)
    assert gated.calls == []
    assert model.display.units_label.text() == _shown_summary(model)


_HAZE_REFUSAL = 'required unless haze_model is set'


def _body_panel(model: Any) -> Any:
    """Add a body, render the preview, and return the body's panel."""
    model.object_tabs.add_body()
    model._updater.immediate_update()
    return model.object_tabs.body_panels[0]


def _set_haze_asymmetry(model: Any, panel: Any, on: bool) -> None:
    """Set or clear the haze's asymmetry and redraw, as the debounced update does.

    An atmosphere that sets only its asymmetry lacks the column that validation requires.
    """
    panel.rows()['atmosphere.g'].set_check.setChecked(on)
    model._updater.immediate_update()


def _move_body(model: Any, panel: Any) -> None:
    """Set the body's center 40 pixels down and redraw."""
    row = panel.rows()['center_v']
    row.set_check.setChecked(True)
    row.editor.setValue(row.editor.value() + 40.0)
    model._updater.immediate_update()


def test_a_refused_scene_keeps_the_last_valid_picture(model: Any) -> None:
    """Edits made while the scene is refused leave the last valid picture on screen."""
    panel = _body_panel(model)
    valid_picture = model.display.current_image.copy()
    _set_haze_asymmetry(model, panel, True)
    # Moving the body would change the picture if the refused scene were drawn.
    _move_body(model, panel)
    assert np.array_equal(model.display.current_image, valid_picture)


def test_a_refused_scene_keeps_its_marks_on_the_last_picture(model: Any) -> None:
    """Redrawing while the scene is refused draws the marks of the displayed scene."""
    panel = _body_panel(model)
    valid_pixmap = model.display.base_pixmap.toImage()
    _set_haze_asymmetry(model, panel, True)
    _move_body(model, panel)
    # Toggling an overlay redraws from the stored picture without re-rendering.
    model.display.display_image()
    assert model.display.base_pixmap.toImage() == valid_pixmap


def test_the_preview_leaves_out_the_planted_offset(model: Any) -> None:
    """The preview draws the scene without its planted offset and roll."""
    model.object_tabs.add_body()
    model.sim_params['offset_u'] = 5.0
    model.display.update_image()
    offset_free, _ = render_scene(model.sim_params, ignore_offset=True, preview=True)
    navigated, _ = render_scene(model.sim_params, ignore_offset=False, preview=True)
    assert np.array_equal(model.display.current_image, offset_free)
    assert not np.array_equal(model.display.current_image, navigated)


def test_a_refused_scene_shows_the_reason(model: Any) -> None:
    """A widget edit that makes the scene invalid puts the refusal on the status bar."""
    panel = _body_panel(model)
    _set_haze_asymmetry(model, panel, True)
    assert _HAZE_REFUSAL in model.display.units_label.text()


def test_a_refused_scene_shows_the_reason_in_the_body_panel(model: Any) -> None:
    """The body's panel shows the refusal line that refers to the body."""
    panel = _body_panel(model)
    _set_haze_asymmetry(model, panel, True)
    assert _HAZE_REFUSAL in panel.refusal.text()


def test_fixing_a_refused_scene_renders_the_new_picture(model: Any) -> None:
    """Once an edit makes a refused scene valid again, the preview draws it."""
    panel = _body_panel(model)
    initial = model.display.current_image.copy()
    _set_haze_asymmetry(model, panel, True)
    _move_body(model, panel)
    _set_haze_asymmetry(model, panel, False)
    expected, _ = render_scene(model.sim_params, ignore_offset=True, preview=True)
    assert np.array_equal(model.display.current_image, expected)
    assert not np.array_equal(model.display.current_image, initial)


def test_a_refused_scene_with_an_offset_does_not_start_a_verdict(
    model: Any, gated: _GatedSummary
) -> None:
    """A refused scene that plants an offset does not start a verdict render."""
    model.sim_params['unknown_probe_key'] = 1
    _edit_offset(model, 5.0)
    assert gated.calls == []
    assert model.display.verdict_runner.is_busy is False
    assert model.display.units_label.text() == (
        "scene would be refused: sim_params: unknown keys: ['unknown_probe_key']"
    )


def test_a_refusal_drops_the_running_verdict(model: Any, gated: _GatedSummary) -> None:
    """A verdict requested before the scene was refused never replaces the refusal."""
    _edit_offset(model, 5.0)
    model.sim_params['unknown_probe_key'] = 1
    _edit_offset(model, 6.0)
    gated.release(0)
    _wait_for_verdict(model)
    assert model.display.units_label.text() == (
        "scene would be refused: sim_params: unknown keys: ['unknown_probe_key']"
    )


def _two_overlapping_bodies(model: Any) -> None:
    """Put two bodies on one center without a range, a scene refused only by the render."""
    body = {
        'center_v': 64.0,
        'center_u': 64.0,
        'semi_a_px': 10.0,
        'semi_b_px': 10.0,
        'semi_c_px': 10.0,
    }
    model.sim_params.update(
        {
            'size_v': 128,
            'size_u': 128,
            'sun': {'illumination_angle': 0.0, 'phase_angle': 0.0},
            'bodies': [{**body, 'name': 'BODY1'}, {**body, 'name': 'BODY2'}],
        }
    )


@pytest.mark.parametrize('redraws', [1, 2])
def test_a_scene_the_render_refuses_shows_the_refusal(model: Any, redraws: int) -> None:
    """Each redraw of a scene refused only by the render shows the refusal in the status bar."""
    _two_overlapping_bodies(model)
    for _ in range(redraws):
        model.display.update_image()
    assert model.display.units_label.text() == (
        "scene would be refused: objects 'BODY2' and 'BODY1' overlap but do not both carry "
        'an explicit range_km; set range_km on both to order them'
    )


def test_a_preview_that_fails_on_a_valid_scene_opens_the_error_dialog(
    model: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If the preview fails on a valid scene, the dialog reports the render error."""
    dialogs: list[str] = []

    def _fail(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError('preview failed')

    monkeypatch.setattr('spindoctor.ui.sim_editor.render_display.render_scene', _fail)
    monkeypatch.setattr(
        QMessageBox, 'critical', staticmethod(lambda *args: dialogs.append(args[2]))
    )
    model.display.update_image()
    assert dialogs == ['Failed to preview the scene:\npreview failed']


def test_a_validator_failure_opens_the_error_dialog(
    model: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A validator that fails other than by refusing reports the error in the dialog."""
    dialogs: list[str] = []

    def _fail_validation(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError('validator broke')

    monkeypatch.setattr('spindoctor.ui.sim_editor.render_display.validate_scene', _fail_validation)
    monkeypatch.setattr(
        QMessageBox, 'critical', staticmethod(lambda *args: dialogs.append(args[2]))
    )
    model.display.update_image()
    assert dialogs == ['Failed to preview the scene:\nvalidator broke']


def test_a_validator_failure_clears_the_panels_refusals(
    model: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failure other than a refusal clears the refusal lines an earlier edit left."""
    seen: list[Any] = []

    def _fail_validation(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError('validator broke')

    monkeypatch.setattr('spindoctor.ui.sim_editor.render_display.validate_scene', _fail_validation)
    monkeypatch.setattr(QMessageBox, 'critical', staticmethod(lambda *args: None))
    for panel in model._scene_panels:
        monkeypatch.setattr(panel, 'show_refusal', seen.append)
    model.display.update_image()
    assert seen == [None] * len(model._scene_panels)


def test_clearing_the_offset_drops_the_running_verdict(model: Any, gated: _GatedSummary) -> None:
    """A render for a scene whose offset was then removed never replaces the label."""
    _edit_offset(model, 5.0)
    _edit_offset(model, 0.0)
    gated.release(0)
    wait_for_background_renders(model)
    assert model.display.units_label.text() == _shown_summary(model)


def test_a_failed_preview_drops_the_running_verdict(
    model: Any, gated: _GatedSummary, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A render that fails after a verdict was requested leaves the label empty."""
    _edit_offset(model, 5.0)

    def _fail(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError('preview failed')

    monkeypatch.setattr('spindoctor.ui.sim_editor.render_display.render_scene', _fail)
    monkeypatch.setattr(
        'spindoctor.ui.sim_editor.render_display.QMessageBox.critical',
        lambda *args, **kwargs: None,
    )
    _edit_offset(model, 6.0)
    gated.release(0)
    _wait_for_verdict(model)
    assert model.display.units_label.text() == ''


def test_closing_the_editor_drops_the_running_verdict(model: Any, gated: _GatedSummary) -> None:
    """A render that finishes after the window closed doesn't touch the label."""
    _edit_offset(model, 5.0)
    model.close()
    gated.release(0)
    _wait_for_verdict(model)
    assert model.display.units_label.text() == 'DN: verdict pending'


def test_closing_the_editor_drops_the_waiting_edit(model: Any) -> None:
    """An edit still waiting out the debounce is not drawn after the window closed."""
    model._updater.request_update()
    model.close()
    assert not model._updater._timer.isActive()


def test_deleting_the_editor_deletes_its_debounce_timer(model: Any) -> None:
    """The debounce timer goes with the window, so no edit is drawn in a deleted one."""
    timer = model._updater._timer
    sip.delete(model)
    assert sip.isdeleted(timer)


def test_deleting_the_editor_mid_render_is_safe(
    model: Any, gated: _GatedSummary, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A render that finishes after the window was destroyed ends without an error.

    The poll timer must go with the window.  The event loop then runs well past the
    poll interval, so a timer that outlived it and fired on the deleted runner
    would report through ``sys.excepthook``, which PyQt uses for a slot's exception.
    """
    errors: list[str] = []
    monkeypatch.setattr(threading, 'excepthook', lambda args: errors.append(repr(args.exc_value)))
    monkeypatch.setattr(sys, 'excepthook', lambda *args: errors.append(repr(args[1])))
    _edit_offset(model, 5.0)
    poll_timer = model.display.verdict_runner._poll
    sip.delete(model)
    assert sip.isdeleted(poll_timer)
    gated.release(0)
    gated.threads[0].join(TIMEOUT_SEC)
    deadline = time.monotonic() + 8 * worker_module.POLL_INTERVAL_MS / 1000.0
    while time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(0.005)
    assert errors == []


# Exits the editor's event loop the way ``main`` does while a verdict render runs.
_EXIT_MID_RENDER = """
import os, sys
os.environ['QT_QPA_PLATFORM'] = 'offscreen'
import scipy.fft
import numpy as np
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QApplication
app = QApplication([])
from spindoctor.ui.sim_editor import CreateSimulatedImageModel, verdict
real = verdict.navigated_frame
def slow(sim_params, real_obs):
    # Spend the render in scipy's C++ FFT, which releases the GIL; a daemon
    # thread killed there at shutdown aborts the process, as the review found
    # inside the renderer's fftconvolve.
    a = np.random.default_rng(0).random((1024, 1024))
    for _ in range(40):
        a = scipy.fft.ifft2(scipy.fft.fft2(a)).real
    return real(sim_params, real_obs)
window = CreateSimulatedImageModel(verdict_work=slow)
window.show()
window.sim_params['offset_u'] = 3.0
window.display.update_image()
window.display.start_full_renders()
window.sim_params['offset_u'] = 4.0
window.display.update_image()
window.display.start_full_renders()
assert window.display.verdict_runner.is_busy
QTimer.singleShot(50, window.close)
sys.exit(app.exec())
"""


def test_exiting_the_editor_mid_render_exits_cleanly() -> None:
    """Closing the editor and exiting while a verdict renders ends the process with status 0."""
    src = Path(verdict_module.__file__).resolve().parents[3]
    env = {
        **os.environ,
        'PYTHONPATH': os.pathsep.join([str(src), *filter(None, [os.environ.get('PYTHONPATH')])]),
        'QT_QPA_PLATFORM': 'offscreen',
    }
    result = subprocess.run(
        [sys.executable, '-c', _EXIT_MID_RENDER],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-2000:]


def test_units_label_tooltip_leaves_out_the_planted_roll(model: Any) -> None:
    """The tooltip's frame margin comes from the offset-free render the editor displays."""
    _set_offscreen_body_scene(model)
    model.sim_params['offset_rotation_deg'] = 45.0
    model.sim_params['optics'] = {
        'smear': [{'dv_px': 20.0, 'du_px': 0.0, 'object_class': 'all'}],
        'distortion': {'k1': 0.02, 'k2': 0.0},
    }
    model.display.update_image()
    unrolled = {**model.sim_params, 'offset_rotation_deg': 0.0}
    expected = resolve_render_settings(parse_scene(unrolled), preview=True)
    assert expected.margin_px != resolve_render_settings(parse_scene(unrolled)).margin_px
    assert f'frame margin {expected.margin_px} px' in model.display.units_label.toolTip()


def test_a_twin_is_classified_under_its_real_observations_camera_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With a real observation, the status line reads its block, as the navigator does."""
    blocks: list[Any] = []
    monkeypatch.setattr(
        verdict_module, 'render_navigated_frame', lambda *a, **k: (np.zeros((4, 4)), {})
    )

    def summary(image: Any, block: Any) -> str:
        blocks.append(block)
        return 'text'

    monkeypatch.setattr(verdict_module, 'frame_units_summary', summary)
    real_block = object()
    real = type('Real', (), {'inst_config': real_block})()
    scene = {'instrument': 'coiss_nac', 'size_v': 4, 'size_u': 4}
    verdict_module.navigated_frame(scene, real)  # type: ignore[arg-type]
    verdict_module.navigated_frame(scene, None)
    assert blocks[0] is real_block
    assert blocks[1] is not real_block
