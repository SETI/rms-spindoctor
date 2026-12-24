"""The sim editor's artifacts panel reaches every artifact-mode key, writes only what the
operator sets, and shows the renderer's values.

Qt runs headless (offscreen platform).
"""

import copy
import math
import os
from typing import Any

import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

try:
    from PyQt6.QtCore import Qt
    from PyQt6.QtWidgets import QApplication
except (ImportError, OSError) as exc:
    pytest.skip(f'PyQt6/QtWidgets not available: {exc}', allow_module_level=True)

from tests.spindoctor.ui.sim_editor.sim_editor_rows import type_number

from spindoctor.sim.artifact_modes import ARTIFACT_MODES, FrameFacts, unset_render_values
from spindoctor.sim.instruments.catalog import load_instrument_catalog
from spindoctor.sim.instruments.resolvers import instrument_default_modes
from spindoctor.sim.render.settings import resolve_render_settings
from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.validate import parse_scene, validate_scene
from spindoctor.ui.sim_editor import CreateSimulatedImageModel
from spindoctor.ui.sim_editor.artifacts_tab import artifact_mode_reasons

# A small coiss_nac frame, 100 lines by 140 samples.
_COISS_NAC: dict[str, Any] = {
    'instrument': 'coiss_nac',
    'size_v': 100,
    'size_u': 140,
    'random_seed': 1,
}
# An artifacts block that sets both switches, a keyword key, a list, and a fixed count,
# its keys in an order that the panel does not use itself.
_FULL_ARTIFACTS: dict[str, Any] = {
    'truncated_frame': {'probability': 0.5, 'from': 'top', 'lines': 12},
    'adversarial': True,
    'cutout_window': {'probability': 1.0, 'rect': [10, 60, 20, 90]},
    'instrument_defaults': ['noise', 'cosmic_rays'],
    'dead_pixels': {'count': 0},
    'alternating_lines': {'probability': 1.0, 'period': 2},
}
# A small frame on the generic camera, which offers every mode and reads out with a CCD.
_GENERIC: dict[str, Any] = {'instrument': 'generic', 'size_v': 100, 'size_u': 140, 'random_seed': 1}
# The value given to each activation key, so that the mode renders in every frame.
_ACTIVE: dict[str, float] = {
    'expected_events': 2.0,
    'expected_events_per_sec': 2.0,
    'probability': 1.0,
    'pixel_fraction': 1.0e-4,
}


@pytest.fixture
def model(qapp: QApplication) -> Any:
    """A freshly constructed simulated-image editor model."""
    return CreateSimulatedImageModel()


def _load(model: Any, scene: dict[str, Any]) -> None:
    """Load a scene into the editor."""
    model.apply_scene(copy.deepcopy(scene))


def _effective(model: Any) -> None:
    """Show the renderer's values for the editor's scene, as the redraw does."""
    model._artifacts_panel.show_effective(model.sim_params)


def _row(model: Any, mode: str, key: str) -> Any:
    """The row of one mode parameter."""
    return model._artifacts_panel.modes[mode].controls.rows[key]


def _enable(model: Any, mode: str) -> Any:
    """Check a mode's group and return its panel."""
    panel = model._artifacts_panel.modes[mode]
    panel.group.setChecked(True)
    return panel


# ---- Reach ----


def test_every_registered_mode_has_a_panel(model: Any) -> None:
    """The panel holds one mode panel per registered artifact mode."""
    assert set(model._artifacts_panel.modes) == set(ARTIFACT_MODES)


def test_every_mode_parameter_has_a_row(model: Any) -> None:
    """Each mode panel generates a row for every parameter."""
    declared = {name: {p.name for p in mode.params} for name, mode in ARTIFACT_MODES.items()}
    rows = {
        name: set(panel.controls.rows) | set(panel.controls.lists) | set(panel.controls.nested)
        for name, panel in model._artifacts_panel.modes.items()
    }
    exceptions = {
        name: panel.controls.exceptions
        for name, panel in model._artifacts_panel.modes.items()
        if panel.controls.exceptions
    }
    assert exceptions == {}
    assert rows == declared


# ---- Load and save ----


def test_a_loaded_block_saves_back_unchanged(model: Any) -> None:
    """Saving a loaded artifacts block gives back the same block, in the same order."""
    _load(model, {**_COISS_NAC, 'artifacts': _FULL_ARTIFACTS})
    scene: dict[str, Any] = {}
    model._artifacts_panel.save(scene)
    assert list(scene['artifacts'].items()) == list(_FULL_ARTIFACTS.items())


def test_a_loaded_false_switch_saves_back(model: Any) -> None:
    """A loaded instrument_defaults of false is kept until the operator edits a group."""
    _load(model, {**_COISS_NAC, 'artifacts': {'instrument_defaults': False}})
    scene: dict[str, Any] = {}
    model._artifacts_panel.save(scene)
    assert scene['artifacts'] == {'instrument_defaults': False}


def test_a_blank_scene_leaves_the_block_out(model: Any) -> None:
    """A scene without artifact keys saves without an artifacts block."""
    _load(model, _COISS_NAC)
    scene: dict[str, Any] = {'artifacts': {}}
    model._artifacts_panel.save(scene)
    assert 'artifacts' not in scene


# ---- Switches ----


def test_one_default_group_writes_its_name(model: Any) -> None:
    """Checking one group of camera defaults writes a list holding its name."""
    model._artifacts_panel.default_group_checks['noise'].setChecked(True)
    assert model.sim_params['artifacts'] == {'instrument_defaults': ['noise']}


def test_default_groups_write_in_canonical_order(model: Any) -> None:
    """Groups checked out of order are written in the canonical order."""
    checks = model._artifacts_panel.default_group_checks
    checks['noise'].setChecked(True)
    checks['optics'].setChecked(True)
    assert model.sim_params['artifacts']['instrument_defaults'] == ['optics', 'noise']


def test_every_default_group_writes_true(model: Any) -> None:
    """Every group checked writes true."""
    for check in model._artifacts_panel.default_group_checks.values():
        check.setChecked(True)
    assert model.sim_params['artifacts']['instrument_defaults'] is True


def test_the_last_default_group_unchecked_removes_the_block(model: Any) -> None:
    """Unchecking the only checked group leaves the block out of the scene."""
    check = model._artifacts_panel.default_group_checks['noise']
    check.setChecked(True)
    check.setChecked(False)
    assert 'artifacts' not in model.sim_params


def test_the_adversarial_switch_writes_true(model: Any) -> None:
    """Checking the adversarial switch writes true."""
    model._artifacts_panel.adversarial.set_check.setChecked(True)
    assert model.sim_params['artifacts'] == {'adversarial': True}


# ---- Modes ----


def test_enabling_a_mode_writes_an_empty_map(model: Any) -> None:
    """Checking a mode's group writes an empty map for the mode."""
    _enable(model, 'missing_lines')
    assert model.sim_params['artifacts'] == {'missing_lines': {}}


def test_disabling_a_mode_removes_the_block(model: Any) -> None:
    """Unchecking the only enabled mode leaves the block out of the scene."""
    _enable(model, 'missing_lines').group.setChecked(False)
    assert 'artifacts' not in model.sim_params


def test_setting_a_row_writes_only_its_key(model: Any) -> None:
    """Setting one parameter row writes that key alone."""
    _enable(model, 'missing_lines')
    row = _row(model, 'missing_lines', 'expected_events')
    row.set_check.setChecked(True)
    row.editor.setValue(3.0)
    assert model.sim_params['artifacts']['missing_lines'] == {'expected_events': 3.0}


def test_a_keyword_key_is_written_under_its_name(model: Any) -> None:
    """The from row of truncated_frame writes the key from."""
    _enable(model, 'truncated_frame')
    _row(model, 'truncated_frame', 'from').set_check.setChecked(True)
    assert 'from' in model.sim_params['artifacts']['truncated_frame']


def test_an_integer_choice_offers_its_values(model: Any) -> None:
    """An integer parameter that takes one of a few values lists them."""
    combo = _row(model, 'alternating_lines', 'period').editor
    assert [combo.itemText(i) for i in range(combo.count())] == ['2', '4']


def test_a_list_row_writes_its_values(model: Any) -> None:
    """Setting a list row writes one value per item."""
    _load(model, _COISS_NAC)
    _enable(model, 'cutout_window')
    row = _row(model, 'cutout_window', 'rect')
    row.set_check.setChecked(True)
    for item, value in zip(row.editor.items, (7, 76, 36, 106), strict=True):
        item.setValue(value)
    assert model.sim_params['artifacts']['cutout_window']['rect'] == [7, 76, 36, 106]


def test_editing_one_list_item_keeps_the_others_exact(model: Any) -> None:
    """An item that is not edited keeps the value it was shown from, finer than the control."""
    box = _row(model, 'downlink_gaps', 'size_percentiles').editor
    decimals = box.items[0].decimals()
    exact = [1.0 + 0.1 ** (decimals + 3)] + [2.0] * (len(box.items) - 1)
    box.setValue(exact)
    box.items[-1].setValue(3.0)
    assert box.value()[0] == exact[0]


def test_a_change_signal_that_leaves_an_item_as_shown_keeps_its_exact_value(model: Any) -> None:
    """A change signal for an item whose display did not change, as the Return key gives,
    does not turn the item into an edit."""
    box = _row(model, 'downlink_gaps', 'size_percentiles').editor
    decimals = box.items[0].decimals()
    exact = [1.0 + 0.1 ** (decimals + 3)] + [2.0] * (len(box.items) - 1)
    box.setValue(exact)
    box.items[0].valueChanged.emit(box.items[0].value())
    assert box.value()[0] == exact[0]


@pytest.mark.parametrize('mode', ['dead_pixels', 'dead_columns'])
def test_setting_the_count_unsets_expected_events(model: Any, mode: str) -> None:
    """Setting the fixed count removes expected_events, which a map may not also set."""
    _enable(model, mode)
    _row(model, mode, 'expected_events').set_check.setChecked(True)
    count = _row(model, mode, 'count')
    count.set_check.setChecked(True)
    assert model.sim_params['artifacts'][mode] == {'count': count.value()}


def test_setting_expected_events_unsets_the_count(model: Any) -> None:
    """Setting expected_events removes the fixed count."""
    _enable(model, 'dead_pixels')
    _row(model, 'dead_pixels', 'count').set_check.setChecked(True)
    events = _row(model, 'dead_pixels', 'expected_events')
    events.set_check.setChecked(True)
    assert model.sim_params['artifacts']['dead_pixels'] == {'expected_events': events.value()}


def test_the_owner_never_sees_both_the_count_and_expected_events(model: Any) -> None:
    """Checking the count while expected_events is set notifies the owner once, without the
    refused map holding both keys."""
    _enable(model, 'dead_pixels')
    _row(model, 'dead_pixels', 'expected_events').set_check.setChecked(True)
    panel = model._artifacts_panel
    original = panel._on_edit
    seen: list[dict[str, Any]] = []

    def record(edited: Any) -> None:
        scene: dict[str, Any] = {}
        edited.save(scene)
        seen.append(copy.deepcopy(scene['artifacts']['dead_pixels']))
        original(edited)

    panel._on_edit = record
    _row(model, 'dead_pixels', 'count').set_check.setChecked(True)
    assert [list(values) for values in seen] == [['count']]


def test_a_hot_pixel_fraction_keeps_its_digits(model: Any) -> None:
    """The hot-pixel fraction control holds a density of a few per hundred thousand."""
    row = _row(model, 'hot_pixels', 'pixel_fraction')
    row.set_check.setChecked(True)
    row.editor.setValue(1.6e-5)
    assert row.editor.value() == pytest.approx(1.6e-5)


# ---- Refusals ----


def test_a_decreasing_table_shows_the_refusal_in_the_panel(model: Any) -> None:
    """A percentile table whose values decrease is refused, and the panel says so."""
    _load(model, _COISS_NAC)
    _enable(model, 'downlink_gaps')
    row = _row(model, 'downlink_gaps', 'gap_percentiles')
    row.set_check.setChecked(True)
    row.editor.items[0].setValue(50.0)
    with pytest.raises(SimSceneValidationError) as refusal:
        validate_scene(model.sim_params)
    model._artifacts_panel.show_refusal(refusal.value)
    assert 'gap_percentiles' in model._artifacts_panel.refusal.text()


def test_editing_a_mode_drops_its_malformed_loaded_value(model: Any) -> None:
    """Checking and then unchecking a mode that loaded as a number leaves the mode out."""
    _load(model, {**_COISS_NAC, 'artifacts': {'hot_pixels': 5}})
    panel = _enable(model, 'hot_pixels')
    panel.group.setChecked(False)
    scene: dict[str, Any] = {}
    model._artifacts_panel.save(scene)
    assert 'artifacts' not in scene


def test_unchecking_a_mode_clears_its_parameters(model: Any) -> None:
    """A mode that is unchecked and checked again starts from an empty map."""
    _load(model, {**_COISS_NAC, 'artifacts': {'missing_lines': {'expected_events': 3}}})
    panel = model._artifacts_panel.modes['missing_lines']
    panel.group.setChecked(False)
    panel.group.setChecked(True)
    assert panel.block() == {}


def test_a_malformed_quantization_keeps_the_chain_reasons(model: Any) -> None:
    """A list in place of the quantization still grays the modes that the CCD chain lacks."""
    scene = {'instrument': 'generic', 'detector': {'quantization': ['8bit']}}
    assert 'beam_bend' in artifact_mode_reasons(scene)


def test_a_malformed_quantization_leaves_out_the_eight_bit_reason(model: Any) -> None:
    """A list in place of the quantization gives no 8-bit reason for the compression cuts."""
    scene = {'instrument': 'generic', 'detector': {'quantization': ['8bit']}}
    assert 'compression_truncated_lines' not in artifact_mode_reasons(scene)


def test_a_list_in_place_of_the_camera_does_not_stop_the_refresh(model: Any) -> None:
    """The availability refresh of a scene whose instrument is a list leaves every mode enabled."""
    model._artifacts_panel.show_availability({'instrument': ['generic']})
    assert model._artifacts_panel.modes['hot_pixels'].group.isEnabled()


def test_a_loaded_false_adversarial_shows_off(model: Any) -> None:
    """The adversarial switch shows unchecked for a scene that sets it false."""
    _load(model, {**_COISS_NAC, 'artifacts': {'adversarial': False}})
    assert model._artifacts_panel.adversarial.set_check.isChecked() is False


def test_a_loaded_false_adversarial_saves_back_false(model: Any) -> None:
    """A scene that sets adversarial false keeps it through a save without an edit."""
    _load(model, {**_COISS_NAC, 'artifacts': {'adversarial': False}})
    scene: dict[str, Any] = {}
    model._artifacts_panel.save(scene)
    assert scene['artifacts'] == {'adversarial': False}


def test_unchecking_an_edited_adversarial_switch_drops_the_loaded_false(model: Any) -> None:
    """After the operator checks and unchecks the switch, the block drops the false."""
    _load(model, {**_COISS_NAC, 'artifacts': {'adversarial': False}})
    flag = model._artifacts_panel.adversarial.set_check
    flag.setChecked(True)
    flag.setChecked(False)
    assert 'artifacts' not in model.sim_params


def test_a_mode_set_before_a_camera_change_can_be_removed(model: Any) -> None:
    """After a camera change refuses a set mode, unchecking the mode clears the refusal."""
    _load(model, _COISS_NAC)
    _enable(model, 'hot_pixels')
    model._general_panel.controls.all_rows()['instrument'].editor.setCurrentText('vgiss_1_nac')
    panel = model._artifacts_panel.modes['hot_pixels']
    assert 'hot_pixels' in model.sim_params['artifacts']
    assert panel.group.isEnabled()
    panel.group.setChecked(False)
    validate_scene(model.sim_params)


def test_a_null_mode_survives_an_unrelated_edit(model: Any) -> None:
    """A mode loaded as null stays in the block when the operator edits another key."""
    _load(model, {**_COISS_NAC, 'artifacts': {'hot_pixels': None}})
    model._artifacts_panel.adversarial.set_check.setChecked(True)
    assert model.sim_params['artifacts'] == {'hot_pixels': None, 'adversarial': True}


def test_a_loaded_empty_block_saves_back_empty(model: Any) -> None:
    """A scene that loads an empty artifacts block keeps it through a save without an edit."""
    _load(model, {**_COISS_NAC, 'artifacts': {}})
    scene: dict[str, Any] = {}
    model._artifacts_panel.save(scene)
    assert scene['artifacts'] == {}


def test_clearing_the_last_setting_of_a_loaded_empty_block_omits_it(model: Any) -> None:
    """After an edit, a block whose settings are all cleared is left out of the scene."""
    _load(model, {**_COISS_NAC, 'artifacts': {}})
    flag = model._artifacts_panel.adversarial.set_check
    flag.setChecked(True)
    flag.setChecked(False)
    assert 'artifacts' not in model.sim_params


def test_an_unset_truth_window_position_stays_in_the_frame(model: Any) -> None:
    """A window larger than the frame shows the origin that the renderer clamps to."""
    scene = {
        'instrument': 'generic',
        'size_v': 64,
        'size_u': 64,
        'random_seed': 1,
        'artifacts': {'truth_window': {'size': 96}},
    }
    _load(model, scene)
    _effective(model)
    assert _row(model, 'truth_window', 'position').editor.value() == [0, 0]


def test_a_refusal_naming_the_block_itself_shows_in_the_panel(model: Any) -> None:
    """A refusal whose key path is exactly artifacts shows in the panel."""
    _load(model, _COISS_NAC)
    model._artifacts_panel.show_refusal(
        SimSceneValidationError('scene.yaml: artifacts: expected a mapping')
    )
    assert 'expected a mapping' in model._artifacts_panel.refusal.text()


def test_a_mode_the_camera_lacks_shows_the_refusal(model: Any) -> None:
    """A loaded mode that the camera does not offer is refused, and the panel says so."""
    _load(
        model,
        {
            'instrument': 'vgiss_1_nac',
            'size_v': 100,
            'size_u': 100,
            'random_seed': 1,
            'artifacts': {'hot_pixels': {}},
        },
    )
    with pytest.raises(SimSceneValidationError) as refusal:
        validate_scene(model.sim_params)
    model._artifacts_panel.show_refusal(refusal.value)
    assert 'hot_pixels' in model._artifacts_panel.refusal.text()


# ---- The renderer's values ----


def test_an_unset_line_count_shows_the_fraction_of_the_frame(model: Any) -> None:
    """truncated_frame's unset lines show its 0.25 fraction of the frame's 100 rows."""
    _load(model, {**_COISS_NAC, 'artifacts': {'truncated_frame': {'probability': 1.0}}})
    _effective(model)
    assert _row(model, 'truncated_frame', 'lines').editor.value() == 25


def test_an_unset_transient_charge_shows_the_full_well(model: Any) -> None:
    """radiation_transients' unset amplitude shows the detector's full well on a camera
    without a cataloged amplitude."""
    _load(model, _GENERIC)
    _effective(model)
    detector = resolve_render_settings(parse_scene(model.sim_params), preview=True).detector
    row = _row(model, 'radiation_transients', 'amplitude_e')
    assert row.editor.value() == pytest.approx(detector.full_well_e)


def test_an_unset_window_shows_the_centered_window(model: Any) -> None:
    """cutout_window's unset rect shows the central half of the frame."""
    _load(model, _COISS_NAC)
    _effective(model)
    assert _row(model, 'cutout_window', 'rect').editor.value() == [25, 75, 35, 105]


def test_an_unset_bloom_length_says_why_its_row_is_blank(model: Any) -> None:
    """The renderer's 0, which turns the bloom off, is outside the row's positive lengths."""
    _load(model, _GENERIC)
    _effective(model)
    row = _row(model, 'bloom', 'bloom_length')
    assert row.editor.toolTip().startswith(
        'The simulator uses 0 for bloom_length while the key is unset.'
    )


def test_checking_an_unset_bloom_length_writes_a_positive_length(model: Any) -> None:
    """Checking the blank row writes the row's smallest length, which validation accepts."""
    _load(model, _GENERIC)
    _enable(model, 'bloom')
    _effective(model)
    _row(model, 'bloom', 'bloom_length').set_check.setChecked(True)
    assert model.sim_params['artifacts']['bloom']['bloom_length'] == 1


def test_an_unset_reseau_table_name_is_not_a_number(model: Any) -> None:
    """A camera that states no reseau table leaves the name unset, never 0.0, in the editor."""
    _load(model, {**_GENERIC, 'artifacts': {'reseau_scars': {'probability': 0.0}}})
    _effective(model)
    row = _row(model, 'reseau_scars', 'positions')
    assert row._unset_value is None
    row.set_check.setChecked(True)
    assert model.sim_params['artifacts']['reseau_scars']['positions'] == ''
    frame = FrameFacts(size_v=100, size_u=140, binning=1, full_well_e=1.0e5)
    cfg = {'probability': 0.0, 'positions': None, 'patch_radius_px': 4, 'mark_count': 202}
    assert unset_render_values('reseau_scars', cfg, frame)['positions'] is None


def test_camera_bias_shows_under_its_detector_artifacts(model: Any) -> None:
    """nhlorri's bias structure shows the camera's values under its detector artifacts."""
    scene = {'instrument': 'nhlorri', 'size_v': 100, 'size_u': 100, 'random_seed': 1}
    _load(model, {**scene, 'artifacts': {'instrument_defaults': ['detector_artifacts']}})
    _effective(model)
    shown = [
        _row(model, 'bias_structure', key).editor.value()
        for key in ('pedestal_sigma_dn', 'row_gradient_dn', 'col_gradient_dn')
    ]
    assert shown == [1.0, 0.5, 0.5]


def test_showing_the_renderers_values_keeps_the_scene(model: Any) -> None:
    """Showing the renderer's values leaves the scene as loaded."""
    _load(model, {**_COISS_NAC, 'artifacts': {'truncated_frame': {}}})
    _effective(model)
    assert model.sim_params['artifacts'] == {'truncated_frame': {}}


def _renderer_configs(scene: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The renderer's resolved configuration of each mode that renders in the scene."""
    settings = resolve_render_settings(parse_scene(scene), preview=True)
    return {**settings.telemetry_modes, **settings.detector.detector_modes}


def _active_scene(instrument: str, groups: list[str]) -> dict[str, Any]:
    """A scene on ``instrument`` that turns on every mode that it can use.

    Under the camera's detector artifacts, a mode listed by the camera is left as an
    empty map, so the camera's activation key turns it on.
    """
    scene: dict[str, Any] = {'instrument': instrument, 'size_v': 64, 'size_u': 64, 'random_seed': 1}
    if groups:
        scene['artifacts'] = {'instrument_defaults': groups}
    usable = [name for name in ARTIFACT_MODES if name not in artifact_mode_reasons(scene)]
    artifacts = scene.setdefault('artifacts', {})
    listed = instrument_default_modes(instrument) if groups else {}
    for name in usable:
        mode = ARTIFACT_MODES[name]
        artifacts[name] = {} if name in listed else {mode.activation: _ACTIVE[mode.activation]}
    return scene


def _validated_modes(scene: dict[str, Any]) -> set[str]:
    """The modes that scene validation accepts on the scene's camera, whatever the editor says."""
    modes = set()
    for name, mode in ARTIFACT_MODES.items():
        trial = {'random_seed': 1, **copy.deepcopy(scene)}
        trial.setdefault('artifacts', {})[name] = {mode.activation: _ACTIVE[mode.activation]}
        try:
            validate_scene(trial)
        except SimSceneValidationError:
            continue
        modes.add(name)
    return modes


def _mismatches(model: Any, scene: dict[str, Any]) -> list[str]:
    """Each unset row whose shown value differs from the renderer's value.

    The renderer's value of a row that the resolved configuration leaves None is the one
    that ``unset_render_values`` computes for the frame, and a row that stays None is skipped.
    """
    _load(model, scene)
    _effective(model)
    found: list[str] = []
    configs = _renderer_configs(model.sim_params)
    base = {key: val for key, val in scene.items() if key != 'artifacts'}
    if 'artifacts' in scene:
        base['artifacts'] = {
            key: val for key, val in scene['artifacts'].items() if key not in ARTIFACT_MODES
        }
    expected_modes = _validated_modes(base)
    if set(configs) != expected_modes:
        found.append(
            f'{scene["instrument"]} renders {sorted(configs)}, not {sorted(expected_modes)}'
        )
    typed = parse_scene(model.sim_params)
    detector = resolve_render_settings(typed, preview=True).detector
    frame = FrameFacts(
        size_v=int(typed.size_v),
        size_u=int(typed.size_u),
        binning=int(detector.binning),
        full_well_e=float(detector.full_well_e),
    )
    for name, resolved in configs.items():
        cfg = unset_render_values(name, resolved, frame)
        for key, row in model._artifacts_panel.modes[name].controls.rows.items():
            value = cfg.get(key)
            loaded = scene.get('artifacts', {}).get(name)
            in_scene = isinstance(loaded, dict) and key in loaded
            assert row.is_set() == in_scene, f'{name}.{key}'
            if in_scene or value is None:
                continue
            if value == 0 and row.control.minimum > 0:
                # The renderer leaves a positive-integer key off, and the row cannot write
                # 0, so the row is blank.
                if row.editor.text() != '':
                    found.append(f'{scene["instrument"]} {name}.{key}: {row.editor.text()!r}')
                continue
            tol = 0.5 * 10 ** -(row.control.decimals or 0) + 1e-12
            if isinstance(value, (list, tuple)):
                shown = [box.value() for box in row.editor.items]
                same = all(
                    math.isclose(a, b, abs_tol=tol) for a, b in zip(shown, value, strict=True)
                )
            elif isinstance(value, float):
                shown = row._shown_value()
                same = math.isclose(shown, value, abs_tol=tol)
            else:
                shown = row._shown_value()
                same = shown == value
            if not same:
                found.append(f'{scene["instrument"]} {name}.{key}: {shown!r} != {value!r}')
    return found


@pytest.mark.parametrize('groups', [[], ['detector_artifacts']])
def test_unset_rows_show_the_renderers_values_on_every_camera(
    model: Any, groups: list[str]
) -> None:
    """On every camera, each unset row of a rendered mode shows the renderer's value."""
    found: list[str] = []
    for instrument in load_instrument_catalog().instrument_names():
        found += _mismatches(model, _active_scene(instrument, groups))
    assert found == []


# ---- Availability ----


def test_a_mode_the_chain_does_not_render_is_grayed(model: Any) -> None:
    """A vidicon-only mode is grayed out on a CCD camera."""
    _load(model, _GENERIC)
    group = model._artifacts_panel.modes['beam_bend'].group
    assert group.isEnabled() is False


def test_a_grayed_mode_says_why(model: Any) -> None:
    """A grayed mode's tooltip gives the detector models that render it."""
    _load(model, _GENERIC)
    tip = model._artifacts_panel.modes['beam_bend'].group.toolTip()
    assert tip.startswith('Only the vidicon detector model renders this mode.')


def test_a_set_mode_stays_enabled_when_the_camera_changes(model: Any) -> None:
    """A set mode that the new camera lacks stays enabled, so it can be turned off."""
    _load(model, _COISS_NAC)
    _enable(model, 'hot_pixels')
    model._general_panel.controls.all_rows()['instrument'].editor.setCurrentText('vgiss_1_nac')
    assert model._artifacts_panel.modes['hot_pixels'].group.isEnabled() is True


def test_a_set_mode_that_the_camera_lacks_has_disabled_parameters(model: Any) -> None:
    """A set mode that the new camera lacks keeps its check box but not its parameters."""
    _load(model, _COISS_NAC)
    _enable(model, 'hot_pixels')
    model._general_panel.controls.all_rows()['instrument'].editor.setCurrentText('vgiss_1_nac')
    assert model._artifacts_panel.modes['hot_pixels'].controls.isEnabled() is False


def test_a_camera_change_grays_an_unset_mode_at_once(model: Any) -> None:
    """Choosing a camera that lacks a mode grays it out before the redraw."""
    _load(model, _COISS_NAC)
    model._general_panel.controls.all_rows()['instrument'].editor.setCurrentText('vgiss_1_nac')
    assert model._artifacts_panel.modes['hot_pixels'].group.isEnabled() is False


def test_compression_cuts_are_grayed_on_an_eight_bit_frame(model: Any) -> None:
    """compression_truncated_lines is grayed out on a frame quantized to 8-bit words."""
    _load(model, {**_COISS_NAC, 'detector': {'quantization': '8bit'}})
    group = model._artifacts_panel.modes['compression_truncated_lines'].group
    assert group.isEnabled() is False


def test_camera_detector_artifacts_are_grayed_for_a_chain_without_their_modes(
    model: Any,
) -> None:
    """The detector-artifacts group is grayed out when it would turn on a mode that the
    scene's detector chain does not render."""
    _load(model, {**_COISS_NAC, 'instrument': 'nhlorri', 'detector': {'detector_model': 'vidicon'}})
    check = model._artifacts_panel.default_group_checks['detector_artifacts']
    assert check.isEnabled() is False


def test_a_camera_default_mode_says_so_in_its_title(model: Any) -> None:
    """A mode turned on by the camera's detector artifacts says so in its title."""
    _load(model, {**_COISS_NAC, 'artifacts': {'instrument_defaults': ['detector_artifacts']}})
    title = model._artifacts_panel.modes['hot_pixels'].group.title()
    assert title == 'Hot pixels (camera default)'


def test_every_mode_has_a_label_without_underscores() -> None:
    """Each registered mode has a label in words, which the editor shows as its title."""
    bad = [name for name, mode in ARTIFACT_MODES.items() if not mode.label or '_' in mode.label]
    assert bad == []


def test_a_mode_group_title_is_its_label(model: Any) -> None:
    """A mode's group is titled by the label, which a declared label overrides."""
    titles = {n: p.group.title() for n, p in model._artifacts_panel.modes.items()}
    assert titles['downlink_gaps'] == 'Downlink gaps'
    assert titles['compression_dct'] == 'DCT compression'


def test_a_null_artifacts_block_shows_the_refusal_in_the_panel(model: Any) -> None:
    """The refusal of a null artifacts block shows in the panel."""
    _load(model, _COISS_NAC)
    error = SimSceneValidationError(
        'scene.yaml: artifacts is null; leave the key out to take its default'
    )
    model._artifacts_panel.show_refusal(error)
    assert 'artifacts is null' in model._artifacts_panel.refusal.text()


def test_a_refused_binned_scene_ungrays_the_summed_gap_sizes(model: Any) -> None:
    """The key grayed for an unbinned frame is available again when a refused scene is binned."""
    _load(model, _COISS_NAC)
    _effective(model)
    row = _row(model, 'downlink_gaps', 'summed_size_percentiles')
    assert row.unavailable is not None
    model.sim_params['detector'] = {'binning': 2}
    model._artifacts_panel.show_refusal(SimSceneValidationError('scene.yaml: size_v is bad'))
    assert row.unavailable is None


def test_an_unset_mode_has_disabled_parameters(model: Any) -> None:
    """The parameters of a mode that the scene does not set accept no edits."""
    _load(model, _COISS_NAC)
    assert model._artifacts_panel.modes['hot_pixels'].controls.isEnabled() is False


def test_unbinned_frames_gray_the_summed_gap_sizes(model: Any) -> None:
    """An unbinned frame grays out the gap-size table read only by binned frames."""
    _load(model, _COISS_NAC)
    _effective(model)
    row = _row(model, 'downlink_gaps', 'summed_size_percentiles')
    assert row.unavailable is not None


# ---- Layout ----


def test_the_tab_scrolls_up_and_down_only(model: Any) -> None:
    """The Artifacts tab scrolls up and down only."""
    policy = model._artifacts_tab.horizontalScrollBarPolicy()
    assert policy == Qt.ScrollBarPolicy.ScrollBarAlwaysOff


def test_the_tab_fits_a_narrow_window(model: Any) -> None:
    """The Artifacts tab's contents need less than 600 pixels of width."""
    assert model._artifacts_tab.widget().minimumSizeHint().width() < 600


def test_a_binning_edit_updates_the_key_availability_at_once(model: Any) -> None:
    """Changing the binning on a loaded scene frees or grays the gap-size table at once."""
    _load(model, {**_COISS_NAC, 'detector': {'binning': 2}})
    row = _row(model, 'downlink_gaps', 'summed_size_percentiles')
    model._artifacts_panel.show_availability(model.sim_params)
    assert row.unavailable is None
    model.sim_params['detector'] = {'binning': 1}
    model._artifacts_panel.show_availability(model.sim_params)
    assert row.unavailable is not None


def test_an_uncataloged_readout_gives_no_mode_reasons() -> None:
    """A binning that the camera does not catalog gives no reason, 8-bit or not."""
    scene = {'instrument': 'generic', 'detector': {'binning': 3, 'quantization': '8bit'}}
    assert artifact_mode_reasons(scene) == {}


# ---- A refused scene ----

# A 512-line frame with a quarter-frame cut that a compression mode and 8-bit words make
# refused: the cut's unset line count is 128 until then.
_REFUSED_512: dict[str, Any] = {
    **_COISS_NAC,
    'size_v': 512,
    'artifacts': {'truncated_frame': {'probability': 1.0}},
}


def _refuse(model: Any) -> None:
    """Turn the scene into one that validation refuses, and show it as the editor does."""
    model.sim_params['artifacts']['compression_truncated_lines'] = {'probability': 1.0}
    model.sim_params['detector'] = {'quantization': '8bit'}
    with pytest.raises(SimSceneValidationError) as refusal:
        validate_scene(model.sim_params)
    model._artifacts_panel.show_refusal(refusal.value)


def test_a_refused_scene_does_not_write_the_old_line_count(model: Any) -> None:
    """Checking the line count after the frame shrinks writes nothing stale."""
    _load(model, _REFUSED_512)
    _effective(model)
    assert _row(model, 'truncated_frame', 'lines').editor.value() == 128
    _refuse(model)
    model.sim_params['size_v'] = 256
    _row(model, 'truncated_frame', 'lines').set_check.setChecked(True)
    assert 'lines' not in model.sim_params['artifacts']['truncated_frame']


def test_a_refused_scene_shows_a_blank_line_count(model: Any) -> None:
    """The unset line count is blank while the scene is refused, and says why."""
    _load(model, _REFUSED_512)
    _effective(model)
    _refuse(model)
    row = _row(model, 'truncated_frame', 'lines')
    assert row.editor.text() == ''
    assert 'refused' in row.set_check.toolTip()


def test_a_checked_blank_row_writes_the_typed_value(model: Any) -> None:
    """A checked blank row enables its control and sets the key once a value is typed."""
    _load(model, _REFUSED_512)
    _refuse(model)
    row = _row(model, 'truncated_frame', 'lines')
    row.set_check.setChecked(True)
    assert row.editor.isEnabled()
    row.editor.setValue(40)
    assert model.sim_params['artifacts']['truncated_frame']['lines'] == 40


def test_an_activation_key_can_be_checked_while_the_scene_is_refused(model: Any) -> None:
    """Checking a mode's activation key on a refused scene still sets the key."""
    _load(model, _REFUSED_512)
    _refuse(model)
    model.sim_params['artifacts']['truncated_frame'] = {}
    model._artifacts_panel.modes['truncated_frame'].load({})
    row = _row(model, 'truncated_frame', 'probability')
    row.set_check.setChecked(True)
    row.editor.setValue(0.5)
    assert model.sim_params['artifacts']['truncated_frame']['probability'] == 0.5


def test_a_set_key_can_be_cleared_while_the_scene_is_refused(model: Any) -> None:
    """Unchecking a set key on a refused scene removes it from the scene."""
    scene = copy.deepcopy(_REFUSED_512)
    scene['artifacts']['truncated_frame']['lines'] = 40
    _load(model, scene)
    _refuse(model)
    _row(model, 'truncated_frame', 'lines').set_check.setChecked(False)
    assert 'lines' not in model.sim_params['artifacts']['truncated_frame']


def _blank_rect_row(model: Any) -> Any:
    """The cut's rectangle row, checked and blank on a refused scene of a camera that cuts."""
    scene = {**_REFUSED_512, 'instrument': 'nhlorri'}
    _load(model, {**scene, 'artifacts': {'cutout_window': {'probability': 1.0}}})
    _effective(model)
    _refuse(model)
    row = _row(model, 'cutout_window', 'rect')
    row.set_check.setChecked(True)
    return row


def test_a_checked_blank_list_waits_for_every_item(model: Any) -> None:
    """Typing one item of a checked blank list leaves the key out until all are typed."""
    row = _blank_rect_row(model)
    row.editor.items[0].setValue(10)
    assert 'rect' not in model.sim_params['artifacts']['cutout_window']


def test_a_checked_blank_list_is_written_once_every_item_is_typed(model: Any) -> None:
    """The list is written with the typed items once each has been typed."""
    row = _blank_rect_row(model)
    for item, value in zip(row.editor.items, (10, 60, 20, 90), strict=True):
        item.setValue(value)
    assert model.sim_params['artifacts']['cutout_window']['rect'] == [10, 60, 20, 90]


def test_typing_the_number_a_blank_item_replaced_counts_as_input(model: Any) -> None:
    """Typing into every blank item writes the list, even when a number equals the old one."""
    row = _blank_rect_row(model)
    # The old numbers are what the blank items hold behind the blank, so typing them
    # leaves each value as it was.
    old = [item.value() for item in row.editor.items]
    for item, value in zip(row.editor.items, old, strict=True):
        type_number(item, str(value))
    assert model.sim_params['artifacts']['cutout_window']['rect'] == old


def test_an_unfinished_item_does_not_complete_a_blank_list(model: Any) -> None:
    """A lone minus sign in the last blank item leaves the list key out of the scene."""
    row = _blank_rect_row(model)
    for item in row.editor.items[:-1]:
        type_number(item, str(item.value()))
    type_number(row.editor.items[-1], '-')
    assert 'rect' not in model.sim_params['artifacts']['cutout_window']


def test_a_partial_blank_list_survives_a_refusal_refresh(model: Any) -> None:
    """A refusal shown again between two items keeps the first and waits for the rest."""
    row = _blank_rect_row(model)
    row.editor.items[0].setValue(10)
    _refuse(model)
    assert 'rect' not in model.sim_params['artifacts']['cutout_window']
    for item, value in zip(row.editor.items[1:], (60, 20, 90), strict=True):
        item.setValue(value)
    assert model.sim_params['artifacts']['cutout_window']['rect'] == [10, 60, 20, 90]
