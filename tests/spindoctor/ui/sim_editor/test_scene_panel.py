"""The sim editor's generated controls follow each field's type, range, and hint.

Qt runs headless (offscreen platform).
"""

import dataclasses
import os
import typing
from dataclasses import dataclass
from typing import Annotated, Any, Literal

import pytest
from pydantic import AfterValidator

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

try:
    from PyQt6.QtCore import QEvent, Qt
    from PyQt6.QtGui import QFocusEvent, QKeyEvent, QStandardItem, QStandardItemModel, QValidator
    from PyQt6.QtWidgets import QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QSpinBox
except (ImportError, OSError) as exc:
    pytest.skip(f'PyQt6/QtWidgets not available: {exc}', allow_module_level=True)

from tests.spindoctor.ui.sim_editor.sim_editor_rows import type_number

from spindoctor.nav_technique.confidence_config import shipped_techniques
from spindoctor.schema import Bool, Float, NonNegInt, Positive, Unit
from spindoctor.schema.errors import Issue
from spindoctor.sim.artifact_modes.params import int_list
from spindoctor.sim.scene.declare import EditorHint, FloatWithin, NonEmptyStr, optional, required
from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.idealized_camera import InstrumentConfigMagOffset
from spindoctor.sim.scene.truth import FUSED_TECHNIQUE, Expected
from spindoctor.sim.scene.truth_detector import DetectorOverride, Noise
from spindoctor.ui.sim_editor.block_controls import BlockControls, KeyedEntryList
from spindoctor.ui.sim_editor.field_control import (
    FieldControl,
    ListBox,
    NumberBox,
    field_control,
    number_text,
)
from spindoctor.ui.sim_editor.field_row import UNKNOWN
from spindoctor.ui.sim_editor.global_fields import technique_names
from spindoctor.ui.sim_editor.scene_panel import BlockPanel, TopLevelPanel, limit_row

_Tilt = Annotated[Float, AfterValidator(FloatWithin(-90.0, 90.0, low_open=True))]
_Fine = Annotated[Float, AfterValidator(FloatWithin(0.00004, 0.99996, low_open=True))]
_JustBelowOne = Annotated[Float, AfterValidator(FloatWithin(0.0, 0.9999999999999))]
_OneUlpBelowOne = Annotated[Float, AfterValidator(FloatWithin(0.0, 0.9999999999999999))]


@dataclass(frozen=True, kw_only=True)
class _Inner:
    """A nested block of one key."""

    depth: Positive | None = optional('truth', 'A depth.', default=1.0)


@dataclass(frozen=True, kw_only=True)
class _Block:
    """A block with one field of each kind the generated controls handle."""

    scale: Positive | None = optional('truth', 'A scale.', when_absent="the camera's value")
    fraction: Unit | None = optional('truth', 'A fraction.', default=0.5)
    tilt: _Tilt | None = optional('truth', 'A tilt.', default=0.0)
    fine: _Fine | None = optional('truth', 'A fine value.', default=0.5)
    below_one: _JustBelowOne | None = optional('truth', 'Just under one.', default=0.5)
    ulp_below_one: _OneUlpBelowOne | None = optional('truth', 'One ulp under one.', default=0.5)
    count: NonNegInt | None = optional(
        'truth', 'A count.', default=3, editor=EditorHint(minimum=2.0, maximum=9.0)
    )
    rate: Float | None = optional(
        'truth', 'A stepped rate.', default=0.5, editor=EditorHint(0.0, 1.0, step=0.05)
    )
    mode: Literal['a', 'b'] | None = optional('truth', 'A mode.', default='b')
    flag: Bool | None = optional('truth', 'A flag.', default=True)
    spans: tuple[Float, ...] | None = optional('truth', 'Some spans.', default='none')
    label: NonEmptyStr | None = optional('truth', 'A label.', when_absent='none')
    inner: _Inner | None = optional('truth', 'A nested block.', when_absent='none')
    items: tuple[_Inner, ...] | None = optional('truth', 'A list of blocks.', when_absent='none')
    entries: list[_Inner] = required('truth', 'Some entries.')


def _control(name: str) -> FieldControl | None:
    """The generated control of one field of the test block."""
    hints = typing.get_type_hints(_Block, include_extras=True)
    item = next(item for item in dataclasses.fields(_Block) if item.name == name)
    return field_control(item, hints[name])


def _limits(name: str) -> tuple[str, float, float]:
    """A field's control kind, minimum, and maximum."""
    control = _control(name)
    assert control is not None
    return control.kind, control.minimum, control.maximum


def test_an_open_lower_bound_starts_one_step_inside() -> None:
    """A positive number's control starts at its smallest shown step above zero."""
    assert _limits('scale') == ('float', 1e-4, 1e9)


def test_a_closed_range_is_the_controls_range() -> None:
    """A number in [0, 1] gets a control from 0 to 1."""
    assert _limits('fraction') == ('float', 0.0, 1.0)


def test_a_declared_range_bounds_the_control() -> None:
    """A FloatWithin range bounds the control, an open end one step inside."""
    assert _limits('tilt') == ('float', -89.9999, 90.0)


def test_limits_finer_than_the_control_move_inward() -> None:
    """Limits between the control's steps move inward to the nearest step."""
    assert _limits('fine') == ('float', 1e-4, 0.9999)


def test_a_bound_just_below_a_grid_value_excludes_it() -> None:
    """A closed bound just under a grid value leaves that value out of the range."""
    assert _limits('below_one') == ('float', 0.0, 0.9999)


def test_a_bound_one_ulp_below_a_grid_value_excludes_it() -> None:
    """A closed bound one float step under a grid value leaves that value out."""
    assert _limits('ulp_below_one') == ('float', 0.0, 0.9999)


def test_an_editor_hint_narrows_the_range() -> None:
    """An editor hint narrows a whole number's range."""
    assert _limits('count') == ('int', 2.0, 9.0)


def test_a_literal_is_a_choice() -> None:
    """A field of fixed values gets a choice of them."""
    control = _control('mode')
    assert control is not None
    assert (control.kind, control.choices) == ('choice', ('a', 'b'))


def test_a_list_field_has_no_generated_control() -> None:
    """A field holding a list is not given a generated control."""
    assert _control('spans') is None


def test_the_tooltip_says_what_an_unset_key_gets() -> None:
    """A control's tooltip gives the key's meaning and its value when unset."""
    control = _control('scale')
    assert control is not None
    assert control.tooltip == (
        'Scale\nKey: scale\n\nA scale.\n\n'
        "When the scene leaves this key out, it gets the camera's value."
    )


@pytest.fixture
def controls(qapp: QApplication) -> BlockControls:
    """The generated controls of the test block."""
    return BlockControls(_Block)


def test_unhandled_fields_are_listed_as_exceptions(controls: BlockControls) -> None:
    """The list fields and the checked string are the keys without a generated control."""
    assert controls.exceptions == ('spans', 'label', 'entries')


def test_a_loaded_key_without_a_control_survives_an_edit(controls: BlockControls) -> None:
    """A loaded key no generated control edits stays in the block after an edit."""
    controls.load({'spans': [1.0], 'count': 7})
    typing.cast(QSpinBox, controls.rows['count'].editor).setValue(8)
    assert controls.block() == {'spans': [1.0], 'count': 8}


def _spin(controls: BlockControls, key: str) -> QDoubleSpinBox:
    """The number control of one row."""
    return typing.cast(QDoubleSpinBox, controls.rows[key].editor)


def test_an_unset_row_shows_its_default(controls: BlockControls) -> None:
    """A row left out of the scene shows the declared default, disabled."""
    spin = _spin(controls, 'fraction')
    shown = (controls.rows['fraction'].is_set(), spin.isEnabled(), spin.value())
    assert shown == (False, False, 0.5)


def test_an_unset_row_shows_the_renderers_value(controls: BlockControls) -> None:
    """A row left out of the scene shows the value reported for it by the renderer."""
    controls.show_unset({'scale': 2.5})
    assert _spin(controls, 'scale').value() == 2.5


def test_checking_a_row_writes_the_renderers_value_exactly(controls: BlockControls) -> None:
    """Checking an unset row writes the renderer's value, finer than the control shows."""
    controls.show_unset({'scale': 2.123456789})
    controls.rows['scale'].set_check.setChecked(True)
    assert controls.block() == {'scale': 2.123456789}


def test_an_unset_row_without_a_renderers_value_or_default_is_blank(
    controls: BlockControls,
) -> None:
    """A row whose renderer's value is unknown and which declares no default is blank."""
    controls.show_unset({})
    assert _spin(controls, 'scale').text() == ''


def test_a_blank_rows_tooltip_says_the_simulator_works_the_value_out(
    controls: BlockControls,
) -> None:
    """The tooltip of a blank row says that the simulator works the value out."""
    controls.show_unset({})
    assert (
        _spin(controls, 'scale')
        .toolTip()
        .startswith('The simulator works out this value from the rest of the scene.')
    )


def test_an_unknown_marker_blanks_a_row_with_a_default(controls: BlockControls) -> None:
    """A row marked unknown is blank even though it declares a default."""
    controls.show_unset({'fraction': UNKNOWN})
    assert _spin(controls, 'fraction').text() == ''


def test_an_unknown_marker_blanks_a_nested_block(controls: BlockControls) -> None:
    """A nested block marked unknown blanks each of its rows."""
    controls.show_unset({'inner': UNKNOWN})
    spin = typing.cast(QDoubleSpinBox, controls.nested['inner'].rows['depth'].editor)
    assert spin.text() == ''


def test_an_unknown_choice_row_is_blank(controls: BlockControls) -> None:
    """A choice row marked unknown shows a blank."""
    controls.show_unset({'mode': UNKNOWN})
    assert typing.cast(QComboBox, controls.rows['mode'].editor).currentText() == ''


def test_checking_a_blank_row_writes_its_fallback(controls: BlockControls) -> None:
    """Checking a row whose renderer's value is unknown writes the control's fallback."""
    controls.show_unset({})
    controls.rows['scale'].set_check.setChecked(True)
    assert controls.block() == {'scale': controls.rows['scale'].control.fallback}


def test_a_refused_scene_writes_a_declared_default(controls: BlockControls) -> None:
    """A row that declares a default writes it when checked while the scene is refused."""
    controls.show_refused()
    controls.rows['fraction'].set_check.setChecked(True)
    assert controls.block() == {'fraction': 0.5}


def test_a_row_refused_while_being_checked_shows_blank(controls: BlockControls) -> None:
    """A scene that becomes refused as a row is checked clears the earlier renderer value."""
    controls.show_unset({'scale': 3.0})
    row = controls.rows['scale']
    row.before_set = row.show_refused
    row.set_check.setChecked(True)
    assert _spin(controls, 'scale').text() == ''


def test_typing_the_number_a_blank_row_replaced_writes_the_key(controls: BlockControls) -> None:
    """A number typed into a checked blank row counts as input when it equals the old one."""
    controls.show_unset({'scale': 3.0})
    row = controls.rows['scale']
    row.before_set = row.show_refused
    row.set_check.setChecked(True)
    type_number(_spin(controls, 'scale'), '3')
    assert controls.block() == {'scale': 3.0}


def test_an_unfinished_number_leaves_a_blank_row_waiting(controls: BlockControls) -> None:
    """A lone minus sign typed into a checked blank row does not write the key."""
    controls.show_unset({'scale': 3.0})
    row = controls.rows['scale']
    row.before_set = row.show_refused
    row.set_check.setChecked(True)
    type_number(_spin(controls, 'scale'), '-')
    assert controls.block() == {}


def test_clearing_a_checked_blank_row_blanks_it_again(controls: BlockControls) -> None:
    """Unchecking a row whose renderer's value is unknown shows the blank again."""
    controls.show_unset({})
    row = controls.rows['scale']
    row.set_check.setChecked(True)
    row.set_check.setChecked(False)
    assert _spin(controls, 'scale').text() == ''


def test_narrowing_a_blank_rows_limits_keeps_it_blank(controls: BlockControls) -> None:
    """A cross-key bound on a row whose renderer's value is unknown leaves it blank."""
    controls.show_unset({})
    limit_row(controls.rows['scale'], high=5.0)
    assert _spin(controls, 'scale').text() == ''


def test_a_nested_block_appears_only_while_set(controls: BlockControls) -> None:
    """A nested key writes its block, and clearing it removes the block."""
    row = controls.nested['inner'].rows['depth']
    row.set_check.setChecked(True)
    written = controls.block()
    row.set_check.setChecked(False)
    assert (written, controls.block()) == ({'inner': {'depth': 1.0}}, {})


def test_a_loaded_value_finer_than_its_control_survives_an_edit(
    controls: BlockControls,
) -> None:
    """Editing one row keeps another row's loaded value exactly, finer than its control."""
    controls.load({'fraction': 0.123456, 'tilt': 1.0})
    _spin(controls, 'tilt').setValue(2.0)
    assert controls.block() == {'fraction': 0.123456, 'tilt': 2.0}


def test_a_loaded_block_round_trips(controls: BlockControls) -> None:
    """Loading a block and reading it back gives the same block."""
    block: dict[str, Any] = {'mode': 'a', 'flag': False, 'count': 7, 'inner': {'depth': 4.0}}
    controls.load(block)
    assert controls.block() == block


def _label(block: type, name: str) -> str:
    """The generated control's label for one field of a scene block."""
    hints = typing.get_type_hints(block, include_extras=True)
    item = next(item for item in dataclasses.fields(block) if item.name == name)
    control = field_control(item, hints[name])
    assert control is not None
    return control.label


@pytest.mark.parametrize(
    ('block', 'name', 'label'),
    [
        (Noise, 'read_noise_dn', 'Read noise (DN)'),
        (Noise, 'dark_current_e_per_sec', 'Dark current (e-/s)'),
        (DetectorOverride, 'missing_data_rate', 'Missing data rate'),
        (DetectorOverride, 'star_color_mag_per_bv', 'Star color (mag per B-V)'),
        (Noise, 'cosmic_ray_events_per_pixel_per_sec', 'Cosmic rays (events/px/s)'),
    ],
)
def test_a_label_reads_the_key_in_words_with_its_unit(block: type, name: str, label: str) -> None:
    """A key's label is its name in words and its unit, or the label that it declares."""
    assert _label(block, name) == label


def test_a_row_label_keeps_the_key_in_its_tooltip(controls: BlockControls) -> None:
    """A row's label reads in words, and its tooltip starts with the scene key."""
    label = controls.rows['fraction'].label
    assert (label.text(), label.toolTip().startswith('Fraction\nKey: fraction\n')) == (
        'Fraction:',
        True,
    )


def test_a_step_sets_a_numbers_decimals() -> None:
    """A number whose hint declares a step of 0.05 holds two decimal places."""
    control = _control('rate')
    assert control is not None
    assert control.decimals == 2


@pytest.mark.parametrize(
    ('value', 'decimals', 'text'),
    [(6.0, 4, '6'), (0.4, 2, '0.4'), (1000.0, 4, '1000'), (0.0, 4, '0'), (2.0e-5, 5, '2e-5')],
)
def test_a_number_reads_without_trailing_zeros(value: float, decimals: int, text: str) -> None:
    """A number drops its trailing zeros, and a tiny one reads in scientific notation."""
    assert number_text(value, decimals) == text


def test_a_number_box_accepts_scientific_notation(qapp: QApplication) -> None:
    """A number typed as a mantissa and a power of ten is accepted and read back."""
    box = NumberBox()
    box.setDecimals(6)
    box.setRange(0.0, 1.0)
    state = box.validate('2e-5', 0)[0]
    assert (state, box.valueFromText('2e-5')) == (QValidator.State.Acceptable, 2.0e-5)


def test_choosing_a_choice_removes_the_value_outside_the_offers(qapp: QApplication) -> None:
    """A value outside the offers stays listed only while it is the one shown."""
    controls = BlockControls(_Block, choice_keys=('count',))
    controls.set_choices({'count': (2, 4)})
    controls.load({'count': 7})
    combo = typing.cast(QComboBox, controls.rows['count'].editor)
    combo.setCurrentIndex(0)
    assert [combo.itemText(index) for index in range(combo.count())] == ['2', '4']


def test_clearing_a_row_removes_the_value_outside_the_offers(qapp: QApplication) -> None:
    """A cleared row lists only the offers, so the value outside them cannot be picked."""
    controls = BlockControls(_Block, choice_keys=('count',))
    controls.set_choices({'count': (2, 4)})
    controls.load({'count': 7})
    controls.rows['count'].set_check.setChecked(False)
    combo = typing.cast(QComboBox, controls.rows['count'].editor)
    assert [combo.itemText(index) for index in range(combo.count())] == ['2', '4']


def test_a_return_press_after_focus_loss_keeps_the_typed_digits(qapp: QApplication) -> None:
    """Return on a rounded display keeps the typed value instead of the displayed one."""
    box = NumberBox()
    box.setDecimals(4)
    box.setRange(0.0, 1.0)
    box.show()
    edit = box.lineEdit()
    assert edit is not None
    edit.setFocus()
    edit.setText('0.123456')
    qapp.sendEvent(box, QFocusEvent(QEvent.Type.FocusOut, Qt.FocusReason.TabFocusReason))
    assert box.text() == '0.1235'
    qapp.sendEvent(
        box, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier)
    )
    assert box.value() == 0.123456


def test_a_return_press_on_a_loaded_value_keeps_its_digits(
    qapp: QApplication, controls: BlockControls
) -> None:
    """Return without a change leaves the loaded value as the scene gave it."""
    row = controls.rows['fraction']
    row.load(0.123456789)
    qapp.sendEvent(
        row.editor,
        QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier),
    )
    assert row.value() == 0.123456789


def test_a_return_press_on_a_clamped_loaded_value_keeps_it(
    qapp: QApplication, controls: BlockControls
) -> None:
    """Return without a change keeps a loaded value that the control clamps to its range."""
    row = controls.rows['fraction']
    editor = row.editor
    assert isinstance(editor, QDoubleSpinBox)
    editor.setDecimals(2)
    editor.setMinimum(0.01)
    row.load(0.00002)
    qapp.sendEvent(
        row.editor,
        QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier),
    )
    assert row.value() == 0.00002


def test_a_key_the_camera_does_not_use_is_grayed_out(controls: BlockControls) -> None:
    """An unset row whose key is unused is grayed out, and its tooltip says why."""
    controls.show_unavailable({'fraction': 'The camera ignores it.'})
    row = controls.rows['fraction']
    state = (row.set_check.isEnabled(), row.label.isEnabled())
    assert (state, row.label.toolTip().startswith('The camera ignores it.')) == (
        (False, False),
        True,
    )


def test_a_choice_key_lists_the_choices_it_is_given(qapp: QApplication) -> None:
    """A key whose values come from the camera lists the choices given to it by the panel."""
    controls = BlockControls(_Block, choice_keys=('count',))
    controls.set_choices({'count': (2, 4)})
    combo = typing.cast(QComboBox, controls.rows['count'].editor)
    assert [combo.itemText(i) for i in range(combo.count())] == ['2', '4']


def test_a_loaded_value_outside_the_choices_is_listed(qapp: QApplication) -> None:
    """A loaded value outside the choices is listed, so the row shows the scene's value."""
    controls = BlockControls(_Block, choice_keys=('count',))
    controls.set_choices({'count': (2, 4)})
    controls.load({'count': 7})
    combo = typing.cast(QComboBox, controls.rows['count'].editor)
    assert combo.currentText() == '7'


_Tiny = Annotated[Float, AfterValidator(FloatWithin(0.00001, 0.00002))]


@dataclass(frozen=True, kw_only=True)
class _Narrow:
    """A block whose one number has a range narrower than a control's smallest step."""

    tiny: _Tiny | None = optional('truth', 'A tiny value.', default=0.000015)


def test_a_range_narrower_than_a_step_is_an_exception(qapp: QApplication) -> None:
    """A number whose range is too narrow to hold a four-decimal value is declined a
    generated control.
    """
    assert BlockControls(_Narrow).exceptions == ('tiny',)


def test_a_tiny_number_keeps_every_digit_its_control_holds() -> None:
    """A tiny value in scientific notation keeps the digits held by its control."""
    assert number_text(0.000123456, 9) == '1.23456e-4'


def test_a_nested_choice_key_lists_its_choices(qapp: QApplication) -> None:
    """A choice key inside a nested block gets a list of choices too."""
    controls = BlockControls(_Block, choice_keys=('inner.depth',))
    controls.set_choices({'inner.depth': (1.0, 2.0)})
    combo = controls.all_rows()['inner.depth'].editor
    assert isinstance(combo, QComboBox)


def test_checking_a_choice_row_outside_its_choices_takes_the_first(qapp: QApplication) -> None:
    """A row whose default is not among its choices takes the first choice when checked."""
    controls = BlockControls(_Block, choice_keys=('count',))
    controls.set_choices({'count': (2, 4)})
    controls.rows['count'].set_check.setChecked(True)
    assert controls.block() == {'count': 2}


def test_checking_a_choice_row_skips_a_displayed_default(qapp: QApplication) -> None:
    """A default shown for an unset row is not offered, so checking takes the first choice."""
    controls = BlockControls(_Block, choice_keys=('count',))
    controls.set_choices({'count': (2, 4)})
    controls.show_unset({'count': 3})
    controls.rows['count'].set_check.setChecked(True)
    assert controls.block() == {'count': 2}


def test_a_cleared_loaded_value_is_not_offered_again(qapp: QApplication) -> None:
    """A loaded value outside the choices is not written after its row is cleared and checked."""
    controls = BlockControls(_Block, choice_keys=('count',))
    controls.set_choices({'count': (2, 4)})
    controls.load({'count': 7})
    row = controls.rows['count']
    row.set_check.setChecked(False)
    controls.show_unset({'count': 7})
    row.set_check.setChecked(True)
    assert controls.block() == {'count': 2}


def test_an_unset_default_outside_the_choices_is_not_listed(qapp: QApplication) -> None:
    """The renderer's value for an unset choice row stays out of the row's choices."""
    controls = BlockControls(_Block, choice_keys=('count',))
    controls.set_choices({'count': (2, 4)})
    controls.show_unset({'count': 3})
    editor = controls.rows['count'].editor
    assert isinstance(editor, QComboBox)
    assert [editor.itemText(index) for index in range(editor.count())] == ['2', '4']


def test_checking_a_choice_row_without_choices_leaves_it_unchecked(qapp: QApplication) -> None:
    """A choice row with an empty choice list cannot be checked, so it cannot write a key."""
    controls = BlockControls(_Block, choice_keys=('count',))
    controls.set_choices({'count': ()})
    controls.rows['count'].set_check.setChecked(True)
    assert controls.rows['count'].set_check.isChecked() is False


def test_a_set_key_the_camera_does_not_use_locks_its_value(controls: BlockControls) -> None:
    """A set row whose key is unused keeps its check box but refuses value edits."""
    controls.load({'fraction': 0.25})
    controls.show_unavailable({'fraction': 'The camera ignores it.'})
    row = controls.rows['fraction']
    assert (row.set_check.isEnabled(), row.editor.isEnabled()) == (True, False)


def test_a_list_of_blocks_gets_an_entry_list(controls: BlockControls) -> None:
    """A field holding a list of typed blocks is edited by an entry list."""
    assert list(controls.lists) == ['items']


def test_an_added_entry_has_every_key_unset(controls: BlockControls) -> None:
    """Adding an entry writes a list with one empty entry."""
    controls.lists['items'].add_button.click()
    assert controls.block() == {'items': [{}]}


def test_an_entry_edit_is_written(controls: BlockControls) -> None:
    """A key set in an entry is written into that entry."""
    controls.load({'items': [{}, {'depth': 2.0}]})
    row = controls.lists['items'].entry_controls[0].rows['depth']
    row.set_check.setChecked(True)
    typing.cast(QDoubleSpinBox, row.editor).setValue(3.5)
    assert controls.block() == {'items': [{'depth': 3.5}, {'depth': 2.0}]}


def test_removing_the_last_entry_leaves_the_list_out(controls: BlockControls) -> None:
    """Removing the only entry removes the list from the block."""
    controls.load({'items': [{'depth': 2.0}]})
    controls.lists['items'].remove_buttons[0].click()
    assert controls.block() == {}


def test_a_loaded_empty_list_is_kept(controls: BlockControls) -> None:
    """An empty list loaded from a scene stays in the block until the list is edited."""
    controls.load({'items': []})
    assert controls.block() == {'items': []}


def test_a_loaded_empty_nested_block_is_kept(controls: BlockControls) -> None:
    """An empty nested block loaded from a scene stays in the block until it is edited."""
    controls.load({'inner': {}})
    assert controls.block() == {'inner': {}}


def test_an_absent_nested_block_is_not_inserted(controls: BlockControls) -> None:
    """A nested block left out of the scene stays out of the block."""
    controls.load({})
    assert controls.block() == {}


def test_editing_a_loaded_empty_nested_block_drops_the_empty_block(
    controls: BlockControls,
) -> None:
    """Setting and then clearing a key in a loaded empty block leaves the block out."""
    controls.load({'inner': {}})
    row = controls.nested['inner'].rows['depth']
    row.set_check.setChecked(True)
    row.set_check.setChecked(False)
    assert controls.block() == {}


def test_a_flag_is_written_true(qapp: QApplication) -> None:
    """Checking a flag's row writes true, whatever the row showed while unset."""
    controls = BlockControls(_Block, flag_keys=('flag',))
    controls.show_unset({'flag': False})
    controls.rows['flag'].set_check.setChecked(True)
    assert controls.block() == {'flag': True}


def test_a_set_flag_has_no_value_to_edit(qapp: QApplication) -> None:
    """A set flag's value control stays disabled: its check box alone sets it."""
    controls = BlockControls(_Block, flag_keys=('flag',))
    controls.load({'flag': True})
    assert not controls.rows['flag'].editor.isEnabled()


def test_a_top_level_panel_writes_only_its_keys(qapp: QApplication) -> None:
    """A top-level panel removes its unset key and leaves the scene's other keys alone."""
    scene: dict[str, Any] = {'oversample': 2, 'size_v': 64}
    panel = TopLevelPanel(
        ('oversample',),
        effective=lambda _scene: {},
        scene=lambda: scene,
        on_edit=lambda _panel: None,
        title='Sampling',
    )
    panel.load(scene)
    panel.controls.rows['oversample'].set_check.setChecked(False)
    panel.save(scene)
    assert scene == {'size_v': 64}


def test_a_block_panel_shows_a_refusal_naming_the_block_itself(qapp: QApplication) -> None:
    """A refusal whose key path is the block's own key appears in the block's panel."""
    panel = BlockPanel(
        'detector',
        DetectorOverride,
        effective=lambda _scene: {},
        scene=lambda: {},
        on_edit=lambda _panel: None,
    )
    panel.show_refusal(SimSceneValidationError('scene: detector: invalid detector block'))
    assert panel.refusal.text() == 'detector: invalid detector block'


def test_a_block_panel_shows_the_lines_of_the_refusals_issues(qapp: QApplication) -> None:
    """The lines come from the issues, so a reason holding a colon stays whole."""
    panel = BlockPanel(
        'detector',
        DetectorOverride,
        effective=lambda _scene: {},
        scene=lambda: {},
        on_edit=lambda _panel: None,
    )
    issue = Issue('scene', 'detector.binning', 'bad: reason, with a colon')
    panel.show_refusal(SimSceneValidationError('scene: unrelated text', issues=(issue,)))
    assert panel.refusal.text() == 'detector.binning: bad: reason, with a colon'


def test_an_integer_list_item_follows_the_declared_step(qapp: QApplication) -> None:
    """An integer list whose hint gives a step moves by that step."""

    @dataclass
    class _Steps:
        pair: int_list(2) | None = optional(  # type: ignore[valid-type]
            'truth', 'A pair.', when_absent='none', editor=EditorHint(0.0, 100.0, step=5.0)
        )

    item = next(iter(dataclasses.fields(_Steps)))
    control = field_control(item, typing.get_type_hints(_Steps, include_extras=True)['pair'])
    assert control is not None
    box = ListBox(control)
    box.items[0].setValue(10)
    box.items[0].stepUp()
    assert box.items[0].value() == 15


def test_a_refused_nested_block_is_marked_with_its_set_rows(controls: BlockControls) -> None:
    """A refusal of the nested key marks the block's group and each set row in it."""
    controls.load({'inner': {'depth': 2.0}})
    controls.mark_refused({'inner': 'not for this body'})
    group = controls._groups['inner']
    assert group.toolTip() == 'The scene is refused. not for this body'
    assert (
        controls.nested['inner']
        .rows['depth']
        .label.toolTip()
        .startswith('The scene is refused. not for')
    )
    assert controls.block() == {'inner': {'depth': 2.0}}


def test_an_unknown_key_in_a_group_leaves_its_set_rows_unmarked(controls: BlockControls) -> None:
    """A refusal about a key inside a group marks the group but not the group's other rows."""
    controls.load({'inner': {'depth': 2.0}})
    controls.mark_refused({'inner': 'unknown key', 'inner.sweep': 'unknown key'})
    assert controls._groups['inner'].toolTip().startswith('The scene is refused. unknown key')
    assert not controls.nested['inner'].rows['depth'].label.toolTip().startswith('The scene')


def test_a_refused_unavailable_group_keeps_the_availability_note(controls: BlockControls) -> None:
    """A refusal adds to the unused-group note, and clearing the refusal restores the note."""
    controls.show_unavailable({'inner.depth': 'The camera does not use this.'})
    controls.mark_refused({'unrelated': 'other'})
    assert 'The camera does not use this.' in controls._groups['inner'].toolTip()
    controls.mark_refused({'inner': 'not for this body'})
    tip = controls._groups['inner'].toolTip()
    assert tip.startswith('The scene is refused. not for this body')
    assert 'The camera does not use this.' in tip
    controls.mark_refused({})
    assert 'The camera does not use this.' in controls._groups['inner'].toolTip()


def test_clearing_the_refusal_restores_a_nested_group(controls: BlockControls) -> None:
    """A group marked as refused returns to its own tooltip when the refusal clears."""
    controls.load({'inner': {'depth': 2.0}})
    tip = controls._groups['inner'].toolTip()
    controls.mark_refused({'inner': 'not for this body'})
    controls.mark_refused({})
    assert controls._groups['inner'].toolTip() == tip


def test_the_refusal_reason_leads_the_tooltip_of_a_blank_row(controls: BlockControls) -> None:
    """A marked row that is also blank puts the validator's reason before the blank note."""
    controls.show_refused()
    row = controls.rows['scale']
    row.show_refusal_mark('required here')
    assert row.label.toolTip().startswith('The scene is refused. required here')


def test_checking_a_choice_row_skips_an_unusable_default(qapp: QApplication) -> None:
    """A displayed value that the menu disables is not written when the row is checked."""
    controls = BlockControls(_Block, choice_keys=('count',))
    controls.set_choices({'count': (2, 4)}, unusable={'count': {2: 'refused'}})
    controls.show_unset({'count': 2})
    controls.rows['count'].set_check.setChecked(True)
    assert controls.block() == {'count': 4}


def test_a_choice_row_with_no_usable_choice_stays_unchecked(qapp: QApplication) -> None:
    """Checking a choice row whose every choice is disabled leaves it unchecked."""
    controls = BlockControls(_Block, choice_keys=('count',))
    controls.set_choices({'count': (2, 4)}, unusable={'count': {2: 'refused', 4: 'refused'}})
    controls.rows['count'].set_check.setChecked(True)
    assert controls.block() == {}


def test_a_row_tooltip_gives_the_full_key_path(qapp: QApplication) -> None:
    """A row built with the path of its block shows the full key path in its tooltip."""
    controls = BlockControls(_Inner, prefix='optics.psf.')
    assert 'Key: optics.psf.depth\n' in controls.rows['depth'].label.toolTip()


def test_a_list_marked_refused_by_its_own_path(controls: BlockControls) -> None:
    """A refusal that names the list itself marks the list's group."""
    controls.load({'items': [{}]})
    controls.mark_refused({'items': 'not for this body'})
    assert controls._groups['items'].toolTip() == 'The scene is refused. not for this body'


def test_an_empty_loaded_list_can_be_removed(controls: BlockControls) -> None:
    """The list's removal button leaves a loaded empty list out of the block."""
    controls.load({'items': []})
    button = controls.lists['items'].remove_list_button
    assert button.isEnabled()
    button.click()
    assert controls.block() == {}


def test_a_list_the_scene_leaves_out_has_nothing_to_remove(controls: BlockControls) -> None:
    """The list's removal button is disabled while the scene leaves the list out."""
    controls.load({})
    assert not controls.lists['items'].remove_list_button.isEnabled()


def test_a_refused_entry_of_a_blank_row_waits_for_a_valid_number(controls: BlockControls) -> None:
    """Return on a lone minus sign leaves a checked blank row unwritten."""
    controls.show_unset({'scale': 3.0})
    row = controls.rows['scale']
    row.before_set = row.show_refused
    row.set_check.setChecked(True)
    box = _spin(controls, 'scale')
    type_number(box, '-')
    box.valueChanged.emit(3.0)
    assert controls.block() == {}


def test_a_value_the_box_rounds_differently_is_an_edit(qapp: QApplication) -> None:
    """Typing the number that Python rounds a loaded value to, not the box, is an edit."""
    controls = BlockControls(_Block)
    # The box shows 0.625 as 0.63, while Python rounds it to 0.62.
    controls.load({'rate': 0.625})
    type_number(_spin(controls, 'rate'), '0.62')
    assert controls.block() == {'rate': 0.62}


def test_the_first_click_on_a_blank_check_box_writes_the_key(qapp: QApplication) -> None:
    """A blank Boolean row writes true as soon as its partly checked box is clicked."""
    controls = BlockControls(_Block)
    controls.show_unset({})
    row = controls.rows['flag']
    row.show_refused()
    row.set_check.setChecked(True)
    row.before_set = None
    editor = typing.cast(QCheckBox, row.editor)
    editor.setCheckState(Qt.CheckState.Checked)
    assert controls.block() == {'flag': True}


def _techniques(qapp: QApplication) -> BlockControls:
    """The controls of the ``expected`` block, with every technique name offered."""
    controls = BlockControls(Expected, choice_keys=('techniques',))
    controls.set_choices({'techniques': ['fused', 'BodyLimbNav', 'RingEdgeNav']})
    return controls


def test_a_mapping_of_blocks_gets_a_keyed_entry_list(qapp: QApplication) -> None:
    """A field that maps names to typed blocks is edited by a keyed entry list."""
    assert isinstance(_techniques(qapp).lists['techniques'], KeyedEntryList)


def test_an_added_technique_takes_the_first_unused_name(qapp: QApplication) -> None:
    """Adding an entry writes the first offered name that no entry uses, with every key unset."""
    controls = _techniques(qapp)
    controls.lists['techniques'].add_button.click()
    controls.lists['techniques'].add_button.click()
    assert controls.block() == {'techniques': {'fused': {}, 'BodyLimbNav': {}}}


def test_a_loaded_technique_is_written_as_loaded(qapp: QApplication) -> None:
    """A technique entry with nested bands round-trips through the controls."""
    tolerance = {'error_px': 0.01, 'worst_px': 0.02, 'spread_px': 0.01, 'margin_px': 0.05}
    controls = _techniques(qapp)
    controls.load({'techniques': {'RingEdgeNav': {'tolerance': tolerance}}})
    assert controls.block() == {'techniques': {'RingEdgeNav': {'tolerance': tolerance}}}


def test_a_name_another_entry_uses_is_grayed_out(qapp: QApplication) -> None:
    """The key list of an entry grays out the names used by the other entries."""
    controls = _techniques(qapp)
    controls.load({'techniques': {'fused': {}, 'BodyLimbNav': {}}})
    editor = typing.cast(KeyedEntryList, controls.lists['techniques'])._key_editors[1]
    combo = typing.cast(QComboBox, editor._combo)
    model = typing.cast(QStandardItemModel, combo.model())
    enabled = [typing.cast(QStandardItem, model.item(row)).isEnabled() for row in range(3)]
    assert enabled == [False, True, True]


def test_the_add_button_is_disabled_when_every_name_is_used(qapp: QApplication) -> None:
    """With every offered name in use, every key is taken and a new entry cannot be added."""
    controls = _techniques(qapp)
    controls.load({'techniques': {'fused': {}, 'BodyLimbNav': {}, 'RingEdgeNav': {}}})
    assert controls.lists['techniques'].add_button.isEnabled() is False


def test_a_typed_key_that_repeats_another_goes_back(qapp: QApplication) -> None:
    """A typed name that another entry uses is refused: the key returns to its old name."""
    controls = BlockControls(InstrumentConfigMagOffset)
    controls.load({'mag_offset_table': {'A': {'default': 1.0}, 'B': {'default': 2.0}}})
    editor = typing.cast(KeyedEntryList, controls.lists['mag_offset_table'])._key_editors[1]
    combo = typing.cast(QComboBox, editor._combo)
    combo.setCurrentText('A')
    editor.changed.emit()
    assert list(controls.block()['mag_offset_table']) == ['A', 'B']


def test_a_removed_technique_leaves_the_others(qapp: QApplication) -> None:
    """Removing one entry keeps the other entries with their keys."""
    controls = _techniques(qapp)
    controls.load({'techniques': {'fused': {}, 'BodyLimbNav': {}}})
    controls.lists['techniques'].remove_buttons[0].click()
    assert controls.block() == {'techniques': {'BodyLimbNav': {}}}


def test_a_refused_technique_band_is_marked(qapp: QApplication) -> None:
    """The refusal of a key inside one entry marks that entry's group."""
    controls = _techniques(qapp)
    controls.load({'techniques': {'BodyLimbNav': {'spurious': True}}})
    controls.mark_refused({'techniques.BodyLimbNav.spurious': 'needs a known_error'})
    entry = controls.lists['techniques'].entry_controls[0]
    assert 'needs a known_error' in entry.rows['spurious'].label.toolTip()


def test_the_expected_panel_offers_the_fused_answer_and_each_technique(qapp: QApplication) -> None:
    """The names offered for a technique entry come from the registry of techniques."""
    assert technique_names({}) == [
        FUSED_TECHNIQUE,
        *(technique.name for technique in shipped_techniques()),
    ]
