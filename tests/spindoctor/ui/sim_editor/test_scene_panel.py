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
    from PyQt6.QtWidgets import QApplication, QDoubleSpinBox, QSpinBox
except (ImportError, OSError) as exc:
    pytest.skip(f'PyQt6/QtWidgets not available: {exc}', allow_module_level=True)

from spindoctor.schema import Bool, Float, NonNegInt, Positive, Unit
from spindoctor.sim.scene.declare import EditorHint, FloatWithin, NonEmptyStr, optional, required
from spindoctor.ui.sim_editor.scene_panel import BlockControls, FieldControl, field_control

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
    mode: Literal['a', 'b'] | None = optional('truth', 'A mode.', default='b')
    flag: Bool | None = optional('truth', 'A flag.', default=True)
    spans: tuple[Float, ...] | None = optional('truth', 'Some spans.', default='none')
    label: NonEmptyStr | None = optional('truth', 'A label.', when_absent='none')
    inner: _Inner | None = optional('truth', 'A nested block.', when_absent='none')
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
    assert control.tooltip == "A scale.\n\nWhen unset: the camera's value."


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
    """A row the scene leaves out shows the declared default, disabled."""
    spin = _spin(controls, 'fraction')
    shown = (controls.rows['fraction'].is_set(), spin.isEnabled(), spin.value())
    assert shown == (False, False, 0.5)


def test_an_unset_row_shows_the_renderers_value(controls: BlockControls) -> None:
    """A row the scene leaves out shows the value the renderer reports for it."""
    controls.show_unset({'scale': 2.5})
    assert _spin(controls, 'scale').value() == 2.5


def test_checking_a_row_writes_the_renderers_value_exactly(controls: BlockControls) -> None:
    """Checking an unset row writes the renderer's value, finer than the control shows."""
    controls.show_unset({'scale': 2.123456789})
    controls.rows['scale'].set_check.setChecked(True)
    assert controls.block() == {'scale': 2.123456789}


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
