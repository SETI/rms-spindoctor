"""Helpers that set a row of the scene editor the way an operator does.

Import this only after the importing test module has made sure PyQt6 is usable.
"""

from typing import Any

from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QCheckBox, QComboBox, QLineEdit

from spindoctor.ui.sim_editor.field_control import ListBox


def set_row(row: Any) -> None:
    """Check a row's box and, when the row is left blank, type a value into it.

    A scene that validation refuses cannot say the renderer's value of an unset key, so
    checking such a row leaves its control blank until a value is typed, and the key is
    written then.  Checking one of these rows is therefore not enough to write its key.
    """
    row.set_check.setChecked(True)
    if row.value() is not None:
        return
    editor = row.editor
    if isinstance(editor, QCheckBox):
        # A blank check box is partly checked, which counts as checked for its toggle.
        editor.setChecked(False)
        editor.setChecked(True)
    elif isinstance(editor, QComboBox):
        editor.setCurrentIndex(0)
    elif isinstance(editor, QLineEdit):
        editor.setText('typed')
        editor.editingFinished.emit()
    elif isinstance(editor, ListBox):
        # Typing into an item is an edit only when it changes what the item shows.
        for box in editor.items:
            _nudge(box)
    else:
        _nudge(editor)


def _nudge(box: Any) -> None:
    """Move a number box up by up to ten steps, which is an edit however the box was left.

    Ten steps leave room for a row tied below another row's value, which the next row
    typed would otherwise pin to its limit.
    """
    target = min(box.value() + 10 * box.singleStep(), box.maximum())
    box.setValue(target if target != box.value() else box.value() - box.singleStep())


def type_number(box: Any, text: str) -> None:
    """Type ``text`` into a number box key by key, as an operator does.

    Unlike a call of ``setValue``, this emits the line edit's ``textEdited`` signal, and
    it does so for a number equal to the one the box already holds.
    """
    editor = box.lineEdit()
    editor.selectAll()
    # The PyQt6 stub declares this static method as an instance method.
    QTest.keyClicks(editor, text)  # type: ignore[call-arg, arg-type]
