"""The generated controls of one typed scene block, and the lists of typed entries in it.

:class:`BlockControls` builds one :class:`~spindoctor.ui.sim_editor.field_row.FieldRow`
per scalar field of a typed block.  :func:`~spindoctor.ui.sim_editor.field_control.field_control`
reads a field's type, range, declared default, description, label, and editor hint.  A
field that holds a typed block gets a nested group of rows, and the scene carries the
nested block only while one of its keys is set.  A field that holds a list of typed blocks
gets an :class:`EntryList`: one group of rows per entry, with buttons that add and remove
entries, and the scene carries the list only while it has an entry.  A field whose type
no generated control edits, such as a list of numbers of any length, is listed in
:attr:`BlockControls.exceptions`, and the panel that owns the block hand-writes its
control or documents it as set in YAML only.  A nested block or list that the scene
loaded empty (``{}`` or ``[]``) stays in the scene until the operator edits it, so an
explicitly empty container is told apart from a key that is left out.
"""

import dataclasses
import types
import typing
from collections.abc import Callable, Collection, Mapping, Sequence
from typing import Any, Literal

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtGui import QStandardItemModel
from PyQt6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from spindoctor.sim.scene.declare import declaration_of, editor_label, scene_key
from spindoctor.ui.sim_editor.field_control import (
    FieldControl,
    describe_key,
    field_control,
    mapping_field,
    value_control,
)
from spindoctor.ui.sim_editor.field_row import (
    REFUSAL_PREFIX,
    UNKNOWN,
    FieldRow,
    UnknownType,
    inner_reasons,
)

__all__ = ['BlockControls', 'EntryList', 'InheritedTable', 'KeyedEntryList']


@dataclasses.dataclass(frozen=True)
class InheritedTable:
    """The camera's table for a key that is also one pair, with the pair that applies.

    Parameters:
        entries: The camera's table, by key.
        applied: The pair that the camera applies to the scene, or None when no entry of
            the camera's table applies.
    """

    entries: Mapping[Any, Any]
    applied: Any = None


def _nested_block(annotation: Any) -> type | None:
    """The typed block a field holds, required or optional, or None for any other field."""
    if dataclasses.is_dataclass(annotation):
        return typing.cast(type, annotation)
    if typing.get_origin(annotation) not in (typing.Union, types.UnionType):
        return None
    members = [member for member in typing.get_args(annotation) if member is not type(None)]
    if len(members) == 1 and dataclasses.is_dataclass(members[0]):
        return typing.cast(type, members[0])
    return None


def _entry_block(annotation: Any) -> type | None:
    """The typed block each entry of an optional list field holds, or None for any other
    field."""
    if typing.get_origin(annotation) not in (typing.Union, types.UnionType):
        return None
    members = [member for member in typing.get_args(annotation) if member is not type(None)]
    if len(members) != 1 or typing.get_origin(members[0]) is not tuple:
        return None
    args = typing.get_args(members[0])
    if len(args) == 2 and args[1] is Ellipsis and dataclasses.is_dataclass(args[0]):
        return typing.cast(type, args[0])
    return None


def _inner_paths(paths: Collection[str], key: str) -> list[str]:
    """The paths under ``key``, each with the ``key.`` prefix removed."""
    prefix = f'{key}.'
    return [path.removeprefix(prefix) for path in paths if path.startswith(prefix)]


class BlockControls(QWidget):
    """The generated controls of one typed scene block: one row per scalar key.

    Parameters:
        block: The typed block's dataclass.
        choice_keys: The key paths whose values come from the scene's camera, each
            edited by a list of choices that the owning panel fills.
        flag_keys: The key paths that are written true or left out, each set by its
            row's check box alone.
        keys: The block's keys that get controls, in the order of their rows, or None for
            every key in the order the block declares them.
        prefix: The block's path in the scene with a trailing dot, such as
            ``'optics.psf.'``, shown in the tooltips.  Empty for a block at the top level.
    """

    #: Emitted when the operator edits any key of the block.
    edited = pyqtSignal()

    def __init__(
        self,
        block: type,
        *,
        choice_keys: Collection[str] = (),
        flag_keys: Collection[str] = (),
        keys: Collection[str] | None = None,
        prefix: str = '',
    ) -> None:
        """Build a row per scalar field, a nested group per typed-block field, and an
        entry list per field that holds a list of typed blocks."""
        super().__init__()
        form = QFormLayout(self)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        # A row too wide for its label and control side by side puts the control below
        # the label, so the panel fits a narrow tab.
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.rows: dict[str, FieldRow] = {}
        self.nested: dict[str, BlockControls] = {}
        #: The entry list of each key that holds a list of typed blocks.
        self.lists: dict[str, EntryList] = {}
        self._groups: dict[str, QGroupBox] = {}
        # Each nested group's tooltip: its key and the key's meaning.
        self._group_tips: dict[str, str] = {}
        exceptions: list[str] = []
        hints = typing.get_type_hints(block, include_extras=True)
        items = [
            item for item in dataclasses.fields(block) if keys is None or scene_key(item) in keys
        ]
        if keys is not None:
            # The rows follow the order of the keys given.
            order = list(keys)
            items.sort(key=lambda item: order.index(scene_key(item)))
        for item in items:
            key = scene_key(item)
            control = field_control(item, hints[item.name])
            mapped = mapping_field(hints[item.name])
            if control is None and key in choice_keys and mapped is None:
                # A choice control offers only values that a checked string accepts.
                control = FieldControl(key, 'choice', declaration_of(item), editor_label(item))
            if control is not None:
                if key in choice_keys:
                    control = dataclasses.replace(control, kind='choice', choices=())
                elif key in flag_keys:
                    control = dataclasses.replace(control, kind='flag')
                row = FieldRow(dataclasses.replace(control, path=f'{prefix}{key}'))
                row.edited.connect(self.edited)
                self.rows[key] = row
                form.addRow(row.label, row)
                continue
            if mapped is not None and self._add_mapping(
                form, item, mapped, prefix=prefix, choice=key in choice_keys
            ):
                continue
            entry = _entry_block(hints[item.name])
            inner = _nested_block(hints[item.name])
            if entry is None and inner is None:
                exceptions.append(key)
                continue
            tip = describe_key(
                editor_label(item), f'{prefix}{key}', declaration_of(item).description
            )
            group = QGroupBox(editor_label(item))
            group.setToolTip(tip)
            if entry is not None:
                entries = EntryList(entry, prefix=f'{prefix}{key}')
                entries.edited.connect(self.edited)
                self.lists[key] = entries
                QVBoxLayout(group).addWidget(entries)
                self._groups[key] = group
                self._group_tips[key] = tip
                form.addRow(group)
                continue
            controls = BlockControls(
                typing.cast(type, inner),
                choice_keys=_inner_paths(choice_keys, key),
                flag_keys=_inner_paths(flag_keys, key),
                prefix=f'{prefix}{key}.',
            )
            controls.edited.connect(self.edited)
            self.nested[key] = controls
            self._group_tips[key] = tip
            group_layout = QVBoxLayout(group)
            group_layout.addWidget(controls)
            if not dataclasses.is_dataclass(hints[item.name]):
                # A required key of an optional block cannot be unchecked while set, so a
                # button leaves the whole block out of the scene.
                remove = QPushButton('Remove block')
                remove.setToolTip(f'Remove {key} from the scene. This clears every key in it.')
                remove.clicked.connect(lambda _checked=False, c=controls: self._remove_block(c))
                group_layout.addWidget(remove)
            self._groups[key] = group
            form.addRow(group)
        #: The keys of the block that no generated control edits.
        self.exceptions: tuple[str, ...] = tuple(exceptions)
        # The loaded block's keys that no generated control edits, kept as loaded.
        self._unowned: dict[str, Any] = {}
        # Why the scene's camera does not use each key path, as last shown.
        self._unavailable: dict[str, str] = {}
        # The validator's reason for each nested group that it refuses.
        self._group_refusals: dict[str, str] = {}
        # Whether each nested group is grayed out whole as unused by the camera.
        self._group_unused: dict[str, bool] = {}
        # Whether the scene carries the block while it has no key, as a loaded empty block
        # does until the operator edits it.
        self._kept_empty = False
        self.edited.connect(self._forget_kept_empty)

    def _add_mapping(
        self,
        form: QFormLayout,
        item: dataclasses.Field[Any],
        mapped: Any,
        *,
        prefix: str,
        choice: bool,
    ) -> bool:
        """Add the controls of a field that holds a mapping from names to values.

        The mapping gets a keyed entry list.  A field that is also one other value, such
        as a margin that is one pair or a table of pairs, gets a row for that value above
        the list, and setting one empties the other.

        Parameters:
            form: The block's form layout.
            item: The field.
            mapped: The field's mapping, read by
                :func:`~spindoctor.ui.sim_editor.field_control.mapping_field`.
            prefix: The block's path in the scene with a trailing dot.
            choice: Whether the owning panel offers the keys.

        Returns:
            Whether the field got controls; False for a mapping of values that no
            generated control edits.
        """
        key = scene_key(item)
        path = f'{prefix}{key}'
        declared = declaration_of(item)
        label = editor_label(item)
        entry: type | FieldControl | None
        if dataclasses.is_dataclass(mapped.value):
            entry = typing.cast(type, mapped.value)
        else:
            entry = value_control(
                mapped.value,
                key=path,
                description=f'One value of {label}. {declared.description}',
                label=label,
            )
        if entry is None:
            return False
        if mapped.alternative is not None:
            single = field_control(item, mapped.alternative)
            if single is None:
                return False
            row = FieldRow(dataclasses.replace(single, path=path))
            self.rows[key] = row
            form.addRow(row.label, row)
        entries = KeyedEntryList(
            entry,
            key_kind='choice' if choice else mapped.key_kind,
            key_range=(int(mapped.key_minimum), int(mapped.key_maximum)),
            prefix=path,
        )
        tip = describe_key(label, path, declared.description)
        group = QGroupBox(label if mapped.alternative is None else f'{label}, by image height')
        group.setToolTip(tip)
        QVBoxLayout(group).addWidget(entries)
        self.lists[key] = entries
        self._groups[key] = group
        self._group_tips[key] = tip
        form.addRow(group)
        if mapped.alternative is not None:
            # The key holds one value or a table, never both: setting one empties the other,
            # before the block tells its owner about the edit.
            # A checked pair waiting for its numbers leaves the table in place.
            row.edited.connect(lambda: entries.load(None) if row.value() is not None else None)
            entries.edited.connect(lambda: row.load(None) if entries.entries() else None)
            row.edited.connect(self.edited)
        entries.edited.connect(self.edited)
        return True

    def _list_at(self, path: str) -> 'EntryList':
        """The entry list at a dotted path within the block."""
        if path in self.lists:
            return self.lists[path]
        head, _, rest = path.partition('.')
        return self.nested[head]._list_at(rest)

    def load(self, block: Mapping[str, Any] | None) -> None:
        """Show a scene block's values, every key left out of it unset.

        A key no generated control edits is kept as loaded, so a save carries it.

        Parameters:
            block: The scene's block, or None when it is left out of the scene.
        """
        values: Mapping[str, Any] = block or {}
        self._kept_empty = block is not None and not block
        for key, row in self.rows.items():
            value = values.get(key)
            # A table loads into the key's entry list, and the row shows the key unset.
            row.load(None if key in self.lists and isinstance(value, Mapping) else value)
        for key, controls in self.nested.items():
            inner = values.get(key)
            controls.load(inner if isinstance(inner, Mapping) else None)
        for key, entries in self.lists.items():
            listed = values.get(key)
            entries.load(listed if entries.holds(listed) else None)
        owned = self.rows.keys() | self.nested.keys() | self.lists.keys()
        self._unowned = {key: value for key, value in values.items() if key not in owned}
        self._enable_groups()

    def block(self) -> dict[str, Any]:
        """The block the controls describe: each set key, each nested block that is nonempty or
        was loaded empty, each entry list, and each loaded key that no generated control edits."""
        block = dict(self._unowned)
        for key, row in self.rows.items():
            value = row.value()
            if value is not None:
                block[key] = value
        for key, controls in self.nested.items():
            inner = controls.block()
            if inner or controls.kept_empty:
                block[key] = inner
        for key, entries in self.lists.items():
            listed = entries.entries()
            if listed is not None:
                block[key] = listed
        return block

    def _remove_block(self, controls: 'BlockControls') -> None:
        """Leave a nested block out of the scene, clearing every key in it."""
        controls.load(None)
        self.edited.emit()

    @property
    def kept_empty(self) -> bool:
        """Whether the block is carried while it has no key, as a loaded empty block is."""
        return self._kept_empty

    def _forget_kept_empty(self) -> None:
        """Stop carrying a loaded empty block once the operator edits it."""
        self._kept_empty = False

    def show_unset(self, values: Mapping[str, Any] | UnknownType) -> None:
        """Show the renderer's value in each unset row.

        Parameters:
            values: The renderer's value of each key that it can say, with a mapping or
                :data:`UNKNOWN` for a nested block, and a mapping or an
                :class:`InheritedTable` for a key held by a keyed list, which the list
                shows while the scene leaves the key out; a key missing here shows its declared
                default, or a blank for a key without one.  :data:`UNKNOWN` in place of
                the mapping blanks every row.
        """
        known: Mapping[str, Any] = {} if values is UNKNOWN else values
        for key, row in self.rows.items():
            value = known.get(key)
            if isinstance(value, InheritedTable):
                value = value.applied
            elif isinstance(value, Mapping):
                value = None
            row.show_unset(UNKNOWN if values is UNKNOWN else value)
        for key, entries in self.lists.items():
            if isinstance(entries, KeyedEntryList):
                value = known.get(key)
                table = value.entries if isinstance(value, InheritedTable) else value
                pair = self.rows.get(key)
                if pair is not None and pair.is_set():
                    table = None
                entries.show_inherited(table if isinstance(table, Mapping) else None)
        for key, controls in self.nested.items():
            inner = UNKNOWN if values is UNKNOWN else known.get(key)
            controls.show_unset(inner if isinstance(inner, Mapping) or inner is UNKNOWN else {})

    def show_refused(self) -> None:
        """Show every unset row as a refused scene leaves it: the declared default, or a
        blank for a key without one.

        A keyed list stops showing the camera's table, which may belong to the camera the
        scene had before, so adding an entry copies no table.
        """
        for row in self.rows.values():
            row.show_refused()
        for entries in self.lists.values():
            if isinstance(entries, KeyedEntryList):
                entries.show_inherited(None)
        for controls in self.nested.values():
            controls.show_refused()

    def set_choices(
        self,
        choices: Mapping[str, Sequence[Any]],
        *,
        unusable: Mapping[str, Mapping[Any, str]] | None = None,
    ) -> None:
        """Offer each choice key the camera's values.

        Parameters:
            choices: The values each choice key offers, keyed by its path in the block.
            unusable: For a choice key, why the scene cannot use some of its choices,
                keyed by the choice.
        """
        rows = self.all_rows()
        for path, values in choices.items():
            if path in rows:
                rows[path].set_choices(values, unusable=(unusable or {}).get(path))
            else:
                typing.cast(KeyedEntryList, self._list_at(path)).set_key_choices(
                    [str(value) for value in values]
                )

    def mark_refused(self, reasons: Mapping[str, str]) -> None:
        """Mark each row and list entry that the validator refuses, and clear the rest.

        Parameters:
            reasons: The validator's message for each refused key path or list entry,
                such as ``'binning'`` or ``'transits[0]'``, relative to the block.
        """
        for key, row in self.rows.items():
            row.show_refusal_mark(reasons.get(key))
        for key, controls in self.nested.items():
            reason = reasons.get(key)
            inner = inner_reasons(dict(reasons), key)
            if reason is not None and not inner:
                # Only the block as a whole is refused: its set rows carry the reason too.
                for path, row in controls.all_rows().items():
                    if row.is_set():
                        inner.setdefault(path, reason)
            controls.mark_refused(inner)
            group = self._groups[key]
            group.setStyleSheet('' if reason is None else 'QGroupBox { color: #c62828; }')
            if reason is None:
                self._group_refusals.pop(key, None)
            else:
                self._group_refusals[key] = reason
            self._show_group_tip(key)
        for key, entries in self.lists.items():
            reason = reasons.get(key)
            group = self._groups[key]
            group.setStyleSheet('' if reason is None else 'QGroupBox { color: #c62828; }')
            group.setToolTip(
                self._group_tips[key] if reason is None else f'{REFUSAL_PREFIX}{reason}'
            )
            entries.mark_refused(key, reasons)

    def show_unavailable(self, reasons: Mapping[str, str]) -> None:
        """Gray out each key the scene's camera does not use, and enable the rest.

        A nested group whose keys are all grayed out and unset is grayed out whole.

        Parameters:
            reasons: Why the camera does not use each such key, keyed by its path in
                the block.
        """
        self._unavailable = dict(reasons)
        for path, row in self.all_rows().items():
            row.show_unavailable(reasons.get(path))
        self._enable_groups()

    def _has_lists(self) -> bool:
        """Whether the block or any nested block has an entry list."""
        return bool(self.lists) or any(nested._has_lists() for nested in self.nested.values())

    def _enable_groups(self) -> None:
        """Gray out each nested group whose keys are all unused by the camera and unset."""
        for key, controls in self.nested.items():
            rows = controls.all_rows().values()
            unused = not controls._has_lists() and all(
                row.unavailable is not None and not row.is_set() for row in rows
            )
            group = self._groups[key]
            # A retained empty block keeps its group enabled so that its button can remove it.
            group.setEnabled(not unused or controls.kept_empty)
            self._group_unused[key] = unused
            self._show_group_tip(key)
            controls._enable_groups()

    def _show_group_tip(self, key: str) -> None:
        """Set a nested group's tooltip from its refusal and its availability.

        A refused group leads with the validator's reason. A group grayed out whole adds
        the reasons that its keys are unused. A group that is not refused ends with its own
        description.

        Parameters:
            key: The nested group's key.
        """
        controls = self.nested[key]
        refusal = self._group_refusals.get(key)
        parts: list[str] = []
        if refusal is not None:
            parts.append(f'{REFUSAL_PREFIX}{refusal}')
        if self._group_unused.get(key, False):
            unused_reasons = {
                row.unavailable
                for row in controls.all_rows().values()
                if row.unavailable is not None
            }
            parts.extend(sorted(unused_reasons))
        if refusal is None:
            parts.append(self._group_tips[key])
        self._groups[key].setToolTip('\n\n'.join(parts))

    def keyed_lists(self) -> list['KeyedEntryList']:
        """Every keyed list, nested ones included."""
        found = [entries for entries in self.lists.values() if isinstance(entries, KeyedEntryList)]
        for controls in self.nested.values():
            found.extend(controls.keyed_lists())
        return found

    def all_rows(self) -> dict[str, FieldRow]:
        """Every row, nested ones included, keyed by its dotted path within the block."""
        rows = dict(self.rows)
        for key, controls in self.nested.items():
            rows.update({f'{key}.{path}': row for path, row in controls.all_rows().items()})
        return rows


class EntryList(QWidget):
    """The entries of a list of typed blocks: a group of generated rows per entry.

    Each entry has a button that removes it, and the list a button that adds an entry
    with every key unset, or with the values that :attr:`new_entry` returns.  The scene carries the
    list while it has an entry, and an empty list loaded from a scene is kept until the
    operator edits the list.

    Parameters:
        entry: The typed block of one entry.
        prefix: The list's path in the scene, shown in the tooltips of each entry's keys.
    """

    #: Emitted when the operator adds, removes, or edits an entry.
    edited = pyqtSignal()

    def __init__(self, entry: type | FieldControl, *, prefix: str = '') -> None:
        """Build the empty list and its add button."""
        super().__init__()
        self._entry: Any = entry
        self._prefix = prefix
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._entries_layout = QVBoxLayout()
        layout.addLayout(self._entries_layout)
        self.add_button = QPushButton('Add entry')
        self.add_button.clicked.connect(self._on_add)
        layout.addWidget(self.add_button)
        #: The button that leaves the whole list out of the scene, enabled while the
        #: scene carries the list, even an empty one.
        self.remove_list_button = QPushButton('Remove list')
        self.remove_list_button.clicked.connect(self._on_remove_list)
        layout.addWidget(self.remove_list_button)
        # Each entry's group and controls, in list order.
        self._groups: list[QGroupBox] = []
        #: Each entry's controls, in list order.
        self.entry_controls: list[BlockControls] = []
        #: Each entry's remove button, in list order.
        self.remove_buttons: list[QPushButton] = []
        # Whether the scene carries the list while it is empty.
        self._kept_empty = False
        #: Returns the values of an entry that the add button appends, read when the button
        #: is clicked, or None for an entry with every key unset; a panel sets it for an
        #: entry that needs a key to be valid.
        self.new_entry: Callable[[], Mapping[str, Any] | None] | None = None
        self._sync_remove_list()

    def _sync_remove_list(self) -> None:
        """Enable the list's removal button while the scene carries the list."""
        self.remove_list_button.setEnabled(self.entries() is not None)

    def _on_remove_list(self) -> None:
        """Leave the whole list, with every entry, out of the scene."""
        while self._groups:
            self._remove_at(len(self._groups) - 1, renumber=False)
        self._kept_empty = False
        self._sync_remove_list()
        self.edited.emit()

    def load(self, entries: Sequence[Any] | None) -> None:
        """Show a scene's entries, replacing the ones shown.

        Parameters:
            entries: The scene's list, or None when it is left out of the scene.
        """
        while self._groups:
            self._remove_at(len(self._groups) - 1, renumber=False)
        self._kept_empty = entries is not None
        for entry in entries or ():
            self._append(entry if isinstance(entry, Mapping) else None)
        self._sync_remove_list()

    def entries(self) -> list[dict[str, Any]] | None:
        """The list the entries describe, or None when the scene leaves it out."""
        if not self.entry_controls and not self._kept_empty:
            return None
        return [controls.block() for controls in self.entry_controls]

    def holds(self, value: Any) -> bool:
        """Whether ``value`` is a list that the entries can show."""
        return isinstance(value, Sequence) and not isinstance(value, str)

    def _new_controls(self, values: Any) -> Any:
        """The controls of one entry, showing ``values``."""
        controls = BlockControls(self._entry, prefix=f'{self._prefix}[].')
        controls.load(values)
        return controls

    def _retitle(self) -> None:
        """Number the entries' groups from 1."""
        for number, box in enumerate(self._groups, start=1):
            box.setTitle(f'Entry {number}')

    def _append(self, values: Any, *, header: QWidget | None = None) -> None:
        """Add an entry showing ``values`` at the end of the list.

        Parameters:
            values: The entry's values, or None for every key unset.
            header: A widget placed above the entry's controls, such as its key.
        """
        controls = self._new_controls(values)
        controls.edited.connect(self.edited)
        group = QGroupBox()
        layout = QVBoxLayout(group)
        if header is not None:
            layout.addWidget(header)
        layout.addWidget(controls)
        remove = QPushButton('Remove entry')
        remove.clicked.connect(lambda _checked=False, box=group: self._on_remove(box))
        layout.addWidget(remove)
        self._entries_layout.addWidget(group)
        self._groups.append(group)
        self.entry_controls.append(controls)
        self.remove_buttons.append(remove)
        self._retitle()
        self._sync_remove_list()

    def _remove_at(self, index: int, *, renumber: bool = True) -> None:
        """Remove and delete the entry at ``index``.

        Parameters:
            index: The entry's position in the list.
            renumber: Whether to number the remaining entries again.
        """
        group = self._groups.pop(index)
        self.entry_controls.pop(index)
        self.remove_buttons.pop(index)
        self._entries_layout.removeWidget(group)
        # Hidden at once: Qt deletes the group only when control returns to its event loop.
        group.hide()
        group.deleteLater()
        if renumber:
            self._retitle()

    def mark_refused(self, key: str, reasons: Mapping[str, str]) -> None:
        """Mark each entry and row of the list that the validator refuses.

        Parameters:
            key: The list's key in its block.
            reasons: The validator's messages, by key path relative to the block.
        """
        for number, (group, controls) in enumerate(
            zip(self._groups, self.entry_controls, strict=True)
        ):
            entry = f'{key}[{number}]'
            reason = reasons.get(entry)
            group.setStyleSheet('' if reason is None else 'QGroupBox { color: #c62828; }')
            group.setToolTip('' if reason is None else f'{REFUSAL_PREFIX}{reason}')
            controls.mark_refused(inner_reasons(dict(reasons), entry))

    def _on_add(self) -> None:
        """Add an entry showing the values that :attr:`new_entry` returns."""
        self._append(None if self.new_entry is None else self.new_entry())
        self.edited.emit()

    def _on_remove(self, group: QGroupBox) -> None:
        """Remove an entry; removing the last one leaves the list out of the scene."""
        self._remove_at(self._groups.index(group))
        self._kept_empty = False
        self._sync_remove_list()
        self.edited.emit()


class _KeyEditor(QWidget):
    """The key of one entry of a keyed list: a fixed list of names, a typed name, or a number.

    The key reverts to its last accepted value when the list refuses a duplicate.

    Parameters:
        kind: ``choice`` for a fixed list of names, ``text`` for a name that may also be
            typed, or ``int`` for a whole number.
        key_range: The smallest and largest whole-number key.
    """

    #: Emitted when the operator changes the key.
    changed = pyqtSignal()

    def __init__(self, kind: Literal['choice', 'text', 'int'], key_range: tuple[int, int]) -> None:
        """Build the editor, empty."""
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.kind = kind
        self._accepted: Any = None
        self._spin: QSpinBox | None = None
        self._combo: QComboBox | None = None
        if kind == 'int':
            self._spin = QSpinBox()
            self._spin.setRange(*key_range)
            # A key is checked against the others when the operator commits it, not at each
            # digit, so typing 1024 beside the key 1 does not stop at the 1.
            self._spin.setKeyboardTracking(False)
            self._spin.valueChanged.connect(lambda _value: self.changed.emit())
            layout.addWidget(self._spin)
            return
        self._combo = QComboBox()
        self._combo.setEditable(kind == 'text')
        if kind == 'text':
            line = self._combo.lineEdit()
            if line is not None:
                line.editingFinished.connect(self.changed.emit)
            self._combo.activated.connect(lambda _index: self.changed.emit())
        else:
            self._combo.activated.connect(lambda _index: self.changed.emit())
        layout.addWidget(self._combo)

    def key(self) -> Any:
        """The key shown."""
        if self._spin is not None:
            return self._spin.value()
        assert self._combo is not None
        return self._combo.currentText()

    def accept(self) -> None:
        """Take the key shown as the one to revert to."""
        self._accepted = self.key()

    def set_key(self, key: Any) -> None:
        """Show ``key`` without a signal, and take it as the accepted key.

        Parameters:
            key: The key; a name not among the offered ones is listed so it shows.
        """
        if self._spin is not None:
            self._spin.blockSignals(True)
            self._spin.setValue(int(key))
            self._spin.blockSignals(False)
        else:
            assert self._combo is not None
            self._combo.blockSignals(True)
            if self._combo.findText(str(key)) < 0:
                self._combo.addItem(str(key))
            self._combo.setCurrentText(str(key))
            self._combo.blockSignals(False)
        self.accept()

    def revert(self) -> None:
        """Show the last accepted key again."""
        self.set_key(self._accepted)

    def offer(self, names: Sequence[str], taken: Collection[Any]) -> None:
        """List the names offered, graying out each name that another entry uses.

        Parameters:
            names: The names to offer, in order; the key shown stays listed.
            taken: The keys of the other entries.
        """
        if self._combo is None:
            return
        shown = self.key()
        self._combo.blockSignals(True)
        self._combo.clear()
        listed = list(names) if shown in names or shown == '' else [*names, shown]
        self._combo.addItems(listed)
        self._combo.setCurrentText(shown)
        self._combo.blockSignals(False)
        model = typing.cast(QStandardItemModel, self._combo.model())
        for position, name in enumerate(listed):
            item = model.item(position)
            if item is not None:
                used = name in taken
                item.setEnabled(not used)
                item.setToolTip('Another entry uses this name.' if used else '')


class _ValueControls(QWidget):
    """The control of an entry whose value is a fixed number of numbers.

    Parameters:
        control: The generated control of the value.
    """

    #: Emitted when the operator edits the value.
    edited = pyqtSignal()

    def __init__(self, control: FieldControl) -> None:
        """Build the row, which the entry always sets."""
        super().__init__()
        self.control = control
        self.row = FieldRow(control)
        self.row.edited.connect(self.edited)
        QVBoxLayout(self).addWidget(self.row)

    def load(self, value: Any) -> None:
        """Show ``value``, or the control's fallback for an entry just added."""
        self.row.load(self.control.fallback if value is None else value)

    def block(self) -> Any:
        """The value shown."""
        return self.row.value()

    def mark_refused(self, reasons: Mapping[str, str]) -> None:
        """Mark the row when the entry as a whole is refused.

        Parameters:
            reasons: The validator's message for the entry, under the key ``''``.
        """
        self.row.show_refusal_mark(reasons.get(''))


class KeyedEntryList(EntryList):
    """The entries of a mapping from names to values: a key and a set of controls per entry.

    The key of an entry is a name from a list the owning panel offers (``choice``), a name
    typed by the operator (``text``), or a whole number (``int``).  No two entries share a
    key: a name that another entry uses is grayed out, and a typed key that repeats another's
    goes back to its earlier value.  The add button adds an entry with the first key that
    no entry uses, and is disabled once none is left.  An entry's value is a typed block,
    or a fixed number of numbers.

    Parameters:
        entry: The typed block of one value, or the control of a value that is a fixed
            number of numbers.
        key_kind: How the key is edited.
        key_range: The smallest and largest whole-number key.
        prefix: The mapping's path in the scene, shown in the tooltips.
    """

    def __init__(
        self,
        entry: type | FieldControl,
        *,
        key_kind: Literal['choice', 'text', 'int'],
        key_range: tuple[int, int],
        prefix: str = '',
    ) -> None:
        """Build the empty list and its add button."""
        self._key_kind = key_kind
        self._key_range = key_range
        self._key_names: list[str] = []
        self._key_editors: list[_KeyEditor] = []
        # The camera's table shown above the entries while the scene leaves the mapping out.
        self._inherited: Mapping[Any, Any] | None = None
        #: Called before an entry is added, to bring the shown table up to date with the
        #: scene, so the first entry never copies the table of an earlier camera.
        self.before_add: Callable[[], None] | None = None
        super().__init__(entry, prefix=prefix)
        #: The camera's table, one line per entry, shown while the scene leaves the
        #: mapping out; hidden otherwise.
        self.inherited_label = QLabel()
        self.inherited_label.setWordWrap(True)
        self.inherited_label.hide()
        layout = self.layout()
        if isinstance(layout, QVBoxLayout):
            layout.insertWidget(0, self.inherited_label)

    def holds(self, value: Any) -> bool:
        """Whether ``value`` is a mapping that the entries can show."""
        return isinstance(value, Mapping)

    def set_key_choices(self, names: Sequence[str]) -> None:
        """Offer the names a key may take, for a ``choice`` or ``text`` key.

        Parameters:
            names: The names, in order.
        """
        self._key_names = list(names)
        self._sync_remove_list()

    def _taken(self, *, besides: _KeyEditor | None = None) -> list[Any]:
        """The keys of the entries, except that of ``besides``."""
        return [editor.key() for editor in self._key_editors if editor is not besides]

    def _next_key(self) -> Any:
        """The first key that no entry uses, or None when none is left."""
        taken = self._taken()
        if self._key_kind == 'int':
            # Zero when the range holds it, as for a magnitude bin, else the nearest limit.
            key = min(max(0, self._key_range[0]), self._key_range[1])
            while key in taken:
                key += 1
            return key if key <= self._key_range[1] else None
        for name in self._key_names:
            if name not in taken:
                return name
        return '' if self._key_kind == 'text' and '' not in taken else None

    def _sync_remove_list(self) -> None:
        """Gray out the names in use, enable the add button while a key is left, and enable
        the list's removal button while the scene carries the list."""
        for editor in self._key_editors:
            editor.offer(self._key_names, self._taken(besides=editor))
        if hasattr(self, 'add_button'):
            self.add_button.setEnabled(self._next_key() is not None)
        super()._sync_remove_list()

    def _retitle(self) -> None:
        """Leave the groups untitled: each entry's key is its title."""

    def _new_controls(self, values: Any) -> Any:
        """The controls of one entry, showing ``values``."""
        if isinstance(self._entry, FieldControl):
            controls = _ValueControls(self._entry)
            controls.load(values)
            return controls
        return super()._new_controls(values)

    def _append_keyed(self, key: Any, values: Any) -> None:
        """Add an entry with ``key``, showing ``values``."""
        editor = _KeyEditor(self._key_kind, self._key_range)
        editor.set_key(int(key) if self._key_kind == 'int' else key)
        editor.changed.connect(lambda: self._on_key_edited(editor))
        self._key_editors.append(editor)
        self._append(values, header=editor)

    def _on_key_edited(self, editor: _KeyEditor) -> None:
        """Take a new key, or restore the old one when another entry uses it."""
        if editor.key() in self._taken(besides=editor):
            editor.revert()
            return
        editor.accept()
        self._sync_remove_list()
        self.edited.emit()

    def load(self, entries: Any) -> None:
        """Show a scene's mapping, replacing the entries shown.

        Parameters:
            entries: The scene's mapping, or None when it is left out of the scene.
        """
        while self._groups:
            self._remove_at(len(self._groups) - 1, renumber=False)
        self._set_inherited(None)
        self._kept_empty = entries is not None
        for key, values in (entries or {}).items():
            self._append_keyed(key, values)
        self._sync_remove_list()

    def show_inherited(self, table: Mapping[Any, Any] | None) -> None:
        """Show the camera's table above the entries while the scene leaves the mapping out.

        The table is shown as text and is not written.  Adding an entry first copies the
        shown table into the entries, so the scene then carries every entry of the camera's
        table with the new one, and each entry can be edited or removed.  A mapping that
        the scene carries is left as it is.

        Parameters:
            table: The camera's table, or None when the camera has none to show, which
                clears a table shown earlier.
        """
        self._set_inherited(None if self.entries() is not None else table)

    def _set_inherited(self, table: Mapping[Any, Any] | None) -> None:
        """Show ``table`` in the label, or hide the label for None."""
        self._inherited = table
        self.inherited_label.setVisible(bool(table))
        self.inherited_label.setText(
            '\n'.join(f'{key}: {value}' for key, value in (table or {}).items())
        )

    def _copy_inherited(self) -> None:
        """Make the table shown from the camera the entries of the scene."""
        table = self._inherited
        if table is not None:
            self.load(table)

    def entries(self) -> dict[Any, Any] | None:  # type: ignore[override]
        """The mapping the entries describe, or None when the scene leaves it out."""
        if not self.entry_controls and not self._kept_empty:
            return None
        return {
            editor.key(): controls.block()
            for editor, controls in zip(self._key_editors, self.entry_controls, strict=True)
        }

    def _remove_at(self, index: int, *, renumber: bool = True) -> None:
        """Remove and delete the entry at ``index``."""
        self._key_editors.pop(index)
        super()._remove_at(index, renumber=renumber)

    def _on_add(self) -> None:
        """Add an entry with the first key that no entry uses, after the shown table."""
        if self.before_add is not None:
            self.before_add()
        self._copy_inherited()
        key = self._next_key()
        if key is None:
            return
        self._append_keyed(key, None)
        self.edited.emit()

    def mark_refused(self, key: str, reasons: Mapping[str, str]) -> None:
        """Mark each entry and row of the mapping that the validator refuses.

        Parameters:
            key: The mapping's key in its block.
            reasons: The validator's messages, by key path relative to the block.
        """
        for editor, group, controls in zip(
            self._key_editors, self._groups, self.entry_controls, strict=True
        ):
            entry = f'{key}.{editor.key()}'
            reason = reasons.get(entry)
            group.setStyleSheet('' if reason is None else 'QGroupBox { color: #c62828; }')
            group.setToolTip('' if reason is None else f'{REFUSAL_PREFIX}{reason}')
            if isinstance(controls, BlockControls):
                controls.mark_refused(inner_reasons(dict(reasons), entry))
            else:
                controls.mark_refused({} if reason is None else {'': reason})
