"""The General tab's list of the paths a scene declares equal to their published values.

:class:`TruthDeclarationsPanel` edits the scene's ``published_equals_truth``: it lists each
declared path with a remove button, offers each path the validator compares, and shows
the validator's warning for each undeclared pair.
"""

from collections.abc import Callable, Mapping
from typing import Any

from PyQt6.QtWidgets import (
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.truth_echo import (
    declarable_truth_paths,
    echo_message,
    stale_truth_declarations,
    truth_echoes,
)

__all__ = ['TruthDeclarationsPanel']


class TruthDeclarationsPanel:
    """The scene's ``published_equals_truth`` declarations, each with a remove button.

    The add control offers each truth path whose value the validator compares with a
    published one (:func:`~spindoctor.sim.scene.truth_echo.declarable_truth_paths`) that
    the scene has not declared.  While the published config repeats a truth value that is
    not declared, the panel shows the warning that the validator raises for the pair, with
    a button that declares it.  A declaration that has gone stale is marked, and the
    validator's refusal of it shows in the panel, so the operator can remove it and
    clear the refusal.  Removing one declaration leaves every other declaration as
    loaded.

    Parameters:
        scene: Returns the scene being edited.
        on_edit: Called with the panel after a declaration is added or removed.
    """

    #: The scene key the panel edits.
    key = 'published_equals_truth'

    def __init__(self, scene: Callable[[], dict[str, Any]], on_edit: Callable[[Any], None]) -> None:
        """Build the group, the declaration rows, and the refusal line."""
        self._scene = scene
        self._on_edit = on_edit
        self._paths: list[str] = []
        self._stale: set[str] = set()
        self._shown: tuple[Any, ...] = ()
        # A value that is not a list is the validator's to refuse, and the panel leaves it.
        self._not_a_list = False
        self._group = QGroupBox('Declared equal to published values')
        layout = QVBoxLayout(self._group)
        self._rows = QVBoxLayout()
        layout.addLayout(self._rows)
        # The warnings of the pairs that the published config repeats and the scene has not
        # declared, each with a button that declares it.
        self._warnings = QVBoxLayout()
        layout.addLayout(self._warnings)
        add_row = QHBoxLayout()
        #: The truth paths that the scene can declare and has not.
        self.candidates = QComboBox()
        self.candidates.setToolTip(
            'A truth path whose value the scene compares with its published value. Declare '
            'it when the two are equal on purpose.'
        )
        #: The button that declares the path chosen in :attr:`candidates`.
        self.add_button = QPushButton('Declare equal')
        self.add_button.clicked.connect(self._on_add_clicked)
        add_row.addWidget(self.candidates, stretch=1)
        add_row.addWidget(self.add_button)
        layout.addLayout(add_row)
        #: The lines of a refusal about the declarations, hidden while there are none.
        self.refusal = QLabel()
        self.refusal.setWordWrap(True)
        self.refusal.setStyleSheet('color: #c62828;')
        self.refusal.hide()
        layout.addWidget(self.refusal)
        self._rebuild()

    @property
    def widget(self) -> QWidget:
        """The panel's group box."""
        return self._group

    @property
    def paths(self) -> list[str]:
        """The declared truth paths, in the scene's order."""
        return list(self._paths)

    @property
    def stale_paths(self) -> list[str]:
        """The declared truth paths marked stale, in the scene's order."""
        return [path for path in self._paths if path in self._stale]

    @property
    def warnings(self) -> list[str]:
        """The warning of each undeclared pair that the published config repeats."""
        return [text for _, text in self._echo_warnings()]

    def add(self, path: str) -> None:
        """Declare one truth path equal to its published value and tell the window.

        Parameters:
            path: A truth path from :attr:`candidates`; a path that is declared is ignored.
        """
        if path in self._paths:
            return
        self._paths.append(path)
        self._rebuild()
        self._on_edit(self)

    def _on_add_clicked(self) -> None:
        """Declare the path chosen in the list."""
        if self.candidates.currentText():
            self.add(self.candidates.currentText())

    def _echo_warnings(self) -> list[tuple[str, str]]:
        """The ``(truth path, warning)`` of each repeated value that the scene has not declared.

        A value that cannot be read gives an empty list.
        """
        try:
            echoes = truth_echoes(self._scene())
        except (SimSceneValidationError, TypeError, AttributeError):
            return []
        return [
            (truth, echo_message(truth, published, source='scene'))
            for truth, published in echoes
            if truth not in self._paths
        ]

    def remove(self, path: str) -> None:
        """Remove one declaration and tell the window.

        Parameters:
            path: The declared truth path to remove; every other path stays.
        """
        self._paths.remove(path)
        self._stale.discard(path)
        self._rebuild()
        self._on_edit(self)

    def _rebuild(self) -> None:
        """Show one row for each declared path, marking the stale ones."""
        while self._rows.count():
            item = self._rows.takeAt(0)
            widget = item.widget() if item is not None else None
            if widget is not None:
                widget.deleteLater()
        for path in self._paths:
            row = QWidget()
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            label = QLabel(f'{path} (stale)' if path in self._stale else path)
            if path in self._stale:
                label.setStyleSheet('color: #c62828;')
            row_layout.addWidget(label, stretch=1)
            button = QPushButton('Remove')
            button.setObjectName(f'remove_{path}')
            button.clicked.connect(lambda _checked=False, p=path: self.remove(p))
            row_layout.addWidget(button)
            self._rows.addWidget(row)
        self._rebuild_warnings()
        chosen = self.candidates.currentText()
        self.candidates.clear()
        self.candidates.addItems([p for p in declarable_truth_paths() if p not in self._paths])
        self.candidates.setCurrentText(chosen)
        self.add_button.setEnabled(self.candidates.count() > 0)
        self._shown = self._signature()

    def _signature(self) -> tuple[Any, ...]:
        """What the panel shows: the declared paths, the stale ones, and the warnings."""
        return (tuple(self._paths), frozenset(self._stale), tuple(self._echo_warnings()))

    def _refresh(self) -> None:
        """Redraw the rows and warnings if what they show has changed."""
        if self._signature() != self._shown:
            self._rebuild()

    def _rebuild_warnings(self) -> None:
        """Show the warning of each undeclared repeated value, with a button that declares it."""
        while self._warnings.count():
            item = self._warnings.takeAt(0)
            widget = item.widget() if item is not None else None
            if widget is not None:
                widget.deleteLater()
        for truth, text in self._echo_warnings():
            row = QWidget()
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            label = QLabel(text)
            label.setWordWrap(True)
            label.setStyleSheet('color: #b26a00;')
            row_layout.addWidget(label, stretch=1)
            button = QPushButton('Declare')
            button.setObjectName(f'declare_{truth}')
            button.clicked.connect(lambda _checked=False, p=truth: self.add(p))
            row_layout.addWidget(button)
            self._warnings.addWidget(row)

    def load(self, scene: Mapping[str, Any]) -> None:
        """Show the scene's declarations."""
        value = scene.get(self.key)
        self._not_a_list = value is not None and not isinstance(value, list | tuple)
        self._paths = [str(path) for path in value] if isinstance(value, list | tuple) else []
        self._stale = set()
        self.refusal.hide()
        self._rebuild()

    def save(self, scene: dict[str, Any]) -> None:
        """Write the declarations into the scene, removing the key when none remain."""
        if self._not_a_list:
            return
        if self._paths:
            scene[self.key] = list(self._paths)
        else:
            scene.pop(self.key, None)

    def show_effective(self, scene: Mapping[str, Any]) -> None:
        """Clear the stale marks, since validation accepts the scene, and show its warnings."""
        self._stale = set()
        self._refresh()

    def show_refusal(self, error: SimSceneValidationError | None) -> None:
        """Show each line of a refusal about the declarations, and mark the stale ones.

        Parameters:
            error: Why validation refuses the scene, or None when it accepts it.
        """
        lines: list[str] = []
        stale: set[str] = set()
        if error is not None:
            lines = [
                line.partition(': ')[2] for line in str(error).splitlines() if self.key in line
            ]
            # An unrelated refusal can stop validation before the declarations are checked,
            # so the stale paths are found on their own rather than from the refusal text.
            try:
                stale = set(stale_truth_declarations(self._scene())) & set(self._paths)
            except (SimSceneValidationError, TypeError, AttributeError):
                stale = set()
        self._stale = stale
        self._refresh()
        self.refusal.setText('\n'.join(lines))
        self.refusal.setVisible(bool(lines))
