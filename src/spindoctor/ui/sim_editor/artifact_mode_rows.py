"""Registry-driven artifact-mode rows for the simulated-image editor.

The Artifacts tab does not hand-code a section per artifact mode: it generates
one :class:`ModeRow` from each :class:`~spindoctor.sim.artifact_modes.params.ArtifactMode`
in the registry, and each row builds its own widgets from the mode's
:class:`~spindoctor.sim.artifact_modes.params.ModeParam` specs.  A registered
mode therefore acquires an editor row with no GUI change: the row's enable
checkbox maps to the mode key's presence, the activation-key spin
(``expected_events``, ``expected_events_per_sec``, ``probability``, or
``pixel_fraction``, whichever the registry assigns) and one widget per parameter map
to that mode's map keys, and each parameter's type picks the widget (a spin, a
checkbox, a choice combo, or a group of spins for a list: integers for a
rect or window, and numbers for a percentile table, fractions where its values are
shares).

The fixed ``count`` that ``dead_pixels`` and ``dead_columns`` take in place of
``expected_events`` carries a "set" box, like a list parameter, so a count of 0
is authorable and an unset count stays absent.  The two keys are mutually
exclusive in a scene, and the row keeps them so: setting the count removes
``expected_events``, and editing ``expected_events`` removes the count, so the
editor never authors a map the validator refuses.

The row never touches ``sim_params`` itself: every edit calls back into the
controller (the Artifacts-tab mixin), which owns the artifacts block and the
absent-key discipline -- an unchecked mode leaves its key absent, an enabled mode
starts as an empty map, and each parameter key appears only once its widget is
edited.  Availability filtering is per row.  If the scene's instrument doesn't
offer a mode, the mode's row is disabled, and its tooltip gives the instrument's
reason.  If the scene's detector chain can't render a mode, the row is disabled,
and its tooltip says why.  If the scene already includes a mode that its camera or
detector can't render, the row stays enabled so the author can turn the mode off.
Once the mode is off, the row is disabled.
"""

from __future__ import annotations

from typing import Any, Protocol

from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QSpinBox,
    QWidget,
)

from spindoctor.schema import Bool, NonNeg, NonNegInt, Positive, PositiveInt, Unit
from spindoctor.sim.artifact_modes.params import (
    AT_LEAST_ONE,
    PIXEL_FRACTION,
    ArtifactMode,
    ModeParam,
)
from spindoctor.sim.instruments.resolvers import (
    instrument_default_modes,
    mode_available,
    mode_unavailable_message,
    resolve_mode_with_catalog,
)

# Generous numeric bounds: artifact parameters span pixel counts, electron
# amplitudes, and unit fractions, so the spins are not the validation surface
# (the scene validator is); they only need to not clip a legitimate value.
_NUMBER_MIN = -1.0e6
_NUMBER_MAX = 1.0e6
_INT_MAX = 1_000_000
_NUMBER_DECIMALS = 4
# A hot-pixel fraction is a small density (1.6e-5 on the calibrated Cassini
# cameras, 2.75e-4 in the Titan truth scenes), so its spin keeps six decimals.
_PIXEL_FRACTION_DECIMALS = 6
# The arrows of a [0, 1] fraction step by a hundredth, not Qt's default of 1.
_FRACTION_STEP = 0.01


class ArtifactModeController(Protocol):
    """The seam a :class:`ModeRow` writes through (the Artifacts-tab mixin)."""

    _syncing: bool

    def _mode_map(self, mode_name: str) -> dict[str, Any] | None:
        """Return the mode's scene map, or None when the mode key is absent."""

    def _detector_artifacts_on(self) -> bool:
        """Whether the scene turns on the camera's ``detector_artifacts`` group."""

    def _set_mode_enabled(self, mode_name: str, on: bool) -> None:
        """Insert an empty mode map, or remove the mode key entirely."""

    def _set_mode_param(self, mode_name: str, param_name: str, value: Any) -> None:
        """Write one parameter key into an enabled mode's map."""

    def _remove_mode_param(self, mode_name: str, param_name: str) -> None:
        """Remove one parameter key from an enabled mode's map."""


class ModeRow:
    """A checkable group of widgets editing one artifact mode's scene map.

    The group's checked state is the mode key's presence; the widgets inside it
    edit the mode's parameters.  Building the row wires every widget's change
    signal to the controller, so an edit writes straight through the absent-key
    discipline the controller enforces.
    """

    def __init__(self, mode: ArtifactMode, controller: ArtifactModeController) -> None:
        """Build the row's widgets from the mode's parameter specs.

        Parameters:
            mode: The registered artifact mode this row edits.
            controller: The Artifacts-tab mixin the row writes through.
        """
        self.mode = mode
        self._controller = controller
        self._scalar_widgets: dict[str, QWidget] = {}
        self._enum_choices: dict[str, tuple[Any, ...]] = {}
        self._list_checks: dict[str, QCheckBox] = {}
        self._list_spins: dict[str, list[QSpinBox | QDoubleSpinBox]] = {}
        self._count_check: QCheckBox | None = None
        self._count_spin: QSpinBox | None = None
        self._unavailable_reason: str | None = None
        self._instrument: str | None = None

        self.group = QGroupBox(f'{mode.name}  ({mode.stage})')
        self.group.setCheckable(True)
        form = QFormLayout(self.group)
        for param in mode.params:
            self._add_param_row(form, param)

        self._sync_widgets(self._controller._mode_map(mode.name))
        # Connect after the initial sync so building the row never writes.
        self.group.toggled.connect(self._on_group_toggled)
        self._connect_param_signals()

    # ---- Row construction ----

    def _add_param_row(self, form: QFormLayout, param: ModeParam) -> None:
        """Add one labeled parameter widget to the row's form."""
        if param.length is not None:
            form.addRow(f'{param.name}:', self._build_list_widget(param))
            return
        if param.name == self.mode.count_alternative:
            form.addRow(f'{param.name}:', self._build_count_widget(param))
            return
        widget = self._build_scalar_widget(param)
        if param.name == self.mode.activation:
            widget.setToolTip(f'{param.name}: {self.mode.activation_semantics}')
        self._scalar_widgets[param.name] = widget
        form.addRow(f'{param.name}:', widget)

    def _build_count_widget(self, param: ModeParam) -> QWidget:
        """Build the "set" box and spin for the fixed-count alternative.

        The count key stays absent until the box is checked, and a checked box
        writes the spin's value, 0 included.
        """
        container = QWidget()
        layout = QHBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        check = QCheckBox('set')
        spin = QSpinBox()
        spin.setRange(0, _INT_MAX)
        tip = (
            f'a fixed event count in place of {self.mode.activation!r}; setting one '
            'removes the other'
        )
        check.setToolTip(tip)
        spin.setToolTip(tip)
        layout.addWidget(check)
        layout.addWidget(spin)
        self._count_check = check
        self._count_spin = spin
        self._scalar_widgets[param.name] = spin
        return container

    def _build_scalar_widget(self, param: ModeParam) -> QWidget:
        """Build the single widget for a scalar (non-list) parameter, by its type.

        Raises:
            TypeError: If the parameter's type has no widget.
        """
        if param.annotation is Bool:
            return QCheckBox()
        choices = param.choices
        if choices is not None:
            combo = QComboBox()
            self._enum_choices[param.name] = choices
            combo.addItems([str(choice) for choice in choices])
            return combo
        if param.annotation is NonNeg or param.annotation is Unit:
            spin = QDoubleSpinBox()
            spin.setDecimals(
                _PIXEL_FRACTION_DECIMALS if param.name == PIXEL_FRACTION else _NUMBER_DECIMALS
            )
            spin.setRange(0.0, 1.0 if param.annotation is Unit else _NUMBER_MAX)
            if param.annotation is Unit:
                spin.setSingleStep(_FRACTION_STEP)
            return spin
        if param.annotation is AT_LEAST_ONE:
            spin = QDoubleSpinBox()
            spin.setDecimals(_NUMBER_DECIMALS)
            spin.setRange(1.0, _NUMBER_MAX)
            return spin
        if param.annotation is PositiveInt or param.annotation is NonNegInt:
            spin_int = QSpinBox()
            spin_int.setRange(1 if param.annotation is PositiveInt else 0, _INT_MAX)
            return spin_int
        raise TypeError(f'{self.mode.name}.{param.name}: no editor widget for {param.annotation!r}')

    def _build_list_widget(self, param: ModeParam) -> QWidget:
        """Build a checkable group of spins for a list param.

        A list of integers (a rect, a window position, or an offset) gets integer
        spins; a percentile table gets number spins, over [0, 1] where its values are
        shares and above 0 where they are sizes.
        The list key stays absent until the small enable box is checked, so the row
        keeps the absent-key discipline for its list parameters too.
        """
        container = QWidget()
        layout = QHBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        check = QCheckBox('set')
        layout.addWidget(check)
        spins: list[QSpinBox | QDoubleSpinBox] = []
        for _ in range(param.length or 0):
            spin: QSpinBox | QDoubleSpinBox
            if param.item_annotation is Unit:
                spin = QDoubleSpinBox()
                spin.setDecimals(_PIXEL_FRACTION_DECIMALS)
                spin.setRange(0.0, 1.0)
                spin.setSingleStep(_FRACTION_STEP)
            elif param.item_annotation is Positive:
                spin = QDoubleSpinBox()
                spin.setDecimals(_NUMBER_DECIMALS)
                spin.setRange(10.0**-_NUMBER_DECIMALS, _NUMBER_MAX)
            else:
                spin = QSpinBox()
                # The validator accepts any integers in a list parameter (a ghost
                # offset such as residual_image.offset_px is legitimately negative),
                # so the spins must not clip below zero.
                spin.setRange(int(_NUMBER_MIN), _INT_MAX)
            layout.addWidget(spin)
            spins.append(spin)
        self._list_checks[param.name] = check
        self._list_spins[param.name] = spins
        return container

    # ---- Signal wiring ----

    def _connect_param_signals(self) -> None:
        """Connect every parameter widget's change signal to the controller."""
        count_key = self.mode.count_alternative
        if self._count_check is not None:
            self._count_check.toggled.connect(self._on_count_toggled)
        for name, widget in self._scalar_widgets.items():
            if name == count_key and isinstance(widget, QSpinBox):
                widget.valueChanged.connect(self._on_count_edited)
            elif isinstance(widget, QCheckBox):
                widget.toggled.connect(lambda checked, n=name: self._write_scalar(n, checked))
            elif isinstance(widget, QComboBox):
                widget.currentTextChanged.connect(lambda text, n=name: self._write_enum(n, text))
            elif isinstance(widget, QDoubleSpinBox):
                widget.valueChanged.connect(
                    lambda value, n=name: self._write_scalar(n, float(value))
                )
            elif isinstance(widget, QSpinBox):
                widget.valueChanged.connect(lambda value, n=name: self._write_scalar(n, int(value)))
        for name, check in self._list_checks.items():
            check.toggled.connect(lambda on, n=name: self._on_list_toggled(n, on))
        for name, spins in self._list_spins.items():
            for spin in spins:
                spin.valueChanged.connect(lambda _value, n=name: self._write_list(n))

    def _write_scalar(self, name: str, value: Any) -> None:
        """Write a scalar parameter through the controller.

        Writing the activation key of a mode with a fixed-count alternative
        removes the count and clears its "set" box (the keys are exclusive).
        """
        self._controller._set_mode_param(self.mode.name, name, value)
        count_key = self.mode.count_alternative
        if name == self.mode.activation and count_key is not None and self._count_check is not None:
            self._controller._remove_mode_param(self.mode.name, count_key)
            self._count_check.blockSignals(True)
            self._count_check.setChecked(False)
            self._count_check.blockSignals(False)

    def _on_count_edited(self, _value: int) -> None:
        """Editing the count spin sets the count (checking its box if needed)."""
        if self._count_check is None:
            return
        if self._count_check.isChecked():
            self._write_count()
        else:
            self._count_check.setChecked(True)  # its toggled handler writes the count

    def _on_count_toggled(self, on: bool) -> None:
        """Write or remove the fixed count when its "set" box toggles."""
        count_key = self.mode.count_alternative
        if count_key is None:
            return
        if on:
            self._write_count()
        else:
            self._controller._remove_mode_param(self.mode.name, count_key)

    def _write_count(self) -> None:
        """Write the count and remove the activation key it replaces.

        The activation spin returns to its default display, since the key it
        shows is no longer in the map.
        """
        count_key = self.mode.count_alternative
        if count_key is None or self._count_spin is None:
            return
        self._controller._set_mode_param(self.mode.name, count_key, int(self._count_spin.value()))
        self._controller._remove_mode_param(self.mode.name, self.mode.activation)
        activation_param = self.mode.param_map[self.mode.activation]
        self._sync_scalar(activation_param, {})

    def _write_enum(self, name: str, text: str) -> None:
        """Write an enum parameter, mapping the display text back to its choice."""
        for choice in self._enum_choices.get(name, ()):
            if str(choice) == text:
                self._controller._set_mode_param(self.mode.name, name, choice)
                return

    def _on_list_toggled(self, name: str, on: bool) -> None:
        """Write or remove a list key when its enable box toggles."""
        if on:
            self._write_list(name)
        else:
            self._controller._remove_mode_param(self.mode.name, name)

    def _write_list(self, name: str) -> None:
        """Write a list parameter from its spins, if its box is checked."""
        if not self._list_checks[name].isChecked():
            return
        self._controller._set_mode_param(
            self.mode.name, name, [spin.value() for spin in self._list_spins[name]]
        )

    def _on_group_toggled(self, on: bool) -> None:
        """Insert or remove the mode map when the row's enable box toggles.

        Enabling the row resyncs its widgets, so they show the map it now
        edits rather than values left over from before it was turned off.
        If the mode is unavailable, turning the row off disables it.
        """
        self._controller._set_mode_enabled(self.mode.name, on)
        if on:
            self.sync()
        elif self._unavailable_reason is not None:
            self.group.setEnabled(False)

    # ---- Display sync ----

    def sync(self) -> None:
        """Rebuild the row's widget state from the current scene map."""
        self._sync_widgets(self._controller._mode_map(self.mode.name))

    def _sync_widgets(self, mode_map: dict[str, Any] | None) -> None:
        """Set the row's checked state and widget values from a mode map.

        Signals are blocked, so syncing never writes to the scene.  A key the scene
        leaves unset shows the value the renderer gives it: the camera's value, when
        the camera's detector artifacts turn the mode on or its config has a shape
        default for the key, else the registry default.  A key that has no default at
        all shows 0.
        """
        enabled = mode_map is not None
        self.group.blockSignals(True)
        self.group.setChecked(enabled)
        self.group.blockSignals(False)
        current = mode_map or {}
        for param in self.mode.params:
            if param.length is not None:
                self._sync_list(param, current)
            else:
                self._sync_scalar(param, current)
        count_key = self.mode.count_alternative
        if self._count_check is not None and count_key is not None:
            self._count_check.blockSignals(True)
            self._count_check.setChecked(current.get(count_key) is not None)
            self._count_check.blockSignals(False)

    def _sync_scalar(self, param: ModeParam, current: dict[str, Any]) -> None:
        """Show one scalar parameter's scene value, or its default.

        If the key is absent, the widget shows the value the renderer resolves for it.
        A key that has no default at all shows 0, or the spin box's minimum.
        """
        widget = self._scalar_widgets[param.name]
        value = current.get(param.name)
        if value is None:
            value = resolve_mode_with_catalog(
                self.mode.name,
                {},
                self._instrument,
                detector_artifacts=self._controller._detector_artifacts_on(),
            )[param.name]
        widget.blockSignals(True)
        if isinstance(widget, QCheckBox):
            widget.setChecked(bool(value))
        elif isinstance(widget, QComboBox):
            index = widget.findText(str(value if value is not None else param.default))
            if index >= 0:
                widget.setCurrentIndex(index)
        elif isinstance(widget, QDoubleSpinBox):
            widget.setValue(float(value) if value is not None else 0.0)
        elif isinstance(widget, QSpinBox):
            widget.setValue(int(value) if value is not None else widget.minimum())
        widget.blockSignals(False)

    def _sync_list(self, param: ModeParam, current: dict[str, Any]) -> None:
        """Show one list parameter: check the box iff the key is present.

        If the key is absent, the spins show the list the renderer resolves for it,
        when it resolves one.
        """
        check = self._list_checks[param.name]
        spins = self._list_spins[param.name]
        value = current.get(param.name)
        check.blockSignals(True)
        check.setChecked(value is not None)
        check.blockSignals(False)
        if value is None:
            value = resolve_mode_with_catalog(
                self.mode.name,
                {},
                self._instrument,
                detector_artifacts=self._controller._detector_artifacts_on(),
            )[param.name]
        if isinstance(value, (list, tuple)):
            for spin, entry in zip(spins, value, strict=False):
                spin.blockSignals(True)
                if isinstance(spin, QDoubleSpinBox):
                    spin.setValue(float(entry))
                else:
                    spin.setValue(int(entry))
                spin.blockSignals(False)

    # ---- Availability ----

    def apply_availability(self, instrument: str | None, detector_model: str) -> None:
        """Enable or disable the row for the scene's instrument and detector model.

        If the instrument doesn't offer the mode, the row is disabled, and its
        tooltip gives the instrument's reason.  If the scene's detector chain can't
        render the mode, the row is disabled, and its tooltip says why.  Otherwise
        the row is enabled, and its tooltip gives its activation key's semantics and
        says whether the camera's detector artifacts turn the mode on.
        If the scene already includes an unavailable mode, the mode's row stays
        enabled, with the reason in its tooltip, so the author can turn the mode off.
        The row also shows the instrument's values for the keys the scene leaves unset.

        Parameters:
            instrument: The scene's instrument name.
            detector_model: The detector model the scene renders with.
        """
        self._instrument = instrument
        self.sync()
        if not mode_available(self.mode.name, instrument):
            reason: str | None = mode_unavailable_message(self.mode.name, instrument)
        elif detector_model not in self.mode.detector_models:
            chains = ' and '.join(sorted(self.mode.detector_models))
            reason = (
                f'artifact mode {self.mode.name!r} renders only in the {chains} detector '
                f'chain; the selected {detector_model} detector chain does not render it'
            )
        else:
            reason = None
        self._unavailable_reason = reason
        self.group.setEnabled(reason is None or self.group.isChecked())
        if reason is None:
            tip = f'{self.mode.activation}: {self.mode.activation_semantics}'
            if (
                self._controller._detector_artifacts_on()
                and self.mode.name in instrument_default_modes(instrument)
            ):
                tip += (
                    '\nThe camera detector artifacts turn this mode on. Each key set here '
                    f"replaces the camera's value for that key, and {self.mode.activation} "
                    '0 turns the mode off.'
                )
            self.group.setToolTip(tip)
        else:
            self.group.setToolTip(reason)
