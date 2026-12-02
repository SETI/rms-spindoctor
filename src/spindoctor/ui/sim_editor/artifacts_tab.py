"""Artifacts tab for the simulated-image editor.

Authors the scene-level ``artifacts`` block: the ``instrument_defaults`` switch,
the ``adversarial`` switch, and one generated row per artifact mode in the registry.
It also holds the ``detector`` and ``noise`` panels
(:mod:`spindoctor.ui.sim_editor.detector`).  ``instrument_defaults`` has one
checkbox per group of the emulated camera's cataloged defaults (optics, noise, cosmic
rays, and detector artifacts); every group checked writes ``true``, and some write
the list of their names.  ``adversarial`` biases each enabled mode's stochastic
placement onto the navigation features.

The mode rows are not hand-coded: each is generated from an
:class:`~spindoctor.sim.artifact_modes.params.ArtifactMode` (see
:mod:`spindoctor.ui.sim_editor.artifact_mode_rows`), so a registered mode gains
an editor row with no change here.  The whole tab keeps one discipline: an
unchecked switch or mode leaves its key absent, an enabled mode starts as an
empty map, and every parameter key appears only once its widget is edited, so keys
the operator never touched track the instrument's detector defaults.  If the scene's
instrument doesn't offer a mode, or the scene's detector chain can't render it, the
mode's row is disabled, and its tooltip says why.  If the scene already includes such
a mode, its row stays enabled until the author turns the mode off.  The rows refresh
when the instrument or the ``detector`` block changes.
"""

from functools import partial
from typing import Any

from PyQt6.QtWidgets import (
    QCheckBox,
    QFormLayout,
    QGroupBox,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from spindoctor.sim.artifact_modes import ARTIFACT_MODES
from spindoctor.sim.instruments.resolvers import resolve_detector_model
from spindoctor.sim.scene.truth_artifacts import (
    INSTRUMENT_DEFAULT_GROUPS,
    instrument_default_groups,
)
from spindoctor.ui.sim_editor.artifact_mode_rows import ModeRow
from spindoctor.ui.sim_editor.base import SimEditorBase

# The label and tooltip of each group of camera defaults ``instrument_defaults`` names.
_DEFAULT_GROUP_WIDGETS: dict[str, tuple[str, str]] = {
    'optics': (
        'Camera optics:',
        "Render with the camera's cataloged PSF kernel and distortion residual.",
    ),
    'noise': (
        'Camera noise:',
        "Render with the camera's shot noise, read noise, dark current, calibration "
        'residuals, and vidicon read noise.',
    ),
    'cosmic_rays': (
        'Camera cosmic rays:',
        "Render with the camera's cosmic-ray rate, readout dwell, deposit, and spread.",
    ),
    'detector_artifacts': (
        'Camera detector artifacts:',
        "Turn on the detector artifact modes the camera's entry lists, such as hot pixels, "
        "banding, and bloom, at the camera's values.",
    ),
}

# The rendering stages the mode rows are grouped under, in tab order.
_STAGE_TITLES: tuple[tuple[str, str], ...] = (
    ('telemetry', 'Telemetry-stage modes'),
    ('detector', 'Detector-stage modes'),
)


class ArtifactsTabMixin(SimEditorBase):
    """Builds and handles the Artifacts tab."""

    def _build_artifacts_tab(self) -> QWidget:
        """Build the scrollable Artifacts tab and return its container widget."""
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.addWidget(self._build_artifacts_switch_group())
        layout.addWidget(self._detector_panel.widget)
        layout.addWidget(self._noise_panel.widget)
        self._mode_rows = {}
        for stage, title in _STAGE_TITLES:
            layout.addWidget(self._build_mode_stage_group(stage, title))
        self._refresh_artifact_mode_availability()
        layout.addStretch()

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(content)
        self._artifacts_tab = scroll
        return scroll

    # ---- Instrument-defaults and adversarial switches ----

    def _build_artifacts_switch_group(self) -> QGroupBox:
        """Build the camera-default groups and the adversarial-placement switch."""
        group = QGroupBox('Artifacts')
        form = QFormLayout(group)
        on = self._instrument_default_groups()
        self._default_group_checks = {}
        for name in INSTRUMENT_DEFAULT_GROUPS:
            label, tip = _DEFAULT_GROUP_WIDGETS[name]
            check = QCheckBox()
            check.setToolTip(tip)
            check.setChecked(name in on)
            form.addRow(label, check)
            check.toggled.connect(partial(self._on_instrument_default_group, name))
            self._default_group_checks[name] = check

        self._adversarial_check = QCheckBox()
        self._adversarial_check.setToolTip(
            "Bias every enabled mode's stochastic placement onto the navigation "
            'features (worst-case placement); uniform when off.'
        )
        self._adversarial_check.setChecked(self._artifacts_switch('adversarial'))
        form.addRow('Adversarial placement:', self._adversarial_check)
        self._adversarial_check.toggled.connect(self._on_adversarial)
        return group

    def _artifacts_switch(self, name: str) -> bool:
        """Whether the scene turns on one of the ``artifacts`` block's on-off switches.

        Parameters:
            name: The switch, ``adversarial``.
        """
        artifacts = self.sim_params.get('artifacts')
        return isinstance(artifacts, dict) and bool(artifacts.get(name, False))

    def _instrument_default_groups(self) -> frozenset[str]:
        """The groups of camera defaults the scene's ``instrument_defaults`` turns on."""
        artifacts = self.sim_params.get('artifacts')
        if not isinstance(artifacts, dict):
            return frozenset()
        return instrument_default_groups(artifacts.get('instrument_defaults'))

    def _detector_artifacts_on(self) -> bool:
        """Whether the scene turns on the camera's ``detector_artifacts`` group."""
        return 'detector_artifacts' in self._instrument_default_groups()

    def _on_instrument_default_group(self, name: str, checked: bool) -> None:
        """Add or remove one group of camera defaults, keeping other keys.

        Every group on writes ``true``, none removes the key, and some writes the list
        in the canonical order.  The mode rows show the values the
        ``detector_artifacts`` group supplies, so they are refreshed.

        Parameters:
            name: The group.
            checked: Whether its checkbox is now checked.
        """
        on = set(self._instrument_default_groups())
        if checked:
            on.add(name)
        else:
            on.discard(name)
        value: bool | list[str] = len(on) == len(INSTRUMENT_DEFAULT_GROUPS) or [
            group for group in INSTRUMENT_DEFAULT_GROUPS if group in on
        ]
        self._set_artifacts_switch('instrument_defaults', value)
        self._refresh_artifact_mode_availability()

    def _on_adversarial(self, checked: bool) -> None:
        """Set or clear the adversarial switch, keeping other keys."""
        self._set_artifacts_switch('adversarial', checked)

    # ---- artifacts-block helpers (the absent-key discipline) ----

    def _artifacts_block(self) -> dict[str, Any]:
        """Return the artifacts block, inserting an empty one if absent."""
        block = self.sim_params.get('artifacts')
        if not isinstance(block, dict):
            block = {}
            self.sim_params['artifacts'] = block
        return block

    def _prune_artifacts(self) -> None:
        """Drop the artifacts block entirely once it holds no keys."""
        block = self.sim_params.get('artifacts')
        if isinstance(block, dict) and not block:
            self.sim_params.pop('artifacts', None)

    def _set_artifacts_switch(self, key: str, value: bool | list[str]) -> None:
        """Write a switch key, or remove it when it is off (unchecked = absent).

        Parameters:
            key: The switch.
            value: True, or a non-empty list of the groups a switch names, to write; False
                or an empty list to remove the key.
        """
        if self._syncing:
            return
        if value:
            self._artifacts_block()[key] = value
        else:
            block = self.sim_params.get('artifacts')
            if isinstance(block, dict):
                block.pop(key, None)
            self._prune_artifacts()
        self._updater.request_update()

    def _mode_map(self, mode_name: str) -> dict[str, Any] | None:
        """Return a mode's scene map, or None when its key is absent."""
        block = self.sim_params.get('artifacts')
        if isinstance(block, dict):
            mode_map = block.get(mode_name)
            if isinstance(mode_map, dict):
                return mode_map
        return None

    def _set_mode_enabled(self, mode_name: str, on: bool) -> None:
        """Insert an empty mode map, or remove the mode key entirely."""
        if self._syncing:
            return
        if on:
            block = self._artifacts_block()
            if not isinstance(block.get(mode_name), dict):
                block[mode_name] = {}
        else:
            existing = self.sim_params.get('artifacts')
            if isinstance(existing, dict):
                existing.pop(mode_name, None)
            self._prune_artifacts()
        self._updater.request_update()

    def _set_mode_param(self, mode_name: str, param_name: str, value: Any) -> None:
        """Write one parameter key into an enabled mode's map."""
        if self._syncing:
            return
        mode_map = self._mode_map(mode_name)
        if mode_map is None:
            return
        mode_map[param_name] = value
        self._updater.request_update()

    def _remove_mode_param(self, mode_name: str, param_name: str) -> None:
        """Remove one parameter key from an enabled mode's map."""
        if self._syncing:
            return
        mode_map = self._mode_map(mode_name)
        if mode_map is None:
            return
        mode_map.pop(param_name, None)
        self._updater.request_update()

    # ---- Mode rows ----

    def _build_mode_stage_group(self, stage: str, title: str) -> QGroupBox:
        """Build the group of generated mode rows for one rendering stage."""
        group = QGroupBox(title)
        layout = QVBoxLayout(group)
        for mode in ARTIFACT_MODES.values():
            if mode.stage != stage:
                continue
            row = ModeRow(mode, self)
            self._mode_rows[mode.name] = row
            layout.addWidget(row.group)
        return group

    def _refresh_artifact_mode_availability(self) -> None:
        """Enable or disable each mode row for the scene's instrument and detector model.

        The detector model is the one the scene renders with: its own
        ``detector.detector_model``, else the camera's default in the scene's
        readout mode, as the detector resolver reads it.  If the scene already
        includes a mode and the mode then becomes unavailable, as on an instrument
        change, the scene keeps it and scene validation reports it.  The mode's row
        stays enabled until the author turns the mode off.
        """
        instrument = self.sim_params.get('instrument')
        detector = self.sim_params.get('detector')
        model = resolve_detector_model(instrument, detector if isinstance(detector, dict) else None)
        for row in self._mode_rows.values():
            row.apply_availability(instrument, model)

    # ---- Scene-load sync ----

    def _sync_artifacts_from_params(self) -> None:
        """Rebuild every Artifacts-tab widget from the current sim_params."""
        self._syncing = True
        try:
            on = self._instrument_default_groups()
            for name, check in self._default_group_checks.items():
                check.setChecked(name in on)
            self._adversarial_check.setChecked(self._artifacts_switch('adversarial'))
            for row in self._mode_rows.values():
                row.sync()
        finally:
            self._syncing = False
        self._refresh_artifact_mode_availability()
