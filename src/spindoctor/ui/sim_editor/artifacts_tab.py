"""The ``artifacts`` block's scene panel and the editor's Artifacts tab.

:class:`ArtifactsPanel` edits the scene's ``artifacts`` block: the ``instrument_defaults``
switch, the ``adversarial`` switch, and one
:class:`~spindoctor.ui.sim_editor.artifact_mode_rows.ModePanel` per mode of the
artifact-mode registry, grouped by the stage that renders it.  ``instrument_defaults``
has one check box per group of the emulated camera's cataloged defaults (optics, noise,
cosmic rays, and detector artifacts): every group checked writes ``true``, some write the
list of their names, and with every group unchecked the key is left out.
``adversarial`` places each enabled mode's events on the navigation features.  The panel
writes only what the operator sets: an unchecked switch or mode leaves its key out of the
scene, an enabled mode starts as an empty map, and each parameter key appears once its
row is set.

Each unset parameter shows the value used by the renderer for it
(:func:`artifacts_effective_values`).  A mode that the scene cannot use, given its camera,
its detector chain, or its quantization, is grayed out with the reason
(:func:`artifact_mode_reasons`), and so is the camera's detector-artifacts group when it
would turn on a mode that the scene's detector chain does not render.

:func:`build_artifacts_tab` lays out the tab: the switches, the ``detector`` and
``noise`` panels (:mod:`spindoctor.ui.sim_editor.detector`), and the modes.  The tab
scrolls up and down only, and its groups stretch to the tab's width.
"""

import dataclasses
import functools
import typing
from collections.abc import Callable, Mapping
from typing import Any

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QCheckBox,
    QFormLayout,
    QGroupBox,
    QLabel,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from spindoctor.sim.artifact_modes import ARTIFACT_MODES, FrameFacts, unset_render_values
from spindoctor.sim.artifact_modes.params import mode_scene_map
from spindoctor.sim.instruments.resolvers import (
    cataloged_binnings,
    instrument_default_modes,
    mode_available,
    mode_unavailable_message,
    resolve_detector_defaults,
    resolve_detector_model,
    resolve_mode_with_catalog,
)
from spindoctor.sim.render.settings import resolve_render_settings
from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.rules_detector import EIGHT_BIT_QUANTIZATIONS
from spindoctor.sim.scene.truth_artifacts import (
    INSTRUMENT_DEFAULT_GROUPS,
    Artifacts,
    artifacts_mode_maps,
    instrument_default_groups,
)
from spindoctor.sim.scene.validate import validate_scene
from spindoctor.ui.sim_editor.artifact_mode_rows import ModePanel
from spindoctor.ui.sim_editor.field_control import field_control
from spindoctor.ui.sim_editor.field_row import FieldRow
from spindoctor.ui.sim_editor.scene_panel import BlockPanel

__all__ = [
    'ArtifactsPanel',
    'artifact_mode_reasons',
    'artifacts_effective_values',
    'build_artifacts_tab',
]

# The label and tooltip of each group of camera defaults named by ``instrument_defaults``.
_DEFAULT_GROUP_WIDGETS: dict[str, tuple[str, str]] = {
    'optics': (
        'Camera optics:',
        "Check this box to render with the camera's own PSF kernel and distortion residual.",
    ),
    'noise': (
        'Camera noise:',
        "Check this box to render with the camera's own shot noise, read noise, dark "
        'current, calibration residuals, and vidicon read noise.',
    ),
    'cosmic_rays': (
        'Camera cosmic rays:',
        "Check this box to render with the camera's own cosmic-ray rate, readout dwell, "
        'deposit, and spread.',
    ),
    'detector_artifacts': (
        'Camera detector artifacts:',
        'Check this box to turn on the detector artifact modes that the camera lists, such '
        "as hot pixels, banding, and bloom. Each mode uses the camera's values.",
    ),
}

# The rendering stages that the mode groups sit under, in tab order.
_STAGE_TITLES: tuple[tuple[str, str], ...] = (
    ('telemetry', 'Telemetry-stage modes'),
    ('detector', 'Detector-stage modes'),
)


def artifacts_effective_values(scene: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """The value used by the renderer for each parameter of each artifact mode.

    A parameter set by the scene keeps its value.  Any other takes the camera's value or
    the registry default, as the renderer resolves it, and a parameter left unset by both
    takes the value computed by the renderer
    (:func:`~spindoctor.sim.artifact_modes.unset_render_values`).  A detector-stage mode
    reads the camera's map for it under the ``detector_artifacts`` group, and a
    telemetry-stage mode reads only the camera's shape defaults, as the renderer does.

    Parameters:
        scene: A scene mapping.

    Returns:
        Each mode's parameter values, keyed by mode name; empty when validation refuses
        the scene.
    """
    try:
        typed = validate_scene(dict(scene))
    except SimSceneValidationError:
        return {}
    settings = resolve_render_settings(typed, preview=True)
    detector = settings.detector
    frame = FrameFacts(
        size_v=int(typed.size_v),
        size_u=int(typed.size_u),
        binning=int(detector.binning),
        full_well_e=float(detector.full_well_e),
    )
    artifacts = typed.artifacts
    sets = artifacts_mode_maps(artifacts) if artifacts is not None else {}
    groups = instrument_default_groups(getattr(artifacts, 'instrument_defaults', None))
    camera_modes = 'detector_artifacts' in groups
    values: dict[str, dict[str, Any]] = {}
    for name, mode in ARTIFACT_MODES.items():
        cfg = resolve_mode_with_catalog(
            name,
            mode_scene_map(sets[name]) if name in sets else {},
            settings.instrument,
            detector_artifacts=camera_modes and mode.stage == 'detector',
        )
        values[name] = unset_render_values(name, cfg, frame)
    return values


def _unused_mode_keys(scene: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    """The mode keys that the scene's frame ignores, each with the reason, by mode name.

    A frame read out unbinned ignores ``downlink_gaps.summed_size_percentiles``.
    """
    detector = scene.get('detector')
    binning = detector.get('binning') if isinstance(detector, Mapping) else None
    if binning not in (None, 1):
        return {}
    return {
        'downlink_gaps': {
            'summed_size_percentiles': 'Only a binned frame reads this key, and this '
            'scene reads out at binning 1.'
        }
    }


def artifact_mode_reasons(scene: Mapping[str, Any]) -> dict[str, str]:
    """Why the scene cannot use each artifact mode that it cannot use.

    A mode cannot be used when the scene's camera does not offer it, when the scene's
    detector chain does not render it, or, for ``compression_truncated_lines``, when the
    scene quantizes to 8-bit words.  The scene need not pass validation, and a scene whose
    camera or readout mode is not cataloged gives an empty mapping.  A quantization that is
    not a string leaves out only the 8-bit test.

    Parameters:
        scene: A scene mapping.

    Returns:
        The reason for each such mode, keyed by mode name.
    """
    instrument = scene.get('instrument')
    detector = scene.get('detector')
    block = detector if isinstance(detector, Mapping) else {}
    try:
        model = resolve_detector_model(instrument, block)
        binning = block.get('binning')
        if binning is not None and binning not in cataloged_binnings(instrument):
            return {}
        defaults = resolve_detector_defaults(instrument, 1 if binning is None else binning)
    except (ValueError, TypeError, KeyError):
        return {}
    quantization = block.get('quantization') or defaults.quantization
    reasons: dict[str, str] = {}
    for name, mode in ARTIFACT_MODES.items():
        if not mode_available(name, instrument):
            reasons[name] = mode_unavailable_message(name, instrument)
        elif model not in mode.detector_models:
            chains = ' and '.join(sorted(mode.detector_models))
            reasons[name] = (
                f'Only the {chains} detector model renders this mode. '
                f'This scene uses the {model} detector model.'
            )
        elif (
            name == 'compression_truncated_lines'
            and isinstance(quantization, str)
            and quantization in EIGHT_BIT_QUANTIZATIONS
        ):
            reasons[name] = (
                'This mode models a compressor measured on 12-bit frames. '
                f'This scene quantizes with {quantization}. That quantization downlinks 8-bit '
                'words.'
            )
    return reasons


def _camera_modes(scene: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """The detector artifact modes listed by the scene's camera, empty for a camera that
    is unknown or not a string."""
    try:
        return instrument_default_modes(scene.get('instrument'))
    except (ValueError, TypeError):
        return {}


def _instrument_default_value(value: Any) -> frozenset[str]:
    """The groups named by a loaded ``instrument_defaults`` value, or an empty set for a
    value of another type, which validation reports."""
    if value is None or isinstance(value, bool):
        return instrument_default_groups(value)
    if isinstance(value, (list, tuple)) and all(isinstance(name, str) for name in value):
        return instrument_default_groups(value)
    return frozenset()


class ArtifactsPanel:
    """The scene panel of the ``artifacts`` block.

    Parameters:
        scene: Returns the scene being edited.
        on_edit: Called with the panel after each edit of its controls.
    """

    key = 'artifacts'

    def __init__(
        self,
        *,
        scene: Callable[[], dict[str, Any]],
        on_edit: Callable[['ArtifactsPanel'], None],
    ) -> None:
        """Build the switches, one mode panel per registered mode, and the refusal line."""
        self._scene = scene
        self._on_edit = on_edit
        #: The group of the two switches, which the tab places above the detector panel.
        self.switches = QGroupBox('Artifacts')
        form = QFormLayout(self.switches)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        #: The check box of each group of camera defaults.
        self.default_group_checks: dict[str, QCheckBox] = {}
        for name in INSTRUMENT_DEFAULT_GROUPS:
            label, tip = _DEFAULT_GROUP_WIDGETS[name]
            check = QCheckBox()
            check.setToolTip(tip)
            check.toggled.connect(self._on_default_group)
            form.addRow(label, check)
            self.default_group_checks[name] = check
        # The instrument_defaults value loaded from the scene, kept exactly until the
        # operator edits a group.
        self._loaded_defaults: Any = None
        hints = typing.get_type_hints(typing.cast(type, Artifacts), include_extras=True)
        item = {field.name: field for field in dataclasses.fields(typing.cast(Any, Artifacts))}
        control = field_control(item['adversarial'], hints['adversarial'])
        assert control is not None
        #: The ``adversarial`` switch, written true or left out.
        self.adversarial = FieldRow(dataclasses.replace(control, kind='flag'))
        self.adversarial.edited.connect(self._on_adversarial_edit)
        form.addRow(self.adversarial.label, self.adversarial)

        #: The panel of each mode, keyed by mode name.
        self.modes: dict[str, ModePanel] = {}
        self._widget = QWidget()
        layout = QVBoxLayout(self._widget)
        layout.setContentsMargins(0, 0, 0, 0)
        #: The lines of a refusal that concern the block, hidden while there are none.
        self.refusal = QLabel()
        self.refusal.setWordWrap(True)
        self.refusal.setStyleSheet('color: #c62828;')
        self.refusal.hide()
        layout.addWidget(self.refusal)
        for stage, title in _STAGE_TITLES:
            group = QGroupBox(title)
            stage_layout = QVBoxLayout(group)
            for mode in ARTIFACT_MODES.values():
                if mode.stage != stage:
                    continue
                panel = ModePanel(mode, on_edit=functools.partial(self._on_mode_edit, mode.name))
                for row in panel.controls.all_rows().values():
                    row.before_set = self._refresh
                stage_layout.addWidget(panel.group)
                self.modes[mode.name] = panel
            layout.addWidget(group)
        # The loaded block's keys that the panel does not edit, kept as loaded, and the
        # order of the loaded keys, which a save keeps.
        self._unowned: dict[str, Any] = {}
        self._loaded_order: list[str] = []
        # Whether the scene loaded an explicit empty block, which a save keeps until the
        # operator edits the block.
        self._loaded_empty = False

    @property
    def widget(self) -> QWidget:
        """The mode groups and the refusal line, which the tab places below the noise panel."""
        return self._widget

    def _notify(self) -> None:
        """Pass an edit of the block on, after which a save stops keeping a loaded empty block."""
        self._loaded_empty = False
        self._on_edit(self)

    def _on_adversarial_edit(self) -> None:
        """Drop the loaded false once the operator edits the switch."""
        self._unowned.pop('adversarial', None)
        self._notify()

    def _on_mode_edit(self, name: str) -> None:
        """Drop the value loaded for a mode that is not a map once the operator edits the mode."""
        self._unowned.pop(name, None)
        self._notify()

    def _groups_on(self) -> frozenset[str]:
        """The groups of camera defaults whose check boxes are checked."""
        checks = self.default_group_checks
        return frozenset(name for name, check in checks.items() if check.isChecked())

    def _on_default_group(self, _checked: bool) -> None:
        """Replace the loaded ``instrument_defaults`` value with the checked groups."""
        self._loaded_defaults = None
        self._notify()

    def _refresh(self) -> None:
        """Show the renderer's values for the scene as it is now, if validation accepts it."""
        scene = self._scene()
        try:
            validate_scene(scene)
        except SimSceneValidationError:
            self.show_refused()
            return
        self.show_effective(scene)

    def show_refused(self) -> None:
        """Show each unset parameter as a refused scene leaves it."""
        for panel in self.modes.values():
            panel.show_refused()

    def load(self, scene: Mapping[str, Any]) -> None:
        """Show the scene's ``artifacts`` block in the controls."""
        raw = scene.get(self.key)
        block: Mapping[str, Any] = raw if isinstance(raw, Mapping) else {}
        self._loaded_order = list(block)
        self._loaded_empty = isinstance(raw, Mapping) and not raw
        self._loaded_defaults = block.get('instrument_defaults')
        on = _instrument_default_value(self._loaded_defaults)
        for name, check in self.default_group_checks.items():
            check.blockSignals(True)
            check.setChecked(name in on)
            check.blockSignals(False)
        # A loaded false stays in the unowned keys and shows as off until the operator
        # edits the switch.
        adversarial = block.get('adversarial')
        self.adversarial.load(None if adversarial is False else adversarial)
        owned = {'instrument_defaults'}
        if adversarial is not False:
            owned.add('adversarial')
        for name, panel in self.modes.items():
            values = block.get(name)
            if isinstance(values, Mapping):
                panel.load(values)
                owned.add(name)
            else:
                panel.load(None)
        self._unowned = {key: value for key, value in block.items() if key not in owned}
        self.show_availability(scene)

    def save(self, scene: dict[str, Any]) -> None:
        """Write the block into the scene, or remove it when it is empty.

        The keys keep the order in which the scene loaded them, and a new key follows.
        """
        block = dict(self._unowned)
        defaults: Any = self._loaded_defaults
        if defaults is None:
            on = self._groups_on()
            if len(on) == len(INSTRUMENT_DEFAULT_GROUPS):
                defaults = True
            elif on:
                defaults = [name for name in INSTRUMENT_DEFAULT_GROUPS if name in on]
        if defaults is not None:
            block['instrument_defaults'] = defaults
        adversarial = self.adversarial.value()
        if adversarial is not None:
            block['adversarial'] = adversarial
        for name, panel in self.modes.items():
            values = panel.block()
            if values is not None:
                block[name] = values
        ordered = {key: block[key] for key in self._loaded_order if key in block}
        ordered.update(block)
        if ordered or self._loaded_empty:
            scene[self.key] = ordered
        else:
            scene.pop(self.key, None)

    def show_effective(self, scene: Mapping[str, Any]) -> None:
        """Show the renderer's value of each unset parameter, and which modes and keys the
        scene cannot use."""
        values = artifacts_effective_values(scene)
        for name, panel in self.modes.items():
            panel.show_unset(values.get(name, {}))
        self.show_availability(scene)

    def show_availability(self, scene: Mapping[str, Any]) -> None:
        """Gray out each mode that the scene cannot use, and the detector-artifacts group
        when it turns on such a mode.

        The scene need not pass validation, so a camera or binning change grays the modes
        and the keys at once.

        Parameters:
            scene: A scene mapping.
        """
        reasons = artifact_mode_reasons(scene)
        keys = _unused_mode_keys(scene)
        camera_modes = _camera_modes(scene)
        group_on = 'detector_artifacts' in self._groups_on()
        for name, panel in self.modes.items():
            panel.show_availability(
                reasons.get(name),
                camera_default=group_on and name in camera_modes,
                keys=keys.get(name, {}),
            )
        blocked = sorted(name for name in camera_modes if name in reasons)
        check = self.default_group_checks['detector_artifacts']
        tip = _DEFAULT_GROUP_WIDGETS['detector_artifacts'][1]
        if blocked:
            tip = (
                'The camera lists detector artifact modes that this scene cannot use: '
                f'{", ".join(blocked)}.\n\n{tip}'
            )
        check.setToolTip(tip)
        check.setEnabled(not blocked or check.isChecked())

    def show_refusal(self, error: SimSceneValidationError | None) -> None:
        """Show each line of a refusal about the ``artifacts`` block or an artifact mode.

        The modes follow the scene's camera and detector chain even while the scene is
        refused, so a camera change grays the modes that the new camera cannot use.
        """
        lines: list[str] = []
        if error is not None:
            scene = self._scene()
            self.show_availability(scene)
            self.show_refused()
            for line in str(error).splitlines():
                _, _, rest = line.partition(': ')
                about_block = rest.partition(':')[0] == self.key or rest.startswith('artifacts ')
                if about_block or 'artifacts.' in rest or 'artifact mode' in rest:
                    lines.append(rest)
        self.refusal.setText('\n'.join(lines))
        self.refusal.setVisible(bool(lines))


def build_artifacts_tab(
    artifacts: ArtifactsPanel, detector: BlockPanel, noise: BlockPanel
) -> QScrollArea:
    """Lay out the Artifacts tab: the switches, the detector and noise panels, and the modes.

    The tab scrolls up and down only, so each group stretches to the tab's width and no
    wider.

    Parameters:
        artifacts: The ``artifacts`` panel.
        detector: The ``detector`` panel.
        noise: The ``noise`` panel.

    Returns:
        The tab's scroll area.
    """
    content = QWidget()
    layout = QVBoxLayout(content)
    layout.addWidget(artifacts.switches)
    layout.addWidget(detector.widget)
    layout.addWidget(noise.widget)
    layout.addWidget(artifacts.widget)
    layout.addStretch()
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    scroll.setWidget(content)
    return scroll
