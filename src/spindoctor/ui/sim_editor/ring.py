"""The editor's panels for the ring system: one per feature, and one for the system.

A ring feature's tab holds a :class:`RingFeaturePanel`, which edits one entry of the
scene's ``ring_system.features`` list.  Its controls are generated from the typed feature
(:class:`~spindoctor.sim.scene.truth_ring.RingFeature` and the kind's own member) and
split over sub-panels:

- Feature: the kind, the name, the optical depth, the navigability, the photometry, and
  the radial shape keys of every kind.
- Orbit: the catalog orbit, with its normal modes and its edge wave.
- Errors: the errors planted in the orbit and in the radial shape, and the uncertainty
  declared for the orbit.

A radial shape key that the feature's kind does not take is grayed out, with the kinds
that take it in its tooltip.  A key set by the feature stays set when its kind changes,
and validation's refusal shows in the panel until the operator clears it, so a kind that
requires a key left out of the scene shows the refusal until the operator sets it.

The first feature's tab also holds a page for the system's own keys, a
:class:`RingSystemPanel`: the projection geometry, the range, the scale, the phase
angle, the azimuthal structure, and the moonlets.  A scene with ``spk_error`` needs the
system's range, and the refusal shows on that page until the operator sets it.

An unset row shows the value used by the renderer: the feature's positional name, the
side filled by its kind, and the frame center for the system's center.  A name that
another feature holds is put back when the operator finishes typing it.  Some keys
are bounded by others, as validation requires: the eccentric amplitude stays below the
semimajor axis, the planted orbit error keeps the drawn orbit's semimajor axis
positive and its eccentric amplitude below it, and a spoke's inner radius stays below
its outer radius.
"""

import dataclasses
import re
import typing
from collections.abc import Callable, Collection, Mapping
from typing import Any

from PyQt6.QtWidgets import QLabel, QPushButton, QTabWidget, QVBoxLayout, QWidget

from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.fields import (
    RING_SIDE_DEFAULTS,
    default_body_name,
    default_ring_feature_name,
)
from spindoctor.sim.scene.idealized import ring_km_per_pixel
from spindoctor.sim.scene.idealized_ring import RING_KIND_SHAPE_KEYS, RING_SHAPE_KEYS
from spindoctor.sim.scene.truth import scene_readout
from spindoctor.sim.scene.truth_ring import RingFeature, RingFeatureEntry, RingSystem
from spindoctor.sim.scene.validate import parse_scene
from spindoctor.ui.sim_editor.block_controls import BlockControls
from spindoctor.ui.sim_editor.field_row import FieldRow, refusal_reasons
from spindoctor.ui.sim_editor.scene_panel import BlockPanel, limit_row, scrolled

__all__ = [
    'RING_FEATURE_SUB_PANELS',
    'RingFeaturePanel',
    'RingSystemPanel',
    'ring_feature_effective_values',
    'ring_feature_unavailable',
    'ring_planet_choices',
    'ring_system_effective_values',
    'ring_system_range_info',
    'scene_ring_features',
]

#: Each sub-panel's title and the feature keys whose controls it holds.
RING_FEATURE_SUB_PANELS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        'Feature',
        ('kind', 'name', 'tau', 'navigable', 'albedo', 'phase_g', 'thickness_km', *RING_SHAPE_KEYS),
    ),
    ('Orbit', ('orbit',)),
    ('Errors', ('orbit_error', 'shape_error', 'declared_orbit_sigma')),
    ('Structure', ('structure',)),
)

# The keys of every feature, whatever its kind.
_COMMON_KEYS = frozenset(item.name for item in dataclasses.fields(RingFeature))
# The keys of the ring system that its own panel edits: every key but the features.
_SYSTEM_KEYS = tuple(
    item.name for item in dataclasses.fields(RingSystem) if item.name != 'features'
)
# The feature rows whose limits depend on other rows, and the spoke rows likewise.
_ORBIT_LIMITED = (
    'orbit.a_km',
    'orbit.ae_km',
    'orbit_error.delta_a_km',
    'orbit_error.delta_ae_km',
)
_SPOKES_LIMITED = ('azimuthal.spokes.r_inner_km', 'azimuthal.spokes.r_outer_km')


def _effective_name(entry: Mapping[str, Any], position: int) -> str:
    """A feature's name as validation compares it: only a missing name takes the position.

    Parameters:
        entry: The feature's scene mapping.
        position: The feature's position in the ring system's list.

    Returns:
        The upper-cased name.
    """
    name = entry.get('name')
    return str(default_ring_feature_name(position) if name is None else name).upper()


def _shape_blocks() -> tuple[tuple[type, tuple[str, ...]], ...]:
    """Each radial shape key's typed block: the first kind's member that takes the key.

    Returns:
        The members, each with the shape keys that it is the first to take.
    """
    blocks: list[tuple[type, tuple[str, ...]]] = []
    covered: set[str] = set()
    for member in typing.get_args(typing.get_args(RingFeatureEntry)[0]):
        kind = typing.get_args(typing.get_type_hints(member)['kind'])[0]
        keys = tuple(key for key in RING_KIND_SHAPE_KEYS[kind] if key not in covered)
        covered.update(keys)
        if keys:
            blocks.append((member, keys))
    return tuple(blocks)


def ring_planet_choices(scene: Mapping[str, Any]) -> list[str]:
    """The bodies offered for ``ring_system.planet``: each body's name, as validation reads it.

    Parameters:
        scene: The scene being edited.

    Returns:
        The names, in scene order.
    """
    bodies = scene.get('bodies')
    if not isinstance(bodies, list):
        return []
    return [
        str(body['name']) if 'name' in body else default_body_name(index)
        for index, body in enumerate(bodies)
        if isinstance(body, dict)
    ]


def ring_planet_index(scene: Mapping[str, Any]) -> int | None:
    """The index of the body that ``ring_system.planet`` names, matched as validation matches.

    The ring planet stands at the ring system's center, so a drag of either moves both.

    Parameters:
        scene: The scene being edited.

    Returns:
        The index of the first body of that name, or None when the scene has no ring
        system, its ring system names no planet, or no body has that name.
    """
    ring_system = scene.get('ring_system')
    if not isinstance(ring_system, dict) or not isinstance(ring_system.get('planet'), str):
        return None
    wanted = ring_system['planet'].upper()
    bodies = scene.get('bodies')
    for index, body in enumerate(bodies if isinstance(bodies, list) else ()):
        name = str(body['name']) if 'name' in body else default_body_name(index)
        if name.upper() == wanted:
            return index
    return None


def scene_ring_features(scene: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The scene's ``ring_system.features`` list, or an empty list when it has none.

    Parameters:
        scene: The scene being edited.

    Returns:
        The scene's own list, so an edit of an entry edits the scene.
    """
    ring_system = scene.get('ring_system')
    if not isinstance(ring_system, dict):
        return []
    features = ring_system.get('features')
    return features if isinstance(features, list) else []


def ring_feature_effective_values(scene: Mapping[str, Any], index: int) -> dict[str, Any]:
    """The renderer's value of each key of one ring feature that it can say.

    Parameters:
        scene: A scene mapping.
        index: The feature's position in the scene's ``ring_system.features`` list.

    Returns:
        The values by key; empty when validation refuses the scene.
    """
    try:
        typed = parse_scene(scene)
    except SimSceneValidationError:
        return {}
    features = typed.ring_system.features if typed.ring_system is not None else None
    if features is None or index >= len(features):
        return {}
    feature = features[index]
    values: dict[str, Any] = {'name': feature.name_at(index)}
    if feature.kind in RING_SIDE_DEFAULTS:
        values['side'] = RING_SIDE_DEFAULTS[feature.kind]
    return values


def ring_feature_unavailable(feature: Mapping[str, Any]) -> dict[str, str]:
    """Why a ring feature does not take each radial shape key, given its kind.

    Parameters:
        feature: One entry of a scene's ``ring_system.features`` list, which validation
            may refuse.

    Returns:
        The reasons, keyed by the shape key; empty when the kind is not a known kind.
    """
    kind = feature.get('kind')
    if kind not in RING_KIND_SHAPE_KEYS:
        return {}
    reasons: dict[str, str] = {}
    for key in RING_SHAPE_KEYS:
        if key in RING_KIND_SHAPE_KEYS[kind]:
            continue
        kinds = ', '.join(name for name, keys in RING_KIND_SHAPE_KEYS.items() if key in keys)
        reasons[key] = f'The {kind} kind does not take this key. Kinds that take it: {kinds}.'
    return reasons


def ring_system_effective_values(scene: Mapping[str, Any]) -> dict[str, Any]:
    """The renderer's value of each key of the ring system that it can say.

    The values follow from the frame size alone, so a scene that validation refuses
    for another reason still shows them.

    Parameters:
        scene: A scene mapping.

    Returns:
        The values by key, with the geometry's values under ``geometry``.
    """
    return {'geometry': {'center_v': scene['size_v'] / 2.0, 'center_u': scene['size_u'] / 2.0}}


def ring_system_range_info(scene: Mapping[str, Any]) -> str:
    """The size that the ring system's range gives, in words, for the label beside its range.

    The text gives the km that one ring-plane pixel spans.  When the system has features, it
    also gives the radius of the outermost one in pixels and in km.  The outermost feature is
    the one with the largest semimajor axis, counting a band's outer orbit.

    Parameters:
        scene: A scene mapping.

    Returns:
        The text; empty when validation refuses the scene or the scene lacks a ring system.
    """
    try:
        typed = parse_scene(scene)
    except SimSceneValidationError:
        return ''
    system = typed.ring_system
    if system is None:
        return ''
    km_per_pixel = ring_km_per_pixel(typed, scene_readout(typed))
    text = f'{km_per_pixel:.4g} km per pixel'
    radii_km: list[float] = []
    for feature in system.features or ():
        for orbit in (feature.orbit, getattr(feature, 'outer_orbit', None)):
            if orbit is not None:
                radii_km.append(orbit.a)
    if radii_km:
        outer_km = max(radii_km)
        text += f'; outermost feature at {outer_km / km_per_pixel:.5g} px ({outer_km:.5g} km)'
    return text


def _steps(row: FieldRow) -> int:
    """How many of a number row's smallest increments make one unit."""
    return int(10 ** int(typing.cast(Any, row.editor).decimals()))


def _below(row: FieldRow, bound: float, *, valid: Callable[[float], bool] | None = None) -> float:
    """The largest value a number row can show that lies strictly below ``bound``.

    Parameters:
        row: The number row.
        bound: The value the row must stay below.
        valid: The rule the value must pass, written with validation's own arithmetic, for
            a bound computed by a subtraction whose rounding can land on the grid value.

    Returns:
        The row's largest allowed value.
    """
    steps = _steps(row)
    index = round(bound * steps)
    if index / steps >= bound or (valid is not None and not valid(index / steps)):
        index -= 1
    return index / steps


def _above(row: FieldRow, bound: float, *, valid: Callable[[float], bool] | None = None) -> float:
    """The smallest value a number row can show that lies strictly above ``bound``.

    Parameters:
        row: The number row.
        bound: The value the row must stay above.
        valid: The rule the value must pass, as for :func:`_below`.

    Returns:
        The row's smallest allowed value.
    """
    steps = _steps(row)
    index = round(bound * steps)
    if index / steps <= bound or (valid is not None and not valid(index / steps)):
        index += 1
    return index / steps


def _shown(row: FieldRow) -> float:
    """A number row's value: the scene's exact value when it sets the key, which may be finer
    than the control shows, else the value the control shows (the renderer's)."""
    value = row.value() if row.is_set() else None
    if isinstance(value, (int, float)):
        return float(value)
    return float(typing.cast(Any, row.editor).value())


class RingFeaturePanel:
    """The editor's controls for one entry of the scene's ``ring_system.features`` list.

    Parameters:
        index: The feature's position in the scene's ``ring_system.features`` list.
        scene: Returns the scene being edited.
        on_edit: Called with the panel after each edit of its controls.
        on_delete: Called with the panel when the operator deletes the feature.
        on_message: Called with a sentence for the status bar.
    """

    def __init__(
        self,
        index: int,
        *,
        scene: Callable[[], dict[str, Any]],
        on_edit: Callable[['RingFeaturePanel'], None],
        on_delete: Callable[['RingFeaturePanel'], None],
        on_message: Callable[[str], None],
    ) -> None:
        """Build the sub-panels, the refusal line, and the delete button."""
        self.index = index
        self._scene = scene
        self._on_edit = on_edit
        self._on_message = on_message
        self._widget = QWidget()
        layout = QVBoxLayout(self._widget)
        #: The sub-panels, one page each.  The window adds the ring system's page to the
        #: first feature's panel.
        self.pages = QTabWidget()
        #: Each group of generated controls with the feature keys that it edits.
        self.groups: list[tuple[tuple[str, ...], BlockControls]] = []
        for title, keys in RING_FEATURE_SUB_PANELS:
            page = QWidget()
            page_layout = QVBoxLayout(page)
            common = tuple(key for key in keys if key in _COMMON_KEYS)
            self._add_group(page_layout, RingFeature, common)
            for member, shape_keys in _shape_blocks():
                owned = tuple(key for key in shape_keys if key in keys)
                if owned:
                    self._add_group(page_layout, member, owned)
            page_layout.addStretch(1)
            self.pages.addTab(scrolled(page), title)
        layout.addWidget(self.pages, stretch=1)
        #: The lines of a refusal that concern the feature, hidden while there are none.
        self.refusal = QLabel()
        self.refusal.setWordWrap(True)
        self.refusal.setStyleSheet('color: #c62828;')
        self.refusal.hide()
        layout.addWidget(self.refusal)
        #: Deletes the feature from the scene.
        self.delete_button = QPushButton('Delete ring feature')
        self.delete_button.clicked.connect(lambda: on_delete(self))
        layout.addWidget(self.delete_button)
        self._owned = {key for keys, _ in self.groups for key in keys}
        # The loaded feature's keys that lack a control, kept as loaded.
        self._unowned: dict[str, Any] = {}
        for row in self.rows().values():
            row.before_set = self._refresh

    def _add_group(self, layout: QVBoxLayout, block: type, keys: tuple[str, ...]) -> None:
        """Add the generated controls of ``keys`` of a typed block to a page."""
        controls = BlockControls(block, keys=keys, prefix=f'ring_system.features[{self.index}].')
        controls.edited.connect(self._on_edited)
        self.groups.append((keys, controls))
        layout.addWidget(controls)

    @property
    def widget(self) -> QWidget:
        """The panel's page, which the feature's tab shows."""
        return self._widget

    def rows(self) -> dict[str, FieldRow]:
        """Every row of every sub-panel, keyed by its dotted path within the feature."""
        rows: dict[str, FieldRow] = {}
        for _, controls in self.groups:
            rows.update(controls.all_rows())
        return rows

    def _feature(self, scene: Mapping[str, Any]) -> Mapping[str, Any]:
        """The panel's entry of a scene's features; empty when the scene has none."""
        features = scene_ring_features(scene)
        feature = features[self.index] if self.index < len(features) else None
        return feature if isinstance(feature, Mapping) else {}

    def _load_feature(self, feature: Mapping[str, Any]) -> None:
        """Show a feature's values in the controls."""
        # The orbit limits of the feature shown before must not clip the values loaded now.
        rows = self.rows()
        for path in _ORBIT_LIMITED:
            limit_row(rows[path])
        for keys, controls in self.groups:
            controls.load({key: feature[key] for key in keys if key in feature})
        self._unowned = {key: value for key, value in feature.items() if key not in self._owned}
        self._show_unused()

    def load(self, scene: Mapping[str, Any]) -> None:
        """Show the scene's feature in the controls."""
        self._load_feature(self._feature(scene))

    def block(self) -> dict[str, Any]:
        """The feature described by the controls, with each loaded key that lacks a control."""
        feature = dict(self._unowned)
        for _, controls in self.groups:
            feature.update(controls.block())
        return feature

    def save(self, scene: dict[str, Any]) -> None:
        """Write the feature into the scene's ``ring_system.features`` list."""
        scene_ring_features(scene)[self.index] = self.block()

    def show_effective(self, scene: Mapping[str, Any]) -> None:
        """Show the renderer's value of each unset key."""
        self._show_values(ring_feature_effective_values(scene, self.index))

    def _show_values(self, values: Mapping[str, Any]) -> None:
        """Show the renderer's values in the unset rows."""
        for _, controls in self.groups:
            controls.show_unset(values)
        self._show_unused()

    def show_refusal(self, error: SimSceneValidationError | None) -> None:
        """Show each line of a refusal that refers to the feature."""
        lines: list[str] = []
        if error is not None:
            pattern = rf'\bring_system\.features\[{self.index}\]'
            for line in str(error).splitlines():
                _, _, rest = line.partition(': ')
                if re.search(pattern, rest):
                    lines.append(rest)
        self.refusal.setText('\n'.join(lines))
        self.refusal.setVisible(bool(lines))
        if error is not None:
            for _, controls in self.groups:
                controls.show_refused()
        prefix = f'ring_system.features[{self.index}]'
        reasons = refusal_reasons(error, prefix=prefix)
        for _, controls in self.groups:
            controls.mark_refused(reasons)

    def _refresh(self) -> None:
        """Show the renderer's values for the scene as it stands, if validation accepts it."""
        values = ring_feature_effective_values(self._scene(), self.index)
        if values:
            self._show_values(values)
        else:
            for _, controls in self.groups:
                controls.show_refused()

    def _show_unused(self) -> None:
        """Gray out each shape key that the feature's kind does not take, and bound the
        orbit's keys by each other."""
        reasons = ring_feature_unavailable(self.block())
        for keys, controls in self.groups:
            controls.show_unavailable({key: reasons[key] for key in keys if key in reasons})
        self._tie_orbit()

    def _tie_orbit(self) -> None:
        """Keep the drawn orbit closed, with a positive semimajor axis, as validation
        requires."""
        rows = self.rows()
        a_row, ae_row = rows['orbit.a_km'], rows['orbit.ae_km']
        a, ae = _shown(a_row), _shown(ae_row)
        delta_a_row, delta_ae_row = rows['orbit_error.delta_a_km'], rows['orbit_error.delta_ae_km']
        ae_set = ae if ae_row.is_set() else 0.0
        delta_a = _shown(delta_a_row) if delta_a_row.is_set() else 0.0
        delta_ae = _shown(delta_ae_row) if delta_ae_row.is_set() else 0.0
        # The drawn eccentric amplitude is clamped at zero, and the drawn semimajor axis
        # must exceed it.
        # Each bound is a difference, so each value offered is also checked with the sums
        # validation computes.
        drawn_ae = max(0.0, ae_set + delta_ae)
        limit_row(
            ae_row,
            high=_below(
                ae_row,
                min(a, a + delta_a - delta_ae),
                valid=lambda value: max(0.0, value + delta_ae) < a + delta_a,
            ),
        )
        low_a = drawn_ae - delta_a
        if ae_row.is_set():
            low_a = max(low_a, ae)
        limit_row(a_row, low=_above(a_row, low_a, valid=lambda value: drawn_ae < value + delta_a))
        limit_row(
            delta_a_row,
            low=_above(delta_a_row, drawn_ae - a, valid=lambda value: drawn_ae < a + value),
        )
        limit_row(
            delta_ae_row,
            high=_below(
                delta_ae_row,
                a + delta_a - ae_set,
                valid=lambda value: max(0.0, ae_set + value) < a + delta_a,
            ),
        )

    def _duplicate_name(self, feature: dict[str, Any]) -> str | None:
        """Why ``feature`` would share a name with another feature, or None when it would
        not.

        The names are compared as they stand, whether or not the rest of the scene is
        valid. An unnamed feature takes its positional name, and names are compared
        without regard to case.
        """
        ring_system = self._scene().get('ring_system')
        features = ring_system.get('features') if isinstance(ring_system, dict) else None
        if not isinstance(features, list):
            return None
        names = [
            _effective_name(entry, position)
            for position, entry in enumerate(features)
            if isinstance(entry, dict)
        ]
        if len(names) != len(features):
            return None
        names[self.index] = _effective_name(feature, self.index)
        for position, name in enumerate(names):
            if position != self.index and name == names[self.index]:
                return (
                    f'shares the effective name {name!r} with features[{position}] (names '
                    f'are compared without regard to case, and an unnamed feature takes its '
                    f'positional RING-FEATURE-<n> name); give each feature its own name'
                )
        return None

    def _on_edited(self) -> None:
        """Pass an edit on, putting back a name that another feature holds."""
        old = self._feature(self._scene())
        feature = self.block()
        if feature.get('name') != old.get('name'):
            reason = self._duplicate_name(feature)
            if reason is not None:
                self._load_feature(old)
                self._on_message(f'Name put back: {reason}')
                return
        self._show_unused()
        self._on_edit(self)


class RingSystemPanel(BlockPanel):
    """The editor's controls for the ring system's own keys, every key but the features.

    Parameters:
        scene: Returns the scene being edited.
        on_edit: Called with the panel after each edit of its controls.
    """

    def __init__(
        self,
        *,
        scene: Callable[[], dict[str, Any]],
        on_edit: Callable[[BlockPanel], None],
    ) -> None:
        """Build the panel's group and its generated controls."""
        super().__init__(
            'ring_system',
            RingSystem,
            effective=ring_system_effective_values,
            scene=scene,
            on_edit=on_edit,
            title='Ring system',
            choices={'planet': ring_planet_choices},
        )
        self.controls.edited.connect(self._tie_spokes)
        #: The size that the system's range gives, shown beside the range's row.
        self.range_info = QLabel()
        self.range_info.setToolTip('The size that the range gives at the plate scale of the frame.')
        range_layout = self.controls.rows['range_km'].layout()
        assert range_layout is not None
        range_layout.addWidget(self.range_info)

    def _build_controls(self, block: type, flags: Collection[str]) -> BlockControls:
        """A row or group for every key of the ring system but its features, with the
        planet offered from the scene's bodies."""
        return BlockControls(
            block, keys=_SYSTEM_KEYS, choice_keys=self._choices.keys(), prefix='ring_system.'
        )

    def _concerns(self, path: str) -> bool:
        """Whether a refused key path lies in the ring system outside its features."""
        if path.startswith('ring_system.features'):
            return False
        return path == self.key or path.startswith(f'{self.key}.')

    def load(self, scene: Mapping[str, Any]) -> None:
        """Show the scene's ring system in the controls, with the scene's bodies offered as
        its planet.

        The planet's value is loaded before the bodies are offered, so the offers replace the
        ones shown before and a value outside them stays listed once.
        """
        ring_system = scene.get(self.key)
        ring_system = ring_system if isinstance(ring_system, Mapping) else {}
        # The spokes' limits from the scene shown before must not clip the values loaded now.
        rows = self.controls.all_rows()
        for path in _SPOKES_LIMITED:
            limit_row(rows[path])
        self.controls.load({key: value for key, value in ring_system.items() if key != 'features'})
        self._offer_choices(scene)
        self.controls.show_unset(ring_system_effective_values(scene))
        self._tie_spokes()
        self.range_info.setText(ring_system_range_info(scene))

    def show_effective(self, scene: Mapping[str, Any]) -> None:
        """Show the renderer's value of each unset key, and the size that the range gives."""
        super().show_effective(scene)
        self.range_info.setText(ring_system_range_info(scene))

    def show_refused(self) -> None:
        """Show each unset row as a refused scene leaves it, and clear the range's size."""
        super().show_refused()
        self.range_info.setText('')

    def save(self, scene: dict[str, Any]) -> None:
        """Write the ring system's keys into the scene, keeping its features."""
        ring_system = self.controls.block()
        features = scene_ring_features(scene)
        if features or isinstance(scene.get(self.key, {}).get('features'), list):
            ring_system['features'] = features
        scene[self.key] = ring_system

    def _tie_spokes(self) -> None:
        """Keep the spokes' inner radius below their outer radius, as validation requires."""
        rows = self.controls.all_rows()
        inner, outer = rows['azimuthal.spokes.r_inner_km'], rows['azimuthal.spokes.r_outer_km']
        limit_row(inner, high=_below(inner, _shown(outer)))
        limit_row(outer, low=_above(outer, _shown(inner)))
