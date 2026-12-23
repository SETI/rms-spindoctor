"""The editor's panel for one body: a page of generated controls per part of the body.

A body's tab holds a :class:`BodyPanel`, which edits one entry of the scene's ``bodies``
list.  Its controls are generated from the typed body
(:class:`~spindoctor.sim.scene.truth_body.Body`) and split over sub-panels:

- Shape: the name, the shape model, the center, the semi-axes, the lighting, the range,
  and the scale.
- Mesh: the keys read by a polyhedral mesh body.
- Surface: the craters, the relief, the roughness, and the scattering law.
- Textures: the albedo texture with its spots, the disc texture with its storms, and the
  transits.
- Atmosphere: the haze, with its symmetry-breaking terms and its clouds.
- Navigator: the body-shape keys given to the navigator, the values of the
  navigator's override, and whether the navigator is told about the body.

An unset row shows the value used by the renderer: the frame center for the center,
the smaller of semi-axes a and b for semi-axis c, the range given by the entry's
position, the published limb roughness of the named body, and, in the navigator's
override, the body's own value.  A key that the body does not use, given its shape
model, its scattering law, or its named haze, is grayed out with the reason in its
tooltip.  A key set by the body stays set when its shape model changes, and validation's
refusal shows in the panel until the operator clears it.

A name that another body holds is put back when the operator finishes typing
it, so a finished edit never leaves two bodies with one name.  The smallest crater
radius cannot be raised to the largest, nor the largest lowered to the smallest.  A
transit added with the add button starts with a shadow of the default radius, since a
transit needs a moon or a shadow.
"""

import copy
import math
import re
import typing
from collections.abc import Callable, Mapping
from typing import Any

from PyQt6.QtWidgets import (
    QDoubleSpinBox,
    QLabel,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from spindoctor.config import DEFAULT_CONFIG
from spindoctor.sim.instruments.resolvers import resolve_filter_combination
from spindoctor.sim.render.bodies.photometry import (
    DiscMeanNotReproducibleError,
    body_law,
    effective_normal_albedo,
)
from spindoctor.sim.render.bodies.render import ellipsoid_body_disc_mean
from spindoctor.sim.render.radiance.compose import place_scene_body
from spindoctor.sim.render.roll import scene_pointing
from spindoctor.sim.render.settings import resolve_render_settings
from spindoctor.sim.scene.declare import scene_key
from spindoctor.sim.scene.errors import SimSceneValidationError, UnmeasuredDiscError
from spindoctor.sim.scene.fields import (
    ELLIPSOID_UNSUPPORTED_KEYS,
    MESH_UNSUPPORTED_KEYS,
    body_albedo_row,
)
from spindoctor.sim.scene.idealized import (
    BODY_SHAPE_KEYS,
    DEFAULT_SHAPE_MODEL,
    IdealizedBody,
    body_km_per_pixel,
    body_range_km,
)
from spindoctor.sim.scene.rules_body import check_body_names_unique, check_body_photometry
from spindoctor.sim.scene.truth import Scene, scene_readout
from spindoctor.sim.scene.truth_atmosphere import HAZE_MODEL_KEYS
from spindoctor.sim.scene.truth_body import (
    DEFAULT_PHOTOMETRIC_LAW,
    DEFAULT_TRANSIT_RADIUS_PX,
    Body,
)
from spindoctor.sim.scene.validate import parse_body, parse_scene
from spindoctor.ui.sim_editor.block_controls import BlockControls
from spindoctor.ui.sim_editor.field_row import REFUSED, FieldRow, refusal_reasons
from spindoctor.ui.sim_editor.scene_panel import scrolled

__all__ = [
    'BODY_SUB_PANELS',
    'BodyPanel',
    'body_effective_values',
    'body_range_info',
    'body_ranges_km',
    'body_unavailable',
]

#: Each sub-panel's title and the body keys whose controls it holds.
BODY_SUB_PANELS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        'Shape',
        (
            'name',
            'shape_model',
            'center_v',
            'center_u',
            'semi_a_px',
            'semi_b_px',
            'semi_c_px',
            'rotation_z',
            'sub_observer_lat_deg',
            'range_km',
            'anti_aliasing',
        ),
    ),
    (
        'Mesh',
        (
            'mesh_lumpiness',
            'mesh_n_lat',
            'mesh_n_lon',
            'mesh_seed',
            'mesh_detail_octaves',
            'pose_euler_deg',
            'shading',
            'pose_scatter',
        ),
    ),
    (
        'Surface',
        (
            'crater_fill',
            'crater_min_radius',
            'crater_max_radius',
            'crater_power_law_exponent',
            'crater_relief_scale',
            'limb_relief_rms',
            'limb_relief_corr_deg',
            'limb_roughness_rms',
            'photometric_law',
            'minnaert_k',
            'normal_albedo',
            'opposition_surge',
        ),
    ),
    ('Textures', ('albedo_texture', 'disc_texture', 'transits')),
    ('Atmosphere', ('atmosphere',)),
    (
        'Navigator',
        (
            'ellipsoid_rms_residual_km',
            'crater_scale_km',
            'albedo_variation',
            'shape_class_hint',
            'nav_override',
            'navigable',
        ),
    ),
)

# The keys read only for a polyhedral mesh body: the mesh's shape and pose, and the keys
# that validation refuses on an ellipsoid.
_MESH_ONLY_KEYS = (
    'mesh_lumpiness',
    'mesh_n_lat',
    'mesh_n_lon',
    'mesh_seed',
    'pose_euler_deg',
    *ELLIPSOID_UNSUPPORTED_KEYS,
)
# The keys read only for an ellipsoid body: the in-plane rotation, which a mesh's pose
# replaces, and the keys that validation refuses on a mesh.
_ELLIPSOID_ONLY_KEYS = ('rotation_z', *MESH_UNSUPPORTED_KEYS)
_MESH_REASON = 'A polyhedral_mesh body does not use this key.'
_ELLIPSOID_REASON = 'An ellipsoid body does not use this key.'
# The keys of the scene's bodies whose controls hold names.
_NAME_PATHS = ('name', 'nav_override.name')


def _rendered_normal_albedo(scene: Scene, index: int) -> float | None:
    """The normal albedo the render uses for a body, from the scene's Sun on the body.

    The body is placed as the render places it: its named haze resolved, its roll and the
    planted offset applied.

    Parameters:
        scene: The typed scene.
        index: The body's position in the scene's ``bodies`` list.

    Returns:
        The body's own normal albedo, or the value the render derives from the albedo table
        for the scene's phase and the body's disc, or None when the render derives it from
        a drawing that the editor cannot reproduce (a mesh body, a small body, a body with limb
        relief, or a body whose canvas follows its position), or when the body's row of the
        albedo table has no measurement at the scene's phase (the render refuses that disc).
    """
    grid = resolve_render_settings(scene, preview=False).grid
    pointing = scene_pointing(scene, grid)
    placed = place_scene_body(scene, index, grid=grid, preview=False, pointing=pointing)
    lit = placed.body

    def disc_mean() -> float:
        if lit.shape_model == 'polyhedral_mesh':
            raise DiscMeanNotReproducibleError('A mesh body is drawn at a pose of its own.')
        return ellipsoid_body_disc_mean(
            lit,
            grid=grid,
            shift_v=pointing.shift_v,
            shift_u=pointing.shift_u,
            interactive=True,
        )

    try:
        return effective_normal_albedo(
            lit,
            phase_angle=math.radians(lit.phase_angle),
            filter_name=lit.filter_name,
            law='lambert' if lit.shape_model == 'polyhedral_mesh' else None,
            disc_mean=disc_mean,
        )
    except (DiscMeanNotReproducibleError, SimSceneValidationError):
        return None


def _photometry_refused(scene: Mapping[str, Any], index: int) -> bool:
    """Whether the scene check refuses one body for lack of measured disc photometry.

    Parameters:
        scene: A scene mapping.
        index: The body's position in the scene's ``bodies`` list.

    Returns:
        True if the check raises an unmeasured-disc refusal for the body.  When another key
        stops the scene from parsing, the check cannot run, so the answer is True for a body
        whose row has Minnaert curves and that states none of its law, exponent, and normal
        albedo, and False otherwise.
    """
    try:
        check_body_photometry(parse_scene(scene), index, source='scene')
    except UnmeasuredDiscError:
        return True
    except (SimSceneValidationError, IndexError):
        return _states_no_photometry_of_a_curved_row(scene, index)
    return False


def _states_no_photometry_of_a_curved_row(scene: Mapping[str, Any], index: int) -> bool:
    """Whether a body's row has Minnaert curves and the body states none of the three keys.

    The answer reads the body's mapping alone, so it holds while the scene does not parse.

    Parameters:
        scene: A scene mapping.
        index: The body's position in the scene's ``bodies`` list.

    Returns:
        True if the body's row has Minnaert curves and the body leaves out its law,
        exponent, and normal albedo.
    """
    bodies = scene.get('bodies') or ()
    if not 0 <= index < len(bodies):
        return False
    body = bodies[index]
    entry = body_albedo_row(body.get('name'))
    if entry is None or entry.minnaert_curves is None:
        return False
    return all(body.get(key) is None for key in ('photometric_law', 'minnaert_k', 'normal_albedo'))


def body_effective_values(scene: Mapping[str, Any], index: int) -> dict[str, Any]:
    """The renderer's value of each key of one body that it can say.

    Parameters:
        scene: A scene mapping.
        index: The body's position in the scene's ``bodies`` list.

    Returns:
        The values by key, with the navigator's value of each idealized key under
        ``nav_override``; empty when validation refuses the scene.
    """
    try:
        typed = parse_scene(scene)
    except SimSceneValidationError:
        return {}
    bodies = typed.bodies or ()
    if index >= len(bodies):
        return {}
    body = bodies[index]
    values: dict[str, Any] = {
        'name': body.name_at(index),
        'center_v': typed.size_v / 2.0,
        'center_u': typed.size_u / 2.0,
        'semi_c_px': body.semi_axes_px()[2],
        'range_km': body_range_km(typed, index, scene_readout(typed)),
        'limb_roughness_rms': body.limb_roughness(),
    }
    if body.effective_shape_model() != 'polyhedral_mesh':
        try:
            values['photometric_law'], values['minnaert_k'] = body_law(
                body,
                filter_name=resolve_filter_combination(
                    typed.instrument, None if typed.detector is None else typed.detector.filter
                ),
            )
        except SimSceneValidationError:
            pass
    normal_albedo = _rendered_normal_albedo(typed, index)
    if normal_albedo is not None:
        values['normal_albedo'] = normal_albedo
    override: dict[str, Any] = {}
    for item in IdealizedBody.__dataclass_fields__.values():
        value = getattr(body, item.name)
        value = values.get(scene_key(item)) if value is None else value
        if value is not None:
            override[scene_key(item)] = list(value) if isinstance(value, tuple) else value
    values['nav_override'] = override
    return values


def body_ranges_km(scene: Mapping[str, Any]) -> list[float]:
    """The range at which the renderer draws each of a scene's bodies.

    A body that leaves its range out is drawn at the range resolved from the frame's scale.
    While validation refuses the scene, the entry of such a body is NaN, since the
    frame's scale cannot be resolved.

    Parameters:
        scene: A scene mapping.

    Returns:
        The ranges in km, one per entry of the scene's ``bodies`` list.
    """
    listed = scene.get('bodies') or []
    if not listed:
        return []
    try:
        typed = parse_scene(scene)
    except SimSceneValidationError:
        return [
            float(body['range_km']) if body.get('range_km') is not None else math.nan
            for body in listed
        ]
    readout = scene_readout(typed)
    return [body_range_km(typed, index, readout) for index in range(len(listed))]


def body_range_info(scene: Mapping[str, Any], index: int) -> str:
    """The size that a body's range gives, in words, for the label beside its range.

    The text gives the km that one pixel spans at the range.  A body named in the
    body-shape table also gets its diameter in pixels, from the mean of the table's radii.

    Parameters:
        scene: A scene mapping.
        index: The body's position in the scene's ``bodies`` list.

    Returns:
        The text; empty when validation refuses the scene.
    """
    try:
        typed = parse_scene(scene)
    except SimSceneValidationError:
        return ''
    bodies = typed.bodies or ()
    if index >= len(bodies):
        return ''
    km_per_pixel = body_km_per_pixel(typed, index, scene_readout(typed))
    text = f'{km_per_pixel:.4g} km per pixel'
    name = bodies[index].name
    entry = None if name is None else DEFAULT_CONFIG.sky.bodies.shape.get(name.upper())
    if entry is not None and entry.radii_km is not None:
        diameter_px = 2.0 * sum(entry.radii_km) / len(entry.radii_km) / km_per_pixel
        text = f'diameter {diameter_px:.4g} px, {text}'
    return text


def _reasons(
    reasons: dict[str, str], keys: tuple[str, ...], reason: str, *, prefix: str = ''
) -> None:
    """Give each of ``keys``, under ``prefix``, the reason it is not used."""
    for key in keys:
        reasons[f'{prefix}{key}'] = reason


def body_unavailable(body: Mapping[str, Any]) -> dict[str, str]:
    """Why a body does not use each such key, given its own keys.

    A key or block that the body's shape model does not draw, the Minnaert exponent
    under another law, the haze column's keys under a named haze model, and the
    body-shape keys of a body without a name are not used.  The navigator's override
    follows the shape model that it gives the navigator.

    Parameters:
        body: One entry of a scene's ``bodies`` list, which validation may refuse.

    Returns:
        The reasons, keyed by the key or block's path in the body.
    """
    reasons: dict[str, str] = {}
    shape = body.get('shape_model') or DEFAULT_SHAPE_MODEL
    override = body.get('nav_override')
    override = override if isinstance(override, Mapping) else {}
    for prefix, model in (('', shape), ('nav_override.', override.get('shape_model') or shape)):
        if model == 'polyhedral_mesh':
            _reasons(reasons, _ELLIPSOID_ONLY_KEYS, _MESH_REASON, prefix=prefix)
        else:
            _reasons(reasons, _MESH_ONLY_KEYS, _ELLIPSOID_REASON, prefix=prefix)
    row = body_albedo_row(body.get('name'))
    row_law = 'minnaert' if row is not None and row.minnaert_curves is not None else None
    if (body.get('photometric_law') or row_law or DEFAULT_PHOTOMETRIC_LAW) != 'minnaert':
        reasons.setdefault('minnaert_k', 'Only the minnaert law reads this key.')
    atmosphere = body.get('atmosphere')
    if isinstance(atmosphere, Mapping) and atmosphere.get('haze_model') is not None:
        named = (*HAZE_MODEL_KEYS, 'detached_px')
        _reasons(reasons, named, 'The named haze_model sets this key.', prefix='atmosphere.')
    if body.get('name') is None and override.get('name') is None:
        unnamed = "The navigator reads this key by the body's name. Set the name first."
        for prefix in ('', 'nav_override.'):
            _reasons(reasons, BODY_SHAPE_KEYS, unnamed, prefix=prefix)
    return reasons


class BodyPanel:
    """The editor's controls for one entry of the scene's ``bodies`` list.

    Parameters:
        index: The body's position in the scene's ``bodies`` list.
        scene: Returns the scene being edited.
        on_edit: Called with the panel after each edit of its controls.
        on_delete: Called with the panel when the operator deletes the body.
        on_message: Called with a sentence for the status bar.
    """

    def __init__(
        self,
        index: int,
        *,
        scene: Callable[[], dict[str, Any]],
        on_edit: Callable[['BodyPanel'], None],
        on_delete: Callable[['BodyPanel'], None],
        on_message: Callable[[str], None],
    ) -> None:
        """Build the sub-panels, the refusal line, and the delete button."""
        self.index = index
        self._scene = scene
        self._on_edit = on_edit
        self._on_message = on_message
        self._widget = QWidget()
        layout = QVBoxLayout(self._widget)
        #: The sub-panels, one page each.
        self.pages = QTabWidget()
        #: Each sub-panel's controls, by title.
        self.groups: dict[str, BlockControls] = {}
        for title, keys in BODY_SUB_PANELS:
            controls = BlockControls(Body, keys=keys, prefix=f'bodies[{index}].')
            controls.edited.connect(self._on_edited)
            self.groups[title] = controls
            self.pages.addTab(scrolled(controls), title)
        layout.addWidget(self.pages, stretch=1)
        #: The lines of a refusal that concern the body, hidden while there are none.
        self.refusal = QLabel()
        self.refusal.setWordWrap(True)
        self.refusal.setStyleSheet('color: #c62828;')
        self.refusal.hide()
        layout.addWidget(self.refusal)
        #: Deletes the body from the scene.
        self.delete_button = QPushButton('Delete body')
        self.delete_button.clicked.connect(lambda: on_delete(self))
        layout.addWidget(self.delete_button)
        #: The size that the body's range gives, shown beside the range's row.
        self.range_info = QLabel()
        self.range_info.setToolTip('The size that the range gives at the plate scale of the frame.')
        range_layout = self.rows()['range_km'].layout()
        assert range_layout is not None
        range_layout.addWidget(self.range_info)
        self._owned = {key for _, keys in BODY_SUB_PANELS for key in keys}
        # The loaded body's keys that no control edits, kept as loaded.
        self._unowned: dict[str, Any] = {}
        low_box, high_box = self._crater_boxes()
        self._crater_ranges = (
            (low_box.minimum(), low_box.maximum()),
            (high_box.minimum(), high_box.maximum()),
        )
        for row in self.rows().values():
            row.before_set = self._refresh
        transits = self.groups['Textures'].lists['transits']
        transits.new_entry = {'shadow': {'radius_px': DEFAULT_TRANSIT_RADIUS_PX}}

    @property
    def widget(self) -> QWidget:
        """The panel's page, which the body's tab shows."""
        return self._widget

    def rows(self) -> dict[str, FieldRow]:
        """Every row of every sub-panel, keyed by its dotted path within the body."""
        rows: dict[str, FieldRow] = {}
        for controls in self.groups.values():
            rows.update(controls.all_rows())
        return rows

    def _body(self, scene: Mapping[str, Any]) -> Mapping[str, Any]:
        """The panel's entry of a scene's ``bodies`` list; empty when it has none."""
        bodies = scene.get('bodies') or []
        body = bodies[self.index] if self.index < len(bodies) else None
        return body if isinstance(body, Mapping) else {}

    def _load_body(self, body: Mapping[str, Any]) -> None:
        """Show a body's values in the controls."""
        self._widen_crater_bounds()
        for (_, keys), controls in zip(BODY_SUB_PANELS, self.groups.values(), strict=True):
            controls.load({key: body[key] for key in keys if key in body})
        self._unowned = {key: value for key, value in body.items() if key not in self._owned}
        self._show_unused()

    def load(self, scene: Mapping[str, Any]) -> None:
        """Show the scene's body in the controls."""
        self._load_body(self._body(scene))
        self.range_info.setText(body_range_info(scene, self.index))

    def block(self) -> dict[str, Any]:
        """The body the controls describe, with each loaded key that no control edits."""
        body = dict(self._unowned)
        for controls in self.groups.values():
            body.update(controls.block())
        return body

    def save(self, scene: dict[str, Any]) -> None:
        """Write the body into the scene's ``bodies`` list."""
        scene['bodies'][self.index] = self.block()

    def show_effective(self, scene: Mapping[str, Any]) -> None:
        """Show the renderer's value of each unset key, and the size that the range gives."""
        self._show_values(body_effective_values(scene, self.index), scene)
        self.range_info.setText(body_range_info(scene, self.index))

    def _show_values(self, values: Mapping[str, Any], scene: Mapping[str, Any]) -> None:
        """Show the renderer's values in the unset rows, and the refused photometry rows blank."""
        self._widen_crater_bounds()
        for controls in self.groups.values():
            controls.show_unset(values)
        self._show_refused_keys(scene)
        self._show_unused()

    def _show_refused_keys(self, scene: Mapping[str, Any]) -> None:
        """Show the photometry rows blank and refused when the scene's check refuses the body.

        The refusal is a function of the scene alone, so it is read from the scene as it
        stands and not from the last preview.
        """
        if not _photometry_refused(scene, self.index):
            return
        for controls in self.groups.values():
            for key in ('photometric_law', 'minnaert_k', 'normal_albedo'):
                if key in controls.rows:
                    controls.rows[key].show_unset(REFUSED)

    def show_refusal(self, error: SimSceneValidationError | None) -> None:
        """Show each line of a refusal that refers to the body."""
        lines: list[str] = []
        if error is not None:
            for line in str(error).splitlines():
                _, _, rest = line.partition(': ')
                if re.search(rf'\bbodies\[{self.index}\]', rest):
                    lines.append(rest)
        self.refusal.setText('\n'.join(lines))
        self.refusal.setVisible(bool(lines))
        if error is not None:
            self.range_info.setText('')
            for controls in self.groups.values():
                controls.show_refused()
            self._show_refused_keys(self._scene())
        reasons = refusal_reasons(error, prefix=f'bodies[{self.index}]')
        for controls in self.groups.values():
            controls.mark_refused(reasons)

    def _refresh(self) -> None:
        """Show the renderer's values for the scene as it stands, if validation accepts it."""
        scene = self._scene()
        values = body_effective_values(scene, self.index)
        self.range_info.setText(body_range_info(scene, self.index))
        if values:
            self._show_values(values, scene)
        else:
            for controls in self.groups.values():
                controls.show_refused()
            self._show_refused_keys(scene)

    def _show_unused(self) -> None:
        """Gray out each key that the body does not use, and tie the crater radii."""
        reasons = body_unavailable(self.block())
        for controls in self.groups.values():
            paths = controls.all_rows()
            controls.show_unavailable(
                {
                    path: reasons.get(path) or reasons[path.split('.')[0]]
                    for path in paths
                    if path in reasons or path.split('.')[0] in reasons
                }
            )
            self._gray_entry_lists(controls, '', reasons)
        self._tie_crater_bounds()

    def _gray_entry_lists(
        self, controls: BlockControls, prefix: str, reasons: Mapping[str, str]
    ) -> None:
        """Disable the Add button of each entry list, nested ones included, that is unused.

        Parameters:
            controls: The controls holding the lists.
            prefix: The dotted path of ``controls`` within the body, empty at the top.
            reasons: Why the body does not use each key, keyed by its path in the body.
        """
        for key, entries in controls.lists.items():
            path = f'{prefix}{key}'
            reason = reasons.get(path) or reasons.get(path.split('.')[0])
            entries.add_button.setEnabled(reason is None)
            entries.add_button.setToolTip(reason or '')
        for key, nested in controls.nested.items():
            self._gray_entry_lists(nested, f'{prefix}{key}.', reasons)

    def _crater_boxes(self) -> tuple[QDoubleSpinBox, QDoubleSpinBox]:
        """The spin boxes of the smallest and the largest crater radius."""
        rows = self.groups['Surface'].rows
        return (
            typing.cast(QDoubleSpinBox, rows['crater_min_radius'].editor),
            typing.cast(QDoubleSpinBox, rows['crater_max_radius'].editor),
        )

    def _widen_crater_bounds(self) -> None:
        """Give both crater radius boxes their declared ranges back before a value is shown."""
        for box, (minimum, maximum) in zip(self._crater_boxes(), self._crater_ranges, strict=True):
            box.blockSignals(True)
            box.setRange(minimum, maximum)
            box.blockSignals(False)

    def _tie_crater_bounds(self) -> None:
        """Keep the smallest crater radius below the largest, as validation requires."""
        low_box, high_box = self._crater_boxes()
        self._widen_crater_bounds()
        # An unset radius shows its default, which validation compares, however the old
        # limits clipped it when the row was cleared.
        for key in ('crater_min_radius', 'crater_max_radius'):
            row = self.groups['Surface'].rows[key]
            if not row.is_set():
                row.show_unset(None)
        low, high = low_box.value(), high_box.value()
        if low >= high:
            return
        # The separation is one displayed unit, so every value a box can show stays enterable.
        step = 10.0 ** -low_box.decimals()
        # Signals stay blocked: the new limits hold both values, so both boxes keep them.
        for box in (low_box, high_box):
            box.blockSignals(True)
        low_box.setMaximum(max(high - step, low))
        high_box.setMinimum(min(low + step, high))
        for box in (low_box, high_box):
            box.blockSignals(False)

    def _duplicate_name(self, body: dict[str, Any]) -> str | None:
        """Why ``body`` would share a name with another body, or None when it would not.

        The scene's other bodies are checked as they are; a body that validation refuses
        for another reason leaves the names unchecked, and the refusal says why.
        """
        bodies = copy.deepcopy(list(self._scene().get('bodies') or []))
        bodies[self.index] = body
        try:
            typed = tuple(parse_body(entry, source='bodies') for entry in bodies)
            check_body_names_unique(typed, source='bodies')
        except SimSceneValidationError as error:
            text = str(error)
            return text if 'effective name' in text else None
        return None

    def _on_edited(self) -> None:
        """Pass an edit on, putting back a name that another body holds."""
        old = self._body(self._scene())
        body = self.block()
        renamed = any(_value_at(body, path) != _value_at(old, path) for path in _NAME_PATHS)
        if renamed:
            reason = self._duplicate_name(body)
            if reason is not None:
                self._load_body(old)
                self._on_message(f'Name put back: {reason}')
                return
        self._show_unused()
        self._on_edit(self)


def _value_at(body: Mapping[str, Any], path: str) -> Any:
    """The value at a dotted path of a body, or None when the body leaves it out."""
    value: Any = body
    for part in path.split('.'):
        value = value.get(part) if isinstance(value, Mapping) else None
    return value
