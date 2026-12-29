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

from spindoctor.sim.render.bodies.photometry import (
    DiscMeanNotReproducibleError,
    effective_normal_albedo,
)
from spindoctor.sim.render.bodies.render import ellipsoid_body_disc_mean
from spindoctor.sim.render.radiance.compose import place_scene_body
from spindoctor.sim.render.roll import scene_pointing
from spindoctor.sim.render.settings import resolve_render_settings
from spindoctor.sim.scene.declare import scene_key
from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.fields import (
    ELLIPSOID_UNSUPPORTED_KEYS,
    MESH_UNSUPPORTED_KEYS,
    body_albedo_row,
)
from spindoctor.sim.scene.idealized import (
    BODY_SHAPE_KEYS,
    IdealizedBody,
    body_km_per_pixel,
    frame_rad_per_px,
)
from spindoctor.sim.scene.rules_body import check_body_names_unique
from spindoctor.sim.scene.truth import Scene, drawn_body, scene_readout
from spindoctor.sim.scene.truth_atmosphere import HAZE_MODEL_KEYS
from spindoctor.sim.scene.truth_body import (
    DEFAULT_PHOTOMETRIC_LAW,
    DEFAULT_SHAPE_MODEL,
    Body,
)
from spindoctor.sim.scene.validate import parse_body, parse_scene
from spindoctor.ui.sim_editor.block_controls import BlockControls
from spindoctor.ui.sim_editor.field_row import FieldRow, refusal_reasons
from spindoctor.ui.sim_editor.scene_panel import scrolled

__all__ = [
    'BODY_SUB_PANELS',
    'BodyPanel',
    'body_effective_values',
    'body_range_info',
    'body_ranges_km',
    'body_unavailable',
    'new_body_semi_axes_km',
    'new_transit_entry',
    'ring_planet_unavailable',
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
            'semi_a_km',
            'semi_b_km',
            'semi_c_km',
            'rotation_z',
            'sub_observer_lat_deg',
            'sub_observer_lon_deg',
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
    *ELLIPSOID_UNSUPPORTED_KEYS,
)
# The keys read only for an ellipsoid body: the keys refused by validation on a mesh,
# the in-plane rotation among them.
_ELLIPSOID_ONLY_KEYS = MESH_UNSUPPORTED_KEYS
_MESH_REASON = 'A polyhedral_mesh body does not use this key.'
_ELLIPSOID_REASON = 'An ellipsoid body does not use this key.'
_RING_PLANET_REASON = (
    'A perspective scene draws its ring planet with the rotation that puts its pole on the '
    'ring pole.'
)
# The keys of the scene's bodies whose controls hold names.
_NAME_PATHS = ('name', 'nav_override.name')


def _rendered_photometry(scene: Scene, index: int) -> tuple[str, float, float | None]:
    """The law, exponent, and normal albedo the render uses for a body.

    The body is placed as the render places it: its named haze resolved, its roll and the
    planted offset applied, and its photometry resolved for the scene's camera, filter, and Sun.

    Parameters:
        scene: The typed scene.
        index: The body's position in the scene's ``bodies`` list.

    Returns:
        The law's name, the Minnaert exponent, and the body's normal albedo: its own, or the
        value the render derives from the albedo table for the scene's phase and the body's
        disc.  The albedo is None when the render derives it from a drawing that the editor
        cannot reproduce (a mesh body, a small body, a body with limb relief, or a body whose
        canvas follows its position).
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

    law, minnaert_k = lit.photometry.law, lit.photometry.minnaert_k
    try:
        albedo = effective_normal_albedo(
            lit,
            phase_angle=math.radians(lit.phase_angle),
            law='lambert' if lit.shape_model == 'polyhedral_mesh' else None,
            disc_mean=disc_mean,
        )
    except DiscMeanNotReproducibleError:
        albedo = None
    return law, minnaert_k, albedo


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
    semi_a_km, semi_b_km, semi_c_km = body.semi_axes_km()
    values: dict[str, Any] = {
        'semi_a_km': semi_a_km,
        'semi_b_km': semi_b_km,
        'semi_c_km': semi_c_km,
        'name': body.name_at(index),
        'center_v': typed.size_v / 2.0,
        'center_u': typed.size_u / 2.0,
        'limb_roughness_rms': body.limb_roughness(),
    }
    drawn = drawn_body(typed, index)
    if drawn is not body:
        values['rotation_z'] = drawn.rotation_z
    law, minnaert_k, normal_albedo = _rendered_photometry(typed, index)
    if body.effective_shape_model() != 'polyhedral_mesh':
        values['photometric_law'], values['minnaert_k'] = law, minnaert_k
    if normal_albedo is not None:
        values['normal_albedo'] = normal_albedo
    override: dict[str, Any] = {}
    for item in IdealizedBody.__dataclass_fields__.values():
        value = getattr(drawn, item.name)
        value = values.get(scene_key(item)) if value is None else value
        if value is not None:
            override[scene_key(item)] = list(value) if isinstance(value, tuple) else value
    values['nav_override'] = override
    return values


def body_ranges_km(scene: Mapping[str, Any]) -> list[float]:
    """The range at which each of a scene's bodies is drawn.

    A body that has not yet been given its required range has NaN.

    Parameters:
        scene: A scene mapping.

    Returns:
        The ranges in km, one per entry of the scene's ``bodies`` list.
    """
    return [
        float(body['range_km']) if body.get('range_km') is not None else math.nan
        for body in scene.get('bodies') or []
    ]


#: The radius, in pixels, of the shadow given to a new transit.
NEW_TRANSIT_RADIUS_PX = 5.0


def body_range_info(scene: Mapping[str, Any], index: int) -> str:
    """The size that a body's range gives, in words, for the label beside its range.

    The text gives the body's apparent radius in pixels, from the mean of its semi-axes, and
    the km spanned by one pixel at the range.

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
    radius_px = sum(bodies[index].semi_axes_km()) / 3.0 / km_per_pixel
    return f'radius {radius_px:.4g} px, {km_per_pixel:.4g} km per pixel'


def new_transit_entry(scene: Mapping[str, Any], index: int) -> dict[str, Any] | None:
    """The transit entry given to a new transit: a shadow 5 pixels in radius at the body.

    Parameters:
        scene: A scene mapping.
        index: The body's position in the scene's ``bodies`` list.

    Returns:
        A shadow entry whose radius is 5 pixels times the body's km per pixel, or None
        when validation refuses the scene, so that the entry's keys stay unset.
    """
    try:
        typed = parse_scene(scene)
    except SimSceneValidationError:
        return None
    if index >= len(typed.bodies or ()):
        return None
    km_per_pixel = body_km_per_pixel(typed, index, scene_readout(typed))
    return {'shadow': {'radius_km': NEW_TRANSIT_RADIUS_PX * km_per_pixel}}


def new_body_semi_axes_km(scene: Mapping[str, Any], range_km: float) -> tuple[float, float]:
    """The semi-axes given to a new body: 50 by 40 pixels at the range.

    Parameters:
        scene: A scene mapping, which gives the frame's plate scale when it validates.
        range_km: The new body's range, in km.

    Returns:
        Semi-axes a and b, in km.  A scene refused by validation gives the plate scale of
        one arcsecond per pixel.
    """
    try:
        typed = parse_scene(scene)
        rad_per_px = frame_rad_per_px(typed, scene_readout(typed))
    except SimSceneValidationError:
        rad_per_px = math.radians(1.0 / 3600.0)
    km_per_pixel = range_km * rad_per_px
    return 50.0 * km_per_pixel, 40.0 * km_per_pixel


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
    body-shape keys of a body without a name are not used.  The navigator's override of a
    mesh body leaves out the ellipsoid-only keys, because the navigator orients a mesh body by its
    pose.

    Parameters:
        body: One entry of a scene's ``bodies`` list, which validation may refuse.

    Returns:
        The reasons, keyed by the key or block's path in the body.
    """
    reasons: dict[str, str] = {}
    shape = body.get('shape_model') or DEFAULT_SHAPE_MODEL
    override = body.get('nav_override')
    override = override if isinstance(override, Mapping) else {}
    if shape == 'polyhedral_mesh':
        _reasons(reasons, _ELLIPSOID_ONLY_KEYS, _MESH_REASON, prefix='')
        _reasons(reasons, _ELLIPSOID_ONLY_KEYS, _MESH_REASON, prefix='nav_override.')
    else:
        _reasons(reasons, _MESH_ONLY_KEYS, _ELLIPSOID_REASON, prefix='')
        _reasons(reasons, ELLIPSOID_UNSUPPORTED_KEYS, _ELLIPSOID_REASON, prefix='nav_override.')
    row = body_albedo_row(body.get('name'))
    row_law = 'minnaert' if row is not None and row.minnaert_curves is not None else None
    if (body.get('photometric_law') or row_law or DEFAULT_PHOTOMETRIC_LAW) != 'minnaert':
        reasons.setdefault('minnaert_k', 'Only the minnaert law reads this key.')
    atmosphere = body.get('atmosphere')
    if isinstance(atmosphere, Mapping) and atmosphere.get('haze_model') is not None:
        named = (*HAZE_MODEL_KEYS, 'detached_km')
        _reasons(reasons, named, 'The named haze_model sets this key.', prefix='atmosphere.')
    if body.get('name') is None and override.get('name') is None:
        unnamed = "The navigator reads this key by the body's name. Set the name first."
        for prefix in ('', 'nav_override.'):
            _reasons(reasons, BODY_SHAPE_KEYS, unnamed, prefix=prefix)
    return reasons


def ring_planet_unavailable(scene: Mapping[str, Any], index: int) -> dict[str, str]:
    """Why a perspective scene's ring planet does not use its ``rotation_z``.

    The planet is drawn with the rotation that puts its pole on the ring pole
    (:func:`~spindoctor.sim.scene.truth.drawn_body`).

    Parameters:
        scene: A scene mapping, which validation may refuse.
        index: The body's position in the scene's ``bodies`` list.

    Returns:
        The reason keyed by ``rotation_z`` when the body is the ring planet of a perspective
        scene; else empty.
    """
    ring_system = scene.get('ring_system')
    bodies = scene.get('bodies') or []
    body = bodies[index] if index < len(bodies) else None
    if (
        scene.get('camera_projection') != 'perspective'
        or not isinstance(ring_system, Mapping)
        or not isinstance(body, Mapping)
        or not isinstance(ring_system.get('planet'), str)
        or not isinstance(body.get('name'), str)
        or body['name'].upper() != ring_system['planet'].upper()
    ):
        return {}
    return {'rotation_z': _RING_PLANET_REASON}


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
        #: The size given by the body's range, shown beside the range's row.
        self.range_info = QLabel()
        self.range_info.setToolTip('The size given by the range at the plate scale of the frame.')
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
        # A new transit takes the radius of the scene as it stands when Add is clicked.
        self.groups['Textures'].lists['transits'].new_entry = lambda: new_transit_entry(
            self._scene(), self.index
        )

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
        self._show_scene_size(scene)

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
        self._show_values(body_effective_values(scene, self.index))
        self._show_scene_size(scene)

    def _show_values(self, values: Mapping[str, Any]) -> None:
        """Show the renderer's values in the unset rows."""
        self._widen_crater_bounds()
        for controls in self.groups.values():
            controls.show_unset(values)
        self._show_unused()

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
        reasons = refusal_reasons(error, prefix=f'bodies[{self.index}]')
        for controls in self.groups.values():
            controls.mark_refused(reasons)

    def _show_scene_size(self, scene: Mapping[str, Any]) -> None:
        """Show the size given by the range."""
        self.range_info.setText(body_range_info(scene, self.index))

    def _refresh(self) -> None:
        """Show the renderer's values for the scene as it stands, if validation accepts it."""
        scene = self._scene()
        values = body_effective_values(scene, self.index)
        self._show_scene_size(scene)
        if values:
            self._show_values(values)
        else:
            for controls in self.groups.values():
                controls.show_refused()

    def _show_unused(self) -> None:
        """Gray out each key that the body does not use, and tie the crater radii."""
        reasons = {
            **ring_planet_unavailable(self._scene(), self.index),
            **body_unavailable(self.block()),
        }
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
