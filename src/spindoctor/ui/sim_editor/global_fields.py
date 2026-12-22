"""The scene panels of the General tab.

The scalar keys at the top level of the scene (image size, planted offset and roll,
exposure, seeds, camera, timing, the star catalog scatter, and the star smear), the Sun, the
background sky, the planted spacecraft-ephemeris error, the real frame of a simulated twin,
and the test-only expected outcome.  Each panel is generated from the scene's field table.
The tab also holds :class:`PsfPreview`, an inset of the camera's star PSF, and
:class:`TruthDeclarationsPanel`, the list of paths the scene declares equal to their
published values, each with a remove button.
"""

import dataclasses
import math
import typing
from collections.abc import Callable, Collection, Mapping
from typing import Any

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from spindoctor.config import DEFAULT_CONFIG
from spindoctor.dataset import dataset_names
from spindoctor.nav_technique.confidence_config import shipped_techniques
from spindoctor.sim.instruments.catalog import GENERIC_INSTRUMENT, sim_instrument_names
from spindoctor.sim.instruments.navigator_link import (
    resolve_extfov_margin,
    resolve_sim_inst_config,
    scene_camera_block,
)
from spindoctor.sim.instruments.resolvers import (
    default_sun_distance_body,
    has_surface_scale,
    resolve_frame_rad_per_px,
)
from spindoctor.sim.instruments.sun_distance import resolve_sun_distance_au
from spindoctor.sim.scene.declare import declaration_of, scene_key, typed_blocks
from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.fields import DEFAULT_BINNING
from spindoctor.sim.scene.idealized import SceneSun
from spindoctor.sim.scene.idealized_camera import InstrumentConfig
from spindoctor.sim.scene.rules_instrument_config import (
    STAR_LIMIT_NOISE_KEYS,
    star_limit_noise_unread,
    star_limit_unread_reason,
)
from spindoctor.sim.scene.truth import FUSED_TECHNIQUE, Expected, RealFrame, SpkError
from spindoctor.sim.scene.truth_detector import DetectorOverride
from spindoctor.sim.scene.truth_echo import (
    declarable_truth_paths,
    echo_message,
    stale_truth_declarations,
    truth_echoes,
)
from spindoctor.sim.scene.truth_sky import SkyCounts, sky_counts_law
from spindoctor.sim.scene.validate import parse_scene
from spindoctor.support.status_reason import NavStatusReason
from spindoctor.ui.sim_editor.block_controls import InheritedTable
from spindoctor.ui.sim_editor.detector import PLATE_SCALE_KEY
from spindoctor.ui.sim_editor.field_control import field_control
from spindoctor.ui.sim_editor.field_row import FieldRow
from spindoctor.ui.sim_editor.scene_panel import BlockPanel, ChoiceSource, TopLevelPanel

# The seed given by the editor to a new scene.
NEW_SCENE_RANDOM_SEED = 42

#: The top-level keys edited by the general panel, in the order of its rows.
GENERAL_KEYS = (
    'instrument',
    'size_v',
    'size_u',
    'exposure_sec',
    'offset_v',
    'offset_u',
    'offset_rotation_deg',
    'random_seed',
    'noise_seed',
    'star_catalog_scatter_px',
    'star_smear',
    'fit_camera_rotation',
    'closest_planet',
    'time',
    'ring_epoch',
    'camera_projection',
)

# The planets offered for closest_planet.
_PLANETS = (
    'MERCURY',
    'VENUS',
    'EARTH',
    'MARS',
    'JUPITER',
    'SATURN',
    'URANUS',
    'NEPTUNE',
    'PLUTO',
)


def instrument_choices(_scene: Mapping[str, Any]) -> list[str]:
    """The cameras offered for ``instrument``: the generic frame, then each catalog camera.

    Parameters:
        _scene: A scene mapping.

    Returns:
        The camera names.
    """
    return [GENERIC_INSTRUMENT, *sim_instrument_names()]


def general_effective_values(scene: Mapping[str, Any]) -> dict[str, Any]:
    """The value used by the renderer for each general key that it derives from another.

    The detector noise follows the random seed while the scene leaves ``noise_seed``
    out, the star smear is the zero vector while the scene leaves it out, and a ring edge
    reads 0 TDB seconds while the scene leaves ``time`` out.  Every other general key falls
    back to its declared default.

    Parameters:
        scene: A scene mapping.

    Returns:
        Each such key's value; empty when validation refuses the scene.
    """
    try:
        typed = parse_scene(scene)
    except SimSceneValidationError:
        return {}
    smear = (0.0, 0.0) if typed.star_smear is None else typed.star_smear
    time = 0.0 if typed.time_tdb is None else typed.time_tdb
    return {'noise_seed': typed.random_seed, 'star_smear': smear, 'time': time}


def frame_field_of_view_deg(
    scene: Mapping[str, Any], plate_scale_arcsec: float | None = None
) -> tuple[float, float] | None:
    """The field of view across the frame's width and height, in degrees.

    The angle is the frame's pixel scale (see
    :func:`~spindoctor.sim.instruments.resolvers.resolve_frame_rad_per_px`) times the frame
    size.

    Parameters:
        scene: A scene mapping.
        plate_scale_arcsec: The plate scale per native pixel to use, or None for the
            scene's ``detector.sky_pixel_scale_arcsec``, else the camera's.

    Returns:
        The width's and the height's field of view; None when the scene's camera, size, or
        binning cannot give one.
    """
    detector = scene.get('detector')
    detector = detector if isinstance(detector, Mapping) else {}
    plate = detector.get(PLATE_SCALE_KEY) if plate_scale_arcsec is None else plate_scale_arcsec
    try:
        rad_per_px = resolve_frame_rad_per_px(
            scene.get('instrument'), int(detector.get('binning') or DEFAULT_BINNING), plate
        )
        return (
            math.degrees(rad_per_px * float(scene['size_u'])),
            math.degrees(rad_per_px * float(scene['size_v'])),
        )
    except (KeyError, TypeError, ValueError):
        return None


def _field_of_view_row() -> FieldRow:
    """The row that sets the field of view across the frame's width.

    It reads the range and decimals of the plate scale's control, so a value that the row
    holds is one that the scene accepts as a plate scale.
    """
    item = next(
        item for item in dataclasses.fields(DetectorOverride) if scene_key(item) == PLATE_SCALE_KEY
    )
    hints = typing.get_type_hints(DetectorOverride, include_extras=True)
    control = field_control(item, hints[item.name])
    assert control is not None
    declaration = dataclasses.replace(
        declaration_of(item),
        description=(
            'The field of view across the frame width, in degrees. The scene stores the '
            'plate scale that gives it, detector.sky_pixel_scale_arcsec: the field of view '
            'in arcsec over the width in native pixels.'
        ),
        when_absent="the camera's plate scale",
        label=None,
    )
    return FieldRow(
        dataclasses.replace(
            control,
            key=f'detector.{PLATE_SCALE_KEY}',
            declaration=declaration,
            label='Field of view across width (deg)',
            minimum=1.0e-7,
            maximum=360.0,
            decimals=7,
            step=0.01,
        )
    )


class GeneralPanel(TopLevelPanel):
    """The Frame panel: the scalar keys, with the field of view beside the frame size.

    The field of view row edits the ``detector`` block's plate scale.  It shows the
    camera's field of view while the scene leaves the plate scale out, and a typed value
    is written as the plate scale that gives it.  A label gives the full field of view
    across both axes.

    Parameters:
        keys: The top-level keys that the panel edits.
        effective: Returns the renderer's value of each key that it can say.
        scene: Returns the scene being edited.
        on_edit: Called with the panel after each edit of its controls.
        title: The panel's group title.
        choices: For each key whose values the panel offers, returns those values.
    """

    def __init__(
        self,
        keys: Collection[str],
        *,
        effective: Callable[[Mapping[str, Any]], Mapping[str, Any]],
        scene: Callable[[], dict[str, Any]],
        on_edit: Callable[[BlockPanel], None],
        title: str,
        choices: Mapping[str, ChoiceSource] | None = None,
    ) -> None:
        """Build the panel and insert the field of view row below the frame width."""
        super().__init__(
            keys, effective=effective, scene=scene, on_edit=on_edit, title=title, choices=choices
        )
        #: The row of the field of view across the frame's width, in degrees.
        self.fov_row = _field_of_view_row()
        #: The full field of view across both axes, shown as information.
        self.fov_info = QLabel()
        form = self.controls.layout()
        assert isinstance(form, QFormLayout)
        at, _ = form.getWidgetPosition(self.controls.rows['size_u'])
        assert at is not None
        form.insertRow(at + 1, self.fov_row.label, self.fov_row)
        form.insertRow(at + 2, self.fov_info)
        self._fov_typed = False
        self.fov_row.edited.connect(self._on_fov_edited)
        self.fov_row.before_set = self._refresh
        self._on_edit = on_edit

    def _on_fov_edited(self) -> None:
        """Pass an edit of the field of view row on, to be written as the plate scale."""
        self._fov_typed = True
        self._on_edit(self)

    def _show_field_of_view(self, scene: Mapping[str, Any]) -> None:
        """Show the row and the label for the scene.

        The row shows the field of view of the scene's plate scale, or the camera's while
        the scene leaves the plate scale out.  An edit in progress is left as typed.
        """
        detector = scene.get('detector')
        plate = detector.get(PLATE_SCALE_KEY) if isinstance(detector, Mapping) else None
        row = self.fov_row
        if plate is None:
            camera = frame_field_of_view_deg(scene)
            row.show_unset(None if camera is None else camera[0])
        else:
            shown = frame_field_of_view_deg(scene)
            if shown is not None and not (
                row.is_set() and row.value() is not None and math.isclose(row.value(), shown[0])
            ):
                row.load(shown[0])
        both = frame_field_of_view_deg(scene)
        self.fov_info.setText(
            '' if both is None else f'Field of view: {both[0]:.4g} x {both[1]:.4g} deg'
        )

    def _write_plate_scale(self, scene: dict[str, Any]) -> None:
        """Write the row's field of view as the plate scale, or remove the key."""
        value = self.fov_row.value()
        detector = scene.get('detector')
        block = dict(detector) if isinstance(detector, Mapping) else {}
        if value is None:
            block.pop(PLATE_SCALE_KEY, None)
        else:
            binning = int(block.get('binning') or DEFAULT_BINNING)
            block[PLATE_SCALE_KEY] = value * 3600.0 / (scene['size_u'] * binning)
        if block:
            scene['detector'] = block
        else:
            scene.pop('detector', None)

    def load(self, scene: Mapping[str, Any]) -> None:
        """Show the scene's values of the panel's keys and its field of view."""
        super().load(scene)
        self.fov_row.load(None)
        self._show_field_of_view(scene)

    def save(self, scene: dict[str, Any]) -> None:
        """Write each set key, and the plate scale when the field of view was edited."""
        super().save(scene)
        if self._fov_typed:
            self._fov_typed = False
            self._write_plate_scale(scene)
        self._show_field_of_view(scene)

    def show_effective(self, scene: Mapping[str, Any]) -> None:
        """Show the renderer's values, and the field of view for the scene."""
        super().show_effective(scene)
        self._show_field_of_view(scene)

    def show_refused(self) -> None:
        """Show each unset row as a refused scene leaves it, with the field of view cleared.

        A field of view set by the scene stays as it is.  The label and an unset row
        give up the field of view of the scene as it was before the refusal.
        """
        super().show_refused()
        self.fov_row.show_refused()
        self.fov_info.setText('')


def build_general_panel(
    scene: Callable[[], dict[str, Any]], on_edit: Callable[[BlockPanel], None]
) -> TopLevelPanel:
    """Build the panel of the scalar keys at the top level of the scene.

    Parameters:
        scene: Returns the scene being edited.
        on_edit: Called with the panel after each edit of its controls.

    Returns:
        The panel.
    """
    return GeneralPanel(
        GENERAL_KEYS,
        effective=general_effective_values,
        scene=scene,
        on_edit=on_edit,
        title='Frame',
        choices={'instrument': instrument_choices, 'closest_planet': lambda _scene: _PLANETS},
    )


def sun_effective_values(scene: Mapping[str, Any]) -> dict[str, Any]:
    """The Sun distance used by the renderer for a scene's ``sun`` block.

    Parameters:
        scene: A scene mapping.

    Returns:
        The ``distance_au`` that the surface scale takes and the ``distance_body`` it comes
        from; empty when validation refuses the scene or its surface scale does not follow
        the Sun distance.
    """
    try:
        typed = parse_scene(scene)
        detector_model = None if typed.detector is None else typed.detector.detector_model
        if not has_surface_scale(typed.instrument, detector_model=detector_model):
            return {}
        sun = typed.sun
        distance_body = None if sun is None else sun.distance_body
        distance_au = resolve_sun_distance_au(
            typed.instrument,
            distance_au=None if sun is None else sun.distance_au,
            distance_body=distance_body,
            time_tdb=typed.time_tdb,
            warn=False,
        )
        return {
            'distance_au': distance_au,
            'distance_body': distance_body or default_sun_distance_body(typed.instrument),
        }
    except (SimSceneValidationError, ValueError):
        return {}


def sun_unused_keys(scene: Mapping[str, Any]) -> dict[str, str] | None:
    """The ``sun`` keys that the scene's camera or its other ``sun`` keys leave unused.

    Parameters:
        scene: A scene mapping.

    Returns:
        The reason for each key; None while the scene's camera is not in the catalog.
    """
    instrument = scene.get('instrument')
    block = scene.get('detector')
    detector = block if isinstance(block, Mapping) else {}
    try:
        has_scale = has_surface_scale(instrument, detector_model=detector.get('detector_model'))
    except ValueError:
        return None
    keys = ('distance_au', 'distance_body')
    if not has_scale:
        reason = 'The surface scale of this scene does not follow the Sun distance.'
        return dict.fromkeys(keys, reason)
    sun = scene.get('sun')
    stated = sun if isinstance(sun, Mapping) else {}
    reasons: dict[str, str] = {}
    for key, other in (keys, keys[::-1]):
        if stated.get(other) is not None:
            reasons[key] = f'Set one of distance_au and distance_body. This scene sets {other}.'
    return reasons


def build_sun_panel(
    scene: Callable[[], dict[str, Any]], on_edit: Callable[[BlockPanel], None]
) -> BlockPanel:
    """Build the panel of the Sun's direction, ``sun``.

    Parameters:
        scene: Returns the scene being edited.
        on_edit: Called with the panel after each edit of its controls.

    Returns:
        The panel.
    """
    return BlockPanel(
        'sun',
        SceneSun,
        effective=sun_effective_values,
        scene=scene,
        on_edit=on_edit,
        title='Sun',
        unavailable=sun_unused_keys,
    )


def sky_counts_effective_values(scene: Mapping[str, Any]) -> dict[str, Any]:
    """The count-law coefficients used by the renderer for a scene's ``sky_counts`` block.

    Parameters:
        scene: A scene mapping.

    Returns:
        The ``a`` and ``b`` of the law at the scene's ``galactic_latitude_deg``; empty when
        the scene sets no latitude or sets one outside 0 to 90 degrees.
    """
    block = scene.get('sky_counts')
    if not isinstance(block, Mapping):
        return {}
    latitude = block.get('galactic_latitude_deg')
    if isinstance(latitude, bool) or not isinstance(latitude, int | float):
        return {}
    if not 0.0 <= latitude <= 90.0:
        return {}
    a, b = sky_counts_law(float(latitude))
    return {'a': a, 'b': b}


def build_sky_counts_panel(
    scene: Callable[[], dict[str, Any]], on_edit: Callable[[BlockPanel], None]
) -> BlockPanel:
    """Build the panel of the background sky, ``sky_counts``.

    Parameters:
        scene: Returns the scene being edited.
        on_edit: Called with the panel after each edit of its controls.

    Returns:
        The panel.
    """
    return BlockPanel(
        'sky_counts',
        SkyCounts,
        effective=sky_counts_effective_values,
        scene=scene,
        on_edit=on_edit,
        title='Background sky',
    )


def _published_values(block_type: type, published: Any) -> dict[str, Any]:
    """The values of a camera's navigator block under the keys of one overlay block.

    Parameters:
        block_type: The overlay's typed block, such as ``InstrumentConfig``.
        published: The matching part of the camera's navigator block, as a mapping.

    Returns:
        The camera's value of each key that the overlay and the camera both have, with a
        nested block as a mapping, and a sequence as a list.
    """
    hints = typing.get_type_hints(block_type, include_extras=True)
    values: dict[str, Any] = {}
    for item in dataclasses.fields(block_type):
        key = scene_key(item)
        value = published.get(key) if isinstance(published, Mapping) else None
        records = typed_blocks(hints[item.name]).records
        if (
            isinstance(value, Mapping)
            and len(records) == 1
            and not typed_blocks(hints[item.name]).holds_entries
        ):
            values[key] = _published_values(records[0], value)
        elif value is not None:
            values[key] = _as_list_form(value)
    return values


def _as_list_form(value: Any) -> Any:
    """A published value in the form a scene writes: each tuple as a list.

    Parameters:
        value: A value of the camera's navigator block.

    Returns:
        ``value`` with each tuple in it, at any depth, replaced by a list.
    """
    if isinstance(value, (tuple, list)):
        return [_as_list_form(item) for item in value]
    if isinstance(value, Mapping):
        return {key: _as_list_form(item) for key, item in value.items()}
    return value


def instrument_config_effective_values(scene: Mapping[str, Any]) -> dict[str, Any]:
    """The value of each ``instrument_config`` key while the scene leaves it out.

    A key left out keeps the value of the scene camera's navigator block.

    Parameters:
        scene: A scene mapping.

    Returns:
        The camera's value of each key; empty when the camera is unknown.
    """
    try:
        block = resolve_sim_inst_config(DEFAULT_CONFIG, scene.get('instrument'))
    except ValueError:
        return {}
    values = _published_values(InstrumentConfig, dataclasses.asdict(block))
    margin = values.get('extfov_margin_vu')
    if isinstance(margin, Mapping):
        values['extfov_margin_vu'] = InheritedTable(margin, _applied_margin(block, scene))
    return values


def _applied_margin(block: Any, scene: Mapping[str, Any]) -> list[int] | None:
    """The margin that the camera applies to the scene's frame height.

    The navigator's own rule for a simulated frame picks the entry of the camera's table
    for the frame height, and takes the generic camera's table where the camera's has no
    such entry.

    Parameters:
        block: The scene camera's navigator block.
        scene: A scene mapping.

    Returns:
        The margin as ``[v, u]``; None when the scene has no frame height or no table
        has an entry for it.
    """
    size_v = scene.get('size_v')
    if isinstance(size_v, bool) or not isinstance(size_v, int):
        return None
    try:
        margin = resolve_extfov_margin(
            block.extfov_margin_vu, DEFAULT_CONFIG.camera_block('sim').extfov_margin_vu, size_v
        )
    except ValueError:
        return None
    return list(margin)


def instrument_config_unused_keys(scene: Mapping[str, Any]) -> dict[str, str] | None:
    """The ``instrument_config`` keys that the scene camera never reads.

    Parameters:
        scene: A scene mapping.

    Returns:
        The reason for each such key, keyed by its path in the block; None when the camera
        is unknown, which leaves each row as it is.
    """
    instrument = scene.get('instrument')
    try:
        block = resolve_sim_inst_config(DEFAULT_CONFIG, instrument)
    except ValueError:
        return None
    if not star_limit_noise_unread(block):
        return {}
    reason = star_limit_unread_reason(str(instrument))
    return {f'noise.{key}': reason for key in STAR_LIMIT_NOISE_KEYS}


def build_instrument_config_panel(
    scene: Callable[[], dict[str, Any]], on_edit: Callable[[BlockPanel], None]
) -> BlockPanel:
    """Build the panel of the overrides of the camera's published values, ``instrument_config``.

    Each key is left out of the scene until the operator sets it, and shows the camera's
    own value while it is left out.  A value that the validator refuses stays set, and the
    panel shows the refusal.

    Parameters:
        scene: Returns the scene being edited.
        on_edit: Called with the panel after each edit of its controls.

    Returns:
        The panel.
    """
    return BlockPanel(
        'instrument_config',
        InstrumentConfig,
        effective=instrument_config_effective_values,
        scene=scene,
        on_edit=on_edit,
        title='Published camera values (instrument_config)',
        unavailable=instrument_config_unused_keys,
    )


def technique_names(_scene: Mapping[str, Any]) -> list[str]:
    """The names an ``expected.techniques`` entry may take: the fused answer, then each technique.

    Parameters:
        _scene: A scene mapping.

    Returns:
        ``fused``, then the name of each technique the package ships, in registration order.
    """
    return [FUSED_TECHNIQUE, *(technique.name for technique in shipped_techniques())]


def build_expected_panel(
    scene: Callable[[], dict[str, Any]], on_edit: Callable[[BlockPanel], None]
) -> BlockPanel:
    """Build the panel of the navigation outcome expected by the tests, ``expected``.

    Parameters:
        scene: Returns the scene being edited.
        on_edit: Called with the panel after each edit of its controls.

    Returns:
        The panel.
    """
    return BlockPanel(
        'expected',
        Expected,
        effective=lambda _scene: {},
        scene=scene,
        on_edit=on_edit,
        title='Expected outcome (test-only)',
        choices={
            'status_reason': lambda _scene: [reason.value for reason in NavStatusReason],
            'techniques': technique_names,
        },
    )


def spk_error_unused_keys(scene: Mapping[str, Any]) -> dict[str, str]:
    """The ``spk_error`` displacement keys, while the scene leaves the reference range out.

    The displacement at an object scales with the reference range, so it is zero while
    the reference range is left out.

    Parameters:
        scene: A scene mapping.

    Returns:
        The reason for each displacement key, or an empty mapping when the scene sets
        the reference range.
    """
    block = scene.get('spk_error')
    if isinstance(block, Mapping) and block.get('reference_range_km') is not None:
        return {}
    reason = 'The displacement is zero until the reference range is set.'
    return {'dv_px': reason, 'du_px': reason}


def build_spk_error_panel(
    scene: Callable[[], dict[str, Any]], on_edit: Callable[[BlockPanel], None]
) -> BlockPanel:
    """Build the panel of the planted spacecraft-ephemeris error, ``spk_error``.

    The block's keys have fixed defaults, so the panel shows them.  It also shows a
    refusal of another key that refers to ``spk_error``, such as a body's range, which the
    parallax needs.

    Parameters:
        scene: Returns the scene being edited.
        on_edit: Called with the panel after each edit of its controls.

    Returns:
        The panel.
    """
    return BlockPanel(
        'spk_error',
        SpkError,
        effective=lambda _scene: {},
        scene=scene,
        on_edit=on_edit,
        title='Spacecraft ephemeris error',
        unavailable=spk_error_unused_keys,
        related_refusals=True,
    )


def build_real_frame_panel(
    scene: Callable[[], dict[str, Any]], on_edit: Callable[['BlockPanel'], None]
) -> BlockPanel:
    """Build the ``real_frame`` panel: the real frame of which the scene is the twin.

    The dataset is a choice from the registered datasets that hold real frames.  Clearing
    both rows removes the block, and a block with only one of them is refused with the
    reason shown.

    Parameters:
        scene: Returns the scene being edited.
        on_edit: Called with the panel after each edit of its controls.

    Returns:
        The panel.
    """
    return BlockPanel(
        'real_frame',
        RealFrame,
        effective=lambda _scene: {},
        scene=scene,
        on_edit=on_edit,
        title='Real frame (simulated twin)',
        choices={'dataset': lambda _scene: [name for name in dataset_names() if name != 'sim']},
    )


class PsfPreview:
    """A collapsible inset of the scene camera's star PSF, with its sigma and FWHM."""

    def __init__(self, *, scene: Callable[[], dict[str, Any]]) -> None:
        """Build the inset, collapsed.

        Parameters:
            scene: Returns the edited scene.
        """
        self._scene = scene
        self.group = QGroupBox('PSF preview')
        self.group.setCheckable(True)
        self.group.setChecked(False)
        psf_layout = QVBoxLayout(self.group)
        self.image_label = QLabel()
        self.image_label.setVisible(False)
        self.info_label = QLabel()
        self.info_label.setVisible(False)
        psf_layout.addWidget(self.image_label)
        psf_layout.addWidget(self.info_label)
        self.group.toggled.connect(self._on_toggled)

    def _on_toggled(self, checked: bool) -> None:
        """Show or hide the inset, and draw it when expanded."""
        self.image_label.setVisible(checked)
        self.info_label.setVisible(checked)
        if checked:
            self.refresh()

    def refresh(self) -> None:
        """Draw the scene camera's star PSF into the inset, if it is expanded."""
        if not self.group.isChecked():
            return
        scene = self._scene()
        try:
            inst_config = scene_camera_block(DEFAULT_CONFIG, scene)
        except ValueError:
            # An overlay that the schema refuses leaves the camera's own value shown.
            inst_config = resolve_sim_inst_config(DEFAULT_CONFIG, scene.get('instrument'))
        sigma = inst_config.star_psf_sigma
        size = 25
        coords = np.arange(size) - size // 2
        vv, uu = np.meshgrid(coords.astype(float), coords.astype(float), indexing='ij')
        patch = np.exp(-(vv**2 + uu**2) / (2.0 * sigma**2))
        patch_uint8 = np.ascontiguousarray((patch * 255.0).astype(np.uint8))
        qimage = QImage(
            patch_uint8.tobytes(), size, size, size, QImage.Format.Format_Grayscale8
        ).copy()
        pixmap = QPixmap.fromImage(qimage).scaled(
            96,
            96,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.FastTransformation,
        )
        self.image_label.setPixmap(pixmap)
        self.info_label.setText(f'sigma = {sigma:.2f} px    FWHM = {2.3548 * sigma:.2f} px')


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
