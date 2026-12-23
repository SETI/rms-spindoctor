"""The sim editor's body panel reaches every body key, keeps the scene valid, and shows
the renderer's values.

Qt runs headless (offscreen platform).
"""

import copy
import dataclasses
import os
from typing import Any

import numpy as np
import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

try:
    from PyQt6.QtWidgets import QApplication, QDoubleSpinBox, QPushButton, QSpinBox
except (ImportError, OSError) as exc:
    pytest.skip(f'PyQt6/QtWidgets not available: {exc}', allow_module_level=True)

from tests.spindoctor.sim.scenes import disc_body, frame_scene, lit_body
from tests.spindoctor.ui.sim_editor.sim_editor_rows import set_row

from spindoctor.sim.render.bodies.render import clear_ellipsoid_shape_caches, render_single_body
from spindoctor.sim.render.driver import render_scene
from spindoctor.sim.render.radiance.compose import place_scene_body
from spindoctor.sim.render.roll import scene_pointing
from spindoctor.sim.render.settings import resolve_render_settings
from spindoctor.sim.render.stages import RenderGrid
from spindoctor.sim.scene.declare import scene_key
from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.fields import default_limb_roughness_rms
from spindoctor.sim.scene.truth_body import DEFAULT_TRANSIT_RADIUS_PX, Body
from spindoctor.sim.scene.validate import parse_scene, validate_sim_params
from spindoctor.ui.sim_editor import CreateSimulatedImageModel
from spindoctor.ui.sim_editor.body import BODY_SUB_PANELS, body_effective_values

# A frame 100 lines by 140 samples.
_FRAME: dict[str, Any] = {'instrument': 'generic', 'size_v': 100, 'size_u': 140, 'random_seed': 1}
# An ellipsoid body that sets a key of every block the panel edits.
_FULL_BODY: dict[str, Any] = {
    'name': 'Probe',
    'center_v': 40.0,
    'center_u': 60.0,
    'semi_a_px': 20.0,
    'semi_b_px': 15.0,
    'range_km': 3.0,
    'crater_fill': 0.2,
    'photometric_law': 'minnaert',
    'minnaert_k': 0.75,
    'opposition_surge': {'amplitude': 0.5},
    'albedo_texture': {'rms': 0.1, 'spots': [{'lat_deg': 10.0, 'radius_deg': 5.0}]},
    'disc_texture': {'band_amplitude': 0.2, 'storms': [{'lon_deg': 45.0}]},
    'transits': [{'moon': {'radius_px': 3.0}, 'shadow': {'darkness': 0.5}}],
    'atmosphere': {
        'scale_height_px': 2.0,
        'tau_ref': 0.5,
        'g2': -0.3,
        'g2_fraction': 0.2,
        'axis_tilt_deg': 15.0,
        'cloud_blobs': [{'center_vu': [1.0, -2.0], 'sigma_px': 3.0, 'amplitude': 0.1}],
    },
    'nav_override': {'center_v': 41.0, 'pose_euler_deg': [1.0, 2.0, 3.0]},
    'navigable': False,
}


@pytest.fixture
def model(qapp: QApplication) -> Any:
    """A freshly constructed simulated-image editor model."""
    return CreateSimulatedImageModel()


def _loaded(model: Any, *bodies: dict[str, Any]) -> Any:
    """Load a scene with ``bodies`` and return the first body's panel."""
    model.apply_scene({**_FRAME, 'bodies': [copy.deepcopy(body) for body in bodies]})
    return model.object_tabs.body_panels[0]


def _set(row: Any, value: Any) -> None:
    """Set a row's key and give it ``value``."""
    row.set_check.setChecked(True)
    row.editor.setValue(value)


def test_the_sub_panels_hold_every_body_key_once(model: Any) -> None:
    """Each key of a body has its control in exactly one sub-panel."""
    keys = [key for _, group in BODY_SUB_PANELS for key in group]
    assert sorted(keys) == sorted(scene_key(item) for item in dataclasses.fields(Body))


def test_the_body_panel_has_no_exceptions(model: Any) -> None:
    """Every body key gets a generated control."""
    panel = _loaded(model, _FULL_BODY)
    assert [controls.exceptions for controls in panel.groups.values()] == [()] * 6


def test_a_loaded_body_saves_unchanged(model: Any) -> None:
    """Loading a body and saving it gives back the same entry."""
    panel = _loaded(model, _FULL_BODY)
    scene = copy.deepcopy(model.sim_params)
    panel.save(scene)
    assert scene['bodies'][0] == _FULL_BODY


def test_setting_every_row_writes_every_key(model: Any) -> None:
    """Checking every row writes its key at its path in the body."""
    panel = _loaded(model, {'semi_a_px': 20.0, 'semi_b_px': 15.0})
    rows = panel.rows()
    for row in rows.values():
        set_row(row)
    body = model.sim_params['bodies'][0]
    written = [path for path in rows if _value_at(body, path) is not None]
    assert written == list(rows)


def _value_at(body: dict[str, Any], path: str) -> Any:
    """The value at a dotted path of a body, or None."""
    value: Any = body
    for part in path.split('.'):
        value = value.get(part) if isinstance(value, dict) else None
    return value


def test_the_semi_axes_cannot_be_removed(model: Any) -> None:
    """A required semi-axis keeps its check box disabled while it is set."""
    panel = _loaded(model, _FULL_BODY)
    assert not panel.rows()['semi_a_px'].set_check.isEnabled()


def test_an_added_body_sets_only_its_name_range_and_semi_axes(model: Any) -> None:
    """A body added from the editor leaves every other key out."""
    model.object_tabs.add_body()
    assert sorted(model.sim_params['bodies'][0]) == ['name', 'range_km', 'semi_a_px', 'semi_b_px']


def test_an_added_body_validates(model: Any) -> None:
    """A body added from the editor gives a scene that validation accepts."""
    model.object_tabs.add_body()
    validate_sim_params(copy.deepcopy(model.sim_params))


@pytest.mark.parametrize(
    ('path', 'expected'),
    [
        ('name', 'SIM-BODY-1'),
        ('center_v', 50.0),
        ('center_u', 70.0),
        ('semi_c_px', 15.0),
        # A body without a name or range sits where one pixel spans 10 km, which is
        # 2062648.062 km at the generic frame's 1 arcsec per pixel.
        ('range_km', 2062648.062),
        ('nav_override.semi_a_px', 20.0),
        ('navigable', True),
    ],
)
def test_an_unset_row_shows_the_renderers_value(model: Any, path: str, expected: Any) -> None:
    """An unset row shows the value used by the renderer, or by the navigator."""
    panel = _loaded(model, {'semi_a_px': 20.0, 'semi_b_px': 15.0})
    assert panel.rows()[path]._shown_value() == expected


def test_an_unset_roughness_shows_the_named_bodys(model: Any) -> None:
    """An unset limb roughness shows the published roughness of the named body."""
    panel = _loaded(model, {'name': 'MIMAS', 'semi_a_px': 20.0, 'semi_b_px': 15.0})
    shown = panel.rows()['limb_roughness_rms']._shown_value()
    assert shown == pytest.approx(default_limb_roughness_rms('MIMAS'), abs=1e-5)


@pytest.mark.parametrize(('name', 'expected'), [('RHEA', 0.525), (None, 1.0)])
def test_an_unset_normal_albedo_shows_the_rendered_value(
    model: Any, name: str | None, expected: float
) -> None:
    """An unset normal albedo shows the rendered value for a named body, else 1."""
    body: dict[str, Any] = {'semi_a_px': 20.0, 'semi_b_px': 15.0}
    if name is not None:
        body['name'] = name
    panel = _loaded(model, body)
    shown = panel.rows()['normal_albedo']._shown_value()
    assert shown == pytest.approx(expected, abs=1e-3)


@pytest.mark.parametrize(
    ('law', 'minnaert_k', 'expected'),
    [('lambert', 0.5, 1.147), ('minnaert', 2.0, 1.801)],
)
def test_an_unset_normal_albedo_follows_the_law(
    model: Any, law: str, minnaert_k: float, expected: float
) -> None:
    """A phase-curve albedo is shown as the render derives it for the body's law."""
    body: dict[str, Any] = {
        'name': 'ENCELADUS',
        'semi_a_px': 20.0,
        'semi_b_px': 15.0,
        'photometric_law': law,
        'minnaert_k': minnaert_k,
    }
    panel = _loaded(model, body)
    shown = panel.rows()['normal_albedo']._shown_value()
    assert shown == pytest.approx(expected, abs=1e-2)


@pytest.mark.parametrize(
    ('body', 'path'),
    [
        ({'shape_model': 'polyhedral_mesh'}, 'crater_fill'),
        ({'shape_model': 'polyhedral_mesh'}, 'atmosphere.tau_ref'),
        ({}, 'mesh_seed'),
        ({}, 'minnaert_k'),
        ({'atmosphere': {'haze_model': 'titan'}}, 'atmosphere.tau_ref'),
    ],
)
def test_a_key_the_body_does_not_use_is_grayed_out(
    model: Any, body: dict[str, Any], path: str
) -> None:
    """A key unused by the body's shape, law, or named haze is grayed out."""
    panel = _loaded(model, {'semi_a_px': 20.0, 'semi_b_px': 15.0, **body})
    assert panel.rows()[path].unavailable is not None


def test_a_retained_empty_block_can_be_removed_while_unused(model: Any) -> None:
    """The Remove block button of a retained empty block stays enabled when its keys are unused."""
    panel = _loaded(
        model,
        {
            'semi_a_px': 20.0,
            'semi_b_px': 15.0,
            'shape_model': 'polyhedral_mesh',
            'opposition_surge': {},
        },
    )
    controls = next(c for c in panel.groups.values() if 'opposition_surge' in c.nested)
    group = controls._groups['opposition_surge']
    button = group.findChild(QPushButton)
    assert button is not None
    assert button.isEnabled()
    button.click()
    assert 'opposition_surge' not in model.sim_params['bodies'][0]


def test_a_mesh_switch_keeps_a_set_crater_key(model: Any) -> None:
    """Switching to a mesh keeps a set ellipsoid key, which the panel then refuses."""
    panel = _loaded(model, {'semi_a_px': 20.0, 'semi_b_px': 15.0, 'crater_fill': 0.2})
    row = panel.rows()['shape_model']
    row.set_check.setChecked(True)
    row.editor.setCurrentText('polyhedral_mesh')
    model._updater.immediate_update()
    assert 'crater_fill' in panel.refusal.text()


def test_the_crater_radii_cannot_cross(model: Any) -> None:
    """The largest crater radius stops above the smallest."""
    panel = _loaded(model, {'semi_a_px': 20.0, 'semi_b_px': 15.0})
    rows = panel.rows()
    _set(rows['crater_min_radius'], 0.2)
    _set(rows['crater_max_radius'], rows['crater_max_radius'].editor.minimum())
    validate_sim_params(copy.deepcopy(model.sim_params))


def test_the_crater_radii_may_differ_by_one_displayed_unit(model: Any) -> None:
    """The smallest radius may rise to one displayed unit below the largest."""
    base = {'semi_a_px': 20.0, 'semi_b_px': 15.0}
    panel = _loaded(model, {**base, 'crater_min_radius': 0.05, 'crater_max_radius': 0.055})
    low_box = panel.rows()['crater_min_radius'].editor
    assert low_box.maximum() == pytest.approx(0.054)


def test_a_cloud_without_an_offset_starts_at_the_body_center(model: Any) -> None:
    """Checking a cloud's unset offset row makes the body center explicit."""
    cloud = {'sigma_px': 3.0, 'amplitude': 0.1}
    panel = _loaded(
        model, {'semi_a_px': 20.0, 'semi_b_px': 15.0, 'atmosphere': {'cloud_blobs': [cloud]}}
    )
    atmosphere = panel.groups['Atmosphere'].nested['atmosphere']
    row = atmosphere.lists['cloud_blobs'].entry_controls[0].rows['center_vu']
    row.set_check.setChecked(True)
    assert row.value() == [0.0, 0.0]


def test_loading_another_radius_pair_shows_both_radii(model: Any) -> None:
    """A second load into the same panel shows its radii, not ones clipped by the first."""
    base = {'semi_a_px': 20.0, 'semi_b_px': 15.0}
    panel = _loaded(model, {**base, 'crater_min_radius': 0.02, 'crater_max_radius': 0.04})
    panel.load({'bodies': [{**base, 'crater_min_radius': 0.06, 'crater_max_radius': 0.08}]})
    assert panel.rows()['crater_min_radius'].editor.value() == pytest.approx(0.06)


def test_a_cleared_crater_radius_shows_the_default(model: Any) -> None:
    """Clearing the smallest radius shows the renderer's default, not a clipped value."""
    base = {'semi_a_px': 20.0, 'semi_b_px': 15.0, 'crater_max_radius': 0.04}
    panel = _loaded(model, {**base, 'crater_min_radius': 0.02})
    panel.rows()['crater_min_radius'].set_check.setChecked(False)
    model._updater.immediate_update()
    assert panel.rows()['crater_min_radius'].editor.value() == pytest.approx(0.05)


def test_a_mesh_body_cannot_add_a_disc_storm(model: Any) -> None:
    """The mesh shape ignores the disc texture, so the Add button of its storm list is disabled."""
    panel = _loaded(model, {'semi_a_px': 20.0, 'semi_b_px': 15.0, 'shape_model': 'polyhedral_mesh'})
    storms = panel.groups['Textures'].nested['disc_texture'].lists['storms']
    assert storms.add_button.isEnabled() is False


def test_an_added_transit_validates(model: Any) -> None:
    """A transit added with the add button has a shadow, which validation needs."""
    panel = _loaded(model, {'semi_a_px': 20.0, 'semi_b_px': 15.0})
    panel.groups['Textures'].lists['transits'].add_button.click()
    panel.save(model.sim_params)
    transits = model.sim_params['bodies'][0]['transits']
    assert transits == [{'shadow': {'radius_px': DEFAULT_TRANSIT_RADIUS_PX}}]
    validate_sim_params(copy.deepcopy(model.sim_params))


def test_a_pose_edit_writes_three_angles(model: Any) -> None:
    """The pose control writes a list of three angles."""
    panel = _loaded(model, {'semi_a_px': 20.0, 'semi_b_px': 15.0, 'shape_model': 'polyhedral_mesh'})
    row = panel.rows()['pose_euler_deg']
    row.set_check.setChecked(True)
    for box, angle in zip(row.editor.items, (10.0, 20.0, 30.0), strict=True):
        box.setValue(angle)
    assert model.sim_params['bodies'][0]['pose_euler_deg'] == [10.0, 20.0, 30.0]


def test_editing_one_angle_keeps_the_others_as_loaded(model: Any) -> None:
    """An angle finer than the control shows survives the edit of another angle."""
    panel = _loaded(
        model,
        {
            'semi_a_px': 20.0,
            'semi_b_px': 15.0,
            'shape_model': 'polyhedral_mesh',
            'pose_euler_deg': [10.0, 35.04, 0.0],
        },
    )
    panel.rows()['pose_euler_deg'].editor.items[0].setValue(12.0)
    assert model.sim_params['bodies'][0]['pose_euler_deg'] == [12.0, 35.04, 0.0]


def _rename(panel: Any, text: str) -> None:
    """Type a body name and finish the edit."""
    row = panel.rows()['name']
    row.set_check.setChecked(True)
    row.editor.setText(text)
    row.editor.editingFinished.emit()


def test_a_duplicate_name_is_put_back(model: Any) -> None:
    """A finished rename to another body's name, in any case, leaves the name as it was."""
    _loaded(model, {**_FULL_BODY, 'name': 'Body1'}, {**_FULL_BODY, 'name': 'Body2', 'range_km': 4})
    _rename(model.object_tabs.body_panels[1], 'body1')
    assert model.sim_params['bodies'][1]['name'] == 'Body2'


def test_a_put_back_name_says_why(model: Any) -> None:
    """Putting a name back says so in the status bar."""
    _loaded(model, {**_FULL_BODY, 'name': 'Body1'}, {**_FULL_BODY, 'name': 'Body2', 'range_km': 4})
    _rename(model.object_tabs.body_panels[1], 'Body1')
    assert 'Name put back' in model.statusBar().currentMessage()


def test_a_rename_retitles_the_tab(model: Any) -> None:
    """A finished rename shows the new name on the body's tab."""
    panel = _loaded(model, _FULL_BODY)
    _rename(panel, 'Enceladus')
    assert (
        model.object_tabs.tab_widget.tabText(model.object_tabs.tab_index('body', 0)) == 'Enceladus'
    )


def test_spk_error_shows_a_missing_range_in_the_body_panel(model: Any) -> None:
    """With an ephemeris error, a body without a range shows the refusal in its panel."""
    model.apply_scene(
        {
            **_FRAME,
            'spk_error': {'dv_px': 1.0},
            'bodies': [{'semi_a_px': 20.0, 'semi_b_px': 15.0}],
        }
    )
    assert 'range_km' in model.object_tabs.body_panels[0].refusal.text()


def test_every_body_number_at_either_end_validates(model: Any) -> None:
    """Each number of an ellipsoid body, outside its nested blocks, set to its smallest or
    largest value gives a scene that validation accepts."""
    panel = _loaded(model, {'semi_a_px': 20.0, 'semi_b_px': 15.0})
    refused: list[str] = []
    for path, row in panel.rows().items():
        if '.' in path or row.unavailable is not None:
            continue
        if not isinstance(row.editor, QSpinBox | QDoubleSpinBox):
            continue
        before = copy.deepcopy(model.sim_params['bodies'][0])
        for end in ('minimum', 'maximum'):
            row.set_check.setChecked(True)
            row.editor.setValue(getattr(row.editor, end)())
            try:
                validate_sim_params(copy.deepcopy(model.sim_params))
            except Exception as error:
                refused.append(f'{path} at its {end}: {error}')
        panel._load_body(before)
        model.sim_params['bodies'][0] = before
    assert refused == []


def test_a_refusal_blanks_an_unset_row(model: Any) -> None:
    """A refusal shown for the body blanks a row whose renderer's value is unknown."""
    panel = _loaded(model, {'semi_a_px': 20.0, 'semi_b_px': 15.0})
    assert panel.rows()['center_v']._shown_value() == 50.0
    panel.show_refusal(SimSceneValidationError('scene: bodies[0].semi_a_px: refused'))
    assert panel.rows()['center_v'].editor.text() == ''


def test_a_transit_that_lacks_a_moon_and_a_shadow_is_marked(model: Any) -> None:
    """Turning off the shadow of a transit marks its entry, with the reason in the tooltip."""
    panel = _loaded(model, {'semi_a_px': 20.0, 'semi_b_px': 15.0})
    transits = panel.groups['Textures'].lists['transits']
    transits.add_button.click()
    transits.entry_controls[0].all_rows()['shadow.radius_px'].set_check.setChecked(False)
    model.display.update_image()
    group = transits._groups[0]
    assert group.styleSheet() != ''
    assert 'a transit needs a moon, a shadow, or both' in group.toolTip()


def test_a_refusal_clears_the_range_info(model: Any) -> None:
    """The size beside the range is cleared while the scene is refused."""
    panel = _loaded(model, {'semi_a_px': 40.0, 'semi_b_px': 40.0, 'range_km': 1e6})
    assert panel.range_info.text() != ''
    panel.show_refusal(SimSceneValidationError('scene: bodies[0].range_km: refused'))
    assert panel.range_info.text() == ''


def test_a_named_bodys_range_shows_its_diameter_and_scale(model: Any) -> None:
    """A body in the body-shape table shows its diameter in pixels at its range."""
    # The generic frame spans 1 arcsec per pixel, so 1e6 km gives 4.848 km per pixel, and
    # Mimas's mean table radius of 198.4 km gives a diameter of 81.83 pixels.
    panel = _loaded(model, {'name': 'MIMAS', 'semi_a_px': 40.0, 'semi_b_px': 40.0, 'range_km': 1e6})
    assert panel.range_info.text() == 'diameter 81.83 px, 4.848 km per pixel'


def test_an_unnamed_bodys_range_shows_the_scale(model: Any) -> None:
    """A body outside the table shows the km per pixel at its range."""
    panel = _loaded(model, {'semi_a_px': 40.0, 'semi_b_px': 40.0, 'range_km': 1e6})
    assert panel.range_info.text() == '4.848 km per pixel'


def test_an_unset_range_of_a_named_body_shows_the_resolved_range(model: Any) -> None:
    """The unset range shows the range at which the table's mean radius spans the mean semi-axis."""
    panel = _loaded(model, {'name': 'MIMAS', 'semi_a_px': 40.0, 'semi_b_px': 40.0})
    # The mean of 207.8, 196.7, and 190.6 km over 40 pixels at 1 arcsec per pixel.
    mean_km = (207.8 + 196.7 + 190.6) / 3.0
    assert panel.rows()['range_km']._shown_value() == pytest.approx(mean_km / 40 / 4.848137e-6)


def test_the_range_info_follows_the_range(model: Any) -> None:
    """Editing the range changes the km per pixel at the next redraw."""
    panel = _loaded(model, {'semi_a_px': 40.0, 'semi_b_px': 40.0, 'range_km': 1e6})
    _set(panel.rows()['range_km'], 2e6)
    panel.show_effective(model.sim_params)
    assert panel.range_info.text() == '9.696 km per pixel'


def _crescent_scene(body: dict[str, Any], *, size: int, oversample: int | None) -> dict[str, Any]:
    """A scene of one body lit at 150 degrees of phase, on a frame of ``size`` pixels."""
    extra: dict[str, Any] = {} if oversample is None else {'oversample': oversample}
    return frame_scene(
        size=size,
        bodies=[body],
        sun={'illumination_angle': 0.0, 'phase_angle': 150.0},
        **extra,
    )


def _drawn_sum(body: dict[str, Any], *, size: int, factor: int) -> float:
    """The light of the body drawn alone on a grid ``factor`` times finer, lit at 150 degrees."""
    clear_ellipsoid_shape_caches()
    image = np.zeros((size * factor, size * factor))
    on_grid = {
        key: value * factor if key.startswith(('center_', 'semi_')) else value
        for key, value in body.items()
    }
    render_single_body(
        image,
        lit_body(on_grid, illumination_angle=0.0, phase_angle=150.0),
        0.0,
        shift_u=0.0,
        body_streams_seed=7,
        grid=RenderGrid((size, size), factor),
    )
    return float(image.sum())


@pytest.mark.parametrize(
    ('size', 'oversample'),
    [(64, None), (65, None), (64, 2)],
    ids=['even-frame', 'odd-frame', 'finer-grid'],
)
def test_the_shown_normal_albedo_draws_the_image_the_unset_albedo_draws(
    size: int, oversample: int | None
) -> None:
    """Setting the displayed normal albedo of a rough RHEA leaves its light as it was."""
    body = disc_body(size / 2.0, size / 2.0, 20.0, name='RHEA', anti_aliasing=0.0)
    shown = body_effective_values(_crescent_scene(body, size=size, oversample=oversample), 0)[
        'normal_albedo'
    ]
    factor = 1 if oversample is None else oversample
    unset = _drawn_sum(body, size=size, factor=factor)
    assert _drawn_sum({**body, 'normal_albedo': shown}, size=size, factor=factor) == pytest.approx(
        unset, rel=1e-6
    )


def _composed_sum(scene: dict[str, Any]) -> float:
    """The light of the scene's first body, placed and drawn alone as the render composes it."""
    typed = parse_scene(scene)
    grid = resolve_render_settings(typed, preview=False).grid
    pointing = scene_pointing(typed, grid)
    placed = place_scene_body(typed, 0, grid=grid, preview=False, pointing=pointing)
    clear_ellipsoid_shape_caches()
    image = np.zeros(grid.shape)
    render_single_body(
        image,
        placed.body,
        pointing.shift_v,
        shift_u=pointing.shift_u,
        body_streams_seed=7,
        grid=grid,
        roll_deg=pointing.roll_deg,
    )
    return float(image.sum())


@pytest.mark.parametrize(
    ('size', 'body_keys', 'scene_keys'),
    [
        (64, {'anti_aliasing': 0.0}, {'offset_rotation_deg': 45.0}),
        (64, {'anti_aliasing': 0.0}, {'offset_v': 0.4, 'offset_u': -0.3}),
        (128, {'anti_aliasing': 0.0, 'atmosphere': {'haze_model': 'titan'}}, {}),
    ],
    ids=['rolled', 'offset', 'named-haze'],
)
def test_the_shown_normal_albedo_draws_the_light_the_render_composes(
    size: int, body_keys: dict[str, Any], scene_keys: dict[str, Any]
) -> None:
    """The shown albedo of a rolled, offset, or hazy RHEA leaves the composed light as it was."""
    body = disc_body(size / 2.0, size / 2.0, 20.0, name='RHEA', **body_keys)
    scene = _crescent_scene(body, size=size, oversample=None) | scene_keys
    shown = body_effective_values(scene, 0)['normal_albedo']
    stated = _crescent_scene({**body, 'normal_albedo': shown}, size=size, oversample=None)
    assert _composed_sum(stated | scene_keys) == pytest.approx(_composed_sum(scene), rel=1e-6)


@pytest.mark.parametrize(
    ('radius', 'keys'),
    [
        (20.0, {'shape_model': 'polyhedral_mesh', 'mesh_lumpiness': 0.3}),
        (4.0, {}),
        (20.0, {'limb_relief_rms': 0.03, 'limb_relief_corr_deg': 5.0}),
    ],
    ids=['mesh', 'small-body', 'limb-relief'],
)
def test_a_normal_albedo_the_editor_cannot_reproduce_is_not_shown(
    radius: float, keys: dict[str, Any]
) -> None:
    """The editor leaves out the normal albedo of a mesh, a small body, and a relief body."""
    body = disc_body(32.0, 32.0, radius, name='RHEA', **keys)
    values = body_effective_values(_crescent_scene(body, size=64, oversample=None), 0)
    assert 'normal_albedo' not in values


def _saturn_scene(filter_name: str, phase: float = 30.0) -> dict[str, Any]:
    """A Saturn that states no law and no albedo, seen through a filter at a phase."""
    body = {
        'name': 'SATURN',
        'center_v': 50.0,
        'center_u': 70.0,
        'semi_a_px': 20.0,
        'semi_b_px': 22.0,
    }
    return {
        **_FRAME,
        'instrument': 'coiss_nac',
        'bodies': [body],
        'sun': {'phase_angle': phase},
        'detector': {'filter': filter_name},
    }


def test_the_editor_shows_the_law_and_exponent_saturn_is_drawn_with() -> None:
    """SATURN with no law and no albedo set shows the law and exponent of its scene filter."""
    shown = body_effective_values(_saturn_scene('CL1+GRN'), 0)
    assert shown['photometric_law'] == 'minnaert'
    assert shown['minnaert_k'] == pytest.approx(0.85)


def test_the_editor_shows_no_law_for_saturn_in_a_filter_without_a_curve() -> None:
    """A filter with no curve leaves the law and exponent out, as the render refuses the disc."""
    shown = body_effective_values(_saturn_scene('P0+GRN'), 0)
    assert 'photometric_law' not in shown


def _refused_saturn_row(model: Any, scene: dict[str, Any], key: str) -> Any:
    """The row of a Saturn disc that the render refuses, after the editor shows the refusal."""
    model.apply_scene(scene)
    panel = model.object_tabs.body_panels[0]
    panel.show_effective(model.sim_params)
    with pytest.raises(SimSceneValidationError) as caught:
        render_scene(model.sim_params, ignore_offset=True, preview=True)
    panel.show_refusal(caught.value)
    return next(c.rows[key] for c in panel.groups.values() if key in c.rows)


def _shown(row: Any) -> str:
    """The text a row displays."""
    editor = row.editor
    return str(editor.currentText() if hasattr(editor, 'currentText') else editor.text())


_REFUSED_SCENES = [_saturn_scene('P0+GRN'), _saturn_scene('CL1+CL2', phase=10.0)]
_REFUSED_IDS = ['unmeasured_filter', 'unmeasured_phase']


@pytest.mark.parametrize('scene', _REFUSED_SCENES, ids=_REFUSED_IDS)
@pytest.mark.parametrize('key', ['photometric_law', 'minnaert_k', 'normal_albedo'])
def test_the_panel_keeps_blank_rows_for_a_saturn_disc_the_render_refuses(
    model: Any, scene: dict[str, Any], key: str
) -> None:
    """The render refuses the disc, so its law and exponent rows stay blank, not defaulted."""
    assert _shown(_refused_saturn_row(model, scene, key)) == ''


@pytest.mark.parametrize('scene', _REFUSED_SCENES, ids=_REFUSED_IDS)
@pytest.mark.parametrize('key', ['photometric_law', 'minnaert_k', 'normal_albedo'])
def test_checking_a_blank_row_of_a_refused_saturn_waits_for_a_value(
    model: Any, scene: dict[str, Any], key: str
) -> None:
    """Checking a blank row writes no fallback and keeps it blank until a value is typed."""
    row = _refused_saturn_row(model, scene, key)
    row.set_check.setChecked(True)
    assert row.value() is None
    assert _shown(row) == ''


def test_a_refusal_of_another_key_does_not_blank_the_photometry_rows(model: Any) -> None:
    """Only the photometry refusal of the body blanks its law row."""
    model.apply_scene(_saturn_scene('CL1+GRN'))
    panel = model.object_tabs.body_panels[0]
    panel.show_effective(model.sim_params)
    panel.show_refusal(SimSceneValidationError('scene: bodies[0].center_v: refused'))
    row = next(
        c.rows['photometric_law'] for c in panel.groups.values() if 'photometric_law' in c.rows
    )
    assert _shown(row) != ''


def test_the_panel_blanks_the_photometry_rows_from_the_scene_before_any_preview(model: Any) -> None:
    """Removing the only override of a refused Saturn blanks its rows, and fixing the filter
    shows their values again, with no preview in between."""
    scene = _saturn_scene('P0+GRN')
    scene['bodies'][0]['normal_albedo'] = 0.5
    model.apply_scene(scene)
    panel = model.object_tabs.body_panels[0]
    panel.show_effective(model.sim_params)
    rows = {key: row for c in panel.groups.values() for key, row in c.rows.items()}
    rows['normal_albedo'].set_check.setChecked(False)
    rows['minnaert_k'].set_check.setChecked(True)
    assert rows['minnaert_k'].value() is None
    model.sim_params['detector']['filter'] = 'CL1+GRN'
    rows['minnaert_k'].set_check.setChecked(False)
    panel.show_effective(model.sim_params)
    assert _shown(rows['minnaert_k']) != ''


def test_a_refused_saturn_keeps_blank_rows_while_another_key_stops_the_scene_parsing(
    model: Any,
) -> None:
    """With an unmeasured filter and a transit that lacks a shadow, a Saturn that states
    none of the three photometry keys keeps its rows blank, so checking the law writes no
    default."""
    scene = _saturn_scene('P0+GRN')
    scene['bodies'][0]['normal_albedo'] = 0.5
    model.apply_scene(scene)
    panel = model.object_tabs.body_panels[0]
    panel.show_effective(model.sim_params)
    transits = panel.groups['Textures'].lists['transits']
    transits.add_button.click()
    transits.entry_controls[0].all_rows()['shadow.radius_px'].set_check.setChecked(False)
    rows = {key: row for c in panel.groups.values() for key, row in c.rows.items()}
    rows['normal_albedo'].set_check.setChecked(False)
    model.display.update_image()
    assert _shown(rows['photometric_law']) == ''
    rows['photometric_law'].set_check.setChecked(True)
    assert rows['photometric_law'].value() is None
