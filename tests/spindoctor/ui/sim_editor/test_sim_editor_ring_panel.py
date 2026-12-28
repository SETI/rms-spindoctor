"""The sim editor's ring panels reach every ring key, keep the scene valid, and show the
renderer's values.

Qt runs headless (offscreen platform).
"""

import copy
import dataclasses
import os
from typing import Any

import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

try:
    from PyQt6.QtWidgets import QApplication, QPushButton
except (ImportError, OSError) as exc:
    pytest.skip(f'PyQt6/QtWidgets not available: {exc}', allow_module_level=True)

from tests.spindoctor.ui.sim_editor.sim_editor_rows import set_row

from spindoctor.sim.instruments.resolvers import resolve_frame_rad_per_px
from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.idealized_ring import RING_SHAPE_KEYS
from spindoctor.sim.scene.truth_ring import RingFeature
from spindoctor.sim.scene.validate import validate_sim_params
from spindoctor.sim.shared.ring_projection import RingProjection, ring_planet_rotation_z_deg
from spindoctor.ui.sim_editor import CreateSimulatedImageModel
from spindoctor.ui.sim_editor.ring import RING_FEATURE_SUB_PANELS, ring_planet_choices

# A frame 100 lines by 140 samples.
_FRAME: dict[str, Any] = {'instrument': 'generic', 'size_v': 100, 'size_u': 140, 'random_seed': 1}
# A ring system that sets a key of every block its panels edit.
_FULL_RING_SYSTEM: dict[str, Any] = {
    'geometry': {'opening_deg_obs': 30.0, 'center_v': 40.0},
    'range_km': 5.0e5,
    'azimuthal': {
        'spokes': {
            'count': 3,
            'r_inner_km': 30.0,
            'r_outer_km': 45.0,
            'contrast': 0.2,
            'width_deg': 5.0,
        }
    },
    'moonlets': [{'a_km': 40.0, 'lam_deg': 10.0, 'amplitude': 1.0}],
    'features': [
        {
            'name': 'Inner',
            'kind': 'ramp',
            'tau': 1.0,
            'width_km': 6.0,
            'side': 'in',
            'albedo': 0.4,
            'orbit': {'a_km': 30.0, 'ae_km': 2.0, 'modes': [{'m': 2, 'amp_km': 1.0}]},
            'orbit_error': {'delta_a_km': 1.0},
            'declared_orbit_sigma': {'sigma_a_km': 0.5},
        },
        {'name': 'Outer', 'kind': 'edge', 'tau': 0.5, 'orbit': {'a_km': 50.0}},
    ],
}


@pytest.fixture
def model(qapp: QApplication) -> Any:
    """A freshly constructed simulated-image editor model."""
    return CreateSimulatedImageModel()


def _loaded(model: Any, ring_system: dict[str, Any], **scene: Any) -> Any:
    """Load a scene with ``ring_system`` and return the first feature's panel."""
    model.apply_scene({**_FRAME, **scene, 'ring_system': copy.deepcopy(ring_system)})
    return model.object_tabs.ring_panels[0]


def _planet_body(ring_system: dict[str, Any]) -> dict[str, Any]:
    """The planet body that the rules require at the center of ``ring_system``.

    It states its own normal albedo, since Saturn's measured photometry covers no phase below
    3.6 degrees.
    """
    geometry = ring_system['geometry']
    return {
        'name': 'SATURN',
        'center_v': geometry.get('center_v', 50.0),
        'center_u': geometry.get('center_u', 70.0),
        'semi_a_km': 5.0,
        'semi_b_km': 5.0,
        'semi_c_km': 5.0,
        'sub_observer_lat_deg': geometry['opening_deg_obs'],
        'rotation_z': (180.0 - geometry.get('node_deg', 0.0)) % 360.0,
        'normal_albedo': 0.5,
        **({'range_km': ring_system['range_km']} if 'range_km' in ring_system else {}),
    }


def _loaded_with_planet(model: Any, ring_system: dict[str, Any], **scene: Any) -> Any:
    """Load ``ring_system`` with its planet stated and the planet's body, as a valid scene.

    Returns the first feature's panel.
    """
    return _loaded(
        model,
        {**ring_system, 'planet': 'SATURN'},
        bodies=[_planet_body(ring_system)],
        **scene,
    )


def _set(row: Any, value: Any) -> None:
    """Set a row's key and give it ``value``."""
    row.set_check.setChecked(True)
    row.editor.setValue(value)


def test_the_sub_panels_hold_every_feature_key_once(model: Any) -> None:
    """Each key of a feature of any kind has its control in exactly one sub-panel."""
    keys = [key for _, group in RING_FEATURE_SUB_PANELS for key in group]
    expected = [item.name for item in dataclasses.fields(RingFeature)] + list(RING_SHAPE_KEYS)
    assert sorted(keys) == sorted(expected)


def test_the_ring_panels_have_no_exceptions(model: Any) -> None:
    """Every key of a feature and of the ring system has a generated control."""
    panel = _loaded(model, _FULL_RING_SYSTEM)
    controls = [group for _, group in panel.groups] + [model.object_tabs.ring_system_panel.controls]
    assert [key for group in controls for key in group.exceptions] == []


def test_a_loaded_ring_system_saves_unchanged(model: Any) -> None:
    """Loading a ring system and saving every ring panel writes it back as loaded."""
    _loaded(model, _FULL_RING_SYSTEM)
    for panel in [*model.object_tabs.ring_panels, model.object_tabs.ring_system_panel]:
        panel.save(model.sim_params)
    assert model.sim_params['ring_system'] == _FULL_RING_SYSTEM


def test_the_ring_system_page_is_on_the_first_feature_only(model: Any) -> None:
    """The ring system's page is a sub-panel of the first feature's tab alone."""
    _loaded(model, _FULL_RING_SYSTEM)
    titles = [
        [panel.pages.tabText(page) for page in range(panel.pages.count())]
        for panel in model.object_tabs.ring_panels
    ]
    assert titles == [
        ['Feature', 'Orbit', 'Errors', 'Structure', 'Ring system'],
        ['Feature', 'Orbit', 'Errors', 'Structure'],
    ]


def test_an_added_ring_sets_only_its_required_keys(model: Any) -> None:
    """A ring added with the add button sets its name, its range, and the keys a ringlet needs.

    The range puts one ring-plane pixel at about 1 km, rounded to 0.1 km so that the range
    controls show it exactly.
    """
    model.apply_scene(dict(_FRAME))
    model.object_tabs.add_ring()
    assert model.sim_params['ring_system'] == {
        'geometry': {'opening_deg_obs': 90.0},
        'range_km': round(1.0 / resolve_frame_rad_per_px('generic', 1), 1),
        'features': [
            {
                'name': 'Ring1',
                'kind': 'ringlet',
                'tau': 1.0,
                'width_km': 20.0,
                'orbit': {'a_km': 100.0},
            }
        ],
    }


def test_an_added_ring_is_refused_until_the_planet_is_set(model: Any) -> None:
    """A ring added with the add button leaves its planet unset, and validation refuses it."""
    model.apply_scene(dict(_FRAME))
    model.object_tabs.add_ring()
    with pytest.raises(SimSceneValidationError, match=r'ring_system\.planet: is required'):
        validate_sim_params(copy.deepcopy(model.sim_params))


def test_an_added_ring_shows_the_refusal_on_the_planet_setting(model: Any) -> None:
    """The ring system's page shows the refusal of the missing planet."""
    model.apply_scene(dict(_FRAME))
    model.object_tabs.add_ring()
    model.display.update_image()
    assert 'ring_system.planet' in model.object_tabs.ring_system_panel.refusal.text()


def test_an_added_ring_validates_once_its_planet_and_range_are_set(model: Any) -> None:
    """A ring added with the add button gives a valid scene once its planet is stated."""
    ring_system = {'geometry': {'opening_deg_obs': 90.0}, 'range_km': 1.0e6}
    model.apply_scene({**_FRAME, 'bodies': [_planet_body(ring_system)]})
    model.object_tabs.add_ring()
    model.sim_params['ring_system'].update(planet='SATURN', range_km=1.0e6)
    validate_sim_params(copy.deepcopy(model.sim_params))


@pytest.mark.parametrize(
    ('index', 'path', 'expected'),
    [(1, 'name', 'RING-FEATURE-2'), (1, 'side', 'in')],
)
def test_an_unset_feature_row_shows_the_renderers_value(
    model: Any, index: int, path: str, expected: Any
) -> None:
    """An unset feature row shows the value used by the renderer."""
    unnamed = copy.deepcopy(_FULL_RING_SYSTEM)
    del unnamed['features'][1]['name']
    _loaded_with_planet(model, unnamed)
    model.display.update_image()
    row = model.object_tabs.ring_panels[index].rows()[path]
    assert row._shown_value() == expected


def test_an_unset_center_shows_the_frame_center(model: Any) -> None:
    """The ring system's unset center shows the frame center, even on a refused scene."""
    refused = copy.deepcopy(_FULL_RING_SYSTEM)
    refused['features'][1]['width_km'] = 3.0
    _loaded(model, refused)
    row = model.object_tabs.ring_system_panel.controls.all_rows()['geometry.center_u']
    assert row.editor.value() == pytest.approx(70.0)


def test_a_shape_key_the_kind_does_not_take_is_grayed_out(model: Any) -> None:
    """An edge feature's width row is grayed out, with the kinds that take it."""
    _loaded(model, _FULL_RING_SYSTEM)
    row = model.object_tabs.ring_panels[1].rows()['width_km']
    assert row.unavailable == (
        'The edge kind does not take this key. Kinds that take it: ringlet, gap, ramp.'
    )


def test_a_kind_switch_keeps_a_set_shape_key(model: Any) -> None:
    """Switching a ramp to an edge keeps its width set, and the refusal shows it."""
    panel = _loaded(model, _FULL_RING_SYSTEM)
    panel.rows()['kind'].editor.setCurrentText('edge')
    model.display.update_image()
    assert 'width_km' in panel.refusal.text()


def test_a_set_key_the_kind_does_not_take_can_be_cleared(model: Any) -> None:
    """A required shape key that the new kind does not take keeps its check box enabled."""
    panel = _loaded(model, _FULL_RING_SYSTEM)
    panel.rows()['kind'].editor.setCurrentText('edge')
    assert panel.rows()['width_km'].set_check.isEnabled()


def test_a_kind_switch_writes_only_the_kind(model: Any) -> None:
    """Switching a kind leaves the new kind's required keys for the operator to set."""
    _loaded(model, _FULL_RING_SYSTEM)
    model.object_tabs.ring_panels[1].rows()['kind'].editor.setCurrentText('wave')
    assert 'wavelength_km' not in model.sim_params['ring_system']['features'][1]


def test_the_eccentric_amplitude_stays_below_the_semimajor_axis(model: Any) -> None:
    """The largest eccentric amplitude offered gives a closed orbit."""
    panel = _loaded_with_planet(model, _FULL_RING_SYSTEM)
    row = panel.rows()['orbit.ae_km']
    row.editor.setValue(row.editor.maximum())
    validate_sim_params(copy.deepcopy(model.sim_params))


def test_the_eccentric_amplitude_bound_is_the_row_precision(model: Any) -> None:
    """The amplitude may come within the row's smallest increment of the semimajor axis."""
    panel = _loaded_with_planet(model, _FULL_RING_SYSTEM)
    rows = panel.rows()
    a = rows['orbit.a_km'].editor.value()
    precision = 10.0 ** -rows['orbit.ae_km'].editor.decimals()
    assert rows['orbit.ae_km'].editor.maximum() == pytest.approx(a - precision)


def test_the_eccentric_amplitude_bound_follows_a_finer_loaded_axis(model: Any) -> None:
    """A loaded semimajor axis finer than its control shows bounds the amplitude below it."""
    system = copy.deepcopy(_FULL_RING_SYSTEM)
    system['features'][0]['orbit']['a_km'] = 29.996
    panel = _loaded_with_planet(model, system)
    row = panel.rows()['orbit.ae_km']
    row.editor.setValue(row.editor.maximum())
    validate_sim_params(copy.deepcopy(model.sim_params))


def test_the_amplitude_error_bound_follows_the_drawn_sum(model: Any) -> None:
    """The largest amplitude error offered keeps the drawn amplitude below the axis when the
    difference that bounds it rounds onto the control's grid."""
    system = copy.deepcopy(_FULL_RING_SYSTEM)
    system['features'][0]['orbit'] = {'a_km': 30.0, 'ae_km': 25.4}
    system['features'][0]['orbit_error'] = {'delta_ae_km': 0.0}
    panel = _loaded_with_planet(model, system)
    row = panel.rows()['orbit_error.delta_ae_km']
    row.editor.setValue(row.editor.maximum())
    validate_sim_params(copy.deepcopy(model.sim_params))


def test_the_semimajor_axis_stays_above_the_eccentric_amplitude(model: Any) -> None:
    """The smallest semimajor axis offered gives a closed orbit."""
    panel = _loaded_with_planet(model, _FULL_RING_SYSTEM)
    row = panel.rows()['orbit.a_km']
    row.editor.setValue(row.editor.minimum())
    validate_sim_params(copy.deepcopy(model.sim_params))


def test_the_orbit_error_keeps_the_semimajor_axis_positive(model: Any) -> None:
    """The most negative semimajor-axis error offered keeps the drawn orbit valid."""
    panel = _loaded_with_planet(model, _FULL_RING_SYSTEM)
    row = panel.rows()['orbit_error.delta_a_km']
    row.editor.setValue(row.editor.minimum())
    validate_sim_params(copy.deepcopy(model.sim_params))


def test_the_orbit_error_keeps_the_eccentric_amplitude_below_the_axis(model: Any) -> None:
    """The largest eccentric-amplitude error offered keeps the drawn orbit closed."""
    panel = _loaded_with_planet(model, _FULL_RING_SYSTEM)
    _set(panel.rows()['orbit_error.delta_ae_km'], 1.0e6)
    validate_sim_params(copy.deepcopy(model.sim_params))


def test_the_spoke_radii_cannot_cross(model: Any) -> None:
    """The spokes' inner radius stops below their outer radius."""
    _loaded_with_planet(model, _FULL_RING_SYSTEM)
    row = model.object_tabs.ring_system_panel.controls.all_rows()['azimuthal.spokes.r_inner_km']
    row.editor.setValue(row.editor.maximum())
    validate_sim_params(copy.deepcopy(model.sim_params))


def test_the_outer_spoke_radius_stays_above_a_large_inner_radius(model: Any) -> None:
    """At a radius of tens of thousands of km the outer spoke radius stops above the
    inner one, where a fixed rounding tolerance is finer than the arithmetic."""
    system = copy.deepcopy(_FULL_RING_SYSTEM)
    system['azimuthal']['spokes'].update({'r_inner_km': 70000.0002, 'r_outer_km': 80000.0})
    _loaded_with_planet(model, system)
    row = model.object_tabs.ring_system_panel.controls.all_rows()['azimuthal.spokes.r_outer_km']
    row.editor.setValue(row.editor.minimum())
    validate_sim_params(copy.deepcopy(model.sim_params))


def test_a_loaded_orbit_is_not_clipped_by_the_previous_scene(model: Any) -> None:
    """A feature loaded after a large orbit shows its own semimajor axis."""
    big = copy.deepcopy(_FULL_RING_SYSTEM)
    big['features'][0]['orbit'] = {'a_km': 100.0, 'ae_km': 80.0}
    _loaded(model, big)
    small = copy.deepcopy(_FULL_RING_SYSTEM)
    small['features'][0]['orbit'] = {'a_km': 10.0, 'ae_km': 1.0}
    panel = _loaded(model, big)
    panel.load({**_FRAME, 'ring_system': small})
    assert panel.rows()['orbit.a_km'].editor.value() == 10.0
    assert panel.block()['orbit']['a_km'] == 10.0


def test_loaded_spoke_radii_are_not_clipped_by_the_previous_scene(model: Any) -> None:
    """A ring system loaded after wide spokes shows its own outer radius."""
    wide = copy.deepcopy(_FULL_RING_SYSTEM)
    wide['azimuthal']['spokes'].update({'r_inner_km': 80.0, 'r_outer_km': 90.0})
    _loaded(model, wide)
    narrow = copy.deepcopy(_FULL_RING_SYSTEM)
    narrow['azimuthal']['spokes'].update({'r_inner_km': 5.0, 'r_outer_km': 9.0})
    model.object_tabs.ring_system_panel.load({**_FRAME, 'ring_system': narrow})
    row = model.object_tabs.ring_system_panel.controls.all_rows()['azimuthal.spokes.r_outer_km']
    assert row.editor.value() == 9.0


def test_the_semimajor_axis_limit_includes_the_planted_error(model: Any) -> None:
    """The smallest semimajor axis offered keeps the drawn axis positive."""
    ring_system = copy.deepcopy(_FULL_RING_SYSTEM)
    ring_system['features'][0]['orbit'] = {'a_km': 100.0}
    ring_system['features'][0]['orbit_error'] = {'delta_a_km': -50.0}
    panel = _loaded_with_planet(model, ring_system)
    row = panel.rows()['orbit.a_km']
    row.editor.setValue(row.editor.minimum())
    validate_sim_params(copy.deepcopy(model.sim_params))


def test_the_eccentric_amplitude_limit_includes_the_planted_error(model: Any) -> None:
    """The largest eccentric amplitude offered keeps the drawn orbit closed."""
    ring_system = copy.deepcopy(_FULL_RING_SYSTEM)
    ring_system['features'][0]['orbit'] = {'a_km': 30.0, 'ae_km': 2.0}
    ring_system['features'][0]['orbit_error'] = {'delta_a_km': -10.0, 'delta_ae_km': 3.0}
    panel = _loaded_with_planet(model, ring_system)
    row = panel.rows()['orbit.ae_km']
    row.editor.setValue(row.editor.maximum())
    validate_sim_params(copy.deepcopy(model.sim_params))


def test_an_optional_nested_ring_block_can_be_removed(model: Any) -> None:
    """A button leaves an optional block out of the scene though its required rows are set."""
    ring_system = copy.deepcopy(_FULL_RING_SYSTEM)
    ring_system['azimuthal']['modulation'] = {'amplitude': 0.2}
    _loaded(model, ring_system)
    azimuthal = model.object_tabs.ring_system_panel.controls.nested['azimuthal']
    modulation = azimuthal.nested['modulation']
    modulation.parentWidget().findChild(QPushButton).click()
    assert 'modulation' not in model.sim_params['ring_system']['azimuthal']


def _hidden_shape_ring_system() -> dict[str, Any]:
    """A ringlet with a hidden mode, edge wave, and width, and an envelope with profile errors."""
    return {
        'geometry': {'opening_deg_obs': 30.0},
        'features': [
            {
                'name': 'Band',
                'kind': 'ringlet',
                'tau': 1.0,
                'width_km': 6.0,
                'orbit': {'a_km': 30.0},
                'orbit_error': {
                    'extra_modes': [{'m': 7, 'amp_km': 1.5, 'peri_deg': 20.0}],
                    'edge_wave': {
                        'amp_km': 0.5,
                        'wavelength_km': 9.0,
                        'edge_wave_damping_deg': 40.0,
                    },
                },
                'shape_error': {'delta_tau': 0.2, 'delta_width_km': 1.0},
            },
            {
                'name': 'Haze',
                'kind': 'envelope',
                'tau': 0.5,
                'orbit': {'a_km': 60.0},
                'profile': [
                    {'offset_km': -4.0, 'level': 0.0},
                    {'offset_km': 0.0, 'level': 1.0},
                ],
                'shape_error': {
                    'profile_errors': [{'delta_offset_km': -0.5}, {'delta_level': 0.1}]
                },
            },
        ],
    }


def test_a_loaded_hidden_shape_saves_as_loaded(model: Any) -> None:
    """Loading a hidden mode, edge wave, width, and profile error and saving writes them back."""
    ring_system = _hidden_shape_ring_system()
    _loaded(model, ring_system)
    for panel in model.object_tabs.ring_panels:
        panel.save(model.sim_params)
    assert model.sim_params['ring_system'] == ring_system


def test_the_hidden_shape_keys_have_generated_controls(model: Any) -> None:
    """The Errors page generates a control for every hidden-shape key, and none is an exception."""
    _loaded(model, _hidden_shape_ring_system())
    controls = [group for panel in model.object_tabs.ring_panels for _, group in panel.groups]
    assert [key for group in controls for key in group.exceptions] == []


def test_the_width_error_row_is_on_the_errors_page(model: Any) -> None:
    """The width error has a row among the feature's rows."""
    panel = _loaded(model, _hidden_shape_ring_system())
    errors = next(group for keys, group in panel.groups if 'shape_error' in keys)
    assert 'shape_error.delta_width_km' in errors.all_rows()


def test_profile_errors_are_added_and_edited_per_sample(model: Any) -> None:
    """Two added profile errors are saved in order, each against its own profile sample."""
    ring_system = _hidden_shape_ring_system()
    del ring_system['features'][1]['shape_error']
    model.apply_scene({**_FRAME, 'ring_system': ring_system})
    panel = model.object_tabs.ring_panels[1]
    errors = next(group for keys, group in panel.groups if 'shape_error' in keys)
    entries = errors.nested['shape_error'].lists['profile_errors']
    entries.add_button.click()
    entries.add_button.click()
    for entry, value in zip(entries.entry_controls, (-0.5, 0.25), strict=True):
        _set(entry.rows['delta_offset_km'], value)
    panel.save(model.sim_params)
    saved = model.sim_params['ring_system']['features'][1]['shape_error']
    assert saved == {'profile_errors': [{'delta_offset_km': -0.5}, {'delta_offset_km': 0.25}]}


def _populated_ring_system() -> dict[str, Any]:
    """The full ring system with both populations on its first feature."""
    ring_system = copy.deepcopy(_FULL_RING_SYSTEM)
    ring_system['features'][0]['structure'] = {
        'clump_population': {
            'count': 20,
            'fwhm_deg': [2.0, 8.0],
            'tau_gain': [-0.5, 2.0],
            'lon_range_deg': [10.0, 200.0],
        },
        'kink_population': {'count': 5, 'fwhm_deg': [3.0, 9.0], 'amp_km': [-1.0, 1.0]},
    }
    return ring_system


def test_a_loaded_population_saves_as_loaded(model: Any) -> None:
    """Loading a feature with both populations and saving its panel writes them back."""
    ring_system = _populated_ring_system()
    _loaded(model, ring_system)
    for panel in [*model.object_tabs.ring_panels, model.object_tabs.ring_system_panel]:
        panel.save(model.sim_params)
    assert model.sim_params['ring_system'] == ring_system


def test_a_population_can_be_removed(model: Any) -> None:
    """The population's Remove block button leaves it out and keeps the other population."""
    _loaded(model, _populated_ring_system())
    controls = {key: c for keys, c in model.object_tabs.ring_panels[0].groups for key in keys}
    population = controls['structure'].nested['structure'].nested['clump_population']
    population.parentWidget().findChild(QPushButton).click()
    saved = model.sim_params['ring_system']['features'][0]['structure']
    assert saved == {'kink_population': {'count': 5, 'fwhm_deg': [3.0, 9.0], 'amp_km': [-1.0, 1.0]}}


def _rename(panel: Any, text: str) -> None:
    """Type a feature name and finish the edit."""
    row = panel.rows()['name']
    row.set_check.setChecked(True)
    row.editor.setText(text)
    row.editor.editingFinished.emit()


def test_a_duplicate_ring_name_is_put_back(model: Any) -> None:
    """A finished rename to another feature's name, in any case, leaves the name as it was."""
    _loaded(model, _FULL_RING_SYSTEM)
    _rename(model.object_tabs.ring_panels[1], 'inner')
    assert model.sim_params['ring_system']['features'][1]['name'] == 'Outer'


def test_a_duplicate_ring_name_is_put_back_while_the_scene_is_refused(model: Any) -> None:
    """A duplicate name is put back even when another key of the feature is invalid."""
    _loaded(model, _FULL_RING_SYSTEM)
    model.object_tabs.ring_panels[1].rows()['kind'].editor.setCurrentText('wave')
    _rename(model.object_tabs.ring_panels[1], 'inner')
    assert model.sim_params['ring_system']['features'][1]['name'] == 'Outer'


def test_an_empty_ring_name_is_a_name_of_its_own(model: Any) -> None:
    """A second feature renamed to the empty name is put back, since validation keeps it."""
    ring_system = copy.deepcopy(_FULL_RING_SYSTEM)
    ring_system['features'][0]['name'] = ''
    _loaded(model, ring_system)
    _rename(model.object_tabs.ring_panels[1], '')
    assert model.sim_params['ring_system']['features'][1]['name'] == 'Outer'


def test_checking_an_integer_row_writes_an_integer(model: Any) -> None:
    """Checking an integer key takes the renderer's value as an integer."""
    _loaded(model, _FULL_RING_SYSTEM)
    row = model.object_tabs.ring_system_panel.controls.all_rows()['azimuthal.spokes.count']
    row.set_check.setChecked(False)
    set_row(row)
    assert isinstance(model.sim_params['ring_system']['azimuthal']['spokes']['count'], int)


def test_a_put_back_ring_name_says_why(model: Any) -> None:
    """Putting a ring name back says so in the status bar."""
    _loaded(model, _FULL_RING_SYSTEM)
    _rename(model.object_tabs.ring_panels[1], 'Inner')
    assert 'Name put back' in model.statusBar().currentMessage()


def test_a_ring_rename_retitles_the_tab(model: Any) -> None:
    """A finished rename shows the new name on the feature's tab."""
    _loaded(model, _FULL_RING_SYSTEM)
    _rename(model.object_tabs.ring_panels[1], 'Encke')
    assert model.object_tabs.tab_widget.tabText(model.object_tabs.tab_index('ring', 1)) == 'Encke'


def test_deleting_the_last_feature_is_refused_while_moonlets_exist(model: Any) -> None:
    """The last feature's tab, which holds the ring system's page, stays while the system
    has moonlets."""
    model.apply_scene(dict(_FRAME))
    model.object_tabs.add_ring()
    model.object_tabs.ring_system_panel.controls.lists['moonlets'].add_button.click()
    model.object_tabs.ring_panels[0].delete_button.click()
    assert len(model.sim_params['ring_system']['features']) == 1


def _dragged(model: Any, kind: str) -> None:
    """Load the full ring system with its planet and drag ``kind`` 3 px down."""
    _loaded_with_planet(model, _FULL_RING_SYSTEM)
    model.display.selected_model_key = (kind, 0)
    model.display.last_drag_img_vu = (10.0, 10.0)
    model.display.move_selected_by(13.0, 10.0)


def test_a_drag_shows_the_moved_center(model: Any) -> None:
    """Dragging a ring moves the system's center, and its page shows the new center."""
    _dragged(model, 'ring')
    row = model.object_tabs.ring_system_panel.controls.all_rows()['geometry.center_v']
    assert row.editor.value() == pytest.approx(43.0)


def test_a_ring_drag_moves_the_planet_too(model: Any) -> None:
    """Dragging a ring carries its planet along, so the scene stays valid."""
    _dragged(model, 'ring')
    validate_sim_params(model.sim_params)
    row = model.object_tabs.body_panels[0].rows()['center_v']
    assert row.editor.value() == pytest.approx(43.0)


def test_a_planet_drag_moves_the_rings_too(model: Any) -> None:
    """Dragging the ring planet carries the ring system along, so the scene stays valid."""
    _dragged(model, 'body')
    validate_sim_params(model.sim_params)
    row = model.object_tabs.ring_system_panel.controls.all_rows()['geometry.center_v']
    assert row.editor.value() == pytest.approx(43.0)


# A plate scale wide enough that the perspective turn of the planet changes by more than the
# rules' tolerance across a drag of a few pixels.
_WIDE_PLATE_SCALE_ARCSEC = 200.0


def _perspective_rotation(geometry: dict[str, Any]) -> float:
    """The planet rotation that a perspective drawing of ``geometry`` in a wide frame requires."""
    return ring_planet_rotation_z_deg(
        RingProjection(
            geometry['opening_deg_obs'],
            geometry['node_deg'],
            distance=1.0 / resolve_frame_rad_per_px('generic', 1, _WIDE_PLATE_SCALE_ARCSEC),
            axis_dv=geometry['center_v'] - _FRAME['size_v'] / 2.0,
            axis_du=geometry['center_u'] - _FRAME['size_u'] / 2.0,
        )
    )


def test_a_perspective_drag_turns_the_planet_to_the_new_center(model: Any) -> None:
    """Dragging an off-axis perspective ring system gives its planet the moved center's turn."""
    geometry = {'opening_deg_obs': 30.0, 'node_deg': 40.0, 'center_v': 20.0, 'center_u': 30.0}
    ring_system = {**_FULL_RING_SYSTEM, 'geometry': geometry, 'planet': 'SATURN'}
    planet = dict(_planet_body(ring_system), rotation_z=_perspective_rotation(geometry))
    _loaded(
        model,
        ring_system,
        bodies=[planet],
        camera_projection='perspective',
        detector={'sky_pixel_scale_arcsec': _WIDE_PLATE_SCALE_ARCSEC},
    )
    model.display.selected_model_key = ('ring', 0)
    model.display.last_drag_img_vu = (10.0, 10.0)
    model.display.move_selected_by(13.0, 10.0)
    validate_sim_params(copy.deepcopy(model.sim_params))
    assert model.sim_params['bodies'][0]['rotation_z'] == pytest.approx(
        _perspective_rotation(dict(geometry, center_v=23.0)), abs=1e-9
    )


def test_the_planet_row_offers_each_body_by_the_name_validation_reads(model: Any) -> None:
    """The ring planet row lists the bodies, an unnamed one by the name given by its position."""
    bodies = [{'name': 'SATURN', 'semi_a_km': 20.0, 'range_km': 1.0e6, 'semi_b_km': 20.0}]
    bodies.append({'semi_a_km': 5.0, 'range_km': 1.0e6, 'semi_b_km': 5.0})
    _loaded(model, _FULL_RING_SYSTEM, bodies=bodies)
    combo = model.object_tabs.ring_system_panel.controls.all_rows()['planet'].editor
    offered = [combo.itemText(index) for index in range(combo.count())]
    assert offered == ['SATURN', 'SIM-BODY-2']


def _three_bodies_with_planet(model: Any, planet: str) -> Any:
    """Load three unnamed bodies and a ring system around ``planet``; return the scene."""
    bodies = [{'semi_a_km': 5.0, 'range_km': 1.0e6, 'semi_b_km': 5.0} for _ in range(3)]
    _loaded(model, dict(_FULL_RING_SYSTEM, planet=planet), bodies=bodies)
    return model.sim_params


def test_deleting_an_earlier_body_keeps_the_ring_planet_on_its_body(model: Any) -> None:
    """The third body is the planet; after the first is deleted it is named by position 2."""
    scene = _three_bodies_with_planet(model, 'SIM-BODY-3')
    model.object_tabs.delete_object('body', 0)
    assert scene['ring_system']['planet'] == 'SIM-BODY-2'


def test_deleting_the_ring_planet_drops_the_reference(model: Any) -> None:
    """A reference to a deleted body is dropped, not moved to the body that took its name."""
    scene = _three_bodies_with_planet(model, 'SIM-BODY-2')
    model.object_tabs.delete_object('body', 1)
    assert 'planet' not in scene['ring_system']


def test_renaming_the_ring_planet_carries_the_reference(model: Any) -> None:
    """Renaming the body the rings circle moves ``ring_system.planet`` to the new name."""
    scene = _three_bodies_with_planet(model, 'SIM-BODY-2')
    names_before = ring_planet_choices(scene)
    scene['bodies'][1]['name'] = 'TITAN'
    model.object_tabs._follow_ring_planet(names_before, None)
    assert scene['ring_system']['planet'] == 'TITAN'


def test_renaming_the_ring_planet_refreshes_the_planet_row_and_survives_a_ring_edit(
    model: Any,
) -> None:
    """Renaming the planet body shows the new name in the planet row at once.

    The row's choices and its selection both follow, so an edit of another ring system key
    saves the new name rather than writing the old one back.
    """
    scene = _three_bodies_with_planet(model, 'SIM-BODY-2')
    row = model.object_tabs.body_panels[1].rows()['name']
    row.set_check.setChecked(True)
    row.editor.setText('TITAN')
    row.editor.editingFinished.emit()
    combo = model.object_tabs.ring_system_panel.controls.all_rows()['planet'].editor
    offered = [combo.itemText(index) for index in range(combo.count())]
    assert offered == ['SIM-BODY-1', 'TITAN', 'SIM-BODY-3']
    assert combo.currentText() == 'TITAN'
    center = model.object_tabs.ring_system_panel.controls.all_rows()['geometry.center_v']
    center.editor.setValue(center.editor.value() + 1.0)
    assert scene['ring_system']['planet'] == 'TITAN'


def test_a_refusal_blanks_an_unset_feature_row(model: Any) -> None:
    """A refusal shown for a ring feature blanks a row whose renderer's value is unknown."""
    system = copy.deepcopy(_FULL_RING_SYSTEM)
    del system['features'][1]['name']
    _loaded_with_planet(model, system)
    panel = model.object_tabs.ring_panels[1]
    assert panel.rows()['name'].editor.text() != ''
    panel.show_refusal(SimSceneValidationError('scene: ring_system.features[1].tau: refused'))
    assert panel.rows()['name'].editor.text() == ''


def test_the_ring_systems_range_shows_the_scale_and_outermost_radius(model: Any) -> None:
    """The outermost feature shows its radius in pixels at the range's scale."""
    _loaded_with_planet(
        model,
        {
            'range_km': 1e6,
            'geometry': {'opening_deg_obs': 30.0},
            'features': _FULL_RING_SYSTEM['features'],
        },
    )
    # The generic frame spans 1 arcsec per pixel, so 1e6 km gives 4.848 km per pixel, and
    # the outermost feature at 50 km is 10.31 pixels out.
    assert model.object_tabs.ring_system_panel.range_info.text() == (
        '4.848 km per pixel; outermost feature at 10.313 px (50 km)'
    )


def test_a_refusal_clears_the_ring_systems_range_info(model: Any) -> None:
    """The scale and radius beside the range are cleared while the scene is refused."""
    feature = {'kind': 'edge', 'tau': 0.5, 'orbit': {'a_km': 50.0}}
    _loaded_with_planet(
        model, {'range_km': 1e6, 'geometry': {'opening_deg_obs': 30.0}, 'features': [feature]}
    )
    panel = model.object_tabs.ring_system_panel
    assert panel.range_info.text() != ''
    panel.show_refusal(SimSceneValidationError('scene: ring_system.range_km: refused'))
    assert panel.range_info.text() == ''


def test_a_feature_given_in_km_shows_its_radius_in_pixels(model: Any) -> None:
    """A feature given in km shows its radius converted to pixels."""
    feature = {'kind': 'edge', 'tau': 0.5, 'orbit': {'a_km': 484.814}}
    _loaded_with_planet(
        model, {'range_km': 1e6, 'geometry': {'opening_deg_obs': 30.0}, 'features': [feature]}
    )
    assert model.object_tabs.ring_system_panel.range_info.text() == (
        '4.848 km per pixel; outermost feature at 100 px (484.81 km)'
    )
