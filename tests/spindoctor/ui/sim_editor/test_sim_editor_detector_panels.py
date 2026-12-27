"""The sim editor's ``detector`` and ``noise`` panels reach every key and show the
renderer's values.

Qt runs headless (offscreen platform).
"""

import copy
import dataclasses
import os
import typing
from typing import Any

import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

try:
    from PyQt6.QtWidgets import QApplication
except (ImportError, OSError) as exc:
    pytest.skip(f'PyQt6/QtWidgets not available: {exc}', allow_module_level=True)

from tests.spindoctor.sim.scenes import frame_scene

from spindoctor.sim.instruments.catalog import instrument_entry
from spindoctor.sim.render.settings import resolve_render_settings
from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.truth_detector import Noise
from spindoctor.sim.scene.validate import parse_scene, validate_sim_params
from spindoctor.ui.sim_editor import CreateSimulatedImageModel
from spindoctor.ui.sim_editor.detector import (
    detector_unused_keys,
    noise_effective_values,
    noise_unused_keys,
)
from spindoctor.ui.sim_editor.field_row import refusal_reasons
from spindoctor.ui.sim_editor.global_fields import sun_effective_values


def _table_paths(block: type, prefix: str = '') -> list[str]:
    """Every key path of a typed block's field table, nested blocks walked into."""
    paths: list[str] = []
    hints = typing.get_type_hints(block)
    for item in dataclasses.fields(block):
        inner = [arg for arg in typing.get_args(hints[item.name]) if dataclasses.is_dataclass(arg)]
        if inner:
            paths += _table_paths(typing.cast(type, inner[0]), f'{prefix}{item.name}.')
        else:
            paths.append(f'{prefix}{item.name}')
    return sorted(paths)


# Every key path of the noise block, read from the field table.
_NOISE_PATHS = _table_paths(Noise)
# One value for each noise key path that a coiss_nac scene accepts.
_SET_VALUES: dict[str, Any] = {
    'poisson': True,
    'read_noise_dn': 3.25,
    'cosmic_ray_events_per_pixel_per_sec': 0.002,
    'cosmic_ray_readout_dwell_sec': 1.5,
    'cosmic_ray_amplitude_e': 900.0,
    'cosmic_ray_spread_px': 0.75,
    'dark_current_e_per_sec': 2.5,
    'calibration_column_residual_e': 1.25,
    'calibration_pixel_residual_e': 0.5,
}


@pytest.fixture
def model(qapp: QApplication) -> Any:
    """A freshly constructed simulated-image editor model."""
    return CreateSimulatedImageModel()


def _paths(block: dict[str, Any], prefix: str = '') -> list[str]:
    """Every key path of a scene block, nested blocks included."""
    paths: list[str] = []
    for key, value in block.items():
        if isinstance(value, dict):
            paths += _paths(value, f'{prefix}{key}.')
        else:
            paths.append(f'{prefix}{key}')
    return sorted(paths)


def test_setting_every_noise_control_writes_every_noise_key(model: Any) -> None:
    """Checking every row of the panel writes every key of the field table."""
    for row in model._noise_panel.controls.all_rows().values():
        row.set_check.setChecked(True)
    assert _paths(model.sim_params['noise']) == _NOISE_PATHS


def test_the_noise_panel_has_no_exceptions(model: Any) -> None:
    """Every key of the noise block gets a generated control."""
    assert model._noise_panel.controls.exceptions == ()


def test_a_blank_scene_has_no_noise_block(model: Any) -> None:
    """A new scene leaves the noise block out, as a scene file that omits it does."""
    assert 'noise' not in model.sim_params


def test_clearing_the_last_set_key_removes_the_noise_block(model: Any) -> None:
    """Unchecking the only set row removes the key and the emptied block."""
    row = model._noise_panel.controls.rows['read_noise_dn']
    row.set_check.setChecked(True)
    row.set_check.setChecked(False)
    assert 'noise' not in model.sim_params


def test_an_edited_value_is_written(model: Any) -> None:
    """A set row writes the value shown by its control."""
    row = model._noise_panel.controls.rows['read_noise_dn']
    row.set_check.setChecked(True)
    row.editor.setValue(12.5)
    assert model.sim_params['noise'] == {'read_noise_dn': 12.5}


def test_a_loaded_vidicon_key_sets_its_row(model: Any) -> None:
    """Loading a noise.vidicon key checks its row and shows its value."""
    model.apply_scene({**_COISS_NAC, 'noise': {'vidicon': {'read_noise_line_dn': 1.5}}})
    row = model._noise_panel.controls.all_rows()['vidicon.read_noise_line_dn']
    assert (row.is_set(), row.editor.value()) == (True, 1.5)


def test_a_loaded_scene_leaves_its_absent_keys_unset(model: Any) -> None:
    """Loading a noise block leaves every row that it does not name unset."""
    model.apply_scene({**_COISS_NAC, 'noise': {'poisson': False}})
    set_rows = [
        path for path, row in model._noise_panel.controls.all_rows().items() if row.is_set()
    ]
    assert set_rows == ['poisson']


@pytest.mark.parametrize('key', sorted(_SET_VALUES))
def test_a_set_key_is_the_value_the_renderer_uses(key: str) -> None:
    """The effective value of a key set by the scene is the scene's value."""
    scene = {
        'instrument': 'coiss_nac',
        'size_v': 64,
        'size_u': 64,
        'random_seed': 1,
        'noise': {key: _SET_VALUES[key]},
    }
    validate_sim_params(copy.deepcopy(scene))
    assert noise_effective_values(scene)[key] == pytest.approx(_SET_VALUES[key])


def test_an_unset_key_shows_the_cameras_value(model: Any) -> None:
    """With the camera's noise defaults on, an unset read noise shows the camera's value."""
    model.apply_scene({**_COISS_NAC, 'artifacts': {'instrument_defaults': ['noise']}})
    expected = noise_effective_values(model.sim_params)['read_noise_dn']
    shown = model._noise_panel.controls.rows['read_noise_dn'].editor.value()
    assert (expected > 0.0, shown) == (True, pytest.approx(expected, abs=1e-4))


def test_checking_a_row_takes_the_value_of_the_scene_as_it_is_now(model: Any) -> None:
    """A row checked before the redraw takes the value the current scene gives it."""
    model.sim_params.update(
        {'instrument': 'coiss_nac', 'artifacts': {'instrument_defaults': ['noise']}}
    )
    expected = noise_effective_values(model.sim_params)['read_noise_dn']
    model._noise_panel.controls.rows['read_noise_dn'].set_check.setChecked(True)
    assert model.sim_params['noise'] == {'read_noise_dn': expected}


@pytest.mark.parametrize('path', [path for path in _NOISE_PATHS if path != 'poisson'])
@pytest.mark.parametrize('end', ['minimum', 'maximum'])
def test_a_control_at_either_end_of_its_range_validates(model: Any, path: str, end: str) -> None:
    """A noise number set to its smallest or largest value is written and validates."""
    row = model._noise_panel.controls.all_rows()[path]
    row.set_check.setChecked(True)
    limit = getattr(row.editor, end)()
    row.editor.setValue(limit)
    written: Any = model.sim_params['noise']
    for key in path.split('.'):
        written = written[key]
    assert written == limit
    validate_sim_params(copy.deepcopy(model.sim_params))


@pytest.mark.parametrize('instrument', ['vgiss_1_nac', 'coiss_calib_nac'])
def test_a_rate_survives_a_switch_of_instrument(model: Any, instrument: str) -> None:
    """A rate set on coiss_nac stays in the scene after a switch to another instrument."""
    model._general_panel.controls.all_rows()['instrument'].editor.setCurrentText('coiss_nac')
    row = model._noise_panel.controls.rows['cosmic_ray_events_per_pixel_per_sec']
    row.set_check.setChecked(True)
    row.editor.setValue(0.001)
    model._general_panel.controls.all_rows()['instrument'].editor.setCurrentText(instrument)
    noise = model.sim_params['noise']
    assert noise['cosmic_ray_events_per_pixel_per_sec'] == pytest.approx(0.001)


@pytest.mark.parametrize(
    ('instrument', 'grayed'),
    [
        ('vgiss_2_nac', 'poisson'),
        ('vgiss_2_nac', 'cosmic_ray_amplitude_e'),
        ('coiss_nac', 'vidicon.read_noise_line_dn'),
    ],
)
def test_a_noise_key_the_chain_ignores_is_grayed_out(
    model: Any, instrument: str, grayed: str
) -> None:
    """A noise key that the scene's detector chain ignores is grayed out, with the reason."""
    model.apply_scene({**_COISS_NAC, 'instrument': instrument})
    model._noise_panel.show_effective(model.sim_params)
    row = model._noise_panel.controls.all_rows()[grayed]
    assert (row.label.isEnabled(), 'ignores this key' in row.label.toolTip()) == (False, True)


def test_a_noise_key_the_chain_reads_stays_enabled(model: Any) -> None:
    """The vidicon chain reads its own read noise, so that row stays enabled."""
    model.apply_scene({**_COISS_NAC, 'instrument': 'vgiss_2_nac'})
    model._noise_panel.show_effective(model.sim_params)
    row = model._noise_panel.controls.all_rows()['vidicon.read_noise_line_dn']
    assert row.label.isEnabled()


def test_the_calibration_residuals_are_grayed_out_on_a_raw_frame(model: Any) -> None:
    """A raw-DN frame never reads the calibration residuals, so their rows are grayed out."""
    model.apply_scene({**_COISS_NAC})
    model._noise_panel.show_effective(model.sim_params)
    row = model._noise_panel.controls.all_rows()['calibration_pixel_residual_e']
    assert row.label.isEnabled() is False


def test_the_calibration_residuals_stay_enabled_on_a_calibrated_frame(model: Any) -> None:
    """A calibrated frame reads the calibration residuals, so their rows stay enabled."""
    model.apply_scene({**_COISS_NAC, 'instrument': 'vgiss_2_nac'})
    model._noise_panel.show_effective(model.sim_params)
    row = model._noise_panel.controls.all_rows()['calibration_pixel_residual_e']
    assert row.label.isEnabled()


def test_the_vidicon_group_is_grayed_out_on_a_ccd_camera(model: Any) -> None:
    """On a CCD camera the whole vidicon sub-block is grayed out."""
    model.apply_scene({**_COISS_NAC, 'instrument': 'coiss_nac'})
    model._noise_panel.show_effective(model.sim_params)
    assert not model._noise_panel.controls._groups['vidicon'].isEnabled()


def test_a_set_key_the_chain_ignores_can_be_cleared(model: Any) -> None:
    """A grayed-out key set by the scene keeps its check box, so it can be removed."""
    model.apply_scene({**_COISS_NAC, 'instrument': 'vgiss_2_nac', 'noise': {'poisson': True}})
    model._noise_panel.show_effective(model.sim_params)
    assert model._noise_panel.controls.rows['poisson'].set_check.isEnabled()


# ---- The detector panel ----

# A detector block that a coiss_nac scene accepts, one value per key the panel edits.
_DETECTOR_BLOCK: dict[str, Any] = {
    'gain_state': 1,
    'binning': 2,
    'detector_model': 'ccd',
    'bias_dn': 18.5,
    'saturation_dn': 4090.0,
    'full_well_dn': 3000.0,
    'filter': 'CL1+GRN',
    'quantization': 'sqrt_lut',
    'downlink_table': 'table_12_to_8',
    'missing_data_rate': 0.01,
}

_COISS_NAC: dict[str, Any] = {
    'instrument': 'coiss_nac',
    'size_v': 64,
    'size_u': 64,
    'random_seed': 1,
}


# A camera whose entry states its own signal scale, so the scene may set the keys that a
# filter table and a Sun distance set for a Cassini camera.
_NHLORRI: dict[str, Any] = {**_COISS_NAC, 'instrument': 'nhlorri'}
_SCALE_KEYS = ('signal_full_scale_frac', 'exposure_ref_sec')


def _scene_for(key: str) -> dict[str, Any]:
    """A scene whose camera lets the scene set the detector key."""
    return _NHLORRI if key in _SCALE_KEYS else _COISS_NAC


def _shown(model: Any, key: str) -> str:
    """The text a detector row's value control shows."""
    editor = model._detector_panel.controls.rows[key].editor
    return str(editor.currentText() if hasattr(editor, 'currentText') else editor.text())


def test_the_detector_panel_has_no_exceptions(model: Any) -> None:
    """Every key of the detector block gets a generated control."""
    assert model._detector_panel.controls.exceptions == ()


def test_a_loaded_detector_block_saves_unchanged(model: Any) -> None:
    """Loading a detector block and saving it writes the same block."""
    validate_sim_params(copy.deepcopy({**_COISS_NAC, 'detector': _DETECTOR_BLOCK}))
    model.apply_scene({**_COISS_NAC, 'detector': dict(_DETECTOR_BLOCK)})
    scene: dict[str, Any] = {}
    model._detector_panel.save(scene)
    assert scene['detector'] == _DETECTOR_BLOCK


def test_a_blank_scene_has_no_detector_block(model: Any) -> None:
    """A new scene leaves the detector block out, as a scene file that omits it does."""
    assert 'detector' not in model.sim_params


@pytest.mark.parametrize(
    ('instrument', 'key', 'choices'),
    [
        ('coiss_nac', 'binning', ['1', '2', '4']),
        ('nhlorri', 'binning', ['1', '4']),
        ('coiss_nac', 'gain_state', ['0', '1', '2', '3']),
        ('coiss_wac', 'gain_state', ['1', '2', '3']),
        ('vgiss_1_nac', 'gain_state', ['0']),
        ('coiss_nac', 'downlink_table', ['table_12_to_8']),
    ],
)
def test_a_camera_key_offers_the_cameras_choices(
    model: Any, instrument: str, key: str, choices: list[str]
) -> None:
    """The binning, gain state, and downlink table list the camera's own values."""
    model.apply_scene({**_COISS_NAC, 'instrument': instrument})
    combo = model._detector_panel.controls.rows[key].editor
    assert [combo.itemText(i) for i in range(combo.count())] == choices


def test_the_filter_offers_the_cameras_filter_table(model: Any) -> None:
    """The filter lists each combination the camera catalogs."""
    model.apply_scene({**_COISS_NAC, 'instrument': 'coiss_nac'})
    combo = model._detector_panel.controls.rows['filter'].editor
    texts = [combo.itemText(i) for i in range(combo.count())]
    assert ('P60+GRN' in texts, len(texts)) == (True, 74)


def test_the_gain_states_follow_the_readout_mode(model: Any) -> None:
    """A binned readout mode offers that mode's gain states."""
    model.apply_scene({**_COISS_NAC, 'detector': {'binning': 2}})
    combo = model._detector_panel.controls.rows['gain_state'].editor
    expected = [str(state) for state in sorted(_gain_states_of('coiss_nac', 2))]
    assert [combo.itemText(i) for i in range(combo.count())] == expected


def _gain_states_of(instrument: str, binning: int) -> list[int]:
    """A camera's gain states in one readout mode."""
    from spindoctor.sim.instruments.resolvers import resolve_detector_defaults

    return sorted(resolve_detector_defaults(instrument, binning).gain_table)


def test_a_loaded_uncataloged_gain_state_is_shown(model: Any) -> None:
    """A gain state the camera does not catalog is listed, so the row shows the scene."""
    model.apply_scene({**_COISS_NAC, 'detector': {'gain_state': 9}})
    assert _shown(model, 'gain_state') == '9'


def test_an_unset_detector_key_shows_the_cameras_value(model: Any) -> None:
    """An unset detector key shows the camera's own value, read from its entry."""
    model.apply_scene({**_COISS_NAC, 'instrument': 'nhlorri'})
    model._detector_panel.show_effective(model.sim_params)
    shown = {key: _shown(model, key) for key in ('bias_dn', 'saturation_dn', 'gain_state')}
    assert shown == {'bias_dn': '545', 'saturation_dn': '4095', 'gain_state': '0'}


def test_an_unset_filter_is_blank(model: Any) -> None:
    """A filter left out of the scene shows a blank, since the camera's signal scale is
    not one of its filters."""
    model.apply_scene(_COISS_NAC)
    model._detector_panel.show_effective(model.sim_params)
    combo = model._detector_panel.controls.rows['filter'].editor
    assert combo.currentText() == ''


def test_the_reference_exposure_is_grayed_out_on_a_voyager_camera(model: Any) -> None:
    """A Voyager camera sets its scale by the exposure and the Sun distance, so it is grayed."""
    model.apply_scene({**_COISS_NAC, 'instrument': 'vgiss_2_nac'})
    model._detector_panel.show_effective(model.sim_params)
    row = model._detector_panel.controls.rows['exposure_ref_sec']
    assert row.unavailable == (
        "The camera's DN scale for the filter, the exposure, and the scene's Sun distance set "
        'the surface scale. Set the filter, the exposure, or the Sun distance instead.'
    )


def test_the_filter_is_offered_on_a_voyager_camera(model: Any) -> None:
    """A Voyager camera catalogs the filters it has a measured DN scale for."""
    model.apply_scene({**_COISS_NAC, 'instrument': 'vgiss_2_nac'})
    model._detector_panel.show_effective(model.sim_params)
    assert model._detector_panel.controls.rows['filter'].set_check.isEnabled()


def test_the_reference_exposure_is_available_on_the_ccd_chain(model: Any) -> None:
    """The CCD chain reads detector.exposure_ref_sec, so its row is available."""
    model.apply_scene(_NHLORRI)
    model._detector_panel.show_effective(model.sim_params)
    assert model._detector_panel.controls.rows['exposure_ref_sec'].unavailable is None


def test_the_signal_fraction_is_used_on_a_vidicon_override_of_a_cassini_camera() -> None:
    """A vidicon chain scales its signal by the fraction, which leaves the row available."""
    scene = {**_COISS_NAC, 'detector': {'detector_model': 'vidicon'}}
    assert 'signal_full_scale_frac' not in detector_unused_keys(scene)


# The detector keys whose row a coiss_nac scene can check without a cross-field rule
# refusing it: every key but the filter and the two that one quantization reads.
_CHECKABLE_KEYS = (
    'gain_state',
    'binning',
    'detector_model',
    'bias_dn',
    'saturation_dn',
    'full_well_dn',
    'signal_full_scale_frac',
    'exposure_ref_sec',
    'quantization',
    'missing_data_rate',
    'star_color_mag_per_bv',
)


# The detector parameters that only the vidicon chain reads.
_VIDICON_ONLY = ('full_well_dn', 'vidicon_dn_per_if')


def _resolved_detector(scene: dict[str, Any]) -> dict[str, Any]:
    """The scalar detector parameters a CCD frame is rendered with.

    The CCD chain reads its well and its signal scale in electrons, so the DN well and
    the fraction of it, which only the vidicon chain reads, are left out.
    """
    values = dataclasses.asdict(resolve_render_settings(parse_scene(scene)).detector)
    return {
        key: value
        for key, value in values.items()
        if isinstance(value, int | float | str) and key not in _VIDICON_ONLY
    }


@pytest.mark.parametrize('key', _CHECKABLE_KEYS)
def test_checking_a_detector_row_keeps_the_renderers_values(model: Any, key: str) -> None:
    """Checking a row writes the value used by the renderer, so the frame stays the same."""
    model.apply_scene(_scene_for(key))
    before = _resolved_detector(model.sim_params)
    model._detector_panel.controls.rows[key].set_check.setChecked(True)
    assert key in model.sim_params['detector']
    after = _resolved_detector(model.sim_params)
    numbers = {name for name, value in before.items() if not isinstance(value, str)}
    assert {name: after[name] for name in before if name not in numbers} == {
        name: before[name] for name in before if name not in numbers
    }
    assert {name: after[name] for name in numbers} == pytest.approx(
        {name: before[name] for name in numbers}, rel=1e-12
    )


def test_checking_the_star_color_row_writes_its_effective_value(model: Any) -> None:
    """Checking the star color row writes the coefficient of 0 that the scene renders with."""
    model.apply_scene(_COISS_NAC)
    model._detector_panel.controls.rows['star_color_mag_per_bv'].set_check.setChecked(True)
    assert model.sim_params['detector']['star_color_mag_per_bv'] == 0.0


@pytest.mark.parametrize(
    'key',
    [
        'bias_dn',
        'saturation_dn',
        'full_well_dn',
        'signal_full_scale_frac',
        'exposure_ref_sec',
        'missing_data_rate',
        'star_color_mag_per_bv',
    ],
)
@pytest.mark.parametrize('end', ['minimum', 'maximum'])
def test_a_detector_number_at_either_end_validates(model: Any, key: str, end: str) -> None:
    """A detector number set to its smallest or largest value is written and validates."""
    model.apply_scene(_scene_for(key))
    row = model._detector_panel.controls.rows[key]
    row.set_check.setChecked(True)
    limit = getattr(row.editor, end)()
    row.editor.setValue(limit)
    assert model.sim_params['detector'][key] == limit
    validate_sim_params(copy.deepcopy(model.sim_params))


def test_the_contour_step_is_grayed_out_without_its_quantization(model: Any) -> None:
    """The contour step is grayed out while the frame quantizes some other way."""
    model.apply_scene(_COISS_NAC)
    model._detector_panel.show_effective(model.sim_params)
    row = model._detector_panel.controls.rows['contour_step']
    assert (row.set_check.isEnabled(), 'contour_8bit' in row.label.toolTip()) == (False, True)


def test_the_exposure_is_grayed_out_while_a_filter_is_set(model: Any) -> None:
    """A filter derives the reference exposure, so the exposure row cannot be checked."""
    model.apply_scene({**_COISS_NAC, 'detector': {'filter': 'CL1+CL2'}})
    model._detector_panel.show_effective(model.sim_params)
    row = model._detector_panel.controls.rows['exposure_ref_sec']
    assert (row.set_check.isEnabled(), 'filter' in row.label.toolTip()) == (False, True)


def test_the_filter_is_grayed_out_on_a_camera_without_filters(model: Any) -> None:
    """A camera that catalogs no filters grays the filter row out."""
    model.apply_scene({**_COISS_NAC, 'instrument': 'nhlorri'})
    model._detector_panel.show_effective(model.sim_params)
    assert not model._detector_panel.controls.rows['filter'].set_check.isEnabled()


def test_a_cross_field_refusal_shows_the_validators_message(model: Any) -> None:
    """Setting a filter and a reference exposure shows the rule's message in the panel."""
    model.apply_scene({**_COISS_NAC, 'detector': {'filter': 'CL1+CL2'}})
    model._detector_panel.controls.rows['exposure_ref_sec'].set_check.setChecked(True)
    model.display.update_image()
    assert model._detector_panel.refusal.text() == (
        'detector.filter: filter and exposure_ref_sec both set the signal scale. '
        'Set only one of them.'
    )


def test_an_accepted_scene_clears_the_refusal(model: Any) -> None:
    """Once validation accepts the scene again, the panel's refusal line is hidden."""
    model.apply_scene({**_COISS_NAC, 'detector': {'filter': 'CL1+CL2'}})
    row = model._detector_panel.controls.rows['exposure_ref_sec']
    row.set_check.setChecked(True)
    model.display.update_image()
    row.set_check.setChecked(False)
    model.display.update_image()
    assert model._detector_panel.refusal.isHidden()


@pytest.mark.parametrize('key', ['exposure_ref_sec', 'signal_full_scale_frac'])
def test_a_scale_row_is_grayed_out_on_a_camera_with_a_filter_table(model: Any, key: str) -> None:
    """A Cassini camera's surface scale follows its filter table, so the scale rows are grayed."""
    model.apply_scene(_COISS_NAC)
    model._detector_panel.show_effective(model.sim_params)
    row = model._detector_panel.controls.rows[key]
    assert (row.set_check.isEnabled(), 'Sun distance' in row.label.toolTip()) == (False, True)


def _show_refusal(model: Any) -> None:
    """Redraw the editor, so every panel shows the refusal of the scene as it stands."""
    model.display.update_image()


def _edit(model: Any, panel: str, key: str, text: str) -> None:
    """Pick ``text`` in the choice row of ``key``, as the operator does."""
    controls = {
        'general': model._general_panel.controls,
        'detector': model._detector_panel.controls,
    }[panel]
    row = controls.rows[key]
    row.set_check.setChecked(True)
    row.editor.setCurrentText(text)
    _show_refusal(model)


@pytest.mark.parametrize(
    ('instrument', 'detector', 'edit', 'marked', 'message'),
    [
        pytest.param(
            'coiss_nac',
            {'quantization': 'sqrt_lut', 'downlink_table': 'table_12_to_8'},
            ('detector', 'quantization', 'exact'),
            'downlink_table',
            'is ignored. Only the sqrt_lut quantization reads it.',
            id='table-under-exact-quantization',
        ),
        pytest.param(
            'coiss_nac',
            {'gain_state': 3},
            ('general', 'instrument', 'nhlorri'),
            'gain_state',
            'is not listed for instrument',
            id='gain-after-camera-switch',
        ),
        pytest.param(
            'coiss_nac',
            {'binning': 4},
            ('general', 'instrument', 'gossi'),
            'binning',
            'is not a readout mode listed for instrument',
            id='binning-after-camera-switch',
        ),
        pytest.param(
            'coiss_nac',
            {'binning': 2},
            ('detector', 'detector_model', 'vidicon'),
            'binning',
            'The vidicon detector model does not read out binned frames.',
            id='binning-under-vidicon',
        ),
        pytest.param(
            'coiss_nac',
            {'quantization': 'sqrt_lut', 'downlink_table': 'table_12_to_8'},
            ('general', 'instrument', 'nhlorri'),
            'downlink_table',
            'is not listed for instrument',
            id='table-after-camera-switch',
        ),
    ],
)
def test_a_refusal_marks_the_row_that_holds_the_refused_value(
    model: Any,
    instrument: str,
    detector: dict[str, Any],
    edit: tuple[str, str, str],
    marked: str,
    message: str,
) -> None:
    """The refused value's row is marked with the message, stays enabled, and keeps its value."""
    model.apply_scene({**_COISS_NAC, 'instrument': instrument, 'detector': detector})
    _edit(model, *edit)
    row = model._detector_panel.controls.rows[marked]
    assert row.label.styleSheet() != ''
    assert row.editor.isEnabled()
    assert row.editor.toolTip().startswith('The scene is refused. ')
    assert message in row.editor.toolTip()
    assert model.sim_params['detector'][marked] == detector[marked]


def test_a_camera_switch_marks_a_refused_row_and_switching_back_clears_it(model: Any) -> None:
    """A binning that the new camera lacks is marked, and the mark goes with the refusal."""
    model.apply_scene({**_COISS_NAC, 'detector': {'binning': 4}})
    row = model._detector_panel.controls.rows['binning']
    _edit(model, 'general', 'instrument', 'gossi')
    assert row.label.styleSheet() != ''
    _edit(model, 'general', 'instrument', 'coiss_nac')
    assert row.label.styleSheet() == ''
    assert 'The scene is refused.' not in row.editor.toolTip()


def test_the_binning_menu_grays_the_binnings_the_vidicon_model_cannot_read(model: Any) -> None:
    """Under the vidicon model binnings 2 and 4 are grayed, with the reason in the tooltip."""
    model.apply_scene({**_COISS_NAC, 'detector': {'detector_model': 'vidicon'}})
    combo = model._detector_panel.controls.rows['binning'].editor
    items = {combo.itemText(i): combo.model().item(i) for i in range(combo.count())}
    assert items['1'].isEnabled()
    assert not items['2'].isEnabled()
    assert not items['4'].isEnabled()
    assert items['4'].toolTip() == (
        'Binned readout is not available with the vidicon detector model.'
    )


def test_the_binning_menu_grays_a_set_binning_the_camera_does_not_list(model: Any) -> None:
    """A binning set outside the camera's catalog stays listed, grayed, and keeps its value."""
    model.apply_scene({**_COISS_NAC, 'instrument': 'gossi', 'detector': {'binning': 4}})
    row = model._detector_panel.controls.rows['binning']
    combo = row.editor
    item = combo.model().item(combo.findText('4'))
    assert not item.isEnabled()
    assert row.value() == 4


def test_a_refusal_marks_the_path_at_fault_and_every_path_the_rule_reads() -> None:
    """The reasons cover the key at fault and the keys read, relative to the block."""
    error = SimSceneValidationError.for_key(
        'probe', 'a broken pair', at='detector.binning', reads=['detector.filter', 'instrument']
    )
    reasons = refusal_reasons(error, prefix='detector')
    assert reasons == {'binning': 'a broken pair', 'filter': 'a broken pair'}


def test_a_reason_that_names_a_row_in_words_does_not_mark_it() -> None:
    """Only the structured paths mark a row, not a row name that the message mentions."""
    error = SimSceneValidationError.for_key(
        'probe', 'binning and filter disagree', at='detector.binning', reads=['detector.binning']
    )
    assert 'filter' not in refusal_reasons(error, prefix='detector')


def test_a_refusal_without_issues_marks_no_row() -> None:
    """A refusal that gives only text, such as a plain status-bar message, leaves rows unmarked."""
    error = SimSceneValidationError('probe: detector.binning: refused')
    assert refusal_reasons(error, prefix='detector') == {}


def test_a_refused_scene_still_grays_the_keys_the_quantization_does_not_read(model: Any) -> None:
    """A scene that another rule refuses shows which detector keys the quantization ignores."""
    model.apply_scene({**_COISS_NAC, 'detector': {'binning': 8}})
    _show_refusal(model)
    row = model._detector_panel.controls.rows['contour_step']
    assert not row.label.isEnabled()
    assert 'quantizes with' in row.label.toolTip()


def test_an_unrelated_refusal_keeps_the_noise_keys_the_chain_ignores_grayed(model: Any) -> None:
    """A scene refused for another rule keeps the camera's grayed noise rows as they are."""
    model.apply_scene({**_COISS_NAC})
    row = model._noise_panel.controls.all_rows()['vidicon.read_noise_line_dn']
    model.apply_scene(
        {
            **_COISS_NAC,
            'spk_error': {'dv_px': 1.0},
            'bodies': [{'semi_a_km': 20.0, 'range_km': 1.0e6, 'semi_b_km': 15.0}],
        }
    )
    assert not row.label.isEnabled()


def test_a_refused_scene_classifies_the_noise_keys_by_its_detector_model(
    model: Any,
) -> None:
    """A detector model changed to vidicon frees the vidicon noise keys under an unrelated
    refusal."""
    scene = {**_COISS_NAC, 'size_v': -1, 'detector': {'detector_model': 'vidicon'}}
    reasons = noise_unused_keys(scene)
    assert reasons is not None
    assert 'vidicon.read_noise_line_dn' not in reasons


# ---- The field of view row of the Frame panel ----

# A coiss_nac frame 128 samples wide and 64 lines tall, read at a binning of 2: its pixel
# spans 2 * 1.2376 arcsec.
_BINNED_NAC: dict[str, Any] = {
    'instrument': 'coiss_nac',
    'size_v': 64,
    'size_u': 128,
    'random_seed': 1,
    'detector': {'binning': 2},
}


def test_the_field_of_view_label_gives_both_axes(model: Any) -> None:
    """The label gives the camera's field of view across the width and the height, in degrees."""
    model.apply_scene(copy.deepcopy(_BINNED_NAC))
    assert model._general_panel.fov_info.text() == 'Field of view: 0.08801 x 0.044 deg'


def test_a_refused_scene_clears_the_field_of_view_readouts(model: Any) -> None:
    """A refused scene leaves the label empty and the unset row without the camera's value."""
    model.apply_scene(copy.deepcopy(_BINNED_NAC))
    model._general_panel.show_refused()
    assert model._general_panel.fov_info.text() == ''
    assert model._general_panel.fov_row.editor.lineEdit().text() == ''


def test_a_refused_scene_keeps_a_field_of_view_set_by_the_scene(model: Any) -> None:
    """A field of view that the scene sets stays in its row when the scene is refused."""
    model.apply_scene({**copy.deepcopy(_BINNED_NAC), 'detector': {'sky_pixel_scale_arcsec': 7.0}})
    model._general_panel.show_refused()
    assert model._general_panel.fov_row.editor.value() == pytest.approx(128 * 7.0 / 3600)


def test_the_unset_field_of_view_row_shows_the_cameras_value(model: Any) -> None:
    """An unset row shows the field of view across the width: plate scale x binning x width."""
    model.apply_scene(copy.deepcopy(_BINNED_NAC))
    assert model._general_panel.fov_row._shown_value() == pytest.approx(128 * 2 * 1.2376 / 3600)


def test_the_field_of_view_label_follows_the_frame_width(model: Any) -> None:
    """Editing the frame width updates the label at the next redraw."""
    model.apply_scene(copy.deepcopy(_BINNED_NAC))
    model._general_panel.controls.rows['size_u'].editor.setValue(256)
    model._general_panel.show_effective(model.sim_params)
    assert model._general_panel.fov_info.text() == 'Field of view: 0.176 x 0.044 deg'


def test_a_typed_field_of_view_writes_the_plate_scale(model: Any) -> None:
    """A typed field of view is written as its degrees x 3600 over the width x binning."""
    model.apply_scene(copy.deepcopy(_BINNED_NAC))
    row = model._general_panel.fov_row
    row.set_check.setChecked(True)
    row.editor.setValue(0.5)
    assert model.sim_params['detector']['sky_pixel_scale_arcsec'] == pytest.approx(
        0.5 * 3600 / (128 * 2)
    )


def test_a_typed_field_of_view_is_not_a_scene_key(model: Any) -> None:
    """The scene holds the plate scale and the binning, and a field of view key is absent."""
    model.apply_scene(copy.deepcopy(_BINNED_NAC))
    row = model._general_panel.fov_row
    row.set_check.setChecked(True)
    row.editor.setValue(0.5)
    assert sorted(model.sim_params['detector']) == ['binning', 'sky_pixel_scale_arcsec']


def test_a_loaded_plate_scale_shows_its_field_of_view(model: Any) -> None:
    """A scene's plate scale shows as the field of view across the width, and saves as loaded."""
    model.apply_scene({**copy.deepcopy(_BINNED_NAC), 'detector': {'sky_pixel_scale_arcsec': 7.0}})
    row = model._general_panel.fov_row
    assert row.editor.value() == pytest.approx(128 * 7.0 / 3600)


def test_checking_the_field_of_view_row_keeps_the_native_plate_scale(model: Any) -> None:
    """A binning change before the redraw does not halve the plate scale the row writes."""
    model.apply_scene(copy.deepcopy(_BINNED_NAC))
    model.sim_params['detector'] = {'binning': 4}
    row = model._general_panel.fov_row
    row.set_check.setChecked(True)
    assert model.sim_params['detector']['sky_pixel_scale_arcsec'] == pytest.approx(1.2376)


def test_clearing_the_field_of_view_removes_the_plate_scale(model: Any) -> None:
    """Unchecking the row removes the key and leaves the other detector keys."""
    model.apply_scene({**copy.deepcopy(_BINNED_NAC), 'detector': {'binning': 2, 'bias_dn': 5.0}})
    row = model._general_panel.fov_row
    row.set_check.setChecked(True)
    row.set_check.setChecked(False)
    assert model.sim_params['detector'] == {'binning': 2, 'bias_dn': 5.0}


def test_checking_the_sun_distance_row_takes_the_resolved_distance(model: Any) -> None:
    """On a NAC scene the Sun distance row takes the camera's body distance, not a minimum."""
    model.apply_scene(_COISS_NAC)
    expected = sun_effective_values(model.sim_params)['distance_au']
    model._sun_panel.controls.rows['distance_au'].set_check.setChecked(True)
    assert model.sim_params['sun']['distance_au'] == pytest.approx(expected)


def test_a_voyager_scene_without_a_sun_block_shows_the_vidicon_reference_distance() -> None:
    """The editor reports the distance taken by the renderer: the vidicon chain's reference."""
    scene = frame_scene(instrument='vgiss_1_nac')
    chain = instrument_entry('vgiss_1_nac').detector.vidicon
    assert chain is not None
    assert sun_effective_values(scene)['distance_au'] == chain.reference_sun_distance_au


def test_checking_the_sun_distance_body_row_takes_the_cameras_body(model: Any) -> None:
    """The Sun distance body row takes the camera's default body, not an empty string."""
    model.apply_scene(_COISS_NAC)
    model._sun_panel.controls.rows['distance_body'].set_check.setChecked(True)
    assert (
        model.sim_params['sun']['distance_body']
        == sun_effective_values(model.sim_params)['distance_body']
    )


def test_the_sun_distance_rows_are_grayed_out_on_a_camera_without_a_sun_scaled_surface(
    model: Any,
) -> None:
    """A scene that the validator refuses a Sun distance for grays out both rows."""
    model.apply_scene({**_COISS_NAC, 'instrument': 'nhlorri'})
    model._sun_panel.show_effective(model.sim_params)
    rows = model._sun_panel.controls.all_rows()
    assert (rows['distance_au'].unavailable is None, rows['distance_body'].unavailable is None) == (
        False,
        False,
    )


def test_a_stated_sun_distance_grays_out_the_body_row(model: Any) -> None:
    """A scene that states distance_au leaves distance_body unavailable, and the reverse."""
    model.apply_scene({**_COISS_NAC, 'sun': {'distance_au': 9.0}})
    model._sun_panel.show_effective(model.sim_params)
    rows = model._sun_panel.controls.all_rows()
    assert (rows['distance_au'].unavailable is None, rows['distance_body'].unavailable is None) == (
        True,
        False,
    )


def test_a_set_filter_keeps_the_sun_scale_explanation_of_the_exposure(model: Any) -> None:
    """On a camera whose surface scale follows the Sun distance, the exposure row's reason
    names the Sun distance and does not offer to clear the filter: clearing it would leave the
    row disabled."""
    model.apply_scene({**_COISS_NAC, 'detector': {'filter': 'CL1+CL2'}})
    model._detector_panel.show_effective(model.sim_params)
    row = model._detector_panel.controls.rows['exposure_ref_sec']
    tooltip = row.label.toolTip()
    assert 'Sun distance' in tooltip
    assert 'Clear the filter' not in tooltip


def test_checking_the_time_row_writes_zero_tdb_seconds(model: Any) -> None:
    """An unset time reads 0 TDB seconds for a ring edge, and the row takes that value."""
    model.apply_scene(_COISS_NAC)
    model._general_panel.controls.rows['time'].set_check.setChecked(True)
    assert model.sim_params['time'] == 0.0
