"""The sim editor's ``noise`` panel reaches every key and shows the renderer's values.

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

from spindoctor.sim.scene.truth_detector import Noise
from spindoctor.sim.scene.validate import validate_sim_params
from spindoctor.ui.sim_editor import CreateSimulatedImageModel
from spindoctor.ui.sim_editor.noise import noise_effective_values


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
    """A set row writes the value its control shows."""
    row = model._noise_panel.controls.rows['read_noise_dn']
    row.set_check.setChecked(True)
    row.editor.setValue(12.5)
    assert model.sim_params['noise'] == {'read_noise_dn': 12.5}


def test_a_loaded_vidicon_key_sets_its_row(model: Any) -> None:
    """Loading a noise.vidicon key checks its row and shows its value."""
    model._apply_params_dict({'noise': {'vidicon': {'read_noise_line_dn': 1.5}}})
    row = model._noise_panel.controls.all_rows()['vidicon.read_noise_line_dn']
    assert (row.is_set(), row.editor.value()) == (True, 1.5)


def test_a_loaded_scene_leaves_its_absent_keys_unset(model: Any) -> None:
    """Loading a noise block leaves every row it does not name unset."""
    model._apply_params_dict({'noise': {'poisson': False}})
    set_rows = [
        path for path, row in model._noise_panel.controls.all_rows().items() if row.is_set()
    ]
    assert set_rows == ['poisson']


@pytest.mark.parametrize('key', sorted(_SET_VALUES))
def test_a_set_key_is_the_value_the_renderer_uses(key: str) -> None:
    """The effective value of a key the scene sets is the scene's value."""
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
    model._apply_params_dict(
        {'instrument': 'coiss_nac', 'artifacts': {'instrument_defaults': ['noise']}}
    )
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
    model._instrument_combo.setCurrentText('coiss_nac')
    row = model._noise_panel.controls.rows['cosmic_ray_events_per_pixel_per_sec']
    row.set_check.setChecked(True)
    row.editor.setValue(0.001)
    model._instrument_combo.setCurrentText(instrument)
    noise = model.sim_params['noise']
    assert noise['cosmic_ray_events_per_pixel_per_sec'] == pytest.approx(0.001)
