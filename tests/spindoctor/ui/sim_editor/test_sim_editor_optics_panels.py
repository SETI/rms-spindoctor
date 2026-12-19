"""The sim editor's optics, oversampling, and spacecraft-ephemeris panels reach every key
and show the renderer's values.

Qt runs headless (offscreen platform).
"""

import copy
import os
from typing import Any

import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

try:
    from PyQt6.QtWidgets import QApplication
except (ImportError, OSError) as exc:
    pytest.skip(f'PyQt6/QtWidgets not available: {exc}', allow_module_level=True)

from spindoctor.sim.instruments.schema import MoffatWing
from spindoctor.sim.render.settings import resolve_render_settings
from spindoctor.sim.scene.truth_optics import PSF_KERNEL_KEYS
from spindoctor.sim.scene.validate import parse_scene, validate_sim_params
from spindoctor.ui.sim_editor import CreateSimulatedImageModel
from spindoctor.ui.sim_editor.optics import optics_unused_keys

# A small coiss_nac frame, 100 lines by 140 samples.
_COISS_NAC: dict[str, Any] = {
    'instrument': 'coiss_nac',
    'size_v': 100,
    'size_u': 140,
    'random_seed': 1,
}
# An optics block that sets every key, with two smear entries.
_FULL_OPTICS: dict[str, Any] = {
    'psf': {'sigma_v': 1.25, 'sigma_u': 0.75, 'w': 0.1, 'r0': 2.5, 'n': 3.5},
    'smear': [
        {'dv_px': 1.5, 'du_px': -0.5, 'object_class': 'stars'},
        {'dv_px': 0.25, 'object_class': 'bodies'},
    ],
    'distortion': {
        'k1': 0.002,
        'k2': -0.001,
        'center_v': 40.0,
        'center_u': 60.0,
        'nonradial_rms_px': 0.3,
    },
    'ghosts': [{'dv_px': 10.0, 'du_px': -5.0, 'amplitude': 0.01, 'defocus_sigma': 2.0}],
    'stray_light': {
        'amplitude': 0.3,
        'direction_deg': 35.0,
        'model': 'radial',
        'center_v': 40.0,
        'center_u': 50.0,
    },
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


def test_the_optics_panel_has_no_exceptions(model: Any) -> None:
    """Every key of the optics block has a generated control."""
    assert model._optics_panel.controls.exceptions == ()


def test_setting_every_optics_row_writes_every_key(model: Any) -> None:
    """Checking every row but the exclusive navigator form writes each of their keys."""
    rows = model._optics_panel.controls.all_rows()
    for path, row in rows.items():
        if path != 'psf.match_navigator':
            row.set_check.setChecked(True)
    assert _paths(model.sim_params['optics']) == sorted(set(rows) - {'psf.match_navigator'})


def test_a_loaded_optics_block_saves_unchanged(model: Any) -> None:
    """Loading an optics block that sets every key and saving it gives it back."""
    model.apply_scene({**_COISS_NAC, 'optics': copy.deepcopy(_FULL_OPTICS)})
    saved: dict[str, Any] = {}
    model._optics_panel.save(saved)
    assert saved['optics'] == _FULL_OPTICS


def test_a_loaded_empty_distortion_block_is_saved(model: Any) -> None:
    """An empty distortion block overrides the camera's distortion, so a save keeps it."""
    scene = {**_COISS_NAC, 'artifacts': {'instrument_defaults': True}, 'optics': {'distortion': {}}}
    model.apply_scene(scene)
    saved: dict[str, Any] = {}
    model._optics_panel.save(saved)
    assert saved['optics'] == {'distortion': {}}


def test_an_added_smear_entry_is_written(model: Any) -> None:
    """Adding a smear entry and setting its drift writes the entry."""
    entries = model._optics_panel.controls.lists['smear']
    entries.add_button.click()
    row = entries.entry_controls[0].rows['dv_px']
    row.set_check.setChecked(True)
    row.editor.setValue(2.5)
    assert model.sim_params['optics'] == {'smear': [{'dv_px': 2.5}]}


def test_removing_the_last_ghost_removes_the_optics_block(model: Any) -> None:
    """Removing the only ghost of an optics block that holds only that ghost removes the block."""
    model.apply_scene({**_COISS_NAC, 'optics': {'ghosts': [{'amplitude': 0.1}]}})
    model._optics_panel.controls.lists['ghosts'].remove_buttons[0].click()
    assert 'optics' not in model.sim_params


def test_the_navigator_form_is_written_alone(model: Any) -> None:
    """Checking the navigator-matched PSF writes its canonical form."""
    model._optics_panel.controls.all_rows()['psf.match_navigator'].set_check.setChecked(True)
    assert model.sim_params['optics'] == {'psf': {'match_navigator': True}}


def test_the_navigator_form_grays_out_the_kernel(model: Any) -> None:
    """While the navigator-matched PSF is set, the explicit kernel's keys are grayed out."""
    model.apply_scene({**_COISS_NAC, 'optics': {'psf': {'match_navigator': True}}})
    model._optics_panel.show_effective(model.sim_params)
    rows = model._optics_panel.controls.nested['psf'].rows
    assert sorted(key for key, row in rows.items() if row.unavailable) == sorted(PSF_KERNEL_KEYS)


def test_a_kernel_key_beside_the_navigator_form_shows_the_refusal(model: Any) -> None:
    """A kernel key set beside the navigator-matched PSF shows the rule's message."""
    model.apply_scene({**_COISS_NAC, 'optics': {'psf': {'match_navigator': True}}})
    model._optics_panel.controls.all_rows()['psf.sigma_v'].set_check.setChecked(True)
    model.display.update_image()
    assert model._optics_panel.refusal.text() == (
        "optics.psf.match_navigator: match_navigator is exclusive; drop ['sigma_v']"
    )


def test_an_unset_psf_key_shows_the_cameras_kernel(model: Any) -> None:
    """With the camera's optics turned on, each unset PSF key shows the camera's kernel.

    The wide angle camera's kernel has a Moffat wing, the form of a scene's own kernel, so
    every key of the scene's PSF block has a camera value.
    """
    scene = {**_COISS_NAC, 'instrument': 'coiss_wac', 'artifacts': {'instrument_defaults': True}}
    model.apply_scene(scene)
    model._optics_panel.show_effective(model.sim_params)
    psf = resolve_render_settings(parse_scene(model.sim_params)).psf
    assert psf is not None
    assert isinstance(psf.wing, MoffatWing)
    rows = model._optics_panel.controls.nested['psf'].rows
    shown = tuple(rows[key].editor.value() for key in ('sigma_v', 'w', 'r0', 'n'))
    assert shown == pytest.approx((psf.sigma_v, psf.w, psf.wing.r0, psf.wing.n))


def test_an_unset_distortion_key_shows_the_cameras_residual(model: Any) -> None:
    """With the camera's optics turned on, an unset k1 holds the camera's residual."""
    model.apply_scene({**_COISS_NAC, 'artifacts': {'instrument_defaults': True}})
    model._optics_panel.show_effective(model.sim_params)
    expected = resolve_render_settings(parse_scene(_COISS_NAC | model.sim_params)).distortion
    assert expected is not None
    row = model._optics_panel.controls.all_rows()['distortion.k1']
    row.set_check.setChecked(True)
    assert model.sim_params['optics']['distortion']['k1'] == expected.k1


def test_an_unset_center_shows_the_frame_center(model: Any) -> None:
    """An unset optical center shows the frame center, in pixel-corner coordinates."""
    model.apply_scene(dict(_COISS_NAC))
    model._optics_panel.show_effective(model.sim_params)
    rows = model._optics_panel.controls.nested['distortion'].rows
    assert (rows['center_v'].editor.value(), rows['center_u'].editor.value()) == (50.0, 70.0)


def test_the_linear_stray_light_grays_out_its_center(model: Any) -> None:
    """The linear stray light ignores its center, so the center rows are grayed out."""
    model.apply_scene(dict(_COISS_NAC))
    model._optics_panel.show_effective(model.sim_params)
    rows = model._optics_panel.controls.nested['stray_light'].rows
    unused = sorted(key for key, row in rows.items() if row.unavailable)
    assert unused == ['center_u', 'center_v']


def test_the_radial_stray_light_grays_out_its_direction(model: Any) -> None:
    """The radial stray light ignores its direction, so the direction row is grayed out."""
    model.apply_scene({**_COISS_NAC, 'optics': {'stray_light': {'model': 'radial'}}})
    model._optics_panel.show_effective(model.sim_params)
    rows = model._optics_panel.controls.nested['stray_light'].rows
    assert sorted(key for key, row in rows.items() if row.unavailable) == ['direction_deg']


# The number keys of the optics block's nested groups.
_NUMBER_PATHS = [
    'psf.sigma_v',
    'psf.sigma_u',
    'psf.w',
    'psf.r0',
    'psf.n',
    'distortion.k1',
    'distortion.k2',
    'distortion.center_v',
    'distortion.center_u',
    'distortion.nonradial_rms_px',
    'stray_light.amplitude',
    'stray_light.direction_deg',
    'stray_light.center_v',
    'stray_light.center_u',
]


@pytest.mark.parametrize('path', _NUMBER_PATHS)
@pytest.mark.parametrize('end', ['minimum', 'maximum'])
def test_an_optics_number_at_either_end_validates(model: Any, path: str, end: str) -> None:
    """An optics number set to its smallest or largest value is written and validates."""
    model.apply_scene(dict(_COISS_NAC))
    rows = model._optics_panel.controls.all_rows()
    # An explicit kernel needs its core width.
    rows['psf.sigma_v'].set_check.setChecked(True)
    row = rows[path]
    row.set_check.setChecked(True)
    limit = row.editor.minimum() if end == 'minimum' else row.editor.maximum()
    row.editor.setValue(limit)
    block, key = path.split('.')
    written = model.sim_params['optics'][block][key]
    assert written == limit
    validate_sim_params(copy.deepcopy(model.sim_params))


def test_an_unset_oversample_shows_the_full_renders_factor(model: Any) -> None:
    """An active PSF makes the full render oversample 4 times, which the unset row shows."""
    model.apply_scene({**_COISS_NAC, 'optics': {'psf': {'sigma_v': 1.0}}})
    model._oversample_panel.show_effective(model.sim_params)
    assert model._oversample_panel.controls.rows['oversample'].editor.value() == 4


def test_checking_oversample_writes_it_at_the_top_level(model: Any) -> None:
    """Checking the oversampling row writes the full render's factor at the top level."""
    model.apply_scene({**_COISS_NAC, 'optics': {'psf': {'sigma_v': 1.0}}})
    model._oversample_panel.controls.rows['oversample'].set_check.setChecked(True)
    assert model.sim_params['oversample'] == 4


def test_unchecking_oversample_removes_it(model: Any) -> None:
    """Unchecking the oversampling row removes the key from the scene."""
    model.apply_scene({**_COISS_NAC, 'oversample': 2})
    model._oversample_panel.controls.rows['oversample'].set_check.setChecked(False)
    assert 'oversample' not in model.sim_params


def test_the_displacement_is_grayed_out_without_a_reference_range(model: Any) -> None:
    """The ephemeris displacement is grayed out while the reference range is left out."""
    model.apply_scene({**_COISS_NAC, 'spk_error': {'dv_px': 1.0}})
    model._spk_error_panel.show_effective(model.sim_params)
    rows = model._spk_error_panel.controls.rows
    assert sorted(key for key, row in rows.items() if row.unavailable) == ['du_px', 'dv_px']


def test_a_reference_range_enables_the_displacement(model: Any) -> None:
    """Setting the reference range enables the displacement rows."""
    model.apply_scene({**_COISS_NAC, 'spk_error': {'reference_range_km': 1.0e6}})
    model._spk_error_panel.show_effective(model.sim_params)
    rows = model._spk_error_panel.controls.rows
    assert [key for key, row in rows.items() if row.unavailable] == []


def test_a_loaded_spk_error_block_saves_unchanged(model: Any) -> None:
    """Loading an ephemeris error and saving it gives it back."""
    block = {'dv_px': 0.5, 'du_px': -0.5, 'reference_range_km': 1000.0}
    model.apply_scene({**_COISS_NAC, 'spk_error': dict(block)})
    saved: dict[str, Any] = {}
    model._spk_error_panel.save(saved)
    assert saved['spk_error'] == block


def test_a_body_without_a_range_shows_its_refusal_in_the_spk_panel(model: Any) -> None:
    """A body whose range the ephemeris error needs shows the rule in the ephemeris panel."""
    body = {'semi_a_px': 20.0, 'semi_b_px': 15.0}
    model.apply_scene({**_COISS_NAC, 'bodies': [body]})
    model._spk_error_panel.controls.rows['reference_range_km'].set_check.setChecked(True)
    model.display.update_image()
    assert model._spk_error_panel.refusal.text() == (
        'bodies[0].range_km: required when spk_error is set'
    )


def test_a_refused_scene_classifies_the_stray_light_keys_by_its_model(model: Any) -> None:
    """A stray light model changed to radial frees its center under an unrelated refusal."""
    scene = {**_COISS_NAC, 'size_v': -1, 'optics': {'stray_light': {'model': 'radial'}}}
    reasons = optics_unused_keys(scene)
    assert reasons is not None
    assert 'stray_light.center_v' not in reasons
    assert 'stray_light.direction_deg' in reasons


@pytest.mark.parametrize('key', ['optics', 'psf', 'stray_light'])
def test_an_unreadable_optics_block_has_no_unused_keys(key: str) -> None:
    """A block that is present but not a mapping leaves the unused keys unknown."""
    scene: dict[str, Any] = {'optics': [] if key == 'optics' else {key: []}}
    assert optics_unused_keys(scene) is None


def _set_real_frame_row(row: Any, value: str) -> None:
    """Check a real-frame row and give it a value, as the operator does."""
    row.set_check.setChecked(True)
    if hasattr(row.editor, 'setCurrentText'):
        row.editor.setCurrentText(value)
    else:
        row.editor.setText(value)
        row.editor.editingFinished.emit()


def test_the_real_frame_dataset_offers_every_dataset_but_sim(model: Any) -> None:
    """The dataset row lists the registered datasets that hold real frames."""
    model.apply_scene(dict(_COISS_NAC))
    editor = model._real_frame_panel.controls.rows['dataset'].editor
    offered = [editor.itemText(index) for index in range(editor.count())]
    assert 'coiss_saturn' in offered
    assert 'sim' not in offered


def test_setting_both_real_frame_rows_writes_the_block(model: Any) -> None:
    """Setting the dataset and the image writes the real_frame block."""
    model.apply_scene(dict(_COISS_NAC))
    rows = model._real_frame_panel.controls.rows
    _set_real_frame_row(rows['dataset'], 'coiss_saturn')
    _set_real_frame_row(rows['image'], 'N1497129020')
    assert model.sim_params['real_frame'] == {
        'dataset': 'coiss_saturn',
        'image': 'N1497129020',
    }


def test_clearing_both_real_frame_rows_removes_the_block(model: Any) -> None:
    """Unchecking both rows removes the real_frame block from the scene."""
    block = {'dataset': 'coiss_saturn', 'image': 'N1497129020'}
    model.apply_scene({**_COISS_NAC, 'real_frame': dict(block)})
    rows = model._real_frame_panel.controls.rows
    rows['dataset'].set_check.setChecked(False)
    rows['image'].set_check.setChecked(False)
    assert 'real_frame' not in model.sim_params


def test_one_real_frame_row_is_refused_with_its_reason(model: Any) -> None:
    """A block with only the dataset is refused, and the panel shows the missing key."""
    model.apply_scene(dict(_COISS_NAC))
    _set_real_frame_row(model._real_frame_panel.controls.rows['dataset'], 'coiss_saturn')
    model.display.update_image()
    assert model._real_frame_panel.refusal.text() == (
        "real_frame: missing required keys: ['image']"
    )


def test_a_loaded_real_frame_block_saves_unchanged(model: Any) -> None:
    """Loading a real frame and saving it gives it back."""
    block = {'dataset': 'coiss_saturn', 'image': 'N1497129020'}
    model.apply_scene({**_COISS_NAC, 'real_frame': dict(block)})
    saved: dict[str, Any] = {}
    model._real_frame_panel.save(saved)
    assert saved['real_frame'] == block
