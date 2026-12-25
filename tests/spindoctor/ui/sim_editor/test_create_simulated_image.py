"""GUI smoke tests for ``spindoctor.cli.sd_create_simulated_image``.

These cover the ``SceneFiles.load`` YAML-load path, specifically that a
``ring_system`` block round-trips into the data model, and that a missing
``closest_planet`` falls back to ``SATURN`` without raising
(``QComboBox.findText(None)`` would otherwise raise ``TypeError``).
"""

import importlib
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ruamel.yaml import YAML

from spindoctor.sim.render.driver import render_scene
from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.io import load_sim_scene, save_sim_scene
from spindoctor.sim.scene.validate import validate_sim_params

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

try:
    from PyQt6.QtCore import QCoreApplication, QEvent
    from PyQt6.QtWidgets import QApplication, QFileDialog, QMessageBox, QPushButton
except (ImportError, OSError) as exc:
    pytest.skip(
        f'PyQt6/QtWidgets not available: {exc}',
        allow_module_level=True,
    )

from tests.spindoctor.ui.sim_editor.sim_editor_waits import render_fully

# The driver is an importable module under the ``spindoctor.cli`` package.
ncsi = importlib.import_module('spindoctor.cli.sd_create_simulated_image')


@pytest.fixture
def model(qapp: QApplication) -> Any:
    """A freshly constructed simulated-image GUI model."""
    return ncsi.CreateSimulatedImageModel()


def _load_scene_with(
    monkeypatch: pytest.MonkeyPatch,
    model: Any,
    tmp_path: Path,
    payload: dict[str, Any],
) -> None:
    """Merge ``payload`` into a minimal valid scene, write it, and drive ``SceneFiles.load``."""
    scene: dict[str, Any] = {
        'schema_version': 2,
        'scene_name': 'params',
        'instrument': 'generic',
        'size_v': 128,
        'size_u': 128,
        'random_seed': 42,
        **payload,
    }
    scene_path = tmp_path / 'params.yaml'
    yaml = YAML(typ='safe')
    with scene_path.open('w') as handle:
        yaml.dump(scene, handle)
    monkeypatch.setattr(
        QFileDialog,
        'getOpenFileName',
        staticmethod(lambda *a, **k: (str(scene_path), 'YAML')),
    )

    # ``SceneFiles.load`` swallows exceptions into a critical dialog; surface any
    # such failure as a test error instead so a regression is visible.
    def _fail_on_critical(*args: Any, **kwargs: Any) -> None:
        raise AssertionError(f'SceneFiles.load raised an error dialog: {args!r}')

    monkeypatch.setattr(QMessageBox, 'critical', staticmethod(_fail_on_critical))
    model.scene_files.load()


def test_load_ring_system_block_round_trips(
    monkeypatch: pytest.MonkeyPatch, model: Any, tmp_path: Path
) -> None:
    """Loading a ring_system block carries it into the data model verbatim."""
    ring_system = {
        'planet': 'SATURN',
        'range_km': 1000.0,
        'geometry': {
            'center_v': 64.0,
            'center_u': 64.0,
            'opening_deg_obs': 90.0,
            'node_deg': 0.0,
        },
        'features': [
            {
                'name': 'R1',
                'kind': 'ringlet',
                'tau': 1.0,
                'width_km': 10.0,
                'navigable': True,
                'orbit': {'a_km': 30.0},
            }
        ],
    }
    planet = {
        'name': 'SATURN',
        'center_v': 64.0,
        'center_u': 64.0,
        'semi_a_km': 1.0,
        'semi_b_km': 1.0,
        'semi_c_km': 1.0,
        'sub_observer_lat_deg': 90.0,
        'rotation_z': 180.0,
        'range_km': 1000.0,
    }
    _load_scene_with(monkeypatch, model, tmp_path, {'ring_system': ring_system, 'bodies': [planet]})
    assert model.sim_params['ring_system'] == ring_system


def test_load_missing_closest_planet_leaves_it_out(
    monkeypatch: pytest.MonkeyPatch, model: Any, tmp_path: Path
) -> None:
    """A scene that leaves out ``closest_planet`` loads without it."""
    _load_scene_with(monkeypatch, model, tmp_path, {})
    assert 'closest_planet' not in model.sim_params


def test_load_explicit_closest_planet_is_preserved(
    monkeypatch: pytest.MonkeyPatch, model: Any, tmp_path: Path
) -> None:
    """A real ``closest_planet`` value is preserved in the data model."""
    _load_scene_with(monkeypatch, model, tmp_path, {'closest_planet': 'JUPITER'})
    assert model.sim_params['closest_planet'] == 'JUPITER'


def test_default_instrument_is_generic(model: Any) -> None:
    """A fresh model defaults to the generic (instrument-agnostic) frame."""
    assert model.sim_params['instrument'] == 'generic'


def test_instrument_combo_drives_sim_params(model: Any) -> None:
    """Selecting an instrument updates the data model's instrument."""
    model._general_panel.controls.all_rows()['instrument'].editor.setCurrentText('coiss_nac')
    assert model.sim_params['instrument'] == 'coiss_nac'


def test_load_instrument_syncs_combo(
    monkeypatch: pytest.MonkeyPatch, model: Any, tmp_path: Path
) -> None:
    """Loading a scene with an instrument syncs both the model and the combo."""
    _load_scene_with(monkeypatch, model, tmp_path, {'instrument': 'gossi'})
    assert model.sim_params['instrument'] == 'gossi'
    assert model._general_panel.controls.all_rows()['instrument'].editor.currentText() == 'gossi'


def test_load_preserves_noise_block(
    monkeypatch: pytest.MonkeyPatch, model: Any, tmp_path: Path
) -> None:
    """Loading a scene round-trips the catalog-only noise block."""
    noise = {'poisson': False, 'read_noise_dn': 12.0}
    _load_scene_with(monkeypatch, model, tmp_path, {'noise': noise})
    assert model.sim_params['noise'] == noise


def test_default_has_no_dead_background_noise_key(model: Any) -> None:
    """The inert background_noise_intensity key is gone from the defaults."""
    assert 'background_noise_intensity' not in model.sim_params


def test_a_blank_scene_renders_as_its_saved_file(model: Any, tmp_path: Path) -> None:
    """A new editor scene, saved and loaded back, renders the same preview."""
    path = tmp_path / 'blank.yaml'
    save_sim_scene(model.sim_params, path)
    loaded = load_sim_scene(path)
    edited, _ = render_scene(model.sim_params, ignore_offset=True, preview=True)
    from_file, _ = render_scene(loaded, ignore_offset=True, preview=True)
    assert np.array_equal(edited, from_file)


def test_saturation_overlay_defaults_off(model: Any) -> None:
    """The saturation overlay starts disabled."""
    assert model.display.show_saturation_overlay is False


def test_toggle_saturation_overlay_sets_flag(model: Any) -> None:
    """Checking the overlay box flips the display flag."""
    model._saturation_overlay_check.setChecked(True)
    assert model.display.show_saturation_overlay is True


def test_saturation_dn_for_raw_instrument(model: Any) -> None:
    """A raw-DN instrument reports its saturation DN."""
    model.sim_params['instrument'] = 'coiss_nac'
    model.display.update_image()
    assert model.display.current_saturation_dn() == 4095.0


def test_saturation_dn_follows_the_scene_detector_block(model: Any) -> None:
    """The overlay's level is the ceiling the frame is clipped at, the scene's own here."""
    model.sim_params['instrument'] = 'coiss_nac'
    model.sim_params['detector'] = {'saturation_dn': 2047.0}
    model.display.update_image()
    assert model.display.current_saturation_dn() == 2047.0


def test_saturation_dn_none_for_calibrated_instrument(model: Any) -> None:
    """A calibrated-IF instrument has no saturation DN."""
    model.sim_params['instrument'] = 'vgiss_1_nac'
    model.display.update_image()
    assert model.display.current_saturation_dn() is None


def test_saturation_overlay_updates_status(model: Any) -> None:
    """Enabling the overlay renders and reports a saturation fraction."""
    model.sim_params['instrument'] = 'coiss_nac'
    model.display.update_image()
    model._saturation_overlay_check.setChecked(True)
    assert 'Saturated' in model.display.saturation_label.text()


def test_saturation_overlay_off_clears_status(model: Any) -> None:
    """Disabling the overlay clears the saturation status."""
    model.sim_params['instrument'] = 'coiss_nac'
    model.display.update_image()
    model._saturation_overlay_check.setChecked(True)
    model._saturation_overlay_check.setChecked(False)
    assert model.display.saturation_label.text() == ''


@pytest.mark.parametrize(('instrument', 'units'), [('coiss_nac', 'DN'), ('vgiss_1_nac', 'I/F')])
def test_units_label_names_the_rendered_units(model: Any, instrument: str, units: str) -> None:
    """The status bar names the rendered frame's units after the full render."""
    model.sim_params['instrument'] = instrument
    render_fully(model)
    assert model.display.units_label.text().split(' ')[0] == units


def _set_body_scene(
    model: Any, *, instrument: str, semi_px: float, center_u: float, offset_u: float
) -> None:
    """Set the editor's scene to a 128 x 128 frame holding one full-phase white Rhea."""
    model.sim_params.pop('noise', None)
    model.sim_params.update(
        {
            'size_v': 128,
            'size_u': 128,
            'instrument': instrument,
            'random_seed': 42,
            'offset_v': 0.0,
            'offset_u': offset_u,
            'bodies': [
                {
                    'name': 'RHEA',
                    'normal_albedo': 1.0,
                    'center_v': 64.0,
                    'center_u': center_u,
                    'semi_a_km': semi_px,
                    'range_km': 1.0e6,
                    'semi_b_km': semi_px,
                    'semi_c_km': semi_px,
                }
            ],
            'sun': {'illumination_angle': 0.0, 'phase_angle': 0.0},
        }
    )


def test_units_label_leaves_the_vgiss_sky_out_of_the_marker_count(model: Any) -> None:
    """A vgiss frame's dark sky sits above the 0 marker, and the label stays quiet."""
    _set_body_scene(model, instrument='vgiss_1_nac', semi_px=43.0, center_u=64.0, offset_u=0.0)
    model.sim_params['exposure_sec'] = 0.2986
    render_fully(model)
    assert model.display.units_label.text() == 'I/F 0.01176 to 1.016'


def test_units_label_clears_after_a_failed_render(
    model: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed render leaves the label empty rather than describing the previous frame."""
    model.sim_params['instrument'] = 'coiss_nac'
    model.display.update_image()

    def _fail(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError('render failed')

    render_display = importlib.import_module('spindoctor.ui.sim_editor.render_display')
    monkeypatch.setattr(render_display, 'render_scene', _fail)
    monkeypatch.setattr(QMessageBox, 'critical', lambda *args, **kwargs: None)
    model.display.update_image()
    assert model.display.units_label.text() == ''


def test_psf_preview_collapsed_by_default(model: Any) -> None:
    """The PSF preview pane starts collapsed with its inset hidden."""
    assert model.psf_preview.group.isChecked() is False
    assert model.psf_preview.image_label.isVisibleTo(model.psf_preview.group) is False


def test_psf_preview_expands_and_annotates(model: Any) -> None:
    """Expanding the pane shows the PSF inset and its sigma / FWHM."""
    model.sim_params['instrument'] = 'coiss_nac'
    model.psf_preview.group.setChecked(True)
    assert model.psf_preview.image_label.isVisibleTo(model.psf_preview.group) is True
    assert not model.psf_preview.image_label.pixmap().isNull()
    assert 'sigma' in model.psf_preview.info_label.text()


def test_psf_preview_tracks_instrument(model: Any) -> None:
    """Switching instruments updates the PSF sigma shown."""
    model.psf_preview.group.setChecked(True)
    model._general_panel.controls.all_rows()['instrument'].editor.setCurrentText('coiss_nac')
    coiss_text = model.psf_preview.info_label.text()
    model._general_panel.controls.all_rows()['instrument'].editor.setCurrentText('gossi')
    gossi_text = model.psf_preview.info_label.text()
    assert coiss_text != gossi_text


def _no_critical(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make any error dialog raise so failures surface as test errors."""

    def _raise(*args: Any, **kwargs: Any) -> None:
        raise AssertionError(f'error dialog raised: {args!r}')

    monkeypatch.setattr(QMessageBox, 'critical', staticmethod(_raise))


def test_save_scene_writes_valid_yaml(
    monkeypatch: pytest.MonkeyPatch, model: Any, tmp_path: Path
) -> None:
    """Saving a scene writes a YAML the schema validates."""
    from spindoctor.sim.scene.io import load_sim_scene

    model.sim_params['instrument'] = 'coiss_nac'
    model.sim_params['size_v'] = 128
    model.sim_params['size_u'] = 128
    out = tmp_path / 'myscene.yaml'
    monkeypatch.setattr(
        QFileDialog, 'getSaveFileName', staticmethod(lambda *a, **k: (str(out), 'YAML'))
    )
    _no_critical(monkeypatch)
    model.scene_files.save()
    scene = load_sim_scene(out)
    assert scene['instrument'] == 'coiss_nac'
    assert scene['scene_name'] == 'myscene'
    assert scene['size_v'] == 128
    assert scene['size_u'] == 128


def _declare_then_edit_read_noise(model: Any) -> None:
    """Give the model a declared read-noise coincidence, then edit the planted value."""
    # The generic camera's star limit reads the published read noise.
    model.sim_params['instrument'] = 'generic'
    model.sim_params['noise'] = {'read_noise_dn': 5.0}
    model.sim_params['detector'] = {'saturation_dn': 4000.0}
    model.sim_params['instrument_config'] = {
        'noise': {'read_noise_dn': 4.0, 'saturation_dn': 4000.0}
    }
    model.sim_params['published_equals_truth'] = [
        'detector.saturation_dn',
        'noise.read_noise_dn',
    ]


def test_save_scene_keeps_a_declaration_an_edit_made_stale(
    monkeypatch: pytest.MonkeyPatch, model: Any, tmp_path: Path
) -> None:
    """A save keeps every declared path in the edited scene, even one an edit made stale."""
    _declare_then_edit_read_noise(model)
    out = tmp_path / 'stale.yaml'
    monkeypatch.setattr(
        QFileDialog, 'getSaveFileName', staticmethod(lambda *a, **k: (str(out), 'YAML'))
    )
    monkeypatch.setattr(QMessageBox, 'critical', staticmethod(lambda *a, **k: None))
    model.scene_files.save()
    assert model.sim_params['published_equals_truth'] == [
        'detector.saturation_dn',
        'noise.read_noise_dn',
    ]


def test_save_scene_with_a_stale_declaration_shows_the_refusal(
    monkeypatch: pytest.MonkeyPatch, model: Any, tmp_path: Path
) -> None:
    """The save of a scene with a stale declaration shows the validator's refusal."""
    _declare_then_edit_read_noise(model)
    out = tmp_path / 'stale.yaml'
    monkeypatch.setattr(
        QFileDialog, 'getSaveFileName', staticmethod(lambda *a, **k: (str(out), 'YAML'))
    )
    shown: list[str] = []
    monkeypatch.setattr(
        QMessageBox, 'critical', staticmethod(lambda *a, **k: shown.append(str(a[2])))
    )
    model.scene_files.save()
    assert "published_equals_truth lists ['noise.read_noise_dn']" in ''.join(shown)


def _stale_scene_loaded(model: Any) -> None:
    """Load a scene whose noise.read_noise_dn declaration is stale next to a valid one."""
    _declare_then_edit_read_noise(model)
    model.apply_scene(model.sim_params)


def test_the_declarations_panel_marks_and_explains_a_stale_declaration(model: Any) -> None:
    """A stale declaration is marked in its row and its refusal shows in the panel."""
    _stale_scene_loaded(model)
    panel = model._declarations_panel
    assert panel.stale_paths == ['noise.read_noise_dn']
    assert 'published_equals_truth lists' in panel.refusal.text()


def test_an_unrelated_refusal_keeps_the_stale_mark(model: Any) -> None:
    """A refusal that never reaches the declarations still leaves a stale one marked."""
    _stale_scene_loaded(model)
    panel = model._declarations_panel
    panel.show_refusal(SimSceneValidationError('expected.status: an unrelated refusal'))
    assert panel.stale_paths == ['noise.read_noise_dn']


def test_removing_a_stale_declaration_lets_the_scene_validate_and_save(
    monkeypatch: pytest.MonkeyPatch, model: Any, tmp_path: Path
) -> None:
    """The remove button deletes the stale path, so the scene validates and saves."""
    _stale_scene_loaded(model)
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
    button = model._declarations_panel._group.findChild(QPushButton, 'remove_noise.read_noise_dn')
    assert button is not None
    button.click()
    validate_sim_params(model.sim_params)
    out = tmp_path / 'fixed.yaml'
    monkeypatch.setattr(
        QFileDialog, 'getSaveFileName', staticmethod(lambda *a, **k: (str(out), 'YAML'))
    )
    monkeypatch.setattr(QMessageBox, 'critical', staticmethod(lambda *a, **k: None))
    model.scene_files.save()
    assert out.exists()


def test_removing_one_declaration_keeps_the_others(model: Any) -> None:
    """The scene keeps every declaration but the removed one, in order."""
    _stale_scene_loaded(model)
    model._declarations_panel.remove('noise.read_noise_dn')
    assert model.sim_params['published_equals_truth'] == ['detector.saturation_dn']


def test_removing_the_last_declaration_drops_the_key(model: Any) -> None:
    """Removing every declaration leaves the scene without the key."""
    _stale_scene_loaded(model)
    model._declarations_panel.remove('noise.read_noise_dn')
    model._declarations_panel.remove('detector.saturation_dn')
    assert 'published_equals_truth' not in model.sim_params


def test_a_declaration_round_trips_through_the_panel_unchanged(model: Any) -> None:
    """A load and a save of the declarations panel keeps every path, in order."""
    _stale_scene_loaded(model)
    scene: dict[str, Any] = {}
    model._declarations_panel.save(scene)
    assert scene['published_equals_truth'] == ['detector.saturation_dn', 'noise.read_noise_dn']


def test_load_scene_populates_model(
    monkeypatch: pytest.MonkeyPatch, model: Any, tmp_path: Path
) -> None:
    """Loading a scene YAML populates the data model from it."""
    scene_yaml = tmp_path / 'loadme.yaml'
    scene_yaml.write_text(
        'schema_version: 2\nscene_name: loadme\ninstrument: gossi\n'
        'size_v: 96\nsize_u: 96\nrandom_seed: 5\n'
    )
    monkeypatch.setattr(
        QFileDialog, 'getOpenFileName', staticmethod(lambda *a, **k: (str(scene_yaml), 'YAML'))
    )
    _no_critical(monkeypatch)
    model.scene_files.load()
    assert model.sim_params['instrument'] == 'gossi'
    assert model.sim_params['size_v'] == 96


def test_scene_round_trips_through_gui(
    monkeypatch: pytest.MonkeyPatch, model: Any, tmp_path: Path
) -> None:
    """A scene saved then loaded preserves instrument, size, and a body."""
    model.sim_params['instrument'] = 'coiss_nac'
    model.sim_params['size_v'] = 100
    model.sim_params['size_u'] = 100
    model.sim_params['bodies'] = [
        {
            'name': 'B',
            'center_v': 50.0,
            'center_u': 50.0,
            'semi_a_km': 20.0,
            'range_km': 1.0e6,
            'semi_b_km': 20.0,
        }
    ]
    out = tmp_path / 'rt.yaml'
    monkeypatch.setattr(
        QFileDialog, 'getSaveFileName', staticmethod(lambda *a, **k: (str(out), 'YAML'))
    )
    monkeypatch.setattr(
        QFileDialog, 'getOpenFileName', staticmethod(lambda *a, **k: (str(out), 'YAML'))
    )
    _no_critical(monkeypatch)
    model.scene_files.save()
    model.sim_params['instrument'] = 'generic'
    model.scene_files.load()
    assert model.sim_params['instrument'] == 'coiss_nac'
    assert model.sim_params['size_v'] == 100
    assert model.sim_params['bodies'][0]['name'] == 'B'


def test_full_parameter_round_trip(
    model: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Every newly exposed parameter survives a GUI save -> load scene cycle."""
    model.sim_params.update(
        {
            'instrument': 'coiss_nac',
            'size_v': 128,
            'size_u': 128,
            'offset_v': 1.4,
            'offset_u': -0.6,
            'offset_rotation_deg': 1.5,
            'exposure_sec': 2.5,
            'noise_seed': 9,
            'time': 315576066.184,
            'fit_camera_rotation': True,
            'noise': {'poisson': True, 'read_noise_dn': 4.0},
            'detector': {'bias_dn': 18.0},
            'optics': {
                'stray_light': {
                    'amplitude': 0.3,
                    'direction_deg': 35.0,
                    'model': 'radial',
                    'center_v': 40.0,
                    'center_u': 50.0,
                }
            },
            'bodies': [
                {
                    'name': 'B',
                    'center_v': 64.0,
                    'center_u': 64.0,
                    'semi_a_km': 45.0,
                    'semi_b_km': 35.0,
                    'semi_c_km': 30.0,
                    'shape_model': 'polyhedral_mesh',
                    'mesh_lumpiness': 0.4,
                    'mesh_seed': 3,
                    'mesh_n_lat': 20,
                    'mesh_n_lon': 40,
                    'pose_euler_deg': [10.0, 35.0, 0.0],
                    'range_km': 833319.4,
                    'nav_override': {
                        'shape_model': 'ellipsoid',
                        'mesh_lumpiness': 0.0,
                        'pose_euler_deg': [10.0, 35.0, 0.0],
                    },
                }
            ],
            'star_smear': [1.0, -2.0],
            'stars': [
                {
                    'name': 'S',
                    'v': 30.0,
                    'u': 40.0,
                    'vmag': 6.0,
                    'spectral_class': 'K5',
                }
            ],
        }
    )
    out = tmp_path / 'full_round_trip.yaml'
    monkeypatch.setattr(
        QFileDialog, 'getSaveFileName', staticmethod(lambda *a, **k: (str(out), 'YAML'))
    )
    monkeypatch.setattr(
        QFileDialog, 'getOpenFileName', staticmethod(lambda *a, **k: (str(out), 'YAML'))
    )
    _no_critical(monkeypatch)
    model.scene_files.save()
    model.apply_scene({'size_v': 64, 'size_u': 64})  # wipe state
    model.scene_files.load()
    p = model.sim_params
    assert p['offset_rotation_deg'] == 1.5
    assert p['exposure_sec'] == 2.5
    assert p['noise_seed'] == 9
    assert p['time'] == 315576066.184
    assert p['fit_camera_rotation'] is True
    assert p['detector']['bias_dn'] == 18.0
    assert p['optics']['stray_light']['center_v'] == 40.0
    body = p['bodies'][0]
    assert body['mesh_n_lat'] == 20
    assert body['mesh_n_lon'] == 40
    assert body['range_km'] == 833319.4
    assert body['nav_override']['shape_model'] == 'ellipsoid'
    star = p['stars'][0]
    assert p['star_smear'] == [1.0, -2.0]
    assert star['spectral_class'] == 'K5'


def test_help_prints_usage_without_qt(capsys: pytest.CaptureFixture[str]) -> None:
    """--help exits before any Qt application is constructed."""
    from spindoctor.ui.sim_editor.main_window import main

    with pytest.raises(SystemExit) as excinfo:
        main(['--help'])
    assert excinfo.value.code == 0
    out = capsys.readouterr().out
    assert 'sd_create_simulated_image' in out
    assert 'scene' in out


def test_arg_parser_accepts_optional_scene_path() -> None:
    """The positional scene argument parses to a Path (or None when omitted)."""
    from spindoctor.ui.sim_editor.main_window import build_arg_parser

    parser = build_arg_parser()
    args = parser.parse_args(['scene.yaml'])
    assert args.scene == Path('scene.yaml')
    args = parser.parse_args([])
    assert args.scene is None


def test_load_scene_file_opens_scene(
    monkeypatch: pytest.MonkeyPatch, model: Any, tmp_path: Path
) -> None:
    """The command-line loader applies a scene through the Load Scene machinery."""

    def _raise(*args: Any, **kwargs: Any) -> None:
        raise AssertionError(f'error dialog raised: {args!r}')

    monkeypatch.setattr(QMessageBox, 'critical', staticmethod(_raise))
    scene = {
        'schema_version': 2,
        'scene_name': 'cli_open',
        'instrument': 'coiss_nac',
        'size_v': 96,
        'size_u': 96,
        'random_seed': 5,
        'offset_v': 1.5,
        'bodies': [
            {
                'name': 'RHEA',
                'center_v': 48.0,
                'center_u': 48.0,
                'semi_a_km': 20.0,
                'range_km': 1.0e6,
                'semi_b_km': 16.0,
                'semi_c_km': 15.0,
            }
        ],
    }
    path = tmp_path / 'cli_open.yaml'
    yaml = YAML(typ='safe')
    with path.open('w') as handle:
        yaml.dump(scene, handle)
    model.scene_files.load_file(path)
    assert model.sim_params['size_v'] == 96
    assert model.sim_params['offset_v'] == 1.5
    assert model.sim_params['bodies'][0]['name'] == 'RHEA'


def test_load_scene_file_reports_invalid_scene(
    monkeypatch: pytest.MonkeyPatch, model: Any, tmp_path: Path
) -> None:
    """An invalid scene surfaces the error dialog and leaves the model as-is."""
    calls: list[str] = []
    monkeypatch.setattr(
        QMessageBox, 'critical', staticmethod(lambda *a, **k: calls.append(str(a[2])))
    )
    path = tmp_path / 'broken.yaml'
    path.write_text('schema_version: 2\nscene_name: broken\n')
    before = dict(model.sim_params)
    model.scene_files.load_file(path)
    assert len(calls) == 1
    assert 'Failed to load scene' in calls[0]
    assert model.sim_params['size_v'] == before['size_v']


def test_psf_preview_follows_an_edited_published_sigma(model: Any) -> None:
    """Editing instrument_config.star_psf_sigma changes the sigma that the inset reports."""
    model.sim_params['instrument'] = 'coiss_nac'
    model.psf_preview.group.setChecked(True)
    row = model._instrument_config_panel.controls.all_rows()['star_psf_sigma']
    row.set_check.setChecked(True)
    row.editor.setValue(1.25)
    assert 'sigma = 1.25 px' in model.psf_preview.info_label.text()
