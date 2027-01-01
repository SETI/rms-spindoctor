"""Round-trip acceptance tests for the ``sd_create_simulated_image`` editor.

These prove the editor's data model preserves loss-free scene round-tripping:

* A v2 scene exercising the full current key inventory loads into the editor,
  survives a single edit through the editor's data model, and re-saves with
  every other block byte-for-byte identical in meaning (loaded dicts compared,
  not raw bytes).
* A scene authored entirely through the GUI (added body / ring / star) is
  idempotent under save -> load -> save -> load.
* Loading a scene syncs every group / checkbox state, and a partial block
  survives an edit without gaining backfilled keys.

The per-tab widget-state tests (absent-key discipline, per-key edits) live in
``test_sim_editor_tabs``.  Qt runs headless (offscreen platform).
"""

import dataclasses
import os
import types
import typing
from pathlib import Path
from typing import Any, get_type_hints

import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

try:
    from PyQt6.QtWidgets import QApplication, QFileDialog, QMessageBox
except (ImportError, OSError) as exc:
    pytest.skip(
        f'PyQt6/QtWidgets not available: {exc}',
        allow_module_level=True,
    )

from tests.spindoctor.sim.scenes import settings_for
from tests.spindoctor.ui.sim_editor.sim_editor_rows import set_row

from spindoctor.sim.scene.boundary import TOP_LEVEL_KEYS
from spindoctor.sim.scene.declare import scene_key, typed_blocks
from spindoctor.sim.scene.io import load_sim_scene, save_sim_scene
from spindoctor.sim.scene.truth import Scene
from spindoctor.sim.scene.validate import validate_sim_params
from spindoctor.ui.sim_editor import CreateSimulatedImageModel
from spindoctor.ui.sim_editor import field_row as field_row_module
from spindoctor.ui.sim_editor.block_controls import EntryList
from spindoctor.ui.sim_editor.field_row import FieldRow

# A v2 scene exercising the full current key inventory: every top-level key,
# and every per-object idealized and truth key across two bodies (one per
# render path), a ring, and a star.
_FULL_SCENE: dict[str, Any] = {
    'instrument': 'coiss_nac',
    'size_v': 128,
    'size_u': 128,
    'random_seed': 7,
    'noise_seed': 11,
    'exposure_sec': 2.5,
    'offset_v': 1.25,
    'offset_u': -0.75,
    'offset_rotation_deg': 3.5,
    'closest_planet': 'SATURN',
    'time': 100.0,
    'ring_epoch': 50.0,
    'camera_projection': 'perspective',
    'sky_counts': {'a': -3.0, 'b': 0.35, 'density_factor': 8.0, 'diffuse_e_per_px': 2.5},
    'star_catalog_scatter_px': 0.4,
    'sun': {'illumination_angle': 30.0, 'phase_angle': 20.0},
    'expected': {
        'status': 'success',
        'confidence_tier': 'high',
        'status_reason': 'ok',
    },
    'fit_camera_rotation': True,
    'noise': {
        'poisson': True,
        'read_noise_dn': 6.0,
        'cosmic_ray_events_per_pixel_per_sec': 0.001,
    },
    'oversample': 2,
    'optics': {
        'psf': {'sigma_v': 0.6, 'sigma_u': 0.5, 'w': 0.02, 'r0': 2.0, 'n': 3.0},
        'smear': [
            {'dv_px': 1.0, 'du_px': 0.0, 'object_class': 'all'},
            {'dv_px': 0.0, 'du_px': 2.0, 'object_class': 'stars'},
        ],
        'distortion': {
            'k1': 0.01,
            'k2': 0.0,
            'center_v': 40.0,
            'center_u': 50.0,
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
    },
    'spk_error': {'dv_px': 0.5, 'du_px': -0.5, 'reference_range_km': 1000.0},
    'detector': {
        'gain_state': 2,
        'detector_model': 'ccd',
        'bias_dn': 18.0,
        'saturation_dn': 4000.0,
        'full_well_dn': 3900.0,
        'quantization': 'exact',
        'missing_data_rate': 0.01,
        'star_color_mag_per_bv': 0.3,
    },
    'artifacts': {
        'instrument_defaults': True,
        'adversarial': True,
        # One telemetry structured loss and two detector modes, all available on
        # coiss_nac, so the round-trip exercises the generated mode panels, not only
        # the two switches.
        'missing_lines': {'expected_events': 2.0, 'contiguous_run': True},
        'banding': {'probability': 0.5, 'amplitude': 3.0},
        'bloom': {'probability': 1.0},
    },
    'instrument_config': {'star_psf_sigma': 1.3},
    # The full body key inventory is split across the two render paths it
    # belongs to: the mesh body carries the mesh-appearance keys (relief,
    # shading, detail, pose scatter), and the ellipsoid body carries the
    # ellipsoid-only appearance keys the validator rejects on a mesh body
    # (craters, photometric laws, surface texture, transits, atmosphere).
    'bodies': [
        {
            'name': 'Mimas',
            'shape_model': 'polyhedral_mesh',
            'center_v': 40.0,
            'center_u': 40.0,
            'semi_a_km': 30.0,
            'semi_b_km': 25.0,
            'semi_c_km': 22.5,
            'range_km': 1000.0,
            'mesh_lumpiness': 0.4,
            'mesh_n_lat': 20,
            'mesh_n_lon': 40,
            'mesh_seed': 3,
            'mesh_detail_octaves': 2,
            'pose_euler_deg': [10.0, 35.0, 0.0],
            'limb_relief_rms': 0.015,
            'limb_relief_corr_deg': 12.0,
            'shading': 'gouraud',
            'pose_scatter': {'sigma_deg': 1.5},
            'anti_aliasing': 0.5,
            'nav_override': {'semi_a_km': 40.0},
        },
        {
            'name': 'Tethys',
            'center_v': 96.0,
            'center_u': 96.0,
            'semi_a_km': 22.0,
            'semi_b_km': 18.0,
            'semi_c_km': 16.0,
            'rotation_z': 12.0,
            'sub_observer_lat_deg': 8.0,
            'range_km': 3000.0,
            'crater_fill': 1.5,
            'crater_min_radius': 0.05,
            'crater_max_radius': 0.2,
            'crater_power_law_exponent': 3.0,
            'crater_relief_scale': 0.6,
            'photometric_law': 'minnaert',
            'minnaert_k': 0.6,
            'normal_albedo': 0.45,
            'opposition_surge': {'amplitude': 0.4, 'width_deg': 5.0},
            'albedo_texture': {
                'rms': 0.05,
                'corr_km': 18.0,
                'spots': [
                    {'lat_deg': 10.0, 'lon_deg': 45.0, 'radius_deg': 8.0, 'albedo_factor': 0.7}
                ],
            },
            'disc_texture': {
                'band_amplitude': 0.1,
                'band_wavenumber': 8.0,
                'band_phase_deg': 0.0,
                'storms': [
                    {'lat_deg': -20.0, 'lon_deg': 120.0, 'radius_deg': 6.0, 'albedo_factor': 1.3}
                ],
            },
            'transits': [
                {
                    'moon': {'dv_px': 10.0, 'du_px': -5.0, 'radius_km': 6.0, 'albedo_factor': 0.9},
                    'shadow': {'dv_px': 12.0, 'du_px': -4.0, 'radius_km': 6.0, 'darkness': 0.8},
                }
            ],
            'atmosphere': {
                'scale_height_km': 4.0,
                'tau_ref': 1.5,
                'ref_altitude_km': 1.0,
                'g': 0.6,
                'detached_km': 8.0,
            },
        },
        # The planet that the ring system circles, at the ring center and range.
        {
            'name': 'SATURN',
            'center_v': 64.0,
            'center_u': 64.0,
            'semi_a_km': 10.0,
            'semi_b_km': 10.0,
            'semi_c_km': 10.0,
            'sub_observer_lat_deg': 35.0,
            'rotation_z': 160.0,
            'range_km': 2000.0,
        },
    ],
    'ring_system': {
        'planet': 'SATURN',
        'geometry': {
            'center_v': 64.0,
            'center_u': 64.0,
            'opening_deg_obs': 35.0,
            'node_deg': 20.0,
        },
        'range_km': 2000.0,
        'features': [
            {
                'name': 'RingA',
                'kind': 'ringlet',
                'tau': 1.2,
                'width_km': 20.0,
                'navigable': True,
                'orbit': {
                    'a_km': 100.0,
                    'ae_km': 2.0,
                    'long_peri_deg': 10.0,
                    'rate_peri_deg_per_day': 0.5,
                    'modes': [{'m': 2, 'amp_km': 1.5, 'peri_deg': 70.0}],
                    'edge_wave': {
                        'amp_km': 1.0,
                        'wavelength_km': 8.0,
                        'edge_wave_damping_deg': 30.0,
                        'lam0_deg': 90.0,
                    },
                },
                'declared_orbit_sigma': {'sigma_a_km': 0.5, 'sigma_ae_km': 0.2},
                'orbit_error': {'delta_a_km': 1.0, 'delta_long_peri_deg': 5.0},
                'albedo': 0.6,
                'phase_g': -0.2,
            },
            {
                'name': 'WaveTrain',
                'kind': 'wave',
                'tau': 0.4,
                'wavelength_km': 6.0,
                'density_wave_damping_km': 12.0,
                'orbit': {'a_km': 130.0},
            },
        ],
        'azimuthal': {
            'modulation': {'amplitude': 0.2, 'm': 2, 'brightness_peak_longitude_deg': 30.0},
            'spokes': {
                'count': 3,
                'r_inner_km': 90.0,
                'r_outer_km': 120.0,
                'contrast': -0.4,
                'width_deg': 12.0,
            },
        },
        'moonlets': [
            {
                'a_km': 110.0,
                'lam_deg': 45.0,
                'radius_km': 1.5,
                'amplitude': 0.4,
                'propeller': {'length_deg': 20.0, 'width_km': 2.0, 'contrast': -0.6},
            }
        ],
    },
    'star_smear': [1.0, -2.0],
    'stars': [
        {
            'name': 'S1',
            'v': 30.0,
            'u': 40.0,
            'vmag': 6.0,
            'spectral_class': 'G2',
        },
        {
            # A non-navigable confounder star carrying every truth-side star key:
            # a planted catalog-position error, an unresolved companion, and a
            # variable-brightness delta.
            'name': 'S2',
            'v': 80.0,
            'u': 90.0,
            'vmag': 8.0,
            'navigable': False,
            'catalog_error_v': 0.6,
            'catalog_error_u': -0.4,
            'delta_mag': 0.5,
            'companion': {'sep_px': 2.5, 'delta_mag': 1.5, 'angle_deg': 30.0},
        },
    ],
}


@pytest.fixture
def model(qapp: QApplication) -> Any:
    """A freshly constructed simulated-image editor model."""
    return CreateSimulatedImageModel()


def _no_critical(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make any error dialog raise so a failed save/load surfaces as a test error."""

    def _raise(*args: Any, **kwargs: Any) -> None:
        raise AssertionError(f'error dialog raised: {args!r}')

    monkeypatch.setattr(QMessageBox, 'critical', staticmethod(_raise))


def _comparable(scene: dict[str, Any]) -> dict[str, Any]:
    """Drop the file-identity metadata so two saved scenes compare on content."""
    return {k: v for k, v in scene.items() if k not in ('schema_version', 'scene_name')}


def test_full_inventory_round_trip_preserves_other_blocks(
    monkeypatch: pytest.MonkeyPatch, model: Any, tmp_path: Path
) -> None:
    """Editing one field leaves every other block identical after a save cycle."""
    src = tmp_path / 'full.yaml'
    save_sim_scene(_FULL_SCENE, src)
    original = load_sim_scene(src)

    monkeypatch.setattr(
        QFileDialog, 'getOpenFileName', staticmethod(lambda *a, **k: (str(src), 'YAML'))
    )
    _no_critical(monkeypatch)
    model.scene_files.load()

    # Edit exactly one field through the editor's data model (drives _on_random_seed).
    model._general_panel.controls.all_rows()['random_seed'].editor.setValue(2024)
    assert model.sim_params['random_seed'] == 2024

    out = tmp_path / 'edited.yaml'
    monkeypatch.setattr(
        QFileDialog, 'getSaveFileName', staticmethod(lambda *a, **k: (str(out), 'YAML'))
    )
    model.scene_files.save()
    resaved = load_sim_scene(out)

    # The edited field changed; nothing else did.
    assert resaved['random_seed'] == 2024
    for key in TOP_LEVEL_KEYS - {'schema_version', 'scene_name', 'random_seed'}:
        assert resaved.get(key) == original.get(key), f'block {key!r} did not survive'


def test_full_inventory_edit_is_the_only_change(
    monkeypatch: pytest.MonkeyPatch, model: Any, tmp_path: Path
) -> None:
    """The nested body/ring/star blocks survive with identical meaning."""
    src = tmp_path / 'full.yaml'
    save_sim_scene(_FULL_SCENE, src)
    original = load_sim_scene(src)

    monkeypatch.setattr(
        QFileDialog, 'getOpenFileName', staticmethod(lambda *a, **k: (str(src), 'YAML'))
    )
    _no_critical(monkeypatch)
    model.scene_files.load()
    model._general_panel.controls.all_rows()['random_seed'].editor.setValue(2024)

    out = tmp_path / 'edited.yaml'
    monkeypatch.setattr(
        QFileDialog, 'getSaveFileName', staticmethod(lambda *a, **k: (str(out), 'YAML'))
    )
    model.scene_files.save()
    resaved = load_sim_scene(out)

    assert resaved['bodies'] == original['bodies']
    assert resaved['ring_system'] == original['ring_system']
    assert resaved['stars'] == original['stars']


def _state_the_ring_planet(model: Any) -> None:
    """Author the planet of the ring system the way an operator does.

    The ring system takes the first body as its planet and the body's range as its range,
    and the body takes the ring pole as its pole.
    """
    for key, value in (('sub_observer_lat_deg', 90.0), ('rotation_z', 180.0)):
        row = model.object_tabs.body_panels[0].rows()[key]
        row.set_check.setChecked(True)
        row.editor.setValue(value)
    rows = model.object_tabs.ring_system_panel.controls.all_rows()
    set_row(rows['planet'])
    rows['range_km'].set_check.setChecked(True)
    rows['range_km'].editor.setValue(float(model.sim_params['bodies'][0]['range_km']))


def test_gui_authored_scene_save_load_idempotent(
    monkeypatch: pytest.MonkeyPatch, model: Any, tmp_path: Path
) -> None:
    """A GUI-authored scene is stable under save -> load -> save -> load."""
    model.sim_params['instrument'] = 'coiss_nac'
    model.sim_params['size_v'] = 128
    model.sim_params['size_u'] = 128
    model.object_tabs.add_body()
    model.object_tabs.add_ring()
    _state_the_ring_planet(model)
    model.object_tabs.add_star()

    file1 = tmp_path / 'gui1.yaml'
    monkeypatch.setattr(
        QFileDialog, 'getSaveFileName', staticmethod(lambda *a, **k: (str(file1), 'YAML'))
    )
    _no_critical(monkeypatch)
    model.scene_files.save()
    loaded1 = load_sim_scene(file1)

    # Feed the loaded scene back through the editor and re-save.
    model.apply_scene(loaded1)
    file2 = tmp_path / 'gui2.yaml'
    monkeypatch.setattr(
        QFileDialog, 'getSaveFileName', staticmethod(lambda *a, **k: (str(file2), 'YAML'))
    )
    model.scene_files.save()
    loaded2 = load_sim_scene(file2)

    assert _comparable(loaded1) == _comparable(loaded2)


def test_gui_added_star_scene_saves_without_error(
    monkeypatch: pytest.MonkeyPatch, model: Any, tmp_path: Path
) -> None:
    """Saving a scene with a GUI-added star succeeds and writes only the star's name."""
    model.sim_params['instrument'] = 'coiss_nac'
    model.sim_params['size_v'] = 128
    model.sim_params['size_u'] = 128
    model.object_tabs.add_star()

    out = tmp_path / 'star.yaml'
    monkeypatch.setattr(
        QFileDialog, 'getSaveFileName', staticmethod(lambda *a, **k: (str(out), 'YAML'))
    )
    _no_critical(monkeypatch)
    model.scene_files.save()
    loaded = load_sim_scene(out)
    assert loaded['stars'][0] == {'name': 'Star1'}


def test_ring_spk_error_scene_authors_and_validates(
    monkeypatch: pytest.MonkeyPatch, model: Any, tmp_path: Path
) -> None:
    """A ring + spk_error scene authored through the editor saves cleanly.

    spk_error requires range_km on the ring system, which the ring system's page sets.
    """
    model.sim_params['instrument'] = 'coiss_nac'
    model.sim_params['size_v'] = 128
    model.sim_params['size_u'] = 128
    model.object_tabs.add_body()
    model.object_tabs.add_ring()
    body_range = model.object_tabs.body_panels[0].rows()['range_km']
    body_range.set_check.setChecked(True)
    body_range.editor.setValue(2.0e6)
    _state_the_ring_planet(model)
    assert model.sim_params['ring_system']['range_km'] == 2.0e6
    reference = model._spk_error_panel.controls.rows['reference_range_km']
    reference.set_check.setChecked(True)
    reference.editor.setValue(1000.0)

    out = tmp_path / 'ring_spk.yaml'
    monkeypatch.setattr(
        QFileDialog, 'getSaveFileName', staticmethod(lambda *a, **k: (str(out), 'YAML'))
    )
    _no_critical(monkeypatch)
    model.scene_files.save()
    loaded = load_sim_scene(out)
    assert loaded['ring_system']['range_km'] == 2.0e6
    assert loaded['spk_error']['reference_range_km'] == 1000.0


def test_partial_detector_scene_edit_preserves_authored_keys(
    monkeypatch: pytest.MonkeyPatch, model: Any, tmp_path: Path
) -> None:
    """Setting one detector key keeps an authored quantization key intact."""
    scene = {
        'instrument': 'coiss_nac',
        'size_v': 64,
        'size_u': 64,
        'random_seed': 1,
        'detector': {'quantization': 'sqrt_lut'},
    }
    src = tmp_path / 'partial.yaml'
    save_sim_scene(scene, src)
    monkeypatch.setattr(
        QFileDialog, 'getOpenFileName', staticmethod(lambda *a, **k: (str(src), 'YAML'))
    )
    _no_critical(monkeypatch)
    model.scene_files.load()
    row = model._detector_panel.controls.rows['gain_state']
    row.set_check.setChecked(True)
    row.editor.setCurrentText('3')

    out = tmp_path / 'partial_edited.yaml'
    monkeypatch.setattr(
        QFileDialog, 'getSaveFileName', staticmethod(lambda *a, **k: (str(out), 'YAML'))
    )
    model.scene_files.save()
    resaved = load_sim_scene(out)
    assert resaved['detector'] == {'quantization': 'sqrt_lut', 'gain_state': 3}


def test_vgiss_scene_stays_vidicon_through_an_edit(
    monkeypatch: pytest.MonkeyPatch, model: Any, tmp_path: Path
) -> None:
    """Editing a vgiss detector key never backfills a ccd detector_model."""
    scene = {
        'instrument': 'vgiss_1_nac',
        'size_v': 64,
        'size_u': 64,
        'random_seed': 1,
        'detector': {'bias_dn': 2.0},
    }
    src = tmp_path / 'vgiss.yaml'
    save_sim_scene(scene, src)
    monkeypatch.setattr(
        QFileDialog, 'getOpenFileName', staticmethod(lambda *a, **k: (str(src), 'YAML'))
    )
    _no_critical(monkeypatch)
    model.scene_files.load()
    # The unset rows show the vgiss camera's values.
    panel = model._detector_panel
    panel.show_effective(model.sim_params)
    assert panel.controls.rows['detector_model'].editor.currentText() == 'vidicon'
    panel.controls.rows['bias_dn'].editor.setValue(3.0)

    out = tmp_path / 'vgiss_edited.yaml'
    monkeypatch.setattr(
        QFileDialog, 'getSaveFileName', staticmethod(lambda *a, **k: (str(out), 'YAML'))
    )
    model.scene_files.save()
    resaved = load_sim_scene(out)
    assert resaved['detector'] == {'bias_dn': 3.0}

    assert settings_for(resaved).detector.detector_model == 'vidicon'


def test_load_full_scene_syncs_mode_panels(
    monkeypatch: pytest.MonkeyPatch, model: Any, tmp_path: Path
) -> None:
    """Loading the full-inventory scene checks its adversarial switch and modes."""
    src = tmp_path / 'full.yaml'
    save_sim_scene(_FULL_SCENE, src)
    monkeypatch.setattr(
        QFileDialog, 'getOpenFileName', staticmethod(lambda *a, **k: (str(src), 'YAML'))
    )
    _no_critical(monkeypatch)
    model.scene_files.load()
    panel = model._artifacts_panel
    assert panel.adversarial.is_set() is True
    assert panel.modes['missing_lines'].is_set() is True
    assert panel.modes['banding'].is_set() is True
    assert panel.modes['bloom'].is_set() is True
    row = panel.modes['missing_lines'].controls.rows['expected_events']
    assert row.is_set() is True
    assert row.value() == 2.0


def test_gui_authored_mode_scene_validates(
    monkeypatch: pytest.MonkeyPatch, model: Any, tmp_path: Path
) -> None:
    """A scene authored through the mode panels saves and reloads cleanly."""
    model.sim_params['instrument'] = 'coiss_nac'
    model.sim_params['size_v'] = 128
    model.sim_params['size_u'] = 128
    panel = model._artifacts_panel
    mode = panel.modes['missing_lines']
    mode.group.setChecked(True)
    row = mode.controls.rows['expected_events']
    row.set_check.setChecked(True)
    row.editor.setValue(2.0)
    panel.adversarial.set_check.setChecked(True)

    out = tmp_path / 'modes.yaml'
    monkeypatch.setattr(
        QFileDialog, 'getSaveFileName', staticmethod(lambda *a, **k: (str(out), 'YAML'))
    )
    _no_critical(monkeypatch)
    model.scene_files.save()
    loaded = load_sim_scene(out)
    assert loaded['artifacts']['missing_lines'] == {'expected_events': 2.0}
    assert loaded['artifacts']['adversarial'] is True


def test_scene_without_sky_counts_does_not_gain_it(
    monkeypatch: pytest.MonkeyPatch, model: Any, tmp_path: Path
) -> None:
    """An opened and re-saved scene never gains a sky_counts block.

    The whole block follows the absent-key discipline: loading a scene without
    the key leaves the background-sky group unchecked, and saving writes no
    default block.
    """
    scene = {'instrument': 'coiss_nac', 'size_v': 64, 'size_u': 64, 'random_seed': 1}
    src = tmp_path / 'no_sky.yaml'
    save_sim_scene(scene, src)
    monkeypatch.setattr(
        QFileDialog, 'getOpenFileName', staticmethod(lambda *a, **k: (str(src), 'YAML'))
    )
    _no_critical(monkeypatch)
    model.scene_files.load()
    assert model._sky_counts_panel.controls.block() == {}
    assert 'sky_counts' not in model.sim_params

    out = tmp_path / 'no_sky_resaved.yaml'
    monkeypatch.setattr(
        QFileDialog, 'getSaveFileName', staticmethod(lambda *a, **k: (str(out), 'YAML'))
    )
    model.scene_files.save()
    resaved = load_sim_scene(out)
    assert 'sky_counts' not in resaved


def test_load_scene_with_sky_counts_checks_group(
    monkeypatch: pytest.MonkeyPatch, model: Any, tmp_path: Path
) -> None:
    """Loading a scene that authors sky_counts checks and populates the group."""
    src = tmp_path / 'full.yaml'
    save_sim_scene(_FULL_SCENE, src)
    monkeypatch.setattr(
        QFileDialog, 'getOpenFileName', staticmethod(lambda *a, **k: (str(src), 'YAML'))
    )
    _no_critical(monkeypatch)
    model.scene_files.load()
    rows = model._sky_counts_panel.controls.all_rows()
    assert rows['density_factor'].value() == 8.0
    assert rows['diffuse_e_per_px'].value() == 2.5
    assert rows['density_factor'].editor.value() == 8.0
    assert rows['diffuse_e_per_px'].editor.value() == 2.5


def test_load_full_scene_syncs_star_asymmetry_controls(
    monkeypatch: pytest.MonkeyPatch, model: Any, tmp_path: Path
) -> None:
    """Loading the full scene populates the scene-level star controls."""
    src = tmp_path / 'full.yaml'
    save_sim_scene(_FULL_SCENE, src)
    monkeypatch.setattr(
        QFileDialog, 'getOpenFileName', staticmethod(lambda *a, **k: (str(src), 'YAML'))
    )
    _no_critical(monkeypatch)
    model.scene_files.load()
    assert model._general_panel.controls.all_rows()['star_catalog_scatter_px'].value() == 0.4
    assert model._general_panel.controls.all_rows()['star_catalog_scatter_px'].editor.value() == 0.4
    assert model._expected_panel.controls.block() == model.sim_params['expected']


def test_load_full_scene_fills_the_sun_panel(
    monkeypatch: pytest.MonkeyPatch, model: Any, tmp_path: Path
) -> None:
    """Loading the full scene shows its Sun in the Sun panel."""
    src = tmp_path / 'full.yaml'
    save_sim_scene(_FULL_SCENE, src)
    monkeypatch.setattr(
        QFileDialog, 'getOpenFileName', staticmethod(lambda *a, **k: (str(src), 'YAML'))
    )
    _no_critical(monkeypatch)
    model.scene_files.load()
    assert model._sun_panel.controls.block() == _FULL_SCENE['sun']


def _key_paths(value: Any, prefix: str = '', named: frozenset[str] = frozenset()) -> set[str]:
    """Collect every nested mapping key of ``value`` as a dotted path.

    List entries contribute their element keys without an index component, so
    two features' key sets union into one path namespace.  A mapping whose path is in
    ``named`` is keyed by names the scene chooses, such as technique names: its values
    contribute their keys without the name, as the field table declares them.
    """
    paths: set[str] = set()
    if isinstance(value, dict) and prefix in named:
        # The scene's names are not keys of the field table: read each value as an
        # entry, whose keys the table declares under the mapping's own path.
        for sub in value.values():
            if isinstance(sub, dict):
                for key, inner in sub.items():
                    path = f'{prefix}.{key}'
                    paths.add(path)
                    paths |= _key_paths(inner, path, named)
    elif isinstance(value, dict):
        for key, sub in value.items():
            path = f'{prefix}.{key}' if prefix else str(key)
            paths.add(path)
            paths |= _key_paths(sub, path, named)
    elif isinstance(value, list):
        for entry in value:
            paths |= _key_paths(entry, prefix, named)
    return paths


def _holds_mapping(annotation: Any) -> bool:
    """Whether a field's type is a mapping, alone or as a member of a union."""
    members = (
        typing.get_args(annotation)
        if typing.get_origin(annotation)
        in (
            typing.Union,
            types.UnionType,
        )
        else (annotation,)
    )
    for member in members:
        if typing.get_origin(member) is typing.Annotated:
            member = typing.get_args(member)[0]
        if typing.get_origin(member) is dict:
            return True
    return False


def _named_key_paths(cls: type, prefix: str = '') -> frozenset[str]:
    """Collect the path of every field of a typed block that holds a mapping from names."""
    paths: set[str] = set()
    hints = get_type_hints(cls, include_extras=True)
    for item in dataclasses.fields(cls):
        path = f'{prefix}.{scene_key(item)}' if prefix else scene_key(item)
        if _holds_mapping(hints[item.name]):
            paths.add(path)
        for record in typed_blocks(hints[item.name]).records:
            paths |= _named_key_paths(record, path)
    return frozenset(paths)


def _type_key_paths(cls: type, prefix: str = '') -> set[str]:
    """Collect every key a typed block declares, at any depth, as a dotted path.

    A list of blocks contributes its entries' keys without an index component, and a
    tagged union of blocks contributes the keys of every member, as :func:`_key_paths`
    reads a scene.
    """
    paths: set[str] = set()
    hints = get_type_hints(cls, include_extras=True)
    for item in dataclasses.fields(cls):
        path = f'{prefix}.{scene_key(item)}' if prefix else scene_key(item)
        paths.add(path)
        for record in typed_blocks(hints[item.name]).records:
            paths |= _type_key_paths(record, path)
    return paths


#: The scene keys without an editor control, each with the reason; the developer guide
#: lists the same keys.  A key listed here covers every key under it.  The key
#: ``detector.sky_pixel_scale_arcsec`` is not listed: the Frame panel's field of view row
#: edits it, and the Detector panel leaves it to that row.
_KEYS_WITHOUT_CONTROLS = {
    # Written by the save: the scene file's format version and its file name.
    'schema_version': 'written by the save',
    'scene_name': 'written by the save',
}


def _set_every_key(panel: Any) -> None:
    """Give each empty entry list of a panel an entry, then set every key of its rows.

    A row is set even while it is grayed out: a key is grayed only while the scene's
    camera or its other keys leave it unused, and its control writes it all the same.
    """
    while empty := [
        entries for entries in panel.widget.findChildren(EntryList) if not entries.entry_controls
    ]:
        for entries in empty:
            entries.add_button.click()
    # A second pass gives a row whose limits another row's typing has just widened.
    for row in [*panel.widget.findChildren(FieldRow)] * 2:
        if not row.is_set() or row.value() is None:
            set_row(row)


def test_every_scene_key_has_an_editor_control_that_writes_it(model: Any) -> None:
    """Every key of the scene's field table is written by one of the editor's controls,
    except the keys listed without controls.

    This inventories the controls and their writers.  It sets each row directly, so it
    does not show that a control is enabled for the operator in this scene.

    The scene has a body, a ring feature, and a star, and the editor's panels are
    refreshed to show them.  Every artifact mode and camera default group is turned on,
    and every row of every panel is set, with an entry added to each entry list and a
    declaration added by the General tab's add button.  A mode whose fixed count replaces
    its expected events keeps one of the two, so the other is set afterward and both
    writes count.  A key added to the field table without a control makes the test fail.
    """
    model.apply_scene({'instrument': 'coiss_nac', 'size_v': 128, 'size_u': 128, 'random_seed': 1})
    model.object_tabs.add_body()
    model.object_tabs.add_ring()
    model.object_tabs.add_star()
    # The General tab offers the scene's bodies as choices for the lighting planet only
    # after the display has shown the scene with its body.
    model.display.update_image()
    artifacts = model._artifacts_panel
    for check in artifacts.default_group_checks.values():
        check.setChecked(True)
    artifacts.adversarial.set_check.setChecked(True)
    for mode in artifacts.modes.values():
        mode.group.setChecked(True)
    for panel in model._all_panels():
        _set_every_key(panel)
    model._declarations_panel.add_button.click()
    named = _named_key_paths(Scene)
    authored = _key_paths(model.sim_params, named=named)
    for mode in artifacts.modes.values():
        set_row(mode.controls.rows[mode.mode.activation])
    authored |= _key_paths(model.sim_params, named=named)
    declared = _type_key_paths(Scene)
    exempt = {
        path
        for path in declared
        if any(path == key or path.startswith(f'{key}.') for key in _KEYS_WITHOUT_CONTROLS)
    }
    missing = declared - authored - exempt
    assert not missing, f'scene keys not reachable from the editor: {sorted(missing)}'


_TIME_FRAME: dict[str, Any] = {
    'instrument': 'coiss_nac',
    'size_v': 64,
    'size_u': 64,
    'random_seed': 1,
}


def _load_time_scene(
    monkeypatch: pytest.MonkeyPatch, model: Any, path: Path, key: str, value: Any
) -> Any:
    """Load a scene that sets ``key`` to ``value``, and return the key's row."""
    save_sim_scene(
        {
            'instrument': 'coiss_nac',
            'size_v': 64,
            'size_u': 64,
            'random_seed': 1,
            key: value,
        },
        path,
    )
    monkeypatch.setattr(
        QFileDialog, 'getOpenFileName', staticmethod(lambda *a, **k: (str(path), 'YAML'))
    )
    _no_critical(monkeypatch)
    model.scene_files.load()
    return model._general_panel.controls.all_rows()[key]


def _type_time(row: Any, text: str) -> None:
    """Type ``text`` into a time row's text box and press Return."""
    row.set_check.setChecked(True)
    row.editor.setText(text)
    row.editor.editingFinished.emit()


@pytest.mark.parametrize('key', ['time', 'ring_epoch'])
def test_iso_time_loads_as_text_and_saves_as_authored(
    monkeypatch: pytest.MonkeyPatch, model: Any, tmp_path: Path, key: str
) -> None:
    """A scene time written as an ISO string loads, shows that text, and saves as written."""
    row = _load_time_scene(monkeypatch, model, tmp_path / 'iso.yaml', key, '2010-01-01T00:00:00')
    assert row.editor.text() == '2010-01-01T00:00:00'
    assert row.value() == '2010-01-01T00:00:00'


@pytest.mark.parametrize('key', ['time', 'ring_epoch'])
def test_iso_time_scene_file_round_trips_unchanged(
    monkeypatch: pytest.MonkeyPatch, model: Any, tmp_path: Path, key: str
) -> None:
    """A scene file holding an ISO date is written back with the same text."""
    src = tmp_path / 'iso_file.yaml'
    _load_time_scene(monkeypatch, model, src, key, '2010-01-01T00:00:00')
    out = tmp_path / 'saved.yaml'
    save_sim_scene(model.sim_params, out)
    assert load_sim_scene(out)[key] == '2010-01-01T00:00:00'


@pytest.mark.parametrize('key', ['time', 'ring_epoch'])
def test_return_without_an_edit_keeps_an_iso_time(
    monkeypatch: pytest.MonkeyPatch, model: Any, tmp_path: Path, key: str
) -> None:
    """Return on a loaded ISO time keeps the string."""
    row = _load_time_scene(
        monkeypatch, model, tmp_path / 'iso_return.yaml', key, '2010-01-01T00:00:00'
    )
    row.editor.editingFinished.emit()
    assert row.value() == '2010-01-01T00:00:00'


@pytest.mark.parametrize('key', ['time', 'ring_epoch'])
def test_a_typed_iso_date_is_saved_as_typed(model: Any, key: str) -> None:
    """An ISO date typed into a time row is accepted and written as the text typed."""
    model.apply_scene(_TIME_FRAME)
    row = model._general_panel.controls.all_rows()[key]
    _type_time(row, '2008-06-15T12:00:00')
    validate_sim_params(dict(model.sim_params), source='typed date')
    assert model.sim_params[key] == '2008-06-15T12:00:00'


@pytest.mark.parametrize('key', ['time', 'ring_epoch'])
def test_typed_seconds_are_saved_as_a_number(model: Any, key: str) -> None:
    """Seconds typed into a time row are accepted and written as a number."""
    model.apply_scene(_TIME_FRAME)
    row = model._general_panel.controls.all_rows()[key]
    _type_time(row, '315576066.5')
    validate_sim_params(dict(model.sim_params), source='typed seconds')
    assert model.sim_params[key] == 315576066.5


@pytest.mark.parametrize('key', ['time', 'ring_epoch'])
def test_a_bad_date_is_refused_with_the_parsers_reason(model: Any, key: str) -> None:
    """A bad date is refused, and the row shows the reason given by the scene's parser."""
    model.apply_scene(_TIME_FRAME)
    row = model._general_panel.controls.all_rows()[key]
    _type_time(row, 'not a date')
    model._updater.immediate_update()
    reason = row.label.toolTip()
    assert 'TDB seconds or an ISO date-time such as 2008-01-01T12:00:00' in reason
    assert 'not a date' in reason


@pytest.mark.parametrize('key', ['time', 'ring_epoch'])
def test_an_edited_compact_date_stays_a_date(
    monkeypatch: pytest.MonkeyPatch, model: Any, tmp_path: Path, key: str
) -> None:
    """Digits typed into a row loaded with a compact ISO date are written as a date."""
    row = _load_time_scene(monkeypatch, model, tmp_path / 'compact.yaml', key, '20080615')
    _type_time(row, '20080616')
    assert model.sim_params[key] == '20080616'


@pytest.mark.parametrize('key', ['time', 'ring_epoch'])
def test_whole_seconds_typed_over_a_date_are_seconds(
    monkeypatch: pytest.MonkeyPatch, model: Any, tmp_path: Path, key: str
) -> None:
    """Whole seconds typed into a row loaded with an ISO date are written as a number."""
    row = _load_time_scene(monkeypatch, model, tmp_path / 'whole.yaml', key, '2010-01-01T00:00:00')
    _type_time(row, '315576066')
    assert model.sim_params[key] == 315576066.0


@pytest.mark.parametrize('key', ['time', 'ring_epoch'])
def test_an_edited_fractional_compact_date_stays_a_date(
    monkeypatch: pytest.MonkeyPatch, model: Any, tmp_path: Path, key: str
) -> None:
    """A compact date with a fractional day, typed over a loaded date, is written as a date."""
    row = _load_time_scene(monkeypatch, model, tmp_path / 'frac.yaml', key, '20080615.5')
    _type_time(row, '20080616.5')
    assert model.sim_params[key] == '20080616.5'


@pytest.mark.parametrize('key', ['time', 'ring_epoch'])
def test_signed_seconds_typed_over_a_date_are_seconds(
    monkeypatch: pytest.MonkeyPatch, model: Any, tmp_path: Path, key: str
) -> None:
    """Signed seconds typed into a row loaded with an ISO date are written as a number."""
    row = _load_time_scene(monkeypatch, model, tmp_path / 'signed.yaml', key, '2010-01-01T00:00:00')
    _type_time(row, '-43200')
    assert model.sim_params[key] == -43200.0


@pytest.mark.parametrize('key', ['time', 'ring_epoch'])
def test_a_cleared_date_row_takes_seconds(
    monkeypatch: pytest.MonkeyPatch, model: Any, tmp_path: Path, key: str
) -> None:
    """A row loaded with a date, cleared and set again, writes typed digits as seconds."""
    row = _load_time_scene(monkeypatch, model, tmp_path / 'cleared.yaml', key, '20080615')
    row.set_check.setChecked(False)
    _type_time(row, '20080616')
    assert model.sim_params[key] == 20080616.0


@pytest.mark.parametrize('key', ['time', 'ring_epoch'])
def test_an_overlong_date_is_refused_with_a_reason(model: Any, key: str) -> None:
    """A date with more fractional digits than the parser holds is refused with a reason."""
    model.apply_scene(_TIME_FRAME)
    row = model._general_panel.controls.all_rows()[key]
    _type_time(row, '2008-01-01T12:00:00.12345678901234567890')
    model._updater.immediate_update()
    assert 'TDB seconds or an ISO date-time' in row.label.toolTip()


@pytest.mark.parametrize('key', ['time', 'ring_epoch'])
def test_digits_follow_the_last_entered_seconds(
    monkeypatch: pytest.MonkeyPatch, model: Any, tmp_path: Path, key: str
) -> None:
    """Eight digits typed after seconds replace a loaded date are written as seconds."""
    row = _load_time_scene(monkeypatch, model, tmp_path / 'last.yaml', key, '20080615')
    _type_time(row, '86400')
    _type_time(row, '20080616')
    assert model.sim_params[key] == 20080616.0


@pytest.mark.parametrize('key', ['time', 'ring_epoch'])
def test_an_overlong_compact_date_stays_text(
    monkeypatch: pytest.MonkeyPatch, model: Any, tmp_path: Path, key: str
) -> None:
    """A compact date too long for the parser, typed over a date, stays text to refuse."""
    row = _load_time_scene(monkeypatch, model, tmp_path / 'long.yaml', key, '20080615')
    _type_time(row, '20080616.12345678901234567890')
    assert model.sim_params[key] == '20080616.12345678901234567890'


@pytest.mark.parametrize('key', ['time', 'ring_epoch'])
def test_a_compact_date_ending_in_a_point_stays_a_date(
    monkeypatch: pytest.MonkeyPatch, model: Any, tmp_path: Path, key: str
) -> None:
    """A compact date ending in a decimal point, typed over a date, stays a date."""
    row = _load_time_scene(monkeypatch, model, tmp_path / 'point.yaml', key, '20080616.5')
    _type_time(row, '20080616.')
    assert model.sim_params[key] == '20080616.'


@pytest.mark.parametrize('key', ['time', 'ring_epoch'])
def test_an_entered_time_cannot_be_undone(
    monkeypatch: pytest.MonkeyPatch, model: Any, tmp_path: Path, key: str
) -> None:
    """Entering a time clears the box's undo history."""
    row = _load_time_scene(monkeypatch, model, tmp_path / 'undo.yaml', key, '20080615')
    row.editor.selectAll()
    row.editor.insert('86400')
    row.editor.editingFinished.emit()
    assert not row.editor.isUndoAvailable()


def test_a_locale_decimal_comma_reads_as_seconds() -> None:
    """Seconds typed with a decimal comma read as a number where the comma is the point."""
    assert field_row_module._number_or_text('315576066,5', point=',') == 315576066.5


def test_a_compact_date_with_a_decimal_comma_stays_a_date() -> None:
    """A compact date typed with the locale's decimal comma, in a date row, is date text."""
    value = field_row_module._number_or_text('20080616,5', point=',', dates_as_text=True)
    assert value == '20080616.5'
