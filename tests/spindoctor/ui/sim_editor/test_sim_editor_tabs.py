"""Per-tab widget-state tests for the ``sd_create_simulated_image`` editor.

These exercise the editor's data model directly through its widgets, with no
file I/O: every star, body, and ring control follows the
absent-key discipline (an enable checkbox inserts its block; unchecked leaves
the key absent), edits write only their own key, and GUI-added objects carry
canonical value types.  The save / load / round-trip acceptance tests live in
``test_sim_editor_round_trip``.

Qt runs headless (offscreen platform).
"""

import os
from pathlib import Path
from typing import Any

import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

try:
    from PyQt6.QtWidgets import QApplication
except (ImportError, OSError) as exc:
    pytest.skip(
        f'PyQt6/QtWidgets not available: {exc}',
        allow_module_level=True,
    )

from tests.spindoctor.sim.fictional_camera import (
    FICTIONAL_CAMERA,
    FICTIONAL_CAMERA_NAME,
    catalog_dir_with,
)

from spindoctor.sim.instruments import catalog as instrument_catalog
from spindoctor.sim.scene.validate import validate_sim_params
from spindoctor.ui.sim_editor import CreateSimulatedImageModel


@pytest.fixture
def model(qapp: QApplication) -> Any:
    """A freshly constructed simulated-image editor model."""
    return CreateSimulatedImageModel()


def test_default_scene_has_no_optics_block(model: Any) -> None:
    """A fresh scene carries no optics block (the stage-activation floor)."""
    assert 'optics' not in model.sim_params


def test_deleting_the_last_ring_feature_retires_the_block(model: Any) -> None:
    """Removing the only feature drops the whole ring_system key."""
    model._add_ring_tab()
    assert 'ring_system' in model.sim_params
    model._delete_tab_by_index('ring', 0)
    assert 'ring_system' not in model.sim_params


def test_a_camera_added_as_an_entry_is_in_the_instrument_list(
    qapp: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A camera added only as an instrument entry appears in the drop-down."""
    directory = catalog_dir_with(tmp_path, {f'{FICTIONAL_CAMERA_NAME}.yaml': FICTIONAL_CAMERA})
    monkeypatch.setattr(instrument_catalog, 'INSTRUMENT_CONFIG_DIR', directory)
    model = CreateSimulatedImageModel()
    assert model._instrument_combo.findText(FICTIONAL_CAMERA_NAME) >= 0


def test_a_scene_naming_an_alias_selects_the_camera_it_names(model: Any) -> None:
    """Loading a scene written with an alias selects the aliased camera, not the last one."""
    model._apply_params_dict({'instrument': 'coiss_nac'})
    model._apply_params_dict({'instrument': 'sim'})
    assert model._instrument_combo.currentText() == 'generic'


def _validate_editor_scene(model: Any) -> None:
    """Validate the editor's live scene as a file save would."""
    validate_sim_params(dict(model.sim_params, schema_version=2, scene_name='probe'))


def test_sky_counts_absent_by_default(model: Any) -> None:
    """A fresh scene carries no sky_counts block (absent means no sky)."""
    assert 'sky_counts' not in model.sim_params
    assert model._sky_counts_check.isChecked() is False


def test_sky_counts_toggle_inserts_and_removes(model: Any) -> None:
    """The background-sky checkbox inserts and removes the whole block."""
    model._sky_counts_check.click()
    assert set(model.sim_params['sky_counts']) == {
        'a',
        'b',
        'density_factor',
        'diffuse_e_per_px',
    }
    model._sky_counts_check.click()
    assert 'sky_counts' not in model.sim_params


def test_sky_density_edit_writes_when_enabled(model: Any) -> None:
    """A density edit updates the block once the group is enabled."""
    model._sky_counts_check.click()
    model._sky_density_spin.setValue(12.0)
    assert model.sim_params['sky_counts']['density_factor'] == 12.0


def test_sky_value_edit_never_creates_the_block(model: Any) -> None:
    """A value-widget change with the group disabled inserts no key."""
    model._sky_density_spin.setValue(12.0)
    model._sky_a_spin.setValue(-2.0)
    assert 'sky_counts' not in model.sim_params


def test_star_scatter_toggle_inserts_and_removes(model: Any) -> None:
    """The star-catalog-scatter checkbox inserts and removes the top-level key."""
    model._star_scatter_check.click()
    model._star_scatter_spin.setValue(0.5)
    assert model.sim_params['star_catalog_scatter_px'] == 0.5
    model._star_scatter_check.click()
    assert 'star_catalog_scatter_px' not in model.sim_params


def test_expected_toggle_inserts_and_removes(model: Any) -> None:
    """The expected group inserts the block with a status and removes it."""
    model._expected_group.setChecked(True)
    assert model.sim_params['expected']['status'] == 'success'
    model._expected_group.setChecked(False)
    assert 'expected' not in model.sim_params


def test_expected_toggle_keeps_a_threshold_adjacent_block_without_a_status(model: Any) -> None:
    """Rechecking after an uncheck restores a threshold-adjacent block with no status added."""
    model._removed_expected_extras = {'max_success_error_px': 0.5}
    model._expected_group.setChecked(True)
    assert model.sim_params['expected'] == {'max_success_error_px': 0.5}


def test_outcome_controls_leave_a_threshold_adjacent_block_unpinned(model: Any) -> None:
    """The status, tier, and reason controls add no key to a threshold-adjacent block."""
    model._removed_expected_extras = {'max_success_error_px': 0.5}
    model._expected_group.setChecked(True)
    model._expected_status_combo.setCurrentText('failed')
    model._expected_tier_combo.setCurrentText('high')
    model._expected_reason_edit.setText('no_signal_in_image')
    assert model.sim_params['expected'] == {'max_success_error_px': 0.5}


def test_expected_tier_none_leaves_the_tier_out(model: Any) -> None:
    """The confidence-tier (none) choice removes the tier, so the block asserts the status."""
    model._expected_group.setChecked(True)
    model._expected_tier_combo.setCurrentText('(none)')
    assert 'confidence_tier' not in model.sim_params['expected']


def test_clearing_the_closest_planet_removes_the_key(model: Any) -> None:
    """An empty closest-planet box removes the key, so the scene has no closest planet."""
    model._closest_planet_combo.setCurrentText('')
    assert 'closest_planet' not in model.sim_params


def test_expected_reason_line_edit_sets_and_clears(model: Any) -> None:
    """The status-reason edit writes a non-empty token and drops an empty one."""
    model._expected_group.setChecked(True)
    model._expected_reason_edit.setText('no_signal_in_image')
    assert model.sim_params['expected']['status_reason'] == 'no_signal_in_image'
    model._expected_reason_edit.setText('')
    assert 'status_reason' not in model.sim_params['expected']


# ---- Per-body appearance controls (relief, photometry, texture, mesh extras) ----


def _body_tab(model: Any) -> Any:
    """Add a body and return the widget of its tab."""
    model._add_body_tab()
    tab_idx = model._find_tab_by_properties('body', 0)
    assert tab_idx is not None
    return model._tabs.widget(tab_idx)


def _body(model: Any) -> Any:
    """Return the first body dict."""
    return model.sim_params['bodies'][0]


def _named_haze_tab(model: Any) -> Any:
    """Add a second body whose atmosphere takes Titan's haze by name; return its tab."""
    _body_tab(model)
    model._add_body_tab({**_body(model), 'name': 'Titan', 'atmosphere': {'haze_model': 'titan'}})
    return model._tabs.widget(model._find_tab_by_properties('body', 1))


# ---- Ring advanced groups (orbit perturbations, planted errors, truth clutter) ----


def _ring_tab(model: Any) -> Any:
    """Add a ring feature and return its built tab widget."""
    model._add_ring_tab()
    tab_idx = model._find_tab_by_properties('ring', 0)
    assert tab_idx is not None
    return model._tabs.widget(tab_idx)


def _ring(model: Any) -> Any:
    """Return the first ring_system feature dict."""
    return model.sim_params['ring_system']['features'][0]


# ---------------------------------------------------------------------------
# Scene positions: the editor's own coordinate system
# ---------------------------------------------------------------------------
