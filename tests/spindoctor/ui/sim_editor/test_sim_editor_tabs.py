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
    from PyQt6.QtCore import QCoreApplication, QEvent
    from PyQt6.QtWidgets import QApplication, QWidget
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
from spindoctor.ui.sim_editor import CreateSimulatedImageModel
from spindoctor.ui.sim_editor.global_fields import GENERAL_KEYS


@pytest.fixture
def model(qapp: QApplication) -> Any:
    """A freshly constructed simulated-image editor model."""
    return CreateSimulatedImageModel()


# A scene that sets only the keys that a scene requires.
_SCENE: dict[str, Any] = {'instrument': 'generic', 'size_v': 64, 'size_u': 64, 'random_seed': 1}


def _row(panel: Any, key: str) -> Any:
    """The row of ``key`` in a panel's generated controls."""
    return panel.controls.all_rows()[key]


def _live_widgets(model: Any) -> int:
    """The number of widgets alive under the editor once deferred deletes have run."""
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
    return len(model.findChildren(QWidget))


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
    assert _row(model._general_panel, 'instrument').editor.findText(FICTIONAL_CAMERA_NAME) >= 0


def test_a_scene_naming_an_alias_keeps_the_alias(model: Any) -> None:
    """A scene written with a camera's alias shows the alias and saves it unchanged."""
    model._apply_params_dict(dict(_SCENE, instrument='sim'))
    assert _row(model._general_panel, 'instrument').editor.currentText() == 'sim'
    model._general_panel.save(model.sim_params)
    assert model.sim_params['instrument'] == 'sim'


def test_the_general_rows_follow_the_order_of_the_general_keys(model: Any) -> None:
    """The Frame page lists its rows in the order of GENERAL_KEYS."""
    assert tuple(model._general_panel.controls.rows) == GENERAL_KEYS


def test_the_general_panel_loads_and_saves_its_keys(model: Any) -> None:
    """Each general key loaded from a scene is written back unchanged."""
    scene = dict(_SCENE, offset_u=2.5, time=100.0, closest_planet='SATURN')
    model._apply_params_dict(scene)
    model.sim_params = {}
    model._general_panel.save(model.sim_params)
    assert model.sim_params == scene


def test_unsetting_a_general_key_removes_it(model: Any) -> None:
    """Clearing a row's check box removes the key from the scene."""
    model._apply_params_dict(dict(_SCENE, closest_planet='SATURN'))
    _row(model._general_panel, 'closest_planet').set_check.click()
    assert 'closest_planet' not in model.sim_params


def test_an_unset_noise_seed_shows_the_random_seed(model: Any) -> None:
    """While the scene leaves noise_seed out, its row shows the random seed it follows."""
    model._apply_params_dict(dict(_SCENE, random_seed=7))
    model._general_panel.show_effective(model.sim_params)
    assert _row(model._general_panel, 'noise_seed').editor.value() == 7


def test_sky_counts_absent_by_default(model: Any) -> None:
    """A fresh scene carries no sky_counts block (absent means no sky)."""
    assert 'sky_counts' not in model.sim_params


def test_setting_a_sky_key_writes_only_that_key(model: Any) -> None:
    """Checking one background-sky row writes the block with that key alone."""
    _row(model._sky_counts_panel, 'density_factor').set_check.click()
    assert set(model.sim_params['sky_counts']) == {'density_factor'}


def test_unsetting_the_last_sky_key_removes_the_block(model: Any) -> None:
    """Clearing the only set background-sky row removes the block."""
    row = _row(model._sky_counts_panel, 'density_factor')
    row.set_check.click()
    row.set_check.click()
    assert 'sky_counts' not in model.sim_params


def test_setting_the_expected_status_writes_it(model: Any) -> None:
    """Checking the expected status row writes the block with the status alone."""
    _row(model._expected_panel, 'status').set_check.click()
    assert model.sim_params['expected'] == {'status': 'success'}


def test_a_status_and_tier_conflict_shows_the_refusal(model: Any) -> None:
    """A failed status with a high tier shows the validator's reason in the panel."""
    model._apply_params_dict(dict(_SCENE, expected={'status': 'failed', 'confidence_tier': 'high'}))
    assert "status 'failed' and confidence_tier 'high' disagree" in (
        model._expected_panel.refusal.text()
    )
    assert model._expected_panel.refusal.isHidden() is False


def test_rebuilding_the_object_tabs_keeps_the_widget_count(model: Any) -> None:
    """Replaced object panels are deleted, so repeated rebuilds keep the live widgets."""
    model._add_body_tab()
    model._add_ring_tab()
    model._add_star_tab()
    before = _live_widgets(model)
    for _ in range(3):
        model._rebuild_dynamic_tabs()
    assert _live_widgets(model) == before


def test_a_range_edit_moves_the_body_tab_to_its_place(model: Any) -> None:
    """Changing a body's range reorders the body tabs nearest first."""
    model._add_body_tab()
    model._add_body_tab()
    model.sim_params['bodies'][0].update(name='A', range_km=1.0)
    model.sim_params['bodies'][1].update(name='B', range_km=2.0)
    model._rebuild_dynamic_tabs()
    first = model._body_panels[0]
    first.rows()['range_km'].editor.setValue(3.0)
    assert model._tabs.indexOf(first.widget) == 4
    assert model._tabs.indexOf(model._body_panels[1].widget) == 3


def test_a_rename_moves_the_star_tab_to_its_place(model: Any) -> None:
    """Renaming a star reorders the star tabs by name."""
    model._add_star_tab()
    model._add_star_tab()
    model.sim_params['stars'][0]['name'] = 'A'
    model.sim_params['stars'][1]['name'] = 'B'
    model._rebuild_dynamic_tabs()
    first = model._star_panels[0]
    name = _row(first, 'name')
    name.editor.setText('Z')
    name.editor.editingFinished.emit()
    assert model._tabs.indexOf(first.widget) == model._tabs.count() - 2


def test_deleting_an_object_deletes_its_panel(model: Any) -> None:
    """Deleting a star leaves the live widgets of a scene that never had it."""
    model._add_body_tab()
    expected = _live_widgets(model)
    model._add_star_tab()
    model._delete_tab_by_index('star', 0)
    assert _live_widgets(model) == expected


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
