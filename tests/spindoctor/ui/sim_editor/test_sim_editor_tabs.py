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
    model.object_tabs.add_ring()
    assert 'ring_system' in model.sim_params
    model.object_tabs.delete_object('ring', 0)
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
    model.apply_scene(dict(_SCENE, instrument='sim'))
    assert _row(model._general_panel, 'instrument').editor.currentText() == 'sim'
    model._general_panel.save(model.sim_params)
    assert model.sim_params['instrument'] == 'sim'


def test_the_general_rows_follow_the_order_of_the_general_keys(model: Any) -> None:
    """The Frame page lists its rows in the order of GENERAL_KEYS."""
    assert tuple(model._general_panel.controls.rows) == GENERAL_KEYS


def test_the_general_panel_loads_and_saves_its_keys(model: Any) -> None:
    """Each general key loaded from a scene is written back unchanged."""
    scene = dict(_SCENE, offset_u=2.5, time=100.0, closest_planet='SATURN')
    model.apply_scene(scene)
    model.sim_params = {}
    model._general_panel.save(model.sim_params)
    assert model.sim_params == scene


def test_unsetting_a_general_key_removes_it(model: Any) -> None:
    """Clearing a row's check box removes the key from the scene."""
    model.apply_scene(dict(_SCENE, closest_planet='SATURN'))
    _row(model._general_panel, 'closest_planet').set_check.click()
    assert 'closest_planet' not in model.sim_params


def test_an_unset_noise_seed_shows_the_random_seed(model: Any) -> None:
    """While the scene leaves noise_seed out, its row shows the random seed it follows."""
    model.apply_scene(dict(_SCENE, random_seed=7))
    model._general_panel.show_effective(model.sim_params)
    assert _row(model._general_panel, 'noise_seed').editor.value() == 7


def test_a_random_seed_past_the_noise_seed_range_leaves_its_row_blank(model: Any) -> None:
    """An unset noise_seed whose random seed the row cannot hold shows a blank."""
    model.apply_scene(dict(_SCENE, random_seed=2**31))
    model._general_panel.show_effective(model.sim_params)
    assert _row(model._general_panel, 'noise_seed').editor.text() == ''


def test_a_random_seed_too_large_for_its_row_is_kept(model: Any) -> None:
    """A random seed past the spin box's range leaves its row blank and saves unchanged."""
    model.apply_scene(dict(_SCENE, random_seed=2**31))
    model._general_panel.save(model.sim_params)
    assert model.sim_params['random_seed'] == 2**31


def test_checking_a_blank_noise_seed_writes_a_seed_validation_accepts(model: Any) -> None:
    """Checking the blank row writes the control's fallback in place of the random seed."""
    model.apply_scene(dict(_SCENE, random_seed=2**31))
    model._general_panel.show_effective(model.sim_params)
    _row(model._general_panel, 'noise_seed').set_check.setChecked(True)
    assert model.sim_params['noise_seed'] == 0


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
    model.apply_scene(dict(_SCENE, expected={'status': 'failed', 'confidence_tier': 'high'}))
    assert "status 'failed' and confidence_tier 'high' disagree" in (
        model._expected_panel.refusal.text()
    )
    assert model._expected_panel.refusal.isHidden() is False


def test_rebuilding_the_object_tabs_keeps_the_widget_count(model: Any) -> None:
    """Replaced object panels are deleted, so repeated rebuilds keep the live widgets."""
    model.object_tabs.add_body()
    model.object_tabs.add_ring()
    model.object_tabs.add_star()
    before = _live_widgets(model)
    for _ in range(3):
        model.object_tabs.rebuild()
    assert _live_widgets(model) == before


def test_a_range_edit_moves_the_body_tab_to_its_place(model: Any) -> None:
    """Changing a body's range reorders the body tabs nearest first."""
    model.object_tabs.add_body()
    model.object_tabs.add_body()
    tabs = model.object_tabs
    model.sim_params['bodies'][0].update(name='A', range_km=1.0)
    model.sim_params['bodies'][1].update(name='B', range_km=2.0)
    tabs.rebuild()
    first = tabs.body_panels[0]
    first.rows()['range_km'].editor.setValue(3.0)
    assert tabs.tab_widget.indexOf(first.widget) == 4
    assert tabs.tab_widget.indexOf(tabs.body_panels[1].widget) == 3


def _body_tab_order(tabs: Any) -> list[int]:
    """The data indices of the body tabs, in tab order."""
    return [
        int(tabs.tab_widget.widget(i).property('data_index'))
        for i in range(tabs.tab_widget.count())
        if tabs.tab_widget.widget(i).property('kind') == 'body'
    ]


@pytest.mark.parametrize('edit', ['ring_system', 'ring_feature', 'star'])
def test_an_object_edit_that_restores_validation_reorders_the_body_tabs(
    model: Any, edit: str
) -> None:
    """The body tabs return to nearest first when an object edit makes the scene valid."""
    ring_system = {
        'planet': 'A',
        'geometry': {'opening_deg_obs': 30.0},
        'range_km': 2.0e6,
        'features': [{'name': 'R', 'kind': 'edge', 'tau': 0.5, 'orbit': {'a_km': 1.0e5}}],
    }
    model.apply_scene(
        {
            **_SCENE,
            'bodies': [
                {
                    'name': 'A',
                    'semi_a_px': 40.0,
                    'semi_b_px': 40.0,
                    'semi_c_px': 40.0,
                    'sub_observer_lat_deg': 30.0,
                    'rotation_z': 180.0,
                    'range_km': 2.0e6,
                },
                {'name': 'MIMAS', 'semi_a_px': 40.0, 'semi_b_px': 40.0, 'semi_c_px': 40.0},
            ],
            'stars': [{'name': 'S'}],
            'ring_system': ring_system,
        }
    )
    tabs = model.object_tabs
    # MIMAS has table radii and spans less than 10 km per pixel, so it is nearer.
    assert _body_tab_order(tabs) == [1, 0]
    # Clearing the ring range makes validation refuse the scene, and a fixed-panel edit
    # refreshes the ranges to the unresolved order.
    del model.sim_params['ring_system']['range_km']
    tabs.refresh_ranges()
    assert _body_tab_order(tabs) == [0, 1]
    # Restoring the range through an object edit makes the scene valid again.
    model.sim_params['ring_system']['range_km'] = 2.0e6
    if edit == 'ring_system':
        tabs._on_ring_system_panel_edited(tabs.ring_system_panel)
    elif edit == 'ring_feature':
        tabs._on_ring_panel_edited(tabs.ring_panels[0])
    else:
        tabs._on_star_panel_edited(tabs.star_panels[0])
    assert _body_tab_order(tabs) == [1, 0]


def test_a_rename_moves_the_star_tab_to_its_place(model: Any) -> None:
    """Renaming a star reorders the star tabs by name."""
    model.object_tabs.add_star()
    model.object_tabs.add_star()
    tabs = model.object_tabs
    model.sim_params['stars'][0]['name'] = 'A'
    model.sim_params['stars'][1]['name'] = 'B'
    tabs.rebuild()
    first = tabs.star_panels[0]
    name = _row(first, 'name')
    name.editor.setText('Z')
    name.editor.editingFinished.emit()
    assert tabs.tab_widget.indexOf(first.widget) == tabs.tab_widget.count() - 2


def test_deleting_an_object_deletes_its_panel(model: Any) -> None:
    """Deleting a star leaves the live widgets of a scene that never had it."""
    model.object_tabs.add_body()
    expected = _live_widgets(model)
    model.object_tabs.add_star()
    model.object_tabs.delete_object('star', 0)
    assert _live_widgets(model) == expected


# ---- Ring advanced groups (orbit perturbations, planted errors, truth clutter) ----


def _ring_tab(model: Any) -> Any:
    """Add a ring feature and return its built tab widget."""
    model.object_tabs.add_ring()
    tab_idx = model.object_tabs.tab_index('ring', 0)
    assert tab_idx is not None
    return model.object_tabs.tab_widget.widget(tab_idx)


def _ring(model: Any) -> Any:
    """Return the first ring_system feature dict."""
    return model.sim_params['ring_system']['features'][0]


# ---------------------------------------------------------------------------
# Scene positions: the editor's own coordinate system
# ---------------------------------------------------------------------------


def test_an_unset_star_smear_shows_the_zero_vector(model: Any) -> None:
    """While the scene leaves star_smear out, its row shows the zero smear the renderer uses."""
    model.apply_scene(dict(_SCENE))
    model._general_panel.show_effective(model.sim_params)
    assert _row(model._general_panel, 'star_smear').editor.value() == [0.0, 0.0]


def test_a_status_and_tier_conflict_marks_both_rows(model: Any) -> None:
    """The refusal marks the status row and the tier row it compares, and both stay enabled."""
    model.apply_scene(dict(_SCENE, expected={'status': 'failed', 'confidence_tier': 'high'}))
    for key in ('status', 'confidence_tier'):
        row = _row(model._expected_panel, key)
        assert row.label.styleSheet() != ''
        assert row.editor.isEnabled()
        assert 'disagree' in row.editor.toolTip()
