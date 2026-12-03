"""Per-tab widget-state tests for the ``sd_create_simulated_image`` editor.

These exercise the editor's data model directly through its widgets, with no
file I/O: every star, body, and ring control follows the
absent-key discipline (an enable checkbox inserts its block; unchecked leaves
the key absent), edits write only their own key, and GUI-added objects carry
canonical value types.  The save / load / round-trip acceptance tests live in
``test_sim_editor_round_trip``.

Qt runs headless (offscreen platform).
"""

import math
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


def test_gui_added_star_psf_size_is_list(model: Any) -> None:
    """A GUI-added star stores psf_size as a list, not a tuple."""
    model._add_star_tab()
    psf_size = model.sim_params['stars'][0]['psf_size']
    assert isinstance(psf_size, list)
    assert psf_size == [11, 11]


def test_star_psf_size_edit_stays_a_list(model: Any) -> None:
    """Editing a star's PSF-window size keeps psf_size a list."""
    model._add_star_tab()
    model._on_star_psf_size_v_spin(0, 7)
    psf_size = model.sim_params['stars'][0]['psf_size']
    assert isinstance(psf_size, list)
    assert psf_size[0] == 7


def test_default_scene_has_no_optics_block(model: Any) -> None:
    """A fresh scene carries no optics block (the stage-activation floor)."""
    assert 'optics' not in model.sim_params


def test_ring_range_km_unchecked_leaves_key_absent(model: Any) -> None:
    """Disabling the ring-system physical-range control removes the key."""
    model._add_ring_tab()
    tab_idx = model._find_tab_by_properties('ring', 0)
    assert tab_idx is not None
    ring_tab = model._tabs.widget(tab_idx)
    ring_tab.range_km_check.click()
    assert 'range_km' in model.sim_params['ring_system']
    ring_tab.range_km_check.click()
    assert 'range_km' not in model.sim_params['ring_system']


def test_ring_kind_switch_rewrites_shape_keys(model: Any) -> None:
    """Switching a feature's kind swaps in exactly the kind's shape keys."""
    model._add_ring_tab()
    feature = model.sim_params['ring_system']['features'][0]
    assert 'width_px' in feature
    tab_idx = model._find_tab_by_properties('ring', 0)
    assert tab_idx is not None
    model._on_ring_kind(0, 'wave')
    assert 'width_px' not in feature
    assert feature['wavelength_px'] > 0.0
    assert feature['density_wave_damping_px'] > 0.0
    model._on_ring_kind(0, 'ringlet')
    assert 'wavelength_px' not in feature
    assert 'density_wave_damping_px' not in feature
    assert feature['width_px'] > 0.0


def test_a_kind_switch_shows_the_side_the_renderer_uses(model: Any) -> None:
    """After a switch to a one-sided kind the side combo shows that kind's default.

    The feature carries no side key, so the renderer uses the kind's default
    (``RING_SIDE_DEFAULTS``); the combo shows it, and showing it writes nothing.
    """
    tab = _ring_tab(model)
    feature = model.sim_params['ring_system']['features'][0]
    shown: list[tuple[str, str, bool]] = []
    for kind in ('edge', 'ramp', 'edge'):
        model._on_ring_kind(0, kind)
        shown.append((kind, tab.side_combo.currentText(), 'side' in feature))
    assert shown == [('edge', 'in', False), ('ramp', 'out', False), ('edge', 'in', False)]


def test_a_stored_side_is_shown_across_one_sided_kinds(model: Any) -> None:
    """A side the author chose stays in the feature and in the combo when the kind changes."""
    tab = _ring_tab(model)
    feature = model.sim_params['ring_system']['features'][0]
    model._on_ring_kind(0, 'edge')
    tab.side_combo.setCurrentText('out')
    model._on_ring_kind(0, 'ramp')
    model._on_ring_kind(0, 'edge')
    assert (tab.side_combo.currentText(), feature['side']) == ('out', 'out')


def test_a_kind_switch_shows_the_stored_shape_values(model: Any) -> None:
    """The shape spins show the values the feature holds after each switch.

    A value typed into a disabled spin isn't written, so the spin must not keep
    showing it once the kind takes the key again.
    """
    tab = _ring_tab(model)
    feature = model.sim_params['ring_system']['features'][0]
    model._on_ring_kind(0, 'edge')
    tab.width_spin.setValue(33.0)
    tab.wavelength_spin.setValue(44.0)
    tab.damping_spin.setValue(55.0)
    model._on_ring_kind(0, 'ringlet')
    assert tab.width_spin.value() == feature['width_px']
    model._on_ring_kind(0, 'wave')
    assert (tab.wavelength_spin.value(), tab.damping_spin.value()) == (
        feature['wavelength_px'],
        feature['density_wave_damping_px'],
    )


def test_a_grayed_shape_widget_says_which_kinds_take_its_key(model: Any) -> None:
    """A shape widget the kind rejects is disabled and its tooltip names the kinds that take it."""
    model._add_ring_tab()
    tab_idx = model._find_tab_by_properties('ring', 0)
    assert tab_idx is not None
    tab = model._tabs.widget(tab_idx)
    model._on_ring_kind(0, 'wave')
    assert not tab.width_spin.isEnabled()
    assert (
        "Disabled for a 'wave' feature: only ringlet, gap, and ramp features take width_px"
        in tab.width_spin.toolTip()
    )


def test_an_enabled_shape_widget_describes_its_key(model: Any) -> None:
    """A shape widget the kind takes is enabled and its tooltip names the key's unit."""
    model._add_ring_tab()
    tab_idx = model._find_tab_by_properties('ring', 0)
    assert tab_idx is not None
    tab = model._tabs.widget(tab_idx)
    assert tab.width_spin.isEnabled()
    assert tab.width_spin.toolTip() == 'width_px: the radial width, in ring-plane pixels.'


def test_deleting_the_last_ring_feature_retires_the_block(model: Any) -> None:
    """Removing the only feature drops the whole ring_system key."""
    model._add_ring_tab()
    assert 'ring_system' in model.sim_params
    model._delete_tab_by_index('ring', 0)
    assert 'ring_system' not in model.sim_params


def test_deleting_the_last_ring_feature_blocked_while_system_blocks_exist(model: Any) -> None:
    """The last feature tab refuses deletion while moonlets are authored.

    The system-level azimuthal / moonlets widgets live on the first
    feature's tab, so deleting the last feature would leave those blocks
    with no widget to reach them; the deletion is refused (with a status-bar
    explanation) until the blocks are disabled.
    """
    model._add_ring_tab()
    tab_idx = model._find_tab_by_properties('ring', 0)
    assert tab_idx is not None
    tab = model._tabs.widget(tab_idx)
    tab.moonlets_group.setChecked(True)
    model._on_ring_add_moonlet()
    model._delete_tab_by_index('ring', 0)
    assert len(model.sim_params['ring_system']['features']) == 1
    assert len(model.sim_params['ring_system']['moonlets']) == 1
    assert 'ring feature' in model.statusBar().currentMessage()


def test_deleting_the_last_ring_feature_allowed_after_blocks_removed(model: Any) -> None:
    """Disabling the system blocks unblocks the last feature's deletion."""
    model._add_ring_tab()
    tab_idx = model._find_tab_by_properties('ring', 0)
    assert tab_idx is not None
    tab = model._tabs.widget(tab_idx)
    tab.azimuthal_modulation_group.setChecked(True)
    model._delete_tab_by_index('ring', 0)
    assert 'ring_system' in model.sim_params
    tab.azimuthal_modulation_group.setChecked(False)
    model._delete_tab_by_index('ring', 0)
    assert 'ring_system' not in model.sim_params


def test_ring_opening_angle_spins_match_the_validator_range(model: Any) -> None:
    """The opening-angle spins mirror the validator's (-90, 90] range."""
    model._add_ring_tab()
    tab_idx = model._find_tab_by_properties('ring', 0)
    assert tab_idx is not None
    tab = model._tabs.widget(tab_idx)
    for key in ('opening_deg_obs', 'opening_deg_sun'):
        spin = getattr(tab, f'{key}_spin')
        assert spin.minimum() == -89.9
        assert spin.maximum() == 90.0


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


# ---- Per-star information-asymmetry controls ----


def _star_tab(model: Any) -> Any:
    """Return the widget of the first star's tab."""
    tab_idx = model._find_tab_by_properties('star', 0)
    assert tab_idx is not None
    return model._tabs.widget(tab_idx)


def test_star_default_omits_navigable_key(model: Any) -> None:
    """A GUI-added star leaves the navigable key absent (absent means navigable)."""
    model._add_star_tab()
    assert 'navigable' not in model.sim_params['stars'][0]


def test_star_navigable_uncheck_writes_false(model: Any) -> None:
    """Unchecking navigable writes the present ``navigable: false`` key."""
    model._add_star_tab()
    _star_tab(model).navigable_check.click()
    assert model.sim_params['stars'][0]['navigable'] is False


def test_star_navigable_recheck_removes_key(model: Any) -> None:
    """Re-checking navigable drops the key back to absent."""
    model._add_star_tab()
    check = _star_tab(model).navigable_check
    check.click()
    check.click()
    assert 'navigable' not in model.sim_params['stars'][0]


def test_star_catalog_error_toggle_writes_both_keys(model: Any) -> None:
    """Enabling catalog error inserts both v and u keys; disabling removes them."""
    model._add_star_tab()
    check = _star_tab(model).catalog_error_check
    check.click()
    star = model.sim_params['stars'][0]
    assert 'catalog_error_v' in star
    assert 'catalog_error_u' in star
    check.click()
    assert 'catalog_error_v' not in star
    assert 'catalog_error_u' not in star


def test_star_catalog_error_spin_writes_value(model: Any) -> None:
    """A catalog-error spin edit writes its own key once enabled."""
    model._add_star_tab()
    tab = _star_tab(model)
    tab.catalog_error_check.click()
    tab.catalog_error_v_spin.setValue(1.5)
    assert model.sim_params['stars'][0]['catalog_error_v'] == 1.5


def test_star_delta_mag_toggle_inserts_and_removes(model: Any) -> None:
    """The variable-star enable inserts and removes the delta_mag key."""
    model._add_star_tab()
    check = _star_tab(model).delta_mag_check
    check.click()
    assert 'delta_mag' in model.sim_params['stars'][0]
    check.click()
    assert 'delta_mag' not in model.sim_params['stars'][0]


def test_star_companion_toggle_inserts_and_removes(model: Any) -> None:
    """The companion group inserts the map with its three keys and removes it."""
    model._add_star_tab()
    group = _star_tab(model).companion_group
    group.setChecked(True)
    assert set(model.sim_params['stars'][0]['companion']) == {'sep_px', 'delta_mag', 'angle_deg'}
    group.setChecked(False)
    assert 'companion' not in model.sim_params['stars'][0]


def test_star_companion_delta_mag_shows_the_declared_default(model: Any) -> None:
    """A star without a companion shows the delta magnitude the scene types declare."""
    model._add_star_tab()
    spin = _star_tab(model).companion_dmag_spin
    assert spin.value() == 0.0


def test_star_companion_spin_writes_sub_key(model: Any) -> None:
    """A companion spin edit updates its own sub-key in the companion map."""
    model._add_star_tab()
    tab = _star_tab(model)
    tab.companion_group.setChecked(True)
    tab.companion_sep_spin.setValue(4.0)
    assert model.sim_params['stars'][0]['companion']['sep_px'] == 4.0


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


def test_ring_mode_add_and_remove_row(model: Any) -> None:
    """Adding an m-mode row writes the modes list; removing the last drops the key."""
    tab = _ring_tab(model)
    model._on_ring_add_mode(0)
    modes = _ring(model)['orbit']['modes']
    assert set(modes[0]) == {'m', 'amp_px', 'peri_deg'}
    model._remove_ring_mode_row(0, tab.mode_rows[0])
    assert 'modes' not in _ring(model)['orbit']


def test_ring_mode_row_edit_writes_value(model: Any) -> None:
    """Editing an m-mode row's m spin rewrites the modes list."""
    tab = _ring_tab(model)
    model._on_ring_add_mode(0)
    tab.mode_rows[0].m_spin.setValue(3)
    assert _ring(model)['orbit']['modes'][0]['m'] == 3


def test_ring_edge_wave_toggle_inserts_and_removes(model: Any) -> None:
    """The edge-wave group inserts the full map and removes it when disabled."""
    tab = _ring_tab(model)
    tab.edge_wave_group.setChecked(True)
    assert set(_ring(model)['orbit']['edge_wave']) == {
        'amp_px',
        'wavelength_px',
        'edge_wave_damping_deg',
        'lam0_deg',
    }
    assert _ring(model)['orbit']['edge_wave']['edge_wave_damping_deg'] == 30.0
    tab.edge_wave_group.setChecked(False)
    assert 'edge_wave' not in _ring(model)['orbit']


def test_ring_edge_wave_toggle_keeps_unrounded_values(model: Any) -> None:
    """Turning the edge-wave group off and on restores values finer than the spins show."""
    tab = _ring_tab(model)
    tab.edge_wave_group.setChecked(True)
    damping_deg = 34.37746770784939
    _ring(model)['orbit']['edge_wave']['edge_wave_damping_deg'] = damping_deg
    tab.edge_wave_damp_spin.blockSignals(True)
    tab.edge_wave_damp_spin.setValue(damping_deg)
    tab.edge_wave_damp_spin.blockSignals(False)
    tab.edge_wave_group.setChecked(False)
    tab.edge_wave_group.setChecked(True)
    assert _ring(model)['orbit']['edge_wave']['edge_wave_damping_deg'] == damping_deg


def test_ring_edge_wave_toggle_takes_a_spin_edited_while_off(model: Any) -> None:
    """A spin edited while the edge-wave group is off wins over the removed value."""
    tab = _ring_tab(model)
    tab.edge_wave_group.setChecked(True)
    tab.edge_wave_group.setChecked(False)
    tab.edge_wave_damp_spin.setValue(45.0)
    tab.edge_wave_group.setChecked(True)
    assert _ring(model)['orbit']['edge_wave']['edge_wave_damping_deg'] == 45.0


def test_ring_edge_wave_spin_writes_sub_key(model: Any) -> None:
    """An edge-wave amplitude edit writes its own key once enabled."""
    tab = _ring_tab(model)
    tab.edge_wave_group.setChecked(True)
    tab.edge_wave_amp_spin.setValue(2.5)
    assert _ring(model)['orbit']['edge_wave']['amp_px'] == 2.5


def test_ring_edge_wave_damping_spin_reaches_the_degree_cap(model: Any) -> None:
    """The damping spin's maximum is in degrees and sits just inside the validator's cap."""
    tab = _ring_tab(model)
    tab.edge_wave_group.setChecked(True)
    spin = tab.edge_wave_damp_spin
    spin.setValue(spin.maximum())
    assert _ring(model)['orbit']['edge_wave']['edge_wave_damping_deg'] == pytest.approx(
        360.0 / math.pi, abs=0.01
    )
    _validate_editor_scene(model)


def test_ring_orbit_error_toggle_inserts_and_removes(model: Any) -> None:
    """The planted orbit-error group inserts all three keys and removes the map."""
    tab = _ring_tab(model)
    tab.orbit_error_group.setChecked(True)
    assert set(_ring(model)['orbit_error']) == {
        'delta_a_px',
        'delta_ae_px',
        'delta_long_peri_deg',
    }
    tab.orbit_error_group.setChecked(False)
    assert 'orbit_error' not in _ring(model)


def test_ring_orbit_error_spin_writes_own_key(model: Any) -> None:
    """An orbit-error delta_a edit writes its own key once enabled."""
    tab = _ring_tab(model)
    tab.orbit_error_group.setChecked(True)
    tab.orbit_error_a_spin.setValue(2.5)
    assert _ring(model)['orbit_error']['delta_a_px'] == 2.5


def test_ring_sigma_toggle_inserts_and_removes(model: Any) -> None:
    """The declared-sigma group inserts all three keys and removes the map."""
    tab = _ring_tab(model)
    tab.orbit_sigma_group.setChecked(True)
    assert set(_ring(model)['declared_orbit_sigma']) == {
        'sigma_a_px',
        'sigma_ae_px',
        'sigma_long_peri_deg',
    }
    tab.orbit_sigma_group.setChecked(False)
    assert 'declared_orbit_sigma' not in _ring(model)


def test_ring_sigma_spin_writes_own_key(model: Any) -> None:
    """A declared-sigma sigma_a edit writes its own key once enabled."""
    tab = _ring_tab(model)
    tab.orbit_sigma_group.setChecked(True)
    tab.orbit_sigma_a_spin.setValue(1.5)
    assert _ring(model)['declared_orbit_sigma']['sigma_a_px'] == 1.5


def test_ring_modulation_toggle_creates_and_prunes_azimuthal(model: Any) -> None:
    """The modulation sub-group creates the azimuthal block and prunes it empty."""
    tab = _ring_tab(model)
    tab.azimuthal_modulation_group.setChecked(True)
    modulation = model.sim_params['ring_system']['azimuthal']['modulation']
    assert set(modulation) == {'amplitude', 'm', 'brightness_peak_longitude_deg'}
    tab.azimuthal_modulation_group.setChecked(False)
    assert 'azimuthal' not in model.sim_params['ring_system']


def test_ring_shadow_toggle_inserts_sub_map(model: Any) -> None:
    """The planet-shadow sub-group writes its full sub-map."""
    tab = _ring_tab(model)
    tab.azimuthal_shadow_group.setChecked(True)
    shadow = model.sim_params['ring_system']['azimuthal']['shadow']
    assert set(shadow) == {'start_deg', 'extent_deg', 'darkness'}


def test_ring_spokes_toggle_inserts_sub_map(model: Any) -> None:
    """The spokes sub-group writes its full sub-map."""
    tab = _ring_tab(model)
    tab.azimuthal_spokes_group.setChecked(True)
    spokes = model.sim_params['ring_system']['azimuthal']['spokes']
    assert set(spokes) == {'count', 'r_inner_px', 'r_outer_px', 'width_deg', 'contrast'}


def test_ring_spokes_value_edit_writes_own_key(model: Any) -> None:
    """A spokes contrast edit writes only its own sub-key."""
    tab = _ring_tab(model)
    tab.azimuthal_spokes_group.setChecked(True)
    tab.spokes_contrast_spin.setValue(-0.4)
    assert model.sim_params['ring_system']['azimuthal']['spokes']['contrast'] == -0.4


def test_ring_disabling_one_azimuthal_sub_keeps_others(model: Any) -> None:
    """Removing one azimuthal sub-map leaves the block while another is enabled."""
    tab = _ring_tab(model)
    tab.azimuthal_modulation_group.setChecked(True)
    tab.azimuthal_spokes_group.setChecked(True)
    tab.azimuthal_modulation_group.setChecked(False)
    azimuthal = model.sim_params['ring_system']['azimuthal']
    assert 'modulation' not in azimuthal
    assert 'spokes' in azimuthal


def test_ring_moonlets_toggle_and_add(model: Any) -> None:
    """Enabling moonlets inserts an empty list; adding one seeds a disc entry."""
    tab = _ring_tab(model)
    tab.moonlets_group.setChecked(True)
    assert model.sim_params['ring_system']['moonlets'] == []
    model._on_ring_add_moonlet()
    moonlet = model.sim_params['ring_system']['moonlets'][0]
    assert set(moonlet) == {'a_px', 'lam_deg', 'radius_px', 'amplitude'}


def test_ring_moonlet_propeller_sub_group_writes_propeller(model: Any) -> None:
    """Checking a moonlet's propeller sub-group adds the propeller map."""
    tab = _ring_tab(model)
    tab.moonlets_group.setChecked(True)
    model._on_ring_add_moonlet()
    tab.moonlet_rows[0].propeller_group.setChecked(True)
    propeller = model.sim_params['ring_system']['moonlets'][0]['propeller']
    assert set(propeller) == {'length_deg', 'width_px', 'contrast'}


def test_ring_moonlets_toggle_off_removes_key(model: Any) -> None:
    """Disabling the moonlets group removes the key entirely."""
    tab = _ring_tab(model)
    tab.moonlets_group.setChecked(True)
    model._on_ring_add_moonlet()
    tab.moonlets_group.setChecked(False)
    assert 'moonlets' not in model.sim_params['ring_system']


def test_ring_moonlet_remove_row_empties_list(model: Any) -> None:
    """Removing the only moonlet row leaves an enabled empty list."""
    tab = _ring_tab(model)
    tab.moonlets_group.setChecked(True)
    model._on_ring_add_moonlet()
    model._remove_ring_moonlet_row(tab.moonlet_rows[0])
    assert model.sim_params['ring_system']['moonlets'] == []


def test_ring_advanced_groups_only_on_first_feature_tab(model: Any) -> None:
    """System-level truth groups appear on the first feature's tab only."""
    _ring_tab(model)
    model._add_ring_tab()
    tab_idx = model._find_tab_by_properties('ring', 1)
    assert tab_idx is not None
    second = model._tabs.widget(tab_idx)
    assert hasattr(second, 'edge_wave_group') is True
    assert hasattr(second, 'moonlets_group') is False


# ---------------------------------------------------------------------------
# Scene positions: the editor's own coordinate system
# ---------------------------------------------------------------------------


def test_gui_added_star_defaults_to_the_frame_center(model: Any) -> None:
    """A new star starts at the frame center in pixel corner coordinates."""
    model._add_star_tab()
    star = model.sim_params['stars'][0]
    assert star['v'] == model.sim_params['size_v'] / 2.0


def test_gui_added_star_and_ring_system_are_concentric(model: Any) -> None:
    """A fresh scene's star and ring system share one center."""
    model._add_star_tab()
    model._add_ring_tab()
    star = model.sim_params['stars'][0]
    geometry = model.sim_params['ring_system']['geometry']
    assert star['v'] == geometry['center_v']
