"""Scene keys left out, in the ``sd_create_simulated_image`` editor.

A scene leaves a key out to take its default.  These tests check that a body whose name
and center are left out shows the renderer's name and the frame center, that an unset
key shows the renderer's default, that unset derived values follow edits, and that
loading a scene leaves it unchanged.  The remaining tests check that a ring kind switch
fills a required shape key the feature leaves out, and that a body whose range is unset
counts at its default range when the editor picks a range for an added body and when it
warns about duplicate ranges.  The last tests check that the range box writes the
default range its spin shows, and that the navigation-override group writes only the
keys the author edits and shows the body's own values for the keys it leaves unset.

Qt runs headless (offscreen platform).
"""

import copy
import os
from typing import Any

import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

try:
    from PyQt6.QtWidgets import QApplication, QComboBox, QMessageBox, QWidget
except (ImportError, OSError) as exc:
    pytest.skip(
        f'PyQt6/QtWidgets not available: {exc}',
        allow_module_level=True,
    )

from spindoctor.sim.render.settings import resolve_render_settings
from spindoctor.sim.scene.fields import default_limb_roughness_rms
from spindoctor.sim.scene.idealized import MIN_FRAME_SIZE_PX
from spindoctor.sim.scene.truth import SKY_COUNTS_DEFAULTS
from spindoctor.sim.scene.truth_body import DEFAULT_ANTI_ALIASING
from spindoctor.sim.scene.validate import validate_sim_params
from spindoctor.ui.sim_editor import CreateSimulatedImageModel

# Two bodies, an ellipsoid and a mesh, that set few keys and leave every sub-block
# empty.  Each body sets its axes so that it is drawn.  The mesh body sets a center
# away from the frame center, because two overlapping bodies need ranges to order them.
_EMPTY_BLOCK_BODIES: list[dict[str, Any]] = [
    {
        'semi_a_px': 20.0,
        'semi_b_px': 15.0,
        'opposition_surge': {},
        'albedo_texture': {'spots': [{}]},
        'disc_texture': {'storms': [{}]},
        'transits': [{'moon': {}, 'shadow': {}}],
        'atmosphere': {'scale_height_px': 8.0, 'tau_ref': 1.0},
        'nav_override': {},
    },
    {
        'center_v': 40.0,
        'center_u': 40.0,
        'semi_a_px': 20.0,
        'semi_b_px': 15.0,
        'shape_model': 'polyhedral_mesh',
        'pose_scatter': {},
    },
]

# The frame-wide blocks, each empty or holding only the keys it needs.
_EMPTY_FRAME_BLOCKS: dict[str, Any] = {
    'noise': {},
    'optics': {
        'psf': {'sigma_v': 1.0},
        'smear': [{}],
        'distortion': {},
        'ghosts': [{}],
        'stray_light': {},
    },
    'detector': {},
    'artifacts': {},
    'sky_counts': {},
}


@pytest.fixture
def qapp(qapp: QApplication, monkeypatch: pytest.MonkeyPatch) -> QApplication:
    """Return the shared headless Qt application, with error dialogs patched to raise."""

    def _raise(*args: Any, **kwargs: Any) -> None:
        raise AssertionError(f'error dialog raised: {args!r}')

    monkeypatch.setattr(QMessageBox, 'critical', staticmethod(_raise))
    return qapp


def test_body_without_name_or_center_shows_the_renderers(qapp: QApplication) -> None:
    """An unnamed, uncentered body shows the renderer's name and the frame center."""
    model: Any = CreateSimulatedImageModel()
    model._apply_params_dict(
        {
            'instrument': 'coiss_nac',
            'size_v': 300,
            'size_u': 400,
            'bodies': [{'semi_a_px': 20.0, 'semi_b_px': 15.0}],
        }
    )
    tab: Any = model._tabs.widget(model._find_tab_by_properties('body', 0))
    shown = (tab.name_edit.text(), tab.center_v_spin.value(), tab.center_u_spin.value())
    assert shown == ('SIM-BODY-1', 150.0, 200.0)


def test_spk_edit_keeps_an_absent_reference_range_absent(qapp: QApplication) -> None:
    """An edit to another spin keeps an unset reference range unset."""
    model: Any = CreateSimulatedImageModel()
    model._apply_params_dict(
        {'instrument': 'coiss_nac', 'size_v': 300, 'size_u': 400, 'spk_error': {'dv_px': 1.0}}
    )
    model._spk_du_spin.setValue(2.0)
    assert model.sim_params['spk_error'] == {'dv_px': 1.0, 'du_px': 2.0}


def _loaded(scene: dict[str, Any]) -> Any:
    """Return a fresh editor with ``scene`` loaded into it."""
    model: Any = CreateSimulatedImageModel()
    model._apply_params_dict(copy.deepcopy(scene))
    return model


def _body_tab(model: Any, idx: int) -> Any:
    """Return the built tab widget of the body at ``idx``."""
    return model._tabs.widget(model._find_tab_by_properties('body', idx))


_FRAME_300_BY_400: dict[str, Any] = {'instrument': 'coiss_nac', 'size_v': 300, 'size_u': 400}


def test_unset_keys_show_the_renderers_defaults(qapp: QApplication) -> None:
    """An unset key's control shows the value the renderer draws with."""
    body = {'semi_a_px': 20.0, 'semi_b_px': 15.0, 'opposition_surge': {}}
    model = _loaded({**_FRAME_300_BY_400, 'bodies': [body], 'sky_counts': {}, 'spk_error': {}})
    tab = _body_tab(model, 0)
    shown = (
        tab.anti_aliasing_spin.value(),
        tab.semi_c_spin.value(),
        tab.surge_amplitude_spin.value(),
        model._sky_density_spin.value(),
        model._spk_range_spin.value(),
    )
    assert shown == (
        DEFAULT_ANTI_ALIASING,
        15.0,
        0.0,
        SKY_COUNTS_DEFAULTS['density_factor'],
        0.0,
    )


def test_loading_a_scene_leaves_it_unchanged(qapp: QApplication) -> None:
    """Loading a scene and touching nothing leaves the editor's scene equal to it."""
    scene = {
        **_FRAME_300_BY_400,
        'random_seed': 42,
        **_EMPTY_FRAME_BLOCKS,
        'offset_v': 0.0,
        'offset_u': 0.0,
        'offset_rotation_deg': 0.0,
        'exposure_sec': 1.0,
        'time': 0.0,
        'ring_epoch': 0.0,
        'closest_planet': 'SATURN',
        'bodies': _EMPTY_BLOCK_BODIES,
        'stars': [],
    }
    validate_sim_params(copy.deepcopy(scene), source='round-trip scene')
    assert _loaded(scene).sim_params == scene


def test_a_semi_axis_edit_moves_an_unset_semi_c(qapp: QApplication) -> None:
    """Editing semi_a_px moves what an unset semi_c_px shows, without writing it."""
    model = _loaded({**_FRAME_300_BY_400, 'bodies': [{'semi_a_px': 20.0, 'semi_b_px': 15.0}]})
    tab = _body_tab(model, 0)
    tab.semi_a_spin.setValue(10.0)
    shown = (tab.semi_c_spin.value(), 'semi_c_px' in model.sim_params['bodies'][0])
    assert shown == (10.0, False)


def test_a_frame_size_change_moves_an_unset_center(qapp: QApplication) -> None:
    """Changing the frame height moves what an unset center shows, without writing it."""
    model = _loaded({**_FRAME_300_BY_400, 'bodies': [{'semi_a_px': 20.0, 'semi_b_px': 15.0}]})
    model._size_v_spin.setValue(600)
    shown = (_body_tab(model, 0).center_v_spin.value(), 'center_v' in model.sim_params['bodies'][0])
    assert shown == (300.0, False)


def test_spk_edit_keeps_a_reference_range_finer_than_the_spin_shows(
    qapp: QApplication,
) -> None:
    """An edit to another spin keeps a reference range that its own spin rounds to 0."""
    model = _loaded({**_FRAME_300_BY_400, 'spk_error': {'dv_px': 1.0, 'reference_range_km': 0.004}})
    model._spk_du_spin.setValue(2.0)
    assert model.sim_params['spk_error']['reference_range_km'] == 0.004


def test_an_empty_ring_modulation_starts_turned_off(qapp: QApplication) -> None:
    """An empty azimuthal modulation block starts turned off, as the renderer skips it."""
    model: Any = CreateSimulatedImageModel()
    model._add_ring_tab()
    model.sim_params['ring_system']['azimuthal'] = {'modulation': {}}
    model._rebuild_dynamic_tabs()
    tab = model._tabs.widget(model._find_tab_by_properties('ring', 0))
    assert tab.azimuthal_modulation_group.isChecked() is False


_RING_GEOMETRY: dict[str, Any] = {'opening_deg_obs': 90.0, 'opening_deg_sun': 90.0}


def test_a_kind_switch_fills_an_absent_required_shape_key(qapp: QApplication) -> None:
    """A switch to a kind that needs an absent shape key writes the editor's starting width."""
    feature = {'name': 'Edge', 'kind': 'edge', 'tau': 1.0, 'orbit': {'a_px': 100.0}}
    scene = {
        **_FRAME_300_BY_400,
        'random_seed': 42,
        'ring_system': {'geometry': _RING_GEOMETRY, 'features': [feature]},
    }
    validate_sim_params(copy.deepcopy(scene), source='edge scene')
    model = _loaded(scene)
    model._on_ring_kind(0, 'ringlet')
    assert model.sim_params['ring_system']['features'][0]['width_px'] == 20.0


# The first body sits at the frame center with no range, so the renderer draws it at
# its default range of 1; the second sits apart from it.
_UNSET_RANGE_BODY: dict[str, Any] = {'semi_a_px': 10.0, 'semi_b_px': 10.0}
_APART_BODY: dict[str, Any] = {
    'semi_a_px': 10.0,
    'semi_b_px': 10.0,
    'center_v': 40.0,
    'center_u': 40.0,
}


def test_an_added_body_skips_an_unset_bodys_default_range(qapp: QApplication) -> None:
    """A body added beside one whose range is unset takes a range the other doesn't use."""
    scene = {**_FRAME_300_BY_400, 'random_seed': 42, 'bodies': [_UNSET_RANGE_BODY]}
    validate_sim_params(copy.deepcopy(scene), source='unset range scene')
    model = _loaded(scene)
    model._add_body_tab()
    assert model.sim_params['bodies'][1]['range_km'] == 2.0


def test_an_unset_range_counts_toward_the_duplicate_warning(qapp: QApplication) -> None:
    """A body whose unset range defaults to another body's range raises the warning."""
    scene = {
        **_FRAME_300_BY_400,
        'random_seed': 42,
        'bodies': [_UNSET_RANGE_BODY, {**_APART_BODY, 'range_km': 1.0}],
    }
    validate_sim_params(copy.deepcopy(scene), source='duplicate range scene')
    assert _loaded(scene)._warning_label.text() == 'Warning: duplicate body ranges'


# The second body's range is unset, so its default is 2, which no other body's range
# or index default matches.
_SECOND_UNSET_SCENE: dict[str, Any] = {
    **_FRAME_300_BY_400,
    'random_seed': 42,
    'bodies': [_APART_BODY, _UNSET_RANGE_BODY],
}


@pytest.mark.parametrize(
    ('range_km', 'enabled'), [(None, False), (2.0, True)], ids=['unset', 'set']
)
def test_the_range_spin_is_enabled_only_for_a_set_range(
    qapp: QApplication, range_km: float | None, enabled: bool
) -> None:
    """The range spin starts disabled for an unset range and enabled for a set one."""
    scene = copy.deepcopy(_SECOND_UNSET_SCENE)
    if range_km is not None:
        scene['bodies'][1]['range_km'] = range_km
    assert _body_tab(_loaded(scene), 1).range_spin.isEnabled() is enabled


def test_setting_an_unset_range_writes_the_shown_default(qapp: QApplication) -> None:
    """Checking an unset body's range box writes the default its spin shows and enables it."""
    model = _loaded(_SECOND_UNSET_SCENE)
    tab = _body_tab(model, 1)
    tab.range_check.click()
    assert model.sim_params['bodies'][1]['range_km'] == pytest.approx(2.0)
    assert tab.range_spin.isEnabled()


def test_clearing_a_range_rechecks_the_duplicate_warning(qapp: QApplication) -> None:
    """Clearing a range that duplicates another body's puts the default back in its spin.

    The default ends the duplicate warning, and the spin is disabled.
    """
    scene = copy.deepcopy(_SECOND_UNSET_SCENE)
    scene['bodies'][0]['range_km'] = 1.0
    scene['bodies'][1]['range_km'] = 1.0
    model = _loaded(scene)
    tab = _body_tab(model, 1)
    assert model._warning_label.text() == 'Warning: duplicate body ranges'
    tab.range_check.click()
    assert 'range_km' not in model.sim_params['bodies'][1]
    assert model._warning_label.text() == ''
    assert tab.range_spin.value() == pytest.approx(2.0)
    assert not tab.range_spin.isEnabled()


def test_an_unset_km_per_pixel_stays_absent_and_never_writes_zero(qapp: QApplication) -> None:
    """A body that omits km_per_pixel shows a disabled spin; checking and clearing the box
    writes the declared minimum, then removes the key, and never writes 0."""
    model = _loaded(_SECOND_UNSET_SCENE)
    tab = _body_tab(model, 1)
    body = model.sim_params['bodies'][1]
    assert 'km_per_pixel' not in body
    assert not tab.km_per_pixel_spin.isEnabled()
    assert tab.km_per_pixel_spin.minimum() > 0.0
    tab.km_per_pixel_check.click()
    assert body['km_per_pixel'] == pytest.approx(tab.km_per_pixel_spin.minimum())
    validate_sim_params(model.sim_params, source='probe')
    tab.km_per_pixel_check.click()
    assert 'km_per_pixel' not in body


# A mesh body whose override group is on and sets none of its keys.
_OVERRIDE_BODY: dict[str, Any] = {
    'semi_a_px': 20.0,
    'semi_b_px': 15.0,
    'shape_model': 'polyhedral_mesh',
    'nav_override': {},
}


def _set_control(control: Any, value: Any) -> None:
    """Set a combo box's text, a spin's value, or the first spin of a list of spins.

    Parameters:
        control: A combo box, a spin box, or a list of spin boxes.
        value: The text or value to set.
    """
    if isinstance(control, QComboBox):
        control.setCurrentText(value)
    elif isinstance(control, list):
        control[0].setValue(value)
    else:
        control.setValue(value)


def _control_value(control: Any) -> Any:
    """Return a combo box's text, a spin's value, or the first spin's value of a list.

    Parameters:
        control: A combo box, a spin box, or a list of spin boxes.

    Returns:
        The text or value the control shows.
    """
    if isinstance(control, QComboBox):
        return control.currentText()
    if isinstance(control, list):
        return control[0].value()
    return control.value()


@pytest.mark.parametrize(
    ('body_pose', 'override', 'attr', 'value', 'expected'),
    [
        (
            None,
            {'mesh_lumpiness': 0.3},
            'nav_shape_combo',
            'ellipsoid',
            {'mesh_lumpiness': 0.3, 'shape_model': 'ellipsoid'},
        ),
        (
            None,
            {'shape_model': 'polyhedral_mesh'},
            'nav_lump_spin',
            0.5,
            {'shape_model': 'polyhedral_mesh', 'mesh_lumpiness': pytest.approx(0.5)},
        ),
        (
            [10.0, 20.0, 30.0],
            {'shape_model': 'polyhedral_mesh'},
            'nav_pose_spins',
            40.0,
            {
                'shape_model': 'polyhedral_mesh',
                'pose_euler_deg': pytest.approx([40.0, 20.0, 30.0]),
            },
        ),
        (
            None,
            {'pose_euler_deg': [10.0, 20.0, 30.0]},
            'nav_pose_spins',
            40.0,
            {'pose_euler_deg': pytest.approx([40.0, 20.0, 30.0])},
        ),
    ],
    ids=['shape', 'lumpiness', 'pose', 'set-pose'],
)
def test_an_override_edit_writes_only_its_own_key(
    qapp: QApplication,
    body_pose: list[float] | None,
    override: dict[str, Any],
    attr: str,
    value: Any,
    expected: dict[str, Any],
) -> None:
    """An edit to one override control writes its key and leaves the others as stored.

    A pose edit keeps the other two axes of the pose the navigator would otherwise use:
    the override's own pose if it sets one, else the body's.
    """
    body = {**_OVERRIDE_BODY, 'nav_override': override}
    if body_pose is not None:
        body['pose_euler_deg'] = body_pose
    model = _loaded({**_FRAME_300_BY_400, 'bodies': [body]})
    _set_control(getattr(_body_tab(model, 0), attr), value)
    assert model.sim_params['bodies'][0]['nav_override'] == expected


def test_turning_the_override_on_writes_an_empty_override(qapp: QApplication) -> None:
    """Turning the override group on writes an override that sets no key."""
    body = {key: value for key, value in _OVERRIDE_BODY.items() if key != 'nav_override'}
    model = _loaded({**_FRAME_300_BY_400, 'bodies': [body]})
    _body_tab(model, 0).nav_override_group.setChecked(True)
    assert model.sim_params['bodies'][0]['nav_override'] == {}


def test_turning_the_override_back_on_shows_the_bodys_values(qapp: QApplication) -> None:
    """Turning the override off and on again shows the body's lumpiness, not the old one."""
    body = {**_OVERRIDE_BODY, 'mesh_lumpiness': 0.2, 'nav_override': {'mesh_lumpiness': 0.0}}
    tab = _body_tab(_loaded({**_FRAME_300_BY_400, 'bodies': [body]}), 0)
    tab.nav_override_group.setChecked(False)
    tab.nav_override_group.setChecked(True)
    assert tab.nav_lump_spin.value() == pytest.approx(0.2)


def test_a_body_shape_edit_moves_an_unset_predicted_shape(qapp: QApplication) -> None:
    """Switching the body's shape moves what an unset predicted shape shows."""
    model = _loaded({**_FRAME_300_BY_400, 'bodies': [_OVERRIDE_BODY]})
    tab = _body_tab(model, 0)
    tab.shape_combo.setCurrentText('ellipsoid')
    assert tab.nav_shape_combo.currentText() == 'ellipsoid'
    assert model.sim_params['bodies'][0]['nav_override'] == {}


def test_a_body_lumpiness_edit_moves_an_unset_predicted_lumpiness(qapp: QApplication) -> None:
    """Editing the body's lumpiness moves what an unset predicted lumpiness shows."""
    model = _loaded({**_FRAME_300_BY_400, 'bodies': [_OVERRIDE_BODY]})
    tab = _body_tab(model, 0)
    tab.mesh_lumpiness_spin.setValue(0.5)
    assert tab.nav_lump_spin.value() == pytest.approx(0.5)
    assert model.sim_params['bodies'][0]['nav_override'] == {}


def test_a_body_pose_edit_moves_an_unset_predicted_pose(qapp: QApplication) -> None:
    """Editing the body's pose moves what an unset predicted pose shows."""
    model = _loaded({**_FRAME_300_BY_400, 'bodies': [_OVERRIDE_BODY]})
    tab = _body_tab(model, 0)
    tab.pose_spins[0].setValue(30.0)
    assert tab.nav_pose_spins[0].value() == pytest.approx(30.0)
    assert model.sim_params['bodies'][0]['nav_override'] == {}


@pytest.mark.parametrize(
    ('override', 'attr', 'value', 'nav_attr', 'kept'),
    [
        (
            {'shape_model': 'polyhedral_mesh'},
            'shape_combo',
            'ellipsoid',
            'nav_shape_combo',
            'polyhedral_mesh',
        ),
        ({'mesh_lumpiness': 0.0}, 'mesh_lumpiness_spin', 0.5, 'nav_lump_spin', pytest.approx(0.0)),
        (
            {'pose_euler_deg': [0.0, 0.0, 0.0]},
            'pose_spins',
            30.0,
            'nav_pose_spins',
            pytest.approx(0.0),
        ),
    ],
    ids=['shape', 'lumpiness', 'pose'],
)
def test_a_body_edit_keeps_a_set_predicted_value(
    qapp: QApplication,
    override: dict[str, Any],
    attr: str,
    value: Any,
    nav_attr: str,
    kept: Any,
) -> None:
    """Editing a body value leaves the matching predicted value the override sets."""
    body = {**_OVERRIDE_BODY, 'nav_override': override}
    tab = _body_tab(_loaded({**_FRAME_300_BY_400, 'bodies': [body]}), 0)
    _set_control(getattr(tab, attr), value)
    assert _control_value(getattr(tab, nav_attr)) == kept


def test_a_kind_switch_keeps_a_stored_width(qapp: QApplication) -> None:
    """A switch to a kind that needs a width keeps the width the feature already has."""
    feature = {
        'name': 'Gap',
        'kind': 'gap',
        'tau': 1.0,
        'width_px': 33.0,
        'orbit': {'a_px': 100.0},
    }
    scene = {
        **_FRAME_300_BY_400,
        'random_seed': 42,
        'ring_system': {'geometry': _RING_GEOMETRY, 'features': [feature]},
    }
    validate_sim_params(copy.deepcopy(scene), source='gap scene')
    model = _loaded(scene)
    model._on_ring_kind(0, 'ringlet')
    assert model.sim_params['ring_system']['features'][0]['width_px'] == 33.0


def test_adding_a_ring_to_a_ring_system_without_features(qapp: QApplication) -> None:
    """A ring system that leaves out ``features`` takes the added ring as its first."""
    scene = {
        **_FRAME_300_BY_400,
        'random_seed': 42,
        'ring_system': {'geometry': _RING_GEOMETRY},
    }
    model = _loaded(scene)
    model._add_ring_tab()
    assert len(model.sim_params['ring_system']['features']) == 1


def test_an_absent_expected_tier_shows_none(qapp: QApplication) -> None:
    """An expected block that leaves out the tier shows the (none) choice."""
    model = _loaded({**_FRAME_300_BY_400, 'expected': {'status': 'success'}})
    assert model._expected_tier_combo.currentText() == '(none)'


def test_the_noise_panel_shows_the_defaults_for_absent_keys(qapp: QApplication) -> None:
    """A scene whose noise block leaves out every key shows each control's default."""
    model = _loaded({'instrument': 'coiss_nac', 'noise': {}})
    shown = (
        model._poisson_check.isChecked(),
        model._read_noise_spin.value(),
        model._cosmic_ray_spin.value(),
    )
    assert shown == (True, 4.0, 0.0)


def _atmosphere_widget(model: Any) -> Any:
    """Build the atmosphere group for a body whose atmosphere sets only the required keys."""
    widget = QWidget()
    body = {'atmosphere': {'scale_height_px': 8.0, 'tau_ref': 1.0}}
    model._build_atmosphere_group(widget, 0, body)
    return widget


def test_the_atmosphere_asymmetry_spin_shows_zero_when_absent(qapp: QApplication) -> None:
    """An atmosphere that leaves out ``g`` shows 0.0 in the asymmetry spin."""
    model: Any = CreateSimulatedImageModel()
    assert _atmosphere_widget(model).atmosphere_g_spin.value() == 0.0


def test_the_atmosphere_reference_altitude_spin_shows_zero_when_absent(
    qapp: QApplication,
) -> None:
    """An atmosphere that leaves out ``ref_altitude_px`` shows 0.0 in its spin."""
    model: Any = CreateSimulatedImageModel()
    assert _atmosphere_widget(model).atmosphere_ref_altitude_spin.value() == 0.0


def test_size_controls_stop_at_the_minimum_frame_size(qapp: QApplication) -> None:
    """The editor's size spins cannot go below the smallest frame a scene may state."""
    model: Any = CreateSimulatedImageModel()
    assert model._size_v_spin.minimum() == MIN_FRAME_SIZE_PX
    assert model._size_u_spin.minimum() == MIN_FRAME_SIZE_PX


def test_a_written_signal_fraction_keeps_the_camera_signal_scale(qapp: QApplication) -> None:
    """The signal-fraction spin shows the ratio the frame uses, so writing it changes nothing."""
    model: Any = CreateSimulatedImageModel()
    model._instrument_combo.setCurrentText('coiss_nac')
    model._detector_group.setChecked(True)
    untouched = resolve_render_settings(model.sim_params).detector
    spin = model._detector_value_spins['signal_full_scale_frac']
    model._on_detector_value('signal_full_scale_frac', spin.value())
    written = resolve_render_settings(model.sim_params).detector
    assert written.signal_full_scale_e == pytest.approx(untouched.signal_full_scale_e, rel=1e-6)


def test_renaming_a_body_shows_its_default_limb_roughness(qapp: QApplication) -> None:
    """A rename shows the new name's default roughness while the key is unset."""
    model = _loaded({**_FRAME_300_BY_400, 'bodies': [{'semi_a_px': 20.0, 'semi_b_px': 15.0}]})
    model._on_body_name(0, 'Mimas')
    assert _body_tab(model, 0).limb_roughness_spin.value() == pytest.approx(
        default_limb_roughness_rms('Mimas'), abs=1e-5
    )
    assert 'limb_roughness_rms' not in model.sim_params['bodies'][0]


def test_renaming_a_body_keeps_a_set_limb_roughness(qapp: QApplication) -> None:
    """A rename leaves the control alone once the scene sets the roughness."""
    body = {'semi_a_px': 20.0, 'semi_b_px': 15.0, 'limb_roughness_rms': 0.0}
    model = _loaded({**_FRAME_300_BY_400, 'bodies': [body]})
    model._on_body_name(0, 'Mimas')
    assert _body_tab(model, 0).limb_roughness_spin.value() == 0.0
