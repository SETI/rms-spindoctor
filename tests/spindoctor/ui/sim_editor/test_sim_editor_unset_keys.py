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
The final tests check the ``instrument_config`` panel, which shows the camera's value for
a key left out, and the declarations panel, which offers the paths the validator compares
and shows the warning of a repeated value until it is declared.

Qt runs headless (offscreen platform).
"""

import copy
import math
import os
import warnings
from typing import Any

import pytest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

try:
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QApplication, QMessageBox, QPushButton
except (ImportError, OSError) as exc:
    pytest.skip(
        f'PyQt6/QtWidgets not available: {exc}',
        allow_module_level=True,
    )


from tests.spindoctor.ui.sim_editor.sim_editor_waits import process_until

from spindoctor.sim.scene.idealized import MIN_FRAME_SIZE_PX
from spindoctor.sim.scene.truth_echo import declarable_truth_paths
from spindoctor.sim.scene.truth_sky import sky_counts_law
from spindoctor.sim.scene.validate import validate_sim_params
from spindoctor.ui.sim_editor import CreateSimulatedImageModel
from spindoctor.ui.sim_editor.body import body_ranges_km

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


def _loaded(scene: dict[str, Any]) -> Any:
    """Return a fresh editor with ``scene`` loaded into it."""
    model: Any = CreateSimulatedImageModel()
    model.apply_scene(copy.deepcopy(scene))
    return model


_FRAME_300_BY_400: dict[str, Any] = {'instrument': 'coiss_nac', 'size_v': 300, 'size_u': 400}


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


_RING_GEOMETRY: dict[str, Any] = {'opening_deg_obs': 90.0}


# The first body sits at the frame center with no range, so the renderer draws it at
# its default range of 1; the second sits apart from it.
_UNSET_RANGE_BODY: dict[str, Any] = {'semi_a_px': 10.0, 'semi_b_px': 10.0}
_APART_BODY: dict[str, Any] = {
    'semi_a_px': 10.0,
    'semi_b_px': 10.0,
    'center_v': 40.0,
    'center_u': 40.0,
}


def test_an_added_body_skips_a_bodys_range(qapp: QApplication) -> None:
    """A body added beside one whose range is 1 km takes the next whole range."""
    scene = {**_FRAME_300_BY_400, 'random_seed': 42, 'bodies': [{**_APART_BODY, 'range_km': 1.0}]}
    validate_sim_params(copy.deepcopy(scene), source='ranged scene')
    model = _loaded(scene)
    model.object_tabs.add_body()
    assert model.sim_params['bodies'][1]['range_km'] == 2.0


def test_an_unset_range_counts_toward_the_duplicate_warning(qapp: QApplication) -> None:
    """A body whose unset range resolves to another body's range raises the warning."""
    unset_scene = {**_FRAME_300_BY_400, 'random_seed': 42, 'bodies': [_UNSET_RANGE_BODY]}
    resolved = body_ranges_km(unset_scene)[0]
    scene = {
        **unset_scene,
        'bodies': [_UNSET_RANGE_BODY, {**_APART_BODY, 'range_km': resolved}],
    }
    validate_sim_params(copy.deepcopy(scene), source='duplicate range scene')
    assert _loaded(scene).object_tabs.warning_label.text() == 'Warning: duplicate body ranges'


def test_unresolved_ranges_do_not_raise_the_duplicate_warning(qapp: QApplication) -> None:
    """Two bodies without ranges in a refused scene are not duplicates of each other."""
    scene = {
        **_FRAME_300_BY_400,
        'random_seed': 42,
        'bodies': [_UNSET_RANGE_BODY, {**_APART_BODY}],
    }
    model = _loaded(scene)
    model.sim_params['size_u'] = MIN_FRAME_SIZE_PX - 1
    model.object_tabs.rebuild()
    assert model.object_tabs.warning_label.text() == ''


def test_a_new_plate_scale_reorders_the_body_tabs(qapp: QApplication) -> None:
    """The tabs stay nearest-first when an edit of the plate scale moves a body's range."""
    scene = {
        **_FRAME_300_BY_400,
        'random_seed': 42,
        'bodies': [_UNSET_RANGE_BODY, {**_APART_BODY, 'range_km': 1.5e6}],
    }
    model = _loaded(scene)
    tabs = model.object_tabs
    first = tabs.tab_widget.tabText(tabs.tab_index('body', 0))
    assert tabs.tab_index('body', 1) < tabs.tab_index('body', 0)
    row = model._general_panel.fov_row
    row.set_check.setChecked(True)
    row.editor.setValue(0.5)
    assert tabs.tab_widget.tabText(tabs.tab_index('body', 0)) == first
    assert tabs.tab_index('body', 0) < tabs.tab_index('body', 1)


def test_adding_a_ring_to_a_ring_system_without_features(qapp: QApplication) -> None:
    """A ring system that leaves out ``features`` takes the added ring as its first."""
    scene = {
        **_FRAME_300_BY_400,
        'random_seed': 42,
        'ring_system': {'geometry': _RING_GEOMETRY},
    }
    model = _loaded(scene)
    model.object_tabs.add_ring()
    assert len(model.sim_params['ring_system']['features']) == 1


def test_an_absent_expected_tier_shows_none(qapp: QApplication) -> None:
    """An expected block that leaves out the tier leaves its row unset."""
    model = _loaded({**_FRAME_300_BY_400, 'expected': {'status': 'success'}})
    row = model._expected_panel.controls.all_rows()['confidence_tier']
    assert row.is_set() is False


def test_size_controls_stop_at_the_minimum_frame_size(qapp: QApplication) -> None:
    """The editor's size rows cannot go below the smallest frame a scene may state."""
    model: Any = CreateSimulatedImageModel()
    rows = model._general_panel.controls.all_rows()
    assert rows['size_v'].editor.minimum() == MIN_FRAME_SIZE_PX
    assert rows['size_u'].editor.minimum() == MIN_FRAME_SIZE_PX


def test_a_galactic_latitude_loads_and_stays_in_the_scene(qapp: QApplication) -> None:
    """A scene that sets galactic_latitude_deg loads, shows it, and leaves a and b unset."""
    scene = {
        **_FRAME_300_BY_400,
        'random_seed': 42,
        'sky_counts': {'galactic_latitude_deg': 45.0},
    }
    model = _loaded(scene)
    rows = model._sky_counts_panel.controls.all_rows()
    assert rows['galactic_latitude_deg'].value() == 45.0
    assert model.sim_params == scene


def test_a_galactic_latitude_shows_its_law_in_the_unset_a_and_b(qapp: QApplication) -> None:
    """With a latitude set, the unset a and b controls show the law at that latitude."""
    model = _loaded(
        {**_FRAME_300_BY_400, 'random_seed': 42, 'sky_counts': {'galactic_latitude_deg': 45.0}}
    )
    rows = model._sky_counts_panel.controls.all_rows()
    a, b = sky_counts_law(45.0)
    assert rows['a']._shown_value() == pytest.approx(a, abs=0.01)
    assert rows['b']._shown_value() == pytest.approx(b, abs=0.01)


def test_a_scene_that_leaves_out_the_camera_projection_keeps_it_out(qapp: QApplication) -> None:
    """A scene without a camera projection shows its row unset and stays without the key."""
    model = _loaded({**_FRAME_300_BY_400, 'random_seed': 42})
    row = model._general_panel.controls.all_rows()['camera_projection']
    assert row.is_set() is False
    assert 'camera_projection' not in model.sim_params


def test_a_set_camera_projection_stays_set(qapp: QApplication) -> None:
    """A scene that sets the camera projection shows its value and keeps it."""
    scene = {**_FRAME_300_BY_400, 'random_seed': 42, 'camera_projection': 'orthographic'}
    model = _loaded(scene)
    row = model._general_panel.controls.all_rows()['camera_projection']
    assert row.is_set() is True
    assert row.value() == 'orthographic'
    assert model.sim_params == scene


def test_the_camera_projection_row_offers_the_three_settings(qapp: QApplication) -> None:
    """The row's choices are the three settings of the scene key."""
    model = _loaded({**_FRAME_300_BY_400, 'random_seed': 42})
    editor = model._general_panel.controls.all_rows()['camera_projection'].editor
    offered = [editor.itemText(index) for index in range(editor.count())]
    assert offered == ['auto', 'perspective', 'orthographic']


def test_choosing_a_camera_projection_writes_it(qapp: QApplication) -> None:
    """Setting the row and choosing perspective writes the key into the scene."""
    model = _loaded({**_FRAME_300_BY_400, 'random_seed': 42})
    row = model._general_panel.controls.all_rows()['camera_projection']
    row.set_check.setChecked(True)
    row.editor.setCurrentText('perspective')
    assert model.sim_params['camera_projection'] == 'perspective'


_COISS_FRAME = {'instrument': 'coiss_nac', 'size_v': 64, 'size_u': 64, 'random_seed': 1}


def _config_rows(model: CreateSimulatedImageModel) -> dict[str, Any]:
    """The rows of the ``instrument_config`` panel, keyed by their path in the block."""
    return model._instrument_config_panel.controls.all_rows()


def test_an_unset_instrument_config_key_shows_the_cameras_value(qapp: QApplication) -> None:
    """A key left out of ``instrument_config`` shows the camera's own PSF sigma."""
    model = _loaded(dict(_COISS_FRAME))
    assert _config_rows(model)['star_psf_sigma'].editor.value() == pytest.approx(0.54)


def test_an_unset_instrument_config_key_stays_out_of_the_scene(qapp: QApplication) -> None:
    """Showing the camera's value leaves the scene as it was."""
    model = _loaded(dict(_COISS_FRAME))
    assert 'instrument_config' not in model.sim_params


def test_checking_an_instrument_config_row_writes_the_cameras_value(qapp: QApplication) -> None:
    """Checking a row sets the key to the camera's value, inside an ``instrument_config`` block."""
    model = _loaded(dict(_COISS_FRAME))
    _config_rows(model)['star_psf_sigma'].set_check.setChecked(True)
    assert model.sim_params['instrument_config'] == {'star_psf_sigma': pytest.approx(0.54)}


def test_an_instrument_config_row_has_the_range_of_the_typed_overlay(qapp: QApplication) -> None:
    """The fraction of the offset window is limited to the overlay's range: above 0, at most 1."""
    control = _config_rows(_loaded(dict(_COISS_FRAME)))['one_star_ellipse_fraction'].control
    assert (control.minimum, control.maximum) == (0.0001, 1.0)


def test_a_loaded_instrument_config_value_stays_as_loaded(qapp: QApplication) -> None:
    """A value that validation refuses stays set, and the panel shows the refusal."""
    scene = {**_COISS_FRAME, 'instrument_config': {'noise': {'read_noise_dn': 3.0}}}
    model = _loaded(scene)
    assert model.sim_params['instrument_config'] == {'noise': {'read_noise_dn': 3.0}}


def test_a_refused_instrument_config_value_shows_its_refusal(qapp: QApplication) -> None:
    """Setting a noise value that the camera never reads is refused with the validator's reason."""
    scene = {**_COISS_FRAME, 'instrument_config': {'noise': {'read_noise_dn': 3.0}}}
    model = _loaded(scene)
    assert 'is never read' in model._instrument_config_panel.refusal.text()


def test_the_star_limit_noise_rows_say_why_the_camera_ignores_them(qapp: QApplication) -> None:
    """A camera with star photometry grays out the noise values of its star limit."""
    model = _loaded(dict(_COISS_FRAME))
    row = _config_rows(model)['noise.read_noise_dn']
    assert 'star_photometry' in row.label.toolTip()


def test_a_loaded_nan_marker_stays_as_written(qapp: QApplication) -> None:
    """A marker value written as NaN text stays as written."""
    scene = {**_COISS_FRAME, 'instrument_config': {'noise': {'marker_value': 'NaN'}}}
    model = _loaded(scene)
    assert model.sim_params['instrument_config'] == {'noise': {'marker_value': 'NaN'}}


def test_a_nan_marker_row_shows_nan(qapp: QApplication) -> None:
    """The marker row shows a NaN marker as the text NaN."""
    scene = {**_COISS_FRAME, 'instrument_config': {'noise': {'marker_value': 'NaN'}}}
    editor = _config_rows(_loaded(scene))['noise.marker_value'].editor
    assert editor.text() == 'NaN'


def test_a_loaded_margin_table_fills_the_table_not_the_pair(qapp: QApplication) -> None:
    """A table of margins by image height loads into the list, and the pair row stays unset."""
    scene = {**_COISS_FRAME, 'instrument_config': {'extfov_margin_vu': {64: [10, 12]}}}
    model = _loaded(scene)
    assert _config_rows(model)['extfov_margin_vu'].is_set() is False
    assert model.sim_params['instrument_config'] == {'extfov_margin_vu': {64: [10, 12]}}


def test_setting_the_margin_pair_empties_the_table(qapp: QApplication) -> None:
    """The margin is one pair or a table, so setting the pair removes the table entries."""
    scene = {**_COISS_FRAME, 'instrument_config': {'extfov_margin_vu': {64: [10, 12]}}}
    model = _loaded(scene)
    _config_rows(model)['extfov_margin_vu'].set_check.setChecked(True)
    assert isinstance(model.sim_params['instrument_config']['extfov_margin_vu'], list)


def _config_lists(model: CreateSimulatedImageModel) -> dict[str, Any]:
    """The keyed lists of the ``instrument_config`` panel, by key."""
    return model._instrument_config_panel.controls.lists


def _types(value: Any) -> Any:
    """The scene value with each number replaced by its type name, to compare types."""
    if isinstance(value, dict):
        return {key: _types(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_types(item) for item in value]
    return type(value).__name__


def test_an_added_psf_window_is_integers(qapp: QApplication) -> None:
    """A new PSF window holds whole numbers, which the schema requires."""
    model = _loaded(dict(_COISS_FRAME))
    _config_lists(model)['star_psf_sizes'].add_button.click()
    sizes = model.sim_params['instrument_config']['star_psf_sizes']
    assert _types(sizes)[0] == ['int', 'int']


def test_a_scene_with_an_added_psf_window_validates(qapp: QApplication) -> None:
    """A scene that the editor writes after a PSF window is added passes validation."""
    model = _loaded(dict(_COISS_FRAME))
    _config_lists(model)['star_psf_sizes'].add_button.click()
    validate_sim_params(copy.deepcopy(model.sim_params))


def test_an_added_margin_entry_is_integers(qapp: QApplication) -> None:
    """A new entry of the margin table holds whole numbers."""
    scene = {**_COISS_FRAME, 'instrument_config': {'extfov_margin_vu': {64: [10, 12]}}}
    model = _loaded(scene)
    _config_lists(model)['extfov_margin_vu'].add_button.click()
    margins = model.sim_params['instrument_config']['extfov_margin_vu']
    assert _types(margins)[1] == ['int', 'int']


def test_a_scene_with_an_added_margin_entry_validates(qapp: QApplication) -> None:
    """A scene that the editor writes after a margin entry is added passes validation."""
    scene = {**_COISS_FRAME, 'instrument_config': {'extfov_margin_vu': {64: [10, 12]}}}
    model = _loaded(scene)
    _config_lists(model)['extfov_margin_vu'].add_button.click()
    validate_sim_params(copy.deepcopy(model.sim_params))


def test_a_negative_magnitude_bin_is_kept_by_the_panel(qapp: QApplication) -> None:
    """The brightest stars have negative magnitudes, so a negative PSF bin key is kept."""
    sizes = {-1: [5, 5], 0: [3, 3]}
    scene = {**_COISS_FRAME, 'instrument_config': {'star_psf_sizes': sizes}}
    panel = CreateSimulatedImageModel()._instrument_config_panel
    panel.load(scene)
    written: dict[str, Any] = {}
    panel.save(written)
    assert written['instrument_config']['star_psf_sizes'] == sizes


def test_a_published_margin_pair_is_written_as_a_list(qapp: QApplication) -> None:
    """A camera with one published margin shows it as a list, so checking its row validates."""
    model = _loaded({'instrument': 'generic', 'size_v': 64, 'size_u': 64, 'random_seed': 1})
    _config_rows(model)['extfov_margin_vu'].set_check.setChecked(True)
    margin = model.sim_params['instrument_config']['extfov_margin_vu']
    assert isinstance(margin, list)


def test_a_scene_with_a_checked_published_margin_validates(qapp: QApplication) -> None:
    """The scene written after checking the margin row of the generic camera is accepted."""
    model = _loaded({'instrument': 'generic', 'size_v': 64, 'size_u': 64, 'random_seed': 1})
    _config_rows(model)['extfov_margin_vu'].set_check.setChecked(True)
    validate_sim_params(copy.deepcopy(model.sim_params))


def test_a_merged_block_refusal_shows_in_the_panel(qapp: QApplication) -> None:
    """A value that breaks a camera rule only in the merged block is shown by the panel."""
    scene = {
        'instrument': 'generic',
        'size_v': 64,
        'size_u': 64,
        'random_seed': 1,
        'instrument_config': {'source_image_filter': {'lo_sigma_px': 0.5}},
    }
    model = _loaded(scene)
    assert 'lo_sigma_px' in model._instrument_config_panel.refusal.text()


def test_a_merged_block_refusal_marks_its_row(qapp: QApplication) -> None:
    """The row of a value that breaks a camera rule in the merged block is marked refused."""
    scene = {
        'instrument': 'generic',
        'size_v': 64,
        'size_u': 64,
        'random_seed': 1,
        'instrument_config': {'source_image_filter': {'lo_sigma_px': 0.5}},
    }
    model = _loaded(scene)
    row = _config_rows(model)['source_image_filter.lo_sigma_px']
    assert row.label.toolTip().startswith('The scene is refused.')


def test_typing_a_key_whose_prefix_is_taken_keeps_every_digit(qapp: QApplication) -> None:
    """Typing 1024 over a key beside the key 1 is checked when typed, not at the digit 1."""
    sizes = {1: [3, 3], 2: [3, 3]}
    scene = {**_COISS_FRAME, 'instrument_config': {'star_psf_sizes': sizes}}
    model = _loaded(scene)
    spin = _config_lists(model)['star_psf_sizes']._key_editors[1]._spin
    spin.lineEdit().selectAll()
    QTest.keyClicks(spin, '1024')  # type: ignore[call-arg, arg-type]
    spin.interpretText()
    assert sorted(model.sim_params['instrument_config']['star_psf_sizes']) == [1, 1024]


def test_a_finite_marker_changes_to_nan_by_typing(qapp: QApplication) -> None:
    """Typing ``nan`` into a finite marker makes it NaN."""
    scene = {**_COISS_FRAME, 'instrument_config': {'noise': {'marker_value': 0.0}}}
    model = _loaded(scene)
    editor = _config_rows(model)['noise.marker_value'].editor
    editor.lineEdit().selectAll()
    QTest.keyClicks(editor, 'nan')  # type: ignore[call-arg, arg-type]
    editor.interpretText()
    assert math.isnan(model.sim_params['instrument_config']['noise']['marker_value'])


def test_a_marker_below_the_range_does_not_show_as_nan(qapp: QApplication) -> None:
    """A finite marker below the control's range shows a number, never ``NaN``."""
    scene = {**_COISS_FRAME, 'instrument_config': {'noise': {'marker_value': -1e20}}}
    editor = _config_rows(_loaded(scene))['noise.marker_value'].editor
    assert editor.text() != 'NaN'


def test_return_on_a_marker_below_the_range_keeps_it(qapp: QApplication) -> None:
    """Pressing Return on a marker below the control's range, without typing, keeps it."""
    scene = {**_COISS_FRAME, 'instrument_config': {'noise': {'marker_value': -1e20}}}
    model = _loaded(scene)
    editor = _config_rows(model)['noise.marker_value'].editor
    QTest.keyClick(editor, Qt.Key.Key_Return)  # type: ignore[call-overload]
    assert model.sim_params['instrument_config'] == {'noise': {'marker_value': -1e20}}


def test_a_checked_margin_pair_awaiting_input_keeps_the_table(qapp: QApplication) -> None:
    """In a refused scene, checking the margin pair keeps the table until the pair is typed."""
    config = {'extfov_margin_vu': {64: [10, 12]}, 'source_image_filter': {'lo_sigma_px': 0.5}}
    model = _loaded({**_COISS_FRAME, 'instrument_config': config})
    _config_rows(model)['extfov_margin_vu'].set_check.setChecked(True)
    margins = model.sim_params['instrument_config']['extfov_margin_vu']
    assert margins == {64: [10, 12]}


def test_a_refused_scene_hides_the_earlier_cameras_table(qapp: QApplication) -> None:
    """Switching to a camera that refuses the scene stops showing the earlier camera's table."""
    config = {'noise': {'read_noise_dn': 3.0}}
    model = _loaded(
        {
            'instrument': 'generic',
            'size_v': 64,
            'size_u': 64,
            'random_seed': 1,
            'instrument_config': config,
        }
    )
    model._general_panel.controls.all_rows()['instrument'].editor.setCurrentText('coiss_nac')
    process_until(lambda: bool(model._instrument_config_panel.refusal.text()))
    assert _config_lists(model)['star_psf_sizes'].inherited_label.isHidden()


def test_adding_an_entry_right_after_a_camera_switch_copies_the_new_table(
    qapp: QApplication,
) -> None:
    """An entry added before the panel's deferred refresh copies the new camera's table."""
    model = _loaded({'instrument': 'generic', 'size_v': 64, 'size_u': 64, 'random_seed': 1})
    model._general_panel.controls.all_rows()['instrument'].editor.setCurrentText('coiss_nac')
    _config_lists(model)['star_psf_sizes'].add_button.click()
    assert 7 in model.sim_params['instrument_config']['star_psf_sizes']


# A scene whose published read noise repeats its planted read noise: the generic camera's
# star limit reads the published value, so the validator compares the pair.
_ECHO_SCENE: dict[str, Any] = {
    'instrument': 'generic',
    'size_v': 64,
    'size_u': 64,
    'random_seed': 1,
    'noise': {'read_noise_dn': 5.0},
    'instrument_config': {'noise': {'read_noise_dn': 5.0}},
}


# The scenes of these tests repeat a planted value on purpose, which the validator warns of.
_ECHO_WARNING = pytest.mark.filterwarnings(
    'ignore::spindoctor.sim.scene.truth_echo.SimSceneTruthEchoWarning'
)


def _validated(scene: dict[str, Any]) -> list[str]:
    """The truth-echo warnings that validating ``scene`` raises."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        validate_sim_params(scene)
    return [str(item.message) for item in caught]


def test_the_declaration_list_offers_the_paths_the_validator_compares(qapp: QApplication) -> None:
    """The list of paths to declare is the validator's list of compared truth paths."""
    panel = _loaded(dict(_COISS_FRAME))._declarations_panel
    offered = [panel.candidates.itemText(i) for i in range(panel.candidates.count())]
    assert offered == declarable_truth_paths()


@_ECHO_WARNING
def test_a_repeated_published_value_shows_the_validators_warning(qapp: QApplication) -> None:
    """An undeclared pair shows the warning that validating the scene raises."""
    model = _loaded(_ECHO_SCENE)
    shown = [text.partition(': ')[2] for text in model._declarations_panel.warnings]
    assert shown == [text.partition(': ')[2] for text in _validated(_ECHO_SCENE)]


@_ECHO_WARNING
def test_declaring_a_pair_writes_the_path_and_ends_its_warning(qapp: QApplication) -> None:
    """The Declare button lists the truth path in the scene, and the warning goes."""
    model = _loaded(_ECHO_SCENE)
    panel = model._declarations_panel
    button = panel._group.findChild(QPushButton, 'declare_noise.read_noise_dn')
    assert button is not None
    button.click()
    assert model.sim_params['published_equals_truth'] == ['noise.read_noise_dn']
    assert panel.warnings == []


@_ECHO_WARNING
def test_a_declared_path_is_not_offered_again(qapp: QApplication) -> None:
    """After a path is declared, the list of paths to declare leaves it out."""
    model = _loaded(_ECHO_SCENE)
    panel = model._declarations_panel
    panel.add('noise.read_noise_dn')
    offered = [panel.candidates.itemText(i) for i in range(panel.candidates.count())]
    assert 'noise.read_noise_dn' not in offered


@_ECHO_WARNING
def test_the_add_button_declares_the_chosen_path(qapp: QApplication) -> None:
    """The add button declares the path chosen in the list."""
    model = _loaded(_ECHO_SCENE)
    panel = model._declarations_panel
    panel.candidates.setCurrentText('noise.read_noise_dn')
    panel.add_button.click()
    assert model.sim_params['published_equals_truth'] == ['noise.read_noise_dn']


def test_declaring_a_pair_that_differs_shows_the_refusal(qapp: QApplication) -> None:
    """A path whose published value differs is marked stale, with the validator's refusal shown."""
    scene = {**_ECHO_SCENE, 'noise': {'read_noise_dn': 7.0}}
    model = _loaded(scene)
    model._declarations_panel.add('noise.read_noise_dn')
    model.display.update_image()
    assert model._declarations_panel.stale_paths == ['noise.read_noise_dn']


# A Cassini NAC frame as tall as the entry of its published margin table that is 50 and 140.
_COISS_FRAME_1024 = {'instrument': 'coiss_nac', 'size_v': 1024, 'size_u': 64, 'random_seed': 1}

# The published PSF windows of the Cassini NAC, by upper magnitude of each bin.
_COISS_PSF_SIZES = {7: [15, 15], 8: [13, 13], 9: [11, 11], 100: [9, 9]}


def _shown_lines(entries: Any) -> list[str]:
    """The lines of the camera's table that a keyed list shows above its entries."""
    return str(entries.inherited_label.text()).splitlines()


def test_the_published_psf_windows_show_above_the_list(qapp: QApplication) -> None:
    """A scene that leaves out its PSF windows shows the camera's windows, one per line."""
    model = _loaded(dict(_COISS_FRAME))
    shown = _shown_lines(_config_lists(model)['star_psf_sizes'])
    assert shown == ['7: [15, 15]', '8: [13, 13]', '9: [11, 11]', '100: [9, 9]']


def test_the_published_margin_table_shows_above_the_list(qapp: QApplication) -> None:
    """A scene that leaves out its margin shows the camera's table by image height."""
    model = _loaded(dict(_COISS_FRAME_1024))
    shown = _shown_lines(_config_lists(model)['extfov_margin_vu'])
    assert shown == ['256: [13, 25]', '512: [25, 50]', '1024: [50, 140]']


def test_showing_the_published_tables_leaves_the_scene_alone(qapp: QApplication) -> None:
    """The tables shown from the camera are not written until the operator edits one."""
    model = _loaded(dict(_COISS_FRAME_1024))
    assert 'instrument_config' not in model.sim_params


def test_adding_a_psf_window_keeps_the_published_windows(qapp: QApplication) -> None:
    """The first edit of a shown table writes the shown entries with the edit."""
    model = _loaded(dict(_COISS_FRAME))
    _config_lists(model)['star_psf_sizes'].add_button.click()
    sizes = model.sim_params['instrument_config']['star_psf_sizes']
    assert sizes == {**_COISS_PSF_SIZES, 0: [1, 1]}


def test_removing_a_copied_psf_window_writes_the_rest(qapp: QApplication) -> None:
    """After the camera's table is copied into the scene, an entry of it can be removed."""
    model = _loaded(dict(_COISS_FRAME))
    sizes = _config_lists(model)['star_psf_sizes']
    sizes.add_button.click()
    sizes.remove_buttons[0].click()
    written = model.sim_params['instrument_config']['star_psf_sizes']
    assert written == {8: [13, 13], 9: [11, 11], 100: [9, 9], 0: [1, 1]}


def test_the_margin_pair_starts_at_the_margin_of_the_frame_height(qapp: QApplication) -> None:
    """Checking the margin pair writes the camera's margin for the scene's frame height."""
    model = _loaded(dict(_COISS_FRAME_1024))
    _config_rows(model)['extfov_margin_vu'].set_check.setChecked(True)
    assert model.sim_params['instrument_config']['extfov_margin_vu'] == [50, 140]


def test_the_margin_pair_follows_a_new_frame_height(qapp: QApplication) -> None:
    """The pair taken from the table is the one for the height the scene has when checked."""
    model = _loaded({**_COISS_FRAME_1024, 'size_v': 512})
    _config_rows(model)['extfov_margin_vu'].set_check.setChecked(True)
    assert model.sim_params['instrument_config']['extfov_margin_vu'] == [25, 50]


def test_a_loaded_psf_table_hides_the_published_one(qapp: QApplication) -> None:
    """A scene that sets its own PSF windows shows those, not the camera's."""
    scene = {**_COISS_FRAME, 'instrument_config': {'star_psf_sizes': {5: [3, 3]}}}
    model = _loaded(scene)
    assert _config_lists(model)['star_psf_sizes'].entries() == {5: [3, 3]}


def test_a_loaded_psf_table_shows_no_published_lines(qapp: QApplication) -> None:
    """The lines of the camera's table are empty while the scene sets its own table."""
    scene = {**_COISS_FRAME, 'instrument_config': {'star_psf_sizes': {5: [3, 3]}}}
    model = _loaded(scene)
    assert _shown_lines(_config_lists(model)['star_psf_sizes']) == []
