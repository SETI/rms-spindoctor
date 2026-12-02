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
    from PyQt6.QtWidgets import QApplication, QMessageBox
except (ImportError, OSError) as exc:
    pytest.skip(
        f'PyQt6/QtWidgets not available: {exc}',
        allow_module_level=True,
    )


from spindoctor.sim.scene.idealized import MIN_FRAME_SIZE_PX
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


def _loaded(scene: dict[str, Any]) -> Any:
    """Return a fresh editor with ``scene`` loaded into it."""
    model: Any = CreateSimulatedImageModel()
    model._apply_params_dict(copy.deepcopy(scene))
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


def test_size_controls_stop_at_the_minimum_frame_size(qapp: QApplication) -> None:
    """The editor's size spins cannot go below the smallest frame a scene may state."""
    model: Any = CreateSimulatedImageModel()
    assert model._size_v_spin.minimum() == MIN_FRAME_SIZE_PX
    assert model._size_u_spin.minimum() == MIN_FRAME_SIZE_PX
