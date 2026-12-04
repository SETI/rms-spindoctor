"""The sim editor's star panel reaches every star key, writes only what the operator sets,
and shows the renderer's values.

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

from spindoctor.sim.scene.truth import DEFAULT_COMPANION_DELTA_MAG
from spindoctor.sim.scene.validate import validate_sim_params
from spindoctor.ui.sim_editor import CreateSimulatedImageModel

# A frame 100 lines by 140 samples.
_FRAME: dict[str, Any] = {'instrument': 'generic', 'size_v': 100, 'size_u': 140, 'random_seed': 1}
# A star that sets a key of every block the panel edits.
_FULL_STAR: dict[str, Any] = {
    'name': 'Vega',
    'v': 30.0,
    'vmag': 2.5,
    'psf_size': [7, 9],
    'navigable': False,
    'catalog_error_u': 0.5,
    'companion': {'sep_px': 3.0},
}


@pytest.fixture
def model(qapp: QApplication) -> Any:
    """A freshly constructed simulated-image editor model."""
    return CreateSimulatedImageModel()


def _loaded(model: Any, *stars: dict[str, Any]) -> Any:
    """Load a scene with ``stars`` and return the first star's panel."""
    model.apply_scene({**_FRAME, 'stars': [copy.deepcopy(star) for star in stars]})
    return model.object_tabs.star_panels[0]


def test_the_star_panel_has_no_exceptions(model: Any) -> None:
    """Every key of a star has a generated control."""
    panel = _loaded(model, _FULL_STAR)
    assert panel.controls.exceptions == ()


def test_a_loaded_star_saves_unchanged(model: Any) -> None:
    """Loading a star and saving its panel writes it back as loaded."""
    panel = _loaded(model, _FULL_STAR)
    panel.save(model.sim_params)
    assert model.sim_params['stars'][0] == _FULL_STAR


def test_an_added_star_sets_only_its_name(model: Any) -> None:
    """A star added with the add button sets its name alone."""
    model.apply_scene(dict(_FRAME))
    model.object_tabs.add_star()
    assert model.sim_params['stars'] == [{'name': 'Star1'}]


@pytest.mark.parametrize(
    ('path', 'expected'),
    [('name', 'SIM-1'), ('u', 70.0), ('psf_size', [11, 11])],
)
def test_an_unset_star_row_shows_the_renderers_value(model: Any, path: str, expected: Any) -> None:
    """An unset star row shows the value used by the renderer."""
    panel = _loaded(model, {})
    assert panel.rows()[path]._shown_value() == expected


def test_an_unset_companion_row_shows_the_declared_default(model: Any) -> None:
    """The companion's unset magnitude difference shows its declared default."""
    panel = _loaded(model, {})
    row = panel.rows()['companion.delta_mag']
    assert row.editor.value() == pytest.approx(DEFAULT_COMPANION_DELTA_MAG)


def test_a_companion_row_writes_its_nested_key(model: Any) -> None:
    """Setting a companion row writes the companion block with that key."""
    panel = _loaded(model, {})
    row = panel.rows()['companion.sep_px']
    row.set_check.setChecked(True)
    row.editor.setValue(4.0)
    assert model.sim_params['stars'][0] == {'companion': {'sep_px': 4.0}}


def test_setting_every_star_row_validates(model: Any) -> None:
    """Checking every row of the star panel gives a scene that validation accepts."""
    panel = _loaded(model, {})
    for row in panel.rows().values():
        row.set_check.setChecked(True)
    validate_sim_params(copy.deepcopy(model.sim_params))


def test_a_refused_star_shows_the_refusal_in_its_panel(model: Any) -> None:
    """A star that validation refuses shows the reason in its own panel."""
    panel = _loaded(model, {'psf_size': [0, 5]})
    model.display.update_image()
    assert 'psf_size' in panel.refusal.text()


def test_a_star_rename_retitles_the_tab(model: Any) -> None:
    """A finished rename shows the new name on the star's tab."""
    panel = _loaded(model, _FULL_STAR)
    row = panel.rows()['name']
    row.editor.setText('Altair')
    row.editor.editingFinished.emit()
    assert model.object_tabs.tab_widget.tabText(model.object_tabs.tab_index('star', 0)) == 'Altair'


def test_a_star_drag_shows_the_moved_position(model: Any) -> None:
    """Dragging a star moves it, and its panel shows the new position."""
    _loaded(model, _FULL_STAR)
    model.display.selected_model_key = ('star', 0)
    model.display.last_drag_img_vu = (10.0, 10.0)
    model.display.move_selected_by(13.0, 10.0)
    assert model.object_tabs.star_panels[0].rows()['v'].editor.value() == pytest.approx(33.0)
