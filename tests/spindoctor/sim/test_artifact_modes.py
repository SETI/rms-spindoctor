"""The artifact-mode parameter types the registry builds for each mode.

Each mode's map is checked against one dataclass built from its parameters.  A
parameter whose key is a Python keyword reads that key from a map and writes it
back.  A parameter's type tells the sim editor which values a choice offers and
how many items a list holds.
"""

import pytest

from spindoctor.schema import SchemaError, parse
from spindoctor.sim.artifact_modes import ARTIFACT_MODES
from spindoctor.sim.artifact_modes.params import mode_scene_map


def _parse(mode_name: str, raw: object, *, source: str) -> object:
    """A mode's map parsed with the mode's parameter type."""
    return parse(ARTIFACT_MODES[mode_name].params_type, raw, source=source)


def test_a_keyword_parameter_reads_and_writes_its_own_key() -> None:
    """truncated_frame's 'from' key parses and comes back as 'from'."""
    values = _parse('truncated_frame', {'from': 'top', 'lines': 4}, source='scene')
    assert mode_scene_map(values) == {'lines': 4, 'from': 'top'}


def test_a_keyword_parameter_refuses_its_field_name() -> None:
    """The field name a keyword parameter takes in Python is not a key a map may write."""
    with pytest.raises(SchemaError, match=r"scene: unknown keys: \['from_'\]"):
        _parse('truncated_frame', {'from_': 'top'}, source='scene')


@pytest.mark.parametrize('rect', [[0, 0, 4], [0, 0, 4, 4, 4]], ids=['too-few', 'too-many'])
def test_a_list_parameter_of_the_wrong_length_fails(rect: list[int]) -> None:
    """A list of integers holds exactly its own number of items."""
    with pytest.raises(SchemaError, match=r'scene: rect: expected a list of exactly 4 items'):
        _parse('cutout_window', {'rect': rect}, source='scene')


def test_changing_a_scene_map_leaves_the_parsed_map_unchanged() -> None:
    """The map of a parsed mode is fresh, its lists included."""
    values = _parse('cutout_window', {'rect': [0, 1, 2, 3]}, source='scene')
    mode_scene_map(values)['rect'].clear()
    assert mode_scene_map(values) == {'rect': [0, 1, 2, 3]}


def test_a_string_choice_lists_its_values() -> None:
    """A Literal parameter offers its values in the registry's order."""
    param = ARTIFACT_MODES['truncated_frame'].param_map['from']
    assert param.choices == ('bottom', 'top')


def test_an_integer_choice_lists_its_values() -> None:
    """An integer choice offers its values in the registry's order."""
    param = ARTIFACT_MODES['alternating_lines'].param_map['period']
    assert param.choices == (2, 4)


def test_a_number_parameter_offers_no_choices() -> None:
    """A parameter that is not a choice offers no values."""
    assert ARTIFACT_MODES['truncated_frame'].param_map['fraction'].choices is None


def test_a_list_parameter_states_its_length() -> None:
    """A list of integers states how many items it holds."""
    assert ARTIFACT_MODES['cutout_window'].param_map['rect'].length == 4


def test_a_scalar_parameter_has_no_length() -> None:
    """A parameter that is not a list states no length."""
    assert ARTIFACT_MODES['cutout_window'].param_map['probability'].length is None
