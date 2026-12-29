"""The artifact-mode activation keys, validated per range, and each mode's parameter type.

Every artifact mode carries exactly one activation key, and the key names the
quantity it holds: ``expected_events`` (a Poisson expected event count per
frame), ``expected_events_per_sec`` (a Poisson expected event count per second,
on ``bright_dark_pairs`` and ``radiation_transients``), ``probability`` (a
per-frame activation probability), or ``pixel_fraction`` (the hot-pixel spatial
density).
``dead_pixels`` and ``dead_columns`` take a fixed ``count`` in place of
``expected_events``, never both set, and every mode is a no-op when its
activation key is 0, or its ``count`` where given is 0.

The registry also builds one parameter type per mode, and each mode's map is checked
against it.  A parameter whose key is a Python keyword (``from``) is read and written
under that key, and its Python field name is refused as a key.  A parameter's type
tells the sim editor which values a choice offers and how many items a list holds.
"""

from typing import Any

import numpy as np
import pytest
from tests.spindoctor.sim.scenes import frame_scene, settings_for, typed_scene

from spindoctor.schema import SchemaError, parse
from spindoctor.sim.artifact_modes import ARTIFACT_MODES
from spindoctor.sim.artifact_modes.params import (
    ACTIVATION_KEYS,
    EXPECTED_EVENTS,
    EXPECTED_EVENTS_PER_SEC,
    PIXEL_FRACTION,
    PROBABILITY,
    mode_scene_map,
)
from spindoctor.sim.render.driver import render_scene
from spindoctor.sim.render.stages import RenderGrid, SimFrame
from spindoctor.sim.render.telemetry.stage import apply_telemetry
from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.validate import validate_sim_params
from spindoctor.support.types import NDArrayFloatType

# The modes whose activation key is a Poisson expected event count per frame: the
# line, block, garble, spike, and dead-pixel losses.
_COUNT_MODES = frozenset(
    {
        'missing_lines',
        'partial_lines',
        'missing_blocks',
        'line_garble',
        'pixel_spikes',
        'dead_pixels',
        'dead_columns',
    }
)
# The modes whose activation key is a Poisson expected event count per second.
_RATE_MODES = frozenset({'bright_dark_pairs', 'radiation_transients'})
_POISSON_MODES = sorted(_COUNT_MODES | _RATE_MODES)
_DENSITY_MODES = frozenset({'hot_pixels'})
_PROBABILITY_MODES = sorted(set(ARTIFACT_MODES) - _COUNT_MODES - _RATE_MODES - _DENSITY_MODES)
_UNIT_INTERVAL_MODES = sorted(set(_PROBABILITY_MODES) | _DENSITY_MODES)
_DEAD_MODES = ('dead_pixels', 'dead_columns')


def _scene(artifacts: dict[str, Any], instrument: str = 'generic') -> dict[str, Any]:
    """A minimal valid scene carrying an artifacts block."""
    return frame_scene(instrument=instrument, scene_name='probe', artifacts=artifacts)


def _scene_for(mode_name: str, artifacts: dict[str, Any]) -> dict[str, Any]:
    """A generic scene with a detector model that the mode renders under."""
    scene = _scene(artifacts)
    scene['detector'] = {'detector_model': min(ARTIFACT_MODES[mode_name].detector_models)}
    if mode_name == 'reseau_scars':
        # A generic scene does not set a positions table; the mode needs a shipped one.
        values = {**artifacts[mode_name], 'positions': 'vgiss_1_nac'}
        scene['artifacts'] = {**artifacts, mode_name: values}
    return scene


def _expected_key(mode_name: str) -> str:
    """The activation key the mode's mechanic calls for."""
    if mode_name in _COUNT_MODES:
        return EXPECTED_EVENTS
    if mode_name in _RATE_MODES:
        return EXPECTED_EVENTS_PER_SEC
    if mode_name in _DENSITY_MODES:
        return PIXEL_FRACTION
    return PROBABILITY


# --- registry --------------------------------------------------------------


@pytest.mark.parametrize('mode_name', sorted(ARTIFACT_MODES))
def test_each_mode_activation_key_names_its_mechanic(mode_name: str) -> None:
    """Each mode's activation key names the quantity its mechanic reads.

    A per-frame count mode takes expected_events, a rate mode (bright_dark_pairs
    and radiation_transients, whose counts scale with time) expected_events_per_sec,
    hot_pixels pixel_fraction, and the rest probability.
    """
    assert ARTIFACT_MODES[mode_name].activation == _expected_key(mode_name)


@pytest.mark.parametrize('mode_name', sorted(ARTIFACT_MODES))
def test_each_mode_leads_with_its_activation_key_at_zero(mode_name: str) -> None:
    """The activation key is the mode's first parameter and defaults to 0 (off)."""
    mode = ARTIFACT_MODES[mode_name]
    first = mode.params[0]
    assert (first.name, first.default) == (mode.activation, 0.0)


@pytest.mark.parametrize('mode_name', sorted(ARTIFACT_MODES))
def test_each_mode_carries_exactly_one_activation_key(mode_name: str) -> None:
    """No mode carries two of the activation keys."""
    names = {param.name for param in ARTIFACT_MODES[mode_name].params}
    assert names & set(ACTIVATION_KEYS) == {ARTIFACT_MODES[mode_name].activation}


def test_radiation_transients_semantics_state_its_scaling() -> None:
    """radiation_transients reads as a rate per second times the factor and the times."""
    semantics = ARTIFACT_MODES['radiation_transients'].activation_semantics
    words = ('per second', 'environment_factor', 'integration time + readout_dwell_sec')
    assert [word for word in words if word not in semantics] == []


# --- validation: ranges ----------------------------------------------------------


@pytest.mark.parametrize('mode_name', _UNIT_INTERVAL_MODES)
def test_probability_and_pixel_fraction_above_one_are_refused(mode_name: str) -> None:
    """A probability or pixel fraction above 1 fails validation."""
    key = _expected_key(mode_name)
    with pytest.raises(
        SimSceneValidationError,
        match=rf'artifacts\.{mode_name}\.{key}: expected a number in \[0, 1\], got 1\.5',
    ):
        validate_sim_params(_scene_for(mode_name, {mode_name: {key: 1.5}}))


@pytest.mark.parametrize('mode_name', _UNIT_INTERVAL_MODES)
def test_probability_and_pixel_fraction_of_one_validate(mode_name: str) -> None:
    """The closed upper bound 1 is a valid probability or pixel fraction."""
    validate_sim_params(_scene_for(mode_name, {mode_name: {_expected_key(mode_name): 1.0}}))


@pytest.mark.parametrize('mode_name', _POISSON_MODES)
def test_expected_events_above_one_validate(mode_name: str) -> None:
    """An expected event count is unbounded above (many lines may be lost)."""
    validate_sim_params(_scene({mode_name: {_expected_key(mode_name): 25.0}}))


@pytest.mark.parametrize('mode_name', _POISSON_MODES)
def test_negative_expected_events_are_refused(mode_name: str) -> None:
    """A negative expected event count fails validation."""
    key = _expected_key(mode_name)
    with pytest.raises(
        SimSceneValidationError,
        match=rf'artifacts\.{mode_name}\.{key}: expected a non-negative number, got -1\.0',
    ):
        validate_sim_params(_scene({mode_name: {key: -1.0}}))


def test_rate_mode_refuses_the_per_frame_key() -> None:
    """bright_dark_pairs takes expected_events_per_sec; expected_events is unknown on it."""
    with pytest.raises(SimSceneValidationError, match=r"unknown keys: \['expected_events'\]"):
        validate_sim_params(_scene({'bright_dark_pairs': {EXPECTED_EVENTS: 5.0}}))


# --- dead_pixels / dead_columns: count or expected_events ------------------------


@pytest.mark.parametrize('mode_name', _DEAD_MODES)
def test_count_and_expected_events_together_are_refused(mode_name: str) -> None:
    """A dead-pixel or dead-column map may set count or expected_events, never both."""
    with pytest.raises(SimSceneValidationError, match='mutually exclusive'):
        validate_sim_params(_scene({mode_name: {'count': 10, 'expected_events': 0.0}}))


@pytest.mark.parametrize('mode_name', _DEAD_MODES)
@pytest.mark.parametrize('key', ['count', 'expected_events'])
def test_count_or_expected_events_alone_validates(mode_name: str, key: str) -> None:
    """Either activation quantity alone is a valid dead-pixel or dead-column map."""
    validate_sim_params(_scene({mode_name: {key: 3}}))


def _render_dead(mode_name: str, config: dict[str, Any]) -> tuple[NDArrayFloatType, dict[str, Any]]:
    """Render one dead-pixel or dead-column map on a flat 64 x 64 frame."""
    params = {'instrument': 'coiss_nac', 'random_seed': 7, 'artifacts': {mode_name: config}}
    frame = SimFrame(
        signal=np.full((64, 64), 50.0, dtype=np.float64),
        point_e=np.zeros((64, 64), dtype=np.float64),
        settings=settings_for(params),
        scene=typed_scene(params),
        grid=RenderGrid((64, 64)),
        truth={},
    )
    validate_sim_params(_scene({mode_name: config}, instrument='coiss_nac'))
    apply_telemetry(frame)
    record: dict[str, Any] = frame.truth['artifacts'][mode_name]
    return frame.signal, record


@pytest.mark.parametrize('mode_name', _DEAD_MODES)
@pytest.mark.parametrize('key', ['count', 'expected_events'])
def test_dead_modes_are_a_no_op_at_zero(mode_name: str, key: str) -> None:
    """A zero count and a zero expected count both leave the frame untouched."""
    signal, _record = _render_dead(mode_name, {key: 0})
    assert np.all(signal == 50.0)


def test_dead_pixels_count_plants_exactly_that_many() -> None:
    """A fixed count plants exactly that many dead pixels."""
    signal, record = _render_dead('dead_pixels', {'count': 10})
    assert len(record['pixels']) == 10
    assert int(np.count_nonzero(signal == 0.0)) == 10


def test_dead_pixels_expected_events_plants_its_pixels() -> None:
    """A large expected_events plants dead pixels, each one dark in the frame."""
    signal, record = _render_dead('dead_pixels', {'expected_events': 20.0})
    planted = {(v, u) for v, u in record['pixels']}
    dark = {(int(v), int(u)) for v, u in zip(*np.nonzero(signal == 0.0), strict=True)}
    assert len(planted) >= 5
    assert dark == planted


def test_dead_columns_expected_events_plants_its_columns() -> None:
    """A large expected_events plants dead columns, each one dark top to bottom."""
    signal, record = _render_dead('dead_columns', {'expected_events': 20.0})
    dark = [int(u) for u in np.nonzero(np.all(signal == 0.0, axis=0))[0]]
    assert len(record['columns']) >= 5
    assert dark == record['columns']


# --- bright_dark_pairs: a rate per second of exposure -----------------------------


def _pair_count(rate_per_sec: float, exposure_sec: float) -> int:
    """Render bright_dark_pairs on Cassini NAC and count the planted pairs."""
    sim = _scene({'bright_dark_pairs': {EXPECTED_EVENTS_PER_SEC: rate_per_sec}}, 'coiss_nac')
    sim['exposure_sec'] = exposure_sec
    validate_sim_params(sim)
    _image, truth = render_scene(sim, ignore_offset=True)
    return len(truth['artifacts']['bright_dark_pairs']['pairs'])


def test_bright_dark_pairs_plant_pairs_at_a_large_rate() -> None:
    """At 400 pairs per second over a 1 s exposure the frame carries about 400 pairs."""
    assert 300 < _pair_count(400.0, 1.0) < 500


def test_bright_dark_pairs_count_scales_with_exposure() -> None:
    """The same rate over a 0.05 s exposure expects 20 pairs (Poisson), not 400."""
    assert 5 < _pair_count(400.0, 0.05) < 40


# --- detector activation reads the registry --------------------------------------


@pytest.mark.parametrize('mode_name', sorted(_RATE_MODES))
def test_detector_rate_mode_is_active_at_any_positive_rate(mode_name: str) -> None:
    """A detector rate mode activates whenever its per-second rate is positive.

    The mechanic draws the event count, so even a tiny expected count must not
    pass through a per-frame probability draw (which would almost always fail).
    """
    dp = settings_for(
        _scene({mode_name: {EXPECTED_EVENTS_PER_SEC: 1.0e-9}}, instrument='coiss_nac')
    ).detector
    assert mode_name in dp.detector_modes


def test_detector_probability_mode_is_inactive_at_zero() -> None:
    """A detector probability mode at probability 0 is a no-op."""
    dp = settings_for(_scene({'banding': {'probability': 0.0}}, instrument='coiss_nac')).detector
    assert 'banding' not in dp.detector_modes


def test_detector_probability_mode_is_active_at_one() -> None:
    """A detector probability mode at probability 1 always activates."""
    dp = settings_for(_scene({'banding': {'probability': 1.0}}, instrument='coiss_nac')).detector
    assert 'banding' in dp.detector_modes


def test_hot_pixels_are_active_at_any_positive_fraction() -> None:
    """A pixel fraction is a density, so it activates the mode without a probability draw."""
    dp = settings_for(
        _scene({'hot_pixels': {'pixel_fraction': 1.0e-9}}, instrument='coiss_nac')
    ).detector
    assert dp.detector_modes['hot_pixels']['pixel_fraction'] == 1.0e-9


def test_hot_pixels_are_inactive_at_zero() -> None:
    """A pixel fraction of 0 turns the mode off."""
    dp = settings_for(
        _scene({'hot_pixels': {'pixel_fraction': 0.0}}, instrument='coiss_nac')
    ).detector
    assert 'hot_pixels' not in dp.detector_modes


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
    """A parameter that is not a choice does not offer any values."""
    assert ARTIFACT_MODES['truncated_frame'].param_map['fraction'].choices is None


def test_a_list_parameter_states_its_length() -> None:
    """A list of integers states how many items it holds."""
    assert ARTIFACT_MODES['cutout_window'].param_map['rect'].length == 4


def test_a_scalar_parameter_has_no_length() -> None:
    """A parameter that is not a list does not state a length."""
    assert ARTIFACT_MODES['cutout_window'].param_map['probability'].length is None
