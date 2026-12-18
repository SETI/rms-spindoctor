"""Tests of the held-out frame search and band of the edge-on ring tool, on synthetic tables."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from filecache import FCPath
from util.sim_realism.sim_realism_rings_edge_on_heldout import (
    HIGH_PHASE_DEG,
    SEQUENCE_GAP_S,
    Candidate,
    held_out_band,
    held_out_ids,
    parse_table,
    ratio_tables,
    select_held_out,
    sequences_of,
)

_NAMES = (
    'FILE_SPECIFICATION_NAME',
    'MINIMUM_RING_PHASE_ANGLE',
    'MAXIMUM_RING_PHASE_ANGLE',
    'MINIMUM_SOLAR_RING_ELEVATION',
    'MAXIMUM_SOLAR_RING_ELEVATION',
    'MINIMUM_OBSERVER_RING_ELEVATION',
    'MAXIMUM_OBSERVER_RING_ELEVATION',
    'MINIMUM_EDGE_ON_RING_RADIUS',
    'MAXIMUM_EDGE_ON_RING_RADIUS',
)
_WIDTH = 24
_BASE = 1_500_000_000


def _label() -> str:
    """Return a label whose columns are each as wide as a file name."""
    blocks = [
        f'  OBJECT = COLUMN\n    NAME = {name}\n    START_BYTE = {1 + i * _WIDTH}\n'
        f'    BYTES = {_WIDTH}\n  END_OBJECT = COLUMN\n'
        for i, name in enumerate(_NAMES)
    ]
    return ''.join(blocks)


def _row(
    name: str,
    phase: float,
    sun: float,
    obs_low: float,
    obs_high: float,
    radii: tuple[float, float] = (80000.0, 120000.0),
) -> str:
    """Return a table row of a frame."""
    values = [f'"{name}"', phase, phase, sun, sun, obs_low, obs_high, *radii]
    return ''.join(f'{v:>{_WIDTH}}' for v in values)


def _candidate(
    clock: int, *, phase: float = 100.0, obs: float = 0.01, sun: float = -20.0
) -> Candidate:
    """Return a candidate at this clock count.

    The defaults are a phase angle of 100, an observer elevation of 0.01, and a Sun elevation
    of -20, all in degrees.
    """
    return Candidate(
        frame_id=f'N{clock}_1',
        volume='COISS_2001',
        clock=clock,
        phase_deg=phase,
        sun_elev_deg=sun,
        obs_elev_deg=obs,
        max_abs_obs_elev_deg=abs(obs),
        edge_on_radius_km=(80000.0, 120000.0),
    )


def test_parse_table_keeps_a_frame_close_to_the_plane() -> None:
    """A frame whose observer elevations are both within 0.1 degrees is a candidate."""
    table = _row('N1500000000_1.LBL', 90.0, -20.0, -0.05, 0.04)
    found = parse_table('COISS_2001', _label(), table, [])
    assert [c.frame_id for c in found] == ['N1500000000_1']


def test_parse_table_drops_a_frame_far_from_the_plane() -> None:
    """A frame with one observer elevation beyond 0.1 degrees is not a candidate."""
    table = _row('N1500000000_1.LBL', 90.0, -20.0, -0.05, 0.4)
    assert parse_table('COISS_2001', _label(), table, []) == []


def test_parse_table_drops_a_frame_that_views_only_the_far_ring_plane() -> None:
    """A frame whose edge-on radii lie beyond the main rings lacks a line to measure."""
    table = _row('N1500000000_1.LBL', 90.0, -20.0, -0.05, 0.04, (200000.0, 300000.0))
    assert parse_table('COISS_2001', _label(), table, []) == []


def test_parse_table_drops_a_frame_without_edge_on_radii() -> None:
    """A frame with the table's null radius lacks a line to measure."""
    table = _row('N1500000000_1.LBL', 90.0, -20.0, -0.05, 0.04, (-999.0, -999.0))
    assert parse_table('COISS_2001', _label(), table, []) == []


def test_parse_table_drops_an_excluded_frame() -> None:
    """A frame of the excluded list is not a candidate."""
    table = _row('N1500000000_1.LBL', 90.0, -20.0, -0.05, 0.04)
    assert parse_table('COISS_2001', _label(), table, ['N1500000000_1']) == []


def test_parse_table_refuses_a_label_without_a_column() -> None:
    """A label that lacks a wanted column is refused."""
    with pytest.raises(ValueError, match='lacks the column FILE_SPECIFICATION_NAME'):
        parse_table('COISS_2001', '', '', [])


def test_lit_face_has_the_observer_and_the_sun_on_one_side() -> None:
    """A positive observer elevation and a positive Sun elevation make a lit face."""
    assert _candidate(1, obs=0.01, sun=5.0).lit


def test_unlit_face_has_the_observer_and_the_sun_on_opposite_sides() -> None:
    """Opposite signs of the two elevations make an unlit face."""
    assert not _candidate(1, obs=0.01, sun=-5.0).lit


def test_sequences_split_at_a_gap() -> None:
    """Frames a gap or more apart fall in separate sequences."""
    frames = [_candidate(0), _candidate(100), _candidate(100 + SEQUENCE_GAP_S)]
    assert [len(run) for run in sequences_of(frames)] == [2, 1]


def _id(clock: int) -> str:
    """Return the image ID of the frame with this clock count."""
    return f'N{clock}_1'


def _usable(_frame_id: str) -> str | None:
    """Accept every frame."""
    return None


def _refuse(*frame_ids: str) -> Callable[[str], str | None]:
    """Return a check that refuses the given frames with a reason."""

    def check(frame_id: str) -> str | None:
        """Return the reason for a refused frame, or None for any other."""
        return 'the line is outside the frame' if frame_id in frame_ids else None

    return check


def _clocks(frames: list[Candidate]) -> list[int]:
    """Return the clock count of each frame."""
    return [c.clock for c in frames]


def test_held_out_skips_a_sequence_near_an_excluded_frame() -> None:
    """A sequence within a gap of an excluded frame is left out.  A far one is kept."""
    frames = [_candidate(_BASE), _candidate(_BASE + 10 * SEQUENCE_GAP_S)]
    chosen = select_held_out(frames, [_id(_BASE + SEQUENCE_GAP_S // 2)], _usable)
    assert _clocks(chosen.held_out) == [_BASE + 10 * SEQUENCE_GAP_S]


def test_held_out_gives_the_reason_for_a_sequence_near_an_excluded_frame() -> None:
    """A frame of a sequence near an excluded frame is left out with the reason."""
    frames = [_candidate(_BASE), _candidate(_BASE + 10 * SEQUENCE_GAP_S)]
    chosen = select_held_out(frames, [_id(_BASE + SEQUENCE_GAP_S // 2)], _usable)
    assert [(c.frame_id, 'within an hour' in c.reason) for c in chosen.left_out] == [
        (_id(_BASE), True)
    ]


def test_held_out_leaves_out_a_sequence_that_holds_an_excluded_frame() -> None:
    """The sequence of an excluded frame leaves the held-out set empty."""
    frames = [_candidate(_BASE), _candidate(_BASE + 100)]
    assert select_held_out(frames, [_id(_BASE + 50)], _usable).held_out == []


def test_held_out_takes_the_frame_nearest_the_plane_of_each_sequence() -> None:
    """A sequence is reduced to the frame whose observer lies nearest the plane."""
    frames = [_candidate(_BASE, obs=0.08), _candidate(_BASE + 100, obs=0.01)]
    chosen = select_held_out(frames, [], _usable)
    assert _clocks(chosen.held_out) == [_BASE + 100]
    assert chosen.left_out[0].reason == f'{_id(_BASE + 100)} lies nearer the plane in its sequence'


def test_held_out_takes_the_next_frame_when_the_nearest_is_unusable() -> None:
    """A frame whose line cannot be measured gives way to the next nearest of its sequence."""
    frames = [_candidate(_BASE, obs=0.08), _candidate(_BASE + 100, obs=0.01)]
    chosen = select_held_out(frames, [], _refuse(_id(_BASE + 100)))
    assert _clocks(chosen.held_out) == [_BASE]
    assert chosen.left_out[0].reason == 'the line is outside the frame'


def test_held_out_leaves_out_a_sequence_without_a_usable_frame() -> None:
    """A sequence whose frames all lack a usable line leaves the held-out set empty."""
    frames = [_candidate(_BASE), _candidate(_BASE + 100)]
    chosen = select_held_out(frames, [], _refuse(_id(_BASE), _id(_BASE + 100)))
    assert chosen.held_out == []
    assert len(chosen.left_out) == 2


def test_held_out_stops_at_the_size() -> None:
    """The held-out set stops at the requested number of frames."""
    frames = [_candidate(_BASE + n * 10 * SEQUENCE_GAP_S, phase=50.0 + n) for n in range(6)]
    assert len(select_held_out(frames, [], _usable, size=4).held_out) == 4


def test_held_out_spreads_the_phase_angles() -> None:
    """The frames chosen after the lowest phase lie farthest from the phases chosen so far."""
    phases = [10.0, 20.0, 90.0, 100.0, 50.0]
    frames = [
        _candidate(_BASE + n * 10 * SEQUENCE_GAP_S, phase=phase) for n, phase in enumerate(phases)
    ]
    chosen = select_held_out(frames, [], _usable, size=3)
    assert sorted(c.phase_deg for c in chosen.held_out) == [10.0, 50.0, 100.0]


def test_held_out_takes_every_high_phase_frame() -> None:
    """A usable frame above the high phase is chosen whatever the spread."""
    phases = [10.0, 20.0, HIGH_PHASE_DEG + 5.0, HIGH_PHASE_DEG + 6.0]
    frames = [
        _candidate(_BASE + n * 10 * SEQUENCE_GAP_S, phase=phase) for n, phase in enumerate(phases)
    ]
    chosen = select_held_out(frames, [], _usable, size=2)
    assert sorted(c.phase_deg for c in chosen.held_out) == phases[2:]


def test_held_out_gives_the_reason_for_a_frame_that_spreads_less() -> None:
    """A usable frame that is not chosen is left out with the reason."""
    frames = [_candidate(_BASE + n * 10 * SEQUENCE_GAP_S, phase=10.0 + n) for n in range(3)]
    chosen = select_held_out(frames, [], _usable, size=2)
    assert [c.reason for c in chosen.left_out] == [
        'the 2 chosen frames spread the phase angles more widely'
    ]


def _entry(z: float, peak: float) -> dict[str, Any]:
    """Return a frame's record entry with these simulated-to-real ratios."""
    return {'sim_over_real': {'z_km': z, 'peak': peak}}


def test_band_is_the_range_of_the_ratios() -> None:
    """The band of each statistic runs from its smallest to its largest ratio."""
    band = held_out_band({'a': _entry(0.2, 0.5), 'b': _entry(0.05, 0.9)})
    assert (band['z_km'], band['peak']) == ([0.05, 0.2], [0.5, 0.9])


def test_band_leaves_out_a_frame_without_a_ratio() -> None:
    """A frame that did not give a ratio counts as a frame and not as a measured one."""
    band = held_out_band({'a': _entry(0.2, 0.5), 'b': {'sim_over_real': None}})
    assert (band['n_measured'], band['n_frames']) == (1, 2)


def test_band_of_no_measured_frame_has_no_range() -> None:
    """A band cannot state a range without a ratio."""
    assert 'z_km' not in held_out_band({'a': {'sim_over_real': None}})


def test_band_keeps_the_statistic_that_a_frame_does_define() -> None:
    """A frame whose Z ratio is undefined counts in the band of its peak ratio."""
    undefined = {'sim_over_real': {'z_km': None, 'peak': 0.9}}
    band = held_out_band({'a': _entry(0.2, 0.5), 'b': undefined})
    assert (band['z_km'], band['peak']) == ([0.2, 0.2], [0.5, 0.9])


def test_tables_show_an_undefined_ratio_as_not_measured() -> None:
    """A ratio that is None gets a cell and does not stop the tables."""
    record = _record()
    geometry = record['frames']['S1']['geometry']
    record['frames']['S1'] = {'geometry': geometry, 'sim_over_real': {'z_km': None, 'peak': 0.4}}
    assert '     - not measured\n     - 0.4' in ratio_tables(record)


def _record() -> dict[str, Any]:
    """Return a record with one held-out frame, one of the six frames, and the band of the first."""
    geometry = {'phase_deg': 112.8, 'obs_elev_deg': 0.005, 'sun_elev_deg': -18.7}
    held = {'H1': {'geometry': geometry, **_entry(0.1, 0.4)}}
    six = {'S1': {'geometry': geometry, **_entry(0.5, 0.4)}}
    return {'band': held_out_band(held), 'frames': six, 'held_out_frames': held}


def test_tables_mark_a_ratio_outside_the_band() -> None:
    """A ratio outside the band carries an asterisk.  One inside does not."""
    text = ratio_tables(_record())
    assert '0.5*' in text
    assert '0.4*' not in text


def test_tables_list_a_frame_that_was_not_read() -> None:
    """A frame without geometry or ratios is listed as not measured."""
    record = _record()
    record['held_out_frames']['X1'] = {'status': 'not measured', 'sim_over_real': None}
    assert '``X1``\n     - not read\n     - not read\n     - not measured' in ratio_tables(record)


def test_tables_state_the_band() -> None:
    """The tables end with the band's range."""
    assert 'Z ratio 0.1 to 0.1, peak ratio 0.4 to 0.4' in ratio_tables(_record())


def test_held_out_ids_read_the_recorded_frames(tmp_path: Path) -> None:
    """The held-out IDs come from the search record, in its order."""
    path = tmp_path / 'held.json'
    path.write_text(json.dumps({'held_out': [{'frame_id': 'N1_1'}, {'frame_id': 'W2_1'}]}))
    assert held_out_ids(FCPath(path)) == ['N1_1', 'W2_1']
