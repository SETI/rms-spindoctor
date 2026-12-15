"""The sweep accuracy script computes its statistics and bounds from a draw record."""

from __future__ import annotations

import dataclasses
import json
import math
import subprocess
from pathlib import Path
from typing import Any

import pytest
from filecache import FCPath
from tests.integration.sim_sweep import SWEEP_DRAWS, load_sweep
from util.sim_reports import sim_sweep_runner, sweep_accuracy


def _record_document(errors: list[list[float | None]], technique: str = 'T') -> dict[str, Any]:
    """Return a record document with one sweep, ``errors`` giving one row per draw."""
    return {
        'format': sweep_accuracy.RECORD_FORMAT,
        'commit': 'abc',
        'dirty': False,
        'draws': [{'key': d.key, 'seed': d.seed} for d in SWEEP_DRAWS],
        'sweeps': {
            'disc_offset_fine': {
                'technique': technique,
                'values': [0.0, 0.5, 1.0],
                'errors': errors,
            }
        },
    }


def _rows(first: list[float | None]) -> list[list[float | None]]:
    """Return 24 draws of errors, each ``first`` scaled by one more percent than the last."""
    return [
        [None if e is None else e * (1 + 0.01 * i) for e in first] for i in range(len(SWEEP_DRAWS))
    ]


def _write(tmp_path: Path, document: dict[str, Any]) -> Path:
    """Write ``document`` as a record file and return its path."""
    path = tmp_path / 'record.json'
    path.write_text(json.dumps(document))
    return path


def test_draw_statistics_are_the_median_and_largest_of_the_present_errors() -> None:
    """A step lacking an offset is counted and left out of the median and the largest."""
    stats = sweep_accuracy.draw_statistics((0.1, None, 0.3, 0.2))
    assert stats.median == pytest.approx(0.2)
    assert stats.worst == pytest.approx(0.3)
    assert stats.missing == 1


def test_draw_statistics_of_a_sweep_with_no_offsets_is_refused() -> None:
    """A draw in which every step lacks an offset is refused."""
    with pytest.raises(ValueError, match='every step lacks an offset'):
        sweep_accuracy.draw_statistics((None, None))


def test_one_sided_bound_adds_the_larger_of_the_floor_and_a_fifth_of_the_largest() -> None:
    """The margin is a fifth of the largest value when that exceeds the floor."""
    bound = sweep_accuracy.bound_from_values([0.5, 1.0], margin_floor_px=0.05, two_sided=False)
    assert bound.margin == pytest.approx(0.2)
    assert bound.high == pytest.approx(1.2)
    assert bound.low is None


def test_one_sided_bound_uses_the_floor_when_it_is_larger() -> None:
    """A tiny error takes the floor as its margin."""
    bound = sweep_accuracy.bound_from_values(
        [0.0004, 0.0006], margin_floor_px=0.005, two_sided=False
    )
    assert bound.margin == pytest.approx(0.005)
    assert bound.high == pytest.approx(0.006)


def test_one_sided_bound_rounds_up_to_a_thousandth() -> None:
    """The limit is rounded up, not to the nearest value."""
    bound = sweep_accuracy.bound_from_values([0.1002], margin_floor_px=0.0, two_sided=False)
    assert bound.high == pytest.approx(0.121)


def test_bound_on_a_multiple_of_a_thousandth_does_not_round_further() -> None:
    """A limit that falls exactly on a multiple of 0.001 stays there."""
    bound = sweep_accuracy.bound_from_values([0.01], margin_floor_px=0.005, two_sided=False)
    assert bound.high == pytest.approx(0.015)


def test_two_sided_band_scales_its_margin_by_the_spread() -> None:
    """A band's margin is a fifth of the spread, or the floor when that is larger."""
    bound = sweep_accuracy.bound_from_values([1.0, 1.5, 2.0], margin_floor_px=0.05, two_sided=True)
    assert bound.spread == pytest.approx(1.0)
    assert bound.margin == pytest.approx(0.2)
    assert bound.low == pytest.approx(0.8)
    assert bound.high == pytest.approx(2.2)


def test_two_sided_band_rounds_outward_and_stays_at_or_above_zero() -> None:
    """The low end rounds down and never falls below zero."""
    bound = sweep_accuracy.bound_from_values(
        [0.0002, 0.0004], margin_floor_px=0.005, two_sided=True
    )
    assert bound.low == 0.0
    assert bound.high == pytest.approx(0.006)


def test_bounds_for_a_sweep_use_the_committed_draw_as_the_committed_value() -> None:
    """The first draw is the committed one."""
    sweep = sweep_accuracy.SweepErrors(
        technique='T', values=(0.0, 1.0), errors=tuple(tuple(r) for r in _rows([0.1, 0.3]))
    )
    bounds = sweep_accuracy.bounds_for_sweep(sweep, margin_floor_px=0.005, two_sided=False)
    assert bounds.median.committed == pytest.approx(0.2)
    assert bounds.worst.committed == pytest.approx(0.3)
    assert bounds.worst.largest == pytest.approx(0.3 * 1.23)


def test_bounds_refuse_a_missing_count_that_differs_between_draws() -> None:
    """The missing-offset count must be the same on every draw."""
    errors: list[tuple[float | None, ...]] = [(0.1, 0.2)] * 23 + [(0.1, None)]
    sweep = sweep_accuracy.SweepErrors(technique='T', values=(0.0, 1.0), errors=tuple(errors))
    with pytest.raises(ValueError, match=r'missing-offset count differs between draws: \[0, 1\]'):
        sweep_accuracy.bounds_for_sweep(sweep, margin_floor_px=0.005, two_sided=False)


def test_record_round_trips_through_the_loader(tmp_path: Path) -> None:
    """A record file loads into its sweeps, commit, and dirty flag."""
    path = _write(tmp_path, _record_document(_rows([0.1, 0.2, None])))
    record = sweep_accuracy.load_record(path)
    assert record.commit == 'abc'
    assert record.sweeps['disc_offset_fine'].errors[0] == (0.1, 0.2, None)
    assert len(record.sweeps['disc_offset_fine'].errors) == 24


def test_record_loads_from_a_string_path_and_an_fcpath(tmp_path: Path) -> None:
    """The loader accepts a local string path and an FCPath as well as a Path."""
    path = _write(tmp_path, _record_document(_rows([0.1, 0.2, None])))
    from_string = sweep_accuracy.load_record(str(path))
    from_fcpath = sweep_accuracy.load_record(FCPath(path))
    assert from_string.commit == 'abc'
    assert from_fcpath == from_string


def test_record_with_other_draws_is_refused(tmp_path: Path) -> None:
    """A record made on a different draw list is refused."""
    document = _record_document(_rows([0.1, 0.2, 0.3]))
    document['draws'][1]['seed'] = 1
    with pytest.raises(ValueError, match='draws differ from SWEEP_DRAWS'):
        sweep_accuracy.load_record(_write(tmp_path, document))


def test_record_with_a_short_draw_is_refused(tmp_path: Path) -> None:
    """A draw with the wrong number of steps is refused."""
    errors = _rows([0.1, 0.2, 0.3])
    errors[3] = [0.1, 0.2]
    with pytest.raises(ValueError, match='wrong number of steps'):
        sweep_accuracy.load_record(_write(tmp_path, _record_document(errors)))


def test_record_of_another_format_is_refused(tmp_path: Path) -> None:
    """A record whose format version differs is refused."""
    document = _record_document(_rows([0.1, 0.2, 0.3]))
    document['format'] = 99
    with pytest.raises(ValueError, match='record format 99'):
        sweep_accuracy.load_record(_write(tmp_path, document))


@pytest.mark.parametrize('bad', [True, -0.1, float('nan'), 'x'])
def test_record_with_an_invalid_error_is_refused(tmp_path: Path, bad: object) -> None:
    """An error that is not null or a finite, nonnegative number is refused with its place."""
    errors: list[list[Any]] = _rows([0.1, 0.2, 0.3])
    errors[4][1] = bad
    with pytest.raises(ValueError, match='sweep disc_offset_fine, draw 4, step 1'):
        sweep_accuracy.load_record(_write(tmp_path, _record_document(errors)))


@pytest.mark.parametrize('floor', ['nan', 'inf', '-0.1'])
def test_main_refuses_a_margin_floor_that_is_not_finite_and_nonnegative(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], floor: str
) -> None:
    """A NaN, infinite, or negative floor is refused before any table is printed."""
    path = _write(tmp_path, _record_document(_rows([0.1, 0.2, 0.3])))
    with pytest.raises(SystemExit):
        sweep_accuracy.main([str(path), f'--margin-floor-px={floor}', '--two-sided'])
    captured = capsys.readouterr()
    assert 'at least zero' in captured.err
    assert captured.out == ''


def test_main_prints_the_three_tables(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The script prints the committed-draw, draw-range, and limits tables."""
    path = _write(tmp_path, _record_document(_rows([0.1, 0.2, 0.3]), technique='BodyDiscNav'))
    code = sweep_accuracy.main(
        [str(path), '--margin-floor-px', '0.005', '--two-sided', 'disc_offset_fine']
    )
    out = capsys.readouterr().out
    assert code == 0
    assert 'Recovery error (px) over the steps of the committed draw' in out
    assert 'across 24 draws' in out
    assert 'BodyDiscNav (disc_offset_fine)' in out
    assert ' to ' in out


def test_main_requires_the_margin_floor_and_the_sides(tmp_path: Path) -> None:
    """The floor and the choice of sides are required arguments."""
    path = _write(tmp_path, _record_document(_rows([0.1, 0.2, 0.3])))
    with pytest.raises(SystemExit):
        sweep_accuracy.main([str(path), '--two-sided'])


def test_main_refuses_a_two_sided_name_that_is_not_in_the_record(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A two-sided sweep name the record lacks is reported and exits with 1."""
    path = _write(tmp_path, _record_document(_rows([0.1, 0.2, 0.3])))
    code = sweep_accuracy.main([str(path), '--margin-floor-px', '0.005', '--two-sided', 'nope'])
    assert code == 1
    assert "['nope']" in capsys.readouterr().err


def test_measure_draws_writes_one_row_of_errors_per_draw(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The runner's record holds the errors of each raw offset sweep on every draw."""
    monkeypatch.setattr(sim_sweep_runner, '_navigate_draw', _fake_navigate)
    root = Path(__file__).parents[3] / 'tests' / 'integration' / 'sim_sweeps'
    paths = [root / 'disc_offset_fine.yaml', root / 'disc_offset_fine_calib.yaml']
    document = sim_sweep_runner.measure_draws(paths, workers=1)
    assert list(document['sweeps']) == ['disc_offset_fine']
    errors = document['sweeps']['disc_offset_fine']['errors']
    assert len(errors) == 24
    assert errors[5][0] == 5.0
    assert document['format'] == sweep_accuracy.RECORD_FORMAT
    assert [d['key'] for d in document['draws']][:2] == ['committed', 'random_seed']


def test_measure_draws_refuses_a_sweep_replicated_over_seeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A raw offset sweep with several seeds per value cannot fit the record."""
    root = Path(__file__).parents[3] / 'tests' / 'integration' / 'sim_sweeps'
    spec = dataclasses.replace(load_sweep(root / 'disc_offset_fine.yaml'), ensemble_seeds=2)
    monkeypatch.setattr(sim_sweep_runner, 'load_sweep', lambda path: spec)
    with pytest.raises(ValueError, match='ensemble_seeds is 2'):
        sim_sweep_runner.measure_draws([root / 'disc_offset_fine.yaml'], workers=1)


def test_measure_draws_refuses_a_checkout_that_changed(monkeypatch: pytest.MonkeyPatch) -> None:
    """A commit that differs after the navigations means the record would be mislabeled."""
    monkeypatch.setattr(sim_sweep_runner, '_navigate_draw', _fake_navigate)
    states = iter([('a', False), ('b', False)])
    monkeypatch.setattr(sim_sweep_runner, 'git_state', lambda: next(states))
    root = Path(__file__).parents[3] / 'tests' / 'integration' / 'sim_sweeps'
    with pytest.raises(ValueError, match='checkout changed'):
        sim_sweep_runner.measure_draws([root / 'disc_offset_fine.yaml'], workers=1)


def test_measure_draws_refuses_tracked_contents_that_changed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A tracked file edited in a dirty checkout makes the record mislabeled."""
    monkeypatch.setattr(sim_sweep_runner, '_navigate_draw', _fake_navigate)
    monkeypatch.setattr(sim_sweep_runner, 'git_state', lambda: ('a', True))
    digests = iter(['one', 'two'])
    monkeypatch.setattr(sim_sweep_runner, 'diff_digest', lambda: next(digests))
    root = Path(__file__).parents[3] / 'tests' / 'integration' / 'sim_sweeps'
    with pytest.raises(ValueError, match='checkout changed'):
        sim_sweep_runner.measure_draws([root / 'disc_offset_fine.yaml'], workers=1)


def _fake_navigate(task: tuple[Path, int]) -> list[float | None]:
    """Return the draw index as the error at the first step and None at the rest."""
    return [float(task[1])] + [None] * 22


def test_a_bound_with_no_margin_stays_outside_values_just_above_a_multiple() -> None:
    """The rounding tolerance does not lift the high bound below the largest value."""
    bound = sweep_accuracy.bound_from_values(
        [0.1000000000001, 0.1000000000001], margin_floor_px=0.0, two_sided=True
    )
    assert bound.high >= bound.largest


def test_a_bound_with_no_margin_stays_outside_values_just_below_a_multiple() -> None:
    """The rounding tolerance does not lift the low bound above the smallest value."""
    bound = sweep_accuracy.bound_from_values(
        [0.0999999999999, 0.0999999999999], margin_floor_px=0.0, two_sided=True
    )
    assert bound.low is not None
    assert bound.low <= bound.smallest


def test_a_bound_on_a_multiple_keeps_the_multiple() -> None:
    """A value on the grid is its own bound when the margin is zero."""
    bound = sweep_accuracy.bound_from_values([0.1, 0.1], margin_floor_px=0.0, two_sided=True)
    assert bound.high == pytest.approx(0.1)
    assert bound.low == pytest.approx(0.1)


def test_a_bound_with_no_margin_encloses_a_value_one_float_above_a_multiple() -> None:
    """A value one float above a multiple lies inside the bound."""
    value = 0.009000000000000001
    bound = sweep_accuracy.bound_from_values([value] * 24, margin_floor_px=0.0, two_sided=True)
    assert bound.high >= value


def test_a_bound_with_no_margin_encloses_a_value_one_float_below_a_multiple() -> None:
    """A value one float below a multiple lies inside the bound."""
    value = math.nextafter(0.011, 0.0)
    bound = sweep_accuracy.bound_from_values([value] * 24, margin_floor_px=0.0, two_sided=True)
    assert bound.low is not None
    assert bound.low <= value


def test_an_untracked_scene_with_a_non_ascii_name_is_listed_by_its_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An untracked file with a non-ASCII name is listed as its real path."""
    scenes = tmp_path / 'tests' / 'integration' / 'sim_scenes'
    scenes.mkdir(parents=True)
    (scenes / 'kept.yaml').write_text('a: 1\n')
    git = ['git', '-c', 'user.name=t', '-c', 'user.email=t@example.com']
    for command in (['init', '-q'], ['add', '.'], ['commit', '-q', '-m', 'x']):
        subprocess.run([*git, *command], cwd=tmp_path, check=True)
    (scenes / 'café.yaml').write_text('b: 2\n')
    monkeypatch.setattr(sim_sweep_runner, '_REPO', tmp_path)
    assert sim_sweep_runner._untracked_inputs() == ['tests/integration/sim_scenes/café.yaml']


def test_measure_inputs_that_are_untracked_make_the_checkout_dirty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An untracked scene file is dirty and changes the digest, though git reports clean."""
    scenes = tmp_path / 'tests' / 'integration' / 'sim_scenes'
    scenes.mkdir(parents=True)
    (scenes / 'kept.yaml').write_text('a: 1\n')
    git = ['git', '-c', 'user.name=t', '-c', 'user.email=t@example.com']
    for command in (['init', '-q'], ['add', '.'], ['commit', '-q', '-m', 'x']):
        subprocess.run([*git, *command], cwd=tmp_path, check=True)
    monkeypatch.setattr(sim_sweep_runner, '_REPO', tmp_path)
    clean_digest = sim_sweep_runner.diff_digest()
    assert sim_sweep_runner.git_state()[1] is False
    (scenes / 'added.yaml').write_text('b: 2\n')
    assert sim_sweep_runner.git_state()[1] is True
    assert sim_sweep_runner.diff_digest() != clean_digest
