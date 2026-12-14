"""The validation accuracy script records and summarizes errors with a stand-in navigator."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from filecache import FCPath
from tests.integration.sim_scene_checks import SCENES_ROOT
from tests.integration.sim_sweep import SWEEP_DRAWS
from tests.integration.sim_truth import validation_scene_paths
from util.sim_reports import validation_accuracy as va

from spindoctor.nav_orchestrator.nav_result import NavResult
from spindoctor.sim.scene.io import load_sim_scene

_DRAWS = SWEEP_DRAWS[:3]


def _result(
    offset: tuple[float, float] | None, *, status: str = 'success', variance: float = 0.25
) -> NavResult:
    """Return a stand-in result with an isotropic covariance."""
    return cast(
        NavResult,
        SimpleNamespace(
            offset_px=offset,
            covariance_px2=np.eye(3) * variance,
            status=status,
            confidence_rank='high',
        ),
    )


def _navigator_off_by(dv: float, du: float) -> va.Navigator:
    """Return a navigator that finds the planted offset plus ``(dv, du)``."""

    def navigate(scene: dict[str, Any]) -> NavResult:
        return _result((scene.get('offset_v', 0.0) + dv, scene.get('offset_u', 0.0) + du))

    return navigate


def _scene(
    instrument: str = 'cam_a',
    kind: str = 'resolved disc',
    reason: str | None = None,
    errors: tuple[float | None, ...] = (0.1, 0.2, 0.3),
) -> va.SceneRecord:
    """Return a scene record with the given errors, and a sigma of ten times each error."""
    return va.SceneRecord(
        instrument=instrument,
        scene_class='regression',
        kind=kind,
        excluded_reason=reason,
        error_px=errors,
        sigma=tuple(None if e is None else e * 10 for e in errors),
        status=('success',) * len(errors),
        tier=('high',) * len(errors),
    )


def _record(scenes: dict[str, va.SceneRecord]) -> va.ValidationRecord:
    """Return a record of ``scenes`` on the first three draws."""
    return va.ValidationRecord(commit='abc', dirty=False, draws=_DRAWS, scenes=scenes)


@pytest.mark.parametrize(
    ('scene', 'kind'),
    [
        ({'ring_system': {'a': 1}, 'bodies': [{'name': 'SATURN'}]}, 'ring'),
        (
            {'ring_system': None, 'bodies': [{'name': 'MIMAS'}], 'stars': [{'v': 1}]},
            'resolved disc',
        ),
        (
            {'bodies': [{'name': 'UNKNOWN', 'navigable': False}], 'stars': [{'v': 1}]},
            'star field',
        ),
        ({'bodies': [], 'stars': [{'v': 1}]}, 'star field'),
        ({'bodies': [], 'sky_counts': {'a': 1}}, 'star field'),
        ({'bodies': []}, 'other'),
    ],
)
def test_scene_kind_follows_the_scene_content(scene: dict[str, Any], kind: str) -> None:
    """A ring system outranks a body, and a body outranks stars."""
    assert va.scene_kind(scene) == kind


def test_a_scene_expected_to_fail_is_left_out_with_its_status() -> None:
    """The reason of a scene that does not expect success states its expected status."""
    scene = {'scene_name': 'unlisted', 'expected': {'status': 'failed'}}
    assert va.exclusion_reason(scene) == 'expected status: failed'


def test_a_scene_with_a_known_fused_error_is_left_out() -> None:
    """A declared known error means the error is not a measure of accuracy."""
    scene = {
        'scene_name': 'unlisted',
        'expected': {'status': 'success', 'known_offset_error_px': 0.3},
    }
    assert va.exclusion_reason(scene) == 'known fused error'


def test_a_scene_expected_to_succeed_is_counted() -> None:
    """A scene that declares success and lacks a known error is counted."""
    scene = {'scene_name': 'unlisted', 'expected': {'status': 'success'}}
    assert va.exclusion_reason(scene) is None


def test_measure_draw_records_the_error_and_the_sigma() -> None:
    """A 0.3 by 0.4 px miss under a variance of 0.25 px squared is 0.5 px and 1 sigma."""
    scene = {'offset_v': 1.0, 'offset_u': 2.0}
    row = va.measure_draw(scene, SWEEP_DRAWS[0], _navigator_off_by(0.3, 0.4))
    assert row['error_px'] == pytest.approx(0.5)
    assert row['sigma'] == pytest.approx(1.0)
    assert row['status'] == 'success'
    assert row['tier'] == 'high'


def test_measure_draw_applies_the_draw_to_the_scene_seed() -> None:
    """The navigator receives the scene with the draw's seed set."""
    seen: list[dict[str, Any]] = []

    def navigate(scene: dict[str, Any]) -> NavResult:
        seen.append(scene)
        return _result((0.0, 0.0))

    va.measure_draw({'random_seed': 7}, SWEEP_DRAWS[1], navigate)
    assert seen[0]['random_seed'] == SWEEP_DRAWS[1].seed


def test_measure_draw_without_an_offset_has_no_error() -> None:
    """A failed result is recorded with its status and no error."""
    row = va.measure_draw({}, SWEEP_DRAWS[0], lambda scene: _result(None, status='failed'))
    assert row['error_px'] is None
    assert row['sigma'] is None
    assert row['status'] == 'failed'


def test_measure_draw_records_a_navigation_that_raises(capsys: pytest.CaptureFixture[str]) -> None:
    """The exception type is the status, the error is empty, and the traceback is shown."""

    def navigate(scene: dict[str, Any]) -> NavResult:
        raise RuntimeError('boom')

    row = va.measure_draw({}, SWEEP_DRAWS[0], navigate)
    assert row['status'] == 'exception RuntimeError'
    assert row['error_px'] is None
    assert row['tier'] is None
    err = capsys.readouterr().err
    assert 'RuntimeError: boom' in err
    assert 'on draw' in err


def test_build_record_holds_each_scene_on_each_draw() -> None:
    """Every scene has one entry per draw and a camera, class, and kind of content."""
    paths = validation_scene_paths(SCENES_ROOT)[:2]
    record = va.build_record(paths, _DRAWS, navigate=_navigator_off_by(0.0, 0.5))
    assert record['format'] == va.RECORD_FORMAT
    assert record['draws'] == [{'key': d.key, 'seed': d.seed} for d in _DRAWS]
    for path in paths:
        body = record['scenes'][path.stem]
        assert body['error_px'] == pytest.approx([0.5] * len(_DRAWS))
        assert body['instrument'] == load_sim_scene(path)['instrument']
        assert body['kind'] in va.KINDS


def test_a_record_round_trips_through_its_file(tmp_path: Path) -> None:
    """The loader returns the scenes and draws that the builder wrote."""
    paths = validation_scene_paths(SCENES_ROOT)[:2]
    document = va.build_record(paths, _DRAWS, navigate=_navigator_off_by(0.0, 0.5))
    path = tmp_path / 'record.json'
    path.write_text(json.dumps(document))
    loaded = va.load_record(path)
    assert loaded.draws == _DRAWS
    assert sorted(loaded.scenes) == sorted(p.stem for p in paths)


def test_load_record_accepts_a_string_path_and_an_fcpath(tmp_path: Path) -> None:
    """The loader reads a record named by a local string or an FCPath."""
    path = tmp_path / 'record.json'
    path.write_text(json.dumps(_document()))
    from_string = va.load_record(str(path))
    from_fcpath = va.load_record(FCPath(path))
    assert from_string.commit == 'abc'
    assert from_fcpath == from_string


def test_build_record_refuses_a_checkout_that_changed(monkeypatch: pytest.MonkeyPatch) -> None:
    """A commit that differs after the measurements means the record would be mislabeled."""
    states = iter([('a', False), ('b', False)])
    monkeypatch.setattr(va, 'git_state', lambda: next(states))
    paths = validation_scene_paths(SCENES_ROOT)[:1]
    with pytest.raises(ValueError, match='checkout changed'):
        va.build_record(paths, _DRAWS[:1], navigate=_navigator_off_by(0.0, 0.5))


def _document(**changes: Any) -> dict[str, Any]:
    """Return a one-scene record document with ``changes`` applied at the top level."""
    scene = {
        'instrument': 'cam_a',
        'scene_class': 'regression',
        'kind': 'ring',
        'excluded_reason': None,
        'error_px': [0.1, 0.2],
        'sigma': [1.0, 2.0],
        'status': ['success', 'success'],
        'tier': ['high', 'high'],
    }
    document: dict[str, Any] = {
        'format': va.RECORD_FORMAT,
        'commit': 'abc',
        'dirty': False,
        'draws': [{'key': d.key, 'seed': d.seed} for d in SWEEP_DRAWS[:2]],
        'scenes': {'s': scene},
    }
    document.update(changes)
    return document


def test_load_record_refuses_another_format(tmp_path: Path) -> None:
    """A record of another layout version is refused."""
    path = tmp_path / 'record.json'
    path.write_text(json.dumps(_document(format=99)))
    with pytest.raises(ValueError, match='record format 99'):
        va.load_record(path)


def test_load_record_refuses_draws_that_are_not_a_leading_part(tmp_path: Path) -> None:
    """The draws must be the first draws of the standard set, in order."""
    path = tmp_path / 'record.json'
    path.write_text(json.dumps(_document(draws=[{'key': 'random_seed', 'seed': 101}])))
    with pytest.raises(ValueError, match='not a leading part of SWEEP_DRAWS'):
        va.load_record(path)


def test_load_record_refuses_a_scene_with_a_missing_draw(tmp_path: Path) -> None:
    """A scene needs one entry per draw in every column."""
    document = _document()
    document['scenes']['s']['sigma'] = [1.0]
    path = tmp_path / 'record.json'
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match='scene s does not have one entry per draw'):
        va.load_record(path)


def test_kind_summary_takes_the_median_the_worst_and_the_missing_count() -> None:
    """The worst error carries its scene. A pair without an offset is counted."""
    scenes = {
        'near': _scene(errors=(0.1, 0.2, 0.3)),
        'far': _scene(errors=(0.4, None, 0.6)),
    }
    summary = va.kind_summary('resolved disc', scenes)
    assert summary.scenes == 2
    assert summary.pairs == 6
    assert summary.missing == 1
    assert summary.median_error_px == pytest.approx(0.3)
    assert summary.worst_error_px == pytest.approx(0.6)
    assert summary.worst_scene == 'far'
    assert summary.median_sigma == pytest.approx(3.0)


def test_kind_summary_without_any_offset_has_no_statistics() -> None:
    """Every pair lacking an offset leaves the statistics empty."""
    summary = va.kind_summary('ring', {'s': _scene(errors=(None, None, None))})
    assert summary.missing == 3
    assert summary.median_error_px is None
    assert summary.worst_scene is None


def test_camera_summaries_leave_out_scenes_with_an_exclusion_reason() -> None:
    """Only counted scenes of the camera enter its summaries."""
    record = _record(
        {
            'counted': _scene(),
            'known': _scene(reason='known fused error'),
            'other_camera': _scene(instrument='cam_b'),
        }
    )
    summaries = va.camera_summaries(record, 'cam_a')
    assert [s.kind for s in summaries] == ['resolved disc']
    assert summaries[0].scenes == 1


def test_a_camera_table_prints_the_scene_count_beside_each_kind() -> None:
    """Each row holds its scene count. Left-out scenes get a table of their own."""
    record = _record(
        {
            'disc_one': _scene(),
            'disc_two': _scene(),
            'stars_one': _scene(kind='star field'),
            'failing': _scene(reason='expected status: failed'),
        }
    )
    text = va.camera_tables(record, 'cam_a')
    assert '   * - star field\n     - 1\n' in text
    assert '   * - resolved disc\n     - 2\n' in text
    assert 'cam_a: scenes left out of the statistics' in text
    assert '   * - failing' in text


def test_a_camera_without_a_left_out_scene_has_one_table() -> None:
    """The table of scenes left out appears only when the camera has such a scene."""
    text = va.camera_tables(_record({'only': _scene()}), 'cam_a')
    assert text.count('.. list-table::') == 1


def test_the_tables_never_mix_cameras() -> None:
    """Each camera has its own table. A table holds only its camera's scenes."""
    record = _record({'a_scene': _scene(), 'b_scene': _scene(instrument='cam_b')})
    first, second = va.camera_tables(record, 'cam_a'), va.camera_tables(record, 'cam_b')
    assert 'b_scene' not in first
    assert 'a_scene' not in second
    assert va.all_tables(record).count('.. list-table::') == 2


def test_the_table_command_prints_the_tables_of_a_record(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The ``table`` subcommand reads a record file and prints each camera's table."""
    path = tmp_path / 'record.json'
    path.write_text(json.dumps(_document()))
    assert va.main(['table', str(path)]) == 0
    out = capsys.readouterr().out
    assert '.. Record made at commit abc' in out
    assert 'cam_a: simulated recovery error on validation scenes over 2 draws' in out


def test_the_record_command_refuses_a_scene_name_that_matches_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An ``--only`` list without a validation scene fails before writing a record."""
    out = tmp_path / 'record.json'
    assert va.main(['record', str(out), '--only', 'no_such_scene']) == 1
    assert 'No validation scene matches the request' in capsys.readouterr().err
    assert not out.exists()


def test_a_camera_with_only_left_out_scenes_has_no_statistics_table() -> None:
    """With no counted scene, only the table of scenes left out appears."""
    text = va.camera_tables(_record({'failing': _scene(reason='known fused error')}), 'cam_a')
    assert text.count('.. list-table::') == 1
    assert 'scenes left out of the statistics' in text
