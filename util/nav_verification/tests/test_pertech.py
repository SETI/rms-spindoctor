"""Unit tests for scoring a run on the benchmark and comparing two scorings."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from filecache import FCPath
from util.nav_verification.benchmark_truth import Candidate, ra_dec_from_vector
from util.nav_verification.pertech import (
    FINAL,
    Score,
    axis_matrix,
    camera_sigmas,
    compare_runs,
    main,
    read_scores,
    record_scoring,
    score_record,
    score_run,
    sign_test_p,
    verdict_of,
    write_scores,
)
from util.nav_verification.split_frames import HELD_OUT, Placed

from spindoctor.nav_records import METADATA_SUFFIX, NavRecord

PLATE_SCALE_URAD = 6.0
IDENTITY = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]


def truth_at(x_px: float) -> Candidate:
    """A frame whose truth lies ``x_px`` along the first camera axis of the identity attitude.

    Parameters:
        x_px: Where the truth is, in pixels.
    """
    angle = x_px * PLATE_SCALE_URAD * 1e-6
    ra, dec = ra_dec_from_vector(np.array([math.sin(angle), 0.0, math.cos(angle)]))
    return Candidate(
        image='N1000000001',
        camera='Cassini NAC',
        instrument='coiss',
        detector='NAC',
        volume='V',
        observation='O',
        holdings_path='/h/V/N1000000001_1_CALIB.IMG',
        truth_ra_deg=ra,
        truth_dec_deg=dec,
        plate_scale_urad=PLATE_SCALE_URAD,
        axis_map='-u,-v',
        truth_source='star_fix',
    )


def rotation_y(x_px: float) -> list[float]:
    """The attitude whose boresight lies ``x_px`` along the identity's first axis.

    Parameters:
        x_px: The boresight's place, in pixels.
    """
    a = x_px * PLATE_SCALE_URAD * 1e-6
    return [math.cos(a), 0.0, -math.sin(a), 0.0, 1.0, 0.0, math.sin(a), 0.0, math.cos(a)]


def document(**navigation: Any) -> dict[str, Any]:
    """A metadata document holding a navigation result.

    Parameters:
        navigation: Fields of the navigation result.
    """
    result: dict[str, Any] = {'pointing': {'cmatrix_original': IDENTITY}}
    result.update(navigation)
    return {
        'status': 'success',
        'observation': {'image_path': '/h/V/N1000000001_1_CALIB.IMG'},
        'navigation_result': result,
    }


def scored(x_px: float, **navigation: Any) -> list[Score]:
    """Score one record against a truth ``x_px`` along the first camera axis.

    Parameters:
        x_px: Where the truth is.
        navigation: Fields of the record's navigation result.
    """
    record = NavRecord(
        path=FCPath('/r/V/N1000000001_1_CALIB_metadata.json'),
        stub='V/N1000000001_1_CALIB',
        metadata=document(**navigation),
    )
    return score_record(record, Placed(truth_at(x_px), 'cell', side=HELD_OUT))


def score(
    image: str, verdict: str, *, error: float | None = None, tier: str = 'high', cell: str = 'c'
) -> Score:
    """A final-answer score.

    Parameters:
        image: The frame.
        verdict: Its verdict.
        error: Its error.
        tier: Its tier.
        cell: Its cell.
    """
    return Score(
        image,
        'Cassini NAC',
        cell,
        HELD_OUT,
        FINAL,
        tier=tier,
        error_px=error,
        verdict=verdict,
        confident_wrong=verdict == 'wrong' and tier in ('medium', 'high'),
    )


def test_verdict_at_the_right_bound_is_right() -> None:
    """One pixel exactly is right."""
    assert verdict_of(1.0) == 'right'


def test_verdict_between_the_bounds_is_marginal() -> None:
    """Between one and two pixels is marginal."""
    assert verdict_of(1.5) == 'marginal'


def test_verdict_beyond_the_wrong_bound_is_wrong() -> None:
    """Beyond two pixels is wrong."""
    assert verdict_of(2.01) == 'wrong'


def test_no_answer_is_refused() -> None:
    """A frame without an answer is refused."""
    assert verdict_of(None) == 'refused'


def test_axis_matrix_of_the_cassini_map() -> None:
    """The first camera axis runs along minus u."""
    assert axis_matrix('-u,-v').tolist() == [[0.0, -1.0], [-1.0, 0.0]]


def test_axis_matrix_refuses_one_axis_twice() -> None:
    """Each image axis is named once."""
    with pytest.raises(ValueError, match='names each image axis once'):
        axis_matrix('u,u')


def test_camera_sigmas_follow_the_axis_map() -> None:
    """The first camera axis takes the sample sigma."""
    assert camera_sigmas([0.2, 0.5], '-u,-v') == (0.5, 0.2)


def test_a_final_answer_is_measured_from_its_attitude() -> None:
    """The final answer's error comes from its own C-matrix."""
    final = scored(
        3.0,
        offset_px=[0.0, -3.0],
        pointing={'cmatrix': rotation_y(3.0), 'cmatrix_original': IDENTITY},
    )[0]
    assert final.error_px == pytest.approx(0.0, abs=1e-6)


def test_a_wrong_answer_at_a_confident_tier_is_confident_wrong() -> None:
    """Five pixels off at high confidence is a confident wrong answer."""
    final = scored(
        5.0,
        offset_px=[0.0, 0.0],
        confidence_rank='high',
        pointing={'cmatrix': IDENTITY, 'cmatrix_original': IDENTITY},
    )[0]
    assert final.confident_wrong


def test_a_final_error_just_over_the_bound_is_not_right() -> None:
    """The verdict is of the exact error, not of the value rounded for the file."""
    final = scored(
        1.00004, offset_px=[0.0, 0.0], pointing={'cmatrix': IDENTITY, 'cmatrix_original': IDENTITY}
    )[0]
    assert (final.error_px, final.verdict) == (1.0, 'marginal')


def test_a_technique_error_just_over_the_bound_is_not_right() -> None:
    """A technique's verdict is of its exact error as well."""
    technique = {'technique_name': 'StarRefineNav', 'offset_px': [0.0, 0.0]}
    scores = scored(1.00004, per_technique=[technique])
    assert (scores[1].error_px, scores[1].verdict) == (1.0, 'marginal')


def test_a_technique_is_measured_through_the_axis_map() -> None:
    """A technique offset of minus three samples moves the answer onto the truth."""
    technique = {'technique_name': 'StarRefineNav', 'offset_px': [0.0, 3.0]}
    scores = scored(3.0, per_technique=[technique])
    assert scores[1].error_px == pytest.approx(0.0, abs=1e-9)


def test_a_technique_error_keeps_its_sign_on_each_axis() -> None:
    """A line offset shows up on the second camera axis."""
    technique = {'technique_name': 'StarRefineNav', 'offset_px': [1.0, 3.0]}
    scores = scored(3.0, per_technique=[technique])
    assert scores[1].error_y_px == pytest.approx(-1.0)


def test_a_frame_without_a_record_is_refused(tmp_path: Path) -> None:
    """A run cannot improve by skipping a frame."""
    (tmp_path / 'other').mkdir()
    other = document()
    other['observation']['image_path'] = '/h/V/N1999999999_1_CALIB.IMG'
    (tmp_path / 'other' / f'N1999999999_1_CALIB{METADATA_SUFFIX}').write_text(json.dumps(other))
    scores, missing = score_run(
        tmp_path, [Placed(truth_at(0.0), 'cell', side=HELD_OUT)], side=HELD_OUT
    )
    assert (scores[0].verdict, missing) == ('refused', ['N1000000001: no record'])


def test_scores_survive_a_round_trip(tmp_path: Path) -> None:
    """What is written is read back unchanged."""
    original = [score('a', 'wrong', error=3.0)]
    write_scores(tmp_path / 's.csv', original)
    assert read_scores(tmp_path / 's.csv') == original


def test_sign_test_of_five_improvements() -> None:
    """Five of five improvements happen by chance one time in 32."""
    assert sign_test_p(5, 0) == pytest.approx(1 / 32)


def test_sign_test_without_pairs_is_one() -> None:
    """Nothing changed, nothing shown."""
    assert sign_test_p(0, 0) == 1.0


def test_a_new_confident_wrong_frame_fails() -> None:
    """Rule 1 allows no new confident wrong frame."""
    verdict = compare_runs(
        [score('a', 'right', error=0.1)],
        [score('a', 'wrong', error=5.0)],
        control_scores=None,
        targets=[],
        library_new_failures=0,
    )
    assert not verdict.passed


def test_a_frame_whose_truth_is_wrong_leaves_both_runs() -> None:
    """Rule 1 counts a frame only when the truth stands."""
    verdict = compare_runs(
        [score('a', 'right', error=0.1), score('b', 'right', error=0.1)],
        [score('a', 'wrong', error=5.0), score('b', 'right', error=0.1)],
        control_scores=None,
        targets=[],
        truth_wrong=['a'],
        library_new_failures=0,
    )
    assert verdict.passed


def test_worse_within_the_control_churn_passes() -> None:
    """Rule 2 allows as much movement as the base shows against itself."""
    base = [score('a', 'right', error=0.5), score('b', 'right', error=0.5)]
    verdict = compare_runs(
        base,
        [score('a', 'marginal', error=1.5), score('b', 'right', error=0.5)],
        control_scores=[score('a', 'marginal', error=1.5), score('b', 'right', error=0.5)],
        targets=[],
        library_new_failures=0,
    )
    assert verdict.passed


def test_worse_without_churn_fails() -> None:
    """Rule 2 with a control that agrees with the base allows no frame to get worse."""
    base = [score('a', 'right', error=0.5)]
    verdict = compare_runs(
        base,
        [score('a', 'marginal', error=1.5)],
        control_scores=base,
        targets=[],
        library_new_failures=0,
    )
    assert not verdict.passed


def test_a_target_cell_that_does_not_improve_fails() -> None:
    """Rule 3 needs the named cell to get better."""
    base = [score('a', 'right', error=0.5)]
    verdict = compare_runs(
        base, base, control_scores=base, targets=['Cassini NAC:c'], library_new_failures=0
    )
    assert not verdict.passed


def test_a_target_cell_that_improves_passes() -> None:
    """Rule 3: five frames all closer is significant."""
    base = [score(str(i), 'marginal', error=1.5) for i in range(5)]
    better = [score(str(i), 'right', error=0.5) for i in range(5)]
    verdict = compare_runs(
        base, better, control_scores=base, targets=['Cassini NAC:c'], library_new_failures=0
    )
    assert verdict.passed


def test_a_frame_newly_answered_wrong_at_a_confident_tier_fails() -> None:
    """Rule 4: a frame answered for the first time must be right."""
    verdict = compare_runs(
        [score('a', 'refused', tier='')],
        [score('a', 'marginal', error=1.5, tier='medium')],
        control_scores=None,
        targets=[],
        library_new_failures=0,
    )
    assert not verdict.passed


def test_a_candidate_missing_a_base_frame_fails() -> None:
    """A candidate cannot pass by omitting the frames it would lose."""
    verdict = compare_runs(
        [score('a', 'right', error=0.1), score('b', 'right', error=0.1)],
        [score('a', 'right', error=0.1)],
        control_scores=None,
        targets=[],
        library_new_failures=0,
    )
    assert not verdict.passed


def test_a_target_with_no_frames_fails() -> None:
    """A target the comparison cannot evaluate is an error, not a pass."""
    base = [score('a', 'right', error=0.5)]
    verdict = compare_runs(
        base, base, control_scores=base, targets=['Cassini NAC:nowhere'], library_new_failures=0
    )
    assert not verdict.passed


def test_a_comparison_with_no_common_frame_fails() -> None:
    """Two empty score sets cannot pass by having nothing to lose."""
    verdict = compare_runs([], [], control_scores=None, targets=[], library_new_failures=0)
    assert not verdict.passed


def test_an_unrun_library_fails() -> None:
    """Rule 5 cannot pass without the library tier."""
    base = [score('a', 'right', error=0.5)]
    verdict = compare_runs(base, base, control_scores=base, targets=[])
    assert not verdict.passed


def test_a_third_held_out_scoring_is_refused(tmp_path: Path) -> None:
    """A pull request gets two held-out scorings."""
    ledger = tmp_path / 'ledger.csv'
    record_scoring(ledger, 'pr766', tmp_path)
    record_scoring(ledger, 'pr766', tmp_path)
    with pytest.raises(ValueError, match='has had 2 held-out scorings'):
        record_scoring(ledger, 'pr766', tmp_path)


def test_a_missing_frame_list_leaves_the_ledger_alone(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A scoring that cannot start does not use up an allowance."""
    ledger = tmp_path / 'ledger.csv'
    argv = ['x', 'score', '--run-root', str(tmp_path), '--frames', str(tmp_path / 'none.csv')]
    monkeypatch.setattr(sys, 'argv', [*argv, '--label', 'pr1', '--ledger', str(ledger)])
    with pytest.raises(FileNotFoundError):
        main()
    assert not ledger.exists()


def test_the_base_is_never_capped(tmp_path: Path) -> None:
    """Main is scored as often as candidates need it."""
    ledger = tmp_path / 'ledger.csv'
    for _ in range(3):
        record_scoring(ledger, 'main', tmp_path)
    assert len(ledger.read_text().splitlines()) == 4
