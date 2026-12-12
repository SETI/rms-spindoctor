"""Unit tests for the per-frame comparison's arithmetic."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from util.nav_verification import compare_pointing
from util.nav_verification.bundle_cassini_fring import (
    NAC_PLATE_SCALE_URAD,
    WAC_OFFSET_RESTORED,
    WAC_PLATE_SCALE_URAD,
)
from util.nav_verification.compare_pointing import (
    COMMON_OFFSET_TOLERANCE_PX,
    FrameComparison,
    IndependentAnswer,
    compare,
    compare_truth,
    consensus_spread,
    main,
    measure_common_offset,
    read_truth,
    report,
    report_truth,
)
from util.nav_verification.split_frames import HELD_OUT

from spindoctor.nav_records import METADATA_SUFFIX

OBSERVATION = 'ISS_006RI_LPHRLFMOV001_PRIME'


def navigation(*techniques: dict[str, Any], excluded: list[str] | None = None) -> dict[str, Any]:
    """A navigation result holding the given per-technique answers.

    Parameters:
        techniques: The per-technique entries.
        excluded: Technique names the ensemble threw out as outliers.
    """
    return {
        'per_technique': list(techniques),
        'excluded_from_consensus': excluded or [],
    }


def technique(name: str, offset: list[float], *, spurious: bool = False) -> dict[str, Any]:
    """One per-technique answer.

    Parameters:
        name: The technique's name.
        offset: The offset it proposed.
        spurious: Whether the pass called it spurious.
    """
    return {'technique_name': name, 'offset_px': offset, 'spurious': spurious}


def test_spread_of_one_contributor_is_zero() -> None:
    """A frame one technique answered has nothing to disagree with."""
    assert consensus_spread(navigation(technique('A', [1.0, 2.0])))[0] == 0.0


def test_spread_counts_the_contributors() -> None:
    """The count is of techniques that formed the answer."""
    result = navigation(technique('A', [0.0, 0.0]), technique('B', [3.0, 4.0]))
    assert consensus_spread(result)[1] == 2


def test_spread_measures_the_widest_pair() -> None:
    """The spread is the largest distance between any two contributors."""
    result = navigation(
        technique('A', [0.0, 0.0]), technique('B', [3.0, 4.0]), technique('C', [0.0, 1.0])
    )
    assert consensus_spread(result)[0] == pytest.approx(5.0)


def test_an_outlier_the_ensemble_threw_out_does_not_widen_the_spread() -> None:
    """A technique excluded from consensus is not part of the answer.

    Without this, one rejected technique hundreds of pixels away puts a spread
    of hundreds of pixels on a frame that one technique answered cleanly.
    """
    result = navigation(
        technique('A', [0.0, 0.0]),
        technique('B', [-281.5, -519.6]),
        excluded=['B'],
    )
    assert consensus_spread(result)[0] == 0.0


def test_a_spurious_technique_does_not_widen_the_spread() -> None:
    """A technique the pass called spurious is not part of the answer either."""
    result = navigation(technique('A', [0.0, 0.0]), technique('B', [100.0, 100.0], spurious=True))
    assert consensus_spread(result)[0] == 0.0


def comparison(x: float, y: float, error: float) -> FrameComparison:
    """A comparison carrying one measured difference.

    Parameters:
        x: The difference along the camera's first axis.
        y: The difference along its second.
        error: The unsigned difference.
    """
    return FrameComparison(image='N1', error_px=error, error_x_px=x, error_y_px=y)


def test_a_shared_difference_is_measured() -> None:
    """A difference every agreeing frame shares is measured as their median."""
    rows = [comparison(0.5, 0.5, 0.707) for _ in range(10)]
    assert measure_common_offset(rows, agree_px=1.0) == pytest.approx((0.5, 0.5))


def test_measuring_a_shared_difference_leaves_every_frame_alone() -> None:
    """The shared difference is a measurement, never subtracted from a frame."""
    rows = [comparison(0.5, 0.5, 0.707) for _ in range(10)]
    measure_common_offset(rows, agree_px=1.0)
    assert rows[0].error_px == pytest.approx(0.707)


def test_a_badly_navigated_frame_does_not_move_the_shared_difference() -> None:
    """The median is over frames that already agree."""
    rows = [comparison(0.5, 0.5, 0.707) for _ in range(10)]
    rows.append(comparison(60.0, 60.0, 84.85))
    assert measure_common_offset(rows, agree_px=1.0) == pytest.approx((0.5, 0.5))


def test_too_few_agreeing_frames_measure_no_shared_difference() -> None:
    """A median over three numbers is three numbers, not a measurement."""
    rows = [comparison(0.5, 0.5, 0.707) for _ in range(3)]
    assert measure_common_offset(rows, agree_px=1.0) is None


@pytest.mark.parametrize(
    'tolerance', [pytest.param(-1.0, id='negative'), pytest.param(math.nan, id='not-a-number')]
)
def test_a_tolerance_that_is_not_a_distance_is_refused(tolerance: float) -> None:
    """No frame is inside such a tolerance, so every statistic drawn from it is nonsense."""
    with pytest.raises(ValueError, match='a tolerance is a distance in pixels'):
        measure_common_offset([comparison(0.5, 0.5, 0.707)], agree_px=tolerance)


def reported(rows: list[FrameComparison]) -> None:
    """Measure the shared difference over the given comparisons and print the report.

    The caller reads what was printed from ``capsys``.

    Parameters:
        rows: The comparisons to report on.
    """
    common = measure_common_offset(rows, agree_px=1.0)
    report(rows, common=common, agree_px=1.0, wrong_px=2.0)


def test_a_frame_within_the_agreement_bound_agrees(capsys: pytest.CaptureFixture[str]) -> None:
    """A frame 0.9 px off is counted as agreeing."""
    reported([comparison(0.9, 0.0, 0.9)])
    assert 'agree (within 1.0 px): 1' in capsys.readouterr().out


def test_a_frame_between_the_bounds_is_marginal(capsys: pytest.CaptureFixture[str]) -> None:
    """A frame 1.5 px off is neither agreeing nor wrong."""
    reported([comparison(1.5, 0.0, 1.5)])
    assert 'marginal (1.0-2.0 px): 1' in capsys.readouterr().out


def test_a_frame_beyond_the_wrong_bound_is_wrong(capsys: pytest.CaptureFixture[str]) -> None:
    """A frame 2.5 px off is wrong."""
    reported([comparison(2.5, 0.0, 2.5)])
    assert 'WRONG (over 2.0 px): 1' in capsys.readouterr().out


@pytest.mark.parametrize(
    ('agree', 'wrong'),
    [
        pytest.param(1.0, 0.5, id='agreement-looser-than-wrong'),
        pytest.param(1.0, math.nan, id='wrong-not-a-number'),
        pytest.param(-1.0, 2.0, id='agreement-negative'),
    ],
)
def test_bounds_that_overlap_or_are_not_distances_are_refused(agree: float, wrong: float) -> None:
    """A frame could otherwise be counted as agreeing and wrong at once."""
    with pytest.raises(ValueError, match='the bounds are distances'):
        report([comparison(0.5, 0.0, 0.5)], common=None, agree_px=agree, wrong_px=wrong)


def test_a_shared_difference_is_not_excused(capsys: pytest.CaptureFixture[str]) -> None:
    """Frames that all share a 1.5 px difference are all marginal, whatever they share."""
    rows = [comparison(1.5, 0.0, 1.5) for _ in range(10)]
    common = measure_common_offset(rows, agree_px=2.0)
    report(rows, common=common, agree_px=1.0, wrong_px=2.0)
    assert 'marginal (1.0-2.0 px): 10' in capsys.readouterr().out


def test_a_shared_difference_over_the_tolerance_is_called_out(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A difference every frame shares reads as loudly as a wrong frame."""
    step = COMMON_OFFSET_TOLERANCE_PX * 2.0
    reported([comparison(step, 0.0, step) for _ in range(10)])
    assert f'WRONG (over {COMMON_OFFSET_TOLERANCE_PX} px in an axis)' in capsys.readouterr().out


def test_the_difference_measured_on_the_f_ring_bundle_is_called_out(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The half pixel this tool found on ISS_006RI must not pass unremarked.

    The numbers are the ones the run reported before the star model's positions
    were corrected, +0.494 and +0.491 px along the camera's two axes.
    """
    rows = [comparison(0.494, 0.491, math.hypot(0.494, 0.491)) for _ in range(10)]
    reported(rows)
    assert f'WRONG (over {COMMON_OFFSET_TOLERANCE_PX} px in an axis)' in capsys.readouterr().out


def test_a_shared_difference_in_one_axis_alone_is_called_out(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """One axis is enough: a row-versus-column error moves only one of them."""
    step = COMMON_OFFSET_TOLERANCE_PX * 2.0
    reported([comparison(0.0, step, step) for _ in range(10)])
    assert f'WRONG (over {COMMON_OFFSET_TOLERANCE_PX} px in an axis)' in capsys.readouterr().out


def test_a_shared_difference_inside_the_tolerance_is_not_called_out(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The median of a run whose pipelines agree lands inside its own noise."""
    step = COMMON_OFFSET_TOLERANCE_PX / 2.0
    reported([comparison(step, step, step * math.sqrt(2.0)) for _ in range(10)])
    assert 'in an axis' not in capsys.readouterr().out


def test_an_unmeasured_shared_difference_is_said_to_be_unmeasured(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Too few agreeing frames prints no shared difference, which must not read as zero."""
    reported([comparison(0.5, 0.5, 0.707) for _ in range(3)])
    assert 'shared difference not measured' in capsys.readouterr().out


def results_tree(root: Path, stubs: dict[str, str]) -> Path:
    """Write a results tree holding one document per stub.

    Parameters:
        root: The directory to write the tree under.
        stubs: The results path stub of each document, against the image name
            the document records.

    Returns:
        The results root.
    """
    for stub, image in stubs.items():
        path = root / f'{stub}{METADATA_SUFFIX}'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({'status': 'success', 'observation': {'image_name': image}}),
            encoding='utf-8',
        )
    return root


def bundle(root: Path, images: list[str]) -> Path:
    """Write a bundle collection holding a supplementary file per image.

    Parameters:
        root: The directory to write the collection under.
        images: The images to hold a frame for.

    Returns:
        The collection.
    """
    collection = root / 'bundle'
    directory = collection / OBSERVATION.lower()
    directory.mkdir(parents=True, exist_ok=True)
    for image in images:
        suppl = directory / f'{image[1:]}{image[0].lower()}_reproj_img_suppl.txt'
        suppl.write_text('Navigation Type = Stars\n', encoding='utf-8')
    return collection


def test_no_selection_keeps_what_the_bundle_holds(tmp_path: Path) -> None:
    """The default is every record the bundle also holds a frame for."""
    tree = results_tree(tmp_path / 'nav', {'VOL/N1000000001_1_CALIB': 'N1000000001_1_CALIB'})
    rows, _, _ = compare(
        tree,
        observation_id=OBSERVATION,
        bundle_dir=bundle(tmp_path, ['N1000000001']),
        images=None,
    )
    assert [r.image for r in rows] == ['N1000000001']


def test_a_record_the_bundle_holds_no_frame_for_is_left_out(tmp_path: Path) -> None:
    """With no selection, a record with nothing to compare against is not counted."""
    tree = results_tree(
        tmp_path / 'nav',
        {
            'VOL/N1000000001_1_CALIB': 'N1000000001_1_CALIB',
            'VOL/N1000000002_1_CALIB': 'N1000000002_1_CALIB',
        },
    )
    rows, _, _ = compare(
        tree,
        observation_id=OBSERVATION,
        bundle_dir=bundle(tmp_path, ['N1000000001']),
        images=None,
    )
    assert [r.image for r in rows] == ['N1000000001']


def test_an_empty_selection_keeps_nothing(tmp_path: Path) -> None:
    """An empty list of images is a selection of none of them, not of all of them."""
    tree = results_tree(tmp_path / 'nav', {'VOL/N1000000001_1_CALIB': 'N1000000001_1_CALIB'})
    rows, _, _ = compare(
        tree,
        observation_id=OBSERVATION,
        bundle_dir=bundle(tmp_path, ['N1000000001']),
        images=[],
    )
    assert rows == []


def test_an_image_with_two_records_is_compared_by_neither(tmp_path: Path) -> None:
    """The stream promises no order, so there is no basis for preferring either record."""
    tree = results_tree(
        tmp_path / 'nav',
        {
            'VOL1/N1000000001_1_CALIB': 'N1000000001_1_CALIB',
            'VOL2/N1000000001_1_CALIB': 'N1000000001_1_CALIB',
        },
    )
    rows, _, _ = compare(
        tree,
        observation_id=OBSERVATION,
        bundle_dir=bundle(tmp_path, ['N1000000001']),
        images=None,
    )
    assert rows == []


def test_an_image_with_two_records_is_reported(tmp_path: Path) -> None:
    """An image left out of the comparison is named rather than silently dropped."""
    tree = results_tree(
        tmp_path / 'nav',
        {
            'VOL1/N1000000001_1_CALIB': 'N1000000001_1_CALIB',
            'VOL2/N1000000001_1_CALIB': 'N1000000001_1_CALIB',
        },
    )
    _, duplicated, _ = compare(
        tree,
        observation_id=OBSERVATION,
        bundle_dir=bundle(tmp_path, ['N1000000001']),
        images=None,
    )
    assert duplicated == ['N1000000001']


def test_an_answer_behind_the_camera_is_still_measured(tmp_path: Path) -> None:
    """A bundle answer pointing the other way is a wrong frame, not a reason to stop."""
    document = {
        'status': 'success',
        'observation': {
            'image_name': 'N1000000001_1_CALIB',
            'camera': 'NAC',
            'image_shape': [1024, 1024],
        },
        'navigation_result': {
            'pointing': {'cmatrix': [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]},
        },
    }
    record = tmp_path / 'nav' / f'VOL/N1000000001_1_CALIB{METADATA_SUFFIX}'
    record.parent.mkdir(parents=True)
    record.write_text(json.dumps(document), encoding='utf-8')
    collection = bundle(tmp_path, ['N1000000001'])
    (collection / OBSERVATION.lower() / '1000000001n_reproj_img_suppl.txt').write_text(
        'Navigation Type = Stars\n'
        'Navigated Boresight RA = 0.0 deg\n'
        'Navigated Boresight Dec = -90.0 deg\n',
        encoding='utf-8',
    )
    rows, _, _ = compare(
        tmp_path / 'nav', observation_id=OBSERVATION, bundle_dir=collection, images=None
    )
    assert rows[0].error_px == pytest.approx(math.pi / (NAC_PLATE_SCALE_URAD * 1e-6))
    assert rows[0].error_x_px is None


def one_pixel_apart(
    tmp_path: Path, image: str, camera: str, columns: int, *, header: str = ''
) -> FrameComparison:
    """Compare a record against a bundle answer one microradian from it.

    Parameters:
        tmp_path: The directory to write the tree and the collection under.
        image: The image name.
        camera: The camera the record names.
        columns: The frame's width in pixels.
        header: Lines to put at the top of the bundle's supplementary file.
    """
    document = {
        'status': 'success',
        'observation': {
            'image_name': f'{image}_1_CALIB',
            'camera': camera,
            'image_shape': [columns, columns],
        },
        'navigation_result': {
            'pointing': {'cmatrix': [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]},
        },
    }
    record = tmp_path / 'nav' / f'VOL/{image}_1_CALIB{METADATA_SUFFIX}'
    record.parent.mkdir(parents=True)
    record.write_text(json.dumps(document), encoding='utf-8')
    collection = bundle(tmp_path, [image])
    angle = 1e-6
    (
        collection / OBSERVATION.lower() / f'{image[1:]}{image[0].lower()}_reproj_img_suppl.txt'
    ).write_text(
        f'{header}Navigation Type = Stars\n'
        'C-Matrix =\n'
        f'  {math.cos(angle):.15f} 0.0 {-math.sin(angle):.15f}\n'
        '  0.0 1.0 0.0\n'
        f'  {math.sin(angle):.15f} 0.0 {math.cos(angle):.15f}\n',
        encoding='utf-8',
    )
    rows, _, _ = compare(
        tmp_path / 'nav', observation_id=OBSERVATION, bundle_dir=collection, images=None
    )
    return rows[0]


def test_a_wac_frame_is_measured_in_wac_pixels(tmp_path: Path) -> None:
    """The same angle is a tenth as many pixels on the wide angle camera."""
    row = one_pixel_apart(tmp_path, 'W1000000001', 'WAC', 1024)
    assert row.error_px == pytest.approx(1.0 / WAC_PLATE_SCALE_URAD, rel=1e-6)


def test_a_summed_frame_is_measured_in_its_own_pixels(tmp_path: Path) -> None:
    """A frame summed two by two has pixels twice as wide."""
    row = one_pixel_apart(tmp_path, 'N1000000001', 'NAC', 512)
    assert row.error_px == pytest.approx(1.0 / (2.0 * NAC_PLATE_SCALE_URAD), rel=1e-6)


def test_the_bundle_readers_note_is_carried_to_the_comparison(tmp_path: Path) -> None:
    """A WAC answer whose offset the reader restored says so in its row."""
    row = one_pixel_apart(
        tmp_path, 'W1000000001', 'WAC', 1024, header='Source Data Product ID = 1000000001w_calib\n'
    )
    assert row.bundle_note == WAC_OFFSET_RESTORED


def test_the_report_counts_what_the_bundle_reader_did(capsys: pytest.CaptureFixture[str]) -> None:
    """The frames whose bundle answer was changed before comparison are counted."""
    rows = [comparison(0.1, 0.0, 0.1) for _ in range(3)]
    for row in rows:
        row.bundle_note = WAC_OFFSET_RESTORED
    reported(rows)
    assert f'    3  {WAC_OFFSET_RESTORED}' in capsys.readouterr().out


def lorri_truth(stem: str, camera: str = 'New Horizons LORRI') -> dict[str, tuple[str, Any]]:
    """A frame list of one frame.

    Parameters:
        stem: The image file stem the frame is matched by.
        camera: The frame's camera.
    """
    answer = IndependentAnswer(
        boresight=np.array([0.0, 0.0, 1.0]), navigation_type='star_fix', plate_scale_urad=5.0
    )
    return {stem: (camera, answer)}


def test_a_truth_comparison_names_the_frame_by_its_file_stem(tmp_path: Path) -> None:
    """A LORRI image name is not cut at its first underscore."""
    stem = 'lor_0019314691_0x630_sci'
    path = tmp_path / 'nav' / f'{stem}{METADATA_SUFFIX}'
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps({'status': 'success', 'observation': {'image_path': f'/h/{stem}.fit'}}),
        encoding='utf-8',
    )
    by_camera, _, _ = compare_truth(tmp_path / 'nav', lorri_truth(stem))
    assert by_camera['New Horizons LORRI'][0].image == stem


def test_a_camera_with_no_record_is_still_reported(capsys: pytest.CaptureFixture[str]) -> None:
    """A camera the pass never reached is not silently left out."""
    report_truth({}, lorri_truth('lor_1'), duplicated=[], unreadable=[], agree_px=1.0, wrong_px=2.0)
    assert 'no record       1' in capsys.readouterr().out


def test_a_duplicate_is_reported_under_its_own_camera(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Another camera's duplicated frame does not count against this one."""
    truth = {**lorri_truth('lor_1'), **lorri_truth('N1_1', camera='Cassini NAC')}
    report_truth({}, truth, duplicated=['N1_1'], unreadable=[], agree_px=1.0, wrong_px=2.0)
    lorri_report = capsys.readouterr().out.split('=== New Horizons LORRI ===')[1]
    assert 'more than one' not in lorri_report


def test_voyager_detectors_are_compared_as_separate_groups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The two Voyager detectors share a split category but not an offset."""

    def frame(camera: str, detector: str) -> SimpleNamespace:
        candidate = SimpleNamespace(
            camera=camera,
            detector=detector,
            holdings_path=f'/h/{camera}_{detector}.IMG',
            truth_ra_deg=0.0,
            truth_dec_deg=0.0,
            truth_source='star_fix',
            plate_scale_urad=5.0,
        )
        return SimpleNamespace(side=HELD_OUT, candidate=candidate)

    frames = [frame('Voyager', 'NAC'), frame('Voyager', 'WAC'), frame('LORRI', 'LORRI')]
    monkeypatch.setattr(compare_pointing, 'read_frames', lambda path: frames)
    groups = sorted(group for group, _ in read_truth(Path('frames.csv')).values())
    assert groups == ['LORRI', 'Voyager NAC', 'Voyager WAC']


def test_images_is_refused_with_a_truth_csv(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A subset file cannot narrow a report that covers the whole split side."""
    argv = ['x', '--nav-results-root', 'r', '--truth-csv', 't.csv', '--images', 'i.txt']
    monkeypatch.setattr(sys, 'argv', argv)
    with pytest.raises(SystemExit):
        main()
    assert '--images selects bundle frames' in capsys.readouterr().err


def test_the_json_keeps_a_camera_with_no_record(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A selected camera the run never reached is an empty list, not a missing key."""
    monkeypatch.setattr(compare_pointing, 'read_truth', lambda path, side: lorri_truth('lor_1'))
    (tmp_path / 'nav').mkdir()
    output = tmp_path / 'out.json'
    argv = ['x', '--nav-results-root', str(tmp_path / 'nav'), '--truth-csv', 't.csv']
    monkeypatch.setattr(sys, 'argv', [*argv, '--output', str(output)])
    main()
    assert json.loads(output.read_text()) == {'New Horizons LORRI': []}
