"""Unit tests for gathering the benchmark candidates' truth and content."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from util.nav_verification.benchmark_truth import (
    Candidate,
    _bundle_candidate,
    axis_map_from_matrix,
    content_from_inventory,
    content_from_log,
    group_observations,
    ra_dec_from_vector,
    read_candidates,
    star_fix_candidates,
    write_candidates,
)


def star_fix(image: str, target: str, midtime: float, observation: str = '') -> Candidate:
    """A star-fix candidate observed at a given time.

    Parameters:
        image: The image name.
        target: The label's target.
        midtime: The exposure midtime.
        observation: The observation it already has, if any.
    """
    return Candidate(
        image=image,
        camera='LORRI',
        instrument='nhlorri',
        detector='LORRI',
        volume='V',
        observation=observation,
        holdings_path=f'/h/{image}.fit',
        truth_ra_deg=1.0,
        truth_dec_deg=2.0,
        plate_scale_urad=5.0,
        axis_map='-u,-v',
        truth_source='star_fix',
        target=target,
        midtime_et=midtime,
    )


def test_ra_dec_of_the_pole() -> None:
    """The J2000 z axis is at declination 90."""
    assert ra_dec_from_vector(np.array([0.0, 0.0, 2.0]))[1] == pytest.approx(90.0)


def test_ra_is_never_negative() -> None:
    """A direction just below the x axis has a right ascension near 360."""
    assert ra_dec_from_vector(np.array([1.0, -1e-3, 0.0]))[0] == pytest.approx(359.9427, abs=1e-4)


def test_the_cassini_axis_map_is_named() -> None:
    """Minus one along u on the first axis and along v on the second."""
    assert axis_map_from_matrix(np.array([[0.0, -1.0], [-1.0, 0.0]])) == '-u,-v'


def test_an_axis_map_must_be_a_permutation() -> None:
    """A rotated or scaled matrix is refused."""
    with pytest.raises(ValueError, match='not a signed permutation'):
        axis_map_from_matrix(np.array([[0.7, 0.7], [-0.7, 0.7]]))


def test_both_axes_on_one_image_axis_are_refused() -> None:
    """Each camera axis follows its own image axis."""
    with pytest.raises(ValueError, match='both camera axes follow one image axis'):
        axis_map_from_matrix(np.array([[1.0, 0.0], [1.0, 0.0]]))


def test_candidates_survive_a_round_trip(tmp_path: Path) -> None:
    """Missing values stay missing and flags stay flags."""
    original = [star_fix('lor_0000000001', 'PLUTO', 10.0)]
    original[0].fit_frame = True
    write_candidates(tmp_path / 'c.csv', original)
    assert read_candidates(tmp_path / 'c.csv') == original


def test_the_log_gives_the_smear() -> None:
    """The star model's smear line is read."""
    line = 'INFO | 97 catalog stars; smear vector (v, u) = (0.067, 0.578) px (|smear| = 0.582)'
    assert content_from_log([line])['smear_px'] == pytest.approx(0.582)


def test_the_log_gives_the_ring_resolution() -> None:
    """The ring model's resolution line is read."""
    line = (
        'INFO | Planet = SATURN, surviving features = 2, km/px radial = 10.8934, subject range = 1'
    )
    assert content_from_log([line])['ring_km_px'] == pytest.approx(10.8934)


def test_the_log_gives_each_body_its_own_phase() -> None:
    """A phase line belongs to the body model it follows."""
    lines = [
        'HEADER | CREATE BODY MODEL FOR: SATURN',
        'INFO | Subsolar (lon, lat) = (2.01, 4.91) deg; phase = 109.85 deg',
        'HEADER | CREATE BODY MODEL FOR: PANDORA',
        'INFO | Subsolar (lon, lat) = (1.0, 4.92) deg; phase = 112.40 deg',
    ]
    assert content_from_log(lines)['phase_by_body'] == {'SATURN': 109.85, 'PANDORA': 112.4}


def test_the_inventory_counts_only_stars_the_model_expects_to_see() -> None:
    """A star at partial predicted-signal reliability is not counted."""
    inventory = [
        {'feature_type': 'STAR', 'feature_id': 's1', 'reliability_reasons': {'predicted_snr': 1.0}},
        {'feature_type': 'STAR', 'feature_id': 's2', 'reliability_reasons': {'predicted_snr': 0.4}},
    ]
    assert content_from_inventory(inventory)['n_stars'] == 1


def test_the_inventory_names_the_limb_bodies() -> None:
    """A limb arc's body is read from its feature identifier."""
    inventory = [{'feature_type': 'LIMB_ARC', 'feature_id': 'limb_arc:SATURN'}]
    assert content_from_inventory(inventory)['limb_bodies'] == ['SATURN']


def test_frames_close_in_time_share_an_observation() -> None:
    """Two frames a minute apart are one movie."""
    frames = [star_fix('a', 'PLUTO', 0.0), star_fix('b', 'PLUTO', 60.0)]
    group_observations(frames)
    assert [f.observation for f in frames] == ['LORRI:PLUTO:a', 'LORRI:PLUTO:a']


def test_a_long_gap_starts_an_observation() -> None:
    """Two frames a day apart are two observations."""
    frames = [star_fix('a', 'PLUTO', 0.0), star_fix('b', 'PLUTO', 86400.0)]
    group_observations(frames)
    assert frames[0].observation != frames[1].observation


def test_a_new_target_starts_an_observation() -> None:
    """Frames of two targets are never one observation."""
    frames = [star_fix('a', 'PLUTO', 0.0), star_fix('b', 'CHARON', 60.0)]
    group_observations(frames)
    assert frames[0].observation != frames[1].observation


def test_a_recorded_observation_is_kept() -> None:
    """A candidate that names its observation keeps it."""
    frames = [star_fix('a', 'SKY', 0.0, observation='ISS_031SK')]
    group_observations(frames)
    assert frames[0].observation == 'ISS_031SK'


def test_two_detectors_of_one_camera_share_an_observation() -> None:
    """A narrow-angle and a wide-angle frame of one target a minute apart are one observation."""
    narrow = star_fix('a', 'JUPITER', 0.0)
    wide = star_fix('b', 'JUPITER', 60.0)
    narrow.camera = wide.camera = 'Voyager'
    narrow.detector, wide.detector = 'NAC', 'WAC'
    group_observations([narrow, wide])
    assert [narrow.observation, wide.observation] == ['Voyager:JUPITER:a'] * 2


def test_a_negative_limit_is_refused(tmp_path: Path) -> None:
    """A trial cannot stop after a negative number of records."""
    with pytest.raises(ValueError, match='limit must not be negative'):
        star_fix_candidates(tmp_path / 'r.jsonl', instrument='nhlorri', workers=1, limit=-1)


def test_the_limit_stops_reading_the_records(tmp_path: Path) -> None:
    """A line after the limit is never read."""
    records = tmp_path / 'r.jsonl'
    records.write_text('not json\n')
    assert star_fix_candidates(records, instrument='nhlorri', workers=1, limit=0) == ([], [])


def test_a_bundle_frame_without_a_supplementary_file_is_skipped(tmp_path: Path) -> None:
    """A missing supplementary file is an unavailable answer, not a stop."""
    row = {'image': 'N1_1', 'observation': 'ISS_000RI', 'holdings_path': '/h/calibrated/x/y.IMG'}
    assert _bundle_candidate(row, tmp_path, tmp_path) is None
