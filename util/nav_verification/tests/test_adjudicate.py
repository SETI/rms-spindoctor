"""Unit tests for the symmetric star adjudication's measurements and rules."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from util.nav_verification.adjudicate import (
    ANSWER_WRONG,
    NOT_ADJUDICABLE,
    TRUTH_WRONG,
    Peak,
    Star,
    credit,
    highpass,
    measure_peak,
    run_files,
    stars_from_log,
    truth_offset,
    verdict,
)
from util.nav_verification.benchmark_truth import Candidate, ra_dec_from_vector
from util.nav_verification.pertech import axis_matrix
from util.nav_verification.split_frames import Placed

STAR_LINE = (
    '2026-10-27 15:55:30.034 |---| INFO |   Star  ucac4/104350208 U   904.310+/-  0.578 '
    'V   344.770+/-  0.068 VMAG 10.125 JBMAG 10.889 JVMAG 10.292 SCLASS  G0 TEMP   5920 CONFLICT '
)

GOOD = Peak(v=0.0, u=0.0, snr=20.0, pixels_over_5_sigma=5)


def star_image(v: float, u: float) -> np.ndarray:
    """A noisy image holding one Gaussian star centered at a navigator pixel position.

    Parameters:
        v: The star's line, navigator pixel coordinates.
        u: Its sample.
    """
    rng = np.random.default_rng(1)
    gv, gu = np.mgrid[0:64, 0:64] + 0.5
    star = 500.0 * np.exp(-((gv - v) ** 2 + (gu - u) ** 2) / (2 * 1.0**2))
    return np.asarray(star + rng.normal(0.0, 1.0, star.shape))


def test_a_star_line_is_read() -> None:
    """The predicted position is read with sample first in the log."""
    assert stars_from_log([STAR_LINE])[0].v == pytest.approx(344.77)


def test_the_final_list_header_is_not_a_star() -> None:
    """Only star lines become stars."""
    assert stars_from_log(['Final star list (total 97):']) == []


def test_a_ring_star_is_flagged() -> None:
    """A star over a ring is marked so it is not counted."""
    assert stars_from_log([STAR_LINE + 'RING: A'])[0].on_ring


def test_a_peak_is_centered_in_navigator_coordinates() -> None:
    """The centroid comes back where the star was drawn."""
    hp, noise = highpass(star_image(30.3, 31.7))
    peak = measure_peak(hp, noise, 30.0, 32.0)
    assert peak is not None
    assert math.hypot(peak.v - 30.3, peak.u - 31.7) < 0.1


def test_a_window_off_the_image_finds_nothing() -> None:
    """A star predicted at the edge is not measured."""
    hp, noise = highpass(star_image(30.0, 30.0))
    assert measure_peak(hp, noise, 2.0, 30.0) is None


def test_a_star_at_the_answer_credits_the_answer() -> None:
    """A peak within the agreement distance of the run's answer counts for it."""
    star = Star('1', 10.0, 10.0, 9.0, on_ring=False)
    at_answer = Peak(v=13.0, u=10.0, snr=20.0, pixels_over_5_sigma=5)
    counts = credit([star], [at_answer], [None], answer=(3.0, 0.0), truth=(0.0, 0.0))
    assert counts == (1, 0)


def test_a_star_at_the_truth_credits_the_truth() -> None:
    """The window at the truth finds what the window at the answer cannot."""
    star = Star('1', 10.0, 10.0, 9.0, on_ring=False)
    at_truth = Peak(v=10.1, u=10.0, snr=20.0, pixels_over_5_sigma=5)
    counts = credit([star], [None], [at_truth], answer=(30.0, 0.0), truth=(0.0, 0.0))
    assert counts == (0, 1)


def test_a_star_for_both_answers_is_counted_for_both() -> None:
    """Evidence for each hypothesis is not decided by looking at the answer first."""
    star = Star('1', 10.0, 10.0, 9.0, on_ring=False)
    at_answer = Peak(v=13.0, u=10.0, snr=20.0, pixels_over_5_sigma=5)
    at_truth = Peak(v=10.1, u=10.0, snr=20.0, pixels_over_5_sigma=5)
    counts = credit([star], [at_answer], [at_truth], answer=(3.0, 0.0), truth=(0.0, 0.0))
    assert counts == (1, 1)


def test_a_ring_star_is_not_counted() -> None:
    """A star over a ring could be ring structure."""
    star = Star('1', 0.0, 0.0, 9.0, on_ring=True)
    assert credit([star], [GOOD], [GOOD], answer=(0.0, 0.0), truth=(5.0, 5.0)) == (0, 0)


def test_a_faint_peak_is_not_counted() -> None:
    """A peak below the signal-to-noise floor proves nothing."""
    star = Star('1', 0.0, 0.0, 9.0, on_ring=False)
    faint = Peak(v=0.0, u=0.0, snr=3.0, pixels_over_5_sigma=5)
    assert credit([star], [faint], [None], answer=(0.0, 0.0), truth=(5.0, 5.0)) == (0, 0)


def test_two_stars_for_the_answer_find_the_truth_wrong() -> None:
    """Two agreeing stars and none for the truth decide it."""
    assert verdict(2, 0) == TRUTH_WRONG


def test_two_stars_for_the_truth_find_the_answer_wrong() -> None:
    """The symmetric case."""
    assert verdict(1, 2) == ANSWER_WRONG


def test_one_star_decides_nothing() -> None:
    """A single star is not enough."""
    assert verdict(1, 0) == NOT_ADJUDICABLE


def test_truth_offset_moves_the_answer_onto_the_truth() -> None:
    """The truth's offset, put through the axis map, cancels where the truth sits."""
    angle = 4.0 * 6.0e-6
    ra, dec = ra_dec_from_vector(np.array([math.sin(angle), 0.0, math.cos(angle)]))
    frame = Placed(
        Candidate(
            'N1', 'Cassini NAC', 'coiss', 'NAC', 'V', 'O', '/h/N1.IMG', ra, dec, 6.0, '-u,-v', 's'
        ),
        'cell',
    )
    offset = truth_offset([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], frame)
    moved = np.array([4.0, 0.0]) + axis_matrix('-u,-v') @ np.array(offset)
    assert np.hypot(*moved) == pytest.approx(0.0, abs=1e-6)


def test_a_frame_with_one_document_and_one_log_is_found(tmp_path: Path) -> None:
    """The run's log belongs to the run's document."""
    (tmp_path / 'logs').mkdir()
    (tmp_path / 'N1_metadata.json').write_text('{}')
    (tmp_path / 'logs' / 'N1_a.log').write_text('')
    assert run_files(tmp_path, 'N1') == (
        tmp_path / 'N1_metadata.json',
        tmp_path / 'logs' / 'N1_a.log',
    )


def test_a_frame_with_two_logs_is_not_matched(tmp_path: Path) -> None:
    """Nothing says which of two logs produced the document."""
    (tmp_path / 'logs').mkdir()
    (tmp_path / 'N1_metadata.json').write_text('{}')
    (tmp_path / 'logs' / 'N1_a.log').write_text('')
    (tmp_path / 'logs' / 'N1_b.log').write_text('')
    assert run_files(tmp_path, 'N1') is None
