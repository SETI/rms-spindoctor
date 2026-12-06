"""Unit tests for the star-peak pointing vote."""

from __future__ import annotations

import math

import numpy as np
import pytest
from util.star_photometry.star_field import PeakList
from util.star_photometry.star_pointing import PointingFix, _refine, find_pointing

# The offset every test plants between predicted and observed positions.
OFFSET_V, OFFSET_U = 10.0, 20.0
PLANTED = (OFFSET_V, OFFSET_U)

# A second planted offset, for a frame with two clusters.
SECOND_OFFSET = (-15.0, 30.0)


def _peak_list(peaks: list[tuple[float, float]]) -> PeakList:
    """Return peaks of equal SNR at the given positions.

    Parameters:
        peaks: Observed ``(v, u)`` of each peak, brightest first.

    Returns:
        The peak list.
    """
    return PeakList(
        v=np.array([p[0] for p in peaks]),
        u=np.array([p[1] for p in peaks]),
        snr=np.full(len(peaks), 50.0),
    )


def _fix(
    pred: list[tuple[float, float]], peaks: list[tuple[float, float]], *, min_agree: int = 3
) -> PointingFix:
    """Run the vote with settings like the measurement programs' on a 1000-pixel field.

    Parameters:
        pred: Predicted ``(v, u)`` of each star, brightest first.
        peaks: Observed ``(v, u)`` of each peak, brightest first.
        min_agree: The fewest agreeing stars an accepted fix needs.

    Returns:
        The fix.
    """
    return find_pointing(
        np.array([p[0] for p in pred]),
        np.array([p[1] for p in pred]),
        _peak_list(peaks),
        center_vu=(499.5, 499.5),
        search_px=50.0,
        vote_bin_px=1.5,
        agree_px=1.0,
        min_agree=min_agree,
        max_chance_probability=1e-3,
    )


def test_three_separate_stars_agree() -> None:
    """Three stars, each on its own peak at the planted offset, give an accepted fix."""
    pred = [(100.0, 100.0), (300.0, 100.0), (100.0, 300.0)]
    fix = _fix(pred, [(v + OFFSET_V, u + OFFSET_U) for v, u in pred])
    assert fix.accepted
    assert fix.n_agree == 3
    assert (fix.offset_v, fix.offset_u) == pytest.approx((OFFSET_V, OFFSET_U), abs=1e-9)


def test_one_peak_confirms_one_star() -> None:
    """Three predictions within a fraction of a pixel of one peak count as one agreeing star."""
    pred = [(100.0, 100.0), (100.3, 100.0), (100.0, 100.3)]
    fix = _fix(pred, [(100.1 + OFFSET_V, 100.1 + OFFSET_U)])
    assert fix.n_agree == 1
    assert not fix.accepted
    assert fix.reason == 'only 1 stars agree'


def test_refinement_continues_while_a_star_changes_peak() -> None:
    """The refinement stops when the pairs stop changing, not only the agreeing stars.

    Four stars and their peaks, offset along lines only: from a zero seed the fit moves to
    0.6 px, where the first star takes its 0.95 px peak (0.8375 px), and then to 0.8375 px,
    where the second star takes its 1.35 px peak.  The agreeing stars are the same four
    throughout, so a stop on the stars alone would end at 0.8375 px.
    """
    pred = np.array([[100.0, 100.0], [300.0, 100.0], [100.0, 300.0], [300.0, 300.0]])
    peaks = _peak_list(
        [
            (100.0, 100.0),
            (100.95, 100.0),
            (300.0, 100.0),
            (301.35, 100.0),
            (101.2, 300.0),
            (301.2, 300.0),
        ]
    )
    dv, du, _, pairs, _ = _refine(
        pred[:, 0], pred[:, 1], peaks, 0.0, 0.0, (499.5, 499.5), 1.0, search_px=50.0
    )
    assert (dv, du) == pytest.approx((1.175, 0.0), abs=1e-9)
    assert pairs == [(0, 1), (1, 3), (2, 4), (3, 5)]


def test_chance_describes_the_pairs_the_fix_keeps() -> None:
    """A final fix that keeps none of the kept tier's pairs is refused as insignificant.

    Three bright stars agree at the planted offset, the only cluster any tier sees.  Twenty
    faint stars, ranked past every tier by sixty stars far from any peak, agree 1.5 px away
    and pull the final refinement onto their own offset, which drops the bright three.
    """
    bright = [(100.0, 100.0), (100.0, 900.0), (900.0, 500.0)]
    filler = [(2000.0 + 10.0 * k, 2000.0) for k in range(57)]
    faint = [(150.0 + 700.0 * k / 19, 850.0 - 700.0 * k / 19) for k in range(20)]
    peaks = [(v + OFFSET_V, u + OFFSET_U) for v, u in bright]
    peaks += [(v + OFFSET_V + 1.5, u + OFFSET_U) for v, u in faint]
    fix = _fix(bright + filler + faint, peaks)
    assert fix.tier_agree == 3
    assert fix.tier_retained == 0
    assert not fix.accepted


def _second_tier_frame() -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Return a frame whose best-ranked tier fails the final checks and whose second passes.

    Three bright stars agree at the planted offset, the only cluster the first tier (15
    stars, 30 peaks) sees, with no other pair in its window, so its chance probability is
    the smallest.  Four fainter stars agree at ``SECOND_OFFSET``, which only the larger tiers
    see, among 48 pairs of eleven more stars with peaks placed at random in the window.

    Returns:
        The predicted star positions and the peaks, brightest first.
    """
    bright = [(100.0, 100.0), (100.0, 900.0), (900.0, 500.0)]
    filler = [(3000.0 + 200.0 * k, 3000.0) for k in range(12)]
    second = [(300.0, 300.0), (300.0, 700.0), (700.0, 300.0), (700.0, 700.0)]
    noisy = [(1500.0 + 200.0 * k, 1500.0) for k in range(11)]
    peaks = [(v + OFFSET_V, u + OFFSET_U) for v, u in bright]
    peaks += [(v + SECOND_OFFSET[0], u + SECOND_OFFSET[1]) for v, u in second]
    rng = np.random.default_rng(1271)
    while len(peaks) < 7 + 48:
        dv, du = rng.uniform(-50.0, 50.0, 2)
        # Keep each random pair off both planted offsets, so neither cluster grows.
        if min(math.hypot(dv - a, du - b) for a, b in (PLANTED, SECOND_OFFSET)) < 3.0:
            continue
        v, u = noisy[len(peaks) % len(noisy)]
        peaks.append((v + dv, u + du))
    return bright + filler + second + noisy, peaks


def test_a_lower_ranked_tier_supplies_the_fix() -> None:
    """When the best-ranked tier's final fix is refused, the next tier's accepted fix is kept.

    With four agreeing stars required, the bright three at the planted offset are refused,
    and the four fainter stars, ranked second, are accepted.
    """
    pred, peaks = _second_tier_frame()
    fix = _fix(pred, peaks, min_agree=4)
    assert fix.accepted
    assert (fix.offset_v, fix.offset_u) == pytest.approx(SECOND_OFFSET, abs=1e-9)


def test_pairs_outside_the_window_do_not_support_a_fix() -> None:
    """A cluster straddling the window's edge keeps only the pair inside it.

    One pair lies at a line offset of 49.9 px, inside the 50 px window, and three at
    50.5 px, outside it, where they did not count toward the chance probability.
    """
    pred = [(100.0, 100.0), (300.0, 100.0), (100.0, 300.0), (300.0, 300.0)]
    offsets = [49.9, 50.5, 50.5, 50.5]
    peaks = [(v + dv, u + OFFSET_U) for (v, u), dv in zip(pred, offsets, strict=True)]
    fix = _fix(pred, peaks)
    assert fix.n_agree == 1


def test_an_offset_outside_the_window_is_refused() -> None:
    """A rotated fit whose offset lies outside the window is refused.

    Five stars on one line through the field center, 400-500 px from it, are rotated by
    -0.005 rad and offset 51.95 px in line, so each pair's own offset (49.45-49.95 px) lies
    inside the 50 px window while the fit's lies outside it.
    """
    center = 499.5
    theta = -0.005
    pred = [(center, center + r) for r in (400.0, 425.0, 450.0, 475.0, 500.0)]
    peaks = [
        (center + r * math.sin(theta) + 51.95, center + r * math.cos(theta) + OFFSET_U)
        for r in (400.0, 425.0, 450.0, 475.0, 500.0)
    ]
    fix = _fix(pred, peaks)
    assert fix.reason == 'offset outside the search window'
