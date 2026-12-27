"""Unit tests for the RAW-against-CLEANED despike measurement."""

from __future__ import annotations

# The package applies its NumPy SIMD pin on import, so it comes before NumPy.
import tests  # noqa: F401  # isort: skip

from pathlib import Path

import numpy as np
import pytest
from util.vgiss_dn_scale.measure_despike import (
    changed_pixels,
    feature_auc,
    fit_logistic,
    frame_reseau_mask,
    margin,
    rule_probability,
)


def test_margin_is_the_excess_over_the_larger_line_neighbor() -> None:
    """A pixel's margin is its DN less the larger of the pixels before and after it."""
    row = np.array([[10.0, 30.0, 12.0, 11.0]])
    assert margin(row)[0, 1] == 18.0


def test_margin_of_a_pixel_beside_a_brighter_one_is_negative() -> None:
    """A pixel next to a brighter one is not above both neighbors."""
    row = np.array([[10.0, 30.0, 40.0, 11.0]])
    assert margin(row)[0, 1] == -10.0


def test_margin_ignores_the_column_neighbors() -> None:
    """The rows above and below do not enter the margin."""
    image = np.array([[50.0, 50.0, 50.0], [10.0, 30.0, 12.0], [50.0, 50.0, 50.0]])
    assert margin(image)[1, 1] == 18.0


def test_changed_pixels_needs_more_than_rounding() -> None:
    """A pixel lowered by 1 DN is not changed, and one lowered by 2 DN is."""
    raw = np.array([10.0, 10.0])
    assert changed_pixels(raw, np.array([9.0, 8.0])).tolist() == [False, True]


def test_fit_logistic_recovers_the_rule() -> None:
    """Candidates drawn from a known rule give back its midpoint, width, and plateau."""
    rng = np.random.default_rng(2)
    m = rng.uniform(3.0, 15.0, size=60000)
    rule = {'p_max': 0.5, 'm50_dn': 6.0, 'width_dn': 0.8}
    changed = rng.random(m.size) < rule_probability(m, rule)
    fit = fit_logistic(m, changed)
    assert fit['m50_dn'] == pytest.approx(6.0, abs=0.15)
    assert fit['width_dn'] == pytest.approx(0.8, abs=0.1)


def test_fit_logistic_recovers_the_plateau() -> None:
    """The plateau of the fit matches the rule that drew the changes."""
    rng = np.random.default_rng(2)
    m = rng.uniform(3.0, 15.0, size=60000)
    rule = {'p_max': 0.5, 'm50_dn': 6.0, 'width_dn': 0.8}
    changed = rng.random(m.size) < rule_probability(m, rule)
    fit = fit_logistic(m, changed)
    assert fit['p_max'] == pytest.approx(0.5, abs=0.02)
    assert fit['width_dn'] == pytest.approx(0.8, abs=0.1)


def test_rule_probability_is_half_the_plateau_at_the_midpoint() -> None:
    """The rule gives half its plateau at the margin ``m50_dn``."""
    rule = {'p_max': 0.4, 'm50_dn': 5.0, 'width_dn': 1.0}
    assert float(rule_probability(np.array([5.0]), rule)[0]) == pytest.approx(0.2)


def test_feature_auc_of_a_perfect_separator_is_one() -> None:
    """A feature that ranks every changed candidate above every other has an AUC of 1."""
    feature = np.array([1.0, 2.0, 3.0, 4.0])
    assert feature_auc(feature, np.array([False, False, True, True])) == 1.0


def test_feature_auc_of_an_uninformative_feature_is_half() -> None:
    """Interleaved changed and unchanged candidates give an AUC of one half."""
    feature = np.array([1.0, 2.0, 3.0, 4.0])
    assert feature_auc(feature, np.array([True, False, False, True])) == 0.5


def test_feature_auc_gives_tied_candidates_one_half() -> None:
    """Identical features cannot separate the classes, whatever order they are listed in."""
    feature = np.full(6, 3.0)
    assert feature_auc(feature, np.array([True, True, False, False, False, True])) == 0.5


def test_frame_reseau_mask_reads_one_based_positions(tmp_path: Path) -> None:
    """A mark at line 11, sample 21 of the archive centers on array index (10, 20)."""
    (tmp_path / 'C0000000_RESLOC.TAB').write_text('1,11.0,21.0\n2,nan,nan\n3,-500.0,40.0\n')
    mask = frame_reseau_mask(tmp_path, 'C0000000')
    assert [bool(mask[10, 28]), bool(mask[10, 29])] == [True, False]
