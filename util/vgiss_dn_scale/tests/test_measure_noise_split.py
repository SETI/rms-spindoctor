"""Unit tests for the split of the Voyager dark-sky noise into frame-to-frame and fixed parts."""

from __future__ import annotations

import numpy as np
import pytest
from util.vgiss_dn_scale.measure_noise_split import (
    _robust_line,
    _terciles,
    calibrated_sigma,
    pair_sigmas,
    pattern_correlation,
    raw_and_calibrated,
    split_pair,
)

_SIZE = 800
_LEVEL = 15.0
_NOISE = 0.5
_PATTERN = 0.4


def _pattern(seed: int = 1) -> np.ndarray:
    """A fixed pixel pattern of ``_PATTERN`` DN rms, with a level that varies by line."""
    rng = np.random.default_rng(seed)
    return _LEVEL + rng.uniform(size=(_SIZE, 1)) + _PATTERN * rng.normal(size=(_SIZE, _SIZE))


def _frame(pattern: np.ndarray, seed: int) -> np.ndarray:
    """One RAW frame: the pattern plus independent noise of ``_NOISE`` DN, rounded."""
    rng = np.random.default_rng(seed)
    frame: np.ndarray = np.round(pattern + _NOISE * rng.normal(size=pattern.shape))
    return frame


@pytest.fixture(scope='module')
def planted_pair() -> dict[str, float]:
    """The sigmas of a pair of frames that share a fixed pattern."""
    pattern = _pattern()
    first, second = _frame(pattern, 2), _frame(pattern, 3)
    return pair_sigmas(split_pair(first, second, first, second))


def test_the_pair_difference_recovers_the_frame_to_frame_noise(
    planted_pair: dict[str, float],
) -> None:
    """The difference of the two frames cancels the pattern and leaves the planted noise."""
    assert planted_pair['frame_to_frame_dn'] == pytest.approx(_NOISE, rel=0.03)


def test_the_doubly_differenced_pair_agrees_for_uncorrelated_noise(
    planted_pair: dict[str, float],
) -> None:
    """Noise uncorrelated between neighbors gives the same sigma both ways."""
    assert planted_pair['frame_to_frame_h_dn'] == pytest.approx(_NOISE, rel=0.03)


def test_the_single_frame_estimator_holds_the_pattern_too(planted_pair: dict[str, float]) -> None:
    """One frame's neighbor differences see the noise and the pattern in quadrature."""
    assert planted_pair['single_frame_dn'] == pytest.approx(np.hypot(_NOISE, _PATTERN), rel=0.03)


def test_the_fixed_pattern_is_the_difference_of_the_two(planted_pair: dict[str, float]) -> None:
    """The fixed-pattern sigma recovers the planted pattern."""
    assert planted_pair['fixed_pattern_dn'] == pytest.approx(_PATTERN, rel=0.08)


def test_frames_that_share_a_pattern_correlate_by_its_share() -> None:
    """The correlation of two frames' differences is the pattern's share of their variance."""
    pattern = _pattern()
    share = _PATTERN**2 / (_PATTERN**2 + _NOISE**2 + 1.0 / 12.0)
    assert pattern_correlation(_frame(pattern, 2), _frame(pattern, 3)) == pytest.approx(
        share, abs=0.02
    )


def test_frames_with_independent_patterns_do_not_correlate() -> None:
    """Two frames that share no pattern correlate by about 0."""
    assert abs(pattern_correlation(_frame(_pattern(1), 2), _frame(_pattern(4), 3))) < 0.02


def test_a_calibration_that_removes_the_pattern_lowers_the_calibrated_noise() -> None:
    """A CALIB product with the pattern subtracted reads only the frame-to-frame noise."""
    pattern = _pattern()
    raw = _frame(pattern, 2)
    dn_per_if, if_scale = 200.0, 1.0e-5
    counts = np.round((raw - pattern) / dn_per_if / if_scale)
    result = raw_and_calibrated(raw, raw, counts, if_scale=if_scale, dn_per_if=dn_per_if)
    var_calibrated = result['var_calibrated'] / 2.0 - 1.0 / 12.0
    assert np.sqrt(var_calibrated) == pytest.approx(_NOISE, rel=0.05)
    assert result['var_raw'] > result['var_calibrated'] * 1.4


def test_the_level_terciles_hold_each_frame_once() -> None:
    """Quantized levels tied with a bin edge are each counted once."""
    level = [10.0, 10.0, 10.0, 11.0, 11.0, 11.0, 11.0, 11.0, 12.0, 12.0, 13.0, 13.0]
    bins = _terciles(level, {'raw_dn': [0.5] * len(level)})
    assert [b['count'] for b in bins] == [3, 5, 4]


def test_the_variance_line_follows_the_trend_past_a_frame_far_off_it() -> None:
    """Variances on a line of slope 0.01, with one frame 1 DN^2 above it, give a slope of 0.01."""
    level = [10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0]
    variance = [0.2 + 0.01 * x for x in level]
    variance[3] += 1.0
    assert _robust_line(level, variance)['per_dn'] == pytest.approx(0.01)


def test_a_frame_to_frame_line_noise_does_not_hide_the_fixed_pattern() -> None:
    """A pattern of 0.3 DN under 0.5 DN pixel and 0.34 DN line noise is recovered.

    The pair difference with only its patch mean removed keeps each frame's line offsets, which
    the single-frame neighbor difference cancels; comparing the two reads 0.
    """
    rng = np.random.default_rng(5)
    pattern = _LEVEL + 0.3 * rng.normal(size=(_SIZE, _SIZE))
    first, second = (
        np.round(
            pattern + 0.5 * rng.normal(size=pattern.shape) + 0.34 * rng.normal(size=(_SIZE, 1))
        )
        for _ in range(2)
    )
    sigmas = pair_sigmas(split_pair(first, second, first, second))
    assert sigmas['fixed_pattern_dn'] == pytest.approx(0.3, rel=0.1)


def test_the_rounding_correction_follows_the_frame_own_dn_scale() -> None:
    """A frame calibrated at 509 DN per I/F against a modeled 207 keeps its CALIB noise.

    One raw DN is then 207 / 509 calibrated DN, so removing a whole 1/12 DN^2 of rounding
    reads 0 for 0.5 DN of raw noise.
    """
    rng = np.random.default_rng(6)
    raw = np.round(_LEVEL + _NOISE * rng.normal(size=(_SIZE, _SIZE)))
    modeled, fitted, if_scale = 207.0, 509.0, 1.0e-7
    counts = (raw - _LEVEL) / fitted / if_scale
    result = raw_and_calibrated(raw, raw, counts, if_scale=if_scale, dn_per_if=modeled)
    sigma = calibrated_sigma(result['var_calibrated'], dn_per_if=modeled, fitted_dn_per_if=fitted)
    assert sigma == pytest.approx(_NOISE * modeled / fitted, rel=0.05)
