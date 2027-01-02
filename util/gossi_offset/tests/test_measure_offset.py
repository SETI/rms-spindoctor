"""Unit tests for the Galileo SSI zero-exposure offset measurements."""

from __future__ import annotations

# The package applies its NumPy SIMD pin on import, so it comes before NumPy.
import tests  # noqa: F401  # isort: skip

import math

import numpy as np
import pytest
from util.gossi_offset.measure_offset import (
    block_map,
    centered_rms,
    column_slope,
    fit_joint_readout_dark,
    fit_readout_dark,
    gain_e_per_dn,
    line_fraction,
    line_profile,
    line_ramp,
    trimmed_mean,
)

_SIZE = 800


def _ramp_frame(amplitude: float, exponent: float, level: float) -> np.ndarray:
    """A frame whose every line holds ``level + amplitude * x**exponent``."""
    profile = level + amplitude * line_fraction(_SIZE) ** exponent
    return np.repeat(profile[:, None], _SIZE, axis=1)


def test_gain_of_the_10k_code_is_the_catalog_state_3() -> None:
    """VICAR gain code 4 (10K) reads the catalog's 39 e-/DN of gain state 3."""
    assert gain_e_per_dn(4) == pytest.approx(39.0)


def test_trimmed_mean_leaves_out_the_extremes() -> None:
    """A spike among the values does not move the trimmed mean."""
    values = np.concatenate([np.full(200, 10.0), [500.0]])
    assert trimmed_mean(values, trim=5) == pytest.approx(10.0)


def test_line_profile_marks_a_lost_line() -> None:
    """A line read as zeros is NaN in the profile."""
    frame = np.full((_SIZE, _SIZE), 10.0)
    frame[300] = 0.0
    assert math.isnan(line_profile(frame)[300])


def test_line_ramp_skips_a_lost_line() -> None:
    """A frame that steps from 10 to 17 DN keeps its 7 DN ramp.

    The ramp holds when a line of the first block is lost.
    """
    frame = np.full((_SIZE, _SIZE), 10.0)
    frame[400:] = 17.0
    frame[40] = 0.0
    assert line_ramp(line_profile(frame)) == pytest.approx(7.0)


def test_column_slope_of_a_falling_frame() -> None:
    """A frame falling by 1 DN per 760 samples gives a slope of -1 DN across the span."""
    columns = 10.0 - np.arange(_SIZE) / 760.0
    frame = np.repeat(columns[None, :], _SIZE, axis=0)
    assert column_slope(frame) == pytest.approx(-1.0)


def test_block_map_clips_a_spike() -> None:
    """A hot pixel in a block of noise does not raise the block's mean."""
    rng = np.random.default_rng(1)
    frame = 10.0 + rng.normal(0.0, 1.0, size=(100, 100))
    frame[10, 10] = 250.0
    assert block_map(frame)[0, 0] == pytest.approx(10.0, abs=0.1)


def test_centered_rms_ignores_nan() -> None:
    """NaN cells drop out of the rms about the median."""
    values = np.array([1.0, -1.0, 1.0, -1.0, np.nan])
    assert centered_rms(values) == pytest.approx(1.0)


def test_fit_readout_dark_recovers_the_exponent() -> None:
    """The fit of a noise-free power-law profile returns its exponent."""
    profile = _ramp_frame(150.0, 0.33, 300.0)[:, 0]
    assert fit_readout_dark(profile)['nonlinear'] == pytest.approx(0.33, abs=1e-4)


def test_joint_fit_shares_the_amplitude() -> None:
    """Two profiles of one power law at different levels give its amplitude."""
    profiles = [_ramp_frame(150.0, 0.33, level)[:, 0] for level in (280.0, 540.0)]
    assert fit_joint_readout_dark(profiles)['amplitude_e'] == pytest.approx(150.0, abs=1e-3)
