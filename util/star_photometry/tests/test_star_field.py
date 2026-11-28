"""Unit tests for the image-side star-field measurements."""

from __future__ import annotations

import math

import numpy as np
import pytest
from util.star_photometry.star_field import noise_sigma


def test_noise_floor_ignores_a_clipped_outlier() -> None:
    """A single-level background with one bright outlier takes the one-unit floor.

    The clipping rejects the 100-unit pixel and keeps only zeros, whose standard deviation is
    0, so the quantization floor sets the noise.  The gap to the rejected outlier is 100
    units, and the step is at most one unit.
    """
    values = np.zeros(1000)
    values[0] = 100.0
    assert noise_sigma(values) == pytest.approx(1.0 / math.sqrt(12.0))


def test_noise_floor_step_comes_from_rejected_values_too() -> None:
    """A sparse kept background takes its step from the one-unit gaps of rejected values.

    A sky annulus crossing the edge of the data holds 339 zeros and one 3, which the clipping
    keeps, and a neighboring source at 9-17 units, which it rejects.  The kept values alone
    are 3 units apart, but the rejected ones show the step is one unit.
    """
    counts = {0.0: 339, 3.0: 1, 9.0: 3, 11.0: 10, 12.0: 10, 13.0: 21, 14.0: 3, 15.0: 4}
    counts |= {16.0: 5, 17.0: 1}
    values = np.repeat(list(counts), list(counts.values()))
    assert noise_sigma(values) == pytest.approx(1.0 / math.sqrt(12.0))
