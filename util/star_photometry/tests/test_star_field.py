"""Unit tests for the image-side star-field measurements."""

from __future__ import annotations

import math

import numpy as np
import pytest
from util.star_photometry.star_field import noise_sigma


def test_noise_floor_ignores_a_clipped_outlier() -> None:
    """A single-level background with one bright outlier takes the one-unit floor.

    The clipping rejects the 100-unit pixel and keeps only zeros, whose standard deviation is
    0, so the quantization floor sets the noise.  The floor's step comes from the kept values,
    not from the gap to the rejected outlier.
    """
    values = np.zeros(1000)
    values[0] = 100.0
    assert noise_sigma(values) == pytest.approx(1.0 / math.sqrt(12.0))
