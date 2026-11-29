"""Unit tests for the image-side star-field measurements."""

from __future__ import annotations

import math

import numpy as np
import pytest
from util.star_photometry.star_field import noise_sigma

#: The distinct values of an image whose step is one unit.
UNIT_LEVELS = np.arange(0.0, 256.0)


def test_noise_floor_ignores_a_clipped_outlier() -> None:
    """A single-level background with one bright outlier takes the image's one-unit step.

    The clipping rejects the 100-unit pixel and keeps only zeros, whose standard deviation is
    0, so the quantization floor sets the noise.  The gap to the rejected outlier is 100
    units, and the image's values are one unit apart.
    """
    values = np.zeros(1000)
    values[0] = 100.0
    assert noise_sigma(values, levels=UNIT_LEVELS) == pytest.approx(1.0 / math.sqrt(12.0))


def test_noise_floor_step_comes_from_the_image_for_a_sparse_background() -> None:
    """A kept background whose values are 3 units apart takes the image's one-unit step.

    A sky annulus crossing the edge of the data holds 339 zeros and one 3, which the clipping
    keeps, and a neighboring source at 9-17 units, which it rejects.
    """
    counts = {0.0: 339, 3.0: 1, 9.0: 3, 11.0: 10, 12.0: 10, 13.0: 21, 14.0: 3, 15.0: 4}
    counts |= {16.0: 5, 17.0: 1}
    values = np.repeat(list(counts), list(counts.values()))
    assert noise_sigma(values, levels=UNIT_LEVELS) == pytest.approx(1.0 / math.sqrt(12.0))


def test_noise_floor_step_is_the_images_step_at_the_background() -> None:
    """An image decoded through a lookup table takes its step at the background's level.

    The image's values are one unit apart below 20 and three apart from 20 up, and the
    background sits at 23, so the step is three units, not one.
    """
    levels = np.concatenate([np.arange(0.0, 20.0), np.arange(20.0, 200.0, 3.0)])
    values = np.full(1000, 23.0)
    values[0] = 26.0
    assert noise_sigma(values, levels=levels) == pytest.approx(3.0 / math.sqrt(12.0))
