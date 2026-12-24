"""Unit tests for the Voyager DN-scale summary's exponent fit."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from util.vgiss_dn_scale.measure_dn_scale import _camera_summary


def _fits(exposures: list[float], sun_au: list[float]) -> list[dict[str, Any]]:
    """Return per-frame fits that follow the model ``k = 40 * t * (9.5 / r) ** 2`` with scatter."""
    rng = np.random.default_rng(3)
    return [
        {
            'frame': f'C{index}',
            'exposure_sec': t,
            'sun_au': r,
            'k_dn_per_if': 40.0 * t * (9.5 / r) ** 2 * (1.0 + 0.01 * rng.normal()),
            'system': 'SATURN',
            'sky_if': None,
        }
        for index, (t, r) in enumerate(zip(exposures, sun_au, strict=True))
    ]


def test_frames_at_one_exposure_and_distance_leave_the_exponents_undetermined() -> None:
    """A rank-deficient design reports no exponent test and keeps the normalized estimate."""
    summary = _camera_summary(_fits([1.0] * 8, [9.5] * 8))
    assert summary['follows_model'] is None
    assert summary['exposure_exponent'] is None
    assert summary['k_dn_per_s_per_if_geomean_kept'] == pytest.approx(40.0, rel=0.05)


def test_frames_spanning_exposure_and_distance_fit_the_exponents() -> None:
    """A full-rank design still fits both exponents near 1."""
    exposures = [0.5, 1.0, 2.0, 4.0, 0.5, 1.0, 2.0, 4.0]
    sun_au = [9.0, 9.0, 9.0, 9.0, 10.0, 10.0, 10.0, 10.0]
    summary = _camera_summary(_fits(exposures, sun_au))
    assert summary['exposure_exponent'] == pytest.approx(1.0, abs=0.05)
    assert summary['follows_model'] is True
