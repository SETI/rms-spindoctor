"""Unit tests for the Voyager DN-scale summary's exponent fit."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from util.vgiss_dn_scale.measure_dn_scale import _camera_summary, _geomed_sky_if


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
            'sky_pixels': 0,
        }
        for index, (t, r) in enumerate(zip(exposures, sun_au, strict=True))
    ]


def test_frames_at_one_exposure_and_distance_leave_the_exponents_undetermined() -> None:
    """A rank-deficient design reports no exponent test and keeps the normalized estimate."""
    summary = _camera_summary(_fits([1.0] * 8, [9.5] * 8))
    assert summary['follows_model'] is None
    assert summary['exposure_exponent'] is None
    assert summary['k_dn_per_s_per_if_geomean_kept'] == pytest.approx(40.0, rel=0.05)


def test_the_all_frame_median_is_taken_before_any_frame_is_clipped() -> None:
    """Three frames far from the group are clipped, and the all-frame median still counts them."""
    fits = _fits([1.0] * 10, [9.5] * 10)
    values = [40.0, 41.0, 42.0, 43.0, 44.0, 45.0, 46.0, 4000.0, 4000.0, 4000.0]
    for fit, value in zip(fits, values, strict=True):
        fit['k_dn_per_if'] = value
    summary = _camera_summary(fits)
    assert summary['frames_kept'] == 7
    assert summary['k_dn_per_s_per_if_median_all'] == pytest.approx(44.5)


def test_frames_spanning_exposure_and_distance_fit_the_exponents() -> None:
    """A full-rank design fits both exponents near 1."""
    exposures = [0.5, 1.0, 2.0, 4.0, 0.5, 1.0, 2.0, 4.0]
    sun_au = [9.0, 9.0, 9.0, 9.0, 10.0, 10.0, 10.0, 10.0]
    summary = _camera_summary(_fits(exposures, sun_au))
    assert summary['exposure_exponent'] == pytest.approx(1.0, abs=0.05)
    assert summary['follows_model'] is True


_GEOMED_LABEL = """PDS_VERSION_ID = PDS3
RECORD_TYPE = FIXED_LENGTH
RECORD_BYTES = 2000
^IMAGE = ("C0000001_GEOMED.IMG", 1)
OBJECT = IMAGE
  LINES = 1000
  LINE_SAMPLES = 1000
  REFLECTANCE_SCALING_FACTOR = 1.0E-4
END_OBJECT = IMAGE
END
"""


def _write_geomed(directory: Path, if_values: np.ndarray) -> None:
    """Write a 1000 by 1000 GEOMED product whose pixels hold ``if_values`` in I/F."""
    (directory / 'C0000001_GEOMED.LBL').write_text(_GEOMED_LABEL)
    counts = np.round(if_values / 1.0e-4).astype('<i2')
    counts.tofile(directory / 'C0000001_GEOMED.IMG')


def test_a_frame_the_target_fills_has_no_sky_level(tmp_path: Path) -> None:
    """A 0.4 I/F target over the interior, with 2000 dark pixels, leaves too few under the floor."""
    values = np.full((1000, 1000), 0.4)
    values[:, :100] = 0.001
    values[100:120, 100:200] = 0.02
    _write_geomed(tmp_path, values)
    sky, pixels = _geomed_sky_if(tmp_path, 'C0000001', 0.05)
    assert sky is None
    assert pixels == 2000


def test_the_sky_is_the_median_of_the_pixels_under_the_floor(tmp_path: Path) -> None:
    """A frame with a 0.002 I/F sky and a 0.4 I/F target reads the sky alone."""
    values = np.full((1000, 1000), 0.002)
    values[400:700, 400:700] = 0.4
    _write_geomed(tmp_path, values)
    sky, pixels = _geomed_sky_if(tmp_path, 'C0000001', 0.05)
    assert sky == pytest.approx(0.002, abs=1.0e-9)
    assert pixels == 800 * 800 - 300 * 300
