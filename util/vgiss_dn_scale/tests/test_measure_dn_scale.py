"""Unit tests for the Voyager DN-scale summary's exponent fit."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from util.vgiss_dn_scale.measure_dn_scale import _camera_summary, _clipped_fit, _fit_line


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
    """A design spanning a factor of 1.4 in Sun distance fits both exponents near 1."""
    exposures = [0.5, 1.0, 2.0, 4.0, 0.5, 1.0, 2.0, 4.0]
    sun_au = [9.0, 9.0, 9.0, 9.0, 12.6, 12.6, 12.6, 12.6]
    summary = _camera_summary(_fits(exposures, sun_au))
    assert summary['exposure_exponent'] == pytest.approx(1.0, abs=0.05)
    assert summary['follows_model'] is True


def test_a_full_rank_design_with_loose_exponents_leaves_the_verdict_undetermined() -> None:
    """Frames over a 1.1 span in Sun distance fit exponents too loose to test the model."""
    exposures = [0.5, 1.0, 2.0, 4.0, 0.5, 1.0, 2.0, 4.0]
    sun_au = [9.0, 9.0, 9.0, 9.0, 9.9, 9.9, 9.9, 9.9]
    summary = _camera_summary(_fits(exposures, sun_au))
    assert summary['sun_distance_inverse_square_exponent'] is not None
    assert summary['follows_model'] is None
    assert summary['k_dn_per_s_per_if_geomean_kept'] == pytest.approx(40.0, rel=0.05)


def test_a_clip_loop_that_reaches_its_limit_returns_the_line_of_its_final_mask() -> None:
    """The slope and the rms come from the pixels the count describes, not the pass before."""
    rng = np.random.default_rng(4)
    x = np.linspace(0.0, 1.0, 400)
    y = 10.0 * x + rng.normal(0.0, 0.2, size=x.size)
    y[:20] += 40.0
    slope, _, rms, kept = _fit_line(x, y, max_iterations=1)
    keep = np.arange(x.size) >= 20
    clean_slope = np.polyfit(x[keep], y[keep], 1)[0]
    assert kept < x.size
    assert slope == pytest.approx(clean_slope, abs=0.5)
    assert rms < 1.0


def test_the_clipped_fit_describes_the_mask_it_reports() -> None:
    """Outliers that need more than ten passes still leave a fit of the final kept rows."""
    rng = np.random.default_rng(1)
    x = np.linspace(-1.0, 1.0, 60)
    design = np.column_stack([np.ones(60), x])
    target = 1.0 + 2.0 * x + 0.01 * rng.normal(size=60)
    for step in range(12):
        target[3 + 5 * step] += 3.0**step
    coef, _, keep, sigma, dof = _clipped_fit(design, target)
    refit, _, _, _ = np.linalg.lstsq(design[keep], target[keep], rcond=None)
    resid = target[keep] - design[keep] @ refit
    assert coef == pytest.approx(refit, abs=1e-12)
    assert dof == int(keep.sum()) - 2
    assert sigma == pytest.approx(float(np.sqrt(resid @ resid / dof)), rel=1e-12)
