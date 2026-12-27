"""Unit tests for the Voyager DN-scale summary's exponent fit."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from util.vgiss_dn_scale.measure_dn_scale import (
    _camera_summary,
    _clipped_fit,
    _dark_pairs,
    _fit_line,
    _pair_noise,
    _quantized_variance,
    _spread_order,
    _unquantized_sigma,
    read_light_transfer,
)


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
    """A rank-deficient design has no exponent test and keeps the normalized estimate."""
    summary = _camera_summary(_fits([1.0] * 8, [9.5] * 8))
    assert summary['follows_model'] is None
    assert summary['exposure_exponent'] is None
    assert summary['k_dn_per_s_per_if_geomean_kept'] == pytest.approx(40.0, rel=0.05)


def test_the_all_frame_median_is_taken_before_any_frame_is_clipped() -> None:
    """Three frames far from the group are clipped, and the all-frame median counts them."""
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
    """The slope and the rms come from the pixels the count describes."""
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
    """Outliers that need more than ten passes leave a fit of the final kept rows."""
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


def _noise_pair(
    pixel_sigma: float, line_sigma: float, *, seed: int = 5, lines: int = 800
) -> tuple[np.ndarray, np.ndarray]:
    """Two dark RAW frames that share a level, with Gaussian pixel and line noise, digitized."""
    rng = np.random.default_rng(seed)
    level = 20.0 + 0.5 * rng.random((lines, 800))

    def frame() -> np.ndarray:
        noise = rng.normal(0.0, pixel_sigma, size=level.shape)
        line = rng.normal(0.0, line_sigma, size=(lines, 1))
        return np.round(level + noise + line).astype(np.uint8)

    return frame(), frame()


def test_quantized_variance_of_wide_noise_adds_one_twelfth() -> None:
    """Digitizing wide Gaussian noise adds the variance of a uniform rounding error."""
    assert _quantized_variance(2.0) == pytest.approx(4.0 + 1.0 / 12.0, abs=0.003)


def test_quantized_variance_of_no_noise_is_zero() -> None:
    """Digitizing noise of zero sigma gives zero variance."""
    assert _quantized_variance(0.0) == 0.0


def test_unquantized_sigma_inverts_the_quantized_variance() -> None:
    """The bisection recovers the sigma whose digitization has the given variance."""
    assert _unquantized_sigma(_quantized_variance(0.55)) == pytest.approx(0.55, abs=1e-3)


def test_pair_noise_recovers_the_pixel_sigma() -> None:
    """The difference of two noisy frames gives each frame's pixel noise before digitizing."""
    first, second = _noise_pair(0.6, 0.0)
    assert _pair_noise(first, second)['pixel_dn'] == pytest.approx(0.6, abs=0.05)


def test_pair_noise_finds_no_line_noise_when_the_lines_are_quiet() -> None:
    """Pixel noise alone gives a line component near zero."""
    first, second = _noise_pair(0.6, 0.0)
    assert _pair_noise(first, second)['line_dn'] < 0.03


def test_pair_noise_finds_the_line_sigma() -> None:
    """A per-line offset, drawn separately for each frame, appears as the line component."""
    first, second = _noise_pair(0.6, 0.4)
    assert _pair_noise(first, second)['line_dn'] == pytest.approx(0.4, abs=0.05)


def test_pair_noise_of_saturated_frames_is_empty() -> None:
    """Frames with too few usable lines give an empty result."""
    full = np.full((800, 800), 255, dtype=np.uint8)
    assert _pair_noise(full, full) == {}


def _vicar(points: int, luminance: list[float], stored: np.ndarray) -> bytes:
    """A minimal ``FICOR77``-style file: a padded header, then the 16-bit values."""
    header = (
        f'BUFSIZ=2048 NUM_DATA_PTS={points} NSAMPS_REC={stored.shape[1]} '
        f'LUM_VALUES=({",".join(str(x) for x in luminance)}) DEF_SCALE_FACTOR=1.5 '
    )
    return header.encode().ljust(2048, b' ') + stored.astype('<i2').tobytes()


def test_read_light_transfer_divides_the_stored_values_by_eight(tmp_path: Path) -> None:
    """The mean raw DN at each luminance is the stored value over the DN scale."""
    stored = np.zeros((4, 6, 3))
    stored[..., 1] = 80.0
    stored[..., 2] = 160.0
    path = tmp_path / 'FICOR77_X.CAL'
    path.write_bytes(_vicar(3, [0.0, 1.0, 2.0], stored))
    assert read_light_transfer(path)['mean_dn'] == [0.0, 10.0, 20.0]


def test_read_light_transfer_refuses_luminances_that_do_not_increase(tmp_path: Path) -> None:
    """A table whose luminances stop rising is refused, with the file named."""
    path = tmp_path / 'FICOR77_BAD.CAL'
    path.write_bytes(_vicar(3, [0.0, 2.0, 0.0], np.zeros((4, 6, 3))))
    with pytest.raises(ValueError, match=r'FICOR77_BAD\.CAL'):
        read_light_transfer(path)


def _dark_row(frame: str, directory: str) -> dict[str, Any]:
    """An index row of a low-gain dark frame of one setting."""
    return {
        'host': 'VOYAGER 1',
        'instrument': 'NARROW ANGLE CAMERA',
        'target': 'DARK',
        'gain': 'LOW',
        'edit': '1:1',
        'shutter': 'BODARK',
        'scan': '1:1',
        'volume': 'VGISS_5101',
        'filter': 'CLEAR',
        'exposure_sec': 0.48,
        'frame': frame,
        'path': Path(directory),
    }


def test_dark_pairs_count_sixty_frames_to_a_leading_clock_unit() -> None:
    """C1603059 and C1603100 are one frame (48 s) apart, so they pair across directories."""
    rows = [_dark_row('C1603059', '/a/C16030XX'), _dark_row('C1603100', '/a/C16031XX')]
    pairs = _dark_pairs(rows)[('vgiss_1_nac', '1:1')]
    assert [(f['path'], s['path']) for f, s in pairs] == [
        (Path('/a/C16030XX'), Path('/a/C16031XX'))
    ]


def test_dark_pairs_leave_out_frames_far_apart_on_the_clock() -> None:
    """Two frames one leading clock unit (60 frames, 48 minutes) apart do not pair."""
    rows = [_dark_row('C1603000', '/a/C16030XX'), _dark_row('C1603100', '/a/C16031XX')]
    assert _dark_pairs(rows) == {}


def test_dark_pairs_take_distinct_pairs_when_subsampling() -> None:
    """Thirteen candidate pairs give twelve different pairs, not repeats of an index."""
    rows = []
    for k in range(13):
        base = 16000 + 3 * k
        rows += [_dark_row(f'C{base}00', f'/a/{k}'), _dark_row(f'C{base}01', f'/a/{k}')]
    # Each volume-filter-exposure group yields one pair, so vary the exposure per pair.
    for k in range(13):
        rows[2 * k]['exposure_sec'] = rows[2 * k + 1]['exposure_sec'] = 0.48 + k
    chosen = _dark_pairs(rows)[('vgiss_1_nac', '1:1')]
    assert len({first['frame'] for first, _second in chosen}) == 12


def test_spread_order_of_thirteen_repeats_indices() -> None:
    """The order itself repeats indices, so a caller deduplicates before it limits."""
    assert len(set(_spread_order(13)[:12])) < 12
