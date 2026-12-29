"""Unit tests for the Voyager sky-noise, sky-level, and banding estimators."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from util.vgiss_dn_scale.measure_sky import (
    GRID_START_PX,
    PATCH_PX,
    RUN_PATCHES,
    _noise_entry,
    averaged_power_median_fraction,
    banding_summary,
    dark_patches,
    dark_strips,
    is_dark_patch,
    paired_difference_variances,
    sigma_from_pair_variance,
    tercile_bins,
    usable_mask,
)

_SIZE = 800


def _sky(sigma: float = 0.8, level: float = 12.3, seed: int = 1) -> np.ndarray:
    """A flat RAW sky of the given level, with Gaussian noise rounded to integer DN."""
    rng = np.random.default_rng(seed)
    return np.round(level + sigma * rng.normal(size=(_SIZE, _SIZE)))


def _grid_origin() -> int:
    """The first line and sample of the patch grid."""
    return GRID_START_PX


def test_sheppard_sigma_recovers_a_planted_noise_through_rounding() -> None:
    """The variance of adjacent differences minus 1/12 DN^2 gives the planted sigma."""
    block = _sky(0.8)
    var_h, _ = paired_difference_variances(block)
    sheppard, _ = sigma_from_pair_variance(var_h)
    assert sheppard == pytest.approx(0.8, rel=0.03)


def test_exact_sigma_recovers_a_planted_noise_below_half_a_step() -> None:
    """The exact inversion is right where the Sheppard correction is not."""
    rng = np.random.default_rng(6)
    block = np.round(12.0 + rng.uniform(size=(_SIZE, 1)) + 0.4 * rng.normal(size=(_SIZE, _SIZE)))
    var_h, _ = paired_difference_variances(block)
    sheppard, exact = sigma_from_pair_variance(var_h)
    assert exact == pytest.approx(0.4, rel=0.05)
    assert abs(sheppard - 0.4) > abs(exact - 0.4)


def test_the_vertical_difference_sees_a_line_offset_the_horizontal_one_cancels() -> None:
    """A per-line offset adds to the vertical variance and leaves the horizontal one."""
    rng = np.random.default_rng(4)
    block = _sky(0.8) + np.round(2.0 * rng.normal(size=(_SIZE, 1)))
    var_h, var_v = paired_difference_variances(block)
    assert sigma_from_pair_variance(var_h)[0] == pytest.approx(0.8, rel=0.03)
    assert var_v > 3.0 * var_h


def test_a_pair_variance_with_no_noise_gives_zero_sigma() -> None:
    """A constant block has no noise, by either estimate."""
    assert sigma_from_pair_variance(0.0) == (0.0, 0.0)


def test_a_flat_sky_patch_is_dark_sky() -> None:
    """A flat, usable patch near zero calibrated DN is dark sky."""
    raw = _sky()
    usable = usable_mask(raw, raw, np.zeros_like(raw))
    origin = _grid_origin()
    assert is_dark_patch(raw, usable, np.zeros_like(raw), origin, origin)


def test_a_patch_on_a_body_is_refused() -> None:
    """A patch whose calibrated level is far from zero is not dark sky."""
    raw = _sky()
    usable = usable_mask(raw, raw, np.zeros_like(raw))
    body = np.full_like(raw, 40.0)
    origin = _grid_origin()
    assert not is_dark_patch(raw, usable, body, origin, origin)


def test_a_patch_across_a_body_edge_is_refused() -> None:
    """A patch half on a faint body fails the flatness test though its median is near zero."""
    raw = _sky()
    origin = _grid_origin()
    raw[origin : origin + PATCH_PX, origin + 20 : origin + PATCH_PX] += 4.0
    usable = usable_mask(raw, raw, np.zeros_like(raw))
    assert not is_dark_patch(raw, usable, np.zeros_like(raw), origin, origin)


def test_a_patch_on_a_reseau_mark_is_refused() -> None:
    """A patch where the cleaned product differs from the raw one is not dark sky."""
    raw = _sky()
    cleaned = raw.copy()
    origin = _grid_origin()
    cleaned[origin + 10 : origin + 14, origin + 10 : origin + 14] += 9.0
    usable = usable_mask(raw, cleaned, np.zeros_like(raw))
    assert not is_dark_patch(raw, usable, np.zeros_like(raw), origin, origin)


def test_the_halo_of_an_edited_mark_is_left_out_of_the_neighbor_patch() -> None:
    """A patch that touches the margin around an edit is refused."""
    raw = _sky()
    cleaned = raw.copy()
    origin = _grid_origin()
    cleaned[origin + 5, origin + PATCH_PX + 1] += 9.0
    usable = usable_mask(raw, cleaned, np.zeros_like(raw))
    assert not is_dark_patch(raw, usable, np.zeros_like(raw), origin, origin)


def test_a_star_in_a_patch_is_refused() -> None:
    """A cluster of bright pixels makes the patch an outlier and refuses it."""
    raw = _sky()
    origin = _grid_origin()
    raw[origin + 7 : origin + 12, origin + 9 : origin + 14] += 30.0
    usable = usable_mask(raw, raw, np.zeros_like(raw))
    assert not is_dark_patch(raw, usable, np.zeros_like(raw), origin, origin)


def test_a_lone_hot_pixel_leaves_the_patch_dark_sky() -> None:
    """One hot pixel is clipped out of the noise and does not refuse the patch."""
    raw = _sky()
    origin = _grid_origin()
    raw[origin + 7, origin + 9] += 30.0
    usable = usable_mask(raw, raw, np.zeros_like(raw))
    assert is_dark_patch(raw, usable, np.zeros_like(raw), origin, origin)


def test_a_lone_hot_pixel_does_not_change_the_pair_variance() -> None:
    """The clipped variance of adjacent differences ignores a single hot pixel."""
    clean = _sky()[:32, :32]
    hot = clean.copy()
    hot[7, 9] += 30.0
    assert paired_difference_variances(hot)[0] == pytest.approx(
        paired_difference_variances(clean)[0], rel=0.02
    )


def test_a_clean_sky_has_every_patch_of_the_grid() -> None:
    """Every patch of a flat sky is dark sky."""
    raw = _sky()
    usable = usable_mask(raw, raw, np.zeros_like(raw))
    assert len(dark_patches(raw, usable, np.zeros_like(raw))) == 24 * 24


def _profiles(amplitude: float, count: int = 40, seed: int = 2) -> list[np.ndarray]:
    """Column-mean profiles of 32-line strips: pixel noise 0.8 DN plus a planted 8-pixel band."""
    rng = np.random.default_rng(seed)
    columns = np.arange(RUN_PATCHES * PATCH_PX)
    return [
        amplitude * np.cos(2 * np.pi * columns / 8.0 + rng.uniform(0, 2 * np.pi))
        + 0.8 / np.sqrt(PATCH_PX) * rng.normal(size=columns.size)
        for _ in range(count)
    ]


def _columns(count: int) -> list[int]:
    """The first raw column of ``count`` strips that all start at the grid's first column."""
    return [GRID_START_PX] * count


def _own_frames(count: int) -> list[int]:
    """The frames of ``count`` strips that each come from a frame of their own."""
    return list(range(count))


def test_the_column_spectrum_recovers_a_planted_eight_pixel_band() -> None:
    """A planted band of 0.25 DN is recovered through random phases."""
    summary = banding_summary(_profiles(0.25), _columns(40), _own_frames(40))
    assert summary['amplitude_dn'] == pytest.approx(0.25, rel=0.1)
    assert summary['peak_frequency_cycles_per_px'] == pytest.approx(0.125, abs=0.003)


def test_the_column_spectrum_recovers_a_band_of_fixed_phase_coherently() -> None:
    """Strips that share a phase give the same amplitude from the coherent average."""
    columns = np.arange(RUN_PATCHES * PATCH_PX)
    rng = np.random.default_rng(3)
    profiles = [
        0.25 * np.cos(2 * np.pi * columns / 8.0)
        + 0.8 / np.sqrt(PATCH_PX) * rng.normal(size=columns.size)
        for _ in range(40)
    ]
    summary = banding_summary(profiles, _columns(40), _own_frames(40))
    assert summary['coherent_amplitude_dn'] == pytest.approx(0.25, rel=0.1)


def test_the_coherent_average_aligns_strips_that_start_at_different_columns() -> None:
    """A detector-fixed band off the 1/32 grid survives strips 32 columns apart.

    A 0.25 DN sinusoid at 0.12109375 cycles per pixel, fixed to the raw columns, turns by an
    eighth of a cycle from one strip to the next, so 16 strips averaged as if each began at
    column 0 cancel it.
    """
    frequency = 0.12109375
    width = RUN_PATCHES * PATCH_PX
    starts = [GRID_START_PX + 32 * k for k in range(16)]
    profiles = [0.25 * np.cos(2 * np.pi * frequency * (x + np.arange(width))) for x in starts]
    summary = banding_summary(profiles, starts, _own_frames(16))
    assert summary['coherent_amplitude_dn'] == pytest.approx(0.25, rel=0.05)


def test_a_faint_band_in_many_strips_stands_above_the_averaged_floor() -> None:
    """A band of 0.012 DN in 400 strips is detected and lies under its bound.

    The mean of 400 strip powers is nearly Gaussian about the floor, so its median is the
    floor itself; reading it as an exponential median inflates the floor by about 44 percent
    and buries the band.
    """
    summary = banding_summary(_profiles(0.012, count=400, seed=42), _columns(400), _own_frames(400))
    assert summary['amplitude_dn'] == pytest.approx(0.012, rel=0.25)
    assert summary['amplitude_upper_bound_dn'] > 0.012


def test_the_bound_carries_the_scatter_a_detected_band_adds() -> None:
    """The bound's sigma matches the scatter of the peak power at a band 1.6 times the floor.

    A line of power E over a floor F gives each strip a power of variance F^2 + 2 F E; the
    noise-only F^2 understates the sigma there by about a third.
    """
    rng = np.random.default_rng(7)
    columns = np.arange(RUN_PATCHES * PATCH_PX)
    peaks, sigmas = [], []
    for _ in range(200):
        profiles = [
            0.0169 * np.cos(2 * np.pi * columns / 8.0 + rng.uniform(0, 2 * np.pi))
            + 0.8 / np.sqrt(PATCH_PX) * rng.normal(size=columns.size)
            for _ in range(50)
        ]
        summary = banding_summary(profiles, _columns(50), _own_frames(50))
        floor = summary['noise_floor_amplitude_dn'] ** 2
        excess = summary['amplitude_dn'] ** 2
        peaks.append(summary['peak_power_over_floor'] * floor)
        sigmas.append((summary['amplitude_upper_bound_dn'] ** 2 - excess) / 2.0)
    assert float(np.median(sigmas)) == pytest.approx(float(np.std(peaks)), rel=0.1)


def test_the_scatter_of_the_mean_power_counts_frames_not_strips() -> None:
    """Strips that repeat their frame's noise scatter as their frames do.

    Twenty frames of ten identical strips each give the mean power of 20 independent powers,
    whose standard deviation is the floor over the root of 20; counting the 200 strips as
    independent gives the root of 200 and a bound and a detection that are too tight.  The
    frames' noise levels differ by a factor of 3, which raises the scatter further.
    """
    rng = np.random.default_rng(11)
    width = RUN_PATCHES * PATCH_PX
    ratios = []
    for _ in range(40):
        profiles, frames = [], []
        for frame in range(20):
            noise = (0.5 + frame / 19.0) * 0.8 / np.sqrt(PATCH_PX) * rng.normal(size=width)
            profiles += [noise] * 10
            frames += [frame] * 10
        summary = banding_summary(profiles, _columns(200), frames)
        ratios.append(summary['noise_power_sigma_over_floor'])
    # The amplitudes 0.5 to 1.5 times a common one give power floors F of their squares, and
    # sqrt(mean(F^2)) / mean(F) = 1.147 times the equal-floor scatter.
    floors = (0.5 + np.arange(20) / 19.0) ** 2
    expected = float(np.sqrt(np.mean(floors**2)) / np.mean(floors)) / np.sqrt(20.0)
    assert float(np.median(ratios)) == pytest.approx(expected, rel=0.06)


def test_the_floor_of_an_averaged_spectrum_is_the_gamma_median() -> None:
    """One power has the exponential median, ln 2; a mean of many approaches its mean."""
    assert averaged_power_median_fraction(1) == pytest.approx(np.log(2.0))
    assert averaged_power_median_fraction(400) == pytest.approx(1.0 - 1.0 / 1200.0, abs=1e-4)


def test_a_band_free_field_is_bounded_well_below_the_planted_band() -> None:
    """A field of noise alone has a bound under a tenth of a DN and no detection."""
    summary = banding_summary(_profiles(0.0), _columns(40), _own_frames(40))
    assert summary['amplitude_upper_bound_dn'] < 0.1
    assert summary['amplitude_dn'] < summary['amplitude_upper_bound_dn']


def test_no_strips_give_no_banding_summary() -> None:
    """An empty list of profiles reports zero strips."""
    assert banding_summary([], [], []) == {'strips': 0}


def test_banding_windows_follow_runs_of_dark_patches() -> None:
    """A sky with one reseau mark yields windows on the strips and runs that avoid it."""
    raw = _sky()
    cleaned = raw.copy()
    cleaned[40:44, 300:304] += 9.0
    usable = usable_mask(raw, cleaned, None)
    windows = dark_strips(raw, usable, None)
    assert len(windows) > 20
    assert all(
        not (y <= 44 and y + PATCH_PX >= 40 and x <= 304 and x + 256 >= 300) for y, x in windows
    )


_QUANTIZED_LEVELS = [10.0, 10.0, 10.0, 11.0, 11.0, 11.0, 11.0, 11.0, 12.0, 12.0, 13.0, 13.0]


def test_tercile_bins_count_a_level_tied_with_an_edge_once() -> None:
    """Quantized levels on the inner edges fall in one bin each, the upper one."""
    bins = tercile_bins(_QUANTIZED_LEVELS)
    assert sorted(i for _, _, chosen in bins for i in chosen) == list(range(12))
    assert [len(chosen) for _, _, chosen in bins] == [3, 5, 4]


def test_the_noise_terciles_hold_each_frame_once() -> None:
    """The sky-noise bins of frames with quantized sky levels add up to the frame count."""
    frames = [
        {
            'var_h': 1.5 + 0.01 * i,
            'var_v': 1.6,
            'sky_raw_dn': level,
            'exposure_sec': 1.0 + i,
            'patches': 9,
        }
        for i, level in enumerate(_QUANTIZED_LEVELS)
    ]
    bins = _noise_entry(frames)['exact_sigma_by_raw_sky_dn_tercile']
    assert sum(b['count'] for b in bins) == len(frames)


@pytest.mark.parametrize(
    'module',
    [
        'util.vgiss_dn_scale.measure_sky',
        'util.vgiss_dn_scale.measure_noise_split',
        'util.vgiss_dn_scale.measure_matched_sky',
        'util.vgiss_dn_scale.measure_sky_pattern',
    ],
)
def test_the_documented_command_runs_from_the_repository_root(module: str) -> None:
    """The usage line gives the module form, which runs from the checkout's root.

    Only the installed package (``src``) is on the path, as in a checkout with the package
    installed; ``util`` is found from the working directory, as ``-m`` provides.
    """
    root = Path(__file__).resolve().parents[3]
    source = (root / (module.replace('.', '/') + '.py')).read_text()
    assert f'    python -m {module} ' in (ast.get_docstring(ast.parse(source)) or '')
    env = {**os.environ, 'PYTHONPATH': str(root / 'src')}
    done = subprocess.run(
        [sys.executable, '-m', module, '--help'],
        cwd=root,
        env=env,
        capture_output=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr.decode()
