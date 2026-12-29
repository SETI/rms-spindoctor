"""Measure the Voyager sky noise, the dark-sky level, and the vidicon banding on real frames.

Usage::

    python -m util.vgiss_dn_scale.measure_sky [--out-dir DIR]

Source: the RAW, CLEANED, and CALIB products of the Voyager ISS PDS3 volumes
(``$PDS3_HOLDINGS_DIR/volumes/VGISS_*``), selected through each volume's ``INDEX.LBL`` read
with ``pdstable`` by the helpers of ``measure_dn_scale.py``: the same volume list, the same
RAW/CLEANED/CALIB pairing, and the same frames (low gain, lit shutter, one-to-one edit mode,
taken in the spread order of each camera and filter).  The archive's dark frames (target
``DARK``, shutter mode ``BODARK``) come from the same index.  The DN scale of each filter is
the committed ``results/dn_scale.json`` of ``measure_dn_scale.py``.

Dark sky.  A pixel is usable only where the RAW and CLEANED products agree (the ground
pipeline did not edit a reseau mark, dropout, or bad line there), the RAW DN is above 0 and below
the saturation margin, the CALIB count is not clipped, and the pixel is off the frame border; the
unusable pixels are grown by ``EDIT_MARGIN_PX`` so that the halo of an edited mark is left out
too.  A 32 by 32 patch is dark sky when it holds only usable pixels, its calibrated sky level is
within ``SKY_MAX_DN`` calibrated DN of zero (a lit body or ring is brighter, or is not flat), its
four quadrant medians agree with its median to ``FLAT_TOLERANCE_DN``, and at most
``MAX_OUTLIER_PIXELS`` pixels lie more than ``OUTLIER_SIGMAS`` times the patch's noise from its
median (more is a star or a blemish; a lone hot pixel or cosmic-ray hit stays in the patch and
is clipped out of the noise estimate).  A frame needs ``MIN_PATCHES`` dark patches to be used.

Sky noise.  The estimator is the difference of horizontally adjacent RAW pixels inside a dark
patch, not the difference of equal adjacent patches.  Adjacent pixels see the same sky level,
the same line offset, and nearly the same gradient, so the difference removes all three and
leaves the pixel noise; a 32 by 32 patch gives 992 pairs, and differences more than 5 standard
deviations out are clipped (iterated) so a hot pixel does not set the variance.  The variance of
the difference of two independent samples is twice the pixel variance, and each sample was
rounded to an integer DN by the 8-bit conversion, which adds a variance of 1/12 DN^2 (the step
is 1 DN, a uniform error) to each; so

    sigma^2 = var(difference) / 2 - 1 / 12.

That correction (Sheppard's) assumes the noise is wide against the step, and for a sigma below
about 0.5 DN it over-corrects.  The script therefore also inverts the exact variance of the
difference of two rounded Gaussian samples (averaged over the sky's position inside the step)
and reports both.  The exact value is the sigma meant by the simulator's read noise, since the
simulator rounds after adding the noise.  The vertical difference (adjacent lines) is kept as a
diagnostic; it also holds any per-line offset.  A frame's variance is the mean over its patches
(for a sigma under half a step the variance of the difference depends on where the sky's level
sits inside the step, and the mean over patches of scattered levels averages that out), and a
camera's value is the median over frames with a robust spread (1.4826 times the median absolute
deviation).  The dependence on the sky level is the rank correlation of a frame's sigma
with its raw sky DN and exposure, and the medians in three disjoint bins of raw sky DN
(:func:`tercile_bins`).

Sky level.  The simulator's ``calibrated_sky_dn`` is a dark-sky level in the CALIB product,
stated in raw DN: the simulator divides it by the frame's DN per unit I/F (the filter's scale
times the exposure times the inverse-square Sun-distance factor) to get the I/F of the sky.  The
measurement inverts that: the median CALIB I/F of the dark patches of a frame, times the same
DN per unit I/F of the frame.  The Sun distance is that of ``measure_dn_scale.py``.  The sky
level is signed (a dark subtraction can leave a negative residual).  A camera's value is the
median over frames, with a robust spread, and the medians by filter and the rank correlation
with exposure show any dependence.

Banding.  The coherent column component is the spectrum of the column-mean profile of a RAW
window of 32 lines by 256 columns (8 adjacent dark patches), which the code and ``sky.json``
call a strip: the mean over 32 lines drops the pixel noise by a factor of about 5.7 while a
column-coherent component stays whole.  Windows are taken greedily down each frame without
overlap, from the dark-sky patches of the lit frames, and again from the dark frames (the
readout dark of a dark frame varies by line only, which the mean over the lines of a window
leaves as a constant).  A pixel beyond the outlier limit is replaced by its patch's median
before the mean.  The profile has its straight-line fit removed and is tapered by a Hann
function; the amplitude (peak, in DN) at each frequency is twice the Fourier coefficient
normalized by the sum of the Hann weights.  A camera's power spectrum is the mean over its
strips of the squared amplitude.  One strip's noise power at a frequency is an exponential
variable, so the mean over M strips is a gamma variable of shape M and mean equal to the floor,
whose median is a fraction ``g(M)`` of that mean (``g`` rises from ln 2 at M = 1 towards 1 as M
grows, about ``1 - 1 / (3 M)``).  The noise floor is the median of the power in the reference
band (``REF_BAND``, leaving out the neighborhood of the 8-pixel line in ``REF_EXCLUDED``; the
second harmonic, at 0.25 cycles per pixel, lies above the band) divided by ``g(M)``
(:func:`averaged_power_median_fraction`).  The amplitude at the line is
``sqrt(peak power - floor)`` for the peak inside ``LINE_BAND`` and the upper bound is
``sqrt(E + 2 s)``, where ``E = max(peak power - floor, 0)`` and ``s`` is the standard deviation
of the mean power at the peak (:func:`mean_power_sigma`).  The strips come from frames of
different noise levels, and strips of one frame share its pixel pattern, so ``s`` is estimated
from the strip powers themselves with the frame as the unit: the between-frame variance of the
frames' power sums about their share of the mean.  The same estimate at each frequency of the
reference band, where no line lies, gives the scatter of the mean power under noise alone; its
median is the unit of the peak's height above the floor, ``(peak power - floor) / s0``.  A
second, coherent, estimate averages the complex coefficients over all strips first, which keeps
a line whose phase is fixed to the detector's columns and cancels one of random phase.  Each
strip starts at its own raw column ``x0``, so its coefficient at frequency f is first turned
back by ``exp(-2 pi i f x0)``, which puts every strip's phase on the frame's column grid.  The
power of that mean is again a single exponential variable, so its floor is its reference median
divided by ln 2.

Outputs, in ``--out-dir`` (default ``util/vgiss_dn_scale/results``):

* ``sky_frames.csv``: one row per frame tried, including the rejected ones with the reason.
* ``sky.json``: per camera, the three measurements with their counts and spreads.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pdsparser
from scipy import ndimage, stats
from util.vgiss_dn_scale.measure_dn_scale import (
    BORDER_PX,
    CALIB_CLIP_COUNTS,
    CAMERAS,
    REFERENCE_SUN_DISTANCE_AU,
    SATURATION_MARGIN_DN,
    _candidates,
    _furnish_ephemeris,
    _load_rows,
    _read,
    _spread_order,
    _sun_distance_au,
)

#: The side of a dark-sky patch, in pixels.
PATCH_PX = 32

#: The patch grid starts at this pixel, 6 pixels past the ``BORDER_PX`` border, and holds this
#: many patches on a side, so the grid spans pixels 16 to 784, centered on the 800-pixel frame.
GRID_START_PX = 16
GRID_PATCHES = 24


#: Unusable pixels are grown by this many pixels, to leave out the halo of an edited mark.
EDIT_MARGIN_PX = 3

#: A dark patch's calibrated sky level is within this many calibrated DN of zero.
SKY_MAX_DN = 6.0

#: A dark patch's four quadrant medians agree with its median to this many raw DN.
FLAT_TOLERANCE_DN = 1.0

#: An outlier pixel is further than this many noise sigmas (plus 1 DN) from its patch's median,
#: a dark patch has at most ``MAX_OUTLIER_PIXELS`` of them (a hot pixel or a cosmic-ray hit is
#: one; a star or a blemish is more), and a column profile replaces them by the median.
OUTLIER_SIGMAS = 6.0
MAX_OUTLIER_PIXELS = 16

#: Differences further than this many standard deviations are left out of a pair variance.
PAIR_CLIP_SIGMAS = 5.0

#: A banding window is this many adjacent dark patches wide.
RUN_PATCHES = 8

#: The fewest dark patches a frame needs to be used.
MIN_PATCHES = 8

#: The most frames tried, and the good frames wanted, for each (camera, filter) of the lit
#: frames and for each camera's dark frames.
MAX_TRIED = 40
GOOD_WANTED = 12
MAX_DARK_TRIED = 80
DARK_WANTED = 40

#: The 8-bit step, in DN.  The variance of the rounding error is ``STEP_DN ** 2 / 12``.
STEP_DN = 1.0

#: The frequency band (cycles per pixel) searched for the banding line, the band whose power
#: sets the noise floor, and the neighborhood of the line left out of that floor (the second
#: harmonic, at 0.25 cycles per pixel, lies above the band).
LINE_CYCLES_PER_PX = 0.125
LINE_BAND = (0.115, 0.135)
REF_BAND = (0.05, 0.235)
REF_EXCLUDED = ((0.105, 0.145),)

#: The zero padding of a strip's profile, as a multiple of its length.
PAD_FACTOR = 4

#: The upper bound's number of sigmas.
BOUND_SIGMAS = 2.0

#: The sample counts of the exact quantized-difference variance table.
_PHASES = 400
_LEVELS = 24

SHUTTER_DARK = 'BODARK'
TARGET_DARK = 'DARK'

FIELDS = [
    'camera',
    'kind',
    'filter',
    'system',
    'volume',
    'frame',
    'target',
    'time_utc',
    'exposure_sec',
    'sun_au',
    'status',
    'patches',
    'strips',
    'sky_raw_dn',
    'sky_if',
    'sky_cal_dn',
    'sky_cal_dn_patch_scatter',
    'sigma_sheppard_dn',
    'sigma_exact_dn',
    'sigma_vertical_dn',
]


def pair_variance_exact(sigma: float) -> float:
    """The variance of the difference of two rounded samples of one Gaussian level.

    The two samples share a level whose position inside the 1 DN step is uniform; each is
    the level plus independent Gaussian noise of ``sigma``, rounded to the nearest integer.

    Parameters:
        sigma: The Gaussian sigma before rounding, in DN.

    Returns:
        The variance of the difference, in DN squared (twice the variance of one rounded sample).
    """
    if sigma <= 0.0:
        return 0.0
    phase = (np.arange(_PHASES) + 0.5) / _PHASES
    levels = np.arange(-_LEVELS, _LEVELS + 1)
    edges = np.arange(-_LEVELS, _LEVELS + 2) - 0.5
    cdf = stats.norm.cdf((edges[None, :] - phase[:, None]) / sigma)
    prob = np.diff(cdf, axis=1)
    mean = prob @ levels
    var = prob @ levels**2 - mean**2
    return float(2.0 * var.mean())


def sigma_from_pair_variance(var_diff: float) -> tuple[float, float]:
    """The pixel sigma from the variance of an adjacent-sample difference, two ways.

    Parameters:
        var_diff: The variance of the difference of adjacent samples, in DN squared.

    Returns:
        The Sheppard-corrected sigma, ``sqrt(var / 2 - 1 / 12)``, and the exact sigma that
        reproduces the variance through :func:`pair_variance_exact`; each is 0 where the
        variance is too small to hold any noise.
    """
    sheppard = math.sqrt(max(var_diff / 2.0 - STEP_DN**2 / 12.0, 0.0))
    if var_diff <= 0.0:
        return sheppard, 0.0
    low, high = 0.0, 8.0
    if pair_variance_exact(high) < var_diff:
        return sheppard, high
    for _ in range(40):
        mid = 0.5 * (low + high)
        if pair_variance_exact(mid) < var_diff:
            low = mid
        else:
            high = mid
    return sheppard, 0.5 * (low + high)


def usable_mask(raw: np.ndarray, cleaned: np.ndarray, counts: np.ndarray | None) -> np.ndarray:
    """The pixels farther than the edit margin from every edit, dropout, clip, and the border.

    Parameters:
        raw: The RAW DN image.
        cleaned: The CLEANED DN image.
        counts: The CALIB counts, or None for a dark frame, which has no usable calibration.

    Returns:
        True where the pixel and its neighbors within ``EDIT_MARGIN_PX`` are usable.
    """
    bad = (raw != cleaned) | (raw <= 0) | (raw >= SATURATION_MARGIN_DN)
    if counts is not None:
        bad |= np.abs(counts) >= CALIB_CLIP_COUNTS
    bad[:BORDER_PX] = bad[-BORDER_PX:] = True
    bad[:, :BORDER_PX] = bad[:, -BORDER_PX:] = True
    grown = ndimage.binary_dilation(bad, structure=np.ones((3, 3), bool), iterations=EDIT_MARGIN_PX)
    return np.asarray(~grown)


def _clipped_variance(values: np.ndarray) -> float:
    """The variance of the values with iterated clipping of the differences' tails.

    The values are clipped at ``PAIR_CLIP_SIGMAS`` times their own standard deviation for
    three passes, so a single hot pixel (two large differences) does not set the variance.
    """
    kept = values.ravel()
    for _ in range(3):
        sigma = float(np.std(kept))
        kept = values.ravel()[np.abs(values.ravel() - np.mean(kept)) <= PAIR_CLIP_SIGMAS * sigma]
    return float(np.var(kept))


def paired_difference_variances(block: np.ndarray) -> tuple[float, float]:
    """The variance of the horizontal and the vertical adjacent-pixel differences.

    The tails of each set of differences are clipped (:func:`_clipped_variance`).

    Parameters:
        block: A 2-D block of RAW DN.

    Returns:
        The variance of the differences of horizontally adjacent pixels and of vertically
        adjacent pixels, in DN squared.
    """
    return _clipped_variance(np.diff(block, axis=1)), _clipped_variance(np.diff(block, axis=0))


def outlier_limit(block: np.ndarray) -> tuple[float, float]:
    """The block's median and the distance from it beyond which a pixel is an outlier."""
    var_h, _ = paired_difference_variances(block)
    return float(np.median(block)), OUTLIER_SIGMAS * math.sqrt(max(var_h / 2.0, 0.0)) + 1.0


def is_dark_patch(
    raw: np.ndarray, usable: np.ndarray, sky_dn: np.ndarray | None, y: int, x: int
) -> bool:
    """Whether the patch with its corner at (y, x) is dark sky.

    Parameters:
        raw: The RAW DN image.
        usable: The usable-pixel mask of :func:`usable_mask`.
        sky_dn: The calibrated frame in calibrated DN (I/F times the frame's DN per unit
            I/F), or None for a dark frame.
        y: The patch's first line.
        x: The patch's first sample.

    Returns:
        True when the patch holds only usable pixels, sits near zero calibrated DN, is
        flat, and holds at most ``MAX_OUTLIER_PIXELS`` outlier pixels.
    """
    window = (slice(y, y + PATCH_PX), slice(x, x + PATCH_PX))
    if not usable[window].all():
        return False
    block = raw[window]
    if sky_dn is not None and abs(float(np.median(sky_dn[window]))) > SKY_MAX_DN:
        return False
    half = PATCH_PX // 2
    median = float(np.median(block))
    for quadrant in (
        block[:half, :half],
        block[:half, half:],
        block[half:, :half],
        block[half:, half:],
    ):
        if abs(float(np.median(quadrant)) - median) > FLAT_TOLERANCE_DN:
            return False
    _, limit = outlier_limit(block)
    return int(np.count_nonzero(np.abs(block - median) > limit)) <= MAX_OUTLIER_PIXELS


def dark_patches(
    raw: np.ndarray, usable: np.ndarray, sky_dn: np.ndarray | None
) -> list[tuple[int, int]]:
    """The corners of the dark-sky patches of the frame's grid, in line then sample order."""
    corners = []
    for row in range(GRID_PATCHES):
        for col in range(GRID_PATCHES):
            y, x = GRID_START_PX + row * PATCH_PX, GRID_START_PX + col * PATCH_PX
            if is_dark_patch(raw, usable, sky_dn, y, x):
                corners.append((y, x))
    return corners


def dark_strips(
    raw: np.ndarray, usable: np.ndarray, sky_dn: np.ndarray | None
) -> list[tuple[int, int]]:
    """The corners of the dark banding windows, taken greedily down the frame without overlap.

    A window is ``RUN_PATCHES`` adjacent dark patches of one row of patches.  The first row
    that holds a window is cut into as many windows as its runs of dark patches allow, and
    the search resumes one row lower; a row that has no window moves the search down 4 lines.

    Parameters:
        raw: The RAW DN image.
        usable: The usable-pixel mask of :func:`usable_mask`.
        sky_dn: The calibrated frame in calibrated DN, or None for a dark frame.

    Returns:
        The first line and first sample of each window.
    """
    windows: list[tuple[int, int]] = []
    y = GRID_START_PX
    while y + PATCH_PX <= GRID_START_PX + PATCH_PX * GRID_PATCHES:
        ok = [
            is_dark_patch(raw, usable, sky_dn, y, GRID_START_PX + col * PATCH_PX)
            for col in range(GRID_PATCHES)
        ]
        found = []
        run = 0
        for col, flag in enumerate([*ok, False]):
            run = run + 1 if flag else 0
            if run == RUN_PATCHES:
                found.append((y, GRID_START_PX + (col - RUN_PATCHES + 1) * PATCH_PX))
                run = 0
        windows += found
        y += PATCH_PX if found else 4
    return windows


def column_profile(raw: np.ndarray, y: int, x: int) -> np.ndarray:
    """The column-mean profile of a banding window, with its outlier pixels at the median.

    Parameters:
        raw: The RAW DN image.
        y: The window's first line.
        x: The window's first sample.

    Returns:
        The mean over the window's ``PATCH_PX`` lines of each of its ``RUN_PATCHES *
        PATCH_PX`` columns, in DN.
    """
    block = raw[y : y + PATCH_PX, x : x + RUN_PATCHES * PATCH_PX]
    median, limit = outlier_limit(block)
    return np.asarray(np.where(np.abs(block - median) > limit, median, block).mean(axis=0))


def column_coefficients(profile: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The peak-amplitude Fourier coefficients of a column-mean profile.

    The straight-line fit is removed and a Hann taper applied; the coefficient at a
    frequency is twice the Hann-weighted sum over the sum of the Hann weights, so a sinusoid
    of amplitude A at a frequency on the grid gives a coefficient of magnitude A.

    Parameters:
        profile: The column-mean profile, in DN.

    Returns:
        The frequencies in cycles per pixel and the complex coefficients, on a grid
        ``PAD_FACTOR`` times finer than the profile's own.
    """
    count = profile.size
    index = np.arange(count)
    detrended = profile - np.polyval(np.polyfit(index, profile, 1), index)
    window = np.hanning(count)
    padded = count * PAD_FACTOR
    coefficients = 2.0 * np.fft.rfft(detrended * window, n=padded) / window.sum()
    return np.fft.rfftfreq(padded), coefficients


def averaged_power_median_fraction(count: int) -> float:
    """The median of a mean of ``count`` unit-mean exponential variables.

    The mean is a gamma variable of shape ``count`` and scale ``1 / count``; its median is ln 2
    for one variable and approaches 1 as the count grows.

    Parameters:
        count: The number of independent powers averaged.

    Returns:
        The median as a fraction of the mean.
    """
    return float(stats.gamma.median(count, scale=1.0 / count))


def mean_power_sigma(powers: np.ndarray, frames: list[int]) -> np.ndarray:
    """The standard deviation of the mean of strip powers, with the frame as the unit.

    With ``T_j`` the sum of the ``n_j`` strip powers of frame ``j``, ``M`` the strips, ``G`` the
    frames, and ``P`` the mean power, the variance of ``P`` is
    ``G / (G - 1) * sum((T_j - n_j P)^2) / M^2``.  It holds for strips of unequal noise floors
    and for strips of one frame that are correlated with each other.

    Parameters:
        powers: The strip powers, one row per strip and one column per frequency.
        frames: The frame of each strip.

    Returns:
        The standard deviation at each frequency, NaN with fewer than two frames.
    """
    index = np.unique(np.asarray(frames), return_inverse=True)[1]
    groups = int(index.max()) + 1
    if groups < 2:
        return np.full(powers.shape[1], np.nan)
    count = powers.shape[0]
    mean = powers.mean(axis=0)
    totals = np.zeros((groups, powers.shape[1]))
    np.add.at(totals, index, powers)
    sizes = np.bincount(index, minlength=groups).astype(float)
    spread = ((totals - sizes[:, np.newaxis] * mean) ** 2).sum(axis=0)
    return np.asarray(np.sqrt(groups / (groups - 1) * spread / count**2))


def banding_summary(
    profiles: list[np.ndarray], columns: list[int], frames: list[int]
) -> dict[str, Any]:
    """The amplitude at the 8-pixel line and its bound, from a camera's column profiles.

    Parameters:
        profiles: The column-mean profiles of the strips, all of one length.
        columns: The raw column of each profile's first sample, which sets its phase in the
            coherent average.
        frames: The frame of each profile, the unit of the mean power's scatter.

    Returns:
        The strips counted, the amplitude and the 2-sigma bound of the incoherent power
        average, the standard deviation of the mean power at the peak and under noise alone,
        the peak's height above the floor in units of the noise-only standard deviation, the
        coherent amplitude, the noise floors as amplitudes, and the frequency of the peak.
        The bound and the height are None with fewer than two frames.
    """
    if not profiles:
        return {'strips': 0}
    spectra = []
    freq = np.zeros(0)
    aligned = []
    for profile, column in zip(profiles, columns, strict=True):
        freq, coefficients = column_coefficients(profile)
        spectra.append(coefficients)
        aligned.append(coefficients * np.exp(-2j * np.pi * freq * column))
    strip_power = np.abs(np.array(spectra)) ** 2
    power = strip_power.mean(axis=0)
    coherent_power = np.abs(np.mean(np.array(aligned), axis=0)) ** 2
    reference = (freq >= REF_BAND[0]) & (freq <= REF_BAND[1])
    for low, high in REF_EXCLUDED:
        reference &= ~((freq >= low) & (freq <= high))
    line = (freq >= LINE_BAND[0]) & (freq <= LINE_BAND[1])
    count = len(profiles)
    floor = float(np.median(power[reference]) / averaged_power_median_fraction(count))
    coherent_floor = float(np.median(coherent_power[reference]) / averaged_power_median_fraction(1))
    peak = int(np.flatnonzero(line)[np.argmax(power[line])])
    coherent_peak = int(np.flatnonzero(line)[np.argmax(coherent_power[line])])
    excess = max(float(power[peak]) - floor, 0.0)
    sigma = mean_power_sigma(strip_power, frames)
    power_sigma = float(sigma[peak])
    noise_sigma = float(np.median(sigma[reference]))
    coherent_excess = max(float(coherent_power[coherent_peak]) - coherent_floor, 0.0)
    bounded = math.isfinite(power_sigma)
    return {
        'strips': count,
        'frames': len(set(frames)),
        'peak_frequency_cycles_per_px': float(freq[peak]),
        'amplitude_dn': math.sqrt(excess),
        'amplitude_upper_bound_dn': (
            math.sqrt(excess + BOUND_SIGMAS * power_sigma) if bounded else None
        ),
        'peak_power_over_floor': float(power[peak]) / floor,
        'power_sigma_over_floor': power_sigma / floor if bounded else None,
        'noise_power_sigma_over_floor': noise_sigma / floor if bounded else None,
        'peak_sigmas_above_floor': (float(power[peak]) - floor) / noise_sigma if bounded else None,
        'noise_floor_amplitude_dn': math.sqrt(floor),
        'coherent_amplitude_dn': math.sqrt(coherent_excess),
        'coherent_noise_floor_amplitude_dn': math.sqrt(coherent_floor),
        'coherent_peak_frequency_cycles_per_px': float(freq[coherent_peak]),
    }


def _robust(values: list[float]) -> dict[str, Any]:
    """The count, median, robust spread, and quartiles of a list of values."""
    if not values:
        return {'count': 0}
    array = np.asarray(values, dtype=float)
    median = float(np.median(array))
    return {
        'count': len(values),
        'median': median,
        'robust_sigma': 1.4826 * float(np.median(np.abs(array - median))),
        'p16': float(np.percentile(array, 16)),
        'p84': float(np.percentile(array, 84)),
    }


def _finite(value: float) -> float | None:
    """Return a float, or None when it is not finite, for strict JSON."""
    return float(value) if math.isfinite(value) else None


def _rank_correlation(x: list[float], y: list[float]) -> dict[str, Any]:
    """The Spearman correlation of two lists, or its absence when they are too short."""
    if len(x) < 6 or len(set(x)) < 3:
        return {'rho': None, 'p_value': None}
    result = stats.spearmanr(x, y)
    return {'rho': _finite(float(result.statistic)), 'p_value': _finite(float(result.pvalue))}


def measure_frame(
    raw: np.ndarray,
    cleaned: np.ndarray,
    counts: np.ndarray | None,
    *,
    if_scale: float | None,
    dn_per_if: float | None,
) -> dict[str, Any]:
    """Measure one frame's dark-sky noise, level, and column profiles.

    Parameters:
        raw: The RAW DN image.
        cleaned: The CLEANED DN image.
        counts: The CALIB counts, or None for a dark frame.
        if_scale: The CALIB counts' I/F per count, or None for a dark frame.
        dn_per_if: The frame's raw DN per unit I/F, or None for a dark frame.

    Returns:
        ``status`` and, for a usable frame, the patch count, the frame's variance medians,
        the sky level, and the column profiles of its strips with the raw column of each
        profile's first sample.
    """
    usable = usable_mask(raw, cleaned, counts)
    sky_if = None if counts is None or if_scale is None else counts * if_scale
    sky_dn = None if sky_if is None or dn_per_if is None else sky_if * dn_per_if
    patches = dark_patches(raw, usable, sky_dn)
    if len(patches) < MIN_PATCHES:
        return {'status': f'rejected: {len(patches)} dark patches', 'patches': len(patches)}
    var_h, var_v, level_raw, level_if, level_dn = [], [], [], [], []
    for y, x in patches:
        window = (slice(y, y + PATCH_PX), slice(x, x + PATCH_PX))
        h, v = paired_difference_variances(raw[window])
        var_h.append(h)
        var_v.append(v)
        level_raw.append(float(np.median(raw[window])))
        if sky_if is not None and sky_dn is not None:
            level_if.append(float(np.median(sky_if[window])))
            level_dn.append(float(np.median(sky_dn[window])))
    starts = dark_strips(raw, usable, sky_dn)
    profiles = [column_profile(raw, y, x) for y, x in starts]
    columns = [x for _, x in starts]
    result: dict[str, Any] = {
        'status': 'ok',
        'patches': len(patches),
        'strips': len(starts),
        'var_h': float(np.mean(var_h)),
        'var_v': float(np.mean(var_v)),
        'patch_var_h': var_h,
        'sky_raw_dn': float(np.median(level_raw)),
        'profiles': profiles,
        'profile_columns': columns,
    }
    if level_dn:
        result['sky_if'] = float(np.median(level_if))
        result['sky_cal_dn'] = float(np.median(level_dn))
        result['sky_cal_dn_patch_scatter'] = 1.4826 * float(
            np.median(np.abs(np.array(level_dn) - np.median(level_dn)))
        )
    return result


def _dark_rows(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Each camera's dark frames, in an order whose every prefix spans the exposures."""
    pools: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        camera = CAMERAS.get((row['host'], row['instrument']))
        if (
            camera is None
            or row['target'] != TARGET_DARK
            or row['shutter'] != SHUTTER_DARK
            or row['gain'] != 'LOW'
            or row['edit'] != '1:1'
        ):
            continue
        pools[camera].append({**row, 'camera': camera, 'system': ''})
    ordered = {}
    for camera, pool in pools.items():
        pool = sorted(pool, key=lambda r: (r['exposure_sec'], r['frame']))
        seen: set[int] = set()
        queue = []
        for i in _spread_order(len(pool)):
            if i not in seen:
                seen.add(i)
                queue.append(pool[i])
        ordered[camera] = queue
    return ordered


def _scale_table(path: Path) -> dict[tuple[str, str], float]:
    """The geometric-mean DN per second per I/F of each (camera, filter) that has a value."""
    summary = json.loads(path.read_text())
    table = {}
    for camera, filters in summary['cameras'].items():
        for filter_name, entry in filters.items():
            if entry.get('has_value'):
                table[(camera, filter_name)] = float(entry['k_dn_per_s_per_if_geomean_kept'])
    return table


def measure_lit_frame(directory: Path, frame: str, *, dn_per_if: float) -> dict[str, Any]:
    """Read a lit frame's RAW, CLEANED, and CALIB products and measure it.

    Parameters:
        directory: The local directory that holds the frame's products and labels.
        frame: The frame's name, such as ``C1635651``.
        dn_per_if: The frame's raw DN per unit I/F.

    Returns:
        The result of :func:`measure_frame`.
    """
    raw = _read(directory, frame, 'RAW').astype(float)
    cleaned = _read(directory, frame, 'CLEANED').astype(float)
    label = pdsparser.PdsLabel.from_file(directory / f'{frame}_CALIB.LBL')
    counts = _read(directory, frame, 'CALIB').astype(float)
    if_scale = float(label['IMAGE']['REFLECTANCE_SCALING_FACTOR'])
    return measure_frame(raw, cleaned, counts, if_scale=if_scale, dn_per_if=dn_per_if)


def _process(row: dict[str, Any], scales: dict[tuple[str, str], float]) -> dict[str, Any]:
    """Read one frame's products and measure it, or say why it is not used."""
    directory, frame = row['path'], row['frame']
    if row['kind'] == 'dark':
        raw = _read(directory, frame, 'RAW').astype(float)
        cleaned = _read(directory, frame, 'CLEANED').astype(float)
        return measure_frame(raw, cleaned, None, if_scale=None, dn_per_if=None)
    scale = scales.get((row['camera'], row['filter']))
    if scale is None:
        return {'status': 'rejected: no DN scale for the filter'}
    row['sun_au'] = _sun_distance_au(row)
    dn_per_if = scale * row['exposure_sec'] * (REFERENCE_SUN_DISTANCE_AU / row['sun_au']) ** 2
    return measure_lit_frame(directory, frame, dn_per_if=dn_per_if)


def tercile_bins(level: list[float]) -> list[tuple[float, float, list[int]]]:
    """Split values into three disjoint bins at their terciles (33.3rd and 66.7th percentiles).

    The bins are half open, ``[p0, p33)``, ``[p33, p67)``, and ``[p67, p100]``: a value equal to
    an inner edge goes to the upper bin, so a value tied with an edge, as quantized levels often
    are, is counted once.  When the two inner edges coincide the middle bin is empty.

    Parameters:
        level: The values to bin.

    Returns:
        For each bin its lower and upper edge and the indices of its values.
    """
    edges = np.percentile(level, [0, 100 / 3, 200 / 3, 100])
    which = np.searchsorted(edges[1:3], level, side='right')
    return [
        (float(edges[b]), float(edges[b + 1]), [i for i, w in enumerate(which) if w == b])
        for b in range(3)
    ]


def _noise_entry(frames: list[dict[str, Any]]) -> dict[str, Any]:
    """A camera's sky-noise summary from its usable frames."""
    sheppard, exact, vertical, level, exposure = [], [], [], [], []
    for f in frames:
        s, e = sigma_from_pair_variance(f['var_h'])
        sheppard.append(s)
        exact.append(e)
        vertical.append(sigma_from_pair_variance(f['var_v'])[0])
        level.append(f['sky_raw_dn'])
        exposure.append(f['exposure_sec'])
    entry: dict[str, Any] = {
        'frames': len(frames),
        'patches': int(sum(f['patches'] for f in frames)),
        'sigma_sheppard_dn': _robust(sheppard),
        'sigma_exact_dn': _robust(exact),
        'sigma_vertical_sheppard_dn': _robust(vertical),
        'rank_correlation_with_raw_sky_dn': _rank_correlation(level, exact),
        'rank_correlation_with_exposure': _rank_correlation(exposure, exact),
    }
    if len(frames) >= 9:
        entry['exact_sigma_by_raw_sky_dn_tercile'] = [
            {'raw_sky_dn_range': [low, high], **_robust([exact[i] for i in chosen])}
            for low, high, chosen in tercile_bins(level)
        ]
    return entry


def _level_entry(frames: list[dict[str, Any]]) -> dict[str, Any]:
    """A camera's calibrated sky-level summary from its usable lit frames."""
    levels = [f['sky_cal_dn'] for f in frames]
    by_filter: dict[str, list[float]] = defaultdict(list)
    for f in frames:
        by_filter[f['filter']].append(f['sky_cal_dn'])
    return {
        'frames': len(frames),
        'patches': int(sum(f['patches'] for f in frames)),
        'calibrated_sky_dn': _robust(levels),
        'calibrated_sky_if': _robust([f['sky_if'] for f in frames]),
        'median_patch_to_patch_scatter_dn': float(
            np.median([f['sky_cal_dn_patch_scatter'] for f in frames])
        ),
        'by_filter_calibrated_sky_dn': {k: _robust(v) for k, v in sorted(by_filter.items())},
        'rank_correlation_with_exposure': _rank_correlation(
            [f['exposure_sec'] for f in frames], levels
        ),
        'rank_correlation_with_raw_sky_dn': _rank_correlation(
            [f['sky_raw_dn'] for f in frames], levels
        ),
    }


def _banding_entry(lit: list[dict[str, Any]], dark: list[dict[str, Any]]) -> dict[str, Any]:
    """A camera's banding summary from the strips of its lit and its dark frames."""
    return {
        'lit_frames': {
            'frames_with_strips': sum(1 for f in lit if f['strips']),
            **banding_summary(
                [p for f in lit for p in f['profiles']],
                [c for f in lit for c in f['profile_columns']],
                [i for i, f in enumerate(lit) for _ in f['profiles']],
            ),
        },
        'dark_frames': {
            'frames_with_strips': sum(1 for f in dark if f['strips']),
            **banding_summary(
                [p for f in dark for p in f['profiles']],
                [c for f in dark for c in f['profile_columns']],
                [i for i, f in enumerate(dark) for _ in f['profiles']],
            ),
        },
    }


def _tried(
    rows: list[dict[str, Any]], scales: dict[tuple[str, str], float], wanted: int, cap: int
) -> list[dict[str, Any]]:
    """Process the rows in order until ``wanted`` are usable or ``cap`` are tried."""
    chosen = []
    good = 0
    for row in rows[:cap]:
        if good >= wanted:
            break
        row.update(_process(row, scales))
        good += row['status'] == 'ok'
        chosen.append(row)
    return chosen


def _json_ready(value: Any) -> Any:
    """Replace any non-finite float with None so the document is strict JSON."""
    if isinstance(value, dict):
        return {k: _json_ready(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_ready(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _csv_row(row: dict[str, Any]) -> dict[str, Any]:
    """One frame's CSV row, with the exact and Sheppard sigmas computed from its variances."""
    out = dict(row)
    if row['status'] == 'ok':
        out['sigma_sheppard_dn'], out['sigma_exact_dn'] = sigma_from_pair_variance(row['var_h'])
        out['sigma_vertical_dn'] = sigma_from_pair_variance(row['var_v'])[0]
    return out


def main() -> None:
    """Select the frames, measure each, and write the per-frame table and the summary."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out-dir', type=Path, default=Path(__file__).parent / 'results')
    args = parser.parse_args()
    holdings = Path(os.environ['PDS3_HOLDINGS_DIR'])
    rows, skipped = _load_rows(holdings)
    _furnish_ephemeris()
    scales = _scale_table(Path(__file__).parent / 'results' / 'dn_scale.json')
    lit: list[dict[str, Any]] = []
    for queue in _candidates(rows).values():
        lit += _tried([{**r, 'kind': 'lit'} for r in queue], scales, GOOD_WANTED, MAX_TRIED)
    dark: list[dict[str, Any]] = []
    for queue in _dark_rows(rows).values():
        dark += _tried([{**r, 'kind': 'dark'} for r in queue], scales, DARK_WANTED, MAX_DARK_TRIED)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / 'sky_frames.csv', 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction='ignore')
        writer.writeheader()
        for row in sorted(
            lit + dark, key=lambda r: (r['camera'], r['kind'], r['filter'], r['frame'])
        ):
            writer.writerow(_csv_row(row))
    summary: dict[str, Any] = {
        'unit_notes': (
            'DN are raw 8-bit DN; calibrated sky DN is CALIB I/F times the frame DN per unit I/F'
        ),
        'volumes_skipped_for_index_row_mismatch': skipped,
        'cameras': {},
    }
    for camera in sorted(set(CAMERAS.values())):
        good_lit = [r for r in lit if r['camera'] == camera and r['status'] == 'ok']
        good_dark = [r for r in dark if r['camera'] == camera and r['status'] == 'ok']
        reasons: dict[str, int] = defaultdict(int)
        for r in lit + dark:
            if r['camera'] == camera and r['status'] != 'ok':
                reasons[f'{r["kind"]} {r["status"]}'] += 1
        summary['cameras'][camera] = {
            'frames_tried_lit': sum(1 for r in lit if r['camera'] == camera),
            'frames_tried_dark': sum(1 for r in dark if r['camera'] == camera),
            'rejections': dict(sorted(reasons.items())),
            'sky_noise_lit_frames': _noise_entry(good_lit) if good_lit else {'frames': 0},
            'sky_noise_dark_frames': _noise_entry(good_dark) if good_dark else {'frames': 0},
            'sky_level': _level_entry(good_lit) if good_lit else {'frames': 0},
            'banding': _banding_entry(good_lit, good_dark),
        }
    text = json.dumps(_json_ready(summary), indent=2, sort_keys=True, allow_nan=False) + '\n'
    (args.out_dir / 'sky.json').write_text(text)
    print(text)


if __name__ == '__main__':
    main()
