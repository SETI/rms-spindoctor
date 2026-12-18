"""The profile of a ring line across its width, measured in a frame.

The edge-on tool measures the real frame and its rendered twin by the same code.  This
module holds that code.  It does not depend on OOPS or on the renderer.  It holds the
statistics of one cross-line profile, the bins along a line, and the medians of the bins
that count.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates

from spindoctor.support.constants import PIXEL_CENTER_TO_CORNER_PX
from spindoctor.support.types import NDArrayFloatType

__all__ = [
    'MIN_BIN_WIDTH_PX',
    'MIN_SNR',
    'PEAK_WINDOW_PX',
    'RING_CATALOG',
    'WING_PX',
    'BinStats',
    'LineGeometry',
    'LineStats',
    'LineSummary',
    'NoUsableProfileError',
    'chord',
    'main_ring_extent_km',
    'measure_line',
    'profile_stats',
    'ring_feature_at',
    'summarize_bins',
]

# The ring features that a scene draws, as (center km, width km, optical depth).  A feature's
# inner edge is its center less half its width.  The F ring's width is its core.
RING_CATALOG: dict[str, tuple[float, float, float]] = {
    'C_RING': (83300.0, 17600.0, 0.1),
    'B_RING': (104800.0, 25300.0, 1.5),
    'CASSINI_DIVISION': (119900.0, 4700.0, 0.12),
    'A_RING': (129500.0, 14600.0, 0.6),
    'F_RING': (140220.0, 40.0, 0.8),
}

# Cross-line sampling: the profile runs from -WING_PX to +WING_PX about the predicted
# line.  The peak is searched within PEAK_WINDOW_PX of the line.  Z is summed within
# PEAK_WINDOW_PX of the peak.
PEAK_WINDOW_PX = 30
WING_PX = 60
_MIN_WING_SAMPLES = 8
MIN_SNR = 5.0
_BINS_ALONG_LINE = 40
MIN_BIN_WIDTH_PX = 8


@dataclass(frozen=True)
class LineStats:
    """The brightness of one cross-line profile.

    Parameters:
        peak: The peak of the net profile, in I/F.
        offset_px: The peak's position across the line, in pixels from the prediction.
        fwhm_px: The full width at half maximum, in pixels, or NaN when a half-maximum
            crossing falls outside the profile.
        fwhm_km: The same width, in km.
        z_km: The integral of the net profile, in km.
        background: The median of the wings, in I/F.
        noise: The standard deviation of the wings, in I/F.
    """

    peak: float
    offset_px: float
    fwhm_px: float
    fwhm_km: float
    z_km: float
    background: float
    noise: float


@dataclass(frozen=True)
class LineGeometry:
    """Where a ring line lies in a frame.

    Parameters:
        center_uv: The pixel ``(u, v)`` from which the along-line coordinate is counted, in
            corner coordinates, where the center of array element ``(row, column)`` is at
            ``(column + 0.5, row + 0.5)``.  The scene's ring center and the observation's
            ``uv`` have this convention.
        direction_uv: The unit vector ``(u, v)`` along the line.
        s_range: The first and last along-line coordinate in the frame, in pixels.
        radius_of_s: The ring-plane radius in km at an along-line coordinate, or NaN.
        km_per_px: The frame's plate scale at the rings, in km per pixel.
    """

    center_uv: tuple[float, float]
    direction_uv: tuple[float, float]
    s_range: tuple[float, float]
    radius_of_s: Callable[[float], float]
    km_per_px: float


@dataclass(frozen=True)
class BinStats:
    """The profile statistics of one bin along the line.

    Parameters:
        radius_km: The ring-plane radius of the bin's center, or NaN.
        stats: The bin's cross-line statistics.
    """

    radius_km: float
    stats: LineStats


@dataclass(frozen=True)
class LineSummary:
    """The median brightness of a ring line over the bins that count.

    Parameters:
        n_bins: How many bins along the line gave a measurement.
        n_used: How many of them are in the medians.
        radius_range_km: The smallest and largest ring-plane radius of the used bins whose
            radius is known, or NaN twice when none is known.
        peak: The median peak, in I/F.
        fwhm_px: The median FWHM, in pixels.
        fwhm_km: The median FWHM, in km.
        z_km: The median ``Z``, in km.
        offset_px: The median position of the peak across the line, in pixels.
        peak_radius_km: The radius of the used bin with the largest peak, or NaN.
        peak_feature: The catalog ring nearest that radius, or the empty string when the
            radius is NaN.
        peak_feature_offset_km: The distance from that ring's edges, 0 inside the ring, or
            NaN when the radius is NaN.
        bins_by_feature: How many used bins fall nearest each catalog ring.
        bin_radii_km: The radius of each used bin whose radius is known.
        bin_step_km: The median spacing in radius between neighboring bins of the line that
            gave a measurement, or NaN when fewer than two have a known radius.
    """

    n_bins: int
    n_used: int
    radius_range_km: tuple[float, float]
    peak: float
    fwhm_px: float
    fwhm_km: float
    z_km: float
    offset_px: float
    peak_radius_km: float
    peak_feature: str
    peak_feature_offset_km: float
    bins_by_feature: dict[str, int]
    bin_radii_km: tuple[float, ...]
    bin_step_km: float


def ring_feature_at(radius_km: float) -> tuple[str, float]:
    """Name the catalog ring nearest a ring-plane radius.

    Parameters:
        radius_km: The radius in km.

    Returns:
        The ring's name and the distance in km from the radius to the ring's nearest
        edge.  The distance is 0 inside the ring.
    """
    best = ('', math.inf)
    for name, (center, width, _tau) in RING_CATALOG.items():
        gap = max(center - width / 2 - radius_km, radius_km - (center + width / 2), 0.0)
        if gap < best[1]:
            best = (name, gap)
    return best


def _crossing(net: NDArrayFloatType, start: int, step: int, half: float) -> float:
    """Return the fractional index at which ``net`` falls to ``half``, or NaN."""
    j = start
    while 0 <= j + step < len(net) and np.isfinite(net[j + step]) and net[j + step] > half:
        j += step
    if not 0 <= j + step < len(net) or not np.isfinite(net[j + step]):
        return math.nan
    return float(j + step * (net[j] - half) / (net[j] - net[j + step]))


def profile_stats(
    profile: NDArrayFloatType, offsets_px: NDArrayFloatType, km_per_px: float
) -> LineStats | None:
    """Measure the peak, width, and integral of one cross-line profile.

    The peak is the largest sample within :data:`PEAK_WINDOW_PX` of
    zero offset.  The background is the median of the samples between
    :data:`PEAK_WINDOW_PX` and :data:`WING_PX` away from that peak.  The FWHM is the
    distance between the two half-maximum crossings of the net profile, each found by
    linear interpolation.  ``Z`` is the sum of the net profile within
    :data:`PEAK_WINDOW_PX` of the peak, times the pixel scale.

    Parameters:
        profile: The profile in I/F, with NaN where the frame does not reach.
        offsets_px: The integer pixel offset of each sample from the predicted line.
        km_per_px: The plate scale in km per pixel.

    Returns:
        The statistics, or None when the window holds only NaN, the wings have too few
        finite samples, or the net peak is not positive.
    """
    window = np.abs(offsets_px) <= PEAK_WINDOW_PX
    if not np.isfinite(profile[window]).any():
        return None
    peak_index = int(np.argmax(np.where(window & np.isfinite(profile), profile, -np.inf)))
    distance = np.abs(offsets_px - offsets_px[peak_index])
    wings = (distance >= PEAK_WINDOW_PX) & (distance <= WING_PX) & np.isfinite(profile)
    if wings.sum() < _MIN_WING_SAMPLES:
        return None
    background = float(np.median(profile[wings]))
    net = profile - background
    peak = float(net[peak_index])
    if peak <= 0:
        return None
    half = peak / 2
    low = _crossing(net, peak_index, -1, half)
    high = _crossing(net, peak_index, 1, half)
    fwhm_px = high - low
    inside = (distance <= PEAK_WINDOW_PX) & np.isfinite(net)
    return LineStats(
        peak=peak,
        offset_px=float(offsets_px[peak_index]),
        fwhm_px=fwhm_px,
        fwhm_km=fwhm_px * km_per_px,
        z_km=float(net[inside].sum() * km_per_px),
        background=background,
        noise=float(np.std(profile[wings])),
    )


def chord(
    center: tuple[float, float], direction: tuple[float, float], shape: tuple[int, int]
) -> tuple[float, float]:
    """Return the first and last whole along-line coordinate that is inside the frame."""
    lo, hi = -math.inf, math.inf
    for c, d, size in ((center[0], direction[0], shape[1]), (center[1], direction[1], shape[0])):
        if abs(d) < 1e-12:
            if not 0 <= c < size:
                return (1.0, 0.0)
            continue
        a, b = (0 - c) / d, (size - 1e-9 - c) / d
        lo, hi = max(lo, min(a, b)), min(hi, max(a, b))
    return (float(math.ceil(lo)), float(math.floor(hi)))


def _column(
    image: NDArrayFloatType, geometry: LineGeometry, s: float, offsets_px: NDArrayFloatType
) -> NDArrayFloatType:
    """Sample the image across the line at along-line coordinate ``s``."""
    (cu, cv), (tu, tv) = geometry.center_uv, geometry.direction_uv
    # The geometry is in corner coordinates and the array is indexed from the pixel centers.
    pu = cu - PIXEL_CENTER_TO_CORNER_PX + s * tu + offsets_px * -tv
    pv = cv - PIXEL_CENTER_TO_CORNER_PX + s * tv + offsets_px * tu
    ok = (pu >= 0) & (pu <= image.shape[1] - 1) & (pv >= 0) & (pv <= image.shape[0] - 1)
    out = np.full(offsets_px.shape, np.nan)
    out[ok] = map_coordinates(image, [pv[ok], pu[ok]], order=1)
    return out


def measure_line(image: NDArrayFloatType, geometry: LineGeometry) -> list[BinStats]:
    """Measure the cross-line profile in bins along a ring line.

    The line is cut into about :data:`_BINS_ALONG_LINE` bins, at least
    :data:`MIN_BIN_WIDTH_PX` pixels wide.  A bin's profile is the median, across its
    columns, of the image sampled perpendicular to the line.

    Parameters:
        image: The frame in I/F.
        geometry: Where the line lies in the frame.

    Returns:
        One entry per bin that gave a measurement, in order along the line.
    """
    first, last = geometry.s_range
    offsets = np.arange(-WING_PX, WING_PX + 1, dtype=float)
    width = max(MIN_BIN_WIDTH_PX, int((last - first) // _BINS_ALONG_LINE))
    bins = []
    # ``last`` is the last whole coordinate inside the frame. A bin that starts at
    # ``last - width + 1`` is complete.
    for start in np.arange(first, last - width + 2, width):
        columns = [
            _column(image, geometry, float(s), offsets)
            for s in range(int(start), int(start) + width)
        ]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            profile = np.nanmedian(columns, axis=0)
        stats = profile_stats(profile, offsets, geometry.km_per_px)
        if stats is not None:
            # The bin's columns are start to start + width - 1, so its middle is half a column
            # nearer the start than start + width / 2.
            radius = geometry.radius_of_s(float(start) + (width - 1) / 2)
            bins.append(BinStats(radius_km=radius, stats=stats))
    return bins


class NoUsableProfileError(ValueError):
    """No bin of a line gave a usable profile."""


def main_ring_extent_km() -> tuple[float, float]:
    """Return the smallest inner and the largest outer edge radius of :data:`RING_CATALOG`."""
    return (
        min(center - width / 2 for center, width, _ in RING_CATALOG.values()),
        max(center + width / 2 for center, width, _ in RING_CATALOG.values()),
    )


def _bin_step_km(bins: list[BinStats]) -> float:
    """Return the median spacing in radius between neighboring bins, or NaN when unknown."""
    known = sorted(b.radius_km for b in bins if math.isfinite(b.radius_km))
    if len(known) < 2:
        return math.nan
    return float(np.median(np.diff(known)))


def summarize_bins(
    bins: list[BinStats],
    *,
    min_snr: float | None = None,
    radius_range_km: tuple[float, float] | None = None,
    like: LineSummary | None = None,
) -> LineSummary:
    """Take the medians of the bins that count.

    Parameters:
        bins: The bins of :func:`measure_line`.
        min_snr: When given, keep only the bins whose peak is this many times the
            wings' standard deviation, and whose radius is known.
        radius_range_km: When given, keep only the bins inside this radius range.
        like: When given, keep only the bins whose radius is within half a bin step of a used
            bin of this summary.  The two lines then take their medians over the same radial
            intervals, and a bin that the other line dropped for its noise is not restored.

    Returns:
        The summary.  Its medians are NaN-aware.  A bin whose radius is unknown is removed
        when ``min_snr`` or ``radius_range_km`` is given and stays in the medians otherwise.

    Raises:
        NoUsableProfileError: When no bin is left.
    """
    used = bins
    if min_snr is not None:
        used = [
            b
            for b in used
            if math.isfinite(b.stats.noise)
            and b.stats.peak > min_snr * b.stats.noise
            and math.isfinite(b.radius_km)
        ]
    if radius_range_km is not None:
        used = [b for b in used if radius_range_km[0] <= b.radius_km <= radius_range_km[1]]
    if like is not None:
        reach = 0.5 * like.bin_step_km if math.isfinite(like.bin_step_km) else 0.0
        used = [
            b
            for b in used
            if any(abs(b.radius_km - radius) <= reach for radius in like.bin_radii_km)
        ]
    if not used:
        raise NoUsableProfileError('no bin of the line gave a usable profile')

    def median(values: list[float]) -> float:
        """Return the NaN-aware median."""
        return float(np.nanmedian(values))

    radii = [b.radius_km for b in used if math.isfinite(b.radius_km)]
    brightest = max(used, key=lambda b: b.stats.peak)
    # A bin whose radius is unknown keeps its measurement.  Its ring is then the empty name
    # and its distance from the ring is NaN.
    feature, gap = ('', math.nan)
    if math.isfinite(brightest.radius_km):
        feature, gap = ring_feature_at(brightest.radius_km)
    tally: dict[str, int] = {}
    for radius in radii:
        name = ring_feature_at(radius)[0]
        tally[name] = tally.get(name, 0) + 1
    return LineSummary(
        n_bins=len(bins),
        n_used=len(used),
        radius_range_km=(min(radii), max(radii)) if radii else (math.nan, math.nan),
        peak=median([b.stats.peak for b in used]),
        fwhm_px=median([b.stats.fwhm_px for b in used]),
        fwhm_km=median([b.stats.fwhm_km for b in used]),
        z_km=median([b.stats.z_km for b in used]),
        offset_px=median([b.stats.offset_px for b in used]),
        peak_radius_km=brightest.radius_km,
        peak_feature=feature,
        peak_feature_offset_km=gap,
        bins_by_feature=tally,
        bin_radii_km=tuple(radii),
        bin_step_km=_bin_step_km(bins),
    )
