"""Measured artifact rates for realism FOM 6.

These detectors measure, per frame, the rates of the artifact classes the
detector defaults describe: line loss (missing / interpolated rows),
stationary hot pixels, and transient single-pixel spikes (cosmic rays and
radiation hits).  The same detectors run on real cohort frames and matched
sim frames, so a detector's bias cancels in the comparison; the absolute
rates additionally document the cohort against each instrument's detector
defaults (loss modes stay off under instrument_defaults, their activation
keys at zero -- FOM 6 is the evidence for keeping or replacing those zeros).

The hot-pixel / transient-spike split needs more than one frame: a spike
that recurs at one detector position across frames, and stands alone in each of
them, is a hot pixel.  Any other spike is counted with the transients.  A
spike with a neighbor close by is scene content (a star field or a bright,
textured object) that two frames pointed at the same place both show, and a hot
pixel is a single detector pixel.  ``measure_artifact_rates`` therefore reports
per-frame spike candidates, and ``split_stationary_spikes`` performs the
cross-frame split.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import scipy.ndimage
import scipy.spatial

from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType

__all__ = [
    'ISOLATION_RADIUS_PX',
    'ArtifactRates',
    'measure_artifact_rates',
    'split_stationary_spikes',
]


@dataclass(frozen=True)
class ArtifactRates:
    """Per-frame artifact measurements.

    Parameters:
        missing_line_fraction: Fraction of rows that are constant or exact
            neighbor interpolations (telemetry line loss).
        spike_fraction: Fraction of pixels flagged as isolated positive
            spikes (hot pixels + transients, split across frames by
            :func:`split_stationary_spikes`).
        spike_positions_vu: ``(K, 2)`` integer positions of the flagged
            spikes, for the cross-frame stationary split.
        frame_shape_vu: The frame's ``(rows, columns)``; a position recurs
            only among frames of one shape.
    """

    missing_line_fraction: float
    spike_fraction: float
    spike_positions_vu: NDArrayFloatType
    frame_shape_vu: tuple[int, int]


def _row_is_lost(row: NDArrayFloatType, above: NDArrayFloatType, below: NDArrayFloatType) -> bool:
    """True when ``row`` is constant or the exact mean of its neighbors."""
    if float(np.ptp(row)) == 0.0:
        return True
    interpolated = 0.5 * (above + below)
    return bool(np.allclose(row, interpolated, rtol=0.0, atol=1e-12))


def measure_artifact_rates(
    image: NDArrayFloatType, *, spike_q99_factor: float = 10.0
) -> ArtifactRates:
    """Measure line loss and single-pixel spikes on one frame.

    Line loss: a row counts as lost when it is constant while its
    neighbors are not, or when it exactly equals the mean of the adjacent
    rows (the interpolation a telemetry gap filler leaves).  Constant rows
    in an all-constant frame (a blank frame) are not counted.

    Spikes: a pixel counts as a spike when it exceeds its 3x3
    median-filtered surrounding by ``spike_q99_factor`` times the 99th
    percentile of the frame's absolute residuals.  Anchoring the threshold
    to a high quantile of the residual distribution itself -- rather than a
    MAD-based sigma -- keeps the detector meaningful on real calibrated
    frames, whose residual texture is strongly non-Gaussian (quantization
    floors compress the MAD while banding and compression texture fatten
    the tails); an artifact spike (hot pixel near full well, cosmic ray)
    sits orders of magnitude above either.  Scene point sources brighter
    than the threshold are also caught, which is why the comparison runs
    the same detector on both cohorts.

    Parameters:
        image: 2-D frame in its native units.
        spike_q99_factor: Spike threshold as a multiple of the residual
            distribution's 99th absolute percentile.

    Returns:
        The per-frame measurements.
    """
    arr = np.asarray(image, dtype=np.float64)
    n_rows = arr.shape[0]
    if n_rows < 3 or arr.shape[1] < 3:
        return ArtifactRates(
            missing_line_fraction=float('nan'),
            spike_fraction=float('nan'),
            spike_positions_vu=np.empty((0, 2)),
            frame_shape_vu=(int(arr.shape[0]), int(arr.shape[1])),
        )
    # --- line loss ---
    lost_rows = 0
    frame_is_flat = float(np.ptp(arr)) == 0.0
    if not frame_is_flat:
        for v in range(1, n_rows - 1):
            if _row_is_lost(arr[v], arr[v - 1], arr[v + 1]):
                lost_rows += 1
    missing_line_fraction = lost_rows / max(1, n_rows - 2)
    # --- isolated positive spikes ---
    local_median = scipy.ndimage.median_filter(arr, size=3, mode='nearest')
    residual = arr - local_median
    finite = residual[np.isfinite(residual)]
    q99 = float(np.percentile(np.abs(finite), 99.0)) if finite.size else 0.0
    if q99 <= 0.0:
        spikes = np.zeros(arr.shape, dtype=bool)
    else:
        spikes = residual > spike_q99_factor * q99
    positions = np.argwhere(spikes).astype(np.float64)
    spike_fraction = float(np.count_nonzero(spikes)) / arr.size
    return ArtifactRates(
        missing_line_fraction=missing_line_fraction,
        spike_fraction=spike_fraction,
        spike_positions_vu=positions,
        frame_shape_vu=(int(arr.shape[0]), int(arr.shape[1])),
    )


ISOLATION_RADIUS_PX: float = 6.0
"""Distance within which another spike of the same frame makes a spike not isolated.

Hot pixels are sparse, so one has another spike this close only by chance, while
the spikes of scene content that two frames both show (a star field, or a bright,
textured object) mostly have a neighbor this close.  The radius comes from the
calibrated Cassini NAC cohort's 58 frames.  The 384 spikes at the 192 positions
that two frames share as scene texture have a nearest neighbor in their own frame
at 1.0, 2.0, 2.2, and 4.0 px (50th, 90th, 95th, and 99th percentile), so a radius
above 4 px excludes them.  The chance that an isolated hot pixel has an unrelated
spike within the radius is 1 - exp(-pi r^2 d) for a frame whose spike density is d:
1.2% at 6 px and 2.2% at 8 px for the median frame, and 23% and 37% for the
densest.  Between 4 and 12 px the cohort's stationary fraction moves only from
3.4e-6 to 3.2e-6, so the count does not depend on the choice there, and 6 px is
the smallest radius that clears the texture with margin.
"""


def _isolated_mask(positions: NDArrayFloatType, radius_px: float) -> NDArrayBoolType:
    """Flag the spikes of one frame that stand alone within ``radius_px``."""
    if positions.shape[0] == 0:
        return np.zeros(0, dtype=bool)
    tree = scipy.spatial.cKDTree(positions)
    return np.asarray(tree.query_ball_point(positions, radius_px, return_length=True) == 1)


def split_stationary_spikes(
    per_frame: Sequence[ArtifactRates],
    *,
    min_recurrence: int = 2,
    isolation_radius_px: float = ISOLATION_RADIUS_PX,
) -> tuple[float, float]:
    """Split measured spikes into stationary (hot pixels) and transients.

    A position is stationary when it holds an isolated spike in at least
    ``min_recurrence`` frames.  A spike with another spike of its frame within
    ``isolation_radius_px`` counts toward the transients wherever it recurs.

    Parameters:
        per_frame: Rate measurements from one instrument's frames.  A
            position recurs only among frames of one shape, so a summed or
            binned frame doesn't share hot pixels with a full-resolution one.
        min_recurrence: Number of frames a position must recur in to count
            as stationary.
        isolation_radius_px: A spike is isolated when no other spike of its
            frame lies this close.

    Returns:
        ``(stationary_fraction, transient_fraction)``: mean per-frame
        fractions of pixels flagged as stationary and transient spikes.
        ``(nan, nan)`` when fewer than ``min_recurrence`` frames are given
        (a single frame cannot distinguish the two).
    """
    if len(per_frame) < min_recurrence:
        return float('nan'), float('nan')
    isolated = [
        _isolated_mask(frame.spike_positions_vu, isolation_radius_px) for frame in per_frame
    ]
    counts: dict[tuple[tuple[int, int], int, int], int] = {}
    for frame, alone in zip(per_frame, isolated, strict=True):
        for v, u in frame.spike_positions_vu.astype(int)[alone]:
            key = (frame.frame_shape_vu, int(v), int(u))
            counts[key] = counts.get(key, 0) + 1
    stationary = {pos for pos, n in counts.items() if n >= min_recurrence}
    stationary_fracs: list[float] = []
    transient_fracs: list[float] = []
    for frame, alone in zip(per_frame, isolated, strict=True):
        total = frame.spike_positions_vu.shape[0]
        if total == 0:
            stationary_fracs.append(0.0)
            transient_fracs.append(0.0)
            continue
        n_stationary = sum(
            1
            for v, u in frame.spike_positions_vu.astype(int)[alone]
            if (frame.frame_shape_vu, int(v), int(u)) in stationary
        )
        # Convert counts back to per-pixel fractions via the frame's own rate.
        scale = frame.spike_fraction / total if total else 0.0
        stationary_fracs.append(n_stationary * scale)
        transient_fracs.append((total - n_stationary) * scale)
    return float(np.mean(stationary_fracs)), float(np.mean(transient_fracs))
