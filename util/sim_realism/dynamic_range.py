"""Exposure-stratified dynamic-range statistics for realism FOM 5.

An unstratified cohort comparison measures what the spacecraft pointed at,
not the forward model: a cohort of long ring exposures saturates more than
a cohort of short satellite snaps regardless of detector fidelity.  Every
FOM 5 comparison therefore runs inside an exposure stratum, and a stratum
is compared only when both the real and the sim side populate it.
"""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from spindoctor.support.image_class import missing_data_mask
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType

__all__ = [
    'BORDER_MIN_WIDTH_PX',
    'DynamicRangeStats',
    'covered_pixel_mask',
    'frame_dynamic_range',
    'stratify_by_exposure',
]

# The factor from the median absolute deviation to the standard deviation of a normal
# distribution.
_MAD_TO_SIGMA = 1.4826

# The thinnest marker region, in pixels, taken as a resample border.  A lost line or a
# truncated line is 1 or 2 px thick.  A Voyager GEOMED frame's border is mostly thicker.
# Over the frames of util/reseau/results/extension_check.json, its median width in whole
# lines is 7 to 21 px on most edges, but 0 to 3 px on the top edges of three cameras and the
# left edge of one.  Where the border is thinner than this value, its pixels stay among the
# covered pixels.
BORDER_MIN_WIDTH_PX = 3

# Percentiles reported for the signal distribution of each frame.
SIGNAL_PERCENTILES: tuple[float, ...] = (1.0, 5.0, 25.0, 50.0, 75.0, 95.0, 99.0)


@dataclass(frozen=True)
class DynamicRangeStats:
    """Per-frame dynamic-range statistics.

    Parameters:
        frac_saturated: Fraction of pixels at or above the saturation level.
        frac_near_floor: Fraction of pixels within one noise sigma of the
            frame's floor (1st percentile) -- the bias-hugging fraction.  A frame
            without a noise sigma takes the sigma of its own pixels.
        percentiles: Signal values at :data:`SIGNAL_PERCENTILES`.
    """

    frac_saturated: float
    frac_near_floor: float
    percentiles: tuple[float, ...]


def covered_pixel_mask(image: NDArrayFloatType, marker_value: float | None) -> NDArrayBoolType:
    """The pixels of a frame outside its resample border.

    A product resampled onto a geometric grid fills the part of the grid the raw frame
    does not cover with the camera's missing-data marker, as a connected region at least
    :data:`BORDER_MIN_WIDTH_PX` thick that reaches the frame's edge.  Marker pixels inside
    the frame, such as lost lines and dropouts, don't reach the edge and stay covered.  A
    lost line or a truncated line that does reach the edge is thinner than the border, so
    it stays covered too.  The border is found by an opening of the marker region, which
    removes every run thinner than the border before the regions that reach the edge are
    chosen.

    Parameters:
        image: 2-D frame.
        marker_value: The camera's missing-data marker, possibly NaN, or None for a
            product without a resample border: raw detector counts, where 0 DN is a real
            reading, and a calibrated product that is not resampled.  Every pixel of
            such a frame is covered.

    Returns:
        A boolean array, False on the border.
    """
    arr = np.asarray(image, dtype=np.float64)
    if marker_value is None:
        return np.ones(arr.shape, dtype=bool)
    thick = ndimage.binary_opening(
        missing_data_mask(arr, marker_value), structure=np.ones((BORDER_MIN_WIDTH_PX,) * 2)
    )
    labels, _count = ndimage.label(thick)
    edge = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    touching = np.unique(edge[edge > 0])
    return np.asarray(~np.isin(labels, touching))


def frame_dynamic_range(
    image: NDArrayFloatType,
    *,
    saturation_level: float,
    noise_sigma: float,
    marker_value: float | None,
) -> DynamicRangeStats:
    """Dynamic-range statistics of one frame's covered pixels in its native units.

    The resample border (see :func:`covered_pixel_mask`) is left out of every
    statistic, so the floor is the frame's own and a real and a simulated frame
    compare on the same pixels.

    Parameters:
        image: 2-D frame.
        saturation_level: Full-scale value in the frame's units (for
            calibrated frames, the DN full scale propagated through the
            frame's calibration transform).
        noise_sigma: Per-pixel noise sigma in the frame's units (from the
            FOM 1 paired-difference estimator); defines the near-floor band.  NaN,
            the value for a frame lacking a sky patch, takes the frame's robust
            sigma instead: 1.4826 times the median absolute deviation of its pixels
            about their median.  Real and simulated frames alike take this rule.
        marker_value: The camera's missing-data marker, possibly NaN, or None for
            a raw-count product (see :func:`covered_pixel_mask`).

    Returns:
        The per-frame statistics.
    """
    frame = np.asarray(image, dtype=np.float64)
    arr = frame[covered_pixel_mask(frame, marker_value)]
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        nan_percentiles = tuple(float('nan') for _ in SIGNAL_PERCENTILES)
        return DynamicRangeStats(
            frac_saturated=float('nan'),
            frac_near_floor=float('nan'),
            percentiles=nan_percentiles,
        )
    floor = float(np.percentile(arr, 1.0))
    if np.isfinite(noise_sigma):
        band = max(float(noise_sigma), 0.0)
    else:
        band = _MAD_TO_SIGMA * float(np.median(np.abs(arr - np.median(arr))))
    frac_saturated = float(np.count_nonzero(arr >= saturation_level)) / arr.size
    frac_near_floor = float(np.count_nonzero(arr <= floor + band)) / arr.size
    percentiles = tuple(float(np.percentile(arr, p)) for p in SIGNAL_PERCENTILES)
    return DynamicRangeStats(
        frac_saturated=frac_saturated,
        frac_near_floor=frac_near_floor,
        percentiles=percentiles,
    )


def stratify_by_exposure(
    exposures_sec: Sequence[float | None],
    *,
    edges_sec: Sequence[float] = (0.05, 0.5, 5.0),
) -> dict[str, list[int]]:
    """Group frame indices into exposure strata.

    The default edges split at 50 ms, 500 ms, and 5 s, giving four strata
    that separate the short satellite snaps from the long ring and
    star-field exposures across the cohort instruments.  Frames with no
    recorded exposure land in the ``'unknown'`` stratum, which callers
    should compare only frame-by-frame (it mixes regimes).

    Parameters:
        exposures_sec: Per-frame exposure, or None where unrecorded.
        edges_sec: Ascending stratum boundaries in seconds.

    Returns:
        Mapping from stratum label to the indices of its frames.  Labels
        are ``'lt_<edge>'``, ``'<lo>_to_<hi>'``, ``'ge_<edge>'``, and
        ``'unknown'``; only populated strata appear.
    """
    boundaries = [float(e) for e in edges_sec]
    labels: list[str] = []
    labels.append(f'lt_{boundaries[0]:g}s')
    labels.extend(
        f'{boundaries[i]:g}s_to_{boundaries[i + 1]:g}s' for i in range(len(boundaries) - 1)
    )
    labels.append(f'ge_{boundaries[-1]:g}s')
    strata: dict[str, list[int]] = defaultdict(list)
    for idx, exposure in enumerate(exposures_sec):
        if exposure is None or not np.isfinite(exposure):
            strata['unknown'].append(idx)
            continue
        stratum = int(np.searchsorted(boundaries, float(exposure), side='right'))
        strata[labels[stratum]].append(idx)
    return dict(strata)
