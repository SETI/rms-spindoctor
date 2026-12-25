"""Global image-quality helpers used during orchestrator preflight.

Three image-level checks happen before any technique runs.  This module owns
the implementations:

- ``saturation_mask``: pixels at or above the per-instrument full-well DN.
- ``cosmic_ray_mask``: single-pixel spikes above 5 sigma over a median-3x3
  neighborhood.
- ``grow_cosmic_ray_hits``: the flagged pixels grown along the bright structure
  they belong to, so a track wider than one pixel is covered whole.

Each helper operates on the entire image and produces a boolean mask
consumed by feature extractors and the gradient computation.  Image-side
operations are global by design -- no helper here crops to a predicted
position.
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import (
    binary_dilation,
    binary_propagation,
    label,
    maximum,
    median_filter,
)

from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType

__all__ = [
    'COSMIC_RAY_MIN_READ_NEIGHBORS',
    'cosmic_ray_mask',
    'grow_cosmic_ray_hits',
    'saturation_mask',
]


COSMIC_RAY_MIN_READ_NEIGHBORS: int = 5
"""Fewest read pixels a 3x3 neighborhood needs for its median to flag a cosmic ray.

Five of nine is a majority, the fewest for which the median is robust to the pixel's own
spike; a pixel with fewer read neighbors is never flagged.
"""


def saturation_mask(image: NDArrayFloatType, *, full_well_dn: float) -> NDArrayBoolType:
    """Boolean mask with True where pixels are at or above the saturation DN.

    Parameters:
        image: 2-D float input array.
        full_well_dn: Per-instrument saturation DN.  Pixels at or above this
            value are flagged as saturated.

    Returns:
        Boolean mask of the same shape as ``image``.

    Raises:
        TypeError: if ``image`` is not 2-D.
    """
    if image.ndim != 2:
        raise TypeError(f'saturation_mask requires a 2-D image; got ndim={image.ndim}')
    return image >= full_well_dn


def cosmic_ray_mask(
    image: NDArrayFloatType,
    *,
    image_noise_sigma: float,
    k_sigma: float = 5.0,
    unread_mask: NDArrayBoolType | None = None,
) -> NDArrayBoolType:
    """Boolean mask flagging single-pixel spikes above a sigma threshold.

    Compares each pixel against a 3x3 median around it (reflect boundary
    handling); pixels whose excess over the local median exceeds
    ``k_sigma * image_noise_sigma`` are flagged.  Suitable as a cheap
    pre-detection step that prevents single hot pixels from masquerading
    as star detections in pattern matching.

    Unread pixels have no measurement, and no value one holds is used.  The median
    beside them is taken over the read pixels of the 3x3 neighborhood, and a pixel with
    fewer than ``COSMIC_RAY_MIN_READ_NEIGHBORS`` read pixels in it (itself included) is
    never flagged, because a median of fewer is not robust.  An unread pixel is never
    flagged.

    Parameters:
        image: 2-D float input array.
        image_noise_sigma: Global MAD-based noise sigma (DN units); typically
            from ``estimate_image_noise_sigma``.
        k_sigma: Multiplier on ``image_noise_sigma`` (default 5).
        unread_mask: ``True`` where a pixel is unread, of the same shape as
            ``image``; ``None`` when none is.

    Returns:
        Boolean mask of the same shape as ``image``.

    Raises:
        TypeError: if ``image`` is not 2-D.
        ValueError: if ``image_noise_sigma`` is non-positive.
    """
    if image.ndim != 2:
        raise TypeError(f'cosmic_ray_mask requires a 2-D image; got ndim={image.ndim}')
    if image_noise_sigma <= 0.0:
        raise ValueError(f'image_noise_sigma must be positive; got {image_noise_sigma}')
    unread = np.zeros(image.shape, dtype=bool) if unread_mask is None else unread_mask
    a = np.where(unread, 0.0, image).astype(np.float64)
    med = median_filter(a, size=3, mode='reflect')
    thin = np.zeros(image.shape, dtype=bool)
    if unread.any():
        # Re-take the median over the read pixels wherever the 3x3 neighborhood holds an
        # unread one.  numpy's 'symmetric' padding is scipy's 'reflect'.
        beside = binary_dilation(unread, structure=np.ones((3, 3), bool)) & ~unread
        rows, cols = np.nonzero(beside)
        present = np.pad(np.where(unread, np.nan, a), 1, mode='symmetric')
        windows = sliding_window_view(present, (3, 3))[rows, cols].reshape(-1, 9)
        counts = np.count_nonzero(~np.isnan(windows), axis=1)
        enough = counts >= COSMIC_RAY_MIN_READ_NEIGHBORS
        med[rows[enough], cols[enough]] = np.nanmedian(windows[enough], axis=1)
        thin[rows[~enough], cols[~enough]] = True
    threshold = k_sigma * image_noise_sigma
    mask: NDArrayBoolType = (a - med) > threshold
    mask &= ~unread & ~thin
    return mask


def grow_cosmic_ray_hits(
    image: NDArrayFloatType,
    hits: NDArrayBoolType,
    *,
    background: float,
    floor: float,
    fraction: float,
    max_region_px: int,
    unread_mask: NDArrayBoolType | None = None,
) -> NDArrayBoolType:
    """Grow flagged cosmic-ray pixels along the bright structure they sit in.

    ``cosmic_ray_mask`` compares each pixel with its 3x3 median, so a track two or
    more pixels wide has a median as bright as the track and only its ends are
    flagged.  Each flagged pixel is grown into the connected pixels that stand above
    ``background`` by at least ``fraction`` of the brightest flagged excess in the
    same connected bright region (hysteresis growth, as in LACosmic's neighbor
    growing).  A region without a flagged pixel is left alone, as is a region of more
    than ``max_region_px`` pixels, which is a body and not a track.  Growth stops at
    pixels fainter than that fraction, so it follows a track without spreading
    through a body that is dimmer than the track.  The size cap is the only test that
    separates a track from a body, so a body of ``max_region_px`` pixels or fewer
    that holds a flagged pixel is grown whole, as far as its pixels reach the
    fraction.

    Parameters:
        image: 2-D float input array.
        hits: Boolean mask of the flagged pixels, of the same shape as ``image``.
        background: The image's background level.
        floor: The smallest excess over ``background`` of a pixel that can join a
            bright region.
        fraction: The fraction of a region's brightest flagged excess that a pixel
            needs to be grown into.
        max_region_px: The largest bright region, in pixels, that is grown; a larger
            region is a body and its flags are left as they are.
        unread_mask: ``True`` where a pixel is unread, of the same shape as ``image``;
            ``None`` when none is.  An unread pixel is never part of a bright region, and
            ``background`` must be taken over the read pixels.

    Returns:
        Boolean mask of the same shape as ``image``, holding ``hits`` and the grown
        pixels.
    """
    excess = np.asarray(image, np.float64) - background
    if unread_mask is not None:
        excess = np.where(unread_mask, -np.inf, excess)
    regions, count = label(excess > floor, structure=np.ones((3, 3), bool))
    sizes = np.bincount(regions.ravel(), minlength=count + 1)
    seeded = np.unique(regions[hits & (regions > 0)])
    seeded = seeded[sizes[seeded] <= max_region_px]
    if seeded.size == 0:
        return hits.copy()
    needed = np.full(count + 1, np.inf)
    needed[seeded] = fraction * np.asarray(
        maximum(np.where(hits, excess, -np.inf), regions, seeded)
    )
    reach = (excess >= needed[regions]) | hits
    grown: NDArrayBoolType = binary_propagation(hits, mask=reach, structure=np.ones((3, 3), bool))
    return grown
