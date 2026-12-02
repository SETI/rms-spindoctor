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
    'cosmic_ray_mask',
    'grow_cosmic_ray_hits',
    'saturation_mask',
]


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
    missing_mask: NDArrayBoolType | None = None,
) -> NDArrayBoolType:
    """Boolean mask flagging single-pixel spikes above a sigma threshold.

    Compares each pixel against a 3x3 median around it (reflect boundary
    handling); pixels whose excess over the local median exceeds
    ``k_sigma * image_noise_sigma`` are flagged.  Suitable as a cheap
    pre-detection step that prevents single hot pixels from masquerading
    as star detections in pattern matching.

    Missing pixels have no measurement.  The median beside them is taken over
    the pixels that are not missing, so a read line between lost lines is not
    measured against their fill, and a missing pixel is never flagged.

    Parameters:
        image: 2-D float input array.
        image_noise_sigma: Global MAD-based noise sigma (DN units); typically
            from ``estimate_image_noise_sigma``.
        k_sigma: Multiplier on ``image_noise_sigma`` (default 5).
        missing_mask: ``True`` where a pixel is missing, of the same shape as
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
    a = image.astype(np.float64)
    med = median_filter(a, size=3, mode='reflect')
    if missing_mask is not None and missing_mask.any():
        # Re-take the median over the present pixels wherever the 3x3 neighborhood holds
        # a missing one.  numpy's 'symmetric' padding is scipy's 'reflect'.
        beside = binary_dilation(missing_mask, structure=np.ones((3, 3), bool)) & ~missing_mask
        rows, cols = np.nonzero(beside)
        present = np.pad(np.where(missing_mask, np.nan, a), 1, mode='symmetric')
        windows = sliding_window_view(present, (3, 3))[rows, cols].reshape(-1, 9)
        med[rows, cols] = np.nanmedian(windows, axis=1)
    threshold = k_sigma * image_noise_sigma
    mask: NDArrayBoolType = (a - med) > threshold
    if missing_mask is not None:
        mask &= ~missing_mask
    return mask


def grow_cosmic_ray_hits(
    image: NDArrayFloatType,
    hits: NDArrayBoolType,
    *,
    background: float,
    floor: float,
    fraction: float,
    max_region_px: int,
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

    Returns:
        Boolean mask of the same shape as ``image``, holding ``hits`` and the grown
        pixels.
    """
    excess = np.asarray(image, np.float64) - background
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
