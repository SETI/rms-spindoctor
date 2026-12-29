"""Source isolation for the star techniques: is a detection a point source standing alone.

A ridge of a ring or a limb, or a cosmic-ray track, is a peak of the matched-filter
response but runs through the annulus around it; a star falls to the background inside
it.  The star field's source detection, the unique match, and the window searches all
apply this one test.  The submodule is private; its functions carry no underscore prefix
because the star techniques import them.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from scipy.ndimage import binary_dilation, correlate, label, maximum_filter

from spindoctor.nav_model.stars.detection import masked_matched_filter_image
from spindoctor.nav_technique._star_helpers import gaussian_psf_kernel
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType

__all__ = [
    'is_isolated_point_source',
    'isolated_beside_bleed',
    'isolated_response',
    'isolation_lookup',
    'isolation_radii',
]

#: A bleed runs at least this many rows farther along its column than its saturated core is
#: wide; a round saturated core, or one that tapers over a row on each side, is not one.
_BLEED_MIN_EXTRA_ROWS = 3


def isolation_radii(inner_px: int, outer_px: int, smear_px: float) -> tuple[int, int]:
    """Return the isolation annulus radii widened for a smeared star.

    A star smeared over ``smear_px`` pixels reaches half that length either side of
    its center, so the annulus moves out by that much: the star's own streak does not
    cross it, while a ridge of a ring or a cosmic-ray track crosses an annulus of any
    radius.

    Parameters:
        inner_px: Inner radius for an unsmeared star, in pixels.
        outer_px: Outer radius for an unsmeared star, in pixels.
        smear_px: Expected smear length in pixels.

    Returns:
        ``(inner, outer)`` radii in whole pixels.
    """
    margin = math.ceil(max(smear_px, 0.0) / 2.0)
    return inner_px + margin, outer_px + margin


def _annulus_footprint(inner_px: int, outer_px: int) -> NDArrayBoolType:
    """Return a boolean annulus footprint of radii ``[inner_px, outer_px]``.

    Parameters:
        inner_px: Inner radius in pixels (inclusive).
        outer_px: Outer radius in pixels (inclusive); the footprint is
            ``2 * outer_px + 1`` pixels square.

    Returns:
        A ``(2 * outer_px + 1, 2 * outer_px + 1)`` boolean array, True on the
        annulus.
    """
    grid_v, grid_u = np.mgrid[-outer_px : outer_px + 1, -outer_px : outer_px + 1]
    radius = np.hypot(grid_v, grid_u)
    footprint: NDArrayBoolType = (radius >= inner_px) & (radius <= outer_px)
    return footprint


def isolated_response(
    response: NDArrayFloatType,
    *,
    inner_px: int,
    outer_px: int,
    max_ratio: float,
    min_valid_fraction: float,
) -> NDArrayBoolType:
    """Return where a matched-filter response is an isolated peak.

    Over an annulus of radii ``[inner_px, outer_px]`` around each pixel, the
    brightest response may exceed the annulus mean by less than ``max_ratio``
    of the pixel's own height above that mean.  A point source falls to the
    background well inside the annulus, so its annulus is flat; a ridge along a
    ring or a limb, or a cosmic-ray track, crosses the annulus and lifts its
    maximum to nearly the peak.

    A response of ``-inf`` is invalid (``masked_matched_filter_image`` returns it where
    too little of the kernel was read).  The annulus mean and maximum are taken over its
    valid pixels only.  A pixel is isolated only when its own response is valid and at
    least ``min_valid_fraction`` of its annulus is valid, the part of the annulus beyond
    the array counting as invalid.

    Parameters:
        response: Matched-filter response image, ``-inf`` where invalid.
        inner_px: Inner annulus radius in pixels.
        outer_px: Outer annulus radius in pixels.
        max_ratio: Largest allowed ratio of the annulus maximum's excess over
            the annulus mean to the pixel's excess over it.
        min_valid_fraction: Least fraction of the annulus's pixels that must be valid.

    Returns:
        Boolean array of ``response``'s shape, True where the pixel is isolated.
    """
    annulus = _annulus_footprint(inner_px, outer_px)
    weights = annulus.astype(np.float64)
    valid = np.isfinite(response)
    valid_count = correlate(valid.astype(np.float64), weights, mode='constant', cval=0.0)
    valid_sum = correlate(np.where(valid, response, 0.0), weights, mode='constant', cval=0.0)
    has_valid = valid_count > 0.0
    annulus_mean = np.where(has_valid, valid_sum / np.where(has_valid, valid_count, 1.0), 0.0)
    annulus_max = maximum_filter(response, footprint=annulus, mode='constant', cval=-np.inf)
    annulus_max = np.where(np.isfinite(annulus_max), annulus_max, 0.0)
    own = np.where(valid, response, 0.0)
    isolated: NDArrayBoolType = (
        valid
        & has_valid
        & (valid_count >= min_valid_fraction * float(annulus.sum()))
        & (annulus_max - annulus_mean < max_ratio * (own - annulus_mean))
    )
    return isolated


def _own_bleed(
    saturated: NDArrayBoolType,
    peak_vu: tuple[int, int],
    *,
    reach_px: int,
    margin_px: int,
) -> NDArrayBoolType | None:
    """Return the pixels of a saturated source's own bleed, else None.

    The core is the saturated pixels within one pixel of the peak.  The bleed is the
    run of consecutive rows that hold a saturated pixel within the core's columns,
    measured from ``saturated`` itself; charge past the full well moves along a column of
    the sensor, so a bleed runs along the rows' index and a saturated row (a line of
    saturated pixels along a line of the image) is not one.  The pixels of the run grow by
    ``margin_px`` on every side, the reach of the matched filter over its edge.  A saturated
    ridge that crosses the run is left in the annulus beyond the margin, and one that does
    not touch it is not part of it.  The run reaches at least ``_BLEED_MIN_EXTRA_ROWS``
    rows farther than the core is wide, as a round saturated core has no bleed and leaving
    out its surroundings would hide a neighbor.  A star's core is wider than the charge it
    bleeds, so the peak must sit at the widest rows of the saturated pixels joined to the
    core over the run, and some row of the run must be narrower: a peak along a bleed's
    tail, or on a saturated column of one width, has no core of its own.

    Parameters:
        saturated: ``True`` where a pixel is saturated.
        peak_vu: ``(v, u)`` pixel of the source's matched-filter peak, in the array.
        reach_px: Radius in pixels of the neighborhood read around the peak.
        margin_px: Pixels the run grows by on every side.

    Returns:
        A boolean array of ``saturated``'s shape, True on the bleed; ``None`` when no
        saturated pixel lies within one pixel of the peak, when the saturated run is
        under ``_BLEED_MIN_EXTRA_ROWS`` rows longer than the core is wide, which is not a
        bleed, or when the peak is not at a core wider than its bleed.
    """
    peak_v, peak_u = peak_vu
    h, w = saturated.shape
    v_lo, v_hi = max(0, peak_v - reach_px), min(h, peak_v + reach_px + 1)
    u_lo, u_hi = max(0, peak_u - reach_px), min(w, peak_u + reach_px + 1)
    sub = saturated[v_lo:v_hi, u_lo:u_hi]
    cv, cu = peak_v - v_lo, peak_u - u_lo
    core = np.zeros_like(sub)
    core[max(0, cv - 1) : cv + 2, max(0, cu - 1) : cu + 2] = True
    core &= sub
    if not core.any():
        return None
    core_rows = np.flatnonzero(core.any(axis=1))
    core_cols = np.flatnonzero(core.any(axis=0))
    # The lines (rows) of columns [first, last] that hold a saturated pixel, in an unbroken
    # run through the core.
    in_band = np.zeros_like(sub)
    in_band[:, core_cols[0] : core_cols[-1] + 1] = sub[:, core_cols[0] : core_cols[-1] + 1]
    first, last = _unbroken(np.asarray(in_band.any(axis=1)), int(core_rows[0]), int(core_rows[-1]))
    labels, _ = label(sub, structure=np.ones((3, 3), dtype=bool))
    joined = np.isin(labels, np.unique(labels[core]))
    widths = joined[first : last + 1].sum(axis=1)
    if last - first + 1 < int(widths.max()) + _BLEED_MIN_EXTRA_ROWS:
        return None
    core_widths = joined[core_rows[0] : core_rows[-1] + 1].sum(axis=1)
    if core_widths.max() < widths.max() or widths.min() == widths.max():
        return None
    run = np.zeros_like(sub)
    run[first : last + 1, :] = in_band[first : last + 1, :]
    # SciPy repeats a dilation of zero iterations until nothing changes, so none is run.
    grown = (
        binary_dilation(run, structure=np.ones((3, 3), dtype=bool), iterations=margin_px)
        if margin_px > 0
        else run
    )
    out = np.zeros_like(saturated)
    out[v_lo:v_hi, u_lo:u_hi] = grown
    return out


def _unbroken(held: NDArrayBoolType, first: int, last: int) -> tuple[int, int]:
    """Return the span of an unbroken run of True entries that contains ``[first, last]``.

    Parameters:
        held: ``True`` where a line holds a saturated pixel.
        first: First index of the core, which ``held`` holds.
        last: Last index of the core, which ``held`` holds.

    Returns:
        ``(start, stop)``, both inclusive.
    """
    start, stop = first, last
    while start > 0 and held[start - 1]:
        start -= 1
    while stop < held.size - 1 and held[stop + 1]:
        stop += 1
    return start, stop


def isolated_beside_bleed(
    response: NDArrayFloatType,
    saturated: NDArrayBoolType,
    peak_vu: tuple[int, int],
    *,
    inner_px: int,
    outer_px: int,
    max_ratio: float,
    min_valid_fraction: float,
    margin_px: int,
) -> bool:
    """Return whether a saturated source is isolated once its own bleed is left out.

    A saturated star bleeds along a column of the sensor farther than its isolation
    annulus is wide, so its own light crosses the annulus and the star fails
    :func:`isolated_response`.  This test is that one for a single peak with the
    pixels of the star's own bleed (:func:`_own_bleed`) left out of the annulus: a
    ridge of a ring or a limb still lifts the annulus maximum wherever it crosses
    what remains.  The annulus's validity fraction is judged over the pixels not left
    out.  A peak with no saturated pixel in its core has no bleed, and is not isolated
    here.

    Parameters:
        response: Matched-filter response image, ``-inf`` where invalid.
        saturated: ``True`` where a pixel of the image is saturated, in ``response``'s
            shape.
        peak_vu: ``(v, u)`` pixel of the source's peak.
        inner_px: Inner annulus radius in pixels.
        outer_px: Outer annulus radius in pixels.
        max_ratio: Largest allowed ratio of the annulus maximum's excess over the annulus
            mean to the peak's excess over it.
        min_valid_fraction: Least fraction of the annulus's remaining pixels that must be
            valid.
        margin_px: Pixels the bleed is grown by on every side (:func:`_own_bleed`).

    Returns:
        True when the peak is isolated apart from its own bleed.
    """
    bleed = _own_bleed(saturated, peak_vu, reach_px=outer_px + margin_px + 1, margin_px=margin_px)
    if bleed is None:
        return False
    peak_v, peak_u = peak_vu
    own = float(response[peak_v, peak_u])
    if not math.isfinite(own):
        return False
    h, w = response.shape
    grid_v, grid_u = np.mgrid[-outer_px : outer_px + 1, -outer_px : outer_px + 1]
    radius = np.hypot(grid_v, grid_u)
    ring = (radius >= inner_px) & (radius <= outer_px)
    ring_v = grid_v[ring] + peak_v
    ring_u = grid_u[ring] + peak_u
    inside = (ring_v >= 0) & (ring_v < h) & (ring_u >= 0) & (ring_u < w)
    kept = np.ones(ring_v.shape, bool)
    kept[inside] = ~bleed[ring_v[inside], ring_u[inside]]
    n_kept = int(kept.sum())
    if n_kept == 0:
        return False
    values = np.full(ring_v.shape, -np.inf)
    values[inside] = response[ring_v[inside], ring_u[inside]]
    values = values[kept]
    finite = np.isfinite(values)
    if int(finite.sum()) < min_valid_fraction * n_kept or not finite.any():
        return False
    mean = float(values[finite].mean())
    return bool(float(values[finite].max()) - mean < max_ratio * (own - mean))


def _padded_patch(
    image_ext: NDArrayFloatType | NDArrayBoolType,
    missing_mask_ext: NDArrayBoolType | None,
    rows: tuple[int, int],
    cols: tuple[int, int],
) -> tuple[NDArrayFloatType, NDArrayBoolType]:
    """Return the image rows and columns ``[lo, hi)``, the part beyond the image unread.

    Parameters:
        image_ext: 2-D extfov image array, or a boolean mask, read as ``1.0`` where
            ``True``; only the patch is converted.
        missing_mask_ext: ``True`` where a pixel is unread; ``None`` when none is.
        rows: ``(lo, hi)`` rows of the patch, which may reach beyond the image.
        cols: ``(lo, hi)`` columns of the patch, which may reach beyond the image.

    Returns:
        ``(patch, unread)``; a pixel beyond the image holds ``0.0`` and is unread.
    """
    h, w = image_ext.shape
    v_lo, v_hi = max(0, rows[0]), min(h, rows[1])
    u_lo, u_hi = max(0, cols[0]), min(w, cols[1])
    pad = ((v_lo - rows[0], rows[1] - v_hi), (u_lo - cols[0], cols[1] - u_hi))
    unread = (
        np.zeros((v_hi - v_lo, u_hi - u_lo), dtype=bool)
        if missing_mask_ext is None
        else np.asarray(missing_mask_ext[v_lo:v_hi, u_lo:u_hi], bool)
    )
    patch = np.where(unread, 0.0, np.asarray(image_ext[v_lo:v_hi, u_lo:u_hi], np.float64))
    return (
        np.pad(patch, pad, mode='constant', constant_values=0.0),
        np.pad(unread, pad, mode='constant', constant_values=True),
    )


def is_isolated_point_source(
    image_ext: NDArrayFloatType,
    detection_vu: tuple[float, float],
    *,
    sigma_px: float,
    kernel_half_px: int,
    inner_px: int,
    outer_px: int,
    max_ratio: float,
    missing_mask_ext: NDArrayBoolType | None,
    saturated_mask_ext: NDArrayBoolType | None,
    min_energy_fraction: float,
    min_valid_fraction: float,
) -> bool:
    """Return whether a detection is an isolated point source.

    Applies :func:`isolated_response` to the matched-filter response of a patch
    of the image around the detection, at the brightest response within a pixel
    of the detection's centroid.  This is the test the star field's source
    detection applies to every source, applied to one detection.  The response is the
    masked one, which skips every unread pixel; a detection near the array edge gets a
    patch completed with unread pixels.  A saturated source that fails is tested again
    with its own bleed left out of the annulus (:func:`isolated_beside_bleed`).

    Parameters:
        image_ext: 2-D extfov image array the detection was made in.
        detection_vu: ``(v, u)`` centroid of the detection.
        sigma_px: PSF sigma of the matched-filter kernel, in pixels.
        kernel_half_px: Half-width of the matched-filter kernel, in pixels.
        inner_px: Inner annulus radius in pixels.
        outer_px: Outer annulus radius in pixels.
        max_ratio: Largest allowed ratio of the annulus maximum's excess over
            the annulus mean to the peak's excess over it.
        missing_mask_ext: ``True`` where a pixel is unread; ``None`` when none is.
        saturated_mask_ext: ``True`` where a pixel is saturated; ``None`` when none is.
        min_energy_fraction: Least fraction of the kernel's energy on the read pixels
            for the response to be valid.
        min_valid_fraction: Least fraction of the annulus that must hold a valid
            response.

    Returns:
        True when the detection's peak is isolated.
    """
    reach = outer_px + kernel_half_px + 2
    h, w = image_ext.shape
    v_c = min(max(round(detection_vu[0]), 0), h - 1)
    u_c = min(max(round(detection_vu[1]), 0), w - 1)
    patch, unread = _padded_patch(
        image_ext,
        missing_mask_ext,
        (v_c - reach, v_c + reach + 1),
        (u_c - reach, u_c + reach + 1),
    )
    response = masked_matched_filter_image(
        patch,
        unread,
        kernel=gaussian_psf_kernel(sigma_px, size=2 * kernel_half_px + 1),
        min_energy_fraction=min_energy_fraction,
    )
    isolated = isolated_response(
        response,
        inner_px=inner_px,
        outer_px=outer_px,
        max_ratio=max_ratio,
        min_valid_fraction=min_valid_fraction,
    )
    core = response[reach - 1 : reach + 2, reach - 1 : reach + 2]
    dv, du = np.unravel_index(int(np.argmax(core)), core.shape)
    peak = (reach - 1 + int(dv), reach - 1 + int(du))
    if isolated[peak] or saturated_mask_ext is None:
        return bool(isolated[peak])
    saturated, _ = _padded_patch(
        saturated_mask_ext,
        None,
        (v_c - reach, v_c + reach + 1),
        (u_c - reach, u_c + reach + 1),
    )
    return isolated_beside_bleed(
        response,
        saturated > 0.5,
        peak,
        inner_px=inner_px,
        outer_px=outer_px,
        max_ratio=max_ratio,
        min_valid_fraction=min_valid_fraction,
        margin_px=kernel_half_px,
    )


def isolation_lookup(
    image_ext: NDArrayFloatType,
    bounds: tuple[int, int, int, int],
    *,
    sigma_px: float,
    kernel_half_px: int,
    inner_px: int,
    outer_px: int,
    max_ratio: float,
    missing_mask_ext: NDArrayBoolType | None,
    saturated_mask_ext: NDArrayBoolType | None,
    min_energy_fraction: float,
    min_valid_fraction: float,
) -> Callable[[tuple[float, float]], bool]:
    """Return :func:`is_isolated_point_source` for detections in one window, built once.

    The matched-filter response and its isolation map are computed once over the window
    grown by the reach the single-detection test reads, with the image completed by
    unread pixels beyond its edges as that test completes it, so each lookup returns what
    :func:`is_isolated_point_source` returns for a detection in the window, at the cost of
    one array read instead of one filter pass per detection.  A saturated source that fails
    is tested again with its own bleed left out of the annulus
    (:func:`isolated_beside_bleed`); an unsaturated one costs nothing more.

    Parameters:
        image_ext: 2-D extfov image array.
        bounds: ``(v_lo, v_hi, u_lo, u_hi)`` of the window, from
            :func:`search_window_bounds`.
        sigma_px: PSF sigma of the matched-filter kernel, in pixels.
        kernel_half_px: Half-width of the matched-filter kernel, in pixels.
        inner_px: Inner annulus radius in pixels.
        outer_px: Outer annulus radius in pixels.
        max_ratio: Largest allowed ratio of the annulus maximum's excess over the annulus
            mean to the peak's excess over it.
        missing_mask_ext: ``True`` where a pixel is unread; ``None`` when none is.
        saturated_mask_ext: ``True`` where a pixel is saturated; ``None`` when none is.
        min_energy_fraction: Least fraction of the kernel's energy on the read pixels
            for the response to be valid.
        min_valid_fraction: Least fraction of the annulus that must hold a valid
            response.

    Returns:
        A function of a detection's ``(v, u)`` centroid, which must lie in the window,
        returning whether the detection is isolated.
    """
    reach = outer_px + kernel_half_px + 2
    h, w = image_ext.shape
    v_lo, v_hi, u_lo, u_hi = bounds
    pv_lo, pv_hi = v_lo - reach - 1, v_hi + reach + 1
    pu_lo, pu_hi = u_lo - reach - 1, u_hi + reach + 1
    patch, unread = _padded_patch(image_ext, missing_mask_ext, (pv_lo, pv_hi), (pu_lo, pu_hi))
    response = masked_matched_filter_image(
        patch,
        unread,
        kernel=gaussian_psf_kernel(sigma_px, size=2 * kernel_half_px + 1),
        min_energy_fraction=min_energy_fraction,
    )
    isolated = isolated_response(
        response,
        inner_px=inner_px,
        outer_px=outer_px,
        max_ratio=max_ratio,
        min_valid_fraction=min_valid_fraction,
    )

    saturated: NDArrayBoolType | None = None
    if saturated_mask_ext is not None:
        padded, _ = _padded_patch(saturated_mask_ext, None, (pv_lo, pv_hi), (pu_lo, pu_hi))
        saturated = padded > 0.5

    def lookup(detection_vu: tuple[float, float]) -> bool:
        v_c = min(max(round(detection_vu[0]), 0), h - 1) - pv_lo
        u_c = min(max(round(detection_vu[1]), 0), w - 1) - pu_lo
        core = response[v_c - 1 : v_c + 2, u_c - 1 : u_c + 2]
        dv, du = np.unravel_index(int(np.argmax(core)), core.shape)
        peak = (v_c - 1 + int(dv), u_c - 1 + int(du))
        if isolated[peak] or saturated is None:
            return bool(isolated[peak])
        return isolated_beside_bleed(
            response,
            saturated,
            peak,
            inner_px=inner_px,
            outer_px=outer_px,
            max_ratio=max_ratio,
            min_valid_fraction=min_valid_fraction,
            margin_px=kernel_half_px,
        )

    return lookup
