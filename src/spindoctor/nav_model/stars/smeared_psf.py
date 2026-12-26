"""Smear-aware PSF rendering helpers.

When the spacecraft attitude rate is non-zero during an exposure, stars
smear into trails along the per-pixel motion vector.  ``psfmodel`` exposes
a smear-aware ``eval_rect(..., movement=, movement_granularity=)`` API
that integrates the PSF along the trail.  These helpers build the small
postage stamp returned by that call and choose a sensible
``movement_granularity`` from the smear amplitude.

A second helper computes the per-image smear vector ``(my, mx)`` (in
pixels) from the SPICE pointing brackets at the start and end of the
exposure, exposed as a free function so the orchestrator can drive it
from ``NavContext`` without subclassing the obs.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
from scipy import ndimage

if TYPE_CHECKING:  # pragma: no cover - typing-only import
    from psfmodel import PSF

    from spindoctor.obs import ObsSnapshot
    from spindoctor.support.types import MutableStar, NDArrayBoolType, NDArrayFloatType

__all__ = [
    'MIN_MEASURED_SMEAR_PX',
    'compute_smear_vector_px',
    'measure_image_smear',
    'movement_granularity_px',
    'render_smeared_psf',
    'smear_length_px',
]

# A measured smear shorter than this is the sampled point-spread function and the stray
# readout lines near a source, not motion; a smear this short does not change the isolation test.
MIN_MEASURED_SMEAR_PX = 4.0

_SMEAR_PEAK_SIGMA = 15.0
_SMEAR_EDGE_FRACTION = 0.15
_SMEAR_EDGE_SIGMA = 4.0
_SMEAR_BOX_HALF_PX = 14
_SMEAR_PEAK_WINDOW_HALF_PX = 5
_SMEAR_MAX_STAMP_PIXELS = 120
# A source of fewer pixels than this has too few for its second moments to give an axis.
_SMEAR_MIN_SOURCE_PIXELS = 5
_SMEAR_MAX_STARS = 30
# A star's wings reach the pixels on both sides of its stamp; a readout line's do not.
_SMEAR_MIN_WING_RATIO = 0.02
_SMEAR_MIN_STARS = 4
_SMEAR_AXIS_TOLERANCE_RAD = math.radians(25.0)
# The sources that agree on the axis are at least this fraction of those measured, so the
# axis is the frame's and not that of a minority of tails or lines.
_SMEAR_MIN_AGREE_FRACTION = 0.5
# A line artifact runs across the whole stamp, so each row's and column's level is read from
# this many pixels at both of its ends, beyond any streak, and removed.
_SMEAR_LINE_BORDER_PX = 4
# A star's streak is at least this many pixels thick (second-moment standard deviation, its
# wings below the source threshold included); a source with nothing beside its one row or
# column is a line artifact.
_SMEAR_MIN_CROSS_SD_PX = 0.15
# Image motion draws every star as the same vector, so the lengths of the sources that agree
# on the axis differ by at most this fraction of their median (median absolute deviation).
_SMEAR_MAX_LENGTH_SPREAD = 0.12


def smear_length_px(move_v: float, move_u: float) -> float:
    """Return the smear length ``sqrt(my**2 + mx**2)`` in pixels.

    Parameters:
        move_v: Per-exposure smear amplitude along the V (row) axis.
        move_u: Per-exposure smear amplitude along the U (column) axis.

    Returns:
        Euclidean smear length in pixels (always >= 0).
    """
    return float(np.hypot(move_v, move_u))


def movement_granularity_px(move_v: float, move_u: float, *, max_steps: int = 50) -> float:
    """Choose the ``movement_granularity`` step for ``psf.eval_rect``.

    Targets at most ``max_steps`` integration samples along the smear
    path, clamped to ``[0.1, 1.0]`` pixels per sample.  The lower bound
    keeps the integration tractable for very short smears; the upper
    bound keeps long smears from sub-sampling the PSF.

    Parameters:
        move_v: Per-exposure smear amplitude along V.
        move_u: Per-exposure smear amplitude along U.
        max_steps: Maximum samples along the smear (default 50).

    Returns:
        Step size in pixels per integration sample.
    """
    if max_steps <= 0:
        raise ValueError(f'max_steps must be > 0; got {max_steps!r}')
    coarse = max(abs(move_v) / max_steps, abs(move_u) / max_steps)
    return float(np.clip(coarse, 0.1, 1.0))


def render_smeared_psf(
    psf: PSF,
    *,
    star: MutableStar,
    max_movement_steps: int,
) -> NDArrayFloatType:
    """Render one star's smeared PSF stamp.

    The output stamp shape is
    ``(2 * psf_half_v + 1) x (2 * psf_half_u + 1)`` where each half-size
    accounts for the PSF support plus the rounded smear amplitude.  The
    amplitude is folded into the half-sizes so the integrated stamp
    captures the entire trail without clipping.

    Parameters:
        psf: PSF instance from ``obs.star_psf()``.
        star: Star record carrying ``psf_size``, ``move_v``, ``move_u``,
            ``u``, ``v``, and ``dn``.
        max_movement_steps: Cap on the number of integration steps along
            the smear path; passed through to
            ``movement_granularity_px``.

    Returns:
        ``np.ndarray`` postage stamp containing the rendered PSF, in DN.
    """
    psf_half_u = int(star.psf_size[1] + np.round(abs(star.move_u))) // 2
    psf_half_v = int(star.psf_size[0] + np.round(abs(star.move_v))) // 2
    move_gran = movement_granularity_px(star.move_v, star.move_u, max_steps=max_movement_steps)
    # ``eval_rect`` measures its offset from the center pixel's lower edge --
    # 0.0 is the corner, 0.5 the center -- so the fraction it wants is the
    # fractional part of a uv coordinate, which is what the record carries.
    # ``math.floor`` and not ``int``: a star in the extended-FOV margin has a
    # negative uv, and truncation toward zero would hand ``eval_rect`` a
    # negative fraction where it wants one in [0, 1), displacing the stamp by a
    # whole pixel on that axis.
    u_frac = float(star.u - math.floor(star.u))
    v_frac = float(star.v - math.floor(star.v))
    stamp = psf.eval_rect(
        (psf_half_v * 2 + 1, psf_half_u * 2 + 1),
        offset=(v_frac, u_frac),
        scale=star.dn,
        movement=(star.move_v, star.move_u),
        movement_granularity=move_gran,
    )
    return np.asarray(stamp, dtype=np.float64)


def compute_smear_vector_px(obs: ObsSnapshot) -> tuple[float, float]:
    """Compute the per-image smear vector ``(my, mx)`` in pixels.

    Implements the design's "smear from SPICE bracket" approach: project
    the camera attitude at ``obs.time[0]`` and ``obs.time[1]`` into pixel
    coordinates by re-evaluating the frame center's RA/DEC through the obs
    FOV at both bracket times, and take the difference.  The result is
    the total per-exposure displacement of a star at the center of the
    FOV.

    Parameters:
        obs: Observation snapshot.

    Returns:
        Tuple ``(my, mx)`` in pixels (vertical, horizontal).
    """
    # ``obs.uv_from_ra_and_dec`` accepts ``tfrac`` in [0, 1] mapping the
    # exposure window onto a unit interval; tfrac=0 is the start ET and
    # tfrac=1 is the end ET.  Differencing the two projections of one fixed
    # sky direction gives the per-exposure pointing displacement at the FOV
    # center.  The direction is the center's own, read off the snapshot's
    # cached one-pixel center backplane.
    center_ra, center_dec = obs.center_ra_dec(apparent=True)
    center_uv0 = obs.uv_from_ra_and_dec(
        center_ra,
        center_dec,
        tfrac=0.0,
        apparent=True,
    )
    center_uv1 = obs.uv_from_ra_and_dec(
        center_ra,
        center_dec,
        tfrac=1.0,
        apparent=True,
    )
    u0, v0 = center_uv0.to_scalars()
    u1, v1 = center_uv1.to_scalars()
    return float(v1.vals) - float(v0.vals), float(u1.vals) - float(u0.vals)


def _remove_line_artifacts(stamp: NDArrayFloatType) -> NDArrayFloatType:
    """Return a stamp with the rows' and columns' own levels removed.

    A readout line raises a whole row or column across the stamp, far beyond the width of
    a star or its streak, so the level of a row (column) read from the pixels at its two
    ends is the line's, not the source's.

    Parameters:
        stamp: Background-subtracted stamp around a source.

    Returns:
        The stamp less the median of each row's end pixels, then of each column's.
    """
    k = _SMEAR_LINE_BORDER_PX
    row_level = np.median(np.concatenate([stamp[:, :k], stamp[:, -k:]], axis=1), axis=1)
    cleaned = stamp - row_level[:, None]
    column_level = np.median(np.concatenate([cleaned[:k], cleaned[-k:]], axis=0), axis=0)
    return np.asarray(cleaned - column_level[None, :], dtype=np.float64)


def _cross_axis_sd(
    stamp: NDArrayFloatType, member: NDArrayBoolType, axis_v: float, axis_u: float
) -> float:
    """Return a source's flux-weighted standard deviation across its streak.

    The pixels one beyond the source count with their own excess, so a star narrower than a
    pixel, whose streak lies in one row or column with its wings below the source
    threshold, has the width of those wings; a readout line's neighbors hold only noise,
    which averages to nothing.

    Parameters:
        stamp: Background-subtracted stamp around the source.
        member: ``True`` on the source's pixels.
        axis_v: V component of the streak's unit axis.
        axis_u: U component of the streak's unit axis.

    Returns:
        The standard deviation in pixels, ``0.0`` when the weighted variance is not
        positive.
    """
    reach = ndimage.binary_dilation(member, structure=np.ones((3, 3), bool))
    rows, cols = np.nonzero(reach)
    weights = stamp[reach]
    total = float(weights.sum())
    if total <= 0.0:
        return 0.0
    across = cols * axis_v - rows * axis_u
    center = float((weights * across).sum()) / total
    variance = float((weights * (across - center) ** 2).sum()) / total
    return math.sqrt(variance) if variance > 0.0 else 0.0


def _has_wings_both_sides(
    stamp: NDArrayFloatType, member: NDArrayBoolType, axis_v: float, axis_u: float
) -> bool:
    """Return whether a source's flux reaches the pixels on both sides of its streak.

    A star's point-spread function leaves a wing beside the streak on each side; a
    readout line is one pixel thick and has at most a bias step on one side.  The sides
    are those of the flux-weighted axis through the source, and each holds the pixels
    more than half a pixel from it, the source's own and those one beyond it, so a wing
    bright enough to be part of the source still counts.

    Parameters:
        stamp: Background-subtracted stamp around the source.
        member: ``True`` on the source's pixels.
        axis_v: V component of the streak's unit axis.
        axis_u: U component of the streak's unit axis.

    Returns:
        True when each side's mean excess is at least ``_SMEAR_MIN_WING_RATIO`` of the
        source's.
    """
    rows, cols = np.nonzero(member)
    flux = np.clip(stamp[member], 0.0, None)
    total = float(flux.sum())
    if total <= 0.0:
        return False
    center_v = float((rows * flux).sum()) / total
    center_u = float((cols * flux).sum()) / total
    reach = ndimage.binary_dilation(member, structure=np.ones((3, 3), bool))
    reach_v, reach_u = np.nonzero(reach)
    along = (reach_v - center_v) * axis_v + (reach_u - center_u) * axis_u
    across = (reach_u - center_u) * axis_v - (reach_v - center_v) * axis_u
    span = float(np.abs((rows - center_v) * axis_v + (cols - center_u) * axis_u).max()) + 0.5
    source_level = float(stamp[member].mean())
    for side in (across > 0.5, across < -0.5):
        beside = side & (np.abs(along) <= span)
        if not beside.any():
            return False
        if (
            float(stamp[reach_v[beside], reach_u[beside]].mean())
            < _SMEAR_MIN_WING_RATIO * source_level
        ):
            return False
    return True


def measure_image_smear(
    image: NDArrayFloatType,
    *,
    noise_sigma: float,
    saturated_mask: NDArrayBoolType,
    missing_mask: NDArrayBoolType,
) -> tuple[float, float, int]:
    """Measure the smear vector ``(my, mx)`` of the stars in an image.

    Image motion during an exposure that the pointing does not predict draws every star
    as the same streak.  Each bright, unsaturated source's stamp has its readout lines
    removed (a row or column raised across the whole stamp is not starlight).  The pixels
    connected to the peak above a fraction of it, with a width across the axis and wings
    on both sides, which a readout line lacks, have second moments whose major-minus-minor
    variance is ``length**2 / 12`` for a uniform streak, which gives the streak's length
    and axis.  The frame's smear is the median length over the largest set of sources
    whose axes agree, along the mean axis of that set, and only when those
    lengths agree with each other: a real streak is one vector for every star, while a
    charge tail or a stray line gives each source its own length.

    Parameters:
        image: Image in DN.
        noise_sigma: Robust noise sigma of ``image``.
        saturated_mask: ``True`` where a pixel is saturated; a source whose stamp holds
            one is not measured.
        missing_mask: ``True`` where a pixel was not read; a source whose stamp holds one
            is not measured.

    Returns:
        ``(my, mx, n_stars)``: the smear vector in pixels, with ``my >= 0``, and the
        number of sources that agree on it.  The vector is ``(0.0, 0.0)`` when no smear
        is measured, with this count:

        - the number of sources measured, when under ``_SMEAR_MIN_STARS`` are measured,
          or under ``_SMEAR_MIN_STARS`` or under ``_SMEAR_MIN_AGREE_FRACTION`` of them
          agree on the axis;
        - the number that agree, when their lengths spread by more than
          ``_SMEAR_MAX_LENGTH_SPREAD`` of their median or the median is under
          ``MIN_MEASURED_SMEAR_PX``.
    """
    background = float(np.median(image[~missing_mask])) if np.any(~missing_mask) else 0.0
    excess = np.where(missing_mask, 0.0, image - background)
    window = 2 * _SMEAR_PEAK_WINDOW_HALF_PX + 1
    is_peak = (excess == ndimage.maximum_filter(excess, size=window)) & (
        excess > _SMEAR_PEAK_SIGMA * noise_sigma
    )
    # A run of equal peak pixels, as integer DN make common, is one source, taken at the
    # run's middle so that its stamp is centered on it.
    peak_labels, n_peaks = ndimage.label(is_peak, structure=np.ones((3, 3), dtype=bool))
    peak_ids = range(1, n_peaks + 1)
    middles = np.rint(np.asarray(ndimage.center_of_mass(is_peak, peak_labels, peak_ids)))
    firsts = np.asarray(ndimage.maximum_position(excess, peak_labels, peak_ids))
    middles = middles.reshape(-1, 2).astype(np.int64)
    firsts = firsts.reshape(-1, 2).astype(np.int64)
    inside = peak_labels[middles[:, 0], middles[:, 1]] == np.arange(1, n_peaks + 1)
    peak_v = np.where(inside, middles[:, 0], firsts[:, 0])
    peak_u = np.where(inside, middles[:, 1], firsts[:, 1])
    order = np.argsort(-excess[peak_v, peak_u])
    half = _SMEAR_BOX_HALF_PX
    claimed = np.zeros(image.shape, bool)
    lengths: list[float] = []
    axes: list[float] = []
    for index in order:
        v, u = int(peak_v[index]), int(peak_u[index])
        if v < half or u < half or v >= image.shape[0] - half or u >= image.shape[1] - half:
            continue
        if claimed[v, u]:
            continue
        box = (slice(v - half, v + half + 1), slice(u - half, u + half + 1))
        if saturated_mask[box].any() or missing_mask[box].any():
            continue
        stamp = _remove_line_artifacts(excess[box])
        edge = max(_SMEAR_EDGE_FRACTION * stamp[half, half], _SMEAR_EDGE_SIGMA * noise_sigma)
        labels, _ = ndimage.label(stamp > edge, structure=np.ones((3, 3), dtype=bool))
        if labels[half, half] == 0:
            continue
        member = labels == labels[half, half]
        # A source cut by the stamp's edge claims nothing, so a later peak on it whose
        # stamp holds all of it is still measured.
        if member[0].any() or member[-1].any() or member[:, 0].any() or member[:, -1].any():
            continue
        claimed[box] |= member
        count = int(member.sum())
        if count < _SMEAR_MIN_SOURCE_PIXELS or count > _SMEAR_MAX_STAMP_PIXELS:
            continue
        rows, cols = np.nonzero(member)
        weights = stamp[member]
        cov = np.cov(np.vstack([rows, cols]), aweights=weights, bias=True)
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        axis_v, axis_u = float(eigenvectors[0, 1]), float(eigenvectors[1, 1])
        if _cross_axis_sd(stamp, member, axis_v, axis_u) < _SMEAR_MIN_CROSS_SD_PX:
            continue
        if not _has_wings_both_sides(stamp, member, axis_v, axis_u):
            continue
        lengths.append(math.sqrt(12.0 * max(float(eigenvalues[1] - eigenvalues[0]), 0.0)))
        axes.append(math.atan2(axis_v, axis_u))
        if len(lengths) >= _SMEAR_MAX_STARS:
            break
    if len(lengths) < _SMEAR_MIN_STARS:
        return 0.0, 0.0, len(lengths)
    # An axis is a direction mod pi, so axes are compared and averaged on the doubled
    # angle.  The agreeing sources are the largest set within the tolerance of one
    # source's axis, so sources on other axes do not pull the frame's axis away from it.
    axis_angles = np.asarray(axes)
    deviations = np.abs(np.angle(np.exp(2j * (axis_angles[None, :] - axis_angles[:, None])))) / 2.0
    agree_sets = deviations <= _SMEAR_AXIS_TOLERANCE_RAD
    agree = agree_sets[int(np.argmax(agree_sets.sum(axis=1)))]
    n_agree = int(agree.sum())
    if n_agree < _SMEAR_MIN_STARS or n_agree < _SMEAR_MIN_AGREE_FRACTION * len(lengths):
        return 0.0, 0.0, len(lengths)
    mean_axis = 0.5 * math.atan2(
        float(np.sin(2.0 * axis_angles[agree]).mean()),
        float(np.cos(2.0 * axis_angles[agree]).mean()),
    )
    agreeing = np.asarray(lengths)[agree]
    length = float(np.median(agreeing))
    if float(np.median(np.abs(agreeing - length))) > _SMEAR_MAX_LENGTH_SPREAD * length:
        return 0.0, 0.0, n_agree
    if length < MIN_MEASURED_SMEAR_PX:
        return 0.0, 0.0, n_agree
    my, mx = length * math.sin(mean_axis), length * math.cos(mean_axis)
    return (my, mx, n_agree) if my >= 0.0 else (-my, -mx, n_agree)
