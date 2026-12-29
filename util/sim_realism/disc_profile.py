"""How a body's brightness falls across its disc, measured the same way on any frame.

A photometric law sets how a body's brightness changes from the middle of its disc out
to the limb and in to the terminator.  This module measures that profile from a frame's
pixels and the lighting and viewing angles at each, so a real frame and a simulated twin
of it can be compared without either side's brightness scale entering.

**The pixels.**  :func:`select_disc_pixels` keeps the lit pixels of the body that lie at
least :data:`DISC_CLEARANCE_PX` from the edge of the lit region, which is the limb on one
side and the terminator on the other.  The optics blur the last pixel or two of the disc
into the sky, so pixels nearer the edge measure the camera rather than the surface.  Both
cosines must also be at least :data:`MIN_DISC_COSINE`.

**Minnaert's exponent.**  :func:`fit_minnaert` fits ``I = B0 * mu0**k * mu**(k - 1)`` to
the pixels, where ``mu0`` and ``mu`` are the cosines of the incidence and emission
angles.  Taking logarithms, ``log(I * mu) = log(B0) + k * log(mu0 * mu)`` is a straight
line, so ``k`` is its slope.  The slope does not depend on the overall brightness, and an
albedo marking moves a few pixels off the line, where the fit's outlier rejection drops
them.  ``k = 1`` is Lambert's law and ``k = 0.5`` the classic limb-brightened lunar value.
:func:`fit_minnaert_paired` fits a real disc and its simulated twins over the pixels
the real disc's fit keeps, so a marking that fit drops is left out of every twin's fit.

**The lunar-Lambert blend.**  :func:`fit_lunar_lambert` fits
``I = B0 * (2 * L * mu0 / (mu0 + mu) + (1 - L) * mu0)``, the blend of Lommel-Seeliger
(``L = 1``) and Lambert (``L = 0``) that McEwen's law gives as a function of phase.

**The profile along the photometric equator.**  :func:`equator_profile` bins the pixels
within :data:`EQUATOR_HALF_WIDTH_DEG` of the great circle through the sub-solar and
sub-observer points by their luminance longitude, from the terminator to the sunlit limb.
The luminance coordinates come from the two cosines divided by the sine of the phase, so
any error in the cosines grows as the phase falls, and at zero phase the circle is not
defined.  Below :data:`LOW_PHASE_DEG` the pixels are binned by ``mu`` instead.
:func:`profile_residual` compares two such profiles after scaling each to the same
median, so only their shapes enter.

**One planet frame.**  :func:`locate_disc_pixels` moves a calibrated frame onto its
backplane by the limb's shift and selects the pixels of the fit, and :func:`fit_frame`
fits them with Minnaert's law at a fixed exponent and with the exponent free.  The masks
and limits (:data:`MAX_LIMB_MARGIN_PX`, :data:`MAX_FIT_RESIDUAL`,
:data:`MIN_FRAME_PIXELS`) are those of the curves of Saturn's row, and
:func:`frame_limit_reason` applies them.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import scipy.ndimage
from scipy.ndimage import (
    binary_dilation,
    binary_erosion,
    distance_transform_edt,
    gaussian_filter,
    map_coordinates,
)

from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType

__all__ = [
    'DISC_CLEARANCE_PX',
    'EQUATOR_HALF_WIDTH_DEG',
    'LOW_PHASE_DEG',
    'MAX_FIT_RESIDUAL',
    'MAX_LIMB_MARGIN_PX',
    'MIN_DISC_COSINE',
    'MIN_FIT_PIXELS',
    'MIN_FRAME_PIXELS',
    'DiscPixels',
    'FrameFit',
    'LimbShift',
    'LunarLambertFit',
    'MinnaertFit',
    'equator_profile',
    'fit_frame',
    'fit_lunar_lambert',
    'fit_minnaert',
    'fit_minnaert_paired',
    'frame_limit_reason',
    'limb_shift',
    'locate_disc_pixels',
    'photometric_coordinates',
    'profile_residual',
    'select_disc_pixels',
]

DISC_CLEARANCE_PX = 3.0
"""How far inside the edge of the lit region a pixel must lie to count, in pixels.

About two widths of the narrow-angle camera's point-spread function at half maximum, so
the blur of the limb and the terminator leaves the counted pixels alone.
"""

MIN_DISC_COSINE = 0.05
"""The smallest cosine of incidence or emission a counted pixel may have."""

MIN_FIT_PIXELS = 100
"""The fewest counted pixels a fit accepts."""

EQUATOR_HALF_WIDTH_DEG = 8.0
"""How far from the photometric equator a pixel may lie and enter its profile."""

LOW_PHASE_DEG = 5.0
"""Below this phase the profile is binned by the emission cosine.

The luminance coordinates divide by the sine of the phase, so near zero phase a small
error in either cosine moves a pixel far along the photometric equator.
"""

_LONGITUDE_EDGES_DEG = np.arange(-90.0, 90.0 + 1e-9, 5.0)
_MU_EDGES = np.linspace(0.0, 1.0, 21)
_MIN_BIN_PIXELS = 8
_MIN_PROFILE_BINS = 3

# The robust fits: reject pixels further than _CLIP_SIGMAS robust standard deviations
# from the line and refit, at most _CLIP_ROUNDS times.
_CLIP_SIGMAS = 3.0
_CLIP_ROUNDS = 6
_MAD_TO_SIGMA = 1.4826


@dataclass(frozen=True)
class MinnaertFit:
    """Minnaert's law fitted to one disc.

    Parameters:
        k: The exponent.
        b0: The brightness the law gives at ``mu0 = mu = 1``.
        k_sigma: The exponent's standard error from the fit's residuals.
        n_pixels: The pixels the fit kept.
    """

    k: float
    b0: float
    k_sigma: float
    n_pixels: int


@dataclass(frozen=True)
class LunarLambertFit:
    """The lunar-Lambert blend fitted to one disc.

    Parameters:
        blend: The Lommel-Seeliger share ``L``; it is not limited to [0, 1].
        b0: The brightness the law gives at ``mu0 = mu = 1``.
        blend_sigma: The blend's standard error from the fit's residuals.
        n_pixels: The pixels the fit kept.
    """

    blend: float
    b0: float
    blend_sigma: float
    n_pixels: int


def select_disc_pixels(
    on_body: NDArrayBoolType,
    mu0: NDArrayFloatType,
    mu: NDArrayFloatType,
    *,
    usable: NDArrayBoolType,
    clearance_px: float = DISC_CLEARANCE_PX,
) -> NDArrayBoolType:
    """The pixels of a body's lit disc that a profile measurement counts.

    Parameters:
        on_body: Which pixels the body covers.
        mu0: The cosine of the incidence angle at each pixel.
        mu: The cosine of the emission angle at each pixel.
        usable: Which pixels hold a value the measurement may use: finite, positive,
            and below the camera's full scale.
        clearance_px: How far inside the edge of the lit region a pixel must lie.

    Returns:
        A mask, in the arrays' shape, of the lit body pixels at least ``clearance_px``
        from the edge of the lit region whose two cosines are both at least
        :data:`MIN_DISC_COSINE` and that ``usable`` allows.
    """
    lit = np.asarray(on_body, dtype=bool) & (mu0 > 0.0) & (mu > 0.0)
    depth = scipy.ndimage.distance_transform_edt(lit)
    keep = (
        lit
        & (depth >= clearance_px)
        & (mu0 >= MIN_DISC_COSINE)
        & (mu >= MIN_DISC_COSINE)
        & np.asarray(usable, dtype=bool)
    )
    return np.asarray(keep, dtype=bool)


def _robust_line(
    design: NDArrayFloatType, target: NDArrayFloatType, *, clip: bool = True
) -> tuple[NDArrayFloatType, NDArrayFloatType, NDArrayBoolType] | None:
    """Least squares with iterative outlier rejection.

    Parameters:
        design: The (N, P) design matrix.
        target: The (N,) values to fit.
        clip: Whether to reject outliers; without it every point is kept.

    Returns:
        The coefficients, their covariance from the kept points' residuals, and which
        points were kept.  None when fewer than P points are given or kept, or when the
        kept points cannot fix every coefficient: the final solve's rank is below P.
    """
    n_coef = design.shape[1]
    if target.size < n_coef:
        return None
    keep = np.ones(target.size, dtype=bool)
    for _ in range(_CLIP_ROUNDS if clip else 0):
        coef, *_ = np.linalg.lstsq(design[keep], target[keep], rcond=None)
        residual = target - np.sum(design * coef, axis=1)
        center = float(np.median(residual[keep]))
        spread = _MAD_TO_SIGMA * float(np.median(np.abs(residual[keep] - center)))
        new_keep = np.abs(residual - center) < _CLIP_SIGMAS * max(spread, 1e-9)
        if int(np.count_nonzero(new_keep)) < n_coef:
            return None
        if np.array_equal(new_keep, keep):
            break
        keep = new_keep
    coef, _, rank, _ = np.linalg.lstsq(design[keep], target[keep], rcond=None)
    if int(rank) < n_coef:
        return None
    residual = target[keep] - np.sum(design[keep] * coef, axis=1)
    dof = max(int(keep.sum()) - n_coef, 1)
    variance = float(np.sum(residual**2)) / dof
    # The covariance is variance * (A^T A)^-1 for the kept design A, taken from A's own
    # singular values, s_i^-2 v_i v_i^T summed, so a narrow spread in the design keeps
    # its condition number instead of squaring it as the normal matrix would.  The rank
    # check above leaves every singular value above the solve's own cutoff.  The sum is
    # of elementwise products because the simulator package admits no NumPy matrix
    # product (its guard test enforces it).  The solves and the decomposition still go
    # through LAPACK, so the fits' last bits may differ between CPUs; they feed only the
    # realism record, and never a render.
    _, singular, vt = np.linalg.svd(design[keep], full_matrices=False)
    outer = vt[:, :, np.newaxis] * vt[:, np.newaxis, :]
    covariance = variance * np.sum(outer / (singular**2)[:, np.newaxis, np.newaxis], axis=0)
    return coef, covariance, keep


def _minnaert(
    intensity: NDArrayFloatType, mu0: NDArrayFloatType, mu: NDArrayFloatType, *, clip: bool
) -> tuple[MinnaertFit, NDArrayBoolType] | None:
    """Minnaert's law fitted to a disc's pixels, and which pixels the fit kept.

    Parameters:
        intensity: Each pixel's brightness, in any units, positive.
        mu0: The cosine of the incidence angle at each pixel, positive.
        mu: The cosine of the emission angle at each pixel, positive.
        clip: Whether the fit rejects outliers.

    Returns:
        The fit and its kept pixels, or None as :func:`fit_minnaert` gives it.
    """
    x = np.log(mu0 * mu)
    design = np.column_stack([np.ones_like(x), x])
    solved = _robust_line(design, np.log(intensity * mu), clip=clip)
    if solved is None:
        return None
    coef, covariance, keep = solved
    if int(keep.sum()) < MIN_FIT_PIXELS:
        return None
    fit = MinnaertFit(
        k=float(coef[1]),
        b0=float(np.exp(coef[0])),
        k_sigma=float(math.sqrt(covariance[1, 1])),
        n_pixels=int(keep.sum()),
    )
    return fit, keep


def fit_minnaert(
    intensity: NDArrayFloatType, mu0: NDArrayFloatType, mu: NDArrayFloatType
) -> MinnaertFit | None:
    """Fit Minnaert's law to a disc's counted pixels.

    Parameters:
        intensity: Each pixel's brightness, in any units, positive.
        mu0: The cosine of the incidence angle at each pixel, positive.
        mu: The cosine of the emission angle at each pixel, positive.

    Returns:
        The fit, or None when the fit keeps fewer than :data:`MIN_FIT_PIXELS` pixels or
        the kept pixels cannot fix both coefficients.
    """
    solved = _minnaert(intensity, mu0, mu, clip=True)
    return None if solved is None else solved[0]


def fit_minnaert_paired(
    reference: tuple[NDArrayFloatType, NDArrayFloatType, NDArrayFloatType],
    twins: Sequence[tuple[NDArrayFloatType, NDArrayFloatType, NDArrayFloatType]],
) -> tuple[MinnaertFit | None, list[MinnaertFit | None]]:
    """Fit Minnaert's law to a disc and to its twins over the same pixels.

    The reference, such as a real disc, is fitted as :func:`fit_minnaert` fits it, so
    an albedo marking on it is dropped.  Each twin, such as a smooth simulated sphere,
    is then fitted over the pixels that fit kept, without dropping any pixel of its own.
    So every exponent describes the same part of the disc, and which part does not
    depend on which twins are fitted.  A twin's own rejection would mostly drop the
    stretches where its law curves away from Minnaert's line, which are the stretches
    that tell the laws apart.

    Parameters:
        reference: The reference's ``(intensity, mu0, mu)``, as :func:`fit_minnaert`
            takes them.
        twins: Each twin's, over the same pixels in the same order.

    Returns:
        The reference's fit and each twin's, in order.  Every fit is None when the
        reference's fit fails, and a twin's is None when its pixels cannot fix both
        coefficients.

    Raises:
        ValueError: If the twins do not all hold the reference's number of pixels.
    """
    sizes = {np.size(array) for disc in (reference, *twins) for array in disc}
    if len(sizes) > 1:
        raise ValueError(f'the discs hold different numbers of pixels: {sorted(sizes)}')
    solved = _minnaert(*reference, clip=True)
    if solved is None:
        return None, [None] * len(twins)
    fit, kept = solved
    twin_fits: list[MinnaertFit | None] = []
    for intensity, mu0, mu in twins:
        refit = _minnaert(intensity[kept], mu0[kept], mu[kept], clip=False)
        twin_fits.append(None if refit is None else refit[0])
    return fit, twin_fits


def fit_lunar_lambert(
    intensity: NDArrayFloatType, mu0: NDArrayFloatType, mu: NDArrayFloatType
) -> LunarLambertFit | None:
    """Fit the lunar-Lambert blend to a disc's counted pixels.

    The law is ``B0 * mu0 + B0 * L * mu0 * (2 / (mu0 + mu) - 1)``, linear in ``B0`` and
    ``B0 * L``, and each pixel is weighted by the inverse of its brightness so that the
    fit compares relative residuals.

    Parameters:
        intensity: Each pixel's brightness, in any units, positive.
        mu0: The cosine of the incidence angle at each pixel, positive.
        mu: The cosine of the emission angle at each pixel, positive.

    Returns:
        The fit, or None when the fit keeps fewer than :data:`MIN_FIT_PIXELS` pixels,
        the kept pixels cannot fix both coefficients, or the Lambert term comes out
        zero.
    """
    weight = 1.0 / intensity
    design = np.column_stack([mu0, mu0 * (2.0 / (mu0 + mu) - 1.0)]) * weight[:, np.newaxis]
    solved = _robust_line(design, np.ones_like(intensity))
    if solved is None:
        return None
    coef, covariance, keep = solved
    if int(keep.sum()) < MIN_FIT_PIXELS or coef[0] == 0.0:
        return None
    a, b = float(coef[0]), float(coef[1])
    blend = b / a
    # The ratio's standard error, propagated through its gradient (-b / a**2, 1 / a),
    # which holds for a zero blend as well.
    variance = (
        covariance[0, 0] * b**2 / a**4 + covariance[1, 1] / a**2 - 2.0 * covariance[0, 1] * b / a**3
    )
    return LunarLambertFit(
        blend=blend,
        b0=a,
        blend_sigma=float(math.sqrt(max(variance, 0.0))),
        n_pixels=int(keep.sum()),
    )


def photometric_coordinates(
    mu0: NDArrayFloatType, mu: NDArrayFloatType, phase_rad: float
) -> tuple[NDArrayFloatType, NDArrayFloatType]:
    """Luminance longitude and latitude from the two cosines and the phase angle.

    The longitude runs from ``phase - 90`` degrees at the terminator through 0 at the
    sub-observer point to +90 at the sunlit limb.  The latitude's sign is not
    recoverable from the two cosines, so it is returned as its absolute value.

    Parameters:
        mu0: The cosine of the incidence angle at each pixel.
        mu: The cosine of the emission angle at each pixel.
        phase_rad: The phase angle in radians, above 0.

    Returns:
        The longitude and the absolute latitude, in degrees.
    """
    sin_phase = max(math.sin(phase_rad), 1e-9)
    toward_sun = (mu0 - mu * math.cos(phase_rad)) / sin_phase
    longitude = np.degrees(np.arctan2(toward_sun, mu))
    cos_latitude = np.clip(np.sqrt(mu**2 + toward_sun**2), 0.0, 1.0)
    return longitude, np.degrees(np.arccos(cos_latitude))


def equator_profile(
    intensity: NDArrayFloatType, mu0: NDArrayFloatType, mu: NDArrayFloatType, phase_rad: float
) -> NDArrayFloatType:
    """The median brightness in bins across the disc.

    Above :data:`LOW_PHASE_DEG` the bins are 5 degrees of luminance longitude, from -90
    to +90, over the pixels within :data:`EQUATOR_HALF_WIDTH_DEG` of the photometric
    equator.  Below it they are 20 equal bins of ``mu`` from 0 to 1 over every pixel.

    Parameters:
        intensity: Each counted pixel's brightness.
        mu0: The cosine of the incidence angle at each pixel.
        mu: The cosine of the emission angle at each pixel.
        phase_rad: The phase angle in radians.

    Returns:
        The median in each bin, NaN where a bin holds fewer than 8 pixels.
    """
    if math.degrees(phase_rad) < LOW_PHASE_DEG:
        coordinate, edges, member = mu, _MU_EDGES, np.ones(mu.shape, dtype=bool)
    else:
        longitude, latitude = photometric_coordinates(mu0, mu, phase_rad)
        coordinate, edges, member = (
            longitude,
            _LONGITUDE_EDGES_DEG,
            latitude < EQUATOR_HALF_WIDTH_DEG,
        )
    selected = coordinate[member]
    index = np.digitize(selected, edges) - 1
    # The top edge closes the last bin: a head-on pixel (mu = 1) and a pixel on the
    # sunlit limb (+90 deg) belong in it.
    index[selected == edges[-1]] = edges.size - 2
    values = intensity[member]
    out = np.full(edges.size - 1, np.nan)
    for b in range(edges.size - 1):
        in_bin = values[index == b]
        if in_bin.size >= _MIN_BIN_PIXELS:
            out[b] = float(np.median(in_bin))
    return out


def profile_residual(real: NDArrayFloatType, twin: NDArrayFloatType) -> float | None:
    """The rms difference between two profiles' shapes.

    Over the bins where both profiles are finite and positive, the ratio of the real
    profile to the twin's is divided by its median, and the residual is the rms of that
    ratio less 1.

    Parameters:
        real: One profile from :func:`equator_profile`.
        twin: Another, binned the same way.

    Returns:
        The residual, or None when fewer than 3 bins are shared.
    """
    shared = np.isfinite(real) & np.isfinite(twin) & (real > 0.0) & (twin > 0.0)
    if int(shared.sum()) < _MIN_PROFILE_BINS:
        return None
    ratio = real[shared] / twin[shared]
    ratio = ratio / float(np.median(ratio))
    return float(np.sqrt(np.mean((ratio - 1.0) ** 2)))


# The measurement of one planet frame.  These are the masks and limits of the Minnaert
# curves of Saturn's row (PRs 1678 and 1692), and they apply to any planet's frame.

MAX_LIMB_MARGIN_PX = 15.0
"""The widest margin from the limb, in pixels, that may be left out of a frame's fit."""

MAX_FIT_RESIDUAL = 0.25
"""The largest standard deviation in ln I/F of a frame's pixels about its Minnaert fit."""

MIN_FRAME_PIXELS = 1500
"""The fewest sampled pixels needed for a frame's fit, sampling every third pixel in each
direction."""

_DECIMATION = 3
_MAX_INCIDENCE_DEG = 85.0
_MAX_EMISSION_DEG = 88.0
_MASK_GROWTH_PX = 3
_FRAME_CLIP_SIGMAS = 3.5
_MIN_LIMB_POINTS = 40
_MISSING_WEIGHT = 0.01
_MISSING_CLEARANCE_SAMPLES = 4


@dataclass(frozen=True)
class LimbShift:
    """The whole-frame shift of the image's limb from the backplane's limb.

    Attributes:
        ok: Whether a shift was found: enough limb points, with normals that resolve both
            directions of the shift.
        n: The number of limb points found.
        n_used: The number of points kept by the shift's fit.
        shift_u: The shift along the samples, in pixels.
        shift_v: The shift along the lines, in pixels.
        raw_rms: The rms of the kept points' offsets before the shift, in pixels.
        resid_rms: The rms of the kept points' offsets after it, in pixels.
        resid_p90: The 90th percentile of the kept points' absolute offsets after it, in
            pixels.
    """

    ok: bool
    n: int
    n_used: int = 0
    shift_u: float = 0.0
    shift_v: float = 0.0
    raw_rms: float = 0.0
    resid_rms: float = 0.0
    resid_p90: float = 0.0


def limb_shift(
    iof: NDArrayFloatType,
    disc: NDArrayBoolType,
    bad: NDArrayBoolType,
    *,
    half_window: float = 8.0,
    sides: tuple[float, float] = (0.375, 0.75),
    edge_skip: int = 12,
    missing: NDArrayBoolType | None = None,
    lit: NDArrayBoolType | None = None,
) -> LimbShift:
    """Find the shift of the image's limb from the backplane's, over the whole frame.

    Along the normal at the edge pixels of the backplane's disc, the profile of the image
    is sampled and its steepest drop going outward is the image's limb.  Each drop is
    measured from the backplane's subpixel boundary, the zero of the smoothed signed
    distance, not from the edge pixel's center.  The offsets fit a shift (``shift_u``,
    ``shift_v``) with outliers rejected.

    A missing pixel would read as a drop in brightness, so the samples of a profile that
    draw on one are left out.  A pixel that is not finite counts as missing.  Every
    missing pixel is set to 0, so that it cannot spread through the smoothing.  The image
    is smoothed before it is sampled.  The mask of missing pixels is smoothed the same
    way.  A smoothed pixel is tainted when more than 1 percent of its value comes from
    missing pixels, and a sample interpolated from a tainted pixel is left out.  Each
    level is the mean of the samples kept in its window, and a profile is skipped when
    none of its samples in a window is kept.  The steepest drop is sought among the
    samples at least 1 px from every one left out, and the samples each side of it must be
    among those too, so a drop cut off by missing samples is not taken for the limb.

    Only the lit limb is read.  On the night side the steepest drop going outward along a
    profile is the terminator, so a limb point is taken only where the disc is lit.  When
    the lit part along the normal is narrower than the inner window, that window would lie
    on the night side.  The inner level is then the brightest sample between the limb and
    the window's deep end.  The inner level is therefore found whenever the image's
    crescent overlaps the span from the limb to the window's deep end.  This holds even
    when the crescent is narrower than the window, or narrower than the shift being
    sought.

    Parameters:
        iof: The image.
        disc: The pixels placed on the planet by the backplane.
        bad: Pixels that hide the limb.  A limb point within 12 px of one, counted in
            steps along the rows and columns, is skipped.
        half_window: How far each side of the backplane's limb the profile reaches, in
            pixels.
        sides: The fractions of ``half_window`` between which the inner and outer levels
            are taken.
        edge_skip: Limb points nearer than this many pixels to the frame's edge are
            skipped.
        missing: Pixels that hold the product's missing-data marker.  The default, None,
            is a frame without missing pixels.
        lit: The pixels of the disc lit by the Sun in the backplane.  The default, None,
            is a disc lit everywhere.

    Returns:
        The shift, ``ok`` False when fewer than 40 limb points (:data:`_MIN_LIMB_POINTS`)
        were found, when the rejection of outliers leaves fewer than that, or when the kept
        points' normals leave one direction of the shift unresolved (the final solve has
        rank under 2, as for a crescent whose limb normals are nearly parallel).  A point
        whose profile reaches outside the frame is skipped, since the frame's boundary
        would read as a drop in brightness.
    """
    height, width = iof.shape
    signed = np.where(
        disc, distance_transform_edt(disc) - 0.5, -(distance_transform_edt(~disc) - 0.5)
    )
    smooth = gaussian_filter(signed, 1.5)
    grad_y, grad_x = np.gradient(smooth)
    edge = disc & ~binary_erosion(disc)
    rows, cols = np.nonzero(edge)
    unread = ~np.isfinite(iof)
    gaps = unread if missing is None else unread | missing
    image = gaussian_filter(np.where(gaps, 0.0, iof), 0.8)
    night = None if lit is None else (disc & ~lit).astype(float)
    tainted = (
        (gaussian_filter(gaps.astype(float), 0.8) > _MISSING_WEIGHT).astype(float)
        if gaps.any()
        else None
    )
    offsets: list[float] = []
    normals_x: list[float] = []
    normals_y: list[float] = []
    steps = np.arange(-half_window, half_window + 0.01, 0.25)
    near_bad = binary_dilation(bad, iterations=12)
    for y, x in zip(rows[::3], cols[::3], strict=True):
        if near_bad[y, x] or min(x, y, width - 1 - x, height - 1 - y) < edge_skip:
            continue
        if lit is not None and not lit[y, x]:
            continue
        normal = np.array([grad_x[y, x], grad_y[y, x]])
        length = float(np.hypot(*normal))
        if length < 1e-6:
            continue
        normal = -normal / length
        # The predicted boundary lies this far outward of the pixel's center.
        boundary = float(smooth[y, x]) / length
        along_v = y + normal[1] * steps
        along_u = x + normal[0] * steps
        if (
            along_v.min() < 0
            or along_v.max() > height - 1
            or along_u.min() < 0
            or along_u.max() > width - 1
        ):
            continue
        profile = map_coordinates(image, [along_v, along_u], order=1)
        if tainted is None:
            kept = np.ones(len(steps), dtype=bool)
        else:
            kept = map_coordinates(tainted, [along_v, along_u], order=1) == 0
        inner_window = (steps >= -sides[1] * half_window) & (steps <= -sides[0] * half_window)
        brightest = False
        if night is not None:
            dark = (map_coordinates(night, [along_v, along_u], order=1) >= 0.5) & (steps < 0)
            if dark.any() and -float(steps[dark].max()) < sides[1] * half_window:
                # A crescent narrower than the window: brightest sample inside the limb.
                inner_window = (steps >= -sides[1] * half_window) & (steps < 0)
                brightest = True
        outer_window = (steps >= sides[0] * half_window) & (steps <= sides[1] * half_window)
        if not (kept & inner_window).any() or not (kept & outer_window).any():
            continue
        inside = profile[kept & inner_window]
        inner = float(np.max(inside)) if brightest else float(np.mean(inside))
        outer = np.mean(profile[kept & outer_window])
        if inner < 0.03 or outer > 0.35 * inner:
            continue
        slope = np.gradient(profile, steps)
        clear = ~binary_dilation(~kept, iterations=_MISSING_CLEARANCE_SAMPLES)
        slope = np.where(clear, slope, np.inf)
        drop = int(np.argmin(slope))
        if not 4 < drop < len(steps) - 5:
            continue
        before, here, after = slope[drop - 1], slope[drop], slope[drop + 1]
        if not math.isfinite(before + after):
            continue
        denominator = before - 2 * here + after
        refine = 0.5 * (before - after) / denominator if denominator != 0 else 0.0
        offsets.append(float(steps[drop] + refine * 0.25 - boundary))
        normals_x.append(float(normal[0]))
        normals_y.append(float(normal[1]))
    if len(offsets) < _MIN_LIMB_POINTS:
        return LimbShift(ok=False, n=len(offsets))
    off = np.array(offsets)
    design = np.column_stack([normals_x, normals_y])
    keep = np.ones(len(off), dtype=bool)
    for _ in range(4):
        shift, *_ = np.linalg.lstsq(design[keep], off[keep], rcond=0.15)
        resid = off - design @ shift
        sigma = 1.4826 * np.median(np.abs(resid[keep] - np.median(resid[keep])))
        keep = np.abs(resid) < max(3 * sigma, 0.3)
        if int(keep.sum()) < _MIN_LIMB_POINTS:
            return LimbShift(ok=False, n=len(offsets))
    shift, _sums, rank, _values = np.linalg.lstsq(design[keep], off[keep], rcond=0.15)
    if rank < 2:
        return LimbShift(ok=False, n=len(offsets))
    resid = off - design @ shift
    return LimbShift(
        ok=True,
        n=len(off),
        n_used=int(keep.sum()),
        shift_u=float(shift[0]),
        shift_v=float(shift[1]),
        raw_rms=float(np.sqrt(np.mean(off[keep] ** 2))),
        resid_rms=float(np.sqrt(np.mean(resid[keep] ** 2))),
        resid_p90=float(np.percentile(np.abs(resid[keep]), 90)),
    )


@dataclass(frozen=True)
class DiscPixels:
    """The pixels of one frame that enter its fit, after the limb shift and the masks.

    Attributes:
        limb: The limb shift found.
        margin_px: The width from the limb, in pixels, left out of the fit.
        n_disc: The number of pixels placed on the planet by the backplane.
        n_valid: The pixels that pass every mask.
        n_saturated: The planet pixels that are saturated.
        inc: The incidence angle, in degrees, of every third valid pixel in each
            direction (``_DECIMATION``).
        em: Their emission angles, in degrees.
        phase: Their phase angles, in degrees.
        iof: Their I/F, from the image moved by the limb shift.
    """

    limb: LimbShift
    margin_px: float
    n_disc: int
    n_valid: int
    n_saturated: int
    inc: NDArrayFloatType
    em: NDArrayFloatType
    phase: NDArrayFloatType
    iof: NDArrayFloatType


def _shifted(
    image: NDArrayFloatType, shift_u: float, shift_v: float, order: int
) -> NDArrayFloatType:
    """The image sampled at the pixel centers moved by the shift, edges repeated."""
    rows, cols = np.mgrid[0 : image.shape[0], 0 : image.shape[1]].astype(float)
    return np.asarray(
        map_coordinates(image, [rows + shift_v, cols + shift_u], order=order, mode='nearest')
    )


def locate_disc_pixels(
    iof: NDArrayFloatType,
    disc: NDArrayBoolType,
    geometry: tuple[NDArrayFloatType, NDArrayFloatType, NDArrayFloatType],
    *,
    hidden: NDArrayBoolType,
    shadowed: NDArrayBoolType,
    saturated: NDArrayBoolType,
    missing: NDArrayBoolType | None = None,
) -> DiscPixels:
    """Shift a frame onto its backplane and select the pixels of its fit.

    The shift is found in two passes, because the pointing error before navigation is
    several pixels.  The first pass looks 64 px each side of the limb and takes the far
    ends of the profile as the inner and outer levels.  The second looks 8 px each side,
    on the image shifted by the first.  Both passes read only the limb lit in the
    backplane, where the incidence is under 90 degrees.  Where the lit crescent is
    narrower than the inner window, the inner level is the brightest sample inside the
    limb.  Both passes leave missing pixels out of their profiles, the second with the
    missing pixels moved by the first pass's shift.  A pixel that is not finite counts as
    missing.  Missing pixels are set to 0 before either pass, so the value held by a
    missing pixel cannot change the shift.  When the second pass does not find a shift,
    the first pass's shift is kept.  The limb margin, left out of the fit inside the limb,
    is the larger of two widths: 3 px, and 1 px plus twice the 90th percentile of the
    final offsets.  A pixel is kept when it is on the planet, beyond the margin, inside
    the shifted frame, and farther than 3 px from a hidden, shadowed, or saturated pixel.
    It must also have a finite phase, an incidence under 85 degrees, and a positive I/F.
    The shifted image is interpolated between pixels, and a missing pixel would dim an
    interpolated value, so a kept pixel must not draw on a missing pixel.

    Parameters:
        iof: The image in I/F.
        disc: The pixels placed on the planet by the backplane.
        geometry: The incidence, emission, and phase angles at each pixel, in degrees, NaN
            where the planet is not.
        hidden: Pixels where a nearer body covers the planet, which also hide the limb.
        shadowed: Pixels in the shadow of another body.
        saturated: Pixels at the camera's full scale in the image's own frame.
        missing: Pixels that hold the product's missing-data marker in the image's own
            frame.  The default, None, is a frame without missing pixels.

    Returns:
        The selected pixels with the shift and the margin.
    """
    inc, em, phase = geometry
    lit = disc & (inc < 90.0)
    gaps = ~np.isfinite(iof) if missing is None else ~np.isfinite(iof) | missing
    iof = np.where(gaps, 0.0, iof)
    first = limb_shift(
        iof,
        disc,
        hidden | saturated,
        half_window=64.0,
        sides=(0.8, 1.0),
        edge_skip=40,
        missing=gaps,
        lit=lit,
    )
    shift = first
    if first.ok:
        moved = _shifted(iof, first.shift_u, first.shift_v, 1)
        moved_sat = _shifted(saturated.astype(float), first.shift_u, first.shift_v, 0) > 0.5
        moved_missing = _shifted(gaps.astype(float), first.shift_u, first.shift_v, 1) > 0
        second = limb_shift(moved, disc, hidden | moved_sat, missing=moved_missing, lit=lit)
        if second.ok:
            shift = LimbShift(
                ok=True,
                n=second.n,
                n_used=second.n_used,
                shift_u=second.shift_u + first.shift_u,
                shift_v=second.shift_v + first.shift_v,
                raw_rms=second.raw_rms,
                resid_rms=second.resid_rms,
                resid_p90=second.resid_p90,
            )
    su, sv = (shift.shift_u, shift.shift_v) if shift.ok else (0.0, 0.0)
    iof_c = _shifted(iof, su, sv, 1)
    sat_c = _shifted(saturated.astype(float), su, sv, 1) > 0.02
    # A sample interpolated from a missing pixel has a weight above 0 on it.
    missing_c = _shifted(gaps.astype(float), su, sv, 1) > 0
    rows, cols = np.mgrid[0 : iof.shape[0], 0 : iof.shape[1]].astype(float)
    in_frame = (
        (rows + sv >= 0)
        & (rows + sv <= iof.shape[0] - 1)
        & (cols + su >= 0)
        & (cols + su <= iof.shape[1] - 1)
    )
    resid = shift.resid_p90 if shift.ok else 1.0
    margin = float(max(3.0, 2.0 * resid + 1.0))
    bad = binary_dilation(hidden | shadowed | sat_c, iterations=_MASK_GROWTH_PX)
    valid = (
        disc
        & (distance_transform_edt(disc) > margin)
        & in_frame
        & ~bad
        & ~missing_c
        & (inc < _MAX_INCIDENCE_DEG)
        & (iof_c > 0)
        & np.isfinite(inc)
        & np.isfinite(phase)
    )
    sub = np.zeros_like(valid)
    sub[::_DECIMATION, ::_DECIMATION] = True
    chosen = valid & sub
    return DiscPixels(
        limb=shift,
        margin_px=margin,
        n_disc=int(disc.sum()),
        n_valid=int(valid.sum()),
        n_saturated=int((sat_c & disc).sum()),
        inc=inc[chosen],
        em=em[chosen],
        phase=phase[chosen],
        iof=iof_c[chosen],
    )


@dataclass(frozen=True)
class FrameFit:
    """One frame's Minnaert coefficient at a fixed exponent, and its free fit.

    Attributes:
        k_fixed: The exponent used in the coefficient's fit.
        coefficient: The coefficient K of ``I/F = K mu0**k mu**(k - 1)``, the exponential
            of the clipped mean of ``ln(I/F / (mu0**k mu**(k - 1)))``.
        rms: The standard deviation of that logarithm over the kept pixels.
        free_coefficient: K from the fit with the exponent free.
        free_k: The exponent of that fit.
        x_span: The span from the 5th to the 95th percentile of ``ln(mu0 mu)`` over the
            pixels kept by the free fit, 0 when they have one value and the fit has no
            slope.
        free_n_pixels: The number of sampled pixels kept by the free fit after clipping.
        phase_deg: The mean phase angle, in degrees, over the pixels kept by the
            fixed-exponent fit.
        inc_p5: The 5th percentile of the incidence in degrees.
        inc_p95: The 95th percentile of the incidence in degrees.
        n_pixels: The number of sampled pixels kept by the fixed-exponent fit after
            clipping.
    """

    k_fixed: float
    coefficient: float
    rms: float
    free_coefficient: float
    free_k: float
    x_span: float
    free_n_pixels: int
    phase_deg: float
    inc_p5: float
    inc_p95: float
    n_pixels: int


_FRAME_CLIP_FLOOR = 1e-9


def _clip_mad(values: NDArrayFloatType) -> NDArrayBoolType:
    """The values within 3.5 robust standard deviations of their median.

    The standard deviation has a floor of :data:`_FRAME_CLIP_FLOOR`, so that values which
    are all equal are kept and not rejected for a zero spread.
    """
    median = np.median(values)
    mad = 1.4826 * np.median(np.abs(values - median))
    return np.asarray(
        np.abs(values - median) < _FRAME_CLIP_SIGMAS * max(mad, _FRAME_CLIP_FLOOR), dtype=bool
    )


def fit_frame(pixels: DiscPixels, k: float) -> FrameFit | None:
    """Fit a frame's pixels with Minnaert's law at an exponent and with the exponent free.

    The pixels are those with a positive I/F, an incidence under 85 degrees, and an
    emission under 88.  The fixed-exponent coefficient is the exponential of the mean of
    the logarithm of I/F over ``mu0**k * mu**(k - 1)`` after clipping at 3.5 robust
    standard deviations, and the free fit is the line
    ``ln(I/F) + ln(mu) = ln K + k ln(mu0 mu)`` with the same clip, repeated 5 times.  The
    frame's phase is the mean over the pixels kept by the fixed-exponent fit.

    Parameters:
        pixels: The frame's selected pixels.
        k: The exponent to fix.

    Returns:
        The fit, or None when fewer than 1,500 pixels (:data:`MIN_FRAME_PIXELS`) qualify
        or the clip keeps fewer than that.
    """
    use = (pixels.iof > 0) & (pixels.inc < _MAX_INCIDENCE_DEG) & (pixels.em < _MAX_EMISSION_DEG)
    if int(use.sum()) < MIN_FRAME_PIXELS:
        return None
    inc, em, iof = pixels.inc[use], pixels.em[use], pixels.iof[use]
    phase = pixels.phase[use]
    mu0, mu = np.cos(np.radians(inc)), np.cos(np.radians(em))
    logs = np.log(iof / (mu0**k * mu ** (k - 1)))
    keep = _clip_mad(logs)
    if int(keep.sum()) < MIN_FRAME_PIXELS:
        return None
    x = np.log(mu0 * mu)
    y = np.log(iof) + np.log(mu)
    kept = np.ones(len(x), dtype=bool)
    for _ in range(5):
        coef = _line(x[kept], y[kept])
        resid = y - coef[0] - coef[1] * x
        spread = 1.4826 * np.median(np.abs(resid[kept]))
        new_kept = np.abs(resid) < _FRAME_CLIP_SIGMAS * max(spread, _FRAME_CLIP_FLOOR)
        if new_kept.sum() < 2:
            break
        kept = new_kept
    coef = _line(x[kept], y[kept])
    x_kept = x[kept]
    ranked = bool(np.ptp(x_kept) > 0)
    return FrameFit(
        k_fixed=k,
        coefficient=float(np.exp(np.mean(logs[keep]))),
        rms=float(np.std(logs[keep])),
        free_coefficient=float(np.exp(coef[0])),
        free_k=float(coef[1]) if ranked else 0.0,
        x_span=float(np.percentile(x_kept, 95) - np.percentile(x_kept, 5)) if ranked else 0.0,
        free_n_pixels=int(kept.sum()),
        phase_deg=float(np.mean(phase[keep])),
        inc_p5=float(np.percentile(inc, 5)),
        inc_p95=float(np.percentile(inc, 95)),
        n_pixels=int(keep.sum()),
    )


def _line(x: NDArrayFloatType, y: NDArrayFloatType) -> NDArrayFloatType:
    """The least-squares intercept and slope of ``y`` against ``x``."""
    design = np.column_stack([np.ones(len(x)), x])
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    return np.asarray(coef)


def frame_limit_reason(pixels: DiscPixels, fit: FrameFit | None) -> str | None:
    """Say why a measured frame does not enter a curve, or None when it does.

    Parameters:
        pixels: The frame's selected pixels.
        fit: Its fit from :func:`fit_frame`.

    Returns:
        ``'limb_fit_failed'`` when no limb shift was found, ``'few_pixels'`` when under
        1,500 pixels (:data:`MIN_FRAME_PIXELS`) qualify, ``'poor_fit'`` when the margin
        exceeds 15 px (:data:`MAX_LIMB_MARGIN_PX`) or the residual exceeds 0.25 in ln I/F
        (:data:`MAX_FIT_RESIDUAL`), ``'fit_failed'`` when a coefficient or the residual is
        not finite, or None.
    """
    if not pixels.limb.ok:
        return 'limb_fit_failed'
    if fit is None:
        return 'few_pixels'
    if not all(
        math.isfinite(value)
        for value in (fit.coefficient, fit.free_coefficient, fit.free_k, fit.rms)
    ):
        return 'fit_failed'
    if pixels.margin_px > MAX_LIMB_MARGIN_PX or fit.rms > MAX_FIT_RESIDUAL:
        return 'poor_fit'
    return None
