"""The arithmetic of the per-filter photometry measurement.

A body's brightness falls off toward its edge by a law whose Minnaert exponent ``k`` the
photometric-law study fits to each resolved moon disc.  A giant planet's belts and zones
modulate its brightness with latitude, which the simulator draws as
``1 + band_amplitude * cos(band_wavenumber * lat + phase)`` with ``lat`` the body-polar
(squashed) latitude.  This module measures both quantities in every camera filter.  It
holds no geometry code and no image reading, so it runs on arrays alone:

* :func:`locate_offset` finds how far a frame's pointing is from the kernels' by
  correlating the frame with a shaded model disc.  A frame outside the image library has no
  verified pointing, and this gives one.
* :func:`fit_filter_offsets` splits the fitted exponents by filter.  Each exponent is the
  sum of a body's own level, a straight line in phase shared by every body, and a filter's
  offset from the reference filter.  Errors come from resampling whole frames.
* :func:`fit_band_contrast` fits a planet's disc with a smooth shading times the
  simulator's band factor, and gives the band factor's amplitude.
* :func:`summarize_by_filter` gives each filter's median amplitude with errors from
  resampling whole frames.

A frame is the unit of independence in every error: the discs of one frame share a
filter, an exposure, and a pointing.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np
import scipy.ndimage
import scipy.optimize

from spindoctor.support.types import NDArrayFloatType

__all__ = [
    'BAND_WAVENUMBER_GRID',
    'BOOTSTRAP_SAMPLES',
    'DEFAULT_BAND_WAVENUMBER',
    'MIN_BODIES_PER_FILTER',
    'MIN_FRAMES_PER_FILTER',
    'BandFit',
    'BandRow',
    'BandSummary',
    'DiscRow',
    'FilterOffset',
    'OffsetFit',
    'edge_image',
    'fit_band_contrast',
    'fit_filter_offsets',
    'locate_offset',
    'summarize_by_filter',
]

MIN_FRAMES_PER_FILTER = 3
"""The fewest independent frames a filter needs for an error.

The error is the scatter from frame to frame.  Two frames leave one degree of freedom for
it, and three leave two, so three is the least that gives a scatter at all.
"""

MIN_BODIES_PER_FILTER = 2
"""The fewest bodies a filter's exponent offset needs, so that it is not one body's."""

BOOTSTRAP_SAMPLES = 1000
"""How many resamples of the frames an error is taken from."""

DEFAULT_BAND_WAVENUMBER = 8.0
"""The simulator's band wavenumber when a scene leaves it out."""

BAND_WAVENUMBER_GRID: tuple[float, ...] = tuple(float(w) for w in range(1, 25))
"""The wavenumbers the fit tries, from a pole-to-pole trend to the narrow belts of Jupiter.

Wavenumbers 1 and 2 are a north-south trend and a pole-to-equator trend, so a frame whose
best fit is one of them has its strongest latitude structure on that scale.
"""

# A fit that kept fewer of the bootstrap samples than this share reports no error.
_MIN_VALID_SHARE = 0.9

# A scatter needs at least this many estimates.
_MIN_ESTIMATES = 2

# The relative tolerance of the band fit's iteration, on its parameters and its residual.
_BAND_TOLERANCE = 1e-10

# Pixels the band fit keeps, every n-th in row-major order.
_MAX_BAND_PIXELS = 200_000

# The percentile of a frame's pixels taken as its sky level.
_SKY_PERCENTILE = 2.0

# Blur of the model disc the pointing search correlates with, in pixels.
_MODEL_BLUR_PX = 1.5


# ---------------------------------------------------------------------------
# Pointing
# ---------------------------------------------------------------------------


def locate_offset(
    data: NDArrayFloatType,
    model: NDArrayFloatType,
    *,
    max_shift_px: float,
) -> tuple[float, float, float]:
    """Find the shift that carries a model image onto a frame.

    A body predicted at ``(v, u)`` lies in the frame at ``(v + dv, u + du)``.  The shift
    is the peak of the cross-correlation of the two images, the frame with its sky level
    taken out, over the whole-pixel shifts up to ``max_shift_px`` rounded up along each
    axis.  The model is blurred first.  The peak is refined to a fraction of a pixel by a
    parabola through the peak and its neighbors on each axis.  These may lie just outside the
    search.  The refined shift is then held to ``max_shift_px``.  A limit of zero gives a shift of
    zero.

    Parameters:
        data: The frame.  A pixel that is not finite is read as the frame's mean.  The
            frame's sky is its 2nd percentile.
        model: The predicted image, in the frame's shape.
        max_shift_px: The largest shift to look for along each axis.

    Returns:
        ``(dv, du, peak)``: the shift, and the correlation at the peak as a share of the
        images' product of norms, which is 1 for a model that matches exactly.
    """
    image = np.where(np.isfinite(data), data, np.nan)
    image = np.where(np.isnan(image), np.nanmean(image), image)
    # The sky is taken out, not the mean, so that the zero padding below is sky too.
    image = image - float(np.percentile(image, _SKY_PERCENTILE))
    smooth = scipy.ndimage.gaussian_filter(np.asarray(model, dtype=np.float64), _MODEL_BLUR_PX)
    pad = math.ceil(max_shift_px) + 2
    image = np.pad(image, pad)
    smooth = np.pad(smooth, pad)
    spectrum = np.fft.rfft2(image) * np.conj(np.fft.rfft2(smooth))
    corr = np.fft.irfft2(spectrum, s=image.shape)
    norm = float(np.sqrt(np.sum(image**2) * np.sum(smooth**2)))
    reach = math.ceil(max_shift_px)
    # One more sample on each side gives the peak at the search's edge its neighbors.
    shifts = np.arange(-reach - 1, reach + 2)
    window = corr[np.ix_(shifts % corr.shape[0], shifts % corr.shape[1])]
    inner = window[1:-1, 1:-1]
    top, left = np.unravel_index(int(np.argmax(inner)), inner.shape)
    row, col = int(top) + 1, int(left) + 1
    peak = float(window[row, col]) / norm if norm > 0.0 else 0.0
    dv = float(shifts[row]) + _parabola_peak(window, row, col, axis=0)
    du = float(shifts[col]) + _parabola_peak(window, row, col, axis=1)
    limit = float(max_shift_px)
    return min(max(dv, -limit), limit), min(max(du, -limit), limit), peak


def _parabola_peak(window: NDArrayFloatType, row: int, col: int, *, axis: int) -> float:
    """The fraction of a pixel by which a correlation's true peak lies off its maximum."""
    size = window.shape[axis]
    index = row if axis == 0 else col
    if index <= 0 or index >= size - 1:
        return 0.0
    if axis == 0:
        before, here, after = window[row - 1, col], window[row, col], window[row + 1, col]
    else:
        before, here, after = window[row, col - 1], window[row, col], window[row, col + 1]
    curvature = before - 2.0 * here + after
    if curvature >= 0.0:
        return 0.0
    return float(0.5 * (before - after) / curvature)


def edge_image(image: NDArrayFloatType, *, blur_px: float = 2.0) -> NDArrayFloatType:
    """The gradient magnitude of an image after a blur.

    A disc's edges lie where its model says, whatever its shading, so correlating edges
    finds the pointing of a disc whose shading the model does not match.

    Parameters:
        image: The image.  A pixel that is not finite is read as zero.
        blur_px: The standard deviation of the blur, in pixels.

    Returns:
        The magnitude of the image's gradient.
    """
    clean = np.where(np.isfinite(image), image, 0.0)
    return np.asarray(scipy.ndimage.gaussian_gradient_magnitude(clean, blur_px), dtype=np.float64)


# ---------------------------------------------------------------------------
# Limb darkening by filter
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DiscRow:
    """One fitted moon disc, as the filter fit reads it.

    Parameters:
        frame: The frame's image ID.
        body: The body, with its terrain when it has one.
        filter_name: The frame's filter combination.
        phase_deg: The disc's phase angle.
        k: The disc's fitted Minnaert exponent.
    """

    frame: str
    body: str
    filter_name: str
    phase_deg: float
    k: float


@dataclass(frozen=True)
class FilterOffset:
    """One filter's exponent offset from the reference filter.

    Parameters:
        filter_name: The filter combination.
        n_frames: The independent frames that carry it with a body that has a reference disc.
        n_bodies: The bodies with a reference disc that those frames show.
        offset: The offset, or None when the filter is below the thresholds.
        error: The offset's standard error from resampling frames, or None.
    """

    filter_name: str
    n_frames: int
    n_bodies: int
    offset: float | None
    error: float | None


@dataclass
class OffsetFit:
    """The exponent model fitted to a set of discs.

    Parameters:
        reference: The reference filter, whose offset is zero.
        slope_per_deg: The shared slope of the exponent in phase.
        slope_error: Its standard error.
        body_levels: Each body's exponent at zero phase in the reference filter.
        offsets: Each filter's offset, in filter order.
        scatter: The standard deviation of the discs' residuals from the model.
        n_discs: The discs the model was fitted to.
        n_frames: The frames they come from.
        unused: The bodies that lack a disc in the reference filter, which are left out.
        n_input_discs: The discs given, including those left out of the fit.
        n_input_frames: The frames given, including those left out of the fit.
    """

    reference: str
    slope_per_deg: float
    slope_error: float | None
    body_levels: dict[str, float]
    offsets: list[FilterOffset]
    scatter: float
    n_discs: int
    n_frames: int
    unused: list[str] = field(default_factory=list)
    n_input_discs: int = 0
    n_input_frames: int = 0


def _fitted_discs(rows: Sequence[DiscRow], reference: str, filters: Sequence[str]) -> list[DiscRow]:
    """The discs the exponent model is fitted to.

    Only bodies with a disc in the reference filter are fitted, since a body seen only
    through other filters cannot be told from those filters' offsets.  Only the reference
    and the given filters are fitted.
    """
    anchored = {row.body for row in rows if row.filter_name == reference}
    return [
        row for row in rows if row.body in anchored and row.filter_name in {reference, *filters}
    ]


def _solve_offsets(
    rows: Sequence[DiscRow], reference: str, filters: Sequence[str]
) -> tuple[float, dict[str, float], dict[str, float], float] | None:
    """Fit the exponent model by least squares; None when it is not determined.

    Only bodies with a disc in the reference filter are fitted, since a body seen only
    through other filters cannot be told from those filters' offsets.
    """
    used = _fitted_discs(rows, reference, filters)
    bodies = sorted({row.body for row in used})
    present = [name for name in filters if any(row.filter_name == name for row in used)]
    if not used or len({row.phase_deg for row in used}) < 2:
        return None
    columns = len(bodies) + 1 + len(present)
    design = np.zeros((len(used), columns))
    target = np.zeros(len(used))
    for i, row in enumerate(used):
        design[i, bodies.index(row.body)] = 1.0
        design[i, len(bodies)] = row.phase_deg
        if row.filter_name != reference:
            design[i, len(bodies) + 1 + present.index(row.filter_name)] = 1.0
        target[i] = row.k
    if np.linalg.matrix_rank(design) < columns or len(used) <= columns:
        return None
    solution, _res, _rank, _sv = np.linalg.lstsq(design, target, rcond=None)
    resid = target - design @ solution
    scatter = float(np.sqrt(np.sum(resid**2) / (len(used) - columns)))
    levels = {name: float(solution[i]) for i, name in enumerate(bodies)}
    offsets = {name: float(solution[len(bodies) + 1 + i]) for i, name in enumerate(present)}
    return float(solution[len(bodies)]), levels, offsets, scatter


def fit_filter_offsets(
    rows: Iterable[DiscRow],
    *,
    reference: str,
    n_boot: int = BOOTSTRAP_SAMPLES,
    seed: int = 884,
) -> OffsetFit | None:
    """Split the fitted exponents by filter.

    Each disc's exponent is modeled as its body's level, plus a slope shared by every
    body times its phase, plus its filter's offset from ``reference``.  A filter is fitted
    when at least :data:`MIN_FRAMES_PER_FILTER` independent frames and
    :data:`MIN_BODIES_PER_FILTER` bodies carry it.  A body with no disc in the reference
    filter is left out of the fit.  The errors resample whole frames with replacement.  A
    resample that cannot determine the fit, or that leaves out the filter, does not give an
    estimate for it.  A filter's error is the scatter of the estimates that resamples gave.  It is
    absent when fewer than 90 percent of the resamples gave one or fewer than two did.

    Parameters:
        rows: The fitted discs.
        reference: The reference filter combination.
        n_boot: The number of resamples.
        seed: The seed of the resampling.

    Returns:
        The fit, or None when the reference filter alone does not determine the model.
    """
    discs = list(rows)
    anchored = {row.body for row in discs if row.filter_name == reference}
    counts: dict[str, set[str]] = defaultdict(set)
    bodies_of: dict[str, set[str]] = defaultdict(set)
    seen: set[str] = set()
    for row in discs:
        seen.add(row.filter_name)
        # A disc of a body without a reference disc is left out of the fit, so its frame
        # does not count toward the frames a filter needs.
        if row.body in anchored:
            counts[row.filter_name].add(row.frame)
            bodies_of[row.filter_name].add(row.body)
    measurable = sorted(
        name
        for name in counts
        if name != reference
        and len(counts[name]) >= MIN_FRAMES_PER_FILTER
        and len(bodies_of[name]) >= MIN_BODIES_PER_FILTER
    )
    solved = _solve_offsets(discs, reference, measurable)
    if solved is None:
        return None
    slope, levels, offsets, scatter = solved
    fitted = _fitted_discs(discs, reference, measurable)
    frames = sorted({row.frame for row in discs})
    by_frame: dict[str, list[DiscRow]] = defaultdict(list)
    for row in discs:
        by_frame[row.frame].append(row)
    rng = np.random.default_rng(seed)
    boot_offsets: dict[str, list[float]] = defaultdict(list)
    boot_slopes: list[float] = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(frames), len(frames))
        resample = [row for index in pick for row in by_frame[frames[int(index)]]]
        again = _solve_offsets(resample, reference, measurable)
        if again is None:
            continue
        boot_slopes.append(again[0])
        for name, value in again[2].items():
            boot_offsets[name].append(value)
    need = max(_MIN_VALID_SHARE * n_boot, float(_MIN_ESTIMATES))
    table = []
    for name in sorted(seen):
        if name == reference:
            continue
        error = None
        if name in offsets and len(boot_offsets[name]) >= need:
            error = float(np.std(boot_offsets[name], ddof=1))
        table.append(
            FilterOffset(
                filter_name=name,
                n_frames=len(counts[name]),
                n_bodies=len(bodies_of[name]),
                offset=offsets.get(name),
                error=error,
            )
        )
    return OffsetFit(
        reference=reference,
        slope_per_deg=slope,
        slope_error=float(np.std(boot_slopes, ddof=1)) if len(boot_slopes) >= need else None,
        body_levels=levels,
        offsets=table,
        scatter=scatter,
        n_discs=len(fitted),
        n_frames=len({row.frame for row in fitted}),
        unused=sorted({row.body for row in discs} - anchored),
        n_input_discs=len(discs),
        n_input_frames=len(frames),
    )


# ---------------------------------------------------------------------------
# Band contrast
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BandFit:
    """The band factor fitted to one planet disc.

    Parameters:
        amplitude: The band factor's amplitude at the best wavenumber of the grid.
        wavenumber: That wavenumber, in radians of cosine phase per radian of latitude.
        phase_deg: The best fit's phase, in degrees.
        amplitude_at_default: The amplitude when the wavenumber is held at
            :data:`DEFAULT_BAND_WAVENUMBER`, or None when that fit did not converge or left
            the range the simulator draws.
        rms_residual: The fit's residual as a share of the disc's mean brightness.
        n_pixels: The pixels the fit counted.
    """

    amplitude: float
    wavenumber: float
    phase_deg: float
    amplitude_at_default: float | None
    rms_residual: float
    n_pixels: int


def _shading_basis(mu0: NDArrayFloatType, mu: NDArrayFloatType) -> NDArrayFloatType:
    """The smooth shading's basis: a quadratic polynomial in the two cosines."""
    return np.stack([np.ones_like(mu0), mu0, mu, mu0 * mu, mu0**2, mu**2], axis=1)


def _fit_one_wavenumber(
    intensity: NDArrayFloatType,
    basis: NDArrayFloatType,
    lat_rad: NDArrayFloatType,
    wavenumber: float,
) -> tuple[float, float, float] | None:
    """Fit shading times ``1 + a cos + b sin`` at one wavenumber.

    The shading coefficients and ``(a, b)`` are solved together by Levenberg-Marquardt on
    the residual ``shading * (1 + a cos + b sin) - intensity``, with its analytic
    Jacobian.  The start is the linear fit of the shading alone followed by the linear
    fit of ``(a, b)`` to what the shading leaves.  The iteration stops when the
    parameters and the residual each change by a relative :data:`_BAND_TOLERANCE`.

    Returns:
        ``(amplitude, phase_rad, rms residual)`` with the residual in the intensity's units.
        None when the iteration did not converge, or when the band factor is not positive
        at every pixel.  The renderer clamps a negative band factor to zero.  A solution that
        crosses zero therefore does not describe a texture the simulator draws.
    """
    cos_term = np.cos(wavenumber * lat_rad)
    sin_term = np.sin(wavenumber * lat_rad)
    scale = float(np.mean(intensity))
    target = intensity / scale
    coef, _res, _rank, _sv = np.linalg.lstsq(basis, target, rcond=None)
    shading = basis @ coef
    extra = np.stack([shading * cos_term, shading * sin_term], axis=1)
    step, _res, _rank, _sv = np.linalg.lstsq(extra, target - shading, rcond=None)
    n_coef = basis.shape[1]

    def residual(params: NDArrayFloatType) -> NDArrayFloatType:
        band = 1.0 + params[n_coef] * cos_term + params[n_coef + 1] * sin_term
        return np.asarray((basis @ params[:n_coef]) * band - target)

    def jacobian(params: NDArrayFloatType) -> NDArrayFloatType:
        band = 1.0 + params[n_coef] * cos_term + params[n_coef + 1] * sin_term
        shade = basis @ params[:n_coef]
        return np.concatenate(
            [basis * band[:, None], (shade * cos_term)[:, None], (shade * sin_term)[:, None]],
            axis=1,
        )

    result = scipy.optimize.least_squares(
        residual,
        np.concatenate([coef, step]),
        jac=jacobian,
        method='lm',
        xtol=_BAND_TOLERANCE,
        ftol=_BAND_TOLERANCE,
        gtol=_BAND_TOLERANCE,
    )
    if not result.success or result.status <= 0:
        return None
    a, b = float(result.x[n_coef]), float(result.x[n_coef + 1])
    if float(np.min(1.0 + a * cos_term + b * sin_term)) <= 0.0:
        return None
    rms = float(np.sqrt(np.mean(result.fun**2))) * scale
    return math.hypot(a, b), math.atan2(-b, a), rms


def fit_band_contrast(
    intensity: NDArrayFloatType,
    mu0: NDArrayFloatType,
    mu: NDArrayFloatType,
    lat_rad: NDArrayFloatType,
    *,
    wavenumbers: Sequence[float] = BAND_WAVENUMBER_GRID,
) -> BandFit | None:
    """Fit a planet disc with a smooth shading times the simulator's band factor.

    The band factor is ``1 + A cos(w * lat + phi)``, as the simulator draws it.  The
    shading is a quadratic polynomial in the cosines of incidence and emission.  This
    approximates the separation of limb darkening from the bands.  At each wavenumber of
    the grid the shading and the band factor are solved together to convergence, and the
    wavenumber with the smallest residual is kept.  A wavenumber whose solution did not converge, or
    whose band factor is not positive on the disc, is skipped.

    Parameters:
        intensity: The counted pixels' brightness.
        mu0: Their cosines of incidence.
        mu: Their cosines of emission.
        lat_rad: Their body-polar (squashed) latitude, in radians.
        wavenumbers: The wavenumbers to try.

    Returns:
        The fit, or None when fewer than 1000 pixels are given or no wavenumber gave a
        valid solution.
    """
    if intensity.size < 1000:
        return None
    step = math.ceil(intensity.size / _MAX_BAND_PIXELS)
    data = np.asarray(intensity[::step], dtype=np.float64)
    basis = _shading_basis(mu0[::step], mu[::step])
    lat = np.asarray(lat_rad[::step], dtype=np.float64)
    trials = {
        w: _fit_one_wavenumber(data, basis, lat, w) for w in {*wavenumbers, DEFAULT_BAND_WAVENUMBER}
    }
    fits = {w: trial for w, trial in trials.items() if trial is not None}
    candidates = [w for w in wavenumbers if w in fits]
    if not candidates:
        return None
    best = min(candidates, key=lambda w: fits[w][2])
    amplitude, phase, resid = fits[best]
    at_default = fits.get(DEFAULT_BAND_WAVENUMBER)
    return BandFit(
        amplitude=amplitude,
        wavenumber=float(best),
        phase_deg=math.degrees(phase),
        amplitude_at_default=None if at_default is None else at_default[0],
        rms_residual=resid / float(np.mean(data)),
        n_pixels=int(data.size),
    )


@dataclass(frozen=True)
class BandRow:
    """One planet frame's band fit.

    Parameters:
        frame: The frame's image ID.
        filter_name: The frame's filter combination.
        amplitude: The fitted amplitude at the best wavenumber.
        amplitude_at_default: The amplitude at the default wavenumber, or None.
    """

    frame: str
    filter_name: str
    amplitude: float
    amplitude_at_default: float | None


@dataclass(frozen=True)
class BandSummary:
    """One filter's band amplitude over its frames.

    Parameters:
        filter_name: The filter combination.
        n_frames: The frames measured.
        amplitude: The median amplitude, or None below the frame threshold.
        error: The standard error of the median from resampling frames, or None.
        amplitude_at_default: The median amplitude at the default wavenumber, or None.
        error_at_default: Its standard error, or None.
        spread: The standard deviation of the frames' amplitudes, or None.
    """

    filter_name: str
    n_frames: int
    amplitude: float | None
    error: float | None
    amplitude_at_default: float | None
    error_at_default: float | None
    spread: float | None


def _median_error(values: NDArrayFloatType, rng: np.random.Generator, n_boot: int) -> float:
    """The standard error of a median, from resampling its values with replacement."""
    picks = rng.integers(0, values.size, (n_boot, values.size))
    return float(np.std(np.median(values[picks], axis=1), ddof=1))


def summarize_by_filter(
    rows: Iterable[BandRow], *, n_boot: int = BOOTSTRAP_SAMPLES, seed: int = 884
) -> list[BandSummary]:
    """Give each filter's band amplitude and its error.

    Parameters:
        rows: The frames' band fits.  Each frame appears once.
        n_boot: The number of resamples.
        seed: The seed of the resampling.

    Returns:
        One summary per filter, sorted by filter.  A filter with fewer than
        :data:`MIN_FRAMES_PER_FILTER` frames gives the frame count alone.
    """
    groups: dict[str, list[BandRow]] = defaultdict(list)
    for row in rows:
        groups[row.filter_name].append(row)
    rng = np.random.default_rng(seed)
    out = []
    for name in sorted(groups):
        group = groups[name]
        if len(group) < MIN_FRAMES_PER_FILTER:
            out.append(BandSummary(name, len(group), None, None, None, None, None))
            continue
        best = np.array([row.amplitude for row in group])
        default = np.array(
            [row.amplitude_at_default for row in group if row.amplitude_at_default is not None]
        )
        have_default = default.size >= MIN_FRAMES_PER_FILTER
        out.append(
            BandSummary(
                filter_name=name,
                n_frames=len(group),
                amplitude=float(np.median(best)),
                error=_median_error(best, rng, n_boot),
                amplitude_at_default=float(np.median(default)) if have_default else None,
                error_at_default=_median_error(default, rng, n_boot) if have_default else None,
                spread=float(np.std(best, ddof=1)),
            )
        )
    return out
