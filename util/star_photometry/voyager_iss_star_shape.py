"""Measure the elongation of a Voyager 2 camera's stars, and how a star's width varies.

The simulator's Voyager kernels (``psf.kernel`` of the ``vgiss`` entries) carry a Gaussian
core with a wing.  ``fit`` measures the core's axis ratio and angle on a camera's real stars,
fitted on the raw product (``*_RAW.IMG``, the vidicon's own signal before any resampling)
with the stars and cutouts of the wing fit of
:mod:`util.star_photometry.voyager_iss_star_psf`, and tests whether the ratio and angle
belong to the camera or to a frame.

**Stars.**  The stars are the rows of the wing fit's ``stars.csv`` (the folder of the
camera's ``voyager_2_*_psf`` output): the stars that pass its isolation cuts, from the
frames it used.  Those that peak 15 to 100 DN above the sky (:data:`PEAK_RANGE_DN`) are
the shape sample, where the vidicon responds linearly; those that peak above 100 DN are
used only by the brightness check.  A star's cutout holds the pixels within
:data:`FIT_RADIUS_PX` of its fitted center, left out where they read zero, are saturated,
lie near a reseau mark, or the archive's despike step changed them outside the reference
radius of 4 px (as the wing fit does).

**Model.**  Each star is drawn as the simulator draws it: a Gaussian core of principal
sigmas ``sigma_u`` and ``sigma_v`` (the first along the direction ``angle_deg`` from the
sample axis toward the line axis) plus an isotropic Moffat wing, both integrated over the
pixel, with the wing held at the camera's adopted raw kernel
(``adopted_kernel`` of the wing fit's ``summary.json``).  Its flux and sky are fitted
linearly and its center on its own.  All stars of a group share the core's three shape
parameters, fitted by least squares weighted by the sky noise of each star's own 8 to 13 px
annulus (a vidicon has no electron domain, so a star's own shot noise is negligible).

**Uncertainty and stability.**  The errors are frame bootstraps (the frames are resampled
with replacement, the star centers held at their fitted values).  The shape is also fitted
within groups of stars (by encounter, exposure, and brightness), and
:func:`consistency` reports the chi-square of the groups' ratios and angles about their
weighted mean.  The two brightness halves share frames, so
:func:`joint_difference` tests their difference with a bootstrap that resamples frames for both
together.  Smear from the platform's motion changes direction between frames, so a
smear-made elongation would scatter in angle between frames and exposures; a shape fixed
on the detector would not.

**GEOMED grid.**  The simulator renders the GEOMED grid.  The raw kernel (the fitted core
and the held wing) is carried to it by
:func:`util.star_photometry.star_psf_summary.resampled_kernel`, which stretches it by the
camera's median GEOMED stretch (``voyager_geomed_stretch.json``) and blurs it with the
resample's bilinear interpolation, as the round kernels were carried.  That treats the
stretch as the same along both axes; the median Jacobian of the frames' tiepoint maps at the
stars, which the summary carries, checks it.

Usage::

    python -m util.star_photometry.voyager_iss_star_shape fit OUT_DIR WING_DIR --camera NAC
        [--bootstrap 200] [--radius 5.5] [--wing-scale 1.0]
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import functools
import itertools
import json
import math
import os
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy.optimize
import scipy.special
from numpy.typing import NDArray
from util.star_photometry.star_field import KERNEL_OVERSAMPLE
from util.star_photometry.star_psf_summary import resampled_kernel
from util.star_photometry.star_wing import finite_or_none
from util.star_photometry.voyager_iss_star_limits import (
    _CLEANED,
    _GEOMA,
    _GEOMED,
    _RAW,
    _RESLOC,
    RESEAU_MASK_PX,
    _image,
    geoma_map,
    reseau_mask,
)
from util.star_photometry.voyager_iss_star_psf import (
    RAW_SIZE,
    TRUNCATION_RAW_PX,
    _geomed_products,
)

__all__ = [
    'FIT_RADIUS_PX',
    'GEOMED_STRETCH',
    'PEAK_RANGE_DN',
    'Shape',
    'consistency',
    'core_covariance',
    'ellipse_from_covariance',
]

FloatArray = NDArray[np.float64]

#: The stars of the shape fit peak this far above the sky (DN): linear in the vidicon.
PEAK_RANGE_DN = (15.0, 100.0)

#: A star's pixels within this distance (raw pixels) of its fitted center are fitted.
FIT_RADIUS_PX = 5.5

#: A cutout's half-width (raw pixels), wide enough for the 8 to 13 px sky annulus.
CUTOUT_HALF_PX = 14

#: The sky annulus (raw pixels) that sets each star's noise, as in the wing fit.
SKY_ANNULUS_PX = (8.0, 13.0)

#: A pixel at or above this raw DN is saturated.
SATURATED_DN = 255

#: The despike step's pixels are left out outside this radius (raw pixels).
REFERENCE_RADIUS_PX = 4.0

#: Samples per pixel side that integrate the model over a pixel.
SUBSAMPLES = 5

#: The rounding of an 8-bit DN, as a variance floor (DN squared).
QUANTIZATION_VARIANCE_DN2 = 1.0 / 12.0

#: The GEOMED stretch of each camera, measured by the wing fit's ``stretch`` command.
GEOMED_STRETCH = Path(__file__).with_name('voyager_geomed_stretch.json')

#: The brightness bins (peak DN above the sky) of the brightness check.
PEAK_BINS_DN = (15.0, 30.0, 60.0, 100.0, 150.0, 255.0)


@dataclass(frozen=True)
class Shape:
    """A Gaussian core's principal sigmas and orientation, in raw pixels.

    Attributes:
        sigma_u: The sigma along the principal axis ``angle_deg`` from the sample axis.
        sigma_v: The sigma along the other.
        angle_deg: The first axis's angle from the sample (``u``) axis toward the line
            (``v``) axis, in degrees.
    """

    sigma_u: float
    sigma_v: float
    angle_deg: float


def core_covariance(shape: Shape) -> FloatArray:
    """Return a core's covariance matrix, ``[[vv, vu], [vu, uu]]`` (pixels squared)."""
    a = math.radians(shape.angle_deg)
    # The first axis, a unit vector (v, u) = (sin a, cos a).
    first = np.array([math.sin(a), math.cos(a)])
    second = np.array([math.cos(a), -math.sin(a)])
    cov: FloatArray = shape.sigma_u**2 * np.outer(first, first) + shape.sigma_v**2 * np.outer(
        second, second
    )
    return cov


def ellipse_from_covariance(cov: FloatArray) -> tuple[float, float, float]:
    """Return a covariance's major sigma, minor sigma, and the major axis's angle.

    Parameters:
        cov: The covariance, ``[[vv, vu], [vu, uu]]``.

    Returns:
        ``(major, minor, angle_deg)``, the angle of the major axis from the sample axis
        toward the line axis, in ``(-90, 90]``.
    """
    values, vectors = np.linalg.eigh(cov)
    major_v, major_u = vectors[:, 1]
    angle = math.degrees(math.atan2(major_v, major_u))
    if angle <= -90.0:
        angle += 180.0
    elif angle > 90.0:
        angle -= 180.0
    return math.sqrt(values[1]), math.sqrt(max(values[0], 0.0)), angle


@dataclass
class Star:
    """One star's cutout and fit state.

    Attributes:
        image_id: The frame.
        index: The star's catalog index in the frame.
        group: The frame's encounter volume set, exposure, and peak, for the groupings.
        dv: Each fitted pixel's line offset from the cutout's integer center (pixels).
        du: The sample offset.
        data: The pixels' DN.
        valid: The pixels fitted.
        noise: The sky noise sigma (DN).
        center: The star's center, ``(v, u)`` offsets from the integer center.
        peak_dn: The star's peak above the sky.
    """

    image_id: str
    index: int
    volume_set: str
    texp: float
    peak_dn: float
    vmag: float
    dv: FloatArray
    du: FloatArray
    data: FloatArray
    valid: NDArray[np.bool_]
    noise: float
    center: FloatArray


def _moffat_density(r2: FloatArray, r0: float, n: float) -> FloatArray:
    """Return a Moffat wing's unit-integral density at squared radii (infinite plane)."""
    out: FloatArray = (n - 2.0) / (2.0 * math.pi * r0**2) * (1.0 + r2 / r0**2) ** (-n / 2.0)
    return out


@functools.lru_cache(maxsize=32)
def _window_fraction(r0: float, n: float) -> float:
    """Return the share of an infinite-plane Moffat wing inside the simulator's window.

    The simulator normalizes the wing over its finite window, ``TRUNCATION_RAW_PX`` raw
    pixels either side of the center, sampled on the render grid
    (:data:`KERNEL_OVERSAMPLE` points per pixel).  This sums the same points, so dividing
    the infinite-plane density by the result gives the wing the simulator draws.
    """
    reach = TRUNCATION_RAW_PX * KERNEL_OVERSAMPLE
    offsets = np.arange(-reach, reach + 1, dtype=np.float64) / KERNEL_OVERSAMPLE
    gv, gu = np.meshgrid(offsets, offsets, indexing='ij')
    return float(_moffat_density(gv**2 + gu**2, r0, n).sum() / KERNEL_OVERSAMPLE**2)


_SUB = (np.arange(SUBSAMPLES) + 0.5) / SUBSAMPLES - 0.5


def star_model(
    shape: Shape, wing: dict[str, float], dv: FloatArray, du: FloatArray, center: FloatArray
) -> FloatArray:
    """Return a unit star's light in each pixel: core and wing integrated over the pixel.

    Parameters:
        shape: The core.
        wing: The kernel's ``w``, ``r0``, and ``n`` (raw pixels).
        dv: The pixels' line offsets from the cutout's integer center.
        du: The sample offsets.
        center: The star's center, ``(v, u)`` offsets from the same point.

    Returns:
        The light each pixel collects for a star of unit flux.  The wing is normalized over
        the simulator's truncation window, as the wing fit's kernel and the simulator's are.
    """
    sv, su = np.meshgrid(_SUB, _SUB, indexing='ij')
    v = dv[:, None] + sv.ravel()[None, :] - center[0]
    u = du[:, None] + su.ravel()[None, :] - center[1]
    a = math.radians(shape.angle_deg)
    x = u * math.cos(a) + v * math.sin(a)
    y = -u * math.sin(a) + v * math.cos(a)
    core = np.exp(-0.5 * ((x / shape.sigma_u) ** 2 + (y / shape.sigma_v) ** 2)) / (
        2.0 * math.pi * shape.sigma_u * shape.sigma_v
    )
    wing_density = _moffat_density(v**2 + u**2, wing['r0'], wing['n']) / _window_fraction(
        wing['r0'], wing['n']
    )
    return np.asarray(((1.0 - wing['w']) * core + wing['w'] * wing_density).mean(axis=1))


def _solve_star(star: Star, model: FloatArray, mask: NDArray[np.bool_]) -> FloatArray:
    """Return the weighted residuals of a star after its flux and sky are fitted linearly."""
    design = np.column_stack([model[mask], np.ones(int(mask.sum()))])
    data = star.data[mask]
    coef, *_ = np.linalg.lstsq(design, data, rcond=None)
    return np.asarray((design @ coef - data) / star.noise)


def _mask(star: Star) -> NDArray[np.bool_]:
    """Return the pixels of a star that are fitted."""
    return star.valid


def _shape_of(p: Sequence[float] | FloatArray) -> Shape:
    """Return the shape of the parameters ``(log sigma_u, log sigma_v, angle_deg)``."""
    return Shape(math.exp(p[0]), math.exp(p[1]), float(p[2]))


def fit_shape(
    stars: Sequence[Star],
    wing: dict[str, float],
    start: Shape,
    *,
    scale_only: bool = False,
) -> tuple[Shape, float, int]:
    """Fit the core shared by ``stars`` with each star's center held.

    Parameters:
        stars: The stars.
        wing: The wing, held.
        start: The starting core.
        scale_only: Fit only a common scale of ``start``'s sigmas, holding its ratio and
            angle.

    Returns:
        ``(shape, chi2, n_pixels)``.
    """
    masks = [_mask(s) for s in stars]

    def residuals(p: FloatArray) -> FloatArray:
        if scale_only:
            shape = Shape(
                start.sigma_u * math.exp(p[0]), start.sigma_v * math.exp(p[0]), start.angle_deg
            )
        else:
            shape = _shape_of(p)
        return np.concatenate(
            [
                _solve_star(s, star_model(shape, wing, s.dv, s.du, s.center), m)
                for s, m in zip(stars, masks, strict=True)
            ]
        )

    x0 = (
        np.array([0.0])
        if scale_only
        else np.array([math.log(start.sigma_u), math.log(start.sigma_v), start.angle_deg])
    )
    result = scipy.optimize.least_squares(residuals, x0, x_scale='jac')
    if scale_only:
        shape = Shape(
            start.sigma_u * math.exp(result.x[0]),
            start.sigma_v * math.exp(result.x[0]),
            start.angle_deg,
        )
    else:
        shape = _shape_of(result.x)
    return shape, float(np.sum(result.fun**2)), int(result.fun.size)


def frame_fit(stars: Sequence[Star], wing: dict[str, float], start: Shape) -> dict[str, float]:
    """Fit one frame's stars alone, with errors from the fit's own covariance.

    Parameters:
        stars: The frame's stars.
        wing: The held wing.
        start: The starting core.

    Returns:
        The ratio and angle with errors, and the reduced chi-square that the errors are scaled
        by (when above one).
    """
    masks = [_mask(s) for s in stars]

    def residuals(p: FloatArray) -> FloatArray:
        shape = _shape_of(p)
        return np.concatenate(
            [
                _solve_star(s, star_model(shape, wing, s.dv, s.du, s.center), m)
                for s, m in zip(stars, masks, strict=True)
            ]
        )

    x0 = np.array([math.log(start.sigma_u), math.log(start.sigma_v), start.angle_deg])
    result = scipy.optimize.least_squares(residuals, x0, x_scale='jac')
    reduced = float(np.sum(result.fun**2)) / max(result.fun.size - 3 - 4 * len(stars), 1)
    cov = np.linalg.pinv(result.jac.T @ result.jac) * max(reduced, 1.0)

    def ratio_angle(p: FloatArray) -> FloatArray:
        major, minor, angle = canonical(_shape_of(p))
        return np.array([major / minor, angle])

    base = ratio_angle(result.x)
    grad = np.zeros((2, 3))
    for k in range(3):
        step = np.zeros(3)
        step[k] = 1e-4
        delta = ratio_angle(result.x + step) - base
        delta[1] = (delta[1] + 90.0) % 180.0 - 90.0
        grad[:, k] = delta / 1e-4
    err = np.sqrt(np.diag(grad @ cov @ grad.T))
    return {
        'ratio': float(base[0]),
        'ratio_err': float(err[0]),
        'angle_deg': float(base[1]),
        'angle_err_deg': float(err[1]),
        'reduced_chi2': reduced,
    }


def fit_response(
    stars: Sequence[Star],
    wing: dict[str, float],
    shape: Shape,
    *,
    scale: bool,
    compression: bool,
) -> dict[str, Any]:
    """Fit stars with a core scale and a compressive response, either or both.

    The vidicon's response is taken as ``DN = x / (1 + x / x0)`` of the linear signal ``x``
    above the sky, which is linear for ``x`` far below ``x0`` and compresses above it.  Each
    star's flux and sky are fitted on their own; the core scale and ``x0`` are shared.

    Parameters:
        stars: The stars.
        wing: The held wing.
        shape: The core at scale 1.
        scale: Fit a common scale of the core's sigmas.
        compression: Fit the compressive response.

    Returns:
        The chi-square, the pixel count, the scale, and ``x0`` (DN; None when not fitted).
    """
    n = len(stars)
    peaks = np.array([s.peak_dn for s in stars])
    x0_start = [math.log(500.0)] if compression else []
    shared = ([0.0] if scale else []) + x0_start
    start = np.concatenate(
        [shared, np.log(np.maximum(peaks, 1.0)), [float(np.median(s.data[s.valid])) for s in stars]]
    )
    n_shared = len(shared)

    def residuals(p: FloatArray) -> FloatArray:
        k = math.exp(p[0]) if scale else 1.0
        x0 = math.exp(min(p[-2 * n - 1], 40.0)) if compression else math.inf
        core = Shape(shape.sigma_u * k, shape.sigma_v * k, shape.angle_deg)
        out = []
        for i, s in enumerate(stars):
            model = star_model(core, wing, s.dv, s.du, s.center)
            x = math.exp(p[n_shared + i]) * model / model.max()
            out.append(((p[n_shared + n + i] + x / (1.0 + x / x0) - s.data) / s.noise)[s.valid])
        return np.concatenate(out)

    result = scipy.optimize.least_squares(residuals, start, x_scale='jac')
    return {
        'chi2': float(np.sum(result.fun**2)),
        'n_pixels': int(result.fun.size),
        'scale': math.exp(result.x[0]) if scale else 1.0,
        'x0_dn': math.exp(min(result.x[n_shared - 1], 40.0)) if compression else None,
    }


def fit_centers(stars: Sequence[Star], shape: Shape, wing: dict[str, float]) -> None:
    """Refit each star's center with the core held, in place."""
    for star in stars:
        mask = _mask(star)

        def residuals(
            c: FloatArray, star: Star = star, mask: NDArray[np.bool_] = mask
        ) -> FloatArray:
            return _solve_star(star, star_model(shape, wing, star.dv, star.du, c), mask)

        star.center = scipy.optimize.least_squares(residuals, star.center, x_scale=1.0).x


def canonical(shape: Shape) -> tuple[float, float, float]:
    """Return a core's major sigma, minor sigma, and major-axis angle in ``(-90, 90]``."""
    return ellipse_from_covariance(core_covariance(shape))


def _bootstrap(
    stars: Sequence[Star],
    wing: dict[str, float],
    start: Shape,
    *,
    draws: int,
    seed: int,
) -> list[tuple[float, float, float]]:
    """Return the canonical core of ``draws`` refits to frames resampled with replacement."""
    by_frame: dict[str, list[Star]] = defaultdict(list)
    for s in stars:
        by_frame[s.image_id].append(s)
    frames = sorted(by_frame)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(draws):
        picks = rng.integers(0, len(frames), size=len(frames))
        sample = [s for k in picks for s in by_frame[frames[k]]]
        out.append(canonical(fit_shape(sample, wing, start)[0]))
    return out


def summarize(
    stars: Sequence[Star], wing: dict[str, float], start: Shape, *, draws: int
) -> dict[str, Any]:
    """Fit a group of stars and bootstrap its core.

    Parameters:
        stars: The group.
        wing: The held wing.
        start: The starting core.
        draws: The bootstrap draws.

    Returns:
        The group's counts, major and minor sigma, ratio, and angle with errors, and the
        chi-square of the fit.
    """
    shape, chi2, n_pixels = fit_shape(stars, wing, start)
    major, minor, angle = canonical(shape)
    out: dict[str, Any] = {
        'n_stars': len(stars),
        'n_frames': len({s.image_id for s in stars}),
        'n_pixels': n_pixels,
        'chi2': chi2,
        'reduced_chi2': chi2 / max(n_pixels - 3 - 4 * len(stars), 1),
        'sigma_major': major,
        'sigma_minor': minor,
        'ratio': major / minor,
        'angle_deg': angle,
    }
    if draws and out['n_frames'] >= 3:
        boot = np.array(_bootstrap(stars, wing, shape, draws=draws, seed=1319))
        ratio = boot[:, 0] / boot[:, 1]
        # The angle scatter is taken about the fitted angle, wrapped to (-90, 90].
        delta = (boot[:, 2] - angle + 90.0) % 180.0 - 90.0
        out.update(
            sigma_major_err=float(boot[:, 0].std()),
            sigma_minor_err=float(boot[:, 1].std()),
            ratio_err=float(ratio.std()),
            angle_err_deg=float(delta.std()),
        )
    return out


def shared_frames(groups: dict[str, list[Star]]) -> bool:
    """Return whether any frame holds stars of more than one of ``groups``."""
    owner: dict[str, int] = {}
    for k, members in enumerate(groups.values()):
        for s in members:
            if owner.setdefault(s.image_id, k) != k:
                return True
    return False


def joint_difference(
    first: Sequence[Star],
    second: Sequence[Star],
    wing: dict[str, float],
    start: Shape,
    *,
    draws: int,
    seed: int,
) -> dict[str, float]:
    """Return two groups' differences in ratio and angle, bootstrapped jointly by frame.

    Groups that share frames (the two brightness halves) are not independent: a frame's
    effect enters both.  Each draw resamples the frames of both groups together, with
    replacement, and refits both groups on the stars of the picked frames, so the scatter
    of the difference carries the frames' covariance.

    Parameters:
        first: The first group.
        second: The second group.
        wing: The held wing.
        start: The starting core.
        draws: The bootstrap draws.
        seed: The random seed.

    Returns:
        ``ratio_diff`` and ``angle_diff_deg`` (second less first, the angle wrapped to
        ``(-90, 90]``) with their bootstrap errors ``ratio_diff_err`` and
        ``angle_diff_err_deg``, and the chi-squares ``ratio_diff_chi2`` and
        ``angle_diff_chi2`` of the differences against zero (one degree of freedom each).
    """
    by_frame: dict[str, tuple[list[Star], list[Star]]] = defaultdict(lambda: ([], []))
    for k, members in enumerate((first, second)):
        for s in members:
            by_frame[s.image_id][k].append(s)
    frames = sorted(by_frame)

    def core(stars: Sequence[Star]) -> tuple[float, float]:
        major, minor, angle = canonical(fit_shape(stars, wing, start)[0])
        return major / minor, angle

    ratio_0, angle_0 = core(first)
    ratio_1, angle_1 = core(second)
    ratio_diff = ratio_1 - ratio_0
    angle_diff = (angle_1 - angle_0 + 90.0) % 180.0 - 90.0
    rng = np.random.default_rng(seed)
    ratio_draws: list[float] = []
    angle_draws: list[float] = []
    for _ in range(draws):
        picks = rng.integers(0, len(frames), size=len(frames))
        sample = [by_frame[frames[k]] for k in picks]
        a = [s for pair in sample for s in pair[0]]
        b = [s for pair in sample for s in pair[1]]
        if not a or not b:
            continue
        r_a, t_a = core(a)
        r_b, t_b = core(b)
        ratio_draws.append(r_b - r_a)
        angle_draws.append((t_b - t_a - angle_diff + 90.0) % 180.0 - 90.0)
    ratio_err = float(np.std(ratio_draws))
    angle_err = float(np.std(angle_draws))
    return {
        'ratio_diff': ratio_diff,
        'ratio_diff_err': ratio_err,
        'ratio_diff_chi2': (ratio_diff / ratio_err) ** 2,
        'angle_diff_deg': angle_diff,
        'angle_diff_err_deg': angle_err,
        'angle_diff_chi2': (angle_diff / angle_err) ** 2,
    }


def consistency(groups: dict[str, dict[str, Any]]) -> dict[str, float]:
    """Return the chi-square of groups' ratios and angles about their weighted means.

    The angles are axial (periodic over 180 degrees), so their mean is an axial mean and
    their residuals wrap modulo 180.

    Parameters:
        groups: Group summaries with ``ratio``, ``ratio_err``, ``angle_deg``, and
            ``angle_err_deg``.

    Returns:
        ``ratio_chi2``, ``angle_chi2``, and their degrees of freedom ``dof``, the number
        of groups less one.
    """
    names = [k for k, g in groups.items() if 'ratio_err' in g]
    out: dict[str, float] = {'dof': float(len(names) - 1)}
    if len(names) < 2:
        return out
    for key, err in (('ratio', 'ratio_err'), ('angle_deg', 'angle_err_deg')):
        value = np.array([groups[k][key] for k in names])
        sigma = np.array([groups[k][err] for k in names])
        weight = 1.0 / sigma**2
        if key == 'angle_deg':
            # A major axis repeats every 180 degrees: average it as an axis, and take each
            # residual about the mean modulo 180.
            twice = np.radians(2.0 * value)
            mean = 0.5 * math.degrees(
                math.atan2(
                    float(np.sum(weight * np.sin(twice))), float(np.sum(weight * np.cos(twice)))
                )
            )
            residual = (value - mean + 90.0) % 180.0 - 90.0
        else:
            mean = float(np.sum(weight * value) / np.sum(weight))
            residual = value - mean
        out[f'{key}_mean'] = mean
        out[f'{key}_chi2'] = float(np.sum((residual / sigma) ** 2))
    return out


def _read_rows(wing_dir: Path) -> list[dict[str, str]]:
    """Return the wing fit's ``stars.csv`` rows of stars that passed its isolation cuts."""
    with (wing_dir / 'stars.csv').open() as f:
        rows = list(csv.DictReader(f))
    return [r for r in rows if r['reason'] in ('', 'peak_out_of_range')]


def _centroid(cut: FloatArray, valid: NDArray[np.bool_], v: float, u: float) -> FloatArray:
    """Return a star's center from two centroid passes within 3 px of ``(v, u)``."""
    gv, gu = np.indices(cut.shape, dtype=np.float64)
    sky = float(np.median(cut[valid]))
    for _ in range(3):
        weight = np.where(
            valid & (np.hypot(gv - v, gu - u) <= 3.0), np.clip(cut - sky, 0.0, None), 0.0
        )
        if weight.sum() <= 0.0:
            break
        v, u = float((weight * gv).sum() / weight.sum()), float((weight * gu).sum() / weight.sum())
    return np.array([v, u])


def load_stars(
    wing_dir: Path, camera_name: str, *, fit_radius_px: float
) -> tuple[list[Star], FloatArray]:
    """Read every star's cutout, and each frame's GEOMED-per-raw Jacobian at its stars.

    Parameters:
        wing_dir: The wing fit's output folder.
        camera_name: The simulator's camera name, ``vgiss_2_nac`` or ``vgiss_2_wac``.
        fit_radius_px: The radius (raw pixels) of the pixels fitted about each star.

    Returns:
        ``(stars, jacobians)``: the stars, and the ``(n, 2, 2)`` array of the GEOMED pixels
        per raw pixel, ``d(v, u)_geomed / d(v, u)_raw``, at each star in the same order.
    """
    paths = {
        Path(p).name.split('_')[0]: p
        for p in _geomed_products(Path(os.environ['PDS3_HOLDINGS_DIR']))[camera_name]
    }
    frames: dict[str, float] = {}
    with (wing_dir / 'frames.csv').open() as f:
        for row in csv.DictReader(f):
            frames[row['image_id']] = float(row['texp'])
    by_frame: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in _read_rows(wing_dir):
        by_frame[row['image_id']].append(row)
    stars: list[Star] = []
    jacobians: list[FloatArray] = []
    size = 2 * CUTOUT_HALF_PX + 1
    gv, gu = np.indices((size, size), dtype=np.float64)
    for image_id in sorted(by_frame):
        geomed = paths[image_id]
        raw = _image(geomed.replace(_GEOMED, _RAW))
        changed = raw != _image(geomed.replace(_GEOMED, _CLEANED))
        reseau_vu = np.loadtxt(geomed.replace(_GEOMED, _RESLOC), delimiter=',')[:, 1:3] - 1.0
        reseau = reseau_mask(reseau_vu, size=RAW_SIZE, radius_px=RESEAU_MASK_PX)
        mapping = geoma_map(Path(geomed.replace(_GEOMED, _GEOMA)))
        volume_set = geomed.split('/volumes/')[1].split('/')[0]
        for row in by_frame[image_id]:
            v, u = float(row['raw_v']), float(row['raw_u'])
            iv, iu = round(v), round(u)
            window = (
                slice(iv - CUTOUT_HALF_PX, iv + CUTOUT_HALF_PX + 1),
                slice(iu - CUTOUT_HALF_PX, iu + CUTOUT_HALF_PX + 1),
            )
            cut = raw[window].astype(np.float64)
            fix = np.array([CUTOUT_HALF_PX + v - iv, CUTOUT_HALF_PX + u - iu])
            radius = np.hypot(gv - fix[0], gu - fix[1])
            valid = (cut > 0) & (cut < SATURATED_DN) & ~reseau[window]
            valid &= ~(changed[window] & (radius > REFERENCE_RADIUS_PX))
            annulus = (radius >= SKY_ANNULUS_PX[0]) & (radius < SKY_ANNULUS_PX[1]) & valid
            if annulus.sum() < 40:
                continue
            ring = cut[annulus]
            sigma = 1.4826 * float(np.median(np.abs(ring - np.median(ring))))
            noise = math.sqrt(sigma**2 + QUANTIZATION_VARIANCE_DN2)
            peak = float(row['peak_dn']) if row['peak_dn'] else math.nan
            center = _centroid(cut, valid & (radius <= 3.0), fix[0], fix[1])
            fit_pixels = np.hypot(gv - center[0], gu - center[1]) <= fit_radius_px
            stars.append(
                Star(
                    image_id=image_id,
                    index=int(row['index']),
                    volume_set=volume_set,
                    texp=frames[image_id],
                    peak_dn=peak,
                    vmag=float(row['vmag']),
                    dv=(gv - CUTOUT_HALF_PX)[fit_pixels],
                    du=(gu - CUTOUT_HALF_PX)[fit_pixels],
                    data=cut[fit_pixels],
                    valid=valid[fit_pixels],
                    noise=noise,
                    center=center - CUTOUT_HALF_PX,
                )
            )
            # The GEOMED-per-raw Jacobian: Newton on the GEOMED-to-raw map from the
            # stretch's first guess, then the inverse of the map's derivative.
            target = np.array([v, u])
            g = 500.0 + 1.175 * (target - (RAW_SIZE - 1) / 2.0)
            for _ in range(6):
                g = g + (target - mapping(g[None, :])[0]) * 1.175
            step = np.eye(2)
            d_raw = np.column_stack(
                [
                    (mapping((g + step[k])[None, :])[0] - mapping((g - step[k])[None, :])[0]) / 2.0
                    for k in range(2)
                ]
            )
            jacobians.append(np.linalg.inv(d_raw))
    return stars, np.array(jacobians)


def _refine_centers(
    stars: Sequence[Star], wing: dict[str, float], start: Shape, *, scale_only: bool = False
) -> tuple[Shape, float, int]:
    """Alternate the shared shape's fit and the stars' center fits, and return the shape.

    The stars' centers are refit in place, so a caller that must keep the centers that it holds
    passes copies (see :func:`_copied`).

    Parameters:
        stars: The stars, whose centers are refit.
        wing: The held wing.
        start: The starting core.
        scale_only: Fit only a common scale of ``start``'s sigmas, as the round model does.

    Returns:
        ``(shape, chi2, n_pixels)`` of the last shape fit.
    """
    shape = start
    chi2 = 0.0
    n_pixels = 0
    for _ in range(3):
        fit_centers(stars, shape, wing)
        shape, chi2, n_pixels = fit_shape(
            stars, wing, start if scale_only else shape, scale_only=scale_only
        )
    return shape, chi2, n_pixels


def _copied(stars: Sequence[Star]) -> list[Star]:
    """Return copies of ``stars`` whose centers can be refit without touching the originals."""
    return [dataclasses.replace(s, center=s.center.copy()) for s in stars]


def _in_shape_range(star: Star) -> bool:
    """Return whether a star's peak lies in the range that the shape fit takes."""
    return PEAK_RANGE_DN[0] <= star.peak_dn <= PEAK_RANGE_DN[1]


def jacobian_median(stars: Sequence[Star], jacobians: FloatArray) -> FloatArray:
    """Return the median GEOMED-per-raw Jacobian over the stars of the shape fit.

    Parameters:
        stars: Every loaded star.
        jacobians: Each star's Jacobian, ``(len(stars), 2, 2)``.

    Returns:
        The median over the stars whose peak lies in :data:`PEAK_RANGE_DN`.
    """
    in_range = np.array([_in_shape_range(s) for s in stars])
    return np.asarray(np.median(jacobians[in_range], axis=0))


def brightness_by_peak(
    stars: Sequence[Star], wing: dict[str, float], shape: Shape
) -> dict[str, Any]:
    """Fit each peak bin's stars for a core scale and a compressive response.

    The shape fit refines the centers of the stars in :data:`PEAK_RANGE_DN`.  The brighter
    stars' centers start at their detection centroids, so they are refined here, with the
    core held, before the response is fitted.

    Parameters:
        stars: Every loaded star.
        wing: The held wing.
        shape: The fitted core at scale 1.

    Returns:
        Each bin's star and frame counts and its four fits, keyed by the bin's label.
    """
    fit_centers([s for s in stars if not _in_shape_range(s)], shape, wing)
    bins: dict[str, Any] = {}
    for lo, hi in itertools.pairwise(PEAK_BINS_DN):
        members = [s for s in stars if lo <= s.peak_dn < hi]
        if len(members) < 2:
            continue
        entry: dict[str, Any] = {
            'n_stars': len(members),
            'n_frames': len({s.image_id for s in members}),
        }
        for label, with_scale, with_compression in (
            ('faint_core_linear', False, False),
            ('core_scale', True, False),
            ('compression', False, True),
            ('both', True, True),
        ):
            fitted = fit_response(
                members, wing, shape, scale=with_scale, compression=with_compression
            )
            entry[label] = {
                **fitted,
                'reduced_chi2': fitted['chi2']
                / max(fitted['n_pixels'] - 2 * len(members) - with_scale - with_compression, 1),
            }
        bins[f'{lo:g} to {hi:g} DN'] = entry
    return bins


def _split(stars: Sequence[Star]) -> dict[str, dict[str, list[Star]]]:
    """Return the stability check's partitions of the stars, each a set of disjoint groups.

    A partition divides every star into exactly one of its groups, so the groups of one
    partition can be tested against each other without counting a star twice.  The three
    partitions are ``encounter``, ``exposure``, and ``brightness``.  A group of fewer than
    three frames is left out.

    Parameters:
        stars: The stars of the shape fit.

    Returns:
        The groups of each partition, keyed by partition name and then group name.
    """
    encounter = {
        f'encounter {volume_set}': [s for s in stars if s.volume_set == volume_set]
        for volume_set in sorted({s.volume_set for s in stars})
    }
    exposure = {
        'exposure at most 3 s': [s for s in stars if s.texp <= 3.0],
        'exposure over 3 s': [s for s in stars if s.texp > 3.0],
    }
    cut = float(np.median([s.peak_dn for s in stars]))
    brightness = {
        'peak below median': [s for s in stars if s.peak_dn < cut],
        'peak above median': [s for s in stars if s.peak_dn >= cut],
    }
    partitions = {'encounter': encounter, 'exposure': exposure, 'brightness': brightness}
    return {
        name: {k: v for k, v in groups.items() if len({s.image_id for s in v}) >= 3}
        for name, groups in partitions.items()
    }


def _main_fit(args: argparse.Namespace) -> None:
    """Run the ``fit`` subcommand.

    Parameters:
        args: The parsed arguments.
    """
    wing_summary = json.loads((args.wing_dir / 'summary.json').read_text())
    form = wing_summary.get('adopted_form', 'moffat')
    if form != 'moffat':
        raise SystemExit(
            f'{args.wing_dir / "summary.json"} adopts a {form!r} wing; this fit holds only a '
            "'moffat' wing (r0 and n)."
        )
    kernel = wing_summary['adopted_kernel']
    wing = {'w': kernel['w'] * args.wing_scale, 'r0': kernel['r0'], 'n': kernel['n']}
    camera_name = f'vgiss_2_{args.camera.lower()}'
    stars, jacobians = load_stars(args.wing_dir, camera_name, fit_radius_px=args.radius)
    start = Shape(kernel['sigma_u'], kernel['sigma_v'], 0.0)
    linear = [s for s in stars if _in_shape_range(s)]
    round_start = Shape(kernel['sigma_u'], kernel['sigma_v'] * 0.8, 20.0)
    # The round core is fitted on its own copies, with centers refit for the round model, so
    # that each model sees only its own centers.  The elliptical refinement then moves the
    # linear stars' centers in place for everything that follows.
    round_stars = _copied(linear)
    round_shape, round_chi2, n_pixels = _refine_centers(round_stars, wing, start, scale_only=True)
    shape, _, _ = _refine_centers(linear, wing, round_start)
    result: dict[str, Any] = {
        'camera': args.camera,
        'wing_held': wing,
        'round_kernel_raw_sigma': kernel['sigma_u'],
        'fit_radius_px': args.radius,
        'peak_range_dn': PEAK_RANGE_DN,
        'all': summarize(linear, wing, shape, draws=args.bootstrap),
    }
    result['round_chi2'] = round_chi2
    result['round_sigma'] = round_shape.sigma_u
    result['n_pixels'] = n_pixels
    partitions = _split(linear)
    groups = {
        name: summarize(members, wing, shape, draws=args.bootstrap)
        for split in partitions.values()
        for name, members in split.items()
    }
    result['groups'] = groups
    # Each partition is tested alone, so no star enters a chi-square twice.
    result['consistency'] = {
        name: consistency({k: groups[k] for k in split}) for name, split in partitions.items()
    }
    # A partition whose two groups share frames (the brightness halves) is tested on the
    # difference, bootstrapped jointly by frame, because the groups' own errors are not
    # independent.
    for name, split in partitions.items():
        members = list(split.values())
        if len(members) == 2 and shared_frames(split) and args.bootstrap:
            joint = joint_difference(
                members[0], members[1], wing, shape, draws=args.bootstrap, seed=1319
            )
            # The joint chi-squares replace the independent ones, which treat the shared
            # frames as two samples.
            result['consistency'][name].update(
                ratio_chi2=joint['ratio_diff_chi2'],
                angle_deg_chi2=joint['angle_diff_chi2'],
                joint=joint,
            )
    by_frame: dict[str, list[Star]] = defaultdict(list)
    for s in linear:
        by_frame[s.image_id].append(s)
    frame_fits = {k: {**frame_fit(v, wing, shape), 'n_stars': len(v)} for k, v in by_frame.items()}
    result['frames'] = frame_fits
    result['frame_consistency'] = consistency(
        {k: v for k, v in frame_fits.items() if v['angle_err_deg'] < 30.0 and v['ratio_err'] < 1.0}
    )
    # Brightness: a common scale of the core, ratio and angle held, by peak bin.
    result['brightness_by_peak'] = brightness_by_peak(stars, wing, shape)
    result['jacobian_median'] = jacobian_median(stars, jacobians).tolist()
    major, minor, angle = canonical(shape)
    frame_stretch = json.loads(GEOMED_STRETCH.read_text())[camera_name]['median']
    carried = resampled_kernel(
        {
            'sigma_u': major,
            'sigma_v': minor,
            'angle_deg': angle,
            'w': wing['w'],
            'r0': wing['r0'],
            'n': wing['n'],
        },
        scale=frame_stretch,
        bilinear=True,
    )
    result['geomed_stretch'] = frame_stretch
    result['geomed_kernel'] = carried.kernel
    result['geomed_kernel_misfit'] = carried.misfit
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / 'summary.json').write_text(
        json.dumps(finite_or_none(result), indent=1, allow_nan=False) + '\n'
    )
    with (args.out_dir / 'stars.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(
            ['image_id', 'index', 'vmag', 'texp', 'volume_set', 'peak_dn', 'used_in_shape_fit']
        )
        for s in stars:
            used = _in_shape_range(s)
            writer.writerow(
                [s.image_id, s.index, s.vmag, s.texp, s.volume_set, s.peak_dn, int(used)]
            )
    print(json.dumps(result, indent=1))


def main() -> None:
    """Measure the shape of a Voyager 2 camera's stars."""
    parser = argparse.ArgumentParser(description=(__doc__ or '').splitlines()[0])
    sub = parser.add_subparsers(dest='command', required=True)
    f = sub.add_parser('fit', help="Fit the core's axis ratio and angle")
    f.add_argument('out_dir', type=Path)
    f.add_argument('wing_dir', type=Path, help="The wing fit's output folder")
    f.add_argument('--camera', choices=('NAC', 'WAC'), required=True)
    f.add_argument('--bootstrap', type=int, default=200)
    f.add_argument('--radius', type=float, default=FIT_RADIUS_PX, help='Fit radius (raw pixels)')
    f.add_argument(
        '--wing-scale', type=float, default=1.0, help="Multiplies the held wing's fraction"
    )
    args = parser.parse_args()
    _main_fit(args)


if __name__ == '__main__':
    main()
