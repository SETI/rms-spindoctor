"""Stack stars' wing profiles over frames and fit a kernel's core and wing to the stack.

Each star's encircled light and wing come from :mod:`util.star_photometry.star_wing`, measured
about its own fitted center.  This module stacks them as a weighted mean over stars, with an
uncertainty from the scatter of bootstrap resamples of whole frames (the stars of one frame
share its sky and pointing), and fits two kernels to the stacked curves, the model stacked
over the same stars with the same weights: a Gaussian core with a Moffat wing, fitted by its
core sigma, wing fraction, and the wing's radius and index; and a Gaussian core with a
power-law wing, fitted by its core sigma, wing fraction, and the wing's index and inner and
outer radii.  A core that is not circular keeps the starting kernel's ratio of ``sigma_v`` to
``sigma_u``, and the fit's ``sigma`` is the geometric mean of the two.  It also holds the
cuts a camera sets on its stars, the isolation rule, the tables, the plot, and the summary
that the per-camera programs share.
"""

from __future__ import annotations

import csv
import dataclasses
import json
import math
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy.optimize
from numpy.typing import NDArray
from util.star_photometry.star_field import (
    CENTER_SEARCH_PX,
    encircled_energy_radii,
    kernel_star_image,
)
from util.star_photometry.star_wing import (
    EE_RADII_PX,
    HALF_PX,
    REALISM_N_BINS,
    REALISM_R_MAX_PX,
    REFERENCE_RADIUS_PX,
    RING_RADII_PX,
    SKY_OUTER_PX,
    StarProfile,
    model_curves,
    star_profile,
    wing_level_and_slope,
)

from spindoctor.sim.instruments.catalog import instrument_entry

__all__ = [
    'MIN_BOOTSTRAP',
    'MIN_EE_VAR',
    'MIN_RING_VAR',
    'OUTER_ISOLATION_PX',
    'POWER_LAW_START',
    'REGISTRATION_SIGMAS_PX',
    'STAR_FIELDS',
    'Stack',
    'WingCuts',
    'WingFit',
    'add_center_columns',
    'finite_or_none',
    'fit_kernel_to_stack',
    'fit_wing',
    'kernel_report',
    'latest_records',
    'mark_failures',
    'model_stack',
    'neighbor_reason',
    'plot_wing',
    'profile_chosen',
    'registration_widening',
    'simulator_kernel',
    'stack_profiles',
    'star_fields',
    'wing_floor',
    'write_csv',
    'write_tables',
    'write_wing',
]

FloatArray = NDArray[np.float64]


#: A catalog neighbor whose light lands in a star's outer rings or its sky annulus is
#: checked against :attr:`WingCuts.outer_isolation_dmag`.
OUTER_ISOLATION_PX = SKY_OUTER_PX


@dataclass(frozen=True)
class WingCuts:
    """One camera's star cuts, each chosen on that camera's own stars.

    Attributes:
        min_snr: The least flux SNR within 8 px for a star to be used.
        max_smear_px: The largest predicted smear (pixels) that a used star may have.
        max_peak_fraction: A star's brightest pixel, less the sky, stays under this
            fraction of saturation.
        isolation_px: A catalog neighbor within this distance (pixels) ...
        isolation_dmag: ... leaves a star out unless it is this many magnitudes fainter.
        outer_isolation_dmag: A neighbor within :data:`OUTER_ISOLATION_PX` leaves a star
            out unless it is this many magnitudes fainter.
    """

    min_snr: float
    max_smear_px: float
    max_peak_fraction: float
    isolation_px: float
    isolation_dmag: float
    outer_isolation_dmag: float


#: The fewest bootstrap resamples whose scatter is taken as an uncertainty.
MIN_BOOTSTRAP = 20


#: The smallest variances (squared units) of a star's encircled light and of its rings
#: that set a stacking weight, so a star with a zero variance cannot take an unbounded weight.
MIN_EE_VAR = 1e-12
MIN_RING_VAR = 1e-18


#: The per-axis registration errors (pixels) whose widening is measured.
REGISTRATION_SIGMAS_PX = (0.25, 0.5, 1.0)


#: The starting power-law kernel of the fit.  A start with the wing's flat core wider than
#: about 1 px converges to a poorer minimum (chi-square 5.9 per point against 4.1), where the
#: wing's core sits outside the Gaussian's.
POWER_LAW_START = {
    'sigma_v': 0.74,
    'sigma_u': 0.74,
    'w': 0.6,
    'index': 2.7,
    'r_inner': 0.3,
    'r_outer': 20.0,
}


#: The fitted wing parameters of each form, after the core sigma and the wing fraction.
_WING_PARAMS = {'moffat': ('r0', 'n'), 'power_law': ('index', 'r_inner', 'r_outer')}


#: The lower and upper bounds of the fitted ``(sigma, w, *wing)`` of each form; a
#: power-law wing's outer radius is bounded above by the kernel's half-width.
_FIT_BOUNDS = {
    'moffat': ((0.3, 0.0, 0.2, 2.2), (1.5, 0.9, 20.0, 8.0)),
    'power_law': ((0.3, 0.0, 1.0, 0.1, 4.0), (1.5, 0.9, 5.0, 4.0, math.inf)),
}


@dataclass
class Stack:
    """Stacked profiles with bootstrap uncertainties over frames.

    Attributes:
        ee: The weighted mean of ``L(r) / L(4)``.
        ee_err: Its bootstrap standard deviation.
        rings: The weighted mean ring values.
        rings_err: Their bootstrap standard deviations.
        level: The wing's level (the ring at :data:`util.star_photometry.star_wing.LEVEL_RING_PX`).
        level_err: Its bootstrap standard deviation.
        slope: The wing's power-law index over
            :data:`util.star_photometry.star_wing.SLOPE_RANGE_PX`.
        slope_err: Its bootstrap standard deviation.
        n_stars: Stars stacked.
        n_frames: Frames they lie on.
    """

    ee: FloatArray
    ee_err: FloatArray
    rings: FloatArray
    rings_err: FloatArray
    level: float
    level_err: float
    slope: float
    slope_err: float
    n_stars: int
    n_frames: int


def _weighted(values: FloatArray, weights: FloatArray) -> FloatArray:
    """Return the weighted mean over the first axis."""
    mean: FloatArray = np.sum(values * weights, axis=0) / np.sum(weights, axis=0)
    return mean


def stack_profiles(
    profiles: Sequence[StarProfile], *, n_boot: int, seed: int = 1306
) -> tuple[Stack, FloatArray, FloatArray]:
    """Stack stars' profiles, weighting each value by its inverse variance.

    The variances set only the weights, and they treat the sky and the pixels shared with
    the 4 px aperture as independent; the uncertainties come from the bootstrap.

    Parameters:
        profiles: The stars.
        n_boot: Bootstrap resamples of whole frames.
        seed: The bootstrap's seed.

    Returns:
        ``(stack, ee_weights, ring_weights)``, the weights per star and radius, for
        stacking the stars' models the same way.

    Raises:
        ValueError: If the stars lie on fewer than 2 frames or ``n_boot`` is under
            :data:`MIN_BOOTSTRAP`, so the bootstrap cannot give an uncertainty.
    """
    ee = np.array([p.ee for p in profiles])
    rings = np.array([p.rings for p in profiles])
    w_ee = 1.0 / np.maximum(np.array([p.ee_var for p in profiles]), MIN_EE_VAR)
    w_rings = 1.0 / np.maximum(np.array([p.rings_var for p in profiles]), MIN_RING_VAR)
    frames: dict[str, list[int]] = defaultdict(list)
    for k, p in enumerate(profiles):
        frames[p.image_id].append(k)
    groups = list(frames.values())
    if len(groups) < 2 or n_boot < MIN_BOOTSTRAP:
        raise ValueError(
            f'a bootstrap needs 2 frames and {MIN_BOOTSTRAP} draws: {len(groups)}, {n_boot}'
        )
    rng = np.random.default_rng(seed)
    boots_ee, boots_rings, boots_ls = [], [], []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[g] for g in pick])
        boots_ee.append(_weighted(ee[idx], w_ee[idx]))
        boots_rings.append(_weighted(rings[idx], w_rings[idx]))
        boots_ls.append(wing_level_and_slope(boots_rings[-1]))
    ls = np.array(boots_ls)
    mean_rings = _weighted(rings, w_rings)
    level, slope = wing_level_and_slope(mean_rings)
    stack = Stack(
        ee=_weighted(ee, w_ee),
        ee_err=np.std(boots_ee, axis=0),
        rings=mean_rings,
        rings_err=np.std(boots_rings, axis=0),
        level=level,
        level_err=float(np.std(ls[:, 0])),
        slope=slope,
        slope_err=float(np.nanstd(ls[:, 1])),
        n_stars=len(profiles),
        n_frames=len(groups),
    )
    return stack, w_ee, w_rings


def model_stack(
    kernel: dict[str, float],
    profiles: Sequence[StarProfile],
    w_ee: FloatArray,
    w_rings: FloatArray,
    *,
    truncation_px: int,
) -> tuple[FloatArray, FloatArray]:
    """Return a kernel's ``ee`` and ``rings``, stacked over the stars' centers and weights.

    Parameters:
        kernel: The kernel.
        profiles: The stars, at whose centers the kernel is drawn.
        w_ee: The stars' ``ee`` weights from :func:`stack_profiles`.
        w_rings: Their ring weights.
        truncation_px: The kernel's half-width in pixels.

    Returns:
        ``(ee, rings)``.
    """
    curves = [
        model_curves(kernel, p.center_v, p.center_u, truncation_px=truncation_px) for p in profiles
    ]
    ee = np.array([c[0] for c in curves])
    rings = np.array([c[1] for c in curves])
    return _weighted(ee, w_ee), _weighted(rings, w_rings)


def _residuals(ee: FloatArray, rings: FloatArray, stack: Stack) -> FloatArray:
    """Return a model's ``ee`` and rings less the stack's, over the stack's errors.

    The reference radius, where every ``ee`` is 1, is left out.
    """
    keep = np.array([r != REFERENCE_RADIUS_PX for r in EE_RADII_PX])
    return np.concatenate(
        [(ee[keep] - stack.ee[keep]) / stack.ee_err[keep], (rings - stack.rings) / stack.rings_err]
    )


def _form(kernel: dict[str, float]) -> str:
    """Return the wing form of a kernel mapping: ``power_law`` or ``moffat``."""
    return 'power_law' if all(k in kernel for k in _WING_PARAMS['power_law']) else 'moffat'


def _kernel(p: Sequence[float] | FloatArray, form: str, aspect: float) -> dict[str, float]:
    """Return the kernel of fitted parameters ``(sigma, w, *wing)``.

    Parameters:
        p: The fitted parameters, ``sigma`` the geometric mean of the core's two sigmas.
        form: The wing's form, ``'moffat'`` or ``'power_law'``.
        aspect: The core's ratio of ``sigma_v`` to ``sigma_u``, held fixed (1 for a circular
            core).

    Returns:
        The kernel.
    """
    sigma, w, *wing = (float(x) for x in p)
    root = math.sqrt(aspect)
    return {
        'sigma_v': sigma * root,
        'sigma_u': sigma / root,
        'w': w,
        **dict(zip(_WING_PARAMS[form], wing, strict=True)),
    }


def fit_kernel_to_stack(
    profiles: Sequence[StarProfile],
    stack: Stack,
    w_ee: FloatArray,
    w_rings: FloatArray,
    *,
    start: dict[str, float],
    truncation_px: int,
    hold_core: bool = False,
) -> tuple[dict[str, float], dict[str, float], float]:
    """Fit a kernel's core sigma, wing fraction, and wing to a stack.

    The wing's form is the starting kernel's: a Moffat wing fits its radius and index, and a
    power-law wing its index and inner and outer radii, the outer at most
    ``truncation_px``.

    The residuals are the stacked stars' ``ee`` (less the reference radius, where it is 1)
    and rings, less the kernel's stacked over the same stars, over the bootstrap
    uncertainties.

    Parameters:
        profiles: The stars.
        stack: Their stack.
        w_ee: Their ``ee`` weights.
        w_rings: Their ring weights.
        start: The starting kernel of the fit, which sets the wing's form and the core's
            ratio of ``sigma_v`` to ``sigma_u``, which is held fixed.
        truncation_px: The kernel's half-width in pixels.
        hold_core: Whether to hold the core's two sigmas at the starting kernel's, fitting
            only ``w`` and the wing.

    Returns:
        ``(kernel, errors, chi2_per_point)``, ``errors`` the formal one-sigma errors of
        ``sigma`` (the geometric mean of the core's two sigmas, left out when the core is
        held), ``w``, and the wing's parameters scaled by the reduced chi-square.  The ``ee``
        values are cumulative and share pixels with the rings, so the formal errors
        understate the true ones.

    Raises:
        ValueError: If an uncertainty of the stack, other than ``ee`` at the reference
            radius, is not finite and positive.
        RuntimeError: If the fit does not converge.
    """
    keep = np.array([r != REFERENCE_RADIUS_PX for r in EE_RADII_PX])
    errors_in = np.concatenate([stack.ee_err[keep], stack.rings_err])
    if not np.all(np.isfinite(errors_in) & (errors_in > 0.0)):
        raise ValueError('the stack needs finite, positive uncertainties to be fitted')

    form = _form(start)
    aspect = start['sigma_v'] / start['sigma_u']
    sigma0 = math.sqrt(start['sigma_v'] * start['sigma_u'])
    first = 1 if hold_core else 0
    fitted = ('sigma', 'w', *_WING_PARAMS[form])[first:]
    lower, upper = (np.array(b, dtype=np.float64) for b in _FIT_BOUNDS[form])
    if form == 'power_law':
        upper[-1] = float(truncation_px)
    lower, upper = lower[first:], upper[first:]

    def full(p: FloatArray) -> FloatArray:
        """Return ``(sigma, w, *wing)`` of the fitted parameters."""
        return np.concatenate([[sigma0], p]) if hold_core else p

    def residuals(p: FloatArray) -> FloatArray:
        """Return the model-minus-data vector of the stack for the fitted parameters."""
        ee, rings = model_stack(
            _kernel(full(p), form, aspect), profiles, w_ee, w_rings, truncation_px=truncation_px
        )
        return _residuals(ee, rings, stack)

    p0 = np.array([sigma0, start['w'], *(start[k] for k in _WING_PARAMS[form])])[first:]
    p0 = np.clip(p0, lower, upper)
    result = scipy.optimize.least_squares(
        residuals, p0, bounds=(lower, upper), diff_step=1e-3, x_scale='jac'
    )
    if not result.success:
        raise RuntimeError(f'the kernel fit did not converge: {result.message}')
    dof = max(result.fun.size - result.x.size, 1)
    reduced = float(np.sum(result.fun**2)) / dof
    covariance = np.linalg.pinv(result.jac.T @ result.jac) * reduced
    errors = np.sqrt(np.clip(np.diag(covariance), 0.0, None))
    return (
        _kernel(full(result.x), form, aspect),
        dict(zip(fitted, (float(e) for e in errors), strict=True)),
        float(np.mean(result.fun**2)),
    )


def registration_widening(
    kernel: dict[str, float],
    profiles: Sequence[StarProfile],
    sigma_px: float,
    *,
    truncation_px: int,
    draws: int = 8,
    seed: int = 343,
) -> tuple[float, float]:
    """Return the median EE50 and EE80 of kernel stars measured about a displaced center.

    Each star is drawn noise-free at a real star's fitted center and measured with the
    realism comparison's estimator about a center moved by a Gaussian error of
    ``sigma_px`` on each axis.

    Parameters:
        kernel: The kernel.
        profiles: The stars, at whose centers the kernel is drawn.
        sigma_px: The per-axis registration error (pixels); 0 measures at the true center.
        truncation_px: The kernel's half-width in pixels.
        draws: Displaced centers per star.
        seed: The seed of the displacements.

    Returns:
        ``(ee50, ee80)``, the medians over every star and draw.
    """
    rng = np.random.default_rng(seed)
    size = 2 * HALF_PX + 1
    ee50, ee80 = [], []
    for p in profiles:
        image = kernel_star_image(kernel, size, p.center_v, p.center_u, truncation_px=truncation_px)
        for _ in range(draws if sigma_px > 0.0 else 1):
            dv, du = rng.normal(0.0, sigma_px, 2) if sigma_px > 0.0 else (0.0, 0.0)
            a, b = encircled_energy_radii(
                image,
                p.center_v + dv,
                p.center_u + du,
                r_max=REALISM_R_MAX_PX,
                n_bins=REALISM_N_BINS,
            )
            ee50.append(a)
            ee80.append(b)
    return float(np.nanmedian(ee50)), float(np.nanmedian(ee80))


def kernel_report(
    kernel: dict[str, float],
    profiles: Sequence[StarProfile],
    stack: Stack,
    w_ee: FloatArray,
    w_rings: FloatArray,
    *,
    truncation_px: int,
) -> dict[str, Any]:
    """Return a kernel's stacked curves, ratios, wing, and realism radii beside the stars'.

    Parameters:
        kernel: The kernel.
        profiles: The stars.
        stack: Their stack.
        w_ee: Their ``ee`` weights.
        w_rings: Their ring weights.
        truncation_px: The kernel's half-width in pixels.

    Returns:
        The report, JSON-serializable.
    """
    ee, rings = model_stack(kernel, profiles, w_ee, w_rings, truncation_px=truncation_px)
    level, slope = wing_level_and_slope(rings)
    i8, i12 = EE_RADII_PX.index(8.0), EE_RADII_PX.index(12.0)
    widening = {
        str(s): registration_widening(kernel, profiles, s, truncation_px=truncation_px)
        for s in (0.0, *REGISTRATION_SIGMAS_PX)
    }
    return {
        'kernel': kernel,
        'ee': ee.tolist(),
        'rings': rings.tolist(),
        'ratio_8_4': float(ee[i8]),
        'ratio_12_8': float(ee[i12] / ee[i8]),
        'wing_level': level,
        'wing_slope': slope,
        'chi2_per_point': float(np.mean(_residuals(ee, rings, stack) ** 2)),
        'realism_ee50_ee80_by_registration_sigma': widening,
    }


def wing_floor(stack: Stack) -> float:
    """Return the lower limit of the wing plot's log axis, half the faintest measured ring.

    A kernel's outer rings can reach zero past its truncation, which would stretch the axis
    down to values no measurement reaches, so only the stars' own positive rings set it.

    Parameters:
        stack: The stars' stack.

    Returns:
        Half the smallest positive, finite ring of the stack.
    """
    rings = np.asarray(stack.rings, dtype=np.float64)
    return 0.5 * float(np.min(rings[np.isfinite(rings) & (rings > 0.0)]))


def plot_wing(
    path: Path,
    title: str,
    stack: Stack,
    models: dict[str, dict[str, Any]],
    *,
    curves: Sequence[tuple[str, str]] = (
        ('tuned kernel', 'tab:blue'),
        ('simulator kernel', 'tab:red'),
    ),
) -> None:
    """Write the stars' stacked wing and encircled light against each kernel's.

    Parameters:
        path: The PNG to write.
        title: The camera's name, for the title.
        stack: The stars' stack.
        models: Each kernel's report by label.
        curves: The kernels drawn, as ``(label, color)``, each a key of ``models``.
    """
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    panels = (
        ('rings', RING_RADII_PX, 'mean pixel / light within 4 px', 'log'),
        ('ee', np.array(EE_RADII_PX), 'light within r / light within 4 px', 'linear'),
    )
    for axis, (key, radii, ylabel, yscale) in zip(axes, panels, strict=True):
        error = getattr(stack, f'{key}_err')
        axis.errorbar(radii, getattr(stack, key), yerr=error, fmt='ko', label='real stars')
        for label, color in curves:
            axis.plot(radii, models[label][key], '-', color=color, label=label)
        axis.set(xscale='log', yscale=yscale, xlabel='radius (px)', ylabel=ylabel)
        axis.grid(True, which='both', alpha=0.3)
        axis.legend()
    axes[0].set_ylim(bottom=wing_floor(stack))
    axes[0].set_title(f'{title} wing: {stack.n_stars} stars on {stack.n_frames} frames')
    axes[1].set_title('Encircled light')
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def write_csv(path: Path, rows: Sequence[dict[str, Any]], *, fields: Sequence[str]) -> None:
    """Write rows to CSV under a header of ``fields``, kept by an empty table."""
    with path.open('w', newline='') as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fields), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def finite_or_none(value: Any) -> Any:
    """Return a summary with every non-finite float replaced by None, for strict JSON."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: finite_or_none(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [finite_or_none(v) for v in value]
    return value


def neighbor_reason(
    star: dict[str, Any], neighbors: Sequence[dict[str, Any]], cuts: WingCuts
) -> str:
    """Return why a catalog neighbor leaves a star out of the wing measurement, or ``''``.

    Parameters:
        star: The star's record (``index``, ``vmag``, ``v``, ``u``).
        neighbors: Every catalog star of its frame.
        cuts: The star cuts that apply.

    Returns:
        ``'neighbor'`` for a star within :attr:`WingCuts.isolation_px` of a brighter one (less
        than :attr:`WingCuts.isolation_dmag` fainter), ``'outer_neighbor'`` for one that lies
        within :data:`OUTER_ISOLATION_PX` of a star less than
        :attr:`WingCuts.outer_isolation_dmag` fainter, else ``''``.
    """
    v, u = float(star['v']), float(star['u'])
    outer = ''
    for other in neighbors:
        if other is star or other['index'] == star['index']:
            continue
        distance = math.hypot(float(other['v']) - v, float(other['u']) - u)
        dmag = float(other['vmag']) - float(star['vmag'])
        if distance < cuts.isolation_px and dmag < cuts.isolation_dmag:
            return 'neighbor'
        if distance < OUTER_ISOLATION_PX and dmag < cuts.outer_isolation_dmag:
            outer = 'outer_neighbor'
    return outer


def _center_at_search_bound(profile: StarProfile) -> bool:
    """Whether a profile's fitted center sits at the edge of the center fit's search range.

    The center fit may move the center up to :data:`CENTER_SEARCH_PX` from the pointing
    fix on each axis.  A center on that edge is a fit that wanted to go farther: the star
    is blended with another or the pointing fix missed it, and its profile is not the
    profile of one star at its own center.

    Parameters:
        profile: The star's profile.

    Returns:
        True when the center is at the bound on either axis.
    """
    # The bounded fit stops a little short of its bound (1.99994 on a LORRI star), so the
    # test allows the 0.001 px at which the tables round a center.
    limit = CENTER_SEARCH_PX - 1e-3
    return (
        abs(profile.center_v - profile.fix_v) >= limit
        or abs(profile.center_u - profile.fix_u) >= limit
    )


def profile_chosen(
    by_frame: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]],
    cutouts: Sequence[Sequence[FloatArray] | None],
    *,
    gain_of: Callable[[dict[str, Any]], float],
    bad_cutout: Callable[[FloatArray], bool],
    kernel: dict[str, float],
    truncation_px: int,
) -> tuple[list[StarProfile], dict[tuple[str, int], str], set[str]]:
    """Measure the profiles of chosen stars from their frames' cutouts.

    Parameters:
        by_frame: The chosen ``(record, star)`` pairs of each frame, by image ID.
        cutouts: Each frame's cutouts in ``by_frame``'s order and each pair's order, or None
            for a frame whose product could not be read.
        gain_of: Returns a frame record's electrons per DN.
        bad_cutout: Whether a cutout holds a pixel the product does not (a star with one is
            left out).
        kernel: The kernel that fits each star's center.
        truncation_px: The kernel's half-width in pixels.

    Returns:
        ``(profiles, failed, unreadable)``: the profiles, the reason each star left out is
        left out by ``(image_id, index)`` (``missing_data``, ``center_fit_failed``,
        ``center_at_bound``, or ``frame_unreadable``), and the frames whose product could not
        be read.
    """
    failed: dict[tuple[str, int], str] = {}
    profiles: list[StarProfile] = []
    unreadable: set[str] = set()
    for (image_id, pairs), frame_cutouts in zip(by_frame.items(), cutouts, strict=True):
        if frame_cutouts is None:
            unreadable.add(image_id)
            for _, star in pairs:
                failed[(image_id, int(star['index']))] = 'frame_unreadable'
            continue
        for (record, star), cutout in zip(pairs, frame_cutouts, strict=True):
            key = (image_id, int(star['index']))
            if bad_cutout(cutout):
                failed[key] = 'missing_data'
                continue
            profile = star_profile(
                cutout,
                star,
                image_id=image_id,
                gain_e_per_dn=gain_of(record),
                kernel=kernel,
                truncation_px=truncation_px,
            )
            if profile is None:
                failed[key] = 'center_fit_failed'
            elif _center_at_search_bound(profile):
                failed[key] = 'center_at_bound'
            else:
                profiles.append(profile)
    return profiles, failed, unreadable


def mark_failures(
    frame_rows: list[dict[str, Any]],
    star_rows: list[dict[str, Any]],
    failed: dict[tuple[str, int], str],
    unreadable: set[str],
) -> None:
    """Record, in the tables' rows, the stars and frames that failed after their selection.

    Each star that failed takes its reason and leaves its frame's count; a frame left with
    no star used takes ``frame_unreadable`` or ``frame_no_star_used``.

    Parameters:
        frame_rows: The frame rows, updated in place.
        star_rows: The star rows, updated in place.
        failed: The reason each star failed, by ``(image_id, index)``.
        unreadable: The frames whose product could not be read.
    """
    for row in star_rows:
        reason = failed.get((row['image_id'], int(row['index'])))
        if reason:
            row['reason'] = reason
    for row in frame_rows:
        row['n_used'] -= sum(1 for image_id, _ in failed if image_id == row['image_id'])
        if not row['reason'] and row['image_id'] in unreadable:
            row['reason'] = 'frame_unreadable'
        elif not row['reason'] and row['n_used'] == 0:
            row['reason'] = 'frame_no_star_used'


@dataclass
class WingFit:
    """The stacked wing of a camera's stars and the kernels fitted to it.

    Attributes:
        stack: The stars' stack.
        summary: The summary of the stack and the kernels, JSON-serializable (a non-finite
            value is None).
        models: Each kernel's report by label (``tuned kernel``, ``simulator kernel``,
            ``fitted kernel``, ``fitted power-law kernel``), for the plot.
    """

    stack: Stack
    summary: dict[str, Any]
    models: dict[str, dict[str, Any]]


def fit_wing(
    profiles: Sequence[StarProfile],
    *,
    center_kernel: dict[str, float],
    sim_kernel: dict[str, float],
    truncation_px: int,
    n_boot: int,
    power_law_start: dict[str, float] = POWER_LAW_START,
    sim_truncation_px: int | None = None,
    hold_core: bool = False,
) -> WingFit:
    """Stack stars' profiles and fit a Moffat-wing kernel and a power-law-wing kernel to them.

    Parameters:
        profiles: The stars.
        center_kernel: The kernel that fitted each star's center; the Moffat fit starts from
            it, and it is drawn as the ``tuned kernel``.
        sim_kernel: The simulator's current kernel for the camera.
        truncation_px: The kernel's half-width in pixels.
        n_boot: Bootstrap resamples of whole frames.
        power_law_start: The starting kernel of the power-law fit.
        sim_truncation_px: The half-width at which the simulator draws its kernel, when it
            differs from ``truncation_px``.
        hold_core: Whether both fits hold the core's sigmas at ``center_kernel``'s (the
            power-law fit's at ``power_law_start``'s).

    Returns:
        The fit.
    """
    stack, w_ee, w_rings = stack_profiles(profiles, n_boot=n_boot)
    fits = {
        form: fit_kernel_to_stack(
            profiles,
            stack,
            w_ee,
            w_rings,
            start=start,
            truncation_px=truncation_px,
            hold_core=hold_core,
        )
        for form, start in (('moffat', center_kernel), ('power_law', power_law_start))
    }
    sim_truncation = truncation_px if sim_truncation_px is None else sim_truncation_px
    models = {
        label: kernel_report(kernel, profiles, stack, w_ee, w_rings, truncation_px=half_width)
        for label, kernel, half_width in (
            ('tuned kernel', center_kernel, truncation_px),
            ('simulator kernel', sim_kernel, sim_truncation),
            ('fitted kernel', fits['moffat'][0], truncation_px),
            ('fitted power-law kernel', fits['power_law'][0], truncation_px),
        )
    }
    i8, i12 = EE_RADII_PX.index(8.0), EE_RADII_PX.index(12.0)
    fix_error = [math.hypot(p.center_v - p.fix_v, p.center_u - p.fix_u) for p in profiles]

    def median(name: str) -> float:
        """Return the median of one profile field over the stars."""
        return float(np.nanmedian([getattr(p, name) for p in profiles]))

    stars = {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in vars(stack).items()}
    stars.update(
        ratio_8_4=float(stack.ee[i8]),
        ratio_8_4_err=float(stack.ee_err[i8]),
        ratio_12_8=float(stack.ee[i12] / stack.ee[i8]),
        realism_ee50_ee80_fitted_center=[median('ee50'), median('ee80')],
        realism_ee50_ee80_fix_place=[median('ee50_fix'), median('ee80_fix')],
        fix_error_rms_px=float(np.sqrt(np.mean(np.square(fix_error)))),
        replaced_px_median=median('n_replaced'),
    )
    summary = {
        'ee_radii_px': list(EE_RADII_PX),
        'ring_radii_px': RING_RADII_PX.tolist(),
        'stars': stars,
        'kernels': models,
        'fitted_kernel_errors': fits['moffat'][1],
        'fitted_power_law_kernel_errors': fits['power_law'][1],
    }
    return WingFit(stack=stack, summary=finite_or_none(summary), models=models)


def star_fields(snr_field: str = 'snr_8px') -> tuple[str, ...]:
    """Return the columns of ``stars.csv``, kept by an empty selection.

    Parameters:
        snr_field: The name of the SNR column, which carries the aperture it is measured in.

    Returns:
        The column names.
    """
    return (
        'image_id',
        'index',
        'vmag',
        'v',
        'u',
        snr_field,
        'smear_px',
        'reason',
        'center_v',
        'center_u',
        'n_replaced',
    )


#: The columns of ``stars.csv`` with the 8 px SNR column.
STAR_FIELDS = star_fields()


def latest_records(path: Path) -> list[dict[str, Any]]:
    """Return a JSON-lines file's frame records, one per frame, in image ID order.

    A frame measured again after an error keeps its measurement.

    Parameters:
        path: The file.

    Returns:
        The records.
    """
    by_id: dict[str, dict[str, Any]] = {}
    with path.open() as records_file:
        for line in records_file:
            record = json.loads(line)
            if 'error' not in record or record['frame']['image_id'] not in by_id:
                by_id[record['frame']['image_id']] = record
    return [by_id[image_id] for image_id in sorted(by_id)]


def add_center_columns(star_rows: list[dict[str, Any]], profiles: Sequence[StarProfile]) -> None:
    """Add each used star's fitted center (relative to the pointing fix) and replaced pixels.

    Parameters:
        star_rows: The star rows, updated in place.
        profiles: The used stars.
    """
    used = {(p.image_id, p.index): p for p in profiles}
    for row in star_rows:
        p = used.get((row['image_id'], int(row['index'])))
        row['center_v'] = '' if p is None else round(p.center_v - p.fix_v, 3)
        row['center_u'] = '' if p is None else round(p.center_u - p.fix_u, 3)
        row['n_replaced'] = '' if p is None else p.n_replaced


def write_tables(
    out: Path,
    frame_rows: Sequence[dict[str, Any]],
    star_rows: Sequence[dict[str, Any]],
    *,
    frame_fields: Sequence[str],
    snr_field: str = 'snr_8px',
) -> None:
    """Write ``frames.csv`` and ``stars.csv``, first removing an earlier run's summary and plot.

    A failed fit must not leave an earlier run's summary and plot beside the new tables.

    Parameters:
        out: The output directory, which exists.
        frame_rows: One row per frame.
        star_rows: One row per listed star.
        frame_fields: The columns of ``frames.csv``.
        snr_field: The name of the SNR column of ``stars.csv``.
    """
    for stale in ('summary.json', 'wing.png'):
        (out / stale).unlink(missing_ok=True)
    write_csv(out / 'frames.csv', frame_rows, fields=frame_fields)
    write_csv(out / 'stars.csv', star_rows, fields=star_fields(snr_field))


def write_wing(
    out: Path,
    title: str,
    fit: WingFit,
    *,
    curves: Sequence[tuple[str, str]] | None = None,
) -> None:
    """Write ``summary.json`` and ``wing.png`` of a fit and print the summary.

    Parameters:
        out: The output directory, which exists.
        title: The camera's name, for the plot's title.
        fit: The fit.
        curves: The kernels drawn by the plot, as ``(label, color)``; the tuned and the
            simulator kernel when None.
    """
    (out / 'summary.json').write_text(json.dumps(fit.summary, indent=1, allow_nan=False) + '\n')
    if curves is None:
        plot_wing(out / 'wing.png', title, fit.stack, fit.models)
    else:
        plot_wing(out / 'wing.png', title, fit.stack, fit.models, curves=curves)
    print(
        json.dumps(
            {k: v for k, v in fit.summary.items() if k != 'kernels'}, indent=1, allow_nan=False
        )
    )
    for label, report in fit.summary['kernels'].items():
        shown = {k: v for k, v in report.items() if k not in ('ee', 'rings')}
        print(label, json.dumps(shown, allow_nan=False))


def simulator_kernel(instrument: str) -> tuple[dict[str, float], int]:
    """Return an instrument's simulator kernel as a flat mapping, and its truncation.

    Parameters:
        instrument: The simulator instrument's name (``'coiss_nac'``).

    Returns:
        ``(kernel, truncation_px)``, the kernel with the keys of the fit's kernels.

    Raises:
        ValueError: If the instrument has no PSF kernel.
    """
    psf = instrument_entry(instrument).psf
    k = psf.kernel
    if k is None:
        raise ValueError(f'{instrument} lacks a PSF kernel')
    wing = {key: float(v) for key, v in dataclasses.asdict(k.wing).items() if key != 'form'}
    kernel = {'sigma_v': k.sigma_v, 'sigma_u': k.sigma_u, 'w': k.w, **wing}
    return kernel, int(psf.truncation_px)
