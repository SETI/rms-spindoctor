"""Select the stars of a wing measurement and fit a camera's kernel to their stack.

Each star's encircled light and wing come from :mod:`util.star_photometry.star_wing`, measured
about its own fitted center, and the stacking and kernel fit are there too.  This module holds
the cuts set by a camera on its stars, the isolation rule, the fit of a Moffat and a power-law
kernel to the stack of the accepted stars, the tables, and the summary shared by the per-camera
programs.
"""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from util.star_photometry.star_field import (
    CENTER_SEARCH_PX,
)
from util.star_photometry.star_wing import (
    EE_RADII_PX,
    RING_RADII_PX,
    SKY_OUTER_PX,
    Stack,
    StarProfile,
    finite_or_none,
    fit_kernel_to_stack,
    kernel_report,
    plot_wing,
    stack_profiles,
    star_profile,
    write_csv,
)

from spindoctor.sim.instruments.catalog import instrument_entry

__all__ = [
    'OUTER_ISOLATION_PX',
    'POWER_LAW_START',
    'STAR_FIELDS',
    'WingCuts',
    'WingFit',
    'add_center_columns',
    'fit_wing',
    'latest_records',
    'mark_failures',
    'neighbor_reason',
    'profile_chosen',
    'simulator_kernel',
    'star_fields',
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
    drawn: Sequence[str] = ('tuned kernel', 'simulator kernel'),
) -> None:
    """Write ``summary.json`` and ``wing.png`` of a fit and print the summary.

    Parameters:
        out: The output directory, which exists.
        title: The camera's name, for the plot's title.
        fit: The fit.
        drawn: The labels of the kernels the plot draws, at most four.
    """
    (out / 'summary.json').write_text(json.dumps(fit.summary, indent=1, allow_nan=False) + '\n')
    plot_wing(out / 'wing.png', title, fit.stack, fit.models, drawn=drawn)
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
