"""Fit a giant planet's Minnaert curve to its measured frames.

:func:`build_curve` takes the frames measured by a mission's reader (the pixels of
:func:`~util.sim_realism.disc_profile.locate_disc_pixels`) and gives a curve: the exponent
from the frames' free fits, the coefficient of each bin from its first 5 usable frames,
and the longest run of bins that each have at least 3 usable frames.  :func:`group_record`
gives the record of one group's curve, or of why it has no curve, with the frames behind
it.  The frames and their phase bins are chosen in ``planet_frames``.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from util.sim_realism.disc_profile import (
    MIN_FRAME_PIXELS,
    DiscPixels,
    FrameFit,
    fit_frame,
    frame_limit_reason,
)
from util.sim_realism.planet_frames import (
    BIN_EDGES_DEG,
    MIN_FRAMES_PER_BIN,
    MIN_RANGE_DEG,
    PICK_SPACING_S,
    PICKS_PER_BIN,
    bin_of,
)

__all__ = [
    'FREE_K_MAX_PHASE_DEG',
    'FREE_K_MIN_SPAN',
    'NO_CURVE_REASONS',
    'Curve',
    'CurveBin',
    'CurveFrame',
    'build_curve',
    'curve_record',
    'group_record',
]


@dataclass(frozen=True)
class CurveFrame:
    """One measured frame offered to a curve, in the bin that holds its measured phase.

    Attributes:
        image_id: The frame's identifier.
        rank: The frame's order in its bin's picks: the frames picked first, then the
            backups in phase order.
        pixels: The frame's selected pixels, from ``locate_disc_pixels`` in
            :mod:`util.sim_realism.disc_profile`.
        time_s: The frame's start time in seconds (:func:`clock_s`), None when unknown.
            It spaces the frames within a bin.
        ranked_bin: The index of the bin in which the frame was ranked, the ``bin`` of its
            row from :func:`~util.sim_realism.planet_frames.ranked_frames`.  Frames of
            equal rank are taken in the order of this index, then of their identifiers.
    """

    image_id: str
    rank: int
    pixels: DiscPixels
    time_s: float | None = None
    ranked_bin: int = 0


@dataclass(frozen=True)
class CurveBin:
    """One phase bin of a curve.

    Attributes:
        phase_min_deg: The bin's lower edge.
        phase_max_deg: The bin's upper edge.
        coefficient: The median coefficient K of the bin's frames, to 3 decimals.
        frames: How many frames the median is taken over.
        image_ids: The identifiers of those frames.
        phases_deg: Their phases.
    """

    phase_min_deg: float
    phase_max_deg: float
    coefficient: float
    frames: int
    image_ids: tuple[str, ...]
    phases_deg: tuple[float, ...]


@dataclass(frozen=True)
class Curve:
    """A measured Minnaert curve of one planet in one passband.

    Attributes:
        k: The exponent, to 2 decimals.  It is the median free exponent of the frames that
            are below 120 degrees of phase (:data:`FREE_K_MAX_PHASE_DEG`), have a positive
            free exponent, span at least 1 in ``ln(mu0 mu)`` (:data:`FREE_K_MIN_SPAN`),
            and keep at least 1,500 pixels in the free fit
            (:data:`~util.sim_realism.disc_profile.MIN_FRAME_PIXELS`).
        k_frames: How many frames gave the exponent.
        k_spread: The 16th and 84th percentiles of those frames' exponents.
        bins: The bins of the longest run.
        measured_min_deg: The smallest phase of the first bin's frames.
        measured_max_deg: The largest phase of the last bin's frames.
        runs: Every run of bins with enough frames, as the smallest phase, the largest
            phase, and the number of bins.
        rejected: Each frame left out of the fits, with the reason.
        residuals: The frames' rms in ln I/F at the curve's exponent, by image ID.
        measured_ids: Every frame offered to :func:`build_curve`, sorted: the full
            measured set from which the curve was fitted.
    """

    k: float
    k_frames: int
    k_spread: tuple[float, float]
    bins: tuple[CurveBin, ...]
    measured_min_deg: float
    measured_max_deg: float
    runs: tuple[tuple[float, float, int], ...]
    rejected: dict[str, str]
    residuals: dict[str, float]
    measured_ids: tuple[str, ...] = ()

    @property
    def curve_ids(self) -> tuple[str, ...]:
        """The frames used to build the bins' coefficients, sorted, each once."""
        return tuple(sorted({name for item in self.bins for name in item.image_ids}))


def curve_record(curve: Curve) -> dict[str, Any]:
    """The curve as a plain record for the fit output, with the frames used to build it.

    Parameters:
        curve: A curve from :func:`build_curve`.

    Returns:
        The curve's exponent, bins, and runs, with ``curve_ids``, the frames used to build
        the bins, and ``measured_ids``, the full measured set, so that the committed
        coefficients can be rebuilt from the record and the measured frames.
    """
    return {
        'k': curve.k,
        'bins': [asdict(item) for item in curve.bins],
        'runs': [list(run) for run in curve.runs],
        'curve_ids': list(curve.curve_ids),
        'measured_ids': list(curve.measured_ids),
    }


FREE_K_MAX_PHASE_DEG = 120.0
"""The curve's exponent is read from frames below this phase, in degrees."""

FREE_K_MIN_SPAN = 1.0
"""A frame gives an exponent when its pixels span this much of ``ln(mu0 mu)``."""


def _gap_s(a: CurveFrame, b: CurveFrame) -> float:
    """The time between two frames in seconds, infinite when either has no time."""
    if a.time_s is None or b.time_s is None:
        return float('inf')
    return abs(a.time_s - b.time_s)


def _spaced_members(items: Sequence[CurveFrame], min_spacing_s: float) -> list[CurveFrame]:
    """Take up to 5 frames of a bin (:data:`PICKS_PER_BIN`) in rank order, spaced in time.

    Parameters:
        items: The bin's usable frames in rank order.
        min_spacing_s: The time preferred between two taken frames, in seconds.

    Returns:
        The frames taken first, each at least ``min_spacing_s`` from every frame taken
        before it.  Then, while the bin has a vacancy, the frames that were within the
        spacing, farthest in time from the taken frames first.
    """
    taken: list[CurveFrame] = []
    waiting: list[CurveFrame] = []
    for item in items:
        if len(taken) == PICKS_PER_BIN:
            break
        if any(_gap_s(item, t) < min_spacing_s for t in taken):
            waiting.append(item)
        else:
            taken.append(item)
    while waiting and len(taken) < PICKS_PER_BIN:
        best = max(waiting, key=lambda w: min(_gap_s(w, t) for t in taken))
        waiting.remove(best)
        taken.append(best)
    return taken


def _first_listings(frames: Sequence[CurveFrame]) -> list[CurveFrame]:
    """The frames with each image identifier's first listing only."""
    first: dict[str, CurveFrame] = {}
    for item in frames:
        first.setdefault(item.image_id, item)
    return list(first.values())


def _free_exponents(frames: Sequence[CurveFrame], initial_k: float) -> list[float]:
    """The free exponents that enter a curve's exponent, as :func:`build_curve` states."""
    free: list[float] = []
    for item in frames:
        fit = fit_frame(item.pixels, initial_k)
        reason = frame_limit_reason(item.pixels, fit)
        if reason is not None or fit is None:
            continue
        if (
            fit.phase_deg < FREE_K_MAX_PHASE_DEG
            and fit.free_n_pixels >= MIN_FRAME_PIXELS
            and fit.x_span >= FREE_K_MIN_SPAN
            and fit.free_k > 0
        ):
            free.append(fit.free_k)
    return free


def _fits_at(frames: Sequence[CurveFrame], k: float) -> tuple[dict[str, FrameFit], dict[str, str]]:
    """Each frame's fit at the exponent ``k``, and the reason each frame was left out."""
    fits: dict[str, FrameFit] = {}
    rejected: dict[str, str] = {}
    for item in frames:
        fit = fit_frame(item.pixels, k)
        reason = frame_limit_reason(item.pixels, fit)
        if reason is not None or fit is None:
            rejected[item.image_id] = reason or 'few_pixels'
        else:
            fits[item.image_id] = fit
    return fits, rejected


def _bin_members(
    frames: Sequence[CurveFrame], fits: Mapping[str, FrameFit], min_spacing_s: float
) -> dict[int, list[CurveFrame]]:
    """The frames taken by each phase bin, by the measured phase of their fits.

    A bin's frames come in rank order.  Each frame's rank is counted within the bin in
    which it was ranked.  Of frames of equal rank, the one ranked in the lower bin is taken
    first, then the one with the lower identifier, whatever the input order.
    """
    candidates: dict[int, list[CurveFrame]] = defaultdict(list)
    for item in sorted(frames, key=lambda f: (f.rank, f.ranked_bin, f.image_id)):
        if item.image_id not in fits:
            continue
        index = bin_of(fits[item.image_id].phase_deg)
        if index is not None:
            candidates[index].append(item)
    return {index: _spaced_members(items, min_spacing_s) for index, items in candidates.items()}


def build_curve(
    frames: Sequence[CurveFrame],
    *,
    initial_k: float = 0.85,
    min_spacing_s: float = PICK_SPACING_S,
) -> Curve | None:
    """Fit a curve to the measured frames of one planet in one passband.

    The exponent is read first.  Each frame is fitted at ``initial_k``.  A frame that
    meets the frame limits there (see
    :func:`~util.sim_realism.disc_profile.frame_limit_reason`) gives its free exponent
    when its phase is below 120 degrees (:data:`FREE_K_MAX_PHASE_DEG`), its free fit keeps
    at least 1,500 pixels (:data:`~util.sim_realism.disc_profile.MIN_FRAME_PIXELS`), its
    span of ``ln(mu0 mu)`` is at least 1 (:data:`FREE_K_MIN_SPAN`), and its free exponent
    is positive.  The curve's exponent is the median of these free exponents.  Every frame
    is then fitted at that exponent, and a frame that fails the limits there is left out.

    A frame's phase is the mean over the pixels kept by its fit at the curve's exponent,
    and that phase sets its bin.  The first 5 usable frames of a bin
    (:data:`PICKS_PER_BIN`), in rank order, give the bin's coefficient, the median of
    their coefficients.  Frames of equal rank are taken in the order of the bins in which
    they were ranked, then of their identifiers.  A bin's frames are at least
    ``min_spacing_s`` apart in time when enough of them are.  A frame too close to an
    earlier taken frame waits.  The waiting frames fill any vacancies, farthest in time
    from the taken frames first.

    A bin needs 3 frames (:data:`MIN_FRAMES_PER_BIN`), and the curve takes the longest run
    of consecutive bins that have them.  A run whose frames span less than 15 degrees of
    phase (:data:`MIN_RANGE_DEG`) is too narrow to fit a phase dependence, so it is pooled
    into one bin.  The edges of that bin are the smallest and largest phase of its frames,
    rounded outward to 0.1 degree, and widened by 0.1 degree on each side when they
    coincide.

    Parameters:
        frames: The measured frames.  A frame listed again under the same image identifier
            counts once, the first listing.
        initial_k: The exponent at which every frame is first fitted, to find the frames
            that give a free exponent.  The default is 0.85.
        min_spacing_s: The least time, in seconds, between two frames of a bin, kept where
            the bin's frames allow it.  A frame within this time of an earlier taken frame
            waits, and fills a vacancy afterward.  The default is 600 s
            (:data:`PICK_SPACING_S`).

    Returns:
        The curve, or None when no frame or bin qualifies.
    """
    frames = _first_listings(frames)
    free = _free_exponents(frames, initial_k)
    if not free:
        return None
    k = round(float(np.median(free)), 2)
    fits, rejected = _fits_at(frames, k)
    by_bin = _bin_members(frames, fits, min_spacing_s)
    good = sorted(i for i, items in by_bin.items() if len(items) >= MIN_FRAMES_PER_BIN)
    runs: list[list[int]] = []
    for index in good:
        if runs and runs[-1][-1] == index - 1:
            runs[-1].append(index)
        else:
            runs.append([index])
    if not runs:
        return None
    run_ranges = tuple(
        (
            min(fits[f.image_id].phase_deg for i in run for f in by_bin[i]),
            max(fits[f.image_id].phase_deg for i in run for f in by_bin[i]),
            len(run),
        )
        for run in runs
    )
    longest = max(runs, key=len)
    members = [f for i in longest for f in by_bin[i]]
    phases = [fits[f.image_id].phase_deg for f in members]
    groups: list[tuple[float, float, list[CurveFrame]]]
    if max(phases) - min(phases) < MIN_RANGE_DEG:
        low = round(float(np.floor(min(phases) * 10)) / 10, 1)
        high = round(float(np.ceil(max(phases) * 10)) / 10, 1)
        if high <= low:
            low, high = round(low - 0.1, 1), round(high + 0.1, 1)
        groups = [(low, high, members)]
    else:
        groups = [(BIN_EDGES_DEG[i], BIN_EDGES_DEG[i + 1], by_bin[i]) for i in longest]
    bins = tuple(
        CurveBin(
            phase_min_deg=float(low),
            phase_max_deg=float(high),
            coefficient=round(float(np.median([fits[f.image_id].coefficient for f in members])), 3),
            frames=len(members),
            image_ids=tuple(f.image_id for f in members),
            phases_deg=tuple(fits[f.image_id].phase_deg for f in members),
        )
        for low, high, members in groups
    )
    return Curve(
        k=k,
        k_frames=len(free),
        k_spread=(float(np.percentile(free, 16)), float(np.percentile(free, 84))),
        bins=bins,
        measured_min_deg=min(p for p in bins[0].phases_deg),
        measured_max_deg=max(p for p in bins[-1].phases_deg),
        runs=run_ranges,
        rejected=rejected,
        residuals={name: fit.rms for name, fit in fits.items()},
        measured_ids=tuple(sorted(item.image_id for item in frames)),
    )


NO_CURVE_REASONS = {
    'no_frame_measured': 'no frame of the group gave pixels to fit',
    'no_free_exponent': (
        'no frame that met the frame limits at the initial exponent gave a free exponent '
        'that counts toward the curve'
    ),
    'no_bin_of_3_usable_frames': (
        f'no phase bin holds {MIN_FRAMES_PER_BIN} frames that meet the frame limits at the '
        "curve's exponent"
    ),
}
"""Why a group of measured frames does not give a curve, keyed by the code stored by
:func:`group_record`."""


def group_record(
    frames: Sequence[CurveFrame],
    attempted_ids: Iterable[str],
    *,
    initial_k: float = 0.85,
    min_spacing_s: float = PICK_SPACING_S,
) -> dict[str, Any]:
    """The record of one group's measurement: its curve, or why it has no curve.

    Parameters:
        frames: The measured frames that gave pixels, as :func:`build_curve` takes them.
        attempted_ids: Every frame of the group whose measurement was attempted, including
            the frames that did not give pixels.
        initial_k: As for :func:`build_curve`.
        min_spacing_s: As for :func:`build_curve`.

    Returns:
        With a curve, :func:`curve_record` and ``attempted_ids``.  Without one,
        ``attempted_ids``, ``measured_ids`` (the frames that gave pixels), ``no_curve`` (a
        key of :data:`NO_CURVE_REASONS`), ``exponent`` (the median free exponent, at which
        the frames would be fitted, or None when no frame gives one), and ``rejected``
        (each frame that fails the frame limits at that exponent, or at ``initial_k`` when
        no frame gives one, with the reason).  The identifiers are sorted.
    """
    attempted = sorted(set(attempted_ids))
    curve = build_curve(frames, initial_k=initial_k, min_spacing_s=min_spacing_s)
    if curve is not None:
        return curve_record(curve) | {'attempted_ids': attempted}
    unique = _first_listings(frames)
    free = _free_exponents(unique, initial_k)
    exponent = round(float(np.median(free)), 2) if free else None
    _fits, rejected = _fits_at(unique, initial_k if exponent is None else exponent)
    if not unique:
        reason = 'no_frame_measured'
    elif exponent is None:
        reason = 'no_free_exponent'
    else:
        reason = 'no_bin_of_3_usable_frames'
    return {
        'attempted_ids': attempted,
        'measured_ids': sorted(item.image_id for item in unique),
        'no_curve': reason,
        'exponent': exponent,
        'rejected': dict(sorted(rejected.items())),
    }
