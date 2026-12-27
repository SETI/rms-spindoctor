"""Select the frames that measure a giant planet's disc photometry, from the PDS3 tables.

The Minnaert curve of Saturn's row in the albedo table was measured on calibrated frames of
the disc, chosen from the geometry summary tables by the rules below.  This module applies
the same rules to any planet and any mission whose holdings carry a summary table of the
planet, so the curve of Jupiter, Uranus, or Neptune is measured on frames chosen the same
way.  It reads the PDS3 index and summary tables with ``pdstable``.  The measurement of a
picked frame is in ``disc_profile`` and the mission reader.

**Phase bins.**  Bins are 15 degrees wide from 0 to 135 degrees of phase.  Above 135
degrees the first bin runs to 142.5 degrees, and the bins after it are 5 degrees wide up
to 162.5.  A curve takes at most 5 frames in each bin.  A bin needs at least 3 usable
frames, and a curve does not span a bin that has fewer.  A curve therefore ends at the
last frame of its run of bins.  The picks of a bin are at least 10 minutes apart in time
(:data:`PICK_SPACING_S`) where the bin's frames allow it, since a run of frames minutes
apart views one longitude under one lighting.  The picks are taken in turn, and a frame
within that time of one already picked is passed over.  A bin left short is filled with
the frames passed over.  An earlier pick is not reconsidered, so the result can hold a
closer pair than an exhaustive search would.

**Which frames.**  Each frame's summary table gives the disc's resolution at its center,
the range of incidence and emission over the disc in the frame, and the phase at the center.
A frame is one of three classes:

* a *whole-disc* frame, below 135 degrees of phase: the disc, with its radius in pixels
  from the resolution, fits inside 0.92 of the frame, and the table's emission runs from
  below 20 degrees (the disc center) to above 80 (the limb), with a lit pixel at an
  incidence below 75;
* a *part-disc* frame, below 135 degrees: the disc is 150 to 2,500 px in radius, the
  emission range spans at least 45 degrees, and a lit pixel has an incidence below 80;
* a *crescent* frame, from 135 degrees: the limb is in the frame (an emission of 85 or
  more), a lit pixel has an incidence below 75, and the disc is 400 to 4,000 px in radius.
  A frame short of these takes the looser rule of an incidence below 80 and a radius of
  150 px or more.

A bin below 135 degrees takes whole-disc frames when it has 5 or more, and otherwise
whole-disc and part-disc frames together.

A frame also needs a stated exposure, a product the measurement can calibrate, and an
epoch inside the usable window of its mission's SPICE kernels
(``util/cohort_curation/spice_coverage.json``).  A frame short of these is listed with the
reason and is not counted.

**The curve.**  :func:`build_curve` takes the frames measured by a mission's reader (the
pixels of :func:`~util.sim_realism.disc_profile.locate_disc_pixels`) and gives a curve: the
exponent from the frames' free fits, the coefficient of each bin from its first 5 valid
frames, and the longest run of bins that each have at least 3 usable frames.

The mission readers are ``planet_frames_cassini``, ``planet_frames_voyager``,
``planet_frames_galileo``, and ``planet_frames_newhorizons``.  Each reads the frames of
one planet into :class:`PlanetFrame` objects.  ``main`` runs the readers, forms the bins,
and writes the selection, the ranked list of frames to measure, and the table.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
from filecache import FCPath
from pdstable import PdsTable
from util.cohort_curation.pdsmeta import _label_widened_to_formats
from util.sim_realism.disc_profile import (
    MIN_FRAME_PIXELS,
    DiscPixels,
    FrameFit,
    fit_frame,
    frame_limit_reason,
)

__all__ = [
    'BIN_EDGES_DEG',
    'EQUATORIAL_RADIUS_KM',
    'MAX_BACKUPS_PER_BIN',
    'MEASUREMENT_RULE',
    'MIN_FRAMES_PER_BIN',
    'MIN_RANGE_DEG',
    'PICKS_PER_BIN',
    'PICK_SPACING_S',
    'CoverageRow',
    'Curve',
    'CurveBin',
    'CurveFrame',
    'PlanetFrame',
    'build_curve',
    'classify',
    'clock_s',
    'coverage_table',
    'curve_record',
    'epoch_in_windows',
    'measured_range',
    'measured_runs',
    'pick_frames',
    'ranked_frames',
    'read_table',
    'spice_windows',
    'unusable_reason',
]

EQUATORIAL_RADIUS_KM = {
    'SATURN': 60268.0,
    'JUPITER': 71492.0,
    'URANUS': 25559.0,
    'NEPTUNE': 24764.0,
}
"""Each planet's equatorial radius in km, the IAU value, which converts a summary table's
resolution at the disc center into the disc's radius in pixels."""

BIN_EDGES_DEG = (
    0.0,
    15.0,
    30.0,
    45.0,
    60.0,
    75.0,
    90.0,
    105.0,
    120.0,
    135.0,
    142.5,
    147.5,
    152.5,
    157.5,
    162.5,
)
"""The phase bins of Saturn's curve, as edges in degrees."""

PICKS_PER_BIN = 5
"""The most frames a curve takes in one bin."""

PICK_SPACING_S = 600.0
"""The least time, in seconds, between two frames picked in a bin, kept where the bin's
frames allow it.  A sequence of frames taken minutes apart views one longitude of the
planet under one lighting, so the picks of a bin avoid repeating it, as Saturn's picks
did.  Picks are taken in turn, and a frame within this time of one already picked is
passed over.  A bin left short takes the frames passed over."""

MIN_FRAMES_PER_BIN = 3
"""The fewest usable frames a bin needs to belong to a curve."""

MAX_BACKUPS_PER_BIN = 25
"""The most backup frames the ranked list of a bin carries after its picks."""

MEASUREMENT_RULE = (
    'Each bin lists its picks first, then its backups in order of phase (ties by image '
    f'identifier), at most {MAX_BACKUPS_PER_BIN} backups.  Measure a bin from rank 0 in rank '
    'order.  While fewer than 5 measured frames meet the frame limits (a limb fit, the limb '
    "margin, the pixel count, and the fit residual) at the curve's final exponent, measure "
    'one more ranked frame for each frame missing.  Stop when the bin has 5 frames that meet '
    'the limits or its list ends.  The list carries only the bins of '
    f'{MIN_FRAMES_PER_BIN} or more candidate frames.'
)
"""How the frames of the ranked list are measured, written beside it in the selection.

``util/sim_realism/realism_results/planet_curves.json`` holds :func:`curve_record` for
each Voyager group, with the frames attempted, the frames measured, and each curve's frame
identifiers, so the committed coefficients can be rebuilt from the record.
"""

MIN_RANGE_DEG = 15.0
"""The smallest phase range, in degrees, over which a curve's longest run is fitted with a
phase dependence.  A run whose frames span less is pooled into one bin."""

CRESCENT_PHASE_DEG = 135.0

_WHOLE_FRAME_FRACTION = 0.92
_WHOLE_EMISSION_CENTER_DEG = 20.0
_WHOLE_EMISSION_LIMB_DEG = 80.0
_WHOLE_MAX_INCIDENCE_DEG = 75.0
_PART_RADIUS_PX = (150.0, 2500.0)
_PART_EMISSION_SPAN_DEG = 45.0
_PART_MAX_INCIDENCE_DEG = 80.0
_CRESCENT_RADIUS_PX = (400.0, 4000.0)
_CRESCENT_LOOSE_MIN_RADIUS_PX = 150.0
_CRESCENT_LIMB_EMISSION_DEG = 85.0
_CRESCENT_MAX_INCIDENCE_DEG = 75.0
_CRESCENT_LOOSE_MAX_INCIDENCE_DEG = 80.0

_COVERAGE_FILE = Path(__file__).resolve().parents[1] / 'cohort_curation' / 'spice_coverage.json'
_RESULTS_ROOT = Path(__file__).resolve().parent / 'realism_results'


@dataclass(frozen=True)
class PlanetFrame:
    """One frame of a planet's disc, as described by its PDS3 index and summary tables.

    Attributes:
        mission: The SPICE coverage key of the mission (``COISS``, ``VGISS``, ``GOSSI``,
            ``NHLORRI``).
        body: The planet's name in upper case.
        image_id: The frame's identifier.
        volume: The PDS3 volume the frame belongs to.
        camera: The camera, such as ``ISSNA`` or ``VG2 ISSWA``.
        filter_name: The filter or filter pair, such as ``CL1+GRN``, or ``CLEAR``.
        time: The frame's start time in ISO form, empty when the tables give none.
        exposure_s: The exposure in seconds, None when the tables give none.
        phase_deg: The phase angle at the disc center in degrees.
        radius_px: The disc's equatorial radius in pixels at its center's resolution.
        frame_px: The frame's width in pixels.
        min_incidence_deg: The smallest incidence angle on the disc in the frame.
        max_incidence_deg: The largest incidence angle on the disc in the frame.
        min_emission_deg: The smallest emission angle on the disc in the frame.
        max_emission_deg: The largest emission angle on the disc in the frame.
        calibration: How the measurement reads the frame's brightness: ``'iof_product'`` when
            the archive carries a product in I/F, ``'dn_product'`` when the archive carries
            a calibrated product in other units, and ``'raw_only'`` otherwise.
        product: The path of the product loaded by the measurement, below the PDS3
            ``volumes`` directory, or an empty string when the reader does not give one.
    """

    mission: str
    body: str
    image_id: str
    volume: str
    camera: str
    filter_name: str
    time: str
    exposure_s: float | None
    phase_deg: float
    radius_px: float
    frame_px: int
    min_incidence_deg: float
    max_incidence_deg: float
    min_emission_deg: float
    max_emission_deg: float
    calibration: str
    product: str = ''


def read_table(
    label: FCPath | Path, columns: Sequence[str], *, widen_to_formats: bool = False
) -> PdsTable:
    """Read a PDS3 table's chosen columns with ``pdstable``.

    Parameters:
        label: The table's label file.
        columns: The column names to keep.
        widen_to_formats: Widen each column whose ``FORMAT`` is wider than its ``BYTES``
            (the Voyager ISS PDS3 indexes declare ``EXPOSURE_DURATION`` 7 bytes for an
            ``F9.4`` field), through the label reader used by the cohort curation tools.
            A remote label is retrieved to a local file for that reader first.

    Returns:
        The table, with ``column_values`` and ``column_masks``.
    """
    if widen_to_formats:
        local = label.retrieve() if isinstance(label, FCPath) else label
        assert isinstance(local, Path)
        return PdsTable(
            label, label_contents=_label_widened_to_formats(local), columns=list(columns)
        )
    return PdsTable(label, columns=list(columns))


def classify(frame: PlanetFrame) -> str | None:
    """Say which kind of measuring frame a planet frame is, by its summary table.

    Parameters:
        frame: The frame.

    Returns:
        ``'whole'``, ``'part'``, ``'crescent'``, or ``'crescent_loose'`` (a crescent that
        meets only the looser rule), or None when the frame does not fit any of them.  A
        frame that fits two classes below 135 degrees is ``'whole'``.
    """
    if not frame.min_incidence_deg <= frame.max_incidence_deg:
        return None
    if frame.phase_deg >= CRESCENT_PHASE_DEG:
        lit = frame.min_incidence_deg < _CRESCENT_MAX_INCIDENCE_DEG
        if (
            lit
            and frame.max_emission_deg >= _CRESCENT_LIMB_EMISSION_DEG
            and _CRESCENT_RADIUS_PX[0] <= frame.radius_px <= _CRESCENT_RADIUS_PX[1]
        ):
            return 'crescent'
        loose = (
            frame.min_incidence_deg < _CRESCENT_LOOSE_MAX_INCIDENCE_DEG
            and frame.max_emission_deg >= _CRESCENT_LIMB_EMISSION_DEG
            and frame.radius_px >= _CRESCENT_LOOSE_MIN_RADIUS_PX
        )
        return 'crescent_loose' if loose else None
    if (
        2.0 * frame.radius_px < _WHOLE_FRAME_FRACTION * frame.frame_px
        and frame.min_emission_deg < _WHOLE_EMISSION_CENTER_DEG
        and frame.max_emission_deg > _WHOLE_EMISSION_LIMB_DEG
        and frame.min_incidence_deg < _WHOLE_MAX_INCIDENCE_DEG
    ):
        return 'whole'
    if (
        _PART_RADIUS_PX[0] <= frame.radius_px <= _PART_RADIUS_PX[1]
        and frame.max_emission_deg - frame.min_emission_deg >= _PART_EMISSION_SPAN_DEG
        and frame.min_incidence_deg < _PART_MAX_INCIDENCE_DEG
    ):
        return 'part'
    return None


def spice_windows() -> dict[str, list[tuple[datetime, datetime]]]:
    """The usable epochs of each mission's SPICE kernels, from the committed table.

    Returns:
        The windows by mission key.  A mission that has no entry (Galileo SSI) has no window, and
        its frames are not left out for their epoch.
    """
    raw = json.loads(_COVERAGE_FILE.read_text())['windows']
    return {
        mission: [(datetime.fromisoformat(a), datetime.fromisoformat(b)) for a, b in spans]
        for mission, spans in raw.items()
    }


def epoch_in_windows(
    mission: str, time: str, windows: Mapping[str, Sequence[tuple[datetime, datetime]]]
) -> bool:
    """Whether a frame's start time lies inside its mission's usable SPICE windows.

    Parameters:
        mission: The mission key of the frame.
        time: The frame's ISO start time, which may end in ``Z``.
        windows: The windows from :func:`spice_windows`.

    Returns:
        True when the mission has no windows, or when the time lies inside one.  False when
        the frame has no time and the mission has windows.
    """
    spans = windows.get(mission)
    if spans is None:
        return True
    if not time:
        return False
    day = datetime.fromisoformat(time.rstrip('Z')).date()
    return any(a.date() <= day <= b.date() for a, b in spans)


def unusable_reason(
    frame: PlanetFrame, windows: Mapping[str, Sequence[tuple[datetime, datetime]]]
) -> str | None:
    """Say why a frame cannot be measured, or None when it can.

    Parameters:
        frame: The frame.
        windows: The SPICE windows from :func:`spice_windows`.

    Returns:
        ``'spice'`` when the epoch lies outside the kernels' usable window,
        ``'no_exposure'`` when the tables give a missing or non-positive exposure,
        ``'raw_only'`` when the archive has no product the measurement can calibrate,
        ``'geometry'`` when the summary table does not match any of the frame classes, or
        None.
    """
    if not epoch_in_windows(frame.mission, frame.time, windows):
        return 'spice'
    if frame.exposure_s is None or not frame.exposure_s > 0.0:
        return 'no_exposure'
    if frame.calibration == 'raw_only':
        return 'raw_only'
    if classify(frame) is None:
        return 'geometry'
    return None


def _bin_of(phase: float) -> int | None:
    for index, (low, high) in enumerate(pairwise(BIN_EDGES_DEG)):
        if low <= phase < high:
            return index
    return None


def clock_s(frame: PlanetFrame) -> float | None:
    """The frame's start time in seconds, None when the tables give none or an unreadable one.

    The tables give UTC, so a time without an offset is read as UTC and not as local time.
    """
    try:
        moment = datetime.fromisoformat(frame.time.rstrip('Z'))
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return moment.timestamp()


def _spread(
    items: Sequence[PlanetFrame], count: int, min_spacing_s: float = 0.0
) -> list[PlanetFrame]:
    """Pick ``count`` frames evenly spaced along phase, ``min_spacing_s`` apart in time if able.

    A frame whose time lies within the spacing of one already picked gives way to the next
    frame in phase order.  When no later frame is far enough in time, the unpicked frame
    farthest in time from the picks takes its place.  A frame without a readable time has no
    spacing to keep.
    """
    ordered = sorted(items, key=lambda f: (f.phase_deg, f.image_id))
    if len(ordered) <= count:
        return ordered
    positions = sorted(set(np.linspace(0, len(ordered) - 1, count).round().astype(int).tolist()))
    if min_spacing_s <= 0.0:
        return [ordered[i] for i in positions]
    clock = [clock_s(f) for f in ordered]

    def gap(a: int, b: int) -> float:
        ta, tb = clock[a], clock[b]
        return float('inf') if ta is None or tb is None else abs(ta - tb)

    chosen: list[int] = []
    for start in positions:
        index = start
        while index < len(ordered) and (
            index in chosen or any(gap(index, c) < min_spacing_s for c in chosen)
        ):
            index += 1
        if index < len(ordered):
            chosen.append(index)
        else:
            unused = [i for i in range(len(ordered)) if i not in chosen]
            chosen.append(max(unused, key=lambda i: min(gap(i, c) for c in chosen)))
    return [ordered[i] for i in sorted(chosen)]


def pick_frames(
    frames: Iterable[PlanetFrame], *, min_spacing_s: float = PICK_SPACING_S
) -> dict[int, tuple[list[PlanetFrame], list[PlanetFrame]]]:
    """Form the bins of a set of frames, one camera and filter, and pick each bin's frames.

    Parameters:
        frames: Frames that passed :func:`unusable_reason`, of one camera and filter.
        min_spacing_s: The least time, in seconds, between two frames picked in a bin,
            kept where the bin's frames allow it.

    Returns:
        By bin index (into :data:`BIN_EDGES_DEG`): the frames picked, at most 5, spread
        over the bin's phase and ``min_spacing_s`` apart in time where the bin allows it
        (see :func:`_spread`), and every frame admitted by the bin's class rule.  The
        class rule of a bin below 135 degrees admits its whole-disc frames when it has 5
        or more, and otherwise whole-disc and part-disc frames.  The class rule of a bin
        from 135 degrees admits crescent frames, and loose crescent frames when it has
        fewer than 5.  A bin without a usable frame is left out.
    """
    by_bin: dict[int, list[PlanetFrame]] = defaultdict(list)
    for frame in frames:
        index = _bin_of(frame.phase_deg)
        if index is not None:
            by_bin[index].append(frame)
    out: dict[int, tuple[list[PlanetFrame], list[PlanetFrame]]] = {}
    for index, items in sorted(by_bin.items()):
        kinds = {id(f): classify(f) for f in items}
        if BIN_EDGES_DEG[index] >= CRESCENT_PHASE_DEG:
            rule = [f for f in items if kinds[id(f)] == 'crescent']
            if len(rule) < PICKS_PER_BIN:
                rule = [f for f in items if kinds[id(f)] in ('crescent', 'crescent_loose')]
        else:
            whole = [f for f in items if kinds[id(f)] == 'whole']
            rule = whole
            if len(whole) < PICKS_PER_BIN:
                rule = [f for f in items if kinds[id(f)] in ('whole', 'part')]
        if rule:
            out[index] = (_spread(rule, PICKS_PER_BIN, min_spacing_s), rule)
    return out


def ranked_frames(
    picks: Mapping[int, tuple[list[PlanetFrame], list[PlanetFrame]]],
) -> list[dict[str, Any]]:
    """The measurement list of a group: each bin's picks, then its backups, in rank order.

    Parameters:
        picks: The result of :func:`pick_frames`.

    Returns:
        One row for each listed frame, in bin order and then rank order: the frame's fields
        with its ``bin``, its ``rank``, and ``primary``, True for a pick.  A bin whose
        candidates number fewer than :data:`MIN_FRAMES_PER_BIN` is left out, and a bin lists
        at most :data:`MAX_BACKUPS_PER_BIN` backups.
    """
    rows: list[dict[str, Any]] = []
    for index, (chosen, rule) in sorted(picks.items()):
        if len(rule) < MIN_FRAMES_PER_BIN:
            continue
        picked = {f.image_id for f in chosen}
        backups = sorted(
            (f for f in rule if f.image_id not in picked), key=lambda f: (f.phase_deg, f.image_id)
        )[:MAX_BACKUPS_PER_BIN]
        for rank, frame in enumerate([*chosen, *backups]):
            rows.append(
                {**asdict(frame), 'bin': index, 'rank': rank, 'primary': rank < len(chosen)}
            )
    return rows


def measured_runs(
    picks: Mapping[int, tuple[list[PlanetFrame], list[PlanetFrame]]],
) -> list[tuple[float, float, int]]:
    """The phase ranges a curve could carry, one for each run of bins with enough frames.

    A curve does not span a bin with fewer than :data:`MIN_FRAMES_PER_BIN` frames to pick
    from, so a gap of one bin or more ends a run.

    Parameters:
        picks: The result of :func:`pick_frames`.

    Returns:
        For each run of consecutive bins that all have enough frames, in phase order: the
        smallest and the largest phase of the frames picked in it, and its number of bins.
    """
    good = sorted(i for i, (chosen, _rule) in picks.items() if len(chosen) >= MIN_FRAMES_PER_BIN)
    runs: list[list[int]] = []
    for index in good:
        if runs and runs[-1][-1] == index - 1:
            runs[-1].append(index)
        else:
            runs.append([index])
    out = []
    for run in runs:
        phases = [f.phase_deg for i in run for f in picks[i][0]]
        out.append((min(phases), max(phases), len(run)))
    return out


def measured_range(
    picks: Mapping[int, tuple[list[PlanetFrame], list[PlanetFrame]]],
) -> tuple[float, float, int] | None:
    """The phase range a curve would carry: that of the longest run of bins with enough frames.

    Parameters:
        picks: The result of :func:`pick_frames`.

    Returns:
        The smallest phase, the largest phase, and the number of bins of the longest run, the
        lowest in phase when two are as long, or None when no bin has enough frames.
    """
    runs = measured_runs(picks)
    if not runs:
        return None
    return max(runs, key=lambda run: run[2])


@dataclass(frozen=True)
class CoverageRow:
    """What one planet, mission, camera, and filter offers a curve.

    Attributes:
        body: The planet.
        mission: The mission key.
        camera: The camera.
        filter_name: The filter.
        frames: How many of the group's frames pass :func:`unusable_reason`.
        phase_min_deg: The smallest phase of those frames, None when no frame passes.
        phase_max_deg: The largest phase of those frames, None when no frame passes.
        bins_with_frames: The bins that have a usable frame, as ``index: count`` of the
            frames admitted by the bin's class rule (see :func:`pick_frames`).
        bins_enough: How many bins hold at least :data:`MIN_FRAMES_PER_BIN` frames.
        range_deg: The measured range the curve would carry, from :func:`measured_range`.
        run_bins: The bins in the run that gives that range.
        thin: Whether the group is too thin to fit a phase dependence: its longest run
            spans less than :data:`MIN_RANGE_DEG` of phase, or it has fewer than 5 frames
            picked.  :func:`build_curve` pools such a run into one bin.
        geometry_ok: How many frames of the group pass the geometry and exposure rules, whatever
            their calibration or epoch.
        runs: Every run of bins with enough frames, as the smallest phase, the largest phase,
            and the number of bins.
        left_out: The count of frames left out, by reason.
    """

    body: str
    mission: str
    camera: str
    filter_name: str
    frames: int
    phase_min_deg: float | None
    phase_max_deg: float | None
    bins_with_frames: dict[int, int]
    bins_enough: int
    range_deg: tuple[float, float] | None
    run_bins: int
    thin: bool
    geometry_ok: int
    runs: list[tuple[float, float, int]]
    left_out: dict[str, int]


def coverage_table(
    frames: Iterable[PlanetFrame],
    windows: Mapping[str, Sequence[tuple[datetime, datetime]]] | None = None,
    *,
    merge_cameras: bool = False,
) -> tuple[
    list[CoverageRow],
    dict[tuple[str, str, str, str], list[PlanetFrame]],
    dict[tuple[str, str, str, str], list[dict[str, Any]]],
]:
    """Group frames by planet, mission, camera, and filter and measure each group's coverage.

    Parameters:
        frames: All the frames read for the planets.  A frame listed again under the same
            mission and image identifier is counted once, the first listing.
        windows: The SPICE windows, read from the committed table when None.
        merge_cameras: Whether the groups ignore the camera, so that one filter's frames of every
            camera of a mission form one group, as Saturn's curves are measured on frames of
            both cameras.

    Returns:
        The rows, sorted; the picked frames of each group by the group's key
        ``(body, mission, camera, filter)``, in phase order; and each group's ranked
        measurement list from :func:`ranked_frames`.
    """
    spans = spice_windows() if windows is None else windows
    groups: dict[tuple[str, str, str, str], list[PlanetFrame]] = defaultdict(list)
    seen: set[tuple[str, str]] = set()
    for frame in frames:
        if (frame.mission, frame.image_id) in seen:
            continue
        seen.add((frame.mission, frame.image_id))
        camera = 'all' if merge_cameras else frame.camera
        groups[(frame.body, frame.mission, camera, frame.filter_name)].append(frame)
    rows: list[CoverageRow] = []
    selected: dict[tuple[str, str, str, str], list[PlanetFrame]] = {}
    ranked: dict[tuple[str, str, str, str], list[dict[str, Any]]] = {}
    for key, items in sorted(groups.items()):
        left_out: dict[str, int] = defaultdict(int)
        geometry_ok = 0
        usable: list[PlanetFrame] = []
        for frame in items:
            reason = unusable_reason(frame, spans)
            if (
                frame.exposure_s is not None
                and frame.exposure_s > 0.0
                and classify(frame) is not None
            ):
                geometry_ok += 1
            if reason is None:
                usable.append(frame)
            else:
                left_out[reason] += 1
        picks = pick_frames(usable)
        counts = {i: len(rule) for i, (_chosen, rule) in picks.items()}
        found = measured_range(picks)
        enough = sum(1 for chosen, _ in picks.values() if len(chosen) >= MIN_FRAMES_PER_BIN)
        run = 0 if found is None else found[2]
        chosen_frames = sorted(
            (f for chosen, _ in picks.values() for f in chosen), key=lambda f: f.phase_deg
        )
        selected[key] = chosen_frames
        ranked[key] = ranked_frames(picks)
        phases = [f.phase_deg for f in usable]
        rows.append(
            CoverageRow(
                body=key[0],
                mission=key[1],
                camera=key[2],
                filter_name=key[3],
                frames=len(usable),
                phase_min_deg=min(phases) if phases else None,
                phase_max_deg=max(phases) if phases else None,
                bins_with_frames=counts,
                bins_enough=enough,
                range_deg=None if found is None else (found[0], found[1]),
                run_bins=run,
                thin=found is None
                or found[1] - found[0] < MIN_RANGE_DEG
                or len(chosen_frames) < PICKS_PER_BIN,
                geometry_ok=geometry_ok,
                runs=measured_runs(picks),
                left_out=dict(left_out),
            )
        )
    return rows, selected, ranked


@dataclass(frozen=True)
class CurveFrame:
    """One measured frame offered to a curve.

    Attributes:
        image_id: The frame's identifier.
        rank: The frame's order in its bin's picks: the frames picked first, then the
            backups in phase order.
        pixels: The frame's selected pixels, from ``locate_disc_pixels`` in
            :mod:`util.sim_realism.disc_profile`.
        time_s: The frame's start time in seconds (:func:`clock_s`), None when unknown, for
            the spacing of the frames of a final bin.
    """

    image_id: str
    rank: int
    pixels: DiscPixels
    time_s: float | None = None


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
        k: The exponent, the median free exponent of the frames below
            :data:`FREE_K_MAX_PHASE_DEG` with a span of ``ln(mu0 mu)`` of
            :data:`FREE_K_MIN_SPAN` or more, a positive exponent, and at least
            :data:`~util.sim_realism.disc_profile.MIN_FRAME_PIXELS` pixels kept by the free
            fit, to 2 decimals.
        k_frames: How many frames gave the exponent.
        k_spread: The 16th and 84th percentiles of those frames' exponents.
        bins: The bins of the longest run.
        measured_min_deg: The smallest phase of the first bin's frames.
        measured_max_deg: The largest phase of the last bin's frames.
        runs: Every run of bins with enough frames, as the smallest phase, the largest
            phase, and the number of bins.
        rejected: Each frame left out of the fits, with the reason.
        residuals: The frames' rms in ln I/F at the curve's exponent, by image ID.
        measured_ids: Every frame offered to :func:`build_curve`, sorted, the full measured
            set the curve was fitted from.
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
    """Take up to :data:`PICKS_PER_BIN` frames of a bin, in rank order, spaced in time.

    Parameters:
        items: The bin's valid frames in rank order.
        min_spacing_s: The time preferred between two taken frames, in seconds.

    Returns:
        The frames taken first, each at least ``min_spacing_s`` from every frame taken
        before it, and then, while the bin has a vacancy, the frames that were within the
        spacing, the one farthest in time from the taken frames first.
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
    when its phase is below :data:`FREE_K_MAX_PHASE_DEG`, its free fit keeps at least
    :data:`~util.sim_realism.disc_profile.MIN_FRAME_PIXELS` pixels, its span of
    ``ln(mu0 mu)`` is at least :data:`FREE_K_MIN_SPAN`, and its free exponent is
    positive.  The curve's exponent is the median of these free exponents.  Every frame is
    then fitted at that exponent, and a frame that fails the limits there is left out.

    A frame's phase is the mean over the pixels kept by its fit at the curve's exponent,
    and that phase sets its bin.  The first :data:`PICKS_PER_BIN` valid frames of a bin,
    in rank order, give the bin's coefficient, the median of their coefficients.  A bin's
    frames are at least ``min_spacing_s`` apart in time when enough of them are.  A frame
    too close to one already taken waits, and then fills a vacancy, the waiting frame
    farthest in time from the taken frames first.

    A bin needs :data:`MIN_FRAMES_PER_BIN` frames, and the curve takes the longest run of
    consecutive bins that have them.  The frames of a run that spans less than
    :data:`MIN_RANGE_DEG` of phase do not fit a phase dependence, so the run is pooled
    into one bin.  The edges of that bin are the smallest and largest phase of its frames,
    rounded outward to 0.1 degree, and widened by 0.1 degree on each side when they
    coincide.

    Parameters:
        frames: The measured frames.  A frame listed again under one image identifier counts
            once, the first listing.
        initial_k: The exponent at which every frame is first fitted, to find the frames
            that give a free exponent.  The default is 0.85.
        min_spacing_s: The least time, in seconds, between two frames of a bin, kept where
            the bin's frames allow it.  A frame within this time of one already taken
            waits, and fills a vacancy afterward.

    Returns:
        The curve, or None when no frame or bin qualifies.
    """
    rejected: dict[str, str] = {}
    free: list[float] = []
    first: dict[str, CurveFrame] = {}
    for item in frames:
        first.setdefault(item.image_id, item)
    frames = list(first.values())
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
    if not free:
        return None
    k = round(float(np.median(free)), 2)
    fits: dict[str, FrameFit] = {}
    for item in frames:
        fit = fit_frame(item.pixels, k)
        reason = frame_limit_reason(item.pixels, fit)
        if reason is not None or fit is None:
            rejected[item.image_id] = reason or 'few_pixels'
        else:
            fits[item.image_id] = fit
    candidates: dict[int, list[CurveFrame]] = defaultdict(list)
    for item in sorted(frames, key=lambda f: f.rank):
        if item.image_id not in fits:
            continue
        index = _bin_of(fits[item.image_id].phase_deg)
        if index is not None:
            candidates[index].append(item)
    by_bin = {index: _spaced_members(items, min_spacing_s) for index, items in candidates.items()}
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


def _readers() -> dict[str, Callable[[Path, str], list[PlanetFrame]]]:
    """The mission readers by mission key, imported when first needed."""
    from util.sim_realism.planet_frames_cassini import read_cassini_frames
    from util.sim_realism.planet_frames_galileo import read_galileo_frames
    from util.sim_realism.planet_frames_newhorizons import read_lorri_frames
    from util.sim_realism.planet_frames_voyager import read_voyager_frames

    return {
        'COISS': read_cassini_frames,
        'VGISS': read_voyager_frames,
        'GOSSI': read_galileo_frames,
        'NHLORRI': read_lorri_frames,
    }


# The missions that observed each planet in the holdings' summary tables.
MISSIONS_BY_BODY = {
    'JUPITER': ('GOSSI', 'VGISS', 'NHLORRI', 'COISS'),
    'URANUS': ('VGISS',),
    'NEPTUNE': ('VGISS',),
}


def main(argv: Sequence[str] | None = None) -> int:
    """Read the planets' tables, pick the frames, and write the selection, ranked list, and table.

    Parameters:
        argv: The command-line arguments, ``sys.argv[1:]`` when None.

    Returns:
        Zero.
    """
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('metadata_root', type=Path, help='The PDS3 holdings metadata directory.')
    parser.add_argument(
        '--body',
        action='append',
        choices=sorted(MISSIONS_BY_BODY),
        help='A planet to read; repeat the option for more.  Every planet when left out.',
    )
    parser.add_argument(
        '--merge-cameras',
        action='store_true',
        help="Group a filter's frames of every camera of a mission together.",
    )
    parser.add_argument(
        '--out',
        type=Path,
        default=_RESULTS_ROOT / 'planet_frames.json',
        help='The JSON file written with the selection, the ranked list, and the table.',
    )
    args = parser.parse_args(argv)
    readers = _readers()
    frames: list[PlanetFrame] = []
    for body in args.body or sorted(MISSIONS_BY_BODY):
        for mission in MISSIONS_BY_BODY[body]:
            found = readers[mission](args.metadata_root, body)
            print(f'{body} {mission}: {len(found)} candidate frames', file=sys.stderr)
            frames.extend(found)
    rows, selected, ranked = coverage_table(frames, merge_cameras=args.merge_cameras)
    payload: dict[str, Any] = {
        'coverage': [asdict(row) for row in rows],
        'frames': {'|'.join(key): [asdict(f) for f in items] for key, items in selected.items()},
        'measurement_rule': MEASUREMENT_RULE,
        'ranked': {'|'.join(key): items for key, items in ranked.items()},
    }
    args.out.write_text(json.dumps(payload, indent=1, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
