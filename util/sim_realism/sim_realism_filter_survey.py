"""Measure limb darkening and band contrast in each camera filter on calibrated frames.

The photometric-law study (:mod:`util.sim_realism.sim_realism_laws`) fits Minnaert's
exponent to each resolved moon in the image library's calibrated frames.  The library
holds too few frames of most filters to split the fits by filter, and no frame of Saturn
or Jupiter.  This survey adds calibrated frames from the PDS3 holdings and measures two
quantities in every filter of the simulator's catalog:

* the exponent of each resolved moon's disc, split by filter
  (:func:`~util.sim_realism.filter_photometry.fit_filter_offsets`); and
* the amplitude of the latitude bands on Saturn and Jupiter, defined as the simulator's
  ``disc_texture.band_amplitude`` is
  (:func:`~util.sim_realism.filter_photometry.fit_band_contrast`).

**Selecting frames.**  ``select`` reads each volume's moon, Saturn, and Jupiter summary
tables and index.  A moon frame shows one of the six mid-sized moons at least 100 px
across at a phase angle of 10 to 140 degrees.  A planet frame shows the disc between 150
and 600 px in radius at a phase angle under 80 degrees, and covers the incidence range of a lit
disc: the summary table's smallest incidence in the frame is at most 20 degrees and its
largest at least 70.  A frame of a part of the disc, such as a patch near the terminator,
lacks the sub-solar region where the surface is brightest, and a scene's exposure that
follows such frames saturates the whole disc.  Only full-frame products of a
filter the simulator catalogs are kept.  Each camera and filter keeps at most 6 moon
frames, spread over the moons and the phase angles.  Each camera, filter, and planet keeps
at most 6 planet frames, at the times nearest to evenly spaced times over the mission.  The
frames of the image library's cohort that the law study measures are added to the moon
frames.  A cohort frame that was also selected as a planet frame is not a second job.
Its verified pointing goes onto the planet entry.  The list is written to
``filter_photometry_frames.json``.

**Pointing.**  A frame outside the library lacks verified pointing.  The kernels' pointing is
off by tens of pixels.  :func:`~util.sim_realism.filter_photometry.locate_offset`
correlates the frame with a model of the moon the selection chose, or of the planet, and the
frame is measured at that offset.  A cohort frame's model is of its largest moon in the
frame.  The model covers the sky around the frame as far as the
search reaches.  The cohort frames carry verified offsets.  The record gives how far the
correlation lands from each.

**Measuring.**  A moon frame goes through the law study's disc selection and fit
(:func:`~util.sim_realism.sim_realism_laws_discs.collect_real_discs`), with the same
clearance from the limb and the terminator, the same hidden-pixel rules, and the same
clipping test.  A planet frame is fitted over its lit pixels at least 0.25 in both
cosines, clear of the limb, with the pixels the main rings cover or shadow left out.

``measure`` writes the record, ``filter_photometry.json``.  It runs three worker
processes, and each worker measures one frame and exits, so that a worker's memory
cannot grow from frame to frame.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import traceback
from collections import defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import scipy.ndimage
from filecache import FCPath
from pdstable import PdsTable
from util.sim_realism.disc_profile import DISC_CLEARANCE_PX, select_disc_pixels
from util.sim_realism.filter_photometry import (
    BAND_WAVENUMBER_GRID,
    BOOTSTRAP_SAMPLES,
    MIN_BODIES_PER_FILTER,
    MIN_FRAMES_PER_FILTER,
    BandRow,
    DiscRow,
    edge_image,
    fit_band_contrast,
    fit_filter_offsets,
    locate_offset,
    summarize_by_filter,
)
from util.sim_realism.sim_realism_body import offset_backplane
from util.sim_realism.sim_realism_frames_cassini import cassini_frame_settings
from util.sim_realism.sim_realism_laws import LawStudyInputs, StudyFrame
from util.sim_realism.sim_realism_laws_discs import bodies_in_view, collect_real_discs
from util.sim_realism.sim_realism_report import code_provenance

from spindoctor.config import DEFAULT_CONFIG
from spindoctor.obs import ObsCassiniISS
from spindoctor.sim.instruments.resolvers import cataloged_filters

__all__ = [
    'FAILURES_NAME',
    'FRAMES_NAME',
    'RECORD_NAME',
    'build_record',
    'measure_frame',
    'merge_cohort',
    'select_frames',
]

_RESULTS_ROOT = Path(__file__).resolve().parent / 'realism_results'
FRAMES_NAME = 'filter_photometry_frames.json'
"""The selected frames' file, in the realism results directory."""

RECORD_NAME = 'filter_photometry.json'
"""The measurement's record, in the realism results directory."""

FAILURES_NAME = 'filter_photometry_failures.json'
"""The frames' diagnostics when every frame fails, in the realism results directory."""

REFERENCE_FILTER = 'CL1+CL2'

# The sim instrument each Cassini camera is matched against, and the index's name for it.
_INSTRUMENT = {'ISSNA': 'coiss_calib_nac', 'ISSWA': 'coiss_calib_wac'}

# The equatorial radius in km of each moon the selection looks for.
_MOON_RADIUS_KM = {
    'MIMAS': 198.2,
    'ENCELADUS': 252.1,
    'TETHYS': 531.0,
    'DIONE': 561.4,
    'RHEA': 763.8,
    'IAPETUS': 734.5,
}
_PLANET_RADIUS_KM = {'SATURN': 60268.0, 'JUPITER': 71492.0}

_MOON_MIN_DIAMETER_PX = 100.0
_MOON_PHASE_RANGE_DEG = (10.0, 140.0)
_PLANET_RADIUS_RANGE_PX = (150.0, 600.0)
_PLANET_MAX_PHASE_DEG = 80.0
# A planet frame's summary table must give an incidence range that covers a lit disc: its
# smallest incidence at most the first value and its largest at least the second, in degrees.
_PLANET_LOWEST_INCIDENCE_DEG = 20.0
_PLANET_HIGHEST_INCIDENCE_DEG = 70.0
_MOON_FRAMES_PER_FILTER = 6
_PLANET_FRAMES_PER_FILTER = 6

# The pointing search reaches this far, in pixels.  A frame whose correlation peak lies below
# this value is left without pointing.
_MAX_SHIFT_PX = 150.0
_MIN_PEAK = 0.5

# A planet frame's counted pixels have both cosines at least this, clear of the limb by
# this many pixels, and must span this many degrees of latitude.
_PLANET_MIN_COSINE = 0.25
_PLANET_CLEARANCE_PX = 6.0
_MIN_LATITUDE_SPAN_DEG = 40.0
_MIN_PLANET_PIXELS = 20_000

# The summary table's columns the selection reads.
_SUMMARY_COLUMNS = [
    'FILE_SPECIFICATION_NAME',
    'TARGET_NAME',
    'CENTER_RESOLUTION',
    'CENTER_PHASE_ANGLE',
    'MINIMUM_INCIDENCE_ANGLE',
    'MAXIMUM_INCIDENCE_ANGLE',
]

_VOLUMES = [('COISS_1xxx', n) for n in range(1001, 1010)] + [
    ('COISS_2xxx', n) for n in range(2001, 2117)
]

_FILTER_PATTERN = re.compile(r'"(\w{2,5})\s*","(\w{2,5})\s*".*?"(ISS[NW]A)\s*","(\w+)\s*"')


def _frame_id(spec: str) -> str:
    """The image ID in a table's file specification."""
    name = spec.strip().strip('"').strip().split('/')[-1]
    return name.replace('.LBL', '').replace('.IMG', '').strip()


def _summary_candidates(directory: FCPath, volume: str) -> dict[str, dict[str, Any]]:
    """The frames of one volume whose summary tables say they suit the survey.

    Parameters:
        directory: The volume's directory in the PDS3 ``metadata`` tree.
        volume: The volume's name.

    Returns:
        The frames by image ID, each with its target, size in pixels, phase, and kind.  A
        planet frame is kept only when its incidence range covers a lit disc.
    """
    found: dict[str, dict[str, Any]] = {}
    for kind in ('moon', 'saturn', 'jupiter'):
        label = directory / f'{volume}_{kind}_summary.lbl'
        if not label.exists():
            continue
        table = PdsTable(label, columns=_SUMMARY_COLUMNS)
        values = table.column_values
        masks = table.column_masks
        for row, spec in enumerate(values['FILE_SPECIFICATION_NAME']):
            target = str(values['TARGET_NAME'][row])
            resolution = float(values['CENTER_RESOLUTION'][row])
            phase = float(values['CENTER_PHASE_ANGLE'][row])
            if masks['CENTER_RESOLUTION'][row] or resolution <= 0.0:
                continue
            if kind == 'moon' and target in _MOON_RADIUS_KM:
                size = 2.0 * _MOON_RADIUS_KM[target] / resolution
                ok = (
                    size >= _MOON_MIN_DIAMETER_PX
                    and _MOON_PHASE_RANGE_DEG[0] <= phase < _MOON_PHASE_RANGE_DEG[1]
                )
            elif kind != 'moon' and target == kind.upper():
                size = _PLANET_RADIUS_KM[target] / resolution
                ok = (
                    _PLANET_RADIUS_RANGE_PX[0] <= size <= _PLANET_RADIUS_RANGE_PX[1]
                    and phase < _PLANET_MAX_PHASE_DEG
                    and not masks['MINIMUM_INCIDENCE_ANGLE'][row]
                    and not masks['MAXIMUM_INCIDENCE_ANGLE'][row]
                    and values['MINIMUM_INCIDENCE_ANGLE'][row] <= _PLANET_LOWEST_INCIDENCE_DEG
                    and values['MAXIMUM_INCIDENCE_ANGLE'][row] >= _PLANET_HIGHEST_INCIDENCE_DEG
                )
            else:
                continue
            if ok:
                found[_frame_id(str(spec))] = {
                    'target': target,
                    'size_px': round(size, 1),
                    'phase_deg': phase,
                    'kind': 'moon' if kind == 'moon' else 'planet',
                }
    return found


def _spread(items: Sequence[Mapping[str, Any]], count: int) -> list[Mapping[str, Any]]:
    """Pick ``count`` items evenly spaced along the sequence."""
    if len(items) <= count:
        return list(items)
    positions = np.linspace(0, len(items) - 1, count).round().astype(int)
    return [items[int(i)] for i in positions]


def _clock(image_id: str) -> float:
    """The spacecraft clock count in a Cassini image ID, such as ``N1459552012_1``."""
    return float(image_id[1:].split('_')[0])


def _spread_in_time(items: Sequence[Mapping[str, Any]], count: int) -> list[Mapping[str, Any]]:
    """Pick ``count`` items nearest to times evenly spaced from the first to the last.

    The time of a frame is the spacecraft clock count in its image ID.  Each target time
    takes the nearest frame not yet picked.  A long stretch with few frames is as
    represented as a dense one.
    """
    if len(items) <= count:
        return list(items)
    times = [_clock(item['image_id']) for item in items]
    free = list(range(len(items)))
    picked = []
    for target in np.linspace(min(times), max(times), count):
        best = min(free, key=lambda i: (abs(times[i] - target), items[i]['image_id']))
        free.remove(best)
        picked.append(best)
    return [items[i] for i in sorted(picked)]


def _spread_phase(
    by_body: Mapping[str, list[dict[str, Any]]], quota: Mapping[str, int]
) -> list[dict[str, Any]]:
    """Pick each body's frames, spreading phase over the bodies' combined picks.

    A body with several slots spreads them along its own phases.  A body with one slot takes
    the frame whose phase lies farthest from every phase picked so far, starting from the
    smallest phase when the list is empty.
    """
    picked: list[dict[str, Any]] = []
    for body in sorted(by_body):
        if quota[body] > 1:
            picked.extend(dict(x) for x in _spread(by_body[body], quota[body]))
    for body in sorted(by_body):
        if quota[body] != 1:
            continue
        if picked:
            choice = max(
                by_body[body],
                key=lambda x: min(abs(x['phase_deg'] - p['phase_deg']) for p in picked),
            )
        else:
            choice = by_body[body][0]
        picked.append(dict(choice))
    return sorted(picked, key=lambda x: (x['target'], x['phase_deg'], x['image_id']))


def _pick_moons(items: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    """Pick moon frames of one filter, taking the moons in turn and spreading phase.

    A moon with fewer frames than its turn's share gives them all.  The slots it leaves
    go to the moons with frames left, until ``count`` frames are picked or none are
    left.  A moon with one slot takes the frame that adds the most phase coverage.
    """
    by_body: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in sorted(items, key=lambda x: x['phase_deg']):
        by_body[item['target']].append(item)
    quota = dict.fromkeys(by_body, 0)
    remaining = count
    while remaining > 0:
        open_bodies = [b for b in sorted(by_body) if quota[b] < len(by_body[b])]
        if not open_bodies:
            break
        share, extra = divmod(remaining, len(open_bodies))
        for index, body in enumerate(open_bodies):
            take = min(share + (1 if index < extra else 0), len(by_body[body]) - quota[body])
            quota[body] += take
            remaining -= take
    return _spread_phase(by_body, quota)


def select_frames(metadata_root: str | Path | FCPath) -> dict[str, list[dict[str, Any]]]:
    """Select the survey's frames from the holdings' summary tables and indexes.

    Parameters:
        metadata_root: The PDS3 ``metadata`` directory.

    Returns:
        The frames, in ``'moons'`` and ``'planets'``.  Each is a mapping of the image ID,
        volume, product path, camera, filter, target, size, and phase.
    """
    root = FCPath(metadata_root)
    candidates: list[dict[str, Any]] = []
    for group, number in _VOLUMES:
        volume = f'COISS_{number}'
        directory = root / group / volume
        if not directory.exists():
            continue
        found = _summary_candidates(directory, volume)
        if not found:
            continue
        with (directory / f'{volume}_index.tab').open('r') as stream:
            for line in stream:
                match = _FILTER_PATTERN.search(line)
                cells = line.split(',', 10)
                if match is None or _frame_id(cells[1]) not in found:
                    continue
                if match.group(4) != 'FULL':
                    continue
                camera = match.group(3)
                filter_name = f'{match.group(1)}+{match.group(2)}'
                if filter_name not in cataloged_filters(_INSTRUMENT[camera]):
                    continue
                candidates.append(
                    {
                        'image_id': _frame_id(cells[1]),
                        'volume': volume,
                        'group': group,
                        'spec': cells[1].strip().strip('"').strip(),
                        'camera': camera,
                        'filter': filter_name,
                        **found[_frame_id(cells[1])],
                    }
                )
    out: dict[str, list[dict[str, Any]]] = {'moons': [], 'planets': []}
    cells_by: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for item in candidates:
        key = 'moons' if item['kind'] == 'moon' else 'planets'
        cells_by[
            (
                key,
                item['camera'],
                item['filter'] + '|' + (item['target'] if key == 'planets' else ''),
            )
        ].append(item)
    for (key, _camera, _name), items in sorted(cells_by.items()):
        items.sort(key=lambda x: x['image_id'])
        if key == 'moons':
            out[key].extend(_pick_moons(items, _MOON_FRAMES_PER_FILTER))
        else:
            out[key].extend(dict(x) for x in _spread_in_time(items, _PLANET_FRAMES_PER_FILTER))
    return out


# ---------------------------------------------------------------------------
# Measuring one frame
# ---------------------------------------------------------------------------


def _plane(values: Any, fill: float) -> Any:
    """A backplane's values as a float array, with its masked pixels set to ``fill``."""
    return np.asarray(np.ma.filled(values.mvals, fill), dtype=np.float64)


def _product_path(item: Mapping[str, Any]) -> FCPath:
    """The calibrated product of a selected frame."""
    root = os.environ['PDS3_HOLDINGS_DIR'].rstrip('/')
    spec = str(item['spec']).replace('.IMG', '_CALIB.IMG')
    return FCPath(f'{root}/calibrated/{item["group"]}/{item["volume"]}/{spec}')


def _align(obs: Any, body: str) -> tuple[float, float, float]:
    """The frame's pointing offset found by correlating it with one body's model disc."""
    pad = math.ceil(_MAX_SHIFT_PX)
    # The model covers the sky around the frame as far as the search reaches.  A limb just
    # outside the frame can then be shifted into it.
    backplane = offset_backplane(obs, (0.0, 0.0), pad_px=pad)
    on_body = np.asarray(backplane.where_intercepted(body).vals, dtype=bool)
    mu0 = np.cos(_plane(backplane.incidence_angle(body), math.pi))
    # The edges of the lit part of the limb, which the real disc shows whatever its shading.
    lit_edge = scipy.ndimage.binary_dilation(on_body & (mu0 > 0.05), iterations=4)
    model = edge_image(on_body.astype(np.float64)) * lit_edge
    frame = np.pad(edge_image(np.asarray(obs.data, dtype=np.float64)), pad)
    return locate_offset(frame, model, max_shift_px=_MAX_SHIFT_PX)


def _moons_within_reach(obs: Any) -> list[tuple[str, Mapping[str, Any]]]:
    """The moons whose predicted box reaches the frame within the pointing search.

    Parameters:
        obs: The frame's observation.

    Returns:
        Each moon, not the planet, with its inventory entry.
    """
    planet = getattr(obs, 'closest_planet', None)
    names = [name for name in obs.candidate_bodies(DEFAULT_CONFIG) if name != planet]
    if not names:
        return []
    found = obs.inventory(names, expand=_MAX_SHIFT_PX, return_type='full')
    return [(name, found[name]) for name in names if found.get(name) is not None]


def _pointing_moon(
    selected: str,
    within_reach: Sequence[tuple[str, Mapping[str, Any]]],
    in_frame: set[str],
) -> str:
    """The moon whose model finds a moon frame's pointing.

    The moon the selection chose leads.  A cohort frame comes without a chosen moon.  Its
    largest moon inside the frame then leads, and a moon outside the frame leads only when
    the frame holds none.  A moon outside the frame can be larger than every moon in it.
    Its model then meets only the padding around the frame.

    Parameters:
        selected: The moon the selection chose, or ``'cohort'`` for a cohort frame.
        within_reach: The moons within reach of the pointing search, with their inventory
            entries.
        in_frame: The bodies whose predicted boxes overlap the frame.

    Returns:
        The moon's name.
    """
    if any(name == selected for name, _ in within_reach):
        return selected
    pool = [pair for pair in within_reach if pair[0] in in_frame] or list(within_reach)
    return max(pool, key=lambda pair: max(pair[1]['u_pixel_size'], pair[1]['v_pixel_size']))[0]


def _moon_discs(obs: Any, item: Mapping[str, Any], settings: Any) -> dict[str, Any]:
    """Measure every moon of a frame at the pointing the correlation finds."""
    instrument = _INSTRUMENT[item['camera']]
    in_view = _moons_within_reach(obs)
    if not in_view:
        return {'status': 'no moon in view'}
    in_frame = {name for name, _ in bodies_in_view(obs, (0.0, 0.0))}
    target = _pointing_moon(str(item['target']), in_view, in_frame)
    dv, du, peak = _align(obs, target)
    if peak < _MIN_PEAK:
        return {'status': f'no pointing: correlation {peak:.2f}', 'target': target}
    study = LawStudyInputs()
    frame = StudyFrame(
        item['image_id'],
        instrument,
        (dv, du),
        float(obs.texp),
        (int(obs.data_shape_vu[0]), int(obs.data_shape_vu[1])),
        filter_name=settings.filter_name,
    )
    collect_real_discs(
        study, obs, frame, backplane=offset_backplane(obs, (dv, du)), clipped=settings.clipped
    )
    aligned = {'offset_vu': [round(dv, 2), round(du, 2)], 'peak': round(peak, 3)}
    if not study.discs:
        reasons = '; '.join(f'{x.body}: {x.reason}' for x in study.excluded)
        return {
            'status': f'no moon disc measured: {reasons or "none in view"}',
            'target': target,
            **aligned,
        }
    return {
        'status': 'ok',
        'target': target,
        **aligned,
        'discs': [
            {
                'body': disc.label,
                'phase_deg': round(disc.phase_deg, 3),
                'diameter_px': round(disc.diameter_px, 1),
                'k': round(disc.minnaert.k, 5),
                'k_sigma': round(disc.minnaert.k_sigma, 5),
                'n_pixels': disc.minnaert.n_pixels,
            }
            for disc in study.discs
        ],
    }


def _planet_bands(obs: Any, item: Mapping[str, Any], settings: Any) -> dict[str, Any]:
    """Fit the band factor to a frame's planet disc."""
    body = str(item['target'])
    dv, du, peak = _align(obs, body)
    if peak < _MIN_PEAK:
        return {'status': f'no pointing: correlation {peak:.2f}'}
    backplane = offset_backplane(obs, (dv, du))
    on_body = np.asarray(backplane.where_intercepted(body).vals, dtype=bool)
    mu0 = np.cos(_plane(backplane.incidence_angle(body), math.pi))
    mu = np.cos(_plane(backplane.emission_angle(body), math.pi))
    lat = _plane(backplane.latitude(body, 'squashed'), 0.0)
    data = np.asarray(obs.data, dtype=np.float64)
    cover = np.zeros(on_body.shape, dtype=bool)
    ring = {'SATURN': 'SATURN_MAIN_RINGS'}.get(body)
    if ring is not None:
        cover |= np.asarray(backplane.where_in_back(body, ring).vals, dtype=bool)
        cover |= np.asarray(backplane.where_inside_shadow(body, ring).vals, dtype=bool)
        cover = scipy.ndimage.binary_dilation(cover, iterations=math.ceil(DISC_CLEARANCE_PX))
    usable = np.isfinite(data) & (data > 0.0) & ~cover
    if settings.clipped is not None:
        usable &= ~settings.clipped
    keep = select_disc_pixels(on_body, mu0, mu, usable=usable, clearance_px=_PLANET_CLEARANCE_PX)
    keep &= (mu0 >= _PLANET_MIN_COSINE) & (mu >= _PLANET_MIN_COSINE)
    if int(keep.sum()) < _MIN_PLANET_PIXELS:
        return {'status': f'only {int(keep.sum())} usable pixels'}
    span = math.degrees(float(lat[keep].max() - lat[keep].min()))
    if span < _MIN_LATITUDE_SPAN_DEG:
        return {'status': f'only {span:.0f} degrees of latitude'}
    fit = fit_band_contrast(data[keep], mu0[keep], mu[keep], lat[keep])
    if fit is None:
        return {'status': 'no band fit converged inside the simulator range'}
    return {
        'status': 'ok',
        'offset_vu': [round(dv, 2), round(du, 2)],
        'peak': round(peak, 3),
        'latitude_span_deg': round(span, 1),
        'amplitude': round(fit.amplitude, 5),
        'wavenumber': fit.wavenumber,
        'phase_deg': round(fit.phase_deg, 2),
        'amplitude_at_default': (
            None if fit.amplitude_at_default is None else round(fit.amplitude_at_default, 5)
        ),
        'rms_residual': round(fit.rms_residual, 5),
        'n_pixels': fit.n_pixels,
    }


def measure_frame(item: Mapping[str, Any]) -> dict[str, Any]:
    """Measure one selected frame.

    Parameters:
        item: The frame, as :func:`select_frames` gives it.

    Returns:
        The frame's facts and its measurement, with a ``status`` that is ``'ok'`` or gives
        the reason the frame failed.
    """
    out: dict[str, Any] = {k: item[k] for k in ('image_id', 'camera', 'filter', 'kind', 'target')}
    try:
        path = _product_path(item)
        obs = ObsCassiniISS.from_file(path)
        settings = cassini_frame_settings(
            obs, image_id=item['image_id'], instrument=_INSTRUMENT[item['camera']], image_path=path
        )
        # The label's own order of the two wheels names the filter, as the sim's catalog keys it.
        if settings.filter_name is None:
            out['status'] = f'filter {item["filter"]} is not cataloged'
            return out
        out['filter'] = settings.filter_name
        result = (
            _moon_discs(obs, item, settings)
            if item['kind'] == 'moon'
            else _planet_bands(obs, item, settings)
        )
    except Exception as exc:  # one bad frame must not drop the others' facts
        out['status'] = f'error: {type(exc).__name__}: {exc}'
        out['traceback'] = traceback.format_exc()
        return out
    out.update(result)
    if 'verified_offset_vu' in item and 'offset_vu' in out:
        out['verified_offset_vu'] = item['verified_offset_vu']
    return out


# ---------------------------------------------------------------------------
# The record
# ---------------------------------------------------------------------------


def _rows(frames: Sequence[Mapping[str, Any]]) -> list[DiscRow]:
    """The fitted moon discs of the measured frames."""
    return [
        DiscRow(frame['image_id'], disc['body'], frame['filter'], disc['phase_deg'], disc['k'])
        for frame in frames
        if frame.get('status') == 'ok'
        for disc in frame['discs']
    ]


def _offset_entry(item: Any) -> dict[str, Any]:
    """One filter's offset as the record holds it."""
    return {
        'filter': item.filter_name,
        'n_frames': item.n_frames,
        'n_bodies': item.n_bodies,
        'offset': None if item.offset is None else round(item.offset, 5),
        'error': None if item.error is None else round(item.error, 5),
    }


def _cells(rows: Sequence[DiscRow]) -> list[dict[str, Any]]:
    """Each body's and filter's discs, as counts and medians."""
    groups: dict[tuple[str, str], list[DiscRow]] = defaultdict(list)
    for row in rows:
        groups[(row.body, row.filter_name)].append(row)
    return [
        {
            'body': body,
            'filter': name,
            'n_frames': len({r.frame for r in group}),
            'median_k': round(float(np.median([r.k for r in group])), 4),
            'median_phase_deg': round(float(np.median([r.phase_deg for r in group])), 1),
        }
        for (body, name), group in sorted(groups.items())
    ]


def build_record(frames: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Build the record from the measured frames.

    Parameters:
        frames: The results of :func:`measure_frame`.

    Returns:
        The JSON-serializable record, without the code provenance.
    """
    record: dict[str, Any] = {
        'thresholds': {
            'min_frames_per_filter': MIN_FRAMES_PER_FILTER,
            'min_bodies_per_filter': MIN_BODIES_PER_FILTER,
            'bootstrap_samples': BOOTSTRAP_SAMPLES,
            'band_wavenumbers': list(BAND_WAVENUMBER_GRID),
        },
        'reference_filter': REFERENCE_FILTER,
        'frames': [dict(frame) for frame in frames],
        'limb_darkening': {},
        'band_contrast': {},
    }
    for camera in sorted({f['camera'] for f in frames}):
        moons = [f for f in frames if f['camera'] == camera and f['kind'] == 'moon']
        rows = _rows(moons)
        fit = fit_filter_offsets(rows, reference=REFERENCE_FILTER)
        if fit is not None:
            record['limb_darkening'][camera] = {
                'n_discs': fit.n_discs,
                'n_frames': fit.n_frames,
                'n_input_discs': fit.n_input_discs,
                'n_input_frames': fit.n_input_frames,
                'slope_per_deg': round(fit.slope_per_deg, 6),
                'slope_error': None if fit.slope_error is None else round(fit.slope_error, 6),
                'scatter': round(fit.scatter, 5),
                'body_levels': {k: round(v, 4) for k, v in sorted(fit.body_levels.items())},
                'bodies_without_reference_disc': fit.unused,
                'offsets': [_offset_entry(item) for item in fit.offsets],
                'cells': _cells(rows),
            }
        for planet in ('SATURN', 'JUPITER'):
            band_rows = [
                BandRow(f['image_id'], f['filter'], f['amplitude'], f['amplitude_at_default'])
                for f in frames
                if f['camera'] == camera
                and f['kind'] == 'planet'
                and f['target'] == planet
                and f.get('status') == 'ok'
            ]
            if band_rows:
                summary = summarize_by_filter(band_rows)
                record['band_contrast'][f'{camera}/{planet}'] = [
                    {k: (round(v, 5) if isinstance(v, float) else v) for k, v in vars(s).items()}
                    for s in summary
                ]
    return record


def _cohort_frames() -> list[dict[str, Any]]:
    """The law study's cohort frames: calibrated Cassini frames with verified pointing."""
    from tests.integration.sidecar import LibraryRoot, load_sidecar

    out = []
    for path in LibraryRoot().discover_all_sidecar_paths():
        sidecar = load_sidecar(path)
        if sidecar.mission != 'COISS' or not sidecar.image_id.endswith('_CALIB'):
            continue
        spec = sidecar.image_url.removeprefix('pds3://')
        group, volume = spec.split('/')[1:3]
        camera = 'ISSNA' if sidecar.camera == 'NAC' else 'ISSWA'
        out.append(
            {
                'image_id': sidecar.image_id.removesuffix('_CALIB'),
                'volume': volume,
                'group': group,
                'spec': spec.split(f'{volume}/')[1].replace('_CALIB.IMG', '.IMG'),
                'camera': camera,
                'filter': sidecar.filter_combo,
                'target': 'cohort',
                'kind': 'moon',
                'size_px': 0.0,
                'phase_deg': 0.0,
                'verified_offset_vu': [
                    sidecar.ground_truth.offset_dv_px,
                    sidecar.ground_truth.offset_du_px,
                ],
            }
        )
    return out


def merge_cohort(
    chosen: dict[str, list[dict[str, Any]]], cohort: Sequence[Mapping[str, Any]]
) -> dict[str, list[dict[str, Any]]]:
    """Add the cohort frames to the selection without measuring a frame twice.

    A holdings moon frame that is also a cohort frame is replaced by the cohort's entry,
    which carries the verified pointing.  A cohort frame that the selection took as a planet
    frame is not a moon job: its verified pointing goes onto the planet entry.

    Parameters:
        chosen: The selection, in ``'moons'`` and ``'planets'``.
        cohort: The cohort frames, each with its verified offset.

    Returns:
        The merged selection.
    """
    verified = {item['image_id']: item['verified_offset_vu'] for item in cohort}
    planets = [
        {**item, 'verified_offset_vu': verified[item['image_id']]}
        if item['image_id'] in verified
        else item
        for item in chosen['planets']
    ]
    planet_ids = {item['image_id'] for item in chosen['planets']}
    added = [dict(item) for item in cohort if item['image_id'] not in planet_ids]
    known = {item['image_id'] for item in added}
    moons = [m for m in chosen['moons'] if m['image_id'] not in known] + added
    return {'moons': moons, 'planets': planets}


def main() -> int:
    """CLI entry: ``select`` the frames, or ``measure`` them and write the record.

    Returns:
        The exit status.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=('select', 'measure'))
    parser.add_argument('--results-dir', type=Path, default=_RESULTS_ROOT)
    parser.add_argument('--limit', type=int, default=None, help='measure only the first n frames')
    args = parser.parse_args()
    if args.limit is not None and args.results_dir.resolve() == _RESULTS_ROOT.resolve():
        parser.error('--limit measures part of the frames and needs its own --results-dir')
    frames_path = args.results_dir / FRAMES_NAME
    if args.step == 'select':
        metadata = FCPath(os.environ['PDS3_HOLDINGS_DIR']) / 'metadata'
        chosen = merge_cohort(select_frames(metadata), _cohort_frames())
        frames_path.write_text(json.dumps(chosen, indent=1, sort_keys=True) + '\n')
        print(f'selected {len(chosen["moons"])} moon and {len(chosen["planets"])} planet frames')
        return 0
    provenance = code_provenance()
    if provenance is None:
        parser.error('git cannot name the commit checked out')
    chosen = json.loads(frames_path.read_text())
    items = chosen['moons'] + chosen['planets']
    items = items if args.limit is None else items[: args.limit]
    with ProcessPoolExecutor(
        max_workers=3, mp_context=get_context('spawn'), max_tasks_per_child=1
    ) as pool:
        measured = list(pool.map(measure_frame, items, chunksize=1))
    if measured and all(str(f.get('status', '')).startswith('error:') for f in measured):
        failures = args.results_dir / FAILURES_NAME
        failures.write_text(json.dumps(measured, indent=1, sort_keys=True) + '\n')
        print(f'every frame failed. The record stays as it was. Diagnostics: {failures}')
        return 1
    record = build_record(measured)
    record['code_commit'] = provenance.commit
    record['code_dirty'] = provenance.dirty
    path = args.results_dir / RECORD_NAME
    path.write_text(json.dumps(record, indent=1, sort_keys=True, allow_nan=False) + '\n')
    ok = sum(1 for f in measured if f.get('status') == 'ok')
    print(f'measured {ok} of {len(measured)} frames; record: {path}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
