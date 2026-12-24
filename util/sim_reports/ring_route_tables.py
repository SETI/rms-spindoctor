"""Band tables of the ring route study (#1693).

:mod:`util.sim_reports.ring_route_study` navigates the grid of simulated Saturn ring frames
and appends one record per frame and route to a JSON Lines file.  This module turns those
records into the tables of the report: for each route and each band of the mean radial
resolution that the ring model computed, the share of frames that give an answer, the
error against the planted offset, the error in units of the reported sigma, and the share
of accepted answers that are wrong.

An answer is accepted when the technique reports an offset and does not flag it spurious
(or, for the fused answer, when the status is ``success``).  It is wrong when its error
along the axes its covariance observes is :data:`WRONG_PX` or more.  A ring edge that is a
straight line in the frame leaves the offset along it unobserved, and the full error then
holds a component that no result can recover; the tables give both errors.

Each technique table counts the route's frames that a band holds, and its last columns give
the share of those frames on which the other ring technique also ran and on which it also
answered.  The ring model emits an annulus for a short curved edge on the edge route, as
production does, so that route's shares are not zero; the annulus route emits every edge as
part of the annulus, so its shares are zero.  A frame whose
ring model measured no resolution belongs to no band, and the report counts those frames.

The production route's records are the forced route that the resolution selects, since
the production routing is the same navigation with the packaged threshold.  Where a
production route was navigated, its record replaces the derived one.

Invoked as ``python -m util.sim_reports.ring_route_tables --results FILE --out DIR``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from util.sim_reports.ring_route_study import (
    LOOK_LONGITUDE_DEG,
    OPENINGS_DEG,
    ROUTES,
    read_records,
)

BANDS_KM_PER_PX: tuple[tuple[float, float], ...] = (
    (0.0, 2.0),
    (2.0, 5.0),
    (5.0, 10.0),
    (10.0, 25.0),
    (25.0, 50.0),
    (50.0, 100.0),
    (100.0, 300.0),
    (300.0, 1000.0),
    (1000.0, math.inf),
)
"""The resolution bands of the report, in km per pixel.  The last one lies past the 131-frame
study's coarsest band."""


WRONG_PX = 1.0
"""An accepted answer this far from the planted offset is wrong, in pixels.  The 131-frame
study's own definition is not recorded in the repository; the radius is this study's."""


ROUTED = 'routed'
"""The technique argument that means the technique a production record's route chose."""


def band_of(resolution: float | None) -> int | None:
    """Return the index in :data:`BANDS_KM_PER_PX` of a resolution.

    Parameters:
        resolution: The mean radial resolution, in km per pixel.

    Returns:
        The band's index, or None unless the resolution is positive and finite.  The ring model
        leaves a resolution of 0.0 when it measured none.
    """
    if resolution is None or not math.isfinite(resolution) or resolution <= 0.0:
        return None
    for index, (low, high) in enumerate(BANDS_KM_PER_PX):
        if low <= resolution < high:
            return index
    return None


def route_taken(record: Mapping[str, Any]) -> str:
    """Return the route a frame's ring model took, from the features it emitted.

    Parameters:
        record: One frame-and-route record.

    Returns:
        ``'edge'``, ``'annulus'``, ``'both'``, or ``'none'``.
    """
    emitted = record.get('emitted') or {}
    edge = int(emitted.get('RING_EDGE', 0)) > 0
    annulus = int(emitted.get('RING_ANNULUS', 0)) > 0
    if edge and annulus:
        return 'both'
    if edge:
        return 'edge'
    if annulus:
        return 'annulus'
    return 'none'


def technique_for_route(route: str) -> str:
    """Return the ring technique a forced route feeds.

    Parameters:
        route: ``'edge'`` or ``'annulus'``.

    Returns:
        The technique's name.
    """
    return 'RingEdgeNav' if route == 'edge' else 'RingAnnulusNav'


def percentile(values: Sequence[float], q: float) -> float | None:
    """Return a percentile of some values, or None when there are none.

    Parameters:
        values: The values.
        q: The percentile, from 0 to 100.

    Returns:
        The percentile.
    """
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def _summarize(
    records: Sequence[Mapping[str, Any]], accepted: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Summarize the accepted answers among some records.

    Each accepted answer is a mapping with ``error_px`` (the distance from the planted
    offset), ``error_obs_px`` (the error along the observed axes), ``rank`` (the number of
    observed axes), and ``error_sigmas``.

    Parameters:
        records: All the records of the band.
        accepted: The accepted answers among them.

    Returns:
        The frame count and the number answered.  Then the shares answered, answered on one
        axis only, and wrong by each measure.  Then the median and 90th percentile of the
        observed-axis error and of the full error, and the median error in sigmas.  Last, the
        share of all the band's frames that got an accepted answer within :data:`WRONG_PX`.
    """
    obs = [float(e['error_obs_px']) for e in accepted if e.get('error_obs_px') is not None]
    full = [float(e['error_px']) for e in accepted]
    sigmas = [float(e['error_sigmas']) for e in accepted if e.get('error_sigmas') is not None]
    count = len(accepted)
    return {
        'frames': len(records),
        'answered': count,
        'share_answered': (count / len(records)) if records else None,
        'share_rank1': (sum(1 for e in accepted if e.get('rank') == 1) / count) if count else None,
        'median_obs_px': percentile(obs, 50.0),
        'p90_obs_px': percentile(obs, 90.0),
        'median_2d_px': percentile(full, 50.0),
        'p90_2d_px': percentile(full, 90.0),
        'median_error_sigmas': percentile(sigmas, 50.0),
        'share_wrong': (sum(1 for x in obs if x >= WRONG_PX) / len(obs)) if obs else None,
        'share_right_of_frames': (
            (sum(1 for x in obs if x < WRONG_PX) / len(records)) if records else None
        ),
        'share_wrong_2d': (sum(1 for x in full if x >= WRONG_PX) / count) if count else None,
    }


_OTHER_TECHNIQUE = {'RingEdgeNav': 'RingAnnulusNav', 'RingAnnulusNav': 'RingEdgeNav'}
"""Each ring technique's counterpart."""


def _answered(entry: Mapping[str, Any] | None) -> bool:
    """Tell whether a technique's entry is an accepted answer: an offset not flagged spurious."""
    return entry is not None and not entry['spurious'] and entry['error_px'] is not None


def technique_row(records: Sequence[Mapping[str, Any]], technique: str) -> dict[str, Any]:
    """Summarize one ring technique's own answers over some records.

    An answer is accepted when the technique reported an offset and did not flag it
    spurious.  It is wrong when its error along the observed axes is :data:`WRONG_PX` or
    more.  The full error counts the along-edge component too, which a straight edge leaves
    unobserved.

    Parameters:
        records: The records of one route, all in one band.
        technique: The technique's name, or :data:`ROUTED` for the technique that the
            record's production route chose.

    Returns:
        The fields of :func:`_summarize`, then ``share_other_ran`` and
        ``share_other_answered``: the shares of the frames on which the other ring technique
        ran, and ran and gave an accepted answer.
    """
    accepted: list[Mapping[str, Any]] = []
    other_ran = other_answered = 0
    for record in records:
        name = (
            technique_for_route(str(record.get('route_chosen')))
            if technique == ROUTED
            else technique
        )
        entry = record.get(name)
        if entry is not None and _answered(entry):
            accepted.append(entry)
        other = record.get(_OTHER_TECHNIQUE[name])
        other_ran += other is not None
        other_answered += _answered(other)
    row = _summarize(records, accepted)
    row['share_other_ran'] = (other_ran / len(records)) if records else None
    row['share_other_answered'] = (other_answered / len(records)) if records else None
    return row


def fused_row(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize the fused result over some records.

    A fused answer is accepted when the status is ``success``.

    Parameters:
        records: The records of one route, all in one band.

    Returns:
        The fields of :func:`_summarize`.
    """
    accepted = [
        {
            'error_px': r['fused_error_px'],
            'error_obs_px': r.get('fused_error_obs_px'),
            'rank': r.get('fused_rank'),
            'error_sigmas': r.get('fused_error_sigmas'),
        }
        for r in records
        if r.get('status') == 'success' and r.get('fused_error_px') is not None
    ]
    row = _summarize(records, accepted)
    row['share_other_ran'] = row['share_other_answered'] = None
    return row


def band_table(
    records: Iterable[Mapping[str, Any]],
    route: str,
    *,
    technique: str | None,
    where: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Tabulate one forced route by resolution band.

    The band of a frame is the mean radial resolution that its ring model computed.

    Parameters:
        records: All the records.
        route: The forced route: a key of :data:`ROUTES`.
        technique: The ring technique to summarize, or None for the fused result.
        where: Record fields that a record must equal to count, such as ``{'look': 'ansa'}``.

    Returns:
        One row per band that holds a frame, each with the band's limits.
    """
    chosen = [
        r
        for r in records
        if r.get('route_forced') == route
        and 'error' not in r
        and all(r.get(k) == v for k, v in (where or {}).items())
    ]
    rows = []
    for index, (low, high) in enumerate(BANDS_KM_PER_PX):
        in_band = [r for r in chosen if band_of(r.get('mean_resolution_km_px')) == index]
        if not in_band:
            continue
        row = technique_row(in_band, technique) if technique else fused_row(in_band)
        rows.append({'low': low, 'high': high, **row})
    return rows


def format_table(rows: Sequence[Mapping[str, Any]]) -> str:
    """Format band rows as a plain-text table.

    The columns are the band, the frames, the answers, the share answered and the share of
    those answers that used one axis only, the median and 90th percentile of the error along
    the observed axes (obs) and of the full error (2d), the median error in sigmas, and the
    share of answers wrong by the observed-axis error and by the full error, the share of
    all the band's frames with an accepted answer that is right, and the shares of frames on
    which the other ring technique also ran and also answered.

    Parameters:
        rows: The rows from :func:`band_table`.

    Returns:
        The table.
    """

    def cell(value: Any, spec: str, width: int) -> str:
        """Format one value, or a dash when it is missing."""
        return ('-' if value is None else format(value, spec)).rjust(width)

    lines = [
        'band km/px      frames  ans share rank1 | med_obs p90_obs  med_2d  p90_2d | '
        'med_sig | wrong wrong2d | right_of_frames | oth_ran oth_ans'
    ]
    for row in rows:
        high = 'inf' if math.isinf(row['high']) else f'{row["high"]:g}'
        lines.append(
            f'{row["low"]:>5g}-{high:<8} {row["frames"]:>6} {row["answered"]:>4} '
            f'{cell(row["share_answered"], ".2f", 5)} {cell(row["share_rank1"], ".2f", 5)} | '
            f'{cell(row["median_obs_px"], ".3f", 7)} {cell(row["p90_obs_px"], ".3f", 7)} '
            f'{cell(row["median_2d_px"], ".3f", 7)} {cell(row["p90_2d_px"], ".3f", 7)} | '
            f'{cell(row["median_error_sigmas"], ".1f", 7)} | '
            f'{cell(row["share_wrong"], ".2f", 5)} {cell(row["share_wrong_2d"], ".2f", 7)} | '
            f'{cell(row["share_right_of_frames"], ".2f", 15)} | '
            f'{cell(row["share_other_ran"], ".2f", 7)} '
            f'{cell(row["share_other_answered"], ".2f", 7)}'
        )
    return '\n'.join(lines)


def production_threshold_km_per_px() -> float:
    """Return the packaged Saturn threshold that the production routing applies.

    Returns:
        The threshold, in km per pixel.
    """
    from util.ring_frame import edge_scale_limit_km_per_px

    return edge_scale_limit_km_per_px()


def unique_records(records: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Keep the last record of each frame and forced route.

    A results file that a rerun appended to can hold a frame and route twice.

    Parameters:
        records: The records read from a results file.

    Returns:
        One record per (key, route_forced), in the order of each one's first appearance.
    """
    last: dict[tuple[str, str], dict[str, Any]] = {}
    for record in records:
        last[(str(record['key']), str(record['route_forced']))] = dict(record)
    return list(last.values())


def with_production(
    records: Sequence[Mapping[str, Any]], *, threshold: float
) -> tuple[list[dict[str, Any]], int, int]:
    """Add the production route's record to each frame that lacks one.

    With the packaged threshold a frame takes the edge route when the model's mean
    resolution is below it and the annulus route otherwise.  That is the forced route's own
    navigation, with the same configuration but for the threshold.  Every record of a
    navigated production route is kept as it is, and compared with the derived one when the
    frame has both.  The resolution is the ring model's, which does not depend on the forced
    route, so it comes from whichever forced record is usable, or else the production
    record's own.  Every production record, navigated or derived, takes the route that the
    resolution selects, whatever feature types its model emitted.  A frame without a production
    record gets the derived one when the forced route that the resolution selects navigated.

    Parameters:
        records: The records of the forced routes, and any production records.
        threshold: The production threshold, in km per pixel.

    Returns:
        The records, the number of frames whose navigated production record matched the
        derived one in status and fused error, and the number that did not.
    """
    by_key: dict[str, dict[str, Mapping[str, Any]]] = {}
    for record in records:
        by_key.setdefault(str(record['key']), {})[str(record['route_forced'])] = record
    out = [dict(r) for r in records]
    resolutions: dict[str, float | None] = {}
    for key, routes in by_key.items():
        resolutions[key] = next(
            (
                float(r['mean_resolution_km_px'])
                for r in (routes.get('edge'), routes.get('annulus'), routes.get('production'))
                if r is not None
                and 'error' not in r
                and band_of(r.get('mean_resolution_km_px')) is not None
            ),
            None,
        )
    for record in out:
        resolution = resolutions[str(record['key'])]
        if record['route_forced'] == 'production' and resolution is not None:
            record['route_chosen'] = 'edge' if resolution < threshold else 'annulus'
    matched = differed = 0
    for key, routes in by_key.items():
        derived = None
        resolution = resolutions[key]
        if resolution is not None:
            chosen = 'edge' if resolution < threshold else 'annulus'
            source = routes.get(chosen)
            if source is not None and 'error' not in source:
                derived = {**source, 'route_forced': 'production', 'route_chosen': chosen}
        actual = routes.get('production')
        if actual is None:
            if derived is not None:
                out.append(derived)
            continue
        if derived is None or 'error' in actual:
            continue
        same_error = actual.get('fused_error_px') == derived.get('fused_error_px') or (
            actual.get('fused_error_px') is not None
            and derived.get('fused_error_px') is not None
            and abs(actual['fused_error_px'] - derived['fused_error_px']) < 1.0e-6
        )
        if actual.get('status') == derived.get('status') and same_error:
            matched += 1
        else:
            differed += 1
    return out, matched, differed


def splits(records: Sequence[Mapping[str, Any]]) -> list[tuple[str, dict[str, Any]]]:
    """List the subsets that the report tabulates, each as a name and a record filter.

    Parameters:
        records: The records.

    Returns:
        The all-frames subset, then one per look point, then one per ring opening.
    """
    out: list[tuple[str, dict[str, Any]]] = [('all frames', {})]
    out.extend((f'look {look}', {'look': look}) for look in LOOK_LONGITUDE_DEG)
    out.extend(
        (f'opening {opening:g} deg', {'opening': opening})
        for opening in OPENINGS_DEG
        if any(r.get('opening') == opening for r in records)
    )
    return out


def build_report(
    records: Sequence[Mapping[str, Any]], *, threshold: float
) -> tuple[str, dict[str, Any]]:
    """Tabulate the records by route and resolution band.

    The tables are the ring technique's own answers on each route, then the fused answers,
    each for all frames and for each look point and opening.  The production route's tables
    read the technique that the production routing chose.

    Parameters:
        records: The records read from the results file.
        threshold: The production threshold, in km per pixel.

    Returns:
        The report text and the same tables as a mapping for a JSON file.
    """
    records = unique_records(records)
    full, matched, differed = with_production(records, threshold=threshold)
    failed = sum(1 for r in records if 'error' in r)
    unmeasured = sum(
        1 for r in records if 'error' not in r and band_of(r.get('mean_resolution_km_px')) is None
    )
    lines = [
        f'{len(records)} records, {failed} that raised.  Production records derived from the '
        f'forced route the resolution selects (threshold {threshold:g} km/px); navigated '
        f'production records agreed with the derived ones on {matched} frames and differed on '
        f'{differed}.',
        f'{unmeasured} records are left out of every band because the ring model measured no '
        'resolution for the frame.',
        f'An accepted answer is wrong at {WRONG_PX:g} px or more from the planted offset.',
    ]
    tables: dict[str, Any] = {}
    for route in ROUTES:
        for scope, technique in (
            ('technique', ROUTED if route == 'production' else technique_for_route(route)),
            ('fused', None),
        ):
            for name, where in splits(full):
                rows = band_table(full, route, technique=technique, where=where)
                if not rows:
                    continue
                title = f'route {route}, {scope} answer, {name}'
                tables[title] = rows
                lines.extend(['', title, format_table(rows)])
    return '\n'.join(lines), tables


_FIGURE_ROUTES = (
    ('edge', 'RingEdgeNav, edge route forced', '#c0392b'),
    ('annulus', 'RingAnnulusNav, annulus route forced', '#1f77b4'),
)


def band_positions(tables: Mapping[str, Any]) -> dict[tuple[float, float], int]:
    """Map each band that a figure route holds to its position on the shared axis.

    A route leaves out a band that holds none of its frames, so a position from a route's own
    row index would put its later points under the wrong labels.

    Parameters:
        tables: The tables from :func:`build_report`, keyed by title.

    Returns:
        The position of each (low, high) band that either figure route has a row for, in
        band order.
    """
    present = {
        (row['low'], row['high'])
        for route, _, _ in _FIGURE_ROUTES
        for row in tables.get(f'route {route}, technique answer, all frames', [])
    }
    return {band: index for index, band in enumerate(b for b in BANDS_KM_PER_PX if b in present)}


def threshold_position(
    positions: Mapping[tuple[float, float], int], threshold: float
) -> float | None:
    """Return where a threshold falls on the shared band axis.

    Parameters:
        positions: The band positions from :func:`band_positions`.
        threshold: The threshold, in km per pixel.

    Returns:
        The position between the last band below the threshold and the first above it, or
        None when every band shown lies on one side of it.
    """
    below = sum(1 for _, high in positions if high <= threshold)
    if below in (0, len(positions)):
        return None
    return below - 0.5


def tables_json(tables: Mapping[str, Any]) -> str:
    """Write the tables as strict JSON.

    The last band is open-ended, so its upper limit is infinite; it is written as null,
    because JSON has no infinity.

    Parameters:
        tables: The tables from :func:`build_report`, keyed by title.

    Returns:
        The JSON text.
    """
    finite = {
        title: [{**row, 'high': None if math.isinf(row['high']) else row['high']} for row in rows]
        for title, rows in tables.items()
    }
    return json.dumps(finite, indent=1, allow_nan=False)


def plot_bands(
    tables: Mapping[str, Sequence[Mapping[str, Any]]], path: Path, *, threshold: float
) -> None:
    """Draw each ring technique's answers by resolution band.

    The three panels are the share of frames that give an answer, the median error along the
    observed axes, and the share of accepted answers that are wrong.  Each has a line for the
    edge route forced and one for the annulus route forced, over all frames.  The bands are
    equally spaced on the axis, and the dashed line marks the production threshold.

    Parameters:
        tables: The tables from :func:`build_report`, keyed by title.
        path: The PNG to write.
        threshold: The production threshold, in km per pixel.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharex=True)
    panels = (
        ('share_answered', 'share of frames with an accepted answer', False),
        ('median_obs_px', 'median error along observed axes (px)', True),
        ('share_wrong', f'share of accepted answers wrong (>= {WRONG_PX:g} px)', False),
    )
    positions = band_positions(tables)
    labels = [_band_label({'low': low, 'high': high}) for low, high in positions]
    for route, label, color in _FIGURE_ROUTES:
        rows = tables.get(f'route {route}, technique answer, all frames', [])
        for axis, (key, _, _) in zip(axes, panels, strict=True):
            points = [
                (positions[(row['low'], row['high'])], row[key])
                for row in rows
                if row[key] is not None
            ]
            if points:
                axis.plot(*zip(*points, strict=True), 'o-', color=color, label=label)
    marker = threshold_position(positions, threshold)
    for axis, (_, title, logarithmic) in zip(axes, panels, strict=True):
        if marker is not None:
            axis.axvline(marker, color='gray', linestyle='--', linewidth=1)
        axis.set_title(title, fontsize=10)
        axis.set_xticks(range(len(labels)), labels, rotation=45, ha='right')
        axis.set_xlabel('mean radial resolution (km/px)')
        axis.grid(alpha=0.3)
        if logarithmic:
            axis.set_yscale('log')
        else:
            axis.set_ylim(-0.03, 1.03)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _band_label(row: Mapping[str, Any]) -> str:
    """Return the axis label of a band row."""
    high = 'inf' if math.isinf(row['high']) else f'{row["high"]:g}'
    return f'{row["low"]:g}-{high}'


def main(argv: list[str] | None = None) -> int:
    """Write the band tables of a results file.

    Parameters:
        argv: The command line, or None for ``sys.argv``.

    Returns:
        The exit status.
    """
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--results', type=Path, required=True, help='JSON Lines results file')
    parser.add_argument('--out', type=Path, required=True, help='directory for the tables')
    args = parser.parse_args(argv)
    if not args.results.is_file():
        parser.error(f'--results {args.results} is not a file; no tables were written')
    threshold = production_threshold_km_per_px()
    text, tables = build_report(read_records(args.results), threshold=threshold)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'band_tables.txt').write_text(text + '\n')
    (args.out / 'band_tables.json').write_text(tables_json(tables) + '\n')
    plot_bands(tables, args.out / 'band_errors.png', threshold=threshold)
    print(text)
    return 0


if __name__ == '__main__':
    sys.exit(main())
