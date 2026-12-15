"""Compute the per-sweep error statistics and bounds from a sweep draw record.

Invoked as ``python -m util.sim_reports.sweep_accuracy RECORD --margin-floor-px X
--two-sided [NAME ...]``.  ``RECORD`` is the JSON written by
``python -m util.sim_reports.sim_sweep_runner --draws RECORD``: for each offset sweep, the
error at every step on each of the 24 draws of :data:`tests.integration.sim_sweep.SWEEP_DRAWS`.

Two statistics are taken per sweep and draw: the median and the largest error over the
steps on which the technique gave an offset.  The script prints RST tables of

* the committed draw's smallest, median, and largest error over the steps,
* the spread of each statistic over the 24 draws, and
* the bound each statistic would be held to, by the rule below.

The bound rule matches the truth checks of ``tests/integration/sim_truth.py``.  The margin
is the larger of the floor and a fifth of the quantity that sets it.  An accurate sweep
takes an upper limit alone: the largest value over the draws plus the margin, rounded up
to 0.001 px.  A sweep whose error is a known bias takes a band: the smallest value minus
the margin to the largest value plus the margin, with each end rounded outward to 0.001
px, and the margin scaled by the spread.  The floor and the choice of one side or two are
required arguments, because they are measurement decisions this script does not make.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

from filecache import FCPath
from tests.integration.checkout_guard import require_checkout_package
from tests.integration.sim_sweep import SWEEP_DRAWS, SweepBound, SweepExpected

RECORD_FORMAT = 1
"""The version of the record layout."""

ROUND_PX = 0.001
"""Each limit is rounded outward to a multiple of this many pixels."""

_ROUND_TOLERANCE = 1e-9
"""Slack that keeps a value on a multiple of ``ROUND_PX`` from rounding outward."""


@dataclass(frozen=True)
class SweepErrors:
    """The errors of one sweep in a record.

    Parameters:
        technique: The technique the sweep pins.
        values: The swept value at each step.
        errors: For each draw in record order, the error at each step in pixels, with
            ``None`` where the technique returned an empty result.
    """

    technique: str
    values: tuple[float, ...]
    errors: tuple[tuple[float | None, ...], ...]


@dataclass(frozen=True)
class SweepRecord:
    """A sweep draw record as read from its JSON file.

    Parameters:
        commit: The git commit the record was made at.
        dirty: Whether the working tree differed from that commit.
        sweeps: The errors of each sweep, by sweep name.
    """

    commit: str
    dirty: bool
    sweeps: dict[str, SweepErrors]


@dataclass(frozen=True)
class DrawStatistics:
    """The statistics of one sweep on one draw.

    Parameters:
        median: The median error over the steps that gave an offset, in pixels.
        worst: The largest error over those steps, in pixels.
        missing: The number of steps without an offset.
    """

    median: float
    worst: float
    missing: int


def _valid_error(error: object) -> bool:
    """Return whether ``error`` is ``None`` or a finite, nonnegative number."""
    if error is None:
        return True
    if isinstance(error, bool) or not isinstance(error, int | float):
        return False
    return math.isfinite(error) and error >= 0


def load_record(path: str | Path | FCPath) -> SweepRecord:
    """Read a sweep draw record and check that it covers the standard draws.

    Parameters:
        path: The JSON record written by the sweep runner, as a local path or a URL.

    Returns:
        The parsed record.

    Raises:
        ValueError: If the format version or the draw list differs from the current
            one, or a sweep does not hold one row of errors per draw.
    """
    path = FCPath(path)
    raw = json.loads(path.read_text())
    if raw.get('format') != RECORD_FORMAT:
        raise ValueError(f'{path}: record format {raw.get("format")!r}, expected {RECORD_FORMAT}')
    draws = [(d['key'], d['seed']) for d in raw['draws']]
    if draws != [tuple(draw) for draw in SWEEP_DRAWS]:
        raise ValueError(f'{path}: the record draws differ from SWEEP_DRAWS')
    sweeps: dict[str, SweepErrors] = {}
    for name, body in raw['sweeps'].items():
        values = tuple(float(v) for v in body['values'])
        errors = tuple(tuple(row) for row in body['errors'])
        for draw_index, row in enumerate(errors):
            for step, error in enumerate(row):
                if not _valid_error(error):
                    raise ValueError(
                        f'{path}: sweep {name}, draw {draw_index}, step {step} has the error '
                        f'{error!r}. An error is null or a finite, nonnegative number.'
                    )
        if len(errors) != len(SWEEP_DRAWS):
            raise ValueError(f'{path}: sweep {name} has {len(errors)} draws of errors')
        if any(len(row) != len(values) for row in errors):
            raise ValueError(f'{path}: sweep {name} has a draw with the wrong number of steps')
        sweeps[name] = SweepErrors(technique=body['technique'], values=values, errors=errors)
    return SweepRecord(commit=str(raw['commit']), dirty=bool(raw['dirty']), sweeps=sweeps)


def draw_statistics(errors: tuple[float | None, ...]) -> DrawStatistics:
    """Return the median, the largest error, and the missing count for one draw.

    Parameters:
        errors: The error at each step, with ``None`` where the technique returned an empty result.

    Returns:
        The statistics over the steps that gave an offset.

    Raises:
        ValueError: If no step gave an offset.
    """
    present = [e for e in errors if e is not None]
    if not present:
        raise ValueError('every step lacks an offset to give an error statistic')
    return DrawStatistics(
        median=statistics.median(present), worst=max(present), missing=len(errors) - len(present)
    )


def _round_up(value: float, *, not_below: float) -> float:
    """Round ``value`` up to a multiple of :data:`ROUND_PX`, not below ``not_below``.

    The tolerance keeps a value on a multiple from rounding outward. It can also lift the
    result below ``not_below``. The result is then rounded up without the tolerance and
    moved to the next multiple while division rounding leaves it below ``not_below``.
    """
    rounded = round(math.ceil(value / ROUND_PX - _ROUND_TOLERANCE) * ROUND_PX, 3)
    if rounded < not_below:
        steps = math.ceil(not_below / ROUND_PX)
        rounded = round(steps * ROUND_PX, 3)
        while rounded < not_below:
            steps += 1
            rounded = round(steps * ROUND_PX, 3)
    return rounded


def _round_down(value: float, *, not_above: float) -> float:
    """Round ``value`` down to a multiple of :data:`ROUND_PX`, within ``[0, not_above]``.

    The tolerance keeps a value on a multiple from rounding outward. It can also lift the
    result above ``not_above``. The result is then rounded down without the tolerance and
    moved to the previous multiple while division rounding leaves it above ``not_above``.
    """
    rounded = round(math.floor(value / ROUND_PX + _ROUND_TOLERANCE) * ROUND_PX, 3)
    if rounded > not_above:
        steps = math.floor(not_above / ROUND_PX)
        rounded = round(steps * ROUND_PX, 3)
        while rounded > not_above and steps > 0:
            steps -= 1
            rounded = round(steps * ROUND_PX, 3)
    return max(0.0, rounded)


def bound_from_values(
    values: list[float], *, margin_floor_px: float, two_sided: bool
) -> SweepBound:
    """Return the bound on one statistic from its values over the draws.

    Parameters:
        values: The statistic on each draw, committed draw first.
        margin_floor_px: The smallest margin, in pixels.
        two_sided: Whether to return a band (low and high) or an upper limit alone.

    Returns:
        The measurement and the limit or limits.
    """
    smallest = min(values)
    largest = max(values)
    spread = largest - smallest
    margin = max(margin_floor_px, (spread if two_sided else largest) / 5)
    return SweepBound(
        committed=values[0],
        smallest=smallest,
        largest=largest,
        spread=spread,
        margin=margin,
        high=_round_up(largest + margin, not_below=largest),
        low=_round_down(smallest - margin, not_above=smallest) if two_sided else None,
    )


def bounds_for_sweep(
    sweep: SweepErrors, *, margin_floor_px: float, two_sided: bool
) -> SweepExpected:
    """Return the bounds a sweep's ``expected:`` block would hold.

    Parameters:
        sweep: The sweep's errors from a record.
        margin_floor_px: The smallest margin, in pixels.
        two_sided: Whether each statistic gets a band or an upper limit alone.

    Returns:
        The bound on the median and on the largest error, and the missing count.

    Raises:
        ValueError: If the missing count differs between draws.
    """
    stats = [draw_statistics(row) for row in sweep.errors]
    missing = {s.missing for s in stats}
    if len(missing) != 1:
        raise ValueError(f'the missing-offset count differs between draws: {sorted(missing)}')
    return SweepExpected(
        median=bound_from_values(
            [s.median for s in stats], margin_floor_px=margin_floor_px, two_sided=two_sided
        ),
        worst=bound_from_values(
            [s.worst for s in stats], margin_floor_px=margin_floor_px, two_sided=two_sided
        ),
        missing_offsets=missing.pop(),
    )


def format_value(value: float) -> str:
    """Format a value to three significant figures."""
    return f'{value:.3g}'


def rst_table(
    title: str, header: list[str], rows: list[list[str]], *, widths: list[int] | None = None
) -> str:
    """Return an RST list-table with the given title, header cells, and rows.

    Parameters:
        title: The table title.
        header: The header cells.
        rows: The body rows, each with one cell per header cell.
        widths: The relative column widths. The default is a wide first column and narrow
            columns after it.
    """
    column_widths = widths if widths is not None else [30] + [12] * (len(header) - 1)
    lines = [
        f'.. list-table:: {title}',
        '   :header-rows: 1',
        f'   :widths: {" ".join(str(w) for w in column_widths)}',
        '',
    ]
    for cells in [header, *rows]:
        lines.append(f'   * - {cells[0]}')
        lines.extend(f'     - {cell}' for cell in cells[1:])
    return '\n'.join(lines)


def committed_table(record: SweepRecord) -> str:
    """Return the table of the committed draw's error over each sweep's steps."""
    rows = []
    for name, sweep in sorted(record.sweeps.items()):
        present = [e for e in sweep.errors[0] if e is not None]
        rows.append(
            [
                f'{sweep.technique} ({name})',
                str(len(sweep.values)),
                format_value(min(present)),
                format_value(statistics.median(present)),
                format_value(max(present)),
            ]
        )
    return rst_table(
        'Recovery error (px) over the steps of the committed draw',
        ['Technique (sweep)', 'steps', 'min', 'median', 'max'],
        rows,
    )


def draws_table(record: SweepRecord) -> str:
    """Return the table of each statistic's range over the draws."""
    rows = []
    for name, sweep in sorted(record.sweeps.items()):
        stats = [draw_statistics(row) for row in sweep.errors]
        medians = [s.median for s in stats]
        worsts = [s.worst for s in stats]
        rows.append(
            [
                f'{sweep.technique} ({name})',
                format_value(min(medians)),
                format_value(max(medians)),
                format_value(min(worsts)),
                format_value(max(worsts)),
                str(max(s.missing for s in stats)),
            ]
        )
    return rst_table(
        f'Median and largest error (px) over the steps, across {len(SWEEP_DRAWS)} draws',
        ['Technique (sweep)', 'median min', 'median max', 'largest min', 'largest max', 'missing'],
        rows,
    )


def bounds_table(record: SweepRecord, *, margin_floor_px: float, two_sided: frozenset[str]) -> str:
    """Return the table of the limits each sweep's statistics would be held to."""
    rows = []
    for name, sweep in sorted(record.sweeps.items()):
        bounds = bounds_for_sweep(
            sweep, margin_floor_px=margin_floor_px, two_sided=name in two_sided
        )
        rows.append(
            [
                f'{sweep.technique} ({name})',
                _limits(bounds.median),
                _limits(bounds.worst),
                str(bounds.missing_offsets),
            ]
        )
    return rst_table(
        f'Limits on the median and largest error (px), margin floor {margin_floor_px:g} px',
        ['Technique (sweep)', 'median', 'largest', 'missing'],
        rows,
    )


def _limits(bound: SweepBound) -> str:
    """Format a bound as ``high`` for an upper limit or ``low to high`` for a band."""
    if bound.low is None:
        return f'{bound.high:.3f}'
    return f'{bound.low:.3f} to {bound.high:.3f}'


def main(argv: list[str] | None = None) -> int:
    """Print the statistics and bounds tables for a sweep draw record."""
    parser = argparse.ArgumentParser(
        description='Compute per-sweep error statistics and bounds from a sweep draw record.'
    )
    parser.add_argument('record', type=FCPath, help='the JSON record from sim_sweep_runner --draws')
    parser.add_argument(
        '--margin-floor-px',
        type=float,
        required=True,
        help='the smallest margin outside the measured range, in pixels',
    )
    parser.add_argument(
        '--two-sided',
        nargs='*',
        required=True,
        metavar='NAME',
        help='the sweeps held to a band; every other sweep takes an upper limit alone',
    )
    args = parser.parse_args(argv)
    if not math.isfinite(args.margin_floor_px) or args.margin_floor_px < 0:
        parser.error('--margin-floor-px must be a finite number that is at least zero')
    record = load_record(args.record)
    unknown = sorted(set(args.two_sided) - set(record.sweeps))
    if unknown:
        print(f'Unknown sweep name(s) for --two-sided: {unknown}', file=sys.stderr)
        return 1
    flag = ' (working tree had changes)' if record.dirty else ''
    print(f'.. Record made at commit {record.commit}{flag}\n')
    print(committed_table(record), end='\n\n')
    print(draws_table(record), end='\n\n')
    print(
        bounds_table(
            record, margin_floor_px=args.margin_floor_px, two_sided=frozenset(args.two_sided)
        )
    )
    return 0


if __name__ == '__main__':
    require_checkout_package(__file__)
    raise SystemExit(main())
