"""Survey the ring radial resolution and opening angle of real Cassini ISS ring frames.

The ring model routes a frame to ring edges or to the ring annulus by the mean radial
resolution of the ring plane over the extended frame. This survey measures where real
Cassini ISS frames of Saturn's main rings fall relative to that threshold, from the PDS3
metadata tables only; no image is opened, rendered, or navigated.

Tables read, from the cumulative ``COISS_2999`` directory of the PDS3 metadata for the
COISS_2001-2116 volumes (one row per image over every volume):

* ``COISS_2999_ring_summary``: ``MINIMUM_RING_RADIUS`` and ``MAXIMUM_RING_RADIUS`` (km),
  ``FINEST_RADIAL_RESOLUTION`` and ``COARSEST_RADIAL_RESOLUTION`` (km/pixel), and
  ``OBSERVER_RING_OPENING_ANGLE`` (degrees, the angle from the ring plane to the observer
  at the center of the ring system). The table samples every 64th pixel of the image
  boundary expanded by 25 narrow-angle pixels on every side, which is close to the
  extended frame the ring model measures.
* ``COISS_2999_index``: ``IMAGE_TIME``, ``SHUTTER_STATE_ID``,
  ``CALIBRATION_LAMP_STATE_FLAG``, ``FILTER_NAME``, and ``INSTRUMENT_ID``.

A frame is selected when the ring summary radius range overlaps the main-ring span, the
shutter was enabled, the calibration lamp was not on, and the image time lies in the
usable-epoch window of ``spice_coverage.json`` (the same window the cohort scan uses).
The main-ring span default is the one ``scan_stage_a.py`` uses.

The navigator's statistic is the mean of the finite per-pixel radial resolution over the
frame, which the summary tables do not hold. They hold the finest and coarsest values,
so the survey reports three stand-ins: the finest, the geometric mean of the two, and
the coarsest.

Run with the project environment active (``setup.sh`` sets the holdings location)::

    python util/cohort_curation/ring_resolution_survey.py --csv ring_frames.csv
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
import sys
from collections.abc import Sequence
from itertools import pairwise
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pdstable

HERE = Path(__file__).resolve().parent

#: Main-ring span, km, as in ``scan_stage_a.py``: C ring inner edge to beyond the F ring.
MAIN_RING_SPAN_KM = (70000.0, 145000.0)

#: Saturn's ring-edge routing threshold, km/pixel (``kmpp_threshold`` for SATURN).
ROUTING_THRESHOLD_KMPP = 25.0

#: Radial resolution band edges, km/pixel.
RESOLUTION_EDGES = (0.0, 2.0, 5.0, 10.0, 25.0, 50.0, 100.0, 300.0, 1000.0, np.inf)

#: Absolute ring opening angle band edges, degrees.
OPENING_EDGES = (0.0, 5.0, 10.0, 20.0, 40.0, 90.0)

#: Statistic names, in report order.
STATISTICS = ('finest', 'geometric', 'coarsest')

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

_RING_COLUMNS = [
    'VOLUME_ID',
    'FILE_SPECIFICATION_NAME',
    'MINIMUM_RING_RADIUS',
    'MAXIMUM_RING_RADIUS',
    'FINEST_RADIAL_RESOLUTION',
    'COARSEST_RADIAL_RESOLUTION',
    'OBSERVER_RING_OPENING_ANGLE',
]
_INDEX_COLUMNS = [
    'FILE_SPECIFICATION_NAME',
    'IMAGE_TIME',
    'SHUTTER_STATE_ID',
    'CALIBRATION_LAMP_STATE_FLAG',
    'FILTER_NAME',
    'INSTRUMENT_ID',
]


def band_label(low: float, high: float) -> str:
    """Return the label of a band, such as ``0-2`` or ``1000+``.

    Parameters:
        low: Lower edge of the band.
        high: Upper edge of the band; infinity for an open band.
    """
    if np.isinf(high):
        return f'{low:g}+'
    return f'{low:g}-{high:g}'


def band_labels(edges: Sequence[float]) -> list[str]:
    """Return one label per band between consecutive edges.

    Parameters:
        edges: Band edges in increasing order.
    """
    return [band_label(lo, hi) for lo, hi in pairwise(edges)]


def overlaps_span(rmin: FloatArray, rmax: FloatArray, span: tuple[float, float]) -> BoolArray:
    """Return whether each radius range overlaps the span.

    Parameters:
        rmin: Minimum ring radius per frame, km.
        rmax: Maximum ring radius per frame, km.
        span: Lower and upper radius of the span, km.
    """
    return np.asarray((rmin < span[1]) & (rmax > span[0]), dtype=np.bool_)


def resolution_statistic(finest: FloatArray, coarsest: FloatArray, name: str) -> FloatArray:
    """Return the stand-in for the mean radial resolution of each frame.

    Parameters:
        finest: Finest radial resolution per frame, km/pixel.
        coarsest: Coarsest radial resolution per frame, km/pixel.
        name: One of ``finest``, ``geometric`` (geometric mean of the two), or ``coarsest``.
    """
    if name == 'finest':
        return np.asarray(finest, dtype=np.float64)
    if name == 'coarsest':
        return np.asarray(coarsest, dtype=np.float64)
    if name == 'geometric':
        return np.asarray(np.sqrt(finest * coarsest), dtype=np.float64)
    raise ValueError(f'Unknown resolution statistic {name!r}; expected one of {STATISTICS}')


def band_counts(values: FloatArray, edges: Sequence[float]) -> list[int]:
    """Count values in each band; a value on an edge belongs to the band above it.

    Parameters:
        values: The values to count.
        edges: Band edges in increasing order; values outside every band are not counted.
    """
    counts, _ = np.histogram(values, bins=np.asarray(edges, dtype=np.float64))
    return [int(n) for n in counts]


def joint_counts(
    resolution: FloatArray,
    opening_abs: FloatArray,
    *,
    resolution_edges: Sequence[float] = RESOLUTION_EDGES,
    opening_edges: Sequence[float] = OPENING_EDGES,
) -> npt.NDArray[np.int64]:
    """Count frames in each resolution band (rows) and opening band (columns).

    Parameters:
        resolution: Radial resolution per frame, km/pixel.
        opening_abs: Absolute ring opening angle per frame, degrees.
        resolution_edges: Resolution band edges.
        opening_edges: Opening angle band edges; an opening of exactly 90 degrees is counted
            in the last band.
    """
    table, _, _ = np.histogram2d(
        resolution,
        opening_abs,
        bins=[
            np.asarray(resolution_edges, dtype=np.float64),
            np.asarray(opening_edges, dtype=np.float64),
        ],
    )
    return np.asarray(table, dtype=np.int64)


def threshold_sides(resolution: FloatArray, threshold: float) -> tuple[int, int]:
    """Count frames finer than the threshold and frames at or coarser than it.

    Parameters:
        resolution: Radial resolution per frame, km/pixel.
        threshold: The routing threshold, km/pixel.
    """
    finer = int(np.sum(resolution < threshold))
    return finer, int(resolution.size) - finer


def doy_to_iso_date(image_time: str) -> str:
    """Return the ``YYYY-MM-DD`` date of a ``YYYY-DOYTHH:MM:SS`` image time.

    Parameters:
        image_time: Image time with a day-of-year date.
    """
    year, doy = image_time[:8].split('-')
    date = datetime.date(int(year), 1, 1) + datetime.timedelta(days=int(doy) - 1)
    return date.isoformat()


def in_epoch_windows(image_time: str, windows: Sequence[Sequence[str]]) -> bool:
    """Return whether an image time lies in any usable-epoch window.

    Parameters:
        image_time: Image time with a day-of-year date.
        windows: Pairs of first and last usable ISO dates.
    """
    day = doy_to_iso_date(image_time)
    return any(lo <= day <= hi for lo, hi in windows)


def camera_name(instrument_id: str) -> str:
    """Return ``NAC`` or ``WAC`` for a Cassini ISS ``INSTRUMENT_ID``.

    Parameters:
        instrument_id: ``ISSNA`` or ``ISSWA``.
    """
    return {'ISSNA': 'NAC', 'ISSWA': 'WAC'}[instrument_id.strip()]


def _stem(file_specification: str) -> str:
    """Return a file specification without its extension, for joining the two tables."""
    return file_specification.strip().rsplit('.', 1)[0]


def load_frames(
    *,
    metadata_dir: Path,
    span: tuple[float, float] = MAIN_RING_SPAN_KM,
    max_radius_km: float = np.inf,
    windows: Sequence[Sequence[str]] | None = None,
) -> list[dict[str, object]]:
    """Read the cumulative tables and return one record per selected frame.

    Parameters:
        metadata_dir: Directory holding the cumulative ``COISS_2999`` tables.
        span: Main-ring radius span a frame's ring summary must overlap, km.
        max_radius_km: Largest allowed maximum ring radius, km. A finite value drops frames
            whose ring plane runs out to the far field at a grazing view, where the main
            rings are a small part of the plane.
        windows: Usable-epoch windows; the cohort scan's COISS window when omitted.
    """
    if windows is None:
        coverage = json.loads((HERE / 'spice_coverage.json').read_text())
        windows = coverage['windows']['COISS']
    assert windows is not None
    ring = pdstable.PdsTable(
        str(metadata_dir / 'COISS_2999_ring_summary.lbl'), columns=_RING_COLUMNS
    )
    index = pdstable.PdsTable(str(metadata_dir / 'COISS_2999_index.lbl'), columns=_INDEX_COLUMNS)
    rv = ring.column_values
    rm = ring.column_masks
    valid = (
        ~rm['MINIMUM_RING_RADIUS']
        & ~rm['MAXIMUM_RING_RADIUS']
        & ~rm['FINEST_RADIAL_RESOLUTION']
        & ~rm['COARSEST_RADIAL_RESOLUTION']
        & ~rm['OBSERVER_RING_OPENING_ANGLE']
        & (rv['FINEST_RADIAL_RESOLUTION'] > 0)
        & (rv['COARSEST_RADIAL_RESOLUTION'] > 0)
    )
    keep = valid & overlaps_span(rv['MINIMUM_RING_RADIUS'], rv['MAXIMUM_RING_RADIUS'], span)
    keep &= rv['MAXIMUM_RING_RADIUS'] <= max_radius_km
    index_row = {
        _stem(str(n)): i for i, n in enumerate(index.column_values['FILE_SPECIFICATION_NAME'])
    }
    iv = index.column_values
    frames: list[dict[str, object]] = []
    for i in np.nonzero(keep)[0]:
        stem = _stem(str(rv['FILE_SPECIFICATION_NAME'][i]))
        j = index_row.get(stem)
        if j is None:
            continue
        if str(iv['SHUTTER_STATE_ID'][j]).strip() != 'ENABLED':
            continue
        if str(iv['CALIBRATION_LAMP_STATE_FLAG'][j]).strip() == 'ON':
            continue
        image_time = str(iv['IMAGE_TIME'][j])
        if not in_epoch_windows(image_time, windows):
            continue
        filters = iv['FILTER_NAME'][j]
        frames.append(
            {
                'file': stem.rsplit('/', 1)[-1],
                'volume_dir': str(rv['VOLUME_ID'][i]).strip(),
                'camera': camera_name(str(iv['INSTRUMENT_ID'][j])),
                'filter': '+'.join(str(f) for f in filters),
                'image_time': image_time,
                'min_radius_km': float(rv['MINIMUM_RING_RADIUS'][i]),
                'max_radius_km': float(rv['MAXIMUM_RING_RADIUS'][i]),
                'finest_kmpp': float(rv['FINEST_RADIAL_RESOLUTION'][i]),
                'coarsest_kmpp': float(rv['COARSEST_RADIAL_RESOLUTION'][i]),
                'opening_deg': float(rv['OBSERVER_RING_OPENING_ANGLE'][i]),
            }
        )
    return frames


CSV_COLUMNS: tuple[str, ...] = (
    'file',
    'volume_dir',
    'camera',
    'filter',
    'image_time',
    'min_radius_km',
    'max_radius_km',
    'finest_kmpp',
    'coarsest_kmpp',
    'opening_deg',
)
"""The columns of the CSV file, in the order :func:`load_frames` fills them."""


def write_csv(frames: Sequence[dict[str, object]], path: Path) -> None:
    """Write the selected frames to a CSV file.

    The columns are :data:`CSV_COLUMNS` whether or not any frame matched, so a run that
    selects none replaces an earlier file with a header-only one.

    Parameters:
        frames: Records from :func:`load_frames`.
        path: Output file.
    """
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(CSV_COLUMNS))
        writer.writeheader()
        writer.writerows(frames)


def _format_table(header: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    """Return a plain-text table with right-aligned columns."""
    cells = [[str(c) for c in header]] + [[str(c) for c in row] for row in rows]
    widths = [max(len(r[k]) for r in cells) for k in range(len(header))]
    return '\n'.join(
        '  '.join(
            c.rjust(w) if k else c.ljust(w) for k, (c, w) in enumerate(zip(r, widths, strict=True))
        )
        for r in cells
    )


def report(frames: Sequence[dict[str, object]]) -> str:
    """Return the survey report for the selected frames.

    Parameters:
        frames: Records from :func:`load_frames`.
    """
    finest = np.array([f['finest_kmpp'] for f in frames], dtype=np.float64)
    coarsest = np.array([f['coarsest_kmpp'] for f in frames], dtype=np.float64)
    opening = np.abs(np.array([f['opening_deg'] for f in frames], dtype=np.float64))
    camera = np.array([f['camera'] for f in frames])
    out = [f'Selected frames: {len(frames)}']
    for cam in ('NAC', 'WAC'):
        out.append(f'  {cam}: {int(np.sum(camera == cam))}')
    out.append(f'  |opening| < 1 degree: {int(np.sum(opening < 1.0))}')
    labels = band_labels(RESOLUTION_EDGES)
    for stat in STATISTICS:
        res = resolution_statistic(finest, coarsest, stat)
        out.append('')
        out.append(f'== Statistic: {stat} radial resolution, km/pixel ==')
        rows = []
        for k, label in enumerate(labels):
            rows.append(
                [
                    label,
                    *(
                        band_counts(res[camera == cam], RESOLUTION_EDGES)[k]
                        for cam in ('NAC', 'WAC')
                    ),
                    band_counts(res, RESOLUTION_EDGES)[k],
                ]
            )
        out.append(_format_table(['band', 'NAC', 'WAC', 'all'], rows))
        for cam in ('NAC', 'WAC', 'all'):
            sel = np.ones(len(frames), dtype=bool) if cam == 'all' else camera == cam
            finer, coarser = threshold_sides(res[sel], ROUTING_THRESHOLD_KMPP)
            out.append(
                f'{cam}: {finer} finer than {ROUTING_THRESHOLD_KMPP:g} km/px (edge route), '
                f'{coarser} at or coarser (annulus route)'
            )
        joint = joint_counts(res, opening)
        out.append('')
        out.append('Joint with |opening| (degrees), all cameras:')
        out.append(
            _format_table(
                ['band', *band_labels(OPENING_EDGES)],
                [[label, *joint[k]] for k, label in enumerate(labels)],
            )
        )
    return '\n'.join(out)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the survey.

    Parameters:
        argv: Command-line arguments; ``sys.argv`` when omitted.
    """
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0] if __doc__ else None)
    parser.add_argument('--csv', type=Path, help='write the selected frames to this CSV file')
    parser.add_argument(
        '--span',
        type=float,
        nargs=2,
        default=MAIN_RING_SPAN_KM,
        metavar=('LOW_KM', 'HIGH_KM'),
        help='main-ring radius span',
    )
    parser.add_argument(
        '--max-radius',
        type=float,
        default=float('inf'),
        metavar='KM',
        help='drop frames whose maximum ring radius exceeds this',
    )
    args = parser.parse_args(argv)
    if args.span[0] >= args.span[1]:
        parser.error('--span LOW_KM must be below HIGH_KM')
    holdings = os.environ.get('PDS3_HOLDINGS_DIR')
    if not holdings:
        print('PDS3_HOLDINGS_DIR is not set', file=sys.stderr)
        return 1
    metadata_dir = Path(holdings) / 'metadata' / 'COISS_2xxx' / 'COISS_2999'
    frames = load_frames(
        metadata_dir=metadata_dir,
        span=(args.span[0], args.span[1]),
        max_radius_km=args.max_radius,
    )
    if args.csv is not None:
        write_csv(frames, args.csv)
    print(report(frames))
    return 0


if __name__ == '__main__':
    sys.exit(main())
