"""Find Cassini ISS frames seen almost edge-on, for the held-out set of the edge-on tool.

The ring-photometry terms of the simulator are fixed from published values.  Their
agreement with real frames is then measured on frames that are not the six of
:data:`util.sim_realism.sim_realism_rings_edge_on.FRAME_IDS`.  The stated band does not
rest on the frames that motivated the work.

This program lists the candidates from the ring geometry tables of the PDS3 volumes
``COISS_2001`` to ``COISS_2116``.  Each table has a row for every image whose field of
view reaches the rings, with the smallest and largest elevation of the observer above the
ring plane at the ring points in view.  A frame is a candidate when both elevations lie
within :data:`MAX_ELEVATION_DEG` of the plane, the edge-on ring radii in its field of view
overlap the main rings (:data:`MAIN_RING_KM`), and the frame is not one of the six.

Candidates are grouped into observation sequences, runs of frames whose spacecraft clock
counts are less than :data:`SEQUENCE_GAP_S` apart.  A sequence that holds one of the six
frames, or lies within :data:`SEQUENCE_GAP_S` of it, is excluded, because its frames share
the lighting, the range, and the ring longitude of the six.  Each remaining sequence is
reduced to the frame whose observer lies nearest the plane and whose predicted ring line
the edge-on tool can measure: the line crosses the frame over at least the pixels of main
rings that the tool requires.  The geometry tables cannot show that, because they omit where
in the sky the ring plane lies.  The tool's own reading of the frame decides.

The held-out set takes every such frame with a phase above :data:`HIGH_PHASE_DEG`, then
the frames that spread the phase angles most widely, until it holds :data:`HELD_OUT_SIZE`
frames.  The record lists each other candidate with its reason.
A rendered image takes part in the choice of none.

Usage::

    python -m util.sim_realism.sim_realism_rings_edge_on_heldout [--out FILE.json]

The program reads one table of about 2.4 MB from each of 117 volumes under
``PDS3_HOLDINGS_DIR``, with four reads in flight.  It writes the criteria, the counts, and
the held-out frames to ``util/sim_realism/realism_results/rings_edge_on_heldout.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from filecache import FCPath
from util.sim_realism.sim_realism_rings_edge_on_profile import (
    NoUsableProfileError,
    main_ring_extent_km,
)

__all__ = [
    'Candidate',
    'LeftOut',
    'Selection',
    'find_candidates',
    'held_out_band',
    'held_out_ids',
    'main',
    'parse_table',
    'ratio_tables',
    'select_held_out',
    'sequences_of',
]

# A frame is a candidate when the observer is within this many degrees of the ring plane
# at every ring point in view.
MAX_ELEVATION_DEG = 0.1
# The radii, in km, that the edge-on ring radii of a frame must overlap: the inner edge of the
# C ring and the F ring's core, from RING_CATALOG of the edge-on tool.  A frame that looks at
# the ring plane far from the main rings lacks a line to measure.
MAIN_RING_KM = main_ring_extent_km()
# Frames whose clock counts differ by less than this many seconds belong to one sequence.
SEQUENCE_GAP_S = 3600
# The number of held-out frames to choose.
HELD_OUT_SIZE = 8
# Every usable frame with a phase above this many degrees is held out.  The six frames at
# the highest phase lie near 175 degrees.
HIGH_PHASE_DEG = 160.0

_FIRST_VOLUME = 2001
_LAST_VOLUME = 2116
_READS_IN_FLIGHT = 4
_METADATA = 'metadata/COISS_2xxx'
_RESULTS_ROOT = FCPath(Path(__file__).parent) / 'realism_results'
DEFAULT_RECORD = _RESULTS_ROOT / 'rings_edge_on_heldout.json'
_COLUMNS = (
    'FILE_SPECIFICATION_NAME',
    'MINIMUM_RING_PHASE_ANGLE',
    'MAXIMUM_RING_PHASE_ANGLE',
    'MINIMUM_SOLAR_RING_ELEVATION',
    'MAXIMUM_SOLAR_RING_ELEVATION',
    'MINIMUM_OBSERVER_RING_ELEVATION',
    'MAXIMUM_OBSERVER_RING_ELEVATION',
    'MINIMUM_EDGE_ON_RING_RADIUS',
    'MAXIMUM_EDGE_ON_RING_RADIUS',
)


@dataclass(frozen=True)
class Candidate:
    """A frame that the geometry tables show close to the ring plane.

    Parameters:
        frame_id: The image ID, such as ``N1517573902_1``.
        volume: The volume that holds the frame.
        clock: The spacecraft clock count, in seconds.
        phase_deg: The mean of the smallest and largest ring phase angle.
        sun_elev_deg: The mean of the smallest and largest solar ring elevation.
        obs_elev_deg: The mean of the smallest and largest observer ring elevation.
        max_abs_obs_elev_deg: The larger magnitude of the two observer elevations.
        edge_on_radius_km: The smallest and largest edge-on ring radius in the field of view.
    """

    frame_id: str
    volume: str
    clock: int
    phase_deg: float
    sun_elev_deg: float
    obs_elev_deg: float
    max_abs_obs_elev_deg: float
    edge_on_radius_km: tuple[float, float]

    @property
    def lit(self) -> bool:
        """Whether the observer and the Sun are on the same side of the ring plane."""
        return self.obs_elev_deg * self.sun_elev_deg > 0.0


@dataclass(frozen=True)
class LeftOut:
    """A candidate that the held-out set leaves out, with the reason.

    Parameters:
        frame_id: The image ID.
        phase_deg: The mean of the smallest and largest ring phase angle.
        reason: Why the frame is not in the held-out set.
    """

    frame_id: str
    phase_deg: float
    reason: str


@dataclass(frozen=True)
class Selection:
    """The held-out frames and the candidates that were left out.

    Parameters:
        held_out: The chosen frames, in clock order.
        left_out: Each other candidate and its reason, in clock order.
    """

    held_out: list[Candidate]
    left_out: list[LeftOut]


def _column_layout(label: str) -> dict[str, tuple[int, int]]:
    """Return the first byte and the width of each wanted column of a table's label."""
    layout: dict[str, tuple[int, int]] = {}
    for block in re.findall(r'OBJECT\s*=\s*COLUMN(.*?)END_OBJECT\s*=\s*COLUMN', label, re.S):
        name = re.search(r'NAME\s*=\s*(\S+)', block)
        start = re.search(r'START_BYTE\s*=\s*(\d+)', block)
        width = re.search(r'BYTES\s*=\s*(\d+)', block)
        if name is not None and start is not None and width is not None and name[1] in _COLUMNS:
            layout[name[1]] = (int(start[1]) - 1, int(width[1]))
    missing = [name for name in _COLUMNS if name not in layout]
    if missing:
        raise ValueError(f'the label lacks the column {missing[0]}')
    return layout


def parse_table(volume: str, label: str, table: str, excluded: Sequence[str]) -> list[Candidate]:
    """Read the frames of one geometry table that lie close to the ring plane.

    Parameters:
        volume: The volume ID.
        label: The text of the table's label.
        table: The text of the table.
        excluded: The image IDs to leave out.

    Returns:
        The frames whose observer elevations are both within :data:`MAX_ELEVATION_DEG`
        and whose edge-on ring radii reach the main rings.
    """
    layout = _column_layout(label)
    found: list[Candidate] = []
    for line in table.splitlines():

        def field(name: str, row: str = line) -> str:
            """Return the text of one column of the table row."""
            start, width = layout[name]
            return row[start : start + width]

        low, high = (
            float(field('MINIMUM_OBSERVER_RING_ELEVATION')),
            float(field('MAXIMUM_OBSERVER_RING_ELEVATION')),
        )
        worst = max(abs(low), abs(high))
        if worst > MAX_ELEVATION_DEG:
            continue
        radii = (
            float(field('MINIMUM_EDGE_ON_RING_RADIUS')),
            float(field('MAXIMUM_EDGE_ON_RING_RADIUS')),
        )
        if radii[1] < MAIN_RING_KM[0] or radii[0] > MAIN_RING_KM[1]:
            continue
        name = field('FILE_SPECIFICATION_NAME').strip().strip('"')
        frame_id = Path(name).stem
        if frame_id in excluded:
            continue
        sun_low, sun_high = (
            float(field('MINIMUM_SOLAR_RING_ELEVATION')),
            float(field('MAXIMUM_SOLAR_RING_ELEVATION')),
        )
        phase_low, phase_high = (
            float(field('MINIMUM_RING_PHASE_ANGLE')),
            float(field('MAXIMUM_RING_PHASE_ANGLE')),
        )
        found.append(
            Candidate(
                frame_id=frame_id,
                volume=volume,
                clock=int(frame_id[1:11]),
                phase_deg=0.5 * (phase_low + phase_high),
                sun_elev_deg=0.5 * (sun_low + sun_high),
                obs_elev_deg=0.5 * (low + high),
                max_abs_obs_elev_deg=worst,
                edge_on_radius_km=radii,
            )
        )
    return found


def _read_volume(volume: str, excluded: Sequence[str]) -> tuple[list[Candidate], int]:
    """Read one volume's geometry table; return its candidates and its row count.

    A volume that lacks a geometry table returns an empty list and a row count of 0.
    """
    root = FCPath(os.environ['PDS3_HOLDINGS_DIR']) / _METADATA / volume
    stem = f'{volume}_ring_summary'
    if not (root / f'{stem}.lbl').exists():
        return [], 0
    label = (root / f'{stem}.lbl').read_text()
    table = (root / f'{stem}.tab').read_text()
    return parse_table(volume, label, table, excluded), len(table.splitlines())


def find_candidates(excluded: Sequence[str]) -> tuple[list[Candidate], int]:
    """Read every volume's table and return the candidates and the rows scanned."""
    volumes = [f'COISS_{n}' for n in range(_FIRST_VOLUME, _LAST_VOLUME + 1)]
    with ThreadPoolExecutor(max_workers=_READS_IN_FLIGHT) as pool:
        results = list(pool.map(lambda volume: _read_volume(volume, excluded), volumes))
    candidates = [c for found, _ in results for c in found]
    return sorted(candidates, key=lambda c: c.clock), sum(rows for _, rows in results)


def sequences_of(candidates: list[Candidate]) -> list[list[Candidate]]:
    """Group candidates, sorted by clock count, into runs less than a gap apart."""
    runs: list[list[Candidate]] = []
    for candidate in candidates:
        if runs and candidate.clock - runs[-1][-1].clock < SEQUENCE_GAP_S:
            runs[-1].append(candidate)
        else:
            runs.append([candidate])
    return runs


def _spread(usable: list[Candidate], size: int) -> list[Candidate]:
    """Choose frames that spread the phase angles: the high phases, then the farthest apart.

    The first frame is the one of the lowest phase when no frame lies above
    :data:`HIGH_PHASE_DEG`.  Each further frame is the one whose phase lies farthest from
    the nearest phase of the frames chosen so far, the earlier clock count first.
    """
    chosen = [c for c in usable if c.phase_deg > HIGH_PHASE_DEG]
    if not chosen and usable:
        chosen = [min(usable, key=lambda c: (c.phase_deg, c.clock))]
    rest = [c for c in usable if c not in chosen]
    while rest and len(chosen) < size:
        pick = max(
            rest,
            key=lambda c: (min(abs(c.phase_deg - d.phase_deg) for d in chosen), -c.clock),
        )
        chosen.append(pick)
        rest.remove(pick)
    return sorted(chosen, key=lambda c: c.clock)


def select_held_out(
    candidates: list[Candidate],
    excluded: Sequence[str],
    unusable: Callable[[str], str | None],
    *,
    size: int = HELD_OUT_SIZE,
) -> Selection:
    """Choose the held-out frames from the candidates.

    Each sequence that lies clear of the six frames is reduced to the frame nearest the ring
    plane for which ``unusable`` returns ``None``.  The frames of a sequence are tried in
    that order.  The frames after the first usable one are not tried.  The held-out
    set is then chosen from those frames by :func:`_spread`.

    Parameters:
        candidates: The candidates, sorted by clock count.
        excluded: The image IDs of the frames that the held-out set must stay clear of.
        unusable: Called with an image ID.  It returns the reason that the edge-on tool cannot
            measure the frame, or ``None`` when it can.
        size: The number of frames to choose.

    Returns:
        The chosen frames and the reason for each candidate that is left out.
    """
    six = [int(frame_id[1:11]) for frame_id in excluded]
    usable: list[Candidate] = []
    reasons: dict[str, str] = {}
    for run in sequences_of(candidates):
        if any(run[0].clock - SEQUENCE_GAP_S < c < run[-1].clock + SEQUENCE_GAP_S for c in six):
            for c in run:
                reasons[c.frame_id] = 'its sequence holds or lies within an hour of the six frames'
            continue
        found: Candidate | None = None
        for c in sorted(run, key=lambda c: c.max_abs_obs_elev_deg):
            if found is not None:
                reasons[c.frame_id] = f'{found.frame_id} lies nearer the plane in its sequence'
            elif (reason := unusable(c.frame_id)) is None:
                found = c
            else:
                reasons[c.frame_id] = reason
        if found is not None:
            usable.append(found)
    chosen = _spread(usable, size)
    for c in usable:
        if c not in chosen:
            reasons[c.frame_id] = f'the {size} chosen frames spread the phase angles more widely'
    left_out = [
        LeftOut(c.frame_id, c.phase_deg, reasons[c.frame_id])
        for c in candidates
        if c.frame_id in reasons and c not in chosen
    ]
    return Selection(chosen, left_out)


def held_out_ids(path: FCPath = DEFAULT_RECORD) -> list[str]:
    """Return the image IDs of the held-out frames that a search recorded.

    Parameters:
        path: The record that :func:`main` wrote.

    Returns:
        The IDs, in the order of the record.
    """
    record = json.loads(path.read_text())
    return [str(entry['frame_id']) for entry in record['held_out']]


def held_out_band(frames: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Return the range of the simulated-to-real ratios over the held-out frames.

    Parameters:
        frames: The record entries of the held-out frames, by image ID.

    Returns:
        The number of frames in the band, and for ``z_km`` and ``peak`` the smallest and
        largest ratio.  A frame that did not give a ratio, or whose ratio of one statistic is
        undefined, is left out of the band of that statistic.
    """
    ratios = [e['sim_over_real'] for e in frames.values() if e.get('sim_over_real') is not None]
    band: dict[str, Any] = {'n_measured': len(ratios), 'n_frames': len(frames)}
    for key in ('z_km', 'peak'):
        values = [r[key] for r in ratios if r.get(key) is not None]
        if values:
            band[key] = [min(values), max(values)]
    return band


def _ratio_cell(value: float | None, band: list[float] | None) -> str:
    """Format a ratio, with an asterisk when it lies outside the band.

    A ratio that is undefined (None) is shown as ``not measured``.
    """
    if value is None:
        return 'not measured'
    outside = band is not None and not band[0] <= value <= band[1]
    return f'{value:.3g}' + ('*' if outside else '')


def ratio_tables(record: dict[str, Any]) -> str:
    """Return the record's ratios as reStructuredText tables, for the developer guide.

    Parameters:
        record: The edge-on record, with its six frames, its held-out frames, and its band.

    Returns:
        The tables: one row for each frame, with its phase angle, face, and the ratios of
        ``Z`` and of the peak, then a row for the band.  A ratio that lies outside the band is
        marked with an asterisk.
    """
    band = record['band']

    def row(frame_id: str, entry: dict[str, Any]) -> str:
        """Return the table row of one frame."""
        geometry, ratio = entry.get('geometry'), entry['sim_over_real']
        if geometry is None:
            columns = [f'``{frame_id}``', 'not read', 'not read', 'not measured', 'not measured']
        else:
            face = 'lit' if geometry['obs_elev_deg'] * geometry['sun_elev_deg'] > 0 else 'unlit'
            cells = ['not measured'] * 2
            if ratio is not None:
                cells = [_ratio_cell(ratio.get(key), band.get(key)) for key in ('z_km', 'peak')]
            columns = [f'``{frame_id}``', f'{geometry["phase_deg"]:.0f}', face, *cells]
        return '   * - ' + '\n     - '.join(columns)

    header = (
        '.. list-table::\n   :header-rows: 1\n\n   * - Frame\n     - Phase (deg)\n'
        '     - Face\n     - Z ratio\n     - Peak ratio'
    )
    parts = []
    for title, key in (('The six frames', 'frames'), ('The held-out frames', 'held_out_frames')):
        rows = [row(fid, entry) for fid, entry in record[key].items()]
        parts.append(f'{title}\n\n{header}\n' + '\n'.join(rows))
    spans = [
        f'{label} ratio {band[key][0]:.3g} to {band[key][1]:.3g}'
        for label, key in (('Z', 'z_km'), ('peak', 'peak'))
        if key in band
    ]
    if spans:
        parts.append(
            f'The band over the {band["n_measured"]} measured held-out frames: '
            + ', '.join(spans)
            + '.'
        )
    return '\n\n'.join(parts) + '\n'


def main() -> None:
    """Search the geometry tables and write the held-out record."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out', type=FCPath, default=DEFAULT_RECORD, help='where to write')
    args = parser.parse_args()
    # Imported here, since the tool imports this module and loads the SPICE and OOPS stack.
    from util.sim_realism.sim_realism_rings_edge_on import (
        FRAME_IDS,
        read_real_frame,
        summarize_real_frame,
    )

    def unusable(frame_id: str) -> str | None:
        """Return why the edge-on tool cannot measure a frame, or None when it can.

        A frame can be measured when its line geometry reads and its line gives a profile on
        the main rings.
        """
        try:
            summarize_real_frame(read_real_frame(frame_id))
        except (FileNotFoundError, RuntimeError, NoUsableProfileError) as error:
            return str(error)
        return None

    candidates, rows = find_candidates(FRAME_IDS)
    runs = sequences_of(candidates)
    selection = select_held_out(candidates, FRAME_IDS, unusable)
    held_out = selection.held_out
    record: dict[str, Any] = {
        'tool': 'util.sim_realism.sim_realism_rings_edge_on_heldout',
        'max_elevation_deg': MAX_ELEVATION_DEG,
        'sequence_gap_s': SEQUENCE_GAP_S,
        'held_out_size': HELD_OUT_SIZE,
        'high_phase_deg': HIGH_PHASE_DEG,
        'rows_scanned': rows,
        'candidates': len(candidates),
        'sequences': len(runs),
        'held_out': [asdict(c) | {'lit': c.lit} for c in held_out],
        'left_out': [asdict(c) for c in selection.left_out],
    }
    with args.out.open('w') as out:
        out.write(json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + '\n')
    print(
        json.dumps({k: v for k, v in record.items() if k not in ('held_out', 'left_out')}, indent=1)
    )
    for c in held_out:
        print(c)


if __name__ == '__main__':
    main()
