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
reduced to the frame whose observer lies nearest the plane.  The held-out set takes from
those, for each combination of phase bin and lit or unlit face, the first :data:`PER_BIN`
sequences in order of clock count.  A rendered image takes part in the choice of none.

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
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from filecache import FCPath

__all__ = [
    'Candidate',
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
MAIN_RING_KM = (74500.0, 140240.0)
# Frames whose clock counts differ by less than this many seconds belong to one sequence.
SEQUENCE_GAP_S = 3600
# The phase bins, in degrees, and the number of sequences that each bin and face contributes.
PHASE_BINS_DEG = ((0.0, 60.0), (60.0, 120.0), (120.0, 150.0), (150.0, 180.0))
PER_BIN = 2

_FIRST_VOLUME = 2001
_LAST_VOLUME = 2116
_READS_IN_FLIGHT = 4
_METADATA = 'metadata/COISS_2xxx'
_RESULTS_ROOT = Path(__file__).parent / 'realism_results'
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


def select_held_out(candidates: list[Candidate], excluded: Sequence[str]) -> list[Candidate]:
    """Choose the held-out frames from the candidates.

    Parameters:
        candidates: The candidates, sorted by clock count.
        excluded: The image IDs of the frames that the held-out set must stay clear of.

    Returns:
        The frames: for each phase bin and face, the first :data:`PER_BIN` sequences in
        clock order, each as its frame nearest the ring plane.  A sequence that holds or
        lies within a gap of the six frames is left out.
    """
    six = [int(frame_id[1:11]) for frame_id in excluded]
    best = []
    for run in sequences_of(candidates):
        near_six = any(
            run[0].clock - SEQUENCE_GAP_S < c < run[-1].clock + SEQUENCE_GAP_S for c in six
        )
        if not near_six:
            best.append(min(run, key=lambda c: c.max_abs_obs_elev_deg))
    chosen: list[Candidate] = []
    for low, high in PHASE_BINS_DEG:
        for lit in (True, False):
            matching = [c for c in best if low <= c.phase_deg < high and c.lit == lit]
            chosen.extend(matching[:PER_BIN])
    return chosen


def held_out_ids(path: Path = DEFAULT_RECORD) -> list[str]:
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
        largest ratio.  A frame that gave no ratio is left out of the band.
    """
    ratios = [e['sim_over_real'] for e in frames.values() if e.get('sim_over_real') is not None]
    return {
        'n_measured': len(ratios),
        'n_frames': len(frames),
        **{
            key: [min(r[key] for r in ratios), max(r[key] for r in ratios)]
            for key in ('z_km', 'peak')
            if ratios
        },
    }


def _ratio_cell(value: float, band: list[float] | None) -> str:
    """Format a ratio, with an asterisk when it lies outside the band."""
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
        geometry, ratio = entry.get('geometry'), entry['sim_over_real']
        if geometry is None:
            columns = [f'``{frame_id}``', 'not read', 'not read', 'not measured', 'not measured']
        else:
            face = 'lit' if geometry['obs_elev_deg'] * geometry['sun_elev_deg'] > 0 else 'unlit'
            cells = ['not measured'] * 2
            if ratio is not None:
                cells = [_ratio_cell(ratio[key], band.get(key)) for key in ('z_km', 'peak')]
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
    if 'z_km' in band:
        parts.append(
            f'The band over the {band["n_measured"]} measured held-out frames: Z ratio '
            f'{band["z_km"][0]:.3g} to {band["z_km"][1]:.3g}, peak ratio '
            f'{band["peak"][0]:.3g} to {band["peak"][1]:.3g}.'
        )
    return '\n\n'.join(parts) + '\n'


def main() -> None:
    """Search the geometry tables and write the held-out record."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out', type=Path, default=DEFAULT_RECORD, help='where to write')
    args = parser.parse_args()
    # Imported here, since the tool imports this module and loads the SPICE and OOPS stack.
    from util.sim_realism.sim_realism_rings_edge_on import FRAME_IDS

    candidates, rows = find_candidates(FRAME_IDS)
    runs = sequences_of(candidates)
    held_out = select_held_out(candidates, FRAME_IDS)
    record: dict[str, Any] = {
        'tool': 'util.sim_realism.sim_realism_rings_edge_on_heldout',
        'max_elevation_deg': MAX_ELEVATION_DEG,
        'sequence_gap_s': SEQUENCE_GAP_S,
        'phase_bins_deg': PHASE_BINS_DEG,
        'per_bin': PER_BIN,
        'rows_scanned': rows,
        'candidates': len(candidates),
        'sequences': len(runs),
        'held_out': [asdict(c) | {'lit': c.lit} for c in held_out],
        'candidates_by_phase_bin': {
            f'{low:g}-{high:g}': sum(1 for c in candidates if low <= c.phase_deg < high)
            for low, high in PHASE_BINS_DEG
        },
        'sequences_by_phase_bin_and_face': {
            f'{low:g}-{high:g} {"lit" if lit else "unlit"}': sum(
                1 for run in runs if low <= run[0].phase_deg < high and run[0].lit == lit
            )
            for low, high in PHASE_BINS_DEG
            for lit in (True, False)
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + '\n')
    print(json.dumps({k: v for k, v in record.items() if k != 'held_out'}, indent=1))
    for c in held_out:
        print(c)


if __name__ == '__main__':
    main()
