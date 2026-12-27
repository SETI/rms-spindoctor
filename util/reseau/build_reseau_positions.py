"""Build the simulator's Voyager ISS reseau position tables on the GEOMED grid.

Usage::

    python -m util.reseau.build_reseau_positions [--per-camera 40] [--out-dir DIR]
    python -m util.reseau.build_reseau_positions --check-extension

Each Voyager frame's archive products include ``*_RESLOC.TAB`` (the 202 reseau marks
located in the raw 800 x 800 frame: mark number, line, sample, and a repeat of the
mark number, one-based) and ``*_GEOMA.TAB`` (the tiepoints that carry the raw frame
onto the 1000 x 1000 GEOMED grid read by the navigator: row number, GEOMED line and
sample, raw line and sample, one-based).  Both files lack a PDS3 table label (the
labels beside them describe the source VICAR files), so both are read as plain
comma-separated text.

A camera's marks sit at one place on its faceplate, so the same mark falls at the same
place on every GEOMED frame of that camera.  For each of the four cameras this takes
the GEOMED frames of the star-field cohort (``voyager_frames`` in
``util/star_photometry/voyager_iss_star_limits.py``, with the camera's frames spaced
evenly through the index and at most ``--per-camera`` of them), maps each frame's marks
through its tiepoints (piecewise linear over the tiepoints' triangulation, exact at a
tiepoint), and takes each mark's median over the frames.  The table written for a
camera is ``src/spindoctor/sim/instruments/reseau/<camera>.csv``: one row per mark,
numbered as the archive numbers them, with the GEOMED array-index ``v_px`` and
``u_px`` (zero-based, pixel centers at integers), then the mark's median position in the
raw 800 x 800 frame, ``raw_v_px`` and ``raw_u_px`` (the same indexing).  The two positions
of each mark anchor the simulator's resample between the raw and GEOMED grids.  The program prints
the frames read and each camera's spread of the marks about their medians.

``--check-extension`` measures how far the archive's GEOMED frames are filled beyond the
marks' hull, the region extended by the simulator's map with a thin-plate spline
(:func:`spindoctor.sim.render.raw_grid.raw_grid_map`).  For each camera, over the same
evenly spaced frames, it reads each ``*_GEOMED.IMG`` and records the width of the fill at
each edge: the number of lines at the edge that each hold a single value.  It compares the
covered area of the simulator's map with those widths.  On the frames whose raw calibrated
product is lit at its edges (at least 90% of the pixels of the outer three lines nonzero),
it also counts two sets of pixels outside the frame's own tiepoint hull: the pixels filled
by the archive that the hull alone would leave uncovered, and the pixels misclassified by
the spline map.  The record is written to ``util/reseau/results/extension_check.json``.
The record also holds each camera's white-noise factor: the standard deviation of a
unit-variance white-noise raw frame resampled through the map (the mean over 8 frames),
measured over the map's covered area 100 pixels in from the edges.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pdsparser
import scipy.interpolate
from util.star_photometry.voyager_iss_star_limits import voyager_frames
from util.vgiss_dn_scale.measure_dn_scale import _read

from spindoctor.sim.render.raw_grid import raw_grid_map, resample_to_geomed

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / 'src/spindoctor/sim/instruments/reseau'
CHECK_PATH = REPO / 'util/reseau/results/extension_check.json'

#: The spacecraft digit and the camera name carried by the star-field frames, per entry.
CAMERAS = {
    'vgiss_1_nac': ('1', 'NAC'),
    'vgiss_1_wac': ('1', 'WAC'),
    'vgiss_2_nac': ('2', 'NAC'),
    'vgiss_2_wac': ('2', 'WAC'),
}


def frame_marks(geomed_path: str) -> np.ndarray | None:
    """Return one frame's reseau marks on the GEOMED grid.

    Parameters:
        geomed_path: The frame's ``*_GEOMED.IMG`` path.

    Returns:
        A ``(202, 5)`` array of mark number, GEOMED array-index line and sample (NaN
        for a mark outside the tiepoints' mesh), and the raw array-index line and sample,
        or None when a table is missing.
    """
    reseau_path = Path(geomed_path.replace('_GEOMED.IMG', '_RESLOC.TAB'))
    geoma_path = Path(geomed_path.replace('_GEOMED.IMG', '_GEOMA.TAB'))
    if not (reseau_path.exists() and geoma_path.exists()):
        return None
    marks = np.loadtxt(reseau_path, delimiter=',')
    ties = np.unique(np.loadtxt(geoma_path, delimiter=',')[:, 1:5], axis=0)
    mapping = scipy.interpolate.LinearNDInterpolator(ties[:, 2:4], ties[:, 0:2])
    mapped = mapping(marks[:, 1:3]) - 1.0
    return np.column_stack([marks[:, 0], mapped, marks[:, 1:3] - 1.0])


def build(holdings: Path, per_camera: int) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    """Measure every camera's mark positions.

    Parameters:
        holdings: The PDS3 holdings root.
        per_camera: The most frames read per camera.

    Returns:
        The tables (camera to a ``(marks, 3)`` array of number, line, sample) and the
        record of frames and spreads.
    """
    tables: dict[str, np.ndarray] = {}
    record: dict[str, object] = {}
    for name, (spacecraft, camera) in CAMERAS.items():
        frames = [
            f
            for f in voyager_frames(holdings, None, spacecraft=spacecraft)
            if f.camera == camera and Path(f.path.replace('_GEOMED.IMG', '_GEOMA.TAB')).exists()
        ]
        frames.sort(key=lambda f: f.image_id)
        picks = np.unique(np.linspace(0, len(frames) - 1, per_camera).round().astype(int))
        stacks: list[np.ndarray] = []
        used: list[str] = []
        for index in picks:
            marks = frame_marks(frames[index].path)
            if marks is not None and marks.shape[0] == 202:
                stacks.append(marks)
                used.append(frames[index].image_id)
        cube = np.stack(stacks)
        numbers = cube[0, :, 0]
        if not np.all(cube[:, :, 0] == numbers):
            raise ValueError(f'{name}: mark numbers differ between frames')
        positions = np.nanmedian(cube[:, :, 1:3], axis=0)
        raw_positions = np.median(cube[:, :, 3:5], axis=0)
        offset = np.hypot(*(cube[:, :, 1:3] - positions).transpose(2, 0, 1))
        raw_offset = np.hypot(*(cube[:, :, 3:5] - raw_positions).transpose(2, 0, 1))
        tables[name] = np.column_stack([numbers, positions, raw_positions])
        record[name] = {
            'frames': used,
            'marks_off_mesh_per_frame_max': int(np.isnan(cube[:, :, 1]).sum(axis=1).max()),
            'marks_never_on_mesh': int(np.isnan(positions[:, 0]).sum()),
            'offset_px_median': float(np.nanmedian(offset)),
            'offset_px_p95': float(np.nanpercentile(offset, 95)),
            'offset_px_max': float(np.nanmax(offset)),
            'raw_offset_px_median': float(np.median(raw_offset)),
            'raw_offset_px_p95': float(np.percentile(raw_offset, 95)),
            'raw_offset_px_max': float(raw_offset.max()),
        }
    return tables, record


def _line_widths(lines: np.ndarray, *, lost: str) -> list[int]:
    """The number of border lines at each edge of a 2-D array.

    A border line holds a single value (``lost='constant'``) or does not hold any covered
    pixel (``lost='uncovered'``).

    Parameters:
        lines: The frame (``lost='constant'``) or the covered mask (``lost='uncovered'``).
        lost: Which test marks a line as part of the border.

    Returns:
        The widths at the top, bottom, left, and right edges.
    """

    def is_border(line: np.ndarray) -> bool:
        return bool(np.ptp(line) == 0) if lost == 'constant' else not bool(line.any())

    widths = []
    for edge in (lines, lines[::-1], lines.T, lines.T[::-1]):
        count = 0
        while count < edge.shape[0] and is_border(edge[count]):
            count += 1
        widths.append(count)
    return widths


def _read_geomed(path: str) -> np.ndarray:
    """One ``*_GEOMED.IMG`` frame as 16-bit integers."""
    label = pdsparser.PdsLabel.from_file(path.replace('.IMG', '.LBL'))
    image = label['IMAGE']
    offset = (int(label['^IMAGE_offset']) - 1) * int(label['RECORD_BYTES'])
    shape = (int(image['LINES']), int(image['LINE_SAMPLES']))
    return np.fromfile(path, dtype='<i2', offset=offset, count=shape[0] * shape[1]).reshape(shape)


def check_extension(holdings: Path, per_camera: int) -> dict[str, object]:
    """Compare the simulator's covered area with the archive's filled area, per camera.

    Parameters:
        holdings: The PDS3 holdings root.
        per_camera: The most frames read per camera.

    Returns:
        The record: per camera, the frames read, the real fill widths per edge (median,
        minimum, and maximum over frames), the simulator map's uncovered widths, and, on the lit
        frames, the pixels outside the tiepoints' hull and the number of them that the
        hull-only map and the spline map each misclassify.
    """
    record: dict[str, object] = {}
    gv, gu = np.mgrid[0:1000, 0:1000].astype(np.float64)
    points = np.column_stack([gv.ravel(), gu.ravel()])
    for name, (spacecraft, camera) in CAMERAS.items():
        frames = [
            f
            for f in voyager_frames(holdings, None, spacecraft=spacecraft)
            if f.camera == camera and Path(f.path.replace('_GEOMED.IMG', '_GEOMA.TAB')).exists()
        ]
        frames.sort(key=lambda f: f.image_id)
        picks = np.unique(np.linspace(0, len(frames) - 1, per_camera).round().astype(int))
        widths: list[list[int]] = []
        constant_rows: list[int] = []
        hull_wrong: list[int] = []
        spline_wrong: list[int] = []
        outside_count: list[int] = []
        for index in picks:
            path = frames[index].path
            frame = _read_geomed(path)
            widths.append(_line_widths(frame, lost='constant'))
            constant_rows.append(int(sum(np.ptp(row) == 0 for row in frame[1:-1])))
            geoma = np.loadtxt(path.replace('_GEOMED.IMG', '_GEOMA.TAB'), delimiter=',')
            ties = np.unique(geoma[:, 1:5], axis=0)
            calib = _read(Path(path).parent, Path(path).name[:8], 'CALIB')
            edges = [
                calib[:3, 100:700],
                calib[-3:, 100:700],
                calib[100:700, :3],
                calib[100:700, -3:],
            ]
            if min(float(np.mean(e != 0)) for e in edges) < 0.9:
                continue
            geo, raw = ties[:, 0:2] - 1.0, ties[:, 2:4] - 1.0
            hull = scipy.interpolate.LinearNDInterpolator(geo, raw)(points)
            outside = np.isnan(hull[:, 0])
            filled = (frame != 0).ravel()[outside]
            spline = scipy.interpolate.RBFInterpolator(geo, raw, kernel='thin_plate_spline')(
                points[outside]
            )
            covered = np.all((spline >= 0.0) & (spline <= 799.0), axis=1)
            outside_count.append(int(outside.sum()))
            hull_wrong.append(int(filled.sum()))
            spline_wrong.append(int((covered != filled).sum()))
        table = np.array(widths)
        sim = raw_grid_map(name, 800, 1000)
        sim_widths = _line_widths(sim.covered, lost='uncovered')
        noise_rng = np.random.default_rng(1709)
        inner = sim.covered.copy()
        inner[:100] = inner[-100:] = False
        inner[:, :100] = inner[:, -100:] = False
        white_noise_sigma = [
            float(
                resample_to_geomed(noise_rng.standard_normal((800, 800)), sim, fill=0.0)[
                    inner
                ].std()
            )
            for _ in range(8)
        ]
        record[name] = {
            'frames': len(widths),
            'white_noise_factor': float(np.mean(white_noise_sigma)),
            'lit_frames': len(spline_wrong),
            'real_fill_width_px': {
                edge: {
                    'median': float(np.median(table[:, i])),
                    'min': int(table[:, i].min()),
                    'max': int(table[:, i].max()),
                }
                for i, edge in enumerate(('top', 'bottom', 'left', 'right'))
            },
            'real_constant_rows_median': float(np.median(constant_rows)),
            'sim_uncovered_width_px': dict(
                zip(('top', 'bottom', 'left', 'right'), sim_widths, strict=True)
            ),
            'sim_constant_rows': int((~sim.covered[1:-1].any(axis=1)).sum()),
            'outside_hull_pixels_median': float(np.median(outside_count))
            if outside_count
            else None,
            'hull_only_wrong_median': float(np.median(hull_wrong)) if hull_wrong else None,
            'spline_wrong_median': float(np.median(spline_wrong)) if spline_wrong else None,
        }
    return record


def main() -> None:
    """Write the four tables and print the record of frames and spreads."""
    parser = argparse.ArgumentParser(description=__doc__.split('\n', 1)[0])
    parser.add_argument('--per-camera', type=int, default=40)
    parser.add_argument('--out-dir', type=Path, default=OUT_DIR)
    parser.add_argument('--check-extension', action='store_true')
    args = parser.parse_args()
    if args.check_extension:
        result = check_extension(Path(os.environ['PDS3_HOLDINGS_DIR']), args.per_camera)
        CHECK_PATH.parent.mkdir(parents=True, exist_ok=True)
        CHECK_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
        print(json.dumps(result, indent=2, sort_keys=True))
        return
    tables, record = build(Path(os.environ['PDS3_HOLDINGS_DIR']), args.per_camera)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        np.savetxt(
            args.out_dir / f'{name}.csv',
            table,
            delimiter=',',
            header='mark,v_px,u_px,raw_v_px,raw_u_px',
            comments='',
            fmt=['%d', '%.2f', '%.2f', '%.2f', '%.2f'],
        )
    print(json.dumps(record, indent=2))


if __name__ == '__main__':
    main()
