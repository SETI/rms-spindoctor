"""Build the simulator's Voyager ISS reseau position tables on the GEOMED grid.

Usage::

    python -m util.reseau.build_reseau_positions [--per-camera 40] [--out-dir DIR]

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
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import scipy.interpolate
from util.star_photometry.voyager_iss_star_limits import voyager_frames

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / 'src/spindoctor/sim/instruments/reseau'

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


def main() -> None:
    """Write the four tables and print the record of frames and spreads."""
    parser = argparse.ArgumentParser(description=__doc__.split('\n', 1)[0])
    parser.add_argument('--per-camera', type=int, default=40)
    parser.add_argument('--out-dir', type=Path, default=OUT_DIR)
    args = parser.parse_args()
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
