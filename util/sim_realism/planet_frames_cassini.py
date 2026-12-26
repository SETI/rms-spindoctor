"""Read Cassini ISS frames of a giant planet from the PDS3 metadata tables.

Cassini imaged Jupiter on its flyby, from 2000 October to 2001 March, and the narrow-angle
and wide-angle cameras returned 1,024 by 1,024 pixel frames in full-frame mode.  The cruise
volumes ``COISS_1001`` to ``COISS_1007`` hold those frames, each with a Jupiter summary table
beside its index.  The archive carries a calibrated product of every frame under
``calibrated/``.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from filecache import FCPath
from util.sim_realism.planet_frames import EQUATORIAL_RADIUS_KM, PlanetFrame, read_table

__all__ = ['read_cassini_frames']

_VOLUMES = [f'COISS_{number}' for number in range(1001, 1008)]
_FRAME_PX = 1024
_INDEX_COLUMNS = [
    'FILE_SPECIFICATION_NAME',
    'INSTRUMENT_ID',
    'INSTRUMENT_MODE_ID',
    'FILTER_NAME',
    'EXPOSURE_DURATION',
    'START_TIME',
]
_SUMMARY_COLUMNS = [
    'FILE_SPECIFICATION_NAME',
    'TARGET_NAME',
    'CENTER_RESOLUTION',
    'CENTER_PHASE_ANGLE',
    'MINIMUM_INCIDENCE_ANGLE',
    'MAXIMUM_INCIDENCE_ANGLE',
    'MINIMUM_EMISSION_ANGLE',
    'MAXIMUM_EMISSION_ANGLE',
]


def _stem(spec: object) -> str:
    """The image ID of a file specification, ``W1313632011_1`` for ``.../W1313632011_1.LBL``."""
    return str(spec).strip().split('/')[-1].split('.')[0]


def _iso(day_of_year_time: str) -> str:
    """An ISO calendar time from the index's day-of-year time, ``2000-275T08:43:15.492``."""
    return datetime.strptime(day_of_year_time, '%Y-%jT%H:%M:%S.%f').isoformat()


def read_cassini_frames(metadata_root: str | Path | FCPath, body: str) -> list[PlanetFrame]:
    """Read the Cassini ISS full-frame images of a planet from its summary and index tables.

    Parameters:
        metadata_root: The PDS3 ``metadata`` directory.
        body: The planet, ``'JUPITER'``.

    Returns:
        One frame for each full-frame image the summary table lists with valid geometry.  The
        filter is the filters of the two wheels joined by ``+``.  The frame is
        ``'iof_product'`` because the archive's calibrated product is in I/F.
    """
    out: list[PlanetFrame] = []
    for volume in _VOLUMES:
        directory = FCPath(metadata_root) / 'COISS_1xxx' / volume
        label = directory / f'{volume}_{body.lower()}_summary.lbl'
        if not label.exists():
            continue
        summary = read_table(label, _SUMMARY_COLUMNS)
        index = read_table(directory / f'{volume}_index.lbl', _INDEX_COLUMNS)
        iv = index.column_values
        im = index.column_masks
        info: dict[str, dict[str, Any]] = {}
        for row, spec in enumerate(iv['FILE_SPECIFICATION_NAME']):
            if str(iv['INSTRUMENT_MODE_ID'][row]).strip() != 'FULL':
                continue
            info[_stem(spec)] = {
                'camera': str(iv['INSTRUMENT_ID'][row]).strip(),
                'filter': '+'.join(str(x).strip() for x in iv['FILTER_NAME'][row]),
                'time': '' if im['START_TIME'][row] else _iso(str(iv['START_TIME'][row]).strip()),
                'exposure': None
                if im['EXPOSURE_DURATION'][row]
                else float(iv['EXPOSURE_DURATION'][row]) / 1000.0,
            }
        values = summary.column_values
        masks = summary.column_masks
        for row, spec in enumerate(values['FILE_SPECIFICATION_NAME']):
            image = _stem(spec)
            if image not in info or str(values['TARGET_NAME'][row]) != body:
                continue
            if any(masks[c][row] for c in _SUMMARY_COLUMNS[2:]):
                continue
            resolution = float(values['CENTER_RESOLUTION'][row])
            if not resolution > 0.0 or not np.isfinite(resolution):
                continue
            got = info[image]
            out.append(
                PlanetFrame(
                    mission='COISS',
                    body=body,
                    image_id=image,
                    volume=volume,
                    camera=got['camera'],
                    filter_name=got['filter'],
                    time=got['time'],
                    exposure_s=got['exposure'],
                    phase_deg=float(values['CENTER_PHASE_ANGLE'][row]),
                    radius_px=EQUATORIAL_RADIUS_KM[body] / resolution,
                    frame_px=_FRAME_PX,
                    min_incidence_deg=float(values['MINIMUM_INCIDENCE_ANGLE'][row]),
                    max_incidence_deg=float(values['MAXIMUM_INCIDENCE_ANGLE'][row]),
                    min_emission_deg=float(values['MINIMUM_EMISSION_ANGLE'][row]),
                    max_emission_deg=float(values['MAXIMUM_EMISSION_ANGLE'][row]),
                    calibration='iof_product',
                )
            )
    return out
