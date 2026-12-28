"""Read Galileo SSI frames of a giant planet from the PDS3 metadata tables.

The Galileo SSI volumes ``GO_0002`` to ``GO_0023`` each carry a body summary table, one
row for each body in each frame, and a PDS3 index of the frames' labels.  A planet's rows
are those whose body is the planet.  The summary gives the disc's resolution at its center
and the phase there, and masks the incidence and emission ranges when the frame does not
show the disc's lit surface.  The camera returns an 800 by 800 pixel frame in full-frame
mode.  The PDS3 index does not give the readout mode, so the width is 800 for every
frame.  The archive holds only the camera's Raw Experiment Data Records (``REDR``), which
are in DN.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from filecache import FCPath
from util.sim_realism.planet_frames import (
    EQUATORIAL_RADIUS_KM,
    PlanetFrame,
    read_table,
    time_before,
)

__all__ = ['read_galileo_frames']

_VOLUMES = [f'GO_{number:04d}' for number in range(2, 24)]
_FRAME_PX = 800
_INDEX_COLUMNS = [
    'FILE_SPECIFICATION_NAME',
    'FILTER_NAME',
    'EXPOSURE_DURATION',
    'IMAGE_TIME',
]
_SUMMARY_COLUMNS = [
    'FILE_SPECIFICATION_NAME',
    'BODY_NAME',
    'MINIMUM_CENTER_RESOLUTION',
    'MINIMUM_CENTER_PHASE_ANGLE',
    'MINIMUM_INCIDENCE_ANGLE',
    'MAXIMUM_INCIDENCE_ANGLE',
    'MINIMUM_EMISSION_ANGLE',
    'MAXIMUM_EMISSION_ANGLE',
]


def _stem(spec: object) -> str:
    """A file specification's image ID: ``C0346405900R`` for ``C0346405900R.LBL``."""
    return str(spec).strip().split('/')[-1].split('.')[0]


def read_galileo_frames(metadata_root: str | Path | FCPath, body: str) -> list[PlanetFrame]:
    """Read a planet's Galileo SSI frames from the body summary tables and PDS3 indexes.

    Parameters:
        metadata_root: The PDS3 ``metadata`` directory.
        body: The planet, ``'JUPITER'``.

    Returns:
        One frame for each summary row of the planet with valid geometry.  The exposure is
        the PDS3 index's, in seconds.  The PDS3 index's image time is the middle of the
        exposure, so the frame's ``time`` is the image time less half the exposure (empty
        when the exposure or time is unreadable).  The calibration is ``'raw_only'``,
        because the archive's product is the Raw Experiment Data Record and the
        repository has no I/F calibration of the camera.
    """
    out: list[PlanetFrame] = []
    for volume in _VOLUMES:
        directory = FCPath(metadata_root) / 'GO_0xxx' / volume
        label = directory / f'{volume}_body_summary.lbl'
        if not label.exists():
            continue
        summary = read_table(label, _SUMMARY_COLUMNS)
        index = read_table(directory / f'{volume}_index.lbl', _INDEX_COLUMNS)
        iv = index.column_values
        im = index.column_masks
        info: dict[str, dict[str, Any]] = {}
        for row, spec in enumerate(iv['FILE_SPECIFICATION_NAME']):
            exposure = (
                None
                if im['EXPOSURE_DURATION'][row]
                else float(iv['EXPOSURE_DURATION'][row]) / 1000.0
            )
            info[_stem(spec)] = {
                'filter': str(iv['FILTER_NAME'][row]).strip(),
                'time': time_before(
                    str(iv['IMAGE_TIME'][row]).strip().rstrip('Z'),
                    None if exposure is None else exposure / 2.0,
                ),
                'exposure': exposure,
            }
        values = summary.column_values
        masks = summary.column_masks
        for row, spec in enumerate(values['FILE_SPECIFICATION_NAME']):
            image = _stem(spec)
            if image not in info or str(values['BODY_NAME'][row]).strip() != body:
                continue
            if any(masks[c][row] for c in _SUMMARY_COLUMNS[2:]):
                continue
            resolution = float(values['MINIMUM_CENTER_RESOLUTION'][row])
            if not resolution > 0.0 or not np.isfinite(resolution):
                continue
            got = info[image]
            out.append(
                PlanetFrame(
                    mission='GOSSI',
                    body=body,
                    image_id=image,
                    volume=volume,
                    camera='SSI',
                    filter_name=got['filter'],
                    time=got['time'],
                    exposure_s=got['exposure'],
                    phase_deg=float(values['MINIMUM_CENTER_PHASE_ANGLE'][row]),
                    radius_px=EQUATORIAL_RADIUS_KM[body] / resolution,
                    frame_px=_FRAME_PX,
                    min_incidence_deg=float(values['MINIMUM_INCIDENCE_ANGLE'][row]),
                    max_incidence_deg=float(values['MAXIMUM_INCIDENCE_ANGLE'][row]),
                    min_emission_deg=float(values['MINIMUM_EMISSION_ANGLE'][row]),
                    max_emission_deg=float(values['MAXIMUM_EMISSION_ANGLE'][row]),
                    calibration='raw_only',
                )
            )
    return out
