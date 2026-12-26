"""Read Voyager ISS frames of a giant planet from the PDS3 metadata tables.

Voyager 1 and 2 imaged Jupiter, and Voyager 2 imaged Uranus and Neptune.  Each planet's
archive volumes (``VGISS_5xxx`` for Jupiter, ``VGISS_7xxx`` for Uranus, ``VGISS_8xxx`` for
Neptune) end in a volume whose index and summary tables cover every frame of the planet:
``VGISS_5999``, ``VGISS_7999``, and ``VGISS_8999``.  The summary table is keyed by the RAW
product of each frame, and the index lists each frame's CALIB, CLEANED, GEOMA, and GEOMED
products.  A frame with a CALIB product has the archive's I/F calibration.  Both cameras
return an 800 by 800 pixel frame.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from filecache import FCPath
from util.sim_realism.planet_frames import EQUATORIAL_RADIUS_KM, PlanetFrame, read_table

__all__ = ['read_voyager_frames']

_VOLUMES = {
    'JUPITER': 'VGISS_5xxx/VGISS_5999',
    'URANUS': 'VGISS_7xxx/VGISS_7999',
    'NEPTUNE': 'VGISS_8xxx/VGISS_8999',
}
_FRAME_PX = 800
# The index names the spacecraft in ``SPACECRAFT_NAME`` for Jupiter's volumes and in
# ``INSTRUMENT_HOST_NAME`` for the other planets'.
_HOST_COLUMN = {
    'JUPITER': 'SPACECRAFT_NAME',
    'URANUS': 'INSTRUMENT_HOST_NAME',
    'NEPTUNE': 'INSTRUMENT_HOST_NAME',
}
_INDEX_COLUMNS = [
    'FILE_SPECIFICATION_NAME',
    'INSTRUMENT_NAME',
    'FILTER_NAME',
    'EXPOSURE_DURATION',
    'IMAGE_TIME',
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
_CAMERAS = {'NARROW ANGLE CAMERA': 'ISSNA', 'WIDE ANGLE CAMERA': 'ISSWA'}


def _stem(spec: Any) -> str:
    """The image ID of a product's file specification, ``C0896631`` for ``.../C0896631_RAW.LBL``."""
    return str(spec).strip().split('/')[-1].split('_')[0]


def read_voyager_frames(metadata_root: str | Path | FCPath, body: str) -> list[PlanetFrame]:
    """Read the Voyager ISS frames of a planet from its summary and index tables.

    Parameters:
        metadata_root: The PDS3 ``metadata`` directory.
        body: The planet, ``'JUPITER'``, ``'URANUS'``, or ``'NEPTUNE'``.

    Returns:
        One frame for each image the summary table lists with a valid resolution, phase, and
        incidence and emission ranges.  The camera is the spacecraft and the camera together
        (``VG2 ISSNA``).  The frame is ``'iof_product'`` when the index lists a CALIB product
        for the image and ``'raw_only'`` otherwise.  The exposure and time are those of the
        index.
    """
    directory = FCPath(metadata_root) / _VOLUMES[body]
    volume = _VOLUMES[body].split('/')[-1]
    lowered = body.lower()
    summary = read_table(directory / f'{volume}_{lowered}_summary.lbl', _SUMMARY_COLUMNS)
    index = read_table(directory / f'{volume}_index.lbl', [*_INDEX_COLUMNS, _HOST_COLUMN[body]])
    iv = index.column_values
    im = index.column_masks
    info: dict[str, dict[str, Any]] = {}
    calibrated: set[str] = set()
    for row, spec in enumerate(iv['FILE_SPECIFICATION_NAME']):
        image = _stem(spec)
        if str(spec).strip().endswith('_CALIB.LBL'):
            calibrated.add(image)
        if image in info:
            continue
        host = str(iv[_HOST_COLUMN[body]][row]).replace('VOYAGER ', 'VG')
        info[image] = {
            'camera': f'{host} {_CAMERAS.get(str(iv["INSTRUMENT_NAME"][row]), "?")}',
            'filter': str(iv['FILTER_NAME'][row]).strip(),
            'time': str(iv['IMAGE_TIME'][row]).strip(),
            'exposure': None
            if im['EXPOSURE_DURATION'][row]
            else float(iv['EXPOSURE_DURATION'][row]),
        }
    values = summary.column_values
    masks = summary.column_masks
    out: list[PlanetFrame] = []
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
                mission='VGISS',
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
                calibration='iof_product' if image in calibrated else 'raw_only',
            )
        )
    return out
