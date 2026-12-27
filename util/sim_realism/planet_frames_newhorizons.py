"""Read New Horizons LORRI frames of Jupiter from the PDS3 metadata tables.

New Horizons imaged Jupiter from 2007 January to June.  The volume ``NHJULO_2001`` holds
the level 2 (``sci``) products of those frames, with a Jupiter summary table, a PDS3
index, and a supplemental PDS3 index that gives each frame's exposure and binning.  LORRI
has no filter, so every frame's filter is ``PANCHROMATIC``.  A frame is 1,024 pixels wide
in 1 by 1 binning and 256 in 4 by 4.  The archive's level 2 product is calibrated, and its
I/F conversion is carried by the product's header, which these tables do not give.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from filecache import FCPath
from util.sim_realism.planet_frames import EQUATORIAL_RADIUS_KM, PlanetFrame, read_table

__all__ = ['read_lorri_frames']

_VOLUMES = ['NHJULO_2001']
_FULL_FRAME_PX = 1024
_BINNING_FACTOR = {'1x1': 1, '4x4': 4}
_INDEX_COLUMNS = ['FILE_SPECIFICATION_NAME', 'START_TIME']
_SUPPLEMENT_COLUMNS = ['FILE_SPECIFICATION_NAME', 'BINNING_MODE', 'EXPOSURE_DURATION']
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
    """The image ID of a file specification, ``lor_0030598439_0x630_sci`` for its label."""
    return str(spec).strip().split('/')[-1].split('.')[0]


def read_lorri_frames(metadata_root: str | Path | FCPath, body: str) -> list[PlanetFrame]:
    """Read the LORRI frames of a planet from its summary table and PDS3 indexes.

    Parameters:
        metadata_root: The PDS3 ``metadata`` directory.
        body: The planet, ``'JUPITER'``.

    Returns:
        One frame for each image listed by the summary table with valid geometry and a
        binning of 1 by 1 or 4 by 4.  The calibration is ``'dn_product'``.
    """
    out: list[PlanetFrame] = []
    for volume in _VOLUMES:
        directory = FCPath(metadata_root) / 'NHxxLO_xxxx' / volume
        summary = read_table(directory / f'{volume}_{body.lower()}_summary.lbl', _SUMMARY_COLUMNS)
        index = read_table(directory / f'{volume}_index.lbl', _INDEX_COLUMNS)
        supplement = read_table(directory / f'{volume}_supplemental_index.lbl', _SUPPLEMENT_COLUMNS)
        times = {
            _stem(spec): str(index.column_values['START_TIME'][row]).strip()
            for row, spec in enumerate(index.column_values['FILE_SPECIFICATION_NAME'])
        }
        sv = supplement.column_values
        sm = supplement.column_masks
        extra = {
            _stem(spec): (
                str(sv['BINNING_MODE'][row]).strip(),
                None if sm['EXPOSURE_DURATION'][row] else float(sv['EXPOSURE_DURATION'][row]),
            )
            for row, spec in enumerate(sv['FILE_SPECIFICATION_NAME'])
        }
        values = summary.column_values
        masks = summary.column_masks
        for row, spec in enumerate(values['FILE_SPECIFICATION_NAME']):
            image = _stem(spec)
            if image not in extra or str(values['TARGET_NAME'][row]).strip() != body:
                continue
            binning, exposure = extra[image]
            if binning not in _BINNING_FACTOR:
                continue
            if any(masks[c][row] for c in _SUMMARY_COLUMNS[2:]):
                continue
            resolution = float(values['CENTER_RESOLUTION'][row])
            if not resolution > 0.0 or not np.isfinite(resolution):
                continue
            out.append(
                PlanetFrame(
                    mission='NHLORRI',
                    body=body,
                    image_id=image,
                    volume=volume,
                    camera=f'LORRI {binning}',
                    filter_name='PANCHROMATIC',
                    time=times.get(image, ''),
                    exposure_s=exposure,
                    phase_deg=float(values['CENTER_PHASE_ANGLE'][row]),
                    radius_px=EQUATORIAL_RADIUS_KM[body] / resolution,
                    frame_px=_FULL_FRAME_PX // _BINNING_FACTOR[binning],
                    min_incidence_deg=float(values['MINIMUM_INCIDENCE_ANGLE'][row]),
                    max_incidence_deg=float(values['MAXIMUM_INCIDENCE_ANGLE'][row]),
                    min_emission_deg=float(values['MINIMUM_EMISSION_ANGLE'][row]),
                    max_emission_deg=float(values['MAXIMUM_EMISSION_ANGLE'][row]),
                    calibration='dn_product',
                )
            )
    return out
