"""Read and measure Cassini ISS frames of a giant planet from the PDS3 holdings.

Cassini imaged Jupiter on its flyby, and the narrow-angle and wide-angle cameras returned
1,024 by 1,024 pixel frames in full-frame mode.  The cruise volumes ``COISS_1001`` to
``COISS_1007`` hold those frames, from 2000 October to 2002 May, each with a Jupiter
summary table beside its PDS3 index.  The archive carries a calibrated product of every
frame in its ``calibrated`` tree, beside the ``volumes`` tree, under the same path with
``_CALIB`` added to the file name.  The calibrated product is in I/F, made by CISSCAL.

The PDS3 index gives each frame's ``DATA_CONVERSION_TYPE``.  An ``8LSB`` frame keeps only
the low 8 bits of each 12-bit value, so a bright pixel wraps around to a low value instead
of reaching the full scale.  Its saturated pixels cannot be found, and
:func:`read_cassini_frames` leaves it out, as the star photometry leaves it out.

:func:`measure_cassini_frame` reads the calibrated product through ``ObsCassiniISS``.  It
takes the saturated pixels from the raw product, in 12-bit DN: a ``12BIT`` frame as
stored, and a ``TABLE`` frame through the inverse of the camera's 12-to-8-bit lookup
table, published in the calibration volume.  A pixel is saturated at the frame's
saturation level, which depends on the camera, the gain state, and the readout mode
(``ObsCassiniISS.saturation_level``).  In a full frame at 95 electrons per DN the full
well fills below the 12-bit ceiling, at 1,500 DN in the narrow-angle camera and 1,150 DN
in the wide-angle camera.  At the other gain states the level is the 12-bit ceiling, 4,095
DN.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from filecache import FCPath
from scipy.ndimage import binary_dilation
from util.sim_realism.disc_masks import (
    DiscMeasurement,
    backplane_degrees,
    backplane_mask,
    moon_candidates,
    moon_masks,
)
from util.sim_realism.disc_profile import locate_disc_pixels
from util.sim_realism.planet_frames import EQUATORIAL_RADIUS_KM, PlanetFrame, read_table

from spindoctor.support.image_class import missing_data_marker, missing_data_mask

__all__ = ['measure_cassini_frame', 'read_cassini_frames']

_VOLUME_SET = 'COISS_1xxx'
_VOLUMES = [f'COISS_{number}' for number in range(1001, 1008)]
_FRAME_PX = 1024
_OBSERVER = 'CASSINI'
_INDEX_COLUMNS = [
    'FILE_SPECIFICATION_NAME',
    'INSTRUMENT_ID',
    'INSTRUMENT_MODE_ID',
    'DATA_CONVERSION_TYPE',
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
    """A file specification's image ID: ``W1313632011_1`` for ``W1313632011_1.LBL``."""
    return str(spec).strip().split('/')[-1].split('.')[0]


def _iso(day_of_year_time: str) -> str:
    """An ISO time from a PDS3 index's day-of-year time, ``2000-275T08:43:15.492``."""
    return datetime.strptime(day_of_year_time, '%Y-%jT%H:%M:%S.%f').isoformat()


def read_cassini_frames(metadata_root: str | Path | FCPath, body: str) -> list[PlanetFrame]:
    """Read a planet's Cassini ISS full frames from its summary table and PDS3 index.

    Parameters:
        metadata_root: The PDS3 ``metadata`` directory.
        body: The planet, ``'JUPITER'``.

    Returns:
        One frame for each full frame listed by the summary table with valid geometry,
        except an ``8LSB`` frame, whose saturated pixels cannot be found.  The filter is
        the filters of the two wheels joined by ``+``.  The frame's calibration is
        ``'iof_product'`` because the archive's calibrated product is in I/F.  Its
        ``product`` is the raw image's path under the ``volumes`` directory.
    """
    out: list[PlanetFrame] = []
    for volume in _VOLUMES:
        directory = FCPath(metadata_root) / _VOLUME_SET / volume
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
            if str(iv['DATA_CONVERSION_TYPE'][row]).strip() == '8LSB':
                continue
            info[_stem(spec)] = {
                'product': f'{_VOLUME_SET}/{volume}/' + str(spec).strip().replace('.LBL', '.IMG'),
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
                    product=got['product'],
                )
            )
    return out


def measure_cassini_frame(frame: PlanetFrame, volumes: Path) -> DiscMeasurement:
    """Load a Cassini frame, mask it, and select the pixels of its Minnaert fit.

    The frame's calibrated product, in I/F, is read through ``ObsCassiniISS``.  The
    planet's disc, incidence, emission, and phase come from the observation's backplanes.
    Pixels are masked where a moon could cover the disc or shadow it, and where the raw
    product, in 12-bit DN, is at or above the frame's saturation level, with that mask
    dilated by one pixel.  The pixels at the camera block's missing-data marker, 0 in the
    calibrated product, are passed to the measurement as missing.

    Parameters:
        frame: The frame, with its ``product`` path.
        volumes: The PDS3 ``volumes`` directory.  The calibrated tree is its sibling.

    Returns:
        The measurement, with ``reason`` ``'moon_mask_failed'`` when the mask of a
        candidate moon cannot be calculated.
    """
    from oops.backplane import Backplane
    from util.star_photometry.cassini_iss_star_limits import LUT_PATH, decode_raw, read_lut

    from spindoctor.obs import ObsCassiniISS

    raw_path = volumes / frame.product
    calib_path = volumes.parent / 'calibrated' / frame.product.replace('.IMG', '_CALIB.IMG')
    obs = ObsCassiniISS.from_file(str(calib_path))
    iof = np.asarray(obs.data, dtype=float)
    backplane = Backplane(obs)
    body = frame.body
    inc = backplane_degrees(backplane.incidence_angle(body))
    em = backplane_degrees(backplane.emission_angle(body))
    phase = backplane_degrees(backplane.phase_angle(body))
    disc = backplane_mask(backplane.where_intercepted(body))
    front, shadow = moon_candidates(float(obs.midtime), body, _OBSERVER, EQUATORIAL_RADIUS_KM[body])
    hidden, shadowed, failed = moon_masks(backplane, body, front, shadow, disc.shape)
    if failed:
        return DiscMeasurement(
            reason='moon_mask_failed',
            if_scale=1.0,
            moons_front=tuple(front),
            moons_shadow=tuple(shadow),
            moons_failed=tuple(failed),
        )
    raw = ObsCassiniISS.from_file(str(raw_path))
    conversion = str(raw.dict['DATA_CONVERSION_TYPE']).strip()
    lut = read_lut(volumes.parent / LUT_PATH) if conversion == 'TABLE' else np.empty(0)
    dn = decode_raw(np.asarray(raw.data), conversion, lut)
    level = raw.saturation_level()
    assert level is not None  # The raw Cassini camera blocks give a saturation level.
    saturated = binary_dilation(dn >= level, iterations=1)
    pixels = locate_disc_pixels(
        iof,
        disc,
        (inc, em, phase),
        hidden=hidden,
        shadowed=shadowed,
        saturated=saturated,
        missing=missing_data_mask(iof, missing_data_marker(obs.inst_config)),
    )
    return DiscMeasurement(
        reason=None,
        pixels=pixels,
        if_scale=1.0,
        moons_front=tuple(front),
        moons_shadow=tuple(shadow),
    )
