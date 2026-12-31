"""Read and measure New Horizons LORRI frames of Jupiter from the PDS3 holdings.

New Horizons imaged Jupiter from 2007 January to June.  The volume ``NHJULO_2001`` holds
the level 2 (``sci``) products of those frames, with a Jupiter summary table, a PDS3
index, and a supplemental PDS3 index that gives each frame's exposure and binning.  LORRI
has no filter, so every frame's filter is ``PANCHROMATIC``.  A frame is 1,024 pixels wide
in 1 by 1 binning and 256 in 4 by 4.

The level 2 product is in calibrated DN: bias, smear, and flat field removed.  Its FITS
header gives ``RSOLAR``, the conversion from DN/s per pixel to the radiance of a target
with a solar spectrum at the LORRI pivot wavelength, 607.62 nm.  The SOC Instrument
Interface Control Document in the volume (``document/soc_inst_icd.pdf``, 05310-SOCINST-01,
March 2017, page 45) gives the solar flux at 1 AU at that wavelength, 176
erg/cm^2/s/Angstrom, and the conversion ``I/F = pi I r^2 / F``.  The image host attaches
that conversion, with ``RSOLAR``, to the observation as its ``I/F`` calibration.  The
Interface Control Document says to convert a count rate to radiance with ``RJUPITER`` for
a target with a spectrum like Jupiter's, so :func:`measure_lorri_frame` multiplies the
host's I/F by ``RSOLAR / RJUPITER``, both from the frame's FITS header.  The product's
quality map flags each pixel saturated in the level 1 data (flag 16,
``catalog/dataset.cat``), each pixel missing from the level 1 data (flag 32), and each
pixel of a calibration defect (any other flag).
"""

from __future__ import annotations

import math
from pathlib import Path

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

__all__ = ['measure_lorri_frame', 'read_lorri_frames']

_VOLUMES = ['NHJULO_2001']
_VOLUME_SET = 'NHxxLO_xxxx'
_OBSERVER = 'NEW HORIZONS'
_SATURATED_FLAG = 16
_SOLAR_KEYWORD = 'RSOLAR'
_JUPITER_KEYWORD = 'RJUPITER'
_MISSING_FLAG = 32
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
    """A file specification's image ID: ``lor_0030598439_0x630_sci`` for its label."""
    return str(spec).strip().split('/')[-1].split('.')[0]


def read_lorri_frames(metadata_root: str | Path | FCPath, body: str) -> list[PlanetFrame]:
    """Read the LORRI frames of a planet from its summary table and PDS3 indexes.

    Parameters:
        metadata_root: The PDS3 ``metadata`` directory.
        body: The planet, ``'JUPITER'``.

    Returns:
        One frame for each image listed by the summary table with valid geometry and a
        binning of 1 by 1 or 4 by 4.  The calibration is ``'dn_product'``, and
        ``product`` is the frame's FITS file below the ``volumes`` directory.
    """
    out: list[PlanetFrame] = []
    for volume in _VOLUMES:
        directory = FCPath(metadata_root) / _VOLUME_SET / volume
        summary = read_table(directory / f'{volume}_{body.lower()}_summary.lbl', _SUMMARY_COLUMNS)
        index = read_table(directory / f'{volume}_index.lbl', _INDEX_COLUMNS)
        supplement = read_table(directory / f'{volume}_supplemental_index.lbl', _SUPPLEMENT_COLUMNS)
        times = {
            _stem(spec): (
                ''
                if index.column_masks['START_TIME'][row]
                else str(index.column_values['START_TIME'][row]).strip()
            )
            for row, spec in enumerate(index.column_values['FILE_SPECIFICATION_NAME'])
        }
        products = {
            _stem(spec): f'{_VOLUME_SET}/{volume}/{str(spec).strip().rsplit(".", 1)[0]}.fit'
            for spec in index.column_values['FILE_SPECIFICATION_NAME']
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
                    product=products.get(image, ''),
                )
            )
    return out


def measure_lorri_frame(frame: PlanetFrame, volumes: Path) -> DiscMeasurement:
    """Load a LORRI frame, mask it, and select the pixels of its Minnaert fit.

    The frame is read through ``ObsNewHorizonsLORRI``, and its calibrated DN are converted
    to I/F by the observation's ``I/F`` calibration, made with ``RSOLAR``, times
    ``RSOLAR / RJUPITER`` from the frame's FITS header (see the module docstring).  The
    planet's disc, incidence, emission, and phase come from the observation's backplanes.
    Pixels are masked where a moon could cover the disc or shadow it, where the quality
    map flags a pixel saturated in the level 1 data (dilated by one pixel), and where it
    flags a calibration defect.  The pixels flagged as missing from the level 1 data are
    passed to the measurement as missing.

    Parameters:
        frame: The frame, with its ``product`` path.
        volumes: The PDS3 ``volumes`` directory.

    Returns:
        The measurement, with ``reason`` ``'no_if_factor'`` when the observation has no
        ``I/F`` calibration (its header lacks ``RSOLAR``) or the header lacks
        ``RJUPITER``, and ``'moon_mask_failed'`` when the mask of a candidate moon cannot
        be calculated.
    """
    from oops.backplane import Backplane

    from spindoctor.obs import ObsNewHorizonsLORRI

    obs = ObsNewHorizonsLORRI.from_file(str(volumes / frame.product))
    factors = [c.factor for c in obs.subfields['calibrations'] if c.name == 'I/F']
    header = obs.subfields.get('header_dict') or {}
    # The pipeline writes -1e32 in the header for a value not computed.
    jupiter = float(header.get(_JUPITER_KEYWORD, math.nan))
    if not factors or not jupiter > 0.0:
        return DiscMeasurement(reason='no_if_factor')
    scale = float(factors[0].vals) * float(header[_SOLAR_KEYWORD]) / jupiter
    iof = np.asarray(obs.data, dtype=float) * scale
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
            if_scale=scale,
            moons_front=tuple(front),
            moons_shadow=tuple(shadow),
            moons_failed=tuple(failed),
        )
    quality = np.asarray(obs.subfields['quality'], dtype=np.int64)
    saturated = binary_dilation((quality & _SATURATED_FLAG) != 0, iterations=1)
    saturated |= (quality & ~(_SATURATED_FLAG | _MISSING_FLAG)) != 0
    pixels = locate_disc_pixels(
        iof,
        disc,
        (inc, em, phase),
        hidden=hidden,
        shadowed=shadowed,
        saturated=saturated,
        missing=(quality & _MISSING_FLAG) != 0,
    )
    return DiscMeasurement(
        reason=None,
        pixels=pixels,
        if_scale=scale,
        moons_front=tuple(front),
        moons_shadow=tuple(shadow),
    )
