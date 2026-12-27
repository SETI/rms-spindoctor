"""Read Voyager ISS frames of a giant planet from the PDS3 metadata tables.

Voyager 1 and 2 imaged Jupiter, and Voyager 2 imaged Uranus and Neptune.  Each planet's
archive volumes (``VGISS_5xxx`` for Jupiter, ``VGISS_7xxx`` for Uranus, ``VGISS_8xxx`` for
Neptune) end in a volume whose PDS3 index and summary tables cover every frame of the
planet: ``VGISS_5999``, ``VGISS_7999``, and ``VGISS_8999``.  The summary table is keyed
by the RAW product of each frame, and the PDS3 index lists each frame's CALIB, CLEANED,
GEOMA, and GEOMED products.  A frame with a CALIB product has the archive's I/F
calibration.  Both cameras return an 800 by 800 pixel frame.

The measurement loads the frame's GEOMED product, the CALIB image resampled onto a 1000 by
1000 grid without the cameras' distortion, through ``ObsVoyagerISS``, which converts the
data to I/F by the label's ``REFLECTANCE_SCALING_FACTOR`` and raises ``ValueError`` when no
label gives one; :func:`measure_voyager_frame` leaves such a frame out as ``'no_if_factor'``.
The saturated pixels of the RAW product are moved onto the GEOMED grid by the reseau
tiepoints of the GEOMA table (:func:`saturation_on_geomed_grid`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
from filecache import FCPath
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from scipy.ndimage import binary_dilation, map_coordinates
from util.sim_realism.disc_profile import DiscPixels, locate_disc_pixels
from util.sim_realism.planet_frames import EQUATORIAL_RADIUS_KM, PlanetFrame, read_table

from spindoctor.config import DEFAULT_CONFIG
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType

__all__ = [
    'VoyagerMeasurement',
    'measure_voyager_frame',
    'moon_candidates',
    'read_voyager_frames',
    'saturation_on_geomed_grid',
]

_VOLUMES = {
    'JUPITER': 'VGISS_5xxx/VGISS_5999',
    'URANUS': 'VGISS_7xxx/VGISS_7999',
    'NEPTUNE': 'VGISS_8xxx/VGISS_8999',
}
_FRAME_PX = 800
# The PDS3 index gives the spacecraft in ``SPACECRAFT_NAME`` for Jupiter's volumes and in
# ``INSTRUMENT_HOST_NAME`` for the other planets'.
_HOST_COLUMN = {
    'JUPITER': 'SPACECRAFT_NAME',
    'URANUS': 'INSTRUMENT_HOST_NAME',
    'NEPTUNE': 'INSTRUMENT_HOST_NAME',
}
_INDEX_COLUMNS = [
    'VOLUME_NAME',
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


def _start_time(image_time: str, exposure_s: float | None) -> str:
    """The exposure's start in ISO form: the shutter-close time less the exposure.

    Parameters:
        image_time: The PDS3 index's ``IMAGE_TIME``, the shutter-close time, in UTC.
        exposure_s: The exposure in seconds, None when the PDS3 index does not give one.

    Returns:
        The start time to the millisecond, or an empty string when the exposure is missing
        or the time is unreadable.
    """
    if exposure_s is None:
        return ''
    try:
        close = datetime.fromisoformat(image_time)
    except ValueError:
        return ''
    return (close - timedelta(seconds=exposure_s)).isoformat(timespec='milliseconds')


def _stem(spec: Any) -> str:
    """The image ID of a product's file specification, ``C0896631`` for ``.../C0896631_RAW.LBL``."""
    return str(spec).strip().split('/')[-1].split('_')[0]


def read_voyager_frames(metadata_root: str | Path | FCPath, body: str) -> list[PlanetFrame]:
    """Read the Voyager ISS frames of a planet from its summary table and PDS3 index.

    Parameters:
        metadata_root: The PDS3 ``metadata`` directory.
        body: The planet, ``'JUPITER'``, ``'URANUS'``, or ``'NEPTUNE'``.

    Returns:
        One frame for each image listed by the summary table with a valid resolution,
        phase, and incidence and emission ranges.  The ``camera`` field joins the
        spacecraft and the camera (``VG2 ISSNA``).  The frame is ``'iof_product'`` when
        the PDS3 index lists a CALIB product for the image and ``'raw_only'`` otherwise.
        The exposure is that of the PDS3 index.  The PDS3 index's image time is the
        shutter-close time, so the frame's ``time`` is the image time less the exposure
        (empty when the exposure or time is unreadable).  ``volume`` is the volume of the
        PDS3 index row, which holds the frame's products, and ``product`` is the frame's
        GEOMED product below the ``volumes`` directory.
    """
    directory = FCPath(metadata_root) / _VOLUMES[body]
    summary_volume = _VOLUMES[body].split('/')[-1]
    lowered = body.lower()
    summary = read_table(
        directory / f'{summary_volume}_{lowered}_summary.lbl',
        _SUMMARY_COLUMNS,
        widen_to_formats=True,
    )
    index = read_table(
        directory / f'{summary_volume}_index.lbl',
        [*_INDEX_COLUMNS, _HOST_COLUMN[body]],
        widen_to_formats=True,
    )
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
        volume_id = str(iv['VOLUME_NAME'][row]).strip()
        folder = str(spec).strip().rsplit('/', 1)[0]
        exposure = None if im['EXPOSURE_DURATION'][row] else float(iv['EXPOSURE_DURATION'][row])
        info[image] = {
            'volume': volume_id,
            'product': f'{volume_id[:7]}xxx/{volume_id}/{folder}/{image}_GEOMED.IMG',
            'camera': f'{host} {_CAMERAS.get(str(iv["INSTRUMENT_NAME"][row]), "?")}',
            'filter': str(iv['FILTER_NAME'][row]).strip(),
            'time': _start_time(str(iv['IMAGE_TIME'][row]).strip(), exposure),
            'exposure': exposure,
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
                volume=got['volume'],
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
                product=got['product'],
            )
        )
    return out


_GEOMED_PX = 1000
_RAW_SATURATED_DN = 255
_CALIB_FULL_SCALE_DN = 32767
_MOON_RADIUS_KM = 2600.0
_OBSERVER = {'VG1': 'VOYAGER 1', 'VG2': 'VOYAGER 2'}


def saturation_on_geomed_grid(
    raw_saturated: NDArrayBoolType, tiepoints: NDArrayFloatType
) -> NDArrayBoolType:
    """Move a RAW frame's saturated pixels onto the GEOMED grid.

    The GEOMED product is the CALIB image resampled so that each reseau mark lies at its
    geometrically correct place on a 1000 by 1000 grid.  The GEOMA table lists each mark's
    correct place (output line and sample, in GEOMED pixels, 1-based) and its place in the
    raw image (input line and sample).  The position in the raw image of any output pixel
    is interpolated linearly between the marks, and taken from the nearest mark outside
    them.  Applied to a CALIB image, this mapping reproduces its GEOMED product to 0.6% rms
    where both are unclipped and moderately bright.

    Parameters:
        raw_saturated: The RAW product's pixels at the camera's full scale, 800 by 800.
        tiepoints: The GEOMA table, one row per mark: output line, output sample, input
            line, input sample, 1-based.

    Returns:
        A 1000 by 1000 mask, True where the pixel's place in the raw image is saturated.
    """
    marks = np.unique(tiepoints, axis=0)
    out = marks[:, :2]
    linear = LinearNDInterpolator(out, marks[:, 2:])
    nearest = NearestNDInterpolator(out, marks[:, 2:])
    grid = np.arange(_GEOMED_PX) + 1.0
    lines, samples = np.meshgrid(grid, grid, indexing='ij')
    source = linear(lines, samples)
    missing = ~np.isfinite(source[..., 0])
    if missing.any():
        source[missing] = nearest(lines[missing], samples[missing])
    mask = map_coordinates(
        raw_saturated.astype(float),
        [source[..., 0] - 1.0, source[..., 1] - 1.0],
        order=1,
        mode='nearest',
    )
    return np.asarray(mask > 0.02, dtype=bool)


def moon_candidates(
    et: float, body: str, observer: str, radius_km: float
) -> tuple[list[str], list[str]]:
    """Moons that could cover a planet's disc, and moons whose shadow could fall on it.

    The test is conservative: a moon of any size is taken as 2,600 km in radius.  A moon
    is a front candidate when it is nearer the camera than the planet and within the
    planet's angular radius plus its own.  It is a shadow candidate when it is on the Sun
    side of the planet and its distance from the planet-Sun axis is less than the planet's
    radius plus its own.  The moons are the planet's configured satellites.  The front
    test uses the arrival time of the frame's light, and the shadow test the departure
    time of the planet's light, one light time earlier.  The two tests look up the moon
    separately, so a moon whose position is missing from the kernels at one of the two
    times is still tested at the other.

    Parameters:
        et: The frame's mid-time in ephemeris seconds.
        body: The planet.
        observer: The SPICE name of the spacecraft.
        radius_km: The planet's equatorial radius.

    Returns:
        The front candidates and the shadow candidates.
    """
    import cspyce

    planet, light_time = cspyce.spkpos(body, et, 'J2000', 'LT+S', observer)
    shadow_et = et - light_time
    sun, _ = cspyce.spkpos('SUN', shadow_et, 'J2000', 'LT+S', body)
    sun = np.asarray(sun) / np.linalg.norm(sun)
    planet_range = float(np.linalg.norm(planet))
    front: list[str] = []
    shadow: list[str] = []
    for moon in DEFAULT_CONFIG.satellites(body):
        try:
            pos, _ = cspyce.spkpos(moon, et, 'J2000', 'LT+S', observer)
        except Exception:  # a position missing from the kernels cannot be tested
            pos = None
        try:
            rel, _ = cspyce.spkpos(moon, shadow_et, 'J2000', 'LT+S', body)
        except Exception:
            rel = None
        if pos is not None:
            distance = float(np.linalg.norm(pos))
            cosine = float(np.dot(pos, planet) / (distance * planet_range))
            angle = math.acos(min(1.0, cosine))
            reach = math.asin(min(1.0, radius_km / planet_range)) + math.asin(
                min(1.0, _MOON_RADIUS_KM / distance)
            )
            if distance < planet_range and angle < reach + 0.01:
                front.append(moon)
        if rel is not None:
            along = float(np.dot(rel, sun))
            across = float(np.linalg.norm(np.asarray(rel) - along * sun))
            if along > 0 and across < radius_km + _MOON_RADIUS_KM:
                shadow.append(moon)
    return front, shadow


@dataclass(frozen=True)
class VoyagerMeasurement:
    """The result of measuring one Voyager frame.

    Parameters:
        reason: Why the frame could not be measured, or None.  ``'no_if_factor'`` when no
            label gives its I/F factor, and ``'moon_mask_failed'`` when the backplane of a
            moon that could cover the disc or shadow it raised an exception, so that its
            pixels cannot be masked.
        pixels: The selected pixels, None when ``reason`` is set.
        if_scale: The label's I/F factor.
        moons_front: The moons masked as in front of the disc.
        moons_shadow: The moons masked as shadowing the disc.
        moons_failed: The moons whose mask could not be calculated, each as ``'front NAME'``
            or ``'shadow NAME'``.
    """

    reason: str | None
    pixels: DiscPixels | None = None
    if_scale: float | None = None
    moons_front: tuple[str, ...] = ()
    moons_shadow: tuple[str, ...] = ()
    moons_failed: tuple[str, ...] = ()


def _boolean(values: Any) -> NDArrayBoolType:
    """A backplane mask as a plain bool array, masked entries False.

    A polymath value is read through ``mvals`` so that its mask is kept.
    """
    array = values.mvals if hasattr(values, 'mvals') else values
    if np.ma.isMaskedArray(array):
        array = array.filled(False)
    return np.asarray(array, dtype=bool)


def _degrees(values: Any) -> NDArrayFloatType:
    """A backplane angle in degrees as a float array, NaN where masked.

    A polymath value is read through ``mvals`` so that its mask is kept.
    """
    array = values.mvals if hasattr(values, 'mvals') else values
    if np.ma.isMaskedArray(array):
        array = np.ma.filled(array.astype(float), np.nan)
    return np.asarray(np.degrees(np.asarray(array, dtype=float)))


def moon_masks(
    backplane: Any, body: str, front: list[str], shadow: list[str], shape: tuple[int, ...]
) -> tuple[NDArrayBoolType, NDArrayBoolType, list[str]]:
    """The pixels where a candidate moon covers the disc or its shadow falls on it.

    :func:`moon_candidates` leaves out a moon whose position is missing from the kernels,
    so every moon here has a position.  A candidate whose backplane raises leaves its
    pixels unmasked, and the failure is returned so that the caller rejects the frame.

    Parameters:
        backplane: The observation's ``Backplane``.
        body: The planet.
        front: The moons that could cover the disc.
        shadow: The moons whose shadow could fall on the disc.
        shape: The image shape.

    Returns:
        The mask of pixels covered by a moon, the mask of pixels shadowed by a moon, and
        the failed masks, each as ``'front NAME'`` or ``'shadow NAME'``.
    """
    hidden = np.zeros(shape, dtype=bool)
    shadowed = np.zeros(shape, dtype=bool)
    failed: list[str] = []
    for moon in front:
        try:
            hidden |= _boolean(backplane.where_intercepted(moon))
        except Exception:
            failed.append(f'front {moon}')
    for moon in shadow:
        try:
            shadowed |= _boolean(backplane.where_inside_shadow(body, moon))
        except Exception:
            failed.append(f'shadow {moon}')
    return hidden, shadowed, failed


def measure_voyager_frame(frame: PlanetFrame, volumes: Path) -> VoyagerMeasurement:
    """Load a Voyager frame, mask it, and select the pixels of its Minnaert fit.

    The frame is read through ``ObsVoyagerISS``, which converts it to I/F by the label's
    factor.  The planet's disc, incidence, emission, and phase come from the observation's
    backplanes.  Pixels are masked where a moon could cover the disc or shadow it, where
    the RAW product is at full scale (dilated by one pixel before it is moved onto the
    GEOMED grid), and where the calibrated value is at the file's 16-bit limit.

    Parameters:
        frame: The frame, with its ``product`` path.
        volumes: The PDS3 ``volumes`` directory.

    Returns:
        The measurement, with ``reason`` ``'no_if_factor'`` when no label gives the I/F
        factor and ``'moon_mask_failed'`` when the mask of a candidate moon cannot be
        calculated.
    """
    from oops.backplane import Backplane

    from spindoctor.obs import ObsVoyagerISS

    product = volumes / frame.product
    try:
        obs = ObsVoyagerISS.from_file(str(product))
    except ValueError as exc:
        if 'I/F factor' in str(exc):
            return VoyagerMeasurement(reason='no_if_factor')
        raise
    scale = float(obs.subfields['if_scale'])
    iof = np.asarray(obs.data, dtype=float)
    backplane = Backplane(obs)
    body = frame.body
    inc = _degrees(backplane.incidence_angle(body))
    em = _degrees(backplane.emission_angle(body))
    phase = _degrees(backplane.phase_angle(body))
    disc = _boolean(backplane.where_intercepted(body))
    observer = _OBSERVER[frame.camera.split()[0]]
    front, shadow = moon_candidates(float(obs.midtime), body, observer, EQUATORIAL_RADIUS_KM[body])
    hidden, shadowed, failed = moon_masks(backplane, body, front, shadow, disc.shape)
    if failed:
        return VoyagerMeasurement(
            reason='moon_mask_failed',
            if_scale=scale,
            moons_front=tuple(front),
            moons_shadow=tuple(shadow),
            moons_failed=tuple(failed),
        )
    from vicar import VicarImage

    raw_path = str(product).replace('_GEOMED.IMG', '_RAW.IMG')
    image = VicarImage.from_file(raw_path, strict=False)
    assert isinstance(image, VicarImage)
    raw = np.asarray(image.data_2d)
    tiepoints = np.loadtxt(
        str(product).replace('_GEOMED.IMG', '_GEOMA.TAB'), delimiter=',', usecols=(1, 2, 3, 4)
    )
    saturated = saturation_on_geomed_grid(
        binary_dilation(raw >= _RAW_SATURATED_DN, iterations=1), tiepoints
    )
    saturated |= iof >= _CALIB_FULL_SCALE_DN * scale * 0.999
    pixels = locate_disc_pixels(
        iof,
        disc,
        (inc, em, phase),
        hidden=hidden,
        shadowed=shadowed,
        saturated=saturated,
    )
    return VoyagerMeasurement(
        reason=None,
        pixels=pixels,
        if_scale=scale,
        moons_front=tuple(front),
        moons_shadow=tuple(shadow),
    )
