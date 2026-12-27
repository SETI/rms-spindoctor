"""Measure each Voyager camera's raw DN per unit I/F, per second and per Sun distance.

Usage::

    python util/vgiss_dn_scale/measure_dn_scale.py [--out-dir DIR]
    python util/vgiss_dn_scale/measure_dn_scale.py --response [--out-dir DIR]
    python util/vgiss_dn_scale/measure_dn_scale.py --read-noise [--out-dir DIR]

Source: the RAW, CLEANED, and CALIB products of the Voyager ISS PDS3 volumes
(``$PDS3_HOLDINGS_DIR/volumes/VGISS_*``), selected through each volume's ``INDEX.LBL`` read
with ``pdstable``.  A volume whose index table disagrees with its label in row count cannot
be read by ``pdstable`` and is skipped, and the skipped volumes are listed in the output.

Method.  The archive's CALIB product is the CLEANED product with the dark current
subtracted and the flat field removed, then scaled to I/F (each label's
``REFLECTANCE_SCALING_FACTOR``, 1e-4 or 1e-5 per count, read by the script per frame).
Its scale folds in the exposure and the Sun distance, so the raw 8-bit DN of a pixel against
the same pixel's I/F is the camera's response of that frame.  For each selected frame the script
fits, pixel for pixel,

    DN_raw = bias + k_frame * (I/F)

over the illuminated pixels, using an ordinary least-squares line with iterated 3-sigma
clipping.  A pixel is used only if the RAW and CLEANED products agree there (the ground
pipeline did not edit a reseau mark, dropout, or bad line there), its RAW DN is below the
saturation margin, its CALIB value is below the 16-bit clip, and it lies off the 10-pixel
border.  An illuminated pixel has an I/F above the frame's median by six times its
robust sky scatter, so the fit takes the lit target and leaves the sky.  Each frame's slope is
then normalized to the exposure ``t`` and to the target's Sun distance ``r``:

    K = k_frame / (t * (r_ref / r) ** 2)

in raw DN per second per unit I/F at the reference distance ``r_ref``.  Only frames in the low
gain state with a lit shutter mode are used (the scan rate is kept in the table).  Each
camera's frames are grouped by the label's ``FILTER_NAME`` and each (camera, filter) group is
fitted on its own, since a filter's passband sets its raw DN per unit I/F.  A filter with
fewer than ``MIN_FRAMES_FOR_VALUE`` kept frames is reported without a value.

The target's Sun distance is the heliocentric distance of its planet's barycenter at the
frame's start time, from the planetary ephemeris and the leapseconds kernel under
``$OOPS_RESOURCES/SPICE/General``.

For each camera the script also fits ``log k_frame = a + p log t + q log (1 / r**2)``.  The
model of the simulator has ``p = q = 1``, so the fitted exponents and their errors say
whether the data follow it.

Outputs, in ``--out-dir`` (default ``util/vgiss_dn_scale/results``):

* ``frames.csv``: one row per fitted frame, including the rejected ones with the reason.
* ``dn_scale.json``: the per-camera fitted value, its scatter, and its exponent test.

**Response at high signal.**  ``--response`` reads the kept frames of ``frames.csv`` again and
compares each frame's raw DN with the line fitted below :data:`SATURATION_MARGIN_DN`, over the
whole range up to the 255 DN full scale (:func:`_frame_response`).  The ratio of raw signal
(raw DN less the frame's fitted bias) to the line's signal, binned by the line's predicted DN
(:data:`RESPONSE_EDGES_DN`), is the camera's response to extended sources.  The archive's own
light-transfer curve of each camera and filter is read from the ``FICOR77_*.DAT`` calibration
files of volumes VGISS_5120 and VGISS_5214 (:func:`read_light_transfer`) and written beside it.
Both go to ``response.json``.

**Read noise.**  ``--read-noise`` measures each camera's vidicon read noise on pairs of
the archive's dark frames (``TARGET_NAME`` DARK, shutter closed, low gain) taken in a row
with one setting, on the RAW product, ahead of every resample.  The difference of a pair
cancels the frames' shared structure and holds the noise of both frames.  The per-line
mean of a pair's difference gives the line component, and the remainder gives the pixel
component (:func:`_pair_noise`).  Each is corrected for the 8-bit quantization of the two
frames (:func:`_unquantized_sigma`) and written, with its spread over pairs, to
``read_noise.json``.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import multiprocessing
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import cspyce
import numpy as np
import pdsparser
import pdstable
from scipy import special as scipy_special

#: The reference Sun distance, in AU, for normalizing the per-camera value.
REFERENCE_SUN_DISTANCE_AU = 9.5

#: Pixels at or above this raw DN are excluded: the 8-bit ADC saturates at 255 and the
#: vidicon compresses near its full scale, where the archive's linearization is steepest.
SATURATION_MARGIN_DN = 180

#: Pixels below this raw DN are excluded: they sit within the dark and bias level, where
#: the archive's dark subtraction dominates the I/F.
FLOOR_DN = 25

#: Edges, in DN of the fitted line's prediction, of the bins of the response at high signal.
RESPONSE_EDGES_DN = (25, 50, 75, 100, 125, 150, 175, 200, 225, 250, 300, 400)

#: A raw DN at this value is clipped by the 8-bit ADC, so a pixel at it is counted as saturated.
FULL_SCALE_DN = 255

#: A pixel's predicted signal above the bias must exceed this for its ratio to be taken.
MIN_SIGNAL_DN = 10.0

#: The fewest pixels a frame's bin needs to enter the response.
MIN_BIN_PIXELS = 200

#: The ratio of a ``FICOR77`` calibration file's stored values to raw DN.  The file stores the
#: mean of nine frames at ten luminances, in units that put its brightest level near 8 times the
#: 255 DN full scale; :func:`read_light_transfer` divides by this, and ``response.json`` carries
#: the check against the frames' own raw DN.
LIGHT_TRANSFER_DN_SCALE = 8.0

#: One tick of the flight data system clock, which numbers the frames (``C`` and 7 digits).
FDS_TICK_SEC = 48.0

#: The frames in one leading unit of a Voyager image number.  Its last two digits count 0 to
#: 59 (see ``_SCLK_MODULI`` in ``spindoctor.obs.obs_inst_voyager_iss``).
FRAMES_PER_CLOCK_UNIT = 60

#: Dark frames of one setting taken within this many seconds of each other form a pair.
DARK_PAIR_MAX_GAP_SEC = 1800.0

#: The most pairs each (camera, scan rate) takes.
MAX_DARK_PAIRS = 12

#: A pixel of a pair's difference beyond this many standard deviations is a spike and is left out.
DARK_CLIP_SIGMAS = 4.0

#: A pair needs at least this many usable lines.
MIN_DARK_LINES = 400

#: A line with more than this fraction of zero raw DN is a lost line and is left out.
LOST_LINE_FRACTION = 0.1

#: The CALIB product is a 16-bit integer, so a count this close to its limit is clipped.
CALIB_CLIP_COUNTS = 32700

#: Pixels this close to the frame edge are left out (the resample and the reseau rim).
BORDER_PX = 10

#: An illuminated pixel has an I/F above the frame's median (its sky) by this many robust
#: standard deviations (1.4826 times the median absolute deviation).
ILLUMINATED_SIGMAS = 6.0

#: The fewest illuminated pixels a frame needs for its fit to be kept.
MIN_PIXELS = 3000

#: The most fits each (camera, filter) queue tries before it stops, and the good fits it
#: needs to stop early.
MAX_TRIED = 60
GOOD_WANTED = 24

#: The fewest distinct I/F decades (ratio of the 99th to the 10th percentile of the lit
#: pixels) a frame needs; a lit patch of one I/F cannot give a slope.
MIN_IF_SPREAD = 1.5

#: The raw DN of a frame's lit pixels must span at least this many DN (5th to 95th percentile).
MIN_DN_SPAN = 12

#: The model is followed when both fitted exponents are within this of 1 ...
EXPONENT_TOLERANCE = 0.1

#: ... and no more than this fraction of the frames is clipped as an outlier.  The scatter of
#: the normalized value is reported beside the verdict and is not part of it.
MAX_CLIPPED_FRACTION = 0.2

#: The exponents are determined only where the kept frames' Sun distances span at least this
#: factor (largest over smallest) and both fitted exponents have a 1-sigma error of at most
#: ``MAX_EXPONENT_ERROR``.  The developer guide states the same two bounds: the filters it
#: calls determined span a factor of at least 1.3 in Sun distance with exponent errors of at
#: most 0.25, and the filters it calls undetermined (a narrow range of exposure or Sun
#: distance) fall outside them.  A full-rank design alone does not constrain an exponent.
MIN_SUN_DISTANCE_SPAN = 1.3

#: The largest 1-sigma error of either exponent for the exponents to count as determined.
MAX_EXPONENT_ERROR = 0.25

#: The sky pedestal of a calibrated frame, in raw DN, kept above 0 by the simulator so that
#: no digitized sky pixel reads 0 or less; the summary states it in I/F at an effective
#: exposure of ``SKY_EXPOSURE_SEC``, the exposure of a scene that does not state one.
SKY_DN = 1.5

#: The effective exposure (exposure scaled to the reference Sun distance) at which the sky
#: pedestal is stated.
SKY_EXPOSURE_SEC = 1.0

#: The shutter modes of a lit exposure: one camera alone, or both cameras together.
LIT_SHUTTER_MODES = ('NAONLY', 'WAONLY', 'BOTSIM', 'BOTALT', 'BSIMAN')

#: The fewest usable frames needed to fit a camera's exponents.
MIN_FRAMES_FOR_EXPONENTS = 6

#: The fewest kept frames a (camera, filter) group needs for its value to be stated.
MIN_FRAMES_FOR_VALUE = 6

#: The largest fractional scatter of a group's normalized values for its value to be stated.
MAX_SCATTER_FOR_VALUE = 0.15

#: A frame whose normalized value lies more than this many robust sigmas from the group's
#: median (in the logarithm) is clipped before the exponents are fitted, and the robust
#: sigma has this floor so that a tight group does not clip its good frames.
RATIO_CLIP_SIGMAS = 3.0
MIN_RATIO_SIGMA = 0.03

CAMERAS = {
    ('VOYAGER 1', 'NARROW ANGLE CAMERA'): 'vgiss_1_nac',
    ('VOYAGER 1', 'WIDE ANGLE CAMERA'): 'vgiss_1_wac',
    ('VOYAGER 2', 'NARROW ANGLE CAMERA'): 'vgiss_2_nac',
    ('VOYAGER 2', 'WIDE ANGLE CAMERA'): 'vgiss_2_wac',
}

#: Filter names that are not a wheel position that views the target.
NON_IMAGING_FILTERS = {'', 'NULL', 'N/A', 'UNK'}

#: Each lit target's planet system (the planets, their rings, and their largest moons).  The
#: system's barycenter distance from the Sun stands for the target's.  Targets outside it
#: (stars, lamps, darks, the Plaque) are not used.
SYSTEM_OF_TARGET = {
    **dict.fromkeys(['JUPITER', 'IO', 'EUROPA', 'GANYMEDE', 'CALLISTO', 'J RINGS'], 'JUPITER'),
    **dict.fromkeys(['SATURN', 'S RINGS', 'TITAN', 'RHEA', 'DIONE', 'TETHYS'], 'SATURN'),
    **dict.fromkeys(['URANUS', 'U RINGS', 'ARIEL', 'UMBRIEL', 'TITANIA', 'OBERON'], 'URANUS'),
    **dict.fromkeys(['NEPTUNE', 'N RINGS', 'TRITON'], 'NEPTUNE'),
}

BARYCENTER = {
    'JUPITER': 'JUPITER BARYCENTER',
    'SATURN': 'SATURN BARYCENTER',
    'URANUS': 'URANUS BARYCENTER',
    'NEPTUNE': 'NEPTUNE BARYCENTER',
}

KM_PER_AU = 149597870.7


def _volume_dirs(holdings: Path) -> list[Path]:
    """Every VGISS volume directory under the holdings tree, in name order."""
    return sorted((holdings / 'volumes').glob('VGISS_*xxx/VGISS_*'))


def _load_rows(holdings: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """The CALIB rows of every readable volume index, and the volumes that are skipped."""
    rows: list[dict[str, Any]] = []
    skipped: list[str] = []
    for volume in _volume_dirs(holdings):
        try:
            table = pdstable.PdsTable(volume / 'INDEX' / 'INDEX.LBL')
        except ValueError:
            skipped.append(volume.name)
            continue
        cols = table.column_values
        host_key = 'INSTRUMENT_HOST_NAME' if 'INSTRUMENT_HOST_NAME' in cols else 'SPACECRAFT_NAME'
        for i, product in enumerate(cols['PRODUCT_ID']):
            if not str(product).endswith('_CALIB.IMG'):
                continue
            rows.append(
                {
                    'volume': volume.name,
                    'frame': str(product)[:8],
                    'host': str(cols[host_key][i]),
                    'instrument': str(cols['INSTRUMENT_NAME'][i]),
                    'target': str(cols['TARGET_NAME'][i]),
                    'filter': str(cols['FILTER_NAME'][i]),
                    'gain': str(cols['GAIN_MODE'][i]),
                    'shutter': str(cols['SHUTTER_MODE'][i]),
                    'edit': str(cols['EDIT_MODE'][i]),
                    'scan': str(cols['SCAN_MODE'][i]),
                    'exposure_sec': float(cols['EXPOSURE_DURATION'][i]),
                    'time_utc': str(cols['IMAGE_TIME'][i]),
                    'path': volume / 'DATA' / f'{str(product)[:6]}XX',
                }
            )
    return rows, skipped


def _spread_order(count: int) -> list[int]:
    """The indices 0 to count - 1 in an order that covers the range early (bit reversal)."""
    bits = max(1, (count - 1).bit_length())
    order = sorted(range(1 << bits), key=lambda i: int(format(i, f'0{bits}b')[::-1], 2))
    return [int(i * (count - 1) / ((1 << bits) - 1)) for i in order if count > 1] or [0]


def _candidates(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Each camera and filter's low-gain, lit-shutter frames in the order they are tried.

    Within one camera and filter the planet systems take turns, and within a system the
    frames follow :func:`_spread_order` over the sorted exposures, so any prefix of the list
    spans the camera's exposures and Sun distances.

    Parameters:
        rows: The CALIB rows of the readable volumes.

    Returns:
        The ordered candidate rows of each (camera, filter), each with its ``camera`` and
        ``system``.
    """
    pools: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        camera = CAMERAS.get((row['host'], row['instrument']))
        system = SYSTEM_OF_TARGET.get(row['target'])
        if (
            camera is None
            or system is None
            or row['filter'] in NON_IMAGING_FILTERS
            or row['gain'] != 'LOW'
            or row['shutter'] not in LIT_SHUTTER_MODES
            or row['edit'] != '1:1'
            or row['exposure_sec'] <= 0.0
        ):
            continue
        pools[(camera, row['filter'], system)].append({**row, 'camera': camera, 'system': system})
    ordered: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for camera, filter_name in sorted({(cam, flt) for cam, flt, _ in pools}):
        queues = []
        for (cam, flt, _system), pool in sorted(pools.items()):
            if cam != camera or flt != filter_name:
                continue
            pool = sorted(pool, key=lambda r: (r['exposure_sec'], r['frame']))
            seen: set[int] = set()
            queue = []
            for i in _spread_order(len(pool)):
                if i not in seen:
                    seen.add(i)
                    queue.append(pool[i])
            queues.append(queue)
        ordered[(camera, filter_name)] = [
            queue[i] for i in range(max(map(len, queues))) for queue in queues if i < len(queue)
        ]
    return ordered


def _read(frame_dir: Path, frame: str, kind: str) -> np.ndarray:
    """One product's 800 by 800 image: the RAW and CLEANED bytes, or the CALIB counts."""
    label = pdsparser.PdsLabel.from_file(frame_dir / f'{frame}_{kind}.LBL')
    record_bytes = int(label['RECORD_BYTES'])
    offset = (int(label['^IMAGE_offset']) - 1) * record_bytes
    image = label['IMAGE']
    lines, samples = int(image['LINES']), int(image['LINE_SAMPLES'])
    if kind == 'CALIB':
        data = np.fromfile(frame_dir / f'{frame}_CALIB.IMG', dtype='<i2', offset=offset)
        return data[: lines * samples].reshape(lines, samples)
    data = np.fromfile(frame_dir / f'{frame}_{kind}.IMG', dtype=np.uint8, offset=offset)
    # A RAW line carries a binary prefix (the label's LINE_PREFIX_BYTES) and fills its
    # record; a CLEANED line has no prefix.
    prefix = int(image.get('LINE_PREFIX_BYTES', 0))
    return data[: lines * record_bytes].reshape(lines, record_bytes)[:, prefix : prefix + samples]


def _fit_line(
    x: np.ndarray, y: np.ndarray, *, max_iterations: int = 8
) -> tuple[float, float, float, int]:
    """OLS of y on x with iterated 3-sigma clipping: slope, intercept, rms, pixels kept.

    The loop stops when a pass keeps the same pixels (compared pixel by pixel, not by
    count) or after ``max_iterations`` passes.  The returned line, rms, and count always
    belong to the final mask: a loop that reaches its limit refits on the mask produced by its last
    pass.
    """
    keep = np.ones(x.size, dtype=bool)
    slope = intercept = rms = 0.0
    for _ in range(max_iterations):
        slope, intercept = np.polyfit(x[keep], y[keep], 1)
        resid = y - (intercept + slope * x)
        rms = float(np.std(resid[keep]))
        new = np.abs(resid) < 3.0 * rms
        if np.array_equal(new, keep):
            break
        keep = new
    else:
        slope, intercept = np.polyfit(x[keep], y[keep], 1)
        rms = float(np.std((y - (intercept + slope * x))[keep]))
    return float(slope), float(intercept), rms, int(keep.sum())


def _frame_fit(row: dict[str, Any]) -> dict[str, Any]:
    """Fit one frame's raw DN against its I/F, or say why it cannot be fitted."""
    frame, directory = row['frame'], row['path']
    raw = _read(directory, frame, 'RAW').astype(float)
    cleaned = _read(directory, frame, 'CLEANED').astype(float)
    calib_label = pdsparser.PdsLabel.from_file(directory / f'{frame}_CALIB.LBL')
    counts = _read(directory, frame, 'CALIB').astype(float)
    calib = counts * float(calib_label['IMAGE']['REFLECTANCE_SCALING_FACTOR'])
    valid = (raw == cleaned) & (raw < SATURATION_MARGIN_DN) & (np.abs(counts) < CALIB_CLIP_COUNTS)
    valid[:BORDER_PX] = valid[-BORDER_PX:] = False
    valid[:, :BORDER_PX] = valid[:, -BORDER_PX:] = False
    if valid.sum() < MIN_PIXELS:
        return {'status': 'few valid pixels'}
    sky = float(np.median(calib[valid]))
    sigma = 1.4826 * float(np.median(np.abs(calib[valid] - sky)))
    threshold = sky + ILLUMINATED_SIGMAS * sigma
    lit = valid & (calib > threshold) & (raw >= FLOOR_DN)
    if lit.sum() < MIN_PIXELS:
        return {'status': f'few lit pixels ({int(lit.sum())})'}
    x, y = calib[lit], raw[lit]
    spread = float(np.percentile(x, 99) / max(np.percentile(x, 10), 1e-9))
    dn_span = float(np.percentile(y, 95) - np.percentile(y, 5))
    if spread < MIN_IF_SPREAD or dn_span < MIN_DN_SPAN:
        return {'status': f'too little range (I/F ratio {spread:.2f}, DN span {dn_span:.0f})'}
    slope, intercept, rms, kept = _fit_line(x, y)
    if slope <= 0.0:
        return {'status': 'non-positive slope'}
    return {
        'status': 'ok',
        'k_dn_per_if': slope,
        'bias_dn': intercept,
        'rms_dn': rms,
        'lit_pixels': int(lit.sum()),
        'kept_pixels': kept,
        'if_p50': float(np.percentile(x, 50)),
        'dn_p50': float(np.percentile(y, 50)),
    }


def _frame_response(row: dict[str, Any], k_dn_per_if: float, bias_dn: float) -> dict[str, Any]:
    """One frame's raw signal over the fitted line's signal, binned by the line's prediction.

    The line is the frame's own fit (:func:`_frame_fit`), made below
    ``SATURATION_MARGIN_DN``.  This function reads every pixel up to the full scale.  A
    pixel is used under the same conditions as the fit except the saturation margin: the
    RAW and CLEANED products agree, it lies off the border, and its CALIB count is not
    clipped.

    Parameters:
        row: The frame's candidate row (``frame``, ``path``).
        k_dn_per_if: The frame's fitted DN per unit I/F.
        bias_dn: The frame's fitted bias, in raw DN.

    Returns:
        For each bin of ``RESPONSE_EDGES_DN``, a dict with the pixel count, the median raw
        signal over the line's signal, and the fraction of pixels at the full scale.
    """
    frame, directory = row['frame'], row['path']
    raw = _read(directory, frame, 'RAW').astype(float)
    cleaned = _read(directory, frame, 'CLEANED').astype(float)
    label = pdsparser.PdsLabel.from_file(directory / f'{frame}_CALIB.LBL')
    counts = _read(directory, frame, 'CALIB').astype(float)
    calib = counts * float(label['IMAGE']['REFLECTANCE_SCALING_FACTOR'])
    valid = (raw == cleaned) & (np.abs(counts) < CALIB_CLIP_COUNTS)
    valid[:BORDER_PX] = valid[-BORDER_PX:] = False
    valid[:, :BORDER_PX] = valid[:, -BORDER_PX:] = False
    predicted = bias_dn + k_dn_per_if * calib
    bins = []
    for low, high in itertools.pairwise(RESPONSE_EDGES_DN):
        use = (
            valid & (predicted >= low) & (predicted < high) & (predicted - bias_dn > MIN_SIGNAL_DN)
        )
        count = int(use.sum())
        entry: dict[str, Any] = {'low': low, 'high': high, 'pixels': count}
        if count >= MIN_BIN_PIXELS:
            ratio = (raw[use] - bias_dn) / (predicted[use] - bias_dn)
            entry['median_ratio'] = float(np.median(ratio))
            entry['saturated_fraction'] = float(np.mean(raw[use] >= FULL_SCALE_DN))
            entry['median_predicted_dn'] = float(np.median(predicted[use]))
        bins.append(entry)
    return {'bins': bins}


def _header_value(header: str, pattern: str) -> str:
    """The first group of ``pattern`` in a VICAR header, or a ValueError that cites the pattern."""
    found = re.search(pattern, header)
    if found is None:
        raise ValueError(f'VICAR header has no match for {pattern}')
    return found.group(1)


def read_light_transfer(path: Path) -> dict[str, Any]:
    """Read one ``FICOR77`` calibration file's light-transfer curve, averaged over the pixels.

    The file is a VICAR product whose header gives ``NUM_DATA_PTS`` and ``LUM_VALUES``,
    the luminances of the flat fields.  The data are, for each of the 800 by 800 pixels,
    the stored value at each luminance (``NSAMPS_REC`` pixels of ``NUM_DATA_PTS`` values
    per record, 16-bit little-endian), after a header of ``BUFSIZ`` bytes.  Values are
    divided by :data:`LIGHT_TRANSFER_DN_SCALE` to be raw DN.

    Parameters:
        path: The calibration file.

    Returns:
        The luminances, the mean raw DN at each (including the dark level), and the file's
        ``DEF_SCALE_FACTOR``.
    """
    raw = path.read_bytes()
    header_bytes = int(_header_value(raw[:6400].decode('latin1'), r'BUFSIZ=(\d+)'))
    header = raw[:header_bytes].decode('latin1')
    points = int(_header_value(header, r'NUM_DATA_PTS=(\d+)'))
    per_record = int(_header_value(header, r'NSAMPS_REC=(\d+)'))
    luminance = [float(x) for x in _header_value(header, r'LUM_VALUES=\(([^)]*)\)').split(',')]
    luminance = luminance[:points]
    if len(luminance) < points or np.any(np.diff(luminance) <= 0.0):
        raise ValueError(f'{path.name} lists luminances that do not increase: {luminance}')
    values = np.frombuffer(raw[header_bytes:], dtype='<i2').reshape(-1, per_record, points)
    mean_dn = values.astype(float).mean(axis=(0, 1)) / LIGHT_TRANSFER_DN_SCALE
    return {
        'luminance': luminance,
        'mean_dn': [float(x) for x in mean_dn],
        'default_scale_factor': float(_header_value(header, r'DEF_SCALE_FACTOR=([\d.]+)')),
    }


def _quantized_variance(sigma: float) -> float:
    """The variance of ``round(mu + n)`` for Gaussian ``n`` of ``sigma``, over a uniform ``mu``.

    The two frames of a pair share each pixel's mean level and have independent noise, so
    a pair's difference has twice this variance.  The variance is ``sigma**2 + 1/12`` to
    within 1% for ``sigma`` above about 0.3 DN, and it falls to 0 as ``sigma`` does.
    """
    if sigma <= 0.0:
        return 0.0
    mu = (np.arange(64) + 0.5) / 64.0
    k = np.arange(-(math.ceil(5.0 * sigma) + 2), math.ceil(5.0 * sigma) + 3)
    upper = scipy_special.ndtr((k[None, :] + 0.5 - mu[:, None]) / sigma)
    lower = scipy_special.ndtr((k[None, :] - 0.5 - mu[:, None]) / sigma)
    prob = (upper - lower) / (upper - lower).sum(axis=1, keepdims=True)
    mean = prob @ k
    return float(np.mean(prob @ (k.astype(float) ** 2) - mean**2))


def _unquantized_sigma(variance: float) -> float:
    """The Gaussian sigma whose 8-bit digitization has ``variance`` (bisection)."""
    if variance <= 0.0:
        return 0.0
    low, high = 0.0, math.sqrt(variance) + 1.0
    for _ in range(60):
        mid = 0.5 * (low + high)
        if _quantized_variance(mid) < variance:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


def _pair_noise(first: np.ndarray, second: np.ndarray) -> dict[str, float]:
    """The line and pixel read noise of two frames of one setting, in raw DN.

    Parameters:
        first: The first RAW frame.
        second: The second RAW frame of the same setting.

    Returns:
        An empty dict when fewer than ``MIN_DARK_LINES`` lines are usable.  Otherwise
        ``line_dn`` and ``pixel_dn``, the sigma of Gaussian noise before the 8-bit digitization
        (an exact zero when the observed variance is below what digitizing a quiet frame alone
        gives), and ``pixel_observed_dn``, the digitized pixel component's standard deviation.
    """
    diff = first.astype(float) - second.astype(float)
    ok = (first > 0) & (second > 0) & (first < FULL_SCALE_DN) & (second < FULL_SCALE_DN)
    ok[:BORDER_PX] = ok[-BORDER_PX:] = False
    ok[:, :BORDER_PX] = ok[:, -BORDER_PX:] = False
    lost = ((first == 0).mean(axis=1) > LOST_LINE_FRACTION) | (
        (second == 0).mean(axis=1) > LOST_LINE_FRACTION
    )
    ok[lost] = False
    if not ok.any():
        return {}
    for _ in range(3):
        center = float(np.median(diff[ok]))
        spread = float(np.std(diff[ok]))
        ok &= np.abs(diff - center) < DARK_CLIP_SIGMAS * spread
    counts = ok.sum(axis=1)
    lines = counts > 0.5 * ok.shape[1]
    if lines.sum() < MIN_DARK_LINES:
        return {}
    line_mean = np.where(
        counts > 0, np.where(ok, diff, 0.0).sum(axis=1) / np.maximum(counts, 1), 0.0
    )
    residual = (diff - line_mean[:, None])[ok & lines[:, None]]
    pixels_per_line = float(counts[lines].mean())
    pixel_var = float(np.mean(residual**2)) * pixels_per_line / (pixels_per_line - 1.0) / 2.0
    line_var = float(np.var(line_mean[lines])) / 2.0 - pixel_var / pixels_per_line
    return {
        'pixel_observed_dn': math.sqrt(pixel_var),
        'pixel_dn': _unquantized_sigma(pixel_var),
        'line_dn': math.sqrt(max(line_var, 0.0)),
    }


def _clock_frames(image_id: str) -> int:
    """The frames since clock zero of an image number: 60 frames in each leading clock unit."""
    return int(image_id[1:6]) * FRAMES_PER_CLOCK_UNIT + int(image_id[6:8])


def _dark_pairs(
    rows: list[dict[str, Any]],
) -> dict[tuple[str, str], list[tuple[dict[str, Any], dict[str, Any]]]]:
    """Consecutive dark frames of one setting, per (camera, scan rate), spread over the mission.

    Parameters:
        rows: The index rows of the readable volumes.

    Returns:
        For each (camera, scan rate), at most ``MAX_DARK_PAIRS`` pairs of rows.
    """
    groups: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        camera = CAMERAS.get((row['host'], row['instrument']))
        if (
            camera is None
            or row['target'] != 'DARK'
            or row['gain'] != 'LOW'
            or row['edit'] != '1:1'
            or row['shutter'] != 'BODARK'
        ):
            continue
        key = (camera, row['scan'], row['volume'], row['filter'], str(row['exposure_sec']))
        groups[key].append(row)
    pairs: dict[tuple[str, str], list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for key, members in sorted(groups.items()):
        members.sort(key=lambda r: r['frame'])
        for first, second in itertools.pairwise(members):
            gap = FDS_TICK_SEC * (_clock_frames(second['frame']) - _clock_frames(first['frame']))
            if gap <= DARK_PAIR_MAX_GAP_SEC:
                pairs[(key[0], key[1])].append((first, second))
                break
    return {
        k: [v[i] for i in list(dict.fromkeys(_spread_order(len(v))))[:MAX_DARK_PAIRS]]
        if len(v) > MAX_DARK_PAIRS
        else v
        for k, v in pairs.items()
    }


def _pair_job(job: tuple[str, str, Path, str, Path, str]) -> dict[str, Any]:
    """The noise of one pair of dark frames (a picklable wrapper for the worker pool).

    The job holds each frame's own directory, since a pair can span two of them.
    """
    camera, scan, first_dir, first, second_dir, second = job
    out = _pair_noise(_read(first_dir, first, 'RAW'), _read(second_dir, second, 'RAW'))
    return {'camera': camera, 'scan': scan, 'first': first, 'second': second, **out}


def _main_read_noise(holdings: Path, out_dir: Path) -> None:
    """Measure each camera's read noise on dark-frame pairs and write ``read_noise.json``."""
    rows, _skipped = _load_rows(holdings)
    jobs = [
        (camera, scan, first['path'], first['frame'], second['path'], second['frame'])
        for (camera, scan), pairs in sorted(_dark_pairs(rows).items())
        for first, second in pairs
    ]
    with multiprocessing.Pool(RESPONSE_WORKERS) as pool:
        results = [r for r in pool.map(_pair_job, jobs, chunksize=2) if 'pixel_dn' in r]
    cameras: dict[str, Any] = {}
    for camera in sorted({r['camera'] for r in results}):
        entry: dict[str, Any] = {}
        for scan in sorted({r['scan'] for r in results if r['camera'] == camera}):
            group = [r for r in results if r['camera'] == camera and r['scan'] == scan]
            entry[scan] = {'pairs': len(group)}
            for name in ('pixel_dn', 'line_dn', 'pixel_observed_dn'):
                values = np.array([r[name] for r in group])
                entry[scan][name] = {
                    'median': float(np.median(values)),
                    'p16': float(np.percentile(values, 16)),
                    'p84': float(np.percentile(values, 84)),
                }
        pooled = [r for r in results if r['camera'] == camera]
        entry['all_scan_rates'] = {
            'pairs': len(pooled),
            **{
                name: float(np.median([r[name] for r in pooled]))
                for name in ('pixel_dn', 'line_dn', 'pixel_observed_dn')
            },
        }
        cameras[camera] = entry
    summary = {
        'unit': 'raw DN, before the 8-bit digitization',
        'cameras': cameras,
        'pairs': results,
    }
    (out_dir / 'read_noise.json').write_text(json.dumps(summary, indent=2, sort_keys=True) + '\n')
    print(json.dumps({'cameras': cameras}, indent=2, sort_keys=True))


def _furnish_ephemeris() -> None:
    """Load the leapseconds kernel and the planetary ephemeris."""
    spice = Path(os.environ['OOPS_RESOURCES']) / 'SPICE' / 'General'
    cspyce.furnsh(str(spice / 'LSK' / 'naif0012.tls'))
    cspyce.furnsh(str(spice / 'SPK' / 'de442.bsp'))


def _sun_distance_au(row: dict[str, Any]) -> float:
    """The frame's target's heliocentric distance in AU, from its planet's barycenter."""
    et = cspyce.str2et(row['time_utc'])
    pos, _ = cspyce.spkpos(BARYCENTER[row['system']], et, 'J2000', 'NONE', 'SUN')
    return float(np.linalg.norm(pos)) / KM_PER_AU


def _finite(value: float) -> float | None:
    """Return a float, or None when it is not finite, for strict JSON."""
    return float(value) if math.isfinite(value) else None


def _clipped_fit(
    design: np.ndarray, target: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, int] | None:
    """Least squares with iterated 3-sigma clipping of the residuals.

    A clip that would leave the design without full column rank is not taken.

    Returns:
        The coefficients, their errors, the boolean mask of the kept rows, the residual
        sigma, and the degrees of freedom, or None when the design of all rows lacks full
        column rank (for example, every frame at one exposure), so no exponent is determined.
    """
    columns = design.shape[1]
    if np.linalg.matrix_rank(design) < columns:
        return None
    keep = np.ones(target.size, dtype=bool)

    def fit(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, int, float]:
        """The coefficients, residuals, degrees of freedom, and sigma on the kept rows."""
        coef, _, _, _ = np.linalg.lstsq(design[mask], target[mask], rcond=None)
        resid = target - design @ coef
        dof = int(mask.sum()) - columns
        sigma = math.sqrt(float(resid[mask] @ resid[mask]) / max(dof, 1))
        return coef, resid, dof, sigma

    for _ in range(10):
        _, resid, _, sigma = fit(keep)
        new = np.abs(resid) < max(3.0 * sigma, 1e-12)
        if (new == keep).all() or new.sum() <= columns + 1:
            break
        if np.linalg.matrix_rank(design[new]) < columns:
            break
        keep = new
    # The last pass can change the mask, so the reported fit is of the final one.
    coef, _, dof, sigma = fit(keep)
    cov = sigma**2 * np.linalg.inv(design[keep].T @ design[keep])
    return coef, np.sqrt(np.diag(cov)), keep, sigma, dof


def _camera_summary(fits: list[dict[str, Any]]) -> dict[str, Any]:
    """The fitted K, its scatter, and the exponent test for one camera's good frames.

    The model is ``k_frame = K * t * (r_ref / r) ** 2``.  The summary fits the exponents of
    ``log k_frame = a + p log t + q log (1 / r**2)`` with 3-sigma clipping of frames and
    calls the model followed when both exponents lie within ``EXPONENT_TOLERANCE`` of 1 and the
    clipped fraction is under ``MAX_CLIPPED_FRACTION``, and not followed when they do not.  The
    exponents are tested only where they are determined (``MIN_SUN_DISTANCE_SPAN``,
    ``MAX_EXPONENT_ERROR``); otherwise the verdict is None and the normalized K stands.  K is
    the geometric mean over the kept frames of the normalized value, and its scatter the
    standard deviation of the logarithm.
    The sky pedestal is ``SKY_DN`` raw DN over the camera's scale at an effective exposure
    (the exposure scaled to the reference Sun distance) of ``SKY_EXPOSURE_SEC``.
    """
    all_fits = fits
    t = np.array([f['exposure_sec'] for f in fits])
    r = np.array([f['sun_au'] for f in fits])
    k = np.array([f['k_dn_per_if'] for f in fits])
    ratio = k / (t * (REFERENCE_SUN_DISTANCE_AU / r) ** 2)
    median_all = float(np.median(ratio))
    # A frame far from the group's median normalized value is clipped first: free exponents
    # would otherwise absorb a cluster of such frames and leave the group's value spread.
    log_all = np.log(ratio)
    median_log = float(np.median(log_all))
    sigma_log = max(1.4826 * float(np.median(np.abs(log_all - median_log))), MIN_RATIO_SIGMA)
    near = np.abs(log_all - median_log) <= RATIO_CLIP_SIGMAS * sigma_log
    ratio_clipped = [f['frame'] for f, ok in zip(all_fits, near, strict=True) if not ok]
    fits = [f for f, ok in zip(all_fits, near, strict=True) if ok]
    t, r, k, ratio = t[near], r[near], k[near], ratio[near]
    if len(fits) < MIN_FRAMES_FOR_EXPONENTS:
        return {
            'frames_fitted': len(all_fits),
            'frames': [f['frame'] for f in fits],
            'frames_clipped': ratio_clipped,
            'normalized_values': [float(x) for x in ratio],
            'follows_model': None,
            'note': f'fewer than {MIN_FRAMES_FOR_EXPONENTS} usable frames, so no exponent test',
        }
    design = np.column_stack([np.ones(len(fits)), np.log(t), np.log(1.0 / r**2)])
    fit = _clipped_fit(design, np.log(k))
    if fit is None:
        # The frames do not span the exposure and Sun-distance exponents (for example, all
        # at one exposure), so the exponents are undetermined; the normalized estimate holds.
        keep = np.ones(len(fits), dtype=bool)
        coef = err = np.full(3, math.nan)
        dof = len(fits) - 1
        follows = None
    else:
        coef, err, keep, _sigma, dof = fit
    log_ratio = np.log(ratio[keep])
    spread_log = float(np.std(log_ratio, ddof=1))
    clipped = 1.0 - keep.sum() / len(all_fits)
    determined = (
        fit is not None
        and float(r[keep].max() / r[keep].min()) >= MIN_SUN_DISTANCE_SPAN
        and bool(np.all(err[1:] <= MAX_EXPONENT_ERROR))
    )
    if fit is not None and determined:
        follows = bool(
            abs(coef[1] - 1.0) <= EXPONENT_TOLERANCE
            and abs(coef[2] - 1.0) <= EXPONENT_TOLERANCE
            and clipped <= MAX_CLIPPED_FRACTION
        )
    elif fit is not None:
        follows = None
    k_geomean = math.exp(float(np.mean(log_ratio)))
    effective_exposure = float(np.median((t * (REFERENCE_SUN_DISTANCE_AU / r) ** 2)[keep]))
    return {
        'median_effective_exposure_sec_kept': effective_exposure,
        'calibrated_sky_if_for_1p5_dn_at_1s': SKY_DN / (k_geomean * SKY_EXPOSURE_SEC),
        'frames_fitted': len(all_fits),
        'frames_kept': int(keep.sum()),
        'frames_clipped': ratio_clipped
        + [f['frame'] for f, k_ in zip(fits, keep, strict=True) if not k_],
        'exposure_sec_range_kept': [float(t[keep].min()), float(t[keep].max())],
        'sun_distance_au_range_kept': [float(r[keep].min()), float(r[keep].max())],
        'systems_kept': sorted({f['system'] for f, k_ in zip(fits, keep, strict=True) if k_}),
        'k_dn_per_s_per_if_geomean_kept': k_geomean,
        'k_dn_per_s_per_if_median_all': median_all,
        'scatter_fraction_kept': math.expm1(spread_log),
        'exposure_exponent': _finite(coef[1]),
        'exposure_exponent_error': _finite(err[1]),
        'sun_distance_inverse_square_exponent': _finite(coef[2]),
        'sun_distance_inverse_square_exponent_error': _finite(err[2]),
        'degrees_of_freedom': dof,
        'follows_model': follows,
    }


#: The raw DN below which a light-transfer curve's points set its linear slope.
LINEAR_RANGE_DN = 100.0

#: The most holdings readers at once.
RESPONSE_WORKERS = 4


def _response_job(job: tuple[dict[str, Any], float, float]) -> dict[str, Any]:
    """The response of one frame (a picklable wrapper for the worker pool)."""
    row, k_dn_per_if, bias_dn = job
    return {
        'camera': row['camera'],
        'frame': row['frame'],
        **_frame_response(row, k_dn_per_if, bias_dn),
    }


def _light_transfer_ratio(curve: dict[str, Any]) -> list[float]:
    """The curve's signal over the line through its points below ``LINEAR_RANGE_DN``."""
    lum = np.array(curve['luminance'])
    dn = np.array(curve['mean_dn']) - curve['mean_dn'][0]
    low = (dn > 0.0) & (dn < LINEAR_RANGE_DN)
    slope = float((dn[low] * lum[low]).sum() / (lum[low] ** 2).sum())
    return [float(x) for x in dn[1:] / (slope * lum[1:])]


def _main_response(holdings: Path, out_dir: Path) -> None:
    """Measure the response at high signal on the kept frames and read the archive's curves."""
    with open(out_dir / 'frames.csv', newline='') as handle:
        kept = [r for r in csv.DictReader(handle) if r['status'] == 'ok']
    volumes = {v.name: v for v in _volume_dirs(holdings)}
    jobs = []
    for r in kept:
        directory = volumes[r['volume']] / 'DATA' / f'{r["frame"][:6]}XX'
        row = {'camera': r['camera'], 'frame': r['frame'], 'path': directory}
        jobs.append((row, float(r['k_dn_per_if']), float(r['bias_dn'])))
    with multiprocessing.Pool(RESPONSE_WORKERS) as pool:
        results = pool.map(_response_job, jobs, chunksize=4)
    cameras: dict[str, Any] = {}
    for camera in sorted({res['camera'] for res in results}):
        frames = [res for res in results if res['camera'] == camera]
        bins = []
        for index, (low, high) in enumerate(itertools.pairwise(RESPONSE_EDGES_DN)):
            entries = [f['bins'][index] for f in frames if 'median_ratio' in f['bins'][index]]
            entry: dict[str, Any] = {'low': low, 'high': high, 'frames': len(entries)}
            if entries:
                entry['pixels'] = sum(e['pixels'] for e in entries)
                entry['median_ratio'] = float(np.median([e['median_ratio'] for e in entries]))
                entry['median_predicted_dn'] = float(
                    np.median([e['median_predicted_dn'] for e in entries])
                )
                entry['saturated_fraction'] = float(
                    sum(e['saturated_fraction'] * e['pixels'] for e in entries) / entry['pixels']
                )
            bins.append(entry)
        cameras[camera] = {'frames': len(frames), 'bins': bins}
    curves = {}
    cam_of = {
        'VG1_NA': 'vgiss_1_nac',
        'VG1_WA': 'vgiss_1_wac',
        'VG2_NA': 'vgiss_2_nac',
        'VG2_WA': 'vgiss_2_wac',
    }
    for path in sorted(
        holdings.glob('volumes/VGISS_5xxx/VGISS_5[12][12][04]/CALIB/MIPL/FICOR77_*.DAT')
    ):
        stem = path.stem.removeprefix('FICOR77_')
        try:
            curve = read_light_transfer(path)
        except ValueError:
            continue  # the file's luminance list is not a usable curve
        curve['signal_over_linear'] = _light_transfer_ratio(curve)
        curves[f'{cam_of[stem[:6]]}/{stem[7:]}'] = curve
    summary = {
        'unit': 'raw signal over the line fitted below SATURATION_MARGIN_DN',
        'cameras': cameras,
        'archive_light_transfer': curves,
    }
    (out_dir / 'response.json').write_text(json.dumps(summary, indent=2, sort_keys=True) + '\n')
    print(json.dumps(summary, indent=2, sort_keys=True))


def main() -> None:
    """Select the frames, fit each, and write the per-frame table and the summary."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out-dir', type=Path, default=Path(__file__).parent / 'results')
    parser.add_argument(
        '--response', action='store_true', help='measure the response at high signal'
    )
    parser.add_argument(
        '--read-noise', action='store_true', help='measure the read noise on dark-frame pairs'
    )
    args = parser.parse_args()
    holdings = Path(os.environ['PDS3_HOLDINGS_DIR'])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.response:
        _main_response(holdings, args.out_dir)
        return
    if args.read_noise:
        _main_read_noise(holdings, args.out_dir)
        return
    rows, skipped = _load_rows(holdings)
    _furnish_ephemeris()
    chosen: list[dict[str, Any]] = []
    for (_camera, _filter), queue in _candidates(rows).items():
        good = 0
        for row in queue[:MAX_TRIED]:
            if good >= GOOD_WANTED:
                break
            row['sun_au'] = _sun_distance_au(row)
            row.update(_frame_fit(row))
            good += row['status'] == 'ok'
            chosen.append(row)
    fields = [
        'camera',
        'filter',
        'system',
        'volume',
        'frame',
        'shutter',
        'scan',
        'target',
        'time_utc',
        'exposure_sec',
        'sun_au',
        'status',
        'k_dn_per_if',
        'bias_dn',
        'rms_dn',
        'lit_pixels',
        'kept_pixels',
        'if_p50',
        'dn_p50',
    ]
    with open(args.out_dir / 'frames.csv', 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction='ignore')
        writer.writeheader()
        for row in sorted(chosen, key=lambda r: (r['camera'], r['system'], r['frame'])):
            writer.writerow(row)
    summary: dict[str, Any] = {
        'reference_sun_distance_au': REFERENCE_SUN_DISTANCE_AU,
        'unit': 'raw DN per second per unit I/F, at the reference Sun distance',
        'frames_tried_per_camera_and_filter_at_most': MAX_TRIED,
        'volumes_skipped_for_index_row_mismatch': skipped,
        'cameras': {},
    }
    for camera in sorted(set(CAMERAS.values())):
        entry: dict[str, Any] = {}
        for filter_name in sorted({r['filter'] for r in chosen if r['camera'] == camera}):
            group = [r for r in chosen if r['camera'] == camera and r['filter'] == filter_name]
            good = [r for r in group if r['status'] == 'ok']
            summary_f = _camera_summary(good) if good else {'frames_fitted': 0}
            summary_f['frames_tried'] = len(group)
            summary_f['has_value'] = (
                summary_f.get('frames_kept', 0) >= MIN_FRAMES_FOR_VALUE
                and summary_f.get('scatter_fraction_kept', 1.0) <= MAX_SCATTER_FOR_VALUE
            )
            entry[filter_name] = summary_f
        summary['cameras'][camera] = entry
    (args.out_dir / 'dn_scale.json').write_text(
        json.dumps(summary, indent=2, sort_keys=True) + '\n'
    )
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
