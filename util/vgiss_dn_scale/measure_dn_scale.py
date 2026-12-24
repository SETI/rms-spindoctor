"""Measure each Voyager camera's raw DN per unit I/F, per second and per Sun distance.

Usage::

    python util/vgiss_dn_scale/measure_dn_scale.py [--out-dir DIR]

Source: the RAW, CLEANED, and CALIB products of the Voyager ISS PDS3 volumes
(``$PDS3_HOLDINGS_DIR/volumes/VGISS_*``), selected through each volume's ``INDEX.LBL`` read
with ``pdstable``.  A volume whose index table disagrees with its label in row count cannot
be read by ``pdstable`` and is skipped, and the skipped volumes are listed in the output.

Method.  The archive's CALIB product is the CLEANED product with the dark current
subtracted and the flat field removed, then scaled to I/F (each label's
``REFLECTANCE_SCALING_FACTOR``, 1e-4 or 1e-5 per count, which the script reads per frame).
Its scale folds in the exposure and the Sun distance, so the raw 8-bit DN of a pixel against
the same pixel's I/F is the camera's response of that frame.  For each selected frame the script
fits, pixel for pixel,

    DN_raw = bias + k_frame * (I/F)

over the illuminated pixels, using an ordinary least-squares line with iterated 3-sigma
clipping.  A pixel is used only if the RAW and CLEANED products agree there (the ground
pipeline edited no reseau mark, dropout, or bad line there), its RAW DN is below the
saturation margin, its CALIB value is below the 16-bit clip, and it lies off the 10-pixel
border.  An illuminated pixel has an I/F above the frame's median by six times its
robust sky scatter, so the fit takes the lit target and leaves the sky.  Each frame's slope is
then normalized to the exposure ``t`` and to the target's Sun distance ``r``:

    K = k_frame / (t * (r_ref / r) ** 2)

in raw DN per second per unit I/F at the reference distance ``r_ref``.  Only frames in the low
gain state with a lit shutter mode are used (the scan rate is kept in the table).  Each
camera's frames are grouped by the label's ``FILTER_NAME`` and each (camera, filter) group is
fitted on its own, since a filter's passband sets its raw DN per unit I/F.  A filter with
fewer than ``MIN_FRAMES_FOR_VALUE`` kept frames is reported and given no value.

The target's Sun distance is the heliocentric distance of its planet's barycenter at the
frame's start time, from the planetary ephemeris and the leapseconds kernel under
``$OOPS_RESOURCES/SPICE/General``.

For each camera the script also fits ``log k_frame = a + p log t + q log (1 / r**2)``.  The
model of the simulator has ``p = q = 1``, so the fitted exponents and their errors say
whether the data follow it.

Outputs, in ``--out-dir`` (default ``util/vgiss_dn_scale/results``):

* ``frames.csv``: one row per fitted frame, including the rejected ones with the reason.
* ``dn_scale.json``: the per-camera fitted value, its scatter, and its exponent test.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import cspyce
import numpy as np
import pdsparser
import pdstable

#: The reference Sun distance, in AU, that the per-camera value is normalized to.
REFERENCE_SUN_DISTANCE_AU = 9.5

#: Pixels at or above this raw DN are excluded: the 8-bit ADC saturates at 255 and the
#: vidicon compresses near its full scale, where the archive's linearization is steepest.
SATURATION_MARGIN_DN = 180

#: Pixels below this raw DN are excluded: they sit within the dark and bias level, where
#: the archive's dark subtraction dominates the I/F.
FLOOR_DN = 25

#: The CALIB product is a 16-bit integer, so a count this close to its limit is clipped.
CALIB_CLIP_COUNTS = 32700

#: Pixels this close to the frame edge are left out (the resample and the reseau rim).
BORDER_PX = 10

#: An illuminated pixel has an I/F above the frame's median (its sky) by this many robust
#: standard deviations (1.4826 times the median absolute deviation).
ILLUMINATED_SIGMAS = 6.0

#: The fewest illuminated pixels a frame needs for its fit to be kept.
MIN_PIXELS = 3000

#: The fits a camera takes before it stops, and the good fits it needs to stop early.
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

#: A frame's sky level is the median I/F of the GEOMED interior pixels that lie below the
#: frame's own floor (the I/F at which its fit puts the raw DN at ``FLOOR_DN``, where a pixel
#: sits within the dark and bias level).  The floor comes from the lit pixels' fit, so the
#: sky population does not depend on the frame's median, which a target that fills the frame
#: raises.  A frame with fewer such pixels than this has no sky level.
MIN_SKY_PIXELS = 3000

#: The interior of the 1000 by 1000 GEOMED product that the sky level is read from, which
#: leaves out the resample border.
GEOMED_INTERIOR = slice(100, 900)

#: The sky pedestal of a calibrated frame, in raw DN, that the simulator keeps above 0 so that
#: no digitized sky pixel reads 0 or less; the summary states it in I/F at an effective
#: exposure of ``SKY_EXPOSURE_SEC``, the exposure of a scene that states none.
SKY_DN = 1.5

#: The effective exposure (exposure scaled to the reference Sun distance) at which the sky
#: pedestal is stated.
SKY_EXPOSURE_SEC = 1.0

#: The shutter modes of a lit exposure: one camera alone, or both cameras together.
LIT_SHUTTER_MODES = ('NAONLY', 'WAONLY', 'BOTSIM', 'BOTALT', 'BSIMAN')

#: The fewest usable frames for which a camera's exponents are fitted.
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


def _geomed_sky_if(frame_dir: Path, frame: str, floor_if: float) -> tuple[float | None, int]:
    """The sky level, in I/F, of a frame's GEOMED product, and the pixels it is read from.

    The sky is the pixels of the product's interior below ``floor_if``, so that a target
    which fills the frame leaves few of them rather than moving the sky level up.

    Parameters:
        frame_dir: The directory of the frame's products.
        frame: The frame's name, such as ``C2676527``.
        floor_if: The I/F below which a pixel is sky: where the frame's fit puts the raw DN at
            ``FLOOR_DN``.

    Returns:
        The median I/F of the interior pixels below ``floor_if``, or None when fewer than
        ``MIN_SKY_PIXELS`` of them lie there, and the count of those pixels.
    """
    label = pdsparser.PdsLabel.from_file(frame_dir / f'{frame}_GEOMED.LBL')
    offset = (int(label['^IMAGE_offset']) - 1) * int(label['RECORD_BYTES'])
    lines, samples = int(label['IMAGE']['LINES']), int(label['IMAGE']['LINE_SAMPLES'])
    scale = float(label['IMAGE']['REFLECTANCE_SCALING_FACTOR'])
    data = np.fromfile(frame_dir / f'{frame}_GEOMED.IMG', dtype='<i2', offset=offset)
    interior = data[: lines * samples].reshape(lines, samples)[GEOMED_INTERIOR, GEOMED_INTERIOR]
    values = interior.astype(float) * scale
    sky = values[values < floor_if]
    if sky.size < MIN_SKY_PIXELS:
        return None, int(sky.size)
    return float(np.median(sky)), int(sky.size)


def _fit_line(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float, int]:
    """OLS of y on x with iterated 3-sigma clipping: slope, intercept, rms, pixels kept."""
    keep = np.ones(x.size, dtype=bool)
    slope = intercept = rms = 0.0
    for _ in range(8):
        slope, intercept = np.polyfit(x[keep], y[keep], 1)
        resid = y - (intercept + slope * x)
        rms = float(np.std(resid[keep]))
        new = np.abs(resid) < 3.0 * rms
        if new.sum() == keep.sum():
            break
        keep = new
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
    sky_if, sky_pixels = _geomed_sky_if(directory, frame, (FLOOR_DN - intercept) / slope)
    return {
        'status': 'ok',
        'k_dn_per_if': slope,
        'bias_dn': intercept,
        'rms_dn': rms,
        'lit_pixels': int(lit.sum()),
        'kept_pixels': kept,
        'sky_if': sky_if,
        'sky_pixels': sky_pixels,
        'if_p50': float(np.percentile(x, 50)),
        'dn_p50': float(np.percentile(y, 50)),
    }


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
    for _ in range(10):
        coef, _, _, _ = np.linalg.lstsq(design[keep], target[keep], rcond=None)
        resid = target - design @ coef
        dof = int(keep.sum()) - columns
        sigma = math.sqrt(float(resid[keep] @ resid[keep]) / max(dof, 1))
        new = np.abs(resid) < max(3.0 * sigma, 1e-12)
        if (new == keep).all() or new.sum() <= columns + 1:
            break
        if np.linalg.matrix_rank(design[new]) < columns:
            break
        keep = new
    cov = sigma**2 * np.linalg.inv(design[keep].T @ design[keep])
    return coef, np.sqrt(np.diag(cov)), keep, sigma, dof


def _camera_summary(fits: list[dict[str, Any]]) -> dict[str, Any]:
    """The fitted K, its scatter, and the exponent test for one camera's good frames.

    The model is ``k_frame = K * t * (r_ref / r) ** 2``.  The summary fits the exponents of
    ``log k_frame = a + p log t + q log (1 / r**2)`` with 3-sigma clipping of frames and
    calls the model followed when both exponents lie within ``EXPONENT_TOLERANCE`` of 1 and the
    clipped fraction is under ``MAX_CLIPPED_FRACTION``.  K is the geometric mean over the kept
    frames of the normalized value, and its scatter the standard deviation of the logarithm.
    The sky pedestal is ``SKY_DN`` raw DN over the camera's scale at an effective exposure
    (the exposure scaled to the reference Sun distance) of ``SKY_EXPOSURE_SEC``, and the
    summary states the median sky level of the frames' GEOMED products beside it, and names
    each frame left out of that median for having fewer than ``MIN_SKY_PIXELS`` sky pixels,
    with the count it had.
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
    if fit is not None:
        follows = bool(
            abs(coef[1] - 1.0) <= EXPONENT_TOLERANCE
            and abs(coef[2] - 1.0) <= EXPONENT_TOLERANCE
            and clipped <= MAX_CLIPPED_FRACTION
        )
    k_geomean = math.exp(float(np.mean(log_ratio)))
    effective_exposure = float(np.median((t * (REFERENCE_SUN_DISTANCE_AU / r) ** 2)[keep]))
    skies = np.array([f['sky_if'] for f in fits if f.get('sky_if') is not None], dtype=float)
    no_sky = {f['frame']: f['sky_pixels'] for f in fits if f.get('sky_if') is None}
    return {
        'median_effective_exposure_sec_kept': effective_exposure,
        'calibrated_sky_if_for_1p5_dn_at_1s': SKY_DN / (k_geomean * SKY_EXPOSURE_SEC),
        'sky_if_frames': int(skies.size),
        'sky_if_omitted_for_too_few_sky_pixels': no_sky,
        'sky_if_median': float(np.median(skies)) if skies.size else None,
        'sky_if_range': [float(skies.min()), float(skies.max())] if skies.size else None,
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


def main() -> None:
    """Select the frames, fit each, and write the per-frame table and the summary."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out-dir', type=Path, default=Path(__file__).parent / 'results')
    args = parser.parse_args()
    holdings = Path(os.environ['PDS3_HOLDINGS_DIR'])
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
    args.out_dir.mkdir(parents=True, exist_ok=True)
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
        'sky_if',
        'sky_pixels',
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
        'frames_tried_per_camera_at_most': MAX_TRIED,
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
