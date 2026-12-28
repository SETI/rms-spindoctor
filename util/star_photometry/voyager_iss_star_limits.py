"""Measure Voyager ISS star fields for the photometric star limit and the star PSF.

The navigator reads the geometrically corrected product (``*_GEOMED.IMG``, 1000 x 1000), which
the archive's pipeline has resampled and scaled to I/F, so a star's value there does not scale
with exposure.  The vidicon's own signal, which does, is the raw DN of the cleaned product
(``*_CLEANED.IMG``, 800 x 800: the raw image with the reseau marks, known blemishes, and spikes
removed, in the raw geometry).  So this program finds the pointing and measures detection and
the PSF on the navigator's image, and measures each star's DN on the cleaned image at the same
point, carried across by the archive's own tiepoints (``*_GEOMA.TAB``: GEOMED line and sample
to CALIB line and sample, the CALIB and CLEANED geometries being the same).

Frames come from the cumulative PDS3 index of each Voyager ISS volume set: GEOMED products
inside the epochs the local SPICE kernels cover, whose target is not a dark, calibration-lamp,
or plaque frame, and whose inventory does not list a planet (so the field holds stars and at most
moons), exposed at least half a second (NAC) or a tenth of a second (WAC).  Every camera,
filter, and exposure range present is sampled: within each group of encounter, camera, filter,
and exposure octave, up to ``--per-group`` frames evenly spaced in the index.  The vidicon's
gain state comes from ``GAIN_MODE`` (every frame in these volumes says ``LOW``) and its readout
from ``SCAN_MODE``.

The simulator's PSF kernels are measured on the raw product instead (``*_RAW.IMG``, 800 x 800
8-bit DN), because the archive's despike step, which makes the cleaned product, also cuts the
sharp cores of faint stars.  :func:`extract_raw_cutouts` takes a star-limit run's output and
cuts each fixed frame's isolated stars out of its raw image at the frame's own pointing,
carried across by the tiepoints, and refits each frame's translation and twist on the raw
stars (:func:`raw_star_cutouts`).  The kernel is then fitted with
:func:`util.star_photometry.star_field.fit_psf_kernel` and carried to GEOMED pixels with
:func:`util.star_photometry.star_psf_summary.resampled_kernel`.

Usage::

    python -m util.star_photometry.voyager_iss_star_limits OUT.jsonl [--per-group 5]
        [--workers 4] [--limit N] [--only ID ...] [--max-stars N]
    python -m util.star_photometry.voyager_iss_star_limits CUTS.npz --raw-cutouts-from OUT.jsonl
        [--workers 4]
"""

from __future__ import annotations

import argparse
import csv
import functools
import json
import math
import multiprocessing
import os
import traceback
import uuid
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import scipy.interpolate
from numpy.typing import NDArray
from pdstable import PdsTable
from util.cohort_curation.pdsmeta import _label_widened_to_formats
from util.sim_realism.planet_frames import spice_windows
from util.star_photometry.frame_measure import (
    FrameInput,
    MeasureParams,
    deep_config,
    measure_frame,
    run_frames,
)
from util.star_photometry.star_field import KernelStarFit, StarCutout, fit_kernel_star
from util.star_photometry.star_psf_summary import width_rows, width_summary
from vicar import VicarImage

from spindoctor.obs import ObsVoyagerISS

__all__ = [
    'PARAMS',
    'FrameTwist',
    'cleaned_cores',
    'extract_raw_cutouts',
    'fit_frame_twist',
    'frame_raw_cutouts',
    'geoma_map',
    'geomed_stretch',
    'geomed_stretch_grid',
    'main',
    'measure',
    'raw_star_cutouts',
    'reseau_mask',
    'voyager_frames',
]

FloatArray = NDArray[np.float64]

#: A map from GEOMED to raw positions, ``(N, 2)`` array-index ``(v, u)`` in and out.
GeomaMap = Callable[[FloatArray], FloatArray]

#: The volume sets of the four Voyager ISS planetary encounters.
VOLUME_SETS = ('VGISS_5xxx', 'VGISS_6xxx', 'VGISS_7xxx', 'VGISS_8xxx')

#: The usable observation windows of the local SPICE kernels (inclusive ISO dates), from the
#: Voyager ISS entry of ``util/cohort_curation/spice_coverage.json``.  The windows cover the
#: Voyager encounters except the days without pointing listed in that file's notes.
SPICE_WINDOWS = tuple(
    (f'{start:%Y-%m-%d}', f'{stop:%Y-%m-%d}') for start, stop in spice_windows()['VGISS']
)

#: Targets whose frames do not show a star field.
EXCLUDED_TARGETS = frozenset({'DARK', 'CAL LAMPS', 'PLAQUE'})

#: Inventory entries that mean a planet is in the field.
PLANETS = frozenset({'JUPITER', 'SATURN', 'URANUS', 'NEPTUNE'})

#: Shortest exposure sampled per camera (seconds): below it a star bright enough to show
#: (V 7-8 in the NAC) is rarely in the field (0.4 degree in the NAC), so the frame cannot be
#: fixed from stars.
MIN_EXPOSURE_S = {'NAC': 0.5, 'WAC': 0.1}

#: The 8-bit DN at which the vidicon's ADC saturates.
SATURATION_DN = 255.0

#: The catalog's star budget for the deep query.
DEEP_MAX_STARS = 3000

#: Columns read from ``VGISS_n999_index.tab`` (in the order the table label names them).
_INDEX_COLUMNS = [
    'VOLUME_NAME',
    'PRODUCT_ID',
    'TARGET_NAME',
    'IMAGE_TIME',
    'INSTRUMENT_NAME',
    'SCAN_MODE',
    'SHUTTER_MODE',
    'GAIN_MODE',
    'FILTER_NAME',
    'EXPOSURE_DURATION',
]

#: The spelling of the index's spacecraft name for each spacecraft digit.
_SPACECRAFT_NAME = 'VOYAGER {}'

#: Targets that are star fields or a bare patch of sky rather than a body.
_STAR_TARGETS = frozenset({'SKY', 'VEGA', 'TAURUS', 'THETA CAR', 'SCORPIUS', 'ORION'})

#: GEOMED product suffix, and the cleaned and tiepoint products beside it.
_GEOMED, _CLEANED, _GEOMA = '_GEOMED.IMG', '_CLEANED.IMG', '_GEOMA.TAB'

PARAMS = MeasureParams(
    catalog_depth_mag=4.0,
    highpass_size=21,
    smooth_sigma=1.0,
    peak_threshold_snr=5.0,
    edge_px=16,
    max_peaks=300,
    max_vote_stars=60,
    search_px=400.0,
    vote_bin_px=1.5,
    agree_px=1.5,
    min_agree=3,
    max_chance_probability=1e-3,
    detect_search_px=2.0,
    noise_inner=6.0,
    noise_outer=12.0,
    box_half=2,
    aperture_px=3.0,
    big_aperture_px=6.0,
    sky_inner=8.0,
    sky_outer=13.0,
    blend_px=10.0,
    blend_dmag=2.5,
    saturation_dn=SATURATION_DN,
    max_smear_px=1.0,
    psf_min_snr=20.0,
    psf_half=6,
    ee_r_max=8.0,
    ee_n_bins=16,
    highpass_subsample=2,
    missing_value=0.0,
    width_agree_px=3.0,
)


def _in_spice_window(time: str) -> bool:
    """Return whether an index ``IMAGE_TIME`` lies in a SPICE-covered epoch.

    Parameters:
        time: The ISO time.

    Returns:
        True inside a window.
    """
    day = time[:10]
    return any(start <= day <= stop for start, stop in SPICE_WINDOWS)


def _exposure_octave(texp: float) -> int:
    """Return the base-2 octave of an exposure, the sampling group's exposure key.

    Parameters:
        texp: Exposure in seconds.

    Returns:
        ``floor(log2(texp))``, or -99 for a non-positive exposure.
    """
    return math.floor(math.log2(texp)) if texp > 0 else -99


def _priority(frame: FrameInput) -> tuple[bool, float, str]:
    """Return the sort key that puts long exposures of sky and star targets first.

    Parameters:
        frame: The frame.

    Returns:
        A key that sorts frames of a sky or star target before the rest, each longest
        exposure first, with the image ID breaking ties.
    """
    return (frame.extra['target'] not in _STAR_TARGETS, -frame.texp, frame.image_id)


def voyager_frames(
    holdings: Path, per_group: int | None, *, spacecraft: str | None = None
) -> list[FrameInput]:
    """Return Voyager ISS star-field frames from the PDS3 indexes.

    Parameters:
        holdings: The PDS3 holdings root (``$PDS3_HOLDINGS_DIR``).
        per_group: The most frames kept per encounter, camera, filter, and exposure
            octave; None keeps every frame, ordered so that long exposures of sky and star
            targets come first (:func:`_priority`).
        spacecraft: The spacecraft digit (``'1'`` or ``'2'``) to keep, or None for both.

    Returns:
        The frames.
    """
    groups: dict[tuple[str, str, str, int], list[FrameInput]] = defaultdict(list)
    for volume_set in VOLUME_SETS:
        stem = volume_set.replace('xxx', '999')
        meta = holdings / 'metadata' / volume_set / stem
        bodies: dict[str, list[str]] = {}
        with (meta / f'{stem}_inventory.csv').open() as fh:
            for fields in csv.reader(fh):
                bodies[Path(fields[1].strip()).name.split('_')[0]] = [b.strip() for b in fields[3:]]
        label = meta / f'{stem}_index.lbl'
        # The volume sets name the spacecraft column differently.
        host_column = (
            'INSTRUMENT_HOST_NAME'
            if 'INSTRUMENT_HOST_NAME' in label.read_text()
            else 'SPACECRAFT_NAME'
        )
        table = PdsTable(
            label,
            label_contents=_label_widened_to_formats(label),
            columns=[*_INDEX_COLUMNS, host_column],
        )
        for row in table.dicts_by_row():
            product = str(row['PRODUCT_ID']).strip()
            if not product.endswith(_GEOMED):
                continue
            target = str(row['TARGET_NAME']).strip()
            if target in EXCLUDED_TARGETS:
                continue
            if spacecraft is not None and str(row[host_column]).strip() != (
                _SPACECRAFT_NAME.format(spacecraft)
            ):
                continue
            if not _in_spice_window(str(row['IMAGE_TIME'])):
                continue
            image_id = product.split('_')[0]
            if PLANETS & set(bodies.get(image_id, [])):
                continue
            texp = float(row['EXPOSURE_DURATION'])
            camera = 'NAC' if str(row['INSTRUMENT_NAME']).strip().startswith('NARROW') else 'WAC'
            if texp < MIN_EXPOSURE_S[camera]:
                continue
            volume = str(row['VOLUME_NAME']).strip()
            path = (
                holdings / 'volumes' / volume_set / volume / 'DATA' / f'{image_id[:6]}XX' / product
            )
            frame = FrameInput(
                image_id=image_id,
                path=str(path),
                camera=camera,
                filter_name=str(row['FILTER_NAME']).strip(),
                gain_state=str(row['GAIN_MODE']).strip(),
                mode=str(row['SCAN_MODE']).strip(),
                texp=texp,
                extra={
                    'volume': volume,
                    'target': target,
                    'shutter': str(row['SHUTTER_MODE']).strip(),
                    'moons': bodies.get(image_id, []),
                },
            )
            key = (volume_set, camera, frame.filter_name, _exposure_octave(texp))
            groups[key].append(frame)
    if per_group is None:
        return sorted((frame for members in groups.values() for frame in members), key=_priority)
    sample: list[FrameInput] = []
    for key in sorted(groups):
        members = groups[key]
        if len(members) <= per_group:
            sample += members
            continue
        picks = np.linspace(0, len(members) - 1, per_group).round().astype(int)
        sample += [members[i] for i in sorted(set(picks.tolist()))]
    return sample


def geoma_map(table: Path) -> scipy.interpolate.LinearNDInterpolator:
    """Return the GEOMED-to-CALIB position map of a Voyager image from its tiepoint table.

    The table's rows are ``index, output line, output sample, input line, input sample`` in
    the one-based coordinates of VICAR (the first pixel's center is line 1, sample 1); output
    is the GEOMED image and input the CALIB image.  The map is piecewise linear over the
    tiepoints' triangulation.

    Parameters:
        table: The ``*_GEOMA.TAB`` file.

    Returns:
        An interpolator taking ``(line, sample)`` GEOMED array-index positions to CALIB
        array-index positions (NaN outside the tiepoint mesh).
    """
    rows = np.loadtxt(table, delimiter=',')
    points = np.unique(rows[:, 1:5], axis=0)
    return scipy.interpolate.LinearNDInterpolator(points[:, 0:2] - 1.0, points[:, 2:4] - 1.0)


#: The raw product and the reseau table beside a GEOMED product.
_RAW, _RESLOC = '_RAW.IMG', '_RESLOC.TAB'

#: The side of a raw frame (pixels) and its center in array-index coordinates, the point
#: a frame's twist turns about.
RAW_SIZE = 800
RAW_CENTER = (RAW_SIZE - 1) / 2.0

#: Half-sizes (pixels) of a star's raw cutout and of its GEOMED cutout.
RAW_CUTOUT_HALF = 13
GEOMED_CUTOUT_HALF = 14

#: A raw cutout keeps at least this many pixels (pixels) from the frame's edge.
RAW_EDGE_MARGIN_PX = 2

#: A star is isolated when no catalog star less than :data:`ISOLATION_DMAG` magnitudes
#: fainter lies within :data:`ISOLATION_RAW_PX` raw pixels of it.
ISOLATION_RAW_PX = 14.0
ISOLATION_DMAG = 3.0

#: Raw pixels within this distance of a reseau mark are left out of a cutout ...
RESEAU_MASK_PX = 3.5

#: ... and a star within this distance of one is not cut out.
RESEAU_EXCLUDE_PX = 6.0

#: Pixels within this distance (raw pixels) of a star's predicted center are its core,
#: where a value the archive's cleaning changed is still the star's own.
CORE_RADIUS_RAW_PX = 2.5

#: The sky of a raw cutout is the pixels at least this far (pixels) from its center.
RAW_SKY_INNER_PX = 7.0

#: The least fraction of a raw cutout's pixels that must be usable.
MIN_VALID_FRACTION = 0.85

#: The least peak (DN above the sky) of a star that is cut out.
RAW_MIN_PEAK_DN = 8.0

#: The kernel and half-width that place each star's center before the frame's twist
#: is fitted.
PROVISIONAL_KERNEL = {'sigma_v': 0.8, 'sigma_u': 0.8, 'w': 0.0, 'r0': 2.0, 'n': 3.0}
PROVISIONAL_TRUNCATION_PX = 8

#: A star whose fitted center lies farther than this (raw pixels) from its frame's
#: translation and twist is left out of that fit.
TWIST_REJECT_PX = 1.0

#: How many times a frame's twist is refitted after rejecting stars.
TWIST_ITERATIONS = 6

#: Stars a frame needs for its twist to be fitted; with fewer only a translation is.
TWIST_MIN_STARS = 3

#: A gain so large that a star's shot noise is negligible, for the provisional centers.
_NO_SHOT_E_PER_DN = 1.0e6


def reseau_mask(reseau_vu: FloatArray, *, size: int, radius_px: float) -> NDArray[np.bool_]:
    """Return the pixels of a square frame within a distance of any reseau mark.

    Parameters:
        reseau_vu: The marks' ``(v, u)`` positions, one row per mark, in array-index
            coordinates.
        size: The frame's side, in pixels.
        radius_px: The distance, in pixels.

    Returns:
        A ``(size, size)`` mask, True near a mark.
    """
    mask = np.zeros((size, size), dtype=bool)
    reach = math.ceil(radius_px)
    for mv, mu in reseau_vu:
        if not (-reach <= mv <= size - 1 + reach and -reach <= mu <= size - 1 + reach):
            continue
        sv = slice(max(round(mv) - reach, 0), min(round(mv) + reach + 1, size))
        su = slice(max(round(mu) - reach, 0), min(round(mu) + reach + 1, size))
        gv, gu = np.mgrid[sv, su]
        mask[sv, su] |= np.hypot(gv - mv, gu - mu) <= radius_px
    return mask


def _raw_sky(cut: FloatArray, valid: NDArray[np.bool_]) -> tuple[float, float]:
    """Return a raw cutout's sky level and variance from its outer usable pixels.

    The variance is that of the pixels within three standard deviations (plus half a DN,
    for the rounding) of the median, iterated five times.

    Parameters:
        cut: The cutout.
        valid: Its usable pixels.

    Returns:
        ``(median, variance)`` in DN and DN squared.
    """
    gv, gu = np.mgrid[: cut.shape[0], : cut.shape[1]]
    middle = (cut.shape[0] - 1) / 2.0
    values = cut[(np.hypot(gv - middle, gu - middle) >= RAW_SKY_INNER_PX) & valid]
    median = float(np.median(values))
    keep = values
    for _ in range(5):
        keep = values[np.abs(values - median) < 3.0 * keep.std() + 0.5]
    return median, float(keep.var())


@dataclass(frozen=True)
class FrameTwist:
    """A frame's translation and twist, fitted to its stars' centers.

    Attributes:
        shift_v: The translation along lines (pixels).
        shift_u: The translation along samples (pixels).
        twist_rad: The rotation about the frame's center (radians, small).
        model: ``'translation_twist'``, ``'translation'``, or ``'none'`` when no star is
            left to fit.
        used: Which stars the final fit used.
        converged: Whether the stars within the rejection cutoff of the final model are
            exactly the stars it used.  False when the iteration limit came first, and when
            every star was rejected, since the identity then returned fits the stars it
            left out.
    """

    shift_v: float
    shift_u: float
    twist_rad: float
    model: str
    used: NDArray[np.bool_]
    converged: bool = True

    def apply(self, v: FloatArray, u: FloatArray, center: float) -> tuple[FloatArray, FloatArray]:
        """Return predicted positions moved by the translation and twist.

        Parameters:
            v: Predicted lines.
            u: Predicted samples.
            center: The center the twist turns about (the same for both axes).

        Returns:
            The moved ``(v, u)``.
        """
        dv, du = v - center, u - center
        return (
            dv + self.shift_v - self.twist_rad * du + center,
            du + self.shift_u + self.twist_rad * dv + center,
        )


def fit_frame_twist(
    predicted: FloatArray,
    measured: FloatArray,
    *,
    center: float,
    reject_px: float = TWIST_REJECT_PX,
) -> FrameTwist:
    """Fit a frame's translation and small twist to its stars' measured centers.

    The twist turns about ``center`` on both axes.  With at least
    :data:`TWIST_MIN_STARS` stars in the fit, the translation and twist are solved by
    linear least squares on the small-angle form; with fewer, the translation alone is
    the mean shift.  A star farther than ``reject_px`` from the fit is left out and the
    fit repeated, up to :data:`TWIST_ITERATIONS` times, until the stars used stop
    changing.

    Parameters:
        predicted: The stars' predicted ``(v, u)``, one row per star.
        measured: Their measured ``(v, u)``.
        center: The point the twist turns about.
        reject_px: The largest distance from the fit (pixels) a used star may lie.

    Returns:
        The fit.
    """
    pv, pu = predicted[:, 0] - center, predicted[:, 1] - center
    mv, mu = measured[:, 0] - center, measured[:, 1] - center
    used = np.ones(len(predicted), dtype=bool)
    twist = FrameTwist(0.0, 0.0, 0.0, 'none', ~used)
    for iteration in range(TWIST_ITERATIONS):
        count = int(used.sum())
        if count == 0:
            return FrameTwist(0.0, 0.0, 0.0, 'none', used, converged=False)
        if count >= TWIST_MIN_STARS:
            design = np.zeros((2 * count, 3))
            design[0::2, 0] = 1.0
            design[0::2, 2] = -pu[used]
            design[1::2, 1] = 1.0
            design[1::2, 2] = pv[used]
            rhs = np.empty(2 * count)
            rhs[0::2] = mv[used] - pv[used]
            rhs[1::2] = mu[used] - pu[used]
            solution, *_ = np.linalg.lstsq(design, rhs, rcond=None)
            twist = FrameTwist(
                float(solution[0]),
                float(solution[1]),
                float(solution[2]),
                'translation_twist',
                used,
            )
        else:
            twist = FrameTwist(
                float(np.mean(mv[used] - pv[used])),
                float(np.mean(mu[used] - pu[used])),
                0.0,
                'translation',
                used,
            )
        fv, fu = twist.apply(predicted[:, 0], predicted[:, 1], center)
        keep = np.hypot(measured[:, 0] - fv, measured[:, 1] - fu) < reject_px
        if np.array_equal(keep, used):
            break
        used = keep
        if iteration == TWIST_ITERATIONS - 1:
            return replace(twist, converged=False)
    return twist


def cleaned_cores(raw: FloatArray, cleaned: FloatArray, raw_vu: FloatArray) -> NDArray[np.bool_]:
    """Return which stars had a pixel of their core changed by the archive's cleaning.

    A star's core is the pixels within :data:`CORE_RADIUS_RAW_PX` of its position.  A core
    pixel whose raw and cleaned values differ was replaced by one of the cleaning steps,
    which also include line filling, reseau removal, and blemish removal.  This is a
    conservative test for any change to the core, and the despike step is the main cause:
    it takes the sharp core of a faint star for a spike, so the star's light in the
    cleaned, calibrated, and GEOMED products is short in its core and its shape there is
    not the camera's.

    Parameters:
        raw: The raw image (``*_RAW.IMG``).
        cleaned: The cleaned image (``*_CLEANED.IMG``), in the raw geometry.
        raw_vu: The stars' raw ``(v, u)`` array-index positions, one row per star.  A NaN
            row (off the tiepoint mesh) is never flagged.

    Returns:
        One flag per star.
    """
    changed = raw != cleaned
    gv, gu = np.mgrid[: raw.shape[0], : raw.shape[1]]
    reach = math.ceil(CORE_RADIUS_RAW_PX)
    flags = np.zeros(len(raw_vu), dtype=bool)
    for k, (v, u) in enumerate(raw_vu):
        if not (math.isfinite(v) and math.isfinite(u)):
            continue
        window = (
            slice(max(round(v) - reach, 0), max(round(v) + reach + 1, 0)),
            slice(max(round(u) - reach, 0), max(round(u) + reach + 1, 0)),
        )
        core = np.hypot(gv[window] - v, gu[window] - u) < CORE_RADIUS_RAW_PX
        flags[k] = bool(np.any(changed[window] & core))
    return flags


def geomed_stretch_grid(mapping: GeomaMap, v: FloatArray, u: FloatArray) -> FloatArray:
    """Return the GEOMED pixels per raw pixel at GEOMED positions.

    The stretch is one over the square root of the area a GEOMED pixel covers in the raw
    frame, from the map's derivatives one pixel either side.

    Parameters:
        mapping: The GEOMED-to-raw map.
        v: The GEOMED lines.
        u: The GEOMED samples, of the same shape.

    Returns:
        The stretch at each position, NaN where the map is undefined.
    """
    flat_v, flat_u = np.ravel(v), np.ravel(u)

    def raw(dv: float, du: float) -> FloatArray:
        return mapping(np.column_stack([flat_v + dv, flat_u + du]))

    jac_v = (raw(1.0, 0.0) - raw(-1.0, 0.0)) / 2.0
    jac_u = (raw(0.0, 1.0) - raw(0.0, -1.0)) / 2.0
    area = np.abs(jac_v[:, 0] * jac_u[:, 1] - jac_v[:, 1] * jac_u[:, 0])
    with np.errstate(divide='ignore'):
        stretch = np.where(area > 0.0, 1.0 / np.sqrt(area), np.nan)
    return stretch.reshape(np.shape(v))


def geomed_stretch(mapping: GeomaMap, v: float, u: float) -> float:
    """Return the GEOMED pixels per raw pixel at one GEOMED position.

    Parameters:
        mapping: The GEOMED-to-raw map.
        v: The GEOMED line.
        u: The GEOMED sample.

    Returns:
        The stretch (:func:`geomed_stretch_grid`), or NaN where the map is undefined.
    """
    return float(geomed_stretch_grid(mapping, np.array([v]), np.array([u]))[0])


@dataclass(frozen=True)
class _CoreMeasures:
    """A raw cutout's core, usable pixels, sky, and peak for one assumed star center.

    Attributes:
        core: The pixels within :data:`CORE_RADIUS_RAW_PX` of the center.
        valid: The usable pixels.
        sky: The sky level (DN).
        sky_var: The sky's variance (DN squared).
        max_dn: The brightest usable core pixel (DN).
        peak: That pixel above the sky (DN).
    """

    core: NDArray[np.bool_]
    valid: NDArray[np.bool_]
    sky: float
    sky_var: float
    max_dn: float
    peak: float


def _core_measures(
    cut: FloatArray,
    despiked: NDArray[np.bool_],
    blocked: NDArray[np.bool_],
    center_v: float,
    center_u: float,
) -> _CoreMeasures | None:
    """Measure a raw cutout around an assumed star center, or None when it is unusable.

    A pixel is unusable when it is zero, blocked, or changed by the despike step outside
    the core.  The core's peak is read over its usable pixels.  The cutout is unusable
    when too few of its pixels are usable (:data:`MIN_VALID_FRACTION`), no core pixel is,
    or its core peaks too low (:data:`RAW_MIN_PEAK_DN`).

    Parameters:
        cut: The raw cutout.
        despiked: Where the despike step changed it.
        blocked: Where a reseau mark covers it.
        center_v: The assumed center line, in the cutout's array-index coordinates.
        center_u: The assumed center sample.

    Returns:
        The measures, or None.
    """
    gv, gu = np.mgrid[: cut.shape[0], : cut.shape[1]]
    core = np.hypot(gv - center_v, gu - center_u) < CORE_RADIUS_RAW_PX
    valid = (cut > 0) & ~blocked & ~(despiked & ~core)
    if valid.mean() < MIN_VALID_FRACTION:
        return None
    # The core rebuilt on a fitted center can take in a blocked or zero pixel.
    core_valid = core & valid
    if not core_valid.any():
        return None
    sky, sky_var = _raw_sky(cut, valid)
    max_dn = float(cut[core_valid].max())
    peak = max_dn - sky
    if peak < RAW_MIN_PEAK_DN:
        return None
    return _CoreMeasures(core, valid, sky, sky_var, max_dn, peak)


def _fit_provisional(
    cut: FloatArray, measures: _CoreMeasures, center_v: float, center_u: float
) -> KernelStarFit:
    """Fit a raw cutout's star with :data:`PROVISIONAL_KERNEL`, to locate its center.

    Parameters:
        cut: The raw cutout.
        measures: Its usable pixels and sky.
        center_v: Where the fit starts, a line in the cutout's array-index coordinates.
        center_u: Where it starts, a sample.

    Returns:
        The fit; the caller drops the star when it did not converge.
    """
    return fit_kernel_star(
        StarCutout(
            image=cut,
            valid=measures.valid,
            v=center_v,
            u=center_u,
            sky_var=max(measures.sky_var, 0.1),
            gain_e_per_dn=_NO_SHOT_E_PER_DN,
        ),
        PROVISIONAL_KERNEL,
        truncation_px=PROVISIONAL_TRUNCATION_PX,
    )


def raw_star_cutouts(
    raw: FloatArray,
    cleaned: FloatArray,
    geomed: FloatArray,
    mapping: GeomaMap,
    stars: Sequence[dict[str, Any]],
    reseau_vu: FloatArray,
) -> list[dict[str, Any]]:
    """Cut a frame's isolated catalog stars out of its raw image, at the frame's own pointing.

    Each star detected on the GEOMED image (and neither blended nor in conflict) is
    carried to the raw geometry by ``mapping``.  A star is cut out when it is isolated
    (:data:`ISOLATION_RAW_PX`, :data:`ISOLATION_DMAG`), lies at least
    :data:`RESEAU_EXCLUDE_PX` from every reseau mark, its cutout lies inside the frame
    and is at least :data:`MIN_VALID_FRACTION` usable, and it peaks at least
    :data:`RAW_MIN_PEAK_DN` above the sky.  A pixel is unusable when it is zero, lies
    within :data:`RESEAU_MASK_PX` of a reseau mark, or differs between the raw and
    cleaned images outside the star's core: the archive's cleaning changed it, mainly
    the despike step, so it held a spike.  Inside the core (:data:`CORE_RADIUS_RAW_PX`) the
    raw value is kept, because the despike step also cuts sharp star cores.

    Each star's center is fitted on its cutout with :data:`PROVISIONAL_KERNEL`.  The first
    fit places the core at the predicted position, which is only good to a pixel or so;
    the core and the usable pixels are then rebuilt around the fitted center and the
    star is fitted again.  The frame's translation and twist about the raw center are
    fitted to those centers (:func:`fit_frame_twist`).  Each star's record carries its raw
    cutout and usable pixels, its GEOMED cutout, the raw position of every GEOMED cutout
    pixel, its sky, its peak, how many of its core pixels the despike step changed and by
    how many DN,
    the local stretch (:func:`geomed_stretch`), and its place in the frame's fit.

    Parameters:
        raw: The raw image (``*_RAW.IMG``), 800 x 800 DN.
        cleaned: The cleaned image (``*_CLEANED.IMG``), in the raw geometry.
        geomed: The GEOMED image the stars were found on.
        mapping: The GEOMED-to-raw position map (:func:`geoma_map`).
        stars: The frame's catalog stars from its star-limit record, with ``v``, ``u``
            (GEOMED array-index coordinates), ``vmag``, and the ``detected``,
            ``blended``, and ``conflict`` flags.
        reseau_vu: The reseau marks' raw ``(v, u)``, one row per mark.

    Returns:
        One record per star cut out.
    """
    size = raw.shape[0]
    gv = np.array([s['v'] for s in stars], dtype=np.float64)
    gu = np.array([s['u'] for s in stars], dtype=np.float64)
    vmag = np.array([s['vmag'] for s in stars], dtype=np.float64)
    raw_vu = mapping(np.column_stack([gv, gu])) if len(stars) else np.zeros((0, 2))
    rv, ru = raw_vu[:, 0], raw_vu[:, 1]
    changed = raw != cleaned
    reseau = reseau_mask(reseau_vu, size=size, radius_px=RESEAU_MASK_PX)
    half, ghalf = RAW_CUTOUT_HALF, GEOMED_CUTOUT_HALF
    out: list[dict[str, Any]] = []
    for k, star in enumerate(stars):
        if star.get('conflict') or star.get('blended') or not star.get('detected'):
            continue
        if not (math.isfinite(rv[k]) and math.isfinite(ru[k])):
            continue
        distance = np.hypot(rv - rv[k], ru - ru[k])
        distance[k] = np.inf
        if np.any((distance < ISOLATION_RAW_PX) & (vmag < vmag[k] + ISOLATION_DMAG)):
            continue
        if np.any(np.hypot(reseau_vu[:, 0] - rv[k], reseau_vu[:, 1] - ru[k]) < RESEAU_EXCLUDE_PX):
            continue
        iv, iu = round(rv[k]), round(ru[k])
        if (
            min(iv, iu) - half < RAW_EDGE_MARGIN_PX
            or max(iv, iu) + half >= size - RAW_EDGE_MARGIN_PX
        ):
            continue
        giv, giu = round(gv[k]), round(gu[k])
        if min(giv, giu) - ghalf < 0 or max(giv, giu) + ghalf >= geomed.shape[0]:
            continue
        window = (slice(iv - half, iv + half + 1), slice(iu - half, iu + half + 1))
        cut = raw[window]
        despiked = changed[window]
        blocked = reseau[window]
        # The predicted center places a provisional core, which only has to be good enough
        # to locate the star; the core the cutout keeps is placed on that fitted center.
        center_v, center_u = rv[k] - iv + half, ru[k] - iu + half
        measures = _core_measures(cut, despiked, blocked, center_v, center_u)
        if measures is None:
            continue
        # The first fit only places the rebuilt core, and the second starts where it
        # stopped, so only the second must have converged.
        fit = _fit_provisional(cut, measures, center_v, center_u)
        measures = _core_measures(cut, despiked, blocked, fit.center_v, fit.center_u)
        if measures is None:
            continue
        fit = _fit_provisional(cut, measures, fit.center_v, fit.center_u)
        if not fit.converged:
            continue
        core = measures.core
        gwindow = (slice(giv - ghalf, giv + ghalf + 1), slice(giu - ghalf, giu + ghalf + 1))
        mesh_v, mesh_u = np.mgrid[gwindow]
        geomed_raw_vu = mapping(np.column_stack([mesh_v.ravel(), mesh_u.ravel()]))
        out.append(
            {
                'k': k,
                'cut': cut,
                'valid': measures.valid,
                'core_changed': int(np.count_nonzero(despiked & core)),
                'core_change_dn': float(np.sum((cleaned[window] - cut)[despiked & core])),
                'v0': iv - half,
                'u0': iu - half,
                'pred_v': float(rv[k]),
                'pred_u': float(ru[k]),
                'fit_v': fit.center_v + iv - half,
                'fit_u': fit.center_u + iu - half,
                'fit_flux': fit.flux,
                'sky': measures.sky,
                'sky_var': measures.sky_var,
                'peak_dn': measures.peak,
                'max_dn': measures.max_dn,
                'vmag': float(vmag[k]),
                'bmag': star.get('bmag'),
                'catalog': star.get('catalog'),
                'smear_geo_px': star.get('smear_px'),
                'stretch': geomed_stretch(mapping, float(gv[k]), float(gu[k])),
                'geo_cut': geomed[gwindow],
                'geo_v0': giv - ghalf,
                'geo_u0': giu - ghalf,
                'geo_v': float(gv[k]),
                'geo_u': float(gu[k]),
                'geo_rawmap': geomed_raw_vu.reshape(2 * ghalf + 1, 2 * ghalf + 1, 2),
            }
        )
    if not out:
        return out
    predicted = np.array([[c['pred_v'], c['pred_u']] for c in out])
    measured = np.array([[c['fit_v'], c['fit_u']] for c in out])
    twist = fit_frame_twist(predicted, measured, center=RAW_CENTER)
    tw_v, tw_u = twist.apply(predicted[:, 0], predicted[:, 1], RAW_CENTER)
    for j, c in enumerate(out):
        c['tw_v'] = float(tw_v[j])
        c['tw_u'] = float(tw_u[j])
        c['dev'] = float(math.hypot(c['fit_v'] - tw_v[j], c['fit_u'] - tw_u[j]))
        c['in_frame_fit'] = bool(twist.used[j])
        c['frame_fit_converged'] = twist.converged
        c['frame_model'] = twist.model
        c['frame_n_fit'] = int(twist.used.sum())
        c['frame_twist_deg'] = math.degrees(twist.twist_rad)
        c['frame_shift'] = (twist.shift_v, twist.shift_u)
    return out


def _image(path: str) -> FloatArray:
    """Return a VICAR image's array as floats.

    Parameters:
        path: The image file.

    Returns:
        The image.
    """
    image = VicarImage.from_file(path)
    assert isinstance(image, VicarImage)  # A tuple only when extraneous='include'.
    return np.asarray(image.data_2d, dtype=np.float64)


def frame_raw_cutouts(record: dict[str, Any]) -> list[dict[str, Any]]:
    """Read one frame's products and cut its stars out of the raw image.

    Parameters:
        record: The frame's star-limit record (from :func:`measure`), with its pointing
            fix accepted.

    Returns:
        The frame's star records (:func:`raw_star_cutouts`).
    """
    path = record['frame']['path']
    reseau = np.loadtxt(path.replace(_GEOMED, _RESLOC), delimiter=',')
    return raw_star_cutouts(
        _image(path.replace(_GEOMED, _RAW)),
        _image(path.replace(_GEOMED, _CLEANED)),
        _image(path),
        geoma_map(Path(path.replace(_GEOMED, _GEOMA))),
        record['stars'],
        reseau[:, 1:3] - 1.0,
    )


def _raw_cutouts_guarded(
    record: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]] | str]:
    """Run :func:`frame_raw_cutouts`, returning a failure's full traceback instead.

    Parameters:
        record: The frame's star-limit record.

    Returns:
        ``(record, stars)``, or ``(record, traceback)`` on a failure, the traceback as text.
    """
    try:
        return record, frame_raw_cutouts(record)
    except Exception:  # One frame's failure must not stop the run.
        return record, traceback.format_exc()


#: The cutout arrays saved beside the star records: each one's shape for a single star, and
#: its type.
_CUTOUT_ARRAYS: dict[str, tuple[tuple[int, ...], type]] = {
    'cut': ((2 * RAW_CUTOUT_HALF + 1,) * 2, np.float64),
    'valid': ((2 * RAW_CUTOUT_HALF + 1,) * 2, np.bool_),
    'geo_cut': ((2 * GEOMED_CUTOUT_HALF + 1,) * 2, np.float64),
    'geo_rawmap': ((2 * GEOMED_CUTOUT_HALF + 1,) * 2 + (2,), np.float64),
}


def stack_cutouts(arrays: dict[str, list[Any]]) -> dict[str, NDArray[Any]]:
    """Stack each kind of cutout over the stars, with its axes whether or not any star.

    Parameters:
        arrays: Each kind's cutouts, one per star.

    Returns:
        Each kind as one array whose first axis is the stars, so a run that cut no star
        out still saves arrays of the shapes a reader expects.
    """
    return {
        key: np.array(arrays[key], dtype=dtype).reshape(-1, *shape)
        for key, (shape, dtype) in _CUTOUT_ARRAYS.items()
    }


def extract_raw_cutouts(records_path: Path, out_path: Path, *, workers: int) -> int:
    """Cut the stars of every fixed frame in a star-limit run out of its raw image.

    Each frame whose pointing fix was accepted is read once.  The cutouts are saved to a
    compressed ``.npz`` with one array per kind (``cut``, ``valid``, ``geo_cut``,
    ``geo_rawmap``), stacked over the stars, and ``meta``, a JSON list of each star's
    record with its frame's image ID, camera, spacecraft, filter, exposure, volume,
    path, and target.  The archive is written beside ``out_path`` and then moved onto it,
    so a write that fails partway leaves an earlier archive there whole.

    Parameters:
        records_path: The star-limit run's JSON-lines output.
        out_path: The ``.npz`` to write.
        workers: Pool size; at most 4 when the images are on the holdings share.

    Returns:
        How many stars were cut out.

    Raises:
        RuntimeError: If every frame failed, in which case ``out_path`` is left alone.
    """
    seen: set[str] = set()
    records = []
    for line in records_path.read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if 'error' in record or not record.get('fix', {}).get('accepted'):
            continue
        if record['frame']['image_id'] in seen:
            continue
        seen.add(record['frame']['image_id'])
        records.append(record)
    rows: list[dict[str, Any]] = []
    arrays: dict[str, list[Any]] = {key: [] for key in _CUTOUT_ARRAYS}
    frames_read = 0
    context = multiprocessing.get_context('spawn')
    with context.Pool(workers) as pool:
        for record, result in pool.imap_unordered(_raw_cutouts_guarded, records):
            frame = record['frame']
            if isinstance(result, str):
                print('error', frame['image_id'], result)
                continue
            frames_read += 1
            for star in result:
                for key in _CUTOUT_ARRAYS:
                    arrays[key].append(star.pop(key))
                star.update(
                    image_id=frame['image_id'],
                    camera=frame['camera'],
                    spacecraft=record['spacecraft'],
                    filter=frame['filter_name'],
                    texp=frame['texp'],
                    volume=frame['extra']['volume'],
                    path=frame['path'],
                    target=frame['extra']['target'],
                )
                rows.append(star)
    if records and not frames_read:
        raise RuntimeError(f'all {len(records)} frames failed; {out_path} was not written')
    saved: dict[str, Any] = dict(stack_cutouts(arrays))
    saved['meta'] = json.dumps(rows)
    if out_path.suffix != '.npz':
        # np.savez_compressed adds the suffix to a path, but not to the open file it
        # is handed here.
        out_path = out_path.with_name(out_path.name + '.npz')
    # A name of its own, so two runs writing one archive never share a staging file.
    partial = out_path.with_name(f'{out_path.name}.{uuid.uuid4().hex}.partial')
    try:
        with partial.open('wb') as fh:
            np.savez_compressed(fh, **saved)
        os.replace(partial, out_path)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    return len(rows)


def _core_positions(stars: list[dict[str, Any]], *, width_stars: bool) -> FloatArray:
    """Return the positions whose cleaned cores decide ``core_cleaned``.

    A width star sits up to the width rule's match radius from its predicted position, about
    the raw core radius, so a successful PSF fit's center stands in for the prediction: the
    flag then covers the pixels actually measured.  A strict-fix star keeps its prediction.

    Parameters:
        stars: The star records of one frame.
        width_stars: Whether they are the frame's ``width_stars``.

    Returns:
        The (line, sample) positions, one row per star, in the GEOMED image.
    """
    positions = []
    for star in stars:
        psf = star.get('psf')
        if width_stars and psf is not None:
            positions.append([psf['center_v'], psf['center_u']])
        else:
            positions.append([star['v'], star['u']])
    return np.array(positions, dtype=np.float64)


def measure(frame: FrameInput, *, max_stars: int = DEEP_MAX_STARS) -> dict[str, Any]:
    """Measure one Voyager ISS frame (the pool worker).

    Each measured star's record also carries ``core_cleaned``: whether the archive's
    cleaning, mainly its despike step, changed a pixel of its core
    (:func:`cleaned_cores`, at its fixed position carried to the raw geometry).  Such a
    star stays in the detection limit, since the navigator meets it so, and is left out of
    the aperture correction, the zero point, and the PSF summary of
    :mod:`util.star_photometry.star_limit_fit`.  The stars of a frame only the width rule's
    looser fix could fix (``width_stars``) carry it too, judged at the fitted center.

    Parameters:
        frame: The frame.
        max_stars: The catalog's star budget; a frame whose search reaches it is marked
            ``budget_reached``.

    Returns:
        The frame's record.
    """
    config = deep_config(max_stars)
    obs = ObsVoyagerISS.from_file(frame.path, config=config)
    cleaned = _image(frame.path.replace(_GEOMED, _CLEANED))
    mapping = geoma_map(Path(frame.path.replace(_GEOMED, _GEOMA)))

    def to_cleaned(v: FloatArray, u: FloatArray) -> tuple[FloatArray, FloatArray]:
        out = mapping(np.column_stack([v, u]))
        return out[:, 0], out[:, 1]

    record = measure_frame(
        obs,
        frame,
        PARAMS,
        config=config,
        phot_image=cleaned,
        phot_map=to_cleaned,
    )
    for key in ('stars', 'width_stars'):
        stars = record.get(key, [])
        if stars:
            raw_vu = mapping(_core_positions(stars, width_stars=key == 'width_stars'))
            flags = cleaned_cores(_image(frame.path.replace(_GEOMED, _RAW)), cleaned, raw_vu)
            for star, flag in zip(stars, flags, strict=True):
                star['core_cleaned'] = bool(flag)
    record['obs_texp'] = float(obs.texp)
    record['obs_detector'] = str(obs.detector)
    record['spacecraft'] = obs.spacecraft_digit
    return record


def main() -> None:
    """Measure a stratified sample of Voyager ISS star fields, or cut their raw stars out."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        'out', type=Path, help='JSON-lines output (appended; resumes), or the cutouts .npz'
    )
    parser.add_argument(
        '--raw-cutouts-from',
        type=Path,
        default=None,
        help='Cut the stars of this star-limit output out of the raw frames into OUT',
    )
    parser.add_argument(
        '--per-group', type=int, default=5, help='Frames per group; 0 keeps every frame'
    )
    parser.add_argument('--spacecraft', choices=['1', '2'], default=None)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--limit', type=int, default=0, help='Measure only the first N frames')
    parser.add_argument('--only', nargs='*', default=[], help='Measure only these image IDs')
    parser.add_argument('--list', action='store_true', help='Print the sample and stop')
    parser.add_argument(
        '--max-stars',
        type=int,
        default=DEEP_MAX_STARS,
        help='The catalog star budget (a frame whose search reaches it is marked budget_reached)',
    )
    parser.add_argument(
        '--width-summary',
        action='store_true',
        help='Print the star-width summary of the OUT records and stop',
    )
    args = parser.parse_args()
    if args.list and args.raw_cutouts_from is not None:
        parser.error('--list cannot be combined with --raw-cutouts-from')
    if args.width_summary:
        print(json.dumps(width_summary(width_rows(args.out)), indent=2))
        return
    if args.raw_cutouts_from is not None:
        count = extract_raw_cutouts(args.raw_cutouts_from, args.out, workers=args.workers)
        print(count, 'stars cut out')
        return
    frames = voyager_frames(
        Path(os.environ['PDS3_HOLDINGS_DIR']),
        args.per_group or None,
        spacecraft=args.spacecraft,
    )
    if args.only:
        frames = [f for f in frames if f.image_id in set(args.only)]
    if args.limit:
        frames = frames[: args.limit]
    if args.list:
        for f in frames:
            print(f.image_id, f.camera, f.filter_name, f.texp, f.mode, f.extra['target'])
        return
    run_frames(
        frames, functools.partial(measure, max_stars=args.max_stars), args.out, workers=args.workers
    )


if __name__ == '__main__':
    main()
