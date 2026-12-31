"""Measure the sky of the Voyager frames used by the realism match, in GEOMED and in CALIB.

Usage::

    python -m util.vgiss_dn_scale.measure_matched_sky [--out-dir DIR] [--workers N]

The realism match (``util/sim_realism``) reports the sky level of a Voyager frame as the median
of the means of the darkest quarter of its near-uniform 32 by 32 tiles, read on the GEOMED
product in I/F.  ``measure_sky.py`` measured the camera's dark-sky level on the CALIB product
instead, as the median of a frame's dark patches over many frames of every filter.  The two
disagree on the matched frames, and this script reads both on the same frames to say why.

Frames.  The matched frames are the ``vgiss_*`` frames of the committed realism record
(``util/sim_realism/realism_results/realism_summary.json``).  Each matched frame brings its
sequence: up to ``SEQUENCE_WANTED`` other frames of the same camera, filter, exposure, and
target on the same volume, taken in the spread order of their times, found in the volume's
``INDEX.LBL`` with the helpers of ``measure_dn_scale.py``.  Matched frames of one setting share
that pool, so a sequence frame is measured once and listed in the sequence of each.  A matched
frame without a CALIB row in a readable volume index, or whose filter has no DN scale, is listed
under ``unmeasured``.

Units.  A level in DN is the I/F times the frame's raw DN per unit I/F: the filter's DN scale
from the committed ``results/dn_scale.json`` times the exposure times the inverse square of the
spacecraft's Sun distance over 9.5 AU.  This is the simulator's own conversion of
``calibrated_sky_dn`` into the I/F of a frame, with the Sun distance it uses (the spacecraft's,
from the observation).

Per frame:

* ``realism_dq``: the realism match's statistic, computed by its own function on the GEOMED
  frame as the observation loads it.
* ``uniform_median``: the median of the means of every near-uniform tile.
* ``calib_dq``: the same darkest-quarter tiles read on CALIB.  Each GEOMED pixel of a tile is
  mapped to CALIB through the product's tiepoints (``*_GEOMA.TAB``: GEOMED line and sample in
  1000-pixel units, then CALIB line and sample, interpolated linearly between tiepoints) and
  the CALIB value there is taken by bilinear interpolation.  A tile is retained when all its
  pixels map inside the tiepoints' hull.  ``geomed_minus_resampled`` is the darkest quarter
  (median of tile means) of the GEOMED counts less that of the resampled CALIB, both on the
  retained tiles (:func:`darkest_quarter_levels`), which is zero if the GEOMED product is a
  plain resample.
* ``calib_native_dq``: the median, over the same tiles, of the CALIB pixels whose mapped
  position falls inside the tile, without interpolation.
* ``step1``: ``measure_sky.py``'s estimator on the frame's RAW, CLEANED, and CALIB products.
* Distance: a pixel is lit when it lies on the geometric disc of a body in view, or when the
  GEOMED frame, median filtered over 5 by 5 pixels, lies more than ``LIT_ABOVE_SKY_DN`` above
  ``realism_dq``.  A matched frame's discs are those of its sidecar's verified offset; a
  sequence frame has no verified offset and takes the threshold alone.  The threshold is
  referred to the darkest quarter because, when a body covers most of the frame, the median of
  the uniform tiles lies on that body (as it does on C1137515, on Neptune's disc).  The distance
  is the Euclidean distance in GEOMED pixels to the nearest lit pixel.  The sky pixels (covered,
  not lit, at least ``BORDER_PX`` from the uncovered border) are binned by distance
  (``DISTANCE_EDGES_PX``), and each bin gives the median level and the count; the
  darkest-quarter tiles are binned by the distance of their centers.
* Far sky: ``sky_median_dn`` is the median level of all the sky pixels, and
  ``far_sky_dn`` of those at least 40 GEOMED pixels (``FAR_SKY_PX``) from every lit pixel,
  None when no sky pixel lies that far.  The far sky is the level the frame's twin in the
  realism match takes as its calibrated sky level.
* Large-scale structure: the median level of the sky pixels of each 125 by 125 block that is at
  least half sky, with the spread of the block medians.  A frame without such a block (a body
  filling all but a strip of the field) keeps its other values and is listed under
  ``unmeasurable`` with its status.  A frame without darkest-quarter tiles is listed there
  too.  The summary's medians leave both kinds out.

Outputs, in ``--out-dir`` (default ``util/vgiss_dn_scale/results``): ``matched_sky.json``.
"""

from __future__ import annotations

# The package applies its NumPy SIMD pin on import, so it comes before NumPy.
import tests  # noqa: F401  # isort: skip

import argparse
import json
import math
import multiprocessing
import os
from collections import defaultdict
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pdsparser
from scipy import interpolate, ndimage
from tests.integration.sidecar import LibraryRoot, load_sidecar
from util.sim_realism.noise import SkyPatch
from util.sim_realism.sim_realism_body import offset_backplane
from util.sim_realism.sim_realism_laws_discs import bodies_in_view
from util.sim_realism.sim_realism_support import _sky_and_signal_patches
from util.vgiss_dn_scale.measure_dn_scale import (
    CAMERAS,
    REFERENCE_SUN_DISTANCE_AU,
    _load_rows,
    _read,
    _spread_order,
)
from util.vgiss_dn_scale.measure_sky import _scale_table, measure_frame

from spindoctor.obs import ObsVoyagerISS

#: The realism record whose Voyager frames are measured.
REALISM_SUMMARY = (
    Path(__file__).resolve().parents[1] / 'sim_realism' / 'realism_results' / 'realism_summary.json'
)

#: The most frames of each matched frame's sequence that are measured beside it.
SEQUENCE_WANTED = 12

#: A median-filtered GEOMED pixel this many DN above the frame's darkest quarter is lit.
LIT_ABOVE_SKY_DN = 3.0

#: The side of the median filter of the lit test, in GEOMED pixels.
LIT_FILTER_PX = 5

#: Sky pixels nearer than this to the uncovered border are left out, in GEOMED pixels.
BORDER_PX = 15

#: The edges of the distance bins, in GEOMED pixels.
DISTANCE_EDGES_PX = (0, 10, 20, 40, 80, 160, 320, 640, 2000)

#: The distance, in GEOMED pixels, at or beyond which a sky pixel is far sky.  On the
#: matched Saturn frames the light near a limb ends within 40 pixels.
FAR_SKY_PX = 40

#: The side of a large-scale block, in GEOMED pixels.
BLOCK_PX = 125

#: The status of a frame without a block at least half sky; it is listed as unmeasurable.
NO_SKY_BLOCK = 'no block at least half sky'

#: The side of a realism tile, in GEOMED pixels.
TILE_PX = 32


def read_geomed_counts(frame_dir: Path, frame: str) -> np.ndarray:
    """The GEOMED product's 16-bit counts, 1000 by 1000."""
    label = pdsparser.PdsLabel.from_file(frame_dir / f'{frame}_GEOMED.LBL')
    record_bytes = int(label['RECORD_BYTES'])
    offset = (int(label['^IMAGE_offset']) - 1) * record_bytes
    image = label['IMAGE']
    lines, samples = int(image['LINES']), int(image['LINE_SAMPLES'])
    data = np.fromfile(frame_dir / f'{frame}_GEOMED.IMG', dtype='<i2', offset=offset)
    return data[: lines * samples].reshape(lines, samples).astype(float)


def read_tiepoints(frame_dir: Path, frame: str) -> np.ndarray:
    """The unique tiepoints of ``*_GEOMA.TAB``: GEOMED line and sample, CALIB line and sample.

    All four are 1-based; the GEOMED ones are in units of the 1000-pixel GEOMED grid.
    """
    table = np.loadtxt(frame_dir / f'{frame}_GEOMA.TAB', delimiter=',')[:, 1:]
    return np.unique(table, axis=0)


def geomed_to_calib(
    tiepoints: np.ndarray, rows: np.ndarray, cols: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Map 0-based GEOMED pixel centers to 0-based CALIB positions through the tiepoints.

    Parameters:
        tiepoints: The rows of :func:`read_tiepoints`.
        rows: GEOMED rows, 0-based.
        cols: GEOMED columns, 0-based, the same shape as ``rows``.

    Returns:
        The CALIB rows and columns, 0-based, NaN outside the tiepoints' hull.
    """
    points = (rows + 1.0, cols + 1.0)
    line = interpolate.griddata(tiepoints[:, :2], tiepoints[:, 2], points, method='linear')
    sample = interpolate.griddata(tiepoints[:, :2], tiepoints[:, 3], points, method='linear')
    return line - 1.0, sample - 1.0


def calib_to_geomed(tiepoints: np.ndarray, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Map every 0-based CALIB pixel center to its 0-based GEOMED position.

    Parameters:
        tiepoints: The rows of :func:`read_tiepoints`.
        shape: The CALIB image's shape.

    Returns:
        The GEOMED rows and columns of each CALIB pixel, NaN outside the tiepoints' hull.
    """
    rr, cc = np.mgrid[0 : shape[0], 0 : shape[1]]
    points = (rr + 1.0, cc + 1.0)
    row = interpolate.griddata(tiepoints[:, 2:], tiepoints[:, 0], points, method='linear')
    col = interpolate.griddata(tiepoints[:, 2:], tiepoints[:, 1], points, method='linear')
    return row - 1.0, col - 1.0


def darkest_quarter_levels(
    counts_geomed: np.ndarray,
    counts_calib: np.ndarray,
    tiepoints: np.ndarray,
    tiles: list[SkyPatch],
) -> dict[str, list[float]]:
    """The tile means of the darkest-quarter tiles in GEOMED, resampled CALIB, and native CALIB.

    A tile is retained when every one of its GEOMED pixels maps inside the tiepoints' hull;
    ``geomed`` and ``resampled`` hold the retained tiles, in the same order, so the darkest
    quarter of each (the median of the tile means) is read on identical tiles.

    Parameters:
        counts_geomed: The GEOMED counts.
        counts_calib: The CALIB counts.
        tiepoints: The rows of :func:`read_tiepoints`.
        tiles: The darkest-quarter tiles, in GEOMED pixels.

    Returns:
        ``geomed``, the mean GEOMED count of each retained tile; ``resampled``, the mean CALIB
        count at its pixels (bilinear interpolation at the mapped positions); and ``native``,
        the mean of the CALIB pixels whose mapped position falls inside a retained tile, for
        each retained tile that has any; all in counts.
    """
    grow, gcol = calib_to_geomed(tiepoints, counts_calib.shape)
    inside = np.isfinite(grow) & np.isfinite(gcol)
    rows_t = np.floor(np.where(inside, grow + 0.5, -1) / TILE_PX).astype(int) * TILE_PX
    cols_t = np.floor(np.where(inside, gcol + 0.5, -1) / TILE_PX).astype(int) * TILE_PX
    geomed, resampled, native = [], [], []
    for p in tiles:
        rr, cc = np.mgrid[p.v0 : p.v0 + TILE_PX, p.u0 : p.u0 + TILE_PX]
        cl, cs = geomed_to_calib(tiepoints, rr.astype(float), cc.astype(float))
        if not (np.isfinite(cl).all() and np.isfinite(cs).all()):
            continue
        values = ndimage.map_coordinates(counts_calib, [cl, cs], order=1, mode='nearest')
        geomed.append(float(counts_geomed[rr, cc].mean()))
        resampled.append(float(values.mean()))
        own = counts_calib[(rows_t == p.v0) & (cols_t == p.u0)]
        if own.size:
            native.append(float(own.mean()))
    return {'geomed': geomed, 'resampled': resampled, 'native': native}


def covered_sky(geomed: np.ndarray) -> np.ndarray:
    """The covered GEOMED pixels at least ``BORDER_PX`` from the uncovered border."""
    labels, _ = ndimage.label(geomed == 0)
    edge = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    border = np.isin(labels, np.unique(edge[edge > 0]))
    return np.asarray(~ndimage.binary_dilation(border, iterations=BORDER_PX))


def lit_pixels(
    level_dn: np.ndarray, covered: np.ndarray, sky_dn: float, discs: np.ndarray | None
) -> np.ndarray:
    """The covered pixels that lie on a body's disc or stand above the sky.

    Parameters:
        level_dn: The frame in DN.
        covered: The covered pixels (:func:`covered_sky`).
        sky_dn: The frame's sky level in DN, its darkest quarter.
        discs: The geometric discs of the bodies in view, or None without a verified
            offset.

    Returns:
        The pixels whose ``LIT_FILTER_PX`` median lies more than ``LIT_ABOVE_SKY_DN``
        above ``sky_dn``, and those on a disc.
    """
    smooth = ndimage.median_filter(level_dn, size=LIT_FILTER_PX)
    lit = smooth > sky_dn + LIT_ABOVE_SKY_DN
    if discs is not None:
        lit |= discs
    return np.asarray(covered & lit)


def sky_and_distance(
    level_dn: np.ndarray, counts_geomed: np.ndarray, sky_dn: float, discs: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A frame's lit pixels, its sky pixels, and each pixel's distance from the nearest lit one.

    Parameters:
        level_dn: The frame in DN.
        counts_geomed: The GEOMED counts, whose zero border is uncovered.
        sky_dn: The frame's sky level in DN, its darkest quarter.
        discs: The geometric discs of the bodies in view, or None without a verified
            offset.

    Returns:
        The lit pixels (:func:`lit_pixels`), the covered pixels that are not lit, and each
        pixel's distance from the nearest lit pixel in GEOMED pixels, infinite on a frame
        without a lit pixel.
    """
    covered = covered_sky(counts_geomed)
    lit = lit_pixels(level_dn, covered, sky_dn, discs)
    if lit.any():
        distance = np.asarray(ndimage.distance_transform_edt(~lit), dtype=float)
    else:
        distance = np.full(level_dn.shape, np.inf)
    return lit, covered & ~lit, distance


def body_discs(obs: ObsVoyagerISS, offset_vu: tuple[float, float]) -> np.ndarray:
    """The pixels on the geometric disc of any body in view at the verified offset."""
    backplane = offset_backplane(obs, offset_vu)
    discs = np.zeros(np.shape(obs.data), dtype=bool)
    for body, _entry in bodies_in_view(obs, offset_vu):
        discs |= np.asarray(backplane.where_intercepted(body).vals, dtype=bool)
    return discs


def distance_profile(
    level_dn: np.ndarray, sky: np.ndarray, distance: np.ndarray
) -> list[dict[str, Any]]:
    """The median level and the pixel count of the sky pixels in each distance bin.

    Parameters:
        level_dn: The frame in DN.
        sky: The sky pixels.
        distance: Each pixel's distance from the nearest lit pixel, in GEOMED pixels.

    Returns:
        One entry per bin of ``DISTANCE_EDGES_PX``, with ``median_dn`` None when empty.
    """
    out = []
    for lo, hi in pairwise(DISTANCE_EDGES_PX):
        values = level_dn[sky & (distance >= lo) & (distance < hi)]
        out.append(
            {
                'from_px': lo,
                'to_px': hi,
                'pixels': int(values.size),
                'median_dn': float(np.median(values)) if values.size else None,
            }
        )
    return out


def far_sky_level(level_dn: np.ndarray, sky: np.ndarray, distance: np.ndarray) -> float | None:
    """The median level of the far-sky pixels.

    A far-sky pixel is a sky pixel at least 40 GEOMED pixels (``FAR_SKY_PX``) from every lit
    pixel.

    Parameters:
        level_dn: The frame in DN.
        sky: The sky pixels.
        distance: Each pixel's distance from the nearest lit pixel, in GEOMED pixels.

    Returns:
        The median, in DN, or None when no sky pixel lies that far.
    """
    far = sky & (distance >= FAR_SKY_PX)
    return float(np.median(level_dn[far])) if far.any() else None


def block_statistics(level_dn: np.ndarray, sky: np.ndarray) -> dict[str, Any]:
    """The count and the spread of :func:`block_medians`, or a count of 0 when there are none."""
    blocks = block_medians(level_dn, sky)
    if not blocks:
        return {'blocks': 0}
    return {
        'blocks': len(blocks),
        'min': float(np.min(blocks)),
        'p25': float(np.percentile(blocks, 25)),
        'median': float(np.median(blocks)),
        'p75': float(np.percentile(blocks, 75)),
        'max': float(np.max(blocks)),
    }


def block_medians(level_dn: np.ndarray, sky: np.ndarray) -> list[float]:
    """The median level of the sky pixels of each ``BLOCK_PX`` block that is at least half sky."""
    out = []
    for y in range(0, level_dn.shape[0] - BLOCK_PX + 1, BLOCK_PX):
        for x in range(0, level_dn.shape[1] - BLOCK_PX + 1, BLOCK_PX):
            window = (slice(y, y + BLOCK_PX), slice(x, x + BLOCK_PX))
            mask = sky[window]
            if mask.mean() >= 0.5:
                out.append(float(np.median(level_dn[window][mask])))
    return out


def measure(job: dict[str, Any]) -> dict[str, Any]:
    """Measure one frame's sky in GEOMED and CALIB; see the module docstring."""
    frame_dir, frame = Path(job['path']), job['frame']
    obs = ObsVoyagerISS.from_file(frame_dir / f'{frame}_GEOMED.IMG')
    sun_au = obs.sun_distance_au()
    dn_per_if = job['scale'] * job['exposure_sec'] * (REFERENCE_SUN_DISTANCE_AU / sun_au) ** 2
    image_if = np.asarray(obs.data, dtype=float)
    sky_tiles, signal_tiles = _sky_and_signal_patches(image_if)
    tiles = sky_tiles + signal_tiles
    result: dict[str, Any] = {
        **{k: job[k] for k in ('camera', 'frame', 'filter', 'target', 'exposure_sec', 'roles')},
        'volume': job['volume'],
        'sun_distance_au': sun_au,
        'dn_per_if': dn_per_if,
        'tiles_uniform': len(tiles),
        'tiles_darkest_quarter': len(sky_tiles),
    }
    if not sky_tiles:
        return {**result, 'status': 'no sky tiles'}
    dq_if = float(np.median([p.mean for p in sky_tiles]))
    result['realism_dq_if'] = dq_if
    result['realism_dq_dn'] = dq_if * dn_per_if
    result['uniform_median_dn'] = float(np.median([p.mean for p in tiles])) * dn_per_if

    # GEOMED against CALIB on the darkest-quarter tiles.
    counts_geomed = read_geomed_counts(frame_dir, frame)
    label = pdsparser.PdsLabel.from_file(frame_dir / f'{frame}_CALIB.LBL')
    if_per_count = float(label['IMAGE']['REFLECTANCE_SCALING_FACTOR'])
    counts_calib = _read(frame_dir, frame, 'CALIB').astype(float)
    levels = darkest_quarter_levels(
        counts_geomed, counts_calib, read_tiepoints(frame_dir, frame), sky_tiles
    )
    scale_dn = if_per_count * dn_per_if
    resampled, native = levels['resampled'], levels['native']
    result['calib_dq_dn'] = float(np.median(resampled)) * scale_dn if resampled else None
    result['calib_native_dq_dn'] = float(np.median(native)) * scale_dn if native else None
    result['geomed_minus_resampled_dn'] = (
        (float(np.median(levels['geomed'])) - float(np.median(resampled))) * scale_dn
        if resampled
        else None
    )
    result['geomed_counts_dq_dn'] = (
        float(
            np.median(
                [
                    counts_geomed[p.v0 : p.v0 + TILE_PX, p.u0 : p.u0 + TILE_PX].mean()
                    for p in sky_tiles
                ]
            )
        )
        * scale_dn
    )

    # measure_sky.py's estimator on the same frame.
    raw = _read(frame_dir, frame, 'RAW').astype(float)
    cleaned = _read(frame_dir, frame, 'CLEANED').astype(float)
    step1 = measure_frame(raw, cleaned, counts_calib, if_scale=if_per_count, dn_per_if=dn_per_if)
    result['step1_status'] = step1['status']
    result['step1_patches'] = step1.get('patches')
    result['step1_sky_cal_dn'] = step1.get('sky_cal_dn')
    result['step1_sky_raw_dn'] = step1.get('sky_raw_dn')

    # Distance from lit pixels, and large-scale structure.
    level_dn = image_if * dn_per_if
    offset_vu = job.get('offset_vu')
    discs = None if offset_vu is None else body_discs(obs, offset_vu)
    result['lit_from_geometry'] = discs is not None
    lit, sky, distance = sky_and_distance(level_dn, counts_geomed, result['realism_dq_dn'], discs)
    result['lit_pixels'] = int(lit.sum())
    result['sky_pixels'] = int(sky.sum())
    result['sky_median_dn'] = float(np.median(level_dn[sky]))
    result['far_sky_dn'] = far_sky_level(level_dn, sky, distance)
    result['distance_profile'] = distance_profile(level_dn, sky, distance)
    centers = [distance[p.v0 + TILE_PX // 2, p.u0 + TILE_PX // 2] for p in sky_tiles]
    result['dq_tile_distance_px'] = {
        'median': float(np.median(centers)),
        'p10': float(np.percentile(centers, 10)),
    }
    result['dq_by_distance'] = []
    for lo, hi in pairwise(DISTANCE_EDGES_PX):
        means = [
            p.mean * dn_per_if for p, d in zip(sky_tiles, centers, strict=True) if lo <= d < hi
        ]
        result['dq_by_distance'].append(
            {
                'from_px': lo,
                'to_px': hi,
                'tiles': len(means),
                'median_dn': float(np.median(means)) if means else None,
            }
        )
    result['block_medians_dn'] = block_statistics(level_dn, sky)
    tile_means = np.array([p.mean for p in tiles]) * dn_per_if
    result['uniform_tile_scatter_dn'] = float(
        1.4826 * np.median(np.abs(tile_means - np.median(tile_means)))
    )
    if not result['block_medians_dn']['blocks']:
        return {**result, 'status': NO_SKY_BLOCK}
    return {**result, 'status': 'ok'}


def _matched_frames() -> dict[str, list[str]]:
    """The realism record's Voyager frames, keyed by camera."""
    summary = json.loads(REALISM_SUMMARY.read_text())
    out = {}
    for camera, entry in summary['instruments'].items():
        if camera.startswith('vgiss_'):
            out[camera] = [name.split('_')[0] for name in entry['frames']]
    return out


def _verified_offsets() -> dict[str, tuple[float, float]]:
    """The verified offset ``(dv, du)`` of each library frame, keyed by its frame name."""
    out = {}
    for path in LibraryRoot().discover_all_sidecar_paths():
        sidecar = load_sidecar(path)
        truth = sidecar.ground_truth
        out[sidecar.image_id.split('_')[0]] = (truth.offset_dv_px, truth.offset_du_px)
    return out


def _jobs(
    rows: list[dict[str, Any]],
    scales: dict[tuple[str, str], float],
    offsets: dict[str, tuple[float, float]],
) -> tuple[list[dict[str, Any]], list[str]]:
    """The matched frames and their sequences, each with its DN scale, and the unmeasured frames.

    A matched frame carries its verified offset; a sequence frame has none.  A frame is
    measured once, and its ``roles`` list every association: ``matched``, or ``sequence of``
    each matched frame whose sequence holds it (matched frames of one setting share a pool).
    """
    by_frame = {}
    for row in rows:
        camera = CAMERAS.get((row['host'], row['instrument']))
        if camera is not None:
            by_frame[row['frame']] = {**row, 'camera': camera}
    jobs = []
    unmeasured = []
    for camera, frames in _matched_frames().items():
        for frame in frames:
            found = by_frame.get(frame)
            if found is None or (camera, found['filter']) not in scales:
                unmeasured.append(frame)
                continue
            row = found
            key = (camera, row['filter'], row['exposure_sec'], row['target'], row['volume'])
            jobs.append(
                {
                    **row,
                    'roles': ['matched'],
                    'scale': scales[(camera, row['filter'])],
                    'offset_vu': offsets[frame],
                }
            )
            pool = sorted(
                (
                    r
                    for r in by_frame.values()
                    if (r['camera'], r['filter'], r['exposure_sec'], r['target'], r['volume'])
                    == key
                    and r['frame'] not in frames
                    and r['gain'] == row['gain']
                    and r['edit'] == row['edit']
                ),
                key=lambda r: r['time_utc'],
            )
            order = _spread_order(len(pool)) if pool else []
            seen: list[int] = []
            for i in order:
                if i not in seen:
                    seen.append(i)
            for i in seen[:SEQUENCE_WANTED]:
                jobs.append(
                    {
                        **pool[i],
                        'roles': [f'sequence of {frame}'],
                        'scale': scales[(camera, row['filter'])],
                    }
                )
    unique: dict[str, dict[str, Any]] = {}
    for job in jobs:
        kept = unique.setdefault(job['frame'], {**job, 'roles': []})
        kept['roles'] += [role for role in job['roles'] if role not in kept['roles']]
    return list(unique.values()), unmeasured


def _median(values: list[float | None]) -> float | None:
    """The median of the finite values, or None."""
    finite = [v for v in values if v is not None and math.isfinite(v)]
    return float(np.median(finite)) if finite else None


def _summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Medians over each camera's matched frames and over each sequence.

    A frame enters the group of each of its roles.
    """
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in results:
        if r['status'] == 'ok':
            for role in r['roles']:
                groups[f'{r["camera"]} {role}'].append(r)
    keys = (
        'realism_dq_dn',
        'uniform_median_dn',
        'sky_median_dn',
        'far_sky_dn',
        'calib_dq_dn',
        'calib_native_dq_dn',
        'geomed_minus_resampled_dn',
        'step1_sky_cal_dn',
        'uniform_tile_scatter_dn',
    )
    out = {}
    for name, rs in sorted(groups.items()):
        entry: dict[str, Any] = {'frames': len(rs)}
        for key in keys:
            entry[key] = _median([r.get(key) for r in rs])
        profile = []
        for b, (lo, hi) in enumerate(pairwise(DISTANCE_EDGES_PX)):
            profile.append(
                {
                    'from_px': lo,
                    'to_px': hi,
                    'median_dn': _median([r['distance_profile'][b]['median_dn'] for r in rs]),
                    'frames': sum(
                        1 for r in rs if r['distance_profile'][b]['median_dn'] is not None
                    ),
                }
            )
        entry['distance_profile_median_over_frames'] = profile
        out[name] = entry
    return out


def _unmeasurable(results: list[dict[str, Any]]) -> list[dict[str, str]]:
    """The measured frames whose status is not ``ok``, with the status."""
    return [
        {'camera': r['camera'], 'frame': r['frame'], 'status': r['status']}
        for r in sorted(results, key=lambda r: (r['camera'], r['frame']))
        if r['status'] != 'ok'
    ]


def _json_ready(value: Any) -> Any:
    """Replace non-finite floats with None, recursively, for strict JSON."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _json_ready(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_ready(v) for v in value]
    return value


def main() -> None:
    """Measure the matched frames and their sequences and write ``matched_sky.json``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out-dir', type=Path, default=Path(__file__).parent / 'results')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    rows, _ = _load_rows(Path(os.environ['PDS3_HOLDINGS_DIR']))
    scales = _scale_table(Path(__file__).parent / 'results' / 'dn_scale.json')
    jobs, unmeasured = _jobs(rows, scales, _verified_offsets())
    for job in jobs:
        job['path'] = str(job['path'])
    with multiprocessing.Pool(min(args.workers, 4)) as pool:
        results = pool.map(measure, jobs, chunksize=1)
    summary = {
        'unit_notes': (
            'DN are raw 8-bit DN: I/F times the frame DN per unit I/F (filter scale from '
            'dn_scale.json x exposure x (9.5 AU / spacecraft Sun distance)^2). Distances are '
            'GEOMED pixels from the nearest lit pixel: a body disc at the verified offset '
            f'(matched frames), or {LIT_ABOVE_SKY_DN:g} DN above the darkest quarter.'
        ),
        'summary': _summary(results),
        'unmeasured': unmeasured,
        'unmeasurable': _unmeasurable(results),
        'frames': sorted(
            results, key=lambda r: (r['camera'], 'matched' not in r['roles'], r['frame'])
        ),
    }
    text = json.dumps(_json_ready(summary), indent=2, sort_keys=True, allow_nan=False) + '\n'
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / 'matched_sky.json').write_text(text)
    print(json.dumps(_json_ready(summary['summary']), indent=1))


if __name__ == '__main__':
    main()
