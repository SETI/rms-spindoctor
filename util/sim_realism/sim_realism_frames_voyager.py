"""Read the commanded settings of a Voyager ISS frame for the realism match.

The simulated ``vgiss_*`` cameras scale the DN of a vidicon frame by the frame's filter,
so a twin that does not state the filter renders at the CLEAR scale while the real frame
is filtered.  The vidicon DN scale also follows the Sun's distance, and a Voyager frame
may be of Saturn (9.5 AU), Uranus, or Neptune (30 AU), so a twin that does not state it
renders at the 9.5 AU reference.  This module reads the filter from the frame's label and
the Sun's distance from the observation (``sun_distance_au``).

The wide angle cameras' sky noise rises with a frame's raw dark level, which the
simulator takes as the frame's bias.  This module measures the level on the frame's RAW,
CLEANED, and CALIB products, which lie beside its GEOMED product.  It uses the same
dark-patch estimator as the measurements behind the noise law
(:func:`util.vgiss_dn_scale.measure_sky.measure_lit_frame`).

The real sky level also changes from frame to frame, so a twin takes its frame's far-sky
level as its calibrated sky level: the median sky at least 40 GEOMED pixels from every lit
pixel, measured on the real frame by ``util/vgiss_dn_scale/measure_matched_sky.py``
(``far_sky_dn`` in ``util/vgiss_dn_scale/results/matched_sky.json``).  A frame without that
measurement leaves its twin to draw its level as any scene with the camera's noise does.

The module also says which GEOMED pixels the camera clipped.  The GEOMED product is
calibrated and resampled, so its clipped pixels do not share a single value and cannot be
found from their GEOMED values.  The RAW product beside it reads the camera's full scale,
255 DN, at every clipped pixel.  The RAW product shares the CALIB product's grid.  The
frame's ``*_GEOMA.TAB`` tiepoints carry each GEOMED pixel to a point on that grid
(:func:`util.vgiss_dn_scale.measure_matched_sky.geomed_to_calib`), and the GEOMED pixel is
the bilinear interpolation of the four pixels around that point.  A GEOMED pixel counts as
clipped when any of those four pixels that has a nonzero weight reads the full scale in
the RAW product.  Its value then includes a clipped count.  The rule matches the twins of
the photometric-law study, each of which counts a pixel as clipped when its value lies
within 4 standard deviations of its noise below the full scale.  On the Lambert,
Lommel-Seeliger, and lunar-Lambert twins of the Ganymede frame C1640315 and the Callisto
frame C1642205, every pixel counted as clipped by a twin has a RAW pixel at the full scale
among the four in its interpolation.

When it is imported, it registers its reader for the ``VGISS`` cohort (see
:mod:`util.sim_realism.sim_realism_frames_cassini` for the pattern).
"""

from __future__ import annotations

import json
import math
from functools import cache
from pathlib import Path
from typing import Any, cast

import numpy as np
from filecache import FCPath
from scipy import ndimage
from util.sim_realism.sim_realism_support import FrameSettings, register_frame_settings_reader
from util.vgiss_dn_scale.measure_dn_scale import _read
from util.vgiss_dn_scale.measure_matched_sky import geomed_to_calib, read_tiepoints
from util.vgiss_dn_scale.measure_sky import measure_lit_frame

from spindoctor.sim.instruments.catalog import instrument_entry
from spindoctor.sim.instruments.resolvers import (
    canonical_filter,
    cataloged_filters,
    resolve_vidicon_dn_scale,
)
from spindoctor.support.types import NDArrayBoolType

__all__ = [
    'MATCHED_SKY',
    'far_sky_levels',
    'voyager_clipped_pixels',
    'voyager_frame_settings',
    'voyager_raw_dark_level_dn',
]

#: The measurement of the far-sky levels taken by the twins of the realism match's Voyager
#: frames.
MATCHED_SKY = (
    Path(__file__).resolve().parents[1] / 'vgiss_dn_scale' / 'results' / 'matched_sky.json'
)

#: The distance, in RAW pixels, within which a GEOMED pixel center carried to the RAW grid
#: is moved onto the nearest RAW pixel center.  Roundoff in the tiepoint interpolation can
#: leave a point meant to land on a pixel center a little off it (5.7e-14 pixels at the
#: GEOMED row 401 under a test's linear map), which would give the next pixel a weight of
#: that size.  A neighbor
#: dropped by the move has a weight under a millionth.
_SNAP_PX = 1e-6


def voyager_raw_dark_level_dn(image_path: Any, *, dn_per_if: float) -> float | None:
    """The raw dark level of a Voyager ISS frame: its median raw DN on dark sky.

    Parameters:
        image_path: The GEOMED product's path, as an :class:`~filecache.FCPath` or a
            string.  The frame's RAW, CLEANED, and CALIB products and labels lie beside
            it.
        dn_per_if: The frame's raw DN per unit I/F, which tells dark sky from lit pixels
            on the CALIB product.

    Returns:
        The median of the raw medians of the frame's dark-sky patches, rounded to a whole
        DN with a half DN rounded up, or None when the frame has too few dark-sky patches
        to measure.
    """
    path = FCPath(image_path)
    frame = path.name.split('_')[0]
    local = [
        cast(Path, (path.parent / f'{frame}_{kind}.{ext}').retrieve())
        for kind in ('RAW', 'CLEANED', 'CALIB')
        for ext in ('LBL', 'IMG')
    ]
    level = measure_lit_frame(local[0].parent, frame, dn_per_if=dn_per_if).get('sky_raw_dn')
    # The 8-bit chain rounds the bias with the signal, while the calibration subtracts the
    # bias as given, so the level is rounded to a whole DN, a half DN up.
    return None if level is None else float(math.floor(level + 0.5))


def voyager_clipped_pixels(
    image_path: Any, *, full_scale_dn: float, shape_vu: tuple[int, int]
) -> NDArrayBoolType:
    """Which GEOMED pixels of a Voyager ISS frame take in a clipped RAW pixel.

    The RAW and CALIB products share a grid.  The frame's ``*_GEOMA.TAB`` tiepoints carry
    each GEOMED pixel center onto that grid.  A GEOMED pixel counts as clipped when a RAW
    pixel at the full scale has a positive weight in its bilinear interpolation.  A point
    within a millionth of a pixel (``_SNAP_PX``) of a RAW pixel center is moved onto it,
    so that a weight left by roundoff does not count.  Only a GEOMED pixel inside the
    tiepoints' hull, carried to a point between the first and last RAW pixel centers on
    both axes, can count as clipped.

    Parameters:
        image_path: The GEOMED product's path, as an :class:`~filecache.FCPath` or a
            string.  The frame's RAW product, its label, and its ``*_GEOMA.TAB`` lie
            beside it.
        full_scale_dn: The RAW product's full scale, in DN.
        shape_vu: The GEOMED frame's shape.

    Returns:
        A mask in the GEOMED frame's shape, True at each pixel that counts as clipped.
    """
    path = FCPath(image_path)
    frame = path.name.split('_')[0]
    local = [
        cast(Path, (path.parent / f'{frame}_{name}').retrieve())
        for name in ('RAW.LBL', 'RAW.IMG', 'GEOMA.TAB')
    ]
    directory = local[0].parent
    at_full_scale = np.asarray(_read(directory, frame, 'RAW') >= full_scale_dn, dtype=float)
    rows, cols = np.mgrid[0 : shape_vu[0], 0 : shape_vu[1]]
    line, sample = geomed_to_calib(
        read_tiepoints(directory, frame), rows.astype(float), cols.astype(float)
    )
    in_hull_v, in_hull_u = np.nonzero(np.isfinite(line) & np.isfinite(sample))
    point = np.stack([line[in_hull_v, in_hull_u], sample[in_hull_v, in_hull_u]])
    center = np.rint(point)
    point = np.where(np.abs(point - center) < _SNAP_PX, center, point)
    last = np.reshape(np.array(at_full_scale.shape, dtype=float) - 1.0, (2, 1))
    on_raw = np.all((point >= 0.0) & (point <= last), axis=0)
    # The interpolated mask is positive exactly where a full-scale pixel has a weight
    # above zero.
    clipped = np.zeros(shape_vu, dtype=bool)
    clipped[in_hull_v[on_raw], in_hull_u[on_raw]] = (
        ndimage.map_coordinates(at_full_scale, point[:, on_raw], order=1, mode='nearest') > 0.0
    )
    return clipped


@cache
def far_sky_levels() -> dict[str, float]:
    """The far-sky level, in raw DN, of each measured matched frame, keyed by its frame name.

    Returns:
        ``far_sky_dn`` of each frame of :data:`MATCHED_SKY` that has the role ``matched``
        and a far-sky level.
    """
    frames = json.loads(MATCHED_SKY.read_text())['frames']
    return {
        f['frame']: float(f['far_sky_dn'])
        for f in frames
        if 'matched' in f['roles'] and f.get('far_sky_dn') is not None
    }


def voyager_frame_settings(
    obs: Any, *, image_id: str, instrument: str, image_path: Any
) -> FrameSettings:
    """Read the filter, Sun distance, levels, and clipped pixels of a Voyager frame.

    Parameters:
        obs: The real observation, whose ``subfields`` carry the label's ``filter``, whose
            ``texp`` is the exposure, whose path and midtime give the Sun distance, and
            whose ``data`` give the GEOMED frame's shape.
        image_id: The frame's image ID, for the warning about an uncataloged filter.
        instrument: The sim instrument the frame is matched against.
        image_path: The GEOMED product's resolved path, beside which the frame's RAW,
            CLEANED, and CALIB products and its tiepoints lie.

    Returns:
        The frame's settings.  The Sun distance is in AU.  The bias is the raw dark level
        (:func:`voyager_raw_dark_level_dn`).  The far-sky level (:func:`far_sky_levels`)
        is None when it was not measured.  The clipped pixels are those whose value takes
        in a RAW pixel at the instrument's full scale (:func:`voyager_clipped_pixels`).
        The filter is None when the label does not give one, and the matched scene
        renders at the CLEAR scale.  A label with a filter that has no cataloged DN scale
        gives the reason for leaving the frame out of the match, with the image ID, the
        filter, and the measured ones, since a twin cannot stand in a different filter.
    """
    sun_distance_au = obs.sun_distance_au()
    sky_dn = far_sky_levels().get(image_id.split('_')[0])
    filter_name: str | None = obs.subfields.get('filter')
    measured = cataloged_filters(instrument)
    if filter_name is not None and canonical_filter(instrument, filter_name) not in measured:
        return FrameSettings(
            sun_distance_au=sun_distance_au,
            excluded_reason=(
                f'{image_id}: filter {filter_name} has no measured DN scale for {instrument}; '
                f'measured filters: {", ".join(sorted(measured))}'
            ),
        )
    if filter_name is not None:
        filter_name = canonical_filter(instrument, filter_name)
    detector = instrument_entry(instrument).detector
    vidicon = detector.vidicon
    # Every Voyager entry states its vidicon chain.
    assert vidicon is not None
    lines, samples = np.shape(obs.data)
    dn_per_if = (
        resolve_vidicon_dn_scale(instrument, filter_name)
        * float(obs.texp)
        * (vidicon.reference_sun_distance_au / sun_distance_au) ** 2
    )
    return FrameSettings(
        filter_name=filter_name,
        sun_distance_au=sun_distance_au,
        bias_dn=voyager_raw_dark_level_dn(image_path, dn_per_if=dn_per_if),
        calibrated_sky_dn=sky_dn,
        calibrated_sky_if=None if sky_dn is None else sky_dn / dn_per_if,
        clipped=voyager_clipped_pixels(
            image_path,
            full_scale_dn=detector.saturation_dn,
            shape_vu=(int(lines), int(samples)),
        ),
    )


register_frame_settings_reader('VGISS', voyager_frame_settings)
