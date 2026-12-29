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

When it is imported, it registers its reader for the ``VGISS`` cohort (see
:mod:`util.sim_realism.sim_realism_frames_cassini` for the pattern).
"""

from __future__ import annotations

import json
import math
from functools import cache
from pathlib import Path
from typing import Any, cast

from filecache import FCPath
from util.sim_realism.sim_realism_support import FrameSettings, register_frame_settings_reader
from util.vgiss_dn_scale.measure_sky import measure_lit_frame

from spindoctor.sim.instruments.catalog import instrument_entry
from spindoctor.sim.instruments.resolvers import (
    canonical_filter,
    cataloged_filters,
    resolve_vidicon_dn_scale,
)

__all__ = ['MATCHED_SKY', 'far_sky_levels', 'voyager_frame_settings', 'voyager_raw_dark_level_dn']

#: The measurement of the far-sky levels taken by the twins of the realism match's Voyager
#: frames.
MATCHED_SKY = (
    Path(__file__).resolve().parents[1] / 'vgiss_dn_scale' / 'results' / 'matched_sky.json'
)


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
    """Read the filter, Sun distance, raw dark level, and far-sky level of a Voyager frame.

    Parameters:
        obs: The real observation, whose ``subfields`` carry the label's ``filter``, whose
            ``texp`` is the exposure, and whose path and midtime give the Sun distance.
        image_id: The frame's image ID, for the warning about an uncataloged filter.
        instrument: The sim instrument the frame is matched against.
        image_path: The GEOMED product's resolved path, beside which the frame's RAW,
            CLEANED, and CALIB products lie.

    Returns:
        The frame's settings, with the Sun distance in AU, the raw dark level as the bias
        (:func:`voyager_raw_dark_level_dn`), and the frame's far-sky level
        (:func:`far_sky_levels`), None when it was not measured.  The filter is None when
        the label does not give one, and the matched scene renders at the CLEAR scale.  A
        label with a filter that has no cataloged DN scale gives the reason for leaving the
        frame out of the match, with the image ID, the filter, and the measured ones, since
        a twin cannot stand in a different filter.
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
    vidicon = instrument_entry(instrument).detector.vidicon
    # Every Voyager entry states its vidicon chain.
    assert vidicon is not None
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
    )


register_frame_settings_reader('VGISS', voyager_frame_settings)
