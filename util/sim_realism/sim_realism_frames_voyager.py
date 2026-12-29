"""Read the commanded settings of a Voyager ISS frame for the realism match.

The simulated ``vgiss_*`` cameras scale the DN of a vidicon frame by the frame's filter,
so a twin that does not state the filter renders at the CLEAR scale while the real frame
is filtered.  The vidicon DN scale also follows the Sun's distance, and a Voyager frame
may be of Saturn (9.5 AU), Uranus, or Neptune (30 AU), so a twin that does not state it
renders at the 9.5 AU reference.  This module reads the filter from the frame's label and
the Sun's distance from the observation (``sun_distance_au``).  The real sky level changes
from frame to frame, so a twin takes its frame's far-sky level as its calibrated sky level:
the median sky at least 40 GEOMED pixels from every lit pixel, measured on the real frame by
``util/vgiss_dn_scale/measure_matched_sky.py`` (``far_sky_dn`` in
``util/vgiss_dn_scale/results/matched_sky.json``).  A frame without that measurement keeps its
camera's level.  When it is imported,
it registers its reader for the ``VGISS`` cohort (see
:mod:`util.sim_realism.sim_realism_frames_cassini` for the pattern).
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from typing import Any

from util.sim_realism.sim_realism_support import FrameSettings, register_frame_settings_reader

from spindoctor.sim.instruments.resolvers import canonical_filter, cataloged_filters

__all__ = ['MATCHED_SKY', 'far_sky_levels', 'voyager_frame_settings']

#: The measurement of the realism match's Voyager frames whose far-sky levels the twins take.
MATCHED_SKY = (
    Path(__file__).resolve().parents[1] / 'vgiss_dn_scale' / 'results' / 'matched_sky.json'
)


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
    """Read the filter, the Sun distance, and the far-sky level of a Voyager ISS frame.

    Parameters:
        obs: The real observation, whose ``subfields`` carry the label's ``filter`` and
            whose path and midtime give the Sun distance.
        image_id: The frame's image ID, for the warning about an uncataloged filter.
        instrument: The sim instrument the frame is matched against.
        image_path: The product's resolved path; unused, since a Voyager frame has
            no raw product to read.

    Returns:
        The frame's settings, with the Sun distance in AU and the frame's far-sky level
        (:func:`far_sky_levels`), None when it was not measured.  The filter is None when
        the label gives none, and the matched scene renders at the CLEAR scale.  A label with
        a filter that has no cataloged DN scale gives the reason for leaving the frame out of
        the match, with the image ID, the filter, and the measured ones, since a twin
        cannot stand in a different filter.
    """
    sun_distance_au = obs.sun_distance_au()
    sky_dn = far_sky_levels().get(image_id.split('_')[0])
    filter_name: str | None = obs.subfields.get('filter')
    if filter_name is None:
        return FrameSettings(sun_distance_au=sun_distance_au, calibrated_sky_dn=sky_dn)
    measured = cataloged_filters(instrument)
    if canonical_filter(instrument, filter_name) not in measured:
        return FrameSettings(
            sun_distance_au=sun_distance_au,
            excluded_reason=(
                f'{image_id}: filter {filter_name} has no measured DN scale for {instrument}; '
                f'measured filters: {", ".join(sorted(measured))}'
            ),
        )
    return FrameSettings(
        filter_name=canonical_filter(instrument, filter_name),
        sun_distance_au=sun_distance_au,
        calibrated_sky_dn=sky_dn,
    )


register_frame_settings_reader('VGISS', voyager_frame_settings)
