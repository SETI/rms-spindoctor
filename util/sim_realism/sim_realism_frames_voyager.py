"""Read the commanded settings of a Voyager ISS frame for the realism match.

The simulated ``vgiss_*`` cameras scale the DN of a vidicon frame by the frame's filter,
so a twin that does not state the filter renders at the CLEAR scale while the real frame
is filtered.  The vidicon DN scale also follows the Sun's distance, and a Voyager frame
may be of Saturn (9.5 AU), Uranus, or Neptune (30 AU), so a twin that does not state it
renders at the 9.5 AU reference.  This module reads the filter from the frame's label and
the Sun's distance from the spacecraft's geometry at the frame's time.  When it is imported,
it registers its reader for the ``VGISS`` cohort (see
:mod:`util.sim_realism.sim_realism_frames_cassini` for the pattern).
"""

from __future__ import annotations

import warnings
from typing import Any

from oops.frame import Frame
from oops.path import Path
from util.sim_realism.sim_realism_support import FrameSettings, register_frame_settings_reader

from spindoctor.sim.instruments.resolvers import canonical_filter, cataloged_filters
from spindoctor.sim.instruments.sun_distance import KM_PER_AU

__all__ = ['voyager_frame_settings']


def _sun_distance_au(obs: Any) -> float:
    """The spacecraft's distance from the Sun at the frame's midtime, in AU.

    The distance is the frame's own, whether or not a body is in view.

    Parameters:
        obs: The real observation.
    """
    sun = Path.as_path('SUN').wrt(obs.path, Frame.J2000).event_at_time(obs.midtime)
    return float(sun.pos.norm().vals) / KM_PER_AU


def voyager_frame_settings(
    obs: Any, *, image_id: str, instrument: str, image_path: Any
) -> FrameSettings:
    """Read the filter and Sun distance of a Voyager ISS frame.

    Parameters:
        obs: The real observation, whose ``subfields`` carry the label's ``filter`` and
            whose path and midtime give the Sun distance.
        image_id: The frame's image ID, for the warning about an uncataloged filter.
        instrument: The sim instrument the frame is matched against.
        image_path: The product's resolved path; unused, since a Voyager frame has
            no raw product to read.

    Returns:
        The frame's settings, with the Sun distance in AU.  The filter is None when the
        label gives none or the instrument catalogs no DN scale for it (a warning gives the
        image ID in the second case, and the matched scene renders at the CLEAR scale).
    """
    sun_distance_au = _sun_distance_au(obs)
    filter_name: str | None = obs.subfields.get('filter')
    if filter_name is None:
        return FrameSettings(sun_distance_au=sun_distance_au)
    if canonical_filter(instrument, filter_name) not in cataloged_filters(instrument):
        warnings.warn(
            f'{image_id}: filter {filter_name} is not cataloged for {instrument}; '
            'its matched scene uses the CLEAR scale',
            stacklevel=3,
        )
        return FrameSettings(sun_distance_au=sun_distance_au)
    return FrameSettings(
        filter_name=canonical_filter(instrument, filter_name), sun_distance_au=sun_distance_au
    )


register_frame_settings_reader('VGISS', voyager_frame_settings)
