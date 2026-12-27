"""Read the commanded settings of a Voyager ISS frame for the realism match.

The simulated ``vgiss_*`` cameras scale the DN of a vidicon frame by the frame's filter,
so a twin that does not state the filter renders at the CLEAR scale while the real frame
is filtered.  The vidicon DN scale also follows the Sun's distance, and a Voyager frame
may be of Saturn (9.5 AU), Uranus, or Neptune (30 AU), so a twin that does not state it
renders at the 9.5 AU reference.  This module reads the filter from the frame's label and
the Sun's distance from the observation (``sun_distance_au``).  When it is imported,
it registers its reader for the ``VGISS`` cohort (see
:mod:`util.sim_realism.sim_realism_frames_cassini` for the pattern).
"""

from __future__ import annotations

from typing import Any

from util.sim_realism.sim_realism_support import FrameSettings, register_frame_settings_reader

from spindoctor.sim.instruments.resolvers import canonical_filter, cataloged_filters

__all__ = ['voyager_frame_settings']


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
        label gives none, and the matched scene renders at the CLEAR scale.  A label with
        a filter that has no cataloged DN scale gives the reason for leaving the frame out of
        the match, with the image ID, the filter, and the measured ones, since a twin
        cannot stand in a different filter.
    """
    sun_distance_au = obs.sun_distance_au()
    filter_name: str | None = obs.subfields.get('filter')
    if filter_name is None:
        return FrameSettings(sun_distance_au=sun_distance_au)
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
        filter_name=canonical_filter(instrument, filter_name), sun_distance_au=sun_distance_au
    )


register_frame_settings_reader('VGISS', voyager_frame_settings)
