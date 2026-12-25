"""Tell the realism match what bias a real New Horizons LORRI frame had subtracted.

The image library's LORRI products are level 2 science frames, which the mission's
pipeline writes after subtracting the frame's bias.  A frame's header records whether
the step ran (``BIASCORR``) and the bias level removed (``BIASLEVL``, the median of
the detector's dark columns, in DN).  The camera's 12-bit ADC clips at 4095 DN before
the subtraction, so a clipped pixel of the product reads 4095 less that level.
The matching simulated frame carries its bias pedestal and clips at 4095.

This module reads the two header cards and registers its reader for the ``NHLORRI``
cohort (see :func:`util.sim_realism.sim_realism_support.frame_settings_reader`).  The
realism match compares a real frame's saturated fraction against the level set by this
reader's bias.  Pipeline steps beyond the bias level, a synthetic delta-bias image
and the pixel-to-pixel correction, move the clip level by a few DN at most, so the level
is nominal.
"""

from __future__ import annotations

import math
from typing import Any

from astropy.io import fits
from filecache import FCPath
from util.sim_realism.sim_realism_support import FrameSettings, register_frame_settings_reader

__all__ = ['lorri_frame_settings']

# The value of the header's bias-subtraction card when the pipeline ran the step.
_BIAS_STEP_RAN = 'PERFORM'


def lorri_frame_settings(
    obs: Any, *, image_id: str, instrument: str, image_path: Any
) -> FrameSettings:
    """Read the bias a LORRI science frame had subtracted.

    Parameters:
        obs: The real observation, which this reader does not read.
        image_id: The frame's image ID, which this reader does not read.
        instrument: The sim instrument the frame is matched against, which this reader
            does not read.
        image_path: The product's resolved path, as an :class:`~filecache.FCPath` or a
            string.

    Returns:
        The frame's settings, whose only value is the bias subtracted: the header's
        bias level when the pipeline subtracted one, NaN when it did and the header
        does not give the level, and 0 when it did not.
    """
    del obs, image_id, instrument
    header = fits.getheader(str(FCPath(image_path).retrieve()))
    if str(header.get('BIASCORR', '')).strip() != _BIAS_STEP_RAN:
        return FrameSettings(bias_subtracted_dn=0.0)
    level = header.get('BIASLEVL')
    return FrameSettings(bias_subtracted_dn=math.nan if level is None else float(level))


register_frame_settings_reader('NHLORRI', lorri_frame_settings)
