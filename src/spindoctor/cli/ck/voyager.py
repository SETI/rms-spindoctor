"""Where the Voyager scan platform's record for an image lies in its clock.

The original scan platform C-kernels hold one record per image, stamped at the
image's own spacecraft clock stop count, and the Voyager host looks that record
up at that count within a few ticks.  The count is the one the image's label
publishes, and it can fall whole FDS minutes (48 s each) after the shutter
closed, so it is not a time the exposure epochs reach.  A corrected segment is
read by the host only if it holds a record at that count too, and a baseline is
the one the host built the observation from only if it is asked at that count.

This module turns the published count into the clock tick both of those need.
It holds what is particular to the Voyager clock, the arithmetic of a count and
the choice of its partition, so that the generic C-kernel steps ask only for
the tick of an object's own record.
"""

import cspyce

from spindoctor.cli.ck.pointing import ImagePointing

# How far from the image's count the host accepts a platform record, in clock
# ticks of 60 ms.
PLATFORM_LOOKUP_TOL_TICKS = 20.0

# A count is ``LEADING:FRAME:LINE``: the leading field counts 48-minute units,
# the frame field the 60 frames of 48 seconds in one, and the line field the 800
# lines of 60 milliseconds in a frame, counted from 1.  One line is one clock
# tick.
_FRAMES_PER_UNIT = 60
_LINES_PER_FRAME = 800
_TICKS_PER_UNIT = _FRAMES_PER_UNIT * _LINES_PER_FRAME


def count_text(units: float) -> str:
    """Return a count given in the clock's leading units as clock text.

    Parameters:
        units: The count as the metadata records it: the leading field plus the
            frame and line fields as a fraction of one.

    Returns:
        The count as ``LEADING:FRAME:LINE``, rounded to the nearest line.
    """
    lines = round(units * _TICKS_PER_UNIT)
    (leading, remainder) = divmod(lines, _TICKS_PER_UNIT)
    (frame, line) = divmod(remainder, _LINES_PER_FRAME)
    return f'{leading}:{frame:02d}:{line + 1:03d}'


def clock_stop_tick(pointing: ImagePointing, sclk_id: int) -> float:
    """Return the clock tick of an image's own scan platform record.

    The clock repeats its counts in each of its partitions, so the count is
    encoded in every partition and the one that lies nearest the exposure is
    the image's.  The spacecraft clock kernel must be furnished.

    Parameters:
        pointing: The image's recorded pointing.
        sclk_id: The spacecraft clock the image's platform is timed against.

    Returns:
        The encoded tick of the image's spacecraft clock stop count.

    Raises:
        ValueError: if the record carries no stop count, or the count lies in no
            partition of the clock.
    """
    if pointing.published_stop_sclk is None:
        raise ValueError(
            f'{pointing.image_name} records no spacecraft clock stop count, which is where the '
            f'scan platform record of the image lies'
        )
    text = count_text(pointing.published_stop_sclk)
    candidates: list[float] = []
    for partition in range(1, len(cspyce.scpart(sclk_id)[0]) + 1):
        try:
            candidates.append(float(cspyce.scencd(sclk_id, f'{partition}/{text}')))
        except (ValueError, RuntimeError) as err:
            if 'SPICE(NOTINPART)' not in str(err):
                raise
    if len(candidates) == 0:
        raise ValueError(
            f'the stop count {text} of {pointing.image_name} lies in no partition of spacecraft '
            f'clock {sclk_id}'
        )
    return min(
        candidates, key=lambda tick: abs(float(cspyce.sct2e(sclk_id, tick)) - pointing.stop_et)
    )
