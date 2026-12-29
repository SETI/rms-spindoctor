"""The exposure: the dark signal, the shutter's effects, and the frame-transfer smear.

The dark current builds up over the exposure and is the same on every line.  The
readout dark builds up while each line waits its turn to be read, whatever the
exposure, so it grows down the frame.  On a CCD both are added before the shot noise,
which they then carry.

A focal-plane shutter exposes some lines longer than others.  A shutter whose blades
travel along the lines opens for less than the commanded exposure, by an offset that
depends on the sample.  A frame-transfer camera, which has no shutter, keeps collecting
light while the image shifts.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from spindoctor.support.types import NDArrayFloatType, NDArrayIntType

__all__ = [
    'add_dark_current',
    'add_readout_dark',
    'apply_frame_transfer_smear',
    'apply_shutter_offset',
    'apply_shutter_shading',
    'readout_dark_profile',
]


def add_dark_current(
    electrons: NDArrayFloatType,
    *,
    rate_e_per_sec: float,
    exposure_sec: float,
) -> None:
    """Add a uniform dark-current pedestal (electrons) in place, pre-Poisson.

    The dark signal accumulates over the exposure.  The chain adds it before the
    Poisson stage, so it carries its own shot noise whenever that stage is on, as it is
    under the ``noise`` group of camera defaults.  When the Poisson stage is turned off,
    the dark signal is a noise-free pedestal.  A zero rate is a no-op.

    Parameters:
        electrons: The electron image, modified in place.
        rate_e_per_sec: Dark current in electrons per second.
        exposure_sec: Exposure time in seconds.
    """
    if rate_e_per_sec <= 0.0:
        return
    electrons += rate_e_per_sec * exposure_sec


def readout_dark_profile(
    size_v: int, *, amplitude: float, nonlinear: float, binning: int
) -> NDArrayFloatType:
    """The dark charge collected by each line while it waits its turn to be read.

    The first line is read at once and the last one waits longest, so the charge grows
    with line number whatever the exposure.

    Parameters:
        size_v: The frame's line count.
        amplitude: The charge collected by a native pixel of the last line, in the
            image's units.
        nonlinear: The exponent of the growth with line number; 1 is linear.
        binning: The readout mode's binning factor ``b``; a frame pixel sums the
            charge of ``b**2`` native pixels.

    Returns:
        The per-line charge of a frame pixel, zeros when ``amplitude`` is 0.
    """
    if amplitude <= 0.0:
        return np.zeros(size_v, dtype=np.float64)
    exponent = nonlinear if nonlinear > 0.0 else 1.0
    result: NDArrayFloatType = amplitude * binning**2 * np.linspace(0.0, 1.0, size_v) ** exponent
    return result


def add_readout_dark(
    plane: NDArrayFloatType,
    profile: NDArrayFloatType,
    *,
    rbi_column_factor: float,
    rbi_columns: NDArrayIntType,
) -> dict[str, Any]:
    """Add the readout dark in place.

    The residual bulk image of a Cassini camera makes some columns collect more dark
    charge than the rest, so each of the ``rbi_columns`` gets ``rbi_column_factor`` of
    the profile on top of it.  A profile of zeros is a no-op.

    Parameters:
        plane: The image, modified in place: electrons on the CCD chain, DN on the
            vidicon chain.
        profile: The per-line charge (:func:`readout_dark_profile`).
        rbi_column_factor: The extra fraction of the profile on the enhanced columns.
        rbi_columns: The enhanced columns.

    Returns:
        The realized readout dark for the truth record.
    """
    peak = float(profile.max())
    if peak <= 0.0:
        return {'active': False}
    plane += profile[:, None]
    enhanced: list[int] = []
    if rbi_column_factor > 0.0 and rbi_columns.size > 0:
        cols = np.unique(rbi_columns)
        plane[:, cols] += (rbi_column_factor * profile)[:, None]
        enhanced = [int(c) for c in cols]
    return {'active': True, 'peak': peak, 'enhanced_columns': enhanced}


def apply_shutter_offset(
    light: NDArrayFloatType, *, integration_sec: float, offset_sec: NDArrayFloatType
) -> None:
    """Scale the light each column collected to the time its shutter was open, in place.

    ``light`` holds what the frame collects over ``integration_sec``.  Each column
    keeps the share ``(integration_sec - offset) / integration_sec`` of it.  A column
    whose offset is as long as the integration time or longer collects no light, and
    so does every column when the integration time is not positive.  (Scene validation
    refuses a scene whose exposure is no longer than its camera's offset.)

    Parameters:
        light: The collected light, one column per entry of ``offset_sec``, modified in
            place.
        integration_sec: The time ``light`` was collected over, in seconds.
        offset_sec: The shutter offset of each column, in seconds.
    """
    if integration_sec <= 0.0:
        light[:] = 0.0
        return
    open_sec = np.maximum(integration_sec - offset_sec, 0.0)
    light *= (open_sec / integration_sec)[np.newaxis, :]


def apply_shutter_shading(
    signal: NDArrayFloatType,
    *,
    top_factor: float,
    bottom_factor: float,
) -> dict[str, Any]:
    """Scale the light by the shutter's line-dependent exposure in place.

    A focal-plane shutter opens and closes line by line, so the effective
    exposure varies from ``top_factor`` at line 0 to ``bottom_factor`` at the
    last line.  Equal factors are a no-op.

    Parameters:
        signal: The collected light, modified in place.
        top_factor: Exposure multiplier at line 0.
        bottom_factor: Exposure multiplier at the last line.

    Returns:
        The realized gradient for the truth record.
    """
    if top_factor <= 0.0 or bottom_factor <= 0.0 or top_factor == bottom_factor:
        return {'active': False}
    size_v, _size_u = signal.shape
    gradient = np.linspace(top_factor, bottom_factor, size_v) / top_factor
    signal *= gradient[:, None]
    return {'active': True, 'top_factor': top_factor, 'bottom_factor': bottom_factor}


def apply_frame_transfer_smear(
    electrons: NDArrayFloatType,
    *,
    t_scrub_sec: float,
    t_transfer_sec: float,
    exposure_sec: float,
) -> dict[str, Any]:
    """Add the frame-transfer vertical column pedestal (electrons) in place.

    A shutterless frame-transfer CCD keeps integrating while the image shifts
    through the bright rows during the pre-exposure scrub and the post-exposure
    transfer, so every column carries a pedestal proportional to its signal
    integral times ``(t_scrub + t_transfer) / t_exp``.  The pedestal differs on
    the two sides of the column's flux centroid: rows below the centroid in
    image coordinates (larger line numbers) receive the scrub share, rows above
    it receive the transfer share.  The scrub and transfer times are
    independent knobs, so swapping their values swaps the side assignment.  A
    zero transfer time or exposure is a no-op.

    The desmear-residual behavior (the ground pipeline's desmear failing through
    saturated columns and leaving residual banding) is not modeled here; the
    planted pedestal is the raw smear.

    Parameters:
        electrons: The electron image, modified in place.
        t_scrub_sec: Pre-exposure scrub time (seconds).
        t_transfer_sec: Post-exposure transfer time (seconds).
        exposure_sec: The time the frame integrates (seconds): the scene exposure plus
            the camera's extra integration time.

    Returns:
        The realized smear summary for the truth record.
    """
    if exposure_sec <= 0.0 or (t_scrub_sec <= 0.0 and t_transfer_sec <= 0.0):
        return {'active': False}
    size_v, _size_u = electrons.shape
    column_sum = electrons.sum(axis=0)
    ped_scrub = column_sum * t_scrub_sec / (exposure_sec * size_v)
    ped_transfer = column_sum * t_transfer_sec / (exposure_sec * size_v)
    rows = np.arange(size_v, dtype=np.float64)[:, None]
    weights = electrons - electrons.min(axis=0, keepdims=True)
    total = weights.sum(axis=0)
    safe = np.where(total > 0.0, total, 1.0)
    centroid = (rows * weights).sum(axis=0) / safe
    below_centroid = rows > centroid[None, :]
    electrons += np.where(below_centroid, ped_scrub[None, :], ped_transfer[None, :])
    return {
        'active': True,
        'mean_pedestal_e': float((ped_scrub + ped_transfer).mean() * 0.5),
    }
