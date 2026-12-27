"""Effects of a vidicon's target and its readout beam.

The target keeps a faint image of the frame before, and the beam that reads it bends
toward stored charge.  Both act on the vidicon chain's DN plane.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage

from spindoctor.support.stable_math import stable_hypot
from spindoctor.support.types import NDArrayFloatType

__all__ = ['BEAM_BEND_GRADIENT_FLOOR', 'add_residual_image', 'apply_beam_bend']


def add_residual_image(
    signal: NDArrayFloatType,
    *,
    amplitude: float,
    prior: str,
    offset_v: int,
    offset_u: int,
) -> dict[str, Any]:
    """Add a faint ghost of a prior frame in place (the erase-cycle residual).

    When the light-flood erase cycle is shortened, a faint copy of the prior
    frame survives into the next.  With no prior frame available the current
    frame stands in for it: ``self_offset`` adds ``amplitude`` times a copy of
    the frame shifted by ``(offset_v, offset_u)`` and zero filled, so the ghost of a
    source at an edge leaves the frame instead of wrapping to the far edge.  ``flat``
    adds a uniform ``amplitude`` times the frame mean.  Applied before the detector noise, so
    the ghost carries the noise the rest of the frame does.  A zero amplitude is
    a no-op.

    Parameters:
        signal: The image plane, modified in place.
        amplitude: Ghost strength as a fraction of the prior frame.
        prior: 'self_offset' (a displaced copy of this frame) or 'flat'.
        offset_v: Row shift of the ghost (self_offset).
        offset_u: Column shift of the ghost (self_offset).

    Returns:
        The realized ghost summary for the truth record.
    """
    if amplitude <= 0.0:
        return {'active': False}
    if prior == 'flat':
        signal += amplitude * float(signal.mean())
        return {'active': True, 'prior': 'flat'}
    size_v, size_u = signal.shape
    if abs(offset_v) < size_v and abs(offset_u) < size_u:
        ghost = np.zeros_like(signal)
        # Copy only the overlap: pixels shifted past an edge leave the frame.
        dst_v = slice(max(offset_v, 0), size_v + min(offset_v, 0))
        src_v = slice(max(-offset_v, 0), size_v + min(-offset_v, 0))
        dst_u = slice(max(offset_u, 0), size_u + min(offset_u, 0))
        src_u = slice(max(-offset_u, 0), size_u + min(-offset_u, 0))
        ghost[dst_v, dst_u] = signal[src_v, src_u]
        signal += amplitude * ghost
    return {'active': True, 'prior': 'self_offset', 'offset': [offset_v, offset_u]}


#: The brightness gradient, per pixel, below which the beam does not bend.  A full-brightness
#: edge smoothed at sigma 2 peaks at 0.2 per pixel, so this is a tenth of such an edge's
#: steepest slope; the smoothed noise of a flat scene stays well under it.
BEAM_BEND_GRADIENT_FLOOR = 0.02


def apply_beam_bend(
    signal: NDArrayFloatType,
    *,
    amplitude_px: float,
    full_brightness_dn: float,
) -> dict[str, Any]:
    """Warp the image near bright boundaries by a brightness-dependent bias.

    A vidicon readout beam deflects toward stored charge, so a bright disc's
    limb position shifts by up to a pixel or two, the shift growing with local
    brightness.  This plants that residual geometric error: a smooth displacement
    field along both axes whose amplitude scales with the locally-smoothed
    brightness and whose direction is that of the brightness gradient (toward the
    brighter side).  Each pixel is resampled from the point displaced that way, so a
    bright disc's limb moves outward by the same rule on all four sides.  Where the
    gradient is below :data:`BEAM_BEND_GRADIENT_FLOOR` the displacement is zero, so
    the noise in the interior of a uniform disc or of the sky does not set a direction and
    leaves the image as it is.  It is a deliberately simple, tunable model of a real
    navigation-error source -- the amplitude and sign are knobs a later
    calibration pass fits, not a first-principles beam-physics solution.  A zero
    amplitude is a no-op.

    Local brightness is the smoothed charge over ``full_brightness_dn``, the
    charge a fully lit (signal 1.0) scene stores, capped at 1.  The reference is
    fixed, so a bright spot -- a cosmic-ray hit, say -- bends the beam only
    within reach of the smoothing kernel around it, and not across the frame.

    Parameters:
        signal: The DN image, warped in place.
        amplitude_px: Peak displacement, in pixels, at full local brightness.
        full_brightness_dn: The DN of full local brightness; a non-positive value
            makes the bend a no-op.

    Returns:
        The realized bend summary for the truth record.
    """
    if amplitude_px <= 0.0 or full_brightness_dn <= 0.0:
        return {'active': False}
    size_v, size_u = signal.shape
    smooth = ndimage.gaussian_filter(signal, sigma=2.0)
    brightness = np.clip(smooth / full_brightness_dn, 0.0, 1.0)
    grad_v, grad_u = np.gradient(brightness)
    slope = stable_hypot(grad_v, grad_u)
    # Displace toward the brighter side, scaled by local brightness, only where
    # there is an edge for the beam to bend toward.
    scale = np.where(
        slope >= BEAM_BEND_GRADIENT_FLOOR,
        amplitude_px * brightness / np.where(slope > 0.0, slope, 1.0),
        0.0,
    )
    disp_v = scale * grad_v
    disp_u = scale * grad_u
    vv, uu = np.mgrid[0:size_v, 0:size_u].astype(np.float64)
    warped = ndimage.map_coordinates(signal, [vv + disp_v, uu + disp_u], order=1, mode='nearest')
    signal[:] = warped
    return {
        'active': True,
        'max_displacement_px': float(stable_hypot(disp_v, disp_u).max()),
    }
