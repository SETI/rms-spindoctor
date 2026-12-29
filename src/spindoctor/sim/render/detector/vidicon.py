"""Effects of a vidicon's target, its readout beam, and its calibrated sky.

The target keeps a faint image of the frame before, and the beam that reads it bends
toward stored charge.  Both act on the vidicon chain's DN plane.  The ground calibration
leaves a dark sky whose level changes from frame to frame and whose level changes smoothly
across each frame.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage

from spindoctor.sim.instruments.schema_detector import VidiconChain
from spindoctor.sim.seeds import derive_effect_seed
from spindoctor.support.stable_math import stable_hypot
from spindoctor.support.types import NDArrayFloatType

__all__ = [
    'BEAM_BEND_GRADIENT_FLOOR',
    'add_residual_image',
    'add_sky_pattern',
    'apply_beam_bend',
    'frame_sky_dn',
]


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


def frame_sky_dn(
    vidicon: VidiconChain, *, scene_level_dn: float | None, drawn: bool, seed: int
) -> float:
    """A vidicon frame's calibrated sky level, in raw DN.

    The real calibrated sky level is a dark-subtraction residual, and it changes from frame
    to frame about the camera's median.  A scene that states the level takes it.  Otherwise
    a frame drawn with the camera's noise takes a level drawn from a normal distribution of
    the camera's scatter about its median, and any other frame takes the median.

    Parameters:
        vidicon: The camera's vidicon chain.
        scene_level_dn: The scene's ``detector.calibrated_sky_dn``, or None.
        drawn: Whether the scene turns on the camera's ``noise`` group.
        seed: The scene's per-frame seed, from which the stream ``detector/sky_level``
            derives.

    Returns:
        The frame's level, in raw DN.
    """
    if scene_level_dn is not None:
        return scene_level_dn
    if not drawn:
        return vidicon.calibrated_sky_dn
    rng = np.random.default_rng(derive_effect_seed(seed, 'detector/sky_level'))
    return vidicon.calibrated_sky_dn + vidicon.calibrated_sky_scatter_dn * float(
        rng.standard_normal()
    )


def add_sky_pattern(
    plane: NDArrayFloatType,
    spreads: tuple[float, ...],
    *,
    half_field_px: float,
    rng: np.random.Generator,
) -> None:
    """Add a frame's large-scale sky pattern to its DN plane in place.

    The pattern is the surface of
    :class:`~spindoctor.sim.instruments.schema_detector.SkyPattern`, with each term's
    coefficient drawn from a normal distribution of mean 0 and the term's spread.  The
    coordinates ``v`` and ``u`` are measured from the frame's center in units of half the
    camera's field, so a frame that covers the full field spans -1 to 1, and a smaller frame
    centered on the detector holds the middle of the same surface.  A frame whose spreads
    are all 0 is left as it is.

    Parameters:
        plane: The DN plane, modified in place.
        spreads: The spreads of the coefficients of ``v``, ``u``, ``(3 v^2 - 1) / 2``,
            ``(3 u^2 - 1) / 2``, and ``v u``, in DN.
        half_field_px: Half the side of the camera's field, in the plane's pixels.
        rng: The effect's seeded generator.
    """
    if not any(spread > 0.0 for spread in spreads):
        return
    size_v, size_u = plane.shape
    v = (np.arange(size_v, dtype=np.float64) - (size_v - 1) / 2.0) / half_field_px
    u = (np.arange(size_u, dtype=np.float64) - (size_u - 1) / 2.0) / half_field_px
    c_v, c_u, c_vv, c_uu, c_vu = np.asarray(spreads) * rng.standard_normal(len(spreads))
    column = c_v * v + c_vv * (1.5 * v * v - 0.5)
    row = c_u * u + c_uu * (1.5 * u * u - 0.5)
    plane += column[:, np.newaxis] + row[np.newaxis, :] + c_vu * np.outer(v, u)
