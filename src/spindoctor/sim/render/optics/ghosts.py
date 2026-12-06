"""Ghost reflections for the optics stage.

A ghost is a faint internal reflection of the focal-plane image: a displaced,
defocused, low-amplitude copy of the scene added back onto it.  A bright star
casts a ghost the same way an extended source does, so each ghost reflects both
the intensive signal (bodies, rings, sky) and the point-source plane (stars).
Each ghost copies the pre-ghost planes (so ghosts do not reflect one another),
shifts them by its offset, blurs them by its defocus, scales them by its
amplitude, and adds them back in.
"""

import math
from collections.abc import Sequence

from scipy import ndimage

from spindoctor.sim.render.stages import RenderGrid, SimFrame
from spindoctor.sim.scene.declare import declared_value
from spindoctor.sim.scene.truth_optics import OpticsGhost
from spindoctor.support.types import NDArrayFloatType

__all__ = ['apply_ghosts', 'ghost_reach_px']

# How many sigmas the defocus blur reaches: scipy's gaussian_filter default.
_DEFOCUS_TRUNCATE_SIGMA = 4.0


def ghost_reach_px(ghosts: Sequence[OpticsGhost], *, grid: RenderGrid) -> int:
    """How far the scene's ghosts carry light, in render-grid pixels.

    A ghost moves light by its offset, rounded up to a whole pixel because the shift
    interpolates between neighbors, and its defocus blur spreads it farther by the
    blur's truncated half-width.

    Parameters:
        ghosts: The scene ``optics.ghosts`` list of ghost specifications.
        grid: The render grid, to which the detector-pixel offsets and blurs convert.

    Returns:
        The reach of the farthest-reaching ghost; 0 when no ghost carries light.
    """
    reach = 0
    for ghost in ghosts:
        if float(declared_value(ghost, 'amplitude')) == 0.0:
            continue
        dv = grid.to_render(abs(float(declared_value(ghost, 'dv_px'))))
        du = grid.to_render(abs(float(declared_value(ghost, 'du_px'))))
        sigma = grid.to_render(float(declared_value(ghost, 'defocus_sigma')))
        blur = int(_DEFOCUS_TRUNCATE_SIGMA * sigma + 0.5) if sigma > 0.0 else 0
        reach = max(reach, math.ceil(max(dv, du)) + blur)
    return reach


def _add_ghosts_to_plane(
    plane: NDArrayFloatType,
    ghosts: Sequence[OpticsGhost],
    grid: RenderGrid,
) -> None:
    """Add every ghost's displaced, defocused, scaled copy to one plane in place."""
    if not plane.any():
        return
    pre_ghost = plane.copy()
    for ghost in ghosts:
        amplitude = float(declared_value(ghost, 'amplitude'))
        if amplitude == 0.0:
            continue
        dv = grid.to_render(float(declared_value(ghost, 'dv_px')))
        du = grid.to_render(float(declared_value(ghost, 'du_px')))
        defocus_sigma = grid.to_render(float(declared_value(ghost, 'defocus_sigma')))
        copy = ndimage.shift(pre_ghost, (dv, du), order=1, mode='constant', cval=0.0)
        if defocus_sigma > 0.0:
            copy = ndimage.gaussian_filter(
                copy, defocus_sigma, mode='constant', truncate=_DEFOCUS_TRUNCATE_SIGMA
            )
        plane += amplitude * copy


def apply_ghosts(
    frame: SimFrame,
    *,
    ghosts: Sequence[OpticsGhost],
) -> None:
    """Add displaced, defocused, scaled copies of the scene in place.

    The offsets and defocus blurs are in detector pixels and convert to the frame's
    render grid.

    Parameters:
        frame: The frame whose signal and point-source planes receive the ghosts.
        ghosts: The scene ``optics.ghosts`` list of ghost specifications.
    """
    if not ghosts:
        return
    _add_ghosts_to_plane(frame.signal, ghosts, frame.grid)
    _add_ghosts_to_plane(frame.point_e, ghosts, frame.grid)
