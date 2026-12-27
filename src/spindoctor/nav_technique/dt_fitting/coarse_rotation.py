"""Coarse acquisition over a grid of model rotations.

A fit that also measures rotation is seeded by the integer search of
:mod:`~spindoctor.nav_technique.dt_fitting.coarse`, repeated with the model turned
to each angle of a grid within the rotation limit.
"""

import math
from collections.abc import Callable
from dataclasses import replace

import numpy as np

from spindoctor.nav_technique.dt_fitting.coarse import CoarseSearchResult
from spindoctor.nav_technique.dt_fitting.constants import (
    DEFAULT_COARSE_MIN_SUPPORT_FRACTION,
)
from spindoctor.nav_technique.dt_fitting.transforms import (
    _rotate_directions,
    _rotate_vertices,
)
from spindoctor.support.types import NDArrayFloatType

__all__ = [
    'coarse_search_over_rotation',
    'rotation_seed_angles_rad',
]

_COARSE_SHIFT_SPACING_PX = 1.0
"""Spacing of the integer coarse search's shift grid, in pixels.

The rotation seed's angle grid is sized against it; see
:func:`rotation_seed_angles_rad`.
"""

_READ_SHARE_ROUNDING = 1.0e-12
"""Slack given to a read share compared against a floor taken from another share.

A share is a ratio of counts, so one equal to the floor can land a rounding step
below it; see :func:`coarse_search_over_rotation`.
"""


def rotation_seed_angles_rad(
    vertices_vu: NDArrayFloatType,
    pivot_vu: tuple[float, float],
    max_rotation_rad: float,
) -> tuple[float, ...]:
    """Return the model rotations the rotation-aware coarse search tries.

    The integer search places the model on a grid of whole pixels, so its seed
    already carries up to half a pixel of rounding.  Turning the model by an angle
    ``a`` about the pivot moves a vertex at distance ``r`` from it by ``r * a``.
    The angle step is therefore one pixel of turn at the farthest vertex, ``1 /
    r_max`` radians: the grid angle nearest the true rotation is then within half
    a step of it, which moves the farthest vertex by at most half a pixel and
    every other vertex by less.  The angle grid's error is then no larger than the
    shift grid's.  A coarser step would let the angle grid, not the shift
    grid, set the seed's error; a finer one would cost more searches for a seed
    the shift grid still rounds to a pixel.

    The grid spans ``[-max_rotation_rad, +max_rotation_rad]`` in ``2 n + 1``
    equal steps, with ``n = ceil(max_rotation_rad * r_max / 1 px)``, so the step
    is at most one pixel of turn and both limits are tried.  The angles come back
    ordered by size, zero first and each negative angle before its positive
    twin, which is the order the search breaks ties in.

    Parameters:
        vertices_vu: ``(N, 2)`` model vertex positions.
        pivot_vu: ``(v, u)`` point the model turns about.
        max_rotation_rad: Largest rotation the fit may report, in radians.

    Returns:
        The angles in radians, starting with ``0.0``.  Only ``(0.0,)`` when the
        limit is zero or every vertex sits on the pivot.

    Raises:
        ValueError: if ``vertices_vu`` is not ``(N, 2)`` or ``max_rotation_rad``
            is negative or not finite.
    """
    verts = np.asarray(vertices_vu, np.float64)
    if verts.ndim != 2 or verts.shape[1] != 2:
        raise ValueError(f'vertices_vu must have shape (N, 2); got {verts.shape}')
    if not (math.isfinite(max_rotation_rad) and max_rotation_rad >= 0.0):
        raise ValueError(f'max_rotation_rad must be finite and >= 0; got {max_rotation_rad!r}')
    if verts.shape[0] == 0:
        return (0.0,)
    lever_arm_px = float(np.hypot(verts[:, 0] - pivot_vu[0], verts[:, 1] - pivot_vu[1]).max())
    n_steps = math.ceil(max_rotation_rad * lever_arm_px / _COARSE_SHIFT_SPACING_PX)
    angles = [0.0]
    for k in range(1, n_steps + 1):
        angle = max_rotation_rad * k / n_steps
        angles.extend((-angle, angle))
    return tuple(angles)


def coarse_search_over_rotation(
    vertices_vu: NDArrayFloatType,
    normals_vu: NDArrayFloatType,
    pivot_vu: tuple[float, float],
    *,
    max_rotation_rad: float,
    shape_vu: tuple[int, int],
    min_support_fraction: float = DEFAULT_COARSE_MIN_SUPPORT_FRACTION,
    search: Callable[[NDArrayFloatType, NDArrayFloatType, float], CoarseSearchResult],
) -> CoarseSearchResult:
    """Run a coarse search at each angle of the rotation grid and keep the best.

    With rotation fitting on, a twisted frame moves the angle-0 coarse peak away
    from the true shift, and the Levenberg-Marquardt trust region then holds the
    fit near that wrong seed.  This search turns the model (vertices about
    ``pivot_vu``, normals with them) to each angle of
    :func:`rotation_seed_angles_rad`, runs ``search`` on the turned model, and
    keeps the smallest angle whose score ties the best one.  The angle-0 search
    receives the arrays unchanged, so its result is exactly the plain search's.

    The scores are comparable across angles because each is a match fraction over
    the same model vertices.  A match fraction ``s`` counted over the ``n``
    distinct pixels the model covers (with a read mask, the winner's read share of
    them, since only the part read is counted) carries a binomial counting noise of
    ``sqrt(s (1 - s) / n)``: turning the model changes which pixels the rounding
    hits, and that alone moves the score by about this much.  A score within one
    such standard error of the best is therefore a tie.  The margin is never less
    than ``1 / n``, one pixel's worth of score, because the binomial term vanishes at
    a perfect score while one pixel can still flip.  On a model whose angle is
    unobservable, such as a circle about its center, every angle ties and the
    angle-0 seed is kept; on a frame with no rotation the angle-0 seed is kept
    unless another angle beats it by more than the noise.

    A turned model can lose vertices off the frame, and a search that counts only
    the survivors can score a small fragment of the model perfectly.  A turned angle
    is therefore a candidate only if at least ``min_support_fraction`` of the
    ORIGINAL model's vertices still round to a pixel inside ``shape_vu``; angle 0
    is always a candidate.  A search with a read mask reports the share of the model
    that counts at its answer, and a turn can move most of the model off the read
    pixels of a narrow window while the part still read matches perfectly.  Its
    support floor is therefore one for every angle: a result is kept only if its share
    is at least ``min_support_fraction`` of the largest share that counts at any shift
    of any angle.  Shares are compared, not counts, because a search over the
    rasterized model counts pixels where one over the vertices counts vertices.  Each
    search has already chosen its winner against its own angle's largest share, so an
    angle whose winner falls below the shared floor is searched again with it, and a
    shift of that angle that clears it can still win.

    Parameters:
        vertices_vu: ``(N, 2)`` model vertex positions.
        normals_vu: ``(N, 2)`` model normals.
        pivot_vu: ``(v, u)`` point the model turns about; the refinement must turn
            the model about the same point.
        max_rotation_rad: Largest rotation the fit may report, in radians.
        shape_vu: ``(H, W)`` of the image the search runs on.
        min_support_fraction: Smallest fraction of the original vertices a turned
            model must keep inside ``shape_vu`` to be a candidate, in ``[0, 1]``.
        search: The technique's own integer search, called with the turned
            vertices, the turned normals, and the smallest read share a shift needs
            (``0.0`` on the first search of each angle).

    Returns:
        The winning :class:`CoarseSearchResult`, with ``rotation_rad`` set to the
        angle it was found at.
    """
    angles = rotation_seed_angles_rad(vertices_vu, pivot_vu, max_rotation_rad)
    # The grid starts at angle 0, searched on the arrays as given.
    first = search(vertices_vu, normals_vu, 0.0)
    if len(angles) == 1:
        return first
    candidates = [(vertices_vu, normals_vu, 0.0, first)]
    n_vertices = float(len(vertices_vu))
    for angle in angles[1:]:
        turned = _rotate_vertices(vertices_vu, pivot_vu, angle)
        rows = np.rint(turned[:, 0])
        cols = np.rint(turned[:, 1])
        n_kept = np.count_nonzero(
            (rows >= 0) & (rows < shape_vu[0]) & (cols >= 0) & (cols < shape_vu[1])
        )
        if n_kept < min_support_fraction * n_vertices:
            continue
        turned_normals = _rotate_directions(normals_vu, angle)
        candidates.append((turned, turned_normals, angle, search(turned, turned_normals, 0.0)))
    floor = min_support_fraction * max(result.max_read_share for *_, result in candidates)
    floor_cut = floor - _READ_SHARE_ROUNDING
    results: list[CoarseSearchResult] = []
    for cand_vertices, cand_normals, angle, result in candidates:
        if result.read_share < floor_cut <= result.max_read_share:
            result = search(cand_vertices, cand_normals, floor_cut)
        if result.read_share >= floor_cut:
            results.append(replace(result, rotation_rad=angle))
    # The angle whose search saw the largest share has a shift at the floor, so one is
    # kept.
    best = max(results, key=lambda result: result.score)
    best_score = best.score
    n_pixels = len(np.unique(np.rint(np.asarray(vertices_vu, np.float64)), axis=0))
    # The score is a fraction of the part of the model that was read, so the counting
    # noise is that of the read part: the winner's read share of the model's pixels.
    n_counted = max(n_pixels * best.read_share, 1.0) if best.read_share > 0.0 else n_pixels
    # A mean of unit-bounded terms can round a hair above 1.0; the binomial needs [0, 1].
    margin_score = min(best_score, 1.0)
    tie_margin = max(math.sqrt(margin_score * (1.0 - margin_score) / n_counted), 1.0 / n_counted)
    # The grid is ordered by angle size, so the first tie is the smallest angle.
    return next(result for result in results if result.score >= best_score - tie_margin)
