"""The vertical extent of a ring feature, drawn as a filled band near edge-on.

A ringlet with a vertical extent (``thickness_km``) is a ribbon of that height ``H`` and the
ringlet's radial width. Seen at a small opening angle ``B``, the line of sight crosses the
ribbon's material horizontally, through a chord of the annulus. The material fills the band of
image rows that the ribbon spans. A ring of zero height draws two arms, each a fraction
``sin B * w`` thick. The ribbon draws a band ``H`` thick. An optically thick ribbon therefore
has the equivalent photometric thickness ``Z = H * A / 4 * P``. Poulet et al. (2000, Icarus 145,
147-165, Eqs. 10 to 13) derive the same ``Z`` for the F ring.

The ribbon's material has the normal optical depth ``tau`` over its height ``H``. A line of
sight that runs a length ``L`` through the annulus meets ``tau * L / H``. At each image position
along the line, the rows within ``H / 2`` of a pixel's row form a window. The window meets the
annulus's two arms. They lie at ``+/- sin B * sqrt(r**2 - x**2)``. The overlap of the window
with an arm gives the chord. The pixel is a band of that depth over the rows that the window
reaches. The band's photometry is the single-scattering closed form of
:func:`~spindoctor.sim.render.rings.photometry.ring_reflection_factor` for the lit face, at the
viewing cosine ``H / L`` of a slab with that depth along the line of sight. Light that enters a
volume of dust from either side reaches the same material. The ribbon takes the lit form
whatever the sign of the Sun's elevation.

The band is drawn from the feature's drawn orbit, taken at the longitude of each arm, and from
its constant optical depth. The planet's shadow and the light of the planet are not drawn on
it. A ringlet with an arc, clumps, or azimuthal structure, and a ringlet that a gap crosses,
is drawn as a plane.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import cast

import numpy as np

from spindoctor.sim.render.rings.clutter import propeller_radial_reach
from spindoctor.sim.render.rings.footprint import PlacedFeature
from spindoctor.sim.render.rings.photometry import (
    feature_phase,
    ring_multiple_scattering,
    ring_reflection_factor,
)
from spindoctor.sim.render.rings.placement import place_feature
from spindoctor.sim.render.rings.profiles import feature_boundaries
from spindoctor.sim.render.stages import RenderGrid
from spindoctor.sim.scene.declare import declared_value
from spindoctor.sim.scene.truth_ring import RingFeatureEntry, RingSystem
from spindoctor.sim.shared.ring_projection import RingProjection, ring_sight_rays
from spindoctor.support.constants import PIXEL_CENTER_TO_CORNER_PX
from spindoctor.support.stable_math import stable_hypot
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType

__all__ = [
    'RibbonMaps',
    'feature_ribbon',
    'ribbon_height_km',
    'ribbon_heights',
    'ribbons_clear_of_gaps',
]

# The smallest sine of the opening angle that the ribbon's image rows are scaled by.  The two
# arms of a plane seen exactly edge-on coincide at the line. This value reproduces that.
_MIN_SIN_B = 1.0e-9
# Arms that reach fewer rows than this from the ring's line coincide in the image.
_COINCIDENT_ROWS = 1.0e-3
# The longitude iterations that place each arm.  The arm's radius depends on its longitude and
# the longitude on its radius.  The orbit's radius varies by far less than itself. Two
# passes settle it.
_LONGITUDE_PASSES = 2
# The points along a ray, between its crossings of the boundary's widest circle, that the
# search for the point deepest inside an eccentric boundary samples.
_PIVOT_SAMPLES = 9
# The halvings of the bracket around each end of a ray's span inside an eccentric boundary.
_BISECTIONS = 26
# A direction component this small is zero: the ray runs parallel to the slab or is vertical.
_PARALLEL_EPS = 1.0e-12
# The viewing cosines at which the multiple-scattering table is read, equally spaced in their
# logarithm from 0.02 (a slab seen along 1 in 50 of its height) to 1.  A ray takes the value
# interpolated between the two nodes that bracket its own cosine.
_MU_NODES = np.geomspace(0.02, 1.0, 8)
_MU_LOG_STEP = math.log(_MU_NODES[1] / _MU_NODES[0])
# A perspective ribbon's rays per pixel along each image axis.
_SUBSAMPLES = 4
# The slices that cut a pixel along the line of nodes in an orthographic ribbon.
_END_SLICES = 8
# The candidate pixels that the fine pass of a perspective ribbon takes at a time.  Each
# carries _SUBSAMPLES squared rays.  A batch holds about a million rays.
_FINE_BATCH = 65536
# The grid rows that the coarse test of a perspective ribbon takes at a time.
_STRIP_ROWS = 128


@dataclass(frozen=True)
class RibbonMaps:
    """The maps of one feature's ribbon on the render grid.

    Parameters:
        intensity: The emitted brightness of each pixel.
        transmission: The share of the light behind that passes each pixel.
        mask: The pixels that the ribbon covers.
        toward_observer: Where the ribbon covers a pixel, how far the ribbon's front-most
            material at the pixel lies toward the observer from the ring center's depth,
            in render-grid ring-plane units.  Elsewhere 0.
    """

    intensity: NDArrayFloatType
    transmission: NDArrayFloatType
    mask: NDArrayBoolType
    toward_observer: NDArrayFloatType


def ribbon_height_km(feature: RingFeatureEntry, ring_system: RingSystem) -> float:
    """The vertical extent of a feature that is drawn as a ribbon, in km.

    Only a ringlet is drawn as a ribbon.  The ribbon has the same optical depth and
    brightness at every longitude.  A ringlet that fills an arc, holds clumps, or has
    azimuthal modulation of its own or of the system is therefore drawn as a plane.  So is a
    ringlet whose orbit or outer orbit has inclination modes.  A ribbon's height is its own
    ``thickness_km``, or the ring system's when it sets none.

    Parameters:
        feature: The ring feature.
        ring_system: The scene's ring system.

    Returns:
        The height, or 0 for a feature that is not drawn as a ribbon.
    """
    if feature.kind != 'ringlet':
        return 0.0
    structure = feature.structure
    if structure is not None and (
        structure.has_arc or structure.clumps or structure.azimuthal is not None
    ):
        return 0.0
    if ring_system.azimuthal is not None:
        return 0.0
    # A ribbon is drawn at its orbit's radius in the ring plane, which has no heights for an
    # inclination mode to lift.
    outer = getattr(feature, 'outer_orbit', None)
    if feature.orbit.inclination_modes or (outer is not None and outer.inclination_modes):
        return 0.0
    if feature.thickness_km is None:
        return float(ring_system.thickness_km or 0.0)
    return float(feature.thickness_km)


def ribbon_heights(ring_system: RingSystem, inclinations: tuple[float, ...]) -> dict[int, float]:
    """The features that are ribbons, with their heights in km.

    A ringlet that has a height is a ribbon while the far arm of the largest ring lies within
    one height of the ring plane, ``sin(B) * R <= H``.  That is twice the inclination that
    the height gives the plane.  The opening angle is the one at the ring center.

    Parameters:
        ring_system: The scene's ring system.
        inclinations: The inclination of each feature's plane.

    Returns:
        The height of each ribbon, by the feature's position in the system's list.
    """
    sin_obs = abs(math.sin(math.radians(float(ring_system.geometry.opening_deg_obs))))
    heights = {
        index: ribbon_height_km(feature, ring_system)
        for index, feature in enumerate(ring_system.features or ())
    }
    return {
        index: height
        for index, height in heights.items()
        if height > 0.0 and sin_obs <= 2.0 * inclinations[index]
    }


def ribbons_clear_of_gaps(
    ribbons: dict[int, float],
    ring_system: RingSystem,
    *,
    grid: RenderGrid,
    km_per_pixel: float,
) -> dict[int, float]:
    """The ribbons that no gap, no density wave, and no propeller of the system overlaps.

    A gap takes optical depth from the material it crosses.  So do the negative lobes of a
    density wave.  The ribbon has one constant depth that a gap or a wave cannot lower, so a
    ringlet whose radial band meets either is drawn as a plane, where they are subtracted.
    A propeller stirs the material about its moonlet's orbit, which a ribbon of constant
    depth cannot show, so a ringlet whose band meets a propeller's radial reach is drawn as
    a plane too.

    Parameters:
        ribbons: The height of each ribbon, by the feature's position in the system's list.
        ring_system: The scene's ring system.
        grid: The render grid.
        km_per_pixel: The ring plane's scale, in km per ring-plane pixel.

    Returns:
        The ribbons whose radial bands no gap or wave reaches.
    """
    features = ring_system.features or ()

    def band(index: int) -> tuple[float, float]:
        """The radial bounds of one feature on the render grid."""
        placed = place_feature(
            features[index],
            grid=grid,
            km_per_pixel=km_per_pixel,
            height_to_radius=0.0,
            height_per_radius=0.0,
            margin=0.0,
        )
        return placed.lo, placed.hi

    gap_bands = [band(i) for i, f in enumerate(features) if f.kind in ('gap', 'wave')]
    # A propeller's lobes reach their offset plus the width of the Gaussian tails.
    for moonlet in ring_system.moonlets or ():
        if moonlet.propeller is not None:
            center, reach = propeller_radial_reach(moonlet, moonlet.propeller, grid=grid)
            gap_bands.append((center - reach, center + reach))
    kept: dict[int, float] = {}
    for index, height in ribbons.items():
        lo, hi = band(index)
        if not any(g_lo < hi and lo < g_hi for g_lo, g_hi in gap_bands):
            kept[index] = height
    return kept


def _overlap_integral(
    t: NDArrayFloatType, center: NDArrayFloatType, half_window: float, half_pixel: float
) -> NDArrayFloatType:
    """The integral, up to ``t``, of the overlap of a moving window with a pixel's rows.

    The window, of half height ``half_window``, is centered on ``t``.  The pixel covers
    ``center +/- half_pixel``.  The overlap's length is a trapezoid in ``t``. It is a sum of
    four ramps. Its integral is a sum of four half squares.

    Parameters:
        t: The window centers.
        center: The pixel's center row.
        half_window: Half the window's height.
        half_pixel: Half the pixel's height.

    Returns:
        The integral from minus infinity to each ``t``.
    """
    flat = abs(half_window - half_pixel)
    reach = half_window + half_pixel
    total = np.zeros_like(t)
    for start, sign in (
        (center - reach, 1.0),
        (center - flat, -1.0),
        (center + flat, -1.0),
        (center + reach, 1.0),
    ):
        ramp = np.maximum(t - start, 0.0)
        total += sign * 0.5 * ramp * ramp
    return total


def _pixel_slices(node: float) -> list[tuple[float, float, float, float]]:
    """The slices across the line of nodes that cut a unit pixel square.

    Parameters:
        node: The line of nodes' angle in the image in radians.

    Returns:
        For each slice its offset along the line, the middle and half length of the pixel's
        chord across the line there, and the slice's width along the line.  A line parallel to
        a pixel side gives equal slices.
    """
    cos_n, sin_n = abs(math.cos(node)), abs(math.sin(node))
    reach = 0.5 * (cos_n + sin_n)
    width = 2.0 * reach / _END_SLICES
    pieces: list[tuple[float, float, float, float]] = []
    for index in range(_END_SLICES):
        offset = -reach + (index + 0.5) * width
        # The point at ``offset`` along the line and ``r`` across it lies in the square when
        # its pixel coordinates (offset cos - r sin, offset sin + r cos) are within one half.
        low, high = -math.inf, math.inf
        for coef_r, coef_s in ((-math.sin(node), math.cos(node)), (math.cos(node), math.sin(node))):
            if abs(coef_r) < _PARALLEL_EPS:
                continue
            ends = sorted(((-0.5 - offset * coef_s) / coef_r, (0.5 - offset * coef_s) / coef_r))
            low, high = max(low, ends[0]), min(high, ends[1])
        if high > low:
            pieces.append((offset, 0.5 * (low + high), 0.5 * (high - low), width))
    return pieces


def _span_in_pixel(
    low: NDArrayFloatType, high: NDArrayFloatType, center: NDArrayFloatType, half_pixel: float
) -> NDArrayFloatType:
    """The length of the interval ``[low, high]`` that lies within the pixel's rows."""
    span: NDArrayFloatType = np.maximum(
        np.minimum(high, center + half_pixel) - np.maximum(low, center - half_pixel), 0.0
    )
    return span


def _slab_span(
    origin: Sequence[NDArrayFloatType],
    direction: Sequence[NDArrayFloatType],
    half_height: float,
) -> tuple[NDArrayFloatType, NDArrayFloatType]:
    """The span of each ray's parameter ``t >= 0`` inside the slab ``|z| <= half_height``.

    Parameters:
        origin: The rays' origins in the ring frame.
        direction: The rays' directions.
        half_height: Half the slab's height.

    Returns:
        ``(start, end)``, with ``start > end`` for a ray that misses the slab.
    """
    oz, dz = origin[2], direction[2]
    moving = np.abs(dz) > _PARALLEL_EPS
    safe = np.where(moving, dz, 1.0)
    t_a = (-half_height - oz) / safe
    t_b = (half_height - oz) / safe
    inside = np.abs(oz) <= half_height
    start = np.where(moving, np.minimum(t_a, t_b), np.where(inside, 0.0, np.inf))
    end = np.where(moving, np.maximum(t_a, t_b), np.where(inside, np.inf, -np.inf))
    return np.maximum(start, 0.0), end


def _circle_crossings(
    origin: Sequence[NDArrayFloatType],
    direction: Sequence[NDArrayFloatType],
    radius: NDArrayFloatType,
) -> tuple[NDArrayFloatType, NDArrayFloatType, NDArrayBoolType]:
    """Where each ray's horizontal track crosses a circle about the ring center.

    Parameters:
        origin: The rays' origins in the ring frame.
        direction: The rays' directions.
        radius: The circle's radius for each ray.

    Returns:
        ``(near, far, hit)``: the ray parameters of the two crossings and whether the
        track meets the circle. A vertical ray is inside the circle for every ``t`` or for
        none.
    """
    dx, dy = direction[0], direction[1]
    quad = dx * dx + dy * dy
    half_middle = origin[0] * dx + origin[1] * dy
    constant = origin[0] ** 2 + origin[1] ** 2 - radius**2
    vertical = quad < _PARALLEL_EPS
    safe = np.where(vertical, 1.0, quad)
    discriminant = half_middle**2 - quad * constant
    root = np.sqrt(np.maximum(discriminant, 0.0))
    near = np.where(vertical, -np.inf, (-half_middle - root) / safe)
    far = np.where(vertical, np.inf, (-half_middle + root) / safe)
    hit = np.where(vertical, constant <= 0.0, discriminant >= 0.0)
    return near, far, cast(NDArrayBoolType, hit)


def _circle_span(
    origin: Sequence[NDArrayFloatType],
    direction: Sequence[NDArrayFloatType],
    *,
    radius_at: Callable[[NDArrayFloatType], NDArrayFloatType],
    radius_range: tuple[float, float],
) -> tuple[NDArrayFloatType, NDArrayFloatType]:
    """The span of each ray's parameter inside the curve drawn by a feature's boundary.

    The boundary's radius depends on the longitude.  A ray is inside the boundary where its
    distance from the ring center is at most the radius at its longitude.  The circle of the
    boundary's largest radius holds the whole span.  The search takes the point of the
    ray within that circle where the ray is deepest inside the boundary, then bisects each
    end of the span between that point and the circle.  A ray that is nowhere inside the
    boundary misses it, however close its track passes to a circle of the mean radius.

    Parameters:
        origin: The rays' origins in the ring frame.
        direction: The rays' directions.
        radius_at: The boundary's radius at each longitude.
        radius_range: The smallest and the largest radius the boundary reaches.

    Returns:
        ``(start, end)``, with ``start > end`` for a ray that misses the boundary.
    """
    low, high = radius_range
    near, far, hit = _circle_crossings(origin, direction, np.full(np.shape(origin[0]), high))
    if low == high:
        return np.where(hit, near, np.inf), np.where(hit, far, -np.inf)

    def depth(t: NDArrayFloatType) -> NDArrayFloatType:
        """The ray's distance from the ring center less the boundary's radius, at ``t``."""
        finite = np.where(np.isfinite(t), t, 0.0)
        x, y = origin[0] + finite * direction[0], origin[1] + finite * direction[1]
        lam = np.mod(np.arctan2(y, x), 2.0 * math.pi)
        return stable_hypot(x, y) - radius_at(lam)

    # A vertical ray is inside the circle for every t or for none.  Its depth is the same
    # along it.
    vertical = ~np.isfinite(near) | ~np.isfinite(far)
    lo_end = np.where(vertical, 0.0, near)
    hi_end = np.where(vertical, 0.0, far)
    best_t, best_depth = lo_end, depth(lo_end)
    for fraction in np.linspace(0.0, 1.0, _PIVOT_SAMPLES)[1:]:
        t = lo_end + fraction * (hi_end - lo_end)
        candidate = depth(t)
        deeper = candidate < best_depth
        best_t, best_depth = np.where(deeper, t, best_t), np.where(deeper, candidate, best_depth)
    inside = hit & (best_depth <= 0.0)
    outer_near, outer_far = lo_end, hi_end
    inner_near, inner_far = best_t, best_t
    for _ in range(_BISECTIONS):
        # Each bisection keeps one point outside the boundary and one inside it.
        mid = 0.5 * (outer_near + inner_near)
        is_inside = depth(mid) <= 0.0
        outer_near, inner_near = (
            np.where(is_inside, outer_near, mid),
            np.where(is_inside, mid, inner_near),
        )
        mid = 0.5 * (outer_far + inner_far)
        is_inside = depth(mid) <= 0.0
        outer_far, inner_far = (
            np.where(is_inside, outer_far, mid),
            np.where(is_inside, mid, inner_far),
        )
    start = np.where(vertical, -np.inf, inner_near)
    end = np.where(vertical, np.inf, inner_far)
    return np.where(inside, start, np.inf), np.where(inside, end, -np.inf)


def _longitude(
    origin: Sequence[NDArrayFloatType],
    direction: Sequence[NDArrayFloatType],
    t: NDArrayFloatType,
) -> NDArrayFloatType:
    """The ring-plane longitude of each ray's point at the parameter ``t``."""
    finite = np.where(np.isfinite(t), t, 0.0)
    lam: NDArrayFloatType = np.arctan2(
        origin[1] + finite * direction[1], origin[0] + finite * direction[0]
    )
    return np.mod(lam, 2.0 * math.pi)


def _span_overlap(
    first: tuple[NDArrayFloatType, NDArrayFloatType],
    second: tuple[NDArrayFloatType, NDArrayFloatType],
) -> NDArrayFloatType:
    """The length of the overlap of two spans, 0 for spans that do not meet."""
    with np.errstate(invalid='ignore'):
        length: NDArrayFloatType = np.minimum(first[1], second[1]) - np.maximum(first[0], second[0])
    return np.where(np.isnan(length), 0.0, np.maximum(length, 0.0))


def _annulus_path(
    origin: Sequence[NDArrayFloatType],
    direction: Sequence[NDArrayFloatType],
    *,
    half_height: float,
    inner_at: Callable[[NDArrayFloatType], NDArrayFloatType],
    outer_at: Callable[[NDArrayFloatType], NDArrayFloatType],
    inner_range: tuple[float, float],
    outer_range: tuple[float, float],
) -> tuple[NDArrayFloatType, NDArrayFloatType]:
    """The length of each ray inside the slab ``|z| <= half_height`` and the annulus.

    The annulus is between the inner and the outer boundary.  A ray that crosses its hole
    meets two arms of material, the one it enters first and the one beyond the hole.  The
    arms keep their own lengths, since they lie at different heights.

    Parameters:
        origin: The rays' origins in the ring frame.
        direction: The rays' directions, whose length scales the parameter.
        half_height: Half the slab's height.
        inner_at: The inner boundary's radius at each longitude.
        outer_at: The outer boundary's radius at each longitude.
        inner_range: The smallest and the largest radius of the inner boundary.
        outer_range: The smallest and the largest radius of the outer boundary.

    Returns:
        ``(path, front)``, each with a leading axis of two, the near arm and the far arm.  The
        path is the length of each ray inside the arm.  The front is the distance along the
        ray to the arm's first material.  The front is meaningful where the path is positive.
        A ray that does not cross the hole has its whole path in the near arm.
    """
    slab = _slab_span(origin, direction, half_height)
    outer = _circle_span(origin, direction, radius_at=outer_at, radius_range=outer_range)
    inner = _circle_span(origin, direction, radius_at=inner_at, radius_range=inner_range)
    length = np.sqrt(sum(component**2 for component in direction))
    with np.errstate(invalid='ignore'):
        entry = np.maximum(slab[0], outer[0])
        leave = np.minimum(slab[1], outer[1])
        hole = inner[0] < inner[1]
        # The near arm ends where the ray enters the hole.  The far arm begins where it
        # leaves the hole.  A ray that misses the hole has no far arm.
        near_end = np.minimum(leave, np.where(hole, inner[0], np.inf))
        far_start = np.where(hole, np.maximum(entry, inner[1]), np.inf)
        near_span = near_end - entry
        far_span = leave - far_start
    spans = np.stack([near_span, far_span])
    path = np.where(np.isnan(spans), 0.0, np.maximum(spans, 0.0)) * length
    starts = np.stack([entry, far_start])
    front = np.where(np.isfinite(starts), starts, 0.0) * length
    return path, front


def _cell_cdf(x: NDArrayFloatType, across: float, along: float) -> NDArrayFloatType:
    """The share of a ray's cell that lies below a height ``x`` from its center.

    The cell is a square of the sample spacing in the image.  Its height across the ribbon
    is the sum of two uniform components, ``across`` and ``along``, one from each side of
    the cell.
    The sum has a trapezoidal density.  Its distribution function is a sum of four half
    squares.

    Parameters:
        x: The height, in the units of the ring frame.
        across: The extent of the cell's height from one image axis.
        along: The extent of the cell's height from the other.

    Returns:
        The distribution function at each ``x``.
    """
    if min(across, along) < _PARALLEL_EPS:
        width = max(across, along)
        share: NDArrayFloatType = np.clip((x + 0.5 * width) / width, 0.0, 1.0)
        return share
    half_sum, half_diff = 0.5 * (across + along), 0.5 * abs(across - along)
    total = np.zeros_like(x)
    for shift, sign in ((half_sum, 1.0), (half_diff, -1.0), (-half_diff, -1.0), (-half_sum, 1.0)):
        ramp = np.maximum(x + shift, 0.0)
        total += sign * 0.5 * ramp * ramp
    share = np.clip(total / (across * along), 0.0, 1.0)
    return share


def _cell_share(
    low: NDArrayFloatType, high: NDArrayFloatType, *, across: float, along: float
) -> NDArrayFloatType:
    """The share of a ray's cell whose height from its center lies in ``[low, high]``."""
    with np.errstate(invalid='ignore'):
        empty = ~(high > low)
        safe_low = np.where(empty, 0.0, low)
        safe_high = np.where(empty, 0.0, high)
    share: NDArrayFloatType = np.where(
        empty, 0.0, _cell_cdf(safe_high, across, along) - _cell_cdf(safe_low, across, along)
    )
    return share


def _perspective_ribbon(
    feature: RingFeatureEntry,
    item: PlacedFeature,
    *,
    height_px: float,
    inclination: float,
    shape: tuple[int, int],
    center_v: float,
    center_u: float,
    projection: RingProjection,
    mu0: float,
    phase_angle: float,
    epoch: float,
    time: float,
) -> RibbonMaps | None:
    """Draw a ribbon from each pixel's own line of sight, as a perspective view has them.

    A pixel's rays are those through a grid of points over the pixel. Each ray's path
    through the slab and the annulus gives its optical depth ``tau * L / H`` and its slab
    viewing cosine ``H / L``. The pixel's emission and transmission are the means over its
    rays. A coarse test over the whole grid keeps the work on the pixels that any of those
    rays can cross when the ribbon has its widest bounds.

    Parameters:
        feature: The ringlet.
        item: The ringlet as placed on the render grid.
        height_px: The ribbon's height in render-grid pixels.
        inclination: The sine of the least elevation of the feature's plane.
        shape: The render grid's shape.
        center_v: The ring system's center v on the render grid.
        center_u: The ring system's center u on the render grid.
        projection: The perspective view on the render grid.
        mu0: ``|sin B_sun|``.
        phase_angle: The phase angle in radians.
        epoch: The ring epoch in TDB seconds.
        time: The scene time in TDB seconds.

    Returns:
        The ribbon's maps, or None when it covers zero pixels.
    """
    # A ribbon can fall between two rows of a pixel's rays.  Its edges fall between rows at
    # any height.  Its rays are traced through a slab wide enough to reach it from the
    # nearest rows.  The share of each ray's cell that the physical slab covers sets how much
    # of the ray's light meets material (see below).  The coverage is continuous in height.
    spacing = 1.0 / _SUBSAMPLES
    # The cell of a ray, a square of the spacing on the image, has these components across the
    # ribbon, whose line of nodes is turned by the node angle.  Its height spans their sum.
    node = math.radians(projection.node_deg)
    cell_across, cell_along = spacing * abs(math.cos(node)), spacing * abs(math.sin(node))
    # A ray whose slab-center offset is within half the cell's height plus half the physical
    # height can cover part of the ribbon.  The slab is traced that wide.
    half_height = 0.5 * (height_px + cell_across + cell_along)
    tau = float(item.layout.tau)
    size_v, size_u = shape
    v_centers = np.arange(size_v, dtype=np.float64) + PIXEL_CENTER_TO_CORNER_PX - center_v
    u_centers = np.arange(size_u, dtype=np.float64) + PIXEL_CENTER_TO_CORNER_PX - center_u

    def bounds_at(lam: NDArrayFloatType) -> tuple[NDArrayFloatType, NDArrayFloatType]:
        """The ringlet's inner and outer radii at each longitude."""
        bounds = feature_boundaries(
            item.orbit, item.outer_orbit, lam, epoch=epoch, time=time, structure=item.structure
        )
        assert bounds.outer is not None
        return bounds.inner, bounds.outer

    def widest(lam: NDArrayFloatType, *, outer: bool) -> NDArrayFloatType:
        """The widest boundary the ringlet's orbit reaches, for the coarse test."""
        return np.full_like(lam, item.hi if outer else item.lo)

    steps = (np.arange(_SUBSAMPLES) + 0.5) / _SUBSAMPLES - 0.5
    sub_v = np.repeat(steps, _SUBSAMPLES)
    sub_u = np.tile(steps, _SUBSAMPLES)
    # The coarse test sends the rays of the fine pass through the ribbon's widest bounds, so
    # a pixel is kept whenever any of its rays can cross the ribbon.
    candidates = np.zeros(shape, dtype=np.bool_)
    for start in range(0, size_v, _STRIP_ROWS):
        rows = slice(start, min(start + _STRIP_ROWS, size_v))
        for probe_v, probe_u in zip(sub_v, sub_u, strict=True):
            origin, direction = ring_sight_rays(
                (v_centers[rows] + probe_v)[:, np.newaxis],
                (u_centers + probe_u)[np.newaxis, :],
                projection=projection,
            )
            path, _front = _annulus_path(
                origin,
                direction,
                half_height=half_height,
                inner_at=lambda lam: widest(lam, outer=False),
                outer_at=lambda lam: widest(lam, outer=True),
                inner_range=(item.lo, item.lo),
                outer_range=(item.hi, item.hi),
            )
            candidates[rows] |= (path > 0.0).any(axis=0)
    rows_hit, cols_hit = np.nonzero(candidates)
    if rows_hit.size == 0:
        return None
    intensity = np.zeros(shape, dtype=np.float64)
    transmission = np.ones(shape, dtype=np.float64)
    mask = np.zeros(shape, dtype=np.bool_)
    toward_observer = np.zeros(shape, dtype=np.float64)
    assert projection.distance is not None
    camera_focal = float(projection.distance)
    # The fine pass takes the candidate pixels a batch at a time.  That bounds the rays held
    # at once when the ribbon fills much of the frame.  Each batch reads the
    # multiple-scattering table by interpolation on each ray's own viewing cosine.
    for first in range(0, rows_hit.size, _FINE_BATCH):
        batch = slice(first, first + _FINE_BATCH)
        batch_rows, batch_cols = rows_hit[batch], cols_hit[batch]
        dv = v_centers[batch_rows][:, np.newaxis] + sub_v[np.newaxis, :]
        du = u_centers[batch_cols][:, np.newaxis] + sub_u[np.newaxis, :]
        origin, direction = ring_sight_rays(dv, du, projection=projection)
        path, front = _annulus_path(
            origin,
            direction,
            half_height=half_height,
            inner_at=lambda lam: bounds_at(lam)[0],
            outer_at=lambda lam: bounds_at(lam)[1],
            inner_range=(item.lo, item.hi),
            outer_range=(item.lo, item.hi),
        )
        inside = path > 0.0
        any_arm = inside.any(axis=0)
        painted = any_arm.any(axis=1)
        if not bool(np.any(painted)):
            continue
        # A ray's path L through a slab of height H is the slab seen at the viewing cosine
        # H / L with the normal depth tau. A path shorter than H is a slab seen face-on with
        # the depth tau * L / H.  Where the slab is thinner than the traced one, a ray that
        # stays in the traced slab for a vertical extent e meets the physical slab with the
        # share of its cell of the sample spacing S that the slab, grown by e, overlaps, and then
        # has the path L * H / e inside it when e exceeds H, and L otherwise.
        ray_length = np.sqrt(sum(component**2 for component in direction))
        rise = np.abs(direction[2]) / ray_length
        # Each ray stands for a cell of the sample spacing on the image.  Its height across the
        # ribbon is the sum of the cell's two components, set by the line of nodes.  A ribbon
        # grown by the ray's own vertical extent covers the share of the cell that lies within
        # it.  The shares sum to the physical height whatever the ribbon's offset from the rows.
        # The two arms of a ray that crosses the hole lie at their own heights and have their
        # own cell shares.
        arms = []
        for arm in range(2):
            slant = path[arm][inside[arm]]
            extent = (path[arm] * rise)[inside[arm]]
            t_mid = (front[arm] + 0.5 * path[arm]) / ray_length
            offset = np.broadcast_to(origin[2] + direction[2] * t_mid, path[arm].shape)[inside[arm]]
            reach = 0.5 * (height_px + extent)
            physical = slant * np.minimum(height_px / np.maximum(extent, 1.0e-300), 1.0)
            mu_eff = np.minimum(height_px / physical, 1.0)
            tau_map = tau * np.minimum(physical / height_px, 1.0)
            emission = np.zeros_like(path[arm])
            emission[inside[arm]] = _band_emission(
                feature, tau_map, mu_eff, mu0=mu0, inclination=inclination, phase_angle=phase_angle
            )
            opacity = np.zeros_like(path[arm])
            opacity[inside[arm]] = 1.0 - np.exp(-tau_map / mu_eff)
            low = np.full(path[arm].shape, np.inf)
            high = np.full(path[arm].shape, -np.inf)
            low[inside[arm]] = -reach - offset
            high[inside[arm]] = reach - offset
            arms.append((low, high, emission, opacity))
        (low_n, high_n, emit_n, opaque_n), (low_f, high_f, emit_f, opaque_f) = arms
        share_n = _cell_share(low_n, high_n, across=cell_across, along=cell_along)
        share_f = _cell_share(low_f, high_f, across=cell_across, along=cell_along)
        both = _cell_share(
            np.maximum(low_n, low_f),
            np.minimum(high_n, high_f),
            across=cell_across,
            along=cell_along,
        )
        # Where a ray's cell meets both arms, the light passes the near arm and then the far
        # one.  Where it meets one, the light passes that arm alone.
        only_n, only_f = share_n - both, share_f - both
        ray_emission = (
            only_n * emit_n + only_f * emit_f + both * (emit_n + (1.0 - opaque_n) * emit_f)
        )
        ray_transmission = (
            1.0
            - only_n * opaque_n
            - only_f * opaque_f
            - both * (1.0 - (1.0 - opaque_n) * (1.0 - opaque_f))
        )
        hit = (batch_rows[painted], batch_cols[painted])
        intensity[hit] = ray_emission.mean(axis=1)[painted]
        transmission[hit] = ray_transmission.mean(axis=1)[painted]
        mask[hit] = True
        # A ray's front-most material lies at its distance from the camera.  The depth
        # toward the observer is the camera's distance from the ring center less that.
        first = np.where(inside[0], front[0], front[1])
        reach_toward = np.where(any_arm, camera_focal - first, 0.0)
        toward_observer[hit] = reach_toward.sum(axis=1)[painted] / any_arm.sum(axis=1)[painted]
    if not bool(mask.any()):
        return None
    return RibbonMaps(
        intensity=intensity,
        transmission=transmission,
        mask=mask,
        toward_observer=toward_observer,
    )


def _band_emission(
    feature: RingFeatureEntry,
    tau_map: NDArrayFloatType,
    mu_eff: NDArrayFloatType,
    *,
    mu0: float,
    inclination: float,
    phase_angle: float,
) -> NDArrayFloatType:
    """The emission of the ribbon's lit face, from its depth and viewing cosine.

    Parameters:
        feature: The ringlet.
        tau_map: The normal optical depth of the slab that each line of sight crosses.
        mu_eff: The viewing cosine of that slab.
        mu0: ``|sin B_sun|``.
        inclination: The sine of the least elevation of the feature's plane.
        phase_angle: The phase angle in radians.

    Returns:
        The emission of each line of sight.
    """
    albedo = float(declared_value(feature, 'albedo'))
    ap = albedo / 4.0 * feature_phase(feature, phase_angle)
    mu0_eff = max(mu0, inclination)
    emission: NDArrayFloatType = ring_reflection_factor(tau_map, mu_eff, mu0_eff, lit=True) * ap
    # The multiple-scattering table is read at fixed viewing cosines, and each ray takes the
    # value interpolated in the logarithm of its own cosine.  A ray's value then does not
    # depend on the other rays of its batch.
    albedos = np.full_like(mu_eff, albedo)
    tables = np.stack(
        [
            ring_multiple_scattering(tau_map, albedos, float(node), mu0_eff, lit=True)
            for node in _MU_NODES
        ]
    )
    position = np.clip(
        (np.log(np.clip(mu_eff, _MU_NODES[0], 1.0)) - math.log(_MU_NODES[0])) / _MU_LOG_STEP,
        0.0,
        _MU_NODES.size - 1.000001,
    )
    below = np.floor(position).astype(int)
    along = position - below
    ray = np.arange(mu_eff.size)
    emission += (1.0 - along) * tables[below, ray] + along * tables[below + 1, ray]
    return emission


def feature_ribbon(
    feature: RingFeatureEntry,
    *,
    height_km: float,
    inclination: float,
    shape: tuple[int, int],
    ring_system: RingSystem,
    center_v: float,
    center_u: float,
    projection: RingProjection,
    mu0: float,
    phase_angle: float,
    grid: RenderGrid,
    km_per_pixel: float,
    epoch: float,
    time: float,
) -> RibbonMaps | None:
    """Draw one ringlet's ribbon where the line of sight crosses it near edge-on.

    Parameters:
        feature: The ringlet.
        height_km: The ribbon's height, from :func:`ribbon_height_km`.
        inclination: The sine of the least elevation of the feature's plane. A Sun lower than
            it lights the ribbon as if it stood at it.
        shape: The render grid's shape.
        ring_system: The scene's ring system.
        center_v: The ring system's center v on the render grid.
        center_u: The ring system's center u on the render grid.
        projection: The view on the render grid, with the true opening angle.
        mu0: ``|sin B_sun|``.
        phase_angle: The phase angle in radians.
        grid: The render grid.
        km_per_pixel: The ring system's scale, in km per ring-plane pixel.
        epoch: The ring epoch in TDB seconds.
        time: The scene time in TDB seconds.

    Returns:
        The ribbon's maps, or None when it covers zero pixels.
    """
    sin_b = max(abs(math.sin(math.radians(projection.opening_deg_obs))), _MIN_SIN_B)
    node = math.radians(projection.node_deg)
    item = place_feature(
        feature,
        grid=grid,
        km_per_pixel=km_per_pixel,
        height_to_radius=0.0,
        height_per_radius=0.0,
        margin=0.0,
    )
    tau = float(item.layout.tau)
    if tau <= 0.0:
        # A ribbon of zero optical depth is transparent and dark, so it covers no pixel.
        return None
    height_px = grid.to_render(height_km / km_per_pixel)
    if projection.perspective:
        return _perspective_ribbon(
            feature,
            item,
            height_px=height_px,
            inclination=inclination,
            shape=shape,
            center_v=center_v,
            center_u=center_u,
            projection=projection,
            mu0=mu0,
            phase_angle=phase_angle,
            epoch=epoch,
            time=time,
        )
    outer_edge = item.hi
    # The rows the ribbon reaches: the arms' farthest rows and the window about them.
    row_reach = sin_b * outer_edge + 0.5 * height_px + 1.0
    size_v, size_u = shape
    p = np.arange(size_u, dtype=np.float64) + PIXEL_CENTER_TO_CORNER_PX - center_u
    q = -(np.arange(size_v, dtype=np.float64) + PIXEL_CENTER_TO_CORNER_PX - center_v)
    rows = -p[np.newaxis, :] * math.sin(node) + q[:, np.newaxis] * math.cos(node)
    near = np.nonzero(np.abs(rows) <= row_reach)
    if near[0].size == 0:
        return None
    center = rows[near]
    along = p[near[1]] * math.cos(node) + q[near[0]] * math.sin(node)
    half_window = 0.5 * height_px
    # The arm at positive y lies at positive rows when the observer is north of the ring
    # plane and at negative rows when it is south.  Each arm keeps its own chord.
    north = 0 if projection.opening_deg_obs >= 0.0 else 1

    cos_b = math.cos(math.radians(projection.opening_deg_obs))
    # The arm at positive rows lies at y of this sign.  A point's depth toward the observer
    # is ``-y * cos(B)`` (see ring_los_depth).
    y_sign_of_positive_rows = 1.0 if north == 0 else -1.0

    def chord_maps(
        along: NDArrayFloatType, center: NDArrayFloatType, half_pixel: float
    ) -> tuple[NDArrayFloatType, NDArrayFloatType, NDArrayFloatType]:
        """The window's overlap with the arms, the rows reached, and the front-most depth."""
        arm_low: list[NDArrayFloatType] = []
        arm_high: list[NDArrayFloatType] = []
        for sign in (1.0, -1.0):
            radius: NDArrayFloatType = np.full_like(along, 0.5 * (item.lo + item.hi))
            for _ in range(_LONGITUDE_PASSES + 1):
                cosine = np.clip(along / np.maximum(radius, 1.0e-12), -1.0, 1.0)
                lam = np.arccos(cosine)
                if sign < 0.0:
                    lam = 2.0 * math.pi - lam
                bounds = feature_boundaries(
                    item.orbit,
                    item.outer_orbit,
                    lam,
                    epoch=epoch,
                    time=time,
                    structure=item.structure,
                )
                assert bounds.outer is not None
                inner_radius, outer_radius = bounds.inner, bounds.outer
                radius = inner_radius
            far = np.sqrt(np.maximum(outer_radius**2 - along**2, 0.0))
            near_edge = np.sqrt(np.maximum(inner_radius**2 - along**2, 0.0))
            arm_low.append(sin_b * near_edge)
            arm_high.append(sin_b * far)
        a, b = arm_low[north], arm_high[north]
        c, d = arm_low[1 - north], arm_high[1 - north]
        # The overlap of the window with each arm, summed over the pixel's rows: one arm
        # spans rows [a, b] and the other spans [-d, -c].
        area_positive = _overlap_integral(b, center, half_window, half_pixel)
        area_positive -= _overlap_integral(a, center, half_window, half_pixel)
        area_negative = _overlap_integral(-c, center, half_window, half_pixel)
        area_negative -= _overlap_integral(-d, center, half_window, half_pixel)
        area = area_positive + area_negative
        # Each arm's material lies at the middle of its chord.  The pixel's front-most
        # material is the nearer of the arms that its window reaches.
        toward_positive = -y_sign_of_positive_rows * 0.5 * (a + b) / sin_b * cos_b
        toward_negative = y_sign_of_positive_rows * 0.5 * (c + d) / sin_b * cos_b
        # Arms that reach less than a thousandth of a row from the line coincide in the
        # image, so the near arm is in every row that has either.
        coincide = np.maximum(b, d) < _COINCIDENT_ROWS
        both = ((area_positive > 0.0) & (area_negative > 0.0)) | (coincide & (area > 0.0))
        toward = np.where(
            both,
            np.maximum(toward_positive, toward_negative),
            np.where(area_positive > 0.0, toward_positive, toward_negative),
        )
        # The rows of the pixel that the band reaches: each arm's rows widened by the window.
        pos_low, pos_high = a - half_window, b + half_window
        neg_low, neg_high = -d - half_window, -c + half_window
        # An arm without a chord at this position, where the line is beyond the ring's end
        # or inside its inner edge, reaches zero rows.  Only its window would be counted.
        pos_has = b > a
        neg_has = d > c
        covered = np.where(pos_has, _span_in_pixel(pos_low, pos_high, center, half_pixel), 0.0)
        covered += np.where(neg_has, _span_in_pixel(neg_low, neg_high, center, half_pixel), 0.0)
        covered -= np.where(
            pos_has & neg_has,
            _span_in_pixel(
                np.maximum(pos_low, neg_low), np.minimum(pos_high, neg_high), center, half_pixel
            ),
            0.0,
        )
        # A slice of a turned pixel holds the pixel's chord across the line there.  Near the
        # middle of the pixel that chord is longer than one pixel.
        return area, np.minimum(covered, 2.0 * half_pixel), toward

    def footprint(
        along: NDArrayFloatType,
        center: NDArrayFloatType,
        pieces: list[tuple[float, float, float, float]],
    ) -> tuple[NDArrayFloatType, NDArrayFloatType, NDArrayFloatType]:
        """The maps over the pixel's square, summed over its slices along the line."""
        if len(pieces) == 1:
            return chord_maps(along, center, pieces[0][2])
        area = np.zeros_like(along)
        covered = np.zeros_like(along)
        weight = np.zeros_like(along)
        weighted = np.zeros_like(along)
        # The slices tile the pixel's square.  Their widths times their chords give its area,
        # which the sums are scaled to so that a pixel the ribbon fills is covered by one.
        square = sum(2.0 * half * slice_width for _o, _m, half, slice_width in pieces)
        for offset, mid, half, slice_width in pieces:
            piece_area, piece_covered, piece_toward = chord_maps(along + offset, center + mid, half)
            area += slice_width * piece_area
            covered += slice_width * piece_covered
            share = slice_width * np.maximum(piece_area, 0.0)
            weight += share
            weighted += share * piece_toward
        toward = np.where(weight > 0.0, weighted / np.where(weight > 0.0, weight, 1.0), 0.0)
        return area / square, covered / square, toward

    # A pixel is a unit square in the image.  When the line of nodes is turned, the square's
    # extent across the line depends on where along it the chord is taken.  Every pixel is
    # then cut into slices across the line.  Along a line of nodes parallel to a pixel side,
    # the square is the same at every position.  Only the pixels at an end of the ribbon are cut.
    whole = [(0.0, 0.0, 0.5, 1.0)]
    if abs(math.sin(node) * math.cos(node)) > _PARALLEL_EPS:
        area, covered, toward = footprint(along, center, _pixel_slices(node))
    else:
        area, covered, toward = footprint(along, center, whole)
        # A pixel straddles an end of the ribbon when the line has a chord at some of the
        # positions across the pixel but not at all.  Its chord is the mean over them.
        reached = [(covered > 0.0) & (area > 0.0)]
        for edge in (-0.5, 0.5):
            edge_area, edge_covered, _toward = chord_maps(along + edge, center, 0.5)
            reached.append((edge_covered > 0.0) & (edge_area > 0.0))
        straddle = np.logical_or.reduce(reached) & ~np.logical_and.reduce(reached)
        if bool(np.any(straddle)):
            cut = footprint(along[straddle], center[straddle], _pixel_slices(0.0))
            area[straddle], covered[straddle], toward[straddle] = cut
    painted = (covered > 0.0) & (area > 0.0)
    if not bool(np.any(painted)):
        return None
    share = covered[painted]
    mean_overlap = area[painted] / share
    # The line of sight's optical depth in the band is (tau / sin B) * overlap / height.
    # That is the slab of normal depth tau seen at the viewing cosine sin B * height / overlap.
    # A chord shorter than the height is the slab seen face-on with the depth tau * L / H,
    # as in the perspective ribbon.
    mu_eff = np.minimum(sin_b * height_px / mean_overlap, 1.0)
    tau_map = tau * np.minimum(mean_overlap / (sin_b * height_px), 1.0)
    emission = _band_emission(
        feature, tau_map, mu_eff, mu0=mu0, inclination=inclination, phase_angle=phase_angle
    )
    band_transmission = np.exp(-tau_map / mu_eff)
    intensity = np.zeros(shape, dtype=np.float64)
    transmission = np.ones(shape, dtype=np.float64)
    mask = np.zeros(shape, dtype=np.bool_)
    rows_hit = near[0][painted]
    cols_hit = near[1][painted]
    intensity[rows_hit, cols_hit] = share * emission
    transmission[rows_hit, cols_hit] = 1.0 - share * (1.0 - band_transmission)
    mask[rows_hit, cols_hit] = True
    toward_observer = np.zeros(shape, dtype=np.float64)
    toward_observer[rows_hit, cols_hit] = toward[painted]
    return RibbonMaps(
        intensity=intensity,
        transmission=transmission,
        mask=mask,
        toward_observer=toward_observer,
    )
