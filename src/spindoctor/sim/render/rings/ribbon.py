"""The vertical extent of a ring feature, drawn as a filled band near edge-on.

A ringlet with a vertical extent (``thickness_km``) is a ribbon of that height ``H`` and the
ringlet's radial width. Seen at a small opening angle ``B``, the line of sight crosses the
ribbon's material horizontally, through a chord of the annulus. The material fills the band of
image rows that the ribbon spans. A ring of zero height draws two arms, each a fraction
``sin B * w`` thick. The ribbon draws a band ``H`` thick. An optically thick ribbon therefore
has the equivalent photometric thickness ``Z = H * A / 4 * P``. Poulet et al. (2000, Icarus 145,
147-165, Eqs. 10 to 13) derive the same ``Z`` for the F ring.

The ribbon's material has the normal optical depth ``tau`` over its height ``H``. A line of
sight that runs a length ``L`` through the annulus meets ``tau * L / H``. Every ribbon is drawn
from the lines of sight through a grid of points over each pixel, in the orthographic view and
in the perspective view alike. A line of sight meets up to two arms of an annulus, the one
that it enters first and the one beyond the hole. Each arm has its own length and height.

A line of sight stands for a square cell of the pixel. The cell's lines of sight differ in
height across the ribbon by a trapezoid-shaped spread that the image axes set. The share of
the cell whose lines meet the slab is the cell's mass over the heights at which a line meets
it. All ribbons of a scene are drawn together. The cell's heights are cut at every boundary of
every arm. The light of each piece passes the arms that hold it in the order of their depth.
Two ribbons that overlap in the image therefore count their shared coverage once.

The band's photometry is the single-scattering closed form of
:func:`~spindoctor.sim.render.rings.photometry.ring_reflection_factor` for the lit face, at the
viewing cosine ``H / L`` of a slab with that depth along the line of sight, with the
multiple-scattering term added. Light that enters a volume of dust from either side reaches the
same material. The ribbon takes the lit form whatever the sign of the Sun's elevation.

The band is drawn from the feature's drawn orbit, taken at the longitude of each point of the
line of sight, and from its constant optical depth. The planet's shadow and the light of the
planet are not drawn on it. A ringlet with an arc, clumps, or azimuthal structure, and a
ringlet that a gap crosses, is drawn as a plane.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, cast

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
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType, NDArrayIntType

__all__ = [
    'RibbonMaps',
    'RibbonSpec',
    'feature_ribbons',
    'ribbon_height_km',
    'ribbon_heights',
    'ribbons_clear_of_gaps',
]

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
# A ribbon's rays per pixel along each image axis.
_SUBSAMPLES = 4
# The candidate pixels that the fine pass takes at a time.  Each
# carries _SUBSAMPLES squared rays.  A batch holds about a quarter million rays.
_FINE_BATCH = 16384
# The pixels that the coarse test takes at a time.
_COARSE_CHUNK = 262144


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


@dataclass(frozen=True)
class RibbonSpec:
    """One ringlet that is drawn as a ribbon.

    Parameters:
        feature: The ringlet.
        height_km: The ribbon's height, from :func:`ribbon_height_km`.
        inclination: The sine of the least elevation of the feature's plane. A Sun lower than
            it lights the ribbon as if it stood at it.
    """

    feature: RingFeatureEntry
    height_km: float
    inclination: float


@dataclass(frozen=True)
class _Slab:
    """A ribbon as placed on the render grid.

    Parameters:
        feature: The ringlet.
        item: The ringlet as placed.
        height_px: The ribbon's height in render-grid pixels.
        inclination: The sine of the least elevation of the feature's plane.
        half_height: Half the height of the slab that its lines of sight are traced through.
            It reaches every line that any point of a pixel's cell can bring to the ribbon.
        bounds_at: The ringlet's inner and outer radii at each longitude.
    """

    feature: RingFeatureEntry
    item: PlacedFeature
    height_px: float
    inclination: float
    half_height: float
    bounds_at: Callable[[NDArrayFloatType], tuple[NDArrayFloatType, NDArrayFloatType]]


@dataclass(frozen=True)
class _Cell:
    """The spread of heights over a line of sight's cell.

    A cell is a square of the sampling spacing on the image.  Its lines differ in height
    across the ribbon by the sum of two uniform spreads, one from each image axis.  In an
    orthographic view the height is the line's height at the ring center's depth.  In a
    perspective view it is the slope of the line's height against its depth.

    Parameters:
        across: The extent of the spread from one image axis.
        along: The extent of the spread from the other.
    """

    across: float
    along: float


def _cell_of(projection: RingProjection) -> _Cell:
    """The spread of heights over a cell of the sampling spacing, in the view."""
    zero = np.zeros(1)
    one = np.ones(1)
    base, shift_u, shift_v = (
        ring_sight_rays(dv, du, projection=projection)
        for dv, du in ((zero, zero), (zero, one), (one, zero))
    )
    pick = 1 if projection.perspective else 0
    spacing = 1.0 / _SUBSAMPLES
    return _Cell(
        across=spacing * abs(float(shift_u[pick][2][0] - base[pick][2][0])),
        along=spacing * abs(float(shift_v[pick][2][0] - base[pick][2][0])),
    )


def _sight_rays(
    dv: NDArrayFloatType, du: NDArrayFloatType, *, projection: RingProjection, back: float
) -> tuple[Sequence[NDArrayFloatType], Sequence[NDArrayFloatType]]:
    """The lines of sight of some pixels, each starting ``back`` before the ring center's depth.

    An orthographic line starts at the ring center's depth. Its near arm lies before that
    start.  Moving the start back by the ring's reach puts every arm at a positive parameter.
    A perspective line starts at the camera and is not moved.
    """
    origin, direction = ring_sight_rays(dv, du, projection=projection)
    if back > 0.0:
        origin = cast(Any, tuple(o - back * d for o, d in zip(origin, direction, strict=True)))
    return origin, direction


def _place_slab(
    spec: RibbonSpec,
    *,
    cell: _Cell,
    projection: RingProjection,
    grid: RenderGrid,
    km_per_pixel: float,
    epoch: float,
    time: float,
) -> _Slab | None:
    """Place a ribbon on the render grid, or None when its optical depth is zero."""
    item = place_feature(
        spec.feature,
        grid=grid,
        km_per_pixel=km_per_pixel,
        height_to_radius=0.0,
        height_per_radius=0.0,
        margin=0.0,
    )
    if float(item.layout.tau) <= 0.0:
        # A ribbon of zero optical depth is transparent and dark, so it covers no pixel.
        return None
    height_px = grid.to_render(spec.height_km / km_per_pixel)
    # A line is traced through a slab wide enough for any point of its cell to reach the
    # ribbon.  In perspective the cell's spread grows with the depth, to the farthest depth of
    # the ring plane.
    depth = 1.0
    if projection.perspective:
        assert projection.distance is not None
        depth = float(projection.distance) + item.hi + height_px
    half_height = 0.5 * height_px + 0.5 * (cell.across + cell.along) * depth

    def bounds_at(lam: NDArrayFloatType) -> tuple[NDArrayFloatType, NDArrayFloatType]:
        """The ringlet's inner and outer radii at each longitude."""
        bounds = feature_boundaries(
            item.orbit, item.outer_orbit, lam, epoch=epoch, time=time, structure=item.structure
        )
        assert bounds.outer is not None
        return bounds.inner, bounds.outer

    return _Slab(
        feature=spec.feature,
        item=item,
        height_px=height_px,
        inclination=spec.inclination,
        half_height=half_height,
        bounds_at=bounds_at,
    )


def _fixed_radius(radius: float) -> Callable[[NDArrayFloatType], NDArrayFloatType]:
    """A boundary that has the same radius at every longitude."""

    def at(lam: NDArrayFloatType) -> NDArrayFloatType:
        """The radius at each longitude."""
        return np.full_like(lam, radius)

    return at


def _candidate_pixels(
    slabs: Sequence[_Slab],
    *,
    shape: tuple[int, int],
    v_centers: NDArrayFloatType,
    u_centers: NDArrayFloatType,
    projection: RingProjection,
    sub_v: NDArrayFloatType,
    sub_u: NDArrayFloatType,
    back: float,
) -> tuple[NDArrayIntType, NDArrayIntType]:
    """The pixels that any line of sight of any ribbon can cross, as rows and columns.

    Every line of a pixel is traced through the ribbon's slab and its widest annulus.  An
    orthographic view first drops the pixels whose lines pass too far from the slab to
    cross it at any depth the annulus reaches.
    """
    rows_all, cols_all = np.indices(shape).reshape(2, -1)
    if not projection.perspective:
        (_ox, _oy, origin_z), (_dx, _dy, direction_z) = ring_sight_rays(
            v_centers[rows_all], u_centers[cols_all], projection=projection
        )
        reach = max(s.item.hi * abs(float(direction_z[0])) + s.half_height for s in slabs)
        near = np.abs(origin_z) <= reach + 1.0
        rows_all, cols_all = rows_all[near], cols_all[near]
    found = np.zeros(rows_all.size, dtype=np.bool_)
    for first in range(0, rows_all.size, _COARSE_CHUNK):
        chunk = slice(first, first + _COARSE_CHUNK)
        for probe_v, probe_u in zip(sub_v, sub_u, strict=True):
            origin, direction = _sight_rays(
                v_centers[rows_all[chunk]] + probe_v,
                u_centers[cols_all[chunk]] + probe_u,
                projection=projection,
                back=back,
            )
            for slab in slabs:
                path, _front = _annulus_path(
                    origin,
                    direction,
                    half_height=slab.half_height,
                    inner_at=_fixed_radius(slab.item.lo),
                    outer_at=_fixed_radius(slab.item.hi),
                    inner_range=(slab.item.lo, slab.item.lo),
                    outer_range=(slab.item.hi, slab.item.hi),
                )
                found[chunk] |= (path > 0.0).any(axis=0)
    return rows_all[found], cols_all[found]


def _slab_arms(
    slab: _Slab,
    origin: Sequence[NDArrayFloatType],
    direction: Sequence[NDArrayFloatType],
    *,
    perspective: bool,
    mu0: float,
    phase_angle: float,
) -> list[tuple[NDArrayFloatType, ...]]:
    """The two arms of a ribbon along each line of sight.

    Parameters:
        slab: The ribbon.
        origin: The lines' origins in the ring frame.
        direction: The lines' directions.
        perspective: Whether the view is a perspective one.
        mu0: ``|sin B_sun|``.
        phase_angle: The phase angle in radians.

    Returns:
        For each arm, near then far, ``(low, high, emission, opacity, front, inside)``.  The
        heights ``low`` to ``high`` are those of the line's cell, in the units of
        :class:`_Cell`, at which the line meets the slab inside the arm.  The emission and the
        opacity are the arm's for a line that meets the slab.  The front is the line's
        distance to the arm.  The arm is not met where ``inside`` is False.
    """
    item = slab.item
    path, front = _annulus_path(
        origin,
        direction,
        half_height=slab.half_height,
        inner_at=lambda lam: slab.bounds_at(lam)[0],
        outer_at=lambda lam: slab.bounds_at(lam)[1],
        inner_range=(item.lo, item.hi),
        outer_range=(item.lo, item.hi),
    )
    ray_length = np.sqrt(sum(component**2 for component in direction))
    tau = float(item.layout.tau)
    height = slab.height_px
    half = 0.5 * height
    arms: list[tuple[NDArrayFloatType, ...]] = []
    for arm in range(2):
        inside = path[arm] > 0.0
        # The line meets the slab at some depth t of the arm's span when its height there is
        # within H / 2 of the plane.  The set of cell heights that do is an interval, since
        # the line's height is linear in the cell's height and in the depth.
        t_near = front[arm] / ray_length
        t_far = t_near + path[arm] / ray_length
        if perspective:
            near_t, far_t = np.maximum(t_near, 1.0e-12), np.maximum(t_far, 1.0e-12)
            low = np.minimum((-half - origin[2]) / near_t, (-half - origin[2]) / far_t)
            high = np.maximum((half - origin[2]) / near_t, (half - origin[2]) / far_t)
            low, high = low - direction[2], high - direction[2]
            # The heights at which a line meets the slab at depth t fill H / t.  The lines'
            # paths inside the slab add up to H * ln(t_far / t_near).
            area = height * np.log(far_t / near_t)
        else:
            drift = np.stack([direction[2] * t_near, direction[2] * t_far])
            low = -half - origin[2] - drift.max(axis=0)
            high = half - origin[2] - drift.min(axis=0)
            # The lines' paths inside the slab add up to the slab's area over the span.
            area = height * (t_far - t_near)
        # A line that meets the slab has the mean path of the lines that do.  A path L through
        # a slab of height H is the slab seen at the viewing cosine H / L with the normal depth
        # tau.  A path shorter than H is a slab seen face-on with the depth tau * L / H.
        physical = np.where(inside, area / np.maximum(high - low, 1.0e-300), 1.0) * ray_length
        physical = np.where(inside, physical, 1.0)
        mu_eff = np.minimum(height / physical, 1.0)
        tau_map = tau * np.minimum(physical / height, 1.0)
        emission = np.zeros(path[arm].shape)
        emission[inside] = _band_emission(
            slab.feature,
            tau_map[inside],
            mu_eff[inside],
            mu0=mu0,
            inclination=slab.inclination,
            phase_angle=phase_angle,
        )
        opacity = np.where(inside, 1.0 - np.exp(-tau_map / mu_eff), 0.0)
        low = np.where(inside, low, 0.0)
        high = np.where(inside, high, 0.0)
        arms.append((low, high, emission, opacity, np.where(inside, front[arm], np.inf), inside))
    return arms


def _compose_arms(
    arms: Sequence[tuple[NDArrayFloatType, ...]], cell: _Cell
) -> tuple[NDArrayFloatType, NDArrayFloatType]:
    """The emission and the transmission of each ray, over its cell and the arms it meets.

    The cell's heights are cut at every boundary of every arm.  Within a piece the same arms
    are met.  The light of the piece passes them from the nearest to the farthest.  The
    ray's emission and transmission are the means of the pieces over the cell's mass.

    Parameters:
        arms: The arms of every ribbon, each as :func:`_slab_arms` returns it.
        cell: The spread of heights over a cell.

    Returns:
        The emission and the transmission, each with one entry per ray.
    """
    low = np.stack([arm[0] for arm in arms], axis=-1)
    high = np.stack([arm[1] for arm in arms], axis=-1)
    emission = np.stack([arm[2] for arm in arms], axis=-1)
    opacity = np.stack([arm[3] for arm in arms], axis=-1)
    front = np.stack([arm[4] for arm in arms], axis=-1)
    shape = low.shape[:-1]
    order = np.argsort(front, axis=-1)
    low, high, emission, opacity = (
        np.take_along_axis(values, order, axis=-1) for values in (low, high, emission, opacity)
    )
    points = np.sort(np.concatenate([low, high], axis=-1), axis=-1)
    distribution = _cell_cdf(points, cell.across, cell.along)
    mass = np.diff(distribution, axis=-1)
    # The cell outside every arm lets the light of the scene behind pass.
    transmission = 1.0 - (distribution[..., -1] - distribution[..., 0])
    light = np.zeros(shape)
    for piece in range(points.shape[-1] - 1):
        start, stop = points[..., piece, np.newaxis], points[..., piece + 1, np.newaxis]
        met = (low <= start) & (high >= stop) & (stop > start)
        through = np.ones(shape)
        glow = np.zeros(shape)
        for arm in range(low.shape[-1]):
            on = met[..., arm]
            glow += np.where(on, through * emission[..., arm], 0.0)
            through = through * np.where(on, 1.0 - opacity[..., arm], 1.0)
        light += mass[..., piece] * glow
        transmission = transmission + mass[..., piece] * through
    return light, transmission


def feature_ribbons(
    specs: Sequence[RibbonSpec],
    *,
    shape: tuple[int, int],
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
    """Draw ringlets as ribbons from each pixel's own lines of sight, together.

    A pixel's rays are those through a grid of points over the pixel.  Each ray stands for
    a cell.  The ray's emission and transmission are those of its cell over the arms of
    every ribbon that it meets (see :func:`_compose_arms`).  The pixel's emission and
    transmission are the means over its rays.  A coarse test over the whole grid keeps the
    work on the pixels that any of those rays can cross when a ribbon has its widest bounds.

    Parameters:
        specs: The ringlets, with their heights.
        shape: The render grid's shape.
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
        The ribbons' maps, or None when they cover zero pixels.
    """
    cell = _cell_of(projection)
    slabs = [
        slab
        for spec in specs
        if (
            slab := _place_slab(
                spec,
                cell=cell,
                projection=projection,
                grid=grid,
                km_per_pixel=km_per_pixel,
                epoch=epoch,
                time=time,
            )
        )
        is not None
    ]
    if not slabs:
        return None
    size_v, size_u = shape
    v_centers = np.arange(size_v, dtype=np.float64) + PIXEL_CENTER_TO_CORNER_PX - center_v
    u_centers = np.arange(size_u, dtype=np.float64) + PIXEL_CENTER_TO_CORNER_PX - center_u
    steps = (np.arange(_SUBSAMPLES) + 0.5) / _SUBSAMPLES - 0.5
    sub_v = np.repeat(steps, _SUBSAMPLES)
    sub_u = np.tile(steps, _SUBSAMPLES)
    # An orthographic line starts at the ring center's depth.  It is moved back by the reach
    # of the widest ribbon and a pixel.
    back = 0.0 if projection.perspective else max(slab.item.hi for slab in slabs) + 1.0
    rows_hit, cols_hit = _candidate_pixels(
        slabs,
        shape=shape,
        v_centers=v_centers,
        u_centers=u_centers,
        projection=projection,
        sub_v=sub_v,
        sub_u=sub_u,
        back=back,
    )
    if rows_hit.size == 0:
        return None
    intensity = np.zeros(shape, dtype=np.float64)
    transmission = np.ones(shape, dtype=np.float64)
    mask = np.zeros(shape, dtype=np.bool_)
    toward_observer = np.zeros(shape, dtype=np.float64)
    camera = back
    if projection.perspective:
        assert projection.distance is not None
        camera = float(projection.distance)
    for first in range(0, rows_hit.size, _FINE_BATCH):
        batch = slice(first, first + _FINE_BATCH)
        batch_rows, batch_cols = rows_hit[batch], cols_hit[batch]
        dv = v_centers[batch_rows][:, np.newaxis] + sub_v[np.newaxis, :]
        du = u_centers[batch_cols][:, np.newaxis] + sub_u[np.newaxis, :]
        origin, direction = _sight_rays(dv, du, projection=projection, back=back)
        arms = [
            arm
            for slab in slabs
            for arm in _slab_arms(
                slab,
                origin,
                direction,
                perspective=projection.perspective,
                mu0=mu0,
                phase_angle=phase_angle,
            )
        ]
        met = np.stack([arm[5] for arm in arms]).any(axis=0)
        painted = met.any(axis=1)
        if not bool(np.any(painted)):
            continue
        ray_emission, ray_transmission = _compose_arms(arms, cell)
        hit = (batch_rows[painted], batch_cols[painted])
        intensity[hit] = ray_emission.mean(axis=1)[painted]
        transmission[hit] = ray_transmission.mean(axis=1)[painted]
        mask[hit] = True
        # A ray's front-most material lies at its distance from the camera.  The depth
        # toward the observer is the camera's distance from the ring center less that.
        first_met = np.stack([arm[4] for arm in arms]).min(axis=0)
        reach = np.where(met, camera - first_met, 0.0)
        toward_observer[hit] = reach.sum(axis=1)[painted] / met.sum(axis=1)[painted]
    if not bool(mask.any()):
        return None
    return RibbonMaps(
        intensity=intensity,
        transmission=transmission,
        mask=mask,
        toward_observer=toward_observer,
    )
