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
annulus's two arms, which lie at ``+/- sin B * sqrt(r**2 - x**2)``. The overlap of the window
with an arm gives the chord. The pixel is a band of that depth over the rows that the window
reaches. The band's photometry is the single-scattering closed form of
:func:`~spindoctor.sim.render.rings.photometry.ring_reflection_factor` for the lit face, at the
viewing cosine ``H / L`` of a slab with that depth along the line of sight. Light that enters a
volume of dust from either side reaches the same material. The ribbon takes the lit form
whatever the sign of the Sun's elevation.

The band is drawn from the feature's drawn orbit, taken at the longitude of each arm, and from
its constant optical depth. Arcs, clumps, azimuthal structure, the planet's shadow, and the
light of the planet are not drawn on it. A perspective view draws no ribbon.
"""

import math
from dataclasses import dataclass

import numpy as np

from spindoctor.sim.render.rings.footprint import RingPhotometry, feature_phase
from spindoctor.sim.render.rings.photometry import (
    ring_multiple_scattering,
    ring_reflection_factor,
)
from spindoctor.sim.render.rings.placement import place_feature
from spindoctor.sim.render.rings.profiles import feature_boundaries
from spindoctor.sim.render.stages import RenderGrid
from spindoctor.sim.scene.declare import declared_value
from spindoctor.sim.scene.truth_ring import RingFeatureEntry, RingSystem
from spindoctor.sim.shared.ring_projection import RingProjection
from spindoctor.support.constants import PIXEL_CENTER_TO_CORNER_PX
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType

__all__ = [
    'RibbonMaps',
    'feature_ribbon',
    'ribbon_height_km',
    'ribbon_heights',
]

# The smallest sine of the opening angle that the ribbon's image rows are scaled by.  The two
# arms of a plane seen exactly edge-on coincide at the line, which this value reproduces.
_MIN_SIN_B = 1.0e-9
# The longitude iterations that place each arm.  The arm's radius depends on its longitude and
# the longitude on its radius.  The orbit's radius varies by far less than itself, so two
# passes settle it.
_LONGITUDE_PASSES = 2


@dataclass(frozen=True)
class RibbonMaps:
    """The maps of one feature's ribbon on the render grid.

    Parameters:
        intensity: The emitted brightness of each pixel.
        transmission: The share of the light behind that passes each pixel.
        mask: The pixels that the ribbon covers.
    """

    intensity: NDArrayFloatType
    transmission: NDArrayFloatType
    mask: NDArrayBoolType


def ribbon_height_km(feature: RingFeatureEntry, ring_system: RingSystem) -> float:
    """The vertical extent of a feature that is drawn as a ribbon, in km.

    Only a ringlet is drawn as a ribbon.  Its height is its own ``thickness_km``, or the ring
    system's when it sets none.

    Parameters:
        feature: The ring feature.
        ring_system: The scene's ring system.

    Returns:
        The height, or 0 for a feature that is not drawn as a ribbon.
    """
    if feature.kind != 'ringlet':
        return 0.0
    if feature.thickness_km is None:
        return float(ring_system.thickness_km or 0.0)
    return float(feature.thickness_km)


def ribbon_heights(
    ring_system: RingSystem, inclinations: tuple[float, ...], *, perspective: bool
) -> dict[int, float]:
    """The features that are ribbons, with their heights in km.

    A ringlet that has a height is a ribbon while the far arm of the largest ring lies within
    one height of the ring plane, ``sin(B) * R <= H``.  That is twice the inclination that
    the height gives the plane.  A perspective view draws no ribbon.

    Parameters:
        ring_system: The scene's ring system.
        inclinations: The inclination of each feature's plane.
        perspective: Whether the view is a perspective one.

    Returns:
        The height of each ribbon, by the feature's position in the system's list.
    """
    if perspective:
        return {}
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


def _overlap_integral(
    t: NDArrayFloatType, center: NDArrayFloatType, half_window: float, half_pixel: float
) -> NDArrayFloatType:
    """The integral, up to ``t``, of the overlap of a moving window with a pixel's rows.

    The window, of half height ``half_window``, is centered on ``t``.  The pixel covers
    ``center +/- half_pixel``.  The overlap's length is a trapezoid in ``t``, which is a sum of
    four ramps, so its integral is a sum of four half squares.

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


def _span_in_pixel(
    low: NDArrayFloatType, high: NDArrayFloatType, center: NDArrayFloatType, half_pixel: float
) -> NDArrayFloatType:
    """The length of the interval ``[low, high]`` that lies within the pixel's rows."""
    span: NDArrayFloatType = np.maximum(
        np.minimum(high, center + half_pixel) - np.maximum(low, center - half_pixel), 0.0
    )
    return span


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
        inclination: The sine of the least elevation of the feature's plane, which gives the
            Sun's elevation when it is lower, as for the plane drawn at that elevation.
        shape: The render grid's shape.
        ring_system: The scene's ring system.
        center_v: The ring system's center v on the render grid.
        center_u: The ring system's center u on the render grid.
        projection: The orthographic view on the render grid, with the true opening angle.
        mu0: ``|sin B_sun|``.
        phase_angle: The phase angle in radians.
        grid: The render grid.
        km_per_pixel: The ring system's scale, in km per ring-plane pixel.
        epoch: The ring epoch in TDB seconds.
        time: The scene time in TDB seconds.

    Returns:
        The ribbon's maps, or None when it covers no pixel.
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
    tau = float(feature.tau)
    height_px = grid.to_render(height_km / km_per_pixel)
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
    inner_radius: NDArrayFloatType
    outer_radius: NDArrayFloatType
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
                item.orbit, item.outer_orbit, lam, epoch=epoch, time=time, structure=item.structure
            )
            assert bounds.outer is not None
            inner_radius, outer_radius = bounds.inner, bounds.outer
            radius = inner_radius
        far = np.sqrt(np.maximum(outer_radius**2 - along**2, 0.0))
        near_edge = np.sqrt(np.maximum(inner_radius**2 - along**2, 0.0))
        arm_low.append(sin_b * near_edge)
        arm_high.append(sin_b * far)
    half_window = 0.5 * height_px
    half_pixel = 0.5
    a, b = arm_low[0], arm_high[0]
    # The overlap of the window with each arm, summed over the pixel's rows: the positive arm
    # spans rows [a, b] and the negative arm spans [-b, -a].
    area = _overlap_integral(b, center, half_window, half_pixel)
    area -= _overlap_integral(a, center, half_window, half_pixel)
    area += _overlap_integral(-a, center, half_window, half_pixel)
    area -= _overlap_integral(-b, center, half_window, half_pixel)
    # The rows of the pixel that the band reaches: each arm's rows widened by the window.
    pos_low, pos_high = a - half_window, b + half_window
    neg_low, neg_high = -b - half_window, -a + half_window
    covered = _span_in_pixel(pos_low, pos_high, center, half_pixel)
    covered += _span_in_pixel(neg_low, neg_high, center, half_pixel)
    covered -= _span_in_pixel(
        np.maximum(pos_low, neg_low), np.minimum(pos_high, neg_high), center, half_pixel
    )
    covered = np.minimum(covered, 1.0)
    painted = (covered > 0.0) & (area > 0.0)
    if not bool(np.any(painted)):
        return None
    share = covered[painted]
    mean_overlap = area[painted] / share
    # The line of sight's optical depth in the band is (tau / sin B) * overlap / height, which
    # is the slab of normal depth tau seen at the viewing cosine sin B * height / overlap.
    mu_eff = np.minimum(sin_b * height_px / mean_overlap, 1.0)
    tau_map = np.full_like(mu_eff, tau)
    albedo = float(declared_value(feature, 'albedo'))
    ap = albedo / 4.0 * feature_phase(feature, phase_angle)
    mu0_eff = max(mu0, inclination)
    emission = ring_reflection_factor(tau_map, mu_eff, mu0_eff, lit=True) * ap
    photometry = RingPhotometry(mu=mu_eff, mu0=mu0_eff, lit=True, phase_angle=phase_angle)
    emission += ring_multiple_scattering(
        tau_map, np.full_like(mu_eff, albedo), photometry.multiple_mu, mu0_eff, lit=True
    )
    band_transmission = np.exp(-tau / mu_eff)
    intensity = np.zeros(shape, dtype=np.float64)
    transmission = np.ones(shape, dtype=np.float64)
    mask = np.zeros(shape, dtype=np.bool_)
    rows_hit = near[0][painted]
    cols_hit = near[1][painted]
    intensity[rows_hit, cols_hit] = share * emission
    transmission[rows_hit, cols_hit] = 1.0 - share * (1.0 - band_transmission)
    mask[rows_hit, cols_hit] = True
    return RibbonMaps(intensity=intensity, transmission=transmission, mask=mask)
