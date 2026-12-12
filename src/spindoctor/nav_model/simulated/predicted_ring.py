"""The navigator's predicted-ring renderer for simulated scenes.

Predicts a ``ring_system`` feature's appearance from its idealized catalog
view (the ``obs.nav_params['ring_system']`` block): the shared projection
geometry, the feature's kind/shape keys, and its catalog orbit -- never the
planted ``orbit_error`` or the photometric truth, which the boundary filter
strips before this code can see them.  Projection and orbit math are shared
with the image-side renderer through :mod:`spindoctor.sim.shared.ring_projection`
and :mod:`spindoctor.sim.shared.ring`, so
a predicted edge lands where the rendered edge would land if the scene
planted no error: the planted pointing offset and the planted orbit error
are the only discrepancies, by construction.

The prediction is geometric, not photometric: a banded feature yields a
solid anti-aliased coverage template (the navigator's opaque-annulus
convention; the tau photometry is truth) plus one border polyline per
catalog edge with outward radial normals for the distance-transform fit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import cast

import numpy as np

from spindoctor.sim.scene.idealized_ring import IdealizedRingFeatureEntry
from spindoctor.sim.shared.ring import (
    RingOrbit,
    compute_antialiasing_shade,
    compute_orbit_radii,
    ring_orbit,
)
from spindoctor.sim.shared.ring_layout import band_outer_orbit, ring_feature_layout
from spindoctor.sim.shared.ring_projection import (
    RingProjection,
    ring_plane_from_sky,
    ring_radial_scale,
)
from spindoctor.support.constants import PIXEL_CENTER_TO_CORNER_PX
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType

__all__ = [
    'RingEdgePredicted',
    'RingFeaturePredicted',
    'create_predicted_ring_feature',
]

# Half-steps of the central differences that measure an edge's sensitivity to
# its orbit elements (semimajor axis and radial amplitude in pixels, pericenter
# longitude in degrees): small next to any declared sigma, large enough that the
# radius difference stays well above float64 rounding.
_ORBIT_STEP_PX = 1e-3
_LONG_PERI_STEP_DEG = 1e-3


@dataclass(frozen=True)
class RingEdgePredicted:
    """One predicted catalog edge of a ring feature.

    Parameters:
        edge_type: 'inner' or 'outer' (the banded kinds), or 'edge' (the
            single-boundary kinds).
        mask: Boolean border mask on the prediction grid (1-pixel polyline).
        vertices_vu: ``(N, 2)`` border-pixel positions.
        normals_vu: ``(N, 2)`` unit normals pointing radially outward in the
            ring plane (the direction of increasing ring radius on the sky).
        orbit_partials_px: ``(N, 3)`` image-plane distance each vertex moves
            along its normal per unit change of the orbit's semimajor axis (px
            per px), radial amplitude ``ae`` (px per px), and mode-1 pericenter
            longitude (px per radian).  Each column is the derivative of the
            exact orbit radius divided by the gradient magnitude of the signed
            distance field at the vertex, which is how far the edge's zero
            level moves along the normal, so on a face-on circular ring it is
            about ``(1, -cos(lam - peri), -ae sin(lam - peri))``, and an
            inclined ring's foreshortening shrinks it.
    """

    edge_type: str
    mask: NDArrayBoolType
    vertices_vu: NDArrayFloatType
    normals_vu: NDArrayFloatType
    orbit_partials_px: NDArrayFloatType


@dataclass(frozen=True)
class RingFeaturePredicted:
    """The navigator's rendered prediction of one ring feature.

    Parameters:
        template: Solid anti-aliased coverage in [0, 1] for the correlation
            path, or None for kinds with no bounded band (edge / ramp /
            wave, and gaps, which reveal rather than emit).
        mask: Pixels the feature's band covers (or its border for the
            single-boundary kinds); the annotation avoid mask.
        edges: The predicted catalog edges.
    """

    template: NDArrayFloatType | None
    mask: NDArrayBoolType
    edges: list[RingEdgePredicted]


def _border_from_signed_distance(diff: NDArrayFloatType) -> NDArrayBoolType:
    """The 1-pixel border where a signed distance field changes sign.

    A pixel joins the border when its sign differs from a 4-neighbor's and
    it is at least as close to the zero crossing (mirroring the historical
    border-atop rasterization, so predicted edges keep their established
    1-pixel sampling).  A NaN pixel, off the ring plane, fails every comparison, so it
    stays off the border and does not put a neighbor on it.

    Parameters:
        diff: Per-pixel signed distance to the edge (any consistent units).

    Returns:
        The border mask.
    """
    sign = np.sign(diff)
    abs_diff = np.abs(diff)
    border: NDArrayBoolType = abs_diff == 0.0
    border[:-1, :] |= (sign[:-1, :] == -sign[1:, :]) & (abs_diff[:-1, :] <= abs_diff[1:, :])
    border[1:, :] |= (sign[1:, :] == -sign[:-1, :]) & (abs_diff[1:, :] <= abs_diff[:-1, :])
    border[:, :-1] |= (sign[:, :-1] == -sign[:, 1:]) & (abs_diff[:, :-1] <= abs_diff[:, 1:])
    border[:, 1:] |= (sign[:, 1:] == -sign[:, :-1]) & (abs_diff[:, 1:] <= abs_diff[:, :-1])
    return border


def _orbit_partials(
    lam: NDArrayFloatType, orbit: RingOrbit, *, epoch: float, time: float
) -> NDArrayFloatType:
    """The derivatives of an orbit's radius with respect to its mode-1 elements.

    Central differences of :func:`compute_orbit_radii` over the semimajor axis,
    the radial amplitude ``ae``, and the pericenter longitude, so they follow the
    exact conic and the full orbit model; the m >= 2 modes and the edge wave keep
    their own amplitudes and longitudes.  The axis and amplitude step shrinks on a
    nearly parabolic orbit so neither side of the difference reaches ``e = 1``.

    Parameters:
        lam: Ring-plane longitudes from the ascending node, in radians.
        orbit: The edge's orbit.
        epoch: Ring epoch in TDB seconds.
        time: Scene time in TDB seconds.

    Returns:
        An ``(N, 3)`` array: the derivatives with respect to ``a`` and ``ae``
        (radial unit per radial unit) and to the pericenter longitude (radial
        unit per radian).
    """
    step = min(_ORBIT_STEP_PX, 0.25 * (orbit.a - orbit.ae))
    peri_step = _LONG_PERI_STEP_DEG
    pairs = (
        (replace(orbit, a=orbit.a + step), replace(orbit, a=orbit.a - step), 2.0 * step),
        (replace(orbit, ae=orbit.ae + step), replace(orbit, ae=orbit.ae - step), 2.0 * step),
        (
            replace(orbit, long_peri=orbit.long_peri + peri_step),
            replace(orbit, long_peri=orbit.long_peri - peri_step),
            2.0 * math.radians(peri_step),
        ),
    )
    columns = [
        (
            compute_orbit_radii(lam, ahead, epoch=epoch, time=time)
            - compute_orbit_radii(lam, behind, epoch=epoch, time=time)
        )
        / span
        for ahead, behind, span in pairs
    ]
    result: NDArrayFloatType = np.stack(columns, axis=1)
    return result


def _plane_gradient(diff: NDArrayFloatType) -> tuple[NDArrayFloatType, NDArrayFloatType]:
    """The gradient of a signed distance field, one-sided beside pixels off the plane.

    The gradient takes central differences inside the grid and one-sided ones at its
    border.  Beside a pixel whose line of sight misses the ring plane, where the field
    is NaN, the central difference is NaN, and the one-sided difference toward the
    other neighbor takes its place.  A pixel whose two neighbors along an axis are both
    off the plane gets 0 along that axis.

    Parameters:
        diff: Per-pixel signed distance field, NaN off the plane.

    Returns:
        The ``v`` and ``u`` components of the gradient.
    """
    grads = [cast(NDArrayFloatType, grad) for grad in np.gradient(diff)]
    off_plane = np.isnan(diff)
    if off_plane.any():
        for axis, grad in enumerate(grads):
            step = np.diff(diff, axis=axis)
            ahead = np.full_like(diff, np.nan)
            behind = np.full_like(diff, np.nan)
            head = tuple(slice(None, -1) if dim == axis else slice(None) for dim in range(2))
            tail = tuple(slice(1, None) if dim == axis else slice(None) for dim in range(2))
            ahead[head] = step
            behind[tail] = step
            one_sided = np.where(np.isnan(ahead), behind, ahead)
            np.copyto(grad, one_sided, where=np.isnan(grad))
            np.copyto(grad, 0.0, where=np.isnan(grad))
    return grads[0], grads[1]


def _edge_from_diff(
    diff: NDArrayFloatType,
    edge_type: str,
    *,
    lam: NDArrayFloatType,
    orbit: RingOrbit,
    epoch: float,
    time: float,
) -> RingEdgePredicted:
    """Build a predicted edge (border mask, vertices, outward normals).

    The normal at each border pixel is the normalized gradient of the
    signed radial distance field: the sky-plane direction of increasing
    ring-plane radius, which is the outward radial direction however the
    projection foreshortens the edge.  A change ``dr`` in the edge radius
    moves the field's zero level by ``dr / |grad|`` along that normal, so the
    same gradient magnitude converts the orbit partials to image pixels.

    Parameters:
        diff: Per-pixel ``r - r_edge(lam)`` signed distance field, NaN at a pixel
            whose line of sight misses the ring plane.
        edge_type: The edge label ('inner' / 'outer' / 'edge').
        lam: Per-pixel ring-plane longitudes, in radians.
        orbit: The edge's orbit, for its sensitivity to its elements at each
            vertex.
        epoch: Ring epoch in TDB seconds.
        time: Scene time in TDB seconds.

    Returns:
        The predicted edge.
    """
    mask = _border_from_signed_distance(diff)
    if not mask.any():
        empty: NDArrayFloatType = np.empty((0, 2), dtype=np.float64)
        return RingEdgePredicted(
            edge_type=edge_type,
            mask=mask,
            vertices_vu=empty,
            normals_vu=empty,
            orbit_partials_px=np.empty((0, 3), dtype=np.float64),
        )
    grad_v, grad_u = _plane_gradient(diff)
    vs, us = np.where(mask)
    vertices_vu = np.stack([vs.astype(np.float64), us.astype(np.float64)], axis=1)
    normals = np.stack([grad_v[vs, us], grad_u[vs, us]], axis=1)
    norms = np.hypot(normals[:, 0], normals[:, 1])
    # A border pixel whose neighbors along both axes are off the plane lacks a resolved
    # outward direction, so it is dropped from the edge.
    resolved = norms > 0.0
    if not resolved.all():
        mask = mask.copy()
        mask[vs[~resolved], us[~resolved]] = False
        vertices_vu = vertices_vu[resolved]
        normals = normals[resolved]
        norms = norms[resolved]
        vs = vs[resolved]
        us = us[resolved]
    normals_vu = normals / norms[:, None]
    partials = _orbit_partials(lam[vs, us], orbit, epoch=epoch, time=time) / norms[:, None]
    return RingEdgePredicted(
        edge_type=edge_type,
        mask=mask,
        vertices_vu=vertices_vu,
        normals_vu=normals_vu,
        orbit_partials_px=partials,
    )


def create_predicted_ring_feature(
    shape: tuple[int, int],
    feature: IdealizedRingFeatureEntry,
    *,
    center_v: float,
    center_u: float,
    projection: RingProjection,
    km_per_pixel: float,
    time: float = 0.0,
    epoch: float = 0.0,
) -> RingFeaturePredicted:
    """Predict one ring_system feature on the given (extfov) grid.

    Parameters:
        shape: The prediction-grid shape (detector resolution).
        feature: The feature, from the navigator view.
        center_v: Projected ring center v on the prediction grid.
        center_u: Projected ring center u on the prediction grid.
        projection: The view, the same one the renderer draws through.
        km_per_pixel: The ring system's scale, in km per ring-plane pixel, which turns
            the feature's lengths given in km into ring-plane pixels.
        time: Scene time in TDB seconds.
        epoch: Ring epoch in TDB seconds.

    Returns:
        The rendered :class:`RingFeaturePredicted`.  Empty (no edges, no
        coverage) for an exactly edge-on geometry, which has no ring-plane map to predict
        from.
    """
    size_v, size_u = shape
    empty_mask: NDArrayBoolType = np.zeros(shape, dtype=np.bool_)
    if math.sin(math.radians(projection.opening_deg_obs)) == 0.0:
        return RingFeaturePredicted(template=None, mask=empty_mask, edges=[])

    layout = ring_feature_layout(feature, scale=1.0, km_per_pixel=km_per_pixel)
    if not layout.edges:
        # A smooth envelope has no boundary to fit, so the navigator predicts nothing
        # of it, however well its catalog knows the envelope.
        return RingFeaturePredicted(template=None, mask=empty_mask, edges=[])

    # The grid starts as array rows and columns and the projection works in
    # the geometry layer's pixel corner coordinates, where the center the
    # caller hands in is stated, so the half pixel goes on here.
    v_coords = np.arange(size_v, dtype=np.float64) + PIXEL_CENTER_TO_CORNER_PX
    u_coords = np.arange(size_u, dtype=np.float64) + PIXEL_CENTER_TO_CORNER_PX
    v_grid, u_grid = np.meshgrid(v_coords, u_coords, indexing='ij')
    r, lam, x, y = ring_plane_from_sky(v_grid - center_v, u_grid - center_u, projection=projection)
    radial_scale = ring_radial_scale(r, x, y, projection=projection)
    # A pixel above a perspective view's horizon sees past the ring plane, and its
    # radius is infinite.  The edge fields hold NaN there, so such a pixel is never on
    # an edge and never enters an edge pixel's gradient.
    off_plane = ~np.isfinite(r)

    def edge_field(r_at_edge: NDArrayFloatType) -> NDArrayFloatType:
        """The signed distance from an edge, NaN off the plane."""
        field = cast(NDArrayFloatType, r - r_at_edge)
        if off_plane.any():
            field = cast(NDArrayFloatType, np.where(off_plane, np.nan, field))
        return field

    # The prediction reads the catalog orbit as it is: the navigator side leaves an
    # inclination mode out of the radii, as the production ring model does.
    orbit = ring_orbit(feature.orbit, km_per_pixel=km_per_pixel)
    r_edge = compute_orbit_radii(lam, orbit, epoch=epoch, time=time)
    widened_orbit = orbit
    r_widened = r_edge
    outer_orbit = band_outer_orbit(
        feature, orbit, layout, km_per_pixel=km_per_pixel, prepare=lambda outer: outer
    )
    if outer_orbit is not None:
        widened_orbit = outer_orbit
        r_widened = compute_orbit_radii(lam, widened_orbit, epoch=epoch, time=time)

    edges = [
        _edge_from_diff(
            edge_field(r_widened if edge.widened else r_edge),
            edge.edge_type,
            lam=lam,
            orbit=widened_orbit if edge.widened else orbit,
            epoch=epoch,
            time=time,
        )
        for edge in layout.edges
    ]
    if layout.profile != 'band':
        # Without a solid band, the template is None and the mask is the union of the
        # masks of the fittable edges.
        mask = cast(NDArrayBoolType, np.logical_or.reduce([edge.mask for edge in edges]))
        return RingFeaturePredicted(template=None, mask=mask, edges=edges)

    inner_shade = compute_antialiasing_shade((r - r_edge) / radial_scale, 1.0)
    outer_shade = compute_antialiasing_shade((r_widened - r) / radial_scale, 1.0)
    coverage = cast(NDArrayFloatType, np.minimum(inner_shade, outer_shade))
    band_mask: NDArrayBoolType = coverage > 0.0
    # A gap reveals the background rather than emitting, so its template is None;
    # its edges are still fittable boundaries.
    template = None if layout.subtracts else coverage
    return RingFeaturePredicted(template=template, mask=band_mask, edges=edges)
