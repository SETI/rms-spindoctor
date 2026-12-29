"""Physical ring frames for the campaign scene generators.

The agreement, calibration, and realism generators draw ring scenes.  Each scene circles
Saturn at a range, with ring features at catalog radii.  The generator draws a scale in km
per pixel.  The scale sets the range from the frame's plate scale.  This module holds
what the three generators share:

- :func:`edge_scale_limit_km_per_px`, the scale below which the production ring model draws
  per-edge features, read from the navigator configuration.
- :func:`feature_min_width_px`, the narrowest ringlet the production ring model keeps.
- :func:`catalog_ringlets`, the undated catalog ringlets that have two edges, with their
  widths.
- :func:`catalog_ringlet`, one such ringlet as a scene feature in km.
- :func:`ring_center_under`, the image position of the ring center that puts a ring-plane
  point at a chosen image position, in the perspective view of the frame's range.
- :func:`frame_rad_per_px`, the angle a pixel spans.
- :func:`pin_ring_epoch`, the call that sets a ring scene's time and Sun distance to the
  catalog epoch's.
- :func:`add_saturn`, the call that gives a scene its planet and range.
- :func:`anchor_edges_resolved`, the geometric check that the production ring model emits an
  edge of a scene's anchor ringlet, which a generator makes before it accepts a draw.  It
  traces circles at the catalog radii, so a frame whose edges the catalog's eccentricity and
  modes move across the model's rules can pass it and give the model no edge.
- :func:`anchor_crosses_frame`, the check that a scene's anchor ringlet lies within the radii
  the frame shows.
- :func:`planet_covers_point` and :func:`ring_clearance_px`, the checks of a frame's
  geometry in the perspective view that renders the scene.

A generator draws physical quantities only: a scale, an opening angle, a node, a
ring-plane longitude, and the catalog ringlets in frame.  A pixel-valued draw, such as the
amplitude of an edge wave, is a draw over the size of an effect at the frame's scale.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from pdslogger import NullLogger

from spindoctor.config import DEFAULT_CONFIG
from spindoctor.nav_model.ring_polyline import (
    _is_straight_line,
    _polyline_from_edge_mask,
    _radial_extent_px,
)
from spindoctor.nav_model.rings.ring_feature import RingFeature
from spindoctor.nav_model.rings.ring_filter import RingFeatureFilter
from spindoctor.schema import parse
from spindoctor.sim.instruments.navigator_link import resolve_extfov_margin, scene_camera_block
from spindoctor.sim.instruments.resolvers import has_surface_scale, resolve_frame_rad_per_px
from spindoctor.sim.scene.idealized_ring_orbit import RingFeatureOrbit
from spindoctor.sim.scene.ring_catalog import catalog_ring_features
from spindoctor.sim.shared.body_view import BodyView, camera_inside_ellipsoid, view_sight
from spindoctor.sim.shared.ellipsoid import EllipsoidGeometry
from spindoctor.sim.shared.ring import compute_orbit_radii, ring_orbit
from spindoctor.sim.shared.ring_projection import (
    RingProjection,
    ring_plane_from_sky,
    ring_radial_scale,
    ring_sky_from_plane,
)
from spindoctor.support.constants import PIXEL_CENTER_TO_CORNER_PX
from spindoctor.support.time import utc_to_et
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType

__all__ = [
    'PLANET',
    'PLANET_NORMAL_ALBEDO',
    'RING_EPOCH_SUN_DISTANCE_AU',
    'RingletEntry',
    'add_saturn',
    'anchor_crosses_frame',
    'anchor_edges_resolved',
    'catalog_ringlet',
    'catalog_ringlets',
    'edge_scale_limit_km_per_px',
    'feature_min_width_px',
    'frame_rad_per_px',
    'pin_ring_epoch',
    'planet_covers_point',
    'ring_center_under',
    'ring_clearance_px',
    'ring_epoch',
]

#: The planet every ring frame circles.
PLANET = 'SATURN'

#: Saturn's distance from the Sun at the ring catalog's epoch, in AU, as SPICE gives it.  The
#: committed ring scenes state the same value.
RING_EPOCH_SUN_DISTANCE_AU = 9.2741

#: The planet's own normal albedo.  Saturn's measured photometry covers no phase below 3.6
#: degrees, and a ring frame with the Sun behind the observer lies at a phase near zero.
PLANET_NORMAL_ALBEDO = 0.5

# Iterations of the fixed-point solve in :func:`ring_center_under`.  Each pass cuts the
# error by about the ring's distance over the range.  That ratio is under 0.5 for a frame at
# 1 km/px of a ring 120,000 km from Saturn, and 24 passes leave under 0.001 px.
_CENTER_ITERATIONS = 24

# The points along an edge that :func:`_edge_is_drawn` traces through the frame.
_EDGE_SAMPLES = 4000

# The samples along each side of the grid that :func:`anchor_edges_resolved` evaluates.
_CHECK_GRID = 64

# The filter's debug messages go nowhere.
_FILTER_LOGGER = NullLogger()


@dataclass(frozen=True)
class RingletEntry:
    """An undated catalog ringlet that has two edges.

    Parameters:
        key: The catalog key.
        inner_km: The inner edge's semimajor axis, in km.
        outer_km: The outer edge's semimajor axis, in km.
    """

    key: str
    inner_km: float
    outer_km: float

    @property
    def width_km(self) -> float:
        """The ringlet's width, in km."""
        return self.outer_km - self.inner_km

    @property
    def mid_km(self) -> float:
        """The radius of the ringlet's middle, in km."""
        return 0.5 * (self.inner_km + self.outer_km)


def edge_scale_limit_km_per_px() -> float:
    """The scale at or above which the production ring model stops drawing edges.

    Returns:
        The Saturn threshold of ``navigation.feature_emission.ring_annulus``, in km per pixel.
    """
    threshold = DEFAULT_CONFIG.navigation.feature_emission.ring_annulus.planets[
        PLANET
    ].kmpp_threshold
    assert threshold is not None  # the packaged table states it for Saturn
    return float(threshold)


def feature_min_width_px() -> float:
    """The narrowest two-edge ringlet, in pixels, that the production ring model keeps.

    Returns:
        The Saturn ``min_feature_pixels`` of the ring catalog.  The model's feature filter
        drops a two-edge ringlet narrower than this many times the finest radial resolution
        along its edges, whether it then draws the rings as edges or as an annulus.
    """
    return float(DEFAULT_CONFIG.sky.rings.ring_features[PLANET].min_feature_pixels)


def catalog_ringlets() -> list[RingletEntry]:
    """The undated ringlets of the Saturn catalog that have two edges.

    Returns:
        The ringlets in order of radius.
    """
    ringlets = []
    for key, entry in DEFAULT_CONFIG.sky.rings.ring_features[PLANET].features.items():
        if entry.feature_type != 'RINGLET' or len(entry.base_radii) != 2:
            continue
        if entry.dates_et != (None, None):
            continue
        ringlets.append(RingletEntry(key, entry.base_radii[0], entry.base_radii[1]))
    return sorted(ringlets, key=lambda ringlet: ringlet.mid_km)


def ring_epoch() -> float:
    """The epoch of the Saturn ring catalog, in TDB seconds.

    Returns:
        The catalog epoch.  A scene takes it as both its ``ring_epoch`` and its ``time``, so
        every edge stays at its catalog longitude.
    """
    return utc_to_et(DEFAULT_CONFIG.sky.rings.ring_features[PLANET].epoch)


def pin_ring_epoch(scene: dict[str, Any]) -> None:
    """Set a ring scene's time to the catalog epoch and state its Sun distance.

    Without ``sun.distance_au`` the renderer takes Saturn's distance from the loaded SPICE
    kernels, or a table mean when it has none, so the radiometry would depend on the
    environment.  A camera whose surface scale ignores the Sun distance refuses the key, and
    its scene leaves it out.  Call this after the scene's ``sun`` is set.

    Parameters:
        scene: The scene mapping.  The function writes ``time``, ``ring_epoch``, and
            ``sun.distance_au`` where the camera's surface scale follows the Sun distance.
    """
    scene['time'] = scene['ring_epoch'] = ring_epoch()
    model = scene.get('detector', {}).get('detector_model')
    if has_surface_scale(scene['instrument'], detector_model=model):
        scene.setdefault('sun', {})['distance_au'] = RING_EPOCH_SUN_DISTANCE_AU


def frame_rad_per_px(scene: Mapping[str, Any]) -> float:
    """The angle one pixel of a scene's frame spans.

    Parameters:
        scene: The scene mapping with an ``instrument`` and optionally a ``detector``
            with a ``binning`` and a ``sky_pixel_scale_arcsec``.

    Returns:
        The angle, in radians.
    """
    detector = scene.get('detector', {})
    return resolve_frame_rad_per_px(
        scene['instrument'], detector.get('binning', 1), detector.get('sky_pixel_scale_arcsec')
    )


def catalog_ringlet(ringlet: RingletEntry, *, tau: float, navigable: bool) -> dict[str, Any]:
    """One catalog ringlet as a scene feature in km.

    Parameters:
        ringlet: The catalog ringlet.
        tau: The ringlet's optical depth, a value that the catalog leaves to the scene author.
        navigable: Whether the navigator is told about the ringlet.

    Returns:
        The feature mapping, with the catalog's orbit and uncertainty of each edge.
    """
    found = catalog_ring_features(
        PLANET,
        time=0.0,
        ringlet_tau=tau,
        gap_tau=tau,
        edge_tau=tau,
        navigable=navigable,
        radii_km=(ringlet.inner_km, ringlet.outer_km),
    )
    for feature in found.features:
        if feature['name'] == ringlet.key.upper():
            return dict(feature)
    raise KeyError(f'the catalog result lacks the feature {ringlet.key!r}')


def planet_covers_point(
    point_vu: tuple[float, float],
    center_vu: tuple[float, float],
    *,
    frame_center_vu: tuple[float, float],
    rad_per_px: float,
    km_per_px: float,
    opening_deg_obs: float,
    node_deg: float,
    margin_px: float = 0.0,
) -> bool:
    """Whether Saturn's disc covers a pixel, as the renderer's pinhole camera sees it.

    The planet is the body-shape table's Saturn, an ellipsoid about the ring center with its
    pole on the ring pole, as :func:`add_saturn` draws it.  The renderer draws it in
    perspective, so the test sends the point's line of sight through the same ellipsoid with
    the renderer's own sight (:func:`~spindoctor.sim.shared.body_view.view_sight`).  Each
    semi-axis grows by ``margin_px``.  The test reads only the pixel's line of sight, so it
    holds for a ring point on either side of the ring plane: a near-side point lies in front
    of the disc, and the disc enters the frame all the same.  The point's image position is
    the one found by the perspective solve of :func:`ring_center_under`.

    Parameters:
        point_vu: The image position ``(v, u)`` of the pixel, such as a ring-plane point or
            the frame center.
        center_vu: The image position ``(v, u)`` of the ring center and the planet.
        frame_center_vu: The image position of the optical axis.
        rad_per_px: The angle one pixel spans, in radians.
        km_per_px: The ring-plane scale at the planet, in km per pixel.
        opening_deg_obs: The observer's ring opening angle, in degrees.
        node_deg: The image position angle of the line of nodes, in degrees.
        margin_px: How far past the planet's limb a point must lie to count as clear.

    Returns:
        True when the point's line of sight meets the planet grown by the margin.
    """
    radii_km = DEFAULT_CONFIG.sky.bodies.shape[PLANET].radii_km
    assert radii_km is not None  # the packaged table states it for Saturn
    equatorial, _, polar = radii_km
    opening = math.radians(opening_deg_obs)
    rotation = math.radians((180.0 - node_deg) % 360.0)
    geometry = EllipsoidGeometry(
        polar / km_per_px + margin_px,
        equatorial / km_per_px + margin_px,
        equatorial / km_per_px + margin_px,
        math.cos(opening),
        math.sin(opening),
    )
    view = BodyView(
        1.0 / rad_per_px, center_vu[0] - frame_center_vu[0], center_vu[1] - frame_center_vu[1]
    )
    if camera_inside_ellipsoid(view, geometry):
        return True
    *_, limb_dist_sq = view_sight(
        np.array([point_vu[0] - center_vu[0]]),
        np.array([point_vu[1] - center_vu[1]]),
        view=view,
        geometry=geometry,
        cos_rz=math.cos(rotation),
        sin_rz=math.sin(rotation),
    )
    return bool(limb_dist_sq[0, 0] < 1.0)


def ring_center_under(
    point_vu: tuple[float, float],
    frame_center_vu: tuple[float, float],
    *,
    radius_km: float,
    lon_deg: float,
    km_per_px: float,
    rad_per_px: float,
    opening_deg_obs: float,
    node_deg: float,
) -> tuple[float, float]:
    """The ring center's image position that puts a ring-plane point at a chosen pixel.

    The frame is a pinhole view whose range is ``km_per_px / rad_per_px``, with the optical
    axis through the frame center.  The view depends on where the ring center falls.  The
    solve starts from the orthographic view and repeats with the center it found.

    Parameters:
        point_vu: The image position ``(v, u)`` the ring-plane point lands on.
        frame_center_vu: The image position of the optical axis.
        radius_km: The point's ring-plane radius, in km.
        lon_deg: The point's ring-plane longitude from the ascending node, in degrees.
        km_per_px: The ring-plane scale at the ring center.
        rad_per_px: The angle one pixel spans, in radians.
        opening_deg_obs: The observer's ring opening angle, in degrees.
        node_deg: The image position angle of the line of nodes, in degrees.

    Returns:
        The ring center's image position ``(v, u)``.
    """
    radius_px = np.asarray(radius_km / km_per_px)
    lam = np.asarray(math.radians(lon_deg))
    view = RingProjection(opening_deg_obs, node_deg)
    center = (point_vu[0], point_vu[1])
    for _ in range(_CENTER_ITERATIONS):
        dv, du = ring_sky_from_plane(radius_px, lam, projection=view)
        center = (point_vu[0] - float(dv), point_vu[1] - float(du))
        view = RingProjection(
            opening_deg_obs,
            node_deg,
            distance=1.0 / rad_per_px,
            axis_dv=center[0] - frame_center_vu[0],
            axis_du=center[1] - frame_center_vu[1],
        )
    return center


def ring_clearance_px(
    from_vu: tuple[float, float],
    center_vu: tuple[float, float],
    *,
    frame_center_vu: tuple[float, float],
    ringlets: Sequence[Mapping[str, Any]],
    km_per_px: float,
    rad_per_px: float,
    opening_deg_obs: float,
    node_deg: float,
) -> float:
    """How far a pixel lies from the nearest drawn edge of some ringlets, in the renderer's view.

    The frame is the pinhole view of :func:`ring_center_under`, with the optical axis
    through the frame center and the ring center at ``center_vu``.  Each edge is traced as
    the renderer draws it at the catalog epoch, and :func:`pin_ring_epoch` sets the scene's
    time to that epoch.  The edge has the catalog's ellipse and radial modes.  An inclination
    mode lifts the edge out of the ring plane.  Its height shifts the edge to a larger or
    smaller radius in this view, as it does in the renderer.  Each edge is sampled every
    hundredth of a degree of longitude, about a pixel at the scales of a ring frame.

    Parameters:
        from_vu: The image position ``(v, u)`` the distance is measured from.
        center_vu: The ring center's image position ``(v, u)``.
        frame_center_vu: The image position of the optical axis.
        ringlets: Scene ringlets from :func:`catalog_ringlet`, each with an ``orbit`` block
            for its inner edge and an ``outer_orbit`` block for its outer edge, in km.
        km_per_px: The ring-plane scale at the ring center.
        rad_per_px: The angle one pixel spans, in radians.
        opening_deg_obs: The observer's ring opening angle, in degrees.
        node_deg: The image position angle of the line of nodes, in degrees.

    Returns:
        The distance from ``from_vu`` to the nearest edge sample, in pixels.  A sample whose
        image position is not finite is skipped.
    """
    view = RingProjection(
        opening_deg_obs,
        node_deg,
        distance=1.0 / rad_per_px,
        axis_dv=center_vu[0] - frame_center_vu[0],
        axis_du=center_vu[1] - frame_center_vu[1],
    )
    epoch = ring_epoch()
    lam = np.radians(np.arange(0.0, 360.0, 0.01))
    nearest = math.inf
    for ringlet in ringlets:
        for block in (ringlet['orbit'], ringlet['outer_orbit']):
            orbit = ring_orbit(
                parse(RingFeatureOrbit, block, source='ring_clearance_px'), km_per_pixel=km_per_px
            )
            if orbit.inclination_modes:
                height_to_radius, height_per_radius = view.height_shift()
                orbit = replace(
                    orbit, height_to_radius=height_to_radius, height_per_radius=height_per_radius
                )
            radius_px = compute_orbit_radii(lam, orbit, epoch=epoch, time=epoch)
            dv, du = ring_sky_from_plane(radius_px, lam, projection=view)
            gap = np.hypot(center_vu[0] + dv - from_vu[0], center_vu[1] + du - from_vu[1])
            gap = gap[np.isfinite(gap)]
            if gap.size:
                nearest = min(nearest, float(gap.min()))
    return nearest


def _border_atop(values: NDArrayFloatType, value: float) -> NDArrayBoolType:
    """The pixels of an array nearest the transition across a value.

    This is the array form of the border the production ring model reads for each edge: of
    each neighboring pair of pixels that straddle ``value``, the one closer to it.

    Parameters:
        values: The array, with NaN where the pixel is off the ring plane.
        value: The value that defines the border.

    Returns:
        A boolean array of the shape of ``values``, True on the border.
    """
    with np.errstate(invalid='ignore'):
        sign = np.sign(values - value)
        distance = np.abs(values - value)
    border = distance == 0.0
    for axis in range(values.ndim):
        low = [slice(None)] * values.ndim
        high = [slice(None)] * values.ndim
        low[axis], high[axis] = slice(None, -1), slice(1, None)
        low_t, high_t = tuple(low), tuple(high)
        with np.errstate(invalid='ignore'):
            straddle = sign[low_t] == -sign[high_t]
            border[low_t] |= straddle & (distance[low_t] <= distance[high_t])
            border[high_t] |= straddle & (distance[high_t] <= distance[low_t])
    return np.asarray(border, dtype=bool)


def _edge_is_drawn(
    radius_px: float,
    lam_near: NDArrayFloatType,
    *,
    view: RingProjection,
    center_vu: tuple[float, float],
    field_vu: tuple[tuple[float, float], tuple[float, float]],
    max_radial_px: float,
) -> bool:
    """Whether the ring model draws one edge as an edge, not as part of an annulus.

    The model draws an edge when its polyline in the extended field is straight, or spans
    more than ``max_radial_px`` along the mean outward normal.  The model builds that
    polyline from the edge's border pixels.  This function traces the ring-plane circle
    through the view, over the longitudes in frame, to find the pixels the edge crosses.  It
    then takes the border pixels of the ring radius there and applies the model's own polyline
    functions to them.

    Parameters:
        radius_px: The edge's ring-plane radius, in pixels at the ring center.
        lam_near: The longitudes, in radians, of grid samples near the edge.
        view: The renderer's view.
        center_vu: The ring center's image position ``(v, u)``.
        field_vu: The extended field's ``((v_min, v_max), (u_min, u_max))``.
        max_radial_px: The configured radial extent at or below which a curved edge joins the
            annulus.

    Returns:
        True when the edge is straight or spans more than ``max_radial_px``.
    """
    if lam_near.size == 0:
        return False
    first = float(lam_near[0])
    offset = (lam_near - first + math.pi) % (2.0 * math.pi) - math.pi
    pad = 0.05 * float(offset.max() - offset.min()) + 1e-4
    lam = first + np.linspace(float(offset.min()) - pad, float(offset.max()) + pad, _EDGE_SAMPLES)
    dv, du = ring_sky_from_plane(np.asarray(radius_px), lam, projection=view)
    pixels = np.stack([np.floor(center_vu[0] + dv), np.floor(center_vu[1] + du)], axis=1)
    inside = np.isfinite(pixels).all(axis=1)
    for axis, (low, high) in enumerate(field_vu):
        with np.errstate(invalid='ignore'):
            inside &= (pixels[:, axis] >= low) & (pixels[:, axis] < high)
    pixels = pixels[inside]
    if pixels.shape[0] < 3:
        return True
    # The window is the trace's bounding box plus three pixels on each side, clipped to the
    # field.  The border and the polyline functions read only the pixels beside each pixel, so
    # a window that ends inside the field gives the border the full field would.
    origin = np.array([field_vu[0][0], field_vu[1][0]], dtype=np.float64)
    shape = np.array([field_vu[0][1], field_vu[1][1]], dtype=np.float64) - origin
    first_px = np.maximum(pixels.min(axis=0) - origin - 3.0, 0.0).astype(int)
    last_px = np.minimum(pixels.max(axis=0) - origin + 4.0, shape).astype(int)
    window_v, window_u = np.meshgrid(
        np.arange(first_px[0], last_px[0]) + PIXEL_CENTER_TO_CORNER_PX + origin[0] - center_vu[0],
        np.arange(first_px[1], last_px[1]) + PIXEL_CENTER_TO_CORNER_PX + origin[1] - center_vu[1],
        indexing='ij',
    )
    ring_radius = ring_plane_from_sky(window_v, window_u, projection=view)[0]
    vertices, normals = _polyline_from_edge_mask(_border_atop(ring_radius, radius_px), ring_radius)
    return _is_straight_line(vertices) or _radial_extent_px(vertices, normals) > max_radial_px


def _anchor_ringlet(key: str) -> RingletEntry:
    """The undated two-edge catalog ringlet of a key, in either case.

    Parameters:
        key: The catalog key.

    Returns:
        The ringlet.

    Raises:
        KeyError: If ``key`` is not an undated catalog ringlet with two edges.
    """
    ringlet = next(
        (entry for entry in catalog_ringlets() if entry.key.upper() == key.upper()), None
    )
    if ringlet is None:
        raise KeyError(f'{key!r} is not an undated catalog ringlet with two edges')
    return ringlet


def _ring_view(
    scene: dict[str, Any],
) -> tuple[dict[str, Any], float, float, float, RingProjection]:
    """The ring geometry, frame size, ring-plane scale, and renderer view of a scene.

    Parameters:
        scene: A complete scene mapping with a ring system that sets its planet and range.

    Returns:
        The ring system's geometry mapping, the frame's v and u sizes, the ring-plane scale
        at the ring center in km per pixel, and the renderer's view.
    """
    ring_system = scene['ring_system']
    geometry = ring_system['geometry']
    size_v, size_u = float(scene['size_v']), float(scene['size_u'])
    rad_per_px = frame_rad_per_px(scene)
    view = RingProjection(
        geometry['opening_deg_obs'],
        geometry['node_deg'],
        distance=1.0 / rad_per_px,
        axis_dv=geometry['center_v'] - size_v / 2.0,
        axis_du=geometry['center_u'] - size_u / 2.0,
    )
    return geometry, size_v, size_u, ring_system['range_km'] * rad_per_px, view


def _sample_ring(
    view: RingProjection,
    geometry: dict[str, Any],
    km_per_px: float,
    v_range: tuple[float, float],
    u_range: tuple[float, float],
) -> tuple[NDArrayFloatType, NDArrayFloatType, NDArrayFloatType]:
    """The ring radius in km, radial resolution in km per pixel, and longitude on a grid.

    Parameters:
        view: The renderer's view.
        geometry: The ring system's geometry mapping.
        km_per_px: The ring-plane scale at the ring center.
        v_range: The grid's image v range.
        u_range: The grid's image u range.

    Returns:
        The three arrays over the grid points where the radius and resolution are finite.
    """
    vs, us = np.meshgrid(
        np.linspace(*v_range, _CHECK_GRID), np.linspace(*u_range, _CHECK_GRID), indexing='ij'
    )
    r, lam, x, y = ring_plane_from_sky(
        vs - geometry['center_v'], us - geometry['center_u'], projection=view
    )
    scale = ring_radial_scale(r, x, y, projection=view)
    finite = np.isfinite(r) & np.isfinite(scale)
    return r[finite] * km_per_px, scale[finite] * km_per_px, lam[finite]


def anchor_crosses_frame(scene: dict[str, Any], key: str) -> bool:
    """Whether both edges of a scene's anchor ringlet lie within the radii the frame shows.

    The check reads the renderer's ring projection on a coarse grid over the frame, apart
    from the check that the model emits an edge of the ringlet.  A scene whose rings miss the
    detector fails it.

    Parameters:
        scene: A complete scene mapping with a ring system that sets its planet and range.
        key: The catalog key of the anchor ringlet, in either case.

    Returns:
        True when the frame's ring radii span both edges of the ringlet.

    Raises:
        KeyError: If ``key`` is not an undated catalog ringlet with two edges.
    """
    ringlet = _anchor_ringlet(key)
    geometry, size_v, size_u, km_per_px, view = _ring_view(scene)
    frame_radius, _, _ = _sample_ring(view, geometry, km_per_px, (0.0, size_v), (0.0, size_u))
    if frame_radius.size == 0:
        return False
    low, high = float(frame_radius.min()), float(frame_radius.max())
    return low <= ringlet.inner_km and ringlet.outer_km <= high


def anchor_edges_resolved(scene: dict[str, Any], key: str) -> bool:
    """Whether the production ring model emits an edge of a scene's anchor ringlet, by geometry.

    The check traces each edge as a circle at its catalog radius.  The model's orbits carry
    the catalog's eccentricity and modes, so a frame that passes can give the model no
    edge (calibration seed 320 is one); the calibration run records what the model emitted.

    The check reads the renderer's own ring projection, the pinhole view of
    :func:`ring_center_under`, on a coarse grid.  The model routes the whole ring system to
    an annulus when the mean finite radial resolution over the extended field reaches the
    configured Saturn threshold, and its feature filter drops a two-edge ringlet narrower
    than ``min_feature_pixels`` times the finest radial resolution along the ringlet's edges.
    The grid spans the frame plus the camera's extended-field margin.  The ringlet passes
    when:

    - the mean finite radial resolution on the grid is below the threshold;
    - the production :class:`~spindoctor.nav_model.rings.ring_filter.RingFeatureFilter` keeps
      it, given the finest resolution on the grid within a grid step of each edge's radius;
    - both of its edges cross the frame (see :func:`anchor_crosses_frame`).

    Parameters:
        scene: A complete scene mapping with a ring system that sets its planet and range.
        key: The catalog key of the anchor ringlet, in either case.

    Returns:
        True when the model emits an edge of the ringlet.

    Raises:
        KeyError: If ``key`` is not an undated catalog ringlet with two edges.
    """
    ringlet = _anchor_ringlet(key)
    geometry, size_v, size_u, km_per_px, view = _ring_view(scene)
    margin_v, margin_u = resolve_extfov_margin(
        scene_camera_block(DEFAULT_CONFIG, scene).extfov_margin_vu,
        DEFAULT_CONFIG.camera_block('sim').extfov_margin_vu,
        int(size_v),
    )

    def sample(
        v_range: tuple[float, float], u_range: tuple[float, float]
    ) -> tuple[NDArrayFloatType, NDArrayFloatType, NDArrayFloatType]:
        """The ring radius in km, radial resolution in km per pixel, and longitude on a grid."""
        return _sample_ring(view, geometry, km_per_px, v_range, u_range)

    radius, resolution, longitude = sample(
        (-margin_v, size_v + margin_v), (-margin_u, size_u + margin_u)
    )
    if radius.size == 0:
        return False
    emission = DEFAULT_CONFIG.navigation.feature_emission.ring_annulus.for_planet(PLANET)
    if float(np.mean(resolution)) >= emission.kmpp_threshold:
        return False
    step_px = max(
        (size_v + 2.0 * margin_v) / (_CHECK_GRID - 1), (size_u + 2.0 * margin_u) / (_CHECK_GRID - 1)
    )

    def min_res_at_radius(a: float) -> float | None:
        """The finest resolution within one grid step of the circle of radius ``a``."""
        near = np.abs(radius - a) <= resolution * step_px
        return float(resolution[near].min()) if near.any() else None

    catalog = DEFAULT_CONFIG.sky.rings.ring_features[PLANET]
    feature_filter = RingFeatureFilter(
        obs_time_et=ring_epoch(),
        min_radius=float(radius.min()),
        max_radius=float(radius.max()),
        min_res_at_radius=min_res_at_radius,
        fade_width_pix=catalog.fade_width_pix,
        min_allowed_fade_width_pix=catalog.min_allowed_fade_width_pix,
        min_feature_pixels=catalog.min_feature_pixels,
        logger=_FILTER_LOGGER,
    )
    if not feature_filter.filter(
        [RingFeature.from_entry(ringlet.key, catalog.features[ringlet.key])]
    ):
        return False
    if not anchor_crosses_frame(scene, key):
        return False
    center_vu = (geometry['center_v'], geometry['center_u'])
    field_vu = ((-margin_v, size_v + margin_v), (-margin_u, size_u + margin_u))
    return any(
        _edge_is_drawn(
            edge_km / km_per_px,
            longitude[np.abs(radius - edge_km) <= resolution * step_px],
            view=view,
            center_vu=center_vu,
            field_vu=field_vu,
            max_radial_px=emission.max_radial_px,
        )
        for edge_km in (ringlet.inner_km, ringlet.outer_km)
    )


def add_saturn(
    scene: dict[str, Any],
    center_vu: tuple[float, float],
    *,
    km_per_px: float,
    opening_deg_obs: float,
    node_deg: float,
) -> float:
    """Give a scene's ring system its planet and range.

    Saturn is the ellipsoid of the body-shape table at the ring center, with its pole on the
    ring pole.  The range is the one at which a pixel spans ``km_per_px`` at the planet.
    The function appends the planet to ``bodies`` and writes ``planet`` and ``range_km`` into
    ``ring_system``.

    Parameters:
        scene: The scene mapping with an ``instrument``, a ``ring_system``, and
            optionally a ``detector`` with a ``binning`` and a ``sky_pixel_scale_arcsec``.
        center_vu: The ring center's image position ``(v, u)``.
        km_per_px: The scale at the planet, in km per pixel.
        opening_deg_obs: The observer's ring opening angle, in degrees.
        node_deg: The image position angle of the line of nodes, in degrees.

    Returns:
        The range, in km.
    """
    range_km = km_per_px / frame_rad_per_px(scene)
    radii_km = DEFAULT_CONFIG.sky.bodies.shape[PLANET].radii_km
    assert radii_km is not None  # the packaged table states it for Saturn
    equatorial, _, polar = radii_km
    scene['bodies'] = [
        *scene.get('bodies', []),
        {
            'name': PLANET,
            'center_v': center_vu[0],
            'center_u': center_vu[1],
            'semi_a_km': polar,
            'semi_b_km': equatorial,
            'semi_c_km': equatorial,
            'sub_observer_lat_deg': opening_deg_obs,
            'rotation_z': (180.0 - node_deg) % 360.0,
            'range_km': range_km,
            'normal_albedo': PLANET_NORMAL_ALBEDO,
        },
    ]
    scene['ring_system']['planet'] = PLANET
    scene['ring_system']['range_km'] = range_km
    scene['ring_system']['geometry'].update(center_v=center_vu[0], center_u=center_vu[1])
    return range_km
