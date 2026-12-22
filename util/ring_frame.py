"""Physical ring frames for the campaign scene generators.

The agreement, calibration, and realism generators draw ring scenes.  Each scene circles
Saturn at a range, with ring features at catalog radii.  The generator draws a scale in km
per pixel.  The scale sets the range from the frame's plate scale.  This module holds
what the three generators share:

- :func:`edge_scale_limit_km_per_px`, the scale below which the production ring model draws
  per-edge features, read from the navigator configuration.
- :func:`catalog_ringlets`, the undated catalog ringlets that have two edges, with their
  widths.
- :func:`catalog_ringlet`, one such ringlet as a scene feature in km.
- :func:`ring_center_under`, the image position of the ring center that puts a ring-plane
  point at a chosen image position, in the perspective view of the frame's range.
- :func:`frame_rad_per_px`, the angle a pixel spans.
- :func:`pin_ring_epoch`, the call that sets a ring scene's time and Sun distance to the
  catalog epoch's.
- :func:`add_saturn`, the call that gives a scene its planet and range.
- :func:`ring_edges_emitted`, the ringlets whose edges the production ring model emits for a
  scene, which a generator checks before it accepts a draw.
- :func:`planet_covers_point` and :func:`ring_clearance_px`, the checks of a frame's
  geometry in the perspective view that renders the scene.

A generator draws physical quantities only: a scale, an opening angle, a node, a
ring-plane longitude, and the catalog ringlets in frame.  A pixel-valued draw, such as the
amplitude of an edge wave, is a draw over the size of an effect at the frame's scale.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from spindoctor.config import DEFAULT_CONFIG
from spindoctor.feature.feature_type import NavFeatureType
from spindoctor.nav_model.nav_model import build_models_for_obs
from spindoctor.nav_orchestrator.orchestrator import NavOrchestrator
from spindoctor.obs.obs_inst_sim import ObsSim
from spindoctor.sim.instruments.resolvers import has_surface_scale, resolve_frame_rad_per_px
from spindoctor.sim.scene.ring_catalog import catalog_ring_features
from spindoctor.sim.shared.body_view import BodyView, camera_inside_ellipsoid, view_sight
from spindoctor.sim.shared.ellipsoid import EllipsoidGeometry
from spindoctor.sim.shared.ring_projection import RingProjection, ring_sky_from_plane
from spindoctor.support.time import utc_to_et

__all__ = [
    'PLANET',
    'PLANET_NORMAL_ALBEDO',
    'RING_EPOCH_SUN_DISTANCE_AU',
    'RingletEntry',
    'add_saturn',
    'catalog_ringlet',
    'catalog_ringlets',
    'edge_scale_limit_km_per_px',
    'frame_rad_per_px',
    'pin_ring_epoch',
    'planet_covers_point',
    'ring_center_under',
    'ring_clearance_px',
    'ring_edges_emitted',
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


def frame_rad_per_px(scene: dict[str, Any]) -> float:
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
    radii_km: Sequence[float],
    km_per_px: float,
    rad_per_px: float,
    opening_deg_obs: float,
    node_deg: float,
) -> float:
    """How far a pixel lies from the nearest of some ring circles, in the renderer's view.

    The frame is the pinhole view of :func:`ring_center_under`, with the optical axis
    through the frame center and the ring center at ``center_vu``.  Each circle is sampled
    every hundredth of a degree of longitude, about a pixel at the scales of a ring frame.

    Parameters:
        from_vu: The image position ``(v, u)`` the distance is measured from.
        center_vu: The ring center's image position ``(v, u)``.
        frame_center_vu: The image position of the optical axis.
        radii_km: The ring-plane radii of the circles, in km.
        km_per_px: The ring-plane scale at the ring center.
        rad_per_px: The angle one pixel spans, in radians.
        opening_deg_obs: The observer's ring opening angle, in degrees.
        node_deg: The image position angle of the line of nodes, in degrees.

    Returns:
        The distance from ``from_vu`` to the nearest sample of a circle that projects, in
        pixels.
    """
    view = RingProjection(
        opening_deg_obs,
        node_deg,
        distance=1.0 / rad_per_px,
        axis_dv=center_vu[0] - frame_center_vu[0],
        axis_du=center_vu[1] - frame_center_vu[1],
    )
    lam = np.radians(np.arange(0.0, 360.0, 0.01))
    nearest = math.inf
    for radius_km in radii_km:
        dv, du = ring_sky_from_plane(np.asarray(radius_km / km_per_px), lam, projection=view)
        gap = np.hypot(center_vu[0] + dv - from_vu[0], center_vu[1] + du - from_vu[1])
        gap = gap[np.isfinite(gap)]
        if gap.size:
            nearest = min(nearest, float(gap.min()))
    return nearest


def ring_edges_emitted(scene: dict[str, Any]) -> set[str]:
    """The ringlets whose edges the production ring model emits for a scene.

    The check runs the navigator's own ring model on the rendered scene: its visibility,
    resolvability, and emission gates read the projected radial resolution of the frame, which
    a nominal scale in km per pixel does not give.  A ring system that the model draws as an
    annulus, or drops, emits no edge.

    Parameters:
        scene: A complete scene mapping with a ring system that sets its planet and range.

    Returns:
        The upper-cased names of the ringlets that carry an edge feature.
    """
    obs = ObsSim.from_file('/tmp/ring_edges.yaml', sim_params=scene)
    prep = NavOrchestrator(build_models_for_obs(obs), only_models='rings:*').prepare(
        obs, apply_gate=False
    )
    return {
        feature.feature_id.split(':')[2].upper()
        for feature in prep.features
        if feature.feature_type == NavFeatureType.RING_EDGE
    }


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
            'semi_a_px': polar / km_per_px,
            'semi_b_px': equatorial / km_per_px,
            'semi_c_px': equatorial / km_per_px,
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
