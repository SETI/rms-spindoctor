"""The rings of a simulated twin of a real frame.

A twin of a frame that shows Saturn's rings draws them from three things:

- the ring plane of the real observation (see :func:`ring_plane_geometry`),
- a radial effective optical depth and single-scattering albedo of the main rings, derived
  from the Voyager ISS radial profiles and packaged with the simulator
  (:func:`load_saturn_tau`), and
- the navigator's own ring catalog, whose gaps, ringlets, and edges draw the sharp
  features where production predicts them.

The packaged profile is the effective normal optical depth and the albedo at each radius of
the lit and the dark Voyager profile together, so that the renderer's photometry gives both
measured brightnesses at each profile's own geometry.  A twin scales each region's albedo
profile by one factor, which it measures on the real frame (see
:mod:`spindoctor.sim.twin_ring_brightness`).  The renderer gives a feature one albedo, and
takes the albedo of overlapping features as their mean weighted by optical depth, so a
region's albedo profile is drawn as two sheets of the same radii: one at the region's highest
albedo and one at its lowest, whose optical depths add to the table's and share it in the
proportion that gives the table's albedo at each radius.
``util/ring_profiles/derive_saturn_tau.py`` builds the table from the volume.
"""

from __future__ import annotations

import copy
import functools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np

from spindoctor.config import Config
from spindoctor.obs.sim_real_frame import FlatCamera
from spindoctor.sim.scene.ring_catalog import catalog_ring_features
from spindoctor.support.stable_math import stable_matmul3
from spindoctor.support.types import NDArrayFloatType

__all__ = [
    'PROFILE_RADII_KM',
    'RING_DATA_DIR',
    'SATURN_RING_REGIONS',
    'SATURN_TAU_FILE',
    'RingFeatures',
    'RingPlane',
    'TauProfile',
    'fit_ring_plane',
    'load_saturn_tau',
    'ring_features_for_view',
    'ring_plane_geometry',
    'ring_planet_entry',
    'ring_system_entry',
    'undrawn_rings',
]

#: The directory of the simulator's packaged ring data.
RING_DATA_DIR = Path(__file__).resolve().parent / 'ring_data'

#: The packaged Saturn optical-depth and albedo table.
SATURN_TAU_FILE = RING_DATA_DIR / 'saturn_voyager_tau_4km.csv'

_TABLE_HEADER = 'radius_km,tau,albedo'

# The catalog feature whose orbit the A ring's sheet starts on.
_A_RING_INNER_EDGE = 'A_RING_INNER_EDGE'

# How a catalog feature's neighborhood is read from the table.  The Voyager profile resolves
# 5 km, so the builder reads a feature's levels from samples at least 10 km inside its drawn
# edges, and its excess or deficit from a window 15 km wider than the feature.
_RESOLUTION_KM = 5.0
_WINDOW_MARGIN_KM = 10.0
_SHOULDER_KM = 8.0
_INTERIOR_MARGIN_KM = 2.0 * _RESOLUTION_KM
_EXCESS_MARGIN_KM = 15.0
_MIN_INTERIOR_SAMPLES = 3
# The table's step, from its 4 km sampling.
_TABLE_STEP_KM = 4.0
# A feature's drawn edges stray from its catalog radius by the orbit's reach; the plateau a
# one-sided region start is read from lies this far beyond the edge.
_PLATEAU_NEAR_KM = 15.0
_PLATEAU_FAR_KM = 60.0

# The passes that move the origin of the radii to agree with oops's radii.
_ORIGIN_PASSES = 4
# A mean unit direction shorter than this is the mean of directions spread all around the
# origin, which gives no direction to move it along.
_SYMMETRIC_REACH = 1.0e-9

# A region whose albedo varies by less than this, across the radii that have optical depth, is
# drawn as one sheet.
_ALBEDO_SPAN_FLOOR = 1.0e-4

# Below this cosine the opening angle is within a nanoradian of face-on.
_FACE_ON_COS = 1.0e-9

#: The radial regions of Saturn's main rings that a twin gives one brightness each, in km
#: from the planet's center: name and ``(inner, outer)`` radius.  The inner end of the C ring
#: is the profile's own.  The C and B rings meet at oops's ``SATURN_C_RING`` /
#: ``SATURN_B_RING`` boundary, and the B ring ends at oops's ``SATURN_B_RING`` outer radius,
#: since the navigator's ring catalog lists either edge.  The inner edge of the A ring is the
#: catalog's ``a_ring_inner_edge``, and its outer edge is the catalog's Keeler gap A-ring
#: outer edge entry dated 2006 to 2009.  Each of these four boundaries lies within 15 km of
#: the half-level radius of the Voyager profile's step, lit and dark.
SATURN_RING_REGIONS: dict[str, tuple[float, float]] = {
    'C': (74000.0, 91975.0),
    'B': (91975.0, 117507.0),
    'CD': (117507.0, 122050.0),
    'A': (122050.0, 136770.0),
}


@dataclass(frozen=True)
class TauProfile:
    """A radial effective optical-depth and albedo table.

    Parameters:
        radius_km: The sample radii, increasing, in km from the planet's center.
        tau: The effective normal optical depth at each radius.
        albedo: The single-scattering albedo at each radius, which is meaningful where
            ``tau`` is above zero.
    """

    radius_km: NDArrayFloatType
    tau: NDArrayFloatType
    albedo: NDArrayFloatType


@functools.cache
def load_saturn_tau() -> TauProfile:
    """The packaged Saturn optical-depth and albedo table.

    Returns:
        The table, at the 4 km sampling of the Voyager profiles it comes from.
    """
    lines = [
        line
        for line in SATURN_TAU_FILE.read_text().splitlines()
        if not line.startswith('#') and line != _TABLE_HEADER
    ]
    table = np.loadtxt(lines, delimiter=',', dtype=np.float64)
    return TauProfile(
        radius_km=table[:, 0].copy(), tau=table[:, 1].copy(), albedo=table[:, 2].copy()
    )


@dataclass(frozen=True)
class RingPlane:
    """A planet's ring plane as the real observation sees it, in the scene's terms.

    Parameters:
        planet: The planet's name, in upper case.
        center_v: The planet's center, in the flat camera's ``v`` pixel corner coordinate.
        center_u: The planet's center, in the flat camera's ``u`` pixel corner coordinate.
        range_km: The distance to the planet's center, in km.
        opening_deg: The ring plane's opening angle toward the observer, in degrees, signed:
            positive when the observer is on the side the ring pole points to.
        node_deg: The sky position angle of the ascending node, in degrees.
        catalog_longitude_deg: The longitude, in degrees from the ring frame's x axis (the
            reference of the catalog's longitudes), of the scene's longitude origin, which is
            the line where the ring plane crosses the sky plane.
    """

    planet: str
    center_v: float
    center_u: float
    range_km: float
    opening_deg: float
    node_deg: float
    catalog_longitude_deg: float = 0.0


def ring_plane_geometry(
    center_km: NDArrayFloatType,
    pole: NDArrayFloatType,
    *,
    flat: FlatCamera,
    planet: str,
    ring_x: NDArrayFloatType | None = None,
) -> RingPlane:
    """The scene's ring-plane keys for a ring plane known by its center and pole.

    The scene states the plane by the line of sight to its center, the opening angle, and the
    node, and its renderer rebuilds the pole from them as ``-sin(opening) sight + cos(opening)
    up``, with ``up`` perpendicular to the sight and to the ascending node
    (:func:`spindoctor.obs.sim_oops_ring._ring_axes`).  This inverts that construction.  The
    node is the image direction ``(cos node, -sin node)`` carried onto the plane perpendicular
    to the sight, so the angle is read from the node axis after undoing that projection, which
    matters when the center is far from the optical axis.

    Parameters:
        center_km: The apparent position of the planet's center, in km, in the camera frame
            (+X along u, +Y along v, +Z along the optical axis).
        pole: The ring plane's pole in the camera frame, in the sense the oops ring frame's z
            axis points; it need not be a unit vector.
        flat: The flat camera of the scene.
        planet: The planet's name.
        ring_x: The x axis of the oops ring frame in the camera frame, the reference of the
            catalog's longitudes; None when the catalog's longitudes are to be read from
            the scene's own origin.

    Returns:
        The ring plane.
    """
    center = np.asarray(center_km, dtype=np.float64)
    distance = float(np.linalg.norm(center))
    sight = center / distance
    unit_pole = np.asarray(pole, dtype=np.float64) / float(np.linalg.norm(pole))
    sin_opening = float(np.clip(-_dot3(unit_pole, sight), -1.0, 1.0))
    cos_opening = math.sqrt(1.0 - sin_opening * sin_opening)
    v, u = (float(value) for value in flat.flat_from_los(center))
    if cos_opening < _FACE_ON_COS:
        # Face on, the node has no direction; the scene's default of 0 draws the same plane.
        node = 0.0
        axis_x = np.array([1.0, 0.0, 0.0]) - sight[0] * sight
        axis_x = axis_x / float(np.linalg.norm(axis_x))
    else:
        up = (unit_pole + sin_opening * sight) / cos_opening
        axis_x = np.cross(sight, up)
        node = math.degrees(
            math.atan2(
                -(axis_x[1] - axis_x[2] * sight[1] / sight[2]),
                axis_x[0] - axis_x[2] * sight[0] / sight[2],
            )
        )
    catalog_longitude = 0.0
    if ring_x is not None:
        # The scene's longitudes count from the line where the plane meets the sky plane; the
        # catalog's from the ring frame's x axis.  The first axis is read in the second's terms.
        reference_x = np.asarray(ring_x, dtype=np.float64)
        reference_x = reference_x - _dot3(reference_x, unit_pole) * unit_pole
        reference_x = reference_x / float(np.linalg.norm(reference_x))
        reference_y = np.cross(unit_pole, reference_x)
        catalog_longitude = math.degrees(
            math.atan2(_dot3(axis_x, reference_y), _dot3(axis_x, reference_x))
        )
    return RingPlane(
        planet=planet.upper(),
        center_v=v,
        center_u=u,
        range_km=distance,
        opening_deg=math.degrees(math.asin(sin_opening)),
        node_deg=node,
        catalog_longitude_deg=catalog_longitude,
    )


def _dot3(a: NDArrayFloatType, b: NDArrayFloatType) -> float:
    """The dot product of two 3-vectors, summed in plain multiplies and adds."""
    return float(a[0] * b[0] + a[1] * b[1] + a[2] * b[2])


def fit_ring_plane(
    points_km: NDArrayFloatType,
    radius_km: NDArrayFloatType,
    *,
    center_km: NDArrayFloatType,
    pole: NDArrayFloatType,
) -> tuple[NDArrayFloatType, NDArrayFloatType]:
    """The ring plane that holds ring points as the camera sees them, and its origin.

    The points are where oops puts the ring points that a frame's pixels look at, in the
    camera frame: each is the pixel's apparent line of sight times the photon's path length
    to the ring point.  Oops finds each ring point from the arrival direction that stellar
    aberration moves off the apparent one, and takes the ring frame and the planet's
    position at the time the light left that point, so these points lie in a plane that
    differs from the plane through the planet's apparent center and the ring frame's pole
    by the aberration's rotation and the planet's motion during the light's travel across
    the rings.  The plane is the least-squares plane of the points.  Its normal is taken on
    the pole's side.

    The origin of the radii is the planet's apparent center carried to the plane along the
    normal, then moved along the radial direction of the points until the median of their
    distances from it equals the median of oops's radii.  The light-time shift of the
    planet's position is a different shift at each ring point, which no single origin
    reproduces; the median over the frame's ring pixels is the origin that agrees with
    oops across the frame.

    Parameters:
        points_km: The ring points, one row each, in km in the camera frame.
        radius_km: The ring-plane radius that oops gives each point, in km.
        center_km: The planet's apparent center in the camera frame, in km.
        pole: The ring frame's pole in the camera frame, which sets the sign of the normal.

    Returns:
        The origin of the radii and the unit normal of the plane, in the camera frame.
    """
    mean = points_km.mean(axis=0)
    normal = np.linalg.svd(points_km - mean, full_matrices=False)[2][-1]
    if _dot3(normal, pole) < 0.0:
        normal = -normal
    origin = center_km + (_dot3(normal, mean) - _dot3(normal, center_km)) * normal
    for _ in range(_ORIGIN_PASSES):
        offset = points_km - origin
        offset = offset - np.outer(stable_matmul3(offset, normal), normal)
        distance = np.linalg.norm(offset, axis=1)
        # A point at the origin has no direction from it, and points all around the origin
        # have a mean direction of zero, along which no shift can be made.
        apart = distance > 0.0
        if not apart.any():
            break
        toward = (offset[apart] / distance[apart, None]).mean(axis=0)
        reach = float(np.linalg.norm(toward))
        if reach < _SYMMETRIC_REACH:
            break
        origin = origin + float(np.median(distance[apart] - radius_km[apart])) * toward / reach
    return origin, normal


def ring_system_entry(plane: RingPlane) -> dict[str, object]:
    """The scene's ``ring_system`` block for a ring plane, without features.

    Parameters:
        plane: The ring plane.

    Returns:
        The block, with the plane's planet, range, and geometry.
    """
    return {
        'planet': plane.planet,
        'range_km': round(plane.range_km, 3),
        'geometry': {
            'center_v': round(plane.center_v, 4),
            'center_u': round(plane.center_u, 4),
            'opening_deg_obs': round(plane.opening_deg, 6),
            'node_deg': round(plane.node_deg, 5),
        },
    }


def ring_planet_entry(body: dict[str, Any], plane: RingPlane) -> dict[str, Any]:
    """A ring planet's body entry, with its pose stated by the ring plane.

    The scene refuses a ring planet whose center, range, latitude, or turn differs from the
    ring system's by more than a millionth, because the planet is the ring plane's own: its
    pole is the ring pole and its equator is in the plane.  The body entry that
    :func:`spindoctor.sim.twin.body_entry` writes from the planet's own frame holds the same
    values to the rounding of its keys, so each is replaced by the ring system's.

    Parameters:
        body: The planet's entry from the observed body.
        plane: The ring plane.

    Returns:
        The entry with the ring system's center, range, latitude, and turn, and no
        sub-observer longitude (the equator is circular).
    """
    ring = ring_system_entry(plane)
    geometry = cast(dict[str, float], ring['geometry'])
    entry = dict(body)
    entry.update(
        center_v=geometry['center_v'],
        center_u=geometry['center_u'],
        range_km=ring['range_km'],
        sub_observer_lat_deg=geometry['opening_deg_obs'],
        rotation_z=(180.0 - geometry['node_deg']) % 360.0,
        semi_c_km=entry['semi_b_km'],
    )
    entry.pop('sub_observer_lon_deg', None)
    return entry


#: The radius range of the packaged Saturn table, in km.
PROFILE_RADII_KM = (74000.0, 138700.0)


@dataclass(frozen=True)
class RingFeatures:
    """The ring features a twin draws for a view of Saturn's rings.

    Parameters:
        features: The ``ring_system.features`` entries in km: a sheet for each drawn
            region and the catalog's gaps and ringlets on them.
        ring_epoch: The catalog's epoch, in TDB seconds, for the scene's ``ring_epoch``.
        notes: What the features leave out of the catalog, one line each.
    """

    features: list[dict[str, Any]]
    ring_epoch: float
    notes: list[str]


@dataclass
class _Band:
    """A two-sided catalog feature, read against the table."""

    feature: dict[str, Any]
    inner: float
    outer: float
    reach_inner: float
    reach_outer: float
    parent: _Band | None = None
    level: float = 0.0
    albedo: float | None = None

    @property
    def window(self) -> tuple[float, float]:
        """The span in which the table is replaced by the sheet under the feature."""
        return (
            self.inner - self.reach_inner - _WINDOW_MARGIN_KM,
            self.outer + self.reach_outer + _WINDOW_MARGIN_KM,
        )


def _orbit_reach_km(orbit: Mapping[str, Any], sigma_km: float) -> float:
    """How far an edge's drawn radius can stray from its base semimajor axis, in km.

    Parameters:
        orbit: The edge's ``orbit`` block in km.
        sigma_km: The edge's declared uncertainty in ``a``.

    Returns:
        The eccentric term, the amplitudes of every radial mode, and the uncertainty.
    """
    modes = orbit.get('modes') or ()
    return (
        abs(float(orbit.get('ae_km') or 0.0))
        + sum(abs(float(mode['amp_km'])) for mode in modes)
        + sigma_km
    )


def _two_sided_bands(features: Sequence[dict[str, Any]]) -> list[_Band]:
    """The catalog's gaps and ringlets that have both edges, as bands to read the table by."""
    bands: list[_Band] = []
    for feature in features:
        outer = feature.get('outer_orbit')
        if feature['kind'] not in ('gap', 'ringlet') or outer is None:
            continue
        sigma = feature.get('declared_orbit_sigma') or {}
        sigma_outer = (sigma.get('outer_orbit') or {}).get('sigma_a_km', 0.0)
        bands.append(
            _Band(
                feature=feature,
                inner=float(feature['orbit']['a_km']),
                outer=float(outer['a_km']),
                reach_inner=_orbit_reach_km(feature['orbit'], float(sigma.get('sigma_a_km', 0.0))),
                reach_outer=_orbit_reach_km(outer, float(sigma_outer)),
            )
        )
    # The smallest band that holds another is its parent.
    for band in bands:
        holders = [
            other
            for other in bands
            if other is not band and other.inner <= band.inner and band.outer <= other.outer
        ]
        band.parent = min(holders, key=lambda other: other.outer - other.inner, default=None)
    return bands


def _region_at(radius: float) -> str | None:
    """The region of the main rings that holds a radius, or None."""
    return next(
        (name for name, (low, high) in SATURN_RING_REGIONS.items() if low <= radius < high), None
    )


def _median_between(
    radius: NDArrayFloatType, tau: NDArrayFloatType, low: float, high: float
) -> float | None:
    """The median of the table between two radii, or None when no sample lies there."""
    inside = (radius >= low) & (radius <= high)
    return float(np.median(tau[inside])) if inside.any() else None


def _weighted_albedo(
    radius: NDArrayFloatType,
    tau: NDArrayFloatType,
    albedo: NDArrayFloatType,
    low: float,
    high: float,
) -> float | None:
    """The table's albedo between two radii, weighted by optical depth, or None when it is dark."""
    inside = (radius >= low) & (radius <= high)
    weight = float(np.sum(tau[inside]))
    if weight <= 0.0:
        return None
    return float(np.sum(tau[inside] * albedo[inside]) / weight)


def _region_albedo(profile: TauProfile, region: str | None) -> float:
    """A region's albedo in the table, weighted by optical depth; its median where it is dark."""
    low, high = SATURN_RING_REGIONS[cast(str, region)]
    weighted = _weighted_albedo(profile.radius_km, profile.tau, profile.albedo, low, high)
    if weighted is not None:
        return weighted
    inside = (profile.radius_km >= low) & (profile.radius_km < high)
    return float(np.median(profile.albedo[inside]))


def _clusters(bands: Sequence[_Band]) -> list[tuple[float, float]]:
    """The spans in which the windows of the bands overlap, merged."""
    spans: list[tuple[float, float]] = []
    for low, high in sorted(band.window for band in bands):
        if spans and low <= spans[-1][1]:
            spans[-1] = (spans[-1][0], max(spans[-1][1], high))
        else:
            spans.append((low, high))
    return spans


def _excess_km(
    radius: NDArrayFloatType, tau: NDArrayFloatType, band: _Band, baseline: float
) -> tuple[float, float]:
    """The table's excess and deficit over a baseline across a band, as optical depth.

    Parameters:
        radius: The table's radii.
        tau: The table's optical depth.
        band: The band.
        baseline: The sheet's level under the band.

    Returns:
        The mean excess and the mean deficit of the table over the baseline in a window
        15 km wider than the band, each spread over the band's width.  Both integrals keep
        the equivalent width of a feature narrower than the profile's resolution.
    """
    inside = (radius >= band.inner - _EXCESS_MARGIN_KM) & (radius <= band.outer + _EXCESS_MARGIN_KM)
    width = band.outer - band.inner
    delta = tau[inside] - baseline
    return (
        float(np.sum(np.clip(delta, 0.0, None)) * _TABLE_STEP_KM / width),
        float(np.sum(np.clip(-delta, 0.0, None)) * _TABLE_STEP_KM / width),
    )


def _read_bands(
    radius: NDArrayFloatType,
    tau: NDArrayFloatType,
    albedo: NDArrayFloatType,
    bands: list[_Band],
) -> tuple[NDArrayFloatType, NDArrayFloatType, list[tuple[float, float, float]]]:
    """Give each band its optical depth, and the table its sheet under each cluster of bands.

    Within each span where the bands' windows overlap, the table is replaced by one sheet
    level, the smaller of the two levels just outside the span, so the catalog's gaps and
    ringlets, and not the profile's own blurred ones, draw every edge in it.  A gap's depth
    is the sheet's level less the table's median over its interior, which leaves out its
    nested bands, or the table's deficit spread over the width when the interior holds too
    few samples.  A ringlet's optical depth is the table's excess over the level of the
    sheet it lies on, spread over its width.  Both write the band's ``tau``, and a band
    that needs none is left at 0.  The albedo under a cluster is the table's, weighted by its
    optical depth, over the span, and a ringlet's albedo is the table's over the ringlet.

    Parameters:
        radius: The table's radii.
        tau: The table's optical depth.
        albedo: The table's albedo.
        bands: The two-sided catalog bands.

    Returns:
        The table's optical depth and albedo with each cluster replaced by its sheet, and each
        cluster's span and sheet level.
    """
    filled = tau.copy()
    filled_albedo = albedo.copy()
    clusters: list[tuple[float, float, float]] = []
    for low, high in _clusters(bands):
        left = _median_between(radius, tau, low - _SHOULDER_KM, low)
        right = _median_between(radius, tau, high, high + _SHOULDER_KM)
        sides = [value for value in (left, right) if value is not None]
        level = min(sides) if sides else 0.0
        filled[(radius >= low) & (radius <= high)] = level
        mean_albedo = _weighted_albedo(radius, tau, albedo, low, high)
        if mean_albedo is not None:
            filled_albedo[(radius >= low) & (radius <= high)] = mean_albedo
        clusters.append((low, high, level))
        members = [band for band in bands if low <= band.window[0] and band.window[1] <= high]
        # Outer bands first, so that a nested band reads the level of the band around it.
        for band in sorted(members, key=lambda item: item.outer - item.inner, reverse=True):
            sheet = level if band.parent is None else band.parent.level
            band.level = sheet
            kind = band.feature['kind']
            if kind == 'ringlet':
                excess, _deficit = _excess_km(radius, tau, band, sheet)
                band.feature['tau'] = excess
                band.albedo = _weighted_albedo(radius, tau, albedo, band.inner, band.outer)
                band.level = sheet + excess
                continue
            children = [other for other in members if other.parent is band]
            margin = _INTERIOR_MARGIN_KM
            inside = (radius >= band.inner + band.reach_inner + margin) & (
                radius <= band.outer - band.reach_outer - margin
            )
            for child in children:
                inside &= ~((radius >= child.window[0]) & (radius <= child.window[1]))
            if int(inside.sum()) >= _MIN_INTERIOR_SAMPLES:
                depth = sheet - float(np.median(tau[inside]))
            else:
                _excess, depth = _excess_km(radius, tau, band, sheet)
            band.feature['tau'] = float(np.clip(depth, 0.0, sheet))
            band.level = sheet - band.feature['tau']
        # A band that draws no ring leaves its sheet's level to the bands inside it.
    return filled, filled_albedo, clusters


def _sheet_features(
    radius: NDArrayFloatType,
    tau: NDArrayFloatType,
    albedo: NDArrayFloatType,
    *,
    region: str,
    low: float,
    high: float,
    orbit: Mapping[str, Any],
    factor: float,
) -> list[dict[str, Any]]:
    """One region's sheets: envelopes that follow the table's optical depth and albedo.

    The renderer gives each feature one albedo and takes the albedo where features overlap as
    their mean weighted by optical depth.  Two sheets over the same radii, one at the highest
    albedo of the region's table and one at the lowest, carry the table's optical depth
    between them in the proportion that makes that mean the table's albedo at each radius,
    and their optical depths add to the table's.

    Parameters:
        radius: The table's radii, in km.
        tau: The table's optical depth.
        albedo: The table's albedo.
        region: The region's name.
        low: The sheet's inner radius, in km.
        high: The sheet's outer radius, in km.
        orbit: The envelope's orbit, whose semimajor axis is the radius the offsets count
            from.
        factor: The factor that scales the region's albedo profile.

    Returns:
        The sheets, the one at the higher albedo first; empty when the table is zero across
        the sheet or the sheet has fewer than two distinct serialized offsets.
    """
    base = float(orbit['a_km'])
    inside = (radius > low) & (radius < high)
    radii = np.concatenate([[low], radius[inside], [high]])
    # The profile serializes its offsets to four decimals, which must still increase, so points
    # that round to one offset, as a table sample and a sheet edge within 1e-4 km do, are one.
    offsets = [round(float(r) - base, 4) for r in radii]
    distinct = [0] + [i for i in range(1, len(radii)) if offsets[i] > offsets[i - 1]]
    radii = radii[distinct]
    offsets = [offsets[i] for i in distinct]
    if len(offsets) < 2:
        # A view that overlaps the sheet by less than the serialized precision has no profile.
        return []
    levels = np.interp(radii, radius, tau)
    if float(levels.max()) <= 0.0:
        return []
    # The extrema are those of the interpolated albedo at the sheet's radii, so a sheet
    # narrower than the table's spacing, with no table sample in it, has them too.
    edge_albedo = np.interp(radii, radius, albedo)[levels > 0.0]
    top = float(edge_albedo.max())
    bottom = float(edge_albedo.min())
    if top - bottom > _ALBEDO_SPAN_FLOOR:
        share = np.clip((albedo - bottom) / (top - bottom), 0.0, 1.0)
        shares = [tau * share, tau * (1.0 - share)]
        albedos = [top, bottom]
        names = [f'SHEET-{region}', f'SHEET-{region}-LOW']
    else:
        shares, albedos, names = [tau], [0.5 * (top + bottom)], [f'SHEET-{region}']
    sheets: list[dict[str, Any]] = []
    for name, part, value in zip(names, shares, albedos, strict=True):
        part_levels = np.interp(radii, radius, part)
        if float(part_levels.max()) <= 0.0:
            continue
        sheets.append(
            {
                'kind': 'envelope',
                'name': name,
                'tau': float(part_levels.max()),
                'orbit': dict(orbit),
                'albedo': float(factor * value),
                'profile': [
                    {'offset_km': offset, 'level': float(f'{t:.6g}')}
                    for offset, t in zip(offsets, part_levels, strict=True)
                ],
            }
        )
    return sheets


def _orbit_in_scene_longitudes(orbit: Mapping[str, Any], origin_deg: float) -> dict[str, Any]:
    """An orbit with its longitudes and phases counted from the scene's longitude origin.

    A mode ``cos(m (lam - peri))`` of the catalog, whose longitude ``lam`` counts from the ring
    frame's x axis, is the scene's mode with ``peri`` less the angle from that axis to the
    scene's origin.  A breathing mode's phase is a time phase and stays.

    Parameters:
        orbit: The orbit, in the catalog's longitudes.
        origin_deg: The angle from the ring frame's x axis to the scene's origin, in degrees.

    Returns:
        The orbit in the scene's longitudes, a copy.
    """
    moved = copy.deepcopy(dict(orbit))
    if 'long_peri_deg' in moved:
        moved['long_peri_deg'] = (moved['long_peri_deg'] - origin_deg) % 360.0
    for mode in moved.get('modes', ()):
        if mode['m'] != 0:
            mode['peri_deg'] = (mode['peri_deg'] - origin_deg) % 360.0
    for tilt in moved.get('inclination_modes', ()):
        tilt['node_deg'] = (tilt['node_deg'] - origin_deg) % 360.0
    return moved


def ring_features_for_view(
    *,
    time: float,
    radii_km: tuple[float, float],
    factors: Mapping[str, float],
    config: Config,
    catalog_longitude_deg: float = 0.0,
) -> RingFeatures:
    """The ring features of a twin of Saturn's rings: region sheets with the catalog's features.

    Each region with a factor gets the sheets that follow the packaged table, with its albedo
    profile scaled by the factor (:func:`_sheet_features`).  The
    catalog's gaps and ringlets with two edges draw their edges at the catalog's orbits, on a
    sheet that replaces the table inside each feature's window (:func:`_read_bands`).  The
    A ring's sheet starts on the orbit of the catalog's inner edge of the A ring, so its inner
    edge follows the catalog's, and the Cassini Division's sheet ends there.  A region without a
    factor is not drawn, and a catalog feature in it is not drawn either.  The catalog's
    one-sided edges, other than the A ring's, are drawn by the table alone, at its radius, and
    the notes name them.

    Parameters:
        time: The scene's time, in TDB seconds, which picks the catalog's dated features.
        radii_km: The innermost and outermost ring-plane radius of the view, in km, which
            the features are cut to, widened by a margin.
        factors: The factor that scales the albedo profile of each region to draw, by region
            name.
        config: The configuration holding the ring catalog.
        catalog_longitude_deg: The longitude of the scene's origin in the catalog's frame
            (:attr:`RingPlane.catalog_longitude_deg`), which turns the catalog's phases
            into the scene's.

    Returns:
        The features, the catalog's epoch, and the notes.
    """
    notes: list[str] = []
    profile = load_saturn_tau()
    span = radii_km[1] - radii_km[0]
    margin = 0.25 * span + 200.0
    wanted = (
        max(PROFILE_RADII_KM[0], radii_km[0] - margin),
        min(PROFILE_RADII_KM[1], radii_km[1] + margin),
    )
    catalog = catalog_ring_features(
        'SATURN',
        time=time,
        ringlet_tau=1.0,
        gap_tau=1.0,
        edge_tau=1.0,
        navigable=False,
        radii_km=(wanted[0] - 500.0, wanted[1] + 500.0),
        config=config,
    )
    catalog_features = [dict(feature) for feature in catalog.features]
    if catalog_longitude_deg != 0.0:
        for feature in catalog_features:
            for key in ('orbit', 'outer_orbit'):
                if key in feature:
                    feature[key] = _orbit_in_scene_longitudes(feature[key], catalog_longitude_deg)
    # Only a band whose feature is drawn replaces the table: the table beside an omitted band
    # (the Huygens gap of the Cassini Division, whose window reaches into the B ring) stays.
    bands = [
        band
        for band in _two_sided_bands(catalog_features)
        if _region_at(0.5 * (band.inner + band.outer)) in factors
    ]
    kept = {id(band) for band in bands}
    for band in bands:
        if band.parent is not None and id(band.parent) not in kept:
            band.parent = None
    table = profile.tau.copy()
    anchor = next(
        (f for f in catalog_features if f['name'] == _A_RING_INNER_EDGE and f['kind'] == 'edge'),
        None,
    )
    if anchor is not None:
        edge = float(anchor['orbit']['a_km'])
        plateau = _median_between(
            profile.radius_km, table, edge + _PLATEAU_NEAR_KM, edge + _PLATEAU_FAR_KM
        )
        if plateau is not None:
            table[(profile.radius_km >= edge) & (profile.radius_km < edge + _PLATEAU_NEAR_KM)] = (
                plateau
            )
    filled, filled_albedo, _clusters_read = _read_bands(
        profile.radius_km, table, profile.albedo, bands
    )
    drawn: list[dict[str, Any]] = []
    for region, (region_low, region_high) in SATURN_RING_REGIONS.items():
        if region not in factors:
            continue
        orbit: dict[str, Any] = {}
        if region == 'A' and anchor is not None:
            orbit = dict(anchor['orbit'])
            region_low = float(orbit['a_km'])
        elif region == 'CD' and anchor is not None:
            # The Cassini Division's sheet ends where the A ring's starts, on the catalog's
            # radius, so no interval between them lacks an optical depth.
            region_high = float(anchor['orbit']['a_km'])
        low = max(region_low, wanted[0])
        high = min(region_high, wanted[1])
        if low >= high:
            continue
        if not orbit:
            orbit = {'a_km': low}
        drawn.extend(
            _sheet_features(
                profile.radius_km,
                filled,
                filled_albedo,
                region=region,
                low=low,
                high=high,
                orbit=orbit,
                factor=factors[region],
            )
        )
    for band in bands:
        feature = band.feature
        center = 0.5 * (band.inner + band.outer)
        band_region = _region_at(center)
        if not float(feature.get('tau', 0.0)) > 0.0:
            continue
        entry = {key: value for key, value in feature.items() if key != 'declared_orbit_sigma'}
        base_albedo = (
            band.albedo if band.albedo is not None else _region_albedo(profile, band_region)
        )
        entry['albedo'] = float(factors[cast(str, band_region)] * base_albedo)
        drawn.append(entry)
    for feature in catalog_features:
        center = float(feature['orbit']['a_km'])
        if feature['kind'] == 'edge' and feature['name'] != _A_RING_INNER_EDGE:
            edge_region = _region_at(center)
            if edge_region in factors and wanted[0] <= center <= wanted[1]:
                notes.append(
                    f'catalog edge {feature["name"]} has one edge, and the profile alone draws it'
                )
    return RingFeatures(features=drawn, ring_epoch=catalog.ring_epoch, notes=notes)


#: The radii, in km, of Saturn's rings that the twin lists when they are in view and not
#: drawn: the inner edge of the D ring and the outer limit of the F ring, both oops's
#: ``SATURN_D_RING`` and ``SATURN_F_RING_LIMIT`` constants.
SATURN_D_RING_INNER_KM = 66900.0
SATURN_F_RING_LIMIT_KM = 140612.0
#: The outer rings of Saturn that the twin lists when they are in view and not drawn: name and
#: approximate radial span in km.  oops holds no constant for them.  The spans are recalled
#: from the ring literature (Hedman et al. 2007 for the G ring, Showalter et al. 1991 for the E
#: ring) and have not been checked against those papers: verify them before relying on them.
SATURN_OUTER_RINGS_KM: dict[str, tuple[float, float]] = {
    'G': (166000.0, 175000.0),
    'E': (180000.0, 480000.0),
}


def undrawn_rings(
    radii_km: NDArrayFloatType,
    *,
    drawn: Sequence[str],
    reasons: Mapping[str, str],
    unobscured_km: NDArrayFloatType | None = None,
) -> list[str]:
    """What of Saturn's rings is in view and not drawn, one line each.

    Parameters:
        radii_km: The ring-plane radii of the frame's sampled pixels, in km.
        drawn: The regions the twin draws.
        reasons: Why each region it does not draw is not drawn, by region name.
        unobscured_km: The radii of the sampled pixels that do not look at the planet, which
            the outer rings are read from, since the ring plane behind the planet's disc is at
            radii that no ring in view has; None reads them from ``radii_km``.

    Returns:
        A line for each region of the main rings in view and not drawn, for the D ring and
        the inner part of the C ring below the table, and for the radii above the A ring up to
        the F ring's outer limit (the F ring), when a radius from the D ring to that limit is in
        view; and a line for each of the G and E rings (:data:`SATURN_OUTER_RINGS_KM`) that a
        radius lies in, whether or not the main rings are in view.
    """
    radii = np.asarray(radii_km, dtype=np.float64)
    outer = radii if unobscured_km is None else np.asarray(unobscured_km, dtype=np.float64)
    lines: list[str] = []
    if ((radii >= SATURN_D_RING_INNER_KM) & (radii <= SATURN_F_RING_LIMIT_KM)).any():

        def in_view(low: float, high: float) -> bool:
            return bool(((radii >= low) & (radii < high)).any())

        if in_view(SATURN_D_RING_INNER_KM, PROFILE_RADII_KM[0]):
            lines.append(
                f'the D ring and the C ring below the table '
                f'(radii under {PROFILE_RADII_KM[0]:,.0f} km)'
            )
        for region, (low, high) in SATURN_RING_REGIONS.items():
            if region not in drawn and in_view(low, high):
                reason = reasons.get(region, 'no brightness was given for it')
                lines.append(f'ring region {region} ({low:,.0f} to {high:,.0f} km): {reason}')
        outer_edge = SATURN_RING_REGIONS['A'][1]
        if in_view(outer_edge, SATURN_F_RING_LIMIT_KM + 1.0):
            lines.append(
                f'the F ring and the radii past the A ring ({outer_edge:,.0f} to '
                f'{SATURN_F_RING_LIMIT_KM:,.0f} km)'
            )
    for name, (low, high) in SATURN_OUTER_RINGS_KM.items():
        if bool(((outer >= low) & (outer <= high)).any()):
            lines.append(f'the {name} ring ({low:,.0f} to {high:,.0f} km)')
    return lines
