"""The rings of a simulated twin of a real frame.

A twin of a frame that shows Saturn's rings draws them from three things:

- the ring plane of the real observation (see :func:`ring_plane_geometry`),
- a radial effective optical depth and effective albedo of the main rings, derived
  from the Voyager ISS radial profiles and packaged with the simulator
  (:func:`load_saturn_tau`), and
- the navigator's own ring catalog, whose gaps, ringlets, and edges draw the sharp
  features where the production ring model predicts them.

The packaged table holds an effective normal optical depth and an effective albedo at each
radius.  The pair is chosen so that the renderer's photometry reproduces both the
lit-face and the unlit-face Voyager brightness, each at its own profile's geometry.  The
effective albedo is the renderer's ring albedo.  It takes up what the photometry leaves
out, so it can exceed 1.
``util/ring_profiles/derive_saturn_tau.py`` builds the table from the Voyager volume.

A twin scales each region's albedo profile by a brightness factor measured on the real
frame (see :mod:`spindoctor.sim.twin_ring_brightness`).  The renderer gives each feature a
single albedo.  Where features overlap, it takes the mean of their albedos, weighted by
optical depth.  A region is therefore drawn as two sheets over the same radii.  One sheet
carries the highest albedo over its radii, and the other the lowest.  At each radius, the
table's optical depth is split between them so that the weighted mean equals the table's
albedo.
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
from spindoctor.schema import parse
from spindoctor.sim.scene.idealized_ring_orbit import RingFeatureOrbit
from spindoctor.sim.scene.ring_catalog import catalog_ring_features
from spindoctor.sim.shared.ring import compute_orbit_radii, ring_orbit
from spindoctor.sim.shared.ring_layout import ring_height_shift
from spindoctor.support.stable_math import stable_matmul3
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType

__all__ = [
    'PROFILE_RADII_KM',
    'RING_DATA_DIR',
    'SATURN_RING_REGIONS',
    'SATURN_TAU_FILE',
    'RingFeatures',
    'RingPlane',
    'TauProfile',
    'edge_radius_km',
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
# The catalog gap whose inner edge is the B ring's outer edge.
_B_RING_OUTER_GAP = 'HUYGENS_GAP'

# The radial resolution of the Voyager profile behind the table, in km.  A gap's interior
# is read at least twice this far inside its edges.
_RESOLUTION_KM = 5.0
# A feature's window reaches this far, in km, past its edges and their reach in the ring
# plane.  The sheet follows an edge's height in the view up to this far.
_WINDOW_MARGIN_KM = 10.0
# The level and albedo of each end of a window are read over this span, in km, just
# outside that end.
_SHOULDER_KM = 8.0
# A gap's interior starts this far, in km, inside its edges and their reach.
_INTERIOR_MARGIN_KM = 2.0 * _RESOLUTION_KM
# A ringlet's excess, or a gap's deficit, is read over the feature widened by this many km
# on each side.
_EXCESS_MARGIN_KM = 15.0
# A gap whose interior has fewer samples than this takes its depth from its deficit.
_MIN_INTERIOR_SAMPLES = 3
# The table's step, from its 4 km sampling.
_TABLE_STEP_KM = 4.0
# The width of a step in a sheet's optical depth or albedo, in km.  It is wider than the
# 1e-4 km to which the scene stores a profile's offsets, so the two sides of a step stay
# distinct points.
_STEP_KM = 1.0e-3
# The table is blurred across the A ring's inner edge.  The A ring's plateau is read
# between these two distances outward from that edge, and it replaces the table between
# the edge and the nearer distance, so the blurred step does not draw a second edge.
_PLATEAU_NEAR_KM = 15.0
_PLATEAU_FAR_KM = 60.0

# The number of passes that move the origin of the radii to agree with oops's radii.
_ORIGIN_PASSES = 4
# A mean unit direction shorter than this comes from directions spread all around the
# origin.  The origin then has no direction to move along.
_SYMMETRIC_REACH = 1.0e-9

# A region whose albedo varies by less than this, across the radii that have optical
# depth, is drawn as one sheet.
_ALBEDO_SPAN_FLOOR = 1.0e-4

# Below this cosine the opening angle is within a nanoradian of face-on.
_FACE_ON_COS = 1.0e-9

#: The radial regions of Saturn's main rings, each drawn at its own brightness factor in a
#: twin.  Each entry maps a region's name to its ``(inner, outer)`` radius, in km from the
#: planet's center.  The C ring starts at the profile's first radius.  The C and B rings
#: meet at oops's boundary between ``SATURN_C_RING`` and ``SATURN_B_RING``, and the B ring
#: ends at the outer radius of oops's ``SATURN_B_RING``.  The navigator's ring catalog has
#: no entry named for either B-ring edge.  The A ring's inner edge is the catalog's
#: ``a_ring_inner_edge``.  Its outer edge is the outer edge of the catalog's ringlet
#: outside the Keeler gap, in the entry dated 2006 to 2009.  When the Huygens gap is drawn,
#: the B ring ends at the gap's inner edge instead (:func:`ring_features_for_view`).  At
#: each of the four
#: boundaries other than the profile's first radius, the step in the Voyager profiles
#: crosses half its height within 15 km of the boundary, on the lit face and on the unlit
#: face.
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
        albedo: The effective albedo at each radius, which is meaningful where ``tau`` is
            above zero.  It can exceed 1.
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
            positive when the ring pole points toward the observer's side of the plane.
        node_deg: The image-plane angle of the ascending node, counted from +u toward -v,
            in degrees.
        catalog_longitude_deg: The longitude of the scene's longitude origin, in degrees,
            counted from the x axis of oops's ring frame, where the catalog's longitudes
            start.  The scene's origin is the ascending node, where the ring plane crosses
            the sky plane.  The default is 0.
        light_time_s: The light time from the ring center to the camera, in seconds.  The
            production ring model advances each catalog orbit to the light's departure
            from each ring point shown in the frame.  The twin's orbits are therefore
            advanced to the observation time less this light time.  The default is 0.
    """

    planet: str
    center_v: float
    center_u: float
    range_km: float
    opening_deg: float
    node_deg: float
    catalog_longitude_deg: float = 0.0
    light_time_s: float = 0.0

    def height_shift(self) -> tuple[float, float]:
        """How a height above the plane shows as a radius in the twin's view, per km.

        A twin is drawn in perspective, from the planet's range
        (:func:`~spindoctor.sim.shared.ring_layout.ring_height_shift`).

        Returns:
            ``(p, q)``: a height ``z`` at longitude ``lam`` and radius ``r`` shows at a
            radius larger by ``z * (p * sin(lam) + q * r)``, all in km.  An edge-on view
            gives ``(0, 0)``.
        """
        return ring_height_shift(self.opening_deg, self.range_km)


def ring_plane_geometry(
    center_km: NDArrayFloatType,
    pole: NDArrayFloatType,
    *,
    flat: FlatCamera,
    planet: str,
    ring_x: NDArrayFloatType | None = None,
    light_time_s: float = 0.0,
) -> RingPlane:
    """The scene's ring-plane keys for a ring plane known by its center and pole.

    The scene states the plane by the line of sight to its center, the opening angle, and
    the node angle.  The renderer rebuilds the pole from them as ``-sin(opening) sight +
    cos(opening) up``.  Here ``up`` is perpendicular to the line of sight and to the
    ascending node (:func:`spindoctor.obs.sim_oops_ring._ring_axes`).  This function
    inverts that construction.  The renderer lifts the image direction ``(cos node, -sin
    node)`` onto the plane perpendicular to the line of sight to get the node axis.  The
    node angle is read after undoing that lift, which matters when the center is far from
    the optical axis.

    Parameters:
        center_km: The apparent position of the planet's center, in km, in the camera
            frame (+X along u, +Y along v, +Z along the optical axis).
        pole: The ring plane's pole in the camera frame, pointing the same way as the z
            axis of oops's ring frame.  It need not be a unit vector.
        flat: The flat camera of the scene.
        planet: The planet's name.
        ring_x: The x axis of oops's ring frame in the camera frame, where the catalog's
            longitudes start.  None, the default, counts the catalog's longitudes from the
            scene's own origin.
        light_time_s: The light time from the ring center to the camera, in seconds.  The
            default is 0.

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
        # Face on, the node has no direction; the scene's default of 0 draws the same
        # plane.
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
        # The scene's longitudes count from the line where the plane meets the sky plane.
        # The catalog's longitudes count from the ring frame's x axis.  This finds the
        # scene's origin in the catalog's longitudes.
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
        light_time_s=light_time_s,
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

    Each point is a ring point seen by one of the frame's pixels, in the camera frame.  It
    is the pixel's apparent line of sight times the photon's path length to the ring.
    Oops locates each ring point after removing stellar aberration from the apparent
    direction.  It takes the ring frame and the planet's position from when the light left
    that point.  The points therefore lie in a plane slightly tilted and shifted from the
    plane through the planet's apparent center with the ring frame's pole.  The aberration
    causes the tilt, and the planet's motion while the light crosses the rings causes the
    shift.  This function fits the least-squares plane of the points, with its normal on
    the pole's side.

    The origin of the radii starts at the planet's apparent center, carried to the plane
    along the normal.  It then moves along the points' mean radial direction until the
    median of their distances from it equals the median of oops's radii.  The light-time
    shift of the planet's position differs from one ring point to the next, so no single
    origin reproduces every radius.  The median gives the origin that best agrees with
    oops across the frame's ring pixels.

    Parameters:
        points_km: The ring points, one row each, in km in the camera frame.
        radius_km: The ring-plane radius given by oops for each point, in km.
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
        # A point at the origin has no direction from it.  Points all around the origin
        # have a mean direction of zero, and then the shift has no direction.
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
    """A ring planet's body entry, with its pose taken from the ring plane.

    The planet's pole is the ring pole, and its equator lies in the ring plane.  The scene
    refuses a ring planet whose range differs from the ring system's.  It also refuses one
    whose center or sub-observer latitude differs from the ring system's by more than 1e-6
    pixels or degrees.  The entry written by :func:`spindoctor.sim.twin.body_entry` agrees
    with the ring system only to the rounding of its keys.  This function therefore
    replaces each of these values with the ring system's.  A twin is drawn in perspective,
    where the planet's rotation is derived from the ring geometry
    (:func:`~spindoctor.sim.scene.truth.drawn_body`), so the entry leaves
    ``rotation_z`` out.

    Parameters:
        body: The planet's entry from the observed body.
        plane: The ring plane.

    Returns:
        The entry with the ring system's center, range, and latitude.  The rotation is
        removed, and so is the sub-observer longitude, since the equator is circular.
    """
    ring = ring_system_entry(plane)
    geometry = cast(dict[str, float], ring['geometry'])
    entry = dict(body)
    entry.update(
        center_v=geometry['center_v'],
        center_u=geometry['center_u'],
        range_km=ring['range_km'],
        sub_observer_lat_deg=geometry['opening_deg_obs'],
        semi_c_km=entry['semi_b_km'],
    )
    entry.pop('rotation_z', None)
    entry.pop('sub_observer_lon_deg', None)
    return entry


#: The radius range of the packaged Saturn table, in km.
PROFILE_RADII_KM = (74000.0, 138700.0)


@dataclass(frozen=True)
class RingFeatures:
    """The ring features drawn by a twin for a view of Saturn's rings.

    Parameters:
        features: The ``ring_system.features`` entries in km: a sheet for each drawn
            region and the catalog's gaps and ringlets on them.
        ring_epoch: The scene's ``ring_epoch``, in TDB seconds: the catalog's epoch plus the
            light time from the rings to the camera.  The renderer advances each orbit
            from this epoch to the scene's time.  Each orbit is then the catalog's at the
            light's departure from the rings, as evaluated by the production ring model.
        notes: What the features leave out of the catalog, one line each.
        regions: The regions that contribute to the features, in the order of
            :data:`SATURN_RING_REGIONS`.  A region contributes when it has a sheet, or
            when a gap or ringlet of its own is drawn from the catalog read for the view.
            Such a gap or ringlet replaces the table under its window, which can reach
            into the next region's sheet.  Leaving out any of these regions changes the
            features.
        b_ring_edge: The orbit of the B ring's outer edge, in km and in the scene's
            longitudes, when the B ring's material and factor reach that edge as drawn.
            This is the inner edge of the catalog's Huygens gap.  It is None, the default,
            when the B ring ends at its radius in :data:`SATURN_RING_REGIONS`.
    """

    features: list[dict[str, Any]]
    ring_epoch: float
    notes: list[str]
    regions: tuple[str, ...]
    b_ring_edge: dict[str, Any] | None = None


@dataclass
class _Band:
    """A catalog gap or ringlet with both edges, and its optical depth in the table.

    Parameters:
        feature: The feature's scene entry.  Reading the table sets its ``tau``.
        inner: The inner edge's semimajor axis, in km.
        outer: The outer edge's semimajor axis, in km.
        reach_inner: How far the inner edge's radius can stray from ``inner`` in the ring
            plane, in km.
        reach_outer: How far the outer edge's radius can stray from ``outer`` in the ring
            plane, in km.
        shift_inner: How far the inner edge's height in the twin's view can move its drawn
            radius, in km.  The table holds the feature at its radius in the Voyager
            images, so the height does not move the feature in the table.
        shift_outer: The same shift of the outer edge, in km.
        parent: The smallest band that holds this one, or None.
        level: The optical depth of the sheet inside the band, once the table is read.
        albedo: A ringlet's albedo from the table, or None for a gap.
        baseline: Whether the table has samples just outside the band's cluster, from
            which its sheet's level is read.  Without them, the band is not drawn.
    """

    feature: dict[str, Any]
    inner: float
    outer: float
    reach_inner: float
    reach_outer: float
    shift_inner: float = 0.0
    shift_outer: float = 0.0
    parent: _Band | None = None
    level: float = 0.0
    albedo: float | None = None
    baseline: bool = True

    @property
    def window(self) -> tuple[float, float]:
        """The span in which the table is replaced by the sheet under the feature.

        The span covers the feature's radii in the ring plane, which is where the table
        holds it, widened by the edges' reach and the margin.  The edges' heights leave it
        as it is, so a view near the ring plane keeps the table beside the feature.
        """
        return (
            self.inner - self.reach_inner - _WINDOW_MARGIN_KM,
            self.outer + self.reach_outer + _WINDOW_MARGIN_KM,
        )

    @property
    def drawn_inner(self) -> float:
        """How far the sheet follows the inner edge's drawn radius from ``inner``, in km.

        This is the reach in the ring plane plus the shift by the edge's height, which
        counts up to the window's margin, so the circle stays inside the window.
        """
        return self.reach_inner + min(self.shift_inner, _WINDOW_MARGIN_KM)

    @property
    def drawn_outer(self) -> float:
        """How far the sheet follows the drawn outer edge from ``outer``, in km."""
        return self.reach_outer + min(self.shift_outer, _WINDOW_MARGIN_KM)


@dataclass(frozen=True)
class _Shoulder:
    """The ring between a cluster's middle piece and the edge of its outermost band.

    The middle piece of a cluster's sheet (:func:`_read_bands`) is circular.  It starts
    inside the band's inner edge by as far as the drawn edge can stray
    (:attr:`_Band.drawn_inner`), or ends that far outside the outer edge.  Between that
    circle and the edge as drawn lies ring of the side's region, at the side's level.
    Where the side's level is above the middle piece's, a ringlet from the circle to the
    edge adds the difference (:meth:`entry`).

    At the B ring's outer edge, the two sides take different factors.  The ringlet there
    carries the side's whole level (:meth:`alone`), and a second ringlet carries the
    middle piece from the drawn edge to the far circle (:meth:`floor`).  The middle
    piece's sheet then starts on the far circle.

    Parameters:
        band: The band whose edge bounds the shoulder.
        outer_side: Whether the shoulder is on the cluster's outer side.  It then runs
            from the band's outer edge out to the circle, and otherwise from the circle
            out to the band's inner edge.
        circle_km: The radius at which the middle piece starts or ends, in km.
        tau: The side's level less the middle piece's.
        level: The middle piece's level.
        side_albedo: The side's albedo.
        middle_albedo: The middle piece's albedo.
        region_radius: A radius just outside the cluster on this side, in km.  The
            shoulder is drawn only when the region holding it is drawn.
    """

    band: _Band
    outer_side: bool
    circle_km: float
    tau: float
    level: float
    side_albedo: float
    middle_albedo: float
    region_radius: float

    @property
    def middle_radius(self) -> float:
        """A radius in the middle piece under the shoulder, in km."""
        return self.circle_km - _STEP_KM if self.outer_side else self.circle_km + _STEP_KM

    @property
    def far_km(self) -> float:
        """The mirror of ``circle_km`` about the edge's semimajor axis, in km.

        The drawn edge lies between the two circles at every longitude.
        """
        if self.outer_side:
            return self.band.outer - self.band.drawn_outer
        return self.band.inner + self.band.drawn_inner

    def _ringlet(self, name: str, *, far: bool) -> dict[str, Any]:
        """A ringlet between the drawn edge and a circle, without its depth and albedo.

        Parameters:
            name: The last word of the ringlet's name.
            far: Whether the circle is the far circle (:attr:`far_km`) instead of
                ``circle_km``.

        Returns:
            The ringlet's kind, name, and orbits.
        """
        feature = self.band.feature
        edge = dict(feature['outer_orbit'] if self.outer_side else feature['orbit'])
        circle = {'a_km': self.far_km if far else self.circle_km}
        # The circle lies outside the edge on the outer side, and inside it on the inner
        # side, and the far circle the other way.
        drawn_first = self.outer_side != far
        return {
            'kind': 'ringlet',
            'name': f'{feature["name"]}-{"OUTER" if self.outer_side else "INNER"}-{name}',
            'navigable': False,
            'orbit': edge if drawn_first else circle,
            'outer_orbit': circle if drawn_first else edge,
        }

    def alone(self, factor: float) -> dict[str, Any]:
        """The shoulder's scene entry when no sheet lies under it, a ringlet.

        It runs from the circle to the drawn edge with the side's whole level, at the
        side's albedo times the side's factor.

        Parameters:
            factor: The brightness factor of the side's region.

        Returns:
            The ringlet's scene entry.
        """
        entry = self._ringlet('SHOULDER', far=False)
        entry['tau'] = self.tau + self.level
        entry['albedo'] = self.side_albedo * factor
        return entry

    def floor(self, middle_factor: float) -> dict[str, Any] | None:
        """The middle piece from the drawn edge to the far circle, a ringlet.

        Parameters:
            middle_factor: The brightness factor of the region holding the middle piece.

        Returns:
            The ringlet's scene entry, or None when the middle piece has no optical depth.
        """
        if self.level <= 0.0:
            return None
        entry = self._ringlet('FLOOR', far=True)
        entry['tau'] = self.level
        entry['albedo'] = self.middle_albedo * middle_factor
        return entry

    def entry(self, factor: float, middle_factor: float) -> dict[str, Any]:
        """The shoulder's scene entry, a ringlet.

        The renderer mixes the shoulder's albedo with the middle piece's, weighted by
        optical depth.  The shoulder's albedo makes the mix the side's albedo times the
        side's factor, with the middle piece drawn at its own region's factor.  It is 0
        when no albedo of the shoulder's own can bring the mix down that far.

        Parameters:
            factor: The brightness factor of the side's region.
            middle_factor: The brightness factor of the region holding the middle piece.

        Returns:
            The ringlet's scene entry.
        """
        light = (self.tau + self.level) * self.side_albedo * factor
        under = self.level * self.middle_albedo * middle_factor
        entry = self._ringlet('SHOULDER', far=False)
        entry['tau'] = self.tau
        entry['albedo'] = max((light - under) / self.tau, 0.0)
        return entry


def _orbit_reach_km(
    orbit: Mapping[str, Any], sigma_km: float, *, height_shift: tuple[float, float]
) -> float:
    """How far an edge's drawn radius can stray from its base semimajor axis, in km.

    Parameters:
        orbit: The edge's ``orbit`` block in km.
        sigma_km: The edge's declared uncertainty in ``a``.
        height_shift: The view's ``(p, q)`` (:meth:`RingPlane.height_shift`).  The renderer
            shows an inclination mode's height ``z`` at a radius larger by
            ``z * (p * sin(lam) + q * r)``.

    Returns:
        The sum of the eccentric term ``a e``, the amplitudes of every radial mode, and
        the uncertainty, in km, plus the largest radial shift of the edge's height.  That
        shift is the sum of its inclination amplitudes times ``|p| + |q| r``, with ``r``
        the semimajor axis plus the radial terms.
    """
    modes = orbit.get('modes') or ()
    radial = abs(float(orbit.get('ae_km') or 0.0)) + sum(
        abs(float(mode['amp_km'])) for mode in modes
    )
    heights = sum(abs(float(mode['amp_km'])) for mode in orbit.get('inclination_modes') or ())
    to_radius, per_radius = height_shift
    shift = heights * (abs(to_radius) + abs(per_radius) * (float(orbit['a_km']) + radial))
    return radial + shift + sigma_km


def _two_sided_bands(
    features: Sequence[dict[str, Any]], *, height_shift: tuple[float, float]
) -> list[_Band]:
    """The catalog's gaps and ringlets that have both edges, as bands to read the table by.

    Parameters:
        features: The catalog's features.
        height_shift: The view's ``(p, q)``, which turns an edge's height into a radial
            shift (:meth:`RingPlane.height_shift`).

    Returns:
        The bands, each with its parent.
    """
    bands: list[_Band] = []
    for feature in features:
        outer = feature.get('outer_orbit')
        if feature['kind'] not in ('gap', 'ringlet') or outer is None:
            continue
        sigma = feature.get('declared_orbit_sigma') or {}
        sigma_inner = float(sigma.get('sigma_a_km', 0.0))
        sigma_outer = float((sigma.get('outer_orbit') or {}).get('sigma_a_km', 0.0))
        flat = (0.0, 0.0)
        reach_inner = _orbit_reach_km(feature['orbit'], sigma_inner, height_shift=flat)
        reach_outer = _orbit_reach_km(outer, sigma_outer, height_shift=flat)
        bands.append(
            _Band(
                feature=feature,
                inner=float(feature['orbit']['a_km']),
                outer=float(outer['a_km']),
                reach_inner=reach_inner,
                reach_outer=reach_outer,
                shift_inner=_orbit_reach_km(
                    feature['orbit'], sigma_inner, height_shift=height_shift
                )
                - reach_inner,
                shift_outer=_orbit_reach_km(outer, sigma_outer, height_shift=height_shift)
                - reach_outer,
            )
        )
    _assign_parents(bands)
    return bands


def _assign_parents(bands: Sequence[_Band]) -> None:
    """Make the smallest band that holds each band its parent, among these bands alone.

    A band holds another when it spans the other's radii and reaches past at least one of
    its edges.  Bands with the same two radii are taken in the order given, each held by
    the one before it, so that they nest in a chain and no band holds one that holds it.
    """
    for index, band in enumerate(bands):
        holders = [
            (other, position)
            for position, other in enumerate(bands)
            if other is not band
            and other.inner <= band.inner
            and band.outer <= other.outer
            and ((other.inner, other.outer) != (band.inner, band.outer) or position < index)
        ]
        # Of coincident holders, the last before this band is the nearest in the chain.
        nearest = min(
            holders, key=lambda item: (item[0].outer - item[0].inner, -item[1]), default=None
        )
        band.parent = None if nearest is None else nearest[0]


def _outer_first(band: _Band) -> tuple[float, int]:
    """A key that sorts the widest bands first and each band after every band holding it.

    Bands of one width are sorted by how many bands hold them, through their parents, so
    a band with the same radii as its parent comes after it.
    """
    count = 0
    holder = band.parent
    while holder is not None:
        count += 1
        holder = holder.parent
    return (band.inner - band.outer, count)


def _region_in(spans: Mapping[str, tuple[float, float]], radius: float) -> str | None:
    """The region whose span, of those given, holds a radius, or None."""
    return next((name for name, (low, high) in spans.items() if low <= radius < high), None)


def _region_at(radius: float) -> str | None:
    """The region of the main rings that holds a radius, or None."""
    return _region_in(SATURN_RING_REGIONS, radius)


def _between(radius: NDArrayFloatType, low: float, high: float) -> NDArrayBoolType:
    """The table's samples between two radii, both ends included."""
    return (radius >= low) & (radius <= high)


def _median_between(
    radius: NDArrayFloatType, tau: NDArrayFloatType, low: float, high: float
) -> float | None:
    """The median of the table between two radii, or None when no sample lies there."""
    inside = _between(radius, low, high)
    return float(np.median(tau[inside])) if inside.any() else None


def _weighted_albedo(
    tau: NDArrayFloatType, albedo: NDArrayFloatType, inside: NDArrayBoolType
) -> float | None:
    """The table's albedo over the samples ``inside``, weighted by optical depth.

    Returns:
        The weighted albedo, or None when those samples have no optical depth.
    """
    weight = float(np.sum(tau[inside]))
    if weight <= 0.0:
        return None
    return float(np.sum(tau[inside] * albedo[inside]) / weight)


def _region_albedo(profile: TauProfile, region: str | None) -> float:
    """A region's albedo in the table, weighted by optical depth; its median where it is dark."""
    low, high = SATURN_RING_REGIONS[cast(str, region)]
    inside = (profile.radius_km >= low) & (profile.radius_km < high)
    weighted = _weighted_albedo(profile.tau, profile.albedo, inside)
    if weighted is not None:
        return weighted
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


def _band_excess(
    radius: NDArrayFloatType, tau: NDArrayFloatType, band: _Band, baseline: float
) -> tuple[float, float]:
    """The table's excess and deficit over a baseline across a band, as optical depth.

    Parameters:
        radius: The table's radii.
        tau: The table's optical depth.
        band: The band.
        baseline: The sheet's level under the band.

    Returns:
        The table's excess over the baseline and its deficit below it.  Each is summed
        over the band widened by 15 km on each side, then divided by the band's width.
        The sum keeps the equivalent width of a feature narrower than the profile's
        resolution.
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
) -> tuple[NDArrayFloatType, NDArrayFloatType, NDArrayFloatType, list[_Shoulder]]:
    """Give each band its optical depth, and the table its sheet under each cluster of bands.

    A cluster is a span where the bands' windows overlap.  Inside each cluster, the table
    is replaced by a sheet made of three flat pieces, so that the catalog's gaps and
    ringlets draw every edge in the cluster in place of the profile's blurred edges.  The
    table's levels just outside the cluster set the pieces.  Each is the table's median
    over the 8 km beyond one end of the cluster.  When the table has no sample beyond
    either end, the cluster keeps the table, and its bands are given an optical depth of
    0, so they are not drawn.

    - The middle piece runs from the innermost edge of the cluster's bands to the
      outermost.  Each end lies as far beyond its edge as the drawn edge can stray
      (:attr:`_Band.drawn_inner`, :attr:`_Band.drawn_outer`).  Its level is the smaller
      of the two levels outside the cluster.
    - The piece between each end of the cluster and the middle piece takes the level
      outside that end.
    - The middle piece's ends are circles, and the edges inside them are drawn where the
      catalog puts them, which varies with longitude.  On the side whose level is above
      the middle piece's, a ringlet from the circle to the drawn edge adds the
      difference (:class:`_Shoulder`).  Its albedo, mixed with the middle piece's, gives
      the side's albedo.  The ring beside a gap therefore keeps its own level and albedo
      up to the gap's edge at every longitude.

    A gap's depth is the middle piece's level less the table's median over the gap's
    interior.  That interior lies inside the gap's edges by their reach in the ring plane,
    and it leaves out the window of any band nested in the gap.  When the interior holds
    too few samples, the depth is the table's deficit spread over the gap's width.  A
    ringlet's optical depth is the table's excess over the middle piece's level, spread
    over its width.  Either result goes into the band's ``tau``, and it may be 0.

    Each end piece takes the table's albedo over the same 8 km outside its end, weighted
    by optical depth.  The middle piece takes the albedo over both of those spans
    together.  The albedo inside the cluster would otherwise mix in the table's dark
    samples at the blurred edges and in the gaps.  Between a gap's edges, each moved
    toward the gap's middle as far as it can stray when drawn, the albedo is instead the
    table's over the gap's interior, weighted the same way.  Where the interior is dark,
    it is the table's median albedo over the interior.  The gap removes optical depth from
    the sheet but leaves the sheet's albedo, so the optical depth left by the gap, and any
    feature inside the gap, are drawn with that albedo.  A ringlet's albedo is the table's
    albedo over the ringlet, weighted by optical depth.

    The sheets interpolate the table between its samples, 4 km apart.  Each change of
    level or albedo inside a cluster is therefore drawn as a step: two samples 1e-3 km
    apart (``_STEP_KM``) are added, one with the values on each side.  Without them, the
    change would be a ramp across the spacing, and the ramp could reach past an edge.

    Parameters:
        radius: The table's radii.
        tau: The table's optical depth.
        albedo: The table's albedo.
        bands: The two-sided catalog bands.

    Returns:
        The radii, with the samples added for the steps.  Then the optical depth and albedo
        at those radii, with each cluster replaced by its sheet.  Last, the clusters'
        shoulders.
    """
    shoulders: list[_Shoulder] = []
    # Each cluster's ends, the ends of its middle piece, and its pieces' levels and albedos.
    sheets: list[tuple[float, float, float, float, list[float], list[float | None]]] = []
    # Each gap's interior albedo and the radii covered by it, outer bands first.
    interiors: list[tuple[float, float, float]] = []
    for low, high in _clusters(bands):
        members = [band for band in bands if low <= band.window[0] and band.window[1] <= high]
        below = _between(radius, low - _SHOULDER_KM, low)
        above = _between(radius, high, high + _SHOULDER_KM)
        left = float(np.median(tau[below])) if below.any() else None
        right = float(np.median(tau[above])) if above.any() else None
        sides = [value for value in (left, right) if value is not None]
        if not sides:
            # The table has no ring beside the cluster to read its level from, so the
            # table stays, and the cluster's bands are not drawn.
            for band in members:
                band.baseline = False
                band.feature['tau'] = 0.0
            continue
        level = min(sides)
        innermost = min(members, key=lambda band: band.inner - band.drawn_inner)
        outermost = max(members, key=lambda band: band.outer + band.drawn_outer)
        start = innermost.inner - innermost.drawn_inner
        end = outermost.outer + outermost.drawn_outer
        mean_albedo = _weighted_albedo(tau, albedo, below | above)
        left_albedo = _weighted_albedo(tau, albedo, below)
        right_albedo = _weighted_albedo(tau, albedo, above)
        sheets.append(
            (
                low,
                start,
                end,
                high,
                [level if left is None else left, level, level if right is None else right],
                [
                    mean_albedo if left_albedo is None else left_albedo,
                    mean_albedo,
                    mean_albedo if right_albedo is None else right_albedo,
                ],
            )
        )
        for band, outer_side, reach, circle, side, side_albedo, beside in (
            (innermost, False, innermost.drawn_inner, start, left, left_albedo, low),
            (outermost, True, outermost.drawn_outer, end, right, right_albedo, high),
        ):
            # An edge without reach is the circle, and the side's piece runs up to it.
            if reach <= 0.0 or side is None or side <= level:
                continue
            if side_albedo is None or mean_albedo is None:
                continue
            # The middle piece's level and albedo lie under the shoulder.
            shoulders.append(
                _Shoulder(
                    band=band,
                    outer_side=outer_side,
                    circle_km=circle,
                    tau=side - level,
                    level=level,
                    side_albedo=side_albedo,
                    middle_albedo=mean_albedo,
                    region_radius=beside,
                )
            )
        # Outer bands first, so that a nested band reads the level of the band around it.
        for band in sorted(members, key=_outer_first):
            sheet = level if band.parent is None else band.parent.level
            band.level = sheet
            kind = band.feature['kind']
            if kind == 'ringlet':
                excess, _deficit = _band_excess(radius, tau, band, sheet)
                band.feature['tau'] = excess
                over = _between(radius, band.inner, band.outer)
                band.albedo = _weighted_albedo(tau, albedo, over)
                band.level = sheet + excess
                continue
            children = [other for other in members if other.parent is band]
            inside = _between(
                radius,
                band.inner + band.reach_inner + _INTERIOR_MARGIN_KM,
                band.outer - band.reach_outer - _INTERIOR_MARGIN_KM,
            )
            # A nested band's material lies at its radius in the table, wherever the view
            # draws it.
            for child in children:
                inside &= ~_between(radius, *child.window)
            if int(inside.sum()) >= _MIN_INTERIOR_SAMPLES:
                depth = sheet - float(np.median(tau[inside]))
            else:
                _excess, depth = _band_excess(radius, tau, band, sheet)
            band.feature['tau'] = float(np.clip(depth, 0.0, sheet))
            band.level = sheet - band.feature['tau']
            # The gap removes the sheet's optical depth and leaves its albedo, so between
            # the gap's edges, each moved toward the gap's middle as far as it can stray
            # when drawn, the sheet takes the albedo of the material left in the gap.
            if inside.any():
                weighted = _weighted_albedo(tau, albedo, inside)
                interiors.append(
                    (
                        band.inner + band.drawn_inner,
                        band.outer - band.drawn_outer,
                        float(np.median(albedo[inside])) if weighted is None else weighted,
                    )
                )
        # A band whose optical depth is 0 passes its sheet's level to the bands inside it.
    steps = [
        radius_km
        for _low, start, end, _high, _levels, _albedos in sheets
        for radius_km in (start - _STEP_KM, start, end, end + _STEP_KM)
    ] + [
        radius_km
        for inner, outer, _albedo in interiors
        for radius_km in (inner - _STEP_KM, inner, outer, outer + _STEP_KM)
    ]
    # A table sample at the radius of a step is that step's sample.
    stepped = np.unique(np.concatenate([radius, steps]))
    filled = np.interp(stepped, radius, tau)
    filled_albedo = np.interp(stepped, radius, albedo)
    for low, start, end, high, levels, albedos in sheets:
        pieces = (
            (stepped >= low) & (stepped < start),
            (stepped >= start) & (stepped <= end),
            (stepped > end) & (stepped <= high),
        )
        for piece, piece_level, piece_albedo in zip(pieces, levels, albedos, strict=True):
            filled[piece] = piece_level
            if piece_albedo is not None:
                filled_albedo[piece] = piece_albedo
    for inner, outer, interior_albedo in interiors:
        filled_albedo[_between(stepped, inner, outer)] = interior_albedo
    return stepped, filled, filled_albedo, shoulders


def _bands_with_depth(
    profile: TauProfile, table: NDArrayFloatType, bands: list[_Band]
) -> tuple[
    list[_Band],
    list[_Band],
    tuple[NDArrayFloatType, NDArrayFloatType, NDArrayFloatType],
    list[_Shoulder],
]:
    """Read the bands from the table, keeping only those given an optical depth by it.

    A band whose optical depth reads as 0 is not drawn, so its window keeps the table.
    The other bands are then read again without it, since the clusters, the sheets'
    levels, and the parents change.  The reading repeats until every band left has an
    optical depth.  Each reading drops at least one band, so the readings end.

    Parameters:
        profile: The packaged table, whose radii and albedo are read.
        table: The table's optical depth, with the A ring's plateau in place.
        bands: The two-sided catalog bands of the drawn regions.

    Returns:
        The bands with an optical depth, each carrying its ``tau`` from the last reading.
        Then the bands without one.  Then the table's radii, optical depth, and albedo,
        with a sheet under each cluster of the bands kept.  Last, the shoulders of those
        clusters (:func:`_read_bands`).
    """
    kept = list(bands)
    flat: list[_Band] = []
    while True:
        _assign_parents(kept)
        stepped, filled, filled_albedo, shoulders = _read_bands(
            profile.radius_km, table, profile.albedo, kept
        )
        empty = [band for band in kept if not float(band.feature['tau']) > 0.0]
        if not empty:
            return kept, flat, (stepped, filled, filled_albedo), shoulders
        flat.extend(empty)
        kept = [band for band in kept if float(band.feature['tau']) > 0.0]


def _ringlet_albedos(
    profile: TauProfile,
    radius: NDArrayFloatType,
    tau: NDArrayFloatType,
    albedo: NDArrayFloatType,
    bands: Sequence[_Band],
) -> tuple[dict[int, float], list[_Band]]:
    """The albedo given to each ringlet, before its region's factor.

    The renderer gives a radius the mean of the albedos of the features there, weighted by
    their optical depths.  A gap lowers the optical depth but does not enter the weighted
    mean.  The weight under a ringlet therefore comes from its region's sheets, at their
    drawn depth and albedo, and from every ringlet that holds it.  A gap around it does
    not add to the weight.  The sheets' albedo steps at each end of a gap's interior
    (:func:`_read_bands`), so a ringlet beside a gap's edge reads the albedo outside the
    gap.  The ringlet's albedo is chosen so that the mean at its center is the table's
    albedo over the ringlet, or the region's albedo where the table is dark there.  When
    the table is too dark over a ringlet for any albedo of its own to bring the mean down
    to it, the ringlet is drawn with an albedo of 0.

    Parameters:
        profile: The packaged table, whose region albedos are read.
        radius: The sheets' radii, in km, as :func:`_read_bands` returns them.
        tau: The sheets' optical depth at those radii.
        albedo: The sheets' albedo at those radii.
        bands: The bands drawn, each with its ``tau`` and parent.

    Returns:
        Each ringlet's albedo, keyed by the ``id`` of its band, and the ringlets drawn
        with an albedo of 0.
    """
    albedos: dict[int, float] = {}
    dark: list[_Band] = []
    ringlets = [band for band in bands if band.feature['kind'] == 'ringlet']
    # Outer ringlets first, so that a nested one reads the albedo of each ringlet around it.
    for band in sorted(ringlets, key=_outer_first):
        center = 0.5 * (band.inner + band.outer)
        weight = float(np.interp(center, radius, tau))
        weighted = float(np.interp(center, radius, tau * albedo))
        holder = band.parent
        while holder is not None:
            if holder.feature['kind'] == 'ringlet':
                weight += float(holder.feature['tau'])
                weighted += float(holder.feature['tau']) * albedos[id(holder)]
            holder = holder.parent
        target = (
            band.albedo if band.albedo is not None else _region_albedo(profile, _region_at(center))
        )
        depth = float(band.feature['tau'])
        value = (target * (weight + depth) - weighted) / depth
        if value < 0.0:
            dark.append(band)
            value = 0.0
        albedos[id(band)] = value
    return albedos, dark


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
    hold_low: bool = False,
    hold_high: bool = False,
) -> list[dict[str, Any]]:
    """One region's sheets: envelopes that follow the table's optical depth and albedo.

    The renderer gives each feature a single albedo.  Where features overlap, it takes the
    mean of their albedos, weighted by optical depth.  The region is therefore drawn as
    two sheets over the same radii.  One carries the highest albedo over the sheet's
    radii, and the other the lowest.  At each radius, their optical depths add to the
    table's.  The split between them makes the weighted mean equal the table's albedo.  A
    region whose albedo varies by less than ``_ALBEDO_SPAN_FLOOR`` is drawn as one sheet.

    Parameters:
        radius: The table's radii, in km.
        tau: The table's optical depth.
        albedo: The table's albedo.
        region: The region's name.
        low: The sheet's inner radius, in km.
        high: The sheet's outer radius, in km.
        orbit: The envelope's orbit, whose semimajor axis is the radius from which the
            offsets are counted.
        factor: The region's brightness factor, which scales its albedo profile.
        hold_low: Whether the sheet inward of this one ends at ``low``.  The sheet's
            depth and albedo at ``low`` are then those of the table's first sample at or
            outward of ``low``, so the step between the two sheets lies at ``low``.  The
            default is False.
        hold_high: Whether the sheet outward of this one starts at ``high``.  The
            sheet's depth and albedo at ``high`` are then those of the table's last
            sample at or inward of ``high``.  The default is False.

    Returns:
        The sheets, the one at the higher albedo first.  The list is empty when the
        table's optical depth is 0 across the sheet.  It is also empty when the sheet has
        fewer than two distinct offsets at the four-decimal precision stored in the scene.
    """
    base = float(orbit['a_km'])
    inside = (radius > low) & (radius < high)
    radii = np.concatenate([[low], radius[inside], [high]])
    # The scene stores the profile's offsets to four decimals, and they must increase.
    # Points that round to the same offset are merged.  A table sample within 1e-4 km of a
    # sheet edge is one such case.
    offsets = [round(float(r) - base, 4) for r in radii]
    distinct = [0] + [i for i in range(1, len(radii)) if offsets[i] > offsets[i - 1]]
    radii = radii[distinct]
    offsets = [offsets[i] for i in distinct]
    if len(offsets) < 2:
        # The view overlaps the sheet by less than the stored precision of 1e-4 km.
        return []
    first = min(int(np.searchsorted(radius, radii[0], side='left')), radius.size - 1)
    last = max(int(np.searchsorted(radius, radii[-1], side='right')) - 1, 0)

    def at_radii(values: NDArrayFloatType) -> NDArrayFloatType:
        """The values at the sheet's radii, with each shared end held on its own side."""
        result: NDArrayFloatType = np.interp(radii, radius, values)
        if hold_low:
            result[0] = values[first]
        if hold_high:
            result[-1] = values[last]
        return result

    levels = at_radii(tau)
    if float(levels.max()) <= 0.0:
        return []
    # The extremes come from the albedo interpolated at the sheet's radii.  A sheet
    # narrower than the table's spacing, without a table sample inside it, then has them
    # too.
    edge_albedo = at_radii(albedo)[levels > 0.0]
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
        part_levels = at_radii(part)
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


def edge_radius_km(
    orbit: Mapping[str, Any], longitude: NDArrayFloatType, *, epoch: float, time: float
) -> NDArrayFloatType:
    """The radius of an edge drawn on an orbit, at longitudes in the scene's frame.

    The radius comes from the renderer's own function for an orbit's radius
    (:func:`~spindoctor.sim.shared.ring.compute_orbit_radii`), with the orbit's base
    ellipse and radial modes.  An inclination mode's height is left out.

    Parameters:
        orbit: The edge's orbit, in km and in the scene's longitudes.
        longitude: The longitudes, in radians, counted from the scene's longitude origin.
        epoch: The scene's ring epoch, in TDB seconds.
        time: The scene's time, in TDB seconds.

    Returns:
        The edge's radius at each longitude, in km.
    """
    parsed = parse(RingFeatureOrbit, dict(orbit), source='twin_rings')
    radii: NDArrayFloatType = np.asarray(
        compute_orbit_radii(
            np.asarray(longitude, dtype=np.float64),
            ring_orbit(parsed, km_per_pixel=1.0),
            epoch=epoch,
            time=time,
        ),
        dtype=np.float64,
    )
    return radii


def _orbit_in_scene_longitudes(orbit: Mapping[str, Any], origin_deg: float) -> dict[str, Any]:
    """An orbit with its longitudes and phases counted from the scene's longitude origin.

    The catalog writes a radial mode as ``cos(m (lam - peri))``, with the longitude
    ``lam`` counted from the ring frame's x axis.  In the scene's longitudes, the same
    mode has ``peri`` less the angle from that axis to the scene's origin.  The phase of a
    breathing mode, whose ``m`` is 0, is a phase in time, and it is kept as it is.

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
    light_time_s: float = 0.0,
    shadow_radii_km: tuple[float, float] | None = None,
    height_shift: tuple[float, float] = (0.0, 0.0),
) -> RingFeatures:
    """The ring features of a twin of Saturn's rings: region sheets and catalog features.

    The features draw the packaged table's rings with each catalog edge where the
    navigator's ring model predicts it.

    - Each region with a factor gets the sheets that follow the packaged table, with its
      albedo profile scaled by the factor (:func:`_sheet_features`).  A region without a
      factor is not drawn, and the catalog features in it are left out too.
    - Each catalog gap or ringlet with two edges is drawn at the catalog's orbits.  Inside
      its window, flat pieces replace the table (:func:`_read_bands`).  The window covers
      the feature's radii in the ring plane, where the table holds it, so the heights
      shown by a view near the ring plane do not widen it.
    - The middle piece is circular, and the edges are drawn where the catalog puts them.
      Where one side's level is above the middle piece's, a ringlet adds the difference
      between the middle piece's end and the drawn edge (:class:`_Shoulder`).  It is drawn
      when the side's region is drawn, at that region's factor.
    - The B ring's sheet ends on the circle inside the Huygens gap's inner edge.  The
      shoulder there carries the B ring's whole level, at the B ring's factor, up to the
      drawn edge.  The Cassini Division's sheet starts on the circle outside that edge,
      and a ringlet carries the Cassini Division's material from the drawn edge out to
      that circle.  The B ring's factor therefore reaches the drawn edge at every
      longitude, and :attr:`RingFeatures.b_ring_edge` carries that edge's orbit.
    - A gap or ringlet whose optical depth reads as 0 in the table is not drawn, and its
      window keeps the table (:func:`_bands_with_depth`).  So is one without a ring beside
      its window in the table.  A note lists each such gap or ringlet in the view.
    - Between a gap's edges, the sheet takes the albedo of the gap's interior, starting
      and ending as a step.
    - Each ringlet takes the albedo that makes the renderer's mean at its center the
      table's (:func:`_ringlet_albedos`).  A note lists each ringlet too dark to reach it.
    - The A ring's sheet starts on the orbit of the catalog's inner edge of the A ring,
      and the Cassini Division's sheet ends there.
    - The table alone draws each one-sided catalog edge other than the A ring's, at the
      table's own radius, and a note lists each such edge.

    Parameters:
        time: The scene's time, in TDB seconds, which picks the catalog's dated features.
        radii_km: The innermost and outermost ring-plane radius of the view, in km.  The
            features cover this span, widened by a quarter of its width plus 200 km, and
            extend to cover ``shadow_radii_km`` when it is given.  The notes list only the
            features in the widened view.
        factors: The brightness factor of each region to draw, by region name.  A factor
            scales the region's albedo profile.
        config: The configuration holding the ring catalog.
        catalog_longitude_deg: The longitude of the scene's origin in the catalog's frame,
            in degrees (:attr:`RingPlane.catalog_longitude_deg`).  It converts the
            catalog's phases into the scene's.  The default is 0.
        light_time_s: The light time from the rings to the camera, in seconds
            (:attr:`RingPlane.light_time_s`).  It moves the returned epoch later.  The
            scene's time less that epoch then advances the catalog's orbits to the light's
            departure from the rings.  The scene's time picks the dated features.  The
            default is 0.
        shadow_radii_km: The innermost and outermost ring-plane radius, in km, at which
            the sunlight reaching the planet's visible surface crosses the ring plane, or
            None, the default, when the planet is not in view.  The features cover the
            radii from the widened view to this span, widened by a quarter of its width
            plus 200 km, so that the rings cast their shadow on the planet.
        height_shift: The view's ``(p, q)`` (:meth:`RingPlane.height_shift`).  The renderer
            shows an inclination mode's height as a radial shift of the drawn edge.  The
            circles of the flat pieces follow that shift up to the window's margin of
            10 km.  The default of ``(0, 0)`` leaves the heights out.

    Returns:
        The features, the scene's ring epoch, the notes, and the regions that contribute
        to the features.
    """
    notes: list[str] = []
    profile = load_saturn_tau()
    span = radii_km[1] - radii_km[0]
    margin = 0.25 * span + 200.0
    wanted = (
        max(PROFILE_RADII_KM[0], radii_km[0] - margin),
        min(PROFILE_RADII_KM[1], radii_km[1] + margin),
    )
    # The span covered by the features runs from the view's span to the span where the
    # sunlight reaching the planet crosses the rings, each widened by its margin.
    covered = wanted
    if shadow_radii_km is not None:
        shadow_margin = 0.25 * (shadow_radii_km[1] - shadow_radii_km[0]) + 200.0
        covered = (
            max(PROFILE_RADII_KM[0], min(wanted[0], shadow_radii_km[0] - shadow_margin)),
            min(PROFILE_RADII_KM[1], max(wanted[1], shadow_radii_km[1] + shadow_margin)),
        )
    catalog = catalog_ring_features(
        'SATURN',
        time=time,
        ringlet_tau=1.0,
        gap_tau=1.0,
        edge_tau=1.0,
        navigable=False,
        radii_km=(covered[0] - 500.0, covered[1] + 500.0),
        config=config,
    )
    catalog_features = [dict(feature) for feature in catalog.features]
    if catalog_longitude_deg != 0.0:
        for feature in catalog_features:
            for key in ('orbit', 'outer_orbit'):
                if key in feature:
                    feature[key] = _orbit_in_scene_longitudes(feature[key], catalog_longitude_deg)
    # Only a band whose feature is drawn replaces the table, and the table stays beside an
    # omitted band.  The Huygens gap is one such band when the Cassini Division is not
    # drawn, and its window reaches into the B ring.
    bands = [
        band
        for band in _two_sided_bands(catalog_features, height_shift=height_shift)
        if _region_at(0.5 * (band.inner + band.outer)) in factors
    ]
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
    bands, flat, stepped, shoulders = _bands_with_depth(profile, table, bands)
    for band in flat:
        center = 0.5 * (band.inner + band.outer)
        if not wanted[0] <= center <= wanted[1]:
            continue
        if band.baseline:
            notes.append(
                f'catalog {band.feature["kind"]} {band.feature["name"]} has no optical depth '
                'of its own in the profile, and the profile alone draws it'
            )
        else:
            notes.append(
                f'catalog {band.feature["kind"]} {band.feature["name"]} has no ring beside it '
                'in the profile to read its level from, and the profile alone draws it'
            )
    drawn: list[dict[str, Any]] = []
    contributing = {_region_at(0.5 * (band.inner + band.outer)) for band in bands}
    spans = dict(SATURN_RING_REGIONS)
    # The B ring's outer edge is eccentric.  The Huygens gap's cluster starts its middle
    # piece on a circle inward of that edge, and the shoulder carries the B ring from the
    # circle out to the edge as drawn.  The B ring's sheet therefore ends on that circle,
    # and the shoulder takes the B ring's whole level and factor, so the B ring's
    # material and factor reach the drawn edge at every longitude.  The Cassini
    # Division's sheet starts on the far circle, outward of the edge, and a ringlet
    # carries the middle piece from the drawn edge out to that circle at the Cassini
    # Division's factor.
    b_shoulder = next(
        (
            shoulder
            for shoulder in shoulders
            if shoulder.band.feature['name'] == _B_RING_OUTER_GAP and not shoulder.outer_side
        ),
        None,
    )
    if b_shoulder is not None:
        spans['B'] = (spans['B'][0], b_shoulder.circle_km)
        spans['CD'] = (b_shoulder.far_km, spans['CD'][1])
    for region, (region_low, region_high) in spans.items():
        if region not in factors:
            continue
        orbit: dict[str, Any] = {}
        shared_low = shared_high = False
        if region == 'A' and anchor is not None:
            orbit = dict(anchor['orbit'])
            region_low = float(orbit['a_km'])
            shared_low = region_low >= covered[0]
        elif region == 'CD' and anchor is not None:
            # The Cassini Division's sheet ends where the A ring's starts, on the
            # catalog's radius, so every radius between them has an optical depth.
            # Each sheet takes its own side's depth there, so the step is on that radius
            # though it falls between two table samples.
            region_high = float(anchor['orbit']['a_km'])
            shared_high = region_high <= covered[1]
        low = max(region_low, covered[0])
        high = min(region_high, covered[1])
        if low >= high:
            continue
        if not orbit:
            orbit = {'a_km': low}
        sheets = _sheet_features(
            *stepped,
            region=region,
            low=low,
            high=high,
            orbit=orbit,
            factor=factors[region],
            hold_low=shared_low,
            hold_high=shared_high,
        )
        if sheets:
            contributing.add(region)
        drawn.extend(sheets)
    ringlet_albedos, dark = _ringlet_albedos(profile, *stepped, bands)
    for band in dark:
        center = 0.5 * (band.inner + band.outer)
        if wanted[0] <= center <= wanted[1]:
            notes.append(
                f'catalog ringlet {band.feature["name"]} is darker in the profile than the '
                'features under it allow at any albedo of its own, so it is drawn with an '
                'albedo of 0'
            )
    for band in bands:
        feature = band.feature
        band_region = _region_at(0.5 * (band.inner + band.outer))
        entry = {key: value for key, value in feature.items() if key != 'declared_orbit_sigma'}
        base_albedo = ringlet_albedos.get(
            id(band),
            band.albedo if band.albedo is not None else _region_albedo(profile, band_region),
        )
        entry['albedo'] = float(factors[cast(str, band_region)] * base_albedo)
        drawn.append(entry)
    for shoulder in shoulders:
        if shoulder is b_shoulder:
            if 'B' in factors:
                drawn.append(shoulder.alone(factors['B']))
            floor = shoulder.floor(factors['CD'])
            if floor is not None:
                drawn.append(floor)
            continue
        shoulder_region = _region_in(spans, shoulder.region_radius)
        if shoulder_region in factors:
            factor = factors[cast(str, shoulder_region)]
            middle = factors.get(cast(str, _region_in(spans, shoulder.middle_radius)), factor)
            drawn.append(shoulder.entry(factor, middle))
    for feature in catalog_features:
        center = float(feature['orbit']['a_km'])
        if feature['kind'] == 'edge' and feature['name'] != _A_RING_INNER_EDGE:
            edge_region = _region_at(center)
            if edge_region in factors and wanted[0] <= center <= wanted[1]:
                notes.append(
                    f'catalog edge {feature["name"]} has one side only, and the profile alone '
                    'draws it'
                )
    b_ring_edge = None
    if b_shoulder is not None and {'B', 'CD'} <= set(factors):
        b_ring_edge = dict(b_shoulder.band.feature['orbit'])
    return RingFeatures(
        features=drawn,
        ring_epoch=catalog.ring_epoch + light_time_s,
        notes=notes,
        regions=tuple(region for region in SATURN_RING_REGIONS if region in contributing),
        b_ring_edge=b_ring_edge,
    )


#: The inner edge of Saturn's D ring and the outer limit of its F ring, in km, from oops's
#: ``SATURN_D_RING`` and ``SATURN_F_RING_LIMIT`` constants.  The twin's list of undrawn
#: rings covers the radii between them and beyond them.
SATURN_D_RING_INNER_KM = 66900.0
SATURN_F_RING_LIMIT_KM = 140612.0

#: The radial spans of Saturn's G ring and E ring, in km, from NASA's Saturnian Rings
#: Fact Sheet (nssdc.gsfc.nasa.gov/planetary/factsheet/satringfact.html).  Oops has no
#: constant for either ring.
SATURN_G_RING_KM = (166000.0, 173000.0)
SATURN_E_RING_KM = (180000.0, 480000.0)


def undrawn_rings(
    radii_km: NDArrayFloatType,
    *,
    drawn: Sequence[str],
    reasons: Mapping[str, str],
) -> list[str]:
    """List the parts of Saturn's rings that are in view and not drawn, one line each.

    Parameters:
        radii_km: The ring-plane radii of the frame's sampled pixels, in km.
        drawn: The regions drawn in the twin.
        reasons: The reason each undrawn region is left out, by region name.

    Returns:
        One line for each of these parts of the rings in view.  The first is the D ring,
        from its inner edge to the table's first radius.  The next is each undrawn region
        of the main rings.  The next is the span from the A ring's outer edge to the F
        ring's outer limit, which holds the F ring.  The last two are the G ring and the E
        ring, each over its own span.  Each part is checked on its own, so a frame aimed
        at the G ring alone lists the G ring.  Each line needs a radius inside its own
        span, so a radius far beyond the E ring is left out.
    """
    radii = np.asarray(radii_km, dtype=np.float64)

    def in_view(low: float, high: float) -> bool:
        return bool(((radii >= low) & (radii < high)).any())

    lines: list[str] = []
    if in_view(SATURN_D_RING_INNER_KM, PROFILE_RADII_KM[0]):
        lines.append(
            f'the D ring ({SATURN_D_RING_INNER_KM:,.0f} to {PROFILE_RADII_KM[0]:,.0f} km, '
            'where the table starts)'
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
    for name, (low, high) in (('G', SATURN_G_RING_KM), ('E', SATURN_E_RING_KM)):
        if in_view(low, high + 1.0):
            lines.append(f'the {name} ring ({low:,.0f} to {high:,.0f} km)')
    return lines
