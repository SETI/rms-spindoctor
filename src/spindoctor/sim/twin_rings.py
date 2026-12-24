"""The rings of a simulated twin of a real frame.

A twin of a frame that shows Saturn's rings draws them from three things:

- the ring plane of the real observation (see :func:`ring_plane_geometry`),
- a radial effective optical depth of the main rings, derived from the Voyager ISS radial
  profiles and packaged with the simulator (:func:`load_saturn_tau`), and
- the navigator's own ring catalog, whose gaps, ringlets, and edges draw the sharp
  features where production predicts them.

The packaged profile is the effective normal optical depth at each radius of the lit and
the dark Voyager profile together, so that the renderer's photometry gives both measured
brightnesses at each profile's own geometry.  It holds no brightness, which a twin takes
from the real frame (see :mod:`spindoctor.sim.twin_ring_brightness`).
``util/ring_profiles/derive_saturn_tau.py`` builds the table from the volume.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np

from spindoctor.obs.sim_real_frame import FlatCamera
from spindoctor.support.types import NDArrayFloatType

__all__ = [
    'RING_DATA_DIR',
    'SATURN_RING_REGIONS',
    'SATURN_TAU_FILE',
    'RingPlane',
    'TauProfile',
    'load_saturn_tau',
    'ring_plane_geometry',
    'ring_planet_entry',
    'ring_system_entry',
]

#: The directory of the simulator's packaged ring data.
RING_DATA_DIR = Path(__file__).resolve().parent / 'ring_data'

#: The packaged Saturn optical-depth table.
SATURN_TAU_FILE = RING_DATA_DIR / 'saturn_voyager_tau_4km.csv'

_TABLE_HEADER = 'radius_km,tau'

# Below this cosine the opening angle is within a nanoradian of face-on.
_FACE_ON_COS = 1.0e-9

#: The radial regions of Saturn's main rings that a twin gives one brightness each, in km
#: from the planet's center: name and ``(inner, outer)`` radius.  The inner end of the C ring
#: is the profile's own.  The C and B rings meet at oops's ``SATURN_C_RING`` /
#: ``SATURN_B_RING`` boundary, and the B ring ends at oops's ``SATURN_B_RING`` outer radius,
#: since the navigator's ring catalog has neither edge.  The inner edge of the A ring is the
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
    """A radial effective optical-depth table.

    Parameters:
        radius_km: The sample radii, increasing, in km from the planet's center.
        tau: The effective normal optical depth at each radius.
    """

    radius_km: NDArrayFloatType
    tau: NDArrayFloatType


@functools.cache
def load_saturn_tau() -> TauProfile:
    """The packaged Saturn optical-depth table.

    Returns:
        The table, at the 4 km sampling of the Voyager profiles it comes from.
    """
    lines = [
        line
        for line in SATURN_TAU_FILE.read_text().splitlines()
        if not line.startswith('#') and line != _TABLE_HEADER
    ]
    table = np.loadtxt(lines, delimiter=',', dtype=np.float64)
    return TauProfile(radius_km=table[:, 0].copy(), tau=table[:, 1].copy())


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
    """

    planet: str
    center_v: float
    center_u: float
    range_km: float
    opening_deg: float
    node_deg: float


def ring_plane_geometry(
    center_km: NDArrayFloatType, pole: NDArrayFloatType, *, flat: FlatCamera, planet: str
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

    Returns:
        The ring plane.
    """
    center = np.asarray(center_km, dtype=np.float64)
    distance = float(np.linalg.norm(center))
    sight = center / distance
    unit_pole = np.asarray(pole, dtype=np.float64) / float(np.linalg.norm(pole))
    sin_opening = float(np.clip(-unit_pole @ sight, -1.0, 1.0))
    cos_opening = math.sqrt(1.0 - sin_opening * sin_opening)
    v, u = (float(value) for value in flat.flat_from_los(center))
    if cos_opening < _FACE_ON_COS:
        # Face on, the node has no direction; the scene's default of 0 draws the same plane.
        node = 0.0
    else:
        up = (unit_pole + sin_opening * sight) / cos_opening
        axis_x = np.cross(sight, up)
        node = math.degrees(
            math.atan2(
                -(axis_x[1] - axis_x[2] * sight[1] / sight[2]),
                axis_x[0] - axis_x[2] * sight[0] / sight[2],
            )
        )
    return RingPlane(
        planet=planet.upper(),
        center_v=v,
        center_u=u,
        range_km=distance,
        opening_deg=math.degrees(math.asin(sin_opening)),
        node_deg=node,
    )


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
        semi_c_px=entry['semi_b_px'],
    )
    entry.pop('sub_observer_lon_deg', None)
    return entry
