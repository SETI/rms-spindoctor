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
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from spindoctor.support.types import NDArrayFloatType

__all__ = [
    'RING_DATA_DIR',
    'SATURN_RING_REGIONS',
    'SATURN_TAU_FILE',
    'TauProfile',
    'load_saturn_tau',
]

#: The directory of the simulator's packaged ring data.
RING_DATA_DIR = Path(__file__).resolve().parent / 'ring_data'

#: The packaged Saturn optical-depth table.
SATURN_TAU_FILE = RING_DATA_DIR / 'saturn_voyager_tau_4km.csv'

_TABLE_HEADER = 'radius_km,tau'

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
