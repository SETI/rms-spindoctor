"""The rings of a simulated twin of a real frame.

A twin of a frame that shows Saturn's rings draws them from three things:

- the ring plane of the real observation (see :mod:`spindoctor.sim.twin_ring_plane`),
- a radial effective optical depth and effective albedo of the main rings, derived
  from the Voyager ISS radial profiles and packaged with the simulator
  (:func:`load_saturn_tau`), and
- the navigator's own ring catalog, whose gaps, ringlets, and eccentric edges are drawn
  where the production ring model predicts them.

The packaged table holds an effective normal optical depth and an effective albedo at each
radius.  The pair is chosen so that the renderer's photometry reproduces both the
lit-face and the unlit-face Voyager brightness, each at its own profile's geometry.  The
effective albedo is the renderer's ring albedo.  It absorbs the brightness that the
single-scattering photometry does not model, so it can exceed 1.
``util/ring_profiles/derive_saturn_tau.py`` builds the table from the Voyager volume.

Each radius of the drawn rings is drawn by one feature at most
(:func:`ring_features_for_view`):

- Each catalog gap or ringlet that has two edges and does not lie inside another is a
  band.  Its window covers its radii, widened by the reach of its edges in the ring plane
  and a margin of 10 km, twice the profile's resolution.  The table holds the band at its
  radii, blurred by that resolution, so the window takes the band out of the table.
- The sheet is the table with each band's window cut out.  Each region is drawn as its
  own span of the sheet (:func:`_sheet_features`).
- A band draws three pieces.  An inner side ringlet runs from the window's inner circle
  out to the band's inner edge as the catalog draws it, at the table's level and albedo
  on that circle.  The interior runs from the inner edge to the outer edge.  An outer side
  ringlet runs from the outer edge out to the window's outer circle.  An eccentric edge is
  therefore drawn where the catalog puts it at every longitude.
- A catalog ringlet that lies inside a band splits the band's interior, and it is drawn
  between its own two edges.

The interior takes the table's median over the band's radii, inside its edges by their
reach and by twice the profile's resolution, and outside the window of each ringlet inside
the band.  When those radii hold fewer than 3 of the table's samples, a gap takes the
table's lowest sample between its edges, and a ringlet keeps the table's equivalent width
(:func:`_level_and_albedo`).  Each piece takes the table's albedo times the brightness
factor of the region that holds it, measured on the real frame (see
:mod:`spindoctor.sim.twin_ring_brightness`).  A side ringlet belongs to the region that
holds its circle, and an interior to the region that holds the band's middle.

The renderer gives each feature a single albedo.  Where features overlap, it takes the
mean of their albedos, weighted by optical depth.  A region's span of the sheet is
therefore drawn as two envelopes over the same radii.  One carries the highest albedo over
its radii, and the other the lowest.  At each radius, the sheet's optical depth is split
between them so that the weighted mean equals the table's albedo.
"""

from __future__ import annotations

import copy
import functools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from oops.body import SATURN_D_RING, SATURN_F_RING_LIMIT

from spindoctor.config import Config
from spindoctor.sim.scene.ring_catalog import catalog_ring_features
from spindoctor.sim.shared.ring_layout import ENVELOPE_STEP_KM
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType

__all__ = [
    'RING_DATA_DIR',
    'SATURN_RING_REGIONS',
    'SATURN_TAU_FILE',
    'RingFeatures',
    'SideRinglet',
    'TauProfile',
    'load_saturn_tau',
    'ring_features_for_view',
    'undrawn_rings',
]

#: The directory of the simulator's packaged ring data.
RING_DATA_DIR = Path(__file__).resolve().parent / 'ring_data'

#: The packaged Saturn optical-depth and albedo table.
SATURN_TAU_FILE = RING_DATA_DIR / 'saturn_voyager_tau_4km.csv'

_TABLE_HEADER = 'radius_km,tau,albedo'

# The radial resolution of the Voyager profile behind the table, in km.
_RESOLUTION_KM = 5.0
# A band's window reaches this far, in km, past its edges and their reach in the ring
# plane, so that it takes the band's blurred copy out of the table.
_WINDOW_MARGIN_KM = 2.0 * _RESOLUTION_KM
# A band's interior starts this far, in km, inside its edges and their reach.
_INTERIOR_MARGIN_KM = 2.0 * _RESOLUTION_KM
# A gap whose interior has fewer table samples than this takes the table's lowest sample
# between its edges.  A ringlet whose interior has fewer keeps the table's equivalent
# width.
_MIN_INTERIOR_SAMPLES = 3
# That equivalent width is read over the ringlet widened by its edges' reach and by this
# many km on each side.
_EXCESS_MARGIN_KM = 15.0
# The width of the step at each end of a window in the sheet, in km.  It is a tenth of the
# longest stretch drawn by the renderer as a jump.  It is wider than the 1e-4 km to which
# the scene stores a profile's offsets, so the two sides of a step stay distinct points.
_STEP_KM = 0.1 * ENVELOPE_STEP_KM
# The floor on the spread of a span's albedos when the depth is shared between its two
# envelopes, so that a span of one albedo does not divide by zero.  Such a span gives all
# of its depth to the lower envelope.
_MIN_ALBEDO_SPREAD = 1.0e-30
# The features cover the view widened on each side by this fraction of its width plus
# _VIEW_MARGIN_KM, so that the rings reach past the frame's corners.
_VIEW_MARGIN_FRACTION = 0.25
_VIEW_MARGIN_KM = 200.0
# The catalog is read this far past the covered radii, in km.  A feature is read only when
# every edge lies in the radii read, so the margin keeps a band that crosses either end.
_CATALOG_MARGIN_KM = 500.0

#: The radial regions of Saturn's main rings, each drawn at its own brightness factor in a
#: twin.  Each entry maps a region's name to its ``(inner, outer)`` radius, in km from the
#: planet's center.  The C ring starts at the profile's first radius.  The C and B rings
#: meet at oops's boundary between ``SATURN_C_RING`` and ``SATURN_B_RING``, and the B ring
#: ends at the outer radius of oops's ``SATURN_B_RING``.  The A ring's inner edge is the
#: catalog's ``a_ring_inner_edge``.  Its outer edge is the outer edge of the catalog's
#: ringlet outside the Keeler gap, in the entry dated 2006 to 2009.  At each of the four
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
        radius_km: The sample radii, increasing and evenly spaced, in km from the planet's
            center.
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
class SideRinglet:
    """A side ringlet drawn by a twin: the table's level beside a band's edge.

    Parameters:
        region: The region whose brightness factor the ringlet takes.
        entry: The ringlet's ``ring_system.features`` entry, without its albedo.  Its
            orbits are in km and in the scene's longitudes.
    """

    region: str
    entry: dict[str, Any]


@dataclass(frozen=True)
class RingFeatures:
    """The ring features drawn by a twin for a view of Saturn's rings.

    Parameters:
        features: The ``ring_system.features`` entries in km: each region's span of the
            sheet, and each band's ringlets.
        ring_epoch: The scene's ``ring_epoch``, in TDB seconds: the catalog's epoch plus the
            light time from the ring center to the camera.  The renderer advances each
            orbit from this epoch to the scene's time.  Each orbit is then the catalog's
            at the light's departure from the rings, as evaluated by the production ring
            model.
        notes: What the features leave out of the catalog, one line each.
        windows: The window of each band, ``(inner, outer)`` in km, in increasing order.
        sides: The side ringlets among the features.  Each takes the table's level and
            its region's factor, as the sheet does.
    """

    features: list[dict[str, Any]]
    ring_epoch: float
    notes: list[str]
    windows: list[tuple[float, float]]
    sides: list[SideRinglet]


@dataclass(frozen=True)
class _Band:
    """A catalog gap or ringlet with two edges.

    Parameters:
        feature: The feature's scene entry.
        inner: The inner edge's semimajor axis, in km.
        outer: The outer edge's semimajor axis, in km.
        reach_inner: How far the inner edge's radius can stray from ``inner`` in the ring
            plane, in km, its declared uncertainty included.
        reach_outer: The same reach of the outer edge, in km.
        children: The catalog ringlets inside the band, in increasing radius.
    """

    feature: dict[str, Any]
    inner: float
    outer: float
    reach_inner: float
    reach_outer: float
    children: tuple[_Band, ...] = ()

    @property
    def window(self) -> tuple[float, float]:
        """The radii taken out of the table by the band: its radii, widened by its
        edges' reach and the margin."""
        return (
            self.inner - self.reach_inner - _WINDOW_MARGIN_KM,
            self.outer + self.reach_outer + _WINDOW_MARGIN_KM,
        )

    @property
    def middle(self) -> float:
        """The radius halfway between the band's edges, in km."""
        return 0.5 * (self.inner + self.outer)


def _orbit_reach_km(orbit: Mapping[str, Any], sigma_km: float) -> float:
    """How far an edge's radius can stray from its semimajor axis in the ring plane, in km.

    Parameters:
        orbit: The edge's ``orbit`` block in km.
        sigma_km: The edge's declared uncertainty in ``a``.

    Returns:
        The sum of the eccentric term ``a e``, the amplitudes of every radial mode, and
        the uncertainty.
    """
    modes = orbit.get('modes') or ()
    return (
        abs(float(orbit.get('ae_km') or 0.0))
        + sum(abs(float(mode['amp_km'])) for mode in modes)
        + sigma_km
    )


def _catalog_bands(features: Sequence[dict[str, Any]]) -> list[_Band]:
    """The bands of the catalog's features, each holding the ringlets inside it.

    A gap or ringlet with two edges is a band.  One whose radii lie inside another's is
    that band's child.  The packaged catalog nests one level deep, and the windows of its
    bands do not overlap, as a test checks.

    Parameters:
        features: The catalog's features.

    Returns:
        The bands that do not lie inside another, in increasing radius.
    """
    bands = []
    for feature in features:
        outer = feature.get('outer_orbit')
        if feature['kind'] not in ('gap', 'ringlet') or outer is None:
            continue
        sigma = feature.get('declared_orbit_sigma') or {}
        bands.append(
            _Band(
                feature=feature,
                inner=float(feature['orbit']['a_km']),
                outer=float(outer['a_km']),
                reach_inner=_orbit_reach_km(feature['orbit'], float(sigma.get('sigma_a_km', 0.0))),
                reach_outer=_orbit_reach_km(
                    outer, float((sigma.get('outer_orbit') or {}).get('sigma_a_km', 0.0))
                ),
            )
        )

    def held_by(band: _Band) -> list[_Band]:
        return sorted(
            (
                other
                for other in bands
                if other is not band and band.inner <= other.inner and other.outer <= band.outer
            ),
            key=lambda other: other.inner,
        )

    held = {id(child) for band in bands for child in held_by(band)}
    return sorted(
        (replace(band, children=tuple(held_by(band))) for band in bands if id(band) not in held),
        key=lambda band: band.inner,
    )


def _region_at(radius: float) -> str | None:
    """The region of the main rings that holds a radius, or None."""
    return next(
        (name for name, (low, high) in SATURN_RING_REGIONS.items() if low <= radius < high), None
    )


def _albedo(profile: TauProfile, inside: NDArrayBoolType) -> float:
    """The table's albedo over the samples ``inside``, weighted by optical depth.

    Where those samples have no optical depth, it is their median albedo.
    """
    weight = float(np.sum(profile.tau[inside]))
    if weight <= 0.0:
        return float(np.median(profile.albedo[inside]))
    return float(np.sum(profile.tau[inside] * profile.albedo[inside]) / weight)


def _between(radius: NDArrayFloatType, low: float, high: float) -> NDArrayBoolType:
    """The radii between two radii, both ends included."""
    return (radius >= low) & (radius <= high)


def _level_and_albedo(
    profile: TauProfile,
    band: _Band,
    baseline: float,
    *,
    within: tuple[float, float] = (-np.inf, np.inf),
) -> tuple[float, float]:
    """A band's interior optical depth and albedo, read from the table.

    The interior lies inside the band's edges by their reach and twice the profile's
    resolution, and it leaves out the window of each child.  When it holds at least 3
    samples, the band takes the table's median optical depth and weighted albedo there.

    A gap whose interior holds fewer than 3 samples takes the optical depth and albedo of
    the table's lowest sample between its edges.  Its interior is that small when its
    edges' reach and the margin of twice the profile's resolution inside each edge, or the
    window of a child, take up most of its radii.  Most samples between its edges then lie
    near an edge, where the profile's resolution mixes in the ring beside the gap, or
    inside a child's window.  The gap's own level is therefore at most the lowest
    sample's.  A gap narrower than the table's 4 km step may lie between two samples.  It
    then takes the table's values interpolated at whichever of its two edges has the lower
    optical depth.

    A ringlet whose interior holds fewer than 3 samples keeps the table's equivalent width
    over its span.  The span is the ringlet widened by its edges' reach and 15 km on each
    side.  The reach covers every radius taken by an edge, so the span holds the ringlet
    at the longitude where the Voyager profile crossed it.  The ringlet's depth is the
    baseline plus the table's area above the baseline over the span, spread over the
    ringlet's width, and its albedo is the table's over the span.

    Parameters:
        profile: The packaged table.
        band: The band.
        baseline: The level around the band: the mean of its side ringlets' levels, or for
            a child, its parent's interior level.
        within: The radii, in km, to which the span is cut.  A child's span is cut to its
            parent's edges less their reach, so that it leaves out the parent's edges.
            The default leaves the span whole.

    Returns:
        The interior's optical depth, at least 0, and its albedo.
    """
    radius = profile.radius_km
    inside = _between(
        radius,
        band.inner + band.reach_inner + _INTERIOR_MARGIN_KM,
        band.outer - band.reach_outer - _INTERIOR_MARGIN_KM,
    )
    for child in band.children:
        inside &= ~_between(radius, *child.window)
    if int(inside.sum()) >= _MIN_INTERIOR_SAMPLES:
        return float(np.median(profile.tau[inside])), _albedo(profile, inside)
    if band.feature['kind'] == 'gap':
        between = np.flatnonzero(_between(radius, band.inner, band.outer))
        if between.size == 0:
            return min(
                (
                    float(np.interp(edge, radius, profile.tau)),
                    float(np.interp(edge, radius, profile.albedo)),
                )
                for edge in (band.inner, band.outer)
            )
        lowest = int(between[np.argmin(profile.tau[between])])
        return float(profile.tau[lowest]), float(profile.albedo[lowest])
    span = _between(
        radius,
        max(band.inner - band.reach_inner - _EXCESS_MARGIN_KM, within[0]),
        min(band.outer + band.reach_outer + _EXCESS_MARGIN_KM, within[1]),
    )
    area = float(np.sum(profile.tau[span] - baseline)) * float(radius[1] - radius[0])
    return max(baseline + area / (band.outer - band.inner), 0.0), _albedo(profile, span)


@dataclass(frozen=True)
class _Piece:
    """A feature of the twin's rings before its region's brightness factor.

    Parameters:
        region: The region whose factor scales the piece's albedo.
        entry: The feature's scene entry, without its albedo.
        albedo: The table's albedo for the feature.
        side: Whether the piece is a band's side ringlet.
    """

    region: str
    entry: dict[str, Any]
    albedo: float
    side: bool = False


def _ringlet(
    name: str,
    inner: Mapping[str, Any],
    outer: Mapping[str, Any],
    level: float,
    albedo: float,
    *,
    region: str | None,
    side: bool = False,
) -> list[_Piece]:
    """A ringlet piece between two orbits, or none when its optical depth is 0 or no region
    holds it.

    Parameters:
        name: The ringlet's name.
        inner: The inner orbit, in km and in the scene's longitudes.
        outer: The outer orbit.
        level: The optical depth.
        albedo: The table's albedo.
        region: The region that holds the ringlet, or None outside the main rings.
        side: Whether the ringlet is a band's side ringlet.  The default is False.

    Returns:
        The piece in a list, or an empty list.
    """
    if level <= 0.0 or region is None:
        return []
    entry = {
        'kind': 'ringlet',
        'name': name,
        'navigable': False,
        'tau': level,
        'orbit': dict(inner),
        'outer_orbit': dict(outer),
    }
    return [_Piece(region=region, entry=entry, albedo=albedo, side=side)]


def _band_pieces(profile: TauProfile, band: _Band) -> list[_Piece]:
    """The ringlets that draw a band: its two side ringlets, its interior, and its children.

    Each side ringlet takes the table's level and albedo on its window's circle, where the
    sheet ends.  The interior runs from the band's inner orbit to its outer orbit, split
    by each child, which runs between its own orbits.

    Parameters:
        profile: The packaged table.
        band: The band.

    Returns:
        The pieces, from the inner side ringlet outward.
    """
    feature = band.feature
    name = feature['name']
    low, high = band.window
    sides = [
        (
            float(np.interp(radius, profile.radius_km, profile.tau)),
            float(np.interp(radius, profile.radius_km, profile.albedo)),
        )
        for radius in (low, high)
    ]
    level, albedo = _level_and_albedo(profile, band, 0.5 * (sides[0][0] + sides[1][0]))
    pieces = _ringlet(
        f'{name}-INNER',
        {'a_km': low},
        feature['orbit'],
        *sides[0],
        region=_region_at(low),
        side=True,
    )
    edges = [feature['orbit']]
    for child in band.children:
        edges += [child.feature['orbit'], child.feature['outer_orbit']]
    edges.append(feature['outer_orbit'])
    # The scene wants each feature's name to be its own, so a split interior numbers its
    # parts.
    parts = len(edges) // 2
    for part in range(parts):
        pieces += _ringlet(
            name if parts == 1 else f'{name}-{part + 1}',
            edges[2 * part],
            edges[2 * part + 1],
            level,
            albedo,
            region=_region_at(band.middle),
        )
    for child in band.children:
        pieces += _ringlet(
            child.feature['name'],
            child.feature['orbit'],
            child.feature['outer_orbit'],
            *_level_and_albedo(
                profile,
                child,
                level,
                within=(band.inner + band.reach_inner, band.outer - band.reach_outer),
            ),
            region=_region_at(child.middle),
        )
    pieces += _ringlet(
        f'{name}-OUTER',
        feature['outer_orbit'],
        {'a_km': high},
        *sides[1],
        region=_region_at(high),
        side=True,
    )
    return pieces


def _sheet_features(
    radius: NDArrayFloatType,
    tau: NDArrayFloatType,
    albedo: NDArrayFloatType,
    *,
    region: str,
    low: float,
    high: float,
) -> list[_Piece]:
    """One region's span of the sheet: two envelopes that carry its depth and albedo.

    The renderer gives each feature a single albedo.  Where features overlap, it takes the
    mean of their albedos, weighted by optical depth.  The span is therefore drawn as two
    envelopes over the same radii.  One carries the highest albedo over the span's radii
    where the sheet has optical depth, and the other the lowest.  At each radius, their
    optical depths add to the sheet's.  The split between them makes the weighted mean
    equal the sheet's albedo.

    Parameters:
        radius: The sheet's radii, in km.
        tau: The sheet's optical depth.
        albedo: The sheet's albedo.
        region: The region's name.
        low: The span's inner radius, in km, from which the profile's offsets count.
        high: The span's outer radius, in km.

    Returns:
        The envelopes that have optical depth, the one at the higher albedo first.
    """
    inside = (radius > low) & (radius < high)
    radii = np.concatenate([[low], radius[inside], [high]])
    # The scene stores the profile's offsets to four decimals, and they must increase.
    # Points that round to the same offset, such as a table sample within 1e-4 km of a
    # step, are merged.
    offsets = [round(float(r) - low, 4) for r in radii]
    distinct = [0] + [i for i in range(1, len(radii)) if offsets[i] > offsets[i - 1]]
    radii = radii[distinct]
    offsets = [offsets[i] for i in distinct]
    levels = np.interp(radii, radius, tau)
    span_albedo = np.interp(radii, radius, albedo)[levels > 0.0]
    if not span_albedo.size:
        return []
    top, bottom = float(span_albedo.max()), float(span_albedo.min())
    share = np.clip((albedo - bottom) / max(top - bottom, _MIN_ALBEDO_SPREAD), 0.0, 1.0)
    pieces = []
    for name, part, value in (
        (f'SHEET-{region}', tau * share, top),
        (f'SHEET-{region}-LOW', tau * (1.0 - share), bottom),
    ):
        part_levels = np.interp(radii, radius, part)
        if float(part_levels.max()) <= 0.0:
            continue
        entry = {
            'kind': 'envelope',
            'name': name,
            'tau': float(part_levels.max()),
            'orbit': {'a_km': low},
            'profile': [
                {'offset_km': offset, 'level': float(f'{level:.6g}')}
                for offset, level in zip(offsets, part_levels, strict=True)
            ],
        }
        pieces.append(_Piece(region=region, entry=entry, albedo=value))
    return pieces


def _sheet(
    profile: TauProfile, windows: Sequence[tuple[float, float]]
) -> tuple[NDArrayFloatType, NDArrayFloatType, NDArrayFloatType]:
    """The table with each window cut out.

    Each window's ends are drawn as steps: the samples at a window's circles keep the
    table's values, and samples 1e-3 km inside them (``_STEP_KM``) have no optical depth.

    Parameters:
        profile: The packaged table.
        windows: The bands' windows, in km.

    Returns:
        The sheet's radii, optical depth, and albedo.
    """
    steps = [
        radius for low, high in windows for radius in (low, low + _STEP_KM, high - _STEP_KM, high)
    ]
    radius = np.unique(np.concatenate([profile.radius_km, steps]))
    tau = np.interp(radius, profile.radius_km, profile.tau)
    for low, high in windows:
        tau[(radius > low) & (radius < high)] = 0.0
    return radius, tau, np.interp(radius, profile.radius_km, profile.albedo)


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
) -> RingFeatures:
    """The ring features of a twin of Saturn's rings, each radius drawn by one feature.

    Each region's span of the sheet is drawn as two envelopes (:func:`_sheet_features`).
    Each band whose window meets the covered radii is drawn as its pieces
    (:func:`_band_pieces`).  Every albedo is the table's times the factor of the region
    that holds the feature.  A piece outside the main rings, such as a side ringlet past
    the A ring's outer edge, or in a region without a factor, is left out.  The table
    alone draws each catalog edge that has one side only, and a note lists each such edge
    in the widened view.

    Parameters:
        time: The scene's time, in TDB seconds, which picks the catalog's dated features.
        radii_km: The innermost and outermost ring-plane radius of the view, in km.  The
            features cover this span, widened by a quarter of its width plus 200 km, and
            extend to cover ``shadow_radii_km`` when it is given.
        factors: The brightness factor of each region drawn, by region name.  A factor
            scales the region's albedo profile.
        config: The configuration holding the ring catalog.
        catalog_longitude_deg: The longitude of the scene's origin in the catalog's frame,
            in degrees (:attr:`~spindoctor.sim.twin_ring_plane.RingPlane.catalog_longitude_deg`).
            It converts the catalog's phases into the scene's.  The default is 0.
        light_time_s: The light time from the ring center to the camera, in seconds
            (:attr:`~spindoctor.sim.twin_ring_plane.RingPlane.light_time_s`).  It moves the
            returned epoch later.  The scene's time less that epoch then advances the
            catalog's orbits to the light's departure from the rings.  The default is 0.
        shadow_radii_km: The innermost and outermost ring-plane radius, in km, at which
            the sunlight reaching the planet's visible surface crosses the ring plane, or
            None, the default, when the planet is not in view.  The features cover the
            radii from the widened view to this span, widened by a quarter of its width
            plus 200 km, so that the rings cast their shadow on the planet.

    Returns:
        The features, the scene's ring epoch, the notes, the bands' windows, and the side
        ringlets among the features.
    """
    profile = load_saturn_tau()
    table = (float(profile.radius_km[0]), float(profile.radius_km[-1]))

    def widened(span: tuple[float, float]) -> tuple[float, float]:
        margin = _VIEW_MARGIN_FRACTION * (span[1] - span[0]) + _VIEW_MARGIN_KM
        return max(table[0], span[0] - margin), min(table[1], span[1] + margin)

    wanted = widened(radii_km)
    covered = wanted
    if shadow_radii_km is not None:
        shadow = widened(shadow_radii_km)
        covered = (min(wanted[0], shadow[0]), max(wanted[1], shadow[1]))
    catalog = catalog_ring_features(
        'SATURN',
        time=time,
        ringlet_tau=1.0,
        gap_tau=1.0,
        edge_tau=1.0,
        navigable=False,
        radii_km=(covered[0] - _CATALOG_MARGIN_KM, covered[1] + _CATALOG_MARGIN_KM),
        config=config,
    )
    features = []
    for feature in catalog.features:
        entry = {key: value for key, value in feature.items() if key != 'tau'}
        for key in ('orbit', 'outer_orbit'):
            if key in entry:
                entry[key] = _orbit_in_scene_longitudes(entry[key], catalog_longitude_deg)
        features.append(entry)
    bands = _catalog_bands(features)
    windows = [band.window for band in bands]
    pieces = []
    for band in bands:
        if band.window[1] > covered[0] and band.window[0] < covered[1]:
            pieces += _band_pieces(profile, band)
    sheet = _sheet(profile, windows)
    for region, (low, high) in SATURN_RING_REGIONS.items():
        low, high = max(low, covered[0]), min(high, covered[1])
        if low < high:
            pieces += _sheet_features(*sheet, region=region, low=low, high=high)
    drawn = [piece for piece in pieces if piece.region in factors]
    notes = [
        f'catalog edge {feature["name"]} has one side only, and the profile alone draws it'
        for feature in features
        if feature['kind'] == 'edge'
        and wanted[0] <= float(feature['orbit']['a_km']) <= wanted[1]
        and _region_at(float(feature['orbit']['a_km'])) is not None
    ]
    return RingFeatures(
        features=[
            {**piece.entry, 'albedo': factors[piece.region] * piece.albedo} for piece in drawn
        ],
        ring_epoch=catalog.ring_epoch + light_time_s,
        notes=notes,
        windows=windows,
        sides=[
            SideRinglet(region=piece.region, entry=piece.entry) for piece in drawn if piece.side
        ],
    )


def undrawn_rings(radii_km: NDArrayFloatType, *, undrawn: Mapping[str, str]) -> list[str]:
    """List the parts of Saturn's rings that are in view and not drawn, one line each.

    Parameters:
        radii_km: The ring-plane radii of the frame's sampled pixels, in km.
        undrawn: The reason each undrawn region of the main rings is left out, by region
            name.

    Returns:
        One line for each undrawn region in view, then one line when any radius in view
        lies outside the main rings.  That line covers the radii between oops's inner edge
        of the D ring and the C ring's inner boundary at 74,000 km, and between the A
        ring's outer boundary at 136,770 km and oops's outer limit of the F ring.
    """
    radii = np.asarray(radii_km, dtype=np.float64)

    def in_view(low: float, high: float) -> bool:
        return bool(((radii >= low) & (radii < high)).any())

    lines = [
        f'ring region {region} ({low:,.0f} to {high:,.0f} km): {undrawn[region]}'
        for region, (low, high) in SATURN_RING_REGIONS.items()
        if region in undrawn and in_view(low, high)
    ]
    inner = SATURN_RING_REGIONS['C'][0]
    outer = SATURN_RING_REGIONS['A'][1]
    if in_view(SATURN_D_RING[0], inner) or in_view(outer, SATURN_F_RING_LIMIT):
        lines.append(
            f'the radii outside the main rings ({SATURN_D_RING[0]:,.0f} to {inner:,.0f} km and '
            f'{outer:,.0f} to {SATURN_F_RING_LIMIT:,.0f} km), which hold the D and F rings'
        )
    return lines
