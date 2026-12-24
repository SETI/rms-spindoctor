"""Ring features of a simulated scene, and the ring catalog the navigator reads them as.

The module runs in both directions.  :func:`catalog_ring_features` writes a catalog as
scene features, and :func:`scene_ring_catalog` writes a scene's navigable features as the
catalog that the production ring model predicts from.

:func:`catalog_ring_features` reads one planet's ring catalog from the navigator
configuration (``sky.rings.ring_features``) and writes each of its features as a
``ring_system.features`` entry in km, so a realistic ring scene is written from the
measured orbits rather than converted by hand.  Every mode type of the catalog is
carried over:

- An edge's base orbit becomes the entry's ``orbit``: ``a_km``, ``ae_km``,
  ``long_peri_deg``, and ``rate_peri_deg_per_day``, with the fit's ``rms`` as the
  declared uncertainty of the semimajor axis.  An edge whose catalog entry has no ``rms``
  takes the navigator's configured default (``sky.rings.default_orbit_radial_sigma_km``),
  as the navigator's own ring model does.
- A radial perturbation (any mode up to 90, including mode 1, breathing modes, and
  negative modes) becomes an entry of ``orbit.modes``, with its phase as ``peri_deg``
  and its pattern speed.
- An inclination perturbation (a mode above 90) becomes an entry of
  ``orbit.inclination_modes``, with wavenumber ``mode - 90`` and its phase as
  ``node_deg``.

A feature with both edges becomes a ringlet or a gap whose outer edge has its own
``outer_orbit``, and its own uncertainty in ``declared_orbit_sigma.outer_orbit``.  A
feature with one edge becomes a one-sided ``edge``: the side of the
edge that holds ring material follows from the feature's type and which edge the
catalog gives.  A feature with dates is written only when the scene's time falls in
them.  The catalog's longitudes and phases are given at its epoch, which the result
carries in TDB seconds for the scene's ``ring_epoch``.

The catalog states orbits only.  The optical depths, and the sheets a catalog gap is
cut from, are the scene author's choice, so the caller gives them.

:func:`scene_ring_catalog` is the inverse.  It reads the navigator's view of a ring
system. The view holds the navigable features alone and never the planted orbit error.
The function writes each feature as a ``RingFeatureEntry`` in km:

- A ringlet or a gap with both edges becomes a ``RINGLET`` or ``GAP`` with an inner and an
  outer edge.  The outer edge is the feature's ``outer_orbit``, or the orbit widened by
  the width. The widened orbit keeps the orbit's ``ae`` and perturbations.
- An edge, a ramp, and a wave become a ``RINGLET`` with the one boundary the navigator
  fits: the inner edge of a feature that fills outward, and the outer edge of a feature
  that fills inward.  A ramp's linear end and a wave's damped train are not in any
  catalog. They are drawn in the image alone.
- An envelope lacks a boundary and is left out.
- A radial mode becomes a perturbation of its mode number and an inclination mode one of
  its mode number plus 90.  The declared uncertainty of an edge becomes its ``rms``: the
  quadrature sum of ``sigma_a`` and the larger of ``sigma_ae`` and the pericenter term, which
  is ``ae`` times ``sigma_long_peri_deg`` in radians.  That is the largest radial error of
  a vertex over its longitude from the pericenter.  An edge that declares none of the
  three leaves ``rms`` unset.

The scene's renderer draws a base orbit as the exact conic of its ``a`` and ``ae``.  The
production mode is their first-order ellipse.  An edge whose conic differs from that ellipse
by 0.01 px or more is written as the conic's Fourier series.  The base mode keeps the
semimajor axis and carries the first harmonic.  A breathing mode lowers the mean to the
conic's.  A higher-mode entry follows for each harmonic of 0.001 px or more.  Each harmonic
turns with the pericenter.

The production model evaluates each pixel at the time light left it, and the scene's renderer
evaluates every longitude at the scene's time.  Each published phase is therefore the scene's
at its time since the ring epoch, and each published rate is zero.

:func:`scene_ring_occlusion_config` sets the navigation configuration's opaque ring annulus
for Titan's haze to the span of the scene's navigable features.  The span comes from the
scene's own orbits and from the side that a one-sided edge fills.

The module is distinct from the scene types because it reads the navigator
configuration and writes scene mappings, and the scene types do only their own parsing.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from spindoctor.config import DEFAULT_CONFIG, Config
from spindoctor.config.sections_rings import RingCatalog, RingFeatureEntry, RingModeEntry
from spindoctor.schema import Layer
from spindoctor.sim.scene.idealized_ring import IdealizedRingFeatureEntry, IdealizedRingSystem
from spindoctor.sim.shared.ring import RingOrbit, ring_length_px, ring_orbit
from spindoctor.sim.shared.ring_layout import band_outer_orbit, ring_feature_layout
from spindoctor.support.time import et_to_utc, utc_to_et

__all__ = [
    'CATALOG_EPOCH_DIGITS',
    'INCLINATION_MODE_OFFSET',
    'WAVE_OCCLUSION_TAU_FLOOR',
    'CatalogRings',
    'catalog_ring_features',
    'scene_ring_catalog',
    'scene_ring_occlusion_config',
]

#: The decimals of the seconds that the published catalog epoch is written with.  A
#: catalog epoch is a UTC string. The digits decide how closely the production model's
#: orbit time matches the scene's.
CATALOG_EPOCH_DIGITS = 6

#: A catalog mode number above this is an inclination mode, whose wavenumber is the mode
#: number minus this offset.
INCLINATION_MODE_OFFSET = 90


#: The radial deviation, in ring-plane pixels, of an orbit's exact conic from the first-order
#: ellipse that the production mode draws.  An edge that deviates less is written as that
#: first-order mode.  An edge that deviates more is written as the conic's Fourier series.
CONIC_SERIES_THRESHOLD_PX = 0.01

#: The amplitude, in ring-plane pixels, below which a harmonic of the conic is dropped.
CONIC_HARMONIC_FLOOR_PX = 1.0e-3


@dataclass(frozen=True)
class CatalogRings:
    """A planet's ring features as scene entries, with the epoch of their orbits.

    Parameters:
        ring_epoch: The catalog's epoch, in TDB seconds, for the scene's ``ring_epoch``.
        features: One ``ring_system.features`` mapping per catalog feature written, in
            catalog order.
    """

    ring_epoch: float
    features: tuple[dict[str, Any], ...]


def _orbit(modes: Sequence[RingModeEntry]) -> tuple[dict[str, Any], float | None]:
    """Write one catalog edge as a scene ``orbit`` block in km.

    Parameters:
        modes: The edge's mode entries, exactly one of which is its base orbit (the
            catalog's rule).

    Returns:
        The ``orbit`` mapping, and the base orbit's fit residual in km, or None when the
        catalog gives none.
    """
    orbit: dict[str, Any] = {}
    radial: list[dict[str, Any]] = []
    vertical: list[dict[str, Any]] = []
    rms: float | None = None
    for mode in modes:
        if mode.is_base_orbit:
            orbit.update(
                a_km=mode.a,
                ae_km=mode.ae,
                long_peri_deg=mode.long_peri,
                rate_peri_deg_per_day=mode.rate_peri,
            )
            rms = mode.rms
        elif mode.mode > INCLINATION_MODE_OFFSET:
            vertical.append(
                {
                    'm': mode.mode - INCLINATION_MODE_OFFSET,
                    'amp_km': mode.amplitude,
                    'node_deg': mode.phase,
                    'pattern_speed_deg_per_day': mode.pattern_speed,
                }
            )
        else:
            radial.append(
                {
                    'm': mode.mode,
                    'amp_km': mode.amplitude,
                    'peri_deg': mode.phase,
                    'pattern_speed_deg_per_day': mode.pattern_speed,
                }
            )
    if radial:
        orbit['modes'] = radial
    if vertical:
        orbit['inclination_modes'] = vertical
    return orbit, rms


def _in_dates(entry: RingFeatureEntry, time: float) -> bool:
    """Whether a catalog feature is in the catalog at ``time``.

    Parameters:
        entry: The catalog feature.
        time: The scene's time, in TDB seconds.

    Returns:
        True when ``time`` is at or after the feature's start and before its end; a
        date left out is an open end.
    """
    start, end = entry.dates_et
    return (start is None or start <= time) and (end is None or time < end)


def _feature(
    key: str,
    entry: RingFeatureEntry,
    *,
    ringlet_tau: float,
    gap_tau: float,
    edge_tau: float,
    navigable: bool,
    default_sigma_km: float,
) -> dict[str, Any]:
    """Write one catalog feature as a scene feature mapping.

    Parameters:
        key: The feature's catalog key, which in upper case is the scene feature's name.
        entry: The catalog feature.
        ringlet_tau: The optical depth of a ringlet.
        gap_tau: The optical depth a gap takes away.
        edge_tau: The optical depth of the sheet behind a one-sided edge.
        navigable: Whether the navigator is told about the feature.
        default_sigma_km: The semimajor-axis uncertainty, in km, of an edge whose catalog
            entry has no fitted ``rms``.

    Returns:
        The feature mapping.
    """
    feature: dict[str, Any] = {'name': key.upper(), 'navigable': navigable}
    inner = None if entry.inner_data is None else _orbit(entry.inner_data)
    outer = None if entry.outer_data is None else _orbit(entry.outer_data)
    if inner is not None and outer is not None:
        is_gap = entry.feature_type == 'GAP'
        feature.update(
            kind='gap' if is_gap else 'ringlet',
            tau=gap_tau if is_gap else ringlet_tau,
            orbit=inner[0],
            outer_orbit=outer[0],
        )
        sigma: dict[str, Any] = {
            'sigma_a_km': default_sigma_km if inner[1] is None else inner[1],
            'outer_orbit': {'sigma_a_km': default_sigma_km if outer[1] is None else outer[1]},
        }
    else:
        # One edge: a ringlet's material lies outward of its inner edge and inward of
        # its outer edge; a gap's material lies on the other side of each.
        single = inner if inner is not None else outer
        assert single is not None  # the catalog requires at least one edge
        orbit, rms = single
        sigma = {'sigma_a_km': default_sigma_km if rms is None else rms}
        material_outward = (inner is not None) == (entry.feature_type == 'RINGLET')
        feature.update(
            kind='edge', tau=edge_tau, side='out' if material_outward else 'in', orbit=orbit
        )
    feature['declared_orbit_sigma'] = sigma
    return feature


def catalog_ring_features(
    planet: str,
    *,
    time: float,
    ringlet_tau: float,
    gap_tau: float,
    edge_tau: float,
    navigable: bool = True,
    radii_km: tuple[float, float] | None = None,
    config: Config | None = None,
) -> CatalogRings:
    """Write a planet's catalog ring features as ``ring_system.features`` entries in km.

    Parameters:
        planet: The planet's key in ``sky.rings.ring_features``, such as ``'SATURN'``.
        time: The scene's time, in TDB seconds, which picks the dated features.
        ringlet_tau: The optical depth of each ringlet.
        gap_tau: The optical depth each gap takes away from the sheet it is cut from.
        edge_tau: The optical depth of the sheet behind each one-sided edge.
        navigable: Whether the navigator is told about the features.
        radii_km: ``(inner, outer)``: keep only the features with a base semimajor axis
            in this range, in km; None keeps every feature.
        config: The configuration to read the catalog from; None reads the default.

    Returns:
        The features and the catalog's epoch.

    Raises:
        KeyError: If the configuration lacks a ring catalog for ``planet``.
        ValueError: If ``radii_km`` gives an inner radius above its outer one.
    """
    if radii_km is not None and radii_km[0] > radii_km[1]:
        raise ValueError(f'radii_km runs inward: {radii_km!r}')
    rings = (DEFAULT_CONFIG if config is None else config).sky.rings
    catalog = rings.ring_features[planet]
    features = []
    for key, entry in catalog.features.items():
        if not _in_dates(entry, time):
            continue
        if radii_km is not None and not all(
            radii_km[0] <= radius <= radii_km[1] for radius in entry.base_radii
        ):
            continue
        features.append(
            _feature(
                key,
                entry,
                ringlet_tau=ringlet_tau,
                gap_tau=gap_tau,
                edge_tau=edge_tau,
                navigable=navigable,
                default_sigma_km=rings.default_orbit_radial_sigma_km,
            )
        )
    return CatalogRings(ring_epoch=utc_to_et(catalog.epoch), features=tuple(features))


def _conic_terms(
    orbit: RingOrbit,
) -> tuple[float, float, float, tuple[tuple[int, float], ...]]:
    """The base mode of an orbit and the terms that carry its exact conic.

    The scene's renderer draws the mode-1 orbit as the conic ``a (1 - e^2) / (1 + e cos f)``
    for the longitude ``f`` from the pericenter, whereas the production mode is the first
    order ellipse ``a - ae cos f``.  The conic is a Fourier series in ``f``.  Its mean is
    ``a sqrt(1 - e^2)``.  Its m-th harmonic has the amplitude ``2 a sqrt(1 - e^2) beta^m``
    with ``beta = (1 - sqrt(1 - e^2)) / e``.  The base mode keeps the semimajor axis, as a
    catalog's does.  The production model filters a feature's edges by their semimajor
    axes.  A breathing mode (m = 0) takes the mean down to the series' mean.  An orbit whose
    conic differs from the first order ellipse by less than :data:`CONIC_SERIES_THRESHOLD_PX`
    keeps the ellipse.  Harmonics stop at the last radial mode number, because a higher mode
    number is read as an inclination mode.  A near-parabolic orbit whose series has not
    converged by then is cut there, and the error is the amplitude of the dropped tail.

    Parameters:
        orbit: The edge's orbit, its radial fields in ring-plane pixels.

    Returns:
        The base mode's semimajor axis, its eccentricity times it, the amplitude of the
        breathing mode that lowers the mean, then each further harmonic's number and
        amplitude, all radial values in ring-plane pixels.
    """
    ecc = abs(orbit.ae / orbit.a) if orbit.a else 0.0
    if orbit.a * ecc * ecc < CONIC_SERIES_THRESHOLD_PX:
        return orbit.a, orbit.ae, 0.0, ()
    root = math.sqrt(1.0 - ecc * ecc)
    beta = (1.0 - root) / ecc
    harmonics: list[tuple[int, float]] = []
    for number in range(2, INCLINATION_MODE_OFFSET + 1):
        amp = 2.0 * orbit.a * root * beta**number
        if amp < CONIC_HARMONIC_FLOOR_PX:
            break
        harmonics.append((number, amp))
    return orbit.a, 2.0 * orbit.a * root * beta, orbit.a * (1.0 - root), tuple(harmonics)


def _edge_from_orbit(
    orbit: RingOrbit, sigma_km: float | None, km_per_pixel: float, elapsed_days: float
) -> tuple[RingModeEntry, ...]:
    """Write one edge's orbit as catalog mode entries in km, at the scene's time.

    The production model evaluates each mode at the time light left the point it
    shows.  That time differs from one pixel to the next.  The scene's renderer evaluates
    every longitude at the scene's time.  Each phase is therefore advanced to the scene's
    time here.  Every rate is written as zero.

    Parameters:
        orbit: The edge's orbit, its radial fields in ring-plane pixels.
        sigma_km: The declared radial orbit uncertainty in km, or None.
        km_per_pixel: The ring system's scale, in km per ring-plane pixel.
        elapsed_days: The days from the scene's ring epoch to its time.

    Returns:
        The base orbit, then the breathing and harmonic modes of its conic, then each
        radial mode, then each inclination mode.
    """
    base_a, first_ae, breathing, harmonics = _conic_terms(orbit)
    peri = orbit.long_peri + orbit.rate_peri * elapsed_days
    entries = [
        RingModeEntry(
            mode=1,
            a=base_a * km_per_pixel,
            rms=sigma_km,
            ae=first_ae * km_per_pixel,
            long_peri=peri,
            rate_peri=0.0,
        )
    ]
    if breathing:
        entries.append(
            RingModeEntry(mode=0, amplitude=breathing * km_per_pixel, phase=0.0, pattern_speed=0.0)
        )
    for harmonic, amp in harmonics:
        # The conic's harmonics turn with the pericenter.  An even one is the pericenter's
        # cosine with its sign flipped.  A half turn of the harmonic removes the flip in the
        # mode form.
        entries.append(
            RingModeEntry(
                mode=harmonic,
                amplitude=amp * km_per_pixel,
                phase=peri + (180.0 / harmonic if harmonic % 2 == 0 else 0.0),
                pattern_speed=0.0,
            )
        )
    for radial in orbit.modes:
        entries.append(
            RingModeEntry(
                mode=radial.m,
                amplitude=radial.amp * km_per_pixel,
                phase=radial.peri + radial.speed * elapsed_days,
                pattern_speed=0.0,
            )
        )
    for tilt in orbit.inclination_modes:
        entries.append(
            RingModeEntry(
                mode=tilt.m + INCLINATION_MODE_OFFSET,
                amplitude=tilt.amp * km_per_pixel,
                phase=tilt.node + tilt.speed * elapsed_days,
                pattern_speed=0.0,
            )
        )
    return tuple(entries)


def _feature_entry(
    index: int, feature: IdealizedRingFeatureEntry, km_per_pixel: float, elapsed_days: float
) -> RingFeatureEntry | None:
    """Write one navigable scene feature as a catalog feature.

    Parameters:
        index: The feature's position in the ring system's list.
        feature: The feature, from the navigator's view.
        km_per_pixel: The ring system's scale, in km per ring-plane pixel.
        elapsed_days: The days from the scene's ring epoch to its time.

    Returns:
        The catalog feature, or None for a feature that lacks a boundary to fit.
    """
    layout = ring_feature_layout(feature, scale=1.0, km_per_pixel=km_per_pixel)
    if not layout.edges:
        return None
    orbit = ring_orbit(feature.orbit, km_per_pixel=km_per_pixel)
    outer = band_outer_orbit(
        feature, orbit, layout, km_per_pixel=km_per_pixel, prepare=lambda widened: widened
    )
    sigma = feature.declared_orbit_sigma
    outer_sigma = None if sigma is None else sigma.outer_orbit

    def sigma_km(block: Any, edge_orbit: RingOrbit) -> float | None:
        """A block's declared radial orbit uncertainty in km, or None.

        The semimajor-axis, eccentric-amplitude, and pericenter-longitude errors are
        independent.  On a face-on ring a vertex's radial error is the quadrature sum of
        ``sigma_a``, ``cos(f) sigma_ae``, and ``ae sin(f) sigma_peri`` for the longitude
        ``f`` from the pericenter.  The catalog holds one number for an edge.  It takes the
        largest value of that sum over ``f``.  A block that omits its semimajor-axis
        uncertainty has zero for it.  A block that declares none of the three errors leaves
        the uncertainty undeclared, and so does a missing block.
        """
        if block is None:
            return None
        sigma_a = (
            None
            if block.sigma_a_km is None
            else ring_length_px(block.sigma_a_km, km_per_pixel=km_per_pixel)
        )
        sigma_ae = (
            None
            if block.sigma_ae_km is None
            else ring_length_px(block.sigma_ae_km, km_per_pixel=km_per_pixel)
        )
        if sigma_a is None and sigma_ae is None and block.sigma_long_peri_deg is None:
            return None
        peri_px = abs(edge_orbit.ae) * math.radians(float(block.sigma_long_peri_deg or 0.0))
        return math.hypot(sigma_a or 0.0, max(sigma_ae or 0.0, peri_px)) * km_per_pixel

    inner_data: tuple[RingModeEntry, ...] | None = None
    outer_data: tuple[RingModeEntry, ...] | None = None
    for edge in layout.edges:
        if edge.widened:
            assert outer is not None
            # The outer block, when the scene declares one, speaks for the whole edge.
            edge_sigma_km = sigma_km(sigma if outer_sigma is None else outer_sigma, outer)
            entries = _edge_from_orbit(outer, edge_sigma_km, km_per_pixel, elapsed_days)
        else:
            entries = _edge_from_orbit(orbit, sigma_km(sigma, orbit), km_per_pixel, elapsed_days)
        # A lone boundary lies on the side that the feature's material lies away from.
        fills_inward = layout.side == 'in'
        is_outer = edge.edge_type == 'outer' or (edge.edge_type == 'edge' and fills_inward)
        if is_outer:
            outer_data = entries
        else:
            inner_data = entries
    return RingFeatureEntry(
        feature_type='GAP' if feature.kind == 'gap' else 'RINGLET',
        name=feature.name_at(index),
        inner_data=inner_data,
        outer_data=outer_data,
    )


def scene_ring_catalog(
    ring: IdealizedRingSystem,
    *,
    km_per_pixel: float,
    configured: RingCatalog,
    epoch_et: float,
    elapsed_days: float,
) -> RingCatalog:
    """Write the navigator's view of a scene's ring system as a ring catalog in km.

    The catalog's tuning numbers (the fade widths and the smallest feature width) are the
    configured catalog's, which is the navigator's own.  Only the features and the
    epoch are the scene's.  Every pattern rate is zero.  Each phase is the scene's at its
    time.  The production model then finds the orbit at the scene's time at whatever instant
    it evaluates a pixel.

    Parameters:
        ring: The ring system of the navigator's view, whose features are the navigable ones.
        km_per_pixel: The ring system's scale, in km per ring-plane pixel.
        configured: The configured catalog of the ring system's planet.
        epoch_et: The catalog's epoch, in TDB seconds.  The orbits do not turn from it.
        elapsed_days: The days from the scene's ring epoch to its time, by which each phase
            is advanced.

    Returns:
        The catalog.
    """
    features: dict[str, RingFeatureEntry] = {}
    for index, feature in enumerate(ring.features or ()):
        entry = _feature_entry(index, feature, km_per_pixel, elapsed_days)
        if entry is not None:
            features[feature.name_at(index).upper()] = entry
    return replace(
        configured, epoch=et_to_utc(epoch_et, digits=CATALOG_EPOCH_DIGITS), features=features
    )


#: The optical depth below which a density wave's damped train is too thin to hide Titan's
#: haze.  The wave's occluding material ends where its optical depth falls to this.
WAVE_OCCLUSION_TAU_FLOOR = 1.0e-3

#: The annulus that no ring-plane intercept falls in: an inner radius of zero and an outer one
#: too small to reach any intercept.  A scene without navigable ring features takes it.
_NO_OCCLUSION_ANNULUS_KM = (0.0, 1.0e-6)

#: The outer radius, in km, of a sheet that fills outward of its edge.  The configuration takes
#: finite radii alone.  Every ring-plane intercept of a frame lies inside this radius.
_UNBOUNDED_OUTER_KM = 1.0e15


def _radius_range_px(orbit: RingOrbit) -> tuple[float, float]:
    """The least and greatest radius that an orbit reaches, in ring-plane pixels.

    The renderer draws the mode-1 orbit as a conic whose extreme radii are ``a (1 - e)`` and
    ``a (1 + e)``.  Each radial mode and the edge wave can add its amplitude to either.

    Parameters:
        orbit: The edge's orbit, its radial fields in ring-plane pixels.

    Returns:
        The least radius, not below zero, and the greatest radius.
    """
    ecc = abs(orbit.ae / orbit.a) if orbit.a else 0.0
    swing = sum(abs(mode.amp) for mode in orbit.modes)
    if orbit.edge_wave is not None:
        swing += abs(orbit.edge_wave.amp)
    return max(0.0, orbit.a * (1.0 - ecc) - swing), orbit.a * (1.0 + ecc) + swing


def _material_range_px(
    feature: IdealizedRingFeatureEntry, km_per_pixel: float
) -> tuple[float, float] | None:
    """The least and greatest radius of a feature's material, in ring-plane pixels.

    The range runs from the least radius of the feature's orbit, less the finite reach of its
    optical depth inward, to the greatest radius of the orbit plus the reach outward, or of
    the outer orbit of a band if that is greater.  The orbits are the scene's own.  A ramp or
    a band reaches across its width.  A wave reaches out to the radius where its damped
    optical depth falls to :data:`WAVE_OCCLUSION_TAU_FLOOR`.  A feature that fills inward of
    its boundary reaches the planet.  A feature that fills outward reaches infinity.

    Parameters:
        feature: The feature, from the navigator's view.
        km_per_pixel: The ring system's scale, in km per ring-plane pixel.

    Returns:
        The range, or None for a feature that lacks a boundary to fit or that adds no
        optical depth, as a gap and a feature of zero optical depth do.
    """
    if feature.kind == 'gap' or feature.tau <= 0.0:
        return None
    layout = ring_feature_layout(feature, scale=1.0, km_per_pixel=km_per_pixel)
    if not layout.edges:
        return None
    orbit = ring_orbit(feature.orbit, km_per_pixel=km_per_pixel)
    outer = band_outer_orbit(
        feature, orbit, layout, km_per_pixel=km_per_pixel, prepare=lambda widened: widened
    )
    low, high = _radius_range_px(orbit)
    outer_high = high if outer is None else _radius_range_px(outer)[1]
    inward = layout.inward_reach
    outward = layout.outward_reach
    if layout.profile == 'wave' and layout.wave is not None:
        decades = math.log(layout.tau / WAVE_OCCLUSION_TAU_FLOOR) if layout.tau > 0.0 else 0.0
        outward = layout.wave.damping * max(0.0, decades)
    inner = 0.0 if math.isinf(inward) else max(0.0, low - inward)
    reach = math.inf if math.isinf(outward) else max(high + outward, outer_high)
    return inner, reach


def scene_ring_occlusion_config(
    config: Config, ring: IdealizedRingSystem, *, km_per_pixel: float
) -> Config:
    """The configuration with the haze model's opaque ring annulus set to the scene's rings.

    The configured annulus is the real planet's main rings.  A scene's rings are the
    scene's own.  The annulus that hides Titan's haze is the span of the scene's navigable
    features, from the least inner edge to the greatest outer edge, as the configured one is
    the span of the real planet's main rings.  The span is taken from the scene's orbits
    before they are written as catalog modes.  An eccentric edge then reaches its true extreme
    radii.  A one-sided edge reaches the planet or infinity on the side it fills.  A scene
    whose features are all left out of the navigator's view gets an annulus that no
    ring-plane intercept reaches.

    Parameters:
        config: The active configuration.
        ring: The navigator's view of the scene's ring system.
        km_per_pixel: The ring system's scale, in km per ring-plane pixel.

    Returns:
        A new configuration holding every layer of ``config``, with the same override files
        reported, and then a layer that sets ``sky.titan.navigation.ring_occlusion_radii_km``.
    """
    inner = math.inf
    outer = -math.inf
    for feature in ring.features or ():
        material = _material_range_px(feature, km_per_pixel)
        if material is None:
            continue
        inner = min(inner, material[0] * km_per_pixel)
        outer = max(outer, min(material[1] * km_per_pixel, _UNBOUNDED_OUTER_KM))
    annulus = (inner, outer) if inner < outer else _NO_OCCLUSION_ANNULUS_KM
    layer = Layer(
        {'sky': {'titan': {'navigation': {'ring_occlusion_radii_km': list(annulus)}}}},
        'scene ring extent',
    )
    return config.with_layer(layer)
