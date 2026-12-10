"""Ring features for a simulated scene, read from the navigator's ring catalog.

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

The module is distinct from the scene types because it reads the navigator
configuration and writes scene mappings, and the scene types do only their own parsing.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from spindoctor.config import DEFAULT_CONFIG, Config
from spindoctor.config.sections_rings import RingFeatureEntry, RingModeEntry
from spindoctor.support.time import utc_to_et

__all__ = ['INCLINATION_MODE_OFFSET', 'CatalogRings', 'catalog_ring_features']

#: A catalog mode number above this is an inclination mode, whose wavenumber is the mode
#: number minus this offset.
INCLINATION_MODE_OFFSET = 90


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
