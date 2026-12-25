"""A scene's distance from the Sun, which scales the radiance of its surfaces.

A camera whose filter table states a reference Sun distance
(``filters.reference_sun_distance_au``) collects light from a surface in proportion to
the inverse square of the surface's distance from the Sun, and so does a vidicon camera
whose detector states a DN scale.  A scene states that distance
with ``sun.distance_au``, or selects a body with ``sun.distance_body`` whose heliocentric
distance it takes, or leaves both out and takes the distance of the camera's primary
target (``filters.default_sun_distance_body``).  A vidicon camera has no primary target,
because each Voyager spacecraft imaged several planets.  Its entry states the reference
Sun distance of its DN scale (``detector.vidicon.reference_sun_distance_au``), and a scene
that does not state such a key takes that distance, at which the scale does not need a correction.

:func:`resolve_sun_distance_au` finds a body's distance from SPICE at the scene's
``time`` when the scene states one and oops has the body's ephemeris loaded.  Otherwise
it reads the committed table ``sun_distances.json``, which
``util/sun_distance/build_sun_distance_table.py`` builds from SPICE: one row per body
with the mean distance over a stated epoch window, and the kernels that were loaded.
A scene that states a time but gets the table's mean receives a
:class:`SunDistanceTableWarning`, because the table's distance can differ from the
frame's by a tenth of its value or more.  A moon takes its planet's row.
"""

from __future__ import annotations

import json
import math
import warnings
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from spindoctor.sim.instruments.catalog import instrument_entry
from spindoctor.sim.instruments.resolvers import (
    default_sun_distance_body,
    default_sun_distance_body_or_none,
    has_surface_scale,
    resolve_filter_throughput,
    resolve_sky_pixel_scale_arcsec,
    resolve_star_flux_zero_point,
)
from spindoctor.support.time import utc_to_et

__all__ = [
    'KM_PER_AU',
    'RATIO_BAND',
    'SOLAR_V_MAGNITUDE',
    'SUN_DISTANCE_TABLE',
    'SunDistanceRow',
    'SunDistanceTableWarning',
    'camera_surface_star_ratio',
    'render_cache_distance_au',
    'resolve_sun_distance_au',
    'surface_star_ratio',
    'table_distance_au',
]

#: The kilometers in one AU (the IAU 2012 definition).
KM_PER_AU = 149597870.7

#: The committed table of heliocentric distances.
SUN_DISTANCE_TABLE = Path(__file__).resolve().parent / 'sun_distances.json'


#: The Sun's apparent V magnitude at 1 AU (Willmer 2018, ApJS 236, 47), which ties a
#: star's zero point to the electrons of a surface at I/F 1.0.
SOLAR_V_MAGNITUDE = -26.76

#: The largest distance from 1 that the ratio of the surface scale to the star zero point may
#: have.  It covers the table's scatter of about 15 percent, the zero point's 0.029
#: magnitude (NAC) and 0.012 magnitude (WAC), and the Sun's 0.02 magnitude, and a table
#: value that is off by 0.3 magnitude falls outside it.
RATIO_BAND = 0.25

_ARCSEC_PER_RADIAN = 206264.80624709636


class SunDistanceTableWarning(UserWarning):
    """A scene that states a time took its Sun distance from the table, not from SPICE."""


@dataclass(frozen=True)
class SunDistanceRow:
    """One body's row of the Sun-distance table.

    Parameters:
        body: The body's SPICE name.
        distance_au: The mean heliocentric distance over the window, in AU.
        epoch_start: The window's first UTC date.
        epoch_end: The window's last UTC date.
    """

    body: str
    distance_au: float
    epoch_start: str
    epoch_end: str


@lru_cache(maxsize=1)
def _load_table() -> tuple[dict[str, SunDistanceRow], dict[str, str]]:
    """Read the table: each body's row, and the planet each moon takes its row from."""
    data = json.loads(SUN_DISTANCE_TABLE.read_text())
    rows = {
        row['body']: SunDistanceRow(
            body=row['body'],
            distance_au=float(row['distance_au']),
            epoch_start=row['epoch_start'],
            epoch_end=row['epoch_end'],
        )
        for row in data['rows']
    }
    planet_of = {moon: planet for planet, moons in data['satellites'].items() for moon in moons}
    return rows, planet_of


def table_distance_au(body: str) -> SunDistanceRow:
    """The table's row for a body, or for the planet of a moon.

    Parameters:
        body: The body's SPICE name, in any case.

    Returns:
        The row.

    Raises:
        ValueError: If the table lacks a row for the body and for its planet.
    """
    rows, planet_of = _load_table()
    name = body.upper()
    row = rows.get(planet_of.get(name, name))
    if row is None:
        raise ValueError(
            f'the Sun-distance table lacks a row for {body!r}. Its bodies are {sorted(rows)} '
            f'and their moons. State sun.distance_au instead.'
        )
    return row


def _spice_distance_au(body: str, time_tdb: float) -> float | None:
    """The body's heliocentric distance at a time, in AU, or None if oops cannot give a valid one.

    oops gives it only where it is installed and its ephemeris for the body covers the
    time, which the host module of the scene's mission loads.

    Parameters:
        body: The body's SPICE name.
        time_tdb: The time, in TDB seconds.
    """
    try:
        import oops
    except ImportError:
        return None
    try:
        path = oops.path.Path.as_waypoint(body.upper()).wrt('SUN')
        distance = float(path.event_at_time(time_tdb).pos.norm().vals) / KM_PER_AU
    except (KeyError, RuntimeError, ValueError, OSError):
        return None
    # The Sun itself, or a path that has no position, gives zero or NaN.
    return distance if math.isfinite(distance) and distance > 0.0 else None


def resolve_sun_distance_au(
    instrument: str | None,
    *,
    distance_au: float | None,
    distance_body: str | None,
    time_tdb: float | None,
    warn: bool = True,
) -> float:
    """A scene's Sun distance, in AU.

    Parameters:
        instrument: The sim instrument name, whose entry gives the default body.
        distance_au: The scene's ``sun.distance_au``, or None.
        distance_body: The scene's ``sun.distance_body``, or None.
        time_tdb: The scene's ``time`` in TDB seconds, or None when it states none.
        warn: Whether a distance taken from the table's mean for a scene with a time
            issues a :class:`SunDistanceTableWarning`.  Validation passes False so that it
            leaves the process-wide warning filters alone.

    Returns:
        ``distance_au`` when the scene states it.  Else, for a scene that does not state a body on a
        camera without a default body, the reference Sun distance of the camera's vidicon
        chain.  Else the heliocentric distance of ``distance_body``, or of the camera's
        default body, from SPICE at ``time_tdb`` when that is possible, and else the table's
        mean for the body.

    Raises:
        ValueError: If the body lacks a row in the table and a SPICE distance, or the
            scene does not state a body and the camera has no default body and no vidicon
            chain.
    """
    if distance_au is not None:
        return distance_au
    if distance_body is None and default_sun_distance_body_or_none(instrument) is None:
        chain = instrument_entry(instrument).detector.vidicon
        if chain is not None:
            return chain.reference_sun_distance_au
    body = distance_body or default_sun_distance_body(instrument)
    if time_tdb is not None:
        found = _spice_distance_au(body, time_tdb)
        if found is not None:
            return found
    row = table_distance_au(body)
    if time_tdb is not None and warn:
        warnings.warn(
            f'the scene states a time, but SPICE does not give the distance of {body} from the Sun '
            f'there. The surface scale takes the table mean of {row.distance_au:.3f} AU '
            f'over {row.epoch_start} to {row.epoch_end}. State sun.distance_au to set it.',
            SunDistanceTableWarning,
            stacklevel=2,
        )
    return row.distance_au


def render_cache_distance_au(sim_params: dict[str, Any]) -> float | None:
    """The SPICE distance that a render of the scene depends on, for its cache key.

    The distance that SPICE gives depends on the kernels loaded when the scene renders,
    so two renders of one scene can differ.  A scene that states its distance, states no
    time, or lacks a Sun-scaled surface does not depend on SPICE.

    Parameters:
        sim_params: The validated scene mapping.

    Returns:
        The distance in AU that :func:`resolve_sun_distance_au` takes from SPICE for the
        scene, or None when the scene does not depend on SPICE or SPICE cannot give it.
    """
    instrument = sim_params.get('instrument')
    detector = sim_params.get('detector') or {}
    sun = sim_params.get('sun') or {}
    time = sim_params.get('time')
    if (
        time is None
        or sun.get('distance_au') is not None
        or not has_surface_scale(instrument, detector_model=detector.get('detector_model'))
    ):
        return None
    time_tdb = utc_to_et(time) if isinstance(time, str) else float(time)
    body = sun.get('distance_body') or default_sun_distance_body_or_none(instrument)
    return None if body is None else _spice_distance_au(body, time_tdb)


def surface_star_ratio(
    *,
    throughput_e_per_s_per_if: float,
    reference_sun_distance_au: float,
    zero_point_e_per_s: float,
    pixel_scale_arcsec: float,
) -> float:
    """The surface scale over the rate the star zero point gives the same surface.

    A native pixel of angular area ``omega`` that sees a surface of I/F 1.0 collects the
    rate of the Sun's light, ``zero_point * 10 ** (0.4 * SOLAR_V_MAGNITUDE)`` at 1 AU,
    times ``omega / pi``, over the square of the Sun distance.  The filter table's rate
    over the Sun distance squared is the same surface's measured rate. The ratio of the
    two does not depend on the Sun distance.

    Parameters:
        throughput_e_per_s_per_if: The clear combination's table rate, in electrons per
            second per native pixel at I/F 1.0, at the reference Sun distance.
        reference_sun_distance_au: The table's reference Sun distance, in AU.
        zero_point_e_per_s: The electrons per second of a star of V = 0, through the clear
            combination.
        pixel_scale_arcsec: The native pixel's side, in arcseconds.

    Returns:
        The ratio, 1.0 when the table and the zero point agree.
    """
    omega = (pixel_scale_arcsec / _ARCSEC_PER_RADIAN) ** 2
    solar_rate_at_1_au = (
        zero_point_e_per_s * math.pow(10.0, -0.4 * SOLAR_V_MAGNITUDE) * omega / math.pi
    )
    return throughput_e_per_s_per_if * reference_sun_distance_au**2 / solar_rate_at_1_au


def camera_surface_star_ratio(instrument: str | None) -> float:
    """A camera's :func:`surface_star_ratio` from its catalog entry's clear combination.

    Parameters:
        instrument: The sim instrument name, whose filter table states a reference Sun
            distance.

    Returns:
        The ratio.

    Raises:
        ValueError: If the camera's filter table lacks a reference Sun distance, or its
            star zero point is in DN.
    """
    filters = instrument_entry(instrument).filters
    if filters is None or filters.reference_sun_distance_au is None:
        raise ValueError(
            f'the filter table of sim instrument {instrument!r} does not state a Sun distance'
        )
    zero_point, domain = resolve_star_flux_zero_point(instrument)
    if domain != 'electrons':
        raise ValueError(f'sim instrument {instrument!r} states its zero point in DN')
    return surface_star_ratio(
        throughput_e_per_s_per_if=resolve_filter_throughput(instrument, filters.clear),
        reference_sun_distance_au=filters.reference_sun_distance_au,
        zero_point_e_per_s=zero_point,
        pixel_scale_arcsec=resolve_sky_pixel_scale_arcsec(instrument),
    )
