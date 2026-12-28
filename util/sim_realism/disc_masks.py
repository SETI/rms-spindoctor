"""Mask the moons in front of a planet's disc and their shadows, for any mission's frames.

The mission readers that measure a planet's disc (``planet_frames_cassini``,
``planet_frames_voyager``, and ``planet_frames_newhorizons``) share these steps.
:func:`moon_candidates` finds the moons that could cover the disc or shadow it,
:func:`moon_masks` turns them into pixel masks from the observation's backplane, and
:class:`DiscMeasurement` is what each reader returns for one frame.
:func:`backplane_mask` and :func:`backplane_degrees` read a backplane's values as plain
arrays with their masks kept.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from util.sim_realism.disc_profile import DiscPixels

from spindoctor.config import DEFAULT_CONFIG
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType

__all__ = [
    'DiscMeasurement',
    'backplane_degrees',
    'backplane_mask',
    'moon_candidates',
    'moon_masks',
    'moon_radius_km',
]


def moon_radius_km(moon: str) -> float:
    """The largest radius of a moon's ellipsoid, in km.

    The radii are the body-shape table's (``sky.bodies.shape``).  A moon whose entry lacks
    radii takes them from the kernels' ``RADII``, the shape used by its backplane.

    Parameters:
        moon: The moon's SPICE name.

    Returns:
        The largest of the three radii.
    """
    entry = DEFAULT_CONFIG.sky.bodies.shape.get(moon)
    if entry is not None and entry.radii_km is not None:
        return float(max(entry.radii_km))
    import cspyce

    return float(max(cspyce.bodvrd(moon, 'RADII')))


def moon_candidates(
    et: float, body: str, observer: str, radius_km: float
) -> tuple[list[str], list[str]]:
    """Moons that could cover a planet's disc, and moons whose shadow could fall on it.

    Each moon is taken at its largest radius (:func:`moon_radius_km`).  A moon is a front
    candidate when it is nearer the camera than the planet and its angle from the
    planet's center is less than the sum of their angular radii plus 0.01 radian.  It is a
    shadow candidate when it is on the Sun side of the planet and its distance from the
    planet-Sun axis is less than the planet's radius plus its own.  The moons are the
    planet's configured satellites.  The front test uses the arrival time of the frame's
    light, and the shadow test the departure time of the planet's light, one light time
    earlier.  The two tests look up the moon separately, so a moon whose position is
    missing from the kernels at one of the two times is tested at the other.

    Parameters:
        et: The frame's mid-time in ephemeris seconds.
        body: The planet.
        observer: The SPICE name of the spacecraft.
        radius_km: The planet's equatorial radius, in km.

    Returns:
        The front candidates and the shadow candidates.
    """
    import cspyce

    planet, light_time = cspyce.spkpos(body, et, 'J2000', 'LT+S', observer)
    shadow_et = et - light_time
    sun, _ = cspyce.spkpos('SUN', shadow_et, 'J2000', 'LT+S', body)
    sun = np.asarray(sun) / np.linalg.norm(sun)
    planet_range = float(np.linalg.norm(planet))
    front: list[str] = []
    shadow: list[str] = []
    for moon in DEFAULT_CONFIG.satellites(body):
        try:
            pos, _ = cspyce.spkpos(moon, et, 'J2000', 'LT+S', observer)
        except Exception:  # a position missing from the kernels cannot be tested
            pos = None
        try:
            rel, _ = cspyce.spkpos(moon, shadow_et, 'J2000', 'LT+S', body)
        except Exception:
            rel = None
        if pos is None and rel is None:
            continue
        moon_km = moon_radius_km(moon)
        if pos is not None:
            distance = float(np.linalg.norm(pos))
            cosine = float(np.dot(pos, planet) / (distance * planet_range))
            angle = math.acos(min(1.0, cosine))
            reach = math.asin(min(1.0, radius_km / planet_range)) + math.asin(
                min(1.0, moon_km / distance)
            )
            if distance < planet_range and angle < reach + 0.01:
                front.append(moon)
        if rel is not None:
            along = float(np.dot(rel, sun))
            across = float(np.linalg.norm(np.asarray(rel) - along * sun))
            if along > 0 and across < radius_km + moon_km:
                shadow.append(moon)
    return front, shadow


@dataclass(frozen=True)
class DiscMeasurement:
    """The result of measuring one frame of a planet's disc.

    Attributes:
        reason: Why the frame could not be measured, or None.  ``'no_if_factor'`` when the
            product does not give a conversion to I/F, and ``'moon_mask_failed'`` when the
            backplane of a moon that could cover the disc or shadow it raised an exception,
            so that its pixels cannot be masked.
        pixels: The selected pixels, None when ``reason`` is set.
        if_scale: The factor that converts the product's values to I/F.
        moons_front: The moons masked as in front of the disc.
        moons_shadow: The moons masked as shadowing the disc.
        moons_failed: The moons whose mask could not be calculated, each as
            ``'front NAME'`` or ``'shadow NAME'``.
    """

    reason: str | None
    pixels: DiscPixels | None = None
    if_scale: float | None = None
    moons_front: tuple[str, ...] = ()
    moons_shadow: tuple[str, ...] = ()
    moons_failed: tuple[str, ...] = ()


def backplane_mask(values: Any) -> NDArrayBoolType:
    """A backplane mask as a plain bool array, masked entries False.

    A polymath value is read through ``mvals`` so that its mask is kept.
    """
    array = values.mvals if hasattr(values, 'mvals') else values
    if np.ma.isMaskedArray(array):
        array = array.filled(False)
    return np.asarray(array, dtype=bool)


def backplane_degrees(values: Any) -> NDArrayFloatType:
    """A backplane angle in degrees as a float array, NaN where masked.

    A polymath value is read through ``mvals`` so that its mask is kept.
    """
    array = values.mvals if hasattr(values, 'mvals') else values
    if np.ma.isMaskedArray(array):
        array = np.ma.filled(array.astype(float), np.nan)
    return np.asarray(np.degrees(np.asarray(array, dtype=float)))


def moon_masks(
    backplane: Any, body: str, front: list[str], shadow: list[str], shape: tuple[int, ...]
) -> tuple[NDArrayBoolType, NDArrayBoolType, list[str]]:
    """The pixels where a candidate moon covers the disc or its shadow falls on it.

    :func:`moon_candidates` leaves out a moon whose position is missing from the kernels,
    so every moon here has a position.  When the backplane raises an exception for a
    candidate's mask, that candidate's pixels stay unmasked, and the failure is returned
    so that the caller rejects the frame.

    Parameters:
        backplane: The observation's ``Backplane``.
        body: The planet.
        front: The moons that could cover the disc.
        shadow: The moons whose shadow could fall on the disc.
        shape: The image shape.

    Returns:
        The mask of pixels covered by a moon, the mask of pixels shadowed by a moon, and
        the failed masks, each as ``'front NAME'`` or ``'shadow NAME'``.
    """
    hidden = np.zeros(shape, dtype=bool)
    shadowed = np.zeros(shape, dtype=bool)
    failed: list[str] = []
    for moon in front:
        try:
            hidden |= backplane_mask(backplane.where_intercepted(moon))
        except Exception:
            failed.append(f'front {moon}')
    for moon in shadow:
        try:
            shadowed |= backplane_mask(backplane.where_inside_shadow(body, moon))
        except Exception:
            failed.append(f'shadow {moon}')
    return hidden, shadowed, failed
