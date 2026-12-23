"""The rules for a scene's bodies that reach past one body entry.

A body entry's keys, their ranges, and the rules among its own keys are checked by its
type (:class:`~spindoctor.sim.scene.truth_body.Body` and the blocks it holds).  Two
rules need more than one entry: :func:`check_body_names_unique` compares the bodies'
name strings with one another, and :func:`check_model_atmosphere_filters` reads the
scene's camera and filter for a body that takes Titan's haze by name.  The Titan haze
is modeled over a span of wavelengths and leaves out methane absorption, so this
module also holds what the model covers: :data:`TITAN_HAZE_SPAN_NM`,
:data:`METHANE_BANDS_NM`, and the share of a passband's light each may leave uncovered.

:func:`spindoctor.sim.scene.validate.parse_scene` applies both rules to the typed scene.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np

from spindoctor.schema.errors import Issue
from spindoctor.sim.instruments.passbands import (
    Passband,
    has_passbands,
    solar_weighted_passband,
)
from spindoctor.sim.instruments.resolvers import resolve_filter_combination
from spindoctor.sim.scene.errors import SimSceneValidationError, UnmeasuredDiscError
from spindoctor.sim.scene.fields import body_albedo_row, body_minnaert_curve
from spindoctor.sim.scene.idealized import BODY_SHAPE_KEYS, frame_rad_per_px
from spindoctor.sim.scene.truth import Scene, scene_readout
from spindoctor.sim.scene.truth_body import Body
from spindoctor.sim.shared.albedo import UnmeasuredPhaseError, minnaert_curve_albedo

__all__ = [
    'MAX_METHANE_BAND_FRACTION',
    'MAX_UNCOVERED_FRACTION',
    'METHANE_BANDS_NM',
    'TITAN_HAZE_SPAN_NM',
    'check_body_names_unique',
    'check_body_photometry',
    'check_model_atmosphere_filters',
    'check_scene_photometry',
    'check_shape_attributes_named',
    'methane_band_fraction',
    'uncovered_fraction',
    'unmeasured_filter_error',
]

TITAN_HAZE_SPAN_NM: tuple[float, float] = (430.0, 1078.0)
"""The wavelengths, in nm, over which Titan's haze is tabulated: the DISR span.

Outside it the haze table holds its end values.
"""

METHANE_BANDS_NM: tuple[tuple[float, float], ...] = ((619.0, 4.0), (727.0, 4.0), (889.0, 10.0))
"""The cores of Titan's strong methane bands, as ``(center, half width)`` in nm."""

MAX_METHANE_BAND_FRACTION = 0.1
"""The largest share of a passband's light in the methane band cores a Titan haze takes.

Broadband and continuum passbands put 0.07 or less of their light there, and those
that overlap a band 0.11 or more.
"""

MAX_UNCOVERED_FRACTION = 0.25
"""The largest share of a passband's light outside the haze table's span a scene takes."""

# The filter elements that pass a methane band or a methane window, by name.
_METHANE_FILTER_PREFIXES = ('MT', 'CB')


def check_body_names_unique(bodies: tuple[Body, ...], *, source: str) -> None:
    """Refuse two bodies that share a name, on either side of the boundary.

    The renderer keys its truth records (the body masks, the inventory, the render
    order) by each body's upper-cased name, and an unnamed body takes the name its
    position gives it (:meth:`~spindoctor.sim.scene.idealized.IdealizedBody.name_at`).
    Two entries with one name would overwrite each other's records, so the collision
    is refused.  The navigator keys its predicted bodies by the name its view carries,
    where a ``nav_override`` ``name`` replaces the body's own, so the same rule holds
    for those names.

    Parameters:
        bodies: The scene's bodies.
        source: The label that begins the error message.

    Raises:
        SimSceneValidationError: If two bodies share a name, compared without case.
    """
    for navigator_side in (False, True):
        seen: dict[str, int] = {}
        for index, body in enumerate(bodies):
            name = body.name_at(index)
            override = body.nav_override
            if navigator_side and override is not None and override.name is not None:
                name = override.name
            effective = name.upper()
            if effective in seen:
                side = 'navigator-side ' if navigator_side else ''
                raise SimSceneValidationError.for_key(
                    source,
                    f'bodies[{seen[effective]}] and bodies[{index}] share the '
                    f'{side}effective name {effective!r}. Names are case-insensitive. '
                    f'An unnamed body takes the name SIM-BODY-<n>, where <n> is its position. '
                    f'Truth records are keyed by name. A shared name makes two records collide. '
                    f'Give each body a unique name.',
                    at=f'bodies[{index}].name',
                    reads=[
                        f'bodies[{seen[effective]}].name',
                        f'bodies[{index}].name',
                        f'bodies[{seen[effective]}].nav_override.name',
                        f'bodies[{index}].nav_override.name',
                    ],
                )
            seen[effective] = index


def check_shape_attributes_named(bodies: tuple[Body, ...], *, source: str) -> None:
    """Refuse a body that sets body-shape attributes but has no name to key them by.

    The navigator's body definitions are keyed by the body's name, so the attributes of a
    body whose navigator-side name is its position's default would reach no body.  The
    navigator-side values are the body's own with its ``nav_override`` laid over them.

    Parameters:
        bodies: The scene's bodies.
        source: The label that begins the error message.

    Raises:
        SimSceneValidationError: If a body sets any of :data:`BODY_SHAPE_KEYS` and neither
            it nor its ``nav_override`` sets a ``name``.
    """
    for index, body in enumerate(bodies):
        override = body.nav_override
        named = body.name is not None or (override is not None and override.name is not None)
        for key in BODY_SHAPE_KEYS:
            own = getattr(body, key)
            overridden = None if override is None else getattr(override, key)
            if (own is not None or overridden is not None) and not named:
                raise SimSceneValidationError.for_key(
                    source,
                    f'bodies[{index}].{key}: the navigator looks up body-shape '
                    f'attributes by the body name. Give the body a name.',
                    at=f'bodies[{index}].{key}',
                    reads=[
                        f'bodies[{index}].{key}',
                        f'bodies[{index}].nav_override.{key}',
                        f'bodies[{index}].name',
                        f'bodies[{index}].nav_override.name',
                    ],
                )


def uncovered_fraction(passband: Passband) -> float:
    """The share of a passband's solar-weighted light outside :data:`TITAN_HAZE_SPAN_NM`.

    Parameters:
        passband: The passband.

    Returns:
        The weight below the span's first wavelength or above its last.
    """
    wavelength = passband.wavelength_nm
    low, high = TITAN_HAZE_SPAN_NM
    outside = (wavelength < low) | (wavelength > high)
    return float(np.sum(passband.weight[outside]))


def methane_band_fraction(passband: Passband) -> float:
    """The share of a passband's solar-weighted light in the methane band cores.

    Parameters:
        passband: The passband.

    Returns:
        The weight within :data:`METHANE_BANDS_NM`.
    """
    wavelength = passband.wavelength_nm
    inside = np.zeros(wavelength.shape, dtype=np.bool_)
    for center, half_width in METHANE_BANDS_NM:
        inside |= np.abs(wavelength - center) <= half_width
    return float(np.sum(passband.weight[inside]))


def check_model_atmosphere_filters(scene: Scene, *, source: str) -> None:
    """Refuse a Titan haze in a filter the haze is not modeled in.

    Titan's haze depends on wavelength, so it needs the camera's passbands, and its
    model leaves out methane absorption and covers :data:`TITAN_HAZE_SPAN_NM`.

    Parameters:
        scene: The typed scene.
        source: The label that begins the error message.

    Raises:
        SimSceneValidationError: If a body takes Titan's haze and the camera has no
            passband table, or the scene's filter is a methane-band or methane-window
            filter, or too much of its light falls outside the modeled span.
    """
    hazy = [
        f'bodies[{index}].atmosphere.haze_model'
        for index, body in enumerate(scene.bodies or ())
        if body.atmosphere is not None and body.atmosphere.haze_model is not None
    ]
    if not hazy:
        return
    instrument = scene.instrument
    if not has_passbands(instrument):
        raise SimSceneValidationError.for_key(
            source,
            f"Titan's haze depends on wavelength. "
            f'The camera {instrument!r} does not list a passband table.',
            at=hazy[0],
            reads=[*hazy, 'instrument'],
        )
    detector_filter = None if scene.detector is None else scene.detector.filter
    passband = solar_weighted_passband(instrument, detector_filter)
    # Methane-band and methane-window filters are out of scope (#1189).
    in_methane = any(
        element.startswith(_METHANE_FILTER_PREFIXES) for element in passband.filter_name.split('+')
    )
    if in_methane:
        raise SimSceneValidationError.for_key(
            source,
            f"Titan's haze is not modeled in methane-band or methane-window "
            f'filters. Methane absorbs the light of a methane-band filter. '
            f'The light of a methane-window filter reaches the surface. '
            f'The scene uses {passband.filter_name!r}.',
            at='detector.filter',
            reads=['detector.filter', 'instrument', *hazy],
        )
    in_bands = methane_band_fraction(passband)
    if in_bands > MAX_METHANE_BAND_FRACTION:
        raise SimSceneValidationError.for_key(
            source,
            f"Titan's haze is not modeled where methane absorbs. "
            f'{in_bands:.0%} of the light of {passband.filter_name!r} falls in the cores of '
            f'the methane bands.',
            at='detector.filter',
            reads=['detector.filter', 'instrument', *hazy],
        )
    outside = uncovered_fraction(passband)
    if outside > MAX_UNCOVERED_FRACTION:
        low, high = TITAN_HAZE_SPAN_NM
        raise SimSceneValidationError.for_key(
            source,
            f"Titan's haze is modeled from {low:g} to {high:g} nm. "
            f'{outside:.0%} of the light of {passband.filter_name!r} lies outside that span.',
            at='detector.filter',
            reads=['detector.filter', 'instrument', *hazy],
        )


def _unmeasured_disc_error(
    body: Body, reason: str, *, source: str | None, index: int | None, at: str
) -> UnmeasuredDiscError:
    """The refusal of a body whose measured photometry does not cover the scene.

    Parameters:
        body: The refused body.
        reason: What is wrong.
        source: The label that begins the message, or None for a message without a place.
        index: The body's position in the scene's ``bodies`` list, or None when unknown.
        at: The key that the refusal names beside the body's own: ``'detector.filter'`` or
            ``'sun.phase_angle'``.

    Returns:
        The error, with its issue when ``source`` and ``index`` are given.
    """
    if source is None or index is None:
        return UnmeasuredDiscError(reason, body_name=body.name)
    # A mesh body refuses a law or an exponent of its own, so only its albedo clears it.
    names = (
        ('normal_albedo',)
        if body.effective_shape_model() == 'polyhedral_mesh'
        else ('photometric_law', 'minnaert_k', 'normal_albedo')
    )
    keys = [f'bodies[{index}].{key}' for key in names]
    issue = Issue(source, keys[0], reason, (at, *keys))
    return UnmeasuredDiscError(str(issue), body_name=body.name, issues=(issue,))


def unmeasured_filter_error(
    body: Body, filter_name: str | None, *, source: str | None = None, index: int | None = None
) -> UnmeasuredDiscError:
    """The refusal of a body whose row has Minnaert curves but none for the scene's filter.

    Parameters:
        body: The refused body.
        filter_name: The scene's filter combination, or None for a camera without a filter
            table.
        source: The label that begins the message, or None for a message without a place.
        index: The body's position in the scene's ``bodies`` list, or None when unknown.

    Returns:
        The error.
    """
    entry = body_albedo_row(body.name)
    assert entry is not None
    assert entry.minnaert_curves is not None
    where = 'a camera without a filter table' if filter_name is None else f'filter {filter_name}'
    # A mesh body is drawn with Lambert shading and refuses a law or an exponent of its own.
    offer = (
        'a normal_albedo'
        if body.effective_shape_model() == 'polyhedral_mesh'
        else 'a photometric_law, a minnaert_k, or a normal_albedo'
    )
    reason = (
        f'{body.name} has no measured disc photometry in {where}: the measured filters are '
        f'{", ".join(sorted(entry.minnaert_curves))}. State {offer} of its own to draw it here.'
    )
    return _unmeasured_disc_error(body, reason, source=source, index=index, at='detector.filter')


def check_body_photometry(scene: Scene, index: int, *, source: str) -> None:
    """Refuse a body that has no measured disc photometry in the scene's filter or phase.

    A body whose albedo row has Minnaert curves and that states none of ``photometric_law``,
    ``minnaert_k``, and ``normal_albedo`` is refused when the scene's filter combination has
    no curve, or when the phase of the Sun on the body, as the renderer reads it from the
    scene's Sun keys and the body's place in the frame, is outside the selected curve's
    measured range.  Whether the body reaches the frame does not matter.

    Parameters:
        scene: The typed scene.
        index: The body's position in the scene's ``bodies`` list.
        source: The label that begins the message, such as the path of the scene file.

    Raises:
        UnmeasuredDiscError: If the body is refused.
    """
    body = (scene.bodies or ())[index]
    # The renderer names an unnamed body by its position, so the row is looked up by that name.
    body = dataclasses.replace(body, name=body.name_at(index))
    entry = body_albedo_row(body.name)
    if entry is None or entry.minnaert_curves is None:
        return
    if body.photometric_law is not None or body.minnaert_k is not None:
        return
    if body.normal_albedo is not None:
        return
    filter_name = resolve_filter_combination(
        scene.instrument, None if scene.detector is None else scene.detector.filter
    )
    curve = body_minnaert_curve(body.name, filter_name)
    if curve is None:
        raise unmeasured_filter_error(body, filter_name, source=source, index=index)
    _, phase_deg = body.light_angles(
        scene.sun, (scene.size_v, scene.size_u), frame_rad_per_px(scene, scene_readout(scene))
    )
    try:
        minnaert_curve_albedo(curve, math.radians(phase_deg), name=body.name or '')
    except UnmeasuredPhaseError as error:
        raise _unmeasured_disc_error(
            body, str(error), source=source, index=index, at='sun.phase_angle'
        ) from error


def check_scene_photometry(scene: Scene, *, source: str = 'sim_params') -> None:
    """Refuse a scene whose bodies have no measured disc photometry (see
    :func:`check_body_photometry`).

    Parameters:
        scene: The typed scene.
        source: The label that begins the message, such as the path of the scene file.

    Raises:
        UnmeasuredDiscError: If a body is refused.
    """
    for index in range(len(scene.bodies or ())):
        check_body_photometry(scene, index, source=source)
