"""The radial layout of each ring feature kind, shared by the simulator's two sides.

A ring feature's kind decides its radial layout: whether it spans a band from its orbit
out to a widened orbit, which side of its orbit a one-sided feature fills, where its
optical depth steps or bends, which of its boundaries the navigator fits, and how far
from its orbit its optical depth can reach.  The image-side renderer
(``spindoctor.sim.render.rings``) and the catalog writer
(``spindoctor.sim.scene.ring_catalog``) both read the layout from
:func:`ring_feature_layout`, so the kinds are told apart in one place: a table keyed by
kind, with one builder per kind.

Every length in a layout is in the caller's radial unit.  The builder scales the
feature's lengths by its ``scale`` argument: the oversampling factor on
the image side, which draws on the render grid, and 1 on the navigator side, which
predicts on the detector grid.  A length in km is first divided by the ring
system's ``km_per_pixel``.  The radii themselves come from the feature's orbit
(:func:`spindoctor.sim.shared.ring.compute_orbit_radii`), and the outer edge of a band
from :func:`band_outer_orbit`.  Each radius in a layout is a :data:`RingRadius`, which
says where the radius lies relative to the orbit.

The module reads only the idealized feature types, so a layout carries only catalog
knowledge, which both sides are entitled to (see ``spindoctor.sim.scene``).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal, cast

from spindoctor.sim.scene.fields import RING_SIDE_DEFAULTS
from spindoctor.sim.shared.ring import RingOrbit, orbit_radial_bounds, ring_orbit
from spindoctor.sim.shared.ring_projection import RingProjection

if TYPE_CHECKING:  # pragma: no cover - typing-only import
    from spindoctor.sim.scene.idealized_ring import (
        IdealizedRingFeatureEdge,
        IdealizedRingFeatureEntry,
        IdealizedRingFeatureEnvelope,
        IdealizedRingFeatureGap,
        IdealizedRingFeatureRamp,
        IdealizedRingFeatureRinglet,
        IdealizedRingFeatureWave,
        RingSide,
    )

__all__ = [
    'ENVELOPE_GAUSSIAN_SIGMAS',
    'ENVELOPE_STEP_KM',
    'RING_LAYOUT_KINDS',
    'WAVE_UNDERFLOW_DAMPINGS',
    'RingEdgeLayout',
    'RingEdgeType',
    'RingEnvelope',
    'RingFeatureLayout',
    'RingProfile',
    'RingRadius',
    'RingSlope',
    'RingWave',
    'band_outer_orbit',
    'ring_feature_layout',
    'ring_height_shift',
    'ring_system_reach_px',
]

WAVE_UNDERFLOW_DAMPINGS: float = 750.0
"""Damping lengths past which a wave train's tau is exactly 0.0.

exp(-x) underflows to exactly 0.0 in float64 before x reaches 750, so the radial
bound that uses this stays exact rather than approximate.
"""

ENVELOPE_GAUSSIAN_SIGMAS: float = 8.0
"""Standard deviations past which a Gaussian envelope's tau is exactly 0.0.

The profile is cut there, where it has fallen to 1.3e-14 of its peak, so that the
radial bound the renderer uses stays exact and the cut is far below any rendered value.
"""

ENVELOPE_STEP_KM: float = 0.01
"""The longest stretch of a tabulated envelope, in km, that the renderer treats as a step.

Where two adjacent samples of a table lie at most this far apart and differ in level, the
profile jumps between them.  At 10 m the jump is far narrower than a pixel of any camera,
so the renderer cuts a pixel's footprint at both samples instead of reading the table at
the pixel center.
"""

#: The form of a feature's optical-depth profile across radius: ``band`` is constant
#: from the orbit to the widened orbit, ``step`` constant on one side of the orbit,
#: ``ramp`` linear across a band, ``wave`` a damped sinusoid outward of the orbit, and
#: ``envelope`` a smooth Gaussian or tabulated shape about the orbit.
RingProfile = Literal['band', 'step', 'ramp', 'wave', 'envelope']

#: A radius of a feature at each longitude: ``orbit`` is the orbit radius, ``widened``
#: the radius of the band's outer edge (:func:`band_outer_orbit`: the orbit widened by
#: the feature's width, :meth:`~spindoctor.sim.shared.ring.RingOrbit.widened`, or the
#: band's own outer orbit), and ``linear_end`` the radius one width outward of the orbit
#: radius, where a ramp's linear part ends.  On an eccentric orbit the last two differ,
#: because widening the orbit keeps its ``ae``.
RingRadius = Literal['orbit', 'widened', 'linear_end']

#: Which boundary of a feature an edge is: the ``inner`` or ``outer`` side of a band,
#: or the single catalog boundary of a feature that has one (``edge``).
RingEdgeType = Literal['inner', 'outer', 'edge']


@dataclass(frozen=True)
class RingEdgeLayout:
    """One boundary of a ring feature, as the navigator fits it.

    Parameters:
        edge_type: Which boundary of the feature this is.
        widened: Whether the boundary follows the widened orbit; otherwise it follows
            the orbit.
    """

    edge_type: RingEdgeType
    widened: bool


@dataclass(frozen=True)
class RingSlope:
    """The linear part of a ramp's profile, from the orbit to its linear end.

    Parameters:
        rate: The change in optical depth per radial unit: positive for a ramp that
            rises outward, negative for one that falls.
        capped: Whether the widened orbit can end the linear part early.  An outward
            ramp drops to zero at the widened orbit, which on an eccentric orbit can lie
            inward of the linear end.
    """

    rate: float
    capped: bool


@dataclass(frozen=True)
class RingWave:
    """The shape of a density wave's profile.

    Parameters:
        wavelength: The radial wavelength, in the caller's radial unit.
        damping: The radial e-folding length of the envelope, in the same unit.
    """

    wavelength: float
    damping: float


@dataclass(frozen=True)
class RingEnvelope:
    """The shape of a smooth envelope's profile: a Gaussian or a table.

    Parameters:
        sigma: A Gaussian's standard deviation, in the caller's radial unit; None for a
            tabulated envelope.
        offsets: A table's sample radii, outward of the orbit, in increasing order and in
            the caller's radial unit; empty for a Gaussian.
        levels: A table's relative optical depths, scaled so the largest is 1; empty for a
            Gaussian.
        steps: The offsets where a table's optical depth jumps, in increasing order and
            in the caller's radial unit.  They are the two samples of each stretch of at
            most :data:`ENVELOPE_STEP_KM` across which the level changes, and each end of
            the table whose level is above zero, where the profile drops to zero.  Empty
            for a Gaussian, which is smooth.
    """

    sigma: float | None
    offsets: tuple[float, ...] = ()
    levels: tuple[float, ...] = ()
    steps: tuple[float, ...] = ()


@dataclass(frozen=True)
class RingFeatureLayout:
    """The radial layout of one ring feature, in the caller's radial unit.

    Parameters:
        profile: The form of the feature's optical-depth profile.
        tau: The feature's optical depth.
        subtracts: Whether the feature's optical depth is taken away from the features
            under it (a gap) rather than added to them.
        side: The side of its orbit that a one-sided feature fills, or the end of a
            ramp that carries ``tau``; None for the kinds without a side.
        width: The band's radial width, which places the widened orbit; None for the
            kinds without a band and for a band with its own outer orbit.
        slope: The linear part of a ramp's profile; None for the other kinds.
        wave: The shape of a density wave; None for the other kinds.
        breakpoints: The radii where the optical depth steps or bends, at which the
            image side cuts a pixel's footprint.  A wave's profile is smooth outward of
            its launch, and the image side cuts the pixels near its launch into fine
            cells instead, so a wave's list is empty.  An envelope's list is empty too,
            and a table's jumps are its envelope's ``steps``.
        edges: The boundaries that the navigator fits.
        inward_reach: How far inward of the orbit's smallest radius the optical depth
            can be nonzero; infinite for an edge that fills inward.
        outward_reach: How far outward of the orbit's largest radius the optical depth
            can be nonzero; infinite for an edge that fills outward.  A band with its own
            outer orbit reaches 0 past it, and the caller bounds it by the outer orbit.
        envelope: The shape of a smooth envelope; None for the other kinds.
    """

    profile: RingProfile
    tau: float
    subtracts: bool
    side: RingSide | None
    width: float | None
    slope: RingSlope | None
    wave: RingWave | None
    breakpoints: tuple[RingRadius, ...]
    edges: tuple[RingEdgeLayout, ...]
    inward_reach: float
    outward_reach: float
    envelope: RingEnvelope | None = None


def _width(
    feature: IdealizedRingFeatureRinglet | IdealizedRingFeatureGap | IdealizedRingFeatureRamp,
    scale: float,
    km_per_pixel: float,
) -> float | None:
    """Return a band's width in the caller's unit, or None for a band with an outer orbit."""
    if feature.width_km is None:
        return None
    return feature.width_km / km_per_pixel * scale


def _band(
    feature: IdealizedRingFeatureRinglet | IdealizedRingFeatureGap,
    scale: float,
    km_per_pixel: float,
    *,
    subtracts: bool,
) -> RingFeatureLayout:
    """Return the layout of a band of constant optical depth from the orbit outward."""
    width = _width(feature, scale, km_per_pixel)
    return RingFeatureLayout(
        profile='band',
        tau=float(feature.tau),
        subtracts=subtracts,
        side=None,
        width=width,
        slope=None,
        wave=None,
        breakpoints=('orbit', 'widened'),
        edges=(RingEdgeLayout('inner', widened=False), RingEdgeLayout('outer', widened=True)),
        inward_reach=0.0,
        outward_reach=0.0 if width is None else width,
    )


def _ringlet_layout(
    feature: IdealizedRingFeatureRinglet, scale: float, km_per_pixel: float
) -> RingFeatureLayout:
    """Return a ringlet's layout: a band that adds its optical depth."""
    return _band(feature, scale, km_per_pixel, subtracts=False)


def _gap_layout(
    feature: IdealizedRingFeatureGap, scale: float, km_per_pixel: float
) -> RingFeatureLayout:
    """Return a gap's layout: a band whose optical depth is subtracted."""
    return _band(feature, scale, km_per_pixel, subtracts=True)


def _edge_layout(
    feature: IdealizedRingFeatureEdge, scale: float, km_per_pixel: float
) -> RingFeatureLayout:
    """Return an edge's layout: constant optical depth on one side of the orbit."""
    side = cast('RingSide', RING_SIDE_DEFAULTS['edge']) if feature.side is None else feature.side
    fills_inward = side == 'in'
    return RingFeatureLayout(
        profile='step',
        tau=float(feature.tau),
        subtracts=False,
        side=side,
        width=None,
        slope=None,
        wave=None,
        breakpoints=('orbit',),
        edges=(RingEdgeLayout('edge', widened=False),),
        inward_reach=math.inf if fills_inward else 0.0,
        outward_reach=0.0 if fills_inward else math.inf,
    )


def _ramp_layout(
    feature: IdealizedRingFeatureRamp, scale: float, km_per_pixel: float
) -> RingFeatureLayout:
    """Return a ramp's layout: a linear change across a band, sharp at its ``tau`` end.

    Only the sharp end is a fittable boundary; the linear end fades
    smoothly into the background, without a step for a fit to find.
    """
    tau = float(feature.tau)
    # A ramp sets exactly one of its two width keys (the scene's rule).
    width = cast(float, _width(feature, scale, km_per_pixel))
    side = feature.effective_side()
    outward = side == 'out'
    return RingFeatureLayout(
        profile='ramp',
        tau=tau,
        subtracts=False,
        side=side,
        width=width,
        slope=RingSlope(rate=tau / width, capped=True)
        if outward
        else RingSlope(rate=-tau / width, capped=False),
        wave=None,
        breakpoints=('orbit', 'linear_end', 'widened') if outward else ('orbit', 'linear_end'),
        edges=(
            (RingEdgeLayout('outer', widened=True),)
            if outward
            else (RingEdgeLayout('inner', widened=False),)
        ),
        inward_reach=0.0,
        outward_reach=width,
    )


def _wave_layout(
    feature: IdealizedRingFeatureWave, scale: float, km_per_pixel: float
) -> RingFeatureLayout:
    """Return a density wave's layout: a damped train launched at the orbit.

    The navigator fits the launch radius as the wave's single catalog boundary.
    """
    damping = feature.density_wave_damping_km / km_per_pixel * scale
    return RingFeatureLayout(
        profile='wave',
        tau=float(feature.tau),
        subtracts=False,
        side=None,
        width=None,
        slope=None,
        wave=RingWave(
            wavelength=feature.wavelength_km / km_per_pixel * scale,
            damping=damping,
        ),
        breakpoints=(),
        edges=(RingEdgeLayout('edge', widened=False),),
        inward_reach=0.0,
        outward_reach=damping * WAVE_UNDERFLOW_DAMPINGS,
    )


def _envelope_layout(
    feature: IdealizedRingFeatureEnvelope, scale: float, km_per_pixel: float
) -> RingFeatureLayout:
    """Return a smooth envelope's layout: a Gaussian or tabulated shape about the orbit.

    The layout has no edges, so a fit has none to lock onto, even where a tabulated
    profile starts or ends at a nonzero level and the render is sharp there.  A table's
    jumps are listed as its envelope's ``steps``, where the image side cuts footprints.
    """
    tau = float(feature.tau)
    if feature.profile is None:
        fwhm = cast(float, feature.fwhm_km) / km_per_pixel
        sigma = fwhm * scale / (2.0 * math.sqrt(2.0 * math.log(2.0)))
        envelope = RingEnvelope(sigma=sigma)
        inward = outward = ENVELOPE_GAUSSIAN_SIGMAS * sigma
    else:
        peak = max(point.level for point in feature.profile)
        offsets = tuple(point.offset_km / km_per_pixel * scale for point in feature.profile)
        levels = tuple(point.level / peak for point in feature.profile)
        step = ENVELOPE_STEP_KM / km_per_pixel * scale
        steps = {
            offset
            for i in range(len(offsets) - 1)
            if offsets[i + 1] - offsets[i] <= step and levels[i + 1] != levels[i]
            for offset in (offsets[i], offsets[i + 1])
        }
        # The profile is zero outside the table, so an end above zero is a jump too.
        steps.update(offsets[end] for end in (0, -1) if levels[end] > 0.0)
        envelope = RingEnvelope(
            sigma=None, offsets=offsets, levels=levels, steps=tuple(sorted(steps))
        )
        inward = max(0.0, -envelope.offsets[0])
        outward = max(0.0, envelope.offsets[-1])
    return RingFeatureLayout(
        profile='envelope',
        tau=tau,
        subtracts=False,
        side=None,
        width=None,
        slope=None,
        wave=None,
        breakpoints=(),
        edges=(),
        inward_reach=inward,
        outward_reach=outward,
        envelope=envelope,
    )


# Each builder takes its own kind's feature type; the table is keyed by the ``kind``
# tag that picks that type, so a feature always reaches the builder of its type.
_LAYOUT_BUILDERS: dict[str, Callable[[Any, float, float], RingFeatureLayout]] = {
    'ringlet': _ringlet_layout,
    'gap': _gap_layout,
    'edge': _edge_layout,
    'ramp': _ramp_layout,
    'wave': _wave_layout,
    'envelope': _envelope_layout,
}

#: The ring feature kinds that have a layout builder.
RING_LAYOUT_KINDS: tuple[str, ...] = tuple(_LAYOUT_BUILDERS)


def ring_feature_layout(
    feature: IdealizedRingFeatureEntry, *, scale: float, km_per_pixel: float
) -> RingFeatureLayout:
    """Return a ring feature's radial layout.

    Parameters:
        feature: The ring feature, as either side's typed scene holds it.
        scale: The caller's radial units per ring-plane pixel: the oversampling factor
            on the image side, and 1 on the navigator side.
        km_per_pixel: The ring system's scale, in km per ring-plane pixel, which turns a
            length given in km into ring-plane pixels.

    Returns:
        The layout, its lengths in the caller's radial unit.
    """
    return _LAYOUT_BUILDERS[feature.kind](feature, scale, km_per_pixel)


def band_outer_orbit(
    feature: IdealizedRingFeatureEntry,
    orbit: RingOrbit,
    layout: RingFeatureLayout,
    *,
    km_per_pixel: float,
    prepare: Callable[[RingOrbit], RingOrbit],
) -> RingOrbit | None:
    """Return the orbit of a band's outer edge, in the caller's radial unit.

    A band's outer edge is its own outer orbit when the feature gives one, and otherwise
    the orbit widened by the band's width.  The caller's ``prepare`` takes the outer
    orbit from ring-plane pixels to the caller's own orbit, as it took the feature's
    orbit to ``orbit``: the image side applies its planted orbit error and scales to the
    render grid, and the navigator side leaves it as it is.

    Parameters:
        feature: The ring feature, as either side's typed scene holds it.
        orbit: The feature's orbit, as the caller holds it.
        layout: The feature's layout, from :func:`ring_feature_layout`.
        km_per_pixel: The ring system's scale, in km per ring-plane pixel.
        prepare: Takes an orbit in ring-plane pixels to the caller's orbit.

    Returns:
        The outer edge's orbit, or None for a kind without a band.
    """
    outer = getattr(feature, 'outer_orbit', None)
    if outer is not None:
        return prepare(ring_orbit(outer, km_per_pixel=km_per_pixel))
    if layout.width is None:
        return None
    return orbit.widened(layout.width)


def ring_height_shift(opening_deg_obs: float, focal_px: float) -> tuple[float, float]:
    """How a height shows as a radial shift, for the reach that selects a projection.

    The shift is that of the perspective view at the focal length, which holds the
    orthographic view's shift.

    Parameters:
        opening_deg_obs: The observer's ring opening angle in degrees.
        focal_px: The focal length in ring-plane pixels.

    Returns:
        ``(p, q)`` as in :meth:`RingProjection.height_shift`, or ``(0, 0)`` for an edge-on
        view, where a height does not shift the radius.
    """
    if math.sin(math.radians(opening_deg_obs)) == 0.0:
        return 0.0, 0.0
    distance = focal_px if math.isfinite(focal_px) and focal_px > 0.0 else None
    return RingProjection(opening_deg_obs, 0.0, distance=distance).height_shift()


def ring_system_reach_px(
    features: tuple[IdealizedRingFeatureEntry, ...],
    *,
    km_per_pixel: float,
    height_shift: tuple[float, float] = (0.0, 0.0),
) -> float:
    """How far a ring system's farthest edge lies from its center, in ring-plane pixels.

    The reach of a feature is the farthest radius that its catalog orbit, or its band's
    outer edge, can take at any longitude and epoch.  It includes the eccentricity, the
    radial modes, the edge wave, and the height of the edge as the view shifts it.  It
    adds the outward reach of the feature's profile (an envelope's tail, a density
    wave's train) to the orbit's largest radius.  The drawn feature's planted orbit error
    and kinks are not part of the catalog orbit, so the reach leaves them out.  The
    renderer and the navigator both read the catalog orbit and the layout.  Both pick the
    same projection.

    Parameters:
        features: The ring system's features.
        km_per_pixel: The ring system's scale, in km per ring-plane pixel.
        height_shift: The view's ``(p, q)`` of :func:`ring_height_shift`, which turns the
            inclination modes' heights into radial shifts.

    Returns:
        The largest radius, infinite when a feature's profile has no outer end, or 0 for a
        system without a feature.
    """
    reach = 0.0
    for feature in features:
        orbit = ring_orbit(feature.orbit, km_per_pixel=km_per_pixel)
        layout = ring_feature_layout(feature, scale=1.0, km_per_pixel=km_per_pixel)
        outer = band_outer_orbit(
            feature, orbit, layout, km_per_pixel=km_per_pixel, prepare=lambda edge: edge
        )
        # The profile drawn about the orbit reaches the layout's outward reach past the
        # orbit's largest radius.  A sheet that fills outward has an infinite reach.
        profile_reach = layout.outward_reach
        for edge, extra in ((orbit, profile_reach), (outer, 0.0)):
            if edge is not None:
                shifted = replace(
                    edge, height_to_radius=height_shift[0], height_per_radius=height_shift[1]
                )
                reach = max(reach, orbit_radial_bounds(shifted)[1] + extra)
    return reach
