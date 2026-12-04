"""The radial layout of each ring feature kind, shared by the simulator's two sides.

A ring feature's kind decides its radial layout: whether it spans a band from its orbit
out to a widened orbit, which side of its orbit a one-sided feature fills, where its
optical depth steps or bends, which of its boundaries the navigator fits, and how far
from its orbit its optical depth can reach.  The image-side renderer
(``spindoctor.sim.render.rings``) and the navigator-side predicted-ring renderer
(``spindoctor.nav_model.simulated.predicted_ring``) both read the layout from
:func:`ring_feature_layout`, so the kinds are told apart in one place: a table keyed by
kind, with one builder per kind.

Every length in a layout is in the caller's radial unit.  The builder scales the
feature's ring-plane pixel keys by its ``scale`` argument: the oversampling factor on
the image side, which draws on the render grid, and 1 on the navigator side, which
predicts on the detector grid.  The radii themselves come from the feature's orbit
(:func:`spindoctor.sim.shared.ring.compute_orbit_radii`).  Each radius in a layout is a
:data:`RingRadius`, which says where the radius lies relative to the orbit.

The module reads only the idealized feature types, so a layout carries only catalog
knowledge, which both sides are entitled to (see ``spindoctor.sim.scene``).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

from spindoctor.sim.scene.fields import RING_SIDE_DEFAULTS

if TYPE_CHECKING:  # pragma: no cover - typing-only import
    from spindoctor.sim.scene.idealized_ring import (
        IdealizedRingFeatureEdge,
        IdealizedRingFeatureEntry,
        IdealizedRingFeatureGap,
        IdealizedRingFeatureRamp,
        IdealizedRingFeatureRinglet,
        IdealizedRingFeatureWave,
        RingSide,
    )

__all__ = [
    'RING_LAYOUT_KINDS',
    'WAVE_UNDERFLOW_DAMPINGS',
    'RingEdgeLayout',
    'RingEdgeType',
    'RingFeatureLayout',
    'RingProfile',
    'RingRadius',
    'RingSlope',
    'RingWave',
    'ring_feature_layout',
]

WAVE_UNDERFLOW_DAMPINGS: float = 750.0
"""Damping lengths past which a wave train's tau is exactly 0.0.

exp(-x) underflows to exactly 0.0 in float64 before x reaches 750, so the radial
bound that uses this stays exact rather than approximate.
"""

#: The form of a feature's optical-depth profile across radius: ``band`` is constant
#: from the orbit to the widened orbit, ``step`` constant on one side of the orbit,
#: ``ramp`` linear across a band, and ``wave`` a damped sinusoid outward of the orbit.
RingProfile = Literal['band', 'step', 'ramp', 'wave']

#: A radius of a feature at each longitude: ``orbit`` is the orbit radius, ``widened``
#: the radius of the orbit widened by the feature's width
#: (:meth:`~spindoctor.sim.shared.ring.RingOrbit.widened`), and ``linear_end`` the
#: radius one width outward of the orbit radius, where a ramp's linear part ends.  On an
#: eccentric orbit the last two differ, because widening the orbit keeps its ``ae``.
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
            kinds without a band.
        slope: The linear part of a ramp's profile; None for the other kinds.
        wave: The shape of a density wave; None for the other kinds.
        breakpoints: The radii where the optical depth steps or bends, at which the
            image side cuts a pixel's footprint.  A wave's profile is smooth outward of
            its launch, and the image side cuts the pixels near its launch into fine
            cells instead, so a wave lists none.
        edges: The boundaries that the navigator fits.
        inward_reach: How far inward of the orbit's smallest radius the optical depth
            can be nonzero; infinite for an edge that fills inward.
        outward_reach: How far outward of the orbit's largest radius the optical depth
            can be nonzero; infinite for an edge that fills outward.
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


def _band(
    feature: IdealizedRingFeatureRinglet | IdealizedRingFeatureGap,
    scale: float,
    *,
    subtracts: bool,
) -> RingFeatureLayout:
    """Return the layout of a band of constant optical depth from the orbit outward."""
    width = float(feature.width_px) * scale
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
        outward_reach=width,
    )


def _ringlet_layout(feature: IdealizedRingFeatureRinglet, scale: float) -> RingFeatureLayout:
    """Return a ringlet's layout: a band that adds its optical depth."""
    return _band(feature, scale, subtracts=False)


def _gap_layout(feature: IdealizedRingFeatureGap, scale: float) -> RingFeatureLayout:
    """Return a gap's layout: a band whose optical depth is subtracted."""
    return _band(feature, scale, subtracts=True)


def _edge_layout(feature: IdealizedRingFeatureEdge, scale: float) -> RingFeatureLayout:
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


def _ramp_layout(feature: IdealizedRingFeatureRamp, scale: float) -> RingFeatureLayout:
    """Return a ramp's layout: a linear change across a band, sharp at its ``tau`` end.

    Only the sharp end is a fittable boundary; the linear end fades
    smoothly into the background, without a step for a fit to find.
    """
    tau = float(feature.tau)
    width = float(feature.width_px) * scale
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


def _wave_layout(feature: IdealizedRingFeatureWave, scale: float) -> RingFeatureLayout:
    """Return a density wave's layout: a damped train launched at the orbit.

    The navigator fits the launch radius as the wave's single catalog boundary.
    """
    damping = float(feature.density_wave_damping_px) * scale
    return RingFeatureLayout(
        profile='wave',
        tau=float(feature.tau),
        subtracts=False,
        side=None,
        width=None,
        slope=None,
        wave=RingWave(wavelength=float(feature.wavelength_px) * scale, damping=damping),
        breakpoints=(),
        edges=(RingEdgeLayout('edge', widened=False),),
        inward_reach=0.0,
        outward_reach=damping * WAVE_UNDERFLOW_DAMPINGS,
    )


# Each builder takes its own kind's feature type; the table is keyed by the ``kind``
# tag that picks that type, so a feature always reaches the builder of its type.
_LAYOUT_BUILDERS: dict[str, Callable[[Any, float], RingFeatureLayout]] = {
    'ringlet': _ringlet_layout,
    'gap': _gap_layout,
    'edge': _edge_layout,
    'ramp': _ramp_layout,
    'wave': _wave_layout,
}

#: The ring feature kinds that have a layout builder.
RING_LAYOUT_KINDS: tuple[str, ...] = tuple(_LAYOUT_BUILDERS)


def ring_feature_layout(feature: IdealizedRingFeatureEntry, *, scale: float) -> RingFeatureLayout:
    """Return a ring feature's radial layout.

    Parameters:
        feature: The ring feature, as either side's typed scene holds it.
        scale: The caller's radial units per ring-plane pixel: the oversampling factor
            on the image side, and 1 on the navigator side.

    Returns:
        The layout, its lengths in the caller's radial unit.
    """
    return _LAYOUT_BUILDERS[feature.kind](feature, scale)
