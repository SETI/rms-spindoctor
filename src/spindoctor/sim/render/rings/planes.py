"""The ring planes of a system: one per distinct vertical thickness.

The vertical thickness of a ring feature (``thickness_km``) sets the least elevation,
above the ring plane, at which the feature is drawn.  A plane seen edge-on is a
line of that thickness and not a curve of zero width.  The thickness converts to an
elevation at the system's largest drawn radius, ``thickness / (2 * R)``.  At that elevation
the system's outermost ellipse is as wide as the thickness.  Every feature converts at the
same ``R``.  Two features of one thickness therefore share one elevation.  A feature of a
different thickness has its own.

The renderer draws the features of each distinct elevation as one plane at that elevation.
Where the view and the Sun are both higher than the thicknesses, the features of different
thicknesses are drawn as one plane.  Otherwise a thick feature such as the F ring does not
widen a thin one such as the A ring.
"""

import functools
from dataclasses import dataclass

from spindoctor.sim.scene.ring_drawn import drawn_feature, drawn_orbit, max_drawn_radius
from spindoctor.sim.scene.truth_ring import RingFeatureEntry, RingSystem
from spindoctor.sim.shared.ring import RingOrbit, ring_orbit
from spindoctor.sim.shared.ring_layout import band_outer_orbit, ring_feature_layout

__all__ = [
    'PlaneGroup',
    'PlaneInclinations',
    'plane_groups',
    'ring_thickness_inclinations',
]


@dataclass(frozen=True)
class PlaneInclinations:
    """The sine of the least elevation at which each feature is drawn.

    Parameters:
        features: One value for each feature of the system, in order.
        system: The value for the system's own ``thickness_km``.  A system without a
            feature takes it.  Where the system has features, the moonlets are drawn with
            the plane of its thickest feature, whatever this value is (see
            :func:`plane_groups`).
    """

    features: tuple[float, ...]
    system: float


def ring_thickness_inclinations(
    ring_system: RingSystem, *, km_per_pixel: float, epoch: float = 0.0, time: float = 0.0
) -> PlaneInclinations:
    """The sine of the least elevation, above the ring plane, at which each feature is drawn.

    A feature's thickness is its own ``thickness_km``, or the system's when it does not set one.
    Its value is ``thickness / (2 * R)`` with ``R`` the largest radius, over longitude, of
    any feature's drawn orbit (the catalog orbit with its planted orbit error, modes, edge
    wave, and kinks applied) or its band's outer orbit, at the scene's time.  A plane lit
    edge-on takes the same value as the Sun's elevation: sunlight reaches the rim of the
    slab and little else.

    Parameters:
        ring_system: The scene's typed ``ring_system`` block.
        km_per_pixel: The ring system's scale, in km per ring-plane pixel.
        epoch: The ring epoch, in TDB seconds.
        time: The scene time, in TDB seconds.

    Returns:
        The sines, each at most 1.  A feature of thickness 0 is 0.  Every value of
        a system without features is also 0.
    """
    features = ring_system.features or ()
    system_thickness = float(ring_system.thickness_km or 0.0)
    thicknesses = tuple(
        system_thickness if f.thickness_km is None else float(f.thickness_km) for f in features
    )
    reach = 0.0
    for feature in features:

        def displaced(
            catalog: RingOrbit, *, feature: RingFeatureEntry = feature, outer: bool = False
        ) -> RingOrbit:
            """The catalog orbit with the feature's planted orbit error and kinks applied."""
            return drawn_orbit(catalog, feature, km_per_pixel=km_per_pixel, outer=outer)

        orbit = displaced(ring_orbit(feature.orbit, km_per_pixel=km_per_pixel))
        layout = ring_feature_layout(drawn_feature(feature), scale=1.0, km_per_pixel=km_per_pixel)
        outer = band_outer_orbit(
            drawn_feature(feature),
            orbit,
            layout,
            km_per_pixel=km_per_pixel,
            prepare=functools.partial(displaced, outer=True),
        )
        reach = max(reach, max_drawn_radius(orbit, epoch=epoch, time=time))
        if outer is not None:
            reach = max(reach, max_drawn_radius(outer, epoch=epoch, time=time))

    def sine(thickness: float) -> float:
        """The sine of the elevation at which the outermost ellipse is as wide as ``thickness``."""
        if thickness <= 0.0 or reach <= 0.0:
            return 0.0
        return min(1.0, thickness / km_per_pixel / (2.0 * reach))

    return PlaneInclinations(
        features=tuple(sine(t) for t in thicknesses), system=sine(system_thickness)
    )


@dataclass(frozen=True)
class PlaneGroup:
    """The features drawn together as one plane.

    Parameters:
        inclination: The sine of the least elevation at which the plane is drawn.
        feature_indices: The position in the system's list of each feature of the plane.
        draws_moonlets: Whether the plane draws the system's moonlets.
    """

    inclination: float
    feature_indices: tuple[int, ...]
    draws_moonlets: bool


def plane_groups(
    inclinations: PlaneInclinations,
    *,
    has_moonlets: bool,
    view_sine: float,
    sun_sine: float,
) -> list[PlaneGroup]:
    """Group a system's features by the elevation at which they are drawn.

    The features of one thickness share a plane.  Features of different thicknesses also
    share one where the view and the Sun are both at least as high above the ring plane
    as every one of those thicknesses.  The floors then leave every angle as it is.  The
    planes are drawn at the same angles, and one plane takes each gap's optical depth once.  The
    group keeps the largest inclination of its members.  The moonlets are drawn with the
    plane of the largest elevation, that of the system's thickest feature.  A system
    without features is one plane at the system's own elevation.

    Parameters:
        inclinations: The elevation of each feature and of the system.
        has_moonlets: Whether the system has any moonlet.
        view_sine: The sine of the observer's elevation above the ring plane, as a
            magnitude.
        sun_sine: The sine of the Sun's elevation above the ring plane, as a magnitude.

    Returns:
        One group for each plane, the largest inclination first.
    """
    if not inclinations.features:
        return [PlaneGroup(inclinations.system, (), has_moonlets)]

    def angles(value: float) -> tuple[float, float, bool]:
        """The elevations of the view and the Sun at which a plane of this inclination draws."""
        # A plane of positive thickness takes the lit form when it is seen or lit exactly
        # edge-on.  Where the view and the Sun are both off the plane, the form is the same
        # for every inclination.
        rim_lit = value > 0.0 and (view_sine == 0.0 or sun_sine == 0.0)
        return max(view_sine, value), max(sun_sine, value), rim_lit

    merged: list[tuple[float, list[int]]] = []
    for value in sorted(set(inclinations.features), reverse=True):
        members = [i for i, f in enumerate(inclinations.features) if f == value]
        for position, (largest, indices) in enumerate(merged):
            if angles(value) == angles(largest):
                merged[position] = (largest, sorted(indices + members))
                break
        else:
            merged.append((value, members))
    return [
        PlaneGroup(value, tuple(indices), has_moonlets and position == 0)
        for position, (value, indices) in enumerate(merged)
    ]
