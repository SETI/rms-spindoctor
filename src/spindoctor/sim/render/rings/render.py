"""Image-side optical-depth ring-system renderer.

Draws the ``ring_system`` scene block: radial tau features (ringlets, gaps,
one-sided edges, ramps, and damped density-wave trains) on mode-1 eccentric
precessing orbits with optional modes and satellite edge waves,
projected through the shared view
(:mod:`spindoctor.sim.shared.ring_projection`) and lit by the single-scattering
closed forms.  The output is a set of per-pixel maps -- emitted intensity,
transmission ``exp(-tau/mu)``, and line-of-sight depth -- that the radiance
stage composites against the body stack as a transmission screen:
``img = I_ring + exp(-tau/mu) * img_behind``, evaluated far to near per
pixel, so low-tau features reveal the background instead of erasing it and
stars behind the ring attenuate physically.  ``mu`` is the cosine of the angle between
the line of sight and the ring plane's normal: ``|sin B|`` at every pixel of an
orthographic view, and each pixel's own value in perspective
(:func:`~spindoctor.sim.shared.ring_projection.ring_view_cosine`).

Radial tau profiles by feature kind (``r_e(lam)`` the feature's perturbed
orbit radius, ``w`` its radial width ``width_px``, distances in ring-plane
radial units: the scene's ring-plane pixels converted to render pixels by the render
grid):

- ``ringlet``: ``tau`` between ``r_e`` and ``r_e + w``.
- ``gap``: the same band as a tau suppression (subtracts, clipped at zero).
- ``edge``: a one-sided step; ``side: 'in'`` (the default) carries ``tau``
  for ``r <= r_e`` (a sheet bounded by its outer edge, the B-ring-edge
  case), ``side: 'out'`` for ``r >= r_e``.
- ``ramp``: a linear transition across ``[r_e, r_e + w]``; ``side: 'out'``
  (the default) rises from 0 at ``r_e`` to ``tau`` at ``r_e + w`` (compose
  with an ``edge`` there for a sheet with a gradual inner boundary),
  ``side: 'in'`` mirrors it.  Zero outside the band; the end that carries
  ``tau`` is a step and the other end a bend.
- ``wave``: a damped radial sinusoid launched at ``r_e``:
  ``dtau(x) = tau * exp(-x / density_wave_damping_px) * sin(2*pi*x / wavelength_px)`` for
  ``x = r - r_e >= 0`` and exactly zero upstream (the clamp mirrors the
  azimuthal edge wave's: the envelope grows without bound for ``x < 0``).
  A density-wave train is visual clutter riding on a sheet; its negative
  lobes subtract from the composed tau.

The profiles have sharp boundaries (:mod:`spindoctor.sim.render.rings.profiles`).
A pixel that a boundary cuts through is integrated across it: its radial
footprint, one render-grid pixel long, is split at every boundary inside it, the
tau, emission, and transmission are evaluated in each piece, and the pieces are
averaged by length.  So a pixel 30% covered by a ringlet gets 30% of the
ringlet's full brightness and 70% of what lies beside it, and a boundary lands
at its authored radius whatever its optical depth.  A pixel that a ramp's
band overlaps is integrated along its footprint in closed form, because the
emission is not linear in the ramp's changing tau
(:mod:`spindoctor.sim.render.rings.footprint`).  Where the radius curves across
a pixel too much for a straight footprint, as near the ends of a nearly edge-on
ellipse, the pixel is integrated over its square and each piece is weighed by its
area (:mod:`spindoctor.sim.render.rings.curved`).  Any other pixel is evaluated
at its center.

The photometry is the single-scattering closed form of
:mod:`spindoctor.sim.render.rings.photometry`.  A feature that sets ``phase_g`` is lit by
the one-term Henyey-Greenstein ``P(g, alpha)`` of
:func:`~spindoctor.sim.shared.lighting.henyey_greenstein_phase`.  A feature that leaves it
out is lit by the three-term Henyey-Greenstein fit of Hedman and Stark (2015, ApJ 811, 67,
Table 7) when it is ``dusty``
(:func:`~spindoctor.sim.shared.lighting.multi_term_phase`).  Otherwise it is lit by the power law of
Poulet et al. (2000, Icarus 145, 147-165, Eq. 9),
:func:`~spindoctor.sim.shared.lighting.power_law_phase`.

A ring feature has a vertical thickness (``thickness_km``).  It sets the feature's inclination:
the sine of the least elevation the feature is drawn at, ``thickness / (2 * outermost
radius)`` (:func:`~spindoctor.sim.render.rings.planes.ring_thickness_inclinations`).  An
opening angle below it is drawn at it.  A ring plane seen exactly edge-on is therefore a line of
the thickness, whose pixels the footprint integration weighs by the area they cover.  The
features of each distinct inclination are drawn as one plane at that inclination.  The
planes composite.  A thick feature does not widen a thin one.  With the Sun exactly in
the ring plane the rings take the inclination as the Sun's elevation.  This draws them
nearly invisible.  They dim the light behind them.  A feature of thickness 0
has an inclination of 0.  Seen exactly edge-on it is invisible.  With the Sun in its
plane it is dark.
A ringlet that has a thickness is a ribbon of that height while the far arm of the largest
ring lies within one height of the ring plane.  It is drawn as a filled band of that height
instead of as a plane (:mod:`spindoctor.sim.render.rings.ribbon`), with the brightness of its
own photometry.
The unlit branch produces the real inversion: moderate-tau features bright from the
dark side, high-tau features nearly black.

The albedo ``A`` and asymmetry ``g`` are per-feature truth keys; where
features overlap radially the composed emission uses the tau-weighted mean
of their ``A/4 * P`` factors over the positive (ringlet) contributions,
which reduces exactly to the closed form for any single feature.

Truth-side clutter: the ``azimuthal`` block (brightness modulation and seeded
spokes) scales the emitted intensity without touching tau or transmission, and
the ``moonlets`` list embeds opaque discs at the ring's depth, each optionally
carrying a propeller tau disturbance.

A feature's own ``structure`` block adds truth-side variation around the ring: an arc and
clumps that weight its optical depth by longitude (the weight is part of
:class:`~spindoctor.sim.render.rings.profiles.FeatureBoundaries`, so every evaluation of
the feature's tau agrees), kinks that displace its edges (a term of the drawn orbit), and
a brightness factor that scales only that feature's light.  The features are placed by
:mod:`spindoctor.sim.render.rings.placement`.

The scene's Sun lights the rings: its elevation above the ring plane gives the
photometry's ``mu0`` and the lit or unlit face, and its phase angle the phase
function's.  When the ring system gives its planet, the planet's shadow scales the
emitted intensity by the lit fraction of each pixel, and the rendered maps carry
what the planet's renderer needs to cast the rings' shadow back on it
(:mod:`spindoctor.sim.render.rings.shadows`).

Each feature is evaluated only inside its radial annulus: the orbit's exact
radial bounds, widened by the kind's shape extent and a margin for the pixel
footprint, give a pixel bounding box through the smallest ring-plane radius in
each row and column of the grid, and outside the
bounded band every contribution is exactly 0.0 (the sharp profiles, the
ramp's clipped fraction, the wave envelope's float64 underflow).  The bounding
changes rendering cost with feature count, never the rendered values.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import replace

import numpy as np

from spindoctor.sim.render.rings.footprint import PlacedFeature
from spindoctor.sim.render.rings.placement import (
    place_feature,
    plane_depth_shares,
    ring_shadow_caster,
)
from spindoctor.sim.render.rings.plane import (
    RingSystemMaps,
    depth_from_xy,
    render_plane,
    ring_plane_grid,
)
from spindoctor.sim.render.rings.planes import PlaneGroup, plane_groups, ring_thickness_inclinations
from spindoctor.sim.render.rings.ribbon import (
    feature_ribbon,
    ribbon_heights,
    ribbons_clear_of_gaps,
)
from spindoctor.sim.render.rings.shadows import (
    RingPlanet,
    ring_frame,
    ring_sun,
    sun_direction,
)
from spindoctor.sim.render.stages import RenderGrid
from spindoctor.sim.scene.truth_ring import (
    RingFeatureEntry,
    RingSystem,
)
from spindoctor.sim.shared.ring_projection import (
    RingProjection,
)
from spindoctor.support.types import NDArrayFloatType

__all__ = ['render_ring_system']


def render_ring_system(
    shape: tuple[int, int],
    ring_system: RingSystem,
    *,
    center_v: float,
    center_u: float,
    projection: RingProjection,
    illumination_angle_deg: float = 0.0,
    phase_angle_deg: float = 0.0,
    planet: RingPlanet | None = None,
    km_per_pixel: float = 1.0,
    time: float = 0.0,
    epoch: float = 0.0,
    grid: RenderGrid,
    spokes_seed: int = 0,
) -> RingSystemMaps:
    """Render a ring system's per-pixel intensity/transmission/depth maps.

    The caller resolves the sky placement (planted offset, spacecraft-
    ephemeris parallax, camera roll -- a roll rotates the projected pattern,
    which is exactly the node angle plus the roll angle) and passes the final
    center and the view, in render pixels; orbit radii and widths are detector-pixel
    scene values converted to render pixels here, through the grid.

    Parameters:
        shape: The shape of the planes drawn into, the render grid's frame plus any
            margin.
        ring_system: The scene's typed ``ring_system`` block.
        center_v: Ring-system center v on the render grid (offset applied).
        center_u: Ring-system center u on the render grid (offset applied).
        projection: The view on the render grid, its opening angle the geometry's
            and its node angle including the camera roll.
        illumination_angle_deg: The image-plane direction of the scene's sunlight,
            in degrees, with the camera roll applied, as it is to a body's.
        phase_angle_deg: The scene Sun's phase angle, in degrees.
        planet: The planet the rings circle, in render-grid units, or None.
        km_per_pixel: The ring plane's scale, in km per ring-plane pixel: the system's
            range times the frame's angular pixel scale, or 1 for a system without a range.
        time: Scene time in TDB seconds (mode-1 pericenter precession).
        epoch: Ring epoch in TDB seconds.
        grid: The render grid.  Radii and widths convert to render pixels through
            it, and the depth map converts back through it, so ``depth_km`` is the
            same on every grid.  A pixel footprint is one
            render-grid pixel, so the box downsample to the detector
            integrates each boundary over exactly one detector pixel.
        spokes_seed: Seed for the azimuthal spoke field's realization
            (derived by the caller from the scene seed via the
            'scene_radiance/ring_system/spokes' stream).

    Returns:
        The rendered :class:`RingSystemMaps`.

    Raises:
        ValueError: If a feature holds a clump or kink population.  The caller
            passes the system returned by
            :func:`~spindoctor.sim.scene.truth_ring.drawn_ring_system`, whose populations
            are drawn into entries.
    """
    for index, feature in enumerate(ring_system.features or ()):
        structure = feature.structure
        if structure is not None and (
            structure.clump_population is not None or structure.kink_population is not None
        ):
            raise ValueError(
                f'features[{index}] holds a clump or kink population, which the renderer cannot '
                'draw; call drawn_ring_system first and render the ring system it returns'
            )
    frame = ring_frame(projection)
    sun = ring_sun(
        sun_direction(
            illumination_angle_deg=illumination_angle_deg, phase_angle_deg=phase_angle_deg
        ),
        frame,
    )
    shadow_caster = ring_shadow_caster(
        ring_system,
        planet=planet,
        km_per_pixel=km_per_pixel,
        frame=frame,
        projection=projection,
        sun=sun,
        grid=grid,
        epoch=epoch,
        time=time,
    )
    inclinations = ring_thickness_inclinations(
        ring_system, km_per_pixel=km_per_pixel, epoch=epoch, time=time
    )
    all_features = ring_system.features or ()
    all_moonlets = list(ring_system.moonlets or ())
    ribbons = ribbons_clear_of_gaps(
        ribbon_heights(ring_system, inclinations.features),
        ring_system,
        grid=grid,
        km_per_pixel=km_per_pixel,
    )
    # A gap takes its optical depth from the material it crosses, whatever plane that is
    # drawn in, so every plane receives the gaps of the others.  Planes of a system that
    # has several share each gap's depth (see plane_depth_shares).
    gaps = tuple(i for i, f in enumerate(all_features) if f.kind == 'gap' and i not in ribbons)
    planes: list[RingSystemMaps] = []
    groups = plane_groups(
        inclinations,
        has_moonlets=bool(all_moonlets),
        view_sine=abs(math.sin(math.radians(projection.opening_deg_obs))),
        sun_sine=sun.mu0,
    )
    shares = _gap_depth_shares(
        groups,
        all_features,
        skip=set(ribbons),
        has_gaps=bool(gaps),
        grid=grid,
        km_per_pixel=km_per_pixel,
        projection=projection,
        epoch=epoch,
        time=time,
    )
    for group, share in zip(groups, shares, strict=True):
        own = tuple(i for i in group.feature_indices if i not in ribbons)
        indices = own + tuple(i for i in gaps if i not in own)
        planes.append(
            render_plane(
                shape,
                ring_system,
                features=[all_features[i] for i in indices],
                feature_indices=indices,
                moonlets=all_moonlets,
                draws_moonlets=group.draws_moonlets,
                inclination=group.inclination,
                center_v=center_v,
                center_u=center_u,
                projection=projection,
                sun=sun,
                phase_angle_deg=phase_angle_deg,
                planet=planet,
                km_per_pixel=km_per_pixel,
                time=time,
                epoch=epoch,
                grid=grid,
                spokes_seed=spokes_seed,
                depth_share=share,
            )
        )
    for index, height_km in ribbons.items():
        ribbon = feature_ribbon(
            all_features[index],
            height_km=height_km,
            inclination=inclinations.features[index],
            shape=shape,
            ring_system=ring_system,
            center_v=center_v,
            center_u=center_u,
            projection=projection,
            mu0=sun.mu0,
            phase_angle=math.radians(phase_angle_deg),
            grid=grid,
            km_per_pixel=km_per_pixel,
            epoch=epoch,
            time=time,
        )
        if ribbon is not None:
            planes.append(
                RingSystemMaps(
                    intensity=ribbon.intensity,
                    transmission=ribbon.transmission,
                    mask=ribbon.mask,
                    depth_km=(
                        None
                        if ring_system.range_km is None
                        else _plane_depth_km(
                            shape,
                            center_v=center_v,
                            center_u=center_u,
                            projection=_floored_projection(
                                projection, inclinations.features[index]
                            ),
                            grid=grid,
                            km_per_pixel=km_per_pixel,
                            range_km=float(ring_system.range_km),
                        )
                    ),
                )
            )
    merged = _merge_planes(planes)
    return replace(merged, shadow_caster=shadow_caster)


def _gap_depth_shares(
    groups: list[PlaneGroup],
    features: Sequence[RingFeatureEntry],
    *,
    skip: set[int],
    has_gaps: bool,
    grid: RenderGrid,
    km_per_pixel: float,
    projection: RingProjection,
    epoch: float,
    time: float,
) -> list[Callable[..., NDArrayFloatType] | None]:
    """The share of a gap's depth that each plane gives up.

    Parameters:
        groups: The planes of the system.
        features: The system's features.
        skip: The positions of the features that are drawn as ribbons.
        has_gaps: Whether any gap is drawn in a plane.
        grid: The render grid.
        km_per_pixel: The ring plane's scale, in km per ring-plane pixel.
        projection: The view on the render grid.
        epoch: Ring epoch in TDB seconds.
        time: Scene time in TDB seconds.

    Returns:
        One function for each plane (see :func:`plane_depth_shares`), or None for each plane
        of a system that has one plane or no gap, where a plane gives up the whole depth.
    """
    if len(groups) < 2 or not has_gaps:
        return [None] * len(groups)
    carriers: list[list[PlacedFeature]] = []
    for group in groups:
        height_to_radius, height_per_radius = _floored_projection(
            projection, group.inclination
        ).height_shift()
        carriers.append(
            [
                place_feature(
                    features[i],
                    grid=grid,
                    km_per_pixel=km_per_pixel,
                    height_to_radius=height_to_radius,
                    height_per_radius=height_per_radius,
                    margin=0.0,
                )
                for i in group.feature_indices
                if i not in skip and features[i].kind != 'gap'
            ]
        )
    return list(plane_depth_shares(carriers, epoch=epoch, time=time))


def _merge_planes(planes: list[RingSystemMaps]) -> RingSystemMaps:
    """Composite the maps of ring planes drawn at different elevations.

    The planes cover the same pixels where their lines of different width overlap.  The
    transmissions multiply.  The intensity is the opacity-weighted mean emission of all the
    planes times the opacity of the whole, ``sum(I) / sum(o) * (1 - prod(T))`` with
    ``o = 1 - T``.  It is the sum where only one plane covers a pixel and never exceeds
    the sum where several do.  The depth at each pixel is that of the most opaque plane.

    Parameters:
        planes: The maps of every plane, at least one.

    Returns:
        The merged maps, without a shadow caster.
    """
    transmission = np.ones_like(planes[0].transmission)
    intensity = np.zeros_like(planes[0].intensity)
    opacity_sum = np.zeros_like(transmission)
    mask = np.zeros_like(planes[0].mask)
    depth_km: NDArrayFloatType | None = None
    winner = np.ones_like(transmission)
    for plane in planes:
        transmission = transmission * plane.transmission
        intensity = intensity + plane.intensity
        opacity_sum += 1.0 - plane.transmission
        mask = mask | plane.mask
        if plane.depth_km is None:
            continue
        if depth_km is None:
            depth_km = plane.depth_km.copy()
            winner = plane.transmission.copy()
            continue
        more_opaque = plane.transmission < winner
        depth_km = np.where(more_opaque, plane.depth_km, depth_km)
        winner = np.where(more_opaque, plane.transmission, winner)
    covered = opacity_sum > 0.0
    total = intensity.copy()
    np.divide(total * (1.0 - transmission), opacity_sum, out=intensity, where=covered)
    return RingSystemMaps(
        intensity=intensity, transmission=transmission, mask=mask, depth_km=depth_km
    )


def _floored_projection(projection: RingProjection, inclination: float) -> RingProjection:
    """The view with its opening angle raised to the least elevation of a plane.

    Parameters:
        projection: The view on the render grid.
        inclination: The sine of the least elevation the plane is drawn at.

    Returns:
        The view itself where its opening angle is at least the elevation.  Where it is
        less, the view at the elevation with the sign of the opening angle.
    """
    b_obs = projection.opening_deg_obs
    if abs(math.sin(math.radians(b_obs))) >= inclination:
        return projection
    return replace(
        projection, opening_deg_obs=math.copysign(math.degrees(math.asin(inclination)), b_obs)
    )


def _plane_depth_km(
    shape: tuple[int, int],
    *,
    center_v: float,
    center_u: float,
    projection: RingProjection,
    grid: RenderGrid,
    km_per_pixel: float,
    range_km: float,
) -> NDArrayFloatType:
    """The depth of the ring plane at each pixel, in km, for a system with a range.

    Parameters:
        shape: The render-grid shape.
        center_v: Ring-system center v on the render grid.
        center_u: Ring-system center u on the render grid.
        projection: The view the plane is drawn in.
        grid: The render grid.
        km_per_pixel: The ring plane's scale, in km per ring-plane pixel.
        range_km: The range of the ring system's center.

    Returns:
        The depth of each pixel.
    """
    _r, _lam, _scale, xy = ring_plane_grid(
        shape, center_v=center_v, center_u=center_u, projection=projection, with_xy=True
    )
    assert xy is not None
    return depth_from_xy(
        xy, projection=projection, grid=grid, km_per_pixel=km_per_pixel, range_km=range_km
    )
