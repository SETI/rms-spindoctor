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
orbit radius, ``w`` its radial width ``width_km``, distances in ring-plane
radial units: the scene's km converted to ring-plane pixels by the ring system's scale,
then to render pixels by the render grid):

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
  ``dtau(x) = tau * exp(-x / density_wave_damping_km) * sin(2*pi*x / wavelength_km)`` for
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
:mod:`spindoctor.sim.render.rings.photometry`, lit by the one-term
Henyey-Greenstein ``P(g, alpha)`` of
:func:`~spindoctor.sim.shared.lighting.henyey_greenstein_phase`.

A ring plane has a vertical thickness (``thickness_km``), which sets its inclination:
the sine of the least elevation the plane is drawn at, ``thickness / (2 * outermost
radius)``, so that the system's minor axis is never narrower than its thickness
(:func:`ring_thickness_inclination`).  An opening angle below it is drawn at it, so a ring
plane seen exactly edge-on is a line of the thickness, whose pixels the footprint
integration weighs by the area they cover.  With the Sun exactly in the ring plane the
rings take the inclination as the Sun's elevation, which draws them nearly invisible, and
they still dim the light behind them.  A system with no thickness has an inclination of
0: seen exactly edge-on it draws nothing, and with the Sun in its plane it emits nothing.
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

The scene's Sun lights the rings.  Its elevation above the ring plane gives the
photometry's ``mu0`` and the lit or unlit face.  A phase angle is the angle at a point
between the directions to the Sun and to the observer.  The renderer takes two phase
angles.  The first, with the illumination angle, fixes the Sun's direction in the view's
frame.  The second sets the phase function's value.  The compose stage passes the phase
angle at the optical axis as the second, since the visible ring pixels lie near the
optical axis.

When the ring system gives its planet, the planet's shadow scales the emitted intensity
by the lit fraction of each pixel.  The rendered maps also carry what the planet's
renderer needs to cast the rings' shadow back on the planet
(:mod:`spindoctor.sim.render.rings.shadows`).

Each feature is evaluated only inside its radial annulus: the orbit's exact
radial bounds, widened by the kind's shape extent and a margin for the pixel
footprint, give a pixel bounding box through the smallest ring-plane radius in
each row and column of the grid, and outside the
bounded band every contribution is exactly 0.0 (the sharp profiles, the
ramp's clipped fraction, the wave envelope's float64 underflow).  The bounding
changes rendering cost with feature count, never the rendered values.

The ring plane's coordinates at the pixels and the bounding boxes are in
:mod:`spindoctor.sim.render.rings.plane`, and the composition of the features' optical
depth is in :mod:`spindoctor.sim.render.rings.optical_depth`; this module draws the
photometry, the clutter, and the depth from them.
"""

import functools
import math
from dataclasses import dataclass, replace

import numpy as np

from spindoctor.sim.render.rings.clutter import azimuthal_intensity_factor, moonlet_disc_coverage
from spindoctor.sim.render.rings.footprint import (
    RingGrid,
    RingPhotometry,
    SlopedSplit,
    integrate_footprints,
    integrate_linear_pixels,
)
from spindoctor.sim.render.rings.optical_depth import (
    ComposedTau,
    Crossings,
    apply_propellers,
    compose_features,
    find_crossings,
    split_footprints,
)
from spindoctor.sim.render.rings.photometry import ring_reflection_factor
from spindoctor.sim.render.rings.placement import place_feature
from spindoctor.sim.render.rings.plane import RingDrawing, RingPlane, ring_plane
from spindoctor.sim.render.rings.shadows import (
    RingFrame,
    RingPlanet,
    RingShadowCaster,
    RingSun,
    RingTauField,
    planet_shadow_lit_fraction,
    planet_view_projection,
    ring_frame,
    ring_sun,
    sun_direction,
)
from spindoctor.sim.render.stages import RenderGrid
from spindoctor.sim.scene.ring_drawn import drawn_feature, drawn_orbit, max_drawn_radius
from spindoctor.sim.scene.truth_ring import RingFeatureEntry, RingMoonlet, RingSystem
from spindoctor.sim.shared.ring import RingOrbit, ring_orbit
from spindoctor.sim.shared.ring_layout import (
    band_outer_orbit,
    ring_feature_layout,
)
from spindoctor.sim.shared.ring_projection import (
    RingProjection,
    ring_los_depth,
    ring_view_cosine,
)
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType

__all__ = [
    'RingSystemMaps',
    'render_ring_system',
]


@dataclass(frozen=True)
class RingSystemMaps:
    """Per-pixel maps of a rendered ring system on the render grid.

    Parameters:
        intensity: Emitted ring brightness ``I`` per pixel (normalized signal
            units).
        transmission: The fraction of background light (bodies behind the
            ring, stars, sky) that passes through each pixel: ``exp(-tau/mu)``,
            averaged over the pieces of a pixel that a feature boundary cuts.
        mask: Pixels where the system carries any optical depth.
        depth_km: Observer distance ``range_km - dlos_km`` per pixel.
        shadow_caster: What the planet's renderer needs to cast the rings' shadow
            on it, or None unless the system has a planet and features and the Sun
            stands off the ring plane.
    """

    intensity: NDArrayFloatType
    transmission: NDArrayFloatType
    mask: NDArrayBoolType
    depth_km: NDArrayFloatType
    shadow_caster: RingShadowCaster | None = None


@dataclass
class _CenterMaps:
    """The maps being drawn, before the depth map: intensity, transmission, and mask."""

    intensity: NDArrayFloatType
    transmission: NDArrayFloatType
    mask: NDArrayBoolType


def render_ring_system(
    shape: tuple[int, int],
    ring_system: RingSystem,
    *,
    center_v: float,
    center_u: float,
    projection: RingProjection,
    illumination_angle_deg: float = 0.0,
    phase_angle_deg: float = 0.0,
    photometric_phase_angle_deg: float | None = None,
    planet: RingPlanet | None = None,
    km_per_pixel: float,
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

    The steps run in order: the drawn opening angle and the lit face, the ring-plane
    coordinates of the pixels, the composed optical depth
    (:mod:`spindoctor.sim.render.rings.optical_depth`), the photometry at the pixel
    centers, the integration of the pixels cut by a boundary or ramp, the azimuthal
    structure, the moonlet discs, and the planet's shadow.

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
        phase_angle_deg: The Sun's phase angle, in degrees, at the point from which the
            view's frame is seen.  That point is the ring system's center in an
            orthographic view, and a point on the optical axis in a perspective one (see
            :func:`~spindoctor.sim.render.rings.shadows.ring_frame`).  With the
            illumination angle, it fixes the Sun's direction, and so the Sun's elevation
            above the ring plane, the lit face, and the planet's shadow.  The default is 0.
        photometric_phase_angle_deg: The phase angle used by the phase function, in
            degrees.  The compose stage passes the scene's stated phase angle, the phase
            angle at the optical axis.  The visible ring pixels lie near the optical axis,
            while the system's center may lie far outside the frame.  None, the default,
            uses ``phase_angle_deg``.
        planet: The planet the rings circle, in render-grid units, or None.
        km_per_pixel: The ring plane's scale, in km per ring-plane pixel: the system's
            range times the frame's angular pixel scale.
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
    _reject_undrawn_populations(ring_system)
    frame = ring_frame(projection)
    sun = ring_sun(
        sun_direction(
            illumination_angle_deg=illumination_angle_deg, phase_angle_deg=phase_angle_deg
        ),
        frame,
    )
    shadow_caster = _shadow_caster(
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
    if not ring_system.features and not ring_system.moonlets:
        return _zero_maps(shape, shadow_caster)
    light = _drawn_light(
        ring_system, projection, sun, km_per_pixel=km_per_pixel, epoch=epoch, time=time
    )
    if light is None:
        return _zero_maps(shape, shadow_caster)
    drawing = RingDrawing(
        shape=shape,
        center_v=center_v,
        center_u=center_u,
        projection=light.projection,
        grid=grid,
        km_per_pixel=km_per_pixel,
        epoch=epoch,
        time=time,
    )
    plane = ring_plane(drawing)
    photometry = RingPhotometry(
        mu=_viewing_cosine(light.mu, plane, light.projection),
        mu0=light.mu0,
        lit=light.lit,
        phase_angle=math.radians(
            phase_angle_deg if photometric_phase_angle_deg is None else photometric_phase_angle_deg
        ),
    )
    maps = _draw_maps(ring_system, drawing, plane, photometry, mu=light.mu, spokes_seed=spokes_seed)
    # The planet's shadow takes the sunlight from the rings and the moonlets in it,
    # and leaves their optical depth, and so the transmission, as it is.
    if planet is not None:
        maps.intensity *= planet_shadow_lit_fraction(
            plane.r, plane.lam, sun=sun, planet=planet.shape
        )
    return RingSystemMaps(
        intensity=maps.intensity,
        transmission=maps.transmission,
        mask=maps.mask,
        depth_km=_depth_km(ring_system, drawing, plane),
        shadow_caster=shadow_caster,
    )


def _zero_maps(shape: tuple[int, int], shadow_caster: RingShadowCaster | None) -> RingSystemMaps:
    """The maps of an undrawn ring system: zero emission, full transmission.

    Parameters:
        shape: The shape of the planes drawn into.
        shadow_caster: What the planet's renderer needs to cast the rings' shadow, or None.

    Returns:
        The maps, with infinite depth.
    """
    return RingSystemMaps(
        intensity=np.zeros(shape, dtype=np.float64),
        transmission=np.ones(shape, dtype=np.float64),
        mask=np.zeros(shape, dtype=np.bool_),
        depth_km=np.full(shape, np.inf, dtype=np.float64),
        shadow_caster=shadow_caster,
    )


@dataclass(frozen=True)
class _DrawnLight:
    """The opening angle a ring system is drawn at and how it is lit.

    Parameters:
        projection: The view on the render grid at the drawn opening angle.
        mu: ``|sin B|`` of the drawn opening angle.
        mu0: The Sun's elevation cosine, at least the plane's inclination.
        lit: Whether the observer sees the lit face.
    """

    projection: RingProjection
    mu: float
    mu0: float
    lit: bool


def _drawn_light(
    ring_system: RingSystem,
    projection: RingProjection,
    sun: RingSun,
    *,
    km_per_pixel: float,
    epoch: float,
    time: float,
) -> _DrawnLight | None:
    """Resolve the opening angle the plane is drawn at and its lit face.

    The vertical thickness keeps the plane from being thinner than a line: its
    inclination is the least elevation, of the observer and of the Sun, the plane is
    drawn at (see :func:`ring_thickness_inclination`).  A plane without thickness seen
    exactly edge-on is a curve of zero width and is not drawn, though its rings still
    shadow their planet.  Without thickness and with the Sun in the plane, ``mu0`` is 0
    and the rings emit nothing.  A plane seen or lit exactly edge-on shows its lit rim, so it
    takes the lit form.

    Parameters:
        ring_system: The scene's typed ``ring_system`` block.
        projection: The view on the render grid, at the geometry's opening angle.
        sun: The Sun's direction in the ring frame.
        km_per_pixel: The ring plane's scale, in km per ring-plane pixel.
        epoch: Ring epoch in TDB seconds.
        time: Scene time in TDB seconds.

    Returns:
        The drawn view and lighting, or None for a plane that is not drawn.
    """
    inclination = ring_thickness_inclination(
        ring_system, km_per_pixel=km_per_pixel, epoch=epoch, time=time
    )
    b_obs = float(ring_system.geometry.opening_deg_obs)
    edge_on = b_obs == 0.0
    if abs(math.sin(math.radians(b_obs))) < inclination:
        b_obs = math.copysign(math.degrees(math.asin(inclination)), b_obs)
        projection = replace(projection, opening_deg_obs=b_obs)
    if b_obs == 0.0:
        return None
    lit = (b_obs > 0.0) == (sun.z > 0.0)
    if inclination > 0.0:
        lit = lit or edge_on or sun.z == 0.0
    return _DrawnLight(
        projection=projection,
        mu=abs(math.sin(math.radians(b_obs))),
        mu0=max(sun.mu0, inclination),
        lit=lit,
    )


def _reject_undrawn_populations(ring_system: RingSystem) -> None:
    """Refuse a ring system whose features still hold a clump or kink population.

    Parameters:
        ring_system: The scene's typed ``ring_system`` block.

    Raises:
        ValueError: If a feature holds a clump or kink population.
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


def _viewing_cosine(
    mu: float, plane: RingPlane, projection: RingProjection
) -> float | NDArrayFloatType:
    """The viewing cosine the slant path through the ring reads.

    Parameters:
        mu: ``|sin B|`` of the drawn opening angle.
        plane: The plane's coordinates at each pixel.
        projection: The view on the render grid.

    Returns:
        One value orthographically, and each pixel's own in perspective, where every line
        of sight crosses the plane at its own angle.
    """
    if projection.perspective:
        return ring_view_cosine(plane.x, plane.y, projection=projection)
    return mu


def _draw_maps(
    ring_system: RingSystem,
    drawing: RingDrawing,
    plane: RingPlane,
    photometry: RingPhotometry,
    *,
    mu: float,
    spokes_seed: int,
) -> _CenterMaps:
    """Draw the intensity, transmission, and mask of a ring system, before the planet's shadow.

    The steps run in order: the composed optical depth
    (:mod:`spindoctor.sim.render.rings.optical_depth`), the closed forms at the pixel
    centers, the integration of the pixels cut by a boundary or ramp, the azimuthal
    structure, and the moonlet discs.

    Parameters:
        ring_system: The scene's typed ``ring_system`` block, populations drawn.
        drawing: The ring system's placement on the render grid.
        plane: The plane's coordinates at each pixel.
        photometry: The viewing geometry the closed forms read.
        mu: ``|sin B|`` of the drawn opening angle.
        spokes_seed: Seed for the azimuthal spoke field's realization.

    Returns:
        The maps.
    """
    moonlets = list(ring_system.moonlets or ())
    composed = compose_features(
        ring_system.features or (),
        drawing,
        plane,
        mu=mu,
        phase_angle=photometry.phase_angle,
        spokes_seed=spokes_seed,
    )
    crossings = find_crossings(composed, drawing, plane)
    split = split_footprints(composed, crossings, moonlets, drawing, plane)
    apply_propellers(composed, moonlets, drawing, plane)
    ap_map = _mean_ap(composed)
    maps = _closed_form_maps(composed.tau, ap_map, photometry)
    _integrate_cut_pixels(
        maps,
        composed,
        crossings,
        split,
        moonlets=moonlets,
        ap_map=ap_map,
        drawing=drawing,
        plane=plane,
        photometry=photometry,
    )
    if ring_system.azimuthal is not None:
        # Azimuthal structure (modulation, seeded spokes) is albedo/illumination
        # structure: it scales the emitted intensity and leaves the optical depth -- and
        # so the transmission -- untouched.
        maps.intensity *= azimuthal_intensity_factor(
            ring_system.azimuthal,
            r=plane.r,
            lam=plane.lam,
            grid=drawing.grid,
            km_per_pixel=drawing.km_per_pixel,
            spokes_seed=spokes_seed,
        )
    _draw_moonlet_discs(maps, moonlets, drawing)
    return maps


def _mean_ap(composed: ComposedTau) -> NDArrayFloatType:
    """The tau-weighted mean of the features' ``A/4 * P`` factors at each pixel center.

    Computed in place in the composition's weighted-sum array, which it returns: a
    fresh grid-sized temporary costs more than the arithmetic in it.  Each step is the
    IEEE operation of the plain expression, so the map is unchanged to the last bit.
    Pixels no feature emits in are 0.

    Parameters:
        composed: The composition; its ``ap_weighted`` array becomes the mean.

    Returns:
        The mean factor per pixel.
    """
    emitting = composed.ap_weight > 0.0
    ap_map = composed.ap_weighted
    np.divide(ap_map, composed.ap_weight, out=ap_map, where=emitting)
    np.copyto(ap_map, 0.0, where=~emitting)
    return ap_map


def _closed_form_maps(
    tau: NDArrayFloatType, ap_map: NDArrayFloatType, photometry: RingPhotometry
) -> _CenterMaps:
    """Evaluate the closed forms at the pixel centers.

    The grid-sized maps are built in place for the reason given at :func:`_mean_ap`.

    Parameters:
        tau: The composed optical depth at each pixel center.
        ap_map: The mean ``A/4 * P`` factor at each pixel center.
        photometry: The viewing geometry the closed forms read.

    Returns:
        The emitted intensity, the transmission ``exp(-tau/mu)``, and the mask of pixels
        that carry optical depth.
    """
    intensity = ring_reflection_factor(tau, photometry.mu, photometry.mu0, lit=photometry.lit)
    intensity *= ap_map
    transmission: NDArrayFloatType = np.negative(tau)
    transmission /= photometry.mu
    np.exp(transmission, out=transmission)
    mask: NDArrayBoolType = tau > 0.0
    return _CenterMaps(intensity=intensity, transmission=transmission, mask=mask)


def _integrate_cut_pixels(
    maps: _CenterMaps,
    composed: ComposedTau,
    crossings: Crossings,
    split: SlopedSplit,
    *,
    moonlets: list[RingMoonlet],
    ap_map: NDArrayFloatType,
    drawing: RingDrawing,
    plane: RingPlane,
    photometry: RingPhotometry,
) -> None:
    """Replace the center values of the pixels cut by a boundary or ramp.

    Pixels that a boundary cuts are integrated across it: the emission and
    transmission of each piece of the footprint, each at its own full tau,
    averaged by length.  Mixing tau instead would brighten the pixel,
    because the emission levels off as tau grows.  A pixel that a
    ramp's band overlaps is integrated in closed form along its footprint:
    directly when no boundary cuts or curves it, and by cells otherwise.

    Parameters:
        maps: The maps at the pixel centers; updated in place.
        composed: The composed optical depth, with its placed features.
        crossings: The boundaries inside the footprints and the curved pixels.
        split: The sloped pixels, sorted by how they are integrated.
        moonlets: The scene's moonlets.
        ap_map: The mean ``A/4 * P`` factor at each pixel center.
        drawing: The ring system's placement on the render grid.
        plane: The plane's coordinates at each pixel.
        photometry: The viewing geometry the closed forms read.
    """
    if split.linear.pixels.size:
        pixels = split.linear.pixels
        emission, linear_transmission, linear_mask = integrate_linear_pixels(
            split.linear, ap_map.flat[pixels], photometry=photometry
        )
        maps.intensity.flat[pixels] = emission
        maps.transmission.flat[pixels] = linear_transmission
        maps.mask.flat[pixels] = linear_mask
    if crossings.pixels.size or split.cell_pixels.size:
        pixels, pixel_emission, pixel_transmission, pixel_mask = integrate_footprints(
            crossings.pixels,
            crossings.offsets,
            split.cell_pixels,
            split.curved_pixels,
            split.curved_cells,
            placed=composed.placed,
            moonlets=moonlets,
            grid=RingGrid(r=plane.r, lam=plane.lam, radial_scale=plane.radial_scale),
            photometry=photometry,
            render_grid=drawing.grid,
            km_per_pixel=drawing.km_per_pixel,
            squares=crossings.curved,
            epoch=drawing.epoch,
            time=drawing.time,
        )
        maps.intensity.flat[pixels] = pixel_emission
        maps.transmission.flat[pixels] = pixel_transmission
        maps.mask.flat[pixels] = pixel_mask


def _draw_moonlet_discs(
    maps: _CenterMaps, moonlets: list[RingMoonlet], drawing: RingDrawing
) -> None:
    """Draw the moonlets' opaque discs into the maps.

    Moonlet discs are opaque point-like bodies at the ring's depth.  Each disc replaces
    the ring emission with its own, extinguishes the background through the transmission
    screen, and joins the composited mask so a moonlet sitting in an empty gap still
    composites.  The coverage is exactly 0.0 beyond half a render-grid pixel outside the
    disc, so each disc is evaluated only inside its sky bounding box (outside it the
    compositing forms are the identity); the bounding changes only the cost.

    Parameters:
        maps: The maps being drawn; updated in place.
        moonlets: The scene's moonlets.
        drawing: The ring system's placement on the render grid.
    """
    for moonlet in moonlets:
        disc = moonlet_disc_coverage(
            moonlet,
            drawing.shape,
            center_v=drawing.center_v,
            center_u=drawing.center_u,
            projection=drawing.projection,
            grid=drawing.grid,
            km_per_pixel=drawing.km_per_pixel,
        )
        if disc is None:
            continue
        (sub_v, sub_u), coverage = disc
        amplitude = float(moonlet.amplitude)
        maps.intensity[sub_v, sub_u] = (
            maps.intensity[sub_v, sub_u] * (1.0 - coverage) + amplitude * coverage
        )
        maps.transmission[sub_v, sub_u] = maps.transmission[sub_v, sub_u] * (1.0 - coverage)
        maps.mask[sub_v, sub_u] |= coverage > 0.0


def _depth_km(ring_system: RingSystem, drawing: RingDrawing, plane: RingPlane) -> NDArrayFloatType:
    """The observer distance at each pixel.

    The line-of-sight offset is positive toward the observer on the render grid; the
    grid returns it to detector pixels before the km scale.

    Parameters:
        ring_system: The scene's typed ``ring_system`` block.
        drawing: The ring system's placement on the render grid.
        plane: The plane's coordinates at each pixel.

    Returns:
        ``range_km`` less the line-of-sight offset, per pixel.
    """
    dlos_km = (
        drawing.grid.to_detector(ring_los_depth(plane.x, plane.y, projection=drawing.projection))
        * drawing.km_per_pixel
    )
    depth_km: NDArrayFloatType = float(ring_system.range_km) - dlos_km
    return depth_km


def ring_thickness_inclination(
    ring_system: RingSystem, *, km_per_pixel: float, epoch: float = 0.0, time: float = 0.0
) -> float:
    """The sine of the least elevation, above the ring plane, that the plane is drawn at.

    The rings have a vertical thickness, so a plane seen edge-on is a line of that
    thickness, never a curve with no width.  The line is the system's outermost ellipse
    at the elevation where its minor axis equals the thickness, ``thickness / (2 * R)``
    with ``R`` the largest radius, over longitude, of any feature's drawn orbit (the catalog
    orbit with its planted orbit error, modes, edge wave, and kinks applied) or its band's
    outer orbit, at the scene's time.  A plane lit edge-on takes the same value as the Sun's
    elevation: sunlight reaches the rim of the slab and little else.  The plane is drawn at
    one opening angle, so the whole drawn line has the thickness of the thickest feature.

    Parameters:
        ring_system: The scene's typed ``ring_system`` block.
        km_per_pixel: The ring system's scale, in km per ring-plane pixel.
        epoch: The ring epoch, in TDB seconds.
        time: The scene time, in TDB seconds.

    Returns:
        The sine of the elevation, at most 1; 0 when the system has no feature or no
        thickness.
    """
    features = ring_system.features or ()
    system_thickness = float(ring_system.thickness_km or 0.0)
    thickness = max(
        (system_thickness if f.thickness_km is None else float(f.thickness_km) for f in features),
        default=system_thickness,
    )
    if thickness <= 0.0:
        return 0.0
    reach = 0.0
    for feature in features:

        def displaced(
            catalog: RingOrbit, feature: RingFeatureEntry = feature, outer: bool = False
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
    if reach <= 0.0:
        return 0.0
    return min(1.0, thickness / km_per_pixel / (2.0 * reach))


def _shadow_caster(
    ring_system: RingSystem,
    *,
    planet: RingPlanet | None,
    km_per_pixel: float,
    frame: RingFrame,
    projection: RingProjection,
    sun: RingSun,
    grid: RenderGrid,
    epoch: float,
    time: float,
) -> RingShadowCaster | None:
    """Return what the planet's renderer needs to cast the rings' shadow on it.

    The features are placed in the ring plane, without the shift the observer's view
    gives an inclination mode's height, since the shadow follows the Sun's rays.

    Parameters:
        ring_system: The scene's typed ``ring_system`` block.
        planet: The planet the rings circle, in render-grid units, or None.
        km_per_pixel: The ring plane's scale, in km per ring-plane pixel.
        frame: The ring frame, as the rings are drawn.
        projection: The view the rings are drawn in.  The planet's own view is the one
            its renderer draws, from ``planet``.  An orthographic planet takes this view.
        sun: The Sun's direction in the ring frame.
        grid: The render grid.
        epoch: Ring epoch in TDB seconds.
        time: Scene time in TDB seconds.

    Returns:
        The caster, or None when there is no planet, no feature, or the Sun stands in
        the ring plane, where no sunlight crosses the rings.
    """
    features = ring_system.features or ()
    if planet is None or not features or sun.mu0 == 0.0:
        return None
    placed = tuple(
        place_feature(
            feature,
            grid=grid,
            km_per_pixel=km_per_pixel,
            height_to_radius=0.0,
            height_per_radius=0.0,
            margin=0.0,
        )
        for feature in features
    )
    return RingShadowCaster(
        planet_name=planet.name,
        frame=frame,
        projection=projection,
        planet_projection=planet_view_projection(planet, rings=projection),
        sun=sun,
        planet=planet.shape,
        field=RingTauField(
            placed=placed,
            moonlets=tuple(ring_system.moonlets or ()),
            grid=grid,
            km_per_pixel=km_per_pixel,
            epoch=epoch,
            time=time,
        ),
    )
