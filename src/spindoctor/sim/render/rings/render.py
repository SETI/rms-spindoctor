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

The scene's Sun lights the rings: its elevation above the ring plane gives the
photometry's ``mu0`` and the lit or unlit face, and its phase angle the phase
function's.  The two can differ: a caller that turns the Sun's direction for a
system center off the boresight passes the stated phase angle for the phase function
separately (``photometric_phase_angle_deg``).  When the ring system gives its planet,
the planet's shadow scales the emitted intensity by the lit fraction of each pixel, and
the rendered maps carry what the planet's renderer needs to cast the rings' shadow back
on it
(:mod:`spindoctor.sim.render.rings.shadows`).

Each feature is evaluated only inside its radial annulus: the orbit's exact
radial bounds, widened by the kind's shape extent and a margin for the pixel
footprint, give a pixel bounding box through the smallest ring-plane radius in
each row and column of the grid, and outside the
bounded band every contribution is exactly 0.0 (the sharp profiles, the
ramp's clipped fraction, the wave envelope's float64 underflow).  The bounding
changes rendering cost with feature count, never the rendered values.
"""

import functools
import math
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from spindoctor.sim.render.rings.clutter import (
    azimuthal_intensity_factor,
    moonlet_disc_coverage,
    propeller_radial_reach,
    propeller_tau_factor,
)
from spindoctor.sim.render.rings.curved import CANDIDATE_REACH_PX, find_curved_pixels
from spindoctor.sim.render.rings.footprint import (
    PlacedFeature,
    RingGrid,
    RingPhotometry,
    SlopeMap,
    accumulate_feature,
    integrate_footprints,
    integrate_linear_pixels,
    split_sloped_pixels,
)
from spindoctor.sim.render.rings.photometry import ring_reflection_factor
from spindoctor.sim.render.rings.placement import feature_spokes_seed, place_feature
from spindoctor.sim.render.rings.profiles import (
    FOOTPRINT_HALF_WIDTH_PX,
    feature_boundaries,
    feature_breakpoint_radii,
    feature_sloped_band,
    feature_tau,
)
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
from spindoctor.sim.scene.truth_ring import (
    RingFeatureEntry,
    RingSystem,
)
from spindoctor.sim.shared.ring import RingOrbit, ring_orbit
from spindoctor.sim.shared.ring_layout import (
    band_outer_orbit,
    ring_feature_layout,
)
from spindoctor.sim.shared.ring_projection import (
    RingProjection,
    ring_los_depth,
    ring_plane_from_sky,
    ring_radial_scale,
    ring_view_cosine,
)
from spindoctor.support.constants import PIXEL_CENTER_TO_CORNER_PX
from spindoctor.support.stable_math import stable_hypot
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType, NDArrayIntType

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
        depth_km: Observer distance ``range_km - dlos_km`` per pixel, or None
            when the scene gives the system no ``range_km`` (the system then
            has no depth relation to bodies; overlap is a scene error).
        shadow_caster: What the planet's renderer needs to cast the rings' shadow
            on it, or None unless the system has a planet and features and the Sun
            stands off the ring plane.
    """

    intensity: NDArrayFloatType
    transmission: NDArrayFloatType
    mask: NDArrayBoolType
    depth_km: NDArrayFloatType | None
    shadow_caster: RingShadowCaster | None = None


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
        phase_angle_deg: The phase angle of the Sun's direction in the ring frame, in
            degrees: with the illumination angle, it gives the Sun's elevation above the
            ring plane, the lit face, and the planet's shadow.
        photometric_phase_angle_deg: The phase angle the phase function takes, in degrees,
            or None for ``phase_angle_deg``.  The visible ring pixels lie near the
            boresight, so this is the scene's stated phase angle even when the Sun's
            direction was turned for a system center that stands off the boresight.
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
    size_u = shape[1]
    geometry = ring_system.geometry
    b_obs = float(geometry.opening_deg_obs)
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
    zero_maps = RingSystemMaps(
        intensity=np.zeros(shape, dtype=np.float64),
        transmission=np.ones(shape, dtype=np.float64),
        mask=np.zeros(shape, dtype=np.bool_),
        depth_km=None,
        shadow_caster=shadow_caster,
    )
    features = ring_system.features or ()
    moonlets = list(ring_system.moonlets or ())
    if not features and not moonlets:
        return zero_maps

    # The vertical thickness keeps the plane from being thinner than a line: its
    # inclination is the least elevation, of the observer and of the Sun, the plane is
    # drawn at (see ring_thickness_inclination).
    inclination = ring_thickness_inclination(
        ring_system, km_per_pixel=km_per_pixel, epoch=epoch, time=time
    )
    edge_on = b_obs == 0.0
    if abs(math.sin(math.radians(b_obs))) < inclination:
        b_obs = math.copysign(math.degrees(math.asin(inclination)), b_obs)
        projection = replace(projection, opening_deg_obs=b_obs)
    # With no thickness a plane seen exactly edge-on is a curve with no width and draws
    # nothing, though its rings still shadow their planet.
    if b_obs == 0.0:
        return zero_maps
    mu = abs(math.sin(math.radians(b_obs)))
    # With no thickness and the Sun in the plane, mu0 is 0 and the rings emit nothing.
    mu0 = max(sun.mu0, inclination)
    # A plane seen or lit exactly edge-on shows its lit rim, so it takes the lit form.
    lit = (b_obs > 0.0) == (sun.z > 0.0)
    if inclination > 0.0:
        lit = lit or edge_on or sun.z == 0.0
    phase_angle = math.radians(
        phase_angle_deg if photometric_phase_angle_deg is None else photometric_phase_angle_deg
    )

    range_km = ring_system.range_km
    r, lam, radial_scale, xy = _ring_plane_grid(
        shape,
        center_v=center_v,
        center_u=center_u,
        projection=projection,
        with_xy=range_km is not None or projection.perspective,
    )
    reach = _RadialReach.of(r)
    # The viewing cosine the slant path through the ring reads: one value
    # orthographically, and each pixel's own in perspective, where every line of sight
    # crosses the plane at its own angle.
    view_mu: float | NDArrayFloatType = mu
    if projection.perspective:
        assert xy is not None
        view_mu = ring_view_cosine(xy[0], xy[1], projection=projection)

    # Compose the radial tau profile at each pixel center: emitting kinds add
    # their tau, gaps subtract (tau suppression), a wave's negative lobes
    # subtract, and the sum clips at zero.  The emission's A/4 * P factor is
    # the tau-weighted mean over the positive contributions, so a single
    # feature reproduces its closed form exactly.  Each feature is evaluated
    # only inside its radial annulus (see the module docstring): outside it
    # every contribution is exactly 0.0, so the bounding is a pure
    # optimization.  The same pass collects every boundary that falls inside a
    # pixel footprint and every pixel that a ramp's band overlaps; those pixels
    # are integrated across their footprints afterwards.
    #
    # A footprint reaches FOOTPRINT_HALF_WIDTH_PX * radial_scale ring-plane
    # units from its pixel center.  Orthographically radial_scale <= 1/|sin B|
    # everywhere; in perspective the bound is the largest scale on the grid.  This
    # margin, twice the strict bound for safety, keeps the bounding exact.
    if projection.perspective:
        footprint_margin = 2.0 * FOOTPRINT_HALF_WIDTH_PX * float(np.max(radial_scale))
    else:
        footprint_margin = 2.0 * FOOTPRINT_HALF_WIDTH_PX / mu
    tau_map = np.zeros(shape, dtype=np.float64)
    ap_weighted = np.zeros(shape, dtype=np.float64)
    ap_weight = np.zeros(shape, dtype=np.float64)
    placed: list[PlacedFeature] = []
    slopes: SlopeMap | None = None
    # An inclination mode's height shows as a radial shift in the plane the pixels are
    # mapped to: height * cot(B) * sin(lam) orthographically, plus a term in the radius
    # in perspective (RingProjection.height_shift).  The image side draws it; the
    # navigator side predicts without it, as the production ring model does.
    height_to_radius, height_per_radius = projection.height_shift()

    # Every boundary that a pixel's square can reach: the pixel, the boundary's offset
    # from its center in footprints, and whether the view allows it a footprint.  The
    # straight footprint reaches only the boundaries within half a footprint, but a
    # pixel whose radius curves across its square reaches others, which is known once
    # every boundary has been seen.
    reached_pixels: list[NDArrayIntType] = []
    reached_offsets: list[NDArrayFloatType] = []
    reached_allowed: list[NDArrayBoolType] = []
    reached_widths: list[NDArrayFloatType] = []
    for index, feature in enumerate(features):
        item = place_feature(
            feature,
            grid=grid,
            km_per_pixel=km_per_pixel,
            height_to_radius=height_to_radius,
            height_per_radius=height_per_radius,
            margin=footprint_margin,
            spokes_seed=feature_spokes_seed(spokes_seed, index) if _draws_spokes(feature) else 0,
        )
        layout, orbit, outer_orbit, lo, hi = (
            item.layout,
            item.orbit,
            item.outer_orbit,
            item.lo,
            item.hi,
        )
        placed.append(item)
        slices = reach.box(hi)
        if slices is None:
            continue
        box_v, sub_u = slices
        # The box is evaluated a strip of rows at a time, which keeps each strip's
        # temporaries small (see _GRID_STRIP_ROWS).  Every pixel is evaluated on its
        # own, so the maps and the set of boundary crossings are the same as from one
        # pass over the box; the crossings are sorted by pixel and offset before use.
        for strip_start in range(box_v.start, box_v.stop, _GRID_STRIP_ROWS):
            sub_v = slice(strip_start, min(strip_start + _GRID_STRIP_ROWS, box_v.stop))
            r_sub = r[sub_v, sub_u]
            sel = (r_sub >= lo) & (r_sub <= hi)
            if projection.perspective:
                # A pixel above the horizon sees past the ring plane; its radius is
                # infinite, which an outward edge's unbounded band would take in.
                sel &= np.isfinite(r_sub)
            else:
                # The footprint margin lets a pixel whose center lies beyond the feature
                # take part, since its footprint may reach in.  Along a nearly edge-on
                # plane the margin is far wider than the plane, and the footprint reaches
                # the feature only if the pixel itself lies within the feature's radius.
                floor = _pixel_floor_radius(sub_v, sub_u, center_v, center_u)
                sel &= floor <= hi - footprint_margin
            if not bool(np.any(sel)):
                continue
            r_sel = r_sub[sel]
            lam_sel = lam[sub_v, sub_u][sel]
            bounds = feature_boundaries(
                orbit, outer_orbit, lam_sel, epoch=epoch, time=time, structure=item.structure
            )
            accumulate_feature(
                item,
                feature_tau(layout, r_sel, bounds),
                brightness=(
                    None if item.brightness is None else item.brightness(r=r_sel, lam=lam_sel)
                ),
                tau=tau_map[sub_v, sub_u],
                ap_weighted=ap_weighted[sub_v, sub_u],
                ap_weight=ap_weight[sub_v, sub_u],
                sel=sel,
                phase_angle=phase_angle,
            )
            breakpoints = feature_breakpoint_radii(layout, bounds)
            band = feature_sloped_band(layout, bounds)
            if not breakpoints and band is None:
                # A density wave has neither, and it reaches over most of the frame.
                continue
            scale_sel = radial_scale[sub_v, sub_u][sel]
            box = _BoxIndex(sel=sel, sub_v=sub_v, sub_u=sub_u, size_u=size_u)
            # The width of the feature, which its boundaries' coverage is measured against.
            if bounds.outer is not None:
                feature_width = bounds.outer - bounds.inner
            else:
                feature_width = np.full(
                    r_sel.shape, np.inf if layout.width is None else layout.width
                )
            for r_break in breakpoints:
                offset = (r_break - r_sel) / scale_sel
                near = (offset > -CANDIDATE_REACH_PX) & (r_break - r_sel < footprint_margin)
                allowed = np.ones(near.shape, dtype=np.bool_)
                if projection.perspective:
                    # The scale is the slope of the radius at the pixel center.  Where
                    # the footprint reaches past the ring center the radius is not
                    # linear across it, and the slope cannot tell where a boundary
                    # lies; those pixels lie beside the horizon, far from the rings.  A
                    # footprint whose half reaches at most the camera's distance or one
                    # ring-plane pixel is not one of them.
                    half_reach = FOOTPRINT_HALF_WIDTH_PX * scale_sel
                    assert projection.distance is not None
                    allowed = half_reach <= np.maximum(r_sel, max(projection.distance, 1.0))
                if bool(np.any(near)):
                    reached_pixels.append(box.flat(near))
                    reached_offsets.append(offset[near])
                    reached_allowed.append(allowed[near])
                    reached_widths.append(feature_width[near])
            if band is not None:
                # A ramp's optical depth changes across every pixel its band overlaps,
                # so each such pixel is integrated along its footprint.
                if slopes is None:
                    slopes = SlopeMap.empty(shape)
                slopes.add(
                    band,
                    r=r_sel,
                    radial_scale=scale_sel,
                    sel=sel,
                    sub_v=sub_v,
                    sub_u=sub_u,
                    flat_of=box.flat,
                    margin=footprint_margin,
                )
    # A pixel whose radius curves across its square too much for a straight footprint is
    # integrated over its square, and its footprint reaches the boundaries and ramp
    # bands the square does.
    kept = [] if slopes is None else slopes.pending
    curved = find_curved_pixels(
        r,
        radial_scale,
        _concat_int(reached_pixels + [b.pixels for b in kept]),
        _concat_float(reached_widths + [b.width for b in kept]),
        exact_radius=_exact_radius_of(center_v, center_u, projection),
    )
    if slopes is not None:
        slopes.resolve(curved)
    pixels_reached = _concat_int(reached_pixels)
    offsets_reached = _concat_float(reached_offsets)
    span_start, span_end = curved.span(pixels_reached)
    inside = (offsets_reached > span_start) & (offsets_reached < span_end)
    inside &= np.concatenate(reached_allowed) if reached_allowed else inside
    all_crossings = pixels_reached[inside]
    crossing_offsets = offsets_reached[inside]
    ring_grid = RingGrid(r=r, lam=lam, radial_scale=radial_scale)
    split = split_sloped_pixels(
        slopes,
        all_crossings,
        placed,
        moonlets,
        grid=ring_grid,
        unclipped_tau=tau_map,
        render_grid=grid,
        curved=curved,
        epoch=epoch,
        time=time,
    )
    np.clip(tau_map, 0.0, None, out=tau_map)

    # Propeller lobes are local density disturbances, so they modify the
    # composed tau before the photometry evaluates it.  Like the radial
    # features, each propeller is evaluated only inside its radial annulus:
    # beyond the Gaussian-underflow reach both lobes are bitwise 0.0, the
    # factor is exactly 1.0, and multiplying by it is the identity, so the
    # bounding changes cost, never values.
    for moonlet in moonlets:
        propeller = moonlet.propeller
        if propeller is None:
            continue
        a_m, extent = propeller_radial_reach(moonlet, propeller, grid=grid)
        slices = reach.box(a_m + extent)
        if slices is None:
            continue
        sub_v, sub_u = slices
        r_sub = r[sub_v, sub_u]
        sel = (r_sub >= a_m - extent) & (r_sub <= a_m + extent)
        if not bool(np.any(sel)):
            continue
        factor = propeller_tau_factor(
            moonlet, propeller, r=r_sub[sel], lam=lam[sub_v, sub_u][sel], grid=grid
        )
        tau_view = tau_map[sub_v, sub_u]
        tau_view[sel] = tau_view[sel] * factor

    # The grid-sized maps below are built in place: a fresh grid-sized temporary costs
    # more than the arithmetic in it.  Each step is the IEEE operation of the plain
    # expression, so the maps are unchanged to the last bit.
    emitting = ap_weight > 0.0
    ap_map = ap_weighted
    np.divide(ap_map, ap_weight, out=ap_map, where=emitting)
    np.copyto(ap_map, 0.0, where=~emitting)
    intensity = ring_reflection_factor(tau_map, view_mu, mu0, lit=lit)
    intensity *= ap_map
    transmission: NDArrayFloatType = np.negative(tau_map)
    transmission /= view_mu
    np.exp(transmission, out=transmission)
    mask: NDArrayBoolType = tau_map > 0.0

    # Pixels that a boundary cuts are integrated across it: the emission and
    # transmission of each piece of the footprint, each at its own full tau,
    # averaged by length.  Mixing tau instead would brighten the pixel,
    # because the emission levels off as tau grows (#891).  A pixel that a
    # ramp's band overlaps is integrated in closed form along its footprint:
    # directly here when nothing cuts or curves it, and by cells otherwise.
    photometry = RingPhotometry(mu=view_mu, mu0=mu0, lit=lit, phase_angle=phase_angle)
    if split.linear.pixels.size:
        pixels = split.linear.pixels
        emission, linear_transmission, linear_mask = integrate_linear_pixels(
            split.linear, ap_map.flat[pixels], photometry=photometry
        )
        intensity.flat[pixels] = emission
        transmission.flat[pixels] = linear_transmission
        mask.flat[pixels] = linear_mask
    if all_crossings.size or split.cell_pixels.size:
        pixels, pixel_emission, pixel_transmission, pixel_mask = integrate_footprints(
            all_crossings,
            crossing_offsets,
            split.cell_pixels,
            split.curved_pixels,
            split.curved_cells,
            placed=placed,
            moonlets=moonlets,
            grid=ring_grid,
            photometry=photometry,
            render_grid=grid,
            squares=curved,
            epoch=epoch,
            time=time,
        )
        intensity.flat[pixels] = pixel_emission
        transmission.flat[pixels] = pixel_transmission
        mask.flat[pixels] = pixel_mask

    # Azimuthal structure (modulation, seeded spokes)
    # is albedo/illumination structure: it scales the emitted intensity and
    # leaves the optical depth -- and so the transmission -- untouched.
    azimuthal = ring_system.azimuthal
    if azimuthal is not None:
        intensity *= azimuthal_intensity_factor(
            azimuthal, r=r, lam=lam, grid=grid, spokes_seed=spokes_seed
        )

    # Moonlet discs: opaque point-like bodies at the ring's depth.  Each
    # disc replaces the ring emission with its own, extinguishes the
    # background through the transmission screen, and joins the composited
    # mask so a moonlet sitting in an empty gap still composites.  The
    # coverage is exactly 0.0 beyond half a render-grid pixel outside
    # the disc, so each disc is evaluated only inside its sky bounding box
    # (outside it the compositing forms are the identity); the bounding
    # changes cost, never values.
    for moonlet in moonlets:
        disc = moonlet_disc_coverage(
            moonlet,
            shape,
            center_v=center_v,
            center_u=center_u,
            projection=projection,
            grid=grid,
        )
        if disc is None:
            continue
        (sub_v, sub_u), coverage = disc
        amplitude = float(moonlet.amplitude)
        intensity[sub_v, sub_u] = intensity[sub_v, sub_u] * (1.0 - coverage) + amplitude * coverage
        transmission[sub_v, sub_u] = transmission[sub_v, sub_u] * (1.0 - coverage)
        mask[sub_v, sub_u] |= coverage > 0.0

    # The planet's shadow takes the sunlight from the rings and the moonlets in it,
    # and leaves their optical depth, and so the transmission, as it is.
    if planet is not None:
        intensity *= planet_shadow_lit_fraction(r, lam, sun=sun, planet=planet.shape)

    depth_km: NDArrayFloatType | None = None
    if range_km is not None:
        assert xy is not None
        # dlos is positive toward the observer on the render grid; the grid
        # returns it to detector pixels before the km scale.
        dlos_km = (
            grid.to_detector(ring_los_depth(xy[0], xy[1], projection=projection)) * km_per_pixel
        )
        depth_km = float(range_km) - dlos_km

    return RingSystemMaps(
        intensity=intensity,
        transmission=transmission,
        mask=mask,
        depth_km=depth_km,
        shadow_caster=shadow_caster,
    )


def _draws_spokes(feature: RingFeatureEntry) -> bool:
    """Whether a feature's structure has a spoke field, drawn from a seed."""
    structure = feature.structure
    return (
        structure is not None
        and structure.azimuthal is not None
        and (structure.azimuthal.spokes is not None)
    )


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


# Grid rows mapped to the ring plane at a time.  A strip's temporaries stay a few
# megabytes on a 4,000-pixel-wide render grid, where whole-grid temporaries
# would each cost a fresh allocation larger than its arithmetic.
_GRID_STRIP_ROWS = 256


def _exact_radius_of(
    center_v: float, center_u: float, projection: RingProjection
) -> Callable[[NDArrayFloatType, NDArrayFloatType], NDArrayFloatType] | None:
    """The true ring-plane radius at grid positions, for a view that needs it.

    Parameters:
        center_v: Ring-system center v on the render grid.
        center_u: Ring-system center u on the render grid.
        projection: The view on the render grid.

    Returns:
        A function from ``(v, u)`` positions in pixel-center indices to the radius there
        through the shared inverse projection, for a perspective view; None for an
        orthographic one, whose neighbor model is exact.
    """
    if not projection.perspective:
        return None

    def radius_at(v: NDArrayFloatType, u: NDArrayFloatType) -> NDArrayFloatType:
        r, _lam, _x, _y = ring_plane_from_sky(
            v + PIXEL_CENTER_TO_CORNER_PX - center_v,
            u + PIXEL_CENTER_TO_CORNER_PX - center_u,
            projection=projection,
        )
        return r

    return radius_at


def _ring_plane_grid(
    shape: tuple[int, int],
    *,
    center_v: float,
    center_u: float,
    projection: RingProjection,
    with_xy: bool,
) -> tuple[
    NDArrayFloatType,
    NDArrayFloatType,
    NDArrayFloatType,
    tuple[NDArrayFloatType, NDArrayFloatType] | None,
]:
    """Map every render-grid pixel center to the ring plane.

    Pixel centers relative to the projected ring center are mapped back to the ring
    plane through the shared inverse projection.  The grid starts as array rows and
    columns and the projection works in the geometry layer's pixel corner
    coordinates, where the scene states its center, so the half pixel goes on here.
    The grid is mapped a strip of rows at a time; each pixel is computed on its own,
    so the strips give the same bits as one pass over the whole grid.

    Parameters:
        shape: The render-grid shape.
        center_v: Ring-system center v on the render grid.
        center_u: Ring-system center u on the render grid.
        projection: The view on the render grid.
        with_xy: Whether to return the in-plane x and y coordinates, which the
            line-of-sight depth reads.

    Returns:
        The ring-plane radius, the longitude, the radial scale (the ring-plane
        radial distance per image pixel: dividing by it converts a radial distance to
        image pixels, so a pixel footprint spans one render-grid pixel whatever the
        foreshortening direction), and the x and y coordinates or None, each per
        pixel.
    """
    size_v, size_u = shape
    v_coords = np.arange(size_v, dtype=np.float64) + PIXEL_CENTER_TO_CORNER_PX
    u_coords = np.arange(size_u, dtype=np.float64) + PIXEL_CENTER_TO_CORNER_PX
    # A column and a row, which the projection broadcasts to the strip.
    dv = (v_coords - center_v)[:, np.newaxis]
    du = (u_coords - center_u)[np.newaxis, :]
    r = np.empty(shape, dtype=np.float64)
    lam = np.empty(shape, dtype=np.float64)
    radial_scale = np.empty(shape, dtype=np.float64)
    xy = (np.empty(shape, dtype=np.float64), np.empty(shape, dtype=np.float64)) if with_xy else None
    for start in range(0, size_v, _GRID_STRIP_ROWS):
        rows = slice(start, min(start + _GRID_STRIP_ROWS, size_v))
        r_rows, lam_rows, x_rows, y_rows = ring_plane_from_sky(dv[rows], du, projection=projection)
        r[rows] = r_rows
        lam[rows] = lam_rows
        radial_scale[rows] = ring_radial_scale(r_rows, x_rows, y_rows, projection=projection)
        if xy is not None:
            xy[0][rows] = x_rows
            xy[1][rows] = y_rows
    return r, lam, radial_scale, xy


def _pixel_floor_radius(
    rows: slice, columns: slice, center_v: float, center_u: float
) -> NDArrayFloatType:
    """The distance from the ring center to the nearest point of each pixel.

    An orthographic view never draws the ring plane larger than it is, so no point of a
    pixel has a ring-plane radius below its image distance from the ring center: along the
    major axis one pixel is one unit of radius, and the minor axis only lengthens it.

    Parameters:
        rows: The grid rows to cover.
        columns: The grid columns to cover.
        center_v: Ring-system center v on the render grid.
        center_u: Ring-system center u on the render grid.

    Returns:
        The distance, in render-grid pixels, per pixel of the rows and columns.
    """
    dv = np.arange(rows.start, rows.stop, dtype=np.float64) + PIXEL_CENTER_TO_CORNER_PX - center_v
    du = (
        np.arange(columns.start, columns.stop, dtype=np.float64)
        + PIXEL_CENTER_TO_CORNER_PX
        - center_u
    )
    near_v = np.maximum(np.abs(dv) - FOOTPRINT_HALF_WIDTH_PX, 0.0)
    near_u = np.maximum(np.abs(du) - FOOTPRINT_HALF_WIDTH_PX, 0.0)
    return stable_hypot(near_v[:, np.newaxis], near_u[np.newaxis, :])


@dataclass(frozen=True)
class _RadialReach:
    """The smallest ring-plane radius in each row and column of the grid.

    The pixels whose radius is at most some bound lie in the rows and columns whose
    smallest radius is at most that bound, so these minima give the exact bounding box
    of a disc of ring-plane radii for any projection.

    Parameters:
        rows: The smallest radius in each grid row.
        columns: The smallest radius in each grid column.
    """

    rows: NDArrayFloatType
    columns: NDArrayFloatType

    @classmethod
    def of(cls, r: NDArrayFloatType) -> '_RadialReach':
        """The minima of a radius grid.

        Parameters:
            r: The ring-plane radius at each pixel.

        Returns:
            The row and column minima.
        """
        return cls(rows=np.min(r, axis=1), columns=np.min(r, axis=0))

    def box(self, r_outer: float) -> tuple[slice, slice] | None:
        """Grid slices bounding every pixel whose radius is at most ``r_outer``.

        Parameters:
            r_outer: The outer ring-plane radius bound, in render-grid units; ``inf``
                selects the whole grid.

        Returns:
            ``(v_slice, u_slice)`` into the grid, or None when every pixel's radius
            is larger, so the feature lies off the grid.
        """
        rows = np.flatnonzero(self.rows <= r_outer)
        columns = np.flatnonzero(self.columns <= r_outer)
        if rows.size == 0 or columns.size == 0:
            return None
        return slice(int(rows[0]), int(rows[-1]) + 1), slice(int(columns[0]), int(columns[-1]) + 1)


@dataclass
class _BoxIndex:
    """Converts selections inside one feature's bounding box to flat grid indices.

    Parameters:
        sel: The feature's selected pixels within its box.
        sub_v: The box's row slice.
        sub_u: The box's column slice.
        size_u: The render grid's width.
    """

    sel: NDArrayBoolType
    sub_v: slice
    sub_u: slice
    size_u: int
    _selected: NDArrayIntType | None = None

    def flat(self, mask: NDArrayBoolType) -> NDArrayIntType:
        """Return the flat grid index of each selected pixel where ``mask`` is True.

        Parameters:
            mask: One entry per selected pixel, in selection order.

        Returns:
            The flat indices into the render grid.
        """
        if self._selected is None:
            self._selected = np.flatnonzero(self.sel)
        local = self._selected[mask]
        box_width = self.sub_u.stop - self.sub_u.start
        rows = self.sub_v.start + local // box_width
        cols = self.sub_u.start + local % box_width
        flat: NDArrayIntType = rows * self.size_u + cols
        return flat


def _concat_int(parts: list[NDArrayIntType]) -> NDArrayIntType:
    """Concatenate index arrays, or return an empty one."""
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)


def _concat_float(parts: list[NDArrayFloatType]) -> NDArrayFloatType:
    """Concatenate float arrays, or return an empty one."""
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float64)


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
            epoch=epoch,
            time=time,
        ),
    )
