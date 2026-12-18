"""Image-side optical-depth ring-plane renderer.

Draws the ``ring_system`` scene block's features that share one plane.  The planes of a
system are composed by :func:`~spindoctor.sim.render.rings.system.render_ring_system`.  The
features are radial tau features (ringlets, gaps,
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
the sine of the least elevation at which the feature is drawn, ``thickness / (2 * outermost
radius)`` (:func:`~spindoctor.sim.render.rings.planes.ring_thickness_inclinations`).  An
opening angle below it is drawn at it.  A ring plane seen exactly edge-on is therefore a line of
the thickness, whose pixels the footprint integration weighs by the area that they cover.  The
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
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np

from spindoctor.sim.render.rings.clutter import (
    azimuthal_intensity_factor,
    moonlet_disc_coverage,
    propeller_radial_reach,
    propeller_tau_factor,
)
from spindoctor.sim.render.rings.curved import CANDIDATE_REACH_PX, find_curved_pixels
from spindoctor.sim.render.rings.footprint import (
    DepthShare,
    PlacedFeature,
    RingGrid,
    SlopeMap,
    accumulate_feature,
    integrate_footprints,
    integrate_linear_pixels,
    split_sloped_pixels,
)
from spindoctor.sim.render.rings.photometry import (
    RingPhotometry,
    ring_multiple_scattering,
    ring_reflection_factor,
)
from spindoctor.sim.render.rings.placement import (
    RadialReach,
    feature_spokes_seed,
    pixel_floor_radius,
    place_feature,
)
from spindoctor.sim.render.rings.planetshine import FeatureResponse, planetshine_intensity
from spindoctor.sim.render.rings.profiles import (
    FOOTPRINT_HALF_WIDTH_PX,
    FeatureBoundaries,
    feature_boundaries,
    feature_breakpoint_radii,
    feature_sloped_band,
    feature_tau,
)
from spindoctor.sim.render.rings.shadows import (
    AzimuthalFactor,
    RingPlanet,
    RingShadowCaster,
    RingSun,
    RingTauField,
    SliverPixels,
    planet_shadow_lit_fraction,
    ring_frame,
    ring_lit_share,
    sliver_candidates,
    sliver_half_width,
    sliver_pixels,
)
from spindoctor.sim.render.stages import RenderGrid
from spindoctor.sim.scene.declare import declared_value
from spindoctor.sim.scene.truth_ring import (
    RingFeatureEntry,
    RingMoonlet,
    RingSystem,
)
from spindoctor.sim.shared.ring_projection import (
    RingProjection,
    ring_los_depth,
    ring_plane_from_sky,
    ring_radial_scale,
    ring_sight_rays,
    ring_view_cosine,
)
from spindoctor.support.constants import PIXEL_CENTER_TO_CORNER_PX
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType, NDArrayIntType

__all__ = [
    'RingSystemMaps',
    'plane_depth_km',
    'render_plane',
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
        moonlet_coverage: The share of each pixel that the plane's moonlet discs cover, or
            None unless the plane draws moonlets.  The other planes of the system are
            hidden behind it.
    """

    intensity: NDArrayFloatType
    transmission: NDArrayFloatType
    mask: NDArrayBoolType
    depth_km: NDArrayFloatType | None
    shadow_caster: RingShadowCaster | None = None
    moonlet_coverage: NDArrayFloatType | None = None


# The albedo, the Henyey-Greenstein asymmetry, and the dusty flag that set a feature's phase law,
# and the sine of the least elevation that the feature's own thickness gives its plane.
_ResponseKey = tuple[float, float | None, bool, float]


@dataclass(frozen=True)
class _GapSpan:
    """Where a gap lies at the pixels of a strip of the grid that it can reach.

    Parameters:
        pixels: The flat grid indices of the pixels, in increasing order.
        inner: The gap's inner radius at each pixel's longitude.
        outer: The gap's outer radius at each pixel's longitude.
        tau: The gap's optical depth at each pixel's longitude.
        lam: The ring-plane longitude of each pixel's center, in radians.
    """

    pixels: NDArrayIntType
    inner: NDArrayFloatType
    outer: NDArrayFloatType
    tau: NDArrayFloatType
    lam: NDArrayFloatType


@dataclass(frozen=True)
class _Reach:
    """The part of a pixel's footprint that a feature covers though it misses the center.

    Parameters:
        start: The smallest radius of the covered part.
        stop: The largest radius of the covered part.
        footprint: The radial length of the whole footprint.
    """

    start: NDArrayFloatType
    stop: NDArrayFloatType
    footprint: NDArrayFloatType


@dataclass
class _ResponseParts:
    """The pixels that the features of one albedo, phase law, and inclination weigh or lie beside.

    Parameters:
        feature: A feature that has the albedo and the phase law.
        inclination: The sine of the least elevation of the features' own plane.
        pixels: The flat grid indices of each batch of pixels.
        weights: The tau weight of the features at each batch's pixels.  A pixel whose center
            lies outside a feature but whose footprint reaches its boundary takes the weight
            that the feature has over the covered part of the footprint.
        lit_weights: The weights of each batch scaled by the features' brightness.
        held: For each batch, which pixels have the feature's own material at their center.
            The material that a gap takes from the pixel's center takes the same share of
            those weights.
        reach_weights: For each batch, the weight that the feature has over the part of the
            footprint that it covers.
        reach: For each batch, the part of the footprint that the feature covers.
    """

    feature: RingFeatureEntry
    inclination: float
    pixels: list[NDArrayIntType] = field(default_factory=list)
    weights: list[NDArrayFloatType] = field(default_factory=list)
    lit_weights: list[NDArrayFloatType] = field(default_factory=list)
    held: list[NDArrayBoolType] = field(default_factory=list)
    reach_weights: list[NDArrayFloatType] = field(default_factory=list)
    reach: list[_Reach] = field(default_factory=list)


def _depth_from_xy(
    xy: tuple[NDArrayFloatType, NDArrayFloatType],
    *,
    projection: RingProjection,
    grid: RenderGrid,
    km_per_pixel: float,
    range_km: float,
) -> NDArrayFloatType:
    """The depth of the ring plane at the in-plane coordinates of each pixel, in km.

    The line-of-sight offset is positive toward the observer on the render grid.  The grid
    returns it to detector pixels before the km scale.

    Parameters:
        xy: The in-plane x and y coordinates of each pixel.
        projection: The view in which the plane is drawn.
        grid: The render grid.
        km_per_pixel: The ring plane's scale, in km per ring-plane pixel.
        range_km: The range of the ring system's center.

    Returns:
        The depth of each pixel.
    """
    dlos_km = grid.to_detector(ring_los_depth(xy[0], xy[1], projection=projection)) * km_per_pixel
    result: NDArrayFloatType = range_km - dlos_km
    return result


def plane_depth_km(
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
        projection: The view in which the plane is drawn.
        grid: The render grid.
        km_per_pixel: The ring plane's scale, in km per ring-plane pixel.
        range_km: The range of the ring system's center.

    Returns:
        The depth of each pixel.
    """
    _r, _lam, _scale, xy = _ring_plane_grid(
        shape, center_v=center_v, center_u=center_u, projection=projection, with_xy=True
    )
    assert xy is not None
    return _depth_from_xy(
        xy, projection=projection, grid=grid, km_per_pixel=km_per_pixel, range_km=range_km
    )


def render_plane(
    shape: tuple[int, int],
    ring_system: RingSystem,
    *,
    features: list[RingFeatureEntry],
    feature_indices: tuple[int, ...],
    feature_inclinations: tuple[float, ...],
    moonlets: list[RingMoonlet],
    draws_moonlets: bool,
    inclination: float,
    center_v: float,
    center_u: float,
    projection: RingProjection,
    sun: RingSun,
    phase_angle_deg: float,
    planet: RingPlanet | None,
    km_per_pixel: float,
    time: float,
    epoch: float,
    grid: RenderGrid,
    spokes_seed: int,
    depth_share: Callable[..., NDArrayFloatType] | None = None,
    troughs: frozenset[int] = frozenset(),
) -> RingSystemMaps:
    """Render the features and moonlets that share one plane inclination.

    Parameters:
        shape: The shape of the planes drawn into.
        ring_system: The scene's typed ``ring_system`` block, for its geometry, range,
            scale, and azimuthal structure.
        features: The plane's features.
        feature_indices: The position of each feature in the system's list.  It seeds the
            feature's spoke field.
        feature_inclinations: The sine of the least elevation of each feature's own plane, in
            the order of ``features``.  The planet's light reaches a feature at the elevations
            of the feature's own plane and not those of the plane with which it is drawn.
        moonlets: The system's moonlets.  Each one's propeller changes the optical depth of
            every plane it reaches.
        draws_moonlets: Whether the plane draws the moonlets' discs.
        inclination: The sine of the least elevation at which the plane is drawn.
        center_v: Ring-system center v on the render grid.
        center_u: Ring-system center u on the render grid.
        projection: The view on the render grid.
        sun: The Sun's direction in the ring frame.
        phase_angle_deg: The scene Sun's phase angle, in degrees.
        planet: The planet the rings circle, or None.
        km_per_pixel: The ring plane's scale, in km per ring-plane pixel.
        time: Scene time in TDB seconds.
        epoch: Ring epoch in TDB seconds.
        grid: The render grid.
        spokes_seed: Seed for the azimuthal spoke field's realization.
        depth_share: The fraction of a gap's optical depth that this plane gives up at
            ring-plane radii and longitudes, or None to give up all of it.  A system of
            several planes passes one so that a gap's depth, and the depth of a density wave's
            troughs, comes off the material of the planes once between them.
        troughs: The positions, in the system's list, of the density waves that the plane draws
            for their negative lobes alone because their positive lobes belong to another plane.

    Returns:
        The plane's maps, without a shadow caster.
    """
    size_u = shape[1]
    geometry = ring_system.geometry
    b_obs = float(geometry.opening_deg_obs)
    zero_maps = RingSystemMaps(
        intensity=np.zeros(shape, dtype=np.float64),
        transmission=np.ones(shape, dtype=np.float64),
        mask=np.zeros(shape, dtype=np.bool_),
        depth_km=None,
    )
    if not features and not (moonlets and draws_moonlets):
        return zero_maps

    # The vertical thickness keeps the plane from being thinner than a line: its
    # inclination is the least elevation, of the observer and of the Sun, the plane is
    # drawn at (see ring_thickness_inclinations).
    edge_on = b_obs == 0.0
    if abs(math.sin(math.radians(b_obs))) < inclination:
        b_obs = math.copysign(math.degrees(math.asin(inclination)), b_obs)
        projection = replace(projection, opening_deg_obs=b_obs)
    # A plane of thickness 0 seen exactly edge-on is a curve of zero width and is invisible.
    # Its rings shadow their planet.
    if b_obs == 0.0:
        return zero_maps
    mu = abs(math.sin(math.radians(b_obs)))
    # With no thickness and the Sun in the plane, mu0 is 0 and the rings emit nothing.
    mu0 = max(sun.mu0, inclination)
    # A plane seen or lit exactly edge-on shows its lit rim, so it takes the lit form.
    lit = (b_obs > 0.0) == (sun.z > 0.0)
    if inclination > 0.0:
        lit = lit or edge_on or sun.z == 0.0
    phase_angle = math.radians(phase_angle_deg)

    range_km = ring_system.range_km
    r, lam, radial_scale, xy = _ring_plane_grid(
        shape,
        center_v=center_v,
        center_u=center_u,
        projection=projection,
        with_xy=range_km is not None or projection.perspective,
    )
    reach = RadialReach.of(r)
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
    albedo_weighted = np.zeros(shape, dtype=np.float64)
    gain_weighted = np.zeros(shape, dtype=np.float64)
    # The tau weight of each distinct albedo and phase law, for the planet's light.  A planet
    # of zero albedo has none, and the bookkeeping that the weights need is skipped.
    responses: dict[_ResponseKey, _ResponseParts] | None = (
        {} if planet is not None and planet.surface.reflects else None
    )
    # The optical depth that the features supply before any gap takes some away.
    tau_supplied = None if responses is None else np.zeros(shape, dtype=np.float64)
    # The radial extent and the optical depth of each gap, where it can overlap a footprint.
    gaps_taken: list[_GapSpan] = []
    with_gaps = any(f.kind == 'gap' for f in features)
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
    for index, feature, feature_inclination in zip(
        feature_indices, features, feature_inclinations, strict=True
    ):
        item = place_feature(
            feature,
            grid=grid,
            km_per_pixel=km_per_pixel,
            height_to_radius=height_to_radius,
            height_per_radius=height_per_radius,
            margin=footprint_margin,
            spokes_seed=feature_spokes_seed(spokes_seed, index) if _draws_spokes(feature) else 0,
        )
        if depth_share is not None and (item.layout.subtracts or item.layout.wave is not None):
            item = replace(item, depth_share=depth_share)
        if index in troughs:
            item = replace(item, troughs_only=True)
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
                floor = pixel_floor_radius(sub_v, sub_u, center_v, center_u)
                sel &= floor <= hi - footprint_margin
            if not bool(np.any(sel)):
                continue
            r_sel = r_sub[sel]
            lam_sel = lam[sub_v, sub_u][sel]
            bounds = feature_boundaries(
                orbit, outer_orbit, lam_sel, epoch=epoch, time=time, structure=item.structure
            )
            contribution = feature_tau(layout, r_sel, bounds)
            brightness = None if item.brightness is None else item.brightness(r=r_sel, lam=lam_sel)
            accumulate_feature(
                item,
                contribution,
                brightness=brightness,
                tau=tau_map[sub_v, sub_u],
                ap_weighted=ap_weighted[sub_v, sub_u],
                ap_weight=ap_weight[sub_v, sub_u],
                sel=sel,
                phase_angle=phase_angle,
                albedo_weighted=albedo_weighted[sub_v, sub_u],
                gain_weighted=gain_weighted[sub_v, sub_u],
                depth_share=(
                    None if item.depth_share is None else item.depth_share(r=r_sel, lam=lam_sel)
                ),
            )
            breakpoints = feature_breakpoint_radii(layout, bounds)
            # A gap's share of a plane steps at the boundaries of the material that it crosses, so
            # these cut the footprint of a pixel beside them as well.
            cuts = breakpoints
            if isinstance(item.depth_share, DepthShare):
                cuts = [*breakpoints, *item.depth_share.edge_radii(lam_sel)]
            scale_sel = radial_scale[sub_v, sub_u][sel]
            box = _BoxIndex(sel=sel, sub_v=sub_v, sub_u=sub_u, size_u=size_u)
            if responses is not None and tau_supplied is not None:
                everywhere = box.flat(np.ones(r_sel.shape, dtype=np.bool_))
                if not layout.subtracts and not item.troughs_only:
                    tau_supplied.flat[everywhere] += np.clip(contribution, 0.0, None)
                half_footprint = FOOTPRINT_HALF_WIDTH_PX * scale_sel
                if layout.subtracts and bounds.outer is not None and float(layout.tau) > 0.0:
                    # A gap takes its optical depth from the part of a footprint that it
                    # overlaps.
                    gap_tau = float(layout.tau) * (1.0 if bounds.weight is None else bounds.weight)
                    gaps_taken.append(
                        _GapSpan(
                            everywhere,
                            bounds.inner,
                            bounds.outer,
                            np.broadcast_to(gap_tau, r_sel.shape),
                            lam_sel,
                        )
                    )
                if not layout.subtracts and not item.troughs_only:
                    weight = np.clip(contribution, 0.0, None)
                    held = weight > 0.0
                    # The part of the footprint that the feature covers.  A pixel whose
                    # center lies outside the feature but whose footprint reaches it weighs
                    # the feature by its optical depth over that part, so that a feature that
                    # covers most of the footprint is not outvoted by one that holds only the
                    # center.  A pixel whose center a gap clears weighs the part that the gap
                    # leaves.
                    covered_from, covered_to = _covered_part(
                        contribution, r_sel, half_footprint, bounds, breakpoints
                    )
                    reach_tau = np.zeros(r_sel.shape)
                    if float(layout.tau) > 0.0:
                        reach_tau = (
                            float(layout.tau) * (covered_to - covered_from) / (2.0 * half_footprint)
                        )
                        if bounds.weight is not None:
                            reach_tau = reach_tau * bounds.weight
                    key = (
                        float(declared_value(feature, 'albedo')),
                        feature.phase_g,
                        bool(declared_value(feature, 'dusty')),
                        feature_inclination,
                    )
                    weight = np.where(held, weight, reach_tau)
                    keep = weight > 0.0
                    parts = responses.setdefault(key, _ResponseParts(feature, feature_inclination))
                    # The flat indices fit 32 bits, which halves what a frame-sized feature holds.
                    parts.pixels.append(box.flat(keep).astype(np.int32))
                    kept_weight = weight[keep]
                    parts.weights.append(kept_weight)
                    parts.held.append(held[keep])
                    parts.lit_weights.append(
                        kept_weight if brightness is None else (weight * brightness)[keep]
                    )
                    parts.reach_weights.append(reach_tau[keep])
                    # Only a gap reads the covered part of the footprint.
                    if with_gaps:
                        parts.reach.append(
                            _Reach(covered_from[keep], covered_to[keep], 2.0 * half_footprint[keep])
                        )
            band = feature_sloped_band(layout, bounds)
            if not cuts and band is None:
                # A density wave has neither, and it reaches over most of the frame.
                continue
            # The width of the feature, which its boundaries' coverage is measured against.
            if bounds.outer is not None:
                feature_width = bounds.outer - bounds.inner
            else:
                feature_width = np.full(
                    r_sel.shape, np.inf if layout.width is None else layout.width
                )
            for r_break in cuts:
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
    # The share of the material at a pixel's center that no gap has taken away.
    surviving = None
    if tau_supplied is not None:
        surviving = np.divide(
            tau_map, tau_supplied, out=np.ones(shape), where=tau_supplied > 0.0
        ).clip(0.0, 1.0)
        tau_supplied = None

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
    photometry = RingPhotometry(
        mu=view_mu, mu0=mu0, lit=lit, phase_angle=phase_angle, reference_mu=mu
    )
    albedo_map = albedo_weighted
    np.divide(albedo_map, ap_weight, out=albedo_map, where=emitting)
    gain_map = gain_weighted
    np.divide(gain_map, ap_weight, out=gain_map, where=emitting)
    intensity = ring_reflection_factor(tau_map, view_mu, mu0, lit=lit)
    intensity *= ap_map
    # Light that scattered more than once is sunlight.  The planet's shadow takes it away with
    # the single scattering.
    multiple = ring_multiple_scattering(tau_map, albedo_map, photometry.multiple_mu, mu0, lit=lit)
    multiple *= gain_map
    intensity += multiple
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
    if split.linear.pixels.size:
        pixels = split.linear.pixels
        emission, linear_transmission, linear_mask = integrate_linear_pixels(
            split.linear,
            ap_map.flat[pixels],
            albedo_map.flat[pixels],
            gain_map.flat[pixels],
            photometry=photometry,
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

    # A ring system seen edge-on is a sliver within each pixel that holds it.  The
    # radial footprint and the shadow's few samples lose its light as it crosses the pixel
    # grid, so these pixels take the mean over many points of the pixel, shadow included.
    sliver_outer = (
        max((item.hi for item in placed if not item.troughs_only), default=0.0) - footprint_margin
    )
    sliver_width = sliver_half_width(sliver_outer, projection)
    sliver: SliverPixels | None = None
    azimuthal = ring_system.azimuthal
    azimuthal_at: AzimuthalFactor | None = None
    if azimuthal is not None:

        def azimuthal_at(
            r_points: NDArrayFloatType, lam_points: NDArrayFloatType
        ) -> NDArrayFloatType:
            """Return the azimuthal brightness factor at ring-plane points."""
            return azimuthal_intensity_factor(
                azimuthal, r=r_points, lam=lam_points, grid=grid, spokes_seed=spokes_seed
            )

    if sliver_width > 0.0:
        # The planet's light weighs each albedo and phase law of the placed emitting features,
        # whether or not any pixel center holds the feature.
        law_features: list[tuple[RingFeatureEntry, float]] = []
        key_index: dict[_ResponseKey, int] = {}
        law_of_item: list[int | None] = []
        for item, feature_inclination in zip(placed, feature_inclinations, strict=True):
            if item.layout.subtracts or item.troughs_only or responses is None:
                law_of_item.append(None)
                continue
            key = (
                float(declared_value(item.feature, 'albedo')),
                item.feature.phase_g,
                bool(declared_value(item.feature, 'dusty')),
                feature_inclination,
            )
            if key not in key_index:
                key_index[key] = len(law_features)
                law_features.append((item.feature, feature_inclination))
            law_of_item.append(key_index[key])

        def planetshine_at(
            r_points: NDArrayFloatType,
            lam_points: NDArrayFloatType,
            tau_points: NDArrayFloatType,
            mu_points: NDArrayFloatType,
            shares: list[NDArrayFloatType],
        ) -> NDArrayFloatType:
            """Return the planet's light at ring-plane points, as it lights the pixels."""
            assert planet is not None
            indices = np.arange(tau_points.size)
            return planetshine_intensity(
                tau_points,
                np.exp(-tau_points / mu_points),
                r=r_points,
                lam=lam_points,
                mu=mu_points,
                sun=sun,
                frame=ring_frame(projection),
                planet=planet,
                responses=[
                    FeatureResponse(feature, inclination, indices, share)
                    for (feature, inclination), share in zip(law_features, shares, strict=True)
                ],
                observer_elevation_sign=math.copysign(1.0, b_obs),
                camera=_camera_position(projection),
            )

        sliver = sliver_pixels(
            sliver_candidates(
                shape,
                half_width=sliver_width,
                outer_radius=sliver_outer,
                center_v=center_v,
                center_u=center_u,
                node_deg=projection.node_deg,
            ),
            half_width=sliver_width,
            field=RingTauField(tuple(placed), tuple(moonlets), grid, epoch, time),
            center_v=center_v,
            center_u=center_u,
            projection=projection,
            sun=sun,
            planet=None if planet is None else planet.shape,
            multiple_mu=photometry.multiple_mu,
            mu0=mu0,
            face_lit=lit,
            phase_angle=phase_angle,
            law_of_item=law_of_item,
            planetshine_at=planetshine_at if responses is not None and planet is not None else None,
            azimuthal_factor=azimuthal_at,
        )
        intensity.flat[sliver.pixels] = sliver.intensity
        transmission.flat[sliver.pixels] = sliver.transmission
        mask.flat[sliver.pixels] = sliver.covered

    # The light that the planet reflects onto the rings.  The planet's shadow does not
    # take it away.
    planetshine: NDArrayFloatType | None = None
    if planet is not None and planet.surface.reflects:
        planetshine = planetshine_intensity(
            tau_map,
            transmission,
            r=r,
            lam=lam,
            mu=view_mu,
            sun=sun,
            frame=ring_frame(projection),
            planet=planet,
            responses=(
                []
                if surviving is None
                else _response_shares(
                    list((responses or {}).values()), surviving, gaps_taken, depth_share=depth_share
                )
            ),
            observer_elevation_sign=math.copysign(1.0, b_obs),
            camera=_camera_position(projection),
        )
        if sliver is not None and sliver.planetshine is not None:
            planetshine.flat[sliver.pixels] = sliver.planetshine
    # The shares are spent, and each is the size of the grid.
    surviving = None
    responses = None

    # Azimuthal structure (modulation, seeded spokes)
    # is albedo/illumination structure: it scales the emitted intensity and
    # leaves the optical depth -- and so the transmission -- untouched.
    if azimuthal is not None:
        azimuthal_factor = azimuthal_intensity_factor(
            azimuthal, r=r, lam=lam, grid=grid, spokes_seed=spokes_seed
        )
        if sliver is not None:
            # The sampled pixels have the factor in their light, at the points that hold it.
            azimuthal_factor.flat[sliver.pixels] = 1.0
        intensity *= azimuthal_factor
        if planetshine is not None:
            planetshine *= azimuthal_factor

    # Moonlet discs: opaque point-like bodies at the ring's depth.  Each
    # disc replaces the ring emission with its own, extinguishes the
    # background through the transmission screen, and joins the composited
    # mask so a moonlet sitting in an empty gap still composites.  The
    # coverage is exactly 0.0 beyond half a render-grid pixel outside
    # the disc, so each disc is evaluated only inside its sky bounding box
    # (outside it the compositing forms are the identity); the bounding
    # changes cost, never values.
    moonlet_light = np.zeros(shape, dtype=np.float64) if moonlets and draws_moonlets else None
    moonlet_cover = np.zeros(shape, dtype=np.float64) if moonlets and draws_moonlets else None
    for moonlet in moonlets if draws_moonlets else []:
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
        assert moonlet_light is not None
        assert moonlet_cover is not None
        intensity[sub_v, sub_u] *= 1.0 - coverage
        moonlet_cover[sub_v, sub_u] = 1.0 - (1.0 - moonlet_cover[sub_v, sub_u]) * (1.0 - coverage)
        moonlet_light[sub_v, sub_u] = (
            moonlet_light[sub_v, sub_u] * (1.0 - coverage) + amplitude * coverage
        )
        transmission[sub_v, sub_u] = transmission[sub_v, sub_u] * (1.0 - coverage)
        mask[sub_v, sub_u] |= coverage > 0.0
        if planetshine is not None:
            planetshine[sub_v, sub_u] *= 1.0 - coverage

    # The planet's shadow takes the sunlight from the rings and the moonlets in it,
    # and leaves their optical depth, and so the transmission, as it is.  The ring's light
    # is weighed by the ring material where the shadow's edge cuts a pixel.  A moonlet's
    # light takes the pixel's lit fraction, since the ring's material is not the moonlet.
    if planet is not None:
        lit_fraction = planet_shadow_lit_fraction(r, lam, sun=sun, planet=planet.shape)
        lit_share = ring_lit_share(
            lit_fraction,
            intensity > 0.0,
            field=RingTauField(tuple(placed), tuple(moonlets), grid, epoch, time),
            center_v=center_v,
            center_u=center_u,
            projection=projection,
            sun=sun,
            planet=planet.shape,
            mu=view_mu,
            mu0=mu0,
            face_lit=lit,
            phase_angle=phase_angle,
        )
        if sliver is not None:
            # The sampled pixels have the shadow in their light.
            lit_share.flat[sliver.pixels] = 1.0
        intensity *= lit_share
        if moonlet_light is not None:
            moonlet_light *= lit_fraction
    if moonlet_light is not None:
        intensity += moonlet_light
    if planetshine is not None:
        intensity += planetshine

    depth_km: NDArrayFloatType | None = None
    if range_km is not None:
        assert xy is not None
        depth_km = _depth_from_xy(
            xy,
            projection=projection,
            grid=grid,
            km_per_pixel=km_per_pixel,
            range_km=float(range_km),
        )
        if sliver is not None:
            # A sampled pixel is as deep as the material that covers it, not as its center ray.
            found = np.isfinite(sliver.los_depth)
            depth_km.flat[sliver.pixels[found]] = (
                float(range_km) - grid.to_detector(sliver.los_depth[found]) * km_per_pixel
            )

    return RingSystemMaps(
        intensity=intensity,
        transmission=transmission,
        mask=mask,
        depth_km=depth_km,
        moonlet_coverage=moonlet_cover,
    )


# The number of array elements that one block of the gaps' shares works through at once: the
# entries of the block times the cuts of each entry times the entries that it is compared with.
_PIECE_WORK = 20_000_000

# A share of a weight below this is the rounding of a gap that takes the whole of it.
_ROUNDING = 1.0e-12


def _covered_part(
    contribution: NDArrayFloatType,
    r: NDArrayFloatType,
    half: NDArrayFloatType,
    bounds: FeatureBoundaries,
    breakpoints: list[NDArrayFloatType],
) -> tuple[NDArrayFloatType, NDArrayFloatType]:
    """The radii between which a feature covers a pixel's footprint.

    A band covers the footprint between its two boundaries.  A feature with one boundary
    covers the footprint on the side of the boundary that holds the pixel's center, or on the
    other side where the center is outside the feature, as far as the footprint reaches.

    Parameters:
        contribution: The feature's optical depth at each pixel's center.
        r: The radius of each pixel's center.
        half: Half the radial length of each pixel's footprint.
        bounds: The feature's orbit radii at each pixel's longitude.
        breakpoints: The radii where the feature's optical depth steps or bends.

    Returns:
        The smallest and largest radius of the covered part, which are equal where the
        feature covers none of it.
    """
    if bounds.outer is not None:
        start = np.maximum(bounds.inner, r - half)
        stop = np.minimum(bounds.outer, r + half)
        return start, np.maximum(stop, start)
    start = np.zeros(r.shape)
    stop = np.zeros(r.shape)
    best = np.zeros(r.shape)
    held = contribution > 0.0
    for r_break in breakpoints:
        above = r_break > r
        low = np.where(
            above,
            np.where(held, r - half, r_break),
            np.where(held, np.maximum(r_break, r - half), r - half),
        )
        high = np.where(
            above,
            np.where(held, np.minimum(r_break, r + half), r + half),
            np.where(held, r + half, r_break),
        )
        share = np.clip(high - low, 0.0, None)
        nearer = share > best
        start = np.where(nearer, low, start)
        stop = np.where(nearer, high, stop)
        best = np.maximum(best, share)
    return start, stop


def _left_by_gaps(
    pixels: NDArrayIntType,
    start: NDArrayFloatType,
    stop: NDArrayFloatType,
    weight: NDArrayFloatType,
    footprint: NDArrayFloatType,
    gaps: list[_GapSpan],
    *,
    share: Callable[..., NDArrayFloatType] | None = None,
) -> NDArrayFloatType:
    """The share of each feature's covered part that the gaps leave.

    Each entry is one feature's covered part of one pixel's footprint.  The covered parts of a
    pixel's entries and the gaps divide the radii into pieces, in each of which the material
    and the gaps' depth are constant.  A gap takes its depth once from the material over a
    piece, and the entries share what it takes in proportion to their own material there.
    When the entries are one plane of several, the plane gives up its share of the gap's depth
    over each piece, and the boundaries that step the share cut the pieces too.  Only a pixel
    that a gap overlaps is worked out.

    Parameters:
        pixels: The flat grid index of each entry's pixel.
        start: The smallest radius of each entry's covered part.
        stop: The largest radius of each entry's covered part.
        weight: The feature's tau weight over each entry's covered part.
        footprint: The radial length of each entry's whole footprint.
        gaps: Where each gap lies at the pixels that it can reach.
        share: The share of a gap's depth that the plane gives up at ring-plane radii and
            longitudes (see :func:`plane_depth_shares`), or None to give up all of it.

    Returns:
        The share of each entry's weight that is left, 1 where no gap overlaps the entry's
        pixel.
    """
    left = np.ones(pixels.shape)
    if not gaps or pixels.size == 0:
        return left

    def lookup(pick: NDArrayIntType, gap: _GapSpan) -> tuple[NDArrayFloatType, ...]:
        """The gap's inner radius, outer radius, depth per unit of radius, and longitude."""
        where = np.minimum(np.searchsorted(gap.pixels, pixels[pick]), gap.pixels.size - 1)
        found = gap.pixels[where] == pixels[pick]
        return (
            gap.inner[where],
            gap.outer[where],
            np.where(found, gap.tau[where] / footprint[pick], 0.0),
            gap.lam[where],
        )

    # An entry that no gap overlaps keeps all its weight.  The material of the other entries of
    # its pixel matters only to an entry that a gap overlaps.
    reached = np.zeros(pixels.shape, dtype=np.bool_)
    longitude = np.zeros(pixels.shape)
    for gap in gaps:
        # Only an entry within the gap's whole radial extent can be overlapped.
        near = np.flatnonzero((stop > gap.inner.min()) & (start < gap.outer.max()) & ~reached)
        lower, upper, depth, lam = lookup(near, gap)
        hit = (depth > 0.0) & (np.minimum(stop[near], upper) > np.maximum(start[near], lower))
        reached[near] = hit
        longitude[near[hit]] = lam[hit]
    chosen = np.flatnonzero(reached)
    if chosen.size == 0:
        return left
    # The entries of each such pixel, padded to the same count, give the material at each entry.
    mates = np.flatnonzero(np.isin(pixels, pixels[chosen]))
    mates = mates[np.argsort(pixels[mates], kind='stable')]
    mate_pixels, group = np.unique(pixels[mates], return_inverse=True)
    column = np.arange(mates.size) - np.searchsorted(group, np.arange(mate_pixels.size))[group]
    low = np.zeros((mate_pixels.size, column.max() + 1))
    high = np.zeros(low.shape)
    density = np.zeros(low.shape)
    length = stop[mates] - start[mates]
    low[group, column] = start[mates]
    high[group, column] = stop[mates]
    density[group, column] = np.divide(
        weight[mates], length, out=np.zeros(mates.size), where=length > 0.0
    )
    # Work through the entries in blocks, to bound the arrays of pieces.  The largest arrays
    # hold a value for each entry, piece, and mate or gap.
    steps = 0
    if isinstance(share, DepthShare):
        steps = len(share.edge_radii(longitude[chosen[:1]]))
    pieces = 2 * low.shape[1] + 2 * len(gaps) + steps + 2
    size = max(1, _PIECE_WORK // (pieces * max(low.shape[1], len(gaps))))
    for block in np.array_split(chosen, max(1, -(-chosen.size // size))):
        found = [lookup(block, gap) for gap in gaps]
        inner = np.stack([f[0] for f in found], axis=1)
        outer = np.stack([f[1] for f in found], axis=1)
        depth = np.stack([f[2] for f in found], axis=1)
        own_low, own_high = start[block, None], stop[block, None]
        # Only the gaps that overlap an entry cut its covered part.
        takes = (depth > 0.0) & (np.minimum(own_high, outer) > np.maximum(own_low, inner))
        keep = np.argsort(~takes, axis=1, kind='stable')[:, : int(takes.sum(axis=1).max())]
        inner = np.take_along_axis(inner, keep, axis=1)
        outer = np.take_along_axis(outer, keep, axis=1)
        active = np.take_along_axis(takes, keep, axis=1)
        depth = np.where(active, np.take_along_axis(depth, keep, axis=1), 0.0)
        # A padded gap does not overlap any part of the entry, so its radii become the
        # entry's own lower end.
        inner = np.where(active, inner, own_low)
        outer = np.where(active, outer, own_low)
        mine = np.searchsorted(mate_pixels, pixels[block])
        stepped = [low[mine], high[mine], inner, outer, own_low, own_high]
        if isinstance(share, DepthShare):
            stepped.extend(radius[:, None] for radius in share.edge_radii(longitude[block]))
        cuts = np.concatenate(stepped, axis=1)
        cuts = np.sort(np.clip(cuts, own_low, own_high))
        middle = ((cuts[:, :-1] + cuts[:, 1:]) / 2.0)[:, :, None]
        material = np.sum(
            np.where((low[mine][:, None] <= middle) & (middle < high[mine][:, None]), 1.0, 0.0)
            * density[mine][:, None],
            axis=2,
        )
        taken = np.sum(
            np.where((inner[:, None] <= middle) & (middle < outer[:, None]), 1.0, 0.0)
            * depth[:, None],
            axis=2,
        )
        if share is not None:
            across = middle[:, :, 0]
            where_at = np.broadcast_to(longitude[block, None], across.shape)
            taken = taken * share(r=across, lam=where_at)
            if isinstance(share, DepthShare):
                # The plane's depth over the piece is what its share divides, and so what a
                # gap takes from.  A ramp's nominal depth is not.
                local = share.depth(r=across, lam=where_at) / footprint[block, None]
                material = np.where(material > 0.0, local, 0.0)
        kept = np.clip(1.0 - taken / np.where(material > 0.0, material, 1.0), 0.0, 1.0)
        covered = (own_high - own_low)[:, 0]
        left[block] = np.divide(
            np.sum(np.diff(cuts, axis=1) * kept, axis=1),
            covered,
            out=np.ones(block.size),
            where=covered > 0.0,
        )
    return left


def _response_shares(
    parts: list[_ResponseParts],
    surviving: NDArrayFloatType,
    gaps: list[_GapSpan],
    *,
    depth_share: Callable[..., NDArrayFloatType] | None = None,
) -> list[FeatureResponse]:
    """Each part's share of a pixel's emission, for the planet's light.

    A part stores only the pixels that it weighs, so the storage follows the pixels that the
    features cover and not the grid, however many laws there are.

    Parameters:
        parts: For each distinct albedo and phase law, a feature that has it, the pixels
            that its features weigh, and their weights.
        surviving: At each pixel, the share of the material at its center that no gap takes
            away.  A weight that comes from material at the center is scaled by it.
        gaps: Where each gap lies at the pixels that it can reach.  A weight that comes from the
            footprint's reach is reduced by the share of the material over the part of the
            footprint that the feature covers, all features' together, that the gaps take.
        depth_share: The share of a gap's depth that the plane gives up at ring-plane radii and
            longitudes, or None to give up all of it.

    Returns:
        One response for each part.  A pixel's shares are the weights of the parts at the
        pixel over their sum.
    """
    merged: list[
        tuple[RingFeatureEntry, float, NDArrayIntType, NDArrayFloatType, NDArrayFloatType]
    ] = []
    parts = [part for part in parts if part.pixels]
    if not parts:
        return []
    # A gap takes its optical depth once, from all the material in the part of the footprint
    # that it overlaps, and not from each feature separately.
    every_left: NDArrayFloatType | None = None
    if gaps:
        every_left = _left_by_gaps(
            np.concatenate([np.concatenate(part.pixels) for part in parts]),
            np.concatenate([r.start for part in parts for r in part.reach]),
            np.concatenate([r.stop for part in parts for r in part.reach]),
            np.concatenate([np.concatenate(part.reach_weights) for part in parts]),
            np.concatenate([r.footprint for part in parts for r in part.reach]),
            gaps,
            share=depth_share,
        )
    offset = 0
    total = np.zeros(surviving.size)
    # The dense accumulators of one part, cleared after each part.
    weights = np.zeros(surviving.size)
    lit = np.zeros(surviving.size)
    touched = np.zeros(surviving.size, dtype=np.bool_)
    for part in parts:
        # Each batch is one feature's pixels, each once, so a pixel takes the batches' weights
        # in the order of the batches.
        for batch, flat in enumerate(part.pixels):
            raw = part.weights[batch]
            left: NDArrayFloatType = np.ones(flat.size)
            if every_left is not None:
                left = every_left[offset : offset + flat.size]
                offset += flat.size
                left = np.where(left < _ROUNDING, 0.0, left)
            # A gap that takes the material at a pixel's center takes the same share of each
            # feature's weight there.  A gap that takes the part of the footprint beyond a
            # boundary takes its optical depth from the material over that part, which the
            # features share.
            # A pixel whose center a gap clears keeps what the gap leaves of the part of the
            # footprint that the feature covers.
            center = surviving.flat[flat]
            cleared = np.clip(
                part.reach_weights[batch] * left / np.where(raw > 0.0, raw, 1.0), 0.0, 1.0
            )
            cleared = np.where(cleared < _ROUNDING, 0.0, cleared)
            keep = np.where(part.held[batch], np.where(center < _ROUNDING, cleared, center), left)
            weights[flat] += raw * keep
            lit[flat] += part.lit_weights[batch] * keep
            touched[flat] = True
        # The part's entries are spent, and a frame-sized feature's are the largest arrays here.
        part.pixels.clear()
        part.weights.clear()
        part.lit_weights.clear()
        part.held.clear()
        part.reach_weights.clear()
        pixels = np.flatnonzero(touched)
        total[pixels] += weights[pixels]
        merged.append((part.feature, part.inclination, pixels, weights[pixels], lit[pixels]))
        weights.fill(0.0)
        lit.fill(0.0)
        touched.fill(False)
    if not merged:
        return []

    # The brightness of a feature scales its light and leaves the share of the pixel's optical
    # depth that it supplies, as it does in the light of the Sun.
    # A pixel whose every weight a gap has taken away has no share to give.
    def share(pixels: NDArrayIntType, lit: NDArrayFloatType) -> NDArrayFloatType:
        """A part's light over the pixels' total weight, 0 where the total is 0."""
        whole = total[pixels]
        return np.divide(lit, whole, out=np.zeros_like(lit), where=whole > 0.0)

    return [
        FeatureResponse(feature, inclination, pixels, share(pixels, lit))
        for feature, inclination, pixels, _weights, lit in merged
    ]


def _camera_position(projection: RingProjection) -> tuple[float, float, float] | None:
    """The camera's position in the ring frame for a perspective view, else None."""
    if not projection.perspective:
        return None
    origin, _direction = ring_sight_rays(np.zeros(1), np.zeros(1), projection=projection)
    return (float(origin[0][0]), float(origin[1][0]), float(origin[2][0]))


def _draws_spokes(feature: RingFeatureEntry) -> bool:
    """Whether a feature's structure has a spoke field, drawn from a seed."""
    structure = feature.structure
    return (
        structure is not None
        and structure.azimuthal is not None
        and (structure.azimuthal.spokes is not None)
    )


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
