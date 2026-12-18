"""Image-side optical-depth ring-system renderer: the planes of a system, composed.

:func:`render_ring_system` draws the ``ring_system`` scene block.  It groups the features
by the elevation at which they are drawn, draws each group as one plane with
:func:`~spindoctor.sim.render.rings.render.render_plane`, draws a ringlet that is a ribbon
with :mod:`spindoctor.sim.render.rings.ribbon`, shares each gap's optical depth among the
planes that carry material under it, and composites the planes into the per-pixel
intensity, transmission, and depth maps that the radiance stage reads.  The drawing rules
are described in the docstring of :mod:`spindoctor.sim.render.rings.render`.
"""

import math
from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from spindoctor.sim.render.rings.footprint import DepthShare, PlacedFeature
from spindoctor.sim.render.rings.placement import (
    place_feature,
    plane_depth_shares,
    ring_shadow_caster,
)
from spindoctor.sim.render.rings.planes import PlaneGroup, plane_groups, ring_thickness_inclinations
from spindoctor.sim.render.rings.render import RingSystemMaps, render_plane
from spindoctor.sim.render.rings.ribbon import (
    RibbonSpec,
    feature_ribbons,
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
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType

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
    # A gap takes its optical depth from the material that it crosses, whatever plane that
    # material is drawn in, so every plane receives the gaps of the others.  A density wave's
    # negative lobes take optical depth in the same way, so every plane receives the troughs of
    # the waves of the others.  Planes of a system that has several share each gap's depth and
    # each trough's (see plane_depth_shares).
    gaps = tuple(i for i, f in enumerate(all_features) if f.kind == 'gap' and i not in ribbons)
    waves = tuple(i for i, f in enumerate(all_features) if f.kind == 'wave' and i not in ribbons)
    merge = _PlaneMerge()
    view_sine = abs(math.sin(math.radians(projection.opening_deg_obs)))
    groups = plane_groups(
        inclinations, has_moonlets=bool(all_moonlets), view_sine=view_sine, sun_sine=sun.mu0
    )
    shares = _gap_depth_shares(
        groups,
        all_features,
        skip=set(ribbons),
        has_gaps=bool(gaps or waves),
        grid=grid,
        km_per_pixel=km_per_pixel,
        projection=projection,
        epoch=epoch,
        time=time,
    )
    # Planes drawn at the view's own elevation differ only in how the Sun lights them.  Their
    # transmissions are composed on one footprint (below) and not multiplied plane by plane.
    seen_alike = [g for g in groups if g.inclination <= view_sine]
    shared = len(seen_alike) > 1

    def draw_plane(
        indices_in: tuple[int, ...],
        *,
        inclination: float,
        draws_moonlets: bool,
        share: DepthShare | None,
    ) -> RingSystemMaps:
        """Render the plane of the given features, with the gaps and wave troughs of the others."""
        own = tuple(i for i in indices_in if i not in ribbons)
        troughs = tuple(i for i in waves if i not in own)
        indices = own + tuple(i for i in gaps if i not in own) + troughs
        return render_plane(
            shape,
            ring_system,
            features=[all_features[i] for i in indices],
            feature_indices=indices,
            feature_inclinations=tuple(inclinations.features[i] for i in indices),
            moonlets=all_moonlets,
            draws_moonlets=draws_moonlets,
            inclination=inclination,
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
            troughs=frozenset(troughs),
        )

    for group, share in zip(groups, shares, strict=True):
        merge.add(
            draw_plane(
                group.feature_indices,
                inclination=group.inclination,
                draws_moonlets=group.draws_moonlets,
                share=share,
            ),
            multiply=not (shared and group in seen_alike),
        )
    if shared:
        combined = draw_plane(
            tuple(i for g in seen_alike for i in g.feature_indices),
            inclination=max(g.inclination for g in seen_alike),
            draws_moonlets=any(g.draws_moonlets for g in seen_alike),
            share=_combined_share(
                [share for g, share in zip(groups, shares, strict=True) if g in seen_alike]
            ),
        )
        merge.multiply_transmission(combined.transmission)
    if ribbons:
        # Drawing the ribbons together lets ribbons that overlap in the image count their
        # shared coverage once.
        ribbon = feature_ribbons(
            [
                RibbonSpec(
                    feature=all_features[index],
                    height_km=height_km,
                    inclination=inclinations.features[index],
                )
                for index, height_km in ribbons.items()
            ],
            shape=shape,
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
            merge.add(
                RingSystemMaps(
                    intensity=ribbon.intensity,
                    transmission=ribbon.transmission,
                    mask=ribbon.mask,
                    depth_km=(
                        None
                        if ring_system.range_km is None
                        else float(ring_system.range_km)
                        - grid.to_detector(ribbon.toward_observer) * km_per_pixel
                    ),
                )
            )
    return replace(merge.result(), shadow_caster=shadow_caster)


def _combined_share(parts: list[DepthShare | None]) -> DepthShare | None:
    """The share of a gap's depth that planes drawn together give up.

    The planes that are drawn as one footprint give up the sum of their shares.  The other
    planes of the system give up the rest.  The whole gap is then subtracted once.

    Parameters:
        parts: The share function of each plane of the footprint, or None for each plane of
            a system that has one plane or no gap.

    Returns:
        The share function of the footprint, or None when the planes give up the whole depth.
    """
    functions = [part for part in parts if part is not None]
    if len(functions) < len(parts):
        return None

    def edges(lam: NDArrayFloatType) -> list[NDArrayFloatType]:
        """The boundaries that step any plane's share."""
        return [radius for function in functions for radius in function.edge_radii(lam)]

    def combined(*, r: NDArrayFloatType, lam: NDArrayFloatType) -> NDArrayFloatType:
        """The footprint's share of a gap's depth at each point."""
        total = np.zeros_like(r)
        for function in functions:
            total += function(r=r, lam=lam)
        clipped: NDArrayFloatType = np.minimum(total, 1.0)
        return clipped

    def held(*, r: NDArrayFloatType, lam: NDArrayFloatType) -> NDArrayFloatType:
        """The optical depth that the footprint's planes hold together at each point."""
        total = np.zeros_like(r)
        for function in functions:
            total += function.depth(r=r, lam=lam)
        return total

    return DepthShare(combined, edges, held)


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
) -> list[DepthShare | None]:
    """The share of a gap's depth, or of a wave's troughs, that each plane gives up.

    Parameters:
        groups: The planes of the system.
        features: The system's features.
        skip: The positions of the features that are drawn as ribbons.
        has_gaps: Whether any gap or density wave is drawn in a plane.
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
        floored = _floored_projection(projection, group.inclination)
        if floored.opening_deg_obs == 0.0:
            # A plane of zero thickness seen exactly edge-on is invisible.  It carries a share
            # of zero, and a height cannot be turned into a radial shift in that view.
            carriers.append([])
            continue
        height_to_radius, height_per_radius = floored.height_shift()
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


class _PlaneMerge:
    """The running composite of ring planes, so a plane's maps are freed once it is added.

    The planes cover the same pixels where their lines of different width overlap.  The
    transmissions multiply.  An opaque moonlet hides the planes added after the one that draws
    it, in both their light and their weight in the mean.  The intensity is the
    opacity-weighted mean emission of all the planes times the opacity of the whole,
    ``sum(I) / sum(o) * (1 - prod(T))`` with ``o = 1 - T``.  It is the sum where only one
    plane covers a pixel and never
    exceeds the sum where several do.  The depth at each pixel is that of the most opaque
    plane.
    """

    def __init__(self) -> None:
        """Start an empty composite."""
        self._transmission: NDArrayFloatType | None = None
        self._intensity: NDArrayFloatType | None = None
        self._opacity_sum: NDArrayFloatType | None = None
        self._mask: NDArrayBoolType | None = None
        self._depth_km: NDArrayFloatType | None = None
        self._winner: NDArrayFloatType | None = None
        self._cover: NDArrayFloatType | None = None

    def multiply_transmission(self, transmission: NDArrayFloatType) -> None:
        """Multiply the composite's transmission by a map composed outside the planes.

        Parameters:
            transmission: The transmission of planes drawn together, whose own maps were
                added with ``multiply=False``.
        """
        assert self._transmission is not None
        self._transmission = self._transmission * transmission

    def add(self, plane: RingSystemMaps, *, multiply: bool = True) -> None:
        """Fold one plane's maps into the composite.

        Parameters:
            plane: The maps of one plane.
            multiply: Whether the plane's transmission multiplies into the composite.  A
                plane drawn together with others of the same view leaves it to
                :meth:`multiply_transmission`.
        """
        if self._transmission is None:
            self._transmission = np.ones_like(plane.transmission)
            self._intensity = np.zeros_like(plane.intensity)
            self._opacity_sum = np.zeros_like(plane.transmission)
            self._mask = np.zeros_like(plane.mask)
        assert self._intensity is not None
        assert self._opacity_sum is not None
        assert self._mask is not None
        if multiply:
            self._transmission = self._transmission * plane.transmission
        opacity = 1.0 - plane.transmission
        intensity = plane.intensity
        if self._cover is not None:
            visible = 1.0 - self._cover
            opacity = opacity * visible
            intensity = intensity * visible
        if plane.moonlet_coverage is not None:
            self._cover = (
                plane.moonlet_coverage
                if self._cover is None
                else 1.0 - (1.0 - self._cover) * (1.0 - plane.moonlet_coverage)
            )
        self._intensity = self._intensity + intensity
        self._opacity_sum += opacity
        self._mask = self._mask | plane.mask
        if plane.depth_km is None:
            return
        if self._depth_km is None or self._winner is None:
            self._depth_km = plane.depth_km.copy()
            self._winner = plane.transmission.copy()
            return
        more_opaque = plane.transmission < self._winner
        self._depth_km = np.where(more_opaque, plane.depth_km, self._depth_km)
        self._winner = np.where(more_opaque, plane.transmission, self._winner)

    def result(self) -> RingSystemMaps:
        """The merged maps, without a shadow caster.

        Returns:
            The composite of every plane added, at least one.
        """
        assert self._transmission is not None
        assert self._intensity is not None
        assert self._opacity_sum is not None
        assert self._mask is not None
        covered = self._opacity_sum > 0.0
        total = self._intensity.copy()
        np.divide(
            total * (1.0 - self._transmission),
            self._opacity_sum,
            out=self._intensity,
            where=covered,
        )
        return RingSystemMaps(
            intensity=self._intensity,
            transmission=self._transmission,
            mask=self._mask,
            depth_km=self._depth_km,
        )


def _merge_planes(planes: list[RingSystemMaps]) -> RingSystemMaps:
    """Composite the maps of ring planes drawn at different elevations.

    Parameters:
        planes: The maps of every plane, at least one.

    Returns:
        The merged maps, without a shadow caster (see :class:`_PlaneMerge`).
    """
    merge = _PlaneMerge()
    for plane in planes:
        merge.add(plane)
    return merge.result()


def _floored_projection(projection: RingProjection, inclination: float) -> RingProjection:
    """The view with its opening angle raised to the least elevation of a plane.

    Parameters:
        projection: The view on the render grid.
        inclination: The sine of the least elevation at which the plane is drawn.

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
