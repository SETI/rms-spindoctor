"""Image-side body placement: one body into the frame.

:func:`render_single_body` draws one scene body.  An ellipsoid goes to the
ellipsoid renderer (:mod:`spindoctor.sim.render.bodies.ellipsoid`) and a
polyhedral-mesh body to the mesh renderer
(:mod:`spindoctor.sim.render.bodies.mesh`); either way the body is drawn at a
reference center on its canvas, cached, and translated into place (see
:mod:`spindoctor.sim.render.bodies.placement`).

The crater and relief knobs live only on this side of the information
boundary: they are truth keys the navigator never sees (its best model is
the smooth Lambert ellipsoid).
"""

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import lru_cache, partial
from typing import Any, TypedDict

import numpy as np

from spindoctor.sim.render.bodies.atmosphere import (
    AtmosphereSpec,
    HaloScreen,
    apply_atmosphere,
    atmosphere_spec_from_block,
    halo_reach,
)
from spindoctor.sim.render.bodies.ellipsoid import (
    EllipsoidBodyRender,
    EllipsoidBodySpec,
    render_ellipsoid_body,
)
from spindoctor.sim.render.bodies.ellipsoid_grid import CraterPlane
from spindoctor.sim.render.bodies.mesh import (
    mesh_body_outline_shortest,
    mesh_body_reach,
    place_mesh_body,
    render_single_mesh_body,
)
from spindoctor.sim.render.bodies.photometry import disc_mean_scale, scale_by_normal_albedo
from spindoctor.sim.render.bodies.placement import (
    LARGE_DRAWINGS_KEPT,
    BodyCanvas,
    PlacedBody,
    body_canvas,
    body_info,
    composite_body,
    place_single_body,
)
from spindoctor.sim.render.bodies.relief import synthesize_relief_field
from spindoctor.sim.render.bodies.supersample import (
    budgeted_anti_aliasing,
    is_small_body,
    place_supersampled,
)
from spindoctor.sim.render.bodies.texture import (
    albedo_spec_from_block,
    disc_texture_spec_from_block,
    transit_specs_from_block,
)
from spindoctor.sim.render.bodies.titan_haze import (
    resolve_model_atmosphere,
)
from spindoctor.sim.render.rings.shadows import RingShadowCaster
from spindoctor.sim.render.stages import RenderGrid
from spindoctor.sim.scene.fields import value_or
from spindoctor.sim.scene.truth_body import (
    DEFAULT_ANTI_ALIASING,
    DEFAULT_CRATER_MAX_RADIUS,
    DEFAULT_CRATER_MIN_RADIUS,
    DEFAULT_CRATER_POWER_LAW_EXPONENT,
    DEFAULT_CRATER_RELIEF_SCALE,
    DEFAULT_LIMB_RELIEF_CORR_DEG,
    DEFAULT_MINNAERT_K,
    DEFAULT_PHOTOMETRIC_LAW,
    DEFAULT_SURGE_WIDTH_DEG,
    Body,
    LitBody,
)
from spindoctor.sim.seeds import body_identity_seed, derive_effect_seed
from spindoctor.sim.shared.ellipsoid import (
    outline_half_extents,
    outline_semi_a,
    supersampling_scale,
)
from spindoctor.support.constants import PIXEL_CENTER_TO_CORNER_PX
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType

__all__ = [
    'ROUGHNESS_MAX_NODES',
    'ROUGHNESS_MIN_NODES',
    'ROUGHNESS_NODE_SPACING_PX',
    'ROUGHNESS_REACH_SIGMAS',
    'DiscMeanNotReproducibleError',
    'clear_ellipsoid_shape_caches',
    'ellipsoid_body_disc_mean',
    'ellipsoid_disc_mean',
    'render_single_body',
    'resolve_scene_body',
    'roughness_nodes',
    'scaled_body',
]

#: The spacing of the outline heights a rough limb is averaged over, in detector
#: pixels (see :func:`roughness_nodes`).
ROUGHNESS_NODE_SPACING_PX = 0.5
#: How many roughness RMS the averaged heights reach each way.
ROUGHNESS_REACH_SIGMAS = 3.0
#: The most outline heights a rough limb is averaged over.
ROUGHNESS_MAX_NODES = 101
#: The fewest outline heights a rough limb is averaged over, which keeps the heights
#: within one RMS of each other so their weighted RMS matches the roughness.
ROUGHNESS_MIN_NODES = 7


def resolve_scene_body(
    body: Body,
    *,
    index: int,
    instrument: str | None,
    filter_name: str | None,
    km_per_pixel: float,
) -> Body:
    """Resolve one scene body's name and named haze.

    A body that takes Titan's haze by name gets it in explicit keys, evaluated over the
    scene filter's passband.  A body without a name takes its positional default, so every
    name-keyed consumer (render order, masks, inventory) sees the same identity and two
    unnamed bodies cannot collide.

    Parameters:
        body: The typed scene body, after the planted roll has turned it.
        index: The body's position in the scene's ``bodies`` list.
        instrument: The scene's instrument.
        filter_name: The scene's ``detector.filter``, or None for the clear filter.
        km_per_pixel: The km one pixel spans at the body.

    Returns:
        The body with its name and its haze written out.
    """
    resolved = resolve_model_atmosphere(
        body, instrument=instrument, filter_name=filter_name, km_per_pixel=km_per_pixel
    )
    return replace(resolved, name=resolved.name_at(index))


def scaled_body(
    body: Body,
    *,
    center_v: float,
    center_u: float,
    range_km: float,
    grid: RenderGrid,
    preview: bool,
) -> Body:
    """The body as the renderer draws it: placed, ranged, and on the render grid.

    Parameters:
        body: The body from :func:`resolve_scene_body`.
        center_v: The center row on the render grid.
        center_u: The center column on the render grid.
        range_km: The body's range, explicit or positional.
        grid: The render grid, to which the semi-axes are converted.
        preview: Whether this is the editor's fast preview.  It draws each limb without
            supersampling, which at the default setting (a grid 4 times finer in each
            direction) costs most of a preview's time.

    Returns:
        The body with its center, semi-axes, range, and anti-aliasing set.
    """
    semi_a_px, semi_b_px, semi_c_px = body.semi_axes_px()
    return replace(
        body,
        center_v=center_v,
        center_u=center_u,
        semi_a_px=grid.to_render(semi_a_px),
        semi_b_px=grid.to_render(semi_b_px),
        semi_c_px=grid.to_render(semi_c_px),
        range_km=range_km,
        anti_aliasing=0.0 if preview else value_or(body.anti_aliasing, DEFAULT_ANTI_ALIASING),
    )


def _reference_center(size_v: int, size_u: int) -> tuple[float, float]:
    """The center an ellipsoid is drawn at for the shape cache: the frame center.

    Parameters:
        size_v: The render grid's rows.
        size_u: The render grid's columns.

    Returns:
        The center (v, u) in pixel corner coordinates.
    """
    return size_v / 2.0, size_u / 2.0


def roughness_nodes(sigma_px: float) -> tuple[NDArrayFloatType, NDArrayFloatType]:
    """The outline heights and weights that average a limb's unresolved roughness.

    Terrain too fine to resolve along the limb lifts and drops the outline by a
    Gaussian height of RMS ``sigma_px`` over distances shorter than the blur, so each
    pixel near the limb sees the average over those heights.  The average is taken
    as a sum of drawings of the body scaled to heights spaced
    :data:`ROUGHNESS_NODE_SPACING_PX` apart out to :data:`ROUGHNESS_REACH_SIGMAS`
    RMS each way, each weighted by the Gaussian.  Each drawing's edge already spreads
    over one pixel, so steps half a pixel apart add up to a smooth ramp.  At most
    :data:`ROUGHNESS_MAX_NODES` heights are drawn; a roughness so large it would
    need more spaces them wider, and a roughness so small that half-pixel steps would
    leave fewer than :data:`ROUGHNESS_MIN_NODES` spaces them closer, so the heights'
    weighted RMS stays within 2 percent of ``sigma_px``.

    Parameters:
        sigma_px: The roughness RMS, in detector pixels.

    Returns:
        The heights in units of the RMS, and their weights, which sum to 1.  A
        roughness under a twentieth of a pixel gives the one height 0.
    """
    if sigma_px < ROUGHNESS_NODE_SPACING_PX / 10.0:
        return np.zeros(1), np.ones(1)
    reach_px = ROUGHNESS_REACH_SIGMAS * sigma_px
    half = min(math.ceil(reach_px / ROUGHNESS_NODE_SPACING_PX), (ROUGHNESS_MAX_NODES - 1) // 2)
    half = max(half, (ROUGHNESS_MIN_NODES - 1) // 2)
    heights = np.linspace(-ROUGHNESS_REACH_SIGMAS, ROUGHNESS_REACH_SIGMAS, 2 * half + 1)
    weights = np.exp(-0.5 * heights**2)
    return heights, weights / weights.sum()


def _draw_ellipsoid(
    shape: tuple[int, int],
    center: tuple[float, float],
    crater_plane: CraterPlane | None,
    spec: EllipsoidBodySpec,
    grid: RenderGrid,
    roughness_rms: float,
) -> EllipsoidBodyRender:
    """Draw one ellipsoid body, its outline softened by its unresolved roughness.

    A body without roughness is drawn once.  A rough one is drawn at each height
    :func:`roughness_nodes` gives, every semi-axis scaled by one plus the height
    times the roughness, and the drawings' radiance and silhouettes are averaged.
    The scale moves the limb by the roughness and the disc inside by no more.

    Parameters:
        shape: The canvas dimensions (rows, columns) on the render grid.
        center: The body center (v, u) on the canvas.
        crater_plane: The craters' detector grid, as :func:`render_ellipsoid_body`
            takes it.
        spec: The body's ellipsoid spec.
        grid: The render grid the canvas is on.
        roughness_rms: The limb roughness RMS, a fraction of the radius.

    Returns:
        The averaged :class:`EllipsoidBodyRender`.
    """
    if roughness_rms <= 0.0:
        return render_ellipsoid_body(shape, center, spec, grid, crater_plane=crater_plane)
    radius_px = grid.to_detector(max(spec.semi_a_px, spec.semi_b_px, spec.semi_c_px))
    heights, weights = roughness_nodes(roughness_rms * radius_px)
    intensity = np.zeros(shape)
    silhouette = np.zeros(shape)
    for height, weight in zip(heights, weights, strict=True):
        scale = 1.0 + float(height) * roughness_rms
        drawing = render_ellipsoid_body(
            shape,
            center,
            replace(
                spec,
                semi_a_px=spec.semi_a_px * scale,
                semi_b_px=spec.semi_b_px * scale,
                semi_c_px=spec.semi_c_px * scale,
            ),
            grid,
            crater_plane=crater_plane,
        )
        intensity += weight * drawing.intensity
        silhouette += weight * drawing.silhouette
    return EllipsoidBodyRender(intensity=intensity, silhouette=silhouette)


@lru_cache(maxsize=30)
def _render_ellipsoid_shape_cached(
    size_v: int,
    size_u: int,
    crater_plane: CraterPlane | None,
    spec: EllipsoidBodySpec,
    grid: RenderGrid,
    roughness_rms: float,
) -> EllipsoidBodyRender:
    """Cache ellipsoid body shapes drawn on the frame at the reference center.

    The frozen spec, the render grid, and the roughness are the cache key, so bodies
    differing in any geometry, texture, relief, roughness, or photometry knob, or drawn
    on a different grid, occupy distinct entries;
    the caller translates the shape and its silhouette into place.  The crater plane
    is None except for a cratered body turned by a planted roll.
    """
    return _draw_ellipsoid(
        (size_v, size_u),
        _reference_center(size_v, size_u),
        crater_plane,
        spec,
        grid,
        roughness_rms,
    )


@lru_cache(maxsize=LARGE_DRAWINGS_KEPT)
def _render_large_ellipsoid_cached(
    shape: tuple[int, int],
    center: tuple[float, float],
    crater_plane: CraterPlane | None,
    spec: EllipsoidBodySpec,
    grid: RenderGrid,
    roughness_rms: float,
) -> EllipsoidBodyRender:
    """Cache the last ellipsoid bodies drawn on a large canvas.

    A large canvas reaches past the frame, or is a supersampled small body's box.  The
    cache keeps :data:`~spindoctor.sim.render.bodies.placement.LARGE_DRAWINGS_KEPT`
    drawings, which bounds its memory however many small bodies a scene holds.
    """
    return _draw_ellipsoid(shape, center, crater_plane, spec, grid, roughness_rms)


def clear_ellipsoid_shape_caches() -> None:
    """Drop the cached ellipsoid body shapes and disc means (test/tooling helper)."""
    _render_ellipsoid_shape_cached.cache_clear()
    _render_large_ellipsoid_cached.cache_clear()
    _smooth_disc_mean.cache_clear()


def render_single_body(
    img: NDArrayFloatType,
    body: LitBody,
    shift_v: float,
    *,
    shift_u: float,
    body_streams_seed: int,
    body_index: int = 0,
    grid: RenderGrid,
    margin: int = 0,
    roll_deg: float = 0.0,
    ring_shadow: RingShadowCaster | None = None,
    psf_sigma: float = 0.0,
) -> tuple[NDArrayBoolType, dict[str, Any]]:
    """Render a single body and composite it over the image.

    The body goes over what the image holds by how much of each pixel it covers,
    after its haze halo if it has one (see
    :func:`~spindoctor.sim.render.bodies.placement.composite_body`).  A body too small
    for the rasterizers to keep its light is drawn on a fine grid of its own and
    averaged back to the render grid first (see
    :mod:`spindoctor.sim.render.bodies.supersample`).

    Parameters:
        img: Image array to composite over in place.
        body: The body, parsed by :func:`~spindoctor.sim.scene.validate.parse_body`
            and given the scene's light by
            :meth:`~spindoctor.sim.scene.truth_body.LitBody.lit`, with the illumination
            and phase angles the scene's Sun gives it.  Its centers and axes must be on
            the render grid.  Its
            atmosphere's pixel lengths are converted here, through ``grid``.  Its
            surface texture and transit lengths stay in detector pixels, the unit of
            the detector grid on which the ellipsoid renderer lays out relief and
            craters.  A key the body omits
            takes its declared default, and a body without a name takes the name
            ``body_index`` gives it.
        shift_v: The v component of the planted offset turned by the roll (R d), on the
            render grid, added to the body's center.
        shift_u: The u component of the planted offset turned by the roll, likewise.
        body_streams_seed: The scene's seed for every body's random streams.  Each
            body mixes its index and name into it to get its own identity seed (see
            :func:`~spindoctor.sim.seeds.body_identity_seed`).  Its craters draw from
            that identity seed, and its relief terrain, albedo noise, and mesh pose
            scatter each from a named stream of it, so bodies with identical geometry
            still get independent surfaces.
        body_index: Stable index of this body in the scene's body list, mixed
            into the body's identity seed alongside the body name.
        grid: The render grid the image is on.  An ellipsoid is shaded on its
            working grid, the render grid or, when the render grid is the detector
            grid, its anti-aliasing supersample grid (see
            :class:`~spindoctor.sim.render.bodies.ellipsoid.EllipsoidBodySpec`).
        margin: How many pixels the image extends past the frame on each side.  The
            body is painted across the margin as well as the frame; its center, its
            inventory entry, and its drawing belong to the frame.
        roll_deg: The planted roll the body was turned by, in degrees; 0 for the body
            as the scene states it.  The body's own fields already carry the roll,
            except the crater layout, which is drawn on the image grid: the ellipsoid
            renderer lays the craters out for the unrolled body and turns them by this
            angle.
        ring_shadow: The ring system's shadow, for the planet the system circles,
            which is an ellipsoid; None for every other body.
        psf_sigma: The scene PSF core sigma in detector pixels, 0 for no PSF.  It
            chooses how a body too small for the fine grid to resolve deposits its
            light, as it does for the stars.

    Returns:
        Tuple of (body_mask, body_info_dict) where body_info_dict contains
        the upper-cased name, the inventory item, the body's coverage on the image
        under ``'coverage'``, a haze body's positioned halo under ``'halo'``, and,
        for a mesh body whose pose scatter drew a perturbation,
        ``pose_scatter_drawn_deg``.  The mask and the coverage are on the image, the
        frame and its margin.
    """
    size_v = img.shape[0] - 2 * margin
    size_u = img.shape[1] - 2 * margin
    center_v = (size_v / 2.0 if body.center_v is None else body.center_v) + shift_v
    center_u = (size_u / 2.0 if body.center_u is None else body.center_u) + shift_u

    if is_small_body(body):
        reach_px, body_reach_px = _small_body_reach(
            body, body_streams_seed=body_streams_seed, body_index=body_index, grid=grid
        )
        placed = place_supersampled(
            body,
            shortest_semi_axis_px=_small_body_shortest_semi_axis(
                body, body_streams_seed=body_streams_seed, body_index=body_index
            ),
            center_v=center_v,
            center_u=center_u,
            reach_px=reach_px,
            body_reach_px=body_reach_px,
            place=partial(
                _place_in_box,
                body_streams_seed=body_streams_seed,
                body_index=body_index,
                roll_deg=roll_deg,
                ring_shadow=ring_shadow,
                render_factor=grid.factor,
            ),
            grid=grid,
            image_shape=(img.shape[0], img.shape[1]),
            margin=margin,
            psf_sigma=psf_sigma,
        )
    elif body.shape_model == 'polyhedral_mesh':
        # An irregular body renders from a polyhedral mesh at a scene-supplied pose.
        return render_single_mesh_body(
            img,
            body,
            center_v=center_v,
            center_u=center_u,
            **_mesh_arguments(body, grid),
            grid=grid,
            body_streams_seed=body_streams_seed,
            body_index=body_index,
            margin=margin,
        )
    else:
        placed = _place_ellipsoid_body(
            (img.shape[0], img.shape[1]),
            body,
            center_v=center_v,
            center_u=center_u,
            body_streams_seed=body_streams_seed,
            body_index=body_index,
            grid=grid,
            margin=margin,
            roll_deg=roll_deg,
            ring_shadow=ring_shadow,
            ring_shadow_scale=1.0,
            box_drawing=False,
        )
    half_extent_v, half_extent_u = _inventory_half_extents(body)
    mask = composite_body(img, placed)
    return mask, body_info(
        placed,
        body_name=body.name_at(body_index).upper(),
        center_v=center_v,
        center_u=center_u,
        half_extent_v=half_extent_v,
        half_extent_u=half_extent_u,
        range_km=body.range_km,
    )


class _MeshArguments(TypedDict):
    """The geometry and lighting keywords of a mesh body's drawing."""

    semi_a_px: float
    semi_b_px: float
    semi_c_px: float
    illumination_angle: float
    phase_angle: float
    anti_aliasing: float


def _mesh_arguments(body: LitBody, grid: RenderGrid) -> _MeshArguments:
    """The geometry and lighting a mesh body is drawn with.

    Parameters:
        body: The body, on the render grid.
        grid: The render grid.

    Returns:
        The semi-axes, the light's azimuth and the phase angle in radians, and the
        silhouette's anti-aliasing, as keywords of
        :func:`~spindoctor.sim.render.bodies.mesh.render_single_mesh_body`.
    """
    semi_a_px, semi_b_px, semi_c_px = body.semi_axes_px()
    return _MeshArguments(
        semi_a_px=semi_a_px,
        semi_b_px=semi_b_px,
        semi_c_px=semi_c_px,
        illumination_angle=float(np.radians(body.illumination_angle)),
        phase_angle=float(np.radians(body.phase_angle)),
        # Silhouette anti-aliasing is consumed only on the detector grid, matching the
        # ellipsoid renderer: a finer render grid resolves the limb on its own, and
        # supersampling the mesh rasterizer on top of it would multiply the render cost
        # for no rendered difference worth having.
        anti_aliasing=(
            value_or(body.anti_aliasing, DEFAULT_ANTI_ALIASING) if grid.factor == 1 else 0.0
        ),
    )


def _inventory_half_extents(body: LitBody) -> tuple[float, float]:
    """The half-extents of a body's outline along v and u, as its inventory records them.

    Parameters:
        body: The body, on the render grid.

    Returns:
        Tuple of (half_extent_v, half_extent_u).  A mesh body's pose is an arbitrary 3D
        rotation, so both are the bounding sphere of its ellipsoidal envelope.
    """
    if body.shape_model == 'polyhedral_mesh':
        envelope = max(body.semi_axes_px())
        return envelope, envelope
    return _projected_half_extents(body)


def _place_in_box(
    body: LitBody,
    *,
    image_shape: tuple[int, int],
    center_v: float,
    center_u: float,
    grid: RenderGrid,
    body_streams_seed: int,
    body_index: int,
    roll_deg: float,
    ring_shadow: RingShadowCaster | None,
    render_factor: int,
) -> PlacedBody:
    """Place a body on a box of its own, which is the frame of its drawing.

    Parameters:
        body: The body, on the grid.
        image_shape: The box's rows and columns on the grid.
        center_v: The body center's v on the box.
        center_u: The body center's u on the box.
        grid: The grid the box is on.
        body_streams_seed: The scene's seed for every body's random streams.
        body_index: The body's position in the scene's body list.
        roll_deg: The planted roll the body was turned by, in degrees.
        ring_shadow: The ring system's shadow on the body, or None.
        render_factor: The factor of the render grid the box is a part of, so the box's
            pixels convert to render pixels for the shadow.

    Returns:
        The body on the box.
    """
    if body.shape_model == 'polyhedral_mesh':
        return place_mesh_body(
            image_shape,
            body,
            center_v=center_v,
            center_u=center_u,
            **_mesh_arguments(body, grid),
            grid=grid,
            body_streams_seed=body_streams_seed,
            body_index=body_index,
            margin=0,
            box_drawing=True,
        )
    return _place_ellipsoid_body(
        image_shape,
        body,
        center_v=center_v,
        center_u=center_u,
        body_streams_seed=body_streams_seed,
        body_index=body_index,
        grid=grid,
        margin=0,
        roll_deg=roll_deg,
        ring_shadow=ring_shadow,
        ring_shadow_scale=grid.factor / render_factor,
        box_drawing=True,
    )


def _place_ellipsoid_body(
    image_shape: tuple[int, int],
    body: LitBody,
    *,
    center_v: float,
    center_u: float,
    body_streams_seed: int,
    body_index: int,
    grid: RenderGrid,
    margin: int,
    roll_deg: float,
    ring_shadow: RingShadowCaster | None,
    ring_shadow_scale: float,
    box_drawing: bool,
) -> PlacedBody:
    """Place one ellipsoid body on the image.

    The body is drawn at the reference center on its canvas through the shape cache,
    given its haze layer, and translated into place.

    Parameters:
        image_shape: The rows and columns of the image, the frame and its margin.
        body: The body, on the render grid.
        center_v: Body center V in the image (offset already applied).
        center_u: Body center U in the image (offset already applied).
        body_streams_seed: The scene's seed for every body's random streams.
        body_index: The body's position in the scene's body list.
        grid: The render grid the image is on.
        margin: How many pixels the image extends past the frame on each side.
        roll_deg: The planted roll the body was turned by, in degrees.
        ring_shadow: The ring system's shadow on the body, or None.
        ring_shadow_scale: How many pixels of this image span one render pixel: 1 on the
            render grid, the fine factor on a supersampled small body's box.
        box_drawing: True when the image is a supersampled small body's box, whose
            drawing can hold millions of pixels, so it is kept with the large canvases
            and not with the shapes drawn on a frame.

    Returns:
        The body on the image.
    """
    size_v = image_shape[0] - 2 * margin
    size_u = image_shape[1] - 2 * margin
    seeds = _surface_seeds(body, body_streams_seed=body_streams_seed, body_index=body_index)
    atmosphere_spec = atmosphere_spec_from_block(body.atmosphere, grid=grid)
    reach_v, reach_u = _ellipsoid_reach(body, atmosphere_spec, relief_seed=seeds.relief_seed)
    canvas = body_canvas(
        (size_v, size_u),
        center_v=center_v,
        center_u=center_u,
        reach_v=reach_v,
        reach_u=reach_u,
        grid=grid,
        frame_margin=margin,
    )
    if canvas.is_empty:
        return PlacedBody.unseen()
    # The silhouette comes back separately from the radiance: a transit umbra or a
    # zero-albedo spot renders black but still belongs to the body.
    ellipsoid_spec = _ellipsoid_spec(body, seeds, roll_deg=roll_deg)
    if box_drawing:
        # A fine box's drawing counts the rasterizer's own supersampling in its budget.
        ellipsoid_spec = replace(
            ellipsoid_spec,
            anti_aliasing=budgeted_anti_aliasing(ellipsoid_spec.anti_aliasing, canvas.shape),
        )
    crater_fill = value_or(body.crater_fill, 0.0)
    crater_canvas = canvas
    if roll_deg != 0.0 and crater_fill > 0.0:
        # A rolled body lays its craters out where the unrolled body lays them, on
        # the unrolled body's frame or plane, and then turns them.
        unrolled_reach = _ellipsoid_reach(
            replace(body, rotation_z=value_or(body.rotation_z, 0.0) + roll_deg),
            atmosphere_spec,
            relief_seed=seeds.relief_seed,
        )
        crater_canvas = body_canvas(
            (size_v, size_u),
            center_v=center_v,
            center_u=center_u,
            reach_v=unrolled_reach[0],
            reach_u=unrolled_reach[1],
            grid=grid,
        )
    crater_plane = _crater_plane(
        canvas, crater_canvas, crater_fill=crater_fill, roll_deg=roll_deg, grid=grid
    )
    roughness_rms = body.limb_roughness()
    ellipsoid_render = (
        _render_ellipsoid_shape_cached(
            size_v, size_u, crater_plane, ellipsoid_spec, grid, roughness_rms
        )
        if canvas.on_frame and not box_drawing
        else _render_large_ellipsoid_cached(
            canvas.shape, canvas.center, crater_plane, ellipsoid_spec, grid, roughness_rms
        )
    )
    body_shape, halo = _apply_body_atmosphere(
        ellipsoid_render,
        body,
        atmosphere_spec,
        center=canvas.center,
        # The mean is taken over a drawing sampled as this render samples the body, with its
        # roughness and its center's place in a pixel, so a thin crescent of a sphere is
        # normalized like any other.
        disc_mean=partial(
            ellipsoid_disc_mean,
            ellipsoid_spec,
            grid_factor=grid.factor,
            roughness_rms=roughness_rms,
            center_offset=_fraction_of_pixel(canvas.center),
        ),
    )
    if ring_shadow is not None:
        body_shape = _ring_shadowed(
            body_shape,
            ellipsoid_render.silhouette,
            center=canvas.center,
            caster=ring_shadow,
            scale=ring_shadow_scale,
        )
    return place_single_body(
        image_shape,
        body_shape,
        ellipsoid_render.silhouette,
        center_v=center_v,
        center_u=center_u,
        canvas=canvas,
        halo=halo,
    )


def _ring_shadowed(
    body_shape: NDArrayFloatType,
    silhouette: NDArrayFloatType,
    *,
    center: tuple[float, float],
    caster: RingShadowCaster,
    scale: float,
) -> NDArrayFloatType:
    """Return the planet's drawing, dimmed where the rings block its sunlight.

    Only the box around the silhouette is traced.  The drawing may come from the shape
    cache, so the dimmed drawing is a fresh array.

    Parameters:
        body_shape: The planet's intensity, drawn at ``center`` on its canvas.
        silhouette: The planet's coverage on the same canvas.
        center: The planet's center ``(v, u)`` on the canvas, in pixel corner
            coordinates.
        caster: The ring system's shadow.
        scale: How many pixels of the drawing span one render pixel, so a small body drawn
            on a fine grid is shadowed at the same place on the planet as a large one,
            and each of its pixels takes the shadow's edge over its own width.

    Returns:
        The dimmed intensity.
    """
    rows = np.flatnonzero(np.any(silhouette > 0.0, axis=1))
    cols = np.flatnonzero(np.any(silhouette > 0.0, axis=0))
    if rows.size == 0:
        return body_shape
    box = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))
    dv = (np.arange(box[0].start, box[0].stop) + (PIXEL_CENTER_TO_CORNER_PX - center[0])) / scale
    du = (np.arange(box[1].start, box[1].stop) + (PIXEL_CENTER_TO_CORNER_PX - center[1])) / scale
    dimmed = body_shape.copy()
    dimmed[box] *= caster.transmission(dv[:, np.newaxis], du[np.newaxis, :], width=1.0 / scale)
    return dimmed


def _small_body_shortest_semi_axis(
    body: LitBody, *, body_streams_seed: int, body_index: int
) -> float | None:
    """The shortest semi-axis of a small mesh body's posed outline, or None.

    A mesh's third axis is its depth at zero pose, not its shortest outline axis, so the
    posed envelope says how resolved the body is.  An ellipsoid's outline is known from
    its own fields, so it returns None.

    Parameters:
        body: The body, on the render grid.
        body_streams_seed: The scene's seed for every body's random streams.
        body_index: The body's position in the scene's body list.

    Returns:
        The shortest semi-axis in render pixels, or None to take it from the body.
    """
    if body.shape_model != 'polyhedral_mesh':
        return None
    return mesh_body_outline_shortest(
        body,
        semi_axes_px=body.semi_axes_px(),
        body_streams_seed=body_streams_seed,
        body_index=body_index,
    )


def _small_body_reach(
    body: LitBody, *, body_streams_seed: int, body_index: int, grid: RenderGrid
) -> tuple[float, float]:
    """How far a small body's drawing and its outline reach from its center.

    An ellipsoid's drawing reaches as far as its outline, its relief, and its halo do,
    and its outline as far as the outline and the relief do.  A mesh body has no halo,
    so both reaches are those of its mesh's farthest vertex, its lumps and relief
    included (:func:`~spindoctor.sim.render.bodies.mesh.mesh_body_reach`).

    Parameters:
        body: The body, on the render grid.
        body_streams_seed: The scene's seed for every body's random streams.
        body_index: The body's position in the scene's body list.
        grid: The render grid.

    Returns:
        Tuple of (reach_px, body_reach_px): the reach along either axis of the drawing,
        its halo included, and of the outline alone, in render pixels.
    """
    if body.shape_model == 'polyhedral_mesh':
        reach = mesh_body_reach(
            body,
            semi_axes_px=body.semi_axes_px(),
            body_streams_seed=body_streams_seed,
            body_index=body_index,
        )
        return reach, reach
    seeds = _surface_seeds(body, body_streams_seed=body_streams_seed, body_index=body_index)
    atmosphere_spec = atmosphere_spec_from_block(body.atmosphere, grid=grid)
    reach = max(_ellipsoid_reach(body, atmosphere_spec, relief_seed=seeds.relief_seed))
    body_reach = max(_ellipsoid_reach(body, None, relief_seed=seeds.relief_seed))
    return reach, body_reach


def _crater_plane(
    canvas: BodyCanvas,
    crater_canvas: BodyCanvas,
    *,
    crater_fill: float,
    roll_deg: float,
    grid: RenderGrid,
) -> CraterPlane | None:
    """The detector grid a body's craters are laid out on, when it is not the canvas.

    A body drawn on the frame lays its craters out on the frame, and a partly drawn
    body on the plane its canvas holds the whole body in.  A body turned by a planted
    roll lays them out where the unrolled body does, on the unrolled body's frame or
    plane, which need not be its own; its plane is always given.

    Parameters:
        canvas: The body's canvas.
        crater_canvas: The canvas whose frame or plane the craters are laid out on:
            ``canvas``, or the unrolled body's canvas for a rolled body.
        crater_fill: The body's crater fill.
        roll_deg: The planted roll the body was turned by, in degrees.
        grid: The render grid the canvases are on.

    Returns:
        The crater plane in detector pixels, or None for an unrolled body drawn on the
        frame or a body without craters, whose craters are laid out on the canvas
        itself.
    """
    if crater_fill <= 0.0 or (canvas.on_frame and roll_deg == 0.0):
        return None
    # The plane of a body drawn on the frame is the frame.
    rows = crater_canvas.plane_rows
    cols = crater_canvas.plane_cols
    return CraterPlane(
        shape=(
            grid.to_detector_count(rows.stop - rows.start),
            grid.to_detector_count(cols.stop - cols.start),
        ),
        origin=(
            grid.to_detector_count(canvas.rows.start - rows.start),
            grid.to_detector_count(canvas.cols.start - cols.start),
        ),
    )


def _ellipsoid_reach(
    body: LitBody, atmosphere_spec: AtmosphereSpec | None, *, relief_seed: int
) -> tuple[float, float]:
    """How far an ellipsoid body, its relief, and its halo reach from its center.

    The outline is the ellipse the shared projection draws (see
    :func:`~spindoctor.sim.shared.ellipsoid.outline_half_extents`).  Relief can lift
    the limb by the field's largest height, and a haze layer reaches out to its outer
    edge.

    Parameters:
        body: The body, scaled to the render grid.
        atmosphere_spec: The body's haze spec on the render grid, or None.
        relief_seed: The seed of the body's relief terrain.

    Returns:
        The reach along v and along u, in render-grid pixels.
    """
    semi_a_px, semi_b_px, semi_c_px = body.semi_axes_px()
    rotation_z = math.radians(value_or(body.rotation_z, 0.0))
    sub_observer_lat = math.radians(value_or(body.sub_observer_lat_deg, 0.0))
    relief_rms = value_or(body.limb_relief_rms, 0.0)
    lift = 1.0
    if relief_rms > 0.0:
        field = synthesize_relief_field(
            relief_rms,
            value_or(body.limb_relief_corr_deg, DEFAULT_LIMB_RELIEF_CORR_DEG),
            relief_seed,
        )
        lift += max(abs(field.h_min), abs(field.h_max))
    lift *= 1.0 + ROUGHNESS_REACH_SIGMAS * body.limb_roughness()
    half_v, half_u = outline_half_extents(
        semi_a_px,
        semi_b_px=semi_b_px,
        semi_c_px=semi_c_px,
        rotation_z=rotation_z,
        sub_observer_lat=sub_observer_lat,
    )
    reach_v = lift * half_v
    reach_u = lift * half_u
    if atmosphere_spec is not None:
        halo_v, halo_u = halo_reach(
            atmosphere_spec,
            semi_a=semi_a_px,
            semi_b=semi_b_px,
            semi_c=semi_c_px,
            rotation_z=rotation_z,
            sub_observer_lat=sub_observer_lat,
            phase_angle=math.radians(body.phase_angle),
        )
        reach_v = max(reach_v, halo_v)
        reach_u = max(reach_u, halo_u)
    return reach_v, reach_u


@dataclass(frozen=True)
class _SurfaceSeeds:
    """The seeds of an ellipsoid's randomized surface detail.

    Parameters:
        crater_seed: The crater seed, or None for a body without craters.
        relief_seed: The seed of the relief terrain (0 for a body without relief).
        albedo_seed: The seed of the albedo noise field (0 for a body without an
            albedo texture).
    """

    crater_seed: int | None
    relief_seed: int
    albedo_seed: int


def _surface_seeds(body: LitBody, *, body_streams_seed: int, body_index: int) -> _SurfaceSeeds:
    """The seeds of an ellipsoid's craters, relief terrain, and albedo noise.

    All three derive from the body's identity seed
    (:func:`~spindoctor.sim.seeds.body_identity_seed`).  The craters take the identity
    seed itself; the relief and the albedo noise each take their own named stream of
    it, so they are independent of the craters and of each other, and stable when
    other randomized features are toggled.

    Parameters:
        body: The body (its name and surface keys are read).
        body_streams_seed: The scene's seed for every body's random streams.
        body_index: The body's position in the scene's body list.

    Returns:
        The body's surface seeds.
    """
    name = body.name_at(body_index)
    relief_rms = value_or(body.limb_relief_rms, 0.0)
    # Two bodies with identical geometry draw independent crater patterns and
    # occupy distinct shape-cache entries.  A body without craters never consumes
    # the seed; None keeps identical smooth bodies sharing one cached shape.
    crater_seed: int | None = None
    if value_or(body.crater_fill, 0.0) > 0.0:
        crater_seed = body_identity_seed(body_streams_seed, name, body_index)

    relief_seed = 0
    albedo_seed = 0
    if relief_rms > 0.0 or body.albedo_texture is not None:
        identity_seed = body_identity_seed(body_streams_seed, name, body_index)
        if relief_rms > 0.0:
            relief_seed = derive_effect_seed(identity_seed, 'relief')
        if body.albedo_texture is not None:
            albedo_seed = derive_effect_seed(identity_seed, 'albedo')
    return _SurfaceSeeds(crater_seed=crater_seed, relief_seed=relief_seed, albedo_seed=albedo_seed)


def _ellipsoid_spec(body: LitBody, seeds: _SurfaceSeeds, *, roll_deg: float) -> EllipsoidBodySpec:
    """The ellipsoid renderer's spec for one body: its angles in radians, its seeds set.

    Each key the body leaves out takes its declared default here.

    Parameters:
        body: The body.
        seeds: The body's surface seeds.
        roll_deg: The planted roll the body was turned by, in degrees.

    Returns:
        The ellipsoid spec, which is part of the body's shape-cache key.
    """
    semi_a_px, semi_b_px, semi_c_px = body.semi_axes_px()
    surge = body.opposition_surge
    return EllipsoidBodySpec(
        semi_a_px=semi_a_px,
        semi_b_px=semi_b_px,
        semi_c_px=semi_c_px,
        rotation_z=float(np.radians(value_or(body.rotation_z, 0.0))),
        sub_observer_lat=float(np.radians(value_or(body.sub_observer_lat_deg, 0.0))),
        illumination_angle=float(np.radians(body.illumination_angle)),
        phase_angle=float(np.radians(body.phase_angle)),
        crater_fill=value_or(body.crater_fill, 0.0),
        crater_min_radius=value_or(body.crater_min_radius, DEFAULT_CRATER_MIN_RADIUS),
        crater_max_radius=value_or(body.crater_max_radius, DEFAULT_CRATER_MAX_RADIUS),
        crater_power_law_exponent=value_or(
            body.crater_power_law_exponent, DEFAULT_CRATER_POWER_LAW_EXPONENT
        ),
        crater_relief_scale=value_or(body.crater_relief_scale, DEFAULT_CRATER_RELIEF_SCALE),
        anti_aliasing=value_or(body.anti_aliasing, DEFAULT_ANTI_ALIASING),
        crater_seed=seeds.crater_seed,
        crater_turn=float(np.radians(roll_deg)),
        limb_relief_rms=value_or(body.limb_relief_rms, 0.0),
        limb_relief_corr_deg=value_or(body.limb_relief_corr_deg, DEFAULT_LIMB_RELIEF_CORR_DEG),
        relief_seed=seeds.relief_seed,
        photometric_law=value_or(body.photometric_law, DEFAULT_PHOTOMETRIC_LAW),
        minnaert_k=value_or(body.minnaert_k, DEFAULT_MINNAERT_K),
        surge_amplitude=0.0 if surge is None else value_or(surge.amplitude, 0.0),
        surge_width_deg=(
            DEFAULT_SURGE_WIDTH_DEG
            if surge is None
            else value_or(surge.width_deg, DEFAULT_SURGE_WIDTH_DEG)
        ),
        albedo_texture=albedo_spec_from_block(body.albedo_texture, seed=seeds.albedo_seed),
        disc_texture=disc_texture_spec_from_block(body.disc_texture),
        transits=transit_specs_from_block(body.transits),
    )


class DiscMeanNotReproducibleError(Exception):
    """A body's disc mean cannot be taken as the render takes it.

    The render places the body where the mean cannot follow. Or the drawing that the mean
    needs costs more than the caller allows.
    """


def _fraction_of_pixel(center: tuple[float, float]) -> tuple[float, float]:
    """Where a drawing's center lies within a pixel of its canvas.

    Parameters:
        center: The center (v, u) in pixel corner coordinates, on a canvas whose edges lie
            on pixel boundaries.

    Returns:
        The distance of each coordinate past a pixel corner, in [0, 1).
    """
    return center[0] % 1.0, center[1] % 1.0


def ellipsoid_disc_mean(
    spec: EllipsoidBodySpec,
    *,
    grid_factor: int = 1,
    roughness_rms: float = 0.0,
    center_offset: tuple[float, float] = (0.0, 0.0),
    max_working_reach_px: float | None = None,
) -> float:
    """The mean intensity over a smooth ellipsoid's projected disc, as the renderer shades it.

    The mean is taken over the body's solid silhouette.  The night side counts as 0.  The
    body is drawn without craters, texture, or transits, and with the spec's own limb relief,
    at the size :func:`~spindoctor.sim.render.bodies.photometry.disc_mean_scale` gives, so a thin
    crescent is sampled as the render samples it.  The geometry, the light, and the law come
    from ``spec``.  The limb is sampled as the render samples it: the spec's own
    supersampling on the detector grid, and one sample per pixel on a finer render grid.  A
    body drawn at another size than its own (a supersampled body over 256 px, a body sampled
    once per pixel over 1024 px, or a small body drawn by its outline) has its limb
    supersampled fully.  The limb roughness softens the outline as
    :func:`_draw_ellipsoid` does, and the center sits where the render's drawing puts it
    within a pixel, since a crescent of a few pixels takes its light from where its samples
    fall.

    Parameters:
        spec: The body's spec, on the render grid.
        grid_factor: The factor of the render grid the body is drawn on.
        roughness_rms: The limb roughness RMS, a fraction of the radius.
        center_offset: How far the drawing's center lies past a pixel corner along v and
            u, in render pixels.
        max_working_reach_px: The farthest the sized drawing may reach, times its
            supersampling, in pixels of the grid it is shaded on.  None leaves it unlimited.

    Returns:
        The mean of the unit-albedo intensity over the projected disc, 0 when the disc is
        dark.

    Raises:
        DiscMeanNotReproducibleError: If the sized drawing reaches beyond
            ``max_working_reach_px``.
    """
    drawing_spec, drawing_factor = _disc_mean_drawing(spec, grid_factor)
    if max_working_reach_px is not None and _working_reach(drawing_spec, drawing_factor) > (
        max_working_reach_px
    ):
        raise DiscMeanNotReproducibleError('The body is drawn too large to take its mean.')
    return _smooth_disc_mean(drawing_spec, roughness_rms, center_offset, drawing_factor)


def _disc_mean_drawing(spec: EllipsoidBodySpec, grid_factor: int) -> tuple[EllipsoidBodySpec, int]:
    """The smooth, sized drawing a body's disc mean is taken over, and its grid factor.

    Parameters:
        spec: The body's spec, on the render grid.
        grid_factor: The factor of the render grid the body is drawn on.

    Returns:
        The spec to draw and the factor of the grid to draw it on.
    """
    reach = _outline_reach(spec)
    sampling = spec.anti_aliasing if grid_factor == 1 else 0.0
    thin = min(
        outline_semi_a(spec.semi_a_px, spec.semi_c_px, spec.sub_observer_lat), spec.semi_b_px
    )
    point_sampled = supersampling_scale(sampling) == 1
    scale = disc_mean_scale(
        thin,
        reach,
        point_sampled=point_sampled,
        # A frame sampled once per pixel is drawn at its own size. The pixels that the
        # drawing's samples fall on are then the render's.  A fine grid is enlarged.
        enlarge_thin=not (point_sampled and grid_factor == 1),
    )
    drawing = replace(
        spec,
        semi_a_px=spec.semi_a_px * scale,
        semi_b_px=spec.semi_b_px * scale,
        semi_c_px=spec.semi_c_px * scale,
        anti_aliasing=sampling if scale == 1.0 else max(sampling, 1.0),
        crater_fill=0.0,
        crater_seed=None,
        crater_turn=0.0,
        albedo_texture=None,
        disc_texture=None,
        transits=(),
    )
    return drawing, grid_factor if scale == 1.0 else 1


def _outline_reach(spec: EllipsoidBodySpec) -> float:
    """How far a smooth ellipsoid's projected outline reaches from its center, in pixels.

    The axis along the line of sight adds no reach. A body seen end-on takes a small
    drawing.

    Parameters:
        spec: The spec of the ellipsoid.

    Returns:
        The larger of the outline's two semi-axes.
    """
    return max(
        outline_semi_a(spec.semi_a_px, spec.semi_c_px, spec.sub_observer_lat), spec.semi_b_px
    )


def _working_reach(drawing: EllipsoidBodySpec, grid_factor: int) -> float:
    """How far a disc-mean drawing reaches on the grid it is shaded on, in pixels.

    Parameters:
        drawing: The spec of the drawing, as :func:`_disc_mean_drawing` gives it.
        grid_factor: The factor of the grid the drawing is on.

    Returns:
        The reach times the supersampling of the drawing, which is shaded once per sample.
    """
    return _outline_reach(drawing) * (
        supersampling_scale(drawing.anti_aliasing) if grid_factor == 1 else 1
    )


@lru_cache(maxsize=64)
def _smooth_disc_mean(
    spec: EllipsoidBodySpec,
    roughness_rms: float,
    center_offset: tuple[float, float],
    grid_factor: int,
) -> float:
    """The silhouette mean of one smooth, sized ellipsoid drawing (see the public function).

    Parameters:
        spec: The smooth spec, sized for the drawing.
        roughness_rms: The limb roughness RMS, a fraction of the radius.
        center_offset: How far the drawing's center lies past a pixel corner, in render
            pixels.
        grid_factor: The factor of the grid the drawing is on. It sets how many detector
            pixels the radius spans. That decides which roughness heights are drawn.

    Returns:
        The mean intensity over the silhouette.
    """
    # The canvas side is even, to keep the center's place within a pixel.  It also spans a
    # whole number of detector pixels, as a frame on the grid does.
    step = grid_factor if grid_factor % 2 == 0 else 2 * grid_factor
    # The drawing reaches past the radius by the roughness heights, as the body's own does.
    radius = _outline_reach(spec)
    lift = 1.0 + ROUGHNESS_REACH_SIGMAS * roughness_rms
    if spec.limb_relief_rms > 0.0:
        field = synthesize_relief_field(
            spec.limb_relief_rms, spec.limb_relief_corr_deg, spec.relief_seed
        )
        lift += max(abs(field.h_min), abs(field.h_max))
    side = step * math.ceil((2 * math.ceil(radius * lift) + 8) / step)
    drawing = _draw_ellipsoid(
        (side, side),
        (side / 2.0 + center_offset[0], side / 2.0 + center_offset[1]),
        None,
        spec,
        RenderGrid((math.ceil(side / grid_factor),) * 2, grid_factor),
        roughness_rms,
    )
    area = float(drawing.silhouette.sum())
    return float(drawing.intensity.sum()) / area if area > 0.0 else 0.0


def ellipsoid_body_disc_mean(
    body: LitBody,
    *,
    grid: RenderGrid,
    shift_v: float = 0.0,
    shift_u: float = 0.0,
    max_working_reach_px: float | None = None,
) -> float:
    """The mean intensity over a lit ellipsoid body's projected disc, as the render takes it.

    The body is taken as :func:`render_single_body` draws it on a frame at ``grid``, placed
    so that its drawing is the frame itself.  Its random surface detail is left out of the
    mean and its limb roughness is included.

    Parameters:
        body: The lit body as the render takes it: its lengths and center on the render
            grid, its atmosphere resolved, and its roll applied.
        grid: The render grid of the render, whose detector shape is the frame's.
        shift_v: The v component of the planted offset turned by the roll, in render
            pixels, added to the body's center as the render adds it.
        shift_u: The u component of the same shift.
        max_working_reach_px: The farthest the drawing may reach, in pixels of the grid the
            body is shaded on (the render grid, or its supersample on the detector grid).
            None leaves the reach unlimited.

    Returns:
        The mean of the unit-albedo intensity over the projected disc, 0 when it is dark.

    Raises:
        DiscMeanNotReproducibleError: If the render draws the body on a fine grid of its own
            (a small body), on a canvas that depends on where the body lies in the frame,
            at a reach beyond ``max_working_reach_px``, or with limb relief, whose terrain
            comes from a seed that the caller does not have.
    """
    if is_small_body(body):
        raise DiscMeanNotReproducibleError('A small body is drawn on a fine grid of its own.')
    if value_or(body.limb_relief_rms, 0.0) > 0.0:
        raise DiscMeanNotReproducibleError("The limb relief is drawn from the body's own seed.")
    seeds = _SurfaceSeeds(crater_seed=None, relief_seed=0, albedo_seed=0)
    reach_v, reach_u = _ellipsoid_reach(
        body,
        atmosphere_spec_from_block(body.atmosphere, grid=grid),
        relief_seed=0,
    )
    canvas = body_canvas(
        grid.shape,
        center_v=(grid.shape[0] / 2.0 if body.center_v is None else body.center_v) + shift_v,
        center_u=(grid.shape[1] / 2.0 if body.center_u is None else body.center_u) + shift_u,
        reach_v=reach_v,
        reach_u=reach_u,
        grid=grid,
    )
    if canvas.is_empty or not canvas.on_frame:
        raise DiscMeanNotReproducibleError(
            'The body is drawn on a canvas that follows its position.'
        )
    return ellipsoid_disc_mean(
        _ellipsoid_spec(body, seeds, roll_deg=0.0),
        grid_factor=grid.factor,
        roughness_rms=body.limb_roughness(),
        center_offset=_fraction_of_pixel(canvas.center),
        max_working_reach_px=max_working_reach_px,
    )


def _apply_body_atmosphere(
    ellipsoid_render: EllipsoidBodyRender,
    body: LitBody,
    atmosphere_spec: AtmosphereSpec | None,
    *,
    center: tuple[float, float],
    disc_mean: Callable[[], float] | None,
) -> tuple[NDArrayFloatType, HaloScreen | None]:
    """Add a body's haze layer to its reference-centered drawing.

    The surface is first scaled by the body's normal albedo, which the haze does not
    share.  The exponential haze layer evaluates over the reference-centered disc after
    shading.  The on-disc haze joins the opaque disc paint, and the above-limb glow
    rides along as a translucent halo screen the radiance stage composites.  A body
    that has no ``atmosphere`` block never enters the haze code and renders
    hard-limbed.

    Parameters:
        ellipsoid_render: The body drawn at the reference center on its canvas.
        body: The body (its geometry and normal albedo are read).
        atmosphere_spec: The body's haze spec on the render grid, or None for a body
            without an atmosphere.
        center: The reference center (v, u) on the canvas, where the body was drawn.
        disc_mean: A function that gives the mean of the body's smooth shading over its
            projected disc, or None for a sphere's closed-form mean.

    Returns:
        The body's opaque intensity and its halo screen, or its scaled surface
        intensity and None for a body without an atmosphere.
    """
    surface = scale_by_normal_albedo(
        ellipsoid_render.intensity,
        body,
        phase_angle=float(np.radians(body.phase_angle)),
        disc_mean=disc_mean,
    )
    if atmosphere_spec is None:
        return surface, None
    semi_a_px, semi_b_px, semi_c_px = body.semi_axes_px()
    # apply_atmosphere returns fresh arrays, so the shared render cache the
    # drawing may come from is never mutated.
    layers = apply_atmosphere(
        surface,
        atmosphere_spec,
        center_v=center[0],
        center_u=center[1],
        semi_a=semi_a_px,
        semi_b=semi_b_px,
        semi_c=semi_c_px,
        rotation_z=float(np.radians(value_or(body.rotation_z, 0.0))),
        sub_observer_lat=float(np.radians(value_or(body.sub_observer_lat_deg, 0.0))),
        illumination_angle=float(np.radians(body.illumination_angle)),
        phase_angle=float(np.radians(body.phase_angle)),
        silhouette=ellipsoid_render.silhouette,
    )
    return layers.disc, layers.halo


def _projected_half_extents(body: LitBody) -> tuple[float, float]:
    """The half-extents of an ellipsoid's silhouette along the image axes.

    The silhouette is the outline the shared projection draws, foreshortened along
    the pole by the sub-observer latitude and turned in-plane by ``rotation_z``
    (see :func:`~spindoctor.sim.shared.ellipsoid.outline_half_extents`).

    Parameters:
        body: The body.

    Returns:
        The half-extents along v and u, in render-grid pixels.
    """
    semi_a_px, semi_b_px, semi_c_px = body.semi_axes_px()
    return outline_half_extents(
        semi_a_px,
        semi_b_px=semi_b_px,
        semi_c_px=semi_c_px,
        rotation_z=float(np.radians(value_or(body.rotation_z, 0.0))),
        sub_observer_lat=float(np.radians(value_or(body.sub_observer_lat_deg, 0.0))),
    )
