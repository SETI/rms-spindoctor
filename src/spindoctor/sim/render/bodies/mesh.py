"""Image-side polyhedral-mesh body rendering.

The mesh primitives live in the shared :mod:`spindoctor.sim.shared.mesh`
module, unread by the navigator: it predicts the body as an ellipsoid.  On top
of that shared geometry this image side adds its truth-key upgrades, none of which the
navigator's prediction consumes:

- ``shading`` selects the shared rasterizer's mode for the RENDERED image
  ('flat' default, 'gouraud' per-vertex smooth shading).  The rasterizer
  capability is shared, and the key is truth-side.
- ``limb_relief_rms`` / ``limb_relief_corr_deg`` apply the same relief-field
  machinery the ellipsoid path uses, here as a per-vertex radial
  perturbation of the unit mesh (its own seeded 'relief' stream).  The
  field is sampled in body-fixed spherical coordinates -- mesh terrain is
  attached to the body and rotates with the pose -- so the commanded
  limb-slice statistics apply to whichever great circle the pose turns
  toward the observer.
- ``pose_scatter`` draws a seeded per-frame Gaussian perturbation (sigma_deg
  per Euler axis, its own 'pose_scatter' stream) added to the rendered
  pose only.  The navigator predicts the catalog pose, so the drawn
  rotation is a known-wrong rotation state; the draw is returned with the
  body info as ``pose_scatter_drawn_deg``, and the scene radiance stage
  records it in the render truth.
"""

import math
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Any

import numpy as np

from spindoctor.sim.render.bodies.photometry import (
    MAX_DISC_MEAN_WORKING_REACH_PX,
    SCALED_DISC_MEAN_ANTI_ALIASING,
    SCALED_DISC_MEAN_REACH_PX,
    scale_by_normal_albedo,
)
from spindoctor.sim.render.bodies.placement import (
    LARGE_DRAWINGS_KEPT,
    PlacedBody,
    body_canvas,
    body_info,
    composite_body,
    place_single_body,
)
from spindoctor.sim.render.bodies.planetshine import planetshine_surface
from spindoctor.sim.render.bodies.relief import ReliefField, synthesize_relief_field
from spindoctor.sim.render.bodies.supersample import budgeted_anti_aliasing
from spindoctor.sim.render.stages import RenderGrid
from spindoctor.sim.scene.fields import value_or
from spindoctor.sim.scene.truth_body import (
    DEFAULT_LIMB_RELIEF_CORR_DEG,
    DEFAULT_SHADING,
    Body,
    LitBody,
)
from spindoctor.sim.seeds import body_identity_seed, derive_effect_seed
from spindoctor.sim.shared.body_view import (
    UNBOUNDED_EXTENTS_PX,
    WHOLE_GRID_PX,
    BodyView,
)
from spindoctor.sim.shared.ellipsoid import supersampling_scale
from spindoctor.sim.shared.mesh import (
    Mesh,
    MeshBodyRender,
    MeshBodySpec,
    make_irregular_mesh,
    mesh_envelope_outline_semi_axes,
    mesh_perspective_extents_px,
    render_polyhedral_body,
)
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType

__all__ = [
    'clear_mesh_shape_caches',
    'mesh_body_outline_shortest',
    'mesh_body_perspective_extents',
    'mesh_body_perspective_reach',
    'mesh_body_reach',
    'place_mesh_body',
    'render_single_mesh_body',
]


def _perturb_mesh_radially(mesh: Mesh, field: ReliefField) -> Mesh:
    """Scale each vertex radially by ``1 + h(lat, lon)`` of the relief field.

    Coordinates are body-fixed spherical: latitude from the body's xy plane
    toward +z, longitude around +z from +x.  The perturbation moves vertices
    along their radius only, so the mesh stays star-shaped and the face
    winding stays outward for the relief amplitudes the schema admits.

    Parameters:
        mesh: The unit-radius base mesh.
        field: The relief-field realization (fractional heights).

    Returns:
        A new perturbed :class:`Mesh` sharing the face array.
    """
    vertices = mesh.vertices
    radius = np.linalg.norm(vertices, axis=1)
    safe_radius = np.maximum(radius, 1e-12)
    lat = np.arcsin(np.clip(vertices[:, 2] / safe_radius, -1.0, 1.0))
    lon = np.mod(np.arctan2(vertices[:, 1], vertices[:, 0]), 2.0 * np.pi)
    scale = 1.0 + field.sample(lat, lon)
    return Mesh(vertices=vertices * scale[:, np.newaxis], faces=mesh.faces)


@lru_cache(maxsize=30)
def _body_mesh(
    spec: MeshBodySpec, *, relief_rms: float, relief_corr_deg: float, relief_seed: int
) -> Mesh:
    """Cache a mesh body's unit mesh, its relief applied.

    Parameters:
        spec: The mesh shape.
        relief_rms: The limb relief RMS (0 for none).
        relief_corr_deg: The relief correlation length, degrees of arc.
        relief_seed: The seed of the relief terrain.

    Returns:
        The unit-radius mesh, shared by every caller and only read.
    """
    mesh = make_irregular_mesh(
        n_lat=spec.n_lat,
        n_lon=spec.n_lon,
        lumpiness=spec.lumpiness,
        seed=spec.seed,
        detail_octaves=spec.detail_octaves,
    )
    if relief_rms > 0.0:
        field = synthesize_relief_field(relief_rms, relief_corr_deg, relief_seed)
        if field.h_max > field.h_min:
            mesh = _perturb_mesh_radially(mesh, field)
    return mesh


def _render_mesh_shape(
    shape: tuple[int, int],
    center: tuple[float, float],
    semi_a_px: float,
    *,
    semi_b_px: float,
    semi_c_px: float,
    spec: MeshBodySpec,
    illumination_angle: float,
    phase_angle: float,
    anti_aliasing: float,
    shading: str,
    relief_rms: float,
    relief_corr_deg: float,
    relief_seed: int,
    view: BodyView | None = None,
) -> MeshBodyRender:
    """Draw an irregular mesh body shape and its coverage at the reference center.

    The truth-side upgrades (shading mode, relief field) are part of the cache key
    of ``_render_mesh_shape_cached``; at their defaults ('flat', relief off) the
    intensity is exactly the shared ``render_mesh_body_image`` result.
    """
    return render_polyhedral_body(
        size=shape,
        center=center,
        mesh=_body_mesh(
            spec, relief_rms=relief_rms, relief_corr_deg=relief_corr_deg, relief_seed=relief_seed
        ),
        semi_axes_px=(semi_a_px, semi_b_px, semi_c_px),
        pose_euler_deg=spec.pose_euler_deg,
        illumination_angle=illumination_angle,
        phase_angle=phase_angle,
        anti_aliasing=anti_aliasing,
        shading=shading,
        view=view,
    )


# Bodies drawn on the frame share one cache.  A large canvas, which changes whenever its
# body moves, or a small body's box, keeps few drawings (see LARGE_DRAWINGS_KEPT).
_render_mesh_shape_cached = lru_cache(maxsize=30)(_render_mesh_shape)
_render_large_mesh_cached = lru_cache(maxsize=LARGE_DRAWINGS_KEPT)(_render_mesh_shape)


def clear_mesh_shape_caches() -> None:
    """Drop the cached mesh body shapes and meshes (test/tooling helper)."""
    _render_mesh_shape_cached.cache_clear()
    _render_large_mesh_cached.cache_clear()
    _mesh_disc_mean.cache_clear()
    _body_mesh.cache_clear()


def render_single_mesh_body(
    img: NDArrayFloatType,
    body: LitBody,
    *,
    center_v: float,
    center_u: float,
    semi_a_px: float,
    semi_b_px: float,
    semi_c_px: float,
    illumination_angle: float,
    phase_angle: float,
    anti_aliasing: float,
    body_streams_seed: int,
    grid: RenderGrid,
    body_index: int = 0,
    margin: int = 0,
    view: BodyView | None = None,
) -> tuple[NDArrayBoolType, dict[str, Any]]:
    """Render one polyhedral-mesh body into the image in place.

    The body is drawn at the reference center on its canvas through the shape cache
    and translated into place (see :mod:`spindoctor.sim.render.bodies.placement`).

    Parameters:
        img: Image array to modify in-place.
        body: The body, parsed by :func:`~spindoctor.sim.scene.validate.parse_body`.
            Its name, its mesh shape and pose, and the truth fields ``shading``,
            ``limb_relief_*``, and ``pose_scatter``, are read here.  The upper-cased
            name, or the name ``body_index`` gives an unnamed body, keys the inventory
            and the body's identity seed.
        center_v: Body center V in the image (offset already applied).
        center_u: Body center U in the image (offset already applied).
        semi_a_px: Semi-axis a of the ellipsoidal envelope in pixels.
        semi_b_px: Semi-axis b of the ellipsoidal envelope in pixels.
        semi_c_px: Semi-axis c of the ellipsoidal envelope in pixels.
        illumination_angle: Image-plane light azimuth in radians.
        phase_angle: Phase angle in radians.
        anti_aliasing: Limb supersampling control.
        body_streams_seed: The scene's seed for every body's random streams; this
            body's relief and pose-scatter streams derive from it, mixed with the
            body's index and name.
        grid: The render grid the image is on, to whose detector pixel boundaries
            the canvas edges are aligned.
        body_index: Stable index of this body in the scene's body list.
        margin: How many pixels the image extends past the frame on each side.
        view: The pinhole camera that sees the body, in render-grid pixels, or None.

    Returns:
        Tuple of (body_mask, body_info_dict) matching the ellipsoid path.
        When a pose scatter is drawn, the info also carries the drawn
        per-axis angles in degrees as ``pose_scatter_drawn_deg``.
    """
    placed = place_mesh_body(
        (img.shape[0], img.shape[1]),
        body,
        center_v=center_v,
        center_u=center_u,
        semi_a_px=semi_a_px,
        semi_b_px=semi_b_px,
        semi_c_px=semi_c_px,
        illumination_angle=illumination_angle,
        phase_angle=phase_angle,
        anti_aliasing=anti_aliasing,
        body_streams_seed=body_streams_seed,
        grid=grid,
        body_index=body_index,
        margin=margin,
        box_drawing=False,
        view=view,
    )
    # A mesh body's pose is an arbitrary 3D rotation.  The orthographic inventory takes the
    # bounding sphere of the ellipsoidal envelope for both image axes.  A perspective view
    # gives the extents of the projected vertices.
    mesh_half_extent = max(semi_a_px, semi_b_px, semi_c_px)
    mask = composite_body(img, placed)
    return mask, body_info(
        placed,
        body_name=body.name_at(body_index).upper(),
        center_v=center_v,
        center_u=center_u,
        half_extent_v=mesh_half_extent,
        half_extent_u=mesh_half_extent,
        range_km=body.range_km,
        extents=(
            None
            if view is None
            else mesh_body_perspective_extents(
                body,
                semi_axes_px=(semi_a_px, semi_b_px, semi_c_px),
                view=view,
                body_streams_seed=body_streams_seed,
                body_index=body_index,
            )
        ),
    )


def place_mesh_body(
    image_shape: tuple[int, int],
    body: LitBody,
    *,
    center_v: float,
    center_u: float,
    semi_a_px: float,
    semi_b_px: float,
    semi_c_px: float,
    illumination_angle: float,
    phase_angle: float,
    anti_aliasing: float,
    body_streams_seed: int,
    grid: RenderGrid,
    body_index: int,
    margin: int,
    box_drawing: bool,
    view: BodyView | None = None,
) -> PlacedBody:
    """Place one polyhedral-mesh body on the image.

    Parameters:
        image_shape: The rows and columns of the image, the frame and its margin.
        body: The body, as :func:`render_single_mesh_body` takes it.
        center_v: Body center V in the image (offset already applied).
        center_u: Body center U in the image (offset already applied).
        semi_a_px: Semi-axis a of the ellipsoidal envelope in pixels.
        semi_b_px: Semi-axis b of the ellipsoidal envelope in pixels.
        semi_c_px: Semi-axis c of the ellipsoidal envelope in pixels.
        illumination_angle: Image-plane light azimuth in radians.
        phase_angle: Phase angle in radians.
        anti_aliasing: Limb supersampling control.
        body_streams_seed: The scene's seed for every body's random streams.
        grid: The render grid the image is on.
        body_index: Stable index of this body in the scene's body list.
        margin: How many pixels the image extends past the frame on each side.
        box_drawing: True when the image is a supersampled small body's box, whose
            drawing can hold millions of pixels, so it is kept with the large canvases
            and not with the shapes drawn on a frame.
        view: The pinhole camera that sees the body, in the image's pixels, or None.

    Returns:
        The body on the image.  When a pose scatter is drawn, its extra info carries the
        drawn per-axis angles in degrees as ``pose_scatter_drawn_deg``.
    """
    size_v = image_shape[0] - 2 * margin
    size_u = image_shape[1] - 2 * margin
    relief_rms = value_or(body.limb_relief_rms, 0.0)
    relief_corr_deg = value_or(body.limb_relief_corr_deg, DEFAULT_LIMB_RELIEF_CORR_DEG)
    streams = _draw_mesh_streams(body, body_streams_seed=body_streams_seed, body_index=body_index)
    extra_info = {} if streams.drawn_deg is None else {'pose_scatter_drawn_deg': streams.drawn_deg}
    semi_axes_px = (semi_a_px, semi_b_px, semi_c_px)
    # A perspective view reaches as far as the farthest projected vertex.  The fine-grid budget
    # of a small body counts it that way.  The bounding sphere's image reaches farther.
    reach = (
        _mesh_reach(
            streams,
            semi_axes_px=semi_axes_px,
            relief_rms=relief_rms,
            relief_corr_deg=relief_corr_deg,
        )
        if view is None
        else mesh_body_perspective_reach(
            body,
            semi_axes_px=semi_axes_px,
            view=view,
            body_streams_seed=body_streams_seed,
            body_index=body_index,
        )
    )
    canvas = body_canvas(
        (size_v, size_u),
        center_v=center_v,
        center_u=center_u,
        reach_v=reach,
        reach_u=reach,
        grid=grid,
        frame_margin=margin,
    )
    if canvas.is_empty:
        return PlacedBody.unseen(extra_info=extra_info)
    if box_drawing:
        # A fine box's drawing counts the rasterizer's own supersampling in its budget.
        anti_aliasing = budgeted_anti_aliasing(anti_aliasing, canvas.shape)
    draw = (
        _render_mesh_shape_cached
        if canvas.on_frame and not box_drawing
        else _render_large_mesh_cached
    )

    def lit_by(light_illumination: float, light_phase: float) -> MeshBodyRender:
        """The mesh drawn at unit albedo in a point light at these angles, in radians."""
        return draw(
            canvas.shape,
            canvas.center,
            semi_a_px,
            semi_b_px=semi_b_px,
            semi_c_px=semi_c_px,
            spec=streams.mesh,
            illumination_angle=light_illumination,
            phase_angle=light_phase,
            anti_aliasing=anti_aliasing,
            shading=value_or(body.shading, DEFAULT_SHADING),
            relief_rms=relief_rms,
            relief_corr_deg=relief_corr_deg,
            relief_seed=streams.relief_seed,
            view=view,
        )

    body_render = lit_by(illumination_angle, phase_angle)
    surface = scale_by_normal_albedo(
        body_render.intensity,
        body,
        phase_angle=phase_angle,
        law='lambert',
        disc_mean=lambda: _mesh_disc_mean(
            streams.mesh,
            reach=reach,
            semi_axes_px=(semi_a_px, semi_b_px, semi_c_px),
            illumination_angle=illumination_angle,
            phase_angle=phase_angle,
            anti_aliasing=anti_aliasing,
            shading=value_or(body.shading, DEFAULT_SHADING),
            relief_rms=relief_rms,
            relief_corr_deg=relief_corr_deg,
            relief_seed=streams.relief_seed,
            center_offset=(canvas.center[0] % 1.0, canvas.center[1] % 1.0),
        ),
    )
    if body.planetshine is not None:
        # The mesh shader takes a point source: the planet's light comes from its center.
        light = body.planetshine.light
        surface = surface + planetshine_surface(
            lit_by(
                math.radians(light.illumination_angle), math.radians(light.phase_angle)
            ).intensity,
            body,
            law='lambert',
            point_source=True,
        )
    placed = place_single_body(
        image_shape,
        surface,
        body_render.coverage,
        center_v=center_v,
        center_u=center_u,
        canvas=canvas,
    )
    return replace(placed, extra_info=extra_info)


@lru_cache(maxsize=30)
def _mesh_disc_mean(
    spec: MeshBodySpec,
    *,
    reach: float,
    semi_axes_px: tuple[float, float, float],
    illumination_angle: float,
    phase_angle: float,
    anti_aliasing: float,
    shading: str,
    relief_rms: float,
    relief_corr_deg: float,
    relief_seed: int,
    center_offset: tuple[float, float],
) -> float:
    """The mean intensity over a mesh body's whole projected disc, 0 for an empty disc.

    The body is drawn complete on a canvas of its own, with the render's sampling, as a
    distant observer sees it. The mean does not depend on how the frame crops the body, on
    where the body sits, or on the camera's range.

    Parameters:
        spec: The mesh shape and pose.
        reach: The farthest the body's drawing extends from its center, in pixels.
        semi_axes_px: The envelope's semi-axes ``(a, b, c)`` in pixels.
        illumination_angle: Image-plane light azimuth in radians.
        phase_angle: Phase angle in radians.
        anti_aliasing: Limb supersampling control, as the render draws the body.
        shading: ``'flat'`` or ``'gouraud'``.
        relief_rms: The limb relief RMS (0 for none).
        relief_corr_deg: The relief correlation length, degrees of arc.
        relief_seed: The seed of the relief terrain.
        center_offset: How far the render's drawing center lies past a pixel corner along v
            and u, which the drawing here keeps so its samples fall where the render's do.

    Returns:
        The mean of the unit-albedo intensity over the body's coverage.
    """
    scale = 1.0
    if reach * supersampling_scale(anti_aliasing) > MAX_DISC_MEAN_WORKING_REACH_PX:
        # A resolved body has the same mean at any size. A large one is drawn smaller.
        scale = SCALED_DISC_MEAN_REACH_PX / reach
        anti_aliasing = SCALED_DISC_MEAN_ANTI_ALIASING
    side = 2 * math.ceil(reach * scale) + 8
    drawing = _render_mesh_shape(
        (side, side),
        (side / 2.0 + center_offset[0], side / 2.0 + center_offset[1]),
        semi_axes_px[0] * scale,
        semi_b_px=semi_axes_px[1] * scale,
        semi_c_px=semi_axes_px[2] * scale,
        spec=spec,
        illumination_angle=illumination_angle,
        phase_angle=phase_angle,
        anti_aliasing=anti_aliasing,
        shading=shading,
        relief_rms=relief_rms,
        relief_corr_deg=relief_corr_deg,
        relief_seed=relief_seed,
    )
    area = float(drawing.coverage.sum())
    return float(drawing.intensity.sum()) / area if area > 0.0 else 0.0


@dataclass(frozen=True)
class _MeshStreams:
    """What a mesh body's random streams draw.

    Parameters:
        mesh: The mesh shape and the pose it is rendered at, the drawn pose scatter
            added.
        relief_seed: The seed of the relief terrain (0 for a body without relief).
        drawn_deg: The drawn pose scatter per Euler axis in degrees, or None when
            the body has no pose scatter.
    """

    mesh: MeshBodySpec
    relief_seed: int
    drawn_deg: list[float] | None


def mesh_body_reach(
    body: Body,
    *,
    semi_axes_px: tuple[float, float, float],
    body_streams_seed: int,
    body_index: int,
) -> float:
    """How far a mesh body's drawing reaches from its center, whatever its pose.

    The reach is that of the farthest vertex of the body's mesh, its lumps and relief
    included, as :func:`render_single_mesh_body` sizes its canvas.

    Parameters:
        body: The body.
        semi_axes_px: The semi-axes a, b, and c of the body's ellipsoidal envelope, in
            render pixels.
        body_streams_seed: The scene's seed for every body's random streams.
        body_index: Stable index of this body in the scene's body list.

    Returns:
        The reach, in render pixels.
    """
    return _mesh_reach(
        _draw_mesh_streams(body, body_streams_seed=body_streams_seed, body_index=body_index),
        semi_axes_px=semi_axes_px,
        relief_rms=value_or(body.limb_relief_rms, 0.0),
        relief_corr_deg=value_or(body.limb_relief_corr_deg, DEFAULT_LIMB_RELIEF_CORR_DEG),
    )


def mesh_body_perspective_extents(
    body: Body,
    *,
    semi_axes_px: tuple[float, float, float],
    view: BodyView,
    body_streams_seed: int,
    body_index: int,
) -> tuple[float, float, float, float]:
    """The rows and columns a mesh body's drawing spans in the perspective view.

    The extents are those of the vertices that :func:`render_single_mesh_body` draws: the
    mesh at its drawn pose scatter, with its relief applied.

    Parameters:
        body: The body.
        semi_axes_px: The semi-axes a, b, and c of the body's ellipsoidal envelope, in
            render pixels.
        view: The camera, in render pixels.
        body_streams_seed: The scene's seed for every body's random streams.
        body_index: Stable index of this body in the scene's body list.

    Returns:
        The ``(v_min, v_max, u_min, u_max)`` offsets from the body's center.  A vertex at or
        behind the camera's near plane leaves the image unbounded.  The offsets are
        :data:`~spindoctor.sim.shared.body_view.UNBOUNDED_EXTENTS_PX`.
    """
    streams = _draw_mesh_streams(body, body_streams_seed=body_streams_seed, body_index=body_index)
    mesh = _body_mesh(
        streams.mesh,
        relief_rms=value_or(body.limb_relief_rms, 0.0),
        relief_corr_deg=value_or(body.limb_relief_corr_deg, DEFAULT_LIMB_RELIEF_CORR_DEG),
        relief_seed=streams.relief_seed,
    )
    extents = mesh_perspective_extents_px(semi_axes_px, streams.mesh, view, mesh)
    return UNBOUNDED_EXTENTS_PX if extents is None else extents


def mesh_body_perspective_reach(
    body: Body,
    *,
    semi_axes_px: tuple[float, float, float],
    view: BodyView,
    body_streams_seed: int,
    body_index: int,
) -> float:
    """How far a mesh body's drawing reaches from its center's image in the perspective view.

    The reach is that of the farthest projected vertex that :func:`render_single_mesh_body`
    draws.  It is tighter than the reach of the bounding sphere that holds the mesh.

    Parameters:
        body: The body.
        semi_axes_px: The semi-axes a, b, and c of the body's ellipsoidal envelope, in
            render pixels.
        view: The camera, in render pixels.
        body_streams_seed: The scene's seed for every body's random streams.
        body_index: Stable index of this body in the scene's body list.

    Returns:
        The reach, in render pixels, or :data:`~spindoctor.sim.shared.body_view.WHOLE_GRID_PX`
        when a vertex is at or behind the camera's near plane.
    """
    extents = mesh_body_perspective_extents(
        body,
        semi_axes_px=semi_axes_px,
        view=view,
        body_streams_seed=body_streams_seed,
        body_index=body_index,
    )
    return min(max(abs(edge) for edge in extents) + 1.0, WHOLE_GRID_PX)


def mesh_body_outline_shortest(
    body: Body,
    *,
    semi_axes_px: tuple[float, float, float],
    body_streams_seed: int,
    body_index: int,
) -> float:
    """The shortest semi-axis of the outline a mesh body casts on the image.

    The outline is that of the body's ellipsoidal envelope at the pose the body is drawn
    at, the drawn pose scatter included, so a body whose short axis points along the line
    of sight is as wide as its other two axes.

    Parameters:
        body: The body.
        semi_axes_px: The semi-axes a, b, and c of the body's ellipsoidal envelope, in
            render pixels.
        body_streams_seed: The scene's seed for every body's random streams.
        body_index: Stable index of this body in the scene's body list.

    Returns:
        The shortest semi-axis of the outline, in render pixels.
    """
    streams = _draw_mesh_streams(body, body_streams_seed=body_streams_seed, body_index=body_index)
    return mesh_envelope_outline_semi_axes(semi_axes_px, streams.mesh)[1]


def _mesh_reach(
    streams: _MeshStreams,
    *,
    semi_axes_px: tuple[float, float, float],
    relief_rms: float,
    relief_corr_deg: float,
) -> float:
    """The distance of a mesh body's farthest vertex from its center.

    The farthest vertex bounds the drawing along every image axis, whatever the pose,
    since a rotation keeps each vertex's distance from the center.

    Parameters:
        streams: The body's drawn streams, which give its mesh spec and relief seed.
        semi_axes_px: The semi-axes a, b, and c of the ellipsoidal envelope, in pixels.
        relief_rms: The relief's rms height.
        relief_corr_deg: The relief's correlation length, in degrees.

    Returns:
        The distance, in pixels.
    """
    mesh = _body_mesh(
        streams.mesh,
        relief_rms=relief_rms,
        relief_corr_deg=relief_corr_deg,
        relief_seed=streams.relief_seed,
    )
    semi_a_px, semi_b_px, semi_c_px = semi_axes_px
    return float(
        np.max(np.linalg.norm(mesh.vertices * np.array([semi_b_px, semi_a_px, semi_c_px]), axis=1))
    )


def _draw_mesh_streams(body: Body, *, body_streams_seed: int, body_index: int) -> _MeshStreams:
    """Seed a mesh body's relief terrain and draw its pose scatter.

    The relief terrain and the pose scatter each draw from their own named stream
    of the body's identity seed, as the ellipsoid path's streams do, so they are
    independent of each other.  The drawn scatter travels to the render truth
    through the returned body info.

    Parameters:
        body: The body (its name, mesh, relief, and pose scatter are read).
        body_streams_seed: The scene's seed for every body's random streams.
        body_index: The body's position in the scene's body list.

    Returns:
        The mesh spec to render, with the drawn pose scatter added to its pose, the
        relief seed, and the drawn pose scatter.
    """
    mesh = body.mesh_spec()
    relief_rms = value_or(body.limb_relief_rms, 0.0)
    scatter = body.pose_scatter
    sigma_deg = 0.0 if scatter is None else value_or(scatter.sigma_deg, 0.0)
    if relief_rms <= 0.0 and sigma_deg <= 0.0:
        return _MeshStreams(mesh=mesh, relief_seed=0, drawn_deg=None)
    identity_seed = body_identity_seed(body_streams_seed, body.name_at(body_index), body_index)
    relief_seed = 0
    if relief_rms > 0.0:
        relief_seed = derive_effect_seed(identity_seed, 'relief')
    drawn_deg: list[float] | None = None
    if sigma_deg > 0.0:
        rng = np.random.default_rng(derive_effect_seed(identity_seed, 'pose_scatter'))
        drawn = rng.normal(0.0, sigma_deg, size=3)
        drawn_deg = [float(d) for d in drawn]
        mesh = replace(
            mesh,
            pose_euler_deg=(
                mesh.pose_euler_deg[0] + float(drawn[0]),
                mesh.pose_euler_deg[1] + float(drawn[1]),
                mesh.pose_euler_deg[2] + float(drawn[2]),
            ),
        )
    return _MeshStreams(mesh=mesh, relief_seed=relief_seed, drawn_deg=drawn_deg)
