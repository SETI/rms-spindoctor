"""The pinhole view of a body: its limb, its surface, its decision, and its mesh.

The sphere's limb and surface are checked against a ray cast written out here in camera
coordinates, without the module's own axes.  The decision between the two views
is checked against the exact gap between them over a grid of radii, focal lengths, and
angles off the optical axis.
"""

import math
import tracemalloc
import warnings
from typing import Any

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from spindoctor.sim.shared.body_view import (
    PERSPECTIVE_SAFETY_FACTOR,
    WHOLE_GRID_PX,
    BodyView,
    minor_semi_axis_px,
    perspective_cutoff_px,
    perspective_extents_of_ellipsoid_px,
    perspective_gap_bound_px,
    perspective_reach_of_ellipsoid_px,
    perspective_reach_px,
    uses_perspective,
    view_axis_depth,
    view_project,
    view_sight,
    view_sight_points,
)
from spindoctor.sim.shared.ellipsoid import (
    EllipsoidGeometry,
    EllipsoidProjection,
    project_ellipsoid,
)
from spindoctor.sim.shared.mesh import (
    MeshBodySpec,
    _rasterize_faces,
    _rotation_matrix,
    make_irregular_mesh,
    mesh_perspective_extents_px,
    mesh_perspective_reach_px,
    render_polyhedral_body,
)

_SIZE = 160
_CENTER = (_SIZE / 2.0, _SIZE / 2.0)


def _sphere(radius: float, view: BodyView | None, *, size: int = _SIZE) -> EllipsoidProjection:
    """Project a sphere of ``radius`` at the middle of a ``size`` square grid."""
    return project_ellipsoid(
        (size, size),
        (size / 2.0, size / 2.0),
        radius,
        semi_b_px=radius,
        semi_c_px=radius,
        view=view,
    )


def _camera_ray_cast(
    radius: float, view: BodyView, v_px: np.ndarray, u_px: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cast each pixel's ray at a sphere in camera coordinates ``(u, v, k)``.

    Returns:
        Whether each ray hits, the hit point's distance from the center, and its height
        toward the camera above the plane through the center perpendicular to the line of
        sight to the center.
    """
    focal = view.focal
    toward_center = np.array([view.axis_du / focal, view.axis_dv / focal, 1.0])
    toward_center /= np.linalg.norm(toward_center)
    center = focal * toward_center
    # A pixel's coordinates are measured from the body's center in the image.
    rays = np.stack(
        [
            (view.axis_du + u_px) / focal,
            (view.axis_dv + v_px) / focal,
            np.ones_like(u_px),
        ],
        axis=-1,
    )
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    along = rays @ center
    miss_sq = center @ center - along**2
    hit = miss_sq <= radius**2
    depth = along - np.sqrt(np.maximum(radius**2 - miss_sq, 0.0))
    point = rays * depth[..., None]
    offset = point - center
    height = -(offset @ toward_center)
    return hit, np.linalg.norm(offset, axis=-1), height


def test_a_sphere_off_axis_has_the_exact_perspective_limb() -> None:
    """Each pixel is on the sphere exactly where its ray, cast from the camera, meets it."""
    view = BodyView(focal=900.0, axis_dv=150.0, axis_du=-310.0)
    projection = _sphere(40.0, view)
    v_px = projection.v_coords
    u_px = projection.u_coords
    hit, _, _ = _camera_ray_cast(40.0, view, v_px, u_px)
    inside = projection.ellipse_dist_sq < 1.0
    assert int(np.sum(inside != hit)) == 0


def test_a_sphere_whose_cone_crosses_the_horizon_has_no_image_behind_the_camera() -> None:
    """A radius-7 sphere 10 px from the camera, 20 px off the axis, covers only forward rays.

    The cone of sight about the sphere reaches past 90 degrees off the optical axis.  The
    line of sight of a pixel on the far side of the image meets the sphere behind the
    camera, which no pixel sees.
    """
    size = 128
    view = BodyView(10.0, 20.0, 0.0)
    projection = project_ellipsoid(
        (size, size), (84.5, 64.5), 7.0, semi_b_px=7.0, semi_c_px=7.0, view=view
    )
    # A ray (u, v, 1) from the camera points toward the center (0, 20, 10) when their dot
    # product is positive.
    ahead = (view.axis_dv + projection.v_coords) * 20.0 + 10.0 * 10.0 > 0.0
    inside = projection.ellipse_dist_sq < 1.0
    assert not np.any(inside & ~ahead)
    assert np.any(inside)


def test_a_sphere_off_axis_has_the_exact_surface_height() -> None:
    """The height of the surface point above the center's plane is the ray cast's."""
    view = BodyView(focal=900.0, axis_dv=150.0, axis_du=-310.0)
    projection = _sphere(40.0, view)
    hit, _, height = _camera_ray_cast(
        40.0,
        view,
        projection.v_coords,
        projection.u_coords,
    )
    unit = projection.surface_unit_coords()
    assert float(np.max(np.abs((unit[2] * 40.0 - height)[hit]))) < 1e-6


def _tilted_ray_cast(
    semi: tuple[float, float, float],
    view: BodyView,
    rotation_z: float,
    latitude: float,
    v_px: np.ndarray,
    u_px: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Cast each pixel's ray at a tilted, rotated ellipsoid, in camera coordinates ``(u, v, k)``.

    The body's axes are built here from the line of sight to its center, the in-plane
    rotation, and the sub-observer latitude.

    Returns:
        Whether each ray hits, and the first hit point in the body frame divided by the
        semi-axes.
    """
    focal = view.focal
    sight = np.array([view.axis_du, view.axis_dv, focal])
    sight /= np.linalg.norm(sight)
    # The in-plane rotation's image axes, carried by the shortest turn from the optical axis
    # onto the line of sight.
    axis = np.cross([0.0, 0.0, 1.0], sight)
    turn = Rotation.from_rotvec(axis / np.linalg.norm(axis) * math.acos(sight[2])).as_matrix()
    first = turn @ np.array([-math.sin(rotation_z), math.cos(rotation_z), 0.0])
    second = np.cross(first, sight)
    third = -sight
    pole = math.cos(latitude) * first + math.sin(latitude) * third
    across = second
    depth = -math.sin(latitude) * first + math.cos(latitude) * third
    frame = np.stack([pole, across, depth])  # Rows are the body's axes in camera coordinates.
    scale = np.array(semi)
    center = focal * sight
    rays = np.stack(
        [(view.axis_du + u_px) / focal, (view.axis_dv + v_px) / focal, np.ones_like(u_px)],
        axis=-1,
    )
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    direction = (rays @ frame.T) / scale
    origin = (-center @ frame.T) / scale
    quad_a = np.sum(direction**2, axis=-1)
    quad_b = direction @ origin
    discriminant = quad_b**2 - quad_a * (origin @ origin - 1.0)
    hit = discriminant >= 0.0
    nearer = (-quad_b - np.sqrt(np.maximum(discriminant, 0.0))) / quad_a
    return hit, origin + nearer[..., None] * direction


def test_a_tilted_rotated_oblate_spheroid_off_axis_has_the_exact_perspective_surface() -> None:
    """The limb and the surface point match a ray cast at a rotated, tipped spheroid."""
    view = BodyView(focal=700.0, axis_dv=-120.0, axis_du=210.0)
    semi = (50.0, 50.0, 38.0)
    rotation_z = 0.6
    latitude = 0.5
    projection = project_ellipsoid(
        (_SIZE, _SIZE),
        _CENTER,
        semi[0],
        semi_b_px=semi[1],
        semi_c_px=semi[2],
        rotation_z=rotation_z,
        sub_observer_lat=latitude,
        view=view,
    )
    hit, cast_point = _tilted_ray_cast(
        semi, view, rotation_z, latitude, projection.v_coords, projection.u_coords
    )
    inside = projection.ellipse_dist_sq < 1.0
    unit = np.stack(projection.surface_unit_coords(), axis=-1)
    assert int(np.sum(inside != hit)) == 0
    assert float(np.max(np.abs(unit - cast_point)[hit])) < 1e-6


def test_the_limb_distance_rises_through_one_at_the_perspective_limb() -> None:
    """A sphere of half the focal length has a surface distance of 0.75 where it ends.

    The surface point on the limb lies at 0.75 of the squared radius.  The squared
    distance of the surface therefore stops short of 1 where the silhouette ends.  The
    limb distance is that of the line's closest approach.  It is 1 there.
    """
    projection = _sphere(40.0, BodyView(focal=80.0))
    inside = projection.ellipse_dist_sq < 1.0
    assert float(np.max(projection.ellipse_dist_sq[inside])) == pytest.approx(0.75, abs=0.02)
    assert float(np.max(projection.limb_distance_sq[inside])) == pytest.approx(1.0, abs=0.02)
    assert bool(np.all(projection.limb_distance_sq[~inside] >= 1.0))


def test_a_view_less_projection_takes_its_limb_distance_from_its_ellipse_distance() -> None:
    """The orthographic view has one distance.  The limb reads it."""
    projection = _sphere(40.0, None)
    assert projection.limb_distance_sq is projection.ellipse_dist_sq


def test_a_very_distant_camera_draws_the_orthographic_surface() -> None:
    """The focal length going to infinity gives the orthographic drawing."""
    far = _sphere(40.0, BodyView(focal=1e10, axis_dv=30.0, axis_du=20.0))
    plain = _sphere(40.0, None)
    assert float(np.max(np.abs(far.ellipse_dist_sq - plain.ellipse_dist_sq))) < 1e-6


def test_a_near_camera_draws_a_larger_outline() -> None:
    """A camera that stands close to a sphere sees a smaller cap that spans a larger angle."""
    near = _sphere(40.0, BodyView(focal=120.0))
    plain = _sphere(40.0, None)
    assert int(np.sum(near.ellipse_dist_sq < 1.0)) > int(np.sum(plain.ellipse_dist_sq < 1.0))


def test_the_view_is_refused_without_a_positive_focal_length() -> None:
    """A camera at zero distance does not exist."""
    with pytest.raises(ValueError, match='positive and finite'):
        BodyView(focal=0.0)


def test_a_scaled_view_scales_its_focal_length_and_offsets() -> None:
    """The view on a finer grid has every length multiplied."""
    scaled = BodyView(100.0, 3.0, -4.0).scaled(4.0)
    assert (scaled.focal, scaled.axis_dv, scaled.axis_du) == (400.0, 12.0, -16.0)


def test_the_cutoff_is_half_a_fine_pixel() -> None:
    """The gap under which the views agree is half the supersampled pixel."""
    assert perspective_cutoff_px(4) == pytest.approx(0.125)


def _projected_reach_px(radius: float, view: BodyView) -> float:
    """The farthest image of a sphere's surface from the image of its center."""
    theta = np.linspace(0.0, np.pi, 721)
    phi = np.linspace(0.0, 2.0 * np.pi, 721)
    grid_t, grid_p = np.meshgrid(theta, phi)
    dv, du = view_project(
        view,
        radius * np.sin(grid_t) * np.cos(grid_p),
        radius * np.sin(grid_t) * np.sin(grid_p),
        radius * np.cos(grid_t),
    )
    return float(np.max(np.hypot(dv, du)))


def test_the_reach_of_a_body_near_the_camera_is_the_projected_sphere() -> None:
    """A sphere of radius 950 at focal length 1000 projects to f * R / sqrt(f**2 - R**2)."""
    reach = perspective_reach_px(950.0, BodyView(1000.0))
    assert reach == pytest.approx(1000.0 * 950.0 / math.sqrt(1000.0**2 - 950.0**2), rel=1e-12)


def test_the_reach_holds_every_projected_point_of_an_off_axis_sphere() -> None:
    """The reach of a sphere 300 px off the axis is at least its farthest projected point."""
    view = BodyView(1000.0, 300.0, 200.0)
    assert perspective_reach_px(300.0, view) >= _projected_reach_px(300.0, view)


def test_the_reach_is_tight_for_an_off_axis_sphere() -> None:
    """The reach exceeds the farthest sampled projected point by under a tenth of a percent."""
    view = BodyView(1000.0, 300.0, 200.0)
    assert perspective_reach_px(300.0, view) == pytest.approx(
        _projected_reach_px(300.0, view), rel=1e-3
    )


def test_the_reach_of_a_body_containing_the_camera_is_the_whole_grid() -> None:
    """The image of a bounding sphere that reaches the camera is unbounded."""
    assert perspective_reach_px(1000.0, BodyView(1000.0)) == WHOLE_GRID_PX


def test_the_reach_of_a_cone_past_the_horizon_is_the_whole_grid() -> None:
    """The image of a cone of sight that reaches 90 degrees off the axis is unbounded."""
    assert perspective_reach_px(500.0, BodyView(1000.0, 2000.0, 0.0)) == WHOLE_GRID_PX


def _projected_ellipsoid_reach_px(semi: tuple[float, float, float], view: BodyView) -> float:
    """The farthest image of an unrotated ellipsoid's surface from its center's image."""
    theta = np.linspace(0.0, np.pi, 721)
    phi = np.linspace(0.0, 2.0 * np.pi, 721)
    grid_t, grid_p = np.meshgrid(theta, phi)
    dv, du = view_project(
        view,
        semi[0] * np.sin(grid_t) * np.cos(grid_p),
        semi[1] * np.sin(grid_t) * np.sin(grid_p),
        semi[2] * np.cos(grid_t),
    )
    return float(np.max(np.hypot(dv, du)))


@pytest.mark.parametrize('offset', [(0.0, 0.0), (900.0, -700.0)])
def test_the_reach_of_a_flat_body_wider_than_the_camera_distance_is_bounded(
    offset: tuple[float, float],
) -> None:
    """A disc of semi-axes 10000, 10000, and 100 at focal length 8337 has a bounded image.

    Its bounding sphere reaches the camera, though the camera stands 8337 px above a body
    100 px thick.  The reach holds every sampled surface point and exceeds the farthest by under
    a tenth of a percent and a pixel and a half.
    """
    view = BodyView(8337.0, *offset)
    assert perspective_reach_px(10000.0, view) == WHOLE_GRID_PX
    reach = perspective_reach_of_ellipsoid_px(
        EllipsoidGeometry(10000.0, 10000.0, 100.0, 1.0, 0.0), view, cos_rz=1.0, sin_rz=0.0
    )
    farthest = _projected_ellipsoid_reach_px((10000.0, 10000.0, 100.0), view)
    assert reach >= farthest
    assert reach < farthest * 1.002 + 1.5


def test_the_reach_of_a_camera_inside_the_ellipsoid_is_the_whole_grid() -> None:
    """A camera that stands inside the ellipsoid sees an unbounded image."""
    reach = perspective_reach_of_ellipsoid_px(
        EllipsoidGeometry(10000.0, 10000.0, 100.0, 1.0, 0.0),
        BodyView(50.0),
        cos_rz=1.0,
        sin_rz=0.0,
    )
    assert reach == WHOLE_GRID_PX


def test_the_reach_of_a_cone_grazing_the_horizon_between_samples_is_the_whole_grid() -> None:
    """A sphere whose cone of sight just crosses the horizon has an unbounded image.

    The sphere has radius 700 at focal length 1000, 1020.205 px off the axis, at a quarter
    degree around from the image's u axis.  The cone crosses 90 degrees off the axis over
    a span narrower than the gap between samples around its rim, which only a check on
    the whole cone finds.
    """
    angle = math.radians(0.25)
    offset = 1020.205
    reach = perspective_reach_of_ellipsoid_px(
        EllipsoidGeometry(700.0, 700.0, 700.0, 1.0, 0.0),
        BodyView(1000.0, offset * math.sin(angle), offset * math.cos(angle)),
        cos_rz=1.0,
        sin_rz=0.0,
    )
    assert reach == WHOLE_GRID_PX


# The grid of the measured gap: radii, focal lengths, and angles off the axis.  Its ends are the
# ends of the range that the safety factor's comment claims.
_GAP_GRID = [
    (radius, focal, angle)
    for radius in (5.0, 40.0, 150.0, 300.0)
    for focal in (1.0e3, 1.0e4, 1.0e5)
    for angle in (0.0, 5.0, 15.0, 25.0)
]


def _exact_gap_px(radius: float, focal: float, angle_deg: float) -> float:
    """The largest shift, over the sphere's visible points, between the two views' pixels.

    A surface point at ``(first, second, toward)`` from the center lands at pixel offset
    ``(first, second)`` in the orthographic view and where its line to the camera crosses
    the image plane in the perspective one.
    """
    offset = focal * math.tan(math.radians(angle_deg))
    view = BodyView(focal, axis_dv=offset * 0.6, axis_du=offset * 0.8)
    polar = np.linspace(0.0, math.acos(radius / focal), 61)
    azimuth = np.linspace(0.0, 2.0 * math.pi, 120, endpoint=False)
    colatitude, longitude = np.meshgrid(polar, azimuth)
    first = radius * np.sin(colatitude) * np.cos(longitude)
    second = radius * np.sin(colatitude) * np.sin(longitude)
    toward = radius * np.cos(colatitude)
    dv, du = view_project(view, first, second, toward)
    return float(np.max(np.hypot(dv - first, du - second)))


@pytest.mark.parametrize(('radius', 'focal', 'angle'), _GAP_GRID)
def test_the_safety_factor_bounds_the_exact_gap(radius: float, focal: float, angle: float) -> None:
    """The closed-form bound, times the safety factor, is at least the exact gap."""
    bound = perspective_gap_bound_px(
        radius, offset_px=focal * math.tan(math.radians(angle)), focal_px=focal
    )
    assert _exact_gap_px(radius, focal, angle) <= PERSPECTIVE_SAFETY_FACTOR * bound


def test_auto_keeps_a_small_on_axis_body_orthographic() -> None:
    """A 20 px body on the axis of a narrow-angle camera moves by far under a subpixel."""
    assert not uses_perspective(
        'auto', reach_px=20.0, offset_px=0.0, focal_px=166746.0, supersampling=4
    )


def test_auto_draws_a_large_off_axis_wide_angle_body_in_perspective() -> None:
    """An 89 px body 100 px off the axis of a wide-angle camera moves by about half a pixel."""
    assert uses_perspective(
        'auto', reach_px=89.0, offset_px=100.0, focal_px=8337.0, supersampling=4
    )


def test_an_explicit_perspective_overrides_auto() -> None:
    """A scene can ask for perspective for a body auto leaves orthographic."""
    assert uses_perspective(
        'perspective', reach_px=20.0, offset_px=0.0, focal_px=166746.0, supersampling=4
    )


def test_an_explicit_orthographic_overrides_auto() -> None:
    """A scene can ask for the orthographic drawing of a body auto draws in perspective."""
    assert not uses_perspective(
        'orthographic', reach_px=89.0, offset_px=100.0, focal_px=8337.0, supersampling=4
    )


def test_the_safety_factor_decides_a_borderline_body() -> None:
    """A body whose bound is under the cutoff and 1.6 times the bound over it is perspective."""
    reach, focal = 45.0, 10000.0
    bound = perspective_gap_bound_px(reach, offset_px=0.0, focal_px=focal)
    cutoff = perspective_cutoff_px(4)
    assert bound < cutoff <= PERSPECTIVE_SAFETY_FACTOR * bound
    assert uses_perspective('auto', reach_px=reach, offset_px=0.0, focal_px=focal, supersampling=4)


def test_a_coarser_anti_aliasing_raises_the_cutoff() -> None:
    """Without supersampling the limb is placed to half a pixel.  Fewer bodies switch."""
    kwargs = {'reach_px': 89.0, 'offset_px': 0.0, 'focal_px': 16674.0}
    assert uses_perspective('auto', supersampling=4, **kwargs)
    assert not uses_perspective('auto', supersampling=1, **kwargs)


def test_a_vertex_on_the_axis_lands_where_the_orthographic_view_puts_it() -> None:
    """A vertex in the body's center plane keeps its pixel offset, up to the stretch."""
    view = BodyView(focal=1.0e9)
    dv, du = view_project(view, np.array([3.0]), np.array([-5.0]), np.array([20.0]))
    assert (float(dv[0]), float(du[0])) == pytest.approx((3.0, -5.0), abs=1e-6)


def test_a_mesh_in_perspective_moves_off_axis_with_the_view() -> None:
    """A mesh drawn through a near, off-axis camera covers different pixels than the plain one."""
    mesh = make_irregular_mesh(n_lat=12, n_lon=24, seed=3, lumpiness=0.2)
    common = {
        'size': (120, 120),
        'center': (60.0, 60.0),
        'mesh': mesh,
        'semi_axes_px': (30.0, 24.0, 20.0),
        'anti_aliasing': 0.0,
    }
    plain = render_polyhedral_body(**common)  # type: ignore[arg-type]
    seen = render_polyhedral_body(**common, view=BodyView(200.0, 80.0, 40.0))  # type: ignore[arg-type]
    assert not np.array_equal(plain.coverage, seen.coverage)


def test_a_mesh_across_the_camera_plane_is_refused() -> None:
    """A smooth mesh of radius 7 whose nearest vertices lie behind the camera is refused.

    The camera stands 10 px from the center and the center is 20 px off the axis.  Part of
    the mesh lies behind the camera's plane.  Cutting its faces there would leave holes in
    the surface that the camera sees.
    """
    mesh = make_irregular_mesh(n_lat=32, n_lon=64, seed=0, lumpiness=0.0)
    with pytest.raises(ValueError, match='mesh crosses the camera plane'):
        render_polyhedral_body(
            size=(128, 128),
            center=(84.5, 64.5),
            mesh=mesh,
            semi_axes_px=(7.0, 7.0, 7.0),
            anti_aliasing=0.0,
            view=BodyView(10.0, 20.0, 0.0),
        )


def test_a_quarter_turn_of_an_off_axis_perspective_mesh_turns_its_image_rigidly() -> None:
    """Rolling the camera 90 degrees turns the whole image, an off-axis mesh included.

    The frame is 256 px square.  A quarter turn of the image about its middle maps pixels
    onto pixels.  The body's offset from the optical axis turns with the camera.  Its
    pose angle about the line of sight takes the roll.
    """
    mesh = make_irregular_mesh(n_lat=24, n_lon=48, seed=3, lumpiness=0.2)

    def draw(view: BodyView, center: tuple[float, float], turn_deg: float) -> np.ndarray:
        return render_polyhedral_body(
            size=(256, 256),
            center=center,
            mesh=mesh,
            semi_axes_px=(34.0, 26.0, 20.0),
            pose_euler_deg=(20.0, 10.0, turn_deg),
            anti_aliasing=0.0,
            view=view,
        ).coverage

    before = draw(BodyView(200.0, 30.0, 40.0), (158.0, 168.0), 15.0)
    after = draw(BodyView(200.0, -40.0, 30.0), (88.0, 158.0), 15.0 - 90.0)
    assert before.any()
    assert np.array_equal(np.rot90(before), after)


def test_a_mesh_in_a_very_distant_view_is_the_orthographic_mesh() -> None:
    """The focal length going to infinity draws the mesh the plain renderer draws."""
    mesh = make_irregular_mesh(n_lat=12, n_lon=24, seed=3, lumpiness=0.2)
    common = {
        'size': (120, 120),
        'center': (60.0, 60.0),
        'mesh': mesh,
        'semi_axes_px': (30.0, 24.0, 20.0),
        'anti_aliasing': 0.0,
    }
    plain = render_polyhedral_body(**common)  # type: ignore[arg-type]
    far = render_polyhedral_body(**common, view=BodyView(1.0e12, 80.0, 40.0))  # type: ignore[arg-type]
    assert float(np.max(np.abs(plain.coverage - far.coverage))) == 0.0


def test_the_rasterizer_weights_depth_by_the_cameras_distance() -> None:
    """A face's depth at a pixel is the one along that pixel's ray, not the screen-linear one.

    The face has vertices ``(u, v, toward)`` of ``(-20, -20, 0)``, ``(20, -20, 0)``, and
    ``(0, 10, 45)`` for a camera at 90 px.  Screen-linear weights give depth 15 at its
    projected centroid.  The ray's plane depth is 22.5.  The face then lies in front of a
    flat face at depth 20 covering the same pixel.
    """
    view = BodyView(90.0)
    toward = np.array([0.0, 0.0, 45.0, 20.0, 20.0, 20.0])
    first = np.array([-20.0, -20.0, 10.0, -300.0, -300.0, 600.0])
    second = np.array([-20.0, 20.0, 0.0, -300.0, 600.0, 0.0])
    dv, du = view_project(view, first, second, toward)
    # Vertex 2 has first = 10, second = 0 (v = 10, u = 0).
    faces = np.array([[0, 1, 2], [3, 4, 5]])
    px = 32.0 + du
    py = 32.0 + dv
    inverse_depth = 1.0 / view_axis_depth(view, first, second, toward)
    kwargs: dict[str, Any] = {
        'px': px,
        'py': py,
        'depth': toward,
        'faces': faces,
        'face_intensity': np.array([0.5, 0.5]),
        'vertex_intensity': None,
        'grid_size': (64, 64),
        'origin': (0, 0),
    }
    centroid_row, centroid_col = int(32 + np.mean(dv[:3])), int(32 + np.mean(du[:3]))
    affine, _ = _rasterize_faces(**kwargs)
    correct, _ = _rasterize_faces(inverse_depth=inverse_depth, **kwargs)
    assert affine[centroid_row, centroid_col] == pytest.approx(20.0)
    assert correct[centroid_row, centroid_col] > 21.0


def test_a_ray_that_only_touches_the_sphere_is_outside_its_surface() -> None:
    """A radius-33 sphere at focal length 55 does not cover a pixel 41.25 px away.

    A line of sight there is tangent to the sphere.  Its squared outline distance is
    the limb's, 1, and not that of a surface point.
    """
    geometry = EllipsoidGeometry(33.0, 33.0, 33.0, 1.0, 0.0)
    _v, _u, ellipse_dist_sq, limb_dist_sq = view_sight(
        np.array([41.25]),
        np.array([0.0]),
        view=BodyView(55.0),
        geometry=geometry,
        cos_rz=1.0,
        sin_rz=0.0,
    )
    assert float(limb_dist_sq[0, 0]) == pytest.approx(1.0, abs=1e-9)
    assert float(ellipse_dist_sq[0, 0]) >= 1.0 - 1e-9


def test_a_mesh_pixel_shows_the_face_nearest_along_the_cameras_axis() -> None:
    """Each pixel of an elongated, off-axis perspective mesh shows the first face its ray meets.

    The body is 30 px long and the camera stands 10 px from its center, with the center 15 px
    off the optical axis.  Along the body's own line of sight a face can be nearer than another
    that the camera's ray meets first.  The expected image casts one ray per pixel center
    through every front face, with the vertices put into camera coordinates by
    :func:`view_project` and :func:`view_axis_depth`.
    """
    view = BodyView(10.0, 0.0, 15.0)
    axes = (9.0, 30.0, 3.0)
    pose = (0.0, 60.0, 0.0)
    mesh = make_irregular_mesh(n_lat=8, n_lon=16, lumpiness=0.0)
    seen = render_polyhedral_body(
        size=(96, 96),
        center=(48.0, 48.0),
        mesh=mesh,
        semi_axes_px=axes,
        pose_euler_deg=pose,
        anti_aliasing=0.0,
        view=view,
    )
    body = _rotation_matrix(pose) @ (mesh.vertices * np.array([axes[1], axes[0], axes[2]])).T
    first, second, toward = body[1], body[0], body[2]
    dv, du = view_project(view, first, second, toward)
    depth = view_axis_depth(view, first, second, toward)
    # Camera coordinates (u, v, k) of each vertex, from its pixel and depth.
    cam = np.stack(
        [(du + view.axis_du) * depth / view.focal, (dv + view.axis_dv) * depth / view.focal, depth],
        axis=1,
    )
    expected = np.zeros((96, 96))
    nearest = np.full((96, 96), np.inf)
    rows, cols = np.mgrid[0:96, 0:96]
    pix_v, pix_u = rows + 0.5 - 48.0, cols + 0.5 - 48.0
    ray = np.stack(
        [
            (pix_u + view.axis_du) / view.focal,
            (pix_v + view.axis_dv) / view.focal,
            np.ones((96, 96)),
        ],
        axis=-1,
    )
    for face in mesh.faces:
        corners = cam[face]
        unit = np.cross(body[:, face[1]] - body[:, face[0]], body[:, face[2]] - body[:, face[0]])
        if unit[2] <= 0.0:
            continue
        shade = float(np.clip(unit[2] / np.linalg.norm(unit), 0.0, 1.0))
        normal = np.cross(corners[1] - corners[0], corners[2] - corners[0])
        along = ray @ normal
        with np.errstate(divide='ignore', invalid='ignore'):
            reach = (corners[0] @ normal) / along
        hit = ray * reach[..., np.newaxis]
        inside = np.ones((96, 96), dtype=bool)
        for k in range(3):
            edge = corners[(k + 1) % 3] - corners[k]
            inside &= (np.cross(edge, hit - corners[k]) @ normal) >= 0.0
        closer = inside & (reach > 0.0) & (reach < nearest)
        nearest[closer] = reach[closer]
        expected[closer] = shade
    assert np.count_nonzero(np.abs(seen.intensity - expected) > 1e-9) == 0


def test_a_mesh_vertex_on_the_camera_plane_is_refused_without_a_division_warning() -> None:
    """A vertex exactly on the camera's plane is refused before any projection divides.

    The camera stands 10 px from the center of a mesh with a 5 x 12 x 7 px body.  A
    vertex lies exactly on the camera's plane.
    """
    mesh = make_irregular_mesh(n_lat=12, n_lon=24, lumpiness=0.0)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        with pytest.raises(ValueError, match='mesh crosses the camera plane'):
            render_polyhedral_body(
                size=(128, 128),
                center=(64.0, 64.0),
                mesh=mesh,
                semi_axes_px=(5.0, 12.0, 7.0),
                anti_aliasing=0.0,
                view=BodyView(10.0, 0.0, 15.0),
            )


def test_a_mesh_tip_between_the_camera_and_the_near_plane_has_a_bounded_image() -> None:
    """A smooth mesh whose tip is 0.05 px ahead of the camera reaches under 30 px.

    The renderer cuts the tip's faces along its near plane, 0.1 px ahead of the camera.
    The cut faces project within 30 px of the center, though the tip's own vertex lies
    inside the near plane.
    """
    spec = MeshBodySpec(n_lat=8, n_lon=16, lumpiness=0.0)
    reach = mesh_perspective_reach_px((5.0, 5.0, 99.95), spec, BodyView(100.0))
    assert reach < 30.0
    assert reach > 20.0


def test_a_mesh_tip_ahead_of_the_camera_covers_the_pixel_it_faces() -> None:
    """A smooth mesh whose tip is 0.05 px ahead of the camera covers the center pixel.

    The tip is nearer than the usual clipping plane.  The plane is cut closer in for a
    mesh wholly ahead of the camera, so the tip's faces are kept.
    """
    seen = render_polyhedral_body(
        size=(64, 64),
        center=(32.0, 32.0),
        mesh=make_irregular_mesh(n_lat=8, n_lon=16, lumpiness=0.0),
        semi_axes_px=(5.0, 5.0, 99.95),
        anti_aliasing=0.0,
        view=BodyView(100.0),
    )
    assert seen.coverage[32, 32] == 1.0


def test_a_mesh_vertex_on_the_camera_plane_has_an_unbounded_image() -> None:
    """A smooth mesh whose tip is at the camera's plane is unbounded in the image."""
    spec = MeshBodySpec(n_lat=8, n_lon=16, lumpiness=0.0)
    assert mesh_perspective_reach_px((5.0, 5.0, 100.0), spec, BodyView(100.0)) == WHOLE_GRID_PX
    assert mesh_perspective_extents_px((5.0, 5.0, 100.0), spec, BodyView(100.0)) is None


def test_the_extents_of_a_tiny_mesh_are_its_projected_size() -> None:
    """A smooth mesh of radius 0.1 px at focal length 200 spans about 0.2 px, not 2.2 px."""
    spec = MeshBodySpec(n_lat=8, n_lon=16, lumpiness=0.0)
    extents = mesh_perspective_extents_px((0.1, 0.1, 0.1), spec, BodyView(200.0))
    assert extents is not None
    assert extents[1] - extents[0] == pytest.approx(0.2, abs=0.01)
    assert extents[3] - extents[2] == pytest.approx(0.2, abs=0.01)


def test_the_extents_of_a_sphere_near_the_horizon_hold_its_exact_image() -> None:
    """A sphere of radius 7.06 at focal length 10 and 10 px off the axis is held by its extents.

    The exact farthest column is 6383.72 px.  The sampled cone of sight alone stops at
    6364.45 px, and the refined samples and the reach hold the exact value.
    """
    angle = math.radians(0.25)
    geometry = EllipsoidGeometry(7.06, 7.06, 7.06, 1.0, 0.0)
    view = BodyView(10.0, 0.0, 10.0)
    extents = perspective_extents_of_ellipsoid_px(
        geometry, view, cos_rz=math.cos(angle), sin_rz=math.sin(angle)
    )
    assert extents is not None
    assert extents[3] >= 6383.7
    reach = perspective_reach_of_ellipsoid_px(
        geometry, view, cos_rz=math.cos(angle), sin_rz=math.sin(angle)
    )
    assert reach >= 6383.7


def test_a_camera_inside_a_scaled_sphere_is_refused_by_the_sight_points() -> None:
    """A radius-9 sphere seen from 10 px has no sight points on a copy scaled to radius 11.

    The line of sight from a camera inside the copy meets it behind the camera.  A copy
    scaled to radius 9.5 is outside the camera and is drawn.
    """
    geometry = EllipsoidGeometry(9.0, 9.0, 9.0, 1.0, 0.0)
    view = BodyView(10.0)
    zero = np.zeros((1,))
    view_sight_points(
        zero, zero, view=view, geometry=geometry, cos_rz=1.0, sin_rz=0.0, scale=9.5 / 9.0
    )
    with pytest.raises(ValueError, match='inside a scaled copy'):
        view_sight_points(
            zero, zero, view=view, geometry=geometry, cos_rz=1.0, sin_rz=0.0, scale=11.0 / 9.0
        )


def test_the_minor_semi_axis_of_a_tilted_thin_ellipse_is_its_own() -> None:
    """A 7.9 by 0.01 ellipse turned 45 degrees has the minor semi-axis 0.01, not its box's."""
    angle = np.linspace(0.0, 2.0 * math.pi, 720, endpoint=False)
    along = 7.9 * np.cos(angle)
    across = 0.01 * np.sin(angle)
    rows = (along + across) / math.sqrt(2.0)
    columns = (along - across) / math.sqrt(2.0)
    assert minor_semi_axis_px(rows, columns) == pytest.approx(0.01, rel=1e-3)


def test_the_minor_semi_axis_of_a_many_vertex_circle_stays_in_bounded_memory() -> None:
    """A 2.5 px circle of 900 vertices has its radius as minor semi-axis in under 10 MB."""
    angle = np.linspace(0.0, 2.0 * math.pi, 900, endpoint=False)
    tracemalloc.start()
    try:
        minor = minor_semi_axis_px(2.5 * np.sin(angle), 2.5 * np.cos(angle))
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert minor == pytest.approx(2.5, rel=1e-4)
    assert peak < 10.0e6


def test_the_minor_semi_axis_of_points_on_a_line_is_zero() -> None:
    """Points along one line span a width of zero."""
    line = np.linspace(-3.0, 3.0, 9)
    assert minor_semi_axis_px(line, 2.0 * line) == 0.0
