"""The pinhole view of a body: its limb, its surface, its decision, and its mesh.

The sphere's limb and surface are checked against a ray cast written out here in camera
coordinates, without the module's own axes.  The decision between the two views
is checked against the exact gap between them over a grid of radii, focal lengths, and
angles off the optical axis.
"""

import math

import numpy as np
import pytest

from spindoctor.sim.shared.body_view import (
    PERSPECTIVE_SAFETY_FACTOR,
    BodyView,
    perspective_cutoff_px,
    perspective_gap_bound_px,
    perspective_reach_px,
    uses_perspective,
    view_project,
)
from spindoctor.sim.shared.ellipsoid import EllipsoidProjection, project_ellipsoid
from spindoctor.sim.shared.mesh import make_irregular_mesh, render_polyhedral_body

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
    # The in-plane rotation's image axis, carried onto the plane perpendicular to the sight.
    guide = np.array([-math.sin(rotation_z), math.cos(rotation_z), 0.0])
    first = guide - (guide @ sight) * sight
    first /= np.linalg.norm(first)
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


def test_a_body_that_reaches_far_from_the_axis_gets_a_wider_reach() -> None:
    """The reach is the radial stretch plus twice the gap bound.

    The stretch is 100 * 1.16 * 1.01 = 117.16 and the gap bound is
    100 * (0.16 + 100 / 2000) = 21.
    """
    reach = perspective_reach_px(100.0, BodyView(1000.0, 400.0, 0.0))
    assert reach == pytest.approx(117.16 + 42.0, rel=1e-12)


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
