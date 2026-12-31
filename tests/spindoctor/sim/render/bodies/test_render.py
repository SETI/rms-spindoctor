"""The ellipsoid path's shape cache and its limb roughness.

Each body's drawing is cached at the reference center until the cache is cleared.  A
rough body's limb is the average of its drawings over the roughness's outline heights.
"""

import math
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from scipy.special import erfc
from tests.spindoctor.sim.scenes import disc_body, frame_scene, lit_body

from spindoctor.sim.render.bodies import haze_geometry
from spindoctor.sim.render.bodies import render as body_render
from spindoctor.sim.render.driver import render_scene
from spindoctor.sim.render.stages import RenderGrid
from spindoctor.sim.scene.fields import default_limb_roughness_rms
from spindoctor.sim.shared.body_view import BodyView, view_sight_points
from spindoctor.sim.shared.ellipsoid import EllipsoidGeometry
from spindoctor.sim.shared.lighting import illumination_vector
from spindoctor.support.types import NDArrayFloatType

# A flat-lit sphere of radius 100 px whose limb crosses the middle row at u = 228.
_LIMB_U = 228.0


def _middle_row(
    roughness_rms: float | None, *, name: str = 'b', radius_px: float = 100.0
) -> NDArrayFloatType:
    """The middle row of a fully lit Lommel-Seeliger sphere, which renders flat at 0 phase.

    Parameters:
        roughness_rms: The body's ``limb_roughness_rms``, or None to leave the key out.
        name: The body's name.
        radius_px: The body's radius, in pixels.
    """
    params: dict[str, object] = {
        'name': name,
        'center_v': 64.0,
        'center_u': radius_px + 28.0,
        'semi_a_km': radius_px,
        'semi_b_km': radius_px,
        'semi_c_km': radius_px,
        'photometric_law': 'lommel_seeliger',
    }
    if roughness_rms is not None:
        params['limb_roughness_rms'] = roughness_rms
    img = np.zeros((128, int(2 * radius_px + 56)))
    body_render.render_single_body(
        img, lit_body(params), 0.0, shift_u=0.0, body_streams_seed=7, grid=RenderGrid(img.shape)
    )
    row: NDArrayFloatType = img[64]
    return row


def _rise_width(row: NDArrayFloatType) -> float:
    """The distance over which the row falls from 90% to 10% of the disc's level."""
    level = row[128]
    u = np.arange(row.size) + 0.5
    falling = slice(150, 250)
    # The row falls monotonically past the disc, so interpolate on the reversed run.
    inner = float(np.interp(0.9, row[falling][::-1] / level, u[falling][::-1]))
    outer = float(np.interp(0.1, row[falling][::-1] / level, u[falling][::-1]))
    return outer - inner


def test_roughness_nodes_weights_sum_to_one() -> None:
    """The heights' weights add up to 1."""
    _heights, weights = body_render.roughness_nodes(1.0)
    assert float(weights.sum()) == pytest.approx(1.0, abs=1e-12)


def test_roughness_nodes_spacing_is_half_a_pixel() -> None:
    """A 1 px roughness is drawn at heights half a pixel apart."""
    heights, _weights = body_render.roughness_nodes(1.0)
    assert float(np.diff(heights)[0]) == pytest.approx(0.5, abs=1e-12)


@pytest.mark.parametrize('sigma_px', [0.05, 0.1, 0.17, 0.3, 1.0, 5.0, 50.0])
def test_roughness_nodes_rms_matches_the_commanded_rms(sigma_px: float) -> None:
    """The weighted RMS of the heights is within 5 percent of one RMS across the range."""
    heights, weights = body_render.roughness_nodes(sigma_px)
    assert float(np.sqrt(np.sum(weights * heights**2))) == pytest.approx(1.0, rel=0.05)


def test_roughness_nodes_tiny_roughness_draws_once() -> None:
    """A roughness under a twentieth of a pixel draws the body once, at height 0."""
    heights, _weights = body_render.roughness_nodes(0.04)
    assert heights.tolist() == [0.0]


def test_roughness_nodes_cap_the_drawings() -> None:
    """A roughness too large for half-pixel steps is drawn at the most heights allowed."""
    heights, _weights = body_render.roughness_nodes(200.0)
    assert heights.size == body_render.ROUGHNESS_MAX_NODES


def test_rough_limb_stays_smooth_above_the_old_node_cap() -> None:
    """A 6 px roughness, past a 25-node cap, still ramps as a smooth Gaussian."""
    row = _middle_row(0.01, radius_px=600.0)
    limb_u = 2 * 600.0 + 28.0
    u = np.arange(row.size) + 0.5
    expected = 0.5 * erfc((u - limb_u) / (6.0 * math.sqrt(2.0)))
    window = slice(int(limb_u) - 40, int(limb_u) + 40)
    assert float(np.max(np.abs(row[window] / row[628] - expected[window]))) < 0.005


def test_rough_limb_lifts_light_past_the_smooth_limb() -> None:
    """The pixel just past the smooth limb is dark on a smooth body and lit on a rough one."""
    smooth = _middle_row(0.0)
    rough = _middle_row(0.01)
    assert smooth[int(_LIMB_U) + 1] == 0.0
    assert rough[int(_LIMB_U) + 1] > 0.05 * rough[128]


def test_rough_limb_widens_by_the_roughness() -> None:
    """A 1 px roughness widens the 90-10% fall to about 2.56 px, its Gaussian width."""
    width = _rise_width(_middle_row(0.01))
    assert width == pytest.approx(2.563, rel=0.1)


def test_rough_limb_keeps_the_disc_center() -> None:
    """The disc's center renders the same with and without roughness."""
    assert _middle_row(0.01)[128] == pytest.approx(_middle_row(0.0)[128], rel=1e-12)


def test_rough_limb_keeps_the_light() -> None:
    """The roughness moves light across the limb without adding or removing it."""
    assert float(_middle_row(0.01).sum()) == pytest.approx(float(_middle_row(0.0).sum()), rel=1e-3)


def _render_body() -> None:
    """Render one smooth body, index 3, at oversample 2 onto a 64 x 96 frame."""
    params = {'name': 'b', 'semi_a_km': 20.0, 'semi_b_km': 18.0, 'semi_c_km': 16.0}
    img = np.zeros((64, 96))
    body_render.render_single_body(
        img,
        lit_body(params),
        0.0,
        shift_u=0.0,
        body_streams_seed=7,
        body_index=3,
        grid=RenderGrid((img.shape[0] // 2, img.shape[1] // 2), 2),
    )


def test_named_body_takes_its_published_roughness() -> None:
    """A body named for a body in the published table renders with that roughness."""
    published = default_limb_roughness_rms('IAPETUS')
    np.testing.assert_array_equal(_middle_row(None, name='Iapetus'), _middle_row(published))


def test_named_body_published_roughness_is_not_zero() -> None:
    """The published default of the named body does soften the limb."""
    assert not np.array_equal(_middle_row(None, name='Iapetus'), _middle_row(0.0))


def test_named_body_explicit_roughness_overrides_the_published_one() -> None:
    """A scene's own ``limb_roughness_rms`` replaces the named body's published value."""
    np.testing.assert_array_equal(_middle_row(0.0, name='Iapetus'), _middle_row(0.0))


def test_unlisted_body_stays_smooth() -> None:
    """A body whose name has no published roughness renders as a smooth one."""
    np.testing.assert_array_equal(_middle_row(None, name='Daphnis'), _middle_row(0.0))


def test_clear_ellipsoid_shape_caches_empties_the_shape_cache() -> None:
    """After a body is drawn, clearing leaves the ellipsoid shape cache empty."""
    _render_body()
    assert body_render._render_ellipsoid_shape_cached.cache_info().currsize > 0
    body_render.clear_ellipsoid_shape_caches()
    assert body_render._render_ellipsoid_shape_cached.cache_info().currsize == 0


def _view_of(
    radius_px: float,
    *,
    mode: str,
    focal_px: float,
    axis_dv: float = 0.0,
    axis_du: float = 0.0,
    factor: int = 1,
    **keys: object,
) -> BodyView | None:
    """The view :func:`perspective_view` gives a sphere of ``radius_px``."""
    body = lit_body(
        {
            'name': 'b',
            'semi_a_km': radius_px,
            'semi_b_km': radius_px,
            'semi_c_km': radius_px,
            **keys,
        }
    )
    return body_render.perspective_view(
        body,
        mode=mode,  # type: ignore[arg-type]
        focal_px=focal_px,
        axis_dv=axis_dv,
        axis_du=axis_du,
        grid=RenderGrid((128, 128), factor),
    )


def test_auto_draws_a_small_narrow_angle_body_on_the_axis_orthographically() -> None:
    """A 20 px body on the axis of a narrow-angle camera keeps the orthographic drawing."""
    assert _view_of(20.0, mode='auto', focal_px=166746.0) is None


def test_auto_draws_a_large_wide_angle_body_off_the_axis_in_perspective() -> None:
    """An 89 px body 100 px off the axis of a wide-angle camera is drawn in perspective."""
    view = _view_of(89.0, mode='auto', focal_px=8337.0, axis_dv=100.0)
    assert view == BodyView(8337.0, 100.0, 0.0)


def test_an_explicit_perspective_draws_a_narrow_angle_body_in_perspective() -> None:
    """A scene that asks for perspective gets it for a body auto leaves orthographic."""
    assert _view_of(20.0, mode='perspective', focal_px=166746.0) is not None


def test_an_explicit_orthographic_overrides_a_body_auto_draws_in_perspective() -> None:
    """A scene that asks for the orthographic drawing gets it for any body."""
    assert _view_of(89.0, mode='orthographic', focal_px=8337.0, axis_dv=100.0) is None


def test_the_cutoff_ignores_the_bodys_own_anti_aliasing() -> None:
    """A body without supersampling switches at the gap the navigator's view uses."""
    kwargs = {'mode': 'auto', 'focal_px': 16674.0}
    assert _view_of(89.0, anti_aliasing=0.0, **kwargs) is not None  # type: ignore[arg-type]


def test_the_cutoff_ignores_the_render_grids_oversampling() -> None:
    """A body on a finer render grid switches at the gap that the navigator's view uses."""
    coarse = _view_of(89.0, mode='auto', focal_px=66696.0)
    fine = _view_of(712.0, mode='auto', focal_px=533568.0, factor=8)
    assert coarse is None
    assert fine is None


def test_a_mesh_body_takes_the_scene_projection() -> None:
    """A mesh body is drawn in perspective when the scene asks for it."""
    view = _view_of(30.0, mode='perspective', focal_px=2000.0, shape_model='polyhedral_mesh')
    assert view is not None


def test_a_haze_body_reaches_the_cutoff_through_its_outer_edge() -> None:
    """A thin haze shell enlarges the body's reach.  The bound counts its outer edge."""
    plain = _view_of(60.0, mode='auto', focal_px=40000.0, axis_dv=50.0)
    hazy = _view_of(
        60.0,
        mode='auto',
        focal_px=40000.0,
        axis_dv=50.0,
        atmosphere={'scale_height_km': 40.0, 'tau_ref': 0.5, 'g': 0.3},
    )
    assert (plain is None) != (hazy is None)


def test_a_haze_body_reaches_the_cutoff_through_the_depth_of_its_outer_edge() -> None:
    """The haze's outer edge reaches 99.6 px along the line of sight, and 49.8 px across it.

    The body is 39 px wide and 78 px deep.  At focal length 50000 and 50 px off the axis,
    the ``auto`` rule draws it in perspective by the depth of the haze.  The image-plane
    reach of the haze alone leaves it orthographic.
    """
    body = {'semi_c_km': 78.0, 'atmosphere': {'scale_height_km': 1.0, 'tau_ref': 0.5, 'g': 0.3}}
    deep = lit_body({'name': 'b', 'semi_a_km': 39.0, 'semi_b_km': 39.0, **body})
    view = body_render.perspective_view(
        deep,
        mode='auto',
        focal_px=50000.0,
        axis_dv=50.0,
        axis_du=0.0,
        grid=RenderGrid((128, 128)),
    )
    assert view == BodyView(50000.0, 50.0, 0.0)


def _drawn_area(view: BodyView | None) -> int:
    """The pixels a lit sphere covers when it is drawn through ``view``."""
    img = np.zeros((128, 128))
    body = replace(
        lit_body(
            {
                'name': 'b',
                'center_v': 64.0,
                'center_u': 64.0,
                'semi_a_km': 30.0,
                'semi_b_km': 30.0,
                'semi_c_km': 30.0,
                'photometric_law': 'lommel_seeliger',
            }
        ),
        view=view,
    )
    mask, _ = body_render.render_single_body(
        img, body, 0.0, shift_u=0.0, body_streams_seed=7, grid=RenderGrid(img.shape)
    )
    return int(np.sum(mask))


def test_the_render_draws_a_near_camera_body_larger_than_a_far_one() -> None:
    """A body seen from three radii away spans a larger angle than one seen from far away."""
    assert _drawn_area(BodyView(90.0)) > _drawn_area(None)


def test_a_far_camera_renders_the_orthographic_body() -> None:
    """A camera at a very large distance draws the same pixels as the orthographic view."""
    assert _drawn_area(BodyView(1.0e9, 20.0, 10.0)) == _drawn_area(None)


def test_the_haze_radius_is_the_exact_closest_approach_of_each_line_of_sight() -> None:
    """The haze's squared radius at a pixel is its line's closest approach, in body radii.

    The line from the camera through a pixel passes the center of a sphere of radius R at
    a distance of ``focal * sin(angle)`` from it, where the angle is the one between the
    line and the line to the center.  The halo's center and its limb are then the exact
    ones.
    """
    radius, size = 20.0, 96  # pixels
    view = BodyView(150.0, 70.0, -30.0)
    geometry = EllipsoidGeometry(radius, radius, radius, 1.0, 0.0)
    box = haze_geometry.HazeBox.around(
        (size, size),
        center_v=size / 2.0,
        center_u=size / 2.0,
        geometry=geometry,
        rotation_z=0.0,
        semi_a_outline=radius,
        e_outer=1.3,
        illumination=illumination_vector(illumination_angle=0.0, phase_angle=0.5),
        view=view,
    )
    assert box is not None
    toward_center = np.array([view.axis_du, view.axis_dv, view.focal])
    toward_center /= np.linalg.norm(toward_center)
    ray = np.stack(
        [
            (view.axis_du + np.broadcast_to(box.u_ctr, box.e2.shape)) / view.focal,
            (view.axis_dv + np.broadcast_to(box.v_ctr, box.e2.shape)) / view.focal,
            np.ones(box.e2.shape),
        ],
        axis=-1,
    )
    ray /= np.linalg.norm(ray, axis=-1, keepdims=True)
    exact = (view.focal * np.sqrt(1.0 - (ray @ toward_center) ** 2) / radius) ** 2
    outside = exact > 1.0
    np.testing.assert_allclose(box.e2[outside], exact[outside], rtol=1e-9)
    np.testing.assert_array_equal(box.e2 < 1.0, ~outside)


def test_the_scaled_body_cosines_come_from_the_exact_line_of_sight_surface() -> None:
    """The emission cosine on a scaled body is the ray cast's, at a camera off the axis.

    A line from the camera through a pixel meets the sphere scaled by 1.25 where the ray
    cast puts it, and the normal there has the component toward the camera that the box
    returns.  Dividing the sphere's own coordinates by the scale does not give it.
    """
    radius, size, scale = 20.0, 96, 1.25  # pixels
    view = BodyView(150.0, 70.0, -30.0)
    geometry = EllipsoidGeometry(radius, radius, radius, 1.0, 0.0)
    box = haze_geometry.HazeBox.around(
        (size, size),
        center_v=size / 2.0,
        center_u=size / 2.0,
        geometry=geometry,
        rotation_z=0.0,
        semi_a_outline=radius,
        e_outer=1.3,
        illumination=illumination_vector(illumination_angle=0.0, phase_angle=0.5),
        view=view,
    )
    assert box is not None
    sight = np.array([view.axis_du, view.axis_dv, view.focal])
    sight /= np.linalg.norm(sight)
    center = view.focal * sight
    pixels = np.ones(box.e2.shape, dtype=bool)
    v_px, u_px = box.centered(pixels)
    rays = np.stack(
        [
            (view.axis_du + u_px) / view.focal,
            (view.axis_dv + v_px) / view.focal,
            np.ones_like(u_px),
        ],
        axis=-1,
    )
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    along = rays @ center
    miss_sq = center @ center - along**2
    scaled_radius = radius * scale
    hits = miss_sq < scaled_radius**2
    nearer = along - np.sqrt(np.maximum(scaled_radius**2 - miss_sq, 0.0))
    normal = (rays * nearer[:, None] - center) / scaled_radius
    exact = -np.sum(normal * rays, axis=-1)
    emission, _incidence = box.incidence(pixels, scale)
    assert bool(np.any(hits))
    np.testing.assert_allclose(emission[hits], exact[hits], atol=1e-9)


def test_the_haze_box_holds_every_pixel_of_a_long_body_seen_from_a_near_camera() -> None:
    """The box bounds the outer ellipsoid, its depth axis included, not each width alone.

    The body is 100 px deep and 20 px wide, and the camera stands 150 px away.  A line of
    sight 40 px from the center passes inside the outer shell, whose radius is 1.3 body
    radii.  The shell's width is only 26 px.
    """
    size, e_outer = 400, 1.3
    view = BodyView(150.0)
    geometry = EllipsoidGeometry(20.0, 20.0, 100.0, 1.0, 0.0)
    keywords: dict[str, Any] = {
        'center_v': size / 2.0,
        'center_u': size / 2.0,
        'geometry': geometry,
        'rotation_z': 0.0,
        'semi_a_outline': 20.0,
        'e_outer': e_outer,
        'illumination': illumination_vector(illumination_angle=0.0, phase_angle=0.5),
        'view': view,
    }
    box = haze_geometry.HazeBox.around((size, size), **keywords)
    whole = haze_geometry.HazeBox(slice(0, size), slice(0, size), **keywords)
    assert box is not None
    inside = whole.e2 <= e_outer**2
    in_box = np.zeros(inside.shape, dtype=bool)
    in_box[box.rows, box.cols] = True
    assert bool(np.all(in_box[inside]))


def _wac_scene(projection: str | None) -> dict[str, Any]:
    """A wide-angle frame with a large sphere 100 px below its center."""
    keys: dict[str, Any] = {} if projection is None else {'camera_projection': projection}
    return frame_scene(
        instrument='coiss_wac',
        size=400,
        bodies=[disc_body(300.0, 200.0, 80.0, instrument='coiss_wac', range_km=1.0e6)],
        **keys,
    )


def test_the_scene_projection_draws_the_wide_angle_body_in_perspective() -> None:
    """A scene's ``perspective`` and its ``auto`` draw the large off-axis body the same way."""
    auto, _ = render_scene(_wac_scene(None), source='test')
    perspective, _ = render_scene(_wac_scene('perspective'), source='test')
    np.testing.assert_array_equal(auto, perspective)


def test_the_scene_projection_orthographic_moves_the_wide_angle_body() -> None:
    """The orthographic drawing of the same body differs from the perspective drawing."""
    orthographic, _ = render_scene(_wac_scene('orthographic'), source='test')
    perspective, _ = render_scene(_wac_scene('perspective'), source='test')
    assert not np.array_equal(orthographic, perspective)


def test_the_perspective_limb_normal_tilts_toward_the_camera() -> None:
    """A sphere of radius 20 seen from 150 px has a limb incidence of 20 / 150 for light on z.

    The limb is where the lines of sight touch the sphere.  The normal there makes an
    angle with the camera's direction whose cosine is the radius over the distance.
    """
    radius, focal = 20.0, 150.0
    view = BodyView(focal)
    geometry = EllipsoidGeometry(radius, radius, radius, 1.0, 0.0)
    limb_px = focal * radius / math.sqrt(focal**2 - radius**2)
    v_px = np.array([limb_px, 0.0])
    u_px = np.array([0.0, limb_px])
    v_rot, u_rot, e2, _limb = view_sight_points(
        v_px, u_px, view=view, geometry=geometry, cos_rz=1.0, sin_rz=0.0
    )
    kwargs: dict[str, Any] = {'geometry': geometry, 'cos_rz': 1.0, 'sin_rz': 0.0, 'view': view}
    toward = haze_geometry.limb_incidence(
        v_px, u_px, v_rot, u_rot, e2, illum_v=0.0, illum_u=0.0, illum_z=1.0, **kwargs
    )
    along = haze_geometry.limb_incidence(
        v_px, u_px, v_rot, u_rot, e2, illum_v=1.0, illum_u=0.0, illum_z=0.0, **kwargs
    )
    np.testing.assert_allclose(toward, radius / focal, atol=1e-9)
    assert along[0] == pytest.approx(math.sqrt(1.0 - (radius / focal) ** 2), abs=1e-9)


def test_the_perspective_limb_normal_of_a_scaled_layer_tilts_by_its_own_angle() -> None:
    """A layer 1.25 times a radius-40 sphere, seen from 100 px, has a limb incidence of 0.5.

    The layer is a sphere of radius 50.  Its limb normal makes an angle with the camera's
    direction whose cosine is 50 / 100, where the body's own limb gives 40 / 100.
    """
    radius, focal, scale = 40.0, 100.0, 1.25
    view = BodyView(focal)
    geometry = EllipsoidGeometry(radius, radius, radius, 1.0, 0.0)
    limb_px = focal * scale * radius / math.sqrt(focal**2 - (scale * radius) ** 2)
    v_px = np.array([limb_px])
    u_px = np.array([0.0])
    v_rot, u_rot, e2, _limb = view_sight_points(
        v_px, u_px, view=view, geometry=geometry, cos_rz=1.0, sin_rz=0.0
    )
    incidence = haze_geometry.limb_incidence(
        v_px,
        u_px,
        v_rot,
        u_rot,
        e2,
        geometry=geometry,
        cos_rz=1.0,
        sin_rz=0.0,
        illum_v=0.0,
        illum_u=0.0,
        illum_z=1.0,
        view=view,
        scale=scale,
    )
    assert incidence[0] == pytest.approx(0.5, abs=1e-9)


def test_an_ellipsoid_reach_includes_its_depth_axis_in_perspective() -> None:
    """A body of axes (100, 100, 900) at focal length 1000 reaches 229.4 px, not 111 px."""
    body = replace(
        lit_body({'name': 'b', 'semi_a_km': 100.0, 'semi_b_km': 100.0, 'semi_c_km': 900.0}),
        view=BodyView(1000.0),
    )
    reach_v, reach_u = body_render._ellipsoid_reach(body, None, relief_seed=0)
    assert min(reach_v, reach_u) >= 229.416


def test_an_off_axis_spheres_shading_does_not_depend_on_its_in_plane_rotation() -> None:
    """A smooth sphere 80 px off the axis at focal length 200 looks the same at any rotation_z.

    The sphere's surface and its light are carried into the observer frame by one turn, so
    turning a featureless sphere about its line of sight leaves its terminator in place.
    """
    images = []
    for rotation_z in (0.0, 90.0):
        image = np.zeros((272, 272))
        body = replace(
            lit_body(disc_body(192.0, 192.0, 40.0, rotation_z=rotation_z), phase_angle=90.0),
            view=BodyView(200.0, 80.0, 80.0),
        )
        body_render.render_single_body(
            image,
            body,
            0.0,
            shift_u=0.0,
            body_streams_seed=1,
            grid=RenderGrid(image.shape),
            psf_sigma=0.0,
        )
        images.append(image)
    assert float(np.max(images[0])) > 0.5
    assert float(np.max(np.abs(images[0] - images[1]))) < 1e-9


def test_an_off_axis_bodys_inventory_bounds_hold_its_perspective_silhouette() -> None:
    """A radius-40 sphere 80 px off the axis at focal length 200 is displaced off its center.

    The silhouette's rows and columns are not symmetric about the center's image.  The
    inventory's unclipped bounds follow the drawn mask to within a pixel.
    """
    image = np.zeros((400, 400))
    body = replace(
        lit_body(disc_body(272.0, 272.0, 40.0), phase_angle=0.0), view=BodyView(200.0, 80.0, 80.0)
    )
    mask, info = body_render.render_single_body(
        image,
        body,
        0.0,
        shift_u=0.0,
        body_streams_seed=1,
        grid=RenderGrid(image.shape),
        psf_sigma=0.0,
    )
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    inventory = info['inventory']
    assert inventory['v_min_unclipped'] == pytest.approx(float(rows[0]), abs=1.0)
    assert inventory['v_max_unclipped'] == pytest.approx(float(rows[-1]) + 1.0, abs=1.0)
    assert inventory['u_min_unclipped'] == pytest.approx(float(cols[0]), abs=1.0)
    assert inventory['u_max_unclipped'] == pytest.approx(float(cols[-1]) + 1.0, abs=1.0)
    midpoint = (inventory['v_min_unclipped'] + inventory['v_max_unclipped']) / 2.0
    assert abs(midpoint - 272.0) > 2.0


def test_an_unbounded_perspective_silhouette_has_inventory_bounds_that_hold_the_frame() -> None:
    """A radius-7 sphere at focal length 10, 20 px off the axis, covers the frame's far edge.

    The camera does not bound the silhouette.  The inventory box holds every pixel of
    the frame in place of the 14 px box of an orthographic disc.
    """
    image = np.zeros((96, 96))
    body = replace(
        lit_body(disc_body(48.0, 48.0, 7.0), phase_angle=0.0), view=BodyView(10.0, 20.0, 20.0)
    )
    mask, info = body_render.render_single_body(
        image,
        body,
        0.0,
        shift_u=0.0,
        body_streams_seed=1,
        grid=RenderGrid(image.shape),
        psf_sigma=0.0,
    )
    rows = np.flatnonzero(mask.any(axis=1))
    inventory = info['inventory']
    assert inventory['v_min_unclipped'] <= rows[0]
    assert inventory['v_max_unclipped'] >= rows[-1] + 1
    assert inventory['v_pixel_size'] > 96.0
