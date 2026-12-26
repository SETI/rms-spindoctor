"""A body seen at a sub-observer latitude, drawn by the image-side renderer.

The latitude turns the ellipsoid as a solid body, so its surface texture turns with
it: the disc center shows the latitude below the observer.  A turned sphere looks
the same, haze included, since turning a sphere moves none of its surface on the
image.  The body's inventory entry reports the extent of the outline it draws.
"""

import math
from typing import Any

import numpy as np
import pytest
from tests.spindoctor.sim.scenes import disc_body, lit_body

from spindoctor.nav_model.simulated.predicted_body import predicted_silhouette
from spindoctor.sim.render.bodies import haze_geometry
from spindoctor.sim.render.bodies.render import render_single_body
from spindoctor.sim.render.stages import RenderGrid
from spindoctor.sim.scene.validate import parse_body
from spindoctor.sim.shared.body_view import BodyView
from spindoctor.sim.shared.ellipsoid import (
    EllipsoidGeometry,
    ellipsoid_image_normals,
    oriented_geometry,
    project_ellipsoid,
    surface_unit_coords,
)
from spindoctor.sim.shared.lighting import illumination_vector
from spindoctor.support.types import NDArrayFloatType

_SIZE = 101
# The body center sits on the middle of pixel (50, 50), so pixel centers lie whole
# pixels from it.
_CENTER = 50.5
_RADIUS = 40.0
_BANDS = {'band_amplitude': 0.4, 'band_wavenumber': 5.0}


def _render(**keys: Any) -> tuple[NDArrayFloatType, dict[str, Any]]:
    """Render one sphere lit from the observer, without supersampling.

    Parameters:
        **keys: Further body keys.

    Returns:
        The image and the body info.
    """
    body = disc_body(
        _CENTER,
        _CENTER,
        _RADIUS,
        anti_aliasing=0.0,
        **keys,
    )
    img = np.zeros((_SIZE, _SIZE), dtype=np.float64)
    _mask, info = render_single_body(
        img, lit_body(body), 0.0, shift_u=0.0, body_streams_seed=7, grid=RenderGrid(img.shape)
    )
    return img, info


def _texture_factor(**keys: Any) -> NDArrayFloatType:
    """The banded texture's factor on the sphere: the banded render over the plain one.

    Parameters:
        **keys: Further body keys.

    Returns:
        The factor per pixel, 0 off the body.
    """
    banded, _ = _render(disc_texture=dict(_BANDS), **keys)
    plain, _ = _render(**keys)
    return np.divide(banded, plain, out=np.zeros_like(banded), where=plain > 0.0)


def test_the_disc_center_shows_the_band_at_the_sub_observer_latitude() -> None:
    """At 30 degrees the disc center shows the bands found 30 degrees north equator-on.

    Seen equator-on, the point 30 degrees north on the central meridian lies
    sin(30 deg) = 0.5 of a radius, 20 px, from the center toward +v.
    """
    turned = _texture_factor(sub_observer_lat_deg=30.0)
    equator_on = _texture_factor()
    assert float(turned[50, 50]) == pytest.approx(float(equator_on[70, 50]), abs=1e-12)


def test_the_bands_differ_between_the_disc_center_and_30_degrees_north() -> None:
    """The banded texture differs between the two latitudes the test above compares."""
    equator_on = _texture_factor()
    assert abs(float(equator_on[50, 50]) - float(equator_on[70, 50])) > 0.05


def test_the_inventory_reports_the_foreshortened_outline() -> None:
    """A body flattened along its pole and turned 60 degrees spans the rows it draws.

    The pole is 10 px and the equator 20 px, so the outline reaches
    sqrt((10 cos 60)**2 + (20 sin 60)**2) = 18.03 px along the pole.
    """
    img, info = _render(semi_a_km=10.0, sub_observer_lat_deg=60.0)
    drawn_rows = int(np.count_nonzero(np.any(img > 0.0, axis=1)))
    assert abs(info['inventory']['v_pixel_size'] - drawn_rows) <= 1.0


def test_a_turned_hazy_sphere_renders_as_it_does_equator_on() -> None:
    """The haze turns with the body, so a hazy sphere's image and halo do not change."""
    haze = {'scale_height_km': 4.0, 'tau_ref': 2.0, 'g': 0.5}
    turned, _ = _render(atmosphere=dict(haze), sub_observer_lat_deg=40.0)
    equator_on, _ = _render(atmosphere=dict(haze))
    np.testing.assert_allclose(turned, equator_on, rtol=0.0, atol=1e-12)


def test_the_image_and_the_navigators_prediction_share_the_turned_outline() -> None:
    """A turned triaxial body covers the same pixels in the image and the prediction.

    Most of the disc is night at this phase, which both sides still count.
    """
    body = disc_body(
        _CENTER,
        _CENTER,
        _RADIUS,
        semi_a_km=25.0,
        semi_c_km=45.0,
        rotation_z=30.0,
        sub_observer_lat_deg=40.0,
    )
    img = np.zeros((_SIZE, _SIZE), dtype=np.float64)
    image_mask, _info = render_single_body(
        img,
        lit_body(body, illumination_angle=0.0, phase_angle=120.0),
        0.0,
        shift_u=0.0,
        body_streams_seed=7,
        grid=RenderGrid(img.shape),
    )
    predicted = predicted_silhouette(
        parse_body({'range_km': 1.0, **body}),
        (_SIZE, _SIZE),
        km_per_pixel=1.0,
    )
    np.testing.assert_array_equal(image_mask, predicted)


def test_the_haze_column_at_the_north_limb_lies_below_the_pole() -> None:
    """On a sphere turned 30 degrees, the limb's northernmost column is at latitude 60.

    The north pole tips toward the observer, so it leaves the limb, and the limb
    point on the pole's side lies 30 degrees short of it.
    """
    tilt = math.radians(30.0)
    geometry = EllipsoidGeometry(
        semi_a=20.0, semi_b=20.0, semi_c=20.0, cos_lat=math.cos(tilt), sin_lat=math.sin(tilt)
    )
    sin_latitude = haze_geometry.column_latitude_sine(
        np.array([24.0]), np.array([0.0]), np.array([(24.0 / 20.0) ** 2]), geometry=geometry
    )
    assert float(sin_latitude[0]) == pytest.approx(math.cos(tilt), abs=1e-12)


def test_the_on_disc_haze_reads_the_turned_surfaces_incidence() -> None:
    """The haze's surface incidence on a turned oblate body matches the disc's normals."""
    projection = project_ellipsoid(
        (80, 80), (40.0, 40.0), 18.0, semi_b_px=30.0, semi_c_px=30.0, sub_observer_lat=0.8
    )
    on_disc = projection.ellipse_dist_sq < 0.9
    light_v, light_u, light_z = illumination_vector(illumination_angle=0.4, phase_angle=0.7)
    _emission, incidence = haze_geometry.disc_cosines(
        projection.v_rot[on_disc],
        projection.u_rot[on_disc],
        projection.ellipse_dist_sq[on_disc],
        geometry=projection.geometry,
        cos_rz=projection.cos_rz,
        sin_rz=projection.sin_rz,
        illum_v=light_v,
        illum_u=light_u,
        illum_z=light_z,
    )
    normal_v, normal_u, normal_z = ellipsoid_image_normals(projection)
    expected = (normal_v * light_v + normal_u * light_u + normal_z * light_z)[on_disc]
    np.testing.assert_allclose(incidence, expected, rtol=0.0, atol=1e-12)


def test_the_on_disc_haze_emission_matches_its_incidence_at_phase_zero() -> None:
    """At phase 0 the emission and incidence cosines agree on a strongly oblate body.

    The body is three times wider than it is tall, so the emission cosine of a sphere
    with the same outline would differ from the normal's by up to about 0.3.
    """
    projection = project_ellipsoid((140, 140), (70.0, 70.0), 20.0, semi_b_px=60.0, semi_c_px=60.0)
    on_disc = projection.ellipse_dist_sq < 0.99
    light_v, light_u, light_z = illumination_vector(illumination_angle=0.4, phase_angle=0.0)
    emission, incidence = haze_geometry.disc_cosines(
        projection.v_rot[on_disc],
        projection.u_rot[on_disc],
        projection.ellipse_dist_sq[on_disc],
        geometry=projection.geometry,
        cos_rz=projection.cos_rz,
        sin_rz=projection.sin_rz,
        illum_v=light_v,
        illum_u=light_u,
        illum_z=light_z,
    )
    np.testing.assert_allclose(emission, incidence, rtol=0.0, atol=1e-12)


def test_a_scaled_oblate_body_covering_some_pixels_matches_them_at_phase_zero() -> None:
    """At phase 0 a scaled oblate body's emission and incidence agree on the pixels it covers.

    The body scaled by 1.2 covers part of a ring of pixels just outside the body's own
    outline; those pixels take the scaled surface's cosines and the rest take the limb's.
    """
    projection = project_ellipsoid((140, 140), (70.0, 70.0), 20.0, semi_b_px=60.0, semi_c_px=60.0)
    ring = (projection.ellipse_dist_sq >= 1.0) & (projection.ellipse_dist_sq < 1.6)
    light_v, light_u, light_z = illumination_vector(illumination_angle=0.4, phase_angle=0.0)
    emission, incidence = haze_geometry.scaled_body_cosines(
        projection.v_rot[ring],
        projection.u_rot[ring],
        projection.ellipse_dist_sq[ring],
        scale=1.2,
        limb_incidence=np.full(int(ring.sum()), -1.0),
        geometry=projection.geometry,
        cos_rz=projection.cos_rz,
        sin_rz=projection.sin_rz,
        illum_v=light_v,
        illum_u=light_u,
        illum_z=light_z,
    )
    covered = projection.ellipse_dist_sq[ring] < 1.44
    np.testing.assert_allclose(emission[covered], incidence[covered], rtol=0.0, atol=1e-12)


def test_the_incidence_on_a_turned_triaxial_body_is_continuous_across_the_scaled_outline() -> None:
    """Just inside and just outside a scaled outline the incidence cosines agree.

    The body is triaxial, turned in the image and tipped to a sub-observer latitude.
    Inside the scaled outline the incidence comes from the scaled surface's normal and
    outside it from the limb, so they meet only if the limb's normal is the surface's.
    The outline's radial direction would differ from it by up to 0.6 in cosine.
    """
    geometry = EllipsoidGeometry(
        semi_a=20.0, semi_b=60.0, semi_c=45.0, cos_lat=math.cos(0.5), sin_lat=math.sin(0.5)
    )
    rotation, scale = 0.3, 1.3
    cos_rz, sin_rz = math.cos(rotation), math.sin(rotation)
    semi_a_outline = math.hypot(20.0 * geometry.cos_lat, 45.0 * geometry.sin_lat)
    angles = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
    light_v, light_u, light_z = illumination_vector(illumination_angle=0.4, phase_angle=1.2)

    def incidence(stretch: float) -> NDArrayFloatType:
        """The incidence cosine at the scaled outline's points moved out by ``stretch``."""
        v_rot = scale * stretch * semi_a_outline * np.cos(angles)
        u_rot = scale * stretch * 60.0 * np.sin(angles)
        e2 = (v_rot / semi_a_outline) ** 2 + (u_rot / 60.0) ** 2
        limb = haze_geometry.limb_incidence(
            v_rot * cos_rz + u_rot * sin_rz,
            -v_rot * sin_rz + u_rot * cos_rz,
            v_rot,
            u_rot,
            e2,
            geometry=geometry,
            cos_rz=cos_rz,
            sin_rz=sin_rz,
            illum_v=light_v,
            illum_u=light_u,
        )
        _emission, mu0 = haze_geometry.scaled_body_cosines(
            v_rot,
            u_rot,
            e2,
            scale=scale,
            limb_incidence=limb,
            geometry=geometry,
            cos_rz=cos_rz,
            sin_rz=sin_rz,
            illum_v=light_v,
            illum_u=light_u,
            illum_z=light_z,
        )
        return mu0

    np.testing.assert_allclose(incidence(1.0 - 1e-10), incidence(1.0 + 1e-10), rtol=0.0, atol=1e-4)


def test_a_pixel_inside_a_turned_body_takes_the_limb_incidence_at_its_azimuth() -> None:
    """Halfway in from the outline a pixel has the incidence of the outline point beyond it."""
    projection = project_ellipsoid(
        (140, 140), (70.0, 70.0), 20.0, semi_b_px=60.0, semi_c_px=45.0, sub_observer_lat=0.5
    )
    angles = np.linspace(0.0, 2.0 * math.pi, 12, endpoint=False)
    light_v, light_u, _light_z = illumination_vector(illumination_angle=0.4, phase_angle=1.2)

    def incidence(fraction: float) -> NDArrayFloatType:
        """The limb incidence at the outline's points moved in to ``fraction`` of it."""
        v_rot = fraction * projection.semi_a_outline * np.cos(angles)
        u_rot = fraction * 60.0 * np.sin(angles)
        return haze_geometry.limb_incidence(
            v_rot,
            u_rot,
            v_rot,
            u_rot,
            np.full(angles.shape, fraction * fraction),
            geometry=projection.geometry,
            cos_rz=1.0,
            sin_rz=0.0,
            illum_v=light_v,
            illum_u=light_u,
        )

    np.testing.assert_allclose(incidence(0.5), incidence(1.0), rtol=0.0, atol=1e-12)


def test_faint_relief_on_a_turned_body_shades_like_the_smooth_body() -> None:
    """Relief a millionth of the radius high changes no pixel of a turned body by 1e-4.

    The relief's normals and its sun are turned with the body, so they match the
    smooth body's to within the relief's own slope.  The body shades Lambert, the law
    the bound was measured on.  Under the Lommel-Seeliger law the same relief changes
    two pixels by up to 2.7e-4.
    """
    keys = {
        'photometric_law': 'lambert',
        'semi_a_km': 25.0,
        'semi_c_km': 45.0,
        'sub_observer_lat_deg': 35.0,
        'anti_aliasing': 1.0,
    }
    smooth = _render_lit(**keys)
    faint = _render_lit(limb_relief_rms=1e-6, limb_relief_corr_deg=15.0, **keys)
    np.testing.assert_allclose(faint, smooth, rtol=0.0, atol=1e-4)


def _render_lit(**keys: Any) -> NDArrayFloatType:
    """Render one body at the frame center, lit as the keys set.

    Parameters:
        **keys: The body keys beyond its center and radius.

    Returns:
        The image.
    """
    body = {**disc_body(_CENTER, _CENTER, _RADIUS), **keys}
    img = np.zeros((_SIZE, _SIZE), dtype=np.float64)
    render_single_body(
        img,
        lit_body(body, illumination_angle=120.0, phase_angle=50.0),
        0.0,
        shift_u=0.0,
        body_streams_seed=7,
        grid=RenderGrid(img.shape),
    )
    return img


def test_the_haze_box_gathers_an_edited_mask_afresh() -> None:
    """A mask edited in place after one gather gathers its new pixels."""
    geometry = EllipsoidGeometry(
        semi_a=_RADIUS, semi_b=_RADIUS, semi_c=_RADIUS, cos_lat=1.0, sin_lat=0.0
    )
    box = haze_geometry.HazeBox.around(
        (_SIZE, _SIZE),
        center_v=_CENTER,
        center_u=_CENTER,
        geometry=geometry,
        rotation_z=0.0,
        semi_a_outline=_RADIUS,
        e_outer=1.1,
        illumination=illumination_vector(illumination_angle=0.0, phase_angle=0.5),
    )
    assert box is not None
    pixels = np.zeros(box.e2.shape, dtype=np.bool_)
    pixels[0, 0] = True
    box.gather(pixels)
    pixels[1, 1] = True
    assert box.gather(pixels)[2].size == 2


def test_the_perspective_haze_column_latitude_is_continuous_across_the_limb() -> None:
    """The latitude of the haze column does not jump where the line of sight leaves the disc.

    A radius-40 sphere at focal length 80 is turned 60 degrees toward the observer.  Along
    the row through its center, the limb's latitude sine is 0.5 sin 60 degrees, about 0.433,
    and the pixels past the limb keep that value in place of the orthographic limb's 0.
    """
    tilt = math.radians(60.0)
    geometry = EllipsoidGeometry(
        semi_a=40.0, semi_b=40.0, semi_c=40.0, cos_lat=math.cos(tilt), sin_lat=math.sin(tilt)
    )
    box = haze_geometry.HazeBox(
        slice(0, 200),
        slice(0, 200),
        center_v=100.5,
        center_u=100.5,
        geometry=geometry,
        rotation_z=0.0,
        semi_a_outline=40.0,
        e_outer=1.5,
        illumination=illumination_vector(illumination_angle=0.0, phase_angle=0.5),
        view=BodyView(80.0),
    )
    row = box.column_latitude_sine()[100, 100:160]
    assert float(np.max(np.abs(np.diff(row)))) < 0.1
    assert float(row[-1]) == pytest.approx(0.5 * math.sin(tilt), abs=1e-6)


def _triaxial(semi_b_px: float, semi_c_px: float, **keys: Any) -> tuple[Any, NDArrayFloatType]:
    """A lit triaxial body's coverage mask and image, its pole along v.

    Parameters:
        semi_b_px: Semi-axis b, across the image when the body is not turned.
        semi_c_px: Semi-axis c, toward the observer when the body is not turned.
        **keys: Further body keys.

    Returns:
        The mask and the image.
    """
    body = disc_body(
        _CENTER, _CENTER, _RADIUS, semi_a_km=20.0, semi_b_km=semi_b_px, semi_c_km=semi_c_px, **keys
    )
    img = np.zeros((_SIZE, _SIZE), dtype=np.float64)
    mask, _info = render_single_body(
        img,
        lit_body(body, illumination_angle=60.0, phase_angle=50.0),
        0.0,
        shift_u=0.0,
        body_streams_seed=7,
        grid=RenderGrid(img.shape),
    )
    return mask, img


def test_a_triaxial_body_turned_a_quarter_about_its_pole_shows_semi_axis_c() -> None:
    """Turned about the pole by 90 degrees, the body covers what the swapped body covers.

    The turn brings semi-axis b toward the observer, so the body shows semi-axis c across,
    as an unturned body with the two equatorial semi-axes exchanged does.
    """
    turned_mask, _ = _triaxial(36.0, 16.0, sub_observer_lon_deg=90.0)
    swapped_mask, _ = _triaxial(16.0, 36.0)
    np.testing.assert_array_equal(turned_mask, swapped_mask)


def test_a_triaxial_body_turned_a_quarter_about_its_pole_is_lit_as_the_swapped_body() -> None:
    """The turned body's surface faces where the swapped body's does, so it is lit alike."""
    _, turned = _triaxial(36.0, 16.0, sub_observer_lon_deg=90.0)
    _, swapped = _triaxial(16.0, 36.0)
    np.testing.assert_allclose(turned, swapped, rtol=1.0e-9, atol=1.0e-12)


def test_an_unturned_triaxial_body_differs_from_the_swapped_body() -> None:
    """Without the turn the body shows semi-axis b across, so the two masks differ."""
    plain_mask, _ = _triaxial(36.0, 16.0)
    swapped_mask, _ = _triaxial(16.0, 36.0)
    assert not np.array_equal(plain_mask, swapped_mask)


def test_a_turn_of_zero_about_the_pole_draws_the_body_unturned() -> None:
    """Writing the default longitude draws the same pixels as leaving it out."""
    keys: dict[str, Any] = {
        'semi_a_km': 25.0,
        'semi_c_km': 45.0,
        'rotation_z': 30.0,
        'sub_observer_lat_deg': 40.0,
    }
    plain, _ = _render(**keys)
    turned, _ = _render(sub_observer_lon_deg=0.0, **keys)
    np.testing.assert_array_equal(turned, plain)


def test_the_image_and_the_navigators_prediction_share_a_pole_turned_outline() -> None:
    """A body turned about its pole covers the same pixels in the image and the prediction."""
    body = disc_body(
        _CENTER,
        _CENTER,
        _RADIUS,
        semi_a_km=25.0,
        semi_c_km=18.0,
        rotation_z=30.0,
        sub_observer_lat_deg=25.0,
        sub_observer_lon_deg=50.0,
    )
    img = np.zeros((_SIZE, _SIZE), dtype=np.float64)
    image_mask, _info = render_single_body(
        img,
        lit_body(body, illumination_angle=0.0, phase_angle=60.0),
        0.0,
        shift_u=0.0,
        body_streams_seed=7,
        grid=RenderGrid(img.shape),
    )
    predicted = predicted_silhouette(
        parse_body({'range_km': 1.0, **body}),
        (_SIZE, _SIZE),
        km_per_pixel=1.0,
    )
    np.testing.assert_array_equal(image_mask, predicted)


@pytest.mark.parametrize(('lat_deg', 'lon_deg'), [(0.0, 90.0), (25.0, 40.0), (-60.0, 130.0)])
def test_a_pole_turned_body_shows_the_surface_point_on_each_pixels_line(
    lat_deg: float, lon_deg: float
) -> None:
    """Each pixel inside the outline sees the near point where its line meets the ellipsoid.

    The point is found independently by solving the line's quadratic in the frame the pole
    turn and the tilt give, before the outline's own turn.
    """
    semi = (30.0, 40.0, 20.0)
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    geometry, psi = oriented_geometry(*semi, sub_observer_lat=lat, sub_observer_lon=lon)
    tilt = np.array(
        [[math.cos(lat), 0.0, -math.sin(lat)], [0.0, 1.0, 0.0], [math.sin(lat), 0.0, math.cos(lat)]]
    )
    spin = np.array(
        [[1.0, 0.0, 0.0], [0.0, math.cos(lon), -math.sin(lon)], [0.0, math.sin(lon), math.cos(lon)]]
    )
    pole_frame = tilt @ spin
    quadric = pole_frame @ np.diag([value**-2 for value in semi]) @ pole_frame.T
    points = np.random.default_rng(1).uniform(-45.0, 45.0, size=(4000, 2))
    discriminant = (points @ quadric[:2, 2]) ** 2 - quadric[2, 2] * (
        np.einsum('ni,ij,nj->n', points, quadric[:2, :2], points) - 1.0
    )
    outline_turn = np.array([[math.cos(psi), -math.sin(psi)], [math.sin(psi), math.cos(psi)]])
    turned = points @ outline_turn.T
    outline_a, outline_b = geometry.outline_semi_axes
    dist_sq = (turned[:, 0] / outline_a) ** 2 + (turned[:, 1] / outline_b) ** 2
    inside = discriminant > 1.0e-9
    x, y, z = surface_unit_coords(
        turned[inside, 0], turned[inside, 1], dist_sq[inside], geometry=geometry
    )
    depth = (-(points[inside] @ quadric[:2, 2]) + np.sqrt(discriminant[inside])) / quadric[2, 2]
    seen = np.stack([x * semi[0], y * semi[1], z * semi[2]], axis=-1) @ pole_frame.T
    np.testing.assert_allclose(seen[:, 2], depth, atol=1.0e-9)


@pytest.mark.parametrize(('lat_deg', 'lon_deg'), [(0.0, 90.0), (25.0, 40.0), (-60.0, 130.0)])
def test_a_pole_turned_outline_holds_exactly_the_pixels_whose_lines_meet_the_body(
    lat_deg: float, lon_deg: float
) -> None:
    """The outline the turned frame draws is the set of lines that meet the ellipsoid."""
    semi = (30.0, 40.0, 20.0)
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    geometry, psi = oriented_geometry(*semi, sub_observer_lat=lat, sub_observer_lon=lon)
    points = np.random.default_rng(2).uniform(-45.0, 45.0, size=(4000, 3))
    points[:, 2] = 0.0
    # A line toward the observer meets the body when some depth puts it inside.
    first, second, _ = (points[:, 0], points[:, 1], points[:, 2])
    turned_first = math.cos(psi) * first - math.sin(psi) * second
    turned_second = math.sin(psi) * first + math.cos(psi) * second
    k_first, k_second, k_toward = geometry.sight_terms()
    depth = -(k_first * turned_first + k_second * turned_second) / k_toward
    x, y, z = geometry.to_body(turned_first, turned_second, depth)
    meets = (x / semi[0]) ** 2 + (y / semi[1]) ** 2 + (z / semi[2]) ** 2 < 1.0
    outline_a, outline_b = geometry.outline_semi_axes
    inside = (turned_first / outline_a) ** 2 + (turned_second / outline_b) ** 2 < 1.0
    np.testing.assert_array_equal(inside, meets)


def test_a_far_camera_sees_a_pole_turned_body_as_the_orthographic_view_does() -> None:
    """In perspective from far off, a turned body covers the pixels it covers orthographically."""
    keys: dict[str, Any] = {
        'semi_b_px': 62.0,
        'semi_c_px': 48.0,
        'rotation_z': 0.5,
        'sub_observer_lat': 0.3,
        'sub_observer_lon': 0.7,
    }
    far = project_ellipsoid(
        (200, 200), (100.0, 100.0), 55.0, view=BodyView(1.0e7, 120.0, 100.0), **keys
    )
    flat = project_ellipsoid((200, 200), (100.0, 100.0), 55.0, **keys)
    np.testing.assert_array_equal(far.limb_distance_sq < 1.0, flat.limb_distance_sq < 1.0)
