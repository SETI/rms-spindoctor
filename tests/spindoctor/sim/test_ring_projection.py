"""The shared ring-plane projection helpers: exact forms and identities.

Pins the normative opening-angle projection: the du/dv equations as written,
the longitude-frame convention (ring-plane longitude from the ascending node,
with the node angle entering only the final sky rotation), the flat-ring
regression identity at |B| = 90, and the line-of-sight depth convention
(nearest point at lam = 270 deg for B = 30, node = 0; ansae at zero depth).  The
perspective view is checked for its own identities and, on a real Cassini frame,
against the ring geometry oops computes.
"""

import math
import os
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
from oops.backplane import Backplane
from oops.fov import FlatFOV
from scipy.optimize import minimize_scalar

from spindoctor.obs.obs_inst_cassini_iss import ObsCassiniISS
from spindoctor.sim.shared.ring_projection import (
    RingProjection,
    ring_los_depth,
    ring_plane_from_sky,
    ring_radial_scale,
    ring_sky_from_plane,
    ring_view_cosine,
)
from spindoctor.support.types import NDArrayFloatType


def _arr(*values: float) -> NDArrayFloatType:
    """A float64 array literal for scalar-style geometry probes."""
    return np.asarray(values, dtype=np.float64)


def test_projection_matches_the_normative_equations() -> None:
    """dv/du reproduce the written forms at a generic (r, lam, B, node)."""
    r = 40.0
    lam = math.radians(35.0)
    b_obs = 25.0
    node = 55.0
    dv, du = ring_sky_from_plane(_arr(r), _arr(lam), projection=RingProjection(b_obs, node))
    x = r * math.cos(lam)
    y = r * math.sin(lam)
    sin_b = math.sin(math.radians(b_obs))
    node_rad = math.radians(node)
    assert du[0] == pytest.approx(x * math.cos(node_rad) - y * sin_b * math.sin(node_rad))
    assert dv[0] == pytest.approx(-(x * math.sin(node_rad) + y * sin_b * math.cos(node_rad)))


def test_node_line_point_is_not_foreshortened() -> None:
    """A point at lam = 0 lands along the node direction independent of B.

    This is the longitude-frame arbiter: lam lives in the ring plane and the
    node angle enters only the sky rotation, so the ascending-node point
    (lam = 0) projects to the node's sky position angle at full radius for
    every opening angle.
    """
    r = 25.0
    node = 40.0
    node_rad = math.radians(node)
    for b_obs in (10.0, 30.0, 90.0):
        dv, du = ring_sky_from_plane(_arr(r), _arr(0.0), projection=RingProjection(b_obs, node))
        assert du[0] == pytest.approx(r * math.cos(node_rad))
        assert dv[0] == pytest.approx(-r * math.sin(node_rad))


def test_round_trip_recovers_ring_plane_coordinates() -> None:
    """plane -> sky -> plane is the identity for a spread of points."""
    rng = np.random.default_rng(11)
    r = rng.uniform(5.0, 80.0, size=64)
    lam = rng.uniform(0.0, 2.0 * math.pi, size=64)
    dv, du = ring_sky_from_plane(r, lam, projection=RingProjection(27.0, 73.0))
    r_back, lam_back, _x, _y = ring_plane_from_sky(dv, du, projection=RingProjection(27.0, 73.0))
    np.testing.assert_allclose(r_back, r, rtol=1e-12)
    np.testing.assert_allclose(lam_back, lam, rtol=1e-12)


def test_face_on_projection_reduces_to_sky_plane_circles() -> None:
    """|B| = 90 is today's circle geometry: r equals the sky-plane radius."""
    rng = np.random.default_rng(5)
    dv = rng.uniform(-50.0, 50.0, size=128)
    du = rng.uniform(-50.0, 50.0, size=128)
    for b_obs in (90.0, -90.0):
        r, _lam, _x, _y = ring_plane_from_sky(dv, du, projection=RingProjection(b_obs, 33.0))
        np.testing.assert_allclose(r, np.hypot(dv, du), rtol=1e-12)


def test_edge_on_inverse_projection_raises() -> None:
    """B = 0 is edge-on: the inverse projection does not exist."""
    with pytest.raises(ValueError, match=r'not invertible.*edge-on'):
        ring_plane_from_sky(_arr(1.0), _arr(1.0), projection=RingProjection(0.0, 0.0))


def test_nearest_point_is_lam_270_at_b30_node0() -> None:
    """The pinned depth configuration: B = 30, node = 0.

    The depth maximum (nearest point) sits at lam = 270 deg and the ansae
    (lam = 0 and 180) have zero depth by construction.
    """
    lam = np.radians(np.arange(0.0, 360.0, 1.0))
    r = np.full_like(lam, 50.0)
    dv, du = ring_sky_from_plane(r, lam, projection=RingProjection(30.0, 0.0))
    _r, _lam, x, y = ring_plane_from_sky(dv, du, projection=RingProjection(30.0, 0.0))
    dlos = ring_los_depth(x, y, projection=RingProjection(30.0, 0.0))
    assert int(np.argmax(dlos)) == 270
    assert dlos[0] == pytest.approx(0.0, abs=1e-9)
    assert dlos[180] == pytest.approx(0.0, abs=1e-9)


def test_depth_magnitude_matches_the_written_form() -> None:
    """dlos = -y * cos(B): the nearest point of a radius-r ring is r*cos(B)."""
    dv, du = ring_sky_from_plane(
        _arr(50.0), _arr(math.radians(270.0)), projection=RingProjection(30.0, 0.0)
    )
    _r, _lam, x, y = ring_plane_from_sky(dv, du, projection=RingProjection(30.0, 0.0))
    dlos = ring_los_depth(x, y, projection=RingProjection(30.0, 0.0))
    assert dlos[0] == pytest.approx(50.0 * math.cos(math.radians(30.0)))


def test_radial_scale_is_unity_face_on() -> None:
    """At |B| = 90 ring-plane and sky-plane radial distances coincide."""
    rng = np.random.default_rng(3)
    dv = rng.uniform(-40.0, 40.0, size=32)
    du = rng.uniform(-40.0, 40.0, size=32)
    r, _lam, x, y = ring_plane_from_sky(dv, du, projection=RingProjection(90.0, 0.0))
    scale = ring_radial_scale(r, x, y, projection=RingProjection(90.0, 0.0))
    np.testing.assert_allclose(scale, np.ones_like(scale), rtol=1e-12)


def test_radial_scale_foreshortens_the_minor_axis() -> None:
    """On the projected minor axis the radial scale is 1/sin(B); ansae stay 1."""
    b_obs = 30.0
    view = RingProjection(b_obs, 0.0)
    minor = ring_radial_scale(_arr(50.0), _arr(0.0), _arr(50.0), projection=view)
    ansa = ring_radial_scale(_arr(50.0), _arr(50.0), _arr(0.0), projection=view)
    assert minor[0] == pytest.approx(1.0 / math.sin(math.radians(b_obs)))
    assert ansa[0] == pytest.approx(1.0)


# A perspective view of a ring center off the optical axis, as on a wide-angle frame.
_PERSPECTIVE = RingProjection(27.0, 73.0, distance=5000.0, axis_dv=-300.0, axis_du=420.0)


def _perspective_points() -> tuple[NDArrayFloatType, NDArrayFloatType]:
    """Ring-plane radii and longitudes spread over a perspective frame."""
    rng = np.random.default_rng(17)
    return rng.uniform(100.0, 2000.0, size=64), rng.uniform(0.0, 2.0 * math.pi, size=64)


def test_perspective_round_trip_recovers_the_radius() -> None:
    """plane -> image -> plane returns each radius through the perspective view."""
    r, lam = _perspective_points()
    dv, du = ring_sky_from_plane(r, lam, projection=_PERSPECTIVE)
    r_back, _lam, _x, _y = ring_plane_from_sky(dv, du, projection=_PERSPECTIVE)
    np.testing.assert_allclose(r_back, r, rtol=1e-12)


def test_perspective_round_trip_recovers_the_longitude() -> None:
    """plane -> image -> plane returns each longitude through the perspective view."""
    r, lam = _perspective_points()
    dv, du = ring_sky_from_plane(r, lam, projection=_PERSPECTIVE)
    _r, lam_back, _x, _y = ring_plane_from_sky(dv, du, projection=_PERSPECTIVE)
    np.testing.assert_allclose(np.angle(np.exp(1j * (lam_back - lam))), 0.0, atol=1e-12)


def test_a_distant_centered_perspective_view_is_orthographic() -> None:
    """With the ring center on the axis, a camera 1e9 radii away sees the orthographic image.

    The two images differ by about ``r**2 / distance``, 4e-6 px at these radii.
    """
    r, lam = _perspective_points()
    dv_far, du_far = ring_sky_from_plane(
        r, lam, projection=RingProjection(27.0, 73.0, distance=1.0e12)
    )
    dv, du = ring_sky_from_plane(r, lam, projection=RingProjection(27.0, 73.0))
    assert float(np.max(np.hypot(dv_far - dv, du_far - du))) < 1e-4


def test_perspective_draws_the_near_side_of_a_ring_larger() -> None:
    """A ring's near side spans more pixels across the line of nodes than its far side."""
    view = RingProjection(30.0, 0.0, distance=4000.0)
    dv, _du = ring_sky_from_plane(
        _arr(1000.0, 1000.0), _arr(math.radians(270.0), math.radians(90.0)), projection=view
    )
    assert abs(float(dv[0])) > abs(float(dv[1]))


def test_perspective_node_is_the_line_of_nodes_angle_at_the_ring_center() -> None:
    """Off the axis, a short step along the line of nodes runs along ``node_deg``."""
    dv, du = ring_sky_from_plane(_arr(1e-4), _arr(0.0), projection=_PERSPECTIVE)
    assert math.degrees(math.atan2(-float(dv[0]), float(du[0]))) == pytest.approx(73.0)


def test_perspective_radial_scale_is_the_gradient_of_the_radius() -> None:
    """The radial scale matches a finite difference of the perspective radius map."""
    r, lam = _perspective_points()
    dv, du = ring_sky_from_plane(r, lam, projection=_PERSPECTIVE)
    r0, _lam, x, y = ring_plane_from_sky(dv, du, projection=_PERSPECTIVE)
    step = 1e-4
    r_u, *_ = ring_plane_from_sky(dv, du + step, projection=_PERSPECTIVE)
    r_v, *_ = ring_plane_from_sky(dv + step, du, projection=_PERSPECTIVE)
    gradient = np.hypot((r_u - r0) / step, (r_v - r0) / step)
    scale = ring_radial_scale(r0, x, y, projection=_PERSPECTIVE)
    np.testing.assert_allclose(scale, gradient, rtol=1e-5)


def test_perspective_depth_is_the_camera_distance_less_the_point_distance() -> None:
    """The depth is the camera's distance from the center less its distance from the point."""
    view = RingProjection(30.0, 0.0, distance=4000.0)
    _r, _lam, x, y = ring_plane_from_sky(
        *ring_sky_from_plane(_arr(1000.0), _arr(math.radians(270.0)), projection=view),
        projection=view,
    )
    camera = (0.0, -4000.0 * math.cos(math.radians(30.0)), 4000.0 * math.sin(math.radians(30.0)))
    expected = 4000.0 - math.dist(camera, (0.0, -1000.0, 0.0))
    assert float(ring_los_depth(x, y, projection=view)[0]) == pytest.approx(expected)


@pytest.mark.parametrize('opening_deg', [25.0, -25.0])
def test_perspective_view_cosine_at_the_ring_center_is_the_opening_sine(
    opening_deg: float,
) -> None:
    """The line of sight to the ring center meets the plane at the stated opening angle.

    That holds wherever the ring center sits relative to the optical axis.
    """
    view = RingProjection(opening_deg, 40.0, distance=500.0, axis_dv=-60.0, axis_du=35.0)
    cosine = float(ring_view_cosine(_arr(0.0), _arr(0.0), projection=view)[0])
    assert cosine == pytest.approx(abs(math.sin(math.radians(opening_deg))), rel=1e-12)


def test_perspective_view_cosine_is_larger_on_the_near_side() -> None:
    """A point on the near arm sees the camera more steeply than the far arm's point."""
    view = RingProjection(30.0, 0.0, distance=400.0)
    near, far = ring_view_cosine(_arr(0.0, 0.0), _arr(-100.0, 100.0), projection=view)
    assert near > far


def test_perspective_height_shift_follows_the_line_of_sight() -> None:
    """A raised point shows at the radius ``height_shift`` gives, to first order."""
    view = RingProjection(27.0, 73.0, distance=5000.0)
    p, q = view.height_shift()
    radius, lam, height = 800.0, 0.3, 0.05
    camera = np.array(
        [0.0, -5000.0 * math.cos(math.radians(27.0)), 5000.0 * math.sin(math.radians(27.0))]
    )
    point = np.array([radius * math.cos(lam), radius * math.sin(lam), height])
    # The raised point's line of sight meets the plane where it is seen.
    crossing = camera + (point - camera) * (camera[2] / (camera[2] - height))
    seen = math.hypot(crossing[0], crossing[1])
    assert seen - radius == pytest.approx(height * (p * math.sin(lam) + q * radius), rel=1e-3)


def test_a_pixel_above_the_plane_horizon_maps_to_an_infinite_radius() -> None:
    """A line of sight that never meets the ring plane gives an infinite radius."""
    view = RingProjection(2.0, 0.0, distance=1000.0)
    r, lam, x, y = ring_plane_from_sky(_arr(-200.0), _arr(0.0), projection=view)
    assert float(r[0]) == math.inf
    assert float(lam[0]) == 0.0
    assert float(x[0]) == 0.0
    assert float(y[0]) == 0.0


@pytest.mark.parametrize('radius', [100.0, 200.0], ids=['at the camera', 'behind the camera'])
def test_a_point_at_or_behind_the_camera_does_not_project(radius: float) -> None:
    """A ring-plane point at or behind the camera gets infinite offsets, with finite steps.

    Edge-on from 100 px, the point 100 px out at 270 degrees lies in the camera's own
    plane, and the point 200 px out, 100 px behind the camera, both on the line of sight
    to the ring center.  The pytest configuration turns an invalid floating-point
    operation into an error.
    """
    view = RingProjection(0.0, 0.0, distance=100.0)
    dv, du = ring_sky_from_plane(_arr(radius), _arr(math.radians(270.0)), projection=view)
    assert float(dv[0]) == math.inf
    assert float(du[0]) == math.inf


def test_a_perspective_distance_must_be_positive() -> None:
    """A view refuses a distance that is not positive."""
    with pytest.raises(ValueError, match='perspective distance is positive and finite'):
        RingProjection(30.0, 0.0, distance=0.0)


# A Cassini WAC frame of the main rings seen from 1.1e6 km, where the orthographic
# projection fitted to the ring radii is off by 3.7 px RMS and 17 px at most.
_OOPS_FRAME = 'calibrated/COISS_2xxx/COISS_2045/data/1592116694_1592119143/W1592117070_1_CALIB.IMG'
_OOPS_RADII_KM = (70000.0, 145000.0)
# Measured 0.023 px RMS radially and 0.008 px along the orbit; the remainder is the
# camera's two pixel scales differing by 1.1e-4, where the view has one focal length.
_OOPS_TOLERANCE_PX = 0.1


@dataclass(frozen=True)
class _OopsComparison:
    """Where the simulator's perspective view puts oops's ring points, per sampled pixel.

    Parameters:
        radial_px: The view's ring radius less oops's, in image pixels.
        along_px: The view's longitude less oops's, past one constant offset, as a
            distance along the orbit in ring-plane pixels.
    """

    radial_px: NDArrayFloatType
    along_px: NDArrayFloatType


@pytest.fixture(scope='module')
def oops_comparison() -> _OopsComparison:
    """The simulator's view of W1592117070, built from oops's geometry, against oops.

    oops gives the ring center's pixel, the opening angle toward the observer, the range,
    and the camera's pixel scale; the node angle, the one value without a direct oops
    counterpart, is fitted to oops's ring radii.  The frame's lens distortion is set
    aside, since the simulator draws distortion in its optics stage.
    """
    resources = os.environ.get('OOPS_RESOURCES', '')
    if not resources or not os.environ.get('PDS3_HOLDINGS_DIR'):
        pytest.skip('the oops comparison needs SPICE and the holdings')
    holdings = os.environ['PDS3_HOLDINGS_DIR'].rstrip('/')
    obs = ObsCassiniISS.from_file(f'{holdings}/{_OOPS_FRAME}')
    # The frame's polynomial field of view carries the scale and shape the stubs leave out.
    lens: Any = obs.fov
    obs.fov = FlatFOV(lens.uv_scale, lens.uv_shape)
    backplane = Backplane(obs)
    radius = backplane.ring_radius('saturn:ring')
    radius_km = np.asarray(radius.vals)
    longitude = np.asarray(backplane.ring_longitude('saturn:ring').vals)
    masked = np.broadcast_to(np.asarray(radius.mask), radius_km.shape)
    emission = backplane.ring_center_emission_angle('saturn:ring', pole='prograde')
    opening_deg = 90.0 - math.degrees(float(np.asarray(emission.vals).ravel()[0]))
    range_km = float(np.asarray(backplane.center_distance('saturn').vals).ravel()[0])
    focal = 1.0 / float(np.asarray(lens.uv_scale.vals)[0])
    km_per_pixel = range_km / focal
    center_u, center_v = (float(value) for value in np.asarray(obs.uv_from_path('SATURN').vals))
    size_v, size_u = radius_km.shape

    v_px, u_px = np.mgrid[4:size_v:8, 4:size_u:8]
    on_rings = ~masked[v_px, u_px] & (radius_km[v_px, u_px] > _OOPS_RADII_KM[0])
    on_rings &= radius_km[v_px, u_px] < _OOPS_RADII_KM[1]
    v_px, u_px = v_px[on_rings], u_px[on_rings]
    oops_r = radius_km[v_px, u_px] / km_per_pixel
    oops_lon = longitude[v_px, u_px]

    def view(node_deg: float) -> RingProjection:
        """The simulator's view of the frame for a node angle."""
        return RingProjection(
            opening_deg,
            node_deg,
            distance=focal,
            axis_dv=center_v - size_v / 2.0,
            axis_du=center_u - size_u / 2.0,
        )

    def radial(node_deg: float) -> tuple[NDArrayFloatType, NDArrayFloatType]:
        """The radial residual in image pixels and the longitudes for a node angle."""
        projection = view(node_deg)
        r, lam, x, y = ring_plane_from_sky(
            v_px + 0.5 - center_v, u_px + 0.5 - center_u, projection=projection
        )
        scale = ring_radial_scale(r, x, y, projection=projection)
        return (r - oops_r) / scale, lam

    def cost(node_deg: float) -> float:
        """The sum of squared radial residuals for a node angle."""
        return float(np.sum(radial(node_deg)[0] ** 2))

    start = min(np.arange(0.0, 360.0, 1.0), key=cost)
    node = minimize_scalar(cost, bounds=(start - 1.0, start + 1.0), method='bounded').x
    radial_px, lam = radial(float(node))
    turn = np.angle(np.exp(1j * (lam - oops_lon)))
    offset = math.atan2(float(np.mean(np.sin(turn))), float(np.mean(np.cos(turn))))
    along_px = np.angle(np.exp(1j * (turn - offset))) * oops_r
    return _OopsComparison(radial_px=radial_px, along_px=along_px)


@pytest.mark.integration
def test_perspective_view_places_ring_radii_as_oops_does(oops_comparison: _OopsComparison) -> None:
    """On W1592117070 the view's ring radii match oops's to a small fraction of a pixel."""
    rms = math.sqrt(float(np.mean(oops_comparison.radial_px**2)))
    assert rms < _OOPS_TOLERANCE_PX


@pytest.mark.integration
def test_perspective_view_places_ring_longitudes_as_oops_does(
    oops_comparison: _OopsComparison,
) -> None:
    """On W1592117070 the view's longitudes run with oops's, past one constant offset."""
    rms = math.sqrt(float(np.mean(oops_comparison.along_px**2)))
    assert rms < _OOPS_TOLERANCE_PX


@pytest.mark.parametrize('distance', [None, 1000.0])
def test_an_infinite_radius_has_a_radial_scale_of_one(distance: float | None) -> None:
    """An off-plane (infinite) radius takes the fallback scale of 1, as a zero one does."""
    view = RingProjection(30.0, 0.0, distance=distance)
    scale = ring_radial_scale(_arr(math.inf), _arr(0.0), _arr(0.0), projection=view)
    assert float(scale[0]) == 1.0
