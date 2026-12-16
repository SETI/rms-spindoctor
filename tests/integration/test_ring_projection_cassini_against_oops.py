"""The simulator's perspective ring and body views against oops, on a real Cassini frame.

The simulator writes its own perspective projection of the ring plane.  Built from the
geometry oops gives for W1592117070 (the ring center's pixel, the opening angle, the
range, and the pixel scale) with only the node angle fitted, the view has to place the
frame's ring radii and longitudes where oops's backplanes put them.  The comparison
reads the frame from the PDS3 holdings and its geometry from SPICE.

The same frame carries Saturn 5 degrees off the optical axis.  The simulator's ellipsoid
body is built from oops's range, opening angle, and pole.  It has to draw Saturn's disc
where oops's ``where_intercepted`` puts it.  The orthographic drawing about the body's
center does not.
"""

import math
import os
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

pytestmark = pytest.mark.integration

if not os.environ.get('OOPS_RESOURCES') or not os.environ.get('PDS3_HOLDINGS_DIR'):
    pytest.skip(
        'the oops comparison needs SPICE and the holdings; set OOPS_RESOURCES and '
        'PDS3_HOLDINGS_DIR',
        allow_module_level=True,
    )

import oops  # noqa: E402  (guarded import)
from oops.backplane import Backplane  # noqa: E402  (guarded import)
from oops.fov import FlatFOV  # noqa: E402  (guarded import)
from scipy.ndimage import binary_erosion  # noqa: E402  (guarded import)
from scipy.optimize import minimize_scalar  # noqa: E402  (guarded import)
from scipy.spatial import cKDTree  # noqa: E402  (guarded import)

from spindoctor.obs.obs_inst_cassini_iss import ObsCassiniISS  # noqa: E402  (guarded import)
from spindoctor.sim.shared.body_view import BodyView, sight_turn  # noqa: E402  (guarded import)
from spindoctor.sim.shared.ellipsoid import project_ellipsoid  # noqa: E402  (guarded import)
from spindoctor.sim.shared.ring_projection import (  # noqa: E402  (guarded import)
    RingProjection,
    ring_plane_from_sky,
    ring_radial_scale,
)
from spindoctor.support.types import NDArrayFloatType  # noqa: E402  (guarded import)

# A Cassini WAC frame of the main rings seen from 1.1e6 km, where the orthographic
# projection fitted to the ring radii is off by 3.7 px RMS and 17 px at most.
_OOPS_FRAME = 'calibrated/COISS_2xxx/COISS_2045/data/1592116694_1592119143/W1592117070_1_CALIB.IMG'
_OOPS_RADII_KM = (70000.0, 145000.0)
# Measured 0.023 px RMS radially and 0.008 px along the orbit; the remainder is the
# camera's two pixel scales differing by 1.1e-4, where the view has one focal length.
_OOPS_TOLERANCE_PX = 0.1
# The node fitted to the ring radii is 357.508 degrees and the one derived from oops's
# pole, observer, and field of view is 357.510, which is 0.0014 degrees apart.
_NODE_TOLERANCE_DEG = 0.02
# The view's longitude is measured from the line of nodes, with the observer toward -y, so
# the observer's longitude is -90 degrees there; oops's 'obs' reference puts it at 0.
# Measured offset: -89.9991 degrees.
_OBSERVER_LONGITUDE_DEG = -90.0
_LONGITUDE_TOLERANCE_DEG = 0.02


@dataclass(frozen=True)
class _OopsComparison:
    """Where the simulator's perspective view puts oops's ring points, per sampled pixel.

    Parameters:
        radial_px: The view's ring radius less oops's, in image pixels.
        along_px: The view's longitude less oops's, past one constant offset, as a
            distance along the orbit in ring-plane pixels.
        node_fitted_deg: The node angle fitted to oops's ring radii, in degrees.
        node_derived_deg: The node angle computed from oops's geometry alone, in degrees.
        longitude_offset_deg: The constant offset of the view's longitude from oops's
            sub-observer longitude, in degrees.
    """

    radial_px: NDArrayFloatType
    along_px: NDArrayFloatType
    node_fitted_deg: float
    node_derived_deg: float
    longitude_offset_deg: float


@dataclass(frozen=True)
class _Frame:
    """The oops observation of W1592117070 and the geometry both comparisons share.

    Parameters:
        obs: The observation, its field of view flattened to the frame's pixel scale.
        backplane: The observation's backplanes.
        opening_deg: The opening angle of the ring plane toward the observer, in degrees.
        focal: The camera's focal length, in pixels.
        km_per_pixel: The pixel scale at Saturn, in kilometers.
        center_u: The u of Saturn's center, in pixels.
        center_v: The v of Saturn's center, in pixels.
    """

    obs: ObsCassiniISS
    backplane: Backplane
    opening_deg: float
    focal: float
    km_per_pixel: float
    center_u: float
    center_v: float


def _load_frame() -> _Frame:
    """Read W1592117070 from the holdings and take the geometry that oops gives it.

    The frame's polynomial field of view carries the scale and shape the stubs leave out.
    It is replaced by a flat one, since the simulator draws distortion in its optics stage.
    """
    holdings = os.environ['PDS3_HOLDINGS_DIR'].rstrip('/')
    obs = ObsCassiniISS.from_file(f'{holdings}/{_OOPS_FRAME}')
    lens: Any = obs.fov
    obs.fov = FlatFOV(lens.uv_scale, lens.uv_shape)
    backplane = Backplane(obs)
    emission = backplane.ring_center_emission_angle('saturn:ring', pole='prograde')
    opening_deg = 90.0 - math.degrees(float(np.asarray(emission.vals).ravel()[0]))
    range_km = float(np.asarray(backplane.center_distance('saturn').vals).ravel()[0])
    focal = 1.0 / float(np.asarray(lens.uv_scale.vals)[0])
    center_u, center_v = (float(value) for value in np.asarray(obs.uv_from_path('SATURN').vals))
    return _Frame(obs, backplane, opening_deg, focal, range_km / focal, center_u, center_v)


def _derived_node_deg(obs: ObsCassiniISS) -> float:
    """The image position angle of the line of nodes at the ring center, from oops alone.

    The line of nodes is the ring-plane direction perpendicular to the line of sight to the
    ring center, toward the ascending node.  With ``o`` the observer's direction from the
    ring center and ``z`` the plane's pole, ``y`` is the in-plane direction away from the
    observer, ``-(o - (o.z) z)`` normalized, and ``x = y cross z``.  The pole is Saturn's
    from oops's frame, the observer's place comes from oops's path, and oops's field of
    view carries the direction to a pixel.  The angle is counterclockwise from ``+u``
    toward ``-v``.
    """
    time = obs.midtime
    saturn = oops.Path.as_path('SATURN')
    to_observer = np.asarray(
        oops.Path.as_path(obs.path).wrt(saturn, 'J2000').event_at_time(time).pos.vals, dtype=float
    ).ravel()
    to_observer = to_observer / np.linalg.norm(to_observer)
    pole = np.asarray(
        oops.Frame.as_frame('IAU_SATURN').wrt('J2000').transform_at_time(time).matrix.vals,
        dtype=float,
    ).reshape(3, 3)[2]
    away = -(to_observer - float(to_observer @ pole) * pole)
    node_axis = np.cross(away / np.linalg.norm(away), pole)

    def pixel(direction: NDArrayFloatType) -> NDArrayFloatType:
        """The (u, v) pixel of a J2000 direction from the camera."""
        ra = math.atan2(direction[1], direction[0])
        dec = math.asin(direction[2] / np.linalg.norm(direction))
        return np.asarray(obs.uv_from_ra_and_dec(ra, dec).vals, dtype=float).ravel()

    step = 1.0e-3
    du, dv = pixel(-to_observer + step * node_axis) - pixel(-to_observer - step * node_axis)
    return math.degrees(math.atan2(-dv, du)) % 360.0


@pytest.fixture(scope='module')
def oops_comparison() -> _OopsComparison:
    """The simulator's view of W1592117070, built from oops's geometry, against oops.

    oops gives the ring center's pixel, the opening angle toward the observer, the range,
    and the camera's pixel scale; the node angle, the one value without a direct oops
    counterpart, is fitted to oops's ring radii.  The frame's lens distortion is set
    aside, since the simulator draws distortion in its optics stage.
    """
    frame = _load_frame()
    obs, backplane, focal = frame.obs, frame.backplane, frame.focal
    opening_deg, km_per_pixel = frame.opening_deg, frame.km_per_pixel
    center_u, center_v = frame.center_u, frame.center_v
    radius = backplane.ring_radius('saturn:ring')
    radius_km = np.asarray(radius.vals)
    longitude = np.asarray(backplane.ring_longitude('saturn:ring', reference='obs').vals)
    masked = np.broadcast_to(np.asarray(radius.mask), radius_km.shape)
    size_v, size_u = radius_km.shape
    node_derived = _derived_node_deg(obs)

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
    return _OopsComparison(
        radial_px=radial_px,
        along_px=along_px,
        node_fitted_deg=float(node) % 360.0,
        node_derived_deg=node_derived,
        longitude_offset_deg=math.degrees(offset),
    )


def test_perspective_view_places_ring_radii_as_oops_does(oops_comparison: _OopsComparison) -> None:
    """On W1592117070 the view's ring radii match oops's to a small fraction of a pixel."""
    rms = math.sqrt(float(np.mean(oops_comparison.radial_px**2)))
    assert rms < _OOPS_TOLERANCE_PX


def test_perspective_view_places_ring_longitudes_as_oops_does(
    oops_comparison: _OopsComparison,
) -> None:
    """On W1592117070 the view's longitudes run with oops's, past one constant offset."""
    rms = math.sqrt(float(np.mean(oops_comparison.along_px**2)))
    assert rms < _OOPS_TOLERANCE_PX


def test_perspective_view_node_matches_the_node_oops_geometry_gives(
    oops_comparison: _OopsComparison,
) -> None:
    """The node fitted to oops's ring radii is the one oops's geometry derives."""
    gap = (oops_comparison.node_fitted_deg - oops_comparison.node_derived_deg + 180.0) % 360.0
    assert abs(gap - 180.0) < _NODE_TOLERANCE_DEG


def test_perspective_view_longitude_zero_is_the_sub_observer_convention(
    oops_comparison: _OopsComparison,
) -> None:
    """The view's longitude differs from oops's sub-observer longitude by -90 degrees."""
    gap = (oops_comparison.longitude_offset_deg - _OBSERVER_LONGITUDE_DEG + 180.0) % 360.0
    assert abs(gap - 180.0) < _LONGITUDE_TOLERANCE_DEG


# Saturn's equatorial and polar radii, in km.
_SATURN_RADII_KM = (60268.0, 54364.0)
# Measured on W1592117070 with the pole from oops alone: 1 of 7446 disc pixels differs.
# The drawn limb lies 0.0015 px from oops's on average.
_BODY_MISMATCH_LIMIT_PX = 10
_BODY_LIMB_MEAN_LIMIT_PX = 0.02
# Measured for the orthographic drawing of the same spheroid: 1,195 pixels differ and the
# limb lies 1.77 px away on average.  The floors below sit well inside those.
_BODY_ORTHOGRAPHIC_MISMATCH_FLOOR_PX = 500
_BODY_ORTHOGRAPHIC_LIMB_MEAN_FLOOR_PX = 0.5


@dataclass(frozen=True)
class _BodyComparison:
    """How well the simulator's Saturn disc matches oops's, for the two ways of drawing it.

    Parameters:
        perspective_mismatch_px: The disc pixels drawn in perspective that differ from
            oops's.
        perspective_limb_mean_px: The mean distance, in pixels, from the perspective
            drawing's limb pixels to the nearest of oops's.
        orthographic_mismatch_px: The disc pixels drawn orthographically that differ from
            oops's.
        orthographic_limb_mean_px: The mean distance, in pixels, from the orthographic
            drawing's limb pixels to the nearest of oops's.
    """

    perspective_mismatch_px: int
    perspective_limb_mean_px: float
    orthographic_mismatch_px: int
    orthographic_limb_mean_px: float


def _pole_rotation_rad(obs: ObsCassiniISS, center_uv_offset: tuple[float, float]) -> float:
    """The in-plane rotation that turns the body's pole to Saturn's, from oops alone.

    The pole's direction in the camera's frame comes from oops's frames.  Its part
    perpendicular to the line of sight to Saturn's center, turned back through the body's
    view (:func:`~spindoctor.sim.shared.body_view.sight_turn`), is the pole's direction in
    the body's on-axis frame, where the drawing applies the rotation.  The returned angle
    puts the body's first axis along that direction (the on-axis frame carries the
    direction ``(-sin, cos, 0)``).

    Parameters:
        obs: The observation, with a flat field of view.
        center_uv_offset: The body center's ``(u, v)`` offset from the optical axis, in
            pixels.

    Returns:
        The rotation, in radians.
    """
    time = obs.midtime
    pole_j2000 = np.asarray(
        oops.Frame.as_frame('IAU_SATURN').wrt('J2000').transform_at_time(time).matrix.vals,
        dtype=float,
    ).reshape(3, 3)[2]
    to_camera = np.asarray(
        oops.Frame.as_frame(obs.frame).wrt('J2000').transform_at_time(time).matrix.vals,
        dtype=float,
    ).reshape(3, 3)
    lens: Any = obs.fov
    focal = 1.0 / float(np.asarray(lens.uv_scale.vals)[0])
    toward = np.array([center_uv_offset[0], center_uv_offset[1], focal])
    toward /= np.linalg.norm(toward)
    pole = to_camera @ pole_j2000
    across = pole - float(pole @ toward) * toward
    local = sight_turn(center_uv_offset[0], center_uv_offset[1], focal).T @ across
    return math.atan2(-local[0], local[1])


@pytest.fixture(scope='module')
def body_comparison() -> _BodyComparison:
    """Saturn's disc in W1592117070 from oops, against the simulator's drawing of it.

    oops gives the disc (``where_intercepted``), the range, the opening angle, the pole,
    and the pixel scale.  The simulator's ellipsoid projection draws Saturn's oblate
    spheroid from them without fitting any value.  It draws it once through the body's
    pinhole view and once in the orthographic view about the body's center.
    """
    frame = _load_frame()
    obs, focal, opening_deg = frame.obs, frame.focal, frame.opening_deg
    center_u, center_v, km_per_pixel = frame.center_u, frame.center_v, frame.km_per_pixel
    disc = np.asarray(frame.backplane.where_intercepted('saturn').vals).astype(bool)
    size_v, size_u = disc.shape
    axis_dv = center_v - size_v / 2.0
    axis_du = center_u - size_u / 2.0
    rotation = _pole_rotation_rad(obs, (axis_du, axis_dv))
    equatorial_px = _SATURN_RADII_KM[0] / km_per_pixel
    polar_px = _SATURN_RADII_KM[1] / km_per_pixel

    def limb(mask: np.ndarray) -> np.ndarray:
        """The pixels of a mask that touch its outside."""
        return np.column_stack(np.nonzero(mask & ~binary_erosion(mask)))

    oops_tree = cKDTree(limb(disc))

    def compare(view: BodyView | None) -> tuple[int, float]:
        """The mismatched disc pixels and the mean limb distance of one drawing."""
        projection = project_ellipsoid(
            (size_v, size_u),
            (center_v, center_u),
            polar_px,
            semi_b_px=equatorial_px,
            semi_c_px=equatorial_px,
            rotation_z=rotation,
            sub_observer_lat=math.radians(opening_deg),
            view=view,
        )
        drawn = projection.ellipse_dist_sq <= 1.0
        distance = oops_tree.query(limb(drawn))[0]
        return int(np.count_nonzero(drawn ^ disc)), float(np.mean(distance))

    perspective = compare(BodyView(focal, axis_dv, axis_du))
    orthographic = compare(None)
    return _BodyComparison(perspective[0], perspective[1], orthographic[0], orthographic[1])


def test_perspective_body_covers_the_disc_oops_gives(body_comparison: _BodyComparison) -> None:
    """Saturn drawn in perspective covers the pixels that oops puts on the disc."""
    assert body_comparison.perspective_mismatch_px < _BODY_MISMATCH_LIMIT_PX


def test_perspective_body_limb_lies_on_oops_limb(body_comparison: _BodyComparison) -> None:
    """Saturn's limb drawn in perspective lies within a few hundredths of a pixel of oops's."""
    assert body_comparison.perspective_limb_mean_px < _BODY_LIMB_MEAN_LIMIT_PX


def test_orthographic_body_misses_the_disc_oops_gives(body_comparison: _BodyComparison) -> None:
    """The orthographic drawing of the same Saturn puts hundreds of disc pixels elsewhere."""
    assert body_comparison.orthographic_mismatch_px > _BODY_ORTHOGRAPHIC_MISMATCH_FLOOR_PX


def test_orthographic_body_limb_is_off_oops_limb(body_comparison: _BodyComparison) -> None:
    """The orthographic limb of the same Saturn lies pixels from oops's."""
    assert body_comparison.orthographic_limb_mean_px > _BODY_ORTHOGRAPHIC_LIMB_MEAN_FLOOR_PX
