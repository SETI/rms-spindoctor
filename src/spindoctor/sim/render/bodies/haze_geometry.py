"""Image-plane geometry of a body's haze layer.

The bounding box the haze is evaluated in, the latitude of the haze column a pixel
sees, and the emission and incidence cosines a pixel takes from the body or a scaled
copy of it, for :mod:`spindoctor.sim.render.bodies.atmosphere`.
"""

import math
from typing import cast

import numpy as np

from spindoctor.sim.render.bodies.haze import latitude_sine
from spindoctor.sim.shared.body_view import (
    BodyView,
    perspective_reach_px,
    view_limb_latitude_sine,
    view_sight,
    view_sight_points,
)
from spindoctor.sim.shared.ellipsoid import (
    EllipsoidGeometry,
    surface_normals,
    surface_unit_coords,
)
from spindoctor.support.constants import PIXEL_CENTER_TO_CORNER_PX
from spindoctor.support.stable_math import stable_hypot
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType

__all__ = [
    'HazeBox',
    'band_bbox',
    'column_latitude_sine',
    'disc_cosines',
    'limb_incidence',
    'scaled_body_cosines',
]


def band_bbox(
    shape: tuple[int, int],
    *,
    center_v: float,
    center_u: float,
    reach_a: float,
    reach_b: float,
    cos_rz: float,
    sin_rz: float,
) -> tuple[slice, slice] | None:
    """Grid slices bounding the outer band ellipse of the haze.

    The band's outer boundary in centered pixel coordinates satisfies
    ``|v*cos_rz - u*sin_rz| <= reach_a`` and ``|v*sin_rz + u*cos_rz| <=
    reach_b`` (the rotated-frame extents of the ellipse, with the tilt's
    foreshortening already divided out of ``reach_a``), so its axis-aligned
    bounding box follows by rotating those extents back.  One pixel of slack
    absorbs the half pixel between the coordinates the extents are stated in
    and the cells the slices name; every pixel outside the returned slices lies
    strictly outside the band.

    Parameters:
        shape: The render-grid shape ``(V, U)``.
        center_v: Body center v in grid pixels.
        center_u: Body center u in grid pixels.
        reach_a: Rotated-frame half-extent along semi-axis a, in pixels.
        reach_b: Rotated-frame half-extent along semi-axis b, in pixels.
        cos_rz: Cosine of the in-plane rotation.
        sin_rz: Sine of the in-plane rotation.

    Returns:
        ``(v_slice, u_slice)`` into the grid, or None when the box misses
        the grid entirely (the haze contributes nothing).
    """
    size_v, size_u = shape
    reach_v = reach_a * abs(cos_rz) + reach_b * abs(sin_rz)
    reach_u = reach_a * abs(sin_rz) + reach_b * abs(cos_rz)
    v0 = max(math.floor(center_v - reach_v) - 1, 0)
    v1 = min(math.ceil(center_v + reach_v) + 1, size_v)
    u0 = max(math.floor(center_u - reach_u) - 1, 0)
    u1 = min(math.ceil(center_u + reach_u) + 1, size_u)
    if v0 >= v1 or u0 >= u1:
        return None
    return slice(v0, v1), slice(u0, u1)


def column_latitude_sine(
    v_rot: NDArrayFloatType,
    u_rot: NDArrayFloatType,
    e2: NDArrayFloatType,
    *,
    geometry: EllipsoidGeometry,
) -> NDArrayFloatType:
    """The sine of the latitude of the haze column each pixel sees.

    On the disc it is the latitude of the surface point under the pixel.  Above the
    limb it is the latitude of the limb point at the pixel's azimuth on the outline,
    where the column the line of sight grazes stands.  For a body seen equator-on
    this is :func:`~spindoctor.sim.render.bodies.haze.latitude_sine`.

    Parameters:
        v_rot: Each pixel's coordinate along the rotated first axis.
        u_rot: Each pixel's coordinate along the rotated second axis.
        e2: Each pixel's squared normalized outline distance.
        geometry: The body's shape and orientation.

    Returns:
        The sine of latitude per pixel, in [-1, 1].
    """
    if geometry.sin_lat == 0.0:
        return latitude_sine(v_rot, e2, semi_a=geometry.semi_a)
    x, _y, _z = surface_unit_coords(v_rot, u_rot, e2, geometry=geometry)
    sin_latitude: NDArrayFloatType = np.clip(x, -1.0, 1.0)
    return sin_latitude


def disc_cosines(
    v_rot: NDArrayFloatType,
    u_rot: NDArrayFloatType,
    e2: NDArrayFloatType,
    *,
    geometry: EllipsoidGeometry,
    cos_rz: float,
    sin_rz: float,
    illum_v: float,
    illum_u: float,
    illum_z: float,
    focal: float | None = None,
    scale: float | NDArrayFloatType = 1.0,
) -> tuple[NDArrayFloatType, NDArrayFloatType]:
    """Cosines of the emission and incidence angles at on-disc haze pixels.

    Both come from the shared projection's surface normal in image coordinates
    (:func:`~spindoctor.sim.shared.ellipsoid.surface_normals`): the emission cosine is
    its component toward the observer, and the incidence cosine is its dot product
    with the illumination direction, so the haze stays aligned with the disc shading
    and the two cosines agree at phase 0 on any ellipsoid.  On a sphere the emission
    cosine is ``sqrt(1 - e2)``, which equals the normal's component toward the
    observer, and it is computed that way.

    A pinhole camera at ``focal`` looks at each surface point along its own line, so
    the emission cosine is the normal's dot product with the direction from the point to
    the camera.  The surface point is the body's point under the pixel, times ``scale``.

    Parameters:
        v_rot: Rotated-frame first-axis coordinate of each pixel.
        u_rot: Rotated-frame second-axis coordinate of each pixel.
        e2: Squared normalized outline distance at each pixel.
        geometry: The body's shape and orientation.
        cos_rz: Cosine of the in-plane rotation.
        sin_rz: Sine of the in-plane rotation.
        illum_v: V component of the unit illumination direction.
        illum_u: U component of the unit illumination direction.
        illum_z: Z component of the unit illumination direction.
        focal: The camera's distance from the body center, or None for the orthographic
            view.
        scale: The size of the scaled body relative to the body, for the camera's line.

    Returns:
        ``(cos(emission), cos(incidence))`` per pixel; the incidence cosine is
        negative on the night side.
    """
    normal_v, normal_u, normal_z = surface_normals(
        v_rot, u_rot, e2, geometry=geometry, cos_rz=cos_rz, sin_rz=sin_rz
    )
    incidence = cast(NDArrayFloatType, normal_v * illum_v + normal_u * illum_u + normal_z * illum_z)
    if focal is not None:
        x, y, z = surface_unit_coords(v_rot, u_rot, e2, geometry=geometry)
        first, second, toward = geometry.to_view(
            x * geometry.semi_a, y * geometry.semi_b, z * geometry.semi_c
        )
        point_v = (first * cos_rz + second * sin_rz) * scale
        point_u = (-first * sin_rz + second * cos_rz) * scale
        away_z = focal - toward * scale
        length = np.maximum(np.sqrt(point_v**2 + point_u**2 + away_z**2), 1e-12)
        emission = cast(
            NDArrayFloatType,
            (-normal_v * point_v - normal_u * point_u + normal_z * away_z) / length,
        )
    elif geometry.semi_a == geometry.semi_b == geometry.semi_c:
        emission = cast(NDArrayFloatType, np.sqrt(np.maximum(1.0 - e2, 0.0)))
    else:
        emission = normal_z
    return emission, incidence


def limb_incidence(
    v_ctr: NDArrayFloatType,
    u_ctr: NDArrayFloatType,
    v_rot: NDArrayFloatType,
    u_rot: NDArrayFloatType,
    e2: NDArrayFloatType,
    *,
    geometry: EllipsoidGeometry,
    cos_rz: float,
    sin_rz: float,
    illum_v: float,
    illum_u: float,
    illum_z: float = 0.0,
    view: BodyView | None = None,
    scale: float | NDArrayFloatType = 1.0,
) -> NDArrayFloatType:
    """The incidence cosine of the limb point at each pixel's azimuth on the outline.

    The limb point is where the line from the body center through the pixel crosses the
    outline.  Its surface normal lies in the image plane, perpendicular to the outline
    there (:func:`~spindoctor.sim.shared.ellipsoid.surface_normals`), so the incidence
    cosine is that normal's dot product with the in-plane part of the illumination
    direction.  A scaled copy of the body has the same incidence cosine where that line
    crosses the scaled outline, so a pixel's incidence varies smoothly as the scaled
    outline passes it.  On a sphere the normal points along the line itself, and it is
    computed that way.

    In a perspective view the limb is where the lines of sight touch the body.  The
    normal there tilts toward the camera.  In the coordinates where the ellipsoid is the
    unit sphere, the camera stands ``D`` from the center.  The limb normal makes the
    angle ``acos(scale / D)`` with the camera's direction, where ``scale`` is the size of
    the layer relative to the body (1 for the body itself).  Its azimuth is that of the
    orthographic limb normal.  The normal's component toward the camera then enters the
    incidence through ``illum_z``.

    Parameters:
        v_ctr: Each pixel's v coordinate relative to the body center, before rotation.
        u_ctr: Each pixel's u coordinate relative to the body center, before rotation.
        v_rot: Each pixel's coordinate along the rotated first axis.
        u_rot: Each pixel's coordinate along the rotated second axis.
        e2: Each pixel's squared normalized outline distance.
        geometry: The body's shape and orientation.
        cos_rz: Cosine of the in-plane rotation.
        sin_rz: Sine of the in-plane rotation.
        illum_v: V component of the unit illumination direction.
        illum_u: U component of the unit illumination direction.
        illum_z: Z component of the unit illumination direction.  It matters only with
            a view.
        view: The pinhole camera that sees the body, or None for the orthographic view.
        scale: The size of the layer whose limb it is, relative to the body, one value or one
            per pixel.  It matters only with a view, where scaling a body changes the
            tilt of its limb normal toward the camera.

    Returns:
        The incidence cosine per pixel, negative where the limb faces away from the
        light.
    """
    if view is not None:
        return _perspective_limb_incidence(
            v_rot,
            u_rot,
            e2,
            geometry=geometry,
            view=view,
            cos_rz=cos_rz,
            sin_rz=sin_rz,
            illumination=(illum_v, illum_u, illum_z),
            scale=scale,
        )
    if geometry.semi_a == geometry.semi_b == geometry.semi_c:
        rho = np.maximum(stable_hypot(v_ctr, u_ctr), 1e-9)
        return cast(NDArrayFloatType, (v_ctr * illum_v + u_ctr * illum_u) / rho)
    # A pixel inside the outline moves out onto it along its azimuth, as one outside
    # moves in, so every pixel takes the normal of a limb point.
    normal_v, normal_u, _normal_z = surface_normals(
        v_rot, u_rot, np.maximum(e2, 1.0), geometry=geometry, cos_rz=cos_rz, sin_rz=sin_rz
    )
    return cast(NDArrayFloatType, normal_v * illum_v + normal_u * illum_u)


def _perspective_limb_incidence(
    v_rot: NDArrayFloatType,
    u_rot: NDArrayFloatType,
    e2: NDArrayFloatType,
    *,
    geometry: EllipsoidGeometry,
    view: BodyView,
    cos_rz: float,
    sin_rz: float,
    illumination: tuple[float, float, float],
    scale: float | NDArrayFloatType = 1.0,
) -> NDArrayFloatType:
    """The incidence cosine of the perspective limb at each pixel's azimuth.

    Parameters:
        v_rot: Each pixel's coordinate along the rotated first axis.
        u_rot: Each pixel's coordinate along the rotated second axis.
        e2: Each pixel's squared normalized outline distance.
        geometry: The body's shape and orientation.
        view: The pinhole camera that sees the body.
        cos_rz: Cosine of the in-plane rotation.
        sin_rz: Sine of the in-plane rotation.
        illumination: The unit illumination direction, ``(v, u, z)``.
        scale: The size of the layer relative to the body, one value or one per pixel.

    Returns:
        The incidence cosine per pixel.
    """
    semi = np.array([geometry.semi_a, geometry.semi_b, geometry.semi_c])
    rim_v, rim_u, _rim_z = surface_normals(
        v_rot, u_rot, np.maximum(e2, 1.0), geometry=geometry, cos_rz=cos_rz, sin_rz=sin_rz
    )
    first = rim_v * cos_rz - rim_u * sin_rz
    second = rim_v * sin_rz + rim_u * cos_rz
    body = np.stack(geometry.to_body(first, second, np.zeros_like(first)), axis=-1)
    # The coordinates in which the ellipsoid is the unit sphere.
    rim = body * semi
    camera = np.array(geometry.to_body(0.0, 0.0, view.focal)) / semi
    distance = float(np.linalg.norm(camera))
    toward_camera = camera / distance
    across = rim - np.sum(rim * toward_camera, axis=-1, keepdims=True) * toward_camera
    across /= np.maximum(np.linalg.norm(across, axis=-1, keepdims=True), 1e-12)
    cos_tilt = np.minimum(np.asarray(scale, dtype=np.float64) / distance, 1.0)[..., np.newaxis]
    normal = cos_tilt * toward_camera + np.sqrt(1.0 - cos_tilt**2) * across
    normal = normal / semi
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    first, second, toward = geometry.to_view(normal[..., 0], normal[..., 1], normal[..., 2])
    normal_v = first * cos_rz + second * sin_rz
    normal_u = -first * sin_rz + second * cos_rz
    return cast(
        NDArrayFloatType,
        normal_v * illumination[0] + normal_u * illumination[1] + toward * illumination[2],
    )


def scaled_body_cosines(
    v_rot: NDArrayFloatType,
    u_rot: NDArrayFloatType,
    e2: NDArrayFloatType,
    *,
    scale: float | NDArrayFloatType,
    limb_incidence: NDArrayFloatType,
    geometry: EllipsoidGeometry,
    cos_rz: float,
    sin_rz: float,
    illum_v: float,
    illum_u: float,
    illum_z: float,
    scaled_sight: tuple[NDArrayFloatType, NDArrayFloatType, NDArrayFloatType] | None = None,
    focal: float | None = None,
) -> tuple[NDArrayFloatType, NDArrayFloatType]:
    """The emission and incidence cosines on the body scaled by ``scale``.

    A pixel the scaled outline covers takes them from the scaled surface, whose normal
    at an image point is the body's own normal at that point divided by the scale
    (:func:`disc_cosines`).  A pixel outside it is a grazing line of sight (emission
    cosine 0) whose incidence is that of the limb at the pixel's azimuth, the column
    standing above the limb there (:func:`limb_incidence`).

    Parameters:
        v_rot: Rotated-frame first-axis coordinate of each pixel.
        u_rot: Rotated-frame second-axis coordinate of each pixel.
        e2: Squared normalized outline distance of each pixel on the body itself.
        scale: The size of the scaled body relative to the body, one value or one
            per pixel.
        limb_incidence: The incidence cosine of the limb at each pixel's azimuth.
        geometry: The body's shape and orientation.
        cos_rz: Cosine of the in-plane rotation.
        sin_rz: Sine of the in-plane rotation.
        illum_v: V component of the unit illumination direction.
        illum_u: U component of the unit illumination direction.
        illum_z: Z component of the unit illumination direction.
        scaled_sight: The coordinates and squared outline distance of the line of sight
            through each pixel on the scaled body, from
            :func:`~spindoctor.sim.shared.body_view.view_sight_points`, or None in the
            orthographic view, where they are the body's own divided by the scale.
        focal: The camera's distance from the body center in a perspective view, or
            None for the orthographic view.

    Returns:
        ``(cos(emission), cos(incidence))`` per pixel, as new arrays.
    """
    scale_px = np.asarray(scale, dtype=np.float64)
    v_scaled: NDArrayFloatType
    u_scaled: NDArrayFloatType
    e2_scaled: NDArrayFloatType
    if scaled_sight is None:
        e2_scaled = e2 / (scale_px * scale_px)
        v_scaled = v_rot / scale_px
        u_scaled = u_rot / scale_px
    else:
        v_scaled, u_scaled, e2_scaled = scaled_sight
    on_disc = e2_scaled < 1.0
    if not on_disc.any():
        return np.zeros_like(e2_scaled), limb_incidence.copy()
    everywhere = bool(on_disc.all())
    disc_mu, disc_mu0 = disc_cosines(
        v_scaled if everywhere else v_scaled[on_disc],
        u_scaled if everywhere else u_scaled[on_disc],
        e2_scaled if everywhere else e2_scaled[on_disc],
        geometry=geometry,
        cos_rz=cos_rz,
        sin_rz=sin_rz,
        illum_v=illum_v,
        illum_u=illum_u,
        illum_z=illum_z,
        focal=focal,
        scale=scale_px if everywhere or scale_px.ndim == 0 else scale_px[on_disc],
    )
    if everywhere:
        return disc_mu, disc_mu0
    mu = np.zeros_like(e2_scaled)
    mu[on_disc] = disc_mu
    mu0 = limb_incidence.copy()
    mu0[on_disc] = disc_mu0
    return mu, mu0


class HazeBox:
    """The per-pixel geometry of a haze over the box it is evaluated in.

    The box bounds the outer band ellipse (``e2 <= e_outer**2``: the body plus its
    halo out to the detached shell's reach), so every per-pixel term of the haze
    costs in proportion to the box, whatever the frame's size.  The box is
    conservative (every pixel outside it has ``e2 > e_outer**2``), so restricting the
    band masks to it leaves every value unchanged.  The box's coordinates
    are measured from the body center and turned into the body's frame, and ``e2`` is
    each pixel's squared elliptical radius against the outline.  The gathered values
    of a set of pixels are computed once and kept, so the emission and incidence
    cosines at several scales share them.

    Parameters:
        rows: The grid rows of the box, a contiguous slice.
        cols: The grid columns of the box, a contiguous slice.
        center_v: Body center v in grid pixels.
        center_u: Body center u in grid pixels.
        geometry: The body's ellipsoid and sub-observer latitude.
        rotation_z: The body's in-plane rotation about the viewing axis, radians.
        semi_a_outline: The outline's semi-axis along the pole, in grid pixels.
        e_outer: The normalized ellipse radius of the halo's outer edge (1 on the
            limb).
        illumination: The unit vector toward the light, ``(v, u, z)``.
        view: The pinhole camera that sees the body, or None for the orthographic view.
            With a view, ``v_rot``, ``u_rot``, and ``e2`` are the coordinates of
            :func:`~spindoctor.sim.shared.body_view.view_sight`.  The squared radius of a
            pixel is then the squared closest approach of its line of sight to the body
            center in the ellipsoid's normalized coordinates.  It is 1 on the limb and
            ``e_outer**2`` on the halo's outer edge.
    """

    def __init__(
        self,
        rows: slice,
        cols: slice,
        *,
        center_v: float,
        center_u: float,
        geometry: EllipsoidGeometry,
        rotation_z: float,
        semi_a_outline: float,
        e_outer: float,
        illumination: tuple[float, float, float],
        view: BodyView | None = None,
    ) -> None:
        """Turn the box's coordinates into the body's frame."""
        self.rows = rows
        self.cols = cols
        # The box covers whole array rows and columns, and the geometry layer states
        # the body center in pixel corner coordinates, so the half pixel goes on
        # before the center comes off.
        self.v_ctr = (
            np.arange(rows.start, rows.stop, dtype=np.float64)
            + (PIXEL_CENTER_TO_CORNER_PX - center_v)
        )[:, None]
        self.u_ctr = (
            np.arange(cols.start, cols.stop, dtype=np.float64)
            + (PIXEL_CENTER_TO_CORNER_PX - center_u)
        )[None, :]
        self.geometry = geometry
        self.cos_rz = math.cos(rotation_z)
        self.sin_rz = math.sin(rotation_z)
        self.e_outer = e_outer
        self.illumination = illumination
        self.view = view
        self.v_rot: NDArrayFloatType
        self.u_rot: NDArrayFloatType
        self.e2: NDArrayFloatType
        if view is None:
            self.v_rot = self.v_ctr * self.cos_rz - self.u_ctr * self.sin_rz
            self.u_rot = self.v_ctr * self.sin_rz + self.u_ctr * self.cos_rz
            self.e2 = (self.v_rot / semi_a_outline) ** 2 + (self.u_rot / geometry.semi_b) ** 2
        else:
            self.v_rot, self.u_rot, self.e2, _limb = view_sight(
                self.v_ctr[:, 0],
                self.u_ctr[0, :],
                view=view,
                geometry=geometry,
                cos_rz=self.cos_rz,
                sin_rz=self.sin_rz,
            )
        self._gathered: dict[tuple[tuple[int, ...], bytes], tuple[NDArrayFloatType, ...]] = {}

    @classmethod
    def around(
        cls,
        shape: tuple[int, int],
        *,
        center_v: float,
        center_u: float,
        geometry: EllipsoidGeometry,
        rotation_z: float,
        semi_a_outline: float,
        e_outer: float,
        illumination: tuple[float, float, float],
        view: BodyView | None = None,
    ) -> 'HazeBox | None':
        """The haze box of a body on a grid, from the bounding box of its outer band.

        Parameters:
            shape: The render-grid shape ``(V, U)``.
            center_v: Body center v in grid pixels.
            center_u: Body center u in grid pixels.
            geometry: The body's ellipsoid and sub-observer latitude.
            rotation_z: The body's in-plane rotation about the viewing axis, radians.
            semi_a_outline: The outline's semi-axis along the pole, in grid pixels.
            e_outer: The normalized ellipse radius of the halo's outer edge.
            illumination: The unit vector toward the light, ``(v, u, z)``.
            view: The pinhole camera that sees the body, or None.  The box then grows by
                the radial stretch of the view and by the gap bound.  It holds every
                pixel whose ``e2`` is at most ``e_outer**2``.

        Returns:
            The box, or None when the outer band misses the grid.
        """
        reach_a = e_outer * semi_a_outline
        reach_b = e_outer * geometry.semi_b
        cos_rz = math.cos(rotation_z)
        sin_rz = math.sin(rotation_z)
        if view is not None:
            # The camera sees the whole outer ellipsoid, its depth included.  The box is the
            # circle that holds it, whatever the body's rotation.
            outer = (geometry.semi_a, geometry.semi_b, geometry.semi_c)
            reach_a = reach_b = perspective_reach_px(e_outer * max(outer), view)
            cos_rz, sin_rz = 1.0, 0.0
        box = band_bbox(
            shape,
            center_v=center_v,
            center_u=center_u,
            reach_a=reach_a,
            reach_b=reach_b,
            cos_rz=cos_rz,
            sin_rz=sin_rz,
        )
        if box is None:
            return None
        return cls(
            *box,
            center_v=center_v,
            center_u=center_u,
            geometry=geometry,
            rotation_z=rotation_z,
            semi_a_outline=semi_a_outline,
            e_outer=e_outer,
            illumination=illumination,
            view=view,
        )

    def column_latitude_sine(self) -> NDArrayFloatType:
        """The sine of the latitude of the haze column each box pixel sees.

        A pixel off the disc takes the latitude of the limb point its line of sight touches
        in the perspective view.  The latitude is continuous across the limb.

        Returns:
            The sine of latitude over the box, in [-1, 1].
        """
        sine = column_latitude_sine(self.v_rot, self.u_rot, self.e2, geometry=self.geometry)
        if self.view is None:
            return sine
        limb = view_limb_latitude_sine(
            self.v_ctr[:, 0],
            self.u_ctr[0, :],
            view=self.view,
            geometry=self.geometry,
            cos_rz=self.cos_rz,
            sin_rz=self.sin_rz,
        )
        return cast(NDArrayFloatType, np.where(self.e2 >= 1.0, limb, sine))

    def centered(self, pixels: NDArrayBoolType) -> tuple[NDArrayFloatType, NDArrayFloatType]:
        """The v and u from the body center of some box pixels.

        Parameters:
            pixels: The box pixels.

        Returns:
            Their v and u, in their array order.
        """
        return (
            np.broadcast_to(self.v_ctr, self.e2.shape)[pixels],
            np.broadcast_to(self.u_ctr, self.e2.shape)[pixels],
        )

    def gather(self, pixels: NDArrayBoolType) -> tuple[NDArrayFloatType, ...]:
        """The turned coordinates, ``e2``, and limb incidence of some pixels, once.

        Parameters:
            pixels: The box pixels; a mask that selects the same pixels returns the
                kept values.

        Returns:
            The pixels' turned v and u, ``e2``, and limb incidence cosine.
        """
        key = (pixels.shape, np.packbits(pixels).tobytes())
        if key not in self._gathered:
            v_rot_px = self.v_rot[pixels]
            u_rot_px = self.u_rot[pixels]
            e2_px = self.e2[pixels]
            v_px, u_px = self.centered(pixels)
            limb_mu0 = limb_incidence(
                v_px,
                u_px,
                v_rot_px,
                u_rot_px,
                e2_px,
                geometry=self.geometry,
                cos_rz=self.cos_rz,
                sin_rz=self.sin_rz,
                illum_v=self.illumination[0],
                illum_u=self.illumination[1],
                illum_z=self.illumination[2],
                view=self.view,
            )
            self._gathered[key] = (v_rot_px, u_rot_px, e2_px, limb_mu0)
        return self._gathered[key]

    def incidence(
        self, pixels: NDArrayBoolType, scale: float | NDArrayFloatType
    ) -> tuple[NDArrayFloatType, NDArrayFloatType]:
        """The emission and incidence cosines of some pixels on a scaled copy of the body.

        Parameters:
            pixels: The box pixels.
            scale: The size of the level, relative to the body.

        Returns:
            The emission and incidence cosines, in the pixels' array order.
        """
        v_rot_px, u_rot_px, e2_px, limb_mu0 = self.gather(pixels)
        scaled_sight = None
        if self.view is not None and not (np.ndim(scale) == 0 and scale == 1.0):
            # In perspective the scaled body's point under a pixel is not the body's point
            # divided by the scale.  The line of sight meets the scaled body itself.  The
            # limb normal of the scaled body tilts toward the camera by its own angle.
            v_px, u_px = self.centered(pixels)
            limb_mu0 = limb_incidence(
                v_px,
                u_px,
                v_rot_px,
                u_rot_px,
                e2_px,
                geometry=self.geometry,
                cos_rz=self.cos_rz,
                sin_rz=self.sin_rz,
                illum_v=self.illumination[0],
                illum_u=self.illumination[1],
                illum_z=self.illumination[2],
                view=self.view,
                scale=scale,
            )
            scaled_sight = view_sight_points(
                v_px,
                u_px,
                view=self.view,
                geometry=self.geometry,
                cos_rz=self.cos_rz,
                sin_rz=self.sin_rz,
                scale=scale,
            )
        return scaled_body_cosines(
            v_rot_px,
            u_rot_px,
            e2_px,
            scale=scale,
            limb_incidence=limb_mu0,
            geometry=self.geometry,
            cos_rz=self.cos_rz,
            sin_rz=self.sin_rz,
            illum_v=self.illumination[0],
            illum_u=self.illumination[1],
            illum_z=self.illumination[2],
            scaled_sight=scaled_sight,
            focal=None if self.view is None else self.view.focal,
        )
