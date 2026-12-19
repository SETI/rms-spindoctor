"""The scene file of a simulated twin of a real frame.

A scene that sets a ``real_frame`` is the twin of that frame (see
:mod:`spindoctor.obs.sim_real_frame`): the renderer draws it through the simulator's flat
camera, and the loader warps the drawing through the real camera model.  This module
writes such a scene from the real observation, so that the twin holds what the real
frame holds, each object drawn where its line of sight falls in the real frame.

A twin holds the camera and its settings, the planted pointing error, the catalog stars
(see :mod:`spindoctor.sim.twin_stars`), each body on the detector, and the Sun.  Rings in
view are not drawn, and :func:`undrawn_in_view` names them so that nobody mistakes the
twin of a ring frame for a whole one.  A body whose shape class is irregular is drawn as
the ellipsoid of its radii, which the twin's notes state.

Every star and every body is placed by its line of sight in the real camera frame at the
SPICE pointing, through the flat camera's projection
(:meth:`~spindoctor.obs.sim_real_frame.FlatCamera.flat_from_los`).  The positions leave
out the planted offset and roll: the loader applies those as a turn of the camera, so an
object drawn at its flat position lands where the real frame would show it at that
pointing error.  The real frame's distorted predicted pixels are never used for placement.

A body's line of sight is the apparent direction of its center, with light time and
aberration, as oops traces it for the navigator.  Its size comes from the radii oops
holds for it, which the navigator's body model reads on the real frame too, so a twin
plants no difference in size.  Its orientation is that of its own body frame at the
time the light left it.  The scene names each body, so each takes its albedo and phase
law from the albedo table and Saturn its disc law; the twin writes no brightness of its
own, and its notes name a body that the albedo table does not list.  The Sun's direction
is the one from the closest planet's center, or from the first body when the planet is
not on the detector, and it lights every body, so each body's sub-solar point is the
real one to within the Sun's parallax across the system.

When the largest body in apparent size is off the detector, its light scattered in the
camera is drawn as glare: the scene's linear stray-light ramp, rising toward that body.
The ramp's direction follows from the geometry, the direction of the body's line of
sight in the image plane.  Its level does not, so the generator measures it from the real
frame's sky (:func:`fit_glare_ramp`) and states it, and the notes give how well the ramp
fits that sky.
"""

import math
import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
from oops import Body, Event, Frame, Meshgrid, Path, Vector3
from oops.backplane import Backplane

from spindoctor.config import Config
from spindoctor.config.sections_rings import RingCatalog
from spindoctor.nav_model.nav_model_body import bodies_in_extfov
from spindoctor.obs.obs_snapshot_inst import ObsSnapshotInst
from spindoctor.obs.sim_real_frame import (
    CameraKey,
    FlatCamera,
    observation_camera,
    on_axis_plate_scale_arcsec,
    scene_camera,
)
from spindoctor.schema import parse
from spindoctor.sim.instruments.catalog import load_instrument_catalog, sim_instrument_names
from spindoctor.sim.instruments.resolvers import canonical_filter, cataloged_filters
from spindoctor.sim.render.detector.params import calibration_map
from spindoctor.sim.render.settings import resolve_render_settings
from spindoctor.sim.scene.truth import RealFrame, Scene
from spindoctor.sim.shared.body_view import sight_turn
from spindoctor.sim.twin_stars import (
    CatalogStar,
    select_twin_stars,
    twin_star_name,
)
from spindoctor.support.types import NDArrayFloatType

__all__ = [
    'BodyGeometry',
    'GlareFit',
    'TwinScene',
    'body_entry',
    'body_orientation_deg',
    'build_twin_scene',
    'fit_glare_ramp',
    'glare_source',
    'image_direction_deg',
    'observed_bodies',
    'ramp_amplitude',
    'rings_in_view',
    'sim_instrument_for_camera',
    'sun_angles_deg',
    'undrawn_in_view',
    'units_per_signal',
]

# The ring-plane samples that decide whether rings are in view are this many pixels
# apart, which is fine enough to find a ring a few hundred pixels wide.
_RING_SAMPLE_STEP_PX = 16

# The glare fit reads the real sky in square blocks this many pixels wide, each the
# clipped mean of its pixels, so that stars and cosmic rays drop out of each block and a
# block on a body drops out of the fit.
_GLARE_BLOCK_PX = 25
# A pixel, or a block, further than this many robust sigmas from the median, or from the
# fit, is left out, and the clipping is repeated this many times.
_GLARE_CLIP_SIGMA = 3.0
_GLARE_CLIP_PASSES = 5


@dataclass(frozen=True)
class TwinScene:
    """A twin's scene and what it leaves out.

    Parameters:
        scene: The scene mapping, which validates as written.
        undrawn: What is in view in the real frame and not drawn in the twin: the rings
            when a ring is in view.
        notes: What the real frame records and the scene does not state, such as a
            filter that the instrument does not catalog.
    """

    scene: dict[str, Any]
    undrawn: list[str]
    notes: list[str]


def sim_instrument_for_camera(camera: CameraKey | None) -> str:
    """The simulated instrument that emulates a real camera.

    Parameters:
        camera: The camera's configuration section and name, as
            :func:`~spindoctor.obs.sim_real_frame.observation_camera` gives them; None when
            no configuration block describes the camera.

    Returns:
        The instrument whose navigator link identifies that section and camera.

    Raises:
        ValueError: If no simulated instrument, or more than one, emulates the camera.
    """
    named = 'an unidentified camera' if camera is None else f'camera {camera[0]}.{camera[1]}'
    matches = [
        name for name in sim_instrument_names() if camera is not None and _link(name) == camera
    ]
    if not matches:
        raise ValueError(f'no simulated instrument emulates {named}')
    if len(matches) > 1:
        raise ValueError(f'more than one simulated instrument emulates {named}: {matches}')
    return matches[0]


def _link(instrument: str) -> CameraKey:
    """The camera a simulated instrument emulates, as a configuration section and name."""
    return scene_camera(instrument)[0]


def _camera_los(
    obs: ObsSnapshotInst, ra: NDArrayFloatType, dec: NDArrayFloatType
) -> NDArrayFloatType:
    """The camera-frame lines of sight of apparent star directions at the midtime."""
    event = Event(obs.midtime, Vector3.ZERO, obs.path, obs.frame)
    event.neg_arr_ap_j2000 = Vector3.from_ra_dec_length(ra, dec)
    los = event.neg_arr_ap
    assert los is not None
    return np.asarray(los.vals, dtype=np.float64)


def _ring_extent_km(catalog: RingCatalog) -> tuple[float, float] | None:
    """The innermost and outermost base-orbit radii of a ring catalog, in km."""
    radii = [
        entry.a
        for feature in catalog.features.values()
        for edge in (feature.inner_data, feature.outer_data)
        if edge is not None
        for entry in edge
        if entry.a is not None
    ]
    return (min(radii), max(radii)) if radii else None


def rings_in_view(obs: ObsSnapshotInst, config: Config) -> bool:
    """Whether the planet's rings are in the frame.

    The rings are in view when a coarse grid of pixels falls on the ring plane at a radius
    inside the planet's ring catalog.

    Parameters:
        obs: The real observation.
        config: The configuration, which holds the ring catalogs.

    Returns:
        True when a sampled pixel looks at the ring plane within the catalog's radii.
    """
    planet = obs.closest_planet
    if planet is None or not obs.has_oops_rings:
        return False
    catalog = obs.ring_catalog(planet, config.sky.rings.ring_features)
    extent = None if catalog is None else _ring_extent_km(catalog)
    ring_key = obs.oops_ring_key(planet)
    if extent is None or ring_key is None:
        return False
    meshgrid = Meshgrid.for_fov(obs.fov, undersample=_RING_SAMPLE_STEP_PX)
    radius = Backplane(obs, meshgrid).ring_radius(ring_key)
    values = np.asarray(radius.vals, dtype=np.float64)
    valid = ~np.broadcast_to(np.asarray(radius.mask, dtype=bool), values.shape)
    inside = valid & (values >= extent[0]) & (values <= extent[1])
    return bool(inside.any())


def body_orientation_deg(
    axes: NDArrayFloatType, *, center_vu: tuple[float, float], flat: FlatCamera
) -> tuple[float, float, float]:
    """The scene's orientation angles of a body whose axes are known in the camera frame.

    The scene states a body's orientation in the body's own observer frame: the camera
    frame turned by the shortest rotation that carries the optical axis onto the line of
    sight to the body's center (:func:`~spindoctor.sim.shared.body_view.sight_turn`), as
    the renderer and a simulated observation both carry it back.  In that frame the
    pole, semi-axis a, the scene's semi-axis b, and its semi-axis c are turned about the
    pole by the sub-observer longitude, tipped by the sub-observer latitude, and turned in
    the image by ``rotation_z`` (see
    :func:`~spindoctor.sim.shared.ellipsoid.oriented_geometry`).

    Parameters:
        axes: The unit vectors of the scene's semi-axes a (the pole), b, and c, as the
            columns of a ``(3, 3)`` array in the camera frame (+X along u, +Y along v, +Z
            along the optical axis).
        center_vu: The body center's flat-camera position.
        flat: The flat camera.

    Returns:
        ``rotation_z``, ``sub_observer_lat_deg``, and ``sub_observer_lon_deg``, in degrees.
    """
    turn = sight_turn(
        center_vu[1] - flat.size_u / 2.0, center_vu[0] - flat.size_v / 2.0, 1.0 / flat.rad_per_px
    )
    on_axis = turn.T @ np.asarray(axes, dtype=np.float64)
    # Rows v, u, and toward the observer; columns the axes a, b, and c.
    full = np.stack([on_axis[1], on_axis[0], -on_axis[2]])
    toward = full[2]
    lat = math.asin(min(1.0, max(-1.0, float(toward[0]))))
    lon = math.atan2(float(toward[1]), float(toward[2]))
    cos_lat, sin_lat = math.cos(lat), math.sin(lat)
    cos_lon, sin_lon = math.cos(lon), math.sin(lon)
    tilt = np.array([[cos_lat, 0.0, -sin_lat], [0.0, 1.0, 0.0], [sin_lat, 0.0, cos_lat]])
    spin = np.array([[1.0, 0.0, 0.0], [0.0, cos_lon, -sin_lon], [0.0, sin_lon, cos_lon]])
    in_plane = full @ (tilt @ spin).T
    rotation_z = math.atan2(float(in_plane[0, 1]), float(in_plane[0, 0]))
    return (
        math.degrees(rotation_z) % 360.0,
        math.degrees(lat),
        math.degrees(lon),
    )


def sun_angles_deg(sun: NDArrayFloatType) -> tuple[float, float]:
    """The scene Sun's angles for a direction to the Sun in the camera frame.

    The scene states the Sun as a body on the optical axis sees it; each body's own light
    follows from where it stands in the frame
    (:meth:`~spindoctor.sim.scene.idealized.IdealizedBody.light_angles`).

    Parameters:
        sun: The direction to the Sun in the camera frame (+X along u, +Y along v, +Z
            along the optical axis); it need not be a unit vector.

    Returns:
        The ``illumination_angle`` and ``phase_angle``, in degrees.
    """
    unit = np.asarray(sun, dtype=np.float64) / float(np.linalg.norm(sun))
    phase = math.degrees(math.acos(min(1.0, max(-1.0, -float(unit[2])))))
    illumination = math.degrees(math.atan2(float(unit[0]), -float(unit[1]))) % 360.0
    return illumination, phase


@dataclass(frozen=True)
class BodyGeometry:
    """What the real observation says about one body, in the camera frame.

    Parameters:
        name: The body's name.
        center_km: The apparent position of the body's center, in km, in the camera frame.
        radii_km: The body's radii along its own x, y, and z axes, z being the pole.
        axes: The body's own x, y, and z axes as the columns of a ``(3, 3)`` array in the
            camera frame.
    """

    name: str
    center_km: NDArrayFloatType
    radii_km: tuple[float, float, float]
    axes: NDArrayFloatType


def body_entry(body: BodyGeometry, *, flat: FlatCamera) -> dict[str, Any]:
    """The scene entry of one body, drawn where the real observation sees it.

    The center is the flat-camera position of the body center's apparent line of sight.
    The scene's depth convention puts a body at ``range_km`` along the optical axis, so
    the range is the center's depth along that axis, and each semi-axis in pixels is the
    radius over that depth and the flat camera's angle per pixel.  The scene's semi-axis
    a is the body's pole, its z axis; its semi-axis b is the body's x axis, which for a
    synchronously turning moon points at the planet, and its semi-axis c the y axis, so
    the three stay right-handed.  A body whose equatorial radii are equal leaves the
    sub-observer longitude out, since a turn about its pole draws it the same; the pole
    alone then fixes its latitude and in-plane turn.

    Parameters:
        body: The body's geometry from the real observation.
        flat: The flat camera of the scene.

    Returns:
        The entry.
    """
    center = np.asarray(body.center_km, dtype=np.float64)
    depth = float(center[2])
    v, u = (float(value) for value in flat.flat_from_los(center))
    per_px = depth * flat.rad_per_px
    radius_x, radius_y, radius_z = body.radii_km
    axes = np.asarray(body.axes, dtype=np.float64)
    scene_axes = np.stack([axes[:, 2], axes[:, 0], axes[:, 1]], axis=-1)
    rotation_z, latitude, longitude = body_orientation_deg(scene_axes, center_vu=(v, u), flat=flat)
    entry: dict[str, Any] = {
        'name': body.name,
        'center_v': round(v, 4),
        'center_u': round(u, 4),
        'semi_a_px': round(radius_z / per_px, 4),
        'semi_b_px': round(radius_x / per_px, 4),
        'semi_c_px': round(radius_y / per_px, 4),
        'range_km': round(depth, 3),
        'rotation_z': round(rotation_z, 5),
        'sub_observer_lat_deg': round(latitude, 5),
    }
    if radius_x != radius_y:
        entry['sub_observer_lon_deg'] = round(longitude, 5)
    return entry


def undrawn_in_view(obs: ObsSnapshotInst, config: Config) -> list[str]:
    """What is in the real frame that a twin does not draw.

    Parameters:
        obs: The real observation.
        config: The configuration.

    Returns:
        ``['rings']`` when rings are in view, else an empty list.
    """
    return ['rings'] if rings_in_view(obs, config) else []


def bodies_on_detector(obs: ObsSnapshotInst, config: Config) -> list[str]:
    """The bodies the real frame's detector shows, in the navigator's candidate order.

    Parameters:
        obs: The real observation.
        config: The configuration.

    Returns:
        The names of the bodies that overlap the detector.
    """
    # The extended field of view includes the navigator's padding, where a body is not in
    # the frame the twin replaces.
    return [
        name
        for name, entry in bodies_in_extfov(obs, config=config)
        if obs.inventory_body_in_fov(entry)
    ]


def _camera_vector(obs: ObsSnapshotInst, vector_j2000: Vector3) -> NDArrayFloatType:
    """A J2000 vector in the camera frame at the midtime."""
    transform = Frame.as_frame(obs.frame).wrt(Frame.J2000).transform_at_time(obs.midtime)
    rotated = transform.rotate(vector_j2000)
    assert rotated is not None
    return np.asarray(rotated.vals, dtype=np.float64)


def observed_bodies(obs: ObsSnapshotInst, names: Sequence[str]) -> list[BodyGeometry]:
    """Each named body as the real observation sees it.

    Parameters:
        obs: The real observation.
        names: The bodies' names.

    Returns:
        The bodies' geometry, in the order of ``names``.
    """
    bodies: list[BodyGeometry] = []
    for name in names:
        body = Body.as_body(name)
        obs_event = Event(obs.midtime, Vector3.ZERO, obs.path, obs.frame)
        departure, arrival = body.path.photon_to_event(obs_event)
        center = arrival.neg_arr_ap
        assert center is not None
        body_frame = Frame.as_frame(body.frame).wrt(Frame.J2000).transform_at_time(departure.time)
        axes = np.stack(
            [
                _camera_vector(obs, cast(Vector3, body_frame.unrotate(Vector3(unit))))
                for unit in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
            ],
            axis=-1,
        )
        surface_radii = getattr(body.surface, 'radii', None)
        if surface_radii is None:
            raise ValueError(f'oops holds no ellipsoid surface for {name}')
        radii = tuple(float(radius) for radius in surface_radii)
        bodies.append(
            BodyGeometry(
                name=name,
                center_km=np.asarray(center.vals, dtype=np.float64),
                radii_km=(radii[0], radii[1], radii[2]),
                axes=axes,
            )
        )
    return bodies


def _sun_direction(obs: ObsSnapshotInst, source: str) -> NDArrayFloatType:
    """The direction from a body's center to the Sun, in the camera frame.

    Parameters:
        obs: The real observation.
        source: The body whose center the Sun is seen from.

    Returns:
        The direction, not normalized.
    """
    body = Body.as_body(source)
    obs_event = Event(obs.midtime, Vector3.ZERO, obs.path, obs.frame)
    departure, _arrival = body.path.photon_to_event(obs_event)
    sun = Path.as_path('SUN').wrt(body.path, Frame.J2000).event_at_time(departure.time)
    return _camera_vector(obs, sun.pos)


def _star_entries(
    obs: ObsSnapshotInst,
    stars: Sequence[CatalogStar],
    *,
    flat: FlatCamera,
    planted_offset_vu: tuple[float, float],
    proper_motion: bool,
) -> list[dict[str, Any]]:
    """The scene's star entries, each at its flat-camera position.

    A star is kept when its predicted pixel, moved by the planted offset, is in the frame,
    which is where the real frame shows it.  Its entry states the flat position of its line
    of sight, which does not carry an offset or any of the camera's distortion.

    Parameters:
        obs: The real observation.
        stars: The selected catalog stars.
        flat: The flat camera of the scene.
        planted_offset_vu: The planted ``(dv, du)`` offset.
        proper_motion: Whether the stars are placed by their proper-motion positions.

    Returns:
        The entries, sorted by magnitude and then position.
    """
    size_v, size_u = float(flat.size_v), float(flat.size_u)
    kept = [
        star
        for star in stars
        if 0.0 <= float(star.v) + planted_offset_vu[0] < size_v
        and 0.0 <= float(star.u) + planted_offset_vu[1] < size_u
    ]
    if not kept:
        return []
    ra = np.array([float(getattr(s, 'ra_pm' if proper_motion else 'ra')) for s in kept])
    dec = np.array([float(getattr(s, 'dec_pm' if proper_motion else 'dec')) for s in kept])
    positions = flat.flat_from_los(_camera_los(obs, ra, dec))
    entries: list[dict[str, Any]] = []
    for star, (v, u) in zip(kept, positions, strict=True):
        entry: dict[str, Any] = {
            'name': twin_star_name(star),
            'v': round(float(v), 3),
            'u': round(float(u), 3),
            'vmag': round(float(star.vmag or 0.0), 2),
        }
        if star.spectral_class:
            entry['spectral_class'] = str(star.spectral_class)
        entries.append(entry)
    entries.sort(key=lambda entry: (entry['vmag'], entry['v'], entry['u'], entry['name']))
    return entries


def image_direction_deg(los: NDArrayFloatType) -> float:
    """The direction in the image toward a line of sight, as the stray-light ramp states it.

    Parameters:
        los: The line of sight in the camera frame (+X along u, +Y along v, +Z along the
            optical axis); it need not be a unit vector, and it may point behind the
            camera.

    Returns:
        The direction of the line of sight's image-plane part, in degrees from +v toward
        +u, in ``[0, 360)``.
    """
    return math.degrees(math.atan2(float(los[0]), float(los[1]))) % 360.0


def glare_source(obs: ObsSnapshotInst, on_detector: Sequence[str]) -> str | None:
    """The body whose glare a twin draws: the largest in apparent size, when off the detector.

    The candidates are the closest planet and the bodies oops lists as its children.

    Parameters:
        obs: The real observation.
        on_detector: The bodies on the detector.

    Returns:
        The largest candidate in apparent angular radius, or None when it is on the
        detector or the observation has no closest planet.
    """
    planet = obs.closest_planet
    if planet is None:
        return None
    candidates = [Body.as_body(planet), *Body.as_body(planet).children]
    sizes: dict[str, float] = {}
    for body in candidates:
        radii = getattr(body.surface, 'radii', None)
        if radii is None:
            continue
        distance = float(np.linalg.norm(observed_bodies(obs, [body.name])[0].center_km))
        sizes[body.name] = max(float(radius) for radius in radii) / distance
    if not sizes:
        return None
    largest = max(sizes, key=lambda name: sizes[name])
    return None if largest in on_detector else largest


@dataclass(frozen=True)
class GlareFit:
    """A linear ramp fitted to a frame's sky along a stated direction.

    Parameters:
        slope_per_px: The rise per pixel along the direction, in the frame's units.
        level: The fitted sky level at the frame's corner where the ramp is lowest.
        residual_rms: The root mean square of the kept blocks' residuals from the ramp.
        block_noise: The median standard error of a block's mean, which is the residual
            a ramp that fits the sky exactly would leave.
        blocks: How many blocks the fit kept.
    """

    slope_per_px: float
    level: float
    residual_rms: float
    block_noise: float
    blocks: int


def _clipped_block_means(blocks: NDArrayFloatType) -> tuple[NDArrayFloatType, NDArrayFloatType]:
    """The clipped mean of each block's pixels and its standard error.

    Parameters:
        blocks: The pixels, with each block's pixels along the last axis.

    Returns:
        The means and the standard errors, in the shape of the leading axes.
    """
    values = np.array(blocks, dtype=np.float64)
    for _ in range(_GLARE_CLIP_PASSES):
        median = np.nanmedian(values, axis=-1, keepdims=True)
        sigma = 1.4826 * np.nanmedian(np.abs(values - median), axis=-1, keepdims=True)
        # A block of integer DN can hold one value in most of its pixels; its spread
        # then stands for the robust sigma.
        sigma = np.where(sigma > 0.0, sigma, np.nanstd(values, axis=-1, keepdims=True))
        values = np.where(np.abs(blocks - median) <= _GLARE_CLIP_SIGMA * sigma, blocks, np.nan)
    count = np.sum(~np.isnan(values), axis=-1)
    means = np.nanmean(values, axis=-1)
    errors = np.nanstd(values, axis=-1) / np.sqrt(np.maximum(count, 1))
    return means, errors


def fit_glare_ramp(
    image: NDArrayFloatType, direction_deg: float, *, block_px: int = _GLARE_BLOCK_PX
) -> GlareFit:
    """Fit a linear ramp along a direction to a frame's sky.

    The frame is cut into square blocks, each the clipped mean of its pixels, and the
    block means are fitted by a level and a slope along the direction, by least squares
    repeated with the blocks far from the fit left out, so that a block on a body or a
    bright star drops out.

    Parameters:
        image: The frame.
        direction_deg: The direction the ramp rises toward, in degrees from +v toward +u.
        block_px: The width of a block, in pixels.

    Returns:
        The fit.
    """
    size_v, size_u = image.shape
    rows, cols = size_v // block_px, size_u // block_px
    blocks = (
        np.asarray(image[: rows * block_px, : cols * block_px], dtype=np.float64)
        .reshape(rows, block_px, cols, block_px)
        .transpose(0, 2, 1, 3)
        .reshape(rows, cols, block_px * block_px)
    )
    means, errors = _clipped_block_means(blocks)
    theta = math.radians(direction_deg)
    center_v = (np.arange(rows, dtype=np.float64) + 0.5) * block_px
    center_u = (np.arange(cols, dtype=np.float64) + 0.5) * block_px
    # Measured from the frame corner where the ramp is lowest, in pixel corner coordinates.
    low = min(0.0, math.cos(theta) * size_v) + min(0.0, math.sin(theta) * size_u)
    along = (
        math.cos(theta) * center_v[:, np.newaxis] + math.sin(theta) * center_u[np.newaxis, :]
    ).ravel() - low
    sky = means.ravel()
    design = np.stack([np.ones_like(along), along], axis=-1)
    keep = np.isfinite(sky)
    coefficients = np.zeros(2)
    for _ in range(_GLARE_CLIP_PASSES):
        coefficients = np.linalg.lstsq(design[keep], sky[keep], rcond=None)[0]
        residual = sky - design @ coefficients
        sigma = 1.4826 * float(np.median(np.abs(residual[keep] - np.median(residual[keep]))))
        if sigma == 0.0:
            # The kept blocks lie on the ramp, so no block is far from it.
            break
        keep = np.isfinite(sky) & (np.abs(residual) <= _GLARE_CLIP_SIGMA * sigma)
    residual = sky - design @ coefficients
    return GlareFit(
        slope_per_px=float(coefficients[1]),
        level=float(coefficients[0]),
        residual_rms=float(np.sqrt(np.mean(residual[keep] ** 2))),
        block_noise=float(np.median(errors.ravel()[keep])),
        blocks=int(np.sum(keep)),
    )


def units_per_signal(scene: dict[str, Any]) -> float:
    """How many of the frame's units a scene signal of 1.0 adds to a pixel.

    A calibrated frame is in I/F, which is the signal's own unit.  A raw CCD frame adds
    the charge a signal of 1.0 deposits, over the gain.

    Parameters:
        scene: The scene mapping.

    Returns:
        The frame's units per unit signal.

    Raises:
        ValueError: If the frame is raw DN from a vidicon, whose DN the signal does not
            set in proportion.
    """
    settings = resolve_render_settings(parse(Scene, scene, source='twin'))
    detector = settings.detector
    if calibration_map(detector, size_u=int(scene['size_u'])) is not None:
        return 1.0
    if detector.detector_model != 'ccd':
        raise ValueError(f'a raw {detector.detector_model} frame states no units per signal')
    return detector.electrons_per_signal / detector.gain_e_per_dn


def ramp_amplitude(
    slope_per_px: float, direction_deg: float, *, shape_vu: tuple[int, int], factor: int
) -> float:
    """The stray-light amplitude whose linear ramp rises by a slope per detector pixel.

    The renderer spans its ramp from 0 to the amplitude over the pixel centers of the
    frame on its render grid, ``factor`` render pixels to a detector pixel.

    Parameters:
        slope_per_px: The rise per detector pixel along the direction.
        direction_deg: The ramp's direction, in degrees from +v toward +u.
        shape_vu: The frame's rows and columns, in detector pixels.
        factor: The render grid's oversampling factor.

    Returns:
        The amplitude, in the units of the slope.
    """
    theta = math.radians(direction_deg)
    span_px = (shape_vu[0] - 1.0 / factor) * abs(math.cos(theta)) + (
        shape_vu[1] - 1.0 / factor
    ) * abs(math.sin(theta))
    return slope_per_px * span_px


def _glare_block(
    obs: ObsSnapshotInst, scene: dict[str, Any], *, source: str
) -> tuple[dict[str, Any] | None, str]:
    """The stray-light block of a twin's glare, and the note that describes its fit.

    Parameters:
        obs: The real observation.
        scene: The twin's scene so far.
        source: The body whose glare is drawn.

    Returns:
        The block, or None when the real sky does not rise toward the body, and the note.
    """
    los = observed_bodies(obs, [source])[0].center_km
    direction = image_direction_deg(los)
    off_axis = math.degrees(math.acos(float(los[2]) / float(np.linalg.norm(los))))
    fit = fit_glare_ramp(np.asarray(obs.data, dtype=np.float64), direction)
    shape_vu = (int(scene['size_v']), int(scene['size_u']))
    rise = ramp_amplitude(fit.slope_per_px, direction, shape_vu=shape_vu, factor=1)
    note = (
        f'glare from {source}, {off_axis:.1f} deg from the optical axis, toward '
        f'{direction:.2f} deg: the real sky rises {rise:.4g} across the frame along it, and '
        f'the ramp leaves a residual of {fit.residual_rms:.4g} over {fit.blocks} blocks '
        f'against a block noise of {fit.block_noise:.4g}'
    )
    if fit.slope_per_px <= 0.0:
        return None, f'{note}; the sky falls toward {source}, so the twin does not draw glare'
    factor = resolve_render_settings(parse(Scene, scene, source='twin')).grid.factor
    amplitude = ramp_amplitude(
        fit.slope_per_px / units_per_signal(scene), direction, shape_vu=shape_vu, factor=factor
    )
    block = {'amplitude': amplitude, 'direction_deg': round(direction, 5)}
    return block, note


def build_twin_scene(
    obs: ObsSnapshotInst,
    real_frame: RealFrame,
    *,
    config: Config,
    planted_offset_vu: tuple[float, float] = (0.0, 0.0),
) -> TwinScene:
    """The scene of a real frame's twin: its pointing error, stars, bodies, Sun, and glare.

    Parameters:
        obs: The real observation, loaded as the scene's ``real_frame`` loads it.
        real_frame: The dataset and image name that identify the observation.
        config: The configuration the observation was built with.
        planted_offset_vu: The planted ``(dv, du)`` pointing error, in pixels; the twin's
            stars appear at the flat positions turned by it.  The roll is zero.

    Returns:
        The scene and what it leaves out.

    Raises:
        ValueError: If no simulated instrument emulates the frame's camera, or the frame's
            exposure is not positive.
    """
    instrument = sim_instrument_for_camera(observation_camera(obs, config))
    entry = load_instrument_catalog().entry(instrument)
    shape_vu = (int(obs.data_shape_vu[0]), int(obs.data_shape_vu[1]))
    native = entry.native_frame_size_px
    binning = native // shape_vu[0] if native is not None and native % shape_vu[0] == 0 else 1
    exposure = float(obs.texp)
    if not exposure > 0.0:
        raise ValueError(f'the frame does not state a positive exposure ({exposure})')
    notes: list[str] = []
    detector: dict[str, Any] = {
        'sky_pixel_scale_arcsec': round(on_axis_plate_scale_arcsec(obs, binning=binning), 6)
    }
    if binning > 1:
        detector['binning'] = binning
    settings = obs.twin_frame_settings()
    if settings.filter_name is not None:
        if canonical_filter(instrument, settings.filter_name) in cataloged_filters(instrument):
            detector['filter'] = canonical_filter(instrument, settings.filter_name)
        else:
            notes.append(f'filter {settings.filter_name} is not cataloged for {instrument}')
    if settings.gain_state is not None:
        detector['gain_state'] = settings.gain_state
    scene: dict[str, Any] = {
        'instrument': instrument,
        'size_v': shape_vu[0],
        'size_u': shape_vu[1],
        # The scene needs a seed; the image's name gives the same one on every run.
        'random_seed': zlib.crc32(real_frame.image.encode('utf-8')) & 0x7FFFFFFF,
        'exposure_sec': exposure,
        'time': float(obs.midtime),
        # The camera's cataloged optics, noise, cosmic rays, and artifact modes, which
        # every real frame from the camera carries.
        'artifacts': {'instrument_defaults': True},
        'detector': detector,
        'offset_v': float(planted_offset_vu[0]),
        'offset_u': float(planted_offset_vu[1]),
        'real_frame': {'dataset': real_frame.dataset, 'image': real_frame.image},
    }
    selection = select_twin_stars(obs, instrument=instrument, exposure_sec=exposure, config=config)
    scene['stars'] = _star_entries(
        obs,
        selection.stars,
        flat=FlatCamera.of_scene(scene),
        planted_offset_vu=planted_offset_vu,
        proper_motion=config.sky.stars.proper_motion,
    )
    flat = FlatCamera.of_scene(scene)
    names = bodies_on_detector(obs, config)
    if names:
        bodies = observed_bodies(obs, names)
        scene['bodies'] = [body_entry(body, flat=flat) for body in bodies]
        # The real camera is a pinhole, so every body is drawn in perspective.
        scene['camera_projection'] = 'perspective'
        planet = obs.closest_planet
        source = planet if planet is not None and planet in names else names[0]
        illumination, phase = sun_angles_deg(_sun_direction(obs, source))
        scene['sun'] = {
            'illumination_angle': round(illumination, 5),
            'phase_angle': round(phase, 5),
        }
        shapes = config.sky.bodies.shape
        for name in names:
            shape = shapes.get(name.upper())
            if shape is not None and shape.shape_class_hint in ('irregular', 'highly_irregular'):
                notes.append(f'{name} is irregular and is drawn as the ellipsoid of its radii')
            if name.upper() not in config.sky.bodies.albedo:
                notes.append(
                    f'{name} has no row in the albedo table and is drawn with the default '
                    'albedo and photometric law'
                )
    glare_body = glare_source(obs, names)
    if glare_body is not None:
        block, note = _glare_block(obs, scene, source=glare_body)
        notes.append(note)
        if block is not None:
            scene['optics'] = {'stray_light': block}
    return TwinScene(scene=scene, undrawn=undrawn_in_view(obs, config), notes=notes)
