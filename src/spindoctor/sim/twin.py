"""The scene file of a simulated twin of a real frame.

A scene that sets a ``real_frame`` is the twin of that frame (see
:mod:`spindoctor.obs.sim_real_frame`): the renderer draws it through the simulator's flat
camera, and the loader warps the drawing through the real camera model.  This module
writes such a scene from the real observation, so that the twin holds what the real
frame holds, each object drawn where its line of sight falls in the real frame.

A twin holds the camera and its settings, the planted pointing error, the catalog stars
(see :mod:`spindoctor.sim.twin_stars`), the stars fainter than the catalog's limit as a
``sky_counts`` block, each body on the detector, and the Sun.  For Saturn it also holds
the main rings (:mod:`spindoctor.sim.twin_rings`), each region at the brightness measured
on the real frame (:mod:`spindoctor.sim.twin_ring_brightness`).  An unmeasured region is
drawn at the median of the frame's measured factors, or at the packaged albedo when the
frame has no measured region, and the twin's notes give the reason and the factor drawn.
When no main ring is in view and the rings shadow the planet's lit surface, the twin draws
them for that shadow alone, at the packaged albedo.  A twin does not draw every ring.
:func:`undrawn_in_view` lists the parts of the rings left out of the twin, and any planet
whose rings cannot be drawn, so the run log shows that the twin of a ring frame is
incomplete.  A body whose shape class is irregular is drawn as the ellipsoid of its radii,
and the twin's notes record that.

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
"""

import math
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
from oops import Body, Event, Frame, Path, Vector3

from spindoctor.config import Config
from spindoctor.config.sections_rings import RingCatalog
from spindoctor.obs.obs_snapshot_inst import ObsSnapshotInst
from spindoctor.obs.sim_real_frame import (
    CameraKey,
    FlatCamera,
    observation_camera,
    on_axis_plate_scale_arcsec,
    scene_camera,
)
from spindoctor.sim.instruments.catalog import load_instrument_catalog, sim_instrument_names
from spindoctor.sim.instruments.resolvers import (
    canonical_filter,
    cataloged_filters,
    has_surface_scale,
    resolve_detector_defaults,
)
from spindoctor.sim.instruments.sun_distance import KM_PER_AU
from spindoctor.sim.scene.truth import RealFrame
from spindoctor.sim.shared.body_view import sight_turn
from spindoctor.sim.twin_ring_brightness import (
    measure_ring_factors,
    stand_in_factors,
    stand_in_notes,
)
from spindoctor.sim.twin_ring_plane import (
    RingPlane,
    RingView,
    camera_vector,
    observed_ring_plane,
    ring_planet_entry,
    ring_system_entry,
)
from spindoctor.sim.twin_rings import SATURN_RING_REGIONS, ring_features_for_view, undrawn_rings
from spindoctor.sim.twin_stars import (
    CatalogStar,
    select_twin_stars,
    twin_star_name,
)
from spindoctor.support.stable_math import stable_matmul3
from spindoctor.support.types import NDArrayFloatType

__all__ = [
    'BodyGeometry',
    'TwinScene',
    'body_entry',
    'body_orientation_deg',
    'build_twin_scene',
    'observed_bodies',
    'ring_planet',
    'sim_instrument_for_camera',
    'sun_angles_deg',
    'undrawn_in_view',
]

# The planets whose rings are drawn in a twin: those with a stored optical-depth profile.
_RING_PROFILE_PLANETS = ('SATURN',)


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


def ring_planet(view: RingView) -> str | None:
    """The planet whose rings are drawn in the twin, when its drawable rings or their shadow
    are in view.

    The drawable rings of Saturn are its main ring regions, the radii covered by the
    stored optical-depth profile.

    Parameters:
        view: The frame's ring view.

    Returns:
        The planet's name in upper case, or None.  The name is returned when a ring
        optical-depth profile is stored for the planet, which is true of Saturn alone, and
        a sampled pixel sees a drawable part of the rings (:attr:`RingView.radii`).  It is
        also returned when, for a sampled pixel that sees the planet's lit surface, the
        sunlight reaching that point crosses a drawable part
        (:attr:`RingView.shadow_radii`).
    """
    planet = view.planet
    if planet is None or planet.upper() not in _RING_PROFILE_PLANETS:
        return None
    if _drawable(view.radii) or _drawable(view.shadow_radii):
        return planet.upper()
    return None


def _drawable(radii_km: NDArrayFloatType) -> bool:
    """Whether any of the ring-plane radii, in km, lies in a main ring region of Saturn."""
    low = min(inner for inner, _outer in SATURN_RING_REGIONS.values())
    high = max(outer for _inner, outer in SATURN_RING_REGIONS.values())
    return bool(((radii_km >= low) & (radii_km < high)).any())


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
    on_axis = stable_matmul3(turn.T, np.asarray(axes, dtype=np.float64))
    # Rows v, u, and toward the observer; columns the axes a, b, and c.
    full = np.stack([on_axis[1], on_axis[0], -on_axis[2]])
    toward = full[2]
    lat = math.asin(min(1.0, max(-1.0, float(toward[0]))))
    lon = math.atan2(float(toward[1]), float(toward[2]))
    cos_lat, sin_lat = math.cos(lat), math.sin(lat)
    cos_lon, sin_lon = math.cos(lon), math.sin(lon)
    tilt = np.array([[cos_lat, 0.0, -sin_lat], [0.0, 1.0, 0.0], [sin_lat, 0.0, cos_lat]])
    spin = np.array([[1.0, 0.0, 0.0], [0.0, cos_lon, -sin_lon], [0.0, sin_lon, cos_lon]])
    in_plane = stable_matmul3(full, stable_matmul3(tilt, spin).T)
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

    The center is the flat-camera position of the body center's apparent line of sight. The
    scene sees a body from ``range_km`` along that line of sight (the renderer's
    :class:`~spindoctor.sim.shared.body_view.BodyView` and the simulated observation's body
    both stand on it), so the range is the distance to the center and each semi-axis is the
    body's radius in km.  The
    scene's semi-axis a is the body's pole, its z axis; its semi-axis b is the body's x axis,
    which for a synchronously turning moon points at the planet, and its semi-axis c the y
    axis, so the three stay right-handed.  A body whose equatorial radii are equal leaves the
    sub-observer longitude out, since a turn about its pole draws it the same; the pole alone
    then fixes its latitude and in-plane turn.

    Parameters:
        body: The body's geometry from the real observation.
        flat: The flat camera of the scene.

    Returns:
        The entry.
    """
    center = np.asarray(body.center_km, dtype=np.float64)
    distance = float(np.linalg.norm(center))
    v, u = (float(value) for value in flat.flat_from_los(center))
    radius_x, radius_y, radius_z = body.radii_km
    axes = np.asarray(body.axes, dtype=np.float64)
    scene_axes = np.stack([axes[:, 2], axes[:, 0], axes[:, 1]], axis=-1)
    rotation_z, latitude, longitude = body_orientation_deg(scene_axes, center_vu=(v, u), flat=flat)
    entry: dict[str, Any] = {
        'name': body.name,
        'center_v': round(v, 4),
        'center_u': round(u, 4),
        'semi_a_km': float(radius_z),
        'semi_b_km': float(radius_x),
        'semi_c_km': float(radius_y),
        'range_km': round(distance, 3),
        'rotation_z': round(rotation_z, 5),
        'sub_observer_lat_deg': round(latitude, 5),
    }
    if radius_x != radius_y:
        entry['sub_observer_lon_deg'] = round(longitude, 5)
    return entry


def undrawn_in_view(view: RingView, config: Config, *, undrawn: Mapping[str, str]) -> list[str]:
    """What is in the real frame that a twin does not draw.

    Parameters:
        view: The frame's ring view.
        config: The configuration, which holds the ring catalogs.
        undrawn: The reason each region of Saturn's main rings left out of the twin is
            left out, by region name.

    Returns:
        One line for each part of the rings in view and left out of the twin.  For another
        planet, one line covers its rings as a whole, when a sampled pixel sees the ring
        plane inside the radii of the planet's ring catalog, since the simulator stores an
        optical-depth profile for Saturn alone.  For Saturn, the lines are those of
        :func:`~spindoctor.sim.twin_rings.undrawn_rings`.
    """
    planet = view.planet
    if planet is None:
        return []
    radii = view.radii
    if planet.upper() in _RING_PROFILE_PLANETS:
        return undrawn_rings(radii, undrawn=undrawn)
    catalog = view.obs.ring_catalog(planet, config.sky.rings.ring_features)
    extent = None if catalog is None else _ring_extent_km(catalog)
    if extent is None or not ((radii >= extent[0]) & (radii <= extent[1])).any():
        return []
    return [f'{planet.upper()} rings (no optical-depth profile is stored for the planet)']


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


def bodies_on_detector(
    obs: ObsSnapshotInst,
    config: Config,
    *,
    flat: FlatCamera,
    planted_offset_vu: tuple[float, float],
) -> list[str]:
    """The bodies the twin's detector shows, in the navigator's candidate order.

    A body is kept when oops's inventory finds it unobscured inside the detector's field of
    view widened by the planted offset, which the twin's camera map applies.  The inventory's
    test is angular, so it holds for a planet that fills much of the frame, where a pixel box
    around the center (the angular radius over the plate scale, as the navigator's extended
    field of view uses) does not bound the limb.

    Parameters:
        obs: The real observation.
        config: The configuration, whose body lists give the candidates.
        flat: The flat camera of the scene, whose angle per pixel turns the offset into an
            angle.
        planted_offset_vu: The planted ``(dv, du)`` pointing error, in pixels.

    Returns:
        The names of the bodies that overlap the detector.
    """
    candidates = obs.candidate_bodies(config)
    if not candidates:
        return []
    border = math.hypot(*planted_offset_vu) * flat.rad_per_px
    inventory = cast(
        dict[str, dict[str, Any]],
        obs.inventory(candidates, expand=border, return_type='full'),
    )
    return [name for name in candidates if name in inventory and inventory[name]['inside']]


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
                camera_vector(obs, cast(Vector3, body_frame.unrotate(Vector3(unit))))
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


def sun_entry(sun_km: NDArrayFloatType, *, sun_scaled: bool) -> dict[str, float]:
    """The scene's Sun for the vector from a body's center to the Sun.

    For a camera whose surface scale follows the Sun distance, the distance is that body's
    own, so a frame of any planet's system takes the light of its distance from the Sun
    rather than that of the camera's default body.  The scene of another camera cannot
    state a distance.

    Parameters:
        sun_km: The vector from the body's center to the Sun in the camera frame, in km.
        sun_scaled: Whether the frame's surface scale follows the Sun distance
            (:func:`~spindoctor.sim.instruments.resolvers.has_surface_scale`).

    Returns:
        The ``illumination_angle`` and ``phase_angle`` in degrees, and the ``distance_au``
        when ``sun_scaled`` is True.
    """
    illumination, phase = sun_angles_deg(sun_km)
    entry = {'illumination_angle': round(illumination, 5), 'phase_angle': round(phase, 5)}
    if sun_scaled:
        entry['distance_au'] = round(float(np.linalg.norm(sun_km)) / KM_PER_AU, 6)
    return entry


def _sun_direction(obs: ObsSnapshotInst, source: str) -> NDArrayFloatType:
    """The direction from a body's center to the Sun, in the camera frame.

    Parameters:
        obs: The real observation.
        source: The body whose center the Sun is seen from.

    Returns:
        The vector from the body's center to the Sun, in km.
    """
    body = Body.as_body(source)
    obs_event = Event(obs.midtime, Vector3.ZERO, obs.path, obs.frame)
    departure, _arrival = body.path.photon_to_event(obs_event)
    sun = Path.as_path('SUN').wrt(body.path, Frame.J2000).event_at_time(departure.time)
    return camera_vector(obs, sun.pos)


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


def _camera_scene(
    obs: ObsSnapshotInst,
    real_frame: RealFrame,
    instrument: str,
    *,
    binning: int,
    planted_offset_vu: tuple[float, float],
) -> dict[str, Any]:
    """The twin's scene before its stars and bodies: its camera, time, and pointing error.

    Parameters:
        obs: The real observation.
        real_frame: The dataset and image name that identify the observation.
        instrument: The simulated instrument that emulates the frame's camera.
        binning: The frame's binning.
        planted_offset_vu: The planted ``(dv, du)`` pointing error, in pixels.

    Returns:
        The scene.

    Raises:
        ValueError: If the frame's exposure is not positive, or the frame's filter is not
            cataloged by the instrument.
    """
    exposure = float(obs.texp)
    if not exposure > 0.0:
        raise ValueError(f'the frame does not state a positive exposure ({exposure})')
    return {
        'instrument': instrument,
        'size_v': int(obs.data_shape_vu[0]),
        'size_u': int(obs.data_shape_vu[1]),
        # The scene needs a seed; the image's name gives the same one on every run.
        'random_seed': zlib.crc32(real_frame.image.encode('utf-8')) & 0x7FFFFFFF,
        'exposure_sec': exposure,
        'time': float(obs.midtime),
        # The camera's cataloged optics, noise, cosmic rays, and artifact modes, which
        # every real frame from the camera carries.
        'artifacts': {'instrument_defaults': True},
        'detector': _detector_entry(obs, instrument, binning=binning),
        'offset_v': float(planted_offset_vu[0]),
        'offset_u': float(planted_offset_vu[1]),
        'real_frame': {'dataset': real_frame.dataset, 'image': real_frame.image},
    }


def _detector_entry(obs: ObsSnapshotInst, instrument: str, *, binning: int) -> dict[str, Any]:
    """The twin's ``detector`` block: its plate scale, binning, filter, and gain state.

    Parameters:
        obs: The real observation.
        instrument: The simulated instrument that emulates the frame's camera.
        binning: The frame's binning.

    Returns:
        The block.  The binning is left out when it is 1, and the filter and the gain
        state are left out when the frame does not state them.

    Raises:
        ValueError: If the frame's filter is not cataloged by the instrument.
    """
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
            # A scene refuses an uncataloged filter, and a twin that dropped it would
            # stand in at the camera's CLEAR or nominal scale.
            raise ValueError(
                f'the frame filter {settings.filter_name} is not cataloged for sim '
                f'instrument {instrument!r}, so no twin can render in it; cataloged filters: '
                f'{list(cataloged_filters(instrument))}'
            )
    if settings.gain_state is not None:
        detector['gain_state'] = settings.gain_state
    return detector


def _add_bodies(
    scene: dict[str, Any],
    obs: ObsSnapshotInst,
    names: Sequence[str],
    *,
    config: Config,
    flat: FlatCamera,
    sun_scaled: bool,
) -> list[str]:
    """Add the bodies, drawn in perspective, and the Sun to a twin's scene.

    Parameters:
        scene: The twin's scene, which is changed in place.
        obs: The real observation.
        names: The bodies to draw, at least one.
        config: The configuration, whose body tables give the shapes and the albedos.
        flat: The flat camera of the scene.
        sun_scaled: Whether the frame's surface scale follows the Sun distance.

    Returns:
        A note for each irregular body, which is drawn as the ellipsoid of its radii, and
        for each body without a row in the albedo table.
    """
    scene['bodies'] = [body_entry(body, flat=flat) for body in observed_bodies(obs, names)]
    # The real camera is a pinhole, so every body is drawn in perspective.
    scene['camera_projection'] = 'perspective'
    planet = obs.closest_planet
    source = planet if planet is not None and planet in names else names[0]
    scene['sun'] = sun_entry(_sun_direction(obs, source), sun_scaled=sun_scaled)
    notes = []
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
    return notes


def _ring_host(view: RingView, names: Sequence[str]) -> tuple[str | None, dict[str, str]]:
    """The planet whose rings the twin draws, or why each region of the rings is left out.

    The rings need their planet in the scene for the shadows and the ring plane, even when
    the planet lies far off the detector.  The flat camera projects a body's center only
    when the center lies in front of the camera.  A camera that looks away from the planet
    has the planet behind it, and then the rings are left out.

    Parameters:
        view: The frame's ring view.
        names: The bodies on the detector.

    Returns:
        The planet's name in upper case (:func:`ring_planet`), or None when its rings are
        not drawn.  The second item is the reason each region of the main rings is left
        out, by region name.  It is empty unless the planet lies behind the camera.
    """
    ring_host = ring_planet(view)
    if ring_host is None or ring_host in names:
        return ring_host, {}
    if observed_bodies(view.obs, [ring_host])[0].center_km[2] > 0.0:
        return ring_host, {}
    reason = (
        f'{ring_host} lies behind the camera, and the twin can project a center only when '
        'the center lies in front of the camera'
    )
    return None, dict.fromkeys(SATURN_RING_REGIONS, reason)


def _region_factors(
    scene: dict[str, Any], view: RingView, plane: RingPlane, *, config: Config, offset_known: bool
) -> tuple[dict[str, float], list[str]]:
    """Each region's factor, measured on the real frame or a stand-in, with the notes.

    Parameters:
        scene: The twin's scene, with its ring system and without ring features.
        view: The frame's ring view, with a drawable ring in view.
        plane: The ring plane.
        config: The configuration, which holds the ring catalogs.
        offset_known: Whether the planted offset is the frame's navigated one.

    Returns:
        The factor of every region
        (:func:`~spindoctor.sim.twin_ring_brightness.stand_in_factors`), and a note for
        each region in view that gives its factor and where it comes from.
    """
    brightness = measure_ring_factors(view, scene, plane, offset_known=offset_known, config=config)
    factors = stand_in_factors(brightness.factors)
    notes = [
        f'ring region {name} is drawn at {factor:.4f} times its packaged albedo, '
        f'measured on {brightness.pixels[name]} clean pixels'
        for name, factor in brightness.factors.items()
    ]
    return factors, notes + stand_in_notes(brightness, factors)


def _add_rings(
    scene: dict[str, Any],
    view: RingView,
    *,
    config: Config,
    flat: FlatCamera,
    offset_known: bool,
) -> list[str]:
    """Add the ring planet's pose, the ring system, and its features to a twin's scene.

    Each region in view is drawn at the factor measured on the real frame, or at a
    stand-in factor (:func:`~spindoctor.sim.twin_ring_brightness.stand_in_factors`).  When
    no drawable ring is in view, the rings are drawn for their shadow on the planet alone,
    at the packaged albedo.

    Parameters:
        scene: The twin's scene, with its bodies and its Sun, which is changed in place.
        view: The frame's ring view.
        config: The configuration, which holds the ring catalogs.
        flat: The flat camera of the scene.
        offset_known: Whether the planted offset is the frame's navigated one.

    Returns:
        The notes: each region's factor and where it comes from, and what the drawn
        features leave out of the catalog.
    """
    obs = view.obs
    plane = observed_ring_plane(view, flat=flat)
    scene['bodies'] = [
        ring_planet_entry(entry, plane) if entry['name'] == plane.planet else entry
        for entry in scene['bodies']
    ]
    scene['ring_system'] = ring_system_entry(plane)
    # The rings' shadow on the planet needs the rings where the sunlight crosses them on
    # its way to the planet's visible surface.
    crossings = view.shadow_radii
    shadow_km = (float(crossings.min()), float(crossings.max())) if crossings.size else None
    if _drawable(view.radii):
        view_km = (float(view.radii.min()), float(view.radii.max()))
        factors, notes = _region_factors(
            scene, view, plane, config=config, offset_known=offset_known
        )
    else:
        # No drawable ring is in view, so the rings are drawn for their shadow alone
        # (ring_planet), and the view is the shadow's span.  A region out of view does not
        # need a measured factor.  Its light does not reach the frame, and its shadow
        # depends only on its optical depth.  A factor of 1 draws the packaged albedo.
        assert shadow_km is not None
        view_km = shadow_km
        factors = dict.fromkeys(SATURN_RING_REGIONS, 1.0)
        notes = [
            f'no drawable ring of {plane.planet} is in view, and the rings are drawn '
            'at their packaged albedo for their shadow on the planet alone'
        ]
    rings = ring_features_for_view(
        time=float(obs.midtime),
        radii_km=view_km,
        factors=factors,
        config=config,
        catalog_longitude_deg=plane.catalog_longitude_deg,
        light_time_s=plane.light_time_s,
        shadow_radii_km=shadow_km,
    )
    scene['ring_system']['features'] = rings.features
    scene['ring_epoch'] = rings.ring_epoch
    return notes + rings.notes


def build_twin_scene(
    obs: ObsSnapshotInst,
    real_frame: RealFrame,
    *,
    config: Config,
    planted_offset_vu: tuple[float, float] = (0.0, 0.0),
    planted_offset_known: bool = True,
) -> TwinScene:
    """The scene of a real frame's twin: its camera, pointing error, stars, bodies, Sun,
    and rings.

    Parameters:
        obs: The real observation, loaded as the scene's ``real_frame`` loads it.
        real_frame: The dataset and image name that identify the observation.
        config: The configuration the observation was built with.
        planted_offset_vu: The planted ``(dv, du)`` pointing error, in pixels; the twin's
            stars appear at the flat positions turned by it.  The roll is zero.
        planted_offset_known: Whether the planted offset is the frame's navigated one, as
            it is by default.  When it is not, the real frame's pointing error is unknown,
            and the ring brightness fit's margins grow from 3 to 25 pixels.

    Returns:
        The scene and what it leaves out.

    Raises:
        ValueError: If no simulated instrument emulates the frame's camera, the frame's
            exposure is not positive, or the frame's filter is not cataloged by the
            instrument.
    """
    instrument = sim_instrument_for_camera(observation_camera(obs, config))
    native = load_instrument_catalog().entry(instrument).native_frame_size_px
    size_v = int(obs.data_shape_vu[0])
    binning = native // size_v if native is not None and native % size_v == 0 else 1
    scene = _camera_scene(
        obs, real_frame, instrument, binning=binning, planted_offset_vu=planted_offset_vu
    )
    selection = select_twin_stars(
        obs, instrument=instrument, exposure_sec=scene['exposure_sec'], config=config
    )
    flat = FlatCamera.of_scene(scene)
    scene['stars'] = _star_entries(
        obs,
        selection.stars,
        flat=flat,
        planted_offset_vu=planted_offset_vu,
        proper_motion=config.sky.stars.proper_motion,
    )
    if selection.sky_counts is not None:
        scene['sky_counts'] = selection.sky_counts
    view = RingView(obs, planted_offset_vu=planted_offset_vu)
    names = bodies_on_detector(obs, config, flat=flat, planted_offset_vu=planted_offset_vu)
    ring_host, ring_reasons = _ring_host(view, names)
    if ring_host is not None and ring_host not in names:
        names = [ring_host, *names]
    sun_scaled = has_surface_scale(
        instrument, detector_model=resolve_detector_defaults(instrument, binning).detector_model
    )
    notes: list[str] = []
    if names:
        notes += _add_bodies(scene, obs, names, config=config, flat=flat, sun_scaled=sun_scaled)
        if ring_host is not None:
            notes += _add_rings(
                scene,
                view,
                config=config,
                flat=flat,
                offset_known=planted_offset_known,
            )
    elif sun_scaled:
        # No body gives the Sun's geometry, so the scene states the spacecraft's own
        # distance; the DN scale would otherwise take the camera's default distance.
        scene['sun'] = {'distance_au': round(obs.sun_distance_au(), 6)}
    undrawn = undrawn_in_view(view, config, undrawn=ring_reasons)
    return TwinScene(scene=scene, undrawn=undrawn, notes=notes)
