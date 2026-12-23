"""Observation snapshot backed by a simulated-image scene.

:class:`ObsSim` wraps a rendered sim scene as an oops ``Snapshot`` with a flat
FOV and dummy geometry, so the standard navigation pipeline runs on it exactly
as on a real frame.  The observation carries the rendered image and the navigator
view of the scene, ``obs.nav_params`` (the information boundary -- see
:func:`spindoctor.sim.scene.boundary.build_nav_params`), and only that of the
scene.  The full scene and the renderer's records are a separate :class:`SimTruth`,
which only :meth:`ObsSim.from_file_with_truth` returns.
"""

import dataclasses
import itertools
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import oops
from filecache import FCPath
from oops.body import Body
from oops.frame import Cmatrix
from oops.observation import Snapshot
from oops.path import LinearPath
from oops.surface import Ellipsoid
from starcat import StarCatalog

from spindoctor.config import DEFAULT_CONFIG, IMAGE_LOGGER, Config, logged_section
from spindoctor.config.sections_camera import CameraBlock
from spindoctor.obs.obs_snapshot_inst import (
    ObsSnapshotInst,
    OopsBodyKey,
    StarCatalogName,
)
from spindoctor.obs.sim_oops_ring import (
    OopsRingNames,
    register_ring_system,
    ring_system_of,
)
from spindoctor.obs.sim_real_frame import (
    check_scene_matches_frame,
    load_real_frame,
    render_navigated_frame,
)
from spindoctor.obs.sim_star_catalog import SimStarCatalog, build_sim_star_catalog
from spindoctor.schema import parse
from spindoctor.sim.instruments.navigator_link import (
    navigator_readout_state,
    navigator_star_photometry_state,
    resolve_extfov_margin,
    scene_body_shape_config,
    scene_camera_block,
)
from spindoctor.sim.render.settings import resolve_render_settings
from spindoctor.sim.scene.boundary import build_nav_params
from spindoctor.sim.scene.idealized import (
    DEFAULT_EXPOSURE_SEC,
    IdealizedBody,
    NavigatorScene,
)
from spindoctor.sim.scene.io import load_sim_scene
from spindoctor.sim.scene.rules_instrument_config import check_rotation_band_is_fitted
from spindoctor.sim.scene.truth import Scene
from spindoctor.sim.scene.validate import validate_scene
from spindoctor.sim.shared.body_view import BodyView, sight_turn
from spindoctor.sim.shared.lighting import camera_frame_light
from spindoctor.support.types import NDArrayAnyType, NDArrayBoolType, PathLike

if TYPE_CHECKING:  # pragma: no cover - typing-only import
    from spindoctor.config.sections_rings import RingCatalog


@dataclasses.dataclass(frozen=True)
class SimTruth:
    """What the image side knows about a simulated frame and the navigator may not.

    It is never stored on the observation, so no navigator model, which holds only the
    observation, can reach it.  A caller that needs it, such as the backplane stage or a
    test, asks :meth:`ObsSim.from_file_with_truth` for it.
    """

    scene: dict[str, Any]
    """The full scene, truth included: the planted offset, the seed, and the rest."""

    inventory: dict[str, Any]
    """The renderer's per-body inventory, keyed by body name."""

    body_order_near_to_far: list[str]
    """The rendered bodies' names, nearest first."""

    body_index_map: NDArrayAnyType | None
    """Which body each pixel shows, or None for a scene without bodies."""

    body_mask_map: dict[str, NDArrayBoolType]
    """Each rendered body's full-frame mask, keyed by body name."""


_OBSERVATION_COUNTER = itertools.count(1)
"""Numbers each observation's oops names; oops keeps its registries for the whole run."""

_REFERENCE_SPEED_KM_S = 1.0e-6
"""The speed every oops path of a scene shares.  oops divides by an event's speed when it
corrects for aberration, so a path at rest masks every backplane; a speed common to the
observer, the bodies, and the lights leaves their relative motion zero."""

_LIGHT_DISTANCE_FACTOR = 1.0e3
"""How many body ranges away the light of each body sits."""

_CAMERA_RA_DEC_DEG = (180.0, 10.0)
"""The sky direction the camera's boresight points at, ``(ra, dec)`` in degrees.

The scene is drawn with the boresight on the third axis of its frame.  Pointing that axis
at J2000's, the celestial pole, would leave right ascension undefined across the frame, so
the camera frame is turned off the pole and away from the right ascension wrap."""


def _camera_matrix() -> NDArrayAnyType:
    """The rotation from J2000 to the camera frame, whose rows are the camera's axes.

    The camera's x axis (u) points east, its z axis (the boresight) at
    :data:`_CAMERA_RA_DEC_DEG`, and its y axis (v) completes the right-handed frame.

    Returns:
        The 3 by 3 matrix that takes a J2000 vector to the camera frame.
    """
    ra, dec = (math.radians(angle) for angle in _CAMERA_RA_DEC_DEG)
    boresight = np.array(
        [math.cos(dec) * math.cos(ra), math.cos(dec) * math.sin(ra), math.sin(dec)]
    )
    axis_u = np.array([-math.sin(ra), math.cos(ra), 0.0])
    return np.array([axis_u, np.cross(boresight, axis_u), boresight])


_SECONDS_PER_DAY = 86400.0
"""The seconds in a day, by which the scene's ring time becomes days of a pattern rate."""


@dataclasses.dataclass(frozen=True)
class OopsGeometry:
    """What a scene registers in oops: the camera, its observer, and the scene's bodies."""

    fov: oops.fov.FlatFOV
    """The frame's field of view."""

    observer_id: str
    """The observer's path."""

    frame_id: str
    """The camera frame, which every path and body frame of the scene is placed in."""

    names: dict[str, 'OopsBodyNames']
    """Each ellipsoid body's oops names, keyed by the upper-cased body name."""

    ring: OopsRingNames | None = None
    """The ring system's oops names, or None when oops cannot hold the scene's ring system."""


@dataclasses.dataclass(frozen=True)
class OopsBodyNames:
    """The names under which one ellipsoid body of a scene is registered in oops."""

    body: str
    light: str
    scene_range_km: float
    """The body's range, at which oops holds it."""


def _is_ellipsoid(body: IdealizedBody) -> bool:
    """Whether a body of the navigator's view is an ellipsoid, which oops can draw."""
    return body.shape_model in (None, 'ellipsoid')


def _semi_axes_ab_px(body: IdealizedBody) -> tuple[float, float]:
    """The body's semi-axes a and b in pixels, with the defaults oops is given.

    Semi-axis a defaults to 1 pixel and semi-axis b to semi-axis a.  The ellipsoid
    registered in oops and the haze radius read their axes here and agree.
    """
    semi_a = float(body.semi_a_px or 1.0)
    return semi_a, float(body.semi_b_px or semi_a)


def _body_axes(body: IdealizedBody) -> tuple[Any, Any, Any]:
    """The body's pole, semi-axis b, and semi-axis c as unit vectors in the camera frame.

    The camera frame is x along u, y along v, z away from the
    observer.  The pole starts on +v with semi-axis b on +u and semi-axis c toward the
    observer.  The sub-observer longitude turns the body about the pole, carrying the
    point below the observer from the end of semi-axis c toward the end of semi-axis b,
    the sub-observer latitude tips the pole toward the observer, and then the in-plane
    rotation turns all three about the line of sight, the same placement as the image
    renderer's.
    """
    lat = math.radians(body.sub_observer_lat_deg or 0.0)
    lon = math.radians(body.sub_observer_lon_deg or 0.0)
    rot = math.radians(body.rotation_z or 0.0)
    pole = np.array([0.0, math.cos(lat), -math.sin(lat)])
    if lon == 0.0:
        axis_b = np.array([1.0, 0.0, 0.0])
        axis_c = np.array([0.0, -math.sin(lat), -math.cos(lat)])
    else:
        cos_lon, sin_lon = math.cos(lon), math.sin(lon)
        axis_b = np.array([cos_lon, -math.sin(lat) * sin_lon, -math.cos(lat) * sin_lon])
        axis_c = np.array([-sin_lon, -math.sin(lat) * cos_lon, -math.cos(lat) * cos_lon])
    cos_r, sin_r = math.cos(rot), math.sin(rot)
    turn = np.array([[cos_r, -sin_r, 0.0], [sin_r, cos_r, 0.0], [0.0, 0.0, 1.0]])
    return turn @ pole, turn @ axis_b, turn @ axis_c


def _with_rotation_fit(inst_config: CameraBlock, sim_params: Mapping[str, Any]) -> CameraBlock:
    """The camera block with the scene's own ``fit_camera_rotation``, when it sets one.

    The scene's top-level ``fit_camera_rotation`` wins over the one in its
    ``instrument_config``, the order in which the rotation-band check reads them.

    In reality ``fit_camera_rotation`` is a per-camera property, but a sim scene is a
    navigation fixture: it can ask the navigator to solve for a planted roll on top of any
    instrument's optics (for example Cassini NAC's sharp PSF) without pretending to be a
    camera that happens to fit rotation.

    Parameters:
        inst_config: The camera block the observation reads.
        sim_params: The scene mapping.

    Returns:
        The block, with the scene's setting when the scene states one.
    """
    override = sim_params.get('fit_camera_rotation')
    if override is None:
        override = (sim_params.get('instrument_config') or {}).get('fit_camera_rotation')
    if override is None:
        return inst_config
    return dataclasses.replace(inst_config, fit_camera_rotation=bool(override))


def build_oops_geometry(
    nav_params: NavigatorScene, size_v: int, size_u: int, *, config: Config | None = None
) -> OopsGeometry:
    """Registers a camera, an observer, and each ellipsoid body with its light, in oops.

    Every value comes from the navigator's view of the scene.  Each body's light comes
    from the scene Sun, through
    :meth:`~spindoctor.sim.scene.idealized.IdealizedBody.light_angles`.  One angular scale
    holds for the frame, the one that
    :meth:`~spindoctor.sim.scene.idealized.NavigatorScene.rad_per_px` gives, and each body
    sits at the range that
    :meth:`~spindoctor.sim.scene.idealized.NavigatorScene.body_range_km` gives, so its
    semi-axes in pixels span the scale's angle each.  A scene with a ring system that
    :func:`~spindoctor.obs.sim_oops_ring.ring_system_of` returns registers its ring plane
    at the ring system's range, along the line of sight through the ring center.  The
    planet that carries the ring sits at its own range along the line of sight through its
    pixel, as the ring center does.  Every body, that planet included, has its frame
    carried onto its line of sight by the shortest turn.

    Parameters:
        nav_params: The navigator's view of the scene.
        size_v: Frame height, in pixels.
        size_u: Frame width, in pixels.
        config: The configuration whose body-shape table gives a body's range when the scene
            states none; the default configuration when None.

    The camera frame is a fixed turn of J2000 that points the boresight at
    :data:`_CAMERA_RA_DEC_DEG`.  Every path, light, and body frame is placed in it, so the
    bodies sit where they would in a J2000 frame whose pole is the boresight, and the
    camera's sky position is that of an ordinary frame.

    Returns:
        The frame's field of view, the observer's path, the camera frame, each ellipsoid
        body's oops names, and the ring system's oops names when oops holds one.
    """
    number = next(_OBSERVATION_COUNTER)
    bodies = list(nav_params.bodies or ())
    ellipsoids = [(i, b) for i, b in enumerate(bodies) if _is_ellipsoid(b)]
    ring = ring_system_of(nav_params)
    scale = nav_params.rad_per_px()
    distances = {index: nav_params.body_range_km(index, config) for index, _ in ellipsoids}
    fov = oops.fov.FlatFOV((scale, scale), (size_u, size_v))

    velocity = (_REFERENCE_SPEED_KM_S, 0.0, 0.0)
    camera_id = f'SIM{number}_CAMERA'
    Cmatrix(_camera_matrix(), 'J2000', frame_id=camera_id)
    observer_id = f'SIM{number}_OBSERVER'
    LinearPath(((0.0, 0.0, 0.0), velocity), 0.0, 'SSB', frame=camera_id, path_id=observer_id)
    names: dict[str, OopsBodyNames] = {}
    oops_bodies: dict[str, Body] = {}
    for index, body in ellipsoids:
        name = body.name_at(index)
        distance = distances[index]
        center_v = body.center_v if body.center_v is not None else size_v / 2.0
        center_u = body.center_u if body.center_u is not None else size_u / 2.0
        offset_u = (center_u - size_u / 2.0) * scale
        offset_v = (center_v - size_v / 2.0) * scale
        # Every body sits `distance` from the camera along the line of sight through its
        # pixel, as the renderer's perspective view puts it.  The ring center is placed
        # the same way.
        sight = np.array([offset_u, offset_v, 1.0])
        position = distance * sight / np.linalg.norm(sight)
        body_id = f'SIM{number}_BODY{index}'
        light_id = f'SIM{number}_LIGHT{index}'
        LinearPath((tuple(position), velocity), 0.0, 'SSB', frame=camera_id, path_id=body_id)
        illumination, phase = body.light_angles(nav_params.sun, (size_v, size_u), scale)
        # oops finds the phase angle against the body's own tilted line to the observer,
        # which body.light_angles has applied, so the direction is turned back to the
        # camera frame here.
        light_v, light_u, light_z = camera_frame_light(
            illumination,
            phase,
            offset_v_px=center_v - size_v / 2.0,
            offset_u_px=center_u - size_u / 2.0,
            rad_per_px=scale,
        )
        light = position + _LIGHT_DISTANCE_FACTOR * distance * np.array(
            [light_u, light_v, -light_z]
        )
        LinearPath((tuple(light), velocity), 0.0, 'SSB', frame=camera_id, path_id=light_id)
        Body(light_id, light_id, camera_id)  # type: ignore[no-untyped-call]
        pole, axis_b, axis_c = _body_axes(body)
        # The body's frame, a ring planet's included, is carried onto its line of sight by
        # the shortest turn, as the renderer's perspective view carries it.
        turn = sight_turn(center_u - size_u / 2.0, center_v - size_v / 2.0, 1.0 / scale)
        pole, axis_b, axis_c = turn @ pole, turn @ axis_b, turn @ axis_c
        # oops puts the pole on its frame's z axis and draws the radii as (x, y, z).  The
        # y axis is minus semi-axis b to keep the frame right handed.
        frame_id = f'SIM{number}_FRAME{index}'
        Cmatrix(np.array([axis_c, -axis_b, pole]), camera_id, frame_id=frame_id)
        angular = scale * distance
        semi_a, semi_b = _semi_axes_ab_px(body)
        semi_c = float(body.semi_c_px if body.semi_c_px is not None else min(semi_a, semi_b))
        oops_body = Body(body_id, body_id, frame_id)  # type: ignore[no-untyped-call]
        oops_body.apply_surface(  # type: ignore[no-untyped-call]
            Ellipsoid(body_id, frame_id, (semi_c * angular, semi_b * angular, semi_a * angular)),
            max(semi_a, semi_b, semi_c) * angular,
        )
        names[name.upper()] = OopsBodyNames(body=body_id, light=light_id, scene_range_km=distance)
        oops_bodies[name.upper()] = oops_body
    ring_names = (
        None
        if ring is None
        else register_ring_system(
            ring,
            nav_params,
            number=number,
            camera_id=camera_id,
            velocity=velocity,
            scale=scale,
            size_v=size_v,
            size_u=size_u,
            planet_bodies=oops_bodies,
        )
    )
    return OopsGeometry(
        fov=fov, observer_id=observer_id, frame_id=camera_id, names=names, ring=ring_names
    )


class ObsSim(ObsSnapshotInst):
    """Observation backed by a description of simulated bodies and stars.

    It carries only the navigator view of its scene; the scene's
    truth is a separate :class:`SimTruth`.
    """

    model_source = 'scene_view'
    """Its navigation models build from the scene's navigator view, ``nav_params``."""

    nav_params: NavigatorScene
    """The scene's navigator view, typed by the idealized types: all the navigator may
    read."""

    _oops_names: dict[str, OopsBodyNames]
    """The oops names of the scene's ellipsoid bodies, keyed by upper-cased body name."""

    _oops_ring: OopsRingNames | None
    """The oops names of the scene's ring system, or None when oops holds none."""

    _star_catalog: SimStarCatalog | None
    """The catalog of the scene's stars, built on first use."""

    def __init__(self, snapshot: Snapshot, **kwargs: Any) -> None:
        """Wrap the oops snapshot, with no ellipsoid body registered in oops yet.

        Parameters:
            snapshot: The oops snapshot of the simulated frame.
            **kwargs: Passed to the base class.
        """
        super().__init__(snapshot, **kwargs)
        self._oops_names = {}
        self._oops_ring = None
        self._star_catalog = None

    def star_catalog_names(self, config: Config) -> tuple[StarCatalogName, ...]:
        """The catalogs this frame's star model queries: the scene's own, when it has stars.

        A simulated frame never falls back to a real catalog, whatever the configuration
        lists, because the sky of a simulated frame is not the real sky.

        Parameters:
            config: Not read; the scene states its own stars.

        Returns:
            ``('sim',)`` for a scene with stars, else an empty tuple.
        """
        return ('sim',) if self.nav_params.stars else ()

    def star_catalog(self, name: StarCatalogName) -> StarCatalog:
        """The catalog of the scene's stars.

        Parameters:
            name: Must be ``'sim'``.

        Returns:
            The catalog, with each star at the sky position its catalog pixel position
            has in the simulated camera.

        Raises:
            ValueError: If ``name`` is not ``'sim'``.
        """
        if name != 'sim':
            raise ValueError(f'a simulated frame has no star catalog {name!r}')
        if self._star_catalog is None:
            self._star_catalog = build_sim_star_catalog(
                self.nav_params.stars or (),
                frame_shape_vu=(int(self.data_shape_v), int(self.data_shape_u)),
                ra_dec_from_vu=self._ra_dec_from_vu,
            )
        return self._star_catalog

    def _ra_dec_from_vu(self, v: float, u: float) -> tuple[float, float]:
        """The sky position of a pixel corner position of the frame.

        Parameters:
            v: The position along v.
            u: The position along u.

        Returns:
            ``(ra, dec)`` in radians, with the right ascension in ``[0, 2 pi)``.
        """
        los = self.fov.los_from_uv(oops.Pair((u, v)))
        direction = _camera_matrix().T @ np.asarray(los.vals, dtype=np.float64)
        ra = math.atan2(direction[1], direction[0]) % (2.0 * math.pi)
        return ra, math.asin(float(direction[2]))

    def uv_from_ra_and_dec(self, ra: Any, dec: Any, *, tfrac: Any = 0.5, **kwargs: Any) -> Any:
        """The frame position of a sky position, carried across the frame by the star smear.

        The camera's attitude is fixed for the bodies and rings, which the scene draws
        without smear.  A star moves along the scene's ``star_smear`` over the exposure,
        and the model of the stars asks where one is at the start, middle, and end of it,
        which is how production predicts a smear from an attitude.  The position at the
        middle of the exposure is the fixed attitude's.

        Parameters:
            ra: Right ascensions, in radians.
            dec: Declinations, in radians.
            tfrac: The fraction of the exposure, 0 at its start and 1 at its end.
            **kwargs: Passed to the base class.

        Returns:
            The frame positions, ``(u, v)``.
        """
        uv = super().uv_from_ra_and_dec(ra, dec, tfrac=0.5, **kwargs)
        smear = self.nav_params.star_smear
        if smear is None or (smear[0] == 0.0 and smear[1] == 0.0):
            return uv
        fraction = oops.Scalar.as_scalar(tfrac) - 0.5
        return uv + oops.Pair.from_scalars(fraction * smear[1], fraction * smear[0])

    @property
    def has_oops_bodies(self) -> bool:
        """True when the scene has ellipsoid bodies that oops draws."""
        return bool(self._oops_names)

    def oops_key(self, body_name: str) -> OopsBodyKey:
        """The backplane event key of a scene body: its light and its oops body.

        Parameters:
            body_name: The body's name as the navigation models know it.

        Returns:
            The key to hand to a ``Backplane`` method.

        Raises:
            KeyError: The name is not a body registered in oops; callers check
                ``is_in_oops`` first.
        """
        names = self._oops_names[body_name.upper()]
        return (names.light + '<', names.body)

    def oops_surface_key(self, body_name: str) -> str:
        """The oops name of a scene body's surface.

        Parameters:
            body_name: The body's name as the navigation models know it.

        Returns:
            The key that names the body as the thing a ray hits.

        Raises:
            KeyError: The name is not a body registered in oops; callers check
                ``is_in_oops`` first.
        """
        return self._oops_names[body_name.upper()].body

    def oops_radius_km(self, body_name: str) -> float:
        """The radius of a scene body that the navigation models treat as a sphere, in km.

        The haze model fits one circular radius. That radius is the mean of the body's
        two image-plane semi-axes at the body's km per pixel.  The radius that oops holds
        for the body is the longest semi-axis.  A body whose narrower projected semi-axis is
        under the stride of the haze model's symmetry search can fall between that search's
        samples, so the mean radius would promise a surface sample that the body does not
        have.  Such a body reports its narrower projected semi-axis, which the navigator
        reads as narrower than its sampling stride.  The projection follows the sub-observer
        latitude and is taken along the body's own sightline.  The ring planet's turn toward
        the ring center is not part of that projection.

        Parameters:
            body_name: The body's name as the navigation models know it.

        Returns:
            The radius, in km.

        Raises:
            KeyError: The name is not a body registered in oops. Callers check
                ``is_in_oops`` first.
        """
        names = self._oops_names[body_name.upper()]
        for index, body in enumerate(self.nav_params.bodies or ()):
            if body.name_at(index).upper() == body_name.upper():
                semi_a = float(body.semi_a_px or 1.0)
                semi_b = float(body.semi_b_px or semi_a)
                semi_c = float(
                    body.semi_c_px if body.semi_c_px is not None else min(semi_a, semi_b)
                )
                pole, axis_b, axis_c = _body_axes(body)
                reach = np.array([semi_a * pole, semi_b * axis_b, semi_c * axis_c])
                # The image plane at the body is perpendicular to its own sightline, the
                # line through its pixel, so the semi-axes project along that line.
                scale = self.nav_params.rad_per_px()
                center_v = body.center_v if body.center_v is not None else self.data_shape_v / 2.0
                center_u = body.center_u if body.center_u is not None else self.data_shape_u / 2.0
                sight = np.array(
                    [
                        (center_u - self.data_shape_u / 2.0) * scale,
                        (center_v - self.data_shape_v / 2.0) * scale,
                        1.0,
                    ]
                )
                sight /= np.linalg.norm(sight)
                perpendicular = reach - np.outer(reach @ sight, sight)
                projected = np.linalg.svd(perpendicular, compute_uv=False)[:2]
                radius_px = float(projected.mean())
                narrow_px = float(projected.min())
                km_per_px = names.scene_range_km * self.nav_params.rad_per_px()
                if narrow_px < self._symmetry_stride_px(radius_px, km_per_px):
                    radius_px = narrow_px
                return radius_px * km_per_px
        raise KeyError(body_name)

    def _symmetry_stride_px(self, radius_px: float, km_per_px: float) -> float:
        """The sampling stride the haze model's symmetry search would use for a body.

        The search samples a box around the haze envelope, strided to hold at most the
        configured number of samples.  A body narrower than that stride can fall between
        samples.  The estimate uses the mean radius, which gives the largest box.  It includes the
        envelope search's slop and outward rounding.  It is never below the search's stride.

        Parameters:
            radius_px: The body's mean image-plane radius, in pixels.
            km_per_px: The scene's scale at the body, in km per pixel.

        Returns:
            The stride, in pixels, at least 1.
        """
        # The navigation model module imports the obs package.  It cannot be imported at the top.
        from spindoctor.nav_model.titan_geometry import envelope_stride_bound_px

        titan = self.config.sky.titan
        r_env_px = radius_px + titan.atmosphere_height / km_per_px
        return float(envelope_stride_bound_px(r_env_px, titan.navigation.backplane_max_samples))

    def oops_ring_key(self, planet: str) -> str | None:
        """The backplane name of the scene's ring plane, when the scene registered one.

        Parameters:
            planet: The planet's name.

        Returns:
            The ring plane's name in oops when the scene's ring system circles this
            planet and states its range and scale; None otherwise.
        """
        ring = self._oops_ring
        if ring is None or planet.upper() != ring.planet:
            return None
        return ring.key

    @property
    def has_oops_rings(self) -> bool:
        """True when the production ring model navigates this scene's ring system.

        That is when all three conditions hold: the scene registered a ring plane in oops, the
        scene has a closest planet, and the configuration has a ring catalog for the ring
        planet.  Otherwise this is False.  A feature with an ``edge_wave`` or a ramp is published as
        its sharp edge, and the renderer draws the wave or the ramp.
        """
        ring = self._oops_ring
        if ring is None or self.closest_planet is None:
            return False
        return self.ring_catalog(ring.planet, self.config.sky.rings.ring_features) is not None

    def ring_catalog(
        self, planet: str, configured: 'Mapping[str, RingCatalog]'
    ) -> 'RingCatalog | None':
        """The ring catalog of the scene's navigable features, read as a real catalog is.

        The catalog holds the navigator's view of the ring system alone. The planted
        orbit error never reaches it.  Its tuning numbers are the configured catalog's.  The
        scene draws every longitude at its own time, whereas the production model evaluates
        each pixel at the time light left that pixel.  The catalog therefore holds each phase
        at the scene's time since its ring epoch and every pattern rate as zero.

        Parameters:
            planet: The planet's name.
            configured: Each planet's configured ring catalog, keyed by upper-cased SPICE
                name, from which the tuning numbers come.

        Returns:
            The scene's catalog when its ring system circles this planet and has a
            registered ring plane, and the configuration has a catalog for the planet.
            None otherwise.
        """
        ring = self._oops_ring
        scene_ring = self.nav_params.ring_system
        if ring is None or scene_ring is None or planet.upper() != ring.planet:
            return None
        base = configured.get(ring.planet)
        if base is None:
            return None
        # The catalog module reads the ring configuration types, whose import loads the
        # navigation techniques and so this package: it cannot be imported at the top.
        from spindoctor.sim.scene.ring_catalog import scene_ring_catalog

        time = self.nav_params.time
        epoch = self.nav_params.ring_epoch
        return scene_ring_catalog(
            scene_ring,
            km_per_pixel=self.nav_params.ring_km_per_pixel(),
            configured=base,
            epoch_et=float(self.midtime),
            elapsed_days=(float(time or 0.0) - float(epoch or 0.0)) / _SECONDS_PER_DAY,
        )

    def ring_occlusion_annuli(
        self, planet: str, configured: Mapping[str, Sequence[tuple[float, float]]]
    ) -> Sequence[tuple[float, float]]:
        """The opaque ring annuli of a planet that can hide a star: none for a scene.

        The configured table describes the real planet's rings, and a scene's rings are the
        scene's own, so the table does not apply to a simulated frame until the conflict
        check reads the scene's ring geometry.

        Parameters:
            planet: The planet's name.
            configured: Each planet's opaque annuli, keyed by upper-cased SPICE name.

        Returns:
            An empty tuple.
        """
        return ()

    def oops_ring_event_key(self, planet: str) -> OopsBodyKey:
        """The backplane event key of the scene's ring plane: its light and its name.

        Parameters:
            planet: The planet's name.

        Returns:
            The key to hand to a ``Backplane`` method as the ring plane's event.

        Raises:
            KeyError: The scene did not register a ring plane for this planet; callers check
                ``oops_ring_key`` first.
        """
        ring = self._oops_ring
        if ring is None or planet.upper() != ring.planet:
            raise KeyError(planet)
        return (ring.light + '<', ring.key)

    def is_in_oops(self, body_name: str) -> bool:
        """True when oops draws this body, so the production model navigates it.

        Parameters:
            body_name: The body's name as the navigation models know it.

        Returns:
            True when the scene registered the body in oops.
        """
        return body_name.upper() in self._oops_names

    def candidate_bodies(self, config: Config) -> list[str]:
        """The scene's ellipsoid bodies, by name.

        Parameters:
            config: Configuration the base class uses to list a planet's moons; the
                scene states its own bodies, so it is not read here.

        Returns:
            The names of the scene's bodies that oops draws, in scene order.
        """
        return [
            body.name_at(index)
            for index, body in enumerate(self.nav_params.bodies or ())
            if body.name_at(index).upper() in self._oops_names
        ]

    def inventory(self, bodies: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """The oops inventory of scene bodies, keyed by the names the caller gave."""
        given = {name: self._oops_names[name.upper()].body for name in bodies}
        found = cast(dict[str, Any], super().inventory(list(given.values()), *args, **kwargs))
        return {name: found[body_id] for name, body_id in given.items() if body_id in found}

    def unregistered_bodies(self) -> list[IdealizedBody]:
        """The scene's mesh bodies, whether or not they state a range.

        Returns:
            The mesh bodies, in scene order.
        """
        return [body for body in self.nav_params.bodies or () if not _is_ellipsoid(body)]

    def nearer_unregistered_bodies(self, subject_range_km: float) -> list[IdealizedBody]:
        """The scene's mesh bodies whose stated range is under the subject's.

        A mesh body is not in oops, so the backplane depth test cannot see it hide an
        ellipsoid.

        Parameters:
            subject_range_km: The scene range of the body that they hide.

        Returns:
            The mesh bodies in front of it, in scene order.
        """
        return [
            body
            for body in self.unregistered_bodies()
            if body.range_km is not None and body.range_km < subject_range_km
        ]

    def body_view(self, body: IdealizedBody) -> BodyView | None:
        """The pinhole camera that sees a body of the scene.

        The view is the one that the renderer draws the body through.  The focal length is
        the reciprocal of the frame's plate scale.  The scene's ``camera_projection``
        applies the renderer's rule
        (:meth:`~spindoctor.sim.scene.idealized.IdealizedBody.perspective_view`).

        Parameters:
            body: One body of the navigator's view.

        Returns:
            The view, or None for the orthographic view.
        """
        return body.perspective_view(
            self.nav_params.camera_projection,
            (int(self.data_shape_v), int(self.data_shape_u)),
            self.nav_params.rad_per_px(),
        )

    def body_range_km(self, body_name: str, oops_range_km: float) -> float:
        """The range of the body that oops holds, the unit a mesh body's range is in.

        Parameters:
            body_name: The body's name as the navigation models know it.
            oops_range_km: The range of the body in the oops inventory.

        Returns:
            The scene's range for the body.
        """
        names = self._oops_names.get(body_name.upper())
        return oops_range_km if names is None else names.scene_range_km

    @staticmethod
    def from_file(
        path: PathLike,
        *,
        config: Config | None = None,
        extfov_margin_vu: tuple[int, int] | None = None,
        **kwargs: Any,
    ) -> 'ObsSim':
        """Creates an ObsSim from a YAML scene file, leaving the scene's truth behind.

        This is the loader used by the navigator.  It renders the frame as
        :meth:`from_file_with_truth` does and drops the truth record, so the
        navigator cannot reach it.

        Parameters:
            path: Path or URL of the YAML scene file.
            config: Navigation configuration. If None, uses defaults.
            extfov_margin_vu: Optional extended FOV margins (v,u) to add around the image.
            **kwargs: Passed to :meth:`from_file_with_truth`.

        Returns:
            The :class:`ObsSim` wrapping the rendered scene.
        """
        obs, _truth = ObsSim.from_file_with_truth(
            path, config=config, extfov_margin_vu=extfov_margin_vu, **kwargs
        )
        return obs

    @staticmethod
    @logged_section('obs', 'LOAD IMAGE')
    def from_file_with_truth(
        path: PathLike,
        *,
        config: Config | None = None,
        extfov_margin_vu: tuple[int, int] | None = None,
        **kwargs: Any,
    ) -> tuple['ObsSim', SimTruth]:
        """Creates an ObsSim from a YAML scene file, and returns the scene's truth beside it.

        Parameters:
            path: Path or URL of the YAML scene file.  When ``sim_params`` is
                supplied no file is read and this is only the name the
                observation carries, so it may name nothing that exists.
            config: Navigation configuration. If None, uses defaults.
            extfov_margin_vu: Optional extended FOV margins (v,u) to add around the image.
            **kwargs: Additional keyword arguments.
                sim_params: Flat sim-params mapping. If present, this overrides the
                scene file.  It is validated before it renders, exactly as a
                scene file is when it loads.

        Returns:
            For a scene that sets a ``real_frame``: the real frame's own observation,
            of the dataset's observation class and not an :class:`ObsSim`, whose pixels
            are the scene's drawing warped through the real camera model and the planted
            pointing error; and the scene's :class:`SimTruth`, whose records describe the
            drawing before the warp.  For any other scene: the :class:`ObsSim` wrapping
            the rendered scene, with the rendered image as ``data`` and the navigator
            view as ``nav_params``; and the scene's :class:`SimTruth`.  The observation's
            ``image_abspath`` is the local file from which the scene was read, or, for a scene
            supplied in memory, ``path`` rendered absolute without any storage being
            touched.

        Raises:
            ~spindoctor.sim.scene.errors.SimSceneValidationError: If the scene fails
                validation.
        """

        config = config or DEFAULT_CONFIG
        logger = IMAGE_LOGGER

        provided_sim_params = kwargs.get('sim_params')
        scene_path = FCPath(path)
        abspath: Path | FCPath
        if provided_sim_params is None:
            logger.debug(f'Reading simulated image scene {scene_path}')
            # Parsing the scene needs it as a file on local storage, which is
            # what get_local_path provides: it fetches a remote scene into the
            # cache and creates the local directories that hold it.
            abspath = cast(Path, scene_path.get_local_path()).absolute()
            sim_params = load_sim_scene(abspath)
        else:
            # A scene supplied in memory is never read back, so its path is only
            # a label carried into the logs and the metadata.  absolute()
            # renders it without reaching storage, where get_local_path would
            # create the directories of a file that is never opened.
            abspath = scene_path.absolute()
            sim_params = provided_sim_params
            logger.debug('Using provided sim_params')

        # Rendering validates the scene first, so a scene supplied in memory is
        # held to the rules a scene file meets when it loads, and the size
        # fields read below are known to be well formed.  A scene file was
        # checked when it loaded, under its local path, and the render uses that
        # label too, so it reuses the check instead of running it again.  A scene
        # supplied in memory keeps the label its caller gave.
        label = str(abspath) if provided_sim_params is None else str(scene_path)

        # A twin is a real frame with only its pixels replaced: the navigator is given the
        # frame's own observation, and the drawing is all the scene contributes.  The
        # drawing leaves out the planted offset and roll; the render warps it through the real
        # camera model turned by them (see spindoctor.obs.sim_real_frame).
        real_frame = validate_scene(sim_params, source=label).real_frame
        twin = None
        if real_frame is not None:
            twin = load_real_frame(real_frame, config=config, extfov_margin_vu=extfov_margin_vu)
            check_scene_matches_frame(sim_params, twin, config)

        logger.debug('Rendering combined simulated model')
        img_rendered, meta = render_navigated_frame(sim_params, twin, source=label)
        size_v = int(sim_params['size_v'])
        size_u = int(sim_params['size_u'])

        # The full scene and the renderer's records go back beside the observation, not on
        # it, so a navigator model holding the observation cannot reach them (#310).
        truth = SimTruth(
            scene=sim_params,
            inventory=meta.get('inventory', {}),
            body_order_near_to_far=meta.get('order_near_to_far', []),
            body_index_map=meta.get('body_index_map'),
            body_mask_map=meta.get('body_mask_map', {}),
        )

        if twin is not None:
            # A twin keeps its own camera's block, so the band is checked against that
            # block, and a scene's own ``fit_camera_rotation`` takes effect on it as on a
            # simulated camera.
            twin._camera_block = _with_rotation_fit(twin.inst_config, sim_params)
            check_rotation_band_is_fitted(
                validate_scene(sim_params, source=label),
                source=label,
                config=config,
                camera_fit=twin.inst_config.fit_camera_rotation,
            )
            twin.replace_data(img_rendered)
            twin.is_sim_twin = True
            # The real frame is not an ObsSim: see the Returns section.
            return cast('ObsSim', twin), truth

        # Settings are a pure function of the scene, so resolving them again gives what
        # the render used. The observation logs them because it holds the logger.
        render_lines = resolve_render_settings(parse(Scene, sim_params, source=label)).log_lines()

        # Select the navigator block of the camera the sim is emulating, so the
        # orchestrator sees the right units / noise / saturation settings.
        # Validation requires every scene to set its instrument.
        inst_config = scene_camera_block(config, sim_params)
        check_rotation_band_is_fitted(
            validate_scene(sim_params, source=label), source=label, config=config
        )
        if extfov_margin_vu is None:
            extfov_margin_vu = resolve_extfov_margin(
                inst_config.extfov_margin_vu, config.camera_block('sim').extfov_margin_vu, size_v
            )

        # A scene may toggle camera-rotation fitting independently of the camera it emulates.
        inst_config = _with_rotation_fit(inst_config, sim_params)

        # The information boundary: nav_params is the scene's navigator view, built
        # from the idealized types with each body's nav_override overlaid (the
        # navigator sees the geometry it believes, never the true values
        # underneath).  See spindoctor.sim.scene.boundary.build_nav_params.
        # The render validated the scene under the same label, so the typed scene comes
        # from the validation cache.
        nav_params = build_nav_params(validate_scene(sim_params, source=label), config=config)

        # The frame's geometry is built in oops from the navigator's view alone, so the
        # production body model reads it as it reads a real frame's.
        geometry = build_oops_geometry(nav_params, size_v, size_u, config=config)
        snapshot = Snapshot(
            axes=('v', 'u'),
            cadence=oops.cadence.SnapCadence(0.0, 1.0),
            fov=geometry.fov,
            path=geometry.observer_id,
            frame=geometry.frame_id,
        )
        snapshot.insert_subfield('data', img_rendered)

        # A body that carries body-shape attributes gets an entry in the navigator's
        # body definitions for this run, so the navigator reads it as it would a
        # cataloged body's.  The observation holds that configuration, and the models
        # are built from it.
        config = scene_body_shape_config(config, nav_params)
        # The configured annulus that hides Titan's haze is the real planet's main rings.  The
        # annulus of a scene is the span of its navigable features, as its rings are its own.
        # The catalog module reads the ring configuration types, whose import loads the
        # navigation techniques and so this package: it cannot be imported at the top.
        scene_ring = nav_params.ring_system
        if geometry.ring is not None and scene_ring is not None:
            from spindoctor.sim.scene.ring_catalog import scene_ring_occlusion_config

            config = scene_ring_occlusion_config(
                config, scene_ring, km_per_pixel=nav_params.ring_km_per_pixel()
            )

        # A scene whose rings circle a planet reports that planet as the closest, as a real
        # frame of a planet's rings does.  A scene that states both agrees with itself.
        closest_planet = sim_params.get('closest_planet')
        if closest_planet is None and geometry.ring is not None:
            closest_planet = geometry.ring.planet
        # A real frame reports the planet's upper-cased SPICE name, by which the
        # configuration keys its per-planet settings.
        if closest_planet is not None:
            closest_planet = closest_planet.upper()
        new_obs = ObsSim(
            snapshot,
            config=config,
            extfov_margin_vu=extfov_margin_vu,
            closest_planet=closest_planet,
            simulated=True,
        )
        new_obs._camera_block = inst_config
        new_obs._oops_names = geometry.names
        new_obs._oops_ring = geometry.ring
        new_obs.image_url = str(scene_path.absolute())
        new_obs.image_abspath = abspath

        # The navigator view is the only part of the scene kept by the observation.
        new_obs.nav_params = nav_params

        with new_obs.log_section('SIMULATED RENDER SETTINGS'):
            for line in render_lines:
                new_obs.logger.debug(line)

        return new_obs, truth

    def star_min_usable_vmag(self) -> float:
        """Returns the brightest camera magnitude of a catalog star the star model uses.

        A real camera's value is 0.0, a catalog cut that leaves out the brightest stars.
        The simulated camera has no such cut: the scene states every star it holds, and a
        bright one that the renderer saturates is flagged by the saturation mask, not
        removed from the catalog.

        Returns:
            ``-inf``, so that no scene star is too bright.
        """
        return -math.inf

    def star_max_usable_vmag(self) -> float:
        """Returns the faintest camera magnitude of a catalog star the star model uses.

        The limit comes from the navigator block that the scene's camera reads, never from
        the scene's truth: the navigator may know only what a real pipeline could know
        about the camera, and every input below is one that a real frame's label states.

        A block with ``star_photometry``, which every real camera's block has, gives the
        limit exactly as a real frame of that camera gets it (see
        :class:`~spindoctor.config.sections_camera.StarPhotometry`).  The exposure is the
        scene's idealized ``exposure_sec``.  The filter is ``nav_params.filter``; a scene
        that sets none takes the clear filter's offset of 0.  The readout mode and the gain
        state are the frame's, spelled as the block's tables spell them (see
        :func:`~spindoctor.sim.instruments.navigator_link.navigator_star_photometry_state`).
        The same limit holds for raw and calibrated frames, as it does for real ones.

        The generic simulated camera's block lacks ``star_photometry``.  Its limit is the
        magnitude at which a star's peak pixel falls to twice the noise of one pixel.  The
        renderer gives a star the total signal
        ``star_flux_dn_per_s_vmag0 * 10**(-0.4 * vmag) * exposure``, and a Gaussian core of
        the block's ``star_psf_sigma`` puts a fraction ``1 / (2*pi*sigma**2)`` of it in the
        peak pixel, which never holds more than the total.  The noise is the block's
        ``read_noise_dn``, at least 1 DN for the star's own shot noise.

        A physical limit matters beyond the faint-star cut: the star model derives each
        star's predicted SNR, and from it the position covariance and the reliability
        score, from how far the star sits above this limit.

        The exposure is read from ``nav_params``, while the Snapshot's ``texp`` stays at
        the 1-second reference: ``texp`` anchors the observation's timing (``midtime =
        tstart + texp / 2``), and changing it would move the simulated epoch.

        Returns:
            The limiting magnitude, or ``-inf`` when the exposure does not exceed the
            block's shutter offset.

        Raises:
            ValueError: If the block of a calibrated camera lacks ``star_photometry``, or
                the block's tables or the instrument entry's
                ``navigator.star_photometry_states`` leave out the frame's readout mode,
                gain state, or filter.
        """
        inst_config = self.inst_config
        nav_params = self.nav_params
        exposure_sec = nav_params.exposure_sec
        exposure = DEFAULT_EXPOSURE_SEC if exposure_sec is None else float(exposure_sec)
        if inst_config.star_photometry is not None:
            keys = navigator_star_photometry_state(nav_params)
            return self._photometric_star_limit(
                texp=exposure,
                where=keys.where,
                gain_state=keys.gain_state,
                mode=keys.mode,
                filter_name=nav_params.filter,
            )
        if inst_config.data_units != 'raw_dn':
            raise ValueError(
                f'the navigator block of sim instrument {nav_params.instrument!r} lacks '
                'star_photometry, which the star limit of a calibrated frame reads'
            )
        # The generic camera's block, which offers only the unbinned readout.
        zero_point_dn = inst_config.noise.star_flux_dn_per_s_vmag0
        read_noise_dn = inst_config.noise.read_noise_dn
        if zero_point_dn is None or read_noise_dn is None:
            raise ValueError(
                f'the navigator block of sim instrument {nav_params.instrument!r} has no '
                'star_photometry, so its star limit reads noise.star_flux_dn_per_s_vmag0 and '
                'noise.read_noise_dn, and the block lacks one of them'
            )
        # Peak DN of a magnitude-0 star: its total over the Gaussian PSF core, which
        # counts as at least one pixel.
        core_area_px = max(2.0 * math.pi * inst_config.star_psf_sigma**2, 1.0)
        peak0_dn = zero_point_dn * exposure / core_area_px
        # Poisson shot noise on the star's own counts keeps the effective sigma
        # above ~1 DN even on a read-noise-free frame.
        sigma_eff = max(read_noise_dn, 1.0)
        return 2.5 * math.log10(peak0_dn / (2.0 * sigma_eff))

    def saturation_level(self) -> float | None:
        """Return the DN at and above which a pixel of this frame is saturated.

        A frame reads the level the navigator's camera block gives for its readout mode
        and gain state, as a real frame of that camera does, and the block's ADC ceiling
        where the block lists no level for them.  The mode and gain state are what a real
        label states; no truth key is read.

        Returns:
            The level in DN, or None for a camera block that has no saturation level.
        """
        noise = self.inst_config.noise
        if not noise.saturation_by_state:
            return noise.saturation_dn
        mode, gain = navigator_readout_state(self.nav_params, self.inst_config)
        if gain is None:
            return noise.saturation_dn
        return noise.saturation_for(mode, gain)

    def extfov_data_sensor_mask(self) -> NDArrayBoolType:
        """Return the mask of the frame's reliable pixels, over ``extdata``.

        The camera block's ``unreliable_edge_columns`` gives how many columns at each side
        of the frame the navigator does not read in the frame's readout mode, as it does
        for a real frame.  Those columns are False in the mask, as the margin is.

        Returns:
            Boolean array with the shape of ``extdata``.
        """
        mask = super().extfov_data_sensor_mask()
        edge_columns = self.inst_config.unreliable_edge_columns
        if not edge_columns:
            return mask
        mode, _gain = navigator_readout_state(self.nav_params, self.inst_config)
        count = edge_columns.get(mode, 0)
        if count:
            margin_u = self.extfov_margin_u
            width = self._data_shape_vu[1]
            mask[:, margin_u : margin_u + count] = False
            mask[:, margin_u + width - count : margin_u + width] = False
        return mask

    @property
    def camera(self) -> str:
        """The camera that took this observation.

        Returns:
            Always ``'SIM'``; a simulated scene has one synthetic camera.
        """
        return 'SIM'

    def get_public_metadata(self) -> dict[str, Any]:
        """Return the facts the simulated host publishes about the scene's image.

        A simulated image has no spacecraft and no clock, so it publishes none of the
        times, the exposure time or the filters a spacecraft host does.

        Returns:
            The image's path and name, ``sim`` as both PDS4 context identifiers, the image
            shape as ``(x, y)``, the camera, and a description saying the image was
            simulated from a scene file.
        """
        return {
            'image_path': self.image_url,
            'image_name': self.image_name,
            'instrument_host_lid': 'sim',
            'instrument_lid': 'sim',
            'image_shape_xy': self.data_shape_uv,
            'camera': self.camera,
            'description': 'Simulated observation from YAML scene',
        }
