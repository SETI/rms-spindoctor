"""The scene file of a simulated twin of a real frame.

A scene that names a ``real_frame`` is the twin of that frame (see
:mod:`spindoctor.obs.sim_real_frame`): the renderer draws it through the simulator's flat
camera, and the loader warps the drawing through the real camera model.  This module
writes such a scene from the real observation, so that the twin holds what the real
frame holds, drawn where the real frame's lines of sight say.

What a stage-1 twin holds is the camera and its settings, the planted pointing error, and
the catalog stars (see :mod:`spindoctor.sim.twin_stars`).  Bodies and rings in view are not
drawn, and :func:`undrawn_in_view` names them so that nobody mistakes the twin of a body
frame for a whole one.

Every star is placed by its line of sight in the real camera frame at the SPICE pointing,
through the flat camera's projection
(:meth:`~spindoctor.obs.sim_real_frame.FlatCamera.flat_from_los`).  The positions carry no
planted offset and no roll: the loader applies those as a turn of the camera, so a star
drawn at its flat position lands where the real frame would show it at that pointing
error.  The real frame's distorted predicted pixels are never used for placement.
"""

import math
import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from oops import Event, Meshgrid, Vector3
from oops.backplane import Backplane

from spindoctor.config import Config
from spindoctor.config.sections_rings import RingCatalog
from spindoctor.nav_model.nav_model_body import bodies_in_extfov
from spindoctor.obs.obs_snapshot_inst import ObsSnapshotInst
from spindoctor.obs.sim_real_frame import (
    CameraKey,
    FlatCamera,
    los_inverting_fov,
    observation_camera,
    scene_camera,
)
from spindoctor.sim.instruments.catalog import load_instrument_catalog, sim_instrument_names
from spindoctor.sim.instruments.resolvers import canonical_filter, cataloged_filters
from spindoctor.sim.scene.truth import RealFrame
from spindoctor.sim.twin_stars import (
    CatalogStar,
    select_twin_stars,
    twin_star_name,
)
from spindoctor.support.stable_math import stable_matmul3
from spindoctor.support.types import NDArrayFloatType

__all__ = [
    'TwinScene',
    'build_twin_scene',
    'on_axis_plate_scale_arcsec',
    'rings_in_view',
    'sim_instrument_for_camera',
    'undrawn_in_view',
]

# The ring-plane samples that decide whether rings are in view lie every this many
# pixels, which is fine enough to find a ring a few hundred pixels wide.
_RING_SAMPLE_STEP_PX = 16


@dataclass(frozen=True)
class TwinScene:
    """A twin's scene and what it leaves out.

    Parameters:
        scene: The scene mapping, which validates as written.
        undrawn: What is in view in the real frame and not drawn in the twin: each body by
            name, and the rings when a ring is in view.
        notes: What the scene states less than the real frame, such as a filter the
            instrument does not catalog.
    """

    scene: dict[str, Any]
    undrawn: list[str]
    notes: list[str]


def sim_instrument_for_camera(camera: CameraKey | None) -> str:
    """The simulated instrument that emulates a real camera.

    Parameters:
        camera: The camera's configuration section and name, as
            :func:`~spindoctor.obs.sim_real_frame.observation_camera` gives them; None for a
            camera that no configuration block describes.

    Returns:
        The instrument whose navigator link names that section and camera.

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


def on_axis_plate_scale_arcsec(obs: ObsSnapshotInst, *, binning: int) -> float:
    """The real camera's plate scale at its optical axis, per native detector pixel.

    The scale is the angle between the lines of sight half a frame pixel either side of
    the boresight, averaged over the two axes, taken through the navigator's own
    direction from pixel to line of sight (see
    :func:`~spindoctor.obs.sim_real_frame.los_inverting_fov`).

    Parameters:
        obs: The real observation.
        binning: The readout binning of the frame, so that a binned pixel's angle is divided
            by it.

    Returns:
        The plate scale in arcseconds per native pixel.
    """
    v0, u0 = obs.boresight_vu
    samples = np.array(
        [[v0 - 0.5, u0], [v0 + 0.5, u0], [v0, u0 - 0.5], [v0, u0 + 0.5]], dtype=np.float64
    )
    los = los_inverting_fov(obs.fov, samples)
    along_v = _angle_between(los[0], los[1])
    along_u = _angle_between(los[2], los[3])
    rad_per_px = (along_v + along_u) / 2.0
    return math.degrees(rad_per_px) * 3600.0 / float(binning)


def _angle_between(a: NDArrayFloatType, b: NDArrayFloatType) -> float:
    """The angle between two directions, in radians, whether or not they are unit vectors."""
    return float(np.arctan2(np.linalg.norm(np.cross(a, b)), stable_matmul3(a[None, :], b)[0]))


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


def undrawn_in_view(obs: ObsSnapshotInst, config: Config) -> list[str]:
    """What is in the real frame that a stage-1 twin does not draw.

    Parameters:
        obs: The real observation.
        config: The configuration.

    Returns:
        The names of the bodies on the detector, then ``rings`` when rings are in view.
    """
    # The extended field of view includes the navigator's padding, where a body is not in
    # the frame the twin replaces.
    names = [
        name
        for name, entry in bodies_in_extfov(obs, config=config)
        if obs.inventory_body_in_fov(entry)
    ]
    if rings_in_view(obs, config):
        names.append('rings')
    return names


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
    of sight, which carries neither the offset nor the camera's distortion.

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


def build_twin_scene(
    obs: ObsSnapshotInst,
    real_frame: RealFrame,
    *,
    config: Config,
    planted_offset_vu: tuple[float, float] = (0.0, 0.0),
) -> TwinScene:
    """The stage-1 scene of a real frame's twin: its camera, its pointing error, and its stars.

    Parameters:
        obs: The real observation, loaded as the scene's ``real_frame`` loads it.
        real_frame: The dataset and image name that load the observation.
        config: The configuration the observation was built with.
        planted_offset_vu: The planted ``(dv, du)`` pointing error, in pixels; the twin's
            stars appear at the flat positions turned by it.  The roll is zero.

    Returns:
        The scene and what it leaves out.

    Raises:
        ValueError: If no simulated instrument emulates the frame's camera, or the frame
            has no positive exposure.
    """
    instrument = sim_instrument_for_camera(observation_camera(obs, config))
    entry = load_instrument_catalog().entry(instrument)
    shape_vu = (int(obs.data_shape_vu[0]), int(obs.data_shape_vu[1]))
    native = entry.native_frame_size_px
    binning = native // shape_vu[0] if native is not None and native % shape_vu[0] == 0 else 1
    exposure = float(obs.texp)
    if not exposure > 0.0:
        raise ValueError(f'the frame states no positive exposure ({exposure})')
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
        # The instrument's own signal chain, as the realism match's twins state it: a
        # frame with no noise gives the navigator no noise level and no features.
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
    return TwinScene(scene=scene, undrawn=undrawn_in_view(obs, config), notes=notes)
