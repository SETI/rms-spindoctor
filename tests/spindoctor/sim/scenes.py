"""Shared base scenes and scene blocks for the simulator tests.

A scene is the flat mapping the simulator renders.  Most tests need the same frame
header (instrument, image size, and random seed) plus one or two blocks, so the
header and the common blocks are built here, once.  Every function returns a fresh
mapping, and deep-copies the values a caller passes in, so no test can change a
scene another test holds.  They are plain functions rather than fixtures so that a
module can build parametrize lists and constants from them at import time;
``conftest.py`` beside this module wraps the base scenes as fixtures for tests that
prefer them.
"""

import copy
import dataclasses
import math
from typing import Any

import numpy as np

from spindoctor.sim.artifact_modes import ARTIFACT_MODES
from spindoctor.sim.instruments.resolvers import (
    instrument_default_modes,
    resolve_frame_rad_per_px,
)
from spindoctor.sim.render.bodies.photometry import resolve_body_photometry
from spindoctor.sim.render.feature_loci import FeatureLoci
from spindoctor.sim.render.rings.render import RingSystemMaps, render_ring_system
from spindoctor.sim.render.rings.shadows import sun_for_ring_elevation
from spindoctor.sim.render.settings import RenderSettings, resolve_render_settings
from spindoctor.sim.render.stages import RenderGrid, SimFrame, new_sim_frame
from spindoctor.sim.render.telemetry.loss import TelemetryContext
from spindoctor.sim.scene.idealized import CURRENT_SCHEMA_VERSION
from spindoctor.sim.scene.truth import Scene
from spindoctor.sim.scene.truth_body import LitBody
from spindoctor.sim.scene.truth_ring import RingFeatureEntry, RingMoonlet, RingSystem
from spindoctor.sim.scene.validate import parse_body, parse_scene
from spindoctor.sim.shared.ring_projection import RingProjection, ring_planet_rotation_z_deg

__all__ = [
    'apparent_body',
    'body_scene',
    'disc_body',
    'disc_scene',
    'frame_scene',
    'give_bodies_a_range',
    'one_km_pixel_range',
    'pixels_to_km',
    'quiet_instrument_defaults',
    'quiet_noise',
    'render_ring_mapping',
    'ring_frame_scene',
    'ring_system_block',
    'star_entry',
    'typed_moonlet',
    'typed_ring_feature',
    'typed_ring_system',
    'with_ring_planet',
    'zero_bias',
]


def quiet_noise() -> dict[str, Any]:
    """A ``noise`` block that turns off shot noise and read noise.

    Returns:
        A fresh ``noise`` mapping.
    """
    return {'poisson': False, 'read_noise_dn': 0.0}


def zero_bias() -> dict[str, Any]:
    """A ``detector`` block that turns off the bias pedestal.

    Returns:
        A fresh ``detector`` mapping.
    """
    return {'bias_dn': 0.0}


def quiet_instrument_defaults(instrument: str) -> dict[str, Any]:
    """An ``artifacts`` block: instrument defaults on, and every mode they turn on off.

    Parameters:
        instrument: The scene's instrument.

    Returns:
        A fresh ``artifacts`` mapping.
    """
    off = {
        name: {ARTIFACT_MODES[name].activation: 0.0}
        for name in instrument_default_modes(instrument)
    }
    return {'instrument_defaults': True, **off}


def typed_scene(scene: dict[str, Any]) -> Scene:
    """The typed form of a scene a test names only the keys it reads of.

    Parameters:
        scene: The scene, which needs at least ``random_seed``; an ``instrument`` and a
            size it leaves out are the NAC and 64 by 64.

    Returns:
        The typed scene.
    """
    return parse_scene({'instrument': 'coiss_nac', 'size_v': 64, 'size_u': 64, **scene})


def with_ring_planet(scene: dict[str, Any]) -> dict[str, Any]:
    """The scene with a small planet at the center of a ring system that leaves out its own.

    A ring system states the planet it circles and its range, and the planet is an
    ellipsoid body at the ring center with its pole on the ring pole.  A test that reads only
    the rings gets a planet one pixel in radius, which a frame hardly shows.  A range left out
    is the one that makes a ring-plane pixel 1 km at the scene's binning and plate scale.
    The planet states its own normal albedo, since Saturn's measured photometry covers no
    phase below 3.6 degrees.

    Parameters:
        scene: The scene mapping, which has an ``instrument``, a size, and a ``ring_system``
            with a ``geometry`` when it is to gain a planet.

    Returns:
        A copy of the scene with the planet and its range, or the scene itself when it has
        no ring system or its ring system has a planet.
    """
    ring = scene.get('ring_system')
    if ring is None or 'planet' in ring:
        return scene
    if not {'instrument', 'size_v', 'size_u'} <= scene.keys() or 'geometry' not in ring:
        return scene
    geometry = ring['geometry']
    detector = scene.get('detector') or {}
    rad_per_px = resolve_frame_rad_per_px(
        scene['instrument'], detector.get('binning', 1), detector.get('sky_pixel_scale_arcsec')
    )
    range_km = ring.get('range_km', 1.0 / rad_per_px)
    center_v = geometry.get('center_v', scene['size_v'] / 2)
    center_u = geometry.get('center_u', scene['size_u'] / 2)
    node_deg = geometry.get('node_deg', 0.0)
    projection = RingProjection(geometry['opening_deg_obs'], node_deg)
    if scene.get('camera_projection') == 'perspective':
        projection = RingProjection(
            geometry['opening_deg_obs'],
            node_deg,
            distance=1.0 / rad_per_px,
            axis_dv=center_v - scene['size_v'] / 2,
            axis_du=center_u - scene['size_u'] / 2,
        )
    planet = {
        'name': 'SATURN',
        'center_v': center_v,
        'center_u': center_u,
        'semi_a_km': range_km * rad_per_px,
        'semi_b_km': range_km * rad_per_px,
        'semi_c_km': range_km * rad_per_px,
        'sub_observer_lat_deg': geometry['opening_deg_obs'],
        'rotation_z': ring_planet_rotation_z_deg(projection),
        'range_km': range_km,
        'normal_albedo': 0.5,
    }
    return {
        **scene,
        'bodies': [*scene.get('bodies', []), planet],
        'ring_system': {**ring, 'planet': 'SATURN', 'range_km': range_km},
    }


_RING_GEOMETRY: dict[str, Any] = {'opening_deg_obs': 45.0}


def typed_ring_system(ring_system: dict[str, Any]) -> RingSystem:
    """The typed form of a ``ring_system`` block.

    Parameters:
        ring_system: The block, which needs a ``geometry``.

    Returns:
        The typed block.
    """
    system = typed_scene(
        with_ring_planet(
            {
                'instrument': 'coiss_nac',
                'size_v': 64,
                'size_u': 64,
                'random_seed': 0,
                'ring_system': ring_system,
            }
        )
    ).ring_system
    assert system is not None
    return system


def render_ring_mapping(
    shape: tuple[int, int],
    ring_system: dict[str, Any],
    *,
    opening_deg_sun: float | None = None,
    **kwargs: Any,
) -> RingSystemMaps:
    """Render a ``ring_system`` block a test writes as a mapping.

    Parameters:
        shape: The render-grid shape.
        ring_system: The block, which needs a ``geometry``.
        opening_deg_sun: The Sun's elevation above the ring plane, in degrees, lit
            by the scene Sun of :func:`sun_for_ring_elevation` at the smallest phase
            angle that reaches it; None for the Sun behind the observer.
        **kwargs: The keywords of :func:`render_ring_system`; the grid is a
            detector grid of ``shape`` unless the test passes one, and the view is
            orthographic at the block's opening angle and a ``node_deg`` keyword
            (default 0) unless the test passes a ``projection``.

    Returns:
        The rendered maps.
    """
    kwargs.setdefault('grid', RenderGrid(shape))
    system = typed_ring_system(ring_system)
    # The ring plane's scale is the range times the NAC's angle per pixel.
    kwargs.setdefault(
        'km_per_pixel', float(system.range_km) * resolve_frame_rad_per_px('coiss_nac', 1)
    )
    node_deg = float(kwargs.pop('node_deg', 0.0))
    kwargs.setdefault(
        'projection', RingProjection(float(system.geometry.opening_deg_obs), node_deg)
    )
    if opening_deg_sun is not None:
        illumination, phase = sun_for_ring_elevation(
            opening_deg_obs=float(system.geometry.opening_deg_obs),
            opening_deg_sun=opening_deg_sun,
            node_deg=float(kwargs['projection'].node_deg),
        )
        kwargs['illumination_angle_deg'] = illumination
        kwargs['phase_angle_deg'] = phase
    return render_ring_system(shape, system, **kwargs)


def typed_ring_feature(feature: dict[str, Any]) -> RingFeatureEntry:
    """The typed form of one ring feature.

    Parameters:
        feature: The feature's mapping.

    Returns:
        The typed feature.
    """
    system = typed_ring_system({'geometry': _RING_GEOMETRY, 'features': [feature]})
    assert system.features is not None
    return system.features[0]


def typed_moonlet(moonlet: dict[str, Any]) -> RingMoonlet:
    """The typed form of one ring moonlet.

    Parameters:
        moonlet: The moonlet's mapping.

    Returns:
        The typed moonlet.
    """
    system = typed_ring_system({'geometry': _RING_GEOMETRY, 'moonlets': [moonlet]})
    assert system.moonlets is not None
    return system.moonlets[0]


def settings_for(scene: dict[str, Any], *, preview: bool = False) -> RenderSettings:
    """The render settings of a scene a test names only the keys it reads of.

    Parameters:
        scene: The scene, which needs at least ``random_seed``; an ``instrument`` it
            leaves out is the generic camera, and a size it leaves out is 64 by 64.
        preview: Whether the render is the scene editor's fast preview.

    Returns:
        The resolved settings.
    """
    return resolve_render_settings(typed_scene({'instrument': 'generic', **scene}), preview=preview)


def telemetry_context(**overrides: Any) -> TelemetryContext:
    """The shared context of a telemetry applier that a test calls by itself.

    Parameters:
        **overrides: The fields set by the test.  The others are a raw 12-bit frame's:
            the marker 0, the ceiling 4095, calibration unset, empty feature loci,
            uniform placement, unit binning, and an unset truth window.

    Returns:
        The context.
    """
    empty = np.empty(0, dtype=np.int64)
    fields: dict[str, Any] = {
        'marker_dn': 0.0,
        'dn_ceiling': 4095.0,
        'calibration': None,
        'loci': FeatureLoci(rows=empty, pixel_v=empty, pixel_u=empty),
        'adversarial': False,
        'binning': 1,
    }
    return TelemetryContext(**{**fields, **overrides})


def stage_frame(
    scene: dict[str, Any],
    *,
    shape: tuple[int, int] | None = None,
    oversample: int = 1,
    margin_px: int = 0,
) -> SimFrame:
    """A zeroed frame carrying a scene's settings, on a grid the test chooses.

    A test that runs one stage by itself picks the grid it reads, so the frame's
    oversampling factor and margin replace the ones the scene's settings resolve.

    Parameters:
        scene: The scene, which needs at least ``random_seed``; an ``instrument`` it
            leaves out is the generic camera, for the frame's scene as for its settings.
        shape: The detector-grid rows and columns; the scene's size by default.
        oversample: The render grid's oversampling factor.
        margin_px: How many detector pixels the planes extend past the frame.

    Returns:
        The frame.
    """
    size_v, size_u = shape if shape is not None else (int(scene['size_v']), int(scene['size_u']))
    typed = typed_scene({'instrument': 'generic', **scene})
    settings = dataclasses.replace(
        resolve_render_settings(typed),
        grid=RenderGrid((size_v, size_u), oversample),
        margin_px=margin_px,
    )
    return new_sim_frame(settings=settings, scene=typed)


#: The exposure, in seconds, at which a camera collects the light of a one second
#: exposure at the nominal surface scale.  A Cassini camera's surface rate follows its filter
#: table and the Sun distance, and a Voyager camera's DN scale follows its exposure and the Sun
#: distance, so a one second exposure of a lit surface clips.  A Voyager camera's value is
#: the exposure at which a surface of I/F 1.0 deposits 127.5 DN, half the 8-bit full scale,
#: at the camera's reference Sun distance.
NOMINAL_EXPOSURE_SEC: dict[str, float] = {
    'coiss_nac': 0.0426,
    'coiss_calib_nac': 0.0426,
    'coiss_wac': 0.0039,
    'coiss_calib_wac': 0.0039,
    'vgiss_1_nac': 0.2986,
    'vgiss_1_wac': 0.0474,
    'vgiss_2_nac': 0.1926,
    'vgiss_2_wac': 0.0358,
}


def nominal_exposure_sec(instrument: str) -> float:
    """The exposure, in seconds, that keeps a lit surface below the clip.

    Parameters:
        instrument: The scene's instrument.

    Returns:
        The camera's entry in :data:`NOMINAL_EXPOSURE_SEC`, else 1.0.
    """
    return NOMINAL_EXPOSURE_SEC.get(instrument, 1.0)


def frame_scene(
    *,
    instrument: str = 'coiss_nac',
    size: int | tuple[int, int] = 64,
    seed: int = 1,
    scene_name: str | None = None,
    **blocks: Any,
) -> dict[str, Any]:
    """An empty frame: the scene header and nothing in view unless a block adds it.

    Parameters:
        instrument: The ``instrument`` key.
        size: The image size in pixels, one number for a square frame or a
            ``(size_v, size_u)`` pair.
        seed: The ``random_seed`` key.
        scene_name: When given, the scene also carries ``scene_name`` and the
            current ``schema_version``, as a scene file does.
        **blocks: Further top-level scene keys (``bodies``, ``noise``,
            ``exposure_sec``, and so on), deep-copied into the scene.

    Returns:
        A fresh scene mapping.
    """
    size_v, size_u = (size, size) if isinstance(size, int) else size
    scene: dict[str, Any] = {}
    if scene_name is not None:
        scene['schema_version'] = CURRENT_SCHEMA_VERSION
        scene['scene_name'] = scene_name
    scene.update(
        {'instrument': instrument, 'size_v': size_v, 'size_u': size_u, 'random_seed': seed}
    )
    if 'exposure_sec' not in blocks and instrument in NOMINAL_EXPOSURE_SEC:
        scene['exposure_sec'] = nominal_exposure_sec(instrument)
    scene.update(copy.deepcopy(blocks))
    give_bodies_a_range(scene)
    return scene


def one_km_pixel_range(scene: dict[str, Any]) -> float:
    """The range, in km, at which one pixel of the scene's frame spans 1 km.

    A body at this range has semi-axes in km that equal its semi-axes in pixels.

    Parameters:
        scene: The scene mapping, which has an ``instrument`` and may state a ``detector``
            binning and plate scale.

    Returns:
        The reciprocal of the frame's angle per pixel, in radians.
    """
    detector = scene.get('detector') or {}
    return 1.0 / resolve_frame_rad_per_px(
        scene['instrument'], detector.get('binning', 1), detector.get('sky_pixel_scale_arcsec')
    )


def give_bodies_a_range(scene: dict[str, Any]) -> None:
    """Give each body that leaves out its range the range of :func:`one_km_pixel_range`.

    A body entry requires its range.  A test that gives only a body's size writes it in km,
    so that a pixel spans 1 km at the body and the size reads as pixels.  The planet of a
    ring system sits at the ring system's range.

    Parameters:
        scene: The scene mapping, changed in place.
    """
    ring = scene.get('ring_system') or {}
    planet = str(ring.get('planet', '')).upper()
    for body in scene.get('bodies') or ():
        if 'range_km' in body:
            continue
        at_planet = planet and str(body.get('name', '')).upper() == planet and 'range_km' in ring
        body['range_km'] = ring['range_km'] if at_planet else one_km_pixel_range(scene)


def pixels_to_km(
    radius_px: float,
    range_km: float,
    *,
    instrument: str = 'coiss_nac',
    binning: int = 1,
    sky_pixel_scale_arcsec: float | None = None,
) -> float:
    """The length in km that spans a given number of pixels at a given range.

    Parameters:
        radius_px: The length on the frame, in pixels.
        range_km: The distance from the observer, in km.
        instrument: The scene's instrument, which gives the angle per pixel.
        binning: The readout binning.
        sky_pixel_scale_arcsec: The scene's plate scale per native pixel, or None for the
            camera's.

    Returns:
        The length, in km.
    """
    return (
        radius_px * range_km * resolve_frame_rad_per_px(instrument, binning, sky_pixel_scale_arcsec)
    )


def apparent_body(
    radius_px: float,
    *,
    range_km: float,
    instrument: str = 'coiss_nac',
    binning: int = 1,
    sky_pixel_scale_arcsec: float | None = None,
    **keys: Any,
) -> dict[str, Any]:
    """A spherical body entry that spans a given radius in pixels at a given range.

    Parameters:
        radius_px: The radius the body has on the frame, in pixels.
        range_km: The body's ``range_km``.
        instrument: The scene's instrument, which gives the angle per pixel.
        binning: The readout binning.
        sky_pixel_scale_arcsec: The scene's plate scale per native pixel, or None for the
            camera's.
        **keys: Further body keys, deep-copied into the entry.

    Returns:
        A fresh body mapping whose three semi-axes are ``radius_px`` times the km spanned by
        one pixel at the range.
    """
    radius_km = pixels_to_km(
        radius_px,
        range_km,
        instrument=instrument,
        binning=binning,
        sky_pixel_scale_arcsec=sky_pixel_scale_arcsec,
    )
    return {
        'range_km': range_km,
        'semi_a_km': radius_km,
        'semi_b_km': radius_km,
        'semi_c_km': radius_km,
        **copy.deepcopy(keys),
    }


def ring_frame_scene(**blocks: Any) -> dict[str, Any]:
    """A frame with a ring system and the small planet that the ring system needs.

    Parameters:
        **blocks: The keywords of :func:`frame_scene`, with a ``ring_system`` that has a
            ``geometry``.

    Returns:
        A fresh scene mapping from :func:`with_ring_planet`.
    """
    return with_ring_planet(frame_scene(**blocks))


def disc_body(
    center_v: float,
    center_u: float,
    radius: float,
    *,
    name: str = 'B',
    instrument: str = 'coiss_nac',
    binning: int = 1,
    **keys: Any,
) -> dict[str, Any]:
    """A spherical body entry: all three semi-axes are one length.

    A body that states a ``range_km`` has ``radius`` as its radius in pixels at that range.
    A body without one has ``radius`` in km, which reads as pixels in a scene of
    :func:`frame_scene`, where a pixel spans 1 km.

    Parameters:
        center_v: The body center's ``center_v``.
        center_u: The body center's ``center_u``.
        radius: The radius, in pixels when ``range_km`` is among the keys and in km
            otherwise.
        name: The body's ``name``.
        instrument: The scene's instrument, which gives the angle per pixel when the body
            states its range.
        binning: The scene's readout binning.
        **keys: Further body keys (``range_km``, ``texture``, and so on),
            deep-copied into the entry.

    Returns:
        A fresh body mapping, ready for a scene's ``bodies`` list.
    """
    entry = {'name': name, 'center_v': center_v, 'center_u': center_u}
    if 'range_km' in keys:
        entry.update(apparent_body(radius, instrument=instrument, binning=binning, **keys))
        return entry
    entry.update(semi_a_km=radius, semi_b_km=radius, semi_c_km=radius)
    entry.update(copy.deepcopy(keys))
    return entry


def disc_scene(instrument: str, **blocks: Any) -> dict[str, Any]:
    """A 96 by 96 frame of a centered lit disc, about 30 pixels across.

    Parameters:
        instrument: The scene's instrument.
        **blocks: Further keyword arguments of :func:`frame_scene`.  Each one replaces
            the default of the same name (``size``, ``seed``, ``exposure_sec``, or
            ``bodies``) or adds a top-level scene key.

    Returns:
        A fresh scene mapping.
    """
    defaults: dict[str, Any] = {
        'size': 96,
        'seed': 3,
        'exposure_sec': nominal_exposure_sec(instrument),
        'bodies': [
            {
                'name': 'B',
                'center_v': 48,
                'center_u': 48,
                'semi_a_km': 15.0,
                'semi_b_km': 14.0,
                'semi_c_km': 14.0,
            }
        ],
    }
    return frame_scene(instrument=instrument, **(defaults | blocks))


def body_scene(
    radius: float = 10.0, *, body: dict[str, Any] | None = None, **frame: Any
) -> dict[str, Any]:
    """A frame holding one fully lit spherical body, named RHEA, at the frame center.

    The scene gives no ``sun``, so the body is lit from the observer's direction.

    Parameters:
        radius: The body's semi-axes, in pixels.
        body: Body keys that add to or replace the default body's keys.
        **frame: Keyword arguments for :func:`frame_scene`.

    Returns:
        A fresh scene mapping.
    """
    scene = frame_scene(**frame)
    extra = copy.deepcopy(body) if body is not None else {}
    detector = scene.get('detector') or {}
    entry = {
        'name': 'RHEA',
        'center_v': scene['size_v'] / 2.0,
        'center_u': scene['size_u'] / 2.0,
        **apparent_body(
            radius,
            range_km=extra.get('range_km', one_km_pixel_range(scene)),
            instrument=scene['instrument'],
            binning=detector.get('binning', 1),
            sky_pixel_scale_arcsec=detector.get('sky_pixel_scale_arcsec'),
        ),
    }
    entry.update(extra)
    scene['bodies'] = [entry]
    give_bodies_a_range(scene)
    return scene


def star_entry(v: float, u: float, vmag: float, *, name: str = 'S', **keys: Any) -> dict[str, Any]:
    """A star entry.

    Parameters:
        v: The star's ``v`` position.
        u: The star's ``u`` position.
        vmag: The star's visual magnitude.
        name: The star's ``name``.
        **keys: Further star keys (``catalog_error_v``, ``delta_mag``, and so on),
            deep-copied into the entry.

    Returns:
        A fresh star mapping, ready for a scene's ``stars`` list.
    """
    return {'name': name, 'v': v, 'u': u, 'vmag': vmag, **copy.deepcopy(keys)}


def ring_view_mu(
    v: float, u: float, *, center_v: float, center_u: float, opening_deg_obs: float
) -> float:
    """The cosine of the viewing angle from the ring normal at frame position ``(v, u)``.

    A ring system with a range is drawn in perspective: the pinhole camera sits at the
    ring's range, with focal length ``f`` pixels equal to the reciprocal of the NAC's
    angle per pixel. The ray through ``(v, u)`` is ``(u - cu, v - cv, f)`` in pixels, and
    the ring normal is ``(0, cos B, sin B)`` for opening ``B``, with the near arm toward
    larger v. Then ``mu = |n . ray| / |ray|``, which is ``sin B`` at the ring center and
    differs from it by about ``(v - cv) / (f tan B)`` elsewhere.

    Parameters:
        v: The frame row, in pixels.
        u: The frame column, in pixels.
        center_v: The ring center's row.
        center_u: The ring center's column.
        opening_deg_obs: The ring opening angle toward the observer, in degrees.

    Returns:
        The cosine of the angle between the ray and the ring normal.
    """
    focal = 1.0 / resolve_frame_rad_per_px('coiss_nac', 1)
    dv = v - center_v
    du = u - center_u
    opening = math.radians(opening_deg_obs)
    along = dv * math.cos(opening) + focal * math.sin(opening)
    return abs(along) / math.sqrt(du**2 + dv**2 + focal**2)


def ring_system_block(
    center_v: float,
    center_u: float,
    features: list[dict[str, Any]],
    *,
    opening_deg_obs: float = 90.0,
    node_deg: float = 0.0,
    **keys: Any,
) -> dict[str, Any]:
    """A ``ring_system`` block, seen face-on unless told otherwise.

    Parameters:
        center_v: The ring center's ``center_v``.
        center_u: The ring center's ``center_u``.
        features: The ring features, deep-copied into the block.
        opening_deg_obs: The ring opening angle toward the observer, in degrees.
        node_deg: The sky position angle of the ascending node, in degrees.
        **keys: Further ``ring_system`` keys (``azimuthal``, ``moonlets``, and so
            on), deep-copied into the block.

    Returns:
        A fresh ``ring_system`` mapping.
    """
    return {
        'geometry': {
            'center_v': center_v,
            'center_u': center_u,
            'opening_deg_obs': opening_deg_obs,
            'node_deg': node_deg,
        },
        'features': copy.deepcopy(features),
        **copy.deepcopy(keys),
    }


def lit_body(
    raw: dict[str, Any],
    *,
    illumination_angle: float = 0.0,
    phase_angle: float = 0.0,
    wavelength_nm: float | None = None,
    km_per_pixel: float = 1.0,
) -> LitBody:
    """The parsed body entry with the light of a Sun on it, as the renderer takes it.

    Parameters:
        raw: A body entry (see :func:`disc_body`).  It states its semi-axes in km and, when
            it leaves out its range, sits at 1 km.
        illumination_angle: The image-plane direction of the light, in degrees.
        phase_angle: The phase angle, in degrees.
        wavelength_nm: The effective wavelength of the scene's camera and filter, or None for
            a scene whose camera or filter has none.
        km_per_pixel: The km spanned by one pixel of the render grid at the body, so the
            default draws the semi-axes in km as pixels.

    Returns:
        The parsed body, with the two angles, its resolved photometry, and its scale.
    """
    body = parse_body({'range_km': 1.0, **raw})
    return LitBody.lit(
        body,
        illumination_angle=illumination_angle,
        phase_angle=phase_angle,
        photometry=resolve_body_photometry(body, wavelength_nm=wavelength_nm),
        km_per_pixel=km_per_pixel,
    )
