"""Matched sim-scene construction for the realism-match runner.

Every real cohort frame gets one matched simulated frame: same instrument
signal chain (``artifacts.instrument_defaults``), same exposure, and scene
content of the same class -- a star field for a star frame, an ellipsoid
whose apparent diameter, phase angle, and position mirror the real body for
a limb frame, a multi-feature ring system for a ring frame, a bare sky for the
negative / scattered-light frames.  Matching content class and exposure is
what makes the FOM 5 strata and the FOM 3 bins compare the forward model
rather than what the spacecraft happened to point at.  A matched body is as
bright as the real one: its normal albedo is measured from the real disc's
I/F where the real product is calibrated and its disc is not clipped, and it
is white otherwise.

A ring frame keeps its class's opening angle, whatever the navigator does with it: the
scale is the only thing drawn to let the production ring model emit edges, and a frame that
cannot emit them at that opening is drawn as an annulus.

Scenes are deterministic: the random seed derives from the real frame's
image_id, so re-running the runner re-renders identical frames.

The matched scenes plant **zero offset**: realism statistics measure image
texture, not recovery, so predicted feature positions equal actual ones and
no shifting is needed on the sim side.  A star twin's stars are the real
frame's catalog stars, placed where they appear in the real frame (see
:mod:`util.sim_realism.sim_realism_twin_stars`).
"""

from __future__ import annotations

import copy
import math
import random
import zlib
from typing import Any

import numpy as np
from util.ring_frame import (
    PLANET,
    RingletEntry,
    add_saturn,
    anchor_crosses_frame,
    anchor_edges_resolved,
    catalog_ringlet,
    catalog_ringlets,
    edge_scale_limit_km_per_px,
    feature_min_width_px,
    frame_rad_per_px,
    pin_ring_epoch,
    planet_covers_point,
    ring_center_under,
    ring_clearance_px,
)

from spindoctor.config import DEFAULT_CONFIG
from spindoctor.sim.instruments.resolvers import binning_for_frame_size
from spindoctor.sim.scene.fields import default_limb_roughness_rms
from spindoctor.sim.scene.validate import validate_sim_params
from spindoctor.sim.shared.lighting import camera_frame_light
from spindoctor.sim.shared.ring_projection import RingProjection, ring_sky_from_plane
from spindoctor.sim.twin import sun_angles_deg

__all__ = [
    'MATCHED_BODY_LAW',
    'RING_CLASSES',
    'STAR_CLASSES',
    'RingPlacementError',
    'limb_scene',
    'matched_scene',
    'ring_scene',
    'sky_scene',
    'star_field_scene',
]

# The frame size that the ring scene's body offset is laid out for.  A matched ring scene
# scales it to the real frame's size.
_DEFAULT_SCENE_SIZE = 512

# The scale at a matched frame's sphere (km/px).
_BODY_KM_PER_PX = 10.0

# The finest scale a matched ring frame samples (km/px), for a frame whose pixels are fine
# enough to keep the camera well outside Saturn at that scale.  The coarsest is the scale
# below which the production ring model draws per-edge features.
_RING_SCALE_FLOOR_KM_PER_PX = 10.0
# The camera's range from Saturn's center, in Saturn's largest radii, that a matched ring
# frame's scale keeps at least.  At 1.5 the camera stands half a radius above the surface of
# the equator, so the renderer's pinhole view of the planet is valid.
_RING_MIN_RANGE_RADII = 1.5
# A ringlet is a ring feature when it is at least this wide in the frame (px).  A narrower
# one is a hairline that the frame's edge statistics do not measure.
_RING_MIN_WIDTH_PX = 4.0
# The ring features are the catalog ringlets within this fraction of the frame's smaller
# side of the anchor ringlet, along the ring radius, up to the optical depths below.
_RING_WINDOW_FRACTION = 0.4
_RING_TAUS = (2.0, 0.8, 0.3)
# The gap, in pixels, between a ring_plus_body frame's body limb and the nearest ring edge.
_RING_BODY_CLEARANCE_PX = 10.0
# The passes that move a ring_plus_body frame's rings out of the body's way, and the draws of
# a ring frame's scale and ringlets that one frame may take to meet its conditions.
_RING_CLEARANCE_PASSES = 8
# Each pass aims this far past the clearance, because the gap answers a move of the rings by
# less than one pixel per pixel and a pass that aims at the clearance only approaches it.
_RING_CLEARANCE_AIM_PX = 2.0
_RING_DRAWS = 4
# The redraws of a scale, below the one that emitted no edge, once the floor scale has emitted one.
_RING_SCALE_REDRAWS = 2
# A frame whose scales below the edge limit all fail to place the rings takes the first scale
# above the limit in a geometric sequence from it: up to this many steps, each this many times
# the last.
_RING_COARSE_STEPS = 6
_RING_COARSE_FACTOR = 1.25
# The opening angle and the ring longitude of the two ring geometries.  A shallow opening
# at the ansa turns each edge into a hairpin.  A steep opening at the end of the minor axis
# leaves each edge nearly straight.
_RING_CURVED_VIEW = (12.0, 0.0)
_RING_FLAT_VIEW = (65.0, 90.0)

# Scene classes mapped to matched content builders (sidecar primary tags).  A star
# class's twin holds its real frame's catalog stars.
STAR_CLASSES = frozenset(
    {
        'star_dominated',
        'stars_plus_body',
        'faint_stars',
        'one_bright_star_no_body',
        'two_bright_stars_no_body',
    }
)
_LIMB_CLASSES = frozenset(
    {'body_full_fov', 'body_partial_overflow', 'high_phase_terminator', 'multi_body'}
)


class RingPlacementError(RuntimeError):
    """No draw of a matched ring frame keeps Saturn out of the frame and the rings clear."""


# The scene classes whose matched frames carry a ring system.
RING_CLASSES = frozenset({'ring_only_flat', 'ring_only_curved', 'ring_plus_body'})

# Content matching, not tuning: the cohort's limb frames are airless icy satellites,
# whose discs follow McEwen's lunar-Lambert law (see the law study in
# sim_realism_laws.py).  The law is stated, although it is the scene default, because
# the matched body's normal albedo is measured against it.
MATCHED_BODY_LAW = 'lunar_lambert'
"""The photometric law of every matched body, and the law its normal albedo is
measured against."""


def _matched_body(
    scene: dict[str, Any], *, center_v: float, center_u: float, semi_px: float
) -> dict[str, Any]:
    """The matched scene's sphere, drawn ``semi_px`` in radius on the frame.

    The sphere sits where a pixel spans ``_BODY_KM_PER_PX`` km, so its radius in km is
    ``semi_px`` times that, and its range is the one that gives the scene's frame that scale.

    Parameters:
        scene: The scene mapping, which has an ``instrument`` and the frame's detector.
        center_v: The sphere's center row, in pixels.
        center_u: The sphere's center column, in pixels.
        semi_px: The sphere's radius as drawn on the frame, in pixels.

    Returns:
        The body entry.
    """
    return {
        'name': 'REALISM_BODY',
        'center_v': center_v,
        'center_u': center_u,
        'semi_a_km': semi_px * _BODY_KM_PER_PX,
        'semi_b_km': semi_px * _BODY_KM_PER_PX,
        'semi_c_km': semi_px * _BODY_KM_PER_PX,
        'range_km': _BODY_KM_PER_PX / frame_rad_per_px(scene),
        'photometric_law': MATCHED_BODY_LAW,
    }


def _seed_for(image_id: str) -> int:
    """Deterministic scene seed from the matched real frame's image_id."""
    return int(zlib.crc32(image_id.encode('utf-8')) & 0x7FFFFFFF)


def _base_scene(
    scene_name: str, instrument: str, exposure_sec: float, seed: int, size_vu: tuple[int, int]
) -> dict[str, Any]:
    """The shared scene skeleton: instrument chain on, zero offset.

    A cohort frame smaller than its camera's native frame is a binned readout,
    so the matched scene selects that binning and renders through its mode.
    :func:`matched_scene` adds the real frame's filter and gain state.
    """
    binning = binning_for_frame_size(instrument, size_vu)
    scene: dict[str, Any] = {
        'schema_version': 2,
        'scene_name': scene_name,
        'instrument': instrument,
        'size_v': int(size_vu[0]),
        'size_u': int(size_vu[1]),
        'random_seed': seed,
        'exposure_sec': float(exposure_sec),
        'offset_v': 0.0,
        'offset_u': 0.0,
        'artifacts': {'instrument_defaults': True},
        'bodies': [],
    }
    if binning > 1:
        scene['detector'] = {'binning': binning}
    return scene


def _star_list(
    seed: int, count: int, size_vu: tuple[int, int], *, vmag_bright: float, vmag_step: float
) -> list[dict[str, Any]]:
    """A deterministic scattered star field with a magnitude ladder."""
    # A small linear-congruential walk keeps this independent of numpy so
    # scene construction (not rendering) never draws from a global RNG.
    state = seed or 1
    stars: list[dict[str, Any]] = []
    margin = 24.0
    span = min(size_vu) - 2 * margin
    for i in range(count):
        state = (1103515245 * state + 12345) % (1 << 31)
        v = margin + span * (state / float(1 << 31))
        state = (1103515245 * state + 12345) % (1 << 31)
        u = margin + span * (state / float(1 << 31))
        stars.append(
            {
                'name': f'R{i}',
                'v': round(v, 2),
                'u': round(u, 2),
                'vmag': round(vmag_bright + vmag_step * i, 2),
            }
        )
    return stars


def sky_scene(
    image_id: str, instrument: str, exposure_sec: float, size_vu: tuple[int, int]
) -> dict[str, Any]:
    """A matched frame for negative / scattered-light / offscreen classes.

    A sparse dim star field keeps the frame from being pathologically
    empty while leaving nearly every patch pure detector output.
    """
    seed = _seed_for(image_id)
    scene = _base_scene(f'realism_sky_{image_id}', instrument, exposure_sec, seed, size_vu)
    scene['stars'] = _star_list(seed, 5, size_vu, vmag_bright=10.0, vmag_step=0.5)
    return scene


def star_field_scene(
    image_id: str,
    instrument: str,
    exposure_sec: float,
    size_vu: tuple[int, int],
    *,
    stars: list[dict[str, Any]],
    sky_counts: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """A matched star-field frame for the star scene classes.

    Parameters:
        image_id: The matched real frame's image_id (drives the seed).
        instrument: Sim instrument name.
        exposure_sec: The real frame's exposure.
        size_vu: The real frame's (v, u) shape.
        stars: The real frame's catalog stars as scene star entries, from
            :func:`util.sim_realism.sim_realism_twin_stars.catalog_twin_stars`.  The
            scene holds a copy of each entry; an empty list gives a frame without
            catalog stars.
        sky_counts: The ``sky_counts`` block of the stars fainter than the catalog's
            limit; None leaves the frame without background stars.
    """
    seed = _seed_for(image_id)
    scene = _base_scene(f'realism_stars_{image_id}', instrument, exposure_sec, seed, size_vu)
    scene['stars'] = [dict(star) for star in stars]
    if sky_counts is not None:
        scene['sky_counts'] = dict(sky_counts)
    return scene


def limb_scene(
    image_id: str,
    instrument: str,
    exposure_sec: float,
    size_vu: tuple[int, int],
    *,
    diameter_px: float,
    phase_angle_deg: float,
    normal_albedo: float | None = None,
    illumination_deg: float = 0.0,
    center_vu: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """A matched limb frame: one ellipsoid at the real body's scale, phase, and position.

    The frame renders at the real frame's size with the real body's apparent diameter,
    centered where the real body sits, so the FOM 1/5 floor statistics and the sky beside
    the limb are measured on the same parts of both frames.  A frame-filling real body is
    matched by a frame-filling simulated one, and a body that overflows one side of the
    real frame overflows the same side of the matched frame.

    Parameters:
        image_id: The matched real frame's image_id (drives the seed).
        instrument: Sim instrument name.
        exposure_sec: The real frame's exposure.
        size_vu: The real frame's (v, u) shape.
        diameter_px: The real body's predicted apparent diameter.
        phase_angle_deg: The real body's phase angle, in degrees, which the matched body
            is lit at.
        normal_albedo: The real body's normal albedo, measured from its disc's I/F;
            None leaves the body white (normal albedo 1).
        illumination_deg: The in-image direction the real body's light comes from, in
            degrees (0 from the top of the image, 90 from the right), so the matched limb
            is lit along the same stretch as the real one.
        center_vu: The real body's center in the image, as a pixel-corner position; None
            centers the body in the frame.

    Returns:
        The scene mapping.  Its Sun angles are stated for a body on the optical axis.
        They are chosen so that the renderer lights the matched body, at its position, at
        the real body's phase and illumination angles.
    """
    seed = _seed_for(image_id)
    scene = _base_scene(f'realism_limb_{image_id}', instrument, exposure_sec, seed, size_vu)
    # The sphere's radius is half the apparent diameter in pixels, so that it renders a
    # silhouette of that diameter.
    semi_px = max(40.0, float(diameter_px)) / 2.0
    center_v, center_u = (size_vu[0] / 2.0, size_vu[1] / 2.0) if center_vu is None else center_vu
    scene['bodies'] = [_matched_body(scene, center_v=center_v, center_u=center_u, semi_px=semi_px)]
    # The scene states the Sun as a body on the optical axis sees it, and the renderer
    # turns it by the body's offset from the axis.  The real body's light is therefore
    # turned back into the camera frame, and its angles are read there as the twin
    # generator reads a real frame's Sun (sun_angles_deg).
    light_v, light_u, light_z = camera_frame_light(
        float(illumination_deg),
        float(min(max(phase_angle_deg, 0.0), 179.0)),
        offset_v_px=center_v - size_vu[0] / 2.0,
        offset_u_px=center_u - size_vu[1] / 2.0,
        rad_per_px=frame_rad_per_px(scene),
    )
    sun_illumination, sun_phase = sun_angles_deg(np.array([light_u, light_v, -light_z]))
    scene['sun'] = {'illumination_angle': sun_illumination, 'phase_angle': sun_phase}
    _set_normal_albedo(scene, normal_albedo)
    scene['stars'] = _star_list(seed, 5, size_vu, vmag_bright=9.0, vmag_step=0.5)
    return scene


def _set_normal_albedo(scene: dict[str, Any], normal_albedo: float | None) -> None:
    """Give the scene's one body the real body's normal albedo, when it was measured."""
    if normal_albedo is not None:
        scene['bodies'][0]['normal_albedo'] = float(normal_albedo)


def matched_subject_bodies(scene: dict[str, Any]) -> list[dict[str, Any]]:
    """The bodies of a matched scene that are its subject, without the ring planet.

    The planet of a ring system sits outside a ring frame and is not the frame's subject.

    Parameters:
        scene: The matched scene.

    Returns:
        The scene's bodies other than the planet that its ring system circles, in scene
        order.
    """
    ring_planet = (scene.get('ring_system') or {}).get('planet')
    return [body for body in scene.get('bodies') or [] if body['name'] != ring_planet]


def ring_scale_floor_km_per_px(rad_per_px: float) -> float:
    """The finest ring scale that a frame of this angular pixel scale can hold.

    The camera stands ``km_per_px / rad_per_px`` km from Saturn's center, so a coarse
    pixel needs a coarser ring scale to keep the camera outside the planet.  The range
    must reach :data:`_RING_MIN_RANGE_RADII` of the body-shape table's largest Saturn radius.

    Parameters:
        rad_per_px: The angle one pixel spans, in radians.

    Returns:
        The larger of :data:`_RING_SCALE_FLOOR_KM_PER_PX` and the scale that gives that range,
        in km per pixel.
    """
    radii_km = DEFAULT_CONFIG.sky.bodies.shape[PLANET].radii_km
    assert radii_km is not None  # the packaged table states it for Saturn
    return max(_RING_SCALE_FLOOR_KM_PER_PX, _RING_MIN_RANGE_RADII * max(radii_km) * rad_per_px)


def ring_scene(
    image_id: str,
    instrument: str,
    exposure_sec: float,
    size_vu: tuple[int, int],
    *,
    curved: bool,
    with_body: bool,
    diameter_px: float = 150.0,
    phase_angle_deg: float = 45.0,
    normal_albedo: float | None = None,
    illumination_deg: float = 0.0,
) -> dict[str, Any]:
    """A matched ring frame: up to three sharp-edged catalog ringlets around Saturn.

    The frame keeps its class's opening angle.  The frame is drawn again, at a new scale and
    with new ringlets, until Saturn stays out of it and the rings clear the body.  The scale
    is then lowered until :func:`~util.ring_frame.anchor_edges_resolved` finds that the
    production ring model emits an edge of the anchor ringlet.  That model reads the projected
    radial resolution, which the opening foreshortens, so at a scale below the nominal edge
    limit it may draw the rings as an annulus.  When it draws an annulus even at the
    floor scale, the frame is infeasible at its class's opening and takes the first draw that
    keeps Saturn out and the rings clear.  A frame whose draws below the edge limit all fail
    takes the first coarser scale that has a placement (see :func:`_ring_scene_coarser`).  The
    model draws either fallback as an annulus, or leaves out a ringlet too narrow for the
    projected resolution, and may then emit no ring feature at all; the realism match leaves
    such a frame out (see :func:`util.sim_realism.sim_realism.run_realism_match`).

    Parameters:
        image_id: The matched real frame's image_id (drives the seed, the scale, and
            the ringlets).
        instrument: Sim instrument name.
        exposure_sec: The real frame's exposure.
        size_vu: The real frame's (v, u) shape.
        curved: True for a shallow opening at the ansa, where each edge is a hairpin.  False
            for a steep opening at the end of the minor axis, where the edges cross the
            frame nearly straight.
        with_body: Add a body at the frame center, with the rings off to one side of it
            (the ring_plus_body class).
        diameter_px: The real body's predicted apparent diameter for the
            ``with_body`` case.  The cohort's ring_plus_body frames carry
            small moons at every phase, and a fixed-size body would place
            the sim widths in a different FOM 3 stratum than the matched
            real body's.
        phase_angle_deg: The real frame's phase angle for the ``with_body``
            case (same stratification argument).
        normal_albedo: The real body's normal albedo for the ``with_body`` case;
            None leaves the body white.
        illumination_deg: The in-image direction the real body's light comes from, for
            the ``with_body`` case.

    Returns:
        The scene mapping.

    Raises:
        RingPlacementError: If no draw keeps Saturn out of the frame and the rings clear, at a
            scale below the edge limit or in the coarser sequence above it.
    """
    seed = _seed_for(image_id)
    rng = random.Random(seed)
    fallback: dict[str, Any] | None = None
    for _ in range(_RING_DRAWS):
        scene, geometric = _ring_scene_draw(
            rng,
            image_id,
            instrument,
            exposure_sec,
            size_vu,
            seed=seed,
            curved=curved,
            with_body=with_body,
            diameter_px=diameter_px,
            phase_angle_deg=phase_angle_deg,
            normal_albedo=normal_albedo,
            illumination_deg=illumination_deg,
        )
        if scene is not None:
            return scene
        fallback = fallback or geometric
    if fallback is None:
        fallback = _ring_scene_coarser(
            random.Random(seed),
            image_id,
            instrument,
            exposure_sec,
            size_vu,
            seed=seed,
            curved=curved,
            with_body=with_body,
            diameter_px=diameter_px,
            phase_angle_deg=phase_angle_deg,
            normal_albedo=normal_albedo,
            illumination_deg=illumination_deg,
        )
    if fallback is None:
        raise RingPlacementError(
            f'no ring frame of {image_id} keeps the rings clear in {_RING_DRAWS} draws, or at '
            f'any of {_RING_COARSE_STEPS} scales above the edge limit'
        )
    return fallback


def _ring_scene_coarser(
    rng: random.Random,
    image_id: str,
    instrument: str,
    exposure_sec: float,
    size_vu: tuple[int, int],
    *,
    seed: int,
    curved: bool,
    with_body: bool,
    diameter_px: float,
    phase_angle_deg: float,
    normal_albedo: float | None,
    illumination_deg: float,
) -> dict[str, Any] | None:
    """The first ring scene above the edge limit that keeps Saturn out and the rings clear.

    A frame whose camera cannot stand outside Saturn at a scale below the edge limit, such as a
    wide-angle frame with a body in it, has no frame that the production ring model draws as
    edges.  The model draws it as an annulus.  The scale then rises from the limit in
    :data:`_RING_COARSE_STEPS` steps of :data:`_RING_COARSE_FACTOR` each, and the first scale
    with a placement gives the scene.  The model's feature filter keeps a ringlet that is at
    least :func:`~util.ring_frame.feature_min_width_px` wide, and that is the narrowest the
    scene's ringlets may be at these scales, where :data:`_RING_MIN_WIDTH_PX` leaves no ringlet
    of the catalog.  The anchor ringlet's edges must cross the detector, so that the frame
    shows rings.

    Parameters:
        rng: The generator the anchor ringlet is drawn from.
        image_id: The matched real frame's image_id.
        instrument: Sim instrument name.
        exposure_sec: The real frame's exposure.
        size_vu: The real frame's (v, u) shape.
        seed: The frame's seed.
        curved: True for the shallow opening at the ansa.
        with_body: Whether a body sits at the frame center.
        diameter_px: The real body's predicted apparent diameter.
        phase_angle_deg: The real frame's phase angle.
        normal_albedo: The real body's normal albedo, or None.
        illumination_deg: The in-image direction the real body's light comes from.

    Returns:
        The scene, or None when no scale of the sequence has a placement that shows the
        anchor ringlet.
    """
    base = _base_scene(f'realism_ring_{image_id}', instrument, exposure_sec, seed, size_vu)
    limit = edge_scale_limit_km_per_px()
    for step in range(1, _RING_COARSE_STEPS + 1):
        placed = _ring_scene_at(
            base,
            rng,
            limit * _RING_COARSE_FACTOR**step,
            seed=seed,
            size_vu=size_vu,
            curved=curved,
            with_body=with_body,
            diameter_px=diameter_px,
            phase_angle_deg=phase_angle_deg,
            normal_albedo=normal_albedo,
            illumination_deg=illumination_deg,
            min_width_px=feature_min_width_px(),
        )
        if placed is not None and anchor_crosses_frame(*placed):
            return placed[0]
    return None


def _body_offset_point(
    lon_deg: float,
    radius_km: float,
    near: list[RingletEntry],
    *,
    km_per_px: float,
    rad_per_px: float,
    opening: float,
    frame_center: tuple[float, float],
    body_semi_px: float,
    minimum_offset_px: float,
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """The anchor point and ring center that keep the rings clear of a body at the frame center.

    The rings lie off to one side of the body, along the direction in which the ring radius
    grows on the sky.  The first offset is the one in the orthographic view.  The renderer's
    perspective view moves the edges, so each pass measures the gap in that view and moves the
    point out by the shortfall.

    Parameters:
        lon_deg: The anchor point's ring-plane longitude, in degrees.
        radius_km: The anchor point's ring-plane radius, in km.
        near: The ringlets whose edges are drawn.
        km_per_px: The ring-plane scale at the ring center.
        rad_per_px: The angle one pixel spans, in radians.
        opening: The observer's ring opening angle, in degrees.
        frame_center: The image position of the frame center, the body, and the optical axis.
        body_semi_px: The body's radius, in pixels.
        minimum_offset_px: The least distance of the anchor point from the frame center.

    Returns:
        The anchor point and the ring center, or None when no pass clears the body.
    """
    view = RingProjection(opening, 0.0)
    lam = np.asarray(math.radians(lon_deg))
    radii = np.asarray([radius_km, radius_km + km_per_px])
    dvs, dus = ring_sky_from_plane(radii, lam, projection=view)
    dv_out, du_out = float(dvs[1] - dvs[0]), float(dus[1] - dus[0])
    step = math.hypot(dv_out, du_out)
    # The sky offsets are in km, as the radii are, so one pixel of ring radius moves the sky
    # by step / km_per_px pixels.
    px_per_px = step / km_per_px
    # The innermost selected edge lies this far inward of the anchor point, on the sky.
    inner_km = min(ringlet.inner_km for ringlet in near)
    inner_reach_px = (radius_km - inner_km) / km_per_px * px_per_px
    offset = max(minimum_offset_px, body_semi_px + inner_reach_px + _RING_BODY_CLEARANCE_PX)
    edge_radii = [km for ringlet in near for km in (ringlet.inner_km, ringlet.outer_km)]
    for _ in range(_RING_CLEARANCE_PASSES):
        point = (
            frame_center[0] + offset * dv_out / step,
            frame_center[1] + offset * du_out / step,
        )
        center = ring_center_under(
            point,
            frame_center,
            radius_km=radius_km,
            lon_deg=lon_deg,
            km_per_px=km_per_px,
            rad_per_px=rad_per_px,
            opening_deg_obs=opening,
            node_deg=0.0,
        )
        gap = (
            ring_clearance_px(
                frame_center,
                center,
                frame_center_vu=frame_center,
                radii_km=edge_radii,
                km_per_px=km_per_px,
                rad_per_px=rad_per_px,
                opening_deg_obs=opening,
                node_deg=0.0,
            )
            - body_semi_px
        )
        if gap >= _RING_BODY_CLEARANCE_PX:
            return point, center
        offset += _RING_BODY_CLEARANCE_PX + _RING_CLEARANCE_AIM_PX - gap
    return None


def _ring_scene_at(
    base: dict[str, Any],
    rng: random.Random,
    km_per_px: float,
    *,
    seed: int,
    size_vu: tuple[int, int],
    curved: bool,
    with_body: bool,
    diameter_px: float,
    phase_angle_deg: float,
    normal_albedo: float | None,
    illumination_deg: float,
    min_width_px: float = _RING_MIN_WIDTH_PX,
) -> tuple[dict[str, Any], str] | None:
    """The ring scene of one scale, at its class's opening, and its anchor ringlet's key.

    The anchor ringlet is drawn from the catalog ringlets at least ``min_width_px`` wide at
    the scale, and the ring features are the ringlets nearest it.

    Parameters:
        base: The scene without a ring system.
        rng: The generator the anchor ringlet is drawn from.
        km_per_px: The ring-plane scale at the ring center.
        seed: The frame's seed.
        size_vu: The real frame's (v, u) shape.
        curved: True for the shallow opening at the ansa.
        with_body: Whether a body sits at the frame center.
        diameter_px: The real body's predicted apparent diameter.
        phase_angle_deg: The real frame's phase angle.
        normal_albedo: The real body's normal albedo, or None.
        illumination_deg: The in-image direction the real body's light comes from.
        min_width_px: The narrowest ringlet, in pixels at the scale, that the anchor and the
            other ring features may be.

    Returns:
        The scene and the upper-cased key of its anchor ringlet, or None when no catalog
        ringlet is wide enough or no placement of the rings keeps Saturn out of the frame and
        the rings clear of the body.
    """
    scene = copy.deepcopy(base)
    rad_per_px = frame_rad_per_px(scene)
    opening, first_lon_deg = _RING_CURVED_VIEW if curved else _RING_FLAT_VIEW
    ringlets = [
        ringlet for ringlet in catalog_ringlets() if ringlet.width_km >= min_width_px * km_per_px
    ]
    if not ringlets:
        return None
    anchor = rng.choice(ringlets)
    window_km = _RING_WINDOW_FRACTION * min(size_vu) * km_per_px
    near = sorted(
        (ringlet for ringlet in ringlets if abs(ringlet.mid_km - anchor.mid_km) <= window_km),
        key=lambda ringlet: abs(ringlet.mid_km - anchor.mid_km),
    )[: len(_RING_TAUS)]
    scene['ring_system'] = {
        'geometry': {'opening_deg_obs': opening, 'node_deg': 0.0},
        'features': [
            catalog_ringlet(ringlet, tau=tau, navigable=True)
            for ringlet, tau in zip(near, _RING_TAUS, strict=False)
        ],
    }
    frame_center = (size_vu[0] / 2.0, size_vu[1] / 2.0)
    radius_km = float(np.mean([ringlet.mid_km for ringlet in near]))
    half_diagonal_px = 0.5 * math.hypot(*size_vu)
    semi_px = max(40.0, float(diameter_px)) / 2.0
    # The rings lie at the far side of the planet at the first longitude, where Saturn can
    # cover the whole frame in perspective.  The longitude on the near side then keeps them
    # in view.  The perspective test is the one the renderer's pinhole camera implies, and it
    # holds the planet out of the frame at either longitude.
    center: tuple[float, float] | None = None
    for lon_deg in dict.fromkeys((first_lon_deg, (180.0 + first_lon_deg) % 360.0)):
        if with_body:
            # The body sits at the frame center and the rings lie off to the side of it.  The
            # compositor refuses a ring system that overlaps a body that lacks a range.
            placed = _body_offset_point(
                lon_deg,
                radius_km,
                near,
                km_per_px=km_per_px,
                rad_per_px=rad_per_px,
                opening=opening,
                frame_center=frame_center,
                body_semi_px=semi_px,
                minimum_offset_px=150.0 * min(size_vu) / _DEFAULT_SCENE_SIZE,
            )
            if placed is None:
                continue
            candidate = placed[1]
        else:
            candidate = ring_center_under(
                frame_center,
                frame_center,
                radius_km=radius_km,
                lon_deg=lon_deg,
                km_per_px=km_per_px,
                rad_per_px=rad_per_px,
                opening_deg_obs=opening,
                node_deg=0.0,
            )
        if not planet_covers_point(
            frame_center,
            candidate,
            frame_center_vu=frame_center,
            rad_per_px=rad_per_px,
            km_per_px=km_per_px,
            opening_deg_obs=opening,
            node_deg=0.0,
            margin_px=half_diagonal_px,
        ):
            center = candidate
            break
    if center is None:
        return None
    if with_body:
        scene['bodies'] = [
            _matched_body(
                scene, center_v=frame_center[0], center_u=frame_center[1], semi_px=semi_px
            )
        ]
        scene['sun'] = {
            'illumination_angle': float(illumination_deg),
            'phase_angle': float(min(max(phase_angle_deg, 0.0), 179.0)),
        }
        _set_normal_albedo(scene, normal_albedo)
    pin_ring_epoch(scene)
    add_saturn(scene, center, km_per_px=km_per_px, opening_deg_obs=opening, node_deg=0.0)
    scene['stars'] = _star_list(seed, 5, size_vu, vmag_bright=9.5, vmag_step=0.5)
    return scene, anchor.key.upper()


def _ring_scene_draw(
    rng: random.Random,
    image_id: str,
    instrument: str,
    exposure_sec: float,
    size_vu: tuple[int, int],
    *,
    seed: int,
    curved: bool,
    with_body: bool,
    diameter_px: float,
    phase_angle_deg: float,
    normal_albedo: float | None,
    illumination_deg: float,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """One draw of :func:`ring_scene`.

    The scale is drawn between the floor and the edge limit.  The production ring model reads
    the mean radial resolution of the frame in the projected view, which the class's opening
    foreshortens, so at a scale below the nominal limit it may draw an annulus.  A draw
    that gets an annulus tests the floor scale once.  An annulus at the floor leaves the frame
    infeasible at its class's opening.  Otherwise the scale is drawn again, below the failed
    one, up to :data:`_RING_SCALE_REDRAWS` times, and the floor scale is the last resort.

    Parameters:
        rng: The generator the draws come from.
        image_id: The matched real frame's image_id.
        instrument: Sim instrument name.
        exposure_sec: The real frame's exposure.
        size_vu: The real frame's (v, u) shape.
        seed: The frame's seed.
        curved: True for the shallow opening at the ansa.
        with_body: Whether a body sits at the frame center.
        diameter_px: The real body's predicted apparent diameter.
        phase_angle_deg: The real frame's phase angle.
        normal_albedo: The real body's normal albedo, or None.
        illumination_deg: The in-image direction the real body's light comes from.

    Returns:
        The scene whose anchor edge the production ring model emits, or None; and the first
        scene that keeps Saturn out of the frame and the rings clear of the body and whose
        anchor ringlet crosses the detector, or None when the first scale has no such
        placement.
    """
    base = _base_scene(f'realism_ring_{image_id}', instrument, exposure_sec, seed, size_vu)
    floor = ring_scale_floor_km_per_px(frame_rad_per_px(base))
    upper = edge_scale_limit_km_per_px()

    def at(km_per_px: float) -> tuple[dict[str, Any], str] | None:
        return _ring_scene_at(
            base,
            rng,
            km_per_px,
            seed=seed,
            size_vu=size_vu,
            curved=curved,
            with_body=with_body,
            diameter_px=diameter_px,
            phase_angle_deg=phase_angle_deg,
            normal_albedo=normal_albedo,
            illumination_deg=illumination_deg,
        )

    km_per_px = rng.uniform(floor, upper)
    first = at(km_per_px)
    if first is None:
        return None, None
    scene, key = first
    if anchor_edges_resolved(scene, key):
        return scene, scene
    # The geometric fallback is a frame whose anchor ringlet crosses the detector.  A scene
    # whose rings miss the detector is not one.
    geometric = scene if anchor_crosses_frame(scene, key) else None
    at_floor = at(floor)
    if at_floor is None or not anchor_edges_resolved(*at_floor):
        return None, geometric
    for _ in range(_RING_SCALE_REDRAWS):
        upper = km_per_px
        km_per_px = rng.uniform(floor, upper)
        drawn = at(km_per_px)
        if drawn is not None and anchor_edges_resolved(*drawn):
            return drawn[0], geometric
    return at_floor[0], geometric


# The modes of the archive's processing carried by a Voyager GEOMED frame.
_ARCHIVE_PROCESSING_MODES: dict[str, dict[str, float]] = {
    'despike': {'probability': 1.0},
}


def matched_scene(
    image_id: str,
    scene_class: str,
    instrument: str,
    exposure_sec: float,
    *,
    size_vu: tuple[int, int],
    diameter_px: float = 150.0,
    phase_angle_deg: float = 45.0,
    normal_albedo: float | None = None,
    illumination_deg: float = 0.0,
    body_center_vu: tuple[float, float] | None = None,
    body_name: str | None = None,
    filter_name: str | None = None,
    gain_state: int | None = None,
    quantization: str | None = None,
    sun_distance_au: float | None = None,
    bias_dn: float | None = None,
    calibrated_sky_dn: float | None = None,
    stars: list[dict[str, Any]] | None = None,
    sky_counts: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The matched sim scene for one real cohort frame.

    Parameters:
        image_id: The real frame's image_id.
        scene_class: The sidecar's primary scene tag.
        instrument: Sim instrument name matching the cohort's signal chain
            and units (e.g. ``coiss_calib_nac`` for the CALIB cohort).
        exposure_sec: The real frame's exposure (seconds).
        size_vu: The real frame's (v, u) shape; the matched frame renders
            at the same size so floor and coverage statistics compare the
            same scene geometry.
        diameter_px: Real body's apparent diameter for the limb classes
            and ring_plus_body (from the navigator's model metadata; the
            default covers frames where no body model could be built).
        phase_angle_deg: The real body's phase angle for the limb classes and
            ring_plus_body, in degrees.
        normal_albedo: The real body's normal albedo for the limb classes and
            ring_plus_body, measured from its disc's I/F
            (:func:`~util.sim_realism.albedo.disc_normal_albedo`).  None
            leaves the body white.
        illumination_deg: The in-image direction the real body's light comes from, for
            the limb classes and ring_plus_body, in degrees (0 from the top of the image,
            90 from the right).
        body_center_vu: The real body's center in the image for the limb classes, as a
            pixel-corner position; None centers the body in the frame.
        body_name: The real body's name.  A body with a published limb fit
            (:func:`~spindoctor.sim.scene.fields.default_limb_roughness_rms`) gives the
            matched body that roughness; None, or another body, leaves the limb sharp.
        filter_name: The real frame's filter combination.  It sets the sim's
            DN-to-I/F scale and dims every star by the filter's throughput.  None
            keeps the camera's nominal scale and the clear filter.
        gain_state: The real frame's gain state; None keeps the camera's
            default state.
        quantization: The real frame's downlink quantization sub-mode
            (``'sqrt_lut'`` for a frame downlinked through a companding table);
            None keeps the camera's default.
        sun_distance_au: The real frame's distance from the Sun in AU, used by a camera
            whose surface scale follows the Sun distance; None keeps the
            camera's default distance.
        bias_dn: The real frame's bias in raw DN; None keeps the camera's bias.
        calibrated_sky_dn: The real frame's far-sky level in raw DN, which the matched
            scene states as its calibrated sky level; None leaves the level to the
            camera's draw.
        stars: The real frame's catalog stars as scene star entries, held by a star
            class's scene (see :func:`star_field_scene`).  The other classes
            don't read it.
        sky_counts: The real frame's twin's ``sky_counts`` block, held by a star
            class's scene (see :func:`star_field_scene`).  The other classes don't read it.

    Returns:
        A validated scene mapping.

    Raises:
        ValueError: If ``scene_class`` is a star class and ``stars`` is None.
    """
    if scene_class in STAR_CLASSES:
        if stars is None:
            raise ValueError(
                f"the {scene_class!r} scene of {image_id!r} needs its real frame's "
                'catalog star list'
            )
        scene = star_field_scene(
            image_id, instrument, exposure_sec, size_vu, stars=stars, sky_counts=sky_counts
        )
    elif scene_class in _LIMB_CLASSES:
        scene = limb_scene(
            image_id,
            instrument,
            exposure_sec,
            size_vu,
            diameter_px=diameter_px,
            phase_angle_deg=phase_angle_deg,
            normal_albedo=normal_albedo,
            illumination_deg=illumination_deg,
            center_vu=body_center_vu,
        )
    elif scene_class in RING_CLASSES:
        scene = ring_scene(
            image_id,
            instrument,
            exposure_sec,
            size_vu,
            curved=scene_class != 'ring_only_flat',
            with_body=scene_class == 'ring_plus_body',
            diameter_px=diameter_px,
            phase_angle_deg=phase_angle_deg,
            normal_albedo=normal_albedo,
            illumination_deg=illumination_deg,
        )
    else:
        scene = sky_scene(image_id, instrument, exposure_sec, size_vu)
    roughness = default_limb_roughness_rms(body_name)
    # A ring-only frame holds only Saturn, whose limb is not roughened.
    ring_only = scene_class in RING_CLASSES and scene_class != 'ring_plus_body'
    if roughness > 0.0 and scene['bodies'] and not ring_only:
        scene['bodies'][0]['limb_roughness_rms'] = roughness
    if filter_name is not None:
        scene.setdefault('detector', {})['filter'] = filter_name
    if gain_state is not None:
        scene.setdefault('detector', {})['gain_state'] = gain_state
    if quantization is not None:
        scene.setdefault('detector', {})['quantization'] = quantization
    if sun_distance_au is not None:
        scene.setdefault('sun', {})['distance_au'] = sun_distance_au
    if bias_dn is not None:
        scene.setdefault('detector', {})['bias_dn'] = bias_dn
    if calibrated_sky_dn is not None:
        scene.setdefault('detector', {})['calibrated_sky_dn'] = calibrated_sky_dn
    if instrument.startswith('vgiss_'):
        # Every Voyager frame of the cohort is a GEOMED product, despiked and resampled by the
        # archive.
        scene['artifacts'].update(copy.deepcopy(_ARCHIVE_PROCESSING_MODES))
    validate_sim_params(scene)
    return scene
