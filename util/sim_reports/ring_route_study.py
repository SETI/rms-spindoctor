"""Measure where the ring edge route belongs, on simulated Saturn ring frames (#1693).

The production ring model sends a frame to ``RingEdgeNav`` (ring edges) when the mean
radial resolution of the extended frame is finer than the Saturn ``kmpp_threshold``, and to
``RingAnnulusNav`` (one annulus) otherwise.  This program navigates one grid of simulated
frames three ways with the full orchestrator: with the production routing, with the edge
route forced (a threshold above every frame), and with the annulus route forced (a
threshold below every frame).  The threshold goes in through a configuration override, so
no navigator code or packaged value changes.

The grid is image scale by ring opening by look point by draw.  Every frame is a 512 px
NAC frame of Saturn's catalog rings around Saturn at its catalog radii.  The scene builder
reuses :mod:`util.ring_frame`.  The navigator is given every feature the real catalog has:
each two-edge ringlet and gap, and each one-sided edge, each on its full catalog orbit.
Each draws a brightness step where the navigator predicts it.  The four ring sheets draw the
rest of the rings' brightness, and the catalog defines none of them as a feature of its own,
so a sheet is not itself navigable; where a sheet boundary coincides with a catalog edge,
the boundary follows that edge's orbit and the edge is navigable.  The look point is the
ring-plane point under the frame center: an ansa, or a point 45 deg of ring longitude from
it, at one ring radius.  The draws are the 24 of
:data:`tests.integration.sim_sweep.SWEEP_DRAWS`.  Each frame carries its own planted offset
of a few pixels.

Each frame gives one record per route, appended to a JSON Lines file as it finishes, so a
stopped run loses only the frames in flight and the next run skips the frames done.  The
records hold the mean radial resolution as the ring model computed it, the route taken,
the status, the fused error and its reported sigma, and each ring technique's own error.  A
ring technique's entry is present when the technique ran, and its offset and ``spurious``
flag say whether it answered.  The mean radial resolution is None when the model measured
none.

A forced route changes only which route the ring model's system-level test picks.  The model
also emits an annulus for a curved edge whose radial extent is at most ``max_radial_px``
(5 px for Saturn) on the edge route, as production does, so a frame on the edge route can
run the annulus technique.  The annulus route emits every edge as part of the annulus, so a
frame on it never runs the edge technique.  The tables count those frames.
:mod:`util.sim_reports.ring_route_tables` turns the records into the per-route, per-band tables.

Invoked as ``python -m util.sim_reports.ring_route_study``.  The study is a characterization:
it changes no navigator code or setting.  Its result describes the catalog rings the frames
hold, which :func:`features_in_frame` lists for each look point.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
import traceback
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

from spindoctor.schema import Layer

SCALES_KM_PER_PX: tuple[float, ...] = (
    2.0,
    3.0,
    5.0,
    8.0,
    12.0,
    18.0,
    25.0,
    35.0,
    50.0,
    75.0,
    100.0,
    150.0,
    250.0,
    400.0,
    600.0,
    1000.0,
)
"""The image scales of the grid, in km per pixel at the planet."""

OPENINGS_DEG: tuple[float, ...] = (5.0, 12.0, 25.0, 45.0, 70.0)
"""The ring openings of the grid, in degrees."""

LOOK_LONGITUDE_DEG: dict[str, float] = {'ansa': 0.0, 'off_ansa': 45.0}
"""The ring-plane longitude under the frame center for each look point."""

LOOK_RADIUS_KM = 120000.0
"""The ring radius under the frame center: the Cassini Division, which the catalog fills
with gaps and ringlets."""

FRAME_SIZE = 512
"""The frame's width and height, in pixels."""

ROUTES: dict[str, float | None] = {'production': None, 'edge': 1.0e6, 'annulus': 1.0e-6}
"""The routes, each with the Saturn ``kmpp_threshold`` it sets, or None for the packaged one."""


OBSERVED_RELATIVE_VARIANCE = 1.0e-9
"""A covariance axis observes the offset when its variance exceeds this fraction of the
larger one's."""


RING_TECHNIQUES: tuple[str, ...] = ('RingEdgeNav', 'RingAnnulusNav')
"""The two ring techniques."""

# The optical depth of the catalog features, by ring region: C ring, B ring, Cassini
# Division, and A ring, as radius ranges in km.  The catalog leaves a feature's optical
# depth to the scene author.
_REGION_TAU: tuple[tuple[float, float], ...] = (
    (92000.0, 0.15),
    (117507.0, 1.5),
    (122050.0, 0.1),
    (math.inf, 0.6),
)

SHEETS_KM: dict[str, tuple[float, float]] = {
    'C_RING': (74615.0, 92000.0),
    'B_RING': (92000.0, 117569.41),
    'CASSINI_DIVISION': (117569.41, 122050.07651),
    'A_RING': (122050.07651, 136770.09),
}
"""The four ring sheets, each as its nominal inner and outer radius, in km.

The ring catalog does not carry a sheet as a two-edge feature, so a sheet renders with its
optical depth and is not itself navigable: the navigator is given only what the catalog
holds.  The catalog edges that bound a sheet are navigable.  A
nominal radius that lies within :data:`EDGE_MATCH_KM` of a catalog edge marks that edge's
place, and the sheet's boundary then follows the edge's full catalog orbit (see
:func:`boundary_orbit`).  Three boundaries do: the B ring's outer boundary and the Cassini
Division's inner one are the inner edge of the catalog's Huygens gap, the Cassini Division's
outer boundary and the A ring's inner one are the catalog's A ring inner edge, and the A ring's
outer boundary is the outer edge of the catalog's A ring outer-edge ringlet (the Keeler
feature).  The other boundaries match no catalog edge and stay circles at their nominal
radii.  The C ring's inner boundary lies 0.26 km from a one-sided catalog edge whose material
is inward; the C ring's material is outward, so that edge is not its boundary and the
boundary stays a circle."""

EDGE_MATCH_KM = 1.0
"""A catalog edge coincides with a sheet boundary when it lies within this many km of the
boundary's nominal radius.  A one-sided edge must also have its material on the sheet's
side."""

RINGLET_TAU = 0.5
"""The optical depth of a catalog ringlet, and of the material a one-sided catalog edge draws
where no sheet lies on its material side."""

EDGE_STEP_KM = 50.0
"""The radial width of the band in which a one-sided catalog edge's step recovers.

The catalog has no second edge for a one-sided edge, so its step is sharp at the edge and
fades linearly across this band, which draws no edge the catalog lacks.  The width is
narrower than the room beside every one-sided catalog edge on the side its step is drawn
(93 km at the least, outward of the C ring's FEATURE_28_OER to the Bond gap), so no step
reaches another feature."""

GAP_PAIR_KM = 100.0
"""A one-sided catalog edge and a catalog ringlet edge that face each other across an empty
side within this many km bound a gap.

An edge with material inward pairs with a ringlet inner edge outward of it, and an edge with
material outward with a ringlet outer edge inward of it.  The catalog holds one such pair: the
Keeler gap, 37 km from its inner edge (KEELER_GAP) to the inner edge of the A ring's outer-edge
ringlet.  The next closest facing ringlet edge of any one-sided edge is 166 km away."""

_EXPOSURE_SEC = 0.26
_BASE_SEED = 7
_OFFSET_SPAN_PX = 3.0
_CATALOG_RADII_KM = (74000.0, 140500.0)


def region_tau(radius_km: float) -> float:
    """Return the optical depth a catalog feature takes at a ring radius.

    Parameters:
        radius_km: The feature's semimajor axis, in km.

    Returns:
        The optical depth of the ring region that holds the radius.
    """
    for upper_km, tau in _REGION_TAU:
        if radius_km < upper_km:
            return tau
    return _REGION_TAU[-1][1]


def marks_sheet_boundary(edge: Mapping[str, Any]) -> bool:
    """Tell whether a one-sided catalog edge lies on a sheet boundary with material on its side.

    Parameters:
        edge: A one-sided catalog edge feature, with ``side`` and ``orbit``.

    Returns:
        True when a sheet's inner radius (material outward) or outer radius (material
        inward) matches the edge's semimajor axis and side.  The sheet's boundary then
        takes the edge's whole orbit, and the edge stays in the scene as the navigable
        feature that marks it.
    """
    radius = float(edge['orbit']['a_km'])
    for inner_km, outer_km in SHEETS_KM.values():
        if edge['side'] == 'out' and abs(radius - inner_km) < EDGE_MATCH_KM:
            return True
        if edge['side'] == 'in' and abs(radius - outer_km) < EDGE_MATCH_KM:
            return True
    return False


def boundary_orbit(radius_km: float, catalog: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Return the orbit that draws a sheet boundary.

    A boundary that coincides with a catalog edge takes that edge's full orbit: its semimajor
    axis, eccentric amplitude, pericenter, and each radial and inclination mode, so the
    brightness step sits where the navigator predicts the edge at every longitude.  An edge
    belongs to a two-edge feature (a gap's or ringlet's inner or outer edge) or stands alone;
    a standing edge counts when :func:`marks_sheet_boundary` accepts it.  A boundary that
    coincides with no catalog edge is a circle.

    Parameters:
        radius_km: The boundary's nominal radius, in km.
        catalog: The catalog features as scene mappings, in km.

    Returns:
        A copy of the matching edge's orbit mapping, or ``{'a_km': radius_km}``.
    """
    for feature in catalog:
        if feature['kind'] == 'edge':
            blocks = [feature['orbit']] if marks_sheet_boundary(feature) else []
        else:
            blocks = [feature['orbit'], feature['outer_orbit']]
        for block in blocks:
            if abs(float(block['a_km']) - radius_km) < EDGE_MATCH_KM:
                return copy.deepcopy(dict(block))
    return {'a_km': radius_km}


def _in_sheet(radius_km: float) -> bool:
    """Tell whether a ring radius lies inside one of the four sheets.

    Parameters:
        radius_km: The radius, in km.

    Returns:
        True when the radius lies between a sheet's nominal inner and outer radius.
    """
    return any(inner < radius_km < outer for inner, outer in SHEETS_KM.values())


def _moved(orbit: Mapping[str, Any], delta_km: float) -> dict[str, Any]:
    """Return a copy of an orbit with its semimajor axis moved by ``delta_km``."""
    moved = copy.deepcopy(dict(orbit))
    moved['a_km'] = float(moved['a_km']) + delta_km
    return moved


def edge_step(edge: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return the features that draw a one-sided catalog edge's brightness step.

    The step is sharp on the edge's full catalog orbit and fades across
    :data:`EDGE_STEP_KM`.  Where a sheet lies on the edge's material side, the step empties
    the sheet at the edge, on its empty side, and the sheet recovers linearly across the band:
    a gap over the band and a ramp over the same band that rises from zero at the edge to
    the sheet's optical depth.  The gap's far end and the ramp's far end cancel, so the band
    draws one sharp boundary, at the edge.  A step that added material would not show inside
    the A and B rings, whose brightness has leveled off at their optical depths.  Where no
    sheet lies on the material side, a ramp draws :data:`RINGLET_TAU` of material there, sharp
    at the edge and fading away from it.  An outward ramp drops to zero at its orbit widened
    by its width, which adds the width to the semimajor axis and keeps every other element.
    None of these features is navigable; the edge is.

    Parameters:
        edge: A one-sided catalog edge feature, with ``name``, ``side``, and ``orbit``.

    Returns:
        The feature mappings, in km.
    """
    name, orbit, width = edge['name'], edge['orbit'], EDGE_STEP_KM
    radius = float(orbit['a_km'])
    inward = edge['side'] == 'in'
    if not _in_sheet(radius - width / 2.0 if inward else radius + width / 2.0):
        return [
            {
                'name': f'{name}_STEP',
                'kind': 'ramp',
                'tau': RINGLET_TAU,
                'side': 'out' if inward else 'in',
                'width_km': width,
                'navigable': False,
                'orbit': _moved(orbit, -width) if inward else copy.deepcopy(dict(orbit)),
            }
        ]
    tau = region_tau(radius)
    inner = copy.deepcopy(dict(orbit)) if inward else _moved(orbit, -width)
    return [
        {
            'name': f'{name}_STEP_GAP',
            'kind': 'gap',
            'tau': tau,
            'navigable': False,
            'orbit': inner,
            'outer_orbit': _moved(inner, width),
        },
        {
            'name': f'{name}_STEP_RAMP',
            'kind': 'ramp',
            'tau': tau,
            'side': 'out' if inward else 'in',
            'width_km': width,
            'navigable': False,
            'orbit': copy.deepcopy(inner),
        },
    ]


def edge_gap(
    edge: Mapping[str, Any], catalog: Iterable[Mapping[str, Any]]
) -> dict[str, Any] | None:
    """Return the gap a one-sided catalog edge bounds with a facing catalog ringlet edge.

    Parameters:
        edge: A one-sided catalog edge feature, with ``name``, ``side``, and ``orbit``.
        catalog: The catalog features as scene mappings, in km.

    Returns:
        A gap from one edge's orbit to the other's, which empties the ring region it cuts,
        when the two face each other within :data:`GAP_PAIR_KM`; else None.  The gap is not
        navigable; the edge and the ringlet are.
    """
    radius = float(edge['orbit']['a_km'])
    for feature in catalog:
        if feature['kind'] != 'ringlet':
            continue
        if edge['side'] == 'in':
            facing = feature['orbit']
            inner, outer = edge['orbit'], facing
        else:
            facing = feature['outer_orbit']
            inner, outer = facing, edge['orbit']
        if 0.0 < float(outer['a_km']) - float(inner['a_km']) <= GAP_PAIR_KM:
            return {
                'name': f'{edge["name"]}_SPAN',
                'kind': 'gap',
                'tau': region_tau(radius),
                'navigable': False,
                'orbit': copy.deepcopy(dict(inner)),
                'outer_orbit': copy.deepcopy(dict(outer)),
            }
    return None


def ring_features(epoch_et: float) -> list[dict[str, Any]]:
    """Return the scene's ring features: the four ring sheets and every catalog feature.

    The navigator is given what the real catalog holds: every two-edge ringlet and gap and
    every one-sided edge is navigable.  The sheet bands (C ring, B ring, Cassini Division,
    A ring) are not features of the catalog, so they are not navigable; each renders with its
    optical depth so the frame keeps its brightness structure.

    Each sheet is a band whose inner and outer edges are orbits.  An edge that coincides with
    a catalog edge takes that edge's full orbit (see :func:`boundary_orbit`), so the sheet's
    step and the edge the navigator predicts are the same curve.  The other edges are circles.

    Every one-sided catalog edge is navigable and has an optical depth of 0, so it draws no
    material itself.  One that marks a sheet boundary (see :func:`marks_sheet_boundary`) takes
    the sheet's step.  One that faces a ringlet edge across a narrow empty side takes the gap
    between them (:func:`edge_gap`), and any other takes a step that fades away from it
    (:func:`edge_step`).
    A ringlet takes :data:`RINGLET_TAU`.  A gap takes the optical depth of the ring
    region it cuts, so it empties it.

    Parameters:
        epoch_et: The catalog epoch, in TDB seconds.

    Returns:
        The feature mappings, in km.
    """
    from spindoctor.sim.scene.ring_catalog import catalog_ring_features

    found = catalog_ring_features(
        'SATURN',
        time=epoch_et,
        ringlet_tau=RINGLET_TAU,
        gap_tau=1.0,
        edge_tau=1.0,
        navigable=True,
        radii_km=_CATALOG_RADII_KM,
    )
    features: list[dict[str, Any]] = []
    for name, (inner_km, outer_km) in SHEETS_KM.items():
        features.append(
            {
                'name': name,
                'kind': 'ringlet',
                'tau': region_tau(inner_km),
                'navigable': False,
                'orbit': boundary_orbit(inner_km, found.features),
                'outer_orbit': boundary_orbit(outer_km, found.features),
            }
        )
    for feature in found.features:
        feature = dict(feature)
        if feature['kind'] == 'edge':
            if not marks_sheet_boundary(feature):
                gap = edge_gap(feature, found.features)
                features.extend([gap] if gap is not None else edge_step(feature))
            # The sheet, gap, or step draws the brightness change, so the edge carries no
            # material and only tells the navigator where it is.
            feature['tau'] = 0.0
            features.append(feature)
            continue
        if feature['kind'] == 'gap':
            feature['tau'] = region_tau(float(feature['orbit']['a_km']))
        features.append(feature)
    return features


def frame_key(scale: float, opening: float, look: str, draw_index: int) -> str:
    """Return the key that names a frame.

    Parameters:
        scale: The image scale, in km per pixel.
        opening: The ring opening, in degrees.
        look: The look point, a key of :data:`LOOK_LONGITUDE_DEG`.
        draw_index: The index of the draw in ``SWEEP_DRAWS``.

    Returns:
        The key.
    """
    return f'{scale:g}|{opening:g}|{look}|{draw_index}'


def planted_offset(key: str) -> tuple[float, float]:
    """Draw the planted offset of a frame from its key.

    Parameters:
        key: The frame's key.

    Returns:
        The planted ``(v, u)`` offset, each axis uniform within a few pixels.
    """
    rng = random.Random(key)
    return (
        rng.uniform(-_OFFSET_SPAN_PX, _OFFSET_SPAN_PX),
        rng.uniform(-_OFFSET_SPAN_PX, _OFFSET_SPAN_PX),
    )


def build_scene(
    scale: float,
    opening: float,
    look: str,
    draw_key: str,
    draw_seed: int | None,
    *,
    key: str,
) -> dict[str, Any]:
    """Build the simulated frame of one grid point.

    The frame is a 512 px NAC frame whose center looks at the ring-plane point of radius
    :data:`LOOK_RADIUS_KM` and the look point's longitude.  The ring features are the catalog's
    features within the main rings, at their catalog orbits, each at the optical depth of its
    ring region.  Saturn is the ring system's planet, from the body-shape table.

    Parameters:
        scale: The image scale at the planet, in km per pixel.
        opening: The ring opening, in degrees.
        look: The look point, a key of :data:`LOOK_LONGITUDE_DEG`.
        draw_key: ``'committed'``, ``'random_seed'``, or ``'noise_seed'``.
        draw_seed: The draw's seed, or None for the committed draw.
        key: The frame's key, which seeds the planted offset.

    Returns:
        The scene mapping.
    """
    from util.ring_frame import (
        add_saturn,
        frame_rad_per_px,
        pin_ring_epoch,
        ring_center_under,
        ring_epoch,
    )

    scene: dict[str, Any] = {
        'instrument': 'coiss_nac',
        'size_v': FRAME_SIZE,
        'size_u': FRAME_SIZE,
        'random_seed': _BASE_SEED,
        'exposure_sec': _EXPOSURE_SEC,
        'detector': {'filter': 'CL1+CL2'},
        'bodies': [],
        'sun': {'illumination_angle': 0.0, 'phase_angle': 0.0},
        'artifacts': {'instrument_defaults': ['noise']},
    }
    if draw_seed is not None:
        scene[draw_key] = draw_seed
    scene['offset_v'], scene['offset_u'] = planted_offset(key)
    scene['offset_rotation_deg'] = 0.0
    half = FRAME_SIZE / 2.0
    rad_per_px = frame_rad_per_px(scene)
    center = ring_center_under(
        (half, half),
        (half, half),
        radius_km=LOOK_RADIUS_KM,
        lon_deg=LOOK_LONGITUDE_DEG[look],
        km_per_px=scale,
        rad_per_px=rad_per_px,
        opening_deg_obs=opening,
        node_deg=0.0,
    )
    scene['ring_system'] = {
        'geometry': {'opening_deg_obs': opening, 'node_deg': 0.0},
        'features': ring_features(ring_epoch()),
    }
    pin_ring_epoch(scene)
    add_saturn(scene, center, km_per_px=scale, opening_deg_obs=opening, node_deg=0.0)
    return scene


def route_override(route: str) -> dict[str, Any] | None:
    """Return the configuration override that sets a route's threshold.

    Parameters:
        route: A key of :data:`ROUTES`.

    Returns:
        The override mapping, or None for the production routing.
    """
    threshold = ROUTES[route]
    if threshold is None:
        return None
    return {
        'navigation': {
            'feature_emission': {
                'ring_annulus': {'planets': {'SATURN': {'kmpp_threshold': threshold}}}
            }
        }
    }


def route_config(route: str) -> Any:
    """Load the configuration of a route.

    Loading a configuration assigns each technique class its settings, so a worker calls
    this before it navigates a route.

    Parameters:
        route: A key of :data:`ROUTES`.

    Returns:
        The loaded configuration.
    """
    from spindoctor.config import Config

    override = route_override(route)
    layers = [] if override is None else [Layer(override, f'ring route study: {route}')]
    config = Config(overrides=layers)
    config.read_config()
    return config


def mahalanobis(
    offset: Sequence[float], covariance: Any, planted: tuple[float, float]
) -> float | None:
    """Return an offset's error in units of its reported covariance.

    The pseudo-inverse measures a rank-1 covariance along its one observable axis, as the
    simulator's truth checks do.

    Parameters:
        offset: The ``(dv, du)`` the technique reported.
        covariance: The 2-by-2 covariance it reported, in px squared.
        planted: The planted ``(v, u)`` offset.

    Returns:
        The distance ``sqrt(e^T C^+ e)``, or None when the covariance is missing.
    """
    from spindoctor.nav_orchestrator.ensemble_observability import mixed_scale_pinvh

    if covariance is None:
        return None
    error = np.array([offset[0] - planted[0], offset[1] - planted[1]])
    cov = np.asarray(covariance, dtype=np.float64)[:2, :2]
    value = float(error @ mixed_scale_pinvh(cov, rcond=1e-9) @ error)
    return math.sqrt(max(0.0, value))


def observable_error(
    offset: Sequence[float], covariance: Any, planted: tuple[float, float]
) -> tuple[float | None, int | None]:
    """Return an offset's error along the axes its covariance observes, and how many there are.

    A ring edge that is a straight line in the frame fixes the offset across the edge and
    gives no information along it.  Its covariance then has one axis of no variance, or of the
    sentinel variance of an unobservable axis, and the offset's component along that axis is
    arbitrary.  The error along the observed axes is the one a result can be held to.

    Parameters:
        offset: The ``(dv, du)`` the technique reported.
        covariance: The 2-by-2 covariance it reported, in px squared.
        planted: The planted ``(v, u)`` offset.

    Returns:
        The length of the error's projection onto the observed axes, and the number of
        observed axes, 0 to 2.  Both are None when the covariance is missing, and the length
        is None when no axis is observed.
    """
    from spindoctor.nav_orchestrator.ensemble_observability import UNOBSERVABLE_VARIANCE_FLOOR

    if covariance is None:
        return None, None
    cov = np.asarray(covariance, dtype=np.float64)[:2, :2]
    values, vectors = np.linalg.eigh(cov)
    finite = values < UNOBSERVABLE_VARIANCE_FLOOR
    if not bool(finite.any()):
        return None, 0
    top = float(np.max(values[finite]))
    observed = finite & (values > OBSERVED_RELATIVE_VARIANCE * top)
    if not bool(observed.any()):
        return None, 0
    error = np.array([offset[0] - planted[0], offset[1] - planted[1]])
    along = vectors[:, observed].T @ error
    return float(np.linalg.norm(along)), int(observed.sum())


def _error_px(offset: Sequence[float] | None, planted: tuple[float, float]) -> float | None:
    """Return the distance of an offset from the planted one, or None without an offset."""
    if offset is None:
        return None
    return math.hypot(offset[0] - planted[0], offset[1] - planted[1])


def _sigma_trace_px(covariance: Any) -> float | None:
    """Return the root of the trace of a 2-by-2 covariance, or None without one."""
    if covariance is None:
        return None
    cov = np.asarray(covariance, dtype=np.float64)[:2, :2]
    return float(math.sqrt(max(0.0, float(np.trace(cov)))))


def result_record(
    result: Any, planted: tuple[float, float], *, model_names: Sequence[str]
) -> dict[str, Any]:
    """Summarize a navigation result against the planted offset.

    Parameters:
        result: The orchestrator's ``NavResult``.
        planted: The planted ``(v, u)`` offset.
        model_names: The names of the models the orchestrator was given.

    Returns:
        The fields of one frame's record that come from the result.
    """
    fused = None if result.offset_px is None else list(result.offset_px)
    record: dict[str, Any] = {
        'status': str(result.status),
        'status_reason': str(result.status_reason),
        'confidence_rank': str(result.confidence_rank),
        'confidence': float(result.confidence),
        'fused_error_px': _error_px(fused, planted),
        'fused_sigma_px': (
            None if result.covariance_px2 is None else _sigma_trace_px(result.covariance_px2)
        ),
        'fused_error_obs_px': None,
        'fused_rank': None,
        'fused_error_sigmas': (
            None
            if fused is None or result.covariance_px2 is None
            else mahalanobis(fused, result.covariance_px2, planted)
        ),
        'planet_body_model': any(name.startswith('body') for name in model_names),
        'emitted': {},
        'gated': {},
    }
    if fused is not None and result.covariance_px2 is not None:
        obs_error, rank = observable_error(fused, result.covariance_px2, planted)
        record['fused_error_obs_px'] = obs_error
        record['fused_rank'] = rank
    for summary in result.feature_inventory:
        if str(summary.source_model).startswith('rings'):
            name = str(summary.feature_type.name)
            record['emitted'][name] = record['emitted'].get(name, 0) + 1
            if summary.gated:
                record['gated'][name] = record['gated'].get(name, 0) + 1
    for technique in RING_TECHNIQUES:
        entry = None
        for item in result.per_technique:
            if str(item.technique_name) == technique:
                entry = item
        if entry is None:
            record[technique] = None
            continue
        offset = list(entry.offset_px)
        obs_error, rank = observable_error(offset, entry.covariance_px2, planted)
        record[technique] = {
            'error_px': _error_px(offset, planted),
            'error_obs_px': obs_error,
            'rank': rank,
            'sigma_px': _sigma_trace_px(entry.covariance_px2),
            'error_sigmas': mahalanobis(offset, entry.covariance_px2, planted),
            'spurious': bool(entry.spurious),
            'confidence': float(entry.confidence),
        }
    return record


def result_failure(result: Any) -> str | None:
    """Describe a result that the orchestrator failed for a component's exception.

    The orchestrator turns a model's or a technique's exception into a failed result rather
    than raising it, so the study records such a result as an error, as it records an
    exception that is raised.

    Parameters:
        result: The orchestrator's ``NavResult``.

    Returns:
        The component and exception class of an internal error, the reason of a contract
        violation, or None when the result is not one of those.
    """
    from spindoctor.support.status_reason import NavStatusReason

    if result.status_reason is NavStatusReason.INTERNAL_ERROR:
        detail = result.internal_error
        return f'{result.status_reason}: {detail.component}: {detail.exception_type}'
    if result.status_reason is NavStatusReason.CONTRACT_VIOLATION:
        return str(result.status_reason)
    return None


def usable_resolution(value: float | None) -> float | None:
    """Return a ring model's mean radial resolution when it measured one.

    The model starts its resolution at 0.0 and keeps it there when it returns before it
    measures, so a zero, a negative value, or a value that is not finite means no
    resolution.

    Parameters:
        value: The model's ``_km_per_pixel_radial``, or None.

    Returns:
        The resolution in km per pixel, or None unless it is positive and finite.
    """
    if value is None:
        return None
    resolution = float(value)
    return resolution if math.isfinite(resolution) and resolution > 0.0 else None


def run_frame(task: tuple[float, float, str, int, tuple[str, ...]]) -> list[dict[str, Any]]:
    """Navigate one frame by each route asked for.

    Parameters:
        task: The frame's scale, opening, look point, and draw index, and the routes to run.

    Returns:
        One record per route.  A route whose navigation raised carries ``error`` and
        none of the result's fields.
    """
    from pdslogger import NullLogger
    from tests.integration.sim_sweep import SWEEP_DRAWS

    from spindoctor.config.log_scope import image_scope
    from spindoctor.nav_model.nav_model import build_models_for_obs
    from spindoctor.nav_orchestrator.orchestrator import NavOrchestrator
    from spindoctor.obs.obs_inst_sim import ObsSim

    scale, opening, look, draw_index, routes = task
    key = frame_key(scale, opening, look, draw_index)
    draw = SWEEP_DRAWS[draw_index]
    scene = build_scene(scale, opening, look, draw.key, draw.seed, key=key)
    planted = (float(scene['offset_v']), float(scene['offset_u']))
    records = []
    for route in routes:
        record: dict[str, Any] = {
            'key': key,
            'scale': scale,
            'opening': opening,
            'look': look,
            'draw': draw_index,
            'route_forced': route,
            'planted': list(planted),
        }
        started = time.time()
        try:
            config = route_config(route)
            with image_scope(NullLogger()):
                obs = ObsSim.from_file('/tmp/ring_route.json', sim_params=scene, config=config)
                models = build_models_for_obs(obs)
                orchestrator = NavOrchestrator(
                    models, config=obs.config, only_models='*', only_techniques='*'
                )
                result = orchestrator.navigate(obs)
            resolution = None
            for model in models:
                if str(model.name).startswith('rings'):
                    resolution = usable_resolution(getattr(model, '_km_per_pixel_radial', None))
            record['mean_resolution_km_px'] = resolution
            failure = result_failure(result)
            if failure is not None:
                record['error'] = failure
            else:
                record.update(result_record(result, planted, model_names=[m.name for m in models]))
        except Exception as exc:  # one frame's failure must not stop the grid
            record['error'] = f'{type(exc).__name__}: {exc}'
            record['traceback'] = traceback.format_exc()
        record['seconds'] = time.time() - started
        records.append(record)
    return records


def grid(draws: Iterable[int]) -> list[tuple[float, float, str, int]]:
    """Return the frames of the grid for some draws, finest scale first.

    Parameters:
        draws: The indices of the draws in ``SWEEP_DRAWS``.

    Returns:
        The ``(scale, opening, look, draw_index)`` of each frame.
    """
    return [
        (scale, opening, look, draw)
        for draw in draws
        for scale in SCALES_KM_PER_PX
        for opening in OPENINGS_DEG
        for look in LOOK_LONGITUDE_DEG
    ]


def draws_for(scale: float, *, cut: bool) -> list[int]:
    """Return the draw indices run at a scale.

    Parameters:
        scale: The image scale, in km per pixel.
        cut: Whether the grid is the cut one: 8 draws everywhere and all 24 in the 10 to
            50 km per pixel band of scales.

    Returns:
        The draw indices.
    """
    if cut and not 10.0 <= scale <= 50.0:
        return list(range(8))
    return list(range(24))


def pending_work(
    frames: Iterable[tuple[float, float, str, int]],
    records: Iterable[Mapping[str, Any]],
    routes: Iterable[str],
) -> list[tuple[float, float, str, int, tuple[str, ...]]]:
    """Return each frame with the routes that a results file holds no record for.

    A frame with a record for every route asked for is left out, and a frame with some of
    them keeps only the rest, so a rerun with more routes does not repeat the old ones.

    Parameters:
        frames: The frames to run.
        records: The records read from a results file.
        routes: The routes asked for.

    Returns:
        The frames left to run, in order, each followed by the routes to run on it.
    """
    seen: dict[str, set[str]] = {}
    for record in records:
        seen.setdefault(str(record['key']), set()).add(str(record['route_forced']))
    wanted = tuple(dict.fromkeys(routes))
    work = []
    for frame in frames:
        missing = tuple(r for r in wanted if r not in seen.get(frame_key(*frame), set()))
        if missing:
            work.append((*frame, missing))
    return work


def read_records(path: Path) -> list[dict[str, Any]]:
    """Read a JSON Lines results file, or an empty list when it does not exist.

    Parameters:
        path: The file.

    Returns:
        The records.
    """
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def features_in_frame(scene: Mapping[str, Any]) -> list[str]:
    """List the navigable catalog ring features whose edges fall in a scene's frame.

    The test traces each feature's edges as circles at their catalog radii through the
    renderer's ring projection, on a coarse grid over the frame.

    Parameters:
        scene: A scene from :func:`build_scene`.

    Returns:
        The names of the features with an edge radius inside the radii the frame shows.
    """
    from util.ring_frame import _ring_view, _sample_ring

    geometry, size_v, size_u, km_per_px, view = _ring_view(dict(scene))
    radius, _, _ = _sample_ring(view, geometry, km_per_px, (0.0, size_v), (0.0, size_u))
    if radius.size == 0:
        return []
    low, high = float(radius.min()), float(radius.max())
    names = []
    for feature in scene['ring_system']['features']:
        if not feature.get('navigable', True):
            # A sheet and the helpers that draw a one-sided edge's step are not catalog features.
            continue
        radii = [feature['orbit']['a_km']]
        if 'outer_orbit' in feature:
            radii.append(feature['outer_orbit']['a_km'])
        elif 'width_km' in feature:
            radii.append(feature['orbit']['a_km'] + feature['width_km'])
        if any(low <= a <= high for a in radii):
            names.append(str(feature['name']))
    return names


def main(argv: list[str] | None = None) -> int:
    """Run the grid, appending records to the results file.

    Parameters:
        argv: The command line, or None for ``sys.argv``.

    Returns:
        The exit status.
    """
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--results', type=Path, required=True, help='JSON Lines results file')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--cut', action='store_true', help='8 draws, 24 in 10 to 50 km/px')
    parser.add_argument('--draws', type=int, nargs='*', help='run only these draw indices')
    parser.add_argument('--scales', type=float, nargs='*', help='run only these scales')
    parser.add_argument('--limit', type=int, help='stop after this many frames')
    parser.add_argument(
        '--routes',
        nargs='*',
        default=['edge', 'annulus'],
        choices=list(ROUTES),
        help='the routes to navigate (the production route repeats one of the forced ones)',
    )
    args = parser.parse_args(argv)
    from tests.integration.sim_sweep import SWEEP_DRAWS

    bad_draws = [d for d in args.draws or () if not 0 <= d < len(SWEEP_DRAWS)]
    if bad_draws:
        parser.error(
            f'--draws {bad_draws} is not a draw index; the indices run from 0 to '
            f'{len(SWEEP_DRAWS) - 1}'
        )
    outside = [scale for scale in args.scales or () if scale not in SCALES_KM_PER_PX]
    if outside:
        parser.error(
            f'--scales {outside} is not on the grid; the scales are '
            + ', '.join(f'{scale:g}' for scale in SCALES_KM_PER_PX)
        )

    frames: list[tuple[float, float, str, int]] = []
    for scale in args.scales or SCALES_KM_PER_PX:
        scale_draws = args.draws if args.draws is not None else draws_for(scale, cut=args.cut)
        frames.extend(f for f in grid(scale_draws) if f[0] == scale)
    frames.sort(key=lambda f: (f[3], f[0], f[1], f[2]))
    todo = pending_work(frames, read_records(args.results), args.routes)
    if args.limit is not None:
        todo = todo[: args.limit]
    print(f'{len(frames)} frames in the grid, {len(todo)} to run', flush=True)
    args.results.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_frame, task) for task in todo]
        for future in as_completed(futures):
            records = future.result()
            with args.results.open('a') as out:
                for record in records:
                    out.write(json.dumps(record) + '\n')
            done += 1
            if done % 10 == 0:
                rate = (time.time() - started) / done
                print(f'{done}/{len(todo)} frames, {rate:.1f} s per frame', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
