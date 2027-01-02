"""Measure how the ring techniques choose among competing edges on the dense ring scenes (#377).

The ``dense_rings`` scenes draw Saturn's rings at real scale, with the cataloged edges known
to the navigator and the structure unknown to it drawn beside them.  This program
navigates those scenes with the full orchestrator and records each ring technique's answer,
so the tables can say how often an answer puts the navigator's edges on the right edges in
the image and how its error is distributed.  It leaves the navigator's code and settings as
they are.

The study has four parts, each a list of navigations of a committed scene with a change:

- ``draws``: every ``dense_rings`` scene on each of the 24 draws of
  :data:`tests.integration.sim_sweep.SWEEP_DRAWS`.
- ``starts``: every ring-navigated scene on its committed draw, with the planted offset set
  to each point of :data:`START_OFFSETS_PX`, so the coarse search starts from offsets across
  the camera's search window.
- ``widths``: a narrow navigable gap and a narrow navigable ringlet drawn at each width of
  :data:`WIDTH_STUDIES`, on four draws each.  The navigator is given the width drawn.
- ``catalog``: the navigator's catalog differs from the drawn rings.  Every scene with more
  than one navigable feature, other than those of :data:`CATALOG_MISMATCH_SCENES`, is
  navigated with one navigable feature at a time drawn but left out of the catalog.  The
  Keeler gap beside the measured profile is navigated with the catalog widths of
  :data:`CATALOG_WIDTHS`, on four draws each, while the profile draws the gap at its
  measured width.

Each navigation gives one record, appended to a JSON Lines file as it finishes, so a stopped
run loses only the navigations in flight and the next run skips the ones done.  A record
holds the planted offset and the answer of the fused result and of every technique that
ran, with its covariance, confidence, and ``spurious`` flag.

The tables (``--tables``) read the records.  The navigator's ring model leaves out a
navigable feature too narrow to resolve, so the tables first build each scene's frame and
ring model to find the edges kept by the navigator (:func:`navigator_edges`).  For each
answer, :func:`edge_landings` traces each kept edge where the navigator predicts it, moves
it by the answer's error, and finds the drawn edge nearest to where it lands.  An answer
chooses the right edges when every kept edge in the frame lands nearest its own drawn
edge.  The error is then split into its radial part, the distance in km between the
landed edge and its drawn edge, and the rest, which lies along the edges.

Invoked as ``python -m util.sim_reports.dense_ring_study --parts ...`` to navigate and
``python -m util.sim_reports.dense_ring_study --tables`` to print the tables.  Both read
and write :data:`RESULTS_PATH` unless ``--results`` gives another file.  The committed
results file holds the records behind the numbers in ``dense_ring_study.md``, the report
beside this program.  Run the navigation through the shared heavy-run slot.
"""

from __future__ import annotations

import argparse
import copy
import functools
import json
import math
import statistics
import sys
import time
import traceback
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

SCENES_DIR = Path(__file__).parents[2] / 'tests' / 'integration' / 'sim_scenes' / 'dense_rings'
"""The scene class the study navigates."""

RESULTS_PATH = Path(__file__).parent / 'results' / 'dense_ring_study.jsonl'
"""The committed results file, one record per navigation."""

PARTS: tuple[str, ...] = ('draws', 'starts', 'widths', 'catalog')
"""The parts of the study, in the order they run."""

RING_TECHNIQUES: tuple[str, ...] = ('RingEdgeNav', 'RingAnnulusNav')
"""The two ring techniques."""

STAR_ONLY_SCENES: frozenset[str] = frozenset({'f_ring_dusty_halo'})
"""Scenes whose answer comes from the star techniques alone, which the ``starts`` part
leaves out."""

CATALOG_MISMATCH_SCENES: frozenset[str] = frozenset(
    {'b_ring_uncataloged_gap', 'keeler_gap_narrow_catalog'}
)
"""Scenes whose navigator catalog differs from the drawn rings as committed, which the
``catalog`` part leaves out: each is one of that part's navigations, kept as a scene."""

START_OFFSETS_PX: tuple[tuple[float, float], ...] = tuple(
    (dv, du) for dv in (-40.0, -15.0, 15.0, 40.0) for du in (-120.0, -45.0, 45.0, 120.0)
)
"""The planted ``(dv, du)`` offsets of the ``starts`` part, in pixels.

The full-frame NAC searches 50 px in v and 140 px in u on each side of the prediction, and
the grid spans most of that window on both axes."""


@dataclass(frozen=True)
class WidthStudy:
    """One feature whose width the ``widths`` part varies.

    Parameters:
        scene: The scene's file stem.
        index: The feature's position in the scene's ``ring_system.features``.
        widths_km: The widths to draw, in km; one of them is the scene's own.
    """

    scene: str
    index: int
    widths_km: tuple[float, ...]


WIDTH_STUDIES: tuple[WidthStudy, ...] = (
    # The Keeler gap, cut out of a uniform A ring sheet at 10 km/px.
    WidthStudy('a_ring_edge_f_ring', 2, (5.0, 10.0, 20.0, 37.18, 75.0)),
    # The Huygens ringlet beside the saturated B ring edge, at 4 km/px.
    WidthStudy('b_ring_saturated_plateau', 1, (2.0, 4.0, 8.0, 19.604, 40.0)),
)
"""The narrow gap and the narrow ringlet of the ``widths`` part.  Each is drawn at the width
the navigator is given."""

CATALOG_WIDTHS: tuple[WidthStudy, ...] = (
    # The Keeler gap beside the measured profile, whose own bins draw the gap from 136,484 to
    # about 136,518 km whatever width the navigator is given.
    WidthStudy('keeler_gap_unlit_ansa', 0, (6.0, 12.0, 24.0)),
)
"""The gaps of the ``catalog`` part whose catalog width is narrower than the drawn gap."""

WIDTH_DRAWS: tuple[int, ...] = (0, 1, 2, 3)
"""The draws of the ``widths`` part, as indices into ``SWEEP_DRAWS``."""


@dataclass(frozen=True)
class Task:
    """One navigation of the study.

    Parameters:
        part: The part of the study.
        scene: The scene's file stem.
        variant: A short label for the change, unique within the scene and part.
        overrides: Dotted scene keys and the values they take.
        draw: The draw, as an index into ``SWEEP_DRAWS``.
    """

    part: str
    scene: str
    variant: str
    overrides: tuple[tuple[str, Any], ...]
    draw: int

    @property
    def key(self) -> str:
        """The key that identifies the navigation in a results file."""
        return f'{self.part}|{self.scene}|{self.variant}|{self.draw}'


def scene_paths() -> list[Path]:
    """Return the ``dense_rings`` scene files, sorted."""
    return sorted(SCENES_DIR.glob('*.yaml'))


def _navigable_indices(scene: Mapping[str, Any]) -> list[int]:
    """Return the positions of a scene's navigable ring features."""
    features = scene['ring_system']['features']
    return [i for i, f in enumerate(features) if f.get('navigable') is True]


def _feature_name(scene: Mapping[str, Any], index: int) -> str:
    """Return a ring feature's name, or the name given to an unnamed feature."""
    from spindoctor.sim.scene.fields import default_ring_feature_name

    name = scene['ring_system']['features'][index].get('name')
    return str(name) if name is not None else default_ring_feature_name(index)


def _width_tasks(part: str, studies: Iterable[WidthStudy], label: str) -> list[Task]:
    """Return a navigation of each width of each study on each draw of :data:`WIDTH_DRAWS`."""
    tasks = []
    for study in studies:
        key = f'ring_system.features.{study.index}.width_km'
        for width in study.widths_km:
            for d in WIDTH_DRAWS:
                tasks.append(Task(part, study.scene, f'{label}_{width:g}', ((key, width),), d))
    return tasks


def study_tasks(parts: Iterable[str]) -> list[Task]:
    """Return the navigations of the parts asked for.

    Parameters:
        parts: Names from :data:`PARTS`.

    Returns:
        The tasks, part by part in the order given.
    """
    from spindoctor.sim.scene.io import load_sim_scene

    scenes = {path.stem: load_sim_scene(path) for path in scene_paths()}
    tasks: list[Task] = []
    for part in parts:
        if part == 'draws':
            tasks.extend(Task(part, stem, 'as_drawn', (), d) for stem in scenes for d in range(24))
        elif part == 'starts':
            for stem in scenes:
                if stem in STAR_ONLY_SCENES:
                    continue
                for dv, du in START_OFFSETS_PX:
                    overrides = (('offset_v', dv), ('offset_u', du))
                    tasks.append(Task(part, stem, f'start_{dv:+g}_{du:+g}', overrides, 0))
        elif part == 'widths':
            tasks.extend(_width_tasks(part, WIDTH_STUDIES, 'width'))
        elif part == 'catalog':
            tasks.extend(_width_tasks(part, CATALOG_WIDTHS, 'catalog_width'))
            for stem, scene in scenes.items():
                navigable = _navigable_indices(scene)
                if len(navigable) < 2 or stem in CATALOG_MISMATCH_SCENES:
                    continue
                for index in navigable:
                    key = f'ring_system.features.{index}.navigable'
                    name = _feature_name(scene, index)
                    tasks.append(Task(part, stem, f'without_{name}', ((key, False),), 0))
        else:
            raise ValueError(f'unknown part {part!r}; the parts are {", ".join(PARTS)}')
    return tasks


def _set_dotted(params: dict[str, Any], dotted: str, value: Any) -> None:
    """Set a value at a dotted key path, whose integer parts index lists."""
    keys = dotted.split('.')
    node: Any = params
    for key in keys[:-1]:
        node = node[int(key)] if isinstance(node, list) else node[key]
    last = keys[-1]
    if isinstance(node, list):
        node[int(last)] = value
    else:
        node[last] = value


def task_scene(task: Task) -> dict[str, Any]:
    """Return the scene navigated by a task: the committed scene with its changes and draw.

    Parameters:
        task: The task.

    Returns:
        The scene mapping.  A changed scene leaves out the ``expected`` block, which
        describes the committed scene.
    """
    from tests.integration.sim_sweep import SWEEP_DRAWS

    from spindoctor.sim.scene.io import load_sim_scene

    scene = copy.deepcopy(load_sim_scene(SCENES_DIR / f'{task.scene}.yaml'))
    for dotted, value in task.overrides:
        _set_dotted(scene, dotted, value)
    draw = SWEEP_DRAWS[task.draw]
    if task.overrides or draw.seed is not None:
        scene.pop('expected', None)
    if draw.seed is not None:
        scene[draw.key] = draw.seed
    return scene


def _answer(offset: Any, covariance: Any) -> dict[str, Any]:
    """Return an answer's offset and covariance as lists, each None when missing."""
    return {
        'offset': None if offset is None else [float(offset[0]), float(offset[1])],
        'covariance': (
            None
            if covariance is None
            else np.asarray(covariance, dtype=np.float64)[:2, :2].tolist()
        ),
    }


def run_task(task: Task) -> dict[str, Any]:
    """Navigate one task and return its record.

    Parameters:
        task: The task.

    Returns:
        The record.  A navigation that raised carries ``error`` instead of the result's
        fields.
    """
    from pdslogger import NullLogger
    from util.sim_reports.ring_route_study import result_failure

    from spindoctor.config.log_scope import image_scope
    from spindoctor.nav_model.nav_model import build_models_for_obs
    from spindoctor.nav_orchestrator.orchestrator import NavOrchestrator
    from spindoctor.obs.obs_inst_sim import ObsSim

    scene = task_scene(task)
    record: dict[str, Any] = {
        'key': task.key,
        'part': task.part,
        'scene': task.scene,
        'variant': task.variant,
        'overrides': [list(item) for item in task.overrides],
        'draw': task.draw,
        'planted': [float(scene['offset_v']), float(scene['offset_u'])],
    }
    started = time.time()
    try:
        with image_scope(NullLogger()):
            obs = ObsSim.from_file('/tmp/dense_ring_study.json', sim_params=scene)
            orchestrator = NavOrchestrator(
                build_models_for_obs(obs), config=obs.config, only_models='*', only_techniques='*'
            )
            result = orchestrator.navigate(obs)
        failure = result_failure(result)
        if failure is not None:
            record['error'] = failure
        else:
            record['fused'] = {
                'status': str(result.status),
                'status_reason': str(result.status_reason),
                'confidence_rank': str(result.confidence_rank),
                'confidence': float(result.confidence),
                **_answer(result.offset_px, result.covariance_px2),
            }
            record['techniques'] = {
                str(t.technique_name): {
                    'confidence': float(t.confidence),
                    'spurious': bool(t.spurious),
                    **_answer(t.offset_px, t.covariance_px2),
                }
                for t in result.per_technique
            }
    except Exception as exc:  # one navigation's failure must not stop the study
        record['error'] = f'{type(exc).__name__}: {exc}'
        record['traceback'] = traceback.format_exc()
    record['seconds'] = time.time() - started
    return record


# ---------------------------------------------------------------------------------------
# Where an answer puts the navigator's edges
# ---------------------------------------------------------------------------------------

_TRACE_SAMPLES = 20000
"""The number of longitudes, evenly spaced around the ring, at which a predicted edge is
traced."""


@dataclass(frozen=True)
class EdgeLanding:
    """Where one navigable edge lands when an answer moves it.

    Parameters:
        feature: The navigable feature's name.
        edge: ``inner`` or ``outer``; a one-sided edge is ``inner``.
        points: The number of traced points of the edge inside the frame.
        landed_on: The drawn edge nearest to where the edge lands, as ``name:edge``, by a
            vote of the traced points.
        correct: Whether that drawn edge is the edge's own.
        radial_miss_km: The median distance from the landed edge to its own drawn edge,
            in km, positive outward.
        neighbor_km: The distance from the edge's own drawn edge to the nearest drawn edge
            more than one radial pixel from it, in km, at the median traced point.
        pixel_km: The median radial resolution where the edge lands, in km per pixel.
    """

    feature: str
    edge: str
    points: int
    landed_on: str
    correct: bool
    radial_miss_km: float
    neighbor_km: float
    pixel_km: float


@dataclass(frozen=True)
class _Edge:
    """A drawn or predicted edge: its label and its orbit in ring-plane pixels."""

    label: str
    orbit: Any


@functools.cache
def _ring_geometry(scene_json: str) -> tuple[Any, list[_Edge], list[_Edge], float, float, float]:
    """Return a scene's ring view and its drawn and predicted edges.

    Parameters:
        scene_json: The scene mapping as sorted-key JSON.

    Returns:
        The renderer's view, the drawn edges, the predicted navigable edges, the ring
        system's scale in km per ring-plane pixel, the ring epoch, and the scene time.  A
        drawn edge with inclination modes is shifted radially by its height as the view
        shows it (:meth:`~spindoctor.sim.shared.ring_projection.RingProjection.height_shift`).
    """
    from util.ring_frame import _ring_view

    from spindoctor.sim.scene.declare import declared_value
    from spindoctor.sim.scene.fields import value_or
    from spindoctor.sim.scene.idealized import ring_km_per_pixel
    from spindoctor.sim.scene.ring_drawn import drawn_feature, drawn_orbit
    from spindoctor.sim.scene.truth import scene_readout
    from spindoctor.sim.scene.truth_ring import drawn_ring_system
    from spindoctor.sim.scene.validate import parse_scene
    from spindoctor.sim.shared.ring import ring_orbit
    from spindoctor.sim.shared.ring_layout import band_outer_orbit, ring_feature_layout

    scene = json.loads(scene_json)
    parsed = parse_scene(scene)
    ring_system = parsed.ring_system
    assert ring_system is not None
    km_per_px = ring_km_per_pixel(parsed, scene_readout(parsed))
    epoch = float(declared_value(parsed, 'ring_epoch'))
    scene_time = float(value_or(parsed.time_tdb, 0.0))
    _, _, _, _, view = _ring_view(scene)

    def edges(features: Sequence[Any], *, drawn: bool) -> list[_Edge]:
        """Return the inner and outer edges of features, as drawn or as predicted."""
        found: list[_Edge] = []
        for index, feature in enumerate(features):
            if not drawn and feature.navigable is not True:
                continue
            shaped = drawn_feature(feature) if drawn else feature

            def prepare(orbit: Any, feature: Any = feature, outer: bool = False) -> Any:
                """Take a catalog orbit to the drawn one, or keep it as predicted.

                A drawn edge with inclination modes takes the view's height shift, as the
                renderer draws it; the predicted edge stays in the ring plane.
                """
                if not drawn:
                    return orbit
                edge = drawn_orbit(orbit, feature, km_per_pixel=km_per_px, outer=outer)
                if not edge.inclination_modes:
                    return edge
                height_to_radius, height_per_radius = view.height_shift()
                return replace(
                    edge, height_to_radius=height_to_radius, height_per_radius=height_per_radius
                )

            orbit = prepare(ring_orbit(feature.orbit, km_per_pixel=km_per_px))
            layout = ring_feature_layout(shaped, scale=1.0, km_per_pixel=km_per_px)
            outer = band_outer_orbit(
                shaped,
                orbit,
                layout,
                km_per_pixel=km_per_px,
                prepare=functools.partial(prepare, outer=True),
            )
            name = feature.name_at(index)
            found.append(_Edge(f'{name}:inner', orbit))
            if outer is not None:
                found.append(_Edge(f'{name}:outer', outer))
        return found

    drawn_system = drawn_ring_system(ring_system, random_seed=int(parsed.random_seed))
    return (
        view,
        edges(drawn_system.features or (), drawn=True),
        edges(ring_system.features or (), drawn=False),
        km_per_px,
        epoch,
        scene_time,
    )


KeptEdges = frozenset[tuple[str, float]]
"""Ring edges kept by the navigator, each as its feature's name and its radius in km."""

OFFSET_KEYS: frozenset[str] = frozenset({'offset_v', 'offset_u'})
"""The scene keys of the planted offset, which moves the image alone and leaves the
navigator's view of the rings as it is."""

_RADIUS_MATCH_KM = 0.5
"""The largest distance, in km, between a predicted edge's semimajor axis and a kept edge's
radius for the two to count as one edge."""

_NAVIGATOR_EDGES: dict[tuple[str, tuple[tuple[str, Any], ...]], KeptEdges] = {}
"""The kept edges measured in this process, by scene and changes (:func:`navigator_edges`)."""


def navigator_edges(stem: str, overrides: tuple[tuple[str, Any], ...]) -> KeptEdges:
    """Return the ring edges kept by the navigator on a scene with some changes.

    The navigator's ring model leaves out a feature whose two edges are too close to
    resolve, and a feature whose fade is squeezed too far by its neighbors' edges.  This
    builds the frame and the navigator's own ring model on it, and returns the catalog
    edges of every feature kept by the model.  The model's record lists the kept features
    by name, so this function returns both edges of a feature trimmed to one edge by the
    fade check.  On the study's navigations, the fade check does not trim an edge of any
    two-edge feature.

    Parameters:
        stem: The scene's file stem.
        overrides: The task's changes, without the planted offset.  The kept edges are
            the same on every draw and at every planted offset, because a draw changes
            only the noise and the random content, and the planted offset moves the image
            alone.

    Returns:
        The kept edges.
    """
    from pdslogger import NullLogger

    from spindoctor.config.log_scope import image_scope
    from spindoctor.nav_model.nav_model import build_models_for_obs
    from spindoctor.nav_model.nav_model_rings import NavModelRings
    from spindoctor.nav_model.rings import RingFeature
    from spindoctor.obs.obs_inst_sim import ObsSim

    scene = task_scene(Task('edges', stem, 'edges', overrides, 0))
    kept: set[tuple[str, float]] = set()
    with image_scope(NullLogger()):
        obs = ObsSim.from_file('/tmp/dense_ring_study.json', sim_params=scene)
        for model in build_models_for_obs(obs):
            if not isinstance(model, NavModelRings):
                continue
            model.create_model()
            survivors = {str(entry['name']) for entry in model.metadata.get('features', [])}
            planet = model.metadata.get('planet')
            if not survivors or planet is None:
                continue
            catalog = obs.ring_catalog(str(planet), obs.config.sky.rings.ring_features)
            if catalog is None:
                continue
            for key, entry in catalog.features.items():
                feature = RingFeature.from_entry(key, entry)
                if feature.name not in survivors:
                    continue
                for edge in (feature.inner_edge, feature.outer_edge):
                    if edge is not None:
                        kept.add((str(feature.name), float(edge.base_radius)))
    return frozenset(kept)


def _geometry(record: Mapping[str, Any]) -> tuple[str, tuple[tuple[str, Any], ...]]:
    """Return a record's scene and its changes without the planted offset."""
    overrides = tuple((str(k), v) for k, v in record['overrides'] if k not in OFFSET_KEYS)
    return str(record['scene']), overrides


def _navigator_edges_task(geometry: tuple[str, tuple[tuple[str, Any], ...]]) -> KeptEdges:
    """Return :func:`navigator_edges` of a scene and its changes, in a worker process."""
    return navigator_edges(*geometry)


def record_navigator_edges(record: Mapping[str, Any]) -> KeptEdges:
    """Return the ring edges kept by the navigator on a record's navigation.

    Parameters:
        record: One navigation's record.

    Returns:
        The kept edges, measured once per scene and changes in this process.
    """
    geometry = _geometry(record)
    if geometry not in _NAVIGATOR_EDGES:
        _NAVIGATOR_EDGES[geometry] = navigator_edges(*geometry)
    return _NAVIGATOR_EDGES[geometry]


def measure_navigator_edges(records: Iterable[Mapping[str, Any]], *, workers: int) -> None:
    """Measure the ring edges kept by the navigator on every record's scene and changes.

    Each scene and set of changes takes a render and a ring model, 34 to 55 s each in one
    process at a load average of about 5, so the measurements run in parallel before the
    tables read them.

    Parameters:
        records: The records.
        workers: The number of worker processes.
    """
    todo = sorted(
        {_geometry(r) for r in records if 'error' not in r} - _NAVIGATOR_EDGES.keys(),
        key=str,
    )
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for geometry, kept in zip(todo, pool.map(_navigator_edges_task, todo), strict=True):
            _NAVIGATOR_EDGES[geometry] = kept


def _is_kept(edge: _Edge, kept: KeptEdges, km_per_px: float) -> bool:
    """Return whether a predicted edge is one of the edges kept by the navigator."""
    name = edge.label.split(':')[0]
    radius_km = float(edge.orbit.a) * km_per_px
    return any(n == name and abs(r - radius_km) <= _RADIUS_MATCH_KM for n, r in kept)


def edge_landings(
    scene: Mapping[str, Any], error_vu: Sequence[float], *, kept: KeptEdges | None = None
) -> list[EdgeLanding]:
    """Trace each kept edge, move it by an answer's error, and find where it lands.

    The navigator predicts each edge where the scene's catalog orbit puts it.  An answer
    whose error is ``(ev, eu)`` puts the predicted edge on the image pixel that shows the
    ring-plane point ``(ev, eu)`` away from the predicted one, because the image is the
    predicted view moved by the planted offset.  The edge lands on the drawn edge whose
    radius at that point's longitude is nearest the point's radius.  Drawn edges within one
    radial pixel of the edge's own drawn edge are one step in the image, so a point that
    lands nearest any of them lands on its own edge.  Each traced point votes, and the
    drawn edge with the most votes is where the edge lands.  The planted roll, 0.0115 deg
    on these scenes, is left out.

    Parameters:
        scene: The scene mapping that was navigated.
        error_vu: The answer's offset minus the planted offset, in pixels.
        kept: The edges kept by the navigator, from :func:`navigator_edges`.  A navigable
            edge is traced only when its feature has the same name as a kept edge's and
            its semimajor axis lies within 0.5 km of that edge's radius.  None traces
            every navigable edge.

    Returns:
        One landing per traced edge with a traced point inside the frame.
    """
    from spindoctor.sim.shared.ring import compute_orbit_radii
    from spindoctor.sim.shared.ring_projection import (
        ring_plane_from_sky,
        ring_radial_scale,
        ring_sky_from_plane,
    )

    view, drawn, predicted, km_per_px, epoch, scene_time = _ring_geometry(
        json.dumps(scene, sort_keys=True)
    )
    geometry = scene['ring_system']['geometry']
    center_v, center_u = float(geometry['center_v']), float(geometry['center_u'])
    size_v, size_u = float(scene['size_v']), float(scene['size_u'])
    lam = np.linspace(0.0, 2.0 * math.pi, _TRACE_SAMPLES, endpoint=False)
    labels = [edge.label for edge in drawn]
    landings: list[EdgeLanding] = []
    for edge in predicted:
        if kept is not None and not _is_kept(edge, kept, km_per_px):
            continue
        radius = compute_orbit_radii(lam, edge.orbit, epoch=epoch, time=scene_time)
        dv, du = ring_sky_from_plane(radius, lam, projection=view)
        v, u = dv + center_v, du + center_u
        inside = np.isfinite(v) & np.isfinite(u) & (v >= 0) & (v < size_v)
        inside &= (u >= 0) & (u < size_u)
        if not inside.any():
            continue
        land_r, land_lam, land_x, land_y = ring_plane_from_sky(
            v[inside] + float(error_vu[0]) - center_v,
            u[inside] + float(error_vu[1]) - center_u,
            projection=view,
        )
        pixel_r = ring_radial_scale(land_r, land_x, land_y, projection=view)
        drawn_r = np.stack(
            [compute_orbit_radii(land_lam, d.orbit, epoch=epoch, time=scene_time) for d in drawn]
        )
        own = labels.index(edge.label)
        # A drawn edge within one radial pixel of the edge's own drawn edge is the same step
        # in the image, so it counts as the edge's own.
        same = np.abs(drawn_r - drawn_r[own][np.newaxis, :]) <= pixel_r[np.newaxis, :]
        distance = np.abs(drawn_r - land_r[np.newaxis, :])
        own_distance = np.where(same, distance, np.inf).min(axis=0)
        other_distance = np.where(same, np.inf, distance)
        nearest_other = np.argmin(other_distance, axis=0)
        on_own = own_distance <= other_distance.min(axis=0)
        landed = np.where(on_own, own, nearest_other)
        winner = int(np.argmax(np.bincount(landed, minlength=len(drawn))))
        miss = land_r - drawn_r[own]
        middle = int(np.argsort(miss)[miss.size // 2])
        apart = np.where(same[:, middle], np.inf, np.abs(drawn_r[:, middle] - drawn_r[own, middle]))
        feature, side = edge.label.split(':')
        landings.append(
            EdgeLanding(
                feature=feature,
                edge=side,
                points=int(inside.sum()),
                landed_on=labels[winner],
                correct=winner == own,
                radial_miss_km=float(np.median(miss)) * km_per_px,
                neighbor_km=float(apart.min()) * km_per_px,
                pixel_km=float(np.median(pixel_r)) * km_per_px,
            )
        )
    return landings


# ---------------------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------------------


def read_records(path: Path) -> list[dict[str, Any]]:
    """Read a JSON Lines results file, or an empty list when it does not exist."""
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


@dataclass(frozen=True)
class Answer:
    """One answer and where it put the navigator's edges.

    Parameters:
        record: The navigation's record.
        source: ``fused`` or a technique name.
        accepted: Whether the answer is accepted: a fused success, or a ring technique's
            answer without the ``spurious`` flag.
        error_px: The distance from the planted offset, in pixels.
        sigmas: That error in units of the reported covariance, or None without one.
        confidence: The reported confidence.
        tier: The fused tier, or ``''`` for a technique's answer.
        landings: Where each edge kept by the navigator landed.
    """

    record: Mapping[str, Any]
    source: str
    accepted: bool
    error_px: float
    sigmas: float | None
    confidence: float
    tier: str
    landings: tuple[EdgeLanding, ...]

    @property
    def right_edges(self) -> bool | None:
        """Whether every kept edge landed on its own drawn edge; None without one."""
        if not self.landings:
            return None
        return all(landing.correct for landing in self.landings)

    @property
    def worst_radial_km(self) -> float | None:
        """The largest radial miss of an edge that landed on its own drawn edge, in km."""
        misses = [abs(x.radial_miss_km) for x in self.landings if x.correct]
        return max(misses) if misses else None

    @property
    def worst_radial_px(self) -> float | None:
        """That miss in pixels, through the radial resolution where each edge lands."""
        misses = [abs(x.radial_miss_km) / x.pixel_km for x in self.landings if x.correct]
        return max(misses) if misses else None


def record_answers(record: Mapping[str, Any]) -> list[Answer]:
    """Return every answer of a record that has an offset: the fused one and each ring one.

    Parameters:
        record: One navigation's record.

    Returns:
        The answers, the fused one first.
    """
    from util.sim_reports.ring_route_study import mahalanobis

    if 'error' in record:
        return []
    planted = (float(record['planted'][0]), float(record['planted'][1]))
    scene = task_scene(
        Task(
            record['part'],
            record['scene'],
            record['variant'],
            tuple((str(k), v) for k, v in record['overrides']),
            int(record['draw']),
        )
    )
    kept = record_navigator_edges(record)
    fused = record['fused']
    sources: list[tuple[str, Mapping[str, Any], str, bool]] = [
        ('fused', fused, str(fused['confidence_rank']), fused['status'] == 'success')
    ]
    for name in RING_TECHNIQUES:
        entry = record['techniques'].get(name)
        if entry is not None:
            sources.append((name, entry, '', not entry['spurious']))
    answers = []
    for source, entry, tier, accepted in sources:
        if entry['offset'] is None:
            continue
        offset = entry['offset']
        error = (offset[0] - planted[0], offset[1] - planted[1])
        answers.append(
            Answer(
                record=record,
                source=source,
                accepted=accepted,
                error_px=math.hypot(*error),
                sigmas=mahalanobis(offset, entry['covariance'], planted),
                confidence=float(entry['confidence']),
                tier=tier,
                landings=tuple(edge_landings(scene, error, kept=kept)),
            )
        )
    return answers


def _span(values: Sequence[float], digits: int = 3) -> str:
    """Return ``low to high`` of some values, or one value, or a dash when there are none."""
    if not values:
        return '-'
    low, high = min(values), max(values)
    if round(low, digits) == round(high, digits):
        return f'{low:.{digits}f}'
    return f'{low:.{digits}f} to {high:.{digits}f}'


def _sigma_span(values: Sequence[float]) -> str:
    """Return :func:`_span` of errors in sigmas: three decimals below 1, two below 10, one
    above."""
    top = max(values) if values else 0.0
    return _span(values, 3 if top < 1.0 else 2 if top < 10.0 else 1)


def _row(cells: Sequence[object]) -> str:
    """Return one Markdown table row."""
    return '| ' + ' | '.join(str(c) for c in cells) + ' |'


def _header(*titles: str) -> list[str]:
    """Return a Markdown table header."""
    return [_row(titles), _row(['---'] * len(titles))]


def _part(records: Iterable[Mapping[str, Any]], part: str) -> list[Mapping[str, Any]]:
    """Return the records of one part, in key order."""
    return sorted((r for r in records if r['part'] == part), key=lambda r: str(r['key']))


def draws_table(records: Sequence[Mapping[str, Any]]) -> list[str]:
    """Return the per-scene table of the ``draws`` part.

    Parameters:
        records: Every record of the results file.

    Returns:
        The table's lines: for each scene and answer source, the draws that answered, the
        share that put every navigable edge on its own drawn edge, the error, its radial
        part, its measure in sigmas, and the confidence.
    """
    lines = _header(
        'Scene',
        'Answer',
        'Answered',
        'Right edges',
        'Error (px)',
        'Radial miss (km)',
        'Radial miss (px)',
        'Error / sigma',
        'Confidence',
        'Tiers',
        'Flagged or refused: right edges, error (px)',
    )
    by_scene: dict[str, list[Answer]] = {}
    counts: dict[str, int] = {}
    for record in _part(records, 'draws'):
        counts[record['scene']] = counts.get(record['scene'], 0) + 1
        by_scene.setdefault(record['scene'], []).extend(record_answers(record))
    for scene in sorted(counts):
        answers = by_scene.get(scene, [])
        for source in ('fused', *RING_TECHNIQUES):
            chosen = [a for a in answers if a.source == source and a.accepted]
            flagged = [a for a in answers if a.source == source and not a.accepted]
            if not chosen and not flagged:
                continue
            right = [a for a in chosen if a.right_edges]
            judged = [a for a in chosen if a.right_edges is not None]
            tiers: dict[str, int] = {}
            for a in chosen:
                if a.tier:
                    tiers[a.tier] = tiers.get(a.tier, 0) + 1
            lines.append(
                _row(
                    [
                        scene,
                        source,
                        f'{len(chosen)}/{counts[scene]}',
                        f'{len(right)}/{len(judged)}' if judged else '-',
                        _span([a.error_px for a in chosen]),
                        _span(
                            [a.worst_radial_km for a in chosen if a.worst_radial_km is not None], 1
                        ),
                        _span(
                            [a.worst_radial_px for a in chosen if a.worst_radial_px is not None], 2
                        ),
                        _sigma_span([a.sigmas for a in chosen if a.sigmas is not None]),
                        _span([a.confidence for a in chosen]),
                        ', '.join(f'{k} {v}' for k, v in sorted(tiers.items())) or '-',
                        (
                            f'{sum(bool(a.right_edges) for a in flagged)}/{len(flagged)}, '
                            f'{_span([a.error_px for a in flagged])}'
                        )
                        if flagged
                        else '-',
                    ]
                )
            )
    return lines


def variant_table(records: Sequence[Mapping[str, Any]], part: str) -> list[str]:
    """Return the per-navigation table of the ``starts``, ``widths``, or ``catalog`` part.

    Parameters:
        records: Every record of the results file.
        part: The part.

    Returns:
        The table's lines, one row per navigation: the fused outcome and each ring
        technique's answer, with where it put the edges.
    """
    lines = _header('Scene', 'Variant', 'Draw', 'Fused', 'Fused error (px)', 'Ring answers')
    for record in _part(records, part):
        if 'error' in record:
            lines.append(
                _row(
                    [record['scene'], record['variant'], record['draw'], record['error'], '-', '-']
                )
            )
            continue
        answers = record_answers(record)
        fused = record['fused']
        fused_answer = next((a for a in answers if a.source == 'fused'), None)
        ring = []
        for a in answers:
            if a.source == 'fused':
                continue
            edges = (
                'right edges'
                if a.right_edges
                else 'wrong edge'
                if a.right_edges is False
                else 'no edge'
            )
            if a.right_edges is False:
                wrong = [x for x in a.landings if not x.correct]
                edges += (
                    ' (' + ', '.join(f'{x.feature}:{x.edge} on {x.landed_on}' for x in wrong) + ')'
                )
            flag = '' if a.accepted else ', spurious'
            ring.append(f'{a.source} {a.error_px:.2f} px, {edges}, conf {a.confidence:.3f}{flag}')
        lines.append(
            _row(
                [
                    record['scene'],
                    record['variant'],
                    record['draw'],
                    f'{fused["status"]} {fused["confidence_rank"]} {fused["confidence"]:.3f}',
                    '-' if fused_answer is None else f'{fused_answer.error_px:.3f}',
                    '; '.join(ring) or 'none',
                ]
            )
        )
    return lines


def summary_lines(records: Sequence[Mapping[str, Any]]) -> list[str]:
    """Return the selection rate and error distribution over every accepted ring answer.

    Parameters:
        records: Every record of the results file.

    Returns:
        For each part and ring technique: the accepted answers, the share on the right
        edges, the error percentiles of those on the right edges, and the errors and
        confidences of those on a wrong edge.
    """
    lines = _header(
        'Part',
        'Answer',
        'Accepted',
        'Right edges',
        'Error p50 / p90 / max, right edges (px)',
        'Wrong-edge errors (px)',
        'Wrong-edge confidence',
    )
    for part in PARTS:
        answers = [a for r in _part(records, part) for a in record_answers(r)]
        for source in ('fused', *RING_TECHNIQUES):
            chosen = [
                a
                for a in answers
                if a.source == source and a.accepted and a.right_edges is not None
            ]
            if not chosen:
                continue
            right = sorted(a.error_px for a in chosen if a.right_edges)
            wrong = [a for a in chosen if not a.right_edges]
            pct = '-'
            if right:
                p50 = statistics.median(right)
                p90 = float(np.percentile(right, 90))
                pct = f'{p50:.3f} / {p90:.3f} / {right[-1]:.3f}'
            lines.append(
                _row(
                    [
                        part,
                        source,
                        len(chosen),
                        f'{len(right)}/{len(chosen)}',
                        pct,
                        _span([a.error_px for a in wrong], 2),
                        _span([a.confidence for a in wrong]),
                    ]
                )
            )
    return lines


def tables(records: Sequence[Mapping[str, Any]]) -> str:
    """Return every table of the study as Markdown."""
    out = ['## Summary', '', *summary_lines(records), '', '## Draws', '', *draws_table(records)]
    for part in PARTS[1:]:
        out.extend(['', f'## {part.capitalize()}', '', *variant_table(records, part)])
    return '\n'.join(out) + '\n'


def pending(tasks: Iterable[Task], records: Iterable[Mapping[str, Any]]) -> list[Task]:
    """Return the tasks without a record in the results file, in order."""
    done = {str(record['key']) for record in records}
    return [task for task in tasks if task.key not in done]


def main(argv: list[str] | None = None) -> int:
    """Navigate the parts asked for, or print the tables.

    Parameters:
        argv: The command line, or None for ``sys.argv``.

    Returns:
        The exit status.
    """
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument(
        '--results', type=Path, default=RESULTS_PATH, help='JSON Lines results file'
    )
    parser.add_argument('--parts', nargs='*', default=list(PARTS), choices=list(PARTS))
    parser.add_argument('--scenes', nargs='*', help='navigate only these scene stems')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--tables', action='store_true', help='print the tables and exit')
    args = parser.parse_args(argv)
    records = read_records(args.results)
    if args.tables:
        measure_navigator_edges(records, workers=args.workers)
        sys.stdout.write(tables(records))
        return 0
    todo = pending(study_tasks(args.parts), records)
    if args.scenes:
        todo = [task for task in todo if task.scene in args.scenes]
    # The Keeler gap scenes first, the longest to navigate, so the last workers do not wait
    # on one long navigation.
    todo.sort(key=lambda task: not task.scene.startswith('keeler_gap'))
    print(f'{len(todo)} navigations to run', flush=True)
    args.results.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_task, task) for task in todo]
        for done, future in enumerate(as_completed(futures), start=1):
            record = future.result()
            with args.results.open('a') as out:
                out.write(json.dumps(record) + '\n')
            rate = (time.time() - started) / done
            print(f'{done}/{len(todo)} {record["key"]}, {rate:.1f} s each', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
