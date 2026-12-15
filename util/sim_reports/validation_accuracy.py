"""Measure the simulated recovery error of every validation scene and report it per camera.

Two subcommands, run as ``python -m util.sim_reports.validation_accuracy``.

``record OUT`` navigates every validation scene of the catalog (the scenes whose class is
in ``tests.integration.sim_truth.VALIDATION_CLASSES``) on each of the 24 draws of
``tests.integration.sim_sweep.SWEEP_DRAWS`` and writes the record ``OUT``.  For each scene
the record holds the scene's camera, class, and kind of content, the reason the scene is
left out of the statistics when it is, and for each draw the fused error in pixels, the
error in reported sigmas, the status, and the confidence tier.  The record also holds the
commit and whether the working tree had changes.  ``--workers N`` spreads the navigations
over N processes.  ``--only NAME`` restricts the run to a scene and ``--first-draws N``
to the first N draws.

``table RECORD`` prints one RST table per camera.  Each row is one kind of content and
holds the scene count, the number of (scene, draw) pairs without an offset, the median
fused error, the worst error with its scene, and the median error in sigmas.  A scene that
is expected to fail or carries a known fused error is listed apart, since its error does
not measure accuracy.  The tables never compare cameras.  Each kind of content has its own
row because the error depends on it.

The number is the simulated recovery error on validation scenes.  It states accuracy for a
class only after the transfer check of the realism match shows that simulated error
predicts real error for that class.
"""

from __future__ import annotations

import argparse
import functools
import json
import statistics
import sys
import traceback
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from filecache import FCPath
from tests.integration.checkout_guard import require_checkout_package
from tests.integration.sim_expected import navigate_scene
from tests.integration.sim_scene_checks import SCENES_ROOT, expects_success, has_known_error
from tests.integration.sim_sweep import SWEEP_DRAWS, SweepDraw, apply_draw
from tests.integration.sim_truth import (
    FUSED,
    KNOWN_ERRORS,
    error_in_sigmas,
    offset_error_px,
    validation_scene_paths,
)
from util.sim_reports.sim_sweep_runner import diff_digest, git_state
from util.sim_reports.sweep_accuracy import format_value, rst_table

from spindoctor.nav_orchestrator.nav_result import NavResult
from spindoctor.sim.scene.io import load_sim_scene, scene_class_for_path

RECORD_FORMAT = 1
"""The version of the record layout."""

KINDS = ('star field', 'resolved disc', 'ring', 'other')
"""The kinds of content, in the order that the tables list them."""

Navigator = Callable[[dict[str, Any]], NavResult]
"""A function that navigates a validated scene mapping and returns the fused result."""


@dataclass(frozen=True)
class SceneRecord:
    """One scene's measurements in a record.

    Parameters:
        instrument: The scene's camera, its ``instrument`` key.
        scene_class: The catalog class of the scene.
        kind: The kind of content, one of :data:`KINDS`.
        excluded_reason: Why the scene is left out of the statistics, or ``None`` when the
            scene is counted.
        error_px: For each draw, the fused error in pixels, or ``None`` without an offset.
        sigma: For each draw, the fused error in reported sigmas, or ``None`` without an
            offset.
        status: For each draw, the fused status, or ``exception <type>`` when navigation
            raised.
        tier: For each draw, the confidence tier, or ``None`` when navigation raised.
    """

    instrument: str
    scene_class: str
    kind: str
    excluded_reason: str | None
    error_px: tuple[float | None, ...]
    sigma: tuple[float | None, ...]
    status: tuple[str, ...]
    tier: tuple[str | None, ...]


@dataclass(frozen=True)
class ValidationRecord:
    """A validation record as read from its JSON file.

    Parameters:
        commit: The git commit the record was made at.
        dirty: Whether the working tree differed from that commit.
        draws: The draws that the record covers, a leading part of ``SWEEP_DRAWS``.
        scenes: The measurements of each scene, by scene name.
    """

    commit: str
    dirty: bool
    draws: tuple[SweepDraw, ...]
    scenes: dict[str, SceneRecord]


@dataclass(frozen=True)
class KindSummary:
    """The statistics of one kind of content on one camera.

    Parameters:
        kind: The kind of content.
        scenes: The number of counted scenes of this kind.
        pairs: The number of (scene, draw) pairs of those scenes.
        missing: The number of pairs without an offset.
        median_error_px: The median fused error over the pairs with an offset, or ``None``
            when no pair gave an offset.
        worst_error_px: The largest such error, or ``None``.
        worst_scene: The scene with the largest error, or ``None``.
        median_sigma: The median error in reported sigmas, or ``None``.
    """

    kind: str
    scenes: int
    pairs: int
    missing: int
    median_error_px: float | None
    worst_error_px: float | None
    worst_scene: str | None
    median_sigma: float | None


def scene_kind(scene: dict[str, Any]) -> str:
    """Return the kind of content a scene shows.

    A scene with a ring system is a ring scene.  Otherwise a scene with a body is a
    resolved disc when a body is navigable, and a scene with stars or a star count model is
    a star field.  A body marked ``navigable: false`` does not make a resolved disc.  Any
    other scene is ``other``.

    Parameters:
        scene: The validated scene mapping.
    """
    if scene.get('ring_system'):
        return 'ring'
    if any(body.get('navigable', True) for body in scene.get('bodies') or ()):
        return 'resolved disc'
    if scene.get('stars') or scene.get('sky_counts'):
        return 'star field'
    return 'other'


def exclusion_reason(scene: dict[str, Any]) -> str | None:
    """Return why a scene's error does not measure accuracy, or ``None`` when it does.

    Parameters:
        scene: The validated scene mapping.
    """
    if not expects_success(scene):
        status = scene['expected'].get('status', 'not declared')
        return f'expected status: {status}'
    if has_known_error(scene) or (scene['scene_name'], FUSED) in KNOWN_ERRORS:
        return 'known fused error'
    return None


def measure_draw(scene: dict[str, Any], draw: SweepDraw, navigate: Navigator) -> dict[str, Any]:
    """Navigate a scene on one draw and return the draw's measurements.

    A navigation that raises is recorded by its exception type, and its traceback goes to
    standard error with the scene name and the draw. One failing scene then does not discard
    the other measurements of a long run.

    Parameters:
        scene: The validated scene mapping.
        draw: The draw to apply to the scene's seeds.
        navigate: The function that navigates a scene mapping.

    Returns:
        The ``error_px``, ``sigma``, ``status``, and ``tier`` of the draw.
    """
    drawn = apply_draw([(0.0, scene)], draw)[0][1]
    try:
        result = navigate(drawn)
    except Exception as exc:  # A raise is data about the scene, not a reason to stop the run.
        print(
            f'{scene.get("scene_name")} on draw {draw.key}={draw.seed} raised:\n'
            f'{traceback.format_exc()}',
            file=sys.stderr,
        )
        return {
            'error_px': None,
            'sigma': None,
            'status': f'exception {type(exc).__name__}',
            'tier': None,
        }
    if result.offset_px is None:
        return {
            'error_px': None,
            'sigma': None,
            'status': str(result.status),
            'tier': str(result.confidence_rank),
        }
    return {
        'error_px': offset_error_px(result.offset_px, drawn),
        'sigma': error_in_sigmas(result, drawn),
        'status': str(result.status),
        'tier': str(result.confidence_rank),
    }


def _measure_task(
    task: tuple[Path, int], *, navigate: Navigator
) -> tuple[str, int, dict[str, Any]]:
    """Measure one (scene, draw) pair, for a worker process.

    Parameters:
        task: The scene path and the index of the draw in ``SWEEP_DRAWS``.
        navigate: The function that navigates a scene mapping.

    Returns:
        The scene name, the draw index, and the draw's measurements.
    """
    path, index = task
    scene = load_sim_scene(path)
    return scene['scene_name'], index, measure_draw(scene, SWEEP_DRAWS[index], navigate)


def build_record(
    paths: list[Path],
    draws: tuple[SweepDraw, ...],
    *,
    workers: int = 1,
    navigate: Navigator = navigate_scene,
) -> dict[str, Any]:
    """Navigate each scene on each draw and return the record document.

    Parameters:
        paths: The scene files to navigate.
        draws: The draws to navigate, a leading part of ``SWEEP_DRAWS``.
        workers: The number of processes to spread the navigations over.  Several workers
            need a ``navigate`` function that a process can import.
        navigate: The function that navigates a scene mapping.

    Returns:
        The record: format version, commit, dirty flag, the draw list, and each scene's
        measurements.

    Raises:
        ValueError: If the checkout changed during the measurement.
    """
    state = (git_state(), diff_digest())
    tasks = [(path, index) for path in paths for index in range(len(draws))]
    task_function = functools.partial(_measure_task, navigate=navigate)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            measured = list(pool.map(task_function, tasks))
    else:
        measured = [task_function(task) for task in tasks]
    by_scene: dict[str, list[dict[str, Any]]] = {}
    for name, _, body in measured:
        by_scene.setdefault(name, []).append(body)
    scenes: dict[str, Any] = {}
    for path in paths:
        scene = load_sim_scene(path)
        rows = by_scene[scene['scene_name']]
        scenes[scene['scene_name']] = {
            'instrument': scene['instrument'],
            'scene_class': scene_class_for_path(path),
            'kind': scene_kind(scene),
            'excluded_reason': exclusion_reason(scene),
            **{key: [row[key] for row in rows] for key in ('error_px', 'sigma', 'status', 'tier')},
        }
    if (git_state(), diff_digest()) != state:
        raise ValueError('the checkout changed during the measurement; run it again')
    commit, dirty = state[0]
    return {
        'format': RECORD_FORMAT,
        'commit': commit,
        'dirty': dirty,
        'draws': [{'key': d.key, 'seed': d.seed} for d in draws],
        'scenes': scenes,
    }


def load_record(path: str | Path | FCPath) -> ValidationRecord:
    """Read a validation record and check its layout.

    Parameters:
        path: The JSON record written by the ``record`` subcommand, as a local path or a URL.

    Returns:
        The parsed record.

    Raises:
        ValueError: If the format version differs from the current one, the draws are not
            a leading part of ``SWEEP_DRAWS``, or a scene lacks one entry per draw.
    """
    path = FCPath(path)
    raw = json.loads(path.read_text())
    if raw.get('format') != RECORD_FORMAT:
        raise ValueError(f'{path}: record format {raw.get("format")!r}, expected {RECORD_FORMAT}')
    draws = tuple(SweepDraw(d['key'], d['seed']) for d in raw['draws'])
    if not draws or draws != SWEEP_DRAWS[: len(draws)]:
        raise ValueError(f'{path}: the record draws are not a leading part of SWEEP_DRAWS')
    scenes: dict[str, SceneRecord] = {}
    for name, body in raw['scenes'].items():
        columns = {key: tuple(body[key]) for key in ('error_px', 'sigma', 'status', 'tier')}
        if any(len(column) != len(draws) for column in columns.values()):
            raise ValueError(f'{path}: scene {name} does not have one entry per draw')
        scenes[name] = SceneRecord(
            instrument=body['instrument'],
            scene_class=body['scene_class'],
            kind=body['kind'],
            excluded_reason=body['excluded_reason'],
            **columns,
        )
    return ValidationRecord(
        commit=str(raw['commit']), dirty=bool(raw['dirty']), draws=draws, scenes=scenes
    )


def kind_summary(kind: str, scenes: dict[str, SceneRecord]) -> KindSummary:
    """Return the statistics of the counted scenes of one kind of content.

    Parameters:
        kind: The kind of content.
        scenes: The counted scenes of one camera that show this kind, by scene name.
    """
    pairs = [
        (name, error, sigma)
        for name, scene in scenes.items()
        for error, sigma in zip(scene.error_px, scene.sigma, strict=True)
    ]
    found = [(name, error, sigma) for name, error, sigma in pairs if error is not None]
    worst = max(found, key=lambda item: item[1]) if found else None
    return KindSummary(
        kind=kind,
        scenes=len(scenes),
        pairs=len(pairs),
        missing=len(pairs) - len(found),
        median_error_px=statistics.median(e for _, e, _ in found) if found else None,
        worst_error_px=worst[1] if worst else None,
        worst_scene=worst[0] if worst else None,
        median_sigma=(
            statistics.median(s for _, _, s in found if s is not None) if found else None
        ),
    )


def cameras(record: ValidationRecord) -> list[str]:
    """Return the cameras that have a scene in the record, sorted."""
    return sorted({scene.instrument for scene in record.scenes.values()})


def camera_summaries(record: ValidationRecord, camera: str) -> list[KindSummary]:
    """Return one summary per kind of content for the counted scenes of a camera.

    Parameters:
        record: The validation record.
        camera: The camera's ``instrument`` key.

    Returns:
        The summaries of the kinds that the camera has a counted scene of, in the order of
        :data:`KINDS`.
    """
    summaries = []
    for kind in KINDS:
        chosen = {
            name: scene
            for name, scene in record.scenes.items()
            if scene.instrument == camera and scene.kind == kind and scene.excluded_reason is None
        }
        if chosen:
            summaries.append(kind_summary(kind, chosen))
    return summaries


def _cell(value: float | None) -> str:
    """Format a statistic, or ``n/a`` when no draw gave an offset."""
    return 'n/a' if value is None else format_value(value)


def camera_tables(record: ValidationRecord, camera: str) -> str:
    """Return the RST tables of one camera.

    The first table has one row per kind of content. It is omitted when the camera lacks a
    counted scene.  A second table lists the scenes of the camera that are left out of the
    statistics, when the camera has any.

    Parameters:
        record: The validation record.
        camera: The camera's ``instrument`` key.
    """
    draws = len(record.draws)
    rows = [
        [
            summary.kind,
            str(summary.scenes),
            str(summary.missing),
            _cell(summary.median_error_px),
            _cell(summary.worst_error_px),
            summary.worst_scene or 'n/a',
            _cell(summary.median_sigma),
        ]
        for summary in camera_summaries(record, camera)
    ]
    plural = 'draw' if draws == 1 else 'draws'
    tables = []
    if rows:
        tables.append(
            rst_table(
                f'{camera}: simulated recovery error on validation scenes over {draws} {plural}',
                [
                    'Content',
                    'scenes',
                    'pairs without an offset',
                    'median error (px)',
                    'worst error (px)',
                    'worst scene',
                    'median error (sigma)',
                ],
                rows,
                widths=[14, 8, 12, 12, 12, 30, 12],
            )
        )
    left_out = [
        [name, scene.kind, scene.excluded_reason or '']
        for name, scene in sorted(record.scenes.items())
        if scene.instrument == camera and scene.excluded_reason is not None
    ]
    if left_out:
        tables.append(
            rst_table(
                f'{camera}: scenes left out of the statistics',
                ['Scene', 'Content', 'Reason'],
                left_out,
                widths=[40, 14, 30],
            )
        )
    return '\n\n'.join(tables)


def all_tables(record: ValidationRecord) -> str:
    """Return the tables of every camera in the record, one set per camera."""
    flag = ' (working tree had changes)' if record.dirty else ''
    parts = [f'.. Record made at commit {record.commit}{flag}']
    parts.extend(camera_tables(record, camera) for camera in cameras(record))
    return '\n\n'.join(parts)


def main(argv: list[str] | None = None) -> int:
    """Write a validation record or print its per-camera tables."""
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0] if __doc__ else None)
    commands = parser.add_subparsers(dest='command', required=True)
    record_parser = commands.add_parser('record', help='navigate the validation scenes')
    record_parser.add_argument('out', type=FCPath, help='the JSON record to write')
    record_parser.add_argument('--workers', type=int, default=1, help='processes to use')
    record_parser.add_argument(
        '--only', nargs='*', metavar='NAME', default=None, help='restrict to these scenes'
    )
    record_parser.add_argument(
        '--first-draws',
        type=int,
        default=len(SWEEP_DRAWS),
        metavar='N',
        help='navigate only the first N of the 24 draws',
    )
    table_parser = commands.add_parser('table', help='print the per-camera tables')
    table_parser.add_argument('record', type=FCPath, help='the JSON record from the record command')
    args = parser.parse_args(argv)
    if args.command == 'table':
        print(all_tables(load_record(args.record)))
        return 0
    paths = validation_scene_paths(SCENES_ROOT)
    if args.only is not None:
        paths = [p for p in paths if p.stem in set(args.only)]
    if not paths:
        print('No validation scene matches the request.', file=sys.stderr)
        return 1
    if not 1 <= args.first_draws <= len(SWEEP_DRAWS):
        print(f'--first-draws must be from 1 to {len(SWEEP_DRAWS)}.', file=sys.stderr)
        return 1
    document = build_record(paths, SWEEP_DRAWS[: args.first_draws], workers=args.workers)
    args.out.write_text(json.dumps(document, indent=2, sort_keys=True) + '\n')
    print(f'Wrote the record of {len(paths)} scene(s) on {args.first_draws} draw(s) to {args.out}')
    return 0


if __name__ == '__main__':
    require_checkout_package(__file__)
    raise SystemExit(main())
