"""Run the sim parameter sweeps and emit per-step JSON (Phase T3).

Invoked as ``python -m util.sim_reports.sim_sweep_runner`` from a clean
checkout.  For every spec under ``tests/integration/sim_sweeps/`` it navigates
each sweep step and writes ``tests/integration/sim_sweeps/results/<name>.json``
containing one row per value and seed: ``value``, ``seed``, ``status``,
``status_reason``, ``offset_error_px``, ``rotation_error_deg``, ``confidence``, and
``primary_technique``.  The JSON is a human-readable
diagnostic artifact (response curves), not a re-blessed regression baseline --
``test_sim_sweeps`` asserts the invariants directly.

Pass ``--dump-images DIR`` to additionally render every sweep step to a viewable
PNG under ``DIR/<sweep_name>/`` -- the frames the sweep navigates -- so the
collection of images behind a response curve can be inspected by eye.  Pass
``--only NAME`` to restrict to one sweep and ``--no-navigate`` to dump images
without running navigation or writing JSON/figures.

Pass ``--draws RECORD`` to measure instead: every raw offset sweep (the fine and wide
sweeps of each technique; the calibrated sweep is left out) is navigated on each of the 24 draws of
``tests.integration.sim_sweep.SWEEP_DRAWS``, and RECORD receives the error of every step on
every draw, with the commit and whether the working tree had changes.  The record is the
input of ``python -m util.sim_reports.sweep_accuracy``.  ``--workers N`` spreads the
(sweep, draw) navigations over N processes.  A measurement of all 24 draws navigates
about 5,000 frames.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

from filecache import FCPath
from tests.integration.checkout_guard import require_checkout_package
from tests.integration.sim_sweep import (
    SWEEP_DRAWS,
    build_sweep_params,
    is_raw_offset_sweep,
    iter_sweep_paths,
    load_sweep,
    run_sweep,
)
from util.sim_reports.sweep_accuracy import RECORD_FORMAT

from spindoctor.sim.png_export import render_scene_png

_SWEEPS_ROOT = Path(__file__).parents[2] / 'tests' / 'integration' / 'sim_sweeps'
_RESULTS_ROOT = _SWEEPS_ROOT / 'results'


def _dump_sweep_images(
    spec_name: str, steps: list[tuple[float, dict[str, Any]]], out_root: Path
) -> int:
    """Render every step of one sweep to a PNG under ``out_root/<spec_name>/``.

    Parameters:
        spec_name: The sweep name (used as the per-sweep subdirectory).
        steps: The ``(value, sim_params)`` pairs from ``build_sweep_params``.
        out_root: The image-dump root directory.

    Returns:
        The number of PNGs written.
    """
    sweep_dir = out_root / spec_name
    for index, (value, sim_params) in enumerate(steps):
        # Render what the sweep navigates (offset applied), lifting dim features
        # with a mild gamma so a crescent or a faint field stays visible.
        render_scene_png(
            sim_params,
            sweep_dir / f'{index:02d}_value_{value:g}.png',
            ignore_offset=False,
            gamma=1.4,
            upscale=2,
        )
    return len(steps)


def _navigate_draw(task: tuple[Path, int]) -> list[float | None]:
    """Navigate one sweep on one draw and return the error at each step.

    Parameters:
        task: The sweep's spec path and the index of the draw in ``SWEEP_DRAWS``.

    Returns:
        The pinned technique's error in pixels at each step, ``None`` where the
        technique gave an empty result.
    """
    sweep_path, draw_index = task
    rows = run_sweep(load_sweep(sweep_path), draw=SWEEP_DRAWS[draw_index])
    return [row.offset_error_px for row in rows]


_REPO = Path(__file__).parents[2]
"""The checkout that the records describe."""

_UNTRACKED_INPUT_DIRS = ('tests/integration/sim_scenes', 'tests/integration/sim_sweeps')
"""Directories whose untracked files are measured, so the commit cannot reproduce them."""


def _untracked_inputs() -> list[str]:
    """Return the untracked files under the scene and sweep directories, sorted."""
    listing = subprocess.run(
        ['git', 'ls-files', '-z', '--others', '--exclude-standard', '--', *_UNTRACKED_INPUT_DIRS],
        cwd=_REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return sorted(name for name in listing.split('\0') if name)


def git_state() -> tuple[str, bool]:
    """Return the current commit and whether the measured inputs differ from it.

    The inputs differ when a tracked file is changed or when an untracked file lies under
    the scene or sweep directories.
    """
    commit = subprocess.run(
        ['git', 'rev-parse', 'HEAD'], cwd=_REPO, capture_output=True, text=True, check=True
    ).stdout.strip()
    changes = subprocess.run(
        ['git', 'status', '--porcelain', '--untracked-files=no'],
        cwd=_REPO,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    return commit, bool(changes) or bool(_untracked_inputs())


def diff_digest() -> str:
    """Return a digest of the file contents that differ from the current commit.

    The digest covers the tracked changes and the untracked scene and sweep files.
    """
    diff = subprocess.run(
        ['git', 'diff', 'HEAD', '--no-color'], cwd=_REPO, capture_output=True, check=True
    ).stdout
    digest = hashlib.sha256(diff)
    for name in _untracked_inputs():
        digest.update(name.encode())
        digest.update((_REPO / name).read_bytes())
    return digest.hexdigest()


def measure_draws(sweep_paths: list[Path], *, workers: int) -> dict[str, Any]:
    """Navigate each raw offset sweep on every draw and return the record document.

    Parameters:
        sweep_paths: The sweep specs to consider; only raw offset sweeps are navigated.
        workers: The number of processes to spread the navigations over.

    Returns:
        The record: format version, commit, dirty flag, the draw list, and for each sweep
        its technique, values, and the errors indexed by draw and then step.

    Raises:
        ValueError: If a raw offset sweep replicates its points over several seeds, since
            the record holds one error per value, or if the checkout changed during the
            measurement.
    """
    state = (git_state(), diff_digest())
    specs = [load_sweep(p) for p in sweep_paths if is_raw_offset_sweep(p.stem)]
    for spec in specs:
        if spec.ensemble_seeds != 1:
            raise ValueError(
                f'{spec.path}: ensemble_seeds is {spec.ensemble_seeds}, but the record holds '
                'one error per value'
            )
    commit, dirty = state[0]
    tasks = [(spec.path, index) for spec in specs for index in range(len(SWEEP_DRAWS))]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_navigate_draw, tasks))
    if (git_state(), diff_digest()) != state:
        raise ValueError('the checkout changed during the measurement; run it again')
    sweeps: dict[str, Any] = {}
    for position, spec in enumerate(specs):
        start = position * len(SWEEP_DRAWS)
        sweeps[spec.sweep_name] = {
            'technique': spec.technique,
            'values': list(spec.values),
            'errors': results[start : start + len(SWEEP_DRAWS)],
        }
    return {
        'format': RECORD_FORMAT,
        'commit': commit,
        'dirty': dirty,
        'draws': [{'key': d.key, 'seed': d.seed} for d in SWEEP_DRAWS],
        'sweeps': sweeps,
    }


def main(argv: list[str] | None = None) -> int:
    """Render + navigate every sweep, write its per-step JSON, and plot figures."""
    parser = argparse.ArgumentParser(description='Run the sim parameter sweeps.')
    parser.add_argument(
        '--dump-images',
        metavar='DIR',
        type=Path,
        default=None,
        help='also render every sweep step to a viewable PNG under DIR/<sweep_name>/',
    )
    parser.add_argument(
        '--only',
        metavar='NAME',
        default=None,
        help='restrict to the sweep whose name (filename stem) is NAME',
    )
    parser.add_argument(
        '--no-navigate',
        action='store_true',
        help='only dump images (skip navigation, JSON, and figures)',
    )
    parser.add_argument(
        '--draws',
        metavar='RECORD',
        type=FCPath,
        default=None,
        help='navigate the raw offset sweeps on all 24 draws and write the errors to RECORD',
    )
    parser.add_argument(
        '--workers',
        metavar='N',
        type=int,
        default=1,
        help='processes to spread the --draws navigations over',
    )
    args = parser.parse_args(argv)

    sweep_paths = iter_sweep_paths(_SWEEPS_ROOT)
    if args.only is not None:
        sweep_paths = [p for p in sweep_paths if p.stem == args.only]
    if not sweep_paths:
        print('No sweeps found; nothing to do.', file=sys.stderr)
        return 1

    if args.draws is not None:
        document = measure_draws(sweep_paths, workers=args.workers)
        args.draws.write_text(json.dumps(document, indent=2, sort_keys=True) + '\n')
        print(f'Wrote the draw record for {len(document["sweeps"])} sweep(s) to {args.draws}')
        return 0

    if args.dump_images is not None:
        total = 0
        for sweep_path in sweep_paths:
            spec = load_sweep(sweep_path)
            total += _dump_sweep_images(spec.sweep_name, build_sweep_params(spec), args.dump_images)
        print(f'Wrote {total} sweep image(s) to {args.dump_images}')

    if args.no_navigate:
        return 0

    _RESULTS_ROOT.mkdir(exist_ok=True)
    for sweep_path in sweep_paths:
        spec = load_sweep(sweep_path)
        rows = run_sweep(spec)
        document = {
            'sweep_name': spec.sweep_name,
            'base_scene': str(spec.base_scene.relative_to(_SWEEPS_ROOT.parent / 'sim_scenes')),
            'parameters': list(spec.parameters),
            'rows': [asdict(row) for row in rows],
        }
        out_path = _RESULTS_ROOT / f'{spec.sweep_name}.json'
        out_path.write_text(json.dumps(document, indent=2, sort_keys=True) + '\n')
        techniques = [row.primary_technique for row in rows]
        print(f'{spec.sweep_name}: {len(spec.values)} steps -> {techniques}')
    print(f'Wrote {len(sweep_paths)} sweep result(s) to {_RESULTS_ROOT}')
    try:
        from util.sim_reports.sim_sweep_plots import generate_plots
    except ImportError:
        print('matplotlib not available; skipping figures.', file=sys.stderr)
        return 0
    figures = generate_plots()
    print(f'Wrote {len(figures)} figure(s) to {figures[0].parent if figures else "(none)"}')
    return 0


if __name__ == '__main__':
    require_checkout_package(__file__)
    raise SystemExit(main())
