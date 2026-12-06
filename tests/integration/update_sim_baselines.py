"""Regenerate the simulator regression baselines.

Invoke from a project checkout::

    python -m tests.integration.update_sim_baselines

For each scene in the catalog (``tests/integration/sim_scenes/``) this renders,
navigates, and writes the outcome, offsets and confidence unrounded, to
``tests/integration/sim_baselines/<scene_name>.json``.  A scene's file is written
only when it has no baseline yet or when the fresh outcome differs from the committed
one beyond the tolerances of :mod:`tests.integration.sim_baseline`; a scene that moved
only within tolerance keeps its committed file byte for byte, so a regeneration
touches only the scenes that really changed.  ``--force`` rewrites every file.  Each
rewritten scene is printed with the reason.  Run it whenever a deliberate change to
the sim or the navigator shifts a scene's outcome, then review the diff before
committing -- the baselines are tripwires, so an unexpected diff is a regression to
investigate, not to bless blindly.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from spindoctor.sim.scene.io import iter_scene_paths, load_sim_scene
from tests.integration.checkout_guard import require_checkout_package
from tests.integration.sim_baseline import (
    SimBaseline,
    baseline_for_scene,
    baseline_mismatches,
    load_sim_baseline,
    sim_baseline_path,
)

_SCENES_ROOT = Path(__file__).parent / 'sim_scenes'
_BASELINES_DIR = Path(__file__).parent / 'sim_baselines'


def rewrite_reason(out_path: Path, fresh: SimBaseline, *, force: bool = False) -> str | None:
    """Say why a scene's baseline file needs writing, or return None to leave it alone.

    Parameters:
        out_path: The scene's baseline path, which may not exist.
        fresh: The outcome of a fresh render and navigation.
        force: When true, every file is written.

    Returns:
        The reason to write the file, or None when the committed file matches the fresh
        outcome within the tolerances of :func:`baseline_mismatches`.
    """
    if force:
        return 'forced'
    if not out_path.exists():
        return 'no baseline yet'
    problems = baseline_mismatches(load_sim_baseline(out_path), fresh)
    if not problems:
        return None
    return '; '.join(problems)


def main(argv: Sequence[str] | None = None) -> int:
    """Render + navigate every catalog scene and write the baselines that changed."""
    parser = argparse.ArgumentParser(description='Regenerate the simulator baselines.')
    parser.add_argument(
        '--force',
        action='store_true',
        help='rewrite every baseline file, even one that moved only within tolerance',
    )
    args = parser.parse_args(argv)
    _BASELINES_DIR.mkdir(exist_ok=True)
    scene_paths = iter_scene_paths(_SCENES_ROOT)
    if not scene_paths:
        print('No scenes found; nothing to do.', file=sys.stderr)
        return 1
    rewritten = 0
    for scene_path in scene_paths:
        scene = load_sim_scene(scene_path)
        baseline = baseline_for_scene(scene)
        scene_name = scene['scene_name']
        out_path = sim_baseline_path(_BASELINES_DIR, scene_name)
        reason = rewrite_reason(out_path, baseline, force=args.force)
        if reason is None:
            continue
        out_path.write_text(baseline.to_json())
        rewritten += 1
        print(f'{scene_name}: rewritten ({reason})')
    print(
        f'Wrote {rewritten} of {len(scene_paths)} baseline(s) to {_BASELINES_DIR}; '
        f'{len(scene_paths) - rewritten} within tolerance left unchanged'
    )
    return 0


if __name__ == '__main__':
    require_checkout_package(__file__)
    raise SystemExit(main())
