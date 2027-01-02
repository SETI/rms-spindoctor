"""The render check shared by the ``test_render_diffs_<part>.py`` modules.

Rendering every catalog scene takes several minutes, and ``--dist=loadfile`` gives one
module to one worker.  The scene classes are split into the parts of
:data:`RENDER_DIFF_PARTS`, each part is checked by its own thin module, and every
module builds its test with :func:`render_check`.  The parts are balanced by the
measured time to render each scene class.  ``test_render_diffs.py`` checks that the
parts hold every scene class exactly once.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from spindoctor.sim.png_export import stretch_to_uint8
from spindoctor.sim.render.driver import render_scene
from spindoctor.sim.scene.io import iter_scene_paths, load_sim_scene
from spindoctor.support.types import NDArrayUint8Type
from tests.integration.render_contact_sheet import encode_current_png

SCENES_ROOT = Path(__file__).parent / 'sim_scenes'
RENDER_DIFFS_DIR = Path(__file__).parent / 'render_diffs'
CURRENT_DIR = RENDER_DIFFS_DIR / 'current'
REGEN_COMMAND = 'python -m tests.integration.render_contact_sheet'

# The scene classes each ``test_render_diffs_<part>.py`` renders.  The comment on a part
# gives its render time, scaled from the time measured for each directory.
RENDER_DIFF_PARTS: dict[str, tuple[str, ...]] = {
    # About 115 s in CI (scaled from 156 s measured here).
    '1': ('dense_rings',),
    # About 114 s in CI (scaled from 154 s measured here).
    '2': (
        'full_frame_cameras',
        'model_mismatch',
        'atmosphere',
        'regression',
    ),
    # About 130 s in CI (scaled from 176 s measured here).
    '3': (
        'mixed_defects',
        'camera_roll',
    ),
    # About 121 s in CI (scaled from 163 s measured here).
    '4': (
        'mixed_content',
        'algorithmic_invariants',
        'artifact_sweep',
        'expected_fail',
        'multi_body_geometry',
        'mutual_event',
        'noise_sweep',
        'phase_sweep_irregular_body',
        'phase_sweep_regular_body',
        'range_sweep',
        'ring_system',
        'smear_sweep',
        'star_confounder',
    ),
    # About 268 s in CI (scaled from 362 s measured here).  The large_bodies directory
    # is the slowest to render, because its discs are up to 1,601 px across, so it has a
    # part of its own.
    '5': ('large_bodies',),
}


def _decode_png(path: Path) -> NDArrayUint8Type:
    """The grayscale pixels of a committed PNG."""
    with Image.open(path) as image:
        return np.asarray(image.convert('L'), dtype=np.uint8)


def _mismatch(committed_path: Path, fresh: NDArrayUint8Type) -> str | None:
    """How a committed render differs from a fresh one, or None when they are equal.

    Parameters:
        committed_path: The committed ``current/`` PNG, which may be missing.
        fresh: The fresh render, stretched to display levels.

    Returns:
        None when the decoded PNG equals the fresh render pixel for pixel.  Otherwise
        a short description: that the PNG is missing, that the dimensions differ, or
        how many pixels differ and by how many display levels at most.
    """
    if not committed_path.is_file():
        return 'no committed PNG'
    committed = _decode_png(committed_path)
    if committed.shape != fresh.shape:
        return f'committed {committed.shape}, fresh {fresh.shape}'
    diff = np.abs(committed.astype(np.int16) - fresh.astype(np.int16))
    differing = int(np.count_nonzero(diff))
    if differing == 0:
        return None
    return f'{differing} of {diff.size} pixels differ, by up to {int(diff.max())} levels'


def part_for_module(module_file: str) -> str:
    """The part a ``test_render_diffs_<part>.py`` module checks, from its file name.

    Parameters:
        module_file: The module's ``__file__``.

    Returns:
        The part name, the key of :data:`RENDER_DIFF_PARTS`.

    Raises:
        ValueError: If the file name has no listed part.
    """
    stem = Path(module_file).stem
    prefix = 'test_render_diffs_'
    part = stem.removeprefix(prefix)
    if not stem.startswith(prefix) or part not in RENDER_DIFF_PARTS:
        raise ValueError(f'{Path(module_file).name}: {part!r} is not in RENDER_DIFF_PARTS')
    return part


def render_check(module_file: str) -> Callable[[pytest.TempPathFactory], None]:
    """Build the render test of one ``test_render_diffs_<part>.py`` module.

    Parameters:
        module_file: The module's ``__file__``, which gives the part to check.

    Returns:
        A test function that module binds to ``test_every_scene_has_a_current_render``.
    """
    part = part_for_module(module_file)

    def test_every_scene_has_a_current_render(tmp_path_factory: pytest.TempPathFactory) -> None:
        """Every scene of the part has a committed ``current/`` PNG equal to a fresh render.

        A missing or stale PNG means a scene (or a rendering change) landed
        without regenerating the review artifacts; rerun the generator and
        review the sheet before committing.  Each stale scene's fresh render is
        written to a ``sim_render_diffs`` temporary directory, which CI uploads
        when the test fails.
        """
        fresh_dir = tmp_path_factory.mktemp('sim_render_diffs')
        stale: list[str] = []
        examined = 0
        paths = [
            path
            for path in iter_scene_paths(SCENES_ROOT)
            if path.parent.name in RENDER_DIFF_PARTS[part]
        ]
        for path in paths:
            examined += 1
            img, _ = render_scene(load_sim_scene(path))
            fresh = stretch_to_uint8(img)
            mismatch = _mismatch(CURRENT_DIR / f'{path.stem}.png', fresh)
            if mismatch is not None:
                stale.append(f'{path.stem}: {mismatch}')
                (fresh_dir / f'{path.stem}.png').write_bytes(encode_current_png(fresh))
        assert examined > 0, 'no scenes were examined; the catalog is empty or unreachable'
        assert not stale, (
            f'{len(stale)} committed current render(s) missing or no longer matching a '
            f'fresh render: {stale}; the fresh renders are in {fresh_dir}.  Regenerate '
            f'with `{REGEN_COMMAND}` and review the sheets before committing'
        )

    return test_every_scene_has_a_current_render
