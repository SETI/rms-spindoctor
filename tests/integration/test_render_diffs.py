"""Currency guard for the committed render-diff review artifacts.

``tests/integration/render_diffs/`` is a standing review artifact (see
``tests/integration/render_contact_sheet.py``): one committed
``current/<scene>.png`` per catalog scene and one ``sheet_<class>.png`` per
scene class.  This module enforces the regeneration rule mechanically; the
galleries of the documentation are guarded the same way by
``util/sim_reports/tests/test_sim_doc_images.py``:

* Every catalog scene's committed ``current/`` PNG, decoded, must equal a fresh
  render stretched through the generator's own path, pixel for pixel, and no
  ``current/`` PNG may outlive its scene.  The decoded pixels are compared, never
  the file bytes, so a change in the PNG encoder does not fail the check.  The
  render comparison is split by scene directory over the
  ``test_render_diffs_<part>.py`` modules, which
  :mod:`tests.integration.render_diff_check` builds, so that ``--dist=loadfile`` can
  run the parts on different workers.  This module checks that the parts hold every
  scene directory once.
* Every scene class present in the catalog must have a committed sheet, and
  no sheet may outlive its class.

Noisy scenes are compared exactly too.  On the same NumPy a render reproduces
exactly.  The detector draws each pixel's noise from that pixel's own random values,
so a last-bit change in a pixel's mean changes that pixel's noise with a chance of
about 1e-13.  When NumPy changes a random stream, the noise moves, and so do the star
counts, the star positions, the cosmic rays, and the hot pixels.  That fails this
check, the gallery check, and the simulator baselines alike, and all three are
regenerated then, as they are after a deliberate change to what a scene renders.

The sheets are checked for presence and coverage only, never for pixel
identity: a sheet's pixels legitimately encode the *previous* baseline's
before-panels (they show the last reviewed transition, which a fresh
regeneration would erase), and its text labels rasterize through PIL's
``ImageDraw`` default font, whose output is environment-dependent.  The
per-scene ``current/`` PNGs carry none of that -- they are pure stretched
renders.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from spindoctor.sim.scene.io import iter_scene_paths, scene_class_for_path
from tests.integration.render_diff_check import (
    CURRENT_DIR,
    REGEN_COMMAND,
    RENDER_DIFF_PARTS,
    RENDER_DIFFS_DIR,
    SCENES_ROOT,
)

pytestmark = [pytest.mark.integration, pytest.mark.sim_integration]

_HERE = Path(__file__).parent


def _scene_paths() -> list[Path]:
    """Every catalog scene path (the enforcement domain)."""
    return iter_scene_paths(SCENES_ROOT)


def test_the_scene_catalog_is_not_empty() -> None:
    """The catalog these checks iterate actually contains scenes.

    Every check here reports what it found wrong while walking the catalog, so
    a catalog that yields nothing satisfies several of them without examining
    anything.  A moved or renamed scene root would otherwise turn the render
    guards off silently rather than failing.
    """
    assert _scene_paths() != []


def test_no_orphaned_current_renders() -> None:
    """No committed ``current/`` PNG has lost its catalog scene."""
    scene_names = {path.stem for path in _scene_paths()}
    orphans = sorted(png.name for png in CURRENT_DIR.glob('*.png') if png.stem not in scene_names)
    assert not orphans, (
        f'committed current render(s) with no catalog scene: {orphans}; delete them '
        f'(or restore their scenes) and regenerate with `{REGEN_COMMAND}`'
    )


def test_every_scene_class_has_a_sheet() -> None:
    """Every scene class in the catalog has a committed contact sheet.

    Sheet presence and class coverage are the enforced invariants; sheet
    bytes are not compared (see the module docstring for why byte identity
    is not meaningful for sheets).
    """
    classes = {scene_class_for_path(path) for path in _scene_paths()}
    assert classes, 'no scene classes were found; the catalog is empty or unreachable'
    missing = sorted(
        scene_class
        for scene_class in classes
        if not (RENDER_DIFFS_DIR / f'sheet_{scene_class}.png').is_file()
    )
    assert not missing, (
        f'scene class(es) with no committed contact sheet: {missing}; regenerate '
        f'with `{REGEN_COMMAND}`'
    )


def test_no_orphaned_sheets() -> None:
    """No committed sheet has lost its scene class."""
    classes = {scene_class_for_path(path) for path in _scene_paths()}
    orphans = sorted(
        sheet.name
        for sheet in RENDER_DIFFS_DIR.glob('sheet_*.png')
        if sheet.stem.removeprefix('sheet_') not in classes
    )
    assert not orphans, (
        f'committed sheet(s) with no catalog scene class: {orphans}; delete them '
        f'(or restore their scenes) and regenerate with `{REGEN_COMMAND}`'
    )


def test_the_render_check_files_cover_every_scene_directory_once() -> None:
    """The parts of the render check hold every scene directory exactly once.

    Each part has a ``test_render_diffs_<part>.py`` module that renders its scene
    directories.  A directory left out of every part would never be rendered, and a
    directory in two parts would be rendered twice.
    """
    listed = [name for classes in RENDER_DIFF_PARTS.values() for name in classes]
    directories = sorted(path.name for path in SCENES_ROOT.iterdir() if path.is_dir())
    assert sorted(listed) == directories
    for part in RENDER_DIFF_PARTS:
        assert (_HERE / f'test_render_diffs_{part}.py').is_file(), part
    modules = sorted(path.name for path in _HERE.glob('test_render_diffs_*.py'))
    assert modules == sorted(f'test_render_diffs_{part}.py' for part in RENDER_DIFF_PARTS)
