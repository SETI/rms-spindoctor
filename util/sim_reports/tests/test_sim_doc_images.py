"""Staleness guard for the committed documentation-gallery images.

The gallery PNGs under ``docs/dev_guide/_sim_images/`` and
``docs/simulator_report/_scene_images/`` are committed Sphinx assets written
by ``python -m util.sim_reports.sim_doc_images``; any change that alters
rendered output must regenerate them in the same change.  This module
enforces that rule mechanically: it regenerates every gallery image into a
temporary directory and asserts each committed PNG matches its fresh
counterpart, failing with the list of stale files and the regeneration command
to run.  A match is byte-identical, or the same size with no pixel channel
differing by more than one gray level on at most 2% of the pixels; that
tolerance absorbs the rounding that differs between platforms in the
shadowed-ring image, and any larger change is stale.

Regenerating both galleries renders a few dozen small frames, so the module
is ``@pytest.mark.integration`` -- the deliberate tier, not the fast unit
suite.  Everything renders in-process (no holdings or SPICE), so it is also
``@pytest.mark.sim_integration``, which CI runs: the CI test job collects the
test directories under ``util/`` along with ``tests/`` and applies the same
marker filter to both.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from util.sim_reports import sim_doc_images

pytestmark = [pytest.mark.integration, pytest.mark.sim_integration]

_DOCS = Path(__file__).parents[3] / 'docs'
# Committed gallery directory per gallery key; the keys index the freshly
# regenerated directories the fixture returns.
_COMMITTED_DIRS: dict[str, Path] = {
    'dev_guide': _DOCS / 'dev_guide' / '_sim_images',
    'report': _DOCS / 'simulator_report' / '_scene_images',
}
# Platform rounding moves a few pixels by one gray level; anything beyond this is a changed render.
_MAX_ROUNDING_LEVELS = 1
_MAX_ROUNDING_FRACTION = 0.02
_REGEN_COMMAND = 'python -m util.sim_reports.sim_doc_images'


@pytest.fixture(scope='module')
def regenerated_dirs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Regenerate both galleries once into temporary directories."""
    root = tmp_path_factory.mktemp('sim_doc_images')
    dirs = {'dev_guide': root / 'dev_guide', 'report': root / 'report'}
    sim_doc_images.generate(gui_dir=dirs['dev_guide'], report_dir=dirs['report'])
    return dirs


def _pixel_difference(committed: Path, fresh: Path) -> tuple[str, bool]:
    """Compare a committed image with its fresh render.

    Returns a description for a message, giving the count of differing pixels and the
    largest per-channel difference so a last-bit change reads differently from a changed
    scene, and whether the difference is within the rounding tolerance.
    """
    if not committed.is_file():
        return 'not committed', False
    with Image.open(committed) as old_image, Image.open(fresh) as new_image:
        old_pixels = np.asarray(old_image, dtype=np.int32)
        new_pixels = np.asarray(new_image, dtype=np.int32)
    if old_pixels.shape != new_pixels.shape:
        return f'shape {old_pixels.shape} != {new_pixels.shape}', False
    diff = np.abs(old_pixels - new_pixels)
    if diff.ndim == 3:
        diff = diff.max(axis=2)
    count = int(np.count_nonzero(diff))
    largest = int(diff.max())
    within = largest <= _MAX_ROUNDING_LEVELS and count <= _MAX_ROUNDING_FRACTION * diff.size
    return f'{count} of {diff.size} pixels differ, by up to {largest}', within


def test_committed_gallery_images_are_current(regenerated_dirs: dict[str, Path]) -> None:
    """Every committed gallery PNG matches a fresh render, within the rounding tolerance.

    A mismatch means a rendering change landed without regenerating the
    committed galleries; rerun the generator and review the image diff.
    """
    stale: list[str] = []
    # Counted per gallery rather than in total: a total covers for a gallery
    # that produced nothing, and every committed image in that gallery would
    # then go unchallenged rather than being reported stale.
    empty: list[str] = []
    for gallery, fresh_dir in regenerated_dirs.items():
        committed_dir = _COMMITTED_DIRS[gallery]
        fresh_images = sorted(fresh_dir.glob('*.png'))
        if not fresh_images:
            empty.append(gallery)
        for fresh in fresh_images:
            committed = committed_dir / fresh.name
            if committed.is_file() and committed.read_bytes() == fresh.read_bytes():
                continue
            description, within_tolerance = _pixel_difference(committed, fresh)
            if not within_tolerance:
                name = str(committed.relative_to(_DOCS.parent))
                stale.append(f'{name} ({description})')
    assert not empty, f'the generator produced no images for gallery/galleries: {empty}'
    assert not stale, (
        f'{len(stale)} committed doc image(s) no longer match a fresh render: '
        f'{stale}; regenerate with `{_REGEN_COMMAND}` and review the diff before committing'
    )


def test_no_orphaned_committed_gallery_images(regenerated_dirs: dict[str, Path]) -> None:
    """No committed gallery PNG has lost its generator definition.

    A committed PNG the generator no longer writes would sit stale forever;
    delete it (or restore its gallery entry) when this fails.
    """
    orphans: list[str] = []
    for gallery, fresh_dir in regenerated_dirs.items():
        fresh_names = {p.name for p in fresh_dir.glob('*.png')}
        for committed in sorted(_COMMITTED_DIRS[gallery].glob('*.png')):
            if committed.name not in fresh_names:
                orphans.append(str(committed.relative_to(_DOCS.parent)))
    assert not orphans, (
        f'committed doc image(s) with no generator definition: {orphans}; '
        f'delete them or restore their entries in util/sim_reports/sim_doc_images.py'
    )
