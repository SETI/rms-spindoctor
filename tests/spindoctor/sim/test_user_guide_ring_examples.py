"""The ring examples in the simulated-images user guide validate as written."""

from __future__ import annotations

import re
import textwrap
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from ruamel.yaml import YAML
from tests.spindoctor.sim.scenes import frame_scene

from spindoctor.sim.render.driver import render_scene
from spindoctor.sim.scene.validate import validate_sim_params

_GUIDE = (
    Path(__file__).resolve().parents[3] / 'docs' / 'user_guide' / 'user_guide_simulated_images.rst'
)
_BLOCK = re.compile(r'\.\. code-block:: yaml\n\n((?:   .*\n|\n)+)')


def _ring_examples() -> list[dict[str, Any]]:
    """Every YAML example in the guide that has a ``ring_system`` section."""
    blocks = [YAML(typ='safe').load(textwrap.dedent(b)) for b in _BLOCK.findall(_GUIDE.read_text())]
    return [b for b in blocks if isinstance(b, dict) and 'ring_system' in b]


def test_guide_has_ring_examples() -> None:
    """The extraction finds the guide's ring examples."""
    assert len(_ring_examples()) >= 3


@pytest.mark.parametrize('example', _ring_examples())
def test_ring_example_validates(example: dict[str, Any]) -> None:
    """A ring example, with the scene header it leaves to the scene file, is valid."""
    scene = frame_scene(size=256, **example)
    assert validate_sim_params(scene) == scene


@pytest.mark.parametrize('example', _ring_examples())
def test_ring_example_renders(example: dict[str, Any]) -> None:
    """A ring example renders to a finite image with the scene header it leaves to the file."""
    image, _ = render_scene(frame_scene(size=256, **example))
    assert np.isfinite(image).all()
