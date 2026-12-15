"""Tests of the galactic latitude of the sky-count law in a simulated scene."""

from pathlib import Path

import numpy as np
import pytest
from tests.spindoctor.sim.scenes import frame_scene

from spindoctor.sim.render.driver import render_scene
from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.io import load_sim_scene
from spindoctor.sim.scene.truth_sky import SkyCounts, sky_counts_law


def _latitude_scene_head(name: str) -> str:
    """The header of a 64 by 64 scene file whose stem is ``name``."""
    return (
        f'schema_version: 2\nscene_name: {name}\ninstrument: coiss_nac\n'
        'size_v: 64\nsize_u: 64\nrandom_seed: 1\n'
    )


@pytest.mark.parametrize('latitude', [0.0, 5.0, 20.0, 45.0, 90.0])
def test_galactic_latitude_gives_the_count_laws_a_and_b(latitude: float) -> None:
    """A scene that sets galactic_latitude_deg draws from the law at that latitude."""
    sky = SkyCounts(galactic_latitude_deg=latitude)
    assert sky.count_law() == sky_counts_law(latitude)


def test_a_sky_without_a_latitude_or_a_law_uses_the_default_latitude() -> None:
    """A sky that leaves out the latitude, a, and b gets the law at 30 degrees."""
    assert SkyCounts().count_law() == sky_counts_law(30.0)


def test_a_sky_that_sets_a_and_b_keeps_them() -> None:
    """A sky that sets a and b draws from them."""
    assert SkyCounts(a=-1.5, b=0.34).count_law() == (-1.5, 0.34)


def test_the_latitude_law_renders_the_same_frame_as_its_a_and_b() -> None:
    """A latitude and the law's own a and b at it render bit-identical frames."""
    a, b = sky_counts_law(45.0)
    by_latitude = frame_scene(sky_counts={'galactic_latitude_deg': 45.0, 'density_factor': 300.0})
    by_law = frame_scene(sky_counts={'a': a, 'b': b, 'density_factor': 300.0})
    assert np.array_equal(
        render_scene(by_latitude, source='latitude')[0], render_scene(by_law, source='law')[0]
    )


@pytest.mark.parametrize('key', ['a', 'b'])
def test_a_latitude_with_a_count_law_key_is_refused(tmp_path: Path, key: str) -> None:
    """A scene that sets galactic_latitude_deg and a or b is refused, with the fix."""
    path = tmp_path / 'both.yaml'
    path.write_text(
        _latitude_scene_head('both') + f'sky_counts: {{galactic_latitude_deg: 30.0, {key}: 0.3}}\n'
    )
    with pytest.raises(SimSceneValidationError, match=f'sets it or {key}, not both'):
        load_sim_scene(path)


@pytest.mark.parametrize('latitude', ['-1.0', '90.5'])
def test_a_latitude_outside_0_to_90_is_refused(tmp_path: Path, latitude: str) -> None:
    """A galactic latitude below 0 or above 90 degrees is refused."""
    path = tmp_path / 'range.yaml'
    path.write_text(
        _latitude_scene_head('range') + f'sky_counts: {{galactic_latitude_deg: {latitude}}}\n'
    )
    with pytest.raises(SimSceneValidationError, match='galactic_latitude_deg'):
        load_sim_scene(path)
