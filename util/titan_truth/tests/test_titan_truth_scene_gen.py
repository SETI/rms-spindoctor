"""Tests for the Titan truth campaign scene generator."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from spindoctor.sim.scene.validate import validate_sim_params

_SCENE_GEN_PATH = Path(__file__).resolve().parents[1] / 'scene_gen.py'
_SPEC = importlib.util.spec_from_file_location('titan_truth_scene_gen', _SCENE_GEN_PATH)
assert _SPEC is not None
assert _SPEC.loader is not None
scene_gen = importlib.util.module_from_spec(_SPEC)
sys.modules['titan_truth_scene_gen'] = scene_gen
_SPEC.loader.exec_module(scene_gen)

_SEED = 20261224


@pytest.mark.parametrize('family', scene_gen.FAMILIES)
def test_every_family_generates_scenes_the_simulator_accepts(family: str) -> None:
    """Each family's scenes pass the scene validator, which refuses a pixel length."""
    for scene_id, params in scene_gen.generate_scenes(family, 6, campaign_seed=_SEED):
        validate_sim_params(params, source=scene_id)


def test_a_cloud_blob_sigma_is_its_pixel_size_at_the_bodys_scale() -> None:
    """A cloud's sigma in km is under the solid radius's 0.20 fraction, in km."""
    for _, params in scene_gen.generate_scenes('clouds', 6, campaign_seed=_SEED):
        body = params['bodies'][0]
        for blob in body['atmosphere']['cloud_blobs']:
            assert blob['sigma_km'] <= 0.20 * body['semi_a_km']
