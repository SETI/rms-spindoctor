"""End-to-end navigation of simulated images.

Renders a sim scene into an ObsSim, builds its models, runs the orchestrator,
and checks the navigator succeeds and recovers a planted offset.  Everything is
in-process (no holdings or SPICE), so this runs in the default suite -- it is the
first rung of the planted-offset algorithmic-invariant layer (Phase T4).
"""

import dataclasses
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from spindoctor.nav_model import build_models_for_obs
from spindoctor.nav_orchestrator import NavOrchestrator
from spindoctor.nav_orchestrator import orchestrator as orchestrator_module
from spindoctor.obs.obs_inst_sim import ObsSim
from spindoctor.sim.instruments.resolvers import resolve_frame_rad_per_px
from spindoctor.sim.scene.io import load_sim_scene


def _disc_scene(*, offset_v: float = 0.0, offset_u: float = 0.0) -> dict[str, Any]:
    """A clean centered disc scene with an optional planted offset."""
    return {
        'size_v': 128,
        'size_u': 128,
        'instrument': 'coiss_nac',
        'random_seed': 42,
        'offset_v': offset_v,
        'offset_u': offset_u,
        'bodies': [
            {
                'name': 'RHEA',
                'center_v': 64.0,
                'center_u': 64.0,
                'semi_a_km': 43.0,
                'semi_b_km': 43.0,
                'semi_c_km': 43.0,
                'range_km': 1.0 / resolve_frame_rad_per_px('coiss_nac', 1),
            }
        ],
        'sun': {'illumination_angle': 18.0, 'phase_angle': 30.0},
    }


def _navigate(scene: dict[str, Any]) -> Any:
    obs = ObsSim.from_file('/tmp/nav.json', sim_params=scene)
    orchestrator = NavOrchestrator(
        build_models_for_obs(obs), config=obs.config, only_models='*', only_techniques='*'
    )
    return orchestrator.navigate(obs)


def test_sim_body_navigates_successfully() -> None:
    """A clean sim body frame navigates to a success status."""
    result = _navigate(_disc_scene())
    assert result.status == 'success'


def test_sim_navigation_classifies_clean() -> None:
    """The bias pedestal keeps the dark sky from reading as missing data."""
    result = _navigate(_disc_scene())
    assert result.image_classifier.image_class == 'clean'


def test_sim_recovers_planted_offset_v() -> None:
    """The navigator recovers the planted v offset within tolerance."""
    result = _navigate(_disc_scene(offset_v=3.0, offset_u=-2.0))
    assert result.offset_px is not None
    assert abs(result.offset_px[0] - 3.0) < 1.0


def test_sim_recovers_planted_offset_u() -> None:
    """The navigator recovers the planted u offset within tolerance."""
    result = _navigate(_disc_scene(offset_v=3.0, offset_u=-2.0))
    assert result.offset_px is not None
    assert abs(result.offset_px[1] - (-2.0)) < 1.0


# ---- no result depends on the value of an unread pixel ----

_SCENES_DIR = Path(__file__).parent / 'sim_scenes'


def _catalog_scene(relative: str) -> dict[str, Any]:
    """Return the catalog scene at ``relative`` under ``sim_scenes`` without its expectations."""
    scene = load_sim_scene(_SCENES_DIR / relative)
    scene.pop('expected', None)
    return scene


def _disc_with_losses() -> dict[str, Any]:
    """A disc with lost lines and a per-pixel missing-data rate."""
    scene = _catalog_scene('artifact_sweep/disc_structured_loss.yaml')
    scene['detector'] = {**scene['detector'], 'missing_data_rate': 0.02}
    return scene


def _summed_disc() -> dict[str, Any]:
    """A disc in 2x2 summed mode, whose first and last columns the navigator does not read."""
    scene = _catalog_scene('artifact_sweep/disc_structured_loss.yaml')
    scene['detector'] = {**scene['detector'], 'binning': 2}
    return scene


def _ring_with_lost_lines() -> dict[str, Any]:
    """A ring scene with lost lines."""
    scene = _catalog_scene('ring_system/mmode_ringlet.yaml')
    scene['artifacts'] = {**scene['artifacts'], 'missing_lines': {'expected_events': 8.0}}
    return scene


_UNREAD_SCENES = {
    'disc': _disc_with_losses,
    'star_field': lambda: _catalog_scene('artifact_sweep/star_field_structured_loss.yaml'),
    'ring': _ring_with_lost_lines,
    'summed_disc': _summed_disc,
}


def _same(first: Any, second: Any) -> bool:
    """Return whether two results hold identical values, comparing arrays exactly."""
    if isinstance(first, np.ndarray) or isinstance(second, np.ndarray):
        return bool(np.array_equal(first, second, equal_nan=True))
    if dataclasses.is_dataclass(first) and not isinstance(first, type):
        return type(first) is type(second) and all(
            _same(getattr(first, f.name), getattr(second, f.name))
            for f in dataclasses.fields(first)
        )
    if isinstance(first, (list, tuple)):
        return (
            type(first) is type(second)
            and len(first) == len(second)
            and all(_same(a, b) for a, b in zip(first, second, strict=True))
        )
    if isinstance(first, dict):
        return first.keys() == second.keys() and all(_same(v, second[k]) for k, v in first.items())
    if isinstance(first, float) and math.isnan(first):
        return isinstance(second, float) and math.isnan(second)
    return bool(first == second)


def _garbled(read_image: Any, values: str) -> Any:
    """Return a ``read_image`` that puts garbage at every unread pixel."""

    def read(obs: Any) -> Any:
        clean = read_image(obs)
        assert clean.unread.any()
        rng = np.random.default_rng(3)
        garbage = {
            'normal': rng.normal(0.0, 1.0e6, clean.raw_image.shape),
            'high': np.full(clean.raw_image.shape, 1.0e12),
            'low': np.full(clean.raw_image.shape, -1.0e12),
            'nan': np.full(clean.raw_image.shape, np.nan),
        }[values]
        return dataclasses.replace(
            clean, raw_image=np.where(clean.unread, garbage, clean.raw_image)
        )

    return read


@pytest.mark.parametrize('scene_name', list(_UNREAD_SCENES))
def test_no_navigation_result_depends_on_the_value_of_an_unread_pixel(
    scene_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Garbage at every unread pixel leaves the result and every technique's result identical."""
    scene = _UNREAD_SCENES[scene_name]()
    clean = _navigate(scene)
    # The ring scene's clean result is conflicted, so require techniques to have run.
    assert clean.offset_px is not None
    assert clean.per_technique
    for values in ('normal', 'high', 'low', 'nan'):
        with monkeypatch.context() as patch:
            patch.setattr(
                orchestrator_module,
                'read_image',
                _garbled(orchestrator_module.read_image, values),
            )
            garbled = _navigate(scene)
        for name in (
            'status',
            'offset_px',
            'sigma_px',
            'confidence_rank',
            'confidence',
            'status_reason',
            'rotation_rad',
            'matched_star_count',
            'excluded_from_consensus',
            'consensus_techniques',
            'feature_inventory',
            'image_classifier',
        ):
            assert _same(getattr(clean, name), getattr(garbled, name)), (scene_name, values, name)
        assert len(clean.per_technique) == len(garbled.per_technique)
        for ours, theirs in zip(clean.per_technique, garbled.per_technique, strict=True):
            assert _same(ours, theirs), (scene_name, values, ours.technique_name)
