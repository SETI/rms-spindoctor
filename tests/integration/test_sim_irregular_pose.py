"""Pose-disagreement behavioral test for an irregular body.

A chaotic rotator's orientation is genuinely unknown, so the useful question is
what the technique ladder does when the navigator's assumed pose is wrong.  This
test renders one irregular body at its true pose and navigates it twice: once
with the predicted pose agreeing with the render (the correct-pose body) and once
with the predicted body given a wrong in-plane roll (the wrong-pose body).  It
asserts the *decision*, per technique, not an exact recovery:

* The orientation-dependent ``BodyLimbNav`` recovers the planted offset at the
  correct pose but lands pixels off at the wrong pose -- a wrong-pose limb the
  navigator should not trust (it self-flags spurious on 4 of 9 noise draws).
* The orientation-free ``BodyBlobNav`` stays accurate at both poses, because the
  body's relief is low: its bulk shape is close to its triaxial ellipsoid, which
  is centrally symmetric, so its lit-weighted centroid barely moves under
  rotation.

A wrong in-plane roll is used because it swings the body's silhouette the most
for the least centroid motion, giving the cleanest separation between
the limb (which depends on the silhouette) and the blob (which does not).  The
assertion is per-technique because the ensemble's demote-to-pose-free choice is
confidence-driven and the confidence alphas are uncalibrated placeholders; the
geometry/error gap asserted here is real and placeholder-independent.  The fused
"prefers the pose-free answer" claim only becomes clean after the real-data
confidence calibration.

Each test is a single-draw tripwire on the scene's own noise draw.  Its docstring
records the spread measured over 9 noise draws, the scene's own and the draws of the
scene key ``noise_seed`` at 101 to 808; every bound holds on all 9 with a wide margin.
The body is Janus, drawn in the proportions of its catalog radii, whose long axis is 10%
longer than its middle one, so a 20-degree roll moves its limb by a few pixels.

The last two tests plant an error in the image-side rasterizer's outline, a 0.3 px shift
along v, and navigate the committed irregular mesh scene.  The navigator's ray-cast
prediction sees the shift as an offset.  A prediction drawn by the same rasterizer shifts
with the image and hides it.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from spindoctor.nav_model import build_models_for_obs
from spindoctor.nav_model.simulated import predicted_body
from spindoctor.nav_orchestrator import NavOrchestrator
from spindoctor.obs.obs_inst_sim import ObsSim
from spindoctor.sim.render.bodies import mesh as image_mesh
from spindoctor.sim.render.driver import clear_render_caches
from spindoctor.sim.scene.io import load_sim_scene
from spindoctor.sim.shared import mesh as shared_mesh

pytestmark = [pytest.mark.integration, pytest.mark.sim_integration]

_SCENE = (
    Path(__file__).parent / 'sim_scenes' / 'phase_sweep_irregular_body' / 'janus_pose_disagree.yaml'
)
# The wrong-pose body predicts the mesh with a 20-degree in-plane roll (the Z
# Euler angle) added to the true pose [10, 35, 0].
_WRONG_POSE_ROLL_DEG = 20.0


def _navigate(sim_params: dict[str, Any], technique: str) -> Any:
    obs = ObsSim.from_file('/tmp/pose.json', sim_params=sim_params)
    orchestrator = NavOrchestrator(
        build_models_for_obs(obs), config=obs.config, only_models='*', only_techniques=technique
    )
    return orchestrator.navigate(obs)


def _technique_error_px(sim_params: dict[str, Any], technique: str) -> float:
    """Return the technique's own offset error against the planted offset.

    Reads the per-technique offset directly (including a spurious flag) because
    the wrong-pose limb's *geometry* error is the quantity under test, not whether
    the placeholder-alpha confidence happened to keep it in the fused result.
    """
    result = _navigate(sim_params, technique)
    matches = [t for t in result.per_technique if t.technique_name == technique]
    assert matches, f'{technique} produced no technique result'
    offset = matches[0].offset_px
    assert offset is not None
    planted_v = float(sim_params['offset_v'])
    planted_u = float(sim_params['offset_u'])
    return math.hypot(offset[0] - planted_v, offset[1] - planted_u)


def _params(*, wrong_pose: bool) -> dict[str, Any]:
    params = load_sim_scene(_SCENE)
    if wrong_pose:
        params = copy.deepcopy(params)
        params['bodies'][0]['nav_override']['pose_euler_deg'] = [10.0, 35.0, _WRONG_POSE_ROLL_DEG]
    return params


def test_correct_pose_limb_is_accurate() -> None:
    """At the true predicted pose the limb recovers the planted offset (0.38-0.39 px)."""
    assert _technique_error_px(_params(wrong_pose=False), 'BodyLimbNav') < 1.0


def test_wrong_pose_limb_degrades() -> None:
    """A wrong in-plane roll drives the limb off the planted offset (3.45 px).

    The bound sits between the correct-pose limb's largest error over the 9 draws, 0.39 px,
    and the wrong-pose limb's smallest, 3.45 px.
    """
    assert _technique_error_px(_params(wrong_pose=True), 'BodyLimbNav') > 1.5


def test_blob_stays_accurate_at_correct_pose() -> None:
    """The pose-free blob recovers the planted offset at the true pose (0.68 px)."""
    assert _technique_error_px(_params(wrong_pose=False), 'BodyBlobNav') < 1.0


def test_blob_stays_accurate_at_wrong_pose() -> None:
    """The pose-free blob holds near the planted offset at the wrong pose (0.04-0.05 px)."""
    assert _technique_error_px(_params(wrong_pose=True), 'BodyBlobNav') < 2.0


def test_wrong_pose_limb_much_worse_than_blob() -> None:
    """The wrong-pose limb error dwarfs the blob error, 75 to 85 times it."""
    limb = _technique_error_px(_params(wrong_pose=True), 'BodyLimbNav')
    blob = _technique_error_px(_params(wrong_pose=True), 'BodyBlobNav')
    assert limb > 3.0 * blob


_OUTLINE_SCENE = (
    Path(__file__).parent
    / 'sim_scenes'
    / 'algorithmic_invariants'
    / 'planted_offset_irregular.yaml'
)
_OUTLINE_SHIFT_PX = 0.3
_ORIGINAL_RASTERIZER = shared_mesh.render_polyhedral_body


def _fused_error_v() -> float:
    """The fused offset's error along v on the committed irregular mesh scene."""
    params = load_sim_scene(_OUTLINE_SCENE)
    result = _navigate(params, '*')
    return float(result.offset_px[0] - params['offset_v'])


def _shifted_rasterizer(**kwargs: Any) -> Any:
    """Draw as the rasterizer does, with the body 0.3 px further along v."""
    center_v, center_u = kwargs['center']
    kwargs['center'] = (center_v + _OUTLINE_SHIFT_PX, center_u)
    return _ORIGINAL_RASTERIZER(**kwargs)


def _rasterized_prediction(**kwargs: Any) -> Any:
    """Predict the mesh body with the rasterizer at its own 4 by 4 sampling."""
    return shared_mesh.render_mesh_body_image(anti_aliasing=1.0, **kwargs)


@pytest.fixture(scope='module')
def unshifted_error_v() -> float:
    """The scene's fused error along v with an unflawed rasterizer."""
    clear_render_caches()
    return _fused_error_v()


@pytest.fixture(scope='module')
def unshifted_rasterizer_error_v() -> float:
    """The scene's fused error along v, predicted by the rasterizer, without an outline shift."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(predicted_body, 'raycast_mesh_body_image', _rasterized_prediction)
        clear_render_caches()
        error = _fused_error_v()
    clear_render_caches()
    return error


@pytest.fixture
def flawed_image_rasterizer(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Shift the image side's rasterized outline 0.3 px along v, and redraw every frame."""
    monkeypatch.setattr(image_mesh, 'render_polyhedral_body', _shifted_rasterizer)
    clear_render_caches()
    yield
    monkeypatch.undo()
    clear_render_caches()


def test_ray_cast_prediction_sees_an_image_outline_shift(
    flawed_image_rasterizer: None, unshifted_error_v: float, strict_log_scope: None
) -> None:
    """The fused offset moves 0.3 px with the image's outline, to 0.04 px (0.284-0.290 measured)."""
    assert _fused_error_v() - unshifted_error_v == pytest.approx(_OUTLINE_SHIFT_PX, abs=0.04)


def test_rasterizer_prediction_hides_an_image_outline_shift(
    flawed_image_rasterizer: None,
    unshifted_rasterizer_error_v: float,
    monkeypatch: pytest.MonkeyPatch,
    strict_log_scope: None,
) -> None:
    """A prediction from the same flawed rasterizer moves with the image, under 0.05 px apart.

    The baseline is the same rasterizer prediction without the shift, so the comparison
    isolates the outline shift.  The shift is 0.3 px; the offset moved 0.011 px on the
    irregular scene and 0.012 px on the limb mesh scene.
    """
    monkeypatch.setattr(shared_mesh, 'render_polyhedral_body', _shifted_rasterizer)
    monkeypatch.setattr(predicted_body, 'raycast_mesh_body_image', _rasterized_prediction)
    assert abs(_fused_error_v() - unshifted_rasterizer_error_v) < 0.05
