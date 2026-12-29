"""Expected-outcome regression for sim scenes carrying an ``expected`` block.

Discovers every catalog scene with a scene-level ``expected`` block, renders and
navigates it in-process, and asserts the fused outcome matches the declaration
through the :mod:`tests.integration.sim_expected` machinery.  Two scene kinds
live here: the false-positive-characterization scenes (a wrong-catalog or
overwhelming-clutter frame whose CORRECT outcome is failure / low confidence,
asserted so a confident wrong offset is a test failure) and the known-error
checks (scenes whose confidently wrong offset is a documented, currently
unmitigated hazard: ``known_offset_error_px`` bands the measured error so a
worsening regression fails, and a genuine fix fails loudly so that someone
re-measures the known error).

The classes in :data:`~tests.integration.sim_truth.OWN_MODULE_CLASSES` are left
out: their own modules navigate each scene once and assert its expected block on
that result.

Navigation is heavier than the structural checks (each scene renders and runs
the full ensemble), so the module is ``@pytest.mark.integration`` -- the same
deliberate tier as the baselines and sweeps.  It needs no holdings or SPICE.
"""

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from spindoctor.nav_orchestrator.nav_result import NavResult
from spindoctor.sim.scene.io import load_sim_scene
from tests.integration.sim_expected import (
    ExpectedOutcome,
    assert_result_matches_expected,
    iter_expected_scene_paths,
    navigate_scene,
)
from tests.integration.sim_scene_checks import SCENES_ROOT, assert_expected_outcome, has_own_module

pytestmark = [pytest.mark.integration, pytest.mark.sim_integration]

_EXPECTED_PATHS = [p for p in iter_expected_scene_paths(SCENES_ROOT) if not has_own_module(p)]
_EXPECTED_IDS = [f'{p.parent.name}/{p.stem}' for p in _EXPECTED_PATHS]


def test_expected_scenes_exist() -> None:
    """At least one catalog scene declares an expected outcome."""
    assert _EXPECTED_PATHS


@pytest.mark.parametrize('path', _EXPECTED_PATHS, ids=_EXPECTED_IDS)
def test_scene_matches_expected_outcome(path: Path) -> None:
    """Each scene with an expected block navigates to its declared outcome."""
    scene = load_sim_scene(path)
    assert_expected_outcome(scene, navigate_scene(scene))


def _threshold_expected(tier: str | None, status: str | None = None) -> ExpectedOutcome:
    """A threshold-adjacent outcome with a 0.5 px limit, the given tier floor, and status."""
    return ExpectedOutcome(
        status=status,
        confidence_tier=None,
        status_reason=None,
        known_offset_error_px=None,
        known_offset_error_tol_px=None,
        max_success_error_px=0.5,
        accurate_from_tier=tier,
    )


def _result(status: str, tier: str, offset: tuple[float, float] | None) -> NavResult:
    """A stand-in for the fields of a NavResult the threshold check reads."""
    fake: Any = SimpleNamespace(
        status=status,
        confidence_rank=tier,
        offset_px=offset,
        status_reason=SimpleNamespace(value='ok'),
    )
    return cast(NavResult, fake)


def _check(expected: ExpectedOutcome, result: NavResult) -> None:
    """Run the expected-outcome assertion against a planted offset of (1.0, 2.0)."""
    assert_result_matches_expected(
        scene_name='edge', expected=expected, result=result, planted_offset_vu=(1.0, 2.0)
    )


def test_threshold_adjacent_accepts_a_failed_result() -> None:
    """A failed result passes a threshold-adjacent scene."""
    _check(_threshold_expected(None), _result('failed', 'failed', None))


def test_threshold_adjacent_accepts_a_conflicted_result() -> None:
    """A conflicted result passes a threshold-adjacent scene."""
    _check(_threshold_expected(None), _result('conflicted', 'conflicted', (9.0, 9.0)))


def test_threshold_adjacent_accepts_an_accurate_success() -> None:
    """A success within the limit passes."""
    _check(_threshold_expected(None), _result('success', 'high', (1.2, 2.1)))


def test_threshold_adjacent_refuses_a_confidently_wrong_success() -> None:
    """A success past the limit fails, naming the scene and the limit."""
    with pytest.raises(AssertionError, match=r'edge.*above the 0.50 px limit'):
        _check(_threshold_expected(None), _result('success', 'low', (3.0, 2.0)))


def test_threshold_adjacent_excuses_a_wrong_success_below_the_tier_floor() -> None:
    """A success below the tier floor is not held to the limit."""
    _check(_threshold_expected('medium'), _result('success', 'low', (3.0, 2.0)))


def test_threshold_adjacent_holds_a_success_at_the_tier_floor() -> None:
    """A success at the tier floor is held to the limit."""
    with pytest.raises(AssertionError, match=r'confidently wrong'):
        _check(_threshold_expected('medium'), _result('success', 'medium', (3.0, 2.0)))


def test_threshold_adjacent_with_a_success_status_refuses_a_failed_result() -> None:
    """A threshold-adjacent scene that requires a success rejects a failed result."""
    with pytest.raises(AssertionError, match=r"edge.*expected status 'success', got 'failed'"):
        _check(_threshold_expected(None, 'success'), _result('failed', 'failed', None))


def test_threshold_adjacent_with_a_success_status_accepts_any_tier() -> None:
    """A threshold-adjacent scene that requires a success leaves the tier free."""
    _check(_threshold_expected(None, 'success'), _result('success', 'medium', (1.2, 2.1)))
