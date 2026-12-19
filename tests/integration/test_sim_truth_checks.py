"""Truth checks for the simulator's validation scenes.

Every validation scene plants an offset.  Each one whose correct outcome is a success is
compared with that truth.  This module holds the fused answer of each validation scene
outside ``algorithmic_invariants`` to its measured tolerance in
:mod:`tests.integration.sim_truth`.  ``test_sim_algorithmic_invariants`` checks the
``algorithmic_invariants`` scenes in the default suite.  If a scene's fused answer is
wrong for a known reason, its ``expected`` block holds a band around the known error
instead, and ``test_sim_expected`` asserts it.  This module also holds each known wrong
answer of a single technique to its band.  Last, it checks the fused error of every
validation scene expected to succeed against the sigma the navigator reports.

The structural checks need no navigation: every validation scene has a truth check,
every check refers to a validation scene, and no validation scene plants an offset
whose fractional part is 0 or 0.5 on either axis, where a disc or star error can vanish
by symmetry.  They cover every validation scene.  The navigated checks leave out the
classes in :data:`~tests.integration.sim_truth.OWN_MODULE_CLASSES`, whose own modules
apply the same checks (:mod:`tests.integration.sim_scene_checks`).

Navigation renders each scene and runs the full ensemble, so the module is
``@pytest.mark.integration``.  It needs no holdings or SPICE.
"""

import functools
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from spindoctor.nav_orchestrator.nav_result import NavResult
from spindoctor.sim.scene.io import load_sim_scene, scene_class_for_path
from tests.integration import sim_scene_checks
from tests.integration.sim_expected import navigate_scene
from tests.integration.sim_scene_checks import (
    SCENES_ROOT,
    assert_fused_within_tolerance,
    assert_outlier_draw_holds,
    assert_rotation_in_band,
    assert_technique_in_band,
    assert_within_sigma_multiple,
    fused_tolerance_paths,
    has_known_error,
    has_own_module,
    outlier_draw_cases,
    outlier_draw_ids,
    sigma_check_paths,
    success_paths,
    technique_band_keys,
)
from tests.integration.sim_truth import (
    FUSED,
    KNOWN_ERRORS,
    ROTATION_BANDS,
    SIGMA_BANDS,
    TRUTH_TOLERANCES,
    KnownErrorBand,
    OutlierDraw,
    rotation_error_deg,
    validation_scene_paths,
)

pytestmark = [pytest.mark.integration, pytest.mark.sim_integration]

_VALIDATION_PATHS = validation_scene_paths(SCENES_ROOT)
_SCENE_BY_NAME = {p.stem: p for p in _VALIDATION_PATHS}
_NAVIGATED_PATHS = [p for p in _VALIDATION_PATHS if not has_own_module(p)]

# disc_subpixel_offset plants a whole-pixel offset on purpose: the bias it guards is
# largest at integer offsets.
_WHOLE_PIXEL_SUBJECTS = frozenset({'disc_subpixel_offset'})
# The rank-1 flat-ring scene is checked on its one observable component, against
# RANK1_NORMAL_ERROR, in test_sim_algorithmic_invariants.
_COMPONENT_CHECKED = frozenset({'planted_rank1_ring_flat'})

_SUCCESS_PATHS = success_paths(_VALIDATION_PATHS)
_SIGMA_CHECK_PATHS = sigma_check_paths(_NAVIGATED_PATHS)
_SIGMA_CHECK_IDS = [p.stem for p in _SIGMA_CHECK_PATHS]
_ROTATION_PATHS = [p for p in _NAVIGATED_PATHS if p.stem in ROTATION_BANDS]
_ROTATION_IDS = [p.stem for p in _ROTATION_PATHS]
_FUSED_CHECK_PATHS = fused_tolerance_paths(_NAVIGATED_PATHS)
_FUSED_CHECK_IDS = [p.stem for p in _FUSED_CHECK_PATHS]
_TECHNIQUE_BAND_KEYS = technique_band_keys(_NAVIGATED_PATHS)
_TECHNIQUE_BAND_IDS = [f'{name}-{technique}' for name, technique in _TECHNIQUE_BAND_KEYS]
_OUTLIER_CASES = outlier_draw_cases(_NAVIGATED_PATHS)


@functools.cache
def _navigated(scene_name: str) -> NavResult:
    """Render and navigate a validation scene once per test process."""
    return navigate_scene(load_sim_scene(_SCENE_BY_NAME[scene_name]))


def _has_truth_check(path: Path) -> bool:
    """True when the scene has the truth check its class requires.

    A scene outside ``algorithmic_invariants`` needs a check on its fused answer: a
    tolerance, a known-error band, a known error in its expected block, or a success held to
    a ceiling on its error at every tier (``max_success_error_px`` without
    ``accurate_from_tier``).  An ``algorithmic_invariants`` scene may instead be checked on
    one technique or one component.
    """
    scene = load_sim_scene(path)
    if has_known_error(scene):
        return True
    expected = scene.get('expected')
    if (
        isinstance(expected, dict)
        and expected.get('status') == 'success'
        and expected.get('max_success_error_px') is not None
        and expected.get('accurate_from_tier') is None
    ):
        return True
    checked = set(TRUTH_TOLERANCES) | set(KNOWN_ERRORS)
    if scene_class_for_path(path) != 'algorithmic_invariants':
        return (path.stem, FUSED) in checked
    return path.stem in _COMPONENT_CHECKED or any(name == path.stem for name, _ in checked)


def test_every_validation_scene_has_a_truth_check() -> None:
    """Each validation scene expected to succeed has the truth check its class requires."""
    assert [p.stem for p in _SUCCESS_PATHS if not _has_truth_check(p)] == []


def test_every_truth_check_refers_to_a_validation_scene() -> None:
    """No tolerance or band outlives its scene or refers to a sweep scene."""
    checked = set(TRUTH_TOLERANCES) | set(KNOWN_ERRORS)
    assert {name for name, _technique in checked} | set(SIGMA_BANDS) | set(ROTATION_BANDS) <= set(
        _SCENE_BY_NAME
    )


def test_validation_offsets_are_not_whole_or_half_pixels() -> None:
    """No validation scene plants an offset whose fraction is 0 or 0.5 on an axis."""
    symmetric = []
    for path in _VALIDATION_PATHS:
        if path.stem in _WHOLE_PIXEL_SUBJECTS:
            continue
        scene = load_sim_scene(path)
        for key in ('offset_v', 'offset_u'):
            fraction = abs(float(scene.get(key, 0.0))) % 0.5
            if min(fraction, 0.5 - fraction) < 1.0e-9:
                symmetric.append(f'{path.stem}.{key}')
    assert symmetric == []


@pytest.mark.parametrize('path', _FUSED_CHECK_PATHS, ids=_FUSED_CHECK_IDS)
def test_fused_offset_is_within_its_truth_tolerance(path: Path) -> None:
    """Each validation scene's fused offset lies within its measured tolerance."""
    assert_fused_within_tolerance(load_sim_scene(path), _navigated(path.stem))


@pytest.mark.parametrize(('name', 'technique'), _TECHNIQUE_BAND_KEYS, ids=_TECHNIQUE_BAND_IDS)
def test_known_technique_error_stays_in_its_band(name: str, technique: str) -> None:
    """Each known wrong answer of one technique stays in its band with its row's flag."""
    scene = load_sim_scene(_SCENE_BY_NAME[name])
    assert_technique_in_band(scene, _navigated(name), technique)


@pytest.mark.parametrize(
    ('name', 'technique', 'outlier'), _OUTLIER_CASES, ids=outlier_draw_ids(_OUTLIER_CASES)
)
def test_named_outlier_draw_keeps_its_recorded_error(
    name: str, technique: str, outlier: OutlierDraw
) -> None:
    """Each named outlier draw stays inside the band recorded for that draw.

    The draw's row was measured over the other draws, so this check is what notices a
    change on the draw itself, such as a fix that brings it back to the rest.
    """
    assert_outlier_draw_holds(load_sim_scene(_SCENE_BY_NAME[name]), technique, outlier)


def _probe_outlier(
    monkeypatch: pytest.MonkeyPatch, *, spurious: bool, fused_u: float
) -> tuple[dict[str, Any], OutlierDraw]:
    """Stub the navigation of a probe scene and return it with its outlier draw.

    The technique row sits at 0.5 px, inside the draw's band of 0.4 to 0.6 px.  The fused
    answer sits at ``fused_u`` px.  The scene declares BodyBlobNav spurious.  The
    cache of navigated outlier draws starts empty, so that each probe navigates its own stub.
    """
    row = SimpleNamespace(technique_name='BodyBlobNav', spurious=spurious, offset_px=(0.5, 0.0))
    result = SimpleNamespace(per_technique=[row], offset_px=(0.0, fused_u))
    monkeypatch.setattr(sim_scene_checks, '_OUTLIER_RESULTS', {})
    monkeypatch.setattr(sim_scene_checks, 'navigate_scene', lambda scene: result)
    monkeypatch.setattr(sim_scene_checks, 'FLAGGED_SPURIOUS', frozenset({('probe', 'BodyBlobNav')}))
    band = KnownErrorBand(smallest=0.5, largest=0.5, margin=0.1, low=0.4, high=0.6)
    return {'scene_name': 'probe'}, OutlierDraw(seed_key='random_seed', seed=7, band=band)


def test_a_flagged_technique_row_passes_on_its_outlier_draw(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An outlier draw of a row declared spurious passes on the technique row, not the fused one.

    The fused answer is 5 px off, outside the band.  The check passes only when it reads
    the technique's own offset.
    """
    scene, outlier = _probe_outlier(monkeypatch, spurious=True, fused_u=5.0)
    assert_outlier_draw_holds(scene, 'BodyBlobNav', outlier)


def test_a_threshold_adjacent_scene_skips_the_rotation_band_on_a_failed_draw() -> None:
    """A permitted failed draw of a threshold-adjacent scene fits no rotation and passes."""
    scene: dict[str, Any] = {
        'scene_name': 'probe',
        'expected': {'status': 'success', 'max_success_error_px': 1.0},
    }
    result = SimpleNamespace(status='failed', rotation_rad=None)
    assert_rotation_in_band(scene, cast(NavResult, result))


def test_a_scene_without_a_threshold_needs_a_fitted_rotation() -> None:
    """A scene that is not threshold-adjacent fails when navigation fits no rotation."""
    scene: dict[str, Any] = {'scene_name': 'probe'}
    result = SimpleNamespace(status='failed', rotation_rad=None)
    with pytest.raises(AssertionError, match='fitted no camera rotation'):
        assert_rotation_in_band(scene, cast(NavResult, result))


def test_a_roll_past_one_turn_measures_the_short_way_round() -> None:
    """A planted roll of 359.9 deg and a fitted roll of -0.071 deg differ by 0.029 deg."""
    scene: dict[str, Any] = {'offset_rotation_deg': 359.9}
    result = SimpleNamespace(rotation_rad=math.radians(-0.071))
    assert rotation_error_deg(cast(NavResult, result), scene) == pytest.approx(0.029)


def test_an_unflagged_technique_row_fails_on_its_outlier_draw(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An in-band technique row that the scene declares spurious fails when it is not flagged."""
    scene, outlier = _probe_outlier(monkeypatch, spurious=False, fused_u=0.5)
    with pytest.raises(AssertionError, match='spurious flag is False, not True'):
        assert_outlier_draw_holds(scene, 'BodyBlobNav', outlier)


@pytest.mark.parametrize('path', _SIGMA_CHECK_PATHS, ids=_SIGMA_CHECK_IDS)
def test_fused_error_is_within_the_sigma_multiple(path: Path) -> None:
    """Each validation scene's fused error stays within a multiple of its reported sigma.

    A scene that sits above the multiple for a known reason is held to its band in
    sigmas instead, so a fix leaves the band.
    """
    assert_within_sigma_multiple(load_sim_scene(path), _navigated(path.stem))


@pytest.mark.parametrize('path', _ROTATION_PATHS, ids=_ROTATION_IDS)
def test_fused_rotation_error_stays_in_its_band(path: Path) -> None:
    """Each validation scene with a rotation band recovers its roll to within that band."""
    assert_rotation_in_band(load_sim_scene(path), _navigated(path.stem))
