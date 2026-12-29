"""Validation tests for the scene ``expected`` block and its known-error check."""

from __future__ import annotations

from typing import Any

import pytest

from spindoctor.config import DEFAULT_CONFIG
from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.rules_instrument_config import check_rotation_band_is_fitted
from spindoctor.sim.scene.validate import validate_scene, validate_sim_params

from .test_scene import _sim_params


def test_validate_sim_params_accepts_expected_block() -> None:
    """A well-formed expected outcome block validates."""
    params = _sim_params()
    params['expected'] = {
        'status': 'failed',
        'confidence_tier': 'failed',
        'status_reason': 'no_feasible_techniques',
    }
    assert validate_sim_params(params) is params


def test_validate_sim_params_accepts_expected_without_a_tier() -> None:
    """A success expected block may leave the tier out, which leaves it unasserted."""
    params = _sim_params()
    params['expected'] = {'status': 'success'}
    assert validate_sim_params(params) is params


def test_validate_sim_params_rejects_expected_status() -> None:
    """An unknown expected status fails validation."""
    params = _sim_params()
    params['expected'] = {'status': 'triumphant'}
    with pytest.raises(SimSceneValidationError, match=r'expected.status'):
        validate_sim_params(params)


def test_validate_sim_params_rejects_failed_status_with_wrong_tier() -> None:
    """A failed status pins the failed tier (the sidecar cross-field rule)."""
    params = _sim_params()
    params['expected'] = {'status': 'failed', 'confidence_tier': 'low'}
    with pytest.raises(SimSceneValidationError, match=r'confidence_tier=failed'):
        validate_sim_params(params)


def test_validate_sim_params_rejects_expected_status_reason() -> None:
    """An out-of-vocabulary expected status_reason fails validation."""
    params = _sim_params()
    params['expected'] = {'status': 'failed', 'confidence_tier': 'failed', 'status_reason': 'vibes'}
    with pytest.raises(SimSceneValidationError, match=r'status_reason'):
        validate_sim_params(params)


def test_validate_sim_params_accepts_known_error_check() -> None:
    """A known-error check (error value plus tolerance) validates on a success."""
    params = _sim_params()
    params['expected'] = {
        'status': 'success',
        'confidence_tier': 'high',
        'known_offset_error_px': 3.0,
        'known_offset_error_tol_px': 1.0,
    }
    assert validate_sim_params(params) is params


def test_validate_sim_params_rejects_known_error_without_tolerance() -> None:
    """A known_offset_error_px pin without its tolerance band fails validation."""
    params = _sim_params()
    params['expected'] = {
        'status': 'success',
        'confidence_tier': 'high',
        'known_offset_error_px': 3.0,
    }
    with pytest.raises(SimSceneValidationError, match=r'known_offset_error_tol_px'):
        validate_sim_params(params)


def test_validate_sim_params_rejects_tolerance_without_known_error() -> None:
    """A tolerance band without the pinned error value fails validation."""
    params = _sim_params()
    params['expected'] = {
        'status': 'success',
        'confidence_tier': 'high',
        'known_offset_error_tol_px': 1.0,
    }
    with pytest.raises(SimSceneValidationError, match=r'known_offset_error_px'):
        validate_sim_params(params)


def test_validate_sim_params_rejects_known_error_on_failed_status() -> None:
    """A known_offset_error_px pin on a failed status fails validation."""
    params = _sim_params()
    params['expected'] = {
        'status': 'failed',
        'confidence_tier': 'failed',
        'known_offset_error_px': 3.0,
        'known_offset_error_tol_px': 1.0,
    }
    with pytest.raises(SimSceneValidationError, match=r'status=success'):
        validate_sim_params(params)


def test_validate_sim_params_rejects_nonpositive_known_error() -> None:
    """A zero known_offset_error_px fails the positive-number check."""
    params = _sim_params()
    params['expected'] = {
        'status': 'success',
        'confidence_tier': 'high',
        'known_offset_error_px': 0.0,
        'known_offset_error_tol_px': 1.0,
    }
    with pytest.raises(SimSceneValidationError, match=r'known_offset_error_px'):
        validate_sim_params(params)


def test_validate_sim_params_accepts_threshold_adjacent_block() -> None:
    """A block with only a success error limit and a tier floor validates."""
    params = _sim_params()
    params['expected'] = {'max_success_error_px': 0.5, 'accurate_from_tier': 'medium'}
    assert validate_sim_params(params) is params


def test_validate_sim_params_accepts_threshold_adjacent_with_success_status() -> None:
    """A threshold-adjacent block may require a success at any tier."""
    params = _sim_params()
    params['expected'] = {'status': 'success', 'max_success_error_px': 0.5}
    assert validate_sim_params(params) is params


def test_validate_sim_params_rejects_threshold_adjacent_with_failed_status() -> None:
    """A threshold-adjacent block may pin a success but not a failure."""
    params = _sim_params()
    params['expected'] = {
        'status': 'failed',
        'confidence_tier': 'failed',
        'max_success_error_px': 0.5,
    }
    with pytest.raises(SimSceneValidationError, match=r'cannot pin status'):
        validate_sim_params(params)


def test_validate_sim_params_rejects_tier_floor_without_limit() -> None:
    """A tier floor needs the error limit it qualifies."""
    params = _sim_params()
    params['expected'] = {'status': 'success', 'accurate_from_tier': 'high'}
    with pytest.raises(SimSceneValidationError, match=r'max_success_error_px'):
        validate_sim_params(params)


def test_validate_sim_params_rejects_expected_without_status_or_limit() -> None:
    """A block that names neither a status nor a threshold limit fails validation."""
    params = _sim_params()
    params['expected'] = {'status_reason': 'no_feasible_techniques'}
    with pytest.raises(SimSceneValidationError, match=r'expected.status'):
        validate_sim_params(params)


_TOLERANCE = {'error_px': 0.01, 'worst_px': 0.05, 'spread_px': 0.04, 'margin_px': 0.05}
_BAND = {'smallest': 1.0, 'largest': 1.2, 'margin': 0.05, 'low': 0.95, 'high': 1.25}


def test_validate_sim_params_accepts_technique_bands() -> None:
    """Per-technique bands and the rank-1 band validate in the expected block."""
    params = _sim_params()
    params['expected'] = {
        'status': 'success',
        'techniques': {
            'fused': {'tolerance': _TOLERANCE, 'sigma_band': _BAND},
            'BodyBlobNav': {'known_error': _BAND},
        },
        'rank1_normal_error': _BAND,
    }
    assert validate_sim_params(params) is params


def test_validate_sim_params_accepts_a_spurious_known_error() -> None:
    """A technique whose known wrong answer is flagged spurious validates."""
    params = _sim_params()
    params['expected'] = {
        'status': 'success',
        'techniques': {'BodyBlobNav': {'known_error': _BAND, 'spurious': True}},
    }
    assert validate_sim_params(params) is params


def test_validate_sim_params_rejects_spurious_without_a_known_error() -> None:
    """A spurious flag without a known-error band is refused."""
    params = _sim_params()
    params['expected'] = {
        'status': 'success',
        'techniques': {'BodyBlobNav': {'spurious': True}},
    }
    with pytest.raises(
        SimSceneValidationError, match=r'BodyBlobNav.*spurious without a known_error'
    ):
        validate_sim_params(params)


def test_validate_sim_params_rejects_a_spurious_fused_entry() -> None:
    """A fused result has no spurious flag. A fused entry that sets one is refused."""
    params = _sim_params()
    params['expected'] = {
        'status': 'success',
        'techniques': {'fused': {'known_error': _BAND, 'spurious': True}},
    }
    with pytest.raises(SimSceneValidationError, match=r'fused entry cannot set spurious'):
        validate_sim_params(params)


def test_validate_sim_params_rejects_unknown_band_key() -> None:
    """A key a band does not declare is refused."""
    params = _sim_params()
    params['expected'] = {
        'status': 'success',
        'techniques': {'fused': {'tolerance': {**_TOLERANCE, 'worst': 1.0}}},
    }
    with pytest.raises(SimSceneValidationError, match=r'worst'):
        validate_sim_params(params)


def test_validate_sim_params_rejects_null_band_value() -> None:
    """A null in a band is refused."""
    params = _sim_params()
    params['expected'] = {
        'status': 'success',
        'techniques': {'fused': {'known_error': {**_BAND, 'low': None}}},
    }
    with pytest.raises(SimSceneValidationError, match=r'low'):
        validate_sim_params(params)


def test_validate_sim_params_rejects_missing_band_value() -> None:
    """A band that leaves out one of its numbers is refused."""
    params = _sim_params()
    band = {k: v for k, v in _BAND.items() if k != 'high'}
    params['expected'] = {'status': 'success', 'rank1_normal_error': band}
    with pytest.raises(SimSceneValidationError, match=r'high'):
        validate_sim_params(params)


def test_validate_sim_params_rejects_tolerance_with_known_error() -> None:
    """A technique that declares both a tolerance and a known-error band is refused."""
    params = _sim_params()
    params['expected'] = {
        'status': 'success',
        'techniques': {'BodyBlobNav': {'tolerance': _TOLERANCE, 'known_error': _BAND}},
    }
    with pytest.raises(SimSceneValidationError, match=r'BodyBlobNav.*both tolerance'):
        validate_sim_params(params)


def test_validate_sim_params_rejects_sigma_band_off_fused() -> None:
    """A sigma band under a technique other than fused is refused."""
    params = _sim_params()
    params['expected'] = {
        'status': 'success',
        'techniques': {'BodyBlobNav': {'sigma_band': _BAND}},
    }
    with pytest.raises(SimSceneValidationError, match=r'BodyBlobNav.*fused entry alone'):
        validate_sim_params(params)


def test_validate_sim_params_rejects_rotation_band_off_fused() -> None:
    """A rotation band under a technique other than fused is refused."""
    params = _sim_params()
    params['expected'] = {
        'status': 'success',
        'techniques': {'BodyBlobNav': {'rotation_band': _BAND}},
    }
    with pytest.raises(SimSceneValidationError, match=r'BodyBlobNav.*fused entry alone'):
        validate_sim_params(params)


@pytest.mark.parametrize(
    ('status', 'reason'),
    [('failed', 'no_feasible_techniques'), ('conflicted', 'conflicted_techniques')],
)
def test_validate_sim_params_rejects_rotation_band_on_non_success(status: str, reason: str) -> None:
    """A fused rotation band beside a failed or conflicted status is refused."""
    params = _sim_params()
    params['expected'] = {
        'status': status,
        'status_reason': reason,
        'confidence_tier': status,
        'techniques': {'fused': {'rotation_band': _BAND}},
    }
    with pytest.raises(SimSceneValidationError, match=r'yields no camera rotation'):
        validate_sim_params(params)


def test_validate_sim_params_accepts_outlier_draws() -> None:
    """A row may list outlier draws, each by one seed, beside its tolerance or band."""
    params = _sim_params()
    params['expected'] = {
        'status': 'success',
        'techniques': {
            'fused': {
                'tolerance': _TOLERANCE,
                'outliers': [{'noise_seed': 2202, 'known_error': _BAND}],
            },
            'BodyBlobNav': {
                'known_error': _BAND,
                'outliers': [{'random_seed': 505, 'known_error': _BAND}],
            },
        },
    }
    assert validate_sim_params(params) is params


def test_validate_sim_params_rejects_outlier_named_by_both_seeds() -> None:
    """An outlier draw named by both random_seed and noise_seed is refused."""
    params = _sim_params()
    outlier = {'random_seed': 505, 'noise_seed': 2202, 'known_error': _BAND}
    params['expected'] = {
        'status': 'success',
        'techniques': {'fused': {'tolerance': _TOLERANCE, 'outliers': [outlier]}},
    }
    with pytest.raises(SimSceneValidationError, match=r'exactly one of random_seed and noise_seed'):
        validate_sim_params(params)


def test_validate_sim_params_rejects_outlier_named_by_no_seed() -> None:
    """An outlier draw named by neither seed is refused."""
    params = _sim_params()
    params['expected'] = {
        'status': 'success',
        'techniques': {'fused': {'tolerance': _TOLERANCE, 'outliers': [{'known_error': _BAND}]}},
    }
    with pytest.raises(SimSceneValidationError, match=r'exactly one of random_seed and noise_seed'):
        validate_sim_params(params)


def test_validate_sim_params_rejects_null_outlier_seed() -> None:
    """A null seed on an outlier draw is refused rather than read as absent."""
    params = _sim_params()
    outlier = {'random_seed': None, 'noise_seed': 2202, 'known_error': _BAND}
    params['expected'] = {
        'status': 'success',
        'techniques': {'fused': {'tolerance': _TOLERANCE, 'outliers': [outlier]}},
    }
    with pytest.raises(SimSceneValidationError, match=r'random_seed'):
        validate_sim_params(params)


def test_validate_sim_params_rejects_outliers_without_a_band() -> None:
    """Outlier draws without a tolerance or known-error band beside them are refused."""
    params = _sim_params()
    params['expected'] = {
        'status': 'success',
        'techniques': {
            'fused': {'sigma_band': _BAND, 'outliers': [{'noise_seed': 2202, 'known_error': _BAND}]}
        },
    }
    with pytest.raises(SimSceneValidationError, match=r'fused.*lists outlier draws without'):
        validate_sim_params(params)


def _own_draw_outlier_params(
    outlier: dict[str, int], *, noise_seed: int | None = None
) -> dict[str, Any]:
    """Return scene parameters (random_seed 7) whose fused row lists an outlier."""
    params = _sim_params()
    if noise_seed is not None:
        params['noise_seed'] = noise_seed
    params['expected'] = {
        'status': 'success',
        'techniques': {
            'fused': {'tolerance': _TOLERANCE, 'outliers': [{**outlier, 'known_error': _BAND}]}
        },
    }
    return params


def test_validate_sim_params_rejects_outlier_on_own_random_seed() -> None:
    """An outlier on the scene's own random_seed is refused."""
    params = _own_draw_outlier_params({'random_seed': 7})
    with pytest.raises(SimSceneValidationError, match=r'random_seed 7 is the scene.s own draw'):
        validate_sim_params(params)


def test_validate_sim_params_rejects_outlier_on_own_noise_seed() -> None:
    """An outlier on the scene's own noise_seed is refused."""
    params = _own_draw_outlier_params({'noise_seed': 2202}, noise_seed=2202)
    with pytest.raises(SimSceneValidationError, match=r'noise_seed 2202 is the scene.s own draw'):
        validate_sim_params(params)


def test_validate_sim_params_rejects_outlier_noise_seed_on_own_random_seed() -> None:
    """Without a noise_seed the noise follows random_seed, so that noise_seed is refused."""
    params = _own_draw_outlier_params({'noise_seed': 7})
    with pytest.raises(SimSceneValidationError, match=r'noise_seed 7 is the scene.s own draw'):
        validate_sim_params(params)


def _rotation_band_params(**extra: Any) -> dict[str, Any]:
    params = _sim_params()
    params['expected'] = {
        'status': 'success',
        'techniques': {'fused': {'rotation_band': _BAND}},
    }
    params.update(extra)
    return params


def test_validate_sim_params_leaves_an_inherited_rotation_setting_to_the_configuration() -> None:
    """A scene that states no rotation setting is not refused before a configuration is read."""
    params = _rotation_band_params()
    assert validate_sim_params(params) is params


def test_a_rotation_band_is_refused_when_the_configuration_leaves_the_fit_off() -> None:
    """An inherited setting is checked against the configuration the navigator reads."""
    scene = validate_scene(_rotation_band_params())
    with pytest.raises(SimSceneValidationError, match=r'fit_camera_rotation is off'):
        check_rotation_band_is_fitted(scene, source='scene', config=DEFAULT_CONFIG)


def test_a_rotation_band_is_accepted_when_the_configuration_turns_the_fit_on(
    nav_config_with: Any,
) -> None:
    """A fit that the active configuration turns on, not the packaged one, holds."""
    config = nav_config_with({'instruments': {'galileo_ssi': {'fit_camera_rotation': True}}})
    scene = validate_scene(_rotation_band_params(instrument='gossi'))
    check_rotation_band_is_fitted(scene, source='scene', config=config)
    with pytest.raises(SimSceneValidationError, match=r'fit_camera_rotation is off'):
        check_rotation_band_is_fitted(scene, source='scene', config=DEFAULT_CONFIG)


def test_validate_sim_params_rejects_rotation_band_when_scene_turns_fit_off() -> None:
    """The scene's own setting wins over a rotation fit set in its instrument_config."""
    params = _rotation_band_params(
        fit_camera_rotation=False, instrument_config={'fit_camera_rotation': True}
    )
    with pytest.raises(SimSceneValidationError, match=r'fit_camera_rotation is off'):
        validate_sim_params(params)


def test_validate_sim_params_accepts_rotation_band_with_scene_rotation_fit() -> None:
    """A rotation band is accepted when the scene turns the rotation fit on."""
    params = _rotation_band_params(fit_camera_rotation=True)
    assert validate_sim_params(params) is params


def test_validate_sim_params_accepts_rotation_band_with_block_rotation_fit() -> None:
    """A rotation band is accepted when the scene's instrument_config turns the fit on."""
    params = _rotation_band_params(instrument_config={'fit_camera_rotation': True})
    assert validate_sim_params(params) is params
