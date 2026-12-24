"""End-to-end tests for ``StarRefineNav``."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
from tests.spindoctor.nav_technique.conftest import (
    SATURATED_FIELD_VU,
    DrawGaussianStarFactory,
    NavContextFactory,
    NavFeatureFactory,
    SaturatedStarFieldFactory,
    boresight_ext_vu,
    rolled_predicted_vu,
)

from spindoctor.nav_orchestrator.nav_context import NavContext
from spindoctor.nav_technique._star_helpers import LocalDetection
from spindoctor.nav_technique.diagnostics import StarRefineDiagnostics
from spindoctor.nav_technique.nav_technique import (
    ROTATION_UNOBSERVABLE_VARIANCE,
    NavTechnique,
)
from spindoctor.nav_technique.nav_technique_star_refine import StarRefineNav
from spindoctor.nav_technique.technique_result import NavTechniqueResult


def _attach_prior(context: NavContext, *, prior_offset_px: tuple[float, float]) -> NavContext:
    """Return ``context`` with the supplied pass-1 prior attached."""
    return context.with_prior(
        offset_px=prior_offset_px,
        covariance_px2=np.eye(2, dtype=np.float64),
    )


def test_star_refine_recovers_residual_correction(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """A small residual after the prior is recovered as a delta."""
    shape = (220, 220)
    image = np.zeros(shape, dtype=np.float64)
    actual_a = (60.0, 70.0)
    actual_b = (160.0, 130.0)
    actual_c = (110.0, 170.0)
    for c in (actual_a, actual_b, actual_c):
        draw_gaussian_star(image, c, peak_dn=200.0, sigma=1.2)
    # Pass-1 prior is 1 px off the true offset along V.
    true_offset = (3.0, -2.0)
    prior = (true_offset[0] - 1.0, true_offset[1])
    pred_a = (actual_a[0] - true_offset[0], actual_a[1] - true_offset[1])
    pred_b = (actual_b[0] - true_offset[0], actual_b[1] - true_offset[1])
    pred_c = (actual_c[0] - true_offset[0], actual_c[1] - true_offset[1])
    features = [
        make_star_feature('star:UCAC4:A', predicted_vu=pred_a, predicted_snr=30.0),
        make_star_feature('star:UCAC4:B', predicted_vu=pred_b, predicted_snr=30.0),
        make_star_feature('star:UCAC4:C', predicted_vu=pred_c, predicted_snr=30.0),
    ]
    technique = StarRefineNav()
    context = make_nav_context(image)
    context = _attach_prior(context, prior_offset_px=prior)
    feasibility = technique.is_feasible(features)
    assert feasibility.feasible is True
    result = technique.navigate(features, context)
    assert result.spurious is False
    # The technique reports the absolute offset (delta + prior); should
    # converge to the true planted value to sub-pixel.
    assert result.offset_px[0] == pytest.approx(true_offset[0], abs=0.5)
    assert result.offset_px[1] == pytest.approx(true_offset[1], abs=0.5)
    assert isinstance(result.diagnostics, StarRefineDiagnostics)
    assert result.diagnostics.n_stars_used == 3


def test_star_refine_centers_saturated_stars(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    saturated_star_field: SaturatedStarFieldFactory,
) -> None:
    """Stars whose cores are clipped flat recover the planted offset to a thousandth of a pixel.

    A brightness-weighted moment of these clipped cores misses the offset by a few
    hundredths of a pixel.
    """
    planted = (1.43, -0.61)
    actual = [(c[0] + planted[0], c[1] + planted[1]) for c in SATURATED_FIELD_VU]
    image, clipped = saturated_star_field((220, 220), actual)
    features = [
        make_star_feature(
            f'star:UCAC4:{i}', predicted_vu=(v - planted[0], u - planted[1]), predicted_snr=60.0
        )
        for i, (v, u) in enumerate(actual)
    ]
    context = dataclasses.replace(make_nav_context(image), saturation_mask_ext=clipped)
    context = _attach_prior(context, prior_offset_px=(1.0, -1.0))
    result = StarRefineNav().navigate(features, context)
    assert math.hypot(result.offset_px[0] - planted[0], result.offset_px[1] - planted[1]) < 0.002


def test_star_refine_drops_outlier_star(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """A star whose detection sits far from the shifted prediction is dropped."""
    shape = (220, 220)
    image = np.zeros(shape, dtype=np.float64)
    actual_a = (60.0, 70.0)
    actual_b = (160.0, 130.0)
    draw_gaussian_star(image, actual_a, peak_dn=200.0, sigma=1.2)
    draw_gaussian_star(image, actual_b, peak_dn=200.0, sigma=1.2)
    # A wild prediction that would land far from any peak in the image.
    actual_c_predicted = (50.0, 200.0)
    draw_gaussian_star(image, (50.0, 60.0), peak_dn=200.0, sigma=1.2)
    true_offset = (1.0, 1.0)
    prior = (true_offset[0], true_offset[1])
    pred_a = (actual_a[0] - true_offset[0], actual_a[1] - true_offset[1])
    pred_b = (actual_b[0] - true_offset[0], actual_b[1] - true_offset[1])
    features = [
        make_star_feature('star:UCAC4:A', predicted_vu=pred_a, predicted_snr=30.0),
        make_star_feature('star:UCAC4:B', predicted_vu=pred_b, predicted_snr=30.0),
        make_star_feature(
            'star:UCAC4:C',
            predicted_vu=actual_c_predicted,
            predicted_snr=30.0,
        ),
    ]
    technique = StarRefineNav()
    context = make_nav_context(image)
    context = _attach_prior(context, prior_offset_px=prior)
    result = technique.navigate(features, context)
    assert isinstance(result.diagnostics, StarRefineDiagnostics)
    # A and B contribute; the wild C prediction is dropped because no
    # bright peak sits inside its refine window.
    assert result.diagnostics.n_stars_used == 2


def test_star_refine_requires_prior(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """``StarRefineNav.requires_prior`` is True; navigate without prior fails."""
    assert StarRefineNav.requires_prior is True
    shape = (200, 200)
    image = np.zeros(shape, dtype=np.float64)
    draw_gaussian_star(image, (100.0, 100.0), peak_dn=200.0, sigma=1.2)
    feature = make_star_feature('star:UCAC4:A', predicted_vu=(100.0, 100.0), predicted_snr=30.0)
    technique = StarRefineNav()
    context = make_nav_context(image)
    # Don't attach a prior.
    result = technique.navigate([feature], context)
    assert result.spurious is True
    assert result.confidence == 0.0


def test_star_refine_caps_single_inlier_confidence(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """A 1-inlier refine on a near-perfect prior is capped at the configured ceiling.

    Pin the contract by reading the cap value from the technique's
    tuning rather than hard-coding 0.5.  A 1-inlier
    refine carries no independent cross-check, so its confidence must
    not exceed ``single_inlier_confidence_cap`` even when the
    underlying sigmoid would give a higher number.
    """
    technique = StarRefineNav()
    cap = technique.tuning.single_inlier_confidence_cap
    shape = (220, 220)
    image = np.zeros(shape, dtype=np.float64)
    actual = (110.0, 130.0)
    draw_gaussian_star(image, actual, peak_dn=200.0, sigma=1.2)
    true_offset = (1.0, 1.0)
    pred = (actual[0] - true_offset[0], actual[1] - true_offset[1])
    feature = make_star_feature('star:UCAC4:lone', predicted_vu=pred, predicted_snr=40.0)
    context = make_nav_context(image)
    context = _attach_prior(context, prior_offset_px=true_offset)
    result = technique.navigate([feature], context)
    assert result.spurious is False
    assert isinstance(result.diagnostics, StarRefineDiagnostics)
    assert result.diagnostics.n_stars_used == 1
    # The cap is a hard ceiling on the post-sigmoid confidence.
    assert result.confidence <= cap + 1e-12


def test_star_refine_skips_single_inlier_cap_log_for_multi_inlier(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A multi-inlier refine never logs the single-inlier-cap line.

    The structural cap only applies when ``n_stars_used == 1``; with
    two or more inliers the per-star residual scatter cross-checks the
    joint fit and the cap path is skipped.  Asserting on the log
    output confirms the cap branch did not fire.
    """
    shape = (220, 220)
    image = np.zeros(shape, dtype=np.float64)
    actual_a = (60.0, 70.0)
    actual_b = (160.0, 130.0)
    draw_gaussian_star(image, actual_a, peak_dn=200.0, sigma=1.2)
    draw_gaussian_star(image, actual_b, peak_dn=200.0, sigma=1.2)
    true_offset = (1.0, 1.0)
    pred_a = (actual_a[0] - true_offset[0], actual_a[1] - true_offset[1])
    pred_b = (actual_b[0] - true_offset[0], actual_b[1] - true_offset[1])
    features = [
        make_star_feature('star:UCAC4:A', predicted_vu=pred_a, predicted_snr=40.0),
        make_star_feature('star:UCAC4:B', predicted_vu=pred_b, predicted_snr=40.0),
    ]
    technique = StarRefineNav()
    context = make_nav_context(image)
    context = _attach_prior(context, prior_offset_px=true_offset)
    result = technique.navigate(features, context)
    assert result.spurious is False
    assert isinstance(result.diagnostics, StarRefineDiagnostics)
    assert result.diagnostics.n_stars_used == 2
    captured = capsys.readouterr()
    assert 'Single-inlier refine' not in captured.out


def test_star_refine_infeasible_on_empty_input() -> None:
    """``is_feasible([])`` reports infeasibility."""
    technique = StarRefineNav()
    report = technique.is_feasible([])
    assert report.feasible is False
    assert 'no_usable_star_features' in report.reason


def test_star_refine_registered_with_navtechnique_registry() -> None:
    """``StarRefineNav`` self-registers on import."""
    assert StarRefineNav in NavTechnique._registry


def test_star_refine_3dof_recovers_planted_rotation_with_two_inliers(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """Two refined inliers recover a roll and report the offset about the boresight.

    The stars' midpoint is about 140 px from pixel ``(0, 0)``, so converting from
    the wrong pivot misses by several pixels.
    """
    shape = (200, 200)
    image = np.zeros(shape, dtype=np.float64)
    actual_a = (60.0, 60.0)
    actual_b = (140.0, 140.0)
    draw_gaussian_star(image, actual_a, peak_dn=200.0, sigma=1.2)
    draw_gaussian_star(image, actual_b, peak_dn=180.0, sigma=1.2)
    prior = (0.5, -0.5)
    planted_offset = (0.8, -0.3)
    planted_theta = math.radians(1.5)
    boresight = (40.0, 100.0)
    preds = [
        rolled_predicted_vu(
            actual,
            boresight_vu=boresight_ext_vu(boresight),
            roll_rad=planted_theta,
            offset_vu=planted_offset,
        )
        for actual in (actual_a, actual_b)
    ]
    features = [
        make_star_feature('star:UCAC4:A', predicted_vu=preds[0], predicted_snr=40.0),
        make_star_feature('star:UCAC4:B', predicted_vu=preds[1], predicted_snr=40.0),
    ]
    technique = StarRefineNav()
    context = make_nav_context(
        image, fit_camera_rotation=True, max_rotation_deg=5.0, boresight_vu=boresight
    )
    context = _attach_prior(context, prior_offset_px=prior)
    result = technique.navigate(features, context)
    assert result.covariance_px2.shape == (3, 3)
    assert result.offset_px == pytest.approx(planted_offset, abs=0.1)
    assert result.rotation_rad is not None
    assert result.rotation_rad == pytest.approx(planted_theta, abs=math.radians(0.3))
    assert result.sigma_rotation_rad is not None


def test_star_refine_expects_the_stars_turned_by_the_agreed_roll(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """With the pass-1 roll the refine finds stars a prior offset alone misses.

    The stars sit about 140 px from the boresight, so a 3 deg roll moves each about
    7 px from where the prior offset alone puts it, outside the refine window.
    Turned by the agreed angle about the boresight, every star is in its window, and
    the fit reports the total angle.
    """
    shape = (300, 300)
    image = np.zeros(shape, dtype=np.float64)
    actuals = [(50.0, 50.0), (250.0, 60.0), (240.0, 250.0), (60.0, 240.0)]
    for actual in actuals:
        draw_gaussian_star(image, actual, peak_dn=200.0, sigma=1.2)
    planted_offset = (0.8, -0.3)
    planted_theta = math.radians(3.0)
    boresight = (118.0, 118.0)
    features = [
        make_star_feature(
            f'star:UCAC4:{index}',
            predicted_vu=rolled_predicted_vu(
                actual,
                boresight_vu=boresight_ext_vu(boresight),
                roll_rad=planted_theta,
                offset_vu=planted_offset,
            ),
            predicted_snr=40.0,
        )
        for index, actual in enumerate(actuals)
    ]
    context = make_nav_context(
        image, fit_camera_rotation=True, max_rotation_deg=5.0, boresight_vu=boresight
    )
    context = context.with_prior(
        offset_px=(0.5, -0.5),
        covariance_px2=np.eye(2, dtype=np.float64),
        rotation_rad=planted_theta - math.radians(0.1),
    )
    result = StarRefineNav().navigate(features, context)
    assert result.spurious is False
    assert result.feature_ids == tuple(f.feature_id for f in features)
    assert result.offset_px == pytest.approx(planted_offset, abs=0.1)
    assert result.rotation_rad == pytest.approx(planted_theta, abs=math.radians(0.02))


def test_star_refine_3dof_single_inlier_unobservable(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """A single-inlier refine under fit_camera_rotation reports rotation as unobservable."""
    shape = (200, 200)
    image = np.zeros(shape, dtype=np.float64)
    actual = (100.0, 100.0)
    draw_gaussian_star(image, actual, peak_dn=200.0, sigma=1.2)
    prior = (0.4, -0.3)
    pred = (actual[0] - prior[0], actual[1] - prior[1])
    feature = make_star_feature('star:UCAC4:A', predicted_vu=pred, predicted_snr=40.0)
    technique = StarRefineNav()
    context = make_nav_context(image, fit_camera_rotation=True, max_rotation_deg=5.0)
    context = _attach_prior(context, prior_offset_px=prior)
    result = technique.navigate([feature], context)
    assert result.covariance_px2.shape == (3, 3)
    assert result.rotation_rad == 0.0
    assert result.covariance_px2[2, 2] == pytest.approx(ROTATION_UNOBSERVABLE_VARIANCE)
    assert result.abstained_pivot_vu == pytest.approx(pred)


def test_star_refine_measures_a_star_past_a_brighter_spike_in_its_window(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """A single pixel outshining a star's peak does not take its refine window.

    The spike sits 5.8 px from star A's shifted prediction, inside the 6 px
    window and past the 4 px per-star residual limit, so a refinement that
    measured it would drop star A.
    """
    image = np.zeros((220, 220), dtype=np.float64)
    actual = [(60.0, 70.0), (160.0, 130.0), (110.0, 170.0)]
    for center in actual:
        draw_gaussian_star(image, center, peak_dn=15.0, sigma=1.2)
    image[55, 73] += 27.0
    true_offset = (3.0, -2.0)
    features = [
        make_star_feature(
            f'star:UCAC4:{i}',
            predicted_vu=(v - true_offset[0], u - true_offset[1]),
            predicted_snr=30.0,
        )
        for i, (v, u) in enumerate(actual)
    ]
    context = _attach_prior(make_nav_context(image), prior_offset_px=true_offset)
    result = StarRefineNav().navigate(features, context)
    assert isinstance(result.diagnostics, StarRefineDiagnostics)
    assert result.diagnostics.n_stars_used == 3


def test_star_refine_drops_a_star_whose_window_is_outshone_from_outside(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """A star that left its window is not replaced by a faint bump inside it.

    Star D lies 8 px from its shifted prediction, outside the 6 px window, and its
    flank outshines a faint source 2 px from the prediction, which a refinement that
    took the window's best peak would measure as D.
    """
    image = np.zeros((260, 260), dtype=np.float64)
    true_offset = (3.0, -2.0)
    actual = [(60.0, 70.0), (160.0, 130.0), (110.0, 170.0)]
    for center in actual:
        draw_gaussian_star(image, center, peak_dn=200.0, sigma=1.2)
    pred_d = (200.0, 60.0)
    shifted_d = (pred_d[0] + true_offset[0], pred_d[1] + true_offset[1])
    draw_gaussian_star(image, (shifted_d[0], shifted_d[1] + 8.0), peak_dn=1000.0, sigma=1.2)
    draw_gaussian_star(image, (shifted_d[0], shifted_d[1] - 2.0), peak_dn=20.0, sigma=1.0)
    preds = [(v - true_offset[0], u - true_offset[1]) for v, u in actual] + [pred_d]
    features = [
        make_star_feature(f'star:UCAC4:{i}', predicted_vu=pred, predicted_snr=30.0)
        for i, pred in enumerate(preds)
    ]
    context = _attach_prior(make_nav_context(image), prior_offset_px=true_offset)
    result = StarRefineNav().navigate(features, context)
    assert isinstance(result.diagnostics, StarRefineDiagnostics)
    assert result.diagnostics.n_stars_used == 3


_LOST_LINES_STARS = ((60.0, 70.0), (160.0, 130.0), (110.0, 170.0))
_LOST_LINES_OFFSET = (3.0, -2.0)


def _refine_lost_pixels(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    image: np.ndarray,
    missing: np.ndarray,
) -> NavTechniqueResult:
    """Refine the three stars of ``_LOST_LINES_STARS`` after ``missing`` is set to 0.0.

    Parameters:
        make_nav_context: Builds the navigation context.
        make_star_feature: Builds the star features.
        image: The frame with the stars drawn; it is changed in place.
        missing: ``True`` where a pixel is lost.

    Returns:
        The refinement's result.
    """
    image[missing] = 0.0
    features = [
        make_star_feature(
            f'star:UCAC4:{i}',
            predicted_vu=(v - _LOST_LINES_OFFSET[0], u - _LOST_LINES_OFFSET[1]),
            predicted_snr=30.0,
        )
        for i, (v, u) in enumerate(_LOST_LINES_STARS)
    ]
    context = dataclasses.replace(make_nav_context(image), missing_data_mask_ext=missing)
    context = _attach_prior(context, prior_offset_px=_LOST_LINES_OFFSET)
    return StarRefineNav().navigate(features, context)


def _refine_with_lost_lines(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
    lost_rows: range,
) -> NavTechniqueResult:
    """Refine three stars on a 100 DN sky whose ``lost_rows`` read 0.0 and are missing.

    Parameters:
        make_nav_context: Builds the navigation context.
        make_star_feature: Builds the star features.
        draw_gaussian_star: Draws the stars.
        lost_rows: The rows lost from the frame.

    Returns:
        The refinement's result.
    """
    image = np.full((220, 220), 100.0, dtype=np.float64)
    for center in _LOST_LINES_STARS:
        draw_gaussian_star(image, center, peak_dn=200.0, sigma=0.6)
    missing = np.zeros(image.shape, dtype=bool)
    missing[lost_rows, :] = True
    return _refine_lost_pixels(make_nav_context, make_star_feature, image, missing)


def test_star_refine_drops_a_star_that_lost_half_its_lines(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """A narrow star whose lower half is lost is dropped, not centroided on its upper half.

    Its centroid moves up, away from the lost lines, where the light mirrored through it
    from the lost half is faint; the lost lines touching its brightest pixel drop it.
    """
    result = _refine_with_lost_lines(
        make_nav_context, make_star_feature, draw_gaussian_star, range(60, 67)
    )
    assert isinstance(result.diagnostics, StarRefineDiagnostics)
    assert result.diagnostics.n_stars_used == 2


def test_star_refine_lost_lines_beyond_a_star_leave_it_in_place(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """Lines lost beyond a star's centroid box leave the refined offset where it was."""
    clean = _refine_with_lost_lines(
        make_nav_context, make_star_feature, draw_gaussian_star, range(0)
    )
    lost = _refine_with_lost_lines(
        make_nav_context, make_star_feature, draw_gaussian_star, range(64, 71)
    )
    assert lost.offset_px == pytest.approx(clean.offset_px, abs=1e-9)


def test_star_refine_a_missing_pixel_brighter_than_the_box_adds_no_light(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """A lost pixel the detection reads as 400 DN leaves a centroid on 100 DN sky in place.

    Each star sits on a 100 DN patch inside 400 DN sky, so the detection gives the lost
    pixel three columns from the first star 400 DN, 300 DN above its box's background.
    Counted in the centroid, that light would pull the star 0.13 px toward the lost pixel.
    """
    image = np.full((220, 220), 400.0, dtype=np.float64)
    for v, u in _LOST_LINES_STARS:
        image[int(v) - 5 : int(v) + 6, int(u) - 5 : int(u) + 6] = 100.0
        draw_gaussian_star(image, (v, u), peak_dn=3000.0, sigma=0.6)
    missing = np.zeros(image.shape, dtype=bool)
    missing[60, 73] = True
    result = _refine_lost_pixels(make_nav_context, make_star_feature, image, missing)
    assert result.offset_px == pytest.approx(_LOST_LINES_OFFSET, abs=0.005)


def test_star_refine_a_lost_line_in_a_dark_patch_leaves_the_detection_as_it_was(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """A line lost across a faint star's dark patch leaves the star refused, as without it.

    Each star sits on an 11-pixel 100 DN patch inside 250 DN sky.  The first, 100 DN, is
    refused when no line is lost: the bright sky at the edge of its window outshines it.
    Read as the surroundings' 250 DN, a line lost three rows below it is a bright streak
    across its patch that the detection locks onto, and the star is measured.
    """
    image = np.full((220, 220), 250.0, dtype=np.float64)
    for v, u in _LOST_LINES_STARS:
        image[int(v) - 5 : int(v) + 6, int(u) - 5 : int(u) + 6] = 100.0
    draw_gaussian_star(image, _LOST_LINES_STARS[0], peak_dn=100.0, sigma=0.6)
    for center in _LOST_LINES_STARS[1:]:
        draw_gaussian_star(image, center, peak_dn=500.0, sigma=0.6)
    missing = np.zeros(image.shape, dtype=bool)
    missing[63, :] = True
    result = _refine_lost_pixels(make_nav_context, make_star_feature, image, missing)
    assert isinstance(result.diagnostics, StarRefineDiagnostics)
    assert result.diagnostics.n_stars_used == 2
    assert result.feature_ids == ('star:UCAC4:1', 'star:UCAC4:2')


def test_star_refine_drops_a_saturated_star_whose_core_runs_into_lost_lines(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """A clipped core cut short by a lost line is dropped, not centroided on what is left.

    The first star is a clipped core nine rows long.  With its last row lost, the eight
    rows left are still long enough to measure, and their centroid lies half a pixel from
    the star's center, outside the centroid box that the lost row borders.
    """
    image = np.full((220, 220), 100.0, dtype=np.float64)
    for center in _LOST_LINES_STARS[1:]:
        draw_gaussian_star(image, center, peak_dn=200.0, sigma=0.6)
    image[56:65, 70] = 4095.0
    image[56:65, 69] = 1500.0
    image[56:65, 71] = 1500.0
    missing = np.zeros(image.shape, dtype=bool)
    missing[64, :] = True
    result = _refine_lost_pixels(make_nav_context, make_star_feature, image, missing)
    assert isinstance(result.diagnostics, StarRefineDiagnostics)
    assert result.diagnostics.n_stars_used == 2


def test_star_refine_centers_stars_with_a_lost_pixel_beside_the_peak(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """A pixel lost beside each star's peak leaves the refined offset on the planted one.

    The pixel is three columns out, light enough to keep the star, and a moment that leaves
    it out misses by 0.003 to 0.004 px.
    """
    stars = ((60.4, 70.3), (160.4, 130.3), (110.4, 170.3))
    image = np.zeros((220, 220), dtype=np.float64)
    for center in stars:
        draw_gaussian_star(image, center, peak_dn=200.0, sigma=1.2)
    missing = np.zeros(image.shape, dtype=bool)
    for v, u in stars:
        missing[int(v), int(u) + 3] = True
    image[missing] = 0.0
    features = [
        make_star_feature(
            f'star:UCAC4:{i}',
            predicted_vu=(v - _LOST_LINES_OFFSET[0], u - _LOST_LINES_OFFSET[1]),
            predicted_snr=30.0,
        )
        for i, (v, u) in enumerate(stars)
    ]
    context = dataclasses.replace(make_nav_context(image), missing_data_mask_ext=missing)
    context = _attach_prior(context, prior_offset_px=_LOST_LINES_OFFSET)
    result = StarRefineNav().navigate(features, context)
    assert result.offset_px == pytest.approx(_LOST_LINES_OFFSET, abs=0.001)


def _shift_with_lost(
    lost_blocks: list[tuple[slice, slice]], center: tuple[float, float] = (10.0, 10.0)
) -> float:
    """Return the missing-light shift of a star at ``center`` with pixel blocks lost."""
    vs, us = np.mgrid[0:21, 0:21]
    image = 100.0 * np.exp(-((vs - center[0]) ** 2 + (us - center[1]) ** 2) / (2.0 * 1.2**2))
    missing = np.zeros(image.shape, dtype=bool)
    for block in lost_blocks:
        missing[block] = True
    detection = LocalDetection(centroid_vu=center, peak_dn=100.0, region=(0, 21, 0, 21))
    return StarRefineNav()._missing_shift_px(
        detection, np.where(missing, 0.0, image), missing, core_tolerance_dn=1.0
    )


def test_missing_shift_estimates_the_light_of_a_lost_block_from_its_mirror() -> None:
    """A lost block whose mirror image is read is modeled with the light there."""
    assert _shift_with_lost([(slice(12, 14), slice(10, 12))]) > 0.0


def test_missing_shift_drops_a_mirror_sample_whose_stencil_touches_a_lost_pixel() -> None:
    """With the mirror image lost too, no sample is read and the model holds no lost light."""
    shift = _shift_with_lost([(slice(12, 14), slice(10, 12)), (slice(7, 9), slice(9, 11))])
    assert shift == 0.0


def test_missing_shift_drops_a_mirror_sample_whose_stencil_mixes_read_and_lost_pixels() -> None:
    """A mirror point between pixels, one of them lost, gives no light to the lost pixel.

    The centroid is at (10.25, 10.25), so the mirror of the lost pixel (12, 12) falls at
    (8.5, 8.5), between pixels (8, 8), (8, 9), (9, 8) and (9, 9).  Pixel (8, 8) is lost and
    the other three are read, so interpolating would give the lost pixel three quarters of
    the light there; the stencil check gives it none, and the mirror of (8, 8) falls on the
    stencil of (12, 12), so neither lost pixel is modeled and the shift is zero.
    """
    shift = _shift_with_lost(
        [(slice(12, 13), slice(12, 13)), (slice(8, 9), slice(8, 9))], center=(10.25, 10.25)
    )
    assert shift == 0.0
