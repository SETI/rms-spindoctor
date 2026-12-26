"""End-to-end tests for ``StarUniqueMatchNav``."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from tests.spindoctor.nav_technique.conftest import (
    SATURATED_FIELD_VU,
    DrawGaussianStarFactory,
    NavContextFactory,
    NavFeatureFactory,
    RetuneFactory,
    SaturatedStarFieldFactory,
    boresight_ext_vu,
    rolled_predicted_vu,
)

from spindoctor.feature.feature import NavFeature
from spindoctor.nav_technique._star_isolation import is_isolated_point_source
from spindoctor.nav_technique.diagnostics import StarUniqueMatchDiagnostics
from spindoctor.nav_technique.nav_technique import (
    ROTATION_UNOBSERVABLE_VARIANCE,
    NavTechnique,
)
from spindoctor.nav_technique.nav_technique_star_unique_match import StarUniqueMatchNav


def test_star_unique_match_one_star_recovers_planted_offset(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """A single uniquely-bright star recovers the planted translation."""
    shape = (200, 200)
    image = np.zeros(shape, dtype=np.float64)
    actual_vu = (100.0, 100.0)
    draw_gaussian_star(image, actual_vu, peak_dn=200.0, sigma=1.2)
    planted = (2.0, -3.0)
    pred_vu = (actual_vu[0] - planted[0], actual_vu[1] - planted[1])
    feature = make_star_feature('star:UCAC4:1', predicted_vu=pred_vu, predicted_snr=40.0)
    technique = StarUniqueMatchNav()
    context = make_nav_context(image)
    feas = technique.is_feasible([feature])
    assert feas.feasible is True
    result = technique.navigate([feature], context)
    assert result.spurious is False
    assert result.offset_px[0] == pytest.approx(planted[0], abs=0.5)
    assert result.offset_px[1] == pytest.approx(planted[1], abs=0.5)
    assert isinstance(result.diagnostics, StarUniqueMatchDiagnostics)
    assert result.diagnostics.mode == 'one_star'
    assert result.confidence <= 0.7 + 1e-12


def test_the_matched_star_is_logged_in_the_image_frame(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The logged match names a pixel of the image, not of the padded array.

    The star is drawn on the center of row 100 and column 100 of the padded
    array, which sits 32 rows and columns of padding in from the image's own
    first row and column, so its light is on the center of image row 68.  A
    position stated to a person names a row's center by that row's number
    plus a half, so the line has to read 68.5000.  The offset beside it is a
    difference and stays as it is.
    """
    image = np.zeros((200, 200), dtype=np.float64)
    drawn_vu = (100.0, 100.0)
    draw_gaussian_star(image, drawn_vu, peak_dn=200.0, sigma=1.2)
    feature = make_star_feature('star:UCAC4:1', predicted_vu=drawn_vu, predicted_snr=40.0)
    StarUniqueMatchNav().navigate([feature], make_nav_context(image, extfov_margin_vu=(32, 32)))
    assert 'matched star:UCAC4:1 at (68.5000, 68.5000)' in capsys.readouterr().out


def test_star_unique_match_two_star_recovers_planted_offset(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """The 2-star path picks the smaller-residual assignment."""
    shape = (200, 200)
    image = np.zeros(shape, dtype=np.float64)
    actual_a = (60.0, 60.0)
    actual_b = (140.0, 140.0)
    draw_gaussian_star(image, actual_a, peak_dn=200.0, sigma=1.2)
    draw_gaussian_star(image, actual_b, peak_dn=180.0, sigma=1.2)
    planted = (1.0, 1.5)
    pred_a = (actual_a[0] - planted[0], actual_a[1] - planted[1])
    pred_b = (actual_b[0] - planted[0], actual_b[1] - planted[1])
    feat_a = make_star_feature('star:UCAC4:A', predicted_vu=pred_a, predicted_snr=60.0)
    feat_b = make_star_feature('star:UCAC4:B', predicted_vu=pred_b, predicted_snr=40.0)
    technique = StarUniqueMatchNav()
    context = make_nav_context(image)
    result = technique.navigate([feat_a, feat_b], context)
    assert result.spurious is False
    assert result.offset_px[0] == pytest.approx(planted[0], abs=0.4)
    assert result.offset_px[1] == pytest.approx(planted[1], abs=0.4)
    assert isinstance(result.diagnostics, StarUniqueMatchDiagnostics)
    assert result.diagnostics.mode == 'two_star'
    # No third predictable star, so the brightness margin diagnostic is +inf.
    assert result.diagnostics.brightness_margin_mag == float('inf')
    assert result.confidence <= 0.8 + 1e-12


def test_star_unique_match_centers_saturated_stars(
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
    context = replace(make_nav_context(image), saturation_mask_ext=clipped)
    result = StarUniqueMatchNav().navigate(features, context)
    assert math.hypot(result.offset_px[0] - planted[0], result.offset_px[1] - planted[1]) < 0.002


def test_the_two_star_covariance_carries_the_model_error_floor(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
    retune: RetuneFactory,
) -> None:
    """A 0.5 px floor adds 0.25 px^2 to each translation variance of a two-star match."""
    image = np.zeros((200, 200), dtype=np.float64)
    draw_gaussian_star(image, (60.0, 60.0), peak_dn=200.0, sigma=1.2)
    draw_gaussian_star(image, (140.0, 140.0), peak_dn=180.0, sigma=1.2)
    feat_a = make_star_feature('star:UCAC4:A', predicted_vu=(59.0, 58.5), predicted_snr=60.0)
    feat_b = make_star_feature('star:UCAC4:B', predicted_vu=(139.0, 138.5), predicted_snr=40.0)
    retune(StarUniqueMatchNav, model_error_floor_px=0.0)
    cov_bare = StarUniqueMatchNav().navigate([feat_a, feat_b], make_nav_context(image))
    retune(StarUniqueMatchNav, model_error_floor_px=0.5)
    cov_floored = StarUniqueMatchNav().navigate([feat_a, feat_b], make_nav_context(image))
    np.testing.assert_allclose(
        cov_floored.covariance_px2 - cov_bare.covariance_px2, 0.25 * np.eye(2), atol=1e-12
    )


def test_the_one_star_covariance_carries_the_model_error_floor(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
    retune: RetuneFactory,
) -> None:
    """A 0.5 px floor adds 0.25 px^2 to each translation variance of a lone-star match."""
    image = np.zeros((200, 200), dtype=np.float64)
    draw_gaussian_star(image, (100.0, 100.0), peak_dn=200.0, sigma=1.2)
    feature = make_star_feature('star:UCAC4:1', predicted_vu=(98.0, 103.0), predicted_snr=40.0)
    retune(StarUniqueMatchNav, model_error_floor_px=0.0)
    cov_bare = StarUniqueMatchNav().navigate([feature], make_nav_context(image)).covariance_px2
    retune(StarUniqueMatchNav, model_error_floor_px=0.5)
    cov_floored = StarUniqueMatchNav().navigate([feature], make_nav_context(image)).covariance_px2
    np.testing.assert_allclose(cov_floored - cov_bare, 0.25 * np.eye(2), atol=1e-12)


def test_star_unique_match_one_star_ignores_a_comparable_star_out_of_reach(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """A star nearly as bright whose window cannot hold the source does not block it.

    The second star is predicted in the padding, so the offset that puts the first star
    on its source leaves the second outside the image, and the source lies beyond the
    second star's window: it cannot be that star.  Fails if any star within the
    brightness margin refuses the lone star, as the margin once did.
    """
    image = np.zeros((200, 200), dtype=np.float64)
    actual = (100.0, 100.0)
    draw_gaussian_star(image, actual, peak_dn=200.0, sigma=1.2)
    planted = (1.0, 1.0)
    pred_a = (actual[0] - planted[0], actual[1] - planted[1])
    feat_a = make_star_feature('star:UCAC4:A', predicted_vu=pred_a, predicted_snr=20.0)
    feat_b = make_star_feature('star:UCAC4:B', predicted_vu=(10.0, 10.0), predicted_snr=18.0)
    result = StarUniqueMatchNav().navigate([feat_a, feat_b], make_nav_context(image))
    assert result.spurious is False
    assert result.offset_px[0] == pytest.approx(planted[0], abs=0.3)
    assert result.offset_px[1] == pytest.approx(planted[1], abs=0.3)


def test_star_unique_match_infeasible_on_empty_input() -> None:
    """``is_feasible([])`` reports infeasibility."""
    technique = StarUniqueMatchNav()
    report = technique.is_feasible([])
    assert report.feasible is False
    assert 'no_usable_star_features' in report.reason


def test_star_unique_match_skips_occluded_stars(
    make_star_feature: NavFeatureFactory,
) -> None:
    """STAR features marked in_body_silhouette are filtered out."""
    feature = make_star_feature(
        'star:UCAC4:occluded',
        predicted_vu=(100.0, 100.0),
        predicted_snr=30.0,
        in_body_silhouette=True,
    )
    technique = StarUniqueMatchNav()
    report = technique.is_feasible([feature])
    assert report.feasible is False
    assert 'no_usable_star_features' in report.reason


def test_star_unique_match_registered_with_navtechnique_registry() -> None:
    """``StarUniqueMatchNav`` self-registers on import."""
    assert StarUniqueMatchNav in NavTechnique._registry


def test_star_unique_match_marks_at_edge_when_offset_hits_margin(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """An offset within a pixel of the search-window edge is flagged + zero confidence.

    The search window is the offset window, so a star exactly on its edge is cut by it;
    the star is planted half a pixel inside.  A lone star is believed only inside its
    ellipse, so the camera's fraction is opened to the whole window for the edge to be met.
    """
    shape = (220, 220)
    image = np.zeros(shape, dtype=np.float64)
    actual_vu = (110.0, 110.0)
    draw_gaussian_star(image, actual_vu, peak_dn=200.0, sigma=1.2)
    margin = (8, 8)
    pred_vu = (actual_vu[0] - float(margin[0]) + 0.5, actual_vu[1])
    feature = make_star_feature('star:UCAC4:edge', predicted_vu=pred_vu, predicted_snr=40.0)
    technique = StarUniqueMatchNav()
    context = make_nav_context(image, extfov_margin_vu=margin)
    obs: Any = context.obs
    obs.inst_config = replace(obs.inst_config, one_star_ellipse_fraction=1.0)
    result = technique.navigate([feature], context)
    assert result.at_edge is True
    assert result.confidence == pytest.approx(0.0)


def test_star_unique_match_two_star_3dof_recovers_planted_rotation(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """The 2-star path recovers a roll and reports the offset about the boresight.

    The fit's translation turns about pixel ``(0, 0)``, and the stars' midpoint is
    about 140 px from it, so converting from the wrong pivot misses by more than
    two pixels.
    """
    shape = (200, 200)
    image = np.zeros(shape, dtype=np.float64)
    actual_a = (60.0, 60.0)
    actual_b = (140.0, 140.0)
    draw_gaussian_star(image, actual_a, peak_dn=200.0, sigma=1.2)
    draw_gaussian_star(image, actual_b, peak_dn=180.0, sigma=1.2)
    planted_offset = (0.5, 0.5)
    planted_theta = math.radians(1.0)
    boresight = (40.0, 100.0)
    pred_a, pred_b = (
        rolled_predicted_vu(
            actual,
            boresight_vu=boresight_ext_vu(boresight),
            roll_rad=planted_theta,
            offset_vu=planted_offset,
        )
        for actual in (actual_a, actual_b)
    )
    feat_a = make_star_feature('star:UCAC4:A', predicted_vu=pred_a, predicted_snr=60.0)
    feat_b = make_star_feature('star:UCAC4:B', predicted_vu=pred_b, predicted_snr=40.0)
    technique = StarUniqueMatchNav()
    context = make_nav_context(
        image, fit_camera_rotation=True, max_rotation_deg=5.0, boresight_vu=boresight
    )
    result = technique.navigate([feat_a, feat_b], context)
    assert result.spurious is False
    assert result.covariance_px2.shape == (3, 3)
    assert result.rotation_rad is not None
    assert result.rotation_rad == pytest.approx(planted_theta, abs=math.radians(0.3))
    assert result.offset_px == pytest.approx(planted_offset, abs=0.2)
    assert isinstance(result.diagnostics, StarUniqueMatchDiagnostics)
    assert result.diagnostics.mode == 'two_star'


def test_star_unique_match_one_star_3dof_rotation_unobservable(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """A 1-star path with fit_camera_rotation reports rotation as unobservable."""
    shape = (200, 200)
    image = np.zeros(shape, dtype=np.float64)
    actual = (100.0, 100.0)
    draw_gaussian_star(image, actual, peak_dn=200.0, sigma=1.2)
    feature = make_star_feature(
        'star:UCAC4:bright',
        predicted_vu=(99.0, 101.0),
        predicted_snr=60.0,
    )
    technique = StarUniqueMatchNav()
    context = make_nav_context(image, fit_camera_rotation=True, max_rotation_deg=5.0)
    result = technique.navigate([feature], context)
    assert result.spurious is False
    assert result.covariance_px2.shape == (3, 3)
    assert result.rotation_rad == 0.0
    assert result.covariance_px2[2, 2] == pytest.approx(ROTATION_UNOBSERVABLE_VARIANCE)
    assert result.abstained_pivot_vu == pytest.approx((99.0, 101.0))


def test_star_unique_match_one_star_flags_ambiguous_detection(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Two comparable faint sources in the window make the match spurious.

    The single-detection premise of the 1-star path fails when the
    brightest source barely beats the next (a marginal star losing
    to another faint source); the runner-up ratio must flag
    the result rather than hand the ensemble a confident wrong offset.
    """
    shape = (200, 200)
    image = np.zeros(shape, dtype=np.float64)
    # Both peaks clear detection_sigma (4 * noise_sigma 1.0) but sit
    # within ~10% of each other -- an ambiguous detection.
    draw_gaussian_star(image, (95.0, 105.0), peak_dn=6.0, sigma=1.2)
    draw_gaussian_star(image, (110.0, 90.0), peak_dn=5.5, sigma=1.2)
    feature = make_star_feature('star:UCAC4:1', predicted_vu=(100.0, 100.0), predicted_snr=40.0)
    technique = StarUniqueMatchNav()
    context = make_nav_context(image)
    result = technique.navigate([feature], context)
    assert result.spurious is True
    assert 'ambiguous_detection' in capsys.readouterr().out


def test_star_unique_match_one_star_rejects_far_no_rival_detection(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """No-rival ``inf`` sentinels cannot carry a far-off lone detection.

    The failure signature: a lone artifact on a flat background
    reports ``inf`` for both ``detection_peak_ratio`` (no runner-up
    above background) and ``brightness_margin_mag`` (no rival catalog
    star), so both ratio gates pass vacuously.  The residual gate
    must reject the match when the detection sits outside the
    pointing-prior core (here 18.2 px, mirroring C0164392700R).
    """
    shape = (200, 200)
    image = np.zeros(shape, dtype=np.float64)
    actual_vu = (100.0, 100.0)
    # Lone bright source on a perfectly flat background: the runner-up
    # never clears the window median, so the peak ratio is ``inf``.
    draw_gaussian_star(image, actual_vu, peak_dn=200.0, sigma=1.2)
    # Prediction 18.2 px away: inside the search window but beyond
    # the 10 px residual gate.
    planted = (12.0, -13.7)
    pred_vu = (actual_vu[0] - planted[0], actual_vu[1] - planted[1])
    # Single predictable star: the brightness margin is also ``inf``.
    feature = make_star_feature('star:UCAC4:far', predicted_vu=pred_vu, predicted_snr=40.0)
    technique = StarUniqueMatchNav()
    context = make_nav_context(image)
    result = technique.navigate([feature], context)
    assert result.spurious is True
    assert result.confidence == pytest.approx(0.0)
    assert isinstance(result.diagnostics, StarUniqueMatchDiagnostics)
    assert result.diagnostics.mode == 'one_star'
    assert result.diagnostics.brightness_margin_mag == float('inf')
    assert result.diagnostics.detection_peak_ratio == float('inf')
    assert result.diagnostics.residual_px == pytest.approx(math.hypot(*planted), abs=0.5)
    assert result.diagnostics.residual_px > 10.0


def test_star_unique_match_one_star_accepts_genuine_lone_bright_star(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """A genuine lone bright star inside the residual gate still matches.

    The no-rival ``inf`` sentinels must keep passing the ratio gates: a
    single uniquely-predicted bright star on an otherwise empty frame is
    the technique's canonical use case, and the residual gate alone
    decides acceptance for it.
    """
    shape = (200, 200)
    image = np.zeros(shape, dtype=np.float64)
    actual_vu = (100.0, 100.0)
    draw_gaussian_star(image, actual_vu, peak_dn=200.0, sigma=1.2)
    planted = (4.0, -3.0)
    pred_vu = (actual_vu[0] - planted[0], actual_vu[1] - planted[1])
    feature = make_star_feature('star:UCAC4:lone', predicted_vu=pred_vu, predicted_snr=40.0)
    technique = StarUniqueMatchNav()
    context = make_nav_context(image)
    result = technique.navigate([feature], context)
    assert result.spurious is False
    assert result.offset_px[0] == pytest.approx(planted[0], abs=0.5)
    assert result.offset_px[1] == pytest.approx(planted[1], abs=0.5)
    assert isinstance(result.diagnostics, StarUniqueMatchDiagnostics)
    assert result.diagnostics.brightness_margin_mag == float('inf')
    assert result.diagnostics.detection_peak_ratio == float('inf')
    assert result.confidence > 0.0


def test_star_unique_match_one_star_accepts_large_residual_with_finite_peak_ratio(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """A measured (finite) peak ratio keeps large genuine offsets matchable.

    Operator-verified library frames carry genuine one-star offsets up
    to ~24 px (e.g. N1555145539_1 at 13.1 px): on a real background the
    runner-up is finite, the ambiguity gate measures actual uniqueness, and
    the residual gate must not fire.  Plants a faint rival blob so the
    peak ratio is finite yet far above ``one_star_min_peak_ratio``.
    """
    shape = (200, 200)
    image = np.zeros(shape, dtype=np.float64)
    actual_vu = (100.0, 100.0)
    draw_gaussian_star(image, actual_vu, peak_dn=200.0, sigma=1.2)
    # Faint runner-up inside the search window but outside the
    # detection's exclusion box: the peak ratio becomes ~33 (finite).
    draw_gaussian_star(image, (85.0, 115.0), peak_dn=6.0, sigma=1.2)
    # Prediction 13.1 px away: beyond the 10 px no-rival gate, but the
    # gate does not apply because the ratio was measured.
    planted = (4.0, -12.5)
    pred_vu = (actual_vu[0] - planted[0], actual_vu[1] - planted[1])
    feature = make_star_feature('star:UCAC4:bright', predicted_vu=pred_vu, predicted_snr=40.0)
    technique = StarUniqueMatchNav()
    context = make_nav_context(image)
    result = technique.navigate([feature], context)
    assert result.spurious is False
    assert result.offset_px[0] == pytest.approx(planted[0], abs=0.5)
    assert result.offset_px[1] == pytest.approx(planted[1], abs=0.5)
    assert isinstance(result.diagnostics, StarUniqueMatchDiagnostics)
    assert math.isfinite(result.diagnostics.detection_peak_ratio)
    assert result.diagnostics.detection_peak_ratio >= 1.5
    assert result.diagnostics.residual_px > 10.0


def test_star_unique_match_one_star_reports_unambiguous_peak_ratio(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """A lone bright star on a clean frame reports an unambiguous ratio."""
    shape = (200, 200)
    image = np.zeros(shape, dtype=np.float64)
    draw_gaussian_star(image, (100.0, 100.0), peak_dn=200.0, sigma=1.2)
    feature = make_star_feature('star:UCAC4:1', predicted_vu=(98.0, 103.0), predicted_snr=40.0)
    technique = StarUniqueMatchNav()
    context = make_nav_context(image)
    result = technique.navigate([feature], context)
    assert result.spurious is False
    assert isinstance(result.diagnostics, StarUniqueMatchDiagnostics)
    assert result.diagnostics.detection_peak_ratio >= 1.5


def test_star_unique_match_two_star_measures_each_star_past_a_brighter_spike(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """A single pixel outshining a star's peak does not take that star's window.

    Mirrors N1530185128_1: a cosmic ray 1.8 times the peak of the brighter
    star sits inside its search window.  Taking the brightest pixel measured
    the ray, the pair's residual went to tens of pixels and the two-star
    solution was declined; the star's light outweighs the ray's.
    """
    image = np.zeros((200, 200), dtype=np.float64)
    actual_a = (60.0, 60.0)
    actual_b = (140.0, 140.0)
    draw_gaussian_star(image, actual_a, peak_dn=15.0, sigma=1.2)
    draw_gaussian_star(image, actual_b, peak_dn=12.0, sigma=1.2)
    image[35, 80] += 27.0
    planted = (5.0, -2.0)
    pred_a = (actual_a[0] - planted[0], actual_a[1] - planted[1])
    pred_b = (actual_b[0] - planted[0], actual_b[1] - planted[1])
    feat_a = make_star_feature('star:UCAC4:A', predicted_vu=pred_a, predicted_snr=60.0)
    feat_b = make_star_feature('star:UCAC4:B', predicted_vu=pred_b, predicted_snr=40.0)
    result = StarUniqueMatchNav().navigate([feat_a, feat_b], make_nav_context(image))
    assert isinstance(result.diagnostics, StarUniqueMatchDiagnostics)
    assert result.diagnostics.mode == 'two_star'
    assert result.offset_px[0] == pytest.approx(planted[0], abs=0.4)
    assert result.offset_px[1] == pytest.approx(planted[1], abs=0.4)


def test_star_unique_match_one_star_is_not_vetoed_by_a_brighter_single_pixel(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """A single hot pixel brighter than the star does not make a lone star ambiguous.

    A pixel far sharper than a star is no source the star could be, so only the
    star-like sources of the window compete.  Fails if the brightest pixel of the window
    decides, as the pixel-level peak ratio once did.
    """
    image = np.zeros((200, 200), dtype=np.float64)
    draw_gaussian_star(image, (110.0, 100.0), peak_dn=15.0, sigma=1.2)
    image[80, 118] += 27.0
    feature = make_star_feature('star:UCAC4:1', predicted_vu=(100.0, 100.0), predicted_snr=40.0)
    result = StarUniqueMatchNav().navigate([feature], make_nav_context(image))
    assert result.spurious is False
    assert result.offset_px[0] == pytest.approx(10.0, abs=0.3)


def test_star_unique_match_pair_search_skips_a_star_not_in_the_image(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """The two-star path finds the visible pair when the brightest prediction shows nothing.

    The brightest predicted star lies where the image is empty, as a star past
    the edge of the detector does, so the first pair tried has no detection
    for it; the next pairs are tried and the visible two match.
    """
    image = np.zeros((300, 300), dtype=np.float64)
    planted = (2.0, -3.0)
    actual_b = (100.0, 150.0)
    actual_c = (200.0, 220.0)
    draw_gaussian_star(image, actual_b, peak_dn=200.0, sigma=1.2)
    draw_gaussian_star(image, actual_c, peak_dn=180.0, sigma=1.2)
    absent = make_star_feature('star:UCAC4:A', predicted_vu=(60.0, 40.0), predicted_snr=60.0)
    feat_b = make_star_feature(
        'star:UCAC4:B',
        predicted_vu=(actual_b[0] - planted[0], actual_b[1] - planted[1]),
        predicted_snr=55.0,
    )
    feat_c = make_star_feature(
        'star:UCAC4:C',
        predicted_vu=(actual_c[0] - planted[0], actual_c[1] - planted[1]),
        predicted_snr=50.0,
    )
    result = StarUniqueMatchNav().navigate([absent, feat_b, feat_c], make_nav_context(image))
    assert result.spurious is False
    assert result.feature_ids == ('star:UCAC4:B', 'star:UCAC4:C')
    assert result.offset_px[0] == pytest.approx(planted[0], abs=0.4)
    assert result.offset_px[1] == pytest.approx(planted[1], abs=0.4)


def test_star_unique_match_refuses_a_pair_whose_stars_disagree_by_three_pixels(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """Two stars whose offsets differ by 3 px do not cross-check each other.

    The assignment residual is half that difference, 1.5 px, beyond the tolerance;
    two correctly matched stars agree to a fraction of a pixel.
    """
    image = np.zeros((300, 300), dtype=np.float64)
    draw_gaussian_star(image, (100.0, 100.0), peak_dn=200.0, sigma=1.2)
    draw_gaussian_star(image, (203.0, 200.0), peak_dn=190.0, sigma=1.2)
    feat_a = make_star_feature('star:UCAC4:A', predicted_vu=(98.0, 103.0), predicted_snr=60.0)
    feat_b = make_star_feature('star:UCAC4:B', predicted_vu=(198.0, 203.0), predicted_snr=58.0)
    result = StarUniqueMatchNav().navigate([feat_a, feat_b], make_nav_context(image))
    assert isinstance(result.diagnostics, StarUniqueMatchDiagnostics)
    assert result.diagnostics.mode != 'two_star'


def test_star_unique_match_refuses_the_cut_edge_of_a_source_outside_the_window(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A window whose brightest pixel is the wing of a source beyond its edge holds no star.

    The wing rises toward the window's edge, so it is no peak of the image and the window
    holds no detection.
    """
    image = np.zeros((300, 300), dtype=np.float64)
    technique = StarUniqueMatchNav()
    window_px = 50.0
    pred = (100.0, 150.0)
    draw_gaussian_star(image, (pred[0] + window_px + 3.0, pred[1]), peak_dn=500.0, sigma=2.0)
    feature = make_star_feature('star:UCAC4:A', predicted_vu=pred, predicted_snr=60.0)
    context = make_nav_context(image, extfov_margin_vu=(50, 50))
    result = technique.navigate([feature], context)
    assert result.spurious is True
    assert 'no_lone_star_candidate: 0 source(s)' in capsys.readouterr().out


def test_star_unique_match_refuses_a_pair_of_tracks(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
) -> None:
    """Two cosmic-ray tracks at one offset from two predictions are not a star pair.

    Each window's brightest pixel lies on a track, and the two tracks sit at the same
    offset from their predictions, so the pair's residual is small; a track is not an
    isolated point source.
    """
    image = np.zeros((300, 300), dtype=np.float64)
    image[106, 90:110] = 300.0
    image[206, 190:210] = 300.0
    feat_a = make_star_feature('star:UCAC4:A', predicted_vu=(100.0, 95.0), predicted_snr=60.0)
    feat_b = make_star_feature('star:UCAC4:B', predicted_vu=(200.0, 195.0), predicted_snr=58.0)
    result = StarUniqueMatchNav().navigate([feat_a, feat_b], make_nav_context(image))
    assert result.spurious is True


def test_star_unique_match_refuses_a_lone_star_outside_the_ellipse(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A lone detection inside the 32 px search window but outside its ellipse is refused."""
    image = np.zeros((300, 300), dtype=np.float64)
    technique = StarUniqueMatchNav()
    ellipse_px = 0.6 * 32.0
    pred = (150.0, 150.0)
    draw_gaussian_star(image, (pred[0], pred[1] + ellipse_px + 5.0), peak_dn=200.0, sigma=1.2)
    draw_gaussian_star(image, (40.0, 40.0), peak_dn=20.0, sigma=1.2)
    feature = make_star_feature('star:UCAC4:A', predicted_vu=pred, predicted_snr=60.0)
    result = technique.navigate([feature], make_nav_context(image))
    assert result.spurious is True
    assert 'one_star_detection_outside_ellipse' in capsys.readouterr().out


def test_is_isolated_point_source_accepts_a_star_and_refuses_a_track(
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """A Gaussian star is an isolated point source; a bright straight track is not."""
    image = np.zeros((120, 120), dtype=np.float64)
    draw_gaussian_star(image, (40.0, 40.0), peak_dn=100.0, sigma=1.2)
    image[80, 60:90] = 100.0
    star = is_isolated_point_source(
        image,
        (40.0, 40.0),
        sigma_px=1.0,
        kernel_half_px=3,
        inner_px=4,
        outer_px=6,
        max_ratio=0.5,
        missing_mask_ext=None,
        saturated_mask_ext=None,
        min_energy_fraction=0.75,
        min_valid_fraction=0.5,
    )
    track = is_isolated_point_source(
        image,
        (80.0, 75.0),
        sigma_px=1.0,
        kernel_half_px=3,
        inner_px=4,
        outer_px=6,
        max_ratio=0.5,
        missing_mask_ext=None,
        saturated_mask_ext=None,
        min_energy_fraction=0.75,
        min_valid_fraction=0.5,
    )
    assert star
    assert not track


def test_star_unique_match_pairs_a_star_past_a_brighter_star_in_its_window(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """A brighter star 20 px from one prediction does not hide the star behind it.

    The brighter star is the strongest source in that star's window and the star is the
    second; the pair is formed from the second.
    """
    image = np.zeros((300, 300), dtype=np.float64)
    planted = (2.0, -3.0)
    draw_gaussian_star(image, (100.0 + planted[0], 100.0 + planted[1]), peak_dn=100.0, sigma=1.2)
    draw_gaussian_star(image, (200.0 + planted[0], 200.0 + planted[1]), peak_dn=100.0, sigma=1.2)
    draw_gaussian_star(image, (120.0, 100.0), peak_dn=400.0, sigma=1.2)
    feat_a = make_star_feature('star:UCAC4:A', predicted_vu=(100.0, 100.0), predicted_snr=60.0)
    feat_b = make_star_feature('star:UCAC4:B', predicted_vu=(200.0, 200.0), predicted_snr=58.0)
    context = make_nav_context(image, extfov_margin_vu=(60, 60))
    result = StarUniqueMatchNav().navigate([feat_a, feat_b], context)
    assert result.spurious is False
    assert result.offset_px[0] == pytest.approx(planted[0], abs=0.4)
    assert result.offset_px[1] == pytest.approx(planted[1], abs=0.4)


def test_star_unique_match_finds_a_pair_far_out_in_the_window(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """A pair 40 px from its predictions in a 60 px window is found."""
    image = np.zeros((300, 300), dtype=np.float64)
    planted = (0.0, 40.0)
    draw_gaussian_star(image, (100.0 + planted[0], 100.0 + planted[1]), peak_dn=100.0, sigma=1.2)
    draw_gaussian_star(image, (200.0 + planted[0], 200.0 + planted[1]), peak_dn=100.0, sigma=1.2)
    feat_a = make_star_feature('star:UCAC4:A', predicted_vu=(100.0, 100.0), predicted_snr=60.0)
    feat_b = make_star_feature('star:UCAC4:B', predicted_vu=(200.0, 200.0), predicted_snr=58.0)
    context = make_nav_context(image, extfov_margin_vu=(60, 60))
    result = StarUniqueMatchNav().navigate([feat_a, feat_b], context)
    assert result.spurious is False
    assert result.offset_px[1] == pytest.approx(planted[1], abs=0.4)


def test_star_unique_match_ambiguous_pairs_do_not_fall_back_to_one_star(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """Two equally backed, equally bright answers are spurious even when one star would do.

    The brighter predicted star outshines the other by more than the 1.5 mag margin, so a
    one-star match on it would be accepted; each star also has a copy half as bright at
    one shift, and the ambiguity between the two pairs must stop the technique first.
    """
    image = np.zeros((400, 400), dtype=np.float64)
    planted = (2.0, -3.0)
    preds = [(100.0, 100.0), (250.0, 300.0)]
    for pv, pu in preds:
        draw_gaussian_star(image, (pv + planted[0], pu + planted[1]), peak_dn=200.0)
        draw_gaussian_star(image, (pv + planted[0] + 15.0, pu + planted[1] + 11.0), peak_dn=100.0)
    features = [
        make_star_feature('star:UCAC4:0', predicted_vu=preds[0], predicted_snr=250.0),
        make_star_feature('star:UCAC4:1', predicted_vu=preds[1], predicted_snr=60.0),
    ]
    result = StarUniqueMatchNav().navigate(features, make_nav_context(image))
    assert result.spurious is True


@pytest.mark.parametrize(('offset_vu', 'accepted'), [((0.0, 9.0), True), ((9.0, 0.0), False)])
def test_star_unique_match_believes_a_lone_star_inside_the_ellipse(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
    capsys: pytest.CaptureFixture[str],
    offset_vu: tuple[float, float],
    accepted: bool,
) -> None:
    """A (10, 30) px window's lone-star ellipse reaches 6 px along v and 18 px along u.

    The context's camera sets a fraction of 0.6.
    """
    image = np.zeros((300, 300), dtype=np.float64)
    star_vu = (150.0 + offset_vu[0], 150.0 + offset_vu[1])
    draw_gaussian_star(image, star_vu, peak_dn=200.0, sigma=1.2)
    feature = make_star_feature('star:UCAC4:A', predicted_vu=(150.0, 150.0), predicted_snr=60.0)
    context = make_nav_context(image, extfov_margin_vu=(10, 30))
    result = StarUniqueMatchNav().navigate([feature], context)
    assert (result.spurious is False) is accepted
    refused = 'one_star_detection_outside_ellipse' in capsys.readouterr().out
    assert refused is not accepted


@pytest.mark.parametrize(('fraction', 'accepted'), [(0.6, False), (0.7, True)])
def test_star_unique_match_takes_the_lone_star_ellipse_from_the_camera(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
    fraction: float,
    accepted: bool,
) -> None:
    """A lone star at 0.64 of a 14 px window is believed only by a camera whose fraction
    reaches it.

    Fails if the camera's ``one_star_ellipse_fraction`` is ignored for a fixed fraction:
    0.6 refuses the 0.7 case and 0.7 believes the 0.6 one.
    """
    image = np.zeros((300, 300), dtype=np.float64)
    draw_gaussian_star(image, (150.0, 159.0), peak_dn=200.0, sigma=1.2)
    feature = make_star_feature('star:UCAC4:A', predicted_vu=(150.0, 150.0), predicted_snr=60.0)
    context = make_nav_context(image, extfov_margin_vu=(14, 14))
    obs: Any = context.obs
    obs.inst_config = replace(obs.inst_config, one_star_ellipse_fraction=fraction)
    result = StarUniqueMatchNav().navigate([feature], context)
    assert (result.spurious is False) is accepted


@pytest.mark.parametrize(('offset_vu', 'passes'), [((0.0, 15.0), True), ((15.0, 0.0), False)])
def test_star_unique_match_searches_the_instrument_window_by_axis(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
    offset_vu: tuple[float, float],
    passes: bool,
) -> None:
    """A (13, 40) px window finds a pair 15 px out along u and not 15 px out along v."""
    image = np.zeros((300, 300), dtype=np.float64)
    preds = ((100.0, 100.0), (200.0, 200.0))
    for pv, pu in preds:
        draw_gaussian_star(image, (pv + offset_vu[0], pu + offset_vu[1]), peak_dn=200.0)
    features = [
        make_star_feature(f'star:UCAC4:{k}', predicted_vu=pred, predicted_snr=60.0 - k)
        for k, pred in enumerate(preds)
    ]
    context = make_nav_context(image, extfov_margin_vu=(13, 40))
    result = StarUniqueMatchNav().navigate(features, context)
    assert (result.spurious is False) is passes


def test_star_unique_match_one_star_refuses_a_track(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A lone prediction whose window holds a cosmic-ray track has no star."""
    image = np.zeros((300, 300), dtype=np.float64)
    for step in np.linspace(0.0, 20.0, 41):
        draw_gaussian_star(image, (155.0 + step, 155.0 + step), peak_dn=100.0, sigma=1.0)
    feature = make_star_feature('star:UCAC4:A', predicted_vu=(150.0, 150.0), predicted_snr=60.0)
    result = StarUniqueMatchNav().navigate([feature], make_nav_context(image))
    assert result.spurious is True
    assert 'no_lone_star_candidate: 0 source(s)' in capsys.readouterr().out


def _star_field(
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
    shape: tuple[int, int],
    stars: list[tuple[tuple[float, float], tuple[float, float] | None]],
) -> tuple[np.ndarray, list[NavFeature]]:
    """Draw each star at its prediction plus its offset (none drawn for ``None``).

    The stars are ranked by the order given, brightest first.
    """
    image = np.zeros(shape, dtype=np.float64)
    features = []
    for k, (pred, offset) in enumerate(stars):
        if offset is not None:
            draw_gaussian_star(image, (pred[0] + offset[0], pred[1] + offset[1]), peak_dn=200.0)
        features.append(
            make_star_feature(f'star:UCAC4:{k}', predicted_vu=pred, predicted_snr=60.0 - k)
        )
    return image, features


def test_star_unique_match_votes_only_among_the_searched_stars(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """Stars below the five searched cast no vote, though they are found elsewhere."""
    pair = (2.0, -3.0)
    image, features = _star_field(
        make_star_feature,
        draw_gaussian_star,
        (600, 600),
        [
            ((80.0, 80.0), pair),
            ((80.0, 500.0), pair),
            ((500.0, 80.0), None),
            ((500.0, 500.0), None),
            ((300.0, 300.0), None),
            ((80.0, 300.0), (20.0, 5.0)),
            ((300.0, 80.0), (-5.0, 20.0)),
            ((500.0, 300.0), (-20.0, -20.0)),
        ],
    )
    result = StarUniqueMatchNav().navigate(features, make_nav_context(image))
    assert result.spurious is False


def test_star_unique_match_pairs_within_twice_the_residual_are_not_rivals(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """Two passing pairs 1.8 px apart agree: rivals must differ by more than 2.4 px."""
    image, features = _star_field(
        make_star_feature,
        draw_gaussian_star,
        (500, 500),
        [
            ((80.0, 80.0), (2.0, -3.0)),
            ((80.0, 400.0), (2.0, -3.0)),
            ((400.0, 80.0), (3.8, -3.0)),
            ((400.0, 400.0), (3.8, -3.0)),
        ],
    )
    result = StarUniqueMatchNav().navigate(features, make_nav_context(image))
    assert result.spurious is False


@pytest.mark.parametrize(('smear_px', 'two_star'), [(8.5, True), (0.0, False)])
def test_star_unique_match_a_smeared_pair_is_isolated_at_its_smear(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
    smear_px: float,
    two_star: bool,
) -> None:
    """Two stars streaked over 8 rows pair up when their features carry that smear.

    A streak crosses the isolation annulus of an unsmeared star, as on the library
    frame N1530185128_1; the annulus moved out by half the expected smear clears it.
    """
    image = np.zeros((300, 300), dtype=np.float64)
    planted = (2.0, -3.0)
    preds = ((100.0, 100.0), (200.0, 200.0))
    for pv, pu in preds:
        for step in np.linspace(-4.0, 4.0, 17):
            draw_gaussian_star(image, (pv + planted[0] + step, pu + planted[1]), 25.0, 1.0)
    features = [
        make_star_feature(
            f'star:UCAC4:{k}', predicted_vu=pred, predicted_snr=60.0 - k, smear_length_px=smear_px
        )
        for k, pred in enumerate(preds)
    ]
    result = StarUniqueMatchNav().navigate(features, make_nav_context(image))
    assert isinstance(result.diagnostics, StarUniqueMatchDiagnostics)
    assert (result.diagnostics.mode == 'two_star') is two_star


@pytest.mark.parametrize(('n_elsewhere', 'spurious'), [(3, True), (2, False)])
def test_star_unique_match_refuses_a_pair_the_other_stars_contradict(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
    capsys: pytest.CaptureFixture[str],
    n_elsewhere: int,
    spurious: bool,
) -> None:
    """Two stars that agree are refused when three others are all found elsewhere.

    The brightest two stars sit at one offset; the other searched stars sit at offsets
    of their own, as a catalog off by several pixels per star puts them.  Two such
    stars do not outvote the pair.
    """
    image = np.zeros((500, 500), dtype=np.float64)
    pair_offset = (2.0, -3.0)
    stars = [
        ((80.0, 80.0), pair_offset, 60.0),
        ((80.0, 400.0), pair_offset, 58.0),
        ((400.0, 80.0), (-15.0, 10.0), 50.0),
        ((400.0, 400.0), (12.0, 14.0), 48.0),
        ((240.0, 240.0), (-8.0, -20.0), 46.0),
    ][: 2 + n_elsewhere]
    features = []
    for k, (pred, offset, snr) in enumerate(stars):
        draw_gaussian_star(image, (pred[0] + offset[0], pred[1] + offset[1]), peak_dn=200.0)
        features.append(make_star_feature(f'star:UCAC4:{k}', predicted_vu=pred, predicted_snr=snr))
    context = make_nav_context(image, extfov_margin_vu=(50, 50))
    result = StarUniqueMatchNav().navigate(features, context)
    assert result.spurious is spurious
    assert ('pair_contradicted' in capsys.readouterr().out) is spurious


def test_star_unique_match_a_brighter_source_beside_a_star_does_not_contradict_the_pair(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Other stars at the pair's offset agree though each window holds a brighter source.

    Each of the three sits where the pair's offset puts it, with a brighter isolated
    source 15 to 18 px away inside its window, as a cosmic-ray hit lies in a frame taken
    in high flux.  The brightest detection of each window is that source; the star at the
    offset still votes for the pair.
    """
    image = np.zeros((500, 500), dtype=np.float64)
    pair_offset = (2.0, -3.0)
    stars = [
        ((80.0, 80.0), 60.0),
        ((80.0, 400.0), 58.0),
        ((400.0, 80.0), 50.0),
        ((400.0, 400.0), 48.0),
        ((240.0, 240.0), 46.0),
    ]
    beside = {2: (15.0, -9.0), 3: (-12.0, 14.0), 4: (10.0, 16.0)}
    features = []
    for k, (pred, snr) in enumerate(stars):
        at = (pred[0] + pair_offset[0], pred[1] + pair_offset[1])
        draw_gaussian_star(image, at, peak_dn=200.0)
        if k in beside:
            draw_gaussian_star(image, (at[0] + beside[k][0], at[1] + beside[k][1]), peak_dn=600.0)
        features.append(make_star_feature(f'star:UCAC4:{k}', predicted_vu=pred, predicted_snr=snr))
    result = StarUniqueMatchNav().navigate(features, make_nav_context(image))
    assert result.spurious is False
    assert 'pair_contradicted' not in capsys.readouterr().out


@pytest.mark.parametrize(
    ('stand_in', 'hit_dn'),
    [('faint-field-source', 0.0), ('two-pixel-hit', 30.0)],
    ids=['faint-field-source', 'two-pixel-hit'],
)
def test_star_unique_match_a_source_unlike_the_star_does_not_vote_for_the_pair(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
    capsys: pytest.CaptureFixture[str],
    stand_in: str,
    hit_dn: float,
) -> None:
    """A pair three other stars contradict is refused with a stray source at its offset.

    The three other stars are found elsewhere, and one more source lies 1.4 px from where
    the pair's offset puts the third of them: a faint field star or a two-pixel cosmic-ray
    hit, its peak a small fraction of the peak the pair's stars show for a star that
    bright.
    """
    rng = np.random.default_rng(7644)
    image = rng.normal(0.0, 1.0, (500, 500))
    pair_offset = (2.0, -3.0)
    stars = [
        ((80.0, 80.0), pair_offset, 60.0),
        ((80.0, 400.0), pair_offset, 58.0),
        ((400.0, 80.0), (-15.0, 10.0), 50.0),
        ((400.0, 400.0), (12.0, 14.0), 48.0),
        ((240.0, 240.0), (-8.0, -20.0), 46.0),
    ]
    features = []
    for k, (pred, offset, snr) in enumerate(stars):
        draw_gaussian_star(image, (pred[0] + offset[0], pred[1] + offset[1]), peak_dn=200.0)
        features.append(make_star_feature(f'star:UCAC4:{k}', predicted_vu=pred, predicted_snr=snr))
    at_v, at_u = 400.0 + pair_offset[0] + 1.0, 80.0 + pair_offset[1] + 1.0
    if stand_in == 'faint-field-source':
        draw_gaussian_star(image, (at_v, at_u), peak_dn=8.0)
    else:
        image[round(at_v), round(at_u)] += hit_dn
        image[round(at_v), round(at_u) + 1] += hit_dn
    context = make_nav_context(image, extfov_margin_vu=(50, 50))
    result = StarUniqueMatchNav().navigate(features, context)
    assert result.spurious is True
    assert 'pair_contradicted' in capsys.readouterr().out


@pytest.mark.parametrize(('peak_dn', 'found'), [(100.0, True), (24.0, False), (420.0, False)])
def test_star_unique_match_a_source_votes_only_with_the_peak_the_star_should_show(
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
    peak_dn: float,
    found: bool,
) -> None:
    """At 10 DN per unit SNR an SNR-10 star peaks at 100 DN; 4 times off casts no vote."""
    image = np.zeros((100, 100))
    draw_gaussian_star(image, (50.0, 50.0), peak_dn=peak_dn)
    star = make_star_feature('star:UCAC4:0', predicted_vu=(50.0, 50.0), predicted_snr=10.0)
    det = StarUniqueMatchNav()._star_like_detection_at(
        image,
        star,
        (50.0, 50.0),
        1.0,
        search_half_vu=(2.4, 2.4),
        peak_per_snr=10.0,
        missing_mask_ext=np.zeros(image.shape, dtype=bool),
        saturated_mask_ext=np.zeros(image.shape, dtype=bool),
    )
    assert (det is not None) is found


def test_star_unique_match_one_star_region_is_an_ellipse(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A lone star inside the scaled square of a 32 px window but past its ellipse is refused."""
    image = np.zeros((300, 300), dtype=np.float64)
    technique = StarUniqueMatchNav()
    ellipse_px = 0.6 * 32.0
    side = ellipse_px * 0.85
    pred = (150.0, 150.0)
    draw_gaussian_star(image, (pred[0] + side, pred[1] + side), peak_dn=200.0, sigma=1.2)
    draw_gaussian_star(image, (40.0, 40.0), peak_dn=20.0, sigma=1.2)
    feature = make_star_feature('star:UCAC4:A', predicted_vu=pred, predicted_snr=60.0)
    result = technique.navigate([feature], make_nav_context(image))
    assert result.spurious is True
    assert 'one_star_detection_outside_ellipse' in capsys.readouterr().out


# A 300 x 600 padded frame whose image spans columns 140 through 459, as a 1024 px
# Cassini NAC frame is padded by 50 px across lines and 140 px across samples.
_WIDE_MARGIN_VU = (32, 140)
_WIDE_MARGIN_SHAPE = (300, 600)


def test_star_unique_match_reaches_the_image_through_the_wide_window(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """A pair predicted in the padding is found in the image through the window.

    Both stars are predicted 40 px left of the image, in the 140 px padding across
    samples, and a 45 px pointing error puts them in it.
    """
    image, features = _star_field(
        make_star_feature,
        draw_gaussian_star,
        _WIDE_MARGIN_SHAPE,
        [((100.0, 100.0), (0.0, 45.0)), ((200.0, 100.0), (0.0, 45.0))],
    )
    result = StarUniqueMatchNav().navigate(
        features, make_nav_context(image, extfov_margin_vu=_WIDE_MARGIN_VU)
    )
    assert result.spurious is False
    assert result.offset_px[1] == pytest.approx(45.0, abs=0.4)


def test_star_unique_match_finds_a_star_whose_window_a_ridge_outshines(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """A bright ridge across one star's window does not hide the star.

    The ridge, as a ring's edge crosses a wide window, holds the window's strongest
    peaks; none is an isolated point source, so the star beside it is taken.
    """
    image = np.zeros((300, 300), dtype=np.float64)
    planted = (2.0, -3.0)
    for u in np.arange(60.0, 140.0, 0.5):
        draw_gaussian_star(image, (85.0, u), peak_dn=60.0, sigma=1.5)
    draw_gaussian_star(image, (100.0 + planted[0], 100.0 + planted[1]), peak_dn=100.0, sigma=1.2)
    draw_gaussian_star(image, (200.0 + planted[0], 200.0 + planted[1]), peak_dn=100.0, sigma=1.2)
    feat_a = make_star_feature('star:UCAC4:A', predicted_vu=(100.0, 100.0), predicted_snr=60.0)
    feat_b = make_star_feature('star:UCAC4:B', predicted_vu=(200.0, 200.0), predicted_snr=58.0)
    result = StarUniqueMatchNav().navigate([feat_a, feat_b], make_nav_context(image))
    assert result.spurious is False
    assert result.offset_px[0] == pytest.approx(planted[0], abs=0.4)
    assert result.offset_px[1] == pytest.approx(planted[1], abs=0.4)


def test_star_unique_match_more_stars_outvote_a_coincident_pair(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """Three stars at one offset win over two brighter sources that agree at another.

    The brightest source in each of the two brightest stars' windows lies 10 rows and
    15 columns from its prediction, so those two sources cross-check each other; the
    three stars themselves, fainter, agree at the true offset and are backed by three.
    """
    image = np.zeros((400, 400), dtype=np.float64)
    planted = (2.0, -3.0)
    preds = [(100.0, 100.0), (100.0, 300.0), (300.0, 200.0)]
    for pv, pu in preds:
        draw_gaussian_star(image, (pv + planted[0], pu + planted[1]), peak_dn=100.0)
    for pv, pu in preds[:2]:
        draw_gaussian_star(image, (pv + 10.0, pu + 15.0), peak_dn=300.0)
    features = [
        make_star_feature(f'star:UCAC4:{k}', predicted_vu=pred, predicted_snr=60.0 - k)
        for k, pred in enumerate(preds)
    ]
    result = StarUniqueMatchNav().navigate(features, make_nav_context(image))
    assert result.spurious is False
    assert result.offset_px[0] == pytest.approx(planted[0], abs=0.4)
    assert result.offset_px[1] == pytest.approx(planted[1], abs=0.4)


def test_star_unique_match_reports_the_pair_nearest_all_its_stars(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """Of the pairs four agreeing stars form, the one nearest all four is reported.

    The brightest star lies 1.8 px from where the others put it, close enough to pass
    with any of them; a pair that includes it would report an offset 0.9 px off.
    """
    planted = (2.0, -3.0)
    image, features = _star_field(
        make_star_feature,
        draw_gaussian_star,
        (500, 500),
        [
            ((80.0, 80.0), (planted[0] + 1.8, planted[1])),
            ((80.0, 400.0), planted),
            ((400.0, 80.0), planted),
            ((400.0, 400.0), planted),
        ],
    )
    result = StarUniqueMatchNav().navigate(features, make_nav_context(image))
    assert result.spurious is False
    assert result.offset_px[0] == pytest.approx(planted[0], abs=0.2)
    assert result.offset_px[1] == pytest.approx(planted[1], abs=0.2)


@pytest.mark.parametrize(('absent_v', 'spurious'), [(150.0, True), (10.0, False)])
def test_star_unique_match_refuses_a_pair_where_two_brighter_stars_are_absent(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
    capsys: pytest.CaptureFixture[str],
    absent_v: float,
    spurious: bool,
) -> None:
    """Two stars brighter than the pair, on clear sky at its offset, show nothing there.

    Moving the second of them into the padding, where nothing can be seen, leaves one
    absent star, which a catalog star missing from the sky can explain.
    """
    rng = np.random.default_rng(754)
    image = rng.normal(0.0, 1.0, (300, 300))
    offset = (2.0, -3.0)
    stars = [
        ((100.0, 100.0), 90.0, False),
        ((absent_v, 200.0), 85.0, False),
        ((200.0, 80.0), 40.0, True),
        ((220.0, 220.0), 38.0, True),
    ]
    features = []
    for k, (pred, snr, drawn) in enumerate(stars):
        if drawn:
            draw_gaussian_star(image, (pred[0] + offset[0], pred[1] + offset[1]), peak_dn=80.0)
        features.append(make_star_feature(f'star:UCAC4:{k}', predicted_vu=pred, predicted_snr=snr))
    result = StarUniqueMatchNav().navigate(features, make_nav_context(image))
    assert result.spurious is spurious
    assert ('show nothing' in capsys.readouterr().out) is spurious


def test_star_unique_match_sources_fainter_than_the_stars_do_not_contradict_the_pair(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """Three other stars whose windows hold only sources a tenth as bright cast no vote.

    The three are predicted in the padding, so the pair's offset leaves them there, and
    the source 20 rows into the image from each is far fainter than the star should be.
    The three faint sources agree with one another and so form a pair backed by three
    stars, but the two bright stars, on clear sky where that pair puts them, show nothing
    there, so it is ruled out and the bright pair is the answer.
    """
    image = np.zeros((500, 500), dtype=np.float64)
    pair_offset = (2.0, -3.0)
    draw_gaussian_star(image, (200.0 + pair_offset[0], 100.0 + pair_offset[1]), peak_dn=200.0)
    draw_gaussian_star(image, (300.0 + pair_offset[0], 400.0 + pair_offset[1]), peak_dn=200.0)
    features = [
        make_star_feature('star:UCAC4:0', predicted_vu=(200.0, 100.0), predicted_snr=60.0),
        make_star_feature('star:UCAC4:1', predicted_vu=(300.0, 400.0), predicted_snr=58.0),
    ]
    for k, pu in enumerate((100.0, 250.0, 400.0)):
        draw_gaussian_star(image, (55.0, pu + 5.0), peak_dn=17.0)
        features.append(
            make_star_feature(f'star:UCAC4:{k + 2}', predicted_vu=(35.0, pu), predicted_snr=50.0)
        )
    context = make_nav_context(image, extfov_margin_vu=(50, 50))
    result = StarUniqueMatchNav().navigate(features, context)
    assert result.spurious is False
    assert result.offset_px[0] == pytest.approx(pair_offset[0], abs=0.4)
    assert result.offset_px[1] == pytest.approx(pair_offset[1], abs=0.4)


def test_star_unique_match_prefers_the_brighter_of_two_equally_backed_pairs(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """A faint copy of each star 15 rows and 11 columns away does not make the frame ambiguous.

    Each of the two stars has a source a twentieth as bright at the same shift, as a
    ghost image puts it, so the copies form a second pair backed by two stars.  The stars
    are the brighter pair by far.
    """
    image = np.zeros((400, 400), dtype=np.float64)
    planted = (2.0, -3.0)
    preds = [(100.0, 100.0), (250.0, 300.0)]
    for pv, pu in preds:
        draw_gaussian_star(image, (pv + planted[0], pu + planted[1]), peak_dn=200.0)
        draw_gaussian_star(image, (pv + planted[0] + 15.0, pu + planted[1] + 11.0), peak_dn=10.0)
    features = [
        make_star_feature(f'star:UCAC4:{k}', predicted_vu=pred, predicted_snr=60.0 - k)
        for k, pred in enumerate(preds)
    ]
    result = StarUniqueMatchNav().navigate(features, make_nav_context(image))
    assert result.spurious is False
    assert result.offset_px[0] == pytest.approx(planted[0], abs=0.4)
    assert result.offset_px[1] == pytest.approx(planted[1], abs=0.4)


def test_star_unique_match_two_equally_bright_pairs_are_ambiguous(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A copy half as bright as each star leaves two answers the stars cannot choose between."""
    image = np.zeros((400, 400), dtype=np.float64)
    planted = (2.0, -3.0)
    preds = [(100.0, 100.0), (250.0, 300.0)]
    for pv, pu in preds:
        draw_gaussian_star(image, (pv + planted[0], pu + planted[1]), peak_dn=200.0)
        draw_gaussian_star(image, (pv + planted[0] + 15.0, pu + planted[1] + 11.0), peak_dn=100.0)
    features = [
        make_star_feature(f'star:UCAC4:{k}', predicted_vu=pred, predicted_snr=60.0 - k)
        for k, pred in enumerate(preds)
    ]
    result = StarUniqueMatchNav().navigate(features, make_nav_context(image))
    assert result.spurious is True
    assert 'ambiguous_pairs' in capsys.readouterr().out


def test_star_unique_match_places_the_other_stars_with_the_fitted_rotation(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Stars 470 px from a pair 100 px long, rolled 0.5 deg with it, back that pair.

    The roll moves each far star 4 px from where the pair's translation alone puts it, so
    placed without the fitted rotation the far stars would be found elsewhere and refuse
    the pair, or at best leave it backed by fewer stars.
    """
    image = np.zeros((800, 800), dtype=np.float64)
    theta = math.radians(0.5)
    center = (400.0, 400.0)
    preds = [(380.0, 350.0), (380.0, 450.0), (60.0, 60.0), (60.0, 740.0), (740.0, 60.0)]
    for pv, pu in preds:
        dv, du = pv - center[0], pu - center[1]
        draw_gaussian_star(
            image,
            (
                center[0] + math.cos(theta) * dv - math.sin(theta) * du + 2.0,
                center[1] + math.sin(theta) * dv + math.cos(theta) * du - 3.0,
            ),
            peak_dn=200.0,
        )
    features = [
        make_star_feature(f'star:UCAC4:{k}', predicted_vu=pred, predicted_snr=60.0 - k)
        for k, pred in enumerate(preds)
    ]
    context = make_nav_context(image, fit_camera_rotation=True)
    result = StarUniqueMatchNav().navigate(features, context)
    assert result.spurious is False
    assert result.rotation_rad == pytest.approx(theta, abs=0.001)
    assert 'backed by 5 of 5' in capsys.readouterr().out


def _searching(retune: RetuneFactory, n_stars: int) -> None:
    """Search ``n_stars`` stars for pairs instead of the configured number."""
    retune(StarUniqueMatchNav, pair_search_stars=n_stars)


def test_star_unique_match_absent_stars_must_outnumber_the_stars_found(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
    retune: RetuneFactory,
) -> None:
    """Two bright stars absent at the offset do not refute it when two others are found there."""
    _searching(retune, 6)
    rng = np.random.default_rng(31)
    image = rng.normal(0.0, 1.0, (400, 400))
    offset = (2.0, -3.0)
    stars = [
        ((100.0, 100.0), 90.0, False),
        ((150.0, 300.0), 85.0, False),
        ((250.0, 80.0), 40.0, True),
        ((300.0, 300.0), 38.0, True),
        ((200.0, 200.0), 36.0, True),
        ((330.0, 150.0), 34.0, True),
    ]
    features = []
    for k, (pred, snr, drawn) in enumerate(stars):
        if drawn:
            draw_gaussian_star(image, (pred[0] + offset[0], pred[1] + offset[1]), peak_dn=80.0)
        features.append(make_star_feature(f'star:UCAC4:{k}', predicted_vu=pred, predicted_snr=snr))
    result = StarUniqueMatchNav().navigate(features, make_nav_context(image))
    assert result.spurious is False
    assert result.offset_px[0] == pytest.approx(offset[0], abs=0.4)


def test_star_unique_match_a_star_found_at_the_offset_outweighs_three_found_elsewhere(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
    retune: RetuneFactory,
) -> None:
    """Three other stars found elsewhere do not refute a pair a third star is found with."""
    _searching(retune, 6)
    image = np.zeros((500, 500), dtype=np.float64)
    pair_offset = (2.0, -3.0)
    stars = [
        ((80.0, 80.0), pair_offset, 60.0),
        ((80.0, 400.0), pair_offset, 58.0),
        ((250.0, 250.0), pair_offset, 56.0),
        ((400.0, 80.0), (-15.0, 10.0), 50.0),
        ((400.0, 400.0), (12.0, 14.0), 48.0),
        ((160.0, 160.0), (-8.0, -20.0), 46.0),
    ]
    features = []
    for k, (pred, offset, snr) in enumerate(stars):
        draw_gaussian_star(image, (pred[0] + offset[0], pred[1] + offset[1]), peak_dn=200.0)
        features.append(make_star_feature(f'star:UCAC4:{k}', predicted_vu=pred, predicted_snr=snr))
    context = make_nav_context(image, extfov_margin_vu=(50, 50))
    result = StarUniqueMatchNav().navigate(features, context)
    assert result.spurious is False
    assert result.offset_px[1] == pytest.approx(pair_offset[1], abs=0.4)


@pytest.mark.parametrize(('pair_v', 'spurious'), [(20.0, True), (120.0, False)])
def test_star_unique_match_one_absent_star_refutes_a_pair_predicted_in_the_padding(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
    pair_v: float,
    spurious: bool,
) -> None:
    """One brighter star absent where a pair puts it refutes the pair if both lie off the image.

    The pair's stars are predicted in the 32 px padding and found 15 rows in, where the
    pointing error would have to carry both; the brighter star the same offset puts on
    clear sky shows nothing.  Predicted inside the image, the pair needs two such stars.
    """
    rng = np.random.default_rng(41)
    image = rng.normal(0.0, 1.0, (300, 300))
    offset = (15.0, 3.0)
    preds = [(pair_v, 100.0), (pair_v + 5.0, 200.0)]
    for pv, pu in preds:
        draw_gaussian_star(image, (pv + offset[0], pu + offset[1]), peak_dn=80.0)
    features = [
        make_star_feature('star:UCAC4:0', predicted_vu=(180.0, 150.0), predicted_snr=90.0),
        make_star_feature('star:UCAC4:1', predicted_vu=preds[0], predicted_snr=40.0),
        make_star_feature('star:UCAC4:2', predicted_vu=preds[1], predicted_snr=38.0),
    ]
    result = StarUniqueMatchNav().navigate(features, make_nav_context(image))
    assert result.spurious is spurious


@pytest.mark.parametrize(
    'seen_preds',
    [[(60.0, 60.0), (80.0, 220.0)], [(60.0, 60.0)]],
    ids=['two-star', 'one-star'],
)
def test_star_unique_match_stars_put_in_lost_lines_are_not_absent(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
    seen_preds: list[tuple[float, float]],
) -> None:
    """Brighter stars the offset puts in lines that were never read do not refute it.

    Rows 200 on are lost and hold 0.0, as the orchestrator fills them.  The two brightest
    stars are predicted there, and the stars drawn on the read rows give the answer.
    """
    rng = np.random.default_rng(43)
    image = rng.normal(0.0, 1.0, (300, 300))
    offset = (2.0, -3.0)
    for pv, pu in seen_preds:
        draw_gaussian_star(image, (pv + offset[0], pu + offset[1]), peak_dn=80.0)
    missing = np.zeros(image.shape, dtype=bool)
    missing[200:, :] = True
    image[missing] = 0.0
    features = [
        make_star_feature('star:UCAC4:0', predicted_vu=(250.0, 100.0), predicted_snr=90.0),
        make_star_feature('star:UCAC4:1', predicted_vu=(240.0, 200.0), predicted_snr=85.0),
    ] + [
        make_star_feature(f'star:UCAC4:{k + 2}', predicted_vu=pred, predicted_snr=40.0 - k)
        for k, pred in enumerate(seen_preds)
    ]
    context = replace(make_nav_context(image), missing_data_mask_ext=missing)
    result = StarUniqueMatchNav().navigate(features, context)
    assert result.spurious is False
    assert result.offset_px == pytest.approx(offset, abs=0.4)


def test_star_unique_match_a_pair_star_seen_in_another_window_is_not_found_elsewhere(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """Fainter stars whose windows hold only the pair's own stars do not refute the pair.

    Two of the three fainter, unseen stars are predicted near the pair's stars, so each
    window's one star-like source is a star of the pair; it is that star, and votes
    against nothing.
    """
    image = np.zeros((400, 400), dtype=np.float64)
    pair_offset = (2.0, -3.0)
    a, b = (100.0, 100.0), (250.0, 300.0)
    for pv, pu in (a, b):
        draw_gaussian_star(image, (pv + pair_offset[0], pu + pair_offset[1]), peak_dn=200.0)
    draw_gaussian_star(image, (320.0, 90.0), peak_dn=170.0)
    features = [
        make_star_feature('star:UCAC4:0', predicted_vu=a, predicted_snr=60.0),
        make_star_feature('star:UCAC4:1', predicted_vu=b, predicted_snr=58.0),
        make_star_feature('star:UCAC4:2', predicted_vu=(90.0, 110.0), predicted_snr=50.0),
        make_star_feature('star:UCAC4:3', predicted_vu=(262.0, 291.0), predicted_snr=49.0),
        make_star_feature('star:UCAC4:4', predicted_vu=(305.0, 85.0), predicted_snr=48.0),
    ]
    result = StarUniqueMatchNav().navigate(features, make_nav_context(image))
    assert result.spurious is False
    assert result.offset_px[0] == pytest.approx(pair_offset[0], abs=0.4)


def test_star_unique_match_a_pair_its_brighter_stars_desert_loses_to_their_pair(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """Of two equally backed pairs, the one the two brighter stars are absent from is refuted."""
    image = np.zeros((400, 400), dtype=np.float64)
    first, second = (2.0, -3.0), (-9.0, 12.0)
    predictions = {
        'star:UCAC4:A': ((80.0, 80.0), first, 60.0),
        'star:UCAC4:B': ((80.0, 300.0), first, 55.0),
        'star:UCAC4:C': ((300.0, 80.0), second, 50.0),
        'star:UCAC4:D': ((300.0, 300.0), second, 45.0),
    }
    features = []
    for star_id, (pred, offset, snr) in predictions.items():
        draw_gaussian_star(image, (pred[0] + offset[0], pred[1] + offset[1]), peak_dn=200.0)
        features.append(make_star_feature(star_id, predicted_vu=pred, predicted_snr=snr))
    result = StarUniqueMatchNav().navigate(features, make_nav_context(image))
    assert result.spurious is False
    assert result.offset_px[0] == pytest.approx(first[0], abs=0.4)
    assert result.offset_px[1] == pytest.approx(first[1], abs=0.4)


def test_star_unique_match_a_star_listed_twice_is_one_star(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """Two catalog entries for one star leave it the uniquely bright star it is."""
    image = np.zeros((200, 200), dtype=np.float64)
    draw_gaussian_star(image, (102.0, 97.0), peak_dn=200.0, sigma=1.2)
    features = [
        make_star_feature('star:YBSC:1', predicted_vu=(100.0, 100.0), predicted_snr=60.0),
        make_star_feature('star:TYCHO2:1', predicted_vu=(100.4, 100.3), predicted_snr=59.0),
    ]
    result = StarUniqueMatchNav().navigate(features, make_nav_context(image))
    assert result.spurious is False
    assert result.offset_px[1] == pytest.approx(-3.0, abs=0.4)


def test_star_unique_match_leaves_a_missing_pixel_out_of_a_saturated_detection(
    make_star_feature: NavFeatureFactory,
    saturated_star_field: SaturatedStarFieldFactory,
) -> None:
    """A missing pixel beside a clipped core does not pull either detection path."""
    center = (50.3, 60.6)
    image, clipped = saturated_star_field((100, 100), [center])
    image[50, 63] = 3000.0
    missing = np.zeros(image.shape, dtype=bool)
    missing[50, 63] = True
    star = make_star_feature('star:UCAC4:0', predicted_vu=center, predicted_snr=60.0)
    technique = StarUniqueMatchNav()
    det = technique._isolated_detection_at(
        image,
        star,
        center,
        1.0,
        search_half_vu=(4.0, 4.0),
        missing_mask_ext=missing,
        saturated_mask_ext=clipped,
    )
    found = technique._star_sources(
        image,
        star,
        1.0,
        search_half_vu=(4.0, 4.0),
        missing_mask_ext=missing,
        saturated_mask_ext=clipped,
    )
    assert det is not None
    assert det == pytest.approx(center, abs=0.01)
    assert len(found) == 1
    assert found[0] == pytest.approx(center, abs=0.01)


def _lost_line_detection(
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
    lost_row: int,
) -> tuple[float, float] | None:
    """Return the isolated detection of a star at (50.4, 60.3) with row ``lost_row`` lost."""
    center = (50.4, 60.3)
    image = np.zeros((100, 100), dtype=np.float64)
    draw_gaussian_star(image, center, peak_dn=300.0, sigma=1.2)
    missing = np.zeros(image.shape, dtype=bool)
    missing[lost_row, :] = True
    image[missing] = 0.0
    star = make_star_feature('star:UCAC4:0', predicted_vu=center, predicted_snr=60.0)
    return StarUniqueMatchNav()._isolated_detection_at(
        image,
        star,
        center,
        1.0,
        search_half_vu=(4.0, 4.0),
        missing_mask_ext=missing,
        saturated_mask_ext=np.zeros(image.shape, dtype=bool),
    )


def test_star_unique_match_centers_a_star_beside_a_lost_line(
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """A line lost beside a star's core does not pull the detection off the star."""
    det = _lost_line_detection(make_star_feature, draw_gaussian_star, 53)
    assert det is not None
    assert det == pytest.approx((50.4, 60.3), abs=0.03)


def test_star_unique_match_has_no_isolated_detection_where_the_core_row_is_lost(
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """A line lost through a star's core leaves nothing valid to judge at the star."""
    assert _lost_line_detection(make_star_feature, draw_gaussian_star, 50) is None
