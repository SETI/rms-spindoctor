"""End-to-end tests for ``BodyDiscCorrelateNav``."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pytest
from tests.spindoctor.conftest import OVERRIDDEN_UPSAMPLE_FACTOR
from tests.spindoctor.nav_technique.conftest import (
    DiscImageFactory,
    NavContextFactory,
)

import spindoctor.nav_technique.nav_technique_body_disc as disc_module
from spindoctor.config import Config
from spindoctor.feature.feature import NavFeature, NavReliabilityBreakdown
from spindoctor.feature.feature_type import NavFeatureType
from spindoctor.feature.flags import BodyDiscFlags
from spindoctor.feature.geometry import BodyDiscGeometry
from spindoctor.nav_orchestrator.nav_context import NavContext
from spindoctor.nav_technique.diagnostics import BodyDiscDiagnostics
from spindoctor.nav_technique.nav_technique import ROTATION_UNOBSERVABLE_VARIANCE
from spindoctor.nav_technique.nav_technique_body_disc import (
    BodyDiscCorrelateNav,
)
from spindoctor.nav_technique.technique_result import NavTechniqueResult
from spindoctor.support.correlate import navigate_with_pyramid_kpeaks
from spindoctor.support.filters import NavFilterKind, NavFilterSpec
from spindoctor.support.image_quality import cosmic_ray_mask
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType


def _disc_template(
    *,
    bbox_extfov_vu: tuple[int, int, int, int],
    center_in_template_vu: tuple[float, float],
    radius: float,
) -> tuple[NDArrayFloatType, NDArrayBoolType]:
    """Build a postage-stamp BODY_DISC template (anti-aliased bright disc)."""
    h = bbox_extfov_vu[2] - bbox_extfov_vu[0]
    w = bbox_extfov_vu[3] - bbox_extfov_vu[1]
    vs, us = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
    rr = np.hypot(vs - center_in_template_vu[0], us - center_in_template_vu[1])
    inside = rr <= radius - 0.5
    outside = rr >= radius + 0.5
    ramp = np.clip(radius + 0.5 - rr, 0.0, 1.0)
    template_img = np.where(inside, 100.0, np.where(outside, 0.0, 100.0 * ramp)).astype(np.float64)
    template_mask: NDArrayBoolType = template_img > 1e-6
    return template_img, template_mask


def _make_disc_feature(
    body_name: str,
    *,
    extfov_shape: tuple[int, int],
    image_center_vu: tuple[float, float],
    radius: float,
    planted_offset_vu: tuple[float, float] = (0.0, 0.0),
    subject_range_km: float = 1.0e6,
    overflow_fraction: float = 0.0,
) -> NavFeature:
    """Build a BODY_DISC feature whose template is shifted by a planted offset.

    The template is a bright anti-aliased disc placed inside a postage-stamp
    bbox.  ``planted_offset_vu`` shifts the predicted center relative to the
    actual image center, so the technique should report
    ``offset_px = planted_offset_vu`` (predicted + offset = actual).
    """
    pred_v = image_center_vu[0] - planted_offset_vu[0]
    pred_u = image_center_vu[1] - planted_offset_vu[1]
    half_extent = round(radius) + 8
    v_min = max(0, round(pred_v - half_extent))
    u_min = max(0, round(pred_u - half_extent))
    v_max = min(extfov_shape[0], round(pred_v + half_extent))
    u_max = min(extfov_shape[1], round(pred_u + half_extent))
    bbox = (v_min, u_min, v_max, u_max)
    center_in_template = (pred_v - v_min, pred_u - u_min)
    template_img, template_mask = _disc_template(
        bbox_extfov_vu=bbox,
        center_in_template_vu=center_in_template,
        radius=radius,
    )
    return NavFeature(
        feature_id=f'body_disc:{body_name}',
        feature_type=NavFeatureType.BODY_DISC,
        source_model='body',
        geometry=BodyDiscGeometry(
            bbox_extfov_vu=bbox,
            predicted_center_vu=(pred_v, pred_u),
            overflow_fraction=overflow_fraction,
        ),
        subject_range_km=subject_range_km,
        position_cov_px=None,
        intensity_sigma_rel=0.05,
        preferred_filter=NavFilterSpec(kind=NavFilterKind.NONE),
        reliability=0.85,
        reliability_reasons=NavReliabilityBreakdown(
            visible_lit_fraction=1.0 - overflow_fraction,
            overflow_fraction=overflow_fraction,
        ),
        usable_types=frozenset({NavFeatureType.BODY_DISC}),
        flags=BodyDiscFlags(body_name=body_name, overflow_fov_fraction=overflow_fraction),
        template_img=template_img,
        template_mask=template_mask,
    )


def test_body_disc_correlate_recovers_planted_offset_single_body(
    disc_image: DiscImageFactory,
    make_nav_context: NavContextFactory,
) -> None:
    """One BODY_DISC against an anti-aliased disc image converges below 1 px."""
    shape = (160, 160)
    image_center = (80.0, 80.0)
    radius = 20.0
    image = disc_image(shape, image_center, radius)
    feature = _make_disc_feature(
        'moonA',
        extfov_shape=shape,
        image_center_vu=image_center,
        radius=radius,
        planted_offset_vu=(2.0, -3.0),
    )
    technique = BodyDiscCorrelateNav()
    context = make_nav_context(image, extfov_margin_vu=(16, 16))
    feasibility = technique.is_feasible([feature])
    assert feasibility.feasible is True
    assert feasibility.consumed_feature_count == 1
    result = technique.navigate([feature], context)
    assert result.offset_px[0] == pytest.approx(2.0, abs=1.0)
    assert result.offset_px[1] == pytest.approx(-3.0, abs=1.0)
    assert isinstance(result.diagnostics, BodyDiscDiagnostics)
    assert result.diagnostics.body_count == 1


def test_body_disc_correlate_multi_body_z_buffer_paint(
    disc_image: DiscImageFactory,
    make_nav_context: NavContextFactory,
) -> None:
    """Two BODY_DISC features fuse via Z-buffer paint and recover one offset."""
    shape = (220, 220)
    radius = 18.0
    centers = [(60.0, 70.0), (150.0, 140.0)]
    image = np.zeros(shape, dtype=np.float64)
    for c in centers:
        image += disc_image(shape, c, radius)
    image = np.clip(image, 0.0, 100.0)
    planted = (1.0, 1.5)
    features = [
        _make_disc_feature(
            f'moon_{i}',
            extfov_shape=shape,
            image_center_vu=c,
            radius=radius,
            planted_offset_vu=planted,
            # Vary subject_range so depth ordering is well-defined
            subject_range_km=1.0e6 * (i + 1),
        )
        for i, c in enumerate(centers)
    ]
    technique = BodyDiscCorrelateNav()
    context = make_nav_context(image, extfov_margin_vu=(16, 16))
    result = technique.navigate(features, context)
    assert result.offset_px[0] == pytest.approx(planted[0], abs=1.0)
    assert result.offset_px[1] == pytest.approx(planted[1], abs=1.0)
    assert isinstance(result.diagnostics, BodyDiscDiagnostics)
    assert result.diagnostics.body_count == 2


def test_body_disc_correlate_infeasible_on_empty_input() -> None:
    technique = BodyDiscCorrelateNav()
    report = technique.is_feasible([])
    assert report.feasible is False
    assert 'no_body_disc_features' in report.reason


def test_body_disc_correlate_infeasible_when_no_template(
    disc_image: DiscImageFactory,
) -> None:
    """A BODY_DISC feature without a template payload is rejected."""
    feature = NavFeature(
        feature_id='body_disc:no_template',
        feature_type=NavFeatureType.BODY_DISC,
        source_model='body',
        geometry=BodyDiscGeometry(
            bbox_extfov_vu=(0, 0, 10, 10),
            predicted_center_vu=(5.0, 5.0),
            overflow_fraction=0.0,
        ),
        subject_range_km=1.0e6,
        position_cov_px=None,
        intensity_sigma_rel=0.0,
        preferred_filter=NavFilterSpec(kind=NavFilterKind.NONE),
        reliability=0.7,
        reliability_reasons=NavReliabilityBreakdown(visible_lit_fraction=1.0),
        usable_types=frozenset({NavFeatureType.BODY_DISC}),
        flags=BodyDiscFlags(body_name='no_template'),
    )
    technique = BodyDiscCorrelateNav()
    report = technique.is_feasible([feature])
    assert report.feasible is False


@pytest.fixture
def at_edge_disc_result(
    disc_image: DiscImageFactory,
    make_nav_context: NavContextFactory,
) -> NavTechniqueResult:
    """Build a BodyDiscCorrelateNav result whose offset hits the search-window edge.

    Plants a disc at exactly the search-window axis bound, runs
    ``BodyDiscCorrelateNav``, and returns the resulting
    :class:`NavTechniqueResult` for the at-edge / hard-zero assertions
    to consume.  Splitting into a fixture lets each property be
    asserted in its own test so a regression points at the failing
    branch directly.
    """
    shape = (160, 160)
    image_center = (80.0, 80.0)
    radius = 16.0
    image = disc_image(shape, image_center, radius)
    margin = 5
    feature = _make_disc_feature(
        'edge_moon',
        extfov_shape=shape,
        image_center_vu=image_center,
        radius=radius,
        planted_offset_vu=(float(margin), 0.0),
    )
    technique = BodyDiscCorrelateNav()
    context = make_nav_context(image, extfov_margin_vu=(margin, margin))
    return technique.navigate([feature], context)


def test_body_disc_correlate_marks_at_edge_when_offset_hits_window(
    at_edge_disc_result: NavTechniqueResult,
) -> None:
    """The pyramid wrapper flags the boundary peak as ``at_edge``."""
    assert at_edge_disc_result.at_edge is True


def test_body_disc_correlate_at_edge_forces_zero_confidence(
    at_edge_disc_result: NavTechniqueResult,
) -> None:
    """The ``hard_zero_if={'at_edge': True}`` gate drives confidence to 0."""
    assert at_edge_disc_result.confidence == pytest.approx(0.0)


def test_body_disc_correlate_registered_with_navtechnique_registry() -> None:
    from spindoctor.nav_technique.nav_technique import NavTechnique

    assert BodyDiscCorrelateNav in NavTechnique._registry


def test_body_disc_diagnostics_records_peak_to_runner_up_ratio(
    disc_image: DiscImageFactory,
    make_nav_context: NavContextFactory,
) -> None:
    """A clean single-body scene reports peak-to-runner-up ratio > 1.0."""
    shape = (160, 160)
    image_center = (80.0, 80.0)
    radius = 20.0
    image = disc_image(shape, image_center, radius)
    feature = _make_disc_feature(
        'moonA',
        extfov_shape=shape,
        image_center_vu=image_center,
        radius=radius,
        planted_offset_vu=(1.0, 1.0),
    )
    technique = BodyDiscCorrelateNav()
    context = make_nav_context(image, extfov_margin_vu=(16, 16))
    result = technique.navigate([feature], context)
    assert isinstance(result.diagnostics, BodyDiscDiagnostics)
    assert result.diagnostics.peak_to_runner_up_ratio > 1.0


def test_body_disc_diagnostics_records_consistency_and_quality(
    disc_image: DiscImageFactory,
    make_nav_context: NavContextFactory,
) -> None:
    """The clean planted-offset case reports sub-pixel consistency and positive ncc_peak."""
    shape = (160, 160)
    image_center = (80.0, 80.0)
    radius = 20.0
    image = disc_image(shape, image_center, radius)
    feature = _make_disc_feature(
        'moonA',
        extfov_shape=shape,
        image_center_vu=image_center,
        radius=radius,
        planted_offset_vu=(1.0, 1.0),
    )
    technique = BodyDiscCorrelateNav()
    context = make_nav_context(image, extfov_margin_vu=(16, 16))
    result = technique.navigate([feature], context)
    assert isinstance(result.diagnostics, BodyDiscDiagnostics)
    assert result.diagnostics.ncc_peak > 0.0
    assert result.diagnostics.consistency_px < 1.0


def _navigate_with_rotation_fitting(
    disc_image: DiscImageFactory, make_nav_context: NavContextFactory
) -> tuple[NavFeature, NavTechniqueResult]:
    """Navigate a lone disc, 1 px off its prediction on each axis, with rotation fitting on.

    Parameters:
        disc_image: The ``disc_image`` fixture.
        make_nav_context: The ``make_nav_context`` fixture.

    Returns:
        The disc's feature and the technique's result.
    """
    image = disc_image((120, 120), (60.0, 60.0), 15.0)
    feature = _make_disc_feature(
        'moonA',
        extfov_shape=(120, 120),
        image_center_vu=(60.0, 60.0),
        radius=15.0,
        planted_offset_vu=(1.0, -1.0),
    )
    context = make_nav_context(
        image, extfov_margin_vu=(8, 8), fit_camera_rotation=True, max_rotation_deg=5.0
    )
    return feature, BodyDiscCorrelateNav().navigate([feature], context)


def test_body_disc_with_rotation_fitting_leaves_out_the_angle(
    disc_image: DiscImageFactory,
    make_nav_context: NavContextFactory,
) -> None:
    """A disc does not measure the roll, so its angle carries the unobservable sentinel."""
    _, result = _navigate_with_rotation_fitting(disc_image, make_nav_context)
    assert result.covariance_px2[2, 2] == pytest.approx(ROTATION_UNOBSERVABLE_VARIANCE)


def test_body_disc_with_rotation_fitting_reports_its_pivot(
    disc_image: DiscImageFactory,
    make_nav_context: NavContextFactory,
) -> None:
    """The disc's shift is measured at the body's predicted center, for conversion."""
    feature, result = _navigate_with_rotation_fitting(disc_image, make_nav_context)
    assert isinstance(feature.geometry, BodyDiscGeometry)
    assert result.abstained_pivot_vu == pytest.approx(feature.geometry.predicted_center_vu)


def test_body_disc_pivot_leaves_out_a_disc_wholly_on_unread_pixels(
    disc_image: DiscImageFactory,
    make_nav_context: NavContextFactory,
) -> None:
    """A disc wholly on unread pixels moves no shift, so the pivot is the read disc's center."""
    shape = (120, 240)
    image = disc_image(shape, (60.0, 60.0), 15.0)
    seen, hidden = (
        _make_disc_feature(
            name,
            extfov_shape=shape,
            image_center_vu=center,
            radius=15.0,
            planted_offset_vu=(1.0, -1.0),
            subject_range_km=range_km,
        )
        for name, center, range_km in (
            ('moonA', (60.0, 60.0), 1.0e6),
            ('moonB', (60.0, 180.0), 2.0e6),
        )
    )
    sensor_mask = np.ones(shape, dtype=bool)
    sensor_mask[:, 120:] = False
    context = dataclasses.replace(
        make_nav_context(
            image, extfov_margin_vu=(8, 8), fit_camera_rotation=True, max_rotation_deg=5.0
        ),
        sensor_mask_ext=sensor_mask,
    )
    result = BodyDiscCorrelateNav().navigate([seen, hidden], context)
    assert isinstance(seen.geometry, BodyDiscGeometry)
    assert result.abstained_pivot_vu == pytest.approx(seen.geometry.predicted_center_vu)


def test_body_disc_pivot_leaves_out_a_disc_wholly_behind_a_nearer_disc(
    disc_image: DiscImageFactory,
    make_nav_context: NavContextFactory,
) -> None:
    """A disc a nearer disc covers whole adds nothing to the composite or the pivot."""
    shape = (120, 120)
    image = disc_image(shape, (60.0, 60.0), 20.0)
    near, behind = (
        _make_disc_feature(
            name,
            extfov_shape=shape,
            image_center_vu=center,
            radius=radius,
            planted_offset_vu=(1.0, -1.0),
            subject_range_km=range_km,
        )
        for name, center, radius, range_km in (
            ('moonA', (60.0, 60.0), 20.0, 1.0e6),
            ('moonB', (60.0, 65.0), 8.0, 2.0e6),
        )
    )
    context = make_nav_context(
        image, extfov_margin_vu=(8, 8), fit_camera_rotation=True, max_rotation_deg=5.0
    )
    result = BodyDiscCorrelateNav().navigate([near, behind], context)
    assert isinstance(near.geometry, BodyDiscGeometry)
    assert result.abstained_pivot_vu == pytest.approx(near.geometry.predicted_center_vu)


def _navigate_with_cov_terms(
    monkeypatch: pytest.MonkeyPatch,
    feature: NavFeature,
    context: NavContext,
    *,
    size_frac: float,
    floor_px: float,
) -> NDArrayFloatType:
    """Navigate with the localization term off and the given size and floor terms.

    Parameters:
        monkeypatch: Installs the tuning on :class:`BodyDiscCorrelateNav`.
        feature: The disc feature.
        context: The navigation context.
        size_frac: The size-proportional model-error fraction.
        floor_px: The model-error floor in pixels.

    Returns:
        The result's covariance.
    """
    # The technique is built first, so the configuration is read and the tuning the test
    # replaces is the class's own, which is what ``monkeypatch`` restores.
    tuning = dataclasses.replace(
        BodyDiscCorrelateNav().tuning,
        localization_uncertainty_scale=0.0,
        model_error_size_frac=size_frac,
        model_error_floor_px=floor_px,
    )
    monkeypatch.setattr(BodyDiscCorrelateNav, 'tuning', tuning)
    return np.asarray(BodyDiscCorrelateNav().navigate([feature], context).covariance_px2)


def _consistency_tol(monkeypatch: pytest.MonkeyPatch, *, fraction: float, max_px: float) -> float:
    """Return the consistency cap for a 56 px disc under the given tuning.

    Parameters:
        monkeypatch: Installs the tuning on :class:`BodyDiscCorrelateNav`.
        fraction: The migration allowed per pixel of body extent.
        max_px: The smallest cap in pixels.

    Returns:
        The cap in pixels.
    """
    tuning = dataclasses.replace(
        BodyDiscCorrelateNav().tuning,
        consistency_max_fraction_of_diameter=fraction,
        consistency_max_px=max_px,
    )
    monkeypatch.setattr(BodyDiscCorrelateNav, 'tuning', tuning)
    feature = _make_disc_feature(
        'moonA', extfov_shape=(160, 160), image_center_vu=(80.0, 80.0), radius=20.0
    )
    return BodyDiscCorrelateNav()._consistency_tol_for([feature])


def test_consistency_tol_takes_the_scaled_cap_when_it_is_larger(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A large body's cap is its extent times the fraction, which exceeds the smallest cap."""
    assert _consistency_tol(monkeypatch, fraction=0.1, max_px=5.0) == pytest.approx(5.6)


def test_consistency_tol_takes_the_least_cap_when_it_is_larger(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A small body's cap is the smallest cap, which exceeds its extent times the fraction."""
    assert _consistency_tol(monkeypatch, fraction=0.01, max_px=5.0) == pytest.approx(5.0)


def test_body_disc_model_error_floor_inflates_covariance(
    disc_image: DiscImageFactory,
    make_nav_context: NavContextFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """model_error_floor_px adds exactly its square to the covariance diagonal.

    The peak-curvature covariance measures statistical precision only; the
    floor (calibrated against the simulated-scene campaign) carries the
    size-independent pointing / interpolation model error.  Isolate the floor
    by zeroing the localization and size terms in both runs.
    """
    shape = (160, 160)
    image_center = (80.0, 80.0)
    radius = 20.0
    image = disc_image(shape, image_center, radius)
    feature = _make_disc_feature(
        'moonA',
        extfov_shape=shape,
        image_center_vu=image_center,
        radius=radius,
        planted_offset_vu=(2.0, -3.0),
    )
    context = make_nav_context(image, extfov_margin_vu=(16, 16))
    cov_bare = _navigate_with_cov_terms(monkeypatch, feature, context, size_frac=0.0, floor_px=0.0)
    cov_floored = _navigate_with_cov_terms(
        monkeypatch, feature, context, size_frac=0.0, floor_px=0.8
    )
    for axis in (0, 1):
        assert cov_floored[axis, axis] == pytest.approx(cov_bare[axis, axis] + 0.8**2, rel=1e-9)


def test_body_disc_size_term_scales_covariance_with_diameter(
    disc_image: DiscImageFactory,
    make_nav_context: NavContextFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """model_error_size_frac adds (frac * body_diameter)**2 to the diagonal."""
    shape = (160, 160)
    image_center = (80.0, 80.0)
    radius = 20.0
    image = disc_image(shape, image_center, radius)
    feature = _make_disc_feature(
        'moonA',
        extfov_shape=shape,
        image_center_vu=image_center,
        radius=radius,
        planted_offset_vu=(2.0, -3.0),
    )
    context = make_nav_context(image, extfov_margin_vu=(16, 16))
    size_px = BodyDiscCorrelateNav._max_body_extent_px([feature])
    cov_bare = _navigate_with_cov_terms(monkeypatch, feature, context, size_frac=0.0, floor_px=0.0)
    cov_sized = _navigate_with_cov_terms(
        monkeypatch, feature, context, size_frac=0.05, floor_px=0.0
    )
    expected_extra = (0.05 * size_px) ** 2
    assert expected_extra > 0.0
    for axis in (0, 1):
        assert cov_sized[axis, axis] == pytest.approx(
            cov_bare[axis, axis] + expected_extra, rel=1e-9
        )


def test_body_disc_adds_the_feature_shape_covariance(
    disc_image: DiscImageFactory,
    make_nav_context: NavContextFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The disc feature's position covariance is added to the result's covariance."""
    shape = (160, 160)
    image_center = (80.0, 80.0)
    radius = 20.0
    image = disc_image(shape, image_center, radius)
    feature = _make_disc_feature(
        'moonA',
        extfov_shape=shape,
        image_center_vu=image_center,
        radius=radius,
        planted_offset_vu=(2.0, -3.0),
    )
    shaped = dataclasses.replace(feature, position_cov_px=np.diag([1.5**2, 1.5**2]))
    context = make_nav_context(image, extfov_margin_vu=(16, 16))
    cov_bare = _navigate_with_cov_terms(monkeypatch, feature, context, size_frac=0.0, floor_px=0.0)
    cov_shaped = _navigate_with_cov_terms(monkeypatch, shaped, context, size_frac=0.0, floor_px=0.0)
    for axis in (0, 1):
        assert cov_shaped[axis, axis] == pytest.approx(cov_bare[axis, axis] + 1.5**2, rel=1e-9)


def test_body_disc_leaves_out_the_shape_covariance_of_an_unread_disc(
    disc_image: DiscImageFactory,
    make_nav_context: NavContextFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The disc leaves out the shape term of a second disc wholly on unread pixels."""
    shape = (120, 240)
    image = disc_image(shape, (60.0, 60.0), 15.0)
    seen, hidden = (
        _make_disc_feature(
            name,
            extfov_shape=shape,
            image_center_vu=center,
            radius=15.0,
            planted_offset_vu=(1.0, -1.0),
            subject_range_km=range_km,
        )
        for name, center, range_km in (
            ('moonA', (60.0, 60.0), 1.0e6),
            ('moonB', (60.0, 180.0), 2.0e6),
        )
    )
    sensor_mask = np.ones(shape, dtype=bool)
    sensor_mask[:, 120:] = False
    context = dataclasses.replace(
        make_nav_context(image, extfov_margin_vu=(8, 8)), sensor_mask_ext=sensor_mask
    )
    shaped = dataclasses.replace(hidden, position_cov_px=np.diag([4.0**2, 4.0**2]))
    tuning = dataclasses.replace(
        BodyDiscCorrelateNav().tuning,
        localization_uncertainty_scale=0.0,
        model_error_size_frac=0.0,
        model_error_floor_px=0.0,
    )
    monkeypatch.setattr(BodyDiscCorrelateNav, 'tuning', tuning)
    cov_bare = np.asarray(BodyDiscCorrelateNav().navigate([seen, hidden], context).covariance_px2)
    cov_shaped = np.asarray(BodyDiscCorrelateNav().navigate([seen, shaped], context).covariance_px2)
    np.testing.assert_allclose(cov_shaped, cov_bare, rtol=1e-12, atol=0.0)


def test_body_disc_adds_the_largest_shape_covariance_of_the_read_discs(
    disc_image: DiscImageFactory,
    make_nav_context: NavContextFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With two read discs, the disc adds only the larger of their shape terms."""
    shape = (120, 240)
    image = disc_image(shape, (60.0, 60.0), 15.0)
    near, far = (
        _make_disc_feature(
            name,
            extfov_shape=shape,
            image_center_vu=center,
            radius=15.0,
            planted_offset_vu=(1.0, -1.0),
            subject_range_km=range_km,
        )
        for name, center, range_km in (
            ('moonA', (60.0, 60.0), 1.0e6),
            ('moonB', (60.0, 180.0), 2.0e6),
        )
    )
    context = make_nav_context(image, extfov_margin_vu=(8, 8))
    shaped = [
        dataclasses.replace(near, position_cov_px=np.diag([2.0**2, 2.0**2])),
        dataclasses.replace(far, position_cov_px=np.diag([3.0**2, 3.0**2])),
    ]
    tuning = dataclasses.replace(
        BodyDiscCorrelateNav().tuning,
        localization_uncertainty_scale=0.0,
        model_error_size_frac=0.0,
        model_error_floor_px=0.0,
    )
    monkeypatch.setattr(BodyDiscCorrelateNav, 'tuning', tuning)
    cov_bare = np.asarray(BodyDiscCorrelateNav().navigate([near, far], context).covariance_px2)
    cov_shaped = np.asarray(BodyDiscCorrelateNav().navigate(shaped, context).covariance_px2)
    for axis in (0, 1):
        assert cov_shaped[axis, axis] == pytest.approx(cov_bare[axis, axis] + 3.0**2, rel=1e-9)


def _record_pyramid_refinements(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record the final-pass refinement of every pyramid the disc technique runs.

    Parameters:
        monkeypatch: The pytest monkeypatch fixture.

    Returns:
        The list each pyramid call appends its refinement to; a call that names none
        records the default.
    """
    calls: list[str] = []

    def _spy(*args: Any, **kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs.get('final_refinement', 'cross_power'))
        return navigate_with_pyramid_kpeaks(*args, **kwargs)

    monkeypatch.setattr(disc_module, 'navigate_with_pyramid_kpeaks', _spy)
    return calls


def test_body_disc_translation_refines_on_the_highpass_cross_power(
    monkeypatch: pytest.MonkeyPatch,
    disc_image: DiscImageFactory,
    make_nav_context: NavContextFactory,
) -> None:
    """The translation-only correlation refines its final pass on the high-pass surface."""
    calls = _record_pyramid_refinements(monkeypatch)
    shape = (160, 160)
    feature = _make_disc_feature(
        'moonA', extfov_shape=shape, image_center_vu=(80.0, 80.0), radius=20.0
    )
    context = make_nav_context(disc_image(shape, (80.0, 80.0), 20.0), extfov_margin_vu=(16, 16))
    BodyDiscCorrelateNav().navigate([feature], context)
    assert calls == ['highpass_cross_power']


def test_body_disc_with_rotation_fitting_runs_one_translation_correlation(
    monkeypatch: pytest.MonkeyPatch,
    disc_image: DiscImageFactory,
    make_nav_context: NavContextFactory,
) -> None:
    """With rotation fitting on, the disc searches no angle: one correlation, as without."""
    calls = _record_pyramid_refinements(monkeypatch)
    _navigate_with_rotation_fitting(disc_image, make_nav_context)
    assert calls == ['highpass_cross_power']


def test_body_disc_correlation_reads_the_configured_upsample_factor(
    monkeypatch: pytest.MonkeyPatch,
    disc_image: DiscImageFactory,
    make_nav_context: NavContextFactory,
    upsample_override_config: Config,
) -> None:
    """The correlation runs at the upsample factor the configuration sets."""
    seen: list[int] = []

    def _record(**kwargs: Any) -> Any:
        seen.append(kwargs['upsample_factor'])
        return navigate_with_pyramid_kpeaks(**kwargs)

    monkeypatch.setattr(disc_module, 'navigate_with_pyramid_kpeaks', _record)
    shape = (160, 160)
    feature = _make_disc_feature(
        'moonA',
        extfov_shape=shape,
        image_center_vu=(80.0, 80.0),
        radius=20.0,
        planted_offset_vu=(2.0, -3.0),
    )
    context = make_nav_context(disc_image(shape, (80.0, 80.0), 20.0), extfov_margin_vu=(16, 16))
    BodyDiscCorrelateNav(config=upsample_override_config).navigate([feature], context)
    assert seen == [OVERRIDDEN_UPSAMPLE_FACTOR]


def _outside_light_shift(image: NDArrayFloatType, make_nav_context: NavContextFactory) -> float:
    """Navigate a 20 px disc at (80, 80) and return its outside-light shift.

    Parameters:
        image: The 160 x 160 frame.
        make_nav_context: The navigation-context factory fixture.

    Returns:
        The diagnostics' ``outside_light_shift_px``.
    """
    feature = _make_disc_feature(
        'moonA',
        extfov_shape=(160, 160),
        image_center_vu=(80.0, 80.0),
        radius=20.0,
        planted_offset_vu=(2.0, -3.0),
    )
    context = make_nav_context(image, extfov_margin_vu=(16, 16))
    diagnostics = BodyDiscCorrelateNav().navigate([feature], context).diagnostics
    assert isinstance(diagnostics, BodyDiscDiagnostics)
    return diagnostics.outside_light_shift_px


def test_body_disc_measures_the_pull_of_a_crescent_beside_the_limb(
    disc_image: DiscImageFactory,
    make_nav_context: NavContextFactory,
) -> None:
    """A bright far body's crescent against the limb moves the answer without it."""
    image = disc_image((160, 160), (80.0, 80.0), 20.0)
    far_body = disc_image((160, 160), (80.0, 50.0), 20.0)
    image = np.where(image > 0.0, image, 4.0 * far_body)
    assert _outside_light_shift(image, make_nav_context) > 0.1


def test_body_disc_outside_light_shift_is_small_on_a_lone_disc(
    disc_image: DiscImageFactory,
    make_nav_context: NavContextFactory,
) -> None:
    """With nothing beside the limb, replacing the far light hardly moves the answer."""
    image = disc_image((160, 160), (80.0, 80.0), 20.0)
    assert _outside_light_shift(image, make_nav_context) < 0.02


def test_body_disc_outside_light_shift_adds_its_square_to_covariance(
    disc_image: DiscImageFactory,
    make_nav_context: NavContextFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The outside-light shift enters the covariance as one sigma on each axis."""
    shifts = iter([0.0, 0.7])

    def _with_shift(**kwargs: Any) -> dict[str, Any]:
        result = navigate_with_pyramid_kpeaks(**kwargs)
        result['outside_light_shift_px'] = next(shifts)
        return result

    monkeypatch.setattr(disc_module, 'navigate_with_pyramid_kpeaks', _with_shift)
    feature = _make_disc_feature(
        'moonA',
        extfov_shape=(160, 160),
        image_center_vu=(80.0, 80.0),
        radius=20.0,
        planted_offset_vu=(2.0, -3.0),
    )
    context = make_nav_context(
        disc_image((160, 160), (80.0, 80.0), 20.0), extfov_margin_vu=(16, 16)
    )
    cov_none = np.asarray(BodyDiscCorrelateNav().navigate([feature], context).covariance_px2)
    cov_pulled = np.asarray(BodyDiscCorrelateNav().navigate([feature], context).covariance_px2)
    assert np.diag(cov_pulled) == pytest.approx(np.diag(cov_none) + 0.7**2, rel=1e-9)


def _covariance_with_window_stops(
    stops: list[tuple[bool, bool]],
    disc_image: DiscImageFactory,
    make_nav_context: NavContextFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> list[NavTechniqueResult]:
    """Navigate one disc once per entry of ``stops``, with the refinement reporting it.

    Parameters:
        stops: The ``window_stopped_vu`` each navigation's correlation reports.
        disc_image: The disc-image factory fixture.
        make_nav_context: The navigation-context factory fixture.
        monkeypatch: Installs the stand-in for the correlation.

    Returns:
        One result per entry.
    """
    reports = iter(stops)

    def _with_stop(**kwargs: Any) -> dict[str, Any]:
        result = navigate_with_pyramid_kpeaks(**kwargs)
        result['window_stopped_vu'] = next(reports)
        return result

    monkeypatch.setattr(disc_module, 'navigate_with_pyramid_kpeaks', _with_stop)
    feature = _make_disc_feature(
        'moonA',
        extfov_shape=(160, 160),
        image_center_vu=(80.0, 80.0),
        radius=20.0,
        planted_offset_vu=(2.0, -3.0),
    )
    context = make_nav_context(
        disc_image((160, 160), (80.0, 80.0), 20.0), extfov_margin_vu=(16, 16)
    )
    return [BodyDiscCorrelateNav().navigate([feature], context) for _ in stops]


@pytest.mark.parametrize(
    ('stops_vu', 'added_vu'),
    [((True, False), (0.25, 0.0)), ((False, True), (0.0, 0.25)), ((True, True), (0.25, 0.25))],
)
def test_body_disc_window_stop_adds_the_half_width_squared_on_that_axis_only(
    stops_vu: tuple[bool, bool],
    added_vu: tuple[float, float],
    disc_image: DiscImageFactory,
    make_nav_context: NavContextFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each stopped axis gains 0.25 px squared of variance, and an unstopped axis none."""
    free, stopped = _covariance_with_window_stops(
        [(False, False), stops_vu], disc_image, make_nav_context, monkeypatch
    )
    diff = np.asarray(stopped.covariance_px2) - np.asarray(free.covariance_px2)
    assert diff == pytest.approx(np.diag(added_vu), abs=1e-12)


def test_body_disc_records_the_axes_where_the_refinement_stopped(
    disc_image: DiscImageFactory,
    make_nav_context: NavContextFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The diagnostics carry the stop per axis, and the answer stays unflagged."""
    (result,) = _covariance_with_window_stops(
        [(False, True)], disc_image, make_nav_context, monkeypatch
    )
    assert isinstance(result.diagnostics, BodyDiscDiagnostics)
    assert (result.diagnostics.window_stopped_v, result.diagnostics.window_stopped_u) == (
        False,
        True,
    )
    assert result.spurious is False


def _hits_context(
    make_nav_context: NavContextFactory, disc_image: DiscImageFactory, *, body_at_shift: bool
) -> tuple[NavContext, NDArrayFloatType, NDArrayBoolType]:
    """Build a frame whose cosmic-ray track sits inside the template shifted by (5, 5).

    The track is a bright band three pixels tall.  The hit mask is the one the
    pipeline builds, ``cosmic_ray_mask``, run on the frame.

    The template is a disc of radius 20 at the frame's center.  With
    ``body_at_shift`` the frame also holds that disc at the shift; without it the
    frame holds only noise and the hits.

    Parameters:
        make_nav_context: The NavContext factory fixture.
        disc_image: The disc image factory fixture.
        body_at_shift: Whether the body's light lies at the shift.

    Returns:
        The context, the template, and the template's mask.
    """
    shape = (120, 120)
    template_img = disc_image(shape, (60.0, 60.0), 20.0)
    template_mask = template_img > 1e-6
    rng = np.random.default_rng(1065)
    image = rng.normal(scale=1.0, size=shape)
    if body_at_shift:
        image += disc_image(shape, (65.0, 65.0), 20.0)
    track = np.zeros(shape, dtype=bool)
    track[60:63, 55:75] = True
    image = np.where(track, 5000.0, image)
    hits = cosmic_ray_mask(image, image_noise_sigma=1.0)
    context = dataclasses.replace(make_nav_context(image), cosmic_ray_mask_ext=hits)
    return context, template_img, template_mask


@pytest.mark.parametrize(('body_at_shift', 'expected'), [(False, False), (True, True)])
def test_peak_holds_without_hits_only_where_the_body_is(
    make_nav_context: NavContextFactory,
    disc_image: DiscImageFactory,
    body_at_shift: bool,
    expected: bool,
) -> None:
    """A peak resting on cosmic-ray hits fails the check; one on the body passes it."""
    context, template_img, template_mask = _hits_context(
        make_nav_context, disc_image, body_at_shift=body_at_shift
    )
    holds = BodyDiscCorrelateNav()._peak_holds_without_hits(
        context, template_img, template_mask, peak_vu=(5, 5), use_gradient=False
    )
    assert holds is expected
