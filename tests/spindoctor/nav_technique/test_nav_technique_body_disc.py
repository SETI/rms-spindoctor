"""End-to-end tests for ``BodyDiscCorrelateNav``."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pytest
from scipy.ndimage import affine_transform
from tests.spindoctor.conftest import OVERRIDDEN_UPSAMPLE_FACTOR
from tests.spindoctor.nav_technique.conftest import (
    DiscImageFactory,
    DrawGaussianStarFactory,
    NavContextFactory,
    NavFeatureFactory,
    RetuneFactory,
    boresight_ext_vu,
    rolled_predicted_vu,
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
from spindoctor.nav_technique.nav_technique_star_field import StarFieldFromCatalogNav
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


def test_body_disc_3dof_emits_3x3_covariance(
    disc_image: DiscImageFactory,
    make_nav_context: NavContextFactory,
) -> None:
    """A planted offset under fit_camera_rotation produces a 3x3 covariance.

    The translation block and the rotation estimate come from the rotation search.
    """
    shape = (120, 120)
    image_center = (60.0, 60.0)
    radius = 15.0
    image = disc_image(shape, image_center, radius)
    feature = _make_disc_feature(
        'moonA',
        extfov_shape=shape,
        image_center_vu=image_center,
        radius=radius,
        planted_offset_vu=(1.0, -1.0),
    )
    technique = BodyDiscCorrelateNav()
    context = make_nav_context(
        image,
        extfov_margin_vu=(8, 8),
        fit_camera_rotation=True,
        max_rotation_deg=5.0,
    )
    result = technique.navigate([feature], context)
    assert result.covariance_px2.shape == (3, 3)
    assert result.rotation_rad is not None
    # No rotation planted.
    assert abs(result.rotation_rad) <= np.deg2rad(0.5)
    assert result.sigma_rotation_rad is not None
    # Wider abs tolerance than the 2-DoF case: the pyramid runs at the
    # refined rotation, which on a circular disc is free to wander.
    assert result.offset_px[0] == pytest.approx(1.0, abs=1.5)
    assert result.offset_px[1] == pytest.approx(-1.0, abs=1.5)


def test_body_disc_unmeasured_angle_carries_the_sentinel(
    disc_image: DiscImageFactory,
    make_nav_context: NavContextFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An angle the curvature does not measure is reported with the unobservable sentinel."""
    monkeypatch.setattr(disc_module, '_rotation_sigma_from_curvature', lambda *_args: None)
    image = disc_image((120, 120), (60.0, 60.0), 15.0)
    feature = _make_disc_feature(
        'moonA', extfov_shape=(120, 120), image_center_vu=(60.0, 60.0), radius=15.0
    )
    context = make_nav_context(
        image, extfov_margin_vu=(8, 8), fit_camera_rotation=True, max_rotation_deg=5.0
    )
    result = BodyDiscCorrelateNav().navigate([feature], context)
    assert result.covariance_px2[2, 2] == pytest.approx(ROTATION_UNOBSERVABLE_VARIANCE)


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


_ROTATION_STUB_INPUTS: dict[str, Any] = {
    'image': np.zeros((8, 8)),
    'template_img': np.zeros((8, 8)),
    'template_mask': np.ones((8, 8), dtype=bool),
    'pivot_vu': (4.0, 4.0),
    'max_offset_vu': (2, 2),
    'data_mask': None,
    'upsample_factor': 4,
    'consistency_tol': 5.0,
}


def _record_pyramid_rotations(
    monkeypatch: pytest.MonkeyPatch,
    technique: BodyDiscCorrelateNav,
    *,
    used_gradient: bool = False,
) -> list[tuple[float, bool | str]]:
    """Replace the full NCC pyramid with a stub that records each call's rotation and mode.

    Parameters:
        monkeypatch: The pytest monkeypatch fixture.
        technique: The technique whose pyramid is replaced.
        used_gradient: The mode the stub reports it picked.

    Returns:
        The list each pyramid's rotation, in radians, and requested mode are appended to.
    """
    calls: list[tuple[float, bool | str]] = []

    def _ncc_at_rotation(
        *, theta_rad: float, use_gradient: bool | str, **_kwargs: Any
    ) -> dict[str, Any]:
        calls.append((theta_rad, use_gradient))
        return {'used_gradient': used_gradient, 'quality': 1.0}

    monkeypatch.setattr(technique, '_ncc_at_rotation', _ncc_at_rotation)
    return calls


def _stub_rotation_steps(monkeypatch: pytest.MonkeyPatch, *, refined_deg: float) -> list[bool]:
    """Replace the rotation scan and refinement with stubs.

    The scan returns zero rotation and every refinement returns ``refined_deg``.

    Parameters:
        monkeypatch: The pytest monkeypatch fixture.
        refined_deg: The rotation every refinement returns, in degrees.

    Returns:
        The list each scale's surfaces append the mode they were built in to.
    """
    modes: list[bool] = []
    build = disc_module._rotation_surfaces

    def _surfaces(**kwargs: Any) -> disc_module._RotationSurfaces:
        modes.append(kwargs['use_gradient'])
        return build(**kwargs)

    def _scan(*_args: Any) -> disc_module._RotationPose:
        return disc_module._RotationPose(theta_rad=0.0, shift_vu=(0.0, 0.0), ncc=0.5)

    def _refine(*_args: Any, **_kwargs: Any) -> disc_module._RotationPose:
        return disc_module._RotationPose(
            theta_rad=np.deg2rad(refined_deg), shift_vu=(0.0, 0.0), ncc=0.9
        )

    monkeypatch.setattr(disc_module, '_rotation_surfaces', _surfaces)
    monkeypatch.setattr(disc_module, '_scan_rotations', _scan)
    monkeypatch.setattr(disc_module, '_refine_pose', _refine)
    return modes


def test_rotation_surfaces_zero_the_image_outside_the_data_mask() -> None:
    """Filtering never leaves image values where the data mask is false."""
    image = np.zeros((32, 32))
    image[:, :16] = 100.0
    data_mask = np.zeros((32, 32), dtype=bool)
    data_mask[:, :16] = True
    surfaces = disc_module._rotation_surfaces(
        image=image,
        template_img=image,
        template_mask=data_mask,
        data_mask=data_mask,
        pivot_vu=(16.0, 16.0),
        use_gradient=False,
        scale=2,
    )
    assert surfaces.data_mask is not None
    assert not np.any(surfaces.image[~surfaces.data_mask])


def test_rotation_search_returns_the_pyramid_at_the_refined_rotation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The search reports the refined rotation and runs the full pyramid there."""
    technique = BodyDiscCorrelateNav()
    pyramids = _record_pyramid_rotations(monkeypatch, technique)
    _stub_rotation_steps(monkeypatch, refined_deg=1.37)
    theta, _, _ = technique._search_rotation(max_rotation_deg=5.0, **_ROTATION_STUB_INPUTS)
    assert theta == pytest.approx(np.deg2rad(1.37))
    assert [rotation for rotation, _ in pyramids] == pytest.approx([0.0, np.deg2rad(1.37)])


def test_rotation_search_compares_in_the_unrotated_pyramids_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both scales of the search compare in the mode the unrotated pyramid picked."""
    technique = BodyDiscCorrelateNav()
    _record_pyramid_rotations(monkeypatch, technique, used_gradient=True)
    modes = _stub_rotation_steps(monkeypatch, refined_deg=0.0)
    technique._search_rotation(max_rotation_deg=5.0, **_ROTATION_STUB_INPUTS)
    assert modes == [True, True]


def test_rotation_search_runs_the_final_pyramid_in_the_picked_mode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The final pyramid runs in the mode the unrotated pyramid picked, not both."""
    technique = BodyDiscCorrelateNav()
    pyramids = _record_pyramid_rotations(monkeypatch, technique, used_gradient=True)
    _stub_rotation_steps(monkeypatch, refined_deg=0.0)
    technique._search_rotation(max_rotation_deg=5.0, **_ROTATION_STUB_INPUTS)
    assert [mode for _, mode in pyramids] == ['auto', True]


def _elongated_template(shape: tuple[int, int]) -> tuple[NDArrayFloatType, NDArrayBoolType]:
    """Build a shaded ellipse template centered in ``shape``, long along u.

    Parameters:
        shape: The template's shape.

    Returns:
        The template image and its mask.
    """
    vs, us = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing='ij')
    dv = (vs - (shape[0] - 1) / 2.0) / 28.0
    du = (us - (shape[1] - 1) / 2.0) / 80.0
    inside = dv**2 + du**2 <= 1.0
    template = np.where(inside, 50.0 + 40.0 * du + 20.0 * dv, 0.0)
    return template.astype(np.float64), inside


def _rolled_frame(
    roll_deg: float, shift_vu: tuple[float, float]
) -> tuple[NDArrayFloatType, NDArrayFloatType, NDArrayBoolType, tuple[float, float]]:
    """Return a frame showing the elongated template turned and shifted.

    Parameters:
        roll_deg: The planted rotation about the template's center, in degrees.
        shift_vu: The planted shift ``(dv, du)`` after the rotation, in pixels.

    Returns:
        The frame, the unturned template, its mask, and the pivot.
    """
    shape = (200, 240)
    template, mask = _elongated_template(shape)
    pivot = ((shape[0] - 1) / 2.0, (shape[1] - 1) / 2.0)
    matrix, offset = disc_module._inverse_pose_affine(pivot, np.deg2rad(roll_deg), shift_vu)
    frame = affine_transform(template, matrix, offset, order=3)
    return frame, template, mask, pivot


def test_rotation_search_recovers_a_planted_rotation_between_scan_angles() -> None:
    """A rotation between the scan's 1 deg angles is recovered to 0.02 deg."""
    frame, template, mask, pivot = _rolled_frame(1.37, (2.4, -3.3))
    theta, _, _ = BodyDiscCorrelateNav()._search_rotation(
        image=frame,
        template_img=template,
        template_mask=mask,
        pivot_vu=pivot,
        max_offset_vu=(10, 10),
        data_mask=None,
        upsample_factor=16,
        max_rotation_deg=5.0,
        consistency_tol=5.0,
    )
    assert np.rad2deg(theta) == pytest.approx(1.37, abs=0.02)


def test_rotation_search_reports_the_planted_shift() -> None:
    """The full pyramid at the recovered rotation reports the planted shift.

    The tolerance is the pyramid's own: at exactly the planted rotation it reports
    (2.4375, -3.1875) on this frame.
    """
    frame, template, mask, pivot = _rolled_frame(1.37, (2.4, -3.3))
    _, ncc_result, _ = BodyDiscCorrelateNav()._search_rotation(
        image=frame,
        template_img=template,
        template_mask=mask,
        pivot_vu=pivot,
        max_offset_vu=(10, 10),
        data_mask=None,
        upsample_factor=16,
        max_rotation_deg=5.0,
        consistency_tol=5.0,
    )
    assert ncc_result['offset'] == pytest.approx((2.4, -3.3), abs=0.15)


def _angle_sigma_on_rolled_frame(noise_dn: float) -> float | None:
    """Return the rotation search's angle sigma on the rolled frame with added noise.

    Parameters:
        noise_dn: The standard deviation of the Gaussian noise added to the frame.

    Returns:
        The search's angle sigma in radians, or ``None``.
    """
    frame, template, mask, pivot = _rolled_frame(1.37, (2.4, -3.3))
    frame = frame + np.random.default_rng(5).normal(0.0, noise_dn, frame.shape)
    _, _, sigma_rad = BodyDiscCorrelateNav()._search_rotation(
        image=frame,
        template_img=template,
        template_mask=mask,
        pivot_vu=pivot,
        max_offset_vu=(10, 10),
        data_mask=None,
        upsample_factor=16,
        max_rotation_deg=5.0,
        consistency_tol=5.0,
    )
    return sigma_rad


def test_rotation_search_measures_the_angle_of_an_elongated_template() -> None:
    """An elongated template changes as it turns, so its angle has a sigma."""
    assert _angle_sigma_on_rolled_frame(2.0) is not None


def test_rotation_sigma_grows_with_the_image_noise() -> None:
    """The angle's sigma follows the fit's residual, so more noise gives a larger one."""
    quiet = _angle_sigma_on_rolled_frame(1.0)
    noisy = _angle_sigma_on_rolled_frame(4.0)
    assert quiet is not None
    assert noisy is not None
    assert noisy > 1.5 * quiet


def test_rotation_sigma_from_curvature_refuses_a_sigma_at_the_limit() -> None:
    """An angle whose sigma reaches the largest allowed turn was not measured."""
    frame, template, mask, pivot = _rolled_frame(1.37, (2.4, -3.3))
    frame = frame + np.random.default_rng(5).normal(0.0, 2.0, frame.shape)
    surfaces = disc_module._rotation_surfaces(
        image=frame,
        template_img=template,
        template_mask=mask,
        data_mask=None,
        pivot_vu=pivot,
        use_gradient=False,
        scale=1,
    )
    pose = disc_module._RotationPose(
        theta_rad=float(np.deg2rad(1.37)), shift_vu=(2.4, -3.3), ncc=0.0
    )
    assert disc_module._rotation_sigma_from_curvature(surfaces, pose, 1.0e-9) is None


_ROLLED_EXT_SHAPE = (664, 664)
"""The extended frame of the rolled-ellipse scenes: a 600 px sensor and a 32 px margin."""


def _rolled_ellipse_scene(
    *,
    stamp_center_vu: tuple[int, int],
    roll_deg: float,
    planted_offset_vu: tuple[float, float],
    boresight_vu: tuple[float, float],
) -> tuple[NDArrayFloatType, NavFeature]:
    """Draw an elongated body in a frame rolled about the boresight.

    The frame is the simulator's: a body predicted at ``x`` is drawn at
    ``B + R (x - B + d)``, ``B`` being the boresight, ``R`` the roll, and ``d`` the
    planted offset.

    Parameters:
        stamp_center_vu: The predicted body center, which is also the middle of its stamp.
        roll_deg: The planted roll about the boresight, in degrees.
        planted_offset_vu: The planted offset ``d`` in pixels.
        boresight_vu: The boresight in the nominal frame, pixel corner.

    Returns:
        The frame and the body's feature.
    """
    ext_shape = _ROLLED_EXT_SHAPE
    pivot = boresight_ext_vu(boresight_vu)
    stamp, stamp_mask = _elongated_template((61, 165))
    v_min = stamp_center_vu[0] - 30
    u_min = stamp_center_vu[1] - 82
    bbox = (v_min, u_min, v_min + 61, u_min + 165)
    template = np.zeros(ext_shape, np.float64)
    template[bbox[0] : bbox[2], bbox[1] : bbox[3]] = stamp
    roll_rad = np.deg2rad(roll_deg)
    rotation = np.array(
        [[np.cos(roll_rad), -np.sin(roll_rad)], [np.sin(roll_rad), np.cos(roll_rad)]]
    )
    turned_offset = rotation @ np.asarray(planted_offset_vu)
    matrix, offset = disc_module._inverse_pose_affine(
        pivot, roll_rad, (float(turned_offset[0]), float(turned_offset[1]))
    )
    image = affine_transform(template, matrix, offset, order=3)
    feature = dataclasses.replace(
        _make_disc_feature(
            'moonA',
            extfov_shape=ext_shape,
            image_center_vu=(float(stamp_center_vu[0]), float(stamp_center_vu[1])),
            radius=20.0,
        ),
        geometry=BodyDiscGeometry(
            bbox_extfov_vu=bbox,
            predicted_center_vu=(float(stamp_center_vu[0]), float(stamp_center_vu[1])),
            overflow_fraction=0.0,
        ),
        template_img=stamp,
        template_mask=stamp_mask,
    )
    return image, feature


def _rolled_ellipse_navigation(
    *,
    stamp_center_vu: tuple[int, int],
    roll_deg: float,
    planted_offset_vu: tuple[float, float],
    make_nav_context: NavContextFactory,
    boresight_vu: tuple[float, float] = (300.0, 300.0),
) -> NavTechniqueResult:
    """Navigate the body of :func:`_rolled_ellipse_scene` with rotation fitting on.

    Parameters:
        stamp_center_vu: The predicted body center, which is also the middle of its stamp.
        roll_deg: The planted roll about the boresight, in degrees.
        planted_offset_vu: The planted offset ``d`` in pixels.
        make_nav_context: The context factory.
        boresight_vu: The boresight in the nominal frame, pixel corner; the middle of
            the sensor unless given.

    Returns:
        The technique's result with rotation fitting on.
    """
    image, feature = _rolled_ellipse_scene(
        stamp_center_vu=stamp_center_vu,
        roll_deg=roll_deg,
        planted_offset_vu=planted_offset_vu,
        boresight_vu=boresight_vu,
    )
    context = make_nav_context(
        image,
        extfov_margin_vu=(32, 32),
        fit_camera_rotation=True,
        max_rotation_deg=5.0,
        boresight_vu=boresight_vu,
    )
    return BodyDiscCorrelateNav().navigate([feature], context)


def test_rotation_offset_of_an_off_center_body_is_about_the_boresight(
    make_nav_context: NavContextFactory,
) -> None:
    """A body 300 px from the middle, rolled 2 deg about an off-center boresight, reports d.

    The boresight is 180 px from the middle of the sensor, so a roll reported about
    the middle would miss by about 6 px.
    """
    result = _rolled_ellipse_navigation(
        stamp_center_vu=(633, 351),
        roll_deg=2.0,
        planted_offset_vu=(3.0, -2.0),
        make_nav_context=make_nav_context,
        boresight_vu=(120.0, 300.0),
    )
    assert result.offset_px == pytest.approx((3.0, -2.0), abs=0.2)


def test_star_field_and_disc_report_one_offset_for_one_rolled_frame(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
    retune: RetuneFactory,
) -> None:
    """Two techniques that fit about different pivots report the same offset.

    The disc turns about the body's center and the star field about pixel ``(0, 0)``;
    both report about the boresight.  Without that conversion they would disagree by
    about 12 px.
    """
    boresight = (200.0, 380.0)
    roll_rad = float(np.deg2rad(1.5))
    planted = (3.0, -2.0)
    image, body = _rolled_ellipse_scene(
        stamp_center_vu=(450, 200),
        roll_deg=1.5,
        planted_offset_vu=planted,
        boresight_vu=boresight,
    )
    found = [
        (80.0, 470.0),
        (120.0, 600.0),
        (170.0, 520.0),
        (210.0, 630.0),
        (250.0, 470.0),
        (290.0, 560.0),
        (140.0, 545.0),
        (60.0, 590.0),
    ]
    stars = []
    for index, center in enumerate(found):
        draw_gaussian_star(image, center, peak_dn=200.0, sigma=1.2)
        predicted = rolled_predicted_vu(
            center, boresight_vu=boresight_ext_vu(boresight), roll_rad=roll_rad, offset_vu=planted
        )
        stars.append(
            make_star_feature(
                f'star:UCAC4:{index}', predicted_vu=predicted, predicted_snr=40.0 - index
            )
        )
    # A 1.5 deg roll moves the cluster's outer stars a few pixels from a triplet's
    # pure-translation fit; the Procrustes refit absorbs it once they are inliers.
    retune(StarFieldFromCatalogNav, inlier_tolerance_px=4.0)
    context = make_nav_context(
        image,
        extfov_margin_vu=(32, 32),
        fit_camera_rotation=True,
        max_rotation_deg=5.0,
        boresight_vu=boresight,
    )
    disc = BodyDiscCorrelateNav().navigate([body], context)
    star_field = StarFieldFromCatalogNav().navigate(stars, context)
    assert star_field.offset_px == pytest.approx(disc.offset_px, abs=0.3)


def test_rotation_angle_of_an_off_center_body_is_the_planted_roll(
    make_nav_context: NavContextFactory,
) -> None:
    """The fitted angle is the planted roll whatever the pivot."""
    result = _rolled_ellipse_navigation(
        stamp_center_vu=(633, 351),
        roll_deg=2.0,
        planted_offset_vu=(3.0, -2.0),
        make_nav_context=make_nav_context,
    )
    assert result.rotation_rad is not None
    assert np.rad2deg(result.rotation_rad) == pytest.approx(2.0, abs=0.05)


def test_rotation_offset_of_a_centered_body_is_unchanged(
    make_nav_context: NavContextFactory,
) -> None:
    """A body on the field-of-view center reports the shift the search found."""
    result = _rolled_ellipse_navigation(
        stamp_center_vu=(332, 332),
        roll_deg=0.0,
        planted_offset_vu=(3.0, -2.0),
        make_nav_context=make_nav_context,
    )
    assert result.offset_px == pytest.approx((3.0, -2.0), abs=0.15)


def test_rotation_search_stays_within_the_cap() -> None:
    """A rotation past the cap is reported at the cap."""
    frame, template, mask, pivot = _rolled_frame(3.0, (0.0, 0.0))
    theta, _, _ = BodyDiscCorrelateNav()._search_rotation(
        image=frame,
        template_img=template,
        template_mask=mask,
        pivot_vu=pivot,
        max_offset_vu=(10, 10),
        data_mask=None,
        upsample_factor=16,
        max_rotation_deg=2.0,
        consistency_tol=5.0,
    )
    assert np.rad2deg(theta) == pytest.approx(2.0)


def test_rotate_template_leaves_zero_rotation_unchanged() -> None:
    """At zero rotation the template is returned exactly as it was."""
    template, mask = _elongated_template((60, 80))
    rotated, _ = disc_module._rotate_template(template, mask, (29.5, 39.5), 0.0)
    np.testing.assert_allclose(rotated, template, rtol=0.0, atol=1e-9)


def test_refine_pose_without_data_keeps_the_start() -> None:
    """A refinement with no image data to compare returns its starting pose."""
    frame, template, mask, pivot = _rolled_frame(1.0, (0.0, 0.0))
    surfaces = disc_module._RotationSurfaces(
        scale=1,
        image=frame,
        template=template,
        mask=mask,
        data_mask=np.zeros(frame.shape, dtype=bool),
        pivot_vu=pivot,
    )
    start = disc_module._RotationPose(theta_rad=0.0, shift_vu=(0.0, 0.0), ncc=0.5)
    refined = disc_module._refine_pose(
        surfaces, start, bounds_deg=(-5.0, 5.0), max_offset_vu=(10, 10), step_deg=0.1
    )
    assert refined == start


def test_refine_pose_stays_within_its_bounds() -> None:
    """A refinement toward a rotation past its bounds stops at the nearer bound."""
    frame, template, mask, pivot = _rolled_frame(3.0, (0.0, 0.0))
    surfaces = disc_module._RotationSurfaces(
        scale=1, image=frame, template=template, mask=mask, data_mask=None, pivot_vu=pivot
    )
    start = disc_module._RotationPose(theta_rad=0.0, shift_vu=(0.0, 0.0), ncc=0.5)
    refined = disc_module._refine_pose(
        surfaces, start, bounds_deg=(-1.0, 1.0), max_offset_vu=(10, 10), step_deg=0.1
    )
    assert np.rad2deg(refined.theta_rad) == pytest.approx(1.0)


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


def test_body_disc_rotation_samples_refine_on_the_highpass_cross_power(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The rotation search's full pyramid refines its final pass on the high-pass surface."""
    calls = _record_pyramid_refinements(monkeypatch)
    inputs = {**_ROTATION_STUB_INPUTS, 'image': np.ones((8, 8))}
    BodyDiscCorrelateNav()._ncc_at_rotation(theta_rad=0.0, use_gradient='auto', **inputs)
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
