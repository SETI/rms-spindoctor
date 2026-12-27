"""Tests for ``spindoctor.nav_technique.nav_technique``: the base class and its helpers."""

from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from tests.spindoctor.nav_technique.conftest import ellipse_polyline

from spindoctor.feature.feature import NavFeature
from spindoctor.feature.feature_type import NavFeatureType
from spindoctor.nav_orchestrator.nav_context import NavContext
from spindoctor.nav_technique.diagnostics import BodyLimbDiagnostics
from spindoctor.nav_technique.feasibility import NavFeasibilityReport
from spindoctor.nav_technique.nav_technique import (
    ROTATION_UNOBSERVABLE_VARIANCE,
    NavTechnique,
    abstained_motion_at,
    add_model_error_floor,
    add_size_scaled_model_error,
    boresight_extfov_vu,
    convert_abstained_shift,
    embed_rotation_unobservable,
    filter_technique_names,
    offset_about_boresight,
    outline_angle_variance_ratio,
    refuse_rotation_at_limit,
    shift_about_pivot,
)
from spindoctor.nav_technique.technique_result import NavTechniqueResult
from spindoctor.nav_technique.technique_tuning import StarTuning


class _ConcreteTechniqueForTest(NavTechnique):
    """Concrete subclass for direct-invocation testing.

    ``_abstract = True`` keeps it out of the process-wide registry so it
    cannot leak into full-ensemble navigations run later in the same
    worker; the registration behavior itself is exercised by
    ``test_navtechnique_registry_records_subclass`` with a scoped probe.
    """

    name = '_ConcreteTechniqueForTest'
    _abstract = True
    accepts_feature_types = frozenset({NavFeatureType.STAR})

    def is_feasible(self, features: list[NavFeature]) -> NavFeasibilityReport:
        return NavFeasibilityReport(feasible=False, reason='test_only')

    def navigate(self, features: list[NavFeature], context: Any) -> NavTechniqueResult:
        return NavTechniqueResult(
            technique_name=self.name,
            feature_ids=(),
            offset_px=(0.0, 0.0),
            covariance_px2=np.eye(2, dtype=np.float64),
            confidence=0.0,
            spurious=False,
            at_edge=False,
            diagnostics=BodyLimbDiagnostics(),
        )


def test_navtechnique_registry_records_subclass() -> None:
    """Concrete subclasses self-register via __init_subclass__."""

    class _RegistrationProbe(_ConcreteTechniqueForTest):
        name = '_RegistrationProbe'
        _abstract = False
        Tuning = StarTuning

    try:
        assert _RegistrationProbe in NavTechnique._registry
    finally:
        NavTechnique._registry.remove(_RegistrationProbe)


def test_registering_a_technique_without_tuning_is_refused() -> None:
    """A concrete technique that does not declare ``Tuning`` fails at its class statement."""
    with pytest.raises(TypeError, match=r'_NoTuningProbe .* does not declare Tuning'):

        class _NoTuningProbe(_ConcreteTechniqueForTest):
            name = '_NoTuningProbe'
            _abstract = False

    assert not [cls for cls in NavTechnique._registry if cls.__name__ == '_NoTuningProbe']


def test_navtechnique_abstract_subclass_stays_out_of_registry() -> None:
    """``_abstract = True`` opts a subclass out of the registry entirely."""
    assert _ConcreteTechniqueForTest not in NavTechnique._registry


def test_registry_contains_only_shipped_techniques() -> None:
    """No test-defined technique leaks into the process-wide registry.

    A leaked fake runs inside every later full-ensemble navigation in
    the same process and fuses its hardcoded offset into real results —
    a worker-colocation heisenbug under pytest-xdist.  Test fakes must
    set ``_abstract = True`` and register through a scoped fixture.
    """
    for cls in NavTechnique._registry:
        assert cls.__module__.startswith('spindoctor.'), (
            f'{cls.__module__}.{cls.__qualname__} is registered in '
            f'NavTechnique._registry but is not a shipped technique; test fakes '
            f'must set _abstract = True and use a scoped registration fixture'
        )


def test_navtechnique_can_invoke_navigate() -> None:
    """A concrete subclass's navigate returns a NavTechniqueResult."""
    technique = _ConcreteTechniqueForTest()
    result = technique.navigate([], context=None)
    assert isinstance(result, NavTechniqueResult)


def test_filter_technique_names_inclusion() -> None:
    """Inclusion patterns admit matching names only."""
    names = ['BodyLimbNav', 'BodyDiscCorrelateNav', 'StarRefineNav']
    out = filter_technique_names(names, ['Body*'])
    assert out == ['BodyLimbNav', 'BodyDiscCorrelateNav']


def test_filter_technique_names_exclusion() -> None:
    """Leading-bang patterns exclude matches."""
    names = ['BodyLimbNav', 'BodyDiscCorrelateNav', 'StarRefineNav']
    out = filter_technique_names(names, ['*', '!Body*'])
    assert out == ['StarRefineNav']


def test_filter_technique_names_exclusion_only_implies_star_include() -> None:
    """A pure-exclusion pattern list implies '*' as the include."""
    names = ['BodyLimbNav', 'StarRefineNav']
    out = filter_technique_names(names, ['!StarRefineNav'])
    assert out == ['BodyLimbNav']


def test_filter_technique_names_default_star() -> None:
    """Default '*' pattern keeps every name."""
    names = ['A', 'B', 'C']
    out = filter_technique_names(names, '*')
    assert out == ['A', 'B', 'C']


def test_filter_technique_names_rejects_empty_patterns() -> None:
    """An empty list raises ValueError."""
    with pytest.raises(ValueError, match='at least one'):
        filter_technique_names(['A'], [])


# --- model-error floor helpers (#210) ---


def test_add_model_error_floor_adds_in_quadrature() -> None:
    """The floor squares onto the translation diagonal without mutating the input."""
    cov = np.array([[1.0, 0.1], [0.1, 4.0]])
    out = add_model_error_floor(cov, 2.0)
    assert out[0, 0] == pytest.approx(5.0)
    assert out[1, 1] == pytest.approx(8.0)
    assert out[0, 1] == pytest.approx(0.1)
    assert cov[0, 0] == pytest.approx(1.0)


def test_add_model_error_floor_zero_is_identity() -> None:
    """A disabled floor returns the input covariance object unchanged."""
    cov = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert add_model_error_floor(cov, 0.0) is cov


def test_add_size_scaled_model_error_adds_size_and_floor_in_quadrature() -> None:
    """The size term and floor both square onto the translation diagonal."""
    cov = np.array([[1.0, 0.1], [0.1, 4.0]])
    out = add_size_scaled_model_error(cov, size_px=100.0, size_frac=0.02, floor_px=0.5)
    extra = (0.02 * 100.0) ** 2 + 0.5**2  # 4.0 + 0.25 = 4.25
    assert out[0, 0] == pytest.approx(1.0 + extra)
    assert out[1, 1] == pytest.approx(4.0 + extra)
    assert out[0, 1] == pytest.approx(0.1)


def test_add_size_scaled_model_error_zero_terms_is_identity() -> None:
    """Both terms disabled returns the input covariance object unchanged."""
    cov = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert add_size_scaled_model_error(cov, size_px=100.0, size_frac=0.0, floor_px=0.0) is cov


def _turn(theta: float) -> np.ndarray:
    """Return the ``(v, u)`` rotation matrix for ``theta`` radians."""
    return np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])


def test_shift_about_pivot_states_the_same_motion() -> None:
    """A turn about P then its shift moves a point where the turn about Q then its shift does."""
    theta = float(np.deg2rad(3.0))
    pivot_p = np.array([40.0, -25.0])
    pivot_q = np.array([310.0, 180.0])
    shift_p = np.array([2.5, -1.5])
    shift_q = shift_about_pivot(
        (2.5, -1.5), theta, from_pivot_vu=(40.0, -25.0), to_pivot_vu=(310.0, 180.0)
    )
    point = np.array([123.0, 77.0])
    about_p = _turn(theta) @ (point - pivot_p) + pivot_p + shift_p
    about_q = _turn(theta) @ (point - pivot_q) + pivot_q + np.asarray(shift_q)
    assert about_q == pytest.approx(about_p)


def test_offset_about_boresight_finds_a_point_where_the_fit_does() -> None:
    """A point found at ``R (x - P) + P + s`` is found at ``B + R (x - B + d)``."""
    theta = float(np.deg2rad(-2.0))
    pivot = np.array([350.0, 410.0])
    boresight = np.array([260.0, 300.0])
    shift = np.array([4.0, -3.0])
    offset, _ = offset_about_boresight(
        (4.0, -3.0),
        np.eye(3),
        rotation_rad=theta,
        pivot_vu=(350.0, 410.0),
        boresight_vu=(260.0, 300.0),
    )
    point = np.array([123.0, 77.0])
    by_fit = _turn(theta) @ (point - pivot) + pivot + shift
    by_convention = boresight + _turn(theta) @ (point - boresight + np.asarray(offset))
    assert by_convention == pytest.approx(by_fit)


def test_offset_about_boresight_carries_a_measured_angle_through_the_lever_arm() -> None:
    """With only the angle uncertain, the offset's variance is the lever arm times it."""
    _, cov = offset_about_boresight(
        (0.0, 0.0),
        np.diag([0.0, 0.0, 1.0e-6]),
        rotation_rad=0.0,
        pivot_vu=(100.0, 0.0),
        boresight_vu=(0.0, 0.0),
    )
    expected = np.array([[0.0, 0.0, 0.0], [0.0, 1.0e-2, -1.0e-4], [0.0, -1.0e-4, 1.0e-6]])
    assert cov == pytest.approx(expected)


def test_offset_about_boresight_only_turns_the_shift_for_an_unmeasured_angle() -> None:
    """An unobservable angle adds nothing; the shift's covariance turns with the offset."""
    _, cov = offset_about_boresight(
        (0.0, 0.0),
        embed_rotation_unobservable(np.diag([1.0, 4.0])),
        rotation_rad=float(np.pi / 2.0),
        pivot_vu=(100.0, 0.0),
        boresight_vu=(0.0, 0.0),
    )
    assert cov == pytest.approx(np.diag([4.0, 1.0, ROTATION_UNOBSERVABLE_VARIANCE]))


def test_offset_about_boresight_refuses_a_translation_only_covariance() -> None:
    """The conversion needs the angle's row and column."""
    with pytest.raises(ValueError, match=r'covariance must be a \(3, 3\) array'):
        offset_about_boresight(
            (0.0, 0.0),
            np.eye(2),
            rotation_rad=0.0,
            pivot_vu=(0.0, 0.0),
            boresight_vu=(0.0, 0.0),
        )


def test_boresight_extfov_vu_states_the_boresight_in_the_working_frame() -> None:
    """The nominal, pixel-corner boresight gains the margin and loses half a pixel."""
    context = SimpleNamespace(
        obs=SimpleNamespace(boresight_vu=(80.0, 120.0), extfov_margin_vu=(10, 20))
    )
    assert boresight_extfov_vu(cast(NavContext, context)) == pytest.approx((89.5, 139.5))


def _rolled_result(
    *, abstained_pivot_vu: tuple[float, float] | None, rotation_rad: float
) -> NavTechniqueResult:
    """Return a 3-DoF result with offset (2, -1) px and an unobservable angle."""
    return NavTechniqueResult(
        technique_name='Probe',
        feature_ids=(),
        offset_px=(2.0, -1.0),
        covariance_px2=embed_rotation_unobservable(np.eye(2)),
        confidence=0.8,
        spurious=False,
        at_edge=False,
        diagnostics=BodyLimbDiagnostics(),
        rotation_rad=rotation_rad,
        abstained_pivot_vu=abstained_pivot_vu,
    )


def test_convert_abstained_shift_restates_the_shift_about_the_boresight() -> None:
    """A shift measured at its feature becomes the offset about the boresight."""
    theta = float(np.deg2rad(2.0))
    result = _rolled_result(abstained_pivot_vu=(300.0, 100.0), rotation_rad=0.0)
    converted = convert_abstained_shift(result, theta, (100.0, 100.0), rotation_variance=0.0)
    pivot = np.array([300.0, 100.0])
    boresight = np.array([100.0, 100.0])
    by_feature = pivot + np.array([2.0, -1.0])
    by_convention = boresight + _turn(theta) @ (pivot - boresight + np.asarray(converted.offset_px))
    assert by_convention == pytest.approx(by_feature)


def test_convert_abstained_shift_carries_the_angle_variance_across_the_lever() -> None:
    """An uncertain angle widens the converted offset along the pivot's arc.

    With the angle 0 and variance ``s2``, the offset about the boresight moves by
    ``dR^T/dtheta (s + L)`` per radian, which for the pivot 200 px from the boresight
    along v and the shift (2, -1) is (-1, -202) px.
    """
    result = _rolled_result(abstained_pivot_vu=(300.0, 100.0), rotation_rad=0.0)
    converted = convert_abstained_shift(result, 0.0, (100.0, 100.0), rotation_variance=1.0e-4)
    assert converted.covariance_px2[1, 1] == pytest.approx(1.0 + 202.0**2 * 1.0e-4)


def test_convert_abstained_shift_keeps_the_angle_unobservable() -> None:
    """The converted result still reports its own angle as unobservable."""
    result = _rolled_result(abstained_pivot_vu=(300.0, 100.0), rotation_rad=0.0)
    converted = convert_abstained_shift(result, 0.0, (100.0, 100.0), rotation_variance=1.0e-4)
    assert converted.covariance_px2[2, 2] == ROTATION_UNOBSERVABLE_VARIANCE


def test_abstained_motion_at_is_the_motion_of_the_point() -> None:
    """The reported motion is where the fitted turn and shift take the point."""
    theta = float(np.deg2rad(3.0))
    pivot = np.array([120.0, 80.0])
    point = np.array([60.0, 140.0])
    shift = np.array([1.5, -2.0])
    motion, _covariance = abstained_motion_at(
        (1.5, -2.0),
        np.eye(3) * 1.0e-6,
        rotation_rad=theta,
        pivot_vu=(120.0, 80.0),
        point_vu=(60.0, 140.0),
    )
    moved = _turn(theta) @ (point - pivot) + pivot + shift
    assert np.asarray(motion) == pytest.approx(moved - point)


def test_abstained_motion_at_carries_the_angle_variance_across_the_lever() -> None:
    """An angle uncertainty moves the point by its distance from the pivot.

    With the pivot 50 px from the point along u and only the angle uncertain, a turn by
    ``theta`` moves the point by ``50 theta`` along v.
    """
    covariance = np.zeros((3, 3))
    covariance[2, 2] = 1.0e-4
    _motion, restated = abstained_motion_at(
        (0.0, 0.0), covariance, rotation_rad=0.0, pivot_vu=(100.0, 150.0), point_vu=(100.0, 100.0)
    )
    assert restated[0, 0] == pytest.approx(2500.0 * 1.0e-4)


def test_abstained_motion_at_carries_a_shift_angle_covariance() -> None:
    """A covariance between the shift and the angle enters the motion with its sign.

    With the pivot 50 px from the point along u, the motion along v is ``s_v + 50 theta``,
    so its variance is ``1 + 2 * 50 * 0.005 + 2500 * 1e-4``.
    """
    covariance = np.diag([1.0, 1.0, 1.0e-4])
    covariance[0, 2] = covariance[2, 0] = 0.005
    _motion, restated = abstained_motion_at(
        (0.0, 0.0), covariance, rotation_rad=0.0, pivot_vu=(100.0, 150.0), point_vu=(100.0, 100.0)
    )
    assert restated[0, 0] == pytest.approx(1.75)


def test_abstained_motion_at_reports_the_angle_unobservable() -> None:
    """The restated covariance carries the unobservable sentinel in its angle slot."""
    _motion, restated = abstained_motion_at(
        (0.0, 0.0), np.eye(3), rotation_rad=0.0, pivot_vu=(0.0, 0.0), point_vu=(10.0, 0.0)
    )
    assert restated[2, 2] == ROTATION_UNOBSERVABLE_VARIANCE


def test_convert_abstained_shift_leaves_a_solver_result_alone() -> None:
    """A result that fitted its own angle is already about the boresight."""
    result = _rolled_result(abstained_pivot_vu=None, rotation_rad=0.01)
    assert convert_abstained_shift(result, 0.03, (100.0, 100.0), rotation_variance=0.0) is result


def test_refuse_rotation_at_limit_marks_an_angle_at_the_limit_spurious() -> None:
    """An angle at max_rotation_deg is a failed fit."""
    result = _rolled_result(abstained_pivot_vu=None, rotation_rad=float(np.deg2rad(5.0)))
    assert refuse_rotation_at_limit(result, 5.0).spurious is True


def test_refuse_rotation_at_limit_zeroes_the_confidence() -> None:
    """A refused result has zero confidence."""
    result = _rolled_result(abstained_pivot_vu=None, rotation_rad=float(np.deg2rad(-6.0)))
    assert refuse_rotation_at_limit(result, 5.0).confidence == 0.0


def test_refuse_rotation_at_limit_keeps_an_angle_inside_the_limit() -> None:
    """An angle just inside max_rotation_deg is kept as reported."""
    result = _rolled_result(abstained_pivot_vu=None, rotation_rad=float(np.deg2rad(4.99)))
    assert refuse_rotation_at_limit(result, 5.0) is result


def test_outline_angle_variance_ratio_is_infinite_for_a_circle() -> None:
    """A circle turned about its center does not move, so it fixes no angle."""
    vertices, normals = ellipse_polyline((100.0, 100.0), 30.0, 30.0, 120)
    ratio = outline_angle_variance_ratio(vertices, normals, np.ones(120), (100.0, 100.0))
    assert ratio == np.inf


def test_outline_angle_variance_ratio_measures_an_ellipse() -> None:
    """An ellipse's turn moves its outline, so the ratio is finite.

    For a 40 by 20 px ellipse about its center, the turn's motion along the normal
    and the shift's motions are uncorrelated by symmetry, so each variance is the
    inverse of its own sum of squared motions.
    """
    vertices, normals = ellipse_polyline((100.0, 100.0), 40.0, 20.0, 360)
    lever = vertices - 100.0
    turn = normals[:, 1] * lever[:, 0] - normals[:, 0] * lever[:, 1]
    shift_variance = 0.5 * (1.0 / np.sum(normals[:, 0] ** 2) + 1.0 / np.sum(normals[:, 1] ** 2))
    expected = float(1.0 / np.sum(turn**2) / shift_variance)
    ratio = outline_angle_variance_ratio(vertices, normals, np.ones(360), (100.0, 100.0))
    assert ratio == pytest.approx(expected, rel=1e-9)


def test_outline_angle_variance_ratio_does_not_depend_on_the_axes() -> None:
    """Turning an outline and its normals together leaves the ratio unchanged.

    A half ellipse turned by 30 degrees has correlated shift components, which the
    fixed-angle shift variances must take from the inverse of the whole shift block.
    """
    vertices, normals = ellipse_polyline((100.0, 100.0), 30.0, 20.0, 360)
    half = vertices[:, 1] > 100.0
    vertices, normals = vertices[half], normals[half]
    weights = np.ones(len(vertices))
    pivot = (float(vertices[:, 0].mean()), float(vertices[:, 1].mean()))
    turn = _turn(float(np.deg2rad(30.0)))
    turned = (vertices - np.asarray(pivot)) @ turn.T + np.asarray(pivot)
    ratio = outline_angle_variance_ratio(vertices, normals, weights, pivot)
    turned_ratio = outline_angle_variance_ratio(turned, normals @ turn.T, weights, pivot)
    assert turned_ratio == pytest.approx(ratio, rel=1e-9)


def test_outline_angle_variance_ratio_finds_a_near_circle_arc_as_poor_as_the_whole() -> None:
    """Half of a nearly round ellipse, turned about its vertices' mean, does not fix the angle.

    About that pivot a shift reproduces most of the turn, so the turn and the shift trade
    against each other.  The ratio is taken against the shift variances with the angle
    held fixed, so the trade cannot hide in them, and the half arc comes out no better
    than the whole ellipse turned about its center.
    """
    vertices, normals = ellipse_polyline((100.0, 100.0), 30.0, 29.4, 360)
    whole = outline_angle_variance_ratio(vertices, normals, np.ones(360), (100.0, 100.0))
    half = vertices[:, 1] > 100.0
    pivot = (float(vertices[half, 0].mean()), float(vertices[half, 1].mean()))
    ratio = outline_angle_variance_ratio(
        vertices[half], normals[half], np.ones(int(half.sum())), pivot
    )
    assert ratio > whole
