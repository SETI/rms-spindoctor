"""Integration tests for ``spindoctor.nav_orchestrator.orchestrator.NavOrchestrator``."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from tests.packaged_sections import calibrated_camera, raw_camera, raw_thresholds

from spindoctor.annotation import Annotations
from spindoctor.config import LogLevels, set_log_levels
from spindoctor.config.sections_camera import BandpassFilter, CameraBlock
from spindoctor.feature.feature import (
    NavFeature,
    NavReliabilityBreakdown,
    body_names_from_features,
)
from spindoctor.feature.feature_type import NavFeatureType
from spindoctor.feature.flags import BodyBlobFlags, BodyDiscFlags, StarFlags, TitanHazeFlags
from spindoctor.feature.geometry import (
    BodyBlobGeometry,
    BodyDiscGeometry,
    StarGeometry,
    TitanHazeGeometry,
)
from spindoctor.nav_model import NavModel
from spindoctor.nav_orchestrator.nav_context import NavContext
from spindoctor.nav_orchestrator.nav_result import NavResult
from spindoctor.nav_orchestrator.orchestrator import (
    NavOrchestrator,
    _agreed_rotation,
    read_image,
)
from spindoctor.nav_orchestrator.provenance import Provenance
from spindoctor.nav_technique.diagnostics import StarFieldDiagnostics
from spindoctor.nav_technique.feasibility import NavFeasibilityReport
from spindoctor.nav_technique.nav_technique import ROTATION_UNOBSERVABLE_VARIANCE, NavTechnique
from spindoctor.nav_technique.nav_technique_star_field import _seen_at_some_offset
from spindoctor.nav_technique.technique_result import NavTechniqueResult
from spindoctor.support.cmatrix import PointingSolution
from spindoctor.support.exceptions import NavContractError, NavPointingError
from spindoctor.support.filters import NavFilterKind, NavFilterSpec
from spindoctor.support.status_reason import NavStatusReason
from spindoctor.support.types import NDArrayFloatType


class _FakeObs:
    """Minimal object satisfying the orchestrator's obs.* attribute access."""

    def __init__(
        self,
        *,
        image: np.ndarray | None = None,
        sensor_mask: np.ndarray | None = None,
        midtime: float = 0.0,
        extfov_margin: tuple[int, int] = (0, 0),
        inst_config: CameraBlock | None = None,
        saturation_dn: float | None = None,
        window: tuple[int, int, int, int] | None = None,
    ) -> None:
        self.inst_config = raw_camera() if inst_config is None else inst_config
        self.saturation_dn = (
            self.inst_config.noise.saturation_dn if saturation_dn is None else saturation_dn
        )
        if image is None:
            rng = np.random.default_rng(seed=42)
            image = rng.standard_normal(size=(64, 64)) + 100.0
        self.data = image
        # Build an extfov-padded image around ``data`` so the fake matches
        # the real obs API: ``extdata`` is the canonical input the
        # orchestrator reads.
        margin_v, margin_u = extfov_margin
        self.extfov_margin_vu = (margin_v, margin_u)
        self.data_shape_vu = (image.shape[0], image.shape[1])
        ext_shape = (image.shape[0] + 2 * margin_v, image.shape[1] + 2 * margin_u)
        ext = np.zeros(ext_shape, dtype=image.dtype)
        ext[margin_v : margin_v + image.shape[0], margin_u : margin_u + image.shape[1]] = image
        self.extdata = ext
        # The window is ``(first_v, first_u, n_v, n_u)`` of the original frame; the
        # default is the whole frame, as a real frame without a window has.
        first_v, first_u, n_v, n_u = (0, 0, *image.shape) if window is None else window
        self._window_mask = np.zeros(ext_shape, bool)
        self._window_mask[
            margin_v + first_v : margin_v + first_v + n_v,
            margin_u + first_u : margin_u + first_u + n_u,
        ] = True
        self._sensor_mask = self._window_mask.copy() if sensor_mask is None else sensor_mask
        self.midtime = midtime
        self.reset_all_calls = 0
        self.resets_seen_by_a_technique: int | None = None

    def extfov_data_sensor_mask(self) -> np.ndarray:
        return self._sensor_mask

    def extfov_window_mask(self) -> np.ndarray:
        """The window mask the frame was built with, True inside the window."""
        return self._window_mask

    def star_catalog_names(self, config: Any) -> tuple[str, ...]:
        """The catalogs the frame queries, as a real frame names them."""
        return tuple(config.sky.stars.catalogs)

    def saturation_level(self) -> float | None:
        return self.saturation_dn

    def reset_all(self) -> None:
        """Drop cached geometry, as a real snapshot does, and count the call.

        The orchestrator calls this once every model is built, to give back
        what the backplanes were holding.  This stand-in caches nothing, so
        it has nothing to drop -- but it still has to answer, because a
        stand-in that cannot is an incomplete stand-in rather than evidence
        that production should not have asked.  The count is what lets a test
        say the release happened at all, and where.
        """
        self.reset_all_calls += 1


class _FakeStarModel(NavModel):
    """Fake NavModel that emits one STAR feature per ``feature_count``."""

    _abstract = True

    @classmethod
    def applies_to(cls, obs: Any) -> bool:
        """Never built by ``build_models_for_obs``; a test constructs it directly."""
        return False

    def __init__(self, obs: Any, *, feature_count: int = 1) -> None:
        super().__init__('stars', obs)
        self._feature_count = feature_count

    def create_model(self) -> None:
        self._metadata['feature_count'] = self._feature_count

    def to_features(self, context: NavContext) -> list[NavFeature]:
        features: list[NavFeature] = []
        for i in range(self._feature_count):
            features.append(
                NavFeature(
                    feature_id=f'star:test:{i}',
                    feature_type=NavFeatureType.STAR,
                    source_model='stars',
                    geometry=StarGeometry(
                        predicted_vu=(float(10 + i), float(20 + i)),
                        catalog_vu=(float(10 + i), float(20 + i)),
                        bbox_extfov_vu=(0, 0, 16, 16),
                    ),
                    subject_range_km=1.0e10,
                    position_cov_px=np.eye(2, dtype=np.float64) * 0.25,
                    intensity_sigma_rel=0.05,
                    preferred_filter=NavFilterSpec(kind=NavFilterKind.NONE),
                    reliability=0.8,
                    reliability_reasons=NavReliabilityBreakdown(predicted_snr=10.0),
                    usable_types=frozenset({NavFeatureType.STAR}),
                    flags=StarFlags(),
                )
            )
        return features

    def to_annotations(self, context: NavContext) -> Annotations:
        return Annotations()


class _FakeTitanModel(NavModel):
    """Fake Titan model emitting one TITAN_LIMB feature at a chosen reliability.

    Frame quality on a hazy body is carried by the feature's reliability, not
    by a decline, so the fake exposes the reliability as a knob: ``0.0``
    reproduces a hard-zero frame (unframeable, occluded, or too small) and a
    value above the type gate reproduces a navigable one.
    """

    _abstract = True

    @classmethod
    def applies_to(cls, obs: Any) -> bool:
        """Never built by ``build_models_for_obs``; a test constructs it directly."""
        return False

    def __init__(self, obs: Any, *, reliability: float = 0.0) -> None:
        super().__init__('titan:TITAN', obs)
        self._reliability = reliability

    def create_model(self) -> None:
        self._metadata['body'] = 'TITAN'

    def to_features(self, context: NavContext) -> list[NavFeature]:
        return [
            NavFeature(
                feature_id='titan_limb:TITAN',
                feature_type=NavFeatureType.TITAN_LIMB,
                source_model='titan:TITAN',
                geometry=TitanHazeGeometry(
                    predicted_center_vu=(32.0, 32.0),
                    sun_angle_rad=0.0,
                    axis_degenerate=False,
                    phase_deg=30.0,
                    r_solid_px=12.0,
                    r_env_px=14.0,
                    km_per_px=25.0,
                    contaminant_mask=None,
                    filters=('CL1', 'CL2'),
                    bbox_extfov_vu=(18, 18, 47, 47),
                ),
                subject_range_km=1.2e6,
                position_cov_px=None,
                intensity_sigma_rel=0.0,
                preferred_filter=NavFilterSpec(kind=NavFilterKind.NONE),
                reliability=self._reliability,
                reliability_reasons=NavReliabilityBreakdown(
                    titan_envelope_diameter_px=28.0,
                    titan_occluded_fraction=0.0,
                ),
                usable_types=frozenset({NavFeatureType.TITAN_LIMB}),
                flags=TitanHazeFlags(body_name='TITAN'),
            )
        ]

    def to_annotations(self, context: NavContext) -> Annotations:
        return Annotations()


class _FakeCoveringBodyModel(NavModel):
    """A body model that declined a body covering the frame with no edge inside it.

    It emits nothing, which is what a declined body model does, and records
    the decline in its metadata, which is where the orchestrator reads it.
    """

    _abstract = True

    @classmethod
    def applies_to(cls, obs: Any) -> bool:
        """Never built by ``build_models_for_obs``; a test constructs it directly."""
        return False

    def __init__(self, obs: Any) -> None:
        """Build the stand-in over an observation.

        Parameters:
            obs: The observation the model is built against.
        """
        super().__init__('body:SATURN', obs)

    def create_model(self) -> None:
        """Record the decline, which is all a covering body's model does."""
        self._metadata['fills_extfov'] = True
        self._metadata['edge_in_frame'] = False

    def to_features(self, context: NavContext) -> list[NavFeature]:
        """Emit nothing, as a declined body model does.

        Parameters:
            context: The per-image navigation context, unread here.

        Returns:
            The empty list.
        """
        del context
        return []

    def to_annotations(self, context: NavContext) -> Annotations:
        """Draw nothing, there being no silhouette to draw.

        Parameters:
            context: The per-image navigation context, unread here.

        Returns:
            Empty annotations.
        """
        del context
        return Annotations()


class _FakeStarTechnique(NavTechnique):
    """Stand-in technique that always reports a fixed offset.

    ``_abstract = True`` keeps this (and every fake below) out of the
    process-wide ``NavTechnique._registry`` at import; the autouse
    ``_register_fakes`` fixture registers them for the duration of each
    test in this module.  A permanently registered fake would otherwise
    run inside every later full-ensemble navigation in the same worker
    (e.g. the sim invariant tests) and fuse its hardcoded offset into
    real results.
    """

    name = '_FakeStarTechnique'
    _abstract = True
    accepts_feature_types = frozenset({NavFeatureType.STAR})

    def is_feasible(self, features: list[NavFeature]) -> NavFeasibilityReport:
        if len(features) >= 1:
            return NavFeasibilityReport(
                feasible=True, reason='ok', consumed_feature_count=len(features)
            )
        return NavFeasibilityReport(feasible=False, reason='no_stars')

    def navigate(self, features: list[NavFeature], context: NavContext) -> NavTechniqueResult:
        # Noted on the way past so a test can ask whether the backplanes had
        # already been given back by the time a technique ran, which is the
        # half of the placement that a call count alone cannot show.
        obs = context.obs
        if isinstance(obs, _FakeObs):
            obs.resets_seen_by_a_technique = obs.reset_all_calls
        return NavTechniqueResult(
            technique_name=self.name,
            feature_ids=tuple(f.feature_id for f in features),
            offset_px=(1.5, 2.5),
            covariance_px2=np.eye(2, dtype=np.float64) * 0.25,
            confidence=0.85,
            spurious=False,
            at_edge=False,
            diagnostics=StarFieldDiagnostics(n_inliers=len(features)),
        )


@pytest.fixture
def fake_obs() -> _FakeObs:
    """Provide a clean fake observation."""
    return _FakeObs()


@pytest.fixture(autouse=True)
def _fakes_report_as_simulated(fakes_report_as_simulated: None) -> None:
    """Apply the shared simulated-instrument report to every test in this module."""


@pytest.fixture(autouse=True)
def _register_fakes() -> Iterator[None]:
    """Register this module's fake techniques for the duration of one test.

    The fakes carry ``_abstract = True`` so they never enter the global
    ``NavTechnique._registry`` at import; this fixture makes them
    name-resolvable (``only_techniques=['_FakeStarTechnique']``) inside
    this module's tests only, and guarantees no other test in the same
    process ever sees them.

    ``_RaisingTechnique`` is deliberately not among them and is registered by
    its own fixture instead.  A technique that raises now fails the image it
    raised on, so a module-wide registration would fail every test in this
    file whose scene offers a STAR feature -- and would fail them with a
    status reason describing the fake rather than whatever each test is
    about.
    """
    fakes: list[type[NavTechnique]] = [
        _FakeStarTechnique,
        _PassTwoTechnique,
        _InfeasibleTechnique,
        _FakeBodyPrimary,
        _FakeBodyFallback,
    ]
    NavTechnique._registry.extend(fakes)
    try:
        yield
    finally:
        for fake in fakes:
            NavTechnique._registry.remove(fake)


def test_orchestrator_runs_pipeline_end_to_end(fake_obs: _FakeObs) -> None:
    """A clean image + 1 star model + 1 technique -> status='success'."""
    obs = fake_obs
    model = _FakeStarModel(obs, feature_count=3)
    orch = NavOrchestrator(
        [model],
        only_techniques=['_FakeStarTechnique'],
    )
    result = orch.navigate(obs)  # type: ignore[arg-type]
    assert result.status == 'success'
    assert result.offset_px == (1.5, 2.5)
    assert [t.technique_name for t in result.per_technique] == ['_FakeStarTechnique']
    assert result.confidence_rank == 'high'


def test_the_backplanes_are_given_back_once_the_models_are_done(
    fake_obs: _FakeObs,
) -> None:
    """The observation is asked to drop its geometry, exactly once.

    This is the whole of the model stage's memory saving: about five
    gigabytes on a Voyager frame, held through every technique below for no
    reader.  Nothing about a result changes when the call is removed, so only
    an assertion that it happened can keep it.
    """
    obs = fake_obs
    orch = NavOrchestrator(
        [_FakeStarModel(obs, feature_count=3)], only_techniques=['_FakeStarTechnique']
    )
    result = orch.navigate(obs)  # type: ignore[arg-type]
    assert result.status == 'success'
    assert obs.reset_all_calls == 1


def test_the_backplanes_are_given_back_before_any_technique_runs(
    fake_obs: _FakeObs,
) -> None:
    """The release is placed ahead of the techniques, not merely somewhere.

    A technique is where the correlators want the largest arrays in the
    process, so a release after them would give the memory back at the one
    moment it was not needed.
    """
    obs = fake_obs
    orch = NavOrchestrator(
        [_FakeStarModel(obs, feature_count=3)], only_techniques=['_FakeStarTechnique']
    )
    orch.navigate(obs)  # type: ignore[arg-type]
    assert obs.resets_seen_by_a_technique == 1


def test_the_backplanes_are_given_back_even_when_no_feature_survives(
    fake_obs: _FakeObs,
) -> None:
    """A frame that fails at the feature gate releases them too.

    The failure returns from inside the same stage, so a release placed after
    that return would skip exactly the frames a batch produces most of.
    """
    obs = fake_obs
    orch = NavOrchestrator(
        [_FakeStarModel(obs, feature_count=0)], only_techniques=['_FakeStarTechnique']
    )
    result = orch.navigate(obs)  # type: ignore[arg-type]
    assert result.status == 'failed'
    assert obs.reset_all_calls == 1


def test_orchestrator_handles_nonzero_extfov_margin() -> None:
    """The pipeline accepts obs whose ``extdata`` is larger than ``data``.

    The image-quality classifier consumes ``obs.extdata`` and
    ``obs.extfov_data_sensor_mask()`` together, which must share the
    extended-FOV shape regardless of the per-instrument extfov margin.
    """
    obs = _FakeObs(
        image=np.full((64, 64), 100.0, dtype=np.float64),
        extfov_margin=(8, 12),
    )
    assert obs.extdata.shape == (80, 88)
    assert obs.extfov_data_sensor_mask().shape == (80, 88)
    model = _FakeStarModel(obs, feature_count=3)
    orch = NavOrchestrator([model], only_techniques=['_FakeStarTechnique'])
    result = orch.navigate(obs)  # type: ignore[arg-type]
    assert result.status == 'success'


def test_orchestrator_blank_image_short_circuits(fake_obs: _FakeObs) -> None:
    """A blank image yields status='failed' before any technique runs."""
    obs = _FakeObs(image=np.zeros((64, 64), np.float64))
    model = _FakeStarModel(obs, feature_count=3)
    orch = NavOrchestrator([model])
    result = orch.navigate(obs)  # type: ignore[arg-type]
    assert result.status == 'failed'
    assert result.status_reason == NavStatusReason.NO_SIGNAL_IN_IMAGE
    assert result.per_technique == []


def test_orchestrator_no_features_emitted_yields_no_features_extracted(
    fake_obs: _FakeObs,
) -> None:
    """A NavModel emitting zero features yields no_features_extracted."""
    obs = fake_obs
    model = _FakeStarModel(obs, feature_count=0)
    orch = NavOrchestrator([model])
    result = orch.navigate(obs)  # type: ignore[arg-type]
    assert result.status == 'failed'
    assert result.status_reason == NavStatusReason.NO_FEATURES_EXTRACTED


def test_orchestrator_titan_hard_zero_yields_all_features_gated(
    fake_obs: _FakeObs,
) -> None:
    """A Titan-only frame at hard-zero reliability ends all_features_gated."""
    obs = fake_obs
    model = _FakeTitanModel(obs, reliability=0.0)
    orch = NavOrchestrator([model])
    result = orch.navigate(obs)  # type: ignore[arg-type]
    assert result.status == 'failed'
    assert result.status_reason == NavStatusReason.ALL_FEATURES_GATED


def test_orchestrator_titan_hard_zero_records_gated_feature(
    fake_obs: _FakeObs,
) -> None:
    """The gated Titan frame carries an attributing TITAN_LIMB inventory record."""
    obs = fake_obs
    model = _FakeTitanModel(obs, reliability=0.0)
    orch = NavOrchestrator([model])
    result = orch.navigate(obs)  # type: ignore[arg-type]
    gated = [
        entry
        for entry in result.feature_inventory
        if entry.feature_type is NavFeatureType.TITAN_LIMB and entry.gated
    ]
    assert len(gated) == 1


def test_orchestrator_titan_hard_zero_gate_record_carries_breakdown(
    fake_obs: _FakeObs,
) -> None:
    """The gate record names the envelope diameter that produced the score."""
    obs = fake_obs
    model = _FakeTitanModel(obs, reliability=0.0)
    orch = NavOrchestrator([model])
    result = orch.navigate(obs)  # type: ignore[arg-type]
    entry = next(e for e in result.feature_inventory if e.feature_type is NavFeatureType.TITAN_LIMB)
    assert entry.reliability_reasons.titan_envelope_diameter_px == 28.0


def test_orchestrator_titan_plus_stars_navigates_normally(
    fake_obs: _FakeObs,
) -> None:
    """A gated Titan alongside navigable stars still navigates on the stars."""
    obs = fake_obs
    models = [_FakeStarModel(obs, feature_count=3), _FakeTitanModel(obs, reliability=0.0)]
    orch = NavOrchestrator(models, only_techniques=['_FakeStarTechnique'])
    result = orch.navigate(obs)  # type: ignore[arg-type]
    assert result.status == 'success'
    assert result.status_reason == NavStatusReason.OK


def test_orchestrator_titan_usable_but_unfittable_yields_all_techniques_spurious() -> None:
    """A usable Titan feature the real fit rejects ends all_techniques_spurious.

    The image is pure noise, so every symmetry and arc gate fails; the
    technique is expected to report a named gate rather than an offset.
    """
    obs = _FakeObs(extfov_margin=(8, 8))
    model = _FakeTitanModel(obs, reliability=0.9)
    orch = NavOrchestrator([model], only_techniques=['TitanHazeNav'])
    result = orch.navigate(obs)  # type: ignore[arg-type]
    assert result.status == 'failed'
    assert result.status_reason == NavStatusReason.ALL_TECHNIQUES_SPURIOUS


def test_a_covering_body_alone_files_the_image_as_one_nothing_could_navigate() -> None:
    """With nothing else in view, the gate's reason gives way to the covering body's."""
    obs = _FakeObs(extfov_margin=(8, 8))
    orch = NavOrchestrator([_FakeCoveringBodyModel(obs)], only_techniques=['TitanHazeNav'])
    result = orch.navigate(obs)  # type: ignore[arg-type]
    assert result.status_reason == NavStatusReason.BODY_FILLS_FOV


def test_a_gated_feature_in_front_of_a_covering_body_keeps_the_gate_reason() -> None:
    """A feature that was in view and fell to the gate is a failure to explain.

    The covering body's reason is for the image with nothing navigable in it,
    and a Titan limb the gate dropped was something in front of the body.
    """
    obs = _FakeObs(extfov_margin=(8, 8))
    models = [_FakeTitanModel(obs, reliability=0.0), _FakeCoveringBodyModel(obs)]
    orch = NavOrchestrator(models, only_techniques=['TitanHazeNav'])
    result = orch.navigate(obs)  # type: ignore[arg-type]
    assert result.status_reason == NavStatusReason.ALL_FEATURES_GATED


def test_a_covering_body_does_not_override_a_reason_a_technique_reached() -> None:
    """Something a technique ran on was in view, so the image could have been navigated.

    A Titan limb the haze technique fitted and rejected is not the image with
    nothing navigable in it, and the ensemble's own reason stands.
    """
    obs = _FakeObs(extfov_margin=(8, 8))
    models = [_FakeTitanModel(obs, reliability=0.9), _FakeCoveringBodyModel(obs)]
    orch = NavOrchestrator(models, only_techniques=['TitanHazeNav'])
    result = orch.navigate(obs)  # type: ignore[arg-type]
    assert result.status == 'failed'
    assert result.status_reason == NavStatusReason.ALL_TECHNIQUES_SPURIOUS


def test_orchestrator_titan_spurious_result_names_a_gate() -> None:
    """The spurious Titan result attributes its failure to a named fit gate."""
    obs = _FakeObs(extfov_margin=(8, 8))
    model = _FakeTitanModel(obs, reliability=0.9)
    orch = NavOrchestrator([model], only_techniques=['TitanHazeNav'])
    result = orch.navigate(obs)  # type: ignore[arg-type]
    diagnostics = result.per_technique[0].diagnostics
    assert diagnostics.gate_failed is not None  # type: ignore[union-attr]


def test_normalize_model_patterns_expands_bare_prefix() -> None:
    """A bare prefix without colon expands to ``prefix:*`` so ``rings`` matches ``rings:SATURN``."""
    from spindoctor.nav_orchestrator.orchestrator import _normalize_model_patterns

    names = ['stars', 'rings:SATURN', 'body:DIONE', 'body:SATURN']
    out = _normalize_model_patterns('rings', names)
    assert 'rings:*' in out


def test_normalize_model_patterns_uppercases_value_after_colon() -> None:
    """``body:saturn`` is normalized to ``body:SATURN``."""
    from spindoctor.nav_orchestrator.orchestrator import _normalize_model_patterns

    names = ['body:SATURN', 'body:DIONE']
    assert _normalize_model_patterns('body:saturn', names) == ['body:SATURN']


def test_normalize_model_patterns_preserves_bang_exclusion() -> None:
    """A leading ``!`` is preserved through the normalization."""
    from spindoctor.nav_orchestrator.orchestrator import _normalize_model_patterns

    names = ['stars', 'rings:SATURN', 'body:DIONE']
    out = _normalize_model_patterns('!rings', names)
    assert '!rings:*' in out


def test_normalize_model_patterns_preserves_star_token_for_unnamespaced_models() -> None:
    """``stars`` (with no namespace) still matches ``stars`` after normalization."""
    from spindoctor.nav_orchestrator.orchestrator import _normalize_model_patterns

    names = ['stars', 'rings:SATURN']
    # With both styles in the registry the bare token should match both
    # the literal name and any namespaced variant.
    out = _normalize_model_patterns('stars', names)
    assert 'stars' in out  # matches 'stars'
    assert 'stars:*' in out  # matches potential 'stars:FOO'


def test_orchestrator_only_models_filter_drops_models(fake_obs: _FakeObs) -> None:
    """only_models='!stars' drops the stars model entirely."""
    obs = fake_obs
    model = _FakeStarModel(obs, feature_count=3)
    orch = NavOrchestrator([model], only_models='!stars')
    result = orch.navigate(obs)  # type: ignore[arg-type]
    assert result.status == 'failed'
    assert result.status_reason == NavStatusReason.NO_FEATURES_EXTRACTED


def test_orchestrator_only_techniques_filter_drops_techniques(
    fake_obs: _FakeObs,
) -> None:
    """An exclusion glob that rejects every STAR technique yields ``no_feasible_techniques``.

    The exclude list covers ``_FakeStarTechnique`` plus every shipped
    STAR-accepting NavTechnique so the only feasible matches against
    the fake STAR features are filtered out, leaving an empty pass-1
    result list and the corresponding status reason.
    """
    obs = fake_obs
    model = _FakeStarModel(obs, feature_count=3)
    orch = NavOrchestrator(
        [model],
        only_techniques=[
            '!_FakeStarTechnique',
            '!Star*',
        ],
    )
    result = orch.navigate(obs)  # type: ignore[arg-type]
    assert result.status == 'failed'
    assert result.status_reason == NavStatusReason.NO_FEASIBLE_TECHNIQUES


def test_orchestrator_only_models_mixed_include_exclude(fake_obs: _FakeObs) -> None:
    """Mixed include/exclude patterns on ``only_models`` apply both gates.

    ``only_models`` accepts the same glob-with-negation grammar as
    ``only_techniques``: include patterns admit every match; the
    leading-bang exclusion drops any name matching the exclude
    pattern, applied after inclusion.
    """
    obs = fake_obs
    model = _FakeStarModel(obs, feature_count=3)
    # Include everything ('*') but exclude names starting with 'st' (the
    # stars model).  No models survive, so feature extraction yields the
    # NO_FEATURES_EXTRACTED status the single-pattern test already covers.
    orch = NavOrchestrator([model], only_models=['*', '!st*'])
    result = orch.navigate(obs)  # type: ignore[arg-type]
    assert result.status == 'failed'
    assert result.status_reason == NavStatusReason.NO_FEATURES_EXTRACTED


def test_orchestrator_only_models_mixed_keeps_matching_inclusion(
    fake_obs: _FakeObs,
) -> None:
    """Mixed pattern ``['stars', '!ring*']`` keeps ``stars`` (no exclusion match)."""
    obs = fake_obs
    model = _FakeStarModel(obs, feature_count=3)
    # Include only 'stars'; exclude any 'ring*' (no match — kept).
    orch = NavOrchestrator(
        [model],
        only_models=['stars', '!ring*'],
        only_techniques=['_FakeStarTechnique'],
    )
    result = orch.navigate(obs)  # type: ignore[arg-type]
    assert result.status == 'success'


def test_orchestrator_only_techniques_mixed_include_exclude(
    fake_obs: _FakeObs,
) -> None:
    """Mixed include/exclude patterns on ``only_techniques`` apply both gates."""
    obs = fake_obs
    model = _FakeStarModel(obs, feature_count=3)
    # Include everything but exclude techniques whose name contains 'Pass'.
    # ``_FakeStarTechnique`` survives; ``_PassTwoTechnique`` (registered
    # later in this module) does not.
    orch = NavOrchestrator(
        [model],
        only_techniques=['*', '!*Pass*'],
    )
    result = orch.navigate(obs)  # type: ignore[arg-type]
    assert result.status == 'success'
    technique_names = {t.technique_name for t in result.per_technique}
    assert '_FakeStarTechnique' in technique_names
    assert '_PassTwoTechnique' not in technique_names


def test_orchestrator_marks_technique_results_in_inventory(
    fake_obs: _FakeObs,
) -> None:
    """Successful runs carry a feature_inventory listing the kept features."""
    obs = fake_obs
    model = _FakeStarModel(obs, feature_count=3)
    orch = NavOrchestrator([model])
    result = orch.navigate(obs)  # type: ignore[arg-type]
    assert len(result.feature_inventory) == 3
    assert all(not entry.gated for entry in result.feature_inventory)
    assert all(entry.gate_reason is None for entry in result.feature_inventory)


def test_orchestrator_passes_classifier_thresholds_through(fake_obs: _FakeObs) -> None:
    """Custom ImageQualityThresholds change the classification verdict."""
    image = np.full((64, 64), 4095.0, np.float64)
    obs = _FakeObs(image=image)
    model = _FakeStarModel(obs, feature_count=3)
    orch = NavOrchestrator(
        [model],
        image_quality_thresholds=raw_thresholds(saturation_threshold_dn=4095.0),
    )
    result = orch.navigate(obs)  # type: ignore[arg-type]
    assert result.status_reason == NavStatusReason.IMAGE_OVEREXPOSED


def test_the_saturation_mask_reads_the_frames_own_level(provenance: Provenance) -> None:
    """The mask flags a pixel at the level the observation gives, not the camera's ceiling."""
    image = np.full((8, 8), 100.0)
    image[3, 3] = 1600.0
    obs = _FakeObs(image=image, saturation_dn=1500.0)
    context, _ = NavOrchestrator([])._make_context(obs, provenance)  # type: ignore[arg-type]
    assert context.saturation_mask_ext.sum() == 1
    assert bool(context.saturation_mask_ext[3, 3])


def test_the_saturation_mask_leaves_out_pixels_the_sensor_mask_excludes(
    provenance: Provenance,
) -> None:
    """A pixel at the level that the sensor mask excludes is not flagged saturated."""
    image = np.full((8, 8), 100.0)
    image[3, 3] = 4095.0
    image[5, 5] = 4095.0
    sensor_mask = np.ones((8, 8), bool)
    sensor_mask[3, 3] = False
    obs = _FakeObs(image=image, sensor_mask=sensor_mask)
    context, _ = NavOrchestrator([])._make_context(obs, provenance)  # type: ignore[arg-type]
    assert not bool(context.saturation_mask_ext[3, 3])
    assert bool(context.saturation_mask_ext[5, 5])


def test_an_excluded_column_does_not_change_the_gradients_of_the_read_pixels(
    provenance: Provenance,
) -> None:
    """The value stored in an excluded column leaves the gradients beside it unchanged."""
    rng = np.random.default_rng(seed=7)
    image = rng.standard_normal((16, 16)) * 5.0 + 100.0
    sensor_mask = np.ones((16, 16), bool)
    sensor_mask[:, 0] = False
    gradients = []
    for value in (0.0, 5000.0):
        changed = image.copy()
        changed[:, 0] = value
        obs = _FakeObs(image=changed, sensor_mask=sensor_mask)
        context, _ = NavOrchestrator([])._make_context(obs, provenance)  # type: ignore[arg-type]
        assert context.image_gradient_ext is not None
        gradients.append(context.image_gradient_ext[:, 1:])
    assert np.array_equal(gradients[0], gradients[1])


def _unread_frame() -> _FakeObs:
    """Build a frame with padding, lost lines, and an excluded column."""
    rng = np.random.default_rng(seed=11)
    image = rng.standard_normal((48, 48)) * 3.0 + 100.0
    image[:, 20:30] += 400.0
    image[30:33, :] = 0.0
    margin = 6
    sensor_mask = np.zeros((48 + 2 * margin, 48 + 2 * margin), bool)
    sensor_mask[margin:-margin, margin:-margin] = True
    sensor_mask[:, margin] = False
    return _FakeObs(image=image, sensor_mask=sensor_mask, extfov_margin=(margin, margin))


def test_read_image_holds_zero_at_every_unread_pixel() -> None:
    """The image read in is 0.0 at every unread pixel, the excluded column included."""
    read = read_image(_unread_frame())  # type: ignore[arg-type]
    assert np.all(read.raw_image[read.unread] == 0.0)


@pytest.mark.parametrize('garbage', ['normal', 'high', 'low'])
def test_no_context_product_depends_on_the_value_of_an_unread_pixel(
    provenance: Provenance, garbage: str
) -> None:
    """Garbage at every unread pixel leaves each image-side product bit-identical."""
    orchestrator = NavOrchestrator([])
    obs = _unread_frame()
    read = read_image(obs)  # type: ignore[arg-type]
    assert read.unread.any()
    values = {
        'normal': np.random.default_rng(2).normal(0.0, 1.0e6, read.raw_image.shape),
        'high': np.full(read.raw_image.shape, 1.0e12),
        'low': np.full(read.raw_image.shape, -1.0e12),
    }[garbage]
    clean, clean_result = orchestrator._build_context(obs, read, provenance)  # type: ignore[arg-type]
    garbled_read = replace(read, raw_image=np.where(read.unread, values, read.raw_image))
    dirty, dirty_result = orchestrator._build_context(obs, garbled_read, provenance)  # type: ignore[arg-type]
    assert np.array_equal(dirty.unread_mask_ext, read.unread)
    assert dirty.image_noise_sigma == clean.image_noise_sigma
    assert dirty_result == clean_result
    for name in (
        'image_gradient_ext',
        'image_gradient_vu_ext',
        'image_edge_dt_ext',
        'cosmic_ray_mask_ext',
        'saturation_mask_ext',
    ):
        assert np.array_equal(getattr(dirty, name), getattr(clean, name)), name


class _RaisingModel(NavModel):
    """NavModel whose ``to_features`` always raises a RuntimeError."""

    _abstract = True

    @classmethod
    def applies_to(cls, obs: Any) -> bool:
        """Never built by ``build_models_for_obs``; a test constructs it directly."""
        return False

    def __init__(self, obs: Any) -> None:
        super().__init__('raising', obs)

    def create_model(self) -> None:
        self._metadata['raised'] = True

    def to_features(self, context: NavContext) -> list[NavFeature]:
        raise RuntimeError('synthetic to_features failure')

    def to_annotations(self, context: NavContext) -> Annotations:
        raise RuntimeError('synthetic to_annotations failure')


class _RaisingTechnique(NavTechnique):
    """NavTechnique whose ``navigate`` always raises a RuntimeError."""

    name = '_RaisingTechnique'
    _abstract = True  # scoped to this module via _register_fakes
    accepts_feature_types = frozenset({NavFeatureType.STAR})

    def is_feasible(self, features: list[NavFeature]) -> NavFeasibilityReport:
        return NavFeasibilityReport(
            feasible=True, reason='ok', consumed_feature_count=len(features)
        )

    def navigate(self, features: list[NavFeature], context: NavContext) -> NavTechniqueResult:
        raise RuntimeError('synthetic navigate failure')


class _PassTwoTechnique(NavTechnique):
    """Pass-2 (requires_prior=True) technique that captures the prior offset and angle."""

    name = '_PassTwoTechnique'
    _abstract = True  # scoped to this module via _register_fakes
    accepts_feature_types = frozenset({NavFeatureType.STAR})
    requires_prior = True
    captured_prior: tuple[float, float] | None = None
    captured_rotation: float | None = None

    def is_feasible(self, features: list[NavFeature]) -> NavFeasibilityReport:
        return NavFeasibilityReport(feasible=True, reason='ok')

    def navigate(self, features: list[NavFeature], context: NavContext) -> NavTechniqueResult:
        type(self).captured_prior = context.prior_offset_px
        type(self).captured_rotation = context.prior_rotation_rad
        result = NavTechniqueResult(
            technique_name=self.name,
            feature_ids=tuple(f.feature_id for f in features),
            offset_px=(1.5, 2.5),
            covariance_px2=np.eye(2, dtype=np.float64) * 0.04,
            confidence=0.9,
            spurious=False,
            at_edge=False,
            diagnostics=StarFieldDiagnostics(n_inliers=len(features)),
        )
        if context.fit_camera_rotation:
            # A frame that fits a roll takes 3-DoF results; this one measures no angle.
            return replace(
                result,
                covariance_px2=np.diag([0.04, 0.04, ROTATION_UNOBSERVABLE_VARIANCE]),
                rotation_rad=0.0,
            )
        return result


class _InfeasibleTechnique(NavTechnique):
    """NavTechnique whose ``is_feasible`` always refuses with a fixed reason."""

    name = '_InfeasibleTechnique'
    _abstract = True  # scoped to this module via _register_fakes
    accepts_feature_types = frozenset({NavFeatureType.STAR})

    def is_feasible(self, features: list[NavFeature]) -> NavFeasibilityReport:
        return NavFeasibilityReport(feasible=False, reason='needs at least 999 stars')

    def navigate(self, features: list[NavFeature], context: NavContext) -> NavTechniqueResult:
        raise AssertionError('an infeasible technique must never be navigated')


@pytest.fixture
def _register_raising_technique() -> Iterator[None]:
    """Make ``_RaisingTechnique`` name-resolvable for one test.

    Scoped to the tests that want it because a technique that raises fails
    the image, so a module-wide registration would fail every star-bearing
    scene in this file.
    """
    NavTechnique._registry.append(_RaisingTechnique)
    try:
        yield
    finally:
        NavTechnique._registry.remove(_RaisingTechnique)


def test_a_raising_to_features_fails_the_image(
    fake_obs: _FakeObs, capsys: pytest.CaptureFixture[str]
) -> None:
    """A NavModel.to_features that raises fails the image as internal_error."""
    obs = fake_obs
    model = _RaisingModel(obs)
    orch = NavOrchestrator([model])
    result = orch.navigate(obs)  # type: ignore[arg-type]
    captured = capsys.readouterr()
    assert result.status == 'failed'
    assert result.status_reason == NavStatusReason.INTERNAL_ERROR
    assert result.internal_error is not None
    assert result.internal_error.component == 'raising.to_features'
    assert result.internal_error.exception_type == 'RuntimeError'
    assert 'synthetic to_features failure' in captured.out


def test_a_raising_create_model_fails_the_image(fake_obs: _FakeObs) -> None:
    """A NavModel.create_model that raises fails the image as internal_error."""
    obs = fake_obs

    class _BadBuildModel(_FakeStarModel):
        """Star model whose ``create_model`` raises."""

        _abstract = True

        def create_model(self) -> None:
            """Raise instead of building."""
            raise ValueError('synthetic create_model failure')

    orch = NavOrchestrator([_BadBuildModel(obs, feature_count=2)])
    result = orch.navigate(obs)  # type: ignore[arg-type]
    assert result.status == 'failed'
    assert result.status_reason == NavStatusReason.INTERNAL_ERROR
    assert result.internal_error is not None
    assert result.internal_error.component == 'stars.create_model'
    assert result.internal_error.exception_type == 'ValueError'


@pytest.mark.usefixtures('_register_raising_technique')
def test_a_raising_technique_fails_the_image(
    fake_obs: _FakeObs, capsys: pytest.CaptureFixture[str]
) -> None:
    """A NavTechnique.navigate that raises fails the image as internal_error."""
    obs = fake_obs
    model = _FakeStarModel(obs, feature_count=3)
    orch = NavOrchestrator([model], only_techniques='_RaisingTechnique')
    result = orch.navigate(obs)  # type: ignore[arg-type]
    captured = capsys.readouterr()
    assert result.status == 'failed'
    assert result.status_reason == NavStatusReason.INTERNAL_ERROR
    assert result.internal_error is not None
    assert result.internal_error.component == '_RaisingTechnique.navigate'
    assert result.internal_error.exception_type == 'RuntimeError'
    assert 'synthetic navigate failure' in captured.out


@pytest.mark.usefixtures('_register_raising_technique')
def test_a_raising_technique_is_not_answered_from_the_survivors(
    fake_obs: _FakeObs,
) -> None:
    """One technique raising fails the image although another one succeeded.

    This is the property the whole change exists for: before it, the working
    technique's offset was reported as a success and nothing downstream could
    tell that answer apart from one computed with every technique intact.
    """
    obs = fake_obs
    model = _FakeStarModel(obs, feature_count=3)
    orch = NavOrchestrator([model], only_techniques=['_FakeStarTechnique', '_RaisingTechnique'])
    result = orch.navigate(obs)  # type: ignore[arg-type]
    assert result.status == 'failed'
    assert result.status_reason == NavStatusReason.INTERNAL_ERROR
    assert result.offset_px is None


def test_a_contract_violation_is_not_reclassified_as_an_internal_error(
    fake_obs: _FakeObs,
) -> None:
    """A NavContractError still reports contract_violation, carrying no record."""
    obs = fake_obs

    class _ContractBreakingModel(_FakeStarModel):
        """Star model whose ``to_features`` violates an internal contract."""

        _abstract = True

        def to_features(self, context: NavContext) -> list[NavFeature]:
            """Raise the contract error."""
            raise NavContractError('synthetic contract violation')

    orch = NavOrchestrator([_ContractBreakingModel(obs, feature_count=2)])
    result = orch.navigate(obs)  # type: ignore[arg-type]
    assert result.status_reason == NavStatusReason.CONTRACT_VIOLATION
    assert result.internal_error is None


def test_orchestrator_refuses_a_roll_past_the_limit_before_the_ensemble(
    fake_obs: _FakeObs, capsys: pytest.CaptureFixture[str]
) -> None:
    """A roll past max_rotation_deg is reported spurious, so it never reaches the ensemble."""

    class _OverRotatedTechnique(NavTechnique):
        """Technique whose 3-DoF rotation is past the camera's rotation limit."""

        name = '_OverRotatedTechnique'
        Tuning = object
        accepts_feature_types = frozenset({NavFeatureType.STAR})

        def is_feasible(self, features: list[NavFeature]) -> NavFeasibilityReport:
            return NavFeasibilityReport(
                feasible=True, reason='ok', consumed_feature_count=len(features)
            )

        def navigate(self, features: list[NavFeature], context: NavContext) -> NavTechniqueResult:
            return NavTechniqueResult(
                technique_name=self.name,
                feature_ids=tuple(f.feature_id for f in features),
                offset_px=(1.5, 2.5),
                covariance_px2=np.diag([0.04, 0.04, 1.0e-4]).astype(np.float64),
                confidence=0.85,
                spurious=False,
                at_edge=False,
                diagnostics=StarFieldDiagnostics(n_inliers=len(features)),
                rotation_rad=float(np.radians(10.0)),
                sigma_rotation_rad=0.01,
            )

    try:
        obs = fake_obs
        model = _FakeStarModel(obs, feature_count=3)
        orch = NavOrchestrator([model], only_techniques=['_OverRotatedTechnique'])
        result = orch.navigate(obs)  # type: ignore[arg-type]
    finally:
        NavTechnique._registry.remove(_OverRotatedTechnique)
    captured = capsys.readouterr()
    assert result.status_reason == NavStatusReason.ALL_TECHNIQUES_SPURIOUS
    assert 'at or past the 5.000 deg limit; reporting it as spurious' in captured.out


def test_orchestrator_technique_contract_error_not_swallowed_as_no_result(
    fake_obs: _FakeObs, capsys: pytest.CaptureFixture[str]
) -> None:
    """A NavContractError from a technique is not sandboxed as an ordinary failure."""

    class _ContractRaisingTechnique(NavTechnique):
        """Technique whose ``navigate`` raises NavContractError directly."""

        name = '_ContractRaisingTechnique'
        Tuning = object
        accepts_feature_types = frozenset({NavFeatureType.STAR})

        def is_feasible(self, features: list[NavFeature]) -> NavFeasibilityReport:
            return NavFeasibilityReport(
                feasible=True, reason='ok', consumed_feature_count=len(features)
            )

        def navigate(self, features: list[NavFeature], context: NavContext) -> NavTechniqueResult:
            raise NavContractError('synthetic contract violation in navigate')

    try:
        obs = fake_obs
        model = _FakeStarModel(obs, feature_count=3)
        orch = NavOrchestrator([model], only_techniques=['_ContractRaisingTechnique'])
        result = orch.navigate(obs)  # type: ignore[arg-type]
    finally:
        NavTechnique._registry.remove(_ContractRaisingTechnique)
    captured = capsys.readouterr()
    # An ordinary technique failure would yield no_feasible_techniques (the
    # sandbox drops the result); the contract violation must surface instead.
    assert result.status_reason == NavStatusReason.CONTRACT_VIOLATION
    assert 'CONTRACT VIOLATION in NavTechnique _ContractRaisingTechnique' in captured.out
    assert 'synthetic contract violation in navigate' in captured.out


def test_orchestrator_pass2_receives_pass1_prior(fake_obs: _FakeObs) -> None:
    """Pass-2 techniques observe the pass-1 ensemble's offset as ``prior_offset_px``."""
    obs = fake_obs
    model = _FakeStarModel(obs, feature_count=3)
    _PassTwoTechnique.captured_prior = None
    orch = NavOrchestrator(
        [model],
        only_techniques=['_FakeStarTechnique', '_PassTwoTechnique'],
    )
    result = orch.navigate(obs)  # type: ignore[arg-type]
    assert result.status == 'success'
    # The pass-2 technique captured the pass-1 ensemble's offset (which equals
    # the single _FakeStarTechnique offset of (1.5, 2.5)).
    assert _PassTwoTechnique.captured_prior == (1.5, 2.5)


def test_orchestrator_pass2_has_no_angle_when_pass1_agreed_none(fake_obs: _FakeObs) -> None:
    """Pass 2 sees ``prior_rotation_rad`` as ``None`` when pass 1 did not fit a roll."""
    _PassTwoTechnique.captured_rotation = 1.0  # overwritten when pass 2 runs
    orch = NavOrchestrator(
        [_FakeStarModel(fake_obs, feature_count=3)],
        only_techniques=['_FakeStarTechnique', '_PassTwoTechnique'],
    )
    orch.navigate(fake_obs)  # type: ignore[arg-type]
    assert _PassTwoTechnique.captured_rotation is None


def test_orchestrator_records_model_metadata(fake_obs: _FakeObs) -> None:
    """The NavResult.model_metadata dict is populated from each model.metadata."""
    obs = fake_obs
    model = _FakeStarModel(obs, feature_count=2)
    orch = NavOrchestrator([model])
    result = orch.navigate(obs)  # type: ignore[arg-type]
    assert 'stars' in result.model_metadata
    assert result.model_metadata['stars']['feature_count'] == 2


def test_orchestrator_records_annotations(fake_obs: _FakeObs) -> None:
    """Annotations from every NavModel are merged into NavResult.annotations.

    The navigation is asserted to have reached the merge, because a failed
    result carries an empty ``Annotations`` too: checking only the type
    passes on a run that never called ``to_annotations`` at all.
    """
    obs = fake_obs
    model = _FakeStarModel(obs, feature_count=2)
    orch = NavOrchestrator([model])
    result = orch.navigate(obs)  # type: ignore[arg-type]
    assert result.status_reason != NavStatusReason.INTERNAL_ERROR
    assert isinstance(result.annotations, Annotations)


def test_orchestrator_low_reliability_features_all_gated(fake_obs: _FakeObs) -> None:
    """Every feature below the gate yields ALL_FEATURES_GATED."""
    obs = fake_obs

    class _LowReliabilityStarModel(_FakeStarModel):
        _abstract = True

        def to_features(self, context: NavContext) -> list[NavFeature]:
            return [replace(f, reliability=0.01) for f in super().to_features(context)]

    model = _LowReliabilityStarModel(obs, feature_count=3)
    orch = NavOrchestrator([model])
    result = orch.navigate(obs)  # type: ignore[arg-type]
    assert result.status_reason == NavStatusReason.ALL_FEATURES_GATED


def test_a_raising_to_annotations_fails_the_image(
    fake_obs: _FakeObs, capsys: pytest.CaptureFixture[str]
) -> None:
    """A failing to_annotations fails the image, though a sibling model worked.

    Annotations only feed the summary PNG, so failing the whole image for one
    is the severest reading of the rule.  It is the rule all the same: a model
    that cannot describe what it found is in a state nobody planned for, and
    an offset reported from a run that hit one would be indistinguishable from
    an offset reported from a run that did not.
    """
    obs = fake_obs

    class _GoodModel(_FakeStarModel):
        """Star model that annotates normally."""

        _abstract = True

    class _BadAnnotationModel(_FakeStarModel):
        """Star model whose ``to_annotations`` raises."""

        _abstract = True

        def to_annotations(self, context: NavContext) -> Annotations:
            """Raise instead of annotating."""
            raise RuntimeError('synthetic to_annotations failure')

    bad = _BadAnnotationModel(obs, feature_count=2)
    good = _GoodModel(obs, feature_count=1)
    orch = NavOrchestrator([bad, good], only_techniques=['_FakeStarTechnique'])
    result = orch.navigate(obs)  # type: ignore[arg-type]
    captured = capsys.readouterr()
    assert result.status == 'failed'
    assert result.status_reason == NavStatusReason.INTERNAL_ERROR
    assert result.internal_error is not None
    assert result.internal_error.component == 'stars.to_annotations'
    assert 'synthetic to_annotations failure' in captured.out


def test_prepare_returns_context_and_features(fake_obs: _FakeObs) -> None:
    """``prepare`` builds the context and returns the gated feature list."""
    obs = fake_obs
    model = _FakeStarModel(obs, feature_count=3)
    orch = NavOrchestrator([model])
    prep = orch.prepare(obs)  # type: ignore[arg-type]
    assert prep.context.obs is obs
    assert len(prep.features) == 3
    assert {f.feature_type for f in prep.features} == {NavFeatureType.STAR}


def test_prepare_does_not_short_circuit_on_blank_image() -> None:
    """``prepare`` keeps going on hard-failure images so manual nav can inspect them.

    ``navigate`` returns a failed NavResult on a blank image, but
    ``prepare`` is the entry point for the manual-nav dialog — the
    operator may legitimately want to look at a blank or saturated frame.
    """
    obs = _FakeObs(image=np.zeros((64, 64), np.float64))
    model = _FakeStarModel(obs, feature_count=0)
    orch = NavOrchestrator([model])
    prep = orch.prepare(obs)  # type: ignore[arg-type]
    assert prep.context.image_classifier.image_class == 'blank'
    assert prep.features == []


def test_prepare_drops_models_via_only_models_filter() -> None:
    """The ``only_models`` glob filter is honored by ``prepare`` too."""
    obs = _FakeObs()
    model = _FakeStarModel(obs, feature_count=3)
    orch = NavOrchestrator([model], only_models='!stars')
    prep = orch.prepare(obs)  # type: ignore[arg-type]
    assert prep.features == []


def test_prepare_apply_gate_false_returns_gated_features() -> None:
    """``apply_gate=False`` returns every emitted feature, including gated ones."""

    class _LowReliabilityModel(_FakeStarModel):
        _abstract = True

        def to_features(self, context: NavContext) -> list[NavFeature]:
            return [replace(f, reliability=0.01) for f in super().to_features(context)]

    obs = _FakeObs()
    model = _LowReliabilityModel(obs, feature_count=2)
    orch = NavOrchestrator([model])
    gated_prep = orch.prepare(obs, apply_gate=True)  # type: ignore[arg-type]
    full_prep = orch.prepare(obs, apply_gate=False)  # type: ignore[arg-type]
    assert gated_prep.features == []
    assert len(full_prep.features) == 2


# --- Pass-1 fallback-skip regression tests ---


class _FakeBodyModel(NavModel):
    """Fake NavModel that emits one BODY_DISC + one BODY_BLOB for one body."""

    _abstract = True

    @classmethod
    def applies_to(cls, obs: Any) -> bool:
        """Never built by ``build_models_for_obs``; a test constructs it directly."""
        return False

    def __init__(self, obs: Any, *, body_name: str = 'TestMoon') -> None:
        super().__init__('body:test', obs)
        self._body_name = body_name

    def create_model(self) -> None:
        self._metadata['feature_count'] = 2

    def to_features(self, context: NavContext) -> list[NavFeature]:
        disc = NavFeature(
            feature_id=f'body_disc:{self._body_name}',
            feature_type=NavFeatureType.BODY_DISC,
            source_model='body:test',
            geometry=BodyDiscGeometry(
                bbox_extfov_vu=(0, 0, 16, 16),
                predicted_center_vu=(8.0, 8.0),
                overflow_fraction=0.0,
            ),
            usable_types=frozenset({NavFeatureType.BODY_DISC}),
            flags=BodyDiscFlags(body_name=self._body_name),
            subject_range_km=1.0e8,
            position_cov_px=np.eye(2, dtype=np.float64) * 0.25,
            intensity_sigma_rel=0.05,
            preferred_filter=NavFilterSpec(kind=NavFilterKind.NONE),
            reliability=0.8,
            reliability_reasons=NavReliabilityBreakdown(visible_lit_fraction=1.0),
        )
        blob = NavFeature(
            feature_id=f'body_blob:{self._body_name}',
            feature_type=NavFeatureType.BODY_BLOB,
            source_model='body:test',
            geometry=BodyBlobGeometry(
                bbox_extfov_vu=(0, 0, 16, 16),
                predicted_center_vu=(8.0, 8.0),
                predicted_diameter_px=8.0,
            ),
            usable_types=frozenset({NavFeatureType.BODY_BLOB}),
            flags=BodyBlobFlags(body_name=self._body_name, predicted_diameter_px=8.0),
            subject_range_km=1.0e8,
            position_cov_px=np.eye(2, dtype=np.float64) * 0.25,
            intensity_sigma_rel=0.05,
            preferred_filter=NavFilterSpec(kind=NavFilterKind.NONE),
            reliability=0.8,
            reliability_reasons=NavReliabilityBreakdown(visible_lit_fraction=1.0),
        )
        return [disc, blob]

    def to_annotations(self, context: NavContext) -> Annotations:
        return Annotations()


class _FakeBodyPrimary(NavTechnique):
    """Primary technique consuming BODY_DISC; tracks how many times it ran."""

    name = '_FakeBodyPrimary'
    _abstract = True  # scoped to this module via _register_fakes
    accepts_feature_types = frozenset({NavFeatureType.BODY_DISC})
    tier = 'primary'
    run_count: int = 0
    spurious_override: bool = False

    def is_feasible(self, features: list[NavFeature]) -> NavFeasibilityReport:
        eligible = [f for f in features if f.feature_type is NavFeatureType.BODY_DISC]
        if not eligible:
            return NavFeasibilityReport(feasible=False, reason='no_body_disc')
        return NavFeasibilityReport(
            feasible=True, reason='ok', consumed_feature_count=len(eligible)
        )

    def navigate(self, features: list[NavFeature], context: NavContext) -> NavTechniqueResult:
        type(self).run_count += 1
        return NavTechniqueResult(
            technique_name=self.name,
            feature_ids=tuple(f.feature_id for f in features),
            offset_px=(1.0, 2.0),
            covariance_px2=np.eye(2, dtype=np.float64) * 0.25,
            confidence=0.85,
            spurious=type(self).spurious_override,
            at_edge=False,
            diagnostics=StarFieldDiagnostics(n_inliers=len(features)),
            source_bodies=body_names_from_features(features),
        )


class _FakeBodyFallback(NavTechnique):
    """Fallback technique consuming BODY_BLOB; tracks how many times it ran."""

    name = '_FakeBodyFallback'
    _abstract = True  # scoped to this module via _register_fakes
    accepts_feature_types = frozenset({NavFeatureType.BODY_BLOB})
    tier = 'fallback'
    run_count: int = 0

    def is_feasible(self, features: list[NavFeature]) -> NavFeasibilityReport:
        eligible = [f for f in features if f.feature_type is NavFeatureType.BODY_BLOB]
        if not eligible:
            return NavFeasibilityReport(feasible=False, reason='no_body_blob')
        return NavFeasibilityReport(
            feasible=True, reason='ok', consumed_feature_count=len(eligible)
        )

    def navigate(self, features: list[NavFeature], context: NavContext) -> NavTechniqueResult:
        type(self).run_count += 1
        return NavTechniqueResult(
            technique_name=self.name,
            feature_ids=tuple(f.feature_id for f in features),
            offset_px=(0.5, 0.5),
            covariance_px2=np.eye(2, dtype=np.float64) * 0.25,
            confidence=0.6,
            spurious=False,
            at_edge=False,
            diagnostics=StarFieldDiagnostics(n_inliers=len(features)),
            source_bodies=body_names_from_features(features),
        )


def test_orchestrator_skips_fallback_when_primary_covers_body() -> None:
    """A non-spurious primary suppresses the fallback technique on the same body.

    Operators expect the fallback to run only when the primary fails;
    the prior behavior ran every feasible technique and dropped the
    fallback in the ensemble post-hoc, wasting its compute.  This
    regression test verifies the primary-then-fallback scheduling
    actually skips the fallback's ``navigate`` call.
    """
    _FakeBodyPrimary.run_count = 0
    _FakeBodyPrimary.spurious_override = False
    _FakeBodyFallback.run_count = 0
    obs = _FakeObs()
    model = _FakeBodyModel(obs, body_name='TestMoon')
    orch = NavOrchestrator([model], only_techniques=['_FakeBodyPrimary', '_FakeBodyFallback'])
    result = orch.navigate(obs)  # type: ignore[arg-type]
    assert result.status == 'success'
    assert _FakeBodyPrimary.run_count == 1
    # Fallback is NOT called because the primary covered TestMoon.
    assert _FakeBodyFallback.run_count == 0
    technique_names = {t.technique_name for t in result.per_technique}
    assert '_FakeBodyPrimary' in technique_names
    assert '_FakeBodyFallback' not in technique_names


def test_orchestrator_runs_fallback_when_primary_is_spurious() -> None:
    """A spurious primary does not cover the body — the fallback runs."""
    _FakeBodyPrimary.run_count = 0
    _FakeBodyPrimary.spurious_override = True
    _FakeBodyFallback.run_count = 0
    obs = _FakeObs()
    model = _FakeBodyModel(obs, body_name='TestMoon')
    orch = NavOrchestrator([model], only_techniques=['_FakeBodyPrimary', '_FakeBodyFallback'])
    result = orch.navigate(obs)  # type: ignore[arg-type]
    # The orchestrator returns whatever status the ensemble derives —
    # the contract under test is that the fallback DID run.
    del result
    assert _FakeBodyPrimary.run_count == 1
    assert _FakeBodyFallback.run_count == 1
    _FakeBodyPrimary.spurious_override = False  # reset for any later test


# --- Calibrated-IF NaN missing-data sentinel regression tests (CODE-ORCH-003) ---


def _nan_marker_calibrated_inst_config() -> CameraBlock:
    """Return a calibrated_if camera block whose missing-data marker is NaN."""
    camera = calibrated_camera()
    return replace(camera, noise=replace(camera.noise, marker_value='NaN'))


def test_orchestrator_calibrated_if_nan_pixels_do_not_raise() -> None:
    """A calibrated-IF image with NaN missing-data markers navigates without raising.

    When a ``calibrated_if`` block's missing-data marker is NaN, the
    orchestrator must sanitize those NaN before the finite-only
    derivative path runs; otherwise ``_smooth_and_compute_gradients``
    raises a ValueError that would propagate out of ``navigate`` and
    violate the never-raise contract.
    """
    image = np.full((64, 64), 0.5, np.float64)
    image[:6, :] = np.nan  # ~9.4% NaN (missing) — below mostly_missing threshold
    obs = _FakeObs(image=image, inst_config=_nan_marker_calibrated_inst_config())
    model = _FakeStarModel(obs, feature_count=3)
    orch = NavOrchestrator([model], only_techniques=['_FakeStarTechnique'])
    result = orch.navigate(obs)  # type: ignore[arg-type]
    # The pipeline ran end-to-end and produced a successful offset.
    assert result.status == 'success'
    assert result.offset_px == (1.5, 2.5)


def test_orchestrator_calibrated_if_missing_frac_reflects_nan() -> None:
    """The classifier verdict's missing_frac reflects the NaN fraction.

    The orchestrator threads the true missing fraction (computed from the
    NaN mask before sanitization) into the classifier rather than relying
    on ``sensor == marker`` (which can never match NaN).
    """
    image = np.full((64, 64), 0.5, np.float64)
    image[:6, :] = np.nan  # ~9.4% NaN
    obs = _FakeObs(image=image, inst_config=_nan_marker_calibrated_inst_config())
    model = _FakeStarModel(obs, feature_count=3)
    orch = NavOrchestrator([model], only_techniques=['_FakeStarTechnique'])
    prep = orch.prepare(obs)  # type: ignore[arg-type]
    assert prep.image_classifier.missing_frac == pytest.approx(6.0 / 64.0)


def test_orchestrator_context_reads_lost_lines_as_no_data() -> None:
    """Lost lines count toward neither noise sigma nor the cosmic-ray and edge images.

    Two of every eight lines of a 100 DN frame with unit noise are lost and read 0.0,
    with one read line between them.  Read as data, the lost lines would pull both noise
    sigmas down to 0.77, since a second difference that touches one holds fewer noisy
    pixels; make the read line between lost lines a row of cosmic rays; and put 784 edge
    pixels along the boundaries in the area checked.  Read as no data, the noise alone
    makes at most a stray edge pixel.  The rows and columns near the frame's border are
    left out of the edge check, where the Sobel pass's zero padding makes an edge.
    """
    rng = np.random.default_rng(seed=1251)
    image = rng.standard_normal(size=(64, 64)) + 100.0
    lost = np.isin(np.arange(64) % 8, (0, 2))
    image[lost, :] = 0.0
    obs = _FakeObs(image=image)
    orch = NavOrchestrator([_FakeStarModel(obs, feature_count=3)])
    prep = orch.prepare(obs)  # type: ignore[arg-type]
    assert prep.context.image_noise_sigma == pytest.approx(1.0, abs=0.2)
    assert prep.image_classifier.noise_sigma == pytest.approx(1.0, abs=0.2)
    assert not prep.context.cosmic_ray_mask_ext.any()
    edge_dt = prep.context.image_edge_dt_ext
    assert edge_dt is not None
    assert int((edge_dt[4:60, 4:60] == 0.0).sum()) < 10


def test_orchestrator_source_filter_reads_lost_lines_as_no_data() -> None:
    """The source-image filter leaves the read pixels beside lost lines as it finds them.

    A difference of Gaussians takes a flat 100 DN frame to 0 everywhere.  Read as the 0.0
    they were filled with, two lost lines across the middle would carry a dip into the
    read lines for several lines on either side.
    """
    image = np.full((64, 64), 100.0)
    image[31:33, :] = 0.0
    dog = BandpassFilter(kind='BANDPASS_DOG', enabled=True, lo_sigma_px=4.0, hi_sigma_px=1.0)
    obs = _FakeObs(image=image, inst_config=raw_camera(source_image_filter=dog))
    orch = NavOrchestrator([_FakeStarModel(obs, feature_count=3)])
    prep = orch.prepare(obs)  # type: ignore[arg-type]
    read_lines = [v for v in range(16, 48) if v not in (31, 32)]
    np.testing.assert_allclose(prep.context.image_ext[read_lines, 16:48], 0.0, atol=1e-9)


def test_orchestrator_calibrated_if_mostly_nan_short_circuits() -> None:
    """A calibrated-IF image dominated by NaN markers short-circuits as missing.

    With the NaN fraction above ``max_missing_frac_clean`` the classifier
    returns ``mostly_missing_data`` and the orchestrator fails before any
    technique runs — proving the NaN-aware missing detection actually
    drives the hard-failure short-circuit for calibrated images.
    """
    image = np.full((64, 64), 0.5, np.float64)
    image[:, :48] = np.nan  # 75% NaN on every line, above the 0.30 clean threshold
    obs = _FakeObs(image=image, inst_config=_nan_marker_calibrated_inst_config())
    model = _FakeStarModel(obs, feature_count=3)
    orch = NavOrchestrator([model], only_techniques=['_FakeStarTechnique'])
    result = orch.navigate(obs)  # type: ignore[arg-type]
    assert result.status == 'failed'
    assert result.status_reason == NavStatusReason.MISSING_DATA_DOMINANT
    assert result.per_technique == []


def test_orchestrator_stamps_pass2_prior_source_techniques(fake_obs: _FakeObs) -> None:
    """Pass-2 results carry the technique names whose consensus seeded the prior."""
    obs = fake_obs
    model = _FakeStarModel(obs, feature_count=3)
    orch = NavOrchestrator(
        [model],
        only_techniques=['_FakeStarTechnique', '_PassTwoTechnique'],
    )
    result = orch.navigate(obs)  # type: ignore[arg-type]
    assert result.status == 'success'
    by_name = {r.technique_name: r for r in result.per_technique}
    assert by_name['_PassTwoTechnique'].prior_source_techniques == frozenset({'_FakeStarTechnique'})
    # Pass-1 results are never stamped.
    assert by_name['_FakeStarTechnique'].prior_source_techniques == frozenset()


# --- Status-reason INFO emission at every failed-nav site (#180) ---
#
# pdslogger writes through its own stream handler, so the emitted lines
# are captured with ``capsys`` (never ``caplog``).  Each test provokes
# one NavResult.failed site and asserts the operator-readable
# STATUS_REASON_INFO_TEMPLATE lines actually reached the log.


def test_blank_image_failure_emits_status_reason_info(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The hard-failure short-circuit (blank frame) emits the templated INFO lines."""
    obs = _FakeObs(image=np.zeros((64, 64), np.float64))
    model = _FakeStarModel(obs, feature_count=3)
    orch = NavOrchestrator([model])
    result = orch.navigate(obs)  # type: ignore[arg-type]
    captured = capsys.readouterr()
    assert result.status_reason == NavStatusReason.NO_SIGNAL_IN_IMAGE
    assert 'Final: status=failed' in captured.out
    assert 'Image classifier: blank / dark frame' in captured.out


def test_overexposed_image_failure_emits_status_reason_info(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The hard-failure short-circuit (overexposed frame) emits the templated INFO lines."""
    obs = _FakeObs(image=np.full((64, 64), 4095.0, np.float64))
    model = _FakeStarModel(obs, feature_count=3)
    orch = NavOrchestrator(
        [model],
        image_quality_thresholds=raw_thresholds(saturation_threshold_dn=4095.0),
    )
    result = orch.navigate(obs)  # type: ignore[arg-type]
    captured = capsys.readouterr()
    assert result.status_reason == NavStatusReason.IMAGE_OVEREXPOSED
    assert 'Final: status=failed' in captured.out
    assert 'Image classifier: most pixels at full-well DN' in captured.out


def test_mostly_missing_failure_emits_status_reason_info(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The hard-failure short-circuit (missing-data frame) emits the templated INFO lines."""
    image = np.full((64, 64), 0.5, np.float64)
    image[:, :48] = np.nan  # 75% NaN on every line, above the 0.30 clean threshold
    obs = _FakeObs(image=image, inst_config=_nan_marker_calibrated_inst_config())
    model = _FakeStarModel(obs, feature_count=3)
    orch = NavOrchestrator([model], only_techniques=['_FakeStarTechnique'])
    result = orch.navigate(obs)  # type: ignore[arg-type]
    captured = capsys.readouterr()
    assert result.status_reason == NavStatusReason.MISSING_DATA_DOMINANT
    assert 'Final: status=failed' in captured.out
    assert 'Image classifier: missing-data marker dominates' in captured.out


def test_no_features_extracted_emits_status_reason_info(
    fake_obs: _FakeObs, capsys: pytest.CaptureFixture[str]
) -> None:
    """The no-features gate failure emits the templated INFO lines."""
    obs = fake_obs
    model = _FakeStarModel(obs, feature_count=0)
    orch = NavOrchestrator([model])
    result = orch.navigate(obs)  # type: ignore[arg-type]
    captured = capsys.readouterr()
    assert result.status_reason == NavStatusReason.NO_FEATURES_EXTRACTED
    assert 'Final: status=failed' in captured.out
    assert 'No extractor produced a feature' in captured.out


def test_all_features_gated_emits_status_reason_info(
    fake_obs: _FakeObs, capsys: pytest.CaptureFixture[str]
) -> None:
    """The all-features-gated failure emits the templated INFO lines."""
    obs = fake_obs

    class _LowReliabilityStarModel(_FakeStarModel):
        _abstract = True

        def to_features(self, context: NavContext) -> list[NavFeature]:
            return [replace(f, reliability=0.01) for f in super().to_features(context)]

    model = _LowReliabilityStarModel(obs, feature_count=3)
    orch = NavOrchestrator([model])
    result = orch.navigate(obs)  # type: ignore[arg-type]
    captured = capsys.readouterr()
    assert result.status_reason == NavStatusReason.ALL_FEATURES_GATED
    assert 'Final: status=failed' in captured.out
    assert 'Every feature dropped by the reliability gate' in captured.out


def test_no_feasible_techniques_emits_status_reason_info(
    fake_obs: _FakeObs, capsys: pytest.CaptureFixture[str]
) -> None:
    """The no-feasible-techniques failure emits the templated INFO lines."""
    obs = fake_obs
    model = _FakeStarModel(obs, feature_count=3)
    orch = NavOrchestrator(
        [model],
        only_techniques=[
            '!_FakeStarTechnique',
            '!_InfeasibleTechnique',
            '!Star*',
        ],
    )
    result = orch.navigate(obs)  # type: ignore[arg-type]
    captured = capsys.readouterr()
    assert result.status_reason == NavStatusReason.NO_FEASIBLE_TECHNIQUES
    assert 'Final: status=failed' in captured.out
    assert "No technique's is_feasible returned True" in captured.out


def test_all_techniques_spurious_emits_status_reason_info(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An ensemble failure (every result spurious) emits the templated INFO lines.

    The failed NavResult is constructed inside ``ensemble``; the
    orchestrator caller is responsible for emitting the templated
    reason lines when it returns that result.
    """
    _FakeBodyPrimary.run_count = 0
    _FakeBodyPrimary.spurious_override = True
    try:
        obs = _FakeObs()
        model = _FakeBodyModel(obs, body_name='TestMoon')
        orch = NavOrchestrator([model], only_techniques=['_FakeBodyPrimary'])
        result = orch.navigate(obs)  # type: ignore[arg-type]
    finally:
        _FakeBodyPrimary.spurious_override = False
    captured = capsys.readouterr()
    assert result.status_reason == NavStatusReason.ALL_TECHNIQUES_SPURIOUS
    assert 'Final: status=failed' in captured.out
    assert 'Every technique returned spurious=True' in captured.out


def test_infeasible_technique_rejection_logged_at_debug(
    fake_obs: _FakeObs, capsys: pytest.CaptureFixture[str]
) -> None:
    """An infeasible technique's rejection reason lands in the DEBUG log."""
    # The orchestration section is opened at the orchestrator's configured
    # level, so a test asserting DEBUG output has to ask for DEBUG.
    set_log_levels(LogLevels(image='DEBUG'))
    obs = fake_obs
    model = _FakeStarModel(obs, feature_count=3)
    orch = NavOrchestrator([model], only_techniques=['_InfeasibleTechnique'])
    result = orch.navigate(obs)  # type: ignore[arg-type]
    captured = capsys.readouterr()
    assert result.status_reason == NavStatusReason.NO_FEASIBLE_TECHNIQUES
    assert 'Technique _InfeasibleTechnique infeasible: needs at least 999 stars' in captured.out


def test_feasible_technique_report_logged_at_debug(
    fake_obs: _FakeObs, capsys: pytest.CaptureFixture[str]
) -> None:
    """A feasible technique's consumed-feature report lands in the DEBUG log."""
    # The orchestration section is opened at the orchestrator's configured
    # level, so a test asserting DEBUG output has to ask for DEBUG.
    set_log_levels(LogLevels(image='DEBUG'))
    obs = fake_obs
    model = _FakeStarModel(obs, feature_count=3)
    orch = NavOrchestrator([model], only_techniques=['_FakeStarTechnique'])
    result = orch.navigate(obs)  # type: ignore[arg-type]
    captured = capsys.readouterr()
    assert result.status == 'success'
    assert 'Technique _FakeStarTechnique feasible: would consume 3 feature(s)' in captured.out


def test_orchestrator_records_no_pointing_without_a_spice_camera_frame(
    fake_obs: _FakeObs,
) -> None:
    """An observation with no known SPICE camera frame records no pointing."""
    obs = fake_obs
    model = _FakeStarModel(obs, feature_count=3)
    orch = NavOrchestrator([model], only_techniques=['_FakeStarTechnique'])
    result = orch.navigate(obs)  # type: ignore[arg-type]
    assert result.pointing is None


def test_orchestrator_stamps_pointing_on_a_successful_result(
    fake_obs: _FakeObs, monkeypatch: pytest.MonkeyPatch, sentinel_pointing: PointingSolution
) -> None:
    """A computed pointing solution is carried on the returned NavResult.

    The SPICE lookups behind the real computation need furnished kernels, so
    the wiring is exercised with a stand-in solution.
    """
    pointing = sentinel_pointing
    monkeypatch.setattr(
        'spindoctor.nav_orchestrator.orchestrator.compute_pointing',
        lambda obs, *, offset_px, rotation_fitted: pointing,
    )
    obs = fake_obs
    model = _FakeStarModel(obs, feature_count=3)
    orch = NavOrchestrator([model], only_techniques=['_FakeStarTechnique'])
    result = orch.navigate(obs)  # type: ignore[arg-type]
    assert result.status == 'success'
    assert result.pointing is pointing


def test_orchestrator_stamps_pointing_on_a_short_circuited_failure(
    monkeypatch: pytest.MonkeyPatch, sentinel_pointing: PointingSolution
) -> None:
    """A hard-failure image still records its uncorrected attitude and times."""
    pointing = sentinel_pointing
    monkeypatch.setattr(
        'spindoctor.nav_orchestrator.orchestrator.compute_pointing',
        lambda obs, *, offset_px, rotation_fitted: pointing,
    )
    obs = _FakeObs(image=np.zeros((64, 64), np.float64))
    model = _FakeStarModel(obs, feature_count=3)
    orch = NavOrchestrator([model])
    result = orch.navigate(obs)  # type: ignore[arg-type]
    assert result.status == 'failed'
    assert result.pointing is pointing


def test_orchestrator_passes_the_fitted_rotation_flag_through(
    fake_obs: _FakeObs, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The fitted-rotation flag reflects whether the result carries a rotation."""
    seen: dict[str, Any] = {}

    def _record(obs: Any, *, offset_px: Any, rotation_fitted: bool) -> None:
        seen['offset_px'] = offset_px
        seen['rotation_fitted'] = rotation_fitted
        return None

    monkeypatch.setattr('spindoctor.nav_orchestrator.orchestrator.compute_pointing', _record)
    obs = fake_obs
    model = _FakeStarModel(obs, feature_count=3)
    orch = NavOrchestrator([model], only_techniques=['_FakeStarTechnique'])
    result = orch.navigate(obs)  # type: ignore[arg-type]
    assert seen['offset_px'] == result.offset_px
    assert seen['rotation_fitted'] is False


def test_orchestrator_reports_a_fitted_rotation_to_the_pointing(
    fake_obs: _FakeObs, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A result carrying a fitted rotation is reported as one.

    The rotation turns about a per-technique pivot that no result records, so
    an attitude cannot express it and none is claimed.  Reporting such a result
    as unrotated would publish a C-matrix computed from the translation alone,
    with the rotation silently dropped -- and the metadata is a product in its
    own right, whatever the kernel writer later does with it.
    """
    seen: dict[str, Any] = {}

    def _record(obs: Any, *, offset_px: Any, rotation_fitted: bool) -> None:
        seen['rotation_fitted'] = rotation_fitted
        return None

    monkeypatch.setattr('spindoctor.nav_orchestrator.orchestrator.compute_pointing', _record)
    obs = fake_obs
    model = _FakeStarModel(obs, feature_count=3)
    orch = NavOrchestrator([model], only_techniques=['_FakeStarTechnique'])
    result = orch.navigate(obs)  # type: ignore[arg-type]
    seen.clear()
    orch.with_pointing(replace(result, rotation_rad=0.0035), obs)  # type: ignore[arg-type]
    assert seen['rotation_fitted'] is True


def test_orchestrator_reports_but_survives_a_failed_pointing_computation(
    fake_obs: _FakeObs, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A pointing computation that raises is logged and leaves the result usable."""

    def _boom(obs: Any, *, offset_px: Any, rotation_fitted: bool) -> None:
        raise NavPointingError('cmatrix is not a proper rotation')

    monkeypatch.setattr('spindoctor.nav_orchestrator.orchestrator.compute_pointing', _boom)
    obs = fake_obs
    model = _FakeStarModel(obs, feature_count=3)
    orch = NavOrchestrator([model], only_techniques=['_FakeStarTechnique'])
    result = orch.navigate(obs)  # type: ignore[arg-type]
    assert result.status == 'success'
    assert result.pointing is None
    assert 'Could not compute the corrected pointing' in capsys.readouterr().out


def test_orchestrator_reports_a_failed_pointing_to_the_run_log(
    fake_obs: _FakeObs, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A failed pointing computation reaches the run log, not only the image log.

    A batch operator watching the run log must not have to open every
    per-image log to learn that pointing stopped being recorded.
    """

    def _boom(obs: Any, *, offset_px: Any, rotation_fitted: bool) -> None:
        raise NavPointingError('the furnished kernels cannot supply the rotation')

    monkeypatch.setattr('spindoctor.nav_orchestrator.orchestrator.compute_pointing', _boom)
    obs = fake_obs
    model = _FakeStarModel(obs, feature_count=3)
    orch = NavOrchestrator([model], only_techniques=['_FakeStarTechnique'])
    orch.navigate(obs)  # type: ignore[arg-type]
    assert 'Corrected pointing not recorded' in capsys.readouterr().out


def test_orchestrator_does_not_swallow_a_defect_in_the_pointing_computation(
    fake_obs: _FakeObs, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A programming error in the computation is not caught.

    Catching everything would let one typo silently drop pointing from an
    entire batch while every image still reported success.
    """

    def _typo(obs: Any, *, offset_px: Any, rotation_fitted: bool) -> None:
        raise AttributeError("'NoneType' object has no attribute 'vals'")

    monkeypatch.setattr('spindoctor.nav_orchestrator.orchestrator.compute_pointing', _typo)
    obs = fake_obs
    model = _FakeStarModel(obs, feature_count=3)
    orch = NavOrchestrator([model], only_techniques=['_FakeStarTechnique'])
    with pytest.raises(AttributeError, match='has no attribute'):
        orch.navigate(obs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    'defect',
    [ValueError, RuntimeError, LookupError, OSError],
    ids=['value_error', 'runtime_error', 'lookup_error', 'os_error'],
)
def test_orchestrator_does_not_swallow_an_ordinary_exception_from_the_pointing_computation(
    fake_obs: _FakeObs, monkeypatch: pytest.MonkeyPatch, defect: type[Exception]
) -> None:
    """Only the computation's own typed failure is absorbed.

    A defect inside the computation raises an ordinary exception type, and
    the types SPICE failures arrive as are the same ones ordinary defects
    raise.  Absorbing that family would make the two indistinguishable and
    drop pointing from a whole batch while every image reported success, so
    the computation reports what it expects as a ``NavPointingError`` and
    everything else propagates.
    """

    def _defective(obs: Any, *, offset_px: Any, rotation_fitted: bool) -> None:
        raise defect('index 3 is out of bounds for axis 0 with size 3')

    monkeypatch.setattr('spindoctor.nav_orchestrator.orchestrator.compute_pointing', _defective)
    obs = fake_obs
    model = _FakeStarModel(obs, feature_count=3)
    orch = NavOrchestrator([model], only_techniques=['_FakeStarTechnique'])
    with pytest.raises(defect, match='out of bounds'):
        orch.navigate(obs)  # type: ignore[arg-type]


def test_orchestrator_warns_when_a_registered_instrument_has_no_frame_mapping(
    fake_obs: _FakeObs, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """An instrument that navigates but maps to no SPICE frame is reported.

    A fifth instrument added without its frame mapping would otherwise
    produce no corrected attitude for any of its images, with nothing above
    debug to say so.
    """
    monkeypatch.setattr(
        'spindoctor.nav_orchestrator.orchestrator.obs_class_to_inst_name', lambda cls: 'newinst'
    )
    monkeypatch.setattr(
        'spindoctor.nav_orchestrator.orchestrator.compute_pointing',
        lambda obs, *, offset_px, rotation_fitted: None,
    )
    obs = fake_obs
    model = _FakeStarModel(obs, feature_count=3)
    orch = NavOrchestrator([model], only_techniques=['_FakeStarTechnique'])
    result = orch.navigate(obs)  # type: ignore[arg-type]
    assert result.pointing is None
    assert 'No SPICE camera frame is mapped for instrument newinst' in capsys.readouterr().out


def test_orchestrator_does_not_warn_for_a_simulated_image(
    fake_obs: _FakeObs, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A simulated image records no attitude without raising a warning."""
    monkeypatch.setattr(
        'spindoctor.nav_orchestrator.orchestrator.obs_class_to_inst_name', lambda cls: 'sim'
    )
    monkeypatch.setattr(
        'spindoctor.nav_orchestrator.orchestrator.compute_pointing',
        lambda obs, *, offset_px, rotation_fitted: None,
    )
    obs = fake_obs
    model = _FakeStarModel(obs, feature_count=3)
    orch = NavOrchestrator([model], only_techniques=['_FakeStarTechnique'])
    orch.navigate(obs)  # type: ignore[arg-type]
    out = capsys.readouterr().out
    # The positive control proves the log actually reached stdout, so the
    # negative assertion cannot pass vacuously on an empty capture.
    assert 'ORCHESTRATION' in out
    assert 'No SPICE camera frame is mapped' not in out


def _pass1_result(name: str, rotation_variance: float) -> NavTechniqueResult:
    """Return a pass-1 result with the given angle variance."""
    return NavTechniqueResult(
        technique_name=name,
        feature_ids=(),
        offset_px=(1.0, 1.0),
        covariance_px2=np.diag([0.1, 0.1, rotation_variance]),
        confidence=0.9,
        spurious=False,
        at_edge=False,
        diagnostics=StarFieldDiagnostics(),
        rotation_rad=0.02,
    )


def test_agreed_rotation_is_the_solvers_weighted_angle() -> None:
    """The solvers' angles combine by inverse variance into the agreed one."""
    solvers = [
        replace(_pass1_result('_SolverA', 1.0e-6), rotation_rad=0.02),
        replace(_pass1_result('_SolverB', 2.0e-6), rotation_rad=0.05),
    ]
    agreed = _agreed_rotation(solvers, 5.0)
    assert agreed is not None
    assert agreed[0] == pytest.approx(0.03)


def test_agreed_rotation_variance_is_the_square_of_the_weighted_sigma() -> None:
    """The variance bound averages the solvers' sigmas with their weights, then squares.

    The weights are 1e6 and 0.5e6, so the sigmas 1e-3 and sqrt(2) * 1e-3 average to
    (2 + sqrt(2)) / 3 * 1e-3.
    """
    solvers = [
        replace(_pass1_result('_SolverA', 1.0e-6), rotation_rad=0.02),
        replace(_pass1_result('_SolverB', 2.0e-6), rotation_rad=0.05),
    ]
    agreed = _agreed_rotation(solvers, 5.0)
    assert agreed is not None
    assert agreed[1] == pytest.approx(((2.0 + np.sqrt(2.0)) / 3.0 * 1.0e-3) ** 2)


def test_agreed_rotation_sets_an_at_edge_solver_aside() -> None:
    """An at-edge solver's angle is left out while an interior result exists."""
    solvers = [
        replace(_pass1_result('_Interior', 1.0e-6), rotation_rad=0.01),
        replace(_pass1_result('_AtEdge', 1.0e-6), rotation_rad=0.04, at_edge=True),
    ]
    agreed = _agreed_rotation(solvers, 5.0)
    assert agreed == pytest.approx((0.01, 1.0e-6))


def test_agreed_rotation_needs_an_uncertainty_inside_the_limit() -> None:
    """An angle known only with the unobservable sentinel is not agreed."""
    unobservable = replace(
        _pass1_result('_Unobservable', ROTATION_UNOBSERVABLE_VARIANCE), rotation_rad=0.0
    )
    assert _agreed_rotation([unobservable], 5.0) is None


def _navigate_fixed(
    results: list[NavTechniqueResult], *, extra_techniques: tuple[str, ...] = ()
) -> NavResult:
    """Navigate a rolled fake frame with one pass-1 technique per fixed result.

    For each result, a technique of its ``technique_name`` is registered for the call
    and reports it.  The frame fits a roll, and its boresight is pixel
    ``(9.5, 9.5)`` of the extended frame, pixel centric.
    """

    def _fixed(result: NavTechniqueResult) -> type[NavTechnique]:
        """Return a registered technique that always reports ``result``."""

        def is_feasible(self: NavTechnique, features: list[NavFeature]) -> NavFeasibilityReport:
            return NavFeasibilityReport(feasible=True, reason='ok', consumed_feature_count=1)

        def navigate(
            self: NavTechnique, features: list[NavFeature], context: NavContext
        ) -> NavTechniqueResult:
            return result

        return type(
            result.technique_name,
            (NavTechnique,),
            {
                'name': result.technique_name,
                'Tuning': object,
                'accepts_feature_types': frozenset({NavFeatureType.STAR}),
                'is_feasible': is_feasible,
                'navigate': navigate,
            },
        )

    obs = _FakeObs(inst_config=raw_camera(fit_camera_rotation=True))
    obs.boresight_vu = (10.0, 10.0)  # type: ignore[attr-defined]
    techniques = [_fixed(r) for r in results]
    try:
        orch = NavOrchestrator(
            [_FakeStarModel(obs, feature_count=3)],
            only_techniques=[r.technique_name for r in results] + list(extra_techniques),
        )
        return orch.navigate(obs)  # type: ignore[arg-type]
    finally:
        for technique in techniques:
            NavTechnique._registry.remove(technique)


def _turn(theta: float) -> NDArrayFloatType:
    """Return the ``(v, u)`` rotation matrix for ``theta``."""
    return np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])


def _roll_solver(theta: float) -> NavTechniqueResult:
    """Return a solver's result: offset ``(1, 1)`` about the boresight, angle ``theta``."""
    return replace(_pass1_result('_RollSolver', 1.0e-6), feature_ids=('a',), rotation_rad=theta)


def _roll_abstainer(
    shift_vu: tuple[float, float], pivot_vu: tuple[float, float]
) -> NavTechniqueResult:
    """Return an abstainer's result: ``shift_vu`` measured at ``pivot_vu``."""
    return replace(
        _pass1_result('_RollAbstainer', ROTATION_UNOBSERVABLE_VARIANCE),
        feature_ids=('b',),
        offset_px=shift_vu,
        rotation_rad=0.0,
        abstained_pivot_vu=pivot_vu,
    )


def test_orchestrator_converts_an_abstained_shift_with_the_agreed_roll() -> None:
    """A shift measured at its own feature is restated about the boresight with the roll."""
    theta = 0.02
    result = _navigate_fixed([_roll_solver(theta), _roll_abstainer((1.0, 1.0), (59.5, 9.5))])
    lever = np.array([50.0, 0.0])
    turn = _turn(theta)
    expected = turn.T @ (np.array([1.0, 1.0]) - (turn - np.eye(2)) @ lever)
    abstained = next(r for r in result.per_technique if r.technique_name == '_RollAbstainer')
    assert abstained.offset_px == pytest.approx(tuple(expected))


def test_orchestrator_pass1_agrees_once_the_abstained_shift_is_converted() -> None:
    """Pass 1 compares an abstainer's shift with the solvers' only after converting it.

    The abstainer measured its shift at a feature 500 px from the boresight.  Under a
    0.02 rad roll that shift differs from the solver's offset by about 10 px, so
    compared unconverted the two conflict.  Converted with the solver's angle, it is
    the same offset.
    """
    theta = 0.02
    lever = np.array([500.0, 0.0])
    shift = _turn(theta) @ (lever + np.array([1.0, 1.0])) - lever
    result = _navigate_fixed(
        [_roll_solver(theta), _roll_abstainer((float(shift[0]), float(shift[1])), (509.5, 9.5))]
    )
    assert result.status == 'success'
    abstained = next(r for r in result.per_technique if r.technique_name == '_RollAbstainer')
    assert abstained.offset_px == pytest.approx((1.0, 1.0))


def test_orchestrator_keeps_an_abstained_shift_without_a_solver_roll() -> None:
    """With no solver to agree on a roll, an abstainer's shift is used as it stands."""
    result = _navigate_fixed([_roll_abstainer((3.0, 11.0), (509.5, 9.5))])
    abstained = next(r for r in result.per_technique if r.technique_name == '_RollAbstainer')
    assert abstained.offset_px == (3.0, 11.0)


def test_orchestrator_pass2_receives_the_agreed_roll() -> None:
    """Pass-2 techniques observe the roll pass 1 agreed on as ``prior_rotation_rad``."""
    _PassTwoTechnique.captured_rotation = None
    _navigate_fixed([_roll_solver(0.02)], extra_techniques=('_PassTwoTechnique',))
    assert _PassTwoTechnique.captured_rotation == pytest.approx(0.02)


# --- Windowed frames (#1431) ---


def _windowed_image(*, window_fill: float = 0.0) -> np.ndarray:
    """Return a 64 x 64 frame whose columns 20 to 43 hold data and the rest the marker.

    Parameters:
        window_fill: The fraction of the window's columns, counted from its first, that
            hold the marker on every row, so the window loses that fraction of its pixels.
    """
    image = np.zeros((64, 64), np.float64)
    image[:, 20:44] = 100.0
    if window_fill:
        image[:, 20 : 20 + round(24 * window_fill)] = 0.0
    return image


def test_orchestrator_the_border_outside_a_window_does_not_decline_the_frame() -> None:
    """A frame whose window is clean is not declined, though most of its array is marker."""
    obs = _FakeObs(image=_windowed_image(), window=(0, 20, 64, 24))
    model = _FakeStarModel(obs, feature_count=3)
    orch = NavOrchestrator([model], only_techniques=['_FakeStarTechnique'])
    result = orch.navigate(obs)  # type: ignore[arg-type]
    assert result.status == 'success'


def test_orchestrator_a_window_that_is_mostly_missing_still_declines_the_frame() -> None:
    """A window whose own pixels are over the limit missing declines the frame."""
    obs = _FakeObs(image=_windowed_image(window_fill=0.5), window=(0, 20, 64, 24))
    model = _FakeStarModel(obs, feature_count=3)
    orch = NavOrchestrator([model], only_techniques=['_FakeStarTechnique'])
    result = orch.navigate(obs)  # type: ignore[arg-type]
    assert result.status_reason == NavStatusReason.MISSING_DATA_DOMINANT


def test_orchestrator_missing_frac_counts_only_the_window() -> None:
    """The classifier's missing share is the window's own: here a quarter of its pixels."""
    obs = _FakeObs(image=_windowed_image(window_fill=0.25), window=(0, 20, 64, 24))
    model = _FakeStarModel(obs, feature_count=3)
    orch = NavOrchestrator([model], only_techniques=['_FakeStarTechnique'])
    prep = orch.prepare(obs)  # type: ignore[arg-type]
    assert prep.image_classifier.missing_frac == pytest.approx(0.25)


def test_orchestrator_context_marks_the_area_outside_the_window_missing() -> None:
    """A technique reads the area outside the window as missing data."""
    obs = _FakeObs(image=_windowed_image(), window=(0, 20, 64, 24))
    model = _FakeStarModel(obs, feature_count=3)
    orch = NavOrchestrator([model], only_techniques=['_FakeStarTechnique'])
    prep = orch.prepare(obs)  # type: ignore[arg-type]
    expected = np.ones((64, 64), bool)
    expected[:, 20:44] = False
    assert np.array_equal(prep.context.missing_data_mask_ext, expected)


def test_orchestrator_zeroes_a_border_that_is_not_marker_valued() -> None:
    """The area outside the window reads zero in the working image, whatever the product wrote."""
    image = _windowed_image()
    image[:, :20] = 55.0
    obs = _FakeObs(image=image, window=(0, 20, 64, 24))
    orch = NavOrchestrator([_FakeStarModel(obs, feature_count=3)])
    prep = orch.prepare(obs)  # type: ignore[arg-type]
    assert not prep.context.image_ext[:, :20].any()


def test_orchestrator_source_filter_reads_the_border_outside_a_window_as_no_data() -> None:
    """A difference of Gaussians takes a flat window to 0 right up to its edge.

    Read as data, a border of 55 DN beside the window's 100 DN would be a step.
    """
    image = _windowed_image()
    image[:, :20] = 55.0
    dog = BandpassFilter(kind='BANDPASS_DOG', enabled=True, lo_sigma_px=4.0, hi_sigma_px=1.0)
    obs = _FakeObs(
        image=image, window=(0, 20, 64, 24), inst_config=raw_camera(source_image_filter=dog)
    )
    orch = NavOrchestrator([_FakeStarModel(obs, feature_count=3)])
    prep = orch.prepare(obs)  # type: ignore[arg-type]
    np.testing.assert_allclose(prep.context.image_ext[:, 20:44], 0.0, atol=1e-9)


def test_orchestrator_context_leaves_a_frame_without_a_window_whole() -> None:
    """A frame with no window has no pixel marked missing for lack of a window."""
    obs = _FakeObs(image=np.full((64, 64), 100.0))
    model = _FakeStarModel(obs, feature_count=3)
    orch = NavOrchestrator([model], only_techniques=['_FakeStarTechnique'])
    prep = orch.prepare(obs)  # type: ignore[arg-type]
    assert not prep.context.missing_data_mask_ext.any()


def test_star_predicted_outside_the_window_is_not_seen_at_any_offset() -> None:
    """A star that no allowed offset brings into the window is left out, not unmatched."""
    obs = _FakeObs(image=_windowed_image(), extfov_margin=(4, 4), window=(0, 20, 64, 24))
    model = _FakeStarModel(obs, feature_count=3)
    orch = NavOrchestrator([model], only_techniques=['_FakeStarTechnique'])
    prep = orch.prepare(obs)  # type: ignore[arg-type]
    context = prep.context
    read_mask = np.asarray(context.sensor_mask_ext, bool) & ~np.asarray(
        context.missing_data_mask_ext, bool
    )
    feature = prep.features[0]
    assert isinstance(feature.geometry, StarGeometry)
    star = replace(feature, geometry=replace(feature.geometry, predicted_vu=(36.0, 10.0)))
    assert not _seen_at_some_offset(star, read_mask, (4, 4))
