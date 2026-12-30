"""``RingAnnulusNav`` -- multi-ring composite NCC translation fit.

Consumes every ``RING_ANNULUS`` feature in the input set, fuses the per-
planet templates into a single composite by Z-buffer paint (closer ring
system's pixels overwrite farther ones), runs the existing pyramid
kpeaks NCC against the composite, and returns one combined translation.
``use_gradient`` defaults to ``'auto'`` so the NCC self-selects raw vs
gradient mode per image -- raw wins on broad-brightness-gradient ring
geometries (low-resolution Saturn rings where the C-ring is uniformly
dim), gradient wins when sharp ringlet edges dominate.

Multi-planet annulus composites improve disambiguation in the same way
as multi-body disc composites: each annulus contributes its own
translational constraint to the joint NCC peak, the geometric alignment
between ring systems removes the "swap planet assignments" ambiguity,
and the SNR of the combined peak grows roughly as ``sqrt(N)`` if
backgrounds are independent.  Multi-planet scenes are rare but real
(the Cassini approach phase imaged Jupiter and Saturn together; New
Horizons imaged Jupiter from Pluto distance), so ``is_feasible`` must
handle ``len(features) > 1``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

import numpy as np

from spindoctor.config import Config
from spindoctor.feature.composition import compose_template_features
from spindoctor.feature.feature import NavFeature
from spindoctor.feature.feature_type import NavFeatureType
from spindoctor.feature.geometry import RingAnnulusGeometry
from spindoctor.nav_technique.confidence import evaluate_sigmoid_combination
from spindoctor.nav_technique.diagnostics import RingAnnulusDiagnostics
from spindoctor.nav_technique.feasibility import NavFeasibilityReport
from spindoctor.nav_technique.nav_technique import (
    NavTechnique,
    add_size_scaled_model_error,
    embed_rotation_unobservable,
    log_confidence_breakdown,
    read_at_offset,
    rotation_unobservable_sigma_rad,
    search_window_for_obs,
)
from spindoctor.nav_technique.ring_edge_geometry import (
    _absorbed_orbit_sensitivity,
    _orbit_inflated_covariance,
)
from spindoctor.nav_technique.technique_result import NavTechniqueResult
from spindoctor.nav_technique.technique_tuning import NCCCovarianceTuning
from spindoctor.support.correlate import navigate_with_pyramid_kpeaks, peak_to_runner_up_ratio
from spindoctor.support.correlate_subpixel import SubpixelRefinement
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType

if TYPE_CHECKING:  # pragma: no cover - typing-only import
    from spindoctor.nav_orchestrator.nav_context import NavContext

__all__ = ['RingAnnulusNav']


# Measured against reference pointing on real Cassini ring frames, the NCC fit lowered
# the median error of this technique's offset from 0.56 to 0.33 px on the narrow-angle
# camera and from 0.56 to 0.42 px on the wide-angle camera.  Under the cross-power
# refinement, 25% (narrow-angle) and 39% (wide-angle) of those answers sat at the edge of
# its half-pixel window in v (#929).
_FINAL_REFINEMENT: SubpixelRefinement = 'ncc_quadratic'
"""Sub-pixel refinement of the correlation's final full-resolution pass.

The final pass refines each candidate with a quadratic fit to the NCC surface; the coarser
pyramid levels keep the cross-power refinement.
"""


def _filter_annulus_features(features: list[NavFeature]) -> list[NavFeature]:
    """Return the subset that carries a ``RING_ANNULUS`` template payload."""
    return [
        f
        for f in features
        if f.feature_type is NavFeatureType.RING_ANNULUS
        and isinstance(f.geometry, RingAnnulusGeometry)
        and f.template_img is not None
        and f.template_mask is not None
    ]


def _annulus_span_px(features: list[NavFeature]) -> float:
    """Return the largest ext-FOV bbox extent across the annulus templates.

    Used as the size term for the covariance silhouette-error model (off by
    default for rings).

    Parameters:
        features: Consumed RING_ANNULUS features.

    Returns:
        The largest ``max(v_extent, u_extent)`` in pixels, or ``0.0`` when
        ``features`` is empty.
    """
    max_extent_px = 0
    for feature in features:
        v_min, u_min, v_max, u_max = feature.geometry.bbox_extfov_vu
        max_extent_px = max(max_extent_px, v_max - v_min, u_max - u_min)
    return float(max_extent_px)


def _annulus_orbit_channel(
    features: list[NavFeature],
) -> tuple[NDArrayFloatType, float]:
    """Aggregate the consumed annuli's radial orbit-uncertainty channel inputs.

    Concatenates the per-feature outward edge normals and derives the
    absorbed-translation sensitivity ``g`` the composite NCC would take on
    from a coherent radial orbit error, plus the effective fully-correlated
    orbit sigma over the consumed annuli.  ``g`` comes from the same
    absorbed-translation solve ``RingEdgeNav`` runs on its fit vertices
    (:func:`~spindoctor.nav_technique.ring_edge_geometry._absorbed_orbit_sensitivity`),
    so both ring techniques price an identical annulus geometry identically:
    a short visible arc absorbs a radial error one-for-one along its normal, a
    closed ring barely absorbs it (a uniform radial error is a dilation) and
    falls through to the caller's isotropic bound.

    Per-feature sigmas are combined as a normal-count-weighted mean (fully
    correlated), matching the emission-side aggregation; the vertices carry no
    fit weight here, so every vertex weighs equally in ``g``.

    Parameters:
        features: The consumed ``RING_ANNULUS`` features.

    Returns:
        ``(sensitivity_g, sigma_orbit_radial_px)``.  ``g`` is ``(2,)`` and the
        sigma ``0.0`` when no consumed annulus declares an orbit uncertainty.
    """
    normals_list: list[NDArrayFloatType] = []
    weighted_sum = 0.0
    weight_total = 0.0
    for feat in features:
        geometry = feat.geometry
        if not isinstance(geometry, RingAnnulusGeometry):
            continue
        normals = np.asarray(geometry.orbit_normals_vu, np.float64)
        sigma = float(geometry.sigma_orbit_radial_px)
        if normals.shape[0] == 0 or sigma <= 0.0:
            continue
        normals_list.append(normals)
        weighted_sum += float(normals.shape[0]) * sigma
        weight_total += float(normals.shape[0])
    if not normals_list or weight_total <= 0.0:
        return np.zeros(2, np.float64), 0.0
    all_normals = np.concatenate(normals_list, axis=0)
    sensitivity_g = _absorbed_orbit_sensitivity(all_normals, np.ones(all_normals.shape[0]))
    return sensitivity_g, weighted_sum / weight_total


class RingAnnulusNav(NavTechnique):
    """Ring-annulus full-template NCC translation fit (multi-planet, Z-buffer paint).

    Class attributes:
        accepts_feature_types: ``frozenset({RING_ANNULUS})``.
        requires_prior: ``False`` -- the technique runs in pass 1.
    """

    name = 'RingAnnulusNav'
    Tuning = NCCCovarianceTuning
    tuning: ClassVar[NCCCovarianceTuning]
    accepts_feature_types = frozenset({NavFeatureType.RING_ANNULUS})
    requires_prior = False
    confidence_attributes = frozenset(
        {
            'at_edge',
            'spurious',
            'ncc_peak',
            'peak_to_runner_up_ratio',
            'used_gradient',
            'annulus_count',
        }
    )

    def __init__(self, *, config: Config | None = None) -> None:
        """Load the configuration, which sets the technique's tuning.

        Its tuning holds the covariance model-error terms only.

        Parameters:
            config: Optional ``Config`` override; ``None`` uses
                ``DEFAULT_CONFIG``.
        """
        super().__init__(config=config)
        self.config.read_config()

    def is_feasible(self, features: list[NavFeature]) -> NavFeasibilityReport:
        """Return whether the input set carries any usable RING_ANNULUS feature.

        Reads only feature metadata -- never any pixels -- so the report is
        cheap to obtain even on large feature sets.  The feature list may
        carry one ``RING_ANNULUS`` per detectable ring system in
        multi-planet scenes; the technique handles ``len(features) > 1``
        by Z-buffer painting all annuli into one combined template.

        Parameters:
            features: Feature list filtered to this technique's accepted
                types.

        Returns:
            ``NavFeasibilityReport`` with ``feasible=True`` iff at least
            one ``RING_ANNULUS`` feature carries a template payload.
        """
        eligible = _filter_annulus_features(features)
        if not eligible:
            return NavFeasibilityReport(
                feasible=False,
                reason='no_ring_annulus_features_with_template',
            )
        return NavFeasibilityReport(
            feasible=True,
            reason='ok',
            consumed_feature_count=len(eligible),
        )

    def navigate(self, features: list[NavFeature], context: NavContext) -> NavTechniqueResult:
        """Compute the joint-translation offset from the input RING_ANNULUS templates.

        Parameters:
            features: Feature list filtered to this technique's accepted
                types.  Features without a template payload are dropped
                before fitting.
            context: Per-image NavContext.  Reads ``image_ext``,
                ``unread_mask_ext``, ``obs.extfov_margin_vu``, and
                ``fit_camera_rotation``.

        Returns:
            A :class:`NavTechniqueResult` with the recovered offset,
            calibrated confidence, and a populated
            :class:`RingAnnulusDiagnostics`.  The covariance shape and
            the rotation fields depend on ``context.fit_camera_rotation``:

            - ``False`` (the default Cassini / NHLORRI posture):
              ``covariance_px2`` is ``(2, 2)`` and ``rotation_rad`` /
              ``sigma_rotation_rad`` are ``None``.
            - ``True``: the translation NCC pyramid carries no rotation
              evidence, so the result reports the rank-deficient
              ``(3, 3)`` form returned by
              :func:`~spindoctor.nav_technique.nav_technique.embed_rotation_unobservable`
              with ``rotation_rad = 0.0`` and ``sigma_rotation_rad``
              equal to the rotation-unobservable sentinel.  Multi-
              planet ring scenes that warrant a 3-D NCC pyramid are
              tracked for Phase 12+; the rank-deficient encoding
              flows through the ensemble combine without contaminating
              other techniques' rotation slots.  ``abstained_pivot_vu`` is the
              centroid of the composite template's pixels that the measured
              offset moves onto read sensor pixels, or ``None`` when none does.
        """
        with self.log_section(f'TECHNIQUE: {self.name}'):
            eligible = _filter_annulus_features(features)
            self.logger.info(
                'Consuming %d RING_ANNULUS features (out of %d offered)',
                len(eligible),
                len(features),
            )
            if not eligible:
                raise ValueError(
                    'No usable RING_ANNULUS templates available for navigation '
                    '(every input feature was missing a template payload).  '
                    'Call is_feasible() before navigate() to gate this case.'
                )
            extfov_shape = context.image_ext.shape
            template_img, template_mask = compose_template_features(eligible, extfov_shape)
            margin_v, margin_u = search_window_for_obs(context)
            up_factor = self.config.navigation.techniques.correlation_fft_upsample_factor
            self.logger.debug(
                'Composite annulus template: %d painted pixels; '
                'search window (v, u) = (%d, %d) px; upsample factor = %d',
                int(template_mask.sum()),
                margin_v,
                margin_u,
                up_factor,
            )
            # Only the pixels that were read take part in the correlation; no value of
            # a lost line, the extended-FOV padding, or an unreliable edge column
            # reaches any pyramid level, refinement, or covariance.
            read_mask = ~np.asarray(context.unread_mask_ext, bool)
            ncc_result = navigate_with_pyramid_kpeaks(
                image=context.image_ext,
                model=template_img,
                mask=template_mask,
                upsample_factor=up_factor,
                max_offset_vu=(margin_v, margin_u),
                data_mask=read_mask,
                use_gradient='auto',
                localization_uncertainty_scale=self.tuning.localization_uncertainty_scale,
                logger=self.logger,
                final_refinement=_FINAL_REFINEMENT,
            )
            dv = float(ncc_result['offset'][0])
            du = float(ncc_result['offset'][1])
            covariance_2x2: NDArrayFloatType = np.asarray(ncc_result['cov'], np.float64)
            if covariance_2x2.shape != (2, 2):
                covariance_2x2 = covariance_2x2[:2, :2]
            # Size-scaled model error plus absolute floor (the localization-
            # spread term was already folded in by the correlator).  The ring
            # annulus size term is disabled by default (bulk error does not
            # track the radial span), leaving the floor to cover the template
            # model error.
            covariance_2x2 = add_size_scaled_model_error(
                covariance_2x2,
                size_px=_annulus_span_px(eligible),
                size_frac=self.tuning.model_error_size_frac,
                floor_px=self.tuning.model_error_floor_px,
            )
            # Radial orbit-uncertainty channel: the NCC covariance describes the
            # statistical lock onto the MODELED annulus, but a catalog-orbit
            # error displaces the whole annulus coherently and the correlation
            # absorbs it into the reported offset.  Widen the covariance by the
            # declared orbit sigma along the translation such a displacement is
            # absorbed into -- the correlation-side analog of the RingEdgeNav
            # channel, so a tight lock on a misplaced annulus is not reported as
            # a tight pointing fix.  On a closed ring the absorbed direction is
            # near zero (a uniform radial error dilates rather than translates)
            # and the bound is reported isotropically, since which way the
            # nonlinear acquisition locks is exactly what cannot be predicted.
            orbit_g, sigma_orbit_px = _annulus_orbit_channel(eligible)
            if sigma_orbit_px > 0.0:
                covariance_2x2 = _orbit_inflated_covariance(covariance_2x2, orbit_g, sigma_orbit_px)
                self.logger.info(
                    'Widening the reported covariance by the declared radial orbit '
                    'uncertainty: sigma %.3f px, absorbed sensitivity (v, u) = '
                    '(%.3f, %.3f) (|g| = %.3f)',
                    sigma_orbit_px,
                    float(orbit_g[0]),
                    float(orbit_g[1]),
                    float(np.linalg.norm(orbit_g)),
                )
            fit_rotation = bool(context.fit_camera_rotation)
            covariance: NDArrayFloatType = (
                embed_rotation_unobservable(covariance_2x2) if fit_rotation else covariance_2x2
            )
            spurious = bool(ncc_result['spurious'])
            at_edge = bool(ncc_result['at_edge'])
            quality = float(ncc_result['quality'])
            used_gradient = bool(ncc_result.get('used_gradient', False))
            top_k_peaks = ncc_result.get('top_k_peaks', [])
            diagnostics = RingAnnulusDiagnostics(
                ncc_peak=quality,
                peak_to_runner_up_ratio=peak_to_runner_up_ratio(top_k_peaks),
                annulus_count=len(eligible),
                used_gradient=used_gradient,
                sigma_orbit_radial_px=sigma_orbit_px,
            )
            assert self.confidence_spec is not None  # set as class attribute
            confidence, breakdown = evaluate_sigmoid_combination(
                self.confidence_spec,
                _AnnulusConfidenceContext(
                    at_edge=at_edge, spurious=spurious, diagnostics=diagnostics
                ),
                technique_name=self.name,
                return_breakdown=True,
            )
            log_confidence_breakdown(self.logger, breakdown)
            self.logger.info(
                'Converged at offset (%.4f, %.4f) px, quality %.3f, '
                'mode=%s, annuli=%d, confidence %.4f',
                dv,
                du,
                quality,
                'gradient' if used_gradient else 'raw',
                len(eligible),
                float(confidence),
            )
            if spurious or at_edge:
                self.logger.info('Diagnostic flags: spurious=%s, at_edge=%s', spurious, at_edge)
            return NavTechniqueResult(
                technique_name=self.name,
                feature_ids=tuple(f.feature_id for f in eligible),
                offset_px=(dv, du),
                covariance_px2=covariance,
                confidence=float(confidence),
                spurious=spurious,
                at_edge=at_edge,
                diagnostics=diagnostics,
                rotation_rad=0.0 if fit_rotation else None,
                sigma_rotation_rad=(rotation_unobservable_sigma_rad() if fit_rotation else None),
                # The correlation shift is where the template's read pixels moved,
                # so under a roll it is the shift at their centroid.
                abstained_pivot_vu=(
                    _read_mask_centroid_vu(template_mask, read_mask, (dv, du))
                    if fit_rotation
                    else None
                ),
            )


def _read_mask_centroid_vu(
    mask: NDArrayBoolType,
    read_mask_ext: NDArrayBoolType,
    offset_vu: tuple[float, float],
) -> tuple[float, float] | None:
    """Return the centroid of the mask's pixels that the offset puts on read pixels.

    Parameters:
        mask: The composite template mask, extended frame.
        read_mask_ext: ``True`` where a sensor pixel was read, extended frame.
        offset_vu: The measured offset ``(dv, du)``, applied as :func:`read_at_offset`
            applies it.

    Returns:
        The centroid ``(v, u)``, extended frame, pixel centric; ``None`` when no set pixel
        lands on a read pixel, which includes an empty mask.
    """
    vs, us = np.nonzero(mask)
    read = read_at_offset(vs, us, read_mask_ext, offset_vu)
    if not read.any():
        return None
    return (float(vs[read].mean()), float(us[read].mean()))


class _AnnulusConfidenceContext:
    """Adapter binding ``RingAnnulusDiagnostics`` plus ``at_edge`` / ``spurious``.

    The shared :func:`evaluate_sigmoid_combination` helper accepts any
    object whose attributes match the spec's term names.  ``at_edge`` and
    ``spurious`` are not part of ``RingAnnulusDiagnostics`` (they live
    on ``NavTechniqueResult``) so this small adapter exposes both
    alongside the diagnostic fields the spec consumes.
    """

    def __init__(
        self, *, at_edge: bool, spurious: bool, diagnostics: RingAnnulusDiagnostics
    ) -> None:
        self.at_edge = at_edge
        self.spurious = spurious
        self.ncc_peak = diagnostics.ncc_peak
        self.peak_to_runner_up_ratio = diagnostics.peak_to_runner_up_ratio
        self.used_gradient = diagnostics.used_gradient
        self.annulus_count = float(diagnostics.annulus_count)
