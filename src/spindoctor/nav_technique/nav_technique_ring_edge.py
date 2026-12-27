"""``RingEdgeNav`` -- translation fit from ring-edge polylines.

Consumes every ``RING_EDGE`` feature in the input set and produces a
single combined translation by minimizing the joint distance-transform
cost.  When every input ring edge is flagged ``is_straight_line`` the
combined Jacobian is rank-deficient -- all parallel ring edges share a
single ring-plane normal, so the along-edge axis is unobservable.  The
returned covariance is rank-1 in that case; the ensemble
combine fuses it with any orthogonal-axis result (a star, body limb,
body blob) before declaring a final answer.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, ClassVar

import numpy as np
from scipy.ndimage import binary_erosion

from spindoctor.config import Config
from spindoctor.feature.feature import NavFeature
from spindoctor.feature.feature_type import NavFeatureType
from spindoctor.feature.geometry import RingEdgePolyline
from spindoctor.nav_technique.confidence import evaluate_sigmoid_combination
from spindoctor.nav_technique.diagnostics import RingEdgeDiagnostics
from spindoctor.nav_technique.dt_fit_gates import evaluate_dt_fit_gates
from spindoctor.nav_technique.dt_fitting import (
    CoarseSearchResult,
    _rotate_directions,
    _rotate_vertices,
    build_polyline_mask,
    coarse_edge_strength_search_scored,
    coarse_ncc_search_scored,
    coarse_search_over_rotation,
    counted_vertices_at_pose,
    edge_strength_score,
    lm_subpixel_refine,
    read_gradient_mask,
)
from spindoctor.nav_technique.feasibility import NavFeasibilityReport
from spindoctor.nav_technique.nav_technique import (
    NavTechnique,
    add_model_error_floor,
    log_confidence_breakdown,
    rotation_pivot_distance_px,
    search_window_for_obs,
)
from spindoctor.nav_technique.ring_edge_geometry import (
    _absorbed_orbit_sensitivity,
    _aggregate_normal_orientation,
    _effective_orbit_sigma_px,
    _is_rank_1,
    _orbit_inflated_covariance,
    _rank1_projected_covariance,
    _straight_edge_normals,
)
from spindoctor.nav_technique.ring_edge_stats import (
    _counted_edge_count,
    _counted_edges_all_straight,
    _EdgeFitStat,
    _matched_edge_strength_fraction,
    _per_edge_fit_stats,
    _per_edge_median_max,
    _per_edge_rms_summed,
)
from spindoctor.nav_technique.technique_result import NavTechniqueResult
from spindoctor.nav_technique.technique_tuning import DTTuning
from spindoctor.schema import SCHEMA_CONFIG, Bool, NonNeg, NonNegInt, Positive, Unit
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType

if TYPE_CHECKING:  # pragma: no cover - typing-only import
    from spindoctor.nav_orchestrator.nav_context import NavContext

__all__ = ['RingEdgeNav', 'RingEdgeTuning', 'aggregate_edge_normal_angle_deg']


def _aggregate_ring_edges(
    features: list[NavFeature],
) -> tuple[
    NDArrayFloatType,
    NDArrayFloatType,
    NDArrayFloatType,
    list[str],
    bool,
]:
    """Concatenate vertices, polarity normals, and per-vertex sigmas for ring edges.

    Returns:
        ``(vertices, polarity_normals, sigmas, feature_ids,
        every_edge_is_straight)``.  ``every_edge_is_straight`` is True
        when every input edge has ``is_straight_line=True``; the
        technique uses it to drive the rank-1 covariance path.
    """
    vert_chunks: list[NDArrayFloatType] = []
    normal_chunks: list[NDArrayFloatType] = []
    sigma_chunks: list[NDArrayFloatType] = []
    ids: list[str] = []
    every_straight = True
    seen_any = False
    for feat in features:
        if not isinstance(feat.geometry, RingEdgePolyline):
            continue
        if feat.geometry.vertices_vu.shape[0] == 0:
            continue
        seen_any = True
        if not feat.geometry.is_straight_line:
            every_straight = False
        vert_chunks.append(feat.geometry.vertices_vu.astype(np.float64))
        # Negate the radial outward normal so the polarity check
        # (``dot(model, image_gradient) > 0``) accepts edges whose image
        # gradient points across the edge in the same sense as the
        # negated normal.
        edge_normals: NDArrayFloatType = feat.geometry.normals_vu.astype(np.float64)
        if feat.geometry.is_straight_line and feat.geometry.vertices_vu.shape[0] >= 2:
            # A straight edge's quantized per-vertex normals are replaced by the
            # line's own normal; see ``_straight_edge_normals``.
            edge_normals = _straight_edge_normals(
                feat.geometry.vertices_vu.astype(np.float64), edge_normals
            )
        normal_chunks.append(-edge_normals)
        sigma_chunks.append(feat.geometry.sigma_radial_per_vertex_px.astype(np.float64))
        ids.append(feat.feature_id)
    empty_2 = np.empty((0, 2), np.float64)
    empty_1 = np.empty(0, np.float64)
    vertices = np.concatenate(vert_chunks, axis=0) if vert_chunks else empty_2
    normals = np.concatenate(normal_chunks, axis=0) if normal_chunks else empty_2
    sigmas = np.concatenate(sigma_chunks, axis=0) if sigma_chunks else empty_1
    return vertices, normals, sigmas, ids, (every_straight if seen_any else False)


@dataclass(frozen=True)
class RingEdgeTuning(DTTuning):
    """The tuning keys of :class:`RingEdgeNav`, beyond those every DT technique holds.

    Parameters:
        spurious_waiver_min_well_fit_edges: The fewest edges that must each pass the
            inlier tests on their own vertices for the inlier-fraction veto to be
            waived.
        spurious_waiver_absent_median_px: For the waiver, every other edge's median DT
            residual must be at least this many pixels, so it is absent from the
            image rather than misaligned.
        spurious_waiver_sigma_floor_px: The sigma floor in pixels added in quadrature
            to the translation covariance of a fit the waiver lets through.
        edge_localization_sigma_px: How well the binary edge mask places an edge, in
            pixels, added in quadrature to each vertex's model sigma.
        gradient_ridge_refine: Whether the gradient-ridge refinement runs after the LM.
        coarse_sensor_margin_px: Detected edges within this many pixels inside the
            sensor boundary are left out of the edge-strength scores.
        spurious_min_edge_strength_fraction: A converged fit whose matched edges have a
            median strength below this fraction of the frame's strongest edges is
            spurious.
        coarse_strength_keep_ratio: The mask-overlap seed is kept unless its
            edge-strength score falls below this fraction of the strongest score in
            the search window.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    spurious_waiver_min_well_fit_edges: NonNegInt
    spurious_waiver_absent_median_px: NonNeg
    spurious_waiver_sigma_floor_px: NonNeg
    edge_localization_sigma_px: Positive
    gradient_ridge_refine: Bool
    coarse_sensor_margin_px: NonNegInt
    spurious_min_edge_strength_fraction: Unit
    coarse_strength_keep_ratio: Unit


class RingEdgeNav(NavTechnique):
    """Ring-edge DT-based translation fit.

    Class attributes:
        accepts_feature_types: ``frozenset({RING_EDGE})``.
        requires_prior: ``False`` -- the technique runs in pass 1.
    """

    name = 'RingEdgeNav'
    Tuning = RingEdgeTuning
    tuning: ClassVar[RingEdgeTuning]
    accepts_feature_types = frozenset({NavFeatureType.RING_EDGE})
    requires_prior = False
    confidence_attributes = frozenset(
        {
            'at_edge',
            'total_edge_length_px',
            'per_edge_dt_rms_summed',
            'per_edge_dt_rms_mean',
            'per_edge_dt_median_max',
            'edge_count',
            'is_rank_1',
        }
    )

    def __init__(self, *, config: Config | None = None) -> None:
        """Load the configuration, which sets the technique's tuning.

        Parameters:
            config: Optional ``Config`` override; ``None`` uses
                ``DEFAULT_CONFIG``.
        """
        super().__init__(config=config)
        self.config.read_config()

    def is_feasible(self, features: list[NavFeature]) -> NavFeasibilityReport:
        """Return whether the input set carries any usable ring edge.

        Reads only the polyline vertex count per feature.  A single
        non-empty ring-edge polyline is sufficient: even an all-flat
        scene produces a useful rank-1 constraint that the ensemble
        will fuse with another feature.

        Parameters:
            features: Feature list filtered to this technique's accepted
                types.

        Returns:
            ``NavFeasibilityReport`` with ``feasible=True`` iff at least
            one RING_EDGE has a non-empty polyline.
        """
        eligible = [
            f
            for f in features
            if isinstance(f.geometry, RingEdgePolyline) and f.geometry.vertices_vu.shape[0] > 0
        ]
        if not eligible:
            return NavFeasibilityReport(
                feasible=False,
                reason='no_ring_edge_features',
            )
        return NavFeasibilityReport(
            feasible=True,
            reason='ok',
            consumed_feature_count=len(eligible),
        )

    def navigate(self, features: list[NavFeature], context: NavContext) -> NavTechniqueResult:
        """Compute the joint-translation offset from ring-edge polylines.

        Parameters:
            features: Feature list filtered to the technique's accepted
                types.
            context: Per-image NavContext.  Must carry
                ``image_edge_dt_ext`` and ``image_gradient_vu_ext`` --
                both populated by the orchestrator's ``_make_context``.

        Returns:
            A ``NavTechniqueResult`` with the recovered offset, 2x2
            covariance (rank-1 when every input edge is straight),
            calibrated confidence, and a populated
            :class:`RingEdgeDiagnostics`.
        """
        with self.log_section(f'TECHNIQUE: {self.name}'):
            if context.image_edge_dt_ext is None or context.image_gradient_vu_ext is None:
                raise RuntimeError(
                    'RingEdgeNav requires NavContext.image_edge_dt_ext and '
                    'NavContext.image_gradient_vu_ext to be populated by the orchestrator'
                )
            (
                vertices,
                polarity_normals,
                sigmas,
                feature_ids,
                every_straight,
            ) = _aggregate_ring_edges(features)
            self.logger.info(
                'Consuming %d RING_EDGE features (out of %d offered); every_straight=%s',
                len(feature_ids),
                len(features),
                every_straight,
            )
            edge_dt = context.image_edge_dt_ext
            gradient_vu = context.image_gradient_vu_ext
            # A vertex counts at an offset only where it lands on a pixel the gradient
            # stencil read; that is decided at each offset, not once at the model position.
            read_mask = read_gradient_mask(context.unread_mask_ext)
            edge_mask = edge_dt <= 0.5
            margin_v, margin_u = search_window_for_obs(context)
            model_sigma_min = float(sigmas.min()) if sigmas.size else 0.0
            model_sigma_max = float(sigmas.max()) if sigmas.size else 0.0
            # The fit's residual is the distance from a model vertex to the
            # nearest image edge, so its scale carries BOTH uncertainties: the
            # catalog's radial uncertainty (the per-vertex sigma) and how
            # precisely the image edge itself is placed.  The latter is the
            # binary edge mask's own quantization and dominates whenever a
            # well-solved ring edge projects to a small fraction of a pixel.
            # Combining them in quadrature is what keeps the robust weighting
            # measuring model agreement rather than pixel phase; see
            # ``edge_localization_sigma_px`` in the technique config.
            sigmas = np.hypot(sigmas, self.tuning.edge_localization_sigma_px)
            self.logger.debug(
                'Aggregated %d ring-edge vertices, model sigma_radial range '
                '[%.3f, %.3f] px, fit residual scale range [%.3f, %.3f] px after '
                'the %.2f px edge-localization term, search window (v, u) = (%d, %d) px',
                int(vertices.shape[0]),
                model_sigma_min,
                model_sigma_max,
                float(sigmas.min()) if sigmas.size else 0.0,
                float(sigmas.max()) if sigmas.size else 0.0,
                self.tuning.edge_localization_sigma_px,
                margin_v,
                margin_u,
            )
            # Edges near an unread pixel are left out of every edge-strength measure:
            # the margin of the sensor and the lines never read by it were not measured,
            # and the edge a read pixel makes against them says nothing about the rings.
            read_interior = ~context.unread_mask_ext
            sensor_interior = (
                binary_erosion(read_interior, iterations=self.tuning.coarse_sensor_margin_px)
                if self.tuning.coarse_sensor_margin_px > 0
                else read_interior
            )
            # With rotation fitted, the seed is also chosen over the model
            # turned about ``pivot_vu`` to each angle of a grid within the
            # limit (see BodyLimbNav); otherwise it is chosen once, at angle 0.
            fit_rotation = bool(context.fit_camera_rotation)
            pivot_vu = (float(vertices[:, 0].mean()), float(vertices[:, 1].mean()))
            coarse = coarse_search_over_rotation(
                vertices,
                polarity_normals,
                pivot_vu,
                max_rotation_rad=math.radians(context.max_rotation_deg) if fit_rotation else 0.0,
                shape_vu=edge_mask.shape,
                search=lambda seed_vertices, seed_normals, min_share: self._coarse_seed(
                    edge_mask,
                    gradient_vu,
                    seed_vertices,
                    seed_normals,
                    (margin_v, margin_u),
                    valid_mask=sensor_interior,
                    read_mask=read_mask,
                    min_read_share=min_share,
                ),
            )
            coarse_dv, coarse_du = coarse.offset_vu
            if fit_rotation:
                self.logger.debug(
                    'Coarse seed (%d, %d) at rotation %+.4f deg, match fraction %.3f',
                    coarse_dv,
                    coarse_du,
                    math.degrees(coarse.rotation_rad),
                    coarse.score,
                )
            pivot_distance = (
                rotation_pivot_distance_px(pivot_vu, edge_dt.shape[:2]) if fit_rotation else 0.0
            )
            result = lm_subpixel_refine(
                vertices_vu=vertices,
                normals_vu=polarity_normals,
                sigma_normal_per_vertex_px=sigmas,
                image_edge_dt=edge_dt,
                image_gradient_vu=gradient_vu,
                initial_offset_vu=(float(coarse_dv), float(coarse_du)),
                initial_rotation_rad=coarse.rotation_rad,
                use_polarity=False,
                fit_rotation=fit_rotation,
                pivot_vu=pivot_vu if fit_rotation else None,
                pivot_distance_px=pivot_distance,
                trust_region_px=self.tuning.lm_trust_region_px,
                tikhonov_alpha=self.tuning.lm_tikhonov_alpha,
                final_gradient_ridge=self.tuning.gradient_ridge_refine,
                read_mask=read_mask,
            )
            dv_final, du_final = result.offset_vu
            counted = counted_vertices_at_pose(
                vertices,
                pivot_vu,
                (dv_final, du_final),
                float(result.rotation_rad),
                read_mask,
            )
            # The rank-1 axis, the gating normal, and whether the scene is straight are taken
            # over the edges read at the fitted pose: an edge lying wholly on unread pixels
            # constrains nothing and must not turn the axis or hide a straight scene.
            counted_normals = polarity_normals[counted] if counted.any() else polarity_normals
            counted_straight = (
                _counted_edges_all_straight(features, counted) if counted.any() else every_straight
            )
            max_rotation_rad = math.radians(context.max_rotation_deg)
            rotation_at_edge = fit_rotation and (
                abs(result.rotation_rad) >= self.tuning.rotation_at_edge_fraction * max_rotation_rad
            )
            # See BodyLimbNav: ``>=`` covers both at-edge and over-edge cases
            # so an LM that walked past the coarse-NCC search window does
            # not silently report an offset outside the extfov margin.
            if counted_straight:
                # Rank-1 scene: the along-edge (tangent) offset component is
                # unobservable and nothing constrains it, so the LM may
                # slide to the search-window boundary along it (Tikhonov is
                # off by default).  Gating per axis would hard-zero a
                # perfectly valid normal-component fix; gate on the
                # observable component instead -- at-edge along the normal
                # means the *measurement* is pinned at the window limit.
                n_hat = _aggregate_normal_orientation(counted_normals)
                offset_along_normal = abs(dv_final * n_hat[0] + du_final * n_hat[1])
                # Maximum reach of the search box along the normal.
                bound_along_normal = abs(n_hat[0]) * margin_v + abs(n_hat[1]) * margin_u
                at_edge = (
                    offset_along_normal >= bound_along_normal - self.tuning.at_edge_tolerance_px
                    or rotation_at_edge
                )
            else:
                at_edge = (
                    abs(dv_final) >= margin_v - self.tuning.at_edge_tolerance_px
                    or abs(du_final) >= margin_u - self.tuning.at_edge_tolerance_px
                    or rotation_at_edge
                )
            sigma_min_px = float(sigmas.min()) if sigmas.size else 1.0
            covariance = result.covariance
            total_edge_length_px = float(vertices.shape[0])
            per_edge_rms_summed = _per_edge_rms_summed(features, result.residuals_px, counted)
            per_edge_median_max = _per_edge_median_max(features, result.residuals_px, counted)
            edge_count = len(feature_ids)
            counted_edge_count = _counted_edge_count(features, counted)
            # ``result.rms_px`` is the *Tukey-weighted* residual RMS; when
            # the LM converges to a local minimum where one edge fits
            # cleanly and the rest are wholly mis-aligned, Tukey rejects
            # the bad-edge vertices and ``rms_px`` collapses to near
            # zero -- a mis-convergence the ``rms_px > floor`` threshold
            # cannot detect.  The gate is therefore a minimum Tukey
            # inlier fraction over the aggregated vertices, and it is a
            # FLOOR against degenerate fits: one anchored on a handful
            # of vertices while the rest of the residuals sit within
            # scale of NO detected edge at all (Cassini Tethys
            # N1572471790 is the historical calibration case for the
            # floor -- the LM anchored a fit on a third of the model
            # vertices).  With a physical residual scale the pooled
            # fraction does NOT separate a correct fit from a lock onto
            # the wrong member of a concentric ring family: measured
            # over 71 Cassini B-ring frames, correct fits and
            # wrong-member locks both run pooled inlier fractions of
            # roughly 0.3 to 0.95, because an alignment one ringlet
            # spacing away still puts most of the model on AN image
            # edge.  Telling those apart is an acquisition problem, not
            # something this gate can read from converged residuals.
            #
            # The aggregate fraction alone over-reaches on a multi-edge
            # fusion where the vertex count is dominated by edges that
            # are simply not detectable in the image: the fused offset
            # is pinned by a well-fit edge at sub-pixel RMS, yet the
            # missing edges' vertices drag the aggregate fraction below
            # the gate (Cassini C ring N1467344214 is the calibration
            # case -- 821 / 3188 inliers on an operator-verified fit;
            # issue #261).  What separates that from a wrong-ring lock
            # is the *median DT residual of the edges the robust fit
            # rejected*: an undetected edge sits far from every detected
            # image edge (medians of tens of px -- there is nothing
            # there), while a mis-locked fusion leaves at least one
            # rejected edge lying ON a detected image edge it disagrees
            # with (median well under a pixel; Cassini Tethys
            # N1572472169's wrong lock rejects an edge whose median is
            # 0.04 px).  The veto is therefore waived only when the low
            # aggregate fraction is fully explained by absent edges:
            # every non-well-fit edge must have a per-edge median DT
            # residual of at least ``spurious_waiver_absent_median_px``,
            # at least ``spurious_waiver_min_well_fit_edges`` edges must
            # clear the inlier-fraction gate on their own vertices (with
            # a non-negligible ``spurious_min_inliers`` count), and the
            # fit's translation covariance must be full rank -- the
            # weighted vertices are almost all from the well-fit subset,
            # so a full-rank covariance certifies that the surviving
            # edges constrain both offset axes on their own.  A
            # single-edge fit never qualifies (its own fraction IS the
            # aggregate), so single-edge behavior is unchanged.
            total_vertices = int(np.count_nonzero(counted))
            inlier_fraction = (
                float(result.inlier_count) / float(total_vertices) if total_vertices else 0.0
            )
            edge_stats = _per_edge_fit_stats(
                features, residuals=result.residuals_px, weights=result.weights, counted=counted
            )
            well_fit: list[_EdgeFitStat] = []
            rejected: list[_EdgeFitStat] = []
            for stat in edge_stats:
                if (
                    stat.inlier_count >= self.tuning.spurious_min_inliers
                    and stat.inlier_fraction >= self.tuning.spurious_min_inlier_fraction
                ):
                    well_fit.append(stat)
                else:
                    rejected.append(stat)
            self.logger.debug(
                'Per-edge inliers/vertices: %s; median |DT| px: %s; straight: %s; '
                'well-fit edges = %d of %d',
                ', '.join(f'{s.inlier_count}/{s.vertex_count}' for s in edge_stats),
                ', '.join(f'{s.median_abs_residual_px:.3f}' for s in edge_stats),
                ', '.join(str(s.is_straight) for s in edge_stats),
                len(well_fit),
                len(edge_stats),
            )
            translation_full_rank = not result.degenerate and not (
                counted_straight or _is_rank_1(np.asarray(covariance, np.float64))
            )
            veto_waived = (
                len(edge_stats) >= 2
                and len(well_fit) >= self.tuning.spurious_waiver_min_well_fit_edges
                and translation_full_rank
                and all(
                    stat.median_abs_residual_px >= self.tuning.spurious_waiver_absent_median_px
                    for stat in rejected
                )
            )
            inlier_fraction_low = inlier_fraction < self.tuning.spurious_min_inlier_fraction
            inlier_fraction_veto = inlier_fraction_low and not veto_waived
            if inlier_fraction_low and veto_waived:
                self.logger.info(
                    'Aggregate inlier fraction %.3f is below the %.2f gate, but %d of %d '
                    'edges fit well independently and every rejected edge is absent from '
                    'the image (median |DT| >= %.1f px); waiving the mis-convergence veto',
                    inlier_fraction,
                    self.tuning.spurious_min_inlier_fraction,
                    len(well_fit),
                    len(edge_stats),
                    self.tuning.spurious_waiver_absent_median_px,
                )
            if counted_straight:
                # As with at_edge above: the tangent component of the
                # LM-vs-coarse displacement is unconstrained slide along the
                # unobservable axis, not evidence of a runaway fit.
                n_hat = _aggregate_normal_orientation(counted_normals)
                lm_displacement_px = abs(
                    (dv_final - float(coarse_dv)) * n_hat[0]
                    + (du_final - float(coarse_du)) * n_hat[1]
                )
            else:
                lm_displacement_px = float(
                    math.hypot(dv_final - float(coarse_dv), du_final - float(coarse_du))
                )
            # Shared DT fit-quality gates.  RingEdgeNav runs polarity-free
            # (see the lm_subpixel_refine call above), so the polarity gates
            # are inert here; the coarse-peak and LM-convergence signals
            # still apply.
            gate_verdict = evaluate_dt_fit_gates(
                result,
                self.tuning,
                coarse_peak_fraction=coarse.score,
                total_vertex_count=total_vertices,
                use_polarity=False,
            )
            if gate_verdict.spurious_reasons:
                self.logger.info(
                    'DT fit-quality gate(s) fired: %s (coarse peak %.3f, lm_converged=%s)',
                    ', '.join(gate_verdict.spurious_reasons),
                    gate_verdict.coarse_peak_fraction,
                    gate_verdict.lm_converged,
                )
            # A fit whose matched edges are a tiny fraction of the frame's
            # strongest has found the faint contours of a smooth glow, not a
            # ring edge: the cataloged edges lie outside the frame at the true
            # pointing and the search dragged the model onto whatever the
            # thresholded image offered.  The check reads the geometry the fit
            # converged on: with rotation fitted, the model turns about
            # ``pivot_vu`` (normals with it) before the offset applies.
            fitted_rotation_rad = float(result.rotation_rad) if fit_rotation else 0.0
            edge_strength_fraction = _matched_edge_strength_fraction(
                edge_dt,
                gradient_vu,
                _rotate_vertices(vertices, pivot_vu, fitted_rotation_rad),
                _rotate_directions(polarity_normals, fitted_rotation_rad),
                (dv_final, du_final),
                valid_mask=sensor_interior,
                read_mask=read_mask,
            )
            faint_edge_veto = (
                edge_strength_fraction < self.tuning.spurious_min_edge_strength_fraction
            )
            self.logger.debug(
                "Matched edge strength is %.4f of the frame's strongest edges",
                edge_strength_fraction,
            )
            if faint_edge_veto:
                self.logger.info(
                    "Matched edges are %.4f as strong as the frame's strongest, below "
                    'the %.4f floor: the fit found no ring edge; marking it spurious',
                    edge_strength_fraction,
                    self.tuning.spurious_min_edge_strength_fraction,
                )
            spurious = (
                faint_edge_veto
                or result.degenerate
                or result.rms_px
                > max(
                    self.tuning.spurious_dt_floor_px,
                    self.tuning.spurious_dt_rms_factor * sigma_min_px,
                )
                or result.inlier_count < self.tuning.spurious_min_inliers
                or inlier_fraction_veto
                or lm_displacement_px > self.tuning.spurious_max_lm_displacement_px
                or gate_verdict.spurious
            )
            rotation_rad: float | None
            sigma_rotation_rad: float | None
            if fit_rotation:
                if covariance.shape != (3, 3):
                    raise RuntimeError(
                        f'RingEdgeNav expected 3x3 covariance with fit_rotation; '
                        f'got {covariance.shape}'
                    )
                rotation_rad = float(result.rotation_rad)
                sigma_rotation_rad = float(np.sqrt(max(float(covariance[2, 2]), 0.0)))
            else:
                if covariance.shape != (2, 2):
                    self.logger.warning(
                        'RingEdgeNav: lm_subpixel_refine returned %s covariance with '
                        'fit_rotation=False; truncating to (2, 2)',
                        covariance.shape,
                    )
                    covariance = covariance[:2, :2]
                rotation_rad = None
                sigma_rotation_rad = None
            covariance = np.asarray(covariance, np.float64)
            # Rank deficiency is a property of the fit, so it is judged before the
            # angle's uncertainty is carried into the shift.
            is_rank_1 = _is_rank_1(covariance) or counted_straight
            offset_px = (float(dv_final), float(du_final))
            if rotation_rad is not None:
                # The offset about the boresight is a shift of the model before the
                # turn, so the model's own normals below describe its axes.
                offset_px, covariance = self._offset_about_boresight(
                    offset_px,
                    covariance,
                    rotation_rad=rotation_rad,
                    pivot_vu=pivot_vu,
                    context=context,
                )
            if is_rank_1 and not result.degenerate:
                # A degenerate fit's covariance is infinite on every axis and has no
                # observable axis to project onto, so it is reported as it stands.
                # Enforce the rank-1 contract on the reported covariance.
                # On an all-straight scene the along-edge (tangent) offset
                # component is physically unobservable, but the LM
                # covariance often comes back numerically tight along the
                # tangent anyway: the model polyline's *ends* anchor the
                # along-edge coordinate against wherever the detected edge
                # happens to enter and leave the frame -- a false
                # constraint.  Rebuild the translation covariance as the
                # LM's marginal variance along the aggregate edge normal
                # with the tangent variance exactly zero (the Moore-Penrose
                # null-space convention), so the ensemble's rank-deficiency
                # test fires and the tangent axis is reported through the
                # ``sigma_along_unobservable_px = inf`` sentinel instead of
                # a confidently full-rank fix (issue #203).
                covariance = _rank1_projected_covariance(covariance, counted_normals)
            if inlier_fraction_low and veto_waived:
                # A veto-waived fit is carried by a minority of its model
                # in a scene whose parallel ringlet structure offers alias
                # alignments the DT cannot rule out (the whole point of
                # the waived veto).  The LM covariance measures only the
                # statistical precision of the anchored vertices, so add
                # the waiver sigma floor in quadrature (the #210
                # convention) to keep the fix below the medium tier's
                # sigma cap: it surfaces as a low-tier result and cannot
                # outweigh a full-support fix in the ensemble.
                covariance = add_model_error_floor(
                    covariance, self.tuning.spurious_waiver_sigma_floor_px
                )
                self.logger.info(
                    'Applying the spurious-waiver sigma floor of %.1f px to the '
                    'reported covariance',
                    self.tuning.spurious_waiver_sigma_floor_px,
                )
            # Radial orbit-uncertainty channel: the LM covariance describes
            # the statistical lock onto the MODELED annulus; a catalog-orbit
            # error displaces the whole annulus coherently and does not
            # average down over vertices, so the declared orbit sigma is
            # added to the reported covariance through the translation the
            # fit would ABSORB from such a displacement
            # (``_absorbed_orbit_sensitivity``: a short arc absorbs it
            # one-for-one along its normal, a full annulus barely absorbs it
            # at all because a uniform radial error is a dilation).  On a
            # rank-1 scene the projection's own axis is reused unchanged, so
            # the covariance stays exactly singular along the tangent.
            sigma_orbit_px = _effective_orbit_sigma_px(features, result.weights)
            if sigma_orbit_px > 0.0:
                if is_rank_1:
                    orbit_g = _aggregate_normal_orientation(counted_normals)
                else:
                    orbit_g = _absorbed_orbit_sensitivity(polarity_normals, result.weights)
                covariance = _orbit_inflated_covariance(covariance, orbit_g, sigma_orbit_px)
                self.logger.info(
                    'Widening the reported covariance by the declared radial orbit '
                    'uncertainty: sigma %.3f px, absorbed sensitivity (v, u) = '
                    '(%.3f, %.3f) (|g| = %.3f)',
                    sigma_orbit_px,
                    float(orbit_g[0]),
                    float(orbit_g[1]),
                    float(np.linalg.norm(orbit_g)),
                )
            per_edge_rms_mean = per_edge_rms_summed / float(max(counted_edge_count, 1))
            diagnostics = RingEdgeDiagnostics(
                total_edge_length_px=total_edge_length_px,
                per_edge_dt_rms_summed=per_edge_rms_summed,
                per_edge_dt_rms_mean=per_edge_rms_mean,
                per_edge_dt_median_max=per_edge_median_max,
                edge_count=edge_count,
                is_rank_1=bool(is_rank_1),
                lm_converged=gate_verdict.lm_converged,
                coarse_peak_fraction=gate_verdict.coarse_peak_fraction,
                sigma_orbit_radial_px=sigma_orbit_px,
            )
            assert self.confidence_spec is not None  # set as class attribute
            confidence, breakdown = evaluate_sigmoid_combination(
                self.confidence_spec,
                _RingEdgeConfidenceContext(at_edge=at_edge, diagnostics=diagnostics),
                technique_name=self.name,
                return_breakdown=True,
            )
            log_confidence_breakdown(self.logger, breakdown)
            if gate_verdict.confidence_cap is not None and confidence > gate_verdict.confidence_cap:
                self.logger.info(
                    'LM exited at the iteration cap without converging; capping '
                    'confidence %.4f -> %.4f',
                    float(confidence),
                    gate_verdict.confidence_cap,
                )
                confidence = gate_verdict.confidence_cap
            self.logger.info(
                'Converged at offset (%.4f, %.4f) px, RMS %.4f px, inliers %d / %d, '
                'rank_1=%s, confidence %.4f',
                dv_final,
                du_final,
                result.rms_px,
                result.inlier_count,
                int(vertices.shape[0]),
                is_rank_1,
                float(confidence),
            )
            if fit_rotation and sigma_rotation_rad is not None and rotation_rad is not None:
                self.logger.info(
                    'Rotation = %+.4f deg (sigma %.4f deg)%s',
                    math.degrees(rotation_rad),
                    math.degrees(sigma_rotation_rad),
                    ', AT_EDGE' if rotation_at_edge else '',
                )
            if spurious or at_edge:
                self.logger.info('Diagnostic flags: spurious=%s, at_edge=%s', spurious, at_edge)
            self.logger.debug(
                'LM iterations = %d, sigma_min = %.3f px, '
                'per_edge_rms_summed = %.3f, per_edge_median_max = %.3f, '
                'total_edge_length = %.1f px',
                result.iterations,
                sigma_min_px,
                per_edge_rms_summed,
                per_edge_median_max,
                total_edge_length_px,
            )
            return NavTechniqueResult(
                technique_name=self.name,
                feature_ids=tuple(feature_ids),
                offset_px=offset_px,
                covariance_px2=covariance,
                confidence=float(confidence),
                spurious=bool(spurious),
                at_edge=bool(at_edge),
                diagnostics=diagnostics,
                rotation_rad=rotation_rad,
                sigma_rotation_rad=sigma_rotation_rad,
            )

    def _coarse_seed(
        self,
        edge_mask: NDArrayBoolType,
        gradient_vu: NDArrayFloatType,
        vertices: NDArrayFloatType,
        normals: NDArrayFloatType,
        search_window_vu: tuple[int, int],
        *,
        valid_mask: NDArrayBoolType,
        read_mask: NDArrayBoolType | None = None,
        min_read_share: float = 0.0,
    ) -> CoarseSearchResult:
        """Choose the integer seed the refinement starts from.

        The mask-overlap search counts every detected edge pixel alike.  A
        ring's interior texture and the faint contours of a smooth glow are
        dense populations of weak edges running parallel to the model, so on a
        close-range frame that search can settle on any member of a lattice of
        aliases, the cataloged step being only one of them.  The strength of
        the edges under the model is what separates them: the cataloged gap
        edge or ring edge is a large brightness step and the texture is not.

        The overlap seed is kept unless the edges it lands on are clearly
        weaker than the strongest alignment in the search window: when its
        edge-strength score falls below ``coarse_strength_keep_ratio`` times
        the best score, the strongest alignment replaces it.

        Parameters:
            edge_mask: Binary image edge mask.
            gradient_vu: ``(H, W, 2)`` image gradient.
            vertices: ``(N, 2)`` model vertices.
            normals: ``(N, 2)`` model normals, either sign.
            search_window_vu: ``(margin_v, margin_u)`` search window.
            valid_mask: Pixels whose edges may count toward the strength
                scores: the sensor interior.
            read_mask: Pixels where a vertex counts at a shift; ``None`` counts every vertex
                inside the array.
            min_read_share: The smallest share of the model that must count at a seed,
                passed to both searches (see
                :func:`~spindoctor.nav_technique.dt_fitting.coarse_rotation.coarse_search_over_rotation`).

        Returns:
            The chosen seed and its plain match fraction, with the larger of the two
            searches' largest read shares.
        """
        overlap = coarse_ncc_search_scored(
            edge_mask,
            build_polyline_mask(vertices, edge_mask.shape),
            search_window_vu,
            read_mask=read_mask,
            min_read_share=min_read_share,
        )
        valid = valid_mask
        strongest = coarse_edge_strength_search_scored(
            edge_mask,
            gradient_vu,
            vertices,
            normals,
            search_window_vu,
            valid_mask=valid,
            read_mask=read_mask,
            min_read_share=min_read_share,
        )
        # The floor shared by every angle comes from the larger share either search reads.
        max_read_share = max(overlap.max_read_share, strongest.max_read_share)
        overlap = replace(overlap, max_read_share=max_read_share)
        strongest = replace(strongest, max_read_share=max_read_share)
        # The two searches count support differently (pixels against vertices), so one
        # can find a shift read over the floor where the other finds none; that one is
        # the seed.
        if overlap.read_share < min_read_share <= strongest.read_share:
            return strongest
        if strongest.read_share < min_read_share <= overlap.read_share:
            return overlap
        overlap_strength = edge_strength_score(
            edge_mask,
            gradient_vu,
            vertices,
            normals,
            overlap.offset_vu,
            valid_mask=valid,
            read_mask=read_mask,
        )
        best_strength = edge_strength_score(
            edge_mask,
            gradient_vu,
            vertices,
            normals,
            strongest.offset_vu,
            valid_mask=valid,
            read_mask=read_mask,
        )
        ratio = overlap_strength / best_strength if best_strength > 0.0 else 1.0
        self.logger.debug(
            'Coarse overlap seed (%d, %d), match fraction %.3f; strongest-edge seed '
            '(%d, %d); edge strength under the overlap seed is %.3f of the strongest',
            overlap.offset_vu[0],
            overlap.offset_vu[1],
            overlap.score,
            strongest.offset_vu[0],
            strongest.offset_vu[1],
            ratio,
        )
        if ratio >= self.tuning.coarse_strength_keep_ratio:
            return overlap
        self.logger.info(
            'Coarse overlap seed (%d, %d) lies on edges %.2f as strong as the strongest '
            'alignment (%d, %d), below the %.2f keep ratio; seeding from the strongest',
            overlap.offset_vu[0],
            overlap.offset_vu[1],
            ratio,
            strongest.offset_vu[0],
            strongest.offset_vu[1],
            self.tuning.coarse_strength_keep_ratio,
        )
        return strongest


class _RingEdgeConfidenceContext:
    """Adapter exposing ring-edge confidence terms in a single attribute set."""

    def __init__(self, *, at_edge: bool, diagnostics: RingEdgeDiagnostics) -> None:
        """Flatten the diagnostics plus ``at_edge`` into one attribute set.

        Parameters:
            at_edge: Whether the converged offset reached the search-window
                boundary; it lives on the result, not the diagnostics.
            diagnostics: The technique's populated diagnostics.
        """
        self.at_edge = at_edge
        self.total_edge_length_px = diagnostics.total_edge_length_px
        self.per_edge_dt_rms_summed = diagnostics.per_edge_dt_rms_summed
        self.per_edge_dt_rms_mean = diagnostics.per_edge_dt_rms_mean
        self.per_edge_dt_median_max = diagnostics.per_edge_dt_median_max
        self.edge_count = diagnostics.edge_count
        self.is_rank_1 = diagnostics.is_rank_1


def aggregate_edge_normal_angle_deg(features: list[NavFeature]) -> float | None:
    """Return the dominant edge-normal orientation of an all-straight scene.

    The angle is in degrees in the ``(v, u)`` frame, measured from ``+v``
    toward ``+u`` (the unit normal is ``(cos, sin)``) -- the same convention
    as the sidecar schema's ``ground_truth.constraint.normal_angle_deg``.
    The orientation is the dominant eigenvector of the per-vertex normals'
    outer-product sum, so it is independent of each edge's polarity sign.

    Parameters:
        features: Any feature list; only ``RING_EDGE`` polylines are read.

    Returns:
        The orientation in degrees, normalized to ``(-90, 90]``, or ``None``
        unless at least one ring-edge polyline is present and every one is
        straight -- the constraint direction is only meaningful for a rank-1
        scene.
    """
    _vertices, normals, _sigmas, ids, every_straight = _aggregate_ring_edges(features)
    if not ids or not every_straight:
        return None
    n_hat = _aggregate_normal_orientation(normals)
    angle = math.degrees(math.atan2(float(n_hat[1]), float(n_hat[0])))
    # An orientation, not a direction: fold to (-90, 90].
    if angle <= -90.0:
        angle += 180.0
    elif angle > 90.0:
        angle -= 180.0
    return float(angle)
