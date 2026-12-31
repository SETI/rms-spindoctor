"""``BodyDiscCorrelateNav`` -- full-disc NCC translation fit.

Consumes every ``BODY_DISC`` feature in the input set, fuses the per-body
templates into a single composite by Z-buffer paint (closer body's pixels
overwrite farther body's), runs the existing pyramid kpeaks NCC against
the composite, and returns one combined translation.  ``use_gradient``
defaults to ``'auto'`` so the NCC self-selects raw vs gradient mode per
image -- raw wins on smooth Lambert-shaded discs that fill the FOV;
gradient wins when only the limb carries unique-alignment signal.

Multi-body composites improve disambiguation: with ``N`` bodies the
correlation peak's SNR grows roughly as ``sqrt(N)`` if backgrounds are
independent, and the joint geometric constraint removes the
"swap moon assignments" mode-failure that plagues per-body solo
correlation.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

import numpy as np

from spindoctor.config import Config
from spindoctor.feature.composition import compose_template_features
from spindoctor.feature.feature import NavFeature, body_names_from_features
from spindoctor.feature.feature_type import NavFeatureType
from spindoctor.feature.geometry import BodyDiscGeometry
from spindoctor.nav_technique.confidence import evaluate_sigmoid_combination
from spindoctor.nav_technique.diagnostics import BodyDiscDiagnostics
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
from spindoctor.nav_technique.technique_result import NavTechniqueResult
from spindoctor.nav_technique.technique_tuning import BodyDiscTuning
from spindoctor.support.correlate import (
    OutsideLightProbe,
    gradient_magnitude,
    navigate_with_pyramid_kpeaks,
    ncc_at_shift,
    peak_to_runner_up_ratio,
    sensor_gradient_magnitude,
)
from spindoctor.support.correlate_subpixel import (
    CROSS_POWER_WINDOW_HALF_WIDTH_PX,
    SubpixelRefinement,
)
from spindoctor.support.image_quality import grow_cosmic_ray_hits
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType

if TYPE_CHECKING:  # pragma: no cover - typing-only import
    from spindoctor.nav_orchestrator.nav_context import NavContext

__all__ = ['BodyDiscCorrelateNav']

# Measured against strong star solutions on 76 real disc frames, 69 of them Cassini
# narrow-angle, the high-pass refinement lowered the narrow-angle median per-axis error of
# this technique's offset from 0.29 / 0.30 px to 0.23 / 0.23 px, and the share of answers
# whose surface still rises past the window edge from 61% to 7%.  The narrow-angle median
# distance from the star solution hardly moved (0.467 to 0.470 px); its mean fell from 0.747
# to 0.634 px, its maximum rose from 5.21 to 6.20 px, and 42 frames improved by more than
# 0.05 px while 15 got worse.  It is more easily pulled than the raw cross-power by bright
# structure the template leaves out beside a limb: on the 10 frames with such structure the
# median distance rose from 1.64 to 2.03 px, and on the other 66 from 0.47 to 0.49 px (#791,
# #1050).
_FINAL_REFINEMENT: SubpixelRefinement = 'highpass_cross_power'
"""Sub-pixel refinement of the correlation's final full-resolution pass."""


def _filter_disc_features(features: list[NavFeature]) -> list[NavFeature]:
    """Return the subset that carries a ``BODY_DISC`` template payload."""
    return [
        f
        for f in features
        if f.feature_type is NavFeatureType.BODY_DISC
        and isinstance(f.geometry, BodyDiscGeometry)
        and f.template_img is not None
        and f.template_mask is not None
    ]


def _composite_pivot_vu(features: list[NavFeature]) -> tuple[float, float]:
    """Return the centroid of the composite's body centers, where its shift is measured.

    The composite template is the union of every body's per-body template
    painted into ext-FOV coordinates.  Under a camera roll the correlation's
    shift is the motion of the template as a whole, which is the motion of the
    centroid of the bodies' predicted centers in that same frame (extended frame,
    pixel centric).  A single-body composite reduces to that body's predicted
    center.

    Raises:
        ValueError: if ``features`` is empty (the upstream feasibility
            gate should never let this happen, but the check guards
            against a degenerate divide-by-zero).
    """
    if not features:
        raise ValueError(
            '_composite_pivot_vu requires at least one BODY_DISC feature; got an empty list'
        )
    centers = [
        feat.geometry.predicted_center_vu  # type: ignore[union-attr]
        for feat in features
    ]
    cv = sum(c[0] for c in centers) / len(centers)
    cu = sum(c[1] for c in centers) / len(centers)
    return float(cv), float(cu)


def _discs_read_at_offset(
    features: list[NavFeature],
    read_mask_ext: NDArrayBoolType,
    offset_vu: tuple[float, float],
) -> list[NavFeature]:
    """Return the discs that show in the composite on a read pixel at the measured offset.

    The correlation reads only the composite template on sensor pixels, so a disc took
    part in the measured shift only where it shows in the composite and the offset moves
    it onto a read pixel (:func:`read_at_offset`).  The composite paints nearer discs
    over farther ones (:func:`compose_template_features`): a pixel a nearer disc covers
    whole (no ``template_coverage``, or a coverage of 1) hides the farther discs there,
    and a pixel it covers in part, at its limb, leaves them showing.  A template pixel
    outside the extended frame shows nowhere.

    Parameters:
        features: BODY_DISC features carrying a template payload.
        read_mask_ext: ``True`` where a sensor pixel was read, extended frame.
        offset_vu: The measured offset ``(dv, du)``; a predicted pixel ``(v, u)`` is seen
            at ``(v + dv, u + du)``.

    Returns:
        The discs that show on at least one read pixel, in input order; every disc when
        none does.
    """
    h, w = read_mask_ext.shape
    covered = np.zeros((h, w), dtype=bool)
    shown_ids: set[int] = set()
    # The composite paints farthest first, so nearest first is the reverse of its order.
    painted = sorted(features, key=lambda f: f.subject_range_km, reverse=True)
    for feat in reversed(painted):
        assert feat.template_mask is not None  # _filter_disc_features keeps templated discs
        rows, cols = np.nonzero(feat.template_mask)
        vs = rows + feat.geometry.bbox_extfov_vu[0]
        us = cols + feat.geometry.bbox_extfov_vu[1]
        inside = (vs >= 0) & (vs < h) & (us >= 0) & (us < w)
        rows, cols, vs, us = rows[inside], cols[inside], vs[inside], us[inside]
        shows = ~covered[vs, us]
        if bool(read_at_offset(vs[shows], us[shows], read_mask_ext, offset_vu).any()):
            shown_ids.add(id(feat))
        whole = (
            np.ones(vs.shape, dtype=bool)
            if feat.template_coverage is None
            else feat.template_coverage[rows, cols] >= 1.0
        )
        covered[vs[whole], us[whole]] = True
    shown = [feat for feat in features if id(feat) in shown_ids]
    return shown if shown else features


class BodyDiscCorrelateNav(NavTechnique):
    """Body-disc full-disc NCC translation fit (multi-body, Z-buffer paint).

    Class attributes:
        accepts_feature_types: ``frozenset({BODY_DISC})``.
        requires_prior: ``False`` -- the technique runs in pass 1.
    """

    name = 'BodyDiscCorrelateNav'
    Tuning = BodyDiscTuning
    tuning: ClassVar[BodyDiscTuning]
    accepts_feature_types = frozenset({NavFeatureType.BODY_DISC})
    requires_prior = False
    confidence_attributes = frozenset(
        {
            'at_edge',
            'spurious',
            'ncc_peak',
            'peak_to_runner_up_ratio',
            'consistency_px',
            'consistency_ratio',
            'used_gradient',
            'body_count',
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
        """Return whether the input set carries any usable BODY_DISC feature.

        Reads only feature metadata -- never any pixels -- so the report is
        cheap to obtain even on large feature sets.

        Parameters:
            features: Feature list filtered to this technique's accepted
                types.

        Returns:
            ``NavFeasibilityReport`` with ``feasible=True`` iff at least
            one ``BODY_DISC`` feature carries a template payload.
        """
        eligible = _filter_disc_features(features)
        if not eligible:
            return NavFeasibilityReport(
                feasible=False,
                reason='no_body_disc_features_with_template',
            )
        return NavFeasibilityReport(
            feasible=True,
            reason='ok',
            consumed_feature_count=len(eligible),
        )

    def navigate(self, features: list[NavFeature], context: NavContext) -> NavTechniqueResult:
        """Compute the joint-translation offset from the input BODY_DISC templates.

        The technique runs a single 2-D NCC pyramid against the composite template
        and measures a shift only, whether or not ``context.fit_camera_rotation`` is
        set.  A disc's appearance changes too little as it turns for the
        correlation to measure the camera's roll, so with rotation fitting on the
        technique reports angle ``0.0`` with the unobservable sentinel, and the
        point its shift was measured at, for the orchestrator to convert with the
        angle the other techniques agree on.  That point is the centroid of the
        predicted centers of the bodies whose template, moved by the measured
        offset, lands on at least one read sensor pixel; a body wholly on unread
        pixels took no part in the shift.  When no body lands on a read pixel, every
        body's center is averaged.

        Parameters:
            features: Feature list filtered to this technique's accepted
                types.  Features without a template payload are dropped
                before fitting.
            context: Per-image NavContext.  Reads ``image_ext``,
                ``sensor_mask_ext``, ``cosmic_ray_mask_ext``,
                ``obs.extfov_margin_vu``, plus ``fit_camera_rotation``.

        Returns:
            A ``NavTechniqueResult`` with the recovered offset, calibrated
            confidence, and a populated :class:`BodyDiscDiagnostics`.  Its
            covariance is ``(2, 2)``, or with rotation fitting on ``(3, 3)`` with
            the unobservable sentinel on the angle, and then ``rotation_rad`` is
            ``0.0`` and ``abstained_pivot_vu`` is set.
        """
        with self.log_section(f'TECHNIQUE: {self.name}'):
            eligible = _filter_disc_features(features)
            self.logger.info(
                'Consuming %d BODY_DISC features (out of %d offered)',
                len(eligible),
                len(features),
            )
            extfov_shape = context.image_ext.shape
            template_img, template_mask = compose_template_features(eligible, extfov_shape)
            margin_v, margin_u = search_window_for_obs(context)
            up_factor = self.config.navigation.techniques.correlation_fft_upsample_factor
            consistency_tol = self._consistency_tol_for(eligible)
            self.logger.debug(
                'Composite template: %d painted pixels; search window (v, u) = (%d, %d) px; '
                'upsample factor = %d; consistency tolerance = %.2f px',
                int(template_mask.sum()),
                margin_v,
                margin_u,
                up_factor,
                consistency_tol,
            )
            ncc_result = navigate_with_pyramid_kpeaks(
                image=context.image_ext,
                model=template_img,
                mask=template_mask,
                upsample_factor=up_factor,
                consistency_tol=consistency_tol,
                max_offset_vu=(margin_v, margin_u),
                data_mask=~context.unread_mask_ext,
                use_gradient='auto',
                prior_overruled_is_spurious=True,
                refine_lowpass_sigma_px=self.tuning.refine_lowpass_sigma_px,
                final_refinement=_FINAL_REFINEMENT,
                outside_light=self._outside_light_probe(),
                localization_uncertainty_scale=self.tuning.localization_uncertainty_scale,
                logger=self.logger,
            )
            dv = float(ncc_result['offset'][0])
            du = float(ncc_result['offset'][1])
            covariance_2x2: NDArrayFloatType = np.asarray(ncc_result['cov'], np.float64)
            if covariance_2x2.shape != (2, 2):
                raise RuntimeError(
                    f'BodyDiscCorrelateNav: navigate_with_pyramid_kpeaks returned '
                    f'covariance with shape {covariance_2x2.shape}; expected (2, 2). '
                    'Investigate the pyramid output rather than silently slicing.'
                )
            # Size-scaled silhouette model error plus absolute floor: the bare
            # peak-curvature covariance measures statistical precision only, so
            # add the body-diameter-proportional shape-mismatch term and the
            # pointing / distortion floor (the localization-spread term was
            # already folded in by the correlator).
            covariance_2x2 = add_size_scaled_model_error(
                covariance_2x2,
                size_px=self._max_body_extent_px(eligible),
                size_frac=self.tuning.model_error_size_frac,
                floor_px=self.tuning.model_error_floor_px,
            )
            # A body's departure from its ellipsoid moves the correlation peak.  Each
            # disc feature's position covariance gives how far it can move the peak.
            # Only a disc read at the measured offset moved the peak.  Of those, the
            # largest term by trace is added, as the size term above uses the largest
            # body's extent.
            read_discs = _discs_read_at_offset(
                eligible, ~np.asarray(context.unread_mask_ext, bool), (dv, du)
            )
            shape_covariances = [
                feature.position_cov_px
                for feature in read_discs
                if feature.position_cov_px is not None
            ]
            if shape_covariances:
                covariance_2x2 = covariance_2x2 + max(
                    shape_covariances, key=lambda covariance: float(np.trace(covariance))
                )
            # Light the template leaves out pulls the refinement; how far the answer
            # moves when that light is replaced is a sensitivity measurement, not a
            # bound on the pull, and is added as one sigma in each axis (#1050).
            # A pass without a peak reports a shift of zero.
            outside_light_shift = float(ncc_result.get('outside_light_shift_px', 0.0))
            covariance_2x2 = covariance_2x2 + np.diag(
                [outside_light_shift**2, outside_light_shift**2]
            )
            # A refinement that stopped at the border of its window along an axis may
            # have more to go there, by up to the window's half-width; that axis gets
            # that much more variance (#1061).
            stopped_v, stopped_u = (bool(f) for f in ncc_result['window_stopped_vu'])
            half_width_sq = CROSS_POWER_WINDOW_HALF_WIDTH_PX**2
            covariance_2x2 = covariance_2x2 + np.diag(
                [half_width_sq * stopped_v, half_width_sq * stopped_u]
            )
            peak_holds = self._peak_holds_without_hits(
                context,
                template_img,
                template_mask,
                peak_vu=ncc_result['peak_vu'],
                use_gradient=bool(ncc_result.get('used_gradient', False)),
            )
            spurious = (
                bool(ncc_result['spurious'])
                or bool(ncc_result['prior_overruled'])
                or not peak_holds
            )
            quality = float(ncc_result['quality'])
            consistency = float(ncc_result['consistency'])
            used_gradient = bool(ncc_result.get('used_gradient', False))
            top_k_peaks = ncc_result.get('top_k_peaks', [])
            diagnostics = BodyDiscDiagnostics(
                ncc_peak=quality,
                peak_to_runner_up_ratio=peak_to_runner_up_ratio(top_k_peaks),
                consistency_px=consistency,
                # ``consistency_tol`` is the same diameter-scaled cap
                # used by the spurious test, so a result that just
                # barely cleared the spurious test reads as ratio
                # slightly under 1.0 and a clean fit on a large body
                # reads as the small ratio it deserves regardless of
                # body size.
                consistency_ratio=consistency / consistency_tol,
                used_gradient=used_gradient,
                body_count=len(eligible),
                outside_light_shift_px=outside_light_shift,
                window_stopped_v=stopped_v,
                window_stopped_u=stopped_u,
            )
            # A disc does not measure the roll; with rotation fitting on, its shift
            # is the motion of the composite's pivot, for the orchestrator to convert.
            fit_rotation = bool(context.fit_camera_rotation)
            covariance: NDArrayFloatType = covariance_2x2
            rotation_rad: float | None = None
            sigma_rotation_rad: float | None = None
            abstained_pivot_vu: tuple[float, float] | None = None
            if fit_rotation:
                covariance = embed_rotation_unobservable(covariance_2x2)
                rotation_rad = 0.0
                sigma_rotation_rad = rotation_unobservable_sigma_rad()
                abstained_pivot_vu = _composite_pivot_vu(read_discs)
            at_edge = bool(ncc_result['at_edge'])
            assert self.confidence_spec is not None  # set as class attribute
            confidence, breakdown = evaluate_sigmoid_combination(
                self.confidence_spec,
                _DiscConfidenceContext(at_edge=at_edge, spurious=spurious, diagnostics=diagnostics),
                technique_name=self.name,
                return_breakdown=True,
            )
            log_confidence_breakdown(self.logger, breakdown)
            self.logger.info(
                'Converged at offset (%.4f, %.4f) px, quality %.3f, consistency %.3f, '
                'mode=%s, bodies=%d, confidence %.4f',
                dv,
                du,
                quality,
                consistency,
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
                rotation_rad=rotation_rad,
                sigma_rotation_rad=sigma_rotation_rad,
                abstained_pivot_vu=abstained_pivot_vu,
                source_bodies=body_names_from_features(eligible),
            )

    def _peak_holds_without_hits(
        self,
        context: NavContext,
        template_img: NDArrayFloatType,
        template_mask: NDArrayBoolType,
        *,
        peak_vu: tuple[int, int],
        use_gradient: bool,
    ) -> bool:
        """Tell whether the winning peak survives leaving out the cosmic-ray hits.

        The correlation reads every sensor pixel, cosmic-ray hits included.  On a dark
        frame a hit is far brighter than the body, and its gradient brighter than any
        limb, so a template laid across one or two hits can make a peak that passes
        the quality test while the body's light is elsewhere.  The flagged pixels are
        first grown along the track they belong to, since the detector flags only the
        ends of a track wider than one pixel.  The correlation at the
        winning whole-pixel shift is measured again with the pixels flagged as hits
        left out, in the mode the winner used.  A peak that keeps less than
        ``min_peak_kept_without_hits`` of its correlation rests on the hits.

        Parameters:
            context: Per-image NavContext.  Reads ``image_ext``,
                ``unread_mask_ext``, and ``cosmic_ray_mask_ext``.  No value of an
                unread pixel enters the background, the growth, or either correlation.
            template_img: The template the winner was found with.
            template_mask: The mask of ``template_img``.
            peak_vu: The winning whole-pixel peak, as a signed ``(v, u)`` lag.
            use_gradient: Whether the winner was found in gradient mode.

        Returns:
            True when the peak keeps at least the configured fraction of its
            correlation without the hits, or when the frame has no hit.
        """
        unread = np.asarray(context.unread_mask_ext, bool)
        read = ~unread
        flagged = read & np.asarray(context.cosmic_ray_mask_ext, bool)
        if not flagged.any():
            return True
        image = np.where(read, np.asarray(context.image_ext, np.float64), 0.0)
        # A track wider than one pixel is flagged only at its ends, so its body is grown
        # from the flagged pixels before it is left out.
        hits = read & grow_cosmic_ray_hits(
            image,
            flagged,
            background=float(np.median(image[read])),
            floor=self.tuning.hit_growth_floor_sigma * max(context.image_noise_sigma, 1e-6),
            fraction=self.tuning.hit_growth_fraction,
            max_region_px=self.tuning.hit_growth_max_region_px,
            unread_mask=unread,
        )
        clean = read & ~hits
        shift = (int(peak_vu[0]), int(peak_vu[1]))
        if use_gradient:
            image_all, mask_all = sensor_gradient_magnitude(image, read)
            image_clean, mask_clean = sensor_gradient_magnitude(np.where(clean, image, 0.0), clean)
            model = gradient_magnitude(template_img)
        else:
            image_all, mask_all = image, read
            image_clean, mask_clean = image, clean
            model = template_img
        assert mask_all is not None  # sensor_gradient_magnitude keeps a given mask
        assert mask_clean is not None
        corr_all = ncc_at_shift(image_all, model, template_mask, shift, data_mask=mask_all)
        corr_clean = ncc_at_shift(image_clean, model, template_mask, shift, data_mask=mask_clean)
        # Written so a NaN fails it: a peak whose overlap is all hits holds nothing.
        holds = bool(corr_clean >= self.tuning.min_peak_kept_without_hits * corr_all)
        self.logger.debug(
            'Correlation at (%d, %d) px: %.4f with the %d cosmic-ray pixels, %.4f without them%s',
            shift[0],
            shift[1],
            corr_all,
            int(hits.sum()),
            corr_clean,
            '' if holds else '; the peak rests on the hits, marking result spurious',
        )
        return holds

    def _consistency_tol_for(self, features: list[NavFeature]) -> float:
        """Return the diameter-scaled inter-pyramid consistency cap.

        A small body's NCC peak is naturally sharper in absolute pixels
        than a large body's, so a flat cap penalizes large bodies twice
        (real peak walks across pyramid levels scale with the
        silhouette extent).  The applied cap is
        ``max(consistency_max_px, consistency_max_fraction_of_diameter
        * max_diameter_px)`` where ``max_diameter_px`` is the largest
        ext-FOV bbox extent across the consumed BODY_DISC features.
        """
        if not features:
            return self.tuning.consistency_max_px
        scaled_px = self.tuning.consistency_max_fraction_of_diameter * self._max_body_extent_px(
            features
        )
        return max(self.tuning.consistency_max_px, scaled_px)

    def _outside_light_probe(self) -> OutsideLightProbe:
        """Return the outside-light probe the final correlation pass runs."""
        return OutsideLightProbe(
            margin_px=self.tuning.outside_light_margin_px,
            sky_band_px=self.tuning.outside_light_sky_band_px,
        )

    @staticmethod
    def _max_body_extent_px(features: list[NavFeature]) -> float:
        """Return the largest ext-FOV bbox extent across the consumed features.

        Used both as the diameter that scales the consistency cap and as the
        silhouette-model-error size in the reported covariance.

        Parameters:
            features: Consumed BODY_DISC features.

        Returns:
            The largest ``max(v_extent, u_extent)`` in pixels, or ``0.0`` when
            ``features`` is empty.
        """
        max_extent_px = 0
        for feature in features:
            v_min, u_min, v_max, u_max = feature.geometry.bbox_extfov_vu
            max_extent_px = max(max_extent_px, v_max - v_min, u_max - u_min)
        return float(max_extent_px)


class _DiscConfidenceContext:
    """Adapter binding ``BodyDiscDiagnostics`` plus ``at_edge`` / ``spurious``.

    The shared :func:`evaluate_sigmoid_combination` helper accepts any
    object whose attributes match the spec's term names.  ``at_edge`` and
    ``spurious`` are not part of ``BodyDiscDiagnostics`` (they live on
    ``NavTechniqueResult``) so this small adapter exposes both alongside
    the diagnostic fields the spec consumes.
    """

    def __init__(self, *, at_edge: bool, spurious: bool, diagnostics: BodyDiscDiagnostics) -> None:
        self.at_edge = at_edge
        self.spurious = spurious
        self.ncc_peak = diagnostics.ncc_peak
        self.peak_to_runner_up_ratio = diagnostics.peak_to_runner_up_ratio
        self.consistency_px = diagnostics.consistency_px
        self.consistency_ratio = diagnostics.consistency_ratio
        self.used_gradient = diagnostics.used_gradient
        self.body_count = float(diagnostics.body_count)
