"""Shared base class for body navigation models.

``NavModelBodyBase`` carries the limb-mask helper and the body-label
annotation pipeline shared between every concrete body NavModel.  It is
abstract -- a registered subclass inherits the helpers and supplies
the per-image rendering.

Anti-aliasing math lives separately in
``spindoctor.nav_model.rings.ring_math.compute_antialiasing``; helpers here are
strictly observation-aware (image shape, font config, label-placement
heuristics).
"""

import math
from statistics import NormalDist
from typing import TYPE_CHECKING, cast

import numpy as np
import numpy.typing as npt
import scipy.ndimage as ndimage
from scipy import signal

from spindoctor.annotation import (
    TEXTINFO_BOTTOM_ARROW,
    TEXTINFO_LEFT_ARROW,
    TEXTINFO_RIGHT_ARROW,
    TEXTINFO_TOP_ARROW,
    Annotation,
    Annotations,
    AnnotationTextInfo,
    TextLocInfo,
)
from spindoctor.feature.feature import NavFeature, NavReliabilityBreakdown
from spindoctor.feature.feature_type import NavFeatureType
from spindoctor.feature.flags import BodyBlobFlags
from spindoctor.feature.geometry import BodyBlobGeometry
from spindoctor.nav_model.body_shape import BodyShape
from spindoctor.support.filters import NavFilterKind, NavFilterSpec
from spindoctor.support.image import shift_array
from spindoctor.support.noise_estimate import NOISE_CLIP_SIGMA, estimate_background_and_sky_sigma
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType

from .nav_model import NavModel

if TYPE_CHECKING:  # pragma: no cover - typing-only import
    from spindoctor.nav_orchestrator.nav_context import NavContext

__all__ = ['BODY_BLOB_MIN_DIAMETER_PX', 'NavModelBodyBase']


BODY_BLOB_MIN_DIAMETER_PX: float = 5.0
"""Minimum predicted disc diameter (px) at which BODY_BLOB is emitted.

Below this the silhouette covers so few pixels (< ~20) that the
brightness-weighted centroid is dominated by the PSF and per-pixel
noise rather than the body's position.  The floor admits the
operator-curated ``below_resolution_body`` exemplars (a 6 px Enceladus
whose sidecar requires ``BodyBlobNav`` to run); on the sim calibration
campaign the 5-8 px band recovers planted offsets to under 0.15 px
with well-calibrated 2-sigma coverage, so precision above the floor is the
covariance's and the confidence formula's job, not the emission
gate's.  The per-body shape table can override this floor upward for
known difficult bodies (gas giants use 20).
"""


_SUB_SOLAR_MIN_OFFSET_PX: float = 0.5
"""Minimum lit-centroid offset (px) for a meaningful sub-solar direction.

Below this the body is near full phase, the lit and geometric centroids
coincide to within pixel noise, and the direction toward the bright limb
is undefined; the BODY_BLOB feature then carries ``(0.0, 0.0)`` and
BodyBlobNav falls back to the filled-disc coarse template.
"""


_BLOB_DETECTION_SNR_MIDPOINT: float = 3.0
"""Detection SNR at which the blob reliability's SNR term crosses 0.5.

Matches ``BodyBlobNav``'s 3-sigma lit-pixel threshold: pixels below
``background + 3 * sky_sigma`` never contribute to the centroid moment,
so a body whose brightest expected pixels sit at that level is at the
technique's own usability boundary.  A detection SNR of 0 (nothing above
the noise order-statistics in the search window) lands the term at
``sigmoid(-3) ~ 0.05``, decisively below the 0.20 reliability gate for
any body size.
"""


_BLOB_EXTENT_MIDPOINT_PX: float = 4.0
"""Predicted diameter at which the blob reliability's extent term crosses 0.5.

Below the :data:`BODY_BLOB_MIN_DIAMETER_PX` emission floor.  The floor
already guarantees no undersized BODY_BLOB exists, so the extent term
must not re-gate at-floor bodies (with the midpoint at the floor itself
an at-floor body could never clear the 0.20 reliability gate: ``0.4 *
0.5 * snr_term < 0.2`` for every finite SNR).  Sitting the midpoint
just under the floor makes the term a mild near-floor discount that
asks a smaller body for a stronger detection (SNR ~4.4 at 5 px, ~3.3
at 8 px, ~3.1 at 20 px) rather than acting as a second size gate.
"""


_BLOB_EXTENT_SCALE_PX: float = 2.0
"""Sigmoid scale (px) of the blob reliability's extent term."""


_COUNT_SNAP_RTOL: float = 1.0e-9
"""Relative tolerance within which an effective lit-pixel count is taken as whole.

The counts come from FFT correlations, whose roundoff can leave a whole count a hair
below its integer.
"""


class NavModelBodyBase(NavModel):
    """Base class for body navigation models.

    Provides shared helpers to compute a limb mask, build the BODY_BLOB
    feature, and create annotations consistent across every concrete body
    model.

    The BODY_BLOB construction (``_build_blob_feature`` and its
    ``_phase_irregularity_factor`` / ``_lit_weighted_centroid_vu``
    helpers) lives here, in one implementation of the phase-and-irregularity
    calibration math.
    Subclasses populate the attributes the helpers read: ``_model_img``,
    ``_body_mask``, ``_predicted_center_vu``, ``_predicted_diameter_px``,
    ``_km_per_pixel_at_limb``, ``_subject_range_km``, ``_bbox_extfov_vu``,
    ``_overflow_fraction``, and ``_metadata['phase_angle_deg']``.  The
    BODY_BLOB gate on the silhouette overflow lives here too.
    """

    apply_limb_emission_gates: bool = True
    """Whether the LIMB_ARC emission rule applies; ``True`` by default.

    With the gates on, a body emits its LIMB_ARC only when the navigation emission rule
    allows it: the body is not a resolved ``highly_irregular`` shape, the lit limb keeps
    at least ``LIMB_ARC_MIN_VERTICES`` vertices, and the limb uncertainty is at most
    ``LIMB_ARC_MAX_UNCERTAINTY_PX``.  Measurement callers (the realism match) set this to
    ``False``: the silhouette geometry exists whether or not a limb fit would be
    reliable, so a model with the gates off skips that rule and emits the lit geometric
    limb whenever it has any vertex.  ``NavModelBody`` honors it.
    """

    _body_name: str
    """Upper-case name of the body this model is for.

    Declared without a default so a subclass that does not set it raises
    AttributeError at its first feature id instead of emitting a label no
    consumer can trace to a body.
    """

    _abstract = True

    _model_img: NDArrayFloatType | None
    _body_mask: NDArrayBoolType | None
    _predicted_center_vu: tuple[float, float]
    _predicted_diameter_px: float
    _km_per_pixel_at_limb: float
    _subject_range_km: float
    _bbox_extfov_vu: tuple[int, int, int, int]
    _overflow_fraction: float
    """Fraction of the whole predicted silhouette that falls outside the sensor."""

    def _blob_max_overflow_fraction(self) -> float:
        """Return the configured maximum overflow fraction for BODY_BLOB emission."""
        return self._config.sky.bodies.blob_max_overflow_fraction

    def _blob_overflow_ok(self) -> bool:
        """Return True when the silhouette overflow permits BODY_BLOB emission.

        The overflow fraction must be at or below the ``bodies`` configuration value
        ``blob_max_overflow_fraction``.  A NaN on either side withholds the blob.
        """
        return self._overflow_fraction <= self._blob_max_overflow_fraction()

    def _compute_limb_mask_from_body_mask(self, body_mask: NDArrayBoolType) -> NDArrayBoolType:
        """Compute limb mask as body pixels adjacent to at least one non-body neighbor."""
        neighbor = (
            shift_array(~body_mask, (-1, 0))
            | shift_array(~body_mask, (1, 0))
            | shift_array(~body_mask, (0, -1))
            | shift_array(~body_mask, (0, 1))
        )
        return body_mask & neighbor

    def _blob_detection_snr(self, context: 'NavContext') -> float:
        """Measured per-pixel detection SNR for the body in its search window.

        Answers the question the reliability gate needs answered before
        any technique runs: *does the image contain body-scale signal
        above the noise floor anywhere the body could be?*  The body's
        true position differs from the prediction by the (unknown)
        pointing error, which is bounded by the extfov margins, so the
        search window is the predicted bbox expanded by those margins --
        the same capture range ``BodyBlobNav``'s coarse acquisition
        scans.

        The estimate is order-statistics based so it needs no photometric
        prediction (no albedo or flux calibration is available for
        bodies):

        1. For each offset within the margins at which some of the
           silhouette lands on read pixels, compute the model's
           *effective* lit pixel count ``N`` over the lit pixels read
           there -- the Kish effective sample size ``(sum w)^2 / sum(w^2)``
           of the rendered lit-pixel brightnesses -- how many image pixels
           carry the body's predicted flux.  Missing pixels and the
           exterior of the commanded window are what make the counts
           differ from one offset to the next.  For a uniform silhouette
           a count equals the plain lit count; for a high-phase Lambert
           crescent it concentrates on the bright core, so the
           near-terminator tail of barely-lit model pixels (whose real
           counterparts are routinely darker than the render predicts)
           does not drag the estimate into the sky population.
        2. For each count ``N``, take the median of the ``N`` brightest
           valid pixels in the search window, as sigmas above the frame
           background (the shared iterative sky estimate,
           :func:`~spindoctor.support.noise_estimate.estimate_background_and_sky_sigma`).
        3. Subtract the level pure noise would produce -- the expected
           median of the top ``N`` of ``M`` Gaussian draws, i.e. the
           normal quantile at ``1 - N / (2 M)`` -- so an empty window
           scores ~0 instead of inheriting the selection bias of taking
           a maximum over many pixels.  The score is the largest excess
           over the counts.

        If the body is present and detectable its lit pixels dominate the
        top-``N`` population and the excess is the body's per-pixel SNR;
        if nothing is there the top-``N`` median sits at the noise
        quantile and the excess is ~0.  Other bright content in the
        window (a ring, another body) can only raise the score -- a
        false *admit* is cheap because the technique's own spurious
        checks run downstream, while the false *veto* of a small bright
        body is exactly the failure this estimator replaces.  A body
        large relative to the frame pushes the background estimate up
        toward its own brightness and scores low, consistent with the
        technique's centroid, whose lit-pixel threshold fails the same
        way; frame-filling bodies are limb / disc territory.

        Parameters:
            context: Per-image ``NavContext`` carrying the extended-FOV
                image, validity masks, and the global noise sigma.

        Returns:
            Detection SNR in sigmas, >= 0.  0.0 when the model has no
            lit pixels, when no offset within the margins puts a lit pixel
            on a read pixel, or when the search window has no valid pixels.
        """
        assert self._model_img is not None
        assert self._body_mask is not None
        image_ext = np.asarray(context.image_ext, np.float64)
        sensor_mask = np.asarray(context.sensor_mask_ext, bool)
        missing_mask = np.asarray(context.missing_data_mask_ext, bool)
        valid_mask = (
            sensor_mask
            & ~np.asarray(context.saturation_mask_ext, bool)
            & ~np.asarray(context.cosmic_ray_mask_ext, bool)
            & ~missing_mask
        )
        # The silhouette that could land on read pixels, whole: where the true body falls
        # depends on the pointing error, so it is cut to the pixels that were read at each
        # offset the margins allow (see ``_lit_pixel_counts``), not at the predicted place.
        # Saturated and cosmic-ray pixels are cut where predicted.
        lit_mask = (
            self._body_mask
            & (self._model_img > 0.0)
            & ~np.asarray(context.saturation_mask_ext, bool)
            & ~np.asarray(context.cosmic_ray_mask_ext, bool)
        )
        lit_model = np.where(lit_mask, np.asarray(self._model_img, np.float64), 0.0)
        lit_counts = self._lit_pixel_counts(lit_model, sensor_mask, missing_mask)
        if lit_counts.size == 0:
            return 0.0
        background, sky_sigma = estimate_background_and_sky_sigma(
            image_ext,
            valid_mask,
            noise_sigma=float(context.image_noise_sigma),
            clip_sigma=NOISE_CLIP_SIGMA,
        )
        v_min, u_min, v_max, u_max = self._bbox_extfov_vu
        margin_v = int(self._obs.extfov_margin_v)
        margin_u = int(self._obs.extfov_margin_u)
        v_lo = max(0, v_min - margin_v)
        u_lo = max(0, u_min - margin_u)
        v_hi = min(image_ext.shape[0], v_max + margin_v)
        u_hi = min(image_ext.shape[1], u_max + margin_u)
        if v_hi <= v_lo or u_hi <= u_lo:
            return 0.0
        window = image_ext[v_lo:v_hi, u_lo:u_hi]
        window_vals = window[valid_mask[v_lo:v_hi, u_lo:u_hi]]
        n_window = int(window_vals.size)
        if n_window == 0:
            return 0.0
        # The body's true place is unknown within the margins, and the lit pixels that
        # can be read differ from one place to the next.  Each place is scored with its
        # own count, the median of the brightest that many window pixels against the
        # median such a count would reach in pure noise, and the best place is the
        # score.  A count taken from another place would put sky pixels into the median
        # of a body that was wholly read at the place it is at.
        n_top_max = min(int(lit_counts.max()), n_window)
        top = np.partition(window_vals, n_window - n_top_max)[n_window - n_top_max :]
        top = np.sort(top)[::-1]
        normal = NormalDist()
        best = 0.0
        for n_lit in np.unique(np.minimum(lit_counts, n_window)):
            n_top = int(n_lit)
            # The median of the brightest n_top values, the two middle ones of the
            # descending run when n_top is even.
            median = 0.5 * (float(top[(n_top - 1) // 2]) + float(top[n_top // 2]))
            observed_sigma = (median - background) / sky_sigma
            # Median of the top n_top of n_window standard-normal draws is
            # (approximately) the quantile at 1 - n_top / (2 * n_window);
            # n_top == n_window gives quantile 0.5, i.e. no correction.
            null_sigma = normal.inv_cdf(1.0 - n_top / (2.0 * n_window))
            best = max(best, observed_sigma - null_sigma)
        return best

    def _lit_pixel_counts(
        self,
        lit_model: NDArrayFloatType,
        sensor_mask: NDArrayBoolType,
        missing_mask: NDArrayBoolType,
    ) -> npt.NDArray[np.int64]:
        """Return the effective counts of lit pixels that can land on read pixels.

        A pixel is read where it is on the sensor (inside the commanded window) and not
        missing.  The body's true position differs from the prediction by the pointing
        error, up to the extended-FOV margins, so neither a window edge nor lost pixels
        under the predicted silhouette hide the body: there is one count for each offset
        within the margins at which some of the silhouette lands on read pixels.  A count
        is ``(sum of the weights)**2 / (sum of their squares)`` over the lit pixels read
        at that offset, which is the number of equally bright pixels that carry the same
        flux.  A frame with every pixel of the field of view read, so with no window and
        nothing lost, has the one count of the silhouette's part on the sensor at the
        predicted position.

        Parameters:
            lit_model: The rendered brightness of the whole lit silhouette, zero elsewhere.
            sensor_mask: ``True`` on the sensor, inside the commanded window.
            missing_mask: ``True`` where a pixel is missing.

        Returns:
            The distinct counts, each at least 1; empty when no offset puts any lit
            pixel on a read pixel.
        """
        dv, du = self._obs.data_shape_vu
        if not missing_mask.any() and int(sensor_mask.sum()) >= dv * du:
            on_sensor = np.where(sensor_mask, lit_model, 0.0)
            weight_sum = float(on_sensor.sum())
            weight_sq_sum = float((on_sensor * on_sensor).sum())
            if weight_sq_sum <= 0.0:
                return np.zeros(0, dtype=np.int64)
            return np.array([max(1, int(weight_sum**2 / weight_sq_sum))], dtype=np.int64)
        rows, cols = np.nonzero(lit_model)
        if rows.size == 0:
            return np.zeros(0, dtype=np.int64)
        margin_v = int(self._obs.extfov_margin_v)
        margin_u = int(self._obs.extfov_margin_u)
        r0, r1 = int(rows.min()), int(rows.max()) + 1
        c0, c1 = int(cols.min()), int(cols.max()) + 1
        weights = lit_model[r0:r1, c0:c1]
        # The read pixels over the silhouette's box grown by the margins; beyond the array
        # nothing is read.
        read = np.zeros((r1 - r0 + 2 * margin_v, c1 - c0 + 2 * margin_u), dtype=np.float64)
        src_r0, src_r1 = max(0, r0 - margin_v), min(lit_model.shape[0], r1 + margin_v)
        src_c0, src_c1 = max(0, c0 - margin_u), min(lit_model.shape[1], c1 + margin_u)
        read[
            src_r0 - (r0 - margin_v) : src_r1 - (r0 - margin_v),
            src_c0 - (c0 - margin_u) : src_c1 - (c0 - margin_u),
        ] = (sensor_mask & ~missing_mask)[src_r0:src_r1, src_c0:src_c1]
        flux_read = signal.correlate(read, weights, mode='valid', method='fft')
        sq_read = signal.correlate(read, weights * weights, mode='valid', method='fft')
        # An offset counts where at least one lit pixel is read.  The number of such pixels is
        # an integer, so rounding the transform's output settles it without a floor that
        # scales with a maximum that is itself rounding noise when nothing overlaps.
        lit = (weights > 0.0).astype(np.float64)
        lit_read = signal.correlate(read, lit, mode='valid', method='fft')
        counted = np.rint(lit_read) >= 1.0
        if not counted.any():
            return np.zeros(0, dtype=np.int64)
        # The transform can put a whole count a hair below its integer; snap it up before
        # the truncation that takes a fractional count down.
        ratio = flux_read[counted] ** 2 / sq_read[counted]
        counts = np.maximum(1, np.floor(ratio * (1.0 + _COUNT_SNAP_RTOL)).astype(np.int64))
        return cast(npt.NDArray[np.int64], np.unique(counts))

    def _build_blob_feature(self, shape: BodyShape, *, context: 'NavContext') -> NavFeature:
        """Construct the BODY_BLOB feature.

        The reliability and centroid covariance are driven by the
        *measured* detection SNR (:meth:`_blob_detection_snr`), so a
        small body that is genuinely bright against the image noise is
        admitted by the orchestrator's reliability gate while a
        predicted body with no image signal anywhere in its search
        window is culled.

        Three phase-aware decisions live here:

        * **Lit-weighted predicted centroid.** At high phase the
          measured brightness centroid sits at the centroid of the lit
          hemisphere, not at the geometric body center.  Predicting the
          lit-weighted centroid up front means the navigation offset
          the technique recovers is just the spacecraft pointing error,
          not pointing error plus the systematic phase bias.  The
          weighted centroid is computed over ``_model_img *
          _body_mask`` (the rendered model already encodes the local
          incidence-driven brightness) and collapses to the geometric
          center at phase 0 where the model is uniform.
        * **Inflated centroid covariance.** The lit-weighted centroid
          assumes a body of *known* rotational orientation; the same
          scene on an irregular body whose pose we do not know carries a
          residual centroid bias the ellipsoidal model cannot remove.
          The bias scales with the shape's RMS departure from an
          ellipsoid (in km) and with how much of the body the lit
          hemisphere fails to sample (``1 + 2 * sin^2(phase / 2)`` runs
          from 1 at full-phase to 3 at full crescent).  This
          irregularity sigma is added to the photon-noise-limited
          centroid sigma in quadrature so the joint-fit covariance
          reflects both terms.
        * **``phase_irregularity_factor`` on the flags.** Surfaces the
          dimensionless ``sin(phase/2) * residual / radius`` so the
          BLOB confidence formula can down-weight irregular high-phase
          blobs without the technique having to recompute it.
        """
        assert self._model_img is not None
        assert self._body_mask is not None
        snr = self._blob_detection_snr(context)
        sigma_centroid = self._predicted_diameter_px / (
            2.0 * math.sqrt(max(int(self._body_mask.sum()), 1)) * max(snr, 1e-6)
        )
        phase_angle_deg = self._clamped_phase_angle_deg()
        phase_irregularity_factor = self._phase_irregularity_factor(shape, phase_angle_deg)
        sigma_irregular_px = self._shape_sigma_px(shape)
        sigma_total_px = math.sqrt(sigma_centroid * sigma_centroid + sigma_irregular_px**2)
        cov = (sigma_total_px * sigma_total_px) * np.eye(2, dtype=np.float64)
        predicted_center_vu = self._lit_weighted_centroid_vu()
        sub_solar_dir_vu = self._sub_solar_dir_vu(predicted_center_vu)
        body_name = self._body_name
        return NavFeature(
            feature_id=f'body_blob:{body_name}',
            feature_type=NavFeatureType.BODY_BLOB,
            source_model=self.name,
            geometry=BodyBlobGeometry(
                predicted_center_vu=predicted_center_vu,
                bbox_extfov_vu=self._bbox_extfov_vu,
                predicted_diameter_px=self._predicted_diameter_px,
            ),
            subject_range_km=self._subject_range_km,
            position_cov_px=cov,
            intensity_sigma_rel=0.0,
            preferred_filter=NavFilterSpec(kind=NavFilterKind.NONE),
            reliability=_blob_reliability(snr=snr, diameter_px=self._predicted_diameter_px),
            reliability_reasons=NavReliabilityBreakdown(
                blob_snr=min(1.0, snr / 10.0),
                blob_extent_px=min(1.0, self._predicted_diameter_px / 30.0),
            ),
            usable_types=frozenset({NavFeatureType.BODY_BLOB}),
            flags=BodyBlobFlags(
                body_name=body_name,
                predicted_diameter_px=self._predicted_diameter_px,
                phase_angle_deg=phase_angle_deg,
                phase_irregularity_factor=phase_irregularity_factor,
                sub_solar_dir_vu=sub_solar_dir_vu,
            ),
        )

    def _clamped_phase_angle_deg(self) -> float:
        """Return the frame's phase angle in degrees, clamped to [0, 180].

        Returns:
            The metadata's ``phase_angle_deg`` limited to [0, 180], or 0 when it is missing
            or not finite.
        """
        phase_angle_deg = float(self._metadata.get('phase_angle_deg', 0.0))
        if not math.isfinite(phase_angle_deg):
            return 0.0
        return max(0.0, min(180.0, phase_angle_deg))

    def _shape_sigma_px(self, shape: BodyShape) -> float:
        """Return how far the body's departure from its ellipsoid can move its center, in px.

        The phase-and-irregularity factor times the body's predicted radius in pixels.  The
        factor comes from the shape entry's ellipsoid residual and the phase angle.  The
        blob and the disc both locate the whole silhouette, so both carry this term.

        Parameters:
            shape: The body's shape entry.

        Returns:
            The one-axis sigma in pixels.
        """
        factor = self._phase_irregularity_factor(shape, self._clamped_phase_angle_deg())
        return factor * (self._predicted_diameter_px / 2.0)

    def _phase_irregularity_factor(self, shape: BodyShape, phase_angle_deg: float) -> float:
        """Return the dimensionless phase-and-irregularity coupling.

        Computed as ``(ellipsoid_rms_residual_km / body_radius_km) *
        (1 + 2 * sin^2(phase / 2))``.  Two physical effects compose:

        * The ``residual / radius`` ratio is the *fractional* shape
          uncertainty of the body relative to its ellipsoidal model.
          For a regular Mimas (residual ~ 1 km, radius ~ 200 km)
          this is ~ 0.005; for irregular Hyperion / Phoebe (residual
          ~ 10 km, radius ~ 100-135 km) it is ~ 0.07-0.10.
        * The ``1 + 2 * sin^2(phase / 2)`` factor captures the
          orientation-uncertainty bound.  At phase 0 the entire
          hemisphere is lit and the factor is ``1`` -- we still do
          not know the body's rotational orientation so a full
          ``residual_km``-scale centroid bias is in play even at
          full phase.  At phase 90 the factor is ``2`` because only
          half the body is lit and the dark side could be hiding an
          equal amount of shape irregularity.  At phase 180 the
          factor is ``3`` since only the crescent is lit, leaving
          most of the body's irregularity hidden.

        ``body_radius_km`` is derived from the predicted disc geometry
        rather than from a separate static-data lookup so a body
        absent from the YAML or hard-coded shape table still gets a
        meaningful factor (the residual itself falls back to
        ``DEFAULT_BODY_SHAPE`` upstream).
        """
        if self._predicted_diameter_px <= 0.0 or self._km_per_pixel_at_limb <= 0.0:
            return 0.0
        body_radius_km = self._km_per_pixel_at_limb * (self._predicted_diameter_px / 2.0)
        if body_radius_km <= 0.0:
            return 0.0
        sin_half_phase = math.sin(math.radians(phase_angle_deg) / 2.0)
        phase_factor = 1.0 + 2.0 * sin_half_phase * sin_half_phase
        residual_fraction = shape.ellipsoid_rms_residual_km / body_radius_km
        return float(max(0.0, residual_fraction * phase_factor))

    def _lit_weighted_centroid_vu(self) -> tuple[float, float]:
        """Return the brightness-weighted centroid of the rendered body.

        Falls back to the geometric center when the model is empty or
        the body mask is all-False (degenerate render).  The moment is
        taken over array indices, so the centroid is extfov pixel
        centric -- the system ``_predicted_center_vu`` is in, which is
        what lets the two be differenced and what the BLOB feature's
        consumer measures its own centroid in.
        """
        assert self._model_img is not None
        assert self._body_mask is not None
        weights = np.where(self._body_mask, self._model_img, 0.0)
        total = float(weights.sum())
        if total <= 0.0:
            return self._predicted_center_vu
        v_indices, u_indices = np.indices(weights.shape, dtype=np.float64)
        lit_v = float((weights * v_indices).sum() / total)
        lit_u = float((weights * u_indices).sum() / total)
        return (lit_v, lit_u)

    def _sub_solar_dir_vu(self, lit_centroid_vu: tuple[float, float]) -> tuple[float, float]:
        """Return the unit image-plane direction toward the bright limb.

        The brightness-weighted centroid of a partially-lit body sits between
        the geometric center and the bright limb, so the vector from the
        geometric center (``_predicted_center_vu``) to the lit centroid points
        along the projected body-to-Sun direction.  ``BodyBlobNav`` orients its
        phase-aware coarse template along this direction (a filled disc cannot
        match a high-phase crescent).  At low phase the two centroids nearly
        coincide and the direction is meaningless, so it collapses to
        ``(0.0, 0.0)``; the technique uses the disc template there and never
        consults the direction.

        Both ends of the difference are extfov pixel centric, so the
        offset between them is the physical one and nothing survives of
        where the whole numbers fall.

        Parameters:
            lit_centroid_vu: The brightness-weighted centroid (the value
                stored as the feature's predicted center), in the same extfov
                pixel centric coordinates as ``_predicted_center_vu``.

        Returns:
            Unit ``(v, u)`` direction toward the bright limb, or
            ``(0.0, 0.0)`` when the lit centroid is within
            :data:`_SUB_SOLAR_MIN_OFFSET_PX` of the geometric center.
        """
        dv = lit_centroid_vu[0] - self._predicted_center_vu[0]
        du = lit_centroid_vu[1] - self._predicted_center_vu[1]
        norm = math.hypot(dv, du)
        if norm < _SUB_SOLAR_MIN_OFFSET_PX:
            return (0.0, 0.0)
        return (dv / norm, du / norm)

    def _create_annotations(
        self,
        u_center: int,
        v_center: int,
        model: NDArrayFloatType,
        limb_mask: NDArrayBoolType,
        body_mask: NDArrayBoolType,
    ) -> Annotations:
        """Creates annotation objects for labeling the body in visualizations.

        This is functionally equivalent to the implementation used by the
        normal body model, so annotation behavior is consistent across models.
        """
        obs = self._obs
        body_name = self._body_name
        body_config = self._config.sky.bodies

        text_loc: list[TextLocInfo] = []
        v_center_extfov = v_center + obs.extfov_margin_v
        u_center_extfov = u_center + obs.extfov_margin_u

        v_center_extfov_clipped = np.clip(v_center_extfov, 0, body_mask.shape[0] - 1)
        u_center_extfov_clipped = np.clip(u_center_extfov, 0, body_mask.shape[1] - 1)
        if not body_mask[v_center_extfov_clipped].any():
            body_mask_u_min = 0
            body_mask_u_max = body_mask.shape[1] - 1
        else:
            body_mask_u_min = int(np.argmax(body_mask[v_center_extfov_clipped]))
            body_mask_u_max = int(
                body_mask.shape[1] - np.argmax(body_mask[v_center_extfov_clipped, ::-1]) - 1
            )
        body_mask_v_min = int(np.argmax(body_mask[:, u_center_extfov_clipped]))
        body_mask_v_max = int(
            body_mask.shape[0] - np.argmax(body_mask[::-1, u_center_extfov_clipped]) - 1
        )
        body_mask_u_ctr = (body_mask_u_min + body_mask_u_max) // 2
        body_mask_v_ctr = (body_mask_v_min + body_mask_v_max) // 2

        # Scan around center to place labels on limb
        for orig_dist in range(0, max(body_mask_v_ctr - body_mask_v_min, body_config.label_scan_v)):
            for neg in [-1, 1]:
                dist = orig_dist * neg
                v = body_mask_v_ctr + dist
                if not 0 <= v < body_mask.shape[0]:
                    continue

                # Left side
                u = int(np.argmax(body_mask[v]))
                if u > 0:
                    angle = np.rad2deg(np.arctan2(v - v_center_extfov, u - u_center_extfov)) % 360
                    if 135 < angle < 225:  # Left side
                        text_loc.append(
                            TextLocInfo(TEXTINFO_LEFT_ARROW, v, u - body_config.label_horiz_gap)
                        )
                    elif angle >= 225:  # Top side
                        text_loc.append(
                            TextLocInfo(TEXTINFO_TOP_ARROW, v - body_config.label_vert_gap, u)
                        )
                    else:  # Bottom side
                        text_loc.append(
                            TextLocInfo(TEXTINFO_BOTTOM_ARROW, v + body_config.label_vert_gap, u)
                        )

                # Right side
                u = body_mask.shape[1] - int(np.argmax(body_mask[v, ::-1])) - 1
                if u < body_mask.shape[1] - 1:
                    angle = np.rad2deg(np.arctan2(v - v_center_extfov, u - u_center_extfov)) % 360
                    if angle > 315 or angle < 45:  # Right side
                        text_loc.append(
                            TextLocInfo(TEXTINFO_RIGHT_ARROW, v, u + body_config.label_horiz_gap)
                        )
                    elif angle >= 225:  # Top side
                        text_loc.append(
                            TextLocInfo(TEXTINFO_TOP_ARROW, v - body_config.label_vert_gap, u)
                        )
                    else:  # Bottom side
                        text_loc.append(
                            TextLocInfo(TEXTINFO_BOTTOM_ARROW, v + body_config.label_vert_gap, u)
                        )

                if orig_dist == 0:
                    text_loc.append(
                        TextLocInfo(
                            TEXTINFO_TOP_ARROW,
                            body_mask_v_min - body_config.label_vert_gap,
                            body_mask_u_ctr,
                        )
                    )
                    text_loc.append(
                        TextLocInfo(
                            TEXTINFO_BOTTOM_ARROW,
                            body_mask_v_max + body_config.label_vert_gap,
                            body_mask_u_ctr,
                        )
                    )
                    break

        # Coarse scan for additional candidates
        for v_orig_dist in range(0, body_mask_v_ctr - body_mask_v_min, body_config.label_grid_v):
            for v_neg in [-1, 1]:
                v_dist = v_orig_dist * v_neg
                v = body_mask_v_ctr + v_dist
                if not 0 <= v < body_mask.shape[0]:
                    continue
                for u_orig_dist in range(
                    0, body_mask_u_ctr - body_mask_u_min, body_config.label_grid_u
                ):
                    for u_neg in [-1, 1]:
                        u_dist = u_orig_dist * u_neg
                        u = body_mask_u_ctr + u_dist
                        if not 0 <= u < body_mask.shape[1]:
                            continue
                        if not body_mask[v, u]:
                            continue
                        if u < model.shape[1] // 2:
                            text_loc.append(TextLocInfo(TEXTINFO_LEFT_ARROW, v, u))
                        else:
                            text_loc.append(TextLocInfo(TEXTINFO_RIGHT_ARROW, v, u))
                if v_orig_dist == 0:
                    break

        text_info = AnnotationTextInfo(
            body_name,
            text_loc=text_loc,
            ref_vu=None,
            font=body_config.label_font,
            font_size=body_config.label_font_size,
            color=body_config.label_font_color,
        )

        text_avoid_mask = ndimage.maximum_filter(body_mask, body_config.label_mask_enlarge)

        annotation = Annotation(
            obs,
            limb_mask,
            body_config.label_limb_color,
            thicken_overlay=body_config.outline_thicken,
            avoid_mask=text_avoid_mask,
            text_info=text_info,
            config=self._config,
        )

        annotations = Annotations()
        annotations.add_annotations(annotation)
        return annotations


def _blob_reliability(*, snr: float, diameter_px: float) -> float:
    """Reliability of BODY_BLOB per the design (cap at 0.4).

    ``snr`` is the measured detection SNR from
    ``NavModelBodyBase._blob_detection_snr``.  Its sigmoid is centered
    at :data:`_BLOB_DETECTION_SNR_MIDPOINT` (the technique's own
    lit-pixel threshold) so a window with no signal above the noise
    order-statistics scores ~0.02 (gated for any body size) while a
    clearly detected body saturates the term.  The extent sigmoid
    (midpoint :data:`_BLOB_EXTENT_MIDPOINT_PX`, below the
    :data:`BODY_BLOB_MIN_DIAMETER_PX` emission floor) applies a mild
    near-floor discount; detection is the primary discriminator against
    the reliability gate's 0.20 threshold, which the combination crosses
    at SNR ~3.0 for a 20 px body up to ~4.4 at the 5 px floor.
    """
    snr_term = _sigmoid(snr - _BLOB_DETECTION_SNR_MIDPOINT)
    extent_term = _sigmoid((diameter_px - _BLOB_EXTENT_MIDPOINT_PX) / _BLOB_EXTENT_SCALE_PX)
    return float(snr_term * extent_term * 0.4)


def _sigmoid(x: float) -> float:
    """Logistic sigmoid (numerically safe)."""
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)
