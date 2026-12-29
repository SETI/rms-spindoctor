"""``StarFieldFromCatalogNav`` -- multi-star RANSAC pattern matcher.

The technique is the long-pole prior-free star fit: it makes no assumption
about which detection corresponds to which catalog star, and recovers a
2-D translation purely from the *geometry* of bright sources in the image
matched against the predicted catalog field.

Algorithm -- four sub-pieces:

1. **Source detection.**  The image is matched-filtered against a
   small Gaussian PSF kernel; pixels that are local maxima above
   ``detection_sigma * image_noise_sigma`` are accepted; a brightness-
   weighted centroid pins each peak's sub-pixel position.  The
   brightest ``max_sources`` survivors (default 30) feed the matcher.
2. **Triplet hashing.**  For every unordered triplet of detected
   sources ``{A, B, C}`` the hash ``(d_AB / d_AC, d_BC / d_AC, ∠BAC)``
   is computed.  The vertex order is canonicalised by triangle geometry
   -- ``A`` sits opposite the longest side, ``B`` opposite the next,
   ``C`` opposite the shortest -- which is the same physical labeling
   for a triangle and any translated, rotated, or uniformly scaled copy.
   The same hash is computed for catalog triplets.  The hash is
   similarity-invariant -- translation, rotation, and uniform scale all
   leave it unchanged -- so the matcher recovers correspondences without
   already knowing the offset.  A purely geometric canonical order is
   used rather than a brightness order because brightness ties on
   equal-magnitude fields, where a brightness-keyed order would flip the
   labeling between the detection and catalog sides run to run and under
   image rotation.
3. **RANSAC.**  Each (detection-triplet, catalog-triplet) candidate is
   scored by counting detection-to-catalog inliers under the
   translation it implies.  Candidates are iterated in deterministic
   order -- sorted first by hash distance ascending, then by sorted
   ``(idx_A, idx_B, idx_C)`` ascending -- so the matcher's choice of
   winner is fully reproducible (Cardinal Principle 3, Part 3
   §"Determinism in RANSAC").
4. **Verification.**  With the best transform's inlier set, the
   technique refits the translation by Tukey-biweight-reweighted
   least squares; the per-axis variance of the surviving residuals
   becomes the reported covariance.

When the camera's turn is fitted (``fit_camera_rotation``), a turn moves
stars far from the boresight by more than the inlier tolerance, so no
stage tests a shift alone: the agreement cohort scans turns up to
``max_rotation_deg``, each triplet candidate proposes the rigid fit of
its three stars, the wide-offset seeds rest on two anchor pairings, and
every candidate whose turn reaches ``max_rotation_deg`` is passed over.
The verification step then fits a turn and a shift together.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Protocol, cast, runtime_checkable

import numpy as np
from scipy.ndimage import maximum_filter
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.stats import poisson

from spindoctor.config import Config
from spindoctor.feature.feature import NavFeature
from spindoctor.feature.feature_type import NavFeatureType
from spindoctor.feature.flags import StarFlags
from spindoctor.nav_model.stars.detection import (
    centroid_fit_masked,
    masked_matched_filter_image,
    moment_follows_bleed,
)
from spindoctor.nav_technique._star_helpers import (
    SAME_SOURCE_PX,
    SimilarityFit,
    brightness_margin_mag,
    gaussian_psf_kernel,
    predicted_snr,
    predicted_vu,
    similarity_transform_fit,
    smear_length_px,
    usable_stars,
)
from spindoctor.nav_technique._star_isolation import (
    isolated_beside_bleed,
    isolated_response,
    isolation_radii,
)
from spindoctor.nav_technique.confidence import evaluate_sigmoid_combination
from spindoctor.nav_technique.diagnostics import StarFieldDiagnostics
from spindoctor.nav_technique.dt_fitting import DEFAULT_TUKEY_C, tukey_biweight_weights
from spindoctor.nav_technique.feasibility import NavFeasibilityReport
from spindoctor.nav_technique.nav_technique import (
    ROTATION_UNOBSERVABLE_VARIANCE,
    NavTechnique,
    boresight_extfov_vu,
    embed_rotation_unobservable,
    log_confidence_breakdown,
    search_window_for_obs,
    shift_about_pivot,
)
from spindoctor.nav_technique.technique_result import NavTechniqueResult
from spindoctor.nav_technique.technique_tuning import StarFieldTuning
from spindoctor.support.constants import PIXEL_CENTER_TO_CORNER_PX
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType, NDArrayIntType

if TYPE_CHECKING:  # pragma: no cover - typing-only import
    from psfmodel import PSF

    from spindoctor.nav_orchestrator.nav_context import NavContext

__all__ = ['StarFieldFromCatalogNav']


@runtime_checkable
class _StarPSFProvider(Protocol):
    """Structural type for an observation that can supply a star PSF model.

    The PSF-refinement step only needs ``star_psf()``; typing the obs against
    this Protocol (rather than the concrete ``ObsSnapshotInst``) keeps the
    technique decoupled from the obs class hierarchy and lets a lightweight
    test double opt into refinement just by exposing the one method.
    """

    def star_psf(self) -> PSF: ...


_COLLINEAR_REL_EPS: float = 1.0e-6
"""Relative tolerance for the collinear-triplet rejection in ``_triplet_hash``.

A triplet is treated as collinear (and rejected) when the magnitude of
its 2-D cross product falls below ``_COLLINEAR_REL_EPS * d_ab * d_ac``.
The dimensionless ratio survives uniform scaling of the input, so the
floor expresses "the smaller-angle deviation from a perfect line" in
the same way a relative-error tolerance does for floating-point
comparisons.  ``1e-6`` admits numerical jitter on near-degenerate
real-detection triplets while still catching the geometric
degeneracy.
"""


@dataclass(frozen=True)
class _DetectedSource:
    """Internal detection record produced by ``_detect_image_sources``.

    The technique uses only ``(v, u, peak_dn)``; richer DAOPHOT
    statistics (sharpness / roundness, saturation tag) are not needed
    for triplet matching and are therefore not surfaced.
    """

    v: float
    u: float
    peak_dn: float


@dataclass(frozen=True)
class _WideOffsetMatch:
    """Accepted wide-offset asterism lock (see ``_wide_offset_asterism_match``).

    Parameters:
        n_inliers: Number of detection-to-catalog inliers at the winning
            bright-anchor-seeded offset.
        correspondences: ``(det_idx, cat_idx)`` inlier pairs, detection-index
            ascending.
        offset: Winning ``(dv, du)`` translation.
        expectation: Expected number of chance locks of this inlier count,
            the false-lock significance the acceptance budget bounds.
        n_seeds: Number of distinct bright-anchor seed offsets evaluated (the
            multiple-testing trial count folded into ``expectation``).
        is_one_star: True for a single-bright-star wide-offset lock, False for
            an asterism (multi-inlier) lock; the ensemble caps a one-star lock's
            confidence.
    """

    n_inliers: int
    correspondences: list[tuple[int, int]]
    offset: tuple[float, float]
    expectation: float
    n_seeds: int
    is_one_star: bool


def _star_photometry_saturated(feature: NavFeature) -> bool:
    """Return the ``photometry_saturated`` flag off a STAR feature.

    True marks a bright star whose catalog magnitude is an untrusted lower
    bound (no reference-catalog match); such a star's brightness ordering is
    uncertain, so it is not used to anchor a wide-offset seed.  A feature
    whose flags are not STAR flags (so lack the field) yields ``False``.
    """
    flags = feature.flags
    return isinstance(flags, StarFlags) and flags.photometry_saturated


def _seen_at_some_offset(
    feature: NavFeature, read_mask_ext: NDArrayBoolType, margin_vu: tuple[int, int]
) -> bool:
    """Return whether some offset in the search window puts a star on a read pixel.

    A star whose predicted position, moved by every offset up to the extended-FOV
    margin, lands only on missing pixels or padding cannot be seen at all, so it can be
    neither an anchor nor an inlier.

    Parameters:
        feature: The STAR feature.
        read_mask_ext: ``True`` where a sensor pixel was read (not missing).
        margin_vu: The ``(margin_v, margin_u)`` search window in pixels.

    Returns:
        True when the window around the predicted pixel holds a read pixel.
    """
    v, u = predicted_vu(feature)
    v_pix, u_pix = round(v), round(u)
    h, w = read_mask_ext.shape
    v_lo, v_hi = max(v_pix - margin_vu[0], 0), max(min(v_pix + margin_vu[0] + 1, h), 0)
    u_lo, u_hi = max(u_pix - margin_vu[1], 0), max(min(u_pix + margin_vu[1] + 1, w), 0)
    return bool(read_mask_ext[v_lo:v_hi, u_lo:u_hi].any())


def _predicted_on_missing(feature: NavFeature, missing_mask_ext: NDArrayBoolType) -> bool:
    """Return whether a star's predicted pixel is a missing pixel.

    Parameters:
        feature: The STAR feature.
        missing_mask_ext: ``True`` where a sensor pixel is missing.

    Returns:
        True when the predicted pixel lies in the image and is missing.
    """
    v, u = predicted_vu(feature)
    v_pix, u_pix = round(v), round(u)
    h, w = missing_mask_ext.shape
    return 0 <= v_pix < h and 0 <= u_pix < w and bool(missing_mask_ext[v_pix, u_pix])


def _binomial_upper_tail(n_trials: int, p_success: float, k_min: int) -> float:
    """Return ``P(X >= k_min)`` for ``X ~ Binomial(n_trials, p_success)``.

    Summed exactly over the upper tail; the counts here (a dozen-odd
    catalog stars) keep the sum tiny, so no normal / Poisson approximation
    is needed.

    Parameters:
        n_trials: Number of Bernoulli trials (``>= 0``).
        p_success: Per-trial success probability, clamped to ``[0, 1]``.
        k_min: Lower bound of the tail.

    Returns:
        The upper-tail probability in ``[0, 1]``.
    """
    if k_min <= 0:
        return 1.0
    if k_min > n_trials:
        return 0.0
    p = min(max(p_success, 0.0), 1.0)
    q = 1.0 - p
    tail = 0.0
    for k in range(k_min, n_trials + 1):
        tail += math.comb(n_trials, k) * (p**k) * (q ** (n_trials - k))
    return min(max(tail, 0.0), 1.0)


def _wide_offset_false_lock_expectation(
    *,
    n_inliers: int,
    n_seeds: int,
    n_anchor_inliers: int,
    n_catalog: int,
    n_detected: int,
    tolerance_px: float,
    image_area_px2: float,
) -> float:
    """Expected number of chance wide-offset locks reaching ``n_inliers``.

    Under the null that the ``n_detected`` detections are scattered
    uniformly over the image, a single catalog star coincides with some
    detection within ``tolerance_px`` of a fixed offset with probability
    ``p = n_detected * pi * tolerance_px**2 / image_area_px2``.  Each
    bright-anchor seed contributes ``n_anchor_inliers`` guaranteed inliers
    (its anchor pairs: one for a shift, two for a turn and a shift) plus
    ``Binomial(n_catalog - n_anchor_inliers, p)`` chance inliers among the
    remaining catalog stars, so a seed reaches ``n_inliers`` total with
    probability ``P(Binom(n_catalog - n_anchor_inliers, p) >= n_inliers -
    n_anchor_inliers)``.  Multiplying by the ``n_seeds`` distinct seeds
    gives the expected count of chance locks -- the quantity the acceptance
    budget bounds.

    This is what lets a sparse field lock on three inliers where the
    triplet RANSAC needs six: the RANSAC evaluates thousands of triplet
    seeds, so three inliers (a seed triangle plus zero corroboration) are
    routinely reachable by chance; restricting to a handful of
    brightness-anchored seeds collapses the trial count so the same three
    inliers become statistically decisive.

    Parameters:
        n_inliers: Inlier count of the candidate lock.
        n_seeds: Number of distinct bright-anchor seeds evaluated.
        n_anchor_inliers: Number of anchor pairs each seed rests on, 1 or 2.
        n_catalog: Number of predicted catalog stars.
        n_detected: Number of detected image sources.
        tolerance_px: Inlier match radius in pixels.
        image_area_px2: Area in square pixels of the pixels that the sensor read, where the
            detections fall (detection density denominator).

    Returns:
        Expected number of chance locks of at least ``n_inliers`` inliers;
        zero when ``n_catalog`` is no more than ``n_anchor_inliers``.
    """
    if n_inliers <= 0 or n_seeds <= 0 or n_catalog <= n_anchor_inliers or image_area_px2 <= 0.0:
        return 0.0
    p_star = n_detected * math.pi * tolerance_px * tolerance_px / image_area_px2
    tail = _binomial_upper_tail(n_catalog - n_anchor_inliers, p_star, n_inliers - n_anchor_inliers)
    return float(n_seeds) * tail


def _detect_image_sources(
    image: NDArrayFloatType,
    *,
    image_noise_sigma: float,
    sigma_px: float,
    detection_sigma: float,
    centroid_box_half_px: int,
    isolation_inner_px: int,
    isolation_outer_px: int,
    isolation_max_ratio: float,
    isolation_min_valid_fraction: float,
    min_energy_fraction: float,
    saturated_mask: NDArrayBoolType | None,
    missing_mask: NDArrayBoolType,
) -> list[_DetectedSource]:
    """Detect isolated point sources in ``image``, brightest first.

    Four-stage pipeline:

    1. Matched-filter the image against a Gaussian kernel sized by
       ``sigma_px``; the response peak amplitude at each pixel is the
       maximum-likelihood signal estimate at that location.  The response reads only
       the pixels ``missing_mask`` leaves read, with the kernel re-centered over them
       (:func:`~spindoctor.nav_model.stars.detection.masked_matched_filter_image`); it
       is ``-inf``, so no candidate, where under ``min_energy_fraction`` of the
       kernel's energy is read or its core is not.
    2. Find pixels that are local maxima within a
       ``(2 * centroid_box_half_px + 1)`` window AND clear
       ``detection_sigma * image_noise_sigma``.
    3. Keep only *isolated* peaks.  Over an annulus of radii
       ``[isolation_inner_px, isolation_outer_px]`` around the peak, the
       brightest response may exceed the annulus mean by less than
       ``isolation_max_ratio`` of the peak's own height above that mean.  A
       point source falls to the background well inside the annulus, so its
       annulus is flat; a ridge along a ring or a limb crosses the annulus and
       lifts its maximum to nearly the peak.  Without this, every pixel along a
       bright ring is a local maximum brighter than any star, and the
       ``max_sources`` brightest detections are all ring.  The annulus is judged over
       its valid response pixels, and a peak with under ``isolation_min_valid_fraction``
       of its annulus valid is not isolated.  A saturated peak that fails is judged again
       with the pixels of its own bleed (the saturated run through its core, grown by
       ``centroid_box_half_px``) left out of the annulus
       (:func:`~spindoctor.nav_technique._star_isolation.isolated_beside_bleed`).
    4. For each surviving peak, fit a brightness-weighted moment in a
       small box around the peak to pull a sub-pixel centroid.  A box that
       holds a saturated pixel (``saturated_mask``) or a lost pixel (``missing_mask``) is
       centered instead by the fit of
       :func:`~spindoctor.nav_model.stars.detection.centroid_fit_masked`, which fits the
       pixels that were read and bounds the fit below at the clipped ones.  A saturated
       box the fit does not center keeps the moment, which sits at the middle of a bleed
       reaching as far past its core on each side.  A bleed or streak as long as the box
       that reaches farther past its core on one side, or has no core wider than the run
       (:func:`~spindoctor.nav_model.stars.detection.moment_follows_bleed`), is dropped,
       as a moment over it is pulled along it; so is a box with lost pixels and no
       saturated one, since a moment over its zero-filled pixels is pulled off the star.

    Detections are ranked by ``(peak_dn descending, v ascending,
    u ascending)``, a detection within ``SAME_SOURCE_PX`` of a brighter one is that
    source again and is dropped (a star whose core is unread is found from each side of
    the gap); :func:`_matcher_cohort` chooses those the matcher takes.

    Parameters:
        image: 2-D float input.
        image_noise_sigma: Robust per-pixel noise sigma in DN.
        sigma_px: PSF sigma in pixels for the matched-filter kernel.
        detection_sigma: Threshold multiplier on
            ``image_noise_sigma``.
        centroid_box_half_px: Half-width of the centroid box (and of
            the local-max window).
        isolation_inner_px: Inner radius of the isolation annulus (px).
        isolation_outer_px: Outer radius of the isolation annulus (px).
        isolation_max_ratio: Largest allowed ratio of the annulus maximum's
            excess over the annulus mean to the peak's excess over it.
        isolation_min_valid_fraction: Least fraction of the annulus that must hold a
            valid response.
        min_energy_fraction: Least fraction of the kernel's energy that the read pixels
            must carry for the response to be valid.
        saturated_mask: ``True`` where a pixel of ``image`` is saturated; ``None`` when
            none is.
        missing_mask: ``True`` where a pixel of ``image`` is unread; the response, the
            isolation test, the centroid fit and the background around a source leave
            those pixels out.

    Returns:
        List of ``_DetectedSource`` records, ordered by brightness
        descending.  May be empty when no peak clears the threshold.
    """
    kernel_size = 2 * centroid_box_half_px + 1
    kernel = gaussian_psf_kernel(sigma_px, size=kernel_size)
    response = masked_matched_filter_image(
        image, missing_mask, kernel=kernel, min_energy_fraction=min_energy_fraction
    )
    threshold = detection_sigma * image_noise_sigma
    local_max = maximum_filter(response, size=kernel_size, mode='constant', cval=-np.inf)
    peaks = (response == local_max) & (response > threshold)
    isolated = isolated_response(
        response,
        inner_px=isolation_inner_px,
        outer_px=isolation_outer_px,
        max_ratio=isolation_max_ratio,
        min_valid_fraction=isolation_min_valid_fraction,
    )
    candidate_mask = peaks & isolated
    if saturated_mask is not None:
        # A saturated peak that fails is tested again without its own bleed.
        for v_idx, u_idx in np.argwhere(peaks & ~isolated):
            if saturated_mask[max(0, v_idx - 1) : v_idx + 2, max(0, u_idx - 1) : u_idx + 2].any():
                candidate_mask[v_idx, u_idx] = isolated_beside_bleed(
                    response,
                    saturated_mask,
                    (int(v_idx), int(u_idx)),
                    inner_px=isolation_inner_px,
                    outer_px=isolation_outer_px,
                    max_ratio=isolation_max_ratio,
                    min_valid_fraction=isolation_min_valid_fraction,
                    margin_px=centroid_box_half_px,
                )
    h, w = image.shape
    out: list[_DetectedSource] = []
    for v_idx, u_idx in np.argwhere(candidate_mask):
        v_i = int(v_idx)
        u_i = int(u_idx)
        v_lo = max(0, v_i - centroid_box_half_px)
        u_lo = max(0, u_i - centroid_box_half_px)
        v_hi = min(h, v_i + centroid_box_half_px + 1)
        u_hi = min(w, u_i + centroid_box_half_px + 1)
        lost = missing_mask[v_lo:v_hi, u_lo:u_hi]
        box = np.where(lost, 0.0, image[v_lo:v_hi, u_lo:u_hi].astype(np.float64))
        clipped = None if saturated_mask is None else saturated_mask[v_lo:v_hi, u_lo:u_hi]
        if clipped is not None and not clipped.any():
            clipped = None
        if clipped is not None or lost.any():
            center = centroid_fit_masked(
                box,
                clipped,
                psf_sigma_px=sigma_px,
                ignored=lost,
                max_core_px=kernel_size,
            )
            if center is not None:
                peak = float(response[v_i, u_i])
                out.append(_DetectedSource(v=v_lo + center[0], u=u_lo + center[1], peak_dn=peak))
                continue
            if clipped is None or moment_follows_bleed(clipped, kernel_size):
                # Lost light cannot be recovered by a moment, nor can the pull of a bleed
                # that runs farther on one side of its core; a star whose fit fails is left
                # out rather than measured by one.  A bleed even on both sides has its
                # moment at its middle, the star.
                continue
        # The sky around the source is that of the pixels read, and a lost pixel weighs
        # nothing.  The response is valid only where the core is read, so the box holds
        # read pixels.
        bg = float(np.median(box[~lost]))
        weights = np.where(lost, 0.0, np.clip(box - bg, 0.0, None))
        total = float(weights.sum())
        if total <= 0.0:
            continue
        vs = np.arange(v_lo, v_hi, dtype=np.float64)
        us = np.arange(u_lo, u_hi, dtype=np.float64)
        cv = float(np.sum(vs[:, None] * weights) / total)
        cu = float(np.sum(us[None, :] * weights) / total)
        out.append(_DetectedSource(v=cv, u=cu, peak_dn=float(response[v_i, u_i])))
    out.sort(key=lambda s: (-s.peak_dn, s.v, s.u))
    # A star whose core pixels are unread has no valid response at its own peak, but has
    # one on each side of the gap, so two peaks can center the same star.  A centroid
    # within SAME_SOURCE_PX of a brighter one is that source again.
    # Walking in brightness order, a source not yet suppressed is kept and suppresses every
    # later source strictly closer than SAME_SOURCE_PX.
    if not out:
        return []
    tree = cKDTree(np.array([(source.v, source.u) for source in out], np.float64))
    suppressed = np.zeros(len(out), bool)
    distinct: list[_DetectedSource] = []
    for i, source in enumerate(out):
        if suppressed[i]:
            continue
        distinct.append(source)
        for j in tree.query_ball_point((source.v, source.u), SAME_SOURCE_PX):
            if j > i and math.hypot(source.v - out[j].v, source.u - out[j].u) < SAME_SOURCE_PX:
                suppressed[j] = True
    return distinct


def _chance_agreement_floor(
    n_pairs: int, *, window_area_px2: float, tolerance_px: float, false_lock_budget: float
) -> int:
    """Return the fewest agreeing catalog stars that chance does not give a source.

    A pair is a detection inside a catalog star's search window, and its offset is the
    detection's position less the star's prediction.  Under the null that the detections
    fall uniformly over the frame, the pairs' offsets fall uniformly over the window, so
    the other offsets within ``tolerance_px`` of one pair's offset number
    ``Poisson(lam)`` with ``lam = (n_pairs - 1) * pi * tolerance_px**2 /
    window_area_px2``.  The floor is the smallest ``k`` of at least 2 for which the
    expected number of pairs with ``k - 1`` or more such neighbors,
    ``n_pairs * P(Poisson(lam) >= k - 1)``, is no more than ``false_lock_budget``.
    Counting pairs rather than distinct catalog stars makes the floor conservative.

    Parameters:
        n_pairs: The number of (detection, catalog star) pairs within the search window.
        window_area_px2: The area in square pixels of the window of offsets.
        tolerance_px: The radius in pixels within which two offsets agree.
        false_lock_budget: The largest expected number of pairs reaching the floor by
            chance.

    Returns:
        The floor, at least 2.
    """
    lam = max(n_pairs - 1, 0) * math.pi * tolerance_px * tolerance_px / window_area_px2
    k = 2
    while n_pairs * float(poisson.sf(k - 2, lam)) > false_lock_budget:
        k += 1
    return k


def _turned_about(
    points: NDArrayFloatType, rotation_rad: float, pivot_vu: tuple[float, float]
) -> NDArrayFloatType:
    """Return ``(N, 2)`` ``(v, u)`` points turned by an angle about a pivot.

    Parameters:
        points: The ``(N, 2)`` points.
        rotation_rad: The angle in radians, from ``+v`` toward ``+u``.
        pivot_vu: The ``(v, u)`` point that stays where it is.

    Returns:
        The turned points, ``pivot + R (points - pivot)``.
    """
    pivot = np.asarray(pivot_vu, np.float64)[None, :]
    turned = pivot + (points - pivot) @ _rotation(rotation_rad).T
    return cast(NDArrayFloatType, turned)


def _rotation(rotation_rad: float) -> NDArrayFloatType:
    """Return the ``(v, u)`` rotation matrix for an angle from ``+v`` toward ``+u``."""
    cos_t, sin_t = math.cos(rotation_rad), math.sin(rotation_rad)
    return np.array([[cos_t, -sin_t], [sin_t, cos_t]], np.float64)


def _agreement_angles(
    cat_points: NDArrayFloatType, max_rotation_rad: float, *, tolerance_px: float
) -> list[float]:
    """Return the turns of the catalog at which :func:`_matcher_cohort` counts agreement.

    The scan is even across ``+-max_rotation_rad`` and includes zero.  Its step is
    ``tolerance_px / (2 * r_max)``, with ``r_max`` the farthest catalog star from the
    catalog's centroid: two stars are at most ``2 * r_max`` apart, so a turn of half a
    step moves one of them by no more than half the tolerance against the other, and
    every turn in the range lies within that of a scanned angle.

    Parameters:
        cat_points: ``(N_cat, 2)`` predicted ``(v, u)`` positions of the catalog stars.
        max_rotation_rad: The largest turn in radians; zero or less scans zero alone.
        tolerance_px: The radius in pixels within which two offsets agree.

    Returns:
        The angles in radians, ascending.
    """
    if max_rotation_rad <= 0.0 or cat_points.shape[0] < 2:
        return [0.0]
    spread = cat_points - cat_points.mean(axis=0)[None, :]
    r_max = float(np.max(np.hypot(spread[:, 0], spread[:, 1])))
    if r_max <= 0.0:
        return [0.0]
    n_half = math.ceil(max_rotation_rad / (tolerance_px / (2.0 * r_max)))
    return [float(a) for a in np.linspace(-max_rotation_rad, max_rotation_rad, 2 * n_half + 1)]


def _translation_agreement(
    det_points: NDArrayFloatType,
    cat_points: NDArrayFloatType,
    *,
    margin_vu: tuple[int, int],
    tolerance_px: float,
) -> tuple[NDArrayIntType, int]:
    """Return each detection's agreement with the catalog under shifts alone.

    Each detection is paired with every catalog star in whose search window it lies, at
    the offset that would put the star on it.  A detection's agreement is the largest
    number of distinct catalog stars paired within ``tolerance_px`` of one of its offsets,
    itself included.

    Parameters:
        det_points: ``(N_det, 2)`` detection ``(v, u)`` positions.
        cat_points: ``(N_cat, 2)`` predicted ``(v, u)`` positions of the catalog stars.
        margin_vu: The ``(margin_v, margin_u)`` search window in pixels.
        tolerance_px: The radius in pixels within which two offsets agree.

    Returns:
        A tuple of the ``(N_det,)`` agreements and the number of pairs.
    """
    margin = np.asarray(margin_vu, np.float64)
    pair_det: list[int] = []
    pair_cat: list[int] = []
    pair_offsets: list[NDArrayFloatType] = []
    for j, cat_point in enumerate(cat_points):
        offsets = det_points - cat_point[None, :]
        inside = np.flatnonzero(np.all(np.abs(offsets) <= margin[None, :], axis=1))
        pair_det.extend(int(i) for i in inside)
        pair_cat.extend([j] * len(inside))
        pair_offsets.append(offsets[inside])
    agreement = np.zeros(det_points.shape[0], np.int64)
    if pair_det:
        offsets_arr = np.concatenate(pair_offsets)
        for k, near in enumerate(cKDTree(offsets_arr).query_ball_point(offsets_arr, tolerance_px)):
            n_agree = len({pair_cat[m] for m in near})
            agreement[pair_det[k]] = max(int(agreement[pair_det[k]]), n_agree)
    return agreement, len(pair_det)


def _matcher_cohort(
    detected: list[_DetectedSource],
    cat_points: NDArrayFloatType,
    *,
    margin_vu: tuple[int, int],
    tolerance_px: float,
    max_sources: int,
    false_lock_budget: float,
    smear_px: float,
    max_rotation_rad: float,
    pivot_vu: tuple[float, float],
) -> tuple[list[_DetectedSource], int]:
    """Return the detections the matcher takes and how many of them agree beyond chance.

    A raw frame's cosmic rays and hot pixels can outnumber and outshine its stars, and a
    hit whose charge spreads over a star's width has a star's shape, so the brightest
    ``max_sources`` detections may not include a single star.  What a hit cannot share is
    the stars' agreement with the catalog.  Each detection is paired with every catalog
    star in whose search window it lies, at the offset that would put the star on it; a
    detection's agreement is the largest number of distinct catalog stars paired within
    ``tolerance_px`` of one of its offsets, itself included.  At the true offset every
    detected catalog star agrees with every other, while a hit agrees only by chance.

    A detection whose agreement reaches :func:`_chance_agreement_floor` is taken first,
    most agreeing first and then brightest; the remaining places go to the brightest
    other detections.  With ``max_sources`` or fewer detections, or none agreeing beyond
    chance, the cohort is the brightest ``max_sources``.  Agreement is a pure-translation
    test with the tolerance of the matcher's inlier test, so it holds only for stars that
    are points at that tolerance.  A star smeared longer than the tolerance's diameter
    breaks into several detections along its trail, each agreeing at its own offset, and
    the matcher would then fit one end of the trails; with that smear the cohort is the
    brightest ``max_sources`` as well.

    With ``max_rotation_rad`` above zero the field may also be turned, so a pair's offset
    changes across the field and a shift alone cannot bring far-apart stars into
    agreement.  The catalog is then turned about ``pivot_vu`` by each angle of a scan of
    ``+-max_rotation_rad`` (:func:`_agreement_angles`), agreement is counted at each angle
    as above, and a detection's agreement is its largest over the angles.  The scan's
    angles are so many trials, so the chance floor is computed with ``false_lock_budget``
    shared among them and with the most pairs any angle had.

    Parameters:
        detected: Every detection, brightest first, as :func:`_detect_image_sources`
            returns them.
        cat_points: ``(N_cat, 2)`` predicted ``(v, u)`` positions of the catalog stars the
            matcher takes.
        margin_vu: The ``(margin_v, margin_u)`` search window in pixels.
        tolerance_px: The radius in pixels within which two offsets agree.
        max_sources: The most detections the matcher takes.
        false_lock_budget: The largest expected number of pairs whose agreement reaches
            the floor by chance.
        smear_px: The stars' expected smear length in pixels.
        max_rotation_rad: The largest turn of the field, in radians; zero when no turn
            is fitted.
        pivot_vu: The ``(v, u)`` point the catalog is turned about.

    Returns:
        A tuple of the cohort, brightest first, and the number of its detections that
        agree beyond chance.
    """
    if len(detected) <= max_sources or smear_px > 2.0 * tolerance_px:
        return detected[:max_sources], 0
    det_points = np.asarray([(s.v, s.u) for s in detected], np.float64)
    angles = _agreement_angles(cat_points, max_rotation_rad, tolerance_px=tolerance_px)
    agreement = np.zeros(len(detected), np.int64)
    n_pairs = 0
    for angle in angles:
        turned = cat_points if angle == 0.0 else _turned_about(cat_points, angle, pivot_vu)
        angle_agreement, angle_pairs = _translation_agreement(
            det_points, turned, margin_vu=margin_vu, tolerance_px=tolerance_px
        )
        agreement = np.maximum(agreement, angle_agreement)
        n_pairs = max(n_pairs, angle_pairs)
    floor = _chance_agreement_floor(
        n_pairs,
        window_area_px2=float((2 * margin_vu[0] + 1) * (2 * margin_vu[1] + 1)),
        tolerance_px=tolerance_px,
        false_lock_budget=false_lock_budget / len(angles),
    )
    agreeing = sorted(
        (i for i in range(len(detected)) if agreement[i] >= floor),
        key=lambda i: (-int(agreement[i]), i),
    )[:max_sources]
    others = [i for i in range(len(detected)) if agreement[i] < floor]
    chosen = sorted(agreeing + others[: max_sources - len(agreeing)])
    return [detected[i] for i in chosen], len(agreeing)


def _triplet_hash(
    pa: tuple[float, float],
    pb: tuple[float, float],
    pc: tuple[float, float],
) -> tuple[float, float, float] | None:
    """Return the similarity-invariant ``(d_AB / d_AC, d_BC / d_AC, ∠BAC)`` triple.

    The hash is computed with ``A`` as the caller's canonical vertex
    (the vertex opposite the longest side; the caller is responsible for
    that canonicalisation); both ratios survive arbitrary rotation,
    translation, and uniform scale, which is what lets the matcher
    recover correspondences without knowing the transform.

    Parameters:
        pa: Canonical apex vertex of the triplet (opposite the longest
            side).
        pb, pc: The other two vertices, in caller-canonical order
            (opposite the next-longest and shortest side respectively)
            so each unordered triplet hashes once.

    Returns:
        ``(r1, r2, theta)`` tuple, or ``None`` for degenerate
        configurations (collinear vertices, coincident points) which
        are silently dropped.
    """
    av, au = pa
    bv, bu = pb
    cv, cu = pc
    ab_v = bv - av
    ab_u = bu - au
    ac_v = cv - av
    ac_u = cu - au
    bc_v = cv - bv
    bc_u = cu - bu
    d_ab = math.hypot(ab_v, ab_u)
    d_ac = math.hypot(ac_v, ac_u)
    d_bc = math.hypot(bc_v, bc_u)
    if d_ab <= 0.0 or d_ac <= 0.0:
        return None
    # Collinear-but-distinct triplets produce ``theta = 0`` or ``pi`` --
    # a hash that can match any other 0-or-pi hash regardless of scale,
    # which is a false-match trap for the RANSAC matcher.  Reject when
    # the 2-D cross product magnitude (``d_ab * d_ac * |sin(theta)|``)
    # falls below a small fraction of the side-length product, which
    # is dimensionless and survives uniform scaling of the input.
    cross = ab_v * ac_u - ab_u * ac_v
    if abs(cross) <= _COLLINEAR_REL_EPS * d_ab * d_ac:
        return None
    cos_theta = (ab_v * ac_v + ab_u * ac_u) / (d_ab * d_ac)
    cos_theta = max(-1.0, min(1.0, cos_theta))
    return (d_ab / d_ac, d_bc / d_ac, math.acos(cos_theta))


@dataclass(frozen=True)
class _Triplet:
    """One enumerated triplet, hashed in canonical form.

    ``idx_a / idx_b / idx_c`` reference back into the source point
    list; ``a`` is the vertex opposite the longest side, ``b`` opposite
    the next-longest, and ``c`` opposite the shortest, so each unordered
    triplet appears once in a rotation-stable order.
    """

    idx_a: int
    idx_b: int
    idx_c: int
    hash_v: tuple[float, float, float]


def _canonical_triplet_order(
    points: list[tuple[float, float]],
    triple: tuple[int, int, int],
    brightness_rank: list[int],
) -> tuple[int, int, int]:
    """Return the vertex indices of ``triple`` in geometric canonical order.

    Vertices are ordered by the length of the side opposite each one,
    longest first: ``A`` sits opposite the longest side, ``B`` opposite
    the next, ``C`` opposite the shortest.  Side lengths scale uniformly
    under a similarity transform, so this order is identical for a
    triangle and any translated, rotated, or uniformly scaled copy of it;
    the detection triplet and its catalog counterpart therefore
    canonicalise to the same physical vertex assignment without appealing
    to brightness -- which ties on the equal-magnitude fields that made a
    brightness-keyed order a run-to-run and by-rotation seed lottery.  A
    near-isosceles triangle (two opposite sides of equal length) breaks
    the tie on brightness rank ascending, then original index ascending,
    so the order stays total and deterministic.

    Parameters:
        points: The full point list the triple indexes into.
        triple: The three point indices, in ascending order.
        brightness_rank: Per-point brightness rank (``0`` = brightest),
            the secondary tie-break for a near-isosceles triangle.

    Returns:
        ``(idx_a, idx_b, idx_c)`` in canonical apex-first order.
    """
    i, j, k = triple
    pi, pj, pk = points[i], points[j], points[k]
    opp_i = math.hypot(pj[0] - pk[0], pj[1] - pk[1])
    opp_j = math.hypot(pi[0] - pk[0], pi[1] - pk[1])
    opp_k = math.hypot(pi[0] - pj[0], pi[1] - pj[1])
    keyed = sorted(
        (
            (-opp_i, brightness_rank[i], i),
            (-opp_j, brightness_rank[j], j),
            (-opp_k, brightness_rank[k], k),
        )
    )
    return keyed[0][2], keyed[1][2], keyed[2][2]


def _enumerate_triplets(
    points: list[tuple[float, float]],
    brightness_rank: list[int],
) -> list[_Triplet]:
    """Return every canonical ``_Triplet`` over ``points``.

    Each unordered ``(i, j, k)`` triple is canonicalised by triangle
    geometry via :func:`_canonical_triplet_order` (``brightness_rank``
    only breaks a near-isosceles tie).  Degenerate triplets (collinear or
    coincident) are dropped silently.
    """
    n = len(points)
    out: list[_Triplet] = []
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                idx_a, idx_b, idx_c = _canonical_triplet_order(points, (i, j, k), brightness_rank)
                hashed = _triplet_hash(points[idx_a], points[idx_b], points[idx_c])
                if hashed is None:
                    continue
                out.append(_Triplet(idx_a=idx_a, idx_b=idx_b, idx_c=idx_c, hash_v=hashed))
    return out


def _hash_distance_sq(
    h1: tuple[float, float, float],
    h2: tuple[float, float, float],
    *,
    ratio_weight: float,
    angle_weight: float,
) -> float:
    """Return the weighted squared Euclidean distance between two triplet hashes.

    ``ratio_weight`` scales the two ratio components and
    ``angle_weight`` scales the angle component.  Both default to 1.0
    in the YAML -- radians and dimensionless ratios end up roughly
    comparable in magnitude over the typical triplet shapes.
    """
    dr1 = h1[0] - h2[0]
    dr2 = h1[1] - h2[1]
    da = h1[2] - h2[2]
    return ratio_weight * (dr1 * dr1 + dr2 * dr2) + angle_weight * da * da


def _optimal_inlier_assignment(
    detection_pts: NDArrayFloatType,
    catalog_pts: NDArrayFloatType,
    offset_vu: tuple[float, float],
    *,
    tolerance_px: float,
) -> tuple[int, list[tuple[int, int]]]:
    """Optimal one-to-one detection-catalog matching under the proposed translation.

    Detections are paired one-to-one with catalog stars (after applying
    the offset to catalog positions) so that the number of pairs within
    ``tolerance_px`` is maximized and, among maximum-cardinality
    assignments, the total squared residual distance is minimized.  The
    detection x catalog squared-distance matrix is solved as a linear
    sum assignment (Hungarian algorithm); entries beyond the tolerance
    are masked with a cost large enough that the solver never trades an
    in-tolerance pair for masked ones, and masked pairs the solver is
    still forced to emit are dropped afterwards.  Unlike a greedy
    nearest-neighbor sweep, the result is independent of detection
    ordering: when two detections compete for the same catalog star the
    globally best one-to-one pairing wins.

    Parameters:
        detection_pts: ``(N_det, 2)`` array of detection (v, u).
        catalog_pts: ``(N_cat, 2)`` array of catalog (v, u).
        offset_vu: Translation applied to catalog positions before
            matching.
        tolerance_px: Maximum residual distance for a correspondence.

    Returns:
        ``(n_inliers, correspondences)`` where ``correspondences`` is a
        list of ``(det_idx, cat_idx)`` tuples in detection-index
        ascending order.  ``n_inliers`` equals
        ``len(correspondences)``.
    """
    if detection_pts.size == 0 or catalog_pts.size == 0:
        return 0, []
    shifted_catalog = catalog_pts + np.asarray(offset_vu, np.float64)[None, :]
    diffs = detection_pts[:, None, :] - shifted_catalog[None, :, :]
    dist_sq = np.sum(diffs * diffs, axis=2)
    tol_sq = tolerance_px * tolerance_px
    # Any masked pair must cost more than every in-tolerance pair an
    # assignment can contain combined, so maximum cardinality always
    # beats any residual-distance trade.
    n_assignable = min(detection_pts.shape[0], shifted_catalog.shape[0])
    masked_cost = tol_sq * (n_assignable + 1.0) + 1.0
    cost = np.where(dist_sq <= tol_sq, dist_sq, masked_cost)
    det_indices, cat_indices = linear_sum_assignment(cost)
    pairs = [
        (int(d_idx), int(c_idx))
        for d_idx, c_idx in zip(det_indices, cat_indices, strict=True)
        if dist_sq[d_idx, c_idx] <= tol_sq
    ]
    pairs.sort()
    return len(pairs), pairs


def _triplet_centroid_offset(
    detection_pts: NDArrayFloatType,
    catalog_pts: NDArrayFloatType,
    *,
    det_indices: tuple[int, int, int],
    cat_indices: tuple[int, int, int],
) -> tuple[float, float]:
    """Return the translation aligning two triplet centroids.

    Centroids are the unweighted mean of three vertex positions.
    Numerically equivalent to ``mean(detection - catalog)`` over the
    triplet but expressed centroid-style for clarity.
    """
    det_v = (
        detection_pts[det_indices[0], 0]
        + detection_pts[det_indices[1], 0]
        + detection_pts[det_indices[2], 0]
    ) / 3.0
    det_u = (
        detection_pts[det_indices[0], 1]
        + detection_pts[det_indices[1], 1]
        + detection_pts[det_indices[2], 1]
    ) / 3.0
    cat_v = (
        catalog_pts[cat_indices[0], 0]
        + catalog_pts[cat_indices[1], 0]
        + catalog_pts[cat_indices[2], 0]
    ) / 3.0
    cat_u = (
        catalog_pts[cat_indices[0], 1]
        + catalog_pts[cat_indices[1], 1]
        + catalog_pts[cat_indices[2], 1]
    ) / 3.0
    return float(det_v - cat_v), float(det_u - cat_u)


def _solve_translation(
    detection_pts: NDArrayFloatType,
    catalog_pts: NDArrayFloatType,
    weights: NDArrayFloatType,
) -> tuple[float, float]:
    """Return the weighted-mean translation ``mean(d - c)``.

    Returns ``(0.0, 0.0)`` when the total weight is non-positive.
    """
    diffs = detection_pts - catalog_pts
    total = float(weights.sum())
    if total <= 0.0:
        return 0.0, 0.0
    dv = float(np.sum(weights * diffs[:, 0]) / total)
    du = float(np.sum(weights * diffs[:, 1]) / total)
    return dv, du


class _StarFieldConfidenceContext:
    """Adapter binding ``StarFieldDiagnostics`` plus side flags."""

    def __init__(
        self,
        *,
        at_edge: bool,
        spurious: bool,
        diagnostics: StarFieldDiagnostics,
    ) -> None:
        self.at_edge = at_edge
        self.spurious = spurious
        self.n_inliers = float(diagnostics.n_inliers)
        self.median_residual_px = diagnostics.median_residual_px
        self.n_detected_sources = float(diagnostics.n_detected_sources)
        self.n_catalog_predicted = float(diagnostics.n_catalog_predicted)


class StarFieldFromCatalogNav(NavTechnique):
    """Multi-star pattern-match translation fit (≥ 3 catalog + image stars).

    Class attributes:
        accepts_feature_types: ``frozenset({STAR})``.
        requires_prior: ``False`` -- runs in pass 1.
    """

    name = 'StarFieldFromCatalogNav'
    Tuning = StarFieldTuning
    tuning: ClassVar[StarFieldTuning]
    accepts_feature_types = frozenset({NavFeatureType.STAR})
    requires_prior = False
    confidence_attributes = frozenset(
        {
            'at_edge',
            'spurious',
            'n_inliers',
            'median_residual_px',
            'n_detected_sources',
            'n_catalog_predicted',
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
        """Report feasibility based on the predictable-star cohort.

        Reads only feature metadata; never any pixels.  Feasible when
        at least three usable STAR features are in the input set --
        below that the matcher cannot form a single triplet.
        """
        usable = usable_stars(features)
        if len(usable) < 3:
            return NavFeasibilityReport(
                feasible=False,
                reason=f'fewer_than_3_predicted_stars (got {len(usable)})',
            )
        return NavFeasibilityReport(feasible=True, reason='ok', consumed_feature_count=len(usable))

    def navigate(self, features: list[NavFeature], context: NavContext) -> NavTechniqueResult:
        """Recover translation from triplet pattern matching against the catalog.

        Parameters:
            features: STAR features (the orchestrator pre-filters by
                type).  At least three must survive
                ``usable_stars``.
            context: Per-image NavContext.

        Returns:
            ``NavTechniqueResult`` with the recovered offset, 2x2
            covariance, calibrated confidence, and a populated
            :class:`StarFieldDiagnostics`.
        """
        with self.log_section(f'TECHNIQUE: {self.name}'):
            usable = usable_stars(features)
            self.logger.info(
                'Consuming %d usable STAR feature(s) (out of %d offered)',
                len(usable),
                len(features),
            )
            # A star no offset in the search window puts on a read sensor pixel
            # cannot be seen, so it is left out of the catalog budget, the
            # false-lock trial count, and the catalog count of the confidence.
            read_mask = ~context.unread_mask_ext
            margin_vu = search_window_for_obs(context)
            seeable = [f for f in usable if _seen_at_some_offset(f, read_mask, margin_vu)]
            if len(seeable) < len(usable):
                self.logger.info(
                    'Left out %d star(s) that no offset puts on a read pixel',
                    len(usable) - len(seeable),
                )
            ranked_catalog = sorted(seeable, key=predicted_snr, reverse=True)[
                : self.tuning.max_sources
            ]
            n_catalog_predicted = len(ranked_catalog)
            if n_catalog_predicted < 3:
                return self._fail(
                    features=features,
                    reason=f'fewer_than_3_predicted_stars (got {n_catalog_predicted})',
                    diagnostics=StarFieldDiagnostics(
                        n_inliers=0,
                        median_residual_px=0.0,
                        n_detected_sources=0,
                        n_catalog_predicted=n_catalog_predicted,
                        n_triplets_evaluated=0,
                    ),
                    fit_rotation=bool(context.fit_camera_rotation),
                )
            image_ext = np.asarray(context.image_ext, np.float64)
            noise_sigma = float(max(context.image_noise_sigma, 1e-9))
            # Every star of one frame smears alike; the median serves them all.
            smear_px = float(np.median([smear_length_px(f) for f in usable]))
            isolation_inner_px, isolation_outer_px = isolation_radii(
                self.tuning.source_isolation_inner_px,
                self.tuning.source_isolation_outer_px,
                smear_px,
            )
            detected = _detect_image_sources(
                image_ext,
                image_noise_sigma=noise_sigma,
                sigma_px=self.tuning.psf_sigma_px,
                detection_sigma=self.tuning.detection_sigma,
                centroid_box_half_px=self.tuning.centroid_box_half_px,
                isolation_inner_px=isolation_inner_px,
                isolation_outer_px=isolation_outer_px,
                isolation_max_ratio=self.tuning.source_isolation_max_ratio,
                isolation_min_valid_fraction=self.tuning.source_isolation_min_valid_fraction,
                min_energy_fraction=self.tuning.min_read_energy_fraction,
                saturated_mask=np.asarray(context.saturation_mask_ext, bool),
                missing_mask=context.unread_mask_ext,
            )
            n_all_sources = len(detected)
            brightest = detected[: self.tuning.max_sources]
            max_rotation_rad = self._max_rotation_rad(context)
            detected, n_agreeing = _matcher_cohort(
                detected,
                np.asarray([predicted_vu(f) for f in ranked_catalog], np.float64),
                margin_vu=margin_vu,
                tolerance_px=self.tuning.inlier_tolerance_px,
                max_sources=self.tuning.max_sources,
                false_lock_budget=self.tuning.agreement_false_lock_budget,
                smear_px=smear_px,
                max_rotation_rad=max_rotation_rad,
                # Without a turn the pivot is unused; the boresight is read only when needed.
                pivot_vu=boresight_extfov_vu(context) if max_rotation_rad > 0.0 else (0.0, 0.0),
            )
            n_detected_sources = len(detected)
            self.logger.info(
                'Detected %d source(s), %d chosen for agreement with the catalog beyond chance; '
                'matching %d of them against up to %d catalog stars',
                n_all_sources,
                n_agreeing,
                n_detected_sources,
                n_catalog_predicted,
            )
            if n_detected_sources < 3:
                return self._fail(
                    features=features,
                    reason=f'fewer_than_3_detected_sources (got {n_detected_sources})',
                    diagnostics=StarFieldDiagnostics(
                        n_inliers=0,
                        median_residual_px=0.0,
                        n_detected_sources=n_detected_sources,
                        n_catalog_predicted=n_catalog_predicted,
                        n_triplets_evaluated=0,
                    ),
                    fit_rotation=bool(context.fit_camera_rotation),
                )
            return self._match_and_fit(
                features=features,
                detected=detected,
                brightest=brightest,
                ranked_catalog=ranked_catalog,
                context=context,
                n_detected_sources=n_detected_sources,
                n_catalog_predicted=n_catalog_predicted,
            )

    def _psf_refine_positions(
        self, det_inliers: NDArrayFloatType, context: NavContext
    ) -> NDArrayFloatType:
        """Re-centroid each matched inlier with a true PSF fit where it helps.

        The moment centroid is unbiased but noise-limited; a maximum-likelihood
        PSF fit against the instrument's modeled point-spread function reaches
        the minimum variance and so sharply reduces the per-star error of faint
        detections.  An undersampled PSF fit, however, carries a fixed
        sub-pixel-phase bias floor, so a detection bright enough that its moment
        noise already sits below that floor keeps the moment.  The brightness
        test is a per-detection integrated SNR over the fit box.  A detection whose
        fit box holds a saturated pixel also keeps its centroid, which is the fit of
        :func:`~spindoctor.nav_model.stars.detection.centroid_fit_masked`: a PSF fit
        over a clipped core is biased.  So does one whose box holds a missing pixel,
        whose centroid is the same masked fit: the PSF fit would read the fill as data.

        Detections whose fit fails (off the edge, too few good pixels, no
        convergence) silently fall back to the moment centroid.

        Parameters:
            det_inliers: ``(N, 2)`` moment centroids ``(v, u)`` of the matched
                inliers, in the extended-FOV frame.
            context: Per-image NavContext (supplies the image, the noise sigma,
                and the observation's PSF model).

        Returns:
            ``(N, 2)`` refined positions; rows that could not be improved are
            returned unchanged.
        """
        obs = context.obs
        if not isinstance(obs, _StarPSFProvider):
            return det_inliers
        psf = obs.star_psf()
        image = np.asarray(context.image_ext, np.float64)
        noise_sigma = float(max(context.image_noise_sigma, 1e-9))
        box = self.tuning.psf_refine_box_px
        half = box // 2
        search_limit = (
            self.tuning.psf_refine_search_limit_px,
            self.tuning.psf_refine_search_limit_px,
        )
        h, w = image.shape
        saturated = np.asarray(context.saturation_mask_ext, bool)
        missing = context.unread_mask_ext
        refined = det_inliers.copy()
        n_refined = 0
        for i, (v, u) in enumerate(det_inliers):
            v_pix = round(float(v))
            u_pix = round(float(u))
            if not (half <= v_pix < h - half and half <= u_pix < w - half):
                continue
            if saturated[v_pix - half : v_pix + half + 1, u_pix - half : u_pix + half + 1].any():
                continue  # clipped core: the PSF fit would model an intact one
            if missing[v_pix - half : v_pix + half + 1, u_pix - half : u_pix + half + 1].any():
                continue  # lost pixels: the fit would read their fill as sky
            if (
                self._box_snr(image, v_pix, u_pix, half, noise_sigma)
                > self.tuning.psf_refine_snr_max
            ):
                continue  # bright: moment beats the PSF fit's bias floor
            try:
                result = psf.find_position(
                    image, (box, box), (float(v_pix), float(u_pix)), search_limit=search_limit
                )
            except (ValueError, RuntimeError):
                continue
            if result is None:
                continue
            # ``find_position`` measures its offset from a pixel's lower edge,
            # so it works in pixel corner coordinates; this technique measures
            # the image array and works pixel centric, so the half pixel comes
            # off here to match the moment centroids it replaces.
            refined[i, 0] = result[0] - PIXEL_CENTER_TO_CORNER_PX
            refined[i, 1] = result[1] - PIXEL_CENTER_TO_CORNER_PX
            n_refined += 1
        self.logger.debug(
            'PSF-refined %d of %d matched inlier(s); the rest kept their moment centroid',
            n_refined,
            len(det_inliers),
        )
        return refined

    @staticmethod
    def _box_snr(
        image: NDArrayFloatType, v_pix: int, u_pix: int, half: int, noise_sigma: float
    ) -> float:
        """Return the integrated SNR of a source in a square box around a pixel.

        ``signal = sum(clip(box - median, 0))`` is the total net counts; the
        variance is ``signal + n_pix * noise_sigma**2`` (source-shot plus
        background/read), so the ratio is the photon-noise-limited detection
        SNR used to pick the moment-vs-PSF crossover.
        """
        box = image[v_pix - half : v_pix + half + 1, u_pix - half : u_pix + half + 1]
        net = np.clip(box - float(np.median(box)), 0.0, None)
        signal = float(net.sum())
        variance = signal + net.size * noise_sigma * noise_sigma
        if variance <= 0.0:
            return 0.0
        return signal / math.sqrt(variance)

    def _match_and_fit(
        self,
        *,
        features: list[NavFeature],
        detected: list[_DetectedSource],
        brightest: list[_DetectedSource],
        ranked_catalog: list[NavFeature],
        context: NavContext,
        n_detected_sources: int,
        n_catalog_predicted: int,
    ) -> NavTechniqueResult:
        """RANSAC + Tukey-biweight verification on the prepared cohorts.

        ``detected`` is the triplet matcher's cohort and ``brightest`` the brightest
        ``max_sources`` detections, which the wide-offset fallbacks take; the two are the
        same list unless agreement with the catalog chose part of the cohort.
        """
        det_points = [(s.v, s.u) for s in detected]
        det_points_arr = np.asarray(det_points, np.float64)
        det_brightness_rank = list(range(n_detected_sources))  # already sorted
        cat_points = [predicted_vu(f) for f in ranked_catalog]
        cat_points_arr = np.asarray(cat_points, np.float64)
        cat_brightness_rank = list(range(n_catalog_predicted))  # already sorted by SNR
        det_triplets = _enumerate_triplets(det_points, det_brightness_rank)
        cat_triplets = _enumerate_triplets(cat_points, cat_brightness_rank)
        if not cat_triplets:
            return self._fail(
                features=features,
                reason='no_valid_triplets_after_canonicalisation',
                diagnostics=StarFieldDiagnostics(
                    n_inliers=0,
                    median_residual_px=0.0,
                    n_detected_sources=n_detected_sources,
                    n_catalog_predicted=n_catalog_predicted,
                    n_triplets_evaluated=0,
                ),
                fit_rotation=bool(context.fit_camera_rotation),
            )
        # The cohort can lack a valid triplet (all collinear) while the brightest
        # detections do; the wide-offset fallback below then still has its sources.
        best: tuple[int, list[tuple[int, int]], tuple[float, float]] | None = None
        n_triplets_evaluated = 0
        if det_triplets:
            candidates = self._enumerate_candidates(det_triplets, cat_triplets)
            n_triplets_evaluated = len(candidates)
            self.logger.debug(
                '%d detection triplet(s) and %d catalog triplet(s) -> %d hash-distance candidates',
                len(det_triplets),
                len(cat_triplets),
                n_triplets_evaluated,
            )
            best = self._score_candidates(
                candidates=candidates,
                cat_triplets=cat_triplets,
                det_points_arr=det_points_arr,
                cat_points_arr=cat_points_arr,
                max_rotation_rad=self._max_rotation_rad(context),
            )
        wide_offset_lock = False
        one_star_lock = False
        wide_offset_expectation = 0.0
        if best is None or best[0] < self.tuning.pattern_match_min_inliers:
            # The triplet RANSAC could not reach its strong-evidence floor.
            # Sparse few-bright-star fields with a large unknown offset land
            # here routinely (the faint remainder is undetectable, so no
            # triangle carries six inliers); try the wide-offset asterism
            # matcher, which seeds a translation from a handful of trusted
            # bright-anchor pairings and accepts a lower inlier count only
            # when the chance-alignment significance clears the false-lock
            # budget.  Its chance model counts on a few seeds among sources chosen
            # by brightness alone, so it takes the brightest detections even when
            # agreement with the catalog chose the triplet matcher's.
            det_points_arr = np.asarray([(s.v, s.u) for s in brightest], np.float64)
            det_dn = np.asarray([s.peak_dn for s in brightest], np.float64)
            # Detections fall on pixels that were read, so their density is over that
            # area: the window of a windowed frame less the pixels lost in it, not the
            # padded extended frame.
            image_area = float(np.count_nonzero(~context.unread_mask_ext))
            wide = self._wide_offset_asterism_match(
                det_points_arr=det_points_arr,
                det_dn=det_dn,
                cat_points_arr=cat_points_arr,
                ranked_catalog=ranked_catalog,
                context=context,
                image_area=image_area,
            )
            if wide is None:
                # A field can still carry exactly one confidently-detectable
                # star at a large offset (the fainter members below the
                # glare-elevated detection limit).  A one-star lock has no
                # corroborating inlier, so the anchor pairing itself must be
                # unambiguous: both the catalog anchor and the detection
                # anchor uniquely bright by a large margin.
                wide = self._wide_offset_one_star_match(
                    det_points_arr=det_points_arr,
                    det_dn=det_dn,
                    cat_points_arr=cat_points_arr,
                    ranked_catalog=ranked_catalog,
                    context=context,
                )
            if wide is None:
                n_inliers = 0 if best is None else best[0]
                return self._fail(
                    features=features,
                    reason=(
                        f'too_few_inliers ({n_inliers} < min '
                        f'{self.tuning.pattern_match_min_inliers}) and no '
                        f'wide-offset asterism lock cleared the false-lock budget'
                    ),
                    diagnostics=StarFieldDiagnostics(
                        n_inliers=n_inliers,
                        median_residual_px=0.0,
                        n_detected_sources=n_detected_sources,
                        n_catalog_predicted=n_catalog_predicted,
                        n_triplets_evaluated=n_triplets_evaluated,
                    ),
                    fit_rotation=bool(context.fit_camera_rotation),
                )
            best = (wide.n_inliers, wide.correspondences, wide.offset)
            wide_offset_lock = True
            one_star_lock = wide.is_one_star
            wide_offset_expectation = wide.expectation
        n_inliers, correspondences, _coarse_offset = best
        det_inliers: NDArrayFloatType = det_points_arr[[d for d, _ in correspondences]]
        cat_inliers = cat_points_arr[[c for _, c in correspondences]]
        if self.tuning.psf_refine_enabled:
            det_inliers = self._psf_refine_positions(det_inliers, context)
        fit_rotation = bool(context.fit_camera_rotation)
        catalog_centroid_vu = (0.0, 0.0)
        if fit_rotation:
            sim_fit, weights = self._similarity_refit(det_inliers, cat_inliers)
            offset_vu = sim_fit.translation_vu
            residuals = sim_fit.residuals_vu
            rotation_rad: float | None = float(sim_fit.rotation_rad)
            catalog_centroid_vu = sim_fit.pivot_vu
        else:
            offset_vu, weights, residuals = self._tukey_refit(det_inliers, cat_inliers)
            rotation_rad = None
        residual_distances = np.hypot(residuals[:, 0], residuals[:, 1])
        median_residual_px = float(np.median(residual_distances))
        if fit_rotation:
            cov = self._build_covariance_3dof(
                weights=weights,
                residuals=residuals,
                cat_inliers=cat_inliers,
            )
        else:
            cov = self._build_covariance(weights=weights, residuals=residuals)
        # Below the roll/translation separability floor the fitted rotation
        # is not distinguishable from a pure translation (see the camera-roll
        # separability analysis in docs/simulator_report): the matcher
        # collapses a sub-floor planted roll toward a spurious zero.  Report
        # the rotation as unobservable (sentinel variance + diagnostics
        # flag) so no downstream consumer reads a confident near-zero roll.
        rotation_below_floor = fit_rotation and (
            rotation_rad is not None
            and abs(rotation_rad) < math.radians(self.tuning.rotation_separability_floor_deg)
        )
        if rotation_below_floor:
            cov[2, 2] = ROTATION_UNOBSERVABLE_VARIANCE
            self.logger.info(
                'Fitted rotation %.4f deg is below the %.2f deg separability floor; '
                'reporting rotation as unobservable',
                math.degrees(rotation_rad if rotation_rad is not None else 0.0),
                self.tuning.rotation_separability_floor_deg,
            )
        if rotation_rad is not None:
            # The fit's translation turns about pixel (0, 0).  About the weighted
            # catalog centroid it is how far the stars moved, which the search window
            # bounds, and it is where the covariance is stated, so it is restated there.
            offset_vu = shift_about_pivot(
                offset_vu,
                rotation_rad,
                from_pivot_vu=(0.0, 0.0),
                to_pivot_vu=catalog_centroid_vu,
            )
        diagnostics = StarFieldDiagnostics(
            n_inliers=n_inliers,
            median_residual_px=median_residual_px,
            n_detected_sources=n_detected_sources,
            n_catalog_predicted=n_catalog_predicted,
            n_triplets_evaluated=n_triplets_evaluated,
            rotation_below_separability_floor=rotation_below_floor,
            wide_offset_lock=wide_offset_lock,
            wide_offset_false_lock_expectation=wide_offset_expectation,
        )
        margin_v, margin_u = search_window_for_obs(context)
        max_rotation_rad = math.radians(context.max_rotation_deg)
        rotation_at_edge = fit_rotation and (
            rotation_rad is not None
            and abs(rotation_rad) >= self.tuning.rotation_at_edge_fraction * max_rotation_rad
        )
        at_edge = (
            abs(offset_vu[0]) >= margin_v - self.tuning.at_edge_tolerance_px
            or abs(offset_vu[1]) >= margin_u - self.tuning.at_edge_tolerance_px
            or rotation_at_edge
        )
        confidence = self._evaluate_confidence(
            diagnostics=diagnostics, at_edge=at_edge, spurious=False
        )
        if wide_offset_lock:
            # A wide-offset lock rests on fewer corroborating stars than a
            # strong-tier pattern match, so its confidence is capped below
            # the strong-tier ceiling regardless of how the formula scores
            # the inlier count; it must still clear the ensemble gate to
            # navigate, but it cannot claim a high-tier result on its own.
            # A one-star lock has no corroborating inlier at all and is
            # capped lower still.
            cap = (
                self.tuning.wide_offset_one_star_confidence_cap
                if one_star_lock
                else self.tuning.wide_offset_confidence_cap
            )
            capped = min(confidence, cap)
            if capped < confidence:
                self.logger.info(
                    'Wide-offset lock: confidence %.4f capped to %.4f',
                    confidence,
                    capped,
                )
            confidence = capped
        consumed_ids = tuple(ranked_catalog[c].feature_id for _, c in correspondences)
        self.logger.info(
            'Pattern-match offset (%.4f, %.4f) px; %d inlier(s); median residual %.4f px; '
            'confidence %.4f%s',
            offset_vu[0],
            offset_vu[1],
            n_inliers,
            median_residual_px,
            confidence,
            ' [wide-offset asterism lock]' if wide_offset_lock else '',
        )
        sigma_rotation_rad: float | None
        if fit_rotation:
            sigma_rotation_rad = float(np.sqrt(max(float(cov[2, 2]), 0.0)))
            self.logger.info(
                'Rotation = %+.4f deg (sigma %.4f deg)%s',
                math.degrees(rotation_rad if rotation_rad is not None else 0.0),
                math.degrees(sigma_rotation_rad),
                ', AT_EDGE' if (rotation_at_edge or at_edge) else '',
            )
        else:
            sigma_rotation_rad = None
        if rotation_rad is not None:
            offset_vu, cov = self._offset_about_boresight(
                offset_vu,
                cov,
                rotation_rad=rotation_rad,
                pivot_vu=catalog_centroid_vu,
                context=context,
            )
        return NavTechniqueResult(
            technique_name=self.name,
            feature_ids=consumed_ids,
            offset_px=(offset_vu[0], offset_vu[1]),
            covariance_px2=cov,
            confidence=confidence,
            spurious=False,
            at_edge=at_edge,
            diagnostics=diagnostics,
            rotation_rad=rotation_rad,
            sigma_rotation_rad=sigma_rotation_rad,
            # A one-star lock cannot measure a roll; its shift is the star's.
            abstained_pivot_vu=catalog_centroid_vu if fit_rotation and one_star_lock else None,
        )

    def _enumerate_candidates(
        self,
        det_triplets: list[_Triplet],
        cat_triplets: list[_Triplet],
    ) -> list[tuple[float, int, int, int, int, int, int, int]]:
        """Return surviving ``(dist_sq, sorted_det_idx..., a, b, c, cat_idx)`` candidates.

        Each detection triplet is matched against every catalog triplet
        whose hash-distance falls within ``hash_match_tolerance``.  The
        candidate list is sorted by ``(hash_dist_sq, sorted
        detection-source indices ascending, catalog-triplet index)`` --
        per plans/archive/AUTONAV_PLAN_2026-06-19.md §33 the sorted-ascending detection tuple
        ``(min, mid, max)`` is the canonical tie-breaker, not the
        geometric apex-first ``(a, b, c)`` order, because the
        sorted-ascending key is invariant under the vertex
        canonicalisation and yields bit-identical iteration across two
        back-to-back invocations on the same obs (Cardinal Principle 3).
        """
        tol_sq = self.tuning.hash_match_tolerance * self.tuning.hash_match_tolerance
        out: list[tuple[float, int, int, int, int, int, int, int]] = []
        for det in det_triplets:
            sorted_indices = sorted([det.idx_a, det.idx_b, det.idx_c])
            sort_lo, sort_mid, sort_hi = sorted_indices[0], sorted_indices[1], sorted_indices[2]
            for ci, cat in enumerate(cat_triplets):
                dist_sq = _hash_distance_sq(
                    det.hash_v,
                    cat.hash_v,
                    ratio_weight=self.tuning.hash_ratio_weight,
                    angle_weight=self.tuning.hash_angle_weight,
                )
                if dist_sq <= tol_sq:
                    out.append(
                        (
                            dist_sq,
                            sort_lo,
                            sort_mid,
                            sort_hi,
                            det.idx_a,
                            det.idx_b,
                            det.idx_c,
                            ci,
                        )
                    )
        out.sort()
        return out

    def _score_candidates(
        self,
        *,
        candidates: list[tuple[float, int, int, int, int, int, int, int]],
        cat_triplets: list[_Triplet],
        det_points_arr: NDArrayFloatType,
        cat_points_arr: NDArrayFloatType,
        max_rotation_rad: float,
    ) -> tuple[int, list[tuple[int, int]], tuple[float, float]] | None:
        """Score every candidate; return the (n_inliers, correspondences, offset) winner.

        Each (det_triplet, cat_triplet) candidate proposes the
        translation that maps the catalog-triplet centroid onto the
        detection-triplet centroid.  Inliers are counted by optimal
        one-to-one assignment under that translation.  The first
        candidate (in sorted order) that ties the best inlier count
        wins, which matches the deterministic-iteration contract.

        With ``max_rotation_rad`` above zero the candidate instead proposes the turn and
        translation of a rigid fit of the catalog triplet to the detection triplet
        (:func:`similarity_transform_fit`), so a turned field keeps its far stars in
        tolerance.  A candidate whose turn is ``max_rotation_rad`` or more is passed over,
        and inliers are counted against the catalog moved by the fit.  The offset
        returned is then the fit's translation about pixel ``(0, 0)``.

        Parameters:
            candidates: The hash-distance candidates, in the order
                :meth:`_enumerate_candidates` returns them.
            cat_triplets: The catalog triplets the candidates index.
            det_points_arr: ``(N_det, 2)`` detection ``(v, u)`` positions.
            cat_points_arr: ``(N_cat, 2)`` predicted catalog ``(v, u)`` positions.
            max_rotation_rad: The largest turn in radians; zero when no turn is fitted.

        Returns:
            The winning ``(n_inliers, correspondences, offset)``, or ``None`` when every
            candidate is passed over or there are none.
        """
        best: tuple[int, list[tuple[int, int]], tuple[float, float]] | None = None
        for _dist_sq, _lo, _mid, _hi, det_a, det_b, det_c, cat_pos in candidates:
            cat = cat_triplets[cat_pos]
            det_indices = (det_a, det_b, det_c)
            cat_indices = (cat.idx_a, cat.idx_b, cat.idx_c)
            if max_rotation_rad > 0.0:
                fit = similarity_transform_fit(
                    det_points_arr[list(det_indices)],
                    cat_points_arr[list(cat_indices)],
                    np.ones(3, np.float64),
                )
                if abs(fit.rotation_rad) >= max_rotation_rad:
                    continue
                offset = fit.translation_vu
                moved = _turned_about(cat_points_arr, fit.rotation_rad, (0.0, 0.0))
            else:
                offset = _triplet_centroid_offset(
                    det_points_arr,
                    cat_points_arr,
                    det_indices=det_indices,
                    cat_indices=cat_indices,
                )
                moved = cat_points_arr
            n_inliers, pairs = _optimal_inlier_assignment(
                det_points_arr,
                moved,
                offset_vu=offset,
                tolerance_px=self.tuning.inlier_tolerance_px,
            )
            if best is None or n_inliers > best[0]:
                best = (n_inliers, pairs, offset)
        return best

    def _wide_offset_asterism_match(
        self,
        *,
        det_points_arr: NDArrayFloatType,
        det_dn: NDArrayFloatType,
        cat_points_arr: NDArrayFloatType,
        ranked_catalog: list[NavFeature],
        context: NavContext,
        image_area: float,
    ) -> _WideOffsetMatch | None:
        """Attempt a wide-offset lock from a few trusted bright-anchor seeds.

        The triplet RANSAC needs six inliers because it evaluates thousands
        of triplet seeds, so a three-inlier coincidence is reachable by
        chance.  This fallback instead seeds a translation only from
        ``brightest catalog star x brightest detection`` pairings: a handful
        of trials, each pinned to a genuinely bright, ``#284``-trusted anchor
        (a star whose corrected magnitude is not a saturated lower bound).
        With the trial count collapsed, an inlier count as low as
        ``wide_offset_min_inliers`` can be statistically decisive.  A
        candidate is accepted only when it clears every guard: the inlier
        floor, a tight residual RMS, at least one trusted bright anchor among
        the inliers, and -- the primary guard -- a chance-alignment
        expectation below ``wide_offset_false_lock_budget``
        (see :func:`_wide_offset_false_lock_expectation`).

        When the camera's turn is fitted, one anchor pairing cannot place stars far
        from it, so each seed instead rests on two pairings, which fix a turn below
        ``max_rotation_deg`` as well as the shift (:meth:`_turned_anchor_seeds`).
        Inliers and the residual RMS are then counted against the catalog moved by the
        seed's turn and shift, and the chance model credits each seed with its two
        anchors.  With a single trusted catalog anchor no pair can be formed, and the
        seeds are shifts from that anchor as when no turn is fitted, which still lock a
        field whose turn moves its stars less than the inlier tolerance.

        Parameters:
            det_points_arr: ``(N_det, 2)`` detection ``(v, u)`` positions.
            det_dn: ``(N_det,)`` detection matched-filter peak amplitudes
                (brightness ranking for the detection anchors).
            cat_points_arr: ``(N_cat, 2)`` predicted catalog ``(v, u)``
                positions, brightest first.
            ranked_catalog: The catalog features parallel to
                ``cat_points_arr`` (supplies the ``#284`` photometry flags).
            context: Per-image NavContext (search-window bounds).
            image_area: Sensor area in square pixels (detection-density
                denominator for the false-lock model).

        Returns:
            A :class:`_WideOffsetMatch` when a lock cleared every guard, else
            ``None``.
        """
        if not self.tuning.wide_offset_enabled:
            return None
        n_det = int(det_points_arr.shape[0])
        n_cat = int(cat_points_arr.shape[0])
        if (
            n_det < self.tuning.wide_offset_min_inliers
            or n_cat < self.tuning.wide_offset_min_inliers
        ):
            return None
        # Trusted bright catalog anchors: the brightest stars whose corrected
        # magnitude is trustworthy (#284 photometry_saturated == False), so a
        # bright-pair seed rests on a real brightness ordering rather than a
        # saturated lower bound.  ``ranked_catalog`` is sorted by predicted
        # SNR descending, so the first survivors are the brightest.  A star
        # predicted on a missing pixel may be invisible at the true offset, and
        # pairing it with a detection then seeds a wrong offset, so the stars
        # predicted on other pixels come first.  Each group has its own cap: a
        # bright star predicted on a missing pixel can still be read at the true
        # offset, and fainter stars predicted on read pixels must not crowd it out.
        missing = np.asarray(context.missing_data_mask_ext, bool)
        trusted = [j for j in range(n_cat) if not _star_photometry_saturated(ranked_catalog[j])]
        on_missing = [_predicted_on_missing(ranked_catalog[j], missing) for j in trusted]
        cap = self.tuning.wide_offset_anchor_catalog
        anchor_cat = [j for j, m in zip(trusted, on_missing, strict=True) if not m][:cap] + [
            j for j, m in zip(trusted, on_missing, strict=True) if m
        ][:cap]
        if not anchor_cat:
            self.logger.debug('Wide-offset: no photometry-trusted bright catalog anchor; skipping')
            return None
        anchor_cat_set = set(anchor_cat)
        # ``detected`` reaches this method already sorted by
        # ``(-peak_dn, v, u)``, so the brightest detections are the leading
        # rows; a stable argsort preserves that ``(v, u)`` tie-break and is
        # reproducible across numpy versions (Cardinal Principle 3).
        anchor_det = [
            int(i)
            for i in np.argsort(-det_dn, kind='stable')[: self.tuning.wide_offset_anchor_detections]
        ]
        margin_v, margin_u = search_window_for_obs(context)
        max_rotation_rad = self._max_rotation_rad(context)
        # A turn needs two catalog anchors; with one, the seeds are shifts as without a turn.
        turned_seeds = max_rotation_rad > 0.0 and len(anchor_cat) >= 2
        seeds: list[tuple[float, tuple[float, float]]] = []
        if turned_seeds:
            seeds = self._turned_anchor_seeds(
                det_points_arr,
                cat_points_arr,
                anchor_det=anchor_det,
                anchor_cat=anchor_cat,
                max_rotation_rad=max_rotation_rad,
                boresight_vu=boresight_extfov_vu(context),
                margin_vu=(margin_v, margin_u),
            )
        else:
            for j in anchor_cat:
                for i in anchor_det:
                    off = (
                        float(det_points_arr[i, 0] - cat_points_arr[j, 0]),
                        float(det_points_arr[i, 1] - cat_points_arr[j, 1]),
                    )
                    if abs(off[0]) <= margin_v and abs(off[1]) <= margin_u:
                        seeds.append((0.0, off))
        if not seeds:
            return None
        best: tuple[int, list[tuple[int, int]], tuple[float, float], float] | None = None
        for angle, off in seeds:
            moved = (
                cat_points_arr if angle == 0.0 else _turned_about(cat_points_arr, angle, (0.0, 0.0))
            )
            n_inliers, pairs = _optimal_inlier_assignment(
                det_points_arr,
                moved,
                offset_vu=off,
                tolerance_px=self.tuning.inlier_tolerance_px,
            )
            if n_inliers < self.tuning.wide_offset_min_inliers:
                continue
            resid = det_points_arr[[d for d, _ in pairs]] - (
                moved[[c for _, c in pairs]] + np.asarray(off, np.float64)[None, :]
            )
            rms = float(np.sqrt(np.mean(np.sum(resid * resid, axis=1))))
            if best is None or n_inliers > best[0] or (n_inliers == best[0] and rms < best[3]):
                best = (n_inliers, pairs, off, rms)
        if best is None:
            return None
        n_best, pairs, off, rms = best
        if rms > self.tuning.wide_offset_max_residual_rms_px:
            self.logger.info(
                'Wide-offset: best %d-inlier lock residual RMS %.3f px exceeds '
                'max %.3f px; rejecting',
                n_best,
                rms,
                self.tuning.wide_offset_max_residual_rms_px,
            )
            return None
        if not anchor_cat_set & {c for _, c in pairs}:
            self.logger.info(
                'Wide-offset: best %d-inlier lock has no trusted bright anchor among '
                'its inliers; rejecting',
                n_best,
            )
            return None
        n_unique_seeds = len(
            {(round(math.degrees(a), 2), round(o[0], 1), round(o[1], 1)) for a, o in seeds}
        )
        expectation = _wide_offset_false_lock_expectation(
            n_inliers=n_best,
            n_seeds=n_unique_seeds,
            n_anchor_inliers=2 if turned_seeds else 1,
            n_catalog=n_cat,
            n_detected=n_det,
            tolerance_px=self.tuning.inlier_tolerance_px,
            image_area_px2=image_area,
        )
        if expectation > self.tuning.wide_offset_false_lock_budget:
            self.logger.info(
                'Wide-offset: %d-inlier lock false-lock expectation %.3e exceeds '
                'budget %.3e; rejecting',
                n_best,
                expectation,
                self.tuning.wide_offset_false_lock_budget,
            )
            return None
        self.logger.info(
            'Wide-offset asterism lock: %d inlier(s), residual RMS %.3f px, false-lock '
            'expectation %.3e over %d bright-anchor seed(s)',
            n_best,
            rms,
            expectation,
            n_unique_seeds,
        )
        return _WideOffsetMatch(
            n_inliers=n_best,
            correspondences=pairs,
            offset=off,
            expectation=expectation,
            n_seeds=n_unique_seeds,
            is_one_star=False,
        )

    @staticmethod
    def _max_rotation_rad(context: NavContext) -> float:
        """Return the largest turn the matcher may find, in radians; zero without turn fitting.

        Parameters:
            context: Per-image NavContext.

        Returns:
            ``max_rotation_deg`` in radians when ``fit_camera_rotation`` is on, else 0.
        """
        if not context.fit_camera_rotation:
            return 0.0
        return math.radians(context.max_rotation_deg)

    def _turned_anchor_seeds(
        self,
        det_points_arr: NDArrayFloatType,
        cat_points_arr: NDArrayFloatType,
        *,
        anchor_det: list[int],
        anchor_cat: list[int],
        max_rotation_rad: float,
        boresight_vu: tuple[float, float],
        margin_vu: tuple[int, int],
    ) -> list[tuple[float, tuple[float, float]]]:
        """Return the turn-and-shift seeds two anchor pairings make.

        Two catalog anchors paired with two detection anchors fix a turn as well as a
        shift.  Each pair of catalog anchors is tried against each ordered pair of
        detection anchors by a rigid fit (:func:`similarity_transform_fit`).  A seed is
        kept when both anchors land within ``inlier_tolerance_px`` of their detections,
        its turn is less than ``max_rotation_rad``, and its shift about the boresight is
        inside the search window.

        Parameters:
            det_points_arr: ``(N_det, 2)`` detection ``(v, u)`` positions.
            cat_points_arr: ``(N_cat, 2)`` predicted catalog ``(v, u)`` positions.
            anchor_det: Indices of the detection anchors, brightest first.
            anchor_cat: Indices of the catalog anchors, brightest first.
            max_rotation_rad: The largest turn in radians.
            boresight_vu: The boresight ``(v, u)`` in the extended frame.
            margin_vu: The ``(margin_v, margin_u)`` search window in pixels.

        Returns:
            Each seed as ``(rotation_rad, translation_vu)``, the translation about pixel
            ``(0, 0)``, in the order tried.
        """
        tolerance_px = self.tuning.inlier_tolerance_px
        seeds: list[tuple[float, tuple[float, float]]] = []
        for j_index, j1 in enumerate(anchor_cat):
            for j2 in anchor_cat[j_index + 1 :]:
                for i1 in anchor_det:
                    for i2 in anchor_det:
                        if i1 == i2:
                            continue
                        fit = similarity_transform_fit(
                            det_points_arr[[i1, i2]],
                            cat_points_arr[[j1, j2]],
                            np.ones(2, np.float64),
                        )
                        misfit = float(np.max(np.hypot(*fit.residuals_vu.T)))
                        if misfit > tolerance_px or abs(fit.rotation_rad) >= max_rotation_rad:
                            continue
                        shift = shift_about_pivot(
                            fit.translation_vu,
                            fit.rotation_rad,
                            from_pivot_vu=(0.0, 0.0),
                            to_pivot_vu=boresight_vu,
                        )
                        if abs(shift[0]) <= margin_vu[0] and abs(shift[1]) <= margin_vu[1]:
                            seeds.append((fit.rotation_rad, fit.translation_vu))
        return seeds

    def _wide_offset_one_star_match(
        self,
        *,
        det_points_arr: NDArrayFloatType,
        det_dn: NDArrayFloatType,
        cat_points_arr: NDArrayFloatType,
        ranked_catalog: list[NavFeature],
        context: NavContext,
    ) -> _WideOffsetMatch | None:
        """Attempt a wide-offset lock from a single uniquely-bright anchor pair.

        The last resort when neither the triplet RANSAC nor the
        ``>= wide_offset_min_inliers`` asterism fallback locks and a field
        carries exactly one confidently-detectable star at a large offset.
        A one-star lock has no corroborating inlier, so the chance-alignment
        budget cannot vouch for it; the anchor pairing itself must instead be
        unambiguous.  That holds only when the single trusted bright catalog
        anchor outshines the next predictable star by
        ``wide_offset_one_star_catalog_margin_mag`` AND the brightest
        detection outshines the next by a peak-DN factor of
        ``wide_offset_one_star_detection_margin_ratio``.  A glare field
        routinely raises peaks brighter than a real faint star, so a frame
        whose brightest detection is not uniquely dominant fails the
        detection-margin gate and stays unlocked -- the correct verdict on a
        field with two comparably bright peaks, where pairing the anchor with
        the brightest peak would be a guess.

        Parameters:
            det_points_arr: ``(N_det, 2)`` detection ``(v, u)`` positions.
            det_dn: ``(N_det,)`` detection matched-filter peak amplitudes.
            cat_points_arr: ``(N_cat, 2)`` predicted catalog ``(v, u)``
                positions, brightest first.
            ranked_catalog: The catalog features parallel to
                ``cat_points_arr`` (supplies the photometry flags).
            context: Per-image NavContext (search-window bounds).

        Returns:
            A single-inlier :class:`_WideOffsetMatch` when the anchor pairing
            is unambiguous and inside the search window, else ``None``.
        """
        if not self.tuning.wide_offset_one_star_enabled:
            return None
        n_det = int(det_points_arr.shape[0])
        n_cat = int(cat_points_arr.shape[0])
        if n_det < 1 or n_cat < 1:
            return None
        # The catalog anchor is the brightest predictable star.  It must be
        # photometry-trusted (its brightness ordering is real, not a saturated
        # lower bound) and uniquely bright over the next predictable star.
        if _star_photometry_saturated(ranked_catalog[0]):
            self.logger.debug('One-star: brightest catalog anchor is photometry-saturated')
            return None
        next_cat_snr = predicted_snr(ranked_catalog[1]) if n_cat > 1 else 0.0
        cat_margin_mag = brightness_margin_mag(predicted_snr(ranked_catalog[0]), next_cat_snr)
        if cat_margin_mag < self.tuning.wide_offset_one_star_catalog_margin_mag:
            self.logger.debug(
                'One-star: catalog anchor margin %.3f mag below floor %.3f; skipping',
                cat_margin_mag,
                self.tuning.wide_offset_one_star_catalog_margin_mag,
            )
            return None
        # The detection anchor is the brightest peak; it must be uniquely
        # bright over the next peak so the single pairing is not a guess.
        order = np.argsort(-det_dn, kind='stable')
        det_i = int(order[0])
        dn_top = float(det_dn[det_i])
        dn_next = float(det_dn[int(order[1])]) if n_det > 1 else 0.0
        det_ratio = math.inf if dn_next <= 0.0 else dn_top / dn_next
        if det_ratio < self.tuning.wide_offset_one_star_detection_margin_ratio:
            self.logger.info(
                'One-star: brightest detection peak ratio %.3f below floor %.3f; '
                'rejecting (not uniquely dominant)',
                det_ratio,
                self.tuning.wide_offset_one_star_detection_margin_ratio,
            )
            return None
        off = (
            float(det_points_arr[det_i, 0] - cat_points_arr[0, 0]),
            float(det_points_arr[det_i, 1] - cat_points_arr[0, 1]),
        )
        margin_v, margin_u = search_window_for_obs(context)
        if abs(off[0]) > margin_v or abs(off[1]) > margin_u:
            self.logger.debug('One-star: anchor offset outside search window; skipping')
            return None
        self.logger.info(
            'One-star wide-offset lock: offset (%.4f, %.4f) px; catalog margin '
            '%.3f mag; detection peak ratio %.3f',
            off[0],
            off[1],
            cat_margin_mag,
            det_ratio,
        )
        return _WideOffsetMatch(
            n_inliers=1,
            correspondences=[(det_i, 0)],
            offset=off,
            expectation=0.0,
            n_seeds=1,
            is_one_star=True,
        )

    def _tukey_refit(
        self,
        det_inliers: NDArrayFloatType,
        cat_inliers: NDArrayFloatType,
    ) -> tuple[tuple[float, float], NDArrayFloatType, NDArrayFloatType]:
        """Refit translation by Tukey-biweight-reweighted least squares.

        Two-pass: (i) unweighted mean to seed residual scale; (ii) one
        biweight-reweighted mean at the conventional 4.685 breakdown
        constant.  Returns the final ``(offset, weights, residuals)``
        triple where ``residuals`` is the per-correspondence
        ``(d - (c + offset))`` array.
        """
        n = det_inliers.shape[0]
        weights0 = np.ones(n, dtype=np.float64)
        offset0 = _solve_translation(det_inliers, cat_inliers, weights0)
        residuals0 = det_inliers - cat_inliers - np.asarray(offset0, np.float64)[None, :]
        distances0 = np.hypot(residuals0[:, 0], residuals0[:, 1])
        scale = float(np.median(distances0)) if distances0.size > 0 else 0.0
        if scale <= 0.0:
            # Perfect fit -- no scatter -- biweight weights are unity by
            # construction (every residual is zero).
            return offset0, weights0, residuals0
        scaled = distances0 / scale
        weights = tukey_biweight_weights(scaled, c=DEFAULT_TUKEY_C)
        if float(weights.sum()) <= 0.0:
            return offset0, weights0, residuals0
        offset = _solve_translation(det_inliers, cat_inliers, weights)
        residuals = det_inliers - cat_inliers - np.asarray(offset, np.float64)[None, :]
        return offset, weights, residuals

    def _similarity_refit(
        self,
        det_inliers: NDArrayFloatType,
        cat_inliers: NDArrayFloatType,
    ) -> tuple[SimilarityFit, NDArrayFloatType]:
        """Run a Tukey-biweight-reweighted Procrustes / similarity fit.

        Two-pass: an unweighted Kabsch fit seeds the residual scale; a
        biweight-reweighted Kabsch fit at the conventional 4.685
        breakdown constant produces the final ``(rotation, translation)``
        pair.  Falls back to the unweighted fit when every residual
        survives at full weight (a perfect fit) or when the biweight
        weights total zero.

        Returns:
            ``(SimilarityFit, weights)`` -- the converged fit plus the
            per-correspondence weights used in the final iteration.
        """
        n = det_inliers.shape[0]
        weights0 = np.ones(n, dtype=np.float64)
        seed = similarity_transform_fit(det_inliers, cat_inliers, weights0)
        distances0 = np.hypot(seed.residuals_vu[:, 0], seed.residuals_vu[:, 1])
        scale = float(np.median(distances0)) if distances0.size > 0 else 0.0
        if scale <= 0.0:
            return seed, weights0
        scaled = distances0 / scale
        weights = tukey_biweight_weights(scaled, c=DEFAULT_TUKEY_C)
        if float(weights.sum()) <= 0.0:
            return seed, weights0
        refined = similarity_transform_fit(det_inliers, cat_inliers, weights)
        return refined, weights

    def _build_covariance(
        self, *, weights: NDArrayFloatType, residuals: NDArrayFloatType, n_params: int = 2
    ) -> NDArrayFloatType:
        """Return the per-axis covariance of the translation estimate.

        Reduced-chi-square weighted-mean form.  With ``N`` weighted
        residuals and ``p = n_params`` fitted parameters (2 for the
        translation-only fit, 3 when an outer rotation is co-fitted),
        the per-axis reduced chi-square is

        ::

            chi2_nu_axis = sum_i w_i * r_axis_i**2 / max(N - p, 1)

        and the weighted-mean variance is ``chi2_nu_axis / sum(w_i)``.
        The ``max(N - p, 1)`` degrees-of-freedom factor inflates the
        variance when fewer points than parameters constrain the fit
        (an under-determined geometry cannot be reported as confident).
        A positive-definite floor of ``1 / sum(w_i)`` (pure
        inverse-precision) keeps the covariance non-degenerate in the
        noise-free case where every residual is zero.  Finally the
        uncalibrated ``model_error_floor_px**2`` is added to the
        diagonal (a no-op at the default 0.0).
        """
        total = float(weights.sum())
        if total <= 0.0:
            return np.eye(2, dtype=np.float64)
        n = residuals.shape[0]
        dof = max(n - n_params, 1)
        chi2_nu_v = float(np.sum(weights * residuals[:, 0] ** 2)) / dof
        chi2_nu_u = float(np.sum(weights * residuals[:, 1] ** 2)) / dof
        floor = 1.0 / total
        model_error = self.tuning.model_error_floor_px * self.tuning.model_error_floor_px
        cov_v = max(chi2_nu_v / total, floor) + model_error
        cov_u = max(chi2_nu_u / total, floor) + model_error
        return np.diag([cov_v, cov_u]).astype(np.float64)

    def _build_covariance_3dof(
        self,
        *,
        weights: NDArrayFloatType,
        residuals: NDArrayFloatType,
        cat_inliers: NDArrayFloatType,
    ) -> NDArrayFloatType:
        """Return the 3x3 covariance for the similarity-transform fit.

        Translation block follows :meth:`_build_covariance` with ``p =
        3`` (three parameters are co-fitted: dv, du, theta); the
        rotation diagonal is the inverse of the rotation Fisher
        information built from the per-vertex Jacobian of the residual
        with respect to theta.  For an inlier with lever arm
        ``(dv_i, du_i) = cat_i - cc`` about the (weighted) catalog
        centroid ``cc``, that Jacobian is the tangential lever-arm
        component ``(du_i, -dv_i)``, so with per-axis residual
        variances the information is

        ::

            I_theta = sum_i w_i * (du_i**2 / var_v + dv_i**2 / var_u)
            sigma_theta**2 = 1 / I_theta

        where each per-axis variance is the reduced chi-square of the
        fit residuals on that axis,

        ::

            var_axis = max(sum_i w_i r_axis_i**2 / max(N - 3, 1), 1.0)

        floored at 1 px**2 -- the same positive-definite floor the
        translation block applies -- so a noise-free fit cannot report
        a degenerate rotation variance.  This is exact for anisotropic
        residuals (``var_v != var_u``); in the isotropic limit it
        reduces to the classic lever-arm form
        ``chi2_nu_residual / sum_i w_i * |cat_i - cc|**2``.
        Cross-terms are zero -- with the rotation taken about the
        weighted catalog centroid the translation and rotation
        parameters of a Procrustes fit are uncorrelated.  Whenever the
        catalog spread is too small to constrain rotation (numerically
        zero information, e.g. coincident inliers) the rotation
        diagonal collapses to the rotation-unobservable sentinel so
        ``pinvh`` cleanly drops the rotation contribution.
        """
        cov_2x2 = self._build_covariance(weights=weights, residuals=residuals, n_params=3)
        total = float(weights.sum())
        if total <= 0.0:
            return embed_rotation_unobservable(cov_2x2)
        cat_c_v = float(np.sum(weights * cat_inliers[:, 0]) / total)
        cat_c_u = float(np.sum(weights * cat_inliers[:, 1]) / total)
        dv = cat_inliers[:, 0] - cat_c_v
        du = cat_inliers[:, 1] - cat_c_u
        n = residuals.shape[0]
        dof = max(n - 3, 1)
        var_v = max(float(np.sum(weights * residuals[:, 0] ** 2)) / dof, 1.0)
        var_u = max(float(np.sum(weights * residuals[:, 1] ** 2)) / dof, 1.0)
        fisher_theta = float(np.sum(weights * (du * du / var_v + dv * dv / var_u)))
        if fisher_theta <= 0.0:
            sigma_theta_sq = ROTATION_UNOBSERVABLE_VARIANCE
        else:
            sigma_theta_sq = 1.0 / fisher_theta
        cov = np.zeros((3, 3), dtype=np.float64)
        cov[:2, :2] = cov_2x2
        cov[2, 2] = sigma_theta_sq
        return cov

    def _evaluate_confidence(
        self,
        *,
        diagnostics: StarFieldDiagnostics,
        at_edge: bool,
        spurious: bool,
    ) -> float:
        """Run the YAML confidence formula and emit a per-term breakdown."""
        assert self.confidence_spec is not None
        confidence, breakdown = evaluate_sigmoid_combination(
            self.confidence_spec,
            _StarFieldConfidenceContext(
                at_edge=at_edge, spurious=spurious, diagnostics=diagnostics
            ),
            technique_name=self.name,
            return_breakdown=True,
        )
        log_confidence_breakdown(self.logger, breakdown)
        return float(confidence)

    def _fail(
        self,
        *,
        features: list[NavFeature],
        reason: str,
        diagnostics: StarFieldDiagnostics,
        fit_rotation: bool = False,
    ) -> NavTechniqueResult:
        """Return a zero-confidence spurious result with the supplied reason."""
        self.logger.info('Reporting spurious result: %s', reason)
        return self._spurious_result(
            feature_ids=tuple(f.feature_id for f in features),
            diagnostics=diagnostics,
            fit_rotation=fit_rotation,
        )
