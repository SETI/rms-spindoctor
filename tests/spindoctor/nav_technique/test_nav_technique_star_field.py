"""End-to-end and helper-level tests for ``StarFieldFromCatalogNav``."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import cast

import numpy as np
import pytest
from psfmodel import GaussianPSF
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
from spindoctor.feature.flags import StarFlags
from spindoctor.nav_technique import nav_technique_star_field as star_field_module
from spindoctor.nav_technique.diagnostics import StarFieldDiagnostics
from spindoctor.nav_technique.nav_technique import ROTATION_UNOBSERVABLE_VARIANCE, NavTechnique
from spindoctor.nav_technique.nav_technique_star_field import (
    StarFieldFromCatalogNav,
    _agreement_angles,
    _binomial_upper_tail,
    _canonical_triplet_order,
    _chance_agreement_floor,
    _detect_image_sources,
    _DetectedSource,
    _enumerate_triplets,
    _hash_distance_sq,
    _matcher_cohort,
    _optimal_inlier_assignment,
    _solve_translation,
    _star_photometry_saturated,
    _triplet_hash,
    _wide_offset_false_lock_expectation,
)


def _star_field_image(
    star_centers: list[tuple[float, float]],
    *,
    draw: DrawGaussianStarFactory,
    shape: tuple[int, int] = (300, 300),
    peak_dn: float = 200.0,
    sigma: float = 1.2,
) -> np.ndarray:
    """Return an image with planted Gaussian stars at the supplied centers."""
    image = np.zeros(shape, dtype=np.float64)
    for cv, cu in star_centers:
        draw(image, (cv, cu), peak_dn=peak_dn, sigma=sigma)
    return image


def _make_star_field_features(
    centers: list[tuple[float, float]],
    *,
    make_feature: NavFeatureFactory,
    offset: tuple[float, float],
    snrs: list[float] | None = None,
) -> list[NavFeature]:
    """Build a STAR feature per planted center, predicted at ``center - offset``.

    ``offset`` is the planted ``(dv, du)`` translation: predicted at
    position ``center - offset`` so that the technique recovers
    ``offset``.
    """
    if snrs is None:
        snrs = [40.0 - 0.5 * i for i in range(len(centers))]
    features: list[NavFeature] = []
    for i, (cv, cu) in enumerate(centers):
        pred = (cv - offset[0], cu - offset[1])
        features.append(
            make_feature(
                f'star:UCAC4:{i}',
                predicted_vu=pred,
                predicted_snr=snrs[i],
            )
        )
    return features


# ---------------------------------------------------------------------------
# Sub-piece 1 — source detection.
# ---------------------------------------------------------------------------


def test_detect_image_sources_finds_planted_stars(
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """The matched-filter detector recovers planted Gaussian peaks.

    The stars are planted at whole pixel centric positions on a noise-free
    frame, so each one is symmetric about the pixel it sits on and the moment
    centroid returns that position exactly.  The bound is what the finite
    centroid box leaves, and is far below the half pixel that separates the
    two coordinate systems.

    Parameters:
        draw_gaussian_star: Stamps a Gaussian source onto a frame in place.
    """
    centers = [(50.0, 60.0), (120.0, 80.0), (200.0, 220.0)]
    image = _star_field_image(centers, draw=draw_gaussian_star)
    detected = _detect_image_sources(
        image,
        image_noise_sigma=1.0,
        sigma_px=1.2,
        detection_sigma=4.0,
        centroid_box_half_px=3,
        isolation_inner_px=4,
        isolation_outer_px=6,
        isolation_max_ratio=0.5,
        saturated_mask=None,
        missing_mask=np.zeros(image.shape, dtype=bool),
        isolation_min_valid_fraction=0.5,
        min_energy_fraction=0.75,
    )
    assert len(detected) == 3
    detected_centers = sorted((s.v, s.u) for s in detected)
    expected = sorted(centers)
    for got, want in zip(detected_centers, expected, strict=True):
        assert got[0] == pytest.approx(want[0], abs=0.01)
        assert got[1] == pytest.approx(want[1], abs=0.01)


def test_detect_image_sources_measures_the_sky_from_the_pixels_read(
    draw_gaussian_star: DrawGaussianStarFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Lost pixels around a star do not lower the sky its moment is measured against.

    A saturated star sits where part of its box is lost and its fit fails, so the moment
    runs.  The median of the whole box would be pulled by the lost pixels, but the
    centroid is the one the same star has on a dark sky.

    Parameters:
        draw_gaussian_star: Stamps a Gaussian source onto a frame in place.
        monkeypatch: Makes the masked fit fail to return a center.
    """
    monkeypatch.setattr(star_field_module, 'centroid_fit_masked', lambda *a, **k: None)
    center = (150.0, 150.0)
    missing = np.zeros((300, 300), dtype=bool)
    missing[:, 152:] = True
    clipped = np.zeros((300, 300), dtype=bool)
    clipped[150, 150] = True
    centroids = []
    for sky in (0.0, 50.0):
        image = _star_field_image([center], draw=draw_gaussian_star)
        image += sky
        image[missing] = 0.0
        detected = _detect_image_sources(
            image,
            image_noise_sigma=1.0,
            sigma_px=1.2,
            detection_sigma=4.0,
            centroid_box_half_px=3,
            isolation_inner_px=4,
            isolation_outer_px=6,
            isolation_max_ratio=10.0,
            saturated_mask=clipped,
            missing_mask=missing,
            isolation_min_valid_fraction=0.5,
            min_energy_fraction=0.75,
        )
        assert len(detected) == 1
        centroids.append((detected[0].v, detected[0].u))
    assert centroids[1] == pytest.approx(centroids[0], abs=1e-6)


def test_matcher_cohort_is_the_brightest_without_agreement_beyond_chance() -> None:
    """With no detection agreeing with the catalog beyond chance, the brightest are taken."""
    detected = [_DetectedSource(v=40.0 * i, u=7.0 * i, peak_dn=100.0 - i) for i in range(6)]
    cohort, n_agreeing = _matcher_cohort(
        detected,
        np.asarray([[500.0, 500.0], [600.0, 300.0], [700.0, 100.0]]),
        margin_vu=(20, 20),
        tolerance_px=2.0,
        max_sources=4,
        false_lock_budget=0.01,
        smear_px=0.0,
        max_rotation_rad=0.0,
        pivot_vu=(0.0, 0.0),
    )
    assert cohort == detected[:4]
    assert n_agreeing == 0


@pytest.mark.parametrize(
    ('smear_px', 'n_expected', 'takes_stars'), [(4.0, 5, True), (4.5, 0, False)]
)
def test_matcher_cohort_takes_agreement_only_for_point_stars(
    smear_px: float, n_expected: int, takes_stars: bool
) -> None:
    """Agreement chooses the cohort only while the smear stays within the tolerance's diameter.

    Five faint detections sit on five catalog stars at one offset and five brighter hits
    lie outside every search window.  Smeared to 4 px, twice the 2 px tolerance, the stars
    still count as points and the five agreeing detections are taken; smeared further, a
    star's detections would agree along its trail, so the brightest are taken instead.

    Parameters:
        smear_px: The stars' expected smear length in pixels.
        n_expected: The number of agreeing detections the cohort should report.
        takes_stars: Whether the cohort is the five agreeing detections (else the hits).
    """
    cat = np.asarray(
        [[100.0, 100.0], [200.0, 150.0], [150.0, 300.0], [300.0, 300.0], [50.0, 250.0]]
    )
    hits = [_DetectedSource(v=900.0 + 9.0 * i, u=900.0, peak_dn=500.0 - i) for i in range(5)]
    stars = [_DetectedSource(v=v + 5.0, u=u + 5.0, peak_dn=50.0) for v, u in cat]
    cohort, n_agreeing = _matcher_cohort(
        hits + stars,
        cat,
        margin_vu=(20, 20),
        tolerance_px=2.0,
        max_sources=5,
        false_lock_budget=0.01,
        smear_px=smear_px,
        max_rotation_rad=0.0,
        pivot_vu=(0.0, 0.0),
    )
    assert n_agreeing == n_expected
    assert cohort == (stars if takes_stars else hits)


def test_chance_agreement_floor_matches_the_poisson_tail() -> None:
    """The floor is the first count whose chance tail fits the budget.

    With 101 pairs over a window that puts 0.1 other pairs within the tolerance of each,
    101 pairs times ``P(Poisson(0.1) >= 3)`` is 0.0156, over the 0.01 budget, and times
    ``P(Poisson(0.1) >= 4)`` is 0.0004, so five agreeing stars (four besides one's own)
    is the floor.
    """
    window_area = 100 * math.pi * 2.0**2 / 0.1
    floor = _chance_agreement_floor(
        101, window_area_px2=window_area, tolerance_px=2.0, false_lock_budget=0.01
    )
    assert floor == 5


def test_detect_image_sources_returns_empty_when_blank() -> None:
    """A blank image yields no detections."""
    image = np.zeros((100, 100), dtype=np.float64)
    detected = _detect_image_sources(
        image,
        image_noise_sigma=1.0,
        sigma_px=1.2,
        detection_sigma=4.0,
        centroid_box_half_px=3,
        isolation_inner_px=4,
        isolation_outer_px=6,
        isolation_max_ratio=0.5,
        saturated_mask=None,
        missing_mask=np.zeros(image.shape, dtype=bool),
        isolation_min_valid_fraction=0.5,
        min_energy_fraction=0.75,
    )
    assert detected == []


def test_detect_image_sources_ranks_a_star_above_a_brighter_ridge(
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """A faint star outranks a bright ridge, whose pixels are not isolated sources.

    The ridge stands for a ring crossing the frame: every pixel along it is a
    local maximum far brighter than the star, so ranking by raw response would
    fill the source list with it.

    Parameters:
        draw_gaussian_star: Stamps a Gaussian source onto a frame in place.
    """
    image = np.zeros((120, 120), dtype=np.float64)
    image[:, 80:83] = 1000.0
    draw_gaussian_star(image, (40.0, 30.0), peak_dn=50.0, sigma=1.2)
    detected = _detect_image_sources(
        image,
        image_noise_sigma=1.0,
        sigma_px=1.2,
        detection_sigma=4.0,
        centroid_box_half_px=3,
        isolation_inner_px=4,
        isolation_outer_px=6,
        isolation_max_ratio=0.5,
        saturated_mask=None,
        missing_mask=np.zeros(image.shape, dtype=bool),
        isolation_min_valid_fraction=0.5,
        min_energy_fraction=0.75,
    )
    assert len(detected) == 1
    assert detected[0].v == pytest.approx(40.0, abs=0.01)
    assert detected[0].u == pytest.approx(30.0, abs=0.01)


# ---------------------------------------------------------------------------
# Sub-piece 2 — triplet hashing.
# ---------------------------------------------------------------------------


def test_triplet_hash_is_translation_invariant() -> None:
    """The hash does not change when every vertex is translated by the same offset."""
    a = (10.0, 20.0)
    b = (12.0, 35.0)
    c = (40.0, 22.0)
    h1 = _triplet_hash(a, b, c)
    h2 = _triplet_hash(
        (a[0] + 7.0, a[1] - 3.0),
        (b[0] + 7.0, b[1] - 3.0),
        (c[0] + 7.0, c[1] - 3.0),
    )
    assert h1 is not None
    assert h2 is not None
    for v1, v2 in zip(h1, h2, strict=True):
        assert v1 == pytest.approx(v2)


def test_triplet_hash_is_uniform_scale_invariant() -> None:
    """Multiplying every vertex by a constant scale leaves the hash unchanged."""
    a = (10.0, 20.0)
    b = (12.0, 35.0)
    c = (40.0, 22.0)
    s = 3.7
    h1 = _triplet_hash(a, b, c)
    h2 = _triplet_hash(
        (a[0] * s, a[1] * s),
        (b[0] * s, b[1] * s),
        (c[0] * s, c[1] * s),
    )
    assert h1 is not None
    assert h2 is not None
    for v1, v2 in zip(h1, h2, strict=True):
        assert v1 == pytest.approx(v2)


def test_triplet_hash_drops_collinear() -> None:
    """A triplet with two coincident points is rejected (None)."""
    h = _triplet_hash((10.0, 10.0), (10.0, 10.0), (20.0, 20.0))
    assert h is None


def test_enumerate_triplets_yields_one_per_unordered_set() -> None:
    """Each unordered triplet appears once, apex opposite the longest side."""
    points = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (5.0, 5.0)]
    brightness_rank = [0, 1, 2, 3]
    triplets = _enumerate_triplets(points, brightness_rank)
    # C(4,3) = 4 triplets.
    assert len(triplets) == 4
    seen_keys: set[tuple[int, int, int]] = set()
    for t in triplets:
        # A sits opposite the longest side (the side b--c is longest).
        pa = points[t.idx_a]
        pb = points[t.idx_b]
        pc = points[t.idx_c]
        opp_a = math.hypot(pb[0] - pc[0], pb[1] - pc[1])
        opp_b = math.hypot(pa[0] - pc[0], pa[1] - pc[1])
        opp_c = math.hypot(pa[0] - pb[0], pa[1] - pb[1])
        assert opp_a == max(opp_a, opp_b, opp_c)
        # B's opposite side is at least C's opposite side.
        assert opp_b >= opp_c
        # Unordered triplet seen once.
        ordered = sorted([t.idx_a, t.idx_b, t.idx_c])
        key = (ordered[0], ordered[1], ordered[2])
        assert key not in seen_keys
        seen_keys.add(key)


def test_enumerate_triplets_order_is_rotation_stable_on_equal_brightness() -> None:
    """Equal-brightness triplet canonicalisation is stable under rotation.

    A brightness-keyed apex would break the tie arbitrarily and flip the
    labeling when the field rotates; the geometric order canonicalises to
    the same physical vertex assignment for a triangle and any rotated copy.
    """
    points = [(0.0, 0.0), (30.0, 4.0), (10.0, 25.0)]
    equal_brightness = [0, 0, 0]
    base = _enumerate_triplets(points, equal_brightness)
    assert len(base) == 1
    theta = math.radians(37.0)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    rotated = [(cos_t * v - sin_t * u, sin_t * v + cos_t * u) for v, u in points]
    rotated_triplets = _enumerate_triplets(rotated, equal_brightness)
    assert len(rotated_triplets) == 1
    # The apex-first index order is identical before and after rotation.
    assert (base[0].idx_a, base[0].idx_b, base[0].idx_c) == (
        rotated_triplets[0].idx_a,
        rotated_triplets[0].idx_b,
        rotated_triplets[0].idx_c,
    )


def test_enumerate_triplets_order_independent_of_brightness_ranking() -> None:
    """Two brightness rankings produce the same scalene-triangle apex order.

    With a scalene triangle the geometry fixes the vertex order regardless
    of how brightness ranks the vertices, so a re-ranking (the equal-vmag
    seed lottery) cannot change which correspondences the matcher forms.
    """
    points = [(0.0, 0.0), (30.0, 4.0), (10.0, 25.0)]
    order_one = _enumerate_triplets(points, [0, 1, 2])
    order_two = _enumerate_triplets(points, [2, 0, 1])
    assert (order_one[0].idx_a, order_one[0].idx_b, order_one[0].idx_c) == (
        order_two[0].idx_a,
        order_two[0].idx_b,
        order_two[0].idx_c,
    )


def test_canonical_triplet_order_isosceles_breaks_tie_on_brightness() -> None:
    """An isosceles triangle breaks the equal-opposite-side tie on brightness.

    Vertices 0 and 1 have equal-length opposite sides, so geometry alone cannot
    order them; the documented fallback orders the tied pair by brightness rank
    ascending. With vertex 0 the brighter (lower rank), it precedes vertex 1.
    """
    points = [(0.0, 0.0), (10.0, 0.0), (5.0, 8.0)]
    order = _canonical_triplet_order(points, (0, 1, 2), [0, 1, 2])
    assert order == (2, 0, 1)


def test_canonical_triplet_order_isosceles_tie_follows_brightness_rank() -> None:
    """Reversing the tied pair's brightness rank swaps their canonical order.

    The apex (vertex 2, opposite the longest side) is fixed by geometry, but
    the two equal-opposite-side vertices are ordered by brightness rank, so
    ranking vertex 1 brighter than vertex 0 places it first.
    """
    points = [(0.0, 0.0), (10.0, 0.0), (5.0, 8.0)]
    order = _canonical_triplet_order(points, (0, 1, 2), [1, 0, 2])
    assert order == (2, 1, 0)


def test_hash_distance_sq_zero_for_identical_hashes() -> None:
    """``_hash_distance_sq(h, h, ...)`` is exactly zero."""
    h = (1.5, 2.5, 0.7)
    d_sq = _hash_distance_sq(h, h, ratio_weight=1.0, angle_weight=1.0)
    assert d_sq == 0.0


# ---------------------------------------------------------------------------
# Helper-level translation solve and inlier counting.
# ---------------------------------------------------------------------------


def test_solve_translation_recovers_constant_offset() -> None:
    """Constant per-correspondence offset is recovered as the weighted mean."""
    catalog = np.asarray([[10.0, 20.0], [30.0, 50.0], [70.0, 110.0]], dtype=np.float64)
    planted = (4.0, -2.5)
    detection = catalog + np.asarray(planted)
    weights = np.ones(3, dtype=np.float64)
    dv, du = _solve_translation(detection, catalog, weights)
    assert dv == pytest.approx(planted[0])
    assert du == pytest.approx(planted[1])


def test_optimal_inlier_assignment_under_perfect_offset() -> None:
    """Every detection is an inlier when the offset perfectly aligns the catalog."""
    catalog = np.asarray([[10.0, 20.0], [30.0, 50.0], [70.0, 110.0]], dtype=np.float64)
    offset = (4.0, -2.5)
    detections = catalog + np.asarray(offset)
    n_inliers, pairs = _optimal_inlier_assignment(
        detections, catalog, offset_vu=offset, tolerance_px=0.5
    )
    assert n_inliers == 3
    assert sorted(pairs) == [(0, 0), (1, 1), (2, 2)]


def test_optimal_inlier_assignment_does_not_double_match() -> None:
    """Each catalog star matches at most one detection; the closer detection wins."""
    catalog = np.asarray([[10.0, 20.0]], dtype=np.float64)
    detections = np.asarray([[10.0, 20.0], [10.5, 19.9]], dtype=np.float64)
    n_inliers, pairs = _optimal_inlier_assignment(
        detections, catalog, offset_vu=(0.0, 0.0), tolerance_px=2.0
    )
    assert n_inliers == 1
    assert pairs == [(0, 0)]


def test_optimal_inlier_assignment_resolves_competing_detections() -> None:
    """Two detections competing for one catalog star pair off one-to-one.

    Detection 0 at (2.5, 0) is nearest to catalog star 1 at (4, 0); a
    greedy sweep in detection order would consume star 1 for detection
    0 and leave detection 1 at (4.5, 0) with only star 0 at (0, 0),
    which is beyond tolerance -- one inlier.  The maximum-cardinality
    assignment pairs detection 0 with star 0 (distance 2.5) and
    detection 1 with star 1 (distance 0.5) -- two inliers.
    """
    catalog = np.asarray([[0.0, 0.0], [4.0, 0.0]], dtype=np.float64)
    detections = np.asarray([[2.5, 0.0], [4.5, 0.0]], dtype=np.float64)
    n_inliers, pairs = _optimal_inlier_assignment(
        detections, catalog, offset_vu=(0.0, 0.0), tolerance_px=3.0
    )
    assert n_inliers == 2
    assert pairs == [(0, 0), (1, 1)]


def test_optimal_inlier_assignment_is_order_independent() -> None:
    """Reversing the detection ordering leaves the assignment unchanged.

    Same competing-detection geometry as above with the detection rows
    swapped: the inlier count and the (detection, catalog) pairing set
    must be identical up to the detection reindexing.
    """
    catalog = np.asarray([[0.0, 0.0], [4.0, 0.0]], dtype=np.float64)
    detections = np.asarray([[4.5, 0.0], [2.5, 0.0]], dtype=np.float64)
    n_inliers, pairs = _optimal_inlier_assignment(
        detections, catalog, offset_vu=(0.0, 0.0), tolerance_px=3.0
    )
    assert n_inliers == 2
    assert pairs == [(0, 1), (1, 0)]


def test_optimal_inlier_assignment_prefers_min_residual_at_equal_cardinality() -> None:
    """Among maximum-cardinality assignments the lowest total residual wins."""
    catalog = np.asarray([[0.0, 0.0], [1.0, 0.0]], dtype=np.float64)
    detections = np.asarray([[0.1, 0.0], [0.9, 0.0]], dtype=np.float64)
    n_inliers, pairs = _optimal_inlier_assignment(
        detections, catalog, offset_vu=(0.0, 0.0), tolerance_px=2.0
    )
    assert n_inliers == 2
    assert pairs == [(0, 0), (1, 1)]


def test_optimal_inlier_assignment_empty_inputs() -> None:
    """Empty detection or catalog arrays produce zero inliers."""
    empty = np.zeros((0, 2), dtype=np.float64)
    catalog = np.asarray([[1.0, 2.0]], dtype=np.float64)
    n_inliers, pairs = _optimal_inlier_assignment(
        empty, catalog, offset_vu=(0.0, 0.0), tolerance_px=1.0
    )
    assert n_inliers == 0
    assert pairs == []


# ---------------------------------------------------------------------------
# Sub-piece 3 / 4 — RANSAC + verification (technique-level).
# ---------------------------------------------------------------------------


def test_star_field_recovers_planted_offset(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """RANSAC + Tukey refit recovers a planted translation on a clean field."""
    centers = [
        (60.0, 80.0),
        (110.0, 130.0),
        (180.0, 90.0),
        (220.0, 200.0),
        (90.0, 240.0),
        (250.0, 70.0),
    ]
    image = _star_field_image(centers, draw=draw_gaussian_star, shape=(320, 320))
    planted = (3.0, -2.5)
    features = _make_star_field_features(centers, make_feature=make_star_feature, offset=planted)
    technique = StarFieldFromCatalogNav()
    context = make_nav_context(image, extfov_margin_vu=(32, 32))
    feasibility = technique.is_feasible(features)
    assert feasibility.feasible is True
    result = technique.navigate(features, context)
    assert result.spurious is False
    assert result.offset_px[0] == pytest.approx(planted[0], abs=0.5)
    assert result.offset_px[1] == pytest.approx(planted[1], abs=0.5)
    assert isinstance(result.diagnostics, StarFieldDiagnostics)
    assert result.diagnostics.n_inliers >= 6


def test_star_field_matches_stars_outshone_by_hits_of_their_width(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """Stars fainter than more hits than the matcher takes are still matched.

    Forty hits as wide as a star and five times as bright stand for a raw frame's
    cosmic rays, whose charge spreads over a star's width, so neither shape nor
    brightness tells them from the stars.  Only the stars agree with the catalog
    at one offset.

    Parameters:
        make_nav_context: Builds a populated NavContext around an image.
        make_star_feature: Builds a STAR feature.
        draw_gaussian_star: Stamps a Gaussian source onto a frame in place.
    """
    centers = [
        (60.0, 80.0),
        (110.0, 130.0),
        (180.0, 90.0),
        (220.0, 200.0),
        (90.0, 240.0),
        (250.0, 70.0),
        (320.0, 300.0),
        (300.0, 160.0),
    ]
    image = _star_field_image(centers, draw=draw_gaussian_star, shape=(400, 400), peak_dn=60.0)
    rng = np.random.default_rng(1146)
    taken = list(centers)
    while len(taken) < len(centers) + 40:
        hit = (float(rng.integers(10, 390)), float(rng.integers(10, 390)))
        if all(math.hypot(hit[0] - v, hit[1] - u) > 12.0 for v, u in taken):
            taken.append(hit)
            draw_gaussian_star(image, hit, peak_dn=300.0, sigma=1.2)
    planted = (6.0, -4.0)
    features = _make_star_field_features(centers, make_feature=make_star_feature, offset=planted)
    result = StarFieldFromCatalogNav().navigate(
        features, make_nav_context(image, extfov_margin_vu=(32, 32))
    )
    assert result.spurious is False
    assert result.offset_px[0] == pytest.approx(planted[0], abs=0.1)
    assert result.offset_px[1] == pytest.approx(planted[1], abs=0.1)


def test_wide_offset_fallback_takes_the_brightest_detections(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """The wide-offset fallback ignores the sources agreement put in the triplet cohort.

    Four stars agree with the catalog, too few for the triplet matcher, and only the
    brightest is among the 30 brightest sources.  The fallback's chance model holds for
    sources chosen by brightness alone, so it finds one inlier among those and refuses.

    Parameters:
        make_nav_context: Builds a populated NavContext around an image.
        make_star_feature: Builds a STAR feature.
        draw_gaussian_star: Stamps a Gaussian source onto a frame in place.
    """
    centers = [(80.0, 90.0), (300.0, 120.0), (150.0, 310.0), (320.0, 300.0)]
    image = np.zeros((400, 400), dtype=np.float64)
    for i, center in enumerate(centers):
        draw_gaussian_star(image, center, peak_dn=400.0 if i == 0 else 60.0, sigma=1.2)
    rng = np.random.default_rng(764)
    taken = list(centers)
    while len(taken) < len(centers) + 40:
        hit = (float(rng.integers(10, 390)), float(rng.integers(10, 390)))
        if all(math.hypot(hit[0] - v, hit[1] - u) > 12.0 for v, u in taken):
            taken.append(hit)
            draw_gaussian_star(image, hit, peak_dn=200.0, sigma=1.2)
    features = _make_star_field_features(
        centers, make_feature=make_star_feature, offset=(20.0, -30.0)
    )
    result = StarFieldFromCatalogNav().navigate(
        features, make_nav_context(image, extfov_margin_vu=(60, 60))
    )
    assert result.spurious is True


def test_wide_offset_fallback_runs_when_the_cohort_has_no_triplet(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cohort with no valid triplet still reaches the fallback on the brightest sources.

    The cohort is four collinear detections, so it has no triplet, while the catalog and
    the brightest detections do.

    Parameters:
        make_nav_context: Builds a populated NavContext around an image.
        make_star_feature: Builds a STAR feature.
        monkeypatch: Replaces the fallback with a recorder that never finds a lock.
    """
    calls: list[int] = []

    def fake_wide(self: StarFieldFromCatalogNav, **kwargs: object) -> None:
        calls.append(len(cast(np.ndarray, kwargs['det_points_arr'])))

    monkeypatch.setattr(StarFieldFromCatalogNav, '_wide_offset_asterism_match', fake_wide)
    technique = StarFieldFromCatalogNav()
    features = _make_star_field_features(
        [(80.0, 90.0), (300.0, 120.0), (150.0, 310.0), (320.0, 300.0)],
        make_feature=make_star_feature,
        offset=(0.0, 0.0),
    )
    line = [_DetectedSource(v=50.0 + 20.0 * i, u=50.0, peak_dn=10.0) for i in range(4)]
    spread = [
        _DetectedSource(v=v, u=u, peak_dn=100.0)
        for v, u in [(80.0, 90.0), (300.0, 120.0), (150.0, 310.0)]
    ]
    technique._match_and_fit(
        features=features,
        detected=line,
        brightest=spread,
        ranked_catalog=features,
        context=make_nav_context(np.zeros((400, 400), dtype=np.float64)),
        n_detected_sources=len(line),
        n_catalog_predicted=len(features),
    )
    assert calls == [3]


def test_star_field_centers_saturated_stars(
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
    features = _make_star_field_features(actual, make_feature=make_star_feature, offset=planted)
    context = replace(make_nav_context(image), saturation_mask_ext=clipped)
    result = StarFieldFromCatalogNav().navigate(features, context)
    assert math.hypot(result.offset_px[0] - planted[0], result.offset_px[1] - planted[1]) < 0.002


@pytest.mark.parametrize(('smear_px', 'recovers'), [(8.5, True), (0.0, False)])
def test_star_field_isolates_smeared_stars_at_their_smear(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
    smear_px: float,
    recovers: bool,
) -> None:
    """A field streaked over 8 rows is detected when its stars carry that smear."""
    centers = [
        (60.0, 80.0),
        (110.0, 130.0),
        (180.0, 90.0),
        (220.0, 200.0),
        (90.0, 240.0),
        (250.0, 70.0),
    ]
    image = np.zeros((320, 320), dtype=np.float64)
    for cv, cu in centers:
        for step in np.linspace(-4.0, 4.0, 17):
            draw_gaussian_star(image, (cv + step, cu), peak_dn=25.0, sigma=1.0)
    planted = (3.0, -2.5)
    features = [
        replace(f, flags=replace(cast(StarFlags, f.flags), smear_length_px=smear_px))
        for f in _make_star_field_features(centers, make_feature=make_star_feature, offset=planted)
    ]
    context = make_nav_context(image, extfov_margin_vu=(32, 32))
    result = StarFieldFromCatalogNav().navigate(features, context)
    assert (result.spurious is False) is recovers


def test_star_field_is_deterministic_across_two_invocations(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """Two back-to-back invocations on the same obs return bit-identical fits."""
    centers = [
        (60.0, 80.0),
        (110.0, 130.0),
        (180.0, 90.0),
        (220.0, 200.0),
        (90.0, 240.0),
        (250.0, 70.0),
    ]
    image = _star_field_image(centers, draw=draw_gaussian_star, shape=(320, 320))
    planted = (1.5, 2.0)
    features = _make_star_field_features(centers, make_feature=make_star_feature, offset=planted)
    technique = StarFieldFromCatalogNav()
    context = make_nav_context(image)
    result_a = technique.navigate(features, context)
    result_b = technique.navigate(features, context)
    assert result_a.offset_px == result_b.offset_px
    assert np.array_equal(result_a.covariance_px2, result_b.covariance_px2)
    assert result_a.confidence == result_b.confidence
    assert result_a.diagnostics == result_b.diagnostics


def test_star_field_infeasible_with_fewer_than_three_features(
    make_star_feature: NavFeatureFactory,
) -> None:
    """``is_feasible`` requires >= 3 usable STAR features."""
    feat_a = make_star_feature('star:UCAC4:A', predicted_vu=(50.0, 50.0), predicted_snr=40.0)
    feat_b = make_star_feature('star:UCAC4:B', predicted_vu=(80.0, 80.0), predicted_snr=35.0)
    technique = StarFieldFromCatalogNav()
    report = technique.is_feasible([feat_a, feat_b])
    assert report.feasible is False
    assert 'fewer_than_3_predicted_stars' in report.reason


def test_star_field_infeasible_when_all_stars_occluded(
    make_star_feature: NavFeatureFactory,
) -> None:
    """Stars marked in_body_silhouette are filtered out before feasibility."""
    features = [
        make_star_feature(
            f'star:UCAC4:{i}',
            predicted_vu=(50.0 + 30.0 * i, 60.0 + 25.0 * i),
            predicted_snr=30.0,
            in_body_silhouette=True,
        )
        for i in range(5)
    ]
    technique = StarFieldFromCatalogNav()
    report = technique.is_feasible(features)
    assert report.feasible is False
    assert 'fewer_than_3_predicted_stars' in report.reason


def test_star_field_returns_spurious_when_too_few_detections(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """Image with only 2 bright peaks fails the >= 3 detected-sources check."""
    image = _star_field_image(
        [(50.0, 50.0), (120.0, 130.0)], draw=draw_gaussian_star, shape=(200, 200)
    )
    centers = [(50.0, 50.0), (120.0, 130.0), (160.0, 80.0)]
    features = _make_star_field_features(centers, make_feature=make_star_feature, offset=(0.0, 0.0))
    technique = StarFieldFromCatalogNav()
    context = make_nav_context(image)
    result = technique.navigate(features, context)
    assert result.spurious is True
    assert isinstance(result.diagnostics, StarFieldDiagnostics)
    assert result.diagnostics.n_detected_sources == 2


def test_star_field_marks_at_edge_when_offset_hits_margin(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """An offset that hits the search-window edge is flagged + zero confidence."""
    centers = [
        (80.0, 80.0),
        (110.0, 130.0),
        (140.0, 90.0),
        (170.0, 200.0),
        (200.0, 70.0),
        (90.0, 240.0),
        (250.0, 130.0),
    ]
    image = _star_field_image(centers, draw=draw_gaussian_star, shape=(320, 320))
    margin = (8, 8)
    # Plant the offset on the V-axis margin.
    planted = (float(margin[0]), 0.0)
    features = _make_star_field_features(centers, make_feature=make_star_feature, offset=planted)
    technique = StarFieldFromCatalogNav()
    context = make_nav_context(image, extfov_margin_vu=margin)
    result = technique.navigate(features, context)
    # Translation hit the v-axis margin: at_edge fires and the
    # confidence formula's hard_zero_if pushes confidence to zero.
    assert result.at_edge is True
    assert result.confidence == pytest.approx(0.0)


def test_star_field_registered_with_navtechnique_registry() -> None:
    """``StarFieldFromCatalogNav`` self-registers on import."""
    assert StarFieldFromCatalogNav in NavTechnique._registry


# ---------------------------------------------------------------------------
# PSF-fit inlier refinement.
# ---------------------------------------------------------------------------


class _PSFProviderObs:
    """Obs stand-in exposing only ``star_psf`` (satisfies ``_StarPSFProvider``)."""

    def __init__(self, sigma: float) -> None:
        self._sigma = sigma

    def star_psf(self) -> GaussianPSF:
        return GaussianPSF(sigma=self._sigma)


def _render_eval_rect_star(
    image: np.ndarray, center_vu: tuple[float, float], *, peak_dn: float, sigma: float
) -> None:
    """Stamp a pixel-integrated Gaussian whose centroid lands at pixel-center ``center``.

    Uses the same ``eval_rect(offset + 0.5)`` convention as the production
    renderer, so a ``find_position`` fit (which reports the ``eval_rect``
    position) recovers ``center`` after the technique's half-pixel correction.
    """
    psf = GaussianPSF(sigma=sigma)
    cv, cu = center_vu
    v_int, u_int = int(cv), int(cu)
    half = 8
    stamp = psf.eval_rect(
        (half * 2 + 1, half * 2 + 1),
        offset=(cv - v_int + 0.5, cu - u_int + 0.5),
        scale=1.0,
        movement=(0.0, 0.0),
        movement_granularity=1.0,
    )
    stamp = stamp / float(stamp.max()) * peak_dn
    image[v_int - half : v_int + half + 1, u_int - half : u_int + half + 1] += stamp


def test_box_snr_zero_for_flat_image() -> None:
    """A flat box has no net signal, so its integrated SNR is zero."""
    image = np.full((40, 40), 17.0, dtype=np.float64)
    assert StarFieldFromCatalogNav._box_snr(image, 20, 20, 5, 4.0) == pytest.approx(0.0)


def test_box_snr_increases_with_source_brightness() -> None:
    """A brighter source yields a larger integrated SNR in the same box."""
    faint = np.full((40, 40), 20.0, dtype=np.float64)
    _render_eval_rect_star(faint, (20.0, 20.0), peak_dn=100.0, sigma=1.0)
    bright = np.full((40, 40), 20.0, dtype=np.float64)
    _render_eval_rect_star(bright, (20.0, 20.0), peak_dn=1000.0, sigma=1.0)
    snr_faint = StarFieldFromCatalogNav._box_snr(faint, 20, 20, 5, 4.0)
    snr_bright = StarFieldFromCatalogNav._box_snr(bright, 20, 20, 5, 4.0)
    assert snr_bright > snr_faint


def test_psf_refine_corrects_seeded_centroid_error(
    make_nav_context: NavContextFactory,
    retune: RetuneFactory,
) -> None:
    """PSF refinement pulls a deliberately-offset centroid back onto the star.

    Exercises the ``find_position`` path and the half-pixel ``eval_rect``
    convention: a noiseless star is planted at a sub-pixel center, the input
    centroid is seeded 0.3-0.4 px away, and the refined position must land back
    on the true center.
    """
    true_center = (30.37, 30.62)
    image = np.full((60, 60), 20.0, dtype=np.float64)
    _render_eval_rect_star(image, true_center, peak_dn=150.0, sigma=1.0)
    context = replace(make_nav_context(image), obs=_PSFProviderObs(1.0))
    retune(StarFieldFromCatalogNav, psf_refine_snr_max=1.0e18)  # refine whatever the SNR
    technique = StarFieldFromCatalogNav()
    seeded = np.array([[true_center[0] + 0.4, true_center[1] - 0.3]], dtype=np.float64)
    refined = technique._psf_refine_positions(seeded, context)
    assert refined[0, 0] == pytest.approx(true_center[0], abs=0.05)
    assert refined[0, 1] == pytest.approx(true_center[1], abs=0.05)


def test_psf_refine_keeps_moment_for_bright_source(
    make_nav_context: NavContextFactory,
    retune: RetuneFactory,
) -> None:
    """A source above the SNR ceiling keeps its moment centroid unchanged."""
    image = np.full((60, 60), 20.0, dtype=np.float64)
    _render_eval_rect_star(image, (30.4, 30.6), peak_dn=150.0, sigma=1.0)
    context = replace(make_nav_context(image), obs=_PSFProviderObs(1.0))
    retune(StarFieldFromCatalogNav, psf_refine_snr_max=0.0)  # every detection is "bright"
    technique = StarFieldFromCatalogNav()
    seeded = np.array([[30.8, 30.3]], dtype=np.float64)
    refined = technique._psf_refine_positions(seeded, context)
    assert np.array_equal(refined, seeded)


def test_psf_refine_keeps_centroid_of_saturated_star(
    make_nav_context: NavContextFactory,
    retune: RetuneFactory,
) -> None:
    """A detection whose fit box holds a saturated pixel keeps its centroid."""
    true_center = (30.37, 30.62)
    image = np.full((60, 60), 20.0, dtype=np.float64)
    _render_eval_rect_star(image, true_center, peak_dn=150.0, sigma=1.0)
    saturation_mask = np.zeros(image.shape, dtype=bool)
    saturation_mask[30, 31] = True
    context = replace(
        make_nav_context(image), obs=_PSFProviderObs(1.0), saturation_mask_ext=saturation_mask
    )
    retune(StarFieldFromCatalogNav, psf_refine_snr_max=1.0e18)  # refine whatever the SNR
    technique = StarFieldFromCatalogNav()
    seeded = np.array([[true_center[0] + 0.4, true_center[1] - 0.3]], dtype=np.float64)
    refined = technique._psf_refine_positions(seeded, context)
    assert np.array_equal(refined, seeded)


def test_psf_refine_keeps_centroid_of_star_with_lost_pixels(
    make_nav_context: NavContextFactory,
    retune: RetuneFactory,
) -> None:
    """A detection whose fit box holds a lost pixel keeps its masked centroid."""
    true_center = (30.37, 30.62)
    image = np.full((60, 60), 20.0, dtype=np.float64)
    _render_eval_rect_star(image, true_center, peak_dn=150.0, sigma=1.0)
    missing_mask = np.zeros(image.shape, dtype=bool)
    missing_mask[31, 28:33] = True
    image[missing_mask] = 0.0
    context = replace(
        make_nav_context(image), obs=_PSFProviderObs(1.0), missing_data_mask_ext=missing_mask
    )
    retune(StarFieldFromCatalogNav, psf_refine_snr_max=1.0e18)  # refine whatever the SNR
    technique = StarFieldFromCatalogNav()
    seeded = np.array([[true_center[0] + 0.4, true_center[1] - 0.3]], dtype=np.float64)
    refined = technique._psf_refine_positions(seeded, context)
    assert np.array_equal(refined, seeded)


def test_psf_refine_noop_when_obs_lacks_star_psf(
    make_nav_context: NavContextFactory,
) -> None:
    """Refinement is a no-op when the observation cannot supply a star PSF."""
    image = np.full((60, 60), 20.0, dtype=np.float64)
    _render_eval_rect_star(image, (30.4, 30.6), peak_dn=150.0, sigma=1.0)
    context = make_nav_context(image)  # obs is FakeObs, no star_psf method
    technique = StarFieldFromCatalogNav()
    seeded = np.array([[30.8, 30.3]], dtype=np.float64)
    refined = technique._psf_refine_positions(seeded, context)
    assert np.array_equal(refined, seeded)


# ---------------------------------------------------------------------------
# 3-DoF (Procrustes / similarity-transform) tests.
# ---------------------------------------------------------------------------

_ROLLED_FIELD_BORESIGHT_VU = (100.0, 170.0)
"""The boresight of the rolled star field, nominal frame, pixel corner, off the middle."""

_ROLLED_FIELD_CENTERS = (
    (80.0, 90.0),
    (170.0, 200.0),
    (200.0, 70.0),
    (90.0, 240.0),
    (250.0, 130.0),
    (60.0, 60.0),
    (260.0, 250.0),
)
"""Where the rolled star field's stars are drawn, extended frame."""

_FAR_FIELD_BORESIGHT_VU = (318.0, 318.0)
"""The boresight of the far star field, nominal frame, pixel corner: its 700 px middle."""

_FAR_FIELD_CENTERS = tuple(
    (
        boresight_ext_vu(_FAR_FIELD_BORESIGHT_VU)[0] + radius * math.sin(math.radians(angle)),
        boresight_ext_vu(_FAR_FIELD_BORESIGHT_VU)[1] + radius * math.cos(math.radians(angle)),
    )
    for radius, angle in [
        (300.0, 10.0),
        (290.0, 55.0),
        (310.0, 100.0),
        (295.0, 160.0),
        (305.0, 200.0),
        (285.0, 250.0),
        (300.0, 290.0),
        (310.0, 330.0),
    ]
)
"""Eight stars drawn 285 to 310 px from the far field's boresight, at uneven angles."""

_FAR_FIELD_THETA = math.radians(1.5)
"""The far field's planted turn, which moves each of its stars by about 8 px."""


def _rotated_star_field_fixture(
    *,
    draw: DrawGaussianStarFactory,
    make_feature: NavFeatureFactory,
    planted_offset: tuple[float, float],
    planted_theta: float,
    centers: tuple[tuple[float, float], ...] = _ROLLED_FIELD_CENTERS,
    shape: tuple[int, int] = (320, 320),
    boresight_vu: tuple[float, float] = _ROLLED_FIELD_BORESIGHT_VU,
) -> tuple[np.ndarray, list[NavFeature]]:
    """Build an image + catalog features for a planted rotation + translation.

    Each star predicted at ``x`` is drawn at ``B + R (x - B + d)``, with ``B`` the
    boresight, so the technique should report ``(planted_offset, planted_theta)``.  With
    the default stars and boresight the catalog centroid is about 220 px from pixel
    ``(0, 0)``, so converting from the wrong pivot misses by several pixels.

    Parameters:
        draw: Gaussian-star renderer fixture.
        make_feature: STAR-feature factory fixture.
        planted_offset: Planted ``(dv, du)`` translation in pixels.
        planted_theta: Planted camera roll in radians.
        centers: Where the stars are drawn, extended frame, pixel centric.
        shape: The extended image's shape.
        boresight_vu: The boresight, nominal frame, pixel corner.

    Returns:
        ``(image, features)`` ready for ``StarFieldFromCatalogNav.navigate``.
    """
    image = _star_field_image(list(centers), draw=draw, shape=shape)
    catalog_centers = [
        rolled_predicted_vu(
            center,
            boresight_vu=boresight_ext_vu(boresight_vu),
            roll_rad=planted_theta,
            offset_vu=planted_offset,
        )
        for center in centers
    ]
    snrs = [40.0 - 0.5 * i for i in range(len(catalog_centers))]
    features: list[NavFeature] = [
        make_feature(
            f'star:UCAC4:{i}',
            predicted_vu=catalog_centers[i],
            predicted_snr=snrs[i],
        )
        for i in range(len(catalog_centers))
    ]
    return image, features


def test_star_field_3dof_recovers_planted_rotation(
    draw_gaussian_star: DrawGaussianStarFactory,
    make_star_feature: NavFeatureFactory,
    make_nav_context: NavContextFactory,
    retune: RetuneFactory,
) -> None:
    """An above-floor planted rotation + translation is recovered normally."""
    # 1.0 deg is above the 0.75 deg roll/translation separability floor, so
    # the rotation must be reported with a genuine (non-sentinel) variance.
    planted_theta = math.radians(1.0)
    image, features = _rotated_star_field_fixture(
        draw=draw_gaussian_star,
        make_feature=make_star_feature,
        planted_offset=(1.5, -2.0),
        planted_theta=planted_theta,
    )
    # 1.0 deg of roll displaces the outermost stars by ~2.5 px relative to a
    # candidate triplet's pure-translation transform; widen the RANSAC inlier
    # tolerance so the rotation-induced residual does not evict inliers
    # before the Procrustes refit absorbs it.
    retune(StarFieldFromCatalogNav, inlier_tolerance_px=4.0)
    technique = StarFieldFromCatalogNav()
    context = make_nav_context(
        image,
        fit_camera_rotation=True,
        max_rotation_deg=5.0,
        boresight_vu=_ROLLED_FIELD_BORESIGHT_VU,
    )
    result = technique.navigate(features, context)
    assert result.spurious is False
    assert result.covariance_px2.shape == (3, 3)
    assert result.offset_px == pytest.approx((1.5, -2.0), abs=0.1)
    assert result.rotation_rad is not None
    assert result.rotation_rad == pytest.approx(planted_theta, abs=math.radians(0.2))
    assert result.sigma_rotation_rad is not None
    assert result.sigma_rotation_rad > 0.0
    assert result.covariance_px2[2, 2] < ROTATION_UNOBSERVABLE_VARIANCE
    assert isinstance(result.diagnostics, StarFieldDiagnostics)
    assert result.diagnostics.rotation_below_separability_floor is False


def test_star_field_3dof_sub_floor_rotation_reports_unobservable(
    draw_gaussian_star: DrawGaussianStarFactory,
    make_star_feature: NavFeatureFactory,
    make_nav_context: NavContextFactory,
) -> None:
    """A planted sub-floor roll is reported unobservable, never a confident zero.

    Below the ~0.75 deg roll/translation separability floor the fitted
    rotation is not separable from a translation (see the camera-roll
    section of the simulator report), so the rotation slot must carry the
    unobservable sentinel and the diagnostics flag -- not a small sigma.
    """
    planted_theta = math.radians(0.5)
    image, features = _rotated_star_field_fixture(
        draw=draw_gaussian_star,
        make_feature=make_star_feature,
        planted_offset=(1.5, -2.0),
        planted_theta=planted_theta,
    )
    technique = StarFieldFromCatalogNav()
    context = make_nav_context(image, fit_camera_rotation=True, max_rotation_deg=5.0)
    result = technique.navigate(features, context)
    assert result.spurious is False
    assert result.covariance_px2.shape == (3, 3)
    assert result.covariance_px2[2, 2] == pytest.approx(ROTATION_UNOBSERVABLE_VARIANCE)
    assert result.sigma_rotation_rad is not None
    assert result.sigma_rotation_rad == pytest.approx(math.sqrt(ROTATION_UNOBSERVABLE_VARIANCE))
    assert isinstance(result.diagnostics, StarFieldDiagnostics)
    assert result.diagnostics.rotation_below_separability_floor is True


def test_star_field_3dof_zero_rotation_path_remains_close_to_planted_offset(
    draw_gaussian_star: DrawGaussianStarFactory,
    make_star_feature: NavFeatureFactory,
    make_nav_context: NavContextFactory,
) -> None:
    """A zero-rotation scene under fit_camera_rotation still recovers the offset."""
    centers = [
        (80.0, 90.0),
        (170.0, 200.0),
        (200.0, 70.0),
        (90.0, 240.0),
        (250.0, 130.0),
        (60.0, 60.0),
        (260.0, 250.0),
    ]
    image = _star_field_image(centers, draw=draw_gaussian_star, shape=(320, 320))
    planted = (1.0, -2.5)
    features = _make_star_field_features(centers, make_feature=make_star_feature, offset=planted)
    technique = StarFieldFromCatalogNav()
    context = make_nav_context(image, fit_camera_rotation=True, max_rotation_deg=5.0)
    result = technique.navigate(features, context)
    assert result.covariance_px2.shape == (3, 3)
    assert result.offset_px[0] == pytest.approx(planted[0], abs=0.5)
    assert result.offset_px[1] == pytest.approx(planted[1], abs=0.5)
    assert result.rotation_rad == pytest.approx(0.0, abs=math.radians(0.5))
    # A fitted near-zero roll sits below the separability floor: it must be
    # flagged unobservable rather than reported as a confident zero.
    assert result.covariance_px2[2, 2] == pytest.approx(ROTATION_UNOBSERVABLE_VARIANCE)
    assert isinstance(result.diagnostics, StarFieldDiagnostics)
    assert result.diagnostics.rotation_below_separability_floor is True


@pytest.mark.parametrize(
    ('n_stars', 'wide_offset_lock'),
    [(8, False), (5, True)],
    ids=['triplet_match', 'wide_offset_seeds'],
)
def test_star_field_matches_a_field_turned_far_from_the_boresight(
    draw_gaussian_star: DrawGaussianStarFactory,
    make_star_feature: NavFeatureFactory,
    make_nav_context: NavContextFactory,
    n_stars: int,
    wide_offset_lock: bool,
) -> None:
    """A field turned 1.5 deg with its stars 300 px out is matched at the 2 px tolerance.

    The turn moves each star about 8 px, four times the inlier tolerance, so a shift alone
    finds none of them.  Eight stars reach the triplet matcher's six inliers; five do not,
    and the wide-offset seeds of two anchor pairings lock instead.

    Parameters:
        n_stars: How many of the far field's stars are drawn and predicted.
        wide_offset_lock: Whether the lock should come from the wide-offset seeds.
    """
    image, features = _rotated_star_field_fixture(
        draw=draw_gaussian_star,
        make_feature=make_star_feature,
        planted_offset=(1.5, -2.0),
        planted_theta=_FAR_FIELD_THETA,
        centers=_FAR_FIELD_CENTERS[:n_stars],
        shape=(700, 700),
        boresight_vu=_FAR_FIELD_BORESIGHT_VU,
    )
    context = make_nav_context(
        image,
        fit_camera_rotation=True,
        max_rotation_deg=5.0,
        boresight_vu=_FAR_FIELD_BORESIGHT_VU,
    )
    result = StarFieldFromCatalogNav().navigate(features, context)
    assert result.spurious is False
    assert isinstance(result.diagnostics, StarFieldDiagnostics)
    assert result.diagnostics.n_inliers == n_stars
    assert result.diagnostics.wide_offset_lock is wide_offset_lock
    assert result.offset_px == pytest.approx((1.5, -2.0), abs=0.05)
    assert result.rotation_rad == pytest.approx(_FAR_FIELD_THETA, abs=math.radians(0.01))


def test_star_field_passes_over_a_turn_beyond_max_rotation(
    draw_gaussian_star: DrawGaussianStarFactory,
    make_star_feature: NavFeatureFactory,
    make_nav_context: NavContextFactory,
) -> None:
    """A field turned past ``max_rotation_deg`` is not matched, at that turn or any other."""
    image, features = _rotated_star_field_fixture(
        draw=draw_gaussian_star,
        make_feature=make_star_feature,
        planted_offset=(1.5, -2.0),
        planted_theta=_FAR_FIELD_THETA,
        centers=_FAR_FIELD_CENTERS,
        shape=(700, 700),
        boresight_vu=_FAR_FIELD_BORESIGHT_VU,
    )
    context = make_nav_context(
        image,
        fit_camera_rotation=True,
        max_rotation_deg=1.0,
        boresight_vu=_FAR_FIELD_BORESIGHT_VU,
    )
    result = StarFieldFromCatalogNav().navigate(features, context)
    assert result.spurious is True
    assert isinstance(result.diagnostics, StarFieldDiagnostics)
    assert result.diagnostics.n_inliers < 6


def test_star_field_seeds_shifts_from_a_single_trusted_anchor_under_turn_fitting(
    draw_gaussian_star: DrawGaussianStarFactory,
    make_star_feature: NavFeatureFactory,
    make_nav_context: NavContextFactory,
) -> None:
    """With turn fitting on and one trusted catalog anchor, a sparse field still locks.

    Four of five stars carry untrusted photometry, so no anchor pair can fix a turn; the
    unturned field locks on shifts from the one trusted anchor.
    """
    image, features = _rotated_star_field_fixture(
        draw=draw_gaussian_star,
        make_feature=make_star_feature,
        planted_offset=(1.5, -2.0),
        planted_theta=0.0,
        centers=_ROLLED_FIELD_CENTERS[:5],
    )
    features = features[:1] + [
        replace(f, flags=replace(cast(StarFlags, f.flags), photometry_saturated=True))
        for f in features[1:]
    ]
    context = make_nav_context(
        image, fit_camera_rotation=True, boresight_vu=_ROLLED_FIELD_BORESIGHT_VU
    )
    result = StarFieldFromCatalogNav().navigate(features, context)
    assert isinstance(result.diagnostics, StarFieldDiagnostics)
    assert result.diagnostics.wide_offset_lock is True
    assert result.offset_px == pytest.approx((1.5, -2.0), abs=0.05)


@pytest.mark.parametrize(
    ('max_rotation_deg', 'n_expected', 'takes_stars'), [(0.0, 0, False), (5.0, 5, True)]
)
def test_matcher_cohort_finds_agreement_in_a_turned_field(
    max_rotation_deg: float, n_expected: int, takes_stars: bool
) -> None:
    """Agreement in a field turned 1.5 deg is found only when turns are scanned.

    Five faint detections sit on five catalog stars 300 px from the pivot, turned 1.5 deg
    about it, so they disagree by up to 15 px under a shift alone; five brighter hits lie
    outside every search window.

    Parameters:
        max_rotation_deg: The largest turn scanned, in degrees.
        n_expected: The number of agreeing detections the cohort should report.
        takes_stars: Whether the cohort is the five agreeing detections (else the hits).
    """
    pivot = (500.0, 500.0)
    cat = np.asarray(
        [
            (pivot[0] + 300.0 * math.sin(a), pivot[1] + 300.0 * math.cos(a))
            for a in np.radians([20.0, 95.0, 170.0, 230.0, 310.0])
        ]
    )
    cos_t, sin_t = math.cos(_FAR_FIELD_THETA), math.sin(_FAR_FIELD_THETA)
    turned = (
        np.asarray(pivot)
        + (cat - np.asarray(pivot)) @ np.asarray([[cos_t, -sin_t], [sin_t, cos_t]]).T
    )
    hits = [_DetectedSource(v=1500.0 + 9.0 * i, u=1500.0, peak_dn=500.0 - i) for i in range(5)]
    stars = [_DetectedSource(v=v + 5.0, u=u + 5.0, peak_dn=50.0) for v, u in turned]
    cohort, n_agreeing = _matcher_cohort(
        hits + stars,
        cat,
        margin_vu=(20, 20),
        tolerance_px=2.0,
        max_sources=5,
        false_lock_budget=0.01,
        smear_px=0.0,
        max_rotation_rad=math.radians(max_rotation_deg),
        pivot_vu=pivot,
    )
    assert n_agreeing == n_expected
    assert cohort == (stars if takes_stars else hits)


def test_agreement_angles_step_keeps_far_stars_within_half_the_tolerance() -> None:
    """The scan is symmetric about zero with a step of the tolerance over twice ``r_max``.

    Two stars 100 px from their centroid give ``r_max = 100``, so a 2 px tolerance makes
    a step of 0.01 rad, and 0.05 rad takes five steps on each side.
    """
    angles = _agreement_angles(np.asarray([[0.0, 0.0], [0.0, 200.0]]), 0.05, tolerance_px=2.0)
    assert angles == pytest.approx([0.01 * k for k in range(-5, 6)])


def test_wide_offset_expectation_credits_two_anchors_to_a_turned_seed() -> None:
    """A seed resting on two anchor pairs leaves only the other stars to chance.

    With four catalog stars and four inliers, the two stars beyond the anchors must both
    coincide, so the expectation is the seed count times ``p**2``.
    """
    area = 1000.0 * 1000.0
    p_star = 30 * math.pi * 2.0**2 / area
    expectation = _wide_offset_false_lock_expectation(
        n_inliers=4,
        n_seeds=10,
        n_anchor_inliers=2,
        n_catalog=4,
        n_detected=30,
        tolerance_px=2.0,
        image_area_px2=area,
    )
    assert expectation == pytest.approx(10 * p_star**2)


def test_build_covariance_two_point_reduced_chi_square() -> None:
    """Translation-only covariance matches the analytic reduced-chi-square mean.

    Per-axis var = chi2_nu / sum(w), chi2_nu = sum(w r^2)/max(N - p, 1),
    p = 2.  w = [1, 3], sum(w) = 4, N = 2, dof = max(2 - 2, 1) = 1.

    V residuals = [-1.5, 0.5]: sum(w r^2) = 1*2.25 + 3*0.25 = 3.0,
        chi2_nu = 3.0/1 = 3.0, var = 3.0/4 = 0.75 (> floor 1/4 = 0.25).
    U residuals = [-1.5, 0.5]: identical -> var = 0.75.
    """
    technique = StarFieldFromCatalogNav()
    weights = np.array([1.0, 3.0], dtype=np.float64)
    residuals = np.array([[-1.5, -1.5], [0.5, 0.5]], dtype=np.float64)
    cov = technique._build_covariance(weights=weights, residuals=residuals)
    assert cov.shape == (2, 2)
    assert cov[0, 0] == pytest.approx(0.75, abs=1e-9)
    assert cov[1, 1] == pytest.approx(0.75, abs=1e-9)
    assert cov[0, 1] == pytest.approx(0.0, abs=1e-9)


def test_build_covariance_n_point_reduced_chi_square() -> None:
    """Four-point translation covariance matches the analytic reduced chi-square.

    w = [1, 1, 1, 1], sum(w) = 4, N = 4, p = 2, dof = max(4 - 2, 1) = 2.

    V residuals = [-3, -1, 1, 3]: sum(w r^2) = 9 + 1 + 1 + 9 = 20,
        chi2_nu = 20/2 = 10, var = 10/4 = 2.5 (> floor 0.25).
    U residuals = [0, 0, 0, 0]: sum(w r^2) = 0, candidate var 0 ->
        floored at 1/sum(w) = 0.25.
    """
    technique = StarFieldFromCatalogNav()
    weights = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    residuals = np.array([[-3.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [3.0, 0.0]], dtype=np.float64)
    cov = technique._build_covariance(weights=weights, residuals=residuals)
    assert cov[0, 0] == pytest.approx(2.5, abs=1e-9)
    assert cov[1, 1] == pytest.approx(0.25, abs=1e-9)


def test_build_covariance_model_error_floor_inflates_by_square(
    retune: RetuneFactory,
) -> None:
    """ORCH-001: model_error_floor_px>0 adds exactly its square to the diagonal.

    Reuses the two-point fixture (var 0.75/axis with no floor).  Setting
    model_error_floor_px = 2.0 adds 2.0**2 = 4.0 -> 4.75 on each axis;
    the off-diagonal stays zero.
    """
    weights = np.array([1.0, 3.0], dtype=np.float64)
    residuals = np.array([[-1.5, -1.5], [0.5, 0.5]], dtype=np.float64)
    retune(StarFieldFromCatalogNav, model_error_floor_px=0.0)
    base = StarFieldFromCatalogNav()._build_covariance(weights=weights, residuals=residuals)
    retune(StarFieldFromCatalogNav, model_error_floor_px=2.0)
    floored = StarFieldFromCatalogNav()._build_covariance(weights=weights, residuals=residuals)
    assert floored[0, 0] == pytest.approx(4.75, abs=1e-9)
    assert floored[1, 1] == pytest.approx(4.75, abs=1e-9)
    assert floored[0, 0] - base[0, 0] == pytest.approx(4.0, abs=1e-9)
    assert floored[1, 1] - base[1, 1] == pytest.approx(4.0, abs=1e-9)
    assert floored[0, 1] == pytest.approx(0.0, abs=1e-9)


def test_build_covariance_3dof_rotation_variance_analytic() -> None:
    """3-DoF rotation variance matches the analytic Fisher information.

    Four equal-weight points (w = 1), p = 3, dof = max(4 - 3, 1) = 1.

    Catalog positions (0,0),(0,4),(4,0),(4,4): weighted centroid (2,2),
    lever arms dv = [-2,-2,2,2], du = [-2,2,-2,2].

    Residuals: r_v = [1, -1, 1, -1], r_u = [0, 0, 0, 0].
        var_v = max(4/1, 1) = 4, var_u = max(0/1, 1) = 1 (floored),
        I_theta = sum(du^2/var_v + dv^2/var_u) = 4*(4/4 + 4/1) = 20,
        sigma_theta^2 = 1/20 = 0.05.

    (The isotropic pooled lever-arm form would report
    max(2.0/32, 1/32) = 0.0625 here -- the anisotropic residuals make
    the exact value differ.)

    Translation block (p = 3, dof = 1):
        V: chi2_nu = 4/1 = 4, var = 4/4 = 1.0 (> floor 0.25).
        U: chi2_nu = 0 -> floored at 0.25.
    """
    technique = StarFieldFromCatalogNav()
    weights = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    residuals = np.array([[1.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [-1.0, 0.0]], dtype=np.float64)
    cat_inliers = np.array([[0.0, 0.0], [0.0, 4.0], [4.0, 0.0], [4.0, 4.0]], dtype=np.float64)
    cov = technique._build_covariance_3dof(
        weights=weights, residuals=residuals, cat_inliers=cat_inliers
    )
    assert cov.shape == (3, 3)
    assert cov[0, 0] == pytest.approx(1.0, abs=1e-9)
    assert cov[1, 1] == pytest.approx(0.25, abs=1e-9)
    assert cov[2, 2] == pytest.approx(0.05, abs=1e-9)
    # Cross-terms are zero by construction.
    assert cov[0, 2] == pytest.approx(0.0, abs=1e-9)
    assert cov[1, 2] == pytest.approx(0.0, abs=1e-9)


def test_build_covariance_3dof_isotropic_limit_matches_lever_arm_form() -> None:
    """In the isotropic limit the Fisher form reduces to the classic lever-arm value.

    Same corner catalog (spread = 32, dof = 1) with isotropic
    residuals: r_v = [1,-1,0,0], r_u = [0,0,1,-1] give
    var_v = var_u = 2, so

        I_theta = sum(du^2 + dv^2)/2 = 32/2 = 16
        sigma_theta^2 = 1/16 = chi2_nu_residual/spread = 2/32.
    """
    technique = StarFieldFromCatalogNav()
    weights = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    residuals = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], dtype=np.float64)
    cat_inliers = np.array([[0.0, 0.0], [0.0, 4.0], [4.0, 0.0], [4.0, 4.0]], dtype=np.float64)
    cov = technique._build_covariance_3dof(
        weights=weights, residuals=residuals, cat_inliers=cat_inliers
    )
    assert cov[2, 2] == pytest.approx(1.0 / 16.0, abs=1e-9)


def test_build_covariance_3dof_anisotropic_residuals_exact() -> None:
    """Anisotropic residuals give the exact tangential rotation variance.

    Five equal-weight points on the u axis: catalog
    (0,-4),(0,-2),(0,0),(0,2),(0,4), centroid (0,0), lever arms
    dv = 0, du = [-4,-2,0,2,4].  Every rotation Jacobian is purely
    along v (the tangential direction of a u-axis lever arm), so only
    the v-axis residual variance constrains theta.

    Residuals: r_v = [2,-2,2,-2,0], r_u = [1,-1,1,-1,0]; dof = 2.
        var_v = 16/2 = 8, var_u = 4/2 = 2 (no floor active),
        I_theta = sum(du^2)/var_v = 40/8 = 5,
        sigma_theta^2 = 0.2.

    The isotropic pooled formula would report
    0.5*(16+4)/2 / 40 = 0.125 -- a 1.6x underestimate; this is the
    regression the exact form corrects.  The value is cross-checked
    against a brute-force Fisher information built from a
    finite-difference rotation Jacobian.
    """
    technique = StarFieldFromCatalogNav()
    weights = np.ones(5, dtype=np.float64)
    residuals = np.array(
        [[2.0, 1.0], [-2.0, -1.0], [2.0, 1.0], [-2.0, -1.0], [0.0, 0.0]], dtype=np.float64
    )
    cat_inliers = np.array(
        [[0.0, -4.0], [0.0, -2.0], [0.0, 0.0], [0.0, 2.0], [0.0, 4.0]], dtype=np.float64
    )
    cov = technique._build_covariance_3dof(
        weights=weights, residuals=residuals, cat_inliers=cat_inliers
    )
    assert cov[2, 2] == pytest.approx(0.2, abs=1e-9)
    old_isotropic = (0.5 * (16.0 + 4.0) / 2.0) / 40.0
    assert cov[2, 2] != pytest.approx(old_isotropic, abs=1e-3)
    # Brute-force Fisher information: finite-difference the rotated
    # lever arm w.r.t. theta and accumulate per-axis precision.
    dof = 2.0
    var_v = float(np.sum(weights * residuals[:, 0] ** 2)) / dof
    var_u = float(np.sum(weights * residuals[:, 1] ** 2)) / dof
    centroid = np.sum(weights[:, None] * cat_inliers, axis=0) / float(np.sum(weights))
    lever = cat_inliers - centroid[None, :]
    eps = 1.0e-6

    def _rotate(points: np.ndarray, theta: float) -> np.ndarray:
        rot = np.array(
            [[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]],
            dtype=np.float64,
        )
        return np.asarray(points @ rot.T)

    jac = (_rotate(lever, eps) - _rotate(lever, -eps)) / (2.0 * eps)
    fisher_numeric = float(np.sum(weights * (jac[:, 0] ** 2 / var_v + jac[:, 1] ** 2 / var_u)))
    assert cov[2, 2] == pytest.approx(1.0 / fisher_numeric, rel=1e-9)


def test_build_covariance_3dof_zero_residuals_floor() -> None:
    """A noise-free fit floors both per-axis variances at 1 px^2.

    With zero residuals var_v = var_u = 1 (floored), so the rotation
    variance falls back to the inverse lever-arm spread 1/32.
    """
    technique = StarFieldFromCatalogNav()
    weights = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    residuals = np.zeros((4, 2), dtype=np.float64)
    cat_inliers = np.array([[0.0, 0.0], [0.0, 4.0], [4.0, 0.0], [4.0, 4.0]], dtype=np.float64)
    cov = technique._build_covariance_3dof(
        weights=weights, residuals=residuals, cat_inliers=cat_inliers
    )
    assert cov[2, 2] == pytest.approx(1.0 / 32.0, abs=1e-12)


def test_build_covariance_3dof_coincident_catalog_is_rotation_unobservable() -> None:
    """Coincident catalog inliers (zero spread) report rotation unobservable.

    With all catalog points at the same location the lever-arm spread is
    zero, so the rotation slot collapses to the unobservable sentinel.
    """
    technique = StarFieldFromCatalogNav()
    weights = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    residuals = np.array([[0.5, 0.5], [-0.5, 0.5], [0.5, -0.5], [-0.5, -0.5]], dtype=np.float64)
    cat_inliers = np.full((4, 2), 7.0, dtype=np.float64)
    cov = technique._build_covariance_3dof(
        weights=weights, residuals=residuals, cat_inliers=cat_inliers
    )
    assert cov[2, 2] == pytest.approx(ROTATION_UNOBSERVABLE_VARIANCE)


# ---------------------------------------------------------------------------
# Wide-offset asterism matching — false-lock significance model.
# ---------------------------------------------------------------------------


def test_binomial_upper_tail_full_range_is_unity() -> None:
    """``P(X >= 0)`` is 1 for any binomial."""
    assert _binomial_upper_tail(5, 0.3, 0) == pytest.approx(1.0)


def test_binomial_upper_tail_above_n_is_zero() -> None:
    """Asking for more successes than trials yields zero probability."""
    assert _binomial_upper_tail(3, 0.3, 4) == 0.0


def test_binomial_upper_tail_matches_closed_form() -> None:
    """The tail sum matches a hand-computed two-of-three value."""
    # P(X >= 2 | n=3, p=0.5) = P(2) + P(3) = 3/8 + 1/8 = 0.5.
    assert _binomial_upper_tail(3, 0.5, 2) == pytest.approx(0.5)


def test_wide_offset_expectation_three_inliers_is_significant() -> None:
    """A three-inlier anchor lock sits far below a one-percent budget."""
    expectation = _wide_offset_false_lock_expectation(
        n_inliers=3,
        n_seeds=15,
        n_anchor_inliers=1,
        n_catalog=18,
        n_detected=30,
        tolerance_px=2.0,
        image_area_px2=1500.0 * 1500.0,
    )
    assert expectation < 1.0e-3


def test_wide_offset_expectation_two_inliers_exceeds_budget() -> None:
    """A two-inlier lock (anchor plus one chance neighbor) is not significant."""
    expectation = _wide_offset_false_lock_expectation(
        n_inliers=2,
        n_seeds=15,
        n_anchor_inliers=1,
        n_catalog=18,
        n_detected=30,
        tolerance_px=2.0,
        image_area_px2=1500.0 * 1500.0,
    )
    assert expectation > 0.01


def test_wide_offset_expectation_grows_with_seed_count() -> None:
    """More seed trials raises the chance-lock expectation monotonically."""
    few = _wide_offset_false_lock_expectation(
        n_seeds=5,
        n_anchor_inliers=1,
        n_inliers=3,
        n_catalog=18,
        n_detected=30,
        tolerance_px=2.0,
        image_area_px2=2.25e6,
    )
    many = _wide_offset_false_lock_expectation(
        n_seeds=50,
        n_anchor_inliers=1,
        n_inliers=3,
        n_catalog=18,
        n_detected=30,
        tolerance_px=2.0,
        image_area_px2=2.25e6,
    )
    assert many > few


def test_wide_offset_expectation_degenerate_inputs_are_zero() -> None:
    """Non-positive or under-determined inputs return a zero expectation."""
    assert (
        _wide_offset_false_lock_expectation(
            n_inliers=0,
            n_seeds=5,
            n_anchor_inliers=1,
            n_catalog=18,
            n_detected=30,
            tolerance_px=2.0,
            image_area_px2=2.25e6,
        )
        == 0.0
    )
    assert (
        _wide_offset_false_lock_expectation(
            n_inliers=3,
            n_seeds=5,
            n_anchor_inliers=1,
            n_catalog=1,
            n_detected=30,
            tolerance_px=2.0,
            image_area_px2=2.25e6,
        )
        == 0.0
    )


def test_star_photometry_saturated_reads_flag(
    make_star_feature: NavFeatureFactory,
) -> None:
    """The helper reads the ``#284`` saturation flag off a STAR feature."""
    feature = make_star_feature('star:UCAC4:0', predicted_vu=(10.0, 10.0), predicted_snr=40.0)
    assert _star_photometry_saturated(feature) is False
    flagged = replace(
        feature, flags=replace(cast(StarFlags, feature.flags), photometry_saturated=True)
    )
    assert _star_photometry_saturated(flagged) is True


# ---------------------------------------------------------------------------
# Wide-offset asterism matching — technique-level.
# ---------------------------------------------------------------------------


def _wide_offset_field(
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
    *,
    offset: tuple[float, float],
    n_stars: int,
) -> tuple[np.ndarray, list[NavFeature]]:
    """Plant ``n_stars`` aligned stars at a wide ``offset`` on a 400 px field."""
    centers = [
        (70.0, 90.0),
        (300.0, 140.0),
        (160.0, 330.0),
        (240.0, 250.0),
        (110.0, 210.0),
    ][:n_stars]
    image = _star_field_image(centers, draw=draw_gaussian_star, shape=(400, 400), peak_dn=400.0)
    snrs = [400.0, 120.0, 40.0, 20.0, 12.0][:n_stars]
    features = _make_star_field_features(
        centers, make_feature=make_star_feature, offset=offset, snrs=snrs
    )
    return image, features


def test_wide_offset_false_lock_expectation_uses_the_sensor_area(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """Detections fall on the sensor, so the padded margin does not dilute their density."""
    image, features = _wide_offset_field(
        make_star_feature, draw_gaussian_star, offset=(55.0, -70.0), n_stars=3
    )
    padded = make_nav_context(image, extfov_margin_vu=(150, 150))
    sensor_mask = np.zeros(image.shape, dtype=bool)
    sensor_mask[:, :340] = True
    windowed = replace(padded, sensor_mask_ext=sensor_mask)
    technique = StarFieldFromCatalogNav()
    diagnostics = technique.navigate(features, windowed).diagnostics
    padded_diagnostics = technique.navigate(features, padded).diagnostics
    assert isinstance(diagnostics, StarFieldDiagnostics)
    assert isinstance(padded_diagnostics, StarFieldDiagnostics)
    assert diagnostics.wide_offset_false_lock_expectation > (
        padded_diagnostics.wide_offset_false_lock_expectation
    )


def test_wide_offset_false_lock_expectation_leaves_out_the_pixels_that_were_lost(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """Rows lost inside the window do not count in the area the detections' density is over."""
    image, features = _wide_offset_field(
        make_star_feature, draw_gaussian_star, offset=(55.0, -70.0), n_stars=3
    )
    context = make_nav_context(image, extfov_margin_vu=(150, 150))
    sensor_mask = np.zeros(image.shape, dtype=bool)
    sensor_mask[:, :340] = True
    windowed = replace(context, sensor_mask_ext=sensor_mask)
    missing = np.zeros(image.shape, dtype=bool)
    missing[180:280, :] = True
    lost = replace(windowed, missing_data_mask_ext=missing)
    technique = StarFieldFromCatalogNav()
    diagnostics = technique.navigate(features, windowed).diagnostics
    lost_diagnostics = technique.navigate(features, lost).diagnostics
    assert isinstance(diagnostics, StarFieldDiagnostics)
    assert isinstance(lost_diagnostics, StarFieldDiagnostics)
    assert lost_diagnostics.wide_offset_false_lock_expectation > (
        diagnostics.wide_offset_false_lock_expectation
    )


def test_wide_offset_lock_recovers_sparse_three_star_field(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """Three aligned stars at a wide offset lock via the asterism fallback."""
    planted = (55.0, -70.0)
    image, features = _wide_offset_field(
        make_star_feature, draw_gaussian_star, offset=planted, n_stars=3
    )
    technique = StarFieldFromCatalogNav()
    context = make_nav_context(image, extfov_margin_vu=(150, 150))
    result = technique.navigate(features, context)
    assert result.spurious is False
    assert isinstance(result.diagnostics, StarFieldDiagnostics)
    assert result.diagnostics.wide_offset_lock is True
    assert result.diagnostics.n_inliers == 3
    assert result.offset_px[0] == pytest.approx(planted[0], abs=0.5)
    assert result.offset_px[1] == pytest.approx(planted[1], abs=0.5)


def test_wide_offset_lock_confidence_is_capped(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """A wide-offset lock cannot exceed the configured confidence cap."""
    image, features = _wide_offset_field(
        make_star_feature, draw_gaussian_star, offset=(48.0, 60.0), n_stars=3
    )
    technique = StarFieldFromCatalogNav()
    context = make_nav_context(image, extfov_margin_vu=(150, 150))
    result = technique.navigate(features, context)
    assert result.confidence <= technique.tuning.wide_offset_confidence_cap + 1e-9


def test_wide_offset_lock_expectation_recorded(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """The accepted lock records a positive, sub-budget false-lock expectation."""
    image, features = _wide_offset_field(
        make_star_feature, draw_gaussian_star, offset=(40.0, 52.0), n_stars=3
    )
    technique = StarFieldFromCatalogNav()
    context = make_nav_context(image, extfov_margin_vu=(150, 150))
    result = technique.navigate(features, context)
    assert isinstance(result.diagnostics, StarFieldDiagnostics)
    exp = result.diagnostics.wide_offset_false_lock_expectation
    assert 0.0 < exp <= technique.tuning.wide_offset_false_lock_budget


def test_dense_field_uses_strong_tier_not_wide_offset(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """A six-plus-inlier field is a strong-tier match, not a wide-offset lock."""
    centers = [
        (60.0, 80.0),
        (110.0, 130.0),
        (180.0, 90.0),
        (220.0, 200.0),
        (90.0, 240.0),
        (250.0, 70.0),
    ]
    image = _star_field_image(centers, draw=draw_gaussian_star, shape=(320, 320))
    features = _make_star_field_features(
        centers, make_feature=make_star_feature, offset=(3.0, -2.5)
    )
    technique = StarFieldFromCatalogNav()
    context = make_nav_context(image, extfov_margin_vu=(32, 32))
    result = technique.navigate(features, context)
    assert isinstance(result.diagnostics, StarFieldDiagnostics)
    assert result.diagnostics.wide_offset_lock is False
    assert result.diagnostics.n_inliers >= 6


def test_wide_offset_rejects_untrusted_bright_anchor(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """With every bright anchor photometry-saturated, no lock is trusted."""
    planted = (50.0, -60.0)
    image, features = _wide_offset_field(
        make_star_feature, draw_gaussian_star, offset=planted, n_stars=3
    )
    # Flag every star's brightness as an untrusted (saturated) lower bound so
    # the matcher has no trustworthy anchor to seed on.
    features = [
        replace(f, flags=replace(cast(StarFlags, f.flags), photometry_saturated=True))
        for f in features
    ]
    technique = StarFieldFromCatalogNav()
    context = make_nav_context(image, extfov_margin_vu=(150, 150))
    result = technique.navigate(features, context)
    assert result.spurious is True


def test_wide_offset_rejects_incoherent_field(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """Detections with no rigid alignment to the catalog do not lock."""
    # Three planted detections, but predictions scattered so that no single
    # translation aligns more than the seed anchor pair.
    image = _star_field_image(
        [(70.0, 90.0), (300.0, 140.0), (160.0, 330.0)],
        draw=draw_gaussian_star,
        shape=(400, 400),
        peak_dn=400.0,
    )
    features = [
        make_star_feature('star:UCAC4:0', predicted_vu=(30.0, 40.0), predicted_snr=400.0),
        make_star_feature('star:UCAC4:1', predicted_vu=(360.0, 60.0), predicted_snr=120.0),
        make_star_feature('star:UCAC4:2', predicted_vu=(40.0, 360.0), predicted_snr=40.0),
    ]
    technique = StarFieldFromCatalogNav()
    context = make_nav_context(image, extfov_margin_vu=(150, 150))
    result = technique.navigate(features, context)
    assert result.spurious is True


def test_wide_offset_anchors_on_read_lines_when_brightest_are_unread(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """The three brightest stars predicted in unread lines leave the anchors to the rest."""
    planted = (40.0, -50.0)
    seen = [(70.0, 90.0), (110.0, 210.0), (160.0, 330.0)]
    image = _star_field_image(seen, draw=draw_gaussian_star, shape=(400, 400), peak_dn=400.0)
    missing = np.zeros(image.shape, bool)
    missing[200:] = True
    # Predicted in the unread lines, where the image holds nothing, but near enough to
    # the read lines that some offsets would put them there.
    unseen = [(260.0, 120.0), (320.0, 260.0), (370.0, 180.0)]
    features = _make_star_field_features(
        unseen + seen,
        make_feature=make_star_feature,
        offset=planted,
        snrs=[400.0, 300.0, 200.0, 40.0, 30.0, 20.0],
    )
    technique = StarFieldFromCatalogNav()
    context = replace(
        make_nav_context(image, extfov_margin_vu=(150, 150)), missing_data_mask_ext=missing
    )
    result = technique.navigate(features, context)
    assert result.offset_px[0] == pytest.approx(planted[0], abs=0.5)
    assert result.offset_px[1] == pytest.approx(planted[1], abs=0.5)


def test_wide_offset_anchors_include_bright_stars_predicted_on_missing_rows(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """Three bright stars predicted in unread lines still anchor when they are read."""
    planted = (-150.0, 0.0)
    seen = [(140.0, 120.0), (170.0, 260.0), (195.0, 180.0)]
    image = _star_field_image(seen, draw=draw_gaussian_star, shape=(400, 400), peak_dn=400.0)
    missing = np.zeros(image.shape, bool)
    missing[200:] = True
    # At the planted offset these land beyond the top of the frame, so they are not seen.
    off_frame = [(-50.0, 60.0), (-30.0, 300.0), (-10.0, 200.0)]
    features = _make_star_field_features(
        seen + off_frame,
        make_feature=make_star_feature,
        offset=planted,
        snrs=[400.0, 300.0, 200.0, 40.0, 30.0, 20.0],
    )
    technique = StarFieldFromCatalogNav()
    context = replace(
        make_nav_context(image, extfov_margin_vu=(150, 150)), missing_data_mask_ext=missing
    )
    result = technique.navigate(features, context)
    assert result.offset_px[0] == pytest.approx(planted[0], abs=0.5)
    assert result.offset_px[1] == pytest.approx(planted[1], abs=0.5)


def test_star_field_leaves_out_stars_no_offset_puts_on_read_pixels(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """A star whose whole search window is unread does not count as a catalog star."""
    centers = [
        (60.0, 80.0),
        (110.0, 130.0),
        (180.0, 90.0),
        (220.0, 200.0),
        (90.0, 240.0),
        (250.0, 70.0),
    ]
    image = _star_field_image(centers, draw=draw_gaussian_star, shape=(400, 320))
    missing = np.zeros(image.shape, bool)
    missing[300:] = True
    planted = (3.0, -2.5)
    technique = StarFieldFromCatalogNav()
    # More unreachable stars than the catalog budget, all brighter than the readable ones.
    n_unread = technique.tuning.max_sources + 1
    unread = [(340.0 + 0.5 * i, 20.0 + 9.0 * i) for i in range(n_unread)]
    features = _make_star_field_features(
        [*unread, *centers],
        make_feature=make_star_feature,
        offset=planted,
        snrs=[400.0 - i for i in range(n_unread)] + [40.0 - i for i in range(len(centers))],
    )
    context = replace(
        make_nav_context(image, extfov_margin_vu=(32, 32)), missing_data_mask_ext=missing
    )
    result = technique.navigate(features, context)
    assert isinstance(result.diagnostics, StarFieldDiagnostics)
    assert result.diagnostics.n_catalog_predicted == len(centers)


def _one_star_wide_field(
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
    *,
    offset: tuple[float, float],
    second_detection_dn: float = 120.0,
) -> tuple[np.ndarray, list[NavFeature]]:
    """Plant one dominant star at a wide offset plus two off-pattern detections.

    Three predictable catalog stars and three detections satisfy the
    technique's minimum cohort, but only the bright anchor pairs (the two
    faint detections align with neither faint catalog star under the
    anchor's offset), so nothing above a single inlier can lock.
    ``second_detection_dn`` controls whether the brightest detection is
    uniquely dominant.
    """
    shape = (400, 400)
    image = np.zeros(shape, dtype=np.float64)
    anchor_pred = (40.0, 50.0)
    anchor_det = (anchor_pred[0] + offset[0], anchor_pred[1] + offset[1])
    draw_gaussian_star(image, anchor_det, peak_dn=400.0, sigma=1.2)
    draw_gaussian_star(image, (150.0, 150.0), peak_dn=second_detection_dn, sigma=1.2)
    draw_gaussian_star(image, (350.0, 350.0), peak_dn=120.0, sigma=1.2)
    features = [
        make_star_feature('star:UCAC4:anchor', predicted_vu=anchor_pred, predicted_snr=400.0),
        make_star_feature('star:UCAC4:faint1', predicted_vu=(210.0, 300.0), predicted_snr=30.0),
        make_star_feature('star:UCAC4:faint2', predicted_vu=(300.0, 210.0), predicted_snr=15.0),
    ]
    return image, features


def test_one_star_wide_offset_lock_recovers_offset(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
    retune: RetuneFactory,
) -> None:
    """A single uniquely-bright star locks a wide offset when enabled."""
    planted = (60.0, 80.0)
    image, features = _one_star_wide_field(make_star_feature, draw_gaussian_star, offset=planted)
    retune(StarFieldFromCatalogNav, wide_offset_one_star_enabled=True)
    technique = StarFieldFromCatalogNav()
    context = make_nav_context(image, extfov_margin_vu=(150, 150))
    result = technique.navigate(features, context)
    assert result.spurious is False
    assert isinstance(result.diagnostics, StarFieldDiagnostics)
    assert result.diagnostics.wide_offset_lock is True
    assert result.diagnostics.n_inliers == 1
    assert result.offset_px[0] == pytest.approx(planted[0], abs=0.5)
    assert result.offset_px[1] == pytest.approx(planted[1], abs=0.5)


def test_one_star_wide_offset_lock_states_its_shift_at_the_star_when_rotation_is_fitted(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
    retune: RetuneFactory,
) -> None:
    """A one-star lock cannot measure a roll, so it records the star as its pivot."""
    image, features = _one_star_wide_field(
        make_star_feature, draw_gaussian_star, offset=(60.0, 80.0)
    )
    retune(StarFieldFromCatalogNav, wide_offset_one_star_enabled=True)
    context = make_nav_context(image, extfov_margin_vu=(150, 150), fit_camera_rotation=True)
    result = StarFieldFromCatalogNav().navigate(features, context)
    assert result.abstained_pivot_vu == pytest.approx((40.0, 50.0))


def test_one_star_wide_offset_lock_confidence_capped_low(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
    retune: RetuneFactory,
) -> None:
    """A one-star lock is capped below the >=3-inlier wide-offset cap."""
    image, features = _one_star_wide_field(
        make_star_feature, draw_gaussian_star, offset=(60.0, 80.0)
    )
    retune(StarFieldFromCatalogNav, wide_offset_one_star_enabled=True)
    technique = StarFieldFromCatalogNav()
    context = make_nav_context(image, extfov_margin_vu=(150, 150))
    result = technique.navigate(features, context)
    assert result.confidence <= technique.tuning.wide_offset_one_star_confidence_cap + 1e-9


def test_one_star_wide_offset_disabled_leaves_the_field_failed(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
    retune: RetuneFactory,
) -> None:
    """With the one-star lock off, the same field stays failed."""
    image, features = _one_star_wide_field(
        make_star_feature, draw_gaussian_star, offset=(60.0, 80.0)
    )
    retune(StarFieldFromCatalogNav, wide_offset_one_star_enabled=False)
    technique = StarFieldFromCatalogNav()
    context = make_nav_context(image, extfov_margin_vu=(150, 150))
    result = technique.navigate(features, context)
    assert result.spurious is True


def test_one_star_wide_offset_rejects_non_unique_detection(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
    retune: RetuneFactory,
) -> None:
    """A field with two comparably bright peaks fails the detection-margin gate.

    This is the C0059893300R regime (1694 vs 1240 DN): the brightest
    detection is not uniquely dominant, so pairing the anchor with it would
    be a guess and the lock is correctly refused.
    """
    image, features = _one_star_wide_field(
        make_star_feature, draw_gaussian_star, offset=(60.0, 80.0), second_detection_dn=400.0
    )
    retune(StarFieldFromCatalogNav, wide_offset_one_star_enabled=True)
    technique = StarFieldFromCatalogNav()
    context = make_nav_context(image, extfov_margin_vu=(150, 150))
    result = technique.navigate(features, context)
    assert result.spurious is True


def test_one_star_wide_offset_rejects_untrusted_anchor(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
    retune: RetuneFactory,
) -> None:
    """A photometry-saturated brightest catalog anchor is not one-star locked."""
    image, features = _one_star_wide_field(
        make_star_feature, draw_gaussian_star, offset=(60.0, 80.0)
    )
    features[0] = replace(
        features[0], flags=replace(cast(StarFlags, features[0].flags), photometry_saturated=True)
    )
    retune(StarFieldFromCatalogNav, wide_offset_one_star_enabled=True)
    technique = StarFieldFromCatalogNav()
    context = make_nav_context(image, extfov_margin_vu=(150, 150))
    result = technique.navigate(features, context)
    assert result.spurious is True


def test_wide_offset_disabled_falls_through_to_spurious(
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
    retune: RetuneFactory,
) -> None:
    """With the fallback disabled a sub-floor field returns spurious."""
    image, features = _wide_offset_field(
        make_star_feature, draw_gaussian_star, offset=(45.0, -55.0), n_stars=3
    )
    retune(StarFieldFromCatalogNav, wide_offset_enabled=False)
    technique = StarFieldFromCatalogNav()
    context = make_nav_context(image, extfov_margin_vu=(150, 150))
    result = technique.navigate(features, context)
    assert result.spurious is True


def test_detect_image_sources_leaves_a_missing_pixel_out_of_the_saturated_fit(
    saturated_star_field: SaturatedStarFieldFactory,
) -> None:
    """A missing pixel beside a clipped core, whatever its stored value, does not pull the fit."""
    center = (50.3, 60.6)
    image, clipped = saturated_star_field((100, 100), [center])
    image[50, 63] = 3000.0
    missing = np.zeros(image.shape, dtype=bool)
    missing[50, 63] = True
    detected = _detect_image_sources(
        image,
        image_noise_sigma=1.0,
        sigma_px=1.2,
        detection_sigma=4.0,
        centroid_box_half_px=3,
        isolation_inner_px=4,
        isolation_outer_px=6,
        isolation_max_ratio=0.5,
        saturated_mask=clipped,
        missing_mask=missing,
        isolation_min_valid_fraction=0.5,
        min_energy_fraction=0.75,
    )
    assert len(detected) == 1
    assert detected[0].v == pytest.approx(center[0], abs=0.01)
    assert detected[0].u == pytest.approx(center[1], abs=0.01)


def test_detect_image_sources_moment_gives_lost_pixels_no_weight(
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """A lost line beside a star whose fit fails does not pull the moment, under a negative sky.

    Parameters:
        draw_gaussian_star: Stamps a Gaussian source onto a frame in place.
    """
    center = (50.4, 60.3)
    image = np.full((100, 100), -200.0, dtype=np.float64)
    draw_gaussian_star(image, center, peak_dn=300.0, sigma=1.2)
    missing = np.zeros(image.shape, dtype=bool)
    missing[52:54, :] = True
    image[missing] = 0.0
    clipped = np.zeros(image.shape, dtype=bool)
    clipped[50, 60] = True
    detected = _detect_image_sources(
        image,
        image_noise_sigma=1.0,
        sigma_px=0.04,  # below the fit's width floor, so the fit fails and the moment runs
        detection_sigma=4.0,
        centroid_box_half_px=3,
        isolation_inner_px=4,
        isolation_outer_px=6,
        isolation_max_ratio=10.0,
        saturated_mask=clipped,
        missing_mask=missing,
        isolation_min_valid_fraction=0.5,
        min_energy_fraction=0.75,
    )
    assert len(detected) == 1
    assert detected[0].v == pytest.approx(center[0], abs=0.3)


def _detect_with_lost_pixels(
    draw: DrawGaussianStarFactory, center: tuple[float, float], read: tuple[slice, slice]
) -> list[_DetectedSource]:
    """Return the sources detected in one star's frame where only ``read`` was read."""
    image = _star_field_image([center], draw=draw, shape=(100, 100), sigma=1.2)
    missing = np.ones(image.shape, dtype=bool)
    missing[read] = False
    image[missing] = 0.0
    return _detect_image_sources(
        image,
        image_noise_sigma=1.0,
        sigma_px=1.2,
        detection_sigma=4.0,
        centroid_box_half_px=3,
        isolation_inner_px=4,
        isolation_outer_px=6,
        isolation_max_ratio=10.0,
        saturated_mask=None,
        missing_mask=missing,
        isolation_min_valid_fraction=0.5,
        min_energy_fraction=0.75,
    )


def test_detect_image_sources_centers_a_star_whose_core_row_is_lost(
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """A lost line through a star's core does not pull the centroid off the star.

    Parameters:
        draw_gaussian_star: Stamps a Gaussian source onto a frame in place.
    """
    center = (50.4, 60.3)
    image = _star_field_image([center], draw=draw_gaussian_star, shape=(100, 100), sigma=1.2)
    missing = np.zeros(image.shape, dtype=bool)
    missing[50, :] = True
    image[missing] = 0.0
    detected = _detect_image_sources(
        image,
        image_noise_sigma=1.0,
        sigma_px=1.2,
        detection_sigma=4.0,
        centroid_box_half_px=3,
        isolation_inner_px=4,
        isolation_outer_px=6,
        isolation_max_ratio=10.0,
        saturated_mask=None,
        missing_mask=missing,
        isolation_min_valid_fraction=0.5,
        min_energy_fraction=0.75,
    )
    assert len(detected) == 1
    assert detected[0].v == pytest.approx(center[0], abs=0.05)
    assert detected[0].u == pytest.approx(center[1], abs=0.05)


def test_detect_image_sources_drops_a_star_whose_core_is_lost(
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """A star with too few pixels read to fit is left out, not measured off the zero fill.

    Parameters:
        draw_gaussian_star: Stamps a Gaussian source onto a frame in place.
    """
    detected = _detect_with_lost_pixels(
        draw_gaussian_star, (50.4, 60.3), (slice(50, 51), slice(58, 63))
    )
    assert detected == []


def test_detect_image_sources_leaves_sensor_padding_out_of_a_masked_fit(
    draw_gaussian_star: DrawGaussianStarFactory,
    make_nav_context: NavContextFactory,
) -> None:
    """A star two rows inside the sensor, with a row lost beside it, is centered on the rows read.

    The padding above the sensor holds zeros that are not measurements, so the fit
    leaves them out with the lost row (the context's unread mask) and recovers the planted
    center.  The isolation test needs none of its annulus valid, so the test is of the
    fit alone.

    Parameters:
        draw_gaussian_star: Stamps a Gaussian source onto a frame in place.
        make_nav_context: Builds a context around the image.
    """
    center = (7.0, 50.3)
    image = np.zeros((60, 100), dtype=np.float64)
    draw_gaussian_star(image, center, peak_dn=200.0, sigma=1.2)
    sensor = np.ones(image.shape, dtype=bool)
    sensor[:5, :] = False
    missing = np.zeros(image.shape, dtype=bool)
    missing[10, :] = True
    image[~sensor | missing] = 0.0
    context = replace(
        make_nav_context(image), sensor_mask_ext=sensor, missing_data_mask_ext=missing
    )
    detected = _detect_image_sources(
        image,
        image_noise_sigma=1.0,
        sigma_px=1.2,
        detection_sigma=4.0,
        centroid_box_half_px=3,
        isolation_inner_px=4,
        isolation_outer_px=6,
        isolation_max_ratio=10.0,
        saturated_mask=None,
        missing_mask=context.unread_mask_ext,
        isolation_min_valid_fraction=0.0,
        min_energy_fraction=0.75,
    )
    assert len(detected) == 1
    assert detected[0].v == pytest.approx(center[0], abs=0.05)
    assert detected[0].u == pytest.approx(center[1], abs=0.05)


def test_detect_image_sources_leaves_out_an_unsaturated_star_whose_masked_fit_fails(
    draw_gaussian_star: DrawGaussianStarFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A star with a lost pixel in its box and a failed fit is not measured by a moment.

    The core is read, so the star passes detection; the light of the lost pixel cannot be
    recovered by a moment, so the star is left out.

    Parameters:
        draw_gaussian_star: Stamps a Gaussian source onto a frame in place.
        monkeypatch: Makes the masked fit fail to return a center.
    """
    monkeypatch.setattr(star_field_module, 'centroid_fit_masked', lambda *a, **k: None)
    image = _star_field_image([(150.0, 150.0)], draw=draw_gaussian_star)
    missing = np.zeros(image.shape, dtype=bool)
    missing[150, 153] = True
    image[missing] = 0.0
    detected = _detect_image_sources(
        image,
        image_noise_sigma=1.0,
        sigma_px=1.2,
        detection_sigma=4.0,
        centroid_box_half_px=3,
        isolation_inner_px=4,
        isolation_outer_px=6,
        isolation_max_ratio=10.0,
        saturated_mask=None,
        missing_mask=missing,
        isolation_min_valid_fraction=0.5,
        min_energy_fraction=0.75,
    )
    assert detected == []


def _symmetric_bleeding_star() -> tuple[np.ndarray, np.ndarray]:
    """Return a frame with one clipped star and a one-pixel column bleed 6 px either side."""
    image = np.zeros((80, 80), dtype=np.float64)
    image[34:47, 40] = 255.0
    image[39:42, 39:42] = 255.0
    for dv, level in ((0, 120.0), (-1, 60.0), (1, 60.0)):
        image[40 + dv, 38] = level
        image[40 + dv, 42] = level
    return image, image >= 255.0


def test_detect_image_sources_finds_no_star_in_a_saturated_column_with_no_core() -> None:
    """A saturated column of one width, with no wider core, is not a star anywhere along it."""
    image = np.zeros((80, 80), dtype=np.float64)
    image[20:61, 40:42] = 255.0
    detected = _detect_image_sources(
        image,
        image_noise_sigma=1.0,
        sigma_px=1.0,
        detection_sigma=4.0,
        centroid_box_half_px=3,
        isolation_inner_px=4,
        isolation_outer_px=6,
        isolation_max_ratio=0.5,
        saturated_mask=image >= 255.0,
        missing_mask=np.zeros(image.shape, dtype=bool),
        isolation_min_valid_fraction=0.5,
        min_energy_fraction=0.75,
    )
    assert detected == []


def test_detect_image_sources_centers_a_two_sided_bleed_at_its_middle() -> None:
    """A bleed as long as the box on both sides of the core is measured at its middle."""
    image, saturated = _symmetric_bleeding_star()
    detected = _detect_image_sources(
        image,
        image_noise_sigma=1.0,
        sigma_px=1.0,
        detection_sigma=4.0,
        centroid_box_half_px=3,
        isolation_inner_px=4,
        isolation_outer_px=6,
        isolation_max_ratio=0.5,
        saturated_mask=saturated,
        missing_mask=np.zeros(image.shape, dtype=bool),
        isolation_min_valid_fraction=0.5,
        min_energy_fraction=0.75,
    )
    near = [s for s in detected if abs(s.v - 40.0) < 1.5 and abs(s.u - 40.0) < 1.5]
    assert len(near) == 1
    assert near[0].v == pytest.approx(40.0, abs=0.1)
    assert near[0].u == pytest.approx(40.0, abs=0.1)
