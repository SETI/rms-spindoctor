"""Tests for the pair photometry in ``_star_unique_two_star``."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
from tests.spindoctor.nav_technique.conftest import DrawGaussianStarFactory, NavFeatureFactory

from spindoctor.feature.feature import NavFeature
from spindoctor.feature.flags import StarFlags
from spindoctor.nav_technique._star_unique_two_star import (
    PairChoice,
    PairHypothesis,
    TwoStarAssignment,
    _unread_at,
    absent_stars,
    choose_pair,
    on_even_background,
    pair_hypotheses,
    peak_per_snr,
    source_peak,
    star_like_source,
    third_star_votes,
)

# The solution of a pair that moves every prediction by 2 rows and -3 columns.
_SHIFT = TwoStarAssignment(offset_vu=(2.0, -3.0), residual_px=0.0, rotation_rad=None).place

# A missing-data mask for the 200 x 200 test images with no pixel missing.
_READ = np.zeros((200, 200), dtype=bool)


def test_source_peak_is_the_brightest_pixel_above_the_local_background(
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """A Gaussian of peak 100 DN on a 50 DN floor stands 100 DN above it."""
    image = np.full((60, 60), 50.0)
    draw_gaussian_star(image, (30.0, 30.0), peak_dn=100.0)
    assert source_peak(image, (30.4, 29.6), box_half_px=3, missing_mask_ext=None) == pytest.approx(
        100.0
    )


def test_a_faint_source_on_clear_sky_is_on_an_even_background() -> None:
    """Noise of 1 DN around a 3 DN source is clear sky, though it exceeds a quarter of the peak.

    Fails if the background must be even to within ``max_spread_ratio`` of the peak even
    on clear sky, which refuses faint stars on noisy sky.
    """
    image = np.random.default_rng(3).normal(0.0, 1.0, (40, 40))
    image[20, 20] += 3.0
    assert (
        on_even_background(
            image,
            (20.0, 20.0),
            peak=3.0,
            max_spread_ratio=0.25,
            noise_sigma=1.0,
            box_half_px=3,
            missing_mask_ext=None,
        )
        is True
    )


def test_the_spread_limit_is_a_ratio_of_the_peak_off_clear_sky() -> None:
    """A step of 10 DN across the ring is 7 sigma over the noise and is judged by the peak.

    The ring's spread is 10 / 1.349 DN.  At a quarter of the peak the limit is that spread,
    so a peak at it is even and a peak just under it is not.  Fails if ``max_spread_ratio``
    is ignored.
    """
    image = np.zeros((40, 40))
    image[:, 20:] = 10.0
    spread = 10.0 / 1.349
    at_limit = on_even_background(
        image,
        (20.0, 20.0),
        peak=4.0 * spread * (1.0 + 1e-6),
        max_spread_ratio=0.25,
        noise_sigma=1.0,
        box_half_px=3,
        missing_mask_ext=None,
    )
    below_limit = on_even_background(
        image,
        (20.0, 20.0),
        peak=4.0 * spread * (1.0 - 1e-6),
        max_spread_ratio=0.25,
        noise_sigma=1.0,
        box_half_px=3,
        missing_mask_ext=None,
    )
    assert at_limit is True
    assert below_limit is False


def test_source_peak_is_zero_when_the_box_leaves_the_image() -> None:
    """A box and ring that do not fit inside the image hold no peak."""
    image = np.full((60, 60), 50.0)
    assert source_peak(image, (3.0, 30.0), box_half_px=3, missing_mask_ext=None) == 0.0


def test_peak_per_snr_is_the_geometric_mean_of_the_stars_quotients(
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """Two stars at the offset, 100 DN and 400 DN at SNR 10, give 20 DN per unit SNR."""
    image = np.zeros((200, 200))
    draw_gaussian_star(image, (52.0, 47.0), peak_dn=100.0)
    draw_gaussian_star(image, (152.0, 147.0), peak_dn=400.0)
    stars = [
        make_star_feature('star:UCAC4:0', predicted_vu=(50.0, 50.0), predicted_snr=10.0),
        make_star_feature('star:UCAC4:1', predicted_vu=(150.0, 150.0), predicted_snr=10.0),
    ]
    scale = peak_per_snr(
        image,
        stars,
        _SHIFT,
        detect_at=lambda star, target: target,
        box_half_px=3,
        missing_mask_ext=None,
    )
    assert scale == pytest.approx(20.0)


def test_peak_per_snr_is_none_when_a_star_is_not_found(
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """A star absent where the offset puts it leaves no scale."""
    image = np.zeros((200, 200))
    draw_gaussian_star(image, (52.0, 47.0), peak_dn=100.0)
    stars = [
        make_star_feature('star:UCAC4:0', predicted_vu=(50.0, 50.0), predicted_snr=10.0),
        make_star_feature('star:UCAC4:1', predicted_vu=(150.0, 150.0), predicted_snr=10.0),
    ]
    scale = peak_per_snr(
        image,
        stars,
        _SHIFT,
        detect_at=lambda star, target: target if target[0] < 100.0 else None,
        box_half_px=3,
        missing_mask_ext=None,
    )
    assert scale is None


def test_pair_hypotheses_count_every_star_found_at_the_offset() -> None:
    """Three stars with a source each at (2, -3) back the pair; a stray source does not."""
    predictions = [(50.0, 50.0), (150.0, 50.0), (100.0, 150.0)]
    sources = [[(52.0, 47.0), (70.0, 70.0)], [(152.1, 47.0)], [(101.9, 147.0)]]
    best = pair_hypotheses(predictions, sources, max_residual_px=1.2, max_rotation_rad=None)[0]
    assert best.support == 3
    assert best.solved.offset_vu == pytest.approx((2.0, -3.0), abs=0.1)


def test_pair_hypotheses_put_the_best_supported_pair_first() -> None:
    """A coincidence between two strongest sources ranks below a pair three stars back."""
    predictions = [(50.0, 50.0), (150.0, 50.0), (100.0, 150.0)]
    sources = [[(60.0, 65.0), (52.0, 47.0)], [(160.0, 65.0), (152.0, 47.0)], [(102.0, 147.0)]]
    found = pair_hypotheses(predictions, sources, max_residual_px=1.2, max_rotation_rad=None)
    assert found[0].solved.offset_vu == pytest.approx((2.0, -3.0))
    assert found[-1].support == 2


def test_pair_hypotheses_do_not_pair_one_source_with_itself() -> None:
    """A source in two stars' windows is not paired with itself."""
    predictions = [(50.0, 50.0), (50.5, 50.0)]
    sources = [[(52.0, 47.0)], [(52.0, 47.0)]]
    assert pair_hypotheses(predictions, sources, max_residual_px=1.2, max_rotation_rad=None) == []


def test_pair_hypotheses_refuse_a_residual_over_the_tolerance() -> None:
    """Two stars whose offsets differ by 3 px have a residual of 1.5 px and do not pass."""
    predictions = [(50.0, 50.0), (150.0, 50.0)]
    sources = [[(52.0, 47.0)], [(155.0, 47.0)]]
    assert pair_hypotheses(predictions, sources, max_residual_px=1.2, max_rotation_rad=None) == []


@pytest.mark.parametrize(('max_rotation_deg', 'n_pairs'), [(5.0, 0), (10.0, 1)])
def test_pair_hypotheses_refuse_a_rotation_at_the_limit(
    max_rotation_deg: float, n_pairs: int
) -> None:
    """Two stars 20 px apart turned 6 deg pass the residual, and the rotation limit decides.

    A 6 deg turn about their midpoint moves the two stars 2.09 px against each other, a
    residual of 1.05 px within the 1.2 px tolerance, so only ``max_rotation_rad`` refuses
    the pair.

    Parameters:
        max_rotation_deg: The rotation limit, in degrees.
        n_pairs: How many pairs should pass.
    """
    predictions = [(300.0, 300.0), (300.0, 320.0)]
    theta = math.radians(6.0)
    sources = [
        [(300.0 + 2.0 + 10.0 * math.sin(theta), 310.0 - 3.0 - 10.0 * math.cos(theta))],
        [(300.0 + 2.0 - 10.0 * math.sin(theta), 310.0 - 3.0 + 10.0 * math.cos(theta))],
    ]
    found = pair_hypotheses(
        predictions,
        sources,
        max_residual_px=1.2,
        max_rotation_rad=math.radians(max_rotation_deg),
    )
    assert len(found) == n_pairs


# Where the searched stars of the turned-solution tests are predicted, 300 px or more from
# pixel (0, 0).
_FAR_PREDICTIONS = [(300.0, 300.0), (310.0, 315.0)]


def _turned(rotation_deg: float, placed_vu: tuple[float, float]) -> TwoStarAssignment:
    """Return a rotated solution that puts the first far prediction at ``placed_vu``."""
    theta = math.radians(rotation_deg)
    pv, pu = _FAR_PREDICTIONS[0]
    offset = (
        placed_vu[0] - (math.cos(theta) * pv - math.sin(theta) * pu),
        placed_vu[1] - (math.sin(theta) * pv + math.cos(theta) * pu),
    )
    return TwoStarAssignment(offset_vu=offset, residual_px=0.1, rotation_rad=theta)


@pytest.mark.parametrize(
    ('other', 'agrees'),
    [
        (dataclasses.replace(_turned(2.0, (302.0, 297.0)), rotation_rad=0.0), False),
        (_turned(1.25, (302.0, 297.0)), True),
    ],
    ids=['same_offset_other_rotation', 'other_offset_same_placement'],
)
def test_turned_solutions_agree_by_where_they_put_the_stars(
    other: TwoStarAssignment, agrees: bool
) -> None:
    """Rotated solutions agree when they put the stars together, whatever their offsets.

    The first solution turns 2 deg and puts the first far star at (302, 297).  One with
    its offset and no turn puts the stars about 15 px away.  One turned 1.25 deg that puts
    the first star at the same place has an offset 5.6 px from the first's, yet puts the
    second star 0.24 px from where the first solution does.

    Parameters:
        other: The solution compared with the first.
        agrees: Whether the two should agree.
    """
    first = _turned(2.0, (302.0, 297.0))
    assert first.agrees_with(other, _FAR_PREDICTIONS, tolerance_px=2.4) is agrees


def test_choose_pair_counts_a_rival_with_the_same_offset_and_another_rotation() -> None:
    """A survivor that shares the chosen pair's offset but turns 2 deg more is a rival."""
    turned = _turned(2.0, (302.0, 297.0))
    straight = dataclasses.replace(turned, rotation_rad=0.0)
    hypotheses = [
        dataclasses.replace(_hyp(turned.offset_vu, 2), solved=solved)
        for solved in (turned, straight)
    ]
    choice = choose_pair(
        hypotheses,
        refute=lambda h: None,
        brightness=lambda h: 1.0,
        predictions=_FAR_PREDICTIONS,
        tolerance_px=2.4,
        rival_factor=4.0,
    )
    assert choice.rivals == 1


def test_star_like_source_skips_a_source_unlike_the_star(
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """At 10 DN per unit SNR, an SNR-10 star's source is the 100 DN one, not the 500 DN one."""
    image = np.zeros((200, 200))
    draw_gaussian_star(image, (50.0, 50.0), peak_dn=500.0)
    draw_gaussian_star(image, (120.0, 120.0), peak_dn=100.0)
    star = make_star_feature('star:UCAC4:0', predicted_vu=(80.0, 80.0), predicted_snr=10.0)
    found = star_like_source(
        image,
        star,
        [(50.0, 50.0), (120.0, 120.0)],
        peak_per_snr=10.0,
        peak_factor=4.0,
        box_half_px=3,
        missing_mask_ext=None,
    )
    assert found == (120.0, 120.0)


@pytest.mark.parametrize(('n_sources', 'located'), [(1, True), (2, False)])
def test_star_like_source_without_a_scale_needs_a_lone_source(
    make_star_feature: NavFeatureFactory, n_sources: int, located: bool
) -> None:
    """With no scale a window's one source stands for the star, and two leave it unlocated."""
    star = make_star_feature('star:UCAC4:0', predicted_vu=(80.0, 80.0), predicted_snr=10.0)
    found = star_like_source(
        np.zeros((200, 200)),
        star,
        [(50.0, 50.0), (120.0, 120.0)][:n_sources],
        peak_per_snr=None,
        peak_factor=4.0,
        box_half_px=3,
        missing_mask_ext=None,
    )
    assert (found is not None) is located


def test_star_like_source_of_several_as_bright_as_the_star_is_none(
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """Two sources that could each be an SNR-10 star at 10 DN per unit SNR locate it nowhere."""
    image = np.zeros((200, 200))
    draw_gaussian_star(image, (50.0, 50.0), peak_dn=90.0)
    draw_gaussian_star(image, (120.0, 120.0), peak_dn=110.0)
    star = make_star_feature('star:UCAC4:0', predicted_vu=(80.0, 80.0), predicted_snr=10.0)
    found = star_like_source(
        image,
        star,
        [(50.0, 50.0), (120.0, 120.0)],
        peak_per_snr=10.0,
        peak_factor=4.0,
        box_half_px=3,
        missing_mask_ext=None,
    )
    assert found is None


def _absent_count(
    image: np.ndarray,
    stars: list[NavFeature],
    *,
    faint_snr: float = 10.0,
    missing: np.ndarray = _READ,
) -> int:
    """Count absent stars at offset (2, -3), 10 DN per unit SNR, 20 px padding."""
    return absent_stars(
        image,
        stars,
        _SHIFT,
        faint_snr=faint_snr,
        peak_per_snr=10.0,
        peak_factor=4.0,
        margin_vu=(20, 20),
        noise_sigma=1.0,
        box_half_px=3,
        missing_mask_ext=missing,
    )


def _lost_from_row(first_row: int) -> np.ndarray:
    """Return a 200 x 200 missing-data mask whose rows from ``first_row`` on are lost."""
    missing = np.zeros((200, 200), dtype=bool)
    missing[first_row:, :] = True
    return missing


@pytest.mark.parametrize(('drawn_dn', 'absent'), [(0.0, 1), (100.0, 0)])
def test_absent_stars_count_a_star_missing_from_clear_sky(
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
    drawn_dn: float,
    absent: int,
) -> None:
    """An SNR-10 star expected at 100 DN is absent when nothing is there."""
    image = np.random.default_rng(1).normal(0.0, 1.0, (200, 200))
    draw_gaussian_star(image, (102.0, 97.0), peak_dn=drawn_dn)
    star = make_star_feature('star:UCAC4:0', predicted_vu=(100.0, 100.0), predicted_snr=10.0)
    assert _absent_count(image, [star]) == absent


@pytest.mark.parametrize(
    ('where', 'snr'),
    [
        ('in-padding', 10.0),
        ('fainter-than-the-pair', 5.0),
        ('on-a-ring', 10.0),
        ('saturated-catalog-magnitude', 10.0),
    ],
)
def test_absent_stars_judge_only_a_bright_star_on_clear_sky_in_the_image(
    make_star_feature: NavFeatureFactory,
    where: str,
    snr: float,
) -> None:
    """A star in the padding, fainter than the pair, on a textured ring, or of saturated
    catalog magnitude is not judged."""
    rng = np.random.default_rng(2)
    image = rng.normal(0.0, 1.0, (200, 200))
    pred = (8.0, 100.0) if where == 'in-padding' else (100.0, 100.0)
    if where == 'on-a-ring':
        image[80:120, :] += rng.normal(50.0, 10.0, (40, 200))
    star = make_star_feature('star:UCAC4:0', predicted_vu=pred, predicted_snr=snr)
    if where == 'saturated-catalog-magnitude':
        assert isinstance(star.flags, StarFlags)
        star = dataclasses.replace(
            star, flags=dataclasses.replace(star.flags, photometry_saturated=True)
        )
    assert _absent_count(image, [star]) == 0


@pytest.mark.parametrize(('first_lost_row', 'absent'), [(108, 0), (109, 1)])
def test_absent_stars_do_not_judge_a_star_where_lines_were_lost(
    make_star_feature: NavFeatureFactory,
    first_lost_row: int,
    absent: int,
) -> None:
    """A star put at row 102 is not judged when a lost row lies within the 6 px it is read
    over, and is judged absent when the lost rows begin just beyond them."""
    image = np.random.default_rng(1).normal(0.0, 1.0, (200, 200))
    missing = _lost_from_row(first_lost_row)
    image[missing] = 0.0
    star = make_star_feature('star:UCAC4:0', predicted_vu=(100.0, 100.0), predicted_snr=10.0)
    assert _absent_count(image, [star], missing=missing) == absent


@pytest.mark.parametrize(
    ('near', 'found', 'votes'),
    [
        ((52.1, 46.9), (70.0, 30.0), (1, 0)),
        (None, (52.1, 46.9), (1, 0)),
        (None, (70.0, 30.0), (0, 0)),
    ],
    ids=['found-near-the-target', 'found-in-its-window-at-the-target', 'found-elsewhere'],
)
def test_a_star_put_beside_lost_lines_votes_only_when_found(
    make_star_feature: NavFeatureFactory,
    near: tuple[float, float] | None,
    found: tuple[float, float],
    votes: tuple[int, int],
) -> None:
    """A star put on row 52 with lost rows from 58 agrees when found there, by either
    search, and a source elsewhere in its window does not count against the solution."""
    star = make_star_feature('star:UCAC4:0', predicted_vu=(50.0, 50.0), predicted_snr=10.0)
    result = third_star_votes(
        [star],
        _SHIFT,
        detect=lambda feature: found,
        detect_near=lambda feature, target: near,
        tolerance_px=2.4,
        missing_mask_ext=_lost_from_row(58),
        box_half_px=3,
    )
    assert result == votes


def test_a_star_with_no_detection_casts_no_vote(
    make_star_feature: NavFeatureFactory,
) -> None:
    """Stars whose windows hold nothing neither agree nor disagree."""
    others = [
        make_star_feature(f'star:UCAC4:{k}', predicted_vu=(50.0 * k, 50.0), predicted_snr=10.0)
        for k in range(3)
    ]
    votes = third_star_votes(
        others,
        _SHIFT,
        detect=lambda star: None,
        detect_near=lambda star, target: None,
        tolerance_px=2.4,
        missing_mask_ext=_READ,
        box_half_px=3,
    )
    assert votes == (0, 0)


@pytest.mark.parametrize(
    ('near', 'votes'),
    [((52.1, 46.9), (1, 0)), (None, (0, 1))],
    ids=['found-at-the-offset', 'absent-at-the-offset'],
)
def test_a_star_found_at_the_offset_agrees_whatever_else_its_window_holds(
    make_star_feature: NavFeatureFactory,
    near: tuple[float, float] | None,
    votes: tuple[int, int],
) -> None:
    """A brighter source elsewhere in the window votes only when the star is absent."""
    star = make_star_feature('star:UCAC4:0', predicted_vu=(50.0, 50.0), predicted_snr=10.0)
    result = third_star_votes(
        [star],
        _SHIFT,
        detect=lambda feature: (70.0, 30.0),
        detect_near=lambda feature, target: near,
        tolerance_px=2.4,
        missing_mask_ext=_READ,
        box_half_px=3,
    )
    assert result == votes


def test_a_star_is_sought_where_the_offset_puts_it(
    make_star_feature: NavFeatureFactory,
) -> None:
    """The near search is centered on the prediction moved by the offset."""
    star = make_star_feature('star:UCAC4:0', predicted_vu=(50.0, 50.0), predicted_snr=10.0)
    targets: list[tuple[float, float]] = []

    def detect_near(feature: object, target: tuple[float, float]) -> tuple[float, float] | None:
        targets.append(target)
        return None

    third_star_votes(
        [star],
        _SHIFT,
        detect=lambda feature: None,
        detect_near=detect_near,
        tolerance_px=2.4,
        missing_mask_ext=_READ,
        box_half_px=3,
    )
    assert targets == [(52.0, 47.0)]


@pytest.mark.parametrize('distance_px', [2.6, 3.3])
def test_a_source_beyond_the_tolerance_of_the_offset_does_not_agree(
    make_star_feature: NavFeatureFactory,
    distance_px: float,
) -> None:
    """A near detection beyond the tolerance from the moved prediction casts no vote."""
    star = make_star_feature('star:UCAC4:0', predicted_vu=(50.0, 50.0), predicted_snr=10.0)
    result = third_star_votes(
        [star],
        _SHIFT,
        detect=lambda feature: None,
        detect_near=lambda feature, target: (target[0] + distance_px, target[1]),
        tolerance_px=2.4,
        missing_mask_ext=_READ,
        box_half_px=3,
    )
    assert result == (0, 0)


@pytest.mark.parametrize(
    ('second_detection', 'votes'),
    [((70.5, 30.4), (0, 1)), ((71.2, 30.0), (0, 2))],
    ids=['same-source', 'distinct-sources'],
)
def test_one_source_in_two_windows_disagrees_once(
    make_star_feature: NavFeatureFactory,
    second_detection: tuple[float, float],
    votes: tuple[int, int],
) -> None:
    """Two stars whose windows return one source cast one disagreeing vote between them."""
    stars = [
        make_star_feature(
            f'star:UCAC4:{k}', predicted_vu=(50.0 + 20.0 * k, 50.0), predicted_snr=10.0
        )
        for k in range(2)
    ]
    detections = {stars[0].feature_id: (70.0, 30.0), stars[1].feature_id: second_detection}
    result = third_star_votes(
        stars,
        _SHIFT,
        detect=lambda feature: detections[feature.feature_id],
        detect_near=lambda feature, target: None,
        tolerance_px=2.4,
        missing_mask_ext=_READ,
        box_half_px=3,
    )
    assert result == votes


def _hyp(offset_vu: tuple[float, float], support: int) -> PairHypothesis:
    """Return a pair hypothesis at an offset with a given support."""
    return PairHypothesis(
        star_indices=(0, 1),
        ranks=(0, 0),
        detections=((0.0, 0.0), (10.0, 10.0)),
        solved=TwoStarAssignment(offset_vu=offset_vu, residual_px=0.1, rotation_rad=None),
        support=support,
        spread_px=0.0,
    )


def _choose(
    hypotheses: list[PairHypothesis],
    lights: dict[tuple[float, float], float | None],
    refuted: frozenset[tuple[float, float]] = frozenset(),
) -> PairChoice:
    """Choose among hypotheses whose brightness and refutation are looked up by offset."""
    return choose_pair(
        hypotheses,
        refute=lambda h: 'refuted' if h.solved.offset_vu in refuted else None,
        brightness=lambda h: lights[h.solved.offset_vu],
        predictions=[(0.0, 0.0)],
        tolerance_px=2.4,
        rival_factor=4.0,
    )


def test_choose_pair_takes_the_brightest_of_equally_backed_pairs() -> None:
    """A pair ten times brighter wins though it comes second."""
    choice = _choose(
        [_hyp((0.0, 0.0), 2), _hyp((20.0, 0.0), 2)], {(0.0, 0.0): 1.0, (20.0, 0.0): 10.0}
    )
    assert choice.best is not None
    assert choice.best.solved.offset_vu == (20.0, 0.0)
    assert choice.rivals == 0


@pytest.mark.parametrize(('light', 'rivals'), [(3.0, 1), (None, 1), (1.0, 0)])
def test_choose_pair_counts_a_rival_within_the_factor_or_of_unknown_brightness(
    light: float | None, rivals: int
) -> None:
    """A second pair at 3 of the first's 10 is a rival; so is one of unknown brightness."""
    choice = _choose(
        [_hyp((0.0, 0.0), 2), _hyp((20.0, 0.0), 2)], {(0.0, 0.0): 10.0, (20.0, 0.0): light}
    )
    assert choice.rivals == rivals


def test_choose_pair_judges_no_pair_less_backed_than_the_first_survivor() -> None:
    """A brighter pair backed by fewer stars is neither chosen nor a rival."""
    choice = _choose(
        [_hyp((0.0, 0.0), 3), _hyp((20.0, 0.0), 2)], {(0.0, 0.0): 1.0, (20.0, 0.0): 10.0}
    )
    assert choice.best is not None
    assert choice.best.solved.offset_vu == (0.0, 0.0)
    assert choice.rivals == 0


def test_choose_pair_sets_aside_every_pair_near_a_refuted_offset() -> None:
    """A pair 1 px from a refuted offset is set aside, and the next offset is chosen."""
    choice = _choose(
        [_hyp((0.0, 0.0), 3), _hyp((1.0, 0.0), 3), _hyp((20.0, 0.0), 2)],
        {(0.0, 0.0): 1.0, (1.0, 0.0): 1.0, (20.0, 0.0): 1.0},
        refuted=frozenset({(0.0, 0.0)}),
    )
    assert choice.best is not None
    assert choice.best.solved.offset_vu == (20.0, 0.0)
    assert choice.reasons == ['refuted']


def test_source_peak_reads_no_unread_pixel() -> None:
    """Changing only the unread pixels of the box and ring leaves the peak as it is."""
    image = np.full((60, 60), 50.0)
    image[30, 30] += 100.0
    unread = np.zeros(image.shape, dtype=bool)
    unread[27:29, 27:29] = True
    unread[24, 24:30] = True
    first = source_peak(
        np.where(unread, 1.0e12, image), (30.0, 30.0), box_half_px=3, missing_mask_ext=unread
    )
    second = source_peak(
        np.where(unread, -1.0e12, image), (30.0, 30.0), box_half_px=3, missing_mask_ext=unread
    )
    assert first == second
    assert first == 100.0


def test_source_peak_takes_its_background_from_the_read_ring_pixels() -> None:
    """With most of the background ring unread, the background is the median of the rest.

    The ring's outer square border, 48 of its 88 pixels, is unread and reads back as
    zero; were those counted, the median background would be 0.0 and the peak 150.0.
    """
    image = np.full((60, 60), 50.0)
    image[30, 30] += 100.0
    unread = np.zeros(image.shape, dtype=bool)
    unread[24:37, 24:37] = True
    unread[25:36, 25:36] = False
    image[unread] = 0.0
    assert source_peak(image, (30.0, 30.0), box_half_px=3, missing_mask_ext=unread) == 100.0


def test_source_peak_is_zero_when_the_whole_box_is_unread() -> None:
    """A box with no read pixel has no brightest pixel to measure."""
    image = np.full((60, 60), 50.0)
    unread = np.zeros(image.shape, dtype=bool)
    unread[27:34, 27:34] = True
    assert source_peak(image, (30.0, 30.0), box_half_px=3, missing_mask_ext=unread) == 0.0


@pytest.mark.parametrize(('v', 'u'), [(30, 30), (24, 36), (36, 24)])
def test_unread_guard_covers_the_box_and_the_whole_background_ring(v: int, u: int) -> None:
    """An unread pixel at the center, or at a corner of the ring 3 px outside the box, trips it."""
    unread = np.zeros((60, 60), dtype=bool)
    unread[v, u] = True
    assert _unread_at(unread, (30.0, 30.0), box_half_px=3)
