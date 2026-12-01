"""Unit tests for the photometric fit of measured star fields."""

from __future__ import annotations

import functools
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import scipy.special
from numpy.typing import NDArray
from util.star_photometry.star_limit_fit import (
    FitResult,
    _apcorr,
    _dimmest_visible,
    _fit_detection_limit,
    _measured_terms,
    _predict_dn,
    _set_camera_mags,
    fit_camera,
    is_held_out,
    load_records,
    summary_json,
)
from util.star_photometry.star_zero_point import (
    _tukey_lstsq,
    fit_frame_resampled_sigmas,
    fit_star_rates,
    fit_zero_point,
)

FloatArray = NDArray[np.float64]

# The planted zero point (2.5 log10 of DN per second for V = 0), filter offset, gain term,
# and color term.
ZERO_POINT, RED_OFFSET, GAIN_40K, COLOR_TERM = 15.0, 2.0, -1.5, -0.4


def _zp_row(
    filter_name: str,
    gain: str,
    vmag: float,
    zp_error: float = 0.0,
    b_minus_v: float | None = None,
) -> dict[str, Any]:
    """Return a zero-point star row whose DN follows the planted photometry.

    Parameters:
        filter_name: ``'CLEAR'`` or ``'RED'``.
        gain: ``'10K'`` or ``'40K'``.
        vmag: The star's V magnitude.
        zp_error: Magnitudes added to the star's zero point.
        b_minus_v: The star's measured color, which dims it by ``COLOR_TERM`` times
            itself, or None for a star without a measured color.

    Returns:
        The row.
    """
    zp = ZERO_POINT + zp_error + (GAIN_40K if gain == '40K' else 0.0)
    zp -= RED_OFFSET if filter_name == 'RED' else 0.0
    zp -= 0.0 if b_minus_v is None else COLOR_TERM * b_minus_v
    return {
        'image_id': 'F0',
        'filter': filter_name,
        'gain': gain,
        'vmag': vmag,
        'bmag': None if b_minus_v is None else vmag + b_minus_v,
        'texp': 1.0,
        'total_dn': 10 ** (0.4 * (zp - vmag)),
    }


def _rows(states: list[tuple[str, str]]) -> list[dict[str, Any]]:
    """Return 20 stars in each filter and gain state, with 0.05 mag of scatter.

    Parameters:
        states: ``(filter, gain)`` of each group.

    Returns:
        The rows.
    """
    rng = np.random.default_rng(130)
    return [
        _zp_row(f, g, float(rng.uniform(6.0, 10.0)), float(rng.normal(0.0, 0.05)))
        for f, g in states
        for _ in range(20)
    ]


def _fit(
    rows: list[dict[str, Any]], *, calibrated: bool = True, color_term: bool = False
) -> FitResult:
    """Fit rows against CLEAR and 10K, with a minimum of 15 stars per term.

    Parameters:
        rows: The rows.
        calibrated: Whether RED has a calibration offset (2.5 mag); no other state has one.
        color_term: Whether to fit the color term.

    Returns:
        The fit.
    """
    result = FitResult(camera='TEST')
    fit_zero_point(
        result,
        rows,
        reference_filter='CLEAR',
        reference_gain='10K',
        min_term_stars=15,
        calibration_offsets={'RED': 2.5} if calibrated else {},
        calibration_gain_ratios={},
        color_term=color_term,
    )
    return result


def _colored_rows() -> list[dict[str, Any]]:
    """Return 30 CLEAR stars at 10K with colors from 0 to 1.5, and 10 without a color.

    Returns:
        The rows.
    """
    rng = np.random.default_rng(130)
    colored = [
        _zp_row(
            'CLEAR',
            '10K',
            float(rng.uniform(6.0, 10.0)),
            float(rng.normal(0.0, 0.02)),
            b_minus_v=float(rng.uniform(0.0, 1.5)),
        )
        for _ in range(30)
    ]
    return colored + [_zp_row('CLEAR', '10K', 8.0, 1.0) for _ in range(10)]


def test_zero_point_fits_a_planted_color_term() -> None:
    """Stars whose DN follows V + c (B - V) give back c."""
    assert _fit(_colored_rows(), color_term=True).color_term == pytest.approx(COLOR_TERM, abs=0.05)


def test_color_term_fit_leaves_out_stars_without_a_color() -> None:
    """Only the stars with a measured color enter a fit of the color term."""
    assert _fit(_colored_rows(), color_term=True).n_zp_stars == 30


def test_color_term_fit_needs_the_minimum_of_colored_stars() -> None:
    """Two CLEAR stars left after 13 RED stars are pruned cannot carry a color term."""
    rows = _colored_rows()[:2] + [
        _zp_row('RED', '10K', 8.0 + 0.1 * k, b_minus_v=0.1 * k) for k in range(13)
    ]
    assert not _fit(rows, color_term=True).zero_point_identified


def test_predicted_dn_reads_the_camera_magnitude() -> None:
    """A star of V 10 and B - V 1 is predicted at camera magnitude 9.6 for c = -0.4."""
    result = FitResult(
        camera='TEST',
        rate_vmag0=1.0e6,
        color_term=COLOR_TERM,
        filter_offsets={'CLEAR': 0.0},
        gain_ratio={'10K': 1.0},
    )
    rows = [{'vmag': 10.0, 'b_minus_v': 1.0, 'filter': 'CLEAR', 'gain': '10K', 'texp': 1.0}]
    _set_camera_mags(result, rows)
    assert _predict_dn(result, rows[0]) == pytest.approx(1.0e6 * 10 ** (-0.4 * 9.6))


def test_zero_point_separates_filter_and_gain() -> None:
    """Stars in three filter-gain combinations recover the planted filter offset and gain."""
    result = _fit(_rows([('CLEAR', '10K'), ('RED', '40K'), ('RED', '10K')]))
    assert result.zero_point_identified
    assert result.filter_offsets['RED'] == pytest.approx(RED_OFFSET, abs=0.05)
    assert 2.5 * math.log10(result.gain_ratio['40K']) == pytest.approx(GAIN_40K, abs=0.05)


def test_zero_point_unidentified_when_filter_and_gain_coincide() -> None:
    """Every RED star at 40K and every CLEAR star at 10K cannot separate filter from gain."""
    result = _fit(_rows([('CLEAR', '10K'), ('RED', '40K')]))
    assert not result.zero_point_identified
    assert result.filter_offsets == {}
    assert result.gain_ratio == {}
    assert math.isnan(result.rate_vmag0)


def test_zero_point_unidentified_when_weighting_drops_the_separating_stars() -> None:
    """Two discordant RED stars at 10K, rejected as outliers, leave filter and gain mixed."""
    rows = _rows([('CLEAR', '10K'), ('RED', '40K')])
    rows += [_zp_row('RED', '10K', 8.0, 5.0), _zp_row('RED', '10K', 8.0, -5.0)]
    result = _fit(rows)
    assert not result.zero_point_identified
    assert result.filter_offsets == {}


def test_zero_point_fixes_a_filter_with_too_few_stars() -> None:
    """Three RED stars cannot pin down RED's offset, which takes the calibration value."""
    rows = _rows([('CLEAR', '10K'), ('CLEAR', '40K')]) + _rows([('RED', '10K')])[:3]
    result = _fit(rows)
    assert result.filter_offsets['RED'] == 2.5
    assert result.filters_not_measured == ['RED']


def test_zero_point_keeps_an_exact_majority() -> None:
    """Sixteen stars with one zero point and four 1 mag off give the sixteen's rate."""
    rows = [_zp_row('CLEAR', '10K', 8.0)] * 16 + [_zp_row('CLEAR', '10K', 8.0, 1.0)] * 4
    result = _fit(rows)
    assert result.zero_point_identified
    assert result.rate_vmag0 == pytest.approx(10 ** (0.4 * ZERO_POINT), rel=1e-9)


def test_zero_point_of_identical_stars() -> None:
    """Twenty stars with one zero point give that zero point's rate."""
    result = _fit([_zp_row('CLEAR', '10K', 8.0)] * 20)
    assert result.zero_point_identified
    assert result.rate_vmag0 == pytest.approx(10 ** (0.4 * ZERO_POINT), rel=1e-9)


def test_zero_point_keeps_a_term_whose_stars_scatter_by_nanomagnitudes() -> None:
    """Sixteen stars scattered by 2e-9 mag about their own term keep it, beside 20 exact ones."""
    a = np.array([[1.0, 0.0]] * 20 + [[1.0, 1.0]] * 16)
    b = np.array([10.0] * 20 + [12.0 - 2e-9, 12.0 + 2e-9] * 8)
    x, _, _, weights = _tukey_lstsq(a, b)
    assert x == pytest.approx([10.0, 2.0], abs=1e-6)
    assert np.all(weights > 0.99)


def test_zero_point_drops_a_filter_left_without_its_gain_states() -> None:
    """RED's 15 stars, all at gain states with too few stars, leave the CLEAR fit standing."""
    rows = _rows([('CLEAR', '10K')] * 5)
    rows += _rows([('RED', '40K')])[:8] + _rows([('RED', '100K')])[:7]
    result = _fit(rows, calibrated=False)
    assert result.zero_point_identified
    assert result.n_zp_stars == 100
    assert result.filters_not_measured == ['RED']
    assert result.gains_not_measured == ['100K', '40K']


def test_zero_point_reports_uncalibrated_states_not_measured() -> None:
    """A filter and a gain state with too few stars and no calibration value are reported."""
    rows = _rows([('CLEAR', '10K')]) + _rows([('RED', '10K')])[:3] + _rows([('CLEAR', '40K')])[:3]
    result = _fit(rows, calibrated=False)
    assert result.filters_not_measured == ['RED']
    assert result.gains_not_measured == ['40K']
    assert 'RED' not in result.filter_offsets
    assert '40K' not in result.gain_ratio


def test_zero_point_counts_only_frames_with_a_fitting_star() -> None:
    """A frame whose only stars are through a filter with too few stars is not counted."""
    red = _rows([('RED', '10K')])[:3]
    for row in red:
        row['image_id'] = 'F1'
    result = _fit(_rows([('CLEAR', '10K')]) + red)
    assert result.n_fit_frames == 1


# The frames of the frame-resampling tests: 40 frames of 100 stars, each frame's zero point
# or color term off by its own amount, the same for all of its stars.
N_SHARED_FRAMES, N_FRAME_STARS = 40, 100


def _frame_resampled_fit(*, zp_sigma: float, color_sigma: float) -> tuple[FitResult, FloatArray]:
    """Fit colored CLEAR stars at 10K whose frames share errors, and resample the frames.

    Parameters:
        zp_sigma: The spread of the frames' zero-point errors (magnitudes).
        color_sigma: The spread of the frames' color-term errors.

    Returns:
        The fit (with a color term), and each frame's zero-point error.
    """
    rng = np.random.default_rng(1327)
    zp_errors = rng.normal(0.0, zp_sigma, N_SHARED_FRAMES)
    color_errors = rng.normal(0.0, color_sigma, N_SHARED_FRAMES)
    rows = []
    for k in range(N_SHARED_FRAMES):
        for _ in range(N_FRAME_STARS):
            bv = float(rng.uniform(0.0, 1.5))
            error = float(zp_errors[k] - color_errors[k] * bv + rng.normal(0.0, 0.01))
            row = _zp_row('CLEAR', '10K', float(rng.uniform(6.0, 10.0)), error, b_minus_v=bv)
            rows.append(row | {'image_id': f'F{k}'})
    fit = functools.partial(
        fit_zero_point,
        reference_filter='CLEAR',
        reference_gain='10K',
        min_term_stars=15,
        calibration_offsets={},
        calibration_gain_ratios={},
        color_term=True,
    )
    result = FitResult(camera='TEST')
    fit(result, rows)
    fit_frame_resampled_sigmas(result, rows, fit)
    return result, zp_errors


def test_frame_resampled_rate_sigma_carries_the_frames_shared_error() -> None:
    """The rate's spread over frame draws is the standard error of the frames' mean error."""
    result, zp_errors = _frame_resampled_fit(zp_sigma=0.1, color_sigma=0.0)
    expected = float(np.std(zp_errors)) / math.sqrt(N_SHARED_FRAMES)
    assert result.rate_sigma_mag_frames == pytest.approx(expected, rel=0.25)


def test_frame_resampled_color_term_sigma_carries_the_frames_shared_error() -> None:
    """Frames with their own color terms spread the color term past the star-count sigma."""
    result, _ = _frame_resampled_fit(zp_sigma=0.0, color_sigma=0.1)
    assert result.color_term_sigma_frames > 3.0 * result.color_term_sigma


def _record(
    image_id: str,
    stars: list[dict[str, Any]],
    *,
    budget_reached: bool = False,
    galactic_latitude: float = 30.0,
) -> dict[str, Any]:
    """Return an accepted CLEAR, 10K, full-frame record of 1 s holding ``stars``.

    Parameters:
        image_id: The frame's image ID.
        stars: The star records.
        budget_reached: Whether the frame's catalog list reached the star budget.
        galactic_latitude: The galactic latitude of the frame's center (degrees).

    Returns:
        The record.
    """
    frame = {
        'image_id': image_id,
        'filter_name': 'CLEAR',
        'gain_state': '10K',
        'mode': 'FULL',
        'texp': 1.0,
        'extra': {},
    }
    return {
        'frame': frame,
        'fix': {'accepted': True, 'n_agree': 3},
        'current_limit': 10.0,
        'deep_limit': 14.0,
        'budget_reached': budget_reached,
        'galactic_latitude': galactic_latitude,
        'stars': stars,
    }


def _clean_star(vmag: float, zp: float) -> dict[str, Any]:
    """Return a clean, detected Tycho-2 star record whose DN in 1 s follows a zero point.

    Parameters:
        vmag: The star's V magnitude.
        zp: 2.5 log10 of the DN per second of a V = 0 star.

    Returns:
        The star record.
    """
    dn = 10 ** (0.4 * (zp - vmag))
    return {
        'vmag': vmag,
        'bmag': None,
        'b_minus_v': 0.6,
        'catalog': 'tycho2',
        'detected': True,
        'flux': dn,
        'flux_big': dn,
        'flux_big_sigma': dn / 100.0,
        'saturated': False,
        'blended': False,
        'conflict': '',
        'photometry_saturated': False,
        'smeared': False,
    }


def _left_out_fit(*, near_plane: bool = False, despiked: bool = False) -> FitResult:
    """Fit two frames of 10 stars at ``ZERO_POINT`` and a third frame of 30 to leave out.

    The third frame's stars read a magnitude brighter, so they would carry the zero point
    were they in it.  The zero point leaves out frames within 5 degrees of the galactic
    plane.

    Parameters:
        near_plane: Whether the third frame lies 4 degrees south of the galactic plane
            rather than reaching the star budget.
        despiked: Whether the third frame's stars are flagged as having their cores
            changed by the archive's despike step, rather than the frame reaching the star
            budget.

    Returns:
        The fit.
    """
    ids = [f'F{k}' for k in range(30) if not is_held_out(f'F{k}')][:3]
    stars = [_clean_star(8.0 + 0.1 * j, ZERO_POINT) for j in range(10)]
    records = [_record(ids[k], stars, galactic_latitude=5.0) for k in range(2)]
    flagged = [_clean_star(8.0 + 0.1 * j, ZERO_POINT + 1.0) for j in range(30)]
    if near_plane:
        records.append(_record(ids[2], flagged, galactic_latitude=-4.0))
    elif despiked:
        records.append(_record(ids[2], [dict(s, core_despiked=True) for s in flagged]))
    else:
        records.append(_record(ids[2], flagged, budget_reached=True))
    return fit_camera(
        'TEST',
        records,
        reference_filter='CLEAR',
        reference_gain='10K',
        zero_point_min_galactic_latitude=5.0,
    )


def test_a_budget_reached_frame_is_left_out_of_the_zero_point() -> None:
    """The rate comes from the two frames below the budget alone."""
    assert 2.5 * math.log10(_left_out_fit().rate_vmag0) == pytest.approx(ZERO_POINT, abs=1e-6)


def test_a_budget_reached_frame_is_left_out_of_the_detection_limit() -> None:
    """The detection limit counts the 20 stars of the two frames below the budget."""
    assert _left_out_fit().min_detectable_dn_insufficient['FULL'] == '20 stars'


def test_a_frame_near_the_galactic_plane_is_left_out_of_the_zero_point() -> None:
    """The rate comes from the two frames at the latitude limit; the one 4 deg south is out."""
    rate = _left_out_fit(near_plane=True).rate_vmag0
    assert 2.5 * math.log10(rate) == pytest.approx(ZERO_POINT, abs=1e-6)


def test_a_frame_near_the_galactic_plane_stays_in_the_detection_limit() -> None:
    """The detection limit counts the 50 stars of all three frames, every one detected."""
    result = _left_out_fit(near_plane=True)
    assert result.min_detectable_dn_insufficient['FULL'] == '50 detected and 0 undetected stars'


def test_a_despiked_star_is_left_out_of_the_zero_point() -> None:
    """The rate comes from the 20 intact stars; the 30 with despiked cores are out."""
    rate = _left_out_fit(despiked=True).rate_vmag0
    assert 2.5 * math.log10(rate) == pytest.approx(ZERO_POINT, abs=1e-6)


def test_a_despiked_star_stays_in_the_detection_limit() -> None:
    """The detection limit counts all 50 stars, the despiked ones as the navigator meets them."""
    result = _left_out_fit(despiked=True)
    assert result.min_detectable_dn_insufficient['FULL'] == '50 detected and 0 undetected stars'


def test_a_despiked_star_is_left_out_of_the_aperture_correction() -> None:
    """Five intact stars set the ratio of 1.2; five despiked ones reading 2.0 do not."""
    rows = [
        {**_clean_star(8.0, ZERO_POINT), 'mode': 'FULL', 'core_despiked': despiked}
        for despiked in [False] * 5 + [True] * 5
    ]
    for row in rows:
        row['flux_big'] = row['flux'] * (2.0 if row['core_despiked'] else 1.2)
    assert _apcorr(rows) == {'FULL': pytest.approx(1.2)}


# The planted rate fit: 2.5 log10 of the rate of a V = 0 star of B - V 0.65, its color term.
RATE_ZP, RATE_COLOR = 21.0, 0.3


def _rate_rows(
    n: int, *, gain_offset: float = 0.0, radius_slope: float = 0.0, frame_offset: float = 0.0
) -> list[dict[str, Any]]:
    """Return star rows whose rates follow the planted rate fit, with 0.05 mag of scatter.

    Every other star is at gain ``'12'`` and reads ``gain_offset`` magnitudes brighter;
    every star reads ``radius_slope`` magnitudes brighter for each unit of its ``radius``;
    the stars of even frames read ``frame_offset`` brighter and those of odd frames that
    much fainter.

    Parameters:
        n: The number of stars.
        gain_offset: The planted offset of the gain-12 stars (magnitudes).
        radius_slope: The planted change per unit of radius (magnitudes).
        frame_offset: The planted offset of each frame from the rate (magnitudes).

    Returns:
        The rows, three stars to a frame.
    """
    rng = np.random.default_rng(1294)
    rows = []
    for k in range(n):
        vmag, bv, radius = rng.uniform(10.0, 14.0), rng.uniform(0.2, 1.4), rng.uniform(0.0, 1.0)
        gain = '12' if k % 2 else '29'
        z = RATE_ZP + RATE_COLOR * (bv - 0.65) + rng.normal(0.0, 0.05) + radius_slope * radius
        z += gain_offset if gain == '12' else 0.0
        z += frame_offset if (k // 3) % 2 == 0 else -frame_offset
        rows.append(
            {
                'image_id': f'F{k // 3}',
                'vmag': vmag,
                'bv': bv,
                'gain': gain,
                'radius': radius,
                'rate': 10 ** (0.4 * (z - vmag)),
            }
        )
    return rows


def test_rate_fit_recovers_the_rate_at_the_reference_color() -> None:
    """Stars of many colors give the planted rate of a V = 0 star of B - V 0.65."""
    fit = fit_star_rates(_rate_rows(200), reference_color=0.65)
    assert fit is not None
    assert 2.5 * math.log10(fit.rate_vmag0) == pytest.approx(RATE_ZP, abs=0.02)


def test_rate_fit_recovers_the_color_term() -> None:
    """Redder stars reading brighter give the planted color slope."""
    fit = fit_star_rates(_rate_rows(200), reference_color=0.65)
    assert fit is not None
    assert fit.color_slope == pytest.approx(RATE_COLOR, abs=0.03)


def test_rate_fit_reports_a_group_offset() -> None:
    """Gain-12 stars reading 0.2 mag brighter sit 0.2 mag from the gain-29 stars."""
    fit = fit_star_rates(
        _rate_rows(200, gain_offset=0.2), reference_color=0.65, group_keys=['gain']
    )
    assert fit is not None
    offset = fit.groups['gain']['12'][0] - fit.groups['gain']['29'][0]
    assert offset == pytest.approx(0.2, abs=0.03)


def test_rate_fit_reports_a_covariate_slope() -> None:
    """Stars reading 0.3 mag brighter per unit of radius give a residual slope of 0.3."""
    fit = fit_star_rates(
        _rate_rows(200, radius_slope=0.3), reference_color=0.65, covariates=['radius']
    )
    assert fit is not None
    assert fit.slopes['radius'][0] == pytest.approx(0.3, abs=0.04)


def test_rate_fit_scatter_between_frames() -> None:
    """Twenty frames alternately 0.3 mag bright and faint give a frame scatter of 0.3 mag."""
    fit = fit_star_rates(_rate_rows(60, frame_offset=0.3), reference_color=0.65)
    assert fit is not None
    assert fit.frame_scatter_mag == pytest.approx(0.3, abs=0.03)


def test_rate_fit_uncertainty_from_the_frames() -> None:
    """Frames of equal star counts give the frame scatter over the root of the frame count."""
    fit = fit_star_rates(_rate_rows(60, frame_offset=0.3), reference_color=0.65)
    assert fit is not None
    assert fit.frame_scatter_mag is not None
    assert fit.rate_frame_sigma_mag == pytest.approx(fit.frame_scatter_mag / math.sqrt(20))


def test_rate_fit_uncertainty_weights_the_frames_by_their_stars() -> None:
    """Frames of unequal star counts weigh as the stars do: five frames of 6, ten of 3."""
    rows = _rate_rows(60, frame_offset=0.3)
    for row in rows:
        frame = int(row['image_id'][1:])
        if frame % 4 == 2:
            # Frames 2, 6, 10, ... read bright, as frames 0, 4, 8, ... do, and join them.
            row['image_id'] = f'F{frame - 2}'
    fit = fit_star_rates(rows, reference_color=0.65)
    assert fit is not None
    assert fit.n_stars == 60
    assert fit.frame_scatter_mag is not None
    expected = fit.frame_scatter_mag * math.sqrt(5 * 6**2 + 10 * 3**2) / (5 * 6 + 10 * 3)
    assert fit.rate_frame_sigma_mag == pytest.approx(expected)


def test_rate_fit_needs_five_stars() -> None:
    """Four stars give no fit."""
    assert fit_star_rates(_rate_rows(4), reference_color=0.65) is None


def test_rate_fit_refuses_stars_of_one_color() -> None:
    """Stars that all share one color cannot separate the rate from the color term."""
    rows = _rate_rows(20)
    for r in rows:
        r['bv'] = 1.65
    assert fit_star_rates(rows, reference_color=0.65) is None


def test_rate_fit_holds_a_given_color_slope() -> None:
    """Stars of one color, with the slope held at the planted one, give the planted rate."""
    rows = [
        {
            'image_id': f'F{k // 3}',
            'vmag': 10.0 + 0.05 * k,
            'bv': 1.65,
            'rate': 10 ** (0.4 * (RATE_ZP + RATE_COLOR - 0.02 * (-1) ** k - 10.0 - 0.05 * k)),
        }
        for k in range(40)
    ]
    fit = fit_star_rates(rows, reference_color=0.65, color_slope=RATE_COLOR)
    assert fit is not None
    assert 2.5 * math.log10(fit.rate_vmag0) == pytest.approx(RATE_ZP, abs=0.005)


def test_rate_fit_refuses_when_rejection_leaves_one_color() -> None:
    """Two stars of another color, far off in opposite directions, are rejected."""
    rows = _rate_rows(20)
    for k, r in enumerate(rows):
        r['bv'] = 0.5 if k < 18 else 1.2
        if k >= 18:
            r['rate'] *= 10 ** (4.0 if k == 18 else -4.0)
    assert fit_star_rates(rows, reference_color=0.65) is None


def _terms_result() -> FitResult:
    """Return a fit that measured CLEAR and 10K and took RED and 40K from calibration.

    Returns:
        The fit.
    """
    return FitResult(
        camera='TEST',
        filter_offsets={'CLEAR': 0.0, 'RED': 2.5},
        gain_ratio={'10K': 1.0, '40K': 0.2},
        filters_not_measured=['RED'],
        gains_not_measured=['40K'],
    )


def test_detection_limit_leaves_out_unmeasured_terms() -> None:
    """Stars through an unmeasured filter or gain state are left out."""
    result = _terms_result()
    rows = [
        {'filter': 'CLEAR', 'gain': '10K'},
        {'filter': 'RED', 'gain': '10K'},
        {'filter': 'CLEAR', 'gain': '40K'},
    ]
    assert _measured_terms(result, rows) == [{'filter': 'CLEAR', 'gain': '10K'}]
    assert result.n_limit_stars_unmeasured == 2


def test_detection_limit_leaves_out_terms_without_a_value() -> None:
    """A star through a filter without a fitted or calibration value is left out."""
    result = _terms_result()
    rows = [{'filter': 'CLEAR', 'gain': '10K'}, {'filter': 'VIOLET', 'gain': '10K'}]
    assert _measured_terms(result, rows) == [{'filter': 'CLEAR', 'gain': '10K'}]
    assert result.n_limit_stars_unmeasured == 1


def _limit_row(pred_dn: float, detected: bool, k: int) -> dict[str, Any]:
    """Return a detection-limit star row of readout mode ``'FULL'``, five stars per frame.

    Parameters:
        pred_dn: The star's predicted DN.
        detected: Whether it was detected.
        k: The star's number, which sets its frame.

    Returns:
        The row.
    """
    return {'pred_dn': pred_dn, 'detected': detected, 'mode': 'FULL', 'image_id': f'F{k // 5}'}


def _limit_fit(rows: list[dict[str, Any]]) -> FitResult:
    """Fit the detection limit of rows.

    Parameters:
        rows: The rows.

    Returns:
        The fit.
    """
    result = FitResult(camera='TEST')
    _fit_detection_limit(result, rows)
    return result


def test_detection_limit_found_across_the_rise() -> None:
    """Stars from 1 to 10000 DN whose detection rises around 100 DN give the 80% point."""
    rng = np.random.default_rng(130)
    log_dn = rng.uniform(0.0, 4.0, 400)
    detected = rng.uniform(size=400) < 0.5 * (1.0 + scipy.special.erf((log_dn - 2.0) / 0.2))
    pairs = enumerate(zip(log_dn, detected, strict=True))
    result = _limit_fit([_limit_row(10**x, bool(d), k) for k, (x, d) in pairs])
    assert result.min_detectable_dn == pytest.approx(10**2.12, rel=0.2)
    assert result.min_detectable_dn_by_mode['FULL'][0] == pytest.approx(10**2.12, rel=0.2)
    assert result.min_detectable_dn_insufficient == {}


def test_detection_limit_undefined_with_detections_at_one_dn() -> None:
    """Forty-five stars detected at one predicted DN cannot place the rise."""
    result = _limit_fit([_limit_row(100.0, True, k) for k in range(45)])
    assert math.isnan(result.min_detectable_dn)
    assert result.min_detectable_dn_by_mode == {}
    assert result.min_detectable_dn_insufficient == {
        'all': '45 detected and 0 undetected stars',
        'FULL': '45 detected and 0 undetected stars',
    }


def test_detection_limit_undefined_over_a_narrow_dn_range() -> None:
    """Detections and non-detections within 0.1 decade of each other cannot show the rise."""
    rows = [_limit_row(100.0 + k % 25, k % 2 == 0, k) for k in range(60)]
    result = _limit_fit(rows)
    assert math.isnan(result.min_detectable_dn)
    assert result.min_detectable_dn_insufficient['all'].startswith('predicted DN spread')


def test_detection_limit_undefined_without_a_rise() -> None:
    """Half the stars detected at every DN leaves the fitted rise at the edge of the data."""
    rows = [_limit_row(10 ** (k / 50.0), k % 2 == 0, k) for k in range(200)]
    result = _limit_fit(rows)
    assert math.isnan(result.min_detectable_dn)
    assert result.min_detectable_dn_insufficient['all'] == (
        'the fitted rise lies at the edge of the data'
    )


def test_dimmest_visible_reads_the_limit_of_the_frames_mode_and_gain_state() -> None:
    """A frame of a pair with its own limit takes it in place of its mode's."""
    result = FitResult(
        camera='TEST',
        rate_vmag0=1.0e6,
        filter_offsets={'CLEAR': 0.0},
        gain_ratio={'10K': 1.0},
        min_detectable_dn_by_mode={'FULL': [1000.0]},
        min_detectable_dn_by_mode_gain={'FULL': {'10K': [100.0]}},
    )
    assert _dimmest_visible(result, 'CLEAR', '10K', 1.0, 'FULL') == pytest.approx(2.5 * 4.0)


def test_weak_fit_keeps_the_frame_table() -> None:
    """A camera with too few fitting stars still lists its accepted frames, fit columns NaN."""
    records = [
        {
            'frame': {
                'image_id': f'F{k}',
                'filter_name': 'CLEAR',
                'gain_state': '10K',
                'mode': 'FULL',
                'texp': 1.0,
                'extra': {},
            },
            'fix': {'accepted': True, 'n_agree': 3},
            'current_limit': 10.0,
            'deep_limit': 14.0,
            'budget_reached': False,
            'galactic_latitude': 30.0,
            'stars': [],
        }
        for k in range(2)
    ]
    result = fit_camera('TEST', records, reference_filter='CLEAR', reference_gain='10K')
    assert [row['image_id'] for row in result.frames] == ['F0', 'F1']
    assert math.isnan(result.frames[0]['proposed_limit'])


def test_rate_fit_refuses_when_rejection_leaves_under_five_stars() -> None:
    """Three exact stars and two opposite outliers at the reference color leave three stars."""
    rows = _rate_rows(5)
    for k, r in enumerate(rows):
        z = RATE_ZP + RATE_COLOR * (r['bv'] - 0.65)
        r['rate'] = 10 ** (0.4 * (z - r['vmag']))
        if k >= 3:
            r['bv'] = 0.65
            r['rate'] = 10 ** (0.4 * (RATE_ZP + (10.0 if k == 3 else -10.0) - r['vmag']))
    assert fit_star_rates(rows, reference_color=0.65) is None


def test_load_records_refuses_a_frame_measured_without_star_colors(tmp_path: Path) -> None:
    """A frame whose stars lack ``b_minus_v`` is refused with the remedy in the message."""
    path = tmp_path / 'records.jsonl'
    record = {'frame': {'image_id': 'F0'}, 'stars': [{'vmag': 12.0}]}
    path.write_text(json.dumps(record) + '\n')
    with pytest.raises(ValueError, match='frame F0 has stars without b_minus_v') as exc_info:
        load_records(path)
    assert 'run the measurement again' in str(exc_info.value)


def test_load_records_refuses_a_frame_measured_without_the_budget_flag(tmp_path: Path) -> None:
    """A frame without ``budget_reached`` is refused with the remedy in the message."""
    path = tmp_path / 'records.jsonl'
    record = {'frame': {'image_id': 'F0'}, 'stars': [{'vmag': 12.0, 'b_minus_v': 0.6}]}
    path.write_text(json.dumps(record) + '\n')
    with pytest.raises(ValueError, match='frame F0 has no budget_reached') as exc_info:
        load_records(path)
    assert 'run the measurement again' in str(exc_info.value)


def test_load_records_refuses_a_frame_measured_without_its_galactic_latitude(
    tmp_path: Path,
) -> None:
    """A frame without ``galactic_latitude`` is refused with the remedy in the message."""
    path = tmp_path / 'records.jsonl'
    record = {'frame': {'image_id': 'F0'}, 'budget_reached': False, 'stars': []}
    path.write_text(json.dumps(record) + '\n')
    with pytest.raises(ValueError, match='frame F0 has no galactic_latitude') as exc_info:
        load_records(path)
    assert 'run the measurement again' in str(exc_info.value)


def test_summary_writes_undefined_values_as_null() -> None:
    """A camera's undefined quantities are written as JSON null, which a strict reader takes.

    A camera with too few stars keeps NaN in its fitted quantities, here a scalar, an entry of
    a per-mode list, and an entry of a nested table.
    """
    summary = {
        'VG1 NAC': {
            'rate_vmag0': math.nan,
            'min_detectable_dn_by_mode': {'FULL': [64.0, math.inf]},
            'holdout': {'median': np.float64(math.nan)},
        }
    }

    def refuse(token: str) -> None:
        raise ValueError(f'non-standard JSON token {token}')

    assert json.loads(summary_json(summary), parse_constant=refuse) == {
        'VG1 NAC': {
            'rate_vmag0': None,
            'min_detectable_dn_by_mode': {'FULL': [64.0, None]},
            'holdout': {'median': None},
        }
    }
