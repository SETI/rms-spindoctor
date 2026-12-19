"""Unit tests for the Cassini ISS star zero-point measurement."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from util.star_photometry import cassini_iss_star_zero_points
from util.star_photometry.cassini_iss_star_zero_points import (
    StarRows,
    _eligible,
    _saturation_dn,
    calibration_terms,
    cassini_frames,
    fit_reference_sun_distance,
    main,
    star_rows,
)

# The calibrated label's terms every synthetic frame carries.
GAIN, OFFSET_S, TEXP = 30.27, 0.00275, 1.0

# The NAC's shutter offset at samples 200 and 1023 of a full frame: the coiss_nac cubic,
# 2.890e-3 - 4.546e-4 x + 3.787e-6 x**2 + 1.210e-4 x**3 s at x = sample / 1023.
SAMPLE_200_S = (
    2.890e-3 - 4.546e-4 * (200 / 1023) + 3.787e-6 * (200 / 1023) ** 2 + 1.210e-4 * (200 / 1023) ** 3
)
SAMPLE_1023_S = 2.890e-3 - 4.546e-4 + 3.787e-6 + 1.210e-4

LABEL = """
  GAIN_CORRECTION = '30.27 e-/DN'
  EXPOSURE_CORRECTION_FLAG = 1
  SHUTTER_OFFSET_FILE_NAME = 'nacfm_so_p5.img'
  EXPOSURE_OFFSET = '2.75 ms'
"""


def _star(**changes: Any) -> dict[str, Any]:
    """Return a clean V 12 star of 1000 raw DN within r and 1100 within 2r, at SNR 110.

    Parameters:
        **changes: Fields to replace.

    Returns:
        The star's record.
    """
    star = {
        'catalog': 'ucac4',
        'vmag': 12.0,
        'johnson_v': 12.0,
        'bmag': 12.65,
        'b_minus_v': 0.65,
        'v': 100.0,
        'u': 200.0,
        'conflict': '',
        'blended': False,
        'smeared': False,
        'smear_px': 0.1,
        'no_data': False,
        'raw_r': 1000.0,
        'raw_2r': 1100.0,
        'raw_3r': 1120.0,
        'raw_sky': 20.0,
        'raw_sky_sigma': 1.0,
        'raw_npix': 50,
        'raw_max': 300.0,
        'flux_big': 1100.0,
        'flux_big_sigma': 10.0,
        'cal_r': 1.0e-3,
        'cal_2r': 1.1e-3,
        'cal_3r': 1.12e-3,
    }
    star.update(changes)
    return star


def _record(
    stars: list[dict[str, Any]],
    *,
    conversion: str = '12BIT',
    texp: float = TEXP,
    spread_px: float = 0.2,
    binning: int = 1,
    budget_reached: bool = False,
    galactic_latitude: float = -30.0,
) -> dict[str, Any]:
    """Return a NAC clear-filter record whose pointing fix was accepted.

    Parameters:
        stars: The frame's stars.
        conversion: The frame's ``DATA_CONVERSION_TYPE``.
        texp: The exposure (seconds).
        spread_px: The RMS of the pointing fix's agreeing stars (frame pixels).
        binning: The summation factor.
        budget_reached: Whether the frame's catalog query reached its star budget.
        galactic_latitude: The galactic latitude of the frame's center (degrees).

    Returns:
        The record.
    """
    return {
        'frame': {
            'image_id': 'N1',
            'camera': 'NAC',
            'filter_name': 'CL1+CL2',
            'gain_state': '29',
            'mode': {1: 'FULL', 2: 'SUM2'}[binning],
            'texp': texp,
            'extra': {
                'source': 'sample',
                'image_time': '2008-001T00:00:00',
                'conversion': conversion,
            },
        },
        'fix': {'accepted': True, 'n_agree': 10, 'spread_px': spread_px},
        'shape': [1024 // binning, 1024 // binning],
        'binning': binning,
        'gain_e_per_dn': GAIN,
        'exposure_offset_s': OFFSET_S,
        'sun_distance_au': 9.5,
        'budget_reached': budget_reached,
        'galactic_latitude': galactic_latitude,
        'stars': stars,
    }


def _rows(record: dict[str, Any]) -> StarRows:
    """Return the NAC clear-filter fitting stars of one record at a rate of 2.3e8 e-/s.

    Parameters:
        record: The frame's record.

    Returns:
        The selection.
    """
    return star_rows([record], 'NAC', rate=2.3e8, filters=frozenset(['CL1+CL2']))


def test_a_non_clear_filter_is_refused_for_the_zero_point() -> None:
    """The zero point is fitted on clear-filter frames only."""
    with pytest.raises(ValueError, match=r'frames only; got filter\(s\) CL1\+IR3'):
        star_rows([], 'NAC', rate=2.3e8, filters=frozenset(['CL1+CL2', 'CL1+IR3']))


def test_calibration_terms_read_the_gain_and_the_shutter_offset() -> None:
    """The label's GAIN_CORRECTION and EXPOSURE_OFFSET give e-/DN and seconds."""
    assert calibration_terms(LABEL) == pytest.approx((GAIN, OFFSET_S))


def test_calibration_terms_refuse_a_label_without_them() -> None:
    """A label stating neither term is refused."""
    with pytest.raises(ValueError, match='states no GAIN_CORRECTION or EXPOSURE_OFFSET'):
        calibration_terms("UNITS = 'I/F'")


def test_saturation_at_95_e_per_dn_is_the_full_well() -> None:
    """At 93.1 e-/DN the 150,000 e- full well fills before the ADC."""
    assert _saturation_dn('NAC', 93.1, 1, 80.0) == pytest.approx(150000.0 / 93.1)


def test_saturation_at_gain_state_3_is_the_adc() -> None:
    """At 12 e-/DN the ADC's 4095 DN, less the sky, comes first."""
    assert _saturation_dn('NAC', 12.0, 1, 20.0) == pytest.approx(4075.0)


def test_rate_is_the_corrected_light_over_the_effective_exposure() -> None:
    """A star's rate is its DN within r times the aperture correction and the gain, per second."""
    selected = _rows(_record([_star(), _star(u=400.0)]))
    assert selected.aperture_correction['FULL'] == pytest.approx(1.1)
    assert selected.rows[0]['rate'] == pytest.approx(1000.0 * 1.1 * GAIN / (TEXP - SAMPLE_200_S))


def test_a_star_takes_the_shutter_offset_of_its_sample() -> None:
    """A star at sample 1023 of a 50 ms frame divides by the exposure less 2.56 ms."""
    quiet = {'raw_sky_sigma': 0.01}
    selected = _rows(_record([_star(u=1023.0, **quiet), _star(u=400.0, **quiet)], texp=0.05))
    assert selected.rows[0]['rate'] == pytest.approx(1000.0 * 1.1 * GAIN / (0.05 - SAMPLE_1023_S))


def test_a_frame_whose_catalog_query_reached_its_budget_is_not_fitted() -> None:
    """The stars of a frame flagged budget_reached are counted and left out."""
    selected = _rows(_record([_star(), _star(u=400.0)], budget_reached=True))
    assert selected.excluded['frame_budget_reached'] == 2


def test_a_frame_near_the_galactic_plane_is_not_fitted() -> None:
    """The stars of a frame centered 4.9 degrees south of the galactic plane are left out."""
    selected = _rows(_record([_star(), _star(u=400.0)], galactic_latitude=-4.9))
    assert selected.excluded['frame_near_galactic_plane'] == 2


def test_aperture_correction_leaves_out_a_star_under_snr_100() -> None:
    """A star whose recorded flux within 2r is at SNR 75 does not set the correction."""
    faint = _star(u=400.0, raw_2r=1500.0, flux_big=1500.0, flux_big_sigma=20.0)
    selected = _rows(_record([_star(), faint]))
    assert selected.aperture_correction['FULL'] == pytest.approx(1.1)


def test_a_table_frame_is_not_fitted() -> None:
    """The stars of a frame sent through the downlink table are counted and left out."""
    selected = _rows(_record([_star(), _star(u=400.0)], conversion='TABLE'))
    assert selected.excluded['frame_not_12_bit'] == 2


def test_a_smeared_star_is_not_fitted() -> None:
    """A star predicted to move more than a pixel is counted as smeared and left out."""
    selected = _rows(_record([_star(), _star(u=400.0, smeared=True, smear_px=3.0)]))
    assert selected.excluded['smeared'] == 1
    assert len(selected.rows) == 1


def test_an_elongated_frame_is_not_fitted() -> None:
    """A frame whose stars' PSF fits are twice as long as wide is counted as elongated."""
    psf = {'sigma_major': 2.0, 'sigma_minor': 1.0}
    stars = [_star(u=200.0 + 100.0 * k, psf=psf) for k in range(3)]
    selected = _rows(_record(stars))
    assert selected.excluded['frame_elongated'] == 3


def test_a_star_predicted_too_faint_is_not_fitted() -> None:
    """A V 14 star in a 1 s frame, predicted under SNR 10 at the provisional rate, is left out."""
    selected = _rows(_record([_star(), _star(u=400.0, johnson_v=14.0, bmag=14.65)]))
    assert selected.excluded['predicted_snr_low'] == 1
    assert len(selected.rows) == 1


def test_saturation_of_a_summed_pixel_holds_four_wells() -> None:
    """A 2x2-summed pixel holds four full wells, so at 30.27 e-/DN the ADC comes first."""
    assert _saturation_dn('NAC', GAIN, 2, 20.0) == pytest.approx(4075.0)


def test_a_summed_frame_calibrated_rate_counts_four_native_pixels() -> None:
    """A 2x2-summed star of the same I/F sum reads four times the calibrated rate."""
    full = _rows(_record([_star(), _star(u=400.0)]))
    summed = _rows(_record([_star(), _star(u=400.0)], binning=2))
    assert summed.rows[0]['rate_cal'] / full.rows[0]['rate_cal'] == pytest.approx(4.0)


def test_a_star_predicted_near_saturation_is_not_fitted() -> None:
    """A V 10 star in a 20 s frame, predicted past 60% of saturation, is left out."""
    selected = _rows(_record([_star(), _star(u=400.0, johnson_v=10.0, bmag=10.65)], texp=20.0))
    assert selected.excluded['predicted_near_saturation'] == 1


def test_a_star_measured_saturated_is_not_fitted() -> None:
    """A star whose peak above the sky reaches 95% of its saturation level is left out."""
    peak = 20.0 + 0.95 * (4095.0 - 20.0)
    selected = _rows(_record([_star(), _star(u=400.0), _star(u=600.0, raw_max=peak)]))
    assert selected.excluded['measured_saturated'] == 1


def test_a_loose_pointing_fix_is_not_fitted() -> None:
    """The stars of a frame whose fix's agreeing stars spread 0.8 px are left out."""
    selected = _rows(_record([_star(), _star(u=400.0)], spread_px=0.8))
    assert selected.excluded['frame_fix_loose'] == 2


def test_a_mode_without_an_aperture_correction_is_not_fitted() -> None:
    """The stars of a summed frame with no star at SNR 100 within 2r are left out."""
    faint = {'flux_big_sigma': 20.0}
    record = _record([_star(**faint), _star(u=400.0, **faint)], binning=2)
    selected = _rows(record)
    assert selected.excluded['mode_without_aperture_correction'] == 2


def test_a_mode_without_an_aperture_correction_is_written_as_null(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The fit summary writes an undefined aperture correction as null, as strict JSON."""
    faint = {'flux_big_sigma': 20.0}
    records = tmp_path / 'records.jsonl'
    records.write_text(json.dumps(_record([_star(**faint), _star(u=400.0, **faint)])) + '\n')
    monkeypatch.setattr(sys, 'argv', ['prog', 'fit', str(records)])
    main()

    def refuse(token: str) -> None:
        raise ValueError(f'non-standard JSON token {token}')

    summary = json.loads(capsys.readouterr().out, parse_constant=refuse)
    assert summary['NAC']['aperture_correction'] == {'FULL': None}


def _index_row(image_time: str) -> dict[str, Any]:
    """Return an index row of a sampleable 1 s clear-filter sky frame.

    Parameters:
        image_time: The row's ``IMAGE_TIME``.

    Returns:
        The row.
    """
    return {
        'TARGET_NAME': 'SKY',
        'DATA_CONVERSION_TYPE': '12BIT',
        'SHUTTER_STATE_ID': 'ENABLED',
        'CALIBRATION_LAMP_STATE_FLAG': 'OFF',
        'FILTER_NAME': 'CL1+CL2',
        'IMAGE_TIME': image_time,
        'EXPOSURE_DURATION': 1000.0,
    }


def test_a_frame_on_the_last_spice_day_is_sampled() -> None:
    """A frame taken on 2017 September 15 (day 258) lies inside the SPICE window."""
    assert _eligible(_index_row('2017-258T10:00:00.000'), frozenset(['CL1+CL2']))


def test_a_frame_a_day_after_the_spice_window_is_not_sampled() -> None:
    """A frame taken on 2017 September 16 (day 259) lies outside the SPICE window."""
    assert not _eligible(_index_row('2017-259T10:00:00.000'), frozenset(['CL1+CL2']))


def test_a_remote_holdings_root_given_as_a_string_is_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A holdings URL given as a string opens the index and names the products under it."""
    root = 'https://example.org/holdings'
    spec = 'data/1454725799_1455008789/N1454725799_1'
    row = {
        **_index_row('2008-001T00:00:00.000'),
        'FILTER_NAME': ('CL1', 'CL2'),
        'VOLUME_ID': 'COISS_2001',
        'FILE_SPECIFICATION_NAME': f'{spec}.LBL',
        'FILE_NAME': 'N1454725799_1.LBL',
        'INSTRUMENT_ID': 'ISSNA',
        'GAIN_MODE_ID': '29 ELECTRONS PER DN',
        'INSTRUMENT_MODE_ID': 'FULL',
        'OBSERVATION_ID': 'ISS_000RI_SATSRCHAP001_PRIME',
    }
    opened: list[str] = []

    def index_table(label: Any, **kwargs: Any) -> SimpleNamespace:
        opened.append(str(label))
        return SimpleNamespace(dicts_by_row=lambda: [row])

    monkeypatch.setattr(cassini_iss_star_zero_points, 'PdsTable', index_table)
    (frame,) = cassini_frames(root, filters=frozenset(['CL1+CL2']), per_group=1)
    assert opened == [f'{root}/metadata/COISS_2xxx/COISS_2999/COISS_2999_index.lbl']
    assert frame.path == f'{root}/calibrated/COISS_2xxx/COISS_2001/{spec}_CALIB.IMG'
    assert frame.extra['raw_path'] == f'{root}/volumes/COISS_2xxx/COISS_2001/{spec}.IMG'


def _distance_rows(
    distances: list[float], reference_au: float, per_frame: int = 1
) -> list[dict[str, Any]]:
    """Fitting rows whose calibrated rate is the raw rate times (d / reference) squared."""
    return [
        {
            'image_id': f'N{i // per_frame}',
            'rate': 100.0,
            'rate_cal': 100.0 * (d / reference_au) ** 2,
            'sun_distance_au': d,
        }
        for i, d in enumerate(distances)
    ]


def test_the_reference_distance_is_the_one_that_relates_the_two_rates() -> None:
    """Rows built at a reference distance fit back to it."""
    fit = fit_reference_sun_distance(_distance_rows([8.6 + 0.05 * i for i in range(40)], 9.1))
    assert fit is not None
    assert fit.reference_sun_distance_au == pytest.approx(9.1)


def test_the_reference_distance_shrugs_off_a_discrepant_star() -> None:
    """One star whose rates disagree moves the median by far less than the star's offset."""
    rows = _distance_rows([9.0] * 40, 9.1)
    rows.append({'image_id': 'N99', 'rate': 100.0, 'rate_cal': 5000.0, 'sun_distance_au': 9.0})
    fit = fit_reference_sun_distance(rows)
    assert fit is not None
    assert fit.reference_sun_distance_au == pytest.approx(9.1, rel=0.001)


def test_the_reference_distance_needs_enough_stars() -> None:
    """Too few stars give no fit."""
    assert fit_reference_sun_distance(_distance_rows([9.0] * 5, 9.1)) is None


def test_the_reference_distance_error_counts_frames_not_stars() -> None:
    """Stars that share their frame's offset give the error of the frames, not of the stars."""
    rows = []
    for frame in range(10):
        rows += _distance_rows([9.0] * 10, 9.0 + 0.1 * frame)
    for index, row in enumerate(rows):
        row['image_id'] = f'N{index // 10}'
    singles = [{**row, 'image_id': f'S{index}'} for index, row in enumerate(rows)]
    by_frame = fit_reference_sun_distance(rows)
    by_star = fit_reference_sun_distance(singles)
    assert by_frame is not None
    assert by_star is not None
    assert by_frame.n_frames == 10
    assert by_frame.standard_error_au is not None
    assert by_star.standard_error_au is not None
    assert by_frame.standard_error_au > 2.0 * by_star.standard_error_au


def test_the_reference_distance_error_needs_more_than_one_frame() -> None:
    """Stars of a single frame give the distance, and no standard error."""
    fit = fit_reference_sun_distance(_distance_rows([8.6 + 0.05 * i for i in range(40)], 9.1, 40))
    assert fit is not None
    assert fit.n_frames == 1
    assert fit.standard_error_au is None
