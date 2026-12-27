"""Unit tests for the Voyager ISS star PSF wing measurement."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from util.star_photometry.star_field import kernel_star_image
from util.star_photometry.voyager_iss_star_psf import (
    CUTS,
    RESEAU_CLEAR_PX,
    TRUNCATION_RAW_PX,
    _frame_reason,
    _main_response,
    adopted_form,
    aperture_factor,
    aperture_ratio,
    kernel_form,
    replaces_current,
    response_star,
    response_summary,
    star_reason,
    stretch_summary,
)

#: A star in the middle of the raw frame, and a reseau mark far from it.
_CENTER = np.array([[400.0, 400.0]])
_FAR_MARK = np.array([[100.0, 100.0]])


def _star(**fields: Any) -> dict[str, Any]:
    """Return a detected, clean star record with fields overridden."""
    star: dict[str, Any] = {'index': 0, 'vmag': 9.0, 'detected': True}
    star.update(fields)
    return star


def _reason(
    star: dict[str, Any],
    *,
    raw_vu: np.ndarray = _CENTER,
    vmag: tuple[float, ...] = (9.0,),
    marks: np.ndarray = _FAR_MARK,
) -> str:
    """Return the first star's reason among the given catalog stars and marks."""
    return star_reason(star, raw_vu, 0, np.array(vmag), marks, CUTS['NAC'])


@pytest.mark.parametrize(
    ('fields', 'reason'),
    [
        ({}, ''),
        ({'blended': True}, 'blended'),
        ({'saturated': True}, 'saturated'),
        ({'detected': False}, 'not_detected'),
    ],
)
def test_star_reasons_from_the_record(fields: dict[str, Any], reason: str) -> None:
    """A record's flags give the star's reason, and a clean star has none."""
    assert _reason(_star(**fields)) == reason


def test_a_star_off_the_tiepoints_is_left_out() -> None:
    """A star not carried to the raw frame by the tiepoints has the reason off_tiepoints."""
    assert _reason(_star(), raw_vu=np.array([[np.nan, np.nan]])) == 'off_tiepoints'


def test_a_star_near_the_edge_is_left_out() -> None:
    """A star whose cutout leaves the raw frame reads near_edge."""
    assert _reason(_star(), raw_vu=np.array([[400.0, 20.0]])) == 'near_edge'


def test_a_star_near_a_reseau_mark_is_left_out() -> None:
    """A mark inside the reference radius plus the mask radius leaves the star out."""
    marks = np.array([[400.0, 400.0 + RESEAU_CLEAR_PX - 0.5]])
    assert _reason(_star(), marks=marks) == 'near_reseau'


def test_a_bright_inner_neighbor_leaves_a_star_out() -> None:
    """A neighbor within 24 px less than 3 magnitudes fainter reads neighbor."""
    raw_vu = np.array([[400.0, 400.0], [400.0, 420.0]])
    assert _reason(_star(), raw_vu=raw_vu, vmag=(9.0, 11.0)) == 'neighbor'


def test_a_bright_outer_neighbor_leaves_a_star_out() -> None:
    """A neighbor in the sky annulus less than 1 magnitude fainter reads outer_neighbor."""
    raw_vu = np.array([[400.0, 400.0], [400.0, 440.0]])
    assert _reason(_star(), raw_vu=raw_vu, vmag=(9.0, 9.5)) == 'outer_neighbor'


def test_a_faint_neighbor_is_ignored() -> None:
    """A neighbor more than 3 magnitudes fainter leaves the star in."""
    raw_vu = np.array([[400.0, 400.0], [400.0, 420.0]])
    assert _reason(_star(), raw_vu=raw_vu, vmag=(9.0, 12.5)) == ''


def test_a_kernel_without_a_wing_loses_no_light_outside_the_aperture() -> None:
    """A narrow Gaussian keeps all its light in the 6 px aperture."""
    kernel = {'sigma_v': 0.6, 'sigma_u': 0.6, 'w': 0.0, 'r0': 2.0, 'n': 3.0}
    factor = aperture_factor(kernel, truncation_px=TRUNCATION_RAW_PX, draws=10)
    assert factor == pytest.approx(1.0, abs=1e-6)


def test_a_wide_wing_loses_light_outside_the_aperture() -> None:
    """A wing reaching past the aperture raises the factor above one."""
    kernel = {'sigma_v': 0.6, 'sigma_u': 0.6, 'w': 0.5, 'r0': 4.0, 'n': 3.0}
    factor = aperture_factor(kernel, truncation_px=TRUNCATION_RAW_PX, draws=10)
    assert factor > 1.1


def test_a_compact_star_holds_its_light_within_3_px() -> None:
    """A narrow star's 6 px sum equals its 3 px sum."""
    size = 41
    image = 1000.0 * kernel_star_image(
        {'sigma_v': 0.5, 'sigma_u': 0.5, 'w': 0.0, 'r0': 2.0, 'n': 3.0},
        size,
        20.2,
        19.9,
        truncation_px=TRUNCATION_RAW_PX,
    )
    ratio = aperture_ratio(image + 50.0, np.ones(image.shape, dtype=bool), 20.2, 19.9)
    assert ratio == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize(
    ('power_law_chi2', 'form'),
    [(7.5, 'moffat'), (7.9, 'moffat'), (7.0, 'power_law')],
)
def test_the_power_law_must_buy_more_than_two_in_chi_square(
    power_law_chi2: float, form: str
) -> None:
    """The power law's extra parameter is charged two in chi-square."""
    assert adopted_form({'moffat': 9.5, 'power_law': power_law_chi2}) == form


@pytest.mark.parametrize(
    ('replaced', 'form'),
    [(True, 'power_law'), (False, 'moffat')],
)
def test_the_adopted_form_is_that_of_the_adopted_kernel(replaced: bool, form: str) -> None:
    """A power law that wins on AIC but does not replace the earlier kernel adopts a Moffat."""
    assert kernel_form('power_law', replaced=replaced) == form


@pytest.mark.parametrize(
    ('fitted', 'reduced', 'replaces'),
    [(10.0, 0.5, True), (11.0, 0.5, False), (10.0, 2.0, False)],
)
def test_a_fit_replaces_the_current_kernel_past_the_95_percent_point(
    fitted: float, reduced: float, replaces: bool
) -> None:
    """A Moffat fit must lower the chi-square by more than 9.49, scaled by a misfit."""
    assert replaces_current(20.0, fitted, form='moffat', reduced=reduced) is replaces


def test_a_uniform_stretch_gives_its_square_as_the_area_factor() -> None:
    """Frames stretched 1.2 everywhere give an area factor of 1.44."""
    grid = np.full((3, 100, 100), 1.2)
    grid[:, 0, 0] = np.nan
    summary = stretch_summary(grid, step_px=10.0)
    assert summary['area_factor'] == pytest.approx(1.44)


def _record(**fields: Any) -> dict[str, Any]:
    """Return a fixed Voyager 2 NAC CLEAR record of a short exposure, with fields overridden."""
    record: dict[str, Any] = {
        'spacecraft': 2,
        'frame': {'camera': 'NAC', 'filter_name': 'CLEAR', 'texp': 1.0},
        'fix': {'accepted': True},
        'budget_reached': False,
    }
    record.update(fields)
    return record


def test_a_fixed_record_of_the_camera_is_used() -> None:
    """A record that has no exclusion has an empty reason."""
    assert _frame_reason(_record(), 'NAC', 'CLEAR', CUTS['NAC']) == ''


def test_a_budget_limited_record_is_excluded() -> None:
    """A catalog search that stopped at its budget can miss neighbors, so its frame is left out."""
    reason = _frame_reason(_record(budget_reached=True), 'NAC', 'CLEAR', CUTS['NAC'])
    assert reason == 'budget_reached'


def _raw_star(peak: float, sky: float = 40.0) -> np.ndarray:
    """A raw frame with a flat sky and one star of the given peak at (200, 200)."""
    frame = np.full((400, 400), sky)
    frame[200, 200] += peak
    frame[200, 199] += 0.25 * peak
    return frame


def test_response_star_reads_the_peak_above_the_sky() -> None:
    """The peak is the brightest pixel within 2.5 px, less the annulus median."""
    star = response_star(_raw_star(100.0), 200.0, 200.0)
    assert star is not None
    assert star['peak_dn'] == pytest.approx(100.0)


def test_response_star_sums_the_light_in_the_apertures() -> None:
    """Both apertures hold the star's whole light, the peak and its neighbor."""
    star = response_star(_raw_star(100.0), 200.0, 200.0)
    assert star is not None
    assert star['ap6_dn'] == pytest.approx(125.0)


def test_response_star_reads_the_sky_from_the_annulus() -> None:
    """The sky is the median of the surrounding annulus."""
    star = response_star(_raw_star(100.0, sky=33.0), 200.0, 200.0)
    assert star is not None
    assert star['sky_dn'] == 33.0


def test_response_star_near_the_edge_is_none() -> None:
    """A star whose cutout reaches past the frame is not measured."""
    assert response_star(_raw_star(100.0), 5.0, 200.0) is None


def test_response_star_with_a_zero_pixel_in_the_aperture_is_none() -> None:
    """A lost pixel inside the large aperture voids the star."""
    frame = _raw_star(100.0)
    frame[203, 200] = 0.0
    assert response_star(frame, 200.0, 200.0) is None


def test_response_star_leaves_lost_rows_out_of_the_sky_median() -> None:
    """Zero rows in the annulus are missing data, so the sky is the median of the rest."""
    frame = _raw_star(100.0)
    for offset in (*range(-13, -6), *range(7, 14)):
        frame[200 + offset, :] = 0.0
    star = response_star(frame, 200.0, 200.0)
    assert star is not None
    assert star['sky_dn'] == 40.0
    assert star['peak_dn'] == pytest.approx(100.0)


def test_response_star_with_an_annulus_of_zeros_is_none() -> None:
    """A sky annulus of missing pixels only cannot give a sky level, so the star is not measured."""
    frame = _raw_star(100.0)
    rows, cols = np.indices(frame.shape)
    radius = np.hypot(rows - 200.0, cols - 200.0)
    frame[(radius >= 8.0) & (radius < 13.0)] = 0.0
    assert response_star(frame, 200.0, 200.0) is None


def _response_rows(compress: float) -> list[dict[str, float]]:
    """Stars of V 4 to 9 whose peak is linear below 50 DN and times ``compress`` above it."""
    rows = []
    for index, vmag in enumerate(np.linspace(4.0, 9.0, 60)):
        texp = 1.0 + 0.01 * index
        linear = 3000.0 * texp * 10.0 ** (-0.4 * vmag)
        peak = linear if linear < 50.0 else compress * linear
        rows.append(
            {
                'vmag': float(vmag),
                'texp': texp,
                'peak_dn': peak,
                'ap3_dn': 4.0 * linear,
                'ap6_dn': 5.0 * linear,
            }
        )
    return rows


def test_response_summary_of_a_linear_camera_is_unity() -> None:
    """Stars that follow their linear prediction have an observed over predicted peak of 1."""
    summary = response_summary(_response_rows(1.0))
    top = [b for b in summary['bins'] if b['stars']][-1]
    assert top['peak_dn_over_predicted'] == pytest.approx(1.0)


def test_response_summary_finds_a_compressed_peak() -> None:
    """Peaks held to 0.4 of their prediction above the linear range read 0.4."""
    summary = response_summary(_response_rows(0.4))
    top = [b for b in summary['bins'] if b['stars']][-1]
    assert top['peak_dn_over_predicted'] == pytest.approx(0.4, abs=0.02)


def test_response_summary_keeps_the_aperture_light_of_a_flux_conserving_star() -> None:
    """A peak compressed with its aperture light kept reads 1 on the aperture sums."""
    summary = response_summary(_response_rows(0.4))
    top = [b for b in summary['bins'] if b['stars']][-1]
    assert top['ap6_dn_over_predicted'] == pytest.approx(1.0, abs=0.02)


def test_response_refuses_the_fit_of_another_camera(tmp_path: Path) -> None:
    """A fit directory of the WAC is not measured as NAC."""
    (tmp_path / 'summary.json').write_text(json.dumps({'camera': 'WAC', 'filter': 'CLEAR'}))
    args = argparse.Namespace(out_dir=tmp_path, camera='NAC', filter='CLEAR')
    with pytest.raises(SystemExit, match='fit of WAC CLEAR, not NAC CLEAR'):
        _main_response(args)
