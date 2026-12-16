"""Unit tests for the Cassini ISS star PSF wing measurement."""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from util.star_photometry.cassini_iss_star_psf import (
    CUTS,
    MIN_BOOTSTRAP,
    OUTER_ISOLATION_PX,
    _finite_or_none,
    _frame_cutouts,
    _main_fit,
    _star_reason,
    edge_margin_px,
    fit_kernel_to_stack,
    has_missing_pixel,
    registration_widening,
    select_stars,
    stack_profiles,
)
from util.star_photometry.star_wing import HALF_PX, StarProfile, star_profile
from util.star_photometry.tests.test_star_wing import GAIN, KERNEL, TRUNCATION_PX, _cutout

#: The cuts that the selection tests exercise.
NAC = CUTS['NAC']
NAC_EDGE_MARGIN_PX = edge_margin_px('NAC')


def _star(v: float, u: float, **fields: Any) -> dict[str, Any]:
    """Return a clean star record, bright and isolated, with fields overridden."""
    star: dict[str, Any] = {
        'index': 0,
        'vmag': 9.0,
        'v': v,
        'u': u,
        'blended': False,
        'conflict': '',
        'smeared': False,
        'no_data': False,
        '_saturated': False,
        'raw_r': 1.0,
        'cal_r': 1.0,
        '_snr2r': 500.0,
        'smear_px': 0.1,
        'raw_max': 1000.0,
        'raw_sky': 100.0,
        '_saturation_dn': 4095.0,
    }
    star.update(fields)
    return star


def _profile(dv: float, du: float) -> StarProfile:
    """Measure a noise-free star at 500 + (dv, du)."""
    star = _star(500.0 + dv, 500.0 + du)
    cutout = _cutout(dv + HALF_PX, du + HALF_PX)
    profile = star_profile(
        cutout, star, image_id='N1', gain_e_per_dn=GAIN, kernel=KERNEL, truncation_px=TRUNCATION_PX
    )
    assert profile is not None
    return profile


@pytest.mark.parametrize(
    ('fields', 'reason'),
    [
        ({'_snr2r': 50.0}, 'low_snr'),
        ({'smear_px': 0.6}, 'smear_over_limit'),
        ({'raw_max': 3000.0}, 'near_saturation'),
        ({'v': NAC_EDGE_MARGIN_PX - 1.0}, 'near_edge'),
        ({'blended': True}, 'blended'),
    ],
)
def test_star_reasons(fields: dict[str, Any], reason: str) -> None:
    """Each cut leaves a star out with its own reason."""
    star = _star(500.0, 500.0)
    star.update(fields)
    assert _star_reason(star, [star], 1024, 'NAC', NAC) == reason


def test_a_bright_neighbor_leaves_a_star_out() -> None:
    """A neighbor within the isolation radius and under the magnitude margin counts."""
    star = _star(500.0, 500.0)
    other = _star(
        500.0, 500.0 + NAC.isolation_px - 1.0, index=1, vmag=9.0 + NAC.isolation_dmag - 0.1
    )
    assert _star_reason(star, [star, other], 1024, 'NAC', NAC) == 'neighbor'


def test_a_faint_neighbor_is_ignored() -> None:
    """A neighbor fainter than the magnitude margin leaves the star in."""
    star = _star(500.0, 500.0)
    other = _star(500.0, 500.0 + NAC.isolation_px - 1.0, index=1, vmag=9.0 + NAC.isolation_dmag)
    assert _star_reason(star, [star, other], 1024, 'NAC', NAC) == ''


def test_a_bright_outer_neighbor_leaves_a_star_out() -> None:
    """A neighbor inside the sky annulus, under the outer magnitude margin, counts."""
    star = _star(500.0, 500.0)
    distance = OUTER_ISOLATION_PX - 1.0
    other = _star(500.0, 500.0 + distance, index=1, vmag=9.0 + NAC.outer_isolation_dmag - 0.1)
    assert _star_reason(star, [star, other], 1024, 'NAC', NAC) == 'outer_neighbor'


def test_a_faint_outer_neighbor_is_ignored() -> None:
    """A neighbor inside the sky annulus at the outer magnitude margin leaves the star in."""
    star = _star(500.0, 500.0)
    distance = OUTER_ISOLATION_PX - 1.0
    other = _star(500.0, 500.0 + distance, index=1, vmag=9.0 + NAC.outer_isolation_dmag)
    assert _star_reason(star, [star, other], 1024, 'NAC', NAC) == ''


@pytest.mark.parametrize(
    ('camera', 'fields', 'reason'),
    [
        ('NAC', {'_snr2r': 150.0}, ''),
        ('WAC', {'_snr2r': 150.0}, 'low_snr'),
        ('NAC', {'raw_max': 2762.0}, 'near_saturation'),
        ('WAC', {'raw_max': 2762.0}, ''),
    ],
)
def test_the_cuts_follow_the_camera(camera: str, fields: dict[str, Any], reason: str) -> None:
    """A signal-to-noise ratio or peak between the cameras' limits is judged per camera."""
    star = _star(500.0, 500.0)
    star.update(fields)
    assert _star_reason(star, [star], 1024, camera, CUTS[camera]) == reason


@pytest.mark.parametrize(
    ('camera', 'distance', 'dmag', 'reason'),
    [
        ('NAC', 23.0, 5.0, 'neighbor'),
        ('WAC', 23.0, 5.0, ''),
        ('NAC', 40.0, 2.0, ''),
        ('WAC', 40.0, 2.0, 'outer_neighbor'),
    ],
)
def test_the_isolation_margins_follow_the_camera(
    camera: str, distance: float, dmag: float, reason: str
) -> None:
    """A neighbor between the cameras' magnitude margins is judged per camera."""
    star = _star(500.0, 500.0)
    other = _star(500.0, 500.0 + distance, index=1, vmag=9.0 + dmag)
    assert _star_reason(star, [star, other], 1024, camera, CUTS[camera]) == reason


def test_a_frame_of_the_other_camera_is_left_out() -> None:
    """A narrow angle frame in a wide angle measurement is left out, with its reason."""
    record = {
        'frame': {
            'image_id': 'N1',
            'gain_state': '29',
            'texp': 1.0,
            'camera': 'NAC',
            'mode': 'FULL',
            'filter_name': 'CL1+CL2',
        }
    }
    chosen, frame_rows, _ = select_stars([record], 'WAC')
    assert chosen == []
    assert frame_rows[0]['reason'] == 'frame_not_camera_full_filter'


def test_a_frame_through_another_filter_is_left_out() -> None:
    """A clear-filter frame in a CL1+GRN measurement is left out, with its reason."""
    record = {
        'frame': {
            'image_id': 'N1',
            'gain_state': '29',
            'texp': 1.0,
            'camera': 'WAC',
            'mode': 'FULL',
            'filter_name': 'CL1+CL2',
        }
    }
    _, frame_rows, _ = select_stars([record], 'WAC', filter_name='CL1+GRN')
    assert frame_rows[0]['reason'] == 'frame_not_camera_full_filter'


def _raw_star(index: int, u: float, flux_sigma: float, **fields: Any) -> dict[str, Any]:
    """Return a measured star record far from the others."""
    star = _star(500.0, u, index=index, flux_big=5000.0, flux_big_sigma=flux_sigma, psf=None)
    for key in ('_snr2r', '_saturated', '_saturation_dn'):
        del star[key]
    star.update(fields)
    return star


def _wac_record(filter_name: str, stars: list[dict[str, Any]]) -> dict[str, Any]:
    """Return a full-frame wide angle record through ``filter_name`` with an accepted fix."""
    return {
        'frame': {
            'image_id': 'W1',
            'gain_state': '29',
            'texp': 1.0,
            'camera': 'WAC',
            'mode': 'FULL',
            'filter_name': filter_name,
            'extra': {'conversion': '12BIT'},
        },
        'binning': 1,
        'gain_e_per_dn': 29.0,
        'shape': [1024, 1024],
        'budget_reached': False,
        'galactic_latitude': 30.0,
        'fix': {'accepted': True, 'n_agree': 10, 'spread_px': 0.1},
        'stars': stars,
    }


def test_a_frame_through_the_requested_filter_is_measured() -> None:
    """A CL1+GRN frame in a CL1+GRN measurement keeps its star, and the frame counts it."""
    record = _wac_record('CL1+GRN', [_raw_star(0, 300.0, 10.0)])
    chosen, frame_rows, star_rows = select_stars([record], 'WAC', filter_name='CL1+GRN')
    assert [star['index'] for _, star in chosen] == [0]
    assert frame_rows[0]['n_used'] == 1
    assert [row['index'] for row in star_rows] == [0]


def test_a_cuts_override_replaces_the_cameras_entry_for_one_call() -> None:
    """A signal-to-noise floor passed to the selection leaves the camera's entry as it was."""
    star = _star(500.0, 500.0, _snr2r=150.0)
    lowered = dataclasses.replace(CUTS['WAC'], min_snr=100.0)
    assert _star_reason(star, [star], 1024, 'WAC', lowered) == ''
    assert _star_reason(star, [star], 1024, 'WAC', CUTS['WAC']) == 'low_snr'
    assert CUTS['WAC'].min_snr == 200.0


def test_the_star_table_lists_used_and_clean_stars_only() -> None:
    """A used star and a clean faint one get rows, and a bright blended star does not."""
    record = _wac_record(
        'CL1+CL2',
        [
            _raw_star(0, 300.0, 10.0),
            _raw_star(1, 500.0, 10.0, blended=True),
            _raw_star(2, 700.0, 100.0),
        ],
    )
    _, _, star_rows = select_stars([record], 'WAC')
    assert [row['index'] for row in star_rows] == [0, 2]


def test_a_cutout_with_unread_rows_has_a_missing_pixel() -> None:
    """A cutout whose last rows read zero is flagged, and a full one is not."""
    cutout = _cutout(float(HALF_PX), float(HALF_PX))
    assert not has_missing_pixel(cutout)
    cutout[-5:, :] = 0.0
    assert has_missing_pixel(cutout)


def test_an_undefined_diagnostic_serializes_as_null() -> None:
    """A NaN inside a summary becomes None, and a finite value is kept."""
    summary = _finite_or_none({'slope': float('nan'), 'level': [1.5, float('inf')]})
    assert summary == {'slope': None, 'level': [1.5, None]}


def test_a_star_within_the_unrecorded_border_of_the_isolation_circle_is_left_out() -> None:
    """A star closer to an edge than the border plus the outer isolation reads near_edge."""
    star = _star(500.0, float(NAC_EDGE_MARGIN_PX) - 0.5)
    assert _star_reason(star, [star], 1024, 'NAC', NAC) == 'near_edge'


def test_registration_error_widens_kernel_stars() -> None:
    """Measuring about centers displaced by 1 px raises a kernel star's EE80."""
    profiles = [_profile(0.3, -0.2)]
    _, at_center = registration_widening(KERNEL, profiles, 0.0, truncation_px=TRUNCATION_PX)
    _, displaced = registration_widening(KERNEL, profiles, 1.0, truncation_px=TRUNCATION_PX)
    assert displaced > at_center + 0.1


def test_the_stack_fit_recovers_a_planted_kernel() -> None:
    """Stars drawn with a kernel fit back to that kernel's wing fraction."""
    profiles = _three_frames()
    stack, w_ee, w_rings = stack_profiles(profiles, n_boot=MIN_BOOTSTRAP)
    stack.ee_err = np.full_like(stack.ee, 1e-4)
    stack.rings_err = np.abs(stack.rings) * 1e-3 + 1e-9
    start = {'sigma_v': 0.6, 'sigma_u': 0.6, 'w': 0.2, 'r0': 4.0, 'n': 3.5}
    kernel, _, _ = fit_kernel_to_stack(
        profiles, stack, w_ee, w_rings, start=start, truncation_px=TRUNCATION_PX
    )
    assert kernel['w'] == pytest.approx(KERNEL['w'], abs=0.01)


def _three_frames() -> list[StarProfile]:
    """Return three noise-free stars, each on its own frame."""
    profiles = [_profile(dv, du) for dv, du in ((0.3, -0.2), (-0.1, 0.4), (0.0, 0.1))]
    return [StarProfile(**{**p.__dict__, 'image_id': f'N{k}'}) for k, p in enumerate(profiles)]


def test_one_frame_gives_no_bootstrap_error() -> None:
    """Stars of a single frame cannot give a frame-bootstrap uncertainty."""
    profiles = [_profile(0.3, -0.2), _profile(-0.1, 0.4)]
    with pytest.raises(ValueError, match='a bootstrap needs 2 frames and 20 draws: 1, 20'):
        stack_profiles(profiles, n_boot=MIN_BOOTSTRAP)


def test_too_few_draws_give_no_bootstrap_error() -> None:
    """Fewer resamples than the least number refuse the bootstrap."""
    with pytest.raises(ValueError, match='a bootstrap needs 2 frames and 20 draws: 3, 19'):
        stack_profiles(_three_frames(), n_boot=MIN_BOOTSTRAP - 1)


def test_a_stack_with_a_zero_error_is_not_fitted() -> None:
    """A ring uncertainty of zero refuses the kernel fit."""
    profiles = _three_frames()
    stack, w_ee, w_rings = stack_profiles(profiles, n_boot=MIN_BOOTSTRAP)
    stack.ee_err = np.full_like(stack.ee, 1e-4)
    stack.rings_err = np.zeros_like(stack.rings)
    with pytest.raises(ValueError, match='the stack needs finite, positive uncertainties'):
        fit_kernel_to_stack(
            profiles, stack, w_ee, w_rings, start=KERNEL, truncation_px=TRUNCATION_PX
        )


def test_a_failed_fit_removes_the_earlier_summary_and_plot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run with no usable star keeps its new tables and drops the old summary and plot."""
    records = tmp_path / 'records.jsonl'
    records.write_text(json.dumps({'frame': {'image_id': 'N1'}}) + '\n')
    out = tmp_path / 'out'
    out.mkdir()
    (out / 'summary.json').write_text('{}')
    (out / 'wing.png').write_bytes(b'old')
    monkeypatch.setattr(
        'util.star_photometry.cassini_iss_star_psf.measure_profiles',
        lambda records, camera, *, workers, filter_name, cuts: ([], [], []),
    )
    args = argparse.Namespace(
        records=records,
        out_dir=out,
        camera='NAC',
        filter='CL1+CL2',
        min_snr=None,
        workers=1,
        bootstrap=MIN_BOOTSTRAP,
    )
    with pytest.raises(ValueError, match='no star qualifies for the wing measurement'):
        _main_fit(args)
    assert not (out / 'summary.json').exists()
    assert not (out / 'wing.png').exists()
    assert (out / 'frames.csv').exists()
    assert (out / 'stars.csv').exists()


def test_an_unreadable_frame_gives_no_cutouts(tmp_path: Path) -> None:
    """A product that cannot be opened returns None instead of stopping the pool."""
    assert _frame_cutouts((str(tmp_path / 'missing.IMG'), [(100.0, 100.0)])) is None


def test_a_product_that_is_not_two_dimensional_gives_no_cutouts(tmp_path: Path) -> None:
    """A product whose data is not a 2-D image returns None, as an unopenable one does."""
    path = tmp_path / 'not_a_vicar_image.IMG'
    path.write_bytes(b"LBLSIZE=40 FORMAT='BYTE' NL=1 NS=1 NB=2 ")
    assert _frame_cutouts((str(path), [(100.0, 100.0)])) is None
