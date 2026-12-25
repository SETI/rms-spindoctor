"""Unit tests for the stacking and kernel fitting of the star PSF wing."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from util.star_photometry.star_field import CENTER_SEARCH_PX
from util.star_photometry.star_wing import HALF_PX, StarProfile
from util.star_photometry.star_wing_fit import (
    MIN_BOOTSTRAP,
    STAR_FIELDS,
    Stack,
    add_center_columns,
    finite_or_none,
    fit_kernel_to_stack,
    latest_records,
    mark_failures,
    profile_chosen,
    registration_widening,
    simulator_kernel,
    stack_profiles,
    wing_floor,
    write_tables,
)
from util.star_photometry.tests.test_star_wing import KERNEL, TRUNCATION_PX, _cutout, _profile


def test_an_undefined_diagnostic_serializes_as_null() -> None:
    """A NaN inside a summary becomes None, and a finite value is kept."""
    summary = finite_or_none({'slope': float('nan'), 'level': [1.5, float('inf')]})
    assert summary == {'slope': None, 'level': [1.5, None]}


def test_the_wing_plot_floor_follows_the_measured_rings() -> None:
    """The floor is half the faintest positive measured ring, whatever a kernel's rings reach."""
    zeros = np.zeros(3)
    stack = Stack(
        ee=zeros,
        ee_err=zeros,
        rings=np.array([0.4, 0.02, 0.1, np.nan, 0.0]),
        rings_err=zeros,
        level=0.0,
        level_err=0.0,
        slope=0.0,
        slope_err=0.0,
        n_stars=1,
        n_frames=1,
    )
    assert wing_floor(stack) == 0.01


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


def test_a_fit_holds_the_starting_cores_aspect() -> None:
    """The fitted kernel keeps the starting kernel's ratio of sigma_v to sigma_u."""
    profiles = _three_frames()
    stack, w_ee, w_rings = stack_profiles(profiles, n_boot=MIN_BOOTSTRAP)
    stack.ee_err = np.full_like(stack.ee, 1e-4)
    stack.rings_err = np.abs(stack.rings) * 1e-3 + 1e-9
    start = {'sigma_v': 0.8, 'sigma_u': 0.6, 'w': 0.2, 'r0': 4.0, 'n': 3.5}
    kernel, _, _ = fit_kernel_to_stack(
        profiles, stack, w_ee, w_rings, start=start, truncation_px=TRUNCATION_PX
    )
    assert kernel['sigma_v'] / kernel['sigma_u'] == pytest.approx(0.8 / 0.6)


def test_a_circular_start_gives_a_circular_kernel() -> None:
    """A start with equal sigmas gives a fitted kernel with equal sigmas."""
    profiles = _three_frames()
    stack, w_ee, w_rings = stack_profiles(profiles, n_boot=MIN_BOOTSTRAP)
    stack.ee_err = np.full_like(stack.ee, 1e-4)
    stack.rings_err = np.abs(stack.rings) * 1e-3 + 1e-9
    start = {'sigma_v': 0.6, 'sigma_u': 0.6, 'w': 0.2, 'r0': 4.0, 'n': 3.5}
    kernel, _, _ = fit_kernel_to_stack(
        profiles, stack, w_ee, w_rings, start=start, truncation_px=TRUNCATION_PX
    )
    assert kernel['sigma_v'] == kernel['sigma_u']


def test_a_held_core_keeps_its_sigmas_and_fits_the_wing() -> None:
    """A held core keeps the starting sigmas, omits the sigma error, and fits the wing."""
    profiles = _three_frames()
    stack, w_ee, w_rings = stack_profiles(profiles, n_boot=MIN_BOOTSTRAP)
    stack.ee_err = np.full_like(stack.ee, 1e-4)
    stack.rings_err = np.abs(stack.rings) * 1e-3 + 1e-9
    start = {**KERNEL, 'w': 0.2, 'r0': 4.0, 'n': 3.5}
    kernel, errors, _ = fit_kernel_to_stack(
        profiles, stack, w_ee, w_rings, start=start, truncation_px=TRUNCATION_PX, hold_core=True
    )
    assert kernel['sigma_v'] == pytest.approx(KERNEL['sigma_v'])
    assert kernel['sigma_u'] == pytest.approx(KERNEL['sigma_u'])
    assert 'sigma' not in errors
    assert kernel['w'] == pytest.approx(KERNEL['w'], abs=0.01)


def test_a_frame_measured_again_after_an_error_keeps_its_measurement(tmp_path: Path) -> None:
    """An error line never replaces a measurement, and a measurement replaces an error."""
    path = tmp_path / 'records.jsonl'
    lines = [
        {'frame': {'image_id': 'B'}, 'error': 'x'},
        {'frame': {'image_id': 'A'}, 'n': 1},
        {'frame': {'image_id': 'B'}, 'n': 2},
        {'frame': {'image_id': 'A'}, 'error': 'y'},
    ]
    path.write_text(''.join(json.dumps(line) + '\n' for line in lines))
    assert [r['frame']['image_id'] for r in latest_records(path)] == ['A', 'B']
    assert [r.get('n') for r in latest_records(path)] == [1, 2]


def test_the_center_columns_hold_the_offset_from_the_fix() -> None:
    """A used star's row gets its center less the fix's place; an unused star's is empty."""
    profile = _profile(0.3, -0.2)
    rows: list[dict[str, Any]] = [
        {'image_id': 'N1', 'index': 0},
        {'image_id': 'N1', 'index': 1},
    ]
    add_center_columns(rows, [profile])
    assert rows[0]['center_v'] == round(profile.center_v - profile.fix_v, 3)
    assert rows[1]['center_v'] == ''


def test_tables_replace_a_stale_summary_and_plot(tmp_path: Path) -> None:
    """Writing the tables removes an earlier run's summary and plot."""
    (tmp_path / 'summary.json').write_text('{}')
    (tmp_path / 'wing.png').write_bytes(b'old')
    write_tables(tmp_path, [], [], frame_fields=('image_id', 'reason'))
    assert not (tmp_path / 'summary.json').exists()
    assert not (tmp_path / 'wing.png').exists()


def test_an_empty_table_keeps_its_header(tmp_path: Path) -> None:
    """An empty star table still has its header row."""
    write_tables(tmp_path, [], [], frame_fields=('image_id', 'reason'))
    assert (tmp_path / 'stars.csv').read_text() == ','.join(STAR_FIELDS) + '\n'


def _rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return one frame row with two stars used and the star rows of them."""
    frames = [{'image_id': 'N1', 'n_used': 2, 'reason': ''}]
    stars = [{'image_id': 'N1', 'index': k, 'reason': ''} for k in (0, 1)]
    return frames, stars


def test_a_failed_star_takes_its_reason_and_leaves_the_count() -> None:
    """A star that failed after its selection is marked and not counted as used."""
    frames, stars = _rows()
    mark_failures(frames, stars, {('N1', 1): 'center_fit_failed'}, set())
    assert stars[1]['reason'] == 'center_fit_failed'
    assert stars[0]['reason'] == ''
    assert frames[0]['n_used'] == 1
    assert frames[0]['reason'] == ''


def test_a_frame_with_every_star_failed_is_left_out() -> None:
    """A frame none of whose stars survive reads frame_no_star_used."""
    frames, stars = _rows()
    failed = {('N1', 0): 'missing_data', ('N1', 1): 'missing_data'}
    mark_failures(frames, stars, failed, set())
    assert frames[0]['reason'] == 'frame_no_star_used'


def test_an_unreadable_frame_is_left_out() -> None:
    """A frame whose product could not be read reads frame_unreadable."""
    frames, stars = _rows()
    failed = {('N1', 0): 'frame_unreadable', ('N1', 1): 'frame_unreadable'}
    mark_failures(frames, stars, failed, {'N1'})
    assert frames[0]['reason'] == 'frame_unreadable'


def _chosen() -> dict[str, list[tuple[dict[str, Any], dict[str, Any]]]]:
    """Return one chosen star on one frame."""
    star = {'index': 3, 'vmag': 9.0, 'v': 500.0, 'u': 500.0}
    return {'N1': [({'gain': 12.0}, star)]}


def _profile_chosen(
    cutouts: list[list[np.ndarray] | None], bad: bool = False
) -> tuple[list[StarProfile], dict[tuple[str, int], str], set[str]]:
    """Run profile_chosen on the one chosen star with the given cutouts."""
    return profile_chosen(
        _chosen(),
        cutouts,
        gain_of=lambda record: float(record['gain']),
        bad_cutout=lambda cutout: bad,
        kernel=KERNEL,
        truncation_px=TRUNCATION_PX,
    )


def test_a_star_on_a_readable_frame_is_profiled() -> None:
    """A clean cutout gives one profile and no failure."""
    cutout = _cutout(float(HALF_PX), float(HALF_PX))
    profiles, failed, unreadable = _profile_chosen([[cutout]])
    assert [p.index for p in profiles] == [3]
    assert not failed
    assert not unreadable


def test_a_cutout_with_a_missing_pixel_fails_as_missing_data() -> None:
    """A cutout marked bad by the caller is left out as missing_data."""
    cutout = _cutout(float(HALF_PX), float(HALF_PX))
    profiles, failed, _ = _profile_chosen([[cutout]], bad=True)
    assert not profiles
    assert failed == {('N1', 3): 'missing_data'}


def test_a_frame_without_cutouts_is_unreadable() -> None:
    """A frame whose cutouts are None fails every star as frame_unreadable."""
    profiles, failed, unreadable = _profile_chosen([None])
    assert not profiles
    assert failed == {('N1', 3): 'frame_unreadable'}
    assert unreadable == {'N1'}


def test_a_star_whose_center_fit_fails_is_left_out(monkeypatch: pytest.MonkeyPatch) -> None:
    """A star whose profile cannot be measured fails as center_fit_failed."""
    monkeypatch.setattr('util.star_photometry.star_wing_fit.star_profile', lambda *a, **k: None)
    cutout = _cutout(float(HALF_PX), float(HALF_PX))
    profiles, failed, _ = _profile_chosen([[cutout]])
    assert not profiles
    assert failed == {('N1', 3): 'center_fit_failed'}


def test_the_simulator_kernel_of_a_moffat_instrument_has_its_wing_keys() -> None:
    """A kernel with a Moffat wing reads as sigmas, the wing fraction, and the wing's keys."""
    kernel, truncation = simulator_kernel('coiss_wac')
    assert set(kernel) == {'sigma_v', 'sigma_u', 'w', 'r0', 'n'}
    assert truncation > 0


def test_the_simulator_kernel_of_a_power_law_instrument_has_its_wing_keys() -> None:
    """A kernel with a power-law wing reads with the index and the two radii."""
    kernel, _ = simulator_kernel('coiss_nac')
    assert set(kernel) == {'sigma_v', 'sigma_u', 'w', 'index', 'r_inner', 'r_outer'}


def test_a_star_whose_center_reaches_the_search_bound_is_left_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A star whose fitted center is at the search bound fails as center_at_bound."""
    cutout = _cutout(float(HALF_PX), float(HALF_PX))
    (clean,), _, _ = _profile_chosen([[cutout]])
    pinned = dataclasses.replace(clean, center_v=clean.fix_v + CENTER_SEARCH_PX)
    monkeypatch.setattr('util.star_photometry.star_wing_fit.star_profile', lambda *a, **k: pinned)
    profiles, failed, _ = _profile_chosen([[cutout]])
    assert not profiles
    assert failed == {('N1', 3): 'center_at_bound'}
