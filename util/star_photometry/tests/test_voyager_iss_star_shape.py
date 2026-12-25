"""Unit tests for the Voyager star shape fit: the core's covariance and its fit to stars."""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
from util.star_photometry.voyager_iss_star_shape import (
    Shape,
    Star,
    _copied,
    _main_fit,
    _refine_centers,
    _split,
    brightness_by_peak,
    canonical,
    consistency,
    core_covariance,
    ellipse_from_covariance,
    fit_shape,
    jacobian_median,
    joint_difference,
    shared_frames,
    star_model,
    summarize,
)

WING = {'w': 0.1, 'r0': 2.0, 'n': 3.0}
TRUE = Shape(sigma_u=0.9, sigma_v=0.5, angle_deg=-30.0)


def _star(index: int, shape: Shape, rng: np.random.Generator, *, flux: float | None = None) -> Star:
    """Return a synthetic star of ``shape`` on a sky of 20 DN with noise of 0.5 DN."""
    gv, gu = np.mgrid[-6:7, -6:7].astype(np.float64)
    dv, du = gv.ravel(), gu.ravel()
    center = rng.uniform(-0.4, 0.4, size=2)
    flux = 90.0 + 10.0 * index if flux is None else flux
    data = 20.0 + flux * star_model(shape, WING, dv, du, center)
    noise = 0.5
    return Star(
        image_id=f'C{index // 3}',
        index=index,
        volume_set='VGISS_8xxx',
        texp=1.0,
        peak_dn=float(data.max() - 20.0),
        vmag=5.0,
        dv=dv,
        du=du,
        data=data + rng.normal(0.0, noise, size=data.shape),
        valid=np.ones(dv.shape, dtype=bool),
        noise=noise,
        center=center,
    )


def test_a_cores_covariance_gives_back_its_axes() -> None:
    """The major and minor sigmas of a core's covariance are its two sigmas."""
    major, minor, _ = ellipse_from_covariance(core_covariance(TRUE))
    assert (major, minor) == pytest.approx((0.9, 0.5))


def test_a_cores_covariance_gives_back_its_angle() -> None:
    """The major axis of a core's covariance lies at the core's angle."""
    _, _, angle = ellipse_from_covariance(core_covariance(TRUE))
    assert angle == pytest.approx(-30.0)


def test_a_core_whose_first_axis_is_the_shorter_reports_the_longer_as_major() -> None:
    """Swapping the axes and turning by 90 degrees is the same core."""
    swapped = Shape(sigma_u=0.5, sigma_v=0.9, angle_deg=60.0)
    assert canonical(swapped)[2] == pytest.approx(-30.0)


def test_the_fit_recovers_the_axis_ratio_of_stars_it_is_given() -> None:
    """Stars drawn with a 1.8 axis ratio fit to that ratio within the noise."""
    rng = np.random.default_rng(3)
    stars = [_star(k, TRUE, rng) for k in range(12)]
    shape, _, _ = fit_shape(stars, WING, Shape(0.7, 0.7, 0.0))
    major, minor, _ = canonical(shape)
    assert major / minor == pytest.approx(1.8, rel=0.03)


def test_the_fit_recovers_the_angle_of_stars_it_is_given() -> None:
    """Stars drawn with a core at -30 degrees fit to that angle within the noise."""
    rng = np.random.default_rng(3)
    stars = [_star(k, TRUE, rng) for k in range(12)]
    shape, _, _ = fit_shape(stars, WING, Shape(0.7, 0.7, 0.0))
    assert canonical(shape)[2] == pytest.approx(-30.0, abs=1.0)


def test_a_scale_only_fit_holds_the_ratio_and_the_angle() -> None:
    """A fit of a common scale leaves the start's ratio and angle alone."""
    rng = np.random.default_rng(5)
    wider = Shape(TRUE.sigma_u * 1.2, TRUE.sigma_v * 1.2, TRUE.angle_deg)
    stars = [_star(k, wider, rng) for k in range(8)]
    shape, _, _ = fit_shape(stars, WING, TRUE, scale_only=True)
    assert shape.sigma_u / TRUE.sigma_u == pytest.approx(1.2, rel=0.02)
    assert shape.angle_deg == TRUE.angle_deg


def test_groups_that_agree_have_a_small_chi_square() -> None:
    """Groups at one ratio and angle give a chi-square under their degrees of freedom."""
    groups = {
        name: {'ratio': 1.8 + d, 'ratio_err': 0.1, 'angle_deg': -30.0 + e, 'angle_err_deg': 2.0}
        for name, d, e in (('a', 0.05, 1.0), ('b', -0.05, -1.0), ('c', 0.0, 0.0))
    }
    result = consistency(groups)
    assert result['dof'] == 2.0
    assert result['ratio_chi2'] < 2.0
    assert result['angle_deg_mean'] == pytest.approx(-30.0)


def test_groups_at_different_angles_have_a_large_chi_square() -> None:
    """Groups whose angles differ by tens of degrees, as smear's would, are inconsistent."""
    groups = {
        name: {'ratio': 1.8, 'ratio_err': 0.1, 'angle_deg': angle, 'angle_err_deg': 2.0}
        for name, angle in (('a', -60.0), ('b', -10.0), ('c', 40.0))
    }
    assert consistency(groups)['angle_deg_chi2'] > 100.0


def test_the_model_star_holds_unit_flux_in_its_window() -> None:
    """A star of unit flux puts nearly all of its light in a window wider than its wing."""
    gv, gu = np.mgrid[-20:21, -20:21].astype(np.float64)
    light = star_model(TRUE, WING, gv.ravel(), gu.ravel(), np.zeros(2)).sum()
    assert light == pytest.approx(1.0, abs=0.05)


def test_each_partition_of_the_stability_check_holds_every_star_once() -> None:
    """The groups of one partition are disjoint, so a chi-square over them counts each star once."""
    rng = np.random.default_rng(2)
    stars = [
        dataclasses.replace(
            _star(k, TRUE, rng),
            volume_set='VGISS_6xxx' if k < 12 else 'VGISS_8xxx',
            texp=1.0 if (k // 3) % 2 == 0 else 5.0,
        )
        for k in range(24)
    ]
    partitions = _split(stars)
    assert set(partitions) == {'encounter', 'exposure', 'brightness'}
    for groups in partitions.values():
        members = [(s.image_id, s.index) for group in groups.values() for s in group]
        assert sorted(members) == sorted((s.image_id, s.index) for s in stars)


def test_the_wing_is_normalized_over_the_simulators_window() -> None:
    """A star's light inside the simulator's 14 px window is its whole light.

    The simulator normalizes the wing over that window, so a wing as broad as the narrow
    angle camera's puts all of its fraction inside it; normalized over the infinite plane
    it would leave about 13% of the wing outside.
    """
    gv, gu = np.mgrid[-14:15, -14:15].astype(np.float64)
    wing = {'w': 0.5, 'r0': 2.0, 'n': 3.0}
    light = star_model(TRUE, wing, gv.ravel(), gu.ravel(), np.zeros(2)).sum()
    assert light == pytest.approx(1.0, abs=0.01)


def test_a_power_law_wing_is_refused_by_name(tmp_path: Path) -> None:
    """A wing fit that adopted a power-law form is refused, and the message gives the form."""
    (tmp_path / 'summary.json').write_text(
        json.dumps({'adopted_form': 'power_law', 'adopted_kernel': {'w': 0.2, 'index': 5.0}})
    )
    args = argparse.Namespace(wing_dir=tmp_path, wing_scale=1.0, camera='NAC')
    with pytest.raises(SystemExit, match="adopts a 'power_law' wing"):
        _main_fit(args)


def test_the_brightness_fit_refines_the_centers_of_stars_above_the_shape_range() -> None:
    """A star above 100 DN, which the shape fit leaves out, has its center refit first."""
    rng = np.random.default_rng(7)
    stars = [_star(k, TRUE, rng, flux=500.0) for k in range(3)]
    truth = [s.center.copy() for s in stars]
    for s in stars:
        s.center = s.center + np.array([0.3, -0.3])
    brightness_by_peak(stars, WING, TRUE)
    for s, true_center in zip(stars, truth, strict=True):
        assert np.hypot(*(s.center - true_center)) < 0.1


def test_the_jacobian_median_takes_only_the_shape_fit_stars() -> None:
    """Stars outside the shape fit's peak range do not enter the median Jacobian."""
    rng = np.random.default_rng(1)
    inside = [_star(k, TRUE, rng, flux=120.0) for k in range(2)]
    outside = [_star(k, TRUE, rng, flux=500.0) for k in range(3)]
    jacobians = np.array([np.eye(2)] * 2 + [2.0 * np.eye(2)] * 3)
    assert jacobian_median(inside + outside, jacobians) == pytest.approx(np.eye(2))


def test_angles_either_side_of_the_wrap_agree() -> None:
    """Axes at +85 and -85 degrees are 10 degrees apart, so their groups are consistent."""
    groups = {
        name: {'ratio': 1.8, 'ratio_err': 0.1, 'angle_deg': angle, 'angle_err_deg': 2.0}
        for name, angle in (('a', 85.0), ('b', -85.0))
    }
    result = consistency(groups)
    assert abs(result['angle_deg_mean']) == pytest.approx(90.0)
    assert result['angle_deg_chi2'] < 30.0


def _frame_stars(
    frame: int, shape: Shape, rng: np.random.Generator, *, count: int = 2
) -> list[Star]:
    """Return ``count`` stars of one frame, all of ``shape``."""
    return [
        dataclasses.replace(_star(k, shape, rng), image_id=f'F{frame}', index=100 * frame + k)
        for k in range(count)
    ]


def test_halves_that_share_frames_are_recognized() -> None:
    """Groups holding stars of one frame share it; groups of different frames do not."""
    rng = np.random.default_rng(1)
    a = _frame_stars(0, TRUE, rng)
    b = _frame_stars(1, TRUE, rng)
    assert shared_frames({'a': a, 'b': b}) is False
    assert shared_frames({'a': a + b, 'b': _frame_stars(0, TRUE, rng)}) is True


def test_a_joint_bootstrap_sees_a_frame_effect_that_opposes_the_halves() -> None:
    """A frame effect that moves the halves oppositely widens the difference's error.

    Each frame's faint half is drawn a little rounder and its bright half a little more
    elongated by the same amount, so the frame effect enters the difference twice.  Two
    separate bootstraps add the halves' variances as if the frames were not shared, and
    understate the difference's scatter.
    """
    rng = np.random.default_rng(11)
    bright: list[Star] = []
    faint: list[Star] = []
    for frame, e in enumerate((-0.12, 0.10, -0.06, 0.14, -0.10, 0.08)):
        bright += _frame_stars(frame, Shape(0.9, 0.5 + e, -30.0), rng)
        faint += _frame_stars(frame, Shape(0.9, 0.5 - e, -30.0), rng)
    start = Shape(0.9, 0.5, -30.0)
    separate = np.hypot(
        summarize(bright, WING, start, draws=24)['ratio_err'],
        summarize(faint, WING, start, draws=24)['ratio_err'],
    )
    joint = joint_difference(faint, bright, WING, start, draws=24, seed=5)
    assert joint['ratio_diff_err'] > 1.2 * separate


def test_the_round_fit_refits_its_own_centers_and_leaves_the_stars_alone() -> None:
    """A round fit on copies moves the copies' centers, not the elliptical fit's.

    The elliptical refinement runs in place for the later stages, and the round model's
    chi-square must come from centers fitted for the round model.  Fitting the round
    scale on the elliptical centers gives a larger chi-square than refitting them.
    """
    rng = np.random.default_rng(9)
    stars = [_star(k, TRUE, rng) for k in range(6)]
    round_start = Shape(0.7, 0.7, 0.0)
    round_stars = _copied(stars)
    _, round_chi2, _ = _refine_centers(round_stars, WING, round_start, scale_only=True)
    originals = [s.center.copy() for s in stars]
    assert all(np.array_equal(s.center, c) for s, c in zip(stars, originals, strict=True)), (
        'copies must not alias the stars'
    )
    _refine_centers(stars, WING, Shape(0.7, 0.5, 20.0))
    assert any(not np.allclose(s.center, c) for s, c in zip(stars, originals, strict=True)), (
        'the elliptical refinement moves the stars in place'
    )
    _, on_elliptical_centers, _ = fit_shape(stars, WING, round_start, scale_only=True)
    assert round_chi2 < on_elliptical_centers - 1e-6
    moved = [np.hypot(*(a.center - b.center)) for a, b in zip(round_stars, stars, strict=True)]
    assert max(moved) > 1e-4
