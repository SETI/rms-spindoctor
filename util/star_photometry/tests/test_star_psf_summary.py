"""Unit tests for a kernel's encircled energy and for carrying a kernel to a resampled grid."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import scipy.optimize
from util.star_photometry.star_field import (
    QUANTIZATION_VARIANCE_DN2,
    KernelStarFit,
    StarCutout,
)
from util.star_photometry.star_psf_summary import (
    PSF_MAX_SMEAR_PX,
    kernel_encircled_energy,
    kernel_encircled_energy_like_stars,
    psf_summary,
    resampled_kernel,
    width_rows,
    width_summary,
)

# A kernel of the simulator's form, narrow enough that pixel sampling matters.
KERNEL = {'sigma_v': 0.36, 'sigma_u': 0.36, 'w': 0.25, 'r0': 2.0, 'n': 5.0}
TRUNCATION_PX = 16
SIZE = 27
CENTERS = [(13.0, 13.0), (13.3, 12.8), (12.6, 13.45), (13.25, 13.25)]


def _like_stars(flux: float, *, dn_max: float, flat_stars: int = 0) -> tuple[float, float]:
    """Return the kernel's radii on copies of four stars at :data:`CENTERS`.

    The stars carry no noise but rounding: their gain is huge and their sky shows only
    the variance of rounding.  Each sits on a sky of 3 DN.

    Parameters:
        flux: Each star's flux, in DN.
        dn_max: The largest DN the camera records.
        flat_stars: How many more stars, with no light at all, are added.

    Returns:
        ``(ee50, ee80)`` in pixels.
    """
    centers = [*CENTERS, *[(13.0, 13.0)] * flat_stars]
    cutouts = [
        StarCutout(
            image=np.zeros((SIZE, SIZE)),
            valid=np.ones((SIZE, SIZE), dtype=bool),
            v=v,
            u=u,
            sky_var=QUANTIZATION_VARIANCE_DN2,
            gain_e_per_dn=1.0e12,
        )
        for v, u in centers
    ]
    fits = [
        KernelStarFit(
            center_v=v,
            center_u=u,
            flux=flux if j < len(CENTERS) else 0.0,
            background=3.0,
            residuals=np.zeros(0),
            converged=True,
        )
        for j, (v, u) in enumerate(centers)
    ]
    return kernel_encircled_energy_like_stars(
        KERNEL,
        cutouts,
        fits,
        truncation_px=TRUNCATION_PX,
        dn_max=dn_max,
        r_max=8.0,
        n_bins=16,
        seed=1258,
        draws=2,
    )


def _noise_free() -> tuple[float, float]:
    """Return the kernel's noise-free radii at :data:`CENTERS`.

    Returns:
        ``(ee50, ee80)`` in pixels.
    """
    return kernel_encircled_energy(
        KERNEL, CENTERS, size=SIZE, truncation_px=TRUNCATION_PX, r_max=8.0, n_bins=16
    )


def test_a_star_too_near_the_cutout_edge_is_left_out_of_the_medians() -> None:
    """A star whose measuring window crosses the edge does not make the radii NaN."""
    edge = kernel_encircled_energy(
        KERNEL,
        [*CENTERS, (SIZE - 16.2, 13.0)],
        size=SIZE,
        truncation_px=TRUNCATION_PX,
        r_max=8.0,
        n_bins=16,
    )
    assert edge == pytest.approx(_noise_free())


def test_an_empty_sample_is_an_error() -> None:
    """A sample of no stars raises instead of failing inside the median."""
    with pytest.raises(ValueError, match='none of the 0 stars could be measured'):
        kernel_encircled_energy(
            KERNEL, [], size=SIZE, truncation_px=TRUNCATION_PX, r_max=8.0, n_bins=16
        )


def test_no_measurable_star_is_an_error() -> None:
    """Stars all too near the edge raise instead of returning NaN."""
    with pytest.raises(ValueError, match='none of the 1 stars could be measured'):
        kernel_encircled_energy(
            KERNEL,
            [(SIZE - 16.2, 13.0)],
            size=SIZE,
            truncation_px=TRUNCATION_PX,
            r_max=8.0,
            n_bins=16,
        )


def test_a_bright_unsaturated_star_keeps_its_noise_free_radii() -> None:
    """Copies of a star bright enough that rounding is negligible measure as noise-free."""
    ee80 = _like_stars(1.0e6, dn_max=1.0e9)[1]
    assert ee80 == pytest.approx(_noise_free()[1], abs=0.005)


def test_rounding_narrows_a_faint_star() -> None:
    """Rounding to whole DN takes the faint wing off a star of a few tens of DN."""
    ee80 = _like_stars(100.0, dn_max=1.0e9)[1]
    assert ee80 < _noise_free()[1] - 0.1


def test_a_flat_copy_does_not_make_the_radii_nan() -> None:
    """A star with no light measures as NaN, and the other stars' radii still count."""
    assert np.isfinite(_like_stars(1.0e6, dn_max=1.0e9, flat_stars=1)).all()


def test_stars_that_are_all_flat_are_an_error() -> None:
    """With no star measurable in any draw the radii raise instead of returning NaN."""
    with pytest.raises(ValueError, match='no star could be measured in any of the 2 draws'):
        _like_stars(0.0, dn_max=1.0e9)


def test_an_empty_sample_of_copies_is_an_error() -> None:
    """With no stars at all the radii raise the same error, not an unpacking failure."""
    with pytest.raises(ValueError, match='no star could be measured in any of the 2 draws'):
        kernel_encircled_energy_like_stars(
            KERNEL,
            [],
            [],
            truncation_px=TRUNCATION_PX,
            dn_max=1.0e9,
            r_max=8.0,
            n_bins=16,
            seed=1258,
            draws=2,
        )


def test_the_converter_ceiling_widens_a_saturated_star() -> None:
    """A star clipped at the converter's ceiling loses its peak, so half its light spreads."""
    ee50 = _like_stars(1.0e6, dn_max=255.0)[0]
    assert ee50 > _noise_free()[0] + 0.5


# A Gaussian core alone, for the variance arithmetic of a resample: spread over its pixel,
# a Gaussian of sigma s has variance s**2 + 1/12, stretching scales that by STRETCH**2,
# and bilinear interpolation adds a triangle of variance STRETCH**2 / 6.
GAUSSIAN = {'sigma_v': 0.7, 'sigma_u': 0.7, 'w': 0.0, 'r0': 2.0, 'n': 3.0}
STRETCH = 1.17


def _resampled_sigma(*, bilinear: bool) -> float:
    """Return the core sigma of :data:`GAUSSIAN` carried to a grid stretched by STRETCH.

    Parameters:
        bilinear: Whether the resample interpolates bilinearly.

    Returns:
        The output kernel's core sigma.
    """
    return resampled_kernel(GAUSSIAN, scale=STRETCH, bilinear=bilinear).kernel['sigma_v']


def test_a_kernel_with_the_simulators_full_wing_fraction_can_be_carried() -> None:
    """A kernel of all wing, carried to its own grid, comes back as all wing."""
    kernel = {**KERNEL, 'w': 1.0}
    carried = resampled_kernel(kernel, scale=1.0, bilinear=False)
    assert carried.kernel['w'] == pytest.approx(1.0, abs=1e-6)
    assert carried.misfit < 1e-6


def test_a_kernel_carried_to_its_own_grid_keeps_its_core() -> None:
    """A kernel carried to a grid of the same pixels, without interpolation, keeps its core."""
    kernel = {'sigma_v': 0.8, 'sigma_u': 0.8, 'w': 0.3, 'r0': 2.0, 'n': 4.0}
    carried = resampled_kernel(kernel, scale=1.0, bilinear=False).kernel
    assert carried['sigma_v'] == pytest.approx(0.8, abs=1e-3)


def test_a_kernel_carried_to_its_own_grid_keeps_its_wing() -> None:
    """A kernel carried to a grid of the same pixels keeps its wing fraction."""
    kernel = {'sigma_v': 0.8, 'sigma_u': 0.8, 'w': 0.3, 'r0': 2.0, 'n': 4.0}
    carried = resampled_kernel(kernel, scale=1.0, bilinear=False).kernel
    assert carried['w'] == pytest.approx(0.3, abs=1e-3)


def test_the_wing_radius_stretches_with_the_grid() -> None:
    """The output kernel's wing radius is the input's in output pixels."""
    carried = resampled_kernel(GAUSSIAN, scale=STRETCH, bilinear=False).kernel
    assert carried['r0'] == pytest.approx(2.0 * STRETCH)


def test_a_stretched_core_keeps_the_light_spread_over_the_input_pixel() -> None:
    """The output core spread over an output pixel holds the stretched input's variance."""
    expected = (STRETCH**2 * (0.7**2 + 1 / 12) - 1 / 12) ** 0.5
    assert _resampled_sigma(bilinear=False) == pytest.approx(expected, abs=0.01)


def test_a_resampled_kernel_fit_stopped_before_it_converges_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A fit that reaches its evaluation limit raises rather than returning its last step."""
    real = scipy.optimize.least_squares

    def limited(*args: Any, **kwargs: Any) -> scipy.optimize.OptimizeResult:
        return real(*args, **{**kwargs, 'max_nfev': 1})

    monkeypatch.setattr(scipy.optimize, 'least_squares', limited)
    with pytest.raises(RuntimeError, match='the resampled-kernel fit did not converge'):
        resampled_kernel(GAUSSIAN, scale=STRETCH, bilinear=True)


def test_bilinear_interpolation_widens_the_core_by_its_triangle() -> None:
    """Bilinear interpolation adds the variance of a triangle one input pixel each way."""
    expected = (STRETCH**2 * (0.7**2 + 1 / 12 + 1 / 6) - 1 / 12) ** 0.5
    assert _resampled_sigma(bilinear=True) == pytest.approx(expected, abs=0.01)


def _psf_row(sigma: float, *, despiked: bool) -> dict[str, Any]:
    """Return a star row of the PSF summary, its fits all of width ``sigma``.

    Parameters:
        sigma: The fitted Gaussian sigma (pixels).
        despiked: Whether the archive's despike step changed the star's core.

    Returns:
        The row.
    """
    psf = {
        'sigma': sigma,
        'sigma_major': sigma,
        'sigma_minor': sigma,
        'ee50': sigma,
        'ee80': 2 * sigma,
        'rms_residual': 0.0,
    }
    return {
        'psf': psf,
        'smear_px': 0.0,
        'mode': '1:1',
        'filter': 'CLEAR',
        'image_id': 'C0000001',
        'core_cleaned': despiked,
    }


def test_a_star_whose_core_was_despiked_is_left_out_of_the_psf_summary() -> None:
    """Three intact stars of width 1 px set the median; three despiked ones of 2 px do not."""
    rows = [_psf_row(1.0, despiked=False)] * 3 + [_psf_row(2.0, despiked=True)] * 3
    assert psf_summary(rows)['mode 1:1']['sigma_median'] == 1.0


def _width_star(sigma: float, *, ok: bool = True, smear: float = 0.0) -> dict[str, Any]:
    """Return a star record of a width-run frame.

    Parameters:
        sigma: The fitted circular sigma.
        ok: Whether the star passed the width rule.
        smear: The star's smear in pixels.

    Returns:
        The record.
    """
    return {
        'smear_px': smear,
        'width_ok': ok,
        'core_cleaned': False,
        'psf': {'sigma': sigma, 'sigma_major': sigma * 1.1, 'sigma_minor': sigma},
    }


def _width_record(
    image_id: str, texp: float, *, mode: str = '1:1', **stars: list[dict[str, Any]]
) -> dict[str, Any]:
    """Return a width-run frame record.

    Parameters:
        image_id: The frame's ID.
        texp: Exposure in seconds.
        mode: The frame's readout mode.
        **stars: The frame's star lists, by key (``stars`` or ``width_stars``).

    Returns:
        The record.
    """
    frame = {
        'image_id': image_id,
        'camera': 'NAC',
        'filter_name': 'CLEAR',
        'texp': texp,
        'mode': mode,
    }
    record: dict[str, Any] = {'frame': frame, 'spacecraft': '1'} | stars
    if 'stars' not in stars:
        record['width_fix'] = {}
    return record


def _write(path: Path, records: list[dict[str, Any]]) -> Path:
    """Write records as JSON lines.

    Parameters:
        path: The file.
        records: The records.

    Returns:
        ``path``.
    """
    path.write_text(''.join(json.dumps(r) + '\n' for r in records))
    return path


def test_width_rows_read_the_stars_of_both_fixes(tmp_path: Path) -> None:
    records = [
        _width_record('A', 1.0, stars=[_width_star(1.0)]),
        _width_record('B', 1.0, width_stars=[_width_star(1.2)]),
    ]
    rows = width_rows(_write(tmp_path / 'r.jsonl', records))
    assert [r['strict'] for r in rows] == [True, False]


def test_width_rows_refuse_a_frame_measured_before_the_width_rule(tmp_path: Path) -> None:
    star = _width_star(1.0)
    star.pop('width_ok')
    path = _write(tmp_path / 'r.jsonl', [_width_record('A', 1.0, stars=[star])])
    with pytest.raises(ValueError, match='frame A was measured before the width rule'):
        width_rows(path)


def test_width_rows_refuse_a_refused_frame_without_the_looser_fix(tmp_path: Path) -> None:
    record = _width_record('B', 1.0)
    record.pop('width_fix')
    path = _write(tmp_path / 'r.jsonl', [record])
    with pytest.raises(ValueError, match='frame B was measured before the width rule'):
        width_rows(path)


def test_width_rows_leave_out_a_star_that_failed_the_rule(tmp_path: Path) -> None:
    records = [_width_record('A', 1.0, stars=[_width_star(1.0, ok=False)])]
    assert width_rows(_write(tmp_path / 'r.jsonl', records)) == []


def test_width_rows_leave_out_a_failed_frame(tmp_path: Path) -> None:
    records = [{'frame': {'image_id': 'A'}, 'error': 'boom'}]
    assert width_rows(_write(tmp_path / 'r.jsonl', records)) == []


def _rows(tmp_path: Path, sigmas: list[float], *, texp: float = 1.0) -> list[dict[str, Any]]:
    """Return width rows of one star per frame.

    Parameters:
        tmp_path: A directory for the records.
        sigmas: The stars' sigmas.
        texp: Exposure of every frame.

    Returns:
        The rows.
    """
    records = [_width_record(f'F{k}', texp, stars=[_width_star(s)]) for k, s in enumerate(sigmas)]
    return width_rows(_write(tmp_path / 'r.jsonl', records))


def test_the_width_is_the_median_sigma(tmp_path: Path) -> None:
    summary = width_summary(_rows(tmp_path, [1.0, 1.2, 1.4, 5.0]))
    assert summary['spacecraft 1 camera NAC: all']['sigma_median'] == pytest.approx(1.3)


def test_the_width_counts_stars_and_frames(tmp_path: Path) -> None:
    summary = width_summary(_rows(tmp_path, [1.0, 1.2, 1.4]))
    group = summary['spacecraft 1 camera NAC: all']
    assert (group['n_stars'], group['n_frames']) == (3, 3)


def test_a_group_of_two_stars_is_left_out(tmp_path: Path) -> None:
    assert width_summary(_rows(tmp_path, [1.0, 1.2])) == {}


def test_a_smeared_star_is_left_out_of_the_width(tmp_path: Path) -> None:
    records = [
        _width_record('A', 1.0, stars=[_width_star(1.0), _width_star(1.2), _width_star(1.4)]),
        _width_record('B', 1.0, stars=[_width_star(9.0, smear=2.0)]),
    ]
    summary = width_summary(width_rows(_write(tmp_path / 'r.jsonl', records)))
    assert summary['spacecraft 1 camera NAC: all']['n_stars'] == 3


def test_one_frame_gives_no_frame_error(tmp_path: Path) -> None:
    """Stars of a single frame say nothing about the spread between frames."""
    records = [_width_record('A', 1.0, stars=[_width_star(s) for s in (1.0, 1.2, 1.4)])]
    group = width_summary(width_rows(_write(tmp_path / 'r.jsonl', records)))[
        'spacecraft 1 camera NAC: all'
    ]
    assert group['frame_sigma_median_error'] is None


def test_the_errors_do_not_depend_on_record_order(tmp_path: Path) -> None:
    """The same measurements written in another order give the same bootstrap errors."""
    sigmas = [1.0, 1.3, 1.1, 1.7, 1.2, 1.5]
    (tmp_path / 'f').mkdir()
    (tmp_path / 'b').mkdir()
    forward = width_summary(_rows(tmp_path / 'f', sigmas))['spacecraft 1 camera NAC: all']
    backward = width_summary(_rows(tmp_path / 'b', sigmas[::-1]))['spacecraft 1 camera NAC: all']
    assert (forward['sigma_median_error'], forward['frame_sigma_median_error']) == (
        backward['sigma_median_error'],
        backward['frame_sigma_median_error'],
    )


def test_a_star_smeared_to_the_cutoff_is_kept_and_one_past_it_is_left_out(tmp_path: Path) -> None:
    """The summary keeps a star smeared exactly the cutoff and leaves out one smeared more."""
    records = [
        _width_record('A', 1.0, stars=[_width_star(1.0), _width_star(1.2), _width_star(1.4)]),
        _width_record('B', 1.0, stars=[_width_star(1.3, smear=PSF_MAX_SMEAR_PX)]),
        _width_record('C', 1.0, stars=[_width_star(9.0, smear=0.75)]),
    ]
    summary = width_summary(width_rows(_write(tmp_path / 'r.jsonl', records)))
    assert summary['spacecraft 1 camera NAC: all']['n_stars'] == 4


def test_the_long_exposure_subset_holds_only_long_frames(tmp_path: Path) -> None:
    records = [
        _width_record('A', 1.0, stars=[_width_star(1.0)]),
        *[_width_record(f'L{k}', 10.0, stars=[_width_star(1.5)]) for k in range(3)],
    ]
    summary = width_summary(width_rows(_write(tmp_path / 'r.jsonl', records)))
    assert summary['spacecraft 1 camera NAC: long exposures']['sigma_median'] == 1.5


def test_the_frame_median_is_not_led_by_a_frame_with_many_stars(tmp_path: Path) -> None:
    records = [
        _width_record('A', 1.0, stars=[_width_star(2.0) for _ in range(5)]),
        _width_record('B', 1.0, stars=[_width_star(1.0)]),
        _width_record('C', 1.0, stars=[_width_star(1.2)]),
    ]
    group = width_summary(width_rows(_write(tmp_path / 'r.jsonl', records)))[
        'spacecraft 1 camera NAC: all'
    ]
    assert group['frame_sigma_median'] == pytest.approx(1.2)
    assert group['sigma_median'] == pytest.approx(2.0)


def test_the_trailed_subsets_split_at_the_trailed_exposure(tmp_path: Path) -> None:
    records = [
        *[_width_record(f'S{k}', 99.0, stars=[_width_star(1.0)]) for k in range(3)],
        *[_width_record(f'T{k}', 100.0, stars=[_width_star(1.5)]) for k in range(3)],
    ]
    summary = width_summary(width_rows(_write(tmp_path / 'r.jsonl', records)))
    assert summary['spacecraft 1 camera NAC: under trailed exposure']['sigma_median'] == 1.0
    assert summary['spacecraft 1 camera NAC: trailed exposures']['sigma_median'] == 1.5


def test_each_readout_mode_is_summarized_alone(tmp_path: Path) -> None:
    records = [
        *[_width_record(f'A{k}', 1.0, mode='1:1', stars=[_width_star(1.0)]) for k in range(3)],
        *[_width_record(f'B{k}', 1.0, mode='5:1', stars=[_width_star(1.4)]) for k in range(3)],
    ]
    summary = width_summary(width_rows(_write(tmp_path / 'r.jsonl', records)))
    assert summary['spacecraft 1 camera NAC: mode 1:1']['sigma_median'] == 1.0
    assert summary['spacecraft 1 camera NAC: mode 5:1']['sigma_median'] == 1.4


ELLIPTICAL = {
    'sigma_v': 0.6,
    'sigma_u': 1.0,
    'angle_deg': -20.0,
    'w': 0.2,
    'r0': 2.0,
    'n': 4.0,
}


def test_an_elliptical_kernel_carried_to_its_own_grid_keeps_its_sigmas() -> None:
    """An elliptical core carried to a grid of the same pixels keeps both sigmas."""
    carried = resampled_kernel(ELLIPTICAL, scale=1.0, bilinear=False).kernel
    assert (carried['sigma_u'], carried['sigma_v']) == pytest.approx((1.0, 0.6), abs=2e-3)


def test_an_elliptical_kernel_carried_to_its_own_grid_keeps_its_angle() -> None:
    """An elliptical core carried to a grid of the same pixels keeps its angle."""
    carried = resampled_kernel(ELLIPTICAL, scale=1.0, bilinear=False).kernel
    assert carried['angle_deg'] == pytest.approx(-20.0, abs=0.2)


def test_a_round_kernel_carries_no_angle() -> None:
    """A kernel with a round core comes back as it always did, without an angle."""
    carried = resampled_kernel(GAUSSIAN, scale=STRETCH, bilinear=False).kernel
    assert 'angle_deg' not in carried
