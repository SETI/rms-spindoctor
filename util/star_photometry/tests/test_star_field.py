"""Unit tests for the image-side star-field measurements and the PSF kernel fit."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
import scipy.optimize
from util.star_photometry.star_field import (
    StarCutout,
    _without_outliers,
    as_psf_kernel,
    clipped_mean,
    fit_kernel_star,
    fit_psf_kernel,
    kernel_star_image,
    noise_sigma,
)

from spindoctor.sim.render.optics.psf import apply_psf
from spindoctor.sim.render.radiance.stars import CoreBroadening, render_stars
from spindoctor.sim.render.stages import RenderGrid
from spindoctor.sim.scene.truth import Star

# A kernel of the simulator's form, narrow enough that pixel sampling matters.
KERNEL = {'sigma_v': 0.45, 'sigma_u': 0.45, 'w': 0.2, 'r0': 2.0, 'n': 5.0}
TRUNCATION_PX = 8
OVERSAMPLE = 4
SIZE = 21


def _stars(
    kernel: dict[str, float],
    *,
    flux: float,
    gain_e_per_dn: float,
    seed: int,
    hit_dn: float = 0.0,
) -> list[StarCutout]:
    """Return eight noisy stars drawn with a kernel, each near the middle of its cutout.

    Each star's electrons take shot noise at the gain, and the sky of 5 DN takes noise
    of 1 DN.

    Parameters:
        kernel: The kernel the stars are drawn with.
        flux: Each star's flux, in DN.
        gain_e_per_dn: Electrons per DN.
        seed: The seed of the star positions and the noise.
        hit_dn: A hit of this many DN is added 4 px below each star's center.

    Returns:
        The cutouts, each starting its fit at the whole pixel nearest its star.
    """
    rng = np.random.default_rng(seed)
    cutouts = []
    for _ in range(8):
        center_v, center_u = 10.0 + rng.uniform(-0.5, 0.5, size=2)
        star = flux * kernel_star_image(
            kernel, SIZE, center_v, center_u, truncation_px=TRUNCATION_PX
        )
        image = rng.poisson(star * gain_e_per_dn) / gain_e_per_dn
        image = image + 5.0 + rng.normal(0.0, 1.0, star.shape)
        image[round(center_v) + 4, round(center_u)] += hit_dn
        cutouts.append(
            StarCutout(
                image=image,
                valid=np.ones(image.shape, dtype=bool),
                v=round(center_v),
                u=round(center_u),
                sky_var=1.0,
                gain_e_per_dn=gain_e_per_dn,
            )
        )
    return cutouts


def test_a_kernel_star_is_the_simulators_render() -> None:
    """A star drawn for the fit equals the simulator's render of a star at that place.

    The star sits between render-grid points, where the simulator shares its light
    between the four around it, then blurs the plane with the kernel and averages each
    block of render-grid points into one detector pixel.
    """
    # The simulator's star position is a detector pixel corner coordinate.
    corner_v, corner_u = 10.37, 9.81
    plane = np.zeros((SIZE * OVERSAMPLE, SIZE * OVERSAMPLE))
    render_stars(
        plane,
        [Star(name='S', v=corner_v, u=corner_u, vmag=0.0)],
        0.0,
        shift_u=0.0,
        zero_point=1.0,
        exposure_sec=1.0,
        psf_sigma=1.0,
        grid=RenderGrid((SIZE, SIZE), OVERSAMPLE),
    )
    apply_psf(
        np.zeros_like(plane),
        plane,
        kernel=as_psf_kernel(KERNEL),
        truncation_px=TRUNCATION_PX,
        grid=RenderGrid((SIZE, SIZE), OVERSAMPLE),
    )
    rendered = plane.reshape(SIZE, OVERSAMPLE, SIZE, OVERSAMPLE).mean(axis=(1, 3))
    # The center of array element [i, j] is the pixel corner coordinate (i + 0.5, j + 0.5).
    drawn = kernel_star_image(
        KERNEL,
        SIZE,
        corner_v - 0.5,
        corner_u - 0.5,
        truncation_px=TRUNCATION_PX,
        oversample=OVERSAMPLE,
    )
    np.testing.assert_allclose(drawn, rendered, rtol=0.0, atol=1e-12)


def test_a_broadened_kernel_star_is_the_simulators_render() -> None:
    """A broadened star drawn for the fit equals the simulator's render of a broadened star.

    The simulator spreads the deposit with the Gaussian before the kernel acts, so the kernel's
    core and wing both convolve it.  The broadening here has a variance of 1 px squared.
    """
    corner_v, corner_u = 10.37, 9.81
    plane = np.zeros((SIZE * OVERSAMPLE, SIZE * OVERSAMPLE))
    grid = RenderGrid((SIZE, SIZE), OVERSAMPLE)
    render_stars(
        plane,
        [Star(name='S', v=corner_v, u=corner_u, vmag=0.0)],
        0.0,
        shift_u=0.0,
        zero_point=1.0,
        exposure_sec=1.0,
        psf_sigma=1.0,
        grid=grid,
        broadening=CoreBroadening(peak_dn_per_flux=1.0, onset_peak_dn=0.0, slope_px2_per_dn=1.0),
    )
    apply_psf(
        np.zeros_like(plane),
        plane,
        kernel=as_psf_kernel(KERNEL),
        truncation_px=TRUNCATION_PX,
        grid=grid,
    )
    rendered = plane.reshape(SIZE, OVERSAMPLE, SIZE, OVERSAMPLE).mean(axis=(1, 3))
    drawn = kernel_star_image(
        KERNEL,
        SIZE,
        corner_v - 0.5,
        corner_u - 0.5,
        truncation_px=TRUNCATION_PX,
        oversample=OVERSAMPLE,
        broadening_variance_px2=1.0,
    )
    np.testing.assert_allclose(drawn, rendered, rtol=0.0, atol=1e-4 * float(rendered.max()))


def test_a_kernel_star_keeps_the_light_at_the_edge_of_its_response() -> None:
    """A star whose response edge falls between detector pixels still sums to 1."""
    image = kernel_star_image(KERNEL, 10, 4.5, 4.5, truncation_px=1, oversample=4)
    assert image.sum() == pytest.approx(1.0, abs=1e-9)


def test_the_fit_recovers_a_planted_kernel() -> None:
    """Noisy stars drawn with a known core and wing give that core and wing back."""
    cutouts = _stars(KERNEL, flux=4000.0, gain_e_per_dn=1.0e9, seed=1258)
    fit = fit_psf_kernel(
        cutouts, r0=2.0, n=5.0, start_sigma=0.7, start_w=0.05, truncation_px=TRUNCATION_PX
    )
    assert fit.kernel['sigma_v'] == pytest.approx(KERNEL['sigma_v'], abs=0.01)
    assert fit.kernel['w'] == pytest.approx(KERNEL['w'], abs=0.01)


def test_a_fit_with_no_spare_pixels_is_refused() -> None:
    """Stars with no more valid pixels than free parameters cannot give a chi-square."""
    cutouts = _stars(KERNEL, flux=4000.0, gain_e_per_dn=1.0e9, seed=1258)[:1]
    keep = np.zeros(cutouts[0].valid.shape, dtype=bool)
    keep.flat[:6] = True
    cutouts[0].valid[:] = keep
    with pytest.raises(ValueError, match='cannot constrain 6 free parameters'):
        fit_psf_kernel(
            cutouts, r0=2.0, n=5.0, start_sigma=0.7, start_w=0.05, truncation_px=TRUNCATION_PX
        )


def test_a_fit_with_no_stars_is_refused_before_it_starts() -> None:
    """With no stars the fit says so, rather than failing to join an empty list."""
    with pytest.raises(ValueError, match='no stars to fit'):
        fit_psf_kernel(
            [], r0=2.0, n=5.0, start_sigma=0.7, start_w=0.05, truncation_px=TRUNCATION_PX
        )


def test_a_fit_with_every_pixel_invalid_is_refused_before_it_starts() -> None:
    """Stars with no valid pixel give no residuals, which the fit refuses up front."""
    cutouts = _stars(KERNEL, flux=4000.0, gain_e_per_dn=1.0e9, seed=1258)
    for cutout in cutouts:
        cutout.valid[:] = False
    with pytest.raises(ValueError, match='no valid pixels to fit'):
        fit_psf_kernel(
            cutouts, r0=2.0, n=5.0, start_sigma=0.7, start_w=0.05, truncation_px=TRUNCATION_PX
        )


def test_a_fit_with_one_star_wholly_invalid_names_it() -> None:
    """A star with no valid pixel among valid ones is refused by its place in the list."""
    cutouts = _stars(KERNEL, flux=4000.0, gain_e_per_dn=1.0e9, seed=1258)
    cutouts[3].valid[:] = False
    with pytest.raises(ValueError, match='cutout 3 of 8 has no valid pixels to fit'):
        fit_psf_kernel(
            cutouts, r0=2.0, n=5.0, start_sigma=0.7, start_w=0.05, truncation_px=TRUNCATION_PX
        )


def test_a_star_fit_stopped_before_it_converges_says_so(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A star's center fit that reaches its evaluation limit is marked unconverged."""
    real = scipy.optimize.least_squares

    def limited(*args: Any, **kwargs: Any) -> scipy.optimize.OptimizeResult:
        return real(*args, **{**kwargs, 'max_nfev': 1})

    monkeypatch.setattr(scipy.optimize, 'least_squares', limited)
    cutout = _stars(KERNEL, flux=4000.0, gain_e_per_dn=1.0e9, seed=1258)[0]
    assert not fit_kernel_star(cutout, KERNEL, truncation_px=TRUNCATION_PX).converged


def test_a_star_whose_fit_stops_keeps_its_pixels(monkeypatch: pytest.MonkeyPatch) -> None:
    """Outliers are not judged from a center fit that stopped at its evaluation limit."""
    real = scipy.optimize.least_squares

    def limited(*args: Any, **kwargs: Any) -> scipy.optimize.OptimizeResult:
        return real(*args, **{**kwargs, 'max_nfev': 1})

    monkeypatch.setattr(scipy.optimize, 'least_squares', limited)
    cutout = _stars(KERNEL, flux=4000.0, gain_e_per_dn=1.0e9, seed=1258, hit_dn=500.0)[0]
    cleaned = _without_outliers(cutout, KERNEL, truncation_px=TRUNCATION_PX, oversample=OVERSAMPLE)
    assert np.array_equal(cleaned.valid, cutout.valid)


def test_a_kernel_fit_whose_star_fit_stops_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """A star whose center fit with the fitted kernel stops at its limit fails the fit."""
    kernel_solves = []
    real = scipy.optimize.least_squares

    def limited(*args: Any, **kwargs: Any) -> scipy.optimize.OptimizeResult:
        if 'diff_step' in kwargs:  # One of the two kernel fits.
            kernel_solves.append(1)
            return real(*args, **kwargs)
        if len(kernel_solves) == 2:  # Every star fit from the second kernel fit on.
            kwargs['max_nfev'] = 1
        return real(*args, **kwargs)

    monkeypatch.setattr(scipy.optimize, 'least_squares', limited)
    cutouts = _stars(KERNEL, flux=4000.0, gain_e_per_dn=1.0e9, seed=1258)
    with pytest.raises(RuntimeError, match='the center fit of cutout 0 of 8 did not converge'):
        fit_psf_kernel(
            cutouts, r0=2.0, n=5.0, start_sigma=0.7, start_w=0.05, truncation_px=TRUNCATION_PX
        )


@pytest.mark.parametrize(
    'stopped', [pytest.param(0, id='first fit'), pytest.param(1, id='second fit')]
)
def test_a_fit_stopped_before_it_converges_is_refused(
    stopped: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fit that reaches its evaluation limit raises, whichever of the two fits it is."""
    solves = []
    real = scipy.optimize.least_squares

    def limited(*args: Any, **kwargs: Any) -> scipy.optimize.OptimizeResult:
        if 'diff_step' not in kwargs:  # A star's own fit, not one of the two kernel fits.
            return real(*args, **kwargs)
        solves.append(1)
        if len(solves) == stopped + 1:
            # One evaluation, from a start far enough from the answer to need more.
            args = (args[0], np.array([1.5, 0.5]), *args[2:])
            kwargs['max_nfev'] = 1
        return real(*args, **kwargs)

    monkeypatch.setattr(scipy.optimize, 'least_squares', limited)
    cutouts = _stars(KERNEL, flux=4000.0, gain_e_per_dn=1.0e9, seed=1258)
    with pytest.raises(RuntimeError, match='the kernel fit did not converge'):
        fit_psf_kernel(
            cutouts, r0=2.0, n=5.0, start_sigma=0.7, start_w=0.05, truncation_px=TRUNCATION_PX
        )


def test_a_kernel_that_does_not_move_the_residuals_has_no_formal_error() -> None:
    """With a zero truncation every kernel renders alike, so no uncertainty is defined."""
    cutouts = _stars(KERNEL, flux=4000.0, gain_e_per_dn=1.0e9, seed=1258)
    fit = fit_psf_kernel(cutouts, r0=2.0, n=5.0, start_sigma=0.7, start_w=0.05, truncation_px=0)
    assert np.isnan(fit.sigma_err)
    assert np.isnan(fit.w_err)


def test_the_fit_weights_each_pixel_by_its_shot_noise() -> None:
    """Stars whose shot noise outweighs the sky's fit to a reduced chi-square near 1."""
    cutouts = _stars(KERNEL, flux=4000.0, gain_e_per_dn=1.0, seed=1259)
    fit = fit_psf_kernel(
        cutouts, r0=2.0, n=5.0, start_sigma=0.7, start_w=0.05, truncation_px=TRUNCATION_PX
    )
    assert fit.reduced_chi2 == pytest.approx(1.0, abs=0.1)


def test_the_fit_leaves_out_hits() -> None:
    """A hit beside each star is left out with its neighbors, and the fit ignores it."""
    cutouts = _stars(KERNEL, flux=4000.0, gain_e_per_dn=1.0e9, seed=1258, hit_dn=200.0)
    fit = fit_psf_kernel(
        cutouts, r0=2.0, n=5.0, start_sigma=0.7, start_w=0.05, truncation_px=TRUNCATION_PX
    )
    # Each hit goes with the four pixels beside it.
    assert fit.outlier_pixels == 8 * 5
    # A hit left in the final fit raises its reduced chi-square far above 1.
    assert fit.reduced_chi2 == pytest.approx(1.0, abs=0.1)


def test_the_fit_does_not_spread_from_an_invalid_hit() -> None:
    """A hit on a pixel already left out takes none of its neighbors with it."""
    cutouts = _stars(KERNEL, flux=4000.0, gain_e_per_dn=1.0e9, seed=1258, hit_dn=200.0)
    for cutout in cutouts:
        cutout.valid[round(cutout.v) + 4, round(cutout.u)] = False
    fit = fit_psf_kernel(
        cutouts, r0=2.0, n=5.0, start_sigma=0.7, start_w=0.05, truncation_px=TRUNCATION_PX
    )
    assert fit.outlier_pixels == 0


@pytest.mark.parametrize(
    'gain_e_per_dn', [pytest.param(1.0e9, id='sky noise'), pytest.param(1.0, id='shot noise')]
)
def test_the_fit_keeps_a_wing_its_kernel_misses(gain_e_per_dn: float) -> None:
    """A broad wing the fixed wing form cannot follow is misfit, but none of it is lost.

    The stars are bright, so a cut against the model alone would take the wing for hits.
    Where shot noise outweighs the sky's, a cut against the model's shot noise alone
    would too.
    """
    broad = {'sigma_v': 0.45, 'sigma_u': 0.45, 'w': 0.25, 'r0': 3.0, 'n': 3.0}
    cutouts = _stars(broad, flux=5000.0, gain_e_per_dn=gain_e_per_dn, seed=1260)
    fit = fit_psf_kernel(
        cutouts, r0=2.0, n=5.0, start_sigma=0.7, start_w=0.05, truncation_px=TRUNCATION_PX
    )
    assert fit.outlier_pixels == 0


#: The distinct values of an image whose step is one unit.
UNIT_LEVELS = np.arange(0.0, 256.0)


def test_noise_floor_ignores_a_clipped_outlier() -> None:
    """A single-level background with one bright outlier takes the image's one-unit step.

    The clipping rejects the 100-unit pixel and keeps only zeros, whose standard deviation is
    0, so the quantization floor sets the noise.  The gap to the rejected outlier is 100
    units, and the image's values are one unit apart.
    """
    values = np.zeros(1000)
    values[0] = 100.0
    assert noise_sigma(values, levels=UNIT_LEVELS) == pytest.approx(1.0 / math.sqrt(12.0))


def test_noise_floor_step_comes_from_the_image_for_a_sparse_background() -> None:
    """A kept background whose values are 3 units apart takes the image's one-unit step.

    A sky annulus crossing the edge of the data holds 339 zeros and one 3, which the clipping
    keeps, and a neighboring source at 9-17 units, which it rejects.
    """
    counts = {0.0: 339, 3.0: 1, 9.0: 3, 11.0: 10, 12.0: 10, 13.0: 21, 14.0: 3, 15.0: 4}
    counts |= {16.0: 5, 17.0: 1}
    values = np.repeat(list(counts), list(counts.values()))
    assert noise_sigma(values, levels=UNIT_LEVELS) == pytest.approx(1.0 / math.sqrt(12.0))


def test_noise_floor_step_is_the_images_step_at_the_background() -> None:
    """An image decoded through a lookup table takes its step at the background's level.

    The image's values are one unit apart below 20 and three apart from 20 up, and the
    background sits at 23, so the step is three units, not one.
    """
    levels = np.concatenate([np.arange(0.0, 20.0), np.arange(20.0, 200.0, 3.0)])
    values = np.full(1000, 23.0)
    values[0] = 26.0
    assert noise_sigma(values, levels=levels) == pytest.approx(3.0 / math.sqrt(12.0))


def test_clipped_mean_of_an_integer_sky_is_between_its_levels() -> None:
    """Sixty 10s, forty 11s, and three bright outliers give a sky of 10.4."""
    values = np.array([10.0] * 60 + [11.0] * 40 + [500.0] * 3)
    assert clipped_mean(values, levels=np.unique(values)) == pytest.approx(10.4)


def test_clipped_mean_keeps_the_level_next_to_the_sky() -> None:
    """Ninety-five 10s and five 11s give a sky of 10.05, not 10."""
    values = np.array([10.0] * 95 + [11.0] * 5)
    assert clipped_mean(values, levels=np.unique(values)) == pytest.approx(10.05)
