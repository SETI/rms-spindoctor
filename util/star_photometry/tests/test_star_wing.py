"""Unit tests for the measurement of a star's encircled light and PSF wing."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pytest
import scipy.ndimage
from util.star_photometry.star_field import (
    QUANTIZATION_VARIANCE_DN2,
    fit_kernel_star,
    kernel_star_image,
)
from util.star_photometry.star_wing import (
    HALF_PX,
    MIN_BOOTSTRAP,
    RING_RADII_PX,
    SKY_INNER_PX,
    SKY_OUTER_PX,
    StarProfile,
    _replace_outliers,
    _sky,
    finite_or_none,
    fit_kernel_to_stack,
    model_curves,
    registration_widening,
    ring_axis_floor,
    stack_profiles,
    star_profile,
    wing_level_and_slope,
)

# A kernel of the simulator's form with a wing wide enough to measure beyond 4 px, truncated
# inside the sky annulus so that a star's sky is exactly the flat sky under it.
KERNEL = {'sigma_v': 0.7, 'sigma_u': 0.7, 'w': 0.12, 'r0': 3.0, 'n': 4.0}
TRUNCATION_PX = 16
SIZE = 2 * HALF_PX + 1
GAIN = 12.0
SKY_DN = 100.0


def _cutout(center_v: float, center_u: float, *, flux: float = 1.0e5) -> np.ndarray:
    """Return a noise-free star of the test kernel on a flat sky."""
    star = kernel_star_image(KERNEL, SIZE, center_v, center_u, truncation_px=TRUNCATION_PX)
    image: np.ndarray = flux * star + SKY_DN
    return image


def test_a_broadened_star_is_the_kernel_convolved_with_the_spread() -> None:
    """The spread convolves the whole kernel, core and wing: a Gaussian filter of the star."""
    center = float(HALF_PX)
    bare = kernel_star_image(KERNEL, SIZE, center, center, truncation_px=TRUNCATION_PX)
    spread = kernel_star_image(
        KERNEL, SIZE, center, center, truncation_px=TRUNCATION_PX, broadening_variance_px2=4.0
    )
    expected = scipy.ndimage.gaussian_filter(bare, 2.0, truncate=4.0, mode='constant')
    assert float(np.abs(spread - expected).max()) < 0.02 * float(bare.max())


def test_a_broadened_star_keeps_its_light_and_loses_its_peak() -> None:
    """The spread conserves the star's flux while it lowers the peak."""
    center = float(HALF_PX)
    spread = kernel_star_image(
        KERNEL, SIZE, center, center, truncation_px=TRUNCATION_PX, broadening_variance_px2=1.0
    )
    bare = kernel_star_image(KERNEL, SIZE, center, center, truncation_px=TRUNCATION_PX)
    assert float(spread.sum()) == pytest.approx(float(bare.sum()), rel=1e-3)
    assert float(spread.max()) < 0.7 * float(bare.max())


def test_a_broadened_star_keeps_its_light_past_the_edge_of_its_response() -> None:
    """A spread wider than the kernel's cutout carries light past it, and the image keeps it."""
    image = kernel_star_image(
        KERNEL, SIZE, 6.5, 6.5, truncation_px=1, oversample=4, broadening_variance_px2=4.0
    )
    # The image samples the response by linear interpolation, which sets the 1e-3.
    assert float(image.sum()) == pytest.approx(1.0, abs=2e-3)


def _star(v: float, u: float) -> dict[str, Any]:
    """Return the fields of a star record that a profile reads."""
    return {'index': 0, 'vmag': 9.0, 'v': v, 'u': u}


def _profile(
    dv: float,
    du: float,
    *,
    fix_dv: float = 0.0,
    hit: tuple[int, int] | None = None,
    amplitude: float = 500.0,
) -> StarProfile:
    """Measure a noise-free star at 500 + (dv, du), recorded ``fix_dv`` off its center.

    ``hit`` is a cutout pixel raised by ``amplitude`` DN.
    """
    true_v, true_u = 500.0 + dv, 500.0 + du
    star = _star(true_v + fix_dv, true_u)
    # The cutout is centered on the recorded place's nearest pixel, as the program cuts it.
    cutout = _cutout(true_v - round(star['v']) + HALF_PX, true_u - round(star['u']) + HALF_PX)
    if hit is not None:
        cutout[hit] += amplitude
    profile = star_profile(
        cutout, star, image_id='N1', gain_e_per_dn=GAIN, kernel=KERNEL, truncation_px=TRUNCATION_PX
    )
    assert profile is not None
    return profile


def test_a_star_measures_as_its_kernel_model() -> None:
    """A star drawn with a kernel gives the curves of that kernel's model."""
    profile = _profile(0.3, -0.2)
    ee, rings = model_curves(
        KERNEL, profile.center_v, profile.center_u, truncation_px=TRUNCATION_PX
    )
    np.testing.assert_allclose(profile.ee, ee, rtol=1e-4)
    np.testing.assert_allclose(profile.rings, rings, rtol=1e-3, atol=1e-9)


def test_refitting_the_center_removes_a_planted_registration_error() -> None:
    """A star recorded 0.6 px off its center measures as wide as one recorded on it."""
    exact = _profile(0.3, -0.2)
    shifted = _profile(0.3, -0.2, fix_dv=0.6)
    assert shifted.ee80 == pytest.approx(exact.ee80, abs=0.01)


def test_the_recorded_place_widens_a_misregistered_star() -> None:
    """The same star measured at its recorded place, 0.6 px off, reads wider."""
    shifted = _profile(0.3, -0.2, fix_dv=0.6)
    assert shifted.ee80_fix > shifted.ee80 + 0.1


def test_wing_slope_of_a_power_law() -> None:
    """Rings falling as the cube of the radius give a wing index of 3."""
    _, slope = wing_level_and_slope(RING_RADII_PX**-3.0)
    assert slope == pytest.approx(3.0, abs=1e-9)


def test_a_hit_inside_the_center_fit_cutout_does_not_pull_the_center() -> None:
    """A 3000 DN hit 6 px from the star, inside the center fit's cutout, leaves its center."""
    clean = _profile(0.3, -0.2)
    hit = _profile(0.3, -0.2, hit=(HALF_PX + 6, HALF_PX + 1), amplitude=3000.0)
    assert hit.center_v == pytest.approx(clean.center_v, abs=0.01)
    assert hit.center_u == pytest.approx(clean.center_u, abs=0.01)


def test_a_star_whose_masked_refit_fails_is_left_out(monkeypatch: pytest.MonkeyPatch) -> None:
    """A second center fit that does not converge leaves the star out."""
    calls: list[int] = []
    real = fit_kernel_star

    def second_fails(*args: Any, **kwargs: Any) -> Any:
        """Return the real fit the first time and an unconverged one after."""
        calls.append(1)
        fit = real(*args, **kwargs)
        return fit if len(calls) == 1 else dataclasses.replace(fit, converged=False)

    monkeypatch.setattr('util.star_photometry.star_wing.fit_kernel_star', second_fails)
    cutout = _cutout(HALF_PX + 0.3, HALF_PX - 0.2)
    profile = star_profile(
        cutout,
        _star(HALF_PX + 0.3, HALF_PX - 0.2),
        image_id='N1',
        gain_e_per_dn=GAIN,
        kernel=KERNEL,
        truncation_px=TRUNCATION_PX,
    )
    assert profile is None


def test_a_hit_in_the_wing_is_replaced() -> None:
    """A 500 DN hit 10 px out goes with its four neighbors, and the rings stay the model's."""
    profile = _profile(0.3, -0.2, hit=(HALF_PX, HALF_PX + 10))
    _, rings = model_curves(KERNEL, profile.center_v, profile.center_u, truncation_px=TRUNCATION_PX)
    assert profile.n_replaced == 5
    np.testing.assert_allclose(profile.rings, rings, rtol=1e-3, atol=1e-9)


def test_sky_clip_ignores_contamination_that_inflates_the_std() -> None:
    """Two bright pixels in a 100/101 DN sky leave the variance at the sky's own 0.25 DN^2."""
    size = 2 * HALF_PX + 1
    image = np.full((size, size), 100.0)
    image[::2, :] = 101.0
    gv, gu = np.indices(image.shape, dtype=np.float64)
    radius = np.hypot(gv - HALF_PX, gu - HALF_PX)
    annulus = np.argwhere((radius >= SKY_INNER_PX) & (radius < SKY_OUTER_PX))
    assert len(annulus) > 2000
    image[tuple(annulus[0])] = 4000.0
    image[tuple(annulus[-1])] = 250.0
    everywhere = np.ones(image.shape, dtype=bool)
    _, variance, _ = _sky(image, float(HALF_PX), float(HALF_PX), valid=everywhere)
    assert variance == pytest.approx(0.25, abs=0.01)


def test_a_flat_sky_keeps_the_quantization_variance() -> None:
    """A sky that reads one DN level everywhere still has a positive pixel variance."""
    image = np.full((SIZE, SIZE), 100.0)
    everywhere = np.ones(image.shape, dtype=bool)
    _, variance, _ = _sky(image, float(HALF_PX), float(HALF_PX), valid=everywhere)
    assert variance == pytest.approx(QUANTIZATION_VARIANCE_DN2)


def test_a_pixel_on_the_reference_radius_is_not_replaced() -> None:
    """An outlier exactly 4 px from an integer center stays, since L(4) holds it."""
    model = kernel_star_image(KERNEL, SIZE, float(HALF_PX), float(HALF_PX), truncation_px=16)
    image = 1.0e5 * model
    image[HALF_PX, HALF_PX + 4] += 1.0e4
    _, replaced = _replace_outliers(
        image,
        1.0e5 * model,
        float(HALF_PX),
        float(HALF_PX),
        sky_var=1.0,
        gain_e_per_dn=GAIN,
        valid=np.ones(image.shape, dtype=bool),
    )
    assert not replaced.any()


def test_an_unusable_patch_takes_its_rings_level() -> None:
    """A patch outside the valid mask, too faint to stand out, leaves the rings as they were."""
    star = _star(500.3, 499.8)
    clean = _cutout(HALF_PX + 0.3, HALF_PX - 0.2)
    marked = clean.copy()
    patch = (slice(HALF_PX + 9, HALF_PX + 14), slice(HALF_PX - 2, HALF_PX + 3))
    marked[patch] -= 1.0
    valid = np.ones(marked.shape, dtype=bool)
    valid[patch] = False
    common = {'image_id': 'N1', 'gain_e_per_dn': GAIN, 'kernel': KERNEL}
    reference = star_profile(clean, star, truncation_px=TRUNCATION_PX, **common)
    masked = star_profile(marked, star, truncation_px=TRUNCATION_PX, valid=valid, **common)
    assert reference is not None
    assert masked is not None
    np.testing.assert_allclose(masked.rings, reference.rings, rtol=1e-3, atol=1e-9)


def test_an_undefined_diagnostic_serializes_as_null() -> None:
    """A NaN inside a summary becomes None, and a finite value is kept."""
    summary = finite_or_none({'slope': float('nan'), 'level': [1.5, float('inf')]})
    assert summary == {'slope': None, 'level': [1.5, None]}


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


def test_the_ring_axis_floor_comes_from_the_measured_uncertainties() -> None:
    """The floor is a tenth of the 5th percentile of the positive uncertainties."""
    stack, _w_ee, _w_rings = stack_profiles(_three_frames(), n_boot=MIN_BOOTSTRAP)
    stack.rings_err = np.array([0.0, 1e-3, 2e-3, 4e-3, 8e-3, float('nan')])
    assert ring_axis_floor(stack) == pytest.approx(np.percentile([1e-3, 2e-3, 4e-3, 8e-3], 5) / 10)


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
