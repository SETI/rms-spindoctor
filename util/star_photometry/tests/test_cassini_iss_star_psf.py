"""Unit tests for the Cassini NAC star PSF wing measurement."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from util.star_photometry.cassini_iss_star_psf import (
    HALF_PX,
    ISOLATION_DMAG,
    ISOLATION_PX,
    RING_RADII_PX,
    StarProfile,
    _star_reason,
    fit_kernel_to_stack,
    model_curves,
    registration_widening,
    stack_profiles,
    star_profile,
    wing_level_and_slope,
)
from util.star_photometry.star_field import kernel_star_image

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


def _profile(dv: float, du: float, *, fix_dv: float = 0.0) -> StarProfile:
    """Measure a noise-free star at 500 + (dv, du) recorded ``fix_dv`` off its center."""
    true_v, true_u = 500.0 + dv, 500.0 + du
    star = _star(true_v + fix_dv, true_u)
    # The cutout is centered on the recorded place's nearest pixel, as the program cuts it.
    cutout = _cutout(true_v - round(star['v']) + HALF_PX, true_u - round(star['u']) + HALF_PX)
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


@pytest.mark.parametrize(
    ('fields', 'reason'),
    [
        ({'_snr2r': 50.0}, 'low_snr'),
        ({'smear_px': 0.6}, 'smear_over_limit'),
        ({'raw_max': 3000.0}, 'near_saturation'),
        ({'v': HALF_PX - 1.0}, 'near_edge'),
        ({'blended': True}, 'blended'),
    ],
)
def test_star_reasons(fields: dict[str, Any], reason: str) -> None:
    """Each cut leaves a star out with its own reason."""
    star = _star(500.0, 500.0)
    star.update(fields)
    assert _star_reason(star, [star], 1024) == reason


def test_a_bright_neighbor_leaves_a_star_out() -> None:
    """A neighbor within the isolation radius and under the magnitude margin counts."""
    star = _star(500.0, 500.0)
    other = _star(500.0, 500.0 + ISOLATION_PX - 1.0, index=1, vmag=9.0 + ISOLATION_DMAG - 0.1)
    assert _star_reason(star, [star, other], 1024) == 'neighbor'


def test_a_faint_neighbor_is_ignored() -> None:
    """A neighbor fainter than the magnitude margin leaves the star in."""
    star = _star(500.0, 500.0)
    other = _star(500.0, 500.0 + ISOLATION_PX - 1.0, index=1, vmag=9.0 + ISOLATION_DMAG)
    assert _star_reason(star, [star, other], 1024) == ''


def test_registration_error_widens_kernel_stars() -> None:
    """Measuring about centers displaced by 1 px raises a kernel star's EE80."""
    profiles = [_profile(0.3, -0.2)]
    _, at_center = registration_widening(KERNEL, profiles, 0.0, truncation_px=TRUNCATION_PX)
    _, displaced = registration_widening(KERNEL, profiles, 1.0, truncation_px=TRUNCATION_PX)
    assert displaced > at_center + 0.1


def test_the_stack_fit_recovers_a_planted_kernel() -> None:
    """Stars drawn with a kernel fit back to that kernel's wing fraction."""
    profiles = [_profile(dv, du) for dv, du in ((0.3, -0.2), (-0.1, 0.4), (0.0, 0.1))]
    profiles = [StarProfile(**{**p.__dict__, 'image_id': f'N{k}'}) for k, p in enumerate(profiles)]
    stack, w_ee, w_rings = stack_profiles(profiles, n_boot=4)
    stack.ee_err = np.full_like(stack.ee, 1e-4)
    stack.rings_err = np.abs(stack.rings) * 1e-3 + 1e-9
    start = {'sigma_v': 0.6, 'sigma_u': 0.6, 'w': 0.2, 'r0': 4.0, 'n': 3.5}
    kernel, _, _ = fit_kernel_to_stack(
        profiles, stack, w_ee, w_rings, start=start, truncation_px=TRUNCATION_PX
    )
    assert kernel['w'] == pytest.approx(KERNEL['w'], abs=0.01)


def test_one_frame_gives_no_bootstrap_error() -> None:
    """Stars of a single frame cannot give a frame-bootstrap uncertainty."""
    profiles = [_profile(0.3, -0.2), _profile(-0.1, 0.4)]
    with pytest.raises(ValueError, match='1 frames and 4 resamples cannot give a bootstrap error'):
        stack_profiles(profiles, n_boot=4)
