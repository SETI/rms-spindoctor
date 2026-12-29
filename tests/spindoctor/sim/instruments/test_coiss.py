"""The Cassini ISS instrument entries: each camera's PSF wing form and its values."""

import math
from typing import Any

import pytest

from spindoctor.sim.instruments.catalog import sim_instrument_names
from spindoctor.sim.instruments.resolvers import (
    has_surface_scale,
    resolve_filter_throughput,
    resolve_psf_kernel,
    resolve_sky_pixel_scale_arcsec,
    resolve_star_flux_zero_point,
)
from spindoctor.sim.instruments.schema import MoffatWing, PowerLawWing
from spindoctor.sim.instruments.sun_distance import (
    RATIO_BAND,
    camera_surface_star_ratio,
    surface_star_ratio,
)

# The narrow angle kernel fitted to the stacked profile of 300 real stars, with the formal
# errors of each value (util/star_photometry/cassini_nac_psf/summary.json, #1306).
_NAC_FIT_SIGMA_PX, _NAC_FIT_SIGMA_ERR_PX = 0.754, 0.032


_NAC_FIT_W, _NAC_FIT_W_ERR = 0.705, 0.045


_NAC_FIT_INDEX, _NAC_FIT_INDEX_ERR = 2.67, 0.05


_NAC_FIT_R_INNER_PX, _NAC_FIT_R_INNER_ERR_PX = 0.43, 0.05


_NAC_FIT_R_OUTER_PX, _NAC_FIT_R_OUTER_ERR_PX = 18.5, 1.8


@pytest.mark.parametrize('name', ['coiss_nac', 'coiss_calib_nac'])
def test_the_narrow_angle_kernel_has_a_power_law_wing(name: str) -> None:
    """Both narrow angle entries state the power-law wing."""
    kernel = resolve_psf_kernel(name)
    assert kernel is not None
    assert isinstance(kernel.wing, PowerLawWing)


def test_the_narrow_angle_core_is_its_fit_to_real_stars() -> None:
    """The narrow angle core and wing share are the fit's, within its errors."""
    kernel = resolve_psf_kernel('coiss_nac')
    assert kernel is not None
    assert kernel.sigma_v == pytest.approx(_NAC_FIT_SIGMA_PX, abs=_NAC_FIT_SIGMA_ERR_PX)
    assert kernel.sigma_u == kernel.sigma_v
    assert kernel.w == pytest.approx(_NAC_FIT_W, abs=_NAC_FIT_W_ERR)


def test_the_narrow_angle_wing_is_its_fit_to_real_stars() -> None:
    """The narrow angle wing's index and radii are the fit's, within its errors."""
    kernel = resolve_psf_kernel('coiss_nac')
    assert kernel is not None
    wing = kernel.wing
    assert isinstance(wing, PowerLawWing)
    assert wing.index == pytest.approx(_NAC_FIT_INDEX, abs=_NAC_FIT_INDEX_ERR)
    assert wing.r_inner == pytest.approx(_NAC_FIT_R_INNER_PX, abs=_NAC_FIT_R_INNER_ERR_PX)
    assert wing.r_outer == pytest.approx(_NAC_FIT_R_OUTER_PX, abs=_NAC_FIT_R_OUTER_ERR_PX)


# The wide angle kernel fitted to the stacked profile of 418 real stars on 206 CL1+CL2 frames,
# with the formal errors of each value (#1489).
_WAC_FIT = {'sigma': (0.882, 0.038), 'w': (0.602, 0.076), 'r0': (1.211, 0.136), 'n': (3.998, 0.095)}


@pytest.mark.parametrize('name', ['coiss_wac', 'coiss_calib_wac'])
def test_the_wide_angle_kernel_is_its_fit_to_real_stars(name: str) -> None:
    """Both wide angle entries state the Moffat kernel fitted to the stars, within its errors."""
    kernel = resolve_psf_kernel(name)
    assert kernel is not None
    wing = kernel.wing
    assert isinstance(wing, MoffatWing)
    assert kernel.sigma_v == pytest.approx(_WAC_FIT['sigma'][0], abs=_WAC_FIT['sigma'][1])
    assert kernel.w == pytest.approx(_WAC_FIT['w'][0], abs=_WAC_FIT['w'][1])
    assert wing.r0 == pytest.approx(_WAC_FIT['r0'][0], abs=_WAC_FIT['r0'][1])
    assert wing.n == pytest.approx(_WAC_FIT['n'][0], abs=_WAC_FIT['n'][1])


@pytest.mark.parametrize(
    'name', [n for n in sim_instrument_names() if has_surface_scale(n, detector_model='ccd')]
)
def test_a_sun_scaled_camera_holds_its_table_and_zero_point_within_the_band(name: str) -> None:
    """A CCD camera's table rate and its star zero point give the same surface to the band.

    A vidicon camera states its DN scale instead of an electron rate, so the check is for the
    cameras whose filter table states a reference Sun distance.
    """
    assert abs(camera_surface_star_ratio(name) - 1.0) <= RATIO_BAND


def _agreeing_ratio_inputs() -> dict[str, Any]:
    """The narrow angle camera's table, zero point, and plate scale, with the reference
    distance that makes the two agree exactly."""
    zero_point, _ = resolve_star_flux_zero_point('coiss_nac')
    inputs: dict[str, Any] = {
        'throughput_e_per_s_per_if': resolve_filter_throughput('coiss_nac', 'CL1+CL2'),
        'reference_sun_distance_au': 1.0,
        'zero_point_e_per_s': zero_point,
        'pixel_scale_arcsec': resolve_sky_pixel_scale_arcsec('coiss_nac'),
    }
    inputs['reference_sun_distance_au'] = 1.0 / math.sqrt(surface_star_ratio(**inputs))
    return inputs


def test_a_table_that_agrees_with_its_zero_point_is_inside_the_band() -> None:
    """The agreeing inputs give a ratio of 1."""
    assert surface_star_ratio(**_agreeing_ratio_inputs()) == pytest.approx(1.0)


@pytest.mark.parametrize(
    ('key', 'factor'),
    [
        ('throughput_e_per_s_per_if', 1.4),
        ('zero_point_e_per_s', 10.0 ** (0.4 * 0.35)),
        ('zero_point_e_per_s', 10.0 ** (-0.4 * 0.3)),
        ('reference_sun_distance_au', 1.15),
    ],
    ids=['table-40-percent', 'zero-point-plus-0.35-mag', 'zero-point-minus-0.3-mag', 'distance-15'],
)
def test_a_changed_table_zero_point_or_distance_leaves_the_band(key: str, factor: float) -> None:
    """The band catches a 40 percent table error, a zero point 0.3 mag fainter, one 0.35 mag
    brighter, and a 15 percent reference distance error.

    A zero point 0.3 mag brighter moves the ratio to 0.76, inside the band's 0.75 edge.
    """
    inputs = _agreeing_ratio_inputs()
    inputs[key] *= factor
    assert abs(surface_star_ratio(**inputs) - 1.0) > RATIO_BAND
