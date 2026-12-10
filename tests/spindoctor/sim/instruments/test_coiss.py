"""The Cassini ISS instrument entries: each camera's PSF wing form and its values."""

import pytest

from spindoctor.sim.instruments.resolvers import resolve_psf_kernel
from spindoctor.sim.instruments.schema import MoffatWing, PowerLawWing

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


# The wide angle kernel fitted to the stacked profile of 120 real stars on 39 CL1+CL2 frames,
# with the bootstrap errors of each value (#883).
_WAC_FIT = {'sigma': (0.842, 0.032), 'w': (0.563, 0.107), 'r0': (1.369, 0.209), 'n': (4.196, 0.127)}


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
