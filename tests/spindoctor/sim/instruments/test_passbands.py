"""Unit tests for the simulated cameras' filter passbands."""

import dataclasses

import numpy as np
import pytest

from spindoctor.schema.errors import RuleError
from spindoctor.sim.instruments import passbands
from spindoctor.sim.instruments.passbands import (
    PASSBAND_DIR,
    effective_wavelength_nm,
    filter_psf_kernel,
    is_blocked_pair,
    solar_weighted_passband,
)
from spindoctor.sim.instruments.resolvers import (
    FilterCatalogError,
    cataloged_filters,
    resolve_psf_kernel,
)
from spindoctor.sim.instruments.schema import PowerLawWing


def test_a_scene_without_a_filter_takes_the_clear_combination() -> None:
    """A scene that names no filter reads the camera's clear combination."""
    assert solar_weighted_passband('coiss_nac', None).filter_name == 'CL1+CL2'


def test_the_clear_effective_wavelength_matches_the_camera_teams() -> None:
    """The narrow angle clear passband's solar-weighted mean wavelength is 651.1 nm.

    The camera team's calibration tables give 651.06 nm for the same combination.
    """
    passband = solar_weighted_passband('coiss_nac', 'CL1+CL2')
    effective = float(np.sum(passband.weight * passband.wavelength_nm))
    assert effective == pytest.approx(651.06, abs=0.1)


@pytest.mark.parametrize('camera', ['coiss_nac', 'coiss_wac'])
def test_every_cataloged_combination_has_a_passband(camera: str) -> None:
    """Each filter combination the camera catalogs has a column in its passband table.

    Parameters:
        camera: The camera entry.
    """
    header = (PASSBAND_DIR / f'{camera}.csv').read_text().split('\n', 1)[0].split(',')
    assert set(cataloged_filters(camera)) <= set(header)


def test_a_camera_without_passbands_is_refused() -> None:
    """A camera whose entry names no passband table raises, naming the camera."""
    with pytest.raises(FilterCatalogError, match="'vgiss_1_nac' has no passband table"):
        solar_weighted_passband('vgiss_1_nac', None)


def test_changing_a_passbands_wavelengths_leaves_the_next_lookup_alone() -> None:
    """A caller that changes the returned wavelengths in place does not change the table."""
    first = solar_weighted_passband('coiss_nac', 'CL1+CL2')
    original = first.wavelength_nm.copy()
    first.wavelength_nm[:] = 0.0
    second = solar_weighted_passband('coiss_nac', 'CL1+CL2')
    np.testing.assert_array_equal(second.wavelength_nm, original)


def test_the_effective_wavelength_is_the_weighted_mean_wavelength() -> None:
    """The narrow angle CL1+GRN passband's mean wavelength is 569 nm."""
    effective = solar_weighted_passband('coiss_nac', 'CL1+GRN').effective_wavelength_nm
    assert effective == pytest.approx(569.2, abs=0.1)


def test_the_clear_combination_takes_the_cameras_kernel_itself() -> None:
    """The anchor filter gives the camera's kernel object, not a rescaled copy."""
    assert filter_psf_kernel('coiss_nac', 'CL1+CL2') is resolve_psf_kernel('coiss_nac')


def test_no_filter_takes_the_cameras_kernel_itself() -> None:
    """A scene that sets no filter gets the camera's kernel object."""
    assert filter_psf_kernel('coiss_wac', None) is resolve_psf_kernel('coiss_wac')


def test_a_camera_without_a_kernel_has_none_through_any_filter() -> None:
    """A camera that states no kernel stays unblurred whatever the filter."""
    assert filter_psf_kernel('generic', None) is None


def test_an_infrared_narrow_angle_filter_widens_by_the_law() -> None:
    """IR2+IR3 (902 nm) has no kernel of its own, so its core and wing radius scale by the law.

    The law is s**2 = 0.27 + 0.73 * (wavelength / 651.06 nm)**2, giving 1.292 at 902 nm; the
    wing's share, index, and outer radius stay as they are.
    """
    base = resolve_psf_kernel('coiss_nac')
    kernel = filter_psf_kernel('coiss_nac', 'IR2+IR3')
    assert base is not None
    assert kernel is not None
    assert isinstance(base.wing, PowerLawWing)
    assert isinstance(kernel.wing, PowerLawWing)
    assert kernel.sigma_v / base.sigma_v == pytest.approx(1.292, abs=0.002)
    assert kernel.sigma_u / base.sigma_u == pytest.approx(1.292, abs=0.002)
    assert kernel.wing.r_inner / base.wing.r_inner == pytest.approx(1.292, abs=0.002)
    assert kernel.w == base.w
    assert kernel.wing.index == base.wing.index
    assert kernel.wing.r_outer == base.wing.r_outer


def test_a_measured_narrow_angle_filter_takes_its_own_kernel() -> None:
    """CL1+IR3, measured on 241 stars, takes the kernel that the catalog lists for it."""
    kernel = filter_psf_kernel('coiss_nac', 'CL1+IR3')
    assert kernel is not None
    assert kernel.sigma_v == pytest.approx(1.017)


def test_a_filter_is_read_as_the_catalog_spells_it() -> None:
    """A lower-case, spaced filter name finds the same kernel as the canonical one."""
    assert filter_psf_kernel('coiss_nac', ' cl1 + ir3 ') == filter_psf_kernel(
        'coiss_nac', 'CL1+IR3'
    )


def test_a_measured_wide_angle_filter_takes_its_own_kernel() -> None:
    """CL1+GRN on the wide angle camera takes its measured kernel, narrower than the clear one."""
    clear = resolve_psf_kernel('coiss_wac')
    kernel = filter_psf_kernel('coiss_wac', 'CL1+GRN')
    assert clear is not None
    assert kernel is not None
    assert kernel.sigma_v == pytest.approx(0.491)
    assert kernel.sigma_v < clear.sigma_v


def test_the_wide_angle_filter_without_a_measurement_takes_the_clear_kernel() -> None:
    """IR5+CL2 has no usable star, so it keeps the clear combination's kernel."""
    assert filter_psf_kernel('coiss_wac', 'IR5+CL2') is resolve_psf_kernel('coiss_wac')


def test_a_blocked_pair_takes_the_clear_kernel() -> None:
    """P60+CB3 passes only leakage (no band), so it keeps the clear kernel, not a widened one."""
    assert filter_psf_kernel('coiss_nac', 'P60+CB3') is resolve_psf_kernel('coiss_nac')


def test_the_polarizers_with_cb3_ir3_and_mt3_are_blocked_pairs() -> None:
    """P0+IR3 passes under 1e-4 of the clear pair's peak."""
    assert is_blocked_pair('coiss_nac', 'P0+IR3')


def test_a_pair_with_a_band_is_not_a_blocked_pair() -> None:
    """IRP0+CB3 passes 0.02 and has a band."""
    assert not is_blocked_pair('coiss_nac', 'IRP0+CB3')


def test_a_law_scaled_inner_radius_past_the_outer_radius_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A wing whose inner radius the law scales past the fixed outer radius is refused."""
    base = resolve_psf_kernel('coiss_nac')
    assert base is not None
    wing = PowerLawWing(form='power_law', index=2.67, r_inner=15.0, r_outer=18.5)
    monkeypatch.setattr(
        passbands, 'resolve_psf_kernel', lambda _inst: dataclasses.replace(base, wing=wing)
    )
    with pytest.raises(RuleError, match=r'IR2\+IR3.*not inside the fixed outer radius'):
        filter_psf_kernel('coiss_nac', 'IR2+IR3')


@pytest.mark.parametrize(
    ('instrument', 'filter_name', 'wavelength'),
    [
        ('coiss_wac', None, 633.81717),
        ('coiss_wac', 'CL1+BL1', 462.86494),
        ('coiss_nac', 'BL1+CL2', 455.47051),
    ],
    ids=['wac-clear', 'wac-blue', 'nac-blue'],
)
def test_the_effective_wavelength_matches_the_calibration_volume(
    instrument: str, filter_name: str | None, wavelength: float
) -> None:
    """The solar-weighted wavelength agrees with column 5 of the volume's effwl file."""
    assert effective_wavelength_nm(instrument, filter_name) == pytest.approx(wavelength, abs=0.01)


@pytest.mark.parametrize(
    ('instrument', 'filter_name', 'wavelength'),
    [
        ('gossi', None, 611.0),
        ('gossi', 'ir-9680', 986.0),
        ('vgiss_1_nac', 'UV', 325.0),
        ('vgiss_2_wac', 'CH4_U', 540.0),
        ('nhlorri', None, 607.6),
    ],
    ids=['gossi-clear', 'gossi-ir', 'vgiss-uv', 'vgiss-wac-methane', 'lorri'],
)
def test_a_camera_without_passbands_gives_the_wavelength_its_entry_states(
    instrument: str, filter_name: str | None, wavelength: float
) -> None:
    """A filter takes the entry's published wavelength, and no filter takes the clear one."""
    assert effective_wavelength_nm(instrument, filter_name) == wavelength


def test_a_camera_without_passbands_or_a_stated_wavelength_has_no_effective_wavelength() -> None:
    """The generic entry has neither a passband table nor a stated wavelength."""
    assert effective_wavelength_nm(None, None) is None


def test_a_blocked_combination_has_no_effective_wavelength() -> None:
    """A blocked pair passes only leakage, so it gives None."""
    assert is_blocked_pair('coiss_nac', 'IRP0+UV3')
    assert effective_wavelength_nm('coiss_nac', 'IRP0+UV3') is None
