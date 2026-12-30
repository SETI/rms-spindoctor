"""Filter passbands of the simulated cameras, and the solar spectrum that weights them.

A camera's entry may set a passband table under ``filters.passbands``: a CSV file in
``spindoctor/sim/instruments/passbands/`` with a ``wavelength_nm`` column and one column
of system transmission (detector quantum efficiency times optics times both filters)
per filter combination the entry catalogs, on 2 nm bins.  ``solar_flux.csv`` beside them
holds the solar spectrum on the same bins.  ``util/passbands/build_passbands.py`` builds
the files from the camera team's published calibration tables.

A scene's filter selects its column, folded onto the catalog's spelling as
:func:`~spindoctor.sim.instruments.resolvers.canonical_filter` folds it, and a scene
that names no filter takes the camera's clear combination.  The light a filter passes
from a sunlit scene is weighted by the solar flux times the transmission
(:func:`solar_weighted_passband`).

A camera whose PSF width changes with the filter states how in its ``psf`` block:
:func:`filter_psf_kernel` returns a combination's own measured kernel, or scales the
camera's kernel by the width law of the combination's effective wavelength.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from spindoctor.schema.errors import RuleError
from spindoctor.sim.instruments.catalog import instrument_entry
from spindoctor.sim.instruments.resolvers import (
    FilterCatalogError,
    canonical_filter,
    resolve_psf_kernel,
)
from spindoctor.sim.instruments.schema import PowerLawWing, PsfKernel
from spindoctor.sim.instruments.schema_detector import (
    VIDICON_CLEAR_FILTER,
    canonical_filter_elements,
)
from spindoctor.support.types import NDArrayFloatType

if TYPE_CHECKING:
    from spindoctor.config.sections_models import AlbedoMinnaertCurve

__all__ = [
    'BLOCKED_PEAK_FRACTION',
    'PASSBAND_DIR',
    'Passband',
    'effective_wavelength_nm',
    'filter_psf_kernel',
    'has_passbands',
    'is_blocked_pair',
    'is_methane_band',
    'minnaert_curve_wavelength_nm',
    'solar_weighted_passband',
]

# A pair whose peak transmission is under this fraction of the clear pair's peak is blocked.
BLOCKED_PEAK_FRACTION = 3e-4

PASSBAND_DIR = Path(__file__).resolve().parent / 'passbands'
"""The directory of the passband tables and the solar spectrum."""


@dataclass(frozen=True)
class Passband:
    """A filter combination's solar-weighted passband.

    Parameters:
        filter_name: The combination as the catalog keys it.
        wavelength_nm: The bin centers, nm.
        weight: The solar flux times the system transmission in each bin, normalized
            to sum to 1.
    """

    filter_name: str
    wavelength_nm: NDArrayFloatType
    weight: NDArrayFloatType

    @property
    def effective_wavelength_nm(self) -> float:
        """The weighted mean wavelength of the passband, in nm."""
        return float(np.sum(self.wavelength_nm * self.weight))


@functools.cache
def _table(name: str) -> dict[str, NDArrayFloatType]:
    """The columns of one CSV table in :data:`PASSBAND_DIR`, keyed by header."""
    path = PASSBAND_DIR / f'{name}.csv'
    header = path.read_text().split('\n', 1)[0].split(',')
    data = np.loadtxt(path, delimiter=',', skiprows=1, ndmin=2)
    return {column: data[:, index] for index, column in enumerate(header)}


def has_passbands(instrument: str | None) -> bool:
    """Whether the instrument's catalog entry names a passband table.

    Parameters:
        instrument: The sim instrument name.

    Returns:
        True when the entry's ``filters.passbands`` is set.
    """
    filters = instrument_entry(instrument).filters
    return filters is not None and filters.passbands is not None


def solar_weighted_passband(instrument: str | None, filter_name: str | None) -> Passband:
    """The solar-weighted passband of a scene's filter.

    Parameters:
        instrument: The sim instrument name.
        filter_name: The scene's ``detector.filter``, or None for the camera's clear
            combination.

    Returns:
        The passband, its weights summing to 1.

    Raises:
        FilterCatalogError: If the camera has no passband table, or the table has no
            column for the filter.
    """
    filters = instrument_entry(instrument).filters
    if filters is None or filters.passbands is None:
        raise FilterCatalogError(f'sim instrument {instrument!r} has no passband table')
    selected = filters.clear if filter_name is None else filter_name
    combination = canonical_filter(instrument, selected)
    table = _table(filters.passbands)
    if combination not in table:
        raise FilterCatalogError(
            f'the passband table of sim instrument {instrument!r} has no column for {combination!r}'
        )
    solar = _table('solar_flux')
    weight = table[combination] * solar['photons_per_cm2_s_angstrom']
    return Passband(
        filter_name=combination,
        wavelength_nm=table['wavelength_nm'].copy(),
        weight=weight / weight.sum(),
    )


def effective_wavelength_nm(instrument: str | None, filter_name: str | None) -> float | None:
    """The effective wavelength of the filter combination a scene's frame is taken through.

    A camera with a passband table gives the solar-weighted mean wavelength of the
    combination's passband (:attr:`Passband.effective_wavelength_nm`).  Any other camera
    gives the wavelength stated by its entry for the filter (``effective_wavelength_nm``),
    which is the value of a published source and is not computed.  A scene without a
    filter takes the camera's clear combination.

    Parameters:
        instrument: The sim instrument name.
        filter_name: The scene's ``detector.filter``, or None for the clear combination.

    Returns:
        The wavelength in nm, or None for a camera without a passband table or a stated
        wavelength for the filter, and for a blocked combination
        (:func:`is_blocked_pair`), whose leakage has no meaningful wavelength.
    """
    if has_passbands(instrument):
        if is_blocked_pair(instrument, filter_name):
            return None
        return solar_weighted_passband(instrument, filter_name).effective_wavelength_nm
    entry = instrument_entry(instrument)
    if entry.effective_wavelength_nm is None:
        return None
    if filter_name is not None:
        name = canonical_filter(instrument, filter_name)
    elif entry.filters is not None:
        name = entry.filters.clear
    else:
        name = VIDICON_CLEAR_FILTER
    return entry.effective_wavelength_nm.get(name)


def minnaert_curve_wavelength_nm(curve: AlbedoMinnaertCurve) -> float:
    """The wavelength at which a body's measured Minnaert curve lies, in nm.

    A curve that states the filter of its frames lies at the effective wavelength of that
    filter on the first camera it lists (:func:`effective_wavelength_nm`), so a scene
    through that filter on that camera takes the curve alone.  A curve that states its
    wavelength instead, for frames taken through a filter that the simulator does not
    model, lies at that wavelength.

    Parameters:
        curve: The measured curve, from a row of the albedo table.

    Returns:
        The wavelength in nm.

    Raises:
        FilterCatalogError: If the first camera does not give an effective wavelength for
            the curve's filter.
    """
    if curve.filter is None:
        # A load refuses a curve that states only its other keys, so wavelength_nm is set.
        assert curve.wavelength_nm is not None
        return curve.wavelength_nm
    camera = curve.cameras[0]
    wavelength = effective_wavelength_nm(camera, curve.filter)
    if wavelength is None:
        raise FilterCatalogError(
            f'sim instrument {camera!r} does not give an effective wavelength for filter '
            f'{curve.filter!r}; a Minnaert curve measured through it states wavelength_nm in '
            'place of filter'
        )
    return wavelength


def is_methane_band(instrument: str | None, filter_name: str | None) -> bool:
    """Whether a scene's filter combination passes a methane absorption band.

    Parameters:
        instrument: The sim instrument name.
        filter_name: The scene's ``detector.filter``, or None for the clear combination.

    Returns:
        True when one of the combination's elements is in the entry's
        ``methane_band_filters``; False for the clear combination.
    """
    if filter_name is None:
        return False
    methane = instrument_entry(instrument).methane_band_filters
    return any(element in methane for element in canonical_filter_elements(filter_name))


def is_blocked_pair(instrument: str | None, filter_name: str | None) -> bool:
    """Whether a filter combination passes only leakage and has no band.

    A combination is a blocked pair when its peak transmission is below
    :data:`BLOCKED_PEAK_FRACTION` of the peak of the camera's clear combination.  On the
    Cassini narrow angle camera the 11 blocked pairs (the polarizers P0, P60, and P120
    with CB3, IR3, and MT3, and IRP0 with BL2 and UV3) peak below 8.3e-5 of the clear
    peak and every other pair passes at least 0.08 of it.  The wide angle camera's faintest
    pair passes 1.0e-3, so the limit lies between the two.

    Parameters:
        instrument: The sim instrument name.
        filter_name: The scene's ``detector.filter``, or None for the clear combination.

    Returns:
        True for a blocked pair.

    Raises:
        FilterCatalogError: If the camera has no passband table, or the table has no
            column for the combination.
    """
    filters = instrument_entry(instrument).filters
    if filters is None or filters.passbands is None:
        raise FilterCatalogError(f'sim instrument {instrument!r} has no passband table')
    selected = filters.clear if filter_name is None else filter_name
    combination = canonical_filter(instrument, selected)
    table = _table(filters.passbands)
    if combination not in table:
        raise FilterCatalogError(
            f'the passband table of sim instrument {instrument!r} has no column for {combination!r}'
        )
    return bool(table[combination].max() < BLOCKED_PEAK_FRACTION * table[filters.clear].max())


def filter_psf_kernel(instrument: str | None, filter_name: str | None) -> PsfKernel | None:
    """The PSF kernel of a camera seen through a filter combination.

    A combination the camera's ``psf.filter_kernels`` lists takes that kernel.  Any other
    takes the camera's kernel widened by the width law ``psf.filter_law``, when the
    camera states one: the core sigmas and the wing's inner radius are multiplied by
    ``s``, with ``s**2 = (1 - f) + f * (wavelength / anchor) ** 2``, ``f`` the law's
    diffraction fraction, ``wavelength`` the effective wavelength of the combination's
    solar-weighted passband and ``anchor`` that of the camera's clear combination, so the
    clear combination keeps the kernel itself.  A blocked pair (see
    :func:`is_blocked_pair`: no band, leakage only) has no meaningful effective wavelength
    and takes the camera's clear kernel.  A camera that states neither, and a scene that
    sets no filter, take the camera's kernel unchanged.

    Parameters:
        instrument: The sim instrument name, an alias, or ``None``.
        filter_name: The scene's ``detector.filter``, or None for no filter.

    Returns:
        The kernel; None for an instrument whose config states no ``psf.kernel``.

    Raises:
        ValueError: If the instrument is not in the catalog.
    """
    kernel = resolve_psf_kernel(instrument)
    if kernel is None or filter_name is None:
        return kernel
    psf = instrument_entry(instrument).psf
    combination = canonical_filter(instrument, filter_name)
    if psf.filter_kernels is not None and combination in psf.filter_kernels:
        return psf.filter_kernels[combination]
    filters = instrument_entry(instrument).filters
    if psf.filter_law is None or filters is None or combination == filters.clear:
        return kernel
    if is_blocked_pair(instrument, combination):
        return kernel
    fraction = psf.filter_law.diffraction_fraction
    ratio = (
        solar_weighted_passband(instrument, combination).effective_wavelength_nm
        / solar_weighted_passband(instrument, None).effective_wavelength_nm
    )
    scale = math.sqrt((1.0 - fraction) + fraction * ratio**2)
    # The schema gives a camera with a width law a power-law wing.
    assert isinstance(kernel.wing, PowerLawWing)
    if kernel.wing.r_inner * scale >= kernel.wing.r_outer:
        raise RuleError(
            f'the filter law scales {combination} to an inner radius of '
            f'{kernel.wing.r_inner * scale:.4g} px, which is not inside the fixed outer '
            f'radius of {kernel.wing.r_outer} px',
            at=('psf', 'filter_law'),
            reads=(('psf', 'filter_law'), ('psf', 'kernel', 'wing', 'r_outer')),
        )
    return dataclasses.replace(
        kernel,
        sigma_v=kernel.sigma_v * scale,
        sigma_u=kernel.sigma_u * scale,
        wing=dataclasses.replace(kernel.wing, r_inner=kernel.wing.r_inner * scale),
    )
