"""Tests for ``spindoctor.nav_model.stars.catalog.catalog_helpers``."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from starcat import UCAC4Star
from tests.shims import make_star

from spindoctor.nav_model.stars.catalog.catalog_helpers import (
    CATALOG_MAGNITUDE_BINS,
    STAR_QUERY_MAX_B_MINUS_V,
    UCAC4_QUERY_MARGIN_MAG,
    UCAC4_TWOMASS_B_MINUS_V_PER_J_MINUS_K,
    UCAC4_TWOMASS_B_MINUS_V_ZERO_POINT,
    UCAC4_TWOMASS_V_PER_J_MINUS_K,
    UCAC4_TWOMASS_V_ZERO_POINT,
    UCAC4_UNCORRECTED_V_OFFSET,
    aberrate_star,
    catalog_query_margin,
    select_radec_list,
    ucac4_johnson_photometry,
)
from spindoctor.support.types import MutableStar

_GRADE_A = UCAC4Star.UCAC4_2MASS_PH_QUAL_A


def _twomass(j_minus_k: float, *, grade: int = _GRADE_A) -> dict[str, object]:
    """2MASS J and K fields giving ``j_minus_k``, both of quality ``grade``."""
    return {
        'twomass_mag_j': 11.0 + j_minus_k,
        'twomass_mag_k': 11.0,
        'twomass_ph_qual_j': grade,
        'twomass_ph_qual_k': grade,
    }


def _ucac4_record(**kwargs: object) -> UCAC4Star:
    """A UCAC4 record of aperture magnitude 12.0 with the given photometry fields."""
    fields: dict[str, object] = {'vmag': 12.0}
    fields.update(kwargs)
    return cast(UCAC4Star, make_star(**fields))


_GRADE_E = UCAC4Star.UCAC4_2MASS_PH_QUAL_E


def _as_stars(values: list[_FakeStar]) -> list[MutableStar]:
    """Cast a list of fake stars to the ``MutableStar`` protocol type."""
    return cast(list[MutableStar], values)


@dataclass
class _FakeStar:
    """Mutable star stand-in used by the catalog dedup / overlap helpers."""

    ra: float | None = None
    dec: float | None = None
    ra_pm: float = 0.0
    dec_pm: float = 0.0
    vmag: float | None = 5.0
    johnson_mag_v: float = 5.0
    johnson_mag_b: float = 5.6
    name: str = ''
    pretty_name: str = ''
    catalog_name: str = ''
    psf_size: tuple[int, int] = (3, 3)
    u: float = 0.0
    v: float = 0.0
    conflicts: str = ''

    def ra_dec_with_pm(self, tdb: float) -> tuple[float, float]:
        """Return the catalog ``(ra, dec)`` unchanged (no proper motion)."""
        del tdb
        return float(self.ra or 0.0), float(self.dec or 0.0)


def test_catalog_magnitude_bins_monotonic() -> None:
    """The bin edges are strictly increasing — required by ``itertools.pairwise``."""
    diffs = np.diff(np.array(CATALOG_MAGNITUDE_BINS))
    assert (diffs > 0.0).all()


def test_catalog_magnitude_bins_first_and_last() -> None:
    """The bin edges span the configured magnitude range."""
    assert CATALOG_MAGNITUDE_BINS[0] == 0.0
    assert CATALOG_MAGNITUDE_BINS[-1] == 17.0


def test_select_radec_list_with_proper_motion() -> None:
    """When ``use_proper_motion`` is True, ``ra_dec_with_pm`` is consulted."""
    out = select_radec_list(
        _as_stars([_FakeStar(ra=1.0, dec=2.0)]), use_proper_motion=True, midtime=0.0
    )
    assert out == [(1.0, 2.0)]


def test_select_radec_list_without_proper_motion() -> None:
    """Without proper motion, the helper returns the catalog ``(ra, dec)`` pair."""
    out = select_radec_list(
        _as_stars([_FakeStar(ra=0.5, dec=1.5)]), use_proper_motion=False, midtime=0.0
    )
    assert out == [(0.5, 1.5)]


def test_aberrate_star_rejects_a_record_with_no_ra() -> None:
    """A star carrying no RA is a caller error, not silent garbage."""
    star = cast(MutableStar, _FakeStar(ra=None, dec=2.0))
    obs = cast(Any, SimpleNamespace(midtime=0.0, path=None, frame=None))
    with pytest.raises(ValueError, match='requires a star with RA and DEC'):
        aberrate_star(obs, star)


def test_aberrate_star_rejects_a_record_with_no_dec() -> None:
    """A star carrying no DEC is a caller error, not silent garbage."""
    star = cast(MutableStar, _FakeStar(ra=1.0, dec=None))
    obs = cast(Any, SimpleNamespace(midtime=0.0, path=None, frame=None))
    with pytest.raises(ValueError, match='requires a star with RA and DEC'):
        aberrate_star(obs, star)


def test_catalog_query_margin_widens_by_the_color_term() -> None:
    """A UCAC4 query reaches its own margin plus the color term's share."""
    margin = catalog_query_margin('ucac4', -0.5)
    assert margin == pytest.approx(UCAC4_QUERY_MARGIN_MAG + 0.5 * STAR_QUERY_MAX_B_MINUS_V)


def test_ucac4_johnson_photometry_takes_measured_apass_v() -> None:
    """A measured APASS V is the star's Johnson V."""
    star = _ucac4_record(apass_mag_v=12.3, apass_mag_v_sigma=0.04, **_twomass(0.5))
    assert ucac4_johnson_photometry(star)[0] == pytest.approx(12.3)


@pytest.mark.parametrize(
    'sigma', [0.0, 0.99], ids=['substituted-tycho2', 'error-outside-valid-range']
)
def test_ucac4_johnson_photometry_skips_unmeasured_apass_v(sigma: float) -> None:
    """An APASS V that APASS did not measure gives way to the 2MASS conversion."""
    star = _ucac4_record(apass_mag_v=12.3, apass_mag_v_sigma=sigma, **_twomass(0.5))
    expected = 12.0 + UCAC4_TWOMASS_V_ZERO_POINT + UCAC4_TWOMASS_V_PER_J_MINUS_K * 0.5
    assert ucac4_johnson_photometry(star)[0] == pytest.approx(expected)


def test_ucac4_johnson_photometry_falls_back_below_grade_d() -> None:
    """A 2MASS color of grade E is not used; the uncorrected offset applies."""
    star = _ucac4_record(**_twomass(0.5, grade=_GRADE_E))
    assert ucac4_johnson_photometry(star)[0] == pytest.approx(12.0 + UCAC4_UNCORRECTED_V_OFFSET)


def test_ucac4_johnson_photometry_has_no_color_without_sources() -> None:
    """A record with neither APASS nor 2MASS photometry has no color."""
    assert ucac4_johnson_photometry(_ucac4_record())[1] is None


def test_ucac4_johnson_photometry_takes_apass_color() -> None:
    """With APASS V and B both measured, the color is APASS B - V."""
    star = _ucac4_record(
        apass_mag_v=12.3,
        apass_mag_v_sigma=0.04,
        apass_mag_b=13.1,
        apass_mag_b_sigma=-0.05,
        **_twomass(0.5),
    )
    assert ucac4_johnson_photometry(star)[1] == pytest.approx(0.8)


def test_ucac4_johnson_photometry_takes_twomass_color_without_apass_b() -> None:
    """Without a measured APASS B, the color comes from 2MASS J - K."""
    star = _ucac4_record(apass_mag_v=12.3, apass_mag_v_sigma=0.04, **_twomass(0.5))
    expected = UCAC4_TWOMASS_B_MINUS_V_ZERO_POINT + UCAC4_TWOMASS_B_MINUS_V_PER_J_MINUS_K * 0.5
    assert ucac4_johnson_photometry(star)[1] == pytest.approx(expected)


def test_ucac4_johnson_photometry_rejects_record_without_magnitude() -> None:
    """A record with no aperture magnitude cannot be converted."""
    with pytest.raises(ValueError, match='has no aperture magnitude'):
        ucac4_johnson_photometry(_ucac4_record(vmag=None))
