"""Tests for ``spindoctor.nav_model.stars.catalog.catalog_reduce`` using shims.

These tests drive ``search_catalogs`` and ``reduce_catalogs`` against a fake catalog
(via :func:`tests.shims.install_fake_catalogs`) and a fake observation (via
:class:`tests.shims.FakeObs`), so the multi-catalog merge, photometry correction, and
overlap marking are exercised without real catalog data or SPICE.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import pytest
from tests.shims import FakeObs, install_fake_catalogs, make_star

from spindoctor.config import DEFAULT_CONFIG
from spindoctor.nav_model.stars.catalog import catalog_reduce as nav_reduce
from spindoctor.nav_model.stars.catalog.catalog_reduce import (
    _mark_visual_overlaps,
    _merge_catalogs,
    reduce_catalogs,
    search_catalogs,
)
from spindoctor.support.types import MutableStar


@pytest.fixture
def fake_obs() -> FakeObs:
    """Provide a 100x100 obs with extfov margin and the configured PSF."""
    return FakeObs(
        data=np.zeros((100, 100), dtype=np.float64),
        extfov_margin_vu=(10, 10),
        midtime=0.0,
        ra_dec_limits_ext_rad=(0.0, 0.5, -0.1, 0.1),
        star_min_vmag=0.0,
        star_max_vmag=15.0,
    )


@pytest.fixture(autouse=True)
def disable_stellar_aberration(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace ``aberrate_star`` with a no-op for these integration tests.

    The production helper builds a real ``oops.Event`` whose constructor
    requires a SPICE-aware ``path`` / ``frame`` on the observation; the
    ``FakeObs`` shim does not provide those.  These tests exercise the
    catalog-reduction call paths, not the aberration math (which has its
    own unit tests), so the no-op is safe.
    """
    monkeypatch.setattr(
        'spindoctor.nav_model.stars.catalog.catalog_query.aberrate_star',
        lambda _obs, _star: None,
    )


def _faint_ucac4(n: int) -> list[Any]:
    """Return ``n`` distinct UCAC4 stars of V near 10, too faint for the bright-end correction."""
    return [
        make_star(unique_number=i, ra=0.01 + 0.004 * i, dec=0.0, vmag=10.0 + 0.001 * i)
        for i in range(n)
    ]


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


def test_merge_catalogs_drops_exact_duplicates() -> None:
    """A duplicate within both thresholds is excluded from the merged list."""
    earlier = _as_stars([_FakeStar(ra_pm=0.1, dec_pm=0.2, vmag=5.0, pretty_name='AAA')])
    later = _as_stars([_FakeStar(ra_pm=0.1, dec_pm=0.2, vmag=5.0, pretty_name='BBB')])
    merged = _merge_catalogs(
        earlier,
        later,
        duplicate_radec=math.radians(10 / 3600),
        duplicate_vmag=2.0,
    )
    assert len(merged) == 1
    assert merged[0].pretty_name == 'AAA'


def test_merge_catalogs_matches_a_pair_across_ra_zero() -> None:
    """Two stars 2 arcseconds apart on either side of RA 0 are one star."""
    earlier = _as_stars([_FakeStar(ra_pm=math.radians(359 + 59 / 60 + 59 / 3600), vmag=8.0)])
    later = _as_stars([_FakeStar(ra_pm=math.radians(1 / 3600), vmag=8.0)])
    merged = _merge_catalogs(
        earlier, later, duplicate_radec=math.radians(5 / 3600), duplicate_vmag=0.1
    )
    assert len(merged) == 1


def test_merge_catalogs_scales_the_ra_difference_by_cos_dec() -> None:
    """At DEC 80 degrees an 8 arcsecond RA difference is under 5 arcseconds on the sky."""
    dec = math.radians(80.0)
    earlier = _as_stars([_FakeStar(ra_pm=1.0, dec_pm=dec, vmag=8.0)])
    later = _as_stars([_FakeStar(ra_pm=1.0 + math.radians(8 / 3600), dec_pm=dec, vmag=8.0)])
    merged = _merge_catalogs(
        earlier, later, duplicate_radec=math.radians(5 / 3600), duplicate_vmag=0.1
    )
    assert len(merged) == 1


def test_merge_catalogs_keeps_distant_star() -> None:
    """A star far enough away in DEC is appended even when other fields match."""
    earlier = _as_stars([_FakeStar(ra_pm=0.0, dec_pm=0.0, vmag=5.0)])
    later = _as_stars([_FakeStar(ra_pm=0.0, dec_pm=0.05, vmag=5.0)])
    merged = _merge_catalogs(
        earlier,
        later,
        duplicate_radec=math.radians(10 / 3600),
        duplicate_vmag=2.0,
    )
    assert len(merged) == 2


def test_merge_catalogs_upgrades_pretty_name_from_named_duplicate() -> None:
    """When ``earlier`` lacks a name and ``later`` has one, the later name wins."""
    earlier = _as_stars([_FakeStar(ra_pm=0.0, dec_pm=0.0, vmag=5.0, name='', pretty_name='123')])
    later = _as_stars(
        [_FakeStar(ra_pm=0.0, dec_pm=0.0, vmag=5.0, name='Sirius', pretty_name='Sirius')]
    )
    merged = _merge_catalogs(
        earlier,
        later,
        duplicate_radec=math.radians(10 / 3600),
        duplicate_vmag=2.0,
    )
    assert len(merged) == 1
    assert merged[0].pretty_name == 'Sirius'


def test_merge_catalogs_returns_later_when_earlier_empty() -> None:
    """An empty ``earlier`` list yields exactly ``later``."""
    later = _as_stars([_FakeStar(ra_pm=0.1, dec_pm=0.2, vmag=5.0)])
    merged = _merge_catalogs([], later, duplicate_radec=1e-3, duplicate_vmag=1.0)
    assert merged == later


def test_mark_visual_overlaps_tags_both_for_similar_magnitudes() -> None:
    """Overlap with similar V-magnitudes tags both stars with conflict ``'STAR'``."""
    s1 = _FakeStar(u=10.0, v=10.0, psf_size=(5, 5), vmag=5.0)
    s2 = _FakeStar(u=10.5, v=10.5, psf_size=(5, 5), vmag=5.5)
    _mark_visual_overlaps(_as_stars([s1, s2]), overlap_vmag=2.0, color_term=0.0)
    assert s1.conflicts == 'STAR'
    assert s2.conflicts == 'STAR'


def test_mark_visual_overlaps_tags_only_fainter_for_dominant_pair() -> None:
    """Overlap with a 5-mag delta tags only the fainter star."""
    bright = _FakeStar(u=5.0, v=5.0, psf_size=(5, 5), vmag=2.0)
    faint = _FakeStar(u=5.5, v=5.5, psf_size=(5, 5), vmag=8.0)
    _mark_visual_overlaps(_as_stars([bright, faint]), overlap_vmag=2.0, color_term=0.0)
    assert bright.conflicts == ''
    assert faint.conflicts == 'STAR'


def test_mark_visual_overlaps_compares_camera_magnitudes() -> None:
    """A red star 2.5 mag fainter in V but 1.5 mag in the camera tags both stars."""
    bright = _FakeStar(
        u=5.0, v=5.0, psf_size=(5, 5), vmag=5.0, johnson_mag_v=5.0, johnson_mag_b=5.0
    )
    red = _FakeStar(u=5.5, v=5.5, psf_size=(5, 5), vmag=7.5, johnson_mag_v=7.5, johnson_mag_b=9.5)
    _mark_visual_overlaps(_as_stars([bright, red]), overlap_vmag=2.0, color_term=-0.5)
    assert bright.conflicts == 'STAR'


def test_mark_visual_overlaps_tags_only_fainter_when_the_later_star_is_brighter() -> None:
    """A much brighter star lower in the frame is left unmarked."""
    faint = _FakeStar(u=5.0, v=5.0, psf_size=(5, 5), vmag=8.0)
    bright = _FakeStar(u=5.5, v=5.5, psf_size=(5, 5), vmag=2.0)
    _mark_visual_overlaps(_as_stars([faint, bright]), overlap_vmag=2.0, color_term=0.0)
    assert bright.conflicts == ''
    assert faint.conflicts == 'STAR'


def test_mark_visual_overlaps_tags_both_when_the_later_star_is_slightly_brighter() -> None:
    """A later star slightly brighter than the earlier one still tags both."""
    earlier = _FakeStar(u=5.0, v=5.0, psf_size=(5, 5), vmag=5.5)
    later = _FakeStar(u=5.5, v=5.5, psf_size=(5, 5), vmag=5.0)
    _mark_visual_overlaps(_as_stars([earlier, later]), overlap_vmag=2.0, color_term=0.0)
    assert earlier.conflicts == 'STAR'
    assert later.conflicts == 'STAR'


def test_mark_visual_overlaps_no_op_on_singletons() -> None:
    """A list of one star is unchanged."""
    star = _FakeStar(u=0.0, v=0.0)
    _mark_visual_overlaps(_as_stars([star]), overlap_vmag=2.0, color_term=0.0)
    assert star.conflicts == ''


def test_mark_visual_overlaps_skips_separated_stars() -> None:
    """Stars whose PSF supports do not overlap are left unmarked."""
    s1 = _FakeStar(u=0.0, v=0.0, psf_size=(3, 3))
    s2 = _FakeStar(u=20.0, v=20.0, psf_size=(3, 3))
    _mark_visual_overlaps(_as_stars([s1, s2]), overlap_vmag=2.0, color_term=0.0)
    assert s1.conflicts == ''
    assert s2.conflicts == ''


def test_mark_visual_overlaps_reaches_a_later_star_with_a_larger_psf() -> None:
    """A star past a smaller-PSF neighbor in v is still compared when its own PSF reaches."""
    a = _FakeStar(u=10.0, v=10.0, psf_size=(5, 5))
    b = _FakeStar(u=30.0, v=14.0, psf_size=(3, 3))
    c = _FakeStar(u=10.0, v=15.0, psf_size=(11, 11))
    _mark_visual_overlaps(_as_stars([a, b, c]), overlap_vmag=2.0, color_term=0.0)
    assert a.conflicts == 'STAR'
    assert c.conflicts == 'STAR'


def test_reduce_catalogs_keeps_ucac4_star_whose_v_is_in_the_next_bin(
    monkeypatch: pytest.MonkeyPatch, fake_obs: FakeObs
) -> None:
    """A UCAC4 star whose V lies one magnitude bin past its aperture magnitude is kept once."""
    install_fake_catalogs(
        monkeypatch,
        ucac4=[
            make_star(
                unique_number=1,
                ra=0.1,
                dec=0.0,
                vmag=13.65,
                apass_mag_v=14.05,
                apass_mag_v_sigma=0.05,
            )
        ],
    )
    out = reduce_catalogs(cast(Any, fake_obs), DEFAULT_CONFIG)
    assert len(out) == 1


def test_reduce_catalogs_gives_a_ucac4_star_on_a_bin_edge_to_one_bin(
    monkeypatch: pytest.MonkeyPatch, fake_obs: FakeObs
) -> None:
    """A UCAC4 star whose aperture magnitude is exactly a bin edge is kept once."""
    install_fake_catalogs(
        monkeypatch,
        ucac4=[
            make_star(
                unique_number=1,
                ra=0.1,
                dec=0.0,
                vmag=14.0,
                apass_mag_v=14.1,
                apass_mag_v_sigma=0.05,
            )
        ],
    )
    out = reduce_catalogs(cast(Any, fake_obs), DEFAULT_CONFIG)
    assert len(out) == 1


def test_reduce_catalogs_lists_a_tycho2_star_on_a_bin_edge_once(
    monkeypatch: pytest.MonkeyPatch, fake_obs: FakeObs
) -> None:
    """A Tycho-2 star at V 8.0, the edge of two bins that both include it, is kept once."""
    install_fake_catalogs(
        monkeypatch,
        tycho2=[make_star(unique_number=1, ra=0.1, dec=0.0, vmag=8.0)],
    )
    out = reduce_catalogs(cast(Any, fake_obs), DEFAULT_CONFIG)
    assert len(out) == 1


def test_reduce_catalogs_reaches_past_the_last_grid_bin(
    monkeypatch: pytest.MonkeyPatch, fake_obs: FakeObs
) -> None:
    """With a limit past the magnitude grid, the last UCAC4 bin still reaches past the limit."""
    fake_obs.star_max_vmag = 17.1
    install_fake_catalogs(
        monkeypatch,
        ucac4=[
            make_star(
                unique_number=1,
                ra=0.1,
                dec=0.0,
                vmag=17.05,
                apass_mag_v=16.9,
                apass_mag_v_sigma=0.05,
            )
        ],
    )
    out = reduce_catalogs(cast(Any, fake_obs), DEFAULT_CONFIG)
    assert len(out) == 1


def test_reduce_catalogs_walks_every_configured_catalog(
    monkeypatch: pytest.MonkeyPatch, fake_obs: FakeObs
) -> None:
    """``reduce_catalogs`` calls each configured catalog and merges the results.

    Configures one star per catalog at distinct RA values so the
    deduplication path keeps all three.
    """
    install_fake_catalogs(
        monkeypatch,
        ucac4=[make_star(unique_number=1, ra=0.10, dec=0.00, vmag=5.0)],
        tycho2=[make_star(unique_number=2, ra=0.20, dec=0.01, vmag=6.0)],
        ybsc=[make_star(unique_number=3, ra=0.30, dec=0.02, vmag=7.0, b_v=0.5)],
    )
    out = reduce_catalogs(cast(Any, fake_obs), DEFAULT_CONFIG)
    by_id = {s.unique_number for s in out}
    assert by_id == {1, 2, 3}


def test_reduce_catalogs_dedupes_against_higher_precedence(
    monkeypatch: pytest.MonkeyPatch, fake_obs: FakeObs
) -> None:
    """A duplicate in a lower-precedence catalog is dropped by the merge."""
    same_ra = 0.10
    same_dec = 0.0
    install_fake_catalogs(
        monkeypatch,
        ucac4=[make_star(unique_number=1, ra=same_ra, dec=same_dec, vmag=5.0, name='')],
        tycho2=[make_star(unique_number=2, ra=same_ra, dec=same_dec, vmag=5.0, name='')],
    )
    out = reduce_catalogs(cast(Any, fake_obs), DEFAULT_CONFIG)
    assert len(out) == 1
    # UCAC4 has higher precedence so its entry survives.
    assert out[0].catalog_name == 'ucac4'


def test_reduce_catalogs_caps_at_max_stars(
    monkeypatch: pytest.MonkeyPatch, fake_obs: FakeObs
) -> None:
    """The merged list is capped at ``sky.stars.max_stars``."""
    fake_stars = [
        make_star(unique_number=i, ra=0.1 + 0.001 * i, dec=0.0, vmag=5.0 + i * 0.001)
        for i in range(150)
    ]
    install_fake_catalogs(monkeypatch, ucac4=fake_stars)
    out = reduce_catalogs(cast(Any, fake_obs), DEFAULT_CONFIG)
    assert len(out) == DEFAULT_CONFIG.sky.stars.max_stars


def test_reduce_catalogs_budget_counts_only_usable_stars(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bright UCAC4 stars kept past the limit for the correction do not end the walk.

    A full budget of aperture-7.5 stars whose APASS V of 9.2 reads past the limit of 9 fills
    the first bin; the walk still reaches the next bin's star of V 8.6.
    """
    obs = FakeObs(
        data=np.zeros((100, 100), dtype=np.float64),
        extfov_margin_vu=(10, 10),
        ra_dec_limits_ext_rad=(0.0, 0.5, -0.1, 0.1),
        star_max_vmag=9.0,
    )
    bright = [
        make_star(
            unique_number=i,
            ra=0.01 + 0.004 * i,
            dec=0.0,
            vmag=7.5,
            apass_mag_v=9.2,
            apass_mag_v_sigma=0.05,
        )
        for i in range(DEFAULT_CONFIG.sky.stars.max_stars)
    ]
    usable = make_star(
        unique_number=999, ra=0.2, dec=0.05, vmag=8.5, apass_mag_v=8.6, apass_mag_v_sigma=0.05
    )
    install_fake_catalogs(monkeypatch, ucac4=[*bright, usable])
    out = reduce_catalogs(cast(Any, obs), DEFAULT_CONFIG)
    assert 999 in [star.unique_number for star in out]


def test_search_catalogs_reports_a_budget_stop_the_list_no_longer_shows(
    monkeypatch: pytest.MonkeyPatch, fake_obs: FakeObs
) -> None:
    """A search that stopped at the budget reports it after a later step shortens the list.

    The UCAC4 search stops on a full budget of usable stars, before the bins past V 10.5,
    and the bright-end correction then drops one star, as it drops a duplicate it reveals.
    """
    max_stars = DEFAULT_CONFIG.sky.stars.max_stars
    install_fake_catalogs(monkeypatch, ucac4=_faint_ucac4(max_stars))
    monkeypatch.setattr(nav_reduce, 'correct_star_photometry', lambda stars, _ref, **_kw: stars[1:])
    search = search_catalogs(cast(Any, fake_obs), DEFAULT_CONFIG)
    assert len(search.stars) == max_stars - 1
    assert search.budget_reached is True


def test_search_catalogs_reports_a_merged_list_cut_to_the_budget(
    monkeypatch: pytest.MonkeyPatch, fake_obs: FakeObs
) -> None:
    """A merged list longer than the budget is cut to it, which the search reports."""
    install_fake_catalogs(
        monkeypatch,
        ucac4=_faint_ucac4(DEFAULT_CONFIG.sky.stars.max_stars - 1),
        ybsc=[
            make_star(unique_number=1001, ra=0.45, dec=0.05, vmag=5.0, b_v=0.0),
            make_star(unique_number=1002, ra=0.45, dec=-0.05, vmag=5.0, b_v=0.0),
        ],
    )
    search = search_catalogs(cast(Any, fake_obs), DEFAULT_CONFIG)
    assert search.budget_reached is True


def test_search_catalogs_leaves_a_complete_list_unmarked(
    monkeypatch: pytest.MonkeyPatch, fake_obs: FakeObs
) -> None:
    """A search that holds every usable star in the field reports no budget stop."""
    install_fake_catalogs(monkeypatch, ucac4=_faint_ucac4(DEFAULT_CONFIG.sky.stars.max_stars - 1))
    search = search_catalogs(cast(Any, fake_obs), DEFAULT_CONFIG)
    assert search.budget_reached is False


def test_reduce_catalogs_skips_bins_below_obs_min_vmag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``reduce_catalogs`` skips magnitude bins entirely below the obs floor.

    The star's ``vmag`` is chosen to fall strictly inside one bin so the
    catalog filter does not return it twice (catalog filtering is
    inclusive on both bin endpoints; values that fall on a bin boundary
    appear in two consecutive bins).
    """
    obs = FakeObs(
        data=np.zeros((100, 100), dtype=np.float64),
        extfov_margin_vu=(10, 10),
        ra_dec_limits_ext_rad=(0.0, 0.5, -0.1, 0.1),
        star_min_vmag=10.0,  # high floor: bins ending below 10 are skipped
        star_max_vmag=15.0,
    )
    star = make_star(unique_number=1, ra=0.1, dec=0.0, vmag=11.2)
    install_fake_catalogs(monkeypatch, ucac4=[star])
    out = reduce_catalogs(cast(Any, obs), DEFAULT_CONFIG)
    assert len(out) == 1


def test_reduce_catalogs_upgrades_pretty_name_from_lower_precedence_catalog(
    monkeypatch: pytest.MonkeyPatch, fake_obs: FakeObs
) -> None:
    """A nameless higher-precedence star inherits the named lower-precedence pretty_name."""
    install_fake_catalogs(
        monkeypatch,
        ucac4=[
            make_star(unique_number=1, ra=0.10, dec=0.0, vmag=5.0, name=''),
        ],
        ybsc=[
            make_star(unique_number=2, ra=0.10, dec=0.0, vmag=5.0, name='Sirius', b_v=0.0),
        ],
    )
    out = reduce_catalogs(cast(Any, fake_obs), DEFAULT_CONFIG)
    assert len(out) == 1
    survivor = out[0]
    assert survivor.catalog_name == 'ucac4'
    assert survivor.pretty_name == 'Sirius'


def test_merge_catalogs_breaks_inner_loop_on_sorted_prefix() -> None:
    """A ``later`` star earlier (in dec_pm) than every ``earlier`` star hits the break.

    The inner loop relies on dec_pm-sorted ordering so it can short-circuit
    once ``prev.dec_pm - star.dec_pm > duplicate_radec``.  Configure
    earlier=[dec_pm=0.05] and later=[dec_pm=0.0] so the first prev
    is far above the star's dec_pm and the break fires.
    """
    earlier = [make_star(unique_number=1, ra=0.0, dec=0.05, vmag=5.0)]
    later = [make_star(unique_number=2, ra=0.0, dec=0.0, vmag=5.0)]
    earlier[0].dec_pm = 0.05
    earlier[0].ra_pm = 0.0
    later[0].dec_pm = 0.0
    later[0].ra_pm = 0.0
    duplicate_radec = math.radians(5.0 / 3600.0)
    out = _merge_catalogs(
        cast(list[MutableStar], earlier),
        cast(list[MutableStar], later),
        duplicate_radec=duplicate_radec,
        duplicate_vmag=2.0,
    )
    # No duplicate match -> both stars survive.
    assert {s.unique_number for s in out} == {1, 2}


def test_reduce_catalogs_collapses_saturated_ucac4_onto_ybsc_twin(
    monkeypatch: pytest.MonkeyPatch, fake_obs: FakeObs
) -> None:
    """A saturated UCAC4 bright star collapses onto its native YBSC twin.

    UCAC4 reports the star three-plus magnitudes too faint (mirroring the
    Pleiades Eta Tau, cataloged near V6.7 against a true V2.9), so the
    merge kept both records; the reduction resolves the field to the single
    YBSC record, which carries the true magnitude and accurate astrometry.
    """
    install_fake_catalogs(
        monkeypatch,
        ucac4=[make_star(unique_number=1, ra=0.10, dec=0.0, vmag=6.7)],
        ybsc=[make_star(unique_number=2, ra=0.10, dec=0.0, vmag=2.87, b_v=-0.09)],
    )
    out = reduce_catalogs(cast(Any, fake_obs), DEFAULT_CONFIG)
    assert len(out) == 1
    # The YBSC record (not the corrected UCAC4 record) must be the survivor.
    assert out[0].catalog_name == 'ybsc'
    assert out[0].vmag == pytest.approx(2.87)


def test_reduce_catalogs_corrects_sole_source_ucac4_in_place(
    monkeypatch: pytest.MonkeyPatch, fake_obs: FakeObs
) -> None:
    """A saturated UCAC4 star with no surviving twin is corrected and flagged.

    The YBSC value is within the duplicate-magnitude threshold, so the
    merge already dropped the YBSC record as a duplicate; the UCAC4 record
    remains and adopts the YBSC magnitude, flagged as corrected.
    """
    install_fake_catalogs(
        monkeypatch,
        ucac4=[make_star(unique_number=1, ra=0.10, dec=0.0, vmag=7.6)],
        ybsc=[make_star(unique_number=2, ra=0.10, dec=0.0, vmag=5.09, b_v=0.0)],
    )
    out = reduce_catalogs(cast(Any, fake_obs), DEFAULT_CONFIG)
    assert len(out) == 1
    assert out[0].catalog_name == 'ucac4'
    assert out[0].photometry_corrected is True
    assert out[0].vmag == pytest.approx(5.09)


class _SizedByMagnitudeObs(FakeObs):
    """An observation whose PSF window is 9x9 for a star brighter than V 6 and 5x5 otherwise."""

    def star_psf_size(self, star: Any) -> tuple[int, int]:
        """Return the window of a star by its current magnitude."""
        return (9, 9) if star.vmag < 6.0 else (5, 5)


def _sized_obs(*, v_position: float | None = None) -> FakeObs:
    """Build a size-by-magnitude observation; a star at RA 0.1 or less sits at ``v_position``."""
    obs = _SizedByMagnitudeObs(
        data=np.zeros((100, 100), dtype=np.float64),
        extfov_margin_vu=(10, 10),
        ra_dec_limits_ext_rad=(0.0, 0.5, -0.1, 0.1),
        star_min_vmag=0.0,
        star_max_vmag=15.0,
    )
    if v_position is not None:
        obs.radec_to_uv = lambda ra, _dec, _tfrac: (50.0, v_position if ra < 0.1 + 5e-7 else 50.0)
    return obs


def test_reduce_catalogs_gives_a_corrected_star_the_window_of_its_corrected_magnitude(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A UCAC4 star listed at V 7.6 and corrected to V 5.09 takes the window of V 5.09."""
    install_fake_catalogs(
        monkeypatch,
        ucac4=[make_star(unique_number=1, ra=0.10, dec=0.0, vmag=7.6)],
        ybsc=[make_star(unique_number=2, ra=0.10, dec=0.0, vmag=5.09, b_v=0.0)],
    )
    out = reduce_catalogs(cast(Any, _sized_obs()), DEFAULT_CONFIG)
    assert out[0].psf_size == (9, 9)


def test_reduce_catalogs_drops_a_corrected_star_whose_new_window_spills_off_the_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A corrected star whose larger window leaves the extended frame is dropped.

    Row 109 is the last row, so a star at V 107.5 fits the 5x5 window of its listed
    magnitude and spills with the 9x9 window of its corrected one.  The reference sits a
    little east, where it fits.
    """
    install_fake_catalogs(
        monkeypatch,
        ucac4=[make_star(unique_number=1, ra=0.10, dec=0.0, vmag=7.6)],
        ybsc=[make_star(unique_number=2, ra=0.10 + 1e-6, dec=0.0, vmag=5.09, b_v=0.0)],
    )
    out = reduce_catalogs(cast(Any, _sized_obs(v_position=107.5)), DEFAULT_CONFIG)
    assert out == []


def test_reduce_catalogs_corrects_against_a_reference_brighter_than_the_camera_range(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A YBSC reference too bright for the camera still corrects its UCAC4 twin, and both drop.

    The camera takes V 0 to 9 with a color term of -0.5, so the YBSC star at V 0.5 and
    B - V 1.5 has a camera magnitude of -0.25.  Its UCAC4 twin lists V 6.0, which is in
    range, and would survive as a faint star if the reference never reached it.
    """
    obs = FakeObs(
        data=np.zeros((100, 100), dtype=np.float64),
        extfov_margin_vu=(10, 10),
        ra_dec_limits_ext_rad=(0.0, 0.5, -0.1, 0.1),
        star_min_vmag=0.0,
        star_max_vmag=9.0,
        color_term=-0.5,
    )
    install_fake_catalogs(
        monkeypatch,
        ucac4=[make_star(unique_number=1, ra=0.10, dec=0.0, vmag=6.0)],
        ybsc=[make_star(unique_number=2, ra=0.10, dec=0.0, vmag=0.5, b_v=1.5)],
    )
    out = reduce_catalogs(cast(Any, obs), DEFAULT_CONFIG)
    assert out == []


def test_reduce_catalogs_reads_a_reference_brighter_than_the_query_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reference below the first query bound still corrects its twin, and both drop.

    The camera takes V 6 to 9 with no color term, so the first YBSC query would start at 6.
    The YBSC star at V 5.09 is brighter than that, and its UCAC4 twin lists V 7.6, in range.
    """
    obs = FakeObs(
        data=np.zeros((100, 100), dtype=np.float64),
        extfov_margin_vu=(10, 10),
        ra_dec_limits_ext_rad=(0.0, 0.5, -0.1, 0.1),
        star_min_vmag=6.0,
        star_max_vmag=9.0,
    )
    install_fake_catalogs(
        monkeypatch,
        ucac4=[make_star(unique_number=1, ra=0.10, dec=0.0, vmag=7.6)],
        ybsc=[make_star(unique_number=2, ra=0.10, dec=0.0, vmag=5.09, b_v=0.0)],
    )
    out = reduce_catalogs(cast(Any, obs), DEFAULT_CONFIG)
    assert out == []


def test_reduce_catalogs_reads_a_reference_whose_window_spills_off_the_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A reference past the frame edge still corrects its twin, and both drop.

    The camera takes V 6 to 9, so the YBSC star at V 5.09 is a reference only.  Row 109 is
    the last row, and a star at V 107.5 has a 9x9 window at V 5.09 that spills and a 5x5
    window at V 7.6 that fits.  The reference is never drawn, so the edge cut leaves it,
    and the UCAC4 twin takes its magnitude, falls out of the range, and drops.
    """
    obs = _SizedByMagnitudeObs(
        data=np.zeros((100, 100), dtype=np.float64),
        extfov_margin_vu=(10, 10),
        ra_dec_limits_ext_rad=(0.0, 0.5, -0.1, 0.1),
        star_min_vmag=6.0,
        star_max_vmag=9.0,
    )
    obs.radec_to_uv = lambda _ra, _dec, _tfrac: (50.0, 107.5)
    install_fake_catalogs(
        monkeypatch,
        ucac4=[make_star(unique_number=1, ra=0.10, dec=0.0, vmag=7.6)],
        ybsc=[make_star(unique_number=2, ra=0.10, dec=0.0, vmag=5.09, b_v=0.0)],
    )
    out = reduce_catalogs(cast(Any, obs), DEFAULT_CONFIG)
    assert out == []


def test_reduce_catalogs_keeps_an_in_range_star_whose_twin_is_out_of_range(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A star in range in one catalog is not lost to its out-of-range twin in an earlier one.

    With a color term of -0.5 the Tycho-2 record, whose color is faked from its spectral
    class, has a camera magnitude below 0, and the YBSC record of the same star, at color
    0, has 0.3.  Tycho-2 comes first in the merge, so a reference left in it would shadow
    the YBSC record and then be cut, so the star would be gone.
    """
    obs = FakeObs(
        data=np.zeros((100, 100), dtype=np.float64),
        extfov_margin_vu=(10, 10),
        ra_dec_limits_ext_rad=(0.0, 0.5, -0.1, 0.1),
        star_min_vmag=0.0,
        star_max_vmag=9.0,
        color_term=-0.5,
    )
    install_fake_catalogs(
        monkeypatch,
        tycho2=[make_star(unique_number=1, ra=0.10, dec=0.0, vmag=0.2)],
        ybsc=[make_star(unique_number=2, ra=0.10, dec=0.0, vmag=0.3, b_v=0.0)],
    )
    out = reduce_catalogs(cast(Any, obs), DEFAULT_CONFIG)
    assert [star.catalog_name for star in out] == ['ybsc']


def test_reduce_catalogs_keeps_a_saturated_ucac4_star_inside_the_range(
    monkeypatch: pytest.MonkeyPatch, fake_obs: FakeObs
) -> None:
    """A saturated UCAC4 star whose magnitude lies in the usable range stays."""
    install_fake_catalogs(
        monkeypatch,
        ucac4=[make_star(unique_number=1, ra=0.10, dec=0.0, vmag=4.0)],
        ybsc=[make_star(unique_number=2, ra=0.40, dec=0.05, vmag=3.0, b_v=0.0)],
    )
    out = reduce_catalogs(cast(Any, fake_obs), DEFAULT_CONFIG)
    assert [star.unique_number for star in out if star.photometry_saturated] == [1]


def test_reduce_catalogs_drops_a_saturated_ucac4_star_left_past_the_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A bright UCAC4 star still past the limit after the correction leaves the star list.

    Its aperture magnitude is 7.5 and its APASS V 8.2, past the limit of 8.  No reference
    star lies near it, so the correction flags it saturated but leaves its magnitude at 8.2.
    """
    obs = FakeObs(
        data=np.zeros((100, 100), dtype=np.float64),
        extfov_margin_vu=(10, 10),
        ra_dec_limits_ext_rad=(0.0, 0.5, -0.1, 0.1),
        star_max_vmag=8.0,
    )
    install_fake_catalogs(
        monkeypatch,
        ucac4=[
            make_star(
                unique_number=1, ra=0.10, dec=0.0, vmag=7.5, apass_mag_v=8.2, apass_mag_v_sigma=0.05
            )
        ],
        ybsc=[make_star(unique_number=2, ra=0.40, dec=0.05, vmag=3.0, b_v=0.0)],
    )
    out = reduce_catalogs(cast(Any, obs), DEFAULT_CONFIG)
    assert [(star.catalog_name, star.unique_number) for star in out] == [('ybsc', 2)]


def test_reduce_catalogs_flags_bright_star_without_ybsc_match(
    monkeypatch: pytest.MonkeyPatch, fake_obs: FakeObs
) -> None:
    """A bright UCAC4 star with no co-located YBSC record is flagged saturated."""
    install_fake_catalogs(
        monkeypatch,
        ucac4=[make_star(unique_number=1, ra=0.10, dec=0.0, vmag=4.0)],
        ybsc=[make_star(unique_number=2, ra=0.40, dec=0.05, vmag=3.0, b_v=0.0)],
    )
    out = reduce_catalogs(cast(Any, fake_obs), DEFAULT_CONFIG)
    corrected = next(s for s in out if s.catalog_name == 'ucac4')
    assert corrected.photometry_saturated is True


def test_reduce_catalogs_flags_bright_star_when_reference_field_empty(
    monkeypatch: pytest.MonkeyPatch, fake_obs: FakeObs
) -> None:
    """A bright UCAC4 star is flagged even when the field has no reference at all.

    The reference catalogs are configured but return no in-field records, so
    the correction runs on an empty reference and flags the bright UCAC4
    record as saturated rather than silently trusting its aperture magnitude.
    """
    install_fake_catalogs(
        monkeypatch,
        ucac4=[make_star(unique_number=1, ra=0.10, dec=0.0, vmag=4.0)],
    )
    out = reduce_catalogs(cast(Any, fake_obs), DEFAULT_CONFIG)
    corrected = next(s for s in out if s.catalog_name == 'ucac4')
    assert corrected.photometry_saturated is True


def test_reduce_catalogs_corrects_saturated_ucac4_against_tycho2(
    monkeypatch: pytest.MonkeyPatch, fake_obs: FakeObs
) -> None:
    """A saturated UCAC4 star beyond YBSC reach is corrected against Tycho-2.

    YBSC is empty here (the star sits past YBSC completeness); Tycho-2
    supplies the true magnitude, which the UCAC4 record adopts.
    """
    install_fake_catalogs(
        monkeypatch,
        ucac4=[make_star(unique_number=1, ra=0.10, dec=0.0, vmag=7.7)],
        tycho2=[make_star(unique_number=2, ra=0.10, dec=0.0, vmag=6.9)],
    )
    out = reduce_catalogs(cast(Any, fake_obs), DEFAULT_CONFIG)
    ucac4 = next(s for s in out if s.catalog_name == 'ucac4')
    assert ucac4.vmag == pytest.approx(6.9)


def test_reduce_catalogs_tycho2_correction_flags_corrected(
    monkeypatch: pytest.MonkeyPatch, fake_obs: FakeObs
) -> None:
    """A UCAC4 star corrected against Tycho-2 carries the corrected flag."""
    install_fake_catalogs(
        monkeypatch,
        ucac4=[make_star(unique_number=1, ra=0.10, dec=0.0, vmag=7.7)],
        tycho2=[make_star(unique_number=2, ra=0.10, dec=0.0, vmag=6.9)],
    )
    out = reduce_catalogs(cast(Any, fake_obs), DEFAULT_CONFIG)
    ucac4 = next(s for s in out if s.catalog_name == 'ucac4')
    assert ucac4.photometry_corrected is True


def test_reduce_catalogs_does_not_flag_genuine_faint_star(
    monkeypatch: pytest.MonkeyPatch, fake_obs: FakeObs
) -> None:
    """A genuine V7 to V8 star Tycho-2 covers is not flagged saturated.

    The UCAC4 reading agrees with Tycho-2, so the star takes Tycho-2's V and
    is not flagged, even though YBSC (empty here) does not reach it.
    """
    install_fake_catalogs(
        monkeypatch,
        ucac4=[make_star(unique_number=1, ra=0.10, dec=0.0, vmag=7.3)],
        tycho2=[make_star(unique_number=2, ra=0.10, dec=0.0, vmag=7.3)],
    )
    out = reduce_catalogs(cast(Any, fake_obs), DEFAULT_CONFIG)
    survivor = out[0]
    assert survivor.photometry_saturated is False
