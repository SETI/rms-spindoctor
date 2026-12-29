"""Tests for ``spindoctor.nav_model.stars.catalog.catalog_query`` using shims.

These tests drive ``stars_in_extfov`` against a fake catalog (via
:func:`tests.shims.install_fake_catalogs`) and a fake observation (via
:class:`tests.shims.FakeObs`), so the UCAC4 / Tycho-2 / YBSC branches and the
FOV-projection edge culling are exercised without real catalog data or SPICE.
"""

from __future__ import annotations

import copy
from collections.abc import Iterator
from typing import Any, cast

import numpy as np
import pytest
from tests.shims import FakeObs, install_fake_catalogs, make_star

from spindoctor.config import DEFAULT_CONFIG
from spindoctor.nav_model.stars.catalog.catalog_query import (
    _find_stars_in_one_catalog,
    stars_in_extfov,
)
from spindoctor.support import star_catalogs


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


def _red_ybsc_query(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Return what a query for camera magnitudes 0-8, color term -0.5, keeps of a red star.

    The YBSC star has V 8.4 and B - V 1.0, so its camera magnitude is 7.9.
    """
    obs = FakeObs(
        data=np.zeros((100, 100), dtype=np.float64),
        extfov_margin_vu=(10, 10),
        ra_dec_limits_ext_rad=(0.0, 0.5, -0.1, 0.1),
        star_max_vmag=8.0,
        color_term=-0.5,
    )
    install_fake_catalogs(
        monkeypatch, ybsc=[make_star(unique_number=1, ra=0.1, dec=0.0, vmag=8.4, b_v=1.0)]
    )
    return stars_in_extfov(
        cast(Any, obs), DEFAULT_CONFIG, catalog_name='ybsc', mag_min=0.0, mag_max=8.0
    )


def _ucac4_window(monkeypatch: pytest.MonkeyPatch, fake_obs: FakeObs, **star: object) -> list[Any]:
    """Return what a UCAC4 query for Johnson V 0-15 keeps of one fake UCAC4 star."""
    install_fake_catalogs(monkeypatch, ucac4=[make_star(unique_number=1, ra=0.1, dec=0.0, **star)])
    return stars_in_extfov(
        cast(Any, fake_obs), DEFAULT_CONFIG, catalog_name='ucac4', mag_min=0.0, mag_max=15.0
    )


def _edge_star_query(monkeypatch: pytest.MonkeyPatch, *, position_only: bool) -> list[Any]:
    """Query one in-range YBSC star whose PSF window spills off the extended frame."""
    obs = FakeObs(
        data=np.zeros((100, 100), dtype=np.float64),
        extfov_margin_vu=(0, 0),
        ra_dec_limits_ext_rad=(0.0, 0.5, -0.1, 0.1),
        star_max_vmag=8.0,
        color_term=0.0,
    )
    obs.radec_to_uv = lambda _ra, _dec, _tfrac: (60.5, 1.5)
    install_fake_catalogs(
        monkeypatch, ybsc=[make_star(unique_number=1, ra=0.1, dec=0.0, vmag=5.0, b_v=0.0)]
    )
    return stars_in_extfov(
        cast(Any, obs),
        DEFAULT_CONFIG,
        catalog_name='ybsc',
        mag_min=0.0,
        mag_max=8.0,
        position_only=position_only,
    )


def test_stars_in_extfov_drops_an_edge_star_whose_psf_window_spills(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A star whose PSF window runs off the extended frame is dropped by default."""
    assert _edge_star_query(monkeypatch, position_only=False) == []


def test_stars_in_extfov_position_only_keeps_an_edge_star(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A position-only query keeps a star whose PSF window runs off the extended frame."""
    assert len(_edge_star_query(monkeypatch, position_only=True)) == 1


def test_find_stars_in_one_catalog_rejects_invalid_catalog_name(fake_obs: FakeObs) -> None:
    """An unknown catalog name raises ``ValueError`` naming the bad string."""
    obs: Any = fake_obs
    config: Any = object()
    with pytest.raises(ValueError, match=r"Invalid star catalog: 'klingon'"):
        _find_stars_in_one_catalog(
            obs=obs,
            config=config,
            catalog_name=cast(Any, 'klingon'),
            ra_min=0.0,
            ra_max=1.0,
            dec_min=0.0,
            dec_max=1.0,
            mag_min=0.0,
            mag_max=20.0,
            catalog_mag_min=0.0,
            catalog_mag_max=20.0,
            radec_movement=None,
        )


def test_stars_in_extfov_returns_records_from_fake_ucac4(
    monkeypatch: pytest.MonkeyPatch, fake_obs: FakeObs
) -> None:
    """A fake UCAC4 with one star in the box yields one reduced record."""
    install_fake_catalogs(
        monkeypatch,
        ucac4=[make_star(unique_number=1, ra=0.1, dec=0.0, vmag=5.0)],
    )
    out = stars_in_extfov(
        cast(Any, fake_obs),
        DEFAULT_CONFIG,
        catalog_name='ucac4',
        mag_min=0.0,
        mag_max=15.0,
    )
    assert len(out) == 1
    star = out[0]
    assert star.unique_number == 1
    assert star.catalog_name == 'ucac4'
    assert star.dn > 0.0
    # The FOV projection populates u, v, move_u, move_v.
    assert star.u != 0.0 or star.v != 0.0


def test_stars_in_extfov_keeps_ucac4_star_by_johnson_v(
    monkeypatch: pytest.MonkeyPatch, fake_obs: FakeObs
) -> None:
    """A UCAC4 star whose aperture magnitude is past the window but whose V is inside is kept."""
    out = _ucac4_window(monkeypatch, fake_obs, vmag=15.1, apass_mag_v=14.95, apass_mag_v_sigma=0.05)
    assert len(out) == 1


def test_stars_in_extfov_drops_ucac4_star_by_johnson_v(
    monkeypatch: pytest.MonkeyPatch, fake_obs: FakeObs
) -> None:
    """A UCAC4 star whose aperture magnitude is inside the window but whose V is past it drops."""
    out = _ucac4_window(monkeypatch, fake_obs, vmag=14.95)
    assert out == []


def test_stars_in_extfov_keeps_a_star_by_its_camera_magnitude(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A star past the window in V but inside it in camera magnitude is kept."""
    assert len(_red_ybsc_query(monkeypatch)) == 1


def test_stars_in_extfov_gives_a_star_the_dn_of_its_camera_magnitude(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A star's ``dn`` follows its camera magnitude, not its V."""
    assert _red_ybsc_query(monkeypatch)[0].dn == pytest.approx(2.512 ** -(7.9 - 4.0))


def test_stars_in_extfov_keeps_ucac4_aperture_magnitude(
    monkeypatch: pytest.MonkeyPatch, fake_obs: FakeObs
) -> None:
    """A reduced UCAC4 star keeps its aperture magnitude beside its Johnson V."""
    out = _ucac4_window(monkeypatch, fake_obs, vmag=12.0, apass_mag_v=12.3, apass_mag_v_sigma=0.05)
    assert out[0].catalog_vmag == pytest.approx(12.0)


def test_stars_in_extfov_derives_ucac4_spectral_class_from_its_color(
    monkeypatch: pytest.MonkeyPatch, fake_obs: FakeObs
) -> None:
    """A UCAC4 star's spectral class follows the color its Johnson photometry gives."""
    out = _ucac4_window(
        monkeypatch,
        fake_obs,
        vmag=12.0,
        spectral_class='M0',
        apass_mag_v=12.3,
        apass_mag_v_sigma=0.05,
        apass_mag_b=12.3,
        apass_mag_b_sigma=0.05,
    )
    assert out[0].spectral_class == 'A0'


def test_stars_in_extfov_drops_stars_outside_ra_window(
    monkeypatch: pytest.MonkeyPatch, fake_obs: FakeObs
) -> None:
    """Stars outside the configured RA limits are excluded by the catalog filter."""
    install_fake_catalogs(
        monkeypatch,
        ucac4=[make_star(unique_number=1, ra=10.0, dec=0.0, vmag=5.0)],
    )
    out = stars_in_extfov(
        cast(Any, fake_obs),
        DEFAULT_CONFIG,
        catalog_name='ucac4',
        mag_min=0.0,
        mag_max=15.0,
    )
    assert out == []


def test_stars_in_extfov_drops_unfittable_johnson_b_in_ybsc(
    monkeypatch: pytest.MonkeyPatch, fake_obs: FakeObs
) -> None:
    """YBSC's ``b_v``-based johnson-mag fill path is exercised."""
    install_fake_catalogs(
        monkeypatch,
        ybsc=[make_star(unique_number=1, ra=0.1, dec=0.0, vmag=5.0, b_v=0.65, name='Sirius')],
    )
    out = stars_in_extfov(
        cast(Any, fake_obs),
        DEFAULT_CONFIG,
        catalog_name='ybsc',
        mag_min=0.0,
        mag_max=15.0,
    )
    assert len(out) == 1
    assert out[0].johnson_mag_v == 5.0
    assert out[0].johnson_mag_b == pytest.approx(5.65)


def test_stars_in_extfov_tycho2_drops_johnson_mags(
    monkeypatch: pytest.MonkeyPatch, fake_obs: FakeObs
) -> None:
    """Tycho-2's per-catalog ``johnson_mag_*`` clearing path is exercised.

    The shim runs through the production code's tycho2 branch, which
    explicitly clears johnson_mag_v / johnson_mag_b before the
    fill-from-spectral-class path runs.  After reduction those fields
    are populated from the configured ``default_star_class``.
    """
    install_fake_catalogs(
        monkeypatch,
        tycho2=[make_star(unique_number=1, ra=0.1, dec=0.0, vmag=5.0)],
    )
    out = stars_in_extfov(
        cast(Any, fake_obs),
        DEFAULT_CONFIG,
        catalog_name='tycho2',
        mag_min=0.0,
        mag_max=15.0,
    )
    assert len(out) == 1
    # The fill-from-default path runs because tycho2 cleared the
    # johnson_mag_* fields; johnson_mag_faked is True after reduction.
    assert out[0].johnson_mag_faked is True


def test_stars_in_extfov_skips_records_with_missing_radec(
    monkeypatch: pytest.MonkeyPatch, fake_obs: FakeObs
) -> None:
    """Records whose RA / DEC / vmag is ``None`` are skipped by the reduction."""
    install_fake_catalogs(
        monkeypatch,
        ucac4=[
            make_star(unique_number=1, ra=0.05, dec=0.05, vmag=5.0),
            # The catalog filter drops records with ``vmag is None`` before
            # they ever reach the reduction; an additional ``ra is None``
            # record is dropped by the ``ra is None`` skip in the reduction
            # body.  Construct a record post-filter by mutating after the
            # fact (the dataclass allows it).
        ],
    )
    # Inject a star whose ``ra`` is None into the FakeStarCatalog list so
    # the post-filter reduction loop hits the early-skip branch.  The
    # patched getter is reached via dynamic attribute lookup on the
    # star-catalogs module so monkeypatch's swap is honored.
    cat = cast(Any, star_catalogs).get_ucac4_catalog()
    bad = make_star(unique_number=2, ra=0.05, dec=0.05, vmag=5.0)
    bad.ra = None
    cat.stars.append(bad)
    out = stars_in_extfov(
        cast(Any, fake_obs),
        DEFAULT_CONFIG,
        catalog_name='ucac4',
        mag_min=0.0,
        mag_max=15.0,
    )
    # Only the well-formed star survives.
    assert len(out) == 1
    assert out[0].unique_number == 1


def test_stars_in_extfov_supplies_default_temperature_when_missing(
    monkeypatch: pytest.MonkeyPatch, fake_obs: FakeObs
) -> None:
    """A star with ``temperature=None`` is filled with the default star class."""
    star = make_star(unique_number=1, ra=0.1, dec=0.0, vmag=5.0)
    star.temperature = None
    star.spectral_class = None
    install_fake_catalogs(monkeypatch, ucac4=[star])
    out = stars_in_extfov(
        cast(Any, fake_obs),
        DEFAULT_CONFIG,
        catalog_name='ucac4',
        mag_min=0.0,
        mag_max=15.0,
    )
    assert len(out) == 1
    assert out[0].temperature_faked is True
    assert out[0].temperature is not None
    assert out[0].spectral_class == DEFAULT_CONFIG.sky.stars.default_star_class


def test_stars_in_extfov_handles_star_without_name_attribute(
    monkeypatch: pytest.MonkeyPatch, fake_obs: FakeObs
) -> None:
    """A star with no ``name`` attribute is given an empty name.

    The reduction reads the name with ``getattr(star, 'name', None)``, so a
    catalog record that does not expose a ``name`` field at all comes out
    the same as one whose name is an empty string.
    """

    class _NoNameStar:
        unique_number = 99
        catalog_name = ''
        pretty_name = ''
        ra = 0.05
        dec = 0.05
        vmag = 5.0
        b_v = 0.5
        johnson_mag_v: float | None = None
        johnson_mag_b: float | None = None
        johnson_mag_faked = False
        spectral_class = 'G0'
        temperature: float | None = 5800.0
        temperature_faked = False
        ra_pm = 0.0
        dec_pm = 0.0
        psf_size = (5, 5)
        u = 0.0
        v = 0.0
        move_u = 0.0
        move_v = 0.0
        dn = 0.0
        conflicts = ''
        diff_u = 0.0
        diff_v = 0.0
        apass_mag_v = None
        apass_mag_v_sigma = None
        apass_mag_b = None
        apass_mag_b_sigma = None
        twomass_mag_j = None
        twomass_mag_k = None
        twomass_ph_qual_j = None
        twomass_ph_qual_k = None

        def ra_dec_with_pm(self, _tdb: float) -> tuple[float, float]:
            return self.ra, self.dec

        # Note: no ``name`` attribute; ``star.name`` raises AttributeError.

    install_fake_catalogs(monkeypatch, ucac4=[cast(Any, _NoNameStar())])
    out = stars_in_extfov(
        cast(Any, fake_obs),
        DEFAULT_CONFIG,
        catalog_name='ucac4',
        mag_min=0.0,
        mag_max=15.0,
    )
    assert len(out) == 1
    assert out[0].name == ''


def test_stars_in_extfov_with_radec_movement_sets_the_signed_movement(
    monkeypatch: pytest.MonkeyPatch, fake_obs: FakeObs
) -> None:
    """A ``radec_movement`` of (+0.001, +0.002) rad moves the star by the projected difference.

    The projection gives ``u = 500 * ra`` and ``v = 50 - 400 * dec`` whatever the exposure
    fraction, so the only movement a star can show is the one the query asks for: the
    start is half the movement before the star and the end half after, which is
    ``+1.0`` in u and ``-1.6`` in v.  A query that ignored the argument would read zero.
    """
    fake_obs.radec_to_uv = lambda ra, dec, _tfrac: (500.0 * ra, 50.0 - 400.0 * dec)
    install_fake_catalogs(
        monkeypatch,
        ucac4=[make_star(unique_number=1, ra=0.1, dec=0.0, vmag=5.0)],
    )
    out = stars_in_extfov(
        cast(Any, fake_obs),
        DEFAULT_CONFIG,
        catalog_name='ucac4',
        mag_min=0.0,
        mag_max=15.0,
        radec_movement=(0.001, 0.002),
    )
    assert out[0].move_u == pytest.approx(1.0)
    assert out[0].move_v == pytest.approx(-1.6)


def test_stars_in_extfov_returns_empty_when_every_star_drops_pre_projection(
    monkeypatch: pytest.MonkeyPatch, fake_obs: FakeObs
) -> None:
    """A reduction whose every record is dropped lands in the empty-projection branch.

    Inject a star that the catalog filter passes (RA / DEC / vmag in
    range) but whose ``ra`` is set to ``None`` after filtering so the
    reduction's ``ra is None`` skip drops it before
    ``_project_stars_to_fov`` runs.  The projection helper sees an empty
    list and returns ``[]`` directly via the early-return branch.
    """
    install_fake_catalogs(
        monkeypatch,
        ucac4=[make_star(unique_number=1, ra=0.05, dec=0.05, vmag=5.0)],
    )
    cat = cast(Any, star_catalogs).get_ucac4_catalog()
    cat.stars[0].ra = None
    out = stars_in_extfov(
        cast(Any, fake_obs),
        DEFAULT_CONFIG,
        catalog_name='ucac4',
        mag_min=0.0,
        mag_max=15.0,
    )
    assert out == []


def test_stars_in_extfov_defensive_none_filter_in_reduction_body(
    monkeypatch: pytest.MonkeyPatch, fake_obs: FakeObs
) -> None:
    """The production reduction's None-filter drops records the catalog yields.

    The shim catalog yields every record, including one with a None vmag.
    The Tycho-2 branch passes that record on without doing arithmetic on it,
    so the reduction's own ``vmag`` guard is what drops it.
    """
    bad = make_star(unique_number=2, ra=0.05, dec=0.05, vmag=5.0)
    bad.vmag = None  # pass through find_stars's yield-anyway branch
    good = make_star(unique_number=1, ra=0.05, dec=0.05, vmag=5.0)
    install_fake_catalogs(monkeypatch, tycho2=[good, bad])
    out = stars_in_extfov(
        cast(Any, fake_obs),
        DEFAULT_CONFIG,
        catalog_name='tycho2',
        mag_min=0.0,
        mag_max=15.0,
    )
    assert [s.unique_number for s in out] == [1]


def test_stars_in_extfov_ybsc_skips_records_with_none_vmag(
    monkeypatch: pytest.MonkeyPatch, fake_obs: FakeObs
) -> None:
    """YBSC's per-record vmag-None skip is exercised by a None-vmag record."""
    bad = make_star(unique_number=2, ra=0.05, dec=0.05, vmag=5.0, b_v=0.65)
    bad.vmag = None
    install_fake_catalogs(monkeypatch, ybsc=[bad])
    out = stars_in_extfov(
        cast(Any, fake_obs),
        DEFAULT_CONFIG,
        catalog_name='ybsc',
        mag_min=0.0,
        mag_max=15.0,
    )
    assert out == []


def test_stars_in_extfov_ybsc_leaves_the_catalogs_own_record_unchanged(
    monkeypatch: pytest.MonkeyPatch, fake_obs: FakeObs
) -> None:
    """A YBSC reader that yields its stored record is not written to by a query."""
    stored = make_star(unique_number=1, ra=0.1, dec=0.0, vmag=5.0, b_v=0.5)
    before = copy.deepcopy(vars(stored))

    class _SharedRecordCatalog:
        def find_stars(self, **_: object) -> Iterator[Any]:
            yield stored

    monkeypatch.setattr(
        'spindoctor.support.star_catalogs.get_ybsc_catalog',
        _SharedRecordCatalog,
    )
    stars_in_extfov(
        cast(Any, fake_obs), DEFAULT_CONFIG, catalog_name='ybsc', mag_min=0.0, mag_max=15.0
    )
    assert vars(stored) == before


def test_stars_in_extfov_ybsc_uses_vmag_for_johnson_mag_b_when_no_b_v(
    monkeypatch: pytest.MonkeyPatch, fake_obs: FakeObs
) -> None:
    """A YBSC record with ``b_v=None`` populates ``johnson_mag_b`` from ``vmag``."""
    install_fake_catalogs(
        monkeypatch,
        ybsc=[make_star(unique_number=1, ra=0.1, dec=0.0, vmag=5.0, b_v=None)],
    )
    out = stars_in_extfov(
        cast(Any, fake_obs),
        DEFAULT_CONFIG,
        catalog_name='ybsc',
        mag_min=0.0,
        mag_max=15.0,
    )
    assert len(out) == 1
    assert out[0].johnson_mag_b == 5.0  # mirrors johnson_mag_v


@pytest.mark.parametrize(
    ('axis', 'side', 'offset', 'at_tfrac', 'expected_count'),
    [
        ('v', 'high', 0.8, None, 1),
        ('v', 'high', 1.0, None, 0),
        ('v', 'low', -0.4, None, 0),
        ('v', 'low', 0.0, None, 1),
        ('u', 'high', 1.0, None, 0),
        ('v', 'high', 1.0, 0.0, 0),
        ('v', 'high', 1.0, 1.0, 0),
    ],
    ids=[
        'high-fits-in-outer-half-pixel',
        'high-spills',
        'low-spills',
        'low-fits-in-outer-half-pixel',
        'u-high-spills',
        'start-spills',
        'end-spills',
    ],
)
def test_edge_gate_keeps_a_star_whose_psf_window_fits(
    monkeypatch: pytest.MonkeyPatch,
    axis: str,
    side: str,
    offset: float,
    at_tfrac: float | None,
    expected_count: int,
) -> None:
    """The extfov edge gate follows the pixel the PSF window is drawn on.

    A 100-row frame padded by 10 spans rows -10 through 109, and a 5x5 window reaches
    two rows either side of the pixel that contains its star, which is the floor of the
    star's pixel corner coordinate.  A star at V 107.8 is in pixel 107, its window ends on
    row 109, and it fits though it is in the outer half pixel the bound would reject; at V
    108.0 the window ends on row 110 and spills.  The low side reads the same from row -10,
    and the start and end positions of the exposure are held to the same rule.  A case
    with ``at_tfrac`` sets the position only at that point of the exposure.
    """
    obs = FakeObs(
        data=np.zeros((100, 100), dtype=np.float64),
        extfov_margin_vu=(10, 10),
        ra_dec_limits_ext_rad=(0.0, 0.5, -0.1, 0.1),
        star_min_vmag=0.0,
        star_max_vmag=15.0,
    )
    half = obs.star_psf_size(None)[0] // 2
    # ``offset`` is measured from the edge pixel the window just reaches: the last row
    # less the half-size on the high side, the first row plus it on the low side.
    if side == 'low':
        edge = (obs.extfov_v_min if axis == 'v' else obs.extfov_u_min) + half
    else:
        edge = (obs.extfov_v_max if axis == 'v' else obs.extfov_u_max) - half
    bad = edge + offset

    def project(_ra: float, _dec: float, tfrac: float) -> tuple[float, float]:
        position = bad if at_tfrac is None or tfrac == at_tfrac else 50.0
        return (position, 50.0) if axis == 'u' else (50.0, position)

    obs.radec_to_uv = project
    install_fake_catalogs(
        monkeypatch,
        ucac4=[make_star(unique_number=1, ra=0.1, dec=0.0, vmag=5.0)],
    )
    out = stars_in_extfov(
        cast(Any, obs),
        DEFAULT_CONFIG,
        catalog_name='ucac4',
        mag_min=0.0,
        mag_max=15.0,
    )
    assert len(out) == expected_count
