"""Tests for the catalog stars a simulated twin holds."""

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from oops.fov import FlatFOV

from spindoctor.config import DEFAULT_CONFIG
from spindoctor.sim import twin_stars
from spindoctor.sim.twin_stars import (
    TWIN_CATALOG_FAINT_LIMIT_VMAG,
    select_twin_stars,
    stars_behind_a_body_or_ring,
    twin_faint_cutoff_vmag,
    twin_sky_counts,
    twin_star_name,
)

_NAC_FULL = (1024, 1024)


@dataclass
class _Star:
    """A navigator catalog star record carrying the fields read by a twin's star list."""

    v: float
    u: float
    vmag: float | None = 9.0
    unique_number: int | None = 7
    catalog_name: str = 'ucac4'
    spectral_class: str | None = 'K0'


class _FakeBackplane:
    """A backplane over a fake Saturn frame, read at the meshgrid's samples.

    Saturn's disc covers every sample left of u = 300, and the B ring covers every
    sample past v = 900.  Every other sample lies on the ring plane outside the opaque
    annuli, at 150,000 km, where no body or ring hides a star.  The answers depend only on
    where a sample lies.
    """

    def __init__(self, obs: Any, meshgrid: Any) -> None:
        del obs
        uv = np.asarray(meshgrid.uv.vals, dtype=np.float64)
        self._u = uv[..., 0]
        self._v = uv[..., 1]

    def where_intercepted(self, body_name: str) -> SimpleNamespace:
        """Saturn's disc, and no other body."""
        on_disc = self._u < 300.0 if body_name == 'SATURN' else np.zeros(self._u.shape, bool)
        return SimpleNamespace(vals=on_disc)

    def ring_radius(self, ring_target: str) -> SimpleNamespace:
        """The B ring's radius at samples past v = 900, and 150,000 km at the others."""
        del ring_target
        return SimpleNamespace(vals=np.where(self._v > 900.0, 100_000.0, 150_000.0), mask=False)


def _saturn_frame() -> Any:
    """A fake observation of Saturn with a 1024 pixel flat field of view."""
    return SimpleNamespace(
        fov=FlatFOV((1e-5, 1e-5), _NAC_FULL),
        closest_planet='SATURN',
        candidate_bodies=lambda config: ['SATURN'],
        is_in_oops=lambda name: True,
    )


def test_the_twin_faint_cutoff_is_a_finite_magnitude_for_a_nac_frame() -> None:
    """The cutoff resolves a typed scene end to end for a full NAC frame."""
    cutoff = twin_faint_cutoff_vmag('coiss_nac', 1.0, _NAC_FULL)
    assert np.isfinite(cutoff)
    assert cutoff > 5.0


def test_stars_behind_the_planet_or_an_opaque_ring_are_hidden(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A star on the disc or on the B ring is hidden; one on open ring plane is not."""
    monkeypatch.setattr(twin_stars, 'Backplane', _FakeBackplane)
    stars = [_Star(v=500.0, u=100.0), _Star(v=500.0, u=600.0), _Star(v=980.0, u=600.0)]
    hidden = stars_behind_a_body_or_ring(_saturn_frame(), DEFAULT_CONFIG, stars)
    assert hidden == [True, False, True]


def test_a_frame_with_no_stars_hides_none() -> None:
    """An empty star list gives an empty answer without building a backplane."""
    assert stars_behind_a_body_or_ring(_saturn_frame(), DEFAULT_CONFIG, []) == []


def test_a_twin_star_is_named_by_its_catalog_and_number() -> None:
    """The scene name is the upper-case catalog, a hyphen, and the catalog number."""
    assert twin_star_name(_Star(v=0.0, u=0.0, unique_number=123, catalog_name='ucac4')) == (
        'UCAC4-123'
    )


def test_the_selection_keeps_each_visible_star_above_the_cutoff_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A hidden star, a repeat, and a star fainter than the cutoff are all left out."""
    bright = _Star(v=10.0, u=20.0, vmag=8.0, unique_number=1)
    repeat = _Star(v=10.0, u=20.0, vmag=8.0, unique_number=1)
    faint = _Star(v=30.0, u=40.0, vmag=16.0, unique_number=2)
    behind = _Star(v=50.0, u=60.0, vmag=7.0, unique_number=3)
    other = _Star(v=70.0, u=80.0, vmag=9.0, unique_number=4)
    stars = [bright, repeat, faint, behind, other]
    monkeypatch.setattr(twin_stars, 'twin_faint_cutoff_vmag', lambda *args: 15.0)
    monkeypatch.setattr(twin_stars, 'reduce_catalogs', lambda obs, config: stars)
    monkeypatch.setattr(
        twin_stars,
        'stars_behind_a_body_or_ring',
        lambda obs, config, listed: [star is behind for star in listed],
    )
    obs = SimpleNamespace(data_shape_vu=_NAC_FULL)
    selection = select_twin_stars(obs, instrument='coiss_nac', exposure_sec=1.0)  # type: ignore[arg-type]
    assert selection.stars == [bright, other]
    assert selection.faint_cutoff_vmag == 15.0


def test_the_deep_catalog_observation_has_no_bright_bound_and_the_callers_faint_one() -> None:
    """A twin draws every star that the sky holds, so the wrapper drops the navigator's bound."""
    obs = SimpleNamespace(star_min_usable_vmag=lambda: 0.0, star_max_usable_vmag=lambda: 12.0)
    wrapped = twin_stars._DeepCatalogObs(obs, 15.0)  # type: ignore[arg-type]
    assert wrapped.star_min_usable_vmag() < -26.8
    assert wrapped.star_max_usable_vmag() == 15.0
    assert obs.star_min_usable_vmag() == 0.0


def test_the_uncapped_config_lifts_the_cap_where_the_reduction_reads_it() -> None:
    """The reduction reads ``sky.stars.max_stars``, and the wrapper does not report a cap there."""
    wrapped = twin_stars._UncappedConfig(DEFAULT_CONFIG)
    assert DEFAULT_CONFIG.sky.stars.max_stars < 1_000_000
    assert wrapped.sky.stars.max_stars > 1_000_000_000


def test_the_uncapped_config_keeps_every_other_setting() -> None:
    """The cap is the only setting that changes, among the star settings and elsewhere."""
    wrapped = twin_stars._UncappedConfig(DEFAULT_CONFIG)
    assert wrapped.sky.planets == DEFAULT_CONFIG.sky.planets
    assert wrapped.sky.stars.proper_motion == DEFAULT_CONFIG.sky.stars.proper_motion
    assert wrapped.sky.stars.body_conflict_margin == DEFAULT_CONFIG.sky.stars.body_conflict_margin


def test_the_selection_uses_the_supplied_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """The reduction and the hidden-star test both read the caller's config."""
    seen: dict[str, Any] = {}

    def reduce(obs: Any, config: Any) -> list[Any]:
        seen['reduce'] = config
        return []

    def hidden(obs: Any, config: Any, listed: Any) -> list[bool]:
        seen['hidden'] = config
        return []

    monkeypatch.setattr(twin_stars, 'twin_faint_cutoff_vmag', lambda *args: 15.0)
    monkeypatch.setattr(twin_stars, 'reduce_catalogs', reduce)
    monkeypatch.setattr(twin_stars, 'stars_behind_a_body_or_ring', hidden)
    mine = SimpleNamespace(sky=SimpleNamespace(stars=SimpleNamespace(max_stars=3)))
    obs = SimpleNamespace(data_shape_vu=_NAC_FULL)
    select_twin_stars(obs, instrument='coiss_nac', exposure_sec=1.0, config=mine)  # type: ignore[arg-type]
    assert seen['hidden'] is mine
    assert seen['reduce']._config is mine


def _pointing_at_the_south_galactic_pole() -> Any:
    """A fake observation whose frame center is the south galactic pole, in radians."""
    return SimpleNamespace(
        center_ra_dec=lambda apparent: (np.radians(12.85948), np.radians(-27.12825))
    )


def test_a_cutoff_past_the_catalog_limit_adds_the_sky_stars_past_it() -> None:
    """The block sets the frame's absolute galactic latitude and the catalog's limit."""
    block = twin_sky_counts(_pointing_at_the_south_galactic_pole(), 20.0)
    assert block == {
        'galactic_latitude_deg': 90.0,
        'bright_limit_vmag': TWIN_CATALOG_FAINT_LIMIT_VMAG,
    }


def test_a_cutoff_at_the_catalog_limit_adds_no_sky_stars() -> None:
    """A cutoff at the limit leaves every star to the catalog, so no block is made."""
    obs = _pointing_at_the_south_galactic_pole()
    assert twin_sky_counts(obs, TWIN_CATALOG_FAINT_LIMIT_VMAG) is None


def test_the_selection_holds_the_sky_block_of_its_cutoff(monkeypatch: pytest.MonkeyPatch) -> None:
    """The selection carries the block given by the sky function for its own cutoff."""
    monkeypatch.setattr(twin_stars, 'twin_faint_cutoff_vmag', lambda *args: 15.0)
    monkeypatch.setattr(twin_stars, 'reduce_catalogs', lambda obs, config: [])
    monkeypatch.setattr(twin_stars, 'stars_behind_a_body_or_ring', lambda obs, config, listed: [])
    monkeypatch.setattr(twin_stars, 'twin_sky_counts', lambda obs, cutoff: {'cutoff': cutoff})
    obs = SimpleNamespace(data_shape_vu=_NAC_FULL)
    selection = select_twin_stars(obs, instrument='coiss_nac', exposure_sec=1.0)  # type: ignore[arg-type]
    assert selection.sky_counts == {'cutoff': 15.0}


def test_a_selection_with_a_sky_block_keeps_catalog_stars_only_to_the_catalog_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The count law draws the stars past the limit, so the catalog's copies are left out."""
    within = _Star(v=10.0, u=20.0, vmag=TWIN_CATALOG_FAINT_LIMIT_VMAG, unique_number=1)
    past = _Star(v=30.0, u=40.0, vmag=TWIN_CATALOG_FAINT_LIMIT_VMAG + 0.5, unique_number=2)
    monkeypatch.setattr(twin_stars, 'twin_faint_cutoff_vmag', lambda *args: 18.0)
    monkeypatch.setattr(twin_stars, 'reduce_catalogs', lambda obs, config: [within, past])
    monkeypatch.setattr(
        twin_stars, 'stars_behind_a_body_or_ring', lambda obs, config, listed: [False] * len(listed)
    )
    monkeypatch.setattr(twin_stars, 'twin_sky_counts', lambda obs, cutoff: {'cutoff': cutoff})
    obs = SimpleNamespace(data_shape_vu=_NAC_FULL)
    selection = select_twin_stars(obs, instrument='coiss_nac', exposure_sec=1.0)  # type: ignore[arg-type]
    assert selection.stars == [within]
