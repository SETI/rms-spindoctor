"""Tests for the rings of a simulated twin of a real frame.

The optical-depth table and the script that builds it are checked here without the
archive; the rebuild from the Voyager volume is an integration test.
"""

from __future__ import annotations

import importlib.util
import math
import os
import sys
from itertools import pairwise
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from spindoctor.sim.render.rings.photometry import ring_reflection_factor
from spindoctor.sim.scene.truth_ring import DEFAULT_RING_PHASE_G
from spindoctor.sim.shared.lighting import henyey_greenstein_phase
from spindoctor.sim.twin_rings import SATURN_RING_REGIONS, SATURN_TAU_FILE, load_saturn_tau

_BUILDER_PATH = (
    Path(__file__).resolve().parents[3] / 'util' / 'ring_profiles' / 'derive_saturn_tau.py'
)
_VOLUME = Path('volumes/VG_28xx/VG_2810')


def _load_builder() -> ModuleType:
    """Load ``util/ring_profiles/derive_saturn_tau.py`` as a uniquely named module."""
    spec = importlib.util.spec_from_file_location('derive_saturn_tau', _BUILDER_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # The script's dataclasses resolve their annotations through the module registry.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_the_optical_depth_table_runs_at_four_km_over_the_profile_range() -> None:
    """The table spans the radii both Voyager profiles share, at the profiles' 4 km step."""
    profile = load_saturn_tau()
    assert profile.radius_km[0] == 74000.0
    assert profile.radius_km[-1] == 138700.0
    assert np.allclose(np.diff(profile.radius_km), 4.0)


def test_the_optical_depth_is_finite_and_within_the_inversion_grid() -> None:
    """Every sample is a finite, non-negative optical depth no larger than the grid's top."""
    tau = load_saturn_tau().tau
    assert np.all(np.isfinite(tau))
    assert tau.min() >= 0.0
    assert tau.max() <= 5.0


def test_the_b_ring_is_thicker_than_the_c_ring_in_the_table() -> None:
    """The median optical depth of the B ring exceeds the C ring's."""
    profile = load_saturn_tau()

    def median(region: str) -> float:
        inner, outer = SATURN_RING_REGIONS[region]
        inside = (profile.radius_km >= inner) & (profile.radius_km < outer)
        return float(np.median(profile.tau[inside]))

    assert median('B') > median('C')


def test_the_table_header_states_its_source_and_how_to_regenerate_it() -> None:
    """The file's header names the volume, the two products, and the script."""
    header = SATURN_TAU_FILE.read_text().split('radius_km,tau')[0]
    assert 'Showalter and Gordon (2004)' in header
    assert 'VG_2810' in header
    assert 'IS2_P0001_V01_KM004' in header
    assert 'IS1_P0001_V01_KM004' in header
    assert 'util/ring_profiles/derive_saturn_tau.py' in header


def test_the_regions_are_contiguous_and_increasing() -> None:
    """Each region starts where the one before it ends."""
    edges = list(SATURN_RING_REGIONS.values())
    assert all(low < high for low, high in edges)
    assert all(a[1] == b[0] for a, b in pairwise(edges))


def test_the_inversion_recovers_an_optical_depth_from_its_two_brightnesses() -> None:
    """Brightnesses made by the renderer's photometry invert to the optical depth that made them."""
    builder = _load_builder()
    lit = builder.Geometry(incidence_deg=81.95, emission_deg=66.7, phase_deg=47.0)
    dark = builder.Geometry(incidence_deg=86.13, emission_deg=101.9, phase_deg=46.6)
    tau = np.concatenate([np.linspace(0.1, 0.8, 100), np.linspace(0.8, 0.1, 100)])
    albedo = 0.6

    def brightness(geometry: Any) -> np.ndarray:
        phase = henyey_greenstein_phase(DEFAULT_RING_PHASE_G, geometry.phase_rad)
        factor = ring_reflection_factor(
            tau,
            geometry.mu,
            geometry.mu0,
            lit=geometry.lit,
        )
        return np.asarray(albedo * phase / 4.0 * factor)

    found, found_albedo = builder.invert(brightness(lit), brightness(dark), lit=lit, dark=dark)
    assert found == pytest.approx(tau, rel=0.15)
    assert found_albedo == pytest.approx(albedo, rel=0.15)


def test_the_registration_finds_a_shift_between_the_profiles() -> None:
    """A dark profile displaced by 6 km is read back at the lit profile's radii."""
    builder = _load_builder()
    radius = np.arange(74000.0, 80000.0, 4.0)
    rng = np.random.default_rng(3)
    walk = np.convolve(rng.normal(size=radius.size + 40), np.ones(5) / 5, mode='same')

    def edges(offset: float) -> np.ndarray:
        ridges = np.zeros(radius.size)
        for center in np.arange(74100.0, 80000.0, 137.0):
            ridges += 0.02 * np.exp(-0.5 * ((radius - center - offset) / 12.0) ** 2)
        return ridges + 0.0005 * walk[: radius.size]

    geometry = builder.Geometry(incidence_deg=80.0, emission_deg=60.0, phase_deg=40.0)

    def profile(offset: float) -> Any:
        return builder.Profile(
            label='x',
            radius_km=radius,
            i_over_f=edges(offset),
            geometry=geometry,
            start_time='1981-01-01',
            interval_km=4.0,
        )

    registered, shift = builder.register_dark(profile(0.0), profile(-6.0))
    assert float(np.median(shift)) == pytest.approx(-6.0, abs=1.0)
    assert registered[len(radius) // 2] == pytest.approx(edges(0.0)[len(radius) // 2], abs=0.01)


def test_the_closure_of_a_table_made_by_the_renderer_is_exact() -> None:
    """With the albedo at each radius, a table's own brightnesses leave no residual."""
    builder = _load_builder()
    lit = builder.Geometry(incidence_deg=81.95, emission_deg=66.7, phase_deg=47.0)
    radius = np.arange(100000.0, 101000.0, 4.0)
    tau = np.full(radius.size, 0.3)
    phase = henyey_greenstein_phase(DEFAULT_RING_PHASE_G, lit.phase_rad)
    values = 0.5 * phase / 4.0 * ring_reflection_factor(tau, lit.mu, lit.mu0, lit=lit.lit)
    report = builder.closure(tau, radius, {'lit': (values, lit)})
    region = next(item for item in report if item.region == 'B')
    assert region.rms_relative == pytest.approx(0.0, abs=1e-9)
    assert math.isclose(region.albedo, 0.5, rel_tol=1e-9)


@pytest.mark.integration
def test_the_packaged_table_is_the_table_the_builder_makes() -> None:
    """Rebuilding the table from the Voyager volume reproduces the packaged file."""
    holdings = os.environ.get('PDS3_HOLDINGS_DIR', '')
    volume = Path(holdings) / _VOLUME
    if not holdings or not volume.is_dir():
        pytest.skip('needs a local PDS3_HOLDINGS_DIR carrying VG_2810')
    text, _single, _fitted = _load_builder().build(volume)
    assert text == SATURN_TAU_FILE.read_text()


@pytest.mark.integration
def test_the_renderers_photometry_of_the_table_closes_on_each_profile() -> None:
    """The per-radius albedo closes on both profiles to 5 percent, region by region."""
    holdings = os.environ.get('PDS3_HOLDINGS_DIR', '')
    volume = Path(holdings) / _VOLUME
    if not holdings or not volume.is_dir():
        pytest.skip('needs a local PDS3_HOLDINGS_DIR carrying VG_2810')
    _text, _single, fitted = _load_builder().build(volume)
    assert max(item.rms_relative for item in fitted) < 0.05
