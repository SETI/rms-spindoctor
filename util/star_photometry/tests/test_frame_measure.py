"""Unit tests for the star-field measurement: catalog query, galactic latitude, blend flags."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import util.star_photometry.frame_measure as frame_measure
from util.star_photometry.frame_measure import (
    FrameInput,
    MeasureParams,
    deep_config,
    measure_frame,
    width_accepts,
)

from spindoctor.nav_model.stars.catalog import CatalogSearch
from spindoctor.obs import ObsSnapshotInst

#: The configured color term of the fake observation, and the star budget of the tests.
COLOR_TERM, BUDGET = -0.6, 4

FRAME = FrameInput(
    image_id='F0',
    path='F0.IMG',
    camera='NAC',
    filter_name='CL1+CL2',
    gain_state='29',
    mode='FULL',
    texp=1.0,
)

#: Measurement parameters of a small full frame.
PARAMS = MeasureParams(
    catalog_depth_mag=4.0,
    highpass_size=11,
    smooth_sigma=0.8,
    peak_threshold_snr=5.0,
    edge_px=4,
    max_peaks=50,
    max_vote_stars=20,
    search_px=10.0,
    vote_bin_px=1.5,
    agree_px=1.0,
    min_agree=3,
    max_chance_probability=1e-3,
    detect_search_px=2.0,
    noise_inner=5.0,
    noise_outer=9.0,
    box_half=2,
    aperture_px=2.5,
    big_aperture_px=4.0,
    sky_inner=6.0,
    sky_outer=9.0,
    blend_px=5.0,
    blend_dmag=2.5,
    saturation_dn=4000.0,
    max_smear_px=1.0,
    psf_min_snr=20.0,
    psf_half=4,
    ee_r_max=4.0,
    ee_n_bins=8,
)


class _FakeObs:
    """The parts of an observation the measurement reads before its pointing fix."""

    data = np.zeros((64, 64))
    closest_planet = None

    def star_max_usable_vmag(self) -> float:
        """Return the navigator's limit."""
        return 12.0

    def star_color_term(self) -> float:
        """Return the configured color term."""
        return COLOR_TERM

    def center_ra_dec(self, *, apparent: bool = True) -> tuple[float, float]:
        """Return the frame center's sky direction, the vernal equinox, in radians."""
        return 0.0, 0.0


def _measure(
    monkeypatch: pytest.MonkeyPatch, n_stars: int, *, budget_reached: bool = False
) -> tuple[dict[str, Any], list[float]]:
    """Measure the fake frame with a catalog of ``n_stars`` stars.

    Parameters:
        monkeypatch: The fixture that replaces the catalog query.
        n_stars: The stars the catalog query returns.
        budget_reached: Whether the catalog query reports a stop at the star budget.

    Returns:
        The record, and the color term the observation gave during the query.
    """
    seen: list[float] = []

    def search_catalogs(obs: Any, config: Any) -> CatalogSearch:
        seen.append(obs.star_color_term())
        stars = [SimpleNamespace(v=5.0 * k, u=5.0 * k, vmag=10.0 + k) for k in range(n_stars)]
        return CatalogSearch(cast(Any, stars), budget_reached)

    monkeypatch.setattr(frame_measure, 'search_catalogs', search_catalogs)
    obs = cast(ObsSnapshotInst, _FakeObs())
    record = measure_frame(obs, FRAME, PARAMS, config=deep_config(BUDGET))
    return record, seen


def test_the_catalog_query_keeps_stars_by_v(monkeypatch: pytest.MonkeyPatch) -> None:
    """The query reads a color term of zero, so the configured one cannot choose the stars."""
    _, seen = _measure(monkeypatch, 1)
    assert seen == [0.0]


def test_the_observation_keeps_its_color_term_after_the_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The color term reads the configured value again once the query is done."""
    obs = _FakeObs()
    monkeypatch.setattr(frame_measure, 'search_catalogs', lambda o, c: CatalogSearch([], False))
    measure_frame(cast(ObsSnapshotInst, obs), FRAME, PARAMS, config=deep_config(BUDGET))
    assert obs.star_color_term() == COLOR_TERM


def test_a_query_stopped_at_the_budget_marks_the_frame(monkeypatch: pytest.MonkeyPatch) -> None:
    """A query that reports a stop at the budget marks the frame, though its list is shorter."""
    record, _ = _measure(monkeypatch, BUDGET - 1, budget_reached=True)
    assert record['budget_reached'] is True


def test_a_query_holding_every_star_leaves_the_frame_unmarked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A query that reports no stop at the budget leaves ``budget_reached`` False."""
    record, _ = _measure(monkeypatch, BUDGET - 1)
    assert record['budget_reached'] is False


def test_the_record_holds_the_galactic_latitude_of_the_frame_center(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A frame centered on the vernal equinox lies 60.19 degrees south of the galactic plane."""
    record, _ = _measure(monkeypatch, 1)
    assert record['galactic_latitude'] == pytest.approx(-60.18855, abs=1e-4)


def _blended(offset_px: float, neighbor_vmag: float) -> bool:
    """Return whether a V 10 star is blended by one neighbor ``offset_px`` away in both axes.

    Parameters:
        offset_px: The neighbor's offset in line and in sample.
        neighbor_vmag: The neighbor's V magnitude.

    Returns:
        The star's blend flag.
    """
    v = np.array([20.0, 20.0 + offset_px])
    u = np.array([30.0, 30.0 + offset_px])
    vmag = np.array([10.0, neighbor_vmag])
    return frame_measure._blend_flags(v, u, vmag, np.array([0], dtype=np.intp), PARAMS)[0]


def test_a_neighbor_on_the_blend_radius_blends_the_star() -> None:
    """A neighbor exactly ``blend_px`` away (3-4-5 offsets) blends the star."""
    v = np.array([20.0, 23.0])
    u = np.array([30.0, 34.0])
    vmag = np.array([10.0, 12.5])
    flags = frame_measure._blend_flags(v, u, vmag, np.array([0], dtype=np.intp), PARAMS)
    assert flags == [True]


def test_a_neighbor_past_the_blend_radius_leaves_the_star_unblended() -> None:
    """A neighbor just past ``blend_px`` leaves the star unblended."""
    assert _blended(3.54, 10.0) is False


def test_a_much_fainter_neighbor_leaves_the_star_unblended() -> None:
    """A neighbor more than ``blend_dmag`` fainter leaves the star unblended."""
    assert _blended(1.0, 12.6) is False


def test_a_star_does_not_blend_itself() -> None:
    """A star alone in the frame is unblended."""
    flags = frame_measure._blend_flags(
        np.array([20.0]), np.array([30.0]), np.array([10.0]), np.array([0], dtype=np.intp), PARAMS
    )
    assert flags == [False]


def _fitted_star(**psf: float) -> dict[str, Any]:
    """Return a star record whose fit passes the width rule, with ``psf`` entries replaced.

    Parameters:
        **psf: Entries of the fit to replace.

    Returns:
        The record.
    """
    fit = {
        'sigma': 1.2,
        'sigma_major': 1.25,
        'sigma_minor': 1.15,
        'rms_residual': 0.05,
        'center_v': 20.0,
        'center_u': 30.0,
    }
    return {'v': 20.0, 'u': 30.0, 'detected': True, 'psf': fit | psf}


WIDTH_PARAMS = dataclasses.replace(PARAMS, width_agree_px=3.0, psf_half=6)


def test_a_round_sharp_star_passes_the_width_rule() -> None:
    assert width_accepts(_fitted_star(), WIDTH_PARAMS)


def test_a_star_without_a_fit_fails_the_width_rule() -> None:
    assert not width_accepts({}, WIDTH_PARAMS)


def test_a_fitted_source_that_failed_detection_fails_the_width_rule() -> None:
    """A fit reached on peak signal-to-noise alone, with too few pixels above 3 sigma, fails."""
    assert not width_accepts(_fitted_star() | {'detected': False}, WIDTH_PARAMS)


def test_a_fit_centered_past_the_match_radius_is_an_unrelated_source() -> None:
    """A source fitted 5 px from the prediction, whose wing the search found, fails."""
    assert not width_accepts(_fitted_star(center_v=25.0), WIDTH_PARAMS)


def test_a_fit_centered_within_the_match_radius_passes() -> None:
    assert width_accepts(_fitted_star(center_v=22.5, center_u=31.0), WIDTH_PARAMS)


def test_a_source_sharper_than_the_optics_is_a_cosmic_ray() -> None:
    assert not width_accepts(_fitted_star(sigma=0.3), WIDTH_PARAMS)


def test_a_source_as_wide_as_the_cutout_is_not_a_star() -> None:
    assert not width_accepts(_fitted_star(sigma=5.5), WIDTH_PARAMS)


def test_a_poor_fit_is_a_blemish_or_a_blend() -> None:
    assert not width_accepts(_fitted_star(rms_residual=0.4), WIDTH_PARAMS)


def test_an_elongated_source_is_a_track() -> None:
    assert not width_accepts(_fitted_star(sigma_major=3.0, sigma_minor=1.0), WIDTH_PARAMS)
