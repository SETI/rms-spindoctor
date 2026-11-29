"""Unit tests for the catalog query of the instrument-neutral star-field measurement."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import util.star_photometry.frame_measure as frame_measure
from util.star_photometry.frame_measure import FrameInput, MeasureParams, deep_config, measure_frame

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
