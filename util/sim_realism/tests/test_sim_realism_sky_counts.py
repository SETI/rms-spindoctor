"""Tests of the background-star count study.

The tests build their patches and frame records in memory, so they run without the
catalogs or the holdings.  CI does not run the file.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from util.sim_realism.sim_realism_sky_counts import (
    FIT_MAX_V,
    FIT_MIN_V,
    MAG_BIN_EDGES,
    SkyPatch,
    compare_frame,
    fit_latitude_law,
    frame_depth_mag,
)

from spindoctor.sim.scene.truth import SkyCountsLatitudeLaw, sky_counts_law

_LAW = SkyCountsLatitudeLaw(a_pole=-1.5, a_per_dex=-1.0, b_pole=0.25, b_per_dex=0.15, cap_deg=8.0)


def _patch(glat_deg: float) -> SkyPatch:
    """A patch whose counts are the expected counts of ``_LAW`` over a large area.

    Parameters:
        glat_deg: The patch's galactic latitude.

    Returns:
        The patch.
    """
    area = 1.0e6
    a, b = sky_counts_law(glat_deg, law=_LAW)
    cum = [area * 10.0 ** (a + b * m) for m in MAG_BIN_EDGES[1:]]
    counts = np.diff([0.0, *cum])
    return SkyPatch(
        ra_deg=0.0,
        dec_deg=0.0,
        glat_deg=glat_deg,
        area_deg2=area,
        counts=tuple(round(c) for c in counts),
        ybsc_bright=0,
    )


def test_the_fit_recovers_the_law_its_counts_follow() -> None:
    """Noiseless counts drawn from a law give back that law's constants."""
    patches = [
        _patch(lat) for lat in (2.0, 7.0, 12.0, 17.0, 22.0, 27.0, 35.0, 45.0, 55.0, 70.0, 85.0)
    ]
    fit_mags = [m for m in MAG_BIN_EDGES if FIT_MIN_V <= m <= FIT_MAX_V]
    law, _ = fit_latitude_law(patches, fit_mags)
    fitted = [sky_counts_law(lat, law=law) for lat in (5.0, 30.0, 90.0)]
    expected = [sky_counts_law(lat, law=_LAW) for lat in (5.0, 30.0, 90.0)]
    assert np.allclose(fitted, expected, atol=2e-3)


def test_the_fit_refuses_patches_from_too_few_latitude_bins() -> None:
    """Patches from one latitude cannot separate the law's constants."""
    fit_mags = [m for m in MAG_BIN_EDGES if FIT_MIN_V <= m <= FIT_MAX_V]
    with pytest.raises(ValueError, match='counts in at least 4 latitude bins, and these fill 1'):
        fit_latitude_law([_patch(30.0)], fit_mags)


def test_a_frame_that_detects_every_star_has_no_depth() -> None:
    """A frame whose stars are all detected cannot place its depth."""
    assert frame_depth_mag([10.0, 11.0, 12.0], [True, True, True]) is None


def test_the_depth_lies_between_the_detected_and_the_missed_stars() -> None:
    """Stars detected down to V 12 and missed below it give a depth near V 12."""
    vmags = list(np.arange(9.0, 15.01, 0.1))
    depth = frame_depth_mag(vmags, [bool(m < 12.0) for m in vmags])
    assert depth == pytest.approx(12.0, abs=0.1)


def test_the_prediction_counts_only_the_part_of_the_field_left_visible() -> None:
    """A frame with half its catalog stars behind a body predicts for half its field."""
    vmags = list(np.arange(9.0, 15.01, 0.1))
    stars: list[dict[str, Any]] = [
        {'vmag': m, 'detected': m < 12.0, 'occluded': False, 'peak_v': m, 'peak_u': 0.0}
        for m in vmags
    ] + [{'vmag': m, 'occluded': True} for m in vmags]
    record = {
        'frame': {'image_id': 'X'},
        'budget_reached': False,
        'stars': stars,
        'galactic_latitude': 30.0,
        'shape': [110, 110],
        'edge_px': 5,
        'pixel_area_deg2': 1.0e-4,
    }
    result = compare_frame(record, law=_LAW)
    assert result is not None
    assert result.visible_deg2 == pytest.approx(0.5 * 100 * 100 * 1.0e-4)
    a, b = sky_counts_law(30.0, law=_LAW)
    assert result.predicted == pytest.approx(
        result.visible_deg2 * 10.0 ** (a + b * result.depth_mag)
    )
    assert math.isfinite(result.ratio)


def test_a_peak_found_by_two_stars_counts_for_the_brighter_one() -> None:
    """Faint stars that find brighter neighbors' peaks count as undetected."""
    vmags = list(np.arange(9.0, 15.01, 0.1))
    stars: list[dict[str, Any]] = [
        {'vmag': m, 'detected': m < 12.0, 'occluded': False, 'peak_v': m, 'peak_u': 0.0}
        for m in vmags
    ]
    # Five faint stars each find a bright star's peak.
    stars += [
        {'vmag': 14.5, 'detected': True, 'occluded': False, 'peak_v': peak, 'peak_u': 0.0}
        for peak in vmags[:5]
    ]
    record = {
        'frame': {'image_id': 'X'},
        'budget_reached': False,
        'stars': stars,
        'galactic_latitude': 30.0,
        'shape': [110, 110],
        'edge_px': 5,
        'pixel_area_deg2': 1.0e-4,
    }
    result = compare_frame(record, law=_LAW)
    assert result is not None
    assert result.depth_mag == pytest.approx(12.0, abs=0.1)
