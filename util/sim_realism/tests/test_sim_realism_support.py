"""Tests of the realism match's shared feature extraction: which limbs give FOM 3 widths.

The frames are built in memory, so the tests read from memory, and CI runs the file.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from scipy.special import erfc
from util.sim_realism.sim_realism_limb_peak import (
    LimbOrientation,
    LimbSelection,
    tracks_touching,
)
from util.sim_realism.sim_realism_support import extract_feature_samples

from spindoctor.feature.geometry import LimbPolyline, StarGeometry

_SIZE = 120
_CENTER = 60.0
_RADIUS = 30.0
_METADATA = {
    'body:MOON': {'phase_angle_deg': 30.0, 'predicted_diameter_px': 60.0},
    'body:OTHER': {'phase_angle_deg': 30.0, 'predicted_diameter_px': 60.0},
}
_BIN = 'limb_width_p0_r0'


def _disc_image() -> np.ndarray:
    """A uniformly bright disc whose edge is blurred by a Gaussian of 0.8 px."""
    vv, uu = np.mgrid[0:_SIZE, 0:_SIZE].astype(np.float64)
    r = np.hypot(vv - _CENTER, uu - _CENTER)
    return np.asarray(0.5 * erfc((r - _RADIUS) / (np.sqrt(2.0) * 0.8)))


def _limb_feature(model: str) -> Any:
    """A feature from ``model`` whose limb is the disc's edge facing +u, 170 deg long.

    Its 90 vertices lie on the edge, at angles from -85 to 85 degrees from +u toward
    +v, so 45 of them lie above the center row and 45 below it.
    """
    angles = np.radians(np.linspace(-85.0, 85.0, 90))
    normals = np.column_stack([np.sin(angles), np.cos(angles)])
    geometry = LimbPolyline(
        vertices_vu=_CENTER + normals * _RADIUS,
        normals_vu=normals,
        sigma_normal_per_vertex_px=np.full(90, 0.5),
        sigma_tangent_per_vertex_px=np.full(90, 0.5),
        bbox_extfov_vu=(0, 0, 1, 1),
    )
    return SimpleNamespace(source_model=model, geometry=geometry)


_ORIENTATION = LimbOrientation((_CENTER, _CENTER), 90.0)


def _samples(features: list[Any], selection: LimbSelection) -> Any:
    """The feature samples the features give when the matched frame renders MOON."""
    return extract_feature_samples(
        _disc_image(),
        features,
        _METADATA,
        offset_vu=(0.0, 0.0),
        extfov_margin_vu=(0, 0),
        saturation_level=np.nan,
        matched_model='body:MOON',
        limb_selection=selection,
    )


def _widths(features: list[Any], selection: LimbSelection | None = None) -> list[float]:
    """The FOM 3 widths the features give, by default with nothing left out."""
    chosen = LimbSelection(_ORIENTATION) if selection is None else selection
    widths: list[float] = _samples(features, chosen).samples.get(_BIN, [])
    return widths


def _upper_sky_taken() -> LimbSelection:
    """A real frame's selection whose other body fills the sky above the center row."""
    vv, uu = np.mgrid[0:_SIZE, 0:_SIZE].astype(np.float64)
    other = (np.hypot(vv - _CENTER, uu - _CENTER) > _RADIUS + 3.0) & (vv < _CENTER)
    return LimbSelection(
        _ORIENTATION,
        clear_track=lambda points, normals, half: ~tracks_touching(other, points, normals, half),
    )


def test_a_width_whose_track_crosses_another_body_is_left_out() -> None:
    """Another body filling the sky above the center row takes the upper 45 widths.

    Each upper vertex's 8 px track reaches beyond the limb into that body; no lower
    vertex's track rises above the center row.
    """
    assert len(_widths([_limb_feature('body:MOON')], _upper_sky_taken())) == 45


def test_a_limb_at_zero_phase_gives_its_widths() -> None:
    """A body whose phase is exactly 0 deg has its limb's widths binned."""
    samples = extract_feature_samples(
        _disc_image(),
        [_limb_feature('body:MOON')],
        {'body:MOON': {'phase_angle_deg': 0.0, 'predicted_diameter_px': 60.0}},
        offset_vu=(0.0, 0.0),
        extfov_margin_vu=(0, 0),
        saturation_level=np.nan,
        matched_model='body:MOON',
        limb_selection=LimbSelection(_ORIENTATION),
    )
    assert len(samples.samples.get(_BIN, [])) == 90


_STAR_TRUTH = (30.3, 25.7)


def _star_image() -> np.ndarray:
    """A 64 x 64 sky of 10 with a Gaussian star (sigma 1 px, peak 1000) at ``_STAR_TRUTH``."""
    vv, uu = np.mgrid[0:64, 0:64].astype(np.float64)
    r2 = (vv - _STAR_TRUTH[0]) ** 2 + (uu - _STAR_TRUTH[1]) ** 2
    return np.asarray(10.0 + 1000.0 * np.exp(-0.5 * r2))


def _star_feature(error_vu: tuple[float, float]) -> Any:
    """A star feature predicted at the true place moved by ``error_vu``."""
    predicted = (_STAR_TRUTH[0] + error_vu[0], _STAR_TRUTH[1] + error_vu[1])
    geometry = StarGeometry(
        predicted_vu=predicted, catalog_vu=predicted, bbox_extfov_vu=(0, 0, 1, 1)
    )
    return SimpleNamespace(source_model='stars', geometry=geometry)


def _star_samples(error_vu: tuple[float, float]) -> dict[str, list[float]]:
    """The star samples a frame gives when the star's predicted place carries ``error_vu``."""
    samples = extract_feature_samples(
        _star_image(),
        [_star_feature(error_vu)],
        {},
        offset_vu=(0.0, 0.0),
        extfov_margin_vu=(0, 0),
        saturation_level=np.nan,
    )
    return {kind: list(samples.samples.get(kind, [])) for kind in ('star_ee50', 'star_ee80')}


def test_star_radii_do_not_depend_on_an_error_in_the_starting_center() -> None:
    """A star at a known sub-pixel place gives the same EE radii from a planted-error start."""
    exact = _star_samples((0.0, 0.0))
    planted = _star_samples((0.8, -0.7))
    assert len(exact['star_ee50']) == 1
    assert planted['star_ee50'] == pytest.approx(exact['star_ee50'], abs=0.03)
    assert planted['star_ee80'] == pytest.approx(exact['star_ee80'], abs=0.03)


def test_a_star_whose_center_would_move_past_the_limit_is_dropped() -> None:
    """A start 3 px from the star leaves only a tail in the box, and the star is dropped."""
    assert _star_samples((3.0, 0.0))['star_ee50'] == []


def test_a_star_without_light_above_its_sky_is_dropped() -> None:
    """A flat cutout lacks a peak to center on, and the star is dropped."""
    samples = extract_feature_samples(
        np.full((64, 64), 10.0),
        [_star_feature((0.0, 0.0))],
        {},
        offset_vu=(0.0, 0.0),
        extfov_margin_vu=(0, 0),
        saturation_level=np.nan,
    )
    assert 'star_ee50' not in samples.samples
