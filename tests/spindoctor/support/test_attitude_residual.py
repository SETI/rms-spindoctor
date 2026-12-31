"""Tests for ``spindoctor.support.attitude_residual``.

The frame rotation SPICE would supply is stood in for by a fixed matrix, so the
tests run without kernels; what they pin is the algebra that carries one camera's
correction into the other's frame.
"""

from __future__ import annotations

import cspyce
import numpy as np
import pytest

from spindoctor.support.attitude_residual import attitude_residual
from spindoctor.support.types import NDArrayFloatType

_ORIGINAL: NDArrayFloatType = np.asarray(cspyce.axisar(np.array([0.3, 0.5, 0.8]), 0.7))


def _pointing(correction: NDArrayFloatType, frame: str) -> dict[str, object]:
    """Build a pointing block whose corrected attitude differs by ``correction``."""
    return {
        'camera_frame': frame,
        'cmatrix_original': _ORIGINAL.ravel().tolist(),
        'cmatrix': (correction @ _ORIGINAL).ravel().tolist(),
    }


def _rotation(axis: list[float], angle: float) -> NDArrayFloatType:
    """Return the rotation about ``axis`` by ``angle``."""
    return np.asarray(cspyce.axisar(np.array(axis), angle))


@pytest.fixture
def quarter_turn(monkeypatch: pytest.MonkeyPatch) -> NDArrayFloatType:
    """Make the frame rotation a quarter turn about the third axis and return it."""
    rotation = _rotation([0.0, 0.0, 1.0], np.pi / 2)
    monkeypatch.setattr(cspyce, 'pxform', lambda *_args: rotation)
    return rotation


def test_a_correction_the_partner_predicts_leaves_no_residual(
    quarter_turn: NDArrayFloatType,
) -> None:
    """Own correction equal to the partner's, carried over, measures as zero."""
    partner = _rotation([1.0, 0.0, 0.0], 3e-5)
    own = quarter_turn @ partner @ quarter_turn.T
    result = attitude_residual(
        _pointing(own, 'WAC'), _pointing(partner, 'NAC'), 0.0, pixels_per_rad=1.0
    )
    assert result.cross_boresight_rad == pytest.approx(0.0, abs=1e-12)
    assert result.about_boresight_rad == pytest.approx(0.0, abs=1e-12)


def test_the_frame_rotation_carries_the_partner_correction(
    quarter_turn: NDArrayFloatType,
) -> None:
    """A partner shift along the first axis is a shift along the second in this frame."""
    partner = _rotation([1.0, 0.0, 0.0], 3e-5)
    own = _rotation([1.0, 0.0, 0.0], 3e-5)
    result = attitude_residual(
        _pointing(own, 'WAC'), _pointing(partner, 'NAC'), 0.0, pixels_per_rad=1.0
    )
    assert result.cross_boresight_rad == pytest.approx(np.hypot(3e-5, 3e-5), rel=1e-6)


def test_a_twist_difference_is_reported_about_the_boresight(
    quarter_turn: NDArrayFloatType,
) -> None:
    """A residual about the third axis is the twist and no part of the shift."""
    partner = np.eye(3)
    own = _rotation([0.0, 0.0, 1.0], 4e-6)
    result = attitude_residual(
        _pointing(own, 'WAC'), _pointing(partner, 'NAC'), 0.0, pixels_per_rad=1.0
    )
    assert result.about_boresight_rad == pytest.approx(4e-6, rel=1e-6)
    assert result.cross_boresight_rad == pytest.approx(0.0, abs=1e-12)


def test_the_residual_in_pixels_follows_the_pixel_scale(
    quarter_turn: NDArrayFloatType,
) -> None:
    """The pixel figure is the shift in radians times the pixels per radian."""
    own = _rotation([1.0, 0.0, 0.0], 2e-5)
    result = attitude_residual(
        _pointing(own, 'WAC'), _pointing(np.eye(3), 'NAC'), 0.0, pixels_per_rad=1.0 / 6e-5
    )
    assert result.cross_boresight_px == pytest.approx(2e-5 / 6e-5, rel=1e-6)
