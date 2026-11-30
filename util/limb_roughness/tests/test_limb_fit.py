"""Unit tests for the limb-ellipsoid fit, on limbs built from a known ellipsoid."""

from __future__ import annotations

import numpy as np
import pytest
from util.limb_roughness.limb_fit import LimbFrame, fit_ellipsoid, limb_residuals_km

RADII = (207.4, 196.8, 190.6)
IFOV = 6.0e-6


def _rotation(seed: int) -> np.ndarray:
    """A random proper rotation."""
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    return np.asarray(q * np.sign(np.linalg.det(q)), dtype=np.float64)


def _limb_frame(
    direction: tuple[float, float, float],
    *,
    seed: int,
    tilt_px: tuple[float, float] = (0.0, 0.0),
    rough_km: float = 0.0,
) -> LimbFrame:
    """The limb of the ellipsoid seen from 50,000 km along ``direction``.

    The limb is where the polar plane ``x^T A C = 1`` cuts the ellipsoid.  Each point is
    moved radially by Gaussian heights of ``rough_km``, and the lines of sight are rotated
    by minus the pointing error ``tilt_px``, which the fit must recover.
    """
    cam = 50000.0 * np.asarray(direction) / np.linalg.norm(direction)
    half = 1.0 / np.asarray(RADII)
    c_scaled = half * cam
    norm2 = float(c_scaled @ c_scaled)
    center = c_scaled / norm2
    rho = np.sqrt(1.0 - 1.0 / norm2)
    e1 = np.cross(c_scaled, [0.3, 0.2, 0.9])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(c_scaled / np.sqrt(norm2), e1)
    t = np.linspace(0.0, 2.0 * np.pi, 720, endpoint=False)
    y = center + rho * (np.cos(t)[:, None] * e1 + np.sin(t)[:, None] * e2)
    x = y / half
    heights = np.random.default_rng(seed).normal(0.0, rough_km, t.size) if rough_km else 0.0
    x = x * (1.0 + heights / np.linalg.norm(x, axis=1))[:, None]
    rot = _rotation(seed)
    los_body = (x - cam) / np.linalg.norm(x - cam, axis=1)[:, None]
    los_cam = los_body @ rot
    omega = np.array([tilt_px[0] * IFOV, tilt_px[1] * IFOV, 0.0])
    los_cam = los_cam - np.cross(omega, los_cam)
    los_cam /= np.linalg.norm(los_cam, axis=1)[:, None]
    return LimbFrame(
        name=f'synthetic_{seed}',
        los_cam=los_cam,
        cam_to_body=rot,
        cam_pos_km=cam,
        ifov_rad=IFOV,
        km_per_px=50000.0 * IFOV,
        angle_deg=np.degrees(t),
    )


VIEWS = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0.3), (-1, 0.5, -0.4)]


def test_exact_limb_has_zero_residual() -> None:
    """Rays tangent to the ellipsoid stand zero km from it."""
    f = _limb_frame((1.0, 0.4, 0.2), seed=1)
    res = limb_residuals_km(f.los_cam, f.cam_to_body, f.cam_pos_km, RADII)
    assert np.max(np.abs(res)) < 1e-6


def test_raised_limb_has_positive_residual() -> None:
    """A limb lying outside the ellipsoid gives residuals of the height it was raised."""
    f = _limb_frame((1.0, 0.4, 0.2), seed=1)
    smaller = tuple(r - 1.0 for r in RADII)
    res = limb_residuals_km(f.los_cam, f.cam_to_body, f.cam_pos_km, smaller)
    assert np.median(res) == pytest.approx(1.0, abs=0.01)


def test_fit_recovers_radii_despite_pointing_errors() -> None:
    """Each frame's pointing error goes into its shift, leaving the radii exact."""
    frames = [
        _limb_frame(v, seed=i, tilt_px=(3.0 * i - 5.0, 7.0 - 2.0 * i)) for i, v in enumerate(VIEWS)
    ]
    fit = fit_ellipsoid(frames, (200.0, 200.0, 200.0))
    assert np.allclose(fit.radii_km, RADII, atol=1e-3)


def test_fit_recovers_the_pointing_errors() -> None:
    """The fitted shifts are the pointing errors the frames were given."""
    tilts = [(3.0 * i - 5.0, 7.0 - 2.0 * i) for i in range(len(VIEWS))]
    frames = [_limb_frame(v, seed=i, tilt_px=tilts[i]) for i, v in enumerate(VIEWS)]
    fit = fit_ellipsoid(frames, (200.0, 200.0, 200.0))
    assert np.allclose(fit.shifts_px, tilts, atol=1e-3)


def test_rms_matches_planted_roughness() -> None:
    """Gaussian heights of 0.7 km come back as an RMS residual of 0.7 km."""
    frames = [_limb_frame(v, seed=10 + i, rough_km=0.7) for i, v in enumerate(VIEWS)]
    fit = fit_ellipsoid(frames, RADII)
    assert fit.rms_km == pytest.approx(0.7, rel=0.05)


def test_fixed_radii_fit_keeps_radii_and_finds_shifts() -> None:
    """With the radii held, the fit still recovers each frame's pointing error."""
    tilts = [(4.0, -3.0), (-6.0, 2.0)]
    frames = [_limb_frame(VIEWS[i], seed=i, tilt_px=tilts[i]) for i in range(2)]
    fit = fit_ellipsoid(frames, RADII, free_radii=False)
    assert np.allclose(fit.shifts_px, tilts, atol=1e-3)
