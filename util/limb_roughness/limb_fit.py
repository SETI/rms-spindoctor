"""Limb roughness from a triaxial-ellipsoid fit to limb points in several frames.

The method follows Thomas et al. (2007, Icarus 190, 573-584), section 2.  Each frame's
lit limb is measured to a fraction of a pixel along tracks running outward from the
body's center; each measured point becomes a ray from the camera.  One ellipsoid,
aligned with the body's SPICE frame and centered on the body, is fitted to the rays of
every frame at once, while each frame's rays are rotated by their own small pointing
correction so that the frame's image-plane center is free and pointing error does not
enter.  A point's residual is its radial distance from the fitted ellipsoid in the limb
plane, in km; the limb roughness is the root-mean-square of the residuals, and its
uncertainty comes from refitting frames drawn with replacement.

A point's ray misses an ellipsoid ``x^T A x = 1`` by the smallest value ``q`` the
quadratic form takes along it, ``q = 1`` being tangent.  The closest point ``p`` scaled
by ``1/q`` lies on the ellipsoid, so the point stands ``|p| (1 - 1/q)`` km above it,
measured from the center through the limb plane.

The limb itself is where the brightness falls fastest going outward, found on a cubic
spline of the frame.  Only tracks whose limb is lit, whose background beyond the edge is
flat (empty sky or a smooth planet behind the limb),
and whose steepest fall lies inside the search reach are kept.

Run ``python -m util.limb_roughness.limb_fit BODY FRAME [FRAME ...]`` to measure one
body; the result is printed as JSON.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import cspyce
import numpy as np
import oops
import scipy.ndimage
import scipy.optimize
import scipy.signal
import scipy.sparse
from numpy.typing import NDArray
from polymath import Pair, Vector3

NDArrayFloatType = NDArray[np.float64]
RadiiType = Sequence[float] | NDArrayFloatType

# The edge search reaches this far in km either side of the predicted limb, bounded in
# pixels below and above, so that limb topography several km high is still found.
_REACH_KM = 6.0
_MIN_REACH_PX = 3.0
_MAX_REACH_PX = 12.0
# Profiles are sampled this finely along each track.
_SAMPLE_PX = 0.05
# A limb point is used only where the surface just inside it is lit at less than this
# incidence; the contrast test then drops the dim stretches near the terminator.
_MAX_INCIDENCE_DEG = 88.0
# The coarse alignment searches this many pixels each way for the frame's offset.
_MAX_SHIFT_PX = 400
# Points farther than this many robust sigmas from the median residual are extraction
# failures (a cosmic ray, a neighbor's edge) and are dropped before the final fit.
_CLIP_SIGMA = 4.0
_MAD_TO_SIGMA = 1.4826
# A frame keeps its place in the fit only with at least this many unclipped points.
_MIN_FRAME_POINTS = 50


@dataclass(frozen=True)
class LimbFrame:
    """The measured limb of one frame, as rays from the camera.

    Parameters:
        name: The frame's product name.
        los_cam: ``(N, 3)`` unit lines of sight of the limb points in the camera frame.
        cam_to_body: The rotation from the camera frame to the body's frame.
        cam_pos_km: The camera's position in the body's frame, in km.
        ifov_rad: The angular size of one pixel, in radians.
        km_per_px: The pixel scale at the body's center, in km.
        angle_deg: ``(N,)`` each point's direction from the body's center in the image,
            in degrees, in limb order.
        counts: How many tracks survived each test, in order.
    """

    name: str
    los_cam: NDArrayFloatType
    cam_to_body: NDArrayFloatType
    cam_pos_km: NDArrayFloatType
    ifov_rad: float
    km_per_px: float
    angle_deg: NDArrayFloatType
    counts: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class EllipsoidFit:
    """The ellipsoid fitted to the limbs of several frames.

    Parameters:
        radii_km: The fitted ``(a, b, c)`` along the body frame's x, y, and z axes.
        shifts_px: ``(F, 2)`` each frame's pointing correction, in pixels about the
            camera's x and y axes.
        residuals_km: One ``(N_f,)`` array of radial residuals per frame, NaN where a
            point was clipped.
        rms_km: The root-mean-square of the kept residuals.
        rms_all_km: The root-mean-square of every residual, clipped points included.
    """

    radii_km: tuple[float, float, float]
    shifts_px: NDArrayFloatType
    residuals_km: list[NDArrayFloatType]
    rms_km: float
    rms_all_km: float


def limb_residuals_km(
    los_cam: NDArrayFloatType,
    cam_to_body: NDArrayFloatType,
    cam_pos_km: NDArrayFloatType,
    radii_km: RadiiType,
    *,
    tilt_rad: tuple[float, float] = (0.0, 0.0),
) -> NDArrayFloatType:
    """The radial distance of each limb ray from an ellipsoid, positive outside it.

    Parameters:
        los_cam: ``(N, 3)`` unit lines of sight in the camera frame.
        cam_to_body: The rotation from the camera frame to the body's frame.
        cam_pos_km: The camera's position in the body's frame, in km.
        radii_km: The ellipsoid's radii along the body frame's x, y, and z axes.
        tilt_rad: Small rotations of the lines of sight about the camera's x and y axes,
            which move the frame's image-plane center.

    Returns:
        ``(N,)`` residuals in km.
    """
    tx, ty = tilt_rad
    # A small rotation by (tx, ty, 0): los + omega x los.
    omega = np.array([tx, ty, 0.0])
    los = los_cam + np.cross(omega, los_cam)
    d = los @ cam_to_body.T
    w = 1.0 / np.square(np.asarray(radii_km, dtype=np.float64))
    c = cam_pos_km
    dac = d @ (w * c)
    dad = np.square(d) @ w
    cac = float(np.square(c) @ w)
    t = -dac / dad
    p = c[np.newaxis, :] + t[:, np.newaxis] * d
    q = np.sqrt(np.maximum(cac - dac * dac / dad, 1e-30))
    return np.asarray(np.linalg.norm(p, axis=1) * (1.0 - 1.0 / q), dtype=np.float64)


def _fit_once(
    frames: Sequence[LimbFrame],
    keep: list[NDArray[np.bool_]],
    radii0: RadiiType,
    *,
    free_radii: bool = True,
) -> tuple[NDArrayFloatType, NDArrayFloatType]:
    """One least-squares fit of the radii and every frame's shift.

    Parameters:
        frames: The measured frames.
        keep: Per frame, which points take part.
        radii0: The starting radii in km.
        free_radii: Whether the radii are fitted; if not, they stay at ``radii0``.

    Returns:
        The fitted radii and the ``(F, 2)`` shifts in pixels.
    """
    counts = [int(k.sum()) for k in keep]
    n_frames = len(frames)
    fixed = np.asarray(radii0, dtype=np.float64)
    nr = 3 if free_radii else 0

    def residuals(x: NDArrayFloatType) -> NDArrayFloatType:
        out = []
        for i, (frame, k) in enumerate(zip(frames, keep, strict=True)):
            tilt = (x[nr + 2 * i] * frame.ifov_rad, x[nr + 1 + 2 * i] * frame.ifov_rad)
            radii = x[:3] if free_radii else fixed
            out.append(
                limb_residuals_km(
                    frame.los_cam[k], frame.cam_to_body, frame.cam_pos_km, radii, tilt_rad=tilt
                )
            )
        return np.concatenate(out)

    sparsity = scipy.sparse.lil_matrix((sum(counts), nr + 2 * n_frames), dtype=int)
    sparsity[:, :nr] = 1
    row = 0
    for i, n in enumerate(counts):
        sparsity[row : row + n, nr + 2 * i : nr + 2 + 2 * i] = 1
        row += n
    x0 = np.concatenate([fixed[:nr], np.zeros(2 * n_frames)])
    result = scipy.optimize.least_squares(residuals, x0, jac_sparsity=sparsity, x_scale=1.0)
    radii = result.x[:3] if free_radii else fixed
    return radii, result.x[nr:].reshape(n_frames, 2)


def fit_ellipsoid(
    frames: Sequence[LimbFrame],
    radii0: RadiiType,
    *,
    clip_sigma: float = _CLIP_SIGMA,
    free_radii: bool = True,
) -> EllipsoidFit:
    """Fit one ellipsoid and a free center per frame to the limbs of several frames.

    The first pass finds the points that lie more than ``clip_sigma`` robust sigmas from
    the median residual, and the next refits without them; the clipping repeats twice.

    Parameters:
        frames: The measured frames.
        radii0: The starting radii in km along the body frame's axes.
        clip_sigma: How many robust sigmas from the median a kept point may lie.
        free_radii: Whether the radii are fitted; if not, only the centers are, which
            suits frames that see the body from too few directions to fix three axes.

    Returns:
        The fitted ellipsoid.
    """
    keep = [np.ones(f.los_cam.shape[0], dtype=bool) for f in frames]
    radii, shifts = _fit_once(frames, keep, radii0, free_radii=free_radii)
    for _ in range(2):
        res = [
            limb_residuals_km(
                f.los_cam,
                f.cam_to_body,
                f.cam_pos_km,
                radii,
                tilt_rad=(s[0] * f.ifov_rad, s[1] * f.ifov_rad),
            )
            for f, s in zip(frames, shifts, strict=True)
        ]
        flat = np.concatenate(res)
        med = float(np.median(flat))
        sigma = _MAD_TO_SIGMA * float(np.median(np.abs(flat - med)))
        keep = [np.abs(r - med) <= clip_sigma * sigma for r in res]
        radii, shifts = _fit_once(frames, keep, radii, free_radii=free_radii)
    residuals = []
    every = []
    for f, s, k in zip(frames, shifts, keep, strict=True):
        r = limb_residuals_km(
            f.los_cam,
            f.cam_to_body,
            f.cam_pos_km,
            radii,
            tilt_rad=(s[0] * f.ifov_rad, s[1] * f.ifov_rad),
        )
        residuals.append(np.where(k, r, np.nan))
        every.append(r)
    kept = np.concatenate([r[np.isfinite(r)] for r in residuals])
    rms = float(np.sqrt(np.mean(np.square(kept))))
    return EllipsoidFit(
        radii_km=(float(radii[0]), float(radii[1]), float(radii[2])),
        shifts_px=shifts,
        residuals_km=residuals,
        rms_km=rms,
        rms_all_km=float(np.sqrt(np.mean(np.square(np.concatenate(every))))),
    )


def bootstrap_rms(
    frames: Sequence[LimbFrame],
    radii0: RadiiType,
    *,
    n_draws: int = 100,
    seed: int = 1402,
    clip_sigma: float = _CLIP_SIGMA,
    free_radii: bool = True,
) -> NDArrayFloatType:
    """The limb roughness refitted on frames drawn with replacement.

    Frames, rather than points, are drawn because the topography along one limb is
    correlated from point to point.

    Parameters:
        frames: The measured frames.
        radii0: The starting radii in km.
        n_draws: How many draws to make.
        seed: The random seed.
        clip_sigma: How many robust sigmas from the median a kept point may lie.
        free_radii: Whether the radii are fitted.

    Returns:
        ``(n_draws,)`` the RMS of each draw's fit, in km.
    """
    rng = np.random.default_rng(seed)
    out = np.empty(n_draws)
    for i in range(n_draws):
        pick = rng.integers(0, len(frames), len(frames))
        out[i] = fit_ellipsoid(
            [frames[j] for j in pick], radii0, clip_sigma=clip_sigma, free_radii=free_radii
        ).rms_km
    return out


def point_noise_km(fit: EllipsoidFit) -> float:
    """An upper bound on the per-point measurement noise, from second differences.

    For independent noise of sigma s the second difference along the limb has variance
    ``6 s^2``; topography at the one-pixel scale adds to it, so this is an upper bound.

    Parameters:
        fit: A fitted ellipsoid.

    Returns:
        The noise in km, pooled over frames by the median absolute deviation.
    """
    diffs = [np.diff(r, 2) for r in fit.residuals_km]
    flat = np.concatenate(diffs)
    flat = flat[np.isfinite(flat)]
    return float(_MAD_TO_SIGMA * np.median(np.abs(flat - np.median(flat))) / np.sqrt(6.0))


def _edge_offsets(
    image: NDArrayFloatType,
    points_vu: NDArrayFloatType,
    normals_vu: NDArrayFloatType,
    reach_px: float,
) -> tuple[NDArrayFloatType, NDArrayFloatType, NDArrayFloatType, NDArrayFloatType]:
    """The signed distance along each normal to the steepest outward fall.

    Parameters:
        image: The frame, finite everywhere.
        points_vu: ``(N, 2)`` track centers in array (pixel-center) coordinates.
        normals_vu: ``(N, 2)`` unit outward normals.
        reach_px: How far the search reaches either side of each center.

    Returns:
        The offsets in pixels (NaN where the steepest fall lies at the end of the reach
        or the track leaves the frame), and the brightness 2 px inside, 4 px outside,
        and 8 px outside the found edge.
    """
    half = reach_px + 8.0
    taps = np.arange(-half, half + _SAMPLE_PX / 2.0, _SAMPLE_PX)
    cv = points_vu[:, 0:1] + normals_vu[:, 0:1] * taps
    cu = points_vu[:, 1:2] + normals_vu[:, 1:2] * taps
    inside = (
        (cv.min(axis=1) >= 1.0)
        & (cu.min(axis=1) >= 1.0)
        & (cv.max(axis=1) <= image.shape[0] - 2.0)
        & (cu.max(axis=1) <= image.shape[1] - 2.0)
    )
    coeffs = scipy.ndimage.spline_filter(image, order=3)
    prof = scipy.ndimage.map_coordinates(
        coeffs, [cv.ravel(), cu.ravel()], order=3, prefilter=False, mode='nearest'
    ).reshape(cv.shape)
    fall = -np.gradient(prof, _SAMPLE_PX, axis=1)
    search = np.abs(taps) <= reach_px
    idx0 = int(np.argmax(search))
    sub = fall[:, search]
    j = np.argmax(sub, axis=1)
    ok = inside & (j > 0) & (j < sub.shape[1] - 1)
    rows = np.arange(len(j))
    jc = np.clip(j, 1, sub.shape[1] - 2)
    y0, y1, y2 = sub[rows, jc - 1], sub[rows, jc], sub[rows, jc + 1]
    denom = y0 - 2.0 * y1 + y2
    frac = np.where(denom < 0.0, 0.5 * (y0 - y2) / np.where(denom == 0, 1, denom), 0.0)
    offset = taps[idx0 + jc] + frac * _SAMPLE_PX
    step_in = round(2.0 / _SAMPLE_PX)
    step_out = round(4.0 / _SAMPLE_PX)
    k_in = np.clip(idx0 + jc - step_in, 0, taps.size - 1)
    k_out = np.clip(idx0 + jc + step_out, 0, taps.size - 1)
    k_far = np.clip(idx0 + jc + 2 * step_out, 0, taps.size - 1)
    return (
        np.where(ok, offset, np.nan),
        prof[rows, k_in],
        prof[rows, k_out],
        prof[rows, k_far],
    )


def _coarse_shift(
    image: NDArrayFloatType, points_vu: NDArrayFloatType, normals_vu: NDArrayFloatType
) -> tuple[int, int]:
    """The whole-pixel offset that best lays the predicted limb on the image's edge.

    The score of an offset is the outward brightness fall summed over the predicted limb
    points moved by it, which is a cross-correlation of the gradient images with the
    points' normals, computed by FFT on frames padded against wrap-around.

    Parameters:
        image: The frame.
        points_vu: ``(N, 2)`` predicted limb points in array coordinates.
        normals_vu: ``(N, 2)`` unit outward normals.

    Returns:
        The ``(dv, du)`` offset to add to the predicted points.
    """
    smooth = scipy.ndimage.gaussian_filter(image, 1.0)
    nv, nu = image.shape
    shape = (2 * nv, 2 * nu)
    iv = np.round(points_vu[:, 0]).astype(int) % shape[0]
    iu = np.round(points_vu[:, 1]).astype(int) % shape[1]
    total = np.zeros(shape, dtype=np.complex128)
    for axis in (0, 1):
        grad = np.zeros(shape)
        grad[:nv, :nu] = -scipy.ndimage.sobel(smooth, axis=axis)
        template = np.zeros(shape)
        np.add.at(template, (iv, iu), normals_vu[:, axis])
        total += np.conj(np.fft.fft2(template)) * np.fft.fft2(grad)
    score = np.real(np.fft.ifft2(total))
    dv = np.fft.fftfreq(shape[0], 1.0 / shape[0]).astype(int)
    du = np.fft.fftfreq(shape[1], 1.0 / shape[1]).astype(int)
    allowed = (np.abs(dv)[:, None] <= _MAX_SHIFT_PX) & (np.abs(du)[None, :] <= _MAX_SHIFT_PX)
    best = np.unravel_index(int(np.argmax(np.where(allowed, score, -np.inf))), shape)
    return int(dv[best[0]]), int(du[best[1]])


def measure_limb(obs: Any, body: str, spacecraft: str, *, spacing_px: float = 1.0) -> LimbFrame:
    """Measure the lit limb of one body in one frame.

    Parameters:
        obs: The oops observation, with its image in ``obs.data``.
        body: The body's SPICE name.
        spacecraft: The observer's SPICE name.
        spacing_px: The spacing of the tracks along the limb, in pixels.

    Returns:
        The measured limb.

    Raises:
        ValueError: If fewer than 50 limb points survive, with the count after each test.
    """
    et = float(obs.midtime)
    pos, lt = cspyce.spkpos(body, et, 'J2000', 'CN+S', spacecraft)
    pos = np.asarray(pos, dtype=np.float64)
    j2000_to_body = np.asarray(cspyce.pxform('J2000', f'IAU_{body}', et - lt))
    j2000_to_cam = np.asarray(
        obs.frame.wrt(oops.frame.Frame.J2000).transform_at_time(et).matrix.vals
    )
    cam_to_body = j2000_to_body @ j2000_to_cam.T
    cam_pos = -(j2000_to_body @ pos)
    sun, _ = cspyce.spkpos('SUN', et - lt, 'J2000', 'LT+S', body)
    sun_body = j2000_to_body @ np.asarray(sun, dtype=np.float64)
    sun_body /= np.linalg.norm(sun_body)
    radii = np.asarray(cspyce.bodvrd(body, 'RADII'), dtype=np.float64)

    center_uv = np.asarray(obs.fov.uv_from_los(Vector3(j2000_to_cam @ pos)).vals)
    ifov = float(np.sqrt(abs(np.prod(obs.fov.uv_scale.vals))))
    rng_km = float(np.linalg.norm(pos))
    km_per_px = rng_km * ifov
    r_px = float(radii.mean()) / km_per_px
    image = np.asarray(np.ma.filled(np.ma.asarray(obs.data, dtype=np.float64), np.nan))
    # Missing pixels are filled for the whole-frame spline, and a track that comes within
    # 3 px of one is dropped.
    missing = scipy.ndimage.binary_dilation(~np.isfinite(image), iterations=3)
    image = np.where(np.isfinite(image), image, float(np.nanmedian(image)))

    n_tracks = int(2.0 * np.pi * r_px / spacing_px)
    theta = np.arange(n_tracks) * (2.0 * np.pi / n_tracks)
    normal_uv = np.stack([np.sin(theta), -np.cos(theta)], axis=-1)
    radial = np.arange(
        0.8 * r_px * radii.min() / radii.mean(), 1.2 * r_px * radii.max() / radii.mean(), 1.0
    )
    track_uv = center_uv + normal_uv[:, np.newaxis, :] * radial[np.newaxis, :, np.newaxis]
    los = np.asarray(obs.fov.los_from_uv(Pair(track_uv.reshape(-1, 2))).vals)
    los /= np.linalg.norm(los, axis=1, keepdims=True)
    q_res = limb_residuals_km(los, cam_to_body, cam_pos, radii).reshape(n_tracks, -1)
    outside = q_res > 0.0
    first_out = np.argmax(outside, axis=1)
    good = (first_out > 0) & outside.any(axis=1)
    j = np.clip(first_out, 1, radial.size - 1)
    rows = np.arange(n_tracks)
    r0, r1 = q_res[rows, j - 1], q_res[rows, j]
    sil_r = radial[j - 1] + (0.0 - r0) / (r1 - r0)
    sil_uv = center_uv + normal_uv * sil_r[:, np.newaxis]

    # The lit test: the surface 2 px inside the predicted limb faces the Sun.  At the limb
    # itself the incidence is 90 degrees whenever the phase is zero, so the limb point
    # alone cannot tell a lit limb from a dark one.
    in_uv = center_uv + normal_uv * (sil_r - 2.0)[:, np.newaxis]
    in_los = np.asarray(obs.fov.los_from_uv(Pair(in_uv)).vals)
    in_los /= np.linalg.norm(in_los, axis=1, keepdims=True)
    d = in_los @ cam_to_body.T
    w = 1.0 / np.square(radii)
    qa = np.square(d) @ w
    qb = 2.0 * (d @ (w * cam_pos))
    qc = float(np.square(cam_pos) @ w) - 1.0
    disc = np.maximum(qb * qb - 4.0 * qa * qc, 0.0)
    t = (-qb - np.sqrt(disc)) / (2.0 * qa)
    p = cam_pos + t[:, np.newaxis] * d
    nrm = p * w
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    lit = nrm @ sun_body > np.cos(np.radians(_MAX_INCIDENCE_DEG))
    good &= lit
    counts = {'tracks': n_tracks, 'lit': int(good.sum())}
    if good.sum() < 50:
        raise ValueError(f'too few limb points: {counts}')

    # Array coordinates put a pixel's center on an integer; oops puts its corner there.
    sil_vu = np.stack([sil_uv[:, 1] - 0.5, sil_uv[:, 0] - 0.5], axis=-1)
    normal_vu = np.stack([normal_uv[:, 1], normal_uv[:, 0]], axis=-1)
    dv, du = _coarse_shift(image, sil_vu[good], normal_vu[good])
    reach = float(np.clip(_REACH_KM / km_per_px, _MIN_REACH_PX, _MAX_REACH_PX))
    offset, bright_in, bright_out, bright_far = _edge_offsets(
        image, sil_vu + np.array([dv, du]), normal_vu, reach
    )
    # The noise of the background, from pixels well off the disc.
    vv, uu = np.mgrid[0 : image.shape[0], 0 : image.shape[1]]
    dist = np.hypot(vv - (center_uv[1] - 0.5 + dv), uu - (center_uv[0] - 0.5 + du))
    sky_pix = image[dist > 1.3 * r_px]
    sky_sigma = 1.0
    if sky_pix.size > 1000:
        sky_sigma = max(_MAD_TO_SIGMA * float(np.median(np.abs(np.diff(sky_pix)))) / 2**0.5, 1.0)
    contrast = bright_in - bright_out
    good &= np.isfinite(offset)
    if missing.any():
        steps = np.arange(-reach - 4.0, reach + 8.5, 1.0)
        start = sil_vu + np.array([dv, du])
        tv = start[:, 0:1] + normal_vu[:, 0:1] * steps
        tu = start[:, 1:2] + normal_vu[:, 1:2] * steps
        hit = scipy.ndimage.map_coordinates(
            missing.astype(np.float64), [tv.ravel(), tu.ravel()], order=0, mode='nearest'
        ).reshape(tv.shape)
        good &= ~(hit > 0.5).any(axis=1)
    counts['edge_found'] = int(good.sum())
    good &= contrast > 10.0 * sky_sigma
    counts['contrast'] = int(good.sum())
    good &= np.abs(bright_far - bright_out) < 0.1 * contrast
    counts['flat_background'] = int(good.sum())
    if good.sum() < 50:
        raise ValueError(f'too few limb points: {counts}')
    obs_uv = sil_uv[good] + np.array([du, dv]) + normal_uv[good] * offset[good, np.newaxis]
    obs_los = np.asarray(obs.fov.los_from_uv(Pair(obs_uv)).vals)
    obs_los /= np.linalg.norm(obs_los, axis=1, keepdims=True)
    return LimbFrame(
        name=str(getattr(obs, 'filespec', '') or ''),
        los_cam=obs_los,
        cam_to_body=cam_to_body,
        cam_pos_km=cam_pos,
        ifov_rad=ifov,
        km_per_px=km_per_px,
        angle_deg=np.degrees(theta[good]),
        counts=counts,
    )


def _load_obs(path: str) -> tuple[Any, str]:
    """Read a frame through the oops host for its instrument.

    Parameters:
        path: The image file in the holdings.

    Returns:
        The oops observation and the observer's SPICE id.

    Raises:
        ValueError: If no reader takes the file.
    """
    name = path.rsplit('/', 1)[-1].upper()
    obs: Any
    if name.startswith(('N1', 'W1')):
        import host_cassini

        obs = host_cassini.CassiniISS.from_file(path, fast_distortion=False)
    elif name.endswith('_GEOMED.IMG'):
        # Voyager is measured only on the geometrically corrected product.
        import oops.hosts.voyager.iss

        obs = oops.hosts.voyager.iss.from_file(path)  # type: ignore[no-untyped-call]
    elif name.startswith('C') and name.endswith(('R.IMG', 'S.IMG')):
        import oops.hosts.galileo.ssi

        obs = oops.hosts.galileo.ssi.from_file(path, full_fov=True)
    elif name.startswith('LOR_'):
        import oops.hosts.newhorizons.lorri

        obs = oops.hosts.newhorizons.lorri.from_file(  # type: ignore[no-untyped-call]
            path, calibration=False
        )
    else:
        raise ValueError(f'no reader for {path}')
    # oops keeps the observer's SPICE code only as a private attribute.
    return obs, str(obs.path._spice_path_code)


def main(argv: Sequence[str] | None = None) -> None:
    """Measure one body's limb roughness from the frames named on the command line.

    Parameters:
        argv: The command line, without the program name.
    """
    parser = argparse.ArgumentParser(description=__doc__.split('\n', 1)[0])
    parser.add_argument('body')
    parser.add_argument('frames', nargs='+')
    parser.add_argument('--bootstrap', type=int, default=100)
    parser.add_argument('--clip-sigma', type=float, default=_CLIP_SIGMA)
    parser.add_argument(
        '--fixed-radii', action='store_true', help='keep the kernel radii; fit only centers'
    )
    args = parser.parse_args(argv)
    frames: list[LimbFrame] = []
    per_frame: list[dict[str, Any]] = []
    for path in args.frames:
        try:
            obs, spacecraft = _load_obs(path)
            frame = measure_limb(obs, args.body, spacecraft)
        except Exception as exc:  # one unreadable frame must not stop the others
            per_frame.append({'frame': path, 'error': repr(exc)})
            continue
        frames.append(LimbFrame(**{**frame.__dict__, 'name': path.rsplit('/', 1)[-1]}))
    radii0 = [float(r) for r in cspyce.bodvrd(args.body, 'RADII')]
    free = not args.fixed_radii
    fit = fit_ellipsoid(frames, radii0, clip_sigma=args.clip_sigma, free_radii=free)
    # A frame whose limb the fit mostly clips was measured on something other than the
    # limb (a misplaced alignment, a neighbor's edge); it is dropped and the rest refitted.
    good = [
        int(np.isfinite(r).sum()) >= _MIN_FRAME_POINTS and np.isfinite(r).mean() >= 0.5
        for r in fit.residuals_km
    ]
    if not all(good):
        for f, ok in zip(frames, good, strict=True):
            if not ok:
                per_frame.append({'frame': f.name, 'error': 'limb mostly clipped by the fit'})
        frames = [f for f, ok in zip(frames, good, strict=True) if ok]
        fit = fit_ellipsoid(frames, radii0, clip_sigma=args.clip_sigma, free_radii=free)
    draws = bootstrap_rms(
        frames, fit.radii_km, n_draws=args.bootstrap, clip_sigma=args.clip_sigma, free_radii=free
    )
    for f, s, r in zip(frames, fit.shifts_px, fit.residuals_km, strict=True):
        kept = r[np.isfinite(r)]
        per_frame.append(
            {
                'frame': f.name,
                'km_per_px': round(f.km_per_px, 4),
                'points': int(kept.size),
                'clipped': int(r.size - kept.size),
                'counts': f.counts,
                'shift_px': [round(float(s[0]), 3), round(float(s[1]), 3)],
                'rms_km': round(float(np.sqrt(np.mean(kept**2))), 4),
                'rms_px': round(float(np.sqrt(np.mean(kept**2))) / f.km_per_px, 3),
            }
        )
    noise = point_noise_km(fit)
    json.dump(
        {
            'body': args.body,
            'frames': len(frames),
            'points': int(sum(np.isfinite(r).sum() for r in fit.residuals_km)),
            'radii_km': [round(r, 3) for r in fit.radii_km],
            'rms_km': round(fit.rms_km, 4),
            'rms_all_km': round(fit.rms_all_km, 4),
            'bootstrap_sigma_km': round(float(np.std(draws, ddof=1)), 4),
            'point_noise_km_upper': round(noise, 4),
            'per_frame': per_frame,
        },
        sys.stdout,
        indent=1,
    )
    print()


if __name__ == '__main__':
    main()
