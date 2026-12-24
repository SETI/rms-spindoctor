"""The whole-scene PSF kernel and its application.

The optics-stage PSF is a separately-normalized Gaussian core plus a Moffat or a
power-law wing.  These tests cover kernel normalization, the exact wing energy
fraction, the power-law wing's encircled light against its integral, that a
delta reproduces the kernel, that an edge blurs into a PSF-shaped ramp, and
that an elliptical core respects its axis sigmas.  Further tests check that
blurring each cluster of lit pixels on its own crop gives the same result as one
convolution of the whole frame, to rounding.
"""

from collections.abc import Callable

import numpy as np
import pytest
from scipy.signal import fftconvolve

from spindoctor.sim.instruments.resolvers import resolve_psf_truncation_px
from spindoctor.sim.instruments.schema import MoffatWing, PowerLawWing, PsfKernel
from spindoctor.sim.render.optics.psf import (
    apply_psf,
    clear_psf_caches,
    jitter_kernel,
    psf_kernel,
    wing_profile,
)
from spindoctor.sim.render.stages import RenderGrid
from spindoctor.sim.scene.truth_optics import OpticsJitterStep, OpticsPsfJitter
from spindoctor.support.types import NDArrayFloatType


def _grid(factor: int) -> RenderGrid:
    """A render grid with the given factor; the PSF reads only the factor."""
    return RenderGrid((64, 64), factor)


def moffat_kernel(sigma_v: float, sigma_u: float, w: float, *, r0: float, n: float) -> PsfKernel:
    """A kernel with a Moffat wing."""
    return PsfKernel(
        sigma_v=sigma_v, sigma_u=sigma_u, w=w, wing=MoffatWing(form='moffat', r0=r0, n=n)
    )


def _kernel(**over: float) -> np.ndarray:
    """A default kernel with optional parameter overrides."""
    params: dict[str, float] = {'sigma_v': 0.7, 'sigma_u': 0.7, 'w': 0.1, 'r0': 2.0, 'n': 3.0}
    params.update(over)
    kernel = moffat_kernel(
        params['sigma_v'], params['sigma_u'], params['w'], r0=params['r0'], n=params['n']
    )
    return psf_kernel(kernel, truncation_px=8, grid=_grid(2))


def test_kernel_sums_to_one() -> None:
    """The composed kernel conserves flux (unit sum)."""
    assert abs(float(_kernel().sum()) - 1.0) < 1e-9


def test_wing_fraction_is_the_exact_mixing_weight() -> None:
    """w is exactly the wing energy fraction: the kernel is (1-w)*core + w*wing."""
    core = _kernel(w=0.0)
    wing = _kernel(w=1.0)
    mixed = _kernel(w=0.3)
    assert np.allclose(mixed, 0.7 * core + 0.3 * wing, atol=1e-12)


def test_core_and_wing_each_normalize_to_unity() -> None:
    """Each term integrates to 1, so the mixing weight means what it says."""
    assert abs(float(_kernel(w=0.0).sum()) - 1.0) < 1e-9
    assert abs(float(_kernel(w=1.0).sum()) - 1.0) < 1e-9


def test_delta_reproduces_the_kernel() -> None:
    """Convolving a centered delta returns the kernel itself."""
    kernel = _kernel()
    size = kernel.shape[0]
    signal = np.zeros((size, size), dtype=np.float64)
    signal[size // 2, size // 2] = 1.0
    point_e = np.zeros_like(signal)
    apply_psf(
        signal,
        point_e,
        kernel=moffat_kernel(0.7, 0.7, 0.1, r0=2.0, n=3.0),
        truncation_px=8,
        grid=_grid(2),
    )
    assert np.allclose(signal, kernel, atol=1e-10)


def test_edge_becomes_a_monotonic_ramp() -> None:
    """A step edge in the frame interior blurs into a smooth, monotonic ramp."""
    signal = np.zeros((40, 40), dtype=np.float64)
    signal[:, 20:35] = 1.0
    point_e = np.zeros_like(signal)
    apply_psf(
        signal,
        point_e,
        kernel=moffat_kernel(0.7, 0.7, 0.0, r0=2.0, n=3.0),
        truncation_px=8,
        grid=_grid(1),
    )
    profile = signal[20, :]
    # The rising edge near u=20 is a smooth, monotonic ramp from dark to lit.
    transition = profile[15:26]
    assert np.all(np.diff(transition) >= -1e-9)
    assert float(profile[16]) < 0.05
    assert float(profile[24]) > 0.95


def test_elliptical_core_is_wider_along_the_larger_sigma() -> None:
    """sigma_v > sigma_u spreads a point wider along v than along u."""
    signal = np.zeros((60, 60), dtype=np.float64)
    signal[30, 30] = 1.0
    point_e = np.zeros_like(signal)
    apply_psf(
        signal,
        point_e,
        kernel=moffat_kernel(2.0, 0.8, 0.0, r0=2.0, n=3.0),
        truncation_px=8,
        grid=_grid(1),
    )
    vv, uu = np.mgrid[0:60, 0:60]
    total = float(signal.sum())
    var_v = float((signal * (vv - 30.0) ** 2).sum()) / total
    var_u = float((signal * (uu - 30.0) ** 2).sum()) / total
    assert var_v > var_u


def _core_moments(angle_deg: float) -> tuple[float, float, float]:
    """Return the major sigma, minor sigma, and major-axis angle of a turned core's kernel.

    The kernel has no wing, so its second moments about its center are the core's.  Its
    axes are 3 and 1 detector pixels, with the 3 px axis ``angle_deg`` from u toward v.
    """
    kernel = PsfKernel(
        sigma_v=1.0,
        sigma_u=3.0,
        w=0.0,
        wing=MoffatWing(form='moffat', r0=2.0, n=3.0),
        angle_deg=angle_deg,
    )
    image = psf_kernel(kernel, truncation_px=14, grid=_grid(2))
    grid = _grid(2)
    offsets = grid.to_detector(np.arange(image.shape[0], dtype=np.float64) - image.shape[0] // 2)
    dv, du = np.meshgrid(offsets, offsets, indexing='ij')
    cov = np.array(
        [
            [(image * dv * dv).sum(), (image * dv * du).sum()],
            [(image * dv * du).sum(), (image * du * du).sum()],
        ]
    )
    values, vectors = np.linalg.eigh(cov)
    angle = float(np.degrees(np.arctan2(vectors[0, 1], vectors[1, 1])))
    return float(np.sqrt(values[1])), float(np.sqrt(values[0])), (angle + 90.0) % 180.0 - 90.0


def test_a_turned_core_keeps_its_axis_ratio() -> None:
    """The second moments of a turned core give its axes' sigmas, 3 and 1 px."""
    major, minor, _ = _core_moments(-25.0)
    assert major / minor == pytest.approx(3.0, rel=1e-3)


def test_a_turned_core_lies_at_its_angle() -> None:
    """The second moments of a turned core put its major axis at the stated angle."""
    _, _, angle = _core_moments(-25.0)
    assert angle == pytest.approx(-25.0, abs=0.05)


def test_a_core_turned_by_zero_is_the_axis_aligned_core_exactly() -> None:
    """With no angle the kernel is the axis-aligned form every camera drew before."""
    kernel = moffat_kernel(1.3, 0.8, 0.2, r0=2.0, n=3.0)
    assert kernel.angle_deg == 0.0
    grid = _grid(2)
    radius = grid.to_render_count(8)
    offsets = grid.to_detector(np.arange(-radius, radius + 1, dtype=np.float64))
    dv, du = np.meshgrid(offsets, offsets, indexing='ij')
    core = np.exp(-0.5 * ((dv / 1.3) ** 2 + (du / 0.8) ** 2))
    core /= core.sum()
    wing = wing_profile(kernel.wing, np.sqrt(dv**2 + du**2))
    wing /= wing.sum()
    expected = 0.8 * core + 0.2 * wing
    assert np.array_equal(psf_kernel(kernel, truncation_px=8, grid=grid), expected)


def test_point_source_plane_is_also_blurred() -> None:
    """A star in the point-source plane inherits the same kernel."""
    signal = np.zeros((40, 40), dtype=np.float64)
    point_e = np.zeros((40, 40), dtype=np.float64)
    point_e[20, 20] = 100.0
    apply_psf(
        signal,
        point_e,
        kernel=moffat_kernel(1.0, 1.0, 0.0, r0=2.0, n=3.0),
        truncation_px=8,
        grid=_grid(1),
    )
    assert float(point_e[20, 20]) < 100.0
    assert float(point_e[20, 21]) > 0.0
    assert abs(float(point_e.sum()) - 100.0) < 1e-6


def _blur(signal: np.ndarray) -> np.ndarray:
    """Blur a copy of a signal plane with the default kernel, no stars."""
    out = signal.copy()
    apply_psf(
        out,
        np.zeros_like(out),
        kernel=moffat_kernel(0.7, 0.7, 0.1, r0=2.0, n=3.0),
        truncation_px=8,
        grid=_grid(2),
    )
    return out


def _ring_around_a_star() -> np.ndarray:
    """An annulus with a separate star inside its box, where blocks overhang the frame."""
    signal = np.zeros((300, 280), dtype=np.float64)
    vv, uu = np.mgrid[0:300, 0:280]
    radius = np.hypot(vv - 150.0, uu - 140.0)
    signal[(radius > 90.0) & (radius < 100.0)] = 0.4
    signal[150, 140] = 7.0
    return signal


def _cut_by_the_frame_edge() -> np.ndarray:
    """Content touching the top edge and the bottom-right corner."""
    signal = np.zeros((300, 280), dtype=np.float64)
    signal[0:20, 100:160] = 0.5
    signal[290:300, 260:280] = 0.8
    return signal


@pytest.mark.parametrize(
    'make_signal',
    [
        pytest.param(_ring_around_a_star, id='cluster_inside_another_box'),
        pytest.param(_cut_by_the_frame_edge, id='frame_edge'),
    ],
)
def test_cluster_blur_matches_the_whole_frame_convolution(
    make_signal: Callable[[], np.ndarray],
) -> None:
    """Blurring each lit cluster on its own crop gives the whole-frame blur to rounding."""
    signal = make_signal()
    expected = fftconvolve(signal, _kernel(), mode='same')
    out = _blur(signal)
    assert float(np.max(np.abs(out - expected))) <= 1e-14 * float(np.max(expected))


def test_a_fully_lit_plane_gives_the_whole_frame_convolution_exactly() -> None:
    """A plane lit everywhere gives exactly one whole-frame convolution."""
    signal = np.random.default_rng(5).uniform(0.0, 1.0, size=(120, 100))
    assert np.array_equal(_blur(signal), fftconvolve(signal, _kernel(), mode='same'))


def test_a_fully_lit_float32_plane_gives_the_float64_convolution_rounded() -> None:
    """A float32 plane is convolved in float64, as fftconvolve does, then stored."""
    signal = np.random.default_rng(7).uniform(0.0, 1.0, size=(120, 100)).astype(np.float32)
    expected = fftconvolve(signal, _kernel(), mode='same').astype(np.float32)
    assert _blur(signal).tobytes() == expected.tobytes()


def test_a_one_pixel_kernel_leaves_the_plane_exactly() -> None:
    """A kernel cut to one pixel gives the whole-frame convolution, the plane itself."""
    signal = np.random.default_rng(6).uniform(0.0, 1.0, size=(120, 100))
    out = signal.copy()
    apply_psf(
        out,
        np.zeros_like(out),
        kernel=moffat_kernel(0.7, 0.7, 0.0, r0=2.0, n=3.0),
        truncation_px=0,
        grid=_grid(1),
    )
    assert np.array_equal(out, signal)


def test_coiss_uses_a_wider_truncation_window() -> None:
    """Cassini cameras get the documented wider PSF window."""
    assert resolve_psf_truncation_px('coiss_nac') == 32
    assert resolve_psf_truncation_px('gossi') == 16
    assert resolve_psf_truncation_px(None) == 16


def test_clear_psf_caches_empties_the_kernel_cache() -> None:
    """After a kernel is built, clearing leaves the kernel cache empty."""
    _kernel()
    assert psf_kernel.cache_info().currsize > 0
    clear_psf_caches()
    assert psf_kernel.cache_info().currsize == 0


# A power-law wing: flat inside 1 px, r**-2.5 out to 10 px, and zero beyond.
_POWER_LAW = PowerLawWing(form='power_law', index=2.5, r_inner=1.0, r_outer=10.0)


def _power_law_kernel(w: float) -> tuple[np.ndarray, np.ndarray]:
    """The kernel with the power-law wing, on an 8-times grid, and each sample's radius."""
    kernel = PsfKernel(sigma_v=0.7, sigma_u=0.7, w=w, wing=_POWER_LAW)
    image = psf_kernel(kernel, truncation_px=12, grid=_grid(8))
    offsets = (np.arange(image.shape[0]) - image.shape[0] // 2) / 8.0
    dv, du = np.meshgrid(offsets, offsets, indexing='ij')
    return image, np.hypot(dv, du)


def _power_law_light(radius: float) -> float:
    """The power-law wing's light within ``radius`` (at least ``r_inner``), integrated."""
    a, p = _POWER_LAW.r_inner, _POWER_LAW.index
    return float(
        np.pi * a**2 + 2.0 * np.pi * a**p * (radius ** (2.0 - p) - a ** (2.0 - p)) / (2.0 - p)
    )


def test_the_power_law_wing_holds_its_integrated_light() -> None:
    """The wing's light within 4 px over its whole light is the integral's, to sampling."""
    image, radius = _power_law_kernel(1.0)
    expected = _power_law_light(4.0) / _power_law_light(_POWER_LAW.r_outer)
    assert float(image[radius <= 4.0].sum()) == pytest.approx(expected, rel=1e-3)


def test_the_power_law_wing_is_zero_beyond_its_outer_radius() -> None:
    """The kernel of a pure power-law wing is zero outside the wing's outer radius."""
    image, radius = _power_law_kernel(1.0)
    assert float(image[radius > _POWER_LAW.r_outer].max()) == 0.0


def test_a_power_law_kernel_sums_to_one() -> None:
    """A Gaussian core with a power-law wing conserves flux."""
    image, _ = _power_law_kernel(0.4)
    assert float(image.sum()) == pytest.approx(1.0, abs=1e-12)


# Pointing jitter, folded into the kernel on the same render grid.
_JITTER_GRID = 4


def _moment(image: NDArrayFloatType, axis: int) -> float:
    """The kernel's second moment about its center along one axis, in detector pixels."""
    offsets = (np.arange(image.shape[0]) - image.shape[0] // 2) / _JITTER_GRID
    dv, du = np.meshgrid(offsets, offsets, indexing='ij')
    return float((image * (dv if axis == 0 else du) ** 2).sum())


def _jittered(jitter: OpticsPsfJitter | None) -> NDArrayFloatType:
    """The default kernel with a jitter track."""
    kernel = moffat_kernel(0.7, 0.7, 0.0, r0=2.0, n=3.0)
    return psf_kernel(kernel, truncation_px=8, grid=_grid(_JITTER_GRID), jitter=jitter)


def test_zero_jitter_leaves_the_kernel_unchanged() -> None:
    """A track of zero width gives the optics kernel bit for bit."""
    assert np.array_equal(_jittered(OpticsPsfJitter(sigma_px=0.0)), _jittered(None))


def test_a_one_directional_jitter_widens_the_kernel_along_its_angle() -> None:
    """A Gaussian track along v adds its variance along v and none along u."""
    base = _jittered(None)
    image = _jittered(OpticsPsfJitter(sigma_px=1.0, angle_deg=0.0))
    assert _moment(image, 0) == pytest.approx(_moment(base, 0) + 1.0, rel=0.01)
    assert _moment(image, 1) == pytest.approx(_moment(base, 1), rel=1e-6)


def test_a_track_narrower_than_the_sample_spacing_still_widens_the_kernel() -> None:
    """A track a hundredth of a detector pixel wide is not lost between samples."""
    base = _jittered(None)
    image = _jittered(OpticsPsfJitter(sigma_px=0.01, angle_deg=0.0))
    assert _moment(image, 0) > _moment(base, 0) + 1e-4


def test_a_diagonal_jitter_splits_its_variance_between_the_axes() -> None:
    """A track at 45 degrees adds half its variance along each axis, to the splat."""
    base = _jittered(None)
    image = _jittered(OpticsPsfJitter(sigma_px=1.0, angle_deg=45.0))
    assert _moment(image, 0) == pytest.approx(_moment(base, 0) + 0.5, rel=0.02)
    assert _moment(image, 1) == pytest.approx(_moment(base, 1) + 0.5, rel=0.02)


def test_a_jittered_kernel_sums_to_one() -> None:
    """The jitter conserves flux."""
    image = _jittered(OpticsPsfJitter(sigma_px=1.5, angle_deg=30.0))
    assert float(image.sum()) == pytest.approx(1.0, abs=1e-12)


def test_a_two_step_track_gives_two_peaks_at_the_step_separation() -> None:
    """Two pointing positions 3 px apart, dwelling 1 and 3, make two weighted spots."""
    jitter = OpticsPsfJitter(
        steps=(OpticsJitterStep(dwell=1.0), OpticsJitterStep(du_px=3.0, dwell=3.0))
    )
    image = jitter_kernel(jitter, radius=32, grid=_grid(_JITTER_GRID))
    center = 32
    assert image[center, center] == pytest.approx(0.25)
    assert image[center, center + 3 * _JITTER_GRID] == pytest.approx(0.75)
    assert float(image.sum()) == pytest.approx(1.0)


def test_a_half_pixel_step_splits_over_the_two_nearest_render_pixels() -> None:
    """A step between render pixels keeps its mean position by bilinear weights."""
    jitter = OpticsPsfJitter(steps=(OpticsJitterStep(du_px=0.375),))
    image = jitter_kernel(jitter, radius=8, grid=_grid(_JITTER_GRID))
    assert image[8, 9] == pytest.approx(0.5)
    assert image[8, 10] == pytest.approx(0.5)


def test_a_zero_width_track_is_a_unit_center_pixel() -> None:
    """A Gaussian track of zero sigma leaves the origin pixel at 1 and all others at 0."""
    image = jitter_kernel(OpticsPsfJitter(sigma_px=0.0), radius=8, grid=_grid(_JITTER_GRID))
    assert image[8, 8] == 1.0
    assert float(image.sum()) == 1.0


def test_a_track_beyond_the_window_is_refused() -> None:
    """A step outside the kernel window leaves no light to place."""
    jitter = OpticsPsfJitter(steps=(OpticsJitterStep(du_px=50.0),))
    with pytest.raises(ValueError, match='outside the PSF window'):
        jitter_kernel(jitter, radius=8, grid=_grid(_JITTER_GRID))


def test_jitter_blurs_a_point_source_along_the_track_and_conserves_flux() -> None:
    """A star through the jittered kernel spreads along u and keeps its electrons."""
    point = np.zeros((96, 96))
    point[48, 48] = 1000.0
    out = point.copy()
    apply_psf(
        np.zeros_like(out),
        out,
        kernel=moffat_kernel(0.7, 0.7, 0.0, r0=2.0, n=3.0),
        truncation_px=8,
        grid=_grid(_JITTER_GRID),
        jitter=OpticsPsfJitter(sigma_px=1.0, angle_deg=90.0),
    )
    cols = np.arange(96)[None, :] - 48
    rows = np.arange(96)[:, None] - 48
    assert float(out.sum()) == pytest.approx(1000.0, rel=1e-9)
    assert float((out * cols**2).sum() / out.sum()) > 2.0 * float((out * rows**2).sum() / out.sum())
