"""Flux-normalized point-source star deposition and the background sky field.

Stars deposit their total flux (``zero_point * 10**(-0.4 * vmag) * exposure``)
as sub-pixel point masses in the detector-native point-source plane; the
whole-scene optics PSF is their only convolution, and the box-mean downsample
conserves the per-star detector-grid sum.  A floor scene's rendered star sigma
equals the navigator's configured sigma, an ``instrument_defaults`` star
reproduces the catalog kernel, and the flux scales as expected with exposure and
magnitude.  The background sky field draws its counts from a star-count law and
renders them through the same path, down to a faint cutoff where a star's total flux
equals the read noise over its PSF core.
"""

import math
from typing import Any

import numpy as np
import pytest
from scipy.signal import fftconvolve
from starcat import Star as CatalogStar
from tests.spindoctor.sim.scenes import (
    frame_scene,
    quiet_instrument_defaults,
    settings_for,
    star_entry,
    typed_scene,
    zero_bias,
)

from spindoctor.sim.instruments.resolvers import (
    filter_star_flux_scale,
    resolve_psf_kernel,
    resolve_psf_truncation_px,
    resolve_star_flux_zero_point,
)
from spindoctor.sim.render.detector.params import calibration_map
from spindoctor.sim.render.driver import clear_render_caches, render_scene
from spindoctor.sim.render.optics.psf import psf_kernel
from spindoctor.sim.render.radiance.compose import _nominal_read_noise, sky_star_faint_cutoff_mag
from spindoctor.sim.render.radiance.sky import (
    faint_sky_cutoff_mag,
    render_sky_counts,
)
from spindoctor.sim.render.radiance.stars import (
    STAR_COLOR_REFERENCE_BV,
    clear_star_caches,
    render_stars,
    total_flux_for_vmag,
)
from spindoctor.sim.render.stages import RenderGrid
from spindoctor.sim.scene.truth import Star, StarCompanion
from spindoctor.sim.scene.truth_sky import sky_counts_law

# Explicit zeroing of every stochastic detector knob, so the star-profile
# measurements below see only the deterministic signal chain.
_QUIET_NOISE: dict[str, Any] = {
    'poisson': False,
    'read_noise_dn': 0.0,
    'dark_current_e_per_sec': 0.0,
}


def _star_scene(instrument: str, *, vmag: float = 6.2, **extra: Any) -> dict[str, Any]:
    """A single centered star on a quiet detector, plus extra top-level keys.

    The default magnitude is bright enough to sample the PSF well but below
    saturation at the coiss_wac zero point the profile tests use.
    """
    scene = frame_scene(
        instrument=instrument,
        exposure_sec=1.0,
        noise=dict(_QUIET_NOISE),
        detector=zero_bias(),
        stars=[star_entry(32.5, 32.5, vmag)],
    )
    scene.update(extra)
    return scene


def _moment_stats(img: np.ndarray, center: int, radius: int) -> tuple[float, float, float, float]:
    """Centroid and box-corrected moment sigmas of a star cutout.

    The detector image samples the pixel-integrated profile, which inflates
    the raw second moment by the pixel box variance (1/12); subtracting it
    recovers the underlying profile sigma.
    """
    win = img[center - radius : center + radius + 1, center - radius : center + radius + 1]
    vv, uu = np.mgrid[0 : win.shape[0], 0 : win.shape[1]].astype(np.float64)
    total = float(win.sum())
    mv = float((win * vv).sum()) / total
    mu = float((win * uu).sum()) / total
    var_v = float((win * (vv - mv) ** 2).sum()) / total
    var_u = float((win * (uu - mu) ** 2).sum()) / total
    sigma_v = float(np.sqrt(max(var_v - 1.0 / 12.0, 0.0)))
    sigma_u = float(np.sqrt(max(var_u - 1.0 / 12.0, 0.0)))
    return mv + center - radius, mu + center - radius, sigma_v, sigma_u


def _star_window_sum(instrument: str, *, vmag: float, exposure_sec: float) -> float:
    """Total DN in a wide window around a single centered star (background 0)."""
    scene = _star_scene(
        instrument,
        vmag=vmag,
        exposure_sec=exposure_sec,
        optics={'psf': {'match_navigator': True}},
    )
    img, _ = render_scene(scene)
    return float(img[20:45, 20:45].sum())


def test_flux_doubles_with_exposure() -> None:
    """Doubling the exposure doubles a star's integrated counts."""
    one = _star_window_sum('generic', vmag=6.0, exposure_sec=1.0)
    two = _star_window_sum('generic', vmag=6.0, exposure_sec=2.0)
    assert abs(two - 2.0 * one) < 0.02 * two


def test_flux_drops_ten_fold_per_two_and_a_half_mag() -> None:
    """A star 2.5 magnitudes fainter carries one tenth the flux."""
    bright = _star_window_sum('generic', vmag=4.0, exposure_sec=1.0)
    faint = _star_window_sum('generic', vmag=6.5, exposure_sec=1.0)
    assert abs(faint - bright / 10.0) < 0.02 * bright


def _point_mass_conservation(oversample: int) -> tuple[float, float]:
    """Return (integrated DN, expected DN) for one faint generic star at os."""
    scene = _star_scene(
        'generic',
        vmag=6.0,
        optics={'psf': {'match_navigator': True}},
        oversample=oversample,
    )
    img, meta = render_scene(scene)
    total_flux = float(meta['star_info'][0]['total_flux'])
    # Generic detector: gain 1, bias 0 in the star scene, so DN == electrons.
    return float(img[20:45, 20:45].sum()), total_flux


def test_point_mass_conserves_flux_at_os1() -> None:
    """At oversample 1 the integrated DN matches the deposited total flux."""
    got, expected = _point_mass_conservation(1)
    assert abs(got - expected) < 0.01 * expected


def test_point_mass_conserves_flux_at_os4() -> None:
    """At oversample 4 the box-mean downsample still conserves the total flux."""
    got, expected = _point_mass_conservation(4)
    assert abs(got - expected) < 0.01 * expected


def test_floor_star_sigma_equals_the_navigator_sigma() -> None:
    """A match_navigator floor star renders at the configured 0.77, not 0.77*sqrt(2)."""
    scene = _star_scene('coiss_wac', optics={'psf': {'match_navigator': True}})
    img, _ = render_scene(scene)
    _, _, sigma_v, sigma_u = _moment_stats(img, 32, 8)
    assert abs(sigma_v - 0.77) < 0.02 * 0.77
    assert abs(sigma_u - 0.77) < 0.02 * 0.77


def test_floor_star_centroid_lands_at_the_catalog_position() -> None:
    """The point-mass deposit puts the star centroid exactly at its position."""
    scene = _star_scene('coiss_wac', optics={'psf': {'match_navigator': True}})
    img, _ = render_scene(scene)
    cv, cu, _, _ = _moment_stats(img, 32, 8)
    assert abs(cv - 32.0) < 0.05
    assert abs(cu - 32.0) < 0.05


def test_floor_star_truth_records_the_rendered_sigma() -> None:
    """The star hit-test metadata carries the scene-PSF sigma, not a pre-spread one."""
    scene = _star_scene('coiss_wac', optics={'psf': {'match_navigator': True}})
    _, meta = render_scene(scene)
    assert meta['star_info'][0]['sigma'] == 0.77


def test_no_psf_star_truth_records_zero_sigma() -> None:
    """With no PSF block the truth records the spike's actual extent, 0.0.

    A stars scene without any PSF renders 1-pixel spikes; recording the
    navigator's configured sigma there would falsely mark the render as
    PSF-matched and hide the mismatch from floor-integrity checks.
    """
    scene = _star_scene('coiss_wac')
    _, meta = render_scene(scene)
    assert meta['star_info'][0]['sigma'] == 0.0


def test_no_psf_star_pixels_unchanged_by_sigma_record() -> None:
    """The recorded sigma is metadata only: the no-PSF deposit stays a spike."""
    scene = _star_scene('coiss_wac')
    img, _ = render_scene(scene)
    cutout = img[28:37, 28:37]
    # A 1-px spike concentrates essentially all cutout flux in one pixel.
    assert float(cutout.max()) / float(cutout.sum()) > 0.9


def test_instrument_defaults_star_reproduces_the_catalog_kernel() -> None:
    """An instrument_defaults star's profile is the catalog kernel to quantization.

    The reference is built the way the renderer builds it: the star's total flux
    deposited bilinearly on the oversampled grid, convolved with the instrument's
    catalog kernel, and box-downsampled.  A least-squares amplitude fit removes
    the flux scale; the per-pixel residual is then bounded by the detector's
    integer-DN rounding.  A faint magnitude keeps the star below saturation.
    """
    scene = _star_scene(
        'coiss_nac',
        vmag=8.0,
        artifacts=quiet_instrument_defaults('coiss_nac'),
        # A no-op distortion block disables the catalog residual so the
        # profile comparison sees only the PSF.
        optics={'distortion': {'k1': 0.0, 'k2': 0.0, 'nonradial_rms_px': 0.0}},
    )
    img, _ = render_scene(scene)
    radius = 10
    cut = img[32 - radius : 32 + radius + 1, 32 - radius : 32 + radius + 1].astype(np.float64)

    os = 4
    k = resolve_psf_kernel('coiss_nac')
    assert k is not None
    kernel = psf_kernel(
        k,
        truncation_px=resolve_psf_truncation_px('coiss_nac'),
        grid=RenderGrid((64, 64), os),
    )
    grid = np.zeros((64 * os, 64 * os), dtype=np.float64)
    pos = 32.0 * os + (os - 1) / 2.0
    low = int(np.floor(pos))
    frac = pos - low
    for dv, wv in ((0, 1.0 - frac), (1, frac)):
        for du, wu in ((0, 1.0 - frac), (1, frac)):
            grid[low + dv, low + du] += wv * wu
    det = fftconvolve(grid, kernel, mode='same').reshape(64, os, 64, os).mean(axis=(1, 3))
    ref = det[32 - radius : 32 + radius + 1, 32 - radius : 32 + radius + 1]

    amplitude = float((cut * ref).sum() / (ref * ref).sum())
    residual = np.abs(cut - amplitude * ref)
    assert float(cut.max()) > 20.0
    assert float(residual.max()) <= 0.6


def test_vidicon_star_renders_in_the_dn_domain() -> None:
    """A Voyager (vidicon) star deposits DN with no electron conversion.

    The vidicon zero point is in DN, so a faint star's integrated DN tracks
    ``zero_point * 10**(-0.4 * vmag) * exposure`` directly (no gain divide).  The
    frame is calibrated I/F, like a GEOMED product, so the test maps it back to DN
    through the frame's own calibration before summing.
    """
    scene = _star_scene(
        'vgiss_1_nac',
        # Bright enough that the PSF wings clear the 1-DN quantization step (so
        # little flux rounds away) yet below the 8-bit ceiling.
        vmag=1.2,
        optics={'psf': {'match_navigator': True}},
    )
    img, meta = render_scene(scene)
    calibration = calibration_map(settings_for(scene).detector, size_u=img.shape[1])
    assert calibration is not None
    total_dn = float(meta['star_info'][0]['total_flux'])
    got = float(calibration.to_dn(img[15:50, 15:50]).sum())
    assert abs(got - total_dn) < 0.05 * total_dn


def test_ghost_of_a_star_exists() -> None:
    """A star casts a ghost: a displaced faint copy of its point source."""
    dv, du = 12, -8
    scene = _star_scene(
        'coiss_nac',
        vmag=5.0,
        optics={
            'psf': {'match_navigator': True},
            'ghosts': [{'dv_px': dv, 'du_px': du, 'amplitude': 0.2, 'defocus_sigma': 1.0}],
        },
    )
    img, _ = render_scene(scene)
    # The main star sits at (32, 32); its ghost sits at (32 + dv, 32 + du).
    ghost = img[32 + dv - 3 : 32 + dv + 4, 32 + du - 3 : 32 + du + 4]
    assert float(ghost.max()) > 1.0


def test_sky_counts_scale_with_density_factor() -> None:
    """Doubling the density factor roughly doubles the deposited sky-star count."""

    def deposited(density: float) -> int:
        plane = np.zeros((512, 512), dtype=np.float64)
        cutoff = faint_sky_cutoff_mag(
            zero_point=1.0e7, exposure_sec=1.0, read_noise=12.0, psf_sigma=0.54
        )
        render_sky_counts(
            plane,
            seed=5,
            a=-3.1,
            b=0.34,
            density_factor=density,
            pixel_scale_arcsec=1.237,
            faint_cutoff_mag=cutoff,
            zero_point=1.0e7,
            exposure_sec=1.0,
            diffuse_flux_per_px=0.0,
            grid=RenderGrid((512, 512)),
            psf_sigma=0.0,
        )
        return int((plane > 0).sum())

    low = deposited(100.0)
    high = deposited(200.0)
    assert low > 100
    assert abs(high - 2.0 * low) < 0.2 * high


#: Stars per square degree brighter than V, counted in UCAC4 and Tycho-2 on the 130
#: sampled one-degree patches within 5 degrees of the galactic plane and the 52 more than
#: 75 degrees from it (util/sim_realism/sim_realism_sky_counts.py, seed 921).
_CATALOG_DENSITIES = [
    (0.0, 10.0, 15.56),
    (0.0, 12.0, 131.42),
    (0.0, 14.0, 877.20),
    (90.0, 10.0, 3.85),
    (90.0, 12.0, 20.85),
    (90.0, 14.0, 83.05),
]


@pytest.mark.parametrize(('latitude_deg', 'vmag', 'density'), _CATALOG_DENSITIES)
def test_the_count_law_matches_the_catalog_counts_within_a_factor_of_1_4(
    latitude_deg: float, vmag: float, density: float
) -> None:
    """The fitted law gives each catalog density within a factor of 1.4."""
    a, b = sky_counts_law(latitude_deg)
    assert abs(a + b * vmag - math.log10(density)) < math.log10(1.4)


def test_sky_counts_are_deterministic() -> None:
    """The same seed reproduces the same sky field bit-for-bit."""

    def render() -> np.ndarray:
        plane = np.zeros((128, 128), dtype=np.float64)
        render_sky_counts(
            plane,
            seed=9,
            a=-3.1,
            b=0.34,
            density_factor=2000.0,
            pixel_scale_arcsec=1.237,
            faint_cutoff_mag=15.0,
            zero_point=1.0e7,
            exposure_sec=1.0,
            diffuse_flux_per_px=0.0,
            grid=RenderGrid((128, 128)),
            psf_sigma=0.0,
        )
        return plane

    assert np.array_equal(render(), render())


def test_sky_field_reaches_both_edges_of_the_frame_alike() -> None:
    """The sky draw covers the frame the deposit sees, not a half-pixel shift of it.

    The deposit reads a pixel centric position, where a ``size``-wide frame
    spans ``[-0.5, size - 0.5]``.  Drawing over ``[0, size)`` instead leaves
    the outer half of the first row and column unable to hold a star center
    while half a pixel of field runs off the far edge, so the first row
    collects about half the flux the last one does.  Over the frame the
    deposit sees, the two edges agree.  A flat count law (``b`` zero) gives
    every drawn star the same flux, so the row and column sums count stars.
    """
    plane = np.zeros((32, 32), dtype=np.float64)
    render_sky_counts(
        plane,
        seed=11,
        a=2.0,
        b=0.0,
        density_factor=1400.0,
        pixel_scale_arcsec=60.0,
        faint_cutoff_mag=10.0,
        zero_point=1.0e4,
        exposure_sec=1.0,
        diffuse_flux_per_px=0.0,
        grid=RenderGrid((32, 32)),
        psf_sigma=0.0,
    )
    assert abs(float(plane[0].sum() / plane[-1].sum()) - 1.0) < 0.1
    assert abs(float(plane[:, 0].sum() / plane[:, -1].sum()) - 1.0) < 0.1


def test_faint_cutoff_deepens_with_a_brighter_zero_point() -> None:
    """A higher zero point (more sensitive camera) pushes the cutoff fainter."""
    dim = faint_sky_cutoff_mag(zero_point=1.0e6, exposure_sec=1.0, read_noise=12.0, psf_sigma=0.54)
    bright = faint_sky_cutoff_mag(
        zero_point=1.0e7, exposure_sec=1.0, read_noise=12.0, psf_sigma=0.54
    )
    # A 10x brighter zero point buys 2.5 magnitudes of depth.
    assert abs((bright - dim) - 2.5) < 1e-6


@pytest.mark.parametrize('psf_sigma', [0.05, 0.135, 0.28])
def test_faint_cutoff_counts_at_least_one_pixel_of_read_noise(psf_sigma: float) -> None:
    """A core narrower than a pixel still lands in one pixel, so its noise floor is one pixel's."""
    one_pixel_sigma = 1.0 / math.sqrt(2.0 * math.pi)
    kwargs: dict[str, float] = {'zero_point': 1.0e6, 'exposure_sec': 1.0, 'read_noise': 12.0}
    assert faint_sky_cutoff_mag(**kwargs, psf_sigma=psf_sigma) == pytest.approx(
        faint_sky_cutoff_mag(**kwargs, psf_sigma=one_pixel_sigma), abs=1e-12
    )


def _cutoff_from_formula(
    zero_point: float, exposure_sec: float, read_noise: float, psf_sigma: float
) -> float:
    """The magnitude whose total flux equals the read noise over a Gaussian PSF core.

    Parameters:
        zero_point: Flux a magnitude-0 star deposits per second.
        exposure_sec: The exposure in seconds.
        read_noise: The per-pixel read noise, in the zero point's units.
        psf_sigma: The core's Gaussian sigma in frame pixels.

    Returns:
        ``2.5 log10(zero_point * exposure_sec / (read_noise * sqrt(area)))``, where the
        core's area is ``2 pi psf_sigma**2`` pixels.
    """
    core_area_px = 2.0 * math.pi * psf_sigma**2
    return 2.5 * math.log10(zero_point * exposure_sec / (read_noise * math.sqrt(core_area_px)))


def test_the_sky_cutoff_without_a_psf_counts_a_one_pixel_core() -> None:
    """A scene without a PSF is unblurred, so its core is one pixel at any binning."""
    scene = {
        'random_seed': 1,
        'instrument': 'gossi',
        'exposure_sec': 2.0,
        'detector': {'binning': 2},
    }
    zero_point, domain = resolve_star_flux_zero_point('gossi')
    read_noise = _nominal_read_noise('gossi', domain, binning=2)
    expected = _cutoff_from_formula(zero_point, 2.0, read_noise, 1.0 / math.sqrt(2.0 * math.pi))
    assert sky_star_faint_cutoff_mag(
        typed_scene(scene), psf_sigma=settings_for(scene).psf_sigma
    ) == pytest.approx(expected, abs=1e-9)


def test_the_sky_cutoff_takes_the_wider_axis_of_the_scene_psf() -> None:
    """A PSF wider along u than along v sets the core from its u sigma."""
    scene = {
        'random_seed': 1,
        'instrument': 'coiss_nac',
        'exposure_sec': 1.0,
        'optics': {'psf': {'sigma_v': 1.0, 'sigma_u': 2.0}},
    }
    zero_point, domain = resolve_star_flux_zero_point('coiss_nac')
    read_noise = _nominal_read_noise('coiss_nac', domain, binning=1)
    expected = _cutoff_from_formula(zero_point, 1.0, read_noise, 2.0)
    assert sky_star_faint_cutoff_mag(
        typed_scene(scene), psf_sigma=settings_for(scene).psf_sigma
    ) == pytest.approx(expected, abs=1e-9)


def test_the_sky_cutoff_dims_the_zero_point_by_the_scene_filter() -> None:
    """Through a narrow filter, the zero point is the clear one times the filter's throughput.

    The H-alpha filter passes about 2% of the clear filter's star flux, which brings the
    cutoff over 4 magnitudes brighter.
    """
    scene = {
        'random_seed': 1,
        'instrument': 'coiss_nac',
        'exposure_sec': 1.0,
        'detector': {'filter': 'HAL+CL2'},
    }
    clear_zero_point, domain = resolve_star_flux_zero_point('coiss_nac')
    zero_point = clear_zero_point * filter_star_flux_scale('coiss_nac', 'HAL+CL2')
    read_noise = _nominal_read_noise('coiss_nac', domain, binning=1)
    expected = _cutoff_from_formula(zero_point, 1.0, read_noise, 1.0 / math.sqrt(2.0 * math.pi))
    assert sky_star_faint_cutoff_mag(
        typed_scene(scene), psf_sigma=settings_for(scene).psf_sigma
    ) == pytest.approx(expected, abs=1e-9)


def test_sky_diffuse_floor_adds_a_flat_pedestal() -> None:
    """The diffuse-sky floor deposits a flat per-pixel level."""
    plane = np.zeros((16, 16), dtype=np.float64)
    render_sky_counts(
        plane,
        seed=1,
        a=-3.1,
        b=0.34,
        density_factor=0.0,
        pixel_scale_arcsec=1.0,
        faint_cutoff_mag=10.0,
        zero_point=1.0e4,
        exposure_sec=1.0,
        diffuse_flux_per_px=7.0,
        grid=RenderGrid((16, 16)),
        psf_sigma=0.0,
    )
    assert np.allclose(plane, 7.0)


def test_render_caches_cleared_between_sky_renders() -> None:
    """clear_render_caches drops the sky cache so a re-render re-runs."""
    clear_render_caches()
    scene = _star_scene(
        'generic',
        optics={'psf': {'match_navigator': True}},
        sky_counts={'density_factor': 500.0},
    )
    first, _ = render_scene(scene)
    clear_render_caches()
    second, _ = render_scene(scene)
    assert np.array_equal(first, second)


def test_a_scene_bright_limit_past_the_faint_cutoff_leaves_the_sky_empty() -> None:
    """The scene's ``bright_limit_vmag`` reaches the render; a limit past the cutoff draws none."""
    clear_render_caches()
    sky = {'density_factor': 500.0}
    open_sky, _ = render_scene(_star_scene('generic', sky_counts=sky))
    limited, _ = render_scene(_star_scene('generic', sky_counts={**sky, 'bright_limit_vmag': 40.0}))
    bare, _ = render_scene(_star_scene('generic'))
    assert not np.array_equal(open_sky, bare)
    assert np.array_equal(limited, bare)


def test_the_sky_cutoff_without_a_psf_ignores_the_navigator_star_sigma() -> None:
    """What the navigator believes about the star width does not move the image."""
    scene = {'random_seed': 1, 'instrument': 'coiss_nac', 'exposure_sec': 10.0}
    believed = {**scene, 'instrument_config': {'star_psf_sigma': 4.0}}
    assert sky_star_faint_cutoff_mag(
        typed_scene(believed), psf_sigma=settings_for(believed).psf_sigma
    ) == sky_star_faint_cutoff_mag(typed_scene(scene), psf_sigma=settings_for(scene).psf_sigma)


def _no_psf_centroid_error(corner_v: float, corner_u: float) -> float:
    """How far a star without a PSF lands from its catalog position on a 4x render grid.

    The star is deposited on a render grid 4 times finer than a 16-pixel detector, the
    plane is averaged back to the detector grid, and the light-weighted centroid is
    compared with the catalog position read pixel centric.
    """
    factor = 4
    clear_star_caches()
    plane = np.zeros((16 * factor, 16 * factor), dtype=np.float64)
    render_stars(
        plane,
        [Star(v=corner_v, u=corner_u, vmag=8.0)],
        0.0,
        shift_u=0.0,
        zero_point=1.0e7,
        exposure_sec=1.0,
        psf_sigma=0.0,
        grid=RenderGrid((16, 16), factor),
    )
    image = plane.reshape(16, factor, 16, factor).mean(axis=(1, 3))
    rows, cols = np.indices(image.shape)
    total = float(image.sum())
    centroid_v = float((rows * image).sum()) / total
    centroid_u = float((cols * image).sum()) / total
    return max(abs(centroid_v - (corner_v - 0.5)), abs(centroid_u - (corner_u - 0.5)))


def test_no_psf_star_on_a_fine_grid_centroids_at_its_catalog_position() -> None:
    """A star without a PSF on a 4x grid lands where the scene puts it, at any sub-pixel offset.

    Without a PSF to blur the fine grid, a bilinear deposit there would put most of the
    star into the one detector pixel holding it and pull its centroid toward that
    pixel's center by up to about 0.4 px.
    """
    offsets = np.linspace(0.0, 1.0, 9, endpoint=False)
    worst = max(_no_psf_centroid_error(7.0 + dv, 8.0 + du) for dv in offsets for du in offsets)
    assert worst < 0.01


def _flat_sky_plane(factor: int) -> np.ndarray:
    """The sky stars of a 32-pixel frame without a PSF, averaged to the detector grid.

    A flat count law gives every star the same flux, so a pixel row's sum counts the
    stars that light it.
    """
    plane = np.zeros((32 * factor, 32 * factor), dtype=np.float64)
    render_sky_counts(
        plane,
        seed=11,
        a=2.0,
        b=0.0,
        density_factor=1400.0,
        pixel_scale_arcsec=60.0,
        faint_cutoff_mag=10.0,
        zero_point=1.0e4,
        exposure_sec=1.0,
        diffuse_flux_per_px=0.0,
        grid=RenderGrid((32, 32), factor),
        psf_sigma=0.0,
    )
    return np.asarray(plane.reshape(32, factor, 32, factor).mean(axis=(1, 3)))


def test_no_psf_sky_stars_on_a_fine_grid_match_the_detector_grid_render() -> None:
    """The sky stars of a 4x render without a PSF, averaged down, equal a 1x render's.

    Without a PSF a star is deposited on the detector grid, so it reaches the frame
    from up to a detector pixel past the edge, which is several render pixels on a 4x
    grid.  Keeping only the stars within one render pixel of the plane would drop the
    stars that light the frame's first and last rows and columns.
    """
    fine = _flat_sky_plane(4)
    coarse = _flat_sky_plane(1)
    assert np.allclose(fine, coarse, rtol=1e-9, atol=1e-12)


def _bmv(spectral_class: str) -> float:
    """The B-V that the star catalog gives a spectral class."""
    value = CatalogStar.bmv_from_sclass(spectral_class)
    assert value is not None
    return float(value)


def _deposited_flux(spectral_class: str, color_mag_per_bv: float) -> float:
    """The total flux a magnitude 8 star of one spectral class deposits at a coefficient."""
    clear_star_caches()
    _plane, _records, info = render_stars(
        np.zeros((32, 32)),
        [Star(v=16.0, u=16.0, vmag=8.0, spectral_class=spectral_class)],
        0.0,
        shift_u=0.0,
        zero_point=1.0e7,
        exposure_sec=1.0,
        psf_sigma=1.0,
        grid=RenderGrid((32, 32)),
        color_mag_per_bv=color_mag_per_bv,
    )
    return float(info[0]['total_flux'])


def test_two_stars_of_equal_magnitude_render_apart_by_the_coefficient_times_their_colors() -> None:
    """A red and a blue star of one V magnitude differ by 10**(0.4 k) times their B-V gap."""
    coefficient = 0.35
    gap = _bmv('K5') - _bmv('A0')
    ratio = _deposited_flux('K5', coefficient) / _deposited_flux('A0', coefficient)
    assert ratio == pytest.approx(10.0 ** (0.4 * coefficient * gap), rel=1e-12)


@pytest.mark.parametrize('coefficient', [-0.5, 0.3, 1.2])
def test_a_star_at_the_reference_color_is_unchanged_by_any_coefficient(
    coefficient: float,
) -> None:
    """A star whose B-V is 0.65 renders as it does at a coefficient of 0."""
    assert _bmv('G4') == pytest.approx(STAR_COLOR_REFERENCE_BV)
    assert _deposited_flux('G4', coefficient) == pytest.approx(
        _deposited_flux('G4', 0.0), rel=1e-12
    )


def test_the_deposited_plane_carries_the_color_adjusted_flux() -> None:
    """The plane's sum is the star's flux at its magnitude brightened by its color."""
    coefficient = 0.5
    clear_star_caches()
    plane = np.zeros((32, 32))
    render_stars(
        plane,
        [Star(v=16.0, u=16.0, vmag=8.0, spectral_class='M2')],
        0.0,
        shift_u=0.0,
        zero_point=1.0e7,
        exposure_sec=1.0,
        psf_sigma=1.0,
        grid=RenderGrid((32, 32)),
        color_mag_per_bv=coefficient,
    )
    color_mag = -coefficient * (_bmv('M2') - STAR_COLOR_REFERENCE_BV)
    expected = total_flux_for_vmag(8.0 + color_mag, zero_point=1.0e7, exposure_sec=1.0)
    assert float(plane.sum()) == pytest.approx(expected, rel=1e-9)


def test_a_companion_renders_with_the_color_of_its_primary() -> None:
    """The plane's sum is the primary's and the companion's fluxes, both color-adjusted."""
    coefficient = 0.5
    delta_mag = 1.5
    clear_star_caches()
    plane = np.zeros((32, 32))
    render_stars(
        plane,
        [
            Star(
                v=16.0,
                u=16.0,
                vmag=8.0,
                spectral_class='M2',
                companion=StarCompanion(sep_px=6.0, delta_mag=delta_mag, angle_deg=0.0),
            )
        ],
        0.0,
        shift_u=0.0,
        zero_point=1.0e7,
        exposure_sec=1.0,
        psf_sigma=1.0,
        grid=RenderGrid((32, 32)),
        color_mag_per_bv=coefficient,
    )
    color_mag = -coefficient * (_bmv('M2') - STAR_COLOR_REFERENCE_BV)
    primary = total_flux_for_vmag(8.0 + color_mag, zero_point=1.0e7, exposure_sec=1.0)
    companion = total_flux_for_vmag(8.0 + color_mag + delta_mag, zero_point=1.0e7, exposure_sec=1.0)
    assert float(plane.sum()) == pytest.approx(primary + companion, rel=1e-9)


def test_a_coefficient_of_zero_deposits_the_flux_of_the_magnitude_alone() -> None:
    """With the coefficient at 0, a star's flux is the zero point times its magnitude's."""
    assert _deposited_flux('M2', 0.0) == total_flux_for_vmag(
        8.0, zero_point=1.0e7, exposure_sec=1.0
    )


def test_a_scene_detector_key_sets_the_coefficient_of_its_stars() -> None:
    """A scene's ``detector.star_color_mag_per_bv`` reaches the star renderer."""
    flux = {}
    for coefficient in (0.0, 0.4):
        scene = _star_scene('coiss_nac', stars=[star_entry(32.5, 32.5, 6.2, spectral_class='M2')])
        scene['detector'] = {**scene['detector'], 'star_color_mag_per_bv': coefficient}
        clear_render_caches()
        flux[coefficient] = render_scene(scene, source='defaults')[1]['star_info'][0]['total_flux']
    gap = _bmv('M2') - STAR_COLOR_REFERENCE_BV
    assert flux[0.4] / flux[0.0] == pytest.approx(10.0 ** (0.4 * 0.4 * gap), rel=1e-9)
