"""Tests for ``spindoctor.nav_model.stars.detection``."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from scipy.special import erf

if TYPE_CHECKING:
    from psfmodel import PSF

from spindoctor.nav_model.stars.detection import (
    DAOPHOT_DEFAULT_DETECTION_SIGMA,
    DAOPHOT_DEFAULT_ROUNDNESS_BOUND,
    DAOPHOT_DEFAULT_SHARPNESS_MAX,
    DAOPHOT_DEFAULT_SHARPNESS_MIN,
    DetectedSource,
    _bleed_wake,
    _marginal_variance,
    _sharpness_roundness,
    apply_shape_cuts,
    centroid_fit_masked,
    centroid_gaussian_fit,
    detect_ccd_bloom_columns,
    detect_sources,
    masked_matched_filter_image,
    matched_filter_image,
    moment_follows_bleed,
)


class _FakePSF:
    """Gaussian-like PSF stand-in exposing ``sigma``."""

    def __init__(self, sigma: float = 1.2) -> None:
        self.sigma = sigma


def _gaussian_kernel(size: int, sigma: float) -> np.ndarray:
    """Render a 2-D Gaussian PSF of the given pixel size and sigma."""
    coords = np.arange(size) - (size - 1) / 2.0
    g1 = np.exp(-(coords**2) / (2.0 * sigma**2))
    return np.outer(g1, g1)


def test_constants_have_documented_values() -> None:
    """Default cuts come straight from the module-level constants."""
    assert pytest.approx(4.0) == DAOPHOT_DEFAULT_DETECTION_SIGMA
    assert pytest.approx(0.2) == DAOPHOT_DEFAULT_SHARPNESS_MIN
    assert pytest.approx(1.0) == DAOPHOT_DEFAULT_SHARPNESS_MAX
    assert pytest.approx(1.0) == DAOPHOT_DEFAULT_ROUNDNESS_BOUND


def test_matched_filter_image_rejects_zero_kernel() -> None:
    """A flat kernel has zero energy after mean subtraction; the helper raises."""
    image = np.zeros((10, 10), dtype=np.float64)
    kernel = np.ones((3, 3), dtype=np.float64)
    with pytest.raises(ValueError, match='zero energy'):
        matched_filter_image(image, kernel=kernel)


def test_matched_filter_image_returns_input_shape() -> None:
    """The matched-filter response shares the input shape."""
    image = np.zeros((20, 30), dtype=np.float64)
    kernel = _gaussian_kernel(5, 1.0)
    out = matched_filter_image(image, kernel=kernel)
    assert out.shape == image.shape


def test_matched_filter_image_rejects_non_2d_image() -> None:
    """A non-2-D image raises ``TypeError`` mentioning the rank."""
    image = np.zeros(10, dtype=np.float64)
    with pytest.raises(TypeError, match='requires a 2-D image'):
        matched_filter_image(image, kernel=_gaussian_kernel(3, 1.0))


def test_matched_filter_image_rejects_non_2d_kernel() -> None:
    """A non-2-D kernel raises ``TypeError`` mentioning the rank."""
    image = np.zeros((5, 5), dtype=np.float64)
    with pytest.raises(TypeError, match='kernel must be 2-D'):
        matched_filter_image(image, kernel=np.ones(3, dtype=np.float64))


def test_detect_ccd_bloom_columns_marks_full_column() -> None:
    """A 5-row saturation run marks the entire column True."""
    image = np.zeros((10, 5), dtype=np.float64)
    image[2:7, 2] = 5000.0
    mask = detect_ccd_bloom_columns(image, full_well_dn=4095.0, min_run=5)
    assert mask[:, 2].all()
    expected_other = np.zeros_like(mask, dtype=bool)
    expected_other[:, 2] = True
    assert (mask == expected_other).all()


def test_detect_ccd_bloom_columns_skips_short_run() -> None:
    """A 4-row saturation run is below ``min_run=5`` and produces no bloom mask."""
    image = np.zeros((10, 5), dtype=np.float64)
    image[2:6, 2] = 5000.0
    mask = detect_ccd_bloom_columns(image, full_well_dn=4095.0, min_run=5)
    assert not mask.any()


def test_detect_ccd_bloom_columns_rejects_min_run_below_2() -> None:
    """``min_run < 2`` raises ``ValueError`` naming the value."""
    image = np.zeros((5, 5), dtype=np.float64)
    with pytest.raises(ValueError, match='min_run must be >= 2'):
        detect_ccd_bloom_columns(image, full_well_dn=4095.0, min_run=1)


def test_centroid_gaussian_fit_returns_zero_offset_for_centered_blob() -> None:
    """A symmetric Gaussian centered on the box returns ``(0, 0)``."""
    box = _gaussian_kernel(5, 1.0)
    dv, du = centroid_gaussian_fit(box)
    assert dv == pytest.approx(0.0, abs=1e-9)
    assert du == pytest.approx(0.0, abs=1e-9)


def test_centroid_gaussian_fit_offset_centroid() -> None:
    """A blob shifted by 1 pixel right returns positive ``du``."""
    full = np.zeros((5, 5), dtype=np.float64)
    full[2, 3] = 100.0
    full[2, 2] = 30.0
    full[2, 4] = 30.0
    dv, du = centroid_gaussian_fit(full)
    assert dv == pytest.approx(0.0, abs=1e-9)
    assert du > 0.0


def test_centroid_gaussian_fit_rejects_non_square_box() -> None:
    """An even-sided or non-square box raises ``ValueError`` with shape."""
    box = np.zeros((4, 4), dtype=np.float64)
    with pytest.raises(ValueError, match='must be square odd'):
        centroid_gaussian_fit(box)


def test_apply_shape_cuts_keeps_clean_detection() -> None:
    """A typical PSF detection (sharp ~0.5, round ~0) passes the default cuts."""
    assert apply_shape_cuts(0.5, 0.0)


def test_apply_shape_cuts_rejects_hot_pixel() -> None:
    """A single-pixel spike (sharpness above max) is rejected."""
    assert not apply_shape_cuts(1.5, 0.0)


def test_apply_shape_cuts_rejects_extended_source() -> None:
    """A wide blob (sharpness below min) is rejected."""
    assert not apply_shape_cuts(0.05, 0.0)


def test_apply_shape_cuts_rejects_high_roundness() -> None:
    """A bloom-shaped detection (|roundness| > 1) is rejected."""
    assert not apply_shape_cuts(0.5, 1.5)


def test_detect_sources_finds_planted_star() -> None:
    """A single Gaussian planted in noise is recovered with sub-pixel centroid.

    The kernel is symmetric about its own middle sample, so planting it into
    rows 20 to 26 and columns 30 to 36 puts its center on the center of pixel
    ``(23, 33)``, which is the pixel centric position the centroid has to come
    back with.  The seeded noise realization moves it by about a thousandth of
    a pixel, and the bound is ten times that, two orders of magnitude below
    the half pixel that separates the two coordinate systems.
    """
    rng = np.random.default_rng(0)
    image = rng.normal(scale=0.5, size=(50, 50)).astype(np.float64)
    star = _gaussian_kernel(7, 1.2) * 200.0
    image[20:27, 30:37] += star
    psf = _FakePSF(sigma=1.2)
    smear = _gaussian_kernel(7, 1.2)
    sources = detect_sources(
        image,
        psf=psf,  # type: ignore[arg-type]
        image_noise_sigma=0.5,
        full_well_dn=10_000.0,
        smear_kernel=smear,
        bloom_mask=None,
        detection_sigma=4.0,
    )
    assert len(sources) >= 1
    best = max(sources, key=lambda s: s.peak_dn)
    assert best.v == pytest.approx(23.0, abs=0.01)
    assert best.u == pytest.approx(33.0, abs=0.01)
    assert isinstance(best, DetectedSource)
    assert best.saturated is False


def test_detect_sources_skips_bloom_columns() -> None:
    """Detections falling inside the bloom mask are suppressed."""
    image = np.zeros((30, 30), dtype=np.float64)
    star = _gaussian_kernel(5, 1.0) * 200.0
    image[10:15, 10:15] += star
    psf = _FakePSF(sigma=1.0)
    smear = _gaussian_kernel(5, 1.0)
    bloom = np.zeros_like(image, dtype=bool)
    bloom[:, 10:15] = True
    sources = detect_sources(
        image,
        psf=psf,  # type: ignore[arg-type]
        image_noise_sigma=0.5,
        full_well_dn=10_000.0,
        smear_kernel=smear,
        bloom_mask=bloom,
        detection_sigma=4.0,
    )
    assert sources == []


def test_centroid_gaussian_fit_returns_zero_when_box_is_below_background() -> None:
    """A box where every pixel is at the median returns ``(0, 0)``."""
    box = np.full((5, 5), 100.0, dtype=np.float64)
    assert centroid_gaussian_fit(box) == (0.0, 0.0)


def test_psf_sigma_falls_back_to_fwhm_when_no_sigma_attribute() -> None:
    """``detect_sources`` uses ``psf.fwhm()`` when ``psf.sigma`` is absent."""

    class _FwhmOnlyPSF:
        def fwhm(self) -> float:
            return 2.3548200450309493  # sigma == 1.0

    image = np.zeros((30, 30), dtype=np.float64)
    smear = _gaussian_kernel(5, 1.0)
    sources = detect_sources(
        image,
        psf=cast('PSF', _FwhmOnlyPSF()),
        image_noise_sigma=0.5,
        full_well_dn=10_000.0,
        smear_kernel=smear,
    )
    assert sources == []


def test_detect_sources_finds_saturated_star() -> None:
    """A bright planted star drives ``saturated=True`` on the detection."""
    rng = np.random.default_rng(0)
    image = rng.normal(scale=0.5, size=(50, 50)).astype(np.float64)
    star = _gaussian_kernel(7, 1.2) * 50_000.0
    image[20:27, 30:37] += star
    sources = detect_sources(
        image,
        psf=cast('PSF', _FakePSF(sigma=1.2)),
        image_noise_sigma=0.5,
        full_well_dn=10_000.0,
        smear_kernel=_gaussian_kernel(7, 1.2),
    )
    assert any(s.saturated for s in sources)


def test_sharpness_roundness_returns_zero_for_dark_center() -> None:
    """A dark-center box returns ``(0, 0)`` directly via the ``center <= 0`` early-out."""
    box = np.full((5, 5), -1.0, dtype=np.float64)
    sharp, round_ = _sharpness_roundness(box)
    assert sharp == 0.0
    assert round_ == 0.0


def test_sharpness_roundness_returns_zero_round_when_marginals_are_flat() -> None:
    """Symmetric marginals collapse the variance to zero; roundness is 0."""
    # Uniform fill; col_var == row_var == 0 -> roundness = 0 by short-circuit.
    box = np.full((5, 5), 100.0, dtype=np.float64)
    box[2, 2] = 200.0  # bump the center so ``center > 0``
    sharp, round_ = _sharpness_roundness(box)
    assert round_ == 0.0
    assert sharp > 0.0


def test_sharpness_roundness_rejects_non_square_box() -> None:
    """A non-square box raises ``ValueError`` mentioning the shape."""
    box = np.zeros((4, 4), dtype=np.float64)
    with pytest.raises(ValueError, match='must be square odd'):
        _sharpness_roundness(box)


def test_marginal_variance_returns_zero_for_uniform_profile() -> None:
    """A uniform profile has zero unmasked weight; the helper returns 0."""
    assert _marginal_variance(np.full(5, 100.0)) == 0.0


def _clipped_star(
    center_vu: tuple[float, float], *, sigma_vu: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Return a 7x7 box holding a saturated star, integrated over each pixel, and its clip.

    The star carries 3e5 DN over a 20 DN background and is clipped at 3,687 DN, so its
    core is a flat top of several pixels.
    """
    edges = np.arange(8, dtype=np.float64) - 0.5
    share_v = np.diff(erf((edges - center_vu[0]) / (np.sqrt(2.0) * sigma_vu[0]))) / 2.0
    share_u = np.diff(erf((edges - center_vu[1]) / (np.sqrt(2.0) * sigma_vu[1]))) / 2.0
    box = np.minimum(3.0e5 * share_v[:, None] * share_u[None, :] + 20.0, 3687.0)
    return box, box >= 3687.0


def test_centroid_fit_masked_centers_a_clipped_star() -> None:
    """The fit centers a star whose core is clipped flat."""
    box, clipped = _clipped_star((3.31, 3.13), sigma_vu=(0.54, 0.54))
    center = centroid_fit_masked(box, clipped, psf_sigma_px=0.54, ignored=None, max_core_px=7)
    assert center is not None
    assert np.hypot(center[0] - 3.31, center[1] - 3.13) < 0.002


def test_centroid_fit_masked_leaves_a_below_floor_width_to_the_caller() -> None:
    """A nominal width under the fit's width floor cannot start the fit, so no center."""
    box, clipped = _clipped_star((3.31, 3.13), sigma_vu=(0.54, 0.54))
    assert centroid_fit_masked(box, clipped, psf_sigma_px=0.04, ignored=None, max_core_px=7) is None


def test_centroid_fit_masked_centers_a_star_wider_along_one_axis() -> None:
    """A star smeared along one axis is centered, the fit finding its widths."""
    box, clipped = _clipped_star((3.31, 3.13), sigma_vu=(0.54, 1.1))
    center = centroid_fit_masked(box, clipped, psf_sigma_px=0.54, ignored=None, max_core_px=7)
    assert center is not None
    assert np.hypot(center[0] - 3.31, center[1] - 3.13) < 0.002


def test_centroid_fit_masked_leaves_out_ignored_pixels() -> None:
    """An ignored pixel is left out of the fit, whatever value it holds."""
    box, clipped = _clipped_star((3.31, 3.13), sigma_vu=(0.54, 0.54))
    box[1, 5] = 10_000.0
    ignored = np.zeros(box.shape, dtype=bool)
    ignored[1, 5] = True
    center = centroid_fit_masked(box, clipped, psf_sigma_px=0.54, ignored=ignored, max_core_px=7)
    assert center is not None
    assert np.hypot(center[0] - 3.31, center[1] - 3.13) < 0.002


def test_centroid_fit_masked_centers_an_unclipped_star_with_a_lost_core_row() -> None:
    """With no clipped pixels, a lost row through the core does not pull the center."""
    edges = np.arange(8, dtype=np.float64) - 0.5
    share_v = np.diff(erf((edges - 3.31) / (np.sqrt(2.0) * 0.54))) / 2.0
    share_u = np.diff(erf((edges - 3.13) / (np.sqrt(2.0) * 0.54))) / 2.0
    box = 3.0e3 * share_v[:, None] * share_u[None, :] + 20.0
    ignored = np.zeros(box.shape, dtype=bool)
    ignored[3, :] = True
    box[3, :] = 0.0
    center = centroid_fit_masked(box, None, psf_sigma_px=0.54, ignored=ignored, max_core_px=7)
    assert center is not None
    assert np.hypot(center[0] - 3.31, center[1] - 3.13) < 0.01


def _star_read_in(read: tuple[slice, slice]) -> tuple[np.ndarray, np.ndarray]:
    """Return an unclipped 9 x 9 star box and the ignored mask leaving only ``read`` read."""
    edges = np.arange(10, dtype=np.float64) - 0.5
    share_v = np.diff(erf((edges - 4.4) / (np.sqrt(2.0) * 0.9))) / 2.0
    share_u = np.diff(erf((edges - 4.3) / (np.sqrt(2.0) * 0.9))) / 2.0
    box = 3.0e3 * share_v[:, None] * share_u[None, :] + 20.0
    ignored = np.ones(box.shape, dtype=bool)
    ignored[read] = False
    return box, ignored


def test_centroid_fit_masked_refuses_pixels_from_a_single_row() -> None:
    """Nine pixels read from one row leave the vertical center unconstrained."""
    box, ignored = _star_read_in((slice(4, 5), slice(0, 9)))
    assert centroid_fit_masked(box, None, psf_sigma_px=0.9, ignored=ignored, max_core_px=7) is None


def test_centroid_fit_masked_refuses_pixels_from_a_single_column() -> None:
    """Nine pixels read from one column leave the horizontal center unconstrained."""
    box, ignored = _star_read_in((slice(0, 9), slice(4, 5)))
    assert centroid_fit_masked(box, None, psf_sigma_px=0.9, ignored=ignored, max_core_px=7) is None


def test_centroid_fit_masked_refuses_pixels_from_two_rows() -> None:
    """Two rows read leave the vertical center, width, and flux unable to be told apart."""
    box, ignored = _star_read_in((slice(3, 5), slice(0, 9)))
    assert centroid_fit_masked(box, None, psf_sigma_px=1.2, ignored=ignored, max_core_px=7) is None


def test_centroid_fit_masked_refuses_pixels_from_two_columns() -> None:
    """Two columns read leave the horizontal center, width, and flux unable to be told apart."""
    box, ignored = _star_read_in((slice(0, 9), slice(3, 5)))
    assert centroid_fit_masked(box, None, psf_sigma_px=1.2, ignored=ignored, max_core_px=7) is None


def test_centroid_fit_masked_needs_more_unclipped_pixels_than_parameters() -> None:
    """Six unclipped pixels, one per fitted parameter, in three rows and columns, have no center."""
    box = np.full((3, 3), 100.0)
    clipped = np.eye(3, dtype=bool)
    box[clipped] = 3687.0
    assert centroid_fit_masked(box, clipped, psf_sigma_px=0.54, ignored=None, max_core_px=7) is None


def test_centroid_fit_masked_leaves_a_bleed_to_the_caller() -> None:
    """A clipped run as long as ``max_core_px`` is a bleed, which the fit does not center."""
    box, clipped = _clipped_star((3.31, 3.13), sigma_vu=(0.54, 0.54))
    box[:, 3] = 3687.0
    clipped[:, 3] = True
    assert centroid_fit_masked(box, clipped, psf_sigma_px=0.54, ignored=None, max_core_px=7) is None


def _masked_response(
    image: np.ndarray, unread: np.ndarray, *, min_energy_fraction: float = 0.75
) -> np.ndarray:
    """Return the masked matched-filter response against a sigma-1.2, 7 px kernel."""
    return masked_matched_filter_image(
        image,
        unread,
        kernel=_gaussian_kernel(7, 1.2),
        min_energy_fraction=min_energy_fraction,
    )


def _planted_star_image() -> np.ndarray:
    """Return a 40 px image holding a sigma-1.2 star of peak 100 DN at (20, 20) on 10 DN sky."""
    v, u = np.mgrid[0:40, 0:40]
    star: np.ndarray = 10.0 + 100.0 * np.exp(-((v - 20.0) ** 2 + (u - 20.0) ** 2) / (2.0 * 1.2**2))
    return star


def test_masked_matched_filter_equals_the_unmasked_one_where_all_is_read() -> None:
    """With nothing unread, away from the edge, the response is the unmasked one."""
    image = _planted_star_image()
    masked = _masked_response(image, np.zeros(image.shape, dtype=bool))
    unmasked = matched_filter_image(image, kernel=_gaussian_kernel(7, 1.2))
    assert masked[5:-5, 5:-5] == pytest.approx(unmasked[5:-5, 5:-5], abs=1e-9)


def test_masked_matched_filter_accepts_a_full_footprint_at_an_energy_fraction_of_one() -> None:
    """A kernel read in full passes a fraction of 1.0 despite roundoff in the energies.

    The unit-sum 9 px kernel of sigma 1.0 sums its read energy a hair below its whole
    energy.
    """
    image = _planted_star_image()
    v, u = np.mgrid[-4:5, -4:5]
    kernel = np.exp(-(v**2 + u**2) / 2.0)
    masked = masked_matched_filter_image(
        image,
        np.zeros(image.shape, dtype=bool),
        kernel=kernel / kernel.sum(),
        min_energy_fraction=1.0,
    )
    assert np.isfinite(masked[4:-4, 4:-4]).all()


def test_masked_matched_filter_is_invalid_where_the_core_is_unread() -> None:
    """A pixel whose core holds an unread pixel has no response."""
    image = _planted_star_image()
    unread = np.zeros(image.shape, dtype=bool)
    unread[21, 20] = True
    response = _masked_response(image, unread)
    assert response[20, 20] == -np.inf


def test_masked_matched_filter_is_invalid_where_too_little_energy_is_read() -> None:
    """A pixel with its core read but under the energy fraction read has no response."""
    image = _planted_star_image()
    unread = np.zeros(image.shape, dtype=bool)
    unread[:, 23:] = True
    response = _masked_response(image, unread, min_energy_fraction=0.99)
    assert response[20, 20] == -np.inf


def test_masked_matched_filter_is_valid_with_the_rim_of_the_kernel_unread() -> None:
    """A pixel with its core read and most of its energy read has the star's amplitude.

    The star is 100 times the kernel above a constant background, and the response is a
    least-squares amplitude over the read pixels alone, so it is 100 however many of the
    kernel's pixels are read; the tolerance is only floating-point roundoff.
    """
    image = _planted_star_image()
    unread = np.zeros(image.shape, dtype=bool)
    unread[:, 23:] = True
    response = _masked_response(image, unread)
    assert response[20, 20] == pytest.approx(100.0, abs=1.0e-6)


def test_masked_matched_filter_ignores_the_beyond_of_the_array() -> None:
    """The part of the kernel beyond the array is unread, so a corner pixel has no response."""
    image = _planted_star_image()
    response = _masked_response(image, np.zeros(image.shape, dtype=bool))
    assert response[0, 0] == -np.inf


def test_masked_matched_filter_reads_no_unread_value() -> None:
    """Changing only the unread pixels leaves the response bit for bit the same."""
    image = _planted_star_image()
    unread = np.zeros(image.shape, dtype=bool)
    unread[18:23, 25:28] = True
    unread[:, 5] = True
    rng = np.random.default_rng(1)
    garbage = np.where(unread, rng.normal(0.0, 1.0e6, image.shape), image)
    first = _masked_response(np.where(unread, 1.0e12, image), unread)
    second = _masked_response(np.where(unread, -1.0e12, garbage), unread)
    assert np.array_equal(first, second)


def test_masked_matched_filter_rejects_a_mask_of_another_shape() -> None:
    """A mask that does not match the image is refused."""
    image = _planted_star_image()
    with pytest.raises(ValueError, match='unread shape'):
        _masked_response(image, np.zeros((3, 3), dtype=bool))


def test_centroid_fit_masked_refuses_a_center_pinned_at_the_box_bound() -> None:
    """A star centered outside the rows read is held at the box edge, which is not a center.

    A sigma 2 px star at row 45 with only rows 50 onward read: a 7 px box whose first
    row is 47 sees the star's wing, and the fit's best center is above the box.
    """
    v, u = np.mgrid[0:80, 0:80]
    image = 1000.0 * np.exp(-((v - 45.0) ** 2 + (u - 30.0) ** 2) / (2.0 * 2.0**2)) + 10.0
    box = image[47:54, 27:34]
    ignored = np.zeros(box.shape, dtype=bool)
    ignored[:3] = True
    assert centroid_fit_masked(box, None, psf_sigma_px=2.0, ignored=ignored, max_core_px=7) is None


def _bleeding_star(*, mirrored: bool, last: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Return an 11x7 box holding a clipped star at (3.3, 3.2) and a column bleed, and its clip.

    The bleed is a one-pixel clipped column running five rows below the core, with the
    unclipped skirt of 60 DN beside it; ``mirrored`` also runs it above the core, so the
    bleed is symmetric about the core and the star's center is the middle of the run.
    ``last`` is the bleed's last row.
    """
    rows = np.arange(12, dtype=np.float64) - 0.5
    cols = np.arange(8, dtype=np.float64) - 0.5
    center_v = 5.3 if mirrored else 3.3
    share_v = np.diff(erf((rows - center_v) / (np.sqrt(2.0) * 0.5))) / 2.0
    share_u = np.diff(erf((cols - 3.2) / (np.sqrt(2.0) * 0.5))) / 2.0
    box = 3.0e5 * share_v[:, None] * share_u[None, :] + 20.0
    first = 1 if mirrored else 5
    box[first : last + 1, 3] = 3687.0
    for skirt in (2, 4):
        box[first : last + 1, skirt] = np.maximum(box[first : last + 1, skirt], 800.0)
    box = np.minimum(box, 3687.0)
    return box, box >= 3687.0


def test_centroid_fit_masked_centers_a_star_with_a_one_sided_bleed() -> None:
    """The clipped column past the core is the bleed's wake, and it does not pull the center."""
    box, clipped = _bleeding_star(mirrored=False)
    center = centroid_fit_masked(box, clipped, psf_sigma_px=0.5, ignored=None, max_core_px=12)
    assert center is not None
    assert abs(center[0] - 3.3) < 0.15
    assert abs(center[1] - 3.2) < 0.15


def test_bleed_wake_is_the_narrow_run_past_the_core_and_its_skirt_row() -> None:
    """The wake is the rows of the narrow run on one side of the widest rows, and one more."""
    _box, clipped = _bleeding_star(mirrored=False)
    wake = _bleed_wake(clipped)
    assert wake is not None
    assert np.flatnonzero(wake.any(axis=1)).tolist() == [5, 6, 7, 8, 9, 10]


def test_bleed_wake_takes_the_unclipped_skirt_row_after_the_run() -> None:
    """A run that ends inside the box has the unclipped row after it in its wake."""
    _box, clipped = _bleeding_star(mirrored=False, last=9)
    wake = _bleed_wake(clipped)
    assert wake is not None
    assert not clipped[10].any()
    assert np.flatnonzero(wake.any(axis=1)).tolist() == [5, 6, 7, 8, 9, 10]


def test_bleed_wake_is_none_for_a_symmetric_bleed() -> None:
    """A bleed on both sides of the core has its center in the middle; nothing is left out."""
    _box, clipped = _bleeding_star(mirrored=True)
    assert _bleed_wake(clipped) is None


def test_bleed_wake_is_none_for_a_round_clipped_core() -> None:
    """A compact clipped core is not a bleed."""
    _box, clipped = _clipped_star((3.31, 3.13), sigma_vu=(0.54, 0.54))
    assert _bleed_wake(clipped) is None


def test_moment_follows_a_one_sided_bleed() -> None:
    """A bleed down one side of the core pulls its moment along it."""
    _box, clipped = _bleeding_star(mirrored=False)
    assert moment_follows_bleed(clipped, 5) is True


def test_moment_does_not_follow_a_two_sided_bleed() -> None:
    """A bleed the same length on both sides of the core has its moment at the star."""
    _box, clipped = _bleeding_star(mirrored=True)
    assert moment_follows_bleed(clipped, 5) is False


def test_moment_follows_a_bleed_longer_on_one_side() -> None:
    """A bleed two rows past the core on one side and six on the other pulls its moment."""
    clipped = np.zeros((13, 7), dtype=bool)
    clipped[2:13, 3] = True
    clipped[4:7, 2:5] = True
    assert moment_follows_bleed(clipped, 7) is True


@pytest.mark.parametrize('width', [1, 2])
def test_moment_follows_a_clipped_run_with_no_wider_core(width: int) -> None:
    """A clipped column of one width all along has no core to tell from the run."""
    clipped = np.zeros((13, 7), dtype=bool)
    clipped[:, 3 : 3 + width] = True
    assert moment_follows_bleed(clipped, 7) is True
