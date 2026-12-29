"""Tests of the disc-profile measurement the realism match's law study makes."""

from __future__ import annotations

import math

import numpy as np
import pytest
from util.sim_realism import disc_profile
from util.sim_realism.disc_profile import (
    MAX_FIT_RESIDUAL,
    MAX_LIMB_MARGIN_PX,
    MIN_FIT_PIXELS,
    MIN_FRAME_PIXELS,
    DiscPixels,
    FrameFit,
    LimbShift,
    equator_profile,
    fit_frame,
    fit_lunar_lambert,
    fit_minnaert,
    fit_minnaert_paired,
    frame_limit_reason,
    limb_shift,
    locate_disc_pixels,
    photometric_coordinates,
    profile_residual,
    select_disc_pixels,
)

from spindoctor.sim.render.bodies.photometry import incidence_cosines, shade_surface

_PHASE_DEG = 40.0


def _sphere(
    size: int = 161, radius: float = 70.0, phase_deg: float = _PHASE_DEG
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A sphere lit from the right: which pixels it covers and the two cosines there."""
    rows, cols = np.indices((size, size), dtype=np.float64)
    center = size / 2.0
    normal_v = (rows + 0.5 - center) / radius
    normal_u = (cols + 0.5 - center) / radius
    squared = 1.0 - normal_v**2 - normal_u**2
    on_body = squared > 0.0
    normal_z = np.sqrt(np.clip(squared, 0.0, None))
    mu0 = incidence_cosines(
        normal_v,
        normal_u,
        normal_z,
        illumination_angle=math.pi / 2,
        phase_angle=math.radians(phase_deg),
    )
    return on_body, np.where(on_body, mu0, -1.0), np.where(on_body, normal_z, -1.0)


def _disc(law: str, **kwargs: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The counted pixels of a sphere shaded with one law: brightness and both cosines."""
    on_body, mu0, mu = _sphere()
    keep = select_disc_pixels(on_body, mu0, mu, usable=np.ones(on_body.shape, dtype=bool))
    intensity = 0.4 * shade_surface(
        mu0[keep], mu[keep], law=law, phase_angle=math.radians(_PHASE_DEG), **kwargs
    )
    return intensity, mu0[keep], mu[keep]


def test_a_minnaert_disc_gives_its_exponent() -> None:
    """A disc shaded with Minnaert's law at k = 0.7 fits k = 0.7."""
    intensity, mu0, mu = _disc('minnaert', minnaert_k=0.7)
    fit = fit_minnaert(intensity, mu0, mu)
    assert fit is not None
    assert fit.k == pytest.approx(0.7, abs=1e-6)


def test_the_exponent_does_not_depend_on_the_brightness_scale() -> None:
    """Scaling a disc's brightness leaves its exponent and scales its B0."""
    intensity, mu0, mu = _disc('minnaert', minnaert_k=0.7)
    fit = fit_minnaert(3.0 * intensity, mu0, mu)
    assert fit is not None
    assert fit.b0 == pytest.approx(1.2, rel=1e-6)


def test_bright_markings_do_not_move_the_exponent() -> None:
    """A bright patch where the Sun is high, a quarter of those pixels, is rejected."""
    intensity, mu0, mu = _disc('minnaert', minnaert_k=0.7)
    marked = intensity.copy()
    high = np.flatnonzero(mu0 * mu > 0.6)
    marked[high[::4]] *= 3.0
    fit = fit_minnaert(marked, mu0, mu)
    assert fit is not None
    assert fit.k == pytest.approx(0.7, abs=1e-3)


def test_a_lambert_disc_fits_the_exponent_one() -> None:
    """Lambert's law is Minnaert's at k = 1."""
    intensity, mu0, mu = _disc('lambert')
    fit = fit_minnaert(intensity, mu0, mu)
    assert fit is not None
    assert fit.k == pytest.approx(1.0, abs=1e-6)


def test_a_lunar_lambert_disc_gives_its_blend() -> None:
    """A disc at 40 deg phase shaded with McEwen's law fits McEwen's blend there."""
    intensity, mu0, mu = _disc('lunar_lambert')
    fit = fit_lunar_lambert(intensity, mu0, mu)
    alpha = _PHASE_DEG
    mcewen = 1.0 - 0.019 * alpha + 2.42e-4 * alpha**2 - 1.46e-6 * alpha**3
    assert fit is not None
    assert fit.blend == pytest.approx(mcewen, abs=1e-6)


@pytest.mark.parametrize('n', [1, MIN_FIT_PIXELS - 1])
def test_too_few_pixels_give_no_fit(n: int) -> None:
    """With one pixel, or one fewer than the minimum, the Minnaert fit returns None."""
    intensity, mu0, mu = _disc('lambert')
    assert fit_minnaert(intensity[:n], mu0[:n], mu[:n]) is None


@pytest.mark.parametrize('n', [1, MIN_FIT_PIXELS - 1])
def test_too_few_pixels_give_no_blend(n: int) -> None:
    """With one pixel, or one fewer than the minimum, the lunar-Lambert fit returns None."""
    intensity, mu0, mu = _disc('lambert')
    assert fit_lunar_lambert(intensity[:n], mu0[:n], mu[:n]) is None


def test_no_pixels_give_no_fit() -> None:
    """An empty disc returns None before any median of its residuals is taken."""
    empty = np.zeros(0)
    assert fit_minnaert(empty, empty, empty) is None


def test_a_rejection_that_leaves_too_few_pixels_gives_no_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A rejection so tight that no pixel survives it gives None.

    An even number of pixels puts the median between two residuals, so none lies on it.
    """
    monkeypatch.setattr(disc_profile, '_CLIP_SIGMAS', 1e-12)
    intensity, mu0, mu = (a[: a.size // 2 * 2] for a in _disc('lambert'))
    noisy = intensity * np.exp(0.01 * np.random.default_rng(2).normal(size=intensity.size))
    assert fit_minnaert(noisy, mu0, mu) is None


def test_a_marking_the_real_fit_drops_is_left_out_of_a_twins_fit() -> None:
    """A twin is fitted over the pixels the real disc's fit keeps.

    The real disc is Lambert and five times too bright where ``mu0 * mu`` exceeds 0.8,
    and its fit drops those pixels.  The twin carries 3% noise and is 5% too bright
    there, too little for a fit of its own to drop, so only a fit that leaves them out
    gives the twin the Lambert exponent 1.
    """
    intensity, mu0, mu = _disc('lambert')
    marked = np.where(mu0 * mu > 0.8, 1.0, 0.0)
    noise = np.exp(0.03 * np.random.default_rng(4).normal(size=intensity.size))
    real = intensity * (1.0 + 4.0 * marked)
    twin = intensity * noise * (1.0 + 0.05 * marked)
    _, twins = fit_minnaert_paired((real, mu0, mu), [(twin, mu0, mu)])
    assert twins[0] is not None
    assert twins[0].k == pytest.approx(1.0, abs=0.002)


def test_a_twin_keeps_the_pixels_its_own_law_curves_away_on() -> None:
    """A Lommel-Seeliger twin of a Lambert disc is fitted over all the Lambert pixels.

    A fit of its own would drop the pixels where its law curves farthest from
    Minnaert's line; over all of them it fits the plain least-squares slope.
    """
    real, mu0, mu = _disc('lambert')
    twin = _disc('lommel_seeliger')[0]
    x = np.log(mu0 * mu)
    slope = np.polyfit(x, np.log(twin * mu), 1)[0]
    _, twins = fit_minnaert_paired((real, mu0, mu), [(twin, mu0, mu)])
    assert twins[0] is not None
    assert twins[0].k == pytest.approx(slope, abs=1e-9)


def test_a_real_disc_without_a_fit_leaves_its_twins_without_one() -> None:
    """A real disc of 99 pixels gives no fit, so its twin gives none either."""
    intensity, mu0, mu = (a[:99] for a in _disc('lambert'))
    _, twins = fit_minnaert_paired((intensity, mu0, mu), [(intensity, mu0, mu)])
    assert twins == [None]


def test_discs_of_different_sizes_are_refused() -> None:
    """A twin with one pixel fewer than the real disc cannot be fitted with it."""
    intensity, mu0, mu = _disc('lambert')
    with pytest.raises(ValueError, match=r'different numbers of pixels'):
        fit_minnaert_paired((intensity, mu0, mu), [(intensity[1:], mu0[1:], mu[1:])])


def test_pixels_that_cannot_fix_the_exponent_give_no_fit() -> None:
    """Two hundred head-on pixels leave the exponent's column zero, so no fit."""
    ones = np.ones(200)
    assert fit_minnaert(0.5 * ones, ones, ones) is None


def test_pixels_that_cannot_fix_the_blend_give_no_fit() -> None:
    """Two hundred head-on pixels leave the blend's column zero, so no fit."""
    ones = np.ones(200)
    assert fit_lunar_lambert(0.5 * ones, ones, ones) is None


def test_a_zero_blend_keeps_its_uncertainty(monkeypatch: pytest.MonkeyPatch) -> None:
    """A blend fitted as exactly 0 has the standard error its term's variance gives."""
    covariance = np.array([[0.01, 0.0], [0.0, 0.04]])
    monkeypatch.setattr(
        disc_profile,
        '_robust_line',
        lambda design, target: (np.array([2.0, 0.0]), covariance, np.ones(200, dtype=bool)),
    )
    ones = np.ones(200)
    fit = fit_lunar_lambert(ones, ones, ones)
    assert fit is not None
    assert fit.blend_sigma == pytest.approx(0.1)


def test_a_narrow_spread_keeps_the_slopes_uncertainty() -> None:
    """A design spread over 1e-9 gives the slope the variance a straight line's has.

    Its normal matrix's condition number, about 1e19, is past the cutoff below which a
    pseudo-inverse zeroes a direction, though the solve itself still fixes the slope.
    """
    rng = np.random.default_rng(5)
    x = 1.0 + 1e-9 * rng.uniform(-1.0, 1.0, 1000)
    target = 2.0 + 3.0 * x + rng.normal(0.0, 0.01, 1000)
    result = disc_profile._robust_line(np.column_stack([np.ones_like(x), x]), target)
    assert result is not None
    coef, covariance, keep = result
    residual = target[keep] - coef[0] - coef[1] * x[keep]
    variance = float(np.sum(residual**2)) / (int(keep.sum()) - 2)
    expected = variance / float(np.sum((x[keep] - np.mean(x[keep])) ** 2))
    assert covariance[1, 1] == pytest.approx(expected, rel=1e-3)


def test_pixels_near_the_edge_of_the_lit_region_are_left_out() -> None:
    """A lit pixel nearer the limb than the clearance does not count."""
    on_body, mu0, mu = _sphere()
    keep = select_disc_pixels(on_body, mu0, mu, usable=np.ones(on_body.shape, dtype=bool))
    row = 80
    lit_cols = np.flatnonzero(on_body[row] & (mu0[row] > 0.0))
    assert not keep[row, lit_cols.max()]


def test_pixels_deep_in_the_disc_count() -> None:
    """A lit pixel far from every edge counts."""
    on_body, mu0, mu = _sphere()
    keep = select_disc_pixels(on_body, mu0, mu, usable=np.ones(on_body.shape, dtype=bool))
    assert keep[80, 95]


def test_unusable_pixels_are_left_out() -> None:
    """A pixel the caller marks unusable does not count."""
    on_body, mu0, mu = _sphere()
    usable = np.ones(on_body.shape, dtype=bool)
    usable[80, 95] = False
    keep = select_disc_pixels(on_body, mu0, mu, usable=usable)
    assert not keep[80, 95]


def test_the_sub_solar_point_lies_at_the_phase_longitude() -> None:
    """Where the Sun is overhead the luminance longitude equals the phase angle."""
    alpha = math.radians(50.0)
    longitude, _latitude = photometric_coordinates(
        np.array([1.0]), np.array([math.cos(alpha)]), alpha
    )
    assert longitude[0] == pytest.approx(50.0)


def test_the_sub_solar_point_lies_on_the_equator() -> None:
    """The sub-solar point has latitude 0."""
    alpha = math.radians(50.0)
    _longitude, latitude = photometric_coordinates(
        np.array([1.0]), np.array([math.cos(alpha)]), alpha
    )
    assert latitude[0] == pytest.approx(0.0, abs=1e-6)


def test_the_profile_bins_by_longitude_away_from_zero_phase() -> None:
    """Above the low-phase limit the profile has the 36 longitude bins."""
    intensity, mu0, mu = _disc('lambert')
    profile = equator_profile(intensity, mu0, mu, math.radians(_PHASE_DEG))
    assert profile.size == 36


def test_the_profile_bins_by_emission_near_zero_phase() -> None:
    """Below the low-phase limit the profile has the 20 emission-cosine bins."""
    intensity, mu0, mu = _disc('lambert')
    profile = equator_profile(intensity, mu0, mu, math.radians(2.0))
    assert profile.size == 20


def test_head_on_pixels_fall_in_the_last_emission_bin() -> None:
    """Pixels at mu = 1 near zero phase fill the last bin of the profile."""
    ones = np.ones(10)
    profile = equator_profile(0.7 * ones, ones, ones, math.radians(2.0))
    assert profile[-1] == pytest.approx(0.7)


def test_a_profile_bin_with_too_few_pixels_is_empty() -> None:
    """A longitude bin beyond the terminator is empty, so it is NaN."""
    intensity, mu0, mu = _disc('lambert')
    profile = equator_profile(intensity, mu0, mu, math.radians(_PHASE_DEG))
    assert math.isnan(profile[0])


def test_profiles_of_one_shape_have_no_residual() -> None:
    """Two profiles that differ only in scale have a residual of 0."""
    real = np.array([1.0, 2.0, 3.0, np.nan])
    assert profile_residual(real, 5.0 * real) == pytest.approx(0.0)


def test_profiles_of_different_shapes_have_a_residual() -> None:
    """The residual is the rms of the median-normalized ratio less 1."""
    real = np.array([1.0, 1.0, 1.0, 2.0])
    twin = np.ones(4)
    assert profile_residual(real, twin) == pytest.approx(0.5)


def test_profiles_sharing_two_bins_have_no_residual() -> None:
    """Fewer than 3 shared bins give no residual."""
    real = np.array([1.0, 2.0, np.nan, np.nan])
    twin = np.array([1.0, 2.0, 3.0, 4.0])
    assert profile_residual(real, twin) is None


# One planet frame: the limb shift, the selected pixels, the fit, and the limits.

_FRAME = 400
_RADIUS = 110.0


def _frame_disc(
    shift_u: float = 0.0,
    shift_v: float = 0.0,
    *,
    size: int = _FRAME,
    radius: float = _RADIUS,
    phase_deg: float = 30.0,
) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """A sphere's I/F image under Minnaert's law (K 0.6, k 0.85), disc mask, and angles.

    The image is the disc moved by the shift from where the backplane puts it, in a square
    frame ``size`` pixels on a side, with the given radius in pixels, lit from the right
    at the given phase.  The disc mask is the whole disc, lit and unlit, as the mission
    readers give it, and the incidence is over 90 degrees on the night side.
    """
    rows, cols = np.indices((size, size), dtype=np.float64)
    center = size / 2.0

    def sphere(v_shift: float, u_shift: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        nv = (rows + 0.5 - center - v_shift) / radius
        nu = (cols + 0.5 - center - u_shift) / radius
        squared = 1.0 - nv**2 - nu**2
        on = squared > 0.0
        nz = np.sqrt(np.clip(squared, 0.0, None))
        mu0 = incidence_cosines(
            nv, nu, nz, illumination_angle=math.pi / 2, phase_angle=math.radians(phase_deg)
        )
        return on, mu0, nz

    on, mu0, mu = sphere(0.0, 0.0)
    on_img, mu0_img, mu_img = sphere(shift_v, shift_u)
    lit = on_img & (mu0_img > 0.02)
    iof = np.where(
        lit, 0.6 * np.clip(mu0_img, 1e-6, None) ** 0.85 * np.clip(mu_img, 1e-6, None) ** -0.15, 0.0
    )
    inc = np.where(on, np.degrees(np.arccos(np.clip(mu0, -1, 1))), np.nan)
    em = np.where(on, np.degrees(np.arccos(np.clip(mu, -1, 1))), np.nan)
    return iof, on, (inc, em, np.full(iof.shape, phase_deg))


def test_the_limb_shift_finds_the_displacement_of_the_image_from_the_backplane() -> None:
    """A disc displaced 3 px along the samples and 2 along the lines gives that shift."""
    iof, disc, _ = _frame_disc(3.0, 2.0)
    found = limb_shift(iof, disc, np.zeros_like(disc))
    assert found.ok
    assert found.shift_u == pytest.approx(3.0, abs=0.5)
    assert found.shift_v == pytest.approx(2.0, abs=0.5)


def test_the_terminator_is_not_taken_for_the_limb() -> None:
    """An aligned disc of radius 110 px at 50 degrees of phase fits a shift under 0.5 px.

    On the night side the steepest drop going outward is the terminator, so a fit reading
    the whole disc's boundary would shift the image toward it.  The fit reads only the lit
    limb, so the shift is under 0.5 px and the free exponent is the disc's own.
    """
    iof, disc, geometry = _frame_disc(size=400, phase_deg=50.0)
    none = np.zeros_like(disc)
    pixels = locate_disc_pixels(iof, disc, geometry, hidden=none, shadowed=none, saturated=none)
    fit = fit_frame(pixels, 0.85)
    assert pixels.limb.ok
    assert abs(pixels.limb.shift_u) < 0.5
    assert abs(pixels.limb.shift_v) < 0.5
    assert fit is not None
    assert fit.free_k == pytest.approx(0.85, abs=0.03)


@pytest.mark.parametrize(('shift_u', 'shift_v'), [(0.0, 0.0), (-30.0, 10.0)])
def test_a_crescent_narrower_than_the_first_window_gives_its_shift(
    shift_u: float, shift_v: float
) -> None:
    """A disc of radius 420 px at 153 degrees, aligned or moved across its crescent.

    The lit crescent is narrower than the first pass's inner window, 51.2 to 64 px inside
    the limb, so the inner level is the brightest sample inside the limb.  Moved 30 px
    along the samples, the image's crescent lies mostly outside the backplane's, and the
    shift is found within 0.5 px.
    """
    iof, disc, geometry = _frame_disc(shift_u, shift_v, size=1000, radius=420.0, phase_deg=153.0)
    none = np.zeros_like(disc)
    pixels = locate_disc_pixels(iof, disc, geometry, hidden=none, shadowed=none, saturated=none)
    assert pixels.limb.ok
    assert pixels.limb.shift_u == pytest.approx(shift_u, abs=0.5)
    assert pixels.limb.shift_v == pytest.approx(shift_v, abs=0.5)


def test_a_frame_with_no_limb_gives_no_shift() -> None:
    """A blank frame has no limb to find, so no shift is found (``ok`` is False)."""
    iof, disc, _ = _frame_disc()
    assert not limb_shift(np.zeros_like(iof), disc, np.zeros_like(disc)).ok


def test_the_selected_pixels_leave_out_the_saturated_ones() -> None:
    """Pixels flagged saturated, and a 3 px border around them, are not selected."""
    iof, disc, geometry = _frame_disc()
    none = np.zeros_like(disc)
    saturated = none.copy()
    saturated[140:160, 140:160] = True
    clear = locate_disc_pixels(iof, disc, geometry, hidden=none, shadowed=none, saturated=none)
    masked = locate_disc_pixels(
        iof, disc, geometry, hidden=none, shadowed=none, saturated=saturated
    )
    assert clear.n_valid - masked.n_valid >= 26 * 26 - 4
    assert masked.n_saturated >= 400


def test_a_shifted_sample_drawn_on_a_missing_line_is_left_out() -> None:
    """A disc moved 3.5 px and 2.5 px, with 6 lines at the missing-data marker.

    Each sample is interpolated from the image moved by the fitted shift.  A sample drawn
    on a missing line would be dimmed by the marker.  Such samples are left out, so every
    kept I/F at an incidence under 75 degrees matches the law within 3 percent.  Nearer
    the terminator the law's I/F falls so steeply that a shift error of a quarter pixel
    changes it by more than 3 percent.
    """
    iof, disc, geometry = _frame_disc(3.5, 2.5)
    missing = np.zeros_like(disc)
    missing[[100, 101, 150, 190, 191, 192], :] = True
    iof = np.where(missing, 0.0, iof)
    none = np.zeros_like(disc)
    pixels = locate_disc_pixels(
        iof, disc, geometry, hidden=none, shadowed=none, saturated=none, missing=missing
    )
    mu0, mu = np.cos(np.radians(pixels.inc)), np.cos(np.radians(pixels.em))
    ratio = pixels.iof / (0.6 * mu0**0.85 * mu**-0.15)
    assert pixels.limb.ok
    assert float(ratio[pixels.inc < 75.0].min()) > 0.97


def test_missing_lines_are_not_taken_for_the_limb() -> None:
    """A disc of radius 160 px moved -6 px and 4 px, with 4 missing lines in every 24.

    The step in brightness at a missing line is left out of both passes of the limb's fit,
    so the shift found is the disc's own, within 0.5 px.
    """
    iof, disc, geometry = _frame_disc(-6.0, 4.0, size=500, radius=160.0)
    missing = np.zeros_like(disc)
    missing[(np.arange(500) + 9) % 24 < 4, :] = True
    iof = np.where(missing, 0.0, iof)
    none = np.zeros_like(disc)
    pixels = locate_disc_pixels(
        iof, disc, geometry, hidden=none, shadowed=none, saturated=none, missing=missing
    )
    assert pixels.limb.ok
    assert pixels.limb.shift_u == pytest.approx(-6.0, abs=0.5)
    assert pixels.limb.shift_v == pytest.approx(4.0, abs=0.5)


def test_missing_lines_at_nan_give_the_limb_fit_of_missing_lines_at_zero() -> None:
    """The missing lines of the test above hold NaN or 0, and the fits are the same.

    A missing pixel is set to 0 before the image is smoothed, so its value cannot spread
    into the samples kept for the limb.
    """
    iof, disc, geometry = _frame_disc(-6.0, 4.0, size=500, radius=160.0)
    missing = np.zeros_like(disc)
    missing[(np.arange(500) + 9) % 24 < 4, :] = True
    none = np.zeros_like(disc)
    zero, nan = (
        locate_disc_pixels(
            np.where(missing, value, iof),
            disc,
            geometry,
            hidden=none,
            shadowed=none,
            saturated=none,
            missing=missing,
        )
        for value in (0.0, np.nan)
    )
    assert nan.limb == zero.limb


def test_the_selected_pixels_leave_out_a_hidden_region_and_a_shadow() -> None:
    """A moon in front and a shadow each remove their pixels."""
    iof, disc, geometry = _frame_disc()
    none = np.zeros_like(disc)
    block = none.copy()
    block[145:155, 145:155] = True
    base = locate_disc_pixels(iof, disc, geometry, hidden=none, shadowed=none, saturated=none)
    hidden = locate_disc_pixels(iof, disc, geometry, hidden=block, shadowed=none, saturated=none)
    shadowed = locate_disc_pixels(iof, disc, geometry, hidden=none, shadowed=block, saturated=none)
    assert hidden.n_valid < base.n_valid
    assert shadowed.n_valid < base.n_valid


def test_the_margin_from_the_limb_is_at_least_three_pixels() -> None:
    """A frame whose limb matches its backplane has a limb margin of at least 3 px."""
    iof, disc, geometry = _frame_disc()
    none = np.zeros_like(disc)
    pixels = locate_disc_pixels(iof, disc, geometry, hidden=none, shadowed=none, saturated=none)
    assert pixels.margin_px >= 3.0


def test_a_minnaert_frame_fits_its_coefficient_and_exponent() -> None:
    """The frame built with K 0.6 and k 0.85 gives both back."""
    iof, disc, geometry = _frame_disc()
    none = np.zeros_like(disc)
    pixels = locate_disc_pixels(iof, disc, geometry, hidden=none, shadowed=none, saturated=none)
    fit = fit_frame(pixels, 0.85)
    assert fit is not None
    assert fit.coefficient == pytest.approx(0.6, rel=0.02)
    assert fit.free_k == pytest.approx(0.85, abs=0.03)


def test_a_frame_with_too_few_pixels_gives_no_fit() -> None:
    """A frame of fewer than 1,500 sampled pixels is not fitted."""
    iof, disc, geometry = _frame_disc()
    none = np.zeros_like(disc)
    pixels = locate_disc_pixels(iof, disc, geometry, hidden=none, shadowed=none, saturated=none)
    few = DiscPixels(
        pixels.limb, 3.0, 0, 0, 0, pixels.inc[: MIN_FRAME_PIXELS - 1],
        pixels.em[: MIN_FRAME_PIXELS - 1], pixels.phase[: MIN_FRAME_PIXELS - 1],
        pixels.iof[: MIN_FRAME_PIXELS - 1],
    )  # fmt: skip
    assert fit_frame(few, 0.85) is None


def _measured(margin: float = 4.0, ok: bool = True, noise: float = 0.01) -> DiscPixels:
    """Pixels of a Minnaert disc with a margin, a limb result, and scatter in ln I/F."""
    rng = np.random.default_rng(1)
    inc = rng.uniform(5.0, 80.0, 3000)
    em = rng.uniform(5.0, 80.0, 3000)
    mu0, mu = np.cos(np.radians(inc)), np.cos(np.radians(em))
    iof = 0.6 * mu0**0.85 * mu**-0.15 * np.exp(rng.normal(0.0, noise, 3000))
    return DiscPixels(LimbShift(ok=ok, n=100), margin, 1, 1, 0, inc, em, np.full(3000, 30.0), iof)


def test_a_noiseless_frame_fits_its_true_coefficient() -> None:
    """Pixels that have no scatter survive both clips and give K 0.6, k 0.85."""
    fit = fit_frame(_measured(noise=0.0), 0.85)
    assert fit is not None
    assert fit.coefficient == pytest.approx(0.6, rel=1e-6)
    assert fit.free_coefficient == pytest.approx(0.6, rel=1e-6)
    assert fit.free_k == pytest.approx(0.85, abs=1e-6)


def _pixels_of(
    inc: np.ndarray, em: np.ndarray, iof: np.ndarray, phase: np.ndarray | None = None
) -> DiscPixels:
    """Pixels with the given angles and I/F, a good margin, and a limb result.

    The phase is 30 degrees unless given.
    """
    phase = np.full(len(inc), 30.0) if phase is None else phase
    return DiscPixels(LimbShift(ok=True, n=100), 4.0, 1, 1, 0, inc, em, phase, iof)


def test_a_frame_whose_clip_keeps_too_few_pixels_gives_no_fit() -> None:
    """1,600 qualifying pixels, 500 of them far outliers, leave 1,100 and no fit."""
    rng = np.random.default_rng(2)
    n = 1600
    inc = rng.uniform(5.0, 80.0, n)
    em = rng.uniform(5.0, 80.0, n)
    mu0, mu = np.cos(np.radians(inc)), np.cos(np.radians(em))
    log_iof = np.log(0.6 * mu0**0.85 * mu**-0.15) + rng.normal(0.0, 0.01, n)
    log_iof[:500] += rng.choice([-1.5, 1.5], 500)
    assert n >= MIN_FRAME_PIXELS
    assert fit_frame(_pixels_of(inc, em, np.exp(log_iof)), 0.85) is None


def test_a_fit_counts_the_pixels_it_keeps() -> None:
    """Of 2,200 pixels, the 200 outliers are not counted."""
    inc = np.full(2200, 30.0)
    em = np.full(2200, 20.0)
    iof = np.full(2200, 0.4)
    iof[:200] *= np.exp(np.tile([-1.0, 1.0], 100))
    fit = fit_frame(_pixels_of(inc, em, iof), 0.85)
    assert fit is not None
    assert fit.n_pixels == 2000


def test_a_free_exponent_from_pixels_of_one_geometry_is_not_a_fit() -> None:
    """1,800 head-on pixels and 200 outliers give a free fit that has no slope."""
    inc = np.concatenate([np.zeros(1800), np.full(200, 80.0)])
    em = inc.copy()
    iof = np.full(2000, 0.6)
    model = 0.6 * np.cos(np.radians(80.0)) ** 0.7
    iof[1800:] = model * np.exp(np.tile([-1.0, 1.0], 100))
    fit = fit_frame(_pixels_of(inc, em, iof), 0.85)
    assert fit is not None
    assert fit.x_span == 0.0
    assert fit.free_k == 0.0
    assert fit.n_pixels == 1800


def test_a_frame_without_a_limb_shift_is_left_out() -> None:
    """A failed limb fit leaves the frame out whatever its pixels."""
    pixels = _measured(ok=False)
    assert frame_limit_reason(pixels, fit_frame(pixels, 0.85)) == 'limb_fit_failed'


def test_a_frame_with_no_fit_is_left_out_for_its_pixel_count() -> None:
    """A frame without a fit has too few pixels."""
    assert frame_limit_reason(_measured(), None) == 'few_pixels'


def test_a_frame_with_a_wide_limb_margin_is_left_out() -> None:
    """A margin over 15 px leaves the frame out."""
    pixels = _measured(margin=MAX_LIMB_MARGIN_PX + 1.0)
    assert frame_limit_reason(pixels, fit_frame(pixels, 0.85)) == 'poor_fit'


def test_a_frame_with_a_large_residual_is_left_out() -> None:
    """A scatter of 0.4 in ln I/F, over the 0.25 limit, leaves the frame out."""
    pixels = _measured(noise=2 * MAX_FIT_RESIDUAL)
    assert frame_limit_reason(pixels, fit_frame(pixels, 0.85)) == 'poor_fit'


def test_a_clean_frame_meets_the_limits() -> None:
    """A frame scattering 0.01 in ln I/F with a 4 px margin meets every limit."""
    pixels = _measured()
    assert frame_limit_reason(pixels, fit_frame(pixels, 0.85)) is None


def test_a_fit_with_a_nonfinite_coefficient_or_residual_is_left_out() -> None:
    """A NaN coefficient or residual is a failed fit, whatever the limits would say."""
    pixels = _measured()
    for fit in (
        FrameFit(0.85, math.nan, 0.01, 0.6, 0.85, 1.0, 3000, 30.0, 5.0, 80.0, 3000),
        FrameFit(0.85, 0.6, math.nan, 0.6, 0.85, 1.0, 3000, 30.0, 5.0, 80.0, 3000),
    ):
        assert frame_limit_reason(pixels, fit) == 'fit_failed'


def test_the_selected_pixels_carry_their_own_phases() -> None:
    """Saturating the right half (phase 30) leaves only left-half pixels (phase 90)."""
    iof, disc, (inc, em, _) = _frame_disc()
    phase = np.full(iof.shape, 30.0)
    phase[:, : _FRAME // 2] = 90.0
    none = np.zeros_like(disc)
    saturated = none.copy()
    saturated[:, _FRAME // 2 :] = True
    pixels = locate_disc_pixels(
        iof, disc, (inc, em, phase), hidden=none, shadowed=none, saturated=saturated
    )
    assert np.all(pixels.phase == 90.0)
    assert len(pixels.phase) == len(pixels.iof)
    assert float(np.median(phase[disc])) != pytest.approx(90.0)


def _centered_discs(image_radius: float) -> tuple[np.ndarray, np.ndarray]:
    """A bright image disc and a backplane disc of radius 110, both centered in 400 px."""
    rows, cols = np.mgrid[0:400, 0:400]
    radius2 = (cols - 200.0) ** 2 + (rows - 200.0) ** 2
    return np.where(radius2 <= image_radius**2, 0.5, 0.0), radius2 <= 110.0**2


def test_a_limb_fit_that_loses_its_points_in_the_rejection_fails() -> None:
    """A disc 6 px larger than the backplane's leaves too few points after rejection."""
    iof, disc = _centered_discs(116.0)
    found = limb_shift(
        iof, disc, np.zeros_like(disc), half_window=64.0, sides=(0.8, 1.0), edge_skip=40
    )
    assert not found.ok


def test_the_frame_boundary_is_not_taken_for_a_limb() -> None:
    """A uniform image has no limb, though the backplane's disc runs off the frame."""
    rows, cols = np.mgrid[0:600, 0:600]
    disc = (cols - 643.0) ** 2 + (rows - 300.0) ** 2 <= 600.0**2
    found = limb_shift(
        np.full((600, 600), 0.5),
        disc,
        np.zeros_like(disc),
        half_window=64.0,
        sides=(0.8, 1.0),
        edge_skip=40,
    )
    assert not found.ok


def test_an_aligned_disc_fits_a_zero_shift() -> None:
    """Identical image and backplane discs give a shift under 0.05 px, in both passes."""
    iof, disc = _centered_discs(110.0)
    none = np.zeros_like(disc)
    first = limb_shift(iof, disc, none, half_window=64.0, sides=(0.8, 1.0), edge_skip=40)
    second = limb_shift(iof, disc, none)
    for found in (first, second):
        assert found.ok
        assert found.n_used == found.n
        assert abs(found.shift_u) < 0.05
        assert abs(found.shift_v) < 0.05


def test_a_disc_moved_by_a_subpixel_amount_gives_that_shift() -> None:
    """A disc moved 0.3 px along the samples and -0.4 px along the lines fits both."""
    rows, cols = np.mgrid[0:400, 0:400]
    disc = (cols - 200.0) ** 2 + (rows - 200.0) ** 2 <= 110.0**2
    iof = np.where((cols - 200.3) ** 2 + (rows - 199.6) ** 2 <= 110.0**2, 0.5, 0.0)
    found = limb_shift(iof, disc, np.zeros_like(disc))
    assert found.ok
    assert found.shift_u == pytest.approx(0.3, abs=0.05)
    assert found.shift_v == pytest.approx(-0.4, abs=0.05)


def test_a_frame_phase_is_the_mean_over_the_pixels_the_fixed_fit_keeps() -> None:
    """The frame's phase stays at 30 degrees when 200 pixels at 150 degrees are clipped.

    1,800 pixels at 30 degrees fit the law, and the 200 at 150 degrees do not.
    """
    rng = np.random.default_rng(4)
    inc = rng.uniform(5.0, 80.0, 2000)
    em = rng.uniform(5.0, 80.0, 2000)
    mu0, mu = np.cos(np.radians(inc)), np.cos(np.radians(em))
    iof = 0.6 * mu0**0.85 * mu**-0.15 * np.exp(rng.normal(0.0, 0.01, 2000))
    iof[1800:] *= np.exp(np.tile([-1.5, 1.5], 100))
    phase = np.where(np.arange(2000) < 1800, 30.0, 150.0)
    fit = fit_frame(_pixels_of(inc, em, iof, phase), 0.85)
    assert fit is not None
    assert fit.n_pixels == 1800
    assert fit.phase_deg == pytest.approx(30.0)


def test_a_free_fit_that_keeps_too_few_pixels_is_counted_as_it_is() -> None:
    """A free fit that keeps too few pixels reports its own count.

    Of 1,600 pixels of k 0.65 with 200 outliers, 1,577 are kept at k 0.85 and 1,399 by the
    free fit.
    """
    rng = np.random.default_rng(3)
    inc = rng.uniform(5.0, 80.0, 1600)
    em = rng.uniform(5.0, 80.0, 1600)
    mu0, mu = np.cos(np.radians(inc)), np.cos(np.radians(em))
    log_iof = np.log(0.6 * mu0**0.65 * mu**-0.35) + rng.normal(0.0, 0.01, 1600)
    log_iof[:200] += rng.choice([-0.4, 0.4], 200)
    fit = fit_frame(_pixels_of(inc, em, np.exp(log_iof)), 0.85)
    assert fit is not None
    assert fit.n_pixels >= MIN_FRAME_PIXELS
    assert fit.free_n_pixels < MIN_FRAME_PIXELS


def test_a_crescent_whose_limb_normals_are_nearly_parallel_gives_no_shift() -> None:
    """A disc whose limb crosses the frame in a nearly straight arc fails the limb fit.

    The disc has a radius of 2,300 px in a 1,000 px frame and is moved 35 px along the
    limb.  The limb normals of the arc lie within 12 degrees of the sample direction, so
    the displacement along the limb is unresolved.  The fit's rank is 1, and a shift of
    0.0 along the lines would be false.
    """
    rows, cols = np.mgrid[0:1000, 0:1000]
    disc = (cols + 1700.0) ** 2 + (rows - 500.0) ** 2 <= 2300.0**2
    iof = np.where((cols + 1700.0) ** 2 + (rows - 535.0) ** 2 <= 2300.0**2, 0.5, 0.0)
    found = limb_shift(
        iof, disc, np.zeros_like(disc), half_window=64.0, sides=(0.8, 1.0), edge_skip=40
    )
    assert not found.ok
    assert found.n > disc_profile._MIN_LIMB_POINTS


def test_a_partial_disc_with_normals_in_two_directions_fits_a_shift() -> None:
    """A disc cut by the frame's edge, its limb normals in two directions, fits its shift.

    The disc has a radius of 700 px and is moved 35 px along the lines.
    """
    rows, cols = np.mgrid[0:1000, 0:1000]
    disc = (cols - 500.0) ** 2 + (rows - 300.0) ** 2 <= 700.0**2
    iof = np.where((cols - 500.0) ** 2 + (rows - 335.0) ** 2 <= 700.0**2, 0.5, 0.0)
    found = limb_shift(
        iof, disc, np.zeros_like(disc), half_window=64.0, sides=(0.8, 1.0), edge_skip=40
    )
    assert found.ok
    assert found.shift_v == pytest.approx(35.0, abs=1.0)
    assert found.shift_u == pytest.approx(0.0, abs=1.0)


def test_a_pixel_without_a_phase_is_left_out_of_the_fit() -> None:
    """Disc pixels whose phase is NaN are not selected, so the frame's phase is finite."""
    iof, disc, (inc, em, _) = _frame_disc()
    phase = np.full(iof.shape, 30.0)
    phase[140:160, 120:150] = np.nan
    none = np.zeros_like(disc)
    pixels = locate_disc_pixels(
        iof, disc, (inc, em, phase), hidden=none, shadowed=none, saturated=none
    )
    assert np.all(np.isfinite(pixels.phase))
    assert len(pixels.phase) == len(pixels.iof)
    clean = locate_disc_pixels(
        iof, disc, (inc, em, np.full(iof.shape, 30.0)), hidden=none, shadowed=none, saturated=none
    )
    assert pixels.n_valid < clean.n_valid
    fit = fit_frame(pixels, 0.85)
    assert fit is not None
    assert fit.phase_deg == pytest.approx(30.0)
