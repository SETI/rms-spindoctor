"""Tests for ``spindoctor.nav_model.stars.smeared_psf``."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import pytest
from scipy.special import erf

from spindoctor.nav_model.stars.smeared_psf import (
    compute_smear_vector_px,
    measure_image_smear,
    movement_granularity_px,
    render_smeared_psf,
    smear_length_px,
)


def test_smear_length_px_pythagorean() -> None:
    """``smear_length_px`` returns ``hypot(move_v, move_u)``."""
    assert smear_length_px(3.0, 4.0) == 5.0


def test_smear_length_px_zero_amplitude() -> None:
    """A motionless exposure has zero smear length."""
    assert smear_length_px(0.0, 0.0) == 0.0


def test_movement_granularity_clamps_to_floor() -> None:
    """Sub-pixel smears use the 0.1 lower bound."""
    assert movement_granularity_px(0.05, 0.0, max_steps=50) == pytest.approx(0.1)


def test_movement_granularity_clamps_to_ceiling() -> None:
    """Smears longer than ``max_steps`` pixels saturate at 1.0 px per sample."""
    assert movement_granularity_px(200.0, 0.0, max_steps=50) == pytest.approx(1.0)


def test_movement_granularity_picks_max_axis() -> None:
    """The granularity is set by the larger of the two axis amplitudes."""
    assert movement_granularity_px(0.0, 5.0, max_steps=50) == pytest.approx(5.0 / 50.0)


def test_movement_granularity_rejects_zero_max_steps() -> None:
    """Zero or negative ``max_steps`` raises ``ValueError`` naming the value."""
    with pytest.raises(ValueError, match='max_steps must be > 0'):
        movement_granularity_px(1.0, 1.0, max_steps=0)


@dataclass
class _FakeStar:
    """Minimal star stand-in used by the smeared-PSF renderer."""

    psf_size: tuple[int, int]
    move_v: float
    move_u: float
    u: float
    v: float
    dn: float


class _FakePSF:
    """PSF stand-in returning a deterministic stamp via ``eval_rect``.

    The stamp shape is determined by ``rect_size``.  The contents encode
    ``offset`` so tests can verify the call signature.
    """

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def eval_rect(
        self,
        rect_size: tuple[int, int],
        *,
        offset: tuple[float, float],
        scale: float,
        movement: tuple[float, float],
        movement_granularity: float,
    ) -> np.ndarray:
        """Record arguments and return a constant stamp filled with ``scale``."""
        self.calls.append(
            {
                'rect_size': rect_size,
                'offset': offset,
                'scale': scale,
                'movement': movement,
                'movement_granularity': movement_granularity,
            }
        )
        out = np.full(rect_size, fill_value=scale, dtype=np.float64)
        return out


def test_render_smeared_psf_passes_movement_through_to_psf() -> None:
    """``render_smeared_psf`` forwards smear vector and granularity to ``eval_rect``."""
    psf = _FakePSF()
    star = _FakeStar(psf_size=(5, 5), move_v=1.5, move_u=2.5, u=10.4, v=20.7, dn=100.0)
    stamp = render_smeared_psf(psf, star=star, max_movement_steps=50)  # type: ignore[arg-type]
    assert len(psf.calls) == 1
    call = psf.calls[0]
    expected_half_u = (5 + round(2.5)) // 2
    expected_half_v = (5 + round(1.5)) // 2
    assert call['rect_size'] == (expected_half_v * 2 + 1, expected_half_u * 2 + 1)
    assert call['movement'] == (1.5, 2.5)
    assert call['scale'] == 100.0
    expected_offset = (round(20.7 - int(20.7), 6), round(10.4 - int(10.4), 6))
    actual_offset = (round(call['offset'][0], 6), round(call['offset'][1], 6))  # type: ignore[index]
    assert actual_offset == expected_offset
    # 2.5/50 = 0.05 falls below the 0.1 floor so the clamp produces 0.1.
    granularity = cast(float, call['movement_granularity'])
    assert math.isclose(granularity, 0.1, rel_tol=1e-12)
    assert stamp.dtype == np.float64


class _FakeUVResult:
    """Stand-in for ``oops``'s ``UV`` result exposing ``to_scalars()``."""

    def __init__(self, u: float, v: float) -> None:
        self._u = _Scalar(u)
        self._v = _Scalar(v)

    def to_scalars(self) -> tuple[_Scalar, _Scalar]:
        """Return ``(u_scalar, v_scalar)`` mirroring oops's UV API."""
        return self._u, self._v


@dataclass
class _Scalar:
    """Stand-in for ``polymath.Scalar`` exposing ``vals``."""

    vals: float


class _FakeObsForBracket:
    """Observation stand-in for the smear-bracket calculation.

    ``uv_from_ra_and_dec`` returns one ``UV`` value at ``tfrac=0`` and
    another at ``tfrac=1``, simulating the spacecraft pointing
    displacement during the exposure.
    """

    def __init__(self, *, du: float, dv: float) -> None:
        self._du = du
        self._dv = dv

    def center_ra_dec(self, *, apparent: bool = True) -> tuple[float, float]:
        """Return a constant sky direction.

        ``uv_from_ra_and_dec`` below ignores its inputs and returns the planted
        projection, so only the presence of this method matters.

        Parameters:
            apparent: Whether to correct for aberration; ignored here.

        Returns:
            ``(ra, dec)`` in radians, always the origin of the sky frame.
        """
        return 0.0, 0.0

    def uv_from_ra_and_dec(
        self,
        ra: float,
        dec: float,
        *,
        tfrac: float,
        apparent: bool,
    ) -> _FakeUVResult:
        """Return a UV that depends linearly on ``tfrac``."""
        return _FakeUVResult(u=10.0 + self._du * tfrac, v=20.0 + self._dv * tfrac)


def test_render_smeared_psf_phases_a_negative_uv_into_the_unit_interval() -> None:
    """A star in the extended-FOV margin has a negative uv and still phases right.

    ``eval_rect`` measures its offset from the center pixel's lower edge and
    wants a fraction in [0, 1).  Truncating toward zero would hand it a negative
    one and displace the stamp by a whole pixel on that axis.
    """
    psf = _FakePSF()
    star = _FakeStar(psf_size=(5, 5), move_v=0.0, move_u=0.0, u=-0.2, v=-3.75, dn=1.0)
    render_smeared_psf(psf, star=star, max_movement_steps=50)  # type: ignore[arg-type]
    offset = psf.calls[0]['offset']
    assert offset[0] == pytest.approx(0.25)  # type: ignore[index]
    assert offset[1] == pytest.approx(0.8)  # type: ignore[index]


def test_compute_smear_vector_px_returns_bracket_difference() -> None:
    """The smear vector is ``(v_end - v_start, u_end - u_start)`` in pixels."""
    obs: Any = _FakeObsForBracket(du=2.5, dv=1.5)
    my, mx = compute_smear_vector_px(obs)
    assert my == pytest.approx(1.5)
    assert mx == pytest.approx(2.5)


def test_compute_smear_vector_px_zero_when_no_pointing_drift() -> None:
    """A static-pointing exposure produces a zero smear vector."""
    obs: Any = _FakeObsForBracket(du=0.0, dv=0.0)
    my, mx = compute_smear_vector_px(obs)
    assert my == 0.0
    assert mx == 0.0


def test_smear_from_an_obs_that_cannot_report_its_center_is_not_silently_zero() -> None:
    """An obs whose center lookup is broken fails rather than reporting no motion.

    The vector is logged as the frame's smear, so an observation whose center
    lookup is broken must fail rather than report that the camera never moved.
    """

    class _NoCenterObs:
        """Minimal obs stand-in lacking ``center_ra_dec``."""

    with pytest.raises(AttributeError, match='center_ra_dec'):
        compute_smear_vector_px(cast(Any, _NoCenterObs()))


def _star_field(length: int, *, horizontal: bool = False) -> np.ndarray:
    """Return a 200 x 200 image of 12 stars drawn as streaks of ``length`` pixels."""
    image = np.zeros((200, 200))
    profile = np.array([4.0, 40.0, 100.0, 40.0, 4.0])
    for row in range(3):
        for col in range(4):
            v0, u0 = 20 + 55 * row, 20 + 45 * col
            if horizontal:
                image[v0 - 2 : v0 + 3, u0 : u0 + length] = profile[:, None]
            else:
                image[v0 : v0 + length, u0 - 2 : u0 + 3] = profile[None, :]
    return image


def _measure(image: np.ndarray) -> tuple[float, float, int]:
    """Measure the smear of ``image`` with nothing saturated or missing."""
    none = np.zeros(image.shape, dtype=bool)
    return measure_image_smear(image, noise_sigma=1.0, saturated_mask=none, missing_mask=none)


def test_measure_image_smear_finds_a_vertical_streak() -> None:
    """A field of 9-row streaks measures about 9 px along v, from all 12 sources."""
    my, mx, n_agree = _measure(_star_field(9))
    assert my == pytest.approx(9.0, abs=1.5)
    assert mx == pytest.approx(0.0, abs=0.5)
    assert n_agree == 12


def test_measure_image_smear_finds_a_horizontal_streak() -> None:
    """A field of 7-column streaks measures about 7 px along u, from all 12 sources."""
    my, mx, n_agree = _measure(_star_field(7, horizontal=True))
    assert my == pytest.approx(0.0, abs=0.5)
    assert abs(mx) == pytest.approx(7.0, abs=1.5)
    assert n_agree == 12


def test_measure_image_smear_finds_streaks_narrower_than_a_pixel() -> None:
    """Pixel-centered streaks whose wings fall below the source threshold still measure."""
    image = np.zeros((200, 200))
    profile = np.array([0.0, 4.4, 100.0, 4.4, 0.0])
    for row in range(3):
        for col in range(4):
            v0, u0 = 20 + 55 * row, 20 + 45 * col
            image[v0 : v0 + 9, u0 - 2 : u0 + 3] = profile[None, :]
    my, mx, n_agree = _measure(image)
    # The population second moment of nine uniform rows is (9**2 - 1) / 12.
    assert my == pytest.approx(math.sqrt(80.0), abs=0.01)
    assert mx == pytest.approx(0.0, abs=0.01)
    assert n_agree == 12


def test_measure_image_smear_finds_narrow_diagonal_streaks() -> None:
    """Diagonal streaks whose core pixels touch only at corners still measure as one source."""
    image = np.zeros((200, 200))
    for row in range(3):
        for col in range(4):
            v0, u0 = 20 + 55 * row, 20 + 45 * col
            for step in range(9):
                image[v0 + step, u0 + step] = 100.0
                image[v0 + step, u0 + step + 1] = 10.0
                image[v0 + step + 1, u0 + step] = 10.0
    my, mx, n_agree = _measure(image)
    assert n_agree == 12
    assert math.hypot(my, mx) == pytest.approx(math.sqrt(160.0), abs=0.5)
    assert my == pytest.approx(mx, abs=0.1)


def test_measure_image_smear_finds_narrow_streaks_off_the_column_center() -> None:
    """Streaks of a 0.4 px PSF 0.2 px off a column, one wing within the source, still measure."""
    edges = np.arange(-2.5, 3.0, 1.0)
    profile = 100.0 * np.diff(erf((edges - 0.2) / (math.sqrt(2.0) * 0.4))) / 2.0
    image = np.zeros((200, 200))
    for row in range(3):
        for col in range(4):
            v0, u0 = 20 + 55 * row, 20 + 45 * col
            image[v0 : v0 + 9, u0 - 2 : u0 + 3] = profile[None, :]
    my, mx, n_agree = _measure(image)
    assert my == pytest.approx(9.0, abs=0.5)
    assert mx == pytest.approx(0.0, abs=0.5)
    assert n_agree == 12


def test_measure_image_smear_takes_the_axis_of_the_agreeing_sources() -> None:
    """Three diagonal sources outvoted by four horizontal ones do not tilt the axis."""
    image = np.zeros((200, 200))
    profile = np.array([4.0, 40.0, 100.0, 40.0, 4.0])
    for index in range(7):
        v0, u0 = 20 + 55 * (index // 4), 20 + 45 * (index % 4)
        if index < 4:
            image[v0 - 2 : v0 + 3, u0 : u0 + 7] = profile[:, None]
        else:
            for step in range(5):
                image[v0 + step - 2 : v0 + step + 3, u0 + step] = profile
    my, mx, n_agree = _measure(image)
    assert n_agree == 4
    assert my == pytest.approx(0.0, abs=0.1)
    assert abs(mx) == pytest.approx(7.0, abs=1.5)


def test_measure_image_smear_is_none_for_compact_stars() -> None:
    """A field of compact stars has no measured smear."""
    assert _measure(_star_field(2))[:2] == (0.0, 0.0)


def test_measure_image_smear_ignores_line_artifacts_beside_compact_stars() -> None:
    """A one-pixel line through each row of compact stars, longer than a stamp, is not smear."""
    image = _star_field(2)
    for row in range(3):
        v0 = 20 + 55 * row
        image[v0 + 2, :] += 60.0
    assert _measure(image)[:2] == (0.0, 0.0)


def test_measure_image_smear_is_none_when_the_tails_differ_in_length() -> None:
    """Sources trailing a different length each are not one image motion."""
    image = np.zeros((200, 200))
    profile = np.array([4.0, 40.0, 100.0, 40.0, 4.0])
    for index in range(12):
        v0, u0 = 20 + 55 * (index // 4), 20 + 45 * (index % 4)
        length = 4 + (index * 5) % 7
        image[v0 - 2 : v0 + 3, u0 : u0 + length] = profile[:, None]
    assert _measure(image)[:2] == (0.0, 0.0)


@pytest.mark.parametrize('flag', ['missing', 'saturated'])
def test_measure_image_smear_leaves_out_a_source_with_a_flagged_pixel_in_its_stamp(
    flag: str,
) -> None:
    """A source whose stamp holds an unread or saturated pixel is not measured."""
    image = _star_field(9)
    flagged = np.zeros(image.shape, dtype=bool)
    flagged[24, 25] = True
    none = np.zeros(image.shape, dtype=bool)
    my, mx, n_agree = measure_image_smear(
        image,
        noise_sigma=1.0,
        saturated_mask=flagged if flag == 'saturated' else none,
        missing_mask=flagged if flag == 'missing' else none,
    )
    assert n_agree == 11
    assert my == pytest.approx(9.0, abs=1.5)
    assert mx == pytest.approx(0.0, abs=0.5)


def test_measure_image_smear_finds_a_streak_whose_brightest_pixel_is_at_one_end() -> None:
    """A stamp centered on a streak's end cuts it, and a later peak at its middle measures it."""
    image = _star_field(20)
    for row in range(3):
        for col in range(4):
            image[20 + 55 * row, 20 + 45 * col] += 1.0
    my, mx, n_agree = _measure(image)
    assert n_agree == 12
    assert my == pytest.approx(20.0, abs=0.5)
    assert mx == pytest.approx(0.0, abs=0.01)


def _gaussian_streak(image: np.ndarray, v0: float, u0: float, angle_deg: float) -> None:
    """Add a 9 px streak of a 0.8 px Gaussian PSF starting at ``(v0, u0)`` to ``image``."""
    vv, uu = np.mgrid[0 : image.shape[0], 0 : image.shape[1]]
    dv, du = math.sin(math.radians(angle_deg)), math.cos(math.radians(angle_deg))
    for step in np.arange(0.0, 9.0, 0.25):
        v, u = v0 + step * dv, u0 + step * du
        image += 3.0 * np.exp(-((vv - v) ** 2 + (uu - u) ** 2) / (2.0 * 0.8**2))


def test_measure_image_smear_takes_the_largest_set_of_agreeing_axes() -> None:
    """Five horizontal streaks still measure beside four at 70 degrees, which pull the mean."""
    image = np.zeros((200, 200))
    for index in range(9):
        v0, u0 = 20 + 55 * (index // 4), 20 + 45 * (index % 4)
        _gaussian_streak(image, v0, u0, 0.0 if index < 5 else 70.0)
    my, mx, n_agree = _measure(image)
    assert n_agree == 5
    assert abs(mx) == pytest.approx(9.0, abs=0.5)
    assert my == pytest.approx(0.0, abs=0.1)
