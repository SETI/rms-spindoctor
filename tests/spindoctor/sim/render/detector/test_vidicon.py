"""The vidicon beam bend, residual image, and calibrated sky."""

import numpy as np
import pytest

from spindoctor.sim.instruments.catalog import instrument_entry
from spindoctor.sim.render.detector.vidicon import (
    add_residual_image,
    add_sky_pattern,
    apply_beam_bend,
    frame_sky_dn,
)

_SIZE = 64


def _half_level_crossings(line: np.ndarray, half: float) -> tuple[float, float]:
    """The sub-pixel positions where a profile through a disc rises to and falls from half."""
    rise = int(np.flatnonzero((line[:-1] < half) & (line[1:] >= half))[0])
    fall = int(np.flatnonzero((line[:-1] >= half) & (line[1:] < half))[-1])
    return (
        rise + (half - line[rise]) / (line[rise + 1] - line[rise]),
        fall + (line[fall] - half) / (line[fall] - line[fall + 1]),
    )


def test_beam_bend_moves_all_four_limbs_of_a_noisy_disc_outward_alike() -> None:
    """Each limb of a uniform disc moves out by the same amount; the interior stays put."""
    size, center, radius = 201, 100, 60
    vv, uu = np.mgrid[0:size, 0:size]
    distance = np.hypot(vv - center, uu - center)
    noise = np.random.default_rng(3).normal(0.0, 1.0, size=(size, size))
    signal = np.where(distance <= radius, 200.0, 0.0) + noise
    before = signal.copy()
    apply_beam_bend(signal, amplitude_px=2.0, full_brightness_dn=200.0)
    # Interior pixels, where noise alone sets the gradient, do not change.
    assert np.array_equal(signal[distance < radius - 12], before[distance < radius - 12])
    shifts = []
    for new, old in (
        (signal[:, center], before[:, center]),
        (signal[center, :], before[center, :]),
    ):
        new_lo, new_hi = _half_level_crossings(new, 100.0)
        old_lo, old_hi = _half_level_crossings(old, 100.0)
        shifts += [old_lo - new_lo, new_hi - old_hi]  # outward is positive on each side
    top, bottom, left, right = shifts
    for shift in shifts:
        assert shift == pytest.approx(0.54, abs=0.06)
    assert bottom == pytest.approx(top, abs=0.02)
    assert left == pytest.approx(top, abs=0.02)
    assert right == pytest.approx(top, abs=0.02)


def test_beam_bend_grows_with_the_amplitude() -> None:
    """A smaller amplitude moves the limb less."""
    size, center = 201, 100
    vv, uu = np.mgrid[0:size, 0:size]
    base = np.where(np.hypot(vv - center, uu - center) <= 60, 200.0, 0.0)
    shifts = []
    for amplitude in (1.0, 2.0):
        signal = base.copy()
        apply_beam_bend(signal, amplitude_px=amplitude, full_brightness_dn=200.0)
        shifts.append(
            _half_level_crossings(base[:, center], 100.0)[0]
            - _half_level_crossings(signal[:, center], 100.0)[0]
        )
    assert 0.0 < shifts[0] < shifts[1]


def test_beam_bend_disabled_at_zero_amplitude() -> None:
    """A zero bend amplitude leaves the image untouched."""
    signal = np.zeros((_SIZE, _SIZE), dtype=np.float64)
    signal[32:, :] = 1.0
    before = signal.copy()
    apply_beam_bend(signal, amplitude_px=0.0, full_brightness_dn=1.0)
    assert np.array_equal(signal, before)


def test_residual_image_adds_a_displaced_ghost() -> None:
    """The self_offset ghost adds a shifted, scaled copy of the frame."""
    signal = np.zeros((_SIZE, _SIZE), dtype=np.float64)
    signal[30, 30] = 100.0
    add_residual_image(signal, amplitude=0.1, prior='self_offset', offset_v=5, offset_u=5)
    assert float(signal[35, 35]) == pytest.approx(10.0)  # ghost of the bright pixel
    assert float(signal[30, 30]) == pytest.approx(100.0)  # original intact


def test_residual_image_does_not_wrap_at_the_edge() -> None:
    """A source in the last column leaves the first column free of a ghost."""
    signal = np.zeros((_SIZE, _SIZE), dtype=np.float64)
    signal[30, _SIZE - 1] = 100.0
    add_residual_image(signal, amplitude=0.1, prior='self_offset', offset_v=0, offset_u=1)
    assert float(signal[30, 0]) == 0.0


def test_residual_image_disabled_at_zero_amplitude() -> None:
    """A zero ghost amplitude is a no-op."""
    signal = np.zeros((_SIZE, _SIZE), dtype=np.float64)
    signal[30, 30] = 100.0
    before = signal.copy()
    add_residual_image(signal, amplitude=0.0, prior='self_offset', offset_v=5, offset_u=5)
    assert np.array_equal(signal, before)


def _line_coefficient(seed: int, spread: float) -> float:
    """The line term's coefficient drawn from a generator of the seed, as the pattern draws it."""
    return spread * float(np.random.default_rng(seed).standard_normal(5)[0])


def test_a_line_gradient_spans_its_coefficient_across_the_field() -> None:
    """A full-field frame's line term runs from minus to plus its coefficient down the lines."""
    plane = np.zeros((800, 800))
    add_sky_pattern(
        plane, (0.5, 0.0, 0.0, 0.0, 0.0), half_field_px=400.0, rng=np.random.default_rng(4)
    )
    edge = _line_coefficient(4, 0.5) * 399.5 / 400.0
    assert (plane[0, 0], plane[-1, 0]) == pytest.approx((-edge, edge))


def test_the_sky_pattern_keeps_the_frame_level() -> None:
    """Every term averages to 0 over the full field, so the frame's mean level stays."""
    plane = np.zeros((800, 800))
    add_sky_pattern(
        plane, (0.5, 0.2, 0.2, 0.3, 0.3), half_field_px=400.0, rng=np.random.default_rng(1)
    )
    assert float(plane.mean()) == pytest.approx(0.0, abs=1e-5)


def test_a_smaller_frame_holds_the_middle_of_the_field() -> None:
    """A frame of half the field reaches half the full field's line gradient at its edge."""
    plane = np.zeros((400, 400))
    add_sky_pattern(
        plane, (0.5, 0.0, 0.0, 0.0, 0.0), half_field_px=400.0, rng=np.random.default_rng(4)
    )
    assert plane[-1, 0] == pytest.approx(_line_coefficient(4, 0.5) * 199.5 / 400.0)


def test_zero_spreads_leave_the_plane_flat() -> None:
    """A frame drawn without the pattern keeps its plane."""
    plane = np.full((16, 16), 3.0)
    add_sky_pattern(plane, (0.0,) * 5, half_field_px=8.0, rng=np.random.default_rng(1))
    assert np.array_equal(plane, np.full((16, 16), 3.0))


def test_a_scene_sky_level_wins_over_the_draw() -> None:
    """A scene that states its sky level takes it, drawn or not."""
    vidicon = instrument_entry('vgiss_1_nac').detector.vidicon
    assert vidicon is not None
    assert frame_sky_dn(vidicon, scene_level_dn=-1.25, drawn=True, seed=3) == -1.25


def test_an_undrawn_frame_takes_the_camera_median() -> None:
    """A frame drawn without the camera's noise sits at the camera's median level."""
    vidicon = instrument_entry('vgiss_1_nac').detector.vidicon
    assert vidicon is not None
    level = frame_sky_dn(vidicon, scene_level_dn=None, drawn=False, seed=3)
    assert level == vidicon.calibrated_sky_dn


def test_drawn_levels_scatter_about_the_median_by_the_camera_scatter() -> None:
    """Over many frames the drawn level's spread is the camera's frame-to-frame scatter."""
    vidicon = instrument_entry('vgiss_2_wac').detector.vidicon
    assert vidicon is not None
    levels = [frame_sky_dn(vidicon, scene_level_dn=None, drawn=True, seed=s) for s in range(2000)]
    assert float(np.std(levels)) == pytest.approx(vidicon.calibrated_sky_scatter_dn, rel=0.05)
