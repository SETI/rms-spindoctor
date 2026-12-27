"""The vidicon beam bend and residual image."""

import numpy as np
import pytest

from spindoctor.sim.render.detector.vidicon import add_residual_image, apply_beam_bend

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
