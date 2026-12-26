"""Stray-light gradient for the simulator (B6).

A scene may add a smooth scattered-light field that the navigator's BANDPASS_DOG
source-image filter is meant to suppress.  These tests cover the field shapes
and confirm the DOG bandpass removes most of the gradient.
"""

from typing import Any

import numpy as np
import pytest
from tests.spindoctor.sim.scenes import frame_scene

from spindoctor.sim.render.driver import render_scene
from spindoctor.sim.render.optics.stage import apply_stray_light, twin_drawing_positions
from spindoctor.support.filters import NavFilterKind, NavFilterSpec, apply_filter


def test_linear_creates_a_gradient() -> None:
    """A linear field brightens one edge relative to the opposite edge."""
    img = np.zeros((40, 40), dtype=np.float64)
    apply_stray_light(img, amplitude=0.5, direction_deg=0.0, model='linear')
    assert float(img[-1, :].mean()) > float(img[0, :].mean())


def test_linear_direction_rotates_the_ramp() -> None:
    """A 90-degree direction ramps along u instead of v."""
    img = np.zeros((40, 40), dtype=np.float64)
    apply_stray_light(img, amplitude=0.5, direction_deg=90.0, model='linear')
    assert float(img[:, -1].mean()) > float(img[:, 0].mean())


def test_radial_peaks_at_center() -> None:
    """A radial field is brightest at its center and dim at the corners."""
    img = np.zeros((41, 41), dtype=np.float64)
    apply_stray_light(img, amplitude=0.5, model='radial')
    assert float(img[20, 20]) > float(img[0, 0])


def test_zero_amplitude_is_a_noop() -> None:
    """Zero amplitude leaves the image untouched."""
    img = np.full((16, 16), 0.2, dtype=np.float64)
    apply_stray_light(img, amplitude=0.0, model='linear')
    assert np.all(img == 0.2)


def test_unknown_model_raises() -> None:
    """An unrecognized model name raises with a clear message."""
    img = np.zeros((8, 8), dtype=np.float64)
    with pytest.raises(ValueError, match="model must be 'linear' or 'radial'"):
        apply_stray_light(img, amplitude=0.5, model='spiral')


def _half_gradient(image: np.ndarray) -> float:
    """Mean-brightness difference between the bottom and top halves."""
    half = image.shape[0] // 2
    return abs(float(image[half:, :].mean()) - float(image[:half, :].mean()))


def test_bandpass_dog_suppresses_stray_light() -> None:
    """The DOG bandpass removes most of a linear stray-light gradient."""
    img = np.zeros((64, 64), dtype=np.float64)
    apply_stray_light(img, amplitude=0.5, direction_deg=0.0, model='linear')
    spec = NavFilterSpec(kind=NavFilterKind.BANDPASS_DOG, bandpass_cutoffs_px=(5.0, 0.7))
    filtered = apply_filter(img, spec)
    assert _half_gradient(filtered) < 0.1 * _half_gradient(img)


def _scene(*, stray: dict[str, Any] | None) -> dict[str, Any]:
    """A coiss scene, optionally with a stray-light block."""
    params = frame_scene(noise={'poisson': False, 'read_noise_dn': 0.0})
    if stray is not None:
        params['optics'] = {'stray_light': stray}
    return params


def test_render_stray_light_raises_background() -> None:
    """A scene with stray light renders brighter than one without."""
    plain, _ = render_scene(_scene(stray=None))
    lit, _ = render_scene(_scene(stray={'amplitude': 0.3, 'direction_deg': 0.0, 'model': 'linear'}))
    assert float(lit.mean()) > float(plain.mean())


def test_radial_stray_center_is_detector_coordinates_at_oversample() -> None:
    """An explicit radial stray-light center stays put when the scene oversamples.

    The center keys are detector coordinates; the optics stage runs on the
    oversampled grid, so they must scale with the oversample factor like every
    other pixel-space parameter or the bump slides toward the origin.
    """

    def _peak(oversample: int) -> tuple[int, int]:
        scene = frame_scene(
            instrument='generic',
            size=200,
            scene_name='stray_center_probe',
            exposure_sec=1.0,
            offset_v=0.0,
            offset_u=0.0,
            bodies=[],
            stars=[],
            noise={'poisson': False, 'read_noise_dn': 0.0},
            oversample=oversample,
            optics={
                'psf': {'sigma_v': 0.6, 'sigma_u': 0.6, 'w': 0.0, 'r0': 2.0, 'n': 3.0},
                'stray_light': {
                    'model': 'radial',
                    'amplitude': 0.3,
                    'center_v': 150.0,
                    'center_u': 60.0,
                },
            },
        )
        img, _ = render_scene(scene)
        v, u = np.unravel_index(np.argmax(img), img.shape)
        return int(v), int(u)

    peak_v1, peak_u1 = _peak(1)
    peak_v4, peak_u4 = _peak(4)
    assert abs(peak_v1 - 150) <= 1
    assert abs(peak_u1 - 60) <= 1
    assert abs(peak_v4 - peak_v1) <= 1
    assert abs(peak_u4 - peak_u1) <= 1


def _rolled_map(roll_deg: float, size: int) -> Any:
    """A camera map that turns the frame by a roll about its center, as a twin's does."""
    angle = np.radians(roll_deg)
    center = size / 2.0

    def camera_map(v: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dv, du = v - center, u - center
        return (
            center + np.cos(angle) * dv + np.sin(angle) * du,
            center - np.sin(angle) * dv + np.cos(angle) * du,
        )

    return camera_map


def _shifted_map(shift_v: float, shift_u: float) -> Any:
    """A camera map that moves the whole drawing, as a planted offset does."""

    def camera_map(v: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return v - shift_v, u - shift_u

    return camera_map


def _twin_ramp(camera_map: Any, *, size: int, factor: int) -> np.ndarray:
    """The linear ramp a twin draws through a camera map."""
    img = np.zeros((size * factor, size * factor), dtype=np.float64)
    drawing = twin_drawing_positions(camera_map, img.shape, factor=factor)
    apply_stray_light(img, amplitude=0.5, direction_deg=30.0, model='linear', drawing=drawing)
    return img


def test_a_twin_ramp_through_an_unturned_map_is_the_ordinary_ramp() -> None:
    """A twin without a planted error draws the ramp an ordinary scene draws."""
    expected = np.zeros((160, 160), dtype=np.float64)
    apply_stray_light(expected, amplitude=0.5, direction_deg=30.0, model='linear')
    drawn = _twin_ramp(_shifted_map(0.0, 0.0), size=40, factor=4)
    assert np.max(np.abs(drawn - expected)) < 1e-12


def test_a_twin_ramp_turns_with_the_planted_roll() -> None:
    """A twin's ramp turns with the roll its camera map carries, as an ordinary scene's."""
    expected = np.zeros((160, 160), dtype=np.float64)
    apply_stray_light(expected, amplitude=0.5, direction_deg=30.0, model='linear', roll_deg=20.0)
    drawn = _twin_ramp(_rolled_map(20.0, 40), size=40, factor=4)
    assert np.max(np.abs(drawn - expected)) < 1e-12


def test_a_planted_offset_leaves_a_twin_ramp_in_place() -> None:
    """A planted offset moves the whole drawing, and the ramp stays where it is."""
    expected = np.zeros((160, 160), dtype=np.float64)
    apply_stray_light(expected, amplitude=0.5, direction_deg=30.0, model='linear')
    drawn = _twin_ramp(_shifted_map(37.0, -12.5), size=40, factor=4)
    assert np.max(np.abs(drawn - expected)) < 1e-12


_EXTRA_PX = 5


def _field_with_extra(
    size: int, *, model: str, roll_deg: float, drawing: Any = None, direction_deg: float = 30.0
) -> np.ndarray:
    """The field on a frame that carries ``_EXTRA_PX`` pixels past it on each side."""
    img = np.zeros((size + 2 * _EXTRA_PX, size + 2 * _EXTRA_PX), dtype=np.float64)
    apply_stray_light(
        img,
        amplitude=0.5,
        direction_deg=direction_deg,
        model=model,
        roll_deg=roll_deg,
        drawing=drawing,
        origin=_EXTRA_PX,
    )
    return img


@pytest.mark.parametrize(
    ('model', 'roll_deg'), [('linear', 0.0), ('linear', 20.0), ('radial', 0.0)]
)
def test_the_frame_pixels_of_an_extended_field_are_the_frames_field(
    model: str, roll_deg: float
) -> None:
    """The extra pixels leave the frame's field as a frame without them has it, bit for bit."""
    expected = np.zeros((32, 32), dtype=np.float64)
    apply_stray_light(expected, amplitude=0.5, direction_deg=30.0, model=model, roll_deg=roll_deg)
    extended = _field_with_extra(32, model=model, roll_deg=roll_deg)
    inside = slice(_EXTRA_PX, _EXTRA_PX + 32)
    assert np.array_equal(extended[inside, inside], expected)


def test_a_ramp_continues_past_the_frame_by_the_same_line() -> None:
    """Past the frame's bright edge the ramp keeps rising, above the amplitude."""
    extended = _field_with_extra(32, model='linear', roll_deg=0.0, direction_deg=180.0)
    assert float(extended[0, 20]) > 0.5


def test_a_ramp_past_the_frame_is_clipped_at_zero() -> None:
    """Past the frame's dark edge the field is zero, as light is never negative."""
    extended = _field_with_extra(32, model='linear', roll_deg=0.0, direction_deg=180.0)
    assert float(extended[-1, 20]) == 0.0


def test_twin_drawing_positions_with_an_origin_continue_the_map() -> None:
    """The extended positions read the camera map past the frame as they do within it."""
    camera_map = _rolled_map(20.0, 40)
    plain = twin_drawing_positions(camera_map, (160, 160), factor=4)
    extended = twin_drawing_positions(camera_map, (160, 160), factor=4, origin=_EXTRA_PX)
    inside = slice(_EXTRA_PX, _EXTRA_PX + 160)
    assert np.max(np.abs(extended.v[inside, inside] - plain.v)) < 1e-6
    assert extended.v.shape == (170, 170)


def test_a_twin_ramp_with_an_origin_keeps_the_frames_field() -> None:
    """A twin's extended ramp, read through its extended positions, holds the frame's ramp."""
    camera_map = _rolled_map(20.0, 40)
    expected = _twin_ramp(camera_map, size=40, factor=4)
    drawing = twin_drawing_positions(camera_map, (160, 160), factor=4, origin=_EXTRA_PX)
    extended = np.zeros((170, 170), dtype=np.float64)
    apply_stray_light(
        extended,
        amplitude=0.5,
        direction_deg=30.0,
        model='linear',
        drawing=drawing,
        origin=_EXTRA_PX,
    )
    inside = slice(_EXTRA_PX, _EXTRA_PX + 160)
    assert np.max(np.abs(extended[inside, inside] - expected)) < 1e-6
