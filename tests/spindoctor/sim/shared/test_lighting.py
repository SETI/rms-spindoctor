"""The shared Henyey-Greenstein phase function the rings and the haze both call.

The function takes the phase angle in radians, is 1 at every phase for an
isotropic scatterer, peaks at opposition for a backscatterer and toward phase pi
for a forward scatterer, and holds its denominator at a caller's floor.
"""

import math
from typing import Any

import numpy as np
import pytest

from spindoctor.sim.scene.idealized import IdealizedBody, SceneSun
from spindoctor.sim.shared.lighting import (
    D68_PHASE_TERMS,
    G_RING_PHASE_TERMS,
    body_light,
    camera_frame_light,
    henyey_greenstein_phase,
    illumination_vector,
    multi_term_phase,
    power_law_phase,
)


def test_henyey_greenstein_backscatter_peak() -> None:
    """P(g, phase) at opposition matches (1 - g^2)/(1 + g)^3 for g < 0."""
    g = -0.3
    assert henyey_greenstein_phase(g, 0.0) == pytest.approx((1 - g * g) / (1 + g) ** 3)


def test_henyey_greenstein_forward_scatter() -> None:
    """A dusty positive g brightens strongly toward phase pi."""
    assert henyey_greenstein_phase(0.6, math.pi) > 10.0 * henyey_greenstein_phase(0.6, 0.0)


def test_henyey_greenstein_is_unity_when_isotropic() -> None:
    """The phase function is 1 at every phase when g = 0."""
    assert henyey_greenstein_phase(0.0, math.radians(75.0)) == pytest.approx(1.0)


def test_henyey_greenstein_takes_radians() -> None:
    """At phase pi/2 radians cos(phase) is 0, so P is (1 - g^2)/(1 + g^2)^1.5."""
    g = 0.5
    expected = (1 - g * g) / (1 + g * g) ** 1.5
    assert henyey_greenstein_phase(g, math.pi / 2) == pytest.approx(expected, rel=1e-12)


def test_henyey_greenstein_denominator_floor_caps_the_value() -> None:
    """Near g = 1 at phase pi the denominator (1 - g)^3 sits below the floor."""
    g = 0.99999
    floor = 1e-12
    expected = (1 - g * g) / floor
    assert henyey_greenstein_phase(g, math.pi, denominator_floor=floor) == pytest.approx(expected)


def test_henyey_greenstein_stays_finite_at_the_singular_endpoint() -> None:
    """For g within 1e-9 of 1 the denominator at phase pi is (1 - g)^3, not zero."""
    g = 0.999999999
    expected = (1 - g * g) / (1 - g) ** 3
    assert henyey_greenstein_phase(g, math.pi) == pytest.approx(expected, rel=1e-6)


def test_henyey_greenstein_mirrors_for_negative_g() -> None:
    """Negative g at phase 0 is the mirror of positive g at phase pi."""
    g = 0.999999999
    assert henyey_greenstein_phase(-g, 0.0) == pytest.approx(henyey_greenstein_phase(g, math.pi))


def test_body_light_on_the_boresight_is_the_sun() -> None:
    """A body with no angular scale takes the Sun's angles unchanged."""
    assert body_light(40.0, 35.0, offset_v_px=300.0, offset_u_px=-200.0) == (40.0, 35.0)


def test_body_light_off_axis_changes_the_phase_angle() -> None:
    """A body 0.1 rad off the boresight, with the Sun lighting it from the side, gains phase."""
    # A pixel spans 1e-3 rad; the body is 100 px along +v, so it is 0.1 rad down the frame.
    # With the Sun in the +v direction (illumination 180, phase 90) the Sun-observer
    # angle seen from the body is 90 deg plus the tilt of the observer line.
    _illumination, phase = body_light(180.0, 90.0, offset_v_px=100.0, rad_per_px=1e-3)
    assert phase == pytest.approx(90.0 + math.degrees(math.atan(0.1)), abs=1e-9)


def test_body_light_off_axis_front_sun_gains_the_tilt_as_phase() -> None:
    """A Sun behind the observer lights an off-axis body at the angle of its tilt."""
    illumination, phase = body_light(0.0, 0.0, offset_v_px=100.0, offset_u_px=50.0, rad_per_px=1e-3)
    assert phase == pytest.approx(math.degrees(math.atan(math.hypot(0.1, 0.05))), abs=1e-9)
    assert illumination == pytest.approx(math.degrees(math.atan2(50.0, -100.0)))


def _moon(**keys: float) -> IdealizedBody:
    """A moon 100 px below the center of a 200 px frame, unless a key moves it."""
    entry: dict[str, Any] = {
        'name': 'MOON',
        'center_v': 200.0,
        'center_u': 100.0,
        'semi_a_px': 5.0,
        'semi_b_px': 5.0,
    }
    entry.update(keys)
    return IdealizedBody(**entry)


def test_light_angles_give_the_sun_at_zero_angular_scale() -> None:
    """A frame angular scale of zero lights the body by the Sun's angles as they are."""
    sun = SceneSun(illumination_angle=70.0, phase_angle=50.0)
    assert _moon().light_angles(sun, (200, 200), 0.0) == (70.0, 50.0)


def test_light_angles_follow_the_bodys_position() -> None:
    """A nonzero frame angular scale puts the body at its angular offset from the center."""
    sun = SceneSun(illumination_angle=180.0, phase_angle=90.0)
    near = _moon(center_v=100.0).light_angles(sun, (200, 200), 1.0e-3)
    off = _moon().light_angles(sun, (200, 200), 1.0e-3)
    assert off[1] == pytest.approx(90.0 + math.degrees(math.atan(0.1)))
    assert near[1] == 90.0


def test_light_angles_without_a_sun_is_front_lit() -> None:
    """A scene with no Sun block lights a body from behind the observer."""
    assert _moon().light_angles(None, (200, 200), 0.0) == (0.0, 0.0)


def test_camera_frame_light_undoes_the_body_light_turn() -> None:
    """The camera-frame direction is the Sun's own direction for any body position."""
    offsets = {'offset_v_px': 100.0, 'offset_u_px': -60.0, 'rad_per_px': 1e-3}
    illumination, phase = body_light(40.0, 35.0, **offsets)
    expected = illumination_vector(
        illumination_angle=math.radians(40.0), phase_angle=math.radians(35.0)
    )
    assert camera_frame_light(illumination, phase, **offsets) == pytest.approx(expected, abs=1e-12)


def test_camera_frame_light_on_the_boresight_is_the_light() -> None:
    """A body with no angular offset keeps its light direction."""
    expected = illumination_vector(
        illumination_angle=math.radians(40.0), phase_angle=math.radians(35.0)
    )
    result = camera_frame_light(40.0, 35.0, offset_v_px=0.0, offset_u_px=0.0, rad_per_px=1e-3)
    assert result == pytest.approx(expected, abs=1e-12)


def test_power_law_phase_averages_to_one_over_the_sphere() -> None:
    """The normalization makes the power law's mean over 4 pi steradians 1."""
    angles = np.linspace(0.0, math.pi, 20001)
    values = np.array([power_law_phase(1.8, float(a)) for a in angles])
    mean = float(np.trapezoid(values * np.sin(angles), angles)) / 2.0
    assert mean == pytest.approx(1.0, abs=1e-6)


def test_power_law_phase_reproduces_the_b_ring_geometric_albedo() -> None:
    """With the albedo 0.55, n = 1.8 gives the geometric albedo 0.42 near the 0.4 of the paper."""
    assert 0.55 * power_law_phase(1.8, 0.0) / 4.0 == pytest.approx(0.42, abs=0.005)


def test_power_law_phase_is_proportional_to_the_scattering_angle_power() -> None:
    """The ratio of the function at two phases is the ratio of (pi - phase) to the power n."""
    ratio = power_law_phase(1.8, math.radians(90.0)) / power_law_phase(1.8, math.radians(60.0))
    assert ratio == pytest.approx((90.0 / 120.0) ** 1.8, rel=1e-12)


def test_g_ring_terms_have_weights_summing_to_one() -> None:
    """The weights of Hedman and Stark (2015, Table 7) for the G ring sum to 1."""
    assert sum(w for _g, w in G_RING_PHASE_TERMS) == pytest.approx(1.0, abs=1e-12)


def test_d68_terms_have_weights_summing_to_one() -> None:
    """The weights of Hedman and Stark (2015, Table 7) for D68 sum to 1."""
    assert sum(w for _g, w in D68_PHASE_TERMS) == pytest.approx(1.0, abs=1e-12)


def test_multi_term_phase_is_the_weighted_sum() -> None:
    """Two terms give the weights times the two one-term values."""
    phase = math.radians(100.0)
    expected = 0.3 * henyey_greenstein_phase(0.9, phase) + 0.7 * henyey_greenstein_phase(
        -0.2, phase
    )
    assert multi_term_phase([(0.9, 0.3), (-0.2, 0.7)], phase) == pytest.approx(expected, rel=1e-12)


def test_multi_term_phase_averages_to_one_over_the_sphere() -> None:
    """Weights that sum to 1 keep the mean over 4 pi steradians at 1."""
    angles = np.linspace(0.0, math.pi, 200001)
    values = np.array([multi_term_phase(G_RING_PHASE_TERMS, float(a)) for a in angles])
    mean = float(np.trapezoid(values * np.sin(angles), angles)) / 2.0
    assert mean == pytest.approx(1.0, abs=2e-3)


def test_g_ring_terms_forward_scatter_far_above_backscatter() -> None:
    """The G ring's function at phase 175 degrees is over ten times its value at phase 113."""
    forward = multi_term_phase(G_RING_PHASE_TERMS, math.radians(175.0))
    assert forward > 10.0 * multi_term_phase(G_RING_PHASE_TERMS, math.radians(113.0))
