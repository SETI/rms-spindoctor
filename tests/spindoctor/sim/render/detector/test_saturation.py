"""The full well, the column bloom above it, and the serial tail.

A simulated frame saturates at the lower of ``full_well_e / gain`` DN above the bias
and the ADC ceiling.  The bloom and the tail are driven directly, and bright scenes are
rendered end to end: each simulated raw Cassini camera clips where the real camera's
frames clip at every cataloged gain state and readout mode, and the navigator flags a
star the simulator clips at the ADC ceiling.
"""

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pytest
from tests.spindoctor.sim.scenes import (
    disc_body,
    disc_scene,
    frame_scene,
    quiet_noise,
    settings_for,
    star_entry,
    zero_bias,
)

from spindoctor.nav_orchestrator.instrument_config import instrument_settings_from_obs
from spindoctor.nav_orchestrator.orchestrator import NavOrchestrator
from spindoctor.obs.obs_inst_sim import ObsSim
from spindoctor.sim.instruments.resolvers import cataloged_binnings, resolve_detector_defaults
from spindoctor.sim.render.detector.saturation import add_serial_tail, apply_saturation
from spindoctor.sim.render.driver import render_scene

_SIZE = 64
# coiss_nac: the full well and gain state 1, a state whose well comes before the ADC
# ceiling.
_FULL_WELL_E = 150.0e3
_NAC_GAIN_STATE_1 = 95.0
_ADC_DN = 4095.0
_RAW_CASSINI_CAMERAS = ('coiss_nac', 'coiss_wac')


def test_clip_caps_at_full_well() -> None:
    """Electrons above the full well are capped down to it."""
    electrons = np.array([[0.0, 5.0e4], [2.0e5, 5.0e5]], dtype=np.float64)
    apply_saturation(electrons, full_well_e=_FULL_WELL_E)
    assert float(electrons.max()) == _FULL_WELL_E


def test_clip_leaves_subfull_pixels_untouched() -> None:
    """Electrons below the full well are unchanged by capping."""
    electrons = np.array([[0.0, 5.0e4], [2.0e5, 5.0e5]], dtype=np.float64)
    apply_saturation(electrons, full_well_e=_FULL_WELL_E)
    assert float(electrons[0, 1]) == 5.0e4


def test_no_bloom_keeps_single_saturated_pixel() -> None:
    """Without bloom, only the originally over-full pixel saturates."""
    electrons = np.zeros((21, 21), dtype=np.float64)
    electrons[10, 10] = 50.0 * _FULL_WELL_E
    apply_saturation(electrons, full_well_e=_FULL_WELL_E, bloom_length=0)
    assert int((electrons >= _FULL_WELL_E).sum()) == 1


def test_bloom_spreads_along_column() -> None:
    """Column bloom turns a saturated pixel into a vertical streak."""
    electrons = np.zeros((21, 21), dtype=np.float64)
    electrons[10, 10] = 50.0 * _FULL_WELL_E
    apply_saturation(electrons, full_well_e=_FULL_WELL_E, bloom_length=3)
    saturated = np.argwhere(electrons >= _FULL_WELL_E)
    distinct_v = {int(v) for v, _ in saturated}
    distinct_u = {int(u) for _, u in saturated}
    assert len(distinct_v) > 1
    assert distinct_u == {10}


def test_bloom_conserves_excess_floor() -> None:
    """Bloom never lowers the count of saturated pixels below the no-bloom case."""
    base = np.zeros((21, 21), dtype=np.float64)
    base[10, 10] = 50.0 * _FULL_WELL_E
    bloomed = base.copy()
    apply_saturation(base, full_well_e=_FULL_WELL_E, bloom_length=0)
    apply_saturation(bloomed, full_well_e=_FULL_WELL_E, bloom_length=4)
    assert int((bloomed >= _FULL_WELL_E).sum()) >= int((base >= _FULL_WELL_E).sum())


@dataclass(frozen=True)
class _RealClip:
    """Where a real Cassini camera's frames clip at one gain state and readout mode.

    Parameters:
        kind: ``'adc'`` where saturated sources read the 4095 DN ADC ceiling, ``'well'``
            where they plateau below it at the full well, and ``'unobserved'`` where
            no real frame holds a saturated source.
        evidence: The real frames (12-bit raw products, measured 2026-11-29) behind it.
        well_dn: For ``'well'``, the range of the clipped star cores in DN above the
            bias, which does not depend on the gain the charge converts through.
    """

    kind: Literal['adc', 'well', 'unobserved']
    evidence: str
    well_dn: tuple[float, float] | None = None


# Keyed by (simulated camera, simulated gain state, binning).  The simulated gain states
# 0 to 3 stand for the real 215, 95, 29, and 12 e-/DN states.
_REAL_CLIPS: dict[tuple[str, int, int], _RealClip] = {
    ('coiss_nac', 0, 1): _RealClip('unobserved', 'no full frame was taken at 215 e-/DN'),
    ('coiss_nac', 0, 2): _RealClip(
        'unobserved', 'none of the 57 frames summed 2x2 at 215 e-/DN has a saturated source'
    ),
    ('coiss_nac', 0, 4): _RealClip('adc', 'Phoebe on N1465678192, a star on N1866920503'),
    # The clipped cores of 46 star-field frames, 1,625 to 1,732 DN raw, which is 1,545 to
    # 1,652 DN above their 80 DN bias.
    ('coiss_nac', 1, 1): _RealClip(
        'well', 'stars on N1621005804 to N1745867692', well_dn=(1_545.0, 1_652.0)
    ),
    ('coiss_nac', 1, 2): _RealClip('adc', 'Saturn on N1461327806 and N1460293287'),
    ('coiss_nac', 1, 4): _RealClip('adc', 'Titan on N1582428614, Iapetus on N1477169468'),
    ('coiss_nac', 2, 1): _RealClip('adc', '87 stars at exactly 4095 DN'),
    ('coiss_nac', 2, 2): _RealClip('adc', 'Tarqeq on N1691787467, Saturn on N1611489573'),
    ('coiss_nac', 2, 4): _RealClip('adc', 'Iapetus on N1639655492, Bestla on N1725803140'),
    ('coiss_nac', 3, 1): _RealClip('adc', 'Saturn on N1866681591, Enceladus on N1697691444'),
    ('coiss_nac', 3, 2): _RealClip('adc', 'Kari on N1667097344, Tarvos on N1673091846'),
    ('coiss_nac', 3, 4): _RealClip('adc', 'Titan on N1641077595, Iapetus on N1639672614'),
    # The clipped cores of 8 frames of one 2010 star field, 1,402 to 1,436 DN raw, which
    # is 1,351 to 1,385 DN above their 51 DN bias.
    ('coiss_wac', 1, 1): _RealClip(
        'well', 'stars on W1644135944 to W1644136455', well_dn=(1_351.0, 1_385.0)
    ),
    ('coiss_wac', 1, 2): _RealClip('adc', 'wide angle frames summed 2x2 at 95 e-/DN'),
    ('coiss_wac', 1, 4): _RealClip('unobserved', 'no saturated source is on record at 4x4'),
    ('coiss_wac', 2, 1): _RealClip('adc', '423 stars at exactly 4095 DN'),
    ('coiss_wac', 2, 2): _RealClip('adc', 'Enceladus on W1727151588'),
    ('coiss_wac', 2, 4): _RealClip('adc', 'Titan on W1477516557'),
    ('coiss_wac', 3, 1): _RealClip('adc', 'saturated stars at 12 e-/DN read 4095 DN'),
    ('coiss_wac', 3, 2): _RealClip('adc', 'saturated stars at 12 e-/DN read 4095 DN'),
    ('coiss_wac', 3, 4): _RealClip('adc', 'saturated stars at 12 e-/DN read 4095 DN'),
}


def _cataloged_states_and_modes() -> list[tuple[str, int, int]]:
    """Every (raw Cassini camera, gain state, binning) the simulator catalogs."""
    keys: list[tuple[str, int, int]] = []
    for instrument in _RAW_CASSINI_CAMERAS:
        for binning in cataloged_binnings(instrument):
            table = resolve_detector_defaults(instrument, binning).gain_e_per_dn_by_state
            assert table is not None
            keys.extend((instrument, state, binning) for state in table)
    return keys


def _overexposed_disc_clip(instrument: str, gain_state: int, binning: int) -> tuple[float, float]:
    """Render a far overexposed disc and return its clipped DN and the frame's bias.

    Parameters:
        instrument: The simulated camera.
        gain_state: The scene's gain state.
        binning: The scene's readout mode.

    Returns:
        The frame's highest DN and the bias it was rendered with.
    """
    scene = frame_scene(
        instrument=instrument,
        size=32,
        exposure_sec=1.0,
        noise=quiet_noise(),
        detector={'gain_state': gain_state, 'binning': binning},
        bodies=[disc_body(16.0, 16.0, 10.0)],
    )
    image, _meta = render_scene(scene)
    return float(image.max()), settings_for(scene).detector.bias_dn


def test_every_cataloged_gain_state_and_mode_has_a_real_clip() -> None:
    """The real-frame table covers each raw Cassini camera's gain states and readout modes."""
    assert sorted(_REAL_CLIPS) == sorted(_cataloged_states_and_modes())


@pytest.mark.parametrize(
    'key', [key for key, clip in _REAL_CLIPS.items() if clip.kind == 'adc'], ids=str
)
def test_a_simulated_frame_clips_at_the_adc_where_real_frames_do(
    key: tuple[str, int, int],
) -> None:
    """Where real saturated sources read 4095 DN, a simulated one does too."""
    clip_dn, _bias = _overexposed_disc_clip(*key)
    assert clip_dn == _ADC_DN


@pytest.mark.parametrize(
    'key', [key for key, clip in _REAL_CLIPS.items() if clip.kind == 'well'], ids=str
)
def test_a_simulated_frame_clips_at_the_real_full_well(key: tuple[str, int, int]) -> None:
    """Where real stars plateau at the full well, a simulated one holds the same charge.

    Each side counts its DN above its own bias, which holds the charge at the gain of
    the real frames and the simulator alike without choosing between their gain
    values: the simulator's bias differs from the real frames'.
    """
    clip_dn, bias = _overexposed_disc_clip(*key)
    well_dn = _REAL_CLIPS[key].well_dn
    assert well_dn is not None
    assert well_dn[0] <= clip_dn - bias <= well_dn[1]


def _nac_star_obs() -> ObsSim:
    """A coiss_nac frame at gain state 2 holding a star far past the full well."""
    params = frame_scene(
        noise=quiet_noise(),
        detector={'gain_state': 2},
        stars=[star_entry(32.5, 32.5, -1.0)],
    )
    return ObsSim.from_file('/tmp/sim_test.json', sim_params=params)


def test_a_star_past_the_full_well_clips_at_the_adc_at_gain_state_2() -> None:
    """A gain-state-2 star clips at the 4095 DN ADC ceiling, as real stars at 29 e-/DN do."""
    assert float(np.max(_nac_star_obs().data)) == _ADC_DN


def test_the_navigator_flags_the_clipped_core_of_a_gain_state_2_star() -> None:
    """The navigator's saturation mask covers every pixel of the star's clipped core."""
    obs = _nac_star_obs()
    image = np.asarray(obs.data, dtype=np.float64)
    mask = NavOrchestrator._build_saturation_mask(
        image, np.ones(image.shape, dtype=bool), instrument_settings_from_obs(obs)
    )
    assert bool(np.all(mask[image == image.max()]))


def test_the_bloom_mode_spreads_a_saturated_source_along_its_column() -> None:
    """A rendered star above the full well saturates more of its column with the mode on.

    Gain state 1 puts the well below the ADC ceiling, so the bloomed pixels read the well.
    """
    star = {'name': 'S', 'v': 48.5, 'u': 48.5, 'vmag': -1.0}
    blocks: dict[str, Any] = {
        'instrument': 'coiss_nac',
        'size': 96,
        'noise': quiet_noise(),
        'detector': {**zero_bias(), 'gain_state': 1},
    }
    off, _ = render_scene(frame_scene(stars=[star], **blocks))
    on, truth = render_scene(
        frame_scene(
            stars=[star], artifacts={'bloom': {'probability': 1.0, 'bloom_length': 9}}, **blocks
        )
    )
    ceiling = round(_FULL_WELL_E / _NAC_GAIN_STATE_1)
    assert int((on[:, 48] >= ceiling).sum()) > int((off[:, 48] >= ceiling).sum()) > 0
    assert truth['artifacts']['bloom'] == {'active': True, 'bloom_length': 9}


def test_lorri_does_not_bloom_under_instrument_defaults() -> None:
    """LORRI's CCD drains the charge above the well, so its defaults turn no bloom on."""
    dp = settings_for(disc_scene('nhlorri', artifacts={'instrument_defaults': True})).detector
    assert 'bloom' not in dp.detector_modes


def test_serial_tail_writes_a_horizontal_tail_off_saturation() -> None:
    """A saturated pixel seeds a bright-then-dark tail in the readout direction."""
    dn = np.zeros((_SIZE, _SIZE), dtype=np.float64)
    dn[32, 20] = 4095.0
    add_serial_tail(
        dn,
        saturation_dn=4095.0,
        saturation_frac=0.99,
        amplitude_dn=12.0,
        length_px=6,
        direction='right',
    )
    assert float(dn[32, 21]) > 0.0  # bright overshoot just right of the source
    assert float(dn[32, 24]) < 0.0  # dark undershoot further along
    assert float(dn[32, 19]) == pytest.approx(0.0)  # nothing to the left


def test_serial_tail_disabled_without_saturation() -> None:
    """With no saturated pixel the serial tail is a no-op."""
    dn = np.full((_SIZE, _SIZE), 100.0, dtype=np.float64)
    before = dn.copy()
    record = add_serial_tail(
        dn,
        saturation_dn=4095.0,
        saturation_frac=0.99,
        amplitude_dn=12.0,
        length_px=6,
        direction='right',
    )
    assert record['sources'] == 0
    assert np.array_equal(dn, before)


def test_serial_tail_length_one_is_the_overshoot_alone() -> None:
    """A 1-px tail brightens the pixel after the source and leaves every later pixel."""
    dn = np.zeros((_SIZE, _SIZE), dtype=np.float64)
    dn[32, 20] = 4095.0
    record = add_serial_tail(
        dn,
        saturation_dn=4095.0,
        saturation_frac=0.99,
        amplitude_dn=12.0,
        length_px=1,
        direction='right',
    )
    assert record['active'] is True
    assert record['sources'] == 1
    assert float(dn[32, 21]) == pytest.approx(12.0)
    assert np.all(dn[32, 22:] == 0.0)
    assert np.all(dn[32, :20] == 0.0)


@pytest.mark.parametrize('length_px', [2, 3, 8])
def test_serial_tail_changes_exactly_length_px_pixels(length_px: int) -> None:
    """A tail of n pixels changes n pixels after the source: overshoot, then undershoot."""
    dn = np.zeros((_SIZE, _SIZE), dtype=np.float64)
    dn[32, 20] = 4095.0
    add_serial_tail(
        dn,
        saturation_dn=4095.0,
        saturation_frac=0.99,
        amplitude_dn=12.0,
        length_px=length_px,
        direction='right',
    )
    tail = dn[32, 21:]
    assert np.count_nonzero(tail) == length_px
    assert np.all(tail[length_px:] == 0.0)
    assert float(tail[0]) == pytest.approx(12.0)
    assert np.all(tail[1:length_px] < 0.0)
