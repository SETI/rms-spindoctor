"""Lossy DCT compression on a calibrated frame acts on the transmitted DN.

The codec runs on board, so ``compression_dct`` maps a calibrated (I/F) frame back
to the DN the spacecraft sent, quantizes there with the same ``scale_factor`` DN
step a raw frame gets, and maps the result back to I/F.  The pedestal the
calibration subtracts takes part in the quantization, so a dark sky keeps its
level instead of rounding onto the 0 marker.
"""

from typing import Any

import numpy as np
import pytest
from tests.spindoctor.sim.scenes import (
    disc_body,
    frame_scene,
    settings_for,
    telemetry_context,
    typed_scene,
)

from spindoctor.nav_orchestrator import NavOrchestrator
from spindoctor.obs.obs_inst_sim import ObsSim
from spindoctor.sim.render.detector.params import CalibrationMap, calibration_map
from spindoctor.sim.render.driver import render_scene
from spindoctor.sim.render.stages import RenderGrid, SimFrame
from spindoctor.sim.render.telemetry.artifacts import apply_compression_dct
from spindoctor.sim.render.telemetry.stage import apply_telemetry

_COMPRESSION = {'compression_dct': {'probability': 1.0}}


def _disc(instrument: str, **extra: Any) -> dict[str, Any]:
    """A 96 x 96 frame with a lit disc and dark sky, its codec on."""
    scene = frame_scene(
        instrument=instrument,
        size=96,
        seed=7,
        artifacts=dict(_COMPRESSION),
        bodies=[disc_body(48.0, 48.0, 25.0, name='RHEA')],
        sun={'illumination_angle': 18.0, 'phase_angle': 30.0},
    )
    scene.update(extra)
    return scene


_CASES: dict[str, dict[str, Any]] = {
    'floor': {},
    'instrument_defaults': {'artifacts': {**_COMPRESSION, 'instrument_defaults': True}},
    # Under instrument_defaults the NAC's default gain state puts a whole DN on
    # exactly 0 I/F at this exposure (see test_calibrated_sky.py).
    'defaults-at-a-lattice-crossing': {
        'exposure_sec': 75.0 / 7.0,
        'artifacts': {**_COMPRESSION, 'instrument_defaults': True},
    },
}


@pytest.mark.parametrize('case', sorted(_CASES))
@pytest.mark.parametrize('instrument', ['coiss_calib_nac', 'coiss_calib_wac'])
def test_a_compressed_calibrated_frame_has_no_pixel_at_the_marker(
    instrument: str, case: str
) -> None:
    """No pixel of a compressed calibrated frame reads 0."""
    img, _ = render_scene(_disc(instrument, **_CASES[case]))
    assert int((img == 0.0).sum()) == 0


@pytest.mark.parametrize('case', sorted(_CASES))
@pytest.mark.parametrize('instrument', ['coiss_calib_nac', 'coiss_calib_wac'])
def test_a_compressed_calibrated_frame_classifies_clean(instrument: str, case: str) -> None:
    """The navigator reads a compressed calibrated disc frame as clean."""
    params = _disc(instrument, **_CASES[case])
    obs = ObsSim.from_file('/tmp/sim_calibrated_compression.json', sim_params=params)
    assert NavOrchestrator([]).prepare(obs).image_classifier.image_class == 'clean'


@pytest.mark.parametrize('instrument', ['coiss_calib_nac', 'coiss_calib_wac'])
def test_the_codec_keeps_a_flat_dark_sky_at_its_level(instrument: str) -> None:
    """On the noise-free floor, a codec block of pure sky keeps the sky's residual level.

    Blocks that cross the limb ring, as on a raw frame; a block wholly in the
    flat sky is a whole DN on board and comes back unchanged.
    """
    plain = _disc(instrument)
    plain['artifacts'] = {}
    before, _ = render_scene(plain)
    after, _ = render_scene(_disc(instrument))
    sky_blocks = (before == before.min()).reshape(12, 8, 12, 8).all(axis=(1, 3))
    sky = np.repeat(np.repeat(sky_blocks, 8, axis=0), 8, axis=1)
    assert int(sky.sum()) > 1000
    np.testing.assert_allclose(after[sky], before[sky], rtol=0.0, atol=1e-12)


def test_the_codec_compresses_a_calibrated_frame_in_its_transmitted_dn() -> None:
    """Compressing the I/F frame equals compressing its DN and calibrating the result.

    The step is ``scale_factor`` DN on both: the calibrated quantization grid is
    the DN grid mapped through the calibration the inverse uses.
    """
    params = _disc('coiss_calib_nac', exposure_sec=2.5)
    params['artifacts'] = {'instrument_defaults': True}
    calibration = calibration_map(settings_for(params).detector, size_u=32)
    assert calibration is not None
    dn = np.random.default_rng(3).uniform(15.0, 400.0, size=(32, 32))
    cfg = {'probability': 1.0, 'scale_factor': 8.0, 'block': 8}
    from_dn = dn.copy()
    apply_compression_dct(from_dn, cfg, np.random.default_rng(0), telemetry_context(protect=None))
    from_if = calibration.to_if(dn)
    apply_compression_dct(
        from_if,
        cfg,
        np.random.default_rng(0),
        telemetry_context(protect=None, calibration=calibration),
    )
    np.testing.assert_allclose(from_if, calibration.to_if(from_dn), rtol=0.0, atol=1e-12)


def test_the_codec_keeps_a_calibrated_sky_off_the_marker() -> None:
    """A sky the round trip puts on exactly 0 I/F moves to the next float above it."""
    calibration = CalibrationMap(dn_per_if=10.0, bias_dn=19.0, dark_dn=0.0, sky_if=0.0)
    signal = np.full((16, 16), float(np.nextafter(0.0, np.inf)))
    cfg = {'probability': 1.0, 'scale_factor': 8.0, 'block': 8}
    context = telemetry_context(protect=None, calibration=calibration)
    apply_compression_dct(signal, cfg, np.random.default_rng(0), context)
    assert int((signal == 0.0).sum()) == 0


def test_the_telemetry_stage_calibrates_each_column_by_its_own_open_time() -> None:
    """The stage's codec on a full-width Cassini frame uses every column's own divisor.

    The columns' open times differ by 0.5% across the frame, so a stage that mapped the DN
    through one mean divisor would quantize a different grid.
    """
    params = frame_scene(
        instrument='coiss_calib_nac',
        size=(16, 1024),
        seed=7,
        exposure_sec=0.05,
        artifacts={'compression_dct': {'probability': 1.0, 'scale_factor': 8.0, 'block': 8}},
    )
    calibration = calibration_map(settings_for(params).detector, size_u=1024)
    assert calibration is not None
    dn = np.random.default_rng(3).uniform(15.0, 400.0, size=(16, 1024))
    from_dn = dn.copy()
    cfg = {'probability': 1.0, 'scale_factor': 8.0, 'block': 8}
    apply_compression_dct(from_dn, cfg, np.random.default_rng(0), telemetry_context(protect=None))
    frame = SimFrame(
        signal=calibration.to_if(dn),
        point_e=np.zeros((16, 1024), dtype=np.float64),
        settings=settings_for(params),
        scene=typed_scene(params),
        grid=RenderGrid(calibration.to_if(dn).shape),
        truth={},
    )
    apply_telemetry(frame)
    np.testing.assert_allclose(frame.signal, calibration.to_if(from_dn), rtol=0.0, atol=1e-9)
