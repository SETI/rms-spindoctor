"""The shutter offset, the shutter shading, and the frame-transfer smear."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.spindoctor.sim.fictional_camera import catalog_dir_with, keyed
from tests.spindoctor.sim.scenes import (
    disc_body,
    disc_scene,
    frame_scene,
    quiet_noise,
    star_entry,
    zero_bias,
)

from spindoctor.sim.instruments import catalog as instrument_catalog
from spindoctor.sim.render.detector.params import calibration_map
from spindoctor.sim.render.detector.shutter import (
    apply_frame_transfer_smear,
    apply_shutter_offset,
    apply_shutter_shading,
)
from spindoctor.sim.render.driver import render_scene
from spindoctor.sim.render.settings import resolve_render_settings
from spindoctor.support.types import NDArrayFloatType

_SIZE = 64


def test_shutter_shading_scales_by_line() -> None:
    """The shutter shading scales line 0 by 1 and the last line by the ratio."""
    electrons = np.full((_SIZE, _SIZE), 10.0, dtype=np.float64)
    apply_shutter_shading(electrons, top_factor=1.5, bottom_factor=1.05)
    assert float(electrons[0].mean()) == pytest.approx(10.0)
    assert float(electrons[-1].mean()) == pytest.approx(10.0 * 1.05 / 1.5)


def test_shutter_shading_leaves_the_dark_current_alone() -> None:
    """The shutter shades the light, and dark charge builds up whether it is open or not."""
    scene = frame_scene(
        instrument='gossi',
        seed=3,
        exposure_sec=1.0,
        noise={**quiet_noise(), 'dark_current_e_per_sec': 2.0e4},
        detector=zero_bias(),
        artifacts={'shutter_shading': {'probability': 1.0}},
    )
    img, _ = render_scene(scene)
    assert float(np.ptp(img)) == 0.0


# Quiet noise for each detector chain, so a rendered frame holds the light alone.
_QUIET_CCD = quiet_noise()
_QUIET_VIDICON = {'vidicon': {'read_noise_line_dn': 0.0, 'read_noise_pixel_dn': 0.0}}

# The shutter's two factors, which the vidicon camera's entry does not supply.
_SHUTTER = {'probability': 1.0, 'top_factor': 1.5, 'bottom_factor': 1.05}


def _lit_frame(
    instrument: str, noise: dict[str, Any], artifacts: dict[str, Any]
) -> tuple[NDArrayFloatType, dict[str, Any]]:
    """A quiet 64 by 64 frame filled by a lit body, rendered on ``instrument``."""
    scene = frame_scene(
        instrument=instrument,
        size=64,
        exposure_sec=0.15,
        bodies=[disc_body(32, 32, 300.0)],
        noise=noise,
        detector={'quantization': 'exact', **zero_bias()},
        artifacts=artifacts,
    )
    sky = (
        resolve_render_settings(scene).detector.calibrated_sky_if
        if instrument == 'vgiss_1_nac'
        else 0.0
    )
    image, truth = render_scene(scene)
    return image - sky, truth


@pytest.mark.parametrize(
    ('instrument', 'noise'),
    [('gossi', _QUIET_CCD), ('vgiss_1_nac', _QUIET_VIDICON)],
    ids=['ccd', 'vidicon'],
)
def test_each_chain_shades_the_last_line_by_the_factor_ratio(
    instrument: str, noise: dict[str, Any]
) -> None:
    """The last line keeps 1.05 / 1.5 of the light it has with the shutter shading off."""
    off, _ = _lit_frame(instrument, noise, {})
    on, _ = _lit_frame(instrument, noise, {'shutter_shading': _SHUTTER})
    ratio = on / off
    assert float(ratio[-1].mean() / ratio[0].mean()) == pytest.approx(0.7, abs=0.01)


@pytest.mark.parametrize(
    ('instrument', 'noise'),
    [('gossi', _QUIET_CCD), ('vgiss_1_nac', _QUIET_VIDICON)],
    ids=['ccd', 'vidicon'],
)
def test_each_chain_records_the_shutter_shading(instrument: str, noise: dict[str, Any]) -> None:
    """The frame truth records the shading's two factors."""
    _image, truth = _lit_frame(instrument, noise, {'shutter_shading': _SHUTTER})
    assert truth['artifacts']['shutter_shading'] == {
        'active': True,
        'top_factor': 1.5,
        'bottom_factor': 1.05,
    }


def test_frame_transfer_smear_adds_a_column_pedestal() -> None:
    """A bright column gains a full-column pedestal; a dark column stays dark."""
    electrons = np.zeros((_SIZE, _SIZE), dtype=np.float64)
    electrons[20:30, 32] = 1000.0
    apply_frame_transfer_smear(electrons, t_scrub_sec=0.012, t_transfer_sec=0.011, exposure_sec=0.1)
    assert float(electrons[0, 32]) > 0.0
    assert float(electrons[0, 5]) == pytest.approx(0.0)


def test_frame_transfer_smear_disabled_at_zero_transfer() -> None:
    """A zero scrub and transfer time is a no-op."""
    electrons = np.zeros((_SIZE, _SIZE), dtype=np.float64)
    electrons[20:30, 32] = 1000.0
    before = electrons.copy()
    apply_frame_transfer_smear(electrons, t_scrub_sec=0.0, t_transfer_sec=0.0, exposure_sec=0.1)
    assert np.array_equal(electrons, before)


def test_lorri_instrument_defaults_injects_frame_transfer_smear() -> None:
    """LORRI turns frame_transfer_smear on under instrument_defaults (15.7)."""
    dp = resolve_render_settings(
        {
            'instrument': 'nhlorri',
            'random_seed': 1,
            'size_v': 64,
            'size_u': 64,
            'exposure_sec': 0.1,
            'artifacts': {'instrument_defaults': True},
        }
    ).detector
    assert 'frame_transfer_smear' in dp.detector_modes
    assert dp.detector_modes['frame_transfer_smear']['t_transfer_sec'] == 0.01217


def test_lorri_floor_does_not_inject_frame_transfer_smear() -> None:
    """Without instrument_defaults LORRI carries no injected smear."""
    dp = resolve_render_settings(
        {'instrument': 'nhlorri', 'random_seed': 1, 'exposure_sec': 0.1}
    ).detector
    assert 'frame_transfer_smear' not in dp.detector_modes


def test_generic_instrument_defaults_injects_no_frame_transfer_smear() -> None:
    """The injection is LORRI-only: a generic instrument_defaults scene gets none."""
    dp = resolve_render_settings(
        {
            'instrument': 'generic',
            'random_seed': 1,
            'exposure_sec': 0.1,
            'artifacts': {'instrument_defaults': True},
        }
    ).detector
    assert 'frame_transfer_smear' not in dp.detector_modes


def test_generic_instrument_defaults_records_no_smear_truth() -> None:
    """A generic instrument_defaults render writes no frame_transfer_smear record."""
    _img, truth = render_scene(disc_scene('generic', artifacts={'instrument_defaults': True}))
    assert 'frame_transfer_smear' not in truth.get('artifacts', {})


def test_the_shutter_offset_keeps_each_columns_share_of_the_light() -> None:
    """Over 0.5 s, a column with no offset keeps its light and one with 0.25 s keeps half."""
    light = np.full((4, 2), 10.0, dtype=np.float64)
    apply_shutter_offset(light, integration_sec=0.5, offset_sec=np.array([0.0, 0.25]))
    assert light[0].tolist() == [10.0, 5.0]


def test_a_column_whose_offset_outlasts_the_integration_collects_no_light() -> None:
    """An offset longer than the integration time leaves the column dark, never negative."""
    light = np.full((4, 2), 10.0, dtype=np.float64)
    apply_shutter_offset(light, integration_sec=0.5, offset_sec=np.array([0.0, 0.75]))
    assert light[0].tolist() == [10.0, 0.0]


# A camera like the generic one whose shutter opens 0.0625 s late in every column, and
# the exposure it is commanded for.  Binary fractions keep the open time exact.
_SHUTTERED_CAMERA = 'shuttered_cam'
_SHUTTER_OFFSET_SEC = 0.0625
_SHUTTERED_EXPOSURE_SEC = 0.125


@pytest.fixture
def shuttered_camera(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A catalog holding a generic CCD whose shutter offset is 0.0625 s."""
    entry = keyed(
        _SHUTTERED_CAMERA,
        'base: generic\ndetector_id: generic\nnative_frame_size_px: 64\n'
        f'detector: {{shutter_offset_sec: [{_SHUTTER_OFFSET_SEC}]}}\n',
    )
    directory = catalog_dir_with(tmp_path, {'shuttered_cam.yaml': entry})
    monkeypatch.setattr(instrument_catalog, 'INSTRUMENT_CONFIG_DIR', directory)


def _quiet_frame(instrument: str, exposure_sec: float, **blocks: Any) -> dict[str, Any]:
    """A quiet 64 by 64 raw frame on ``instrument``, with the blocks given."""
    return frame_scene(
        instrument=instrument,
        size=_SIZE,
        exposure_sec=exposure_sec,
        noise=blocks.pop('noise', quiet_noise()),
        detector={'quantization': 'exact', **zero_bias()},
        **blocks,
    )


@pytest.mark.usefixtures('shuttered_camera')
def test_a_shuttered_camera_collects_light_for_the_exposure_less_its_offset() -> None:
    """A body and a star render as on a camera without an offset for the open time."""
    light = {'bodies': [disc_body(32, 32, 20)], 'stars': [star_entry(8.0, 52.0, 1.0)]}
    shuttered, _ = render_scene(_quiet_frame(_SHUTTERED_CAMERA, _SHUTTERED_EXPOSURE_SEC, **light))
    open_only, _ = render_scene(
        _quiet_frame('generic', _SHUTTERED_EXPOSURE_SEC - _SHUTTER_OFFSET_SEC, **light)
    )
    # The star reads many DN, so a star the shutter left unscaled would show here.
    assert float(open_only[:16, 44:].max()) > 50.0
    assert float(open_only[32, 32]) > 0.0
    assert np.array_equal(shuttered, open_only)


@pytest.mark.usefixtures('shuttered_camera')
def test_a_star_records_the_electrons_its_columns_shutter_delivered() -> None:
    """The star's recorded flux is half what it would be on the commanded exposure."""
    stars = {'stars': [star_entry(8.0, 52.0, 1.0)]}
    _, shuttered = render_scene(_quiet_frame(_SHUTTERED_CAMERA, _SHUTTERED_EXPOSURE_SEC, **stars))
    _, unshuttered = render_scene(_quiet_frame('generic', _SHUTTERED_EXPOSURE_SEC, **stars))
    full = float(unshuttered['star_info'][0]['total_flux'])
    share = (_SHUTTERED_EXPOSURE_SEC - _SHUTTER_OFFSET_SEC) / _SHUTTERED_EXPOSURE_SEC
    assert float(shuttered['star_info'][0]['total_flux']) == pytest.approx(full * share)


@pytest.mark.usefixtures('shuttered_camera')
def test_the_dark_current_collects_whether_the_shutter_is_open_or_not() -> None:
    """The dark charge of a shuttered camera is that of the whole exposure."""
    dark = {'noise': {**quiet_noise(), 'dark_current_e_per_sec': 4000.0}}
    shuttered, _ = render_scene(_quiet_frame(_SHUTTERED_CAMERA, _SHUTTERED_EXPOSURE_SEC, **dark))
    unshuttered, _ = render_scene(_quiet_frame('generic', _SHUTTERED_EXPOSURE_SEC, **dark))
    assert np.array_equal(shuttered, unshuttered)


def test_a_calibrated_cassini_frame_reads_the_same_if_at_a_short_exposure() -> None:
    """The calibration divides each column by its open time, as it collected light.

    A 10 ms frame opens for 7 to 7.5 ms across a full narrow angle frame, so any
    divisor on the commanded exposure would read the disc a quarter too dark.
    """

    def frame(exposure_sec: float) -> dict[str, Any]:
        return frame_scene(
            instrument='coiss_calib_nac',
            size=1024,
            exposure_sec=exposure_sec,
            noise=quiet_noise(),
            detector={'quantization': 'exact'},
            bodies=[disc_body(512, 512, 400)],
        )

    short, _ = render_scene(frame(0.01))
    long, _ = render_scene(frame(1.0))
    calibration = calibration_map(resolve_render_settings(frame(0.01)).detector, size_u=1024)
    assert calibration is not None
    one_dn_if = 1.0 / float(np.min(calibration.dn_per_if))
    assert float(np.max(np.abs(short - long))) <= one_dn_if


# A bright narrow angle frame: the disc reads thousands of DN in 20 ms, so the DN
# rounding is far below the shutter offset's 0.25 ms spread across the frame.  The
# columns and rows are those inside the disc.
_BRIGHT_DETECTOR = {
    'quantization': 'exact',
    'full_well_dn': 1.0e6,
    'saturation_dn': 1.0e7,
    # The surface scale follows the well only when the scene asks for a fraction of it.
    'signal_full_scale_frac': 0.5,
}
_DISC_COLUMNS = slice(130, 891)
_DISC_ROWS = slice(462, 562)


def _bright_disc_columns(instrument: str, exposure_sec: float) -> NDArrayFloatType:
    """The mean over the disc's rows of each disc column of a bright full frame."""
    scene = frame_scene(
        instrument=instrument,
        size=1024,
        exposure_sec=exposure_sec,
        noise=quiet_noise(),
        detector={**_BRIGHT_DETECTOR, **zero_bias()},
        bodies=[disc_body(512, 512, 400)],
    )
    image, _ = render_scene(scene)
    columns: NDArrayFloatType = image[_DISC_ROWS, _DISC_COLUMNS].mean(axis=0)
    return columns


def test_each_cassini_column_collects_light_for_the_exposure_less_its_own_offset() -> None:
    """The raw short to long ratio of every column is (short - offset) / (long - offset)."""
    short = _bright_disc_columns('coiss_nac', 0.02)
    long = _bright_disc_columns('coiss_nac', 0.5)
    scene = frame_scene(instrument='coiss_nac', size=1024, exposure_sec=0.02)
    offset = resolve_render_settings(scene).detector.shutter_offset_sec(1024)
    assert offset is not None
    expected = (0.02 - offset[_DISC_COLUMNS]) / (0.5 - offset[_DISC_COLUMNS])
    assert float(np.max(np.abs(short / long / expected - 1.0))) < 1.0e-3


def test_a_calibrated_cassini_frame_reads_the_same_in_every_column_at_any_exposure() -> None:
    """The calibration divides each column by its own open time, to a tenth of a percent.

    Dividing the 20 ms frame by the offset of the mirrored column leaves a 1.4% error at
    the disc's edge.
    """
    short = _bright_disc_columns('coiss_calib_nac', 0.02)
    long = _bright_disc_columns('coiss_calib_nac', 0.5)
    assert float(np.max(np.abs(short / long - 1.0))) < 1.0e-3
