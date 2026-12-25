"""The simulated-instrument catalog: entries, units, downlink tables, and added cameras.

A camera added only as an entry in a copy of the packaged directory validates, resolves,
and renders.  The packaged catalog's entries point at navigator blocks that exist and set
the same units as those blocks.  Resolving an entry's navigator block fails if their
units differ or if the block doesn't set data_units.  The detector chain renders in the
entry's units.  The loader's refusals are checked in ``test_catalog_loader.py`` and
``test_catalog_refusals.py``, and the navigator's star values against the catalog in
``test_navigator_star_values.py``.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.spindoctor.sim.fictional_camera import (
    CAMERA_ENTRY,
    FICTIONAL_CAMERA,
    FICTIONAL_CAMERA_NAME,
    camera_config,
    camera_with,
    catalog_dir_with,
)
from tests.spindoctor.sim.scenes import frame_scene, settings_for, typed_scene

from spindoctor.config import DEFAULT_CONFIG
from spindoctor.config.sections_camera import CameraBlock
from spindoctor.schema import SchemaError
from spindoctor.sim.instruments import catalog as instrument_catalog
from spindoctor.sim.instruments import navigator_link
from spindoctor.sim.instruments.catalog import (
    GENERIC_INSTRUMENT,
    load_instrument_catalog,
    sim_instrument_names,
)
from spindoctor.sim.instruments.navigator_link import resolve_sim_inst_config
from spindoctor.sim.instruments.resolvers import (
    cataloged_binnings,
    resolve_calibrated_sky_if,
    resolve_data_units,
    resolve_detector_defaults_native,
    resolve_downlink_table,
    resolve_integration_sec,
    resolve_psf_kernel,
    resolve_readout_mode,
    resolve_sky_pixel_scale_arcsec,
    shutter_offset_profile,
)
from spindoctor.sim.instruments.schema import DownlinkTable, MoffatWing, parametric_decoded_dn
from spindoctor.sim.render.detector.sqrt_lut import LUTSqrt, LUTTabulated
from spindoctor.sim.render.driver import render_scene
from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.validate import validate_sim_params

# The Cassini star zero points (electrons per second for a V = 0 star through CL1+CL2)
# measured on real clear-filter star frames in 2026-11 (#1294, refitted for #1329): 1.90e8
# for the narrow angle camera and 1.92e7 for the wide angle camera, written to two digits.
# The narrow angle value counts a star's light within 8 px, and its kernel holds 96.55% of
# the light there, so the entry states 1.90e8 / 0.9655 (#1306).  The calibrated entries
# share their raw camera's value.
_MEASURED_CASSINI_ZERO_POINTS = {
    'coiss_nac': 1.97e8,
    'coiss_wac': 1.9e7,
    'coiss_calib_nac': 1.97e8,
    'coiss_calib_wac': 1.9e7,
}


@pytest.mark.parametrize(('instrument', 'zero_point'), _MEASURED_CASSINI_ZERO_POINTS.items())
def test_each_cassini_star_zero_point_is_its_measured_value(
    instrument: str, zero_point: float
) -> None:
    """Each Cassini entry draws its stars at the zero point measured on real stars."""
    star_flux = load_instrument_catalog().entry(instrument).star_flux
    assert star_flux.e_per_s_vmag0 == zero_point


def test_a_camera_that_states_no_extra_time_integrates_for_its_exposure() -> None:
    """A camera whose entry states no extra integration time collects for its exposure."""
    assert resolve_integration_sec(typed_scene({'random_seed': 0, 'exposure_sec': 2.0})) == 2.0


def test_a_frame_narrower_than_the_detector_takes_the_offset_at_its_center() -> None:
    """Two columns centered on a 5-sample detector sit at samples 1.5 and 2.5."""
    profile = shutter_offset_profile([0.0, 1.0], size_u=2, binning=1, native_size_px=5)
    assert profile.tolist() == [0.375, 0.625]


def test_a_binned_column_takes_the_offset_at_the_center_of_its_samples() -> None:
    """Columns binned by 2 on a 4-sample detector sit at samples 0.5 and 2.5."""
    profile = shutter_offset_profile([0.0, 3.0], size_u=2, binning=2, native_size_px=4)
    assert profile.tolist() == pytest.approx([0.5, 2.5])


def test_an_exposure_no_longer_than_the_shutter_offset_fails() -> None:
    """A Cassini scene whose exposure leaves some column no light is refused."""
    scene = frame_scene(size=32, exposure_sec=0.002)
    with pytest.raises(
        SimSceneValidationError,
        match=r'exposure_sec 0\.002 is not longer than the shutter offset of instrument '
        r"'coiss_nac'\. The offset reaches 0\.002684 s on this frame\. Part of the frame "
        r'would not collect any light\.',
    ):
        validate_sim_params(scene)


def test_a_frame_wider_than_the_detector_fails_with_a_shutter_offset() -> None:
    """A Cassini frame wider than the 1024 native samples is refused."""
    scene = frame_scene(size=(32, 1032), exposure_sec=1.0)
    with pytest.raises(
        SimSceneValidationError,
        match=r'size_u 1032 at binning 1 spans 1032 native pixels\. That is wider than the '
        r"1024 native pixels of instrument 'coiss_nac'\. The instrument's shutter offset is "
        r'known only across its detector\.',
    ):
        validate_sim_params(scene)


def test_changing_a_resolved_detector_leaves_the_catalog_unchanged() -> None:
    """A detector a resolver returns is a copy, its gain table included."""
    table = resolve_detector_defaults_native('coiss_nac').gain_e_per_dn_by_state
    assert table is not None
    table.clear()
    assert resolve_detector_defaults_native('coiss_nac').gain_e_per_dn_by_state != {}


def test_a_calibrated_sky_residual_comes_from_the_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An entry that states its own calibrated sky residual keeps it."""
    text = camera_config('base: generic\ndetector: {calibrated_sky_if: 7.0e-5}\n')
    monkeypatch.setattr(
        instrument_catalog, 'INSTRUMENT_CONFIG_DIR', catalog_dir_with(tmp_path, {'cam.yaml': text})
    )
    assert resolve_calibrated_sky_if('cam') == 7.0e-5


def _shipped_parametric_tables() -> list[DownlinkTable]:
    """Each distinct parametric downlink table in the packaged catalog."""
    catalog = load_instrument_catalog()
    tables: list[DownlinkTable] = []
    for name in sorted(catalog.entries):
        listed = catalog.entries[name].downlink_tables
        for table in [] if listed is None else listed.tables.values():
            if table.codes is not None and table not in tables:
                tables.append(table)
    return tables


# A table that keeps fractional DN, which no packaged table does.
_FRACTIONAL_TABLE = DownlinkTable(codes=4, linear_dn=0.1, quadratic_dn=0.0, whole_dn=False)


@pytest.mark.parametrize('table', [*_shipped_parametric_tables(), _FRACTIONAL_TABLE])
def test_the_load_check_decodes_a_parametric_table_as_the_renderer_does(
    table: DownlinkTable,
) -> None:
    """The load check's decoded levels are the levels the companding stage decodes to."""
    checked = np.unique(parametric_decoded_dn(table))
    curve = LUTSqrt(
        codes=table.codes or 0,
        linear_dn=table.linear_dn or 0.0,
        quadratic_dn=table.quadratic_dn or 0.0,
        whole_dn=bool(table.whole_dn),
    )
    np.testing.assert_array_equal(checked, curve.levels())


@pytest.mark.parametrize('instrument', [*sim_instrument_names(), GENERIC_INSTRUMENT])
def test_each_entry_names_a_navigator_block_that_exists(instrument: str) -> None:
    """Each entry's navigator section and detector point at a block of the packaged config."""
    block = resolve_sim_inst_config(DEFAULT_CONFIG, instrument)
    assert isinstance(block, CameraBlock)


def test_an_inherited_detector_under_another_section_is_caught(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An entry that changes its base's navigator section but inherits its detector fails."""
    text = camera_config('base: coiss_nac\nnavigator: {section: galileo_ssi}\n')
    monkeypatch.setattr(
        instrument_catalog, 'INSTRUMENT_CONFIG_DIR', catalog_dir_with(tmp_path, {'cam.yaml': text})
    )
    with pytest.raises(ValueError, match=r"references detector 'nac' in section 'galileo_ssi'"):
        resolve_sim_inst_config(DEFAULT_CONFIG, 'cam')


@pytest.mark.parametrize('instrument', [*sim_instrument_names(), GENERIC_INSTRUMENT])
def test_each_entry_states_the_units_its_navigator_block_reads(instrument: str) -> None:
    """Each entry's units are the units its navigator block sets."""
    navigator = load_instrument_catalog().entry(instrument).navigator
    block = DEFAULT_CONFIG.camera_block(navigator.section, navigator.detector)
    assert resolve_data_units(instrument) == block.data_units


@pytest.fixture
def calibrated_cam_on_raw_block(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Point the resolvers at a camera that renders I/F against the raw sim block."""
    text = camera_config(camera_with('data_units: raw_dn', 'data_units: calibrated_if'))
    monkeypatch.setattr(
        instrument_catalog, 'INSTRUMENT_CONFIG_DIR', catalog_dir_with(tmp_path, {'cam.yaml': text})
    )
    return 'cam'


def test_units_that_differ_from_the_navigator_block_fail(calibrated_cam_on_raw_block: str) -> None:
    """Resolving an entry's navigator block fails if their units differ."""
    message = (
        r'cam\.yaml: cam: data_units: the entry renders calibrated_if frames, but its '
        r'navigator block sim reads frames as raw_dn; the units must match$'
    )
    with pytest.raises(SchemaError, match=message):
        resolve_sim_inst_config(DEFAULT_CONFIG, calibrated_cam_on_raw_block)


def test_the_frame_units_follow_the_entry(
    calibrated_cam_on_raw_block: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The detector chain renders in the entry's units, not the navigator block's."""
    # The check refuses an entry whose units differ from its block's, so switch it off to
    # see which of the two the frame follows.
    monkeypatch.setattr(navigator_link, '_check_units_agree', lambda *_, **__: None)
    params = settings_for({'instrument': calibrated_cam_on_raw_block, 'random_seed': 42}).detector
    assert params.data_units == 'calibrated_if'


@pytest.fixture
def fictional_camera(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Point the resolvers at a catalog holding the fictional camera; return its name."""
    directory = catalog_dir_with(tmp_path, {f'{FICTIONAL_CAMERA_NAME}.yaml': FICTIONAL_CAMERA})
    monkeypatch.setattr(instrument_catalog, 'INSTRUMENT_CONFIG_DIR', directory)
    return FICTIONAL_CAMERA_NAME


def _fictional_scene(instrument: str) -> dict[str, Any]:
    """A binned, filtered, companded scene on the fictional camera."""
    return frame_scene(
        instrument=instrument,
        size=32,
        detector={
            'binning': 2,
            'filter': 'red',
            'gain_state': 2,
            'quantization': 'sqrt_lut',
            'downlink_table': 'stepped',
        },
        artifacts={'instrument_defaults': True},
    )


def test_a_camera_added_as_an_entry_validates_and_renders(fictional_camera: str) -> None:
    """A scene using the camera's filter, binning, gain, and table validates and renders."""
    scene = _fictional_scene(fictional_camera)
    validate_sim_params(scene)
    image, _ = render_scene(scene)
    assert image.shape == (32, 32)


def test_a_camera_added_as_an_entry_uses_its_gain_state(fictional_camera: str) -> None:
    """The scene's gain state 2 takes the entry's gain for that state, 2 e-/DN."""
    assert settings_for(_fictional_scene(fictional_camera)).detector.gain_e_per_dn == 2.0


def test_a_camera_added_as_an_entry_uses_its_detector_values(fictional_camera: str) -> None:
    """The bias, ADC ceiling, full well, signal scale, and loss rate are the entry's own.

    The entry's navigator block is the generic one, which sets a 4095 DN ceiling.
    """
    params = settings_for(_fictional_scene(fictional_camera)).detector
    assert (
        params.bias_dn,
        params.saturation_dn,
        params.full_well_dn,
        params.vidicon_dn_per_if,
        params.missing_data_rate,
    ) == (10.0, 5000.0, 4500.0, 0.25 * 4500.0, 0.125)


def test_a_camera_added_as_an_entry_scales_its_signal_by_the_filter(
    fictional_camera: str,
) -> None:
    """The scene's red filter sets the reference exposure from the entry's throughput.

    A signal of 1.0 fills the scaled well (20000 e- times the full-scale fraction) at
    the red filter's 5000 e-/s.
    """
    params = settings_for(_fictional_scene(fictional_camera)).detector
    expected = params.vidicon_dn_per_if / params.full_well_dn * 20000.0 / 5000.0
    assert params.exposure_ref_sec == pytest.approx(expected)


def test_a_camera_added_as_an_entry_decodes_through_its_named_table(fictional_camera: str) -> None:
    """The scene's downlink table is the tabulated one the entry lists."""
    curve = settings_for(_fictional_scene(fictional_camera)).detector.sqrt_lut
    assert curve == LUTTabulated(
        decoded_dn=(0.0, 10.0, 30.0, 70.0, 150.0, 310.0, 630.0, 1270.0, 4095.0)
    )


def test_changing_a_resolved_downlink_table_leaves_the_catalog_unchanged(
    fictional_camera: str,
) -> None:
    """A downlink table a resolver returns is a copy, its levels included."""
    table = resolve_downlink_table(fictional_camera, 'stepped')
    assert table is not None
    assert table.decoded_dn is not None
    table.decoded_dn.clear()
    again = resolve_downlink_table(fictional_camera, 'stepped')
    assert again is not None
    assert again.decoded_dn != []


def test_changing_a_resolved_readout_mode_leaves_the_catalog_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A readout mode a resolver returns is a copy, its gain table included."""
    text = camera_config(camera_with('  1: {}', '  1: {gain_e_per_dn_by_state: {0: 2.0}}'))
    monkeypatch.setattr(
        instrument_catalog, 'INSTRUMENT_CONFIG_DIR', catalog_dir_with(tmp_path, {'cam.yaml': text})
    )
    table = resolve_readout_mode('cam', 1).gain_e_per_dn_by_state
    assert table is not None
    table.clear()
    assert resolve_readout_mode('cam', 1).gain_e_per_dn_by_state == {0: 2.0}


def test_a_camera_added_as_an_entry_lists_its_readout_modes(fictional_camera: str) -> None:
    """The camera's binned readout mode is cataloged beside the unbinned one."""
    assert cataloged_binnings(fictional_camera) == (1, 2)


def test_a_camera_added_as_an_entry_states_why_a_mode_is_unavailable(fictional_camera: str) -> None:
    """If a scene asks for a mode the camera does not offer, it fails with the entry's reason."""
    scene = {**_fictional_scene(fictional_camera), 'artifacts': {'hot_pixels': {}}}
    with pytest.raises(SimSceneValidationError, match='the fictional camera has none'):
        validate_sim_params(scene)


@pytest.mark.parametrize(
    ('instrument', 'detector', 'mode', 'model'),
    [
        ('generic', None, 'beam_bend', 'ccd'),
        ('generic', {'detector_model': 'vidicon'}, 'fixed_pattern', 'vidicon'),
    ],
    ids=['instrument-model', 'scene-model'],
)
def test_a_scene_naming_a_mode_its_detector_chain_ignores_fails(
    instrument: str, detector: dict[str, Any] | None, mode: str, model: str
) -> None:
    """A scene may set a mode only when its detector model's chain applies it."""
    scene = frame_scene(instrument=instrument, size=32, artifacts={mode: {'probability': 1.0}})
    if detector is not None:
        scene['detector'] = detector
    with pytest.raises(
        SimSceneValidationError,
        match=rf"artifact mode '{mode}' renders only with the .* detector model\. "
        rf'This scene uses detector_model {model}\.',
    ):
        validate_sim_params(scene)


def test_instrument_defaults_turning_on_a_mode_the_chain_ignores_fails() -> None:
    """instrument_defaults may not turn on a mode the scene's own detector model ignores."""
    scene = frame_scene(
        instrument='nhlorri',
        size=32,
        detector={'detector_model': 'vidicon'},
        artifacts={'instrument_defaults': True},
    )
    with pytest.raises(
        SimSceneValidationError,
        match=r"instrument_defaults turns on artifact mode 'frame_transfer_smear'\. That "
        r'mode renders only with the ccd detector model\. This scene uses detector_model '
        r'vidicon\. Drop the group or the detector_model override\.',
    ):
        validate_sim_params(scene)


def test_the_default_artifact_refusal_reads_the_camera() -> None:
    """The refusal of a default mode follows the camera, so the camera row is marked."""
    scene = frame_scene(
        instrument='nhlorri',
        size=32,
        detector={'detector_model': 'vidicon'},
        artifacts={'instrument_defaults': True},
    )
    with pytest.raises(SimSceneValidationError, match='turns on artifact mode') as caught:
        validate_sim_params(scene)
    assert 'instrument' in caught.value.issues[0].reads


def test_instrument_defaults_without_detector_artifacts_skip_the_chain_check() -> None:
    """A group list without detector_artifacts turns on no mode, so no chain refuses one."""
    scene = frame_scene(
        instrument='nhlorri',
        size=32,
        detector={'detector_model': 'vidicon'},
        artifacts={'instrument_defaults': ['optics', 'noise', 'cosmic_rays']},
    )
    assert validate_sim_params(scene)['detector'] == {'detector_model': 'vidicon'}


def test_a_scene_naming_an_unlisted_downlink_table_fails() -> None:
    """A scene's downlink table must be one its camera lists."""
    scene = frame_scene(size=32, detector={'downlink_table': 'x'})
    with pytest.raises(SimSceneValidationError, match=r"Available tables: \['table_12_to_8'\]\."):
        validate_sim_params(scene)


def test_a_downlink_table_no_quantization_reads_fails() -> None:
    """A scene may set a downlink table only when its frame is companded."""
    scene = frame_scene(size=32, detector={'downlink_table': 'table_12_to_8'})
    with pytest.raises(
        SimSceneValidationError,
        match=r"detector\.downlink_table 'table_12_to_8' is ignored\. Only the sqrt_lut "
        r"quantization reads it\. This scene quantizes with 'exact'\. "
        r'Set detector\.quantization: sqrt_lut, or drop the key\.',
    ):
        validate_sim_params(scene)


def test_a_contour_step_the_quantization_ignores_fails() -> None:
    """A scene may set the contour step only when its quantization is contour_8bit."""
    scene = frame_scene(size=32, detector={'quantization': '8bit', 'contour_step': 4})
    with pytest.raises(
        SimSceneValidationError,
        match=r'detector\.contour_step 4 is ignored\. Only the contour_8bit quantization',
    ):
        validate_sim_params(scene)


def test_a_contour_step_below_one_fails() -> None:
    """A contour step of 0 would divide by it, so validation refuses it."""
    scene = frame_scene(size=32, detector={'quantization': 'contour_8bit', 'contour_step': 0})
    with pytest.raises(
        SimSceneValidationError,
        match=r'detector\.contour_step: expected an integer from 1 to 255, got 0',
    ):
        validate_sim_params(scene)


def test_a_contour_step_above_the_8bit_top_code_fails() -> None:
    """A step above 255 would posterize the 8-bit word to at most two levels."""
    scene = frame_scene(size=32, detector={'quantization': 'contour_8bit', 'contour_step': 256})
    with pytest.raises(
        SimSceneValidationError,
        match=r'detector\.contour_step: expected an integer from 1 to 255, got 256',
    ):
        validate_sim_params(scene)


def test_a_star_color_coefficient_beyond_two_fails() -> None:
    """A coefficient of 100 would overflow the flux of a star, so validation refuses it."""
    scene = frame_scene(size=32, detector={'star_color_mag_per_bv': 100.0})
    with pytest.raises(
        SimSceneValidationError,
        match=r'detector\.star_color_mag_per_bv: expected a number in \[-2, 2\], got 100',
    ):
        validate_sim_params(scene)


def test_a_downlink_table_companded_by_the_native_readout_mode_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no binning set, validation reads the native readout mode, as a render does."""
    text = FICTIONAL_CAMERA.replace('  1: {}\n', '  1: {quantization: sqrt_lut}\n')
    assert text != FICTIONAL_CAMERA
    directory = catalog_dir_with(tmp_path, {f'{FICTIONAL_CAMERA_NAME}.yaml': text})
    monkeypatch.setattr(instrument_catalog, 'INSTRUMENT_CONFIG_DIR', directory)
    scene = frame_scene(
        instrument=FICTIONAL_CAMERA_NAME, size=32, detector={'downlink_table': 'stepped'}
    )
    assert validate_sim_params(scene)['detector'] == {'downlink_table': 'stepped'}


@pytest.mark.parametrize(
    'table',
    [
        '{decoded_dn: [0.0, 100.0, 5000.0]}',
        '{codes: 256, linear_dn: 2.0, quadratic_dn: 0.1, whole_dn: true}',
    ],
    ids=['tabulated', 'parametric'],
)
def test_a_table_decoding_above_the_adc_ceiling_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, table: str
) -> None:
    """The validator refuses a table whose top value exceeds saturation_dn."""
    text = camera_config(
        CAMERA_ENTRY + f'downlink_tables:\n  default: high\n  tables:\n    high: {table}\n'
    )
    monkeypatch.setattr(
        instrument_catalog, 'INSTRUMENT_CONFIG_DIR', catalog_dir_with(tmp_path, {'cam.yaml': text})
    )
    scene = frame_scene(instrument='cam', size=32, detector={'quantization': 'sqrt_lut'})
    with pytest.raises(SimSceneValidationError, match=r'above the ADC ceiling'):
        validate_sim_params(scene)


def test_a_scene_ceiling_below_the_downlink_table_top_fails_validation() -> None:
    """A scene whose ceiling the camera's table decodes above is refused before a render."""
    scene = frame_scene(size=32, detector={'saturation_dn': 1000.0, 'quantization': 'sqrt_lut'})
    with pytest.raises(
        SimSceneValidationError,
        match=r'detector\.saturation_dn 1000: .*above the ADC ceiling',
    ):
        validate_sim_params(scene)


def test_a_missing_data_rate_above_one_fails() -> None:
    """The rate is a fraction of the pixels, so more than 1 is refused."""
    scene = frame_scene(size=32, detector={'missing_data_rate': 1.5})
    with pytest.raises(
        SimSceneValidationError,
        match=r'detector\.missing_data_rate: expected a number in \[0, 1\], got 1\.5',
    ):
        validate_sim_params(scene)


def test_a_zero_signal_full_scale_frac_fails() -> None:
    """A signal of 1.0 has to fill some of the well, so zero is refused."""
    scene = frame_scene(size=32, detector={'signal_full_scale_frac': 0.0})
    with pytest.raises(
        SimSceneValidationError,
        match=r'detector\.signal_full_scale_frac: expected a positive number',
    ):
        validate_sim_params(scene)


# The Galileo kernel's fit to 23 images of 15 stars on the 1992 Pleiades frames at 0.1 s or
# less (#1258): the core sigma and the wing fraction with their formal errors, and the
# wing's r0 and n, which the fit holds fixed.
_GOSSI_FIT_SIGMA_PX, _GOSSI_FIT_SIGMA_ERR_PX = 0.360, 0.001
_GOSSI_FIT_W, _GOSSI_FIT_W_ERR = 0.251, 0.003
_GOSSI_FIT_R0_PX, _GOSSI_FIT_N = 2.0, 5.0


def test_the_galileo_kernel_is_its_fit_to_real_stars() -> None:
    """The Galileo kernel holds the values fitted to real stars, within the fit's errors."""
    kernel = resolve_psf_kernel('gossi')
    assert kernel is not None
    assert kernel.sigma_v == pytest.approx(_GOSSI_FIT_SIGMA_PX, abs=_GOSSI_FIT_SIGMA_ERR_PX)
    assert kernel.sigma_u == pytest.approx(_GOSSI_FIT_SIGMA_PX, abs=_GOSSI_FIT_SIGMA_ERR_PX)
    assert kernel.w == pytest.approx(_GOSSI_FIT_W, abs=_GOSSI_FIT_W_ERR)
    assert kernel.wing == MoffatWing(form='moffat', r0=_GOSSI_FIT_R0_PX, n=_GOSSI_FIT_N)


_ARCSEC_PER_RAD = 180.0 / np.pi * 3600.0


# Each camera's plate scale from the published inputs, not from the catalog: the Cassini ISS
# instrument kernel's IFOV (6 and 60 microradian per pixel), the Galileo SSI kernel's pixel
# size over focal length, the LORRI kernel's IFOV, and the HORIZONTAL_PIXEL_FOV of the Voyager
# GEOMED labels (the frame the simulator renders), in degrees per pixel.
_PUBLISHED_PLATE_SCALE_ARCSEC = {
    'coiss_nac': 6e-6 * _ARCSEC_PER_RAD,
    'coiss_wac': 60e-6 * _ARCSEC_PER_RAD,
    'coiss_calib_nac': 6e-6 * _ARCSEC_PER_RAD,
    'coiss_calib_wac': 60e-6 * _ARCSEC_PER_RAD,
    'gossi': 15.24e-3 / 1501.039 * _ARCSEC_PER_RAD,
    'nhlorri': 4.963571e-6 * _ARCSEC_PER_RAD,
    'vgiss_1_nac': 4.4960e-4 * 3600.0,
    'vgiss_2_nac': 4.4930e-4 * 3600.0,
    'vgiss_1_wac': 3.3700e-3 * 3600.0,
    'vgiss_2_wac': 3.3640e-3 * 3600.0,
}


@pytest.mark.parametrize('name', sorted(_PUBLISHED_PLATE_SCALE_ARCSEC))
def test_each_camera_plate_scale_is_its_published_value(name: str) -> None:
    """A camera's plate scale matches the value its published instrument data gives."""
    published = _PUBLISHED_PLATE_SCALE_ARCSEC[name]
    assert resolve_sky_pixel_scale_arcsec(name) == pytest.approx(published, rel=1e-4)
