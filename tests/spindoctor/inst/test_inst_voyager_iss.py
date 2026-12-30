import math
from pathlib import Path

import host_voyager
import numpy as np
import pytest
from filecache import FCPath
from tests.config import REQUIRES_EXTERNAL_DATA, URL_VOYAGER_ISS_IO_01
from tests.packaged_sections import packaged_camera
from tests.spindoctor.host_stand_ins import HostCall, host_snapshot, place_planets_without_kernels
from tests.spindoctor.inst.conftest import (
    VicarLabelStandIn,
    bare_observation,
    published_clock_counts,
)

import spindoctor.obs.obs_inst_voyager_iss as obstvgiss
from spindoctor.config import DEFAULT_CONFIG
from spindoctor.obs.obs_inst_voyager_iss import ObsVoyagerISS, _if_data

# The marker is applied per test rather than module-wide: the tests of the I/F
# conversion, clock counts and the star gate fetch nothing, so they run even where the
# external trees are absent.

# A real LAB03 record (fixed format), captured from a holdings GEOMED image, with the
# gain state written in; the host keeps the VICAR header as ``header_dict``.
_LAB03 = 'NA CAMERA  EXP    5760.0 MSEC FILT 2(BLUE  )  {gain} GAIN  SCAN RATE  1:1  C'


def _star_obs(
    *,
    spacecraft: str = '2',
    detector: str = 'NAC',
    filter_name: str | None = 'CLEAR',
    texp: float = 1.0,
    gain: str = 'LO',
) -> ObsVoyagerISS:
    """Build a bare observation carrying what the star limit reads."""
    return bare_observation(
        ObsVoyagerISS,
        {},
        subfields={
            'header_dict': VicarLabelStandIn(LAB03=_LAB03.format(gain=gain)),
            **({} if filter_name is None else {'filter': filter_name}),
        },
        spacecraft=int(spacecraft),
        detector=detector,
        texp=texp,
        _config=DEFAULT_CONFIG,
        _camera_block=packaged_camera('voyager_iss', f'vgiss_{spacecraft}_{detector.lower()}'),
    )


@REQUIRES_EXTERNAL_DATA
def test_voyager_iss_basic() -> None:
    obs = obstvgiss.ObsVoyagerISS.from_file(URL_VOYAGER_ISS_IO_01)
    assert obs.midtime == -646429822.8760977


@REQUIRES_EXTERNAL_DATA
def test_voyager_iss_metadata_spacecraft_lid() -> None:
    """Public metadata derives the instrument-host LID from the host's spacecraft."""
    obs = obstvgiss.ObsVoyagerISS.from_file(URL_VOYAGER_ISS_IO_01)
    meta = obs.get_public_metadata()
    # The IO test image is a Voyager 2 frame.
    assert meta['instrument_host_lid'].endswith('spacecraft.vg2')


def test_the_data_are_scaled_to_if_by_the_hosts_factor() -> None:
    """The data are multiplied by the host's ``if_scale``, and by nothing else."""
    data = np.array([[100, 200]], dtype=np.uint8)
    if_data = _if_data(data, {'if_scale': 0.0003345, 'spacecraft': 1, 'planet': 'SATURN'})
    assert if_data == pytest.approx(np.array([[0.03345, 0.0669]]), rel=1e-12)


def test_an_image_with_no_if_factor_is_refused() -> None:
    """A product for which no label read by the host gives an I/F factor is refused."""
    data = np.array([[100]], dtype=np.uint8)
    with pytest.raises(ValueError, match='no label of the image gives an I/F factor'):
        _if_data(data, {'spacecraft': 2, 'planet': 'JUPITER'})


def test_the_spacecraft_digit_is_the_hosts_spacecraft() -> None:
    """The spacecraft digit is the host's ``spacecraft`` subfield, as text."""
    obs = object.__new__(ObsVoyagerISS)
    obs.spacecraft = 1
    assert obs.spacecraft_digit == '1'


@pytest.mark.parametrize(
    ('spacecraft', 'detector', 'expected'),
    [('1', 'NAC', 9.122), ('1', 'WAC', 6.837), ('2', 'NAC', 9.594), ('2', 'WAC', 7.391)],
)
def test_clear_one_second_limit_is_each_cameras_calibrated_value(
    spacecraft: str, detector: str, expected: float
) -> None:
    """At 1 s through CLEAR at low gain each camera reaches its own limit.

    Each is 2.5 log10 of the camera's V = 0 rate over its dimmest visible DN, plus 2 mag:
    6.98e4 / 64 for the Voyager 2 narrow-angle camera, for example.
    """
    obs = _star_obs(spacecraft=spacecraft, detector=detector)
    assert obs.star_max_usable_vmag() == pytest.approx(expected, abs=0.001)


def test_ten_times_the_exposure_deepens_the_limit_by_two_and_a_half_magnitudes() -> None:
    """The limit moves with the exposure by 2.5 log10 of its ratio."""
    deeper = _star_obs(texp=10.0).star_max_usable_vmag() - _star_obs().star_max_usable_vmag()
    assert deeper == pytest.approx(2.5, abs=1e-9)


def test_high_gain_deepens_the_limit_by_its_dn_factor() -> None:
    """At high gain a Voyager 2 narrow-angle star puts 4.24 times the DN in the image."""
    shift = _star_obs(gain='HI').star_max_usable_vmag() - _star_obs().star_max_usable_vmag()
    assert shift == pytest.approx(2.5 * math.log10(4.24), abs=1e-9)


def test_a_filter_brightens_the_limit_by_its_magnitude_offset() -> None:
    """UV passes less light than CLEAR; its offset brightens the limit."""
    shift = _star_obs(filter_name='UV').star_max_usable_vmag() - _star_obs().star_max_usable_vmag()
    assert shift == pytest.approx(-3.98, abs=1e-9)


def test_a_non_positive_exposure_admits_no_star() -> None:
    """A zero-length exposure gets a limit of -inf."""
    assert _star_obs(texp=0.0).star_max_usable_vmag() == -math.inf


def test_a_filter_the_camera_lacks_is_refused() -> None:
    """The narrow-angle camera lacks a SODIUM filter; the error gives the block and filter."""
    with pytest.raises(
        ValueError,
        match=(
            r'voyager_iss\.vgiss_2_nac\.star_photometry\.filter_mag_offset has no entry for the '
            r"filter 'SODIUM'"
        ),
    ):
        _star_obs(filter_name='SODIUM').star_max_usable_vmag()


def test_a_label_without_a_filter_is_refused() -> None:
    """A host that does not give a filter gives the tables an empty one, which they lack."""
    with pytest.raises(ValueError, match=r"filter_mag_offset has no entry for the filter ''"):
        _star_obs(filter_name=None).star_max_usable_vmag()


def test_a_label_without_a_gain_state_is_refused() -> None:
    """The limit needs the gain state, so a LAB03 record without one is refused."""
    with pytest.raises(ValueError, match='NAC label does not give a gain state in LAB03'):
        _star_obs(gain='XX').star_max_usable_vmag()


@pytest.mark.parametrize(
    ('spacecraft', 'detector', 'expected'),
    [('1', 'NAC', 1.1), ('1', 'WAC', 1.2), ('2', 'NAC', 1.2), ('2', 'WAC', 1.1)],
)
def test_the_star_width_is_each_cameras_own(
    spacecraft: str, detector: str, expected: float
) -> None:
    """Each camera's star PSF has the sigma of its own entry."""
    obs = _star_obs(spacecraft=spacecraft, detector=detector)
    assert obs.star_psf_sigma() == pytest.approx(expected, abs=1e-12)


def test_a_block_without_a_color_term_sees_v() -> None:
    """A camera block that leaves out ``color_term`` has a color term of zero."""
    assert _star_obs(spacecraft='2', detector='NAC').star_color_term() == 0.0


@REQUIRES_EXTERNAL_DATA
def test_voyager_iss_reports_spacecraft_digit() -> None:
    """The spacecraft digit comes from the host."""
    obs = obstvgiss.ObsVoyagerISS.from_file(URL_VOYAGER_ISS_IO_01)
    assert obs.spacecraft_digit == '2'


def test_the_published_counts_are_fractional_leading_units_with_no_midtime() -> None:
    """The host's counts are published in the clock's leading units, with no midtime.

    C1480500_GEOMED's label counts, 14804:59:784 and 14805:00:001, cross a leading
    unit.  A frame is 1/60 of a leading unit, and a line, counted from 1, is 1/800 of a
    frame.  The stop count is the readout frame's, so the two do not bracket the
    exposure.
    """
    obs = bare_observation(
        ObsVoyagerISS,
        {},
        spacecraft=1,
        detector='WAC',
        subfields={
            'filter': 'CLEAR',
            'spacecraft_clock_start_count': '14804:59:784',
            'spacecraft_clock_stop_count': '14805:00:001',
        },
    )
    start, midtime, end = published_clock_counts(obs)
    assert start == pytest.approx(14804 + 59 / 60 + (784 - 1) / (60 * 800), abs=1e-9)
    assert midtime is None
    assert end == pytest.approx(14805.0, abs=1e-9)


def test_an_image_read_without_its_label_publishes_no_start_count() -> None:
    """The VICAR header gives only the stop count, so without the label there is no start."""
    obs = bare_observation(
        ObsVoyagerISS,
        {},
        spacecraft=1,
        detector='WAC',
        subfields={'filter': 'CLEAR', 'spacecraft_clock_stop_count': '14805:00:001'},
    )
    assert published_clock_counts(obs) == [None, None, pytest.approx(14805.0, abs=1e-9)]


def test_an_image_with_no_filter_publishes_no_filters() -> None:
    """When no label gives the filter, no filter is published."""
    obs = bare_observation(ObsVoyagerISS, {}, spacecraft=2, detector='NAC', subfields={})
    assert obs.get_public_metadata()['filters'] == []


@REQUIRES_EXTERNAL_DATA
def test_voyager_iss_metadata_clock_counts_are_the_pds3_labels() -> None:
    """The published clock counts are those of the PDS3 label beside the image.

    The IO test image's PDS3 label gives 20621:32:798 and 20621:33:001.  The VICAR
    header gives the stop count alone, so the start count comes from the host's read of
    the label.
    """
    obs = obstvgiss.ObsVoyagerISS.from_file(URL_VOYAGER_ISS_IO_01)
    meta = obs.get_public_metadata()
    counts = [meta[key] for key in ('start_time_sclk', 'midtime_sclk', 'end_time_sclk')]
    assert counts == [
        pytest.approx(20621 + 32 / 60 + (798 - 1) / (60 * 800), abs=1e-9),
        None,
        pytest.approx(20621 + 33 / 60, abs=1e-9),
    ]


def test_the_reader_scales_the_hosts_image_by_its_factor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reader hands the host the label, and scales the image returned by the host."""
    place_planets_without_kernels(monkeypatch)
    raw = np.full((1000, 1000), 200, dtype=np.uint8)
    snapshot = host_snapshot(raw, if_scale=0.0003345, spacecraft=1, planet='SATURN', detector='NAC')
    host = HostCall(snapshot)
    monkeypatch.setattr(host_voyager.VoyagerISS, 'from_file', host)
    label = tmp_path / 'C3421729_GEOMED.LBL'
    obs = ObsVoyagerISS.from_file(tmp_path / 'C3421729_GEOMED.IMG', label=label)
    assert (host.args, host.kwargs) == ((FCPath(label),), {})
    assert float(obs.data[0, 0]) == pytest.approx(0.0669, rel=1e-12)


def test_the_frames_pixels_are_on_a_linear_scale_as_they_are(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A camera that does not encode its pixels returns its raw pixels as its linear data."""
    place_planets_without_kernels(monkeypatch)
    raw = np.full((1000, 1000), 200, dtype=np.uint8)
    snapshot = host_snapshot(raw, if_scale=0.0003345, spacecraft=1, planet='SATURN', detector='NAC')
    monkeypatch.setattr(host_voyager.VoyagerISS, 'from_file', HostCall(snapshot))
    obs = ObsVoyagerISS.from_file(tmp_path / 'C3421729_GEOMED.IMG')
    np.testing.assert_array_equal(obs.linear_data(), obs.data)


def test_a_voyager_iss_label_is_beside_its_image_with_the_suffix_lbl() -> None:
    """A Voyager ISS image file's label has the image's name and the suffix .LBL."""
    image = FCPath('volume/data/C2783018_GEOMED.IMG')
    assert ObsVoyagerISS.label_files(image) == (FCPath('volume/data/C2783018_GEOMED.LBL'),)


def test_a_twin_states_the_frames_filter() -> None:
    """A twin of a Voyager frame states the label's filter."""
    assert _star_obs(filter_name='BLUE').twin_frame_settings().filter_name == 'BLUE'
