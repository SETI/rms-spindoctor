import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import host_galileo
import numpy as np
import pytest
from filecache import FCPath
from oops.cadence import Cadence
from tests.config import REQUIRES_EXTERNAL_DATA, URL_GALILEO_SSI_IO_01
from tests.packaged_sections import packaged_camera
from tests.spindoctor.host_stand_ins import HostCall, host_snapshot, place_planets_without_kernels
from tests.spindoctor.inst.conftest import bare_observation, published_clock_counts
from tests.spindoctor.public_metadata_galileo_ssi import GALILEO_SSI_PUBLIC_METADATA

import spindoctor.obs.obs_inst_galileo_ssi as obstgossi
from spindoctor.config import DEFAULT_CONFIG
from spindoctor.obs.obs_inst_galileo_ssi import ObsGalileoSSI
from spindoctor.support.time import utc_to_et

# The marker is applied per test rather than module-wide: the tests of the star gate and
# of clock counts fetch nothing, so they run even where the external trees are absent.


def _star_obs(
    *,
    filter_name: str | None = 'CLEAR',
    texp: float = 1.0,
    gain: str = '10K',
    tlmfmt: str = 'HCM',
    **block_changes: Any,
) -> ObsGalileoSSI:
    """Build a bare observation carrying what the star limit reads.

    The label's ``GAIN_MODE_ID`` item gives the gain state, and its
    ``TELEMETRY_FORMAT_ID`` item HCM is a full-frame format.  The observation carries the
    packaged camera block, with any fields given in ``block_changes`` changed.
    """
    return bare_observation(
        ObsGalileoSSI,
        {'GAIN_MODE_ID': gain, 'TELEMETRY_FORMAT_ID': tlmfmt},
        subfields={} if filter_name is None else {'filter': filter_name},
        texp=texp,
        _config=DEFAULT_CONFIG,
        _camera_block=packaged_camera('galileo_ssi', **block_changes),
    )


@pytest.mark.parametrize(('gain', 'state'), [('400K', 0), ('100K', 1), ('40K', 2), ('10K', 3)])
def test_a_galileo_twin_states_the_gain_state_number_of_the_labels_gain_mode(
    gain: str, state: int
) -> None:
    """Each ``GAIN_MODE_ID`` maps to the gain state number of the ``gossi`` instrument."""
    assert _star_obs(gain=gain).twin_frame_settings().gain_state == state


def test_a_galileo_twin_states_no_gain_for_a_label_without_a_known_one() -> None:
    """A label whose gain mode is not one of the camera's leaves the gain state unstated."""
    assert _star_obs(gain='7K').twin_frame_settings().gain_state is None


def test_a_galileo_twin_states_the_labels_filter() -> None:
    """The label's filter is the twin's, spelled as the ``gossi`` filter table keys it."""
    assert _star_obs(filter_name='IR-7560').twin_frame_settings().filter_name == 'IR-7560'


def test_a_galileo_twin_states_no_filter_for_a_label_without_one() -> None:
    """A label that gives no filter leaves the twin's filter unstated."""
    assert _star_obs(filter_name=None).twin_frame_settings().filter_name is None


@REQUIRES_EXTERNAL_DATA
def test_galileo_ssi_basic() -> None:
    obs = obstgossi.ObsGalileoSSI.from_file(URL_GALILEO_SSI_IO_01)
    assert obs.midtime == -110923771.04177806


@pytest.mark.parametrize(('tlmfmt', 'expected'), [('HCM', 11.793), ('AI8', 13.604)])
def test_clear_one_second_limit_is_each_readout_modes_calibrated_value(
    tlmfmt: str, expected: float
) -> None:
    """At 1 s through CLEAR at 10K each readout mode reaches its own limit.

    2.385e8 e-/s over 38.7 e-/DN puts 6.16e6 DN/s in the image for a star of camera
    magnitude 0, so the dimmest visible star of a full frame at 10K, 297 DN, is at camera
    magnitude 10.79, and of a summed frame, 56 DN, at 12.60.
    """
    assert _star_obs(tlmfmt=tlmfmt).star_max_usable_vmag() == pytest.approx(expected, abs=0.001)


def test_the_color_term_is_the_camera_blocks() -> None:
    """The camera's color term is its block's measured -0.41."""
    assert _star_obs().star_color_term() == pytest.approx(-0.41)


def test_ten_times_the_exposure_deepens_the_limit_by_two_and_a_half_magnitudes() -> None:
    """The limit moves with the exposure by 2.5 log10 of its ratio."""
    deeper = _star_obs(texp=10.0).star_max_usable_vmag() - _star_obs().star_max_usable_vmag()
    assert deeper == pytest.approx(2.5, abs=1e-9)


def _star_limit_starting(utc: str) -> float:
    """Return the star limit of a frame whose exposure starts at a UTC time."""
    start = utc_to_et(utc)
    obs = _star_obs()
    obs.cadence = cast(Cadence, SimpleNamespace(time=(start, start + 1.0), midtime=start + 0.5))
    return obs.star_max_usable_vmag()


def test_a_frame_before_the_aperture_cover_came_off_reads_its_stars_dimmer() -> None:
    """A frame of 1990 sees stars 1.46 mag fainter than the same settings after the cover."""
    dimmer = _star_limit_starting('1990-11-30') - _star_limit_starting('1992-12-03')
    assert dimmer == pytest.approx(2.5 * math.log10(0.2606), abs=1e-9)


def test_a_frame_starting_at_the_aperture_cover_end_time_has_no_cover() -> None:
    """The end time is the first instant without the cover."""
    assert _star_limit_starting('1991-10-28') == _star_limit_starting('1992-12-03')


def test_a_frame_just_before_the_aperture_cover_end_time_has_the_cover() -> None:
    """A frame that starts a second before the end time is read through the cover."""
    assert _star_limit_starting('1991-10-27 23:59:59') < _star_limit_starting('1991-10-28')


def test_the_gain_item_selects_the_gain_state() -> None:
    """GAIN_MODE_ID 100K is the 100K state, whose 352.3 e-/DN dims a star against 10K's 38.7.

    A full frame at 100K also shows a star of 41.6 DN, against 297 DN at 10K.
    """
    shift = _star_obs(gain='100K').star_max_usable_vmag() - _star_obs().star_max_usable_vmag()
    assert shift == pytest.approx(-2.5 * math.log10((352.3 / 38.7) * (41.6 / 297.0)), abs=1e-9)


def test_a_filter_brightens_the_limit_by_its_magnitude_offset() -> None:
    """IR-9680 passes less sunlight than CLEAR; its offset brightens the limit."""
    shift = (
        _star_obs(filter_name='IR-9680').star_max_usable_vmag() - _star_obs().star_max_usable_vmag()
    )
    assert shift == pytest.approx(-5.77, abs=1e-9)


def test_a_non_positive_exposure_admits_no_star() -> None:
    """A zero-length exposure gets a limit of -inf."""
    assert _star_obs(texp=0.0).star_max_usable_vmag() == -math.inf


def test_a_filter_without_an_offset_is_refused() -> None:
    """A filter that the photometry table lacks appears in the error."""
    with pytest.raises(
        ValueError,
        match=r"star_photometry\.filter_mag_offset has no entry for the filter 'IR-1234'",
    ):
        _star_obs(filter_name='IR-1234').star_max_usable_vmag()


def test_a_label_without_a_filter_is_refused() -> None:
    """A host that does not give a filter gives the tables an empty one, which they lack."""
    with pytest.raises(ValueError, match=r"filter_mag_offset has no entry for the filter ''"):
        _star_obs(filter_name=None).star_max_usable_vmag()


def test_a_camera_block_without_star_photometry_is_refused() -> None:
    """The star limit reads the block's star photometry, so a block without it is refused."""
    with pytest.raises(ValueError, match=r'galileo_ssi\.star_photometry is not set'):
        _star_obs(star_photometry=None).star_max_usable_vmag()


def test_a_label_without_a_known_gain_state_is_refused() -> None:
    """A GAIN_MODE_ID item the camera lacks appears in the error."""
    with pytest.raises(
        ValueError, match="SSI label does not give a known gain state: GAIN_MODE_ID is '7K'"
    ):
        _star_obs(gain='7K').star_max_usable_vmag()


def test_a_label_without_a_known_telemetry_format_is_refused() -> None:
    """A TELEMETRY_FORMAT_ID item outside the camera's telemetry formats is refused."""
    with pytest.raises(
        ValueError,
        match="SSI label does not give a known telemetry format: TELEMETRY_FORMAT_ID is 'XYZ'",
    ):
        _star_obs(tlmfmt='XYZ').star_max_usable_vmag()


@pytest.mark.parametrize(('tlmfmt', 'expected'), [('HCM', 0.40), ('AI8', 0.40)])
def test_the_star_width_is_each_readout_modes_own(tlmfmt: str, expected: float) -> None:
    """The star PSF has the sigma of the frame's readout mode, in its own pixels."""
    assert _star_obs(tlmfmt=tlmfmt).star_psf_sigma() == pytest.approx(expected, abs=1e-12)


def _c0360361168r(metadata: dict[str, int]) -> ObsGalileoSSI:
    """Build a bare observation with C0360361168R's clock count and the given metadata.

    The host gives that image's count as ``03603611.68``: RIM 3603611 and MOD91 68.

    Parameters:
        metadata: The host's ``dict``, which holds the finer fields MOD10 and MOD8.

    Returns:
        The observation.
    """
    return bare_observation(
        ObsGalileoSSI,
        metadata,
        subfields={'filter': 'CLEAR', 'spacecraft_clock_start_count': '03603611.68'},
    )


def test_the_published_count_is_a_fractional_rim_count_with_no_stop() -> None:
    """The image's frame count is published in RIM counts, its finer fields a fraction.

    C0360361168R's frame count is RIM 3603611, MOD91 68, MOD10 2 and MOD8 4.  A Galileo
    label does not record a count at the end of the image, so the midtime and end counts are
    null.
    """
    obs = _c0360361168r({'MOD10': 2, 'MOD8': 4})
    start, midtime, end = published_clock_counts(obs)
    assert start == pytest.approx(3603611 + 68 / 91 + 2 / 910 + 4 / 7280, abs=1e-9)
    assert midtime is None
    assert end is None


def test_the_metadata_fixture_holds_the_keys_the_host_publishes() -> None:
    """The metadata chapter's Galileo fixture holds the host's keys, in the host's order.

    The chapter's staleness guard takes the Galileo facts from that fixture, so a fact the
    host gains has to reach the fixture, and through it the chapter.
    """
    public = _c0360361168r({'MOD10': 2, 'MOD8': 4}).get_public_metadata()
    assert list(public) == list(GALILEO_SSI_PUBLIC_METADATA)


def test_a_missing_finer_clock_field_publishes_no_count() -> None:
    """Without both of its finer fields, the frame count is not published."""
    obs = _c0360361168r({'MOD10': 2})
    assert published_clock_counts(obs)[0] is None


def test_an_image_with_no_filter_publishes_no_filters() -> None:
    """When no label gives the filter, no filter is published."""
    obs = bare_observation(ObsGalileoSSI, {}, subfields={})
    assert obs.get_public_metadata()['filters'] == []


def test_the_reader_asks_the_host_for_the_full_field_of_view(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reader hands the host the label and asks for the image's full field of view."""
    place_planets_without_kernels(monkeypatch)
    host = HostCall(host_snapshot(np.zeros((800, 800))))
    monkeypatch.setattr(host_galileo.GalileoSSI, 'from_file', host)
    ObsGalileoSSI.from_file(tmp_path / 'C0349673965R.IMG', label=tmp_path / 'C0349673965R.LBL')
    assert (host.args, host.kwargs) == (
        (FCPath(tmp_path / 'C0349673965R.LBL'),),
        {'full_fov': True},
    )


def test_a_galileo_ssi_label_is_beside_its_image_with_the_suffix_lbl() -> None:
    """A Galileo SSI image file's label has the image's name and the suffix .LBL."""
    image = FCPath('volume/data/C0368211900R.IMG')
    assert ObsGalileoSSI.label_files(image) == (FCPath('volume/data/C0368211900R.LBL'),)


def _cut_out_obs(label: dict[str, Any]) -> ObsGalileoSSI:
    """Build a bare 800 x 800 observation with the label items given."""
    return bare_observation(
        ObsGalileoSSI,
        label,
        _data_shape_vu=(800, 800),
        _extfov_margin_vu=(5, 5),
        _extdata=np.zeros((810, 810)),
    )


def test_the_window_mask_is_the_cut_out_window() -> None:
    """``{97, 1, 104, 800}`` is lines 97 to 200 of every sample: 104 rows of 800."""
    mask = _cut_out_obs({'CUT_OUT_WINDOW': [97, 1, 104, 800]}).extfov_window_mask()
    assert int(mask.sum()) == 104 * 800


def test_the_window_mask_counts_the_first_line_from_one() -> None:
    """Line 97 is array row 96, the window's first row."""
    mask = _cut_out_obs({'CUT_OUT_WINDOW': [97, 1, 104, 800]}).extfov_window_mask()
    assert mask[5 + 95 : 5 + 98, 5].tolist() == [False, True, True]


def test_a_label_without_a_window_gives_the_whole_frame() -> None:
    """A label with no ``CUT_OUT_WINDOW`` describes a whole frame."""
    mask = _cut_out_obs({}).extfov_window_mask()
    expected = np.zeros((810, 810), dtype=bool)
    expected[5:805, 5:805] = True
    assert np.array_equal(mask, expected)


def test_the_window_of_a_summed_frame_is_counted_in_its_400_array() -> None:
    """``{66, 113, 136, 208}`` on a 400 x 400 summed frame is a 136 x 208 block of that array.

    The label of a summed frame (``HIS``) still reads 800 lines of 800 samples, and its
    window's lines 66 to 201 and samples 113 to 320 are where the frame's data lie in the
    400 x 400 array.
    """
    obs = bare_observation(
        ObsGalileoSSI,
        {'CUT_OUT_WINDOW': [66, 113, 136, 208]},
        _data_shape_vu=(400, 400),
        _extfov_margin_vu=(5, 5),
        _extdata=np.zeros((410, 410)),
    )
    mask = obs.extfov_window_mask()
    assert int(mask.sum()) == 136 * 208
    assert mask[5 + 65, 5 + 112]
    assert not mask[5 + 64, 5 + 112]
    assert not mask[5 + 65, 5 + 111]
    assert mask[5 + 200, 5 + 319]
    assert not mask[5 + 201, 5 + 319]


@pytest.mark.parametrize(('height', 'expected'), [(400, (175, 175)), (800, (350, 350))])
def test_the_search_margin_of_a_summed_frame_is_half_that_of_a_full_one(
    height: int, expected: tuple[int, int]
) -> None:
    """A summed frame covers twice the angle per pixel, so it searches half the pixels."""
    assert packaged_camera('galileo_ssi').extfov_margin_for(height) == expected
