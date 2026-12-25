import math
from pathlib import Path

import host_new_horizons
import numpy as np
import numpy.typing as npt
import pytest
from filecache import FCPath
from tests.config import REQUIRES_EXTERNAL_DATA, URL_NEWHORIZONS_LORRI_CHARON_01
from tests.packaged_sections import packaged_camera
from tests.spindoctor.host_stand_ins import HostCall, host_snapshot, place_planets_without_kernels
from tests.spindoctor.inst.conftest import bare_observation, published_clock_counts

import spindoctor.obs.obs_inst_newhorizons_lorri as obstnhlorri
from spindoctor.config import DEFAULT_CONFIG
from spindoctor.obs.obs_inst_newhorizons_lorri import ObsNewHorizonsLORRI, _published_sclk

# The marker is applied per test rather than module-wide: the tests of the star gate and
# of clock counts fetch nothing, so they run even where the external trees are absent.


def _star_obs(*, rows: int = 1024, texp: float = 1.0) -> ObsNewHorizonsLORRI:
    """Build a bare observation carrying what the star limit reads."""
    return bare_observation(
        ObsNewHorizonsLORRI,
        {},
        texp=texp,
        _data_shape_vu=(rows, rows),
        _config=DEFAULT_CONFIG,
        _camera_block=packaged_camera('newhorizons_lorri'),
    )


@REQUIRES_EXTERNAL_DATA
def test_newhorizons_lorri_basic() -> None:
    obs = obstnhlorri.ObsNewHorizonsLORRI.from_file(URL_NEWHORIZONS_LORRI_CHARON_01)
    assert obs.midtime == 490113790.9641424


@pytest.mark.parametrize(('rows', 'expected'), [(1024, 14.264), (256, 15.057)])
def test_one_second_limit_is_each_binning_modes_calibrated_value(
    rows: int, expected: float
) -> None:
    """At 1 s each binning mode reaches its own limit.

    4.883e8 e-/s over 21.0 e-/DN puts 2.33e7 DN/s in an unbinned frame for a star of
    camera magnitude 0, so the dimmest visible star, 115 DN, is at camera magnitude 13.26;
    a binned frame reads 19.4 e-/DN and 60 DN.
    """
    assert _star_obs(rows=rows).star_max_usable_vmag() == pytest.approx(expected, abs=0.001)


def test_the_color_term_is_the_camera_blocks() -> None:
    """The camera's color term is its block's measured -0.57."""
    assert _star_obs().star_color_term() == pytest.approx(-0.57)


def test_ten_times_the_exposure_deepens_the_limit_by_two_and_a_half_magnitudes() -> None:
    """The limit moves with the exposure by 2.5 log10 of its ratio."""
    deeper = _star_obs(texp=10.0).star_max_usable_vmag() - _star_obs().star_max_usable_vmag()
    assert deeper == pytest.approx(2.5, abs=1e-9)


def test_a_non_positive_exposure_admits_no_star() -> None:
    """A zero-length exposure gets a limit of -inf."""
    assert _star_obs(texp=0.0).star_max_usable_vmag() == -math.inf


def test_a_row_count_of_no_binning_mode_is_refused() -> None:
    """A frame of neither 1024 nor 256 rows gives its row count in the error."""
    with pytest.raises(
        ValueError, match='LORRI frame has 512 rows; a binning mode needs 1024 or 256'
    ):
        _star_obs(rows=512).star_max_usable_vmag()


@pytest.mark.parametrize(('rows', 'expected'), [(1024, 0.9), (256, 0.45)])
def test_the_star_width_is_each_binning_modes_own(rows: int, expected: float) -> None:
    """The star PSF has the sigma of the frame's binning mode, in its own pixels."""
    assert _star_obs(rows=rows).star_psf_sigma() == pytest.approx(expected, abs=1e-12)


def test_the_published_counts_are_fractional_seconds_and_their_exact_mean() -> None:
    """The host's counts are published as clock seconds, and their mean as the midtime.

    lor_0003104398's one-second exposure crosses a second: its label counts are
    0003104396:49000 and 0003104397:49000, in ticks of 1/50000 second.
    """
    obs = bare_observation(
        ObsNewHorizonsLORRI,
        {},
        subfields={
            'spacecraft_clock_start_count': '0003104396:49000',
            'spacecraft_clock_stop_count': '0003104397:49000',
        },
    )
    start, midtime, end = published_clock_counts(obs)
    assert start == pytest.approx(3104396.98, abs=1e-9)
    assert midtime == pytest.approx(3104397.48, abs=1e-9)
    assert end == pytest.approx(3104397.98, abs=1e-9)


def test_the_midtime_count_is_the_float_nearest_the_exact_mean() -> None:
    """The midtime count is the float nearest the exact mean of the two counts.

    lor_0019683105's label counts, 0019683104:48900 and 0019683104:49000, are
    19683104.978 and 19683104.98 seconds.  The mean of the two floats nearest them is
    one unit in the last place above 19683104.979.
    """
    counts = _published_sclk('0019683104:48900', '0019683104:49000')
    assert counts['midtime_sclk'] == 19683104.979


@REQUIRES_EXTERNAL_DATA
def test_newhorizons_lorri_metadata_clock_counts_are_the_pds3_labels() -> None:
    """The published clock counts are those of the PDS3 label beside the FITS image.

    The Charon test image's PDS3 label gives 0299147640:41500 and 0299147640:49000.
    """
    obs = obstnhlorri.ObsNewHorizonsLORRI.from_file(URL_NEWHORIZONS_LORRI_CHARON_01)
    meta = obs.get_public_metadata()
    counts = [meta[key] for key in ('start_time_sclk', 'midtime_sclk', 'end_time_sclk')]
    assert counts == pytest.approx([299147640.83, 299147640.905, 299147640.98], abs=1e-9)


def test_the_reader_hands_the_host_the_label_and_nothing_else(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reader hands the host the label alone, and in particular no calibration option."""
    place_planets_without_kernels(monkeypatch)
    host = HostCall(host_snapshot(np.zeros((256, 256))))
    monkeypatch.setattr(host_new_horizons.NewHorizonsLORRI, 'from_file', host)
    label = tmp_path / 'lor_0299147641_0x630_sci.lbl'
    ObsNewHorizonsLORRI.from_file(tmp_path / 'lor_0299147641_0x630_sci.fit', label=label)
    assert (host.args, host.kwargs) == ((FCPath(label),), {})


def test_the_reader_keeps_the_hosts_pixels_in_dn(monkeypatch: pytest.MonkeyPatch) -> None:
    """The pixels the reader publishes are the host's, unscaled."""
    place_planets_without_kernels(monkeypatch)
    data = np.arange(1.0, 256 * 256 + 1.0).reshape(256, 256)
    monkeypatch.setattr(
        host_new_horizons.NewHorizonsLORRI, 'from_file', HostCall(host_snapshot(data.copy()))
    )
    obs = ObsNewHorizonsLORRI.from_file('lor_0299147641_0x630_sci.fit', label='label.lbl')
    assert np.array_equal(obs.data, data)


def test_a_new_horizons_lorri_label_is_beside_its_image_with_the_suffix_lbl() -> None:
    """A New Horizons LORRI image file's label has the image's name and the suffix .lbl."""
    image = FCPath('volume/data/lor_0299147641_0x630_sci.fit')
    assert ObsNewHorizonsLORRI.label_files(image) == (
        FCPath('volume/data/lor_0299147641_0x630_sci.lbl'),
    )


def _windowed_obs(windows: list[tuple[int, int, int, int]]) -> ObsNewHorizonsLORRI:
    """Build a bare 1024 x 1024 observation whose header lists the windows.

    Parameters:
        windows: Each window as ``(WINX, WINY, WINW, WINH)``, in header order.
    """
    header: dict[str, int] = {}
    for index, (x, y, w, h) in enumerate(windows):
        header |= {f'WINX_{index:03d}': x, f'WINY_{index:03d}': y}
        header |= {f'WINW_{index:03d}': w, f'WINH_{index:03d}': h}
    return bare_observation(
        ObsNewHorizonsLORRI,
        header,
        _data_shape_vu=(1024, 1024),
        _extfov_margin_vu=(8, 8),
        _extdata=np.zeros((1040, 1040)),
    )


_PLUTO_WINDOWS = [(0, 0, 34, 1), (386, 0, 245, 1024), (1024, 0, 4, 1024)]
"""The windows of ``lor_0293546183_0x630_sci``: housekeeping, science, off the array."""


def test_the_window_mask_is_the_science_window_alone() -> None:
    """The windows on the array give 245 columns of every row, in the extended frame."""
    mask = _windowed_obs(_PLUTO_WINDOWS).extfov_window_mask()
    assert int(mask.sum()) == 245 * 1024


def test_the_window_mask_places_the_science_window_by_its_first_column() -> None:
    """Column 386 of the array is the first column of the window."""
    mask = _windowed_obs(_PLUTO_WINDOWS).extfov_window_mask()
    assert mask[8 + 500, 8 + 385 : 8 + 388].tolist() == [False, True, True]


def test_the_window_mask_leaves_out_the_housekeeping_header() -> None:
    """The 34-pixel header in row 0 is not a window when no science window shares row 0."""
    mask = _windowed_obs(_PLUTO_WINDOWS).extfov_window_mask()
    assert not mask[8, 8 + 10]


def _whole_frame_mask() -> npt.NDArray[np.bool_]:
    """Return the window mask of a whole frame: the 1024 x 1024 sensor inside its margin."""
    expected = np.zeros((1040, 1040), dtype=bool)
    expected[8:1032, 8:1032] = True
    return expected


def test_a_header_without_windows_gives_the_whole_frame() -> None:
    """A frame whose header has no window is whole."""
    mask = _windowed_obs([]).extfov_window_mask()
    assert np.array_equal(mask, _whole_frame_mask())


def test_a_full_frame_entry_among_partial_windows_gives_the_whole_frame() -> None:
    """A zero-height entry marks a full-frame read, so a sub-window listed beside it is moot."""
    windows = [(0, 0, 34, 1), (0, 0, 1028, 0), (287, 287, 450, 450)]
    mask = _windowed_obs(windows).extfov_window_mask()
    assert np.array_equal(mask, _whole_frame_mask())
