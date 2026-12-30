"""Tests for the Titan limb measurement in ``util/titan_haze/limb_wedge_cassini.py``.

The tool lives outside the importable package, so it is loaded from its path.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from spindoctor.sim.instruments.passbands import solar_weighted_passband

_TOOL_PATH = Path(__file__).resolve().parents[2] / 'util' / 'titan_haze' / 'limb_wedge_cassini.py'
_MODULE_NAME = 'titan_haze_limb_wedge_cassini'


def _load_tool() -> ModuleType:
    """Load ``util/titan_haze/limb_wedge_cassini.py`` as a uniquely named module.

    The module is registered before it runs, because its dataclasses look their module
    up by name.
    """
    if _MODULE_NAME in sys.modules:
        return sys.modules[_MODULE_NAME]
    spec = importlib.util.spec_from_file_location(_MODULE_NAME, _TOOL_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[_MODULE_NAME] = module
    spec.loader.exec_module(module)
    return module


_TOOL = _load_tool()

# A synthetic frame: 200 px square, Titan's center at a pixel corner in the middle, and a
# scale that puts the solid radius at 50 px.
_SIZE = 200
_CENTER_VU = (100.0, 100.0)
_KM_PER_PX = _TOOL.TITAN_MEAN_RADIUS_KM / 50.0


def _radius_px() -> np.ndarray:
    """The distance of each synthetic pixel's center from Titan's center, px."""
    v, u = np.indices((_SIZE, _SIZE), dtype=np.float64)
    radius: np.ndarray = np.hypot(v + 0.5 - _CENTER_VU[0], u + 0.5 - _CENTER_VU[1])
    return radius


def _view(image: np.ndarray) -> object:
    """A synthetic frame with the Sun toward ``+u``."""
    return _TOOL.FrameView(image=image, center_vu=_CENTER_VU, sunward_rad=0.0, km_per_px=_KM_PER_PX)


def test_radial_profile_reads_only_its_own_side() -> None:
    """A wedge toward ``-u`` averages only pixels on the ``-u`` side of the center."""
    u = np.indices((_SIZE, _SIZE), dtype=np.float64)[1]
    image = np.where(u + 0.5 < _CENTER_VU[1], 2.0, 1.0)
    _, profile = _TOOL.radial_profile(_view(image), toward_rad=math.pi)
    assert np.all(profile == 2.0)


def test_radial_profile_altitudes_are_bin_centers() -> None:
    """Each bin's altitude is its center radius in km less the solid radius."""
    altitude_km, _ = _TOOL.radial_profile(_view(np.ones((_SIZE, _SIZE))), toward_rad=0.0)
    bin_index = (altitude_km + _TOOL.TITAN_MEAN_RADIUS_KM) / (_TOOL.BIN_PX * _KM_PER_PX) - 0.5
    assert np.allclose(bin_index, np.round(bin_index))


def test_half_max_altitude_interpolates_outward_of_the_peak() -> None:
    """Half of a peak of 4 falls between the bins at 30 and 40 km, which hold 3 and 1."""
    altitude_km = np.array([0.0, 10.0, 20.0, 30.0, 40.0, 50.0])
    profile = np.array([0.0, 2.0, 4.0, 3.0, 1.0, 0.5])
    assert _TOOL.half_max_altitude(altitude_km, profile) == pytest.approx(35.0)


def test_half_max_altitude_refuses_a_profile_that_ends_first() -> None:
    """A profile that rises to its last bin never falls to half its peak."""
    altitude_km = np.array([0.0, 10.0, 20.0])
    profile = np.array([1.0, 2.0, 3.0])
    with pytest.raises(_TOOL.MeasurementRefusedError, match='ends before it falls to half'):
        _TOOL.half_max_altitude(altitude_km, profile)


def test_half_max_altitude_takes_a_last_bin_at_exactly_half() -> None:
    """A last bin holding exactly half the peak is the crossing, at its own altitude."""
    altitude_km = np.array([0.0, 10.0, 20.0])
    profile = np.array([4.0, 3.0, 2.0])
    assert _TOOL.half_max_altitude(altitude_km, profile) == pytest.approx(20.0)


def test_measure_limb_finds_the_half_max_of_a_ring() -> None:
    """A Gaussian ring 10 px above the limb falls to half its peak sqrt(ln 2) widths
    outside its center."""
    width_px = 4.0
    image = np.exp(-(((_radius_px() - 60.0) / width_px) ** 2))
    measures = _TOOL.measure_limb(_view(image))
    expected_km = (10.0 + width_px * math.sqrt(math.log(2.0))) * _KM_PER_PX
    assert measures.half_max_km == pytest.approx(expected_km, abs=_TOOL.BIN_PX * _KM_PER_PX)


def test_measure_limb_takes_the_anti_sunward_peak_above_the_limb() -> None:
    """A bright disc and a faint ring above the limb give the ring's level, 0.25."""
    radius = _radius_px()
    image = np.where(radius < 50.0, 1.0, 0.25 * np.exp(-(((radius - 60.0) / 4.0) ** 2)))
    measures = _TOOL.measure_limb(_view(image))
    assert measures.anti_sunward_peak == pytest.approx(0.25, abs=0.01)


def test_measure_limb_disc_center_is_the_center_pixel() -> None:
    """The disc center is the value of the pixel that holds Titan's center."""
    image = np.zeros((_SIZE, _SIZE))
    image[100, 100] = 0.5
    assert _TOOL.measure_limb(_view(image)).disc_center == 0.5


def _ones_view(center_vu: tuple[float, float], sunward_rad: float) -> object:
    """A uniform synthetic frame of ones with Titan's center at ``center_vu``."""
    return _TOOL.FrameView(
        image=np.ones((_SIZE, _SIZE)),
        center_vu=center_vu,
        sunward_rad=sunward_rad,
        km_per_px=_KM_PER_PX,
    )


def test_measure_limb_keeps_the_sunward_measures_of_a_center_outside_the_frame() -> None:
    """A center 30 px past the last column refuses the disc center and keeps the sunward
    peak.  The anti-sunward wedge points away from the frame and misses it."""
    measures = _TOOL.measure_limb(_ones_view((100.0, _SIZE + 30.0), math.pi))
    assert measures.disc_center is None
    assert 'lies outside the 200 by 200' in measures.refused['disc_center']
    assert measures.sunward_peak == 1.0
    assert measures.anti_sunward_peak is None
    assert measures.refused['anti_sunward_peak'] == 'the anti-sunward wedge misses the frame'


def test_measure_limb_keeps_the_disc_center_of_a_clipped_anti_sunward_wedge() -> None:
    """A frame cut 40 px from the center on the anti-sunward side, inside the 50 px limb,
    refuses the anti-sunward peak and keeps the disc center."""
    measures = _TOOL.measure_limb(_ones_view((100.0, 40.0), 0.0))
    assert measures.anti_sunward_peak is None
    assert 'ends inside the solid radius' in measures.refused['anti_sunward_peak']
    assert measures.disc_center == 1.0


def test_measure_limb_refuses_the_sunward_measures_of_a_wedge_off_the_frame() -> None:
    """A frame that lies wholly on the anti-sunward side of Titan's center refuses the
    three sunward measures."""
    measures = _TOOL.measure_limb(_ones_view((100.0, -30.0), math.pi))
    assert measures.sunward_peak is None
    assert measures.refused['half_max_km'] == 'the sunward wedge misses the frame'


def test_measure_limb_refuses_a_missing_center_pixel() -> None:
    """A NaN pixel at Titan's center refuses the disc center."""
    image = np.ones((_SIZE, _SIZE))
    image[100, 100] = np.nan
    measures = _TOOL.measure_limb(_view(image))
    assert measures.refused['disc_center'] == (
        "the pixel at Titan's center is missing from the product"
    )


def test_measure_real_refuses_every_measure_without_an_offset() -> None:
    """A frame whose navigation record lacks an offset has every real measure refused."""
    real = _TOOL.RealFrame(
        view=None, camera='WAC', filters=('CL1', 'CL2'), phase_deg=60.0, km_per_px=10.0
    )
    measures = _TOOL.measure_real(real)
    assert measures.refused == dict.fromkeys(_TOOL.MEASURE_NAMES, _TOOL.NO_OFFSET_REASON)
    assert measures.half_max_km is None


def test_refused_measure_is_written_as_json_null_with_its_reason() -> None:
    """A refused half maximum is None in the JSON mapping, with its reason beside it."""
    measures = _TOOL.LimbMeasures(
        disc_center=0.1,
        sunward_peak=1.0,
        peak_altitude_km=200.0,
        half_max_km=None,
        anti_sunward_peak=0.01,
        refused={'half_max_km': 'the sunward peak is not positive'},
    )
    entry = _TOOL._measures_entry(measures)
    assert entry['half_max_km'] is None
    assert entry['half_max_km_refused'] == 'the sunward peak is not positive'


def test_image_without_missing_sets_marked_pixels_to_nan() -> None:
    """A pixel holding the missing-data marker 0 becomes NaN, and the others stay."""
    image = _TOOL.image_without_missing(np.array([[0.0, 0.2], [0.3, 0.0]]), 0.0)
    assert np.array_equal(image, np.array([[np.nan, 0.2], [0.3, np.nan]]), equal_nan=True)


def test_calibrated_path_is_under_the_calibrated_tree() -> None:
    """A raw image's path maps to its ``_CALIB.IMG`` product under ``calibrated``."""
    raw = '/any/root/volumes/COISS_2xxx/COISS_2033/data/1561668355_1561837358/W1561790952_1.IMG'
    path = _TOOL.calibrated_path(raw, '/holdings')
    assert path.as_posix() == (
        '/holdings/calibrated/COISS_2xxx/COISS_2033/data/1561668355_1561837358/'
        'W1561790952_1_CALIB.IMG'
    )


@pytest.mark.parametrize(
    ('filters', 'expected'),
    [(('CL1', 'CL2'), None), (('CL1', 'RED'), 'CL1+RED')],
    ids=['clear', 'red'],
)
def test_sim_filter(filters: tuple[str, ...], expected: str | None) -> None:
    """The clear pair is the camera's clear combination, and any other pair is joined."""
    assert _TOOL.sim_filter(filters) == expected


def test_passband_bins_shares_sum_to_one() -> None:
    """The bins' shares of the light add up to the whole passband."""
    bins = _TOOL.passband_bins(solar_weighted_passband('coiss_wac', None), 16)
    assert sum(share for share, _ in bins) == pytest.approx(1.0)


def test_passband_bins_refuses_a_count_below_one() -> None:
    """Zero bins are refused."""
    with pytest.raises(_TOOL.MeasurementRefusedError, match='count 0 is below 1'):
        _TOOL.passband_bins(solar_weighted_passband('coiss_wac', None), 0)


def test_passband_bins_refuses_an_empty_bin() -> None:
    """Asking for more bins than the red passband has light-carrying wavelengths leaves a
    bin empty."""
    passband = solar_weighted_passband('coiss_wac', 'CL1+RED')
    with pytest.raises(
        _TOOL.MeasurementRefusedError, match=r'256 bins leave bin \d+ of .CL1\+RED. empty'
    ):
        _TOOL.passband_bins(passband, 256)


def test_main_refuses_a_bin_count_below_one(capsys: pytest.CaptureFixture[str]) -> None:
    """The command line refuses ``--passband-bins 0`` before reading any frame."""
    argv = ['--records', '.', '--pds3-holdings-root', '.', '--passband-bins', '0', 'W1']
    with pytest.raises(SystemExit):
        _TOOL.main(argv)
    assert '--passband-bins 0 is below 1' in capsys.readouterr().err


def test_summed_twin_of_one_bin_is_the_averaged_twin() -> None:
    """Summing over one bin renders the passband average, as the simulator does."""
    scene = _TOOL.twin_scene('coiss_wac', 'CL1+RED', 120.0, 80.0)
    averaged, _ = _TOOL.render_signal(scene)
    summed, _ = _TOOL.summed_twin_signal(scene, 1)
    assert np.allclose(summed, averaged, rtol=1e-6, atol=1e-9)
