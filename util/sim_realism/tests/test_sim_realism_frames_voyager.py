"""Tests of the realism match's reading of a Voyager ISS frame's label and products."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from util.sim_realism.sim_realism import (
    FrameRecord,
    _frame_samples_real,
    _matched_scene_for_record,
    discover_cohort,
)
from util.sim_realism.sim_realism_frames_voyager import (
    voyager_clipped_pixels,
    voyager_frame_settings,
    voyager_raw_dark_level_dn,
)
from util.sim_realism.sim_realism_support import FrameSettings, frame_settings_reader

from spindoctor.sim.instruments.resolvers import resolve_vidicon_dn_scale

_NEPTUNE_AU = 30.0
_EXPOSURE_SEC = 0.48
_LEVEL_DN = 24.0
_MODULE = 'util.sim_realism.sim_realism_frames_voyager'
_FRAME_SHAPE_VU = (10, 12)
_GEOMED_SHAPE_VU = (1000, 1000)


@pytest.fixture(autouse=True)
def dark_levels(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Stand in for the products: each frame's raw dark level is ``_LEVEL_DN``.

    Returns the DN per unit I/F passed to each measurement.
    """
    scales: list[float] = []

    def level(image_path: Any, *, dn_per_if: float) -> float:
        scales.append(dn_per_if)
        return _LEVEL_DN

    monkeypatch.setattr(f'{_MODULE}.voyager_raw_dark_level_dn', level)
    return scales


@pytest.fixture(autouse=True)
def clipped_reads(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, float, tuple[int, int]]]:
    """Stand in for the products: each frame's clipped pixels are its first pixel.

    Returns the path, the full scale, and the shape passed to each reading.
    """
    calls: list[tuple[Any, float, tuple[int, int]]] = []

    def clipped(image_path: Any, *, full_scale_dn: float, shape_vu: tuple[int, int]) -> np.ndarray:
        calls.append((image_path, full_scale_dn, shape_vu))
        mask = np.zeros(shape_vu, dtype=bool)
        mask[0, 0] = True
        return mask

    monkeypatch.setattr(f'{_MODULE}.voyager_clipped_pixels', clipped)
    return calls


def _settings(label_filter: str | None, instrument: str = 'vgiss_2_nac') -> FrameSettings:
    subfields = {} if label_filter is None else {'filter': label_filter}
    obs = SimpleNamespace(
        subfields=subfields,
        sun_distance_au=lambda: _NEPTUNE_AU,
        texp=_EXPOSURE_SEC,
        data=np.zeros(_FRAME_SHAPE_VU),
    )
    return voyager_frame_settings(obs, image_id='C1205021', instrument=instrument, image_path=None)


def _products(directory: Path) -> Path:
    """Empty RAW, CLEANED, and CALIB products of C1205021; returns its GEOMED path."""
    for kind in ('RAW', 'CLEANED', 'CALIB'):
        for ext in ('LBL', 'IMG'):
            (directory / f'C1205021_{kind}.{ext}').touch()
    return directory / 'C1205021_GEOMED.IMG'


def test_a_voyager_frame_twin_gets_its_filter() -> None:
    """A GREEN frame's settings state GREEN, so its twin renders at the GREEN DN scale."""
    assert _settings('GREEN').filter_name == 'GREEN'


def test_the_voyager_reader_is_registered_for_the_cohort() -> None:
    """The shared code finds the reader by the sidecar's mission."""
    assert frame_settings_reader('VGISS') is voyager_frame_settings


def test_a_label_without_a_filter_leaves_the_twin_clear() -> None:
    """A label that has no filter leaves the filter name unset."""
    assert _settings(None).filter_name is None


def test_an_unmeasured_filter_leaves_the_frame_out_with_its_reason() -> None:
    """A filter without a measured DN scale gives a reason with the image and the filters."""
    settings = _settings('NOSUCH')
    assert settings.filter_name is None
    assert settings.excluded_reason is not None
    assert 'C1205021' in settings.excluded_reason
    assert 'NOSUCH' in settings.excluded_reason
    assert 'CLEAR' in settings.excluded_reason


def test_a_measured_filter_or_a_missing_label_is_kept() -> None:
    """Only a named filter without a scale leaves a frame out."""
    assert _settings('GREEN').excluded_reason is None
    assert _settings(None).excluded_reason is None


def test_the_match_leaves_out_a_frame_of_an_unmeasured_filter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The real-frame step warns with the reason and returns None for such a frame."""
    sidecar = discover_cohort()['vgiss_2_nac'][0]
    frame = SimpleNamespace(
        subfields={'filter': 'NOSUCH'},
        sun_distance_au=lambda: _NEPTUNE_AU,
        data=np.zeros((64, 64)),
        data_shape_vu=(64, 64),
        texp=1.0,
    )
    monkeypatch.setattr('util.sim_realism.sim_realism._load_real_obs', lambda _sidecar: frame)
    monkeypatch.setattr('util.sim_realism.sim_realism._resolve_image_url', lambda url: url)
    with pytest.warns(UserWarning, match='left out of the match.*NOSUCH'):
        assert _frame_samples_real(sidecar, 'vgiss_2_nac') is None


def test_a_voyager_frame_states_its_sun_distance() -> None:
    """A Neptune frame's settings carry its 30 AU, with or without a cataloged filter."""
    assert _settings('GREEN').sun_distance_au == _NEPTUNE_AU
    assert _settings(None).sun_distance_au == _NEPTUNE_AU


def test_the_matched_scene_renders_at_the_frames_sun_distance() -> None:
    """A sky frame that has no body states the Sun distance of its record."""
    record = FrameRecord(
        image_id='C1205021',
        scene_class='no_body_no_stars',
        instrument='vgiss_2_nac',
        exposure_sec=1.0,
        stratum='mid',
        offset_vu=(0.0, 0.0),
        frame_shape_vu=(1000, 1000),
        sun_distance_au=_NEPTUNE_AU,
    )
    assert _matched_scene_for_record(record)['sun']['distance_au'] == _NEPTUNE_AU


def test_a_voyager_frame_states_its_raw_dark_level_as_its_bias() -> None:
    """The frame's raw dark level becomes the bias of its matched scene."""
    assert _settings('GREEN').bias_dn == _LEVEL_DN


def test_the_dark_level_tells_sky_by_the_frames_own_dn_scale(dark_levels: list[float]) -> None:
    """The level reads the CALIB sky at the filter's scale, exposure, and Sun distance."""
    _settings('GREEN')
    expected = (
        resolve_vidicon_dn_scale('vgiss_2_nac', 'GREEN') * _EXPOSURE_SEC * (9.5 / _NEPTUNE_AU) ** 2
    )
    assert dark_levels == [pytest.approx(expected)]


def test_the_dark_level_is_read_beside_the_geomed_product(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The dark-sky estimator reads the products in the GEOMED product's directory."""
    calls = []

    def measure(directory: Path, frame: str, *, dn_per_if: float) -> dict[str, Any]:
        calls.append((directory, frame, dn_per_if))
        return {'status': 'ok', 'sky_raw_dn': 25.0}

    monkeypatch.setattr(f'{_MODULE}.measure_lit_frame', measure)
    assert voyager_raw_dark_level_dn(_products(tmp_path), dn_per_if=100.0) == 25.0
    assert calls == [(tmp_path, 'C1205021', 100.0)]


def test_a_half_dn_dark_level_rounds_to_a_whole_dn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A level of 24.5 DN, the median of an even count of patches, gives a bias of 25 DN."""
    monkeypatch.setattr(
        f'{_MODULE}.measure_lit_frame',
        lambda directory, frame, *, dn_per_if: {'status': 'ok', 'sky_raw_dn': 24.5},
    )
    assert voyager_raw_dark_level_dn(_products(tmp_path), dn_per_if=100.0) == 25.0


def test_a_frame_without_enough_dark_sky_keeps_the_camera_bias(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A frame whose sky has too few dark patches does not give a level."""
    monkeypatch.setattr(
        f'{_MODULE}.measure_lit_frame',
        lambda directory, frame, *, dn_per_if: {'status': 'rejected: 0 dark patches'},
    )
    assert voyager_raw_dark_level_dn(_products(tmp_path), dn_per_if=100.0) is None


def test_a_voyager_frame_states_its_clipped_pixels(
    clipped_reads: list[tuple[Any, float, tuple[int, int]]],
) -> None:
    """The settings carry the clipped pixels, read at the full scale of 255 DN.

    The mask has the frame's shape.
    """
    settings = _settings('GREEN')
    assert settings.clipped is not None
    assert np.argwhere(settings.clipped).tolist() == [[0, 0]]
    assert clipped_reads == [(None, 255.0, _FRAME_SHAPE_VU)]


def _clipped_products(
    directory: Path, monkeypatch: pytest.MonkeyPatch, raw: np.ndarray
) -> np.ndarray:
    """Stand in for the RAW product and tiepoints of C1205021.  Return the clipped mask.

    The tiepoints map a 1-based CALIB position to the 1-based GEOMED position 1.25 times
    it plus (2, -3).  The pixel indices in the tests below are 0-based.
    """
    for name in ('RAW.LBL', 'RAW.IMG', 'GEOMA.TAB'):
        (directory / f'C1205021_{name}').touch()
    lines, samples = np.meshgrid(np.linspace(1, 800, 9), np.linspace(1, 800, 9), indexing='ij')
    calib = np.column_stack([lines.ravel(), samples.ravel()])
    tiepoints = np.column_stack([1.25 * calib + np.array([2.0, -3.0]), calib])
    monkeypatch.setattr(f'{_MODULE}._read', lambda d, frame, kind: raw)
    monkeypatch.setattr(f'{_MODULE}.read_tiepoints', lambda d, frame: tiepoints)
    return voyager_clipped_pixels(
        directory / 'C1205021_GEOMED.IMG', full_scale_dn=255.0, shape_vu=_GEOMED_SHAPE_VU
    )


def test_a_pixel_weighing_a_full_scale_raw_pixel_is_clipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every GEOMED pixel whose bilinear interpolation weighs the full-scale pixel counts.

    The full-scale RAW pixel (401, 301) has a weight in the GEOMED rows whose CALIB line
    lies within one pixel of 401, rows 503 and 504, and likewise in the columns 373 and
    374.
    """
    raw = np.full((800, 800), 40, dtype=np.uint8)
    raw[401, 301] = 255
    mask = _clipped_products(tmp_path, monkeypatch, raw)
    assert np.argwhere(mask).tolist() == [[503, 373], [503, 374], [504, 373], [504, 374]]


def test_a_pixel_at_a_raw_pixel_center_leaves_its_neighbor_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A neighbor whose only weight, 5.7e-14, comes from roundoff does not count.

    The GEOMED row 401 lands on the CALIB line 319, so the full-scale RAW pixel (318, 347)
    has a weight only in the GEOMED rows 399 and 400.
    """
    raw = np.full((800, 800), 40, dtype=np.uint8)
    raw[318, 347] = 255
    mask = _clipped_products(tmp_path, monkeypatch, raw)
    expected = [[row, col] for row in (399, 400) for col in (430, 431, 432)]
    assert np.argwhere(mask).tolist() == expected


def test_a_pixel_carried_off_the_raw_frame_is_not_clipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pixel carried past the edge of a RAW frame clipped throughout does not count.

    The tiepoints carry the GEOMED grid onto 800 CALIB lines and samples.  That is past
    the edge of a 700-pixel RAW frame, as a real frame's tiepoints carry its border past
    its RAW frame.  The RAW frame's last line and sample are reached at the GEOMED row 876
    and column 871.
    """
    raw = np.full((700, 700), 255, dtype=np.uint8)
    mask = _clipped_products(tmp_path, monkeypatch, raw)
    assert not mask[877:].any()
    assert not mask[:, 872:].any()
    assert mask[3:877, :872].all()


def test_a_pixel_outside_the_tiepoints_is_not_clipped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a RAW frame at full scale throughout, only pixels in the tiepoints' hull count.

    The tiepoints' hull covers the GEOMED rows from 3 and the columns up to 996.
    """
    raw = np.full((800, 800), 255, dtype=np.uint8)
    mask = _clipped_products(tmp_path, monkeypatch, raw)
    assert not mask[:3].any()
    assert not mask[:, 997:].any()
    assert mask[3:, :997].all()


def test_the_matched_scene_states_the_frames_bias() -> None:
    """A record's bias becomes its matched scene's detector bias."""
    record = FrameRecord(
        image_id='C1205021',
        scene_class='no_body_no_stars',
        instrument='vgiss_2_nac',
        exposure_sec=1.0,
        stratum='mid',
        offset_vu=(0.0, 0.0),
        frame_shape_vu=(1000, 1000),
        bias_dn=_LEVEL_DN,
    )
    assert _matched_scene_for_record(record)['detector']['bias_dn'] == _LEVEL_DN


def test_a_measured_frame_twin_takes_its_far_sky_level(monkeypatch: pytest.MonkeyPatch) -> None:
    """The frame's measured far-sky level is its twin's sky level."""
    monkeypatch.setattr(f'{_MODULE}.far_sky_levels', lambda: {'C1205021': 0.6})
    assert _settings('GREEN').calibrated_sky_dn == 0.6


def test_an_unmeasured_frame_twin_keeps_its_camera_level(monkeypatch: pytest.MonkeyPatch) -> None:
    """A frame without a far-sky measurement leaves its twin's sky level unset."""
    monkeypatch.setattr(f'{_MODULE}.far_sky_levels', dict)
    assert _settings(None).calibrated_sky_dn is None


def test_the_matched_scene_states_the_frames_sky_level() -> None:
    """A record's far-sky level becomes the matched scene's calibrated sky level."""
    record = FrameRecord(
        image_id='C1205021',
        scene_class='no_body_no_stars',
        instrument='vgiss_2_nac',
        exposure_sec=1.0,
        stratum='mid',
        offset_vu=(0.0, 0.0),
        frame_shape_vu=(1000, 1000),
        calibrated_sky_dn=-0.4,
    )
    assert _matched_scene_for_record(record)['detector']['calibrated_sky_dn'] == -0.4
