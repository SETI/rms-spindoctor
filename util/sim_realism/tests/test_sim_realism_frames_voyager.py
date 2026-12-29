"""Tests of the realism match's reading of a Voyager ISS frame's label."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from util.sim_realism.sim_realism import (
    FrameRecord,
    _frame_samples_real,
    _matched_scene_for_record,
    discover_cohort,
)
from util.sim_realism.sim_realism_frames_voyager import voyager_frame_settings
from util.sim_realism.sim_realism_support import FrameSettings, frame_settings_reader

_NEPTUNE_AU = 30.0


def _settings(label_filter: str | None, instrument: str = 'vgiss_2_nac') -> FrameSettings:
    subfields = {} if label_filter is None else {'filter': label_filter}
    obs = SimpleNamespace(subfields=subfields, sun_distance_au=lambda: _NEPTUNE_AU)
    return voyager_frame_settings(obs, image_id='C1205021', instrument=instrument, image_path=None)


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


def test_a_measured_frame_twin_takes_its_far_sky_level(monkeypatch: pytest.MonkeyPatch) -> None:
    """The frame's measured far-sky level is its twin's sky level."""
    monkeypatch.setattr(
        'util.sim_realism.sim_realism_frames_voyager.far_sky_levels', lambda: {'C1205021': 0.6}
    )
    assert _settings('GREEN').calibrated_sky_dn == 0.6


def test_an_unmeasured_frame_twin_keeps_its_camera_level(monkeypatch: pytest.MonkeyPatch) -> None:
    """A frame without a far-sky measurement leaves its twin's sky level unset."""
    monkeypatch.setattr('util.sim_realism.sim_realism_frames_voyager.far_sky_levels', dict)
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
