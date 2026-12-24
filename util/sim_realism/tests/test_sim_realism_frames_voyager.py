"""Tests of what the realism match reads for a Voyager ISS frame from its label."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from util.sim_realism import sim_realism_frames_voyager
from util.sim_realism.sim_realism import FrameRecord, _matched_scene_for_record
from util.sim_realism.sim_realism_frames_voyager import voyager_frame_settings
from util.sim_realism.sim_realism_support import FrameSettings, frame_settings_reader

_NEPTUNE_AU = 30.0


def _settings(
    monkeypatch: pytest.MonkeyPatch,
    label_filter: str | None,
    instrument: str = 'vgiss_2_nac',
) -> FrameSettings:
    monkeypatch.setattr(sim_realism_frames_voyager, '_sun_distance_au', lambda obs: _NEPTUNE_AU)
    subfields = {} if label_filter is None else {'filter': label_filter}
    obs = SimpleNamespace(subfields=subfields)
    return voyager_frame_settings(obs, image_id='C1205021', instrument=instrument, image_path=None)


def test_a_voyager_frame_twin_gets_its_filter(monkeypatch: pytest.MonkeyPatch) -> None:
    """A GREEN frame's settings state GREEN, so its twin renders at the GREEN DN scale."""
    assert _settings(monkeypatch, 'GREEN').filter_name == 'GREEN'


def test_the_voyager_reader_is_registered_for_the_cohort() -> None:
    """The shared code finds the reader by the sidecar's mission."""
    assert frame_settings_reader('VGISS') is voyager_frame_settings


def test_a_label_without_a_filter_leaves_the_twin_clear(monkeypatch: pytest.MonkeyPatch) -> None:
    """No filter in the label gives no filter name."""
    assert _settings(monkeypatch, None).filter_name is None


def test_an_uncataloged_filter_warns_and_stays_clear(monkeypatch: pytest.MonkeyPatch) -> None:
    """A filter with no measured DN scale warns with the image ID and gives None."""
    with pytest.warns(UserWarning, match='C1205021.*not cataloged'):
        assert _settings(monkeypatch, 'NOSUCH').filter_name is None


def test_a_voyager_frame_states_its_sun_distance(monkeypatch: pytest.MonkeyPatch) -> None:
    """A Neptune frame's settings carry its 30 AU, with or without a cataloged filter."""
    assert _settings(monkeypatch, 'GREEN').sun_distance_au == _NEPTUNE_AU
    assert _settings(monkeypatch, None).sun_distance_au == _NEPTUNE_AU


def test_the_matched_scene_renders_at_the_frames_sun_distance() -> None:
    """A sky frame with no body states the Sun distance of its record."""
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
