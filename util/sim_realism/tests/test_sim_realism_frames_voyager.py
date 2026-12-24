"""Tests of what the realism match reads for a Voyager ISS frame from its label."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from util.sim_realism.sim_realism_frames_voyager import voyager_frame_settings
from util.sim_realism.sim_realism_support import frame_settings_reader


def _read(label_filter: str | None, instrument: str = 'vgiss_2_nac') -> str | None:
    subfields = {} if label_filter is None else {'filter': label_filter}
    obs = SimpleNamespace(subfields=subfields)
    settings = voyager_frame_settings(
        obs, image_id='C1205021', instrument=instrument, image_path=None
    )
    return settings.filter_name


def test_a_voyager_frame_twin_gets_its_filter() -> None:
    """A GREEN frame's settings state GREEN, so its twin renders at the GREEN DN scale."""
    assert _read('GREEN') == 'GREEN'


def test_the_voyager_reader_is_registered_for_the_cohort() -> None:
    """The shared code finds the reader by the sidecar's mission."""
    assert frame_settings_reader('VGISS') is voyager_frame_settings


def test_a_label_without_a_filter_leaves_the_twin_clear() -> None:
    """No filter in the label gives no filter name."""
    assert _read(None) is None


def test_an_uncataloged_filter_warns_and_stays_clear() -> None:
    """A filter with no measured DN scale warns with the image ID and gives None."""
    with pytest.warns(UserWarning, match='C1205021.*not cataloged'):
        assert _read('NOSUCH') is None
