"""Tests of the selection of a giant planet's frames for the photometry measurement."""

from __future__ import annotations

import json
import time
import zlib
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import util.sim_realism.planet_frames as planet_frames_module
import util.sim_realism.planet_frames_cassini as cassini_module
import util.sim_realism.planet_frames_galileo as galileo_module
import util.sim_realism.planet_frames_newhorizons as lorri_module
import util.sim_realism.planet_frames_voyager as voyager_module
from filecache import FCPath
from util.sim_realism.disc_masks import (
    backplane_degrees,
    backplane_mask,
    moon_candidates,
    moon_masks,
    moon_radius_km,
)
from util.sim_realism.disc_profile import DiscPixels, LimbShift
from util.sim_realism.planet_curves import CurveFrame, build_curve, curve_record, group_record
from util.sim_realism.planet_frames import (
    BIN_EDGES_DEG,
    MAX_BACKUPS_PER_BIN,
    MEASUREMENT_RULE,
    PICK_SPACING_S,
    PICKS_PER_BIN,
    PlanetFrame,
    classify,
    clock_s,
    coverage_table,
    epoch_in_windows,
    main,
    measured_range,
    measured_runs,
    pick_frames,
    ranked_frames,
    read_table,
    spice_windows,
    unusable_reason,
)
from util.sim_realism.planet_frames_cassini import measure_cassini_frame, read_cassini_frames
from util.sim_realism.planet_frames_galileo import read_galileo_frames
from util.sim_realism.planet_frames_newhorizons import measure_lorri_frame, read_lorri_frames
from util.sim_realism.planet_frames_voyager import (
    measure_voyager_frame,
    read_voyager_frames,
    saturation_on_geomed_grid,
)

_WINDOWS = {'VGISS': [(datetime(1979, 1, 1), datetime(1979, 12, 31))]}


def _frame(**changes: Any) -> PlanetFrame:
    """A whole-disc Voyager frame at 30 degrees of phase, with the fields changed."""
    base = PlanetFrame(
        mission='VGISS',
        body='JUPITER',
        image_id='C1',
        volume='VGISS_5999',
        camera='VG1 ISSWA',
        filter_name='GREEN',
        time='1979-03-01T00:00:00',
        exposure_s=0.5,
        phase_deg=30.0,
        radius_px=300.0,
        frame_px=800,
        min_incidence_deg=5.0,
        max_incidence_deg=90.0,
        min_emission_deg=2.0,
        max_emission_deg=89.0,
        calibration='iof_product',
    )
    return replace(base, **changes)


def test_a_disc_that_fits_the_frame_with_a_center_and_a_limb_is_whole() -> None:
    """A disc inside 0.92 of the frame with emission from 2 to 89 degrees is whole."""
    assert classify(_frame()) == 'whole'


def test_a_disc_wider_than_the_frame_allowance_is_not_whole() -> None:
    """A disc of 400 px radius overflows 0.92 of an 800 px frame, so the frame is part."""
    assert classify(_frame(radius_px=400.0)) == 'part'


def test_a_disc_without_its_center_is_part_when_its_emission_spans_45_degrees() -> None:
    """A frame of a limb region, emission 40 to 89 degrees, is part of the disc."""
    assert classify(_frame(min_emission_deg=40.0)) == 'part'


def test_a_disc_whose_emission_spans_under_45_degrees_suits_no_class() -> None:
    """A patch of emission 50 to 89 degrees is not a measuring frame."""
    assert classify(_frame(min_emission_deg=50.0)) is None


def test_a_disc_with_no_lit_pixel_below_incidence_75_is_not_whole() -> None:
    """A whole disc needs a pixel lit at an incidence under 75 degrees."""
    assert classify(_frame(min_incidence_deg=76.0)) == 'part'


def test_a_small_disc_is_not_part() -> None:
    """A disc under 150 px in radius is not a whole-disc or a part-disc frame."""
    assert classify(_frame(radius_px=100.0, min_emission_deg=40.0)) is None


def test_a_crescent_frame_shows_the_limb_and_a_lit_pixel() -> None:
    """Above 135 degrees of phase, a frame with a limb and incidence 60 is a crescent."""
    assert classify(_frame(phase_deg=150.0, radius_px=500.0)) == 'crescent'


def test_a_crescent_frame_with_a_small_disc_is_loose() -> None:
    """A crescent disc of 200 px radius meets only the looser rule."""
    assert classify(_frame(phase_deg=150.0, radius_px=200.0)) == 'crescent_loose'


def test_a_crescent_frame_without_the_limb_suits_no_class() -> None:
    """A frame whose emission stops at 70 degrees does not show the limb."""
    assert classify(_frame(phase_deg=150.0, max_emission_deg=70.0)) is None


def test_a_frame_with_reversed_incidence_suits_no_class() -> None:
    """A summary whose smallest incidence exceeds its largest is refused."""
    assert classify(_frame(min_incidence_deg=80.0, max_incidence_deg=10.0)) is None


def test_a_mission_with_no_window_is_never_left_out_for_its_epoch() -> None:
    """Galileo SSI has no entry in these windows, so every time passes."""
    assert epoch_in_windows('GOSSI', '1990-01-01T00:00:00', _WINDOWS)


def test_a_time_outside_the_window_is_left_out() -> None:
    """A Voyager frame of 1981 lies outside the 1979 window."""
    assert not epoch_in_windows('VGISS', '1981-01-01T00:00:00', _WINDOWS)


def test_the_last_day_of_a_window_is_covered_through_its_end() -> None:
    """A time at 02:00 on the window's final calendar day is inside it."""
    window = {'VGISS': [(datetime(1979, 4, 1), datetime(1979, 4, 9))]}
    assert epoch_in_windows('VGISS', '1979-04-09T02:00:00', window)
    assert not epoch_in_windows('VGISS', '1979-04-10T00:00:00', window)


def test_a_frame_with_no_time_is_left_out_when_its_mission_has_a_window() -> None:
    """A frame whose time is missing cannot be placed in a window."""
    assert not epoch_in_windows('VGISS', '', _WINDOWS)


def test_the_committed_windows_include_the_cassini_jupiter_flyby() -> None:
    """The Cassini window holds the closest approach to Jupiter, 2000 December 30."""
    assert epoch_in_windows('COISS', '2000-12-30T00:00:00', spice_windows())


def test_the_committed_windows_include_the_new_horizons_jupiter_flyby() -> None:
    """The LORRI window holds 2007 February."""
    assert epoch_in_windows('NHLORRI', '2007-02-28T00:00:00', spice_windows())


def test_the_committed_windows_include_the_galileo_callisto_orbit_frames() -> None:
    """The Galileo window of 2001 May 25 and 26 holds the Callisto flyby frames."""
    assert epoch_in_windows('GOSSI', '2001-05-25T12:00:00', spice_windows())


def test_the_committed_windows_leave_out_the_galileo_april_2001_frames() -> None:
    """The frames of 2001 April 23 fail on missing pointing."""
    assert not epoch_in_windows('GOSSI', '2001-04-23T12:00:00', spice_windows())


def test_a_frame_in_window_with_an_exposure_and_a_calibration_is_usable() -> None:
    """A frame that meets every rule has no reason to be left out."""
    assert unusable_reason(_frame(), _WINDOWS) is None


def test_a_frame_outside_the_window_is_left_out_for_spice() -> None:
    """A frame whose exposure lies outside the window is left out for ``'spice'``."""
    assert unusable_reason(_frame(time='1981-01-01T00:00:00'), _WINDOWS) == 'spice'


def test_a_frame_without_an_exposure_is_left_out() -> None:
    """A frame without an exposure in the PDS3 index is left out."""
    assert unusable_reason(_frame(exposure_s=None), _WINDOWS) == 'no_exposure'


def test_a_frame_with_only_a_raw_product_is_left_out() -> None:
    """A frame without an archive calibration is left out."""
    assert unusable_reason(_frame(calibration='raw_only'), _WINDOWS) == 'raw_only'


def test_a_frame_that_suits_no_class_is_left_out_for_geometry() -> None:
    """A frame whose summary does not match any class is left out last."""
    assert unusable_reason(_frame(min_emission_deg=50.0), _WINDOWS) == 'geometry'


def _hours_after_start(hours: float) -> str:
    """An ISO time the given hours after 1979-03-01."""
    return (datetime(1979, 3, 1) + timedelta(hours=hours)).isoformat()


def _frames_at(phases: list[float], **changes: Any) -> list[PlanetFrame]:
    """Frames at the phases, an hour apart in time."""
    return [
        _frame(image_id=f'C{i}', phase_deg=phase, time=_hours_after_start(i), **changes)
        for i, phase in enumerate(phases)
    ]


def test_a_bin_takes_at_most_five_frames_spread_over_its_phase() -> None:
    """Ten whole-disc frames in the 15 to 30 degree bin give five, including both ends."""
    phases = [15.0 + 1.4 * i for i in range(10)]
    chosen, rule = pick_frames(_frames_at(phases))[1]
    assert len(chosen) == PICKS_PER_BIN
    assert len(rule) == 10
    assert chosen[0].phase_deg == phases[0]
    assert chosen[-1].phase_deg == phases[-1]


def test_a_bin_with_five_whole_frames_leaves_the_part_frames_out() -> None:
    """Five whole frames fill a bin, so a part-disc frame is not a candidate."""
    whole = _frames_at([16.0, 17.0, 18.0, 19.0, 20.0])
    part = [_frame(image_id='P', phase_deg=21.0, min_emission_deg=40.0)]
    assert len(pick_frames([*whole, *part])[1][1]) == 5


def test_a_bin_with_few_whole_frames_adds_the_part_frames() -> None:
    """Two whole frames and a part frame make three candidates."""
    whole = _frames_at([16.0, 17.0])
    part = [_frame(image_id='P', phase_deg=21.0, min_emission_deg=40.0)]
    assert len(pick_frames([*whole, *part])[1][1]) == 3


def test_a_bin_above_135_degrees_takes_crescent_frames() -> None:
    """A whole-disc frame is not a candidate above 135 degrees; a crescent frame is."""
    crescent = _frames_at([144.0, 145.0, 146.0], radius_px=500.0)
    assert len(pick_frames(crescent)[10][1]) == 3


def test_a_crescent_bin_with_few_frames_takes_the_loose_rule() -> None:
    """Fewer than five strict crescent frames let the loose ones in."""
    strict = _frames_at([144.0], radius_px=500.0)
    loose = [_frame(image_id='L', phase_deg=145.0, radius_px=200.0)]
    assert len(pick_frames([*strict, *loose])[10][1]) == 2


def test_a_frame_at_the_top_edge_belongs_to_no_bin() -> None:
    """The last bin ends at 162.5 degrees."""
    assert pick_frames(_frames_at([BIN_EDGES_DEG[-1], 170.0], radius_px=500.0)) == {}


def test_a_gap_of_one_bin_ends_a_run() -> None:
    """Bins 0, 1, and 3 with three frames each give two runs."""
    frames = _frames_at([1.0, 2.0, 3.0, 16.0, 17.0, 18.0, 46.0, 47.0, 48.0])
    runs = measured_runs(pick_frames(frames))
    assert [(round(a), round(b), n) for a, b, n in runs] == [(1, 18, 2), (46, 48, 1)]


def test_a_bin_with_two_frames_does_not_belong_to_a_run() -> None:
    """A bin needs three frames to count."""
    assert measured_runs(pick_frames(_frames_at([1.0, 2.0]))) == []


def test_the_measured_range_is_that_of_the_longest_run() -> None:
    """The run of two bins wins over the run of one."""
    frames = _frames_at([1.0, 2.0, 3.0, 16.0, 17.0, 18.0, 46.0, 47.0, 48.0])
    assert measured_range(pick_frames(frames)) == (1.0, 18.0, 2)


def test_two_runs_as_long_give_the_lower_range() -> None:
    """Of two single-bin runs, the one at the lower phase is the range."""
    frames = _frames_at([1.0, 2.0, 3.0, 46.0, 47.0, 48.0])
    assert measured_range(pick_frames(frames)) == (1.0, 3.0, 1)


def test_no_range_without_a_bin_with_enough_frames() -> None:
    """The range is None when no bin has three frames."""
    assert measured_range(pick_frames(_frames_at([1.0]))) is None


def test_the_coverage_groups_by_camera_and_filter() -> None:
    """Two cameras of one filter are two groups."""
    frames = [*_frames_at([1.0]), _frame(image_id='N', camera='VG1 ISSNA')]
    rows, _, _ = coverage_table(frames, _WINDOWS)
    assert [r.camera for r in rows] == ['VG1 ISSNA', 'VG1 ISSWA']


def test_merging_cameras_groups_a_filters_frames_of_every_camera() -> None:
    """One filter on two cameras is one group, with both frames."""
    frames = [*_frames_at([1.0]), _frame(image_id='N', camera='VG1 ISSNA')]
    rows, _, _ = coverage_table(frames, _WINDOWS, merge_cameras=True)
    assert [(r.camera, r.frames) for r in rows] == [('all', 2)]


def test_the_coverage_counts_what_it_leaves_out_by_reason() -> None:
    """A frame outside the window and a frame without a product are counted apart."""
    frames = [
        _frame(image_id='A', time='1981-01-01T00:00:00'),
        _frame(image_id='B', calibration='raw_only'),
        _frame(image_id='C'),
    ]
    rows, _, _ = coverage_table(frames, _WINDOWS)
    assert rows[0].left_out == {'spice': 1, 'raw_only': 1}
    assert rows[0].frames == 1


def test_the_geometry_count_includes_frames_ruled_out_by_calibration_or_epoch() -> None:
    """A raw-only frame with a good disc counts toward what the geometry would offer."""
    rows, _, _ = coverage_table([_frame(calibration='raw_only')], _WINDOWS)
    assert rows[0].geometry_ok == 1
    assert rows[0].frames == 0


def test_the_geometry_count_leaves_out_a_frame_without_an_exposure_whatever_its_epoch() -> None:
    """A frame outside the window and a frame with a zero exposure are not counted."""
    frames = [
        _frame(image_id='A', time='1981-01-01T00:00:00', exposure_s=None),
        _frame(image_id='B', time='1981-01-01T00:00:00', exposure_s=0.0),
        _frame(image_id='C', time='1981-01-01T00:00:00'),
        _frame(image_id='D', exposure_s=0.0),
    ]
    rows, _, _ = coverage_table(frames, _WINDOWS)
    assert rows[0].geometry_ok == 1


def test_a_thin_group_is_flagged() -> None:
    """One frame in one bin is too thin to fit a curve."""
    rows, _, _ = coverage_table(_frames_at([1.0]), _WINDOWS)
    assert rows[0].thin


def test_a_group_with_two_bins_of_five_frames_is_not_thin() -> None:
    """Two bins with enough frames give a run of two and ten picked frames."""
    rows, _, _ = coverage_table(
        _frames_at([1.0 + 0.5 * i for i in range(5)] + [16.0 + i for i in range(5)]), _WINDOWS
    )
    assert not rows[0].thin


def test_a_group_whose_longest_run_spans_under_one_bin_is_thin() -> None:
    """Two bins of frames within 2 degrees of the 15 degree edge form a thin group."""
    phases = [13.0, 13.5, 14.0, 14.5, 14.9, 15.0, 15.2, 15.5, 15.8, 16.0]
    rows, _, _ = coverage_table(_frames_at(phases), _WINDOWS)
    assert rows[0].range_deg == (13.0, 16.0)
    assert rows[0].thin


def _table(**columns: list[Any]) -> SimpleNamespace:
    """A stand-in for a ``pdstable`` table with unmasked columns."""
    values = {name: np.array(column) for name, column in columns.items()}
    masks = {name: np.zeros(len(column), dtype=bool) for name, column in columns.items()}
    return SimpleNamespace(column_values=values, column_masks=masks)


def _fake_reader(monkeypatch: pytest.MonkeyPatch, module: Any, tables: dict[str, Any]) -> None:
    """Make a reader module's ``read_table`` return the table named in its label path."""

    def read(label: Any, _columns: Any, **_options: Any) -> Any:
        stem = Path(str(label)).stem
        key = max((k for k in tables if stem.endswith(f'_{k}')), key=len)
        return tables[key]

    monkeypatch.setattr(module, 'read_table', read)


_SUMMARY_VALUES = {
    'CENTER_RESOLUTION': [100.0],
    'CENTER_PHASE_ANGLE': [30.0],
    'MINIMUM_INCIDENCE_ANGLE': [5.0],
    'MAXIMUM_INCIDENCE_ANGLE': [90.0],
    'MINIMUM_EMISSION_ANGLE': [2.0],
    'MAXIMUM_EMISSION_ANGLE': [89.0],
}


def test_a_voyager_frame_with_a_calib_product_is_calibrated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The CALIB row of the PDS3 index marks the image's I/F product.

    The host is read per planet.
    """
    summary = _table(
        FILE_SPECIFICATION_NAME=['DATA/C1XX/C100_RAW.LBL', 'DATA/C1XX/C200_RAW.LBL'],
        TARGET_NAME=['JUPITER', 'JUPITER'],
        **{k: v * 2 for k, v in _SUMMARY_VALUES.items()},
    )
    index = _table(
        VOLUME_NAME=['VGISS_5115'] * 3,
        FILE_SPECIFICATION_NAME=[
            'DATA/C1XX/C100_CALIB.LBL',
            'DATA/C1XX/C100_RAW.LBL',
            'DATA/C1XX/C200_RAW.LBL',
        ],
        SPACECRAFT_NAME=['VOYAGER 1', 'VOYAGER 1', 'VOYAGER 2'],
        INSTRUMENT_NAME=['WIDE ANGLE CAMERA', 'WIDE ANGLE CAMERA', 'NARROW ANGLE CAMERA'],
        FILTER_NAME=['GREEN', 'GREEN', 'CLEAR'],
        EXPOSURE_DURATION=[0.5, 0.5, 0.2],
        IMAGE_TIME=['1979-03-01T00:00:00'] * 3,
    )
    _fake_reader(monkeypatch, voyager_module, {'summary': summary, 'index': index})
    frames = {f.image_id: f for f in read_voyager_frames(Path('.'), 'JUPITER')}
    assert frames['C100'].calibration == 'iof_product'
    assert frames['C100'].camera == 'VG1 ISSWA'
    assert frames['C200'].calibration == 'raw_only'
    assert frames['C200'].camera == 'VG2 ISSNA'


_INDEX_LABEL = (
    'PDS_VERSION_ID = PDS3\n'
    'RECORD_TYPE = FIXED_LENGTH\n'
    'RECORD_BYTES = 14\n'
    'FILE_RECORDS = 1\n'
    '^INDEX_TABLE = "index.tab"\n'
    'OBJECT = INDEX_TABLE\n'
    '  INTERCHANGE_FORMAT = ASCII\n'
    '  ROWS = 1\n'
    '  COLUMNS = 2\n'
    '  ROW_BYTES = 14\n'
    '  OBJECT = COLUMN\n'
    '    NAME = FILTER_NAME\n'
    '    DATA_TYPE = CHARACTER\n'
    '    COLUMN_NUMBER = 1\n'
    '    START_BYTE = 1\n'
    '    BYTES = 2\n'
    '    FORMAT = "A2"\n'
    '  END_OBJECT = COLUMN\n'
    '  OBJECT = COLUMN\n'
    '    NAME = EXPOSURE_DURATION\n'
    '    DATA_TYPE = ASCII_REAL\n'
    '    COLUMN_NUMBER = 2\n'
    '    START_BYTE = 4\n'
    '    BYTES = 7\n'
    '    FORMAT = "F9.4"\n'
    '  END_OBJECT = COLUMN\n'
    'END_OBJECT = INDEX_TABLE\n'
    'END\n'
)


def test_a_voyager_exposure_is_read_at_its_formatted_width(tmp_path: Path) -> None:
    """A PDS3 index label of ``BYTES = 7`` for an ``F9.4`` exposure reads 0.0050."""
    label = tmp_path / 'index.lbl'
    label.write_text(_INDEX_LABEL)
    (tmp_path / 'index.tab').write_bytes(b'GR    0.0050\r\n')
    assert read_table(label, ['EXPOSURE_DURATION']).column_values['EXPOSURE_DURATION'][0] == 0.0
    widened = read_table(label, ['EXPOSURE_DURATION'], widen_to_formats=True)
    assert widened.column_values['EXPOSURE_DURATION'][0] == pytest.approx(0.005)


def test_a_label_given_as_an_fcpath_is_widened_through_a_local_copy(tmp_path: Path) -> None:
    """A label held in an ``FCPath`` reads its exposure at the formatted width too."""
    label = tmp_path / 'index.lbl'
    label.write_text(_INDEX_LABEL)
    (tmp_path / 'index.tab').write_bytes(b'GR    0.0050\r\n')
    table = read_table(FCPath(label), ['EXPOSURE_DURATION'], widen_to_formats=True)
    assert table.column_values['EXPOSURE_DURATION'][0] == pytest.approx(0.005)


def test_a_voyager_frame_whose_summary_is_masked_is_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A frame that does not show the planet has masked geometry and is not read."""
    summary = _table(
        FILE_SPECIFICATION_NAME=['DATA/C1XX/C100_RAW.LBL'],
        TARGET_NAME=['NEPTUNE'],
        **_SUMMARY_VALUES,
    )
    summary.column_masks['MINIMUM_INCIDENCE_ANGLE'][0] = True
    index = _table(
        VOLUME_NAME=['VGISS_8207'],
        FILE_SPECIFICATION_NAME=['DATA/C1XX/C100_RAW.LBL'],
        INSTRUMENT_HOST_NAME=['VOYAGER 2'],
        INSTRUMENT_NAME=['WIDE ANGLE CAMERA'],
        FILTER_NAME=['GREEN'],
        EXPOSURE_DURATION=[0.5],
        IMAGE_TIME=['1989-08-25T00:00:00'],
    )
    _fake_reader(monkeypatch, voyager_module, {'summary': summary, 'index': index})
    assert read_voyager_frames(Path('.'), 'NEPTUNE') == []


def test_a_voyager_disc_radius_comes_from_the_resolution_at_its_center(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Uranus's 25,559 km radius at 100 km per pixel is 255.59 px."""
    summary = _table(
        FILE_SPECIFICATION_NAME=['DATA/C1XX/C100_RAW.LBL'],
        TARGET_NAME=['URANUS'],
        **_SUMMARY_VALUES,
    )
    index = _table(
        VOLUME_NAME=['VGISS_8207'],
        FILE_SPECIFICATION_NAME=['DATA/C1XX/C100_RAW.LBL'],
        INSTRUMENT_HOST_NAME=['VOYAGER 2'],
        INSTRUMENT_NAME=['WIDE ANGLE CAMERA'],
        FILTER_NAME=['GREEN'],
        EXPOSURE_DURATION=[0.5],
        IMAGE_TIME=['1986-01-24T00:00:00'],
    )
    _fake_reader(monkeypatch, voyager_module, {'summary': summary, 'index': index})
    assert read_voyager_frames(Path('.'), 'URANUS')[0].radius_px == pytest.approx(255.59)


def test_a_cassini_frame_reads_its_filter_pair_and_a_calendar_time(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The two filter wheels join with a plus sign, milliseconds become seconds, and the
    day-of-year time becomes a calendar time."""
    volume = tmp_path / 'COISS_1xxx' / 'COISS_1001'
    volume.mkdir(parents=True)
    (volume / 'COISS_1001_jupiter_summary.lbl').touch()
    summary = _table(
        FILE_SPECIFICATION_NAME=['data/1_2/W100_1.LBL'],
        TARGET_NAME=['JUPITER'],
        **_SUMMARY_VALUES,
    )
    index = _table(
        FILE_SPECIFICATION_NAME=['data/1_2/W100_1.LBL', 'data/1_2/W200_1.LBL'],
        INSTRUMENT_ID=['ISSWA', 'ISSWA'],
        INSTRUMENT_MODE_ID=['FULL', 'SUM2'],
        DATA_CONVERSION_TYPE=['TABLE', 'TABLE'],
        FILTER_NAME=[('CL1', 'GRN'), ('CL1', 'GRN')],
        EXPOSURE_DURATION=[20.0, 20.0],
        IMAGE_TIME=['2000-275T08:43:35.492', '2000-275T08:43:35.492'],
        START_TIME=['2000-275T08:43:15.492', '2000-275T08:43:15.492'],
    )
    _fake_reader(monkeypatch, cassini_module, {'summary': summary, 'index': index})
    frames = read_cassini_frames(tmp_path, 'JUPITER')
    assert [f.filter_name for f in frames] == ['CL1+GRN']
    assert frames[0].exposure_s == pytest.approx(0.02)
    assert frames[0].time.startswith('2000-10-01T08:43:15')
    assert frames[0].product == 'COISS_1xxx/COISS_1001/data/1_2/W100_1.IMG'


def test_a_cassini_frame_without_a_start_time_has_an_empty_time(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A masked start time leaves the frame's time empty.

    The shutter close is not taken in its place.
    """
    volume = tmp_path / 'COISS_1xxx' / 'COISS_1001'
    volume.mkdir(parents=True)
    (volume / 'COISS_1001_jupiter_summary.lbl').touch()
    summary = _table(
        FILE_SPECIFICATION_NAME=['data/1_2/W100_1.LBL'],
        TARGET_NAME=['JUPITER'],
        **_SUMMARY_VALUES,
    )
    index = _table(
        FILE_SPECIFICATION_NAME=['data/1_2/W100_1.LBL'],
        INSTRUMENT_ID=['ISSWA'],
        INSTRUMENT_MODE_ID=['FULL'],
        DATA_CONVERSION_TYPE=['TABLE'],
        FILTER_NAME=[('CL1', 'GRN')],
        EXPOSURE_DURATION=[20.0],
        IMAGE_TIME=['2000-275T08:43:35.492'],
        START_TIME=['UNK'],
    )
    index.column_masks['START_TIME'][0] = True
    _fake_reader(monkeypatch, cassini_module, {'summary': summary, 'index': index})
    assert read_cassini_frames(tmp_path, 'JUPITER')[0].time == ''


def test_a_cassini_summary_row_of_a_summed_mode_image_is_dropped(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Only full-frame images are read."""
    volume = tmp_path / 'COISS_1xxx' / 'COISS_1001'
    volume.mkdir(parents=True)
    (volume / 'COISS_1001_jupiter_summary.lbl').touch()
    summary = _table(
        FILE_SPECIFICATION_NAME=['data/1_2/W200_1.LBL'],
        TARGET_NAME=['JUPITER'],
        **_SUMMARY_VALUES,
    )
    index = _table(
        FILE_SPECIFICATION_NAME=['data/1_2/W200_1.LBL'],
        INSTRUMENT_ID=['ISSWA'],
        INSTRUMENT_MODE_ID=['SUM2'],
        DATA_CONVERSION_TYPE=['TABLE'],
        FILTER_NAME=[('CL1', 'GRN')],
        EXPOSURE_DURATION=[20.0],
        IMAGE_TIME=['2000-275T08:43:15.492'],
    )
    _fake_reader(monkeypatch, cassini_module, {'summary': summary, 'index': index})
    assert read_cassini_frames(tmp_path, 'JUPITER') == []


def test_a_cassini_8lsb_frame_is_left_out_at_reading(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A frame kept to the low 8 bits of each value is not read."""
    volume = tmp_path / 'COISS_1xxx' / 'COISS_1001'
    volume.mkdir(parents=True)
    (volume / 'COISS_1001_jupiter_summary.lbl').touch()
    summary = _table(
        FILE_SPECIFICATION_NAME=['data/1_2/W100_1.LBL'],
        TARGET_NAME=['JUPITER'],
        **_SUMMARY_VALUES,
    )
    index = _table(
        FILE_SPECIFICATION_NAME=['data/1_2/W100_1.LBL'],
        INSTRUMENT_ID=['ISSWA'],
        INSTRUMENT_MODE_ID=['FULL'],
        DATA_CONVERSION_TYPE=['8LSB'],
        FILTER_NAME=[('CL1', 'GRN')],
        EXPOSURE_DURATION=[20.0],
        START_TIME=['2000-275T08:43:15.492'],
    )
    _fake_reader(monkeypatch, cassini_module, {'summary': summary, 'index': index})
    assert read_cassini_frames(tmp_path, 'JUPITER') == []


def test_a_galileo_frame_is_raw_only_with_its_exposure_in_seconds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The archive's product is the raw record, and the index gives milliseconds.

    The index's image time is the middle of the 12 ms exposure, so the frame starts 6 ms
    earlier.
    """
    volume = tmp_path / 'GO_0xxx' / 'GO_0017'
    volume.mkdir(parents=True)
    (volume / 'GO_0017_body_summary.lbl').touch()
    summary = _table(
        FILE_SPECIFICATION_NAME=['J0/OPNAV/C100R.LBL', 'J0/OPNAV/C100R.LBL'],
        BODY_NAME=['JUPITER', 'GANYMEDE'],
        MINIMUM_CENTER_RESOLUTION=[100.0, 100.0],
        MINIMUM_CENTER_PHASE_ANGLE=[30.0, 30.0],
        MINIMUM_INCIDENCE_ANGLE=[5.0, 5.0],
        MAXIMUM_INCIDENCE_ANGLE=[90.0, 90.0],
        MINIMUM_EMISSION_ANGLE=[2.0, 2.0],
        MAXIMUM_EMISSION_ANGLE=[89.0, 89.0],
    )
    index = _table(
        FILE_SPECIFICATION_NAME=['J0/OPNAV/C100R.LBL'],
        FILTER_NAME=['CLEAR'],
        EXPOSURE_DURATION=[12.0],
        IMAGE_TIME=['1996-06-03T17:05:38.015Z'],
    )
    _fake_reader(monkeypatch, galileo_module, {'summary': summary, 'index': index})
    frames = read_galileo_frames(tmp_path, 'JUPITER')
    assert len(frames) == 1
    assert frames[0].calibration == 'raw_only'
    assert frames[0].exposure_s == pytest.approx(0.012)
    assert frames[0].time == '1996-06-03T17:05:38.009'


def _galileo_frame_without_an_exposure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> PlanetFrame:
    """The Galileo reader's frame of an index row whose exposure is masked."""
    volume = tmp_path / 'GO_0xxx' / 'GO_0017'
    volume.mkdir(parents=True)
    (volume / 'GO_0017_body_summary.lbl').touch()
    summary = _table(
        FILE_SPECIFICATION_NAME=['J0/OPNAV/C100R.LBL'],
        BODY_NAME=['JUPITER'],
        MINIMUM_CENTER_RESOLUTION=[100.0],
        MINIMUM_CENTER_PHASE_ANGLE=[30.0],
        MINIMUM_INCIDENCE_ANGLE=[5.0],
        MAXIMUM_INCIDENCE_ANGLE=[90.0],
        MINIMUM_EMISSION_ANGLE=[2.0],
        MAXIMUM_EMISSION_ANGLE=[89.0],
    )
    index = _table(
        FILE_SPECIFICATION_NAME=['J0/OPNAV/C100R.LBL'],
        FILTER_NAME=['CLEAR'],
        EXPOSURE_DURATION=[0.0],
        IMAGE_TIME=['1996-06-03T17:05:38.015Z'],
    )
    index.column_masks['EXPOSURE_DURATION'][0] = True
    _fake_reader(monkeypatch, galileo_module, {'summary': summary, 'index': index})
    return read_galileo_frames(tmp_path, 'JUPITER')[0]


def test_a_galileo_frame_without_an_exposure_has_no_start_time(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A frame without an exposure has no start, so its time is empty."""
    frame = _galileo_frame_without_an_exposure(monkeypatch, tmp_path)
    assert frame.exposure_s is None
    assert frame.time == ''


def test_a_galileo_frame_without_an_exposure_is_left_out_for_its_exposure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The missing exposure is reported before the empty start time."""
    frame = _galileo_frame_without_an_exposure(monkeypatch, tmp_path)
    windows = {'GOSSI': [(datetime(1996, 1, 1), datetime(1996, 12, 31))]}
    assert unusable_reason(frame, windows) == 'no_exposure'


def test_a_lorri_frame_takes_its_width_from_its_binning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 4 by 4 frame is 256 px wide, and a frame of another binning is not read."""
    summary = _table(
        FILE_SPECIFICATION_NAME=[
            'data/a/lor_1_sci.lbl',
            'data/a/lor_2_sci.lbl',
            'data/a/lor_3_sci.lbl',
        ],
        TARGET_NAME=['JUPITER'] * 3,
        **{k: v * 3 for k, v in _SUMMARY_VALUES.items()},
    )
    index = _table(
        FILE_SPECIFICATION_NAME=[
            'data/a/lor_1_sci.lbl',
            'data/a/lor_2_sci.lbl',
            'data/a/lor_3_sci.lbl',
        ],
        START_TIME=['2007-02-28T00:00:00'] * 3,
    )
    supplement = _table(
        FILE_SPECIFICATION_NAME=[
            'data/a/lor_1_sci.lbl',
            'data/a/lor_2_sci.lbl',
            'data/a/lor_3_sci.lbl',
        ],
        BINNING_MODE=['1x1', '4x4', '2x2'],
        EXPOSURE_DURATION=[0.003, 0.003, 0.003],
    )
    _fake_reader(
        monkeypatch,
        lorri_module,
        {'summary': summary, 'index': index, 'supplemental_index': supplement},
    )
    frames = {f.image_id: f for f in read_lorri_frames(Path('.'), 'JUPITER')}
    assert frames['lor_1_sci'].frame_px == 1024
    assert frames['lor_2_sci'].frame_px == 256
    assert 'lor_3_sci' not in frames


def test_picks_in_a_bin_are_at_least_ten_minutes_apart() -> None:
    """Frames a minute apart in the 15 to 30 degree bin give picks 10 minutes apart."""
    frames = [
        _frame(
            image_id=f'C{i}',
            phase_deg=15.0 + 0.5 * i,
            time=(datetime(1979, 3, 1) + timedelta(minutes=i * (1 if i < 20 else 30))).isoformat(),
        )
        for i in range(25)
    ]
    chosen = pick_frames(frames)[1][0]
    times = sorted(datetime.fromisoformat(f.time) for f in chosen)
    assert len(chosen) == PICKS_PER_BIN
    assert all((b - a).total_seconds() >= 600.0 for a, b in pairwise(times))


def test_picks_take_the_farthest_in_time_when_no_later_frame_is_far_enough() -> None:
    """Ten frames within 10 minutes of each other give five picks."""
    frames = [
        _frame(
            image_id=f'C{i}',
            phase_deg=15.0 + 0.5 * i,
            time=(datetime(1979, 3, 1) + timedelta(seconds=30 * i)).isoformat(),
        )
        for i in range(10)
    ]
    chosen = pick_frames(frames)[1][0]
    assert len({f.image_id for f in chosen}) == PICKS_PER_BIN


def test_a_spacing_of_zero_picks_by_phase_alone() -> None:
    """With no spacing, frames that share one time give evenly spread phases."""
    frames = [
        _frame(image_id=f'C{i}', phase_deg=15.0 + 0.5 * i, time='1979-03-01T00:00:00')
        for i in range(9)
    ]
    chosen = pick_frames(frames, min_spacing_s=0.0)[1][0]
    assert [f.phase_deg for f in chosen] == [15.0, 16.0, 17.0, 18.0, 19.0]


def test_a_frame_without_a_time_keeps_no_spacing() -> None:
    """Frames whose time is empty are picked by phase as if far apart."""
    frames = [_frame(image_id=f'C{i}', phase_deg=15.0 + 0.5 * i, time='') for i in range(9)]
    chosen = pick_frames(frames)[1][0]
    assert [f.phase_deg for f in chosen] == [15.0, 16.0, 17.0, 18.0, 19.0]


def test_a_frame_is_never_picked_twice_when_closely_timed_frames_precede_untimed_ones() -> None:
    """Four frames share a time and five have no time: five different picks."""
    frames = [
        _frame(
            image_id=f'C{i}',
            phase_deg=15.0 + 0.5 * i,
            time='1979-03-01T00:00:00' if i < 4 else '',
        )
        for i in range(9)
    ]
    chosen = pick_frames(frames)[1][0]
    assert len({f.image_id for f in chosen}) == len(chosen)
    assert len(chosen) == PICKS_PER_BIN


def test_a_voyager_frame_carries_the_path_of_its_geomed_product(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The volume and folder of the index row and the image ID give the GEOMED path."""
    summary = _table(
        FILE_SPECIFICATION_NAME=['DATA/C16XX/C1632653_RAW.LBL'],
        TARGET_NAME=['JUPITER'],
        **_SUMMARY_VALUES,
    )
    index = _table(
        VOLUME_NAME=['VGISS_5115'],
        FILE_SPECIFICATION_NAME=['DATA/C16XX/C1632653_RAW.LBL'],
        SPACECRAFT_NAME=['VOYAGER 1'],
        INSTRUMENT_NAME=['WIDE ANGLE CAMERA'],
        FILTER_NAME=['ORANGE'],
        EXPOSURE_DURATION=[0.36],
        IMAGE_TIME=['1979-03-03T10:03:47'],
    )
    _fake_reader(monkeypatch, voyager_module, {'summary': summary, 'index': index})
    frame = read_voyager_frames(Path('.'), 'JUPITER')[0]
    assert frame.product == 'VGISS_5xxx/VGISS_5115/DATA/C16XX/C1632653_GEOMED.IMG'


def _neptune_clear_index() -> SimpleNamespace:
    """The index rows of Neptune CLEAR C0965109 and C0965121, in different volumes."""
    return _table(
        VOLUME_NAME=['VGISS_8202', 'VGISS_8203'],
        FILE_SPECIFICATION_NAME=[
            'DATA/C09651XX/C0965109_RAW.LBL',
            'DATA/C09651XX/C0965121_RAW.LBL',
        ],
        INSTRUMENT_HOST_NAME=['VOYAGER 2', 'VOYAGER 2'],
        INSTRUMENT_NAME=['NARROW ANGLE CAMERA', 'NARROW ANGLE CAMERA'],
        FILTER_NAME=['CLEAR', 'CLEAR'],
        EXPOSURE_DURATION=[46.08, 2.88],
        IMAGE_TIME=['1989-06-28T04:37:40', '1989-06-28T04:47:16'],
    )


def _neptune_clear_frames(monkeypatch: pytest.MonkeyPatch) -> dict[str, PlanetFrame]:
    """The two frames of :func:`_neptune_clear_index`, by image ID."""
    summary = _table(
        FILE_SPECIFICATION_NAME=[
            'DATA/C09651XX/C0965109_RAW.LBL',
            'DATA/C09651XX/C0965121_RAW.LBL',
        ],
        TARGET_NAME=['NEPTUNE', 'NEPTUNE'],
        **{k: v * 2 for k, v in _SUMMARY_VALUES.items()},
    )
    _fake_reader(monkeypatch, voyager_module, {'summary': summary, 'index': _neptune_clear_index()})
    return {f.image_id: f for f in read_voyager_frames(Path('.'), 'NEPTUNE')}


def test_a_voyager_frame_starts_its_exposure_before_the_index_image_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The index time is the shutter close, so the start is the time less the exposure."""
    frames = _neptune_clear_frames(monkeypatch)
    assert frames['C0965109'].time == '1989-06-28T04:36:53.920'
    assert frames['C0965121'].time == '1989-06-28T04:47:13.120'


def test_two_voyager_frames_576_seconds_apart_by_image_time_are_619_seconds_apart_by_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C0965109 and C0965121 are 576 s apart at shutter close, 619.2 s at start."""
    frames = _neptune_clear_frames(monkeypatch)
    first, second = clock_s(frames['C0965109']), clock_s(frames['C0965121'])
    assert first is not None
    assert second is not None
    assert second - first == pytest.approx(619.2)
    assert second - first >= PICK_SPACING_S


def _voyager_frame_without_an_exposure(monkeypatch: pytest.MonkeyPatch) -> PlanetFrame:
    """The Voyager reader's frame of an index row whose exposure is masked."""
    summary = _table(
        FILE_SPECIFICATION_NAME=['DATA/C1XX/C100_RAW.LBL'],
        TARGET_NAME=['NEPTUNE'],
        **_SUMMARY_VALUES,
    )
    index = _table(
        VOLUME_NAME=['VGISS_8202'],
        FILE_SPECIFICATION_NAME=['DATA/C1XX/C100_RAW.LBL'],
        INSTRUMENT_HOST_NAME=['VOYAGER 2'],
        INSTRUMENT_NAME=['NARROW ANGLE CAMERA'],
        FILTER_NAME=['CLEAR'],
        EXPOSURE_DURATION=[0.0],
        IMAGE_TIME=['1989-06-28T04:37:40'],
    )
    index.column_masks['EXPOSURE_DURATION'][0] = True
    _fake_reader(monkeypatch, voyager_module, {'summary': summary, 'index': index})
    return read_voyager_frames(Path('.'), 'NEPTUNE')[0]


def test_a_voyager_frame_without_an_exposure_has_no_start_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A frame without an exposure has no start, so its time is empty."""
    frame = _voyager_frame_without_an_exposure(monkeypatch)
    assert frame.exposure_s is None
    assert frame.time == ''


def test_a_voyager_frame_without_an_exposure_is_left_out_for_its_exposure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The missing exposure is reported before the empty start time."""
    frame = _voyager_frame_without_an_exposure(monkeypatch)
    windows = {'VGISS': [(datetime(1989, 1, 1), datetime(1989, 12, 31))]}
    assert unusable_reason(frame, windows) == 'no_exposure'


def test_a_voyager_frame_carries_the_volume_of_its_own_index_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each frame carries the volume of its products, not the cumulative volume."""
    frames = _neptune_clear_frames(monkeypatch)
    assert frames['C0965109'].volume == 'VGISS_8202'
    assert frames['C0965121'].volume == 'VGISS_8203'


class _MoonBackplane:
    """A backplane stand-in whose moon masks are fixed arrays, or raise for some moons."""

    def __init__(self, covered: dict[str, np.ndarray | None]) -> None:
        self.covered = covered

    def where_intercepted(self, moon: str) -> np.ndarray:
        """The moon's mask, raising ``KeyError`` for a moon whose entry is None."""
        mask = self.covered[moon]
        if mask is None:
            raise KeyError(moon)
        return mask

    def where_inside_shadow(self, _body: str, moon: str) -> np.ndarray:
        """The moon's shadow mask, raising ``KeyError`` for a moon whose entry is None."""
        return self.where_intercepted(moon)


def test_moon_masks_join_the_masks_of_the_candidates() -> None:
    """The front masks join in one array, the shadow masks in another, and none fails."""
    io = np.zeros((4, 4), dtype=bool)
    io[0, 0] = True
    europa = np.zeros((4, 4), dtype=bool)
    europa[1, 1] = True
    hidden, shadowed, failed = moon_masks(
        _MoonBackplane({'IO': io, 'EUROPA': europa}), 'JUPITER', ['IO'], ['EUROPA'], (4, 4)
    )
    assert hidden.sum() == 1
    assert hidden[0, 0]
    assert shadowed.sum() == 1
    assert shadowed[1, 1]
    assert failed == []


def test_a_candidate_moon_whose_backplane_raises_is_reported_as_failed() -> None:
    """Raising front and shadow masks are both listed, and the other masks apply."""
    io = np.zeros((4, 4), dtype=bool)
    io[0, 0] = True
    backplane = _MoonBackplane({'IO': io, 'EUROPA': None, 'GANYMEDE': None})
    hidden, _, failed = moon_masks(backplane, 'JUPITER', ['IO', 'EUROPA'], ['GANYMEDE'], (4, 4))
    assert hidden[0, 0]
    assert failed == ['front EUROPA', 'shadow GANYMEDE']


def test_a_frame_whose_candidate_moon_mask_fails_is_rejected_with_the_moon_named(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The measurement stops with ``moon_mask_failed`` and lists the failed moon."""
    import oops.backplane

    shape = (4, 4)
    ones = np.full(shape, 0.5)

    class Backplane(_MoonBackplane):
        def __init__(self, _obs: Any) -> None:
            super().__init__({'IO': None})

        def incidence_angle(self, _body: str) -> np.ndarray:
            return ones

        emission_angle = phase_angle = incidence_angle

        def where_intercepted(self, moon: str) -> np.ndarray:
            if moon == 'JUPITER':
                return np.ones(shape, dtype=bool)
            return super().where_intercepted(moon)

    obs = SimpleNamespace(subfields={'if_scale': 1e-4}, data=ones, midtime=0.0)
    monkeypatch.setattr('spindoctor.obs.ObsVoyagerISS.from_file', staticmethod(lambda *_a: obs))
    monkeypatch.setattr(oops.backplane, 'Backplane', Backplane)
    monkeypatch.setattr(voyager_module, 'moon_candidates', lambda *_a: (['IO'], []))
    result = measure_voyager_frame(_frame_of_product(), Path('/volumes'))
    assert result.reason == 'moon_mask_failed'
    assert result.moons_failed == ('front IO',)
    assert result.pixels is None


def test_a_voyager_pixel_at_the_missing_data_marker_is_passed_as_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only a GEOMED pixel at the camera block's marker, 0, is marked missing."""
    import oops.backplane
    import vicar

    shape = (4, 4)
    data = np.full(shape, 0.5)
    data[1, 2] = 0.0

    class Backplane(_MoonBackplane):
        def __init__(self, _obs: Any) -> None:
            super().__init__({})

        def incidence_angle(self, _body: str) -> np.ndarray:
            return np.full(shape, 0.5)

        emission_angle = phase_angle = incidence_angle

        def where_intercepted(self, _moon: str) -> np.ndarray:
            return np.ones(shape, dtype=bool)

    seen: dict[str, Any] = {}

    def select(_iof: np.ndarray, _disc: Any, _geometry: Any, **masks: Any) -> str:
        seen.update(masks)
        return 'pixels'

    block = SimpleNamespace(noise=SimpleNamespace(marker=lambda: 0.0))
    obs = SimpleNamespace(subfields={'if_scale': 1e-4}, data=data, midtime=0.0, inst_config=block)

    class RawImage:
        data_2d = np.zeros((800, 800))

        @classmethod
        def from_file(cls, *_args: Any, **_kwargs: Any) -> RawImage:
            return cls()

    monkeypatch.setattr('spindoctor.obs.ObsVoyagerISS.from_file', staticmethod(lambda *_a: obs))
    monkeypatch.setattr(oops.backplane, 'Backplane', Backplane)
    monkeypatch.setattr(vicar, 'VicarImage', RawImage)
    monkeypatch.setattr(voyager_module, 'moon_candidates', lambda *_a: ([], []))
    monkeypatch.setattr(np, 'loadtxt', lambda *_a, **_k: None)
    monkeypatch.setattr(
        voyager_module, 'saturation_on_geomed_grid', lambda *_a: np.zeros(shape, dtype=bool)
    )
    monkeypatch.setattr(voyager_module, 'locate_disc_pixels', select)
    measure_voyager_frame(_frame_of_product(), Path('/volumes'))
    assert np.argwhere(seen['missing']).tolist() == [[1, 2]]


def _curve_frame(
    name: str, phase: float, *, rank: int = 0, k: float = 0.85, coefficient: float = 0.6,
    margin: float = 4.0, time_s: float | None = None, ranked_bin: int = 0,
) -> CurveFrame:  # fmt: skip
    """A measured frame of pixels on Minnaert's law at ``k``, with a little scatter."""
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    inc = rng.uniform(5.0, 80.0, 3000)
    em = rng.uniform(5.0, 80.0, 3000)
    mu0, mu = np.cos(np.radians(inc)), np.cos(np.radians(em))
    iof = coefficient * mu0**k * mu ** (k - 1.0) * np.exp(rng.normal(0.0, 0.01, 3000))
    pixels = DiscPixels(
        LimbShift(ok=True, n=100), margin, 1, 1, 0, inc, em, np.full(3000, phase), iof
    )
    return CurveFrame(name, rank, pixels, time_s, ranked_bin)


def _bin_frames(low: float, count: int, **changes: Any) -> list[CurveFrame]:
    """``count`` frames in the bin that starts at ``low`` degrees, with their ranks."""
    return [_curve_frame(f'{low}_{i}', low + 1.0 + i, rank=i, **changes) for i in range(count)]


def test_a_curves_exponent_is_the_median_free_exponent_of_its_frames() -> None:
    """Frames drawn with k = 0.7 give a curve with k = 0.7."""
    curve = build_curve(_bin_frames(15.0, 3, k=0.7))
    assert curve is not None
    assert curve.k == pytest.approx(0.7)


def test_a_bins_coefficient_is_the_median_of_its_frames() -> None:
    """Frames of K 0.5, 0.6, and 0.9 give a bin value of 0.6."""
    frames = [
        _curve_frame(f'f{i}', 20.0 + i, rank=i, coefficient=c)
        for i, c in enumerate([0.5, 0.6, 0.9])
    ]
    curve = build_curve(frames)
    assert curve is not None
    assert curve.bins[0].coefficient == pytest.approx(0.6, abs=0.002)


def test_a_bin_with_two_frames_is_not_in_the_curve() -> None:
    """The bin of 2 frames lies outside the run of the bins that have 3."""
    curve = build_curve([*_bin_frames(15.0, 3), *_bin_frames(30.0, 3), *_bin_frames(45.0, 2)])
    assert curve is not None
    assert [(b.phase_min_deg, b.phase_max_deg) for b in curve.bins] == [(15.0, 30.0), (30.0, 45.0)]


def test_the_curve_takes_the_longest_run_of_bins_and_lists_every_run() -> None:
    """Runs of 1 and 2 bins give the run of 2, and both runs are reported."""
    curve = build_curve([*_bin_frames(15.0, 3), *_bin_frames(60.0, 3), *_bin_frames(75.0, 3)])
    assert curve is not None
    assert [b.phase_min_deg for b in curve.bins] == [60.0, 75.0]
    assert [r[2] for r in curve.runs] == [1, 2]


def test_a_bin_takes_the_first_five_valid_frames_in_rank_order() -> None:
    """Seven valid frames in a bin leave out the last two in rank order."""
    curve = build_curve(_bin_frames(15.0, 7))
    assert curve is not None
    assert curve.bins[0].frames == PICKS_PER_BIN
    assert curve.bins[0].image_ids == tuple(f'15.0_{i}' for i in range(5))


def test_frames_of_equal_rank_are_taken_whatever_their_order() -> None:
    """Frames of equal rank are taken in the same order whatever their input order.

    Frames ranked 0 to 2 in two bins all fall in one measured bin, which takes the same 5
    frames in either input order.  Of the two frames ranked 2, the one from the lower bin
    is taken.
    """
    frames = [
        _curve_frame(f'{index}_{rank}', 16.0 + 3 * rank + index, rank=rank, ranked_bin=index,
                     coefficient=0.5 + 0.1 * index)
        for index in (1, 2)
        for rank in range(3)
    ]  # fmt: skip
    forward = build_curve(frames)
    reverse = build_curve(frames[::-1])
    assert forward is not None
    assert reverse is not None
    assert sorted(forward.bins[0].image_ids) == ['1_0', '1_1', '1_2', '2_0', '2_1']
    assert reverse.bins[0].image_ids == forward.bins[0].image_ids


def test_a_bin_keeps_its_frames_ten_minutes_apart_when_backups_allow() -> None:
    """Frames within 4 minutes of the first are passed over for frames hours later."""
    times = [0.0, 120.0, 240.0, 7200.0, 14400.0, 21600.0, 28800.0]
    frames = [_curve_frame(f'15.0_{i}', 16.0 + i, rank=i, time_s=t) for i, t in enumerate(times)]
    curve = build_curve(frames)
    assert curve is not None
    assert curve.bins[0].image_ids == tuple(f'15.0_{i}' for i in (0, 3, 4, 5, 6))


def test_a_bin_short_of_spaced_frames_takes_the_farthest_waiting_ones() -> None:
    """The first frame and two close ones all enter the bin, the farther one first."""
    times = [0.0, 60.0, 300.0]
    frames = [_curve_frame(f'15.0_{i}', 16.0 + i, rank=i, time_s=t) for i, t in enumerate(times)]
    curve = build_curve(frames)
    assert curve is not None
    assert curve.bins[0].image_ids == ('15.0_0', '15.0_2', '15.0_1')


def test_a_frame_over_the_limb_margin_limit_gives_way_to_a_backup() -> None:
    """A frame with a 20 px margin is rejected and the sixth frame takes its place."""
    frames = _bin_frames(15.0, 6)
    frames[0] = _curve_frame('15.0_0', 16.0, rank=0, margin=20.0)
    curve = build_curve(frames)
    assert curve is not None
    assert curve.rejected == {'15.0_0': 'poor_fit'}
    assert '15.0_5' in curve.bins[0].image_ids


def test_a_run_spanning_under_15_degrees_pools_into_one_bin_between_the_rounded_limits() -> None:
    """Two bins' frames at 14.25 to 16.45 degrees form one bin, edges 14.2 and 16.5."""
    frames = [
        *(_curve_frame(f'a{i}', 14.25 + 0.3 * i, rank=i) for i in range(3)),
        *(_curve_frame(f'b{i}', 15.25 + 0.6 * i, rank=i) for i in range(3)),
    ]
    curve = build_curve(frames)
    assert curve is not None
    assert len(curve.bins) == 1
    assert curve.bins[0].frames == 6
    assert curve.bins[0].phase_min_deg == pytest.approx(14.2)
    assert curve.bins[0].phase_max_deg == pytest.approx(16.5)


def test_a_run_spanning_5_degrees_across_two_bins_gives_one_bin() -> None:
    """Frames at 12 to 17 degrees fall in two nominal bins and pool into one."""
    frames = [
        _curve_frame(f'f{i}', p, rank=i) for i, p in enumerate([12.0, 13.0, 14.0, 15.5, 16.0, 17.0])
    ]
    curve = build_curve(frames)
    assert curve is not None
    assert [(b.phase_min_deg, b.phase_max_deg, b.frames) for b in curve.bins] == [(12.0, 17.0, 6)]


def test_a_run_spanning_15_degrees_keeps_its_nominal_bins() -> None:
    """Frames at 16 to 31 degrees span 15 degrees and keep the two 15 degree bins."""
    frames = [*_bin_frames(15.0, 3), *_bin_frames(30.0, 3)]
    curve = build_curve(frames)
    assert curve is not None
    assert [(b.phase_min_deg, b.phase_max_deg) for b in curve.bins] == [(15.0, 30.0), (30.0, 45.0)]


def test_frames_at_one_phase_give_a_pooled_bin_one_rounding_unit_each_side() -> None:
    """Three frames at 15.5 degrees give a curve bin from 15.4 to 15.6 degrees."""
    frames = [_curve_frame(f'f{i}', 15.5, rank=i) for i in range(3)]
    curve = build_curve(frames)
    assert curve is not None
    assert curve.bins[0].phase_min_deg < curve.bins[0].phase_max_deg
    assert curve.bins[0].phase_min_deg == pytest.approx(15.4)
    assert curve.bins[0].phase_max_deg == pytest.approx(15.6)
    assert curve.measured_min_deg == pytest.approx(15.5)
    assert curve.measured_max_deg == pytest.approx(15.5)


def test_the_measured_range_runs_from_the_first_bins_least_to_the_last_bins_greatest() -> None:
    """The range is the first bin's smallest and the last bin's largest phase."""
    curve = build_curve([*_bin_frames(15.0, 3), *_bin_frames(30.0, 3)])
    assert curve is not None
    assert curve.measured_min_deg == 16.0
    assert curve.measured_max_deg == 33.0


def test_no_frames_give_no_curve() -> None:
    """An empty set of frames does not give a curve."""
    assert build_curve([]) is None


def _affine_tiepoints(low: float = 1.0, high: float = 1000.0) -> np.ndarray:
    """Reseau marks of a mapping from an 800 px raw frame to the 1000 px GEOMED grid."""
    out = np.linspace(low, high, 11)
    lines, samples = np.meshgrid(out, out, indexing='ij')
    raw_lines = (lines - 0.5) / 1.25 + 0.5
    raw_samples = (samples - 0.5) / 1.25 + 0.5
    return np.column_stack([lines.ravel(), samples.ravel(), raw_lines.ravel(), raw_samples.ravel()])


def test_a_saturated_block_lands_at_its_scaled_place_on_the_geomed_grid() -> None:
    """A 20 px block at raw rows and columns 100 to 119 covers GEOMED 125 to 149."""
    raw = np.zeros((800, 800), dtype=bool)
    raw[100:120, 100:120] = True
    mask = saturation_on_geomed_grid(raw, _affine_tiepoints())
    assert mask.shape == (1000, 1000)
    assert mask[137, 137]
    assert not mask[100, 100]
    assert not mask[500, 500]
    assert 25 * 25 <= mask.sum() <= 28 * 28


def test_a_pixel_outside_the_reseau_marks_takes_the_nearest_mark() -> None:
    """Marks from 200 to 800 map the corner from the nearest mark, at raw 160."""
    raw = np.zeros((800, 800), dtype=bool)
    raw[150:170, 150:170] = True
    mask = saturation_on_geomed_grid(raw, _affine_tiepoints(200.0, 800.0))
    assert mask[5, 5]
    assert not mask[900, 900]


def _frame_of_product(**changes: Any) -> PlanetFrame:
    """A Voyager frame with a product path."""
    return _frame(product='VGISS_5xxx/VGISS_5115/DATA/C16XX/C1632653_GEOMED.IMG', **changes)


def test_a_frame_whose_labels_give_no_if_factor_is_left_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A frame is left out when no label gives an I/F factor.

    The observation class raises ValueError for such a frame.
    """

    def refuse(*_args: Any, **_kwargs: Any) -> Any:
        raise ValueError('no label of the image gives an I/F factor; Voyager ISS images ...')

    monkeypatch.setattr('spindoctor.obs.ObsVoyagerISS.from_file', staticmethod(refuse))
    result = measure_voyager_frame(_frame_of_product(), Path('/volumes'))
    assert result.reason == 'no_if_factor'
    assert result.pixels is None


def test_another_value_error_of_the_observation_class_is_not_hidden(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A ValueError that is not about the I/F factor reaches the caller."""

    def refuse(*_args: Any, **_kwargs: Any) -> Any:
        raise ValueError('the label is damaged')

    monkeypatch.setattr('spindoctor.obs.ObsVoyagerISS.from_file', staticmethod(refuse))
    with pytest.raises(ValueError, match='the label is damaged'):
        measure_voyager_frame(_frame_of_product(), Path('/volumes'))


def _fake_spice(
    monkeypatch: pytest.MonkeyPatch, positions: dict[tuple[str, str], tuple[float, float, float]]
) -> None:
    """Make ``cspyce.spkpos`` return positions by target and observer, refusing others.

    The kernels give every moon radii of 30, 25, and 20 km.
    """
    import cspyce
    import oops  # noqa: F401  (its first import builds cspyce aliases, which need the real spkpos)

    def spkpos(target: str, _et: float, _frame: str, _abcorr: str, observer: str) -> Any:
        try:
            return np.array(positions[(target, observer)]), 0.0
        except KeyError:
            raise RuntimeError(f'no kernel data for {target}') from None

    monkeypatch.setattr(cspyce, 'spkpos', spkpos)
    monkeypatch.setattr(cspyce, 'bodvrd', lambda _body, _item: np.array((30.0, 25.0, 20.0)))


_PLANET = ('JUPITER', 'VOYAGER 1')
_SUN = ('SUN', 'JUPITER')


def test_a_moon_between_the_camera_and_the_planet_is_a_front_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A moon on the line to a planet 1e6 km away, at 5e5 km, may cover the disc."""
    _fake_spice(
        monkeypatch,
        {
            _PLANET: (1e6, 0, 0),
            _SUN: (-1e8, 0, 0),
            ('IO', 'VOYAGER 1'): (5e5, 0, 0),
            ('IO', 'JUPITER'): (-5e5, 0, 0),
        },
    )
    front, _ = moon_candidates(0.0, 'JUPITER', 'VOYAGER 1', 71492.0)
    assert front == ['IO']


def test_a_moon_beyond_the_planet_is_not_a_front_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A moon behind the planet cannot cover its disc."""
    _fake_spice(
        monkeypatch,
        {
            _PLANET: (1e6, 0, 0),
            _SUN: (-1e8, 0, 0),
            ('IO', 'VOYAGER 1'): (1.5e6, 0, 0),
            ('IO', 'JUPITER'): (5e5, 0, 0),
        },
    )
    front, _ = moon_candidates(0.0, 'JUPITER', 'VOYAGER 1', 71492.0)
    assert front == []


def test_a_moon_between_the_sun_and_the_planet_is_a_shadow_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A moon on the Sun's side, within a planet radius of the axis, shadows the disc."""
    _fake_spice(
        monkeypatch,
        {
            _PLANET: (1e6, 0, 0),
            _SUN: (-1e8, 0, 0),
            ('IO', 'VOYAGER 1'): (1e6, 3e5, 0),
            ('IO', 'JUPITER'): (-4e5, 3e4, 0),
        },
    )
    _, shadow = moon_candidates(0.0, 'JUPITER', 'VOYAGER 1', 71492.0)
    assert shadow == ['IO']


def test_a_moon_is_tested_at_its_own_radius(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ganymede, 2,631.2 km in radius, shadows the disc 2,615 km beyond the planet's edge."""
    _fake_spice(
        monkeypatch,
        {
            _PLANET: (1e6, 0, 0),
            _SUN: (-1e8, 0, 0),
            ('GANYMEDE', 'JUPITER'): (-4e5, 71492.0 + 2615.0, 0),
        },
    )
    _, shadow = moon_candidates(0.0, 'JUPITER', 'VOYAGER 1', 71492.0)
    assert shadow == ['GANYMEDE']


def test_a_moons_radius_is_the_largest_of_its_table_radii() -> None:
    """Io's table radii are 1,829.4, 1,819.4, and 1,815.7 km."""
    assert moon_radius_km('IO') == pytest.approx(1829.4)


def test_a_moon_without_table_radii_takes_the_kernels_largest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Metis has no radii in the body-shape table, so the kernels' 30 km is taken."""
    _fake_spice(monkeypatch, {})
    assert moon_radius_km('METIS') == pytest.approx(30.0)


def test_a_moon_missing_from_the_kernels_is_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    """A moon without kernel data is not a front or a shadow candidate."""
    _fake_spice(monkeypatch, {_PLANET: (1e6, 0, 0), _SUN: (-1e8, 0, 0)})
    assert moon_candidates(0.0, 'JUPITER', 'VOYAGER 1', 71492.0) == ([], [])


def test_every_configured_moon_of_a_planet_is_a_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Naiad, a configured Neptune moon, can shadow the disc."""
    _fake_spice(
        monkeypatch,
        {
            ('NEPTUNE', 'VOYAGER 2'): (1e6, 0, 0),
            ('SUN', 'NEPTUNE'): (-1e8, 0, 0),
            ('NAIAD', 'VOYAGER 2'): (1e6, 2e4, 0),
            ('NAIAD', 'NEPTUNE'): (-4e4, 2e4, 0),
        },
    )
    _, shadow = moon_candidates(0.0, 'NEPTUNE', 'VOYAGER 2', 24764.0)
    assert shadow == ['NAIAD']


@pytest.mark.parametrize(('light_time', 'expected'), [(111.0, ['IO']), (0.0, [])])
def test_the_shadow_is_tested_at_the_planets_light_time_epoch(
    monkeypatch: pytest.MonkeyPatch, light_time: float, expected: list[str]
) -> None:
    """The shadow is tested at the planet's light-time epoch.

    Io is 80,000 km off the Sun axis at reception and 68,900 km one light time earlier.
    """
    import cspyce
    import oops  # noqa: F401  (its first import builds cspyce aliases, which need the real spkpos)

    def spkpos(target: str, et: float, _frame: str, _abcorr: str, observer: str) -> Any:
        if (target, observer) == _PLANET:
            return np.array((1e6, 0.0, 0.0)), light_time
        if (target, observer) == _SUN:
            return np.array((-1e8, 0.0, 0.0)), 0.0
        if (target, observer) == ('IO', 'JUPITER'):
            return np.array((-4e5, 8e4 + 100.0 * (et - 1000.0), 0.0)), 0.0
        if (target, observer) == ('IO', 'VOYAGER 1'):
            return np.array((1e6, 3e5, 0.0)), 0.0
        raise RuntimeError(f'no kernel data for {target}')

    monkeypatch.setattr(cspyce, 'spkpos', spkpos)
    _, shadow = moon_candidates(1000.0, 'JUPITER', 'VOYAGER 1', 71492.0)
    assert shadow == expected


def test_a_failed_shadow_lookup_keeps_the_front_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Io in front stays a candidate when its position from the planet is lacking."""
    _fake_spice(
        monkeypatch,
        {_PLANET: (1e6, 0, 0), _SUN: (-1e8, 0, 0), ('IO', 'VOYAGER 1'): (5e5, 0, 0)},
    )
    assert moon_candidates(0.0, 'JUPITER', 'VOYAGER 1', 71492.0) == (['IO'], [])


def test_a_failed_front_lookup_keeps_the_shadow_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Io shadowing the planet stays a candidate without its position from the camera."""
    _fake_spice(
        monkeypatch,
        {_PLANET: (1e6, 0, 0), _SUN: (-1e8, 0, 0), ('IO', 'JUPITER'): (-4e5, 3e4, 0)},
    )
    assert moon_candidates(0.0, 'JUPITER', 'VOYAGER 1', 71492.0) == ([], ['IO'])


def _scattered_frame(name: str, rank: int, k: float, n_outliers: int, n: int) -> CurveFrame:
    """A frame of ``n`` pixels at 20 degrees, the first ``n_outliers`` far off the law.

    The outliers are at 150 degrees of phase, so a mean over all the pixels differs from
    one over those kept by the fits.
    """
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    inc = rng.uniform(5.0, 80.0, n)
    em = rng.uniform(5.0, 80.0, n)
    mu0, mu = np.cos(np.radians(inc)), np.cos(np.radians(em))
    log_iof = np.log(0.6 * mu0**k * mu ** (k - 1.0)) + rng.normal(0.0, 0.01, n)
    log_iof[:n_outliers] += rng.choice([-0.4, 0.4], n_outliers)
    phase = np.where(np.arange(n) < n_outliers, 150.0, 20.0)
    pixels = DiscPixels(LimbShift(ok=True, n=100), 4.0, 1, 1, 0, inc, em, phase, np.exp(log_iof))
    return CurveFrame(name, rank, pixels)


def test_a_frames_bin_phase_is_the_mean_over_the_pixels_kept_by_its_fit() -> None:
    """Frames with outliers at 150 degrees are binned at the 20 degrees of the rest."""
    frames = [_scattered_frame(f'f{i}', i, 0.85, 300, 2500) for i in range(5)]
    curve = build_curve(frames)
    assert curve is not None
    assert curve.bins[0].phases_deg == pytest.approx((20.0,) * 5)


def test_a_free_exponent_from_a_fit_keeping_too_few_pixels_is_left_out_of_the_median() -> None:
    """Free fits that keep about 1,400 of the 1,500 pixels needed are left out."""
    frames = [_scattered_frame(f'g{i}', i, 0.65, 200, 1600) for i in range(5)]
    assert build_curve(frames) is None


def _polymath_values() -> tuple[Any, Any]:
    """A polymath Scalar and Boolean of three values with the middle one masked."""
    import polymath

    mask = np.array([False, True, False])
    return (
        polymath.Scalar(np.radians(np.array([10.0, 20.0, 30.0])), mask=mask),
        polymath.Boolean(np.array([True, True, True]), mask=mask),
    )


def test_a_masked_polymath_angle_is_nan_in_degrees() -> None:
    """The masked middle angle is NaN and the others convert."""
    angle, _ = _polymath_values()
    degrees = backplane_degrees(angle)
    assert degrees[0] == pytest.approx(10.0)
    assert np.isnan(degrees[1])
    assert degrees[2] == pytest.approx(30.0)


def test_a_masked_polymath_boolean_is_false() -> None:
    """The masked middle value of a Boolean is False and the others stay True."""
    _, flags = _polymath_values()
    assert backplane_mask(flags).tolist() == [True, False, True]


def test_the_ranked_list_gives_each_bins_picks_then_its_backups_in_phase_order() -> None:
    """Eight frames of one bin: the five picks first, the three others after, by phase."""
    frames = _frames_at([15.0 + 1.5 * i for i in range(8)])
    rows = ranked_frames(pick_frames(frames))
    assert [r['rank'] for r in rows] == list(range(8))
    assert [r['primary'] for r in rows] == [True] * 5 + [False] * 3
    assert {r['bin'] for r in rows} == {1}
    backups = [r['phase_deg'] for r in rows if not r['primary']]
    assert backups == sorted(backups)
    assert {r['image_id'] for r in rows} == {f.image_id for f in frames}


def test_the_ranked_list_leaves_out_a_bin_of_fewer_than_three_candidates() -> None:
    """A bin of two frames is not listed, and a bin of three is."""
    rows = ranked_frames(pick_frames(_frames_at([1.0, 2.0, 16.0, 17.0, 18.0])))
    assert {r['bin'] for r in rows} == {1}


def test_the_ranked_list_carries_at_most_the_backup_limit_after_the_picks() -> None:
    """A bin of 40 frames lists its 5 picks and 25 backups."""
    rows = ranked_frames(pick_frames(_frames_at([15.0 + 0.3 * i for i in range(40)])))
    assert len(rows) == PICKS_PER_BIN + MAX_BACKUPS_PER_BIN


def test_the_coverage_table_returns_the_ranked_list_of_each_group() -> None:
    """The group's ranked rows hold the picks of its selection, in the same bin."""
    _, selected, ranked = coverage_table(_frames_at([15.0 + 1.5 * i for i in range(8)]), _WINDOWS)
    key = ('JUPITER', 'VGISS', 'VG1 ISSWA', 'GREEN')
    first = [r['image_id'] for r in ranked[key] if r['primary']]
    assert sorted(first) == sorted(f.image_id for f in selected[key])
    assert len(ranked[key]) == 8


def test_the_selection_file_carries_the_ranked_list_and_the_measurement_rule(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``main`` writes the ranked rows and the stopping rule beside the picks."""
    frames = _frames_at([15.0 + 1.5 * i for i in range(8)])
    monkeypatch.setattr(
        planet_frames_module, '_readers', lambda: {'VGISS': lambda _root, _body: frames}
    )
    monkeypatch.setattr(planet_frames_module, 'spice_windows', lambda: _WINDOWS)
    out = tmp_path / 'selection.json'
    assert main([str(tmp_path), '--body', 'URANUS', '--merge-cameras', '--out', str(out)]) == 0
    payload = json.loads(out.read_text())
    assert payload['measurement_rule'] == MEASUREMENT_RULE
    assert len(payload['ranked']['JUPITER|VGISS|all|GREEN']) == 8


@pytest.mark.skipif(not hasattr(time, 'tzset'), reason='time.tzset is Unix-only')
def test_a_time_without_an_offset_is_read_as_utc(monkeypatch: pytest.MonkeyPatch) -> None:
    """The start time of 1989-06-28T00:00:00 is the same instant in any local zone."""
    monkeypatch.setenv('TZ', 'America/Los_Angeles')
    time.tzset()
    try:
        assert (
            clock_s(_frame(time='1989-06-28T00:00:00.000'))
            == datetime(1989, 6, 28, tzinfo=UTC).timestamp()
        )
    finally:
        monkeypatch.undo()
        time.tzset()


def test_a_frame_listed_twice_is_counted_once_by_the_coverage_table() -> None:
    """Two listings of the same mission and image identifier give a single frame in the group."""
    frames = _frames_at([15.0 + 1.5 * i for i in range(8)])
    rows, _, ranked = coverage_table([*frames, frames[0], frames[3]], _WINDOWS)
    assert rows[0].frames == 8
    assert len(ranked[('JUPITER', 'VGISS', 'VG1 ISSWA', 'GREEN')]) == 8


def test_a_frame_offered_twice_to_a_curve_is_fitted_once() -> None:
    """The measured set of a curve lists each image identifier once."""
    frames = _bin_frames(15.0, 3)
    curve = build_curve([*frames, frames[1]])
    assert curve is not None
    assert curve.measured_ids == tuple(sorted(f.image_id for f in frames))


def test_the_curve_record_carries_the_curve_and_measured_frame_identifiers() -> None:
    """A fourth, rejected frame is in the measured set and outside the curve's frames."""
    frames = [*_bin_frames(15.0, 3), _curve_frame('bad', 20.0, rank=3, margin=100.0)]
    curve = build_curve(frames)
    assert curve is not None
    record = curve_record(curve)
    assert record['measured_ids'] == sorted(f.image_id for f in frames)
    assert record['curve_ids'] == ['15.0_0', '15.0_1', '15.0_2']


def test_a_group_with_a_curve_records_it_with_the_frames_attempted() -> None:
    """The record of three good frames carries the curve and the attempted frames."""
    record = group_record(_bin_frames(15.0, 3), ['15.0_2', 'lost', '15.0_0', '15.0_1'])
    assert record['attempted_ids'] == ['15.0_0', '15.0_1', '15.0_2', 'lost']
    assert record['curve_ids'] == ['15.0_0', '15.0_1', '15.0_2']


def test_a_group_whose_frames_gave_no_pixels_records_that_no_frame_was_measured() -> None:
    """A group of two frames without pixels has no curve and lists both as attempted."""
    record = group_record([], ['a', 'b'])
    assert record['no_curve'] == 'no_frame_measured'
    assert record['attempted_ids'] == ['a', 'b']


def test_a_group_without_a_free_exponent_records_why_it_has_no_curve() -> None:
    """Three frames at 125 degrees lack a free exponent, so the group has no curve."""
    frames = [_curve_frame(f'h{i}', 125.0 + i, rank=i) for i in range(3)]
    record = group_record(frames, [f.image_id for f in frames])
    assert record['no_curve'] == 'no_free_exponent'
    assert record['exponent'] is None


def test_a_group_without_a_bin_of_three_records_its_exponent_and_frames() -> None:
    """Two good frames and one over the margin limit do not fill a bin with 3."""
    frames = [*_bin_frames(15.0, 2), _curve_frame('bad', 20.0, rank=2, margin=100.0)]
    record = group_record(frames, [f.image_id for f in frames])
    assert record['no_curve'] == 'no_bin_of_3_usable_frames'
    assert record['exponent'] == pytest.approx(0.85)
    assert record['measured_ids'] == ['15.0_0', '15.0_1', 'bad']
    assert record['rejected'] == {'bad': 'poor_fit'}


def test_a_lorri_frame_carries_the_path_of_its_fits_product(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The product is the label path from the PDS3 index with the FITS suffix.

    The path lies below the frame's volume.
    """
    spec = ['data/20070108_003059/lor_1_sci.lbl']
    _fake_reader(
        monkeypatch,
        lorri_module,
        {
            'summary': _table(FILE_SPECIFICATION_NAME=spec, TARGET_NAME=['JUPITER'],
                              **_SUMMARY_VALUES),
            'index': _table(FILE_SPECIFICATION_NAME=spec, START_TIME=['2007-01-08T00:00:00']),
            'supplemental_index': _table(
                FILE_SPECIFICATION_NAME=spec, BINNING_MODE=['1x1'], EXPOSURE_DURATION=[0.003]
            ),
        },
    )  # fmt: skip
    frame = read_lorri_frames(Path('.'), 'JUPITER')[0]
    assert frame.product == 'NHxxLO_xxxx/NHJULO_2001/data/20070108_003059/lor_1_sci.fit'


def test_a_lorri_frame_without_a_start_time_has_an_empty_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A masked start time in the PDS3 index leaves the frame's time empty."""
    spec = ['data/20070108_003059/lor_1_sci.lbl']
    index = _table(FILE_SPECIFICATION_NAME=spec, START_TIME=['UNK'])
    index.column_masks['START_TIME'][0] = True
    _fake_reader(
        monkeypatch,
        lorri_module,
        {
            'summary': _table(FILE_SPECIFICATION_NAME=spec, TARGET_NAME=['JUPITER'],
                              **_SUMMARY_VALUES),
            'index': index,
            'supplemental_index': _table(
                FILE_SPECIFICATION_NAME=spec, BINNING_MODE=['1x1'], EXPOSURE_DURATION=[0.003]
            ),
        },
    )  # fmt: skip
    assert read_lorri_frames(Path('.'), 'JUPITER')[0].time == ''


def _lorri_frame() -> PlanetFrame:
    """A LORRI frame of Jupiter with a product path."""
    return _frame(
        mission='NHLORRI',
        camera='LORRI 1x1',
        filter_name='PANCHROMATIC',
        calibration='dn_product',
        product='NHxxLO_xxxx/NHJULO_2001/data/a/lor_1_sci.fit',
    )


def _measure_lorri(
    monkeypatch: pytest.MonkeyPatch,
    *,
    factors: list[float],
    header: dict[str, float] | None = None,
    quality: np.ndarray | None = None,
    moon_failure: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """Measure a 5 by 5 LORRI stand-in frame of 2 DN and record the selection's input.

    Parameters:
        monkeypatch: The fixture that installs the stand-ins.
        factors: The factors of the observation's ``I/F`` calibrations (none or one).
        header: The FITS header's ``RSOLAR`` and ``RJUPITER``, both 1.0 when None.
        quality: The quality map, all zero when None.
        moon_failure: Whether Io is a front candidate whose mask raises.

    Returns:
        The measurement, and the arguments passed to the pixel selection (empty when it
        was not called).  The arguments include ``observer``, the spacecraft from which
        the moons were looked up.
    """
    import oops.backplane
    from oops.calibration import FlatCalib

    shape = (5, 5)
    obs = SimpleNamespace(
        subfields={
            'calibrations': [FlatCalib('I/F', f) for f in factors],
            'quality': np.zeros(shape, dtype=np.int32) if quality is None else quality,
            'header_dict': {'RSOLAR': 1.0, 'RJUPITER': 1.0} if header is None else header,
        },
        data=np.full(shape, 2.0, dtype='>f4'),
        midtime=0.0,
    )

    class Backplane(_MoonBackplane):
        def __init__(self, _obs: Any) -> None:
            super().__init__({'IO': None})

        def incidence_angle(self, _body: str) -> np.ndarray:
            return np.full(shape, 0.5)

        emission_angle = phase_angle = incidence_angle

        def where_intercepted(self, moon: str) -> np.ndarray:
            if moon == 'JUPITER':
                return np.ones(shape, dtype=bool)
            return super().where_intercepted(moon)

    seen: dict[str, Any] = {}

    def candidates(_et: float, _body: str, observer: str, _radius: float) -> Any:
        seen['observer'] = observer
        return (['IO'] if moon_failure else []), []

    def select(iof: np.ndarray, _disc: Any, _geometry: Any, **masks: Any) -> str:
        seen['iof'] = iof
        seen.update(masks)
        return 'pixels'

    monkeypatch.setattr(
        'spindoctor.obs.ObsNewHorizonsLORRI.from_file', staticmethod(lambda *_a: obs)
    )
    monkeypatch.setattr(oops.backplane, 'Backplane', Backplane)
    monkeypatch.setattr(lorri_module, 'moon_candidates', candidates)
    monkeypatch.setattr(lorri_module, 'locate_disc_pixels', select)
    return measure_lorri_frame(_lorri_frame(), Path('/volumes')), seen


def test_a_lorri_product_without_an_iof_calibration_is_left_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An observation with no ``I/F`` calibration gives ``no_if_factor`` and no pixels."""
    result, _ = _measure_lorri(monkeypatch, factors=[])
    assert result.reason == 'no_if_factor'
    assert result.pixels is None


def test_a_lorri_frame_is_converted_to_iof_by_its_calibration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Calibrated values of 2 DN with a factor of 0.25 select pixels at I/F 0.5."""
    result, seen = _measure_lorri(monkeypatch, factors=[0.25])
    assert result.if_scale == pytest.approx(0.25)
    assert seen['iof'] == pytest.approx(np.full((5, 5), 0.5))


def test_a_lorri_frames_iof_is_rescaled_to_a_jupiter_spectrum(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A LORRI frame's I/F is rescaled from ``RSOLAR`` to ``RJUPITER``.

    An I/F of 0.5 by ``RSOLAR`` 266,400 becomes 0.5 * 266,400 / 234,700 by ``RJUPITER``.
    """
    header = {'RSOLAR': 266400.0, 'RJUPITER': 234700.0}
    result, seen = _measure_lorri(monkeypatch, factors=[0.25], header=header)
    assert result.if_scale == pytest.approx(0.25 * 266400.0 / 234700.0)
    assert seen['iof'] == pytest.approx(np.full((5, 5), 0.5 * 266400.0 / 234700.0))


def test_a_lorri_product_without_rjupiter_is_left_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A header at the fill value -1e32 for ``RJUPITER`` gives ``no_if_factor``."""
    header = {'RSOLAR': 266400.0, 'RJUPITER': -1.0e32}
    result, _ = _measure_lorri(monkeypatch, factors=[0.25], header=header)
    assert result.reason == 'no_if_factor'


def test_a_lorri_frames_moons_are_looked_up_from_new_horizons(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The candidate moons are found from the spacecraft's SPICE name."""
    _, seen = _measure_lorri(monkeypatch, factors=[0.25])
    assert seen['observer'] == 'NEW HORIZONS'


def test_a_lorri_pixel_saturated_in_level_1_is_masked_with_its_neighbors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Quality flag 16 at the center masks the center and its four neighbors."""
    quality = np.zeros((5, 5), dtype=np.int32)
    quality[2, 2] = 16
    _, seen = _measure_lorri(monkeypatch, factors=[0.25], quality=quality)
    assert np.argwhere(seen['saturated']).tolist() == [[1, 2], [2, 1], [2, 2], [2, 3], [3, 2]]


def test_a_lorri_pixel_of_a_calibration_defect_is_masked_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Quality flag 2 (a flat-field defect) at the center masks only the center."""
    quality = np.zeros((5, 5), dtype=np.int32)
    quality[2, 2] = 2
    _, seen = _measure_lorri(monkeypatch, factors=[0.25], quality=quality)
    assert np.argwhere(seen['saturated']).tolist() == [[2, 2]]


def test_a_lorri_pixel_missing_from_level_1_is_passed_as_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Quality flag 32 at the center marks only the center missing, and not saturated."""
    quality = np.zeros((5, 5), dtype=np.int32)
    quality[2, 2] = 32
    _, seen = _measure_lorri(monkeypatch, factors=[0.25], quality=quality)
    assert np.argwhere(seen['missing']).tolist() == [[2, 2]]
    assert not seen['saturated'].any()


def test_a_lorri_frame_whose_candidate_moon_mask_fails_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A raising front mask gives ``moon_mask_failed`` and lists the moon."""
    result, seen = _measure_lorri(monkeypatch, factors=[0.25], moon_failure=True)
    assert result.reason == 'moon_mask_failed'
    assert result.moons_failed == ('front IO',)
    assert 'iof' not in seen


def _measure_cassini(
    monkeypatch: pytest.MonkeyPatch,
    *,
    conversion: str = '12BIT',
    raw: np.ndarray | None = None,
    calibrated: np.ndarray | None = None,
    moon_failure: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """Measure a 5 by 5 Cassini stand-in frame and record the selection's input.

    The raw product saturates at 1,500 DN, the level of a full frame at 95 electrons per
    DN in the narrow-angle camera, and its inverse lookup table gives 16 DN per 8-bit
    step.

    Parameters:
        monkeypatch: The fixture that installs the stand-ins.
        conversion: The raw label's ``DATA_CONVERSION_TYPE``.
        raw: The raw product's values, all 100 when None.
        calibrated: The calibrated product's I/F, all 0.5 when None.
        moon_failure: Whether Io is a front candidate whose mask raises.
    """
    import oops.backplane
    import util.star_photometry.cassini_iss_star_limits as star_limits

    shape = (5, 5)
    block = SimpleNamespace(noise=SimpleNamespace(marker=lambda: 0.0))
    seen: dict[str, Any] = {'paths': []}

    def from_file(path: str) -> Any:
        seen['paths'].append(path)
        if path.endswith('_CALIB.IMG'):
            data = np.full(shape, 0.5) if calibrated is None else calibrated
            return SimpleNamespace(data=data, midtime=0.0, inst_config=block)
        return SimpleNamespace(
            data=np.full(shape, 100) if raw is None else raw,
            dict={'DATA_CONVERSION_TYPE': conversion},
            saturation_level=lambda: 1500.0,
        )

    class Backplane(_MoonBackplane):
        def __init__(self, _obs: Any) -> None:
            super().__init__({'IO': None})

        def incidence_angle(self, _body: str) -> np.ndarray:
            return np.full(shape, 0.5)

        emission_angle = phase_angle = incidence_angle

        def where_intercepted(self, moon: str) -> np.ndarray:
            if moon == 'JUPITER':
                return np.ones(shape, dtype=bool)
            return super().where_intercepted(moon)

    def candidates(_et: float, _body: str, observer: str, _radius: float) -> Any:
        seen['observer'] = observer
        return (['IO'] if moon_failure else []), []

    def select(iof: np.ndarray, _disc: Any, _geometry: Any, **masks: Any) -> str:
        seen['iof'] = iof
        seen.update(masks)
        return 'pixels'

    monkeypatch.setattr('spindoctor.obs.ObsCassiniISS.from_file', staticmethod(from_file))
    monkeypatch.setattr(oops.backplane, 'Backplane', Backplane)
    monkeypatch.setattr(cassini_module, 'moon_candidates', candidates)
    monkeypatch.setattr(cassini_module, 'locate_disc_pixels', select)
    monkeypatch.setattr(star_limits, 'read_lut', lambda _path: np.arange(256) * 16.0)
    frame = _frame(
        mission='COISS',
        camera='ISSNA',
        filter_name='CL1+GRN',
        product='COISS_1xxx/COISS_1004/data/1_2/N100_1.IMG',
    )
    return measure_cassini_frame(frame, Path('/holdings/volumes')), seen


def test_a_cassini_frame_is_read_from_its_calibrated_product(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The calibrated product lies in the tree beside the volumes, with ``_CALIB`` added."""
    result, seen = _measure_cassini(monkeypatch)
    product = 'COISS_1xxx/COISS_1004/data/1_2/N100_1_CALIB.IMG'
    assert Path(seen['paths'][0]) == Path('/holdings/calibrated') / product
    assert seen['iof'] == pytest.approx(np.full((5, 5), 0.5))
    assert result.pixels == 'pixels'


def test_a_cassini_frames_moons_are_looked_up_from_cassini(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The candidate moons are found from the spacecraft's SPICE name."""
    _, seen = _measure_cassini(monkeypatch)
    assert seen['observer'] == 'CASSINI'


def test_a_cassini_12bit_pixel_at_the_saturation_level_is_masked_with_its_neighbors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A raw 1500 DN, the frame's saturation level, masks the pixel and its four neighbors."""
    raw = np.full((5, 5), 100)
    raw[2, 2] = 1500
    _, seen = _measure_cassini(monkeypatch, conversion='12BIT', raw=raw)
    assert np.argwhere(seen['saturated']).tolist() == [[1, 2], [2, 1], [2, 2], [2, 3], [3, 2]]


def test_a_cassini_12bit_pixel_below_the_saturation_level_is_kept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A raw value of 1499 DN, below the frame's saturation level, is not saturated."""
    raw = np.full((5, 5), 100)
    raw[2, 2] = 1499
    _, seen = _measure_cassini(monkeypatch, conversion='12BIT', raw=raw)
    assert not seen['saturated'].any()


def test_a_cassini_table_code_that_decodes_to_the_saturation_level_is_masked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The 8-bit code 94 of a ``TABLE`` frame decodes to 1504 DN, over the frame's level."""
    raw = np.full((5, 5), 10)
    raw[2, 2] = 94
    _, seen = _measure_cassini(monkeypatch, conversion='TABLE', raw=raw)
    assert seen['saturated'][2, 2]


def test_a_cassini_table_code_that_decodes_below_the_saturation_level_is_kept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The 8-bit code 93 of a ``TABLE`` frame decodes to 1488 DN, under the frame's level."""
    raw = np.full((5, 5), 10)
    raw[2, 2] = 93
    _, seen = _measure_cassini(monkeypatch, conversion='TABLE', raw=raw)
    assert not seen['saturated'].any()


def test_a_cassini_pixel_at_the_missing_data_marker_is_passed_as_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only a calibrated pixel at the camera block's marker, 0, is marked missing."""
    calibrated = np.full((5, 5), 0.5)
    calibrated[1, 3] = 0.0
    _, seen = _measure_cassini(monkeypatch, calibrated=calibrated)
    assert np.argwhere(seen['missing']).tolist() == [[1, 3]]


def test_a_cassini_frame_whose_candidate_moon_mask_fails_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A raising front mask gives ``moon_mask_failed`` and lists the moon."""
    result, seen = _measure_cassini(monkeypatch, moon_failure=True)
    assert result.reason == 'moon_mask_failed'
    assert result.moons_failed == ('front IO',)
    assert 'iof' not in seen


_CURVES_RECORD = Path(__file__).parents[1] / 'realism_results' / 'planet_curves.json'


@pytest.mark.parametrize('body', ['JUPITER', 'URANUS', 'NEPTUNE'])
def test_every_frame_of_a_committed_curve_lies_in_its_published_range(body: str) -> None:
    """Each curve of the albedo table matches one curve of the record, bin for bin.

    The phase of every frame behind that curve lies in the curve's published measured
    range, so the renderer does not warn at the phase of any frame fitted by the curve.
    """
    from spindoctor.config import DEFAULT_CONFIG

    record = json.loads(_CURVES_RECORD.read_text())
    measured = [value for key, value in record.items() if key.startswith(f'{body}|')]
    curves = DEFAULT_CONFIG.sky.bodies.albedo[body].minnaert_curves
    assert curves is not None
    for curve in curves:
        published = [
            (item.phase_min_deg, item.phase_max_deg, item.normal_albedo, item.frames)
            for item in curve.bins
        ]
        matches = [
            value
            for value in measured
            if value.get('k') == curve.minnaert_k
            and [
                (b['phase_min_deg'], b['phase_max_deg'], b['coefficient'], b['frames'])
                for b in value['bins']
            ]
            == published
        ]
        assert len(matches) == 1, curve.band
        phases = [phase for item in matches[0]['bins'] for phase in item['phases_deg']]
        assert min(phases) >= curve.measured_phase_min_deg, curve.band
        assert max(phases) <= curve.measured_phase_max_deg, curve.band
