"""Tests of the selection of a giant planet's frames for the photometry measurement."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import util.sim_realism.planet_frames_cassini as cassini_module
import util.sim_realism.planet_frames_galileo as galileo_module
import util.sim_realism.planet_frames_newhorizons as lorri_module
import util.sim_realism.planet_frames_voyager as voyager_module
from util.sim_realism.planet_frames import (
    BIN_EDGES_DEG,
    PICKS_PER_BIN,
    PlanetFrame,
    classify,
    coverage_table,
    epoch_in_windows,
    measured_range,
    measured_runs,
    pick_frames,
    spice_windows,
    unusable_reason,
)
from util.sim_realism.planet_frames_cassini import read_cassini_frames
from util.sim_realism.planet_frames_galileo import read_galileo_frames
from util.sim_realism.planet_frames_newhorizons import read_lorri_frames
from util.sim_realism.planet_frames_voyager import read_voyager_frames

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
    """A disc inside 0.92 of the frame whose emission runs from 2 to 89 degrees is whole."""
    assert classify(_frame()) == 'whole'


def test_a_disc_wider_than_the_frame_allowance_is_not_whole() -> None:
    """A disc of 400 px radius in an 800 px frame does not fit, and it is too large to be part."""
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
    """A disc under 150 px in radius is neither a whole-disc frame nor a part-disc frame."""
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
    """Galileo SSI has no window, so every time passes."""
    assert epoch_in_windows('GOSSI', '1990-01-01T00:00:00', _WINDOWS)


def test_a_time_outside_the_window_is_left_out() -> None:
    """A Voyager frame of 1981 lies outside the 1979 window."""
    assert not epoch_in_windows('VGISS', '1981-01-01T00:00:00', _WINDOWS)


def test_a_frame_with_no_time_is_left_out_when_its_mission_has_a_window() -> None:
    """A frame whose time is missing cannot be placed in a window."""
    assert not epoch_in_windows('VGISS', '', _WINDOWS)


def test_the_committed_windows_exclude_the_cassini_jupiter_flyby() -> None:
    """The Cassini window starts at the Saturn tour, after the 2000 flyby."""
    assert not epoch_in_windows('COISS', '2000-12-30T00:00:00', spice_windows())


def test_the_committed_windows_include_the_new_horizons_jupiter_flyby() -> None:
    """The LORRI window holds 2007 February."""
    assert epoch_in_windows('NHLORRI', '2007-02-28T00:00:00', spice_windows())


def test_a_frame_in_window_with_an_exposure_and_a_calibration_is_usable() -> None:
    """A frame that meets every rule has no reason to be left out."""
    assert unusable_reason(_frame(), _WINDOWS) is None


def test_a_frame_outside_the_window_is_left_out_for_spice() -> None:
    """The epoch is the first rule."""
    assert unusable_reason(_frame(time='1981-01-01T00:00:00'), _WINDOWS) == 'spice'


def test_a_frame_without_an_exposure_is_left_out() -> None:
    """A frame whose index leaves its exposure out cannot be put on a scale."""
    assert unusable_reason(_frame(exposure_s=None), _WINDOWS) == 'no_exposure'


def test_a_frame_with_only_a_raw_product_is_left_out() -> None:
    """A frame the archive does not calibrate is left out."""
    assert unusable_reason(_frame(calibration='raw_only'), _WINDOWS) == 'raw_only'


def test_a_frame_that_suits_no_class_is_left_out_for_geometry() -> None:
    """A frame whose summary fits no class is left out last."""
    assert unusable_reason(_frame(min_emission_deg=50.0), _WINDOWS) == 'geometry'


def _frames_at(phases: list[float], **changes: Any) -> list[PlanetFrame]:
    return [_frame(image_id=f'C{i}', phase_deg=phase, **changes) for i, phase in enumerate(phases)]


def test_a_bin_takes_at_most_five_frames_spread_over_its_phase() -> None:
    """Ten whole-disc frames in the 15 to 30 degree bin give five, the first and last among them."""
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
    rows, _ = coverage_table(frames, _WINDOWS)
    assert [r.camera for r in rows] == ['VG1 ISSNA', 'VG1 ISSWA']


def test_merging_cameras_groups_a_filters_frames_of_every_camera() -> None:
    """One filter on two cameras is one group, with both frames."""
    frames = [*_frames_at([1.0]), _frame(image_id='N', camera='VG1 ISSNA')]
    rows, _ = coverage_table(frames, _WINDOWS, merge_cameras=True)
    assert [(r.camera, r.frames) for r in rows] == [('all', 2)]


def test_the_coverage_counts_what_it_leaves_out_by_reason() -> None:
    """A frame outside the window and a frame without a product are counted apart."""
    frames = [
        _frame(image_id='A', time='1981-01-01T00:00:00'),
        _frame(image_id='B', calibration='raw_only'),
        _frame(image_id='C'),
    ]
    rows, _ = coverage_table(frames, _WINDOWS)
    assert rows[0].left_out == {'spice': 1, 'raw_only': 1}
    assert rows[0].frames == 1


def test_the_geometry_count_includes_frames_the_calibration_and_epoch_rule_out() -> None:
    """A raw-only frame with a good disc counts toward what the geometry would offer."""
    rows, _ = coverage_table([_frame(calibration='raw_only')], _WINDOWS)
    assert rows[0].geometry_ok == 1
    assert rows[0].frames == 0


def test_a_thin_group_is_flagged() -> None:
    """One frame in one bin is too thin to fit a curve."""
    rows, _ = coverage_table(_frames_at([1.0]), _WINDOWS)
    assert rows[0].thin


def test_a_group_with_two_bins_of_five_frames_is_not_thin() -> None:
    """Two bins with enough frames give a run of two and ten picked frames."""
    rows, _ = coverage_table(
        _frames_at([1.0 + 0.5 * i for i in range(5)] + [16.0 + i for i in range(5)]), _WINDOWS
    )
    assert not rows[0].thin


def test_a_group_whose_longest_run_spans_under_one_bin_is_thin() -> None:
    """Two bins of frames within 2 degrees of the 15 degree edge give no phase dependence."""
    phases = [13.0, 13.5, 14.0, 14.5, 14.9, 15.0, 15.2, 15.5, 15.8, 16.0]
    rows, _ = coverage_table(_frames_at(phases), _WINDOWS)
    assert rows[0].range_deg == (13.0, 16.0)
    assert rows[0].thin


def _table(**columns: list[Any]) -> SimpleNamespace:
    """A stand-in for a ``pdstable`` table with unmasked columns."""
    values = {name: np.array(column) for name, column in columns.items()}
    masks = {name: np.zeros(len(column), dtype=bool) for name, column in columns.items()}
    return SimpleNamespace(column_values=values, column_masks=masks)


def _fake_reader(monkeypatch: pytest.MonkeyPatch, module: Any, tables: dict[str, Any]) -> None:
    """Make a reader module's ``read_table`` return the table named in its label path."""

    def read(label: Any, _columns: Any) -> Any:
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
    """The index's CALIB row marks the image's I/F product, and the host is read per planet."""
    summary = _table(
        FILE_SPECIFICATION_NAME=['DATA/C1XX/C100_RAW.LBL', 'DATA/C1XX/C200_RAW.LBL'],
        TARGET_NAME=['JUPITER', 'JUPITER'],
        **{k: v * 2 for k, v in _SUMMARY_VALUES.items()},
    )
    index = _table(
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
        FILTER_NAME=[('CL1', 'GRN'), ('CL1', 'GRN')],
        EXPOSURE_DURATION=[20.0, 20.0],
        IMAGE_TIME=['2000-275T08:43:15.492', '2000-275T08:43:15.492'],
    )
    _fake_reader(monkeypatch, cassini_module, {'summary': summary, 'index': index})
    frames = read_cassini_frames(tmp_path, 'JUPITER')
    assert [f.filter_name for f in frames] == ['CL1+GRN']
    assert frames[0].exposure_s == pytest.approx(0.02)
    assert frames[0].time.startswith('2000-10-01T08:43:15')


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
        FILTER_NAME=[('CL1', 'GRN')],
        EXPOSURE_DURATION=[20.0],
        IMAGE_TIME=['2000-275T08:43:15.492'],
    )
    _fake_reader(monkeypatch, cassini_module, {'summary': summary, 'index': index})
    assert read_cassini_frames(tmp_path, 'JUPITER') == []


def test_a_galileo_frame_is_raw_only_with_its_exposure_in_seconds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The archive's product is the raw record, and the index gives milliseconds."""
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
        EXPOSURE_DURATION=[12.5],
        IMAGE_TIME=['1996-06-03T17:05:38.015Z'],
    )
    _fake_reader(monkeypatch, galileo_module, {'summary': summary, 'index': index})
    frames = read_galileo_frames(tmp_path, 'JUPITER')
    assert len(frames) == 1
    assert frames[0].calibration == 'raw_only'
    assert frames[0].exposure_s == pytest.approx(0.0125)
    assert frames[0].time == '1996-06-03T17:05:38.015'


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
