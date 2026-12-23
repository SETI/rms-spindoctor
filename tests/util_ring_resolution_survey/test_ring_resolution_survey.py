"""Tests for the pure functions of the ring resolution survey.

The survey lives in ``util/cohort_curation/ring_resolution_survey.py``, outside the
importable package, and is loaded under its own module name.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

_PATH = (
    Path(__file__).resolve().parents[2] / 'util' / 'cohort_curation' / 'ring_resolution_survey.py'
)


def _load() -> ModuleType:
    """Load the survey module under a unique name."""
    spec = importlib.util.spec_from_file_location('ring_resolution_survey', _PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


survey = _load()


def _frame(camera: str, finest: float, coarsest: float, opening: float) -> dict[str, object]:
    """Return a synthetic frame record."""
    return {
        'camera': camera,
        'finest_kmpp': finest,
        'coarsest_kmpp': coarsest,
        'opening_deg': opening,
    }


def test_band_labels() -> None:
    """Band labels name closed bands and the open last band."""
    labels = survey.band_labels((0.0, 2.0, 25.0, np.inf))
    assert labels == ['0-2', '2-25', '25+']


def test_overlaps_span() -> None:
    """A radius range overlaps the span when it reaches into it from either side."""
    rmin = np.array([10.0, 60.0, 150.0, 80.0, 10.0])
    rmax = np.array([50.0, 90.0, 200.0, 120.0, 300.0])
    got = survey.overlaps_span(rmin, rmax, (70.0, 140.0))
    assert got.tolist() == [False, True, False, True, True]


def test_resolution_statistic_values() -> None:
    """Each statistic picks the finest, the geometric mean, or the coarsest."""
    finest = np.array([4.0])
    coarsest = np.array([16.0])
    assert survey.resolution_statistic(finest, coarsest, 'finest').tolist() == [4.0]
    assert survey.resolution_statistic(finest, coarsest, 'geometric').tolist() == [8.0]
    assert survey.resolution_statistic(finest, coarsest, 'coarsest').tolist() == [16.0]


def test_resolution_statistic_unknown() -> None:
    """An unknown statistic name is refused with the valid names."""
    with pytest.raises(ValueError, match='Unknown resolution statistic'):
        survey.resolution_statistic(np.array([1.0]), np.array([2.0]), 'mean')


def test_band_counts_edges() -> None:
    """A value on an edge belongs to the band above it, and the last band is open."""
    values = np.array([0.5, 2.0, 24.9, 25.0, 5000.0])
    counts = survey.band_counts(values, (0.0, 2.0, 25.0, np.inf))
    assert counts == [1, 2, 2]


def test_joint_counts_places_each_frame() -> None:
    """The joint table counts frames by resolution row and opening column."""
    res = np.array([1.0, 30.0, 30.0])
    opening = np.array([3.0, 3.0, 90.0])
    table = survey.joint_counts(
        res, opening, resolution_edges=(0.0, 25.0, np.inf), opening_edges=(0.0, 5.0, 90.0)
    )
    assert table.tolist() == [[1, 0], [1, 1]]


def test_threshold_sides() -> None:
    """A frame at the threshold counts on the annulus side."""
    finer, coarser = survey.threshold_sides(np.array([10.0, 25.0, 40.0]), 25.0)
    assert (finer, coarser) == (1, 2)


def test_doy_to_iso_date() -> None:
    """A day-of-year image time converts to an ISO date."""
    assert survey.doy_to_iso_date('2004-037T02:07:06.498') == '2004-02-06'


def test_in_epoch_windows() -> None:
    """An image time is covered only inside a window."""
    windows = [['2004-01-01', '2004-12-31']]
    assert survey.in_epoch_windows('2004-100T00:00:00', windows)
    assert not survey.in_epoch_windows('2005-001T00:00:00', windows)


def test_camera_name() -> None:
    """Instrument identifiers map to camera names."""
    assert survey.camera_name('ISSNA') == 'NAC'
    assert survey.camera_name('ISSWA ') == 'WAC'


def test_report_counts_a_tiny_table() -> None:
    """The report states the frame count and the sides of the threshold."""
    frames = [_frame('NAC', 3.0, 5.0, -10.0), _frame('WAC', 100.0, 400.0, 2.0)]
    text = survey.report(frames)
    assert 'Selected frames: 2' in text
    assert 'all: 1 finer than 25 km/px (edge route), 1 at or coarser' in text


def _write_table(directory: Path, name: str, fields: list[tuple[str, str, str]]) -> None:
    """Write a one-row comma-delimited PDS3 table and its label.

    Each field is a column name, its PDS3 data type, and its text.  Character text is
    quoted in the table, as the archive tables do, with the quotes outside the column's bytes.
    """
    cells = [f'"{text}"' if kind == 'CHARACTER' else text for _, kind, text in fields]
    row = ','.join(cells)
    start = 1
    objects = []
    for (column, kind, text), cell in zip(fields, cells, strict=True):
        quote = int(kind == 'CHARACTER')
        objects.append(
            f'OBJECT = COLUMN\n NAME = {column}\n DATA_TYPE = {kind}\n'
            f' START_BYTE = {start + quote}\n BYTES = {len(text)}\nEND_OBJECT = COLUMN\n'
        )
        start += len(cell) + 1
    (directory / f'{name}.tab').write_text(row + '\r\n')
    (directory / f'{name}.lbl').write_text(
        'PDS_VERSION_ID = PDS3\nRECORD_TYPE = FIXED_LENGTH\n'
        f'RECORD_BYTES = {len(row) + 2}\nFILE_RECORDS = 1\n'
        f'^TABLE = "{name}.tab"\nOBJECT = TABLE\n INTERCHANGE_FORMAT = ASCII\n'
        f' ROWS = 1\n COLUMNS = {len(fields)}\n ROW_BYTES = {len(row) + 2}\n'
        + ''.join(objects)
        + 'END_OBJECT = TABLE\nEND\n'
    )


def test_load_frames_takes_the_volume_from_the_volume_id_column(tmp_path: Path) -> None:
    """A file specification is relative to its volume, so the volume name is its own column."""
    spec = 'data/1454725799_1455008789/N1454729699_1.LBL'
    _write_table(
        tmp_path,
        'COISS_2999_ring_summary',
        [
            ('VOLUME_ID', 'CHARACTER', 'COISS_2008'),
            ('FILE_SPECIFICATION_NAME', 'CHARACTER', spec),
            ('MINIMUM_RING_RADIUS', 'ASCII_REAL', '80000.00'),
            ('MAXIMUM_RING_RADIUS', 'ASCII_REAL', '140000.0'),
            ('FINEST_RADIAL_RESOLUTION', 'ASCII_REAL', '3.000000'),
            ('COARSEST_RADIAL_RESOLUTION', 'ASCII_REAL', '5.000000'),
            ('OBSERVER_RING_OPENING_ANGLE', 'ASCII_REAL', '-10.0000'),
        ],
    )
    _write_table(
        tmp_path,
        'COISS_2999_index',
        [
            ('FILE_SPECIFICATION_NAME', 'CHARACTER', spec),
            ('IMAGE_TIME', 'CHARACTER', '2004-100T00:00:00.000'),
            ('SHUTTER_STATE_ID', 'CHARACTER', 'ENABLED'),
            ('CALIBRATION_LAMP_STATE_FLAG', 'CHARACTER', 'OFF'),
            ('FILTER_NAME', 'CHARACTER', 'CL1'),
            ('INSTRUMENT_ID', 'CHARACTER', 'ISSNA'),
        ],
    )
    frames = survey.load_frames(
        metadata_dir=tmp_path, span=(90000.0, 100000.0), windows=[['2004-01-01', '2004-12-31']]
    )
    assert [f['volume_dir'] for f in frames] == ['COISS_2008']


def test_write_csv_of_no_frames_replaces_a_stale_file_with_a_header(tmp_path: Path) -> None:
    """A run that selects no frame leaves a header-only file, not the last run's rows."""
    path = tmp_path / 'frames.csv'
    path.write_text('stale\nrow\n')
    survey.write_csv([], path)
    assert path.read_text().splitlines() == [','.join(survey.CSV_COLUMNS)]


def test_main_writes_the_csv_when_no_frame_matches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The command line replaces a stale CSV file when no frame matches."""
    path = tmp_path / 'frames.csv'
    path.write_text('stale\nrow\n')
    monkeypatch.setenv('PDS3_HOLDINGS_DIR', str(tmp_path))
    monkeypatch.setattr(survey, 'load_frames', lambda **_: [])
    monkeypatch.setattr(survey, 'report', lambda frames: 'no frames')
    assert survey.main(['--csv', str(path)]) == 0
    assert path.read_text().splitlines() == [','.join(survey.CSV_COLUMNS)]
