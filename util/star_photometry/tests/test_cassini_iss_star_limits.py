"""Unit tests for the Cassini ISS star-field measurement's frame selection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pdstable
import pytest
from filecache import FCPath, FileCache
from util.star_photometry.cassini_iss_star_limits import cassini_frames
from util.star_photometry.tests.pds3_index import Column, write_index

_COISS_COLUMNS = [
    Column('FILE_SPECIFICATION_NAME', 48),
    Column('VOLUME_ID', 11),
    Column('DATA_CONVERSION_TYPE', 8),
    Column('EXPOSURE_DURATION', 10, 'ASCII_REAL'),
    Column('FILTER_NAME', 5, items=2),
    Column('GAIN_MODE_ID', 24),
    Column('IMAGE_TIME', 25),
    Column('INSTRUMENT_ID', 7),
    Column('INSTRUMENT_MODE_ID', 6),
    Column('INST_CMPRS_TYPE', 12),
    Column('TARGET_NAME', 12),
    Column('SHUTTER_STATE_ID', 10),
    Column('MISSING_LINES', 11, 'ASCII_INTEGER', null='-2147483648'),
    Column('CALIBRATION_LAMP_STATE_FLAG', 5),
    Column('RINGS_FLAG', 5),
    Column('OBSERVATION_ID', 30),
    Column('VALID_MAXIMUM', 6, 'ASCII_INTEGER', items=2),
]


def _coiss_row(name: str, missing_lines: str) -> dict[str, list[str] | str]:
    """Return an index row of a frame the tool would keep, but for its MISSING_LINES."""
    return {
        'FILE_SPECIFICATION_NAME': f'data/1454725799_1455008789/{name}_1.IMG',
        'VOLUME_ID': 'COISS_2001',
        'DATA_CONVERSION_TYPE': '12BIT',
        'EXPOSURE_DURATION': '260.0',
        'FILTER_NAME': ['CL1', 'CL2'],
        'GAIN_MODE_ID': '29 ELECTRONS PER DN',
        'IMAGE_TIME': '2004-037T02:20:06.492',
        'INSTRUMENT_ID': 'ISSNA',
        'INSTRUMENT_MODE_ID': 'FULL',
        'INST_CMPRS_TYPE': 'LOSSLESS',
        'TARGET_NAME': 'STAR',
        'SHUTTER_STATE_ID': 'ENABLED',
        'MISSING_LINES': missing_lines,
        'CALIBRATION_LAMP_STATE_FLAG': 'OFF',
        'RINGS_FLAG': 'NO',
        'OBSERVATION_ID': 'ISS_000RI_TEST',
        'VALID_MAXIMUM': ['4095', '4095'],
    }


def test_frames_are_selected_from_the_index_by_label_column(tmp_path: Path) -> None:
    """A kept frame carries its vector columns as read through the label."""
    meta = tmp_path / 'metadata' / 'COISS_2xxx' / 'COISS_2999'
    meta.mkdir(parents=True)
    write_index(meta, 'COISS_2999_index', _COISS_COLUMNS, [_coiss_row('N1454726579', '0')])
    (meta / 'COISS_2999_inventory.csv').write_text('"N","N1454726579_1.IMG"\n')
    frames = cassini_frames(tmp_path, 8, 4)
    assert [f.image_id for f in frames] == ['N1454726579_1']
    assert frames[0].filter_name == 'CL1+CL2'
    assert frames[0].extra['valid_maximum'] == [4095.0, 4095.0]
    assert frames[0].texp == pytest.approx(0.26)


def test_a_frame_with_a_null_or_nonzero_missing_line_count_is_dropped(tmp_path: Path) -> None:
    """The label's null constant for MISSING_LINES and a positive count both drop a frame."""
    meta = tmp_path / 'metadata' / 'COISS_2xxx' / 'COISS_2999'
    meta.mkdir(parents=True)
    rows = [
        _coiss_row('N1454726001', '-2147483648'),
        _coiss_row('N1454726002', '5'),
        _coiss_row('N1454726003', '0'),
    ]
    write_index(meta, 'COISS_2999_index', _COISS_COLUMNS, rows)
    (meta / 'COISS_2999_inventory.csv').write_text('')
    frames = cassini_frames(tmp_path, 8, 4)
    assert [f.image_id for f in frames] == ['N1454726003_1']


def test_the_label_reaches_the_table_reader_as_a_path_object(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The label path is passed on as an FCPath that keeps the caller's file cache."""
    meta = tmp_path / 'metadata' / 'COISS_2xxx' / 'COISS_2999'
    meta.mkdir(parents=True)
    write_index(meta, 'COISS_2999_index', _COISS_COLUMNS, [_coiss_row('N1454726579', '0')])
    (meta / 'COISS_2999_inventory.csv').write_text('')
    seen: list[str | Path | FCPath] = []
    real = pdstable.PdsTable

    def spy(label: str | Path | FCPath, **kwargs: Any) -> pdstable.PdsTable:
        seen.append(label)
        return real(label, **kwargs)

    monkeypatch.setattr('util.star_photometry.cassini_iss_star_limits.PdsTable', spy)
    cache = FileCache('star_limits_test', cache_root=tmp_path / 'cache', delete_on_exit=True)
    cassini_frames(FCPath(tmp_path, filecache=cache), 8, 4)
    label = seen[0]
    assert isinstance(label, FCPath)
    assert label.filecache is cache
