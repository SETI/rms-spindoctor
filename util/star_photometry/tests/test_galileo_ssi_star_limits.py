"""Unit tests for selecting Galileo SSI star-field frames from the PDS3 index."""

from __future__ import annotations

from pathlib import Path

import pytest
from util.star_photometry.galileo_ssi_star_limits import galileo_frames
from util.star_photometry.tests.pds3_index import Column, write_index

_INDEX = [
    Column('VOLUME_ID', 7),
    Column('FILE_SPECIFICATION_NAME', 24),
    Column('TARGET_NAME', 12),
    Column('FILTER_NAME', 8),
    Column('EXPOSURE_DURATION', 10, 'ASCII_REAL', null='0.'),
    Column('GAIN_MODE_ID', 6),
    Column('COMPRESSION_TYPE', 8),
]
_SUPPLEMENT = [Column('FILE_SPECIFICATION_NAME', 24), Column('TELEMETRY_FORMAT_ID', 4)]


def _row(volume: str, name: str, target: str) -> dict[str, list[str] | str]:
    return {
        'VOLUME_ID': volume,
        'FILE_SPECIFICATION_NAME': f'RAW_CAL/{name}.LBL',
        'TARGET_NAME': target,
        'FILTER_NAME': 'CLEAR',
        'EXPOSURE_DURATION': '2000.0',
        'GAIN_MODE_ID': '100K',
        'COMPRESSION_TYPE': 'NONE',
    }


@pytest.fixture
def holdings(tmp_path: Path) -> Path:
    """Return a holdings root with a two-volume Galileo index and its supplement."""
    meta = tmp_path / 'metadata' / 'GO_0xxx' / 'GO_0999'
    meta.mkdir(parents=True)
    rows = [
        _row('GO_0002', 'C0003061100R', 'BLACK_SKY'),
        _row('GO_0002', 'C0003061200R', 'IO'),
        _row('GO_0003', 'C0003061300R', 'PLEIADES'),
    ]
    write_index(meta, 'GO_0999_index', _INDEX, rows)
    sup = [
        {'FILE_SPECIFICATION_NAME': r['FILE_SPECIFICATION_NAME'], 'TELEMETRY_FORMAT_ID': 'HIM'}
        for r in rows
    ]
    write_index(meta, 'GO_0999_supplemental_index', _SUPPLEMENT, sup)
    return tmp_path


def test_star_field_frames_of_every_volume_are_read_with_their_readout_format(
    holdings: Path,
) -> None:
    """A non-star target is dropped and the supplement gives each frame's mode."""
    frames = galileo_frames(holdings, ())
    assert [f.image_id for f in frames] == ['C0003061100R', 'C0003061300R']
    assert [f.mode for f in frames] == ['HIM', 'HIM']
    assert frames[0].texp == pytest.approx(2.0)


def test_only_the_named_volumes_are_read(holdings: Path) -> None:
    """A volume argument restricts the frames to that volume."""
    frames = galileo_frames(holdings, ('GO_0003',))
    assert [f.image_id for f in frames] == ['C0003061300R']
