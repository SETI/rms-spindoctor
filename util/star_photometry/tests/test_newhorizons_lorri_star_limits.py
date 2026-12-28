"""Unit tests for selecting New Horizons LORRI star-field frames from the PDS3 index."""

from __future__ import annotations

from pathlib import Path

from util.star_photometry.newhorizons_lorri_star_limits import SPICE_WINDOWS, lorri_frames
from util.star_photometry.tests.pds3_index import Column, write_index

_COLUMNS = [
    Column('VOLUME_ID', 11),
    Column('FILE_SPECIFICATION_NAME', 48),
    Column('TARGET_NAME', 12),
    Column('START_TIME', 23),
    Column('BINNING_MODE', 3),
    Column('EXPOSURE_DURATION', 8, 'ASCII_REAL'),
    Column('INSTRUMENT_COMPRESSION_TYPE', 8),
    Column('OBSERVATION_DESC', 30),
]


def _row(name: str, start: str, exposure: str) -> dict[str, list[str] | str]:
    return {
        'VOLUME_ID': 'NHLALO_2001',
        'FILE_SPECIFICATION_NAME': f'data/20060224_000310/{name}_sci.lbl',
        'TARGET_NAME': 'NGC 3532',
        'START_TIME': start,
        'BINNING_MODE': '1x1',
        'EXPOSURE_DURATION': exposure,
        'INSTRUMENT_COMPRESSION_TYPE': 'LOSSLESS',
        'OBSERVATION_DESC': 'Star cluster field',
    }


def test_frames_inside_the_kernel_window_with_an_exposure_are_kept(tmp_path: Path) -> None:
    """A frame before the kernel window, and one with no exposure, are dropped."""
    meta = tmp_path / 'metadata' / 'NHxxLO_xxxx' / 'NHxxLO_2999'
    meta.mkdir(parents=True)
    rows = [
        _row('lor_0001', '2006-01-01T00:00:00.000', '0.1'),
        _row('lor_0002', '2007-03-01T00:00:00.000', '0.0'),
        _row('lor_0003', '2007-03-01T00:00:00.000', '0.1'),
    ]
    write_index(meta, 'NHxxLO_2999_supplemental_index', _COLUMNS, rows)
    frames = lorri_frames(tmp_path, 8)
    assert [f.image_id for f in frames] == ['lor_0003_sci']
    assert frames[0].extra['volume'] == 'NHLALO_2001'


def test_the_spice_window_runs_to_the_last_frame_of_the_archive() -> None:
    """The window ends on 2021 September 30, after the Pluto flyby."""
    assert SPICE_WINDOWS[-1][1] == '2021-09-30'
