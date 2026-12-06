"""Unit tests for the Cassini ISS star-field measurement's raw-image decoding."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from filecache import FCPath
from numpy.typing import NDArray
from util.star_photometry.cassini_iss_star_limits import decode_raw, read_lut

#: A stand-in inverse lookup table: 12-bit DN 10 times the 8-bit DN, plus one.
LUT: NDArray[np.float64] = 10.0 * np.arange(256, dtype=np.float64) + 1.0


def test_a_table_encoded_image_is_decoded_through_the_lookup_table() -> None:
    """Each 8-bit value is replaced by its table entry."""
    decoded = decode_raw(np.array([[3, 255]], dtype=np.uint8), 'TABLE', LUT)
    assert decoded.tolist() == [[31.0, 2551.0]]


def test_a_missing_pixel_of_a_table_encoded_image_stays_zero() -> None:
    """A stored 0 marks a missing pixel, not the table's first entry."""
    decoded = decode_raw(np.array([[0, 1]], dtype=np.uint8), 'TABLE', LUT)
    assert decoded.tolist() == [[0.0, 11.0]]


def test_a_twelve_bit_image_is_read_as_it_is() -> None:
    """A 12BIT image's values are already 12-bit DN."""
    decoded = decode_raw(np.array([[0, 4095]], dtype=np.uint16), '12BIT', LUT)
    assert decoded.tolist() == [[0.0, 4095.0]]


def test_an_eight_bit_truncated_image_is_refused() -> None:
    """An 8LSB image kept only the low 8 bits, so it cannot be decoded."""
    with pytest.raises(ValueError, match="unsupported DATA_CONVERSION_TYPE '8LSB'"):
        decode_raw(np.zeros((1, 1)), '8LSB', LUT)


def test_the_lookup_table_is_read_through_a_file_cache_path(tmp_path: Path) -> None:
    """The table is read from an ``FCPath``, which also stands for a URL."""
    table = tmp_path / 'lut.tab'
    table.write_text('\\begindata\n' + '\n'.join(str(i) for i in range(256)) + '\n')
    values = read_lut(FCPath(table))
    assert values.tolist() == [float(i) for i in range(256)]


def test_the_lookup_table_is_read_from_a_string_path(tmp_path: Path) -> None:
    """The table is read from a plain string path as well."""
    table = tmp_path / 'lut.tab'
    table.write_text('\\begindata\n' + '\n'.join(str(i) for i in range(256)) + '\n')
    values = read_lut(str(table))
    assert values.tolist() == [float(i) for i in range(256)]


def test_a_lookup_table_of_the_wrong_length_is_refused(tmp_path: Path) -> None:
    """The table must hold one value per 8-bit DN."""
    table = tmp_path / 'lut.tab'
    table.write_text('\\begindata\n1\n2\n')
    with pytest.raises(ValueError, match='holds 2 values, not 256'):
        read_lut(FCPath(table))
