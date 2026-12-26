"""Tests of what the realism match reads for a New Horizons LORRI frame beyond its label.

The product is a small FITS file written to a temporary directory, so CI runs the file.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from astropy.io import fits
from util.sim_realism.sim_realism_frames_nhlorri import lorri_frame_settings


def _product(tmp_path: Path, **cards: object) -> Path:
    """A LORRI science product, 4 x 4 pixels, whose header holds the cards given."""
    path = tmp_path / 'lor_0000000000_0x633_sci.fit'
    fits.PrimaryHDU(np.zeros((4, 4), dtype=np.float32), header=fits.Header(cards)).writeto(path)
    return path


def _read(path: Path) -> float:
    """The bias subtracted from a product, as the reader reports it."""
    settings = lorri_frame_settings(None, image_id='L', instrument='nhlorri', image_path=path)
    return settings.bias_subtracted_dn


def test_a_frame_whose_bias_was_subtracted_reads_the_header_level(tmp_path: Path) -> None:
    """The level is the header's median dark-column bias."""
    assert _read(_product(tmp_path, BIASCORR='PERFORM', BIASLEVL=542.0)) == 542.0


def test_a_subtracted_bias_with_an_unrecorded_level_is_unknown(tmp_path: Path) -> None:
    """A frame whose pipeline subtracted a bias and left out its level reads NaN."""
    assert math.isnan(_read(_product(tmp_path, BIASCORR='PERFORM')))


def test_a_frame_whose_bias_was_left_in_has_no_bias_subtracted(tmp_path: Path) -> None:
    """A frame whose pipeline omitted the step reads 0 whatever level its header gives."""
    assert _read(_product(tmp_path, BIASCORR='OMIT', BIASLEVL=542.0)) == 0.0
