"""Hermetic tests for ``spindoctor.cli.ck.voyager``."""

import cspyce
import pytest
from tests.spindoctor.cli.ck.ck_helpers import (
    ET0,
    VOYAGER_CAMERA_FRAME,
    VOYAGER_CK_FRAME_ID,
    KernelPool,
    axis_rotation,
    baseline_attitude,
    voyager_count_units,
)

from spindoctor.cli.ck.pointing import ImagePointing
from spindoctor.cli.ck.voyager import clock_stop_tick, count_text

_SCLK_ID = -31


def _pointing(published_stop_sclk: float | None) -> ImagePointing:
    """Build a pointing whose exposure ends at ``ET0`` and that publishes a count.

    Parameters:
        published_stop_sclk: The published stop count, or None.

    Returns:
        The pointing.
    """
    attitude = baseline_attitude(ET0)
    return ImagePointing(
        image_name='C1205021_GEOMED.IMG',
        cmatrix=axis_rotation(attitude[0], 0.01) @ attitude,
        cmatrix_original=attitude,
        camera_frame=VOYAGER_CAMERA_FRAME,
        ck_frame_id=VOYAGER_CK_FRAME_ID,
        start_et=ET0 - 1.0,
        stop_et=ET0,
        midtime_et=ET0 - 0.5,
        exposure_s=1.0,
        published_stop_sclk=published_stop_sclk,
    )


@pytest.mark.parametrize(
    ('units', 'text'),
    [(12050.35, '12050:21:001'), (13854.9995, '13854:59:777'), (13855.0, '13855:00:001')],
    ids=['frame-start', 'last-lines-of-a-unit', 'unit-boundary'],
)
def test_count_text_spells_a_count_the_way_the_clock_does(units: float, text: str) -> None:
    """The frame and line fields are the fractions of one leading unit.

    Parameters:
        units: The count in leading units.
        text: The count as clock text.
    """
    assert count_text(units) == text


def test_the_tick_of_a_count_is_the_tick_of_its_epoch(pool: KernelPool) -> None:
    """A count taken from an epoch encodes back to that epoch's tick."""
    epoch = ET0 + 100.0
    expected = round(float(cspyce.sce2c(_SCLK_ID, epoch)))
    assert clock_stop_tick(_pointing(voyager_count_units(epoch)), _SCLK_ID) == expected


def test_a_pointing_without_a_stop_count_has_no_tick(pool: KernelPool) -> None:
    """The record of an image is found by its count, so there is nothing to encode."""
    with pytest.raises(ValueError, match='records no spacecraft clock stop count'):
        clock_stop_tick(_pointing(None), _SCLK_ID)


def test_a_count_in_no_partition_has_no_tick(pool: KernelPool) -> None:
    """A count past the end of the clock's one partition is refused."""
    with pytest.raises(ValueError, match='lies in no partition'):
        clock_stop_tick(_pointing(65536.5), _SCLK_ID)
