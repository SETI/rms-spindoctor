"""Hermetic tests for the Voyager frozen-attitude side of the assignment step.

A Voyager observation frame is frozen from a single pointing lookup at the
image's own spacecraft clock stop count, within a few ticks of it, so
reproducing its baseline means making the same lookup: the same clock tick, the
same tolerance, the same fixed platform-to-camera rotation on top.  The count
can fall minutes after the exposure.  These tests write discrete baselines
around that count and pin how far the lookup reaches and that the coverage
filter admits a kernel whose record lies minutes from the exposure.
"""

from pathlib import Path

import cspyce
import pytest
from tests.spindoctor.cli.ck.assignment_helpers import (
    VOYAGER_KERNEL_NAME,
    VOYAGER_MIDTIME_ET,
    VOYAGER_SCLK_ID,
    WRONG_RAD,
    image_entry,
    own_record_et,
    turned,
    voyager_entry,
    voyager_recorded,
    write_candidate,
    write_discrete_candidate,
)
from tests.spindoctor.cli.ck.ck_helpers import (
    VOYAGER_CAMERA_FRAME,
    VOYAGER_CK_FRAME_ID,
    VOYAGER_CK_TOLERANCE_TICKS,
    KernelPool,
)

from spindoctor.cli.ck.assignment import assign_images
from spindoctor.cli.ck.images import OmissionReason
from spindoctor.cli.ck.index import build_ck_index

# A record this many ticks from the image's count is inside the host's tolerance,
# and this many is beyond it.
_INSIDE_TICKS = float(VOYAGER_CK_TOLERANCE_TICKS) - 5.0
_BEYOND_TICKS = float(VOYAGER_CK_TOLERANCE_TICKS) + 5.0


def _record_after(offset_ticks: float) -> float:
    """Return the epoch of a record some ticks after the image's own count.

    Parameters:
        offset_ticks: Whole ticks after the count.

    Returns:
        TDB seconds past J2000.
    """
    tick = float(cspyce.sce2c(VOYAGER_SCLK_ID, own_record_et())) + offset_ticks
    return float(cspyce.sct2e(VOYAGER_SCLK_ID, tick))


def _midtime_record_et() -> float:
    """Return the epoch of a record on the whole tick nearest the exposure midtime."""
    tick = round(float(cspyce.sce2c(VOYAGER_SCLK_ID, VOYAGER_MIDTIME_ET)))
    return float(cspyce.sct2e(VOYAGER_SCLK_ID, float(tick)))


def test_a_baseline_holding_a_record_at_the_images_count_reproduces(
    pool: KernelPool, tmp_path: Path
) -> None:
    """A record minutes after the exposure, at the image's count, pairs the kernel."""
    root = tmp_path / 'CK'
    write_discrete_candidate(root, VOYAGER_KERNEL_NAME, record_ets=[own_record_et()])
    index = build_ck_index([root], frozen_objects=frozenset({VOYAGER_CK_FRAME_ID}))
    assignments = assign_images([voyager_entry(recorded_et=own_record_et())], index)
    assert assignments[0].baseline is not None
    assert assignments[0].baseline.basename == VOYAGER_KERNEL_NAME


def test_a_record_at_the_midtime_does_not_stand_in_for_the_one_at_the_count(
    pool: KernelPool, tmp_path: Path
) -> None:
    """Another image's record at the exposure midtime is not what the host reads.

    The kernel holds a record at the midtime as well as one at the count, with
    a different attitude, and the image recorded the attitude at its count.
    """
    root = tmp_path / 'CK'
    write_discrete_candidate(
        root, VOYAGER_KERNEL_NAME, record_ets=[_midtime_record_et(), own_record_et()]
    )
    index = build_ck_index([root], frozen_objects=frozenset({VOYAGER_CK_FRAME_ID}))
    assignments = assign_images([voyager_entry(recorded_et=own_record_et())], index)
    assert assignments[0].baseline is not None


def test_a_baseline_without_a_record_at_the_count_does_not_reproduce(
    pool: KernelPool, tmp_path: Path
) -> None:
    """A kernel holding only the midtime's record has nothing at the image's count."""
    root = tmp_path / 'CK'
    write_discrete_candidate(root, VOYAGER_KERNEL_NAME, record_ets=[_midtime_record_et()])
    index = build_ck_index([root], frozen_objects=frozenset({VOYAGER_CK_FRAME_ID}))
    assignments = assign_images([voyager_entry(recorded_et=_midtime_record_et())], index)
    assert assignments[0].omission_reason is OmissionReason.NO_REPRODUCING_BASELINE


def test_a_baseline_holding_another_attitude_does_not_reproduce(
    pool: KernelPool, tmp_path: Path
) -> None:
    """A kernel with records at the count that holds another attitude is not the baseline."""
    root = tmp_path / 'CK'
    write_candidate(
        root,
        VOYAGER_KERNEL_NAME,
        ck_frame_id=VOYAGER_CK_FRAME_ID,
        sclk_id=VOYAGER_SCLK_ID,
        attitude=turned(WRONG_RAD),
        start_et=own_record_et() - 1.0,
    )
    index = build_ck_index([root], frozen_objects=frozenset({VOYAGER_CK_FRAME_ID}))
    assignments = assign_images([voyager_entry(recorded_et=own_record_et())], index)
    assert assignments[0].omission_reason is OmissionReason.NO_REPRODUCING_BASELINE


def test_a_record_within_the_hosts_tolerance_of_the_count_reproduces(
    pool: KernelPool, tmp_path: Path
) -> None:
    """The lookup answers with a record a few ticks from the count, as the host's does."""
    record_et = _record_after(_INSIDE_TICKS)
    root = tmp_path / 'CK'
    write_discrete_candidate(root, VOYAGER_KERNEL_NAME, record_ets=[record_et])
    index = build_ck_index([root], frozen_objects=frozenset({VOYAGER_CK_FRAME_ID}))
    assignments = assign_images([voyager_entry(recorded_et=record_et)], index)
    assert assignments[0].baseline is not None


def test_a_record_beyond_the_hosts_tolerance_of_the_count_does_not_reproduce(
    pool: KernelPool, tmp_path: Path
) -> None:
    """A record farther from the count than the host looks is not read, so nothing pairs."""
    record_et = _record_after(_BEYOND_TICKS)
    root = tmp_path / 'CK'
    write_discrete_candidate(root, VOYAGER_KERNEL_NAME, record_ets=[record_et])
    index = build_ck_index([root], frozen_objects=frozenset({VOYAGER_CK_FRAME_ID}))
    assignments = assign_images([voyager_entry(recorded_et=record_et)], index)
    assert assignments[0].omission_reason is OmissionReason.NO_REPRODUCING_BASELINE


def test_a_frozen_image_with_no_clock_count_is_refused(pool: KernelPool, tmp_path: Path) -> None:
    """The record of an image is found by its count, so an image without one stops the run."""
    root = tmp_path / 'CK'
    write_discrete_candidate(root, VOYAGER_KERNEL_NAME, record_ets=[own_record_et()])
    index = build_ck_index([root], frozen_objects=frozenset({VOYAGER_CK_FRAME_ID}))
    entry = image_entry(
        cmatrix_original=voyager_recorded(own_record_et()),
        kernels=(VOYAGER_KERNEL_NAME,),
        ck_frame_id=VOYAGER_CK_FRAME_ID,
        camera_frame=VOYAGER_CAMERA_FRAME,
    )
    with pytest.raises(ValueError, match='does not record a clock count'):
        assign_images([entry], index)


def test_a_frozen_image_with_no_lookup_tolerance_is_refused(
    pool: KernelPool, tmp_path: Path
) -> None:
    """The reach of the host's lookup is its recorded tolerance, so an image without one stops."""
    root = tmp_path / 'CK'
    write_discrete_candidate(root, VOYAGER_KERNEL_NAME, record_ets=[own_record_et()])
    index = build_ck_index([root], frozen_objects=frozenset({VOYAGER_CK_FRAME_ID}))
    entry = voyager_entry(recorded_et=own_record_et(), ck_tolerance_ticks=None)
    with pytest.raises(ValueError, match='does not record a lookup tolerance'):
        assign_images([entry], index)
