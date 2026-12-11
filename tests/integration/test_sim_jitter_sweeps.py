"""Pointing-jitter sweep invariants.

Each sweep under ``sim_sweeps/`` named ``jitter_*`` drives one catalog scene by
varying the width of a pointing-jitter track and navigates every step.  The checks are
split from ``test_sim_sweeps`` to keep that module under the line limit; they follow
the same rule, a single-draw tripwire on the scene's own noise draw whose docstring
records the spread measured over other draws.

Run in-process, so the module is ``@pytest.mark.integration``.
"""

import functools
from pathlib import Path

import pytest

from tests.integration.sim_sweep import SweepRow, load_sweep, run_sweep

pytestmark = [pytest.mark.integration, pytest.mark.sim_integration]

_SWEEPS_ROOT = Path(__file__).parent / 'sim_sweeps'
_RECOVERY_TOLERANCE_PX = 0.5


@functools.cache
def _cached_rows(sweep_name: str) -> tuple[SweepRow, ...]:
    """Load and run a sweep by name, once per test process."""
    return tuple(run_sweep(load_sweep(_SWEEPS_ROOT / f'{sweep_name}.yaml')))


def _rows(sweep_name: str) -> list[SweepRow]:
    """The rows of a sweep by name; several tests share one navigated run."""
    return list(_cached_rows(sweep_name))


def test_jitter_limb_floor_recovers() -> None:
    """With no pointing jitter the limb recovers the planted offset.

    A single-draw tripwire: over 9 noise draws the error is 0.181 to 0.194 px.
    """
    rows = _rows('jitter_limb_mismatch')
    assert [row.value for row in rows] == [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
    assert rows[0].status == 'success'
    assert rows[0].offset_error_px is not None
    assert rows[0].offset_error_px < _RECOVERY_TOLERANCE_PX


def test_jitter_along_v_grows_the_limb_error() -> None:
    """A Gaussian pointing track along v softens the limb and grows its error.

    Every step still succeeds. A single-draw tripwire: over 9 noise draws the 3 px track
    ends 0.46 to 0.49 px further off than the floor.
    """
    rows = _rows('jitter_limb_mismatch')
    assert [row.value for row in rows] == [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
    assert [row.value for row in rows if row.status != 'success'] == []
    assert rows[0].offset_error_px is not None
    assert rows[-1].offset_error_px is not None
    assert rows[-1].offset_error_px > rows[0].offset_error_px + 0.3


def test_jitter_steps_floor_recovers() -> None:
    """With both pointing positions together the star field recovers the offset.

    A single-draw tripwire: over 9 noise draws the error is 0.000 to 0.002 px.
    """
    rows = _rows('jitter_star_steps')
    assert [row.value for row in rows] == [0.0, 0.5, 1.0, 2.0, 4.0]
    assert rows[0].status == 'success'
    assert rows[0].offset_error_px is not None
    assert rows[0].offset_error_px < _RECOVERY_TOLERANCE_PX


def test_jitter_steps_absorb_half_the_separation() -> None:
    """Two equally dwelled positions leave the stars centered half their separation away.

    The navigator absorbs the stars' mean displacement into its offset estimate, so
    its error against the commanded pointing is half the separation. A single-draw
    tripwire: over 9 noise draws the 2 px step ends 0.998 to 1.000 px off.
    """
    rows = _rows('jitter_star_steps')
    by_value = {row.value: row for row in rows}
    assert by_value[2.0].offset_error_px == pytest.approx(1.0, abs=0.05)


def test_jitter_steps_fail_at_the_widest_separation() -> None:
    """A 4 px split of every star leaves no navigable field, and the navigator fails.

    A single-draw tripwire: the 4 px step fails on each of 9 noise draws.
    """
    rows = _rows('jitter_star_steps')
    assert rows[-1].value == 4.0
    assert rows[-1].status == 'failed'
