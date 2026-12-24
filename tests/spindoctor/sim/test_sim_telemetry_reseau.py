"""Telemetry reseau scars: discs at a camera's reseau marks.

The ``reseau_scars`` mode emulates the patches that a ground pipeline leaves behind
when it removes the reseau marks.  These tests check that the scars are discs at the
camera's own mark positions, that the table is thinned to the configured mark count, and
that the mode is a no-op at probability 0.
"""

import numpy as np
from tests.spindoctor.sim.scenes import telemetry_context

from spindoctor.sim.render.telemetry.artifacts import apply_reseau_scars, reseau_positions

_CFG = {'probability': 1.0, 'positions': 'vgiss_2_nac', 'patch_radius_px': 4, 'mark_count': 202}


def test_reseau_scars_sit_at_the_adopted_positions() -> None:
    """Each scar is a disc: smoothed at the mark, untouched just outside it."""
    marks = reseau_positions('vgiss_2_nac')
    rng = np.random.default_rng(4)
    signal = rng.uniform(0.0, 100.0, size=(1000, 1000))
    before = signal.copy()
    record = apply_reseau_scars(signal, _CFG, np.random.default_rng(1), telemetry_context())
    assert record['active'] is True
    assert record['marks'] == 202
    changed = signal != before
    v, u = marks[100]
    vv, uu = np.mgrid[0:1000, 0:1000]
    distance = np.hypot(vv - v, uu - u)
    inside = distance <= 4
    assert changed[inside].mean() > 0.99
    assert signal[inside].std() < 0.5 * before[inside].std()
    # The corner of the old square patch lies outside the disc.
    corner = (distance > 4.5) & (np.abs(vv - round(v)) <= 4) & (np.abs(uu - round(u)) <= 4)
    assert corner.any()
    assert not changed[corner].any()


def test_reseau_scars_change_nothing_away_from_the_marks() -> None:
    """A pixel farther than the radius from every mark keeps its value."""
    marks = reseau_positions('vgiss_2_nac')
    signal = np.random.default_rng(4).uniform(0.0, 100.0, size=(1000, 1000))
    before = signal.copy()
    apply_reseau_scars(signal, _CFG, np.random.default_rng(1), telemetry_context())
    vv, uu = np.mgrid[0:1000, 0:1000]
    near = np.zeros((1000, 1000), dtype=bool)
    for v, u in marks:
        near |= np.hypot(vv - v, uu - u) <= 4
    assert np.array_equal(signal[~near], before[~near])


def test_reseau_scars_plant_the_requested_mark_count() -> None:
    """The scars thin the table to the configured mark count, not a fixed one."""
    signal = np.zeros((1000, 1000), dtype=np.float64)
    record = apply_reseau_scars(
        signal, {**_CFG, 'mark_count': 40}, np.random.default_rng(1), telemetry_context()
    )
    assert record['marks'] == 40


def test_each_camera_has_its_own_202_marks() -> None:
    """Each Voyager camera's table holds 202 marks inside the GEOMED frame, none shared."""
    tables = {
        name: reseau_positions(name)
        for name in ('vgiss_1_nac', 'vgiss_1_wac', 'vgiss_2_nac', 'vgiss_2_wac')
    }
    for table in tables.values():
        assert table.shape == (202, 2)
        assert table.min() >= 0.0
        assert table.max() <= 999.0
    assert not np.array_equal(tables['vgiss_1_nac'], tables['vgiss_2_nac'])
    assert not np.array_equal(tables['vgiss_1_wac'], tables['vgiss_2_wac'])


def test_reseau_scars_disabled_at_zero_probability() -> None:
    """A zero probability plants no scars."""
    rng = np.random.default_rng(5)
    signal = rng.uniform(0.0, 100.0, size=(128, 128))
    before = signal.copy()
    record = apply_reseau_scars(
        signal, {**_CFG, 'probability': 0.0}, np.random.default_rng(1), telemetry_context()
    )
    assert record['active'] is False
    assert np.array_equal(signal, before)
