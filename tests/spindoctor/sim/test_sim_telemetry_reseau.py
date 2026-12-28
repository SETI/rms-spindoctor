"""Telemetry reseau scars: discs at a camera's reseau marks.

The ``reseau_scars`` mode emulates the patches that a ground pipeline leaves behind
when it removes the reseau marks.  These tests check that the scars are discs at the
camera's own mark positions, that the table is thinned to the configured mark count, that
the mode is a no-op at probability 0, and that the smoothing never puts a valid pixel of a
calibrated frame on the missing-data marker.
"""

import numpy as np
import pytest
from tests.spindoctor.sim.scenes import frame_scene, telemetry_context

from spindoctor.sim.render.detector.params import CalibrationMap
from spindoctor.sim.render.telemetry.artifacts import apply_reseau_scars, reseau_positions
from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.validate import validate_sim_params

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
    # The corner of a square of the same radius lies outside the disc.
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
    """The scars thin the table to the configured mark count."""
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


def test_the_truth_record_counts_only_discs_that_reach_the_frame() -> None:
    """A mark whose disc lies wholly outside a small frame is not counted."""
    marks = reseau_positions('vgiss_2_nac')
    radius = 4
    reaching = sum(
        1
        for v, u in marks
        if any((vv - v) ** 2 + (uu - u) ** 2 <= radius**2 for vv in range(10) for uu in range(10))
    )
    signal = np.zeros((10, 10))
    record = apply_reseau_scars(signal, _CFG, np.random.default_rng(1), telemetry_context())
    assert reaching < 202
    assert record['marks'] == reaching


def test_a_generic_scene_with_no_positions_table_is_refused() -> None:
    """A camera that has no reseau table needs the scene to set one."""
    scene = frame_scene(instrument='generic', artifacts={'reseau_scars': {'probability': 1.0}})
    with pytest.raises(SimSceneValidationError, match=r'does not set a positions table') as caught:
        validate_sim_params(scene)
    assert "'vgiss_2_nac'" in str(caught.value)


def test_an_unknown_positions_table_is_refused_with_the_shipped_ones() -> None:
    """A table name the package does not ship fails at validation."""
    scene = frame_scene(
        instrument='vgiss_2_nac',
        artifacts={'reseau_scars': {'probability': 1.0, 'positions': 'nope'}},
    )
    with pytest.raises(SimSceneValidationError, match=r'Available tables: \[.vgiss_1_nac.'):
        validate_sim_params(scene)


def test_a_scene_sets_the_table_for_a_camera_that_states_none() -> None:
    """A generic scene that sets a shipped table validates."""
    scene = frame_scene(
        instrument='generic',
        artifacts={'reseau_scars': {'probability': 1.0, 'positions': 'vgiss_2_nac'}},
    )
    validate_sim_params(scene)


def test_a_generic_scene_with_zero_probability_needs_no_positions_table() -> None:
    """A mode that is off does not draw a scar, so the scene need not set a table."""
    scene = frame_scene(instrument='generic', artifacts={'reseau_scars': {'probability': 0.0}})
    validate_sim_params(scene)


def test_a_raw_grid_frame_scars_the_raw_marks_of_the_requested_table() -> None:
    """On a raw-grid frame, the scars sit at the raw columns of the table selected by the scene."""
    marks = reseau_positions('vgiss_1_nac', raw=True)
    signal = np.random.default_rng(4).uniform(0.0, 100.0, size=(800, 800))
    before = signal.copy()
    cfg = {**_CFG, 'positions': 'vgiss_1_nac', 'mark_count': 202}
    apply_reseau_scars(signal, cfg, np.random.default_rng(1), telemetry_context(raw_grid=True))
    v, u = marks[100]
    vv, uu = np.mgrid[0:800, 0:800]
    inside = np.hypot(vv - v, uu - u) <= 4
    assert float((signal[inside] != before[inside]).mean()) > 0.99


def test_the_smoothing_keeps_a_calibrated_sky_off_the_marker() -> None:
    """A sky at the smallest float above the 0 marker does not underflow onto it."""
    tiny = float(np.nextafter(0.0, np.inf))
    signal = np.full((128, 128), tiny)
    calibration = CalibrationMap(dn_per_if=10.0, bias_dn=0.0, dark_dn=0.0, sky_if=0.0)
    context = telemetry_context(calibration=calibration)
    record = apply_reseau_scars(signal, _CFG, np.random.default_rng(1), context)
    assert record['marks'] > 0
    assert int((signal == 0.0).sum()) == 0
