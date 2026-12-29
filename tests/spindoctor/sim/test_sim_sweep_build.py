"""Every sweep spec and every step it builds validates, without navigating.

A sweep (``tests/integration/sim_sweeps/*.yaml``) varies one scene parameter
across steps.  These checks load each spec and build each step's scene
parameters, validating each whole step, so a sweep that steps a value out of its
range, or misspells a key in a block the validator checks key by key, fails here
instead of rendering a frame that ignores it.  They navigate nothing, so they run
with the unit suite; the sweeps' navigation invariants live in
``tests/integration/test_sim_sweeps.py``.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest
from tests.integration.sim_sweep import (
    SWEEP_DRAWS,
    SimSweepValidationError,
    SweepDraw,
    apply_draw,
    build_sweep_params,
    is_raw_offset_sweep,
    iter_sweep_paths,
    load_sweep,
)

from spindoctor.sim.scene.errors import SimSceneValidationError

_SWEEPS_ROOT = Path(__file__).parents[2] / 'integration' / 'sim_sweeps'


def test_every_sweep_validates() -> None:
    """Every sweep spec parses and validates."""
    paths = iter_sweep_paths(_SWEEPS_ROOT)
    assert paths
    for path in paths:
        load_sweep(path)


def test_every_sweep_step_builds_and_validates() -> None:
    """Every step of every sweep builds and validates as a whole scene."""
    paths = iter_sweep_paths(_SWEEPS_ROOT)
    steps = [step for path in paths for step in build_sweep_params(load_sweep(path))]
    assert len(steps) >= 2 * len(paths)


def _artifact_sweep_on(tmp_path: Path, parameter: str) -> Path:
    """Write a copy of the missing-lines sweep that addresses ``parameter``."""
    text = (_SWEEPS_ROOT / 'artifact_missing_lines.yaml').read_text()
    path = tmp_path / 'artifact_missing_lines.yaml'
    path.write_text(text.replace('artifacts.missing_lines.expected_events', parameter))
    return path


def test_sweep_on_an_unknown_mode_key_is_refused(tmp_path: Path) -> None:
    """A misspelled artifact-mode key fails at build instead of rendering clean."""
    spec = load_sweep(_artifact_sweep_on(tmp_path, 'artifacts.missing_lines.expected_event'))
    with pytest.raises(SimSceneValidationError, match=r"unknown keys: \['expected_event'\]"):
        build_sweep_params(spec)


def _noise_sweep_on(tmp_path: Path, parameter: str) -> Path:
    """Write a copy of the read-noise sweep that addresses ``parameter``."""
    text = (_SWEEPS_ROOT / 'noise_read_noise.yaml').read_text()
    path = tmp_path / 'noise_read_noise.yaml'
    path.write_text(text.replace('noise.read_noise_dn', parameter))
    return path


def test_sweep_on_an_unknown_noise_key_is_refused(tmp_path: Path) -> None:
    """A misspelled noise key fails at build instead of rendering clean."""
    spec = load_sweep(_noise_sweep_on(tmp_path, 'noise.read_noise'))
    with pytest.raises(SimSceneValidationError, match=r"noise: unknown keys: \['read_noise'\]"):
        build_sweep_params(spec)


def test_sweep_stepping_a_body_value_out_of_range_is_refused(tmp_path: Path) -> None:
    """A step outside a body key's range fails at build, not only artifact and noise keys."""
    text = (_SWEEPS_ROOT / 'photometric_minnaert_mismatch.yaml').read_text()
    path = tmp_path / 'photometric_minnaert_mismatch.yaml'
    path.write_text(text.replace('values: [1.0,', 'values: [-1.0,'))
    with pytest.raises(
        SimSceneValidationError,
        match=r'\(value -1\.0\).*minnaert_k: expected a number in \(0, 2\]',
    ):
        build_sweep_params(load_sweep(path))


def test_sweep_stepping_a_mesh_refused_key_on_a_mesh_body_is_refused(tmp_path: Path) -> None:
    """A step giving a mesh body a key the mesh renderer ignores fails at build."""
    path = tmp_path / 'probe_mesh.yaml'
    path.write_text(
        'sweep_name: probe_mesh\n'
        'base_scene: algorithmic_invariants/planted_offset_limb_mesh.yaml\n'
        'parameters: [bodies.0.minnaert_k]\n'
        'values: [0.5, 0.7]\n'
        "technique: '*'\n"
    )
    with pytest.raises(
        SimSceneValidationError,
        match=r"\(value 0\.5\).*\['minnaert_k'\] are not supported on polyhedral_mesh bodies",
    ):
        build_sweep_params(load_sweep(path))


def test_sweep_draws_are_the_committed_draw_and_15_random_and_8_noise_seeds() -> None:
    """The draw set is the committed draw, 15 random seeds, and 8 noise seeds."""
    keys = [draw.key for draw in SWEEP_DRAWS]
    assert keys == ['committed'] + ['random_seed'] * 15 + ['noise_seed'] * 8


def test_sweep_draw_seeds_follow_the_truth_check_ranges() -> None:
    """The random seeds run 101 to 1515 and the noise seeds 2101 to 2808, each in steps of 101."""
    assert SWEEP_DRAWS[0] == SweepDraw('committed', None)
    assert [d.seed for d in SWEEP_DRAWS if d.key == 'random_seed'] == list(range(101, 1516, 101))
    assert [d.seed for d in SWEEP_DRAWS if d.key == 'noise_seed'] == list(range(2101, 2809, 101))


def test_apply_draw_sets_the_noise_seed_on_a_copy_of_each_step() -> None:
    """A noise draw sets noise_seed on every step and leaves the input steps alone."""
    steps: list[tuple[float, dict[str, object]]] = [(0.5, {'random_seed': 7}), (1.0, {})]
    drawn = apply_draw(steps, SweepDraw('noise_seed', 2101))
    assert [params['noise_seed'] for _value, params in drawn] == [2101, 2101]
    assert 'noise_seed' not in steps[0][1]


def test_apply_draw_sets_the_random_seed() -> None:
    """A random-seed draw replaces the step's random_seed."""
    drawn = apply_draw([(0.5, {'random_seed': 7})], SweepDraw('random_seed', 202))
    assert drawn[0][1]['random_seed'] == 202


def test_apply_draw_leaves_out_the_scene_expected_block() -> None:
    """A seeded copy drops ``expected``, which describes the scene's own draw."""
    steps: list[tuple[float, dict[str, object]]] = [(0.5, {'expected': {'status': 'success'}})]
    drawn = apply_draw(steps, SweepDraw('noise_seed', 2101))
    assert 'expected' not in drawn[0][1]
    assert 'expected' in steps[0][1]


def test_apply_draw_of_the_committed_draw_changes_nothing() -> None:
    """The committed draw leaves each step's seeds as authored."""
    steps: list[tuple[float, dict[str, object]]] = [(0.5, {'random_seed': 7})]
    assert apply_draw(steps, SWEEP_DRAWS[0]) == steps


def test_raw_offset_sweeps_are_the_13_fine_and_wide_specs() -> None:
    """The raw offset sweeps are the 7 fine and 6 wide specs, and not the calibrated one."""
    names = [p.stem for p in iter_sweep_paths(_SWEEPS_ROOT) if is_raw_offset_sweep(p.stem)]
    assert len(names) == 13
    assert 'disc_offset_fine_calib' not in names
    assert 'star_offset_fine_bright' in names


_EXPECTED_BOUND = (
    '  {committed: 0.1, smallest: 0.05, largest: 0.2, spread: 0.15, margin: 0.03, high: 0.23}'
)


def _spec_with_expected(tmp_path: Path, expected: str) -> Path:
    """Write the fine disc sweep with ``expected`` appended as its ``expected:`` block."""
    text = (_SWEEPS_ROOT / 'disc_offset_fine.yaml').read_text()
    path = tmp_path / 'disc_offset_fine.yaml'
    path.write_text(text + expected)
    return path


def test_spec_without_an_expected_block_has_none() -> None:
    """A spec without an expected block parses with expected set to None."""
    assert load_sweep(_SWEEPS_ROOT / 'disc_offset_fine.yaml').expected is None


def test_expected_block_parses_one_sided_bounds(tmp_path: Path) -> None:
    """An expected block with an upper limit alone parses to bounds with low None."""
    block = f'expected:\n median:\n{_EXPECTED_BOUND}\n worst:\n{_EXPECTED_BOUND}\n'
    block += ' missing_offsets: 0\n'
    expected = load_sweep(_spec_with_expected(tmp_path, block)).expected
    assert expected is not None
    assert expected.median.high == 0.23
    assert expected.median.low is None
    assert expected.missing_offsets == 0


def test_expected_block_parses_a_two_sided_band(tmp_path: Path) -> None:
    """A bound with a low key parses to a band."""
    band = _EXPECTED_BOUND[:-1] + ', low: 0.02}'
    block = f'expected:\n median:\n{band}\n worst:\n{_EXPECTED_BOUND}\n missing_offsets: 1\n'
    expected = load_sweep(_spec_with_expected(tmp_path, block)).expected
    assert expected is not None
    assert expected.median.low == 0.02
    assert expected.worst.low is None


def test_expected_block_with_an_unknown_key_is_refused(tmp_path: Path) -> None:
    """A misspelled key in the expected block is refused."""
    block = f'expected:\n median:\n{_EXPECTED_BOUND}\n worst:\n{_EXPECTED_BOUND}\n'
    block += ' missing_offsets: 0\n medan: 1\n'
    with pytest.raises(SimSweepValidationError, match=r"expected has unknown keys: \['medan'\]"):
        load_sweep(_spec_with_expected(tmp_path, block))


def test_expected_block_missing_a_statistic_is_refused(tmp_path: Path) -> None:
    """An expected block without its worst statistic is refused."""
    block = f'expected:\n median:\n{_EXPECTED_BOUND}\n missing_offsets: 0\n'
    with pytest.raises(SimSweepValidationError, match=r"expected is missing keys: \['worst'\]"):
        load_sweep(_spec_with_expected(tmp_path, block))


def test_bound_missing_a_column_is_refused(tmp_path: Path) -> None:
    """A bound without its margin is refused."""
    short = _EXPECTED_BOUND.replace(' margin: 0.03,', '')
    block = f'expected:\n median:\n{short}\n worst:\n{_EXPECTED_BOUND}\n missing_offsets: 0\n'
    with pytest.raises(SimSweepValidationError, match=r"median is missing keys: \['margin'\]"):
        load_sweep(_spec_with_expected(tmp_path, block))


def test_bound_with_a_high_below_the_largest_is_refused(tmp_path: Path) -> None:
    """A limit below the measured largest value is refused."""
    low_high = _EXPECTED_BOUND.replace('high: 0.23', 'high: 0.1')
    block = f'expected:\n median:\n{low_high}\n worst:\n{_EXPECTED_BOUND}\n missing_offsets: 0\n'
    with pytest.raises(SimSweepValidationError, match=r'median\.high lies below largest'):
        load_sweep(_spec_with_expected(tmp_path, block))


def test_bound_with_a_negative_number_is_refused(tmp_path: Path) -> None:
    """A negative value in a bound is refused."""
    negative = _EXPECTED_BOUND.replace('margin: 0.03', 'margin: -0.03')
    block = f'expected:\n median:\n{negative}\n worst:\n{_EXPECTED_BOUND}\n missing_offsets: 0\n'
    with pytest.raises(SimSweepValidationError, match=r'median\.margin must be finite'):
        load_sweep(_spec_with_expected(tmp_path, block))


def test_the_sweep_module_loads_without_the_truth_catalog() -> None:
    """Importing the sweep harness leaves the validation catalog unread."""
    code = (
        'import sys, tests.integration.sim_sweep; '
        'print("tests.integration.sim_truth" in sys.modules)'
    )
    # The autouse fixtures move the working directory to a temporary one. The subprocess
    # does not inherit pytest's sys.path: put this checkout's src and root first on its path.
    repo_root = Path(__file__).parents[3]
    path = os.pathsep.join([str(repo_root / 'src'), str(repo_root)])
    env = {**os.environ, 'PYTHONPATH': path}
    done = subprocess.run(
        [sys.executable, '-c', code], capture_output=True, text=True, check=True, env=env
    )
    assert done.stdout.strip() == 'False'
