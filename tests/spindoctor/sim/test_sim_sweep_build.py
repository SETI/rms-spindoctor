"""Every sweep spec and every step it builds validates, without navigating.

A sweep (``tests/integration/sim_sweeps/*.yaml``) varies one scene parameter
across steps.  These checks load each spec and build each step's scene
parameters, validating each whole step, so a sweep that steps a value out of its
range, or misspells a key in a block the validator checks key by key, fails here
instead of rendering a frame that ignores it.  They navigate nothing, so they run
with the unit suite; the sweeps' navigation invariants live in
``tests/integration/test_sim_sweeps.py``.
"""

from pathlib import Path

import pytest
from tests.integration.sim_sweep import build_sweep_params, iter_sweep_paths, load_sweep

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
        match=r'\(value -1\.0\).*minnaert_k: expected a positive number',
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
