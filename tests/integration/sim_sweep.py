"""Single-variable parameter-sweep harness for the sim scene catalog.

A sweep takes one catalog scene as a base, varies a single parameter (or a group
of parameters that move together, e.g. the three axes of a sphere) across a list
of values, and navigates each resulting frame.  The per-step row records the
recovered offset error, confidence, status, status reason, and primary technique,
so a test can assert how a navigation diagnostic *responds* to a controlled change -- the
verification layer a calibrated confidence formula relies on.

A sweep may also declare ``ensemble_seeds: N``: each point is then replicated
across N random seeds (the geometry fixed, the noise / confounders redrawn per
seed), turning one sweep point into a *population* of frames -- the raw material
an estimator-validation solve needs.  Each seed's outcome is its own row, tagged
with its seed; the default (1 seed) is an ordinary single-realization sweep.

This module is the importable core (schema, loader, runner);
``util/sim_reports/sim_sweep_runner.py`` is the ``python -m`` entry point and
``test_sim_sweeps`` asserts the per-sweep invariants.  The harness is in-process and
needs no external holdings, but the navigation it drives carries the usual
sub-millipixel cross-process jitter, so tests assert trends and bounds rather than
exact values.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ruamel.yaml import YAML

from spindoctor.nav_model import build_models_for_obs
from spindoctor.nav_orchestrator import NavOrchestrator
from spindoctor.obs.obs_inst_sim import ObsSim
from spindoctor.sim.scene.io import load_sim_scene
from spindoctor.sim.scene.validate import validate_sim_params

_SCENES_ROOT = Path(__file__).parent / 'sim_scenes'


class SimSweepValidationError(ValueError):
    """Raised when a sweep spec YAML is missing or malformed."""


@dataclass(frozen=True)
class SweepSpec:
    """A validated single-variable sweep specification.

    ``ensemble_seeds`` replicates every sweep point across that many random
    seeds (the geometry fixed, the noise / confounders redrawn per seed), so a
    composition family produces a *population* of frames per point -- the raw
    material a covariance-components estimator validation needs.  The default 1
    is an ordinary single-realization sweep.
    """

    path: Path
    sweep_name: str
    base_scene: Path
    parameters: tuple[str, ...]
    values: tuple[float, ...]
    technique: str
    ensemble_seeds: int = 1


@dataclass(frozen=True)
class SweepRow:
    """One navigated step of a sweep (one value at one seed).

    ``confidence_rank`` is the fused result's tier.  ``per_technique`` maps each
    technique that ran to its own ``offset_error_px`` (``None`` when it gave no offset),
    ``confidence``, and ``spurious`` flag, so a sweep run with every technique can be
    read technique by technique.
    """

    value: float
    status: str
    status_reason: str
    offset_error_px: float | None
    rotation_error_deg: float | None
    confidence: float
    primary_technique: str | None
    seed: int
    confidence_rank: str = ''
    per_technique: dict[str, dict[str, Any]] = field(default_factory=dict)


def load_sweep(path: Path) -> SweepSpec:
    """Parse and validate a sweep spec YAML.

    Parameters:
        path: Path to a ``<sweep_name>.yaml`` spec.

    Returns:
        A frozen :class:`SweepSpec`.

    Raises:
        SimSweepValidationError: On any missing/invalid field.
    """
    yaml = YAML(typ='safe')
    try:
        raw = yaml.load(path.read_text())
    except Exception as exc:  # ruamel may raise several exception types
        raise SimSweepValidationError(f'{path}: cannot parse YAML: {exc}') from exc
    if not isinstance(raw, dict):
        raise SimSweepValidationError(f'{path}: top-level YAML must be a mapping')
    sweep_name = raw.get('sweep_name')
    if not isinstance(sweep_name, str) or sweep_name != path.stem:
        raise SimSweepValidationError(
            f'{path}: sweep_name {sweep_name!r} must match filename stem {path.stem!r}'
        )
    base_scene_raw = raw.get('base_scene')
    if not isinstance(base_scene_raw, str):
        raise SimSweepValidationError(f'{path}: base_scene must be a string path')
    base_scene = _SCENES_ROOT / base_scene_raw
    if not base_scene.is_file():
        raise SimSweepValidationError(f'{path}: base_scene {base_scene} does not exist')
    parameters = raw.get('parameters')
    if (
        not isinstance(parameters, list)
        or not parameters
        or any(not isinstance(p, str) for p in parameters)
    ):
        raise SimSweepValidationError(f'{path}: parameters must be a non-empty list of strings')
    values = raw.get('values')
    if (
        not isinstance(values, list)
        or len(values) < 2
        or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in values)
    ):
        raise SimSweepValidationError(f'{path}: values must be a list of >= 2 numbers')
    technique = raw.get('technique', '*')
    if not isinstance(technique, str) or not technique:
        raise SimSweepValidationError(f'{path}: technique must be a non-empty string when present')
    ensemble_seeds = raw.get('ensemble_seeds', 1)
    if (
        isinstance(ensemble_seeds, bool)
        or not isinstance(ensemble_seeds, int)
        or ensemble_seeds < 1
    ):
        raise SimSweepValidationError(
            f'{path}: ensemble_seeds must be a positive integer when present'
        )
    return SweepSpec(
        path=path,
        sweep_name=sweep_name,
        base_scene=base_scene,
        parameters=tuple(parameters),
        values=tuple(float(v) for v in values),
        technique=technique,
        ensemble_seeds=ensemble_seeds,
    )


def iter_sweep_paths(root: Path) -> list[Path]:
    """Return every ``<sweep_name>.yaml`` spec under ``root``, sorted."""
    return sorted(root.glob('*.yaml'))


def _set_dotted(params: dict[str, Any], dotted: str, value: float) -> None:
    """Set ``value`` at a dotted path into a sim-params mapping.

    Supports mapping keys and integer list indices, e.g. ``bodies.0.phase_angle``
    or ``noise.read_noise_dn``.  A missing intermediate mapping key is created
    (an empty map) as the path is walked, so a sweep can address a nested key the
    base scene omits -- for example ``artifacts.missing_lines.expected_events`` on a
    base scene with no ``artifacts`` block.  A missing *list* index is an error:
    a sweep cannot invent a body or ring the base scene did not author.
    """
    keys = dotted.split('.')
    node: Any = params
    for key in keys[:-1]:
        if isinstance(node, list):
            node = node[int(key)]
        else:
            if key not in node:
                node[key] = {}
            node = node[key]
    last = keys[-1]
    if isinstance(node, list):
        node[int(last)] = value
    else:
        node[last] = value


def _primary_technique(result: Any) -> str | None:
    """Return the non-spurious technique with the highest confidence, or None."""
    candidates = [t for t in result.per_technique if not t.spurious]
    if not candidates:
        return None
    best = max(candidates, key=lambda t: t.confidence)
    return str(best.technique_name)


def _navigate_params(sim_params: dict[str, Any], only_techniques: str) -> Any:
    obs = ObsSim.from_file('/tmp/sweep.json', sim_params=sim_params)
    orchestrator = NavOrchestrator(
        build_models_for_obs(obs),
        config=obs.config,
        only_models='*',
        only_techniques=only_techniques,
    )
    return orchestrator.navigate(obs)


def _recovered_rotation_deg(result: Any) -> float | None:
    """Return the recovered camera roll in degrees, or ``None``.

    Prefers the fused result's rotation; when the fused status is below success
    (e.g. a clean star field whose placeholder-alpha confidence is low) it falls
    back to the highest-confidence non-spurious technique that reported a roll.
    """
    if result.rotation_rad is not None:
        return math.degrees(result.rotation_rad)
    candidates = [t for t in result.per_technique if not t.spurious and t.rotation_rad is not None]
    if not candidates:
        return None
    best = max(candidates, key=lambda t: t.confidence)
    return math.degrees(best.rotation_rad)


def _pinned_technique_result(result: Any, technique: str) -> Any | None:
    """Return the non-spurious per-technique result for ``technique``, or None."""
    for t in result.per_technique:
        if t.technique_name == technique and not t.spurious:
            return t
    return None


def build_sweep_params(spec: SweepSpec) -> list[tuple[float, dict[str, Any]]]:
    """Return the per-step ``(value, sim_params)`` pairs a sweep navigates.

    Each step deep-copies the base scene's sim params, applies the sweep's
    parameter override(s) for that value, and validates the whole step with the
    scene validator, so a sweep path stepping a value out of its range, or naming
    an unknown key in a block the validator checks key by key, fails here rather
    than rendering a frame that silently ignores it.  Exposed so both
    :func:`run_sweep` (which navigates each step) and the image dump (which renders
    each step) build the exact same frames.

    Parameters:
        spec: The sweep specification.

    Returns:
        One ``(value, sim_params)`` pair per value, in sweep order.

    Raises:
        SimSceneValidationError: If a step fails validation; the message names
            the sweep file and the step's value.
    """
    base_params = load_sim_scene(spec.base_scene)
    steps: list[tuple[float, dict[str, Any]]] = []
    for value in spec.values:
        sim_params = copy.deepcopy(base_params)
        for parameter in spec.parameters:
            _set_dotted(sim_params, parameter, value)
        validate_sim_params(sim_params, source=f'{spec.path} (value {value!r})')
        steps.append((value, sim_params))
    return steps


def run_sweep(spec: SweepSpec) -> list[SweepRow]:
    """Navigate every step of a sweep and return the per-step rows.

    The planted ground truth is read from the (post-override) sim params, so a
    sweep over the offset or the camera roll itself tracks correctly: the offset
    error is the Euclidean distance between the recovered and planted offset, and
    the rotation error is the absolute difference between the recovered and
    planted roll. Either is ``None`` when the navigator (or the relevant
    technique) produced no value.

    When ``spec.technique`` is a specific technique name (not ``'*'``) the sweep
    pins that technique and reads its *own* recovered offset/roll, so a technique
    can be characterized even when its clean-field confidence holds the fused
    status below success. With ``'*'`` the fused full-ensemble result is used.

    When ``spec.ensemble_seeds > 1`` each sweep point is navigated once per seed
    (the seeds derived from the base scene's own seed), with the geometry fixed
    and the noise / confounders redrawn; each seed's outcome is its own row,
    tagged with its seed.  The default (1 seed) yields one row per value, at the
    base scene's seed.

    Parameters:
        spec: The sweep specification.

    Returns:
        One :class:`SweepRow` per (value, seed) pair, values in sweep order and
        seeds in ascending order within each value.
    """
    return run_sweep_steps(
        build_sweep_params(spec), spec.technique, ensemble_seeds=spec.ensemble_seeds
    )


def run_sweep_steps(
    steps: list[tuple[float, dict[str, Any]]],
    technique: str,
    *,
    ensemble_seeds: int = 1,
) -> list[SweepRow]:
    """Navigate prepared ``(value, sim_params)`` steps and return their rows.

    The engine behind :func:`run_sweep`, exposed so a test can navigate steps a
    single-parameter sweep spec cannot express, such as a population of mesh
    seeds at one fixed lumpiness.  Each row's ``value`` is the step's own value,
    and the planted truth, technique pinning, and seed replication behave as in
    :func:`run_sweep`.

    Parameters:
        steps: The ``(value, sim_params)`` pairs to navigate, in order.
        technique: A technique name to pin, or ``'*'`` for the fused result.
        ensemble_seeds: Number of noise seeds to replicate each step across.

    Returns:
        One :class:`SweepRow` per (step, seed) pair, steps in the given order and
        seeds in ascending order within each step.
    """
    pinned = technique != '*'
    rows: list[SweepRow] = []
    for value, sim_params in steps:
        planted_v = float(sim_params.get('offset_v', 0.0))
        planted_u = float(sim_params.get('offset_u', 0.0))
        planted_rot = float(sim_params.get('offset_rotation_deg', 0.0))
        for seed in _ensemble_seeds(sim_params, ensemble_seeds):
            seeded_params = copy.deepcopy(sim_params)
            seeded_params['random_seed'] = seed
            result = _navigate_params(seeded_params, technique)
            if pinned:
                pin = _pinned_technique_result(result, technique)
                recovered_offset = pin.offset_px if pin is not None else None
                recovered_rot = (
                    math.degrees(pin.rotation_rad)
                    if pin is not None and pin.rotation_rad is not None
                    else None
                )
            else:
                recovered_offset = result.offset_px
                recovered_rot = _recovered_rotation_deg(result)
            if recovered_offset is None:
                offset_error: float | None = None
            else:
                offset_error = math.hypot(
                    recovered_offset[0] - planted_v, recovered_offset[1] - planted_u
                )
            rotation_error = None if recovered_rot is None else abs(recovered_rot - planted_rot)
            rows.append(
                SweepRow(
                    value=value,
                    status=str(result.status),
                    status_reason=str(result.status_reason),
                    offset_error_px=offset_error,
                    rotation_error_deg=rotation_error,
                    confidence=float(result.confidence),
                    primary_technique=_primary_technique(result),
                    seed=seed,
                    confidence_rank=str(result.confidence_rank),
                    per_technique={
                        str(t.technique_name): {
                            'offset_error_px': (
                                None
                                if t.offset_px is None
                                else math.hypot(
                                    t.offset_px[0] - planted_v, t.offset_px[1] - planted_u
                                )
                            ),
                            'confidence': float(t.confidence),
                            'spurious': bool(t.spurious),
                        }
                        for t in result.per_technique
                    },
                )
            )
    return rows


def _ensemble_seeds(sim_params: dict[str, Any], ensemble_seeds: int) -> list[int]:
    """Return the seed list for a sweep point.

    A single-seed sweep uses the scene's own seed unchanged; an ensemble sweep
    replicates the point across consecutive seeds starting from the scene's seed,
    so the population is reproducible and disjoint from other points' draws only
    through the scene seed (the geometry, not the seed, is what is held fixed).

    Parameters:
        sim_params: The (post-override) scene mapping for this point.
        ensemble_seeds: The number of seeds to replicate across.

    Returns:
        The ascending list of seeds to navigate this point at.
    """
    base_seed = int(sim_params.get('random_seed', 42))
    return [base_seed + offset for offset in range(ensemble_seeds)]
