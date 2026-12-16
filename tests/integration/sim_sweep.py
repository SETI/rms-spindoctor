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
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

from ruamel.yaml import YAML

from spindoctor.nav_model import build_models_for_obs
from spindoctor.nav_orchestrator import NavOrchestrator
from spindoctor.obs.obs_inst_sim import ObsSim
from spindoctor.sim.scene.io import load_sim_scene
from spindoctor.sim.scene.validate import validate_sim_params

_SCENES_ROOT = Path(__file__).parent / 'sim_scenes'


class SimSweepValidationError(ValueError):
    """Raised when a sweep spec YAML is missing or malformed."""


class SweepDraw(NamedTuple):
    """One draw of the noise and scene randomness a sweep is measured on.

    Parameters:
        key: ``'committed'`` for the scene's own seeds, ``'random_seed'`` for a draw that
            redraws the scene's random content, or ``'noise_seed'`` for a draw of the
            detector noise alone.
        seed: The value set at ``key``, or ``None`` for the committed draw.
    """

    key: str
    seed: int | None


def angle_difference_deg(fitted_deg: float, planted_deg: float) -> float:
    """Return the shortest absolute angle between two rotations, in degrees.

    Parameters:
        fitted_deg: The fitted rotation, in degrees.
        planted_deg: The planted rotation, in degrees, which may lie outside one turn.

    Returns:
        The distance in ``[0, 180]`` between the two orientations.
    """
    return abs((fitted_deg - planted_deg + 180.0) % 360.0 - 180.0)


def _make_sweep_draws() -> tuple[SweepDraw, ...]:
    """Build the 24 draws: the committed one, 15 random seeds, and 8 noise seeds."""
    draws = [SweepDraw('committed', None)]
    draws.extend(SweepDraw('random_seed', seed) for seed in range(101, 1516, 101))
    draws.extend(SweepDraw('noise_seed', seed) for seed in range(2101, 2809, 101))
    return tuple(draws)


SWEEP_DRAWS: tuple[SweepDraw, ...] = _make_sweep_draws()
"""The 24 draws that a sweep is measured on, the set that the truth checks of ``sim_truth`` use.

The committed draw, then ``random_seed`` 101, 202, ..., 1515, then ``noise_seed`` 2101,
2202, ..., 2808.  The ``noise_seed`` range does not overlap the ``random_seed`` values,
so each draw is a distinct frame.
"""


@dataclass(frozen=True)
class SweepBound:
    """The measured limit on one statistic of a sweep, with the measurement behind it.

    The statistic is taken over the steps of one draw and measured over the 24 draws of
    :data:`SWEEP_DRAWS`.  The columns match those of the truth checks in ``sim_truth``.

    Parameters:
        committed: The statistic on the committed draw, in pixels.
        smallest: The smallest value over the draws, in pixels.
        largest: The largest value over the draws, in pixels.
        spread: ``largest`` minus ``smallest``, in pixels.
        margin: The margin added outside the measured range, in pixels.
        high: The upper limit, in pixels.
        low: The lower limit of a two-sided band, in pixels, or ``None`` for an
            upper limit alone.
    """

    committed: float
    smallest: float
    largest: float
    spread: float
    margin: float
    high: float
    low: float | None = None


@dataclass(frozen=True)
class SweepExpected:
    """The outcome a sweep must reach on a draw, read from the spec's ``expected:`` block.

    Parameters:
        median: The bound on the median error over the steps that gave an offset.
        worst: The bound on the largest error over those steps.
        missing_offsets: The number of steps without an offset from the technique.
    """

    median: SweepBound
    worst: SweepBound
    missing_offsets: int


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
    expected: SweepExpected | None = None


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
        expected=_parse_expected(path, raw.get('expected')),
    )


_BOUND_REQUIRED = ('committed', 'smallest', 'largest', 'spread', 'margin', 'high')
_EXPECTED_KEYS = frozenset({'median', 'worst', 'missing_offsets'})


def _bound_number(path: Path, where: str, key: str, value: Any) -> float:
    """Return ``value`` as a float, or refuse a missing, non-numeric, or negative one."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SimSweepValidationError(f'{path}: expected.{where}.{key} must be a number')
    if value < 0 or not math.isfinite(value):
        raise SimSweepValidationError(
            f'{path}: expected.{where}.{key} must be finite and not negative'
        )
    return float(value)


def _parse_bound(path: Path, where: str, raw: Any) -> SweepBound:
    """Parse one statistic's bound from the spec's ``expected:`` block."""
    if not isinstance(raw, dict):
        raise SimSweepValidationError(f'{path}: expected.{where} must be a mapping')
    allowed = {*_BOUND_REQUIRED, 'low'}
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise SimSweepValidationError(f'{path}: expected.{where} has unknown keys: {unknown}')
    missing = [key for key in _BOUND_REQUIRED if key not in raw]
    if missing:
        raise SimSweepValidationError(f'{path}: expected.{where} is missing keys: {missing}')
    numbers = {key: _bound_number(path, where, key, raw[key]) for key in raw}
    low = numbers.get('low')
    if numbers['smallest'] > numbers['largest']:
        raise SimSweepValidationError(f'{path}: expected.{where}.smallest exceeds largest')
    if numbers['high'] < numbers['largest']:
        raise SimSweepValidationError(f'{path}: expected.{where}.high lies below largest')
    if low is not None and low > numbers['smallest']:
        raise SimSweepValidationError(f'{path}: expected.{where}.low lies above smallest')
    return SweepBound(
        committed=numbers['committed'],
        smallest=numbers['smallest'],
        largest=numbers['largest'],
        spread=numbers['spread'],
        margin=numbers['margin'],
        high=numbers['high'],
        low=low,
    )


def _parse_expected(path: Path, raw: Any) -> SweepExpected | None:
    """Parse the optional ``expected:`` block of a sweep spec.

    Parameters:
        path: The spec file, for messages.
        raw: The block as loaded from YAML, or ``None`` when the spec has none.

    Returns:
        The parsed block, or ``None`` when the spec has none.

    Raises:
        SimSweepValidationError: On an unknown or missing key or a malformed value.
    """
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise SimSweepValidationError(f'{path}: expected must be a mapping')
    unknown = sorted(set(raw) - _EXPECTED_KEYS)
    if unknown:
        raise SimSweepValidationError(f'{path}: expected has unknown keys: {unknown}')
    missing = sorted(_EXPECTED_KEYS - set(raw))
    if missing:
        raise SimSweepValidationError(f'{path}: expected is missing keys: {missing}')
    count = raw['missing_offsets']
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise SimSweepValidationError(
            f'{path}: expected.missing_offsets must be a non-negative integer'
        )
    return SweepExpected(
        median=_parse_bound(path, 'median', raw['median']),
        worst=_parse_bound(path, 'worst', raw['worst']),
        missing_offsets=count,
    )


_RAW_OFFSET_SWEEP = re.compile(r'^[a-z]+_offset_(fine|fine_bright|wide)$')


def is_raw_offset_sweep(sweep_name: str) -> bool:
    """Return whether ``sweep_name`` is a raw fine or wide offset sweep.

    The calibrated offset sweep (``disc_offset_fine_calib``) is not one.
    """
    return _RAW_OFFSET_SWEEP.match(sweep_name) is not None


def iter_sweep_paths(root: Path) -> list[Path]:
    """Return every ``<sweep_name>.yaml`` spec under ``root``, sorted."""
    return sorted(root.glob('*.yaml'))


def _set_dotted(params: dict[str, Any], dotted: str, value: float) -> None:
    """Set ``value`` at a dotted path into a sim-params mapping.

    Supports mapping keys and integer list indices, e.g. ``sun.phase_angle``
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


def apply_draw(
    steps: list[tuple[float, dict[str, Any]]], draw: SweepDraw
) -> list[tuple[float, dict[str, Any]]]:
    """Return ``steps`` with every step's seed set from ``draw``.

    Parameters:
        steps: The ``(value, sim_params)`` pairs from :func:`build_sweep_params`.
        draw: The draw to apply. The committed draw leaves the steps as they are.

    Returns:
        New steps, with ``random_seed`` or ``noise_seed`` set on a copy of each step's
        params. The copy leaves out the ``expected`` block, which describes the scene's own
        draw.
    """
    if draw.seed is None:
        return list(steps)
    return [
        (value, {**{k: v for k, v in params.items() if k != 'expected'}, draw.key: draw.seed})
        for value, params in steps
    ]


def run_sweep(spec: SweepSpec, *, draw: SweepDraw | None = None) -> list[SweepRow]:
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
        draw: The draw whose ``random_seed`` or ``noise_seed`` replaces the scene's
            own, or ``None`` for the scene's own draw.

    Returns:
        One :class:`SweepRow` per (value, seed) pair, values in sweep order and
        seeds in ascending order within each value.
    """
    steps = build_sweep_params(spec)
    if draw is not None:
        steps = apply_draw(steps, draw)
    return run_sweep_steps(steps, spec.technique, ensemble_seeds=spec.ensemble_seeds)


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
            rotation_error = (
                None if recovered_rot is None else angle_difference_deg(recovered_rot, planted_rot)
            )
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
