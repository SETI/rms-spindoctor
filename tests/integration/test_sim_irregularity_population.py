"""The shape-lock veto over a population of irregular shapes and noise draws.

The irregularity sweep (``sim_sweeps/irregularity_shape_mismatch.yaml``) walks one mesh
realization, and ``test_sim_sweeps`` holds that walk as a tripwire.  The properties that
hold across shapes are asserted here, on the walk's extreme step, lumpiness 0.7, for mesh
seeds 0 to 12 on each of 5 noise draws: the scene's own draw and four more, each drawn
with the scene key ``noise_seed``, which redraws only the detector's per-frame noise.
Which shapes the veto catches moves with the noise, so a single draw cannot tell a
weaker veto from an unlucky one.

The population is 65 navigations (13 mesh seeds on 5 noise draws).  They share nothing
with the sweeps in ``test_sim_sweeps``, so the population lives in its own module, which
``--dist=loadfile`` can run on another worker.  The module takes about 60 s on one
worker (measured 2026-11-18 on a loaded machine).
"""

import copy
import functools
from pathlib import Path

import pytest

from tests.integration.sim_sweep import SweepRow, build_sweep_params, load_sweep, run_sweep_steps

pytestmark = [pytest.mark.integration, pytest.mark.sim_integration]

_SWEEP_PATH = Path(__file__).parent / 'sim_sweeps' / 'irregularity_shape_mismatch.yaml'

# The noise draws the population reads: the scene's own draw (None) and four more.  Each
# bound below was measured on 25 draws, the scene's own and noise seeds 101, 202, ...,
# 2424, and holds for every choice of 5 of them (#960).
_NOISE_DRAWS: tuple[int | None, ...] = (None, 101, 202, 303, 404)
_POPULATION_MESH_SEEDS = range(13)
_EXTREME_LUMPINESS = 0.7
# Measured on 25 noise draws (2026-12-12, body drawn as Janus, ray-cast prediction): at
# lumpiness 0.7 the shape-lock veto fires on 1 to 4 of the 13 mesh seeds per draw, 69 of
# the 325 frames in all, on mesh seeds 1, 5, 6, 8, 11, and 12 (seed 11 on 24 draws).
# Over any 5 of the 25 draws it fires 9 to 19 times (median 14); over the 5 draws the
# test reads, 11 times.  Seed 2 also ends conflicted on 20 of the draws, but because its
# disc and limb disagree with each other; the veto does not flag it.  A veto that stopped firing
# on these shapes would count 0.  The floor is the smallest count over any 5 of the 25
# draws.
_MIN_VETOED = 9
# The status reason the shape-lock veto sets on the frames it declines.
_SHAPE_LOCK_REASON = 'body_shape_lock_suspect'


@functools.cache
def _draw(
    noise_seed: int | None,
    *,
    lumpiness: float = _EXTREME_LUMPINESS,
    mesh_seeds: tuple[int, ...] = tuple(_POPULATION_MESH_SEEDS),
) -> tuple[SweepRow, ...]:
    """Navigate one step of the irregularity walk once per mesh seed.

    Each row's ``value`` is its mesh seed.  ``noise_seed`` redraws the detector
    noise, and None keeps the scene's own draw.  The default is the walk's extreme
    step on mesh seeds 0 to 12.  Cached, so the population's tests share one set of
    navigations.

    Parameters:
        noise_seed: The scene key ``noise_seed``, or None for the scene's own draw.
        lumpiness: The walk step, as a ``mesh_lumpiness`` value the sweep contains.
        mesh_seeds: The mesh seeds to navigate at that step.

    Raises:
        ValueError: If the sweep does not hold exactly one step at ``lumpiness``.
    """
    spec = load_sweep(_SWEEP_PATH)
    extreme = [params for value, params in build_sweep_params(spec) if value == lumpiness]
    if len(extreme) != 1:
        # A ValueError, so a strict xfail marked raises=AssertionError cannot pass on a
        # missing sweep step.
        raise ValueError(
            f'the sweep has {len(extreme)} steps at mesh_lumpiness {lumpiness}, expected 1'
        )
    steps = []
    for mesh_seed in mesh_seeds:
        params = copy.deepcopy(extreme[0])
        params['bodies'][0]['mesh_seed'] = mesh_seed
        if noise_seed is not None:
            params['noise_seed'] = noise_seed
        steps.append((float(mesh_seed), params))
    return tuple(run_sweep_steps(steps, spec.technique))


def _population() -> list[SweepRow]:
    """The extreme step's rows for every mesh seed on every noise draw of _NOISE_DRAWS."""
    return [row for seed in _NOISE_DRAWS for row in _draw(seed)]


def test_irregularity_population_veto_rate_at_extreme_mismatch() -> None:
    """At lumpiness 0.7 the shape-lock veto declines at least 9 of the 65 frames.

    Over mesh seeds 0 to 12 the disc correlation and the limb fit lock onto the
    mismatched shape at the extreme step.  When the pose-free blob disagrees with
    that lock, the veto reports the frame conflicted, with the status reason
    ``body_shape_lock_suspect``.  The test counts that reason, so a frame that is
    conflicted for another reason does not count.  The population is the 13 shapes
    on each of 5 noise draws, because which shapes the veto catches moves with the
    noise: it fires on 1 to 4 shapes per draw.  On the remaining shapes the blob
    moves with the lock or carries the result itself.  A change that weakens the
    veto on these shapes fails here.
    """
    vetoed = [row for row in _population() if row.status_reason == _SHAPE_LOCK_REASON]
    assert len(vetoed) >= _MIN_VETOED


# A disc- or limb-carried success this far off has locked onto the mismatched shape.
# Over the 25 draws every frame stays under it.  The farthest such success is seed 10's, a
# 0.63- to 0.91-confidence success carried by the disc correlation 11.34 to 11.72 px
# off on every draw, which the veto misses; the next farthest is seed 1's, 11.04 px
# off at 0.58 confidence, on 12 draws.
_SHAPE_LOCK_WRONG_PX = 12.0
# A success at or above this confidence counts as confident.
_CONFIDENT = 0.6
# A confident success this far off is wrong.
_CONFIDENT_WRONG_PX = 5.0


def test_irregularity_population_never_locks_far_off() -> None:
    """No mesh shape at lumpiness 0.7 ends a disc- or limb-carried success over 12 px off.

    A frame whose shape-dependent fit has locked onto the mismatched shape must not
    report a success.  Seed 10 comes closest to the bound: on every one of 25 noise
    draws it ends a success 11.34 to 11.72 px off carried by the disc correlation, at
    0.63 to 0.91 confidence, which the veto misses.
    """
    locked = [
        int(row.value)
        for row in _population()
        if row.status == 'success'
        and row.primary_technique not in (None, 'BodyBlobNav')
        and row.offset_error_px is not None
        and row.offset_error_px > _SHAPE_LOCK_WRONG_PX
    ]
    assert locked == []


# A shape lock the veto misses, found by searching mesh seeds, lumpiness, phase, size, and
# pose (#1062).  Mesh seed 10 at lumpiness 0.6 ends a success carried by the disc
# correlation 10.70 to 10.98 px off at 0.67 to 0.97 confidence on every one of 25 noise
# draws (the scene's own and noise seeds 101 to 2424): the blob is displaced along with
# the lock, so the body-witness disagreement the veto reads never appears.  Mesh seed 10
# at 0.5 does the same, 9.56 to 9.57 px off at 0.94 confidence.
_LOCK_MESH_SEED = 10
_LOCK_LUMPINESS = 0.6


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    # #790: the shape-lock veto misses shape-dependent locks on irregular mesh bodies.
    reason='the shape-lock veto misses a disc lock: mesh seed 10 at lumpiness 0.6 '
    'succeeds 10.7 to 11.0 px off at 0.67 to 0.97 confidence',
)
def test_irregular_mesh_seed_10_never_confidently_wrong() -> None:
    """Mesh seed 10 at lumpiness 0.6 ends no success over 5 px off at 0.6 confidence.

    The disc correlation and the limb fit lock onto the mismatched shape and agree, so
    the veto does not decline the frame.  The frame ends a success 10.7 to 11.0 px off at
    0.67 to 0.97 confidence on each of the 5 noise draws the population reads.
    """
    wrong = [
        row
        for noise_seed in _NOISE_DRAWS
        for row in _draw(noise_seed, lumpiness=_LOCK_LUMPINESS, mesh_seeds=(_LOCK_MESH_SEED,))
        if row.status == 'success'
        and row.confidence >= _CONFIDENT
        and row.offset_error_px is not None
        and row.offset_error_px > _CONFIDENT_WRONG_PX
    ]
    assert wrong == []
