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
# 2424, and holds for every choice of 5 of them (#960), except the far-lock bound, which
# one frame on noise draw 909 breaks (see _SHAPE_LOCK_WRONG_PX).
_NOISE_DRAWS: tuple[int | None, ...] = (None, 101, 202, 303, 404)
_POPULATION_MESH_SEEDS = range(13)
_EXTREME_LUMPINESS = 0.7
# Measured on 25 noise draws (2026-12-03, body as Janus): at lumpiness 0.7 the
# shape-lock veto fires on 4 to 7 of the 13 mesh seeds per draw, 137 of the 325 frames
# in all, on mesh seeds 1, 4, 5, 6, 8, 9, 10, 11, and 12.  Over any 5 of the 25 draws
# it fires 20 to 33 times (median 27); over the 5 draws the test reads, 24 times.
# Seed 2 also ends conflicted on 12 of the draws, but because its disc and limb
# disagree with each other; the veto plays no part.  A veto that stopped firing on
# these shapes would count 0.  The floor is the smallest count over any 5 of the 25
# draws.
_MIN_VETOED = 20
# The status reason the shape-lock veto sets on the frames it declines.
_SHAPE_LOCK_REASON = 'body_shape_lock_suspect'


@functools.cache
def _draw(noise_seed: int | None) -> tuple[SweepRow, ...]:
    """Navigate the irregularity walk's extreme step once per mesh seed 0 to 12.

    Each row's ``value`` is its mesh seed.  ``noise_seed`` redraws the detector
    noise, and None keeps the scene's own draw.  Cached, so the population's tests
    share one set of navigations.
    """
    spec = load_sweep(_SWEEP_PATH)
    extreme = [params for value, params in build_sweep_params(spec) if value == _EXTREME_LUMPINESS]
    assert len(extreme) == 1
    steps = []
    for mesh_seed in _POPULATION_MESH_SEEDS:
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
    """At lumpiness 0.7 the shape-lock veto declines at least 19 of the 65 frames.

    Over mesh seeds 0 to 12 the disc correlation and the limb fit lock onto the
    mismatched shape at the extreme step.  When the pose-free blob disagrees with
    that lock, the veto reports the frame conflicted, with the status reason
    ``body_shape_lock_suspect``.  The test counts that reason, so a frame that is
    conflicted for another reason does not count.  The population is the 13 shapes
    on each of 5 noise draws, because which shapes the veto catches moves with the
    noise: it fires on 4 to 7 shapes per draw.  On the remaining shapes the blob
    moves with the lock or carries the result itself.  A change that weakens the
    veto on these shapes fails here.
    """
    vetoed = [row for row in _population() if row.status_reason == _SHAPE_LOCK_REASON]
    assert len(vetoed) >= _MIN_VETOED


# A disc- or limb-carried success this far off has locked onto the mismatched shape.
# Over the 25 draws one frame exceeds it: seed 10 on noise draw 909, a 0.67-confidence
# success carried by the disc correlation 13.05 px off, which the veto misses.  The
# draw is outside the 5 the test reads, where the farthest such success is 8.4 px
# (seed 9); over all 25 the next farthest is 11.07 px (seed 1, noise draw 2424).
_SHAPE_LOCK_WRONG_PX = 12.0
# A success at or above this confidence counts as confident.
_CONFIDENT = 0.6
# A confident success this far off is wrong: seeds 2, 7, and 9 end successes 6.4 to
# 8.4 px off at 0.61 to 0.78 confidence, and no success at 0.9 or more confidence is
# over 5 px off on any shape.
_CONFIDENT_WRONG_PX = 5.0


def test_irregularity_population_never_locks_far_off() -> None:
    """No mesh shape at lumpiness 0.7 ends a disc- or limb-carried success over 12 px off.

    A frame whose shape-dependent fit has locked onto the mismatched shape must not
    report a success.  The shape-lock veto declines mesh seed 10 on 24 of 25 noise
    draws.  On the 25th, noise draw 909, outside the 5 this test reads, seed 10 ends
    a success 13.05 px off carried by the disc correlation, at 0.67 confidence.  The
    farthest disc- or limb-carried success on the other 324 frames is 11.07 px
    (seed 1).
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


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason='#790: the shape-lock veto misses shape-dependent locks on irregular mesh '
    'bodies; mesh seed 9 ends a success 8.4 px off at lumpiness 0.7, at 0.61 confidence',
)
def test_irregularity_population_never_confidently_wrong() -> None:
    """No mesh shape at lumpiness 0.7 ends a success over 5 px off at 0.6 confidence.

    Mesh seed 9 does on 10 of 25 noise draws: a success 8.4 px off at 0.61 confidence,
    carried by the disc correlation.  Seed 7 does on every draw, 6.4 px off at 0.78
    confidence, and seed 2 on 13, 6.4 to 6.6 px off at 0.65 confidence.  The blob is
    displaced together with the lock, so the
    body-witness disagreement the veto reads never appears.  The population shows it
    on every one of its 5 draws.
    """
    wrong = [
        int(row.value)
        for row in _population()
        if row.status == 'success'
        and row.confidence >= _CONFIDENT
        and row.offset_error_px is not None
        and row.offset_error_px > _CONFIDENT_WRONG_PX
    ]
    assert wrong == []
