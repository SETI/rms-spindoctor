"""The shape-lock veto over a population of irregular shapes and noise draws.

The navigator has no shape model, so it predicts a mesh body as an ellipsoid with its
axes along the mesh's.  The properties that hold across shapes are asserted here on
``planted_offset_irregular`` (Janus, drawn as a mesh) at a mesh lumpiness of 0.7, a
non-ellipsoidal relief of 8.75% of the radius RMS, for mesh seeds 0 to 12 on each of 5
noise draws: the scene's own draw
and four more, each drawn with the scene key ``noise_seed``, which redraws only the
detector's per-frame noise.  Which shapes the veto catches moves with the noise, so a
single draw cannot tell a weaker veto from an unlucky one.

The population is 65 navigations (13 mesh seeds on 5 noise draws).  They share nothing
with the sweeps in ``test_sim_sweeps``, so the population lives in its own module, which
``--dist=loadfile`` can run on another worker.
"""

import copy
import functools
from pathlib import Path

import pytest

from spindoctor.sim.scene.io import load_sim_scene
from tests.integration.sim_sweep import SweepRow, run_sweep_steps

pytestmark = [pytest.mark.integration, pytest.mark.sim_integration]

_SCENE_PATH = (
    Path(__file__).parent
    / 'sim_scenes'
    / 'algorithmic_invariants'
    / 'planted_offset_irregular.yaml'
)

# The noise draws the population reads: the scene's own draw (None) and four more.  Each
# bound below was measured on 25 draws, the scene's own and noise seeds 101, 202, ...,
# 2424, and holds for every choice of 5 of them (#960).
_NOISE_DRAWS: tuple[int | None, ...] = (None, 101, 202, 303, 404)
_POPULATION_MESH_SEEDS = range(13)
_EXTREME_LUMPINESS = 0.7
# Measured on 25 noise draws: at lumpiness 0.7 the shape-lock veto fires on 1 to 2 of the
# 13 mesh seeds per draw, 40 of the 325 frames in all, on mesh seeds 1 (2 draws), 4 (25
# draws), and 10 (13 draws).  Over any 5 of the 25 draws it fires 5 to 10 times; over the
# 5 draws the test reads, 9 times.  A veto that stopped firing on these shapes would count
# 0.  The floor is the smallest count over any 5 of the 25 draws.
_MIN_VETOED = 5
# The status reason the shape-lock veto sets on the frames it declines.
_SHAPE_LOCK_REASON = 'body_shape_lock_suspect'


@functools.cache
def _draw(
    noise_seed: int | None,
    *,
    lumpiness: float = _EXTREME_LUMPINESS,
    mesh_seeds: tuple[int, ...] = tuple(_POPULATION_MESH_SEEDS),
) -> tuple[SweepRow, ...]:
    """Navigate the scene once per mesh seed at one lumpiness.

    Each row's ``value`` is its mesh seed.  ``noise_seed`` redraws the detector
    noise, and None keeps the scene's own draw.  The default is lumpiness 0.7 on mesh
    seeds 0 to 12.  Cached, so the population's tests share one set of navigations.

    Parameters:
        noise_seed: The scene key ``noise_seed``, or None for the scene's own draw.
        lumpiness: The body's ``mesh_lumpiness``.
        mesh_seeds: The mesh seeds to navigate at that lumpiness.
    """
    base = load_sim_scene(_SCENE_PATH)
    steps = []
    for mesh_seed in mesh_seeds:
        params = copy.deepcopy(base)
        params['bodies'][0]['mesh_seed'] = mesh_seed
        params['bodies'][0]['mesh_lumpiness'] = lumpiness
        if noise_seed is not None:
            params['noise_seed'] = noise_seed
        steps.append((float(mesh_seed), params))
    return tuple(run_sweep_steps(steps, '*'))


def _population() -> list[SweepRow]:
    """The rows for every mesh seed at lumpiness 0.7 on every noise draw of _NOISE_DRAWS."""
    return [row for seed in _NOISE_DRAWS for row in _draw(seed)]


def test_irregularity_population_veto_rate_at_extreme_mismatch() -> None:
    """At lumpiness 0.7 the shape-lock veto declines at least 5 of the 65 frames.

    Over mesh seeds 0 to 12 the disc correlation locks onto the mismatched shape.
    When the pose-free blob disagrees with that lock, the veto reports the frame
    conflicted, with the status reason ``body_shape_lock_suspect``.  The test counts
    that reason, so a frame that is conflicted for another reason does not count.  The
    population is the 13 shapes on each of 5 noise draws, because which shapes the
    veto catches moves with the noise: it fires on 1 to 2 shapes per draw.  On the
    remaining shapes the blob moves with the lock or carries the result itself.  A
    change that weakens the veto on these shapes fails here.
    """
    vetoed = [row for row in _population() if row.status_reason == _SHAPE_LOCK_REASON]
    assert len(vetoed) >= _MIN_VETOED


# A disc- or limb-carried success this far off has locked onto the mismatched shape.
# Over the 25 draws every frame stays under it.  The farthest such success is seed 10's,
# a success at 0.72 to 0.82 confidence carried by the disc correlation 7.34 to 7.42 px
# off on 12 draws, which the veto misses on those draws and declines on the other 13;
# the next farthest is seed 1's, 6.10 to 6.11 px off at 0.67 confidence.
_SHAPE_LOCK_WRONG_PX = 9.0
# A success at or above this confidence counts as confident.
_CONFIDENT = 0.6
# A confident success this far off is wrong.
_CONFIDENT_WRONG_PX = 5.0


def test_irregularity_population_never_locks_far_off() -> None:
    """No mesh shape at lumpiness 0.7 ends a disc- or limb-carried success over 9.0 px off.

    A frame whose shape-dependent fit has locked onto the mismatched shape must not
    report a success.  Seed 10 comes closest to the bound: on 12 of 25 noise draws it
    ends a success 7.34 to 7.42 px off carried by the disc correlation, which the
    veto misses.  The bound is the worst measured error plus a fifth of it, rounded
    up to 0.1 px.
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


# A shape lock the veto misses.  Mesh seed 1 at lumpiness 0.7 ends a success carried by
# the disc correlation 6.10 to 6.11 px off at 0.67 confidence on 23 of 25 noise draws (the
# scene's own and noise seeds 101, 202, ..., 2424, with the veto declining the other 2):
# the blob is displaced along with the lock, so the body-witness disagreement the veto
# reads never appears.  Mesh seed 10 does the same on 12 draws, 7.34 to 7.42 px off at
# 0.72 to 0.82 confidence, and the veto declines it on the other 13.  On the 5 draws the
# test reads, seed 1 ends such a success on 4 and seed 10 on 2.
_LOCK_MESH_SEED = 1
_LOCK_LUMPINESS = 0.7


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    # #790: the shape-lock veto misses shape-dependent locks on irregular mesh bodies.
    reason='the shape-lock veto misses a disc lock: mesh seed 1 at lumpiness 0.7 '
    'succeeds 6.1 px off at 0.67 confidence',
)
def test_irregular_mesh_seed_1_never_confidently_wrong() -> None:
    """Mesh seed 1 at lumpiness 0.7 ends no success over 5 px off at 0.6 confidence.

    The disc correlation locks onto the mismatched shape, and the blob moves with it, so
    the veto does not decline the frame.  The frame ends a success 6.1 px off at 0.67
    confidence on 4 of the 5 noise draws the population reads.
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
