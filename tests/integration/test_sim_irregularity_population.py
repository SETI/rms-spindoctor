"""Shape-dependent locks over a population of irregular shapes and noise draws.

The navigator has no shape model, so it predicts a mesh body as an ellipsoid with its
axes along the mesh's.  The properties that hold across shapes are asserted here on
``planted_offset_irregular`` (Janus, drawn as a mesh) at a mesh lumpiness of 0.7, a
non-ellipsoidal relief of 8.75% of the radius RMS, for mesh seeds 0 to 12 on each of 5
noise draws: the scene's own draw
and four more, each drawn with the scene key ``noise_seed``, which redraws only the
detector's per-frame noise.

The population is 65 navigations (13 mesh seeds on 5 noise draws).  They share nothing
with the sweeps in ``test_sim_sweeps``, so the population lives in its own module, which
``--dist=loadfile`` can run on another worker.
"""

import copy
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

# The noise draws the population reads: the scene's own draw (None) and four more.  The
# bound below was measured on 25 draws, the scene's own and noise seeds 101, 202, ...,
# 2424, and holds for every choice of 5 of them (#960).
_NOISE_DRAWS: tuple[int | None, ...] = (None, 101, 202, 303, 404)
_POPULATION_MESH_SEEDS = range(13)
_EXTREME_LUMPINESS = 0.7


def _draw(noise_seed: int | None) -> list[SweepRow]:
    """Navigate the scene once per mesh seed 0 to 12 at lumpiness 0.7.

    Each row's ``value`` is its mesh seed.  ``noise_seed`` redraws the detector
    noise, and None keeps the scene's own draw.

    Parameters:
        noise_seed: The scene key ``noise_seed``, or None for the scene's own draw.
    """
    base = load_sim_scene(_SCENE_PATH)
    steps = []
    for mesh_seed in _POPULATION_MESH_SEEDS:
        params = copy.deepcopy(base)
        params['bodies'][0]['mesh_seed'] = mesh_seed
        params['bodies'][0]['mesh_lumpiness'] = _EXTREME_LUMPINESS
        if noise_seed is not None:
            params['noise_seed'] = noise_seed
        steps.append((float(mesh_seed), params))
    return run_sweep_steps(steps, '*')


def _population() -> list[SweepRow]:
    """The rows for every mesh seed at lumpiness 0.7 on every noise draw of _NOISE_DRAWS."""
    return [row for seed in _NOISE_DRAWS for row in _draw(seed)]


# A disc- or limb-carried success this far off has locked onto the mismatched shape.
# Over the 25 draws every frame stays under it.  The farthest such success is seed 10's,
# a success at 0.91 confidence carried by the disc correlation 4.44 to 4.47 px off on all
# 25 draws; the next farthest is seed 9's, 3.61 to 3.63 px off at 0.98 to 0.99 confidence.
# The shape-lock veto lets both stand (#790).
_SHAPE_LOCK_WRONG_PX = 5.4


def test_irregularity_population_never_locks_far_off() -> None:
    """No mesh shape at lumpiness 0.7 ends a disc- or limb-carried success over 5.4 px off.

    A frame whose shape-dependent fit has locked onto the mismatched shape must not
    report a success far off.  Seed 10 comes closest to the bound: on every one of the 25
    noise draws it ends a success 4.44 to 4.47 px off carried by the disc correlation.
    The bound is the worst measured error plus a fifth of it, rounded up to 0.1 px.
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
