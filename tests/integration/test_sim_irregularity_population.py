"""The navigator over a population of irregular shapes and noise draws.

The navigator has no shape model, so it predicts a mesh body as an ellipsoid with its
axes along the mesh's.  The properties that hold across shapes are asserted here on
``planted_offset_irregular`` (Janus, drawn as a mesh) at a mesh lumpiness of 0.7, a
non-ellipsoidal relief of 8.75% of the radius RMS, for mesh seeds 0 to 12 on each of 5
noise draws: the scene's own draw and four more, each drawn with the scene key
``noise_seed``, which redraws only the detector's per-frame noise.

The population is navigated in two cases.  In one, the scene states the mesh's own
relief as the body's ``ellipsoid_rms_residual_km``, so the navigator knows how far the
body departs from its ellipsoid.  In the other, it leaves the key out, so the navigator
reads the body definitions' 3.5 km for Janus, under half the mesh's relief.

Each case is 65 navigations (13 mesh seeds on 5 noise draws).  The sweeps in
``test_sim_sweeps`` do not navigate these frames, so the population lives in its own
module, which ``--dist=loadfile`` can run on another worker.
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
# The mesh's RMS non-ellipsoidal relief, as a fraction of the radius, is one eighth of its
# lumpiness.
_RELIEF_PER_LUMPINESS = 1.0 / 8.0


@functools.cache
def _draw(noise_seed: int | None, *, stated_relief: bool) -> tuple[SweepRow, ...]:
    """Navigate the scene once per mesh seed at lumpiness 0.7.

    Each row's ``value`` is its mesh seed.  Cached, so the population's tests share one
    set of navigations.

    Parameters:
        noise_seed: The scene key ``noise_seed``, or None for the scene's own draw.
        stated_relief: Whether the body states the mesh's relief as its
            ``ellipsoid_rms_residual_km``; otherwise the body definitions' value stands.
    """
    base = load_sim_scene(_SCENE_PATH)
    body = base['bodies'][0]
    mean_radius_km = (body['semi_a_km'] + body['semi_b_km'] + body['semi_c_km']) / 3.0
    steps = []
    for mesh_seed in _POPULATION_MESH_SEEDS:
        params = copy.deepcopy(base)
        params['bodies'][0]['mesh_seed'] = mesh_seed
        params['bodies'][0]['mesh_lumpiness'] = _EXTREME_LUMPINESS
        if stated_relief:
            params['bodies'][0]['ellipsoid_rms_residual_km'] = (
                _EXTREME_LUMPINESS * _RELIEF_PER_LUMPINESS * mean_radius_km
            )
        if noise_seed is not None:
            params['noise_seed'] = noise_seed
        steps.append((float(mesh_seed), params))
    return tuple(run_sweep_steps(steps, '*'))


def _population(*, stated_relief: bool) -> list[SweepRow]:
    """The rows for every mesh seed on every noise draw of _NOISE_DRAWS.

    Parameters:
        stated_relief: Whether the body states the mesh's relief.
    """
    return [row for seed in _NOISE_DRAWS for row in _draw(seed, stated_relief=stated_relief)]


# A success at or above this confidence counts as confident.
_CONFIDENT = 0.6
# A confident success this far off is wrong.
_CONFIDENT_WRONG_PX = 5.0


def test_irregularity_population_never_confidently_wrong() -> None:
    """Given the relief, no success at 0.6 confidence or more lands over 5 px off.

    The relief gives a limb uncertainty of about 3.1 px, past the 3 px the body model
    allows a limb arc, so the model emits the blob and a terminator arc, and the blob
    carries every success.  The blob reports its centroid noise and a fixed fraction of
    the body's radius as its sigma.  Over 25 noise draws the population's highest
    confidence is 0.51, and its farthest success is mesh seed 10's, 3.99 px off at 0.50
    confidence.  Mesh seed 9 fails below the confidence threshold on 8 of the 25 draws.
    One of them is noise seed 404, one of the five draws read by this test.  The test
    therefore does not require every frame to succeed.
    """
    rows = _population(stated_relief=True)
    assert any(row.status == 'success' for row in rows)
    wrong = [
        int(row.value)
        for row in rows
        if row.status == 'success'
        and row.confidence >= _CONFIDENT
        and row.offset_error_px is not None
        and row.offset_error_px > _CONFIDENT_WRONG_PX
    ]
    assert wrong == []


# A disc- or limb-carried success this far off has locked onto the mismatched shape.
# With the body definitions' 3.5 km standing for the mesh's 7.9 km, the farthest such
# success over 25 draws is mesh seed 10's, 4.48 to 4.50 px off at 0.82 to 0.83 confidence
# on all 25.  Mesh seed 9 ends one 3.72 to 3.75 px off at 0.90 to 0.92 confidence on all
# 25.  Mesh seed 1 ends one 3.31 to 3.62 px off at 0.65 to 0.69 confidence on all 25.  The
# shape-lock veto does not decline any of the 325 frames.  The bound is the worst measured
# error plus a fifth of it, rounded up to 0.1 px.  The worst error is 4.501 px (mesh seed
# 10 on noise seed 2323), and 1.2 times that is 5.402 px, which rounds up to 5.5 px.
_SHAPE_LOCK_WRONG_PX = 5.5


def test_irregularity_population_never_locks_far_off() -> None:
    """With the relief understated, no disc- or limb-carried success is over 5.5 px off.

    The body definitions state under half the mesh's relief, so the disc's covariance is
    too small for the shapes that move it most, and those succeed several pixels off.
    Seed 10 comes closest to the bound, 4.48 to 4.50 px off.
    """
    carried = [
        row
        for row in _population(stated_relief=False)
        if row.status == 'success' and row.primary_technique not in (None, 'BodyBlobNav')
    ]
    assert carried != []
    locked = [
        int(row.value)
        for row in carried
        if row.offset_error_px is not None and row.offset_error_px > _SHAPE_LOCK_WRONG_PX
    ]
    assert locked == []
