"""Tests of the task list and the edge geometry of the dense ring study."""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import replace

import numpy as np
import pytest
from util.sim_reports import dense_ring_study as study

from spindoctor.sim.shared.ring import compute_orbit_heights, compute_orbit_radii


def _scene(stem: str) -> dict[str, object]:
    """The committed scene, as navigated by a study task on the committed draw."""
    return study.task_scene(study.Task('draws', stem, 'as_drawn', (), 0))


def test_study_tasks_navigate_every_scene_on_every_draw() -> None:
    """The draws part navigates each dense_rings scene on the 24 draws."""
    tasks = study.study_tasks(['draws'])
    assert Counter(t.scene for t in tasks) == {p.stem: 24 for p in study.scene_paths()}


def test_study_tasks_start_from_every_offset_on_ring_scenes() -> None:
    """The starts part navigates each ring-navigated scene once per planted offset."""
    tasks = study.study_tasks(['starts'])
    ring_scenes = [p.stem for p in study.scene_paths() if p.stem not in study.STAR_ONLY_SCENES]
    assert Counter(t.scene for t in tasks) == dict.fromkeys(
        ring_scenes, len(study.START_OFFSETS_PX)
    )


def test_study_tasks_withhold_one_feature_of_each_multi_feature_scene() -> None:
    """The catalog part leaves out each navigable feature of a scene that has several."""
    tasks = study.study_tasks(['catalog'])
    assert {t.variant for t in tasks if t.scene == 'a_ring_low_opening'} == {
        'without_A_RING',
        'without_ENCKE',
        'without_KEELER',
    }


def test_study_tasks_leave_single_feature_scenes_out_of_the_withheld_features() -> None:
    """A scene with one navigable feature has no feature to withhold."""
    tasks = study.study_tasks(['catalog'])
    assert not any(
        t.variant.startswith('without_') for t in tasks if t.scene == 'keeler_gap_unlit_ansa'
    )


def test_study_tasks_leave_the_catalog_mismatch_scenes_out_of_the_withheld_features() -> None:
    """A scene whose catalog differs from the drawn rings keeps its catalog."""
    tasks = study.study_tasks(['catalog'])
    assert not any(t.scene == 'b_ring_uncataloged_gap' for t in tasks)


def test_study_tasks_narrow_the_catalog_gap_beside_the_profile() -> None:
    """The catalog part gives the navigator each narrower Keeler gap on each width draw."""
    tasks = study.study_tasks(['catalog'])
    narrowed = [t for t in tasks if t.variant.startswith('catalog_width_')]
    assert len(narrowed) == 3 * len(study.WIDTH_DRAWS)


def test_task_keys_are_unique() -> None:
    """Every navigation of the study has its own key."""
    tasks = study.study_tasks(study.PARTS)
    assert len({t.key for t in tasks}) == len(tasks)


def test_task_scene_applies_the_change_and_drops_the_expected_block() -> None:
    """A changed scene takes its overrides and leaves out the committed outcome."""
    task = study.Task('starts', 'a_ring_low_opening', 'v', (('offset_v', 40.0),), 0)
    scene = study.task_scene(task)
    assert scene['offset_v'] == 40.0
    assert 'expected' not in scene


def test_task_scene_sets_the_draw_seed() -> None:
    """A draw other than the committed one sets its seed key."""
    scene = study.task_scene(study.Task('draws', 'a_ring_low_opening', 'as_drawn', (), 1))
    assert scene['random_seed'] == 101


def test_task_scene_keeps_the_committed_scene_on_the_committed_draw() -> None:
    """The committed draw of a scene without changes keeps its expected block."""
    assert 'expected' in _scene('a_ring_low_opening')


def test_edge_landings_put_every_edge_on_its_own_at_zero_error() -> None:
    """At zero error, every navigable edge lands on its own drawn edge."""
    landings = study.edge_landings(_scene('a_ring_low_opening'), (0.0, 0.0))
    assert [x.correct for x in landings] == [True] * 5


def test_edge_landings_miss_nothing_radially_at_zero_error() -> None:
    """At zero error, every edge lands on its drawn edge."""
    landings = study.edge_landings(_scene('b_ring_saturated_plateau'), (0.0, 0.0))
    assert max(abs(x.radial_miss_km) for x in landings) < 1.0e-6


def test_edge_landings_find_the_wrong_edge_past_the_spacing() -> None:
    """An error that carries the Keeler gap past the A ring's edge lands it on that edge."""
    landings = study.edge_landings(_scene('a_ring_low_opening'), (27.0, 0.0))
    keeler = [x.landed_on for x in landings if x.feature == 'KEELER']
    assert keeler == ['A_RING:inner', 'A_RING:inner']


def test_edge_landings_count_a_coincident_drawn_edge_as_the_edge_itself() -> None:
    """A drawn edge on top of a navigable one is the same step, so the edge lands on its own."""
    landings = study.edge_landings(_scene('huygens_gap_catalog'), (0.0, 0.0))
    inner = next(x for x in landings if x.feature == 'HUYGENS_GAP' and x.edge == 'inner')
    assert inner.correct


def test_ring_geometry_shifts_an_inclined_drawn_edge_as_the_view_shows_its_height() -> None:
    """Off the line of nodes, the Strange ringlet's height moves its drawn edge radially."""
    scene = _scene('huygens_gap_catalog')
    view, drawn, _, _, epoch, scene_time = study._ring_geometry(json.dumps(scene, sort_keys=True))
    orbit = next(edge.orbit for edge in drawn if edge.label == 'STRANGE_RINGLET:inner')
    lam = np.array([0.5 * math.pi])
    flat = replace(orbit, height_to_radius=0.0, height_per_radius=0.0)
    flat_r = compute_orbit_radii(lam, flat, epoch=epoch, time=scene_time)
    height = compute_orbit_heights(lam, orbit, epoch=epoch, time=scene_time)
    p, q = view.height_shift()
    drawn_r = compute_orbit_radii(lam, orbit, epoch=epoch, time=scene_time)
    assert float(drawn_r[0] - flat_r[0]) == pytest.approx(float(height[0] * (p + q * flat_r[0])))


def test_edge_landings_follow_a_drawn_eccentricity() -> None:
    """The navigator's circular orbit misses the eccentric ringlet drawn by the scene."""
    landings = study.edge_landings(_scene('maxwell_hidden_eccentricity'), (0.0, 0.0))
    ringlet = next(x for x in landings if x.feature == 'MAXWELL_RINGLET')
    assert abs(ringlet.radial_miss_km) > 5.0


def test_edge_landings_trace_only_the_kept_edges() -> None:
    """An edge of a feature left out by the navigator is not traced."""
    scene = _scene('a_ring_low_opening')
    _, _, predicted, km_per_px, _, _ = study._ring_geometry(json.dumps(scene, sort_keys=True))
    kept = frozenset(
        (edge.label.split(':')[0], float(edge.orbit.a) * km_per_px)
        for edge in predicted
        if not edge.label.startswith('KEELER:')
    )
    landings = study.edge_landings(scene, (0.0, 0.0), kept=kept)
    assert {x.feature for x in landings} == {'A_RING', 'ENCKE'}


@pytest.mark.integration
@pytest.mark.sim_integration
def test_navigator_edges_leave_out_a_gap_too_narrow_to_resolve() -> None:
    """The navigator leaves out the Keeler gap drawn 10 km wide at 10 km/px."""
    kept = study.navigator_edges('a_ring_edge_f_ring', (('ring_system.features.2.width_km', 10.0),))
    assert {name for name, _ in kept} == {'A_RING', 'ENCKE'}


def test_pending_skips_the_recorded_navigations() -> None:
    """A task whose key is in the results file is not run again."""
    tasks = study.study_tasks(['catalog'])
    assert study.pending(tasks, [{'key': tasks[0].key}]) == tasks[1:]


def test_span_gives_one_value_when_the_ends_agree() -> None:
    """A span whose ends round alike prints one number."""
    assert study._span([0.1234, 0.1231]) == '0.123'


def test_span_gives_both_ends() -> None:
    """A span prints its low and high ends."""
    assert study._span([2.0, 1.0]) == '1.000 to 2.000'


def test_committed_results_hold_every_navigation() -> None:
    """The committed results file holds a record for every task of every part."""
    records = study.read_records(study.RESULTS_PATH)
    assert study.pending(study.study_tasks(study.PARTS), records) == []
