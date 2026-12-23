"""Tests of the pure functions of the ring route study."""

from __future__ import annotations

from typing import Any

import pytest
from util.sim_reports import ring_route_study as study


def test_region_tau_picks_the_ring_region() -> None:
    """Each radius takes the optical depth of the region that holds it."""
    assert study.region_tau(80000.0) == 0.15
    assert study.region_tau(100000.0) == 1.5
    assert study.region_tau(120000.0) == 0.1
    assert study.region_tau(130000.0) == 0.6


def test_region_tau_beyond_the_last_edge_takes_the_last_region() -> None:
    """A radius past every listed region takes the outermost region's depth."""
    assert study.region_tau(200000.0) == 0.6


def test_planted_offset_depends_only_on_the_key() -> None:
    """The same key gives the same offset, and another key another."""
    assert study.planted_offset('a') == study.planted_offset('a')
    assert study.planted_offset('a') != study.planted_offset('b')


def test_planted_offset_stays_within_a_few_pixels() -> None:
    """Both axes of a planted offset lie within the span."""
    for index in range(50):
        dv, du = study.planted_offset(f'k{index}')
        assert abs(dv) <= 3.0
        assert abs(du) <= 3.0


def test_frame_key_names_the_grid_point() -> None:
    """The key holds the scale, opening, look point, and draw."""
    assert study.frame_key(2.0, 45.0, 'ansa', 3) == '2|45|ansa|3'


def test_route_override_is_none_for_production() -> None:
    """The production route sets no threshold."""
    assert study.route_override('production') is None


def test_route_override_forces_the_edge_route_above_every_frame() -> None:
    """The edge route puts the Saturn threshold above any resolution."""
    override = study.route_override('edge')
    assert override is not None
    planets = override['navigation']['feature_emission']['ring_annulus']['planets']
    assert planets['SATURN']['kmpp_threshold'] > 1000.0


def test_route_override_forces_the_annulus_route_below_every_frame() -> None:
    """The annulus route puts the Saturn threshold below any resolution."""
    override = study.route_override('annulus')
    assert override is not None
    planets = override['navigation']['feature_emission']['ring_annulus']['planets']
    assert planets['SATURN']['kmpp_threshold'] < 0.01


def test_grid_holds_every_combination() -> None:
    """The grid is scale by opening by look point by draw."""
    frames = study.grid([0, 1])
    expected = len(study.SCALES_KM_PER_PX) * len(study.OPENINGS_DEG) * 2 * 2
    assert len(frames) == expected


def test_draws_for_cut_grid_keeps_24_draws_in_the_middle_band() -> None:
    """The cut grid runs 24 draws from 10 to 50 km per pixel and 8 elsewhere."""
    assert len(study.draws_for(25.0, cut=True)) == 24
    assert len(study.draws_for(100.0, cut=True)) == 8


def test_draws_for_full_grid_runs_every_draw() -> None:
    """The full grid runs all 24 draws at every scale."""
    assert len(study.draws_for(1000.0, cut=False)) == 24


_FRAMES = [(2.0, 5.0, 'ansa', 0), (3.0, 5.0, 'ansa', 0)]


def test_pending_work_skips_a_frame_with_every_route() -> None:
    """A frame with a record for each route asked for leaves the work."""
    records = [
        {'key': study.frame_key(*_FRAMES[0]), 'route_forced': route}
        for route in ('edge', 'annulus')
    ]
    work = study.pending_work(_FRAMES, records, ['edge', 'annulus'])
    assert work == [(*_FRAMES[1], ('edge', 'annulus'))]


def test_pending_work_asks_only_for_the_routes_run() -> None:
    """A frame done for the two forced routes is done when only those are asked for."""
    records = [
        {'key': study.frame_key(*_FRAMES[0]), 'route_forced': route}
        for route in ('edge', 'annulus')
    ]
    assert study.pending_work(_FRAMES[:1], records, ['edge']) == []


def test_pending_work_runs_only_the_missing_routes() -> None:
    """A rerun with more routes than before runs the new route and repeats no old one."""
    records = [
        {'key': study.frame_key(*_FRAMES[0]), 'route_forced': route}
        for route in ('edge', 'annulus')
    ]
    work = study.pending_work(_FRAMES[:1], records, ['production', 'edge', 'annulus'])
    assert work == [(*_FRAMES[0], ('production',))]


def test_read_records_of_a_missing_file_is_empty(tmp_path: Any) -> None:
    """A results file that does not exist holds no records."""
    assert study.read_records(tmp_path / 'none.jsonl') == []


def test_observable_error_without_a_covariance_is_none() -> None:
    """A technique with no covariance has no observed axes to measure."""
    assert study.observable_error((1.0, 1.0), None, (0.0, 0.0)) == (None, None)


def test_observable_error_of_a_rank_1_covariance_ignores_the_null_axis() -> None:
    """Only the error across the edge counts when the covariance observes one axis."""
    error, rank = study.observable_error((0.3, 50.0), [[0.01, 0.0], [0.0, 0.0]], (0.0, 0.0))
    assert rank == 1
    assert error == pytest.approx(0.3)


def test_observable_error_of_a_full_covariance_is_the_whole_error() -> None:
    """With two observed axes the error is the distance from the planted offset."""
    error, rank = study.observable_error((3.0, 4.0), [[0.01, 0.0], [0.0, 0.04]], (0.0, 0.0))
    assert rank == 2
    assert error == pytest.approx(5.0)


def test_observable_error_leaves_out_a_sentinel_axis() -> None:
    """An axis of the sentinel variance is unobserved."""
    error, rank = study.observable_error((0.3, 50.0), [[0.01, 0.0], [0.0, 1.0e15]], (0.0, 0.0))
    assert rank == 1
    assert error == pytest.approx(0.3)


def test_mahalanobis_without_a_covariance_is_none() -> None:
    """A technique with no covariance has no error in sigmas."""
    assert study.mahalanobis((1.0, 1.0), None, (0.0, 0.0)) is None


def test_mahalanobis_of_an_isotropic_covariance() -> None:
    """With variance 4 on each axis a 2 px error is one sigma."""
    value = study.mahalanobis((2.0, 0.0), [[4.0, 0.0], [0.0, 4.0]], (0.0, 0.0))
    assert value == pytest.approx(1.0)


def test_build_scene_looks_at_the_chosen_radius_and_is_valid() -> None:
    """A built scene validates and holds the four sheets and Saturn."""
    from spindoctor.sim.scene.validate import validate_scene

    scene = study.build_scene(100.0, 25.0, 'ansa', 'committed', None, key='k')
    validate_scene(scene, source='ring route study test')
    names = {feature['name'] for feature in scene['ring_system']['features']}
    assert set(study.SHEETS_KM) <= names
    by_name = {feature['name']: feature for feature in scene['ring_system']['features']}
    assert not any(by_name[name]['navigable'] for name in study.SHEETS_KM)
    assert any(feature['navigable'] for feature in scene['ring_system']['features'])
    assert scene['ring_system']['planet'] == 'SATURN'


def test_build_scene_applies_the_draw_seed() -> None:
    """A random-seed draw writes its seed into the scene."""
    scene = study.build_scene(100.0, 25.0, 'ansa', 'random_seed', 101, key='k')
    assert scene['random_seed'] == 101


def test_build_scene_keeps_only_the_boundary_edge() -> None:
    """Only the one-sided edge that marks a sheet boundary stays in the scene."""
    scene = study.build_scene(100.0, 25.0, 'ansa', 'committed', None, key='k')
    edges = [f['name'] for f in scene['ring_system']['features'] if f['kind'] == 'edge']
    assert edges == ['A_RING_INNER_EDGE']


def test_features_in_frame_names_the_edges_the_frame_holds() -> None:
    """A fine-scale frame holds few features, and a coarse-scale frame holds many."""
    fine = study.build_scene(2.0, 45.0, 'ansa', 'committed', None, key='k')
    coarse = study.build_scene(1000.0, 45.0, 'ansa', 'committed', None, key='k')
    assert len(study.features_in_frame(fine)) < len(study.features_in_frame(coarse))


def test_sheet_boundary_edge_is_navigable_without_material() -> None:
    """The A ring inner edge is navigable, draws no material, and sits at the A sheet boundary."""
    from util.ring_frame import ring_epoch

    features = study.ring_features(ring_epoch())
    edges = [feature for feature in features if feature['kind'] == 'edge']
    assert [edge['name'] for edge in edges] == ['A_RING_INNER_EDGE']
    assert edges[0]['navigable'] is True
    assert edges[0]['tau'] == 0.0
    assert edges[0]['orbit']['a_km'] == pytest.approx(study.SHEETS_KM['A_RING'][0], abs=0.001)


def test_edge_inside_a_sheet_marks_no_boundary() -> None:
    """An edge away from every sheet boundary, or on the wrong side of one, is left out."""
    inside = {'side': 'out', 'orbit': {'a_km': 100024.41}}
    wrong_side = {'side': 'in', 'orbit': {'a_km': 74614.74}}
    on_boundary = {'side': 'out', 'orbit': {'a_km': 122050.08}}
    assert not study.marks_sheet_boundary(inside)
    assert not study.marks_sheet_boundary(wrong_side)
    assert study.marks_sheet_boundary(on_boundary)


def test_features_in_frame_checks_the_outer_edge_of_a_feature_defined_by_width() -> None:
    """A sheet whose inner edge lies off the frame but whose outer edge lies in it is named."""
    from util.ring_frame import _ring_view, _sample_ring

    scene = study.build_scene(2.0, 45.0, 'ansa', 'committed', None, key='k')
    geometry, size_v, size_u, km_per_px, view = _ring_view(dict(scene))
    radius, _, _ = _sample_ring(view, geometry, km_per_px, (0.0, size_v), (0.0, size_u))
    low, high = float(radius.min()), float(radius.max())
    inner = low - 100.0
    middle = 0.5 * (low + high)
    scene['ring_system']['features'] = [
        {'name': 'SHEET', 'orbit': {'a_km': inner}, 'width_km': middle - inner}
    ]
    assert study.features_in_frame(scene) == ['SHEET']
