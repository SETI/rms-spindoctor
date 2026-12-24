"""Tests of the pure functions of the ring route study."""

from __future__ import annotations

from typing import Any

import numpy as np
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


def _by_name(features: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Index scene features by name."""
    return {feature['name']: feature for feature in features}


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


def test_every_one_sided_catalog_edge_is_navigable_without_material() -> None:
    """Each of the catalog's 13 one-sided edges is in the scene, navigable, with no material."""
    from util.ring_frame import ring_epoch

    edges = [f for f in study.ring_features(ring_epoch()) if f['kind'] == 'edge']
    assert len(edges) == 13
    assert all(edge['navigable'] is True for edge in edges)
    assert all(edge['tau'] == 0.0 for edge in edges)


@pytest.mark.parametrize(
    ('name', 'band_shift'), [('FEATURE_144_OER', 0.0), ('FEATURE_77_OEG', -1.0)]
)
def test_edge_inside_a_sheet_empties_the_sheet_on_its_empty_side(
    name: str, band_shift: float
) -> None:
    """An edge with a sheet on its material side empties a band on its other side.

    FEATURE_144_OER has material inward, so its band lies outward; FEATURE_77_OEG has material
    outward, so its band lies inward.  The band's gap and recovering ramp share the band's
    inner orbit, the edge's catalog orbit moved by ``band_shift`` widths.
    """
    from util.ring_frame import ring_epoch

    by_name = _by_name(study.ring_features(ring_epoch()))
    edge = by_name[name]
    gap, ramp = by_name[f'{name}_STEP_GAP'], by_name[f'{name}_STEP_RAMP']
    width = study.EDGE_STEP_KM
    inner = {**edge['orbit'], 'a_km': edge['orbit']['a_km'] + band_shift * width}
    assert gap['orbit'] == inner
    assert gap['outer_orbit'] == {**inner, 'a_km': inner['a_km'] + width}
    assert ramp['orbit'] == inner
    assert ramp['width_km'] == width
    assert ramp['side'] == ('out' if edge['side'] == 'in' else 'in')
    assert gap['tau'] == ramp['tau'] == study.region_tau(edge['orbit']['a_km'])
    assert not gap['navigable']
    assert not ramp['navigable']


def test_edge_without_a_sheet_on_its_material_side_draws_material_there() -> None:
    """FEATURE_135_IEG has material inward of the C ring, where no sheet lies."""
    from util.ring_frame import ring_epoch

    by_name = _by_name(study.ring_features(ring_epoch()))
    edge, step = by_name['FEATURE_135_IEG'], by_name['FEATURE_135_IEG_STEP']
    assert step['kind'] == 'ramp'
    assert step['side'] == 'out'
    assert step['tau'] == study.RINGLET_TAU
    assert step['orbit'] == {**edge['orbit'], 'a_km': edge['orbit']['a_km'] - study.EDGE_STEP_KM}
    assert not step['navigable']


def test_keeler_gap_is_emptied_between_its_inner_edge_and_the_outer_edge_ringlet() -> None:
    """The Keeler gap spans its inner edge to the A ring outer-edge ringlet's inner edge."""
    from util.ring_frame import ring_epoch

    by_name = _by_name(study.ring_features(ring_epoch()))
    gap = by_name['KEELER_GAP_SPAN']
    ringlet = by_name['KEELER_A_RING_OE_2006_01_01_2009_07_01']
    assert gap['kind'] == 'gap'
    assert gap['orbit'] == by_name['KEELER_GAP']['orbit']
    assert gap['outer_orbit'] == ringlet['orbit']
    assert gap['tau'] == study.region_tau(gap['orbit']['a_km'])
    assert not any(n.startswith('KEELER_GAP_STEP') for n in by_name)


def test_features_in_frame_names_the_edges_the_frame_holds() -> None:
    """A fine-scale frame holds few features, and a coarse-scale frame holds many."""
    fine = study.build_scene(2.0, 45.0, 'ansa', 'committed', None, key='k')
    coarse = study.build_scene(1000.0, 45.0, 'ansa', 'committed', None, key='k')
    assert len(study.features_in_frame(fine)) < len(study.features_in_frame(coarse))


def test_features_in_frame_leaves_out_the_sheets_and_step_helpers() -> None:
    """Only navigable features are listed."""
    coarse = study.build_scene(1000.0, 45.0, 'ansa', 'committed', None, key='k')
    navigable = {f['name'] for f in coarse['ring_system']['features'] if f['navigable']}
    assert set(study.features_in_frame(coarse)) <= navigable


def test_sheet_boundary_edge_takes_the_sheet_step() -> None:
    """The A ring inner edge sits at the A sheet boundary and draws no step of its own."""
    from util.ring_frame import ring_epoch

    by_name = _by_name(study.ring_features(ring_epoch()))
    edge = by_name['A_RING_INNER_EDGE']
    assert edge['orbit']['a_km'] == pytest.approx(study.SHEETS_KM['A_RING'][0], abs=0.001)
    assert not any(n.startswith('A_RING_INNER_EDGE_STEP') for n in by_name)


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


def test_sheet_boundaries_take_the_catalog_edges_full_orbit() -> None:
    """Each boundary that coincides with a catalog edge carries that edge's whole orbit."""
    from util.ring_frame import ring_epoch

    by_name = _by_name(study.ring_features(ring_epoch()))
    huygens = by_name['HUYGENS_GAP']['orbit']
    assert huygens['modes']
    assert by_name['B_RING']['outer_orbit'] == huygens
    assert by_name['CASSINI_DIVISION']['orbit'] == huygens
    assert by_name['CASSINI_DIVISION']['outer_orbit'] == by_name['A_RING_INNER_EDGE']['orbit']
    assert by_name['A_RING']['orbit'] == by_name['A_RING_INNER_EDGE']['orbit']
    keeler = by_name['KEELER_A_RING_OE_2006_01_01_2009_07_01']
    assert keeler['outer_orbit']['modes']
    assert by_name['A_RING']['outer_orbit'] == keeler['outer_orbit']


def test_sheet_boundaries_without_a_catalog_edge_stay_circles() -> None:
    """The C ring's edges and the B ring's inner edge match no catalog edge."""
    from util.ring_frame import ring_epoch

    by_name = _by_name(study.ring_features(ring_epoch()))
    assert by_name['C_RING']['orbit'] == {'a_km': 74615.0}
    assert by_name['C_RING']['outer_orbit'] == {'a_km': 92000.0}
    assert by_name['B_RING']['orbit'] == {'a_km': 92000.0}


def test_b_ring_outer_step_sits_at_the_huygens_gap_edge_radius() -> None:
    """At the ansa the B sheet's outer radius is the catalog edge's radius, not the circle."""
    from util.ring_frame import ring_epoch

    from spindoctor.schema import parse
    from spindoctor.sim.scene.truth import Scene
    from spindoctor.sim.shared.ring import compute_orbit_radii, ring_orbit

    scene = study.build_scene(5.0, 25.0, 'ansa', 'committed', None, key='k')
    typed: Any = parse(Scene, scene, source='test')
    features: dict[str, Any] = {f.name: f for f in typed.ring_system.features}
    epoch = ring_epoch()
    radii = {}
    for name, block in (
        ('sheet', features['B_RING'].outer_orbit),
        ('edge', features['HUYGENS_GAP'].orbit),
    ):
        orbit = ring_orbit(block, km_per_pixel=1.0)
        radii[name] = float(compute_orbit_radii(np.array([0.0]), orbit, epoch=epoch, time=epoch)[0])
    assert radii['sheet'] == pytest.approx(radii['edge'], abs=1e-6)
    assert abs(radii['sheet'] - 117569.41) > 20.0


def test_usable_resolution_is_none_unless_positive_and_finite() -> None:
    """A model that measured no value leaves 0.0, which is no resolution."""
    assert study.usable_resolution(12.5) == 12.5
    assert study.usable_resolution(0.0) is None
    assert study.usable_resolution(-3.0) is None
    assert study.usable_resolution(float('nan')) is None
    assert study.usable_resolution(float('inf')) is None
    assert study.usable_resolution(None) is None


def test_main_refuses_a_scale_off_the_grid(
    tmp_path: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    """A scale that the grid does not enumerate is an error, not an empty run."""
    with pytest.raises(SystemExit):
        study.main(['--results', str(tmp_path / 'r.jsonl'), '--scales', '7.0'])
    assert '[7.0] is not on the grid' in capsys.readouterr().err


@pytest.mark.parametrize('index', [-1, 24])
def test_main_refuses_a_draw_index_off_the_sweep(
    index: int, tmp_path: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    """A draw index outside the sweep's draws is an error before any worker starts."""
    with pytest.raises(SystemExit):
        study.main(['--results', str(tmp_path / 'r.jsonl'), '--draws', str(index)])
    assert f'--draws [{index}] is not a draw index' in capsys.readouterr().err


def test_result_failure_describes_an_internal_error_and_a_contract_violation() -> None:
    """A result that the orchestrator failed for a component's exception is an error."""
    from types import SimpleNamespace

    from spindoctor.support.status_reason import NavStatusReason

    internal = SimpleNamespace(
        status_reason=NavStatusReason.INTERNAL_ERROR,
        internal_error=SimpleNamespace(component='RingEdgeNav', exception_type='ValueError'),
    )
    contract = SimpleNamespace(
        status_reason=NavStatusReason.CONTRACT_VIOLATION, internal_error=None
    )
    ordinary = SimpleNamespace(status_reason=NavStatusReason.OK, internal_error=None)
    assert study.result_failure(internal) == 'internal_error: RingEdgeNav: ValueError'
    assert study.result_failure(contract) == 'contract_violation'
    assert study.result_failure(ordinary) is None
