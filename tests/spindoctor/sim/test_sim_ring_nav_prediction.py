"""Navigator-side ring_system predictions: projection, boundary, and hidden truth.

``NavModelRingsSimulated`` consumes only the navigator view: the
shared projection geometry and the navigable features' catalog orbits.
These tests pin that a predicted edge lands on the rendered feature
boundary for an inclined, rotated system (both sides project through the
shared helpers), that the planted ``orbit_error`` never reaches the
prediction (the navigator predicts catalog positions), and that
non-navigable features produce no model at all.
"""

import math
from typing import Any, cast

import numpy as np
import pytest
from tests.spindoctor.sim.scenes import frame_scene, ring_system_block

from spindoctor.config import DEFAULT_CONFIG
from spindoctor.feature.feature import NavFeature
from spindoctor.feature.geometry import RingEdgePolyline
from spindoctor.nav_model.simulated.rings import NavModelRingsSimulated
from spindoctor.nav_orchestrator.nav_context import NavContext
from spindoctor.obs.obs_inst_sim import ObsSim
from spindoctor.sim.scene.boundary import build_nav_params
from spindoctor.sim.scene.validate import parse_scene, validate_sim_params
from spindoctor.sim.shared.ring_projection import (
    RingProjection,
    ring_plane_from_sky,
    ring_radial_scale,
)
from spindoctor.support.constants import PIXEL_CENTER_TO_CORNER_PX
from spindoctor.support.types import NDArrayFloatType

_SIZE = 160
_CENTER = _SIZE / 2.0

# Rows either side of a vertex that the column scan reads.  Three is enough to
# reach clear of the band's edge on both sides without meeting its other edge.
_SCAN_HALF_ROWS = 3

# Bound on the mean signed distance between the predicted edge and the
# rendered boundary.  The per-vertex scatter is about half a pixel and the
# edges carry hundreds of vertices, so the mean settles two orders of
# magnitude inside this; half a pixel of convention error lands five times
# outside it.
_EDGE_MEAN_BOUND_PX = 0.1


def _scene(feature: dict[str, Any], *, perspective: bool = False, **extra: Any) -> dict[str, Any]:
    """A noise-free calibrated scene with one inclined, rotated feature.

    A perspective scene moves the system's center 25 px off the optical axis and sees it
    from 400 ring-plane pixels away, where a 45 px band's near side is drawn about a
    quarter wider than its far side. The plate scale is set to 1/400 radian per pixel and
    the range is 400 km, which gives 1 km per ring-plane pixel.
    """
    ring_system = ring_system_block(
        _CENTER - 15.0 if perspective else _CENTER,
        _CENTER + 20.0 if perspective else _CENTER,
        [feature],
        opening_deg_obs=35.0,
        node_deg=25.0,
        **({'range_km': 400.0} if perspective else {}),
    )
    if perspective:
        extra['detector'] = {
            **extra.get('detector', {}),
            'sky_pixel_scale_arcsec': math.degrees(1.0 / 400.0) * 3600.0,
        }
    scene = frame_scene(
        instrument='coiss_calib_nac',
        size=_SIZE,
        seed=5,
        scene_name='ring_nav_probe',
        ring_system=ring_system,
        **extra,
    )
    return validate_sim_params(scene, source='ring_nav_probe')


def _ringlet(**extra: Any) -> dict[str, Any]:
    feature: dict[str, Any] = {
        'name': 'BAND',
        'kind': 'ringlet',
        'tau': 2.0,
        'width_px': 12.0,
        'navigable': True,
        'orbit': {'a_px': 45.0, 'ae_px': 4.0, 'long_peri_deg': 30.0, 'rate_peri_deg_per_day': 0.0},
    }
    feature.update(extra)
    return feature


def _obs(scene: dict[str, Any]) -> ObsSim:
    return ObsSim.from_file('/tmp/ring_nav_probe.yaml', sim_params=scene)


def _nav_features(obs: ObsSim) -> list[NavFeature]:
    models = NavModelRingsSimulated.instances_for_obs(obs, config=DEFAULT_CONFIG)
    assert len(models) == 1
    models[0].create_model()
    return models[0].to_features(cast(NavContext, None))


def _edge_vertices_data(obs: ObsSim) -> dict[str, Any]:
    """Predicted edge vertices keyed by edge type, in data coordinates."""
    out: dict[str, Any] = {}
    for feature in _nav_features(obs):
        if feature.feature_type.name != 'RING_EDGE':
            continue
        geometry = feature.geometry
        assert isinstance(geometry, RingEdgePolyline)
        vertices = geometry.vertices_vu.copy()
        vertices[:, 0] -= obs.extfov_margin_v
        vertices[:, 1] -= obs.extfov_margin_u
        out[feature.feature_id.rsplit(':', 1)[-1]] = vertices
    return out


def _coverage_fractions(obs: ObsSim) -> NDArrayFloatType:
    """Return the rendered band's per-pixel covered fraction.

    The band renders at one brightness, so dividing by that plateau turns the
    frame into the fraction of each pixel the band covers, which is what makes
    a sub-pixel measurement of its boundary possible at all.

    Parameters:
        obs: Observation carrying the rendered frame.
    """
    data = np.asarray(obs.data, dtype=np.float64)
    plateau = float(np.median(data[data > 0.9 * data.max()]))
    fractions: NDArrayFloatType = np.clip(data / plateau, 0.0, 1.0)
    return fractions


def _edge_residuals_px(coverage: NDArrayFloatType, vertices: np.ndarray) -> list[float]:
    """Return each vertex's signed row distance from the rendered boundary.

    A column through a near-horizontal stretch of the band runs from fully
    covered to fully empty, and the covered length in that column is the sum
    of its coverage fractions, which puts the boundary at a definite sub-pixel
    row.  Columns where more than one pixel is partly covered are where the
    band runs steeply and a column is the wrong direction to measure along, so
    they are left out rather than measured badly.

    Parameters:
        coverage: Per-pixel covered fraction of the rendered frame.
        vertices: Predicted ``(v, u)`` vertices in data coordinates.
    """
    residuals: list[float] = []
    for v, u in vertices:
        v_i = round(float(v))
        u_i = round(float(u))
        low = v_i - _SCAN_HALF_ROWS
        high = v_i + _SCAN_HALF_ROWS
        if low < 0 or high >= _SIZE or not 0 <= u_i < _SIZE:
            continue
        column = coverage[low : high + 1, u_i]
        if int(((column > 0.001) & (column < 0.999)).sum()) > 1:
            continue
        if column[0] > 0.999 and column[-1] < 0.001:
            boundary = low - 0.5 + float(column.sum())
        elif column[0] < 0.001 and column[-1] > 0.999:
            boundary = high + 0.5 - float(column.sum())
        else:
            continue
        residuals.append(float(v) - boundary)
    return residuals


def test_predicted_edge_vertices_are_whole_pixel_centric_positions() -> None:
    """Each predicted edge vertex names a pixel, so it carries no fraction.

    The edges are read off a rasterized border mask, so a vertex is a row and
    a column stated in pixel centric coordinates.  A fraction in one means a
    conversion reached the polyline that the technique side would then have to
    undo.
    """
    obs = _obs(_scene(_ringlet()))
    for vertices in _edge_vertices_data(obs).values():
        assert np.array_equal(vertices, np.rint(vertices))


def test_predicted_edges_land_on_the_projected_render() -> None:
    """At B = 35, node = 25 the prediction sits on the rendered boundary.

    Both sides project through the shared opening-angle helpers, so a
    predicted edge vertex must sit on the boundary of the rendered
    (foreshortened, rotated) band.  The band renders with partly covered
    pixels at its edge, so the boundary has a sub-pixel row and the
    prediction can be measured against it instead of being truncated to a
    pixel and asked only to land near a transition.

    A single column scan across a curving edge is noisy, so the statistic is
    the mean signed distance over the edge: its scatter is about half a pixel
    per vertex and there are hundreds of them, which puts the mean well
    inside a tenth of a pixel and leaves the half pixel this bound exists to
    catch five times outside it.
    """
    obs = _obs(_scene(_ringlet()))
    coverage = _coverage_fractions(obs)
    edges = _edge_vertices_data(obs)
    assert set(edges) == {'inner', 'outer'}
    for vertices in edges.values():
        residuals = _edge_residuals_px(coverage, vertices)
        assert len(residuals) > 50
        assert abs(float(np.mean(residuals))) < _EDGE_MEAN_BOUND_PX


def test_predicted_edges_land_on_a_perspective_render() -> None:
    """In perspective, off the optical axis, the prediction sits on the rendered boundary.

    Both sides draw through the same perspective view, so the statistic and its bound
    are those of the orthographic case above.
    """
    obs = _obs(_scene(_ringlet(), perspective=True))
    coverage = _coverage_fractions(obs)
    edges = _edge_vertices_data(obs)
    assert set(edges) == {'inner', 'outer'}
    for vertices in edges.values():
        residuals = _edge_residuals_px(coverage, vertices)
        assert len(residuals) > 50
        assert abs(float(np.mean(residuals))) < _EDGE_MEAN_BOUND_PX


def test_orbit_error_never_reaches_the_prediction() -> None:
    """The planted ephemeris error displaces the render, not the prediction.

    The same scene with and without a 6 px semimajor-axis error predicts
    byte-identical edges (the navigator sees catalog values only) while the
    rendered images differ -- the misplacement the navigator must absorb.
    """
    clean = _obs(_scene(_ringlet()))
    planted = _obs(_scene(_ringlet(orbit_error={'delta_a_px': 6.0})))
    clean_edges = _edge_vertices_data(clean)
    planted_edges = _edge_vertices_data(planted)
    np.testing.assert_array_equal(planted_edges['inner'], clean_edges['inner'])
    np.testing.assert_array_equal(planted_edges['outer'], clean_edges['outer'])
    assert not np.array_equal(np.asarray(planted.data), np.asarray(clean.data))


def _structure_keys() -> dict[str, Any]:
    """A structure using every structure key."""
    return {
        'lon_start_deg': 20.0,
        'lon_end_deg': 250.0,
        'lon_taper_deg': 10.0,
        'clumps': [{'lam_deg': 100.0, 'fwhm_deg': 20.0, 'tau_gain': 0.5}],
        'kinks': [{'lam_deg': 150.0, 'fwhm_deg': 30.0, 'amp_px': 2.0}],
        'clump_population': {'count': 20, 'fwhm_deg': [2.0, 8.0], 'tau_gain': [-0.5, 2.0]},
        'kink_population': {'count': 8, 'fwhm_deg': [3.0, 10.0], 'amp_px': [-1.5, 1.5]},
        'azimuthal': {'modulation': {'amplitude': 0.3}},
    }


def test_structure_never_reaches_the_prediction() -> None:
    """A feature's arc, clumps, kinks, populations, and brightness change the render only.

    The same scene with and without the structure predicts byte-identical edges, while
    the rendered images differ.
    """
    clean = _obs(_scene(_ringlet()))
    planted = _obs(_scene(_ringlet(structure=_structure_keys())))
    clean_edges = _edge_vertices_data(clean)
    planted_edges = _edge_vertices_data(planted)
    np.testing.assert_array_equal(planted_edges['inner'], clean_edges['inner'])
    np.testing.assert_array_equal(planted_edges['outer'], clean_edges['outer'])
    assert not np.array_equal(np.asarray(planted.data), np.asarray(clean.data))


def _hidden_shape_keys() -> dict[str, Any]:
    """A hidden m = 7 mode and edge wave, a hidden width, and a hidden optical depth."""
    return {
        'orbit_error': {
            'extra_modes': [{'m': 7, 'amp_px': 2.0, 'peri_deg': 20.0}],
            'edge_wave': {'amp_px': 1.0, 'wavelength_px': 8.0, 'edge_wave_damping_deg': 50.0},
        },
        'shape_error': {'delta_width_px': 3.0, 'delta_tau': 0.5},
    }


def test_a_hidden_m7_mode_changes_the_image() -> None:
    """A planted m = 7 mode draws a different frame from the scene without it."""
    clean = _obs(_scene(_ringlet()))
    planted = _obs(_scene(_ringlet(orbit_error=_hidden_shape_keys()['orbit_error'])))
    assert not np.array_equal(np.asarray(planted.data), np.asarray(clean.data))


def test_a_hidden_m7_mode_leaves_the_navigator_view_as_it_is() -> None:
    """The navigator's view of a scene is the same with and without the planted mode."""
    mode = {'extra_modes': [{'m': 7, 'amp_px': 2.0, 'peri_deg': 20.0}]}
    clean = parse_scene(_scene(_ringlet()))
    planted = parse_scene(_scene(_ringlet(orbit_error=mode)))
    assert build_nav_params(planted) == build_nav_params(clean)


def test_hidden_shapes_never_reach_the_navigator_view() -> None:
    """A hidden mode, edge wave, width, and optical depth leave the view as it is."""
    clean = parse_scene(_scene(_ringlet()))
    planted = parse_scene(_scene(_ringlet(**_hidden_shape_keys())))
    assert build_nav_params(planted) == build_nav_params(clean)


def test_hidden_shapes_never_reach_the_prediction() -> None:
    """The predicted edges are byte-identical with and without the hidden shapes."""
    clean = _edge_vertices_data(_obs(_scene(_ringlet())))
    planted = _edge_vertices_data(_obs(_scene(_ringlet(**_hidden_shape_keys()))))
    np.testing.assert_array_equal(planted['inner'], clean['inner'])
    np.testing.assert_array_equal(planted['outer'], clean['outer'])


def test_a_hidden_profile_error_leaves_the_navigator_view_as_it_is() -> None:
    """The navigator's view of a tabulated envelope keeps the catalog's samples."""
    envelope = {
        'name': 'ENV',
        'kind': 'envelope',
        'tau': 1.0,
        'navigable': True,
        'orbit': {'a_px': 45.0},
        'profile': [
            {'offset_px': -4.0, 'level': 0.0},
            {'offset_px': 0.0, 'level': 1.0},
            {'offset_px': 4.0, 'level': 0.0},
        ],
    }
    errors = [{}, {'delta_level': 0.2}, {'delta_offset_px': 1.0}]
    planted = {**envelope, 'shape_error': {'profile_errors': errors}}
    assert build_nav_params(parse_scene(_scene(planted))) == build_nav_params(
        parse_scene(_scene(envelope))
    )


def test_non_navigable_feature_builds_no_model() -> None:
    """A rendered confounder feature produces no navigator-side model."""
    obs = _obs(_scene({**_ringlet(), 'navigable': False}))
    assert float(np.asarray(obs.data).max()) > 0.0
    assert NavModelRingsSimulated.instances_for_obs(obs, config=DEFAULT_CONFIG) == []


def test_navigable_envelope_predicts_nothing() -> None:
    """A smooth envelope has no edge, so a navigator told about it predicts no feature."""
    envelope = {
        'name': 'HALO',
        'kind': 'envelope',
        'tau': 1.5,
        'fwhm_px': 12.0,
        'navigable': True,
        'orbit': {'a_px': 45.0},
    }
    obs = _obs(_scene(envelope))
    empty = _obs(_scene({**envelope, 'tau': 1e-6}))
    # The same scene with a negligible envelope is the empty-sky baseline.
    assert bool((np.asarray(obs.data) != np.asarray(empty.data)).any())
    assert _nav_features(obs) == []
    assert _nav_features(empty) == []


def test_edge_kind_predicts_a_single_boundary() -> None:
    """An 'edge' feature emits one RING_EDGE and no annulus template."""
    feature = {
        'name': 'SHEETEDGE',
        'kind': 'edge',
        'tau': 1.5,
        'side': 'in',
        'navigable': True,
        'orbit': {'a_px': 45.0},
    }
    features = _nav_features(_obs(_scene(feature)))
    kinds = [f.feature_type.name for f in features]
    assert kinds == ['RING_EDGE']
    assert features[0].feature_id == 'ring_edge:SHEETEDGE:edge'


@pytest.mark.parametrize(
    ('side', 'edge_type', 'expected_radius_px'),
    [('out', 'outer', 45.0 + 12.0), ('in', 'inner', 45.0)],
    ids=['side-out-sharp-end-at-a-plus-width', 'side-in-sharp-end-at-a'],
)
def test_a_ramp_predicts_its_sharp_end(
    side: str, edge_type: str, expected_radius_px: float
) -> None:
    """A ramp's one predicted edge sits on its sharp end, read through width_px.

    A ``side: 'out'`` ramp rises from zero at ``a_px`` to ``tau`` at
    ``a_px + width_px`` and drops there, so its fittable boundary is the outer
    radius ``a_px + width_px``; a ``side: 'in'`` ramp's sharp end is the orbit
    itself.  Each predicted vertex is a border pixel, so its center lies within
    one image pixel of the boundary: its ring-plane radius differs from the
    expected radius by at most the ring-plane distance one image pixel spans
    there.  Reading the width under any other key would put the ``out`` edge
    12 ring-plane pixels inward, at ``a_px``.
    """
    feature = {
        'name': 'RAMP',
        'kind': 'ramp',
        'side': side,
        'tau': 1.0,
        'width_px': 12.0,
        'navigable': True,
        'orbit': {'a_px': 45.0},
    }
    edges = _edge_vertices_data(_obs(_scene(feature)))
    assert set(edges) == {edge_type}
    vertices = edges[edge_type]
    assert len(vertices) > 50
    dv = vertices[:, 0] + PIXEL_CENTER_TO_CORNER_PX - _CENTER
    du = vertices[:, 1] + PIXEL_CENTER_TO_CORNER_PX - _CENTER
    r, _lam, x, y = ring_plane_from_sky(dv, du, projection=RingProjection(35.0, 25.0))
    pixel_span = ring_radial_scale(r, x, y, projection=RingProjection(35.0, 0.0))
    offsets_px = (r - expected_radius_px) / pixel_span
    assert float(np.max(np.abs(offsets_px))) <= 1.0


def test_ringlet_emits_annulus_template_and_two_edges() -> None:
    """A navigable ringlet emits the correlation template plus both edges."""
    features = _nav_features(_obs(_scene(_ringlet())))
    kinds = sorted(f.feature_type.name for f in features)
    assert kinds == ['RING_ANNULUS', 'RING_EDGE', 'RING_EDGE']
    annulus = next(f for f in features if f.feature_type.name == 'RING_ANNULUS')
    assert annulus.template_img is not None
    assert float(annulus.template_img.max()) == 1.0


def test_declared_orbit_sigma_shrinks_where_the_ring_is_foreshortened() -> None:
    """On a ring opened 35 degrees a declared sigma_a is image-plane at every vertex.

    Along the line of nodes a radial error moves the edge its full size; across
    it the projection shrinks the move by sin(35 deg), and so does the sigma.
    """
    features = _nav_features(_obs(_scene(_ringlet(declared_orbit_sigma={'sigma_a_px': 3.0}))))
    edges = [
        cast(RingEdgePolyline, f.geometry) for f in features if f.feature_type.name == 'RING_EDGE'
    ]
    sigmas = np.concatenate([g.sigma_radial_per_vertex_px for g in edges])
    assert float(sigmas.max()) == pytest.approx(3.0, rel=0.02)
    assert float(sigmas.min()) == pytest.approx(3.0 * np.sin(np.radians(35.0)), rel=0.02)
