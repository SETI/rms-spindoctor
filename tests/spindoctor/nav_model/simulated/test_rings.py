"""Simulated-rings NavModel feature emission.

``NavModelRingsSimulated`` predicts a navigable ring_system ringlet and
emits a ``RING_ANNULUS`` (for the correlation path) plus one ``RING_EDGE``
per catalog edge -- a radial-normal polyline ``RingEdgeNav`` fits.  These
tests cover that both feature kinds are emitted and that the edge polyline
carries outward radial unit normals.
"""

from typing import Any, cast

import numpy as np
import pytest

from spindoctor.config import DEFAULT_CONFIG
from spindoctor.feature.composition import compose_template_features
from spindoctor.feature.geometry import RingEdgePolyline
from spindoctor.nav_model.simulated import rings as rings_module
from spindoctor.nav_model.simulated.predicted_ring import create_predicted_ring_feature
from spindoctor.nav_model.simulated.rings import NavModelRingsSimulated
from spindoctor.nav_orchestrator.nav_context import NavContext
from spindoctor.obs.obs_inst_sim import ObsSim
from spindoctor.schema import parse
from spindoctor.sim.scene.idealized_ring import IdealizedRingFeatureEntry, IdealizedRingSystem
from spindoctor.sim.shared import ring_layout
from spindoctor.sim.shared.ring_projection import RingProjection

_SIZE = 220


def _feature_params() -> dict[str, Any]:
    """A centered navigable ringlet with curved inner and outer edges."""
    return {
        'name': 'SATURN',
        'kind': 'ringlet',
        'tau': 2.0,
        'width_px': 25.0,
        'navigable': True,
        'orbit': {'a_px': 60.0, 'ae_px': 0.0, 'long_peri_deg': 0.0, 'rate_peri_deg_per_day': 0.0},
    }


def _ring_system() -> dict[str, Any]:
    """A face-on ring_system block carrying the ringlet."""
    return {
        'geometry': {
            'center_v': _SIZE / 2.0,
            'center_u': _SIZE / 2.0,
            'opening_deg_obs': 90.0,
            'node_deg': 0.0,
        },
        'features': [_feature_params()],
    }


def _typed_system(ring_system: dict[str, Any]) -> IdealizedRingSystem:
    """The navigator's typed ring system for a ``ring_system`` mapping."""
    return parse(IdealizedRingSystem, ring_system, source='test')


def _typed_feature(feature: dict[str, Any]) -> IdealizedRingFeatureEntry:
    """The navigator's typed ring feature for a ``ring_system.features`` entry."""
    system = _typed_system({**_ring_system(), 'features': [feature]})
    assert system.features is not None
    return system.features[0]


def _model(params: dict[str, Any], system: dict[str, Any]) -> NavModelRingsSimulated:
    """The simulated ring model for a feature mapping within a ring system mapping."""
    return NavModelRingsSimulated(
        'rings', _obs(), 'SATURN', _typed_feature(params), _typed_system(system)
    )


def _obs() -> ObsSim:
    """A coiss_nac sim obs carrying the ringlet."""
    return ObsSim.from_file(
        '/tmp/ring_sim.json',
        sim_params={
            'size_v': _SIZE,
            'size_u': _SIZE,
            'instrument': 'coiss_nac',
            'random_seed': 1,
            'ring_system': _ring_system(),
        },
    )


def _features() -> list[Any]:
    """Build the ring model and return its emitted features."""
    model = _model(_feature_params(), _ring_system())
    model.create_model()
    return model.to_features(cast(NavContext, None))


def test_emits_ring_annulus() -> None:
    """The correlation-path RING_ANNULUS feature is still emitted."""
    types = [f.feature_type.name for f in _features()]
    assert 'RING_ANNULUS' in types


def test_emits_ring_edge_per_edge() -> None:
    """One RING_EDGE is emitted for each catalog edge (inner + outer)."""
    edges = [f for f in _features() if f.feature_type.name == 'RING_EDGE']
    assert len(edges) == 2


def test_ring_edge_is_curved() -> None:
    """A circular ring arc is flagged as not straight (a 2-DoF constraint)."""
    edges = [f for f in _features() if f.feature_type.name == 'RING_EDGE']
    geometry = edges[0].geometry
    assert isinstance(geometry, RingEdgePolyline)
    assert geometry.is_straight_line is False


def test_ring_edge_normals_are_unit_radial() -> None:
    """The edge polyline carries unit-length normals."""
    edges = [f for f in _features() if f.feature_type.name == 'RING_EDGE']
    geometry = edges[0].geometry
    assert isinstance(geometry, RingEdgePolyline)
    norms = np.hypot(geometry.normals_vu[:, 0], geometry.normals_vu[:, 1])
    assert np.allclose(norms, 1.0, atol=1e-9)


def test_ring_edge_normals_point_outward() -> None:
    """Each normal points away from the ring center (increasing radius)."""
    obs = _obs()
    center_v = _SIZE / 2.0 + obs.extfov_margin_v
    center_u = _SIZE / 2.0 + obs.extfov_margin_u
    edges = [f for f in _features() if f.feature_type.name == 'RING_EDGE']
    geometry = edges[0].geometry
    assert isinstance(geometry, RingEdgePolyline)
    radial = geometry.vertices_vu - np.array([[center_v, center_u]])
    dots = np.sum(radial * geometry.normals_vu, axis=1)
    assert bool((dots > 0.0).all())


def test_ring_annulus_template_is_bbox_local_postage_stamp() -> None:
    """The RING_ANNULUS template payload is exactly the size of its bbox.

    The compose_template_features convention anchors the template's (0, 0)
    at the bbox origin, so an ext-FOV-sized template with an interior bbox
    paints the ring displaced by the bbox origin (the annulus NCC then
    recovers an offset wrong by exactly the ext-FOV margin).
    """
    annuli = [f for f in _features() if f.feature_type.name == 'RING_ANNULUS']
    assert len(annuli) == 1
    annulus = annuli[0]
    bbox = annulus.geometry.bbox_extfov_vu
    expected_shape = (bbox[2] - bbox[0], bbox[3] - bbox[1])
    assert annulus.template_img is not None
    assert annulus.template_mask is not None
    assert annulus.template_img.shape == expected_shape
    assert annulus.template_mask.shape == expected_shape
    assert annulus.template_mask.any()


def test_ring_annulus_template_paints_at_ring_radius() -> None:
    """Composing the annulus paints pixels at the ring's radius from its center.

    Re-composes the emitted feature into an ext-FOV canvas (the same path
    RingAnnulusNav uses) and checks every painted pixel sits between the
    ringlet's inner and outer radii from the predicted center -- the
    placement invariant the displaced-template defect broke.

    The bound is exact rather than slack.  A pixel is painted when its
    anti-aliasing shade exceeds zero, and that shade ramps over one pixel
    centered on the edge, so a painted pixel's center lies at most half a pixel
    outside the 60-to-85 px band.  Measuring that from array indices only
    gives the same number the renderer used because the predicted center is
    pixel centric too, the system those indices are in; a center carried in
    pixel corner coordinates would put the whole measurement half a pixel off
    on each axis and paint pixels 1.2 px outside the band.
    """
    obs = _obs()
    annuli = [f for f in _features() if f.feature_type.name == 'RING_ANNULUS']
    annulus = annuli[0]
    extfov_shape = (
        _SIZE + 2 * obs.extfov_margin_v,
        _SIZE + 2 * obs.extfov_margin_u,
    )
    _, mask = compose_template_features([annulus], extfov_shape)
    assert mask.any()
    center_v, center_u = annulus.geometry.predicted_center_vu
    vs, us = np.where(mask)
    radii = np.hypot(vs - center_v, us - center_u)
    # Inner edge at 60 px, outer at 85 px, plus the half pixel the
    # anti-aliasing ramp reaches past each of them.
    assert radii.min() >= 60.0 - 0.5
    assert radii.max() <= 85.0 + 0.5


def test_ring_edge_carries_declared_orbit_sigma() -> None:
    """A declared orbit uncertainty lands on the emitted geometry unfloored.

    The semimajor-axis and radial-amplitude sigmas combine in QUADRATURE:
    the eccentric term enters the radial displacement as
    ``-delta(ae) cos(theta - peri)``, so the max-over-longitude 1-sigma of
    the two independent terms is their quadrature sum, not their arithmetic
    sum (which would overstate the envelope by up to sqrt(2) and double the
    variance at equal terms).
    """
    params = _feature_params()
    params['declared_orbit_sigma'] = {'sigma_a_px': 2.0, 'sigma_ae_px': 0.5}
    model = _model(params, _ring_system())
    model.create_model()
    features = model.to_features(cast(NavContext, None))
    edges = [f for f in features if f.feature_type.name == 'RING_EDGE']
    assert edges
    expected = float(np.hypot(2.0, 0.5))
    for edge in edges:
        geometry = edge.geometry
        assert isinstance(geometry, RingEdgePolyline)
        assert geometry.sigma_orbit_radial_px == pytest.approx(expected, rel=1e-5)


def test_ring_edge_orbit_sigma_zero_when_undeclared() -> None:
    """Without declared_orbit_sigma the systematic channel carries nothing.

    The per-vertex radial sigma keeps its one-pixel sampling floor, but the
    fully-correlated orbit sigma must stay exactly zero -- the floor is a
    statistical scale, not a coherent displacement bound.
    """
    edges = [f for f in _features() if f.feature_type.name == 'RING_EDGE']
    assert edges
    for edge in edges:
        geometry = edge.geometry
        assert isinstance(geometry, RingEdgePolyline)
        assert geometry.sigma_orbit_radial_px == 0.0
        assert float(geometry.sigma_radial_per_vertex_px.min()) == 1.0


def _eccentric_edges(declared: dict[str, float | None]) -> list[RingEdgePolyline]:
    """The edge geometries of an eccentric ringlet (ae 6 px) declaring ``declared``."""
    params = _feature_params()
    params['orbit'] = {**params['orbit'], 'ae_px': 6.0, 'long_peri_deg': 30.0}
    params['declared_orbit_sigma'] = declared
    system = _ring_system()
    system['features'] = [params]
    model = _model(params, system)
    model.create_model()
    features = model.to_features(cast(NavContext, None))
    geometries = [f.geometry for f in features if f.feature_type.name == 'RING_EDGE']
    assert geometries
    return [cast(RingEdgePolyline, g) for g in geometries]


def _conic_peri_envelope_px(a_px: float, ae_px: float) -> float:
    """The largest normal shift per radian of pericenter on the face-on exact conic.

    For ``r = a (1 - e**2) / (1 + e cos(theta))`` a pericenter change moves the
    edge radially by ``|dr/dtheta|``; the edge's normal tilts from radial by
    ``atan(dr/dtheta / r)``, so the move along the normal is that over
    ``sqrt(1 + (dr/dtheta / r)**2)``.
    """
    e = ae_px / a_px
    theta = np.linspace(0.0, 2.0 * np.pi, 100_001)
    r = a_px * (1.0 - e * e) / (1.0 + e * np.cos(theta))
    slope = a_px * (1.0 - e * e) * e * np.sin(theta) / (1.0 + e * np.cos(theta)) ** 2
    return float(np.max(np.abs(slope) / np.sqrt(1.0 + (slope / r) ** 2)))


def test_a_declared_pericenter_sigma_widens_the_orbit_envelope() -> None:
    """The envelope adds the pericenter term in quadrature where it beats sigma_ae."""
    edges = _eccentric_edges({'sigma_a_px': 1.0, 'sigma_long_peri_deg': 10.0})
    peri_term = _conic_peri_envelope_px(60.0, 6.0) * np.radians(10.0)
    expected = float(np.sqrt(1.0 + peri_term**2))
    # The normal shift is read from the distance field's one-pixel gradient
    # stencil, good to a few parts in a thousand on a 60 px edge.
    assert [g.sigma_orbit_radial_px for g in edges] == pytest.approx(
        [expected] * len(edges), rel=5e-3
    )


def test_the_pericenter_envelope_follows_the_exact_conic() -> None:
    """At e = 0.5 the envelope follows the exact conic, well above the linear ``ae``."""
    params = _feature_params()
    params['orbit'] = {**params['orbit'], 'ae_px': 30.0, 'long_peri_deg': 30.0}
    params['declared_orbit_sigma'] = {'sigma_long_peri_deg': 1.0}
    model = _model(params, _ring_system())
    model.create_model()
    features = model.to_features(cast(NavContext, None))
    edge = next(f for f in features if f.feature_type.name == 'RING_EDGE')
    geometry = cast(RingEdgePolyline, edge.geometry)
    expected = _conic_peri_envelope_px(60.0, 30.0) * np.radians(1.0)
    assert geometry.sigma_orbit_radial_px == pytest.approx(expected, rel=5e-3)


def test_a_declared_pericenter_sigma_widens_the_vertices_off_the_apsides() -> None:
    """Each vertex adds ``ae |sin(lam - peri)| sigma_peri``, most at quadrature, none at apsides."""
    edges = _eccentric_edges({'sigma_a_px': 2.0, 'sigma_long_peri_deg': 10.0})
    peri_term = 6.0 * np.radians(10.0)
    assert [float(g.sigma_radial_per_vertex_px.max()) for g in edges] == pytest.approx(
        [2.0 + peri_term] * len(edges), rel=0.02
    )
    assert [float(g.sigma_radial_per_vertex_px.min()) for g in edges] == pytest.approx(
        [2.0] * len(edges), abs=0.02 * peri_term
    )


def test_the_envelope_adds_amplitude_and_pericenter_terms_in_quadrature() -> None:
    """With both declared, the envelope peaks at the apsides at ``hypot(sigma_a, sigma_ae)``.

    There the pericenter partial vanishes and the amplitude partial is exactly 1,
    and ``ae sigma_peri`` (about 1.05 px) stays below ``sigma_ae`` elsewhere, so the
    quadrature envelope is ``sqrt(1 + 2**2)``; a linear sum would give 3.
    """
    edges = _eccentric_edges({'sigma_a_px': 1.0, 'sigma_ae_px': 2.0, 'sigma_long_peri_deg': 10.0})
    expected = float(np.sqrt(1.0 + 2.0**2))
    assert [g.sigma_orbit_radial_px for g in edges] == pytest.approx(
        [expected] * len(edges), rel=5e-3
    )


def test_each_vertex_sigma_follows_the_exact_conic_from_pericenter() -> None:
    """Each vertex's sigma is ``sigma_peri |dr/dperi|`` along its normal, at its own longitude.

    The ringlet's inner edge follows the orbit (a 60 px, ae 6 px, pericenter 30
    degrees) and its outer edge the same orbit widened to a 85 px.  On the face-on
    ring a vertex's longitude is its sky angle from the center, and the exact conic
    ``r = a (1 - e**2) / (1 + e cos theta)`` gives its pericenter partial.  The
    match holds to the distance field's gradient stencil; the low-eccentricity form
    ``ae sin theta`` misses by over 15%, and a 10 degree phase error by over 50%.
    """
    sigma_peri = np.radians(30.0)
    edges = _eccentric_edges({'sigma_long_peri_deg': 30.0})
    obs = _obs()
    center_v = _SIZE / 2.0 + obs.extfov_margin_v
    center_u = _SIZE / 2.0 + obs.extfov_margin_u
    assert len(edges) == 2
    for geometry, a_px in zip(edges, (60.0, 85.0), strict=True):
        dv = geometry.vertices_vu[:, 0] - center_v
        du = geometry.vertices_vu[:, 1] - center_u
        theta = np.arctan2(-dv, du) - np.radians(30.0)
        e = 6.0 / a_px
        r = a_px * (1.0 - e * e) / (1.0 + e * np.cos(theta))
        slope = a_px * (1.0 - e * e) * e * np.sin(theta) / (1.0 + e * np.cos(theta)) ** 2
        normal_shift = np.abs(slope) / np.sqrt(1.0 + (slope / r) ** 2)
        expected = np.maximum(1.0, sigma_peri * normal_shift)
        np.testing.assert_allclose(geometry.sigma_radial_per_vertex_px, expected, rtol=0.05)


def test_a_pericenter_sigma_on_a_circular_ring_changes_nothing() -> None:
    """A circular edge has no pericenter, so its declared sigma leaves both sigmas alone."""
    params = _feature_params()
    params['declared_orbit_sigma'] = {'sigma_a_px': 2.0, 'sigma_long_peri_deg': 10.0}
    model = _model(params, _ring_system())
    model.create_model()
    features = model.to_features(cast(NavContext, None))
    edges = [
        cast(RingEdgePolyline, f.geometry) for f in features if f.feature_type.name == 'RING_EDGE'
    ]
    assert [g.sigma_orbit_radial_px for g in edges] == pytest.approx([2.0] * len(edges), rel=1e-3)
    sigmas = np.concatenate([g.sigma_radial_per_vertex_px for g in edges])
    np.testing.assert_allclose(sigmas, 2.0, rtol=1e-3)


def _factory_outputs(ring_system: dict[str, Any]) -> list[Any]:
    """The arrays a factory-built simulated ring model predicts for one ring system.

    The ring system rides an observation's scene parameters, and the model comes
    from ``NavModelRingsSimulated.instances_for_obs``, so the observation's
    navigator view sits between the scene and the model, as in navigation.

    Parameters:
        ring_system: The ``ring_system`` block, holding the centered ringlet of
            ``_feature_params`` and a geometry block that may omit keys.

    Returns:
        Each ``RING_EDGE`` feature's vertices, then the ``RING_ANNULUS`` feature's
        bounding box, template image, and template mask.
    """
    obs = ObsSim.from_file(
        '/tmp/ring_sim.json',
        sim_params={
            'size_v': _SIZE,
            'size_u': _SIZE,
            'instrument': 'coiss_nac',
            'random_seed': 1,
            'ring_system': ring_system,
        },
    )
    models = NavModelRingsSimulated.instances_for_obs(obs, config=DEFAULT_CONFIG)
    assert len(models) == 1
    models[0].create_model()
    features = models[0].to_features(cast(NavContext, None))
    edges = [
        cast(RingEdgePolyline, f.geometry).vertices_vu
        for f in features
        if f.feature_type.name == 'RING_EDGE'
    ]
    annuli = [f for f in features if f.feature_type.name == 'RING_ANNULUS']
    assert len(edges) == 2
    assert len(annuli) == 1
    annulus = annuli[0]
    return [
        *edges,
        np.asarray(annulus.geometry.bbox_extfov_vu),
        annulus.template_img,
        annulus.template_mask,
    ]


@pytest.mark.parametrize('key', ['center_v', 'center_u', 'node_deg'])
def test_an_unset_geometry_key_predicts_the_default_geometry(key: str) -> None:
    """A geometry key the scene leaves out takes its default.

    The fixture's geometry states every default explicitly (the frame's center
    and a 0 deg node), so an unset key must predict exactly the fixture's edges
    and annulus template.

    Parameters:
        key: The geometry key left out.
    """
    unset = _ring_system()
    del unset['geometry'][key]
    for unset_array, explicit_array in zip(
        _factory_outputs(unset), _factory_outputs(_ring_system()), strict=True
    ):
        np.testing.assert_array_equal(unset_array, explicit_array)


_RING_GRID: dict[str, Any] = {
    'center_v': _SIZE / 2.0,
    'center_u': _SIZE / 2.0,
    'projection': RingProjection(90.0, 0.0),
    'km_per_pixel': 1.0,
}


def _predicted_radii(feature: dict[str, Any]) -> list[Any]:
    """Each predicted edge's vertex radii from the ring center, for one feature.

    Parameters:
        feature: A ring_system feature mapping, predicted face-on at the center
            of a ``_SIZE``-pixel grid.

    Returns:
        One array of vertex radii per predicted edge, in prediction order.
    """
    prediction = create_predicted_ring_feature(
        (_SIZE, _SIZE), _typed_feature(feature), **_RING_GRID
    )
    center = np.array([_RING_GRID['center_v'], _RING_GRID['center_u']])
    return [np.hypot(*(edge.vertices_vu - center).T) for edge in prediction.edges]


def test_a_ramp_without_a_side_predicts_its_default_outer_edge() -> None:
    """A ramp that leaves out its side takes the ramp default, so its sharp end is outer.

    The ramp starts at 60 px and is 20 px wide, so its outer edge lies at 80 px.
    The vertices are border pixels, so each sits within 1.5 px of that radius (a
    diagonal step reaches about 1.1 px) and their median within 0.1 px of it.
    """
    ramp: dict[str, Any] = {
        'kind': 'ramp',
        'tau': 1.0,
        'width_px': 20.0,
        'orbit': {'a_px': 60.0, 'ae_px': 0.0, 'long_peri_deg': 0.0},
    }
    prediction = create_predicted_ring_feature((_SIZE, _SIZE), _typed_feature(ramp), **_RING_GRID)
    assert [edge.edge_type for edge in prediction.edges] == ['outer']
    (radii,) = _predicted_radii(ramp)
    np.testing.assert_allclose(radii, 80.0, atol=1.5)
    assert float(np.median(radii)) == pytest.approx(80.0, abs=0.1)


def test_an_edge_beside_the_perspective_horizon_has_finite_normals() -> None:
    """An edge seen up to a perspective view's horizon keeps finite normals.

    Seen at B = 45 degrees from 10 px, the ring plane's horizon lies 10 px above the
    ring center, and the edges of a ringlet 200 px out run along it, where an edge
    pixel can have a neighbor that sees past the plane.  The radius grows toward the
    horizon, so every normal points up the frame.
    """
    feature = {**_feature_params(), 'orbit': {'a_px': 200.0, 'ae_px': 0.0, 'long_peri_deg': 0.0}}
    prediction = create_predicted_ring_feature(
        (40, 40),
        _typed_feature(feature),
        center_v=20.0,
        center_u=20.0,
        projection=RingProjection(45.0, 0.0, distance=10.0),
        km_per_pixel=1.0,
    )
    normals = np.concatenate([edge.normals_vu for edge in prediction.edges])
    assert normals.shape[0] > 0
    assert np.isfinite(normals).all()
    assert (normals[:, 0] < 0.0).all()


def test_a_border_pixel_with_no_resolved_direction_is_no_vertex() -> None:
    """Every predicted vertex has a unit normal, and the border mask agrees with them.

    Only the last row of this grid meets the ring plane, so its central border pixel
    lacks a neighbor on the plane along either axis, and with it an outward direction.
    """
    feature = {**_feature_params(), 'orbit': {'a_px': 269.0, 'ae_px': 0.0, 'long_peri_deg': 0.0}}
    prediction = create_predicted_ring_feature(
        (40, 40),
        _typed_feature(feature),
        center_v=49.0,
        center_u=20.5,
        projection=RingProjection(45.0, 0.0, distance=10.0),
        km_per_pixel=1.0,
    )
    outer = next(edge for edge in prediction.edges if edge.edge_type == 'outer')
    assert outer.vertices_vu.tolist() == [[39.0, 14.0], [39.0, 26.0]]
    assert not outer.mask[39, 20]
    for edge in prediction.edges:
        lengths = np.hypot(edge.normals_vu[:, 0], edge.normals_vu[:, 1])
        np.testing.assert_allclose(lengths, 1.0, rtol=1e-12)
        assert int(edge.mask.sum()) == edge.vertices_vu.shape[0]
        assert edge.orbit_partials_px.shape[0] == edge.vertices_vu.shape[0]


@pytest.mark.parametrize(('outer_sigma', 'envelope'), [(1.5, 3.0), (6.0, 6.0)])
def test_an_outer_edge_takes_its_own_declared_uncertainty(
    outer_sigma: float, envelope: float
) -> None:
    """The outer edge's per-vertex sigma follows ``outer_orbit``, the inner edge's the orbit's.

    The feature's orbit uncertainty is the larger of the two, so an outer declaration
    above the inner one sets it.
    """
    params = _feature_params()
    params['declared_orbit_sigma'] = {
        'sigma_a_px': 3.0,
        'outer_orbit': {'sigma_a_px': outer_sigma},
    }
    model = _model(params, _ring_system())
    model.create_model()
    edges = [
        f.geometry
        for f in model.to_features(cast(NavContext, None))
        if f.feature_type.name == 'RING_EDGE'
    ]
    by_radius = []
    for geometry in edges:
        assert isinstance(geometry, RingEdgePolyline)
        radius = float(np.mean(np.hypot(*(geometry.vertices_vu - _SIZE / 2.0).T)))
        by_radius.append((radius, float(geometry.sigma_radial_per_vertex_px.min())))
    assert [sigma for _, sigma in sorted(by_radius)] == pytest.approx([3.0, outer_sigma], rel=1e-3)
    assert [float(g.sigma_orbit_radial_px) for g in edges if isinstance(g, RingEdgePolyline)] == (
        pytest.approx([envelope] * len(edges), rel=1e-3)
    )


@pytest.mark.parametrize(
    ('projection', 'expected'),
    [('auto', False), ('perspective', True), ('orthographic', False)],
)
def test_a_ranged_ring_system_follows_the_scenes_projection(
    projection: str, expected: bool
) -> None:
    """The navigator predicts a ranged system as the renderer draws it, by the scene's rule.

    A face-on ringlet 85 px out, seen by a narrow-angle camera, differs by far less than a
    subpixel between the two views.  The ``auto`` rule predicts it orthographically.
    """
    system = {**_ring_system(), 'range_km': 1.0e6}
    obs = ObsSim.from_file(
        '/tmp/ring_sim.json',
        sim_params={
            'size_v': _SIZE,
            'size_u': _SIZE,
            'instrument': 'coiss_nac',
            'random_seed': 1,
            'ring_system': system,
            'camera_projection': projection,
        },
    )
    model = NavModelRingsSimulated(
        'rings', obs, 'SATURN', _typed_feature(_feature_params()), _typed_system(system)
    )
    assert model._in_perspective(0.0, 0.0) is expected


def _off_axis_ring_model(projection: str) -> NavModelRingsSimulated:
    """The simulated model of a ringlet seen by a wide-angle camera far off the optical axis.

    The ring system's center is 60 px below and 50 px right of the frame center.  The
    ring opens 35 degrees.  The two views draw it over visibly different pixels.
    """
    feature = _feature_params()
    feature['orbit']['a_px'] = 80.0
    system = {
        **_ring_system(),
        'range_km': 1.0e6,
        'geometry': {
            'center_v': _SIZE / 2.0 + 60.0,
            'center_u': _SIZE / 2.0 + 50.0,
            'opening_deg_obs': 35.0,
            'node_deg': 20.0,
        },
        'features': [feature],
    }
    obs = ObsSim.from_file(
        '/tmp/ring_sim.json',
        sim_params={
            'size_v': _SIZE,
            'size_u': _SIZE,
            'instrument': 'coiss_wac',
            'random_seed': 1,
            'ring_system': system,
            'camera_projection': projection,
        },
    )
    model = NavModelRingsSimulated(
        'rings', obs, 'SATURN', _typed_feature(feature), _typed_system(system)
    )
    model.create_model()
    return model


def _predicted_mask(model: NavModelRingsSimulated) -> np.ndarray:
    """The mask a model predicted, on the extended field of view."""
    assert model._prediction is not None
    return np.asarray(model._prediction.mask)


def _reference_mask(model: NavModelRingsSimulated, *, perspective: bool) -> np.ndarray:
    """The mask of the model's ringlet drawn straight through one view."""
    margin = int(model.obs.extfov_margin_v)
    center_v = _SIZE / 2.0 + 60.0
    center_u = _SIZE / 2.0 + 50.0
    projection = RingProjection(
        35.0,
        20.0,
        distance=(model._subject_range_km / model._km_per_pixel) if perspective else None,
        axis_dv=60.0,
        axis_du=50.0,
    )
    prediction = create_predicted_ring_feature(
        (_SIZE + 2 * margin, _SIZE + 2 * margin),
        model._feature_params,
        center_v=center_v + margin,
        center_u=center_u + margin,
        projection=projection,
        km_per_pixel=model._km_per_pixel,
        time=model._time,
        epoch=model._epoch,
    )
    return np.asarray(prediction.mask)


def test_the_two_views_predict_a_wide_angle_off_axis_ring_over_different_pixels() -> None:
    """The perspective and orthographic drawings of this ringlet differ by over 100 pixels."""
    model = _off_axis_ring_model('auto')
    differing = _reference_mask(model, perspective=True) != _reference_mask(
        model, perspective=False
    )
    assert int(np.count_nonzero(differing)) > 100


@pytest.mark.parametrize(
    ('projection', 'perspective'),
    [('auto', True), ('perspective', True), ('orthographic', False)],
)
def test_the_predicted_ring_covers_the_pixels_of_the_view_the_scene_asks_for(
    projection: str, perspective: bool
) -> None:
    """The prediction equals the ringlet drawn through the view the scene's rule picks.

    The ``auto`` rule picks perspective for this wide-angle camera and ring.
    """
    model = _off_axis_ring_model(projection)
    np.testing.assert_array_equal(
        _predicted_mask(model), _reference_mask(model, perspective=perspective)
    )


def test_the_system_reach_is_computed_once_for_every_feature_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Building the models of a two-feature system evaluates the system's reach once."""
    calls: list[int] = []
    real = ring_layout.ring_system_reach_px

    def counting(*args: Any, **kwargs: Any) -> float:
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(rings_module, 'ring_system_reach_px', counting)
    second = {**_feature_params(), 'name': 'OTHER'}
    system = {**_ring_system(), 'range_km': 1.0e6, 'features': [_feature_params(), second]}
    obs = ObsSim.from_file(
        '/tmp/ring_sim.json',
        sim_params={
            'size_v': _SIZE,
            'size_u': _SIZE,
            'instrument': 'coiss_nac',
            'random_seed': 1,
            'ring_system': system,
            'camera_projection': 'auto',
        },
    )
    models = NavModelRingsSimulated.instances_for_obs(obs, config=DEFAULT_CONFIG)
    assert len(models) == 2
    assert len(calls) == 1


def test_an_explicit_projection_never_evaluates_the_system_reach(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A scene that asks for perspective decides the projection without the reach."""

    def refuse(*args: Any, **kwargs: Any) -> float:
        raise AssertionError('the reach was evaluated')

    monkeypatch.setattr(rings_module, 'ring_system_reach_px', refuse)
    system = {**_ring_system(), 'range_km': 1.0e6}
    obs = ObsSim.from_file(
        '/tmp/ring_sim.json',
        sim_params={
            'size_v': _SIZE,
            'size_u': _SIZE,
            'instrument': 'coiss_nac',
            'random_seed': 1,
            'ring_system': system,
            'camera_projection': 'perspective',
        },
    )
    models = NavModelRingsSimulated.instances_for_obs(obs, config=DEFAULT_CONFIG)
    assert cast(NavModelRingsSimulated, models[0])._in_perspective(0.0, 0.0) is True
