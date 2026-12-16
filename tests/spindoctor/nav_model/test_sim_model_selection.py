"""Model selection for simulated observations.

A simulated obs must build the sim-params-driven NavModels (not the SPICE-backed
ones).  Titan is the one body routed away from the generic body model on both
sides: its haze hides the surface an ellipsoid prediction assumes, so it belongs
to the haze model alone and the two must never both claim it.
"""

from typing import Any, cast

import pytest

from spindoctor.config import DEFAULT_CONFIG
from spindoctor.nav_model import NavModel, build_models_for_obs
from spindoctor.nav_model.nav_model_body import NavModelBody
from spindoctor.nav_model.simulated.body import NavModelBodySimulated
from spindoctor.nav_model.simulated.titan import (
    REQUIRED_SIM_PARAMS,
    NavModelTitanSimulated,
)
from spindoctor.obs import ObsSnapshotInst
from spindoctor.obs.obs_inst_sim import ObsSim
from spindoctor.sim.scene.idealized import IdealizedBody, NavigatorScene


class _FakeObs:
    """Minimal stand-in that carries only a ``nav_params`` navigator view.

    Because nothing is rendered, a selection rule can be exercised on a body
    the renderer could not draw (a body that states no size renders as a
    divide-by-zero ellipse, which would fail the fixture before the rule under
    test ran).
    """

    def __init__(self, nav_params: NavigatorScene) -> None:
        self.nav_params = nav_params


def _fake_obs(bodies: list[dict[str, Any]]) -> ObsSnapshotInst:
    """Return a ``_FakeObs`` of the given bodies, typed as the rules' observation."""
    view = NavigatorScene(
        instrument='coiss_nac',
        size_v=96,
        size_u=96,
        binning=1,
        bodies=tuple(IdealizedBody(**body) for body in bodies),
    )
    return cast(ObsSnapshotInst, _FakeObs(view))


def _sim_obs(bodies: list[dict[str, Any]]) -> ObsSim:
    return ObsSim.from_file(
        '/tmp/sel.json',
        sim_params={
            'size_v': 96,
            'size_u': 96,
            'instrument': 'coiss_nac',
            'random_seed': 1,
            'sun': {'illumination_angle': 20.0, 'phase_angle': 30.0},
            'bodies': bodies,
        },
    )


def _body(name: str, center: float) -> dict[str, Any]:
    return {
        'name': name,
        'center_v': center,
        'center_u': center,
        'semi_a_px': 25.0,
        'semi_b_px': 25.0,
        'semi_c_px': 25.0,
        # The soft anti-aliased rims of the two-body fixture overlap by a
        # fraction of a pixel, and overlapping bodies must carry explicit
        # compositing depths.
        'range_km': 500000.0 + center,
    }


def _titan_body(center: float = 48.0, **overrides: Any) -> dict[str, Any]:
    """A simulated Titan carrying every parameter the haze model needs."""
    return {**_body('TITAN', center), 'range_km': 80.0 / 6.0001e-6, **overrides}


def test_sim_ellipsoid_body_builds_the_production_body_model() -> None:
    """An ellipsoid body of a simulated obs is modeled by the production NavModelBody."""
    models = build_models_for_obs(_sim_obs([_body('RHEA', 48.0)]))
    assert [m.name for m in models if isinstance(m, NavModelBody)] == ['body:RHEA']


def test_sim_ellipsoid_body_builds_no_simulated_body_model() -> None:
    """An ellipsoid body is never modeled twice."""
    models = build_models_for_obs(_sim_obs([_body('RHEA', 48.0)]))
    assert not any(isinstance(m, NavModelBodySimulated) for m in models)


def test_sim_mesh_body_builds_the_simulated_body_model() -> None:
    """A mesh body, which oops cannot draw, keeps the simulated body model."""
    mesh = {**_body('RHEA', 48.0), 'shape_model': 'polyhedral_mesh'}
    models = build_models_for_obs(_sim_obs([mesh]))
    assert [m.name for m in models if isinstance(m, NavModelBodySimulated)] == ['body_sim:RHEA']


def test_sim_obs_builds_one_model_per_body() -> None:
    """Each body in the sim scene gets its own model."""
    models = build_models_for_obs(_sim_obs([_body('A', 30.0), _body('B', 66.0)]))
    body_models = [m for m in models if isinstance(m, NavModelBody)]
    assert len(body_models) == 2


def test_sim_titan_builds_the_haze_model() -> None:
    """A configured simulated Titan yields a NavModelTitanSimulated."""
    models = build_models_for_obs(_sim_obs([_titan_body()]))
    assert any(isinstance(m, NavModelTitanSimulated) for m in models)


def test_sim_titan_does_not_build_a_body_model() -> None:
    """The generic simulated body model declines Titan.

    Without the exclusion both models would claim the same body, and the
    shape-based techniques would fit an ellipsoid limb the haze hides.
    """
    models = build_models_for_obs(_sim_obs([_titan_body()]))
    assert not any(isinstance(m, (NavModelBody, NavModelBodySimulated)) for m in models)


def test_sim_non_titan_body_is_unaffected_by_the_exclusion() -> None:
    """Every other body still gets its body model."""
    models = build_models_for_obs(_sim_obs([_body('RHEA', 48.0)]))
    assert any(isinstance(m, NavModelBody) for m in models)


def test_sim_non_titan_body_builds_no_haze_model() -> None:
    """A body that is not Titan is never routed to the haze model."""
    models = build_models_for_obs(_sim_obs([_body('RHEA', 48.0)]))
    assert not any(isinstance(m, NavModelTitanSimulated) for m in models)


def test_sim_mixed_scene_routes_each_body_once() -> None:
    """In a Titan-plus-moon scene each body reaches exactly one model family."""
    models = build_models_for_obs(_sim_obs([_titan_body(30.0), _body('RHEA', 70.0)]))
    body_models = [m for m in models if isinstance(m, NavModelBody)]
    haze_models = [m for m in models if isinstance(m, NavModelTitanSimulated)]
    assert [m.name for m in body_models] == ['body:RHEA']
    assert [m.name for m in haze_models] == ['titan_sim:TITAN']


def test_sim_titan_without_axes_builds_no_model() -> None:
    """A simulated Titan with no stated size yields no model."""
    body = _titan_body()
    del body['semi_b_px']
    obs = _fake_obs([body])
    assert NavModelTitanSimulated.instances_for_obs(obs, config=DEFAULT_CONFIG) == []


def test_sim_titan_with_every_required_param_builds_one_model() -> None:
    """The guard admits a body carrying all of REQUIRED_SIM_PARAMS.

    The companion to the two omission tests: without this, deleting a
    required key from the tuple would silently stop being tested.
    """
    obs = _fake_obs([_titan_body()])
    instances = NavModelTitanSimulated.instances_for_obs(obs, config=DEFAULT_CONFIG)
    assert len(instances) == 1


@pytest.mark.parametrize('key', sorted(REQUIRED_SIM_PARAMS))
def test_required_sim_param_is_load_bearing(key: str) -> None:
    """Omitting any single required parameter suppresses the model."""
    body = _titan_body()
    del body[key]
    obs = _fake_obs([body])
    assert NavModelTitanSimulated.instances_for_obs(obs, config=DEFAULT_CONFIG) == []


def test_registry_lists_each_real_model_before_its_simulated_sibling() -> None:
    """The shipped models register real-then-simulated, family by family.

    ``build_models_for_obs`` builds models in registration order, and the order comes from
    the import blocks in ``spindoctor.nav_model``; re-sorting those imports would change it.
    """
    shipped = [
        cls.__name__ for cls in NavModel._registry if cls.__module__.startswith('spindoctor.')
    ]
    assert shipped == [
        'NavModelStars',
        'NavModelBody',
        'NavModelBodySimulated',
        'NavModelRings',
        'NavModelRingsSimulated',
        'NavModelTitan',
        'NavModelTitanSimulated',
    ]


def test_sim_ellipsoid_body_model_ranges_in_the_scene_unit() -> None:
    """An ellipsoid's model range is the scene's."""
    body = {**_body('RHEA', 48.0), 'range_km': 2.0e6}
    obs = _sim_obs([body])
    model = next(m for m in build_models_for_obs(obs) if isinstance(m, NavModelBody))
    model.create_model()
    assert cast(Any, model)._subject_range_km == 2.0e6


def test_sim_sibling_ranges_are_in_the_scene_unit() -> None:
    """A sibling's range is read from the same source as the subject's, the scene's."""
    near = {**_body('RHEA', 48.0), 'range_km': 1.0e6}
    far = {**_body('DIONE', 48.0), 'range_km': 3.0e6}
    obs = _sim_obs([near, far])
    models = {m.name: m for m in build_models_for_obs(obs) if isinstance(m, NavModelBody)}
    siblings = cast(Any, models['body:RHEA'])._siblings
    assert siblings == [('DIONE', 3.0e6)]


def _occluder_pixels(mesh_range_km: float) -> int:
    """Pixels of a Rhea ellipsoid at 1000 km that a mesh at the given range hides."""
    ellipsoid = {**_body('RHEA', 40.0), 'range_km': 1000.0}
    mesh = {
        **_body('MESH', 56.0),
        'shape_model': 'polyhedral_mesh',
        'range_km': mesh_range_km,
    }
    models = build_models_for_obs(_sim_obs([ellipsoid, mesh]))
    (model,) = [m for m in models if isinstance(m, NavModelBody)]
    model.create_model()
    occluder = model._occluder_mask
    assert occluder is not None
    return int(occluder.sum())


def test_a_nearer_mesh_hides_part_of_an_ellipsoid() -> None:
    """A mesh at 500 km in front of an ellipsoid at 1000 km removes its pixels."""
    assert _occluder_pixels(500.0) > 0


def test_a_farther_mesh_hides_nothing_of_an_ellipsoid() -> None:
    """A mesh at 2000 km behind an ellipsoid at 1000 km removes none of its pixels."""
    assert _occluder_pixels(2000.0) == 0


def test_two_observations_with_one_filename_keep_their_own_geometry() -> None:
    """A later observation of the same file and body name leaves the first one's geometry."""
    first = _sim_obs([_body('RHEA', 30.0)])
    before = first.inventory(['RHEA'], return_type='full')['RHEA']['range']
    _sim_obs([{**_body('RHEA', 66.0), 'range_km': 9.0e5}])
    after = first.inventory(['RHEA'], return_type='full')['RHEA']['range']
    assert float(after) == float(before)


def _config_with_radii(nav_config_with: Any, name: str, radii_km: list[float]) -> Any:
    """A configuration whose body-shape table gives ``name`` the radii."""
    return nav_config_with({'sky': {'bodies': {'shape': {name: {'radii_km': radii_km}}}}})


def test_a_sim_mesh_body_takes_its_scale_from_the_supplied_config(nav_config_with: Any) -> None:
    """The mesh body's km per pixel reads the supplied configuration's radii."""
    config = _config_with_radii(nav_config_with, 'RHEA', [30.0, 30.0, 30.0])
    mesh = {**_body('RHEA', 48.0), 'shape_model': 'polyhedral_mesh', 'semi_a_px': 30.0}
    mesh.update(semi_b_px=30.0, semi_c_px=30.0)
    del mesh['range_km']
    models = NavModelBodySimulated.instances_for_obs(_sim_obs([mesh]), config=config)
    assert cast(NavModelBodySimulated, models[0])._km_per_pixel == pytest.approx(1.0)


def test_a_sim_titan_takes_its_scale_from_the_supplied_config(nav_config_with: Any) -> None:
    """The haze model's km per pixel reads the supplied configuration's radii."""
    config = _config_with_radii(nav_config_with, 'TITAN', [100.0, 100.0, 100.0])
    titan = {**_titan_body(), 'semi_a_px': 50.0, 'semi_b_px': 50.0, 'semi_c_px': 50.0}
    del titan['range_km']
    models = NavModelTitanSimulated.instances_for_obs(_sim_obs([titan]), config=config)
    assert cast(NavModelTitanSimulated, models[0])._km_per_pixel == pytest.approx(2.0)
