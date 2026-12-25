"""Model selection for simulated observations.

A simulated obs must build the sim-params-driven NavModels (not the SPICE-backed
ones).  Titan is the one body routed away from the generic body model on both
sides: its haze hides the surface an ellipsoid prediction assumes, so it belongs
to the haze model alone and the two must never both claim it.
"""

import math
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from spindoctor.config import DEFAULT_CONFIG
from spindoctor.nav_model import NavModel, build_models_for_obs
from spindoctor.nav_model.nav_model_body import NavModelBody
from spindoctor.nav_model.nav_model_rings import NavModelRings
from spindoctor.nav_model.nav_model_titan import NavModelTitan
from spindoctor.nav_model.simulated.body import NavModelBodySimulated
from spindoctor.nav_model.titan_geometry import STAR_MASK_SIM_MIN_VMAG
from spindoctor.obs.obs_inst_sim import ObsSim
from spindoctor.sim.instruments.resolvers import resolve_frame_rad_per_px
from spindoctor.sim.scene.io import load_sim_scene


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
    """A simulated Titan yields the production NavModelTitan."""
    models = build_models_for_obs(_sim_obs([_titan_body()]))
    assert [m.name for m in models if isinstance(m, NavModelTitan)] == ['titan:TITAN']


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
    assert not any(isinstance(m, NavModelTitan) for m in models)


def test_sim_mixed_scene_routes_each_body_once() -> None:
    """In a Titan-plus-moon scene each body reaches exactly one model family."""
    models = build_models_for_obs(_sim_obs([_titan_body(30.0), _body('RHEA', 70.0)]))
    body_models = [m for m in models if isinstance(m, NavModelBody)]
    haze_models = [m for m in models if isinstance(m, NavModelTitan)]
    assert [m.name for m in body_models] == ['body:RHEA']
    assert [m.name for m in haze_models] == ['titan:TITAN']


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
        'NavModelTitan',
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


def test_a_sim_titan_without_a_range_takes_its_scale_from_the_body_shape_table() -> None:
    """A Titan that leaves out its range sits where the table's mean radius spans its pixels."""
    titan = {**_titan_body(), 'semi_a_px': 50.0, 'semi_b_px': 50.0, 'semi_c_px': 50.0}
    del titan['range_km']
    obs = _sim_obs([titan])
    (model,) = [m for m in build_models_for_obs(obs) if isinstance(m, NavModelTitan)]
    radii = DEFAULT_CONFIG.sky.bodies.shape['TITAN'].radii_km
    assert radii is not None
    assert model.geometry_inputs.km_per_px == pytest.approx(sum(radii) / 3.0 / 50.0, rel=1e-3)


def test_a_sim_titan_without_a_range_takes_its_scale_from_the_supplied_config(
    nav_config_with: Any,
) -> None:
    """The haze model's scale and the oops range of an omitted-range Titan read the config."""
    config = _config_with_radii(nav_config_with, 'TITAN', [100.0, 100.0, 100.0])
    titan = {**_titan_body(), 'semi_a_px': 60.0, 'semi_b_px': 60.0, 'semi_c_px': 60.0}
    del titan['range_km']
    obs = ObsSim.from_file(
        '/tmp/sel.json',
        config=config,
        sim_params={
            'size_v': 96,
            'size_u': 96,
            'instrument': 'coiss_nac',
            'random_seed': 1,
            'sun': {'illumination_angle': 20.0, 'phase_angle': 30.0},
            'bodies': [titan],
        },
    )
    (model,) = [m for m in build_models_for_obs(obs) if isinstance(m, NavModelTitan)]
    assert model.geometry_inputs.km_per_px == pytest.approx(100.0 / 60.0, rel=1.0e-3)


_SCENES = Path(__file__).parents[2] / 'integration' / 'sim_scenes'


def _shadow_scene() -> dict[str, Any]:
    """The scene of the planet's shadow across the rings, as a mapping."""
    return load_sim_scene(_SCENES / 'mixed_content' / 'saturn_ring_shadow_wac.yaml')


def _shadow_km(pixels: float) -> float:
    """The length in km of ``pixels`` ring-plane pixels in the planet-shadow scene."""
    scene = _shadow_scene()
    rad_per_px = resolve_frame_rad_per_px(scene['instrument'], int(scene['detector']['binning']))
    return pixels * float(scene['ring_system']['range_km']) * rad_per_px


def _ring_model_names(scene: dict[str, Any]) -> list[str]:
    """The names of the ring models that a scene builds."""
    models = build_models_for_obs(ObsSim.from_file('sim://rings', sim_params=scene))
    return [m.name for m in models if m.name.startswith('rings')]


def test_a_ring_system_with_a_planet_and_a_range_builds_the_production_ring_model() -> None:
    """A ring plane in oops is navigated by the production model, one model for the planet."""
    assert _ring_model_names(_shadow_scene()) == ['rings:SATURN']


def _emitted_edge_pixels(model: Any) -> Any:
    """The union of the ring-edge masks of a production ring model that has run."""
    union = None
    for _feature, _image, _mask, _radius, edges in cast(Any, model)._render_results:
        for mask, _label, _edge in edges:
            union = mask if union is None else union | mask
    return union


def test_the_production_ring_model_emits_no_edge_behind_the_planet() -> None:
    """No ring edge that the planet hides is emitted, and the band masks leave the shadow.

    The simulated model emits the edges behind the planet: the check holds only because
    the production model runs its occlusion and shadow masks on the scene.
    """
    obs = ObsSim.from_file('sim://hidden', sim_params=_shadow_scene())
    (model,) = [m for m in build_models_for_obs(obs) if m.name == 'rings:SATURN']
    model.create_model()
    backplane = obs.ext_bp
    ring_key = obs.oops_ring_key('SATURN')
    assert ring_key is not None
    behind = backplane.where_in_front(obs.oops_key('saturn'), ring_key)
    hidden = np.asarray(behind.mvals.filled(False), dtype=bool)
    shadow = np.asarray(
        backplane.where_inside_shadow(
            obs.oops_ring_event_key('SATURN'), obs.oops_surface_key('saturn')
        ).mvals.filled(False),
        dtype=bool,
    )
    edges = _emitted_edge_pixels(model)
    assert edges is not None
    assert edges.any()
    assert not (edges & hidden).any()
    assert shadow.any()
    for _feature, _image, band_mask, _radius, _edges in cast(Any, model)._render_results:
        assert not (band_mask & shadow).any()


def _titan_haze_obs() -> ObsSim:
    """The committed Titan haze scene, as an observation."""
    return ObsSim.from_file(
        'sim://titan', sim_params=load_sim_scene(_SCENES / 'atmosphere' / 'titan_haze.yaml')
    )


def test_the_production_haze_model_reads_the_scene_titan_from_oops() -> None:
    """The haze geometry of titan_haze is the scene's: its center, radius, and scale."""
    obs = _titan_haze_obs()
    (model,) = [m for m in build_models_for_obs(obs) if isinstance(m, NavModelTitan)]
    geometry = model.geometry_inputs
    body = (obs.nav_params.bodies or ())[0]
    km_per_pixel = obs.nav_params.body_km_per_pixel(0)
    assert geometry.km_per_px == pytest.approx(km_per_pixel, rel=1.0e-9)
    assert body.semi_a_px is not None
    assert body.semi_b_px is not None
    assert geometry.r_solid_px == pytest.approx(0.5 * (body.semi_a_px + body.semi_b_px), rel=1.0e-9)


def test_the_production_haze_model_reads_the_scene_titan_center_from_oops() -> None:
    """The haze center is the scene center, as a pixel center on the extended frame."""
    scene = load_sim_scene(_SCENES / 'atmosphere' / 'titan_haze.yaml')
    scene['bodies'][0].update(center_v=150.0, center_u=200.0)
    obs = ObsSim.from_file('sim://titan_off_center', sim_params=scene)
    (model,) = [m for m in build_models_for_obs(obs) if isinstance(m, NavModelTitan)]
    center_vu = model.geometry_inputs.predicted_center_vu
    assert center_vu[0] == pytest.approx(150.0 - 0.5 + obs.extfov_margin_v, abs=1.0e-6)
    assert center_vu[1] == pytest.approx(200.0 - 0.5 + obs.extfov_margin_u, abs=1.0e-6)


def test_a_simulated_titan_radius_is_the_mean_of_its_image_plane_semi_axes() -> None:
    """A Titan whose semi-axes differ has the radius the haze model's circular fit uses."""
    titan = {**_titan_body(), 'semi_a_px': 30.0, 'semi_b_px': 20.0, 'semi_c_px': 20.0}
    obs = _sim_obs([titan])
    km_per_pixel = obs.nav_params.body_km_per_pixel(0)
    assert obs.oops_radius_km('TITAN') == pytest.approx(25.0 * km_per_pixel, rel=1.0e-9)


def test_a_simulated_titan_masks_the_stars_of_its_scene_and_opens_no_real_catalog(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The bright-star mask of a simulated frame queries the scene's catalog alone.

    The query has an unbounded bright end.
    """
    asked: list[str] = []
    bright_bounds: list[float] = []
    position_only: list[bool] = []

    def _stars(
        obs: Any, config: Any, *, catalog_name: str, mag_min: float, **kwargs: Any
    ) -> list[Any]:
        asked.append(catalog_name)
        bright_bounds.append(mag_min)
        position_only.append(bool(kwargs.get('position_only')))
        return []

    scene = load_sim_scene(_SCENES / 'atmosphere' / 'titan_haze.yaml')
    scene['stars'] = [{'v': 20.0, 'u': 20.0, 'vmag': 1.0}]
    obs = ObsSim.from_file('sim://titan_stars', sim_params=scene)
    monkeypatch.setattr('spindoctor.nav_model.titan_geometry.stars_in_extfov', _stars)
    (model,) = [m for m in build_models_for_obs(obs) if isinstance(m, NavModelTitan)]
    model.create_model()
    assert asked == ['sim']
    assert bright_bounds == [STAR_MASK_SIM_MIN_VMAG]
    assert bright_bounds[0] < -11.0
    assert position_only == [True]


def _titan_geometry_with(sibling: dict[str, Any]) -> Any:
    """The haze geometry of a simulated Titan with one other body in the scene."""
    obs = _sim_obs([_titan_body(), sibling])
    (model,) = [m for m in build_models_for_obs(obs) if isinstance(m, NavModelTitan)]
    return model.geometry_inputs


def test_a_simulated_titan_narrower_than_a_pixel_has_degenerate_geometry() -> None:
    """A sliver of an ellipsoid between pixel columns is degenerate, not an error."""
    obs = _sim_obs([_titan_body(semi_a_px=10.0, semi_b_px=0.3, semi_c_px=0.3)])
    (model,) = [m for m in build_models_for_obs(obs) if isinstance(m, NavModelTitan)]
    assert model.geometry_inputs.axis_degenerate


def test_a_withheld_body_leaves_the_configured_scale_of_the_next_body(
    nav_config_with: Any,
) -> None:
    """A body after a withheld one keeps the km per pixel its configured radii give."""
    config = _config_with_radii(nav_config_with, 'RHEA', [100.0, 100.0, 100.0])
    rhea = _body('RHEA', 48.0)
    del rhea['range_km']
    withheld = {**_body('DIONE', 10.0), 'navigable': False}
    withheld.update(semi_a_px=5.0, semi_b_px=5.0, semi_c_px=5.0)
    withheld.pop('range_km')
    scales = []
    for bodies in ([rhea], [withheld, rhea]):
        obs = ObsSim.from_file(
            '/tmp/sel.json',
            config=config,
            sim_params={
                'size_v': 96,
                'size_u': 96,
                'instrument': 'coiss_nac',
                'random_seed': 1,
                'sun': {'illumination_angle': 20.0, 'phase_angle': 30.0},
                'bodies': bodies,
            },
        )
        scales.append(obs.nav_params.body_km_per_pixel(0, config))
    assert scales[1] == pytest.approx(scales[0], rel=1.0e-3)
    assert scales[1] == pytest.approx(4.0, rel=1.0e-3)


def test_a_simulated_titan_thinner_than_the_sampling_stride_has_degenerate_geometry(
    nav_config_with: Any,
) -> None:
    """A thin body that a strided symmetry grid misses is degenerate, not an error."""
    config = nav_config_with({'sky': {'titan': {'navigation': {'backplane_max_samples': 100}}}})
    titan = _titan_body(semi_a_px=25.0, semi_b_px=1.1, semi_c_px=1.1)
    obs = ObsSim.from_file(
        '/tmp/sel.json',
        config=config,
        sim_params={
            'size_v': 96,
            'size_u': 96,
            'instrument': 'coiss_nac',
            'random_seed': 1,
            'sun': {'illumination_angle': 20.0, 'phase_angle': 30.0},
            'bodies': [titan],
        },
    )
    (model,) = [m for m in build_models_for_obs(obs) if isinstance(m, NavModelTitan)]
    assert model.geometry_inputs.axis_degenerate


def test_a_simulated_titan_seen_pole_on_is_degenerate_by_its_projected_axes() -> None:
    """A thin ellipsoid whose short axis lies along the line of sight is not degenerate."""
    titan = _titan_body(semi_a_px=0.2, semi_b_px=25.0, semi_c_px=25.0, sub_observer_lat_deg=90.0)
    obs = _sim_obs([titan])
    assert obs.oops_radius_km('TITAN') > 1.0 * obs.nav_params.body_km_per_pixel(0)


def test_a_simulated_titans_apparent_axes_follow_its_own_sightline() -> None:
    """A long axis along an off-axis body's line of sight does not widen its image radius."""
    kwargs: dict[str, Any] = {
        'size_v': 512,
        'size_u': 512,
        'instrument': 'coiss_wac',
        'random_seed': 1,
        'sun': {'illumination_angle': 20.0, 'phase_angle': 30.0},
    }
    body = {
        'name': 'TITAN',
        'center_v': 450.0,
        'center_u': 256.0,
        'semi_a_px': 0.15,
        'semi_b_px': 25.0,
        'semi_c_px': 100.0,
        'range_km': 5.6e6,
    }
    rad_per_px = ObsSim.from_file(
        '/tmp/sel.json', sim_params={**kwargs, 'bodies': [body]}
    ).nav_params.rad_per_px()
    tilted = {**body, 'sub_observer_lat_deg': math.degrees(math.atan(194.0 * rad_per_px))}
    obs = ObsSim.from_file('/tmp/sel.json', sim_params={**kwargs, 'bodies': [tilted]})
    km_per_pixel = obs.nav_params.body_km_per_pixel(0)
    assert obs.oops_radius_km('TITAN') == pytest.approx(0.15 * km_per_pixel, rel=1.0e-6)


def test_a_simulated_titan_with_a_thin_axis_toward_the_observer_is_degenerate() -> None:
    """The semi-axis c projects into the image at a 90 degree sub-observer latitude."""
    titan = _titan_body(semi_a_px=25.0, semi_b_px=25.0, semi_c_px=0.2, sub_observer_lat_deg=90.0)
    obs = _sim_obs([titan])
    (model,) = [m for m in build_models_for_obs(obs) if isinstance(m, NavModelTitan)]
    assert model.geometry_inputs.axis_degenerate


def test_a_nearer_ellipsoid_sibling_hides_part_of_a_simulated_titan() -> None:
    """A sibling in front of Titan is looked up by its scene key and hides part of the haze."""
    sibling = {**_body('RHEA', 48.0), 'range_km': 5.0e6}
    assert _titan_geometry_with(sibling).occluded_fraction > 0.0


def test_a_farther_ellipsoid_sibling_hides_none_of_a_simulated_titan() -> None:
    """A sibling behind Titan hides none of the haze."""
    sibling = {**_body('RHEA', 48.0), 'range_km': 5.0e7}
    assert _titan_geometry_with(sibling).occluded_fraction == 0.0


def _titan_behind_features(features: list[dict[str, Any]], *, titan_u: float) -> Any:
    """The haze geometry of a Titan beyond a scene whose rings are the given features."""
    scene = _shadow_scene()
    scene['ring_system']['features'] = features
    scene['bodies'].append(
        {
            'name': 'TITAN',
            'center_v': 270.0,
            'center_u': titan_u,
            'semi_a_px': 30.0,
            'semi_b_px': 30.0,
            'semi_c_px': 30.0,
            'range_km': 8.0e6,
        }
    )
    obs = ObsSim.from_file('sim://titan_ring', sim_params=scene)
    (model,) = [m for m in build_models_for_obs(obs) if isinstance(m, NavModelTitan)]
    return model.geometry_inputs


def _titan_behind_one_ringlet(*, titan_u: float, navigable: bool = True) -> Any:
    """The haze geometry of a Titan beyond a scene whose rings are one ringlet of 180-220 px."""
    ringlet = {
        'name': 'R',
        'kind': 'ringlet',
        'tau': 0.5,
        'width_km': _shadow_km(40.0),
        'navigable': navigable,
        'orbit': {'a_km': _shadow_km(200.0), 'ae_km': 0.0, 'long_peri_deg': 0.0},
    }
    return _titan_behind_features([ringlet], titan_u=titan_u)


def _titan_behind_one_edge(*, titan_u: float, side: str) -> Any:
    """The haze geometry of a Titan beyond a scene whose rings are one edge at 200 px."""
    edge = {
        'name': 'E',
        'kind': 'edge',
        'side': side,
        'tau': 0.5,
        'navigable': True,
        'orbit': {'a_km': _shadow_km(200.0), 'ae_km': 0.0, 'long_peri_deg': 0.0},
    }
    return _titan_behind_features([edge], titan_u=titan_u)


def test_a_ring_beyond_an_off_axis_titans_scene_range_does_not_hide_it() -> None:
    """A face-on ring is compared with Titan at the range of its scene, not its oops range.

    The oops range of an off-axis body is longer than its scene range.  Here the ring
    material over Titan lies between the two, so only the scene range puts it behind Titan.
    """
    scene = _shadow_scene()
    scene['ring_system']['geometry']['opening_deg_obs'] = 89.999
    scene['ring_system']['features'] = [
        {
            'name': 'R',
            'kind': 'ringlet',
            'tau': 0.5,
            'width_km': _shadow_km(40.0),
            'navigable': True,
            'orbit': {
                'a_km': _shadow_km(200.0),
                'ae_km': 0.0,
                'long_peri_deg': 0.0,
                'rate_peri_deg_per_day': 0.0,
            },
        }
    ]
    scene['bodies'][0]['sub_observer_lat_deg'] = 89.999
    scene['bodies'].append(
        {
            'name': 'TITAN',
            'center_v': 270.0,
            'center_u': 450.0,
            'semi_a_px': 30.0,
            'semi_b_px': 30.0,
            'semi_c_px': 30.0,
            'range_km': 5601400.0,
        }
    )
    obs = ObsSim.from_file('sim://titan_ring_depth', sim_params=scene)
    (model,) = [m for m in build_models_for_obs(obs) if isinstance(m, NavModelTitan)]
    assert model.geometry_inputs.occluded_fraction == 0.0


def test_a_scene_gap_does_not_hide_a_simulated_titan() -> None:
    """A gap subtracts optical depth, so a Titan seen through it is not occluded."""
    gap = {
        'name': 'G',
        'kind': 'gap',
        'tau': 0.5,
        'width_km': _shadow_km(40.0),
        'navigable': True,
        'orbit': {'a_km': _shadow_km(200.0), 'ae_km': 0.0, 'long_peri_deg': 0.0},
    }
    assert _titan_behind_features([gap], titan_u=450.0).occluded_fraction == 0.0


def test_a_scene_ringlet_of_zero_optical_depth_does_not_hide_a_simulated_titan() -> None:
    """A ringlet without optical depth places no material over Titan."""
    ringlet = {
        'name': 'Z',
        'kind': 'ringlet',
        'tau': 0.0,
        'width_km': _shadow_km(40.0),
        'navigable': True,
        'orbit': {'a_km': _shadow_km(200.0), 'ae_km': 0.0, 'long_peri_deg': 0.0},
    }
    assert _titan_behind_features([ringlet], titan_u=450.0).occluded_fraction == 0.0


def test_a_scene_ringlet_in_front_of_a_simulated_titan_hides_its_haze() -> None:
    """A Titan seen through the scene's navigable ringlet is occluded."""
    assert _titan_behind_one_ringlet(titan_u=450.0).occluded_fraction > 0.5


def test_a_simulated_titan_outside_the_scenes_rings_is_not_occluded() -> None:
    """The real Saturn annulus does not reach a Titan that the scene's rings do not cover."""
    assert _titan_behind_one_ringlet(titan_u=395.0).occluded_fraction == 0.0


def test_a_simulated_titan_is_not_occluded_when_the_scene_has_no_navigable_ring() -> None:
    """A scene whose rings are all left out of the navigator's view leaves Titan whole."""
    assert _titan_behind_one_ringlet(titan_u=450.0, navigable=False).occluded_fraction == 0.0


def test_an_eccentric_edge_that_enters_the_frame_is_modeled() -> None:
    """An eccentric edge whose conic enters the frame is drawn.

    The ring system is centered 98 px left of a 96 px frame.  The edge is 100 px out with a
    20 px eccentricity and its pericenter turned away from the frame.  The semimajor axis
    lies in the frame's radial range, as the model's radius filter requires.
    """
    scene = _shadow_scene()
    rad_per_px = resolve_frame_rad_per_px(scene['instrument'], int(scene['detector']['binning']))
    range_km = 1000.0 / rad_per_px
    scene.update(size_v=96, size_u=96)
    scene.pop('offset_v')
    scene.pop('offset_u')
    scene['ring_system']['range_km'] = range_km
    scene['ring_system']['geometry'].update(center_v=48.0, center_u=-98.0, opening_deg_obs=90.0)
    scene['ring_system']['features'] = [
        {
            'name': 'E',
            'kind': 'edge',
            'side': 'out',
            'tau': 1.0,
            'navigable': True,
            'orbit': {
                'a_km': 100.0 * 1000.0,
                'ae_km': 20.0 * 1000.0,
                'long_peri_deg': 120.0,
                'rate_peri_deg_per_day': 0.0,
            },
        }
    ]
    scene['bodies'][0].update(
        center_v=48.0,
        center_u=-98.0,
        semi_a_px=20.0,
        semi_b_px=20.0,
        semi_c_px=20.0,
        sub_observer_lat_deg=90.0,
        range_km=range_km,
    )
    obs = ObsSim.from_file('sim://pericenter', sim_params=scene, extfov_margin_vu=(0, 0))
    (model,) = [m for m in build_models_for_obs(obs) if isinstance(m, NavModelRings)]
    model.create_model()
    assert len(model._render_results) == 1


def test_an_inward_edge_sheet_hides_a_simulated_titan_inside_the_edge() -> None:
    """A Titan inside an edge whose sheet fills inward is seen through the sheet."""
    assert _titan_behind_one_edge(titan_u=410.0, side='in').occluded_fraction > 0.5


def test_an_inward_edge_sheet_leaves_a_simulated_titan_outside_the_edge_whole() -> None:
    """A Titan outside an edge whose sheet fills inward is not seen through the sheet."""
    assert _titan_behind_one_edge(titan_u=490.0, side='in').occluded_fraction == 0.0


def test_an_outward_edge_sheet_hides_a_simulated_titan_outside_the_edge() -> None:
    """A Titan outside an edge whose sheet fills outward is seen through the sheet."""
    assert _titan_behind_one_edge(titan_u=490.0, side='out').occluded_fraction > 0.5


def test_a_nearer_mesh_hides_part_of_a_simulated_titan() -> None:
    """A mesh in front of Titan counts toward the hidden share of its haze."""
    mesh = {**_body('MESH', 48.0), 'shape_model': 'polyhedral_mesh', 'range_km': 5.0e6}
    assert _titan_geometry_with(mesh).occluded_fraction > 0.0


def test_a_nearer_mesh_enters_the_contaminant_mask_of_a_simulated_titan() -> None:
    """The pixels of a mesh in front of Titan are masked from the symmetry fit."""
    mesh = {**_body('MESH', 48.0), 'shape_model': 'polyhedral_mesh', 'range_km': 5.0e6}
    mask = _titan_geometry_with(mesh).contaminant_mask
    assert mask is not None
    assert mask.any()


def test_a_farther_mesh_hides_none_of_a_simulated_titan() -> None:
    """A mesh behind Titan hides none of the haze."""
    mesh = {**_body('MESH', 48.0), 'shape_model': 'polyhedral_mesh', 'range_km': 5.0e7}
    assert _titan_geometry_with(mesh).occluded_fraction == 0.0


def test_a_mesh_behind_a_simulated_titan_is_masked_without_hiding_it() -> None:
    """A mesh behind Titan joins the contaminant mask and hides none of the haze."""
    mesh = {**_body('MESH', 70.0), 'shape_model': 'polyhedral_mesh', 'range_km': 5.0e7}
    geometry = _titan_geometry_with(mesh)
    assert geometry.contaminant_mask is not None
    assert geometry.occluded_fraction == 0.0


def test_a_simulated_titan_seen_pole_on_has_the_projected_mean_radius() -> None:
    """A pole-on Titan's circular radius is its projected disc's, not its listed axes'."""
    titan = _titan_body(semi_a_px=3.0, semi_b_px=30.0, semi_c_px=30.0, sub_observer_lat_deg=90.0)
    obs = _sim_obs([titan])
    km_per_pixel = obs.nav_params.body_km_per_pixel(0)
    assert obs.oops_radius_km('TITAN') == pytest.approx(30.0 * km_per_pixel, rel=1.0e-9)
