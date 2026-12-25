"""Shared fixtures for the simulated body model tests."""

from types import SimpleNamespace
from typing import Any

import numpy as np
from tests.shims import bare_nav_context

from spindoctor.config import Config
from spindoctor.nav_model.nav_model_body import NavModelBody, _PolylineSampler
from spindoctor.nav_model.simulated.body import NavModelBodySimulated
from spindoctor.obs.obs_inst_sim import ObsSim
from spindoctor.sim.instruments.resolvers import resolve_frame_rad_per_px
from spindoctor.sim.scene.idealized import IdealizedBody

__all__ = [
    'LIMB_SIZE',
    'NAC_RAD_PER_PX',
    'SIZE',
    'body_feature_types',
    'body_km',
    'body_scale',
    'large_body',
    'limb_feature',
    'limb_obs',
    'small_obs',
    'spice_model_feature_types',
]

SIZE = 96

#: The angle one pixel of a Cassini NAC frame spans, in radians.
NAC_RAD_PER_PX = resolve_frame_rad_per_px('coiss_nac', 1)


def body_km(radius_px: float, range_km: float) -> float:
    """The radius in km that spans ``radius_px`` on a Cassini NAC frame at a range.

    Parameters:
        radius_px: The radius on the frame, in pixels.
        range_km: The body's range, in km.

    Returns:
        The radius times the km that one pixel spans at the range.
    """
    return radius_px * range_km * NAC_RAD_PER_PX


def small_obs(*, illumination_angle: float = 30.0, phase_angle: float = 45.0) -> ObsSim:
    """A coiss_nac sim obs sized for the body scenes below.

    Parameters:
        illumination_angle: The scene Sun's image-plane direction, in degrees.
        phase_angle: The scene Sun's phase angle, in degrees.

    Returns:
        The observation, whose scene's Sun lights every body in it.
    """
    return ObsSim.from_file(
        '/tmp/body_sim.json',
        sim_params={
            'size_v': SIZE,
            'size_u': SIZE,
            'instrument': 'coiss_nac',
            'random_seed': 1,
            'sun': {'illumination_angle': illumination_angle, 'phase_angle': phase_angle},
        },
    )


LIMB_SIZE = 220


def limb_obs(*, illumination_angle: float = 25.0, phase_angle: float = 30.0) -> ObsSim:
    """A coiss_nac sim obs sized for a well-resolved limb body.

    Parameters:
        illumination_angle: The scene Sun's image-plane direction, in degrees.
        phase_angle: The scene Sun's phase angle, in degrees.

    Returns:
        The observation, whose scene's Sun lights every body in it.
    """
    return ObsSim.from_file(
        '/tmp/limb_sim.json',
        sim_params={
            'size_v': LIMB_SIZE,
            'size_u': LIMB_SIZE,
            'instrument': 'coiss_nac',
            'random_seed': 1,
            'sun': {'illumination_angle': illumination_angle, 'phase_angle': phase_angle},
        },
    )


def body_feature_types(obs: ObsSim, body_params: IdealizedBody) -> list[str]:
    """Build the model and return the feature-type names it emits."""
    model = NavModelBodySimulated(
        'body',
        obs,
        body_params.name_at(0),
        body_params,
        sun=obs.nav_params.sun,
        km_per_pixel=body_scale(body_params),
        rad_per_px=NAC_RAD_PER_PX,
    )
    model.create_model()
    features = model.to_features(bare_nav_context(obs))
    return [f.feature_type.name for f in features]


def body_scale(body: IdealizedBody) -> float:
    """The km that one pixel of a Cassini NAC frame spans at the body's range."""
    return body.required_range_km() * NAC_RAD_PER_PX


def large_body(**overrides: Any) -> IdealizedBody:
    """A well-resolved sphere (diameter 130 px); the observation's Sun lights it.

    Parameters:
        **overrides: Body keys that replace the sphere's.  ``radius_px`` sets the apparent
            radius, and ``km_per_pixel`` sets the range through the scale that it gives a pixel.
            Without a range or a scale, a pixel spans 1 km.
    """
    if 'km_per_pixel' in overrides:
        overrides['range_km'] = overrides.pop('km_per_pixel') / NAC_RAD_PER_PX
    range_km = overrides.get('range_km', 1.0 / NAC_RAD_PER_PX)
    radius_km = body_km(overrides.pop('radius_px', 65.0), range_km)
    params: dict[str, Any] = {
        'name': 'RHEA',
        'center_v': LIMB_SIZE / 2.0,
        'center_u': LIMB_SIZE / 2.0,
        'range_km': range_km,
        'semi_a_km': radius_km,
        'semi_b_km': radius_km,
        'semi_c_km': radius_km,
        'shape_model': 'polyhedral_mesh',
        'mesh_lumpiness': 0.0,
    }
    params.update(overrides)
    return IdealizedBody(**params)


def limb_feature(
    obs: ObsSim,
    body_params: IdealizedBody,
    *,
    sibling_bodies: list[IdealizedBody] | None = None,
) -> Any:
    """Build the model and return its emitted LIMB_ARC feature, or None."""
    model = NavModelBodySimulated(
        'body',
        obs,
        body_params.name_at(0),
        body_params,
        sibling_bodies=sibling_bodies,
        sun=obs.nav_params.sun,
        rad_per_px=obs.nav_params.rad_per_px(),
        km_per_pixel=body_scale(body_params),
    )
    model.create_model()
    for feature in model.to_features(bare_nav_context(obs)):
        if feature.feature_type.name == 'LIMB_ARC':
            return feature
    return None


class _FakePsf:
    """PSF stand-in exposing the per-axis sigma read by the SPICE-backed limb builder."""

    sigma_x: float = 1.0
    sigma_y: float = 1.0


class _FakeObs:
    """Observation stand-in for the SPICE-backed body model's feature emitters."""

    extfov_margin_v: int = 0
    extfov_margin_u: int = 0

    def star_psf(self) -> _FakePsf:
        """Return a fixed isotropic PSF."""
        return _FakePsf()


def spice_model_feature_types(
    body_name: str,
    *,
    km_per_pixel: float,
    limb_vertices: int,
    predicted_diameter_px: float,
    visible_lit_fraction: float,
) -> list[str]:
    """The feature-type names ``NavModelBody.to_features`` emits for a hand-set body.

    The body's lit pixel count and phase factor are both 0, so the blob and the
    terminator stay closed, and the limb rule and the disc rule decide the rest.  The
    disc follows the limb when ``visible_lit_fraction`` reaches the SPICE-backed model's
    floor.  The
    navigation context is read only by the blob builder, which stays closed here, so a
    bare namespace stands in for it.

    Parameters:
        body_name: The body-shape table key of the body.
        km_per_pixel: The scale at the limb, in km per pixel.
        limb_vertices: The number of lit limb vertices.
        predicted_diameter_px: The predicted silhouette diameter in pixels.
        visible_lit_fraction: The lit, in-sensor fraction of the predicted disc.

    Returns:
        The names of the emitted feature types.
    """
    obs: Any = _FakeObs()
    model = NavModelBody(f'body:{body_name}', obs, body_name, config=Config())
    body_mask = np.zeros((20, 20), dtype=bool)
    body_mask[4:16, 4:16] = True
    model._body_mask = body_mask
    model._model_img = body_mask.astype(np.float64)
    model._coverage = body_mask.astype(np.float64)
    model._lit_pixel_count = 0
    model._limb_sampler = _PolylineSampler(
        vertices_vu=np.zeros((limb_vertices, 2), dtype=np.float64),
        normals_vu=np.tile(np.array([1.0, 0.0]), (limb_vertices, 1)),
        incidence_rad=np.zeros(limb_vertices, dtype=np.float64),
        km_per_pixel=np.full(limb_vertices, km_per_pixel, dtype=np.float64),
        total_vertices=limb_vertices,
    )
    model._km_per_pixel_at_limb = km_per_pixel
    model._predicted_diameter_px = predicted_diameter_px
    model._predicted_center_vu = (10.0, 10.0)
    model._bbox_extfov_vu = (4, 4, 16, 16)
    model._subject_range_km = 1000.0
    model._visible_lit_fraction = visible_lit_fraction
    model._overflow_fraction = 0.0
    model._phase_angle_factor = 0.0
    model._metadata['phase_angle_deg'] = 0.0
    context: Any = SimpleNamespace()
    return [f.feature_type.name for f in model.to_features(context)]
