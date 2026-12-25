"""Instrumented harness for measuring the body-limb navigation bias.

The limb navigator (``BodyLimbNav``) recovers a translational offset by
fitting a body's predicted silhouette polyline to the image edge distance
transform.  A systematic sub-pixel error in that fit does not average out
across frames, so it sets the accuracy floor for every limb-navigated
image.  This module measures that error under controlled conditions.

The ground truth is the simulator's planted offset.  A sim scene renders a body at
``center + planted_offset``; the production body model (``NavModelBody``) predicts
the unshifted geometry from the body's published values through oops, so the
navigator should recover ``planted_offset``.  The simulator sets the spacecraft
position, the body ephemeris, and the pointing by construction, so a residual
limb-fit error on a sim scene carries no spacecraft-position and no
body-ephemeris component.  The prediction shares no outline code with the
renderer, so an error in the renderer's limb placement shows up here.
:func:`measure_sim_limb_bias` returns the signed per-axis error against
that planted truth, and :func:`compare_model_to_render` compares the predicted
silhouette with the rendered one directly.

A second function, :func:`renderer_centroid_offset`, measures the simulator's
own body renderer against the center it was asked for, which anchors the
renderer side on its own and needs no agreement from the model side.  It
calls the renderer directly and never touches the navigation code path.

Offset convention (matches the rest of the pipeline): a predicted position
``(v, u)`` means the actual position is ``(v + dv, u + du)``, so the signed
limb-fit error is ``recovered_offset - planted_offset``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from spindoctor.nav_model import NavModel, NavModelBody, NavModelBodySimulated, build_models_for_obs
from spindoctor.nav_orchestrator import NavOrchestrator
from spindoctor.obs.obs_inst_sim import ObsSim
from spindoctor.sim.instruments.resolvers import resolve_frame_rad_per_px
from spindoctor.sim.render.bodies.ellipsoid import EllipsoidBodySpec, create_ellipsoid_body
from spindoctor.sim.render.stages import RenderGrid
from spindoctor.sim.scene.truth_body import DEFAULT_PHOTOMETRIC_LAW

__all__ = [
    'LimbBiasSample',
    'RendererCentroidCheck',
    'SilhouetteComparison',
    'build_body_scene',
    'compare_model_to_render',
    'measure_sim_limb_bias',
    'renderer_centroid_offset',
    'require_production_body_models',
    'ridge_inset_phase_zero',
    'technique_offset',
]


@dataclass(frozen=True)
class LimbBiasSample:
    """One signed limb-fit error measurement against sim planted truth.

    Attributes:
        planted_offset_vu: The planted ``(dv, du)`` the navigator should
            recover.
        recovered_offset_vu: The ``BodyLimbNav`` offset, or ``None`` when the
            technique produced no usable result.
        error_vu: Signed ``recovered - planted`` per axis, or ``None``.
        spurious: Whether the technique flagged its own result spurious.
    """

    planted_offset_vu: tuple[float, float]
    recovered_offset_vu: tuple[float, float] | None
    error_vu: tuple[float, float] | None
    spurious: bool

    @property
    def error_mag_px(self) -> float | None:
        """Euclidean magnitude of the signed error, or ``None``."""
        if self.error_vu is None:
            return None
        return math.hypot(self.error_vu[0], self.error_vu[1])


@dataclass(frozen=True)
class RendererCentroidCheck:
    """Result of the simulator body-renderer geometry validation.

    Attributes:
        requested_center_vu: Sub-pixel body center requested from the
            renderer, in the renderer's pixel corner coordinates.
        geometric_center_vu: The same center in the pixel centric coordinates
            the navigator measures in (``requested - 0.5`` on each axis).
        measured_centroid_vu: The intensity-weighted centroid of the
            rendered body, pixel centric.
        centroid_error_vu: Signed ``measured - geometric`` per axis.
    """

    requested_center_vu: tuple[float, float]
    geometric_center_vu: tuple[float, float]
    measured_centroid_vu: tuple[float, float]
    centroid_error_vu: tuple[float, float]

    @property
    def centroid_error_mag_px(self) -> float:
        """Euclidean magnitude of the centroid error."""
        return math.hypot(self.centroid_error_vu[0], self.centroid_error_vu[1])


#: The km that one pixel spans at the probe sphere, Rhea in a full-resolution NAC frame.
_KM_PER_PX = 10.0


def build_body_scene(
    *,
    diameter_px: float,
    phase_deg: float,
    illumination_deg: float,
    offset_vu: tuple[float, float],
    size_px: int = 260,
    noise: bool = False,
) -> dict[str, Any]:
    """Build a single-sphere sim scene as a flat ``sim_params`` mapping.

    The scene is a well-resolved, centered sphere on black sky with a planted
    offset, sized with room to spare so the whole limb stays on the frame
    under the offset.  Noise is off by default so the measured limb-fit error
    is deterministic rather than a per-frame noise draw.

    Parameters:
        diameter_px: Full body diameter in pixels (all three axes equal, so
            the silhouette is a circle).
        phase_deg: Phase angle in degrees; 0 is fully lit, higher values
            leave a lit crescent and a soft terminator.
        illumination_deg: In-plane light direction in degrees; 0 lights the
            top of the image, 90 the right.
        offset_vu: Planted ``(dv, du)`` pointing offset the navigator should
            recover.
        size_px: Square image side in pixels.
        noise: When ``True`` apply the default detector noise; when ``False``
            render a noise-free frame.

    Returns:
        A flat ``sim_params`` mapping ready for :class:`ObsSim`.
    """
    center = size_px / 2.0
    # Exposure and filter: the sphere is Rhea at about 10 to 13 km per pixel and a phase of
    # 30 degrees, shot through CL1 + GRN for 0.26 s, the median exposure of the full-resolution
    # NAC frames of Rhea in that class (the rule used by the planted_offset_limb scene).  The
    # sphere stays under the 12-bit ceiling at that exposure.
    scene: dict[str, Any] = {
        'schema_version': 2,
        'scene_name': 'limb_bias_probe',
        'instrument': 'coiss_nac',
        'size_v': size_px,
        'size_u': size_px,
        'random_seed': 7,
        'exposure_sec': 0.26,
        'detector': {'filter': 'CL1+GRN'},
        'bodies': [
            {
                'name': 'RHEA',
                'shape_model': 'ellipsoid',
                'center_v': center,
                'center_u': center,
                'semi_a_km': diameter_px / 2.0 * _KM_PER_PX,
                'semi_b_km': diameter_px / 2.0 * _KM_PER_PX,
                'semi_c_km': diameter_px / 2.0 * _KM_PER_PX,
                'range_km': _KM_PER_PX / resolve_frame_rad_per_px('coiss_nac', 1),
            }
        ],
        'sun': {'illumination_angle': illumination_deg, 'phase_angle': phase_deg},
        'offset_v': offset_vu[0],
        'offset_u': offset_vu[1],
        'offset_rotation_deg': 0.0,
    }
    scene['noise'] = (
        {'poisson': True, 'read_noise_dn': 4.0}
        if noise
        else {'poisson': False, 'read_noise_dn': 0.0}
    )
    return scene


@dataclass(frozen=True)
class SilhouetteComparison:
    """The production body model's predicted silhouette against the rendered one."""

    model_area_px: float
    """The predicted body's area: the sum of its per-pixel coverage."""

    render_area_px: float
    """The rendered body's mask area, which counts every pixel the body touches."""

    centroid_error_vu: tuple[float, float]
    """The predicted centroid minus the rendered one, in pixels."""

    overlap_px: float
    """The area the two share: the sum over pixels of the smaller of the two weights."""

    @property
    def area_ratio(self) -> float:
        """Predicted area over rendered area."""
        return self.model_area_px / self.render_area_px

    @property
    def overlap_fraction(self) -> float:
        """The shared area over the rendered area; a reflected outline lowers it."""
        return self.overlap_px / self.render_area_px


def compare_model_to_render(sim_params: dict[str, Any], body_name: str) -> SilhouetteComparison:
    """Compare the production model's silhouette of one body with the renderer's.

    The model reads only the body's published geometry through oops and the renderer
    draws from the scene, so the two share no outline code.

    Parameters:
        sim_params: A flat sim scene mapping.
        body_name: The body to compare.

    Returns:
        The areas, the centroid difference, and the shared area.
    """
    obs, truth = ObsSim.from_file_with_truth('sim://limb_bias', sim_params=sim_params)
    models = build_models_for_obs(obs)
    require_production_body_models(models)
    model = next(m for m in models if m.name == f'body:{body_name}')
    model.create_model()
    coverage = np.asarray(model._coverage, dtype=np.float64)  # type: ignore[attr-defined]
    rendered = truth.body_mask_map[body_name].astype(np.float64)
    top, left = -obs.extfov_v_min, -obs.extfov_u_min
    predicted = coverage[top : top + rendered.shape[0], left : left + rendered.shape[1]]
    rows, cols = np.mgrid[: rendered.shape[0], : rendered.shape[1]]

    def centroid(weight: Any) -> Any:
        """The weighted mean (row, column) of a mask or coverage image."""
        return np.array([(weight * rows).sum(), (weight * cols).sum()]) / weight.sum()

    delta = centroid(predicted) - centroid(rendered)
    return SilhouetteComparison(
        model_area_px=float(predicted.sum()),
        render_area_px=float(rendered.sum()),
        centroid_error_vu=(float(delta[0]), float(delta[1])),
        overlap_px=float(np.minimum(predicted, rendered).sum()),
    )


def require_production_body_models(models: list[NavModel]) -> None:
    """Refuse a model list whose body models are not the production ``NavModelBody``.

    ``NavModelBodySimulated`` predicts a body from the simulator's own geometry, so
    a bias measured with it would come from code shared with the renderer and not
    from the production prediction.  A scene with a body that only the simulated
    model can predict, such as a polyhedral mesh, is refused for the same reason.

    Parameters:
        models: The models built for one observation.

    Raises:
        ValueError: If any body model is a ``NavModelBodySimulated``, or if the
            list has no ``NavModelBody`` among its models.
    """
    simulated = [m.name for m in models if isinstance(m, NavModelBodySimulated)]
    if simulated:
        raise ValueError(
            f'limb-bias measurement needs the production NavModelBody, but the scene '
            f'built the simulated body model for {simulated}'
        )
    if not any(isinstance(m, NavModelBody) for m in models):
        raise ValueError('limb-bias measurement needs a NavModelBody and the scene built none')


def _navigate(sim_params: dict[str, Any], only_techniques: str) -> Any:
    """Navigate an in-memory sim scene, returning the fused ``NavResult``."""
    obs = ObsSim.from_file('sim://limb_bias', sim_params=sim_params)
    models = build_models_for_obs(obs)
    require_production_body_models(models)
    orchestrator = NavOrchestrator(
        models,
        config=obs.config,
        only_models='*',
        only_techniques=only_techniques,
    )
    return orchestrator.navigate(obs)


def technique_offset(result: Any, technique: str) -> tuple[float, float] | None:
    """Return the non-spurious offset for ``technique``, or ``None``."""
    for entry in result.per_technique:
        if entry.technique_name == technique and not entry.spurious:
            return (float(entry.offset_px[0]), float(entry.offset_px[1]))
    return None


def _technique_is_spurious(result: Any, technique: str) -> bool:
    """Return whether ``technique`` produced a result and flagged it spurious."""
    for entry in result.per_technique:
        if entry.technique_name == technique:
            return bool(entry.spurious)
    return False


def measure_sim_limb_bias(sim_params: dict[str, Any]) -> LimbBiasSample:
    """Navigate one sim scene with ``BodyLimbNav`` and record the signed error.

    Parameters:
        sim_params: A flat sim scene mapping, e.g. from
            :func:`build_body_scene`.

    Returns:
        A :class:`LimbBiasSample` with the signed per-axis error against the
        scene's planted offset.
    """
    planted = (float(sim_params.get('offset_v', 0.0)), float(sim_params.get('offset_u', 0.0)))
    result = _navigate(sim_params, 'BodyLimbNav')
    recovered = technique_offset(result, 'BodyLimbNav')
    spurious = _technique_is_spurious(result, 'BodyLimbNav')
    if recovered is None:
        return LimbBiasSample(
            planted_offset_vu=planted,
            recovered_offset_vu=None,
            error_vu=None,
            spurious=spurious,
        )
    error = (recovered[0] - planted[0], recovered[1] - planted[1])
    return LimbBiasSample(
        planted_offset_vu=planted,
        recovered_offset_vu=recovered,
        error_vu=error,
        spurious=spurious,
    )


def renderer_centroid_offset(
    *,
    center_vu: tuple[float, float],
    diameter_px: float,
    size_px: int = 200,
) -> RendererCentroidCheck:
    """Validate the sim body renderer's sub-pixel placement, nav-code-free.

    Renders a fully-lit (phase 0) sphere directly through
    :func:`create_ellipsoid_body` at a requested sub-pixel center and measures
    the intensity-weighted centroid of the result.  A phase-0 sphere is
    radially symmetric, so its brightness centroid must coincide with its
    geometric center; any offset would be a positional bias baked into the
    renderer itself.  The renderer works in pixel corner coordinates, where a
    pixel's center sits half a pixel past its array row, so a requested center
    ``c`` puts the geometric center at ``c - 0.5`` pixel centric; the check
    compares against that.

    Parameters:
        center_vu: Requested body center in the renderer's pixel corner
            coordinates.
        diameter_px: Body diameter in pixels.
        size_px: Square image side in pixels.

    Returns:
        A :class:`RendererCentroidCheck` with the signed centroid error in
        pixel centric coordinates.
    """
    grid = RenderGrid((size_px, size_px))
    img = create_ellipsoid_body(
        (size_px, size_px),
        center_vu,
        EllipsoidBodySpec(
            semi_a_px=diameter_px / 2.0,
            semi_b_px=diameter_px / 2.0,
            semi_c_px=diameter_px / 2.0,
            illumination_angle=0.0,
            phase_angle=0.0,
            anti_aliasing=1.0,
        ),
        grid,
    )
    total = float(img.sum())
    vs, us = np.mgrid[0:size_px, 0:size_px].astype(np.float64)
    centroid_v = float((vs * img).sum() / total)
    centroid_u = float((us * img).sum() / total)
    geometric = (center_vu[0] - 0.5, center_vu[1] - 0.5)
    error = (centroid_v - geometric[0], centroid_u - geometric[1])
    return RendererCentroidCheck(
        requested_center_vu=center_vu,
        geometric_center_vu=geometric,
        measured_centroid_vu=(centroid_v, centroid_u),
        centroid_error_vu=error,
    )


def ridge_inset_phase_zero(
    *, diameter_px: float, size_px: int = 260, photometric_law: str = DEFAULT_PHOTOMETRIC_LAW
) -> float:
    """Measure how far the brightness gradient ridge sits inside the limb.

    Renders a fully-lit sphere and, along a horizontal scan through the
    center, finds the radius of the peak brightness gradient magnitude and
    compares it to the geometric limb radius.  A positive return value means
    the steepest-slope point (which the edge distance transform localizes)
    lies inside the true silhouette boundary -- the photometric roll-off
    signature that biases the limb fit.  This is a diagnostic measurement, not
    a navigation call.

    Parameters:
        diameter_px: Body diameter in pixels.
        size_px: Square image side in pixels.
        photometric_law: The law the sphere is shaded with, by default the scene
            default, lunar-Lambert.

    Returns:
        The inset in pixels (geometric radius minus ridge radius) on the lit
        limb.
    """
    center = size_px / 2.0
    grid = RenderGrid((size_px, size_px))
    img = create_ellipsoid_body(
        (size_px, size_px),
        (center, center),
        EllipsoidBodySpec(
            semi_a_px=diameter_px / 2.0,
            semi_b_px=diameter_px / 2.0,
            semi_c_px=diameter_px / 2.0,
            illumination_angle=90.0,
            phase_angle=0.0,
            anti_aliasing=1.0,
            photometric_law=photometric_law,
        ),
        grid,
    )
    row = img[round(center - 0.5)].astype(np.float64)
    grad = np.abs(np.gradient(row))
    center_centric = center - 0.5
    right = np.arange(row.shape[0]) > center_centric
    ridge_idx = int(np.argmax(np.where(right, grad, 0.0)))
    ridge_radius = float(ridge_idx) - center_centric
    geometric_radius = diameter_px / 2.0
    return geometric_radius - ridge_radius
