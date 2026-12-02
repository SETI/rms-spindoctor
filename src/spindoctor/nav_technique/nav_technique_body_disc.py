"""``BodyDiscCorrelateNav`` -- full-disc NCC translation fit.

Consumes every ``BODY_DISC`` feature in the input set, fuses the per-body
templates into a single composite by Z-buffer paint (closer body's pixels
overwrite farther body's), runs the existing pyramid kpeaks NCC against
the composite, and returns one combined translation.  ``use_gradient``
defaults to ``'auto'`` so the NCC self-selects raw vs gradient mode per
image -- raw wins on smooth Lambert-shaded discs that fill the FOV;
gradient wins when only the limb carries unique-alignment signal.

Multi-body composites improve disambiguation: with ``N`` bodies the
correlation peak's SNR grows roughly as ``sqrt(N)`` if backgrounds are
independent, and the joint geometric constraint removes the
"swap moon assignments" mode-failure that plagues per-body solo
correlation.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import numpy as np
from scipy.ndimage import (
    affine_transform,
    gaussian_filter,
    map_coordinates,
    spline_filter,
)
from scipy.optimize import minimize

from spindoctor.config import Config
from spindoctor.feature.composition import compose_template_features
from spindoctor.feature.feature import NavFeature, body_names_from_features
from spindoctor.feature.feature_type import NavFeatureType
from spindoctor.feature.geometry import BodyDiscGeometry
from spindoctor.nav_technique.confidence import evaluate_sigmoid_combination
from spindoctor.nav_technique.diagnostics import BodyDiscDiagnostics
from spindoctor.nav_technique.feasibility import NavFeasibilityReport
from spindoctor.nav_technique.nav_technique import (
    NavTechnique,
    add_size_scaled_model_error,
    embed_rotation_unobservable,
    log_confidence_breakdown,
    search_window_for_obs,
)
from spindoctor.nav_technique.technique_result import NavTechniqueResult
from spindoctor.nav_technique.technique_tuning import BodyDiscTuning
from spindoctor.support.correlate import (
    OutsideLightProbe,
    gradient_magnitude,
    navigate_with_pyramid_kpeaks,
    ncc_at_shift,
    ncc_peak_quality,
    peak_to_runner_up_ratio,
    quality_rank_key,
    sensor_gradient_magnitude,
)
from spindoctor.support.correlate_subpixel import SubpixelRefinement
from spindoctor.support.image_quality import grow_cosmic_ray_hits
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType

if TYPE_CHECKING:  # pragma: no cover - typing-only import
    from spindoctor.nav_orchestrator.nav_context import NavContext

__all__ = ['BodyDiscCorrelateNav']

# Measured against strong star solutions on 76 real disc frames, 69 of them Cassini
# narrow-angle, the high-pass refinement lowered the narrow-angle median per-axis error of
# this technique's offset from 0.29 / 0.30 px to 0.23 / 0.23 px, and the share of answers
# whose surface still rises past the window edge from 61% to 7%.  The narrow-angle median
# distance from the star solution hardly moved (0.467 to 0.470 px); its mean fell from 0.747
# to 0.634 px, its maximum rose from 5.21 to 6.20 px, and 42 frames improved by more than
# 0.05 px while 15 got worse.  It is more easily pulled than the raw cross-power by bright
# structure the template leaves out beside a limb: on the 10 frames with such structure the
# median distance rose from 1.64 to 2.03 px, and on the other 66 from 0.47 to 0.49 px (#791,
# #1050).
_FINAL_REFINEMENT: SubpixelRefinement = 'highpass_cross_power'
"""Sub-pixel refinement of the correlation's final full-resolution pass."""


def _filter_disc_features(features: list[NavFeature]) -> list[NavFeature]:
    """Return the subset that carries a ``BODY_DISC`` template payload."""
    return [
        f
        for f in features
        if f.feature_type is NavFeatureType.BODY_DISC
        and isinstance(f.geometry, BodyDiscGeometry)
        and f.template_img is not None
        and f.template_mask is not None
    ]


# The rotation search scans this many angles evenly across +-max_rotation_deg on
# surfaces shrunk by _ROTATION_SCAN_SCALE, then refines the best of them at each scale
# of _ROTATION_REFINE_SCALES in turn.  The first refinement may reach any angle within
# +-max_rotation_deg; the later ones stay within one scan step of its answer.
# Full resolution is refined twice: a refinement
# compares the pixels the template mask covers at its starting pose, so the second pass
# compares the pixels it covers at the first pass's answer, as the pyramid's masked NCC
# compares the pixels under the template wherever it is shifted.
_ROTATION_SCAN_SAMPLES = 11
_ROTATION_SCAN_SCALE = 4
_ROTATION_REFINE_SCALES = (4, 1, 1)
# The first simplex of each refinement steps the angle by this many degrees and each
# shift component by this many pixels of that scale.
_ROTATION_REFINE_STEP_DEG = {4: 0.5, 1: 0.1}
_ROTATION_REFINE_STEP_PX = 0.5
# The refinement stops when the simplex is this small in degrees and pixels and its
# NCCs agree this closely.
_ROTATION_REFINE_XATOL = 1e-3
_ROTATION_REFINE_FATOL = 1e-8
# The NCC's curvature at the refined pose is measured by central differences that move
# the template this many pixels: the shift steps by it, and the angle steps by the turn
# that moves the template's farthest compared pixel by it.
_CURVATURE_STEP_PX = 0.25


@dataclass(frozen=True)
class _RotationPose:
    """A rotation of the template about its pivot and the shift that follows it.

    Parameters:
        theta_rad: The rotation in radians, from ``+v`` toward ``+u``.
        shift_vu: The ``(dv, du)`` shift in full-resolution pixels applied after the
            rotation.
        ncc: The normalized cross-correlation of the image with the template at this
            pose.
    """

    theta_rad: float
    shift_vu: tuple[float, float]
    ncc: float


@dataclass(frozen=True)
class _RotationSurfaces:
    """The surfaces one scale of the rotation search compares.

    Parameters:
        scale: How many full-resolution pixels one pixel of these surfaces spans.
        image: The ext-FOV image at this scale, or its gradient magnitude in gradient
            mode.
        template: The composite template at this scale, or its gradient magnitude in
            gradient mode.
        mask: The template mask at this scale.
        data_mask: Where the image holds sensor data at this scale, or ``None``.
        pivot_vu: The rotation pivot ``(v, u)`` in this scale's pixels.
    """

    scale: int
    image: NDArrayFloatType
    template: NDArrayFloatType
    mask: NDArrayBoolType
    data_mask: NDArrayBoolType | None
    pivot_vu: tuple[float, float]


def _shrink(arr: NDArrayFloatType, scale: int) -> NDArrayFloatType:
    """Shrink a surface by an integer factor the way the correlation pyramid does.

    Parameters:
        arr: The surface.
        scale: The factor; 1 returns ``arr`` unchanged.

    Returns:
        ``arr`` blurred by a Gaussian of sigma ``scale / 2`` and decimated by ``scale``,
        as a compact array that does not keep the full-size blurred surface alive.
    """
    if scale == 1:
        return arr
    return np.ascontiguousarray(gaussian_filter(arr, sigma=scale / 2.0)[::scale, ::scale])


def _rotation_surfaces(
    *,
    image: NDArrayFloatType,
    template_img: NDArrayFloatType,
    template_mask: NDArrayBoolType,
    data_mask: NDArrayBoolType | None,
    pivot_vu: tuple[float, float],
    use_gradient: bool,
    scale: int,
) -> _RotationSurfaces:
    """Build the surfaces one scale of the rotation search compares.

    Parameters:
        image: The ext-FOV image.
        template_img: The composite template.
        template_mask: The composite template's mask.
        data_mask: Where ``image`` holds sensor data, or ``None``.
        pivot_vu: The rotation pivot ``(v, u)`` in full-resolution pixels.
        use_gradient: Whether to compare gradient magnitudes instead of brightness.
        scale: How many full-resolution pixels one pixel of the surfaces spans.

    Returns:
        The surfaces at ``scale``.
    """
    image_s = _shrink(np.asarray(image, np.float64), scale)
    template_s = _shrink(np.asarray(template_img, np.float64), scale)
    mask_s = _shrink(template_mask.astype(np.float64), scale) > 0.5
    data_mask_s = None if data_mask is None else _shrink(data_mask.astype(np.float64), scale) > 0.5
    if use_gradient:
        image_s, data_mask_s = sensor_gradient_magnitude(image_s, data_mask_s)
        template_s = gradient_magnitude(template_s)
    if data_mask_s is not None:
        # Filtering spreads values past the data edge; the NCC sums need zero there.
        image_s = np.where(data_mask_s, image_s, 0.0)
    return _RotationSurfaces(
        scale=scale,
        image=image_s,
        template=template_s,
        mask=mask_s,
        data_mask=data_mask_s,
        pivot_vu=(pivot_vu[0] / scale, pivot_vu[1] / scale),
    )


def _inverse_pose_affine(
    pivot_vu: tuple[float, float], theta_rad: float, shift_vu: tuple[float, float]
) -> tuple[NDArrayFloatType, NDArrayFloatType]:
    """Return the map from a posed template's pixels back to the template's own.

    A template pixel ``p`` lands at ``R (p - P) + P + s``, with ``R`` the rotation by
    ``theta_rad`` from ``+v`` toward ``+u``, ``P`` the pivot, and ``s`` the shift.  This
    returns the matrix and offset of the inverse, ``p = R^T x + (P - R^T (P + s))``,
    in the form :func:`scipy.ndimage.affine_transform` takes.

    Parameters:
        pivot_vu: The pivot ``(v, u)``.
        theta_rad: The rotation in radians.
        shift_vu: The shift ``(dv, du)`` in the pivot's pixels.

    Returns:
        The 2x2 matrix and the offset.
    """
    cos_t = math.cos(theta_rad)
    sin_t = math.sin(theta_rad)
    matrix = np.array([[cos_t, sin_t], [-sin_t, cos_t]], dtype=np.float64)
    pivot = np.asarray(pivot_vu, np.float64)
    offset = pivot - matrix @ (pivot + np.asarray(shift_vu, np.float64))
    return matrix, offset


def _rotate_template(
    template_img: NDArrayFloatType,
    template_mask: NDArrayBoolType,
    pivot_vu: tuple[float, float],
    theta_rad: float,
) -> tuple[NDArrayFloatType, NDArrayBoolType]:
    """Rotate the composite template and its mask about ``pivot_vu`` by ``theta_rad``.

    The template is resampled by cubic spline and the mask by nearest neighbor, so the
    mask stays binary.  A pixel that falls outside the template reads zero.  The cubic
    spline passes through every pixel value, so at zero rotation the template comes back
    unchanged, and at small rotations it is smoothed far less than by linear
    interpolation, which would score every turned template against a sharper unturned
    one.

    Parameters:
        template_img: The composite template.
        template_mask: The composite template's mask.
        pivot_vu: The pivot ``(v, u)`` in pixels.
        theta_rad: The rotation in radians, from ``+v`` toward ``+u``.

    Returns:
        The rotated template (float64) and the rotated mask (bool), each the shape of
        the input.
    """
    matrix, offset = _inverse_pose_affine(pivot_vu, theta_rad, (0.0, 0.0))
    rotated = affine_transform(
        np.asarray(template_img, np.float64), matrix, offset, order=3, mode='constant', cval=0.0
    )
    rotated_mask = affine_transform(
        template_mask.astype(np.uint8), matrix, offset, order=0, mode='constant', cval=0
    )
    return rotated.astype(np.float64, copy=False), rotated_mask.astype(bool)


def _scan_rotations(
    surfaces: _RotationSurfaces, thetas_rad: NDArrayFloatType, max_offset_vu: tuple[int, int]
) -> _RotationPose:
    """Score each angle by its strongest correlation peak and return the best.

    Parameters:
        surfaces: The surfaces of the scan's scale.
        thetas_rad: The angles to score, in radians.
        max_offset_vu: The translation-search window in full-resolution pixels.

    Returns:
        The angle whose strongest whole-pixel peak has the highest NCC, with that
        peak's shift in full-resolution pixels.  Of equal NCCs the first angle is kept.
    """
    window = (
        max(1, math.ceil(max_offset_vu[0] / surfaces.scale)),
        max(1, math.ceil(max_offset_vu[1] / surfaces.scale)),
    )
    best: _RotationPose | None = None
    for theta in thetas_rad:
        model, mask = _rotate_template(
            surfaces.template, surfaces.mask, surfaces.pivot_vu, float(theta)
        )
        peak = ncc_peak_quality(
            surfaces.image, model, mask, max_offset_vu=window, data_mask=surfaces.data_mask
        )
        if best is None or quality_rank_key(peak.ncc) > quality_rank_key(best.ncc):
            best = _RotationPose(
                theta_rad=float(theta),
                shift_vu=(
                    float(peak.offset_vu[0] * surfaces.scale),
                    float(peak.offset_vu[1] * surfaces.scale),
                ),
                ncc=peak.ncc,
            )
    assert best is not None  # thetas_rad is never empty
    return best


def _refine_pose(
    surfaces: _RotationSurfaces,
    start: _RotationPose,
    *,
    bounds_deg: tuple[float, float],
    max_offset_vu: tuple[int, int],
    step_deg: float,
) -> _RotationPose:
    """Find the rotation and shift that maximize the NCC, starting from ``start``.

    The image pixels compared are fixed for the whole refinement: the template mask at
    the starting pose, where the image holds data, the pixels the pyramid's masked NCC
    compares.  At each trial pose the template is resampled at those pixels by
    cubic spline, with zero outside the template's array as the scan and the pyramid
    have, so the NCC changes smoothly with the pose and its maximum can fall
    between whole pixels and between any fixed angles.  The image is never resampled,
    so the noise it carries is the same at every pose.  The maximum is found by the
    Nelder-Mead method, with the angle held within ``bounds_deg``.

    Parameters:
        surfaces: The surfaces of the refinement's scale.
        start: The pose to start from, its shift in full-resolution pixels.  Its angle
            lies within ``bounds_deg``.
        bounds_deg: The lowest and highest angle allowed, in degrees.
        max_offset_vu: The translation-search window in full-resolution pixels; the
            shift stays within it.
        step_deg: The angle step of the first simplex, in degrees, taken toward the
            middle of ``bounds_deg``.

    Returns:
        The best pose found, its shift in full-resolution pixels.  When fewer than three
        image pixels are compared, ``start`` is returned unchanged.
    """
    scale = surfaces.scale
    start_shift = (start.shift_vu[0] / scale, start.shift_vu[1] / scale)
    objective = _pose_objective(surfaces, start)
    if objective is None:
        return start
    x0 = np.array([math.degrees(start.theta_rad), start_shift[0], start_shift[1]])
    low_deg, high_deg = bounds_deg
    angle_step = step_deg if x0[0] <= (low_deg + high_deg) / 2.0 else -step_deg
    steps = [angle_step, _ROTATION_REFINE_STEP_PX, _ROTATION_REFINE_STEP_PX]
    simplex = np.vstack([x0, x0 + np.diag(steps)])
    simplex[:, 0] = np.clip(simplex[:, 0], low_deg, high_deg)
    fit = minimize(
        objective.negative_ncc,
        x0,
        method='Nelder-Mead',
        bounds=[
            (low_deg, high_deg),
            (-max_offset_vu[0] / scale, max_offset_vu[0] / scale),
            (-max_offset_vu[1] / scale, max_offset_vu[1] / scale),
        ],
        options={
            'initial_simplex': simplex,
            'xatol': _ROTATION_REFINE_XATOL,
            'fatol': _ROTATION_REFINE_FATOL,
        },
    )
    return _RotationPose(
        theta_rad=math.radians(float(fit.x[0])),
        shift_vu=(float(fit.x[1]) * scale, float(fit.x[2]) * scale),
        ncc=-float(fit.fun),
    )


@dataclass(frozen=True)
class _PoseObjective:
    """The NCC a refinement maximizes, over the image pixels fixed at one pose.

    Parameters:
        negative_ncc: The negated NCC of the image with the template at a pose given as
            ``[angle in degrees, dv, du]``, the shift in pixels of the surfaces' scale.
        pixel_count: How many image pixels are compared.
        max_radius_px: The distance, in pixels of the surfaces' scale, from the pivot to
            the farthest image pixel compared.
    """

    negative_ncc: Callable[[NDArrayFloatType], float]
    pixel_count: int
    max_radius_px: float


def _pose_objective(surfaces: _RotationSurfaces, pose: _RotationPose) -> _PoseObjective | None:
    """Build the NCC over the image pixels the template covers at ``pose``.

    The image pixels compared are the template mask at ``pose``, where the image holds
    data.  At each trial pose the template is resampled at those pixels by cubic spline,
    with zero outside the template's array, so the NCC changes smoothly with the pose.

    Parameters:
        surfaces: The surfaces of one scale.
        pose: The pose that fixes the pixels, its shift in full-resolution pixels.

    Returns:
        The objective, or ``None`` when fewer than three image pixels are compared.
    """
    scale = surfaces.scale
    shift = (pose.shift_vu[0] / scale, pose.shift_vu[1] / scale)
    matrix, offset = _inverse_pose_affine(surfaces.pivot_vu, pose.theta_rad, shift)
    region = affine_transform(
        surfaces.mask.astype(np.uint8), matrix, offset, order=0, mode='constant', cval=0
    ).astype(bool)
    if surfaces.data_mask is not None:
        region &= surfaces.data_mask
    pixels_v, pixels_u = np.nonzero(region)
    if pixels_v.size < 3:
        return None
    image_values = surfaces.image[pixels_v, pixels_u]
    image_values = image_values - image_values.mean()
    image_norm = float(np.sqrt(np.dot(image_values, image_values)))
    coords = np.vstack([pixels_v, pixels_u]).astype(np.float64)
    coefficients = spline_filter(surfaces.template, order=3, mode='grid-constant')

    def _negative_ncc(params: NDArrayFloatType) -> float:
        matrix, offset = _inverse_pose_affine(
            surfaces.pivot_vu, math.radians(params[0]), (params[1], params[2])
        )
        sample_at = matrix @ coords + offset[:, None]
        model_values = map_coordinates(
            coefficients, sample_at, order=3, mode='grid-constant', prefilter=False
        )
        model_values -= model_values.mean()
        denominator = image_norm * float(np.sqrt(np.dot(model_values, model_values)))
        if denominator <= 0.0:
            return 1.0
        return -float(np.dot(image_values, model_values)) / denominator

    max_radius_px = float(
        np.max(np.hypot(pixels_v - surfaces.pivot_vu[0], pixels_u - surfaces.pivot_vu[1]))
    )
    return _PoseObjective(
        negative_ncc=_negative_ncc, pixel_count=int(pixels_v.size), max_radius_px=max_radius_px
    )


def _rotation_sigma_from_curvature(
    surfaces: _RotationSurfaces, pose: _RotationPose, max_rotation_rad: float
) -> float | None:
    """Return the angle's uncertainty from the NCC's own curvature at the refined pose.

    The NCC compares the image and the template after scaling each to unit length, and
    one minus it is half the squared distance between them.  Maximizing the NCC is
    therefore a least-squares fit of the scaled template to the scaled image, and the
    fit's covariance is the residual variance per pixel, ``2 (1 - NCC) / N`` over the
    ``N`` pixels compared, times the inverse of the NCC's curvature in angle and shift.
    The curvature is measured by central differences that move the template
    ``_CURVATURE_STEP_PX``: the shift steps by it, and the angle steps by the turn that
    moves the farthest compared pixel by it.  The angle's variance is the angle entry
    of that covariance, so the shift's uncertainty is carried into it.  A template
    whose appearance barely changes as it turns has a small curvature in angle and a
    large uncertainty.

    Parameters:
        surfaces: The surfaces of the scale ``pose`` was refined at.
        pose: The refined pose, its shift in full-resolution pixels.
        max_rotation_rad: The camera's largest turn, in radians.

    Returns:
        The angle's 1-sigma uncertainty in radians, or ``None`` when the angle was not
        measured: fewer than three pixels are compared, the curvature does not
        describe a maximum in every direction, or the uncertainty reaches
        ``max_rotation_rad``.
    """
    objective = _pose_objective(surfaces, pose)
    if objective is None:
        return None
    scale = surfaces.scale
    center = np.array(
        [pose.theta_rad, pose.shift_vu[0] / scale, pose.shift_vu[1] / scale], np.float64
    )
    steps = np.array(
        [
            _CURVATURE_STEP_PX / scale / max(objective.max_radius_px, 1.0),
            _CURVATURE_STEP_PX / scale,
            _CURVATURE_STEP_PX / scale,
        ],
        np.float64,
    )

    def _cost(delta: NDArrayFloatType) -> float:
        params = center + delta
        return objective.negative_ncc(
            np.array([math.degrees(params[0]), params[1], params[2]], np.float64)
        )

    cost_center = _cost(np.zeros(3))
    curvature = np.zeros((3, 3), np.float64)
    basis = np.diag(steps)
    for i in range(3):
        curvature[i, i] = (_cost(basis[i]) - 2.0 * cost_center + _cost(-basis[i])) / (
            steps[i] * steps[i]
        )
        for j in range(i + 1, 3):
            curvature[i, j] = curvature[j, i] = (
                _cost(basis[i] + basis[j])
                - _cost(basis[i] - basis[j])
                - _cost(-basis[i] + basis[j])
                + _cost(-basis[i] - basis[j])
            ) / (4.0 * steps[i] * steps[j])
    if not bool(np.all(np.linalg.eigvalsh(curvature) > 0.0)):
        return None
    residual_variance = 2.0 * max(1.0 + cost_center, 0.0) / objective.pixel_count
    sigma_rad = math.sqrt(residual_variance * float(np.linalg.inv(curvature)[0, 0]))
    if sigma_rad >= max_rotation_rad:
        return None
    return sigma_rad


def _composite_pivot_vu(features: list[NavFeature]) -> tuple[float, float]:
    """Return the centroid-of-body-centers pivot for a multi-body composite.

    The composite template is the union of every body's per-body template
    painted into ext-FOV coordinates; the natural rotation pivot is the
    centroid of the bodies' predicted centers in that same frame.  A
    single-body composite reduces to that body's predicted center.

    The centers are extfov pixel centric, which is the system
    :func:`_rotate_template` states the array's own center in, so the shift
    that brings the pivot onto that center is the whole of the offset between
    them.

    Raises:
        ValueError: if ``features`` is empty (the upstream feasibility
            gate should never let this happen, but the check guards
            against a degenerate divide-by-zero).
    """
    if not features:
        raise ValueError(
            '_composite_pivot_vu requires at least one BODY_DISC feature; got an empty list'
        )
    centers = [
        feat.geometry.predicted_center_vu  # type: ignore[union-attr]
        for feat in features
    ]
    cv = sum(c[0] for c in centers) / len(centers)
    cu = sum(c[1] for c in centers) / len(centers)
    return float(cv), float(cu)


class BodyDiscCorrelateNav(NavTechnique):
    """Body-disc full-disc NCC translation fit (multi-body, Z-buffer paint).

    Class attributes:
        accepts_feature_types: ``frozenset({BODY_DISC})``.
        requires_prior: ``False`` -- the technique runs in pass 1.
    """

    name = 'BodyDiscCorrelateNav'
    Tuning = BodyDiscTuning
    tuning: ClassVar[BodyDiscTuning]
    accepts_feature_types = frozenset({NavFeatureType.BODY_DISC})
    requires_prior = False
    confidence_attributes = frozenset(
        {
            'at_edge',
            'spurious',
            'ncc_peak',
            'peak_to_runner_up_ratio',
            'consistency_px',
            'consistency_ratio',
            'used_gradient',
            'body_count',
        }
    )

    def __init__(self, *, config: Config | None = None) -> None:
        """Load the configuration, which sets the technique's tuning.

        Parameters:
            config: Optional ``Config`` override; ``None`` uses
                ``DEFAULT_CONFIG``.
        """
        super().__init__(config=config)
        self.config.read_config()

    def is_feasible(self, features: list[NavFeature]) -> NavFeasibilityReport:
        """Return whether the input set carries any usable BODY_DISC feature.

        Reads only feature metadata -- never any pixels -- so the report is
        cheap to obtain even on large feature sets.

        Parameters:
            features: Feature list filtered to this technique's accepted
                types.

        Returns:
            ``NavFeasibilityReport`` with ``feasible=True`` iff at least
            one ``BODY_DISC`` feature carries a template payload.
        """
        eligible = _filter_disc_features(features)
        if not eligible:
            return NavFeasibilityReport(
                feasible=False,
                reason='no_body_disc_features_with_template',
            )
        return NavFeasibilityReport(
            feasible=True,
            reason='ok',
            consumed_feature_count=len(eligible),
        )

    def navigate(self, features: list[NavFeature], context: NavContext) -> NavTechniqueResult:
        """Compute the joint-translation offset from the input BODY_DISC templates.

        When ``context.fit_camera_rotation`` is False the technique runs a
        single 2-D NCC pyramid against the unrotated composite template.
        When the flag is True it runs the rotation search described in
        :meth:`_search_rotation` -- 11 + 5 + 3 rotation samples spanning
        ``+-max_rotation_deg``, each scored by one correlation, then the full
        pyramid at the best sample -- and returns that pyramid's (dv, du) with
        the best sample's theta.

        Parameters:
            features: Feature list filtered to this technique's accepted
                types.  Features without a template payload are dropped
                before fitting.
            context: Per-image NavContext.  Reads ``image_ext``,
                ``sensor_mask_ext``, ``cosmic_ray_mask_ext``,
                ``obs.extfov_margin_vu``, plus ``fit_camera_rotation`` /
                ``max_rotation_deg``.

        Returns:
            A ``NavTechniqueResult`` with the recovered offset, 2x2 or
            3x3 covariance, calibrated confidence, and a populated
            :class:`BodyDiscDiagnostics`.
        """
        with self.log_section(f'TECHNIQUE: {self.name}'):
            eligible = _filter_disc_features(features)
            self.logger.info(
                'Consuming %d BODY_DISC features (out of %d offered)',
                len(eligible),
                len(features),
            )
            extfov_shape = context.image_ext.shape
            template_img, template_mask = compose_template_features(eligible, extfov_shape)
            margin_v, margin_u = search_window_for_obs(context)
            up_factor = self.config.navigation.techniques.correlation_fft_upsample_factor
            consistency_tol = self._consistency_tol_for(eligible)
            self.logger.debug(
                'Composite template: %d painted pixels; search window (v, u) = (%d, %d) px; '
                'upsample factor = %d; consistency tolerance = %.2f px',
                int(template_mask.sum()),
                margin_v,
                margin_u,
                up_factor,
                consistency_tol,
            )
            fit_rotation = bool(context.fit_camera_rotation)
            pivot = (0.0, 0.0)
            if fit_rotation:
                pivot = _composite_pivot_vu(eligible)
                best_theta_rad, ncc_result, search_sigma_theta_rad = self._search_rotation(
                    image=context.image_ext,
                    template_img=template_img,
                    template_mask=template_mask,
                    pivot_vu=pivot,
                    max_offset_vu=(margin_v, margin_u),
                    data_mask=context.sensor_mask_ext,
                    upsample_factor=up_factor,
                    max_rotation_deg=float(context.max_rotation_deg),
                    consistency_tol=consistency_tol,
                )
            else:
                best_theta_rad = 0.0
                search_sigma_theta_rad = None
                ncc_result = navigate_with_pyramid_kpeaks(
                    image=context.image_ext,
                    model=template_img,
                    mask=template_mask,
                    upsample_factor=up_factor,
                    consistency_tol=consistency_tol,
                    max_offset_vu=(margin_v, margin_u),
                    data_mask=context.sensor_mask_ext,
                    use_gradient='auto',
                    prior_overruled_is_spurious=True,
                    refine_lowpass_sigma_px=self.tuning.refine_lowpass_sigma_px,
                    final_refinement=_FINAL_REFINEMENT,
                    outside_light=self._outside_light_probe(),
                    localization_uncertainty_scale=self.tuning.localization_uncertainty_scale,
                    logger=self.logger,
                )
            dv = float(ncc_result['offset'][0])
            du = float(ncc_result['offset'][1])
            covariance_2x2 = np.asarray(ncc_result['cov'], np.float64)
            if covariance_2x2.shape != (2, 2):
                raise RuntimeError(
                    f'BodyDiscCorrelateNav: navigate_with_pyramid_kpeaks returned '
                    f'covariance with shape {covariance_2x2.shape}; expected (2, 2). '
                    'Investigate the pyramid output rather than silently slicing.'
                )
            # Size-scaled silhouette model error plus absolute floor: the bare
            # peak-curvature covariance measures statistical precision only, so
            # add the body-diameter-proportional shape-mismatch term and the
            # pointing / distortion floor (the localization-spread term was
            # already folded in by the correlator).
            covariance_2x2 = add_size_scaled_model_error(
                covariance_2x2,
                size_px=self._max_body_extent_px(eligible),
                size_frac=self.tuning.model_error_size_frac,
                floor_px=self.tuning.model_error_floor_px,
            )
            # Light the template leaves out pulls the refinement; how far the answer
            # moves when that light is replaced is a sensitivity measurement, not a
            # bound on the pull, and is added as one sigma in each axis (#1050).
            # A pass without a peak reports a shift of zero.
            outside_light_shift = float(ncc_result.get('outside_light_shift_px', 0.0))
            covariance_2x2 = covariance_2x2 + np.diag(
                [outside_light_shift**2, outside_light_shift**2]
            )
            covariance_3x3: NDArrayFloatType | None = None
            sigma_theta_rad: float | None = None
            if fit_rotation:
                # An angle the search did not measure carries the sentinel, and then
                # only the shift block turns.
                sigma_theta_rad = search_sigma_theta_rad
                about_pivot = embed_rotation_unobservable(covariance_2x2)
                if sigma_theta_rad is not None:
                    about_pivot[2, 2] = sigma_theta_rad * sigma_theta_rad
                # The search turns about the body center to keep the body inside the
                # window; the reported offset is about the boresight.
                (dv, du), covariance_3x3 = self._offset_about_boresight(
                    (dv, du),
                    about_pivot,
                    rotation_rad=best_theta_rad,
                    pivot_vu=pivot,
                    context=context,
                )
                covariance_2x2 = covariance_3x3[:2, :2]
                final_img, final_mask = _rotate_template(
                    template_img, template_mask, pivot_vu=pivot, theta_rad=best_theta_rad
                )
            else:
                final_img, final_mask = template_img, template_mask
            peak_holds = self._peak_holds_without_hits(
                context,
                final_img,
                final_mask,
                peak_vu=ncc_result['peak_vu'],
                use_gradient=bool(ncc_result.get('used_gradient', False)),
            )
            spurious = (
                bool(ncc_result['spurious'])
                or bool(ncc_result['prior_overruled'])
                or not peak_holds
            )
            at_edge_translation = bool(ncc_result['at_edge'])
            quality = float(ncc_result['quality'])
            consistency = float(ncc_result['consistency'])
            used_gradient = bool(ncc_result.get('used_gradient', False))
            top_k_peaks = ncc_result.get('top_k_peaks', [])
            diagnostics = BodyDiscDiagnostics(
                ncc_peak=quality,
                peak_to_runner_up_ratio=peak_to_runner_up_ratio(top_k_peaks),
                consistency_px=consistency,
                # ``consistency_tol`` is the same diameter-scaled cap
                # used by the spurious test, so a result that just
                # barely cleared the spurious test reads as ratio
                # slightly under 1.0 and a clean fit on a large body
                # reads as the small ratio it deserves regardless of
                # body size.
                consistency_ratio=consistency / consistency_tol,
                used_gradient=used_gradient,
                body_count=len(eligible),
                outside_light_shift_px=outside_light_shift,
            )
            covariance: NDArrayFloatType
            rotation_rad: float | None
            sigma_rotation_rad: float | None
            rotation_at_edge = False
            if covariance_3x3 is not None:
                max_rotation_rad = math.radians(context.max_rotation_deg)
                rotation_at_edge = (
                    abs(best_theta_rad) >= self.tuning.rotation_at_edge_fraction * max_rotation_rad
                )
                covariance = covariance_3x3
                rotation_rad = float(best_theta_rad)
                sigma_rotation_rad = float(np.sqrt(max(float(covariance_3x3[2, 2]), 0.0)))
            else:
                covariance = covariance_2x2
                rotation_rad = None
                sigma_rotation_rad = None
            at_edge = at_edge_translation or rotation_at_edge
            assert self.confidence_spec is not None  # set as class attribute
            confidence, breakdown = evaluate_sigmoid_combination(
                self.confidence_spec,
                _DiscConfidenceContext(at_edge=at_edge, spurious=spurious, diagnostics=diagnostics),
                technique_name=self.name,
                return_breakdown=True,
            )
            log_confidence_breakdown(self.logger, breakdown)
            self.logger.info(
                'Converged at offset (%.4f, %.4f) px, quality %.3f, consistency %.3f, '
                'mode=%s, bodies=%d, confidence %.4f',
                dv,
                du,
                quality,
                consistency,
                'gradient' if used_gradient else 'raw',
                len(eligible),
                float(confidence),
            )
            if fit_rotation:
                self.logger.info(
                    'Rotation = %+.4f deg (sigma %.4f deg)%s',
                    math.degrees(rotation_rad if rotation_rad is not None else 0.0),
                    math.degrees(sigma_rotation_rad if sigma_rotation_rad is not None else 0.0),
                    ', AT_EDGE' if rotation_at_edge else '',
                )
            if spurious or at_edge:
                self.logger.info('Diagnostic flags: spurious=%s, at_edge=%s', spurious, at_edge)
            return NavTechniqueResult(
                technique_name=self.name,
                feature_ids=tuple(f.feature_id for f in eligible),
                offset_px=(dv, du),
                covariance_px2=covariance,
                confidence=float(confidence),
                spurious=spurious,
                at_edge=at_edge,
                diagnostics=diagnostics,
                rotation_rad=rotation_rad,
                sigma_rotation_rad=sigma_rotation_rad,
                source_bodies=body_names_from_features(eligible),
            )

    def _peak_holds_without_hits(
        self,
        context: NavContext,
        template_img: NDArrayFloatType,
        template_mask: NDArrayBoolType,
        *,
        peak_vu: tuple[int, int],
        use_gradient: bool,
    ) -> bool:
        """Tell whether the winning peak survives leaving out the cosmic-ray hits.

        The correlation reads every sensor pixel, cosmic-ray hits included.  On a dark
        frame a hit is far brighter than the body, and its gradient brighter than any
        limb, so a template laid across one or two hits can make a peak that passes
        the quality test while the body's light is elsewhere.  The flagged pixels are
        first grown along the track they belong to, since the detector flags only the
        ends of a track wider than one pixel.  The correlation at the
        winning whole-pixel shift is measured again with the pixels flagged as hits
        left out, in the mode the winner used.  A peak that keeps less than
        ``min_peak_kept_without_hits`` of its correlation rests on the hits.

        Parameters:
            context: Per-image NavContext.  Reads ``image_ext``,
                ``sensor_mask_ext``, and ``cosmic_ray_mask_ext``.
            template_img: The template the winner was found with, rotated when the
                rotation was fitted.
            template_mask: The mask of ``template_img``.
            peak_vu: The winning whole-pixel peak, as a signed ``(v, u)`` lag.
            use_gradient: Whether the winner was found in gradient mode.

        Returns:
            True when the peak keeps at least the configured fraction of its
            correlation without the hits, or when the frame has no hit.
        """
        sensor = np.asarray(context.sensor_mask_ext, bool)
        flagged = sensor & np.asarray(context.cosmic_ray_mask_ext, bool)
        if not flagged.any():
            return True
        image = np.asarray(context.image_ext, np.float64)
        # A track wider than one pixel is flagged only at its ends, so its body is grown
        # from the flagged pixels before it is left out.
        hits = sensor & grow_cosmic_ray_hits(
            image,
            flagged,
            background=float(np.median(image[sensor])),
            floor=self.tuning.hit_growth_floor_sigma * max(context.image_noise_sigma, 1e-6),
            fraction=self.tuning.hit_growth_fraction,
            max_region_px=self.tuning.hit_growth_max_region_px,
        )
        clean = sensor & ~hits
        shift = (int(peak_vu[0]), int(peak_vu[1]))
        if use_gradient:
            image_all, mask_all = sensor_gradient_magnitude(image, sensor)
            image_clean, mask_clean = sensor_gradient_magnitude(np.where(clean, image, 0.0), clean)
            model = gradient_magnitude(template_img)
        else:
            image_all, mask_all = image, sensor
            image_clean, mask_clean = image, clean
            model = template_img
        assert mask_all is not None  # sensor_gradient_magnitude keeps a given mask
        assert mask_clean is not None
        corr_all = ncc_at_shift(image_all, model, template_mask, shift, data_mask=mask_all)
        corr_clean = ncc_at_shift(image_clean, model, template_mask, shift, data_mask=mask_clean)
        # Written so a NaN fails it: a peak whose overlap is all hits holds nothing.
        holds = bool(corr_clean >= self.tuning.min_peak_kept_without_hits * corr_all)
        self.logger.debug(
            'Correlation at (%d, %d) px: %.4f with the %d cosmic-ray pixels, %.4f without them%s',
            shift[0],
            shift[1],
            corr_all,
            int(hits.sum()),
            corr_clean,
            '' if holds else '; the peak rests on the hits, marking result spurious',
        )
        return holds

    def _consistency_tol_for(self, features: list[NavFeature]) -> float:
        """Return the diameter-scaled inter-pyramid consistency cap.

        A small body's NCC peak is naturally sharper in absolute pixels
        than a large body's, so a flat cap penalizes large bodies twice
        (real peak walks across pyramid levels scale with the
        silhouette extent).  The applied cap is
        ``max(consistency_max_px, consistency_max_fraction_of_diameter
        * max_diameter_px)`` where ``max_diameter_px`` is the largest
        ext-FOV bbox extent across the consumed BODY_DISC features.
        """
        if not features:
            return self.tuning.consistency_max_px
        scaled_px = self.tuning.consistency_max_fraction_of_diameter * self._max_body_extent_px(
            features
        )
        return max(self.tuning.consistency_max_px, scaled_px)

    def _outside_light_probe(self) -> OutsideLightProbe:
        """Return the outside-light probe the final correlation pass runs."""
        return OutsideLightProbe(
            margin_px=self.tuning.outside_light_margin_px,
            sky_band_px=self.tuning.outside_light_sky_band_px,
        )

    @staticmethod
    def _max_body_extent_px(features: list[NavFeature]) -> float:
        """Return the largest ext-FOV bbox extent across the consumed features.

        Used both as the diameter that scales the consistency cap and as the
        silhouette-model-error size in the reported covariance.

        Parameters:
            features: Consumed BODY_DISC features.

        Returns:
            The largest ``max(v_extent, u_extent)`` in pixels, or ``0.0`` when
            ``features`` is empty.
        """
        max_extent_px = 0
        for feature in features:
            v_min, u_min, v_max, u_max = feature.geometry.bbox_extfov_vu
            max_extent_px = max(max_extent_px, v_max - v_min, u_max - u_min)
        return float(max_extent_px)

    def _search_rotation(
        self,
        *,
        image: NDArrayFloatType,
        template_img: NDArrayFloatType,
        template_mask: NDArrayBoolType,
        pivot_vu: tuple[float, float],
        max_offset_vu: tuple[int, int],
        data_mask: NDArrayBoolType | None,
        upsample_factor: int,
        max_rotation_deg: float,
        consistency_tol: float,
    ) -> tuple[float, dict[str, Any], float | None]:
        """Find the rotation whose template correlates best, and correlate it in full.

        The search runs in four steps:

        1. The full NCC pyramid runs on the unrotated template, in both raw and
           gradient modes (``use_gradient='auto'``).  The mode it picks is the mode the
           next two steps compare in.
        2. A scan scores ``_ROTATION_SCAN_SAMPLES`` angles spread evenly across
           ``+-max_rotation_deg`` on the image and template shrunk by
           ``_ROTATION_SCAN_SCALE``.  Each angle's score is the NCC of its strongest
           whole-pixel correlation peak
           (:func:`~spindoctor.support.correlate.ncc_peak_quality`); the highest wins,
           and of equal scores the first.  This ranking takes one peak per angle with no
           prior penalty.  The full pyramid instead ranks its candidate peaks by quality
           minus a distance penalty from the final prior, so at the refined angle it can
           select a different peak than the scan did.  Automatic mode selection happens
           only on the unrotated template, and the scan and the refinement use the mode
           it picks.
        3. Starting from the scan's winner and its peak, the rotation and the shift are
           refined together at each scale of ``_ROTATION_REFINE_SCALES`` in turn, the
           last two at full resolution (:func:`_refine_pose`).  The refinement maximizes the
           NCC itself, which changes smoothly with the pose, so the angle it reports is
           not limited to any fixed set of samples.  The first refinement, on the shrunk
           surfaces, may reach any angle within ``+-max_rotation_deg``; the full-resolution
           ones stay within one scan step of its answer.  A disc whose predicted
           appearance barely changes as it turns about the pivot (a round, fully lit body
           centered on it) gives an NCC that barely changes with the angle, and fine
           detail the model lacks can tilt the full-resolution NCC toward any angle; the
           bound keeps those refinements from following such a tilt to the end of the
           search range.
        4. The full NCC pyramid runs at the refined angle in the mode of step 1, and its
           result is the one returned.

        The angle's uncertainty comes from the NCC's curvature at the last refined pose
        (:func:`_rotation_sigma_from_curvature`).

        Parameters:
            image: Source ext-FOV image.
            template_img: Composite body-disc template (pre-rotation).
            template_mask: Mask of the composite template.
            pivot_vu: Pivot ``(v, u)`` about which the template is rotated.
            max_offset_vu: Translation-search window in pixels.
            data_mask: Optional sensor mask for the bi-directional NCC.
            upsample_factor: FFT upsample factor of the full pyramids.
            max_rotation_deg: Largest rotation magnitude searched, in degrees.
            consistency_tol: Pyramid consistency tolerance of the full pyramids.

        Returns:
            ``(best_theta_rad, best_ncc_result, sigma_theta_rad)``: the refined
            rotation, the full pyramid's result at it (see
            :func:`~spindoctor.support.correlate.navigate_with_pyramid_kpeaks`), and
            the rotation uncertainty in radians, or ``None`` when the angle was not
            measured.
        """
        pyramid_inputs: dict[str, Any] = {
            'image': image,
            'template_img': template_img,
            'template_mask': template_mask,
            'pivot_vu': pivot_vu,
            'max_offset_vu': max_offset_vu,
            'data_mask': data_mask,
            'upsample_factor': upsample_factor,
            'consistency_tol': consistency_tol,
        }
        unrotated_result = self._ncc_at_rotation(
            theta_rad=0.0, use_gradient='auto', **pyramid_inputs
        )
        use_gradient = bool(unrotated_result['used_gradient'])
        max_rotation_rad = math.radians(max_rotation_deg)
        surfaces_at = {
            scale: _rotation_surfaces(
                image=image,
                template_img=template_img,
                template_mask=template_mask,
                data_mask=data_mask,
                pivot_vu=pivot_vu,
                use_gradient=use_gradient,
                scale=scale,
            )
            for scale in {_ROTATION_SCAN_SCALE, *_ROTATION_REFINE_SCALES}
        }
        pose = _scan_rotations(
            surfaces_at[_ROTATION_SCAN_SCALE],
            np.linspace(-max_rotation_rad, max_rotation_rad, _ROTATION_SCAN_SAMPLES),
            max_offset_vu,
        )
        scan_step_deg = 2.0 * max_rotation_deg / (_ROTATION_SCAN_SAMPLES - 1)
        bounds_deg = (-max_rotation_deg, max_rotation_deg)
        self.logger.debug(
            'Rotation scan (%s mode, %d angles across +-%.2f deg): best %+.4f deg, '
            'NCC %.5f at (%.1f, %.1f) px',
            'gradient' if use_gradient else 'raw',
            _ROTATION_SCAN_SAMPLES,
            max_rotation_deg,
            math.degrees(pose.theta_rad),
            pose.ncc,
            pose.shift_vu[0],
            pose.shift_vu[1],
        )
        for index, scale in enumerate(_ROTATION_REFINE_SCALES):
            if index == 1:
                coarse_deg = math.degrees(pose.theta_rad)
                bounds_deg = (
                    max(-max_rotation_deg, coarse_deg - scan_step_deg),
                    min(max_rotation_deg, coarse_deg + scan_step_deg),
                )
            pose = _refine_pose(
                surfaces_at[scale],
                pose,
                bounds_deg=bounds_deg,
                max_offset_vu=max_offset_vu,
                step_deg=_ROTATION_REFINE_STEP_DEG[scale],
            )
            self.logger.debug(
                'Rotation refined at scale %d: %+.4f deg, NCC %.6f at (%.3f, %.3f) px',
                scale,
                math.degrees(pose.theta_rad),
                pose.ncc,
                pose.shift_vu[0],
                pose.shift_vu[1],
            )
        sigma_theta_rad = _rotation_sigma_from_curvature(
            surfaces_at[_ROTATION_REFINE_SCALES[-1]], pose, max_rotation_rad
        )
        del surfaces_at  # the shrunk and gradient surfaces are not needed past here
        ncc_result = self._ncc_at_rotation(
            theta_rad=pose.theta_rad, use_gradient=use_gradient, **pyramid_inputs
        )
        self.logger.info(
            'Rotation search winner: %+.4f deg, NCC %.5f, quality %.3f, sigma_theta %s deg',
            math.degrees(pose.theta_rad),
            pose.ncc,
            float(ncc_result['quality']),
            f'{math.degrees(sigma_theta_rad):.4f}' if sigma_theta_rad is not None else 'inf',
        )
        return pose.theta_rad, ncc_result, sigma_theta_rad

    def _ncc_at_rotation(
        self,
        *,
        image: NDArrayFloatType,
        template_img: NDArrayFloatType,
        template_mask: NDArrayBoolType,
        pivot_vu: tuple[float, float],
        theta_rad: float,
        max_offset_vu: tuple[int, int],
        data_mask: NDArrayBoolType | None,
        upsample_factor: int,
        consistency_tol: float,
        use_gradient: bool | Literal['auto'],
    ) -> dict[str, Any]:
        """Rotate the template about ``pivot_vu`` and run a single NCC pyramid.

        Parameters:
            image: Source ext-FOV image.
            template_img: Composite body-disc template (pre-rotation).
            template_mask: Mask of the composite template.
            pivot_vu: Pivot ``(v, u)`` about which the template is
                rotated before correlation.
            theta_rad: Rotation angle (radians) to apply.
            max_offset_vu: Translation-search window in pixels.
            data_mask: Optional sensor mask threaded into the pyramid.
            upsample_factor: FFT upsample factor.
            consistency_tol: Pyramid consistency tolerance.
            use_gradient: The correlation mode, or ``'auto'`` to run both and keep the
                better.

        Returns:
            The raw dict returned by
            :func:`spindoctor.support.correlate.navigate_with_pyramid_kpeaks`
            (offset, covariance, quality, consistency, top-K peaks,
            spurious / at-edge flags, gradient-mode tag).
        """
        rotated_img, rotated_mask = _rotate_template(
            template_img,
            template_mask,
            pivot_vu=pivot_vu,
            theta_rad=theta_rad,
        )
        return navigate_with_pyramid_kpeaks(
            image=image,
            model=rotated_img,
            mask=rotated_mask,
            upsample_factor=upsample_factor,
            consistency_tol=consistency_tol,
            max_offset_vu=max_offset_vu,
            data_mask=data_mask,
            use_gradient=use_gradient,
            prior_overruled_is_spurious=True,
            refine_lowpass_sigma_px=self.tuning.refine_lowpass_sigma_px,
            final_refinement=_FINAL_REFINEMENT,
            outside_light=self._outside_light_probe(),
            localization_uncertainty_scale=self.tuning.localization_uncertainty_scale,
            logger=self.logger,
        )


class _DiscConfidenceContext:
    """Adapter binding ``BodyDiscDiagnostics`` plus ``at_edge`` / ``spurious``.

    The shared :func:`evaluate_sigmoid_combination` helper accepts any
    object whose attributes match the spec's term names.  ``at_edge`` and
    ``spurious`` are not part of ``BodyDiscDiagnostics`` (they live on
    ``NavTechniqueResult``) so this small adapter exposes both alongside
    the diagnostic fields the spec consumes.
    """

    def __init__(self, *, at_edge: bool, spurious: bool, diagnostics: BodyDiscDiagnostics) -> None:
        self.at_edge = at_edge
        self.spurious = spurious
        self.ncc_peak = diagnostics.ncc_peak
        self.peak_to_runner_up_ratio = diagnostics.peak_to_runner_up_ratio
        self.consistency_px = diagnostics.consistency_px
        self.consistency_ratio = diagnostics.consistency_ratio
        self.used_gradient = diagnostics.used_gradient
        self.body_count = float(diagnostics.body_count)
