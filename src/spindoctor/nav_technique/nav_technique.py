"""NavTechnique base class for the autonomous-navigation pipeline.

Concrete subclasses self-register via ``__init_subclass__`` and the
orchestrator iterates the registry.  Every concrete technique is safe to
instantiate per-image without depending on prior runs;
``__init_subclass__`` only records a class reference -- no instances are
constructed at import time.
"""

from __future__ import annotations

import dataclasses
import fnmatch
import math
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar, Literal, cast

import numpy as np

from spindoctor.feature.feature import NavFeature
from spindoctor.feature.feature_type import NavFeatureType
from spindoctor.nav_technique.confidence import ConfidenceBreakdown, ConfidenceSpec
from spindoctor.nav_technique.diagnostics import NavTechniqueDiagnostics
from spindoctor.nav_technique.feasibility import NavFeasibilityReport
from spindoctor.nav_technique.technique_result import NavTechniqueResult
from spindoctor.support.constants import PIXEL_CENTER_TO_CORNER_PX
from spindoctor.support.nav_base import NavBase
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType, NDArrayIntType

if TYPE_CHECKING:  # pragma: no cover - typing-only import
    from spindoctor.nav_orchestrator.nav_context import NavContext

__all__ = [
    'ROTATION_UNOBSERVABLE_VARIANCE',
    'NavTechnique',
    'abstained_motion_at',
    'add_model_error_floor',
    'add_size_scaled_model_error',
    'boresight_extfov_vu',
    'convert_abstained_shift',
    'edge_offset_angle_variance',
    'embed_rotation_unobservable',
    'filter_technique_names',
    'log_confidence_breakdown',
    'offset_about_boresight',
    'outline_angle_variance_ratio',
    'read_at_offset',
    'refuse_rotation_at_limit',
    'reported_position_vu',
    'rotation_pivot_distance_px',
    'rotation_unobservable_sigma_rad',
    'search_window_for_obs',
    'shift_about_pivot',
    'technique_tier',
]


ROTATION_UNOBSERVABLE_VARIANCE: float = 1.0e15
"""Finite sentinel used as the rotation-axis variance when a technique
provides no rotation evidence (centroid-based fits, single-star matches,
template NCC without an outer rotation search).

The pseudoinverse used by the ensemble combine maps this huge variance to
a near-zero information contribution in the rotation direction, so the
technique contributes no rotation constraint to the precision-weighted
merge.  A literal ``+inf`` would break covariance validation
(``np.linalg.eigvalsh`` returns NaN for non-finite matrices), so this
finite sentinel is preferred.
"""


def embed_rotation_unobservable(cov_2x2: NDArrayFloatType) -> NDArrayFloatType:
    """Promote a 2x2 translation covariance to a 3x3 with rotation unobservable.

    The third diagonal carries :data:`ROTATION_UNOBSERVABLE_VARIANCE`; the
    cross-covariance entries are zero.  The ensemble's pseudo-inverse
    combine treats the rotation eigenvalue as null on input from this
    technique, so the rotation direction is ignored when fusing with
    rotation-aware techniques.

    Parameters:
        cov_2x2: 2x2 translation covariance.

    Returns:
        ``(3, 3)`` covariance matrix with the original 2x2 in the
        top-left block and the rotation-unobservable sentinel on the
        bottom-right diagonal.

    Raises:
        ValueError: if ``cov_2x2`` is not a 2x2 ndarray.
    """
    arr = np.asarray(cov_2x2, dtype=np.float64)
    if arr.ndim != 2 or arr.shape != (2, 2):
        raise ValueError(f'cov_2x2 must be a (2, 2) array; got shape {arr.shape}')
    out = np.zeros((3, 3), dtype=np.float64)
    out[:2, :2] = arr
    out[2, 2] = ROTATION_UNOBSERVABLE_VARIANCE
    return cast(NDArrayFloatType, out)


def rotation_unobservable_sigma_rad() -> float:
    """Return the rotation sigma corresponding to the unobservable sentinel.

    Convenience for techniques that report ``sigma_rotation_rad`` on
    their :class:`NavTechniqueResult` when rotation is unconstrained.

    Returns:
        ``sqrt(ROTATION_UNOBSERVABLE_VARIANCE)`` (radians, as a float).
    """
    return float(math.sqrt(ROTATION_UNOBSERVABLE_VARIANCE))


def search_window_for_obs(context: NavContext) -> tuple[int, int]:
    """Return the ``(margin_v, margin_u)`` extfov margin from the obs.

    Every translation-fit technique reads the per-instrument extfov
    margin from ``context.obs.extfov_margin_vu`` to bound its at-edge
    detection.  Centralizing the read in one helper keeps the convention
    uniform: a test obs stand-in that omits the attribute surfaces an
    ``AttributeError`` rather than silently falling through to a
    fabricated default.
    """
    margin = context.obs.extfov_margin_vu  # type: ignore[attr-defined]
    return (int(margin[0]), int(margin[1]))


def reported_position_vu(
    position_vu: tuple[float, float], margin_vu: tuple[int, int]
) -> tuple[float, float]:
    """Return a technique's working position in the form a person reads.

    A technique works in the extended frame, pixel-centric, because that is
    what it measures the padded image array in.  A position stated to a person
    is in the nominal (unpadded) frame, pixel-corner, which is the form that
    compares directly against a scene file, an image viewer, or another
    program's output.  A position inside the extended-FOV margin comes back
    negative, which is where it is.

    Parameters:
        position_vu: ``(v, u)`` in the extended frame, pixel-centric.
        margin_vu: ``(margin_v, margin_u)`` extended-FOV margin in whole
            pixels of padding.

    Returns:
        ``(v, u)`` in the nominal frame, pixel-corner.
    """
    return (
        position_vu[0] + PIXEL_CENTER_TO_CORNER_PX - margin_vu[0],
        position_vu[1] + PIXEL_CENTER_TO_CORNER_PX - margin_vu[1],
    )


def boresight_extfov_vu(context: NavContext) -> tuple[float, float]:
    """Return the boresight in the frame a technique works in.

    The boresight is the observation's ``boresight_vu``, the image position of the
    camera's optical axis, which is stated in the nominal frame, pixel corner.  A
    technique works in the extended frame, pixel centric, so this adds the margin and
    takes off half a pixel.

    Parameters:
        context: Per-image NavContext.

    Returns:
        The boresight ``(v, u)`` in the extended frame, pixel centric.
    """
    boresight = context.obs.boresight_vu  # type: ignore[attr-defined]
    margin_v, margin_u = search_window_for_obs(context)
    return (
        float(boresight[0]) - PIXEL_CENTER_TO_CORNER_PX + margin_v,
        float(boresight[1]) - PIXEL_CENTER_TO_CORNER_PX + margin_u,
    )


def read_at_offset(
    vs: NDArrayIntType,
    us: NDArrayIntType,
    read_mask_ext: NDArrayBoolType,
    offset_vu: tuple[float, float],
) -> NDArrayBoolType:
    """Return which predicted pixels land on a read pixel once moved by an offset.

    A correlation reads only sensor pixels, so a template pixel that the measured
    offset puts on an unread pixel took no part in the measured shift.  The offset is
    rounded to whole pixels, and a pixel moved off the array is unread.

    Parameters:
        vs: Row indices of the predicted pixels, extended frame.
        us: Column indices of the predicted pixels, the same length as ``vs``.
        read_mask_ext: ``True`` where a sensor pixel was read, extended frame.
        offset_vu: The measured offset ``(dv, du)``; a predicted pixel ``(v, u)`` is seen
            at ``(v + dv, u + du)``.

    Returns:
        A boolean array the length of ``vs``, ``True`` where the moved pixel is read.
    """
    moved_v = np.asarray(vs) + round(offset_vu[0])
    moved_u = np.asarray(us) + round(offset_vu[1])
    h, w = read_mask_ext.shape
    read: NDArrayBoolType = (moved_v >= 0) & (moved_v < h) & (moved_u >= 0) & (moved_u < w)
    read[read] = read_mask_ext[moved_v[read], moved_u[read]]
    return read


def _rotation_matrix(rotation_rad: float) -> NDArrayFloatType:
    """Return the ``(v, u)`` rotation matrix for an angle from ``+v`` toward ``+u``."""
    cos_t = math.cos(rotation_rad)
    sin_t = math.sin(rotation_rad)
    return np.array([[cos_t, -sin_t], [sin_t, cos_t]], np.float64)


def shift_about_pivot(
    shift_vu: tuple[float, float],
    rotation_rad: float,
    *,
    from_pivot_vu: tuple[float, float],
    to_pivot_vu: tuple[float, float],
) -> tuple[float, float]:
    """Restate a turn-then-shift motion about a different pivot.

    A motion that turns a point ``x`` by ``R`` about ``P`` and then shifts it by ``s``
    takes it to ``R (x - P) + P + s``.  The same motion turns about ``Q`` and then
    shifts by ``s + (I - R) (P - Q)``.  The angle is the same for every pivot; only the
    shift depends on it.

    Parameters:
        shift_vu: The shift ``s`` that follows the turn about ``from_pivot_vu``.
        rotation_rad: The angle of ``R`` in radians, from ``+v`` toward ``+u``.
        from_pivot_vu: The pivot ``P`` that ``shift_vu`` is stated about.
        to_pivot_vu: The pivot ``Q`` to state the shift about.

    Returns:
        The shift that follows the same turn about ``to_pivot_vu``.
    """
    rotation = _rotation_matrix(rotation_rad)
    lever = np.asarray(from_pivot_vu, np.float64) - np.asarray(to_pivot_vu, np.float64)
    shift = np.asarray(shift_vu, np.float64) + (np.eye(2) - rotation) @ lever
    return (float(shift[0]), float(shift[1]))


def abstained_motion_at(
    shift_vu: tuple[float, float],
    covariance: NDArrayFloatType,
    *,
    rotation_rad: float,
    pivot_vu: tuple[float, float],
    point_vu: tuple[float, float],
) -> tuple[tuple[float, float], NDArrayFloatType]:
    """Restate a turn-then-shift fit as the motion of one point, with the angle left out.

    A fit that turns by ``R`` about ``P`` and then shifts by ``s`` moves the point ``Q``
    by ``s + (I - R) (P - Q)`` (:func:`shift_about_pivot`).  That motion is what a
    technique reports when it leaves the angle out: an edge fit whose outline a turn
    barely moves cannot tell the turn from a shift, but it measures how far a point
    moved whose motion a turn does not change, such as the center of a round body.
    The motion's covariance carries the fit's ``(3, 3)`` covariance through the same
    relation, and the returned ``(3, 3)`` holds it in the shift block with the angle
    unobservable (:func:`embed_rotation_unobservable`).

    Parameters:
        shift_vu: The shift ``s`` the fit found after its turn about ``pivot_vu``.
        covariance: The fit's ``(3, 3)`` covariance of ``(s_v, s_u, theta)``.
        rotation_rad: The fitted angle in radians, from ``+v`` toward ``+u``.
        pivot_vu: The pivot ``P`` the fit turned about.
        point_vu: The point ``Q`` whose motion is reported.

    Returns:
        The motion of ``point_vu`` and its ``(3, 3)`` covariance with the angle
        unobservable.

    Raises:
        ValueError: if ``covariance`` is not ``(3, 3)``.
    """
    cov = np.asarray(covariance, np.float64)
    if cov.shape != (3, 3):
        raise ValueError(f'covariance must be a (3, 3) array; got shape {cov.shape}')
    motion = shift_about_pivot(shift_vu, rotation_rad, from_pivot_vu=pivot_vu, to_pivot_vu=point_vu)
    lever = np.asarray(pivot_vu, np.float64) - np.asarray(point_vu, np.float64)
    cos_t = math.cos(rotation_rad)
    sin_t = math.sin(rotation_rad)
    d_rotation = np.array([[-sin_t, -cos_t], [cos_t, -sin_t]], np.float64)
    jacobian = np.zeros((2, 3), np.float64)
    jacobian[:, :2] = np.eye(2)
    jacobian[:, 2] = -d_rotation @ lever
    motion_covariance = jacobian @ cov @ jacobian.T
    motion_covariance = 0.5 * (motion_covariance + motion_covariance.T)
    return motion, embed_rotation_unobservable(motion_covariance)


def offset_about_boresight(
    shift_vu: tuple[float, float],
    covariance: NDArrayFloatType,
    *,
    rotation_rad: float,
    pivot_vu: tuple[float, float],
    boresight_vu: tuple[float, float],
) -> tuple[tuple[float, float], NDArrayFloatType]:
    """Convert a rotation fit's shift about its own pivot to the boresight convention.

    A fit that turns by ``R`` about its pivot ``P`` and then shifts by ``s`` places a
    point predicted at ``x`` at ``R (x - P) + P + s``.  The reported offset ``d`` is the
    shift that comes first, with the turn about the boresight ``B`` after it, so ``x`` is
    found at ``B + R (x - B + d)``.  Equating the two gives
    ``d = R^T (s - (R - I) L)`` with ``L = P - B``, which is ``R^T`` applied to the shift
    :func:`shift_about_pivot` states about ``B``.  With no rotation, ``d = s`` whatever
    the pivot.

    The covariance of ``(s_v, s_u, theta)`` about ``P`` is carried through the same
    relation's Jacobian.  When the angle's variance is the unobservable sentinel
    (:data:`ROTATION_UNOBSERVABLE_VARIANCE` or more), the angle has no measured
    uncertainty to carry, so the shift block is only turned by ``R^T`` and the angle's
    entries are kept.

    Parameters:
        shift_vu: The shift ``s`` the fit found after its turn about ``pivot_vu``.
        covariance: The ``(3, 3)`` covariance of ``(s_v, s_u, theta)``.
        rotation_rad: The fitted angle in radians, from ``+v`` toward ``+u``.
        pivot_vu: The pivot ``P`` the fit turned about.
        boresight_vu: The boresight ``B``, in the same frame as ``pivot_vu``.

    Returns:
        The offset ``d`` about the boresight and its ``(3, 3)`` covariance.

    Raises:
        ValueError: if ``covariance`` is not ``(3, 3)``.
    """
    cov = np.asarray(covariance, np.float64)
    if cov.shape != (3, 3):
        raise ValueError(f'covariance must be a (3, 3) array; got shape {cov.shape}')
    rotation = _rotation_matrix(rotation_rad)
    lever = np.asarray(pivot_vu, np.float64) - np.asarray(boresight_vu, np.float64)
    shift = np.asarray(shift_vu, np.float64)
    offset = rotation.T @ (shift - (rotation - np.eye(2)) @ lever)
    jacobian = np.eye(3, dtype=np.float64)
    jacobian[:2, :2] = rotation.T
    if cov[2, 2] < ROTATION_UNOBSERVABLE_VARIANCE:
        # d = R^T (s + L) - L, so the angle's column is dR^T/dtheta (s + L).
        cos_t = math.cos(rotation_rad)
        sin_t = math.sin(rotation_rad)
        d_rotation_t = np.array([[-sin_t, cos_t], [-cos_t, -sin_t]], np.float64)
        jacobian[:2, 2] = d_rotation_t @ (shift + lever)
    return (
        (float(offset[0]), float(offset[1])),
        cast(NDArrayFloatType, jacobian @ cov @ jacobian.T),
    )


def convert_abstained_shift(
    result: NavTechniqueResult,
    rotation_rad: float,
    boresight_vu: tuple[float, float],
    *,
    rotation_variance: float,
) -> NavTechniqueResult:
    """Convert a result that did not fit an angle to the boresight convention.

    A technique that cannot measure a roll measures how far its own feature moved, at
    its ``abstained_pivot_vu``.  Under a roll by ``R`` that point moves by the shift
    ``s`` the technique reports, and the feature turns about it, so the result is the
    turn-then-shift motion about that pivot and :func:`offset_about_boresight` converts
    it with the angle agreed on by the solvers.  The angle's own uncertainty moves the
    converted offset by the pivot's distance from the boresight times the angle, so
    ``rotation_variance`` is carried into the shift covariance along with the shift's
    own.  The result keeps its own angle, ``0.0``, and its unobservable rotation
    variance; only the shift and its covariance change.  A result whose
    ``abstained_pivot_vu`` is ``None`` is returned as it is.

    Parameters:
        result: A technique result.
        rotation_rad: The angle to convert with, in radians: the one pass 1 agreed on,
            or ``0.0`` when no technique measured one.
        boresight_vu: The boresight, extended frame, pixel centric.
        rotation_variance: The variance of ``rotation_rad`` in square radians: the
            agreed angle's, or the square of the camera's ``max_rotation_deg`` converted
            to radians when no technique measured one.

    Returns:
        The converted result, or ``result`` itself.
    """
    if result.abstained_pivot_vu is None:
        return result
    covariance = np.zeros((3, 3), np.float64)
    covariance[:2, :2] = np.asarray(result.covariance_px2, np.float64)[:2, :2]
    covariance[2, 2] = rotation_variance
    offset, converted = offset_about_boresight(
        result.offset_px,
        covariance,
        rotation_rad=rotation_rad,
        pivot_vu=result.abstained_pivot_vu,
        boresight_vu=boresight_vu,
    )
    shift_covariance = 0.5 * (converted[:2, :2] + converted[:2, :2].T)
    return dataclasses.replace(
        result,
        offset_px=offset,
        covariance_px2=embed_rotation_unobservable(shift_covariance),
    )


def refuse_rotation_at_limit(
    result: NavTechniqueResult, max_rotation_deg: float
) -> NavTechniqueResult:
    """Report a result whose fitted angle reached the camera's limit as spurious.

    A fit that ends at ``max_rotation_deg`` or beyond did not find a roll inside the
    range the camera allows, so its result is a failed fit: ``spurious`` with zero
    confidence.  The ensemble drops spurious results, so such an angle never reaches
    the combine.

    Parameters:
        result: A technique result.
        max_rotation_deg: The camera's ``max_rotation_deg``.

    Returns:
        The result marked spurious, or ``result`` itself when it has no angle or its
        angle is inside the limit.
    """
    if result.rotation_rad is None or abs(result.rotation_rad) < math.radians(max_rotation_deg):
        return result
    return dataclasses.replace(result, spurious=True, confidence=0.0)


def rotation_pivot_distance_px(
    pivot_vu: tuple[float, float], image_shape_vu: tuple[int, int]
) -> float:
    """Return the rotation-pivot's distance from the image center.

    Used by 3-DoF DT-fit techniques to convert the LM rotation step into a
    pixel-equivalent value for the convergence test.

    Parameters:
        pivot_vu: Pivot coordinates ``(v, u)`` in image pixels.
        image_shape_vu: Image shape ``(height, width)`` in V/U pixels.

    Returns:
        Euclidean distance from ``pivot_vu`` to the image center, floored
        at ``1.0`` so a pivot landing exactly on the image center still
        yields a non-zero convergence threshold.
    """
    center_v = float(image_shape_vu[0]) / 2.0
    center_u = float(image_shape_vu[1]) / 2.0
    dist = math.hypot(float(pivot_vu[0]) - center_v, float(pivot_vu[1]) - center_u)
    return max(dist, 1.0)


def outline_angle_variance_ratio(
    vertices_vu: NDArrayFloatType,
    normals_vu: NDArrayFloatType,
    weights: NDArrayFloatType,
    pivot_vu: tuple[float, float],
) -> float:
    """Return how much less precisely an outline fixes a turn than a shift.

    An edge fit measures each vertex's motion along its normal.  A shift ``(dv, du)``
    moves a vertex along its normal ``n`` by ``n . (dv, du)``, and a small turn by
    ``theta`` about the pivot moves it by ``theta n . perp(x - P)``.  From those motions
    and the vertices' weights, the fit's information matrix in shift and angle is
    formed, and its inverse is the shape of the fit's covariance.  The ratio of that
    inverse's angle variance to the mean of the two shift variances with the angle held
    fixed is returned: multiplied by a shift variance in square pixels, it gives the
    angle variance in square radians that the same outline carries.  The shift
    variances are taken with the angle fixed because the residual they scale is a
    shift-sized misplacement of each vertex.  The marginal shift variances would
    include the trade between the shift and the turn, and on an outline whose turn a
    shift nearly reproduces, such as an arc of a circle turned about a point off its
    center, both variances grow together and their ratio stays small however poorly
    the angle is fixed.  The ratio depends only on the outline's geometry and the
    relative weights.  An outline that a turn barely moves, such as a circle about its
    own center, gives a large ratio.

    Parameters:
        vertices_vu: ``(N, 2)`` vertex positions in pixels.
        normals_vu: ``(N, 2)`` unit normals.
        weights: ``(N,)`` relative vertex weights.
        pivot_vu: The pivot ``P`` of the turn.

    Returns:
        The ratio in square radians per square pixel, or ``inf`` when the outline does
        not fix both shift components and the angle.
    """
    lever = np.asarray(vertices_vu, np.float64) - np.asarray(pivot_vu, np.float64)
    normals = np.asarray(normals_vu, np.float64)
    turn_motion = normals[:, 1] * lever[:, 0] - normals[:, 0] * lever[:, 1]
    jacobian = np.column_stack([normals[:, 0], normals[:, 1], turn_motion])
    information = jacobian.T @ (np.asarray(weights, np.float64)[:, None] * jacobian)
    eigenvalues = np.linalg.eigvalsh(information)
    if not eigenvalues[-1] > 0.0 or eigenvalues[0] <= 1e-12 * eigenvalues[-1]:
        return math.inf
    shape = np.linalg.inv(information)
    fixed_angle_shift = np.linalg.inv(information[:2, :2])
    fixed_angle_shift_variance = 0.5 * float(fixed_angle_shift[0, 0] + fixed_angle_shift[1, 1])
    return float(shape[2, 2]) / fixed_angle_shift_variance


def edge_offset_angle_variance(
    vertices_vu: NDArrayFloatType,
    normals_vu: NDArrayFloatType,
    weights: NDArrayFloatType,
    pivot_vu: tuple[float, float],
    *,
    edge_offset_px: float,
) -> float:
    """Return the angle variance an outline's edge offset adds to an edge fit's own.

    An edge fit's covariance counts each vertex's misplacement as independent, but the
    offset between a predicted outline and the image edge runs coherently along it, so
    it does not average down over vertices.  The fit's unweighted RMS edge residual
    measures that offset on each frame.  It is turned into an angle by the outline's
    angle-to-shift variance ratio (:func:`outline_angle_variance_ratio`): the result is
    the variance of the turn that moves the outline as far as a shift by the residual
    would.

    Parameters:
        vertices_vu: ``(N, 2)`` vertex positions in pixels.
        normals_vu: ``(N, 2)`` unit normals.
        weights: ``(N,)`` the fit's final vertex weights.
        pivot_vu: The pivot the fit turned about.
        edge_offset_px: The fit's unweighted RMS edge residual in pixels.

    Returns:
        The variance in square radians, or ``inf`` when the outline does not fix the
        angle or the residual is not finite.
    """
    ratio = outline_angle_variance_ratio(vertices_vu, normals_vu, weights, pivot_vu)
    if not (math.isfinite(ratio) and math.isfinite(edge_offset_px)):
        return math.inf
    return ratio * edge_offset_px * edge_offset_px


def log_confidence_breakdown(
    logger: Any, breakdown: ConfidenceBreakdown, *, low_threshold: float = 0.1
) -> None:
    """Emit a human-readable per-term explanation of a confidence value.

    Always logs the breakdown at DEBUG.  When the confidence falls below
    ``low_threshold`` the breakdown is *also* emitted at INFO so an
    operator running at the default INFO level sees why a fit reported
    near-zero confidence (typically: a single un-divided term has driven
    the sigmoid argument to a large negative value).

    Parameters:
        logger: A pdslogger compatible with ``info(...)`` / ``debug(...)``.
        breakdown: The :class:`ConfidenceBreakdown` returned by
            ``evaluate_sigmoid_combination(..., return_breakdown=True)``.
        low_threshold: Confidence at or below this value triggers the
            promotion from DEBUG to INFO.
    """
    summary_fmt = 'Confidence breakdown: alpha0=%.3f, sigmoid_arg=%.3f -> confidence=%.4f%s'
    summary_args = (
        breakdown.alpha0,
        breakdown.sigmoid_arg,
        breakdown.confidence,
        ' (hard_cap applied)' if breakdown.hard_cap_applied else '',
    )
    term_fmt = '  term %r: raw=%.4g, normalized=%.4g, alpha=%+.3f -> contribution=%+.4g'
    if breakdown.hard_zero is not None:
        logger.debug(summary_fmt, *summary_args)
        for term in breakdown.terms:
            logger.debug(
                term_fmt,
                term.feature,
                term.raw,
                term.normalized,
                term.alpha,
                term.contribution,
            )
        logger.info('Confidence forced to 0 by hard_zero_if[%r]=True', breakdown.hard_zero)
        return
    logger.debug(summary_fmt, *summary_args)
    for term in breakdown.terms:
        logger.debug(
            term_fmt,
            term.feature,
            term.raw,
            term.normalized,
            term.alpha,
            term.contribution,
        )
    if breakdown.confidence <= low_threshold:
        logger.info(summary_fmt, *summary_args)
        for term in breakdown.terms:
            logger.info(
                term_fmt,
                term.feature,
                term.raw,
                term.normalized,
                term.alpha,
                term.contribution,
            )


class NavTechnique(NavBase, ABC):
    """Abstract base for autonomous-navigation techniques.

    Concrete subclasses self-register via ``__init_subclass__``.  The
    orchestrator iterates ``NavTechnique._registry`` to discover the
    techniques it should run.  Subclasses must override the class
    attributes ``name``, ``accepts_feature_types``, and (when relevant)
    ``requires_prior``.
    """

    _registry: ClassVar[list[type[NavTechnique]]] = []
    _abstract: ClassVar[bool] = True

    #: Human-readable technique name; used as the registry key.
    name: ClassVar[str] = ''
    #: Frozen set of feature types this technique consumes.  The
    #: orchestrator skips invocation when no input feature has a
    #: matching type.
    accepts_feature_types: ClassVar[frozenset[NavFeatureType]] = frozenset()
    #: If ``True``, this technique requires a prior offset on
    #: ``NavContext`` and is run only on pass 2.
    requires_prior: ClassVar[bool] = False
    #: Technique tier consumed by the ensemble.  ``'primary'``
    #: techniques always vote; ``'fallback'`` techniques are dropped
    #: when any non-spurious primary result exists for the same source
    #: body (matched by body name extracted from ``feature_id``).  The
    #: classic example is ``BodyTerminatorNav`` (fallback) being
    #: superseded by a non-spurious ``BodyLimbNav`` or
    #: ``BodyDiscCorrelateNav`` result on the same body -- limb / disc
    #: are geometric features whose failure modes are visibility-
    #: driven, while the terminator is a photometric feature that can
    #: mis-converge on textured surfaces with no per-technique signal
    #: to detect the failure.
    tier: ClassVar[Literal['primary', 'fallback']] = 'primary'
    #: If ``True``, this fallback technique still runs even when a
    #: non-spurious primary already covers its source body, so its
    #: pose-free estimate reaches the ensemble as an independent
    #: cross-check.  The ensemble still supersedes it in the fuse
    #: (``_drop_superseded_fallbacks``); only the body-witness veto reads
    #: it, to catch a geometric technique that locked onto a wrong shape.
    #: Ignored for primary-tier techniques, which always run.
    runs_as_witness: ClassVar[bool] = False
    #: Confidence-formula spec consumed by ``evaluate_sigmoid_combination``.
    #: Parsed from the technique's block in ``config_300_navigation_techniques.yaml``
    #: and assigned each time a configuration is installed.  ``None`` for
    #: techniques that opt out of the autonomous registry (e.g.
    #: ``NavTechniqueManual``) and for techniques defined outside the
    #: package, whose spec their own code sets.
    confidence_spec: ClassVar[ConfidenceSpec | None] = None
    #: The frozen schema dataclass of the technique's tuning keys.  Every
    #: technique the package ships declares it: the loader parses the
    #: ``tuning`` mapping of the technique's block into it, and the block sits
    #: under the technique's snake_case key
    #: (:func:`~spindoctor.nav_technique.confidence_config.technique_config_key`).
    Tuning: ClassVar[type]
    #: The technique's tuning, an instance of ``Tuning`` assigned each time a
    #: configuration is installed.  Each technique declares this attribute's
    #: type as its own ``Tuning``, so its reads are checked.
    tuning: ClassVar[Any]
    #: Names of every attribute the technique's confidence spec may read
    #: (diagnostics fields plus side-channel flags such as ``at_edge``).
    #: The loader refuses a technique block whose terms or ``hard_zero_if``
    #: name anything outside this set
    #: (:class:`~spindoctor.nav_technique.confidence_config.TechniqueBlock`).
    confidence_attributes: ClassVar[frozenset[str]] = frozenset()

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Auto-register concrete subclasses.

        Raises:
            TypeError: If a concrete technique does not declare ``Tuning``, since the
                configuration loader could not then parse its block.
        """
        super().__init_subclass__(**kwargs)
        if not cls.__dict__.get('_abstract', False):
            if not hasattr(cls, 'Tuning'):
                raise TypeError(
                    f'{cls.__name__} is registered for autonomous navigation but does not '
                    'declare Tuning, the schema dataclass of its tuning keys'
                )
            NavTechnique._registry.append(cls)

    @abstractmethod
    def is_feasible(self, features: list[NavFeature]) -> NavFeasibilityReport:
        """Return whether this technique can run on the supplied features.

        ``is_feasible`` reads feature metadata only -- never pixels.  It is
        called *before* ``navigate`` and short-circuits work that has no
        chance of producing a useful result.

        Parameters:
            features: Full feature set after the reliability gate.  The
                technique filters to its accepted types internally.

        Returns:
            A ``NavFeasibilityReport`` whose ``feasible`` field tells the
            orchestrator whether to invoke ``navigate``.
        """

    @abstractmethod
    def navigate(self, features: list[NavFeature], context: NavContext) -> NavTechniqueResult:
        """Compute and return a single per-technique offset estimate.

        Parameters:
            features: Features filtered to this technique's accepted types
                (the orchestrator pre-filters; the technique need not
                re-filter unless an internal sub-check requires it).
            context: Per-image NavContext with image, masks, and shared
                derivatives.

        Returns:
            A ``NavTechniqueResult`` with offset, covariance, confidence,
            and per-technique diagnostics.
        """

    def _spurious_result(
        self,
        *,
        feature_ids: tuple[str, ...],
        diagnostics: NavTechniqueDiagnostics,
        fit_rotation: bool = False,
        source_bodies: frozenset[str] = frozenset(),
    ) -> NavTechniqueResult:
        """Return the canonical zero-confidence, spurious result.

        Encodes the shared "no usable information" shape every technique
        emits when it must hard-reject: zero offset, a finite-but-huge
        (effectively zero-information) covariance, ``confidence=0.0``,
        ``spurious=True``, ``at_edge=False``, and the rotation-unobservable
        sentinel embedded when ``fit_rotation`` is set.

        Parameters:
            feature_ids: Feature ids consumed by the rejected attempt.
            diagnostics: The technique's typed diagnostics dataclass.
            fit_rotation: When True the covariance is ``(3, 3)`` with the
                rotation-unobservable sentinel and the rotation fields are
                populated; otherwise the covariance is ``(2, 2)`` and both
                rotation fields are ``None``.
            source_bodies: Optional SPICE body names the attempt covered
                (body techniques pass these; ring / star techniques omit).

        Returns:
            A spurious :class:`NavTechniqueResult`.
        """
        cov_2x2 = 1e6 * np.eye(2, dtype=np.float64)
        cov = embed_rotation_unobservable(cov_2x2) if fit_rotation else cov_2x2
        return NavTechniqueResult(
            technique_name=self.name,
            feature_ids=feature_ids,
            offset_px=(0.0, 0.0),
            covariance_px2=cov,
            confidence=0.0,
            spurious=True,
            at_edge=False,
            diagnostics=diagnostics,
            rotation_rad=0.0 if fit_rotation else None,
            sigma_rotation_rad=(rotation_unobservable_sigma_rad() if fit_rotation else None),
            source_bodies=source_bodies,
        )

    def _offset_about_boresight(
        self,
        shift_vu: tuple[float, float],
        covariance: NDArrayFloatType,
        *,
        rotation_rad: float,
        pivot_vu: tuple[float, float],
        context: NavContext,
    ) -> tuple[tuple[float, float], NDArrayFloatType]:
        """Convert a rotation fit's shift to the boresight convention and log the result.

        Runs :func:`offset_about_boresight` with the context's boresight, in the
        extended frame, pixel centric.

        Parameters:
            shift_vu: The shift the fit found after its turn about ``pivot_vu``.
            covariance: The ``(3, 3)`` covariance of the shift and the angle.
            rotation_rad: The fitted angle in radians, from ``+v`` toward ``+u``.
            pivot_vu: The pivot the fit turned about, extended frame, pixel centric.
            context: Per-image NavContext.

        Returns:
            The offset about the boresight and its ``(3, 3)`` covariance.
        """
        boresight = boresight_extfov_vu(context)
        offset, converted = offset_about_boresight(
            shift_vu,
            covariance,
            rotation_rad=rotation_rad,
            pivot_vu=pivot_vu,
            boresight_vu=boresight,
        )
        # The offsets are differences; the pivot is a position, stated as a person
        # reads one.
        reported_pivot = reported_position_vu(pivot_vu, search_window_for_obs(context))
        self.logger.info(
            'Offset about the boresight (%.4f, %.4f) px: the fit turned about '
            '(%.2f, %.2f) and shifted (%.4f, %.4f) px',
            offset[0],
            offset[1],
            reported_pivot[0],
            reported_pivot[1],
            shift_vu[0],
            shift_vu[1],
        )
        return offset, converted


def add_model_error_floor(covariance: NDArrayFloatType, floor_px: float) -> NDArrayFloatType:
    """Return ``covariance`` with ``floor_px**2`` added to the translation diagonal.

    Shared by every technique that applies a model-error floor, so the quadrature-sum
    convention and its rationale live in one place.  Robust-fit and NCC covariances
    measure statistical precision only and under-report the model error the fit cannot
    see (silhouette mismatch, photometric error, template pivot), which would leave
    those results over-weighted in the ensemble.  Each such technique declares
    ``model_error_floor_px`` in its tuning.  The input is not mutated.

    Parameters:
        covariance: ``(2, 2)`` or ``(3, 3)`` covariance; only the leading two
            diagonal entries (the translation axes) are floored.
        floor_px: The floor in pixels; ``0.0`` returns the input unchanged.

    Returns:
        The floored covariance (a copy when ``floor_px > 0``).
    """
    if floor_px <= 0.0:
        return covariance
    out = covariance.copy()
    out[0, 0] += floor_px**2
    out[1, 1] += floor_px**2
    return out


def add_size_scaled_model_error(
    covariance: NDArrayFloatType,
    *,
    size_px: float,
    size_frac: float,
    floor_px: float,
) -> NDArrayFloatType:
    """Add a size-proportional silhouette error and an absolute floor in quadrature.

    Adds ``(size_frac * size_px)**2 + floor_px**2`` to the leading two
    (translation) diagonal entries.  The size term makes the reported sigma
    track body / template extent -- a large body's silhouette mismatch
    displaces the correlation peak by more pixels than a small body's -- so a
    single constant floor no longer has to cover the whole size range.  The
    input is not mutated; the localization-spread term is applied separately
    inside the correlator.

    Parameters:
        covariance: ``(2, 2)`` or ``(3, 3)`` covariance; only the translation
            diagonal is modified.
        size_px: Template extent in pixels (body diameter, ring radial span).
        size_frac: Silhouette-error fraction of ``size_px``.
        floor_px: Absolute floor in pixels.

    Returns:
        The inflated covariance (a copy when any term is positive).
    """
    extra = (size_frac * size_px) ** 2 + floor_px**2
    if extra <= 0.0:
        return covariance
    out = covariance.copy()
    out[0, 0] += extra
    out[1, 1] += extra
    return out


def technique_tier(technique_name: str) -> str:
    """Look up a registered technique's ``tier`` from the registry.

    Returns ``'primary'`` for an unregistered name so unknown techniques (test
    stubs, future plug-ins) are treated as primary by construction; an explicit
    ``tier='fallback'`` declaration is required to opt into the fallback-drop
    behavior.  Shared by the orchestrator's fallback pre-filter and the
    ensemble's fallback-supersession pass so the tier rule lives in one place.
    """
    for cls in NavTechnique._registry:
        if cls.name == technique_name:
            return cls.tier
    return 'primary'


def filter_technique_names(names: list[str], patterns: str | list[str]) -> list[str]:
    """Return ``names`` filtered by gitignore-style glob patterns.

    A leading ``!`` marks an exclusion pattern; otherwise the pattern is
    inclusion.  An exclusion-only pattern list implies an inclusion default
    of ``'*'``.

    Parameters:
        names: List of technique names (or any candidate strings).
        patterns: Single pattern or list of patterns.  Patterns matching
            shell-glob syntax (``*``, ``?``, ``[abc]``).  Leading ``!``
            means exclusion.

    Returns:
        Names that match at least one inclusion pattern and no exclusion
        patterns.

    Raises:
        ValueError: if an empty pattern list is supplied.
    """
    if isinstance(patterns, str):
        patterns = [patterns]
    if not patterns:
        raise ValueError('patterns must contain at least one entry')
    includes: list[str] = []
    excludes: list[str] = []
    for pat in patterns:
        if pat.startswith('!'):
            excludes.append(pat[1:])
        else:
            includes.append(pat)
    if not includes:
        # Pure-exclusion pattern list: implicit '*' include.
        includes = ['*']
    out: list[str] = []
    for name in names:
        if not any(fnmatch.fnmatch(name, p) for p in includes):
            continue
        if any(fnmatch.fnmatch(name, p) for p in excludes):
            continue
        out.append(name)
    return out
