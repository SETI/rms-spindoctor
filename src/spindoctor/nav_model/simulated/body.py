"""Simulated-body NavModel for mesh bodies.

The production ``NavModelBody`` navigates every ellipsoid body of a simulated frame over
a synthetic oops observation, so this model builds only for ``polyhedral_mesh`` bodies.
It renders a body from operator-supplied geometric parameters (center, axes,
rotation, lighting) rather than from SPICE.  Used by the simulated-image
GUI to compose synthetic test scenes; the rendered body becomes the features
that the standard pipeline navigates against.  A body whose lit
limb is long and precise enough emits a ``LIMB_ARC``, joined by a ``BODY_DISC``
when enough of the disc is lit and in view, and a body at appreciable phase emits a
``TERMINATOR_ARC``; both arcs are built by
:mod:`spindoctor.nav_model.simulated.body_arcs`, which describes how they match the
SPICE-backed ``NavModelBody``.
"""

from __future__ import annotations

import dataclasses
import math
from typing import TYPE_CHECKING, Any

import numpy as np

from spindoctor.annotation import Annotations
from spindoctor.config import Config
from spindoctor.feature.feature import NavFeature, NavReliabilityBreakdown
from spindoctor.feature.feature_type import NavFeatureType
from spindoctor.feature.flags import BodyDiscFlags
from spindoctor.feature.geometry import BodyDiscGeometry
from spindoctor.nav_model.body_shape import load_body_shape
from spindoctor.nav_model.nav_model import NavModel
from spindoctor.nav_model.nav_model_body import (
    BODY_DISC_MAX_OVERFLOW_FRACTION,
    BODY_DISC_MIN_VISIBLE_LIT_FRACTION,
    TITAN_BODY_NAME,
)
from spindoctor.nav_model.nav_model_body_base import BODY_BLOB_MIN_DIAMETER_PX, NavModelBodyBase
from spindoctor.nav_model.simulated.body_arcs import (
    BodyArcInputs,
    build_limb_arc_feature,
    build_terminator_arc_feature,
)
from spindoctor.nav_model.simulated.predicted_body import (
    PredictedBody,
    predicted_canvas_px,
    predicted_coverage,
    predicted_reach_px,
    render_predicted_body,
)
from spindoctor.obs import ObsSnapshotInst
from spindoctor.sim.scene.fields import value_or
from spindoctor.sim.scene.idealized import IdealizedBody, NavigatorScene, SceneSun
from spindoctor.sim.shared.body_view import BodyView, CameraProjection
from spindoctor.support.constants import PIXEL_CENTER_TO_CORNER_PX, containing_pixel
from spindoctor.support.filters import NavFilterKind, NavFilterSpec
from spindoctor.support.time import now_dt
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType

if TYPE_CHECKING:  # pragma: no cover - typing-only import
    from spindoctor.nav_orchestrator.nav_context import NavContext

__all__ = ['NavModelBodySimulated']

# The largest canvas, in pixels on a side, the silhouette-overflow count
# renders at full resolution.  A larger body is counted on a canvas
# downsampled by a whole factor and scaled back by its square, which keeps
# memory bounded at about 32 MB of float64 however large the body is.
_OVERFLOW_CANVAS_MAX_PX: int = 2048


def _silhouette_diameter_px(body_mask: NDArrayBoolType) -> float:
    """Return the longer pixel extent of a rendered body silhouette.

    Measures the bounding-box span of the lit silhouette in each axis and
    returns the larger of the two.  Returns ``0.0`` for an empty mask.
    """
    if not body_mask.any():
        return 0.0
    rows = np.any(body_mask, axis=1)
    cols = np.any(body_mask, axis=0)
    v_indices = np.where(rows)[0]
    u_indices = np.where(cols)[0]
    v_extent = float(v_indices[-1] - v_indices[0] + 1)
    u_extent = float(u_indices[-1] - u_indices[0] + 1)
    return max(v_extent, u_extent)


def _tight_bbox_extfov(
    body_mask: NDArrayBoolType,
    *,
    ext_margin_vu: tuple[int, int],
    extfov_shape: tuple[int, int],
    diameter_px: float,
) -> tuple[int, int, int, int]:
    """Return a tight extfov-coord bbox around a data-coord body silhouette.

    The bbox is the silhouette's bounding box inflated by a slop margin
    (so the body stays inside it under a modest pointing error) and
    clamped to the extfov shape.  Returns the full extfov frame when the
    mask is empty (a degenerate render the caller will not emit features
    for).

    Parameters:
        body_mask: Data-shape boolean silhouette mask.
        ext_margin_vu: Extfov margins ``(v, u)`` to shift data coords into
            extfov coords.
        extfov_shape: Extfov array shape ``(h, w)`` to clamp against.
        diameter_px: Predicted silhouette diameter, used to size the slop.

    Returns:
        ``(v_min, u_min, v_max, u_max)`` half-open bbox in extfov coords.
    """
    ext_margin_v, ext_margin_u = ext_margin_vu
    h, w = extfov_shape
    if not body_mask.any():
        return (0, 0, int(h), int(w))
    rows = np.where(np.any(body_mask, axis=1))[0]
    cols = np.where(np.any(body_mask, axis=0))[0]
    slop = max(round(0.1 * diameter_px), 4)
    v_min = int(rows[0]) + ext_margin_v - slop
    v_max = int(rows[-1]) + ext_margin_v + slop + 1
    u_min = int(cols[0]) + ext_margin_u - slop
    u_max = int(cols[-1]) + ext_margin_u + slop + 1
    return (
        max(0, v_min),
        max(0, u_min),
        min(int(h), v_max),
        min(int(w), u_max),
    )


class NavModelBodySimulated(NavModelBodyBase):
    """Body NavModel rendered from operator-supplied simulation parameters.

    Parameters:
        name: Name of this model instance.
        obs: Observation containing image geometry (used for output shapes
            and extfov margins).
        body_name: Logical body name used in metadata and labels.
        nav_body: One body of the navigator view, from ``obs.nav_params.bodies``.  Its
            type holds only idealized fields: the center, range (the subject
            distance, infinite when unset), semi-axes, pose, and lighting.
            Anti-aliasing is always maximal here.
        config: Optional ``Config`` override.
        sun: The scene's Sun, from ``nav_params.sun``, which lights the body.
        rad_per_px: The angle one frame pixel spans, in radians, or 0 when unknown.
        km_per_pixel: The km one pixel spans at the body, or 0 when unknown.
        camera_projection: The scene's ``camera_projection``, or None for ``auto``.  Together
            with the plate scale it gives the view in which the body is predicted, and the
            view of each sibling that hides it.
        oversample: The render's oversampling factor, which the ``auto`` rule's cutoff
            follows.
        sibling_bodies: The OTHER bodies of the same navigator view (from the same
            ``nav_params.bodies`` this body came from).  A sibling with an explicitly nearer
            ``range_km`` occludes this body's predicted limb / terminator
            arcs: occluded vertices are dropped from the emitted polylines
            and the visible-arc fractions report the loss, mirroring how the
            SPICE-backed model's per-vertex drops feed its arc fraction.
    """

    inputs = 'scene_view'

    def __init__(
        self,
        name: str,
        obs: ObsSnapshotInst,
        body_name: str,
        nav_body: IdealizedBody,
        *,
        config: Config | None = None,
        sibling_bodies: list[IdealizedBody] | None = None,
        sun: SceneSun | None = None,
        rad_per_px: float = 0.0,
        km_per_pixel: float = 0.0,
        camera_projection: CameraProjection | None = None,
        oversample: int = 1,
    ) -> None:
        super().__init__(name, obs, config=config)
        self._sun = sun
        self._rad_per_px = rad_per_px
        self._camera_projection = camera_projection
        self._oversample = oversample
        self._km_per_pixel = km_per_pixel
        self._body_name = body_name.upper()
        self._nav_body = nav_body
        self._sibling_bodies: list[IdealizedBody] = list(sibling_bodies or [])
        self._model_img: NDArrayFloatType | None = None
        self._body_mask: NDArrayBoolType | None = None
        self._coverage: NDArrayFloatType | None = None
        self._occluder_mask: NDArrayBoolType | None = None
        self._covered_mask: NDArrayBoolType | None = None
        self._predicted_center_vu: tuple[float, float] = (0.0, 0.0)
        self._predicted_diameter_px: float = 0.0
        self._km_per_pixel_at_limb: float = 0.0
        self._subject_range_km: float = float('inf')
        self._bbox_extfov_vu: tuple[int, int, int, int] = (0, 0, 0, 0)
        self._overflow_fraction: float = 1.0
        self._visible_lit_fraction: float = 0.0
        self._arc_inputs: BodyArcInputs | None = None

    @classmethod
    def instances_for_obs(cls, obs: ObsSnapshotInst, *, config: Config) -> list[NavModel]:
        """Build one simulated body model per body of a simulated obs.

        Reads the per-body entries of the navigator view
        (``obs.nav_params.bodies``) -- never the full scene, whose truth
        keys stay behind the information boundary.

        A scene body may carry a ``nav_override`` mapping: the renderer draws
        the true shape, while the boundary filter overlays the override onto
        the idealized view this model consumes -- the channel that makes the
        navigation geometry diverge from the render geometry.  A scene renders
        an irregular mesh at the true pose yet predicts the same mesh with zero
        relief (the shape-mismatch fixture), or the same mesh at a different
        pose (the pose-disagreement fixture for a chaotic rotator), without
        touching the rendered image.  An override may set any idealized body
        key, including ``center_v`` and ``center_u``, which moves the predicted
        center; the shipped fixtures override only shape or pose, so their
        predicted body stays at the unshifted position the planted offset is
        measured from.

        Titan is excluded, mirroring the catalog-driven model's own
        exclusion: its opaque haze hides the surface a limb /
        terminator / disc prediction assumes, so the shape-based techniques
        are systematically wrong on it rather than merely noisy.  A
        simulated Titan is navigated by the haze model instead
        (``NavModelTitanSimulated``); without this exclusion both models
        would claim the same body and the frame would be navigated twice,
        once by a technique family that cannot see the limb it is fitting.

        Parameters:
            obs: Observation snapshot.
            config: Configuration passed to the constructed instances.

        Returns:
            One ``NavModelBodySimulated`` per non-Titan body in the sim
            scene that oops does not hold, which is each mesh body.
        """
        nav_params = getattr(obs, 'nav_params', None)
        if not isinstance(nav_params, NavigatorScene):
            return []
        bodies = nav_params.bodies or ()
        out: list[NavModel] = []
        for index, body in enumerate(bodies):
            body_name = body.name_at(index)
            if body_name.upper() == TITAN_BODY_NAME:
                continue
            if obs.is_in_oops(body_name):
                continue
            siblings = [other for j, other in enumerate(bodies) if j != index]
            out.append(
                cls(
                    f'body_sim:{body_name}',
                    obs,
                    body_name,
                    body,
                    config=config,
                    sibling_bodies=siblings,
                    sun=nav_params.sun,
                    rad_per_px=nav_params.rad_per_px(),
                    km_per_pixel=nav_params.body_km_per_pixel(index, config),
                    camera_projection=nav_params.camera_projection,
                    oversample=value_or(nav_params.oversample, 1),
                )
            )
        return out

    def _view_of(self, body: IdealizedBody) -> BodyView | None:
        """The camera that sees a body of the scene, or None for the orthographic view.

        Parameters:
            body: This model's body or one of its siblings.

        Returns:
            The view that :meth:`~spindoctor.sim.scene.idealized.IdealizedBody.perspective_view`
            gives the body on this frame.
        """
        return body.perspective_view(
            self._camera_projection,
            (int(self.obs.data_shape_v), int(self.obs.data_shape_u)),
            self._rad_per_px,
            oversample=self._oversample,
        )

    def create_model(self) -> None:
        """Render the simulated body and populate masks, annotations, metadata."""
        metadata: dict[str, Any] = {}
        start_time = now_dt()
        metadata['start_time'] = start_time.isoformat()
        metadata['end_time'] = None
        metadata['elapsed_time_sec'] = None
        metadata['body_name'] = self._body_name
        self._metadata.clear()
        self._metadata.update(metadata)
        with self.log_section(f'CREATE SIMULATED BODY MODEL FOR: {self._body_name}'):
            self._render()
        end_time = now_dt()
        self._metadata['end_time'] = end_time.isoformat()
        self._metadata['elapsed_time_sec'] = (end_time - start_time).total_seconds()

    def _render_prediction(
        self,
        phase_angle_rad: float,
        *,
        size: tuple[int, int] | None = None,
        center: tuple[float, float] | None = None,
        params: IdealizedBody | None = None,
        view_scale: float = 1.0,
    ) -> PredictedBody:
        """Render a body's data-coordinate image and silhouette at the given phase angle.

        The predicted shape is read from this model's own params, which need
        not match what was rendered into the image: an irregular body can be
        predicted as a mesh with matching pose, as a mesh with a different relief,
        or at a deliberately different pose (chaotic-rotator fixture).

        Parameters:
            phase_angle_rad: Phase angle of the render in radians.  The
                model's own phase for the navigation prediction; 0 for the
                full-silhouette render of the measurement limb path.
            size: Optional canvas shape ``(v, u)``; defaults to the obs data
                shape.  The unclipped whole-body render behind the
                visible-arc fraction passes a body-sized canvas here.
            center: Optional body center ``(v, u)`` on that canvas; defaults
                to the rendered params' predicted center on the frame, which
                puts a body that states no center at the center of the
                observation's data shape whatever canvas is given.  Every
                caller that passes a canvas passes its center too.
            params: Optional body to render instead of this model's own
                ``nav_body``.  The overflow fraction renders a
                downscaled copy of the body through this.
            view_scale: How many of the canvas's pixels make one frame pixel.  The
                downscaled render passes its factor.  The factor carries the camera's
                focal length and the body's offset onto the coarser grid.

        Returns:
            The predicted image and silhouette on the requested canvas.
        """
        p = self._nav_body if params is None else params
        view = self._view_of(self._nav_body)
        data_shape_vu = (int(self.obs.data_shape_v), int(self.obs.data_shape_u))
        illumination_deg, _ = p.light_angles(self._sun, data_shape_vu, self._rad_per_px)
        return render_predicted_body(
            p,
            float(np.radians(illumination_deg)),
            phase_angle_rad,
            shape_vu=data_shape_vu if size is None else size,
            center_vu=p.center_vu(data_shape_vu) if center is None else center,
            view=None if view is None else view.scaled(view_scale),
        )

    def _render(self) -> None:
        """Generate the simulated image and the matching masks."""
        p = self._nav_body
        data_size_v = int(self.obs.data_shape_v)
        data_size_u = int(self.obs.data_shape_u)
        ext_margin_v = int(self.obs.extfov_margin_v)
        ext_margin_u = int(self.obs.extfov_margin_u)
        _, phase_angle_deg = p.light_angles(self._sun, (data_size_v, data_size_u), self._rad_per_px)
        phase_angle_rad = float(np.radians(phase_angle_deg))
        center_v, center_u = p.center_vu((data_size_v, data_size_u))
        prediction = self._render_prediction(phase_angle_rad)
        sim_img = prediction.image
        body_mask = prediction.silhouette
        limb_mask = self._compute_limb_mask_from_body_mask(body_mask)
        model_img_full = self.obs.make_extfov_zeros()
        limb_mask_full = self.obs.make_extfov_false()
        body_mask_full = self.obs.make_extfov_false()
        lit_mask_full = self.obs.make_extfov_false()
        slice_v = slice(ext_margin_v, ext_margin_v + data_size_v)
        slice_u = slice(ext_margin_u, ext_margin_u + data_size_u)
        model_img_full[slice_v, slice_u] = sim_img
        limb_mask_full[slice_v, slice_u] = limb_mask
        body_mask_full[slice_v, slice_u] = body_mask
        lit_mask_full[slice_v, slice_u] = prediction.lit
        coverage_full = self.obs.make_extfov_zeros()
        coverage_full[slice_v, slice_u] = prediction.coverage
        self._model_img = model_img_full
        self._body_mask = body_mask_full
        self._coverage = coverage_full
        # The scene states the body's center in pixel corner coordinates,
        # which is what the silhouette renderer draws against (it puts the
        # center of pixel i at i + 0.5).  The payload is pixel centric, and so
        # is the lit-weighted centroid this value is differenced against, so
        # the half pixel comes off next to the margin that goes on.
        self._predicted_center_vu = (
            center_v - PIXEL_CENTER_TO_CORNER_PX + ext_margin_v,
            center_u - PIXEL_CENTER_TO_CORNER_PX + ext_margin_u,
        )
        self._subject_range_km = float('inf') if p.range_km is None else float(p.range_km)
        self._occluder_mask, self._covered_mask = self._compute_sibling_masks()
        # Predicted disc diameter: the longer pixel extent of the rendered
        # silhouette.  Drives the BODY_BLOB emission gate and covariance.
        self._predicted_diameter_px = _silhouette_diameter_px(body_mask)
        self._overflow_fraction = self._silhouette_overflow_fraction(
            int(np.count_nonzero(body_mask)), phase_angle_rad, center_v, center_u
        )
        self._metadata['overflow_fraction'] = self._overflow_fraction
        # The SPICE-backed model's lit fraction: the lit, in-sensor pixels a nearer
        # sibling leaves in view, over the whole predicted silhouette.  The
        # silhouette here holds only its in-sensor part, so the whole count is that
        # part over the in-sensor share, 1 minus the overflow.
        visible_lit_mask = lit_mask_full
        if self._occluder_mask is not None:
            visible_lit_mask = lit_mask_full & ~self._occluder_mask
        in_sensor_pixels = max(int(np.count_nonzero(body_mask)), 1)
        self._visible_lit_fraction = (
            int(np.count_nonzero(visible_lit_mask))
            * (1.0 - self._overflow_fraction)
            / in_sensor_pixels
        )
        # Tight extfov-coord bounding box around the body silhouette (plus
        # slop), matching the convention of the SPICE-backed ``NavModelBody``.
        # A whole-frame bbox would make ``BodyBlobNav`` integrate its observed
        # centroid over the entire frame, so scattered above-noise sky pixels
        # would swamp a small or high-phase lit region; a tight bbox keeps the
        # moment local to the body.  The slop lets the body stay inside the
        # bbox under a modest pointing error.
        self._bbox_extfov_vu = _tight_bbox_extfov(
            body_mask,
            ext_margin_vu=(ext_margin_v, ext_margin_u),
            extfov_shape=(model_img_full.shape[0], model_img_full.shape[1]),
            diameter_px=self._predicted_diameter_px,
        )
        # Physical scale at the limb: the body's range times the frame's angular scale.
        # It drives the limb emission rule and the shared phase-irregularity factor; at 0
        # that factor is 0 (the regular-body case).
        self._km_per_pixel_at_limb = self._km_per_pixel
        self._metadata['phase_angle_deg'] = phase_angle_deg
        self._metadata['predicted_diameter_px'] = float(self._predicted_diameter_px)
        self._arc_inputs = BodyArcInputs(
            obs=self.obs,
            nav_body=self._nav_body,
            config=self._config,
            body_name=self._body_name,
            source_model=self.name,
            model_img=model_img_full,
            body_mask=body_mask_full,
            lit_mask=lit_mask_full,
            limb_mask=limb_mask_full,
            occluder_mask=self._occluder_mask,
            bbox_extfov_vu=self._bbox_extfov_vu,
            subject_range_km=self._subject_range_km,
            predicted_diameter_px=self._predicted_diameter_px,
            km_per_pixel_at_limb=self._km_per_pixel_at_limb,
            phase_angle_deg=phase_angle_deg,
            render=self._render_prediction,
            silhouette_boundary=self._compute_limb_mask_from_body_mask,
            view=self._view_of(self._nav_body),
        )

    def _silhouette_overflow_fraction(
        self, in_sensor_pixels: int, phase_angle_rad: float, center_v: float, center_u: float
    ) -> float:
        """The fraction of the whole predicted silhouette outside the sensor.

        A body whose bounding square (its reach: half again its longest axis, or
        for a mesh as far as its farthest projected vertex) lies inside the frame
        overflows by exactly 0, with no render.  Otherwise the silhouette is
        rendered unclipped on a canvas comfortably larger than the body, with
        the body's center on the same sub-pixel phase it has in the frame.  A
        canvas wider than ``_OVERFLOW_CANVAS_MAX_PX`` is rendered downsampled
        by a whole factor and its pixel count scaled back, so memory stays
        bounded for a frame-filling body.  The quantity is the SPICE-backed
        model's: ``1 - in-sensor pixels / whole-silhouette pixels``, from this
        model's own predicted geometry.

        Parameters:
            in_sensor_pixels: Silhouette pixels the frame-sized render holds.
            phase_angle_rad: The prediction's phase angle in radians.
            center_v: The predicted center v on the frame, pixel corner.
            center_u: The predicted center u on the frame, pixel corner.

        Returns:
            The overflow fraction in [0, 1]; 1 for a silhouette too small to
            cover a pixel.
        """
        p = self._nav_body
        view = self._view_of(p)
        reach = predicted_reach_px(p, view)
        if (
            center_v - reach >= 0.0
            and center_u - reach >= 0.0
            and center_v + reach <= float(self.obs.data_shape_v)
            and center_u + reach <= float(self.obs.data_shape_u)
        ):
            return 0.0
        canvas = predicted_canvas_px(p, view)
        factor = max(1, math.ceil(canvas / _OVERFLOW_CANVAS_MAX_PX))
        if factor == 1:
            half = canvas // 2
            full = self._render_prediction(
                phase_angle_rad,
                size=(canvas, canvas),
                center=(
                    half + center_v - math.floor(center_v),
                    half + center_u - math.floor(center_u),
                ),
            )
            total = float(np.count_nonzero(full.silhouette))
        else:
            small = math.ceil(canvas / factor)
            scaled = dataclasses.replace(
                p,
                semi_a_px=None if p.semi_a_px is None else float(p.semi_a_px) / factor,
                semi_b_px=None if p.semi_b_px is None else float(p.semi_b_px) / factor,
                semi_c_px=None if p.semi_c_px is None else float(p.semi_c_px) / factor,
            )
            small_render = self._render_prediction(
                phase_angle_rad,
                size=(small, small),
                center=(small / 2.0, small / 2.0),
                params=scaled,
                view_scale=1.0 / factor,
            )
            total = float(np.count_nonzero(small_render.silhouette)) * factor * factor
        return max(0.0, 1.0 - in_sensor_pixels / max(total, 1.0))

    def to_features(self, context: NavContext) -> list[NavFeature]:
        """Emit the body's NavFeatures.

        A body whose lit limb is long and precise enough emits a ``LIMB_ARC``, and a body
        at appreciable phase emits a ``TERMINATOR_ARC`` (the lit/unlit boundary interior
        to the disc), each by the SPICE-backed body model's gate rules.  A
        ``BODY_DISC`` carrying the rendered template (for the correlation technique)
        follows that model's rule too: it accompanies the ``LIMB_ARC`` when at least
        :data:`~spindoctor.nav_model.nav_model_body.BODY_DISC_MIN_VISIBLE_LIT_FRACTION`
        of the predicted silhouette is lit, in the sensor, and in view past any nearer
        sibling, and at most
        :data:`~spindoctor.nav_model.nav_model_body.BODY_DISC_MAX_OVERFLOW_FRACTION` of
        the silhouette falls outside the sensor.  A ``BODY_BLOB`` is emitted whenever the
        predicted silhouette is large enough and its overflow is at most the ``bodies``
        configuration value ``blob_max_overflow_fraction`` -- the lit-weighted centroid
        is orientation-independent, so it is the technique that navigates small,
        high-phase, or irregular bodies that the disc correlation cannot.  Both overflow
        gates are the SPICE-backed model's, read from this model's own predicted
        silhouette.
        """
        arc_inputs = self._arc_inputs
        if arc_inputs is None:
            return []
        assert self._coverage is not None
        v_min, u_min, v_max, u_max = self._bbox_extfov_vu
        template_img = arc_inputs.model_img[v_min:v_max, u_min:u_max].copy()
        template_mask = arc_inputs.body_mask[v_min:v_max, u_min:u_max].copy()
        template_coverage = self._coverage[v_min:v_max, u_min:u_max].copy()
        # A nearer sibling body hides part of this disc; the image shows the
        # sibling there, so the pixels that the sibling covers whole are dropped
        # from the correlation template, which then scores only against disc
        # brightness carried by the image.  A pixel that the sibling covers in part
        # keeps this body's light, and the template composer gives it the
        # share left open by the sibling's coverage.  The visible fraction
        # falls with occlusion depth.  This mirrors the SPICE-backed model, so
        # the two agree on disc occlusion.
        disc_visible_fraction = 1.0
        if self._covered_mask is not None:
            covered_bbox = self._covered_mask[v_min:v_max, u_min:u_max]
            total_disc = int(np.count_nonzero(template_mask))
            template_img[covered_bbox] = 0.0
            template_mask[covered_bbox] = False
            template_coverage[covered_bbox] = 0.0
            visible_disc = int(np.count_nonzero(template_mask))
            disc_visible_fraction = visible_disc / max(total_disc, 1)
        features: list[NavFeature] = []
        shape = load_body_shape(self._body_name, config=self._config)
        limb_feature = build_limb_arc_feature(
            arc_inputs, apply_emission_gates=self.apply_limb_emission_gates
        )
        # The SPICE-backed model's disc rule: the disc only accompanies a limb, so
        # the limb rule also withholds a resolved highly_irregular body's disc.
        if limb_feature is None:
            self._logger.info('BODY_DISC withheld: the LIMB_ARC of %s is withheld', self._body_name)
        elif self._visible_lit_fraction < BODY_DISC_MIN_VISIBLE_LIT_FRACTION:
            self._logger.info(
                'BODY_DISC withheld: visible lit fraction %.3f is below %.3f',
                self._visible_lit_fraction,
                BODY_DISC_MIN_VISIBLE_LIT_FRACTION,
            )
        elif self._overflow_fraction <= BODY_DISC_MAX_OVERFLOW_FRACTION:
            features.append(
                NavFeature(
                    feature_id=f'body_disc:{self._body_name}',
                    feature_type=NavFeatureType.BODY_DISC,
                    source_model=self.name,
                    geometry=BodyDiscGeometry(
                        bbox_extfov_vu=self._bbox_extfov_vu,
                        predicted_center_vu=self._predicted_center_vu,
                        overflow_fraction=self._overflow_fraction,
                    ),
                    subject_range_km=self._subject_range_km,
                    position_cov_px=None,
                    intensity_sigma_rel=0.0,
                    preferred_filter=NavFilterSpec(kind=NavFilterKind.NONE),
                    reliability=disc_visible_fraction,
                    reliability_reasons=NavReliabilityBreakdown(
                        visible_lit_fraction=self._visible_lit_fraction,
                        overflow_fraction=self._overflow_fraction,
                    ),
                    usable_types=frozenset({NavFeatureType.BODY_DISC}),
                    flags=BodyDiscFlags(
                        body_name=self._body_name, overflow_fov_fraction=self._overflow_fraction
                    ),
                    template_img=template_img,
                    template_mask=template_mask,
                    template_coverage=template_coverage,
                )
            )
        else:
            self._logger.info(
                'BODY_DISC withheld: silhouette overflow %.3f exceeds %.3f',
                self._overflow_fraction,
                BODY_DISC_MAX_OVERFLOW_FRACTION,
            )
        blob_min_px = max(BODY_BLOB_MIN_DIAMETER_PX, shape.min_blob_diameter_px)
        if self._predicted_diameter_px >= blob_min_px:
            if self._blob_overflow_ok():
                features.append(self._build_blob_feature(shape, context=context))
            else:
                # A clipped body's predicted centroid spans the whole
                # silhouette while the image holds only the in-sensor part, so
                # its centroid is displaced before any pointing error (#746).
                self._logger.info(
                    'BODY_BLOB withheld: silhouette overflow %.3f exceeds %.3f',
                    self._overflow_fraction,
                    self._blob_max_overflow_fraction(),
                )
        if limb_feature is not None:
            features.append(limb_feature)
        terminator_feature = build_terminator_arc_feature(arc_inputs)
        if terminator_feature is not None:
            features.append(terminator_feature)
        return features

    def _compute_sibling_masks(self) -> tuple[NDArrayBoolType | None, NDArrayBoolType | None]:
        """Return the extfov pixels that nearer sibling bodies touch and cover.

        A sibling occludes this body only when BOTH ranges are explicit and
        the sibling's is strictly smaller -- the navigator-side mirror of the
        renderer's rule that overlapping bodies must all carry an explicit
        ``range_km`` before their stacking means anything.  Each occluder is
        drawn by its own predicted coverage, lit or not, since a solid body
        occludes with its whole outline.

        The touched mask is the union of the occluders' silhouettes, the pixels
        touched by their outlines; it trims the limb and terminator arcs and the
        visible lit fraction.  The covered mask holds the pixels that one
        occluder covers whole; it trims the disc template.  A pixel that two
        occluders cover between them, each in part, stays out of the covered
        mask, and the template composer blends it by the coverage of each
        occluder disc painted over it.

        Returns:
            ``(touched, covered)``, each an extfov-shape boolean mask, or ``None``
            when it is empty.  A body without a nearer sibling, the common case,
            gets ``(None, None)`` without a render.
        """
        # Occlusion requires a known depth order: without the subject's own
        # explicit range there is nothing to compare against, so no sibling is
        # treated as nearer and the template is left whole rather than erased.
        own_range = self._nav_body.range_km
        if own_range is None:
            return None, None
        occluders = [
            s for s in self._sibling_bodies if s.range_km is not None and s.range_km < own_range
        ]
        if not occluders:
            return None, None
        data_size_v = int(self.obs.data_shape_v)
        data_size_u = int(self.obs.data_shape_u)
        ext_margin_v = int(self.obs.extfov_margin_v)
        ext_margin_u = int(self.obs.extfov_margin_u)
        touched_full = self.obs.make_extfov_false()
        covered_full = self.obs.make_extfov_false()
        for sibling in occluders:
            coverage = predicted_coverage(
                sibling,
                (data_size_v, data_size_u),
                margin_vu=(ext_margin_v, ext_margin_u),
                view=self._view_of(sibling),
            )
            touched_full |= coverage > 0.0
            covered_full |= coverage >= 1.0
        return (
            touched_full if touched_full.any() else None,
            covered_full if covered_full.any() else None,
        )

    def to_annotations(self, context: NavContext) -> Annotations:
        """Emit body silhouette + label annotations for the summary PNG."""
        arc_inputs = self._arc_inputs
        if arc_inputs is None:
            return Annotations()
        # The label anchor is a pixel of the nominal frame, so it comes off
        # the payload's extended-frame pixel-centric center rather than off
        # the scene's pixel-corner one.
        v_center, u_center = self._predicted_center_vu
        return self._create_annotations(
            containing_pixel(u_center - self.obs.extfov_margin_u),
            containing_pixel(v_center - self.obs.extfov_margin_v),
            arc_inputs.model_img,
            arc_inputs.limb_mask,
            arc_inputs.body_mask,
        )
