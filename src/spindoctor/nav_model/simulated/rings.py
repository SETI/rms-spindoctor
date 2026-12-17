"""Simulated-rings NavModel.

Predicts ring features for a simulated observation from the idealized
``ring_system`` view the information boundary exposes
(``obs.nav_params['ring_system']``): the shared projection geometry and the
navigable features' catalog orbits, shapes, and declared orbit
uncertainties.  Non-navigable features never reach this model (the boundary
filter drops them), and the planted per-feature ``orbit_error`` is a truth
key this model cannot see -- the navigator predicts catalog positions and
sees the planted misplacement only in the rendered image.

One model instance per navigable feature.  Each banded feature (ringlet)
emits a ``RING_ANNULUS`` template for the correlation path; every feature
emits one ``RING_EDGE`` polyline per predicted catalog boundary for the
distance-transform fit.  Rendering is delegated to
:mod:`spindoctor.nav_model.simulated.predicted_ring`, whose projection and orbit
math are shared with the image-side renderer by design.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from spindoctor.annotation import Annotations
from spindoctor.config import Config
from spindoctor.feature.feature import NavFeature, NavReliabilityBreakdown
from spindoctor.feature.feature_type import NavFeatureType
from spindoctor.feature.flags import RingAnnulusFlags, RingEdgeFlags
from spindoctor.feature.geometry import RingAnnulusGeometry, RingEdgePolyline
from spindoctor.nav_model.nav_model import NavModel
from spindoctor.nav_model.nav_model_rings_base import NavModelRingsBase
from spindoctor.nav_model.simulated.predicted_ring import (
    RingEdgePredicted,
    RingFeaturePredicted,
    create_predicted_ring_feature,
)
from spindoctor.obs import ObsSnapshotInst
from spindoctor.sim.scene.idealized import NavigatorScene
from spindoctor.sim.scene.idealized_ring import (
    DEFAULT_RING_KM_PER_PIXEL,
    IdealizedRingFeatureEntry,
    IdealizedRingSystem,
)
from spindoctor.sim.scene.idealized_ring_orbit import RingEdgeSigma
from spindoctor.sim.shared.body_view import CameraProjection, uses_perspective
from spindoctor.sim.shared.ellipsoid import supersampling_scale
from spindoctor.sim.shared.ring import ring_length_px
from spindoctor.sim.shared.ring_layout import ring_height_shift, ring_system_reach_px
from spindoctor.sim.shared.ring_projection import RingProjection
from spindoctor.support.constants import PIXEL_CENTER_TO_CORNER_PX
from spindoctor.support.filters import NavFilterKind, NavFilterSpec
from spindoctor.support.time import now_dt
from spindoctor.support.types import NDArrayFloatType

if TYPE_CHECKING:  # pragma: no cover - typing-only import
    from spindoctor.nav_orchestrator.nav_context import NavContext

__all__ = ['NavModelRingsSimulated']

# Base per-vertex ring-edge uncertainty for a simulated ring: the rendered
# edge is sharp and noise-free, so the floor reflects the one-pixel polyline
# sampling resolution.  A feature's declared_orbit_sigma raises the radial
# sigma above this floor (the navigator is entitled to its catalog error
# bars, never to the drawn orbit-error values).
_RING_EDGE_SIGMA_RADIAL_PX: float = 1.0
_RING_EDGE_SIGMA_ALONG_PX: float = 0.5
# A polyline whose max deviation from its best-fit line is below this is treated
# as straight (rank-1 constraint); a curved ring arc exceeds it and constrains
# the offset in both axes.
_RING_EDGE_FLAT_CURVATURE_PX: float = 1.0


def _ring_edge_is_straight(vertices_vu: NDArrayFloatType) -> bool:
    """Return True when the polyline's deviation from a line is below threshold.

    Computed by SVD of the centered vertices: the smaller singular direction's
    spread is the max perpendicular deviation from the best-fit line.
    """
    if vertices_vu.shape[0] < 3:
        return True
    centered = vertices_vu - vertices_vu.mean(axis=0, keepdims=True)
    _u, _s, vt = np.linalg.svd(centered, full_matrices=False)
    deviations = centered @ vt[1]
    return bool(float(np.max(np.abs(deviations))) <= _RING_EDGE_FLAT_CURVATURE_PX)


def _system_reach_px(
    ring_system: IdealizedRingSystem, km_per_pixel: float, rad_per_px: float
) -> float:
    """The reach of a ring system's farthest edge, in pixels, as the renderer reads it.

    Parameters:
        ring_system: The navigator view's ``ring_system`` block.
        km_per_pixel: The ring system's scale, in km per ring-plane pixel.
        rad_per_px: The frame's pixel scale, in radians.

    Returns:
        The largest radius of any feature, infinite for a sheet with an unbounded profile.
    """
    return ring_system_reach_px(
        ring_system.features or (),
        km_per_pixel=km_per_pixel,
        height_shift=ring_height_shift(
            float(ring_system.geometry.opening_deg_obs), 1.0 / rad_per_px
        ),
    )


class NavModelRingsSimulated(NavModelRingsBase):
    """Ring NavModel predicted from a scene's idealized ring_system view.

    Parameters:
        name: Name of this model instance.
        obs: Observation containing image geometry.
        feature_name: The feature's name, used in metadata and labels.
        feature_params: The feature, from ``nav_params.ring_system.features`` (kind,
            shape keys, catalog ``orbit``, ``tau``, ``declared_orbit_sigma``).
        ring_system: The navigator view's ``ring_system`` block (shared
            ``geometry``, ``range_km``, ``planet``).
        config: Optional ``Config`` override.
    """

    inputs = 'scene_view'

    def __init__(
        self,
        name: str,
        obs: ObsSnapshotInst,
        feature_name: str,
        feature_params: IdealizedRingFeatureEntry,
        ring_system: IdealizedRingSystem,
        *,
        reach_px: float | None = None,
        config: Config | None = None,
    ) -> None:
        """Bind one navigable scene feature to a model instance.

        Parameters:
            name: Model instance name.
            obs: Observation carrying the navigator view.
            feature_name: The feature's name, upper-cased for labels.
            feature_params: The feature, from ``nav_params.ring_system.features``.
            ring_system: The navigator view's ``ring_system`` block.
            reach_px: The ring system's reach, in pixels, when the caller has computed it for
                the whole system; ``None`` computes it when the projection rule needs it.
            config: Optional ``Config`` override; ``None`` uses
                ``DEFAULT_CONFIG``.
        """
        super().__init__(name, obs, config=config)
        self._reach_px = reach_px
        self._feature_name = feature_name.upper()
        self._feature_params = feature_params
        self._ring_system = ring_system
        # Scene time and ring epoch are idealized (catalog) values read from
        # the navigator view; a scene that leaves one out gets the default the
        # renderer uses.
        nav_params = getattr(obs, 'nav_params', None)
        time = nav_params.time if isinstance(nav_params, NavigatorScene) else None
        epoch = nav_params.ring_epoch if isinstance(nav_params, NavigatorScene) else None
        self._time: float = float(0.0 if time is None else time)
        self._epoch: float = float(0.0 if epoch is None else epoch)
        self._prediction: RingFeaturePredicted | None = None
        self._predicted_center_vu: tuple[float, float] = (0.0, 0.0)
        self._subject_range_km: float = float(ring_system.range_km or float('inf'))
        self._km_per_pixel: float = (
            nav_params.ring_km_per_pixel()
            if isinstance(nav_params, NavigatorScene)
            else float(DEFAULT_RING_KM_PER_PIXEL)
        )
        self._camera_projection: CameraProjection | None = (
            nav_params.camera_projection if isinstance(nav_params, NavigatorScene) else None
        )
        self._rad_per_px: float = (
            nav_params.rad_per_px() if isinstance(nav_params, NavigatorScene) else 0.0
        )
        self._bbox_extfov_vu: tuple[int, int, int, int] = (0, 0, 0, 0)

    @classmethod
    def instances_for_obs(cls, obs: ObsSnapshotInst, *, config: Config) -> list[NavModel]:
        """Build one simulated ring model per navigable ring_system feature.

        Reads the navigator view (``obs.nav_params.ring_system``),
        whose feature list carries exactly the navigable subset.

        Parameters:
            obs: Observation snapshot.
            config: Configuration passed to the constructed instances.

        Returns:
            One ``NavModelRingsSimulated`` per navigable feature, or none when the
            production ring model navigates the ring system
            (:attr:`~spindoctor.obs.ObsSnapshotInst.has_oops_rings`).
        """
        nav_params = getattr(obs, 'nav_params', None)
        if not isinstance(nav_params, NavigatorScene) or nav_params.ring_system is None:
            return []
        if obs.has_oops_rings:
            # The production ring model navigates this ring system, and a second model on
            # the same ring plane would count each edge twice.
            return []
        ring_system = nav_params.ring_system
        # The reach of the whole system is one value for every feature's model.  Only the
        # ``auto`` rule reads it.
        reach_px: float | None = None
        rad_per_px = nav_params.rad_per_px()
        if (
            nav_params.camera_projection in (None, 'auto')
            and ring_system.range_km is not None
            and rad_per_px > 0.0
        ):
            reach_px = _system_reach_px(ring_system, nav_params.ring_km_per_pixel(), rad_per_px)
        out: list[NavModel] = []
        for index, feature in enumerate(ring_system.features or ()):
            feature_name = feature.name_at(index)
            out.append(
                cls(
                    f'rings_sim:{feature_name}',
                    obs,
                    feature_name,
                    feature,
                    ring_system,
                    reach_px=reach_px,
                    config=config,
                )
            )
        return out

    def create_model(self) -> None:
        """Render the predicted feature and populate masks, annotations, metadata."""
        metadata: dict[str, Any] = {}
        start_time = now_dt()
        metadata['start_time'] = start_time.isoformat()
        metadata['end_time'] = None
        metadata['elapsed_time_sec'] = None
        self._metadata.clear()
        self._metadata.update(metadata)
        with self.log_section(f'CREATE SIMULATED RINGS MODEL FOR: {self._feature_name}'):
            self._render()
        end_time = now_dt()
        self._metadata['end_time'] = end_time.isoformat()
        self._metadata['elapsed_time_sec'] = (end_time - start_time).total_seconds()

    def _in_perspective(self, axis_dv: float, axis_du: float) -> bool:
        """Whether the scene's projection rule draws the ring system in perspective.

        The rule is the renderer's: the scene's ``camera_projection``.  For ``auto`` it uses the
        reach of the whole ring system's farthest edge.

        Parameters:
            axis_dv: The system center's v minus the optical axis's v, in pixels.
            axis_du: The system center's u minus the optical axis's u, in pixels.

        Returns:
            True for a perspective prediction.
        """
        if self._rad_per_px <= 0.0:
            return True
        mode = 'auto' if self._camera_projection is None else self._camera_projection
        reach_px = 0.0
        if mode == 'auto':
            reach_px = (
                self._reach_px
                if self._reach_px is not None
                else _system_reach_px(self._ring_system, self._km_per_pixel, self._rad_per_px)
            )
        return uses_perspective(
            mode,
            reach_px=reach_px,
            offset_px=math.hypot(axis_dv, axis_du),
            focal_px=1.0 / self._rad_per_px,
            supersampling=supersampling_scale(1.0),
        )

    def _render(self) -> None:
        """Predict the feature on the extended FOV grid."""
        obs = self.obs
        data_size_v = int(obs.data_shape_v)
        data_size_u = int(obs.data_shape_u)
        ext_margin_v = int(obs.extfov_margin_v)
        ext_margin_u = int(obs.extfov_margin_u)
        geometry = self._ring_system.geometry
        center_v, center_u = geometry.center_vu((data_size_v, data_size_u))
        opening_deg_obs = float(geometry.opening_deg_obs)
        node_deg = float(0.0 if geometry.node_deg is None else geometry.node_deg)
        projection = RingProjection(opening_deg_obs, node_deg)
        axis_dv = center_v - data_size_v / 2.0
        axis_du = center_u - data_size_u / 2.0
        if self._ring_system.range_km is not None and self._in_perspective(axis_dv, axis_du):
            # A system with a range that the scene's projection rule draws in perspective is
            # seen by a pinhole camera at that range, its optical axis through the frame
            # center.
            projection = RingProjection(
                opening_deg_obs,
                node_deg,
                distance=self._subject_range_km / self._km_per_pixel,
                axis_dv=axis_dv,
                axis_du=axis_du,
            )
        center_v += ext_margin_v
        center_u += ext_margin_u
        shape = (data_size_v + 2 * ext_margin_v, data_size_u + 2 * ext_margin_u)
        self._logger.debug(
            'Simulated rings: predicting %r (kind=%s) at extfov center (%.2f, %.2f), '
            'B=%.2f deg, node=%.2f deg, %s',
            self._feature_name,
            self._feature_params.kind,
            center_v,
            center_u,
            opening_deg_obs,
            node_deg,
            'perspective' if projection.perspective else 'orthographic',
        )
        prediction = create_predicted_ring_feature(
            shape,
            self._feature_params,
            center_v=center_v,
            center_u=center_u,
            projection=projection,
            km_per_pixel=self._km_per_pixel,
            time=self._time,
            epoch=self._epoch,
        )
        self._logger.debug(
            'Simulated rings: prediction complete, %d covered pixels, %d edges',
            int(np.count_nonzero(prediction.mask)),
            len(prediction.edges),
        )
        self._prediction = prediction
        # The scene states the ring system's center in pixel corner
        # coordinates, which is what ``create_predicted_ring_feature`` renders against
        # (it puts the center of pixel i at i + 0.5).  The payload is pixel
        # centric, so the half pixel comes off here.
        self._predicted_center_vu = (
            center_v - PIXEL_CENTER_TO_CORNER_PX,
            center_u - PIXEL_CENTER_TO_CORNER_PX,
        )
        self._bbox_extfov_vu = (
            ext_margin_v,
            ext_margin_u,
            ext_margin_v + data_size_v,
            ext_margin_u + data_size_u,
        )

    def _declared_sigmas(self, edge_type: str) -> NDArrayFloatType:
        """The declared 1-sigma orbit uncertainties of one edge of this feature.

        An outer edge takes the ``outer_orbit`` uncertainty when the scene declares one,
        and every other edge, and an outer edge without its own, takes the feature's.

        Parameters:
            edge_type: The edge's type, ``'inner'``, ``'outer'``, or ``'edge'``.

        Returns:
            ``(sigma_a_px, sigma_ae_px, sigma_long_peri)`` with the pericenter
            sigma in radians, ordered like a predicted edge's
            ``orbit_partials_px`` columns.  A key the scene omits contributes
            zero.
        """
        declared = self._feature_params.declared_orbit_sigma
        if declared is None:
            return np.zeros(3, dtype=np.float64)
        sigma: RingEdgeSigma = declared
        if edge_type == 'outer' and declared.outer_orbit is not None:
            sigma = declared.outer_orbit
        scale = self._km_per_pixel
        return np.array(
            [
                ring_length_px(sigma.sigma_a_px, sigma.sigma_a_km, km_per_pixel=scale) or 0.0,
                ring_length_px(sigma.sigma_ae_px, sigma.sigma_ae_km, km_per_pixel=scale) or 0.0,
                math.radians(float(sigma.sigma_long_peri_deg or 0.0)),
            ],
            dtype=np.float64,
        )

    def _declared_orbit_sigma_px(self, edges: list[RingEdgePredicted]) -> float:
        """The declared 1-sigma radial orbit uncertainty of this feature, in image pixels.

        The semimajor-axis, radial-amplitude, and pericenter-longitude errors are
        independent, so a vertex's 1-sigma radial displacement is the quadrature
        sum of each sigma times the vertex's partial for that element.  For
        ``r ~ a - ae cos(theta - peri)`` on a face-on ring that variance is
        ``sigma_a**2 + cos**2 sigma_ae**2 + sin**2 (ae sigma_peri)**2``.  The
        value returned is its maximum over the feature's predicted vertices, the
        1-sigma envelope of a coherent orbit error over the visible edges.
        Adding the terms linearly would overstate that envelope by up to
        ``sqrt(2)``, and the value is squared straight into a tier-gating
        covariance.

        Parameters:
            edges: The feature's predicted edges.

        Returns:
            The declared sigma in image pixels; ``0.0`` when the scene declares
            no orbit uncertainty or no edge has vertices.
        """
        partials = [
            edge.orbit_partials_px * self._declared_sigmas(edge.edge_type)
            for edge in edges
            if edge.vertices_vu.shape[0] > 0
        ]
        if not partials:
            return 0.0
        displacement = np.concatenate(partials, axis=0)
        return float(np.sqrt(np.sum(displacement * displacement, axis=1)).max())

    def _declared_radial_sigma_px(self, edge: RingEdgePredicted) -> NDArrayFloatType:
        """The per-vertex radial sigma of one edge from the declared orbit uncertainty.

        Each vertex adds, LINEARLY, the image-plane distance each declared
        1-sigma element error moves it: ``|dr/da| sigma_a + |dr/d(ae)| sigma_ae +
        |dr/dperi| sigma_peri``, about ``sigma_a + |cos(theta - peri)| sigma_ae +
        ae |sin(theta - peri)| sigma_peri`` on a face-on ring.  The sum is floored
        at the one-pixel polyline sampling resolution.

        This deliberately does NOT share the quadrature combine of
        :meth:`_declared_orbit_sigma_px`, which is the coherent displacement
        bound.  This value is the per-vertex prior the robust fit weights by
        ``1 / sigma**2``, so it only sets how the vertices weigh against one
        another; the quadrature value is the one squared into a tier gate.

        Parameters:
            edge: The predicted edge whose vertices get a sigma.

        Returns:
            One radial sigma per vertex, in pixels.
        """
        declared = np.sum(
            np.abs(edge.orbit_partials_px) * self._declared_sigmas(edge.edge_type), axis=1
        )
        result: NDArrayFloatType = np.maximum(_RING_EDGE_SIGMA_RADIAL_PX, declared)
        return result

    def to_features(self, context: NavContext) -> list[NavFeature]:
        """Emit the ring features.

        Emits a ``RING_ANNULUS`` carrying the predicted coverage template
        (for the correlation path) whenever the feature is a banded kind
        with coverage on the ext-FOV.  The template payload convention
        (``compose_template_features``) is a postage stamp local to
        ``bbox_extfov_vu``, so the ext-FOV-sized prediction is cropped to
        the mask's tight bbox before emission.  Also emits one ``RING_EDGE``
        per predicted catalog boundary -- a per-vertex polyline with outward
        radial normals that ``RingEdgeNav`` fits against the image-edge
        distance transform, so a curved ring arc recovers the planted
        offset in both axes.
        """
        prediction = self._prediction
        if prediction is None:
            return []
        features: list[NavFeature] = []
        sigma_orbit_px = self._declared_orbit_sigma_px(prediction.edges)
        if prediction.template is not None and prediction.mask.any():
            mask_vs, mask_us = np.where(prediction.mask)
            bbox = (
                int(mask_vs.min()),
                int(mask_us.min()),
                int(mask_vs.max()) + 1,
                int(mask_us.max()) + 1,
            )
            template_img = prediction.template[bbox[0] : bbox[2], bbox[1] : bbox[3]].copy()
            template_mask = prediction.mask[bbox[0] : bbox[2], bbox[1] : bbox[3]].copy()
            # The predicted edges are the annulus fit's own radial geometry:
            # RingAnnulusNav derives the translation its NCC absorbs a coherent
            # radial orbit error into from their outward normals.  All edges of
            # a simulated feature share its single declared orbit sigma, so the
            # effective sigma is that scalar and the normals are their concat.
            annulus_normals = [
                edge.normals_vu for edge in prediction.edges if edge.vertices_vu.shape[0] > 0
            ]
            orbit_normals_vu = (
                np.concatenate(annulus_normals, axis=0)
                if annulus_normals
                else np.zeros((0, 2), dtype=np.float64)
            )
            features.append(
                NavFeature(
                    feature_id=f'ring_annulus:{self._feature_name}',
                    feature_type=NavFeatureType.RING_ANNULUS,
                    source_model=self.name,
                    geometry=RingAnnulusGeometry(
                        bbox_extfov_vu=bbox,
                        predicted_center_vu=self._predicted_center_vu,
                        orbit_normals_vu=orbit_normals_vu,
                        sigma_orbit_radial_px=sigma_orbit_px,
                    ),
                    subject_range_km=self._subject_range_km,
                    position_cov_px=None,
                    intensity_sigma_rel=0.0,
                    preferred_filter=NavFilterSpec(kind=NavFilterKind.NONE),
                    reliability=1.0,
                    reliability_reasons=NavReliabilityBreakdown(visible_arc_fraction=1.0),
                    usable_types=frozenset({NavFeatureType.RING_ANNULUS}),
                    flags=RingAnnulusFlags(
                        planet_name=self._feature_name,
                        constituent_edge_count=len(prediction.edges),
                    ),
                    template_img=template_img,
                    template_mask=template_mask,
                )
            )
        for edge in prediction.edges:
            n = edge.vertices_vu.shape[0]
            if n == 0:
                continue
            is_straight = _ring_edge_is_straight(edge.vertices_vu)
            features.append(
                NavFeature(
                    feature_id=f'ring_edge:{self._feature_name}:{edge.edge_type}',
                    feature_type=NavFeatureType.RING_EDGE,
                    source_model=self.name,
                    geometry=RingEdgePolyline(
                        vertices_vu=edge.vertices_vu,
                        normals_vu=edge.normals_vu,
                        sigma_radial_per_vertex_px=self._declared_radial_sigma_px(edge),
                        sigma_along_edge_per_vertex_px=np.full(
                            n, _RING_EDGE_SIGMA_ALONG_PX, dtype=np.float64
                        ),
                        is_straight_line=is_straight,
                        bbox_extfov_vu=self._bbox_extfov_vu,
                        sigma_orbit_radial_px=sigma_orbit_px,
                    ),
                    subject_range_km=self._subject_range_km,
                    position_cov_px=None,
                    intensity_sigma_rel=0.0,
                    preferred_filter=NavFilterSpec(kind=NavFilterKind.NONE),
                    reliability=1.0,
                    reliability_reasons=NavReliabilityBreakdown(visible_arc_fraction=1.0),
                    usable_types=frozenset({NavFeatureType.RING_EDGE}),
                    flags=RingEdgeFlags(
                        is_straight_line=is_straight,
                        edge_name=f'{self._feature_name}:{edge.edge_type}',
                        planet_name=self._feature_name,
                    ),
                )
            )
        return features

    def to_annotations(self, context: NavContext) -> Annotations:
        """Emit ring-edge polyline + label annotations."""
        prediction = self._prediction
        if prediction is None:
            return Annotations()
        edge_info_list = []
        for edge in prediction.edges:
            if not edge.mask.any():
                continue
            qualifier = '' if edge.edge_type == 'edge' else f'{edge.edge_type.upper()} '
            edge_info_list.append(
                (edge.mask, f'{self._feature_name} {qualifier}EDGE', edge.edge_type)
            )
        return self._create_edge_annotations(self.obs, edge_info_list, prediction.mask)
