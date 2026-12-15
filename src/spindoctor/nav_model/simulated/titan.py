"""Titan NavModel rendered from operator-supplied simulation parameters.

The catalog-driven :class:`~spindoctor.nav_model.nav_model_titan.NavModelTitan`
is already almost entirely a pure function of one frozen dataclass --
:class:`~spindoctor.nav_model.titan_geometry.TitanGeometryInputs` -- with
``oops`` confined to the one entry point that builds it.  This model
therefore builds the SAME dataclass from a simulated scene's idealized body
parameters and inherits everything downstream: the reliability formula, the
hard-zero conditions, the emitted ``TITAN_LIMB`` payload, and the overlay.  A
simulated haze frame consequently exercises the shipped emission rules rather
than a parallel implementation of them, which is the whole point of grading a
navigator against the simulator.

Information boundary.  Every quantity below comes from the navigator view
(``nav_params``): the body's center, its axes, its pixel scale, its phase,
and its illumination direction -- catalog geometry a real pipeline reads from
SPICE.  The ``atmosphere`` block that gives the rendered body its soft haze
limb is truth and is never read here; the envelope radius comes from the same
configured atmosphere height the real model uses, so the predicted envelope is
a deliberate approximation of the rendered haze exactly as it is on a real
frame.  Sim inventory contract: this model reads operator parameters
directly, so the simulated inventory needs no ``center_uv`` key.

Unconfigured scenes.  A body named TITAN that does not carry the parameters
this model needs (its center, its axes, and the pixel scale that turns the
configured atmosphere height into an envelope radius) yields NO model at all,
and, because the simulated body model excludes TITAN unconditionally, no body
model either.  The frame then resolves through the standard generic status
reasons for a scene with nothing to navigate rather than through a crash or a
silently degenerate feature.
"""

from __future__ import annotations

import math

import numpy as np

from spindoctor.config import IMAGE_LOGGER, Config
from spindoctor.nav_model.nav_model import NavModel
from spindoctor.nav_model.nav_model_body import TITAN_BODY_NAME
from spindoctor.nav_model.nav_model_titan import NavModelTitan
from spindoctor.nav_model.simulated.predicted_body import (
    predicted_silhouette,
    predicted_silhouette_bbox,
)
from spindoctor.nav_model.titan_geometry import (
    TitanGeometryInputs,
    occluded_disc_fraction,
    paint_disc,
)
from spindoctor.obs import ObsSnapshotInst
from spindoctor.sim.scene.fields import value_or
from spindoctor.sim.scene.idealized import IdealizedBody, IdealizedStar, NavigatorScene, SceneSun
from spindoctor.sim.shared.body_view import CameraProjection
from spindoctor.sim.shared.stars import DEFAULT_VMAG
from spindoctor.support.constants import PIXEL_CENTER_TO_CORNER_PX
from spindoctor.support.types import NDArrayBoolType

__all__ = ['REQUIRED_SIM_PARAMS', 'NavModelTitanSimulated']


REQUIRED_SIM_PARAMS: tuple[str, ...] = (
    'center_v',
    'center_u',
    'semi_a_px',
    'semi_b_px',
)
"""Body parameters a simulated Titan scene must supply for a model to build.

The center and the two image-plane semi-axes give the predicted disc; the pixel
scale, which the navigator view derives from the body's range and the frame's angular
scale, turns the configured atmosphere height (kilometers) into an envelope radius
(pixels).  A scene missing any of them gets no haze model, which is a legible absence rather than a
degenerate feature.
"""


def _required(value: float | None, key: str) -> float:
    """A body value that :data:`REQUIRED_SIM_PARAMS` lists, which a built model has.

    Parameters:
        value: The value.
        key: The value's key, for the message.

    Returns:
        The value as a float.

    Raises:
        ValueError: If the value is unset, which ``instances_for_obs`` refuses first.
    """
    if value is None:
        raise ValueError(f'a simulated TITAN model needs {key}')
    return float(value)


def _mean_semi_axis_px(body: IdealizedBody) -> float:
    """Mean image-plane semi-axis of a simulated body, in pixels.

    The haze fit works from one circular radius, so the two image-plane
    semi-axes are averaged the way the real model averages the two per-axis
    center resolutions.

    Parameters:
        body: One body of the navigator view.

    Returns:
        The mean semi-axis in pixels.
    """
    return 0.5 * (_required(body.semi_a_px, 'semi_a_px') + _required(body.semi_b_px, 'semi_b_px'))


class NavModelTitanSimulated(NavModelTitan):
    """Haze-envelope NavModel for a simulated Titan.

    Subclasses the catalog-driven model and replaces exactly one thing: how
    the geometry dataclass is obtained.  Feature emission, reliability, the
    hard-zero conditions, and the overlay are inherited unchanged, so a
    simulated frame and a real frame cannot diverge in what a haze feature
    means.

    Parameters:
        name: Model instance name (``'titan_sim:TITAN'``).
        obs: Simulated observation snapshot.
        body_params: The simulated Titan, from ``obs.nav_params.bodies``.
        sibling_bodies: The OTHER bodies of the same navigator view.  A sibling
            with an explicitly nearer ``range_km`` occludes the envelope and
            counts toward the occluded fraction; every sibling, near or far,
            contributes its bounding box to the contaminant mask, because a moon
            beside the limb sits in the symmetry annulus whether it hides anything
            or not.
        sun: The scene's Sun, from ``obs.nav_params.sun``, which lights the body.
        rad_per_px: The angle one frame pixel spans, in radians.
        km_per_pixel: The km one pixel spans at the body.
        oversample: The render's oversampling factor, which the ``auto`` rule's cutoff follows.
        camera_projection: The scene's ``camera_projection``, or None for ``auto``.  Together
            with the plate scale it gives the view in which each sibling is predicted.
        stars: The stars of the same navigator view; those
            brighter than the configured mask limit contribute a masked
            disc, mirroring the real model's catalog queries.
        config: Optional ``Config`` override.
    """

    inputs = 'scene_view'

    def __init__(
        self,
        name: str,
        obs: ObsSnapshotInst,
        body_params: IdealizedBody,
        *,
        sibling_bodies: list[IdealizedBody] | None = None,
        stars: list[IdealizedStar] | None = None,
        rad_per_px: float,
        km_per_pixel: float,
        sun: SceneSun | None = None,
        camera_projection: CameraProjection | None = None,
        oversample: int = 1,
        config: Config | None = None,
    ) -> None:
        super().__init__(name, obs, config=config)
        self._body_params = body_params
        self._rad_per_px = rad_per_px
        self._camera_projection = camera_projection
        self._oversample = oversample
        self._km_per_pixel = km_per_pixel
        self._sun = sun
        self._sibling_bodies: list[IdealizedBody] = list(sibling_bodies or [])
        self._stars: list[IdealizedStar] = list(stars or [])

    @classmethod
    def instances_for_obs(cls, obs: ObsSnapshotInst, *, config: Config) -> list[NavModel]:
        """Return one instance per configured simulated Titan, else none.

        Reads the navigator view (``obs.nav_params``) and never the
        full scene, whose truth keys -- the haze among them -- stay behind
        the information boundary.

        Parameters:
            obs: Observation snapshot.
            config: Configuration passed to the constructed instances.

        Returns:
            One ``NavModelTitanSimulated`` per adequately configured
            simulated Titan; an empty list otherwise.
        """
        nav_params = getattr(obs, 'nav_params', None)
        if not isinstance(nav_params, NavigatorScene):
            return []
        bodies = nav_params.bodies or ()
        stars = list(nav_params.stars or ())
        out: list[NavModel] = []
        for index, body in enumerate(bodies):
            if (body.name or '').upper() != TITAN_BODY_NAME:
                continue
            missing = [key for key in REQUIRED_SIM_PARAMS if getattr(body, key) is None]
            if missing:
                IMAGE_LOGGER.warning(
                    'Simulated TITAN scene omits %s; building no haze model for it',
                    ', '.join(missing),
                )
                continue
            siblings = [other for j, other in enumerate(bodies) if j != index]
            out.append(
                cls(
                    'titan_sim:TITAN',
                    obs,
                    body,
                    sibling_bodies=siblings,
                    stars=stars,
                    sun=nav_params.sun,
                    rad_per_px=nav_params.rad_per_px(),
                    km_per_pixel=nav_params.body_km_per_pixel(index, config),
                    camera_projection=nav_params.camera_projection,
                    oversample=value_or(nav_params.oversample, 1),
                    config=config,
                )
            )
        return out

    @property
    def geometry_inputs(self) -> TitanGeometryInputs:
        """The haze geometry, built from operator parameters on first access."""
        if self._geometry is None:
            self._geometry = self._geometry_from_params()
        return self._geometry

    def _geometry_from_params(self) -> TitanGeometryInputs:
        """Build the geometry dataclass from this scene's idealized parameters.

        The mapping is deliberately the sim analog of each real-frame
        quantity: the disc center is the operator's center shifted into
        extfov coordinates (the pipeline-wide convention for a predicted
        position), the solid radius is the mean image-plane semi-axis, the
        envelope adds the configured atmosphere height through the scene's
        own pixel scale, and the symmetry axis is the illumination direction
        expressed in the fitting library's ``theta`` convention.

        Returns:
            The fully-populated :class:`TitanGeometryInputs`.
        """
        params = self._body_params
        titan_config = self._config.sky.titan
        margin_v = int(self.obs.extfov_margin_v)
        margin_u = int(self.obs.extfov_margin_u)
        extfov_shape_vu = (int(self.obs.extdata_shape_vu[0]), int(self.obs.extdata_shape_vu[1]))
        window_px = float(max(margin_v, margin_u))
        center_vu = (
            _required(params.center_v, 'center_v') - PIXEL_CENTER_TO_CORNER_PX + margin_v,
            _required(params.center_u, 'center_u') - PIXEL_CENTER_TO_CORNER_PX + margin_u,
        )
        km_per_px = self._km_per_pixel
        r_solid_px = _mean_semi_axis_px(params)
        r_env_px = r_solid_px + titan_config.atmosphere_height / km_per_px
        illumination_deg, phase_deg = params.light_angles(
            self._sun,
            (int(self.obs.data_shape_v), int(self.obs.data_shape_u)),
            self._rad_per_px,
        )
        theta_rad, axis_degenerate = self._symmetry_axis(
            r_solid_px=r_solid_px,
            phase_deg=phase_deg,
            illumination_deg=illumination_deg,
            axis_min_offset_px=titan_config.navigation.axis_min_offset_px,
        )
        contaminant, occluded_fraction = self._contaminant_mask(
            extfov_shape_vu=extfov_shape_vu,
            margin_vu=(margin_v, margin_u),
            center_vu=center_vu,
            r_env_px=r_env_px,
        )
        reach = math.ceil(r_env_px)
        return TitanGeometryInputs(
            predicted_center_vu=center_vu,
            r_solid_px=r_solid_px,
            r_env_px=r_env_px,
            km_per_px=km_per_px,
            phase_deg=phase_deg,
            theta_rad=theta_rad,
            axis_degenerate=axis_degenerate,
            occluded_fraction=occluded_fraction,
            contaminant_mask=contaminant,
            extfov_shape_vu=extfov_shape_vu,
            window_px=window_px,
            extfov_margin_vu=(float(margin_v), float(margin_u)),
            bbox_extfov_vu=(
                math.floor(center_vu[0]) - reach,
                math.floor(center_vu[1]) - reach,
                math.ceil(center_vu[0]) + reach + 1,
                math.ceil(center_vu[1]) + reach + 1,
            ),
            subject_range_km=float('inf') if params.range_km is None else float(params.range_km),
            filters=(),
        )

    @staticmethod
    def _symmetry_axis(
        *,
        r_solid_px: float,
        phase_deg: float,
        illumination_deg: float,
        axis_min_offset_px: float,
    ) -> tuple[float, bool]:
        """Return ``(theta_rad, axis_degenerate)`` for a simulated body.

        The renderer states the in-plane light direction directly, so the
        sub-solar image direction needs no backplane: the scene's
        illumination angle runs from the top of the image clockwise
        toward the right, while the fitting library's ``theta`` has
        ``a_hat = (sin theta, cos theta)`` pointing sunward, which is the
        same direction a quarter turn earlier.

        Degeneracy mirrors the real model's test rather than restating it:
        the sub-solar point of a sphere at phase ``p`` projects
        ``R sin(p)`` from the disc center, so a phase near zero puts it
        inside the same ``axis_min_offset_px`` the backplane search uses,
        on a disc that is rotationally symmetric anyway.

        Parameters:
            r_solid_px: The solid-body radius in pixels.
            phase_deg: Phase angle in degrees.
            illumination_deg: The image-plane direction of the light, in degrees.
            axis_min_offset_px: Offset below which the axis is degenerate.

        Returns:
            ``(theta_rad, axis_degenerate)``.
        """
        offset_px = r_solid_px * abs(math.sin(math.radians(phase_deg)))
        if offset_px < axis_min_offset_px:
            return 0.0, True
        illumination_rad = math.radians(float(illumination_deg))
        return illumination_rad - 0.5 * math.pi, False

    def _contaminant_mask(
        self,
        *,
        extfov_shape_vu: tuple[int, int],
        margin_vu: tuple[int, int],
        center_vu: tuple[float, float],
        r_env_px: float,
    ) -> tuple[NDArrayBoolType | None, float]:
        """Build the contaminant mask and the occluded fraction for a sim scene.

        Three of the real model's four components have sim analogs and are
        built here: nearer-sibling occlusion (the same explicit-range rule
        the simulated body model applies), the bounding boxes of every other
        body in the scene, and discs over stars
        brighter than the configured mask limit.  Ring occlusion has no
        analog -- the simulated ring system is a separate scene element with
        no depth relation to a body -- so it contributes nothing, and a
        simulated frame simply cannot exercise that path.  Each sibling's
        silhouette and box come from the predicted silhouette the simulated
        body model draws for the same body, in
        :mod:`~spindoctor.nav_model.simulated.predicted_body`.

        Parameters:
            extfov_shape_vu: ``(rows, columns)`` of the extended frame.
            margin_vu: ``(margin_v, margin_u)`` extfov margins.
            center_vu: Envelope center in extfov coordinates.
            r_env_px: Envelope radius in pixels.

        Returns:
            ``(mask, occluded_fraction)``; the mask is None when nothing is
            masked.
        """
        nav_config = self._config.sky.titan.navigation
        data_shape = (int(self.obs.data_shape_v), int(self.obs.data_shape_u))
        occluder_ext: NDArrayBoolType = np.zeros(extfov_shape_vu, dtype=bool)
        contaminant_ext: NDArrayBoolType = np.zeros(extfov_shape_vu, dtype=bool)
        own_range = self._body_params.range_km
        for sibling in self._sibling_bodies:
            sibling_range = sibling.range_km
            nearer = (
                own_range is not None
                and sibling_range is not None
                and float(sibling_range) < float(own_range)
            )
            view = sibling.perspective_view(
                self._camera_projection,
                data_shape,
                self._rad_per_px,
                oversample=self._oversample,
            )
            if nearer:
                occluder_ext |= predicted_silhouette(
                    sibling, data_shape, margin_vu=margin_vu, view=view
                )
            self._paint_sibling_box(
                contaminant_ext,
                predicted_silhouette_bbox(sibling, data_shape, margin_vu=margin_vu, view=view),
                margin_vu,
            )
        contaminant_ext |= occluder_ext
        vmag_limit = nav_config.star_mask_vmag_limit
        radius_px = nav_config.star_mask_radius_px
        for star in self._stars:
            # A star that leaves its magnitude out takes the default magnitude, as
            # the renderer and the simulated star model give it.
            if (DEFAULT_VMAG if star.vmag is None else star.vmag) > vmag_limit:
                continue
            star_v, star_u = star.position_vu(data_shape)
            # A scene states a star's position as a pixel corner and the disc is
            # painted against pixel centric grids, so the half pixel comes off
            # before the extfov margins go on -- the same conversion the
            # catalog-driven model makes for its own star discs.
            paint_disc(
                contaminant_ext,
                (
                    star_v - PIXEL_CENTER_TO_CORNER_PX + margin_vu[0],
                    star_u - PIXEL_CENTER_TO_CORNER_PX + margin_vu[1],
                ),
                radius_px,
            )
        fraction = occluded_disc_fraction(occluder_ext, center_vu, r_env_px)
        return (contaminant_ext if contaminant_ext.any() else None), fraction

    @staticmethod
    def _paint_sibling_box(
        mask: NDArrayBoolType,
        bbox_vu: tuple[int, int, int, int] | None,
        margin_vu: tuple[int, int],
    ) -> None:
        """Paint one sibling body's bounding box into the contaminant mask.

        Range order is deliberately ignored, exactly as on a real frame: a
        moon behind Titan occludes nothing, but its visible sliver beside
        the limb sits squarely in the symmetry annulus and in the arc rays.
        The box is the bounding box of the part of the sibling's predicted
        silhouette that falls on the extended frame, so it holds the body at
        whatever center, shape, and rotation that prediction gives it, and
        reaches into the extfov margin where the body runs past the frame
        edge.

        Parameters:
            mask: Extfov-shaped contaminant mask, modified in place.
            bbox_vu: ``(v_min, v_max, u_min, u_max)``, the inclusive
                frame-pixel bounds of the sibling's predicted silhouette on
                the extended frame, or None when it covers no pixel there.
            margin_vu: ``(margin_v, margin_u)`` extfov margins.
        """
        if bbox_vu is None:
            return
        v_min, v_max, u_min, u_max = bbox_vu
        mask[
            v_min + margin_vu[0] : v_max + margin_vu[0] + 1,
            u_min + margin_vu[1] : u_max + margin_vu[1] + 1,
        ] = True
