"""What one render of a scene will do, resolved once before any stage runs.

Several render settings depend on more than one scene key, on the emulated camera's
catalog entry, and on the groups of camera defaults the ``artifacts.instrument_defaults``
switch turns on.
:func:`resolve_render_settings` works every one of them out once per render and returns
them as one frozen :class:`RenderSettings`, which the render carries on its
:class:`~spindoctor.sim.render.stages.SimFrame`.  Every stage reads its settings from
the record, and the scene editor asks the same function what a scene will do.

This module is the only reader of the ``instrument_defaults`` switch in the renderer.
The switch turns on the camera's cataloged defaults in four groups
(:data:`~spindoctor.sim.scene.truth_artifacts.INSTRUMENT_DEFAULT_GROUPS`): ``optics``,
the PSF kernel and distortion residual, decided here; ``noise``, the shot noise, read
noise, dark current, calibration residuals, and vidicon read noise; ``cosmic_rays``, the
cosmic-ray rate, readout dwell, deposit, and spread; and ``detector_artifacts``, the
detector artifact modes the camera's entry lists.  The last three are decided in
:func:`~spindoctor.sim.render.detector.params.resolve_detector_params`, which only this
module calls.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from spindoctor.schema import parse
from spindoctor.sim.artifact_modes import (
    STRUCTURED_LOSS_ORDER,
    TELEMETRY_POST_LOSS_ORDER,
    TELEMETRY_PRE_LOSS_ORDER,
)
from spindoctor.sim.instruments.navigator_link import navigator_matched_psf
from spindoctor.sim.instruments.resolvers import (
    mode_available,
    resolve_distortion_residual,
    resolve_mode_with_catalog,
    resolve_psf_kernel,
    resolve_psf_truncation_px,
)
from spindoctor.sim.render.detector.params import DetectorParams, resolve_detector_params
from spindoctor.sim.render.optics.psf import binned_psf_kernel
from spindoctor.sim.render.optics.stage import optics_margin_px
from spindoctor.sim.scene.fields import scene_binning, scene_value
from spindoctor.sim.scene.truth_artifacts import instrument_default_groups
from spindoctor.sim.scene.truth_optics import Optics

__all__ = ['RenderSettings', 'resolve_render_settings']

# The oversampling factor of a scene whose PSF is active and that sets none.
_PSF_OVERSAMPLE = 4


@dataclass(frozen=True)
class RenderSettings:
    """The resolved settings of one render.

    Parameters:
        oversample: The radiance grid's oversampling factor (see
            :func:`resolve_render_settings`).
        margin_px: How many detector pixels the planes extend past the frame on each
            side, as far as the optics carry light into the frame (see
            :func:`~spindoctor.sim.render.optics.stage.optics_margin_px`).
        preview: Whether this is the scene editor's fast preview (see
            :func:`~spindoctor.sim.render.driver.render_scene`).
        psf: The whole-scene PSF block the optics stage applies, in detector pixels,
            or None when no PSF is active.
        psf_truncation_px: The camera's PSF truncation radius, in detector pixels.
        distortion: The residual distortion block the optics stage applies, or None
            when the render applies none.
        detector: The resolved detector parameters, among them the active detector
            artifact modes with their resolved configurations.
        telemetry_modes: The resolved configuration of each telemetry artifact mode the
            scene sets and its camera offers, keyed by mode name.
    """

    oversample: int
    margin_px: int
    preview: bool
    psf: Mapping[str, Any] | None
    psf_truncation_px: int
    distortion: Mapping[str, Any] | None
    detector: DetectorParams
    telemetry_modes: Mapping[str, dict[str, Any]]

    @property
    def psf_sigma(self) -> float:
        """The PSF core's sigma along its wider axis in detector pixels, 0 for no PSF."""
        if self.psf is None:
            return 0.0
        sigma_v = float(self.psf['sigma_v'])
        return max(sigma_v, float(scene_value(self.psf, 'sigma_u', sigma_v)))


def resolve_render_settings(params: Mapping[str, Any], *, preview: bool = False) -> RenderSettings:
    """Resolve what a render of a scene will do.

    The PSF is an explicit ``optics.psf`` block, else the camera's cataloged kernel
    when ``instrument_defaults`` turns on the ``optics`` group, else none.  The
    distortion follows the same rule with ``optics.distortion`` and the camera's
    measured residual; the fast preview applies none.  The detector's noise, cosmic
    rays, and artifact modes follow their own groups (see
    :func:`~spindoctor.sim.render.detector.params.resolve_detector_params`).  An
    explicit ``oversample`` key sets the oversampling factor.  Otherwise a render with
    an active PSF oversamples 4 times so the convolution resolves sub-pixel edge
    structure, and one without renders on the detector grid; the fast preview always
    renders on the detector grid.

    Parameters:
        params: The full, validated scene mapping.
        preview: Whether the render is the scene editor's fast preview.

    Returns:
        The render's settings.

    Raises:
        ~spindoctor.sim.render.detector.params.DetectorParamError: If the scene
            selects a detector configuration its camera does not catalog.
    """
    artifacts = params.get('artifacts') or {}
    groups = instrument_default_groups(artifacts.get('instrument_defaults'))
    optics_defaults = 'optics' in groups
    instrument = params.get('instrument')
    psf = _resolve_psf(params, optics_defaults=optics_defaults)
    distortion = None if preview else _resolve_distortion(params, optics_defaults=optics_defaults)
    explicit = params.get('oversample')
    if preview:
        oversample = 1
    elif explicit is not None:
        oversample = max(1, int(explicit))
    else:
        oversample = _PSF_OVERSAMPLE if psf is not None else 1
    psf_truncation_px = resolve_psf_truncation_px(instrument)
    return RenderSettings(
        oversample=oversample,
        margin_px=optics_margin_px(
            parse(Optics, params['optics'], source='optics') if params.get('optics') else None,
            roll_deg=float(params.get('offset_rotation_deg', 0.0)),
            random_seed=int(params.get('random_seed', 0)),
            frame_size=(int(params.get('size_v', 0)), int(params.get('size_u', 0))),
            psf_truncation_px=psf_truncation_px if psf is not None else None,
            distortion=distortion,
            oversample=oversample,
        ),
        preview=preview,
        psf=psf,
        psf_truncation_px=psf_truncation_px,
        distortion=distortion,
        detector=resolve_detector_params(params, default_groups=groups),
        telemetry_modes=_resolve_telemetry_modes(artifacts, instrument),
    )


def _resolve_psf(params: Mapping[str, Any], *, optics_defaults: bool) -> dict[str, Any] | None:
    """The PSF block to apply: an explicit ``optics.psf``, else the catalog kernel.

    An explicit block wins; the authored navigator-matched form
    (``{match_navigator: true}``) resolves to the navigator's own Gaussian at the
    emulated instrument's configured ``star_psf_sigma``.  Otherwise the ``optics``
    group supplies the instrument's empirical kernel from the catalog, widened to a
    binned frame's pixels.  Absent both, there is no PSF.

    Parameters:
        params: The full scene mapping.
        optics_defaults: Whether the scene turns on the camera's ``optics`` group.

    Returns:
        The resolved PSF parameter mapping, or None when no PSF is active.
    """
    optics = params.get('optics') or {}
    explicit = optics.get('psf')
    if isinstance(explicit, dict):
        if explicit.get('match_navigator'):
            return navigator_matched_psf(params)
        return explicit
    if optics_defaults:
        kernel = resolve_psf_kernel(params.get('instrument'))
        if kernel is not None:
            # The catalog kernel is native; a binned frame's pixels are larger.
            return binned_psf_kernel(dataclasses.asdict(kernel), scene_binning(params))
    return None


def _resolve_distortion(
    params: Mapping[str, Any], *, optics_defaults: bool
) -> dict[str, Any] | None:
    """The distortion block to apply: an explicit ``optics.distortion``, else the residual.

    An explicit block wins; otherwise the ``optics`` group supplies the catalog's
    measured residual distortion: the radial ``k1`` and ``k2`` coefficients and the
    non-radial wander RMS from the star-field distortion analysis.

    Parameters:
        params: The full scene mapping.
        optics_defaults: Whether the scene turns on the camera's ``optics`` group.

    Returns:
        The resolved distortion parameter mapping, or None when no distortion is
        active.
    """
    optics = params.get('optics') or {}
    explicit = optics.get('distortion')
    if isinstance(explicit, dict):
        return explicit
    if not optics_defaults:
        return None
    instrument = params.get('instrument')
    if instrument is None:
        return None
    residual = resolve_distortion_residual(instrument)
    if residual is None:
        return None
    # k1 and k2 act on the radius normalized to the frame, so a full binned
    # frame keeps them; the non-radial wander is in native pixels.
    return {
        'k1': residual.k1,
        'k2': residual.k2,
        'nonradial_rms_px': residual.nonradial_rms_px / scene_binning(params),
    }


def _resolve_telemetry_modes(
    artifacts: Mapping[str, Any], instrument: str | None
) -> dict[str, dict[str, Any]]:
    """Resolve each telemetry artifact mode the scene sets and its camera offers.

    Parameters:
        artifacts: The scene's ``artifacts`` block.
        instrument: The sim instrument name, for the catalog lookup.

    Returns:
        Each mode's resolved configuration, keyed by mode name.
    """
    modes: dict[str, dict[str, Any]] = {}
    for name in (
        'truth_window',
        *TELEMETRY_PRE_LOSS_ORDER,
        *STRUCTURED_LOSS_ORDER,
        *TELEMETRY_POST_LOSS_ORDER,
    ):
        raw = artifacts.get(name)
        if raw is not None and mode_available(name, instrument):
            modes[name] = resolve_mode_with_catalog(name, raw, instrument)
    return modes
