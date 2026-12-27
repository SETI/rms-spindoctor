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

from spindoctor.sim.artifact_modes import TELEMETRY_MODE_ORDER
from spindoctor.sim.artifact_modes.params import mode_scene_map
from spindoctor.sim.instruments.catalog import load_instrument_catalog
from spindoctor.sim.instruments.navigator_link import navigator_matched_psf
from spindoctor.sim.instruments.passbands import filter_psf_kernel
from spindoctor.sim.instruments.resolvers import (
    mode_available,
    resolve_distortion_residual,
    resolve_mode_with_catalog,
    resolve_psf_truncation_px,
)
from spindoctor.sim.instruments.schema import MoffatWing, PsfKernel
from spindoctor.sim.render.detector.params import DetectorParams, resolve_detector_params
from spindoctor.sim.render.optics.distortion import CameraMap
from spindoctor.sim.render.optics.psf import binned_psf_kernel
from spindoctor.sim.render.optics.stage import optics_margin_px
from spindoctor.sim.render.radiance.compose import star_broadening_margin_px
from spindoctor.sim.render.raw_grid import scene_raw_grid
from spindoctor.sim.render.stages import RenderGrid
from spindoctor.sim.scene.declare import declared_value
from spindoctor.sim.scene.fields import DEFAULT_BINNING, value_or
from spindoctor.sim.scene.truth import Scene
from spindoctor.sim.scene.truth_artifacts import artifacts_mode_maps, instrument_default_groups
from spindoctor.sim.scene.truth_optics import (
    OpticsDistortion,
    OpticsPsf,
    OpticsPsfJitter,
    OpticsSmear,
)

__all__ = ['RenderSettings', 'resolve_render_settings']

# The oversampling factor of a scene whose PSF is active and that sets none.
_PSF_OVERSAMPLE = 4


@dataclass(frozen=True)
class RenderSettings:
    """The resolved settings of one render.

    Parameters:
        instrument: The emulated camera's catalog name, with an alias or an unset
            instrument resolved (``generic`` for the generic entry).
        grid: The grid the radiance is drawn on, with its oversampling factor (see
            :func:`resolve_render_settings`).
        margin_px: How many detector pixels the planes extend past the frame on each
            side: as far as the optics carry light into the frame (see
            :func:`~spindoctor.sim.render.optics.stage.optics_margin_px`), plus, for a
            camera that broadens a bright star's core, the reach of that spread (see
            :func:`~spindoctor.sim.render.radiance.compose.star_broadening_margin_px`) and,
            for a full frame carried to a raw grid, the reach of the raw pixels' footprints
            (:attr:`~spindoctor.sim.render.raw_grid.RawGridMap.reach_px`).
        preview: Whether this is the scene editor's fast preview (see
            :func:`~spindoctor.sim.render.driver.render_scene`).
        psf: The whole-scene PSF kernel the optics stage applies, radii in detector
            pixels, or None when no PSF is active.
        psf_truncation_px: The camera's PSF truncation radius, in detector pixels.
        psf_jitter: The pointing track folded into the PSF kernel, or None.
        distortion: The residual distortion block the optics stage applies, or None
            when the render applies none.
        camera_map: The camera map through which a simulated twin is warped, or None (see
            :mod:`~spindoctor.sim.render.optics.distortion`).
        smear: The scene's motion-smear entries, which the optics stage applies; empty
            for a scene without smear.
        detector: The resolved detector parameters, among them the active detector
            artifact modes with their resolved configurations.
        telemetry_modes: The resolved configuration of each telemetry artifact mode the
            scene sets and its camera offers, keyed by mode name, in slot order.
    """

    instrument: str
    grid: RenderGrid
    margin_px: int
    preview: bool
    psf: PsfKernel | None
    psf_truncation_px: int
    psf_jitter: OpticsPsfJitter | None
    distortion: OpticsDistortion | None
    camera_map: CameraMap | None
    smear: tuple[OpticsSmear, ...]
    detector: DetectorParams
    telemetry_modes: Mapping[str, dict[str, Any]]

    @property
    def psf_sigma(self) -> float:
        """The PSF core's sigma along its wider axis in detector pixels, 0 for no PSF."""
        if self.psf is None:
            return 0.0
        return max(float(self.psf.sigma_v), float(self.psf.sigma_u))

    @property
    def differential_smear(self) -> bool:
        """Whether the smear moves one class of object apart from the others.

        A smear entry for the stars, the bodies, or the rings alone makes the smear
        differential, and the radiance stage then draws each class into a layer of its
        own (:class:`~spindoctor.sim.render.stages.RadianceLayers`).
        """
        return any(declared_value(entry, 'object_class') != 'all' for entry in self.smear)

    def log_lines(self) -> list[str]:
        """Format the settings as lines for a log, a window, or a terminal.

        The lines list the resolved instrument entry, readout binning, oversampling,
        PSF, distortion, detector parameters, the active detector and telemetry artifact
        modes with their configurations, and the seeds.

        Returns:
            One line per item, each without a trailing newline.
        """
        det = self.detector
        lines = [
            f'Instrument: {self.instrument} (detector {det.detector_id}, '
            f'{det.detector_model}, {det.data_units})',
            f'Binning: {det.binning}',
            f'Oversampling: {self.grid.factor}, frame margin {self.margin_px} px'
            + (', fast preview' if self.preview else ''),
            f'PSF: {_format_block(self.psf)}, truncation {self.psf_truncation_px} px',
            f'Distortion: {_format_block(self.distortion)}',
            *(['Camera map: the real camera'] if self.camera_map is not None else []),
            _detector_line(det),
        ]
        if self.psf_jitter is not None:
            lines.insert(4, f'PSF jitter: {_format_block(self.psf_jitter)}')
        for name, cfg in sorted(det.detector_modes.items()):
            lines.append(f'Detector mode {name}: {_format_block(cfg)}')
        for name, cfg in sorted(self.telemetry_modes.items()):
            lines.append(f'Telemetry mode {name}: {_format_block(cfg)}')
        lines.append(f'Seeds: random_seed {det.random_seed}, noise_seed {det.noise_seed}')
        return lines


def _detector_line(det: DetectorParams) -> str:
    """Format the detector parameters the render's chain applies on one line.

    The CCD chain's full well is that of a frame pixel, ``binning**2`` native wells.
    The CCD chain works in electrons and applies a read noise in electrons plus shot
    noise.  The vidicon chain works in DN and applies a per-line and a per-pixel read
    noise in DN, so its line gives those two and a full scale in DN.

    Parameters:
        det: The resolved detector parameters.

    Returns:
        The line, without a trailing newline.
    """
    if det.detector_model == 'vidicon':
        noise = (
            f'line read noise {det.vidicon_read_noise_line_dn:g} DN, '
            f'pixel read noise {det.vidicon_read_noise_pixel_dn:g} DN'
        )
        shot = ''
        well = f'full scale {det.full_well_dn:g} DN'
    else:
        noise = f'read noise {det.read_noise_e:g} e'
        well = f'full well {det.full_well_e * det.binning**2:g} e'
        shot = f'shot noise {"on" if det.poisson else "off"}, '
    return (
        f'Detector: exposure {det.exposure_sec:g} s, gain {det.gain_e_per_dn:g} e/DN, '
        f'{noise}, bias {det.bias_dn:g} DN, '
        f'saturation {det.saturation_dn:g} DN, {well}, '
        f'dark current {det.dark_current_e_per_sec:g} e/s, '
        f'cosmic rays {det.cosmic_ray_events_per_pixel_per_sec:g} /px/s, '
        f'{shot}quantization {det.quantization}, missing data {det.missing_data_rate:g}'
    )


def _format_block(
    block: Mapping[str, Any] | PsfKernel | OpticsDistortion | OpticsPsfJitter | None,
) -> str:
    """Format one resolved configuration block on a line.

    An absent block reads ``none`` and an empty one ``default``; any other lists the
    keys it sets.
    """
    if block is None:
        return 'none'
    values = (
        {k: v for k, v in dataclasses.asdict(block).items() if v is not None}
        if dataclasses.is_dataclass(block)
        else block
    )
    return ', '.join(f'{key}={values[key]}' for key in sorted(values)) or 'default'


def resolve_render_settings(
    scene: Scene, *, preview: bool = False, camera_map: CameraMap | None = None
) -> RenderSettings:
    """Resolve what a render of a scene will do.

    The PSF is an explicit ``optics.psf`` block, else the camera's cataloged kernel
    when ``instrument_defaults`` turns on the ``optics`` group, else none.  The
    distortion follows the same rule with ``optics.distortion`` and the camera's
    measured residual, except that a simulated twin takes only an explicit block (see
    :func:`_resolve_distortion`); the fast preview leaves out both it and the camera map.
    The detector's noise, cosmic
    rays, and artifact modes follow their own groups (see
    :func:`~spindoctor.sim.render.detector.params.resolve_detector_params`).  An
    explicit ``oversample`` key sets the oversampling factor.  Otherwise a render with
    an active PSF oversamples 4 times so the convolution resolves sub-pixel edge
    structure, and one without renders on the detector grid; the fast preview always
    renders on the detector grid.

    Parameters:
        scene: The typed scene, which carries the validator's checks of the camera's
            catalog.
        preview: Whether the render is the scene editor's fast preview.
        camera_map: The camera map through which a simulated twin is warped, or None.

    Returns:
        The render's settings.
    """
    artifacts = scene.artifacts
    groups = instrument_default_groups(
        declared_value(artifacts, 'instrument_defaults') if artifacts is not None else None
    )
    optics_defaults = 'optics' in groups
    psf = _resolve_psf(scene, optics_defaults=optics_defaults)
    distortion = None if preview else _resolve_distortion(scene, optics_defaults=optics_defaults)
    if preview:
        camera_map = None
        oversample = 1
    elif scene.oversample is not None:
        oversample = max(1, int(scene.oversample))
    else:
        oversample = _PSF_OVERSAMPLE if psf is not None else 1
    psf_truncation_px = resolve_psf_truncation_px(scene.instrument)
    grid = RenderGrid((int(scene.size_v), int(scene.size_u)), oversample)
    psf_sigma = 0.0 if psf is None else max(float(psf.sigma_v), float(psf.sigma_u))
    raw_map = scene_raw_grid(scene)
    return RenderSettings(
        instrument=load_instrument_catalog().canonical_name(scene.instrument),
        grid=grid,
        margin_px=optics_margin_px(
            scene.optics,
            roll_deg=float(declared_value(scene, 'offset_rotation_deg')),
            random_seed=scene.random_seed,
            psf_truncation_px=psf_truncation_px if psf is not None else None,
            distortion=distortion,
            grid=grid,
            camera_map=camera_map,
        )
        + star_broadening_margin_px(scene, grid, psf_sigma)
        + (0 if raw_map is None else raw_map.reach_px),
        preview=preview,
        psf=psf,
        psf_truncation_px=psf_truncation_px,
        psf_jitter=_resolve_psf_jitter(scene),
        distortion=distortion,
        camera_map=camera_map,
        smear=tuple(scene.optics.smear or ()) if scene.optics is not None else (),
        detector=resolve_detector_params(scene, default_groups=groups),
        telemetry_modes=_resolve_telemetry_modes(scene),
    )


def _resolve_psf(scene: Scene, *, optics_defaults: bool) -> PsfKernel | None:
    """The PSF kernel to apply: an explicit ``optics.psf``, else the catalog kernel.

    An explicit block wins, as a Gaussian core with a Moffat wing; the authored
    navigator-matched form (``{match_navigator: true}``) resolves to the navigator's own
    Gaussian at the emulated instrument's configured ``star_psf_sigma``.  Otherwise the
    ``optics`` group supplies the instrument's empirical kernel from the catalog, for the
    scene's filter when it sets one, with the wing of the form stated by its entry,
    restated in a binned frame's pixels.
    Absent both, the frame is not blurred.

    Parameters:
        scene: The typed scene.
        optics_defaults: Whether the scene turns on the camera's ``optics`` group.

    Returns:
        The resolved PSF kernel, or None when no PSF is active.
    """
    explicit = scene.optics.psf if scene.optics is not None else None
    if explicit is not None:
        return _scene_psf_kernel(
            navigator_matched_psf(scene) if explicit.match_navigator else explicit
        )
    if optics_defaults:
        kernel = filter_psf_kernel(
            scene.instrument, scene.detector.filter if scene.detector else None
        )
        if kernel is not None:
            # The catalog kernel is native; a binned frame's pixels are larger.
            binning = value_or(scene.detector.binning if scene.detector else None, DEFAULT_BINNING)
            return binned_psf_kernel(kernel, binning)
    return None


def _resolve_psf_jitter(scene: Scene) -> OpticsPsfJitter | None:
    """The pointing track of an explicit ``optics.psf`` block, or None."""
    explicit = scene.optics.psf if scene.optics is not None else None
    return explicit.jitter if explicit is not None else None


def _scene_psf_kernel(psf: OpticsPsf) -> PsfKernel:
    """The kernel of a scene's ``optics.psf`` block: a Gaussian core and a Moffat wing.

    Parameters:
        psf: The scene's block, with ``sigma_v`` stated.

    Returns:
        The kernel, ``sigma_u`` equal to ``sigma_v`` when the block leaves it out and the
        wing's keys at their defaults when the block leaves them out.
    """
    sigma_v = float(declared_value(psf, 'sigma_v'))
    return PsfKernel(
        sigma_v=sigma_v,
        sigma_u=float(value_or(psf.sigma_u, sigma_v)),
        w=float(declared_value(psf, 'w')),
        wing=MoffatWing(
            form='moffat',
            r0=float(declared_value(psf, 'r0')),
            n=float(declared_value(psf, 'n')),
        ),
    )


def _resolve_distortion(scene: Scene, *, optics_defaults: bool) -> OpticsDistortion | None:
    """The distortion block to apply: an explicit ``optics.distortion``, else the residual.

    An explicit block wins; otherwise the ``optics`` group supplies the catalog's
    measured residual distortion: the radial ``k1`` and ``k2`` coefficients and the
    non-radial wander RMS from the star-field distortion analysis.

    A simulated twin (a scene that sets a ``real_frame``) is warped through the
    navigator's own camera model, so the camera's measured residual, which stands for
    what that model leaves out, is not applied to it.  An explicit block is applied, as
    distortion that the navigator does not model, composed after the camera map.

    Parameters:
        scene: The typed scene.
        optics_defaults: Whether the scene turns on the camera's ``optics`` group.

    Returns:
        The resolved distortion block, or None when no distortion is active.
    """
    explicit = scene.optics.distortion if scene.optics is not None else None
    if explicit is not None:
        return explicit
    if not optics_defaults or scene.real_frame is not None:
        return None
    residual = resolve_distortion_residual(scene.instrument)
    if residual is None:
        return None
    binning = value_or(scene.detector.binning if scene.detector else None, DEFAULT_BINNING)
    # k1 and k2 act on the radius normalized to the frame, so a full binned
    # frame keeps them; the non-radial wander is in native pixels.
    return OpticsDistortion(
        k1=residual.k1,
        k2=residual.k2,
        nonradial_rms_px=residual.nonradial_rms_px / binning,
    )


def _resolve_telemetry_modes(scene: Scene) -> dict[str, dict[str, Any]]:
    """Resolve each telemetry artifact mode the scene sets and its camera offers.

    Parameters:
        scene: The typed scene.

    Returns:
        Each mode's resolved configuration, keyed by mode name.
    """
    if scene.artifacts is None:
        return {}
    sets = artifacts_mode_maps(scene.artifacts)
    modes: dict[str, dict[str, Any]] = {}
    for name in TELEMETRY_MODE_ORDER:
        if name in sets and mode_available(name, scene.instrument):
            modes[name] = resolve_mode_with_catalog(
                name, mode_scene_map(sets[name]), scene.instrument
            )
    return modes
