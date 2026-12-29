"""Resolved detector parameters for one scene render.

:class:`DetectorParams` collapses the emulated instrument's detector defaults
(:mod:`spindoctor.sim.instruments.resolvers`), the scene ``detector`` / ``noise``
blocks, and the ``artifacts.instrument_defaults`` switch into one flat, resolved view.
A render resolves it once, as part of its settings
(:func:`~spindoctor.sim.render.settings.resolve_render_settings`, which reads the
switch), and the detector and telemetry stages read it from there.  It reads nothing
from the navigator's configuration, so a scene's frame follows the instrument entry and
the scene alone, whatever the navigator believes about the camera.

A scene's ``detector`` key replaces the instrument entry's value.  The entry's gain,
bias, ADC ceiling, full well, signal scale, and missing-data rate apply whatever
``instrument_defaults`` says.  Three of the switch's groups act here.  The ``noise``
group supplies the entry's Poisson shot noise, read noise, dark current, calibration
residuals, vidicon read noise, and a vidicon frame's drawn sky level and sky pattern;
the ``cosmic_rays`` group its cosmic-ray rate, readout dwell, deposit, and spread
(radiation on the detector is physics of the environment, not a transmission defect;
every CCD entry records either a cohort-measured rate or a retained zero); and the
``detector_artifacts`` group the artifact modes the entry lists under
``artifact_modes.instrument_defaults``.  Each term resolves in this order, highest first:
an explicit scene ``noise`` key, then the detector default when the term's group is on,
then the disabled floor (physical-chain artifacts default to zero so an unconfigured scene
renders a clean DN frame, per the stage-activation rule).  The missing-data loss modes are
transmission artifacts, not physical-chain noise, and no group turns them on.

A vidicon frame's bias is its raw dark level.  A scene bias (``detector.bias_dn``) above
the entry's bias raises the camera's per-pixel read-noise variance by the entry's slope
(``read_noise_pixel_dn2_per_bias_dn``) for each DN.  A scene bias below the entry's bias
lowers the variance by the same amount for each DN.  A scene per-pixel noise
(``noise.vidicon.read_noise_pixel_dn``) sets the frame's per-pixel noise outright.

The ``noise.read_noise_dn`` key is a DN value, converted to electrons through
the resolved gain, so a scene that pins a DN read-noise level gets exactly that
DN-level behavior out of the electron chain.  On the CCD chain a signal of 1.0
deposits the entry's ``signal_full_scale_e`` over the reference exposure, so the well
sets only where pixels clip; a scene ``detector.signal_full_scale_frac`` asks instead
for that fraction of the well.  On the vidicon chain of a camera whose entry states a DN
scale, a signal of 1.0 deposits that scale times the exposure times the inverse square of
the Sun distance over the reference distance, in DN.  On any other vidicon chain,
``signal_full_scale_frac`` is the fraction of the DN full scale a signal of 1.0 fills,
whatever the exposure.  A scene
``detector.full_well_dn`` sets the well of either chain in DN; the CCD chain converts it
to electrons through the resolved gain.  A scene
``detector.filter`` replaces the reference exposure with the one the filter's
measured throughput implies (:mod:`spindoctor.sim.instruments.resolvers`).  On a camera
whose filter table states a reference Sun distance, every scene does so, with the
camera's clear combination when it sets no filter, and the rate follows the inverse
square of the scene's Sun distance
(:mod:`spindoctor.sim.instruments.sun_distance`).  Such a camera's entry leaves out
``signal_full_scale_e`` and ``exposure_ref_sec``. A signal of 1.0 deposits that rate over a
reference exposure of one second.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, TypedDict

import numpy as np

from spindoctor.sim.artifact_modes import ARTIFACT_MODES, DETECTOR_MODE_ORDER
from spindoctor.sim.artifact_modes.params import PROBABILITY, mode_scene_map
from spindoctor.sim.instruments.resolvers import (
    has_surface_scale,
    instrument_default_modes,
    mode_available,
    resolve_calibrated_sky_if,
    resolve_calibration_polarizer_factor,
    resolve_data_units,
    resolve_detector_defaults,
    resolve_detector_id,
    resolve_downlink_table,
    resolve_filter_throughput,
    resolve_mode_with_catalog,
    resolve_native_frame_size_px,
    resolve_surface_rate,
    resolve_vidicon_dn_scale,
    shutter_offset_profile,
)
from spindoctor.sim.instruments.schema_detector import Detector, VidiconChain
from spindoctor.sim.instruments.sun_distance import resolve_sun_distance_au
from spindoctor.sim.render.detector.sqrt_lut import DownlinkCurve, resolve_sqrt_lut
from spindoctor.sim.render.detector.vidicon import frame_sky_dn
from spindoctor.sim.scene.declare import declared_value
from spindoctor.sim.scene.fields import DEFAULT_BINNING, value_or
from spindoctor.sim.scene.idealized import DEFAULT_EXPOSURE_SEC
from spindoctor.sim.scene.truth import Scene
from spindoctor.sim.scene.truth_artifacts import artifacts_mode_maps
from spindoctor.sim.scene.truth_detector import (
    DEFAULT_CONTOUR_STEP,
    DetectorOverride,
    Noise,
    NoiseVidicon,
)
from spindoctor.sim.seeds import derive_effect_seed
from spindoctor.support.types import NDArrayFloatType, NDArrayIntType

__all__ = [
    'CalibrationMap',
    'ColumnIndex',
    'DetectorParams',
    'calibration_map',
    'resolve_detector_params',
]


@dataclass
class DetectorParams:
    """The flat, resolved detector view for one render.

    Parameters:
        detector_model: 'ccd' (electron chain) or 'vidicon' (DN chain).
        data_units: The frame's units, 'raw_dn' or 'calibrated_if', from the
            instrument entry.
        vidicon_dn_per_if: The DN deposited by a signal of 1.0 on the vidicon path.  For a
            camera whose entry states a DN scale, the scale times the scene's exposure
            times ``(reference / Sun distance) ** 2``; else the well fraction filled by a signal
            of 1.0, times ``full_well_dn``.  Read on the vidicon path only.
        full_well_e: Full well in electrons (CCD path), where a pixel clips.
        signal_full_scale_e: The electrons a native pixel collects over the reference
            exposure from a signal of 1.0 (CCD path): the entry's nominal surface
            scale, or the scene's ``signal_full_scale_frac`` times the full well when
            the scene sets one.
        exposure_ref_sec: Exposure the signal scale references; a scene
            ``detector.filter`` derives it from the filter's throughput.  One second for
            a camera whose filter table states a reference Sun distance.
        exposure_sec: The scene exposure, as commanded.  The calibration divides by it;
            whatever the frame collects follows :attr:`integration_sec`.
        gain_state: The selected gain state: the scene's, else the readout mode's
            default, else 0 for a camera that catalogs no gain table.
        gain_e_per_dn: Resolved gain (electrons per DN) for the selected state.
        read_noise_e: Read-noise sigma in electrons (CCD path).
        bias_dn: Additive DN bias pedestal.
        saturation_dn: ADC clip ceiling in DN.
        full_well_dn: The DN full scale of the vidicon chain.
        quantization: ADC quantization sub-mode.
        poisson: Whether shot noise is applied.
        cosmic_ray_events_per_pixel_per_sec: Expected cosmic-ray events per pixel
            per second the detector collects.
        cosmic_ray_readout_dwell_sec: Effective seconds the detector collects
            cosmic rays outside the exposure, while the frame waits to be read.
        cosmic_ray_amplitude_e: Smallest cosmic-ray deposit per event, in
            electrons (the full well unless the scene or the detector defaults set
            one).
        cosmic_ray_spread_px: Cosmic-ray charge-diffusion sigma in frame pixels;
            0 keeps each deposit where it lands.
        dark_current_e_per_sec: Dark current (electrons / sec); 0 disables.
        vidicon_read_noise_line_dn: Sigma, in DN, of the vidicon's per-line readout
            noise; 0 disables.  Read on the vidicon path only.
        vidicon_read_noise_pixel_dn: Sigma, in DN, of the vidicon's per-pixel readout
            noise at the frame's bias; 0 disables.  Read on the vidicon path only.
        calibration_scale_dn_per_s_per_if: Derived I/F calibration scale.
        dark_dn: Dark pedestal in DN subtracted before the I/F divide: the dark current
            over the integration time.
        calibrated_sky_if: The calibrated sky residual in I/F, added after the
            I/F divide on a calibrated frame: the instrument's detector default,
            else the generic entry's (see
            :func:`~spindoctor.sim.instruments.resolvers.resolve_calibrated_sky_if`).
            A camera whose vidicon chain states its level in DN takes the frame's level
            (:func:`~spindoctor.sim.render.detector.vidicon.frame_sky_dn`) over the
            frame's DN per unit I/F.
        vidicon_sky_pattern_dn: The spreads of the five terms of a vidicon frame's sky
            pattern, in raw DN
            (:class:`~spindoctor.sim.instruments.schema_detector.SkyPattern`); all 0
            unless the camera states a vidicon chain and the ``noise`` group is on.
        missing_data_rate: The fraction of the pixels the downlink loses at random.
        random_seed: The scene seed for the detector's fixed-pattern streams and for
            each artifact mode's activation draw.
        noise_seed: The seed for the detector's per-frame random streams: the
            scene's ``noise_seed`` when it sets one, else its ``random_seed``.
        detector_id: The emulated detector the fixed hot-pixel map belongs to:
            the instrument entry's ``detector_id`` (a calibrated product's entry
            sets it to its raw camera), else the instrument name, and ``generic``
            for a generic scene.
        binning: The readout mode's binning factor ``b``: each frame pixel
            sums a ``b`` by ``b`` block of native pixels.  The detector defaults'
            native dark current and cosmic-ray rate are already scaled by
            ``b**2`` here, and the chain scales the extended signal and the
            saturation well the same way.
        calibration_column_residual_e: Sigma, in electrons per native pixel, of
            the calibrated product's fixed per-column residual; 0 disables.
        calibration_pixel_residual_e: Sigma, in electrons per native pixel, of
            the calibrated product's per-frame per-pixel residual; 0 disables.
        quantization_contour_step: The DN posterization step for the
            ``contour_8bit`` quantization sub-mode.
        sqrt_lut: The companding curve of the ``sqrt_lut`` quantization
            sub-mode: the downlink table the scene's ``detector.downlink_table``
            selects, else the instrument's default table, else (for an instrument
            that lists none) the plain square-root curve scaled to
            ``saturation_dn``; None selects that plain curve.
        adversarial_modes: The active detector modes that place their events on the
            navigation features.  Under the scene's ``adversarial`` switch these are
            the modes whose activation key the scene itself sets.  A mode that only
            the instrument defaults turn on keeps the camera's own placement, so the
            camera's hot pixels stay on its fixed map.
        detector_modes: The resolved config of every active detector-stage
            artifact mode (registry defaults filled from the catalog), keyed by
            mode name, in slot order; the chain applies each at its physical point and
            records it.
        extra_integration_sec: The time the detector collects light beyond the
            commanded exposure, from the instrument entry (zero when it states none,
            and for the vidicon chain, which has none).
        shutter_offset_coefficients: The instrument entry's ``shutter_offset_sec``:
            the time by which the shutter's exposure falls short of the commanded one,
            as polynomial coefficients across the detector.  None for a camera whose
            entry states none and for the vidicon chain.  :meth:`shutter_offset_sec`
            evaluates it for each column of a frame.
        native_frame_size_px: The instrument entry's ``native_frame_size_px``, None
            for a camera that states none.
    """

    detector_model: str
    data_units: str
    vidicon_dn_per_if: float
    full_well_e: float
    signal_full_scale_e: float
    exposure_ref_sec: float
    exposure_sec: float
    gain_state: int
    gain_e_per_dn: float
    read_noise_e: float
    bias_dn: float
    saturation_dn: float
    full_well_dn: float
    quantization: str
    poisson: bool
    cosmic_ray_events_per_pixel_per_sec: float
    cosmic_ray_readout_dwell_sec: float
    cosmic_ray_amplitude_e: float
    cosmic_ray_spread_px: float
    dark_current_e_per_sec: float
    vidicon_read_noise_line_dn: float
    vidicon_read_noise_pixel_dn: float
    calibration_scale_dn_per_s_per_if: float
    dark_dn: float
    calibrated_sky_if: float
    missing_data_rate: float
    random_seed: int
    noise_seed: int
    detector_id: str = 'generic'
    binning: int = 1
    calibration_column_residual_e: float = 0.0
    calibration_pixel_residual_e: float = 0.0
    quantization_contour_step: int = DEFAULT_CONTOUR_STEP
    sqrt_lut: DownlinkCurve | None = None
    adversarial_modes: frozenset[str] = frozenset()
    detector_modes: dict[str, dict[str, Any]] = field(default_factory=dict)
    extra_integration_sec: float = 0.0
    shutter_offset_coefficients: tuple[float, ...] | None = None
    native_frame_size_px: int | None = None
    vidicon_sky_pattern_dn: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0)

    @property
    def integration_sec(self) -> float:
        """The time the frame collects light: the exposure plus the extra integration."""
        return self.exposure_sec + self.extra_integration_sec

    def shutter_offset_sec(self, size_u: int) -> NDArrayFloatType | None:
        """The shutter offset of each column of a frame ``size_u`` pixels wide.

        Each column collects light for the integration time less its offset, and a
        calibrated frame divides by the exposure less it.  The dark current and the
        radiation hits collect whether the shutter is open or not.

        Parameters:
            size_u: The frame's width in frame pixels.

        Returns:
            The offset of each column, in seconds (see
            :func:`~spindoctor.sim.instruments.resolvers.shutter_offset_profile`), or
            None for a camera without a shutter offset.
        """
        if self.shutter_offset_coefficients is None:
            return None
        # The catalog refuses a shutter offset on an entry that does not state a native size.
        assert self.native_frame_size_px is not None
        return shutter_offset_profile(
            self.shutter_offset_coefficients,
            size_u=size_u,
            binning=self.binning,
            native_size_px=self.native_frame_size_px,
        )


#: Which frame columns an array holds along its last axis: a slice, or one column
#: index per value.
ColumnIndex = slice | NDArrayIntType


@dataclass(frozen=True)
class CalibrationMap:
    """The affine map between a calibrated frame's DN and its I/F.

    The calibration inverse applies :meth:`to_if` to the digitized frame; a
    telemetry mode that acts on the DN the spacecraft transmitted (the lossy
    codec) maps the I/F frame back with :meth:`to_dn` first, so it behaves on a
    calibrated frame as it does on a raw one.

    Parameters:
        dn_per_if: DN per unit I/F at the scene exposure, the inverse's divisor: one
            value for the whole frame, or one per frame column when the exposure
            differs from column to column.
        bias_dn: The bias pedestal the inverse subtracts, in DN.
        dark_dn: The dark pedestal the inverse subtracts, in DN.
        sky_if: The calibrated sky residual the inverse adds, in I/F.
    """

    dn_per_if: float | NDArrayFloatType
    bias_dn: float
    dark_dn: float
    sky_if: float

    def _divisor(self, columns: ColumnIndex | None) -> float | NDArrayFloatType:
        """The divisor of the columns ``columns`` selects, or of every column for None."""
        if columns is None or np.ndim(self.dn_per_if) == 0:
            return self.dn_per_if
        divisor: NDArrayFloatType = np.asarray(self.dn_per_if)[columns]
        return divisor

    def to_if(
        self, dn: NDArrayFloatType, *, columns: ColumnIndex | None = None
    ) -> NDArrayFloatType:
        """Map DN to I/F: subtract the pedestals, divide, add the sky residual.

        Parameters:
            dn: The DN values.
            columns: The frame columns ``dn`` holds along its last axis, which pick the
                divisors of a map that has one per column; every column by default.

        Returns:
            The I/F values.
        """
        result: NDArrayFloatType = (dn - self.bias_dn - self.dark_dn) / self._divisor(columns)
        return result + self.sky_if

    def to_dn(
        self, i_over_f: NDArrayFloatType, *, columns: ColumnIndex | None = None
    ) -> NDArrayFloatType:
        """Map I/F back to DN, the inverse of :meth:`to_if`.

        Parameters:
            i_over_f: The I/F values.
            columns: The frame columns ``i_over_f`` holds along its last axis, as for
                :meth:`to_if`.

        Returns:
            The DN values.
        """
        result: NDArrayFloatType = (i_over_f - self.sky_if) * self._divisor(columns)
        return result + self.bias_dn + self.dark_dn


def calibration_map(dp: DetectorParams, *, size_u: int) -> CalibrationMap | None:
    """The DN-to-I/F map of a calibrated frame, or None for a raw-DN frame.

    The divisor is the derived calibration scale times the scene exposure (a
    non-positive exposure counts as 1 s).  A camera with a shutter offset has one
    divisor per frame column, on the exposure less that column's offset, which is the
    time the column collected light.  A divisor that is not positive gives None: the
    frame stays in DN.

    Parameters:
        dp: The resolved detector parameters of the frame.
        size_u: The frame's width in frame pixels.

    Returns:
        The map, or None when the frame is raw DN or a divisor is not positive.
    """
    if dp.data_units == 'raw_dn':
        return None
    exposure = dp.exposure_sec if dp.exposure_sec > 0.0 else 1.0
    offset = dp.shutter_offset_sec(size_u)
    divisor: float | NDArrayFloatType = dp.calibration_scale_dn_per_s_per_if * (
        exposure if offset is None else exposure - offset
    )
    if float(np.min(divisor)) <= 0.0:
        return None
    return CalibrationMap(
        dn_per_if=divisor, bias_dn=dp.bias_dn, dark_dn=dp.dark_dn, sky_if=dp.calibrated_sky_if
    )


def _default_or_zero(
    value: float | None,
    default: float | None,
    *,
    group_on: bool,
) -> float:
    """A physical-chain knob: scene override, else detector default (if on), else 0.

    Parameters:
        value: The scene's value, or None when the scene leaves the key out.
        default: The detector default, or None when the entry states none.
        group_on: Whether the scene turns on the group of camera defaults the knob
            belongs to.

    Returns:
        The knob's value.
    """
    if value is not None:
        return float(value)
    if group_on and default is not None:
        return float(default)
    return 0.0


def _resolve_gain_state(detector_defaults: Detector, detector_block: DetectorOverride) -> int:
    """Select the gain state: the scene's, else the readout mode's default, else 0.

    Parameters:
        detector_defaults: The instrument's detector defaults in the scene's readout
            mode (see
            :func:`~spindoctor.sim.instruments.resolvers.resolve_detector_defaults`).
        detector_block: The scene ``detector`` block (may set ``gain_state``).

    Returns:
        The state, which the scene validator has checked the camera catalogs.
    """
    return int(value_or(detector_block.gain_state, detector_defaults.default_gain_state or 0))


def _mode_active(mode_name: str, cfg: Mapping[str, Any], random_seed: int) -> bool:
    """Whether a detector artifact mode is active this frame.

    A mode whose activation key is ``probability`` activates with that probability,
    drawn from the mode's own seeded stream so toggling one never perturbs another.
    Any other activation key (an expected event count or a fraction of the pixels) says
    how much of the mode the frame shows, so the mode is active whenever it is positive.
    """
    activation = ARTIFACT_MODES[mode_name].activation
    value = float(cfg[activation])
    if value <= 0.0:
        return False
    if activation != PROBABILITY:
        return True
    rng = np.random.default_rng(derive_effect_seed(random_seed, f'detector/{mode_name}/activate'))
    return bool(rng.random() < value)


def _resolve_detector_modes(
    artifacts: Mapping[str, Mapping[str, Any]],
    instrument: str | None,
    random_seed: int,
    *,
    detector_artifacts: bool,
) -> dict[str, dict[str, Any]]:
    """Resolve the active detector-stage artifact modes for a render.

    A mode the scene sets, or one the ``detector_artifacts`` group turns on for the
    instrument, is resolved by
    :func:`~spindoctor.sim.instruments.resolvers.resolve_mode_with_catalog` and
    returned keyed by name if the instrument offers it and its activation key makes it
    active.  A key the scene sets replaces the instrument's value for that key alone,
    so a scene under the group can change one parameter of a mode the camera shows, or
    turn the mode off by setting its activation key to 0.
    """
    supplied = instrument_default_modes(instrument) if detector_artifacts else {}
    modes: dict[str, dict[str, Any]] = {}
    for name in DETECTOR_MODE_ORDER:
        if name not in artifacts and name not in supplied:
            continue
        raw = artifacts.get(name, {})
        if not mode_available(name, instrument):
            continue
        cfg = resolve_mode_with_catalog(
            name, raw, instrument, detector_artifacts=detector_artifacts
        )
        if not _mode_active(name, cfg, random_seed):
            continue
        modes[name] = cfg
    return modes


def _scene_sun_distance_au(scene: Scene, detector_model: str) -> float | None:
    """The scene's Sun distance, in AU, or None for a frame with no Sun-scaled surface.

    Parameters:
        scene: The typed scene.
        detector_model: The detector model that the frame renders with.

    Returns:
        The distance that :func:`~spindoctor.sim.instruments.sun_distance.resolve_sun_distance_au`
        resolves from the scene's ``sun`` block and ``time``, for a frame whose surface
        scale follows the Sun distance (see
        :func:`~spindoctor.sim.instruments.resolvers.has_surface_scale`).  A scene of a
        camera that has no default body, and that does not state ``sun.distance_au`` or
        ``sun.distance_body``, gets the camera's reference Sun distance, as a vidicon's
        scale states it, so its scale does not need a correction.
    """
    if not has_surface_scale(scene.instrument, detector_model=detector_model):
        return None
    sun = scene.sun
    distance_au = None if sun is None else sun.distance_au
    distance_body = None if sun is None else sun.distance_body
    return resolve_sun_distance_au(
        scene.instrument,
        distance_au=distance_au,
        distance_body=distance_body,
        time_tdb=scene.time_tdb,
    )


def resolve_detector_params(scene: Scene, *, default_groups: frozenset[str]) -> DetectorParams:
    """Collapse the scene and its instrument's detector defaults into one detector view.

    A scene ``noise``, ``noise.vidicon``, or ``detector`` key that the scene leaves out
    takes the detector default or the configuration default.  A render resolves it once,
    in :func:`~spindoctor.sim.render.settings.resolve_render_settings`.

    Parameters:
        scene: The typed scene.
        default_groups: The groups of camera defaults the scene's
            ``instrument_defaults`` turns on; this function reads ``noise``,
            ``cosmic_rays``, and ``detector_artifacts``.

    Returns:
        The resolved :class:`DetectorParams`.

    """
    instrument = scene.instrument
    detector_block = scene.detector or DetectorOverride()
    binning = value_or(detector_block.binning, DEFAULT_BINNING)
    # The readout mode's published values replace the native ones it names.
    detector_defaults = resolve_detector_defaults(instrument, binning)
    artifacts = (
        {
            name: mode_scene_map(block)
            for name, block in artifacts_mode_maps(scene.artifacts).items()
        }
        if scene.artifacts is not None
        else {}
    )
    exposure_sec = float(value_or(scene.exposure_sec, DEFAULT_EXPOSURE_SEC))
    random_seed = scene.random_seed
    # A scene's noise_seed redraws the per-frame detector streams of the same scene.
    noise_seed = int(value_or(scene.noise_seed, scene.random_seed))
    noise_defaults = 'noise' in default_groups

    chain = _resolve_signal_chain(
        detector_block,
        detector_defaults,
        instrument=instrument,
        binning=binning,
        exposure_sec=exposure_sec,
        sun_distance_au=_scene_sun_distance_au(
            scene, str(value_or(detector_block.detector_model, detector_defaults.detector_model))
        ),
    )
    noise = _resolve_noise(
        scene.noise or Noise(),
        detector_defaults,
        chain,
        scene_sets_bias=detector_block.bias_dn is not None,
        binning=binning,
        noise_defaults=noise_defaults,
        cosmic_ray_defaults='cosmic_rays' in default_groups,
    )
    calibration = _resolve_calibration(
        chain,
        detector_defaults,
        instrument=instrument,
        filter_name=detector_block.filter,
        exposure_sec=exposure_sec,
        dark_current_e_per_sec=noise['dark_current_e_per_sec'],
        binning=binning,
        sky_dn=(
            None
            if detector_defaults.vidicon is None
            else frame_sky_dn(
                detector_defaults.vidicon,
                scene_level_dn=detector_block.calibrated_sky_dn,
                drawn=noise_defaults,
                seed=noise_seed,
            )
        ),
    )
    detector_modes = _resolve_detector_modes(
        artifacts,
        instrument,
        random_seed,
        detector_artifacts='detector_artifacts' in default_groups,
    )
    adversarial_modes = (
        frozenset(
            name
            for name in detector_modes
            if ARTIFACT_MODES[name].activation in artifacts.get(name, {})
        )
        if scene.artifacts is not None and declared_value(scene.artifacts, 'adversarial')
        else frozenset()
    )
    vidicon = detector_defaults.vidicon
    return DetectorParams(
        **chain,
        **noise,
        **calibration,
        data_units=resolve_data_units(instrument),
        exposure_sec=exposure_sec,
        missing_data_rate=float(
            value_or(detector_block.missing_data_rate, detector_defaults.missing_data_rate)
        ),
        random_seed=random_seed,
        noise_seed=noise_seed,
        detector_id=resolve_detector_id(instrument),
        binning=binning,
        quantization_contour_step=int(value_or(detector_block.contour_step, DEFAULT_CONTOUR_STEP)),
        sqrt_lut=_resolve_companding(
            detector_block, instrument=instrument, saturation_dn=chain['saturation_dn']
        ),
        adversarial_modes=adversarial_modes,
        detector_modes=detector_modes,
        native_frame_size_px=resolve_native_frame_size_px(instrument),
        vidicon_sky_pattern_dn=(
            vidicon.sky_pattern.spreads()
            if vidicon is not None and noise_defaults
            else (0.0, 0.0, 0.0, 0.0, 0.0)
        ),
    )


class _SignalChain(TypedDict):
    """The signal-chain fields :func:`_resolve_signal_chain` resolves."""

    detector_model: str
    exposure_ref_sec: float
    quantization: str
    vidicon_dn_per_if: float
    bias_dn: float
    saturation_dn: float
    full_well_dn: float
    gain_state: int
    gain_e_per_dn: float
    full_well_e: float
    signal_full_scale_e: float


class _Noise(TypedDict):
    """The noise fields :func:`_resolve_noise` resolves."""

    read_noise_e: float
    poisson: bool
    cosmic_ray_events_per_pixel_per_sec: float
    cosmic_ray_readout_dwell_sec: float
    cosmic_ray_amplitude_e: float
    cosmic_ray_spread_px: float
    dark_current_e_per_sec: float
    calibration_column_residual_e: float
    calibration_pixel_residual_e: float
    vidicon_read_noise_line_dn: float
    vidicon_read_noise_pixel_dn: float


class _Calibration(TypedDict):
    """The calibration and timing fields :func:`_resolve_calibration` resolves."""

    calibration_scale_dn_per_s_per_if: float
    dark_dn: float
    calibrated_sky_if: float
    extra_integration_sec: float
    shutter_offset_coefficients: tuple[float, ...] | None


def _signal_fraction(detector_block: DetectorOverride, detector_defaults: Detector) -> float:
    """The well fraction filled by a signal of 1.0: the scene's, else the entry's, else 0.

    An entry that states the DN scale of its vidicon chain does not state a fraction, and the
    value is then 0, and no chain reads it.

    Parameters:
        detector_block: The scene ``detector`` block.
        detector_defaults: The instrument's detector defaults in the scene's readout mode.
    """
    if detector_block.signal_full_scale_frac is not None:
        return float(detector_block.signal_full_scale_frac)
    if detector_defaults.signal_full_scale_frac is not None:
        return float(detector_defaults.signal_full_scale_frac)
    return 0.0


def _vidicon_dn_per_if(
    detector_block: DetectorOverride,
    detector_defaults: Detector,
    *,
    instrument: str | None,
    full_well_dn: float,
    exposure_sec: float,
    sun_distance_au: float | None,
) -> float:
    """The DN deposited by a signal of 1.0 on the vidicon chain.

    A camera whose entry states the DN scale of its vidicon chain deposits the scale of the
    scene's filter (the clear filter when the scene does not set one) per second of exposure at its
    reference Sun distance, and the DN follows the inverse square of the scene's distance
    from there.  Any other camera deposits the fraction of the DN
    full scale stated by the scene or the entry, whatever the exposure.

    Parameters:
        detector_block: The scene ``detector`` block.
        detector_defaults: The instrument's detector defaults in the scene's readout mode.
        instrument: The sim instrument name, for the filter's DN scale.
        full_well_dn: The resolved DN full scale.
        exposure_sec: The scene exposure, as commanded; a non-positive one counts as 1 s,
            as the calibration counts it.
        sun_distance_au: The scene's distance from the Sun, in AU, or None to take the
            reference distance.

    Returns:
        The DN per unit of signal; 0 for a camera that does not state a vidicon scale or a
        fraction, which only the CCD chain renders.
    """
    chain = detector_defaults.vidicon
    if chain is not None:
        distance = chain.reference_sun_distance_au if sun_distance_au is None else sun_distance_au
        exposure = exposure_sec if exposure_sec > 0.0 else 1.0
        sun_factor = (chain.reference_sun_distance_au / distance) ** 2
        scale = resolve_vidicon_dn_scale(instrument, detector_block.filter)
        return float(scale * exposure * sun_factor)
    return _signal_fraction(detector_block, detector_defaults) * full_well_dn


def _resolve_signal_chain(
    detector_block: DetectorOverride,
    detector_defaults: Detector,
    *,
    instrument: str | None,
    binning: int,
    exposure_sec: float,
    sun_distance_au: float | None,
) -> _SignalChain:
    """Resolve the chain, its gain, its well, and the charge a signal of 1.0 deposits.

    Parameters:
        detector_block: The scene ``detector`` block.
        detector_defaults: The instrument's detector defaults in the scene's readout mode.
        instrument: The sim instrument name, for the catalog lookups.
        binning: The readout mode's binning factor.
        exposure_sec: The scene exposure, as commanded; the vidicon's DN scale follows it.
        sun_distance_au: The scene's distance from the Sun, in AU, for a camera whose
            surface scale follows it.  None for a camera whose does not, and for a vidicon
            scene that does not state a distance, which takes the reference distance.

    Returns:
        The :class:`DetectorParams` fields ``detector_model``, ``exposure_ref_sec``,
        ``quantization``, ``vidicon_dn_per_if``, ``bias_dn``, ``saturation_dn``,
        ``full_well_dn``, ``gain_state``, ``gain_e_per_dn``, ``full_well_e``, and
        ``signal_full_scale_e``, keyed by name.
    """
    detector_model = str(value_or(detector_block.detector_model, detector_defaults.detector_model))
    full_well_dn = float(value_or(detector_block.full_well_dn, detector_defaults.full_well_dn))
    gain_state = _resolve_gain_state(detector_defaults, detector_block)
    gain_e_per_dn = float(detector_defaults.gain_table[gain_state])
    # A scene's well is in DN on both chains.  Without one, the CCD chain takes the
    # entry's well in electrons, if it states one.
    full_well_e = detector_defaults.full_well_e
    if full_well_e is None or detector_block.full_well_dn is not None:
        full_well_e = full_well_dn * gain_e_per_dn
    if detector_model == 'ccd' and sun_distance_au is not None:
        # A camera whose filter table states a reference Sun distance leaves out the
        # reference exposure.  A signal of 1.0 deposits the surface rate over one second.
        signal_full_scale_e = resolve_surface_rate(
            instrument,
            detector_block.filter,
            sun_distance_au=sun_distance_au,
            optics_cover=bool(detector_block.optics_cover),
        )
        exposure_ref_sec = 1.0
    else:
        # The charge a signal of 1.0 deposits over the reference exposure: the entry's
        # nominal surface scale, so the well moves only where pixels clip, or the
        # fraction of the well a scene asks for.
        # A vidicon entry with a DN scale does not state a fraction or an electron scale, and
        # the vidicon chain does not read either key.
        entry_scale_e = detector_defaults.signal_full_scale_e
        fraction = _signal_fraction(detector_block, detector_defaults)
        if entry_scale_e is None or detector_block.signal_full_scale_frac is not None:
            signal_full_scale_e = fraction * full_well_e
        else:
            signal_full_scale_e = entry_scale_e
        # A camera with a Sun-scaled surface leaves out the reference exposure.  Only a
        # vidicon override of that camera reaches here, and the vidicon chain ignores it.
        entry_ref_sec = detector_defaults.exposure_ref_sec
        if entry_ref_sec is None:
            entry_ref_sec = 1.0
        exposure_ref_sec = float(value_or(detector_block.exposure_ref_sec, entry_ref_sec))
        if detector_block.filter is not None and detector_defaults.vidicon is None:
            exposure_ref_sec = signal_full_scale_e / resolve_filter_throughput(
                instrument, detector_block.filter
            )
    return {
        'detector_model': detector_model,
        'exposure_ref_sec': exposure_ref_sec,
        'quantization': str(value_or(detector_block.quantization, detector_defaults.quantization)),
        'vidicon_dn_per_if': _vidicon_dn_per_if(
            detector_block,
            detector_defaults,
            instrument=instrument,
            full_well_dn=full_well_dn,
            exposure_sec=exposure_sec,
            sun_distance_au=sun_distance_au,
        ),
        'bias_dn': float(
            detector_block.bias_dn
            if detector_block.bias_dn is not None
            else detector_defaults.bias_for_state(
                gain_state, value_or(detector_block.quantization, detector_defaults.quantization)
            )
        ),
        'saturation_dn': float(
            value_or(detector_block.saturation_dn, detector_defaults.saturation_dn)
        ),
        'full_well_dn': full_well_dn,
        'gain_state': gain_state,
        'gain_e_per_dn': gain_e_per_dn,
        'full_well_e': full_well_e,
        'signal_full_scale_e': signal_full_scale_e,
    }


def _resolve_noise(
    scene_noise: Noise,
    detector_defaults: Detector,
    chain: _SignalChain,
    *,
    scene_sets_bias: bool,
    binning: int,
    noise_defaults: bool,
    cosmic_ray_defaults: bool,
) -> _Noise:
    """Resolve the physical-chain noise terms (see the module docstring for the order).

    Parameters:
        scene_noise: The scene ``noise`` block.
        detector_defaults: The instrument's detector defaults in the scene's readout mode.
        chain: The fields resolved by :func:`_resolve_signal_chain`.  The gain converts a DN
            read noise to electrons.  The full well is the smallest cosmic-ray deposit
            unless the scene or the cosmic_rays group sets one.  The bias, gain state, and
            quantization place a vidicon frame on its camera's noise law.
        scene_sets_bias: Whether the scene states its own ``detector.bias_dn``.
        binning: The readout mode's binning factor.
        noise_defaults: Whether the scene turns on the camera's ``noise`` group.
        cosmic_ray_defaults: Whether the scene turns on the camera's ``cosmic_rays``
            group.

    Returns:
        The :class:`DetectorParams` noise fields, keyed by name.
    """
    gain_e_per_dn = chain['gain_e_per_dn']
    # A binned pixel collects the charge of its binning**2 native pixels.
    pixels_per_frame_pixel = float(binning * binning)
    # The smallest cosmic-ray deposit: a scene value, else the detector default when
    # the cosmic_rays group is on, else the full well, so every hit clips.
    if scene_noise.cosmic_ray_amplitude_e is not None:
        cosmic_ray_amplitude = float(scene_noise.cosmic_ray_amplitude_e)
    elif cosmic_ray_defaults and detector_defaults.cosmic_ray_amplitude_e is not None:
        cosmic_ray_amplitude = detector_defaults.cosmic_ray_amplitude_e
    else:
        cosmic_ray_amplitude = chain['full_well_e']
    # Read noise: a scene DN override wins (converted to electrons via gain);
    # otherwise the detector default in electrons when the noise group is on;
    # otherwise zero (no read noise).
    if scene_noise.read_noise_dn is not None:
        read_noise_e = float(scene_noise.read_noise_dn) * gain_e_per_dn
    elif noise_defaults:
        read_noise_e = detector_defaults.read_noise_e or 0.0
    else:
        read_noise_e = 0.0
    # Cosmic rays (expected events per pixel per second): scene value, else the
    # detector defaults' rate when the cosmic_rays group is on, else none.
    if scene_noise.cosmic_ray_events_per_pixel_per_sec is not None:
        cosmic_ray_rate = float(scene_noise.cosmic_ray_events_per_pixel_per_sec)
    elif cosmic_ray_defaults:
        rate = detector_defaults.cosmic_ray_events_per_pixel_per_sec
        cosmic_ray_rate = rate * pixels_per_frame_pixel
    else:
        cosmic_ray_rate = 0.0

    def _knob(key: str, *, group_on: bool) -> float:
        """The scene's value for a knob, else the detector default if on, else 0."""
        return _default_or_zero(
            getattr(scene_noise, key), getattr(detector_defaults, key), group_on=group_on
        )

    # The detector defaults state the spread in native pixels, so a binned pixel sees
    # it shrink by the binning, as the PSF kernel does; a scene key states the
    # frame pixel's own value.
    cosmic_ray_spread = _knob('cosmic_ray_spread_px', group_on=cosmic_ray_defaults)
    if scene_noise.cosmic_ray_spread_px is None:
        cosmic_ray_spread /= binning
    dark_current = _knob('dark_current_e_per_sec', group_on=noise_defaults)
    if scene_noise.dark_current_e_per_sec is None:
        dark_current *= pixels_per_frame_pixel
    # The vidicon DN-noise sub-parameters activate on the vidicon path only, and
    # like every physical-chain artifact stay disabled until the noise group is on or
    # the scene sets them explicitly (the stage-activation floor).
    default_vidicon = detector_defaults.vidicon
    scene_vidicon = scene_noise.vidicon or NoiseVidicon()
    if scene_vidicon.read_noise_pixel_dn is not None:
        vidicon_pixel_dn = float(scene_vidicon.read_noise_pixel_dn)
    elif noise_defaults and default_vidicon is not None:
        vidicon_pixel_dn = _vidicon_pixel_noise_dn(
            default_vidicon, detector_defaults, chain, scene_sets_bias=scene_sets_bias
        )
    else:
        vidicon_pixel_dn = 0.0
    return {
        'read_noise_e': read_noise_e,
        # An explicit noise key wins (noise: {poisson: false} turns shot noise off even
        # under the noise group); otherwise the group turns it on.
        'poisson': (noise_defaults if scene_noise.poisson is None else bool(scene_noise.poisson)),
        'cosmic_ray_events_per_pixel_per_sec': cosmic_ray_rate,
        'cosmic_ray_readout_dwell_sec': _knob(
            'cosmic_ray_readout_dwell_sec', group_on=cosmic_ray_defaults
        ),
        'cosmic_ray_amplitude_e': cosmic_ray_amplitude,
        'cosmic_ray_spread_px': cosmic_ray_spread,
        'dark_current_e_per_sec': dark_current,
        'calibration_column_residual_e': _knob(
            'calibration_column_residual_e', group_on=noise_defaults
        ),
        'calibration_pixel_residual_e': _knob(
            'calibration_pixel_residual_e', group_on=noise_defaults
        ),
        'vidicon_read_noise_line_dn': _default_or_zero(
            scene_vidicon.read_noise_line_dn,
            None if default_vidicon is None else default_vidicon.read_noise_line_dn,
            group_on=noise_defaults,
        ),
        'vidicon_read_noise_pixel_dn': vidicon_pixel_dn,
    }


def _vidicon_pixel_noise_dn(
    vidicon: VidiconChain,
    detector_defaults: Detector,
    chain: _SignalChain,
    *,
    scene_sets_bias: bool,
) -> float:
    """The entry's per-pixel vidicon read noise at the frame's bias, in DN.

    A vidicon frame's bias is its raw dark level.  The noise variance is the square of the
    entry's ``read_noise_pixel_dn`` plus the entry's slope
    (``read_noise_pixel_dn2_per_bias_dn``) times the frame's bias less the entry's bias.

    Parameters:
        vidicon: The entry's vidicon chain.
        detector_defaults: The instrument's detector defaults in the scene's readout mode,
            which hold the entry's bias.
        chain: The resolved signal chain, which holds the frame's bias, gain state, and
            quantization.
        scene_sets_bias: Whether the scene states its own bias.

    Returns:
        The entry's ``read_noise_pixel_dn`` for a scene that takes the entry's bias or a
        camera whose slope is 0, else the square root of the variance at the frame's bias.
    """
    slope = vidicon.read_noise_pixel_dn2_per_bias_dn
    if not scene_sets_bias or slope == 0.0:
        return vidicon.read_noise_pixel_dn
    entry_bias_dn = detector_defaults.bias_for_state(chain['gain_state'], chain['quantization'])
    return math.sqrt(vidicon.read_noise_pixel_dn**2 + slope * (chain['bias_dn'] - entry_bias_dn))


def _resolve_calibration(
    chain: _SignalChain,
    detector_defaults: Detector,
    *,
    instrument: str | None,
    filter_name: str | None,
    exposure_sec: float,
    dark_current_e_per_sec: float,
    binning: int,
    sky_dn: float | None,
) -> _Calibration:
    """Resolve the I/F calibration scale, the dark pedestal, and the timing terms.

    The calibration scale uses the image-side DN scale (``signal_full_scale_e / gain``
    for the CCD path, ``frac * full_well_dn`` for the vidicon path), and the shared
    inverse divides by the scale times the exposure.  The CCD forward chain scales
    electrons by the integration time over ``exposure_ref_sec``, so its scale carries
    ``1 / exposure_ref_sec``, and a noise-free signal of 1.0 round-trips to I/F
    ``(exposure_sec + extra_integration_sec) / exposure_sec``: 1.0 for a camera that
    does not state an extra integration time.  A camera's shutter offset comes off both
    times, column by column, so on such a camera the round trip takes the offset off
    its numerator and its denominator alike.  The vidicon forward mapping has no
    exposure term at all, so its scale folds in ``1 / exposure_sec``, the exposure
    cancels, and a signal of 1.0 round-trips to I/F 1.0.  A camera whose calibration
    divides a polarizer frame by its clear counterpart's efficiency has the scale
    divided by the ratio of the two throughputs
    (:func:`~spindoctor.sim.instruments.resolvers.resolve_calibration_polarizer_factor`),
    so the calibrated frame holds the surface's I/F times that ratio.

    Parameters:
        chain: The fields :func:`_resolve_signal_chain` resolved.
        detector_defaults: The instrument's detector defaults in the scene's readout mode.
        instrument: The sim instrument name, for the generic sky residual.
        filter_name: The scene's ``detector.filter``, or None.
        exposure_sec: The scene exposure, as commanded.
        dark_current_e_per_sec: The resolved dark current.
        binning: The readout mode's binning factor.
        sky_dn: The frame's calibrated sky level in raw DN, for a camera whose vidicon
            chain states one; None for any other camera.

    Returns:
        The :class:`DetectorParams` fields ``calibration_scale_dn_per_s_per_if``,
        ``dark_dn``, ``calibrated_sky_if``, ``extra_integration_sec``, and
        ``shutter_offset_coefficients``, keyed by name.
    """
    exposure_ref_sec = chain['exposure_ref_sec']
    gain_e_per_dn = chain['gain_e_per_dn']
    if chain['detector_model'] == 'vidicon':
        image_well_dn = chain['vidicon_dn_per_if']
        calibration_scale = image_well_dn / exposure_sec if exposure_sec > 0.0 else image_well_dn
        extra_integration_sec = 0.0
        dark_dn = 0.0
        # The vidicon chain's DN scale carries the exposure, so it has no shutter offset.
        shutter_offset = None
    else:
        image_well_dn = chain['signal_full_scale_e'] / gain_e_per_dn
        image_well_dn *= float(binning * binning)
        calibration_scale = (
            image_well_dn / exposure_ref_sec if exposure_ref_sec > 0.0 else image_well_dn
        )
        extra_integration_sec = detector_defaults.extra_integration_sec
        # The frame collects dark charge over the integration time, so the inverse
        # subtracts the dark the frame collected; the I/F divide keeps the commanded
        # exposure.
        dark_dn = dark_current_e_per_sec * (exposure_sec + extra_integration_sec) / gain_e_per_dn
        # The shutter shortens the light's exposure alone: the dark charge and the
        # radiation hits collect whether it is open or not.
        shutter_offset = detector_defaults.shutter_offset_sec
    calibration_scale /= resolve_calibration_polarizer_factor(instrument, filter_name)
    return {
        'calibration_scale_dn_per_s_per_if': calibration_scale,
        'dark_dn': dark_dn,
        'calibrated_sky_if': (
            _calibrated_sky_if(detector_defaults, instrument=instrument)
            if sky_dn is None
            else sky_dn / chain['vidicon_dn_per_if']
        ),
        'extra_integration_sec': extra_integration_sec,
        'shutter_offset_coefficients': None if shutter_offset is None else tuple(shutter_offset),
    }


def _calibrated_sky_if(detector_defaults: Detector, *, instrument: str | None) -> float:
    """The calibrated sky residual, in I/F, of a camera that states it in I/F.

    Parameters:
        detector_defaults: The instrument's detector defaults in the scene's readout mode.
        instrument: The sim instrument name, for the generic sky residual.

    Returns:
        The entry's ``calibrated_sky_if``, else the generic entry's.
    """
    if detector_defaults.calibrated_sky_if is None:
        return resolve_calibrated_sky_if(instrument)
    return detector_defaults.calibrated_sky_if


def _resolve_companding(
    detector_block: DetectorOverride,
    *,
    instrument: str | None,
    saturation_dn: float,
) -> DownlinkCurve | None:
    """Resolve the ``sqrt_lut`` companding curve.

    Parameters:
        detector_block: The scene ``detector`` block, which may set ``downlink_table``.
        instrument: The sim instrument name.
        saturation_dn: The resolved ADC ceiling.

    Returns:
        The curve (see :attr:`DetectorParams.sqrt_lut`).
    """
    downlink_table = resolve_downlink_table(instrument, detector_block.downlink_table)
    sqrt_lut = resolve_sqrt_lut(downlink_table, saturation_dn=saturation_dn)
    return sqrt_lut
