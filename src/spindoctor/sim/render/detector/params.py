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
residuals, and vidicon read noise; the ``cosmic_rays`` group its cosmic-ray rate,
readout dwell, deposit, and spread (radiation on the detector is physics of the
environment, not a transmission defect; every CCD entry records either a
cohort-measured rate or a retained zero); and the ``detector_artifacts`` group the
artifact modes the entry lists under ``artifact_modes.instrument_defaults``.  Each term
resolves in this order, highest first: an explicit scene ``noise`` key, then the
detector default when the term's group is on, then the disabled floor (physical-chain
artifacts default to zero so an unconfigured scene renders a clean DN frame, per the
stage-activation rule).  The missing-data loss modes are transmission artifacts, not
physical-chain noise, and no group turns them on.

The ``noise.read_noise_dn`` key is a DN value, converted to electrons through
the resolved gain, so a scene that pins a DN read-noise level gets exactly that
DN-level behavior out of the electron chain.  On the CCD chain a signal of 1.0
deposits the entry's ``signal_full_scale_e`` over the reference exposure, so the well
sets only where pixels clip; a scene ``detector.signal_full_scale_frac`` asks instead
for that fraction of the well.  On the vidicon chain ``signal_full_scale_frac`` is the
fraction of the DN full scale a signal of 1.0 fills.  A scene
``detector.full_well_dn`` sets the well of either chain in DN; the CCD chain converts it
to electrons through the resolved gain.  A scene
``detector.filter`` replaces the reference exposure with the one the filter's
measured throughput implies (:mod:`spindoctor.sim.instruments.resolvers`).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, TypedDict

import numpy as np

from spindoctor.sim.artifact_modes import ARTIFACT_MODES, DETECTOR_MODE_ORDER
from spindoctor.sim.artifact_modes.params import PROBABILITY
from spindoctor.sim.instruments.resolvers import (
    FilterCatalogError,
    cataloged_binnings,
    instrument_default_modes,
    mode_available,
    resolve_calibrated_sky_if,
    resolve_data_units,
    resolve_detector_defaults,
    resolve_detector_id,
    resolve_downlink_table,
    resolve_filter_throughput,
    resolve_mode_with_catalog,
    resolve_native_frame_size_px,
    shutter_offset_profile,
)
from spindoctor.sim.instruments.schema_detector import Detector
from spindoctor.sim.render.detector.sqrt_lut import DownlinkCurve, resolve_sqrt_lut
from spindoctor.sim.scene.fields import scene_binning
from spindoctor.sim.scene.idealized import DEFAULT_EXPOSURE_SEC
from spindoctor.sim.scene.truth_detector import DEFAULT_CONTOUR_STEP
from spindoctor.sim.seeds import derive_effect_seed
from spindoctor.support.types import NDArrayFloatType, NDArrayIntType

__all__ = [
    'CalibrationMap',
    'ColumnIndex',
    'DetectorParams',
    'calibration_map',
    'resolve_detector_params',
]


class DetectorParamError(ValueError):
    """Raised when a scene selects an unavailable detector configuration."""


@dataclass
class DetectorParams:
    """The flat, resolved detector view for one render.

    Parameters:
        detector_model: 'ccd' (electron chain) or 'vidicon' (DN chain).
        data_units: The frame's units, 'raw_dn' or 'calibrated_if', from the
            instrument entry.
        signal_full_scale_frac: Well fraction a signal of 1.0 fills at the
            reference exposure (vidicon path).
        full_well_e: Full well in electrons (CCD path), where a pixel clips.
        signal_full_scale_e: The electrons a native pixel collects over the reference
            exposure from a signal of 1.0 (CCD path): the entry's nominal surface
            scale, or the scene's ``signal_full_scale_frac`` times the full well when
            the scene sets one.
        exposure_ref_sec: Exposure the signal scale references; a scene
            ``detector.filter`` derives it from the filter's throughput.
        exposure_sec: The scene exposure, as commanded.  The calibration divides by it;
            whatever the frame collects follows :attr:`integration_sec`.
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
        vidicon: The vidicon DN-noise sub-parameters (vidicon path only).
        calibration_scale_dn_per_s_per_if: Derived I/F calibration scale.
        dark_dn: Dark pedestal in DN subtracted before the I/F divide: the dark current
            over the integration time.
        calibrated_sky_if: The calibrated sky residual in I/F, added after the
            I/F divide on a calibrated frame: the instrument's detector default,
            else the generic entry's (see
            :func:`~spindoctor.sim.instruments.resolvers.resolve_calibrated_sky_if`).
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
            mode name; the chain applies each at its physical point and records it.
        extra_integration_sec: The time the detector collects light beyond the
            commanded exposure, from the instrument entry (zero when it states none,
            and for the vidicon chain, whose signal does not scale with the exposure).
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
    signal_full_scale_frac: float
    full_well_e: float
    signal_full_scale_e: float
    exposure_ref_sec: float
    exposure_sec: float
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
    vidicon: dict[str, float]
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
    scene_noise: Mapping[str, Any],
    key: str,
    default: float | None,
    *,
    group_on: bool,
) -> float:
    """A physical-chain knob: scene override, else detector default (if on), else 0.

    Parameters:
        scene_noise: The scene's ``noise`` keys that carry a value.
        key: The knob's key in ``scene_noise``.
        default: The detector default, or None when the entry states none.
        group_on: Whether the scene turns on the group of camera defaults the knob
            belongs to.

    Returns:
        The knob's value.
    """
    if key in scene_noise:
        return float(scene_noise[key])
    if group_on and default is not None:
        return float(default)
    return 0.0


def _cataloged_binning(params: Mapping[str, Any], *, instrument: str | None) -> int:
    """Read the scene's binning factor and refuse one the instrument does not catalog.

    Parameters:
        params: The full scene mapping, read by
            :func:`~spindoctor.sim.scene.fields.scene_binning`.
        instrument: The sim instrument name, for the catalog lookup.

    Returns:
        The binning factor, 1 when the scene leaves it out.

    Raises:
        DetectorParamError: If the binning isn't an integer (a bool counts as
            neither), or the instrument doesn't catalog it.
    """
    try:
        binning = scene_binning(params)
    except ValueError as exc:
        raise DetectorParamError(f'sim instrument {instrument!r}: {exc}') from exc
    available = cataloged_binnings(instrument)
    if binning not in available:
        raise DetectorParamError(
            f'sim instrument {instrument!r} has no cataloged binning {binning}; '
            f'available binnings: {list(available)}'
        )
    return binning


def _resolve_gain(
    detector_defaults: Detector,
    detector_block: Mapping[str, Any],
    *,
    instrument: str | None,
) -> float:
    """Select ``gain_e_per_dn`` from the detector defaults' table by the scene gain state.

    Parameters:
        detector_defaults: The instrument's detector defaults in the scene's readout
            mode (see
            :func:`~spindoctor.sim.instruments.resolvers.resolve_detector_defaults`).
        detector_block: The scene ``detector`` block (may set ``gain_state``).
        instrument: The sim instrument name, for error messages.

    Returns:
        The electrons-per-DN gain for the selected state.

    Raises:
        DetectorParamError: If the selected state has no catalog entry.
    """
    # A vidicon states no gain table: its chain is in DN, at unit gain.
    table = detector_defaults.gain_e_per_dn_by_state or {0: 1.0}
    state = detector_block.get('gain_state')
    if state is None:
        state = detector_defaults.default_gain_state or 0
    state = int(state)
    if state not in table:
        raise DetectorParamError(
            f'sim instrument {instrument!r} has no cataloged gain state {state}; '
            f'available states: {sorted(table)}'
        )
    return float(table[state])


def _mode_active(mode_name: str, cfg: Mapping[str, Any], random_seed: int) -> bool:
    """Whether a detector artifact mode is active this frame.

    A mode whose activation key is ``probability`` activates with that probability,
    drawn from the mode's own seeded stream so toggling one never perturbs another.
    Any other activation key (an expected event count or a fraction of the pixels) says
    how much of the mode the frame shows, so the mode is active whenever it is positive.
    """
    activation = ARTIFACT_MODES[mode_name].activation
    value = float(cfg.get(activation) or 0.0)
    if value <= 0.0:
        return False
    if activation != PROBABILITY:
        return True
    rng = np.random.default_rng(derive_effect_seed(random_seed, f'detector/{mode_name}/activate'))
    return bool(rng.random() < value)


def _resolve_detector_modes(
    artifacts: Mapping[str, Any],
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
        if not isinstance(raw, Mapping) or not mode_available(name, instrument):
            continue
        cfg = resolve_mode_with_catalog(
            name, raw, instrument, detector_artifacts=detector_artifacts
        )
        if not _mode_active(name, cfg, random_seed):
            continue
        modes[name] = cfg
    return modes


def _filter_exposure_ref(
    detector_block: Mapping[str, Any], *, instrument: str | None, filter_name: str, scale_e: float
) -> float:
    """The reference exposure at which a signal of 1.0 deposits ``scale_e`` via a filter.

    The filter's measured throughput is the electrons per second one native
    pixel collects at I/F 1.0, so the reference exposure is the charge a signal
    of 1.0 stands for divided by that rate.  The forward chain and the
    derived calibration scale both read the reference exposure, so the raw DN
    and the calibrated DN-to-I/F scale follow the filter together.

    Parameters:
        detector_block: The scene ``detector`` block.
        instrument: The sim instrument name.
        filter_name: The scene's ``detector.filter``.
        scale_e: The charge a signal of 1.0 deposits over the reference exposure.

    Returns:
        The reference exposure in seconds.

    Raises:
        DetectorParamError: If the block also sets ``exposure_ref_sec``, selects
            the vidicon model, or the camera does not catalog the filter.
    """
    if detector_block.get('exposure_ref_sec') is not None:
        raise DetectorParamError(
            f'sim instrument {instrument!r}: detector.filter and detector.exposure_ref_sec '
            f'both set the signal scale; set one of them'
        )
    if detector_block.get('detector_model') == 'vidicon':
        raise DetectorParamError(
            f'sim instrument {instrument!r}: detector.filter sets the CCD signal scale; '
            f'the vidicon DN path has no reference exposure for it to set'
        )
    try:
        throughput = resolve_filter_throughput(instrument, filter_name)
    except FilterCatalogError as exc:
        raise DetectorParamError(str(exc)) from exc
    return scale_e / throughput


def resolve_detector_params(
    params: Mapping[str, Any], *, default_groups: frozenset[str]
) -> DetectorParams:
    """Collapse the scene and its instrument's detector defaults into one detector view.

    A scene ``noise``, ``noise.vidicon``, or ``detector`` key that the scene leaves out
    takes the detector default or the configuration default.  A render resolves it once,
    in :func:`~spindoctor.sim.render.settings.resolve_render_settings`.

    Parameters:
        params: The scene.
        default_groups: The groups of camera defaults the scene's
            ``instrument_defaults`` turns on; this function reads ``noise``,
            ``cosmic_rays``, and ``detector_artifacts``.

    Returns:
        The resolved :class:`DetectorParams`.

    Raises:
        DetectorParamError: If the scene selects an unavailable gain state, sets
            a filter or a downlink table its camera does not catalog, sets both
            ``detector.filter`` and ``detector.exposure_ref_sec``, or compands the
            frame through a downlink table that decodes above the ADC ceiling.
    """
    instrument = params.get('instrument')
    detector_block = params.get('detector') or {}
    binning = _cataloged_binning(params, instrument=instrument)
    # The readout mode's published values replace the native ones it names.
    detector_defaults = resolve_detector_defaults(instrument, binning)
    artifacts = params.get('artifacts') or {}
    exposure_sec = float(params.get('exposure_sec', DEFAULT_EXPOSURE_SEC))
    random_seed = int(params['random_seed'])

    chain = _resolve_signal_chain(
        detector_block, detector_defaults, instrument=instrument, binning=binning
    )
    noise = _resolve_noise(
        params.get('noise') or {},
        detector_defaults,
        gain_e_per_dn=chain['gain_e_per_dn'],
        full_well_e=chain['full_well_e'],
        binning=binning,
        noise_defaults='noise' in default_groups,
        cosmic_ray_defaults='cosmic_rays' in default_groups,
    )
    calibration = _resolve_calibration(
        chain,
        detector_defaults,
        instrument=instrument,
        exposure_sec=exposure_sec,
        dark_current_e_per_sec=noise['dark_current_e_per_sec'],
        binning=binning,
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
        if artifacts.get('adversarial', False)
        else frozenset()
    )
    # A scene's noise_seed redraws the per-frame detector streams of the same scene.
    noise_seed = params['noise_seed'] if 'noise_seed' in params else params['random_seed']
    return DetectorParams(
        **chain,
        **noise,
        **calibration,
        data_units=resolve_data_units(instrument),
        exposure_sec=exposure_sec,
        missing_data_rate=float(
            detector_block.get('missing_data_rate', detector_defaults.missing_data_rate)
        ),
        random_seed=random_seed,
        noise_seed=int(noise_seed),
        detector_id=resolve_detector_id(instrument),
        binning=binning,
        quantization_contour_step=int(detector_block.get('contour_step', DEFAULT_CONTOUR_STEP)),
        sqrt_lut=_resolve_companding(
            detector_block,
            instrument=instrument,
            quantization=chain['quantization'],
            saturation_dn=chain['saturation_dn'],
        ),
        adversarial_modes=adversarial_modes,
        detector_modes=detector_modes,
        native_frame_size_px=resolve_native_frame_size_px(instrument),
    )


class _SignalChain(TypedDict):
    """The signal-chain fields :func:`_resolve_signal_chain` resolves."""

    detector_model: str
    exposure_ref_sec: float
    quantization: str
    signal_full_scale_frac: float
    bias_dn: float
    saturation_dn: float
    full_well_dn: float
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
    vidicon: dict[str, float]


class _Calibration(TypedDict):
    """The calibration and timing fields :func:`_resolve_calibration` resolves."""

    calibration_scale_dn_per_s_per_if: float
    dark_dn: float
    calibrated_sky_if: float
    extra_integration_sec: float
    shutter_offset_coefficients: tuple[float, ...] | None


def _resolve_signal_chain(
    detector_block: Mapping[str, Any],
    detector_defaults: Detector,
    *,
    instrument: str | None,
    binning: int,
) -> _SignalChain:
    """Resolve the chain, its gain, its well, and the charge a signal of 1.0 deposits.

    Parameters:
        detector_block: The scene ``detector`` block.
        detector_defaults: The instrument's detector defaults in the scene's readout mode.
        instrument: The sim instrument name, for the catalog lookups and error messages.
        binning: The readout mode's binning factor.

    Returns:
        The :class:`DetectorParams` fields ``detector_model``, ``exposure_ref_sec``,
        ``quantization``, ``signal_full_scale_frac``, ``bias_dn``, ``saturation_dn``,
        ``full_well_dn``, ``gain_e_per_dn``, ``full_well_e``, and
        ``signal_full_scale_e``, keyed by name.

    Raises:
        DetectorParamError: If the scene selects the vidicon chain on a binned frame,
            an unavailable gain state, or a filter the camera does not catalog, or sets
            both ``detector.filter`` and ``detector.exposure_ref_sec``.
    """
    detector_model = str(detector_block.get('detector_model', detector_defaults.detector_model))
    if detector_model == 'vidicon' and binning != 1:
        raise DetectorParamError(
            f'sim instrument {instrument!r} cannot use detector_model vidicon with '
            f'binning {binning}; the vidicon DN path has no binned readout'
        )
    exposure_ref_sec = float(
        detector_block.get('exposure_ref_sec', detector_defaults.exposure_ref_sec)
    )
    signal_full_scale_frac = float(
        detector_block.get('signal_full_scale_frac', detector_defaults.signal_full_scale_frac)
    )
    full_well_dn = float(detector_block.get('full_well_dn', detector_defaults.full_well_dn))
    gain_e_per_dn = _resolve_gain(detector_defaults, detector_block, instrument=instrument)
    # A scene's well is in DN on both chains.  Without one, the CCD chain takes the
    # entry's well in electrons, if it states one.
    full_well_e = detector_defaults.full_well_e
    if full_well_e is None or 'full_well_dn' in detector_block:
        full_well_e = full_well_dn * gain_e_per_dn
    # The charge a signal of 1.0 deposits over the reference exposure: the entry's
    # nominal surface scale, so the well moves only where pixels clip, or the
    # fraction of the well a scene asks for.
    entry_scale_e = detector_defaults.signal_full_scale_e
    if entry_scale_e is None or 'signal_full_scale_frac' in detector_block:
        signal_full_scale_e = signal_full_scale_frac * full_well_e
    else:
        signal_full_scale_e = entry_scale_e
    filter_name = detector_block.get('filter')
    if filter_name is not None:
        exposure_ref_sec = _filter_exposure_ref(
            detector_block,
            instrument=instrument,
            filter_name=str(filter_name),
            scale_e=signal_full_scale_e,
        )
    return {
        'detector_model': detector_model,
        'exposure_ref_sec': exposure_ref_sec,
        'quantization': str(detector_block.get('quantization', detector_defaults.quantization)),
        'signal_full_scale_frac': signal_full_scale_frac,
        'bias_dn': float(detector_block.get('bias_dn', detector_defaults.bias_dn)),
        'saturation_dn': float(
            detector_block.get('saturation_dn', detector_defaults.saturation_dn)
        ),
        'full_well_dn': full_well_dn,
        'gain_e_per_dn': gain_e_per_dn,
        'full_well_e': full_well_e,
        'signal_full_scale_e': signal_full_scale_e,
    }


def _resolve_noise(
    scene_noise: Mapping[str, Any],
    detector_defaults: Detector,
    *,
    gain_e_per_dn: float,
    full_well_e: float,
    binning: int,
    noise_defaults: bool,
    cosmic_ray_defaults: bool,
) -> _Noise:
    """Resolve the physical-chain noise terms (see the module docstring for the order).

    Parameters:
        scene_noise: The scene ``noise`` block.
        detector_defaults: The instrument's detector defaults in the scene's readout mode.
        gain_e_per_dn: The resolved gain, which converts a DN read noise to electrons.
        full_well_e: The resolved full well, the smallest cosmic-ray deposit when
            nothing else sets one.
        binning: The readout mode's binning factor.
        noise_defaults: Whether the scene turns on the camera's ``noise`` group.
        cosmic_ray_defaults: Whether the scene turns on the camera's ``cosmic_rays``
            group.

    Returns:
        The :class:`DetectorParams` noise fields, keyed by name.
    """
    # A binned pixel collects the charge of its binning**2 native pixels.
    pixels_per_frame_pixel = float(binning * binning)
    # The smallest cosmic-ray deposit: a scene value, else the detector default when
    # the cosmic_rays group is on, else the full well, so every hit clips.
    if 'cosmic_ray_amplitude_e' in scene_noise:
        cosmic_ray_amplitude = float(scene_noise['cosmic_ray_amplitude_e'])
    elif cosmic_ray_defaults and detector_defaults.cosmic_ray_amplitude_e is not None:
        cosmic_ray_amplitude = detector_defaults.cosmic_ray_amplitude_e
    else:
        cosmic_ray_amplitude = full_well_e
    # Read noise: a scene DN override wins (converted to electrons via gain);
    # otherwise the detector default in electrons when the noise group is on;
    # otherwise zero (no read noise).
    if 'read_noise_dn' in scene_noise:
        read_noise_e = float(scene_noise['read_noise_dn']) * gain_e_per_dn
    elif noise_defaults:
        read_noise_e = detector_defaults.read_noise_e or 0.0
    else:
        read_noise_e = 0.0
    # Cosmic rays (expected events per pixel per second): scene value, else the
    # detector defaults' rate when the cosmic_rays group is on, else none.
    cr_key = 'cosmic_ray_events_per_pixel_per_sec'
    if cr_key in scene_noise:
        cosmic_ray_rate = float(scene_noise[cr_key])
    elif cosmic_ray_defaults:
        rate = detector_defaults.cosmic_ray_events_per_pixel_per_sec
        cosmic_ray_rate = rate * pixels_per_frame_pixel
    else:
        cosmic_ray_rate = 0.0

    def _knob(key: str, *, group_on: bool) -> float:
        """The scene's value for a knob, else the detector default if on, else 0."""
        return _default_or_zero(
            scene_noise, key, getattr(detector_defaults, key), group_on=group_on
        )

    # The detector defaults state the spread in native pixels, so a binned pixel sees
    # it shrink by the binning, as the PSF kernel does; a scene key states the
    # frame pixel's own value.
    cosmic_ray_spread = _knob('cosmic_ray_spread_px', group_on=cosmic_ray_defaults)
    if 'cosmic_ray_spread_px' not in scene_noise:
        cosmic_ray_spread /= binning
    dark_current = _knob('dark_current_e_per_sec', group_on=noise_defaults)
    if 'dark_current_e_per_sec' not in scene_noise:
        dark_current *= pixels_per_frame_pixel
    # The vidicon DN-noise sub-parameters activate on the vidicon path only, and
    # like every physical-chain artifact stay disabled until the noise group is on or
    # the scene sets them explicitly (the stage-activation floor).
    default_vidicon = (
        dataclasses.asdict(detector_defaults.vidicon)
        if noise_defaults and detector_defaults.vidicon is not None
        else {}
    )
    scene_vidicon = scene_noise.get('vidicon') or {}
    return {
        'read_noise_e': read_noise_e,
        # An explicit noise key wins (noise: {poisson: false} turns shot noise off even
        # under the noise group); otherwise the group turns it on.
        'poisson': bool(scene_noise['poisson']) if 'poisson' in scene_noise else noise_defaults,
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
        'vidicon': {**default_vidicon, **{k: float(v) for k, v in scene_vidicon.items()}},
    }


def _resolve_calibration(
    chain: _SignalChain,
    detector_defaults: Detector,
    *,
    instrument: str | None,
    exposure_sec: float,
    dark_current_e_per_sec: float,
    binning: int,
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
    cancels, and a signal of 1.0 round-trips to I/F 1.0.

    Parameters:
        chain: The fields :func:`_resolve_signal_chain` resolved.
        detector_defaults: The instrument's detector defaults in the scene's readout mode.
        instrument: The sim instrument name, for the generic sky residual.
        exposure_sec: The scene exposure, as commanded.
        dark_current_e_per_sec: The resolved dark current.
        binning: The readout mode's binning factor.

    Returns:
        The :class:`DetectorParams` fields ``calibration_scale_dn_per_s_per_if``,
        ``dark_dn``, ``calibrated_sky_if``, ``extra_integration_sec``, and
        ``shutter_offset_coefficients``, keyed by name.
    """
    exposure_ref_sec = chain['exposure_ref_sec']
    gain_e_per_dn = chain['gain_e_per_dn']
    if chain['detector_model'] == 'vidicon':
        image_well_dn = chain['signal_full_scale_frac'] * chain['full_well_dn']
        calibration_scale = image_well_dn / exposure_sec if exposure_sec > 0.0 else image_well_dn
        extra_integration_sec = 0.0
        dark_dn = 0.0
        # The vidicon chain's signal does not scale with the exposure, so it does not
        # take a shutter offset.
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
    return {
        'calibration_scale_dn_per_s_per_if': calibration_scale,
        'dark_dn': dark_dn,
        'calibrated_sky_if': (
            resolve_calibrated_sky_if(instrument)
            if detector_defaults.calibrated_sky_if is None
            else detector_defaults.calibrated_sky_if
        ),
        'extra_integration_sec': extra_integration_sec,
        'shutter_offset_coefficients': None if shutter_offset is None else tuple(shutter_offset),
    }


def _resolve_companding(
    detector_block: Mapping[str, Any],
    *,
    instrument: str | None,
    quantization: str,
    saturation_dn: float,
) -> DownlinkCurve | None:
    """Resolve the ``sqrt_lut`` companding curve and check it against the ADC ceiling.

    Parameters:
        detector_block: The scene ``detector`` block, which may set ``downlink_table``.
        instrument: The sim instrument name.
        quantization: The resolved quantization sub-mode.
        saturation_dn: The resolved ADC ceiling.

    Returns:
        The curve (see :attr:`DetectorParams.sqrt_lut`).

    Raises:
        DetectorParamError: If the camera does not catalog the downlink table, or the
            frame compands through a table that decodes above the ADC ceiling.
    """
    try:
        downlink_table = resolve_downlink_table(instrument, detector_block.get('downlink_table'))
    except ValueError as exc:
        raise DetectorParamError(str(exc)) from exc
    sqrt_lut = resolve_sqrt_lut(downlink_table, saturation_dn=saturation_dn)
    if quantization == 'sqrt_lut' and downlink_table is not None:
        try:
            downlink_table.check_ceiling(saturation_dn)
        except ValueError as exc:
            raise DetectorParamError(f'sim instrument {instrument!r}: {exc}') from exc
    return sqrt_lut
