"""The schema of an instrument entry's detector block and readout modes.

An entry's ``detector`` block (:class:`Detector`) holds the values of its detector
chain, and each of its ``readout_modes`` (:class:`ReadoutMode`) holds the detector
values one binning changes.  A readout mode may state any detector key except the
four that belong to the detector as a whole, and each key it leaves out keeps the
unbinned value.  :meth:`Detector.with_readout_mode` merges one over the other.  The
rest of an entry's schema is in :mod:`spindoctor.sim.instruments.schema`.

Each detector value has one type, declared here, such as :data:`BiasDn`.  The
detector block, a readout mode, and a scene's ``detector`` and ``noise`` blocks
(:mod:`spindoctor.sim.scene.truth_detector`) all type the value with it, so the
value has one range wherever it is written.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Annotated, Any

import numpy as np
from pydantic import AfterValidator

from spindoctor.schema import (
    SCHEMA_CONFIG,
    DigitInt,
    Float,
    NonNeg,
    NonNegInt,
    Positive,
    PositiveInt,
    RuleError,
    Str,
    Unit,
)
from spindoctor.schema.errors import RangeError
from spindoctor.sim.artifact_modes.params import DetectorModel, QuantizationMode

__all__ = [
    'VIDICON_CLEAR_FILTER',
    'BiasDn',
    'BiasTable',
    'CalibrationColumnResidualE',
    'CalibrationPixelResidualE',
    'CosmicRayAmplitudeE',
    'CosmicRayEventsPerPixelPerSec',
    'CosmicRayReadoutDwellSec',
    'CosmicRaySpreadPx',
    'DarkCurrentEPerSec',
    'Detector',
    'ExposureRefSec',
    'FilterCombination',
    'FullWellDn',
    'GainState',
    'GainTable',
    'MissingDataRate',
    'RawGrid',
    'ReadNoiseLineDn',
    'ReadNoisePixelDn',
    'ReadoutMode',
    'ReadoutModes',
    'SaturationDn',
    'ShutterOffsetSec',
    'SignalFullScaleFrac',
    'SkyPattern',
    'StarBroadening',
    'VidiconChain',
    'canonical_filter_elements',
]

# The electron-chain keys a CCD entry carries.
_CCD_REQUIRED: tuple[str, ...] = (
    'full_well_e',
    'gain_e_per_dn_by_state',
    'default_gain_state',
    'read_noise_e',
    'dark_current_e_per_sec',
)

# The detector keys a readout mode cannot change: a readout mode bins the same
# detector, so its model, its vidicon chain, and its exposure timing are the
# unbinned mode's.
_READOUT_FIXED_KEYS: tuple[str, ...] = (
    'detector_model',
    'vidicon',
    'extra_integration_sec',
    'shutter_offset_sec',
)

# The number of evenly spaced points across the detector at which a shutter offset's
# range is checked.
_SHUTTER_OFFSET_CHECK_POINTS = 1025


def _non_negative_key(value: int) -> int:
    """Return an integer key if it is at least zero, else raise the range error."""
    if value < 0:
        raise RangeError('a non-negative integer')
    return value


def _positive_key(value: int) -> int:
    """Return an integer key if it is above zero, else raise the range error."""
    if value <= 0:
        raise RangeError('a positive integer')
    return value


def _contiguous_states(table: dict[int, float]) -> dict[int, float]:
    """Return a gain table if its states run without a gap from the lowest one.

    Raises:
        ValueError: If a state is missing between the lowest and the highest.
    """
    states = sorted(table)
    if states and states != list(range(states[0], states[0] + len(states))):
        raise ValueError(f'the gain states {states} must be contiguous integers from {states[0]}')
    return table


def _has_unbinned_mode(modes: dict[int, Any]) -> dict[int, Any]:
    """Return the readout modes if binning 1 is among them.

    Raises:
        RuleError: If it is not.
    """
    if 1 not in modes:
        raise RuleError('binning 1 (the unbinned readout) is not defined', at=(), reads=((1,),))
    return modes


#: The reference exposure, in seconds, at which a signal of 1.0 fills the scaled well.
ExposureRefSec = Positive
#: The bias pedestal, in DN.
BiasDn = NonNeg
#: The ADC ceiling, in DN, at which the frame is clipped.
SaturationDn = Positive
#: The DN full scale of the vidicon chain, or a CCD pixel's full well in DN.
FullWellDn = Positive
#: The fraction of the well that a signal of 1.0 fills at the reference exposure.
SignalFullScaleFrac = Positive
#: The fraction of the pixels lost at random in the downlink.
MissingDataRate = Unit
# The cosmic-ray rate, the cosmic-ray spread, and the dark current each type a camera
# value, stated per native pixel, and a scene value, stated per frame pixel, so a
# binned frame reads the two in different units.  Their range is only "not negative",
# which fits both; a tighter physical bound would fit only one of them.
#: The expected cosmic-ray events per pixel per second.
CosmicRayEventsPerPixelPerSec = NonNeg
#: The time, in seconds, the frame sits exposed to cosmic rays during readout.
CosmicRayReadoutDwellSec = NonNeg
#: The smallest charge a cosmic ray deposits, in electrons.
CosmicRayAmplitudeE = NonNeg
#: The sigma, in pixels, of a cosmic-ray hit's diffusion.
CosmicRaySpreadPx = NonNeg
#: The dark current, in electrons per second.
DarkCurrentEPerSec = NonNeg
#: The calibration's residual column pattern, in electrons.
CalibrationColumnResidualE = NonNeg
#: The calibration's residual per-pixel noise, in electrons.
CalibrationPixelResidualE = NonNeg
#: The vidicon's per-line read noise, in DN.
ReadNoiseLineDn = NonNeg
#: The vidicon's per-pixel read noise, in DN.
ReadNoisePixelDn = NonNeg
#: An electron-chain gain state.
GainState = NonNegInt


def _extra_integration_range(value: float) -> float:
    """Return an extra integration time if it lies in [0, 0.1) seconds, else raise.

    A camera's timing slack is a few milliseconds at most, so the bound refuses
    such a value written in milliseconds.
    """
    if not 0.0 <= value < 0.1:
        raise RangeError('a number of seconds in [0, 0.1)')
    return value


#: The time, in seconds, a detector collects light beyond the commanded exposure.
ExtraIntegrationSec = Annotated[Float, AfterValidator(_extra_integration_range)]


def _shutter_offset_range(coefficients: list[float]) -> list[float]:
    """Return a shutter offset's coefficients if the offset lies in [0, 0.1) s, else raise.

    The offset is checked at evenly spaced points from one edge of the detector to
    the other.  A shutter's offset is a few milliseconds at most, so the bound refuses
    one written in milliseconds.
    """
    if len(coefficients) == 0:
        raise RangeError('at least one coefficient')
    x = np.linspace(0.0, 1.0, _SHUTTER_OFFSET_CHECK_POINTS)
    offset = np.polynomial.polynomial.polyval(x, coefficients)
    if float(offset.min()) < 0.0 or float(offset.max()) >= 0.1:
        raise RangeError('coefficients of an offset in [0, 0.1) seconds across the detector')
    return coefficients


#: The time, in seconds, by which a shutter's exposure falls short of the commanded
#: one, as polynomial coefficients in ascending powers of a native sample's position
#: across the detector, ``sample / (native_frame_size_px - 1)``.
ShutterOffsetSec = Annotated[list[Float], AfterValidator(_shutter_offset_range)]


#: A gain table: electrons per DN, keyed by gain state.  The states are non-negative
#: integers that run without a gap from the lowest one.
GainTable = Annotated[
    dict[Annotated[DigitInt, AfterValidator(_non_negative_key)], Positive],
    AfterValidator(_contiguous_states),
]


#: A bias pedestal table: the bias in DN, keyed by gain state.  A CCD camera's bias
#: differs with the gain state, so its entry states the pedestal of each state that a
#: real frame used.  A state may be left out, so the keys can have gaps.
BiasTable = dict[Annotated[DigitInt, AfterValidator(_non_negative_key)], NonNeg]


def canonical_filter_elements(filter_name: str) -> list[str]:
    """Split a filter combination into its elements as the catalog spells them.

    Each ``+``-separated element is stripped of surrounding whitespace and
    upper-cased, which is how a scene's ``detector.filter`` is read before lookup.

    Parameters:
        filter_name: A filter combination, such as ``'cl1 + grn'``.

    Returns:
        The elements, such as ``['CL1', 'GRN']``.
    """
    return [element.strip().upper() for element in filter_name.split('+')]


def _canonical_combination(name: str) -> str:
    """Return a filter combination if a scene's filter could fold onto its spelling.

    A scene's filter is stripped and upper-cased element by element before lookup,
    so a key spelled any other way could never be selected.

    Raises:
        ValueError: If an element is empty or the spelling is not canonical.
    """
    elements = canonical_filter_elements(name)
    if '' in elements:
        raise ValueError(f'{name!r} has an empty filter element')
    canonical = '+'.join(elements)
    if canonical != name:
        raise ValueError(
            f'{name!r} is not in canonical form; write {canonical!r} (a scene filter is read '
            'stripped and upper-cased)'
        )
    return name


FilterCombination = Annotated[Str, AfterValidator(_canonical_combination)]

#: The filter taken by a vidicon scene that does not set one.
VIDICON_CLEAR_FILTER = 'CLEAR'


@dataclass(frozen=True)
class RawGrid:
    """The raw grid on which a vidicon camera is read out, resampled by the archive.

    A camera that states one has a full frame drawn through its vidicon chain and the
    archive's raw-grid steps on this grid, and then resampled to the frame's own grid
    (see :mod:`spindoctor.sim.render.raw_grid`).

    Parameters:
        size_px: The raw grid's side, in pixels.
        positions: The name of the camera's table of reseau mark positions on the raw
            and the archive product grids, which anchors the resample.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    size_px: PositiveInt
    positions: Str


@dataclass(frozen=True)
class SkyPattern:
    """The large-scale pattern of a vidicon's calibrated dark sky.

    A calibrated frame's dark sky is not flat: its level changes smoothly across the frame,
    differently on each frame.  A frame drawn with the camera's noise adds a surface of five
    terms in ``v`` and ``u``, which run from -1 to 1 across the camera's full field along the
    lines and the samples: ``v``, ``u``, ``(3 v^2 - 1) / 2``, ``(3 u^2 - 1) / 2``, and ``v u``.
    Each term averages to 0 over the field, so the pattern leaves the frame's level as it is.
    Each frame draws each term's coefficient from a normal distribution of mean 0 and the
    term's spread.

    Parameters:
        line_dn: The spread of the coefficient of ``v``, in raw DN.
        sample_dn: The spread of the coefficient of ``u``, in raw DN.
        line_squared_dn: The spread of the coefficient of ``(3 v^2 - 1) / 2``, in raw DN.
        sample_squared_dn: The spread of the coefficient of ``(3 u^2 - 1) / 2``, in raw DN.
        line_sample_dn: The spread of the coefficient of ``v u``, in raw DN.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    line_dn: NonNeg
    sample_dn: NonNeg
    line_squared_dn: NonNeg
    sample_squared_dn: NonNeg
    line_sample_dn: NonNeg

    def spreads(self) -> tuple[float, float, float, float, float]:
        """The five spreads, in the order of the terms."""
        return (
            self.line_dn,
            self.sample_dn,
            self.line_squared_dn,
            self.sample_squared_dn,
            self.line_sample_dn,
        )


@dataclass(frozen=True)
class StarBroadening:
    """The broadening of a bright star's core on a vidicon camera.

    A bright star's raw peak falls below its linear value, while the light in its
    apertures stays near linear.  The simulator draws this as a core that broadens with
    the star's brightness.  The renderer spreads a star's deposit with the broadening
    kernel of added variance ``slope_px2_per_dn * max(x - onset_peak_dn, 0)``.  Here ``x``
    is the star's linear predicted peak above the sky: ``linear_peak_dn_per_s_vmag0``
    times the star's flux over the camera's clear-filter zero point.  The spread conserves
    the star's flux.  A camera whose response is not measured leaves the broadening out,
    and its stars keep the kernel's width.

    Parameters:
        linear_peak_dn_per_s_vmag0: The peak, in raw DN above the sky, that a magnitude-0
            star would have per second of exposure through the clear filter if it kept the
            linear response of the camera's faint stars.
        onset_peak_dn: The linear predicted peak, in DN, below which no variance is added.
        slope_px2_per_dn: The variance added per DN of linear predicted peak above the onset,
            in GEOMED pixels squared (the kernel's units).
    """

    __pydantic_config__ = SCHEMA_CONFIG

    linear_peak_dn_per_s_vmag0: Positive
    onset_peak_dn: NonNeg
    slope_px2_per_dn: Positive


@dataclass(frozen=True)
class VidiconChain:
    """The DN-domain scale, sky level, and noise of a vidicon's readout.

    A signal of 1.0 (a surface of I/F 1.0) deposits the DN scale of the frame's filter,
    ``dn_per_s_per_if[filter]``, raw DN per second of exposure at the reference Sun
    distance, and the DN follows the inverse square of the scene's Sun distance from there.
    A filter's passband sets its scale, so the table holds a value only for a filter that
    was measured, and a scene that selects any other filter is refused.

    Parameters:
        dn_per_s_per_if: The raw DN deposited by a surface of I/F 1.0 per second of exposure at
            ``reference_sun_distance_au``, keyed by filter name as the frame labels spell it.
            The table holds ``CLEAR``, the default of a scene that does not set a filter.
        reference_sun_distance_au: The Sun distance, in AU, at which ``dn_per_s_per_if``
            holds.
        calibrated_sky_dn: The median calibrated sky level of the camera's frames, in raw DN,
            zero or above.  The frame's own DN scale (filter, exposure, and Sun distance)
            turns a level into the I/F of a calibrated frame's sky.
        calibrated_sky_scatter_dn: The scatter of the level from frame to frame, in raw DN.
            A frame drawn with the camera's noise takes its level from a normal
            distribution of this standard deviation about ``calibrated_sky_dn``; any other
            frame takes ``calibrated_sky_dn``.
        sky_pattern: The large-scale pattern of the calibrated dark sky, drawn on a frame
            drawn with the camera's noise.
        read_noise_line_dn: The per-line read noise, in DN.
        read_noise_pixel_dn: The per-pixel read noise, in DN, of a frame at the entry's
            bias.
        read_noise_pixel_dn2_per_bias_dn: The rise in per-pixel noise variance, in DN
            squared, for each DN of a frame's bias above the entry's bias.  The variance
            falls by the same amount for each DN below.  The bias of a vidicon frame is its
            raw dark level.  0, the default, keeps the per-pixel noise at
            ``read_noise_pixel_dn`` at every bias.
        raw_grid: The raw grid on which the camera is read out, or None for a camera whose
            frame is drawn on its product grid alone.
        star_broadening: The broadening of a bright star's core, or None for a camera that
            does not broaden its stars.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    dn_per_s_per_if: dict[FilterCombination, Positive]
    reference_sun_distance_au: Positive
    calibrated_sky_dn: NonNeg
    calibrated_sky_scatter_dn: NonNeg
    sky_pattern: SkyPattern
    read_noise_line_dn: ReadNoiseLineDn
    read_noise_pixel_dn: ReadNoisePixelDn
    read_noise_pixel_dn2_per_bias_dn: NonNeg = 0.0
    raw_grid: RawGrid | None = None
    star_broadening: StarBroadening | None = None

    def __post_init__(self) -> None:
        """Refuse a scale table that lacks the clear filter."""
        if VIDICON_CLEAR_FILTER not in self.dn_per_s_per_if:
            raise RuleError(
                f'the vidicon DN scale table needs {VIDICON_CLEAR_FILTER!r}, the default of a '
                'scene that does not set a filter',
                at='dn_per_s_per_if',
                reads=('dn_per_s_per_if',),
            )


@dataclass(frozen=True)
class Detector:
    """An entry's detector block: the values of its detector chain.

    Every entry states the first seven keys, and its signal scale: a CCD entry states the
    fraction ``signal_full_scale_frac`` (read only by a scene that renders it through the
    vidicon chain), and a vidicon entry states the DN scale of its ``vidicon`` chain.  A CCD entry
    also states its electron chain: the full well, gain table, default gain state, read
    noise, and dark current.
    An entry whose filter table states a reference Sun distance leaves out
    ``exposure_ref_sec`` and ``signal_full_scale_e``, since the table and the Sun
    distance set its surface scale.  Every other entry states ``exposure_ref_sec``, and
    a CCD entry states its nominal surface scale, ``signal_full_scale_e``.  A vidicon
    entry states its ``vidicon`` chain.  The other keys are optional.

    Parameters:
        detector_model: The chain the detector stage renders with.
        exposure_ref_sec: The reference exposure, in seconds, at which a signal of
            1.0 fills the scaled well.
        bias_dn: The bias pedestal, in DN: one value for every gain state, or a table
            of the states of ``gain_e_per_dn_by_state`` that a real frame used.  A
            state the table leaves out is refused for a scene.  A readout mode's own
            table replaces this one.
        saturation_dn: The ADC ceiling, in DN, at which the frame is clipped.
        full_well_dn: The DN full scale of the vidicon chain.  A CCD entry repeats its
            ADC ceiling here, which only a scene that renders the camera through the
            vidicon chain reads.
        signal_full_scale_frac: The fraction of the well filled by a signal of 1.0 on the
            vidicon chain, whatever the exposure and the Sun distance.  The CCD chain reads
            ``signal_full_scale_e`` instead, so a CCD entry's value is read only by a
            scene that renders the camera through the vidicon chain.  An entry whose
            ``vidicon`` chain states a DN scale leaves it out, since that scale follows the
            exposure and the Sun distance.
        missing_data_rate: The fraction of the pixels lost at random in the downlink.
        quantization: How the frame is quantized to DN.
        cosmic_ray_events_per_pixel_per_sec: The cosmic-ray rate.
        bias_ls8b_dn: The bias pedestal of a frame read out with the ``ls8b``
            quantization, in DN, by gain state.  The low eight bits read a different
            level than the 12-bit frames of ``bias_dn``, so a camera whose ``bias_dn``
            is a table lists the states it measured at that level, and a scene that
            selects ``ls8b`` at another state is refused unless it states its own
            ``bias_dn``.  A readout mode's own table replaces this one.
        full_well_e: The full well, in electrons.  It sets where a pixel clips and
            nothing else.
        signal_full_scale_e: The nominal surface scale of the CCD chain: the
            electrons a native pixel collects over the reference exposure from a
            signal of 1.0, in a scene that does not set a filter.
        gain_e_per_dn_by_state: Electrons per DN, keyed by gain state.
        default_gain_state: The gain state a scene gets when it sets none.
        read_noise_e: The read noise, in electrons.
        dark_current_e_per_sec: The dark current, in electrons per second.
        extra_integration_sec: The time, in seconds, the detector collects light
            beyond the commanded exposure; zero for a detector that states none.
            Everything a frame collects over its exposure collects over the two
            together.  Only a CCD may state it, since a vidicon's DN scale
            carries its own exposure term.
        shutter_offset_sec: The time, in seconds, by which the shutter's exposure
            falls short of the commanded one, as polynomial coefficients in
            ascending powers of a native sample's position across the detector,
            ``sample / (native_frame_size_px - 1)``; None for a detector that
            states none.  The light each column collects follows the exposure less
            its offset, and the dark current and radiation hits do not.  Only a CCD
            may state it.
        cosmic_ray_readout_dwell_sec: The time, in seconds, the frame sits exposed
            to cosmic rays during readout.
        cosmic_ray_amplitude_e: The smallest charge a cosmic ray deposits, in
            electrons.
        cosmic_ray_spread_px: The sigma, in native pixels, of a hit's diffusion.
        calibrated_sky_if: The calibrated sky residual, in I/F, of a calibrated
            frame.  A detector with a vidicon chain states the pedestal in DN there
            instead, and cannot state this.
        dark_sky_ceiling_if: The realism match's dark-sky ceiling, in I/F.
        calibration_column_residual_e: The calibration's residual column pattern, in
            electrons.
        calibration_pixel_residual_e: The calibration's residual per-pixel noise, in
            electrons.
        vidicon: The vidicon chain.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    detector_model: DetectorModel
    bias_dn: BiasDn | BiasTable
    saturation_dn: SaturationDn
    full_well_dn: FullWellDn
    missing_data_rate: MissingDataRate
    quantization: QuantizationMode
    cosmic_ray_events_per_pixel_per_sec: CosmicRayEventsPerPixelPerSec
    signal_full_scale_frac: SignalFullScaleFrac | None = None
    exposure_ref_sec: ExposureRefSec | None = None
    bias_ls8b_dn: BiasTable | None = None
    full_well_e: Positive | None = None
    signal_full_scale_e: Positive | None = None
    gain_e_per_dn_by_state: GainTable | None = None
    default_gain_state: GainState | None = None
    read_noise_e: NonNeg | None = None
    dark_current_e_per_sec: DarkCurrentEPerSec | None = None
    extra_integration_sec: ExtraIntegrationSec = 0.0
    shutter_offset_sec: ShutterOffsetSec | None = None
    cosmic_ray_readout_dwell_sec: CosmicRayReadoutDwellSec | None = None
    cosmic_ray_amplitude_e: CosmicRayAmplitudeE | None = None
    cosmic_ray_spread_px: CosmicRaySpreadPx | None = None
    calibrated_sky_if: Float | None = None
    dark_sky_ceiling_if: Positive | None = None
    calibration_column_residual_e: CalibrationColumnResidualE | None = None
    calibration_pixel_residual_e: CalibrationPixelResidualE | None = None
    vidicon: VidiconChain | None = None

    def __post_init__(self) -> None:
        """Refuse a detector without its model's keys, or with a key its model cannot use.

        A detector is also refused when its default gain state is not cataloged.
        """
        model = self.detector_model
        required = _CCD_REQUIRED if model == 'ccd' else ('vidicon',)
        missing = sorted(key for key in required if getattr(self, key) is None)
        if missing:
            raise RuleError(
                f'a {model} detector requires the keys {missing}',
                at=(),
                reads=(*missing, 'detector_model'),
            )
        if model != 'vidicon' and self.vidicon is not None:
            raise RuleError(
                f'a {model} detector has no vidicon chain to configure',
                at='vidicon',
                reads=('vidicon', 'detector_model'),
            )
        if self.signal_full_scale_frac is None and self.vidicon is None:
            raise RuleError(
                'a detector states its signal scale as signal_full_scale_frac or as the '
                'DN scale of its vidicon chain',
                at='signal_full_scale_frac',
                reads=('signal_full_scale_frac', 'vidicon'),
            )
        if self.signal_full_scale_frac is not None and self.vidicon is not None:
            raise RuleError(
                'a detector states its signal scale either as signal_full_scale_frac or as '
                'the DN scale of its vidicon chain',
                at='signal_full_scale_frac',
                reads=('signal_full_scale_frac', 'vidicon'),
            )
        if self.vidicon is not None and self.calibrated_sky_if is not None:
            raise RuleError(
                'a detector with a vidicon chain states its calibrated sky level in DN as the '
                "chain's calibrated_sky_dn, so it cannot state calibrated_sky_if",
                at='calibrated_sky_if',
                reads=('calibrated_sky_if', 'vidicon'),
            )
        if model == 'vidicon' and self.extra_integration_sec != 0.0:
            raise RuleError(
                'a vidicon detector takes its exposure through the DN scale of its chain, so it '
                'cannot take an extra integration time',
                at='extra_integration_sec',
                reads=('extra_integration_sec', 'detector_model'),
            )
        if model == 'vidicon' and self.shutter_offset_sec is not None:
            raise RuleError(
                'a vidicon detector takes its exposure through the DN scale of its chain, so it '
                'cannot take a shutter offset',
                at='shutter_offset_sec',
                reads=('shutter_offset_sec', 'detector_model'),
            )
        table = self.gain_e_per_dn_by_state or {}
        for key in ('bias_dn', 'bias_ls8b_dn'):
            bias = getattr(self, key)
            if isinstance(bias, dict) and not set(bias) <= set(self.gain_table):
                raise RuleError(
                    f'the bias states {sorted(bias)} are not all among the gain states '
                    f'{sorted(self.gain_table)}',
                    at=key,
                    reads=(key, 'gain_e_per_dn_by_state'),
                )
        state = self.default_gain_state
        if state is not None and state not in table:
            raise RuleError(
                f'state {state} is not in gain_e_per_dn_by_state {sorted(table)}',
                at='default_gain_state',
                reads=('default_gain_state', ('gain_e_per_dn_by_state', state)),
            )

    @property
    def gain_table(self) -> dict[int, float]:
        """The gain of each state offered by the chain, in electrons per DN.

        A camera without a gain table, such as a vidicon, whose chain is in DN, offers
        the one state 0 at unit gain.
        """
        return dict(self.gain_e_per_dn_by_state or {0: 1.0})

    def has_bias_for_state(self, state: int, quantization: str | None = None) -> bool:
        """Whether the detector states a bias pedestal for one gain state.

        Parameters:
            state: The gain state.
            quantization: The frame's quantization, or None for the detector's own.

        Returns:
            True for a detector that states a single bias value.  For a bias table,
            true when the table lists the state, or, for the ``ls8b`` quantization,
            when ``bias_ls8b_dn`` lists it.
        """
        if not isinstance(self.bias_dn, dict):
            return True
        if (quantization or self.quantization) == 'ls8b':
            return state in (self.bias_ls8b_dn or {})
        return state in self.bias_dn

    def bias_for_state(self, state: int, quantization: str | None = None) -> float:
        """The bias pedestal of one gain state, in DN.

        Parameters:
            state: The gain state, for which :meth:`has_bias_for_state` is true.
            quantization: The frame's quantization, or None for the detector's own.

        Returns:
            The state's entry of the bias table (of ``bias_ls8b_dn`` for the ``ls8b``
            quantization), or the one bias value of a detector that states a single
            value.
        """
        if isinstance(self.bias_dn, dict):
            if (quantization or self.quantization) == 'ls8b':
                return float((self.bias_ls8b_dn or {})[state])
            return float(self.bias_dn[state])
        return float(self.bias_dn)

    def with_readout_mode(self, mode: ReadoutMode) -> Detector:
        """The detector's values in one readout mode.

        Parameters:
            mode: The readout mode.

        Returns:
            A copy of this detector in which each key the mode sets has the mode's
            value.
        """
        return dataclasses.replace(self, **mode.overrides())


@dataclass(frozen=True)
class ReadoutMode:
    """The detector values one binning changes.

    A b-by-b block of native pixels reads out as one pixel.  Each field is a
    :class:`Detector` key, optional, and the keys the mode leaves out keep the
    unbinned values.  A readout mode bins the same detector, so it cannot change
    ``detector_model``, the ``vidicon`` chain, ``extra_integration_sec``, or
    ``shutter_offset_sec``, and the realism match reads the dark-sky ceiling from the
    detector block alone, so it cannot set ``dark_sky_ceiling_if``.

    Parameters:
        detector_model: Refused when set.
        exposure_ref_sec: As :class:`Detector`.
        bias_dn: As :class:`Detector`.
        saturation_dn: As :class:`Detector`.
        full_well_dn: As :class:`Detector`.
        signal_full_scale_frac: As :class:`Detector`.
        missing_data_rate: As :class:`Detector`.
        quantization: As :class:`Detector`.
        cosmic_ray_events_per_pixel_per_sec: As :class:`Detector`.
        bias_ls8b_dn: As :class:`Detector`.
        full_well_e: As :class:`Detector`.
        signal_full_scale_e: As :class:`Detector`.
        gain_e_per_dn_by_state: As :class:`Detector`.
        default_gain_state: As :class:`Detector`.
        read_noise_e: As :class:`Detector`.
        dark_current_e_per_sec: As :class:`Detector`.
        extra_integration_sec: Refused when set.
        shutter_offset_sec: Refused when set.
        cosmic_ray_readout_dwell_sec: As :class:`Detector`.
        cosmic_ray_amplitude_e: As :class:`Detector`.
        cosmic_ray_spread_px: As :class:`Detector`.
        calibrated_sky_if: As :class:`Detector`.
        dark_sky_ceiling_if: Refused when set.
        calibration_column_residual_e: As :class:`Detector`.
        calibration_pixel_residual_e: As :class:`Detector`.
        vidicon: Refused when set.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    detector_model: DetectorModel | None = None
    exposure_ref_sec: ExposureRefSec | None = None
    bias_dn: BiasDn | BiasTable | None = None
    saturation_dn: SaturationDn | None = None
    full_well_dn: FullWellDn | None = None
    signal_full_scale_frac: SignalFullScaleFrac | None = None
    missing_data_rate: MissingDataRate | None = None
    quantization: QuantizationMode | None = None
    cosmic_ray_events_per_pixel_per_sec: CosmicRayEventsPerPixelPerSec | None = None
    bias_ls8b_dn: BiasTable | None = None
    full_well_e: Positive | None = None
    signal_full_scale_e: Positive | None = None
    gain_e_per_dn_by_state: GainTable | None = None
    default_gain_state: GainState | None = None
    read_noise_e: NonNeg | None = None
    dark_current_e_per_sec: DarkCurrentEPerSec | None = None
    extra_integration_sec: ExtraIntegrationSec | None = None
    shutter_offset_sec: ShutterOffsetSec | None = None
    cosmic_ray_readout_dwell_sec: CosmicRayReadoutDwellSec | None = None
    cosmic_ray_amplitude_e: CosmicRayAmplitudeE | None = None
    cosmic_ray_spread_px: CosmicRaySpreadPx | None = None
    calibrated_sky_if: Float | None = None
    dark_sky_ceiling_if: Positive | None = None
    calibration_column_residual_e: CalibrationColumnResidualE | None = None
    calibration_pixel_residual_e: CalibrationPixelResidualE | None = None
    vidicon: VidiconChain | None = None

    def __post_init__(self) -> None:
        """Refuse a key that belongs to the detector as a whole."""
        for key in _READOUT_FIXED_KEYS:
            if getattr(self, key) is not None:
                raise RuleError(
                    f'a readout mode bins the same detector, so it cannot change detector.{key}',
                    at=key,
                )
        if self.dark_sky_ceiling_if is not None:
            raise RuleError(
                'the realism comparison reads the dark-sky ceiling from the detector block, '
                'so a readout mode cannot set it',
                at='dark_sky_ceiling_if',
            )

    def overrides(self) -> dict[str, Any]:
        """The detector keys the mode sets.

        Returns:
            Each key the mode sets, with its value; empty for a mode that keeps every
            unbinned value.
        """
        return {
            item.name: getattr(self, item.name)
            for item in dataclasses.fields(self)
            if getattr(self, item.name) is not None
        }


#: The readout modes, keyed by binning factor.  Binning 1 is always present.
ReadoutModes = Annotated[
    dict[Annotated[DigitInt, AfterValidator(_positive_key)], ReadoutMode],
    AfterValidator(_has_unbinned_mode),
]
