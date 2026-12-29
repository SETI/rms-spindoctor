"""The detector stage: composed signal to digitized detector counts.

This is the normative unit chain of the renderer.  For a CCD the composed
intensive signal is converted to electrons through the integration time, the
point-source electron plane is added, and the frame passes through Poisson shot noise,
electron-domain full-well bloom, read noise, banding, gain to DN, bias
structure, quantization, and the ADC clip.  A frame therefore saturates at the lower
of ``full_well_e / gain_e_per_dn`` plus the bias and the ADC clip: which one comes
first depends on the camera and its gain state.

The shot noise is sampled per pixel
(:func:`~spindoctor.sim.render.detector.shot_noise.sample_poisson`): one uniform
per pixel, turned into a count through that pixel's Poisson distribution.  No
random draw in the chain takes a number of values that depends on the signal, so
changing the signal in one pixel changes the noise drawn for that pixel alone.

The Voyager vidicon skips the electron conversion and applies its noise directly
in DN (line-correlated read noise plus any banding); its point sources (stars) and
its cosmic-ray hits are already DN and are added onto the converted signal before
that DN noise.  A calibrated (I/F) scene renders through the full DN chain and then
inverts the calibration transform, so calibrated products carry propagated shot/read
noise and quantization texture in I/F units.

The deterministic conversion (signal to DN) always runs -- it is what makes a DN
frame -- while the stochastic and structured sub-effects (shot noise, read noise,
cosmic rays, dark/hot pixels, banding, bias structure) activate only when their
scene block or a group of ``instrument_defaults`` requests them, so a scene with no such
block renders a clean DN frame (the self-consistency floor).

Everything the detector collects over the exposure -- the light, the dark current,
and the cosmic rays and other radiation hits -- collects over the integration time
(:attr:`~spindoctor.sim.render.detector.params.DetectorParams.integration_sec`): the
commanded exposure plus the camera's extra integration time, zero for a camera that
states none and for the vidicon chain.  The frame-transfer smear's share of each
column falls as the integration time grows.  A camera whose shutter opens for less
than the commanded exposure has an offset for each column
(:meth:`~spindoctor.sim.render.detector.params.DetectorParams.shutter_offset_sec`).
That column's light collects over the integration time less its offset, and a
calibrated frame divides by the exposure less it.  The dark current and the radiation
hits still collect over the whole integration time.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from spindoctor.sim.artifact_modes import residual_image_offset_px, transient_amplitude_e
from spindoctor.sim.instruments.navigator_link import navigator_marker
from spindoctor.sim.render.detector.banding import add_banding
from spindoctor.sim.render.detector.bias import add_bias_structure
from spindoctor.sim.render.detector.dark import (
    add_dark_current,
    add_readout_dark,
    readout_dark_profile,
)
from spindoctor.sim.render.detector.detector_maps import AmplitudeLaw, detector_column_map
from spindoctor.sim.render.detector.fixed_pattern import (
    add_fixed_pattern_dn,
    add_fixed_pattern_response,
)
from spindoctor.sim.render.detector.params import DetectorParams, calibration_map
from spindoctor.sim.render.detector.pixel_defects import (
    HotPixelPopulation,
    add_bright_dark_pairs,
    add_hot_pixels,
)
from spindoctor.sim.render.detector.quantization import quantize_dn
from spindoctor.sim.render.detector.saturation import add_serial_tail, apply_saturation
from spindoctor.sim.render.detector.shot_noise import sample_poisson
from spindoctor.sim.render.detector.shutter import (
    apply_frame_transfer_smear,
    apply_shutter_offset,
    apply_shutter_shading,
)
from spindoctor.sim.render.detector.transients import (
    add_cosmic_rays,
    deposit_morphological_events,
)
from spindoctor.sim.render.detector.vidicon import (
    add_residual_image,
    add_sky_pattern,
    apply_beam_bend,
)
from spindoctor.sim.render.feature_loci import dilated_pixels, extract_feature_loci
from spindoctor.sim.render.stages import SimFrame
from spindoctor.sim.seeds import derive_effect_seed
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType, NDArrayIntType

__all__ = [
    'EXPOSURE_REF_READERS',
    'NOISE_KEYS_READ',
    'DetectorApplier',
    'DetectorContext',
    'apply_detector',
    'keep_off_marker',
    'keep_valid_off_marker',
]

# The noise keys the calibration inverse reads, on either chain, for a calibrated frame.
_CALIBRATION_KEYS = frozenset({'calibration_column_residual_e', 'calibration_pixel_residual_e'})

#: The scene ``noise`` keys each detector chain reads, as paths within the block, keyed by
#: ``detector_model``.  A frame rendered through a chain ignores every other ``noise``
#: key.  The CCD chain reads every key outside the ``vidicon`` sub-block.  The vidicon
#: chain reads the cosmic-ray rate, which it applies over the exposure alone, and the
#: read noise of the ``vidicon`` sub-block; each of its hits fills the chain's full
#: scale.  A calibrated frame subtracts the calibration residuals on either chain.
NOISE_KEYS_READ: dict[str, frozenset[str]] = {
    'ccd': frozenset(
        {
            'poisson',
            'read_noise_dn',
            'cosmic_ray_events_per_pixel_per_sec',
            'cosmic_ray_readout_dwell_sec',
            'cosmic_ray_amplitude_e',
            'cosmic_ray_spread_px',
            'dark_current_e_per_sec',
        }
    )
    | _CALIBRATION_KEYS,
    'vidicon': frozenset(
        {
            'cosmic_ray_events_per_pixel_per_sec',
            'vidicon.read_noise_line_dn',
            'vidicon.read_noise_pixel_dn',
        }
    )
    | _CALIBRATION_KEYS,
}

#: The detector chains that read the scene's ``detector.exposure_ref_sec``, by
#: ``detector_model``.  The CCD chain scales a frame's electrons, and its calibration
#: inverse, by the integration time over the reference exposure.  The vidicon chain's DN
#: scale carries its own exposure term, so a frame rendered through it ignores the key.
EXPOSURE_REF_READERS: frozenset[str] = frozenset({'ccd'})


# The detector streams that hold a property of the camera rather than of one frame.
# A real camera shows the same hot pixels, the same per-pixel response, the same
# column offsets, and the same warm columns in every frame, so these streams draw
# from the scene's random_seed even when the scene sets a noise_seed.  Every other
# detector stream is drawn fresh for each frame and follows noise_seed.
_CAMERA_STREAMS: frozenset[str] = frozenset(
    {'hot_pixels', 'fixed_pattern', 'fixed_pattern_dn', 'readout_dark_columns'}
)


def _stream_rng(dp: DetectorParams, effect: str) -> np.random.Generator:
    """A generator for one detector sub-effect, seeded independently by name.

    The stream is named ``detector/<effect>``.  A fixed-pattern stream derives from
    the scene's ``random_seed`` and every per-frame stream from its ``noise_seed``,
    so a scene that sets ``noise_seed`` draws new noise on the same camera.
    """
    seed = dp.random_seed if effect in _CAMERA_STREAMS else dp.noise_seed
    return np.random.default_rng(derive_effect_seed(seed, f'detector/{effect}'))


def _feature_pool(
    frame: SimFrame, dp: DetectorParams, mode_name: str
) -> tuple[NDArrayIntType, NDArrayIntType] | None:
    """The pixels a mode places its events among when it places them adversarially.

    Returns the dilated navigation-feature pixels if the mode is one of
    ``dp.adversarial_modes``, and None, for the mode's own placement, otherwise.
    """
    if mode_name not in dp.adversarial_modes:
        return None
    loci = extract_feature_loci(frame.truth, frame.signal.shape)
    return dilated_pixels(loci, radius=3, shape=frame.signal.shape)


def _convert_to_electrons(signal: NDArrayFloatType, dp: DetectorParams) -> NDArrayFloatType:
    """Convert the intensive signal to electrons through the integration time.

    A signal of 1.0 deposits ``signal_full_scale_e`` electrons in a native pixel
    when the frame integrates for the reference exposure; a binned frame pixel sums
    ``binning**2`` native pixels of it.  A signal above 1 is converted in proportion,
    and the full-well cap that follows saturates it.
    """
    scale = (
        dp.signal_full_scale_e
        * dp.binning**2
        * (dp.integration_sec / dp.exposure_ref_sec if dp.exposure_ref_sec > 0.0 else 1.0)
    )
    # Radiance is never negative, so the conversion floors the signal at 0.
    return np.maximum(signal, 0.0) * scale


@dataclass
class DetectorContext:
    """What every detector applier of a frame shares.

    Parameters:
        frame: The frame being digitized, for its navigation features and star records.
        dp: The resolved detector parameters.
        gain_e_per_dn: The units per DN of the plane the readout modes act on: the gain
            on the CCD's electron plane, and 1 on the vidicon's DN plane.
        bloom_length: The length, in pixels, of the column bloom the full-well cap
            spreads, which the ``bloom`` applier sets ahead of the cap.
    """

    frame: SimFrame
    dp: DetectorParams
    gain_e_per_dn: float
    bloom_length: int = 0


# A detector applier: it changes the plane in place and returns the mode's truth record.
DetectorApplier = Callable[
    [NDArrayFloatType, dict[str, Any], np.random.Generator, DetectorContext], dict[str, Any]
]


def _apply_point(
    plane: NDArrayFloatType,
    appliers: Mapping[str, DetectorApplier],
    ctx: DetectorContext,
    records: dict[str, Any],
) -> None:
    """Apply, in slot order, each active mode that acts at one point of a detector chain.

    Each mode draws from its own stream, ``detector/<mode>``.  A mode that acts at two
    points of a chain adds the second point's record to the first's.

    Parameters:
        plane: The plane the modes act on at this point, changed in place.
        appliers: The appliers of the modes that act at this point, keyed by mode name.
        ctx: The chain's shared context, whose detector parameters hold the active modes.
        records: The applied modes' truth records, which receive each mode's record.
    """
    for name, cfg in ctx.dp.detector_modes.items():
        applier = appliers.get(name)
        if applier is None:
            continue
        record = applier(plane, cfg, _stream_rng(ctx.dp, name), ctx)
        records[name] = {**records.get(name, {}), **record}


def _apply_ccd(frame: SimFrame, dp: DetectorParams, rng: np.random.Generator) -> None:
    """Run the CCD electron unit chain, overwriting the signal plane with DN.

    A camera's shutter offset scales the light of the scene and its stars first.  The
    registry's detector artifact modes render at their physical point in the chain
    (:data:`_CCD_POINTS`): the shutter shading and the fixed-pattern response scale the
    light; the readout dark, the frame-transfer smear, and the hot pixels join the
    collected charge before Poisson; the anti-blooming pairs, radiation transients, and
    column bloom follow the shot term; banding is added in electrons before the gain
    divide; and the bias structure, the additive fixed pattern, and the saturation
    serial tail ride on the digitized DN before quantization.
    """
    ctx = DetectorContext(frame=frame, dp=dp, gain_e_per_dn=dp.gain_e_per_dn)
    records: dict[str, Any] = {}
    electrons = _convert_to_electrons(frame.signal, dp)
    # Point sources are already electrons; add them AFTER the intensive
    # conversion and BEFORE Poisson so stars never pass through the signal scale.
    electrons += frame.point_e
    shutter_offset = dp.shutter_offset_sec(electrons.shape[1])
    if shutter_offset is not None:
        # Both terms hold the light of the whole integration time, and the shutter lets
        # each column see it for that time less the column's offset (#1230).
        apply_shutter_offset(
            electrons, integration_sec=dp.integration_sec, offset_sec=shutter_offset
        )
        _scale_star_flux_to_shutter(frame, dp.integration_sec, shutter_offset)
    _apply_point(electrons, _CCD_POINTS['light'], ctx, records)
    add_dark_current(
        electrons,
        rate_e_per_sec=dp.dark_current_e_per_sec,
        exposure_sec=dp.integration_sec,
    )
    # Hot pixels are dark charge, so they join the collected charge before Poisson
    # and carry its shot noise.
    _apply_point(electrons, _CCD_POINTS['charge'], ctx, records)
    if dp.poisson:
        # One uniform per pixel, whatever the means, so a change to one pixel's
        # mean (a zero-crossing convolution tail, a last-bit FFT difference)
        # changes only that pixel's count and leaves the read noise drawn after
        # it in place (#911).
        electrons = sample_poisson(rng, electrons)
    _apply_point(electrons, _CCD_POINTS['shot'], ctx, records)
    # A binned pixel holds its block's binning**2 native wells, the charge the
    # signal scale and the I/F calibration both assume.
    apply_saturation(
        electrons, full_well_e=dp.full_well_e * dp.binning**2, bloom_length=ctx.bloom_length
    )
    # Cosmic rays deposit AFTER the bloom cap, so a full-well-scale hit reaches
    # the ADC ceiling and lands on the orchestrator's masks; a modest hit stays
    # below it, as most real ones do.
    add_cosmic_rays(
        electrons,
        events_per_pixel_per_sec=dp.cosmic_ray_events_per_pixel_per_sec,
        exposure_sec=dp.integration_sec,
        amplitude_e=dp.cosmic_ray_amplitude_e,
        rng=_stream_rng(dp, 'cosmic_rays'),
        readout_dwell_sec=dp.cosmic_ray_readout_dwell_sec,
        spread_px=dp.cosmic_ray_spread_px,
    )
    if dp.read_noise_e > 0.0:
        electrons += rng.normal(0.0, dp.read_noise_e, size=electrons.shape)
    _apply_point(electrons, _CCD_POINTS['readout'], ctx, records)
    dn = electrons / dp.gain_e_per_dn + dp.bias_dn
    _apply_point(dn, _CCD_POINTS['dn'], ctx, records)
    dn = quantize_dn(
        dn,
        mode=dp.quantization,
        saturation_dn=dp.saturation_dn,
        contour_step=dp.quantization_contour_step,
        sqrt_lut=dp.sqrt_lut,
    )
    np.clip(dn, 0.0, dp.saturation_dn, out=dn)
    frame.signal[:] = dn
    if records:
        frame.truth.setdefault('artifacts', {}).update(records)


def _scale_star_flux_to_shutter(
    frame: SimFrame, integration_sec: float, offset_sec: NDArrayFloatType
) -> None:
    """Scale each star's recorded electrons to what its column's shutter delivered.

    The radiance stage records a star's electrons over the whole integration time, and the
    shutter lets the star's column see the light for that time less the column's offset.

    Parameters:
        frame: The frame whose ``star_info`` truth records are updated.
        integration_sec: The time the frame collects light, in seconds.
        offset_sec: The shutter offset of each column, in seconds.
    """
    star_info = frame.truth.get('star_info')
    if not star_info or integration_sec <= 0.0:
        return
    last = offset_sec.size - 1
    scaled = []
    for info in star_info:
        column = min(max(int(np.floor(info['center_u'] + 0.5)), 0), last)
        share = max(integration_sec - float(offset_sec[column]), 0.0) / integration_sec
        scaled.append({**info, 'total_flux': info['total_flux'] * share})
    frame.truth['star_info'] = scaled


def _readout_dark_profile(size_v: int, cfg: Mapping[str, Any], binning: int) -> NDArrayFloatType:
    """The readout dark per line of the frame, from the mode's resolved configuration."""
    return readout_dark_profile(
        size_v,
        amplitude=float(cfg['amplitude'] or 0.0),
        nonlinear=float(cfg['nonlinear']),
        binning=binning,
    )


def _apply_vidicon(frame: SimFrame, dp: DetectorParams, rng: np.random.Generator) -> None:
    """Run the vidicon DN chain: the signal stays in DN, with DN-domain noise.

    The vidicon is not photon-noise dominated, so its signal maps straight to DN
    (``vidicon_dn_per_if`` per unit of signal, capped at the full scale, which for a
    camera that states a DN scale follows the exposure and the Sun distance) and the
    noise is applied in DN: a line-correlated
    read-noise term (a per-line offset plus a within-line white component) and the
    banding mode's bands, then 8-bit quantization.  The registry's detector artifact
    modes render at their physical point in the chain (:data:`_VIDICON_POINTS`).

    A frame drawn with its camera's noise also takes its large-scale sky pattern
    (:func:`~spindoctor.sim.render.detector.vidicon.add_sky_pattern`), drawn from the
    stream ``detector/sky_pattern``.  The real pattern lies in the raw signal, so it is
    added before the bias, the quantization, and the ADC clip.  A saturated pixel
    therefore reads the ceiling even where the pattern is negative.

    Cosmic rays (``noise.cosmic_ray_events_per_pixel_per_sec``, with the CCD
    chain's meaning: expected events per pixel per second of exposure) land on
    the photoconductive target, which stores the image as charge until the
    electron beam reads it.  A charged particle crossing the target discharges it
    the way light does, so a hit joins the stored image: after the erase-cycle
    residual (a ghost of the prior frame, which this frame's hits don't reach)
    and before the readout, so the beam's read noise, readout dark, banding, and
    bend all act on it.  Each hit deposits at least the DN full
    scale (``full_well_dn``) and the target saturates there, so the core of a hit
    holds exactly the full scale and digitizes at the ADC ceiling, as a CCD hit
    does.
    """
    ctx = DetectorContext(frame=frame, dp=dp, gain_e_per_dn=1.0)
    records: dict[str, Any] = {}
    signal_dn = np.maximum(frame.signal, 0.0) * dp.vidicon_dn_per_if
    size_v, size_u = signal_dn.shape
    # Point sources on the vidicon are in DN (the vidicon works in DN throughout):
    # add them onto the converted signal before the DN-domain noise, so
    # the read noise and the bands ride on the star cores as they do on the
    # extended signal.  The optics PSF shapes them first.  The shutter shades
    # the exposure, and the photoconductive target stores at most its full-scale
    # charge, so the exposure saturates there after the shading.
    dn: NDArrayFloatType = signal_dn + frame.point_e
    _apply_point(dn, _VIDICON_POINTS['light'], ctx, records)
    np.minimum(dn, dp.full_well_dn, out=dn)
    # The erase-cycle residual image is a pre-noise ghost of the prior frame, whose
    # own charge the target capped at full scale too.
    _apply_point(dn, _VIDICON_POINTS['charge'], ctx, records)
    hits = np.zeros_like(dn)
    add_cosmic_rays(
        hits,
        events_per_pixel_per_sec=dp.cosmic_ray_events_per_pixel_per_sec,
        exposure_sec=dp.integration_sec,
        amplitude_e=dp.full_well_dn,
        rng=_stream_rng(dp, 'cosmic_rays'),
    )
    # The charge read by the beam is the exposure, the residual image, and the hits
    # together, and the target holds at most its full scale of it.  The readout noise
    # rides on the saturated charge.
    dn = np.minimum(dn + hits, dp.full_well_dn)
    line_sigma = dp.vidicon_read_noise_line_dn
    pixel_sigma = dp.vidicon_read_noise_pixel_dn
    if line_sigma > 0.0:
        dn = dn + rng.normal(0.0, line_sigma, size=(size_v,))[:, None]
    if pixel_sigma > 0.0:
        dn = dn + rng.normal(0.0, pixel_sigma, size=(size_v, size_u))
    # The brightness-dependent beam bend, last of the readout modes, warps the formed
    # image before digitizing.
    _apply_point(dn, _VIDICON_POINTS['readout'], ctx, records)
    # The dark sky's large-scale pattern lies in the raw signal, so it is quantized and
    # clipped with the signal.  A saturated pixel stays at the ADC ceiling.
    add_sky_pattern(
        dn,
        dp.vidicon_sky_pattern_dn,
        half_field_px=_half_field_px(frame, dp),
        rng=_stream_rng(dp, 'sky_pattern'),
    )
    dn = dn + dp.bias_dn
    dn = quantize_dn(
        dn,
        mode=dp.quantization,
        saturation_dn=dp.saturation_dn,
        contour_step=dp.quantization_contour_step,
        sqrt_lut=dp.sqrt_lut,
    )
    np.clip(dn, 0.0, dp.saturation_dn, out=dn)
    frame.signal[:] = dn
    if records:
        frame.truth.setdefault('artifacts', {}).update(records)


def _shutter_shading(
    plane: NDArrayFloatType, cfg: dict[str, Any], rng: np.random.Generator, ctx: DetectorContext
) -> dict[str, Any]:
    """Apply the shutter_shading mode to the collected light."""
    return apply_shutter_shading(
        plane,
        top_factor=float(cfg['top_factor'] or 0.0),
        bottom_factor=float(cfg['bottom_factor'] or 0.0),
    )


def _fixed_pattern_response(
    plane: NDArrayFloatType, cfg: dict[str, Any], rng: np.random.Generator, ctx: DetectorContext
) -> dict[str, Any]:
    """Apply the fixed_pattern mode's per-pixel response to the collected light."""
    return add_fixed_pattern_response(
        plane,
        prnu_rms=float(cfg['prnu_rms'] or 0.0),
        vignetting_frac=float(cfg['vignetting_frac'] or 0.0),
        dust_donut_count=int(cfg['dust_donut_count'] or 0),
        rng=rng,
    )


def _fixed_pattern_dn(
    plane: NDArrayFloatType, cfg: dict[str, Any], rng: np.random.Generator, ctx: DetectorContext
) -> dict[str, Any]:
    """Apply the fixed_pattern mode's additive stitch comb and jail bars to the DN.

    The DN pattern draws from its own camera stream, ``detector/fixed_pattern_dn``, so
    it is independent of the response the mode's own stream draws.
    """
    record = add_fixed_pattern_dn(
        plane,
        stitch_period_px=int(cfg['stitch_period_px'] or 0),
        stitch_amplitude_dn=float(cfg['stitch_amplitude_dn'] or 0.0),
        jail_bar_dn=float(cfg['jail_bar_dn'] or 0.0),
        rng=_stream_rng(ctx.dp, 'fixed_pattern_dn'),
    )
    return {**record, 'active': True}


def _readout_dark(
    plane: NDArrayFloatType, cfg: dict[str, Any], rng: np.random.Generator, ctx: DetectorContext
) -> dict[str, Any]:
    """Apply the readout_dark mode, with its enhanced columns drawn once per camera.

    The enhanced columns stand in for the ones read out above hot pixels.  They are a
    seeded set of one column in 32, drawn from the camera stream
    ``detector/readout_dark_columns``, so they are stable per scene seed and
    independent of the hot pixels.
    """
    size_v, size_u = plane.shape
    rbi = float(cfg['rbi_column_factor'])
    rbi_columns = np.zeros(0, dtype=np.int64)
    if rbi > 0.0:
        col_rng = _stream_rng(ctx.dp, 'readout_dark_columns')
        rbi_columns = col_rng.integers(0, size_u, size=max(1, size_u // 32))
    return add_readout_dark(
        plane,
        _readout_dark_profile(size_v, cfg, ctx.dp.binning),
        rbi_column_factor=rbi,
        rbi_columns=rbi_columns,
    )


def _frame_transfer_smear(
    plane: NDArrayFloatType, cfg: dict[str, Any], rng: np.random.Generator, ctx: DetectorContext
) -> dict[str, Any]:
    """Apply the frame_transfer_smear mode to the integrated charge."""
    return apply_frame_transfer_smear(
        plane,
        t_scrub_sec=float(cfg['t_scrub_sec'] or 0.0),
        t_transfer_sec=float(cfg['t_transfer_sec'] or 0.0),
        exposure_sec=ctx.dp.integration_sec,
    )


def _hot_pixels(
    plane: NDArrayFloatType, cfg: dict[str, Any], rng: np.random.Generator, ctx: DetectorContext
) -> dict[str, Any]:
    """Apply the hot_pixels mode: the detector's fixed map, or an adversarial draw.

    If the scene sets the mode's ``pixel_fraction`` and turns its adversarial switch on,
    the population is drawn onto the pixels on and beside the navigation features (limb
    and ring-edge arcs and star positions, dilated by a few pixels).  The population the
    instrument defaults turn on stays on the detector's map.
    """
    dp = ctx.dp
    population = HotPixelPopulation(
        fraction=float(cfg['pixel_fraction']),
        law=AmplitudeLaw(
            kind=str(cfg['amplitude_law']),
            index=float(cfg['amplitude_index'] or 0.0),
            maximum=float(cfg['amplitude_max'] or 0.0),
        ),
        rate_e_per_sec=float(cfg['rate_e_per_sec'] or 0.0),
        readout_sec=float(cfg['readout_sec'] or 0.0),
        readout_e=float(cfg['readout_e'] or 0.0),
        streak_sec=float(cfg['streak_sec'] or 0.0),
        streak_e=float(cfg['streak_e'] or 0.0),
    )
    return add_hot_pixels(
        plane,
        population,
        exposure_sec=dp.integration_sec,
        detector_id=dp.detector_id,
        rng=rng,
        candidate_pool=_feature_pool(ctx.frame, dp, 'hot_pixels'),
        binning=dp.binning,
    )


def _bright_dark_pairs(
    plane: NDArrayFloatType, cfg: dict[str, Any], rng: np.random.Generator, ctx: DetectorContext
) -> dict[str, Any]:
    """Apply the bright_dark_pairs mode with exposure scaling and placement pool.

    ``expected_events_per_sec`` is a rate per second of exposure, so the frame's
    expected pair count is that rate times the integration time.
    """
    expected = float(cfg['expected_events_per_sec']) * ctx.dp.integration_sec
    count = int(rng.poisson(expected)) if expected > 0.0 else 0
    return add_bright_dark_pairs(
        plane,
        count=count,
        amplitude_e=float(cfg['amplitude_e'] or 0.0),
        rng=rng,
        candidate_pool=_feature_pool(ctx.frame, ctx.dp, 'bright_dark_pairs'),
    )


def _radiation_transients(
    plane: NDArrayFloatType, cfg: dict[str, Any], rng: np.random.Generator, ctx: DetectorContext
) -> dict[str, Any]:
    """Apply radiation_transients: cosmic morphology in the Galileo-scaled regime.

    ``expected_events_per_sec`` is a hit rate per second the detector is
    exposed to the environment, scaled by the environment factor.  The detector
    collects hits during the exposure and during the readout dwell -- the dwell
    adds transients in proportion to its length, the regime that forced
    Galileo's faster summation readout -- so the expected spike count is
    ``expected_events_per_sec * environment_factor * (integration_sec +
    readout_dwell_sec)``.  A non-positive integration contributes zero time, so
    such a frame collects only the dwell's hits (the scene validator refuses a
    non-positive ``exposure_sec``, so only a direct caller can pass one).
    """
    rate = float(cfg['expected_events_per_sec'])
    environment = float(cfg['environment_factor'])
    dwell = float(cfg['readout_dwell_sec'])
    exposure = max(ctx.dp.integration_sec, 0.0)
    expected = rate * environment * (exposure + dwell)
    amplitude_e = transient_amplitude_e(cfg, ctx.dp.full_well_e)
    n_events = int(rng.poisson(expected)) if expected > 0.0 else 0
    deposit_morphological_events(
        plane,
        n_events=n_events,
        amplitude_e=amplitude_e,
        rng=rng,
        amplitude_dist='exponential',
    )
    return {'active': n_events > 0, 'expected': expected, 'events': n_events}


def _bloom(
    plane: NDArrayFloatType, cfg: dict[str, Any], rng: np.random.Generator, ctx: DetectorContext
) -> dict[str, Any]:
    """Set the column bloom's length, which the full-well cap after the shot term spreads."""
    bloom_length = int(cfg['bloom_length'] or 0)
    ctx.bloom_length = bloom_length
    return {'active': bloom_length > 0, 'bloom_length': bloom_length}


def _banding(
    plane: NDArrayFloatType, cfg: dict[str, Any], rng: np.random.Generator, ctx: DetectorContext
) -> dict[str, Any]:
    """Apply the banding mode to a plane that holds ``ctx.gain_e_per_dn`` units per DN."""
    return add_banding(
        plane,
        amplitude=float(cfg['amplitude'] or 0.0),
        period_px=float(cfg['period_px'] or 0.0),
        orientation=str(cfg['orientation']),
        horizontal_pattern=str(cfg['horizontal_pattern']),
        freq_step_factor=float(cfg['freq_step_factor']),
        dark_step_dn=float(cfg['dark_step_dn']),
        ringing_amplitude=float(cfg['ringing_amplitude']),
        ringing_period_px=float(cfg['ringing_period_px']),
        ringing_decay_px=float(cfg['ringing_decay_px']),
        binning=ctx.dp.binning,
        gain_e_per_dn=ctx.gain_e_per_dn,
        rng=rng,
    )


def _bias_structure(
    plane: NDArrayFloatType, cfg: dict[str, Any], rng: np.random.Generator, ctx: DetectorContext
) -> dict[str, Any]:
    """Apply the bias_structure mode to the DN image."""
    return add_bias_structure(
        plane,
        pedestal_sigma_dn=float(cfg['pedestal_sigma_dn'] or 0.0),
        row_gradient_dn=float(cfg['row_gradient_dn'] or 0.0),
        col_gradient_dn=float(cfg['col_gradient_dn'] or 0.0),
        rng=rng,
    )


def _serial_tail(
    plane: NDArrayFloatType, cfg: dict[str, Any], rng: np.random.Generator, ctx: DetectorContext
) -> dict[str, Any]:
    """Apply the serial_tail mode to the DN beside each saturated run."""
    return add_serial_tail(
        plane,
        saturation_dn=ctx.dp.saturation_dn,
        saturation_frac=float(cfg['saturation_frac']),
        amplitude_dn=float(cfg['amplitude_dn']),
        length_px=int(cfg['length_px']),
        direction=str(cfg['direction']),
    )


def _residual_image(
    plane: NDArrayFloatType, cfg: dict[str, Any], rng: np.random.Generator, ctx: DetectorContext
) -> dict[str, Any]:
    """Apply the residual_image mode: the erase cycle's ghost of the prior frame."""
    offset = residual_image_offset_px(cfg)
    return add_residual_image(
        plane,
        amplitude=float(cfg['amplitude']),
        prior=str(cfg['prior']),
        offset_v=int(offset[0]),
        offset_u=int(offset[1]),
    )


def _beam_bend(
    plane: NDArrayFloatType, cfg: dict[str, Any], rng: np.random.Generator, ctx: DetectorContext
) -> dict[str, Any]:
    """Apply the beam_bend mode: the brightness-dependent warp of the formed image."""
    return apply_beam_bend(
        plane,
        amplitude_px=float(cfg['amplitude_px']),
        full_brightness_dn=ctx.dp.full_well_dn,
    )


# Where each detector artifact mode acts in each chain: the chain's points, in chain
# order, and at each point the appliers of the modes that act there, keyed by registry
# name.  At each point the chain applies the active modes in slot order.  A mode that lacks an
# applier in a chain never renders on it, and fixed_pattern acts at two points of the
# CCD chain: its response on the light and its additive pattern on the DN.
_CCD_POINTS: dict[str, dict[str, DetectorApplier]] = {
    'light': {'shutter_shading': _shutter_shading, 'fixed_pattern': _fixed_pattern_response},
    'charge': {
        'readout_dark': _readout_dark,
        'frame_transfer_smear': _frame_transfer_smear,
        'hot_pixels': _hot_pixels,
    },
    'shot': {
        'bright_dark_pairs': _bright_dark_pairs,
        'radiation_transients': _radiation_transients,
        'bloom': _bloom,
    },
    'readout': {'banding': _banding},
    'dn': {
        'bias_structure': _bias_structure,
        'fixed_pattern': _fixed_pattern_dn,
        'serial_tail': _serial_tail,
    },
}
_VIDICON_POINTS: dict[str, dict[str, DetectorApplier]] = {
    'light': {'shutter_shading': _shutter_shading},
    'charge': {'residual_image': _residual_image},
    'readout': {
        'readout_dark': _readout_dark,
        'banding': _banding,
        'bias_structure': _bias_structure,
        'beam_bend': _beam_bend,
    },
}


def keep_off_marker(values: NDArrayFloatType, marker: float) -> None:
    """Move every value exactly on a numeric marker to the next float above it.

    A calibrated frame's values come from whole DN through an affine map, so
    they fall on a lattice that can cross the marker exactly; a real calibrated
    product is continuous and never carries the marker on a valid pixel.  A NaN
    marker never equals a value, so it leaves ``values`` unchanged.

    Parameters:
        values: The calibrated values, modified in place.
        marker: The frame's missing-data marker, possibly NaN.
    """
    if np.isnan(marker):
        return
    values[values == marker] = np.nextafter(marker, np.inf)


def keep_valid_off_marker(values: NDArrayFloatType, valid: NDArrayBoolType, marker: float) -> None:
    """Move every valid value exactly on a numeric marker to the next float above it.

    A value outside ``valid`` may hold the marker as lost data and is left alone.

    Parameters:
        values: The calibrated values, modified in place.
        valid: Which values are valid pixels, of the shape of ``values``.
        marker: The frame's missing-data marker, possibly NaN.
    """
    kept = values[valid]
    keep_off_marker(kept, marker)
    values[valid] = kept


def _subtract_calibration_residual(dn: NDArrayFloatType, dp: DetectorParams) -> None:
    """Subtract the calibrated product's residual structure from the DN in place.

    A real calibration pipeline subtracts per-pixel models (a dark model, a
    per-line bias) from integer DN, so its product is continuous, and the
    models' mismatch leaves structure the raw frame does not carry.  Two terms
    reproduce it, both in electrons per native pixel and converted by the gain:
    a column pattern fixed per detector
    (:func:`~spindoctor.sim.render.detector.detector_maps.detector_column_map`),
    with sigma ``calibration_column_residual_e``, and a per-frame Gaussian per
    pixel, with sigma ``calibration_pixel_residual_e``.  A binned pixel sums its
    native pixels: the ``b`` rows of a column add coherently and the ``b``
    columns independently, and the pixel term adds in quadrature over the
    ``b**2`` native pixels.  Both sigmas 0 is a no-op.

    Parameters:
        dn: The digitized DN image, modified in place.
        dp: The resolved detector parameters.
    """
    column_e = dp.calibration_column_residual_e
    pixel_e = dp.calibration_pixel_residual_e
    if column_e <= 0.0 and pixel_e <= 0.0:
        return
    b = dp.binning
    size_u = dn.shape[1]
    if column_e > 0.0:
        native = detector_column_map(
            size_u * b, effect='calibration_columns', detector_id=dp.detector_id
        )
        columns = native.reshape(size_u, b).sum(axis=1) * b
        dn -= columns[np.newaxis, :] * column_e / dp.gain_e_per_dn
    if pixel_e > 0.0:
        rng = _stream_rng(dp, 'calibration_residual')
        dn -= rng.normal(0.0, pixel_e * b / dp.gain_e_per_dn, size=dn.shape)


def _half_field_px(frame: SimFrame, dp: DetectorParams) -> float:
    """Half the side of the camera's field, in the pixels of the frame's signal plane.

    A frame on its camera's raw grid spans the raw grid.  On any other frame, each pixel
    spans ``binning`` native pixels, so half the field is half the native frame size over
    the binning.  A camera that does not state a native frame size takes the frame as its
    field.
    """
    if frame.raw_grid is not None:
        return frame.raw_grid.raw_size / 2.0
    if dp.native_frame_size_px is None:
        return float(max(frame.signal.shape)) / 2.0
    return dp.native_frame_size_px / (2.0 * dp.binning)


def _apply_calibration_inverse(frame: SimFrame, dp: DetectorParams, *, marker: float) -> None:
    """Invert the calibration transform: DN to I/F, bias and dark subtracted first.

    Matches the real pipeline: the bias pedestal and dark pedestal are subtracted
    before the exposure divide, so a calibrated frame carries no spurious 1/
    exposure pedestal.  The calibration scale is derived so a noise-free signal
    of 1.0 at the reference exposure round-trips to I/F 1.0.  The calibrated sky
    residual (``calibrated_sky_if``) is then added to every pixel.  A real
    calibrated product's dark sky keeps a residual level, and the residual keeps
    the simulated dark sky off the missing-data marker, which is 0 on every
    calibrated instrument: without it a noise-free dark sky would land on exactly
    0 I/F, and the navigator would count it as missing data.

    Before the divide, the calibration residual
    (:func:`_subtract_calibration_residual`) takes the per-column and per-pixel
    structure out that a real pipeline's per-pixel corrections leave, so the
    calibrated values are continuous like a real product's rather than on the
    integer DN lattice.  A pixel that still lands exactly on a numeric marker
    moves to the next float above it, so no pixel the detector delivers reads as
    missing data: with the residual off, the calibrated values fall on a
    lattice, and for some exposures the subtracted dark pedestal puts a lattice
    point on the marker.

    Parameters:
        frame: The frame whose signal plane is calibrated in place.
        dp: The resolved detector parameters.
        marker: The missing-data marker the navigator applies to the frame, possibly
            NaN.
    """
    calibration = calibration_map(dp, size_u=frame.signal.shape[1])
    if calibration is None:
        return
    # The pipeline's dark model removes the readout dark line by line; the enhanced
    # columns, and the shot noise the dark carried, stay in the product.  The
    # vidicon's readout dark is cataloged as what its calibrated product keeps, so
    # a vidicon frame has none to remove.
    readout_dark = dp.detector_modes.get('readout_dark')
    if dp.detector_model == 'ccd' and readout_dark is not None:
        profile = _readout_dark_profile(frame.signal.shape[0], readout_dark, dp.binning)
        frame.signal -= profile[:, np.newaxis] / dp.gain_e_per_dn
    _subtract_calibration_residual(frame.signal, dp)
    calibrated = calibration.to_if(frame.signal)
    keep_off_marker(calibrated, marker)
    frame.signal[:] = calibrated


def apply_detector(frame: SimFrame) -> None:
    """Detector stage: convert the composed signal to detector counts in place.

    All signal is composed before this stage runs, so the shot term sees the
    noise-free signal it should grow with.  Feature masks in ``frame.truth`` were
    derived from the noise-free signal and are unaffected.

    The shot and read noise draw from the stream ``detector``.  The CCD chain draws one
    uniform per pixel for the shot noise and then one normal per pixel for the read
    noise; the vidicon chain draws its line and pixel read noise.  The number of values
    drawn depends only on the frame's dimensions and the enabled terms, never on the
    signal.  Each structured sub-effect draws from its own ``detector/<effect>`` stream.
    The per-frame streams derive from the scene's ``noise_seed`` when it sets one and
    from its ``random_seed`` otherwise.  The fixed-pattern streams (hot pixels, the
    fixed pattern, and the readout dark's enhanced columns) and each artifact mode's
    activation draw always derive from ``random_seed``.

    Parameters:
        frame: The frame whose signal plane is converted in place.
            The detector parameters are the frame's settings'
            (:attr:`~spindoctor.sim.render.settings.RenderSettings.detector`).
    """
    dp = frame.settings.detector
    # The stream carries the stage's own name and must never be renamed: it seeds the
    # shot and read noise of every committed scene that has them.
    rng = np.random.default_rng(derive_effect_seed(dp.noise_seed, 'detector'))
    if dp.detector_model == 'vidicon':
        _apply_vidicon(frame, dp, rng)
    else:
        _apply_ccd(frame, dp, rng)
    if dp.data_units != 'raw_dn':
        _apply_calibration_inverse(frame, dp, marker=navigator_marker(frame.scene))
