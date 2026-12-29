"""The detector-stage artifact modes: the electronics effects of the detector chain.

Each entry of :data:`DETECTOR_MODES` declares a mode's parameters, with their types,
defaults, and meanings (see :mod:`spindoctor.sim.artifact_modes.params`), and the
detector models whose chain renders it.
"""

from __future__ import annotations

from typing import Literal

from spindoctor.schema import NonNeg, NonNegInt, PositiveInt, Unit
from spindoctor.sim.artifact_modes.params import (
    EXPECTED_EVENTS_PER_SEC,
    PIXEL_FRACTION,
    PROBABILITY,
    ArtifactMode,
    ModeParam,
    detector_mode,
    int_list,
)

__all__ = ['DETECTOR_MODES']

# The chains a mode renders under when only one chain has a stage for it.

_CCD_ONLY: frozenset[str] = frozenset({'ccd'})
_VIDICON_ONLY: frozenset[str] = frozenset({'vidicon'})

# Detector / electronics modes.  Each renders inside the detector stage at the
# physically right point in the unit chain (the readout dark with the dark
# current, banding in electrons pre-DN, fixed_pattern PRNU multiplicative
# pre-Poisson, serial_tail as a post-gain DN undershoot, and so on); the exact
# placement is documented per stage in the detector chain.  A mode with a
# per-instrument shape reads its shape parameters from the catalog when the
# scene leaves them unset.
DETECTOR_MODES: tuple[ArtifactMode, ...] = (
    detector_mode(
        'banding',
        ModeParam(
            'amplitude',
            NonNeg,
            None,
            description=(
                'The amplitude of the bands, in electrons on a CCD camera and'
                ' in DN on a vidicon camera.'
            ),
            absent='no bands',
        ),
        ModeParam(
            'period_px',
            NonNeg,
            None,
            description=(
                'The spatial period of the bands, in frame pixels (rows for '
                'horizontal bands, columns for vertical bands).'
            ),
            absent='no periodic bands, though random horizontal bands need no period',
        ),
        ModeParam(
            'orientation',
            Literal['horizontal', 'vertical', 'both'],
            'horizontal',
            description=(
                "Whether the bands run along the rows ('horizontal'), down "
                "the columns ('vertical'), or both."
            ),
        ),
        ModeParam(
            'horizontal_pattern',
            Literal['periodic', 'random'],
            'periodic',
            description=(
                'Whether the horizontal bands are a sinusoid in the row '
                "number ('periodic') or an independent random offset on each "
                "row ('random')."
            ),
        ),
        ModeParam(
            'freq_step_factor',
            NonNeg,
            1.0,
            description=(
                "The factor by which the periodic horizontal bands' spatial "
                'frequency is multiplied from the middle line of the frame '
                'downward.'
            ),
        ),
        ModeParam(
            'dark_step_dn',
            NonNeg,
            0.0,
            description=(
                'The DN by which the dark level is raised from the middle '
                'line of the frame downward.'
            ),
        ),
        ModeParam(
            'ringing_amplitude',
            NonNeg,
            0.0,
            description=(
                'The amplitude, at the first column, of the damped wave every'
                ' line picks up at its start, in electrons on a CCD camera '
                'and in DN on a vidicon camera.'
            ),
        ),
        ModeParam(
            'ringing_period_px',
            NonNeg,
            0.0,
            description=('The period of the damped line-start wave, in native detector columns.'),
        ),
        ModeParam(
            'ringing_decay_px',
            NonNeg,
            0.0,
            description=(
                'The distance, in native detector columns, over which the '
                'damped line-start wave falls by a factor of e.'
            ),
        ),
        slot=8,
        summary=('Bands along the rows or columns, and a damped wave at the start of each line.'),
        activation=PROBABILITY,
        activation_semantics='per-frame probability the banding is active',
    ),
    detector_mode(
        'bias_structure',
        ModeParam(
            'pedestal_sigma_dn',
            NonNeg,
            None,
            description=(
                'The standard deviation, in DN, of the single offset drawn '
                'for each frame and added to every pixel.'
            ),
            absent='no pedestal offset',
        ),
        ModeParam(
            'row_gradient_dn',
            NonNeg,
            None,
            description=(
                'The peak-to-peak size, in DN, of the linear bias ramp from '
                'the top of the frame to the bottom.'
            ),
            absent='no row gradient',
        ),
        ModeParam(
            'col_gradient_dn',
            NonNeg,
            None,
            description=(
                'The peak-to-peak size, in DN, of the linear bias ramp from '
                'the left of the frame to the right.'
            ),
            absent='no column gradient',
        ),
        slot=9,
        summary=('A per-frame pedestal offset and shallow row and column bias ramps.'),
        activation=PROBABILITY,
        activation_semantics='per-frame probability the bias pedestal / gradients are active',
    ),
    detector_mode(
        'readout_dark',
        ModeParam(
            'amplitude',
            NonNeg,
            None,
            description=(
                'The dark charge a native pixel in the last line collects '
                'while waiting to be read, in electrons on a CCD camera and '
                'in DN on a vidicon camera.'
            ),
            absent='no readout dark',
        ),
        ModeParam(
            'nonlinear',
            NonNeg,
            1.0,
            description=(
                'The exponent of the growth of the readout dark with line '
                'number, where 1 is linear.'
            ),
        ),
        ModeParam(
            'rbi_column_factor',
            Unit,
            0.0,
            description=(
                'The extra fraction of the readout dark that the enhanced '
                'columns collect on top of the rest, where about one column '
                'in 32 is enhanced.'
            ),
        ),
        slot=2,
        summary=('Dark charge that grows down the frame, with extra on some columns.'),
        activation=PROBABILITY,
        activation_semantics='per-frame probability the readout dark is present',
    ),
    detector_mode(
        'shutter_shading',
        ModeParam(
            'top_factor',
            NonNeg,
            None,
            description='The relative exposure at the first line of the frame.',
            absent='no shading',
        ),
        ModeParam(
            'bottom_factor',
            NonNeg,
            None,
            description=(
                'The relative exposure at the last line of the frame, with '
                'the exposure varying linearly between the two.'
            ),
            absent='no shading',
        ),
        slot=0,
        summary=(
            'A line-dependent exposure that changes steadily from the top of '
            'the frame to the bottom.'
        ),
        activation=PROBABILITY,
        activation_semantics='per-frame probability the shutter shading is applied',
    ),
    detector_mode(
        'bloom',
        ModeParam(
            'bloom_length',
            PositiveInt,
            None,
            description=(
                'The distance, in pixels, that charge above the full well '
                'spills up and down each column.'
            ),
            absent='no bloom',
        ),
        slot=7,
        summary='Charge above the full well spilled up and down the columns.',
        activation=PROBABILITY,
        activation_semantics='per-frame probability the electron-domain column bloom is active',
        detector_models=_CCD_ONLY,
    ),
    detector_mode(
        'hot_pixels',
        ModeParam(
            'amplitude_law',
            Literal['exponential', 'power_law'],
            'exponential',
            description=(
                "The distribution of the hot pixels' relative amplitudes: "
                "'exponential' with a mean of 1, or a truncated 'power_law' "
                'between 1 and the maximum.'
            ),
        ),
        ModeParam(
            'amplitude_index',
            NonNeg,
            None,
            description=(
                'The index of the power law, which sets how fast the number '
                'of hot pixels falls with amplitude, and which the '
                'exponential law ignores.'
            ),
            absent='an index of 0, the log-uniform limit of the power law',
        ),
        ModeParam(
            'amplitude_max',
            NonNeg,
            None,
            description=(
                'The largest relative amplitude of the power law, which the '
                'exponential law ignores.'
            ),
            absent='every hot pixel has relative amplitude 1 under the power law',
        ),
        ModeParam(
            'rate_e_per_sec',
            NonNeg,
            None,
            description=(
                'The dark rate, in electrons per second, of a hot pixel of relative amplitude 1.'
            ),
            absent='no rate-driven charge',
        ),
        ModeParam(
            'readout_sec',
            NonNeg,
            None,
            description=(
                'The seconds of its dark rate that a hot pixel collects '
                'outside the exposure each frame.'
            ),
            absent='no extra readout seconds',
        ),
        ModeParam(
            'readout_e',
            NonNeg,
            None,
            description=(
                'The fixed charge, in electrons, that a hot pixel of relative'
                ' amplitude 1 collects each frame whatever the exposure.'
            ),
            absent='no fixed charge',
        ),
        ModeParam(
            'streak_sec',
            NonNeg,
            None,
            description=(
                'The seconds of its dark rate that each line read through a '
                'hot pixel picks up there, per native row.'
            ),
            absent='no rate-driven streak',
        ),
        ModeParam(
            'streak_e',
            NonNeg,
            None,
            description=(
                'The fixed charge, in electrons per native row, that each '
                'line read through a hot pixel of relative amplitude 1 picks '
                'up.'
            ),
            absent='no fixed streak',
        ),
        slot=4,
        summary=('Scattered pixels that collect extra charge, with warm streaks below them.'),
        activation=PIXEL_FRACTION,
        activation_semantics=(
            'the fraction of detector pixels that are hot, a spatial density in [0, 1]'
        ),
        # The vidicon DN chain has no hot-pixel stage.
        detector_models=_CCD_ONLY,
    ),
    detector_mode(
        'radiation_transients',
        ModeParam(
            'environment_factor',
            NonNeg,
            1.0,
            description=(
                'The factor that scales the radiation hit rate for the '
                'environment the spacecraft is in.'
            ),
        ),
        ModeParam(
            'readout_dwell_sec',
            NonNeg,
            0.0,
            description=(
                'The seconds, beyond the integration time, during which the '
                'detector collects hits while it waits to be read.'
            ),
        ),
        ModeParam(
            'amplitude_e',
            NonNeg,
            None,
            description=(
                'The charge scale of a hit, in electrons: hit charges follow '
                'an exponential law whose mean is a quarter of it.'
            ),
            absent='the detector full well',
        ),
        slot=6,
        summary=('Radiation hits, as points, streaks, and splatters, at a rate per second.'),
        activation=EXPECTED_EVENTS_PER_SEC,
        activation_semantics=(
            'a Poisson expected count of radiation spikes per second; the frame expects this '
            'times environment_factor times (the integration time + readout_dwell_sec), the '
            "integration time being exposure_sec plus the camera's extra integration time"
        ),
        detector_models=_CCD_ONLY,
    ),
    detector_mode(
        'bright_dark_pairs',
        ModeParam(
            'amplitude_e',
            NonNeg,
            None,
            description=(
                'The charge, in electrons, added to one pixel of each pair '
                'and removed from the pixel below it.'
            ),
            absent='no pairs',
        ),
        label='Bright and dark pairs',
        slot=5,
        summary=(
            'Vertical pairs of neighboring pixels, one raised and the one '
            'below it lowered by the same charge.'
        ),
        activation=EXPECTED_EVENTS_PER_SEC,
        activation_semantics=(
            'a Poisson expected count of bright/dark pairs per second of exposure; the frame '
            "expects this times the integration time, exposure_sec plus the camera's extra "
            'integration time'
        ),
        detector_models=_CCD_ONLY,
    ),
    detector_mode(
        'frame_transfer_smear',
        ModeParam(
            't_scrub_sec',
            NonNeg,
            None,
            description=(
                'The time, in seconds, the image spends shifting through the '
                'bright rows before the exposure.'
            ),
            absent='no scrub smear',
        ),
        ModeParam(
            't_transfer_sec',
            NonNeg,
            None,
            description=(
                'The time, in seconds, the image spends shifting through the '
                'bright rows after the exposure.'
            ),
            absent='no transfer smear',
        ),
        label='Frame-transfer smear',
        slot=3,
        summary=(
            'A column pedestal from light collected while the image shifts, '
            'differing above and below each column centroid.'
        ),
        activation=PROBABILITY,
        activation_semantics='per-frame probability the frame-transfer smear is applied',
        detector_models=_CCD_ONLY,
    ),
    detector_mode(
        'serial_tail',
        ModeParam(
            'amplitude_dn',
            NonNeg,
            12.0,
            description=(
                'The size, in DN, of the bright overshoot on the pixel just '
                'past a saturated pixel, which is also where the dark '
                'undershoot after it starts.'
            ),
        ),
        ModeParam(
            'length_px',
            PositiveInt,
            8,
            description=('The length, in pixels, of the tail that follows a saturated pixel.'),
        ),
        ModeParam(
            'direction',
            Literal['right', 'left'],
            'right',
            description=(
                "The side of a saturated pixel the tail falls on: 'right' for"
                " increasing column number or 'left' for decreasing."
            ),
        ),
        ModeParam(
            'saturation_frac',
            Unit,
            0.99,
            description=(
                'The fraction of the ADC ceiling at or above which a pixel '
                'counts as saturated and starts a tail.'
            ),
        ),
        slot=11,
        summary=('A short bright then dark tail along the line after each saturated pixel.'),
        activation=PROBABILITY,
        activation_semantics='per-frame probability the saturation serial tail is applied',
        detector_models=_CCD_ONLY,
    ),
    detector_mode(
        'beam_bend',
        ModeParam(
            'amplitude_px',
            NonNeg,
            1.0,
            description=(
                'The largest displacement, in pixels, that the bend gives at full local brightness.'
            ),
        ),
        slot=12,
        summary=(
            'An outward shift of bright edges, into the darker side, that grows with local '
            'brightness.'
        ),
        activation=PROBABILITY,
        activation_semantics='per-frame probability the brightness-dependent limb bend is applied',
        detector_models=_VIDICON_ONLY,
    ),
    detector_mode(
        'residual_image',
        ModeParam(
            'amplitude',
            Unit,
            0.05,
            description=(
                "The strength of the ghost, as a fraction of the prior frame's brightness."
            ),
        ),
        ModeParam(
            'prior',
            Literal['self_offset', 'flat'],
            'self_offset',
            description=(
                'Whether the ghost is a copy of the frame shifted by the '
                "offset ('self_offset') or a uniform level equal to the "
                "frame's mean ('flat')."
            ),
        ),
        ModeParam(
            'offset_px',
            int_list(2),
            description=(
                'The line and column shift, in pixels, of the ghost copy, '
                'positive toward higher line and column numbers, filled with zero '
                'where the shift leaves the frame, used only by the shifted-copy ghost.'
            ),
            absent='a shift of 5 lines and 5 columns',
        ),
        slot=1,
        summary='A faint ghost of a prior frame added to the image.',
        activation=PROBABILITY,
        activation_semantics='per-frame probability the prior-frame ghost is added',
        detector_models=_VIDICON_ONLY,
    ),
    detector_mode(
        'fixed_pattern',
        ModeParam(
            'prnu_rms',
            Unit,
            None,
            description=(
                'The root-mean-square variation, as a fraction of the signal,'
                ' of the per-pixel response.'
            ),
            absent='no response jitter',
        ),
        ModeParam(
            'vignetting_frac',
            Unit,
            None,
            description=(
                'The fractional loss of response at the corners of the frame,'
                ' falling off smoothly from the center.'
            ),
            absent='no vignetting',
        ),
        ModeParam(
            'stitch_period_px',
            PositiveInt,
            None,
            description=('The spacing, in columns, of the raised columns of the stitch comb.'),
            absent='no stitch comb',
        ),
        ModeParam(
            'stitch_amplitude_dn',
            NonNeg,
            None,
            description=('The amount, in DN, by which each stitch-comb column is raised.'),
            absent='no stitch comb',
        ),
        ModeParam(
            'jail_bar_dn',
            NonNeg,
            None,
            description=(
                'The offset, in DN, added to the even columns and subtracted '
                'from the odd columns, or the reverse.'
            ),
            absent='no jail bars',
        ),
        ModeParam(
            'dust_donut_count',
            NonNegInt,
            None,
            description=(
                'The number of faint ring-shaped dust shadows placed at random positions.'
            ),
            absent='no dust donuts',
        ),
        slot=10,
        summary=(
            'Static response variation, vignetting, dust shadows, stitch columns, and jail bars.'
        ),
        activation=PROBABILITY,
        activation_semantics='per-frame probability the static fixed-pattern composite is applied',
        detector_models=_CCD_ONLY,
    ),
)
