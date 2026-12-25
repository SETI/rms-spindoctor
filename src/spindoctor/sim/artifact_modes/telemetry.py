"""The telemetry-stage artifact modes: losses on the way to the ground, and archive scars.

:data:`TELEMETRY_LOSS_MODES` are the structured losses the telemetry stage applies, and
:data:`TELEMETRY_ARTIFACT_MODES` the lossy compression before them and the
archive-processing scars after them.  Each entry declares the mode's parameters, with
their types, defaults, and meanings (see :mod:`spindoctor.sim.artifact_modes.params`).
"""

from __future__ import annotations

from typing import Literal

from spindoctor.schema import Bool, NonNeg, NonNegInt, Positive, PositiveInt, Str, Unit
from spindoctor.sim.artifact_modes.params import (
    AT_LEAST_ONE,
    COUNT_PARAM,
    EXPECTED_EVENTS,
    PERCENTILE_POINTS,
    PROBABILITY,
    ArtifactMode,
    ModeParam,
    int_choice,
    int_list,
    positive_list,
    telemetry_mode,
    unit_list,
)

__all__ = ['TELEMETRY_ARTIFACT_MODES', 'TELEMETRY_LOSS_MODES']

# A percentile table of a share that is uniform over [0, 1]: each value is its own
# percentile.
_UNIFORM_TABLE: tuple[float, ...] = PERCENTILE_POINTS

TELEMETRY_LOSS_MODES: tuple[ArtifactMode, ...] = (
    telemetry_mode(
        'missing_lines',
        ModeParam(
            'contiguous_run',
            Bool,
            False,
            description=(
                'Whether the lost lines form one contiguous run instead of scattered lines.'
            ),
        ),
        slot=6,
        summary=(
            'Whole lines lost to the missing-data marker, as one contiguous run or scattered.'
        ),
        activation=EXPECTED_EVENTS,
        activation_semantics='a Poisson expected count of whole lines lost per frame',
    ),
    telemetry_mode(
        'partial_lines',
        ModeParam(
            'max_surviving_segments',
            PositiveInt,
            1,
            description=(
                'The most good segments a damaged line can keep, where 1 '
                'means a line only loses its end and 2 or more also lets it '
                'lose a middle stretch.'
            ),
        ),
        slot=7,
        summary=('Lines that lose their end, or a middle stretch, to the missing-data marker.'),
        activation=EXPECTED_EVENTS,
        activation_semantics='a Poisson expected count of truncated lines per frame',
    ),
    telemetry_mode(
        'alternating_lines',
        ModeParam(
            'period',
            int_choice(2, 4),
            2,
            description=(
                'The spacing, in lines, of the periodic pattern, so every '
                'second line or every fourth line is affected.'
            ),
        ),
        ModeParam(
            'phase',
            NonNegInt,
            0,
            description=(
                'The line number, counted from the top and wrapped to the '
                'period, at which the periodic pattern starts.'
            ),
        ),
        # 'drop' blanks every Nth line (severe-Huffman entropy dropout); 'keep'
        # blanks all BUT every Nth line (a vertical-decimation readout format).
        ModeParam(
            'mode',
            Literal['drop', 'keep'],
            'drop',
            description=(
                "Whether the periodic lines are blanked ('drop') or are the "
                "only lines kept while all the others are blanked ('keep')."
            ),
        ),
        slot=8,
        summary=(
            'Every second or fourth line blanked, or every line except those, on a fixed grid.'
        ),
        activation=PROBABILITY,
        activation_semantics='per-frame probability the periodic line pattern is active',
    ),
    telemetry_mode(
        'compression_truncated_lines',
        # A lossless line compressor whose output must fit each pair of lines into
        # one uncompressed line: block-adaptive Rice coding of horizontal first
        # differences (Rice and Lee, JPL Publication 83-17).  The defaults are that
        # coder's block size and code options on 16-bit words; the content of the
        # frame decides which line pairs lose the end of their second line.
        ModeParam(
            'block_samples',
            PositiveInt,
            16,
            description=('The number of pixels in each block the compressor codes together.'),
        ),
        ModeParam(
            'word_bits',
            PositiveInt,
            16,
            description=(
                'The bits per pixel of one uncompressed line, which sets how '
                'many bits each pair of lines may use after compression.'
            ),
        ),
        ModeParam(
            'id_bits',
            NonNegInt,
            4,
            description=('The number of bits each block spends naming its coding option.'),
        ),
        ModeParam(
            'max_split',
            NonNegInt,
            13,
            description=(
                'The largest number of low-order bits per sample that a block may send unencoded.'
            ),
        ),
        label='Compression-truncated lines',
        slot=5,
        summary=(
            'Line ends lost where a lossless compressor cannot fit a pair of '
            'lines in the space of one.'
        ),
        activation=PROBABILITY,
        activation_semantics='per-frame probability that the frame was compressed losslessly',
    ),
    telemetry_mode(
        'edited_frame',
        # A generic fallback band width, so a bare probability keeps a centered
        # band; a camera's config states its own as a shape default.  An
        # explicit half_frame wins over the band.
        ModeParam(
            'band_width_px',
            PositiveInt,
            440,
            description=(
                'The width, in pixels, of the centered band of columns that '
                'is kept when the frame is edited to a band.'
            ),
        ),
        ModeParam(
            'half_frame',
            Bool,
            False,
            description=(
                'Whether the edit keeps one half of the frame height instead '
                'of a centered band of columns.'
            ),
        ),
        ModeParam(
            'half',
            Literal['top', 'bottom'],
            'top',
            description=(
                'Which half of the frame is kept when the edit keeps half the'
                ' frame: the top half or the bottom half.'
            ),
        ),
        slot=3,
        summary=(
            'A frame cut down to a centered band of columns or to half its '
            'height, the rest blanked.'
        ),
        activation=PROBABILITY,
        activation_semantics='per-frame probability the commanded edit is applied',
    ),
    telemetry_mode(
        'truncated_frame',
        # A quarter-frame cut by default, so a bare probability truncates; an
        # explicit lines count wins over the fraction.
        ModeParam(
            'fraction',
            Unit,
            0.25,
            description="The fraction of the frame's lines that is cut off.",
        ),
        ModeParam(
            'lines',
            NonNegInt,
            None,
            description=(
                'The number of lines cut off, which takes the place of the fraction when set.'
            ),
            absent='the cut size comes from the fraction',
        ),
        ModeParam(
            'from',
            Literal['bottom', 'top'],
            'bottom',
            description=(
                'Which edge of the frame the cut lines are taken from, the bottom or the top.'
            ),
        ),
        slot=4,
        summary=('A full-width band of lines at the top or bottom of the frame lost.'),
        activation=PROBABILITY,
        activation_semantics='per-frame probability the frame is truncated',
    ),
    telemetry_mode(
        'missing_blocks',
        # A generic fallback block height; a camera's config states its
        # compression block height as a shape default.
        ModeParam(
            'block_lines',
            PositiveInt,
            8,
            description=(
                'The number of lines in each compression block, which sets '
                'the row grid that lost blocks align to.'
            ),
        ),
        ModeParam(
            'start_mid_line',
            Bool,
            False,
            description=(
                'Whether the first line of a lost block is lost only from a '
                'random column onward, while the rest of the block is lost '
                'whole.'
            ),
        ),
        slot=9,
        summary=(
            'Bands of lines, aligned to the compression block grid, lost to '
            'the missing-data marker.'
        ),
        activation=EXPECTED_EVENTS,
        activation_semantics='a Poisson expected count of compression blocks lost per frame',
    ),
    telemetry_mode(
        'downlink_gaps',
        # Packets lost on the way to the ground take groups of whole lines that start
        # on any line.  The generic fallbacks lose one 8-line group at a uniform line
        # and keep the lines beside it whole; every group starts a cluster of its own,
        # and a cluster's groups would lie one kept line apart.  A camera's config
        # states its measured count, sizes, clustering, and partial lines as shape
        # defaults.  summed_size_percentiles is unset by default, and a binned frame
        # then draws from size_percentiles.
        ModeParam(
            'mean_groups',
            AT_LEAST_ONE,
            1.0,
            description=(
                'The mean number of groups of lost lines in a frame that lost'
                ' packets, counting the one group such a frame always loses.'
            ),
        ),
        ModeParam(
            'dispersion',
            NonNeg,
            0.0,
            description=(
                'How much the number of groups varies beyond a Poisson count: '
                'the extra groups have a variance of their mean plus this '
                'value times their squared mean.'
            ),
        ),
        ModeParam(
            'size_percentiles',
            positive_list(10),
            (8.0,) * 10,
            description=(
                'A percentile table of the number of lines in each lost '
                'group: the sizes at the 0th, 5th, 10th, 25th, 50th, 75th, '
                '90th, 95th, 99th, and 100th percentiles.'
            ),
            absent='8 lines at every percentile',
        ),
        ModeParam(
            'summed_size_percentiles',
            positive_list(10),
            description=(
                'A percentile table of the number of lines in each lost group'
                ' on a binned frame: the sizes at the 0th, 5th, 10th, 25th, '
                '50th, 75th, 90th, 95th, 99th, and 100th percentiles.'
            ),
            absent='size_percentiles',
        ),
        ModeParam(
            'cluster_probability',
            Unit,
            1.0,
            description=(
                'The probability that a lost group starts a new cluster '
                'rather than following the group before it after a short gap.'
            ),
        ),
        ModeParam(
            'gap_percentiles',
            positive_list(10),
            (1.0,) * 10,
            description=(
                'A percentile table of the number of kept lines between two '
                'groups in the same cluster: the gaps at the 0th, 5th, 10th, '
                '25th, 50th, 75th, 90th, 95th, 99th, and 100th percentiles.'
            ),
            absent='1 line at every percentile',
        ),
        ModeParam(
            'head_probability',
            Unit,
            0.0,
            description=(
                'The probability that the line just above a lost group is '
                'itself cut short, losing its end.'
            ),
        ),
        ModeParam(
            'head_kept_percentiles',
            unit_list(10),
            _UNIFORM_TABLE,
            description=(
                'A percentile table of the fraction of its samples a cut line'
                ' above a group keeps: the fractions at the 0th, 5th, 10th, '
                '25th, 50th, 75th, 90th, 95th, 99th, and 100th percentiles.'
            ),
            absent="each percentile's own value, a uniform share",
        ),
        ModeParam(
            'tail_probability',
            Unit,
            0.0,
            description=(
                'The probability that the line just below a lost group is '
                'itself cut short, losing its end.'
            ),
        ),
        ModeParam(
            'tail_kept_percentiles',
            unit_list(10),
            _UNIFORM_TABLE,
            description=(
                'A percentile table of the fraction of its samples a cut line'
                ' below a group keeps: the fractions at the 0th, 5th, 10th, '
                '25th, 50th, 75th, 90th, 95th, 99th, and 100th percentiles.'
            ),
            absent="each percentile's own value, a uniform share",
        ),
        ModeParam(
            'step_samples',
            PositiveInt,
            1,
            description=(
                'The number of pixels in the unit a cut line keeps, so the '
                'pixels it keeps are a whole multiple of this.'
            ),
        ),
        slot=10,
        summary=(
            'Groups of whole lines lost with downlink packets, with the '
            'neighboring lines sometimes cut short.'
        ),
        activation=PROBABILITY,
        activation_semantics=(
            'per-frame probability that the downlink lost packets, which loses at least '
            'one group of whole lines'
        ),
    ),
    telemetry_mode(
        'line_garble',
        slot=11,
        summary=(
            'Lines whose ends, from a random column on, hold garbage values instead of the marker.'
        ),
        activation=EXPECTED_EVENTS,
        activation_semantics='a Poisson expected count of garbled lines per frame',
    ),
    telemetry_mode(
        'pixel_spikes',
        ModeParam(
            'amplitude',
            Literal['bitflip', 'uniform'],
            'bitflip',
            description=(
                "How a spiked pixel's value is chosen: 'bitflip' flips one "
                "random bit of its DN, and 'uniform' replaces it with a "
                'random DN up to the ADC ceiling.'
            ),
        ),
        slot=13,
        summary=('Isolated pixels set to wrong values, by a flipped bit or a random DN.'),
        activation=EXPECTED_EVENTS,
        activation_semantics='a Poisson expected count of spiked pixels per frame',
    ),
    telemetry_mode(
        'dead_pixels',
        COUNT_PARAM,
        ModeParam(
            'low_dn',
            NonNeg,
            0.0,
            description='The DN value a dead pixel reads.',
        ),
        slot=14,
        summary='A fixed set of single pixels that read a low value.',
        activation=EXPECTED_EVENTS,
        activation_semantics=(
            "a Poisson expected count of dead pixels per frame; 'count' plants a fixed number "
            'instead'
        ),
    ),
    telemetry_mode(
        'dead_columns',
        COUNT_PARAM,
        ModeParam(
            'low_dn',
            NonNeg,
            0.0,
            description='The DN value every pixel of a dead column reads.',
        ),
        slot=12,
        summary='A fixed set of whole columns that read a low value.',
        activation=EXPECTED_EVENTS,
        activation_semantics=(
            "a Poisson expected count of dead columns per frame; 'count' plants a fixed number "
            'instead'
        ),
    ),
    telemetry_mode(
        'embedded_header',
        # A generic fallback header length; a camera's config states its own as
        # a shape default.
        ModeParam(
            'header_px',
            PositiveInt,
            34,
            description=(
                'The number of pixels at the start of the first line that the'
                ' housekeeping header overwrites.'
            ),
        ),
        slot=15,
        summary=('Housekeeping values written over the first pixels of the first line.'),
        activation=PROBABILITY,
        activation_semantics='per-frame probability the row-0 housekeeping header is written',
    ),
    telemetry_mode(
        'truth_window',
        # A generic fallback window size; a camera's config states its own as a
        # shape default.
        ModeParam(
            'size',
            PositiveInt,
            96,
            description=(
                'The side length, in pixels, of the square window that is left clean of '
                'compression damage and of lost blocks.'
            ),
        ),
        ModeParam(
            'position',
            int_list(2),
            description=("The line and column of the window's top-left corner, in pixels."),
            absent='a window centered on the frame',
        ),
        slot=0,
        summary=(
            'A square window left untouched by DCT compression, compression-truncated '
            'lines, and lost blocks.'
        ),
        activation=PROBABILITY,
        activation_semantics='per-frame probability the losslessly-clean carve-out is commanded',
    ),
    telemetry_mode(
        'cutout_window',
        ModeParam(
            'rect',
            int_list(4),
            description=(
                'The rectangle that survives, as the first line, last line '
                '(exclusive), first column, and last column (exclusive), in '
                'pixels.'
            ),
            absent='the central half of the frame in each direction',
        ),
        slot=2,
        summary=('Everything outside a commanded rectangle blanked, leaving only the window.'),
        activation=PROBABILITY,
        activation_semantics='per-frame probability the commanded cut-out window is applied',
    ),
)

# Telemetry-stage artifact modes beyond the structured loss modes: the lossy
# compression blockiness (before structured loss) and the geometric-resample
# archive-processing scars (after structured loss).  ``resample_texture`` is a
# telemetry mode, not a detector mode: it emulates the archive resample the
# pipeline consumes, so it runs after the loss modes rather than in the detector.
TELEMETRY_ARTIFACT_MODES: tuple[ArtifactMode, ...] = (
    telemetry_mode(
        'compression_dct',
        ModeParam(
            'scale_factor',
            NonNeg,
            8.0,
            description=(
                'The quantization step, in DN, applied to the DCT coefficients of each block.'
            ),
        ),
        ModeParam(
            'block',
            PositiveInt,
            8,
            description=('The side length, in pixels, of each square block that is transformed.'),
        ),
        label='DCT compression',
        slot=1,
        summary=(
            'Block edges and ringing from quantizing the image in blocks of the cosine transform.'
        ),
        activation=PROBABILITY,
        activation_semantics='per-frame probability the lossy DCT compression is applied',
    ),
    telemetry_mode(
        'reseau_scars',
        # The camera's own table of mark positions, the scar radius, and the number
        # of marks kept; a camera's config states its own as shape defaults.
        ModeParam(
            'positions',
            Str,
            None,
            description=(
                "The name of the camera's table of reseau mark positions on its "
                'archive product grid.'
            ),
            absent='the camera must state it',
        ),
        ModeParam(
            'patch_radius_px',
            PositiveInt,
            4,
            description='The radius, in pixels, of the smoothed disc at each mark.',
        ),
        ModeParam(
            'mark_count',
            PositiveInt,
            202,
            description=(
                'The most marks kept: a table with more marks is thinned evenly '
                'over its numbering to this many, and one with fewer keeps them all.'
            ),
        ),
        slot=16,
        summary=("Smoothed discs at the camera's reseau marks, where the marks were removed."),
        activation=PROBABILITY,
        activation_semantics='per-frame probability the reseau-removal scars are applied',
    ),
    telemetry_mode(
        'despike',
        # The archive's DESPIKE step changes a pixel that exceeds both its neighbors on the
        # line with a probability that rises with its margin over the larger of the two, to a
        # plateau; a camera states its own measured values as shape defaults.
        ModeParam(
            'p_max',
            Unit,
            0.5,
            description=(
                'The plateau of the probability that a pixel is replaced, reached once its '
                'margin over its brighter line neighbor is well above ``m50_dn``.'
            ),
        ),
        ModeParam(
            'm50_dn',
            NonNeg,
            5.0,
            description=(
                'The margin, in DN, over the brighter of the two neighbors on the line at which '
                'the probability of replacement is half its plateau.'
            ),
        ),
        ModeParam(
            'width_dn',
            Positive,
            0.5,
            description='The width, in DN, of the rise of the probability of replacement.',
        ),
        ModeParam(
            'max_margin_dn',
            NonNeg,
            40.0,
            description=(
                'The margin, in DN, at and above which a pixel is left alone: the measured '
                'rule does not reach it.'
            ),
        ),
        slot=17,
        summary=(
            'Pixels sharply brighter than both neighbors on their line replaced by the mean '
            'of the two, as the archive does to the cores of faint stars.'
        ),
        activation=PROBABILITY,
        activation_semantics='per-frame probability the archive despike is applied',
    ),
    telemetry_mode(
        'resample_texture',
        ModeParam(
            'warp_amp_px',
            NonNeg,
            0.3,
            description=(
                'The scale, in pixels, of the smooth random displacement the resample applies.'
            ),
        ),
        ModeParam(
            'blank_border_px',
            NonNegInt,
            0,
            description=("The width, in pixels, of the blanked border around the frame's edges."),
        ),
        ModeParam(
            'missing_line_interp',
            Bool,
            False,
            description=(
                'Whether every second line is replaced by the mean of the lines above and below it.'
            ),
        ),
        slot=18,
        summary=(
            'A smooth subpixel warp, with an optional blanked border and '
            'interpolated alternate lines.'
        ),
        activation=PROBABILITY,
        activation_semantics='per-frame probability the archive resample texture is applied',
    ),
)
