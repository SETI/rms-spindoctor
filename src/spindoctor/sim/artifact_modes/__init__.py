"""The artifact-mode registry: the single source of truth for scene defects.

The ``artifacts`` scene block is keyed, besides ``instrument_defaults`` and
``adversarial``, by the artifact-mode names in this registry.  Each mode is
described once here -- its rendering stage (``telemetry`` or ``detector``), its
parameter schema, and whether it is implemented yet -- and every consumer (the
scene validator, the detector stage, the telemetry stage) reads that
description rather than carrying its own copy.  Registering a mode is therefore
the whole job of adding one: a detector-stage mode that is unimplemented today
drops in by flipping its ``implemented`` flag and adding its rendering code, with
no change to the validator or the block schema.  The detector models and the
quantization modes that the scene, the instrument schema, and the sim editor accept
are in :mod:`spindoctor.sim.artifact_modes.params`.

**Availability.**  Which instruments offer a mode is not part of the registry:
each instrument entry lists the modes it offers (see
:mod:`spindoctor.sim.instruments.catalog`), and may state why it does not offer
one.  If a scene sets a mode that its instrument does not offer, validation fails
with that reason, or with a message that lists the instruments that offer it.  The
instrument-agnostic generic entry offers every mode, which keeps unit scenes free
to exercise any shape.

**Activation.**  Every mode carries exactly one activation key, and the key's name
says what quantity it holds, so a scene line reads the same way on every mode:

* ``expected_events`` (count modes: lost lines, lost blocks, spiked pixels,
  dead pixels and columns): the expected number of events per frame, drawn
  Poisson.  It is a non-negative number.  Each of these modes caps the draw at
  the number of places its events can land (the frame's lines, columns, or
  pixels, or ``missing_blocks``'s compression blocks).
* ``expected_events_per_sec`` (rate modes: ``bright_dark_pairs`` and
  ``radiation_transients``): the expected number of events per second, drawn
  Poisson and uncapped.  Each counts over the integration time, ``exposure_sec``
  plus the camera's extra integration time.  ``bright_dark_pairs`` expects this
  rate times the integration time.  ``radiation_transients`` counts hits during
  the readout dwell as well as the integration time, in an environment scaled by
  its ``environment_factor``: it expects ``expected_events_per_sec *
  environment_factor * (integration time + readout_dwell_sec)``.
* ``probability`` (commanded, periodic, and frame-level modes, and every
  deterministic-shape detector mode): the per-frame probability, in [0, 1], that the
  mode activates at all.  ``downlink_gaps`` uses it too: a frame that loses packets
  loses at least one group of lines, and the mode's own parameters draw how many.
* ``pixel_fraction`` (``hot_pixels`` alone): the fraction of detector pixels that
  are hot, a spatial density in [0, 1].

The key defaults to 0.  Under the ``detector_artifacts`` group of
``instrument_defaults``, a mode that the camera's entry
turns on takes its activation key from the entry unless the scene sets it, so
``hot_pixels: {}`` plants the camera's hot pixels, and an activation key of 0 turns the
mode off.  A mode renders as a no-op when its activation key is 0, or, on
``dead_pixels`` and ``dead_columns``, when its ``count`` is 0 where given (the
stage-activation rule).  Those two modes accept ``count``, a fixed number of events in
place of the Poisson draw, and ``count`` and ``expected_events`` are mutually
exclusive: a map may set one of them.  Each mode's
:attr:`~spindoctor.sim.artifact_modes.params.ArtifactMode.activation_semantics` says
what its events are.

**Parameters.**  Each parameter's type is an annotation from the schema core
(:mod:`spindoctor.schema`), such as ``NonNeg`` or ``Literal['drop', 'keep']``.  Each
mode builds one frozen dataclass from its parameters when it is declared,
:attr:`~spindoctor.sim.artifact_modes.params.ArtifactMode.params_type`, which checks a
mode's map wherever one is written: the scene's ``artifacts`` block holds each mode's
map as an instance of it (see :mod:`spindoctor.sim.scene.truth_artifacts`), and the
instrument catalog checks its shape defaults with it.  Every field of the type is
optional and defaults to None, which stands for a key the map leaves unset, so the type
records which keys a map sets and leaves the registry defaults to
:func:`~spindoctor.sim.instruments.resolvers.resolve_mode_with_catalog`.  Each field
also carries what its key means and what a map that leaves it out gets, which the
generated scene schema reference reads.  How a mode and its parameters are declared is
in :mod:`spindoctor.sim.artifact_modes.params`, and the entries are in
:mod:`spindoctor.sim.artifact_modes.telemetry` and
:mod:`spindoctor.sim.artifact_modes.detector`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from spindoctor.schema import NonNegInt, PositiveInt
from spindoctor.sim.artifact_modes.detector import DETECTOR_MODES
from spindoctor.sim.artifact_modes.params import ArtifactMode
from spindoctor.sim.artifact_modes.telemetry import (
    TELEMETRY_ARTIFACT_MODES,
    TELEMETRY_LOSS_MODES,
)

__all__ = [
    'ARTIFACT_MODES',
    'DETECTOR_MODE_ORDER',
    'MODE_KEYS',
    'STRUCTURED_LOSS_ORDER',
    'TELEMETRY_POST_LOSS_ORDER',
    'TELEMETRY_PRE_LOSS_ORDER',
    'FrameFacts',
    'cutout_window_rect',
    'downlink_gap_size_table',
    'residual_image_offset_px',
    'transient_amplitude_e',
    'truncated_frame_lines',
    'truth_window_origin',
    'unset_render_values',
]

ARTIFACT_MODES: dict[str, ArtifactMode] = {
    mode.name: mode for mode in (*TELEMETRY_LOSS_MODES, *DETECTOR_MODES, *TELEMETRY_ARTIFACT_MODES)
}

# Pickle finds a class by its name in its module, so each registered mode's built class
# is put there, and an instrument entry that holds its instances can be pickled.
globals().update({mode.params_type.__name__: mode.params_type for mode in ARTIFACT_MODES.values()})

# The complete key set the ``artifacts`` block may carry beyond the two switch
# keys.  The validator keys on this exact set.
MODE_KEYS: frozenset[str] = frozenset(ARTIFACT_MODES)

# The fixed order the telemetry stage applies its implemented loss modes in:
# frame-level commanded shapes, then the lossless compressor's cuts (on board, on the
# full frame), then line losses, then block losses and downlink gaps, then garble,
# then per-pixel losses, then the row-0 header last.  ``truth_window`` is not here: it
# is a protective carve-out resolved before the loop and passed to ``missing_blocks``,
# not a signal-mutating loss.
STRUCTURED_LOSS_ORDER: tuple[str, ...] = (
    'cutout_window',
    'edited_frame',
    'truncated_frame',
    'compression_truncated_lines',
    'missing_lines',
    'partial_lines',
    'alternating_lines',
    'missing_blocks',
    'downlink_gaps',
    'line_garble',
    'dead_columns',
    'pixel_spikes',
    'dead_pixels',
    'embedded_header',
)

# Telemetry-stage artifact modes that flank the structured loss loop.  Lossy DCT
# compression runs first, on the transmitted signal before any loss (a lossy
# codec compresses, then packets drop); the geometric-resample archive-processing
# scars run last, on the loss-bearing frame (they emulate the archive processing
# the pipeline consumes, after the raw losses are already present).
TELEMETRY_PRE_LOSS_ORDER: tuple[str, ...] = ('compression_dct',)
TELEMETRY_POST_LOSS_ORDER: tuple[str, ...] = ('reseau_scars', 'resample_texture')

# The detector-stage electronics modes, in the order the detector chain consults
# them.  Placement inside the unit chain is per-mode (documented in the chain);
# this order only fixes which mode's truth record is written first.
DETECTOR_MODE_ORDER: tuple[str, ...] = (
    'shutter_shading',
    'fixed_pattern',
    'residual_image',
    'readout_dark',
    'frame_transfer_smear',
    'hot_pixels',
    'bright_dark_pairs',
    'radiation_transients',
    'bloom',
    'banding',
    'serial_tail',
    'bias_structure',
    'beam_bend',
)


@dataclass(frozen=True)
class FrameFacts:
    """The facts of a frame that decide the renderer's value of an unset mode parameter.

    Parameters:
        size_v: The frame's rows.
        size_u: The frame's columns.
        binning: The readout binning.
        full_well_e: The detector's full well, in electrons.
    """

    size_v: int
    size_u: int
    binning: int
    full_well_e: float


def truncated_frame_lines(cfg: Mapping[str, Any], size_v: int) -> int:
    """The lines that ``truncated_frame`` cuts: its ``lines``, else its ``fraction`` of the
    frame's rows, else 0.

    Parameters:
        cfg: The mode's resolved configuration.
        size_v: The frame's rows.
    """
    lines = cfg.get('lines')
    if lines is not None:
        return int(lines)
    fraction = cfg.get('fraction')
    if fraction is not None:
        return round(float(fraction) * size_v)
    return 0


def truth_window_origin(cfg: Mapping[str, Any], shape: tuple[int, int]) -> tuple[int, int]:
    """The first row and column of ``truth_window``, kept inside the frame: its ``position``,
    else centered.

    Parameters:
        cfg: The mode's resolved configuration.
        shape: The frame's rows and columns.
    """
    position = cfg.get('position')
    if position is not None:
        v0, u0 = int(position[0]), int(position[1])
    else:
        size = int(cfg['size'])
        v0, u0 = (shape[0] - size) // 2, (shape[1] - size) // 2
    return max(0, min(v0, shape[0])), max(0, min(u0, shape[1]))


def cutout_window_rect(cfg: Mapping[str, Any], shape: tuple[int, int]) -> tuple[int, ...]:
    """The rectangle that ``cutout_window`` keeps: its ``rect``, else the central half of
    the frame on each axis.

    The result is ``(row_start, row_stop, col_start, col_stop)``.  Each start is
    inclusive and each stop is exclusive, so a 100-row frame's default rows are
    ``25, 75``, and the window keeps rows 25 through 74.

    Parameters:
        cfg: The mode's resolved configuration.
        shape: The frame's rows and columns.
    """
    rect = cfg.get('rect')
    if rect is not None:
        return tuple(int(x) for x in rect)
    size_v, size_u = shape
    return size_v // 4, 3 * size_v // 4, size_u // 4, 3 * size_u // 4


def residual_image_offset_px(cfg: Mapping[str, Any]) -> list[int]:
    """The rows and columns by which ``residual_image`` shifts its ghost: its
    ``offset_px``, else 5 and 5.

    Parameters:
        cfg: The mode's resolved configuration.
    """
    offset = cfg.get('offset_px') or [5, 5]
    return [int(offset[0]), int(offset[1])]


def transient_amplitude_e(cfg: Mapping[str, Any], full_well_e: float) -> float:
    """The charge of one ``radiation_transients`` hit: its ``amplitude_e``, else the full well.

    Parameters:
        cfg: The mode's resolved configuration.
        full_well_e: The detector's full well, in electrons.
    """
    amplitude = cfg.get('amplitude_e')
    return float(amplitude) if amplitude is not None else full_well_e


def downlink_gap_size_table(cfg: Mapping[str, Any], binning: int) -> Sequence[float]:
    """The percentile table of the lines in one ``downlink_gaps`` group:
    ``summed_size_percentiles`` on a binned frame when set, else ``size_percentiles``.

    Parameters:
        cfg: The mode's resolved configuration.
        binning: The readout binning.
    """
    summed = cfg.get('summed_size_percentiles')
    if binning > 1 and summed is not None:
        return list(summed)
    return list(cfg['size_percentiles'])


# The renderer's value of each mode parameter that it computes when the scene, the
# camera, and the registry leave it unset.  Every other number left unset is 0.
_UNSET_RULES: dict[tuple[str, str], Callable[[Mapping[str, Any], FrameFacts], Any]] = {
    ('truncated_frame', 'lines'): lambda cfg, frame: truncated_frame_lines(cfg, frame.size_v),
    ('truth_window', 'position'): lambda cfg, frame: list(
        truth_window_origin(cfg, (frame.size_v, frame.size_u))
    ),
    ('cutout_window', 'rect'): lambda cfg, frame: list(
        cutout_window_rect(cfg, (frame.size_v, frame.size_u))
    ),
    ('residual_image', 'offset_px'): lambda cfg, _frame: residual_image_offset_px(cfg),
    ('radiation_transients', 'amplitude_e'): lambda cfg, frame: transient_amplitude_e(
        cfg, frame.full_well_e
    ),
    ('downlink_gaps', 'summed_size_percentiles'): lambda cfg, _frame: list(cfg['size_percentiles']),
}


def unset_render_values(
    mode_name: str, cfg: Mapping[str, Any], frame: FrameFacts
) -> dict[str, Any]:
    """The value used by the renderer for each parameter of a mode's resolved configuration.

    A parameter left unset by the scene, the camera, and the registry takes the value that
    the renderer computes for it, such as the line count of ``truncated_frame``'s fraction
    or a centered window, and any other unset number takes 0.  The fixed ``count`` of
    ``dead_pixels`` and ``dead_columns`` stays None while unset, since the activation key
    draws the count.  A binned frame's ``downlink_gaps`` group sizes take
    ``size_percentiles`` while ``summed_size_percentiles`` is unset.

    Parameters:
        mode_name: A registered artifact-mode name.
        cfg: The mode's configuration as resolved with the camera's catalog.
        frame: The frame's facts.

    Returns:
        Every parameter at its value.
    """
    mode = ARTIFACT_MODES[mode_name]
    values = dict(cfg)
    for param in mode.params:
        if values.get(param.name) is not None or param.name == mode.count_alternative:
            continue
        rule = _UNSET_RULES.get((mode_name, param.name))
        if rule is not None:
            values[param.name] = rule(cfg, frame)
        elif param.annotation is NonNegInt or param.annotation is PositiveInt:
            values[param.name] = 0
        else:
            values[param.name] = 0.0
    return values
