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
