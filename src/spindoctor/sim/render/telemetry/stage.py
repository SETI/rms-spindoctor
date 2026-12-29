"""Image-side telemetry stage: what transmission loses or mangles.

The telemetry stage runs at the detector grid (after the box downsample), so
its loss geometry is not coupled to the oversampling factor: a missing line is
one detector line, and a missing block aligns to the detector-row compression
grid.  It applies the modes held in its settings in one loop, in the registry's
slot order (:data:`~spindoctor.sim.artifact_modes.TELEMETRY_MODE_ORDER`), calling each
mode's applier from :data:`TELEMETRY_APPLIERS`.  The slots follow the physical order
of transmission:

1. The commanded truth window (``truth_window``): a clean region that compression and
   the block and line losses leave untouched, resolved before every mode that reads it.
2. Lossy DCT compression (``compression_dct``): the codec blockiness a lossy
   downlink plants on the transmitted signal before any packet loss, honoring
   the commanded ``truth_window`` carve-out.  A calibrated frame is compressed in
   the DN the spacecraft transmitted, then mapped back to I/F.
3. Structured data loss: commanded frame shapes, then the lossless compressor's cuts,
   then line losses, then block losses and downlink gaps, then garble, then per-pixel
   losses, then the row-0 header.
4. Archive-processing scars, applied after the losses.  A ground
   pipeline leaves them in its product when it removes reseau marks and resamples
   the frame onto a corrected geometry: ``reseau_scars`` (reseau-removal smudges
   at the camera's reseau marks), then ``despike`` (pixels sharply brighter than both line
   neighbors replaced by their mean).  A frame drawn on the camera's raw grid
   (:mod:`spindoctor.sim.render.raw_grid`) is still on that grid when it reaches this
   stage.  Its ``reseau_scars`` and ``despike`` act first, on the raw grid, where the
   archive applies them.  The frame is then resampled to the product grid, which leaves
   the border not covered by the raw frame at the missing-data marker.  The other modes
   act on the product grid, and line garble and pixel spikes write only to covered pixels.

On a calibrated frame no valid pixel holds the marker.  Compression, the reseau scars, and
despike each recompute valid pixels, and each moves a valid pixel put exactly on the marker
to the next float above it, as the detector's calibration inverse does.  The reseau smoothing
can land on the marker by underflow when the sky lies at the smallest float above it.

After the loop come the missing-data markers: the generic per-pixel
``detector.missing_data_rate`` dropout knob (a worst-case stress knob, not an
instrument artifact), which writes the instrument's marker.

Each mode is honored only where the instrument entry offers it, and its parameters
resolve scene value over the instrument entry's shape default over the registry
default.  Every structured loss mode is opt-in through the ``artifacts`` block, disabled
when its activation key (``expected_events`` or ``probability``), or its fixed
``count`` where given, is 0, and individually seeded via
``derive_effect_seed(random_seed, 'telemetry/<mode>')`` so toggling one never
perturbs another.  Each applied mode records its realized geometry into
``frame.truth['artifacts'][mode]`` for later planted-vs-measured comparison.
Adversarial placement (``artifacts.adversarial``) biases each stochastic mode
onto the navigation features; it is uniform otherwise.
"""

from typing import Any

import numpy as np

from spindoctor.sim.artifact_modes import truth_window_origin
from spindoctor.sim.instruments.navigator_link import navigator_marker
from spindoctor.sim.render.detector.params import calibration_map
from spindoctor.sim.render.feature_loci import FeatureLoci, extract_feature_loci
from spindoctor.sim.render.raw_grid import resample_to_geomed
from spindoctor.sim.render.stages import SimFrame
from spindoctor.sim.render.telemetry.artifacts import (
    apply_compression_dct,
    apply_despike,
    apply_reseau_scars,
)
from spindoctor.sim.render.telemetry.loss import (
    TelemetryApplier,
    TelemetryContext,
    apply_alternating_lines,
    apply_compression_truncated_lines,
    apply_cutout_window,
    apply_dead_columns,
    apply_dead_pixels,
    apply_downlink_gaps,
    apply_edited_frame,
    apply_embedded_header,
    apply_line_garble,
    apply_missing_blocks,
    apply_missing_lines,
    apply_partial_lines,
    apply_pixel_spikes,
    apply_truncated_frame,
)
from spindoctor.sim.scene.declare import declared_value
from spindoctor.sim.seeds import derive_effect_seed
from spindoctor.support.types import NDArrayFloatType

__all__ = ['RAW_GRID_MODES', 'TELEMETRY_APPLIERS', 'apply_telemetry']

#: The modes that act on a frame while it is on its camera's raw grid, ahead of the resample.
RAW_GRID_MODES: frozenset[str] = frozenset({'reseau_scars', 'despike'})

_EMPTY_LOCI = FeatureLoci(
    rows=np.empty(0, dtype=np.int64),
    pixel_v=np.empty(0, dtype=np.int64),
    pixel_u=np.empty(0, dtype=np.int64),
)


def apply_telemetry(frame: SimFrame) -> None:
    """Telemetry stage: apply structured data loss and missing-data markers.

    Runs after the detector stage, so loss overwrites readout values the way a
    downlink dropout erases transmitted pixels.

    Parameters:
        frame: The frame whose signal plane is modified in place; its
            ``truth['artifacts']`` map receives each applied mode's realized
            geometry.  Must be on the detector grid (a grid factor of 1).
            Each mode's resolved configuration and the resolved detector's ADC ceiling,
            missing-data rate, and calibration are the frame's settings
            (:class:`~spindoctor.sim.render.settings.RenderSettings`).
    """
    if frame.grid.factor != 1:
        raise AssertionError(
            'telemetry runs at the detector grid; downsample must precede it '
            f'(grid factor {frame.grid.factor})'
        )
    scene = frame.scene
    dp = frame.settings.detector
    modes = frame.settings.telemetry_modes
    marker_dn = navigator_marker(scene)
    random_seed = scene.random_seed
    adversarial = scene.artifacts is not None and bool(
        declared_value(scene.artifacts, 'adversarial')
    )
    loci = (
        extract_feature_loci(frame.truth, frame.grid.detector_shape) if adversarial else _EMPTY_LOCI
    )

    # The loss appliers bound the wrong values they write (garble fills, pixel spikes)
    # by the ADC ceiling, so an 8-bit camera never carries an impossible DN.  A
    # calibrated frame holds I/F; the modes that act on the transmitted DN map it back
    # first (None on a raw-DN frame).
    def make_context(**extra: Any) -> TelemetryContext:
        return TelemetryContext(
            marker_dn=marker_dn,
            dn_ceiling=dp.saturation_dn,
            calibration=calibration_map(dp, size_u=frame.signal.shape[1]),
            loci=loci,
            adversarial=adversarial,
            binning=dp.binning,
            **extra,
        )

    records: dict[str, Any] = {}

    def apply_modes(names: list[str], ctx: TelemetryContext) -> None:
        for mode_name in names:
            mode_rng = np.random.default_rng(
                derive_effect_seed(random_seed, f'telemetry/{mode_name}')
            )
            records[mode_name] = TELEMETRY_APPLIERS[mode_name](
                frame.signal, modes[mode_name], mode_rng, ctx
            )

    # The settings hold the active modes in slot order, so the truth window is resolved
    # first, compression acts before any loss, and the archive scars act on the
    # loss-bearing frame.  A frame on its camera's raw grid takes the two raw-grid steps
    # of the archive first, then the resample to the product grid, then the other modes.
    names = list(modes)
    rmap = frame.raw_grid
    covered = None
    if rmap is not None:
        raw_names = [name for name in names if name in RAW_GRID_MODES]
        names = [name for name in names if name not in RAW_GRID_MODES]
        apply_modes(raw_names, make_context(raw_grid=True))
        frame.signal = resample_to_geomed(frame.signal, rmap, fill=marker_dn)
        frame.raw_grid = None
        covered = rmap.covered
    apply_modes(names, make_context(covered=covered))

    # The generic missing-data markers.
    _apply_missing_data_markers(frame, dp.missing_data_rate, marker_dn, random_seed)

    if records:
        frame.truth.setdefault('artifacts', {}).update(records)


def _apply_truth_window(
    signal: NDArrayFloatType,
    cfg: dict[str, Any],
    rng: np.random.Generator,
    ctx: TelemetryContext,
) -> dict[str, Any]:
    """Resolve the commanded truth-window carve-out (a protected clean region).

    The truth window is a losslessly-clean square that compression and the block and
    line losses leave untouched.  It is a commanded region: activation is by its
    ``probability``, and its size resolves through the instrument's shape defaults
    like every other mode's.  An active window sets the context's protected rectangle,
    and the frame itself is left unchanged.

    Parameters:
        signal: The frame, whose rows and columns bound the window.
        cfg: The mode's resolved configuration.
        rng: The mode's seeded generator, for the activation draw.
        ctx: The stage's shared context, which receives the protected rectangle.

    Returns:
        Whether the window is active, and its ``(v0, v1, u0, u1)`` rectangle if so.
    """
    probability = float(cfg['probability'])
    if probability <= 0.0 or not bool(rng.random() < probability):
        return {'active': False}
    size_v, size_u = signal.shape
    size = int(cfg['size'])
    v0, u0 = truth_window_origin(cfg, signal.shape)
    v0 = max(0, min(v0, size_v))
    u0 = max(0, min(u0, size_u))
    v1 = min(size_v, v0 + size)
    u1 = min(size_u, u0 + size)
    ctx.protect = (v0, v1, u0, u1)
    return {'active': True, 'rect': [v0, v1, u0, u1]}


def _apply_missing_data_markers(
    frame: SimFrame,
    missing_data_rate: float,
    marker_dn: float,
    random_seed: int,
) -> None:
    """Overwrite randomly lost pixels with the missing-data marker.

    The generic per-pixel ``detector.missing_data_rate`` dropout is the worst-case
    stress knob: each pixel is lost independently with that probability and
    takes the marker the navigator applies to the frame (0 on every shipped
    instrument), as the structured loss modes do.  The losses draw from the
    stream ``telemetry``.
    """
    if missing_data_rate <= 0.0:
        return
    # The stream carries the stage's own name and must never be renamed: it seeds the
    # lost pixels of every scene that sets a rate.
    rng = np.random.default_rng(derive_effect_seed(random_seed, 'telemetry'))
    missing_mask = rng.random(size=frame.signal.shape) < missing_data_rate
    frame.signal[missing_mask] = marker_dn


# Each telemetry mode's applier, keyed by registry name.  The stage calls the applier of
# every mode held in its settings, in the registry's slot order.
TELEMETRY_APPLIERS: dict[str, TelemetryApplier] = {
    'truth_window': _apply_truth_window,
    'compression_dct': apply_compression_dct,
    'cutout_window': apply_cutout_window,
    'edited_frame': apply_edited_frame,
    'truncated_frame': apply_truncated_frame,
    'compression_truncated_lines': apply_compression_truncated_lines,
    'missing_lines': apply_missing_lines,
    'partial_lines': apply_partial_lines,
    'alternating_lines': apply_alternating_lines,
    'missing_blocks': apply_missing_blocks,
    'downlink_gaps': apply_downlink_gaps,
    'line_garble': apply_line_garble,
    'dead_columns': apply_dead_columns,
    'pixel_spikes': apply_pixel_spikes,
    'dead_pixels': apply_dead_pixels,
    'embedded_header': apply_embedded_header,
    'reseau_scars': apply_reseau_scars,
    'despike': apply_despike,
}
