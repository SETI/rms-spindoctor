"""Telemetry-stage artifact modes beyond the structured loss modes.

Two families live here: the lossy DCT compression blockiness a codec plants on
the transmitted signal before any packet loss, and the scars a ground pipeline's
geometric correction leaves in an archive product.  The geometric-correction
scars are two parameterized mechanics: reseau-removal patches, smoothed discs at
the marks of a camera's reseau table (the mark count and disc radius set by the mode),
and the resample texture, a smooth subpixel warp with an optional blank border
and interpolated alternate lines.  The values that make either one match a
particular camera's archive product come from that instrument's configuration
entry.  Each mode renders onto a detector-grid DN image in place and returns its
realized geometry for the frame's truth record; each is a no-op when its
per-frame ``probability`` draw does not fire (the stage-activation rule) and
draws from its own seeded generator.

Order within the telemetry stage is physical: compression runs before the
structured loss (a lossy codec compresses, then packets drop), and the
geometric-correction scars run after it (they emulate archive processing applied
after the losses).
"""

from __future__ import annotations

import functools
from typing import Any

import numpy as np
from scipy import ndimage
from scipy.fft import dctn, idctn

from spindoctor.sim.instruments.resolvers import RESEAU_DIR
from spindoctor.sim.render.detector.chain import keep_off_marker
from spindoctor.sim.render.telemetry.loss import TelemetryContext, mode_activated
from spindoctor.support.types import NDArrayFloatType

__all__ = [
    'apply_compression_dct',
    'apply_despike',
    'apply_resample_texture',
    'apply_reseau_scars',
    'reseau_positions',
]

#: The float round-off, in DN, within which a despike margin counts as on a bound of its range.
DESPIKE_TOLERANCE_DN = 1e-6


def apply_compression_dct(
    signal: NDArrayFloatType,
    cfg: dict[str, Any],
    rng: np.random.Generator,
    ctx: TelemetryContext,
) -> dict[str, Any]:
    """Quantize the frame's 8x8 DCT coefficients, planting blockiness and ringing.

    The on-board lossy downlink codec transforms each ``block`` x ``block`` tile to
    the DCT domain, quantizes the coefficients to a step of ``scale_factor``, and
    inverts -- coarser steps give visible block edges and ringing around
    high-contrast features.  Any commanded truth
    window (``protect``) is restored clean afterward, the losslessly-coded
    carve-out.  Frame rows/columns past the last whole block are left unchanged.
    A mode that does not fire is a no-op.

    The codec runs on board, on the DN the spacecraft transmits.  On a
    calibrated frame ``calibration`` maps the I/F image back to those DN, the
    coefficients are quantized there, and the result maps back to I/F, so the
    step is ``scale_factor`` DN on both kinds of frame and the pedestal the
    calibration subtracts takes part in the quantization as it does on board.

    Parameters:
        signal: The image, modified in place: DN, or I/F when the context carries a
            calibration.
        cfg: The resolved mode config (``probability``, ``scale_factor``, ``block``).
        rng: The mode's seeded generator (for the activation draw).
        ctx: The stage's shared context, whose commanded truth-window rectangle is
            left clean, and whose calibration, on a calibrated frame, maps the frame
            to the DN it compresses.

    Returns:
        The realized compression summary for the truth record.
    """
    probability = float(cfg['probability'])
    if not mode_activated(rng, probability):
        return {'active': False}
    scale = float(cfg['scale_factor'])
    block = int(cfg['block'])
    if scale <= 0.0 or block <= 0:
        return {'active': False}
    size_v, size_u = signal.shape
    n_bv, n_bu = size_v // block, size_u // block
    if n_bv == 0 or n_bu == 0:
        return {'active': False}
    saved = None
    if ctx.protect is not None:
        pv0, pv1, pu0, pu1 = ctx.protect
        saved = signal[pv0:pv1, pu0:pu1].copy()
    region = signal[: n_bv * block, : n_bu * block]
    columns = slice(0, n_bu * block)
    dn = region if ctx.calibration is None else ctx.calibration.to_dn(region, columns=columns)
    blocks = dn.reshape(n_bv, block, n_bu, block)
    coeffs = dctn(blocks, axes=(1, 3), norm='ortho')
    quantized = np.round(coeffs / scale) * scale
    restored = idctn(quantized, axes=(1, 3), norm='ortho').reshape(region.shape)
    region[:] = (
        restored if ctx.calibration is None else ctx.calibration.to_if(restored, columns=columns)
    )
    if ctx.protect is not None and saved is not None:
        pv0, pv1, pu0, pu1 = ctx.protect
        signal[pv0:pv1, pu0:pu1] = saved
    return {'active': True, 'scale_factor': scale, 'block': block}


@functools.cache
def reseau_positions(name: str) -> NDArrayFloatType:
    """The reseau mark positions of one camera on its archive product's grid.

    Parameters:
        name: The table's name, the camera's instrument entry (``'vgiss_2_nac'``);
            its file is ``<name>.csv`` in :data:`RESEAU_DIR`.

    Returns:
        A ``(marks, 2)`` array of array-index ``(v, u)`` positions in numbered order.
    """
    table = np.loadtxt(RESEAU_DIR / f'{name}.csv', delimiter=',', skiprows=1, ndmin=2)
    return np.asarray(table[:, 1:3], dtype=np.float64)


def apply_reseau_scars(
    signal: NDArrayFloatType,
    cfg: dict[str, Any],
    rng: np.random.Generator,
    ctx: TelemetryContext,
) -> dict[str, Any]:
    """Smooth small discs at the camera's reseau marks, the reseau-removal scars.

    The archive removes each reseau mark by interpolating over it, leaving an
    anomalously smooth patch at the mark's place.  This blends the frame toward its
    locally-smoothed version inside a ``patch_radius_px`` disc at each mark of the
    camera's table (:func:`reseau_positions`), so a mark that sat on a limb or ring
    edge shows a smooth patch there.  A table longer than ``mark_count`` is thinned
    evenly to that many marks.  The truth record counts the discs that cover at least one
    pixel of the frame.  A mode that does not fire is a no-op.

    Parameters:
        signal: The DN image, modified in place.
        cfg: The resolved mode config (``probability``, ``positions``,
            ``patch_radius_px``, ``mark_count``).
        rng: The mode's seeded generator (for the activation draw).
        ctx: The stage's shared context, which the scars do not read.

    Returns:
        The realized scar geometry for the truth record.
    """
    probability = float(cfg['probability'])
    if not mode_activated(rng, probability):
        return {'active': False, 'marks': 0}
    radius = int(cfg['patch_radius_px'])
    if radius <= 0:
        return {'active': False, 'marks': 0}
    points = reseau_positions(str(cfg['positions']))
    mark_count = int(cfg['mark_count'])
    if len(points) > mark_count:
        keep = np.linspace(0, len(points) - 1, mark_count).round().astype(int)
        points = points[keep]
    size_v, size_u = signal.shape
    smoothed = ndimage.gaussian_filter(signal, sigma=max(1.0, radius / 2.0))
    scarred = 0
    for v, u in points:
        v0, v1 = max(0, int(np.floor(v - radius))), min(size_v, int(np.ceil(v + radius)) + 1)
        u0, u1 = max(0, int(np.floor(u - radius))), min(size_u, int(np.ceil(u + radius)) + 1)
        if v0 >= v1 or u0 >= u1:
            continue
        vv, uu = np.mgrid[v0:v1, u0:u1]
        disc = (vv - v) ** 2 + (uu - u) ** 2 <= radius**2
        if not disc.any():
            continue
        scarred += 1
        window = signal[v0:v1, u0:u1]
        window[disc] = smoothed[v0:v1, u0:u1][disc]
    return {'active': True, 'marks': scarred, 'positions': str(cfg['positions'])}


def apply_despike(
    signal: NDArrayFloatType,
    cfg: dict[str, Any],
    rng: np.random.Generator,
    ctx: TelemetryContext,
) -> dict[str, Any]:
    """Replace pixels sharply brighter than both line neighbors, as the archive's DESPIKE does.

    The archive's DESPIKE step erases a pixel that differs too much from its neighbors by
    the average of the nearest ones.  Measured on RAW against CLEANED products, it acts along
    the line: a pixel above both its neighbors on the line by a margin ``m`` over the larger
    of the two is replaced by the mean of the two with probability
    ``p_max / (1 + exp(-(m - m50_dn) / width_dn))``, and a pixel at or above ``max_margin_dn``
    or not above both neighbors is left alone.  The core of a faint star is such a pixel, so it
    loses light.  Every replacement reads the unreplaced neighbors.  The step acts on the DN
    the spacecraft transmitted, so a calibrated frame is mapped to DN and back.  A mode that
    does not fire is a no-op.

    Parameters:
        signal: The image, modified in place: DN, or I/F when the context carries a
            calibration.
        cfg: The resolved mode config (``probability``, ``p_max``, ``m50_dn``, ``width_dn``,
            ``max_margin_dn``).
        rng: The mode's seeded generator (for the activation draw and the replacements).
        ctx: The stage's shared context, whose calibration, on a calibrated frame, maps the
            frame to the DN the step acts on.

    Returns:
        The realized replacement summary for the truth record.
    """
    probability = float(cfg['probability'])
    if not mode_activated(rng, probability):
        return {'active': False, 'replaced': 0}
    dn = signal if ctx.calibration is None else ctx.calibration.to_dn(signal)
    padded = np.pad(dn, ((0, 0), (1, 1)), mode='edge')
    before, after = padded[:, :-2], padded[:, 2:]
    margin = dn - np.maximum(before, after)
    rise = np.clip((margin - float(cfg['m50_dn'])) / float(cfg['width_dn']), -50.0, 50.0)
    chance = float(cfg['p_max']) / (1.0 + np.exp(-rise))
    # A calibrated frame's DN come back through a float round trip, so a margin is compared
    # to its bounds within DESPIKE_TOLERANCE_DN: raw and calibrated frames cut at the same DN.
    chance[margin <= DESPIKE_TOLERANCE_DN] = 0.0
    chance[margin >= float(cfg['max_margin_dn']) - DESPIKE_TOLERANCE_DN] = 0.0
    hit = rng.random(dn.shape) < chance
    hit &= signal != ctx.marker_dn  # a lost pixel is not a spike
    replacement = 0.5 * (before + after)
    if ctx.calibration is not None:
        replacement = ctx.calibration.to_if(replacement)
    values = replacement[hit]
    if ctx.calibration is not None:
        keep_off_marker(values, ctx.marker_dn)
    signal[hit] = values
    return {'active': True, 'replaced': int(hit.sum())}


def apply_resample_texture(
    signal: NDArrayFloatType,
    cfg: dict[str, Any],
    rng: np.random.Generator,
    ctx: TelemetryContext,
) -> dict[str, Any]:
    """Resample the frame with a subpixel warp, emulating a geometric-correction texture.

    An archive pipeline's geometric resample softens noise and edges and correlates
    the noise spatially.  This applies a smooth seeded subpixel displacement field
    of amplitude ``warp_amp_px`` (bilinear resample), optionally blanks an
    irregular ``blank_border_px`` border, and optionally replaces alternate lines by
    the mean of their neighbors (``missing_line_interp``, the interpolate-across-lines
    banding).  A mode that does not fire is a no-op.

    Parameters:
        signal: The DN image, modified in place.
        cfg: The resolved mode config (``probability``, ``warp_amp_px``,
            ``blank_border_px``, ``missing_line_interp``).
        rng: The mode's seeded generator.
        ctx: The stage's shared context, which the resample does not read.

    Returns:
        The realized resample summary for the truth record.
    """
    probability = float(cfg['probability'])
    if not mode_activated(rng, probability):
        return {'active': False}
    warp_amp = float(cfg['warp_amp_px'])
    border = int(cfg['blank_border_px'])
    interp_lines = bool(cfg['missing_line_interp'])
    size_v, size_u = signal.shape
    if warp_amp > 0.0:
        coarse_v = rng.normal(0.0, 1.0, size=(max(2, size_v // 16), max(2, size_u // 16)))
        coarse_u = rng.normal(0.0, 1.0, size=coarse_v.shape)
        zoom_v = size_v / coarse_v.shape[0]
        zoom_u = size_u / coarse_v.shape[1]
        disp_v = ndimage.zoom(coarse_v, (zoom_v, zoom_u), order=1)[:size_v, :size_u] * warp_amp
        disp_u = ndimage.zoom(coarse_u, (zoom_v, zoom_u), order=1)[:size_v, :size_u] * warp_amp
        vv, uu = np.mgrid[0:size_v, 0:size_u].astype(np.float64)
        signal[:] = ndimage.map_coordinates(
            signal, [vv + disp_v, uu + disp_u], order=1, mode='nearest'
        )
    if interp_lines:
        interp = signal.copy()
        interp[1:-1:2, :] = 0.5 * (signal[0:-2:2, :] + signal[2::2, :])
        signal[:] = interp
    if border > 0:
        signal[:border, :] = 0.0
        signal[-border:, :] = 0.0
        signal[:, :border] = 0.0
        signal[:, -border:] = 0.0
    return {
        'active': True,
        'warp_amp_px': warp_amp,
        'blank_border_px': border,
        'missing_line_interp': interp_lines,
    }
