"""Render the sweep response curves as figures for the performance report.

Reads the per-sweep JSON written by :mod:`sim_sweep_runner` and writes PNG charts
under ``docs/simulator_report/_figures/``: the sub-pixel and wide-range offset
accuracy of every technique, and the camera-roll recovery.  Run as part of
``python -m util.sim_reports.sim_sweep_runner`` (or standalone) -- not part of
pytest.  Requires ``matplotlib``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, NamedTuple

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tests.integration.checkout_guard import require_checkout_package

from spindoctor.sim.scene.io import load_sim_scene

_RESULTS_ROOT = Path(__file__).parents[2] / 'tests' / 'integration' / 'sim_sweeps' / 'results'
_SCENES_ROOT = Path(__file__).parents[2] / 'tests' / 'integration' / 'sim_scenes'
_FIGURES_ROOT = Path(__file__).parent.parent.parent / 'docs' / 'simulator_report' / '_figures'

# Technique -> (fine sweep, wide sweep, marker, label) for the offset figures.
_OFFSET_TECHNIQUES = [
    ('disc', 'disc_offset_fine', 'disc_offset_wide', 'o', 'BodyDiscCorrelateNav'),
    ('blob', 'blob_offset_fine', 'blob_offset_wide', 's', 'BodyBlobNav'),
    ('limb', 'limb_offset_fine', 'limb_offset_wide', '^', 'BodyLimbNav'),
    ('ring', 'ring_offset_fine', 'ring_offset_wide', 'D', 'RingEdgeNav'),
    ('star', 'star_offset_fine', 'star_offset_wide', 'v', 'StarFieldFromCatalogNav'),
    ('titan', 'titan_offset_fine', 'titan_offset_wide', 'P', 'TitanHazeNav'),
]


def _load(name: str) -> list[dict[str, Any]]:
    """Return the rows of one sweep result, or an empty list if absent."""
    path = _RESULTS_ROOT / f'{name}.json'
    if not path.is_file():
        return []
    return list(json.loads(path.read_text())['rows'])


def _all_ran(names: list[str]) -> bool:
    """Whether every named sweep has a result, so a figure drawing them is whole."""
    return all((_RESULTS_ROOT / f'{name}.json').is_file() for name in names)


def _base_mesh_seed(name: str) -> int:
    """Return the first body's ``mesh_seed`` in a sweep result's base scene."""
    base = json.loads((_RESULTS_ROOT / f'{name}.json').read_text())['base_scene']
    scene = load_sim_scene(_SCENES_ROOT / base)
    return int(scene['bodies'][0]['mesh_seed'])


def _xy(
    rows: list[dict[str, Any]], key: str, *, skip_failed: bool = False
) -> tuple[list[float], list[float]]:
    """Return (value, key) pairs for rows where ``key`` is populated.

    Parameters:
        rows: The rows of one sweep result.
        key: The row field to plot against the swept value.
        skip_failed: Leave out rows whose navigation status is ``failed``.

    Returns:
        The swept values and the matching ``key`` values.
    """
    kept = [
        r
        for r in rows
        if r.get(key) is not None and not (skip_failed and r.get('status') == 'failed')
    ]
    return [r['value'] for r in kept], [r[key] for r in kept]


def _offset_figure(which: str, title: str, out_name: str) -> None:
    """Plot offset error vs planted offset for every technique's ``which`` sweep."""
    names = [fine if which == 'fine' else wide for _key, fine, wide, _m, _l in _OFFSET_TECHNIQUES]
    if not _all_ran(names):
        return
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    for name, (_key, _fine, _wide, marker, label) in zip(names, _OFFSET_TECHNIQUES, strict=True):
        xs, ys = _xy(_load(name), 'offset_error_px', skip_failed=True)
        if xs:
            ax.plot(xs, ys, marker=marker, ms=4, lw=1.2, label=label)
    ax.set_yscale('log')
    ax.set_xlabel('planted offset (px)')
    ax.set_ylabel('recovered-offset error (px, log scale)')
    ax.set_title(title)
    ax.grid(True, which='both', ls=':', alpha=0.5)
    ax.legend(fontsize=8, loc='best')
    fig.tight_layout()
    fig.savefig(_FIGURES_ROOT / out_name, dpi=110)
    plt.close(fig)


def _star_regime_figure() -> None:
    """Overlay the dim- and bright-star field sweeps to show the cost of saturation.

    The two sweeps share geometry and planted offset; only the stars' brightness
    differs.  Two to four of the dim field's stars reach the 4,095 DN converter limit,
    depending on the planted offset, and every bright-field star clips there.
    The star techniques locate a saturated core
    by a fit that leaves out its clipped pixels, so both fields recover the offset to
    about a thousandth of a pixel.
    """
    if not _all_ran(['star_offset_fine', 'star_offset_fine_bright']):
        return
    dim = _load('star_offset_fine')
    bright = _load('star_offset_fine_bright')
    fig, ax = plt.subplots(figsize=(8.0, 5.0))
    for rows, marker, label in [
        (dim, 'v', 'dim field (vmag 6.14-7.14, two to four stars clip at 4,095 DN)'),
        (bright, 'o', 'bright field (vmag 3.14-3.94, every star saturated)'),
    ]:
        xs, ys = _xy(rows, 'offset_error_px')
        if xs:
            ax.plot(xs, ys, marker=marker, ms=4, lw=1.2, label=label)
    ax.set_yscale('log')
    ax.set_xlabel('planted offset (px)')
    ax.set_ylabel('recovered-offset error (px, log scale)')
    ax.set_title('Star-field sub-pixel accuracy: dim vs saturated bright field')
    ticks = [0.0002, 0.0005, 0.001, 0.002, 0.005, 0.01]
    ax.set_yticks(ticks, labels=[f'{t:g}' for t in ticks])
    ax.grid(True, which='both', ls=':', alpha=0.5)
    ax.legend(fontsize=8, loc='upper left')
    fig.tight_layout()
    fig.savefig(_FIGURES_ROOT / 'star_regime_accuracy.png', dpi=110)
    plt.close(fig)


def _rotation_figure() -> None:
    """Plot recovered-roll error vs planted roll for the star-field sweep."""
    rows = _load('star_rotation')
    xs, ys = _xy(rows, 'rotation_error_deg')
    if not xs:
        return
    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    ax.plot(xs, ys, marker='o', ms=5, lw=1.2, color='tab:purple')
    ax.set_xlabel('planted camera roll (deg)')
    ax.set_ylabel('recovered-roll error (deg)')
    ax.set_title('Star-field camera-roll recovery')
    ax.grid(True, ls=':', alpha=0.5)
    fig.tight_layout()
    fig.savefig(_FIGURES_ROOT / 'rotation_accuracy.png', dpi=110)
    plt.close(fig)


def _mesh_irregularity_figure() -> None:
    """Plot the shape-mismatch centroid bias and confidence vs mesh relief.

    The navigator predicts the smooth (zero-relief) limit of the rendered mesh,
    so each step widens a pure shape mismatch, the regime the
    ``phase_irregularity_factor`` term is meant to capture.  The sweep walks one
    mesh realization (the base scene's ``mesh_seed``), so the curves are that
    shape's recovered-offset error and fused confidence; the title names the
    seed.
    """
    rows = _load('irregularity_shape_mismatch')
    xs, errs = _xy(rows, 'offset_error_px')
    if not xs:
        return
    conf_x = [r['value'] for r in rows if r.get('confidence') is not None]
    conf_y = [r['confidence'] for r in rows if r.get('confidence') is not None]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(xs, errs, marker='o', ms=5, lw=1.3, color='tab:red', label='offset error')
    ax.set_xlabel('rendered mesh lumpiness L (non-ellipsoidal RMS = L / 8 of the radius)')
    ax.set_ylabel('recovered-offset error (px)', color='tab:red')
    ax.tick_params(axis='y', labelcolor='tab:red')
    ax.grid(True, ls=':', alpha=0.5)
    if conf_x:
        ax2 = ax.twinx()
        ax2.plot(conf_x, conf_y, marker='s', ms=5, lw=1.3, color='tab:blue', label='confidence')
        ax2.set_ylabel('fused confidence', color='tab:blue')
        ax2.tick_params(axis='y', labelcolor='tab:blue')
    seed = _base_mesh_seed('irregularity_shape_mismatch')
    ax.set_title(f'Shape mismatch (one realization, mesh_seed {seed}): bias and confidence')
    fig.tight_layout()
    fig.savefig(_FIGURES_ROOT / 'mesh_irregularity.png', dpi=110)
    plt.close(fig)


def _mesh_pose_figure() -> None:
    """Plot mesh-limb degradation as the predicted pose leaves the true pose.

    The rendered mesh pose is fixed; the navigator's predicted pose is walked
    away from it.  The pinned limb's recovered-offset error grows with the
    disagreement and then the technique self-flags spurious (no point plotted),
    the navigator declining to trust a confidently-wrong limb.
    """
    rows = _load('pose_disagreement')
    if not rows:
        return
    true_pose = rows[0]['value']
    failed = [r['value'] - true_pose for r in rows if r.get('offset_error_px') is None]
    if len(failed) == len(rows):
        return
    # A failed step is a NaN, which breaks the line there: no segment is drawn
    # through a pose at which the limb returned no fix.
    xs = [r['value'] - true_pose for r in rows]
    ys = [float('nan') if r.get('offset_error_px') is None else r['offset_error_px'] for r in rows]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(xs, ys, marker='^', ms=6, lw=1.3, color='tab:green', label='limb solved')
    for x in failed:
        ax.axvline(x, color='tab:gray', ls='--', alpha=0.6)
    if failed:
        ax.axvline(failed[0], color='tab:gray', ls='--', alpha=0.6, label='limb spurious (no fix)')
    ax.set_xlabel('predicted-pose disagreement (deg from true pose)')
    ax.set_ylabel('limb recovered-offset error (px)')
    ax.set_title('Mesh-limb degradation under pose disagreement')
    ax.grid(True, ls=':', alpha=0.5)
    ax.legend(fontsize=8, loc='best')
    fig.tight_layout()
    fig.savefig(_FIGURES_ROOT / 'mesh_pose_disagreement.png', dpi=110)
    plt.close(fig)


# The smallest error the mismatch panels draw.  A log axis cannot show an exact
# recovery (0 px, or a float residual near 1e-16 px), so a smaller error is drawn
# here, below every measured nonzero floor.
_MISMATCH_ERROR_DISPLAY_FLOOR_PX = 1e-4


class _MismatchAxis(NamedTuple):
    """One Section 8 model-mismatch axis of the mismatch figure.

    Parameters:
        name: The sweep's name.
        xlabel: The x-axis label.
        title: The panel title.
        has_floor: Whether the sweep's first value is a self-consistency floor, the
            rendered image equal to the navigator's own model.
    """

    name: str
    xlabel: str
    title: str
    has_floor: bool


# The Section 8 model-mismatch axes.  Each walks one render-vs-navigate mismatch into
# the mismatched regime; the recovery-error-vs-mismatch curve is the product.  All but
# one start from a self-consistency floor, whose point is drawn distinctly and labeled.
# The haze brightness axis has none: its first step, a haze that adds no light over a
# black body, leaves a blank frame, and an offset recovered there is a lock on noise.
_MISMATCH_AXES = [
    _MismatchAxis('psf_limb_mismatch', 'rendered PSF sigma (px)', 'PSF core mismatch (limb)', True),
    _MismatchAxis(
        'psf_limb_wings', 'rendered PSF wing energy fraction', 'PSF wing mismatch (limb)', True
    ),
    _MismatchAxis(
        'photometric_minnaert_mismatch',
        'Minnaert k (1.0 = Lambert)',
        'Photometric mismatch (disc)',
        True,
    ),
    _MismatchAxis(
        'spk_parallax_error', 'planted parallax shift (px)', 'Spacecraft ephemeris', True
    ),
    _MismatchAxis(
        'differential_smear', 'star trail length (px)', 'Differential smear (stars)', True
    ),
    _MismatchAxis(
        'jitter_limb_mismatch', 'pointing jitter sigma along v (px)', 'Pointing jitter (limb)', True
    ),
    _MismatchAxis(
        'jitter_star_steps', 'second pointing position offset (px)', 'Pointing steps (stars)', True
    ),
    _MismatchAxis(
        'ring_orbit_error', 'planted ring radial error (km)', 'Ring ephemeris (edge)', True
    ),
    _MismatchAxis('atmosphere_haze', 'haze reference optical depth', 'Atmosphere (limb)', True),
    _MismatchAxis('atmosphere_haze_albedo', 'haze albedo', 'Haze brightness (limb)', False),
]


def _floor_point(axis: _MismatchAxis, rows: list[dict[str, Any]]) -> tuple[float, float] | None:
    """The point to mark as an axis's self-consistency floor, if it has one.

    Parameters:
        axis: The mismatch axis.
        rows: The sweep's result rows, in sweep order.

    Returns:
        The first step's value and its recovered-offset error, drawn no lower than
        ``_MISMATCH_ERROR_DISPLAY_FLOOR_PX``, or None when the axis has no floor or its
        first step recovered no offset.
    """
    if not axis.has_floor or not rows or rows[0].get('offset_error_px') is None:
        return None
    return rows[0]['value'], max(rows[0]['offset_error_px'], _MISMATCH_ERROR_DISPLAY_FLOOR_PX)


def _mismatch_axes_figure() -> None:
    """Grid the Section 8 recovery-error-vs-mismatch curves, floor point labeled.

    One panel per mismatch axis: recovered-offset error versus the swept
    mismatch parameter.  On an axis with a floor, the zero-mismatch point (equality
    with the navigator's configuration) is drawn as the self-consistency floor -- a
    bound on reproducibility, not accuracy -- and a failed step (the navigability cliff)
    is annotated on the axis rather than plotted.  An error below
    ``_MISMATCH_ERROR_DISPLAY_FLOOR_PX`` is drawn at that floor.  The grid is sized
    to the axis count; any unused trailing panel is hidden.
    """
    if not _all_ran([axis.name for axis in _MISMATCH_AXES]):
        return
    n_cols = 3
    n_rows = -(-len(_MISMATCH_AXES) // n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(13.5, 4.0 * n_rows))
    flat_axes = list(axes.ravel())
    for ax in flat_axes[len(_MISMATCH_AXES) :]:
        ax.set_axis_off()
    for ax, axis in zip(flat_axes, _MISMATCH_AXES, strict=False):
        rows = _load(axis.name)
        solved = [
            (r['value'], max(r['offset_error_px'], _MISMATCH_ERROR_DISPLAY_FLOOR_PX))
            for r in rows
            if r.get('offset_error_px') is not None
        ]
        failed = [r['value'] for r in rows if r.get('offset_error_px') is None]
        if solved:
            xs, ys = zip(*solved, strict=True)
            ax.plot(xs, ys, marker='o', ms=4, lw=1.2, color='tab:blue', label='recovery error')
        floor = _floor_point(axis, rows)
        if floor is not None:
            ax.plot(
                [floor[0]],
                [floor[1]],
                marker='*',
                ms=13,
                color='tab:green',
                lw=0,
                label='self-consistency floor (not accuracy)',
            )
        for x in failed:
            ax.axvline(x, color='tab:gray', ls='--', alpha=0.6)
        if failed:
            ax.axvline(failed[0], color='tab:gray', ls='--', alpha=0.6, label='fit failed (cliff)')
        ax.set_yscale('log')
        ax.set_xlabel(axis.xlabel)
        ax.set_ylabel('recovered-offset error (px)')
        ax.set_title(axis.title, fontsize=10)
        ax.grid(True, which='both', ls=':', alpha=0.5)
        ax.legend(fontsize=7, loc='best')
    fig.suptitle(
        'Recovery error vs model mismatch (Section 8 axes); zero-mismatch = self-consistency floor',
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(_FIGURES_ROOT / 'mismatch_axes.png', dpi=110)
    plt.close(fig)


_RING_TECHNIQUES = ('RingEdgeNav', 'RingAnnulusNav')


def _ring_opening_angle_figure() -> None:
    """Plot each ring technique's error and confidence against the opening angle.

    Top panel: each ring technique's offset error per noise draw on a log axis, with a
    draw whose fused status failed drawn as an open marker (the fused answer is lost
    there).  A draw on which the technique gave no offset is left off the error panel.
    Bottom panel: each technique's confidence.  A technique that never ran in the sweep is
    left out.
    """
    if not _all_ran(['ring_opening_angle']):
        return
    rows = _load('ring_opening_angle')
    fig, (ax_err, ax_conf) = plt.subplots(2, 1, figsize=(7.5, 7.0), sharex=True)
    for technique, color in zip(_RING_TECHNIQUES, ('tab:blue', 'tab:orange'), strict=True):
        for ok, marker_fill, suffix in (
            (True, color, 'fused status success'),
            (False, 'none', 'fused status failed'),
        ):
            picked = [
                (r['value'], r['per_technique'][technique])
                for r in rows
                if (r['status'] == 'success') == ok and technique in r.get('per_technique', {})
            ]
            if not picked:
                continue
            with_error = [(v, t) for v, t in picked if t['offset_error_px'] is not None]
            errs = [
                max(t['offset_error_px'], _MISMATCH_ERROR_DISPLAY_FLOOR_PX) for _, t in with_error
            ]
            label = f'{technique}, {suffix}'
            for ax, xs, ys in (
                (ax_err, [v for v, _ in with_error], errs),
                (ax_conf, [v for v, _ in picked], [t['confidence'] for _, t in picked]),
            ):
                ax.scatter(xs, ys, s=22, facecolors=marker_fill, edgecolors=color, label=label)
    for ax in (ax_err, ax_conf):
        ax.grid(True, which='both', ls=':', alpha=0.5)
    ax_err.set_yscale('log')
    ax_err.set_ylabel('offset error (px)')
    ax_err.set_title('Ring technique answers against the observer opening angle')
    if ax_err.get_legend_handles_labels()[0]:
        ax_err.legend(fontsize=8, loc='best')
    ax_conf.set_ylabel('technique confidence')
    ax_conf.set_xlabel('observer opening angle above the ring plane (degrees)')
    fig.tight_layout()
    fig.savefig(_FIGURES_ROOT / 'ring_opening_angle.png', dpi=110)
    plt.close(fig)


def generate_plots() -> list[Path]:
    """Render the report figures from the sweep results; return every figure's path.

    A figure is drawn only when each sweep it plots has a result, so a partial
    run (``sim_sweep_runner --only NAME``) leaves the figures of the sweeps it
    skipped as they are, not redrawn with empty panels.
    """
    _FIGURES_ROOT.mkdir(parents=True, exist_ok=True)
    _offset_figure(
        'fine',
        'Sub-pixel offset accuracy by technique (dense fractional sweep)',
        'offset_accuracy_fine.png',
    )
    _offset_figure(
        'wide',
        'Wide-range offset accuracy by technique (to the navigable ceiling)',
        'offset_accuracy_wide.png',
    )
    _star_regime_figure()
    _rotation_figure()
    _mesh_irregularity_figure()
    _mesh_pose_figure()
    _mismatch_axes_figure()
    _ring_opening_angle_figure()
    return sorted(_FIGURES_ROOT.glob('*.png'))


if __name__ == '__main__':
    require_checkout_package(__file__)
    for path in generate_plots():
        print(f'wrote {path}')
