"""Plot the giant planets' Minnaert coefficient against phase and against wavelength.

The figure shows the Minnaert coefficient ``K`` of simulated scenes of each giant planet.
The coefficient comes from the measured curves of the albedo table, chosen and weighted as
the renderer chooses them (:func:`~spindoctor.sim.shared.albedo.bracketing_minnaert_curves`)
for a scene known by its wavelength alone.  A scene through a filter listed by a curve, on
a camera listed by the curve, takes that curve alone.  The figure has one column for each
planet and two rows:

- top: ``K`` against phase, from 0 to 170 degrees, for continuum scenes at 380 to 680 nm,
  and for a methane-band scene at each methane-band curve's wavelength (dashed).  Each
  continuum curve alone is drawn as a pale band over its measured phase range;
- bottom: ``K`` against wavelength, from 370 to 700 nm, at six phases.  Each continuum
  curve alone is a dot at its wavelength, filled when the phase lies inside its measured
  range and open outside it, and a gray line marks each curve's wavelength.

The figure is committed to ``docs/simulator_report/_figures/`` with the other realism
figures, and the developer guide shows it.  Regenerate it after a change to the curves or
to the rule by which a scene takes them::

    python -m util.sim_realism.plot_planet_curves
"""

from __future__ import annotations

import argparse
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib
import numpy as np

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.colors import Normalize

from spindoctor.config.config import DEFAULT_CONFIG
from spindoctor.sim.instruments.passbands import minnaert_curve_wavelength_nm
from spindoctor.sim.shared.albedo import (
    MethaneBandWarning,
    MinnaertPhaseWarning,
    body_phase_profile,
    bracketing_minnaert_curves,
    minnaert_curve_albedo,
)

if TYPE_CHECKING:
    from spindoctor.config.sections_models import AlbedoMinnaertCurve

__all__ = ['BODIES', 'DEFAULT_OUT', 'main', 'scene_k', 'write_figure']

BODIES = ('JUPITER', 'SATURN', 'URANUS', 'NEPTUNE')
"""The planets drawn, one column each, in this order."""

DEFAULT_OUT = (
    Path(__file__).resolve().parents[2]
    / 'docs'
    / 'simulator_report'
    / '_figures'
    / 'giant_planet_minnaert_k.png'
)
"""The figure's path among the realism figures, where the developer guide reads it."""

_SCENE_WAVELENGTHS_NM = (380, 400, 420, 440, 460, 480, 500, 530, 560, 590, 620, 650, 680)
_PHASES_DEG = np.arange(0.0, 170.1, 1.0)
_FIXED_PHASES_DEG = (5, 30, 60, 90, 120, 140)
_WAVELENGTH_GRID_NM = np.arange(370.0, 700.1, 1.0)
_COLOR_RANGE_NM = (370.0, 690.0)


def scene_k(
    curves: Sequence[AlbedoMinnaertCurve],
    wavelength_nm: float,
    phase_deg: float,
    *,
    methane_band: bool,
    name: str,
) -> float:
    """The coefficient taken by a scene of a planet at a wavelength and a phase.

    Parameters:
        curves: The planet's measured curves, from its row of the albedo table.
        wavelength_nm: The effective wavelength of the scene's camera and filter, in nm.
        phase_deg: The scene's phase angle, in degrees.
        methane_band: Whether the scene's filter passes a methane absorption band.
        name: The planet's name.

    Returns:
        The weighted coefficient of the curves that bracket the wavelength, read at the
        phase (:func:`~spindoctor.sim.shared.albedo.minnaert_curve_albedo`).
    """
    taken = bracketing_minnaert_curves(
        curves,
        wavelength_nm,
        methane_band=methane_band,
        curve_wavelength_nm=minnaert_curve_wavelength_nm,
        instrument=None,
        filter_name=None,
    )
    profile = body_phase_profile(curves, taken[0][0])
    return minnaert_curve_albedo(taken, float(np.radians(phase_deg)), profile=profile, name=name)


def _curve_k(
    curve: AlbedoMinnaertCurve, curves: Sequence[AlbedoMinnaertCurve], phase_deg: float, name: str
) -> float:
    """The coefficient given by one curve alone at a phase."""
    profile = body_phase_profile(curves, curve)
    return minnaert_curve_albedo(
        ((curve, 1.0),), float(np.radians(phase_deg)), profile=profile, name=name
    )


def _draw_phase_panel(axes: Axes, body: str, curves: Sequence[AlbedoMinnaertCurve]) -> None:
    """Draw ``K`` against phase for one planet."""
    colors = plt.get_cmap('turbo')
    norm = Normalize(*_COLOR_RANGE_NM)
    for wavelength in _SCENE_WAVELENGTHS_NM:
        values = [
            scene_k(curves, wavelength, phase, methane_band=False, name=body)
            for phase in _PHASES_DEG
        ]
        axes.plot(
            _PHASES_DEG, values, color=colors(norm(wavelength)), lw=1.6, label=f'{wavelength} nm'
        )
    for curve in curves:
        wavelength_nm = minnaert_curve_wavelength_nm(curve)
        if curve.methane_band:
            values = [
                scene_k(curves, wavelength_nm, phase, methane_band=True, name=body)
                for phase in _PHASES_DEG
            ]
            axes.plot(
                _PHASES_DEG, values, 'k--', lw=1.4, label=f'methane band {wavelength_nm:.0f} nm'
            )
            continue
        low, high = curve.measured_phase_min_deg, curve.measured_phase_max_deg
        inside = [float(phase) for phase in _PHASES_DEG if low <= phase <= high]
        axes.plot(
            inside,
            [_curve_k(curve, curves, phase, body) for phase in inside],
            color=colors(norm(wavelength_nm)),
            lw=5,
            alpha=0.25,
            solid_capstyle='butt',
        )
    axes.set_title(f'{body.title()}: K against phase')
    axes.set_xlabel('phase (deg)')
    axes.set_ylabel('Minnaert K')
    axes.grid(alpha=0.3)
    axes.legend(fontsize=7, ncol=2, loc='upper left')


def _draw_wavelength_panel(axes: Axes, body: str, curves: Sequence[AlbedoMinnaertCurve]) -> None:
    """Draw ``K`` against wavelength for one planet."""
    colors = plt.get_cmap('viridis')
    continuum = [curve for curve in curves if not curve.methane_band]
    for index, phase in enumerate(_FIXED_PHASES_DEG):
        color = colors(index / (len(_FIXED_PHASES_DEG) - 1))
        values = [
            scene_k(curves, wavelength, phase, methane_band=False, name=body)
            for wavelength in _WAVELENGTH_GRID_NM
        ]
        axes.plot(_WAVELENGTH_GRID_NM, values, color=color, lw=1.6, label=f'phase {phase}')
        for curve in continuum:
            inside = curve.measured_phase_min_deg <= phase <= curve.measured_phase_max_deg
            axes.plot(
                minnaert_curve_wavelength_nm(curve),
                _curve_k(curve, curves, phase, body),
                'o',
                color=color,
                mfc=color if inside else 'none',
                ms=6,
            )
    for curve in continuum:
        axes.axvline(minnaert_curve_wavelength_nm(curve), color='0.8', lw=0.6, zorder=0)
    axes.set_title(f'{body.title()}: K against wavelength')
    axes.set_xlabel('wavelength (nm)')
    axes.set_ylabel('Minnaert K')
    axes.grid(alpha=0.3)
    axes.legend(fontsize=7, loc='upper left')


def write_figure(out: Path) -> Path:
    """Draw the figure and write it as a PNG.

    A scene warns when its phase lies outside both a curve's measured range and the
    planet's phase profile, and a methane-band scene warns when it takes a curve of
    another band.  The figure draws such scenes on purpose, so those warnings are not
    shown.

    Parameters:
        out: The path of the PNG written.

    Returns:
        ``out``.
    """
    albedo = DEFAULT_CONFIG.sky.bodies.albedo
    figure, axes = plt.subplots(2, len(BODIES), figsize=(22, 10.5))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', MinnaertPhaseWarning)
        warnings.simplefilter('ignore', MethaneBandWarning)
        for column, body in enumerate(BODIES):
            curves = albedo[body].minnaert_curves
            assert curves is not None
            _draw_phase_panel(axes[0, column], body, curves)
            _draw_wavelength_panel(axes[1, column], body, curves)
    figure.suptitle(
        'Continuum Minnaert K: linear in wavelength between the two curves that bracket the '
        "scene's wavelength, and the outermost curve beyond them\n"
        'Top: pale band = a curve alone over its measured phase range.  Bottom: dot = a curve '
        'alone, filled inside its measured phase range; gray line = a curve wavelength',
        fontsize=12,
    )
    figure.tight_layout()
    figure.savefig(out, dpi=110)
    plt.close(figure)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    """Write the figure to the path given on the command line.

    Parameters:
        argv: The command-line arguments, ``sys.argv[1:]`` when None.

    Returns:
        Zero.
    """
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument(
        '--out',
        type=Path,
        default=DEFAULT_OUT,
        help=(
            'The PNG written.  The default is the committed figure, '
            'docs/simulator_report/_figures/giant_planet_minnaert_k.png in the checkout.'
        ),
    )
    args = parser.parse_args(argv)
    write_figure(args.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
