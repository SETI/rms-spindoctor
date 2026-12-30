"""Derive the packaged Saturn ring optical-depth and albedo table from Voyager ISS profiles.

Usage::

    python util/ring_profiles/derive_saturn_tau.py <VG_2810 volume directory> [<out file>]

``<VG_2810 volume directory>`` is the Voyager ISS radial ring profile volume of the PDS
archive (``VG_2810``, data set ``VG1/VG2-SR-ISS-4-PROFILES-V1.0``, Showalter and Gordon
2004).  The builder reads two of its products at the 4 km sampling: the lit-side profile
of Voyager 2 (``IS2_P0001_V01_KM004``) and the unlit-side profile of Voyager 1
(``IS1_P0001_V01_KM004``).  By default it writes
``src/spindoctor/sim/ring_data/saturn_voyager_tau_4km.csv``.  The twin generator draws the
rings of a real frame from that table (:mod:`spindoctor.sim.twin_rings`).  The table holds
an optical depth and an albedo at each radius.

Each profile measures the rings' brightness at a single geometry.  The brightness at any
geometry depends on both the optical depth and the albedo, so one profile cannot determine
both.  The two profiles see the same rings, one from the lit face and one from the
unlit face.  In the renderer's single-scattering photometry
(:func:`~spindoctor.sim.render.rings.photometry.ring_reflection_factor`), the ratio of the
unlit-face brightness to the lit-face brightness falls as the optical depth rises.  The
pair of profiles therefore fixes both quantities.  At each radius, the builder finds the
effective optical depth and the effective albedo for which the photometry gives both
measured brightnesses.  Each brightness is computed at its own profile's geometry, as
stated in the product labels.  The effective albedo is the renderer's ring albedo.  It
absorbs the brightness that the single-scattering photometry does not model, so it can
exceed 1.

A closure check renders the table through the renderer's photometry at each profile's
geometry and compares the result with the measured profile.  The table keeps the albedo at
each radius, because the albedo varies across a region's radii.  With a single albedo for
a whole region, the closure check does not reproduce both profiles.  The twin scales each
region's albedo profile by a brightness factor measured on the real frame.

The steps:

1. Read each profile with ``pdstable``.  The labels name the table object ``SERIES``,
   which ``pdstable`` does not read, so the label text is read with that word renamed
   ``TABLE``.
2. Register the unlit-side profile to the lit-side one.  The same feature lies up to
   several km apart in the two profiles.  In windows of 1000 km that overlap by half, the
   unlit-side profile is shifted by up to 12 km to best match the lit-side profile's
   absolute radial gradient.  A window whose best correlation is below 0.6 keeps a shift
   of zero.  The shift at each radius is interpolated between the window centers.
3. At each radius, search a fixed grid of optical depths.  For each, the albedo is the
   weighted least-squares value that fits both brightnesses, bounded to 0.05 through 4.
   Each weight is the inverse variance of the profile's noise.  The noise combines the
   profile's sample-to-sample scatter with 5 percent of the measured value.  Take the
   smallest optical depth whose chi-square is within 0.5 of the minimum.  The unlit face
   cannot separate an optical depth above about 1.5 from a larger one, so a thick ring
   gets the smallest consistent value.

The photometry uses the default asymmetry of the renderer's ring features.  The product
labels' ``PHASE_ANGLE``, ``INCIDENCE_ANGLE``, and ``EMISSION_ANGLE`` give each profile's
geometry.  The unlit-side profile's emission angle is above 90 degrees, which puts the
observer on the unlit face.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pdstable

from spindoctor.sim.render.rings.photometry import ring_reflection_factor
from spindoctor.sim.scene.truth_ring import DEFAULT_RING_PHASE_G
from spindoctor.sim.shared.lighting import henyey_greenstein_phase
from spindoctor.sim.twin_rings import SATURN_RING_REGIONS
from spindoctor.support.types import NDArrayFloatType

__all__ = [
    'REGIONS',
    'Closure',
    'Geometry',
    'Profile',
    'build',
    'closure',
    'invert',
    'read_profile',
    'register_dark',
]

REPO = Path(__file__).resolve().parents[2]
OUT_FILE = REPO / 'src/spindoctor/sim/ring_data/saturn_voyager_tau_4km.csv'

#: The lit-side and unlit-side products, relative to the volume directory.
LIT_LABEL = 'DATA/IS2_P0001_V01_KM004.LBL'
DARK_LABEL = 'DATA/IS1_P0001_V01_KM004.LBL'

#: The radial regions of the main rings covered by the closure report.
REGIONS = SATURN_RING_REGIONS

# Registration of the unlit-side profile to the lit-side one.
_WINDOW_KM = 1000.0
_HOP_KM = 500.0
_MAX_SHIFT_KM = 12.0
_SHIFT_STEP_KM = 0.5
_MIN_CORRELATION = 0.6

# The optical-depth grid and the albedo bounds of the inversion.
_TAU_MAX = 5.0
_TAU_GRID = np.concatenate([[0.0], np.logspace(-3.0, math.log10(_TAU_MAX), 600)])
_ALBEDO_MIN = 0.05
_ALBEDO_MAX = 4.0
_RELATIVE_NOISE = 0.05
_CHI_SQUARE_TIE = 0.5


@dataclass(frozen=True)
class Geometry:
    """The viewing geometry stated in a profile's label.

    Parameters:
        incidence_deg: The incidence angle, in degrees.
        emission_deg: The emission angle, in degrees.  Above 90 degrees, the observer
            sees the unlit face.
        phase_deg: The phase angle, in degrees.
    """

    incidence_deg: float
    emission_deg: float
    phase_deg: float

    @property
    def mu0(self) -> float:
        """The cosine of the incidence angle."""
        return math.cos(math.radians(self.incidence_deg))

    @property
    def mu(self) -> float:
        """The absolute value of the cosine of the emission angle."""
        return abs(math.cos(math.radians(self.emission_deg)))

    @property
    def lit(self) -> bool:
        """Whether the observer sees the lit face."""
        return self.emission_deg < 90.0

    @property
    def phase_rad(self) -> float:
        """The phase angle, in radians."""
        return math.radians(self.phase_deg)


@dataclass(frozen=True)
class Profile:
    """One radial I/F profile of the volume.

    Parameters:
        label: The product's label file name.
        radius_km: The sample radii, in km.
        i_over_f: The measured I/F at each radius.
        geometry: The label's viewing geometry.
        start_time: The label's start time.
        interval_km: The label's radial sampling interval, in km.
    """

    label: str
    radius_km: NDArrayFloatType
    i_over_f: NDArrayFloatType
    geometry: Geometry
    start_time: str
    interval_km: float


def read_profile(label_path: Path) -> Profile:
    """Read one product of the volume with ``pdstable``.

    Parameters:
        label_path: The product's label file.

    Returns:
        The profile.
    """
    text = label_path.read_text().replace('^SERIES', '^TABLE').replace('= SERIES', '= TABLE')
    table = pdstable.PdsTable(label_path.as_posix(), label_contents=text)
    label = table.info.label
    geometry = Geometry(
        incidence_deg=float(label['INCIDENCE_ANGLE']),
        emission_deg=float(label['EMISSION_ANGLE']),
        phase_deg=float(label['PHASE_ANGLE']),
    )
    return Profile(
        label=label_path.name,
        radius_km=np.asarray(table.column_values['RING_INTERCEPT_RADIUS'], dtype=np.float64),
        i_over_f=np.asarray(table.column_values['I_OVER_F'], dtype=np.float64),
        geometry=geometry,
        start_time=str(label['START_TIME']),
        interval_km=float(label['RADIAL_SAMPLING_INTERVAL']),
    )


def register_dark(lit: Profile, dark: Profile) -> tuple[NDArrayFloatType, NDArrayFloatType]:
    """Resample the unlit-side profile at the lit-side profile's radii, registered to it.

    Parameters:
        lit: The lit-side profile, which sets the radii.
        dark: The unlit-side profile.

    Returns:
        A tuple: the unlit-side I/F at each lit-side radius after the shift, and the shift
        applied at each radius, in km.  The unlit-side profile is read at the radius plus
        the shift.
    """
    radius = lit.radius_km
    lit_gradient = np.abs(np.gradient(lit.i_over_f))
    trial = np.arange(-_MAX_SHIFT_KM, _MAX_SHIFT_KM + 1e-9, _SHIFT_STEP_KM)
    centers: list[float] = []
    shifts: list[float] = []
    start = radius[0]
    while start + _WINDOW_KM <= radius[-1] + 1e-9:
        window = (radius >= start) & (radius < start + _WINDOW_KM)
        best_shift, best_corr = 0.0, -1.0
        for shift in trial:
            shifted = np.interp(radius[window] + shift, dark.radius_km, dark.i_over_f)
            gradient = np.abs(np.gradient(shifted))
            if np.std(gradient) == 0.0 or np.std(lit_gradient[window]) == 0.0:
                continue
            corr = float(np.corrcoef(lit_gradient[window], gradient)[0, 1])
            if corr > best_corr:
                best_shift, best_corr = float(shift), corr
        centers.append(start + _WINDOW_KM / 2.0)
        shifts.append(best_shift if best_corr >= _MIN_CORRELATION else 0.0)
        start += _HOP_KM
    shift_at = np.interp(radius, centers, shifts)
    registered = np.interp(radius + shift_at, dark.radius_km, dark.i_over_f)
    return registered, shift_at


def _basis(geometry: Geometry) -> NDArrayFloatType:
    """The renderer's I/F over the optical-depth grid at an albedo of 1."""
    phase = henyey_greenstein_phase(DEFAULT_RING_PHASE_G, geometry.phase_rad)
    factor = ring_reflection_factor(_TAU_GRID, geometry.mu, geometry.mu0, lit=geometry.lit)
    return np.asarray(phase / 4.0 * factor, dtype=np.float64)


def _noise(values: NDArrayFloatType) -> float:
    """A profile's noise: the robust scatter of its sample-to-sample differences."""
    steps = np.diff(values)
    return float(1.4826 * np.median(np.abs(steps - np.median(steps))) / math.sqrt(2.0))


def invert(
    lit_if: NDArrayFloatType,
    dark_if: NDArrayFloatType,
    *,
    lit: Geometry,
    dark: Geometry,
) -> tuple[NDArrayFloatType, NDArrayFloatType]:
    """The optical depth and albedo at each radius that give both measured brightnesses.

    Parameters:
        lit_if: The lit-side I/F at each radius.
        dark_if: The unlit-side I/F at the same radii, registered to the lit side.
        lit: The lit-side profile's geometry.
        dark: The unlit-side profile's geometry.

    Returns:
        The optical depth and the albedo at each radius.
    """
    basis_lit, basis_dark = _basis(lit), _basis(dark)
    noise_lit, noise_dark = _noise(lit_if), _noise(dark_if)
    weight_lit = 1.0 / (noise_lit**2 + (_RELATIVE_NOISE * lit_if) ** 2)
    weight_dark = 1.0 / (noise_dark**2 + (_RELATIVE_NOISE * dark_if) ** 2)
    count = len(lit_if)
    tau = np.empty(count)
    albedo = np.empty(count)
    for i in range(count):
        numerator = weight_lit[i] * lit_if[i] * basis_lit + weight_dark[i] * dark_if[i] * basis_dark
        denominator = weight_lit[i] * basis_lit**2 + weight_dark[i] * basis_dark**2
        best_albedo = np.clip(numerator / np.maximum(denominator, 1e-30), _ALBEDO_MIN, _ALBEDO_MAX)
        chi = (
            weight_lit[i] * (lit_if[i] - best_albedo * basis_lit) ** 2
            + weight_dark[i] * (dark_if[i] - best_albedo * basis_dark) ** 2
        )
        pick = int(np.flatnonzero(chi <= chi.min() + _CHI_SQUARE_TIE)[0])
        tau[i] = _TAU_GRID[pick]
        albedo[i] = best_albedo[pick]
    return tau, albedo


@dataclass(frozen=True)
class Closure:
    """How well the photometry of the packaged optical depth reproduces one profile.

    Parameters:
        region: The region's name.
        side: ``lit`` or ``dark``, the face seen by the profile.
        measured: The region's mean measured I/F.
        predicted: The renderer's mean I/F over the region, with the region's best single
            albedo, or with the albedo at each radius when one is given.
        albedo: The region's best single albedo.
        rms_relative: The root-mean-square of the sample residuals over the region's mean
            measured I/F.
    """

    region: str
    side: str
    measured: float
    predicted: float
    albedo: float
    rms_relative: float


def closure(
    tau: NDArrayFloatType,
    radius_km: NDArrayFloatType,
    profiles: dict[str, tuple[NDArrayFloatType, Geometry]],
    *,
    albedo_at: NDArrayFloatType | None = None,
) -> list[Closure]:
    """The residual of each region's profiles against the renderer's photometry of ``tau``.

    By default, each region gets a single albedo, the value that best fits both of its
    profiles together.  Each profile is weighted by the inverse square of its mean.  The
    residual then shows how much of the profiles a single albedo cannot reproduce.  With
    ``albedo_at``, each radius takes its own albedo instead, and the residual shows how
    well the inversion itself fits.

    Parameters:
        tau: The packaged optical depth at ``radius_km``.
        radius_km: The sample radii, in km.
        profiles: For each side name, the measured I/F at ``radius_km`` and its geometry.
        albedo_at: The albedo at each radius.  None, the default, fits a single albedo for
            each region.

    Returns:
        One entry for each region and side.
    """
    unit = {
        side: np.asarray(
            henyey_greenstein_phase(DEFAULT_RING_PHASE_G, geometry.phase_rad)
            / 4.0
            * ring_reflection_factor(tau, geometry.mu, geometry.mu0, lit=geometry.lit),
            dtype=np.float64,
        )
        for side, (_values, geometry) in profiles.items()
    }
    results: list[Closure] = []
    for region, (inner, outer) in REGIONS.items():
        inside = (radius_km >= inner) & (radius_km < outer)
        if not inside.any():
            continue
        numerator = 0.0
        denominator = 0.0
        for side, (values, _geometry) in profiles.items():
            weight = 1.0 / float(np.mean(values[inside])) ** 2
            numerator += weight * float(np.sum(values[inside] * unit[side][inside]))
            denominator += weight * float(np.sum(unit[side][inside] ** 2))
        albedo = numerator / denominator
        for side, (values, _geometry) in profiles.items():
            model: NDArrayFloatType
            if albedo_at is None:
                model = albedo * unit[side][inside]
            else:
                model = albedo_at[inside] * unit[side][inside]
            mean = float(np.mean(values[inside]))
            results.append(
                Closure(
                    region=region,
                    side=side,
                    measured=mean,
                    predicted=float(np.mean(model)),
                    albedo=albedo,
                    rms_relative=float(np.sqrt(np.mean((model - values[inside]) ** 2))) / mean,
                )
            )
    return results


def build(volume: Path) -> tuple[str, list[Closure], list[Closure]]:
    """Build the packaged table's text and its closure report from the volume.

    Parameters:
        volume: The ``VG_2810`` volume directory.

    Returns:
        The CSV text, then two closure reports of the packaged optical depth at each
        profile's own geometry.  The first fits a single albedo for each region, and the
        second uses the packaged albedo at each radius.
    """
    lit = read_profile(volume / LIT_LABEL)
    dark = read_profile(volume / DARK_LABEL)
    registered, _shift = register_dark(lit, dark)
    tau, albedo = invert(lit.i_over_f, registered, lit=lit.geometry, dark=dark.geometry)
    written = np.array([float(f'{value:.5g}') for value in tau])
    written_albedo = np.array([float(f'{value:.4g}') for value in albedo])
    radius = lit.radius_km
    sides = {'lit': (lit.i_over_f, lit.geometry), 'dark': (registered, dark.geometry)}
    report = closure(written, radius, sides)
    fitted = closure(written, radius, sides, albedo_at=written_albedo)
    header = [
        "# Effective normal optical depth and effective albedo of Saturn's main rings, by",
        '# ring-plane radius.',
        '#',
        '# Source: Showalter and Gordon (2004), Voyager ISS radial ring profiles, PDS volume',
        '# VG_2810, data set VG1/VG2-SR-ISS-4-PROFILES-V1.0, at the '
        f'{lit.interval_km:g} km sampling.',
        f'# Lit side: {lit.label}, Voyager 2, {lit.start_time[:10]}, phase '
        f'{lit.geometry.phase_deg:g}, incidence {lit.geometry.incidence_deg:g}, emission '
        f'{lit.geometry.emission_deg:g} degrees.',
        f'# Unlit side: {dark.label}, Voyager 1, {dark.start_time[:10]}, phase '
        f'{dark.geometry.phase_deg:g}, incidence {dark.geometry.incidence_deg:g}, emission '
        f'{dark.geometry.emission_deg:g} degrees.',
        '# Method: the unlit-side profile is registered to the lit-side one, with a shift '
        'searched up to '
        f'{_MAX_SHIFT_KM:g} km.',
        '# At each radius, the builder finds the optical depth and albedo for which the',
        "# simulator's single-scattering photometry (Henyey-Greenstein asymmetry "
        f'{DEFAULT_RING_PHASE_G:g})',
        "# gives both measured I/F values, each at its own profile's geometry.  The albedo is",
        "# an effective albedo: the simulator's ring albedo.  It absorbs the brightness that",
        '# the single-scattering photometry does not model, so it can exceed 1.',
        '# The albedo is 0.05, its lower bound, where the optical depth is 0 and no albedo is',
        '# measurable.  Above an optical depth of about 1.5, the unlit side cannot tell values',
        '# apart, and the table holds the smallest consistent one.  The radii cover the range',
        f'# shared by both profiles: {radius[0]:.0f} to {radius[-1]:.0f} km.',
        '# Regenerate with util/ring_profiles/derive_saturn_tau.py.',
        'radius_km,tau,albedo',
    ]
    rows = [
        f'{r:.1f},{t:.5g},{a:.4g}' for r, t, a in zip(radius, written, written_albedo, strict=True)
    ]
    return '\n'.join([*header, *rows]) + '\n', report, fitted


def main(arguments: list[str]) -> None:
    """Write the table and print the closure report.

    Parameters:
        arguments: The command-line arguments after the program name.
    """
    if not arguments:
        print(__doc__)
        sys.exit(1)
    text, report, fitted = build(Path(arguments[0]))
    out = Path(arguments[1]) if len(arguments) > 1 else OUT_FILE
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(f'wrote {out.as_posix()}')
    titles = (
        ('one albedo for each region', report),
        ('the packaged albedo at each radius', fitted),
    )
    for title, rows in titles:
        print(f'closure, {title}:')
        print('region side measured predicted albedo rms_relative')
        for item in rows:
            print(
                f'{item.region:>3} {item.side:>4} {item.measured:.4f} {item.predicted:.4f} '
                f'{item.albedo:.3f} {item.rms_relative:.3f}'
            )


if __name__ == '__main__':
    main(sys.argv[1:])
