"""Check the renderer's haze reflectance against a Monte Carlo simulation.

Usage::

    python util/titan_haze/check_multiple_scattering.py [<photons>]

Sunlight falls on a plane-parallel haze at the incidence cosine ``mu0``, and photons are
followed through it until they leave the top, leave the bottom of a finite layer over a
black surface, or are dropped by Russian roulette (which keeps the estimate unbiased).
Absorption is carried as a weight, ``w`` per scattering.  At every collision the
photon's chance of scattering toward each target direction and escaping through the top
is added to that direction's radiance (the local estimate), so the first collision
gives the single scattering and the later ones the multiple scattering, each at an exact
emergent cosine ``mu`` and azimuth ``phi`` from the sun (0 is forward scattering).

Beside each Monte Carlo value the script prints the renderer's
(:func:`spindoctor.sim.render.bodies.haze_scattering.haze_reflectance` and its
multiple-scattering table) for the same layer and direction, for Titan's haze at 455,
650, and 900 nm (the two-term phase function and albedo of the haze table, interpolated
to the wavelength):

- semi-infinite layers with the sun overhead, at incidence cosine 0.5, and at incidence
  cosine 0.15, the last the grazing geometry of the limb;
- layers of vertical optical depth 0.1, 0.5, and 2 at 650 nm.

With the default 1,000,000 photons per case the multiple scattering carries about 1% of
noise; the rows at ``phi`` 0 and grazing cosines are the noisiest.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))

from spindoctor.sim.render.bodies.haze_scattering import (
    haze_reflectance,
    multiple_scattering,
)
from spindoctor.sim.render.bodies.titan_haze_table import TITAN_HAZE_ROWS

# Photons are traced in batches of this many.
_BATCH = 200_000

# Below this weight a photon survives Russian roulette with the chance _SURVIVAL.
_ROULETTE_WEIGHT = 0.05
_SURVIVAL = 0.2

# The vertical optical depth standing for a semi-infinite layer in the renderer.
_DEEP = 1e4


@dataclass(frozen=True)
class Haze:
    """A haze's single-scattering albedo and two-term Henyey-Greenstein phase function.

    Parameters:
        albedo: The single-scattering albedo.
        g: The first term's asymmetry parameter.
        g2: The second term's asymmetry parameter.
        g2_fraction: The share of the scattered light in the second term.
    """

    albedo: float
    g: float
    g2: float
    g2_fraction: float

    def phase(self, cos_angle: np.ndarray) -> np.ndarray:
        """The phase function, averaging 1 over the sphere, at scattering-angle cosines."""

        def hg(g: float) -> np.ndarray:
            value: np.ndarray = (1.0 - g * g) / (1.0 + g * g - 2.0 * g * cos_angle) ** 1.5
            return value

        return (1.0 - self.g2_fraction) * hg(self.g) + self.g2_fraction * hg(self.g2)


@dataclass(frozen=True)
class Case:
    """One layer, lit at one incidence, seen in several directions.

    Parameters:
        wavelength_nm: The wavelength the haze table is interpolated to.
        depth: The vertical optical depth; ``math.inf`` for a semi-infinite layer.
        mu0: The incidence cosine.
        directions: ``(mu, phi_deg)`` pairs of emergent cosine and azimuth from the sun.
    """

    wavelength_nm: float
    depth: float
    mu0: float
    directions: tuple[tuple[float, float], ...]


def titan_haze(wavelength_nm: float) -> Haze:
    """Titan's haze at a wavelength, interpolated in the haze table."""
    table = np.array(TITAN_HAZE_ROWS)
    g, g2, fraction, albedo = (
        float(np.interp(wavelength_nm, table[:, 0], table[:, k])) for k in (1, 2, 3, 4)
    )
    return Haze(albedo=albedo, g=g, g2=g2, g2_fraction=fraction)


def _sample_hg(g: float, u: np.ndarray) -> np.ndarray:
    """Cosines of the scattering angle drawn from a Henyey-Greenstein function."""
    if abs(g) < 1e-6:
        uniform: np.ndarray = 2.0 * u - 1.0
        return uniform
    s = (1.0 - g * g) / (1.0 - g + 2.0 * g * u)
    cosines: np.ndarray = np.clip((1.0 + g * g - s * s) / (2.0 * g), -1.0, 1.0)
    return cosines


def _turn(direction: np.ndarray, cos_theta: np.ndarray, azimuth: np.ndarray) -> np.ndarray:
    """Directions turned by the scattering angles and azimuths, renormalized."""
    ox, oy, oz = direction[:, 0], direction[:, 1], direction[:, 2]
    st = np.sqrt(np.maximum(1.0 - cos_theta * cos_theta, 0.0))
    sz = np.sqrt(np.maximum(1.0 - oz * oz, 0.0))
    vertical = sz < 1e-8
    safe = np.where(vertical, 1.0, sz)
    ca, sa = np.cos(azimuth), np.sin(azimuth)
    nx = np.where(vertical, st * ca, st * (ox * oz * ca - oy * sa) / safe + ox * cos_theta)
    ny = np.where(vertical, st * sa, st * (oy * oz * ca + ox * sa) / safe + oy * cos_theta)
    nz = np.where(vertical, np.sign(oz) * cos_theta, -st * ca * sz + oz * cos_theta)
    turned = np.stack([nx, ny, nz], axis=1)
    normalized: np.ndarray = turned / np.linalg.norm(turned, axis=1)[:, None]
    return normalized


def monte_carlo(
    haze: Haze, case: Case, *, photons: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """The singly and multiply scattered I/F of a layer toward each target direction.

    Parameters:
        haze: The haze.
        case: The layer, the incidence, and the directions.
        photons: The number of photons.
        seed: The random seed.

    Returns:
        ``(single, multiple)``, one I/F per direction.
    """
    rng = np.random.default_rng(seed)
    mu = np.array([d[0] for d in case.directions])
    phi = np.radians([d[1] for d in case.directions])
    sine = np.sqrt(1.0 - mu * mu)
    # z points down into the layer and measures optical depth; the targets point up.
    targets = np.stack([sine * np.cos(phi), sine * np.sin(phi), -mu], axis=1)
    single = np.zeros(mu.size)
    multiple = np.zeros(mu.size)
    traced = 0
    while traced < photons:
        count = min(_BATCH, photons - traced)
        traced += count
        direction = np.zeros((count, 3))
        direction[:, 0] = math.sqrt(1.0 - case.mu0 * case.mu0)
        direction[:, 2] = case.mu0
        z = np.zeros(count)
        weight = np.ones(count)
        collisions = np.zeros(count, dtype=int)
        alive = np.ones(count, dtype=bool)
        while alive.any():
            idx = np.nonzero(alive)[0]
            z[idx] += direction[idx, 2] * -np.log(rng.random(idx.size))
            gone = (z[idx] < 0.0) | (z[idx] > case.depth)
            alive[idx[gone]] = False
            idx = idx[~gone]
            if idx.size == 0:
                break
            toward = (
                weight[idx, None]
                * haze.albedo
                * haze.phase(direction[idx] @ targets.T)
                / (4.0 * math.pi)
                * np.exp(-z[idx, None] / mu)
                / mu
            )
            first = collisions[idx] == 0
            single += toward[first].sum(axis=0)
            multiple += toward[~first].sum(axis=0)
            collisions[idx] += 1
            weight[idx] *= haze.albedo
            low = idx[weight[idx] < _ROULETTE_WEIGHT]
            survive = rng.random(low.size) < _SURVIVAL
            weight[low[survive]] /= _SURVIVAL
            alive[low[~survive]] = False
            idx = idx[alive[idx]]
            second = rng.random(idx.size) < haze.g2_fraction
            u = rng.random(idx.size)
            cos_theta = np.where(second, _sample_hg(haze.g2, u), _sample_hg(haze.g, u))
            azimuth = 2.0 * math.pi * rng.random(idx.size)
            direction[idx] = _turn(direction[idx], cos_theta, azimuth)
    # I/F = pi I / (pi F): the incident flux per unit area is mu0 pi F, one per photon.
    scale = math.pi * case.mu0 / photons
    return single * scale, multiple * scale


def renderer(haze: Haze, case: Case, mu: float, phi_deg: float) -> tuple[float, float]:
    """The renderer's multiply scattered and total I/F for one direction of a case.

    Parameters:
        haze: The haze.
        case: The layer and the incidence.
        mu: The emergent cosine.
        phi_deg: The azimuth from the sun, degrees.

    Returns:
        ``(multiple, total)``.
    """
    cos_scattering = -mu * case.mu0 + math.sqrt((1.0 - mu * mu) * (1.0 - case.mu0**2)) * (
        math.cos(math.radians(phi_deg))
    )
    phase_angle = math.pi - math.acos(max(-1.0, min(1.0, cos_scattering)))
    table = multiple_scattering(
        albedo=haze.albedo,
        g=haze.g,
        g2=haze.g2,
        g2_fraction=haze.g2_fraction,
        phase_angle=phase_angle,
    )
    depth = _DEEP if math.isinf(case.depth) else case.depth
    mu_a, mu0_a = np.array(mu), np.array(case.mu0)
    multiple = float(table(np.array(depth), mu_a, mu0_a))
    total = haze_reflectance(
        np.array(depth / mu),
        mu_a,
        mu0_a,
        albedo=haze.albedo,
        phase_function=float(haze.phase(np.array(cos_scattering))),
        multiple=table,
    )
    return multiple, float(total)


def cases() -> list[Case]:
    """The layers, incidences, and directions the script checks."""
    result = []
    for wavelength in (455.0, 650.0, 900.0):
        result.append(Case(wavelength, math.inf, 1.0, tuple((m, 0.0) for m in (0.2, 0.5, 1.0))))
        result.append(
            Case(
                wavelength,
                math.inf,
                0.5,
                tuple((m, p) for m in (0.15, 0.5, 0.9) for p in (0.0, 90.0, 180.0)),
            )
        )
        result.append(
            Case(
                wavelength,
                math.inf,
                0.15,
                tuple((m, p) for m in (0.12, 0.3, 0.6) for p in (0.0, 30.0, 90.0, 180.0)),
            )
        )
    for depth in (0.1, 0.5, 2.0):
        result.append(
            Case(650.0, depth, 0.5, tuple((m, p) for m in (0.15, 0.5) for p in (0.0, 180.0)))
        )
        result.append(
            Case(650.0, depth, 0.15, tuple((m, p) for m in (0.12, 0.5) for p in (0.0, 180.0)))
        )
    return result


def main() -> None:
    """Run every case and print the Monte Carlo and renderer I/F side by side."""
    photons = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000
    print('wl_nm depth mu0 mu phi | MC single MC multiple | renderer multiple, ratio | total ratio')
    for k, case in enumerate(cases()):
        haze = titan_haze(case.wavelength_nm)
        single, multiple = monte_carlo(haze, case, photons=photons, seed=100 + k)
        for (mu, phi), mc_single, mc_multiple in zip(
            case.directions, single, multiple, strict=True
        ):
            code_multiple, code_total = renderer(haze, case, mu, phi)
            print(
                f'{case.wavelength_nm:5.0f} {case.depth:5.2f} {case.mu0:4.2f} {mu:4.2f} {phi:4.0f}'
                f' | {mc_single:.4f} {mc_multiple:.4f}'
                f' | {code_multiple:.4f} {code_multiple / mc_multiple:.3f}'
                f' | {code_total / (mc_single + mc_multiple):.3f}',
                flush=True,
            )


if __name__ == '__main__':
    main()
