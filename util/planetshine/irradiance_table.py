"""Tabulate Saturn's planetshine on its moons with the simulator's sampler of the planet.

Usage::

    python util/planetshine/irradiance_table.py

For each value of ``beta``, the Sun-Saturn-moon angle, the program prints Saturn's mean
disc I/F and the planet's irradiance on a surface of each moon that faces Saturn's
center, as a percentage of the Sun's irradiance on a surface facing the Sun.  For one law
and one albedo, the percentage is also the ratio of the night side's brightness at the
point below Saturn to the dayside's brightness at the point below the Sun, both seen
head-on.  The program needs the SPICE kernels furnished by the Cassini ISS host, and
``PDS3_HOLDINGS_DIR``, since the host furnishes them when it loads one frame.

The values are for the narrow-angle camera's CL1+CL2.  The moon and the Sun lie in
Saturn's equatorial plane, as at equinox, so the rings do not cast a shadow on Saturn.
Each moon stands at its mean distance from Saturn over 2008, sampled from SPICE every 2
hours.
Saturn is the spheroid of the body-shape table, and each point of it takes the simulator's
drawn Saturn photometry at the point's own phase
(:func:`~spindoctor.sim.render.bodies.planetshine.planet_sky`).  The disc I/F is the mean
I/F over Saturn's disc seen from 1e9 km in its equatorial plane.
"""

from __future__ import annotations

# The package applies its NumPy SIMD pin on import, so it comes before NumPy.
import tests  # noqa: F401  # isort: skip

import glob
import math
import os

import cspyce
import numpy as np
import oops.hosts.cassini.iss as cassini_iss

from spindoctor.schema import parse
from spindoctor.sim.instruments.passbands import effective_wavelength_nm, is_methane_band
from spindoctor.sim.render.bodies.photometry import resolve_body_photometry
from spindoctor.sim.render.bodies.planetshine import (
    PlanetSky,
    PlanetSpheroid,
    _planet_reflectance,
    planet_sky,
)
from spindoctor.sim.scene.idealized import table_semi_axes_km
from spindoctor.sim.scene.truth_body import Body, LitBody
from spindoctor.sim.shared.lighting import irradiance_table

#: The frame loaded to furnish the kernels.
KERNEL_FRAME = 'COISS_2025/data/*/N1536635106_1_CALIB.IMG'

#: The camera and filter.
CAMERA = 'coiss_nac'
FILTER = 'CL1+CL2'

#: The moons, inner to outer.
MOONS = ('MIMAS', 'ENCELADUS', 'TETHYS', 'DIONE', 'RHEA', 'TITAN', 'IAPETUS')

#: The values of ``beta``, in degrees.
BETAS_DEG = (0, 40, 90, 120)

#: The window of the mean distances, and the sampling step in seconds.
WINDOW_UTC = ('2008-01-01T00:00:00', '2009-01-01T00:00:00')
STEP_S = 7200.0

#: The distance of the far view of Saturn's disc, in km.
FAR_KM = 1.0e9


def mean_distances() -> dict[str, float]:
    """Each moon's mean distance from Saturn's center over the window.

    Returns:
        The distance in km, by moon.
    """
    start, end = (float(cspyce.str2et(utc)) for utc in WINDOW_UTC)
    times = np.arange(start, end, STEP_S)
    return {
        moon: float(
            np.mean(
                [
                    np.linalg.norm(cspyce.spkpos(moon, time, 'J2000', 'NONE', 'SATURN')[0])
                    for time in times
                ]
            )
        )
        for moon in MOONS
    }


def saturn_sky(distance_km: float, beta_deg: float) -> PlanetSky:
    """Saturn sampled from a point in its equatorial plane.

    Parameters:
        distance_km: The distance from Saturn's center, in km.
        beta_deg: The Sun-Saturn-point angle, in degrees.

    Returns:
        The sunlit samples.
    """
    body = parse(Body, {'name': 'SATURN', 'range_km': 1.0e6}, source='irradiance_table')
    photometry = resolve_body_photometry(
        body,
        wavelength_nm=effective_wavelength_nm(CAMERA, FILTER),
        methane_band=is_methane_band(CAMERA, FILTER),
        instrument=CAMERA,
        filter_name=FILTER,
    )
    saturn = LitBody.lit(
        body, illumination_angle=0.0, phase_angle=beta_deg, photometry=photometry, km_per_pixel=1.0
    )
    semi_axes = table_semi_axes_km('SATURN')
    assert semi_axes is not None
    semi_a, semi_b, semi_c = semi_axes
    beta = math.radians(beta_deg)
    return planet_sky(
        PlanetSpheroid(
            to_planet_km=(distance_km, 0.0, 0.0),
            node_axis=(1.0, 0.0, 0.0),
            plane_axis=(0.0, 1.0, 0.0),
            pole=(0.0, 0.0, 1.0),
            equatorial_km=math.sqrt(semi_b * semi_c),
            polar_km=semi_a,
        ),
        (-math.cos(beta), math.sin(beta), 0.0),
        reflectance=_planet_reflectance(saturn),
        ring_tau=None,
    )


def facing_irradiance(distance_km: float, beta_deg: float) -> float:
    """Saturn's irradiance on a surface facing its center, over the Sun's.

    Parameters:
        distance_km: The distance from Saturn's center, in km.
        beta_deg: The Sun-Saturn-point angle, in degrees.

    Returns:
        The irradiance ratio.
    """
    sky = saturn_sky(distance_km, beta_deg)
    tabulated = irradiance_table(
        sky.directions, sky.weights, center=(1.0, 0.0, 0.0), psi_count=91, phi_count=180
    )
    assert tabulated is not None
    table, largest = tabulated
    return largest * float(table.values[0, 0])


def main() -> None:
    """Print the distances, Saturn's radii, and one row of the table for each ``beta``."""
    holdings = os.environ['PDS3_HOLDINGS_DIR']
    cassini_iss.from_file(  # type: ignore[no-untyped-call]
        glob.glob(f'{holdings}/calibrated/COISS_2xxx/{KERNEL_FRAME}')[0]
    )
    distances = mean_distances()
    print('mean distances (km), 2008:', {moon: round(km) for moon, km in distances.items()})
    semi_axes = table_semi_axes_km('SATURN')
    assert semi_axes is not None
    semi_a, semi_b, semi_c = semi_axes
    equatorial, polar = math.sqrt(semi_b * semi_c), semi_a
    print('Saturn radii (km):', equatorial, polar)
    for beta in BETAS_DEG:
        far = saturn_sky(FAR_KM, beta)
        disc_iof = math.pi * float(far.weights.sum()) / (math.pi * equatorial * polar / FAR_KM**2)
        row = ' '.join(
            f'{moon}={100 * facing_irradiance(distances[moon], beta):.3g}%' for moon in MOONS
        )
        print(f'beta={beta:3d} disc_IF_far={disc_iof:.4f} {row}')


if __name__ == '__main__':
    main()
