"""Measure how the core of a bright Voyager 2 star broadens, and how much light it keeps.

Usage::

    python -m util.star_photometry.voyager_iss_star_broadening [--out-dir DIR]

The vidicon compresses at high signal, and the archive calibration removes that from an
extended source, but a bright star's raw peak falls well below its linear prediction while the
light in its apertures falls much less (``voyager_iss_star_psf.py response`` writes the stars
of each camera to ``voyager_2_*_psf/response.csv``).  A core that broadens with the light kept
draws that.  This tool measures it for each Voyager 2 camera.

The model of a star is the camera's raw kernel (``voyager_2_*_shape/summary.json``, with the
wing held) with an extra variance ``sigma_b ** 2`` added to both core sigmas, drawn as the
simulator draws a star and measured as the real star is (``response_star``), at 48 random
sub-pixel centers.  For each star whose peak is below the full scale, the ratio of its peak
to its 3 px aperture sum gives the ``sigma_b`` that reproduces it.  The star's light kept is
its aperture sum over the linear prediction and over the model's own aperture fraction at that
``sigma_b``, which allows for the part of a broadened core that falls outside the aperture.
Two linear predictions are used, because the rate that sets a star's linear flux differs
between them: the median of the camera's linear stars in ``response.json``, in the same
aperture (the 3 px sum), and the camera's catalog zero point, in the 6 px aperture, which is
the rate the simulator draws (``star_flux.dn_per_s_vmag0``, over the GEOMED area factor and
the aperture fraction of the kernel).  The brightness measure is the star's linear predicted
peak above the sky, ``x``, from the first prediction.

Outputs in ``--out-dir``: ``broadening.json`` (per camera: the model's table, the stars, and
the bins of ``x``).
"""

from __future__ import annotations

# The package applies its NumPy SIMD pin on import, so it comes before NumPy.
import tests  # noqa: F401  # isort: skip

import argparse
import csv
import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
from util.star_photometry.star_field import kernel_star_image
from util.star_photometry.voyager_iss_star_psf import response_star

from spindoctor.sim.instruments.catalog import instrument_entry

HERE = Path(__file__).resolve().parent

#: The cameras, with the directories of their response and shape measurements and the GEOMED
#: area factor of their zero point (the square of the median stretch, ``voyager_geomed_stretch``).
CAMERAS = {
    'vgiss_2_nac': ('voyager_2_nac_psf', 'voyager_2_nac_shape', 1.381),
    'vgiss_2_wac': ('voyager_2_wac_psf', 'voyager_2_wac_shape', 1.391),
}

#: A star whose raw peak is at or above this many DN above the sky may be clipped at the
#: 8-bit full scale, which cuts its apertures, so it does not enter the measurement.
UNCLIPPED_PEAK_DN = 240.0

#: The extra core sigmas, in raw pixels, of the model's table, and the sub-pixel centers drawn.
SIGMA_B_GRID = np.linspace(0.0, 2.5, 26)
PHASES = 48

#: Edges of the bins of the linear predicted peak, in DN.
X_EDGES = (0.0, 50.0, 100.0, 200.0, 300.0, 450.0, 700.0, 3000.0)

#: Resamples of the bootstrap that gives the error of a bin's median.
BOOTSTRAP = 2000


def raw_kernel(shape_dir: str) -> dict[str, float]:
    """The camera's raw kernel from its shape fit, with the wing held there."""
    summary = json.loads((HERE / shape_dir / 'summary.json').read_text())
    core, wing = summary['all'], summary['wing_held']
    return {
        'sigma_u': core['sigma_major'],
        'sigma_v': core['sigma_minor'],
        'angle_deg': core['angle_deg'],
        'w': wing['w'],
        'r0': wing['r0'],
        'n': wing['n'],
    }


def model_table(kernel: dict[str, float]) -> np.ndarray:
    """Phase-averaged peak, 3 px sum, and 6 px sum of a unit star, per extra core sigma."""
    rng = np.random.default_rng(1)
    phases = rng.uniform(-0.5, 0.5, size=(PHASES, 2))
    table = []
    for sigma_b in SIGMA_B_GRID:
        wide = dict(kernel)
        wide['sigma_u'] = float(np.hypot(kernel['sigma_u'], sigma_b))
        wide['sigma_v'] = float(np.hypot(kernel['sigma_v'], sigma_b))
        values = []
        for dv, du in phases:
            image = 1e4 * kernel_star_image(wide, 41, 20 + dv, 20 + du, truncation_px=16)
            star = response_star(image, 20 + dv, 20 + du)
            assert star is not None
            values.append([star['peak_dn'], star['ap3_dn'], star['ap6_dn']])
        table.append(np.mean(values, axis=0) / 1e4)
    return np.array(table)


def _bootstrap_median(values: np.ndarray, rng: np.random.Generator) -> float:
    """The standard error of a median, from resamples of the values."""
    if len(values) < 2:
        return float('nan')
    draws = rng.choice(values, size=(BOOTSTRAP, len(values)))
    return float(np.median(draws, axis=1).std())


def measure_camera(camera: str, response_dir: str, shape_dir: str, area: float) -> dict[str, Any]:
    """Measure one camera's stars against the model.

    Parameters:
        camera: The instrument entry's name.
        response_dir: The directory of the camera's ``response.csv`` and ``response.json``.
        shape_dir: The directory of the camera's ``summary.json`` of the core shape.
        area: The GEOMED area factor of the camera's zero point.

    Returns:
        The model's table, the stars, the bins of the linear predicted peak, and the fit.
    """
    kernel = raw_kernel(shape_dir)
    table = model_table(kernel)
    zero_point = instrument_entry(camera).star_flux.dn_per_s_vmag0
    assert zero_point is not None
    catalog_rate = zero_point / area
    rates = json.loads((HERE / response_dir / 'response.json').read_text())[
        'rate_dn_per_s_at_vmag0'
    ]
    ratio_table = table[:, 0] / table[:, 1]
    with open(HERE / response_dir / 'response.csv', newline='') as handle:
        rows = list(csv.DictReader(handle))
    stars = []
    clipped = 0
    for row in rows:
        peak, ap3, ap6 = float(row['peak_dn']), float(row['ap3_dn']), float(row['ap6_dn'])
        if peak >= UNCLIPPED_PEAK_DN or ap3 <= 0.0:
            clipped += 1
            continue
        linear = 10.0 ** (-0.4 * float(row['vmag'])) * float(row['texp'])
        sigma_b = float(np.interp(-peak / ap3, -ratio_table, SIGMA_B_GRID))
        at = np.array([np.interp(sigma_b, SIGMA_B_GRID, table[:, i]) for i in range(3)])
        kept_ap3 = ap3 / (rates['ap3_dn'] * linear) / (at[1] / table[0, 1])
        stars.append(
            {
                'image_id': row['image_id'],
                'vmag': float(row['vmag']),
                'x_peak_dn': rates['peak_dn'] * linear,
                'peak_dn': peak,
                'sigma_b_px': sigma_b,
                'kept_ap3_vs_linear_stars': kept_ap3,
                'kept_ap6_vs_catalog_rate': ap6 / (catalog_rate * linear * at[2]),
            }
        )
    rng = np.random.default_rng(2)
    bins = []
    for low, high in itertools.pairwise(X_EDGES):
        use = [s for s in stars if low <= s['x_peak_dn'] < high]
        entry: dict[str, Any] = {'low_dn': low, 'high_dn': high, 'stars': len(use)}
        if use:
            for key in ('sigma_b_px', 'kept_ap3_vs_linear_stars', 'kept_ap6_vs_catalog_rate'):
                values = np.array([s[key] for s in use])
                entry[f'{key}_median'] = float(np.median(values))
                entry[f'{key}_error'] = _bootstrap_median(values, rng)
        bins.append(entry)
    return {
        'kernel_raw_px': kernel,
        'catalog_raw_rate_dn_per_s': catalog_rate,
        'model': [
            {'sigma_b_px': float(s), 'peak': float(t[0]), 'ap3': float(t[1]), 'ap6': float(t[2])}
            for s, t in zip(SIGMA_B_GRID, table, strict=True)
        ],
        'stars_in_response': len(rows),
        'stars_left_out_clipped_or_nonpositive': clipped,
        'stars': stars,
        'bins': bins,
    }


def main() -> None:
    """Measure each Voyager 2 camera and write the results."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--out-dir', type=Path, default=HERE / 'voyager_broadening')
    args = parser.parse_args()
    summary = {camera: measure_camera(camera, *spec) for camera, spec in CAMERAS.items()}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / 'broadening.json').write_text(json.dumps(summary, indent=1) + '\n')
    for camera, result in summary.items():
        print(camera)
        for b in result['bins']:
            if b['stars']:
                print(
                    f'  x {b["low_dn"]:5.0f}-{b["high_dn"]:5.0f} n={b["stars"]:3d} '
                    f'sigma_b {b["sigma_b_px_median"]:.2f} '
                    f'kept3 {b["kept_ap3_vs_linear_stars_median"]:.2f}'
                    f'+-{b["kept_ap3_vs_linear_stars_error"]:.2f} '
                    f'kept6cat {b["kept_ap6_vs_catalog_rate_median"]:.2f}'
                    f'+-{b["kept_ap6_vs_catalog_rate_error"]:.2f}'
                )


if __name__ == '__main__':
    main()
