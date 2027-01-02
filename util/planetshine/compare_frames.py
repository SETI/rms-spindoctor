"""Compare the simulator's planetshine with Cassini night-side frames of Saturn's moons.

Usage::

    python -m util.planetshine.compare_frames [VOLUME,FRAME,MOON ...]

Without arguments, the program measures the ten frames of the comparison listed in
``util/planetshine/README.md`` (:data:`FRAMES`).  Each argument is a COISS_2xxx volume, a
frame ID, and a moon, separated by commas, as in ``COISS_2025,N1536635106_1,MIMAS``.
Every frame is a CL1+CL2 frame.  The program needs ``PDS3_HOLDINGS_DIR`` (the calibrated
and raw images) and the SPICE kernels furnished by the Cassini ISS host.

The planet's light on each moon is built from the real geometry at the frame's time.
The simulator's sampler of the planet
(:func:`~spindoctor.sim.render.bodies.planetshine.planet_sky`) takes Saturn's center as
the moon sees it, the axes of ``IAU_SATURN`` (whose equator is the ring plane), and the
Sun's direction.  It takes the simulator's drawn Saturn photometry at each sample's own
phase, and the rings' shadow on Saturn from the ring system of the committed Saturn ring
scenes (:data:`RING_SCENE`).  The simulator's irradiance table is built from those
samples.  A scene cannot give this geometry when Saturn lies more than 90 degrees from the
boresight, as it does in the wide-angle frames, so the program calls the sampler
directly.

Each night-side pixel of the moon is drawn as the ellipsoid renderer draws the moon in
the planet's light.  The table's value at the pixel's normal takes the place of the
incidence cosine.  The moon's law is taken at its phase to Saturn, with the pixel's
emission cosine.  The result is scaled by the irradiance and the moon's normal albedo
(:func:`~spindoctor.sim.render.bodies.planetshine.planetshine_surface`).  A second model
leaves the rings' shadow on Saturn out.

The night side is the moon's pixels with solar incidence above 95 degrees and emission
below 75 degrees.  ``psi`` is the angle at the moon's center between a surface point and
the point below Saturn.  The program reports the measured and simulated I/F in two bands
of ``cos(psi)``, 0.7 to 0.9 and 0.4 to 0.7.  The background is the median of the sky more
than 12 pixels from the moon, inside a box two moon radii wider than the moon on each
side, and the sky noise is the standard deviation of those pixels.

The pointing shift is the one, within 30 pixels on each axis, that best matches the whole
moon: the sunlit crescent drawn by the moon's law at the Sun's phase, plus the night side
in the planet's light.  The data are clipped at the model's largest value, so saturated
pixels weigh no more than the brightest model pixel.  Each line of the output also gives
the measures of the frame selection: the share of the raw values in the brightest band at
or above 95 percent of full scale, the band's signal over the sky noise, and whether the
shift lies at the edge of its search.
"""

from __future__ import annotations

# The package applies its NumPy SIMD pin on import, so it comes before NumPy.
import tests  # noqa: F401  # isort: skip

import glob
import math
import os
import statistics
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import cspyce
import numpy as np
import oops
import oops.hosts.cassini.iss as cassini_iss
from scipy import ndimage

from spindoctor.schema import parse
from spindoctor.sim.instruments.passbands import effective_wavelength_nm, is_methane_band
from spindoctor.sim.render.bodies.photometry import (
    effective_normal_albedo,
    resolve_body_photometry,
    shade_surface,
)
from spindoctor.sim.render.bodies.planetshine import (
    PlanetSpheroid,
    RingTau,
    _planet_reflectance,
    _ring_tau,
    planet_sky,
    planetshine_surface,
)
from spindoctor.sim.render.stages import RenderGrid
from spindoctor.sim.scene.fields import value_or
from spindoctor.sim.scene.idealized import table_semi_axes_km
from spindoctor.sim.scene.io import load_sim_scene
from spindoctor.sim.scene.truth_body import Body, LitBody, Planetshine
from spindoctor.sim.scene.validate import parse_scene
from spindoctor.sim.shared.lighting import PlanetLight, irradiance_table
from spindoctor.support.types import NDArrayFloatType

REPO = Path(__file__).resolve().parents[2]

#: The committed scene whose ring system casts the rings' shadow on Saturn: the C, B,
#: and A rings as bands of uniform optical depth.
RING_SCENE = REPO / 'tests/integration/sim_scenes/mixed_content/saturn_ring_shadow_wac.yaml'

#: The frames of the comparison: volume, frame ID, and moon.
FRAMES: tuple[tuple[str, str, str], ...] = (
    ('COISS_2025', 'N1536635106_1', 'MIMAS'),
    ('COISS_2110', 'W1864506016_1', 'MIMAS'),
    ('COISS_2014', 'N1501724087_1', 'TETHYS'),
    ('COISS_2017', 'N1512192126_1', 'TETHYS'),
    ('COISS_2112', 'N1870757128_1', 'TETHYS'),
    ('COISS_2022', 'N1525449606_1', 'DIONE'),
    ('COISS_2064', 'W1662192258_1', 'DIONE'),
    ('COISS_2098', 'W1818541016_1', 'DIONE'),
    ('COISS_2080', 'N1737189232_1', 'ENCELADUS'),
    ('COISS_2113', 'N1874761771_1', 'ENCELADUS'),
)

#: The filter of every frame.
FILTER = 'CL1+CL2'

#: The bands of ``cos(psi)``, brightest first, each from its first value (exclusive) to
#: its second (inclusive).
BANDS = ((0.7, 0.9), (0.4, 0.7))

#: A band is reported only when it has at least this many night-side pixels.
MIN_BAND_PIXELS = 30

#: The night side: solar incidence above this many degrees.
NIGHT_INCIDENCE_DEG = 95.0

#: The night side: emission below this many degrees.
MAX_EMISSION_DEG = 75.0

#: Sky pixels lie at least this many pixels from the moon.
SKY_CLEARANCE_PX = 12.0

#: The pointing search, in pixels on each axis.
SHIFT_SEARCH_PX = 30

#: A raw value at or above this share of full scale counts as saturated.
SATURATION_SHARE = 0.95

#: The irradiance table's rows and columns, as the renderer builds it.
PSI_COUNT = 91
PHI_COUNT = 180


@dataclass(frozen=True)
class BandResult:
    """The measured and simulated I/F in one band of ``cos(psi)``.

    Parameters:
        low: The band's lower bound of ``cos(psi)``, exclusive.
        high: The band's upper bound, inclusive.
        pixels: The number of night-side pixels in the band.
        measured: The mean measured I/F of the band, before the pointing shift.
        measured_shifted: The mean measured I/F after the pointing shift.
        error: The statistical error of the unshifted mean.
        model: The mean simulated I/F with the rings' shadow on Saturn.
        model_no_rings: The mean simulated I/F without it.
        raw_saturated: The share of the band's raw values, after the shift, at or above
            95 percent of full scale.
        snr: The unshifted mean over the sky noise.
    """

    low: float
    high: float
    pixels: int
    measured: float
    measured_shifted: float
    error: float
    model: float
    model_no_rings: float
    raw_saturated: float
    snr: float


def unit(vector: NDArrayFloatType) -> NDArrayFloatType:
    """The vector divided by its length.

    Parameters:
        vector: The vector.

    Returns:
        The unit vector.
    """
    return np.asarray(vector / np.linalg.norm(vector), dtype=np.float64)


def position(target: str, time: float, observer: str) -> NDArrayFloatType:
    """A target's position from an observer in J2000, corrected for light time.

    Parameters:
        target: The target's SPICE name.
        time: The TDB time in seconds.
        observer: The observer's SPICE name.

    Returns:
        The position in km.
    """
    return np.array(cspyce.spkpos(target, time, 'J2000', 'LT+S', observer)[0], dtype=np.float64)


def lit_body(name: str, phase_deg: float, camera: str) -> LitBody:
    """A body lit at one phase, with the photometry used by the simulator for the camera.

    Parameters:
        name: The body's name.
        phase_deg: The phase angle, in degrees.
        camera: The simulator's camera name.

    Returns:
        The lit body.
    """
    body = parse(Body, {'name': name, 'range_km': 1.0e6}, source='compare_frames')
    photometry = resolve_body_photometry(
        body,
        wavelength_nm=effective_wavelength_nm(camera, FILTER),
        methane_band=is_methane_band(camera, FILTER),
        instrument=camera,
        filter_name=FILTER,
    )
    return LitBody.lit(
        body,
        illumination_angle=0.0,
        phase_angle=phase_deg,
        photometry=photometry,
        km_per_pixel=1.0,
    )


def scene_ring_tau() -> RingTau | None:
    """The rings' optical depth as the simulator gives it for the committed ring scene.

    Returns:
        The optical depth at ring-plane radii in km and longitudes in radians, or None
        when the scene's ring system has no feature.
    """
    ring_scene = load_sim_scene(RING_SCENE)
    features = [
        {key: value for key, value in feature.items() if key != 'navigable'}
        for feature in ring_scene['ring_system']['features']
    ]
    saturn = {
        'name': 'SATURN',
        'center_v': 32.0,
        'center_u': 32.0,
        'range_km': 1.0e7,
        'navigable': False,
        'sub_observer_lat_deg': 20.0,
        'rotation_z': 180.0,
    }
    geometry = {'center_v': 32.0, 'center_u': 32.0, 'opening_deg_obs': 20.0, 'node_deg': 0.0}
    scene = parse_scene(
        {
            'instrument': 'coiss_nac',
            'size_v': 64,
            'size_u': 64,
            'random_seed': 1,
            'bodies': [saturn],
            'ring_system': {
                'planet': 'SATURN',
                'range_km': 1.0e7,
                'geometry': geometry,
                'features': features,
            },
        }
    )
    return _ring_tau(scene, RenderGrid((64, 64), 1), planet_name='SATURN')


def moon_in_planet_light(
    moon: str, time: float, camera: str, *, ring_tau: RingTau | None
) -> LitBody:
    """A moon lit by Saturn in the real geometry at a time.

    Parameters:
        moon: The moon's SPICE name.
        time: The TDB time in seconds.
        camera: The simulator's camera name.
        ring_tau: The rings' optical depth, or None to leave the rings' shadow out.

    Returns:
        The moon, at its phase to Saturn, with its planetshine set.
    """
    to_planet = position('SATURN', time, moon)
    to_observer = position('CASSINI', time, moon)
    sun = unit(position('SUN', time, moon))
    sun_from_planet = unit(position('SUN', time, 'SATURN'))
    beta = math.degrees(math.acos(float(sun_from_planet @ unit(-to_planet))))
    alpha_p = math.degrees(math.acos(float(unit(to_planet) @ unit(to_observer))))
    rotation = np.array(cspyce.pxform('J2000', 'IAU_SATURN', time), dtype=np.float64)
    semi_axes = table_semi_axes_km('SATURN')
    assert semi_axes is not None
    semi_a, semi_b, semi_c = semi_axes
    sky = planet_sky(
        PlanetSpheroid(
            to_planet_km=(float(to_planet[0]), float(to_planet[1]), float(to_planet[2])),
            node_axis=(float(rotation[0, 0]), float(rotation[0, 1]), float(rotation[0, 2])),
            plane_axis=(float(rotation[1, 0]), float(rotation[1, 1]), float(rotation[1, 2])),
            pole=(float(rotation[2, 0]), float(rotation[2, 1]), float(rotation[2, 2])),
            equatorial_km=math.sqrt(semi_b * semi_c),
            polar_km=semi_a,
        ),
        (float(sun[0]), float(sun[1]), float(sun[2])),
        reflectance=_planet_reflectance(lit_body('SATURN', beta, camera)),
        ring_tau=ring_tau,
    )
    center = unit(to_planet)
    tabulated = irradiance_table(
        sky.directions,
        sky.weights,
        center=(float(center[0]), float(center[1]), float(center[2])),
        psi_count=PSI_COUNT,
        phi_count=PHI_COUNT,
    )
    assert tabulated is not None
    table, irradiance = tabulated
    shine = Planetshine(
        light=PlanetLight(illumination_angle=0.0, phase_angle=alpha_p, planet_phase_angle=beta),
        irradiance=irradiance,
        table=table,
    )
    return replace(lit_body(moon, alpha_p, camera), planetshine=shine)


def night_model(body: LitBody, normals: NDArrayFloatType, mu: NDArrayFloatType) -> NDArrayFloatType:
    """The I/F of points in the planet's light, as the ellipsoid renderer draws them.

    Parameters:
        body: The moon, with its planetshine set.
        normals: The unit normals of the points in J2000, one row per point.
        mu: The emission cosine of each point.

    Returns:
        The I/F of each point.
    """
    shine = body.planetshine
    assert shine is not None
    # The table is in J2000 here, since the sampler was given J2000 directions.
    cos_i = shine.table.cosines(normals[:, 0], normals[:, 1], normals[:, 2])
    surge = body.opposition_surge
    intensity = shade_surface(
        cos_i,
        mu,
        law=body.photometry.law,
        phase_angle=math.radians(shine.light.phase_angle),
        minnaert_k=body.photometry.minnaert_k,
        surge_amplitude=0.0 if surge is None else value_or(surge.amplitude, 0.0),
        surge_width_deg=6.0 if surge is None else value_or(surge.width_deg, 6.0),
    )
    return planetshine_surface(intensity, body)


def best_shift(model: NDArrayFloatType, data: NDArrayFloatType) -> tuple[int, int]:
    """The pointing shift that best matches a model of the whole moon.

    Parameters:
        model: The model on a box around the moon.
        data: The background-subtracted data on the same box.

    Returns:
        The shift (dv, du) in pixels: the model moved by it matches the data best.
    """
    clipped = np.clip(data, None, max(float(model.max()), 1.0e-6))
    best: tuple[float, int, int] | None = None
    for dv in range(-SHIFT_SEARCH_PX, SHIFT_SEARCH_PX + 1):
        for du in range(-SHIFT_SEARCH_PX, SHIFT_SEARCH_PX + 1):
            score = float(np.sum(np.roll(model, (dv, du), axis=(0, 1)) * clipped))
            if best is None or score > best[0]:
                best = (score, dv, du)
    assert best is not None
    return best[1], best[2]


def measure(volume: str, frame_id: str, moon: str, *, ring_tau: RingTau | None) -> list[BandResult]:
    """Measure one frame and print its geometry and each band's result.

    Parameters:
        volume: The COISS_2xxx volume.
        frame_id: The frame ID, such as ``N1536635106_1``.
        moon: The moon's SPICE name.
        ring_tau: The rings' optical depth.

    Returns:
        The result of each band that has enough pixels.
    """
    holdings = os.environ['PDS3_HOLDINGS_DIR']
    camera = 'coiss_nac' if frame_id.startswith('N') else 'coiss_wac'
    calibrated = glob.glob(
        f'{holdings}/calibrated/COISS_2xxx/{volume}/data/*/{frame_id}_CALIB.IMG'
    )[0]
    obs = cassini_iss.from_file(calibrated)  # type: ignore[no-untyped-call]
    time = float(obs.midtime)
    body = moon_in_planet_light(moon, time, camera, ring_tau=ring_tau)
    body_no_rings = moon_in_planet_light(moon, time, camera, ring_tau=None)

    backplane = oops.Backplane(obs)
    mask = np.asarray(backplane.where_intercepted(moon).vals, dtype=bool)
    emission = np.asarray(backplane.emission_angle(moon).vals, dtype=np.float64)
    incidence = np.asarray(backplane.incidence_angle(moon).vals, dtype=np.float64)
    lat = np.asarray(backplane.latitude(moon, lat_type='centric').vals, dtype=np.float64)
    lon = np.asarray(
        backplane.longitude(moon, direction='east', reference='iau').vals, dtype=np.float64
    )
    rotation = np.array(cspyce.pxform('J2000', 'IAU_' + moon, time), dtype=np.float64)
    below_saturn = rotation @ position('SATURN', time, moon)
    sub_lon = math.atan2(below_saturn[1], below_saturn[0])
    sub_lat = math.asin(below_saturn[2] / np.linalg.norm(below_saturn))
    cos_psi = np.sin(lat) * math.sin(sub_lat) + np.cos(lat) * math.cos(sub_lat) * np.cos(
        lon - sub_lon
    )
    cos_psi = np.where(mask, cos_psi, -1.0)
    mu = np.where(mask, np.cos(emission), 0.0)
    # The unit normals of the moon's ellipsoid in its body-fixed frame, as the renderer
    # shades it: the radial direction of each point, divided by the squared semi-axis
    # along each axis.  table_semi_axes_km gives the scene's order (pole, x, y).
    # '@ rotation' below turns the normals into J2000.
    moon_axes = table_semi_axes_km(moon)
    assert moon_axes is not None
    pole_km, x_km, y_km = moon_axes
    gradient = np.stack(
        [
            np.cos(lat) * np.cos(lon) / x_km**2,
            np.cos(lat) * np.sin(lon) / y_km**2,
            np.sin(lat) / pole_km**2,
        ],
        -1,
    )
    normals_body = gradient / np.linalg.norm(gradient, axis=-1, keepdims=True)

    rows, columns = np.nonzero(mask)
    radius_px = math.sqrt(mask.sum() / math.pi)
    v0 = max(0, int(rows.min() - 2 * radius_px))
    v1 = min(mask.shape[0], int(rows.max() + 2 * radius_px))
    u0 = max(0, int(columns.min() - 2 * radius_px))
    u1 = min(mask.shape[1], int(columns.max() + 2 * radius_px))
    box = (slice(v0, v1), slice(u0, u1))
    image = np.asarray(obs.data, dtype=np.float64)
    sky = np.zeros_like(mask)
    sky[box] = ndimage.distance_transform_edt(~mask[box]) > SKY_CLEARANCE_PX
    background = float(np.median(image[sky]))
    noise = float(image[sky].std())
    data = image - background

    sun_phase = math.degrees(
        math.acos(float(unit(position('SUN', time, moon)) @ unit(position('CASSINI', time, moon))))
    )
    day_body = lit_body(moon, sun_phase, camera)
    day = effective_normal_albedo(day_body, phase_angle=math.radians(sun_phase)) * shade_surface(
        np.cos(incidence),
        mu,
        law=day_body.photometry.law,
        phase_angle=math.radians(sun_phase),
        minnaert_k=day_body.photometry.minnaert_k,
    )
    night = np.zeros_like(image)
    night[rows, columns] = night_model(
        body, normals_body[rows, columns] @ rotation, mu[rows, columns]
    )
    whole = np.where(mask, day + night, 0.0)
    dv, du = best_shift(whole[box], data[box])
    shifted = np.roll(data, (-dv, -du), axis=(0, 1))

    raw_path = glob.glob(f'{holdings}/volumes/COISS_2xxx/{volume}/data/*/{frame_id}.IMG')[0]
    raw_obs = cassini_iss.from_file(raw_path)  # type: ignore[no-untyped-call]
    raw = np.asarray(raw_obs.data)
    full_scale = 255 if raw.dtype == np.uint8 else 4095
    night_side = (
        mask
        & (incidence > math.radians(NIGHT_INCIDENCE_DEG))
        & (emission < math.radians(MAX_EMISSION_DEG))
    )
    shine = body.planetshine
    shine_no_rings = body_no_rings.planetshine
    assert shine is not None
    assert shine_no_rings is not None
    edge = SHIFT_SEARCH_PX in (abs(dv), abs(du))
    print(
        f'{moon} {frame_id} {camera} beta={shine.light.planet_phase_angle:.2f}'
        f' alpha_p={shine.light.phase_angle:.2f} phase={sun_phase:.2f}'
        f' facing_irradiance={shine.facing_irradiance:.5f}'
        f' ring_kept={shine.facing_irradiance / shine_no_rings.facing_irradiance:.4f}'
        f' law={body.photometry.law} shift=({dv},{du}) shift_at_edge={edge}'
        f' sky_noise={noise:.2e}'
    )
    results = []
    for low, high in BANDS:
        chosen = night_side & (cos_psi > low) & (cos_psi <= high)
        if chosen.sum() < MIN_BAND_PIXELS:
            print(f'  band ({low}, {high}]: {chosen.sum()} pixels, too few')
            continue
        band_rows, band_columns = np.nonzero(chosen)
        normals = normals_body[band_rows, band_columns] @ rotation
        band_mu = mu[band_rows, band_columns]
        raw_band = raw[np.roll(chosen, (dv, du), axis=(0, 1))]
        result = BandResult(
            low=low,
            high=high,
            pixels=int(chosen.sum()),
            measured=float(data[chosen].mean()),
            measured_shifted=float(shifted[chosen].mean()),
            error=float(data[chosen].std() / math.sqrt(chosen.sum())),
            model=float(night_model(body, normals, band_mu).mean()),
            model_no_rings=float(night_model(body_no_rings, normals, band_mu).mean()),
            raw_saturated=float(np.mean(raw_band >= SATURATION_SHARE * full_scale)),
            snr=float(data[chosen].mean() / noise),
        )
        results.append(result)
        print(
            f'  band ({low}, {high}]: n={result.pixels}'
            f' measured={result.measured:.4e}+-{result.error:.1e}'
            f' measured_shifted={result.measured_shifted:.4e}'
            f' model={result.model:.4e} model_no_rings={result.model_no_rings:.4e}'
            f' ratio_shifted={result.measured_shifted / result.model:.3f}'
            f' ratio={result.measured / result.model:.3f}'
            f' ratio_no_rings={result.measured_shifted / result.model_no_rings:.3f}'
            f' snr={result.snr:.1f} raw_saturated={result.raw_saturated:.3f}'
        )
    sys.stdout.flush()
    return results


def main(argv: list[str]) -> None:
    """Measure the frames given on the command line, or the comparison's ten frames.

    Parameters:
        argv: The command-line arguments after the program's name.
    """
    frames = [tuple(arg.split(',', 2)) for arg in argv] if argv else list(FRAMES)
    ring_tau = scene_ring_tau()
    ratios_by_band: dict[tuple[float, float], list[float]] = {}
    for volume, frame_id, moon in frames:
        for result in measure(volume, frame_id, moon, ring_tau=ring_tau):
            ratios_by_band.setdefault((result.low, result.high), []).append(
                result.measured_shifted / result.model
            )
    for (low, high), ratios in ratios_by_band.items():
        if ratios:
            print(
                f'band ({low}, {high}]: {len(ratios)} frames, measured over simulated I/F'
                f' after the shift: median {statistics.median(ratios):.3f},'
                f' range {min(ratios):.3f} to {max(ratios):.3f}'
            )


if __name__ == '__main__':
    main(sys.argv[1:])
