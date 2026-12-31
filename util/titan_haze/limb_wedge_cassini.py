"""Measure Titan's limb on calibrated Cassini ISS frames and on their simulated twins.

Usage::

    python util/titan_haze/limb_wedge_cassini.py --records <dir> [--passband-bins <n>]
        <frame> [<frame> ...]

Each ``<frame>`` is an image name such as ``W1561790952_1``.  Its navigation record,
``<frame>_metadata.json`` in the ``--records`` directory, gives the raw image's path and
the navigated offset.  Its calibrated product, the ``_CALIB.IMG`` file at the raw image's
volume path under the ``calibrated`` tree of the PDS3 holdings (``--pds3-holdings-root``,
by default ``PDS3_HOLDINGS_DIR``), is read in I/F, and its missing pixels, which hold the
camera's missing-data marker, are left out.

The real frame and its simulated twin, described below, are measured by the same code.
On each, the I/F is averaged in a wedge of plus or minus 10 deg about the sunward
direction, in radial bins of 0.25 px from Titan's center, and the bin radii are turned
into altitudes above the 2575 km solid radius at the frame's scale.  The measures are:

- the disc center: the I/F of the pixel that holds Titan's center;
- the sunward peak: the brightest bin of the sunward profile, and its altitude, which is
  negative where the peak lies on the disc;
- the half maximum: the altitude where the sunward profile, followed outward from its
  peak, falls to half the peak, interpolated linearly between the two bins around it;
- the anti-sunward peak: the brightest bin above the solid radius in the same wedge,
  turned to the anti-sunward side.

Each unavailable measure is null in ``--json``, with its reason under
``<measure>_refused``, and the frame's other measures are kept.  The disc center needs
Titan's center inside the frame and a valid pixel there.  The sunward measures need the
sunward wedge to reach into the frame.  The half maximum also needs a positive peak and a
sunward profile that falls to half its peak.  The anti-sunward peak needs the
anti-sunward wedge to reach above the solid radius.  A frame whose navigation record
lacks a navigated offset gets every real measure null, with that reason, and its twin is
measured as usual.

On the real frame, Titan's center is the center predicted by the navigator's Titan model
moved by the frame's navigated offset, and the sunward direction is the model's symmetry
axis, from the center toward the sub-solar point.  The twin is Titan alone, at the
frame's scale and phase, in its filter, rendered before the optics and the detector,
with the Sun toward ``+u``.  It is left out when the simulator does not model the haze in
the frame's filter.

With ``--passband-bins n`` the twin's haze is also rendered separately in ``n``
wavelength bins, each holding close to an equal share of the passband's solar-weighted
light, and their I/F is summed, each bin weighted by its share.  The simulator itself
averages the haze over the passband, so this summed twin is a comparison only.  A count
below 1 is refused, and so is a count that leaves a bin empty of light in a frame's
filter.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from filecache import FCPath

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))

from spindoctor.config import DEFAULT_CONFIG
from spindoctor.nav_model.titan_geometry import geometry_from_obs
from spindoctor.obs import ObsCassiniISS
from spindoctor.schema import parse
from spindoctor.sim.instruments.passbands import (
    Passband,
    solar_weighted_passband,
)
from spindoctor.sim.instruments.resolvers import resolve_frame_rad_per_px
from spindoctor.sim.render.bodies.titan_haze import (
    REFERENCE_ALTITUDE_KM,
    SCALE_HEIGHT_KM,
    TITAN_MEAN_RADIUS_KM,
    effective_titan_haze,
)
from spindoctor.sim.render.radiance.compose import compose_scene_radiance
from spindoctor.sim.render.settings import resolve_render_settings
from spindoctor.sim.render.stages import downsample_to_detector, new_sim_frame
from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.truth import Scene
from spindoctor.sim.scene.validate import validate_scene
from spindoctor.support.constants import PIXEL_CENTER_TO_CORNER_PX
from spindoctor.support.types import NDArrayFloatType

# The wedge's half width about the sunward direction, deg, and its radial bin, px.
WEDGE_HALF_WIDTH_DEG = 10.0
BIN_PX = 0.25

# How far above the solid radius the twin's frame reaches on each side of Titan, km.
TWIN_REACH_KM = 1500.0

# The sim instrument of each Cassini ISS camera, keyed by the camera in a navigation
# record.
SIM_INSTRUMENTS = {'NAC': 'coiss_nac', 'WAC': 'coiss_wac'}

# The name of the simulated body, and the Sun's direction in the twin, measured from the
# top of the frame toward +u: 90 deg puts the Sun toward +u.
_TWIN_BODY = 'HAZEMOON'
_TWIN_ILLUMINATION_DEG = 90.0
_TWIN_SEED = 7


class MeasurementRefusedError(ValueError):
    """Raised when the frame or the passband bins cannot support a measurement."""


@dataclass(frozen=True)
class LimbMeasures:
    """The limb measures of one frame, in I/F and km.

    Each measure is None when the frame cannot give it, and ``refused`` holds the reason.

    Parameters:
        disc_center: The I/F of the pixel that holds Titan's center.
        sunward_peak: The I/F of the brightest bin of the sunward profile.
        peak_altitude_km: The altitude of that bin's center above the solid radius; it is
            negative when the peak lies on the disc.
        half_max_km: The altitude outward of the peak where the sunward profile falls to
            half the peak.
        anti_sunward_peak: The I/F of the brightest bin above the solid radius of the
            anti-sunward profile.
        refused: The reason for each measure that is None, keyed by the measure's name.
    """

    disc_center: float | None
    sunward_peak: float | None
    peak_altitude_km: float | None
    half_max_km: float | None
    anti_sunward_peak: float | None
    refused: dict[str, str] = field(default_factory=dict)


# The names of the measures, in their order in LimbMeasures.
MEASURE_NAMES = (
    'disc_center',
    'sunward_peak',
    'peak_altitude_km',
    'half_max_km',
    'anti_sunward_peak',
)

# The reason every real measure is refused on a frame whose navigation record lacks an
# offset, since Titan's place in the frame is then unknown.
NO_OFFSET_REASON = 'the navigation record has no navigated offset'


@dataclass(frozen=True)
class FrameView:
    """A frame's I/F image and where Titan sits in it.

    Parameters:
        image: The I/F image, rows by columns; NaN pixels are left out of the profiles.
        center_vu: Titan's center, ``(v, u)`` in pixel corner coordinates.
        sunward_rad: The sunward direction in the image, measured from ``+u`` toward
            ``+v``, in radians.
        km_per_px: The image scale at Titan's center, km per pixel.
    """

    image: NDArrayFloatType
    center_vu: tuple[float, float]
    sunward_rad: float
    km_per_px: float


@dataclass(frozen=True)
class RealFrame:
    """A calibrated frame read for measurement, with the camera, filters, phase, and scale
    needed for its twin.

    Parameters:
        view: The frame's image and Titan's place in it, or None when the navigation
            record lacks an offset.
        camera: The Cassini ISS camera, ``'NAC'`` or ``'WAC'``.
        filters: The frame's two filter names.
        phase_deg: The phase angle at Titan's center, deg.
        km_per_px: The image scale at Titan's center, km per pixel.
    """

    view: FrameView | None
    camera: str
    filters: tuple[str, ...]
    phase_deg: float
    km_per_px: float


def radial_profile(
    view: FrameView, *, toward_rad: float, half_width_deg: float = WEDGE_HALF_WIDTH_DEG
) -> tuple[NDArrayFloatType, NDArrayFloatType]:
    """The mean I/F in radial bins of a wedge about one direction from Titan's center.

    A pixel is in the wedge when the direction from Titan's center to the pixel's center
    lies within ``half_width_deg`` of ``toward_rad``.  Pixels are binned by the distance
    from Titan's center to their centers, in bins of :data:`BIN_PX`, and empty bins are
    left out.

    Parameters:
        view: The image and Titan's place in it.
        toward_rad: The wedge's direction, measured from ``+u`` toward ``+v``, in radians.
        half_width_deg: The wedge's half width, deg; 10 deg (:data:`WEDGE_HALF_WIDTH_DEG`)
            by default.

    Returns:
        The altitude of each bin's center above the solid radius in km, rising outward,
        and the mean I/F of the bin.
    """
    v, u = np.indices(view.image.shape, dtype=np.float64)
    dv = v + PIXEL_CENTER_TO_CORNER_PX - view.center_vu[0]
    du = u + PIXEL_CENTER_TO_CORNER_PX - view.center_vu[1]
    angle_deg = np.degrees(np.arctan2(dv, du))
    off_axis_deg = (angle_deg - math.degrees(toward_rad) + 180.0) % 360.0 - 180.0
    selected = (np.abs(off_axis_deg) <= half_width_deg) & np.isfinite(view.image)
    bins = np.floor(np.hypot(dv, du)[selected] / BIN_PX).astype(np.int64)
    sums = np.bincount(bins, weights=view.image[selected])
    counts = np.bincount(bins)
    filled = counts > 0
    radius_px = (np.arange(len(sums))[filled] + 0.5) * BIN_PX
    altitude_km: NDArrayFloatType = radius_px * view.km_per_px - TITAN_MEAN_RADIUS_KM
    mean: NDArrayFloatType = sums[filled] / counts[filled]
    return altitude_km, mean


def half_max_altitude(altitude_km: NDArrayFloatType, profile: NDArrayFloatType) -> float:
    """The altitude outward of a profile's peak where it falls to half the peak.

    The altitude is interpolated linearly between the first bin outward of the peak at or
    below half the peak and the bin just inside it.  A bin exactly at half the peak gives
    its own altitude.

    Parameters:
        altitude_km: The bins' altitudes, rising outward.
        profile: The bins' mean I/F.

    Returns:
        The altitude in km.

    Raises:
        MeasurementRefusedError: If the peak is not positive, or if the profile ends
            before it falls to half its peak.
    """
    peak_index = int(np.argmax(profile))
    level = 0.5 * float(profile[peak_index])
    if level <= 0.0:
        raise MeasurementRefusedError('the sunward peak is not positive')
    below = np.nonzero(profile[peak_index + 1 :] <= level)[0]
    if len(below) == 0:
        raise MeasurementRefusedError(
            'the sunward profile ends before it falls to half its peak, at'
            f' {float(altitude_km[-1]):.1f} km'
        )
    j = peak_index + 1 + int(below[0])
    a0, a1 = float(altitude_km[j - 1]), float(altitude_km[j])
    p0, p1 = float(profile[j - 1]), float(profile[j])
    return a0 + (level - p0) * (a1 - a0) / (p1 - p0)


def measure_limb(view: FrameView) -> LimbMeasures:
    """Measure the limb of one frame, keeping every available measure.

    The disc center is refused when Titan's center lies outside the frame or its pixel is
    NaN.  The sunward peak and its altitude are refused when the sunward wedge misses the
    frame.  The half maximum is refused then too, and also when the peak is not positive
    or the profile ends before it falls to half the peak.  The
    anti-sunward peak is refused when the anti-sunward wedge misses the frame or ends
    inside the solid radius.

    Parameters:
        view: The image and Titan's place in it.

    Returns:
        The frame's limb measures, with the reason for each refused one.
    """
    refused: dict[str, str] = {}
    disc_center = _disc_center(view, refused)

    sunward_peak = peak_altitude_km = half_max_km = None
    altitude_km, profile = radial_profile(view, toward_rad=view.sunward_rad)
    if len(profile) == 0:
        for name in ('sunward_peak', 'peak_altitude_km', 'half_max_km'):
            refused[name] = 'the sunward wedge misses the frame'
    else:
        peak_index = int(np.argmax(profile))
        sunward_peak = float(profile[peak_index])
        peak_altitude_km = float(altitude_km[peak_index])
        try:
            half_max_km = half_max_altitude(altitude_km, profile)
        except MeasurementRefusedError as exc:
            refused['half_max_km'] = str(exc)

    anti_sunward_peak = None
    anti_altitude_km, anti_profile = radial_profile(view, toward_rad=view.sunward_rad + math.pi)
    above_limb = anti_profile[anti_altitude_km > 0.0]
    if len(anti_profile) == 0:
        refused['anti_sunward_peak'] = 'the anti-sunward wedge misses the frame'
    elif len(above_limb) == 0:
        refused['anti_sunward_peak'] = (
            'the anti-sunward wedge ends inside the solid radius, at'
            f' {float(anti_altitude_km[-1]):.1f} km'
        )
    else:
        anti_sunward_peak = float(above_limb.max())

    return LimbMeasures(
        disc_center=disc_center,
        sunward_peak=sunward_peak,
        peak_altitude_km=peak_altitude_km,
        half_max_km=half_max_km,
        anti_sunward_peak=anti_sunward_peak,
        refused=refused,
    )


def _disc_center(view: FrameView, refused: dict[str, str]) -> float | None:
    """The I/F of the pixel that holds Titan's center, or None with the reason in refused."""
    row = math.floor(view.center_vu[0])
    column = math.floor(view.center_vu[1])
    if not (0 <= row < view.image.shape[0] and 0 <= column < view.image.shape[1]):
        refused['disc_center'] = (
            f"Titan's center ({view.center_vu[0]:.1f}, {view.center_vu[1]:.1f}) lies outside"
            f' the {view.image.shape[0]} by {view.image.shape[1]} px frame'
        )
        return None
    value = float(view.image[row, column])
    if not math.isfinite(value):
        refused['disc_center'] = "the pixel at Titan's center is missing from the product"
        return None
    return value


def measure_real(real: RealFrame) -> LimbMeasures:
    """Measure a real frame's limb, or refuse every measure without a navigated offset.

    Parameters:
        real: The real frame.

    Returns:
        :func:`measure_limb` of the frame's view, or every measure None with
        :data:`NO_OFFSET_REASON` when the navigation record lacks an offset.
    """
    if real.view is None:
        return LimbMeasures(
            **dict.fromkeys(MEASURE_NAMES, None),
            refused=dict.fromkeys(MEASURE_NAMES, NO_OFFSET_REASON),
        )
    return measure_limb(real.view)


def calibrated_path(raw_image_path: str, holdings_root: str | Path | FCPath) -> FCPath:
    """The calibrated product of a raw Cassini ISS image in the PDS3 holdings.

    Parameters:
        raw_image_path: The raw image's path, with a ``volumes`` directory followed by the
            volume set, the volume, and the image's path within the volume.
        holdings_root: The root of the PDS3 holdings.

    Returns:
        The path of the ``_CALIB.IMG`` product under the holdings' ``calibrated`` tree.

    Raises:
        ValueError: If the path does not have a ``volumes`` directory.
    """
    parts = raw_image_path.split('/')
    within = parts[parts.index('volumes') + 1 :]
    within[-1] = within[-1].replace('.IMG', '_CALIB.IMG')
    return FCPath(holdings_root).joinpath('calibrated', *within)


def image_without_missing(data: NDArrayFloatType, marker: float) -> NDArrayFloatType:
    """A copy of a frame's I/F image with its missing pixels set to NaN.

    Parameters:
        data: The image as read.
        marker: The value carried by a missing pixel, 0 in a calibrated Cassini ISS
            product.  A NaN marker leaves the copy as read.

    Returns:
        The image in float64, with every pixel equal to ``marker`` set to NaN.
    """
    image = np.array(data, dtype=np.float64)
    image[image == marker] = np.nan
    return image


def read_real_frame(record_path: Path, holdings_root: str | Path | FCPath) -> RealFrame:
    """Read a frame's calibrated product and place Titan in it at the navigated pointing.

    Parameters:
        record_path: The frame's navigation record (``<frame>_metadata.json``).
        holdings_root: The root of the PDS3 holdings.

    Returns:
        The frame, with Titan's center at the model's predicted center moved by the
        record's offset, and the model's symmetry axis as the sunward direction.  A pixel
        holding the camera's missing-data marker (0 in a calibrated product) is NaN, so
        the profiles leave it out.  The view is None when the record lacks an offset.
    """
    record = json.loads(record_path.read_text())
    observation = record['observation']
    obs = ObsCassiniISS.from_file(calibrated_path(observation['image_path'], holdings_root))
    geometry = geometry_from_obs(obs, DEFAULT_CONFIG)
    view = None
    # A record whose navigation failed leaves the offset out, or null.
    offset = record.get('offset')
    if offset is not None:
        offset_v, offset_u = (float(x) for x in offset)
        margin_v, margin_u = geometry.extfov_margin_vu
        center_vu = (
            geometry.predicted_center_vu[0] + PIXEL_CENTER_TO_CORNER_PX - margin_v + offset_v,
            geometry.predicted_center_vu[1] + PIXEL_CENTER_TO_CORNER_PX - margin_u + offset_u,
        )
        view = FrameView(
            image=image_without_missing(obs.data, obs.inst_config.noise.marker()),
            center_vu=center_vu,
            sunward_rad=geometry.theta_rad,
            km_per_px=geometry.km_per_px,
        )
    return RealFrame(
        view=view,
        camera=str(observation['camera']),
        filters=geometry.filters,
        phase_deg=geometry.phase_deg,
        km_per_px=geometry.km_per_px,
    )


def sim_filter(filters: tuple[str, ...]) -> str | None:
    """The twin's ``detector.filter`` for a frame's two filters.

    Parameters:
        filters: The frame's filter names, such as ``('CL1', 'RED')``.

    Returns:
        The combination, such as ``'CL1+RED'``, or None for ``CL1`` with ``CL2``, since a
        scene without a filter renders the camera's clear combination.
    """
    if filters == ('CL1', 'CL2'):
        return None
    return '+'.join(filters)


def twin_scene(
    instrument: str, filter_name: str | None, phase_deg: float, km_per_px: float
) -> dict[str, Any]:
    """The scene of a frame's twin: Titan alone, at the frame's scale and phase.

    Titan sits at the center of a square frame that reaches 1500 km
    (:data:`TWIN_REACH_KM`) above the solid radius on each side, at a range that gives
    ``km_per_px`` on the sim camera.

    Parameters:
        instrument: The sim instrument.
        filter_name: The scene's ``detector.filter``, or None for the clear combination.
        phase_deg: The phase angle, deg.
        km_per_px: The image scale at Titan's center, km per pixel.

    Returns:
        The scene as a mapping.
    """
    size = 2 * math.ceil((TITAN_MEAN_RADIUS_KM + TWIN_REACH_KM) / km_per_px)
    scene: dict[str, Any] = {
        'schema_version': 2,
        'scene_name': 'titan_limb_twin',
        'instrument': instrument,
        'size_v': size,
        'size_u': size,
        'random_seed': _TWIN_SEED,
        'bodies': [
            {
                'name': _TWIN_BODY,
                'shape_model': 'ellipsoid',
                'center_v': size / 2,
                'center_u': size / 2,
                'range_km': km_per_px / resolve_frame_rad_per_px(instrument, 1),
                'semi_a_km': TITAN_MEAN_RADIUS_KM,
                'semi_b_km': TITAN_MEAN_RADIUS_KM,
                'semi_c_km': TITAN_MEAN_RADIUS_KM,
                'atmosphere': {'haze_model': 'titan'},
            }
        ],
        'sun': {'illumination_angle': _TWIN_ILLUMINATION_DEG, 'phase_angle': phase_deg},
        'offset_v': 0.0,
        'offset_u': 0.0,
        'offset_rotation_deg': 0.0,
    }
    if filter_name is not None:
        scene['detector'] = {'filter': filter_name}
    return scene


def render_signal(scene: dict[str, Any]) -> tuple[NDArrayFloatType, tuple[float, float]]:
    """Render a scene's I/F before the optics and the detector.

    Parameters:
        scene: The scene as a mapping.

    Returns:
        The I/F image and the twin body's center, ``(v, u)`` in pixel corner coordinates.

    Raises:
        SimSceneValidationError: If the scene is refused, as it is for a filter in which
            the simulator does not model Titan's haze.
    """
    validate_scene(scene, source=scene['scene_name'])
    typed = parse(Scene, scene, source=scene['scene_name'])
    settings = resolve_render_settings(typed, preview=False, camera_map=None)
    frame = new_sim_frame(settings=settings, scene=typed)
    compose_scene_radiance(frame)
    downsample_to_detector(frame)
    body = frame.truth['bodies'][_TWIN_BODY]
    return np.asarray(frame.signal, dtype=np.float64), (body['center_v'], body['center_u'])


def passband_bins(passband: Passband, count: int) -> list[tuple[float, Passband]]:
    """Split a passband into bins holding close to equal shares of its light.

    Each bin's edges fall on the passband table's wavelengths, so the shares are close to
    ``1 / count`` without being equal.

    Parameters:
        passband: The solar-weighted passband, its weights summing to 1.
        count: The number of bins.

    Returns:
        Each bin's share of the light and its passband, renormalized to sum to 1.

    Raises:
        MeasurementRefusedError: If ``count`` is below 1, or if a bin's share of the light
            is zero, as it is when ``count`` exceeds the light-carrying wavelengths of the
            passband table.
    """
    if count < 1:
        raise MeasurementRefusedError(f'the passband bin count {count} is below 1')
    cumulative = np.cumsum(passband.weight)
    edges = np.searchsorted(cumulative, np.linspace(0.0, 1.0, count + 1)[1:-1])
    out: list[tuple[float, Passband]] = []
    low = 0
    for edge in [*edges.tolist(), len(passband.weight)]:
        high = max(int(edge), low + 1)
        weight = passband.weight[low:high]
        share = float(weight.sum())
        if share <= 0.0:
            raise MeasurementRefusedError(
                f'{count} bins leave bin {len(out) + 1} of {passband.filter_name!r} empty'
            )
        out.append(
            (
                share,
                Passband(passband.filter_name, passband.wavelength_nm[low:high], weight / share),
            )
        )
        low = high
    return out


def summed_twin_signal(
    scene: dict[str, Any], bin_count: int
) -> tuple[NDArrayFloatType, tuple[float, float]]:
    """Render a twin's haze in wavelength bins and sum their I/F.

    Each bin's I/F is weighted by its share of the light.  Each bin's haze is the
    simulator's passband average over that bin alone, written into the scene in explicit
    keys.

    Parameters:
        scene: The twin's scene, its body taking ``haze_model: titan``.
        bin_count: The number of wavelength bins.

    Returns:
        The summed I/F image and the twin body's center, ``(v, u)`` in pixel corner
        coordinates.

    Raises:
        MeasurementRefusedError: If the bin count is below 1 or leaves a bin empty
            (:func:`passband_bins`).
    """
    detector = scene.get('detector', {})
    passband = solar_weighted_passband(scene['instrument'], detector.get('filter'))
    total = np.zeros((scene['size_v'], scene['size_u']), dtype=np.float64)
    center_vu = (0.0, 0.0)
    for share, sub_passband in passband_bins(passband, bin_count):
        haze = effective_titan_haze(sub_passband)
        binned = copy.deepcopy(scene)
        binned['bodies'][0]['atmosphere'] = {
            'scale_height_km': SCALE_HEIGHT_KM,
            'ref_altitude_km': REFERENCE_ALTITUDE_KM,
            'tau_ref': haze.tangent_depth,
            'g': haze.g,
            'g2': haze.g2,
            'g2_fraction': haze.g2_fraction,
            'albedo': haze.albedo,
        }
        signal, center_vu = render_signal(binned)
        total += share * signal
    return total, center_vu


def measure_twin(real: RealFrame, *, bin_count: int | None = None) -> LimbMeasures:
    """Render a frame's twin and measure its limb.

    Parameters:
        real: The real frame.
        bin_count: When set, the haze is rendered in this many wavelength bins and summed
            (:func:`summed_twin_signal`); when None, the simulator's passband average is
            rendered.

    Returns:
        The twin's limb measures.

    Raises:
        SimSceneValidationError: If the simulator does not model the haze in the frame's
            filter.
        MeasurementRefusedError: If the bin count is refused (:func:`passband_bins`).
    """
    scene = twin_scene(
        SIM_INSTRUMENTS[real.camera],
        sim_filter(real.filters),
        real.phase_deg,
        real.km_per_px,
    )
    if bin_count is None:
        signal, center_vu = render_signal(scene)
    else:
        signal, center_vu = summed_twin_signal(scene, bin_count)
    view = FrameView(
        image=signal,
        center_vu=center_vu,
        sunward_rad=math.atan2(
            -math.cos(math.radians(_TWIN_ILLUMINATION_DEG)),
            math.sin(math.radians(_TWIN_ILLUMINATION_DEG)),
        ),
        km_per_px=real.km_per_px,
    )
    return measure_limb(view)


def _value(value: float | None, spec: str) -> str:
    """One printed measure, or dashes for a refused one."""
    return '--' if value is None else format(value, spec)


def _row(label: str, measures: LimbMeasures | None) -> str:
    """One printed line of measures, or dashes when there are none."""
    if measures is None:
        return f'  {label:<10} --'
    return (
        f'  {label:<10} disc {_value(measures.disc_center, ".4f")}'
        f'  peak {_value(measures.sunward_peak, ".3f")}'
        f' at {_value(measures.peak_altitude_km, "7.1f")} km'
        f'  half max {_value(measures.half_max_km, "6.1f")} km'
        f'  anti-sunward {_value(measures.anti_sunward_peak, ".4f")}'
    )


def _measures_entry(measures: LimbMeasures) -> dict[str, float | str | None]:
    """A frame's measures as a JSON mapping.

    Each measure is under its name, None when refused, and each refused measure's reason
    is under ``<measure>_refused``.
    """
    values = asdict(measures)
    entry: dict[str, float | str | None] = {}
    for name in MEASURE_NAMES:
        entry[name] = values[name]
        if name in measures.refused:
            entry[f'{name}_refused'] = measures.refused[name]
    return entry


def _measure_into(entry: dict[str, Any], label: str, measure: Callable[[], LimbMeasures]) -> None:
    """Print and store one set of measures, or None and the reason for the refusal.

    Parameters:
        entry: The frame's entry, updated in place: ``entry[label]`` takes the measures,
            or None with the reason in ``entry[label + '_refused']``.
        label: The key of the measures: ``'real'``, ``'twin'``, or ``'summed_twin'``.
        measure: Makes the measures.
    """
    try:
        measures = measure()
    except (MeasurementRefusedError, SimSceneValidationError) as exc:
        entry[label] = None
        entry[f'{label}_refused'] = str(exc)
        print(_row(label, None))
        print(f'  {label} refused: {exc}')
        return
    entry[label] = _measures_entry(measures)
    print(_row(label, measures))
    for name, reason in measures.refused.items():
        print(f'  {label} {name} refused: {reason}')


def main(argv: list[str] | None = None) -> int:
    """Measure each frame given on the command line and its twin, and print the measures.

    Parameters:
        argv: The command-line arguments; ``sys.argv[1:]`` when None.

    Returns:
        The exit status, 0.
    """
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('frames', nargs='+', help='image names such as W1561790952_1')
    parser.add_argument(
        '--records',
        type=Path,
        required=True,
        help="the directory of the frames' navigation records (<frame>_metadata.json)",
    )
    parser.add_argument(
        '--pds3-holdings-root',
        default=os.environ.get('PDS3_HOLDINGS_DIR'),
        help='the root of the PDS3 holdings (default: $PDS3_HOLDINGS_DIR)',
    )
    parser.add_argument(
        '--passband-bins',
        type=int,
        default=None,
        help=(
            "also render the twin's haze in this many wavelength bins, one render per bin,"
            ' and measure their sum'
        ),
    )
    parser.add_argument('--json', type=Path, default=None, help='also write the measures here')
    args = parser.parse_args(argv)
    if args.pds3_holdings_root is None:
        parser.error('set --pds3-holdings-root or PDS3_HOLDINGS_DIR')
    if args.passband_bins is not None and args.passband_bins < 1:
        parser.error(f'--passband-bins {args.passband_bins} is below 1')

    results = []
    for frame in args.frames:
        real = read_real_frame(args.records / f'{frame}_metadata.json', args.pds3_holdings_root)
        entry: dict[str, Any] = {
            'frame': frame,
            'filters': '+'.join(real.filters),
            'phase_deg': real.phase_deg,
            'km_per_px': real.km_per_px,
        }
        print(
            f'{frame} {entry["filters"]} phase {real.phase_deg:.2f} deg, {real.km_per_px:.3f} km/px'
        )
        _measure_into(entry, 'real', partial(measure_real, real))
        _measure_into(entry, 'twin', partial(measure_twin, real))
        if args.passband_bins is not None and entry['twin'] is not None:
            _measure_into(
                entry,
                'summed_twin',
                partial(measure_twin, real, bin_count=args.passband_bins),
            )
        results.append(entry)

    if args.json is not None:
        args.json.write_text(json.dumps(results, indent=1, allow_nan=False) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
