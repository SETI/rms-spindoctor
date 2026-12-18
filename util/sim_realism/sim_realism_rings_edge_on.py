"""Measure the line an edge-on ring makes in six real Cassini frames and in their twins.

A ring seen almost edge-on is a thin bright line across the frame.  Three numbers
describe its brightness: the peak I/F across the line, the full width at half maximum
(FWHM), and ``Z``, the cross-line integral of the I/F in km, the equivalent photometric
thickness of the rings.  ``Z`` does not depend on the camera's point-spread function,
because the PSF moves light along the cross-line axis without changing its sum.

The program reads each of the six frames of :data:`FRAME_IDS`, straightens the ring line
and takes the median of its cross-line profile over bins along the line.  In each bin
it fits the background from the profile's wings, then measures the peak, the FWHM, and
``Z`` of the net profile.  The tool then builds a scene with the frame's camera, range,
plate scale, signed opening angle, Sun direction, phase angle, and rings, renders it
through the camera's optics without noise at the longest exposure that does not clip it
(:func:`render_resolved`), and runs the same measurement on the
rendered image.  The record holds both sets of numbers and the simulated-to-real ratios.

The twin's ring center is Saturn's pixel for a pinhole camera of the frame's pointing,
range, and plate scale (:func:`pinhole_uv`).  The twin is then drawn in the perspective view
that the renderer uses.  Each pixel of the twin's line maps to a ring-plane radius through
the intersection of its line of sight with the ring plane (:func:`scene_line`).  The real
line maps through the frame's own geometry.  The two lines are compared over the radii that
the real line covers, on the real line's ansa, and not at the same pixel positions.  The
record gives the distance of the pinhole center from the frame's own distorted prediction
as ``pinhole_offset_px``.

The record also gives the ring-plane radius range that the line covers in each frame and
the ring feature that its brightest bin falls on, to tell a reader which ring a frame
measures.  A feature is named by the nearest of the five catalog rings of
:data:`RING_CATALOG`, with the distance from the ring's edges in km.

The measurement uses fixed windows in pixels.  The peak is the largest value within
:data:`PEAK_WINDOW_PX` of the line's predicted position.  The background is the median of
the samples from :data:`PEAK_WINDOW_PX` to :data:`WING_PX` away from the peak.  ``Z`` sums
the net profile within :data:`PEAK_WINDOW_PX` of the peak.  The windows are fixed in
pixels so that the real and the simulated frame of each pair are measured the same way.

Usage::

    python -m util.sim_realism.sim_realism_rings_edge_on [--out RECORD.json]

The program measures the six frames and then the held-out frames that
:mod:`util.sim_realism.sim_realism_rings_edge_on_heldout` chose from the PDS3 geometry
tables.  The held-out frames are not the six and lie in other observation sequences.  The
record's ``band`` is the range of the simulated-to-real ratios of ``Z`` and of the peak over
the held-out frames that gave a ratio.  The six frames are compared with it and not
used to set it.

The program writes ``util/sim_realism/realism_results/rings_edge_on.json`` unless
``--out`` gives another path.  It reads the calibrated frames from ``PDS3_HOLDINGS_DIR``
and the SPICE kernels that the navigator uses.  It renders one scene for each frame.  Run
it from the root of a checkout.  With ``--table`` it prints the record as the tables of
the developer guide and does not measure.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import oops
from filecache import FCPath
from oops.backplane import Backplane
from util.sim_realism.sim_realism_report import require_code_provenance
from util.sim_realism.sim_realism_rings_edge_on_heldout import (
    held_out_band,
    held_out_ids,
    ratio_tables,
)
from util.sim_realism.sim_realism_rings_edge_on_profile import (
    MIN_BIN_WIDTH_PX,
    MIN_SNR,
    PEAK_WINDOW_PX,
    RING_CATALOG,
    WING_PX,
    LineGeometry,
    LineSummary,
    NoUsableProfileError,
    chord,
    main_ring_extent_km,
    measure_line,
    summarize_bins,
)

from spindoctor.obs.obs_inst_cassini_iss import ObsCassiniISS
from spindoctor.sim.instruments.resolvers import (
    binning_for_frame_size,
    canonical_filter,
    cataloged_filters,
)
from spindoctor.sim.render.detector.params import calibration_map
from spindoctor.sim.render.driver import render_scene
from spindoctor.sim.render.rings.shadows import RingSun, ring_frame, ring_sun, sun_direction
from spindoctor.sim.render.settings import resolve_render_settings
from spindoctor.sim.scene.fields import body_albedo_row
from spindoctor.sim.scene.validate import parse_scene
from spindoctor.sim.shared.albedo import minnaert_curve_albedo
from spindoctor.sim.shared.ring_projection import RingProjection
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType

__all__ = [
    'FRAME_IDS',
    'F_RING_THICKNESS_KM',
    'RealFrame',
    'build_scene',
    'measure_frame',
    'pinhole_uv',
    'read_real_frame',
    'render_resolved',
    'saturn_normal_albedo',
    'scene_line',
    'scene_sun',
    'summarize_real_frame',
]

# The six frames measured first, the observer within 0.006 degrees of the ring plane.
# Four are distant NAC frames at phase 112 to 113, one is a close NAC frame at phase
# 175, and one is a WAC frame at phase 175.
FRAME_IDS = (
    'N1517573902_1',
    'N1517519449_1',
    'N1517518204_1',
    'N1517574799_1',
    'N1635781254_1',
    'W1635782096_1',
)

# The F ring's vertical height, in km: H = 21 +/- 4 km, the physically thick ribbon that
# Poulet et al. (2000, Icarus 145, 147-165, abstract and section IV) fit to the 1995
# ring-plane crossing observations.  The F ring is also dusty.
F_RING_THICKNESS_KM = 21.0

# The ring-plane radii, in km, at which a frame's predicted line is sampled.
_RADIUS_SCAN_KM = (60000.0, 141000.0, 200)
# The exposure multipliers at which a twin is rendered, the smallest first.  A calibrated
# frame is quantized to whole detector counts.  One count is a large step of I/F at
# a short exposure.  A line fainter than half a count renders as the sky floor, so the
# twin is rendered at the longest exposure that does not clip the line.  I/F does not
# depend on the exposure.  A render whose brightest value falls below _CLIPPED_FRACTION
# of the brightest value of the previous exposure is clipped by the detector's full well.
_EXPOSURE_SCALES = (1.0, 8.0, 64.0, 512.0, 4096.0)
_CLIPPED_FRACTION = 0.8
# The shorter exposures at which a line is rendered when it clips at the frame's own exposure.
_SHORTER_EXPOSURE_SCALES = (0.125, 0.015625, 0.001953125)
# Saturn's equatorial and polar radii, in km, for a frame that has the planet in view.
_SATURN_EQUATORIAL_KM = 60268.0
_SATURN_POLAR_KM = 54364.0

# The calibrated release from which the frames are read.  The holdings carry three
# calibrations of each frame.  They differ by several percent in I/F.
_CALIBRATED_RELEASE = 'COISS_2xxx_v2'

_RESULTS_ROOT = FCPath(Path(__file__).parent) / 'realism_results'
DEFAULT_RECORD = _RESULTS_ROOT / 'rings_edge_on.json'


@dataclass(frozen=True)
class RealFrame:
    """A real frame, with the geometry of its ring line and of its camera.

    Parameters:
        frame_id: The image ID, such as ``N1517573902_1``.
        obs: The observation of the calibrated frame.
        image: The frame in I/F.
        line: Where the ring line lies in the frame.
        range_km: The distance to Saturn.
        km_per_px: The plate scale at that distance.
        obs_elev_deg: The observer's signed elevation above the ring plane.
        sun_elev_deg: The Sun's signed elevation above the ring plane.
        sun_ring: The unit direction toward the Sun from Saturn, in the ring frame: the
            components along the ascending node, along the in-plane direction at longitude 90
            degrees, and along the ring pole.
        phase_deg: The phase angle at Saturn.
        node_deg: The sky position angle of the line of nodes.
        saturn_uv: The pixel of Saturn's center from the frame's distorted prediction.  It can
            lie far outside the frame, where the distortion model is not valid.
        pinhole_uv: The pixel of Saturn's center for a pinhole camera of the frame's pointing,
            range, and plate scale.  The camera's optical axis passes through the frame's
            center.  The twin's ring center lies here.
        ansa_side: ``+1`` when the line lies on the ansa at positive along-line coordinates
            of a twin's line.  It is ``-1`` for the other ansa.  The twin's line runs along the
            line of nodes.
        radius_in_frame_km: The smallest and largest ring radius that the predicted
            line reaches in the frame.
        filter_name: The filter pair that the camera's catalog knows, or None.
    """

    frame_id: str
    obs: Any
    image: NDArrayFloatType
    line: LineGeometry
    range_km: float
    km_per_px: float
    obs_elev_deg: float
    sun_elev_deg: float
    sun_ring: tuple[float, float, float]
    phase_deg: float
    node_deg: float
    saturn_uv: tuple[float, float]
    pinhole_uv: tuple[float, float]
    ansa_side: float
    radius_in_frame_km: tuple[float, float]
    filter_name: str | None


def _find_calibrated(frame_id: str) -> FCPath:
    """Return the path of a frame's calibrated product in the PDS3 holdings.

    The holdings keep each volume's frames in directories named for the first and last
    spacecraft clock count that they cover.  The search lists only the directories whose
    range holds the frame's clock count.

    Parameters:
        frame_id: The image ID, whose digits after the instrument letter are the clock
            count.

    Returns:
        The product's path.

    Raises:
        FileNotFoundError: When no directory holds the product.
    """
    count = int(frame_id[1:11])
    holdings = FCPath(os.environ['PDS3_HOLDINGS_DIR'])
    for directory in holdings.glob(f'calibrated/{_CALIBRATED_RELEASE}/COISS_2*/data/*'):
        first, _, last = directory.name.partition('_')
        if first.isdigit() and last.isdigit() and int(first) <= count <= int(last):
            product = directory / f'{frame_id}_CALIB.IMG'
            if product.exists():
                return product
    raise FileNotFoundError(f'no calibrated product of {frame_id} under PDS3_HOLDINGS_DIR')


def _px_outside_frame(branches: list[NDArrayFloatType], shape: tuple[int, int]) -> float:
    """Return how far, in pixels, a polyline of ``(u, v)`` points passes from the frame.

    Parameters:
        branches: Each branch is an ``(n, 2)`` array of points, in order along the line.
        shape: The frame's ``(nv, nu)``.

    Returns:
        The smallest distance from the frame's pixels to any point of the polylines, 0 when
        one crosses the frame, or infinity when no point is finite.
    """
    nv, nu = shape
    best = math.inf
    fractions = np.linspace(0.0, 1.0, 65)[:, None]
    for branch in branches:
        for first, second in itertools.pairwise(branch):
            points = first + fractions * (second - first)
            points = points[np.isfinite(points).all(axis=1)]
            if len(points) == 0:
                continue
            dx = np.maximum(np.maximum(-points[:, 0], points[:, 0] - (nu - 1)), 0.0)
            dy = np.maximum(np.maximum(-points[:, 1], points[:, 1] - (nv - 1)), 0.0)
            best = min(best, float(np.hypot(dx, dy).min()))
    return best


def _px_on_main_rings(s_range: tuple[float, float], radius_of_s: Callable[[float], float]) -> int:
    """Count the whole along-line coordinates whose radius lies in the main rings."""
    low, high = main_ring_extent_km()
    return sum(
        1
        for s in range(int(s_range[0]), int(s_range[1]) + 1)
        if low <= radius_of_s(float(s)) <= high
    )


def pinhole_uv(obs: Any, direction: NDArrayFloatType) -> tuple[float, float]:
    """Return the pixel where a pinhole camera of the frame's pointing sees a direction.

    The camera has the frame's pointing, its plate scale, and zero distortion.  Its optical
    axis passes through the frame's center.  The camera's tangent coordinates of the
    direction, measured from those of the frame's center pixel, divide by the plate scale
    of each axis to give the pixel offset from the frame's center.

    Parameters:
        obs: The observation of the frame.
        direction: A J2000 direction from the camera.  It need not be a unit vector.

    Returns:
        The pixel ``(u, v)``.  It can lie far outside the frame.
    """
    nv, nu = obs.data.shape
    rotation = np.asarray(
        oops.Frame.as_frame(obs.frame).wrt('J2000').transform_at_time(obs.midtime).matrix.vals,
        float,
    ).reshape(3, 3)
    camera = rotation @ np.asarray(direction, float)
    scale_u, scale_v = np.asarray(obs.fov.uv_scale.vals, float).ravel()
    tan_u0, tan_v0 = np.asarray(obs.fov.xy_from_uv((nu / 2, nv / 2)).vals, float).ravel()
    return (
        float(nu / 2 + (camera[0] / camera[2] - tan_u0) / scale_u),
        float(nv / 2 + (camera[1] / camera[2] - tan_v0) / scale_v),
    )


def _line_of_nodes_deg(obs: Any, observer_unit: NDArrayFloatType, pole: NDArrayFloatType) -> float:
    """Return the position angle of the ring plane's line of nodes in the twin's pinhole camera.

    The twin places Saturn by the pinhole projection, so the direction is measured by it too.
    """
    away = -(observer_unit - (observer_unit @ pole) * pole)
    node_axis = np.cross(away / np.linalg.norm(away), pole)
    step = 1e-3
    plus = np.asarray(pinhole_uv(obs, -observer_unit + step * node_axis))
    minus = np.asarray(pinhole_uv(obs, -observer_unit - step * node_axis))
    du, dv = plus - minus
    return math.degrees(math.atan2(-dv, du)) % 360


def _one_ansa(near: NDArrayBoolType, sides: NDArrayFloatType) -> NDArrayBoolType:
    """Keep the points of the ansa that has more of them in the window.

    The twin's line is one ansa, so the real line with which it is compared is one ansa too.

    Parameters:
        near: Whether each point of the predicted line falls in the window about the frame.
        sides: ``+1`` or ``-1`` for the ansa that each point belongs to.

    Returns:
        ``near``, with the points of the less populated ansa removed.
    """
    positive = int(np.count_nonzero(near & (sides > 0)))
    negative = int(np.count_nonzero(near & (sides < 0)))
    keep = sides > 0 if positive >= negative else sides < 0
    result: NDArrayBoolType = near & keep
    return result


def read_real_frame(frame_id: str) -> RealFrame:
    """Read a calibrated frame and find its ring line from the frame's own geometry.

    The ring line is the projection of the ring plane's two ansae: the points of the
    plane that the line of sight grazes, at the radii of :data:`_RADIUS_SCAN_KM`.  The
    line's direction is the principal axis of those points that fall in the frame.

    Parameters:
        frame_id: The image ID.

    Returns:
        The frame and its geometry.

    Raises:
        FileNotFoundError: When the frame's calibrated image is not in the holdings.
        KeyError: When ``PDS3_HOLDINGS_DIR`` is not set.
        RuntimeError: When fewer than two points of the predicted line fall in the frame, or
            when the line crosses fewer than :data:`MIN_BIN_WIDTH_PX` pixels of the main
            rings.  The message gives the reason.
    """
    path = _find_calibrated(frame_id)
    obs: Any = ObsCassiniISS.from_file(path)
    image = np.asarray(obs.data, float)
    nv, nu = image.shape
    time = obs.midtime
    saturn = oops.Path.as_path('SATURN')
    observer = np.asarray(
        oops.Path.as_path(obs.path).wrt(saturn, 'J2000').event_at_time(time).pos.vals, float
    ).ravel()
    pole = np.asarray(
        oops.Frame.as_frame('IAU_SATURN').wrt('J2000').transform_at_time(time).matrix.vals, float
    ).reshape(3, 3)[2]
    focal = 1.0 / float(np.asarray(obs.fov.uv_scale.vals)[0])
    range_km = float(np.linalg.norm(observer))
    km_per_px = range_km / focal
    unit = observer / range_km
    node = _line_of_nodes_deg(obs, unit, pole)
    in_plane = observer - (observer @ pole) * pole
    distance = float(np.linalg.norm(in_plane))
    saturn_direction = -observer
    sun = np.asarray(
        oops.Path.as_path('SUN').wrt(saturn, 'J2000').event_at_time(time).pos.vals, float
    ).ravel()
    sun_unit = sun / np.linalg.norm(sun)
    node_axis = np.cross(-in_plane / np.linalg.norm(in_plane), pole)
    sun_ring = (
        float(sun_unit @ node_axis),
        float(sun_unit @ np.cross(pole, node_axis)),
        float(sun_unit @ pole),
    )

    toward = -in_plane / distance
    across = np.cross(pole, toward)
    points = []
    for sign in (1, -1):
        for radius in np.linspace(*_RADIUS_SCAN_KM):
            alpha = math.asin(radius / distance)
            direction = math.cos(alpha) * toward + sign * math.sin(alpha) * across
            target = in_plane + distance * math.cos(alpha) * direction
            d = target - observer
            ra, dec = math.atan2(d[1], d[0]), math.asin(d[2] / np.linalg.norm(d))
            u, v = np.asarray(obs.uv_from_ra_and_dec(ra, dec).vals, float).ravel()
            points.append((u, v, radius, float(sign)))
    pts = np.array(points)
    reach = (pts[:, 0] >= 0) & (pts[:, 0] < nu) & (pts[:, 1] > -200) & (pts[:, 1] < nv + 200)
    near = (pts[:, 0] >= -80) & (pts[:, 0] < nu + 80) & (pts[:, 1] >= -80) & (pts[:, 1] < nv + 80)
    near = _one_ansa(near, pts[:, 3])
    if near.any():
        reach &= pts[:, 3] == pts[near, 3][0]
    if reach.sum() < 2 or near.sum() < 2:
        outside = _px_outside_frame(
            [pts[: len(pts) // 2, :2], pts[len(pts) // 2 :, :2]], image.shape
        )
        if outside > 0:
            raise RuntimeError(
                f'{frame_id}: the predicted ring line passes {outside:.0f} px outside the frame'
            )
        raise RuntimeError(f'{frame_id}: the predicted ring line crosses the frame between samples')
    cen = pts[near, :2].mean(axis=0)
    direction_uv = np.linalg.svd(pts[near, :2] - cen)[2][0]
    along = (pts[near, :2] - cen) @ direction_uv
    order = np.argsort(along)
    along, radii = along[order], pts[near, 2][order]
    center = (float(cen[0]), float(cen[1]))
    unit_dir = (float(direction_uv[0]), float(direction_uv[1]))
    s_range = chord(center, unit_dir, (nv, nu))

    def radius_of_s(s: float) -> float:
        """Return the ring radius at an along-line coordinate, or NaN outside the line."""
        if not along[0] <= s <= along[-1]:
            return math.nan
        return float(np.interp(s, along, radii))

    ring_low, ring_high = main_ring_extent_km()
    on_rings = _px_on_main_rings(s_range, radius_of_s)
    if on_rings < MIN_BIN_WIDTH_PX:
        raise RuntimeError(
            f'{frame_id}: the ring line crosses {on_rings} px of the main rings '
            f'(radii {ring_low:.0f} to {ring_high:.0f} km) in the frame'
        )
    # The twin's line runs along the line of nodes.  Radius grows away from the ring center
    # on both of its sides.  The real line's ansa is the side toward which the radius of
    # the real line grows along the twin's direction.
    growing = 1.0 if radii[-1] > radii[0] else -1.0
    node_rad = math.radians(node)
    toward_larger = growing * (math.cos(node_rad) * unit_dir[0] - math.sin(node_rad) * unit_dir[1])
    ansa_side = 1.0 if toward_larger > 0 else -1.0

    bp = Backplane(obs)
    emission = bp.ring_center_emission_angle('saturn:ring', pole='north')
    incidence = bp.ring_center_incidence_angle('saturn:ring', pole='north')
    phase = bp.center_phase_angle('saturn')
    instrument = 'coiss_calib_wac' if frame_id.startswith('W') else 'coiss_calib_nac'
    filters = f'{obs.filter1}+{obs.filter2}'
    cataloged = canonical_filter(instrument, filters) in cataloged_filters(instrument)
    sat_uv = np.asarray(obs.uv_from_path('SATURN').vals, float).ravel()
    return RealFrame(
        frame_id=frame_id,
        obs=obs,
        image=image,
        line=LineGeometry(center, unit_dir, s_range, radius_of_s, km_per_px),
        range_km=range_km,
        km_per_px=km_per_px,
        obs_elev_deg=90 - math.degrees(float(np.asarray(emission.vals).ravel()[0])),
        sun_elev_deg=90 - math.degrees(float(np.asarray(incidence.vals).ravel()[0])),
        sun_ring=sun_ring,
        phase_deg=math.degrees(float(np.asarray(phase.vals).ravel()[0])),
        node_deg=node,
        saturn_uv=(float(sat_uv[0]), float(sat_uv[1])),
        pinhole_uv=pinhole_uv(obs, saturn_direction),
        ansa_side=ansa_side,
        radius_in_frame_km=(float(pts[reach, 2].min()), float(pts[reach, 2].max())),
        filter_name=filters if cataloged else None,
    )


def _scene_sun(frame: RealFrame) -> tuple[float, float]:
    """Return the scene's Sun angles for the real Sun direction in the ring frame.

    The scene states the Sun by its image-plane direction and its phase angle.  The real
    Sun's components along the ring frame's axes give its direction in the scene's camera
    frame, and so those two angles.  The Sun then has the real elevation above the ring
    plane and the real longitude from the ascending node.

    Parameters:
        frame: The real frame.

    Returns:
        ``(illumination_angle, phase_angle)`` in degrees, the angle in [0, 360).
    """
    axes = ring_frame(RingProjection(frame.obs_elev_deg, frame.node_deg))
    x, y, z = frame.sun_ring
    p, q, w = (x * axes.node_axis[i] + y * axes.plane_axis[i] + z * axes.pole[i] for i in range(3))
    return (
        math.degrees(math.atan2(p, q)) % 360.0,
        math.degrees(math.atan2(math.hypot(p, q), w)),
    )


def saturn_normal_albedo(phase_deg: float) -> float | None:
    """Return the normal albedo that the twin states for Saturn at a phase, or None.

    Inside the phase range covered by the frames of Saturn's measured Minnaert curve, the
    twin does not state an albedo, so the renderer draws the disc and the planetshine with
    the curve.  Outside that range the renderer refuses a disc without an albedo, so the
    twin states the curve's coefficient at the nearest end of the measured range.  The
    range and the coefficient are read from Saturn's row of the albedo table.

    Parameters:
        phase_deg: The scene's phase angle, in degrees.

    Returns:
        None inside the measured range, else the coefficient at its nearest end.
    """
    entry = body_albedo_row('SATURN')
    curve = None if entry is None else entry.minnaert_curve
    if curve is None:
        raise ValueError("Saturn's row of the albedo table has no measured Minnaert curve")
    low, high = curve.measured_phase_min_deg, curve.measured_phase_max_deg
    if low <= phase_deg <= high:
        return None
    # This holds the nearest measured value: no frame below the range was taken, and none
    # above it has a usable lit pixel, so the curve is not extended past its frames.  The
    # coefficient climbs steeply toward the forward-scattering end, and an extension of
    # that climb would be a value that no frame supports.
    end = low if phase_deg < low else high
    return minnaert_curve_albedo(curve, math.radians(end), name='SATURN')


def build_scene(frame: RealFrame) -> dict[str, Any]:
    """Build the scene that matches a real frame's camera, geometry, and rings.

    The scene has the frame's camera and exposure, range and plate scale, signed
    opening angle, the Sun's direction and phase angle, and the catalog rings that the
    predicted line crosses and the rings whose arms pass within the profile's wings of the
    line's far end.  The F ring has a vertical extent.  The line crosses it along the
    whole line out to its outer edge.  A frame whose radius range stops short of the F ring
    has it as well.  An orbit's ``a_px`` is the ring's inner edge.  Its
    ``width_px`` runs outward from there.  The detector's filter is the frame's own.  The
    camera's catalog gives the scene's signal scale for that filter.  Saturn is
    always drawn, because it lights the rings and its shadow falls on them.  It takes its
    measured photometry, with the albedo of :func:`saturn_normal_albedo`.  The ring center
    is Saturn's pixel for a pinhole camera of the frame's pointing, range, and plate scale
    (:func:`pinhole_uv`).  The renderer draws the rings
    through such a camera.  The frame's own prediction of that pixel includes a distortion
    model that is not valid far outside the frame.  The Sun's direction is the real one, read
    from the frame.  A line that the real Sun puts partly in Saturn's shadow is partly in
    shadow in the twin.  The scene's pointing is the prediction.  The
    F ring is dusty and has the thickness :data:`F_RING_THICKNESS_KM`.  Every other ring
    leaves its thickness unset and takes the renderer's default photometry.

    Parameters:
        frame: The real frame.

    Returns:
        The scene, as the mapping that :func:`render_scene` takes.
    """
    nv, nu = frame.image.shape
    kpp = frame.km_per_px
    illumination, phase = _scene_sun(frame)
    center_u, center_v = frame.pinhole_uv
    low, high = frame.radius_in_frame_km
    sin_obs = math.sin(math.radians(frame.obs_elev_deg))
    features = []
    for name, (center_km, width_km, tau) in RING_CATALOG.items():
        inner = center_km - width_km / 2
        if inner + width_km < low:
            continue
        # A ring with a vertical extent lies along the whole line out to its outer edge.
        # The frame's radius range may stop short of it.  A ring beyond the range has arms
        # that lie across the line's far end, at least sqrt(inner^2 - high^2) * sin(b) from
        # the line.  The ring is kept where that distance is within the profile's wings.
        if inner > high and name != 'F_RING':
            arm_offset_px = math.sqrt(inner**2 - high**2) * abs(sin_obs) / kpp
            if arm_offset_px > WING_PX:
                continue
        feature: dict[str, Any] = {
            'name': name,
            'kind': 'ringlet',
            'tau': tau,
            'width_px': width_km / kpp,
            'orbit': {
                'a_px': inner / kpp,
                'ae_px': 0.0,
                'long_peri_deg': 0.0,
                'rate_peri_deg_per_day': 0.0,
            },
        }
        if name == 'F_RING':
            feature['dusty'] = True
            feature['thickness_km'] = F_RING_THICKNESS_KM
        features.append(feature)
    rings: dict[str, Any] = {
        'range_km': frame.range_km,
        'geometry': {
            'center_v': center_v,
            'center_u': center_u,
            'opening_deg_obs': frame.obs_elev_deg,
            'node_deg': frame.node_deg,
        },
        'features': features,
    }
    # Saturn lights the rings and its shadow falls on them, whether or not its disc reaches
    # into the frame.
    rings['planet'] = 'SATURN'
    bodies: list[dict[str, Any]] = [
        {
            'name': 'SATURN',
            'center_v': center_v,
            'center_u': center_u,
            'semi_a_px': _SATURN_POLAR_KM / kpp,
            'semi_b_px': _SATURN_EQUATORIAL_KM / kpp,
            'semi_c_px': _SATURN_EQUATORIAL_KM / kpp,
            'sub_observer_lat_deg': frame.obs_elev_deg,
            'rotation_z': (180 - frame.node_deg) % 360,
            'range_km': frame.range_km,
        }
    ]
    saturn_albedo = saturn_normal_albedo(phase)
    if saturn_albedo is not None:
        bodies[0]['normal_albedo'] = saturn_albedo
    scene: dict[str, Any] = {
        'schema_version': 2,
        'scene_name': f'rings_edge_on_{frame.frame_id.lower()}',
        'instrument': 'coiss_calib_wac' if frame.frame_id.startswith('W') else 'coiss_calib_nac',
        'size_v': nv,
        'size_u': nu,
        'random_seed': 11,
        'exposure_sec': float(frame.obs.texp),
        'artifacts': {'instrument_defaults': ['optics']},
        'sun': {
            'illumination_angle': illumination,
            'phase_angle': phase,
        },
        'bodies': bodies,
        'ring_system': rings,
    }
    # The scene's plate scale is the real frame's.  The renderer takes the km per pixel of
    # the rings and of Saturn from the range and this scale.  Those values are the real frame's.
    # A frame smaller than the camera's native frame is a binned readout.  The scene gives
    # the scale per native pixel, and the renderer multiplies it by the binning.
    instrument = str(scene['instrument'])
    binning = binning_for_frame_size(instrument, (nv, nu))
    detector: dict[str, Any] = {
        'sky_pixel_scale_arcsec': math.degrees(kpp / frame.range_km) * 3600.0 / binning
    }
    if binning > 1:
        detector['binning'] = binning
    if frame.filter_name is not None:
        detector['filter'] = frame.filter_name
    scene['detector'] = detector
    return scene


def scene_sun(scene: dict[str, Any]) -> RingSun:
    """Return the Sun's direction in the ring frame of a scene.

    Parameters:
        scene: A scene of :func:`build_scene`.

    Returns:
        The direction.  Its elevation is the scene's Sun elevation above the ring plane.
    """
    rings = scene['ring_system']['geometry']
    view = RingProjection(float(rings['opening_deg_obs']), float(rings['node_deg']))
    sun = scene['sun']
    direction = sun_direction(
        illumination_angle_deg=float(sun['illumination_angle']),
        phase_angle_deg=float(sun['phase_angle']),
    )
    return ring_sun(direction, ring_frame(view))


def scene_line(scene: dict[str, Any], *, ansa_side: float = 0.0) -> LineGeometry:
    """Return where a scene's ring line lies in its rendered frame.

    The line runs through the ring center along the line of nodes.  Seen edge-on, the rings
    along a line of sight lie at radii above the line's closest approach to the ring center.  A
    pixel of the line is labeled with that tangent radius, the radius that the real frame's
    predicted line has at the pixel.  It differs from the distance to the ring center
    times the plate scale, and from the radius where the line of sight meets the line of
    nodes, because the plate scale changes along the line.

    Parameters:
        scene: A scene of :func:`build_scene`.
        ansa_side: ``+1`` or ``-1`` to keep only the half of the line at positive or at
            negative along-line coordinates.  Each half is one ansa.  The default 0 keeps the
            whole line.

    Returns:
        The line.  Its along-line coordinates are counted from the scene's ring center.
    """
    rings = scene['ring_system']
    geometry = rings['geometry']
    detector = scene['detector']
    binning = int(detector.get('binning', 1))
    rad_per_px = math.radians(float(detector['sky_pixel_scale_arcsec']) * binning / 3600.0)
    kpp = float(rings['range_km']) * rad_per_px
    shape = (int(scene['size_v']), int(scene['size_u']))
    node = math.radians(geometry['node_deg'])
    direction = (math.cos(node), -math.sin(node))
    center = (float(geometry['center_u']), float(geometry['center_v']))
    # The renderer's view: a camera at the focal length in pixels from the ring center.  Its
    # optical axis passes through the frame's center.
    focal = 1.0 / rad_per_px
    frame_center = (shape[1] / 2.0, shape[0] / 2.0)
    center_ray = np.array([center[0] - frame_center[0], center[1] - frame_center[1], focal])

    def radius_of_s(s: float) -> float:
        """Return the tangent radius of the line of sight at an along-line coordinate."""
        ray = np.array(
            [
                center[0] + s * direction[0] - frame_center[0],
                center[1] + s * direction[1] - frame_center[1],
                focal,
            ]
        )
        sine = float(np.linalg.norm(np.cross(ray, center_ray)) / np.linalg.norm(ray))
        return sine / float(np.linalg.norm(center_ray)) * focal * kpp

    first, last = chord(center, direction, shape)
    if ansa_side > 0:
        first = max(first, 0.0)
    elif ansa_side < 0:
        last = min(last, 0.0)
    return LineGeometry(
        center_uv=center,
        direction_uv=direction,
        s_range=(first, last),
        radius_of_s=radius_of_s,
        km_per_px=kpp,
    )


def _finite(value: Any) -> Any:
    """Round a measured number to four significant figures, and a NaN to None."""
    if isinstance(value, float):
        return float(f'{value:.4g}') if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, tuple | list):
        return [_finite(v) for v in value]
    return value


def _line_top(image: NDArrayFloatType, line: LineGeometry | None) -> float:
    """Return the brightest value of the ring line, or of the whole image without a line.

    The planet's disc can be far brighter than the line and reach the detector's full well
    at an exposure where the line is far from it.  The brightest value of the line is the
    largest peak of its bins that lie on the main rings, as the summary of a real frame takes
    them.  A bin on the planet's disc can peak above the rings and clip first.  A line that
    rounds down to the sky floor has no measured peak, and its brightest value is 0 whatever
    else the image holds.

    Parameters:
        image: A rendered I/F image.
        line: The ring line's geometry, or None.

    Returns:
        The brightest value.
    """
    if line is not None:
        low, high = main_ring_extent_km()
        peaks = [
            b.stats.peak
            for b in measure_line(image, line)
            if low <= b.radius_km <= high and math.isfinite(b.stats.peak)
        ]
        return max(peaks, default=0.0)
    return float(image.max())


def _count_step(scene: dict[str, Any], line: LineGeometry | None) -> float:
    """Return one detector count, in the image's units, at the calibration of the line.

    The calibration divides each column by the exposure less the column's shutter offset,
    so a count is a different I/F in each column.  The line's largest count, in the columns
    that it crosses and the columns beside it that its profile samples, is the one rounding that
    its brightest value can carry.  A profile samples up to :data:`WING_PX` from the line
    across it, along the line's perpendicular, and interpolates between neighboring pixels.
    The peak is net of the median background of those samples, so the wings' columns count.

    Parameters:
        scene: A scene of :func:`build_scene`, at the exposure that is rendered.
        line: The ring line's geometry, or None for the whole frame.

    Returns:
        The I/F of one count, or 1 for a frame that stays in DN.
    """
    dp = resolve_render_settings(parse_scene(scene)).detector
    size_u = int(scene['size_u'])
    calibration = calibration_map(dp, size_u=size_u)
    if calibration is None:
        return 1.0
    divisor = np.broadcast_to(np.asarray(calibration.dn_per_if, dtype=np.float64), (size_u,))
    if line is not None:
        ends = [line.center_uv[0] + line.direction_uv[0] * s for s in line.s_range]
        # The perpendicular's column component is the line direction's row component.
        reach = math.ceil(WING_PX * abs(line.direction_uv[1])) + 1
        first = int(np.clip(math.floor(min(ends)) - reach, 0, size_u - 1))
        last = int(np.clip(math.ceil(max(ends)) + reach, first + 1, size_u))
        divisor = divisor[first:last]
    return float(1.0 / divisor.min())


def render_resolved(
    scene: dict[str, Any], line: LineGeometry | None = None
) -> tuple[NDArrayFloatType, float]:
    """Render a scene at the longest exposure that does not clip its line.

    The detector quantizes to whole counts.  At the exposure of a bright frame one count
    can exceed the I/F of a faint ring line.  Such a line renders as the sky floor.  The
    calibrated I/F does not depend on the exposure.  A longer exposure resolves the line
    without changing it.  A longer exposure clips the line when its brightest value falls
    below ``_CLIPPED_FRACTION`` of the previous exposure's by more than the previous
    exposure's count step.  A rounding of the line to whole counts accounts for one count,
    at the calibration of the line's own columns (:func:`_count_step`).

    Parameters:
        scene: A scene of :func:`build_scene`.
        line: The ring line's geometry.  The exposure is judged from the line's own
            brightest value, since the planet's disc reaches full well sooner.  Without it
            the brightest value of the whole image is used.

    Returns:
        The rendered I/F image and the factor by which the exposure was multiplied.  A line that
        clips at the scene's own exposure is rendered at a shorter one.

    Raises:
        NoUsableProfileError: When the line clips at every exposure that was tried.
    """
    best = np.empty((0, 0))
    best_scale = 1.0
    brightest = 0.0
    step = 0.0
    for scale in _EXPOSURE_SCALES:
        longer = dict(scene)
        longer['exposure_sec'] = float(scene['exposure_sec']) * scale
        rendered, _meta = render_scene(longer)
        image = np.asarray(rendered, float)
        top = _line_top(image, line)
        if top < _CLIPPED_FRACTION * brightest - step:
            break
        best, best_scale = image, scale
        brightest = top
        step = _count_step(longer, line)
    if best_scale == _EXPOSURE_SCALES[0] and top < _CLIPPED_FRACTION * brightest - step:
        return _render_shorter(scene, line, best, brightest)
    return best, best_scale


def _render_shorter(
    scene: dict[str, Any], line: LineGeometry | None, clipped: NDArrayFloatType, top: float
) -> tuple[NDArrayFloatType, float]:
    """Render a scene whose line clips at its own exposure at the shorter exposures.

    A clipped line has a calibrated I/F below its true value, so a shorter exposure that
    clips less shows a brighter line.  The longest exposure whose line is not darker than a
    shorter one's by the clipped fraction is the one that does not clip.  The render at the
    scene's own exposure is returned when it is not clipped.

    Parameters:
        scene: A scene of :func:`build_scene`.
        line: The ring line's geometry.
        clipped: The render at the scene's own exposure.
        top: The line's brightest value in that render.

    Returns:
        The rendered I/F image and the factor by which the exposure was multiplied.

    Raises:
        NoUsableProfileError: When the line is brighter at every shorter exposure that was
            tried.
    """
    best, best_scale = clipped, 1.0
    for scale in _SHORTER_EXPOSURE_SCALES:
        shorter = dict(scene)
        shorter['exposure_sec'] = float(scene['exposure_sec']) * scale
        rendered, _meta = render_scene(shorter)
        image = np.asarray(rendered, float)
        brighter = _line_top(image, line)
        if top >= _CLIPPED_FRACTION * brighter - _count_step(shorter, line):
            return best, best_scale
        best, best_scale, top = image, scale, brighter
    raise NoUsableProfileError('the line clips at every exposure that was tried')


def summarize_real_frame(frame: RealFrame, *, like: LineSummary | None = None) -> LineSummary:
    """Take the medians of the real frame's bins that lie on the main rings and count.

    The scan of the line starts at a radius inside the planet's disc.  The bins of the disc
    are not ring profiles, so only the bins within the main rings' extent are kept.

    Parameters:
        frame: The real frame.
        like: When given, keep only the bins within half a bin step of a bin that this
            summary used, so that the frame and the summary share their radial intervals.

    Returns:
        The summary.

    Raises:
        NoUsableProfileError: When no bin on the main rings gives a usable profile.
    """
    return summarize_bins(
        measure_line(frame.image, frame.line),
        min_snr=MIN_SNR,
        radius_range_km=main_ring_extent_km(),
        like=like,
    )


def _ratio(numerator: float, denominator: float) -> float:
    """Return the ratio, or NaN when the denominator is zero so that the frame is kept."""
    return math.nan if denominator == 0.0 else numerator / denominator


def measure_frame(frame_id: str) -> dict[str, Any]:
    """Measure one frame and its rendered twin.

    Parameters:
        frame_id: The image ID.

    Returns:
        The record entry: a status, the frame's geometry, the real and simulated summaries,
        and the simulated-to-real ratios of the peak, the FWHM, and ``Z``.  The status is
        ``measured`` when both lines gave a profile.  Otherwise it says which line gave
        none.  The summary of that line and the ratios are None.  Every other number of
        the frame is kept.
    """
    frame = read_real_frame(frame_id)
    real: LineSummary | None = None
    sim: LineSummary | None = None
    try:
        real = summarize_real_frame(frame)
    except NoUsableProfileError:
        pass
    scene = build_scene(frame)
    exposure_scale: float | None = None
    try:
        image, exposure_scale = render_resolved(scene, scene_line(scene, ansa_side=frame.ansa_side))
        sim_bins = measure_line(
            np.asarray(image, float), scene_line(scene, ansa_side=frame.ansa_side)
        )
        sim = summarize_bins(sim_bins, radius_range_km=main_ring_extent_km(), like=real)
    except NoUsableProfileError:
        # A line that clips at every exposure, or does not give a bin, leaves the real numbers.
        pass
    if real is not None and sim is not None:
        # Both lines take their medians over the radial intervals that they share.
        try:
            real = summarize_real_frame(frame, like=sim)
        except NoUsableProfileError:
            real = None
    status = 'measured'
    if real is None and sim is None:
        status = 'no usable profile in the real frame or the simulated line'
    elif real is None:
        status = 'no usable profile in the real frame'
    elif sim is None:
        status = 'no usable profile in the simulated line'
    ratio = None
    if real is not None and sim is not None:
        ratio = {
            'peak': _ratio(sim.peak, real.peak),
            'fwhm_km': _ratio(sim.fwhm_km, real.fwhm_km),
            'z_km': _ratio(sim.z_km, real.z_km),
        }
    record: dict[str, Any] = _finite(
        {
            'status': status,
            'geometry': {
                'camera': scene['instrument'],
                'range_km': frame.range_km,
                'km_per_px': frame.km_per_px,
                'obs_elev_deg': frame.obs_elev_deg,
                'sun_elev_deg': frame.sun_elev_deg,
                'sun_elev_scene_deg': scene_sun(scene).elevation_deg,
                'sun_ring': frame.sun_ring,
                'sun_phase_scene_deg': scene['sun']['phase_angle'],
                'phase_deg': frame.phase_deg,
                'node_deg': frame.node_deg,
                'pinhole_offset_px': math.hypot(
                    frame.pinhole_uv[0] - frame.saturn_uv[0],
                    frame.pinhole_uv[1] - frame.saturn_uv[1],
                ),
                'exposure_sec': float(frame.obs.texp),
                'filter': frame.filter_name,
                'rings': [f['name'] for f in scene['ring_system']['features']],
            },
            'real': None if real is None else asdict(real),
            'sim': None if sim is None else asdict(sim),
            'sim_exposure_scale': exposure_scale,
            'sim_over_real': ratio,
        }
    )
    return record


def main() -> None:
    """Measure the six frames and the held-out frames, and write the record."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        '--out', type=FCPath, default=DEFAULT_RECORD, help='where to write the record'
    )
    parser.add_argument(
        '--table', action='store_true', help='print the record as developer-guide tables'
    )
    args = parser.parse_args()
    if args.table:
        print(ratio_tables(json.loads(args.out.read_text())), end='')
        return
    provenance = require_code_provenance()
    sets: dict[str, dict[str, Any]] = {'frames': {}, 'held_out_frames': {}}
    for key, frame_ids in (('frames', FRAME_IDS), ('held_out_frames', held_out_ids())):
        for frame_id in frame_ids:
            try:
                sets[key][frame_id] = measure_frame(frame_id)
            except (FileNotFoundError, RuntimeError) as error:
                # A frame whose product or ring line cannot be read is recorded as such and
                # is left out of the band.
                sets[key][frame_id] = {'status': f'not measured: {error}', 'sim_over_real': None}
            print(
                frame_id,
                sets[key][frame_id]['status'],
                json.dumps(sets[key][frame_id]['sim_over_real']),
                flush=True,
            )
    record = {
        'tool': 'util.sim_realism.sim_realism_rings_edge_on',
        'code_commit': provenance.commit,
        'code_dirty': provenance.dirty,
        'windows_px': {
            'peak': PEAK_WINDOW_PX,
            'wing': WING_PX,
        },
        'band': _finite(held_out_band(sets['held_out_frames'])),
        **sets,
    }
    with args.out.open('w') as out:
        out.write(json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
