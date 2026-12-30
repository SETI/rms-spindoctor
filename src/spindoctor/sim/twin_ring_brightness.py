"""The brightness of each region of Saturn's rings in a twin, measured on the real frame.

The twin's rings carry the optical depth and the albedo profile of the packaged
table.  The renderer turns both into brightness at the frame's own geometry (see
:mod:`spindoctor.sim.twin_rings`).  Each region's brightness factor scales its albedo
profile.  The factor is measured on the real frame, through the twin's own scene, in the
real frame's own units.

1. The model scene is the twin's scene without its stars, noise, cosmic rays, or
   artifacts.  It keeps the camera's PSF.  The model is drawn through the twin's camera
   map, so the planted pointing error moves it as it moves the twin.  A second drawing
   leaves the rings out.  Both drawings pass through the same detector chain as the twin,
   so they are in the real frame's units.  Their ADC ceiling and full well are raised far
   above any ring's brightness.  Their quantization mode is ``exact``, which only rounds
   each pixel to the nearest whole DN.  The rings are drawn at a factor of 10,000, and
   their light, the difference of the two drawings, is divided by it.  The model is then
   the packaged albedo profile at a factor of 1, and the rounding of the drawings to whole
   DN moves it by at most 0.0001 DN.  The model is linear in the albedo at every pixel, so
   a region fainter than 1 DN is measured, and a region bright enough to clip the twin's
   own detector is measured as it is.  The real frame is read on a scale linear in the
   light (:meth:`~spindoctor.obs.obs_snapshot_inst.ObsSnapshotInst.linear_data`), so a
   frame whose camera sent its DN through a compressing table is decoded first.  When the
   frame's pixels cannot be put on that scale, no region is measured, and the reason is
   returned for every region.
2. The renderer's brightness is proportional to the albedo.  The region's factor is
   therefore the scale that takes the model to the real frame over the region's clean
   pixels.  The scale is fitted through the origin with Tukey biweight weights, after the
   real frame's background is removed.
3. The background is the median of the real frame over its empty sky.  Empty sky lies at
   least the pointing margin from every ring and every body in the model.  It also lies
   the margin outside the radii of Saturn's rings, from the D ring's inner edge to the F
   ring's outer limit, as oops gives them, because rings left out of the model, such as
   the D ring, light the real frame there.  A third drawing, of the camera's blank sky
   without bodies or rings, locates the bodies.  A planet that fills most of the frame is
   then not mistaken for sky.  A frame filled by rings may have fewer than 500 pixels of
   empty sky (:data:`MIN_CLEAN_PIXELS`).  Each region then takes its background from the
   blank-sky drawing, as the median over the region's pixels.  That background is the
   model's, so the real frame's own level above the model stays in the factor.
4. A pixel belongs to the region whose factor scales the table's level drawn there.  A
   pixel outside the window of every catalog gap and ringlet
   (:attr:`~spindoctor.sim.twin_rings.RingFeatures.windows`) belongs to the region whose
   radii of :data:`~spindoctor.sim.twin_rings.SATURN_RING_REGIONS` hold it.  A pixel
   drawn by a window's side ringlet belongs to the ringlet's region
   (:attr:`~spindoctor.sim.twin_rings.RingFeatures.sides`).  Such a pixel can lie past the
   region's radii, as the B ring's pixels do out to its eccentric edge at the Huygens gap.
   The ringlet is placed as the renderer places it.  An edge raised by an inclination mode
   therefore lies where the twin draws it: at its radius plus the radial shift by which
   the view shows its height.  Any other pixel of a window is drawn by the band's
   interior or by a ringlet inside the band, and it does not belong to any region.
5. A clean pixel belongs to the region and is finite in the real frame.  It is not a
   point-like outlier, such as a star or a cosmic ray.  It lies clear of every body,
   including the planet's disc and its wings.  It is below the real frame's clip level.
   Its model value is at least 5 percent of the region's largest, taken over all of the
   region's pixels before any of these exclusions.  It lies at least 3 pixels
   (:data:`BOUNDARY_MARGIN_PX`) from every pixel outside the region and from any pixel of
   the region below that 5 percent floor.  Without a usable navigation record, the
   pointing error is unknown, and the margin is 25 pixels
   (:data:`UNKNOWN_OFFSET_MARGIN_PX`).  When the raw product of a calibrated frame records
   the pixels clipped by the camera, the real frame's clipped pixels are those.
6. A region is measured when it has at least 500 clean pixels (:data:`MIN_CLEAN_PIXELS`)
   and its fitted factor is positive.
7. A region that is not measured is drawn at the median of the frame's measured factors,
   or at a factor of 1 when the frame has no measured region (:func:`stand_in_factors`).
   The twin's notes give the reason and the factor drawn (:func:`stand_in_notes`).

Two of the measurement's known biases follow, and the simulator chapter of the developer
guide lists the others.  The planet's stray light in the real frame is read as ring
brightness, and the twin then adds its own stray light on top.  A region's brightness is
one number, so any dependence on geometry beyond the single-scattering photometry goes
into the region's level.  It does not change the structure within the region.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
from oops import Meshgrid
from oops.backplane import Backplane
from oops.body import SATURN_D_RING, SATURN_F_RING_LIMIT
from scipy.ndimage import distance_transform_edt, median_filter

from spindoctor.config import Config
from spindoctor.nav_technique.dt_fitting.constants import DEFAULT_TUKEY_C
from spindoctor.nav_technique.dt_fitting.weights import tukey_biweight_weights
from spindoctor.obs.obs_snapshot_inst import ObsSnapshotInst
from spindoctor.obs.sim_real_frame import render_navigated_frame
from spindoctor.schema import parse
from spindoctor.sim.render.detector.params import DetectorParams, calibration_map
from spindoctor.sim.render.rings.placement import place_feature
from spindoctor.sim.render.settings import resolve_render_settings
from spindoctor.sim.render.stages import RenderGrid
from spindoctor.sim.scene.truth import Scene
from spindoctor.sim.scene.truth_ring import RingFeatureRinglet
from spindoctor.sim.shared.ring import compute_orbit_radii
from spindoctor.sim.shared.ring_projection import RingProjection
from spindoctor.sim.twin_ring_plane import RingPlane, RingView
from spindoctor.sim.twin_rings import SATURN_RING_REGIONS, SideRinglet, ring_features_for_view
from spindoctor.support.image_class import missing_data_mask
from spindoctor.support.misc import mad_std
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType, NDArrayIntType

__all__ = [
    'BOUNDARY_MARGIN_PX',
    'MIN_CLEAN_PIXELS',
    'MODEL_FLOOR_FRACTION',
    'UNKNOWN_OFFSET_MARGIN_PX',
    'RingBrightness',
    'fit_region',
    'measure_ring_factors',
    'stand_in_factors',
    'stand_in_notes',
    'tukey_scale',
]

#: The fewest clean pixels a region needs to be measured.
MIN_CLEAN_PIXELS = 500
#: The smallest distance, in pixels, from a clean pixel to a region's boundary, when the
#: frame's navigation record gives the pointing error.
BOUNDARY_MARGIN_PX = 3
#: The margin, in pixels, when the pointing error is unknown.  The model may then sit this
#: far from the real frame.
UNKNOWN_OFFSET_MARGIN_PX = 25
#: The smallest model brightness of a clean pixel, as a fraction of the region's largest.
MODEL_FLOOR_FRACTION = 0.05
#: A pixel belongs to a body when the bodies' light there exceeds this fraction of the
#: rings' median brightness.  The bodies' light is the drawing without rings less the
#: blank sky.
_BODY_FRACTION = 0.01
#: A pixel is empty sky when the model's rings and bodies there are below this fraction of
#: the rings' median brightness.  The real frame's background is read from empty sky.
_BACKGROUND_FRACTION = 1.0e-3
#: A real pixel is a point-like outlier when it exceeds its local 5 by 5 median by more
#: than this many times the frame's robust scatter about its local medians.
_OUTLIER_SIGMA = 5.0
#: A point-like pixel also exceeds its local median by this fraction of it.
_OUTLIER_FRACTION = 0.5
#: The floor on the robust scatter in the test for point-like pixels.  In a frame without
#: scatter, every pixel above its local median passes the 5-sigma test, and the test
#: against half the local median decides.
_MIN_OUTLIER_SPREAD = 1.0e-30
#: The most reweighting passes of the Tukey fit.
_TUKEY_ITERATIONS = 50
#: The Tukey fit ends when a pass moves the factor by at most this fraction of it.
_TUKEY_TOLERANCE = 1.0e-12
#: A pixel at or above this fraction of the detector's ceiling is saturated.
_SATURATION_FRACTION = 0.999
#: The model's ADC ceiling and full well, in DN, far above any ring's brightness, so that
#: the model is linear in the albedo.
_UNCLIPPED_DN = 1.0e12
#: The factor at which the model draws every region.  The rings' light, the difference
#: of two drawings each rounded to whole DN, is divided by it, so the rounding moves the
#: model by at most 1 DN over this factor.
_MODEL_FACTOR = 1.0e4


@dataclass(frozen=True)
class RingBrightness:
    """The measured brightness of the regions of Saturn's rings on a real frame.

    Parameters:
        factors: The brightness factor of each region that was measured, by region name.
        reasons: The reason each region in view was not measured, by region name.
        pixels: The number of clean pixels found in each region in view, by region name.
    """

    factors: dict[str, float]
    reasons: dict[str, str]
    pixels: dict[str, int]


def stand_in_factors(measured: Mapping[str, float]) -> dict[str, float]:
    """Every region's brightness factor for the twin, measured or stood in.

    A region without a measured factor would leave a hole in the twin's rings.  It takes
    the median of the factors measured on the same frame, or 1, the packaged albedo, when
    no region is measured.

    Parameters:
        measured: The measured factor of each region, by region name.

    Returns:
        A factor for every region of
        :data:`~spindoctor.sim.twin_rings.SATURN_RING_REGIONS`.
    """
    stand_in = float(np.median(list(measured.values()))) if measured else 1.0
    return {region: measured.get(region, stand_in) for region in SATURN_RING_REGIONS}


def stand_in_notes(brightness: RingBrightness, factors: Mapping[str, float]) -> list[str]:
    """One note for each region in view whose factor is stood in, with the reason.

    Parameters:
        brightness: The measurement on the real frame.
        factors: The factors drawn (:func:`stand_in_factors`).

    Returns:
        The notes, in the order of
        :data:`~spindoctor.sim.twin_rings.SATURN_RING_REGIONS`.
    """
    drawn = (
        'at {:.4f} times its packaged albedo, the median of the factors measured on the frame'
        if brightness.factors
        else 'at its packaged albedo, since no region of the frame is measured'
    )
    return [
        f'ring region {region} is not measured ({brightness.reasons[region]}), and it is '
        f'drawn {drawn.format(factors[region])}'
        for region in SATURN_RING_REGIONS
        if region in brightness.reasons
    ]


def tukey_scale(observed: NDArrayFloatType, model: NDArrayFloatType) -> float:
    """The factor that scales a model to data, fitted through the origin with Tukey weights.

    Parameters:
        observed: The data.
        model: The model, the same shape; its values are positive.

    Returns:
        The factor ``k`` of ``observed ~ k * model``.
    """
    # The fit starts from the median of the ratios, which is robust to a minority of
    # outliers.  A quantized plateau, where the data and the model are both flat, can give
    # a residual scale of 0, which ends the fit at once.  The residual scale is 0 only when
    # more than half of the pixels have the same residual.  The plateau then holds more
    # than half of the pixels, and the fit ends at its ratio, where a least-squares start
    # would keep the outliers' pull.
    scale = float(np.median(observed / model))
    for _ in range(_TUKEY_ITERATIONS):
        residual = observed - scale * model
        sigma = mad_std(residual)
        if sigma == 0.0:
            break
        weight = tukey_biweight_weights(residual / sigma, c=DEFAULT_TUKEY_C)
        denominator = float(np.sum(weight * model * model))
        if denominator == 0.0:
            break
        updated = float(np.sum(weight * observed * model) / denominator)
        converged = abs(updated - scale) <= _TUKEY_TOLERANCE * abs(scale)
        scale = updated
        if converged:
            break
    return scale


def fit_region(
    observed: NDArrayFloatType, model: NDArrayFloatType, clean: NDArrayBoolType
) -> tuple[float | None, int, str | None]:
    """The brightness factor of one region from its clean pixels, or why it cannot be measured.

    Parameters:
        observed: The real frame, with its background removed.
        model: The model's ring brightness.
        clean: The region's clean pixels.

    Returns:
        A tuple: the factor that scales the model to the real frame (None when the region
        cannot be measured), the number of clean pixels, and a message explaining the
        failure (None when the factor is given).
    """
    count = int(clean.sum())
    if count < MIN_CLEAN_PIXELS:
        return None, count, f'it has {count} clean pixels, and {MIN_CLEAN_PIXELS} are needed'
    factor = tukey_scale(observed[clean], model[clean])
    if factor <= 0.0:
        # The real frame's background can exceed a faint region's light.
        return None, count, f'its fitted factor is {factor:.3g}, which is not positive'
    return factor, count, None


def _dilate(mask: NDArrayBoolType, pixels: int) -> NDArrayBoolType:
    """A mask grown by a Euclidean distance in pixels, the same in every direction."""
    if pixels <= 0 or not mask.any():
        return mask
    grown: NDArrayBoolType = distance_transform_edt(~mask) <= pixels
    return grown


def _erode(mask: NDArrayBoolType, pixels: int) -> NDArrayBoolType:
    """A mask shrunk by a Euclidean distance in pixels, the frame's edge counting as outside."""
    if pixels <= 0:
        return mask
    padded = np.pad(mask, 1, constant_values=False)
    kept: NDArrayBoolType = distance_transform_edt(padded)[1:-1, 1:-1] > pixels
    return kept


def _outliers(image: NDArrayFloatType) -> NDArrayBoolType:
    """The point-like pixels of the real frame: stars and cosmic rays, grown by two pixels.

    A pixel is point-like when it exceeds the median of its 5 by 5 neighborhood by more
    than 5 sigma, and by more than half that median.  The sigma is the whole frame's
    robust scatter about the local medians.
    """
    finite = np.isfinite(image)
    filled = np.where(finite, image, 0.0)
    local = median_filter(filled, size=5)
    excess = filled - local
    spread = 1.4826 * float(np.median(np.abs(excess[finite])))
    flagged = (
        finite
        & (excess > _OUTLIER_SIGMA * max(spread, _MIN_OUTLIER_SPREAD))
        & (excess > _OUTLIER_FRACTION * np.abs(local))
    )
    return _dilate(flagged, 2)


def _ring_radius_map(
    obs: ObsSnapshotInst, plane: RingPlane, planted_offset_vu: tuple[float, float]
) -> tuple[NDArrayFloatType, NDArrayFloatType]:
    """The ring-plane radius and the scene's longitude at each pixel of the real frame.

    The twin's pixel ``q`` shows what the SPICE pointing predicts at ``q - d``, where
    ``d`` is the planted offset.  The radius and the longitude are therefore read at
    ``q - d``.

    Parameters:
        obs: The real observation.
        plane: The ring plane, which gives the ring planet and the longitude of the
            scene's origin in the catalog's frame.
        planted_offset_vu: The planted ``(dv, du)`` pointing error, in pixels.

    Returns:
        The radius of each pixel in km, NaN where the pixel misses the ring plane, and its
        longitude in radians, counted as the scene counts it, from the scene's origin.
    """
    rows, cols = (int(n) for n in obs.data_shape_vu)
    v, u = np.mgrid[0:rows, 0:cols].astype(np.float64)
    uv: npt.NDArray[np.float64] = np.stack(
        [u + 0.5 - planted_offset_vu[1], v + 0.5 - planted_offset_vu[0]], axis=-1
    )
    key = obs.oops_ring_key(plane.planet)
    assert key is not None
    backplane = Backplane(obs, Meshgrid(obs.fov, uv))
    radius = backplane.ring_radius(key)
    values = np.asarray(radius.vals, dtype=np.float64)
    missed = np.broadcast_to(np.asarray(radius.mask, dtype=bool), values.shape)
    # Oops counts the longitude from the ring frame's x axis, where the catalog's
    # longitudes start.
    longitude = np.asarray(backplane.ring_longitude(key).vals, dtype=np.float64)
    return (
        np.where(missed, np.nan, values),
        np.broadcast_to(longitude - math.radians(plane.catalog_longitude_deg), values.shape),
    )


def _real_clip_level(
    obs: ObsSnapshotInst, detector: DetectorParams, shape_vu: tuple[int, int]
) -> NDArrayFloatType | None:
    """The level at which the real frame clips, in the frame's own units.

    A raw-DN real frame clips at the level set by its own readout mode and gain state
    (:meth:`ObsSnapshotInst.saturation_level`).  A calibrated real frame has no fixed level
    of its own.  It is taken to clip where the twin's detector does: at the ADC ceiling, or
    for a CCD at its full well plus the bias when that is lower, mapped through the
    frame's calibration (see :mod:`spindoctor.sim.render.detector.chain`).  Its raw
    product's record of the clipped pixels takes precedence (:func:`_real_unclipped`).

    Parameters:
        obs: The real observation.
        detector: The twin scene's resolved detector parameters.
        shape_vu: The frame's shape.

    Returns:
        The level at each pixel, scaled by :data:`_SATURATION_FRACTION`, or None when the
        camera does not state one.
    """
    ceiling = detector.saturation_dn
    if detector.detector_model == 'ccd':
        full_well_dn = (
            detector.full_well_e * detector.binning**2 / detector.gain_e_per_dn + detector.bias_dn
        )
        ceiling = min(ceiling, full_well_dn)
    dn = np.full(shape_vu, _SATURATION_FRACTION * ceiling, dtype=np.float64)
    calibration = calibration_map(detector, size_u=shape_vu[1])
    if calibration is not None:
        mapped: NDArrayFloatType = calibration.to_if(dn)
        return mapped
    own = obs.saturation_level()
    return None if own is None else np.full(shape_vu, _SATURATION_FRACTION * own)


def _real_unclipped(
    obs: ObsSnapshotInst, real: NDArrayFloatType, level: NDArrayFloatType | None
) -> NDArrayBoolType:
    """The pixels of the real frame left unclipped by the camera.

    A calibrated frame whose raw product records the clipped pixels takes them from there
    (:meth:`ObsSnapshotInst.clipped_pixels`).  The real calibration and downlink can put
    a clipped plateau below the model's calibrated ceiling.  Any other frame, including a
    calibrated one whose raw product is missing, is clipped at and above its level.

    Parameters:
        obs: The real observation.
        real: The real frame's pixels.
        level: The real frame's clip level at each pixel, from :func:`_real_clip_level`,
            or None when the camera does not state one.

    Returns:
        A mask in the frame's shape, True where the pixel was not clipped.
    """
    clipped = obs.clipped_pixels()
    if clipped is not None:
        return ~np.asarray(clipped, dtype=bool)
    if level is None:
        return np.ones(real.shape, dtype=bool)
    unclipped: NDArrayBoolType = real < level
    return unclipped


def _model_scene(
    scene: Mapping[str, Any], features: list[dict[str, Any]] | None, ring_epoch: float
) -> dict[str, Any]:
    """The twin's scene made into a model for the fit, without stars, noise, or clipping.

    The model keeps the camera's PSF and leaves out every other artifact.  Its ADC ceiling
    and full well are raised to :data:`_UNCLIPPED_DN`.  Its quantization mode is
    ``exact``, which only rounds each pixel to the nearest whole DN.  The 8-bit
    quantization of a camera clips at 255 on its own, whatever the ceiling.  Raising these
    values does not change the signal scale of any twin camera.  It does not change the
    bias of any quantization either, except the 8LSB one, which a twin never reads.

    Parameters:
        scene: The twin's scene.
        features: The ring features to draw, or None to leave the rings out.
        ring_epoch: The ring catalog's epoch, in TDB seconds, as used by the twin's scene.

    Returns:
        The model scene.  The faint stars of a ``sky_counts`` block are left out too.
    """
    model = copy.deepcopy(dict(scene))
    model['stars'] = []
    model.pop('sky_counts', None)
    model['ring_epoch'] = ring_epoch
    model['artifacts'] = {'instrument_defaults': ['optics']}
    model['detector'] = {
        **model.get('detector', {}),
        'saturation_dn': _UNCLIPPED_DN,
        'full_well_dn': _UNCLIPPED_DN,
        'quantization': 'exact',
    }
    if features is None:
        model['ring_system'].pop('features', None)
    else:
        model['ring_system']['features'] = features
    return model


def _sky_scene(scene: Mapping[str, Any], ring_epoch: float) -> dict[str, Any]:
    """The model scene without bodies or rings, which draws the camera's own blank sky.

    Parameters:
        scene: The twin's scene.
        ring_epoch: The ring catalog's epoch, in TDB seconds.

    Returns:
        The model scene without bodies and without a ring system.
    """
    sky = _model_scene(scene, None, ring_epoch)
    sky.pop('bodies', None)
    sky.pop('ring_system', None)
    return sky


def _side_ringlet_pixels(
    radius: NDArrayFloatType,
    longitude: NDArrayFloatType,
    side: SideRinglet,
    *,
    height_shift: tuple[float, float],
    epoch: float,
    time: float,
) -> NDArrayBoolType:
    """The pixels drawn by a side ringlet: those between its two orbits.

    The ringlet is placed as the renderer places it, in km
    (:func:`~spindoctor.sim.render.rings.placement.place_feature`).  An edge raised by an
    inclination mode therefore lies where the twin draws it: at its radius plus the radial
    shift by which the view shows its height.

    Parameters:
        radius: The ring-plane radius at each pixel, in km, NaN off the rings.
        longitude: The scene's longitude at each pixel, in radians.
        side: The side ringlet.
        height_shift: The view's ``(p, q)``: the radial shift per unit of height and of
            ``sin(lam)``, and per unit of height and of radius in km
            (:meth:`~spindoctor.sim.shared.ring_projection.RingProjection.height_shift`).
        epoch: The scene's ring epoch, in TDB seconds.
        time: The scene's time, in TDB seconds.

    Returns:
        A mask in the frame's shape.
    """
    placed = place_feature(
        parse(RingFeatureRinglet, side.entry, source='twin_ring_brightness'),
        grid=RenderGrid((int(radius.shape[0]), int(radius.shape[1]))),
        km_per_pixel=1.0,
        height_to_radius=height_shift[0],
        height_per_radius=height_shift[1],
        margin=0.0,
    )
    # A ringlet has an outer orbit.
    assert placed.outer_orbit is not None
    # Outside the placed ringlet's radial span (lo to hi), no pixel lies between its
    # orbits, so only the pixels within the span are evaluated.
    with np.errstate(invalid='ignore'):
        near = np.flatnonzero((radius >= placed.lo) & (radius <= placed.hi))
    near_radius = radius.ravel()[near]
    near_longitude = longitude.ravel()[near]
    between = (
        near_radius >= compute_orbit_radii(near_longitude, placed.orbit, epoch=epoch, time=time)
    ) & (
        near_radius
        < compute_orbit_radii(near_longitude, placed.outer_orbit, epoch=epoch, time=time)
    )
    drawn = np.zeros(radius.size, dtype=bool)
    drawn[near[between]] = True
    mask: NDArrayBoolType = drawn.reshape(radius.shape)
    return mask


def _region_owners(
    radius: NDArrayFloatType,
    longitude: NDArrayFloatType,
    models: _Models,
    *,
    time: float,
) -> NDArrayIntType:
    """The region whose factor scales the table's level drawn at each pixel.

    A pixel outside every window belongs to the region whose radii hold it.  A pixel drawn
    by a side ringlet belongs to the ringlet's region.  Any other pixel of a window is
    drawn by the band's interior or by a ringlet inside the band, and it does not belong
    to any region.

    Parameters:
        radius: The ring-plane radius at each pixel, in km, NaN off the rings.
        longitude: The scene's longitude at each pixel, in radians.
        models: The fit's drawings, which give the windows, the side ringlets, the view's
            height shift, and the ring epoch.
        time: The scene's time, in TDB seconds.

    Returns:
        The position of each pixel's region in
        :data:`~spindoctor.sim.twin_rings.SATURN_RING_REGIONS`, or -1 for a pixel that
        does not belong to any region.
    """
    owners = np.full(radius.shape, -1, dtype=np.int64)
    in_window = np.zeros(radius.shape, dtype=bool)
    with np.errstate(invalid='ignore'):
        for low, high in models.windows:
            in_window |= (radius > low) & (radius < high)
        for index, (low, high) in enumerate(SATURN_RING_REGIONS.values()):
            owners[~in_window & (radius >= low) & (radius < high)] = index
    regions = list(SATURN_RING_REGIONS)
    for side in models.sides:
        drawn = _side_ringlet_pixels(
            radius,
            longitude,
            side,
            height_shift=models.height_shift,
            epoch=models.ring_epoch,
            time=time,
        )
        owners[drawn] = regions.index(side.region)
    return owners


@dataclass(frozen=True)
class _Models:
    """The fit's drawings of the twin's scene, in the real frame's units.

    Parameters:
        rings: The rings' light at each pixel, at a factor of 1.
        bodies: The bodies' light at each pixel: the drawing without rings less the blank
            sky.
        sky: The drawing of the camera's blank sky.
        windows: The bands' windows, ``(inner, outer)`` in km, in increasing order.
        sides: The side ringlets drawn in the rings model.
        height_shift: The twin's ``(p, q)`` for a height above the ring plane, in km
            (:meth:`~spindoctor.sim.shared.ring_projection.RingProjection.height_shift`).
        ring_epoch: The rings model's ring epoch, in TDB seconds.
        detector: The twin scene's resolved detector parameters.
    """

    rings: NDArrayFloatType
    bodies: NDArrayFloatType
    sky: NDArrayFloatType
    windows: list[tuple[float, float]]
    sides: list[SideRinglet]
    height_shift: tuple[float, float]
    ring_epoch: float
    detector: DetectorParams


def _draw_models(
    view: RingView, scene: Mapping[str, Any], plane: RingPlane, *, config: Config
) -> _Models:
    """Draw the rings model, the scene without rings, and the blank sky, once each.

    The model's features cover the radii in view, placed as described in
    :func:`measure_ring_factors`.  Every region is drawn at a factor of 10,000
    (:data:`_MODEL_FACTOR`), and the rings' light is divided by it.

    Parameters:
        view: The frame's ring view.
        scene: The twin's scene with its ring plane and planet, and without ring features.
        plane: The ring plane.
        config: The configuration.

    Returns:
        The drawings.
    """
    obs = view.obs
    rings = ring_features_for_view(
        time=float(obs.midtime),
        radii_km=(float(view.radii.min()), float(view.radii.max())),
        factors=dict.fromkeys(SATURN_RING_REGIONS, _MODEL_FACTOR),
        config=config,
        catalog_longitude_deg=plane.catalog_longitude_deg,
        light_time_s=plane.light_time_s,
    )
    epoch = rings.ring_epoch
    every_rings, _meta = render_navigated_frame(_model_scene(scene, rings.features, epoch), obs)
    without_rings, _meta = render_navigated_frame(_model_scene(scene, None, epoch), obs)
    blank_sky, _meta = render_navigated_frame(_sky_scene(scene, epoch), obs)
    twin = parse(Scene, {**scene, 'ring_epoch': epoch}, source='twin_ring_brightness')
    return _Models(
        rings=(every_rings - without_rings) / _MODEL_FACTOR,
        # The blank-sky drawing holds the model's level away from the rings and bodies.  A
        # median of the drawing would mistake a planet covering most of the frame for sky.
        bodies=without_rings - blank_sky,
        sky=blank_sky,
        windows=rings.windows,
        sides=rings.sides,
        # A twin is drawn in perspective, at the distance of the ring center, which in km
        # is the plane's range.
        height_shift=RingProjection(
            plane.opening_deg, plane.node_deg, distance=plane.range_km
        ).height_shift(),
        ring_epoch=epoch,
        detector=resolve_render_settings(twin, preview=False).detector,
    )


def _fit(
    view: RingView,
    scene: Mapping[str, Any],
    plane: RingPlane,
    *,
    real: NDArrayFloatType,
    offset_known: bool,
    config: Config,
) -> RingBrightness:
    """Draw the models and fit each region's brightness factor on the real frame.

    Parameters:
        view: The frame's ring view.
        scene: The twin's scene with its ring plane and planet, and without ring features.
        plane: The ring plane.
        real: The real frame's pixels on a scale linear in the light.
        offset_known: Whether the offset is the frame's navigated one.
        config: The configuration.

    Returns:
        The factors, the reasons, and the clean pixel counts.
    """
    obs = view.obs
    models = _draw_models(view, scene, plane, config=config)
    ring_signal, body_light, blank_sky = models.rings, models.bodies, models.sky
    shape_vu = (int(real.shape[0]), int(real.shape[1]))
    real_unclipped = _real_unclipped(obs, real, _real_clip_level(obs, models.detector, shape_vu))
    radius, longitude = _ring_radius_map(obs, plane, view.planted_offset_vu)
    # A pixel holding the camera's missing-data marker was not read.
    read = np.isfinite(real) & ~missing_data_mask(real, obs.inst_config.noise.marker())
    outliers = _outliers(real)
    margin = BOUNDARY_MARGIN_PX if offset_known else UNKNOWN_OFFSET_MARGIN_PX
    positive = ring_signal[ring_signal > 0.0]
    median_signal = float(np.median(positive)) if positive.size else 0.0
    bodies = _dilate(body_light > _BODY_FRACTION * median_signal, margin)
    # The real frame's pointing may differ from the model's by the margin, so a pixel near
    # the modeled rings or bodies may hold their light.  The rings left out of the model,
    # such as the D ring, light the real frame too, so a pixel at the rings' radii is not
    # sky.
    quiet = _BACKGROUND_FRACTION * median_signal
    with np.errstate(invalid='ignore'):
        ring_radii = (radius >= SATURN_D_RING[0]) & (radius < SATURN_F_RING_LIMIT)
    drawn = _dilate((ring_signal > quiet) | (body_light > quiet) | ring_radii, margin)
    empty = ~drawn & read & ~outliers
    # The real frame's background is its detector pedestal and its sky.  The difference of
    # the model's drawings leaves both out.  A frame filled by rings has too little empty
    # sky to read the background from.  Each region then takes the blank-sky drawing's
    # level as its background, and the real frame's own level above the model stays in the
    # factor.
    background = float(np.median(real[empty])) if int(empty.sum()) >= MIN_CLEAN_PIXELS else None
    owners = _region_owners(radius, longitude, models, time=float(obs.midtime))
    usable = read & ~outliers & ~bodies
    factors: dict[str, float] = {}
    reasons: dict[str, str] = {}
    pixels: dict[str, int] = {}
    for index, (region, (low, high)) in enumerate(SATURN_RING_REGIONS.items()):
        owned = owners == index
        with np.errstate(invalid='ignore'):
            in_view = owned | ((radius >= low) & (radius < high))
        if not in_view.any():
            continue
        level = background
        if level is None:
            sky_pixels = blank_sky[in_view & read]
            level = float(np.median(sky_pixels)) if sky_pixels.size else 0.0
        observed = real - level
        # The floor is a fraction of the region's largest model brightness, over every
        # pixel of the region.  A saturated or missing bright part then leaves the floor
        # where it is, and the faint pixels below it stay out of the fit.
        top = float(np.max(ring_signal[owned], initial=0.0))
        # The model floor is eroded on the region's own pixels, which keeps the clean
        # pixels the margin from every other region, from the catalog's orbits in each
        # window, and from the shadow's edge.  Pixels excluded by the data, such as
        # outliers, bad pixels, and bodies, then do not widen by the margin twice.
        bright = owned & (ring_signal >= MODEL_FLOOR_FRACTION * top) & (ring_signal > 0.0)
        clean = _erode(bright, margin) & usable & real_unclipped
        scale, count, reason = fit_region(observed, ring_signal, clean)
        pixels[region] = count
        if scale is None:
            reasons[region] = str(reason)
        else:
            factors[region] = scale
    return RingBrightness(factors=factors, reasons=reasons, pixels=pixels)


def measure_ring_factors(
    view: RingView,
    scene: Mapping[str, Any],
    plane: RingPlane,
    *,
    offset_known: bool,
    config: Config,
) -> RingBrightness:
    """Measure each region's brightness factor on the real frame, through the twin's scene.

    The rings model, the drawing without rings, and the blank sky are each drawn once, and
    each region is fitted once.  The model's features cover the radii in view, at the
    observation's midtime.  The catalog's orbits are turned to the scene's longitude
    origin, and each is drawn where it was when the light left the rings.  A region
    that is not measured is drawn in the twin at a stand-in factor
    (:func:`stand_in_factors`).

    The real frame is read on a scale linear in the light
    (:meth:`~spindoctor.obs.obs_snapshot_inst.ObsSnapshotInst.linear_data`).  When its
    pixels cannot be put on that scale, no model is drawn, and every region is returned
    with that reason.

    Parameters:
        view: The frame's ring view: the real observation, the planted pointing error, and
            the ring-plane radii in view, of which there is at least one.
        scene: The twin's scene with its ring plane and planet, and without ring features.
        plane: The ring plane, which gives the ring planet, the longitude of the scene's
            origin in the catalog's frame, and the light time from the rings to the
            camera.  The light time advances the model's orbits to the light's departure
            from the rings.
        offset_known: Whether the offset is the frame's navigated one.  When it is not, the
            model may sit far from the real frame, and the margins grow.
        config: The configuration.

    Returns:
        The factors, the reasons, and the clean pixel counts.
    """
    try:
        real = view.obs.linear_data()
    except ValueError as error:
        reason = f'the real frame cannot be compared with the model: {error}'
        return RingBrightness(
            factors={}, reasons=dict.fromkeys(SATURN_RING_REGIONS, reason), pixels={}
        )
    return _fit(view, scene, plane, real=real, offset_known=offset_known, config=config)
