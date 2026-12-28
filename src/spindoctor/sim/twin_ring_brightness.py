"""The brightness of each region of Saturn's rings in a twin, measured on the real frame.

The twin's ring sheets carry the optical depth and the albedo profile of the packaged
table.  The renderer turns both into brightness at the frame's own geometry (see
:mod:`spindoctor.sim.twin_rings`).  Each region's brightness factor scales its albedo
profile.  The factor is measured on the real frame, through the twin's own scene, in the
real frame's own units.

1. The model scene is the twin's scene without its stars, noise, cosmic rays, or
   artifacts.  It keeps the camera's PSF, and it draws every region at a factor of 1, the
   packaged albedo profile as it is.  The model is drawn through the twin's camera map, so
   the planted pointing error moves it as it moves the twin.  A second drawing leaves the
   rings out.  Both drawings pass through the same detector chain as the twin, so they are
   in the real frame's units.  The real frame is read on a scale linear in the light
   (:meth:`~spindoctor.obs.obs_snapshot_inst.ObsSnapshotInst.linear_data`), so a frame
   whose camera sent its DN through a compressing table is decoded first.  When the
   frame's pixels cannot be put on that scale, no region is measured, and the reason is
   returned for every region.
2. The renderer's brightness is proportional to the albedo.  The region's factor is
   therefore the ratio of the real frame to the model over the region's clean pixels.  The
   factor is fitted through the origin with Tukey biweight weights, after the real frame's
   background is removed.
3. The background is the median of the real frame over its empty sky.  Empty sky lies at
   least the pointing margin from every ring region in view and from every body.  A third
   drawing, of the camera's blank sky without bodies or rings, locates the bodies.  A
   planet that fills most of the frame is then not mistaken for sky.  A frame filled by
   rings may have fewer than 500 pixels of empty sky (:data:`MIN_CLEAN_PIXELS`).  Each
   region then takes its background from the blank-sky drawing, as the median over the
   region's pixels.  That background is the model's, so the real frame's own level above
   the model stays in the factor.
4. A clean pixel lies in the region and is finite in the real frame.  It is not a
   point-like outlier, such as a star or a cosmic ray.  It lies clear of every body,
   including the planet's disc and its wings.  It is below the detector's clip level in
   the model and in the real frame.  Its model value is at least 5 percent of the
   region's largest, taken over all of the region's pixels before any of these
   exclusions.  It lies at least 3 pixels (:data:`BOUNDARY_MARGIN_PX`) from the region's
   radial boundaries and from any pixel of the region below that 5 percent floor.
   Without a usable navigation record, the pointing error is unknown, and the margin is
   25 pixels (:data:`UNKNOWN_OFFSET_MARGIN_PX`).  When the raw product of a calibrated
   frame records the pixels clipped by the camera, the real frame's clipped pixels are
   those.
5. A region is measured when it has at least 500 clean pixels (:data:`MIN_CLEAN_PIXELS`).
   They must fill at least 2 radial bins 20 km wide, each holding at least 50 clean pixels
   (:data:`MIN_RADIAL_BINS`, :data:`RADIAL_BIN_KM`, and :data:`MIN_BIN_PIXELS`).  A region
   that is not measured is not drawn, and the reason is returned.
6. A region is not measured either when the real frame's clipped pixels contradict its
   factor.  These are the region's pixels that pass every test of rule 4 except the real
   frame's clip.  A clipped pixel's value is the clip level, below the value the pixel
   would have had.  Its value over the model, after the background is removed, is
   therefore a lower bound on the factor there.  When the median of these bounds exceeds
   the factor fitted to the unclipped pixels, the region is not measured, and the reason
   gives the share clipped and both numbers.  A region without clipped pixels is
   unaffected.
7. The first pass draws every region in the model.  The sheet beside an omitted region
   differs from the first pass's.  So when a region shaping the first model is not
   measured, the measured regions are drawn alone and fitted a second time.  A region
   shapes the model when it has a sheet or a catalog gap or ringlet near the view, with
   or without detector pixels.  A region that fails the second pass
   is dropped.

The measurement has two known biases.  The planet's stray light in the real frame is read
as ring brightness, and the twin then adds its own stray light on top.  A region's
brightness is one number, so any dependence on geometry beyond the single-scattering
photometry goes into the region's level.  It does not change the structure within the
region.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from oops import Meshgrid
from oops.backplane import Backplane
from scipy.ndimage import distance_transform_edt, median_filter

from spindoctor.config import Config
from spindoctor.obs.obs_snapshot_inst import ObsSnapshotInst
from spindoctor.obs.sim_real_frame import render_navigated_frame
from spindoctor.schema import parse
from spindoctor.sim.render.detector.params import DetectorParams, calibration_map
from spindoctor.sim.render.settings import resolve_render_settings
from spindoctor.sim.scene.truth import Scene
from spindoctor.sim.twin_rings import SATURN_RING_REGIONS, RingFeatures, ring_features_for_view
from spindoctor.support.image_class import missing_data_mask
from spindoctor.support.stable_math import stable_hypot
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType

__all__ = [
    'BOUNDARY_MARGIN_PX',
    'MIN_BIN_PIXELS',
    'MIN_CLEAN_PIXELS',
    'MIN_RADIAL_BINS',
    'MODEL_FLOOR_FRACTION',
    'RADIAL_BIN_KM',
    'UNKNOWN_OFFSET_MARGIN_PX',
    'RingBrightness',
    'fit_region',
    'measure_ring_factors',
    'tukey_scale',
]

#: The fewest clean pixels a region needs to be measured.
MIN_CLEAN_PIXELS = 500
#: The fewest radial bins a region's clean pixels must fill, so that the pixels along a
#: single ring edge cannot give a region's factor.
MIN_RADIAL_BINS = 2
#: The width of a radial bin, in km.
RADIAL_BIN_KM = 20.0
#: The fewest clean pixels a radial bin needs to count as filled.
MIN_BIN_PIXELS = 50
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
_TUKEY_C = 4.685
_TUKEY_ITERATIONS = 50
#: A pixel at or above this fraction of the detector's ceiling is saturated.
_SATURATION_FRACTION = 0.999
#: The brightness factor of every region in the model scene.  The fitted scale times this
#: factor is the region's factor.
_REFERENCE_FACTOR = 1.0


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


def tukey_scale(observed: NDArrayFloatType, model: NDArrayFloatType) -> float:
    """The factor that scales a model to data, fitted through the origin with Tukey weights.

    Parameters:
        observed: The data.
        model: The model, the same shape; its values are positive.

    Returns:
        The factor ``k`` of ``observed ~ k * model``.
    """
    # The fit starts from the median of the ratios, which is robust to a minority of
    # outliers.  A quantized plateau can give a residual scale of 0, which ends the fit at
    # once.  The fit then ends at the majority's factor, where a least-squares start would
    # keep the outliers' pull.
    scale = float(np.median(observed / model))
    for _ in range(_TUKEY_ITERATIONS):
        residual = observed - scale * model
        sigma = 1.4826 * float(np.median(np.abs(residual - np.median(residual))))
        if sigma == 0.0:
            break
        ratio = residual / (_TUKEY_C * sigma)
        weight = np.where(np.abs(ratio) < 1.0, (1.0 - ratio * ratio) ** 2, 0.0)
        denominator = float(np.sum(weight * model * model))
        if denominator == 0.0:
            break
        updated = float(np.sum(weight * observed * model) / denominator)
        if abs(updated - scale) <= 1e-12 * abs(scale):
            scale = updated
            break
        scale = updated
    return scale


def fit_region(
    observed: NDArrayFloatType,
    model: NDArrayFloatType,
    radius_km: NDArrayFloatType,
    clean: NDArrayBoolType,
) -> tuple[float | None, int, str | None]:
    """The brightness factor of one region from its clean pixels, or why it cannot be measured.

    Parameters:
        observed: The real frame, with its background removed.
        model: The model's ring brightness, drawn at a factor of :data:`_REFERENCE_FACTOR`.
        radius_km: The ring-plane radius of each pixel, in km.
        clean: The region's clean pixels.

    Returns:
        The factor, or None when the region cannot be measured.  Then the number of clean
        pixels.  Last, a message explaining the failure, or None when the factor is given.
    """
    count = int(clean.sum())
    if count < MIN_CLEAN_PIXELS:
        return None, count, f'it has {count} clean pixels, and {MIN_CLEAN_PIXELS} are needed'
    bins = np.floor(radius_km[clean] / RADIAL_BIN_KM).astype(np.int64)
    _unique, counts = np.unique(bins, return_counts=True)
    filled = int((counts >= MIN_BIN_PIXELS).sum())
    if filled < MIN_RADIAL_BINS:
        return (
            None,
            count,
            f'its clean pixels fill only {filled} of the {MIN_RADIAL_BINS} radial bins of '
            f'{RADIAL_BIN_KM:g} km needed',
        )
    factor = tukey_scale(observed[clean], model[clean]) * _REFERENCE_FACTOR
    if not (math.isfinite(factor) and factor > 0.0):
        return (
            None,
            count,
            f'its fitted factor is {factor:.3g}, which is not a finite positive number',
        )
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
        & (excess > _OUTLIER_SIGMA * max(spread, 1e-30))
        & (excess > _OUTLIER_FRACTION * np.abs(local))
    )
    return _dilate(flagged, 2)


def _ring_radius_map(
    obs: ObsSnapshotInst, planet: str, planted_offset_vu: tuple[float, float]
) -> tuple[NDArrayFloatType, NDArrayFloatType]:
    """The ring-plane radius at each pixel of the real frame, and its gradient in km per pixel.

    The twin's pixel ``q`` shows what the SPICE pointing predicts at ``q - d``, where
    ``d`` is the planted offset.  The radius is therefore read at ``q - d``.

    Parameters:
        obs: The real observation.
        planet: The ring planet's name.
        planted_offset_vu: The planted ``(dv, du)`` pointing error, in pixels.

    Returns:
        The radius of each pixel in km, NaN where the pixel misses the ring plane.  Then
        the magnitude of the radius's gradient, in km per pixel.
    """
    rows, cols = (int(n) for n in obs.data_shape_vu)
    v, u = np.mgrid[0:rows, 0:cols].astype(np.float64)
    uv = np.stack([u + 0.5 - planted_offset_vu[1], v + 0.5 - planted_offset_vu[0]], axis=-1)
    key = obs.oops_ring_key(planet)
    assert key is not None
    radius = Backplane(obs, Meshgrid(obs.fov, uv)).ring_radius(key)
    values = np.asarray(radius.vals, dtype=np.float64)
    values = np.where(
        np.broadcast_to(np.asarray(radius.mask, dtype=bool), values.shape), np.nan, values
    )
    d_v, d_u = np.gradient(np.where(np.isfinite(values), values, np.nan))
    return values, stable_hypot(d_v, d_u)


def _clip_levels(
    obs: ObsSnapshotInst, detector: DetectorParams, shape_vu: tuple[int, int]
) -> tuple[NDArrayFloatType, NDArrayFloatType | None]:
    """The levels at which the model and the real frame clip, in the frame's own units.

    The model clips at the ADC ceiling (see :mod:`spindoctor.sim.render.detector.chain`).
    A CCD clips at its full well plus the bias when that is lower.  When the frame is in
    I/F, the level is mapped through the frame's calibration.  A raw-DN real frame clips
    at the level set by its own readout mode and gain state
    (:meth:`ObsSnapshotInst.saturation_level`).  A calibrated real frame has no fixed
    level of its own.  It is taken to clip where the model does, unless the frame's raw
    product records its clipped pixels (:func:`_real_unclipped`).  The pixels of a
    simulated twin come from the renderer, so a twin clips where the model does.

    Parameters:
        obs: The real observation.
        detector: The twin scene's resolved detector parameters.
        shape_vu: The frame's shape.

    Returns:
        The model's level at each pixel, then the real frame's, or None when the camera
        does not state one.  Both are scaled by :data:`_SATURATION_FRACTION`.
    """
    ceiling = detector.saturation_dn
    if detector.detector_model == 'ccd':
        full_well_dn = (
            detector.full_well_e * detector.binning**2 / detector.gain_e_per_dn + detector.bias_dn
        )
        ceiling = min(ceiling, full_well_dn)
    dn = np.full(shape_vu, _SATURATION_FRACTION * ceiling, dtype=np.float64)
    calibration = calibration_map(detector, size_u=shape_vu[1])
    if calibration is None:
        if obs.is_sim_twin:
            return dn, dn
        own = obs.saturation_level()
        return dn, None if own is None else np.full(shape_vu, _SATURATION_FRACTION * own)
    mapped: NDArrayFloatType = calibration.to_if(dn)
    return mapped, mapped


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
        level: The real frame's clip level at each pixel, from :func:`_clip_levels`, or
            None when the camera does not state one.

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


def _clipped_contradiction(
    observed: NDArrayFloatType,
    model: NDArrayFloatType,
    candidates: NDArrayBoolType,
    unclipped: NDArrayBoolType,
    factor: float,
) -> str | None:
    """Why a region's clipped pixels contradict its fitted factor, or None when they do not.

    The candidates are the region's pixels that pass every clean-pixel test except the real
    frame's clip.  A clipped pixel's value is the clip level, below the value it would have
    had, so its value over the model is a lower bound on the factor there.  When the median
    of these bounds exceeds the factor fitted to the unclipped pixels, the region cannot be
    measured.

    Parameters:
        observed: The real frame, with its background removed.
        model: The model's ring brightness, drawn at a factor of :data:`_REFERENCE_FACTOR`.
        candidates: The region's pixels that pass every test but the real frame's clip.
        unclipped: The pixels left unclipped in the real frame.
        factor: The factor fitted to the region's clean pixels.

    Returns:
        A message stating the share of pixels clipped, the median lower bound, and the
        fitted factor; or None when no pixel is clipped or the bound does not exceed the
        factor.
    """
    clipped = candidates & ~unclipped
    clipped_count = int(clipped.sum())
    if clipped_count == 0:
        return None
    bound = float(np.median(observed[clipped] / model[clipped])) * _REFERENCE_FACTOR
    if not bound > factor:
        return None
    total = int(candidates.sum())
    return (
        f'the real frame clipped {clipped_count} of the {total} pixels that pass every other '
        f'test ({clipped_count / total:.0%}), and their values put its factor at no less than '
        f'{bound:.3g}, above the {factor:.3g} fitted to the rest'
    )


def _model_scene(
    scene: Mapping[str, Any], rings: dict[str, Any] | None, ring_epoch: float | None = None
) -> dict[str, Any]:
    """The twin's scene made into a model for the fit, without stars or noise.

    The model keeps the camera's PSF and leaves out every other artifact.

    Parameters:
        scene: The twin's scene.
        rings: A mapping whose ``features`` entry holds the ring features at the reference
            factor, or None to leave the rings out.
        ring_epoch: The ring catalog's epoch, in TDB seconds, as used by the twin's scene.
            None, the default, keeps the scene's own epoch.

    Returns:
        The model scene.  The faint stars of a ``sky_counts`` block are left out too.
    """
    model = copy.deepcopy(dict(scene))
    model['stars'] = []
    model.pop('sky_counts', None)
    if ring_epoch is not None:
        model['ring_epoch'] = ring_epoch
    model['artifacts'] = {'instrument_defaults': ['optics']}
    if rings is None:
        model['ring_system'].pop('features', None)
    else:
        model['ring_system']['features'] = rings['features']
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


@dataclass(frozen=True)
class _FitBasis:
    """What every pass of one brightness fit shares: the frame and the invariant drawings.

    Parameters:
        every: The ring features of every region, at the reference factor.
        every_rings: The model drawn with every region's features.
        without_rings: The model drawn without rings, with the planet and the other bodies.
        blank_sky: The model drawn without bodies or rings.
        radius: The ring-plane radius at each pixel, in km.
        gradient: The radius's change per pixel, in km.
        detector: The twin scene's resolved detector parameters.
        real: The real frame's pixels.
        read: Where the real frame's pixels were read.
        outliers: The real frame's point-like outliers.
        model_level: The model's clip level at each pixel.
        real_unclipped: Where the real frame was not clipped.
    """

    every: RingFeatures
    every_rings: NDArrayFloatType
    without_rings: NDArrayFloatType
    blank_sky: NDArrayFloatType
    radius: NDArrayFloatType
    gradient: NDArrayFloatType
    detector: DetectorParams
    real: NDArrayFloatType
    read: NDArrayBoolType
    outliers: NDArrayBoolType
    model_level: NDArrayFloatType
    real_unclipped: NDArrayBoolType


def _draw_basis(
    obs: ObsSnapshotInst,
    scene: Mapping[str, Any],
    *,
    real: NDArrayFloatType,
    planet: str,
    time: float,
    radii_km: tuple[float, float],
    planted_offset_vu: tuple[float, float],
    config: Config,
    catalog_longitude_deg: float,
    light_time_s: float,
    height_shift: tuple[float, float],
) -> _FitBasis:
    """Draw the models and read the frame that every pass of one brightness fit shares.

    Parameters:
        obs: The real observation.
        real: The real frame's pixels on a scale linear in the light
            (:meth:`~spindoctor.obs.obs_snapshot_inst.ObsSnapshotInst.linear_data`).
        scene: The twin's scene with its ring plane and planet, and without ring features.
        planet: The ring planet's name.
        time: The scene's time, in TDB seconds.
        radii_km: The innermost and outermost ring-plane radius of the view, in km.
        planted_offset_vu: The planted ``(dv, du)`` pointing error, in pixels.
        config: The configuration.
        catalog_longitude_deg: The longitude of the scene's origin in the catalog's frame,
            in degrees.
        light_time_s: The light time from the rings to the camera, in seconds.
        height_shift: The view's ``(p, q)``, which turns an edge's height into a radial
            shift (:meth:`~spindoctor.sim.twin_rings.RingPlane.height_shift`).

    Returns:
        The basis of the fit.
    """
    every = ring_features_for_view(
        time=time,
        radii_km=radii_km,
        factors=dict.fromkeys(SATURN_RING_REGIONS, _REFERENCE_FACTOR),
        config=config,
        catalog_longitude_deg=catalog_longitude_deg,
        light_time_s=light_time_s,
        height_shift=height_shift,
    )
    model_every = _model_scene(scene, {'features': every.features}, every.ring_epoch)
    every_rings, _meta = render_navigated_frame(model_every, obs)
    without_rings, _meta = render_navigated_frame(_model_scene(scene, None, every.ring_epoch), obs)
    blank_sky, _meta = render_navigated_frame(_sky_scene(scene, every.ring_epoch), obs)
    detector = resolve_render_settings(
        parse(Scene, model_every, source='twin_ring_brightness'), preview=False
    ).detector
    shape_vu = (int(real.shape[0]), int(real.shape[1]))
    radius, gradient = _ring_radius_map(obs, planet, planted_offset_vu)
    # A pixel at the detector's clip level in either frame does not scale with the albedo.
    model_level, real_level = _clip_levels(obs, detector, shape_vu)
    return _FitBasis(
        every=every,
        every_rings=every_rings,
        without_rings=without_rings,
        blank_sky=blank_sky,
        radius=radius,
        gradient=gradient,
        detector=detector,
        real=real,
        # A pixel holding the camera's missing-data marker was not read.
        read=np.isfinite(real) & ~missing_data_mask(real, obs.inst_config.noise.marker()),
        outliers=_outliers(real),
        model_level=model_level,
        # The real frame's clip is kept apart, so that the pixels removed only by it can
        # be checked against the fitted factor.
        real_unclipped=_real_unclipped(obs, real, real_level),
    )


def _fit_pass(
    obs: ObsSnapshotInst,
    scene: Mapping[str, Any],
    regions: Sequence[str],
    *,
    basis: _FitBasis,
    time: float,
    radii_km: tuple[float, float],
    offset_known: bool,
    config: Config,
    catalog_longitude_deg: float = 0.0,
    light_time_s: float = 0.0,
    height_shift: tuple[float, float] = (0.0, 0.0),
) -> tuple[RingBrightness, tuple[str, ...]]:
    """Fit each region's brightness factor on the real frame, with a model of those regions.

    A pass of every region takes the basis's drawing of every region.  A pass of fewer
    regions draws them alone, and takes every other drawing from the basis.

    Parameters:
        obs: The real observation.
        scene: The twin's scene with its ring plane and planet, and without ring features.
        regions: The regions drawn in the model, which are the regions fitted.
        basis: The drawings and the frame shared by every pass (:func:`_draw_basis`).
        time: The scene's time, in TDB seconds.
        radii_km: The innermost and outermost ring-plane radius of the view, in km.
        offset_known: Whether the offset is the frame's navigated one.  When it is not, the
            model may sit far from the real frame, and the margins grow.
        config: The configuration.
        catalog_longitude_deg: The longitude of the scene's origin in the catalog's frame,
            in degrees.  The default is 0.
        light_time_s: The light time from the rings to the camera, in seconds.  It
            advances the model's orbits to the light's departure from the rings.  The
            default is 0.
        height_shift: The view's ``(p, q)``, which turns an edge's height into a radial
            shift (:meth:`~spindoctor.sim.twin_rings.RingPlane.height_shift`).  The
            default of ``(0, 0)`` leaves the heights out.

    Returns:
        The factors, the reasons, the clean pixel counts, and the regions that shape the
        model (:attr:`~spindoctor.sim.twin_rings.RingFeatures.regions`).
    """
    if tuple(regions) == tuple(SATURN_RING_REGIONS):
        built = basis.every
        with_rings = basis.every_rings
    else:
        built = ring_features_for_view(
            time=time,
            radii_km=radii_km,
            factors=dict.fromkeys(regions, _REFERENCE_FACTOR),
            config=config,
            catalog_longitude_deg=catalog_longitude_deg,
            light_time_s=light_time_s,
            height_shift=height_shift,
        )
        with_rings, _meta = render_navigated_frame(
            _model_scene(scene, {'features': built.features}, built.ring_epoch), obs
        )
    real = basis.real
    read = basis.read
    radius = basis.radius
    margin = BOUNDARY_MARGIN_PX if offset_known else UNKNOWN_OFFSET_MARGIN_PX
    ring_signal = with_rings - basis.without_rings
    positive = ring_signal[ring_signal > 0.0]
    median_signal = float(np.median(positive)) if positive.size else 0.0
    # The blank-sky drawing holds the model's level away from the rings and bodies.  The
    # bodies' light is the drawing without rings less the blank sky.  A median of the
    # drawing would mistake a planet covering most of the frame for sky.
    body_light = basis.without_rings - basis.blank_sky
    bodies = _dilate(body_light > _BODY_FRACTION * median_signal, margin)
    # The real frame's pointing may differ from the model's by the margin, so a pixel near
    # the modeled rings or bodies may hold their light.
    quiet = _BACKGROUND_FRACTION * median_signal
    # Empty sky lies away from every region in view, drawn in this pass or not.  A region
    # left out of the pass lights the real frame all the same.
    sky_signal = basis.every_rings - basis.without_rings
    drawn = _dilate((sky_signal > quiet) | (body_light > quiet), margin)
    empty = ~drawn & read & ~basis.outliers
    # The real frame's background is its detector pedestal and its sky.  The difference of
    # the model's drawings leaves both out.  A frame filled by rings has too little empty
    # sky to read the background from.  Each region then takes the blank-sky drawing's
    # level as its background, and the real frame's own level above the model stays in the
    # factor.
    background = float(np.median(real[empty])) if int(empty.sum()) >= MIN_CLEAN_PIXELS else None
    usable = (
        read & ~basis.outliers & ~bodies & np.isfinite(radius) & (with_rings < basis.model_level)
    )
    factors: dict[str, float] = {}
    reasons: dict[str, str] = {}
    pixels: dict[str, int] = {}
    safe_gradient = np.where(basis.gradient > 0.0, basis.gradient, np.inf)
    for region, (low, high) in SATURN_RING_REGIONS.items():
        if region not in regions:
            continue
        in_region = np.isfinite(radius) & (radius >= low) & (radius < high)
        if not in_region.any():
            continue
        inside = usable & in_region
        level = background
        if level is None:
            sky_pixels = basis.blank_sky[in_region & read]
            level = float(np.median(sky_pixels)) if sky_pixels.size else 0.0
        observed = real - level
        # The distance in pixels to each radial boundary is the distance in km divided by
        # the km per pixel there.
        away = (radius - low) / safe_gradient >= margin
        away &= (high - radius) / safe_gradient >= margin
        # The floor is a fraction of the region's largest model brightness, over every
        # pixel of the region.  A saturated or missing bright part then leaves the floor
        # where it is, and the faint pixels below it stay out of the fit.
        top = max(float(ring_signal[in_region].max()), 0.0)
        # The model floor is eroded on the region's own pixels.  Pixels excluded by the
        # data, such as outliers, bad pixels, and bodies, then do not widen by the margin
        # twice.
        bright = in_region & (ring_signal >= MODEL_FLOOR_FRACTION * top) & (ring_signal > 0.0)
        clear = _erode(bright, margin)
        candidates = clear & away & inside
        clean = candidates & basis.real_unclipped
        factor, count, reason = fit_region(observed, ring_signal, radius, clean)
        if factor is not None:
            reason = _clipped_contradiction(
                observed, ring_signal, candidates, basis.real_unclipped, factor
            )
            if reason is not None:
                factor = None
        pixels[region] = count
        if factor is None:
            reasons[region] = str(reason)
        else:
            factors[region] = factor
    return RingBrightness(factors=factors, reasons=reasons, pixels=pixels), built.regions


def measure_ring_factors(
    obs: ObsSnapshotInst,
    scene: Mapping[str, Any],
    *,
    planet: str,
    time: float,
    radii_km: tuple[float, float],
    planted_offset_vu: tuple[float, float],
    offset_known: bool,
    config: Config,
    catalog_longitude_deg: float = 0.0,
    light_time_s: float = 0.0,
    height_shift: tuple[float, float] = (0.0, 0.0),
) -> RingBrightness:
    """Measure each region's brightness factor on the real frame, through the twin's scene.

    The first pass draws every region.  The twin draws only the measured regions.  The
    sheet beside an omitted region differs from the sheet drawn in the first pass.  For
    example, the window of the Huygens gap, in the Cassini Division, reaches into the B
    ring.  So when a region shaping the first model is not measured, the measured regions
    are drawn alone and fitted a second time.  That holds for a region without detector
    pixels too, such as the Cassini Division beside a frame on the outer B ring.  That
    pass reads the real frame's sky away from every region, omitted regions included.  A
    region that fails the second pass is dropped, and its reason states that the second
    pass failed it.  The fit stops after the second pass.

    The drawings that do not depend on the regions fitted, which are every region, the
    bodies without the rings, and the blank sky, are drawn once, as are the radius map and
    the real frame's clipped pixels.  The second pass draws only its own regions.

    The real frame is read on a scale linear in the light
    (:meth:`~spindoctor.obs.obs_snapshot_inst.ObsSnapshotInst.linear_data`).  When its
    pixels cannot be put on that scale, no model is drawn, and every region takes the
    reason.

    Parameters:
        obs: The real observation.
        scene: The twin's scene with its ring plane and planet, and without ring features.
        planet: The ring planet's name.
        time: The scene's time, in TDB seconds.
        radii_km: The innermost and outermost ring-plane radius of the view, in km.
        planted_offset_vu: The planted ``(dv, du)`` pointing error, in pixels.
        offset_known: Whether the offset is the frame's navigated one.  When it is not, the
            model may sit far from the real frame, and the margins grow.
        config: The configuration.
        catalog_longitude_deg: The longitude of the scene's origin in the catalog's frame,
            in degrees.  The default is 0.
        light_time_s: The light time from the rings to the camera, in seconds.  It
            advances the model's orbits to the light's departure from the rings.  The
            default is 0.
        height_shift: The view's ``(p, q)``, which turns an edge's height into a radial
            shift (:meth:`~spindoctor.sim.twin_rings.RingPlane.height_shift`).  The
            default of ``(0, 0)`` leaves the heights out.

    Returns:
        The factors, the reasons, and the clean pixel counts.
    """
    try:
        real = obs.linear_data()
    except ValueError as error:
        reason = f'the real frame cannot be compared with the model: {error}'
        return RingBrightness(
            factors={}, reasons=dict.fromkeys(SATURN_RING_REGIONS, reason), pixels={}
        )
    basis = _draw_basis(
        obs,
        scene,
        real=real,
        planet=planet,
        time=time,
        radii_km=radii_km,
        planted_offset_vu=planted_offset_vu,
        config=config,
        catalog_longitude_deg=catalog_longitude_deg,
        light_time_s=light_time_s,
        height_shift=height_shift,
    )

    def fit(regions: Sequence[str]) -> tuple[RingBrightness, tuple[str, ...]]:
        return _fit_pass(
            obs,
            scene,
            regions,
            basis=basis,
            time=time,
            radii_km=radii_km,
            offset_known=offset_known,
            config=config,
            catalog_longitude_deg=catalog_longitude_deg,
            light_time_s=light_time_s,
            height_shift=height_shift,
        )

    first, shaping = fit(tuple(SATURN_RING_REGIONS))
    if not first.factors or set(shaping) <= set(first.factors):
        return first
    second, _shaping = fit(tuple(first.factors))
    reasons = dict(first.reasons)
    for region in first.factors:
        if region not in second.factors:
            reasons[region] = (
                f'{second.reasons.get(region, "it was not measured")} (the second pass, drawn '
                'without the regions that cannot be measured)'
            )
    return RingBrightness(
        factors=second.factors, reasons=reasons, pixels={**first.pixels, **second.pixels}
    )
