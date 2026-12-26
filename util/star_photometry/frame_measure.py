"""Measure one star-field frame: an independent pointing fix, then every catalog star at it.

This module is instrument-neutral.  A per-instrument program in this package supplies the
observation (read through the navigator's own reader, so star positions are the navigator's),
the image the photometry is measured on and the mapping into it, the frame's photometric
state (filter, gain state, readout mode, exposure), and the measurement parameters.  This
module queries the catalog deep, finds the pointing most catalog stars agree on without the
navigator's star techniques (leaving out stars behind a body), and measures every catalog
star at the pointing.

The deep query keeps and orders the catalog's stars by Johnson V, never by the camera
magnitude, whose color term is one of the things these measurements fit: a list chosen with
the configured color term would change with it.  A query that stops at the star budget of
:func:`deep_config` holds the budget's brightest stars and stops short of the deep limit, so
the record marks the frame ``budget_reached`` and the fit leaves it out.  The query reports
the stop itself, since its last steps can leave the list shorter than the budget.

A camera whose parameters set ``width_agree_px`` also gets the width rule: when the strict
fix is refused, a looser vote may fix the frame for the star width alone, and its stars are
recorded under ``width_stars``, never ``stars`` (:func:`width_accepts` is the sharpness test).

The record also holds the galactic latitude of the frame's center, from the frame's pointing
(:func:`galactic_latitude`): a field near the galactic plane holds stars below the catalog's
depth and stars reddened by dust, and the fit can leave such frames out.

For each star the record holds what the limit and PSF fits need:

* the catalog's magnitude, and the star's Johnson V and B where the catalog holds them;
* detection statistics on the navigator's image, high-passed (peak SNR, pixels above three
  sigma);
* background-subtracted aperture DN on the photometric image in two apertures, the smaller for
  photometry and the larger for the aperture correction;
* the exclusion flags (saturated, blended, behind a body or ring, near an edge, smeared);
* whether a body or ring hides the star (``occluded``), which the conflict cannot always
  show: a star with a conflict, such as an overlap, keeps it;
* for stars bright enough, a pixel-integrated Gaussian fit and encircled-energy radii.

:func:`run_frames` runs a frame list in a process pool, appending one JSON line per frame, and
skips frames an earlier run already measured, so an interrupted run resumes; a frame that
failed is tried again.
"""

from __future__ import annotations

import json
import math
import multiprocessing
import tempfile
import traceback
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import scipy.ndimage
from astropy import units
from astropy.coordinates import SkyCoord
from numpy.typing import NDArray
from oops import Meshgrid
from oops.backplane import Backplane
from scipy.spatial import cKDTree
from util.star_photometry.star_field import (
    aperture_photometry,
    detect_peaks,
    detection_test,
    encircled_energy_radii,
    fit_gaussian_psf,
    highpass,
    robust_sigma,
)
from util.star_photometry.star_pointing import PointingFix, apply_fix, find_pointing

from spindoctor.config.config import Config
from spindoctor.nav_model.stars.catalog import search_catalogs
from spindoctor.obs import ObsSnapshotInst

__all__ = [
    'FrameInput',
    'MeasureParams',
    'deep_config',
    'elongation_reason',
    'fix_reason',
    'galactic_latitude',
    'measure_frame',
    'run_frames',
]

FloatArray = NDArray[np.float64]

#: The smallest number of agreeing stars of a frame's pointing fix that a fit may rest on.
MIN_FIX_AGREE = 5

#: The largest RMS of a pointing fix's agreeing stars that a fit may rest on (frame pixels).
MAX_FIX_SPREAD_PX = 0.7

#: Frames centered closer to the galactic plane than this (degrees) are left out of a fit:
#: crowding and dust reddening bias their stars (operator ruling, #1334).
MIN_GALACTIC_LATITUDE_DEG = 5.0

#: A frame whose fitted stars' median ratio of major to minor PSF axis exceeds this is
#: smeared, whatever the predicted motion says: the reconstructed attitude can miss a drift.
MAX_ELONGATION = 1.5

#: The fewest fitted stars the elongation test needs.
MIN_ELONGATION_STARS = 3

#: Offset between the navigator's pixel-corner coordinates and array-index coordinates.
_CORNER_TO_INDEX = 0.5

#: Detection criterion: peak SNR at least this ...
DETECT_MIN_PEAK_SNR = 7.0

#: ... with at least this many pixels of the counting box above three sigma.
DETECT_MIN_PIXELS_ABOVE_3_SIGMA = 3


@dataclass(frozen=True)
class FrameInput:
    """One frame to measure and its photometric state, from the PDS3 index.

    Attributes:
        image_id: The image's name, unique within the instrument.
        path: The image the navigator reads.
        camera: The camera key (for example ``'NAC'``).
        filter_name: The filter as the index spells it.
        gain_state: The gain state as the index spells it.
        mode: The readout, summation, or binning mode.
        texp: Exposure in seconds.
        extra: Further index fields worth keeping with the record.
    """

    image_id: str
    path: str
    camera: str
    filter_name: str
    gain_state: str
    mode: str
    texp: float
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MeasureParams:
    """Measurement parameters for one camera and mode.

    Attributes:
        catalog_depth_mag: The catalog is queried to the navigator's current limit plus this.
        highpass_size: Median window of the high-pass filter (navigator-image pixels).
        smooth_sigma: Peak-finding smoothing sigma, about the star sigma (pixels).
        peak_threshold_snr: Peak-finding threshold in smoothed-image noise units.
        edge_px: Peaks and stars closer than this to a border are ignored.
        max_peaks: Peaks searched by the pointing vote.
        max_vote_stars: The brightest this-many unoccluded catalog stars vote.
        search_px: Largest pointing offset searched on each axis.
        vote_bin_px: Pointing vote bin size.
        agree_px: Agreement radius of the pointing fix.
        min_agree: Fewest agreeing stars an accepted fix needs.
        max_chance_probability: Largest chance probability an accepted fix may have.
        detect_search_px: Peak search radius of the detection test.
        noise_inner: Inner radius of the detection test's noise annulus.
        noise_outer: Outer radius of the detection test's noise annulus.
        box_half: Half-size of the detection test's counting box.
        aperture_px: Photometry aperture radius (photometric-image pixels).
        big_aperture_px: Aperture-correction aperture radius.
        sky_inner: Sky annulus inner radius.
        sky_outer: Sky annulus outer radius.
        blend_px: A star with a catalog neighbor within this distance (navigator pixels) ...
        blend_dmag: ... no more than this many magnitudes fainter than it is blended.
        saturation_dn: A photometric-image pixel at or above this is saturated.
        max_smear_px: Stars smeared further than this during the exposure are flagged.
        psf_min_snr: Stars at least this peak SNR, unsaturated and isolated, get a PSF fit.
        psf_half: Half-size of the PSF-fit cutout.
        ee_r_max: Outer radius of the encircled-energy profile.
        ee_n_bins: Radial bins of the encircled-energy profile.
        highpass_subsample: Pixel step of the high-pass filter's median (see
            :func:`util.star_photometry.star_field.highpass`).
        missing_value: A photometric-image pixel at or below this value is missing data (a
            lost line or a part of the frame not returned); a star with one in its large
            aperture or sky annulus is flagged ``no_data``.  None when every value is data.
        max_peaks_per_line: Peaks on an image line or column holding more of them than this
            are dropped as a defective line (see
            :func:`util.star_photometry.star_field.detect_peaks`); a camera whose star fields
            hold several stars above the threshold on most lines raises it.
        width_agree_px: The width rule's agreement radius, looser than ``agree_px``: a width
            needs each peak to be a catalog star, not the pointing to a few tenths of a pixel.
            None leaves the width rule off.
        width_min_agree: Fewest agreeing stars of the width rule's fix.  Its chance bound is
            ``max_chance_probability``, as the strict fix's.
        width_match_px: A star's peak must lie within this distance of its predicted position
            under the width rule's fix (the pointing uncertainty of that fix).
        width_min_sigma: A star narrower than this (fitted circular sigma, pixels) is taken for
            a cosmic ray, whose core is sharper than the optics allow.
        width_max_residual: A star whose fit leaves a residual (rms over the peak) above this is
            taken for a blemish or a blend.
        width_max_axis_ratio: A source whose elliptical fit is more elongated than this
            (major over minor sigma) is taken for a cosmic-ray track or a blemish.
    """

    catalog_depth_mag: float
    highpass_size: int
    smooth_sigma: float
    peak_threshold_snr: float
    edge_px: int
    max_peaks: int
    max_vote_stars: int
    search_px: float
    vote_bin_px: float
    agree_px: float
    min_agree: int
    max_chance_probability: float
    detect_search_px: float
    noise_inner: float
    noise_outer: float
    box_half: int
    aperture_px: float
    big_aperture_px: float
    sky_inner: float
    sky_outer: float
    blend_px: float
    blend_dmag: float
    saturation_dn: float
    max_smear_px: float
    psf_min_snr: float
    psf_half: int
    ee_r_max: float
    ee_n_bins: int
    highpass_subsample: int = 1
    missing_value: float | None = None
    max_peaks_per_line: int = 4
    width_agree_px: float | None = None
    width_min_agree: int = 2
    width_match_px: float = 3.0
    width_min_sigma: float = 0.6
    width_max_residual: float = 0.15
    width_max_axis_ratio: float = 2.0


#: Maps navigator-image array-index positions to photometric-image positions.
PhotMap = Callable[[FloatArray, FloatArray], tuple[FloatArray, FloatArray]]


def deep_config(max_stars: int) -> Config:
    """Return the default configuration with the catalog's star budget raised.

    Parameters:
        max_stars: The catalog reduction's star budget.

    Returns:
        A loaded configuration whose ``sky.stars.max_stars`` is ``max_stars``.
    """
    config = Config()
    config.read_config()
    with tempfile.TemporaryDirectory() as tmp:
        override = Path(tmp) / 'deep.yaml'
        override.write_text(f'sky:\n  stars:\n    max_stars: {max_stars}\n')
        config.update_config(override)
    return config


def galactic_latitude(obs: ObsSnapshotInst) -> float:
    """Return the galactic latitude of the frame's center, from the frame's pointing.

    Parameters:
        obs: The observation.

    Returns:
        The latitude in degrees, positive north of the galactic plane.
    """
    ra, dec = obs.center_ra_dec(apparent=False)
    center = SkyCoord(ra=ra * units.rad, dec=dec * units.rad, frame='icrs')
    return float(center.galactic.b.deg)


def fix_reason(record: dict[str, Any]) -> str:
    """Return why a frame's pointing fix cannot carry a star fit, or ``''`` when it can.

    Parameters:
        record: The frame's record from :func:`measure_frame`.

    Returns:
        ``'frame_budget_reached'`` for a frame whose catalog query reached its star budget,
        ``'frame_near_galactic_plane'`` for a frame centered within
        ``MIN_GALACTIC_LATITUDE_DEG`` of the galactic plane, ``'frame_fix_refused'`` for a
        pointing fix refused or resting on fewer than ``MIN_FIX_AGREE`` stars,
        ``'frame_fix_loose'`` for one whose agreeing stars spread more than
        ``MAX_FIX_SPREAD_PX``, else ``''``.
    """
    if record['budget_reached']:
        return 'frame_budget_reached'
    if abs(record['galactic_latitude']) < MIN_GALACTIC_LATITUDE_DEG:
        return 'frame_near_galactic_plane'
    fix = record['fix']
    if not fix['accepted'] or fix['n_agree'] < MIN_FIX_AGREE:
        return 'frame_fix_refused'
    if fix['spread_px'] > MAX_FIX_SPREAD_PX:
        return 'frame_fix_loose'
    return ''


def elongation_reason(stars: list[dict[str, Any]]) -> str:
    """Return ``'frame_elongated'`` for a frame whose stars are smeared, else ``''``.

    A frame's stars are elongated when the median ratio of the fitted major to minor
    axis, over at least ``MIN_ELONGATION_STARS`` stars, exceeds ``MAX_ELONGATION``: a
    motion the predicted smear misses.

    Parameters:
        stars: The frame's star records, with their ``psf`` fits where measured.

    Returns:
        The reason, or ``''``.
    """
    axes = [
        s['psf']['sigma_major'] / s['psf']['sigma_minor']
        for s in stars
        if s.get('psf') is not None and s['psf']['sigma_minor'] > 0.0
    ]
    if len(axes) >= MIN_ELONGATION_STARS and float(np.median(axes)) > MAX_ELONGATION:
        return 'frame_elongated'
    return ''


def _identity_map(v: FloatArray, u: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return positions unchanged.

    Parameters:
        v: Lines.
        u: Samples.

    Returns:
        ``(v, u)``.
    """
    return v, u


def measure_frame(
    obs: ObsSnapshotInst,
    frame: FrameInput,
    params: MeasureParams,
    *,
    config: Config,
    phot_image: FloatArray | None = None,
    phot_map: PhotMap | None = None,
) -> dict[str, Any]:
    """Measure one frame.

    Parameters:
        obs: The observation, read through the navigator's reader with ``config``.
        frame: The frame and its photometric state.
        params: The measurement parameters.
        config: The configuration (with a raised star budget, see :func:`deep_config`).
        phot_image: The image photometry is measured on; the navigator's image when None.
        phot_map: Maps navigator-image positions into ``phot_image``; identity when None.

    Returns:
        A JSON-serializable record: the frame, the navigator's current limit, whether the
        catalog list reached the star budget, the galactic latitude of the frame's center,
        the pointing fix, and one entry per catalog star measured (only when the fix was
        accepted).
    """
    nav = np.asarray(obs.data, dtype=np.float64)
    phot = nav if phot_image is None else np.asarray(phot_image, dtype=np.float64)
    to_phot = _identity_map if phot_map is None else phot_map
    current_limit = float(obs.star_max_usable_vmag())
    deep_limit = current_limit + params.catalog_depth_mag
    # reduce_catalogs caps its query at the observation's limit; raise it for the query only.
    # It also keeps, orders, and trims the stars by camera magnitude, which reads the color
    # term these measurements are used to fit; with the term at zero for the query, a
    # frame's list holds the same stars whatever color term the configuration gives.
    navigator_limit = obs.star_max_usable_vmag
    navigator_color_term = obs.star_color_term
    obs.star_max_usable_vmag = lambda: deep_limit  # type: ignore[method-assign]
    obs.star_color_term = lambda: 0.0  # type: ignore[method-assign]
    try:
        search = search_catalogs(obs, config)
    finally:
        obs.star_max_usable_vmag = navigator_limit  # type: ignore[method-assign]
        obs.star_color_term = navigator_color_term  # type: ignore[method-assign]
    stars = search.stars
    record: dict[str, Any] = {
        'frame': asdict(frame),
        'current_limit': current_limit,
        'deep_limit': deep_limit,
        'n_catalog': len(stars),
        # A search that stopped at the budget stops short of the deep limit, so its stars'
        # blend flags and sky annuli can miss real neighbors.  The search reports the stop
        # itself: later steps of the search can shorten the list below the budget.
        'budget_reached': search.budget_reached,
        'galactic_latitude': galactic_latitude(obs),
        'shape': list(nav.shape),
    }
    pv = np.array([float(s.v) - _CORNER_TO_INDEX for s in stars])
    pu = np.array([float(s.u) - _CORNER_TO_INDEX for s in stars])
    vmag = np.array([float(s.vmag) if s.vmag is not None else np.inf for s in stars])

    hp = highpass(nav, params.highpass_size, subsample=params.highpass_subsample)
    peaks = detect_peaks(
        hp,
        smooth_sigma=params.smooth_sigma,
        threshold_snr=params.peak_threshold_snr,
        edge=params.edge_px,
        max_peaks=params.max_peaks,
        max_per_line=params.max_peaks_per_line,
    )
    record['n_peaks'] = int(peaks.v.size)
    record['hp_noise'] = robust_sigma(hp.ravel())

    margin = params.search_px
    behind_body, occluded = _occlusion_masks(obs, config, margin_px=margin)
    # A star behind a body cannot confirm a pointing, so it does not vote.  A star inside a
    # ring annulus still votes: the annuli of the narrow-ring systems span mostly empty
    # space, and stars seen between the rings confirm real fixes.
    near = np.array(
        [
            k
            for k in np.nonzero(
                (pv > -margin)
                & (pv < nav.shape[0] + margin)
                & (pu > -margin)
                & (pu < nav.shape[1] + margin)
            )[0]
            if not behind_body(float(pv[k]), float(pu[k]))
        ],
        dtype=np.intp,
    )
    voters = near[np.argsort(vmag[near])][: params.max_vote_stars]
    center = ((nav.shape[0] - 1) / 2.0, (nav.shape[1] - 1) / 2.0)
    fix = find_pointing(
        pv[voters],
        pu[voters],
        peaks,
        center_vu=center,
        search_px=params.search_px,
        vote_bin_px=params.vote_bin_px,
        agree_px=params.agree_px,
        min_agree=params.min_agree,
        max_chance_probability=params.max_chance_probability,
    )
    record['fix'] = _fix_record(fix, voters, vmag)
    context = _StarContext(
        stars=stars,
        pv=pv,
        pu=pu,
        vmag=vmag,
        center=center,
        nav=nav,
        hp=hp,
        phot=phot,
        to_phot=to_phot,
        occluded=occluded,
    )
    if fix.accepted:
        record['stars'] = _measure_stars(context, fix, voters, params, width_only=False)
        record['sky_sigma_phot'] = _median_sky_sigma(record['stars'])
        return record
    if params.width_agree_px is None:
        return record
    # The width rule: a width needs only that each peak be a catalog star, not the pointing to
    # a few tenths of a pixel, so a looser pairing (still held to the chance bound) may fix the
    # frame when the strict one cannot.  Its stars are kept apart from the frame's ``stars``,
    # which the limit and zero-point fits read.
    loose = find_pointing(
        pv[voters],
        pu[voters],
        peaks,
        center_vu=center,
        search_px=params.search_px,
        vote_bin_px=params.vote_bin_px,
        agree_px=params.width_agree_px,
        min_agree=params.width_min_agree,
        max_chance_probability=params.max_chance_probability,
    )
    record['width_fix'] = _fix_record(loose, voters, vmag)
    if loose.accepted:
        record['width_stars'] = _measure_stars(context, loose, voters, params, width_only=True)
    return record


def _fix_record(fix: PointingFix, voters: NDArray[np.intp], vmag: FloatArray) -> dict[str, Any]:
    """Return a pointing fix as a record, its agreeing stars as catalog-list indexes.

    Parameters:
        fix: The fix.
        voters: The catalog-list index of each voting star, in the fix's order.
        vmag: V magnitude of every catalog star.

    Returns:
        The record.
    """
    out = asdict(fix)
    agreeing_global = [int(voters[k]) for k in fix.agreeing]
    out['agreeing'] = agreeing_global
    out['agreeing_vmag'] = [float(vmag[k]) for k in agreeing_global]
    return out


@dataclass(frozen=True)
class _StarContext:
    """What measuring a frame's stars at a fix reads, which does not depend on the fix.

    Attributes:
        stars: The catalog stars.
        pv: Predicted line of each catalog star.
        pu: Predicted sample of each catalog star.
        vmag: V magnitude of each catalog star.
        center: The field center.
        nav: The navigator's image.
        hp: The navigator's image, high-passed.
        phot: The photometric image.
        to_phot: Maps navigator-image positions into ``phot``.
        occluded: Whether a body or ring hides a predicted position.
    """

    stars: list[Any]
    pv: FloatArray
    pu: FloatArray
    vmag: FloatArray
    center: tuple[float, float]
    nav: FloatArray
    hp: FloatArray
    phot: FloatArray
    to_phot: PhotMap
    occluded: Callable[[float, float], bool]


def _measure_stars(
    context: _StarContext,
    fix: PointingFix,
    voters: NDArray[np.intp],
    params: MeasureParams,
    *,
    width_only: bool,
) -> list[dict[str, Any]]:
    """Measure every catalog star inside the field at a pointing fix.

    Parameters:
        context: The frame's stars and images.
        fix: The accepted fix.
        voters: The catalog-list index of each voting star, in the fix's order.
        params: Measurement parameters.
        width_only: Whether the fix is the width rule's looser one, which widens the
            detection search to ``width_match_px``.

    Returns:
        One record per star.
    """
    nav, hp, phot = context.nav, context.hp, context.phot
    pv, pu, vmag = context.pv, context.pu, context.vmag
    tv, tu = apply_fix(fix, pv, pu, context.center)
    inside = np.nonzero(
        (tv >= params.edge_px)
        & (tv < nav.shape[0] - params.edge_px)
        & (tu >= params.edge_px)
        & (tu < nav.shape[1] - params.edge_px)
    )[0]
    # A star with a conflict (such as STAR, for an overlap) keeps it, so whether a body or
    # ring hides the star is also kept on its own.
    hidden = {int(k) for k in inside if context.occluded(float(pv[k]), float(pu[k]))}
    for k in hidden:
        if not context.stars[k].conflicts:
            context.stars[k].conflicts = 'BODY OR RING'
    phot_v, phot_u = context.to_phot(tv[inside], tu[inside])
    hp_levels = np.unique(hp[np.isfinite(hp)])
    phot_levels = np.unique(phot[np.isfinite(phot)])
    blended = _blend_flags(tv, tu, vmag, inside, params)
    agreeing = {int(voters[k]) for k in fix.agreeing}
    return [
        _measure_star(
            int(k),
            context.stars[k],
            float(tv[k]),
            float(tu[k]),
            float(phot_v[j]),
            float(phot_u[j]),
            nav=nav,
            hp=hp,
            phot=phot,
            hp_levels=hp_levels,
            phot_levels=phot_levels,
            blended=blended[j],
            agreeing=int(k) in agreeing,
            params=params,
            width_only=width_only,
        )
        | {'occluded': int(k) in hidden}
        for j, k in enumerate(inside)
    ]


def _blend_flags(
    v: FloatArray, u: FloatArray, vmag: FloatArray, members: NDArray[np.intp], params: MeasureParams
) -> list[bool]:
    """Return whether each member star is blended with another catalog star.

    A neighbor blends a star when it lies within ``blend_px`` and is no more than
    ``blend_dmag`` fainter.  A k-d tree of every catalog star, built once per frame, proposes
    each star's neighbors, so a frame of N stars costs about N log N rather than N squared.
    The tree is queried slightly past ``blend_px`` so that rounding in its distances cannot drop
    a neighbor, and the test then reads the same distances a scan of every star reads.

    Parameters:
        v: Fixed lines of every catalog star.
        u: Fixed samples of every catalog star.
        vmag: V magnitudes of every catalog star.
        members: The indexes of the stars to test.
        params: Measurement parameters.

    Returns:
        One flag per member, in order.
    """
    if members.size == 0:
        return []
    tree = cKDTree(np.column_stack((v, u)))
    candidates = tree.query_ball_point(
        np.column_stack((v[members], u[members])), params.blend_px * (1.0 + 1e-9)
    )
    flags = []
    for k, found in zip(members, candidates, strict=True):
        near = np.array([j for j in found if j != k], dtype=np.intp)
        dist = np.hypot(v[near] - v[k], u[near] - u[k])
        bright_enough = vmag[near] <= vmag[k] + params.blend_dmag
        flags.append(bool(np.any((dist <= params.blend_px) & bright_enough)))
    return flags


#: Pixel step of the occlusion grid (the navigator's own check tests each star separately,
#: which costs a backplane per star; one coarse grid per frame serves every star).
_OCCLUSION_STEP_PX = 4


def _occlusion_masks(
    obs: ObsSnapshotInst, config: Config, *, margin_px: float
) -> tuple[Callable[[float, float], bool], Callable[[float, float], bool]]:
    """Return tests of whether a predicted star position is behind a body, or a body or ring.

    The bodies are the closest planet and its configured satellites; the rings are the
    planet's ``sky.stars.ring_occlusion_radii_km`` annuli, as in the navigator's own check.  The
    grid samples the field every ``_OCCLUSION_STEP_PX`` pixels, padded by ``margin_px`` so
    that stars predicted outside the field (which a pointing offset can bring inside) are
    covered, and is dilated by ``sky.stars.body_conflict_margin``.  Positions are tested where the
    catalog predicts them: a pointing error moves a star and the body in front of it together.

    Parameters:
        obs: The observation.
        config: The configuration.
        margin_px: Padding of the grid beyond the field on every side.

    Returns:
        Two functions of a predicted array-index position ``(v, u)``: the first returns True
        when the star there is behind a body, the second when it is behind a body or inside
        a ring annulus.
    """
    planet = obs.closest_planet
    if planet is None:
        return (lambda _v, _u: False), (lambda _v, _u: False)
    step = _OCCLUSION_STEP_PX
    nv, nu = obs.data.shape
    origin = (-margin_px, -margin_px)
    limit = (nu + margin_px, nv + margin_px)
    meshgrid = Meshgrid.for_fov(obs.fov, origin=origin, limit=limit, undersample=step, swap=True)
    backplane = Backplane(obs, meshgrid)
    shape = meshgrid.shape
    body_mask = np.zeros(shape, dtype=bool)
    # Test only the bodies near the padded field: a backplane caches every array it computes,
    # and a planet with dozens of satellites would otherwise hold gigabytes per frame.
    # Every FOV the camera readers build is a FlatFOV or a subclass, which carries uv_scale.
    scale = float(np.mean(obs.fov.uv_scale.vals))  # type: ignore[attr-defined]
    nearby = obs.inventory([planet, *config.satellites(planet)], expand=margin_px * scale)
    for body in nearby:
        hit = backplane.where_intercepted(body)
        body_mask |= np.broadcast_to(np.asarray(hit.vals, dtype=bool), shape)
    mask = body_mask.copy()
    annuli = config.sky.stars.ring_occlusion_radii_km.get(planet.upper(), ())
    if config.sky.stars.ring_occlusion_enabled and annuli:
        radii = backplane.ring_radius(f'{planet.lower()}:ring')
        values = np.broadcast_to(np.asarray(radii.vals, dtype=np.float64), shape)
        valid = ~np.broadcast_to(np.asarray(radii.mask, dtype=bool), shape)
        for inner, outer in annuli:
            mask |= valid & (values >= inner) & (values <= outer)
    grow = math.ceil(float(config.sky.stars.body_conflict_margin) / step) + 1

    def tester(grid: NDArray[np.bool_]) -> Callable[[float, float], bool]:
        dilated = scipy.ndimage.binary_dilation(grid, iterations=grow)

        def occluded(v: float, u: float) -> bool:
            iv = math.floor((v + _CORNER_TO_INDEX + margin_px) / step)
            iu = math.floor((u + _CORNER_TO_INDEX + margin_px) / step)
            if 0 <= iv < shape[0] and 0 <= iu < shape[1]:
                return bool(dilated[iv, iu])
            return False

        return occluded

    return tester(body_mask), tester(mask)


def _median_sky_sigma(star_records: list[dict[str, Any]]) -> float | None:
    """Return the median sky-annulus sigma of the measured stars, the frame's DN noise.

    Parameters:
        star_records: The per-star records.

    Returns:
        The median, or None when no star was measured.
    """
    values = [s['sky_sigma'] for s in star_records if s.get('sky_sigma') is not None]
    return float(np.median(values)) if values else None


def _measure_star(
    index: int,
    star: Any,
    v: float,
    u: float,
    phot_v: float,
    phot_u: float,
    *,
    nav: FloatArray,
    hp: FloatArray,
    phot: FloatArray,
    hp_levels: FloatArray,
    phot_levels: FloatArray,
    blended: bool,
    agreeing: bool,
    params: MeasureParams,
    width_only: bool = False,
) -> dict[str, Any]:
    """Measure one catalog star at its fixed position.

    Parameters:
        index: The star's index in the frame's catalog list.
        star: The catalog star record.
        v: Fixed line in the navigator's image (array-index coordinates).
        u: Fixed sample in the navigator's image.
        phot_v: The same position in the photometric image.
        phot_u: The same position in the photometric image.
        nav: The navigator's image.
        hp: The navigator's image, high-passed.
        phot: The photometric image.
        hp_levels: The distinct finite values of ``hp``, in increasing order.
        phot_levels: The distinct finite values of ``phot``, in increasing order.
        blended: Whether another catalog star blends it (see :func:`_blend_flags`).
        agreeing: Whether the star was one of the pointing fix's agreeing stars.
        params: Measurement parameters.
        width_only: Whether the fix is the width rule's looser one, which widens the
            detection search to ``width_match_px``.

    Returns:
        The star's record.
    """
    smear = math.hypot(float(star.move_v), float(star.move_u))
    out: dict[str, Any] = {
        'index': index,
        'vmag': float(star.vmag),
        'johnson_v': None if star.johnson_mag_faked else _float_or_none(star.johnson_mag_v),
        'bmag': None if star.johnson_mag_faked else _float_or_none(star.johnson_mag_b),
        # The color the navigator gives the star, measured or faked from its star class.
        'b_minus_v': float(star.johnson_mag_b) - float(star.johnson_mag_v),
        'catalog': str(star.catalog_name),
        'photometry_saturated': bool(star.photometry_saturated),
        'v': v,
        'u': u,
        'conflict': str(star.conflicts or ''),
        'blended': blended,
        'smear_px': smear,
        'smeared': smear > params.max_smear_px,
        'agreeing': agreeing,
    }
    det = detection_test(
        hp,
        v,
        u,
        search_px=params.width_match_px if width_only else params.detect_search_px,
        noise_inner=params.noise_inner,
        noise_outer=params.noise_outer,
        box_half=params.box_half,
        levels=hp_levels,
    )
    if det is not None:
        snr, n3, peak_v, peak_u = det
        out.update(
            peak_snr=snr,
            n_above_3_sigma=n3,
            detected=bool(snr >= DETECT_MIN_PEAK_SNR and n3 >= DETECT_MIN_PIXELS_ABOVE_3_SIGMA),
            peak_v=peak_v,
            peak_u=peak_u,
        )
    small = aperture_photometry(
        phot,
        phot_v,
        phot_u,
        radius=params.aperture_px,
        sky_inner=params.sky_inner,
        sky_outer=params.sky_outer,
        levels=phot_levels,
    )
    big = aperture_photometry(
        phot,
        phot_v,
        phot_u,
        radius=params.big_aperture_px,
        sky_inner=params.sky_inner,
        sky_outer=params.sky_outer,
        levels=phot_levels,
    )
    if small is not None and big is not None:
        out.update(
            flux=small.flux,
            flux_sigma=small.flux_sigma,
            flux_big=big.flux,
            flux_big_sigma=big.flux_sigma,
            sky=small.sky,
            sky_sigma=small.sky_sigma,
            max_dn=big.max_value,
            saturated=bool(big.max_value >= params.saturation_dn),
            no_data=bool(
                params.missing_value is not None and big.min_value <= params.missing_value
            ),
        )
    clean = (
        det is not None
        and small is not None
        and out['peak_snr'] >= params.psf_min_snr
        and not out.get('saturated', True)
        and not out.get('no_data', False)
        and not out['blended']
        and not out['smeared']
        and out['conflict'] == ''
    )
    if clean:
        _add_psf(out, nav, params)
    if params.width_agree_px is not None:
        out['width_ok'] = width_accepts(out, params)
    return out


def width_accepts(star: dict[str, Any], params: MeasureParams) -> bool:
    """Return whether a measured star passes the width rule's sharpness test.

    The star must be detected (the fit is attempted on peak signal-to-noise alone, which a
    single spiked pixel can reach), and isolated, unsaturated, and unsmeared, with a PSF fit
    whose circular sigma is at least ``width_min_sigma`` (a
    cosmic ray is sharper than the optics), whose residual is at most ``width_max_residual``,
    and whose elliptical axes differ by at most ``width_max_axis_ratio`` (a track or blemish
    is elongated).  The fitted center must also lie within ``width_match_px`` of the predicted
    position: the detection search picks the brightest pixel inside its disk, which can be
    the wing of a source outside it, and the fit may then move on to that source.

    Parameters:
        star: The star's record, with its ``psf`` entry when the fit was attempted.
        params: Measurement parameters.

    Returns:
        True when the star counts toward the width.
    """
    psf = star.get('psf')
    if psf is None or not star.get('detected', False):
        return False
    offset = math.hypot(psf['center_v'] - star['v'], psf['center_u'] - star['u'])
    return bool(
        offset <= params.width_match_px
        and psf['sigma'] >= params.width_min_sigma
        and psf['sigma'] < params.psf_half - 1
        and psf['rms_residual'] <= params.width_max_residual
        and psf['sigma_major'] <= params.width_max_axis_ratio * psf['sigma_minor']
    )


def _add_psf(out: dict[str, Any], nav: FloatArray, params: MeasureParams) -> None:
    """Fit the star's PSF on the navigator's image and add the fit to its record.

    Parameters:
        out: The star's record, which holds the detection peak; updated in place.
        nav: The navigator's image.
        params: Measurement parameters.
    """
    fit = fit_gaussian_psf(nav, out['peak_v'], out['peak_u'], half=params.psf_half)
    if fit is None:
        return
    ee50, ee80 = encircled_energy_radii(
        nav, fit.center_v, fit.center_u, r_max=params.ee_r_max, n_bins=params.ee_n_bins
    )
    out['psf'] = {**asdict(fit), 'ee50': ee50, 'ee80': ee80}


def _float_or_none(value: Any) -> float | None:
    """Return ``value`` as a float, or None when it is None or not finite.

    Parameters:
        value: The value.

    Returns:
        The float or None.
    """
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _done_ids(out_path: Path) -> set[str]:
    """Return the image IDs an earlier run measured in ``out_path``.

    A frame with only error records is left out, so a run tries it again.

    Parameters:
        out_path: The JSON-lines output.

    Returns:
        The IDs.
    """
    if not out_path.exists():
        return set()
    with out_path.open() as fh:
        records = [json.loads(line) for line in fh if line.strip()]
    return {r['frame']['image_id'] for r in records if 'error' not in r}


def _guarded(worker: Callable[[FrameInput], dict[str, Any]], frame: FrameInput) -> dict[str, Any]:
    """Run ``worker`` on one frame, turning an exception into an error record.

    Parameters:
        worker: The per-frame measurement.
        frame: The frame.

    Returns:
        The worker's record, or ``{'frame': ..., 'error': traceback}``.
    """
    try:
        return worker(frame)
    except Exception:  # A failing frame is recorded and the run continues.
        return {'frame': asdict(frame), 'error': traceback.format_exc()[-3000:]}


def run_frames(
    frames: Iterable[FrameInput],
    worker: Callable[[FrameInput], dict[str, Any]],
    out_path: Path,
    *,
    workers: int,
) -> int:
    """Measure frames in a process pool, appending one JSON line per frame to ``out_path``.

    A frame that already has a measurement in ``out_path`` is skipped, and a frame that
    has only error records there is measured again, appending a new record.  ``worker``
    must be a module-level function so the spawned workers can import it.

    Parameters:
        frames: The frames.
        worker: The per-frame measurement, returning a JSON-serializable record.
        out_path: The JSON-lines output, appended to.
        workers: Pool size; at most 4 when the images are on the holdings share.

    Returns:
        The number of frames measured by this call.
    """
    done = _done_ids(out_path)
    todo = [f for f in frames if f.image_id not in done]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    context = multiprocessing.get_context('spawn')
    count = 0
    with (
        context.Pool(workers, maxtasksperchild=20) as pool,
        out_path.open('a') as fh,
    ):
        jobs = [(worker, f) for f in todo]
        for result in pool.imap_unordered(_star_guarded, jobs, chunksize=1):
            fh.write(json.dumps(result) + '\n')
            fh.flush()
            count += 1
    return count


def _star_guarded(job: tuple[Callable[[FrameInput], dict[str, Any]], FrameInput]) -> dict[str, Any]:
    """Unpack a ``(worker, frame)`` job for :func:`_guarded`.

    Parameters:
        job: The pair.

    Returns:
        The frame's record.
    """
    return _guarded(job[0], job[1])
