"""Image-side background sky: the faint star field behind the catalog stars.

The background sky field draws its star counts from a cumulative star-count law
``log10 N(<m) = a + b*m`` per square degree, scaled by the frame's field of view, and
renders every drawn star through the point-mass deposit and the PSF of the catalog
stars (:mod:`spindoctor.sim.render.radiance.stars`).  The count
integral stops at a faint cutoff (:func:`faint_sky_cutoff_mag`), where a star drops
below the read-noise floor over its PSF core.  The sky beyond the frame is drawn in
tiles, each from its own stream, so a star there stays the same however much of the
sky beyond the frame is drawn.
"""

import math
from functools import lru_cache

import numpy as np

from spindoctor.sim.render.radiance.stars import (
    CoreBroadening,
    LateDeposit,
    broadening_reach,
    deposit_reach,
    point_deposit,
    total_flux_for_vmag,
)
from spindoctor.sim.render.stages import RenderGrid
from spindoctor.sim.seeds import derive_effect_seed
from spindoctor.support.constants import PIXEL_CENTER_TO_CORNER_PX
from spindoctor.support.types import NDArrayFloatType

__all__ = ['SKY_BRIGHT_CUTOFF_MAG', 'clear_sky_caches', 'faint_sky_cutoff_mag', 'render_sky_counts']

# The brightest magnitude the sky-count inverse-CDF samples down from.  A star
# this bright is astronomically rare at the modeled counts (b > 0 weights the
# distribution toward faint stars), so the exact value only bounds the sampler.
SKY_BRIGHT_CUTOFF_MAG = -2.0

# The side of the square tiles the sky beyond the frame is drawn in, in detector
# pixels.  Each tile draws from its own stream, so a star there stays the same
# however far beyond the frame the render draws the sky.
_SKY_TILE_DETECTOR_PX = 32


def faint_sky_cutoff_mag(
    *, zero_point: float, exposure_sec: float, read_noise: float, psf_sigma: float
) -> float:
    """Return the faint magnitude below which a sky star is not worth rendering.

    A star falls below the sky background once its matched-filter signal drops to
    the read-noise floor integrated over its PSF core: with a Gaussian core of
    sigma ``psf_sigma`` the effective core area is ``2*pi*sigma**2`` pixels, and
    at least one pixel, since a core narrower than a pixel still lands in one.
    The noise over the core is ``read_noise * sqrt(area)``, and the cutoff is
    where the total flux equals it.  Fainter draws stay below the noise, so the
    count integral is truncated there.

    Parameters:
        zero_point: Flux a magnitude-0 star deposits per second.
        exposure_sec: The scene exposure in seconds.
        read_noise: The camera's nominal per-pixel read noise (electrons for a
            CCD, DN for the vidicon), in the zero point's unit domain.
        psf_sigma: The scene PSF core sigma in detector pixels.

    Returns:
        The faint cutoff magnitude.
    """
    core_area_px = max(2.0 * np.pi * float(psf_sigma) ** 2, 1.0)
    noise = max(float(read_noise), 1.0) * float(np.sqrt(core_area_px))
    flux_ref = float(zero_point) * max(float(exposure_sec), 1e-9)
    if flux_ref <= 0.0 or noise <= 0.0:
        return 0.0
    return 2.5 * float(np.log10(flux_ref / noise))


@lru_cache(maxsize=1)
def _render_sky_counts_cached(
    *,
    seed: int,
    a: float,
    b: float,
    density_factor: float,
    fov_deg2: float,
    faint_cutoff_mag: float,
    bright_limit_mag: float | None,
    zero_point: float,
    exposure_sec: float,
    grid: RenderGrid,
    psf_sigma: float,
    rotation_deg: float,
    margin: int,
    shift_v: float,
    shift_u: float,
    broadening: CoreBroadening | None,
    hold_broadened: bool,
) -> tuple[NDArrayFloatType, tuple[LateDeposit, ...]]:
    """Internal cached function to compute the background-sky star field.

    The plane is the frame on ``grid``, whose field of view is ``fov_deg2``, and
    extends ``margin`` pixels past the frame on each side.  With ``hold_broadened`` the
    deposits of the broadened stars are returned, held back, instead of made.
    """
    size_v, size_u = grid.shape
    plane = np.zeros((size_v + 2 * margin, size_u + 2 * margin), dtype=np.float64)
    # Cumulative count per square degree down to the faint cutoff, less the count to the
    # bright limit when the scene sets one, scaled to the frame's field of view and the
    # local-density multiplier.
    counted = 10.0 ** (a + b * faint_cutoff_mag)
    if bright_limit_mag is None:
        bright_mag = SKY_BRIGHT_CUTOFF_MAG
    else:
        bright_mag = bright_limit_mag
        if b != 0.0:
            counted -= 10.0 ** (a + b * bright_limit_mag)
        elif bright_limit_mag >= faint_cutoff_mag:
            # A flat law puts every star at the cutoff: a limit at or fainter than it
            # removes them all, and a brighter one removes none.
            counted = 0.0
    n_expected = counted * density_factor * fov_deg2
    held: list[LateDeposit] = []
    if n_expected <= 0.0:
        return plane, ()
    rng = np.random.default_rng(seed)
    n_stars = int(rng.poisson(n_expected))
    # The draw is a uniform pixel corner position over the frame of this grid,
    # which spans ``[0, size]`` there; the deposit reads a pixel centric
    # position, where the same frame spans ``[-half, size - half]``, so half a
    # pixel of this grid comes off every draw.  Without it the outer half of the
    # first row and column can never receive a star and the draws past the last
    # row deposit only their in-bounds share.  Taking it off after the draw
    # rather than shifting the sampler's bounds leaves the random stream
    # untouched, so a seed keeps the star field it had.
    mags, vs, us = _draw_sky_stars(
        rng,
        n_stars,
        (0.0, float(size_v)),
        (0.0, float(size_u)),
        b=b,
        bright_mag=bright_mag,
        faint_cutoff_mag=faint_cutoff_mag,
    )
    vs -= PIXEL_CENTER_TO_CORNER_PX
    us -= PIXEL_CENTER_TO_CORNER_PX
    # A star less than a pixel outside the frame lights its edge pixels, so the stars
    # beyond the frame are drawn at every roll, margin, and shift, zero included.
    # The field is then continuous in each: a tiny shift moves the same stars a tiny
    # way, edges included.
    mags, vs, us = _sky_beyond_the_frame(
        (mags, vs, us),
        (size_v, size_u),
        seed=seed,
        star_density=n_expected / (grid.to_detector(size_v) * grid.to_detector(size_u)),
        b=b,
        bright_mag=bright_mag,
        faint_cutoff_mag=faint_cutoff_mag,
        rotation_deg=rotation_deg,
        grid=grid,
        psf_sigma=psf_sigma,
        margin=margin,
        shift=(shift_v, shift_u),
        light=(broadening, zero_point, exposure_sec),
    )
    deposit = point_deposit(grid, psf_sigma, broadening, late=held if hold_broadened else None)
    for mag, v, u in zip(mags.tolist(), vs.tolist(), us.tolist(), strict=True):
        total = total_flux_for_vmag(float(mag), zero_point=zero_point, exposure_sec=exposure_sec)
        deposit(plane, v, u, total=total * grid.block_size, margin=margin)
    return plane, tuple(held)


def _draw_sky_stars(
    rng: np.random.Generator,
    n_stars: int,
    v_range: tuple[float, float],
    u_range: tuple[float, float],
    *,
    b: float,
    bright_mag: float,
    faint_cutoff_mag: float,
) -> tuple[NDArrayFloatType, NDArrayFloatType, NDArrayFloatType]:
    """Draw sky stars' magnitudes and their uniform positions over a box.

    Magnitudes come from the implied differential distribution ``dN/dm ~ 10**(b*m)``
    between the bright bound and the faint cutoff: the inverse of the CDF that is
    proportional to ``10**(b*m)``.  The stream gives the magnitudes, then the v
    positions, then the u positions.

    Parameters:
        rng: The stream to draw from.
        n_stars: The number of stars.
        v_range: The box's ``(low, high)`` v bounds, in pixel corner coordinates.
        u_range: The box's ``(low, high)`` u bounds.
        b: Cumulative-count law slope per magnitude.
        bright_mag: The bright magnitude the count integral starts at.
        faint_cutoff_mag: The faint magnitude the count integral is truncated at.

    Returns:
        The magnitudes and the v and u positions, in pixel corner coordinates.
    """
    lo = 10.0 ** (b * bright_mag)
    hi = 10.0 ** (b * faint_cutoff_mag)
    u_draw = rng.uniform(lo, hi, size=n_stars)
    mags = np.log10(u_draw) / b if b != 0.0 else np.full(n_stars, faint_cutoff_mag)
    vs = rng.uniform(v_range[0], v_range[1], size=n_stars)
    us = rng.uniform(u_range[0], u_range[1], size=n_stars)
    return mags, vs, us


def _tile_span(low: float, high: float, tile: int) -> range:
    """The indices of the tiles of width ``tile`` that meet ``[low, high)``."""
    return range(math.floor(low / tile), math.ceil(high / tile))


def _sky_beyond_the_frame(
    frame_stars: tuple[NDArrayFloatType, NDArrayFloatType, NDArrayFloatType],
    size: tuple[int, int],
    *,
    seed: int,
    star_density: float,
    b: float,
    bright_mag: float,
    faint_cutoff_mag: float,
    rotation_deg: float,
    grid: RenderGrid,
    psf_sigma: float,
    margin: int,
    shift: tuple[float, float],
    light: tuple[CoreBroadening | None, float, float] = (None, 0.0, 0.0),
) -> tuple[NDArrayFloatType, NDArrayFloatType, NDArrayFloatType]:
    """The sky field with the stars beyond the frame, turned by the roll and shifted.

    The frame's own stars are the sky the unrolled frame shows.  The sky beyond it is
    laid out in square tiles of 32 detector pixels, counted from the frame's first
    pixel corner.  Each tile draws its stars at the same density from a stream of its
    own, ``tile:<row>:<column>`` of ``seed``, and keeps those outside the frame.  A
    star beyond the frame is therefore the same whichever tiles are drawn, so a wider
    margin adds the stars of its extra pixels and leaves every other star as it was.

    A star is kept when its deposit puts light on the plane, which is the frame and its
    margin.  Such a star lights the frame's edge through the optics, and a wider margin
    keeps the same star and more.  The deposit shares its flux among the cells on either
    side of the star's position (see ``deposit_reach`` for the cell).  A kept star
    therefore lies no farther past the plane's outermost cell centers than one cell plus
    the reach of its broadening (``broadening_reach``), which spreads a bright star's
    light further.
    The tiles drawn are those that meet that range, widened by the reach of the brightest
    star's broadening and carried back by the shift.  Under a roll, the tiles drawn are
    those that meet a square about the frame center wide enough to hold that range at any
    angle and shift.
    Every star turns about the frame center and then moves by the shift, so the rolled
    sky is the unrolled sky turned with the frame.  The radiance stage passes the planted
    offset turned by the roll as the shift, so the sky turns about the boresight.
    The draw does not depend on the roll or the shift, which decide only where each
    star lands and so whether it is kept.  A roll too small to carry any star across
    the plane's edge draws the stars the unrolled plane holds and no others, each
    moved by the roll alone.

    Parameters:
        frame_stars: The frame's stars, as magnitudes and pixel centric v and u
            positions on the render grid.
        size: The frame's rows and columns on the render grid.
        seed: The sky realization's seed.
        star_density: The expected number of stars per square detector pixel.
        b: Cumulative-count law slope per magnitude.
        bright_mag: The bright magnitude the count integral starts at.
        faint_cutoff_mag: The faint magnitude the count integral is truncated at.
        rotation_deg: The roll in degrees, from ``+v`` toward ``+u``.
        grid: The render grid of the plane.
        psf_sigma: The scene PSF core sigma in detector pixels, 0 for no PSF.
        margin: How many render-grid pixels the plane extends past the frame.
        shift: The ``(v, u)`` shift applied to every star after the roll, on the
            render grid.
        light: The camera's broadening of a bright star's core (or None), the flux
            deposited per second by a magnitude-0 star, and the exposure in seconds,
            which together give each star's broadening.

    Returns:
        The magnitudes and pixel centric v and u positions, measured from the
        frame's first pixel, of the stars in the plane.
    """
    size_v, size_u = size
    shift_v, shift_u = shift
    reach_low, reach_high = deposit_reach(grid, psf_sigma)
    broadening, zero_point, exposure_sec = light

    def spread_of(mag: float) -> float:
        """How far past the bare deposit the light of a star of this magnitude reaches."""
        flux = total_flux_for_vmag(mag, zero_point=zero_point, exposure_sec=exposure_sec)
        return broadening_reach(grid, psf_sigma, broadening, flux)

    # The tiles must hold every star that can reach the plane, the brightest too.
    reach_v, reach_u = _tile_reach(
        size,
        rotation_deg=rotation_deg,
        margin=margin,
        shift=shift,
        reach=max(reach_low, reach_high) + spread_of(bright_mag),
    )
    tile_stars = _tile_stars(
        size,
        reach_v,
        reach_u,
        tile=grid.to_render_count(_SKY_TILE_DETECTOR_PX),
        seed=seed,
        n_tile=star_density * _SKY_TILE_DETECTOR_PX**2,
        b=b,
        bright_mag=bright_mag,
        faint_cutoff_mag=faint_cutoff_mag,
    )
    all_mags = np.concatenate([frame_stars[0], tile_stars[0]])
    turned_v = np.concatenate([frame_stars[1], tile_stars[1]])
    turned_u = np.concatenate([frame_stars[2], tile_stars[2]])
    if rotation_deg != 0.0:
        turned_v, turned_u = _turn_about_frame_center(turned_v, turned_u, size, rotation_deg)
    # The shift moves the turned field as it moves the scene's other objects.
    turned_v = turned_v + shift_v
    turned_u = turned_u + shift_u
    # The plane's pixel centers span ``[-margin, size + margin)`` pixel centric, and a
    # deposit at ``p`` shares its flux between the cells ``floor(p)`` and
    # ``floor(p) + 1``, so it reaches the plane when
    # ``-margin - reach_low < p < size + margin + reach_high``.
    spread = np.zeros(len(all_mags))
    for index in np.flatnonzero(all_mags < _faintest_broadened_mag(light)):
        spread[index] = spread_of(float(all_mags[index]))
    in_plane = (
        (turned_v > -margin - reach_low - spread)
        & (turned_v < size_v + margin + reach_high + spread)
        & (turned_u > -margin - reach_low - spread)
        & (turned_u < size_u + margin + reach_high + spread)
    )
    return all_mags[in_plane], turned_v[in_plane], turned_u[in_plane]


def _faintest_broadened_mag(light: tuple[CoreBroadening | None, float, float]) -> float:
    """The magnitude below which a star's core is broadened (the brighter stars).

    Parameters:
        light: The camera's broadening, the flux deposited per second by a magnitude-0
            star, and the exposure in seconds.

    Returns:
        The magnitude at the broadening's onset, ``-inf`` for a camera that does not
        broaden its stars.
    """
    broadening, zero_point, exposure_sec = light
    if broadening is None or zero_point * exposure_sec <= 0.0:
        return -math.inf
    onset_flux = broadening.onset_peak_dn / broadening.peak_dn_per_flux
    if onset_flux <= 0.0:
        return math.inf
    return -2.5 * math.log10(onset_flux / (zero_point * exposure_sec))


def _tile_reach(
    size: tuple[int, int],
    *,
    rotation_deg: float,
    margin: int,
    shift: tuple[float, float],
    reach: float,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """The rows and columns of unrolled sky whose stars can land on the plane.

    A deposit reaches the plane from a pixel past each edge, so the range extends one
    pixel beyond the plane, and the shift carries each star by ``(dv, du)``, so the
    stars that land on the plane are those drawn that far the other way.  Under a roll
    the range is a square about the frame center wide enough to hold the plane at any
    angle and shift.

    Parameters:
        size: The frame's rows and columns on the render grid.
        rotation_deg: The roll in degrees.
        margin: How many render-grid pixels the plane extends past the frame.
        shift: The ``(v, u)`` shift applied to every star after the roll.
        reach: How far past the plane's edge a deposit can sit and still light it.

    Returns:
        The ``(low, high)`` range of rows and the range of columns, pixel centric, from
        the frame's first pixel.
    """
    size_v, size_u = size
    shift_v, shift_u = shift
    if rotation_deg == 0.0:
        return (
            (-margin - reach - shift_v, size_v + margin + reach - shift_v),
            (-margin - reach - shift_u, size_u + margin + reach - shift_u),
        )
    plane_v = size_v + 2 * margin
    plane_u = size_u + 2 * margin
    side = math.hypot(plane_v + 2 * reach, plane_u + 2 * reach) + 2.0 * math.hypot(shift_v, shift_u)
    return (
        ((size_v - side) / 2.0, (size_v + side) / 2.0),
        ((size_u - side) / 2.0, (size_u + side) / 2.0),
    )


def _tile_stars(
    size: tuple[int, int],
    reach_v: tuple[float, float],
    reach_u: tuple[float, float],
    *,
    tile: int,
    seed: int,
    n_tile: float,
    b: float,
    bright_mag: float,
    faint_cutoff_mag: float,
) -> tuple[NDArrayFloatType, NDArrayFloatType, NDArrayFloatType]:
    """Draw the sky's stars beyond the frame, tile by tile, over a range.

    Each tile draws from its own stream, ``tile:<row>:<column>`` of ``seed``, and keeps
    the stars outside the frame; a tile wholly inside the frame is skipped.

    Parameters:
        size: The frame's rows and columns on the render grid.
        reach_v: The range of rows the tiles must cover.
        reach_u: The range of columns the tiles must cover.
        tile: The tile's side in render pixels.
        seed: The sky realization's seed.
        n_tile: The expected number of stars per tile.
        b: Cumulative-count law slope per magnitude.
        bright_mag: The bright magnitude the count integral starts at.
        faint_cutoff_mag: The faint magnitude the count integral is truncated at.

    Returns:
        The magnitudes and pixel centric v and u positions, from the frame's first
        pixel, of the stars beyond the frame.
    """
    size_v, size_u = size
    mag_parts: list[NDArrayFloatType] = []
    v_parts: list[NDArrayFloatType] = []
    u_parts: list[NDArrayFloatType] = []
    for row in _tile_span(reach_v[0], reach_v[1], tile):
        for col in _tile_span(reach_u[0], reach_u[1], tile):
            in_rows = row * tile >= 0 and (row + 1) * tile <= size_v
            if in_rows and col * tile >= 0 and (col + 1) * tile <= size_u:
                continue
            rng = np.random.default_rng(derive_effect_seed(seed, f'tile:{row}:{col}'))
            mags, vs, us = _draw_sky_stars(
                rng,
                int(rng.poisson(n_tile)),
                (float(row * tile), float((row + 1) * tile)),
                (float(col * tile), float((col + 1) * tile)),
                b=b,
                bright_mag=bright_mag,
                faint_cutoff_mag=faint_cutoff_mag,
            )
            outside = (vs < 0.0) | (vs >= size_v) | (us < 0.0) | (us >= size_u)
            mag_parts.append(mags[outside])
            v_parts.append(vs[outside] - PIXEL_CENTER_TO_CORNER_PX)
            u_parts.append(us[outside] - PIXEL_CENTER_TO_CORNER_PX)
    if not mag_parts:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty, empty
    return np.concatenate(mag_parts), np.concatenate(v_parts), np.concatenate(u_parts)


def _turn_about_frame_center(
    v: NDArrayFloatType, u: NDArrayFloatType, size: tuple[int, int], rotation_deg: float
) -> tuple[NDArrayFloatType, NDArrayFloatType]:
    """Turn pixel centric positions by the roll about the frame center.

    The pivot is the frame center, ``size / 2`` in pixel corner coordinates, written
    pixel centric, as for the catalog stars.

    Parameters:
        v: The positions' v, pixel centric, from the frame's first pixel.
        u: The positions' u.
        size: The frame's rows and columns on the render grid.
        rotation_deg: The roll in degrees.

    Returns:
        The turned positions ``(v, u)``.
    """
    pivot_v = size[0] / 2.0 - PIXEL_CENTER_TO_CORNER_PX
    pivot_u = size[1] / 2.0 - PIXEL_CENTER_TO_CORNER_PX
    rel_v = v - pivot_v
    rel_u = u - pivot_u
    roll = math.radians(rotation_deg)
    cos_r = math.cos(roll)
    sin_r = math.sin(roll)
    return pivot_v + cos_r * rel_v - sin_r * rel_u, pivot_u + sin_r * rel_v + cos_r * rel_u


def render_sky_counts(
    point_plane: NDArrayFloatType,
    *,
    seed: int,
    a: float,
    b: float,
    density_factor: float,
    pixel_scale_arcsec: float,
    faint_cutoff_mag: float,
    zero_point: float,
    exposure_sec: float,
    diffuse_flux_per_px: float,
    grid: RenderGrid,
    psf_sigma: float,
    bright_limit_mag: float | None = None,
    rotation_deg: float = 0.0,
    margin: int = 0,
    shift_v: float = 0.0,
    shift_u: float = 0.0,
    broadening: CoreBroadening | None = None,
    late: list[LateDeposit] | None = None,
) -> None:
    """Render the background-sky star field (and optional diffuse floor) in place.

    The star count is drawn from ``log10 N(<m) = a + b*m`` per square degree,
    scaled by the frame's field of view (the detector pixel count times the
    angular pixel scale squared) and the ``density_factor`` multiplier, down to
    the faint cutoff, and from the bright limit when the scene sets one.  Every star
    renders through the same flux/point-mass path as a catalog star, so the scene PSF
    shapes it.  A non-zero diffuse floor adds a flat pedestal (the box-mean downsample
    leaves a constant unchanged, so it is a per-detector-pixel level).  A camera roll
    turns the field about the frame center, filling the corners the turn brings into
    view from beyond the unrolled frame, and the shift then moves every star.

    A plane with a margin past the frame gets sky there too, at the same density
    and with the same floor.  The stars beyond the frame come from fixed tiles, each
    with its own stream (see :func:`_sky_beyond_the_frame`), so the frame's stars and
    every star beyond it are the same whatever the margin's width.

    Parameters:
        point_plane: The render grid's point-source plane, modified in place.
        seed: The stage sub-seed for the sky realization.
        a: Cumulative-count law intercept ``log10 N(<m)`` at ``m = 0``.
        b: Cumulative-count law slope per magnitude.
        density_factor: Multiplier on the counts (1 leaves them unscaled).
        pixel_scale_arcsec: Angular pixel scale (arcsec / detector pixel).
        faint_cutoff_mag: The faint magnitude the count integral is truncated at.
        zero_point: Flux a magnitude-0 star deposits per second.
        exposure_sec: The scene exposure in seconds.
        diffuse_flux_per_px: A flat diffuse-sky pedestal per detector pixel (0
            disables it).
        grid: The render grid of ``point_plane``.
        psf_sigma: The scene PSF core sigma in detector pixels, 0 for no PSF.
        bright_limit_mag: The magnitude of the brightest star drawn, so that the count
            integral runs from there to the faint cutoff; None starts it at the
            sampler's own bright bound, which leaves the law's bright stars in.
        rotation_deg: Camera-roll angle in degrees, from ``+v`` toward ``+u``.
        margin: How many pixels the plane extends past the frame on each side.
        shift_v: V shift (render-grid units) applied to every star after the roll.
            The radiance stage passes the planted offset turned by the roll, R d
            (see :func:`~spindoctor.sim.render.roll.boresight_shift`), so the roll
            turns the field about the boresight.
        shift_u: U shift (render-grid units) applied to every star after the roll,
            the u component of the same R d.
        broadening: The camera's broadening of a bright star's core, or None for a camera
            that does not broaden its stars (see
            :class:`~spindoctor.sim.render.radiance.stars.CoreBroadening`).
        late: A list that takes the deposit of every broadened star instead of the plane,
            for the caller to make after the foreground has dimmed the plane.  None
            deposits them here.
    """
    det_v, det_u = grid.detector_shape
    deg_per_px = float(pixel_scale_arcsec) / 3600.0
    fov_deg2 = det_v * det_u * deg_per_px**2
    plane, held = _render_sky_counts_cached(
        seed=seed,
        a=float(a),
        b=float(b),
        density_factor=float(density_factor),
        fov_deg2=fov_deg2,
        faint_cutoff_mag=float(faint_cutoff_mag),
        bright_limit_mag=None if bright_limit_mag is None else float(bright_limit_mag),
        zero_point=float(zero_point),
        exposure_sec=float(exposure_sec),
        grid=grid,
        psf_sigma=float(psf_sigma),
        rotation_deg=float(rotation_deg),
        margin=int(margin),
        shift_v=float(shift_v),
        shift_u=float(shift_u),
        broadening=broadening,
        hold_broadened=late is not None,
    )
    if late is not None:
        late.extend(held)
    point_plane += plane
    if diffuse_flux_per_px > 0.0:
        # A flat pedestal survives the box-mean downsample as a constant, so the
        # commanded per-detector-pixel level is added directly on every subsample.
        point_plane += float(diffuse_flux_per_px)


def clear_sky_caches() -> None:
    """Drop the cached sky-count plane (test/tooling helper)."""
    _render_sky_counts_cached.cache_clear()
