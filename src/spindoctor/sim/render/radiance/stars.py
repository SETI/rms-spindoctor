"""Image-side star rendering: catalog stars and the background sky field.

Stars are point sources, so they render into the detector-native point-source
plane (``SimFrame.point_e``) rather than the intensive signal plane: each star's
*total* flux is deposited as a sub-pixel-positioned point mass (a bilinear
splat), and the whole-scene optics PSF is the ONLY convolution it receives.
Pre-spreading a star and then convolving it would widen it by sqrt(2) and desync
its shape from the limb and ring-edge profiles.

The flux is normalized (not peak = f(vmag)): a star of magnitude ``vmag`` at
``exposure_sec`` deposits ``zero_point * 10**(-0.4 * vmag) * exposure_sec``, and
the PSF then dictates the peak.  The zero point is in electrons per second for a
CCD (the mass lands in the electron plane, added before Poisson) and in DN per
second for the Voyager vidicon (which has no electron domain).  The deposit
weight carries the number of render pixels in one detector pixel (see
:class:`~spindoctor.sim.render.stages.RenderGrid`), so the box-mean downsample
conserves the per-star detector-grid sum exactly.

The background sky field draws its star counts from a cumulative star-count law
``log10 N(<m) = a + b*m`` per square degree, scaled by the frame's field of
view, and renders every drawn star through the same flux/point-mass path (no
separate PSF sigma).

The rendered :class:`~spindoctor.support.types.MutableStar` records and the
``star_info`` hit-test entries are renderer *output* metadata (they carry the
planted offset, the rendered PSF sigma, and the deposited total flux); they stay
on the image side of the information boundary and are never handed to the
navigator-side models.  The detector stage rewrites each entry's ``total_flux`` to
the electrons the camera delivers when its shutter opens for less than the
integration time.
"""

import copy
import math
from collections.abc import Sequence
from functools import lru_cache
from typing import Any, Protocol

import numpy as np

from spindoctor.sim.render.stages import RenderGrid
from spindoctor.sim.scene.declare import declared_value
from spindoctor.sim.scene.truth import Star
from spindoctor.sim.seeds import derive_effect_seed
from spindoctor.sim.shared.stars import star_record
from spindoctor.support.constants import PIXEL_CENTER_TO_CORNER_PX
from spindoctor.support.stable_math import stable_hypot
from spindoctor.support.types import MutableStar, NDArrayFloatType

__all__ = [
    'clear_star_caches',
    'faint_sky_cutoff_mag',
    'render_sky_counts',
    'render_stars',
    'total_flux_for_vmag',
]

# The brightest magnitude the sky-count inverse-CDF samples down from.  A star
# this bright is astronomically rare at the modeled counts (b > 0 weights the
# distribution toward faint stars), so the exact value only bounds the sampler.
_SKY_BRIGHT_CUTOFF_MAG = -2.0

# The side of the square tiles the sky beyond the frame is drawn in, in detector
# pixels.  Each tile draws from its own stream, so a star there does not depend on
# how much of the sky beyond the frame a render draws.
_SKY_TILE_DETECTOR_PX = 32


def total_flux_for_vmag(vmag: float, *, zero_point: float, exposure_sec: float) -> float:
    """Return a star's deposited total flux for its magnitude and exposure.

    Parameters:
        vmag: The star's catalog magnitude.
        zero_point: Flux a magnitude-0 star deposits per second (electrons for a
            CCD, DN for the vidicon).
        exposure_sec: The scene exposure in seconds.

    Returns:
        The total flux to deposit as a point mass, per detector pixel of area.
    """
    return float(float(zero_point) * 10.0 ** (-0.4 * float(vmag)) * float(exposure_sec))


def faint_sky_cutoff_mag(
    *, zero_point: float, exposure_sec: float, read_noise: float, psf_sigma: float
) -> float:
    """Return the faint magnitude below which a sky star is not worth rendering.

    A star falls below the sky background once its matched-filter signal drops to
    the read-noise floor integrated over its PSF core: with a Gaussian core of
    sigma ``psf_sigma`` the effective core area is ``2*pi*sigma**2`` pixels, and
    at least one pixel, since a core narrower than a pixel still lands in one.
    The noise over the core is ``read_noise * sqrt(area)``, and the cutoff is
    where the total flux equals it.  Fainter draws add nothing above
    the noise, so the count integral is truncated there.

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


def _deposit_point_mass(
    img: NDArrayFloatType,
    v: float,
    u: float,
    *,
    total: float,
    move_v: float = 0.0,
    move_u: float = 0.0,
    margin: int = 0,
    block: int = 1,
) -> None:
    """Bilinearly deposit a point source's total flux at a sub-pixel position.

    The splat conserves the total and places the deposited centroid exactly at
    ``(v, u)``, which it reads pixel centric on the grid of its cells: a whole number
    falls on a cell's center.  A cell is one pixel of ``img``, or with ``block`` above 1
    a square of ``block`` by ``block`` pixels whose share is spread evenly over them.
    A non-zero motion vector distributes the mass evenly along the
    centered drift track (a per-star smear the whole-scene optics stage does not
    apply).

    Parameters:
        img: The render grid's point-source plane, modified in place.
        v: Centroid v coordinate on the grid of cells.
        u: Centroid u coordinate on the grid of cells.
        total: Total flux to deposit.
        move_v: Total drift along v over the exposure, in cells.
        move_u: Total drift along u over the exposure, in cells.
        margin: How many pixels ``img`` extends past the frame on each side, a whole
            number of cells; ``v`` and ``u`` are frame coordinates.  The margin moves
            only the pixel each share lands on, so a deposit's weights do not depend
            on it.
        block: How many pixels of ``img`` a cell spans along each axis.
    """
    track = float(stable_hypot(move_v, move_u))
    n_samples = 1 if track < 1e-9 else max(2, int(np.ceil(track)) + 1)
    offsets = [0.0] if n_samples == 1 else list(np.linspace(-0.5, 0.5, n_samples))
    weight = total / n_samples
    share = weight / (block * block)
    size_v, size_u = img.shape
    for t in offsets:
        pos_v = v + t * move_v
        pos_u = u + t * move_u
        v0 = int(np.floor(pos_v))
        u0 = int(np.floor(pos_u))
        fv = pos_v - v0
        fu = pos_u - u0
        for dv, du, frac in (
            (0, 0, (1.0 - fv) * (1.0 - fu)),
            (1, 0, fv * (1.0 - fu)),
            (0, 1, (1.0 - fv) * fu),
            (1, 1, fv * fu),
        ):
            vv = (v0 + dv) * block + margin
            uu = (u0 + du) * block + margin
            if not (0 <= vv < size_v and 0 <= uu < size_u):
                continue
            if block == 1:
                img[vv, uu] += share * frac
            else:
                img[vv : vv + block, uu : uu + block] += share * frac


class _PointDeposit(Protocol):
    """A point-mass deposit at a pixel centric render-grid position."""

    def __call__(
        self,
        img: NDArrayFloatType,
        v: float,
        u: float,
        *,
        total: float,
        move_v: float = 0.0,
        move_u: float = 0.0,
        margin: int = 0,
    ) -> None: ...


def _deposits_on_detector(grid: RenderGrid, psf_sigma: float) -> bool:
    """Whether point masses are deposited on the detector grid, given the scene's PSF.

    Parameters:
        grid: The render grid of the plane.
        psf_sigma: The scene PSF core sigma in detector pixels, 0 for no PSF.

    Returns:
        True when the scene has a zero PSF sigma and the render grid is finer than the
        detector grid.
    """
    return psf_sigma <= 0.0 and grid.factor > 1


def _deposit_reach(grid: RenderGrid, psf_sigma: float) -> tuple[float, float]:
    """How far past a plane edge a point mass can sit and still light the plane.

    The deposit shares a mass between the cells on either side of its position, so a
    mass reaches the plane from less than one cell past the plane's outermost cell
    centers.  A cell is a render pixel for a PSF-blurred scene and a block of render
    pixels for a deposit on the detector grid.

    Parameters:
        grid: The render grid of the plane.
        psf_sigma: The scene PSF core sigma in detector pixels, 0 for no PSF.

    Returns:
        The reach, in render pixels, past the low edge (the plane's first pixel center
        less the reach) and past the high edge (the plane's end less the reach).
    """
    if _deposits_on_detector(grid, psf_sigma):
        return (grid.factor + 1) / 2.0, (grid.factor - 1) / 2.0
    return 1.0, 0.0


def _point_deposit(grid: RenderGrid, psf_sigma: float) -> _PointDeposit:
    """The deposit for point sources on a render grid, given the scene's PSF.

    A PSF blurs the render grid before the downsample, so a point mass is deposited
    bilinearly on the render grid itself.  Without a PSF a star is its bilinear
    deposit, and on a grid finer than the detector that deposit would reach the
    downsample unblurred: most of it would land in the one detector
    pixel holding the star, and its centroid would be pulled toward that pixel's
    center.  So without a PSF a point mass is deposited bilinearly on the detector
    grid, each detector pixel's share spread evenly over its block of render pixels,
    and the downsample returns the deposit made by a detector-grid render.

    Parameters:
        grid: The render grid of the plane.
        psf_sigma: The scene PSF core sigma in detector pixels, 0 for no PSF.

    Returns:
        A deposit taking a pixel centric render-grid position, a flux carrying the
        grid's block weight, a drift in render pixels, and a margin in render pixels.
    """
    if not _deposits_on_detector(grid, psf_sigma):
        return _deposit_point_mass

    def deposit_on_detector(
        img: NDArrayFloatType,
        v: float,
        u: float,
        *,
        total: float,
        move_v: float = 0.0,
        move_u: float = 0.0,
        margin: int = 0,
    ) -> None:
        """Deposit on the detector grid, spreading each pixel's share over its block."""
        _deposit_point_mass(
            img,
            grid.to_detector_centric(v),
            grid.to_detector_centric(u),
            total=total,
            move_v=grid.to_detector(move_v),
            move_u=grid.to_detector(move_u),
            margin=margin,
            block=grid.factor,
        )

    return deposit_on_detector


@lru_cache(maxsize=1)
def _render_stars_cached(
    stars_params: tuple[Star, ...],
    *,
    shift_v: float,
    shift_u: float,
    zero_point: float,
    exposure_sec: float,
    psf_sigma: float,
    rotation_deg: float,
    grid: RenderGrid,
    catalog_scatter_px: float,
    catalog_scatter_seed: int,
    margin: int,
) -> tuple[Any, ...]:
    """Internal cached function to compute star deposition.

    The plane is the frame on ``grid`` and extends ``margin`` pixels past it on each
    side, and every position below is a frame position.  The scene's stars are in
    detector pixels, and the placement converts them to the render grid; the records
    and the hit-test entries are returned in detector pixels.
    """
    size_v, size_u = grid.shape
    img = np.zeros((size_v + 2 * margin, size_u + 2 * margin), dtype=np.float64)
    sim_star_list: list[MutableStar] = []
    star_info: list[dict[str, Any]] = []

    # A camera roll rotates the whole frame about the boresight, the uv center
    # of the frame after the planted offset.  The rendered star position is the
    # catalog position rotated by ``rotation_deg`` about the frame center, then
    # translated by the offset turned by the roll, which together turn it about
    # the boresight.  The star record keeps its unrotated catalog (v, u) so the NavModel
    # predicts the unshifted geometry and a star technique recovers BOTH the
    # rotation and the translation.  The rotation matrix matches the navigator's
    # ``similarity_transform_fit`` convention (maps catalog -> detection in
    # ``(v, u)`` order), so the fitted angle equals ``rotation_deg``.  Every
    # direction a star carries turns with it: its smear track, the offset of its
    # companion, and its planted catalog error, so a rolled star is the unrolled
    # one turned with the frame.
    theta = np.radians(rotation_deg)
    cos_t = float(np.cos(theta))
    sin_t = float(np.sin(theta))

    def turn(dv: float, du: float) -> tuple[float, float]:
        """Turn an image-plane vector by the roll."""
        if rotation_deg == 0.0:
            return dv, du
        return cos_t * dv - sin_t * du, sin_t * dv + cos_t * du

    # A star's catalog position arrives in pixel corner coordinates and is placed
    # below in pixel centric ones; the half detector pixel between the two converts
    # to the render grid alongside every other length.
    half_px = grid.to_render(PIXEL_CENTER_TO_CORNER_PX)
    # The pivot is the frame's center, ``size / 2`` in pixel corner coordinates,
    # written here pixel centric -- the same point the body and ring paths turn
    # their geometry about.  Pivoting on ``size / 2`` read pixel centric instead
    # would put the star field's center of rotation half a detector pixel from
    # theirs, and a rolled scene would plant a truth its own bodies and rings
    # disagreed with (#642).
    roll_center_v = size_v / 2.0 - half_px
    roll_center_u = size_u / 2.0 - half_px
    # A pixel centric detector coordinate times the factor falls (factor - 1) / 2
    # render pixels short of the center of its detector pixel's block.  This shift,
    # the block center of detector pixel 0, moves the deposit there, so the deposited
    # star centroids exactly at its catalog position.
    grid_shift = grid.to_render_centric(0.0)
    # The hit-test half-window records the rendered star extent (a few sigma of
    # the scene PSF).  The floor is one detector pixel, matching the editor's
    # one-pixel click-target floor: a narrow-PSF star would otherwise record a
    # sub-pixel window and leave the editor without a whole-pixel hit target.
    rendered_sigma = grid.to_render(psf_sigma)
    psf_half = max(grid.to_render_count(1), int(np.round(3.0 * rendered_sigma)))
    deposit = _point_deposit(grid, psf_sigma)
    # A scene-level catalog-scatter sigma draws a per-star position error from a
    # seeded stream (byte-stable across processes), added to any explicit
    # per-star catalog_error.  The stream is consumed in star order so a scene's
    # scatter realization is reproducible; scenes with no scatter draw nothing.
    scatter_px = grid.to_render(catalog_scatter_px)
    scatter_rng = np.random.default_rng(catalog_scatter_seed) if scatter_px > 0.0 else None
    detector_v, detector_u = grid.detector_shape

    for i, star_params in enumerate(stars_params):
        # The record is built by the builder shared with the navigator-side star
        # model, so both sides' catalog defaults match.  It reads only idealized
        # keys, so the record carries the catalog (v, u) and vmag -- never the
        # planted error that displaces the rendered star below.
        star = star_record(star_params, index=i, default_v=detector_v / 2, default_u=detector_u / 2)
        sim_star_list.append(star)

        # The record states the catalog position in detector pixel corner
        # coordinates, which convert to the render grid by the grid's multiply.  The
        # placement below -- the roll center, the planted offset, the catalog error,
        # the hit-test entries -- is pixel centric there, and
        # ``corner * factor - PIXEL_CENTER_TO_CORNER_PX * factor`` is
        # ``(corner - PIXEL_CENTER_TO_CORNER_PX) * factor``, which is that position.
        # ``grid_shift`` below lands it on the render grid itself.
        star_v, star_u = grid.to_render_point(star.v, star.u)
        rel_v = star_v - half_px - roll_center_v
        rel_u = star_u - half_px - roll_center_u
        rot_v = cos_t * rel_v - sin_t * rel_u
        rot_u = sin_t * rel_v + cos_t * rel_u
        # The planted per-star catalog error (explicit plus the seeded scene
        # scatter draw) displaces the RENDERED star off the catalog position the
        # navigator predicts from; it is unrecoverable astrometric residual.
        err_v, err_u = grid.to_render_point(
            float(declared_value(star_params, 'catalog_error_v')),
            float(declared_value(star_params, 'catalog_error_u')),
        )
        if scatter_rng is not None:
            err_v += float(scatter_rng.normal(0.0, scatter_px))
            err_u += float(scatter_rng.normal(0.0, scatter_px))
        err_v, err_u = turn(err_v, err_u)
        star_offset_v = roll_center_v + rot_v + shift_v + err_v
        star_offset_u = roll_center_u + rot_u + shift_u + err_u
        move_v, move_u = turn(*grid.to_render_point(star.move_v, star.move_u))

        # A variable star renders at a brightness delta_mag off its catalog vmag
        # (positive = fainter); the catalog vmag stays what the navigator sees.
        vmag = star.vmag if star.vmag is not None else 8.0
        delta_mag = float(declared_value(star_params, 'delta_mag'))
        total = total_flux_for_vmag(
            float(vmag) + delta_mag, zero_point=zero_point, exposure_sec=exposure_sec
        )
        deposit(
            img,
            star_offset_v + grid_shift,
            star_offset_u + grid_shift,
            total=total * grid.block_size,
            move_v=move_v,
            move_u=move_u,
            margin=margin,
        )

        # An unresolved companion is a second point mass at sep_px / angle_deg,
        # companion.delta_mag fainter than the (already variable-adjusted)
        # primary.  Both convolve through the scene PSF, so the blended
        # photocenter sits off the catalog position by a magnitude-weighted
        # amount -- a physical catalog error, rendered here, never told to the
        # navigator.
        companion = star_params.companion
        has_companion = companion is not None and float(declared_value(companion, 'sep_px')) > 0.0
        if companion is not None and has_companion:
            sep = grid.to_render(float(declared_value(companion, 'sep_px')))
            angle = np.radians(float(declared_value(companion, 'angle_deg')))
            comp_dmag = float(declared_value(companion, 'delta_mag'))
            comp_total = total_flux_for_vmag(
                float(vmag) + delta_mag + comp_dmag,
                zero_point=zero_point,
                exposure_sec=exposure_sec,
            )
            comp_dv, comp_du = turn(sep * float(np.cos(angle)), sep * float(np.sin(angle)))
            deposit(
                img,
                star_offset_v + grid_shift + comp_dv,
                star_offset_u + grid_shift + comp_du,
                total=comp_total * grid.block_size,
                move_v=move_v,
                move_u=move_u,
                margin=margin,
            )

        # Truth metadata: the rendered-vs-catalog delta (position error and
        # magnitude offset), whether a companion was planted, and the realized
        # navigable flag.  The pixel-space keys convert back to detector pixels
        # through the grid.  These stay on the image side of the boundary.
        star_info.append(
            {
                'name': star.name,
                'center_v': grid.to_detector(star_offset_v),
                'center_u': grid.to_detector(star_offset_u),
                'sigma': grid.to_detector(rendered_sigma),
                'psf_half_v': grid.to_detector(psf_half),
                'psf_half_u': grid.to_detector(psf_half),
                'total_flux': total,
                'catalog_error_v': grid.to_detector(err_v),
                'catalog_error_u': grid.to_detector(err_u),
                'delta_mag': delta_mag,
                'has_companion': has_companion,
                'navigable': bool(declared_value(star_params, 'navigable')),
            }
        )

    return (img, sim_star_list, star_info)


def render_stars(
    point_plane: NDArrayFloatType,
    stars_params: Sequence[Star],
    shift_v: float,
    *,
    shift_u: float,
    zero_point: float,
    exposure_sec: float,
    psf_sigma: float,
    grid: RenderGrid,
    rotation_deg: float = 0.0,
    catalog_scatter_px: float = 0.0,
    catalog_scatter_seed: int = 0,
    margin: int = 0,
) -> tuple[NDArrayFloatType, list[MutableStar], list[dict[str, Any]]]:
    """Deposit catalog stars into the point-source plane. Returns (plane, list, info).

    Each star's total flux (``zero_point * 10**(-0.4 * vmag) * exposure_sec``) is
    deposited as a sub-pixel point mass weighted by the grid's render pixels per
    detector pixel, so the box-mean downsample conserves the per-star sum and the
    whole-scene optics
    PSF is the star's only convolution.  A star may render off its catalog
    position (a per-star ``catalog_error_*`` plus the seeded scene scatter), at a
    variable brightness (``delta_mag``), and with an unresolved ``companion`` --
    all image-side truth the navigator is not told (see the star truth keys).

    Parameters:
        point_plane: The render grid's point-source plane, deposited into in
            place (electrons for a CCD, DN for the vidicon).
        stars_params: The typed scene stars, in detector pixels.
        shift_v: V shift (render pixels) applied to every star after the roll.
            The radiance stage passes the planted offset turned by the roll, R d (see
            :func:`~spindoctor.sim.render.roll.boresight_shift`), so the roll turns
            the stars about the boresight.
        shift_u: U shift (render pixels) applied to every star after the roll, the
            u component of the same R d.
        zero_point: Flux a magnitude-0 star deposits per second.
        exposure_sec: The scene exposure in seconds.
        psf_sigma: The scene PSF core sigma the stars render at (detector pixels),
            recorded in the hit-test metadata.
        grid: The render grid of ``point_plane``.
        rotation_deg: Camera-roll angle (degrees) applied before the shift,
            modeling a pointing rotation the star techniques recover.  It turns
            the stars about the frame's center, ``(size_v / 2, size_u / 2)`` in
            pixel corner coordinates, which is the point the body and ring
            geometry turns about.  A star's smear track, its companion's offset,
            and its catalog error turn by the same angle.
        catalog_scatter_px: Scene-level per-star position-scatter sigma (detector
            pixels); 0 disables it.
        catalog_scatter_seed: Seed for the per-star scatter stream.
        margin: How many pixels the plane extends past the frame on each side.  A
            star there deposits its light into the plane like one in the frame.  The
            star positions, the roll pivot, and the returned records belong to the
            frame.
    """
    if not stars_params:
        # Adding an all-zero deposit would leave the plane as it is, but would write
        # every pixel of two frame-sized planes.
        return point_plane, [], []
    cached_img, cached_star_list, cached_star_info = _render_stars_cached(
        tuple(stars_params),
        shift_v=shift_v,
        shift_u=shift_u,
        zero_point=zero_point,
        exposure_sec=exposure_sec,
        psf_sigma=psf_sigma,
        rotation_deg=rotation_deg,
        grid=grid,
        catalog_scatter_px=catalog_scatter_px,
        catalog_scatter_seed=catalog_scatter_seed,
        margin=margin,
    )
    # Point deposits are added (never clipped) on the render grid; the optics
    # PSF spreads them and the detector conversion clips after the downsample.
    point_plane += cached_img
    # The truth the caller receives is its own to change, so hand out fresh copies
    # rather than the cached objects.

    return (
        point_plane,
        [copy.copy(star) for star in cached_star_list],
        [dict(info) for info in cached_star_info],
    )


@lru_cache(maxsize=1)
def _render_sky_counts_cached(
    *,
    seed: int,
    a: float,
    b: float,
    density_factor: float,
    fov_deg2: float,
    faint_cutoff_mag: float,
    zero_point: float,
    exposure_sec: float,
    grid: RenderGrid,
    psf_sigma: float,
    rotation_deg: float,
    margin: int,
    shift_v: float,
    shift_u: float,
) -> NDArrayFloatType:
    """Internal cached function to compute the background-sky star field.

    The plane is the frame on ``grid``, whose field of view is ``fov_deg2``, and
    extends ``margin`` pixels past the frame on each side.
    """
    size_v, size_u = grid.shape
    plane = np.zeros((size_v + 2 * margin, size_u + 2 * margin), dtype=np.float64)
    # Cumulative count per square degree down to the faint cutoff, scaled to the
    # frame's field of view and the local-density multiplier.
    n_expected = 10.0 ** (a + b * faint_cutoff_mag) * density_factor * fov_deg2
    if n_expected <= 0.0:
        return plane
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
        faint_cutoff_mag=faint_cutoff_mag,
        rotation_deg=rotation_deg,
        grid=grid,
        psf_sigma=psf_sigma,
        margin=margin,
        shift=(shift_v, shift_u),
    )
    deposit = _point_deposit(grid, psf_sigma)
    for mag, v, u in zip(mags.tolist(), vs.tolist(), us.tolist(), strict=True):
        total = total_flux_for_vmag(float(mag), zero_point=zero_point, exposure_sec=exposure_sec)
        deposit(plane, v, u, total=total * grid.block_size, margin=margin)
    return plane


def _draw_sky_stars(
    rng: np.random.Generator,
    n_stars: int,
    v_range: tuple[float, float],
    u_range: tuple[float, float],
    *,
    b: float,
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
        faint_cutoff_mag: The faint magnitude the count integral is truncated at.

    Returns:
        The magnitudes and the v and u positions, in pixel corner coordinates.
    """
    lo = 10.0 ** (b * _SKY_BRIGHT_CUTOFF_MAG)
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
    faint_cutoff_mag: float,
    rotation_deg: float,
    grid: RenderGrid,
    psf_sigma: float,
    margin: int,
    shift: tuple[float, float],
) -> tuple[NDArrayFloatType, NDArrayFloatType, NDArrayFloatType]:
    """The sky field with the stars beyond the frame, turned by the roll and shifted.

    The frame's own stars are the sky the unrolled frame shows.  The sky beyond it is
    laid out in square tiles of 32 detector pixels, counted from the frame's first
    pixel corner.  Each tile draws its stars at the same density from a stream of its
    own, ``tile:<row>:<column>`` of ``seed``, and keeps those outside the frame.  A
    star beyond the frame is therefore the same whichever tiles are drawn, so a wider
    margin adds the stars of the pixels it adds and changes no other star.

    A star is kept when its bilinear deposit puts light on the plane, the frame and
    its margin: its position then lies less than one cell past the plane's outermost
    cell centers, because the deposit shares its flux among the cells on either side
    of the position (see ``_deposit_reach`` for the cell).  Such a star lights the
    frame's edge through the optics, and a wider margin keeps the same star and more.
    The tiles drawn are those that meet that range carried back by the shift, or, under
    a roll, those that meet a square about the frame center wide enough to hold it at
    any angle and shift.  Every star turns about the frame center and then moves by the
    shift, so the rolled sky is the unrolled sky turned with the frame, and with the
    shift the radiance stage passes, the planted offset turned by the roll, it turns
    about the boresight.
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
        faint_cutoff_mag: The faint magnitude the count integral is truncated at.
        rotation_deg: The roll in degrees, from ``+v`` toward ``+u``.
        grid: The render grid of the plane.
        psf_sigma: The scene PSF core sigma in detector pixels, 0 for no PSF.
        margin: How many render-grid pixels the plane extends past the frame.
        shift: The ``(v, u)`` shift applied to every star after the roll, on the
            render grid.

    Returns:
        The magnitudes and pixel centric v and u positions, measured from the
        frame's first pixel, of the stars in the plane.
    """
    size_v, size_u = size
    tile = grid.to_render_count(_SKY_TILE_DETECTOR_PX)
    n_tile = star_density * _SKY_TILE_DETECTOR_PX**2
    plane_v = size_v + 2 * margin
    plane_u = size_u + 2 * margin
    # A deposit reaches the plane from a pixel past each edge, so the tiles that matter
    # extend one pixel beyond the plane.
    # The shift then carries each star by (dv, du), so the stars that land on the
    # plane are those drawn that far the other way.
    shift_v, shift_u = shift
    reach_low, reach_high = _deposit_reach(grid, psf_sigma)
    reach = max(reach_low, reach_high)
    if rotation_deg == 0.0:
        reach_v: tuple[float, float] = (
            -margin - reach - shift_v,
            size_v + margin + reach - shift_v,
        )
        reach_u: tuple[float, float] = (
            -margin - reach - shift_u,
            size_u + margin + reach - shift_u,
        )
    else:
        side = math.hypot(plane_v + 2 * reach, plane_u + 2 * reach) + 2.0 * math.hypot(
            shift_v, shift_u
        )
        reach_v = ((size_v - side) / 2.0, (size_v + side) / 2.0)
        reach_u = ((size_u - side) / 2.0, (size_u + side) / 2.0)
    mag_parts = [frame_stars[0]]
    v_parts = [frame_stars[1]]
    u_parts = [frame_stars[2]]
    for row in _tile_span(reach_v[0], reach_v[1], tile):
        for col in _tile_span(reach_u[0], reach_u[1], tile):
            # A tile wholly inside the frame holds none of its stars.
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
                faint_cutoff_mag=faint_cutoff_mag,
            )
            outside = (vs < 0.0) | (vs >= size_v) | (us < 0.0) | (us >= size_u)
            mag_parts.append(mags[outside])
            v_parts.append(vs[outside] - PIXEL_CENTER_TO_CORNER_PX)
            u_parts.append(us[outside] - PIXEL_CENTER_TO_CORNER_PX)
    all_mags = np.concatenate(mag_parts)
    turned_v = np.concatenate(v_parts)
    turned_u = np.concatenate(u_parts)
    if rotation_deg != 0.0:
        # The pivot is the frame center, ``size / 2`` in pixel corner coordinates,
        # written pixel centric, as for the catalog stars.
        pivot_v = size_v / 2.0 - PIXEL_CENTER_TO_CORNER_PX
        pivot_u = size_u / 2.0 - PIXEL_CENTER_TO_CORNER_PX
        rel_v = turned_v - pivot_v
        rel_u = turned_u - pivot_u
        roll = math.radians(rotation_deg)
        cos_r = math.cos(roll)
        sin_r = math.sin(roll)
        turned_v = pivot_v + cos_r * rel_v - sin_r * rel_u
        turned_u = pivot_u + sin_r * rel_v + cos_r * rel_u
    # The shift moves the turned field as it moves the scene's other objects.
    turned_v = turned_v + shift_v
    turned_u = turned_u + shift_u
    # The plane's pixel centers span ``[-margin, size + margin)`` pixel centric, and a
    # deposit at ``p`` shares its flux between the cells ``floor(p)`` and
    # ``floor(p) + 1``, so it reaches the plane when
    # ``-margin - reach_low < p < size + margin + reach_high``.
    in_plane = (
        (turned_v > -margin - reach_low)
        & (turned_v < size_v + margin + reach_high)
        & (turned_u > -margin - reach_low)
        & (turned_u < size_u + margin + reach_high)
    )
    return all_mags[in_plane], turned_v[in_plane], turned_u[in_plane]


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
    rotation_deg: float = 0.0,
    margin: int = 0,
    shift_v: float = 0.0,
    shift_u: float = 0.0,
) -> None:
    """Render the background-sky star field (and optional diffuse floor) in place.

    The star count is drawn from ``log10 N(<m) = a + b*m`` per square degree,
    scaled by the frame's field of view (the detector pixel count times the
    angular pixel scale squared) and the ``density_factor`` multiplier, down to
    the faint cutoff.  Every star renders through the same flux/point-mass path
    as a catalog star, so the scene PSF shapes it.  A non-zero diffuse floor adds
    a flat pedestal (the box-mean downsample leaves a constant unchanged, so it
    is a per-detector-pixel level).  A camera roll turns the field about the frame
    center, filling the corners the turn brings into view from beyond the unrolled
    frame, and the shift then moves every star.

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
        rotation_deg: Camera-roll angle in degrees, from ``+v`` toward ``+u``.
        margin: How many pixels the plane extends past the frame on each side.
        shift_v: V shift (render-grid units) applied to every star after the roll.
            The radiance stage passes the planted offset turned by the roll, R d
            (see :func:`~spindoctor.sim.render.roll.boresight_shift`), so the roll
            turns the field about the boresight.
        shift_u: U shift (render-grid units) applied to every star after the roll,
            the u component of the same R d.
    """
    det_v, det_u = grid.detector_shape
    deg_per_px = float(pixel_scale_arcsec) / 3600.0
    fov_deg2 = det_v * det_u * deg_per_px**2
    plane = _render_sky_counts_cached(
        seed=seed,
        a=float(a),
        b=float(b),
        density_factor=float(density_factor),
        fov_deg2=fov_deg2,
        faint_cutoff_mag=float(faint_cutoff_mag),
        zero_point=float(zero_point),
        exposure_sec=float(exposure_sec),
        grid=grid,
        psf_sigma=float(psf_sigma),
        rotation_deg=float(rotation_deg),
        margin=int(margin),
        shift_v=float(shift_v),
        shift_u=float(shift_u),
    )
    point_plane += plane
    if diffuse_flux_per_px > 0.0:
        # A flat pedestal survives the box-mean downsample as a constant, so the
        # commanded per-detector-pixel level is added directly on every subsample.
        point_plane += float(diffuse_flux_per_px)


def clear_star_caches() -> None:
    """Drop the cached star field and sky-count plane (test/tooling helper)."""
    _render_stars_cached.cache_clear()
    _render_sky_counts_cached.cache_clear()
