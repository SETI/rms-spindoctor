"""Image-side star rendering: the catalog stars and the point-mass deposit.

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

The background sky field (:mod:`spindoctor.sim.render.radiance.sky`) renders every
star it draws through the same flux and point-mass path (:func:`total_flux_for_vmag`
and :func:`point_deposit`).

The rendered :class:`~spindoctor.support.types.MutableStar` records and the
``star_info`` hit-test entries are renderer *output* metadata (they carry the
planted offset, the rendered PSF sigma, and the deposited total flux); they stay
on the image side of the information boundary and are never handed to the
navigator-side models.  The detector stage rewrites each entry's ``total_flux`` to
the electrons the camera delivers when its shutter opens for less than the
integration time.
"""

import copy
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Protocol

import numpy as np

from spindoctor.sim.render.stages import RenderGrid
from spindoctor.sim.scene.declare import declared_value
from spindoctor.sim.scene.truth import Star
from spindoctor.sim.shared.stars import star_record
from spindoctor.support.constants import PIXEL_CENTER_TO_CORNER_PX
from spindoctor.support.stable_math import stable_hypot
from spindoctor.support.types import MutableStar, NDArrayFloatType

__all__ = [
    'STAR_COLOR_REFERENCE_BV',
    'CoreBroadening',
    'LateDeposit',
    'broadening_kernel',
    'broadening_reach',
    'clear_star_caches',
    'deposit_late',
    'deposit_reach',
    'point_deposit',
    'render_stars',
    'total_flux_for_vmag',
]

#: The B-V at which a camera's star zero point is stated: a solar-color star.
STAR_COLOR_REFERENCE_BV = 0.65


@dataclass(frozen=True)
class CoreBroadening:
    """The broadening of a bright star's core, drawn with the star's light kept.

    A bright star's peak reads below its linear value while its aperture light stays near
    linear, which a spread of the star's deposit before the whole kernel (core and wing)
    reproduces; :func:`broadening_kernel` is the spread.  Its variance grows linearly with
    the star's linear predicted peak ``x`` above an onset: ``slope * max(x - onset, 0)``.
    The star's ``x`` follows from its deposited flux through the measured rate of the
    camera's linear stars, so it follows the star's magnitude, the exposure, and the scene's
    filter.

    Parameters:
        peak_dn_per_flux: The linear predicted peak, in DN, per unit of the flux a star
            deposits (the camera's linear peak rate over its clear-filter zero point).
        onset_peak_dn: The linear predicted peak, in DN, below which no variance is added.
        slope_px2_per_dn: The added variance per DN above the onset, in detector pixels
            squared.
    """

    peak_dn_per_flux: float
    onset_peak_dn: float
    slope_px2_per_dn: float

    def variance_px2(self, flux: float) -> float:
        """The variance, in detector pixels squared, a star of this flux is spread with.

        Parameters:
            flux: The star's deposited flux, per detector pixel of area.

        Returns:
            The added variance along each axis, 0 for a star below the onset.
        """
        excess = self.peak_dn_per_flux * float(flux) - self.onset_peak_dn
        return self.slope_px2_per_dn * excess if excess > 0.0 else 0.0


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


#: The largest variance, in cells squared, the three-tap kernel carries: its middle tap
#: ``1 - variance`` stays at least as large as each outer tap ``variance / 2``.
_THREE_TAP_MAX_VARIANCE = 2.0 / 3.0


@lru_cache(maxsize=512)
def broadening_kernel(variance: float) -> NDArrayFloatType:
    """The taps of the spread a bright star's deposit is drawn with, for one axis.

    The taps are at whole-cell offsets, sum to 1, and have a second moment equal to
    ``variance`` at every size.  A variance up to 2/3 is the three taps
    ``[variance / 2, 1 - variance, variance / 2]``.  A larger one is a renormalized,
    sampled Gaussian whose sigma is set so that the sampled taps have that variance, which
    the bare Gaussian does not give once the taps are coarse.

    Parameters:
        variance: The variance along the axis, in cells squared.

    Returns:
        The centered taps, a single tap of 1 for a variance of 0.  The array is read only.
    """
    if variance <= 0.0:
        taps: NDArrayFloatType = np.ones(1)
    elif variance <= _THREE_TAP_MAX_VARIANCE:
        taps = np.array([variance / 2.0, 1.0 - variance, variance / 2.0])
    else:
        reach = int(np.ceil(4.0 * np.sqrt(variance))) + 1
        offsets = np.arange(-reach, reach + 1, dtype=np.float64)

        def sampled(sigma: float) -> NDArrayFloatType:
            """The renormalized Gaussian taps of one sigma."""
            weights: NDArrayFloatType = np.exp(-0.5 * (offsets / sigma) ** 2)
            return weights / weights.sum()

        # The taps' variance rises from 0 with the sigma to that of a flat run, which is
        # larger than the target, so the sigma that gives the target is found by bisection.
        low, high = 1e-3, float(np.sqrt(variance)) + 1.0
        for _ in range(200):
            middle = 0.5 * (low + high)
            if float((sampled(middle) * offsets**2).sum()) < variance:
                low = middle
            else:
                high = middle
        taps = sampled(0.5 * (low + high))
    taps.setflags(write=False)
    return taps


def _cell_transmissions(
    transmission: NDArrayFloatType,
    cell_v: int,
    cell_u: int,
    *,
    margin: int,
    block: int,
) -> tuple[float, float, float, float]:
    """The transmission of the four cells a bilinear deposit shares its mass between.

    Parameters:
        transmission: The plane's transmission, on the render grid.
        cell_v: The v index of the deposit's first cell.
        cell_u: The u index of the deposit's first cell.
        margin: How many pixels the plane extends past the frame on each side.
        block: The width, in pixels of the plane, of one cell along each axis.

    Returns:
        The mean transmission of each cell, in the order (v, u), (v + 1, u), (v, u + 1),
        (v + 1, u + 1), a cell outside the plane transmitting fully.
    """
    size_v, size_u = transmission.shape
    values = []
    for dv, du in ((0, 0), (1, 0), (0, 1), (1, 1)):
        vv = (cell_v + dv) * block + margin
        uu = (cell_u + du) * block + margin
        inside = 0 <= vv < size_v and 0 <= uu < size_u
        if inside:
            values.append(float(transmission[vv : vv + block, uu : uu + block].mean()))
        else:
            values.append(1.0)
    return values[0], values[1], values[2], values[3]


def _bilinear_weights(frac_v: float, frac_u: float) -> tuple[float, float, float, float]:
    """The bilinear weights of a deposit on its four cells, in ``_cell_transmissions`` order."""
    return (
        (1.0 - frac_v) * (1.0 - frac_u),
        frac_v * (1.0 - frac_u),
        (1.0 - frac_v) * frac_u,
        frac_v * frac_u,
    )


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
    variance: float | Callable[[float], float] = 0.0,
    transmission: NDArrayFloatType | None = None,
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
        variance: The variance, in cells squared, of the spread the deposit is drawn with
            (:func:`broadening_kernel`), which conserves the total and the centroid, or a
            function that gives it from the flux the deposit delivers.  0 deposits the
            bare point mass.
        transmission: The plane's transmission on the render grid, which the deposit
            applies to the flux it would deliver as a bare point mass, so that it
            delivers the light left after the foreground, spread by a variance given as a
            function of that flux.  None delivers all of it.
    """
    track = float(stable_hypot(move_v, move_u))
    n_samples = 1 if track < 1e-9 else max(2, int(np.ceil(track)) + 1)
    offsets = [0.0] if n_samples == 1 else list(np.linspace(-0.5, 0.5, n_samples))
    weight = total / n_samples
    share = weight / (block * block)
    size_v, size_u = img.shape
    if transmission is None and not callable(variance) and variance <= 0.0:
        # A bare point mass without a foreground is the plain bilinear deposit.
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
        return
    samples = []
    for t in offsets:
        pos_v = v + t * move_v
        pos_u = u + t * move_u
        v0 = int(np.floor(pos_v))
        u0 = int(np.floor(pos_u))
        fv = pos_v - v0
        fu = pos_u - u0
        if transmission is None:
            open_cells = (1.0, 1.0, 1.0, 1.0)
        else:
            open_cells = _cell_transmissions(transmission, v0, u0, margin=margin, block=block)
        samples.append((v0, u0, fv, fu, open_cells))
    if callable(variance):
        delivered = weight * sum(
            sum(w * t for w, t in zip(_bilinear_weights(fv, fu), open_cells, strict=True))
            for _, _, fv, fu, open_cells in samples
        )
        variance = variance(delivered)
    taps = broadening_kernel(variance)
    reach = (len(taps) - 1) // 2
    spread = np.outer(taps, taps)
    for v0, u0, fv, fu, open_cells in samples:
        if variance > 0.0:
            # Each bilinear cell is weighted by its own transmission before the spread, so the
            # light that survives keeps its centroid at a body's or ring's edge.
            cells = np.zeros((spread.shape[0] + 1, spread.shape[1] + 1))
            for (dv, du), cell_weight, cell_open in zip(
                ((0, 0), (1, 0), (0, 1), (1, 1)),
                _bilinear_weights(fv, fu),
                open_cells,
                strict=True,
            ):
                cells[dv : dv + spread.shape[0], du : du + spread.shape[1]] += (
                    cell_weight * cell_open * spread
                )
            patch = np.kron(cells, np.ones((block, block))) * share
            lo_v = (v0 - reach) * block + margin
            lo_u = (u0 - reach) * block + margin
            cut_v, cut_u = max(0, -lo_v), max(0, -lo_u)
            end_v, end_u = min(size_v, lo_v + patch.shape[0]), min(size_u, lo_u + patch.shape[1])
            if end_v > lo_v + cut_v and end_u > lo_u + cut_u:
                img[lo_v + cut_v : end_v, lo_u + cut_u : end_u] += patch[
                    cut_v : end_v - lo_v, cut_u : end_u - lo_u
                ]
            continue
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
            cell = img[vv : vv + block, uu : uu + block]
            if transmission is None:
                cell += share * frac
            else:
                cell += share * frac * transmission[vv : vv + block, uu : uu + block]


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


def deposit_reach(grid: RenderGrid, psf_sigma: float) -> tuple[float, float]:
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


def broadening_reach(
    grid: RenderGrid, psf_sigma: float, broadening: CoreBroadening | None, flux: float
) -> float:
    """How far a star's broadening carries its light beyond the bare deposit's reach.

    Parameters:
        grid: The render grid of the plane.
        psf_sigma: The scene PSF core sigma in detector pixels, 0 for no PSF.
        broadening: The camera's broadening of a bright star's core, or None for a camera
            that draws none.
        flux: The star's deposited flux, per detector pixel of area.

    Returns:
        The reach, in render pixels, 0 for a star left bare by the broadening.
    """
    variance = 0.0 if broadening is None else broadening.variance_px2(flux)
    if variance <= 0.0:
        return 0.0
    if _deposits_on_detector(grid, psf_sigma):
        return float((len(broadening_kernel(variance)) - 1) // 2 * grid.factor)
    return float((len(broadening_kernel(variance * grid.factor**2)) - 1) // 2)


@dataclass(frozen=True)
class LateDeposit:
    """A bright star's deposit, held until the foreground has dimmed the point sources.

    The arguments are those a deposit takes: the position and drift on the render grid, in
    pixel centric render pixels, and the flux carrying the grid's block weight.

    Parameters:
        v: The centroid v.
        u: The centroid u.
        total: The total flux.
        move_v: The drift along v over the exposure.
        move_u: The drift along u.
    """

    v: float
    u: float
    total: float
    move_v: float
    move_u: float


def point_deposit(
    grid: RenderGrid,
    psf_sigma: float,
    broadening: CoreBroadening | None = None,
    *,
    late: list[LateDeposit] | None = None,
    transmission: NDArrayFloatType | None = None,
) -> _PointDeposit:
    """The deposit for point sources on a render grid, given the scene's PSF.

    A PSF blurs the render grid before the downsample, so a point mass is deposited
    bilinearly on the render grid itself.  Without a PSF a star is its bilinear
    deposit, and on a grid finer than the detector that deposit would reach the
    downsample unblurred: most of it would land in the one detector
    pixel holding the star, and its centroid would be pulled toward that pixel's
    center.  So without a PSF a point mass is deposited bilinearly on the detector
    grid, each detector pixel's share spread evenly over its block of render pixels,
    and the downsample returns the deposit made by a detector-grid render.

    The broadening is the camera's detector response, so it spreads the light a star
    delivers.  A star above the onset is therefore deposited in one of two ways: with
    ``late`` given, its deposit is appended to that list for the caller to make after the
    foreground has dimmed the plane (:func:`deposit_late`); with ``transmission`` given, it
    deposits the flux its bare deposit would leave under that transmission, spread by the
    variance of the width law at that flux, and bare when that flux is below the onset.

    Parameters:
        grid: The render grid of the plane.
        psf_sigma: The scene PSF core sigma in detector pixels, 0 for no PSF.
        broadening: The camera's broadening of a bright star's core, or None for a camera
            that draws none.  A star above its onset is deposited spread by the variance
            of the width law, which conserves its flux.
        late: A list that takes the deposit of every broadened star instead of making it,
            or None to make it.
        transmission: The plane's transmission on the render grid, or None for a plane
            whose light is all delivered.

    Returns:
        A deposit taking a pixel centric render-grid position, a flux carrying the
        grid's block weight, a drift in render pixels, and a margin in render pixels.
    """

    def variance_of(total: float) -> float:
        """The added variance of a star's broadening, in detector pixels squared."""
        if broadening is None:
            return 0.0
        return broadening.variance_px2(total / grid.block_size)

    on_detector = _deposits_on_detector(grid, psf_sigma)
    if not on_detector and broadening is None:
        return _deposit_point_mass
    # A variance in detector pixels squared is that many times as many cells squared on the
    # render grid, whose cell is a render pixel; on the detector grid a cell is a detector pixel.
    cells_squared = 1 if on_detector else grid.factor**2

    def variance_in_cells(flux: float) -> float:
        """The added variance of a star's broadening, in cells squared."""
        return cells_squared * variance_of(flux)

    def deposit(
        img: NDArrayFloatType,
        v: float,
        u: float,
        *,
        total: float,
        move_v: float = 0.0,
        move_u: float = 0.0,
        margin: int = 0,
    ) -> None:
        """Deposit on the render or the detector grid, spread by the star's broadening."""
        variance: float | Callable[[float], float]
        if late is not None:
            # The foreground delivers at most the flux carried by the star, so a star below
            # the onset is below it behind the foreground too.
            if variance_of(total) > 0.0:
                late.append(LateDeposit(v, u, total, move_v, move_u))
                return
            variance = 0.0
        elif transmission is None:
            variance = variance_in_cells(total)
        else:
            variance = variance_in_cells
        if not on_detector:
            _deposit_point_mass(
                img,
                v,
                u,
                total=total,
                move_v=move_v,
                move_u=move_u,
                margin=margin,
                variance=variance,
                transmission=transmission,
            )
            return
        _deposit_point_mass(
            img,
            grid.to_detector_centric(v),
            grid.to_detector_centric(u),
            total=total,
            move_v=grid.to_detector(move_v),
            move_u=grid.to_detector(move_u),
            margin=margin,
            block=grid.factor,
            variance=variance,
            transmission=transmission,
        )

    return deposit


def deposit_late(
    img: NDArrayFloatType,
    late: Sequence[LateDeposit],
    transmission: NDArrayFloatType,
    *,
    grid: RenderGrid,
    psf_sigma: float,
    broadening: CoreBroadening | None,
    margin: int,
) -> None:
    """Make the deposits a plane held back, spreading the light left after the foreground.

    Parameters:
        img: The point-source plane, whose light the foreground has already dimmed.
        late: The held deposits.
        transmission: The plane's transmission through the foreground.
        grid: The render grid of the plane.
        psf_sigma: The scene PSF core sigma in detector pixels, 0 for no PSF.
        broadening: The camera's broadening of a bright star's core.
        margin: How many pixels the plane extends past the frame on each side.
    """
    deposit = point_deposit(grid, psf_sigma, broadening, transmission=transmission)
    for held in late:
        deposit(
            img,
            held.v,
            held.u,
            total=held.total,
            move_v=held.move_v,
            move_u=held.move_u,
            margin=margin,
        )


@dataclass(frozen=True)
class _StarPlacement:
    """How the planted pointing places the scene's stars on the render grid.

    A camera roll rotates the whole frame about the boresight, the uv center of the
    frame after the planted offset.  The rendered star position is the catalog
    position rotated by the roll about the frame center, then translated by the offset
    turned by the roll, which together turn it about the boresight.  The star record
    keeps its unrotated catalog (v, u) so the NavModel predicts the unshifted geometry
    and a star technique recovers BOTH the rotation and the translation.  The rotation
    matrix matches the navigator's ``similarity_transform_fit`` convention (maps
    catalog -> detection in ``(v, u)`` order), so the fitted angle equals the roll.
    Every direction that a star carries turns with it: its smear track, the offset of its
    companion, and its planted catalog error, so a rolled star is the unrolled one
    turned with the frame.

    Parameters:
        rotation_deg: The planted roll in degrees.
        cos_t: The roll's cosine.
        sin_t: The roll's sine.
        shift_v: The planted offset turned by the roll, v, in render pixels.
        shift_u: The u component of the same shift.
        half_px: Half a detector pixel in render pixels, the step from a pixel corner
            coordinate to a pixel centric one.
        roll_center_v: The frame center's v, pixel centric, in render pixels.
        roll_center_u: The frame center's u, pixel centric, in render pixels.
    """

    rotation_deg: float
    cos_t: float
    sin_t: float
    shift_v: float
    shift_u: float
    half_px: float
    roll_center_v: float
    roll_center_u: float

    def turn(self, dv: float, du: float) -> tuple[float, float]:
        """Turn an image-plane vector by the roll.

        Parameters:
            dv: The vector's v component.
            du: The vector's u component.

        Returns:
            The turned vector.
        """
        if self.rotation_deg == 0.0:
            return dv, du
        return self.cos_t * dv - self.sin_t * du, self.sin_t * dv + self.cos_t * du

    def place(
        self, star_v: float, star_u: float, *, err_v: float, err_u: float
    ) -> tuple[float, float]:
        """Place a star's catalog position on the render grid.

        Parameters:
            star_v: The catalog v in render pixels, pixel corner coordinates.
            star_u: The catalog u in render pixels, pixel corner coordinates.
            err_v: The turned catalog error, v, in render pixels.
            err_u: The turned catalog error, u, in render pixels.

        Returns:
            The rendered position, pixel centric, in render pixels.
        """
        rel_v = star_v - self.half_px - self.roll_center_v
        rel_u = star_u - self.half_px - self.roll_center_u
        rot_v = self.cos_t * rel_v - self.sin_t * rel_u
        rot_u = self.sin_t * rel_v + self.cos_t * rel_u
        return (
            self.roll_center_v + rot_v + self.shift_v + err_v,
            self.roll_center_u + rot_u + self.shift_u + err_u,
        )


def _star_placement(
    grid: RenderGrid, *, rotation_deg: float, shift_v: float, shift_u: float
) -> _StarPlacement:
    """The placement of a frame's stars under the planted roll and shift.

    Parameters:
        grid: The render grid.
        rotation_deg: The planted roll in degrees.
        shift_v: The planted offset turned by the roll, v, in render pixels.
        shift_u: The u component of the same shift.

    Returns:
        The placement.
    """
    theta = np.radians(rotation_deg)
    size_v, size_u = grid.shape
    # A star's catalog position arrives in pixel corner coordinates and is placed in
    # pixel centric ones; the half detector pixel between the two converts to the
    # render grid alongside every other length.
    half_px = grid.to_render(PIXEL_CENTER_TO_CORNER_PX)
    # The pivot is the frame's center, ``size / 2`` in pixel corner coordinates,
    # written here pixel centric -- the same point the body and ring paths turn
    # their geometry about.  Pivoting on ``size / 2`` read pixel centric instead
    # would put the star field's center of rotation half a detector pixel from
    # theirs, and a rolled scene would plant a truth its own bodies and rings
    # disagreed with (#642).
    return _StarPlacement(
        rotation_deg=rotation_deg,
        cos_t=float(np.cos(theta)),
        sin_t=float(np.sin(theta)),
        shift_v=shift_v,
        shift_u=shift_u,
        half_px=half_px,
        roll_center_v=size_v / 2.0 - half_px,
        roll_center_u=size_u / 2.0 - half_px,
    )


@dataclass(frozen=True)
class _StarDraw:
    """What every star of one render shares: its grid, flux scale, and deposit.

    Parameters:
        grid: The render grid.
        placement: The placement under the planted roll and shift.
        deposit: The point-mass deposit for the render's PSF.
        zero_point: Flux a magnitude-0 star deposits per second.
        exposure_sec: The integration time in seconds.
        color_mag_per_bv: How many magnitudes brighter a star renders per magnitude of
            B-V above :data:`STAR_COLOR_REFERENCE_BV`.
        margin: How many pixels the plane extends past the frame on each side.
        rendered_sigma: The PSF core sigma in render pixels.
        psf_half: The hit-test half-window in render pixels.
        scatter_px: The scene's catalog-scatter sigma in render pixels.
        smear_vu: The scene's star smear ``(v, u)`` over the exposure, in detector pixels.
        broadening: The camera's broadening of a bright star's core, or None for a camera
            that draws none.
    """

    grid: RenderGrid
    placement: _StarPlacement
    deposit: _PointDeposit
    zero_point: float
    exposure_sec: float
    color_mag_per_bv: float
    margin: int
    rendered_sigma: float
    psf_half: int
    scatter_px: float
    smear_vu: tuple[float, float]
    broadening: CoreBroadening | None


def _catalog_error(
    star_params: Star, draw: _StarDraw, scatter_rng: np.random.Generator | None
) -> tuple[float, float]:
    """A star's planted catalog error on the render grid, turned by the roll.

    The explicit per-star error plus the seeded scene scatter draw displaces the
    RENDERED star off the catalog position the navigator predicts from; it is
    unrecoverable astrometric residual.

    Parameters:
        star_params: The typed scene star.
        draw: What every star of the render shares.
        scatter_rng: The scene's scatter stream, or None for a scene without scatter.

    Returns:
        The error ``(v, u)`` in render pixels.
    """
    err_v, err_u = draw.grid.to_render_point(
        float(declared_value(star_params, 'catalog_error_v')),
        float(declared_value(star_params, 'catalog_error_u')),
    )
    if scatter_rng is not None:
        err_v += float(scatter_rng.normal(0.0, draw.scatter_px))
        err_u += float(scatter_rng.normal(0.0, draw.scatter_px))
    return draw.placement.turn(err_v, err_u)


def _render_one_star(
    img: NDArrayFloatType,
    star: MutableStar,
    star_params: Star,
    *,
    draw: _StarDraw,
    scatter_rng: np.random.Generator | None,
) -> dict[str, Any]:
    """Deposit one star, and any companion, and return its hit-test entry.

    Parameters:
        img: The point-source plane, deposited into in place.
        star: The star's record, which carries its catalog position and magnitude.
        star_params: The typed scene star.
        draw: What every star of the render shares.
        scatter_rng: The scene's scatter stream, or None for a scene without scatter.

    Returns:
        The star's hit-test entry, in detector pixels.
    """
    grid = draw.grid
    placement = draw.placement
    # The record states the catalog position in detector pixel corner coordinates,
    # which convert to the render grid by the grid's multiply.  The placement -- the
    # roll center, the planted offset, the catalog error, the hit-test entries -- is
    # pixel centric there, and ``corner * factor - PIXEL_CENTER_TO_CORNER_PX * factor``
    # is ``(corner - PIXEL_CENTER_TO_CORNER_PX) * factor``, which is that position.
    # A pixel centric detector coordinate times the factor falls (factor - 1) / 2
    # render pixels short of the center of its detector pixel's block, so the deposit
    # moves by the block center of detector pixel 0 and centroids exactly at its
    # catalog position.
    star_v, star_u = grid.to_render_point(star.v, star.u)
    err_v, err_u = _catalog_error(star_params, draw, scatter_rng)
    star_offset_v, star_offset_u = placement.place(star_v, star_u, err_v=err_v, err_u=err_u)
    move_v, move_u = placement.turn(*grid.to_render_point(*draw.smear_vu))
    grid_shift = grid.to_render_centric(0.0)

    # A variable star renders at a brightness delta_mag off its catalog vmag
    # (positive = fainter); the catalog vmag stays what the navigator sees.
    vmag = star.vmag if star.vmag is not None else 8.0
    delta_mag = float(declared_value(star_params, 'delta_mag'))
    # The camera's color coefficient brightens a star by its own B-V above the
    # reference color, which the record holds as the two Johnson magnitudes' difference.
    # The companion shares the primary's color.
    # The shared record builder always sets both magnitudes.
    mag_b, mag_v = star.johnson_mag_b, star.johnson_mag_v
    color_mag = 0.0
    if mag_b is not None and mag_v is not None:
        color_mag = -draw.color_mag_per_bv * (mag_b - mag_v - STAR_COLOR_REFERENCE_BV)
    total = total_flux_for_vmag(
        float(vmag) + delta_mag + color_mag,
        zero_point=draw.zero_point,
        exposure_sec=draw.exposure_sec,
    )
    draw.deposit(
        img,
        star_offset_v + grid_shift,
        star_offset_u + grid_shift,
        total=total * grid.block_size,
        move_v=move_v,
        move_u=move_u,
        margin=draw.margin,
    )

    # An unresolved companion is a second point mass at sep_px / angle_deg,
    # companion.delta_mag fainter than the primary after its variability.  Both
    # convolve through the scene PSF, so the blended photocenter sits off the catalog
    # position by a magnitude-weighted amount -- a physical catalog error, rendered
    # here, never told to the navigator.
    companion = star_params.companion
    has_companion = companion is not None and float(declared_value(companion, 'sep_px')) > 0.0
    if companion is not None and has_companion:
        sep = grid.to_render(float(declared_value(companion, 'sep_px')))
        angle = np.radians(float(declared_value(companion, 'angle_deg')))
        comp_dmag = float(declared_value(companion, 'delta_mag'))
        comp_total = total_flux_for_vmag(
            float(vmag) + delta_mag + color_mag + comp_dmag,
            zero_point=draw.zero_point,
            exposure_sec=draw.exposure_sec,
        )
        comp_dv, comp_du = placement.turn(sep * float(np.cos(angle)), sep * float(np.sin(angle)))
        draw.deposit(
            img,
            star_offset_v + grid_shift + comp_dv,
            star_offset_u + grid_shift + comp_du,
            total=comp_total * grid.block_size,
            move_v=move_v,
            move_u=move_u,
            margin=draw.margin,
        )

    # Truth metadata: the rendered-vs-catalog delta (position error and magnitude
    # offset), whether a companion was planted, and the realized navigable flag.  The
    # pixel-space keys convert back to detector pixels through the grid.  These stay on
    # the image side of the boundary.
    # The camera's broadening adds its variance to the rendered width of a bright star, so
    # the hit-test width carries it: the star's bare flux gives the width it has where the
    # foreground leaves it open.
    broadened_variance = 0.0 if draw.broadening is None else draw.broadening.variance_px2(total)
    sigma = float(stable_hypot(grid.to_detector(draw.rendered_sigma), np.sqrt(broadened_variance)))
    half = float(max(grid.to_detector(draw.psf_half), int(np.round(3.0 * sigma))))
    return {
        'name': star.name,
        'center_v': grid.to_detector(star_offset_v),
        'center_u': grid.to_detector(star_offset_u),
        'sigma': sigma,
        'psf_half_v': half,
        'psf_half_u': half,
        'total_flux': total,
        'catalog_error_v': grid.to_detector(err_v),
        'catalog_error_u': grid.to_detector(err_u),
        'delta_mag': delta_mag,
        'has_companion': has_companion,
        'navigable': bool(declared_value(star_params, 'navigable')),
    }


@lru_cache(maxsize=1)
def _render_stars_cached(
    stars_params: tuple[Star, ...],
    *,
    shift_v: float,
    shift_u: float,
    zero_point: float,
    exposure_sec: float,
    color_mag_per_bv: float,
    psf_sigma: float,
    rotation_deg: float,
    grid: RenderGrid,
    catalog_scatter_px: float,
    catalog_scatter_seed: int,
    margin: int,
    smear_vu: tuple[float, float],
    broadening: CoreBroadening | None,
    hold_broadened: bool,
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
    rendered_sigma = grid.to_render(psf_sigma)
    held: list[LateDeposit] = []
    draw = _StarDraw(
        grid=grid,
        placement=_star_placement(
            grid, rotation_deg=rotation_deg, shift_v=shift_v, shift_u=shift_u
        ),
        deposit=point_deposit(grid, psf_sigma, broadening, late=held if hold_broadened else None),
        zero_point=zero_point,
        exposure_sec=exposure_sec,
        color_mag_per_bv=color_mag_per_bv,
        margin=margin,
        rendered_sigma=rendered_sigma,
        # The hit-test half-window records the rendered star extent (a few sigma of
        # the scene PSF).  The floor is one detector pixel, matching the editor's
        # one-pixel click-target floor: a narrow-PSF star would otherwise record a
        # sub-pixel window and leave the editor without a whole-pixel hit target.
        psf_half=max(grid.to_render_count(1), int(np.round(3.0 * rendered_sigma))),
        scatter_px=grid.to_render(catalog_scatter_px),
        smear_vu=smear_vu,
        broadening=broadening,
    )
    # A scene-level catalog-scatter sigma draws a per-star position error from a
    # seeded stream (byte-stable across processes), added to any explicit
    # per-star catalog_error.  The stream is consumed in star order so a scene's
    # scatter realization is reproducible; scenes with no scatter draw nothing.
    scatter_rng = np.random.default_rng(catalog_scatter_seed) if draw.scatter_px > 0.0 else None
    for i, star_params in enumerate(stars_params):
        # The record is built by the builder shared with the navigator-side star
        # model, so both sides' catalog defaults match.  It reads only idealized
        # keys, so the record carries the catalog (v, u) and vmag -- never the
        # planted error that displaces the rendered star.
        star = star_record(star_params, index=i, frame_shape_vu=grid.detector_shape)
        sim_star_list.append(star)
        star_info.append(
            _render_one_star(img, star, star_params, draw=draw, scatter_rng=scatter_rng)
        )
    return (img, sim_star_list, star_info, tuple(held))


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
    color_mag_per_bv: float = 0.0,
    rotation_deg: float = 0.0,
    catalog_scatter_px: float = 0.0,
    catalog_scatter_seed: int = 0,
    margin: int = 0,
    smear_vu: tuple[float, float] = (0.0, 0.0),
    broadening: CoreBroadening | None = None,
    late: list[LateDeposit] | None = None,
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
        color_mag_per_bv: The camera's color coefficient: how many magnitudes brighter a
            star renders per magnitude of its B-V above
            :data:`STAR_COLOR_REFERENCE_BV`.  A star's B-V comes from its spectral class
            through its record.  0 renders every star by its magnitude alone.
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
        smear_vu: How far the camera's attitude carries every star across the frame over
            the exposure, ``(v, u)`` in detector pixels.  Each star renders as a streak
            of that length.
        broadening: The camera's broadening of a bright star's core, or None for a camera
            that draws none.  A star above its onset deposits spread by a Gaussian, with
            its flux conserved.
        late: A list that takes the deposit of every broadened star instead of the plane,
            for the caller to make after the foreground has dimmed the plane
            (:func:`deposit_late`); None deposits them here.
    """
    if not stars_params:
        # Adding an all-zero deposit would leave the plane as it is, but would write
        # every pixel of two frame-sized planes.
        return point_plane, [], []
    cached_img, cached_star_list, cached_star_info, cached_late = _render_stars_cached(
        tuple(stars_params),
        shift_v=shift_v,
        shift_u=shift_u,
        zero_point=zero_point,
        exposure_sec=exposure_sec,
        color_mag_per_bv=color_mag_per_bv,
        psf_sigma=psf_sigma,
        rotation_deg=rotation_deg,
        grid=grid,
        catalog_scatter_px=catalog_scatter_px,
        catalog_scatter_seed=catalog_scatter_seed,
        margin=margin,
        smear_vu=smear_vu,
        broadening=broadening,
        hold_broadened=late is not None,
    )
    if late is not None:
        late.extend(cached_late)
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


def clear_star_caches() -> None:
    """Drop the cached star field and broadening kernels (test/tooling helper)."""
    _render_stars_cached.cache_clear()
    broadening_kernel.cache_clear()
