"""Whole-scene point-spread function for the optics stage.

The camera's PSF blurs the entire composed radiance image, so the limb
gradient, the ring-edge gradient, and every star shape inherit one profile.
The kernel is a core Gaussian plus a wing::

    K(r) = (1 - w) * G_norm(r; sigma_v, sigma_u) + w * W_norm(r)

Each camera's entry states the wing's form.  A Moffat wing is
``(1 + (r / r0)**2) ** (-n / 2)``.  A power-law wing is ``r**-index`` between
``r_inner`` and ``r_outer``, flat inside ``r_inner`` and zero beyond ``r_outer``.
Each term is separately normalized to unit sum over the truncation window, so
``w`` is exactly the fraction of the kernel's energy in the wing and the whole
kernel conserves flux.  The Gaussian core is elliptical (``sigma_v`` may differ
from ``sigma_u``, and its axes turn by ``angle_deg``); the wing is isotropic.  All radii
are in detector pixels; the kernel is sampled on the render grid, and the whole
convolution runs there before the box downsample.

A scene's pointing jitter is a second kernel, the track the pointing traced during the
exposure, on the same render grid.  The two are convolved into one kernel before any
plane is blurred, so stars, bodies, rings, and sky all inherit the jitter through the
one blur, and a scene without jitter gets the optics kernel unchanged.  Each track
position is spread over the four render pixels around it by bilinear weights, which
conserves flux and the track's mean position; the spreading adds at most a quarter of a
render pixel squared to the track's variance across an off-axis direction.

A plane is usually zero away from the bodies, rings, and stars.  The blur
therefore convolves each cluster of lit pixels on its own crop (see the
lit_clusters module) and adds the results.  Convolution is linear, so the sum is
the blur of the whole plane.  A crop's blur reaches the kernel's half-width past
the crop and is exactly zero beyond it.  The FFTs are smaller than the frame's,
so they round differently from one whole-frame convolution: by up to about 1e-15
of the peak on lit pixels.  In the dark, where the whole-frame FFT leaves residue
of that size, the crops leave exact zeros.  Each crop's FFT covers the crop
widened by the kernel.  When those areas would add up to at least the frame's
area widened the same way, the plane is blurred in one piece.
"""

import dataclasses
import math
from functools import lru_cache

import numpy as np
from scipy import fft as sp_fft
from scipy.signal import fftconvolve

from spindoctor.sim.instruments.schema import MoffatWing, PsfKernel, PsfWing
from spindoctor.sim.render.optics.lit_clusters import cluster_crop, find_lit_clusters
from spindoctor.sim.render.stages import RenderGrid
from spindoctor.sim.scene.declare import declared_value
from spindoctor.sim.scene.truth_optics import OpticsPsfJitter
from spindoctor.support.types import NDArrayFloatType

__all__ = [
    'apply_psf',
    'binned_psf_kernel',
    'clear_psf_caches',
    'jitter_kernel',
    'psf_kernel',
    'wing_profile',
]

#: The widest spacing, in render pixels, of the samples along a Gaussian jitter track.
_TRACK_SPACING_PX = 0.25


def wing_profile(wing: PsfWing, r_det: NDArrayFloatType) -> NDArrayFloatType:
    """The wing's unnormalized level at each radius.

    Parameters:
        wing: The wing's form and parameters, radii in detector pixels.
        r_det: The radii, in detector pixels.

    Returns:
        The wing's level at each radius, 1 at the center.
    """
    if isinstance(wing, MoffatWing):
        moffat: NDArrayFloatType = (1.0 + (r_det / wing.r0) ** 2) ** (-wing.n / 2.0)
        return moffat
    # Flat inside r_inner, r**-index out to r_outer, and zero beyond it.
    falling = (np.maximum(r_det, wing.r_inner) / wing.r_inner) ** (-wing.index)
    power: NDArrayFloatType = np.where(r_det <= wing.r_outer, falling, 0.0)
    return power


def _track_points(
    jitter: OpticsPsfJitter, grid: RenderGrid
) -> tuple[NDArrayFloatType, NDArrayFloatType, NDArrayFloatType]:
    """The positions of a jitter track in render pixels, with their weights.

    A Gaussian track is sampled along its direction out to four sigma, every quarter of
    a render pixel or every half sigma when that is finer, and one of zero width is a
    single sample at the origin; a discrete track is its steps and their dwell weights.

    Parameters:
        jitter: The track.
        grid: The render grid the track is drawn on.

    Returns:
        The offsets along v and along u in render pixels, and the weights, which sum to 1.
    """
    if jitter.steps:
        dv = np.array([float(declared_value(step, 'dv_px')) for step in jitter.steps])
        du = np.array([float(declared_value(step, 'du_px')) for step in jitter.steps])
        weight = np.array([float(declared_value(step, 'dwell')) for step in jitter.steps])
    else:
        sigma = float(declared_value(jitter, 'sigma_px')) * grid.factor
        if sigma == 0.0:
            return np.zeros(1), np.zeros(1), np.ones(1)
        angle = np.radians(float(declared_value(jitter, 'angle_deg')))
        spacing = min(_TRACK_SPACING_PX, sigma / 2.0)
        reach = max(int(np.ceil(4.0 * sigma / spacing)), 1)
        along = np.arange(-reach, reach + 1) * spacing
        weight = np.exp(-0.5 * (along / sigma) ** 2)
        dv, du = along * np.cos(angle), along * np.sin(angle)
        return dv, du, weight / weight.sum()
    return dv * grid.factor, du * grid.factor, weight / weight.sum()


def jitter_kernel(jitter: OpticsPsfJitter, *, radius: int, grid: RenderGrid) -> NDArrayFloatType:
    """Build a pointing-jitter track as a kernel on the render grid.

    Each track position's weight is split over the four render pixels around it by
    bilinear weights.  A position outside the window is dropped, and the rest are
    renormalized, so the kernel always sums to 1.

    Parameters:
        jitter: The track, its offsets in detector pixels.
        radius: The kernel's half-width in render pixels.
        grid: The render grid the kernel is sampled on.

    Returns:
        A square kernel of ``2 * radius + 1`` render pixels on a side, summing to 1.0.
    """
    dv, du, weight = _track_points(jitter, grid)
    size = 2 * radius + 1
    image = np.zeros((size, size))
    v_floor, u_floor = np.floor(dv), np.floor(du)
    for shift_v in (0, 1):
        for shift_u in (0, 1):
            frac_v = dv - v_floor
            frac_u = du - u_floor
            share = (frac_v if shift_v else 1.0 - frac_v) * (frac_u if shift_u else 1.0 - frac_u)
            row = (v_floor + shift_v).astype(int) + radius
            col = (u_floor + shift_u).astype(int) + radius
            inside = (row >= 0) & (row < size) & (col >= 0) & (col < size)
            np.add.at(image, (row[inside], col[inside]), (weight * share)[inside])
    total = float(image.sum())
    if total <= 0.0:
        raise ValueError('the jitter track lies entirely outside the PSF window')
    image /= total
    return image


def _jitter_active(jitter: OpticsPsfJitter | None) -> bool:
    """Whether a jitter block spreads light at all."""
    if jitter is None:
        return False
    return bool(jitter.steps) or float(declared_value(jitter, 'sigma_px')) > 0.0


@lru_cache(maxsize=8)
def psf_kernel(
    kernel: PsfKernel,
    *,
    truncation_px: int,
    grid: RenderGrid,
    jitter: OpticsPsfJitter | None = None,
) -> NDArrayFloatType:
    """Build the core-plus-wing PSF kernel, with any pointing jitter, on the render grid.

    Parameters:
        kernel: The kernel, radii in detector pixels.
        truncation_px: Kernel half-width in detector pixels.
        grid: The render grid the kernel is sampled on.
        jitter: The pointing track during the exposure, convolved into the optics kernel
            and cut to the same window; None or a zero track leaves the kernel as is.

    Returns:
        A square kernel summing to 1.0, ``truncation_px`` detector pixels converted to
        render pixels on each side of its center.
    """
    sigma_v, sigma_u, w = float(kernel.sigma_v), float(kernel.sigma_u), float(kernel.w)
    radius = grid.to_render_count(truncation_px)
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    dv_render, du_render = np.meshgrid(offsets, offsets, indexing='ij')
    # The kernel is sampled on the render grid but parameterized in detector
    # pixels, so each render-pixel offset converts back to detector units.
    dv_det = grid.to_detector(dv_render)
    du_det = grid.to_detector(du_render)

    # The core's first principal axis lies ``angle_deg`` from u toward v; at 0 the axes are
    # u and v themselves.
    angle = math.radians(float(kernel.angle_deg))
    along_u = du_det * math.cos(angle) + dv_det * math.sin(angle)
    along_v = dv_det * math.cos(angle) - du_det * math.sin(angle)
    gaussian = np.exp(-0.5 * ((along_v / sigma_v) ** 2 + (along_u / sigma_u) ** 2))
    gaussian /= gaussian.sum()

    r_det = np.sqrt(dv_det**2 + du_det**2)
    wing = wing_profile(kernel.wing, r_det)
    wing /= wing.sum()

    image: NDArrayFloatType = (1.0 - w) * gaussian + w * wing
    if jitter is not None and _jitter_active(jitter):
        track = jitter_kernel(jitter, radius=radius, grid=grid)
        image = _full_convolution(image, track)[radius : 3 * radius + 1, radius : 3 * radius + 1]
        image /= image.sum()
    return image


def clear_psf_caches() -> None:
    """Drop the cached PSF kernels (test/tooling helper)."""
    psf_kernel.cache_clear()


def apply_psf(
    signal: NDArrayFloatType,
    point_e: NDArrayFloatType,
    *,
    kernel: PsfKernel,
    truncation_px: int,
    grid: RenderGrid,
    jitter: OpticsPsfJitter | None = None,
) -> None:
    """Convolve the signal and point-source planes with the PSF kernel in place.

    Both planes share every optical transform, so the same kernel blurs the
    intensive signal (bodies, rings, sky) and the point-source electrons.  Each
    plane is blurred by FFT convolution, cluster by cluster as the module
    docstring describes.

    Parameters:
        signal: The intensive-signal plane on the render grid, modified in place.
        point_e: The point-source plane on the render grid, modified in place.
        kernel: The kernel, radii in detector pixels.
        truncation_px: Kernel half-width in detector pixels.
        grid: The render grid the planes are on.
        jitter: The pointing track folded into the kernel, or None.
    """
    image = psf_kernel(kernel, truncation_px=int(truncation_px), grid=grid, jitter=jitter)
    _blur_plane(signal, image)
    _blur_plane(point_e, image)


def _full_convolution(image: NDArrayFloatType, kernel: NDArrayFloatType) -> NDArrayFloatType:
    """The full linear convolution of an image with a kernel, by FFT.

    These are the steps ``scipy.signal.fftconvolve`` takes for two real 2-D arrays,
    so the result is the same to the last bit, without its copies: the spectra are
    multiplied in place when the product keeps the image spectrum's type, the inverse
    transform may reuse the product's memory, and the result is a view of the inverse
    transform.  On an oversampled frame each of those copies costs about as much as a
    transform.  An image or kernel one pixel wide or tall goes to ``fftconvolve``
    itself, which transforms only the axes along which both are longer than one
    pixel, and multiplies when there are none.

    Parameters:
        image: The image.
        kernel: The kernel.

    Returns:
        The ``(rows + kernel rows - 1, columns + kernel columns - 1)`` convolution.
    """
    if 1 in image.shape or 1 in kernel.shape:
        whole: NDArrayFloatType = fftconvolve(image, kernel)
        return whole
    shape = [image.shape[axis] + kernel.shape[axis] - 1 for axis in (0, 1)]
    fshape = [sp_fft.next_fast_len(size, True) for size in shape]
    spectrum = sp_fft.rfftn(image, fshape, axes=[0, 1])
    kernel_spectrum = sp_fft.rfftn(kernel, fshape, axes=[0, 1])
    if spectrum.dtype == np.result_type(spectrum, kernel_spectrum):
        spectrum *= kernel_spectrum
    else:
        # A float32 image's spectrum is complex64; fftconvolve multiplies it by the
        # float64 kernel's in complex128, and so does this.
        spectrum = spectrum * kernel_spectrum
    full: NDArrayFloatType = sp_fft.irfftn(spectrum, fshape, axes=[0, 1], overwrite_x=True)
    return full[: shape[0], : shape[1]]


def _blur_plane(plane: NDArrayFloatType, kernel: NDArrayFloatType) -> None:
    """Convolve one plane with an odd-sized kernel in place, cluster by cluster.

    Parameters:
        plane: The render-grid plane, modified in place.
        kernel: The square kernel, of odd size ``2 * half + 1``.
    """
    clusters = find_lit_clusters(plane)
    if not clusters.boxes:
        return
    size_v, size_u = plane.shape
    half = kernel.shape[0] // 2
    # An FFT convolution costs about the area it transforms: each crop widened by
    # the kernel's width, against the whole frame widened by the same.
    cluster_area = sum(
        (v.stop - v.start + 2 * half) * (u.stop - u.start + 2 * half) for v, u in clusters.boxes
    )
    if cluster_area >= (size_v + 2 * half) * (size_u + 2 * half):
        # The 'same' convolution is the full one less ``half`` on every side.
        plane[:] = _full_convolution(plane, kernel)[half : half + size_v, half : half + size_u]
        return
    # Every crop is blurred before the plane is written, so each reads the plane as it
    # was, without a copy of the whole plane.
    blurs = [
        _full_convolution(cluster_crop(clusters, plane, index, rows, cols), kernel)
        for index, (rows, cols) in enumerate(clusters.boxes)
    ]
    plane[:] = 0.0
    for (rows, cols), blurred in zip(clusters.boxes, blurs, strict=True):
        # The full convolution's first sample sits ``half`` pixels before the
        # crop; clip it to the frame.
        out_v = slice(max(rows.start - half, 0), min(rows.stop + half, size_v))
        out_u = slice(max(cols.start - half, 0), min(cols.stop + half, size_u))
        first_v = out_v.start - (rows.start - half)
        first_u = out_u.start - (cols.start - half)
        plane[out_v, out_u] += blurred[
            first_v : first_v + out_v.stop - out_v.start,
            first_u : first_u + out_u.stop - out_u.start,
        ]


def binned_psf_kernel(kernel: PsfKernel, binning: int) -> PsfKernel:
    """A native PSF kernel restated in pixels binned by ``binning``.

    The radii (the core's sigmas and the wing's radii) shrink by the factor; the wing
    energy fraction ``w`` and the wing's index are dimensionless.  The binned pixel's
    own b-by-b box is the render grid's pixel integration, so the kernel leaves it out.

    Parameters:
        kernel: The native kernel, radii in native pixels.
        binning: The binning factor.

    Returns:
        The kernel in binned pixels.
    """
    wing: PsfWing
    if isinstance(kernel.wing, MoffatWing):
        wing = dataclasses.replace(kernel.wing, r0=kernel.wing.r0 / binning)
    else:
        wing = dataclasses.replace(
            kernel.wing,
            r_inner=kernel.wing.r_inner / binning,
            r_outer=kernel.wing.r_outer / binning,
        )
    return dataclasses.replace(
        kernel,
        sigma_v=kernel.sigma_v / binning,
        sigma_u=kernel.sigma_u / binning,
        wing=wing,
    )
