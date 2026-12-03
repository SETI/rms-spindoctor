"""Whole-scene point-spread function for the optics stage.

The camera's PSF blurs the entire composed radiance image, so the limb
gradient, the ring-edge gradient, and every star shape inherit one profile.
The kernel is a core Gaussian plus a Moffat wing::

    K(r) = (1 - w) * G_norm(r; sigma_v, sigma_u) + w * M_norm(r; r0, n)

Each term is separately normalized to unit sum over the truncation window, so
``w`` is exactly the fraction of the kernel's energy in the wing and the whole
kernel conserves flux.  The Gaussian core is elliptical (``sigma_v`` may differ
from ``sigma_u``); the Moffat wing is isotropic.  All radii are in detector
pixels; the kernel is sampled on the render grid, and the whole
convolution runs there before the box downsample.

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

from collections.abc import Mapping
from functools import lru_cache

import numpy as np
from scipy import fft as sp_fft
from scipy.signal import fftconvolve

from spindoctor.sim.render.optics.lit_clusters import cluster_crop, find_lit_clusters
from spindoctor.sim.render.stages import RenderGrid
from spindoctor.support.types import NDArrayFloatType

__all__ = [
    'apply_psf',
    'binned_psf_kernel',
    'clear_psf_caches',
    'psf_kernel',
]


@lru_cache(maxsize=8)
def psf_kernel(
    sigma_v: float,
    sigma_u: float,
    w: float,
    r0: float,
    n: float,
    *,
    truncation_px: int,
    grid: RenderGrid,
) -> NDArrayFloatType:
    """Build the core-plus-wing PSF kernel on the render grid.

    Parameters:
        sigma_v: Gaussian core sigma along v, in detector pixels.
        sigma_u: Gaussian core sigma along u, in detector pixels.
        w: Wing energy fraction in [0, 1] (the Moffat term's total weight).
        r0: Moffat core radius in detector pixels.
        n: Moffat index.
        truncation_px: Kernel half-width in detector pixels.
        grid: The render grid the kernel is sampled on.

    Returns:
        A square kernel summing to 1.0, ``truncation_px`` detector pixels converted to
        render pixels on each side of its center.
    """
    radius = grid.to_render_count(truncation_px)
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    dv_render, du_render = np.meshgrid(offsets, offsets, indexing='ij')
    # The kernel is sampled on the render grid but parameterized in detector
    # pixels, so each render-pixel offset converts back to detector units.
    dv_det = grid.to_detector(dv_render)
    du_det = grid.to_detector(du_render)

    gaussian = np.exp(-0.5 * ((dv_det / sigma_v) ** 2 + (du_det / sigma_u) ** 2))
    gaussian /= gaussian.sum()

    r_det = np.sqrt(dv_det**2 + du_det**2)
    moffat = (1.0 + (r_det / r0) ** 2) ** (-n / 2.0)
    moffat /= moffat.sum()

    kernel: NDArrayFloatType = (1.0 - w) * gaussian + w * moffat
    return kernel


def clear_psf_caches() -> None:
    """Drop the cached PSF kernels (test/tooling helper)."""
    psf_kernel.cache_clear()


def apply_psf(
    signal: NDArrayFloatType,
    point_e: NDArrayFloatType,
    *,
    sigma_v: float,
    sigma_u: float,
    w: float,
    r0: float,
    n: float,
    truncation_px: int,
    grid: RenderGrid,
) -> None:
    """Convolve the signal and point-source planes with the PSF kernel in place.

    Both planes share every optical transform, so the same kernel blurs the
    intensive signal (bodies, rings, sky) and the point-source electrons.  Each
    plane is blurred by FFT convolution, cluster by cluster as the module
    docstring describes.

    Parameters:
        signal: The intensive-signal plane on the render grid, modified in place.
        point_e: The point-source plane on the render grid, modified in place.
        sigma_v: Gaussian core sigma along v, in detector pixels.
        sigma_u: Gaussian core sigma along u, in detector pixels.
        w: Wing energy fraction in [0, 1].
        r0: Moffat core radius in detector pixels.
        n: Moffat index.
        truncation_px: Kernel half-width in detector pixels.
        grid: The render grid the planes are on.
    """
    kernel = psf_kernel(
        float(sigma_v),
        float(sigma_u),
        float(w),
        float(r0),
        float(n),
        truncation_px=int(truncation_px),
        grid=grid,
    )
    _blur_plane(signal, kernel)
    _blur_plane(point_e, kernel)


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


def binned_psf_kernel(kernel: Mapping[str, float], binning: int) -> dict[str, float]:
    """A native PSF kernel restated in pixels binned by ``binning``.

    The radii (``sigma_v``, ``sigma_u``, ``r0``) shrink by the factor; the wing
    energy fraction ``w`` and the wing index ``n`` are dimensionless.  The
    binned pixel's own b-by-b box is the render grid's pixel integration, so
    it needs no term here.

    Parameters:
        kernel: The native kernel, radii in native pixels.
        binning: The binning factor.

    Returns:
        A new kernel mapping in binned pixels.
    """
    scaled = dict(kernel)
    for radius in ('sigma_v', 'sigma_u', 'r0'):
        if radius in scaled:
            scaled[radius] = float(scaled[radius]) / binning
    return scaled
