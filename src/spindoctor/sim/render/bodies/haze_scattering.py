"""The reflectance of a haze layer of finite optical depth, in I/F.

The haze of :mod:`spindoctor.sim.render.bodies.atmosphere` reflects sunlight as a
plane-parallel layer over a black surface: the light scattered once, exact, with the
layer's own phase function, plus the light scattered more than once, from a numerical
solution of the radiative transfer equation for the same layer:

    ``I/F = (w / 4) * P * mu0 / (mu0 + mu) * (1 - exp(-tau (1 / mu + 1 / mu0))) + M``

where ``w`` is the single-scattering albedo, ``P`` the phase function at the scene's
phase angle, ``mu0`` and ``mu`` the cosines of the incidence and emission angles,
``tau`` the layer's vertical optical depth, and ``M`` the multiply scattered light.
``I/F`` is 1 for a white Lambert surface lit and seen face-on.

**The multiple scattering.**  ``M`` comes from the doubling-and-adding method (Hansen
and Travis 1974, Space Sci. Rev. 16, 527): a layer thin enough to scatter only once is
added to itself until it is as deep as the column, the reflection and transmission of
each Fourier term of the azimuth worked out on a Gauss quadrature of 24 directions in
each hemisphere.  A haze like Titan's puts most of its light within a few degrees of
the forward direction, which no practical set of directions can follow, so the phase
function is first truncated by the delta-M method (Wiscombe 1977, J. Atmos. Sci. 34,
1408): its first 48 Legendre moments are kept, the rest of the forward peak is treated
as unscattered light, and the albedo and depth are scaled to match.  The truncated
layer's single scattering is then subtracted, leaving only the light scattered two or
more times, and the exact single scattering with the full phase function takes its
place, in the manner of the single-scattering correction of Nakajima and Tanaka (1988, J.
Quant. Spectrosc. Radiat. Transfer 40, 51), except that the exact term uses the unscaled
albedo and depth rather than their scaled attenuation.  The phase function enters every
order of scattering, so multiply scattered light keeps traveling forward the way a
strongly forward-scattering haze sends it, and a grazing,
high-phase view (the limb and the ring of light) gets the forward light it should.
The method was chosen over a closed-form approximation because those treat the
multiply scattered light as isotropic or as a two-stream flux, and neither carries the
forward peak into the second and later orders.

:func:`multiple_scattering` builds ``M`` once for a haze and a phase angle, as a table
over the vertical depth and the two cosines (a scene has one phase angle, which fixes
the azimuth between each pair of cosines), and a pixel reads it by interpolation.

Three extensions fit the layer to a haze over a solid body:

- **Grazing paths.**  On a sphere the column toward a horizon is finite, so each
  cosine enters the formula as the effective cosine ``sqrt(mu**2 (1 - c) + c)`` with
  ``c = 2 H / (pi R)``, ``H`` the scale height and ``R`` the radius.  It is ``mu``
  overhead and ``sqrt(c)`` at the horizon, where ``1 / sqrt(c)`` is the Chapman
  grazing-incidence enhancement ``sqrt(pi R / (2 H))`` of an exponential atmosphere
  (Chapman 1931, Proc. Phys. Soc. 43, 483).
- **A column given along the line of sight.**  The renderer knows each column's depth
  along the line of sight, ``tau_los``; the layer's vertical depth is ``tau_los`` times
  the effective emission cosine.
- **A tangent column.**  A line of sight past the limb crosses the near half of the
  tangent column, in front of the tangent point, and then the far half behind it.
  Each half scatters light once as a column of half the tangent depth does, lit at
  its own incidence, and the far half's light reaches the observer through the near
  half's transmission ``exp(-tau / 2)`` (:func:`tangent_reflectance`).  A line of
  sight just inside the limb crosses the same near half and then meets the surface,
  so the solid limb shows only by the difference between the lit surface and the far
  half, both dimmed by that transmission.  The multiply scattered light belongs to
  the whole column.

What the model leaves out: the surface beneath the haze is lit only by the sunlight
that crosses the column unscattered and is seen only through the same direct beam
(no diffuse transmission, and no light bouncing between the surface and the haze);
the layer is plane-parallel, with the curvature of the sphere entering only through
the effective cosines; the albedo and phase function are the same at every depth; and
the column is evaluated at the point where the line of sight meets it, not integrated
along a curved path.

**How accurate it is.**  Against a Monte Carlo simulation of the same plane-parallel
layer, with Titan's haze at 455, 650, and 900 nm (the haze table's albedo and two-term
phase function), the multiply scattered light ``M`` agrees within 4% at every geometry
checked: the sun overhead, at an incidence cosine of 0.5, and at 0.15 with emission
cosines down to 0.12 (the grazing geometry of the limb), at azimuths from forward to
backward scattering, in semi-infinite layers and in layers of vertical optical depth
0.1, 0.5, and 2.  It runs within 1% of the simulation in most of them and up to 4%
low in the forward, grazing views, where the delta-M truncation leaves out the most;
there the light scattered once is the larger part, so the whole reflectance is within
2%.  For isotropic scattering ``M`` matches Chandrasekhar's H-function solution within
0.4%.  ``util/titan_haze/check_multiple_scattering.py`` runs the Monte Carlo check.

**Titan's phase function.**  Titan's haze
(:mod:`spindoctor.sim.render.bodies.titan_haze`) uses a two-term Henyey-Greenstein phase
function, ``(1 - f) HG(g) + f HG(g2)``, fitted at each DISR wavelength from 430 to 1078
nm to the haze phase function the Huygens probe measured between 80 and 200 km (Tomasko
et al. 2008, Planet. Space Sci. 56, 669).  ``util/titan_haze/build_table.py`` normalizes
each tabulated function to average 1 over the sphere and fits it by least squares in its
logarithm, each scattering angle weighted by the span of angle it stands for.  From 491
to 1078 nm the fits follow the tabulation within 20% from 20 to 180 deg of scattering
angle (phase angles 0 to 160 deg); at 430 nm they fall up to 44% below it.  Nearer the
forward direction two terms cannot follow the aggregates' narrow peak: the fits run 1.2
to 1.8 times high at 10 deg and 1.1 to 1.3 times high at 15 deg, and they fall 1.4 to
4.2 times low at 0 deg, under 2 times at 822, 935, and 1078 nm.
"""

import functools
import math
from dataclasses import dataclass
from typing import cast

import numpy as np

from spindoctor.support.types import NDArrayFloatType, NDArrayIntType

__all__ = [
    'MAX_EXP_ARG',
    'HazeColumnOptics',
    'MultipleScattering',
    'effective_cosine',
    'grazing_constant',
    'haze_reflectance',
    'multiple_scattering',
    'tangent_reflectance',
    'twilight_weight',
]

# Largest exponent the column arithmetic evaluates: a numerical guard that keeps a
# very short falloff length (a structured haze at the far side of the disc) from
# overflowing to infinity.  ``exp(-tau)`` is far below any rendered value long before
# this depth.  The cap also bounds the depth that the scattering table reads, so a
# deeper column reflects as a column of this depth does.
MAX_EXP_ARG = 700.0

# The quadrature streams per hemisphere of the doubling-adding solution.  The phase
# function keeps its first 2 * _STREAMS Legendre moments after delta-M truncation.
_STREAMS = 24

# The emergent and incident cosines the multiple-scattering table holds, denser toward
# the horizon, where the light changes fastest with the cosine.
_TABLE_COSINES = 0.005 + 0.995 * np.linspace(0.0, 1.0, 41) ** 1.5

# The optical depth of the thin layer the doubling starts from, and the doublings it
# takes to reach a layer that reflects as a semi-infinite one does.  The deepest scaled
# depth, 1024 * sqrt(2), reflects within 0.3% of a deeper layer even at a single-scattering
# albedo of 1 (at 64 a conservative layer is still 3% short); the albedo schema's upper
# limit of 1 therefore converges.
_START_DEPTH = 2.0**-17
_DOUBLINGS = 27

# The thinnest layer the table holds; thinner columns scale as the square of the depth,
# as light scattered twice does.
_TABLE_MIN_DEPTH = 2.0**-12

# The floor under the tabulated multiple scattering before its logarithm is taken.
_TABLE_FLOOR = 1e-300


@dataclass(frozen=True)
class MultipleScattering:
    """The light a plane-parallel haze layer scatters more than once, for one scene.

    A table over the layer's vertical optical depth and the emergent and incident
    cosines, at the scene's one phase angle, built by :func:`multiple_scattering`.

    Parameters:
        log_depths: The natural logarithms of the tabulated vertical optical depths,
            increasing.
        cosines: The tabulated cosines, increasing, the same for emergence and
            incidence.
        log_table: The logarithm of the multiply scattered I/F, indexed
            ``[depth, emergent cosine, incident cosine]``.
        peak: The largest tabulated I/F, a bound on what the table returns.
    """

    log_depths: NDArrayFloatType
    cosines: NDArrayFloatType
    log_table: NDArrayFloatType
    peak: float

    def __call__(
        self, tau_vertical: NDArrayFloatType, mu: NDArrayFloatType, mu0: NDArrayFloatType
    ) -> NDArrayFloatType:
        """The multiply scattered I/F of columns, by trilinear interpolation.

        The interpolation runs in the logarithms of the depth and of the I/F.  A column
        thinner than the table scales as the square of its depth; one deeper than the
        table takes the deepest row, which is a semi-infinite layer's.

        Parameters:
            tau_vertical: The vertical optical depth of each column, at least 0.
            mu: The emergent cosine, in (0, 1].
            mu0: The incident cosine, in (0, 1].

        Returns:
            The I/F of the light scattered two or more times, with the broadcast shape
            of the inputs.
        """
        tau, mu_b, mu0_b = np.broadcast_arrays(
            np.asarray(tau_vertical, dtype=np.float64),
            np.asarray(mu, dtype=np.float64),
            np.asarray(mu0, dtype=np.float64),
        )
        log_tau = np.log(np.maximum(tau, _TABLE_FLOOR))
        below = np.minimum(log_tau - self.log_depths[0], 0.0)
        d0, fd = _bracket(self.log_depths, log_tau)
        e0, fe = _bracket(self.cosines, mu_b)
        i0, fi = _bracket(self.cosines, mu0_b)
        table = self.log_table
        value = np.zeros(tau.shape)
        for dd, wd in ((0, 1.0 - fd), (1, fd)):
            for de, we in ((0, 1.0 - fe), (1, fe)):
                for di, wi in ((0, 1.0 - fi), (1, fi)):
                    value += wd * we * wi * table[d0 + dd, e0 + de, i0 + di]
        # A table at its floor (a haze that absorbs everything) gives exactly no light.
        empty = value < math.log(_TABLE_FLOOR) + 1.0
        result: NDArrayFloatType = np.where(empty, 0.0, np.exp(value + 2.0 * below))
        return result


def multiple_scattering(
    *, albedo: float, g: float, g2: float, g2_fraction: float, phase_angle: float
) -> MultipleScattering:
    """The multiple-scattering table of a haze at one phase angle.

    Solves a plane-parallel layer over a black surface by doubling and adding (Hansen
    and Travis 1974) with the delta-M method (Wiscombe 1977) and a single-scattering
    correction in the manner of Nakajima and Tanaka (1988), with the exact term using the
    unscaled albedo and depth: the layer's full reflection is found for
    the delta-M scaled phase function, albedo, and depth, and its single scattering is
    taken out again, leaving the light scattered two or more times.  The exact single
    scattering with the full phase function is added back by :func:`haze_reflectance`.
    The table is computed once for each set of arguments.

    Parameters:
        albedo: The single-scattering albedo, in [0, 1].
        g: The first Henyey-Greenstein term's asymmetry parameter, in (-1, 1).
        g2: The second term's asymmetry parameter, in (-1, 1).
        g2_fraction: The share of the scattered light in the second term, in [0, 1].
        phase_angle: The scene's phase angle in radians.

    Returns:
        The table.
    """
    return _multiple_scattering_cached(
        float(albedo), float(g), float(g2), float(g2_fraction), float(phase_angle)
    )


@functools.lru_cache(maxsize=64)
def _multiple_scattering_cached(
    albedo: float, g: float, g2: float, g2_fraction: float, phase_angle: float
) -> MultipleScattering:
    """The table of :func:`multiple_scattering`, cached by its arguments.

    Parameters:
        albedo: The single-scattering albedo.
        g: The first term's asymmetry parameter.
        g2: The second term's asymmetry parameter.
        g2_fraction: The share of the second term.
        phase_angle: The phase angle in radians.

    Returns:
        The table.
    """
    moments_count = 2 * _STREAMS
    orders = np.arange(moments_count + 1)
    moments = (1.0 - g2_fraction) * g**orders + g2_fraction * g2**orders
    # Delta-M treats the phase function beyond the kept moments as a forward peak, a
    # delta function in the forward direction that passes on as unscattered light, and
    # takes its weight from the 2N-th moment (Wiscombe 1977).  Only a forward lobe has
    # such a peak: a Henyey-Greenstein term with g <= 0 is backward-peaked, its moments
    # alternate in sign, and folding its even-order moment into a forward delta drives
    # the scaled first moment below -1 (-1.13 at g = -0.95), which no phase function
    # has.  So each term gives the truncation only its forward lobe's moment, and a
    # backward lobe keeps its first 2N moments unscaled, a plain Legendre cut.  Every
    # scaled moment then lies in [-1, 1]: with f the forward lobes' share, each lobe's
    # part of |chi_l - f| is at most its weight times (1 - g**2N) or |g|**l, which sum to
    # at most 1 - f.  The cut is coarse only for a lobe steeper than about g = -0.9: at
    # g = -0.95 the multiply scattered light is within 20% of a Monte Carlo in layers of
    # depth 1 and deeper, and the whole I/F within 3% at backscatter.
    forward_moments = (1.0 - g2_fraction) * max(g, 0.0) ** orders + g2_fraction * max(
        g2, 0.0
    ) ** orders
    truncation = float(forward_moments[moments_count])
    scaled_moments = (moments[:moments_count] - truncation) / (1.0 - truncation)
    scaled_albedo = albedo * (1.0 - truncation) / (1.0 - albedo * truncation)
    depth_scale = 1.0 - albedo * truncation

    nodes, weights = _gauss_legendre(_STREAMS)
    cosines = np.concatenate([nodes, _TABLE_COSINES])
    operator_weights = 2.0 * nodes * weights
    user = slice(_STREAMS, None)

    # The cosine of the azimuth between incidence and emergence at the scene's phase
    # angle: the scattering angle is pi less the phase angle for every pair of cosines.
    mu_e = _TABLE_COSINES[:, None]
    mu_i = _TABLE_COSINES[None, :]
    sines = np.sqrt((1.0 - mu_e * mu_e) * (1.0 - mu_i * mu_i))
    cos_azimuth = np.clip(
        (-math.cos(phase_angle) + mu_e * mu_i) / np.maximum(sines, 1e-12), -1.0, 1.0
    )
    azimuth = np.arccos(cos_azimuth)

    # Each Fourier mode's phase matrices for transmission and reflection, summed over
    # the Legendre degrees in a fixed order (reflection flips the sign of one cosine).
    phase_t = np.zeros((moments_count, cosines.size, cosines.size))
    phase_r = np.zeros(phase_t.shape)
    for m in range(moments_count):
        legendre = _normalized_legendre(m, moments_count - 1, cosines)
        for ell in range(m, moments_count):
            term = (2.0 * ell + 1.0) * scaled_moments[ell] * np.outer(legendre[ell], legendre[ell])
            phase_t[m] += term
            phase_r[m] += term if (ell + m) % 2 == 0 else -term

    # Two sequences of depths, the second sqrt(2) times the first, side by side in the
    # leading axis; each starts from a thin layer's exact single scattering.
    tau = _START_DEPTH * np.array([1.0, math.sqrt(2.0)])[:, None, None, None]
    inverse = 1.0 / cosines
    inverse_sum = inverse[:, None] + inverse[None, :]
    cosine_sum = cosines[:, None] + cosines[None, :]
    ext = np.exp(-tau[..., 0, :] * inverse)
    refl: NDArrayFloatType = (
        0.25 * scaled_albedo * phase_r * -np.expm1(-tau * inverse_sum) / cosine_sum
    )
    diff = cosines[:, None] - cosines[None, :]
    same = np.abs(diff) < 1e-9
    trans_shape = np.where(
        same,
        tau * inverse[:, None] ** 2 * ext[..., :, None],
        (ext[..., :, None] - ext[..., None, :]) / np.where(same, 1.0, diff),
    )
    trans: NDArrayFloatType = 0.25 * scaled_albedo * phase_t * trans_shape

    mode_weight = np.cos(np.arange(moments_count)[:, None, None] * azimuth)
    mode_weight[1:] *= 2.0
    multiple = np.zeros((_DOUBLINGS + 1, 2, _TABLE_COSINES.size, _TABLE_COSINES.size))
    for step in range(_DOUBLINGS + 1):
        # The doubled layer's reflection less its single scattering, as I/F (times the
        # incident cosine), each mode weighted by its azimuth term and added in order.
        single = -np.expm1(-tau * inverse_sum[user, user])
        diffuse = refl[..., user, user] - 0.25 * scaled_albedo * phase_r[:, user, user] * (
            single / cosine_sum[user, user]
        )
        for m in range(moments_count):
            multiple[step] += diffuse[:, m] * mode_weight[m]
        multiple[step] *= _TABLE_COSINES[None, None, :]
        if step == _DOUBLINGS:
            break
        refl, trans = _double(refl, trans, ext, operator_weights)
        tau = 2.0 * tau
        ext = ext * ext

    depths = _START_DEPTH * np.array(
        [[2.0**k, 2.0**k * math.sqrt(2.0)] for k in range(_DOUBLINGS + 1)]
    )
    keep = depths[:, 0] >= _TABLE_MIN_DEPTH * (1.0 - 1e-9)
    kept = np.maximum(multiple[keep].reshape(-1, *multiple.shape[2:]), 0.0)
    log_depths = np.log(depths[keep].reshape(-1) / depth_scale)
    order = np.argsort(log_depths)
    result = MultipleScattering(
        log_depths=log_depths[order],
        cosines=_TABLE_COSINES.copy(),
        log_table=np.log(kept[order] + _TABLE_FLOOR),
        peak=float(kept.max()),
    )
    # The table is shared through the cache, so its arrays may not be changed.
    for array in (result.log_depths, result.cosines, result.log_table):
        array.setflags(write=False)
    return result


def _double(
    refl: NDArrayFloatType,
    trans: NDArrayFloatType,
    ext: NDArrayFloatType,
    operator_weights: NDArrayFloatType,
) -> tuple[NDArrayFloatType, NDArrayFloatType]:
    """Add a homogeneous layer to a copy of itself (Hansen and Travis 1974, eq. 3.37).

    The matrices hold Fourier modes of the diffuse reflection and transmission functions
    in their last two axes, over the quadrature nodes, which come first, and the table's
    cosines, which take no quadrature weight; an integral over the intermediate
    directions runs over the quadrature nodes only.  The transmission between two of the
    table's cosines feeds nothing the table needs, so it is left out.

    Parameters:
        refl: The layer's diffuse reflection function, ``(..., n, n)``.
        trans: The layer's diffuse transmission function, ``(..., n, n)``.
        ext: The layer's direct transmission ``exp(-tau / mu)`` at every cosine,
            ``(..., n)``.
        operator_weights: ``2 mu w`` at the quadrature nodes.

    Returns:
        The reflection and transmission functions of the doubled layer.
    """
    count = operator_weights.size
    nodes = slice(None, count)
    table = slice(count, None)
    rows = ext[..., :, None]
    cols = ext[..., None, :]

    def _product(a: NDArrayFloatType, b: NDArrayFloatType) -> NDArrayFloatType:
        return _weighted_product(a, b, operator_weights)

    def _partial(a: NDArrayFloatType, b: NDArrayFloatType) -> NDArrayFloatType:
        # a W b without its table-by-table block.
        out = np.zeros(np.broadcast_shapes((*a.shape[:-1], 1), (*b.shape[:-2], 1, b.shape[-1])))
        out[..., nodes, :] = _product(a[..., nodes, nodes], b[..., nodes, :])
        out[..., table, nodes] = _product(a[..., table, nodes], b[..., nodes, nodes])
        return out

    q = _partial(refl, refl)
    # S = (I - Q W)^-1 Q, where W weights only the quadrature columns.
    system = np.eye(count) - q[..., nodes, nodes] * operator_weights
    s = np.zeros(q.shape)
    s[..., nodes, :] = _solve(system, q[..., nodes, :])
    s[..., table, nodes] = q[..., table, nodes] + _product(
        q[..., table, nodes], s[..., nodes, nodes]
    )
    down = trans + s * cols + _partial(s, trans)
    up = refl * cols + _product(refl[..., :, nodes], down[..., nodes, :])
    refl_2 = refl + rows * up + _product(trans[..., :, nodes], up[..., nodes, :])
    trans_2 = rows * down + trans * cols + _partial(trans, down)
    return refl_2, trans_2


def _weighted_product(
    a: NDArrayFloatType, b: NDArrayFloatType, weights: NDArrayFloatType
) -> NDArrayFloatType:
    """``sum_j a[..., :, j] * weights[j] * b[..., j, :]``, added in a fixed order.

    Plain multiplies and adds in the order of ``j``, so the result rounds the same on
    every CPU, where a BLAS product takes whatever order the CPU's kernel uses.

    Parameters:
        a: The left operand, ``(..., rows, k)``.
        b: The right operand, ``(..., k, cols)``.
        weights: The ``k`` weights.

    Returns:
        The weighted product, ``(..., rows, cols)``.
    """
    result: NDArrayFloatType = (a[..., :, 0, None] * weights[0]) * b[..., 0, None, :]
    for j in range(1, weights.size):
        result += (a[..., :, j, None] * weights[j]) * b[..., j, None, :]
    return result


def _solve(system: NDArrayFloatType, rhs: NDArrayFloatType) -> NDArrayFloatType:
    """Solve ``system x = rhs`` by Gauss-Jordan elimination in a fixed order.

    No pivoting: the doubling's systems are the identity less a reflection operator
    whose spectral radius is below 1.  Plain multiplies and adds keep the rounding the
    same on every CPU, where LAPACK's would not be.

    Parameters:
        system: The matrices, ``(..., k, k)``.
        rhs: The right-hand sides, ``(..., k, cols)``.

    Returns:
        ``x``, ``(..., k, cols)``.
    """
    a = np.array(np.broadcast_to(system, rhs.shape[:-2] + system.shape[-2:]), dtype=np.float64)
    x = np.array(rhs, dtype=np.float64)
    for k in range(a.shape[-1]):
        pivot = a[..., k, k, None].copy()
        a[..., k, :] /= pivot
        x[..., k, :] /= pivot
        factor = a[..., :, k].copy()
        factor[..., k] = 0.0
        a -= factor[..., :, None] * a[..., k, None, :]
        x -= factor[..., :, None] * x[..., k, None, :]
    return x


def _gauss_legendre(count: int) -> tuple[NDArrayFloatType, NDArrayFloatType]:
    """Gauss-Legendre nodes and weights on [0, 1], by Newton's method on the recurrence.

    Plain arithmetic, where NumPy's routine solves an eigenvalue problem whose rounding
    depends on the CPU.

    Parameters:
        count: The number of nodes.

    Returns:
        ``(nodes, weights)``, the nodes increasing and the weights summing to 1.
    """
    x = np.cos(math.pi * (np.arange(count, 0, -1) - 0.25) / (count + 0.5))
    derivative = np.ones(count)
    for _ in range(100):
        p_prev = np.ones(count)
        p = x.copy()
        for n in range(2, count + 1):
            p_prev, p = p, ((2.0 * n - 1.0) * x * p - (n - 1.0) * p_prev) / n
        derivative = count * (x * p - p_prev) / (x * x - 1.0)
        step = p / derivative
        x = x - step
        if np.max(np.abs(step)) < 1e-15:
            break
    weights = 2.0 / ((1.0 - x * x) * derivative * derivative)
    return 0.5 * (x + 1.0), 0.5 * weights


def _normalized_legendre(m: int, degree: int, x: NDArrayFloatType) -> NDArrayFloatType:
    """The associated Legendre functions of order ``m``, normalized for the addition theorem.

    ``sqrt((l - m)! / (l + m)!) P_l^m(x)`` without the Condon-Shortley phase, so that
    ``P_l(cos theta) = sum_m (2 - delta_m0) L_l^m(mu) L_l^m(mu') cos(m phi)``.

    Parameters:
        m: The order.
        degree: The largest degree ``l``.
        x: The arguments, in [-1, 1].

    Returns:
        An array ``(degree + 1, x.size)``, zero in the rows below ``m``.
    """
    values = np.zeros((degree + 1, x.size))
    if m > degree:
        return values
    lead = 1.0
    for k in range(1, m + 1):
        lead *= math.sqrt((2.0 * k - 1.0) / (2.0 * k))
    values[m] = lead * (1.0 - x * x) ** (0.5 * m)
    if m + 1 <= degree:
        values[m + 1] = x * math.sqrt(2.0 * m + 1.0) * values[m]
    for ell in range(m + 2, degree + 1):
        values[ell] = (
            (2.0 * ell - 1.0) * x * values[ell - 1]
            - math.sqrt((ell - 1.0) ** 2 - m * m) * values[ell - 2]
        ) / math.sqrt(ell * ell - m * m)
    return values


def _bracket(
    grid: NDArrayFloatType, x: NDArrayFloatType
) -> tuple[NDArrayIntType, NDArrayFloatType]:
    """The lower grid index and the fraction toward the next, clamped to the grid.

    Parameters:
        grid: Increasing grid values.
        x: The values to place.

    Returns:
        ``(index, fraction)``; the index is at most ``grid.size - 2`` and the fraction in
        [0, 1].
    """
    index = np.clip(np.searchsorted(grid, x, side='right') - 1, 0, grid.size - 2)
    fraction = np.clip((x - grid[index]) / (grid[index + 1] - grid[index]), 0.0, 1.0)
    return index, fraction


def grazing_constant(
    scale_height_px: float | NDArrayFloatType, radius_px: float
) -> float | NDArrayFloatType:
    """The constant ``c = 2 H / (pi R)`` of the effective cosine.

    Parameters:
        scale_height_px: The haze scale height ``H``, a scalar or one per pixel.
        radius_px: The body radius ``R``, in the same pixels.

    Returns:
        ``c``, with the shape of ``scale_height_px``; ``1 / sqrt(c)`` is the slant
        column toward the horizon in units of the vertical one.
    """
    return 2.0 * np.asarray(scale_height_px, dtype=np.float64) / (np.pi * max(radius_px, 1e-6))


def effective_cosine(mu: NDArrayFloatType, c: float | NDArrayFloatType) -> NDArrayFloatType:
    """The cosine of a path's zenith angle, corrected for the curvature of the column.

    ``sqrt(mu**2 (1 - c) + c)``: ``mu`` overhead, ``sqrt(c)`` at the horizon, so
    ``1 / effective_cosine`` is the slant column in units of the vertical one, finite
    on a grazing path.

    Parameters:
        mu: The cosine of the zenith angle; values below 0 count as 0 (a path at or
            below the horizon).
        c: The grazing constant of :func:`grazing_constant`.

    Returns:
        The effective cosine, in ``[sqrt(c), 1]``.
    """
    mu_clipped = np.clip(mu, 0.0, 1.0)
    return np.sqrt(mu_clipped * mu_clipped * (1.0 - c) + c)


def haze_reflectance(
    tau_los: NDArrayFloatType,
    mu: NDArrayFloatType,
    mu0: NDArrayFloatType,
    *,
    albedo: float,
    phase_function: float,
    multiple: MultipleScattering,
) -> NDArrayFloatType:
    """The radiance factor of a haze column, single and multiple scattering together.

    Parameters:
        tau_los: The optical depth of the column along the line of sight.
        mu: The effective emission cosine (:func:`effective_cosine`), above 0.
        mu0: The effective incidence cosine, above 0.
        albedo: The single-scattering albedo ``w``.
        phase_function: The phase function ``P`` at the scene's phase angle.
        multiple: The haze's multiple-scattering table at the scene's phase angle
            (:func:`multiple_scattering`).

    Returns:
        The column's I/F, before the twilight weight.
    """
    reflectance: NDArrayFloatType = _single_scattering(
        tau_los, mu, mu0, albedo=albedo, phase_function=phase_function
    ) + multiple(tau_los * mu, mu, mu0)
    return reflectance


def tangent_reflectance(
    tau_tangent: NDArrayFloatType,
    mu: NDArrayFloatType,
    mu0: NDArrayFloatType,
    mu0_far: NDArrayFloatType,
    *,
    albedo: float,
    phase_function: float,
    multiple: MultipleScattering,
    weight: NDArrayFloatType,
    weight_far: NDArrayFloatType,
) -> NDArrayFloatType:
    """The radiance factor of a tangent column, seen along a line of sight past the limb.

    The line of sight crosses the near half of the column, in front of the tangent
    point, and then the far half behind it.  Each half scatters light once as a column
    of half the tangent depth does (:func:`haze_reflectance`), lit at its own
    incidence, and the far half's light reaches the observer through the near half's
    transmission ``exp(-tau / 2)``.  A line of sight just inside the limb crosses the
    same near half and meets the surface, so across the limb only what lies behind the
    near half changes.  The multiply scattered light belongs to the whole column and
    takes its whole depth, lit as the near half is.  A thin, fully lit column reflects
    ``albedo * P * tau / 4``, as :func:`haze_reflectance` does.

    Parameters:
        tau_tangent: The optical depth of the whole tangent column.
        mu: The effective emission cosine (:func:`effective_cosine`), above 0.
        mu0: The effective incidence cosine of the near half, above 0.
        mu0_far: The effective incidence cosine of the far half, above 0.
        albedo: The single-scattering albedo ``w``.
        phase_function: The phase function ``P`` at the scene's phase angle.
        multiple: The haze's multiple-scattering table at the scene's phase angle
            (:func:`multiple_scattering`).
        weight: The twilight weight (:func:`twilight_weight`) of the near half.
        weight_far: The twilight weight of the far half.

    Returns:
        The column's I/F, the twilight weights included.
    """
    half = 0.5 * tau_tangent
    single_near = _single_scattering(half, mu, mu0, albedo=albedo, phase_function=phase_function)
    single_far = _single_scattering(half, mu, mu0_far, albedo=albedo, phase_function=phase_function)
    reflectance: NDArrayFloatType = (single_near + multiple(tau_tangent * mu, mu, mu0)) * weight
    reflectance += single_far * weight_far * np.exp(-half)
    return reflectance


def _single_scattering(
    tau_los: NDArrayFloatType,
    mu: NDArrayFloatType,
    mu0: NDArrayFloatType,
    *,
    albedo: float,
    phase_function: float,
) -> NDArrayFloatType:
    """The singly scattered I/F of a plane-parallel column, exact.

    Parameters:
        tau_los: The optical depth of the column along the line of sight.
        mu: The effective emission cosine, above 0.
        mu0: The effective incidence cosine, above 0.
        albedo: The single-scattering albedo ``w``.
        phase_function: The phase function ``P`` at the scene's phase angle.

    Returns:
        ``(w / 4) * P * mu0 / (mu0 + mu) * (1 - exp(-tau_los * (1 + mu / mu0)))``.
    """
    single: NDArrayFloatType = (
        0.25 * albedo * phase_function * mu0 / (mu0 + mu) * -np.expm1(-tau_los * (1.0 + mu / mu0))
    )
    return single


def twilight_weight(mu0: NDArrayFloatType, delta_wrap: float) -> NDArrayFloatType:
    """The fraction of the haze column still in sunlight past the terminator.

    1 wherever the sun is above the horizon, falling as ``exp(-(e / delta)**2)`` with
    the solar depression ``e`` below it, so the haze stays lit for about
    ``delta_wrap`` radians of arc past the terminator and the weight is smooth there.

    Parameters:
        mu0: The cosine of the incidence angle (negative past the terminator).
        delta_wrap: The depression angle over which the haze fades, radians.

    Returns:
        The weight, in (0, 1].
    """
    depression = np.arcsin(np.clip(-mu0, 0.0, 1.0))
    weight: NDArrayFloatType = np.exp(-((depression / delta_wrap) ** 2))
    return weight


@dataclass(frozen=True)
class HazeColumnOptics:
    """How one body's haze scatters along a column: albedo, phase, and curvature.

    Parameters:
        albedo: The single-scattering albedo.
        phase_function: The phase factor at the scene's phase angle.
        multiple: The multiple-scattering table at the scene's phase angle.
        r_mean: The mean apparent body radius in grid pixels, for the column's
            curvature.
        delta_wrap: The terminator-wrap width in radians, over which the haze fades
            past the terminator.
    """

    albedo: float
    phase_function: float
    multiple: MultipleScattering
    r_mean: float
    delta_wrap: float

    def surface_column(
        self,
        tau_los: NDArrayFloatType,
        cosines: tuple[NDArrayFloatType, NDArrayFloatType],
        surface: tuple[NDArrayFloatType, NDArrayFloatType],
        height: float | NDArrayFloatType,
    ) -> tuple[NDArrayFloatType, NDArrayFloatType]:
        """The I/F of a haze column down to the surface, and its direct transmission.

        Each cosine enters through the effective cosine given by the column's
        curvature.  The transmission is that of the sunlight's path in to the surface
        and of the path back out to the observer.

        Parameters:
            tau_los: The column's optical depth along the line of sight.
            cosines: The emission and incidence cosines at the level that the haze
                reflects from.
            surface: The emission and incidence cosines at the solid surface beneath.
            height: The haze's falloff length, a scalar or one per pixel.

        Returns:
            The haze's I/F and the column's direct transmission, one per pixel.
        """
        c = grazing_constant(height, self.r_mean)
        tau = np.minimum(tau_los, MAX_EXP_ARG)
        haze = haze_reflectance(
            tau,
            effective_cosine(cosines[0], c),
            effective_cosine(cosines[1], c),
            albedo=self.albedo,
            phase_function=self.phase_function,
            multiple=self.multiple,
        ) * twilight_weight(cosines[1], self.delta_wrap)
        mu_surface = effective_cosine(surface[0], c)
        mu0_surface = effective_cosine(surface[1], c)
        direct = np.exp(-np.minimum(tau * (1.0 + mu_surface / mu0_surface), MAX_EXP_ARG))
        return haze, cast(NDArrayFloatType, direct)

    def tangent_column(
        self,
        tau_los: NDArrayFloatType,
        cosines: tuple[NDArrayFloatType, NDArrayFloatType],
        far_incidence: NDArrayFloatType,
        height: float | NDArrayFloatType,
    ) -> tuple[NDArrayFloatType, NDArrayFloatType]:
        """The I/F of a whole tangent column seen past the limb, and its transmission.

        The near half takes ``cosines`` and the far half is lit at ``far_incidence``
        (:func:`tangent_reflectance`); each cosine enters through the effective cosine
        given by the column's curvature.  The transmission is ``exp(-tau)`` of the whole
        column along the line of sight.

        Parameters:
            tau_los: The column's optical depth along the line of sight.
            cosines: The emission and incidence cosines at the level that the haze
                reflects from.
            far_incidence: The incidence cosine of the column's far half.
            height: The haze's falloff length, a scalar or one per pixel.

        Returns:
            The haze's I/F and the column's transmission, one per pixel.
        """
        c = grazing_constant(height, self.r_mean)
        tau = np.minimum(tau_los, MAX_EXP_ARG)
        haze = tangent_reflectance(
            tau,
            effective_cosine(cosines[0], c),
            effective_cosine(cosines[1], c),
            effective_cosine(far_incidence, c),
            albedo=self.albedo,
            phase_function=self.phase_function,
            multiple=self.multiple,
            weight=twilight_weight(cosines[1], self.delta_wrap),
            weight_far=twilight_weight(far_incidence, self.delta_wrap),
        )
        return haze, cast(NDArrayFloatType, np.exp(-tau))
