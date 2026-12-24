"""Truth-side clutter of the ring system: azimuthal structure, propellers, and moonlets.

None of this is catalog knowledge, so the navigator never predicts it.  The azimuthal
factor scales the emitted brightness without touching optical depth; a propeller
multiplies the composed optical depth around its moonlet; and a moonlet is an opaque
disc at the ring's depth, drawn with its coverage on the render grid.
"""

import math
from typing import cast

import numpy as np

from spindoctor.sim.render.rings.profiles import FOOTPRINT_HALF_WIDTH_PX
from spindoctor.sim.render.stages import RenderGrid
from spindoctor.sim.scene.declare import declared_value
from spindoctor.sim.scene.truth_ring import (
    DEFAULT_MOONLET_RADIUS_PX,
    RingAzimuthal,
    RingMoonlet,
    RingMoonletPropeller,
)
from spindoctor.sim.shared.ring import compute_antialiasing_shade, ring_length_px
from spindoctor.sim.shared.ring_projection import RingProjection, ring_sky_from_plane
from spindoctor.support.constants import PIXEL_CENTER_TO_CORNER_PX
from spindoctor.support.stable_math import stable_hypot
from spindoctor.support.types import NDArrayFloatType

__all__ = [
    'azimuthal_intensity_factor',
    'moonlet_disc_coverage',
    'propeller_radial_reach',
    'propeller_tau_factor',
]

# exp(-0.5 * x**2) underflows to exactly 0.0 in float64 once x passes about
# 38.7 (0.5 * x**2 > ~745.2), so a propeller's Gaussian lobes are bitwise
# zero beyond this many sigmas; the radial bound uses it to stay exact.
_GAUSSIAN_UNDERFLOW_SIGMAS: float = 40.0


def propeller_radial_reach(
    moonlet: RingMoonlet,
    propeller: RingMoonletPropeller,
    *,
    grid: RenderGrid,
    km_per_pixel: float,
) -> tuple[float, float]:
    """Return a propeller's center radius and how far its lobes reach from it.

    Beyond the reach both Gaussian lobes are exactly 0.0, so the propeller's tau factor
    is exactly 1.0 there.

    Parameters:
        moonlet: The moonlet (placement).
        propeller: The moonlet's propeller.
        grid: The render grid, which converts ring-plane pixels to render pixels.
        km_per_pixel: The ring system's scale, in km per ring-plane pixel.

    Returns:
        ``(center, reach)`` in render-grid ring-plane units.
    """
    center = grid.to_render(ring_length_px(moonlet.a_km, km_per_pixel=km_per_pixel))
    width = grid.to_render(ring_length_px(propeller.width_km, km_per_pixel=km_per_pixel))
    return center, width * (1.0 + _GAUSSIAN_UNDERFLOW_SIGMAS)


def _wrap_dlam(lam: NDArrayFloatType, center_rad: float) -> NDArrayFloatType:
    """Longitude differences wrapped into [-pi, pi)."""
    return cast(NDArrayFloatType, np.mod(lam - center_rad + math.pi, 2.0 * math.pi) - math.pi)


def azimuthal_intensity_factor(
    azimuthal: RingAzimuthal,
    *,
    r: NDArrayFloatType,
    lam: NDArrayFloatType,
    grid: RenderGrid,
    km_per_pixel: float,
    spokes_seed: int,
) -> NDArrayFloatType:
    """The truth-side azimuthal brightness factor (intensity only, never tau).

    - ``modulation``: ``1 + amplitude * cos(m * (lam - brightness_peak_longitude_deg))`` --
      the self-gravity-wake quadrant asymmetry.
    - ``spokes``: ``count`` seeded wedges, azimuthally sharp (quartic wedge
      profile) and radially broad (sin^2 envelope over
      ``r_inner_km..r_outer_km``),
      each with a drawn contrast in ``[0.5, 1] * contrast`` (negative for
      the dark low-phase appearance) and a drawn width in ``[0.5, 1.5] *
      width_deg``.

    The combined factor clips at zero: azimuthal structure can darken to
    black but never drive the emission negative.

    Parameters:
        azimuthal: The ring system's azimuthal structure.
        r: Per-pixel ring-plane radii on the render grid.
        lam: Per-pixel ring-plane longitudes (radians).
        grid: The render grid, which converts ring-plane pixels to render pixels.
        km_per_pixel: The ring system's scale, in km per ring-plane pixel.
        spokes_seed: The spoke field's realization seed.

    Returns:
        The per-pixel intensity factor (non-negative).
    """
    factor = np.ones_like(r)
    modulation = azimuthal.modulation
    if modulation is not None:
        amplitude = float(modulation.amplitude)
        m = int(declared_value(modulation, 'm'))
        phase = math.radians(float(declared_value(modulation, 'brightness_peak_longitude_deg')))
        factor = factor * (1.0 + amplitude * np.cos(m * (lam - phase)))
    spokes = azimuthal.spokes
    if spokes is not None:
        rng = np.random.default_rng(spokes_seed)
        count = int(spokes.count)
        r_inner = grid.to_render(ring_length_px(spokes.r_inner_km, km_per_pixel=km_per_pixel))
        r_outer = grid.to_render(ring_length_px(spokes.r_outer_km, km_per_pixel=km_per_pixel))
        contrast = float(spokes.contrast)
        width_deg = float(spokes.width_deg)
        band = np.clip((r - r_inner) / max(r_outer - r_inner, 1e-12), 0.0, 1.0)
        radial_env = np.sin(math.pi * band) ** 2
        radial_env[(r < r_inner) | (r > r_outer)] = 0.0
        spoke_sum = np.zeros_like(r)
        for _ in range(count):
            lam_k = rng.uniform(0.0, 2.0 * math.pi)
            half_width = math.radians(width_deg * rng.uniform(0.5, 1.5)) / 2.0
            c_k = contrast * rng.uniform(0.5, 1.0)
            dlam = _wrap_dlam(lam, lam_k)
            wedge = np.clip(1.0 - (dlam / half_width) ** 4, 0.0, 1.0)
            spoke_sum += c_k * wedge
        factor = factor * (1.0 + spoke_sum * radial_env)
    clipped: NDArrayFloatType = np.clip(factor, 0.0, None)
    return clipped


def propeller_tau_factor(
    moonlet: RingMoonlet,
    propeller: RingMoonletPropeller,
    *,
    r: NDArrayFloatType,
    lam: NDArrayFloatType,
    grid: RenderGrid,
    km_per_pixel: float,
) -> NDArrayFloatType:
    """A propeller's multiplicative tau disturbance around its moonlet.

    Two Gaussian lobes straddle the moonlet radially by ``width_km`` and
    azimuthally by ``length_deg / 2`` in opposite senses (the leading lobe
    outward, the trailing lobe inward -- the stylized S shape of a real
    propeller), each with radial sigma ``width_km`` and azimuthal sigma
    ``length_deg / 4``.  ``contrast`` scales the disturbance: negative
    values carve the local partial gaps a physical propeller opens, positive
    values pile density up.  The factor clips at zero.

    Parameters:
        moonlet: The moonlet (placement).
        propeller: The moonlet's propeller.
        r: Per-pixel ring-plane radii on the render grid.
        lam: Per-pixel ring-plane longitudes (radians).
        grid: The render grid, which converts ring-plane pixels to render pixels.
        km_per_pixel: The ring system's scale, in km per ring-plane pixel.

    Returns:
        The per-pixel multiplicative tau factor (non-negative).
    """
    a_m = grid.to_render(ring_length_px(moonlet.a_km, km_per_pixel=km_per_pixel))
    lam_m = math.radians(float(moonlet.lam_deg))
    length = math.radians(float(propeller.length_deg))
    width = grid.to_render(ring_length_px(propeller.width_km, km_per_pixel=km_per_pixel))
    contrast = float(propeller.contrast)
    sigma_lam = length / 4.0
    disturbance = np.zeros_like(r)
    for radial_sign, azimuthal_sign in ((1.0, 1.0), (-1.0, -1.0)):
        dr = (r - (a_m + radial_sign * width)) / width
        dlam = _wrap_dlam(lam, lam_m + azimuthal_sign * length / 2.0) / sigma_lam
        disturbance += np.exp(-0.5 * (dr * dr + dlam * dlam))
    return cast(NDArrayFloatType, np.clip(1.0 + contrast * disturbance, 0.0, None))


def moonlet_disc_coverage(
    moonlet: RingMoonlet,
    shape: tuple[int, int],
    *,
    center_v: float,
    center_u: float,
    projection: RingProjection,
    grid: RenderGrid,
    km_per_pixel: float,
) -> tuple[tuple[slice, slice], NDArrayFloatType] | None:
    """A moonlet's anti-aliased disc coverage, bounded to its sky box.

    The moonlet sits in the ring plane at polar placement ``(a_km, lam_deg)``,
    projected to the sky through the shared projection; the disc is drawn in
    sky coordinates (a body, not a ring-plane band, so it does not
    foreshorten with the ring).  The coverage ramps across one render-grid
    pixel, so on a render grid finer than the detector the box downsample blurs the rim
    only once.  It is exactly 0.0 wherever the pixel center sits half a
    pixel or more outside the disc radius, so the evaluation is restricted
    to the bounding box of that reach (plus one pixel of slack for the half
    pixel between the coordinates the reach is stated in and the cells the
    box names) and the caller composites only inside it -- an exact
    restriction, not an approximation.

    Parameters:
        moonlet: The moonlet.
        shape: The render-grid shape ``(V, U)``.
        center_v: Ring-system center v on the render grid.
        center_u: Ring-system center u on the render grid.
        projection: The view on the render grid.
        grid: The render grid, which converts ring-plane pixels to render pixels.
        km_per_pixel: The ring system's scale, in km per ring-plane pixel.

    Returns:
        ``((v_slice, u_slice), coverage)`` with the box-sized per-pixel
        coverage in [0, 1], or None when the box misses the grid entirely or the
        moonlet lies at or behind a perspective camera.
    """
    size_v, size_u = shape
    a_m = grid.to_render(ring_length_px(moonlet.a_km, km_per_pixel=km_per_pixel))
    lam_m = math.radians(float(moonlet.lam_deg))
    radius = grid.to_render(
        DEFAULT_MOONLET_RADIUS_PX
        if moonlet.radius_km is None
        else ring_length_px(moonlet.radius_km, km_per_pixel=km_per_pixel)
    )
    dv, du = ring_sky_from_plane(np.asarray([a_m]), np.asarray([lam_m]), projection=projection)
    if not (math.isfinite(float(dv[0])) and math.isfinite(float(du[0]))):
        # In perspective, a moonlet at or behind the camera is out of view.
        return None
    pos_v = center_v + float(dv[0])
    pos_u = center_u + float(du[0])
    reach = radius + FOOTPRINT_HALF_WIDTH_PX
    v0 = max(math.floor(pos_v - reach) - 1, 0)
    v1 = min(math.ceil(pos_v + reach) + 1, size_v)
    u0 = max(math.floor(pos_u - reach) - 1, 0)
    u1 = min(math.ceil(pos_u + reach) + 1, size_u)
    if v0 >= v1 or u0 >= u1:
        return None
    # The box is named by array rows and columns and the moonlet's position is
    # stated in the geometry layer's pixel corner coordinates, so the half
    # pixel goes on here.
    v_centers = np.arange(v0, v1, dtype=np.float64) + PIXEL_CENTER_TO_CORNER_PX
    u_centers = np.arange(u0, u1, dtype=np.float64) + PIXEL_CENTER_TO_CORNER_PX
    box_v, box_u = np.meshgrid(v_centers, u_centers, indexing='ij')
    dist = stable_hypot(box_v - pos_v, box_u - pos_u)
    coverage = compute_antialiasing_shade(radius - dist, 2.0 * FOOTPRINT_HALF_WIDTH_PX)
    return (slice(v0, v1), slice(u0, u1)), coverage
