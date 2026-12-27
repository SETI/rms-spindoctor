"""Image-side atmosphere rendering for haze-limb (Titan-class) bodies.

A body carrying an ``atmosphere`` block gains an exponential haze layer above
its surface, evaluated by :func:`apply_atmosphere` after the disc is shaded.
The haze splits into two compositing components (:class:`AtmosphereLayers`):
the on-disc haze joins the body's opaque paint, which it dims (the disc is
opaque anyway, so the painted silhouette stays exactly the no-atmosphere
silhouette), while
the above-limb glow is a translucent :class:`HaloScreen` -- an emission map
plus a per-pixel transmission ``exp(-tau)`` -- that the radiance stage
composites over the background exactly as the ring system's transmission
screen: ``img = glow + exp(-tau) * img_behind``, with point sources
attenuated by the same factor.  The body itself then goes over its own screen by
its coverage, so a limb pixel the outline covers by a fraction ``c`` shows the disc
in that fraction and the glow, and what lies behind it, in the rest.  A star
behind the halo therefore dims by the tangent transmission instead of vanishing,
and the body's mask / depth / occlusion truth sees only the solid silhouette,
never the halo.  The haze is
a truth key the navigator never sees: its predicted-body model keeps a hard
limb at the reference radius, so the soft rendered limb is a designed
mismatch (the substrate for the Titan altitude-versus-phase problem).

**Tangent optical depth.**  A line of sight grazing the body at tangent
altitude ``h`` (pixels above the reference radius) accumulates a slant
optical depth

    ``tau(h) = tau_ref * exp(-(h - ref_altitude_px) / scale_height_px)``

so ``tau_ref`` is the tangent optical depth at ``ref_altitude_px``.  An
optional detached haze shell adds a Gaussian bump in ``tau`` centered at
``detached_px`` above the surface.  The shell exists only in this above-limb
tangent depth: the on-disc column is shell-blind (a geometrically
thin shell projected against the disc adds negligible slant contrast), so
the shell renders solely as a second band in the tangent glow.

**Scattering.**  The haze reflects sunlight as a layer of finite optical depth,
single and multiple scattering together, by the reflectance of
:mod:`spindoctor.sim.render.bodies.haze_scattering` (the exact single scattering
plus a doubling-and-adding solution for the light scattered more than once, which
keeps the phase function's forward peak in every order).  It takes the
block's single-scattering ``albedo``
(:data:`~spindoctor.sim.scene.truth_atmosphere.DEFAULT_HAZE_ALBEDO` when the scene leaves
it out) and a Henyey-Greenstein phase factor ``P`` (forward-scattering when
``g`` > 0, which brightens the limb at high phase and, in the limit, produces the
ring of light past phase 150 deg), with an optional second term (``g2`` with the
share ``g2_fraction``) for a two-term phase function such as the fit to Titan's
haze described in that module.  The image is in I/F, where a white Lambert disc
lit face-on is 1, so a thin column of optical depth ``tau`` along the line of
sight reflects ``albedo * P * tau / 4``, the single-scattering result, and a thick
one reflects what a semi-infinite haze would.  Past the terminator the haze fades
over the horizon-dip angle ``sqrt(2 * H / R)`` of solar depression -- the
depression at which a column one scale height up loses direct sunlight -- floored
at 0.05 rad so a razor-thin atmosphere still wraps resolvably (so the terminator
brightens past 90 deg incidence instead of cutting off).

The column a line of sight crosses depends on where it goes.  Above the limb it
is the tangent optical depth, so the limb becomes a soft exponential ramp whose
apparent radius grows with the haze brightness (hence with phase).  The tangent
column is taken as two halves, the near one in front of the tangent point and the
far one behind it: each scatters light once as a column of half the tangent depth
does, the far half's light reaching the observer through the near half's
transmission ``exp(-tau / 2)``, and the multiply scattered light belongs to the
whole column.  The far half shows only where the column is thin enough, and its
light then comes mostly from just behind the tangent point, where the path runs
deepest, so it is lit as the limb point at the pixel's azimuth is.  On the disc it
is the slant column from the top of the haze down to the surface, the vertical
depth

    ``tau_vert = tau_ref * exp(ref_altitude_px / H) / sqrt(2 * pi * R / H)``

(the surface tangent depth divided by the grazing enhancement, ``R`` the mean
radius and ``H`` the scale height in pixels) over the effective emission cosine,
which is half the surface tangent depth at the limb: the near half of the column
a line of sight just above the limb crosses.  The surface beneath is seen through
the haze: its brightness is multiplied by the direct transmission
``exp(-tau_vert * (1 / mu + 1 / mu0))`` of the sunlight coming in and the light
going out, with ``mu`` and ``mu0`` the effective emission and incidence cosines.
So a thin haze adds light over the disc that grows toward the limb, and a haze
several optical depths thick hides the surface altogether.

Across the solid limb the near half of the column is the same on both sides, and
only what lies behind it changes: the far half of the column just outside, the
lit surface just inside, each dimmed by the near half's transmission
``exp(-tau_s / 2)`` with ``tau_s`` the surface tangent depth.  The brightness
steps there by that transmission times the difference between the two, plus the
far half's share of the multiply scattered light, which a thick column saturates.
So a haze thick along the grazing path, one whose ``exp(-tau_s / 2)`` times the
brighter of the two is small against the haze's own light, hides the solid limb;
the disc and its edge are then haze.  Through a thinner haze the limb shows, brighter inside
where the lit surface outshines the far half, as a line of sight through a real
haze sees it.  Both sides describe one atmosphere at any reference altitude.

The haze reflects from the level where the tangent optical depth is 1 (the
surface, when the column is thinner): the emission and incidence cosines of its
reflectance are those of the body scaled out to that level, and a line of sight
that misses the scaled body grazes it.  A thick haze therefore looks like a
sphere that much larger, its brightness varying across the solid limb as
smoothly as anywhere else, and a thin one reflects from the surface.  Each
column is evaluated at one point rather than integrated along its curved path,
so at high phase the near side of a thick tangent path, which real sunlight
reaches only through the atmosphere behind the limb, is lit as fully as the
tangent point.

**Symmetry-breaking structure.**  The column described above is exactly
mirror-symmetric about the sunward axis, which would make it useless for
grading a navigator that measures pointing from that symmetry.  The optional
structure keys of :mod:`spindoctor.sim.render.bodies.haze` break it --
tilting the haze's own illumination axis, scaling the falloff length by
hemisphere or by azimuth, scaling one hemisphere's brightness, ramping the
disc interior, and painting clouds.  They are strictly opt-in: a block naming
none of them leaves :attr:`AtmosphereSpec.structure` at None and every
quantity below stays the scalar it always was.

A body without an ``atmosphere`` block never calls into this module and
renders hard-limbed, byte-for-byte as before.
"""

import math
from dataclasses import KW_ONLY, dataclass

import numpy as np

from spindoctor.sim.render.bodies.haze import (
    HazeStructure,
    haze_structure_from_block,
)
from spindoctor.sim.render.bodies.haze_columns import (
    SHELL_AMPLITUDE,
    HazeBands,
    HazeColumns,
    haze_illumination,
)
from spindoctor.sim.render.bodies.haze_geometry import (
    HazeBox,
)
from spindoctor.sim.render.bodies.haze_scattering import (
    MultipleScattering,
    multiple_scattering,
)
from spindoctor.sim.render.stages import RenderGrid
from spindoctor.sim.scene.fields import value_or
from spindoctor.sim.scene.truth_atmosphere import DEFAULT_HAZE_ALBEDO, BodyAtmosphere
from spindoctor.sim.shared.body_view import BodyView, perspective_reach_px
from spindoctor.sim.shared.ellipsoid import (
    EllipsoidGeometry,
    outline_semi_a,
)
from spindoctor.sim.shared.lighting import henyey_greenstein_phase
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType

__all__ = [
    'AtmosphereLayers',
    'AtmosphereSpec',
    'HaloScreen',
    'apply_atmosphere',
    'atmosphere_spec_from_block',
]

# The 1 / 4 of the single-scattering source albedo * P / 4.  Sunlight of flux
# pi * F scatters into albedo * P / (4 * pi) of it per steradian per unit of
# optical depth, with P averaging 1 over the sphere, and I/F divides the
# emergent intensity by F.
_SINGLE_SCATTERING_FACTOR = 0.25

# The faintest glow, and the faintest dimming of a full-scale background, the
# halo carries before it ends.  It bounds the rendered halo to a limb band
# several scale heights deep (the bounding box the haze cost scales with)
# rather than the whole frame, and it sits far below one DN of the finest
# emulated ADC word (12 bits, 2.4e-4 of full scale), so the halo's outer edge
# doesn't show as a step however bright a forward-scattering haze makes it.
_HALO_EPS = 1e-5

# Floor on the Henyey-Greenstein denominator.  As ``|g|`` approaches 1 the
# denominator vanishes at phase 0 or pi, so the floor keeps the phase factor
# finite and the halo bounded instead of dividing by zero.
_HG_DENOMINATOR_FLOOR = 1e-12  # See #1057.


@dataclass(frozen=True)
class HaloScreen:
    """The translucent above-limb haze layer of one atmospheric body.

    A transmission screen in the ring system's sense: the radiance stage
    composites ``img = emission + transmission * img_behind`` over the
    screen's pixels, and point sources (which sit at infinity, behind every
    halo) multiply by ``transmission``.

    Parameters:
        emission: Per-pixel tangent glow of the halo, at least 0; 0 where the
            halo carries no light.
        transmission: Per-pixel ``exp(-tau)`` along the grazing line of
            sight: the fraction of background light that passes through;
            1 outside the halo.
        box_v: Grid rows outside which the screen is exactly identity
            (emission 0, transmission 1), so consumers may restrict their
            compositing to the box without changing any value.
        box_u: Grid columns of the same bounding box.
        mask: Box-sized mask of the pixels where the screen differs from
            identity, so consumers need not re-derive it from the maps.
    """

    emission: NDArrayFloatType
    transmission: NDArrayFloatType
    box_v: slice
    box_u: slice
    mask: NDArrayBoolType


@dataclass(frozen=True)
class AtmosphereLayers:
    """One atmospheric body's haze, split by compositing role.

    Parameters:
        disc: The body radiance with the on-disc haze composited, weighted by the
            outline's coverage, at least 0.  Zero wherever the outline covers
            nothing, so it covers the same pixels a no-atmosphere body would.
        halo: The translucent above-limb screen, covering every band pixel the
            outline leaves partly or wholly open and the covered pixels beside
            them.
    """

    disc: NDArrayFloatType
    halo: HaloScreen


@dataclass(frozen=True)
class AtmosphereSpec:
    """The exponential haze layer of one atmospheric body.

    All pixel quantities are in units of the render grid the haze is
    composited on (the render grid), matching
    the body's already-scaled semi-axes.

    The detached shell's tau bump peaks at a fixed multiple of ``tau_ref``,
    not of the smooth column depth at ``detached_px``, so the same smooth
    atmosphere re-expressed at a different ``ref_altitude_px`` (with
    ``tau_ref`` rescaled accordingly) carries a correspondingly rescaled
    shell.  The reference-altitude invariance of the smooth column is
    therefore a parameterization choice that deliberately excludes the
    shell: a spec with ``detached_px`` set is tied to its stated reference
    altitude.

    Parameters:
        scale_height_px: Haze e-folding scale height in pixels (> 0).
        tau_ref: Tangent optical depth at ``ref_altitude_px`` (>= 0; 0 is a clear
            atmosphere that adds no haze).
        ref_altitude_px: Altitude above the reference radius at which the
            tangent optical depth equals ``tau_ref``, in pixels.
        g: Henyey-Greenstein asymmetry parameter in (-1, 1) of the phase
            function's first term; positive is forward-scattering (bright limb
            at high phase).
        g2: Asymmetry parameter in (-1, 1) of the phase function's second term.
        g2_fraction: The share of the scattered light in the second term, in
            [0, 1]; 0 is a one-term Henyey-Greenstein phase function.
        detached_px: Altitude of an optional detached haze shell above the
            surface, in pixels; None for no shell.
        albedo: The haze's single-scattering albedo (at least 0); 0 is a purely
            absorbing haze, which still dims what lies behind the halo but adds no
            light.
        structure: The optional symmetry-breaking structure (see
            :mod:`spindoctor.sim.render.bodies.haze`); None for the
            plain mirror-symmetric column, which is what every quantity
            here reduces to.
    """

    scale_height_px: float
    tau_ref: float
    _: KW_ONLY
    ref_altitude_px: float = 0.0
    g: float = 0.0
    g2: float = 0.0
    g2_fraction: float = 0.0
    detached_px: float | None = None
    albedo: float = DEFAULT_HAZE_ALBEDO
    structure: HazeStructure | None = None


def atmosphere_spec_from_block(
    atmosphere: BodyAtmosphere | None, *, grid: RenderGrid, km_per_pixel: float
) -> AtmosphereSpec | None:
    """Build an :class:`AtmosphereSpec` from a body's ``atmosphere`` block.

    Returns None when the body carries no atmosphere, so a body without the
    block never enters the haze path.  The block's km lengths divide by the km spanned by one
    render pixel, as the body's axes do.  An optional key left out of
    the block takes its default.  A block that sets a haze model is
    resolved into the column's keys first (see
    :func:`~spindoctor.sim.render.bodies.titan_haze.resolve_model_atmosphere`).

    Parameters:
        atmosphere: One body's ``atmosphere`` block, or None.
        grid: The render grid the haze is drawn on.
        km_per_pixel: The km spanned by one render pixel at the body.

    Returns:
        The spec on the render grid, or None for a body without an atmosphere.

    Raises:
        ValueError: If the block sets a haze model, whose column keys are not
            resolved yet.
    """
    if atmosphere is None:
        return None
    if atmosphere.scale_height_km is None or atmosphere.tau_ref is None:
        raise ValueError('a named haze is resolved into its column before it is drawn')
    detached = atmosphere.detached_km
    return AtmosphereSpec(
        scale_height_px=atmosphere.scale_height_km / km_per_pixel,
        tau_ref=atmosphere.tau_ref,
        ref_altitude_px=value_or(atmosphere.ref_altitude_km, 0.0) / km_per_pixel,
        g=value_or(atmosphere.g, 0.0),
        g2=value_or(atmosphere.g2, 0.0),
        g2_fraction=value_or(atmosphere.g2_fraction, 0.0),
        detached_px=(detached / km_per_pixel if detached is not None else None),
        albedo=value_or(atmosphere.albedo, DEFAULT_HAZE_ALBEDO),
        structure=haze_structure_from_block(atmosphere, grid=grid, km_per_pixel=km_per_pixel),
    )


def _scale_height_bounds(spec: AtmosphereSpec) -> tuple[float, float]:
    """The smallest and largest falloff length the spec produces anywhere.

    A structureless haze has one length everywhere, so both bounds are it.
    A structured haze scales it by hemisphere and by azimuth, and the two
    ends serve different purposes: the above-limb band must reach as far as
    the LONGEST length carries the glow, while the on-disc band's inner edge
    must reach as deep as the SHORTEST length makes the vertical column (a
    shorter falloff means a denser atmosphere at the surface, hence a
    grazing excess detectable further in).  Both are real: a hemispheric
    ratio below one and a negative sharpness gradient each shorten the
    length over part of the disc.

    Parameters:
        spec: The haze spec.

    Returns:
        ``(min_scale_height_px, max_scale_height_px)``, both positive.
    """
    nominal = max(spec.scale_height_px, 1e-6)
    if spec.structure is None:
        return nominal, nominal
    return (
        nominal * spec.structure.min_falloff_factor,
        nominal * spec.structure.max_falloff_factor,
    )


def _outer_altitude(spec: AtmosphereSpec, *, peak_glow: float) -> float:
    """The tangent altitude beyond which the above-limb halo is negligible.

    The halo's glow is about ``source * tau`` where the column is thin, and it
    dims a background by about ``tau``, so both stay below :data:`_HALO_EPS`
    once the smooth column falls to ``_HALO_EPS / max(peak_glow, 1)``.  A
    brighter haze therefore reaches farther out, and its glow fades into the
    sky instead of ending at a bright edge.  A detached shell extends that to
    where its Gaussian bump falls to the same depth.  Evaluated at the longest
    falloff length the spec produces, so a structured haze's extended
    hemisphere is bounded rather than clipped at an artificial edge.

    Parameters:
        spec: The haze spec.
        peak_glow: The brightest glow the halo can carry: the bound of
            :func:`_source_scale` times any hemispheric brightening.

    Returns:
        The bounding tangent altitude in pixels.
    """
    _, scale_height = _scale_height_bounds(spec)
    tau_cut = _HALO_EPS / max(peak_glow, 1.0)
    reach = spec.ref_altitude_px + scale_height * math.log(max(spec.tau_ref / tau_cut, 1.0))
    if spec.detached_px is not None:
        shell_peak = spec.tau_ref * SHELL_AMPLITUDE
        half_width = math.sqrt(2.0 * math.log(max(shell_peak / tau_cut, 1.0)))
        reach = max(reach, spec.detached_px + half_width * scale_height)
    return max(reach, scale_height)


def _phase_factor(spec: AtmosphereSpec, phase_angle: float) -> float:
    """The haze's phase function at the scene's phase angle, one or two terms.

    Parameters:
        spec: The haze spec.
        phase_angle: Phase angle in radians.

    Returns:
        ``(1 - f) * HG(g) + f * HG(g2)``, ``f`` being ``g2_fraction``.
    """
    first = henyey_greenstein_phase(spec.g, phase_angle, denominator_floor=_HG_DENOMINATOR_FLOOR)
    if spec.g2_fraction == 0.0:
        return first
    second = henyey_greenstein_phase(spec.g2, phase_angle, denominator_floor=_HG_DENOMINATOR_FLOOR)
    return (1.0 - spec.g2_fraction) * first + spec.g2_fraction * second


def _multiple_table(spec: AtmosphereSpec, phase_angle: float) -> MultipleScattering:
    """The haze's multiple-scattering table at the scene's phase angle.

    Parameters:
        spec: The haze spec.
        phase_angle: Phase angle in radians.

    Returns:
        The table of :func:`~spindoctor.sim.render.bodies.haze_scattering.multiple_scattering`.
    """
    return multiple_scattering(
        albedo=spec.albedo,
        g=spec.g,
        g2=spec.g2,
        g2_fraction=spec.g2_fraction,
        phase_angle=phase_angle,
    )


def _source_scale(spec: AtmosphereSpec, hg: float, multiple: MultipleScattering) -> float:
    """An upper bound on the I/F of a fully lit tangent column.

    The single-scattering source ``albedo * P / 4`` once for each half of the column
    plus the most the multiple scattering adds anywhere in its table (see
    :func:`~spindoctor.sim.render.bodies.haze_scattering.tangent_reflectance`); the
    geometric factor ``mu0 / (mu0 + mu)`` stays below 1.

    Parameters:
        spec: The haze spec.
        hg: The phase function at the scene's phase angle.
        multiple: The haze's multiple-scattering table at that phase angle.

    Returns:
        The bound in I/F.
    """
    return spec.albedo * 2.0 * hg * _SINGLE_SCATTERING_FACTOR + multiple.peak


def _outer_scale(
    spec: AtmosphereSpec, *, hg: float, multiple: MultipleScattering, r_mean: float
) -> float:
    """The normalized ellipse radius of the halo's outer edge (1 on the limb).

    Parameters:
        spec: The haze spec.
        hg: The phase function at the scene's phase angle.
        multiple: The haze's multiple-scattering table at that phase angle.
        r_mean: Mean apparent body radius in grid pixels.

    Returns:
        One plus the outer altitude (:func:`_outer_altitude`) over the mean radius.
    """
    structure = spec.structure
    brightening = 1.0 + max(0.0, 0.0 if structure is None else structure.ns_asymmetry_amplitude)
    peak_glow = _source_scale(spec, hg, multiple) * brightening
    return 1.0 + _outer_altitude(spec, peak_glow=peak_glow) / r_mean


def _halo_outer_scale(
    spec: AtmosphereSpec, *, semi_a: float, semi_b: float, phase_angle: float
) -> float:
    """The normalized ellipse radius of a body's halo outer edge at a phase angle.

    Parameters:
        spec: The haze spec.
        semi_a: Semi-axis a, along the pole, in grid pixels.
        semi_b: Semi-axis b in grid pixels.
        phase_angle: Phase angle in radians.

    Returns:
        The outer scale of :func:`_outer_scale`, for the body's mean apparent radius.
    """
    hg = _phase_factor(spec, phase_angle)
    multiple = _multiple_table(spec, phase_angle)
    return _outer_scale(spec, hg=hg, multiple=multiple, r_mean=0.5 * (semi_a + semi_b))


def halo_bounding_radius(
    spec: AtmosphereSpec,
    *,
    semi_a: float,
    semi_b: float,
    semi_c: float,
    phase_angle: float,
) -> float:
    """The radius of a sphere about a body's center that holds its whole haze layer.

    The layer's outer edge is the body's ellipsoid scaled out by the outer scale.  Its
    farthest point lies the outer scale times the longest semi-axis away, depth included.

    Parameters:
        spec: The haze spec (pixel lengths on the grid).
        semi_a: Semi-axis a, along the pole, in grid pixels.
        semi_b: Semi-axis b in grid pixels.
        semi_c: Semi-axis c in grid pixels.
        phase_angle: Phase angle in radians.

    Returns:
        The radius, in grid pixels.
    """
    semi_a = max(semi_a, 1e-6)
    semi_b = max(semi_b, 1e-6)
    e_outer = _halo_outer_scale(spec, semi_a=semi_a, semi_b=semi_b, phase_angle=phase_angle)
    return e_outer * max(semi_a, semi_b, semi_c)


def halo_reach(
    spec: AtmosphereSpec,
    *,
    semi_a: float,
    semi_b: float,
    semi_c: float,
    rotation_z: float,
    sub_observer_lat: float,
    phase_angle: float,
    view: BodyView | None = None,
) -> tuple[float, float]:
    """How far a body's haze layer reaches from the body center along each image axis.

    The reach bounds the box :func:`apply_atmosphere` evaluates the haze in, less
    its one pixel of slack, so a canvas this large around the body center holds the
    whole halo.

    Parameters:
        spec: The haze spec (pixel lengths already on the grid).
        semi_a: Semi-axis a, along the pole, in grid pixels.
        semi_b: Semi-axis b in grid pixels.
        semi_c: Semi-axis c in grid pixels.
        rotation_z: In-plane rotation about the viewing axis, radians.
        sub_observer_lat: The sub-observer latitude, radians.
        phase_angle: Phase angle in radians.
        view: The pinhole camera that sees the body, or None.  The reach is then the
            image reach of the outer ellipsoid's bounding sphere, its depth included
            (:func:`~spindoctor.sim.shared.body_view.perspective_reach_px`).

    Returns:
        The reach along v and along u, in grid pixels.
    """
    semi_a = max(semi_a, 1e-6)
    semi_b = max(semi_b, 1e-6)
    e_outer = _halo_outer_scale(spec, semi_a=semi_a, semi_b=semi_b, phase_angle=phase_angle)
    if view is not None:
        radius = perspective_reach_px(e_outer * max(semi_a, semi_b, semi_c), view)
        return radius, radius
    reach_a = e_outer * outline_semi_a(semi_a, semi_c, sub_observer_lat)
    reach_b = e_outer * semi_b
    cos_rz = abs(math.cos(rotation_z))
    sin_rz = abs(math.sin(rotation_z))
    return reach_a * cos_rz + reach_b * sin_rz, reach_a * sin_rz + reach_b * cos_rz


def apply_atmosphere(
    body_shape: NDArrayFloatType,
    spec: AtmosphereSpec,
    *,
    center_v: float,
    center_u: float,
    semi_a: float,
    semi_b: float,
    semi_c: float,
    rotation_z: float,
    sub_observer_lat: float,
    illumination_angle: float,
    phase_angle: float,
    silhouette: NDArrayFloatType,
    view: BodyView | None = None,
) -> AtmosphereLayers:
    """Evaluate the haze layer over a reference-centered body radiance.

    The haze is evaluated over the disc and a band a few scale heights deep above
    the limb, and split by compositing role.  At every pixel the outline covers,
    the disc radiance is dimmed by the haze column's direct transmission and the
    haze's own light is added, weighted by the coverage.  The above-limb glow
    becomes the translucent :class:`HaloScreen` wherever the outline leaves any of
    a pixel open, and also on the wholly covered pixels next to those.  The radiance
    stage composites the body over its own screen by coverage, so a limb pixel shows
    the glow in the fraction the outline leaves open.  All per-pixel work (coordinate
    grids included) is restricted to the bounding box of the body plus its
    halo out to the detached shell's reach, so the haze cost scales with
    that box, not the frame.  The returned arrays are new arrays; the input
    is never mutated (it may be a shared render cache entry).  The steps run in
    order: the box and its geometry, the disc, the band above the limb, and the
    disc-side structure.

    Parameters:
        body_shape: The shaded body radiance at the reference center, weighted
            by the outline's coverage, so 0 outside the body.
        spec: The haze spec (pixel lengths already on this grid).
        center_v: Body center v the shape was rendered at, in grid pixels.
        center_u: Body center u the shape was rendered at, in grid pixels.
        semi_a: Semi-axis a, along the pole, in grid pixels.
        semi_b: Semi-axis b in grid pixels.
        semi_c: Semi-axis c in grid pixels.
        rotation_z: In-plane rotation about the viewing axis, radians.
        sub_observer_lat: The sub-observer latitude, radians; the haze uses the
            outline and surface the shared projection gives
            (:func:`~spindoctor.sim.shared.ellipsoid.project_ellipsoid`).
        illumination_angle: In-plane light direction, radians (0 = top).
        phase_angle: Phase angle in radians (0 fully lit, pi backlit).
        silhouette: The fraction of each pixel the body's solid outline covers at
            the reference center.  A pixel the outline covers takes on-disc haze
            even where it renders black.
        view: The pinhole camera that sees the body, in grid pixels, or None for the
            orthographic view.  The haze then follows the camera's lines of sight (see
            :class:`~spindoctor.sim.render.bodies.haze_geometry.HazeBox`).

    Returns:
        The :class:`AtmosphereLayers`: the disc radiance, weighted by the coverage,
        and the translucent halo screen.
    """
    out = np.array(body_shape, dtype=np.float64, copy=True)
    emission = np.zeros_like(out)
    transmission = np.ones_like(out)
    semi_a = max(semi_a, 1e-6)
    semi_b = max(semi_b, 1e-6)
    r_mean = 0.5 * (semi_a + semi_b)
    hg = _phase_factor(spec, phase_angle)
    multiple = _multiple_table(spec, phase_angle)
    # The whole disc carries haze, because the column down to the surface is never
    # zero, and the halo reaches as far out as the detached shell does.
    box = HazeBox.around(
        out.shape,
        center_v=center_v,
        center_u=center_u,
        geometry=EllipsoidGeometry(
            semi_a=semi_a,
            semi_b=semi_b,
            semi_c=semi_c,
            cos_lat=math.cos(sub_observer_lat),
            sin_lat=math.sin(sub_observer_lat),
        ),
        rotation_z=rotation_z,
        semi_a_outline=outline_semi_a(semi_a, semi_c, sub_observer_lat),
        e_outer=_outer_scale(spec, hg=hg, multiple=multiple, r_mean=r_mean),
        illumination=haze_illumination(spec.structure, illumination_angle, phase_angle),
        view=view,
    )
    if box is None:
        return _clear_layers(out, emission, transmission)
    outline_box = silhouette[box.rows, box.cols]
    bands = HazeBands.of(box, outline_box)
    if not bands.disc.any() and not bands.above_limb.any():
        return _clear_layers(out, emission, transmission)
    columns = HazeColumns.build(
        spec,
        box,
        phase_function=hg,
        multiple=multiple,
        r_mean=r_mean,
        illumination_angle=illumination_angle,
    )
    layers = (out[box.rows, box.cols], emission[box.rows, box.cols])
    _evaluate_haze(columns, bands, outline_box, (*layers, transmission[box.rows, box.cols]))
    return AtmosphereLayers(
        disc=out,
        halo=HaloScreen(
            emission=emission,
            transmission=transmission,
            box_v=box.rows,
            box_u=box.cols,
            mask=bands.halo,
        ),
    )


def _evaluate_haze(
    columns: HazeColumns,
    bands: HazeBands,
    outline_box: NDArrayFloatType,
    layers: tuple[NDArrayFloatType, NDArrayFloatType, NDArrayFloatType],
) -> None:
    """Evaluate the haze over the disc, above the limb, and as disc-side structure.

    Parameters:
        columns: The haze columns of the body's bounding box.
        bands: The box's pixels by compositing role.
        outline_box: The fraction of each pixel the body's solid outline covers, over
            the box.
        layers: The box's views of the disc radiance, the halo screen's emission, and the
            halo screen's transmission; each is updated in place.
    """
    out_box, emission_box, transmission_box = layers
    if bands.disc.any():
        columns.disc(out_box, outline_box, bands.disc)
    if bands.above_limb.any():
        columns.above_limb(out_box, outline_box, (emission_box, transmission_box), bands)
    columns.structure(out_box, outline_box, emission_box)


def _clear_layers(
    disc: NDArrayFloatType, emission: NDArrayFloatType, transmission: NDArrayFloatType
) -> AtmosphereLayers:
    """The layers of a body whose haze leaves every grid pixel unchanged.

    The disc as given, under an identity screen.

    Parameters:
        disc: The body radiance, weighted by the outline's coverage.
        emission: The halo screen's emission, 0 everywhere.
        transmission: The halo screen's transmission, 1 everywhere.

    Returns:
        The layers, with an empty screen box.
    """
    return AtmosphereLayers(
        disc=disc,
        halo=HaloScreen(
            emission=emission,
            transmission=transmission,
            box_v=slice(0, 0),
            box_u=slice(0, 0),
            mask=np.zeros((0, 0), dtype=np.bool_),
        ),
    )
