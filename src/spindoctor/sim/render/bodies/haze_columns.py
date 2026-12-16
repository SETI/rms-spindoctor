"""The haze columns of a haze-limb body, evaluated over the box around it.

:func:`~spindoctor.sim.render.bodies.atmosphere.apply_atmosphere` bounds the haze to a
box around the body and hands the per-pixel work to this module.  The box splits into
the pixels of the disc, the covered pixels outside the reference ellipse, and the halo
screen (:class:`HazeBands`).  :class:`HazeColumns` then evaluates, in order, the
column down to the surface over the disc, the tangent column above the limb, and the
disc-side structure.  The optical depths of the two columns,
:func:`tangent_optical_depth` and :func:`vertical_optical_depth`, live here as well.
"""

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
from scipy import ndimage

from spindoctor.sim.render.bodies.haze import (
    HazeStructure,
    apply_disc_structure,
    apply_hemispheric_scaling,
    hemisphere_weight,
    scale_height_field,
    tilted_illumination_2d,
)
from spindoctor.sim.render.bodies.haze_geometry import HazeBox, column_latitude_sine
from spindoctor.sim.render.bodies.haze_scattering import (
    MAX_EXP_ARG,
    HazeColumnOptics,
    MultipleScattering,
    effective_cosine,
    grazing_constant,
)
from spindoctor.sim.shared.lighting import illumination_vector
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType

if TYPE_CHECKING:  # pragma: no cover - typing-only import; atmosphere imports this module
    from spindoctor.sim.render.bodies.atmosphere import AtmosphereSpec

__all__ = [
    'SHELL_AMPLITUDE',
    'HazeBands',
    'HazeColumns',
    'haze_illumination',
    'tangent_optical_depth',
    'vertical_optical_depth',
]

# Amplitude of a detached shell's Gaussian tau bump, as a multiple of
# tau_ref; the shell's radial width is one scale height.
SHELL_AMPLITUDE = 1.0

# The eight neighbors of a pixel and the pixel itself.  The halo screen reaches from
# every pixel that the outline leaves partly open to these, because the linear
# interpolation that moves the body into place reads them together with it.
_NEIGHBORS = np.ones((3, 3), dtype=np.bool_)


def haze_illumination(
    structure: HazeStructure | None, illumination_angle: float, phase_angle: float
) -> tuple[float, float, float]:
    """The unit vector toward the light that illuminates the haze.

    The haze lights from its OWN axis, which a structure carrying ``axis_tilt_deg``
    rotates away from the body's geometric sun direction, so the rendered mirror plane
    differs from the one that a navigator derives from the predicted sub-solar point.  The
    body's own shading is untouched.

    Parameters:
        structure: The haze's structure, or None for a plain haze.
        illumination_angle: In-plane light direction, radians (0 = top).
        phase_angle: Phase angle in radians.

    Returns:
        The unit vector toward the light, ``(v, u, z)``.
    """
    tilt = 0.0 if structure is None else math.radians(structure.axis_tilt_deg)
    return illumination_vector(
        illumination_angle=illumination_angle + tilt, phase_angle=phase_angle
    )


@dataclass(frozen=True)
class HazeBands:
    """The box pixels on which each part of the haze is evaluated.

    The disc radiance is weighted by the outline's coverage, so a covered pixel takes
    its coverage times the haze.  The band above the limb is the tangent column,
    evaluated for two uses.  A covered pixel whose center lies outside the reference
    ellipse (relief standing above it) is surface seen through the near half of that
    column.  The halo screen takes the whole column wherever the outline leaves any of
    a pixel open, a notch where the limb relief dips below the ellipse included, and on
    the wholly covered pixels beside those.  The body covers its own screen when the
    two are composited, so a pixel shows the glow in the fraction that the outline leaves
    open, and the wholly covered pixels give the glow a value inside the limb for the
    translation into place to blend with.

    Parameters:
        covered: The box pixels that the outline covers.
        disc: The covered box pixels inside the reference ellipse.
        solid_out: The covered box pixels outside the reference ellipse and inside the
            halo's outer edge.
        halo: The box pixels of the halo screen.
    """

    covered: NDArrayBoolType
    disc: NDArrayBoolType
    solid_out: NDArrayBoolType
    halo: NDArrayBoolType

    @classmethod
    def of(cls, box: HazeBox, coverage: NDArrayFloatType) -> 'HazeBands':
        """Split a haze box into its bands.

        Parameters:
            box: The haze's geometry over its box.
            coverage: The fraction of each box pixel that the body's outline covers.

        Returns:
            The bands.
        """
        e2 = box.e2
        covered = coverage > 0.0
        within_outer = e2 <= box.e_outer * box.e_outer
        return cls(
            covered=covered,
            disc=(e2 < 1.0) & covered,
            solid_out=(e2 >= 1.0) & within_outer & covered,
            halo=within_outer & ndimage.binary_dilation(coverage < 1.0, structure=_NEIGHBORS),
        )

    @property
    def above_limb(self) -> NDArrayBoolType:
        """The box pixels of the tangent column: the solid pixels outside the ellipse
        and the halo screen."""
        return self.solid_out | self.halo


def tangent_optical_depth(
    h_px: NDArrayFloatType,
    spec: 'AtmosphereSpec',
    *,
    scale_height: float | NDArrayFloatType | None = None,
) -> NDArrayFloatType:
    """Tangent (slant) optical depth of the haze at tangent altitude ``h_px``.

    The exponential column plus, when the spec carries one, a Gaussian
    detached-shell bump one scale height wide centered at ``detached_px``.

    Parameters:
        h_px: Tangent altitude above the reference radius, in pixels.
        spec: The haze spec.
        scale_height: Falloff length to use, overriding the spec's nominal
            one; a per-pixel array when the spec's structure varies it with
            hemisphere or azimuth.  None uses the nominal value, which is
            what a structureless haze always does.

    Returns:
        The tangent optical depth at each altitude.
    """
    height = max(spec.scale_height_px, 1e-6) if scale_height is None else scale_height
    tau = spec.tau_ref * np.exp(np.minimum(-(h_px - spec.ref_altitude_px) / height, MAX_EXP_ARG))
    if spec.detached_px is not None:
        bump = (h_px - spec.detached_px) / height
        tau = tau + spec.tau_ref * SHELL_AMPLITUDE * np.exp(
            np.maximum(-0.5 * bump * bump, -MAX_EXP_ARG)
        )
    return cast(NDArrayFloatType, tau)


def vertical_optical_depth(
    spec: 'AtmosphereSpec', r_mean: float, scale_height: float | NDArrayFloatType
) -> float | NDArrayFloatType:
    """The physical vertical column depth from which the on-disc slant paths scale.

    The SURFACE tangent depth divided by the grazing enhancement
    ``sqrt(2 pi R / H)``.  ``tau_ref`` is the tangent depth at
    ``ref_altitude_px``, so the surface tangent depth carries the
    ``exp(ref_altitude_px / H)`` factor; dropping it would leave the disc
    side that many e-foldings weaker than the limb implies.

    Parameters:
        spec: The haze spec.
        r_mean: Mean apparent body radius in grid pixels.
        scale_height: The falloff length -- a scalar for a structureless
            haze, a per-pixel array when the structure varies it.

    Returns:
        The vertical optical depth, matching the shape of ``scale_height``.
    """
    geom = np.sqrt(2.0 * math.pi * r_mean / scale_height)
    tau_surface = spec.tau_ref * np.exp(
        np.minimum(spec.ref_altitude_px / scale_height, MAX_EXP_ARG)
    )
    return cast(NDArrayFloatType, tau_surface / np.maximum(geom, 1e-6))


@dataclass(frozen=True)
class HazeColumns:
    """The haze columns over one body's box: the disc, the band above the limb, and
    the structure.

    Parameters:
        spec: The haze spec.
        box: The haze's per-pixel geometry over its box.
        optics: How the haze scatters along a column.
        scale_height: The structureless falloff length in grid pixels.
        weight: The hemisphere blend weight over the box, or None for a haze whose
            structure leaves the hemispheres alike.
        axis: The haze's in-plane unit direction toward the light, ``(v, u)``.
    """

    spec: 'AtmosphereSpec'
    box: HazeBox
    optics: HazeColumnOptics
    scale_height: float
    weight: NDArrayFloatType | None
    axis: tuple[float, float]

    @classmethod
    def build(
        cls,
        spec: 'AtmosphereSpec',
        box: HazeBox,
        *,
        phase_function: float,
        multiple: MultipleScattering,
        r_mean: float,
        illumination_angle: float,
    ) -> 'HazeColumns':
        """Gather the optics, the hemisphere weight, and the light's axis of a haze.

        Parameters:
            spec: The haze spec.
            box: The haze's per-pixel geometry over its box.
            phase_function: The haze's phase function at the scene's phase angle.
            multiple: The haze's multiple-scattering table at that phase angle.
            r_mean: Mean apparent body radius in grid pixels.
            illumination_angle: In-plane light direction, radians (0 = top).

        Returns:
            The haze columns over the box.
        """
        structure = spec.structure
        scale_height = max(spec.scale_height_px, 1e-6)
        # The hemispheric structure terms blend across the equator by the latitude
        # of the haze column each pixel sees.  Only those two terms read the
        # weight, so every other haze skips building it.
        weight = (
            hemisphere_weight(
                column_latitude_sine(box.v_rot, box.u_rot, box.e2, geometry=box.geometry)
            )
            if structure is not None and structure.splits_hemispheres
            else None
        )
        # Terminator-wrap width: the horizon-dip angle sqrt(2 H / R), the solar
        # depression at which a point one scale height above the surface loses
        # direct sunlight.  A modeling choice (a physical wrap would integrate
        # the column's shadowing), floored at 0.05 rad so a razor-thin
        # atmosphere still brightens resolvably past the terminator.
        delta_wrap = max(math.sqrt(2.0 * scale_height / r_mean), 0.05)
        return cls(
            spec=spec,
            box=box,
            optics=HazeColumnOptics(
                albedo=spec.albedo,
                phase_function=phase_function,
                multiple=multiple,
                r_mean=r_mean,
                delta_wrap=delta_wrap,
            ),
            scale_height=scale_height,
            weight=weight,
            # The in-plane unit direction toward the light, phase foreshortening
            # divided out: the structure fields are image-plane geometry (which way
            # is sunward on the disc), unlike illumination strength, so they must
            # keep their length as sin(phase) shrinks the 3-D vector.
            axis=tilted_illumination_2d(structure, illumination_angle),
        )

    def height(self, pixels: NDArrayBoolType) -> float | NDArrayFloatType:
        """The haze's falloff length at some box pixels.

        Parameters:
            pixels: The box pixels.

        Returns:
            The falloff length, a scalar for a haze whose structure keeps it constant.
        """
        structure = self.spec.structure
        # Only a varying falloff length reads the pixels' coordinates, so a constant
        # one skips gathering them.
        if structure is None or not structure.scales_falloff:
            return self.scale_height
        v_px, u_px = self.box.centered(pixels)
        return scale_height_field(
            structure,
            self.scale_height,
            weight=None if self.weight is None else self.weight[pixels],
            v_ctr=v_px,
            u_ctr=u_px,
            illum_v=self.axis[0],
            illum_u=self.axis[1],
        )

    def reflecting_scale(self, height: float | NDArrayFloatType) -> float | NDArrayFloatType:
        """The size of the level that the haze reflects from, relative to the body.

        The level where the tangent optical depth of the smooth exponential column is
        1, or the surface when that column is thinner than that.  A detached shell
        leaves the level where it is.

        Parameters:
            height: The haze's falloff length.

        Returns:
            The level's size relative to the body.
        """
        spec = self.spec
        altitude = np.maximum(
            spec.ref_altitude_px + np.asarray(height) * math.log(max(spec.tau_ref, 1e-300)), 0.0
        )
        return cast(float | NDArrayFloatType, 1.0 + altitude / self.optics.r_mean)

    def disc(
        self, out_box: NDArrayFloatType, outline_box: NDArrayFloatType, band_in: NDArrayBoolType
    ) -> None:
        """Dim the disc by its haze column and add the haze's light, in place.

        The column runs from the top of the haze down to the surface, the vertical
        depth over the effective emission cosine.  The haze reflects from the level
        where the tangent column is 1 (the surface, for a thinner haze), so a thick
        haze looks like a sphere that size and the solid limb does not show.  The
        surface shows through the column's direct transmission, and the haze's own
        light joins it, weighted by the coverage.

        Parameters:
            out_box: The disc radiance over the box, weighted by the coverage.
            outline_box: The fraction of each box pixel that the outline covers.
            band_in: The covered box pixels inside the reference ellipse.
        """
        # The haze's reflectance is that of a plane-parallel slab seen at the
        # reflecting level's angles whose slant depth along the line of sight is the
        # line of sight's own depth to the surface, tau_in.  So the single and the
        # multiple scattering both see the vertical depth tau_in * mu_r, which is
        # tau_vert_in * mu_r / mu_s (mu_r and mu_s the effective emission cosines at
        # the reflecting level and at the surface), not tau_vert_in.  The choice is
        # deliberate: the haze that glows is the haze that hides the surface, and at
        # the limb tau_in meets the near half of the exponential tangent column that the
        # above-limb band takes, so that column is continuous across the solid limb.
        # (A detached shell adds to the tangent column only, so a shell reaching down
        # to the surface still leaves a step of half its own depth there.)  A slab of
        # depth tau_vert_in at the reflecting angles breaks that join: on a
        # body under a generic haze it darkens the disc's last pixel by 15% sunward and 18% on
        # the dark side, a step at the limb.  mu_r / mu_s is about 1.08 at the median
        # of Titan's disc and reaches 4 at the limb, but Titan's column is deep
        # enough that the two conventions differ by under 0.07% on the committed
        # Titan scenes and the 16 real-frame twins.
        r_mean = self.optics.r_mean
        height_in = self.height(band_in)
        surface_in = self.box.incidence(band_in, 1.0)
        tau_vert_in = vertical_optical_depth(self.spec, r_mean, height_in)
        tau_in = tau_vert_in / effective_cosine(surface_in[0], grazing_constant(height_in, r_mean))
        haze_in, direct_in = self.optics.surface_column(
            tau_in,
            self.box.incidence(band_in, self.reflecting_scale(height_in)),
            surface_in,
            height_in,
        )
        out_box[band_in] *= direct_in
        _add_covered_haze(out_box, outline_box, band_in, haze_in)

    def above_limb(
        self,
        out_box: NDArrayFloatType,
        outline_box: NDArrayFloatType,
        screen_box: tuple[NDArrayFloatType, NDArrayFloatType],
        bands: HazeBands,
    ) -> None:
        """Evaluate the band above the limb into the disc and the halo screen, in place.

        The line of sight grazes the column at the tangent altitude.  The halo pixels
        take the whole tangent column and become the translucent screen that the
        radiance stage composites behind the body, over whatever lies behind it.  Covered
        pixels outside the ellipse are surface seen through the near half of the
        column, which is what the disc's column reaches at the limb, and join the
        opaque paint by their coverage, so the painted silhouette is exactly the
        no-atmosphere one.

        Parameters:
            out_box: The disc radiance over the box, weighted by the coverage.
            outline_box: The fraction of each box pixel that the outline covers.
            screen_box: The halo screen's emission and transmission over the box.
            bands: The box pixels of each part of the haze.
        """
        covered, solid_out, halo_mask = bands.covered, bands.solid_out, bands.halo
        band_out = bands.above_limb
        h_out = (np.sqrt(self.box.e2[band_out]) - 1.0) * self.optics.r_mean
        # The halo on a pixel that the outline covers is seen only through the part
        # that the outline leaves open, which lies above the limb, so it takes the
        # glow and the dimming at the limb, never those of a column inside it.
        h_out = np.where(covered[band_out], np.maximum(h_out, 0.0), h_out)
        height_out = self.height(band_out)
        tau_out = tangent_optical_depth(h_out, self.spec, scale_height=height_out)
        height_each = np.broadcast_to(np.asarray(height_out, dtype=np.float64), tau_out.shape)

        solid = solid_out[band_out]
        if solid.any():
            haze_solid, direct_solid = self.optics.surface_column(
                0.5 * tau_out[solid],
                self.box.incidence(solid_out, self.reflecting_scale(height_each[solid])),
                self.box.incidence(solid_out, 1.0),
                height_each[solid],
            )
            out_box[solid_out] *= direct_solid
            _add_covered_haze(out_box, outline_box, solid_out, haze_solid)

        halo = halo_mask[band_out]
        # The tangent column's near half, in front of the tangent point, is the
        # column that a line of sight just inside the limb crosses on its way to the
        # surface, and it takes the same angles as the disc does.  The far half's
        # single scattering reaches the observer through the near half's
        # transmission, which dims that surface alike, so across the solid limb only
        # what lies behind the near half changes, and a column thick along that
        # grazing path hides both.  The far half is seen only where the column is
        # thin enough to show it, and its light then comes mostly from just behind
        # the tangent point, where the path runs deepest, so it is lit as the limb
        # point at the pixel's azimuth is.
        haze_halo, transmission_halo = self.optics.tangent_column(
            tau_out[halo],
            self.box.incidence(halo_mask, self.reflecting_scale(height_each[halo])),
            self.box.gather(halo_mask)[3],
            height_each[halo],
        )
        emission_box, transmission_box = screen_box
        emission_box[halo_mask] = haze_halo
        # The screen's transmission is exp(-tau) of the tangent column.
        transmission_box[halo_mask] = transmission_halo

    def structure(
        self,
        out_box: NDArrayFloatType,
        outline_box: NDArrayFloatType,
        emission_box: NDArrayFloatType,
    ) -> None:
        """Lay the disc-side structure over the composited haze, in place.

        An axial brightness ramp and any clouds, both confined to the painted
        silhouette, then a hemispheric brightness scaling of everything -- disc
        radiance and halo glow alike -- so poleward of the equatorial blend band the
        two halves that the mirror maps onto each other differ by a pure scaling.  The
        floor at 0 that follows catches a pixel that a negative ramp or cloud pushed
        below 0.  Transmission is opacity, unlike brightness, and stays as it is.  A
        structureless haze skips the step, because every line of it is per-pixel work
        that the cold-render budget does not carry.

        Parameters:
            out_box: The disc radiance over the box, weighted by the coverage.
            outline_box: The fraction of each box pixel that the outline covers.
            emission_box: The halo screen's emission over the box.
        """
        structure = self.spec.structure
        if structure is None:
            return
        apply_disc_structure(
            out_box,
            structure,
            coverage=outline_box,
            v_ctr=self.box.v_ctr,
            u_ctr=self.box.u_ctr,
            r_mean=self.optics.r_mean,
            illum_v=self.axis[0],
            illum_u=self.axis[1],
        )
        apply_hemispheric_scaling(out_box, structure, self.weight)
        np.maximum(out_box, 0.0, out=out_box)
        apply_hemispheric_scaling(emission_box, structure, self.weight)
        np.maximum(emission_box, 0.0, out=emission_box)


def _add_covered_haze(
    out_box: NDArrayFloatType,
    coverage: NDArrayFloatType,
    pixels: NDArrayBoolType,
    haze: NDArrayFloatType,
) -> None:
    """Add haze to the coverage-weighted disc radiance at some pixels, in place.

    Each pixel gains its coverage times the haze.  The sum is not capped, so bright
    haze over a bright disc can pass 1.

    Parameters:
        out_box: The disc radiance over the haze box, weighted by the coverage.
        coverage: The fraction of each box pixel that the body's outline covers.
        pixels: The box pixels that take haze.
        haze: The haze brightness at each of those pixels, in their array order.
    """
    out_box[pixels] += coverage[pixels] * haze
