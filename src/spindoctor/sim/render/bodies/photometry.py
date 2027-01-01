"""Photometric surface-scattering laws for the image-side body renderer.

The renderer shades body discs with a scene-selected law --
Lambert, Lommel-Seeliger, Minnaert(k), or a lunar-Lambert blend -- plus an
optional opposition-surge factor.  A body that leaves the law out shades with
:data:`~spindoctor.sim.scene.truth_body.DEFAULT_PHOTOMETRIC_LAW`, lunar-Lambert with
McEwen's blend.  Real Cassini frames of Saturn's icy moons follow that law: over 27
discs at phases from 1.5 to 136 degrees, the blend fitted to each real disc differs from
McEwen's curve by an rms of 0.15 and a mean of +0.003, and the law reproduces the
brightness across the disc.  A Lambert disc is too dark toward the sunlit limb at low
phase: on the two discs under 100 px across below 60 degrees, its gradient peak sits
0.48 px inside the silhouette, where the real limbs' sits 0.04 px outside and the
default law's 0.01 px outside.

The law is a truth key: the navigator's predicted-body model always shades with
Lambert (:func:`spindoctor.sim.shared.ellipsoid.lambert_from_normals`), so a scene
that renders any other law, the default included, plants a photometric mismatch that
moves the terminator and the limb-darkening profile by a known amount.  Above about
104 degrees phase McEwen's blend reaches 0 and the default law is Lambert, so there
the default plants no mismatch.

All laws are normalized to 1 at disc center under head-on illumination
(``mu = mu0 = 1``) and expressed in ``mu0 = cos(incidence)`` and
``mu = cos(emission)``; for this renderer's orthographic view ``mu`` is the
surface normal's z component.  Forms:

- ``lambert``: ``I = mu0``.
- ``lommel_seeliger``: ``I = 2 * mu0 / (mu0 + mu)``, which rises toward the
  sunlit limb and reaches 2 there.
- ``minnaert``: ``I = mu0**k * mu**(k - 1)``; k = 1 is Lambert, k = 0.5
  is the classic limb-brightened lunar value.  The disc-center
  normalization holds.  Below k = 1 the law grows without bound toward the
  limb, so its value is capped at :data:`~spindoctor.sim.shared.albedo.MINNAERT_CEILING`, the
  Lommel-Seeliger law's own ceiling.  Without the cap the brightest limb
  pixel would depend on the pixel size rather than on the surface.
- ``lunar_lambert``: ``I = 2 * L(alpha) * mu0 / (mu0 + mu)
  + (1 - L(alpha)) * mu0`` with the McEwen (1991) cubic blend
  ``L(alpha) = 1 - 0.019 * a + 2.42e-4 * a**2 - 1.46e-6 * a**3``
  (a = phase in degrees), clipped to [0, 1]: pure Lommel-Seeliger at
  alpha = 0, pure Lambert once the cubic reaches 0 (~104 deg).

A law's value may exceed 1, and the body stages carry it uncapped to the
detector, which saturates at its full well as a real camera does.

The opposition surge is a simple normalized exponential factor
``(1 + amplitude * exp(-alpha / width)) / (1 + amplitude)``: an interim
knob for the realism match, planting the surge's brightness-versus-phase
signature.  It is 1 at opposition, so a scene far from opposition renders
darker by ``1 / (1 + amplitude)``.

None of the laws has a night-side term, so the night side of the visible
hemisphere renders black, as does the far hemisphere, except where a scene's planet lights
it (:mod:`spindoctor.sim.render.bodies.planetshine`).

:func:`effective_normal_albedo` is the albedo a body renders with, and
:func:`scale_by_normal_albedo` scales a body's shaded surface by its normal albedo,
the surface's I/F when lit and viewed head-on at zero phase, where every law is 1.  A body
that leaves ``normal_albedo`` out and is named in the ``sky.bodies.albedo`` table takes the
value :func:`table_normal_albedo` derives from its published row.  A geometric albedo is the
disc's brightness at zero phase relative to a Lambert disc of the same cross section.  The
normal albedo is therefore that value divided by the law's mean over the disc at zero
phase, where ``mu0 = mu``.  The mean is 1 for Lommel-Seeliger and the default
lunar-Lambert law, and 2/3 for Lambert.

A row of the table may carry a published phase curve.  A body whose row does, and that
leaves ``normal_albedo`` out, takes the normal albedo :func:`table_phase_curve_albedo` gives
at the scene's phase: the curve's disc-integrated reflectance divided by the law's mean over
the projected disc at that phase, so the disc's mean I/F is the curve's value.  Outside the
curve's phase range the value is held at the nearest end of the range.

A row of the table may instead carry measured Minnaert curves, each of one passband: one
exponent and a coefficient for each phase bin.  :func:`resolve_body_photometry` works out
each body's law, exponent, and the curves that give its albedo once, when the scene is
composed, and the lit body carries the result.  The body's own ``photometric_law``,
``minnaert_k``, and ``normal_albedo`` are used as stated.  A key left out by the body is
taken from the row's curves of the scene's filter's kind (continuum or methane band).  The
two curves whose wavelengths bracket the effective wavelength of the scene's camera and
filter are interpolated linearly in wavelength.  Beyond the outermost curve of the kind,
the scene takes that curve.  The law is ``minnaert``, and the exponent is the interpolated
exponent.  A body drawn with that law and exponent takes the interpolated coefficient at
the scene's phase as its normal albedo.  Outside a curve's measured range its coefficient
follows the phase profile of the body's curves of the same kind.  When the phase is also
outside the profile's range, the coefficient holds its value at the profile's nearer end,
and a warning is issued when the albedo is read.  A polyhedral_mesh body is shaded with
the Lambert law, so it does not take a curve coefficient.
"""

import math
from collections.abc import Callable
from functools import lru_cache

import numpy as np

from spindoctor.sim.instruments.passbands import minnaert_curve_wavelength_nm
from spindoctor.sim.instruments.resolvers import resolve_detector_id, resolve_scene_filter
from spindoctor.sim.scene.fields import body_albedo_row, value_or
from spindoctor.sim.scene.truth_body import (
    DEFAULT_MINNAERT_K,
    DEFAULT_NORMAL_ALBEDO,
    DEFAULT_PHOTOMETRIC_LAW,
    DEFAULT_SURGE_WIDTH_DEG,
    PHOTOMETRIC_LAWS,
    Body,
    BodyPhotometry,
    LitBody,
)
from spindoctor.sim.shared.albedo import (
    MINNAERT_CEILING,
    body_phase_profile,
    bracketing_minnaert_curves,
    derive_normal_albedo,
    disc_nodes,
    minnaert_curve_albedo,
    phase_curve_disc_reflectance,
    warn_unmatched_methane_band,
)
from spindoctor.sim.shared.inplace import result_array, ufunc_result
from spindoctor.sim.shared.lighting import illumination_vector
from spindoctor.support.types import NDArrayFloatType

__all__ = [
    'effective_normal_albedo',
    'incidence_cosines',
    'lunar_lambert_blend',
    'resolve_body_photometry',
    'scale_by_normal_albedo',
    'shade_surface',
    'surface_reflectance',
    'surge_factor',
    'table_normal_albedo',
    'table_phase_curve_albedo',
]

# McEwen (1991) lunar-Lambert blend coefficients (phase in degrees).
_LL_A = -0.019
_LL_B = 2.42e-4
_LL_C = -1.46e-6

# The relative difference within which a stated exponent equals the curves' weighted
# exponent.  The weighted sum rounds in its last bits: Uranus at 404 nm weighs exponents
# of 0.75 and 0.77 to 0.7509999999999999, so a stated 0.751 counts as that sum.
_CURVE_EXPONENT_RTOL = 1e-9


def incidence_cosines(
    normal_v: NDArrayFloatType,
    normal_u: NDArrayFloatType,
    normal_z: NDArrayFloatType,
    *,
    illumination_angle: float,
    phase_angle: float,
) -> NDArrayFloatType:
    """Cosine of the incidence angle for image-frame unit surface normals.

    Parameters:
        normal_v: V component of the unit surface normal in image coordinates.
        normal_u: U component of the unit surface normal in image coordinates.
        normal_z: Z (toward-observer) component of the unit surface normal.
        illumination_angle: In-plane light direction in radians; 0 is from
            the top of the image, pi/2 from the right.
        phase_angle: Phase angle in radians; 0 is fully lit, pi is backlit.

    Returns:
        ``cos(incidence)`` per pixel (negative on the night side).
    """
    illum_v, illum_u, illum_z = illumination_vector(
        illumination_angle=illumination_angle, phase_angle=phase_angle
    )
    normals = (normal_v, normal_u, normal_z)
    if not any(isinstance(normal, np.ndarray) for normal in normals) or (
        len({np.result_type(normal, 1.0) for normal in normals}) > 1
    ):
        # Scalar normals, or normals of mixed types: the plain expression, which keeps
        # their type.  With a float32 v and u and a float64 z, it rounds v's and u's
        # terms and their sum in float32, which a sum built in float64 would not.
        cosines: NDArrayFloatType = normal_v * illum_v + normal_u * illum_u + normal_z * illum_z
        return cosines
    # v * illum_v + u * illum_u + z * illum_z, summed in place in that order, which
    # gives the same bits, shape, and type as the plain expression with two fewer
    # temporaries.
    cos_i = np.multiply(normal_v, illum_v, out=result_array(normal_v, normal_u, normal_z))
    term = np.multiply(normal_u, illum_u, out=np.empty_like(cos_i))
    cos_i += term
    np.multiply(normal_z, illum_z, out=term)
    cos_i += term
    return ufunc_result(cos_i)


def surge_factor(phase_angle: float, *, amplitude: float, width_deg: float) -> float:
    """The normalized opposition-surge brightness factor at a phase angle.

    ``(1 + amplitude * exp(-alpha / width)) / (1 + amplitude)``: 1 at exact
    opposition, ``1 / (1 + amplitude)`` far from it.

    Parameters:
        phase_angle: Phase angle in radians.
        amplitude: Surge amplitude (0 disables the factor).
        width_deg: Angular e-folding width of the surge in degrees of phase.

    Returns:
        The multiplicative brightness factor in (0, 1].
    """
    if amplitude <= 0.0:
        return 1.0
    width_rad = math.radians(max(width_deg, 1e-6))
    return (1.0 + amplitude * math.exp(-abs(phase_angle) / width_rad)) / (1.0 + amplitude)


def shade_surface(
    cos_incidence: NDArrayFloatType,
    cos_emission: NDArrayFloatType,
    *,
    law: str = DEFAULT_PHOTOMETRIC_LAW,
    phase_angle: float = 0.0,
    minnaert_k: float = 0.5,
    surge_amplitude: float = 0.0,
    surge_width_deg: float = 6.0,
) -> NDArrayFloatType:
    """Surface brightness under the selected photometric law.

    Parameters:
        cos_incidence: ``mu0`` per pixel (negative values are night side).
        cos_emission: ``mu`` per pixel; > 0 marks the visible hemisphere.
        law: One of :data:`~spindoctor.sim.scene.truth_body.PHOTOMETRIC_LAWS`.
        phase_angle: Phase angle in radians (drives the lunar-Lambert blend
            and the opposition surge).
        minnaert_k: Minnaert exponent (used by ``law='minnaert'`` only).
        surge_amplitude: Opposition-surge amplitude (0 = no surge).
        surge_width_deg: Opposition-surge angular width in degrees.

    Returns:
        The law value times the surge factor on the visible hemisphere, and 0 off
        it.  It is 0 on the night side and may exceed 1 toward a limb-brightened
        law's sunlit limb.

    Raises:
        ValueError: On an unknown law name.
    """
    if law not in PHOTOMETRIC_LAWS:
        raise ValueError(
            f'unknown photometric law {law!r}; expected one of {sorted(PHOTOMETRIC_LAWS)}'
        )

    visible = np.greater(cos_emission, 0.0)
    mu0 = np.clip(cos_incidence, 0.0, 1.0)

    if law == 'lambert':
        intensity = mu0
    else:
        mu = np.clip(cos_emission, 0.0, 1.0)
        if law == 'lommel_seeliger':
            intensity = _lommel_seeliger(mu0, mu)
        elif law == 'minnaert':
            with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
                intensity = np.where(mu > 0.0, mu0**minnaert_k * mu ** (minnaert_k - 1.0), 0.0)
            intensity = np.minimum(np.nan_to_num(intensity, nan=0.0), MINNAERT_CEILING)
        else:  # lunar_lambert
            blend = lunar_lambert_blend(phase_angle)
            intensity = blend * _lommel_seeliger(mu0, mu) + (1.0 - blend) * mu0

    # where(visible, intensity * surge, 0), which this matches to the last bit, and in
    # shape and type.  The intensity is a new array this call made, read nowhere after,
    # so it is built there when it has the result's shape; else in a new array.
    shaded = intensity
    if not isinstance(intensity, np.ndarray) or intensity.shape != np.broadcast_shapes(
        intensity.shape, visible.shape
    ):
        shaded = result_array(intensity, visible)
    np.multiply(
        intensity,
        surge_factor(phase_angle, amplitude=surge_amplitude, width_deg=surge_width_deg),
        out=shaded,
    )
    np.copyto(shaded, 0.0, where=np.logical_not(visible))
    return shaded


def _lommel_seeliger(mu0: NDArrayFloatType, mu: NDArrayFloatType) -> NDArrayFloatType:
    """The Lommel-Seeliger term ``2 * mu0 / (mu0 + mu)``, 0 where degenerate."""
    denominator = mu0 + mu
    # where(denominator > 0, 2 * mu0 / denominator, 0) with NaN set to 0, in place on
    # this call's own arrays, which gives the same bits as the plain expression.
    value = np.multiply(2.0, mu0, out=result_array(mu0, mu))
    with np.errstate(divide='ignore', invalid='ignore'):
        np.divide(value, denominator, out=value)
    np.copyto(value, 0.0, where=np.logical_not(np.greater(denominator, 0.0)))
    return np.nan_to_num(value, copy=False, nan=0.0)


def lunar_lambert_blend(phase_angle: float) -> float:
    """McEwen's blend L(alpha) at a phase angle, clipped to [0, 1].

    Parameters:
        phase_angle: Phase angle in radians.

    Returns:
        The Lommel-Seeliger share of the lunar-Lambert law at that phase.
    """
    alpha_deg = abs(math.degrees(phase_angle))
    blend = 1.0 + _LL_A * alpha_deg + _LL_B * alpha_deg**2 + _LL_C * alpha_deg**3
    return float(min(1.0, max(0.0, blend)))


def resolve_body_photometry(
    body: Body,
    *,
    wavelength_nm: float | None,
    methane_band: bool,
    instrument: str | None,
    filter_name: str | None,
) -> BodyPhotometry:
    """The law, exponent, and albedo source a body is drawn with, resolved once for its scene.

    Each key the body states is used as stated.  A body whose albedo-table row has measured
    Minnaert curves takes the curve that lists the scene's camera and filter, if any.  The
    match reads the filter in its cataloged spelling, so ``cl1 + grn`` matches ``CL1+GRN``,
    reads a scene without a filter as the camera's clear combination, and reads a
    calibrated product as the camera that took its frames
    (:func:`~spindoctor.sim.instruments.resolvers.resolve_detector_id`).  Otherwise the
    body takes the curves of the kind of the scene's filter, continuum or methane band,
    that bracket the scene's effective wavelength, weighted linearly in wavelength
    (:func:`~spindoctor.sim.shared.albedo.bracketing_minnaert_curves`).  Beyond the
    outermost curve of the kind, the body takes that curve.  A scene without a wavelength
    gives the row's default curve.  The curves supply the keys left out by the body: the
    law is ``minnaert`` and the exponent is the weighted sum of the curves' exponents.  The
    curves also give the body's normal albedo at the scene's phase when three things hold.
    The body does not state one, it is drawn with the Minnaert law and an exponent within a
    relative 1e-9 of the weighted exponent, and it is not a mesh (a mesh is shaded with the
    Lambert law).  When a methane-band scene's curves give the albedo and one of them was
    measured outside the filter's band, the scene issues one
    :class:`~spindoctor.sim.shared.albedo.MethaneBandWarning`.  Any other body leaves the
    albedo to :func:`effective_normal_albedo`.

    Parameters:
        body: The body (its ``name``, ``shape_model``, ``photometric_law``, ``minnaert_k``,
            and ``normal_albedo`` are read).
        wavelength_nm: The effective wavelength of the scene's camera and filter, in nm, or
            None for a scene whose camera or filter has none.
        methane_band: Whether the scene's filter passes a methane absorption band.
        instrument: The scene's camera, or None when the scene does not state one.
        filter_name: The scene's filter, as the scene spells it, or None for the camera's
            clear filter.

    Returns:
        The resolved photometry.
    """
    entry = body_albedo_row(body.name)
    curves = None if entry is None else entry.minnaert_curves
    if curves is None:
        return BodyPhotometry(
            law=value_or(body.photometric_law, DEFAULT_PHOTOMETRIC_LAW),
            minnaert_k=value_or(body.minnaert_k, DEFAULT_MINNAERT_K),
            normal_albedo=body.normal_albedo,
            curves=None,
            phase_profile=None,
        )
    taken = bracketing_minnaert_curves(
        curves,
        wavelength_nm,
        methane_band=methane_band,
        curve_wavelength_nm=minnaert_curve_wavelength_nm,
        instrument=None if instrument is None else resolve_detector_id(instrument),
        filter_name=None if instrument is None else resolve_scene_filter(instrument, filter_name),
    )
    curves_k = sum(weight * curve.minnaert_k for curve, weight in taken)
    law = value_or(body.photometric_law, 'minnaert')
    minnaert_k = value_or(body.minnaert_k, curves_k)
    gives_albedo = (
        body.normal_albedo is None
        and law == 'minnaert'
        and math.isclose(minnaert_k, curves_k, rel_tol=_CURVE_EXPONENT_RTOL)
        and body.effective_shape_model() != 'polyhedral_mesh'
    )
    if not gives_albedo:
        return BodyPhotometry(
            law=law,
            minnaert_k=minnaert_k,
            normal_albedo=body.normal_albedo,
            curves=None,
            phase_profile=None,
        )
    if methane_band:
        warn_unmatched_methane_band(
            taken,
            wavelength_nm,
            name=body.name or '',
            curve_wavelength_nm=minnaert_curve_wavelength_nm,
        )
    return BodyPhotometry(
        law=law,
        minnaert_k=minnaert_k,
        normal_albedo=body.normal_albedo,
        curves=taken,
        phase_profile=body_phase_profile(curves, taken[0][0]),
    )


def table_normal_albedo(body: LitBody, *, law: str | None = None) -> float | None:
    """The normal albedo the albedo table gives a body, or None when it is not a row of the table.

    Parameters:
        body: The body (its ``name``, ``shape_model``, and resolved photometry are read).
        law: The law that shades the body, or None for the body's own.

    Returns:
        The derived normal albedo, or None when the body is unnamed or not in the table.
        A mesh body is drawn with Lambert shading and takes the value derived under that law.
    """
    entry = body_albedo_row(body.name)
    if entry is None:
        return None
    return derive_normal_albedo(
        entry.quantity,
        entry.value,
        law=_shading_law(body, law),
        minnaert_k=body.photometry.minnaert_k,
    )


def _shading_law(body: LitBody, law: str | None) -> str:
    """The law that shades a body: the caller's, Lambert for a mesh, else the body's own.

    Parameters:
        body: The body (its ``shape_model`` and resolved law are read).
        law: The law the caller shades the body with, or None for the body's own.

    Returns:
        The law's name.
    """
    if law is not None:
        return law
    if body.effective_shape_model() == 'polyhedral_mesh':
        return 'lambert'
    return body.photometry.law


@lru_cache(maxsize=256)
def _disc_mean_of_law(
    law: str, phase_angle: float, minnaert_k: float, surge_amplitude: float, surge_width_deg: float
) -> float:
    """The mean over a sphere's projected disc of a law's shading, surge included.

    Parameters:
        law: One of :data:`~spindoctor.sim.scene.truth_body.PHOTOMETRIC_LAWS`.
        phase_angle: The phase angle, in radians.
        minnaert_k: The Minnaert exponent, read by ``law='minnaert'`` only.
        surge_amplitude: The opposition-surge amplitude.
        surge_width_deg: The opposition-surge width, in degrees of phase.

    Returns:
        The area-weighted mean of :func:`shade_surface` over the disc.
    """
    _, mu, cos_incidence, weight = disc_nodes(phase_angle)
    shaded = shade_surface(
        cos_incidence,
        mu,
        law=law,
        phase_angle=phase_angle,
        minnaert_k=minnaert_k,
        surge_amplitude=surge_amplitude,
        surge_width_deg=surge_width_deg,
    )
    return float(np.sum(weight * shaded))


#: The farthest that the drawing a disc mean is taken over may reach, in pixels of the grid
#: it is shaded on times its supersampling.  A body that reaches farther is drawn smaller,
#: at a reach of :data:`SCALED_DISC_MEAN_REACH_PX` with the supersampling that
#: :data:`SCALED_DISC_MEAN_ANTI_ALIASING` gives.  A resolved body has the same mean at any
#: size. That bounds the work of a fast preview and of a render of a large body.
MAX_DISC_MEAN_WORKING_REACH_PX = 512.0
SCALED_DISC_MEAN_REACH_PX = 256.0
SCALED_DISC_MEAN_ANTI_ALIASING = 0.34


class DiscMeanNotReproducibleError(Exception):
    """A body's disc mean cannot be taken as the render takes it.

    The render places the body where the mean cannot follow, or the caller lacks what the
    drawing needs.
    """


def table_phase_curve_albedo(
    body: LitBody,
    *,
    phase_angle: float,
    law: str | None = None,
    disc_mean: Callable[[], float] | None = None,
) -> float | None:
    """The normal albedo that gives a body its published phase curve at the scene's phase.

    The body's row of the albedo table carries the curve.  The albedo is the curve's
    disc-integrated reflectance at the scene's phase
    (:func:`~spindoctor.sim.shared.albedo.phase_curve_disc_reflectance`) divided by the mean
    over the projected disc of the body's law at that phase, surge included, so the disc has
    the curve's reflectance as a distant observer sees it.  A fully backlit disc (180 degrees
    of phase) is dark, and a smooth shading of it can hold small interpolated intensities that
    the division would amplify, so the phase decides before any mean is taken.  The caller uses
    the albedo derived from the table's value.

    Parameters:
        body: The body (its name, law, and surge are read).
        phase_angle: The scene's phase angle, in radians.
        law: The law that shades the body, or None for the body's own.
        disc_mean: A function that gives the mean over the body's own projected disc of
            its shading, or None for the mean over a sphere's disc.  It is called only for
            a body whose row has a phase curve.

    Returns:
        The normal albedo, or None when the body is not a row of the table, its row has
        no phase curve, the disc is fully backlit, its disc is dark, or its disc is so dark that
        the quotient overflows.
    """
    entry = body_albedo_row(body.name)
    if entry is None or entry.phase_curve is None or phase_angle >= math.pi:
        return None
    surge = body.opposition_surge
    mean = (
        _disc_mean_of_law(
            body.photometry.law if law is None else law,
            phase_angle,
            body.photometry.minnaert_k,
            0.0 if surge is None else value_or(surge.amplitude, 0.0),
            DEFAULT_SURGE_WIDTH_DEG
            if surge is None
            else value_or(surge.width_deg, DEFAULT_SURGE_WIDTH_DEG),
        )
        if disc_mean is None
        else disc_mean()
    )
    if mean <= 0.0:
        return None
    albedo = phase_curve_disc_reflectance(entry.phase_curve, phase_angle) / mean
    return albedo if math.isfinite(albedo) else None


def effective_normal_albedo(
    body: LitBody,
    *,
    phase_angle: float,
    law: str | None = None,
    disc_mean: Callable[[], float] | None = None,
) -> float:
    """The normal albedo a body renders with.

    This is the body's own ``normal_albedo``.  When the body leaves it out and is shaded by
    its own law, it is the coefficient given at the phase by the measured Minnaert curves
    chosen by :func:`resolve_body_photometry`.  Outside a curve's measured range that
    coefficient follows the body's phase profile (see
    :func:`~spindoctor.sim.shared.albedo.minnaert_curve_albedo`).  Otherwise it is the value
    given by :func:`table_phase_curve_albedo` to a body whose row has a phase curve, else the
    value derived from the albedo table by :func:`table_normal_albedo`, or 1 for a body that
    is not a row of the table.

    Parameters:
        body: The body (its resolved photometry is read).
        phase_angle: The scene's phase angle, in radians.
        law: The law that shades the body, or None for the body's own.
        disc_mean: A function that gives the mean over the body's projected disc of the
            surface as shaded, or None for the mean over a sphere's disc (see
            :func:`table_phase_curve_albedo`).

    Returns:
        The normal albedo.
    """
    if body.photometry.normal_albedo is not None:
        return body.photometry.normal_albedo
    curves, profile = body.photometry.curves, body.photometry.phase_profile
    if curves is not None and profile is not None and law in (None, body.photometry.law):
        return minnaert_curve_albedo(curves, phase_angle, profile=profile, name=body.name or '')
    table_albedo = table_phase_curve_albedo(
        body, phase_angle=phase_angle, law=law, disc_mean=disc_mean
    )
    if table_albedo is None:
        table_albedo = table_normal_albedo(body, law=law)
    return DEFAULT_NORMAL_ALBEDO if table_albedo is None else table_albedo


def surface_reflectance(
    body: LitBody,
    cos_incidence: NDArrayFloatType,
    cos_emission: NDArrayFloatType,
    *,
    phase_angle: float,
) -> NDArrayFloatType:
    """The I/F of points on a body's surface at one phase, as the renderer shades them.

    The points are shaded by the body's own law with its surge (Lambert for a mesh), and
    scaled by the normal albedo the body renders with at that phase
    (:func:`effective_normal_albedo`, with a sphere's disc mean).

    Parameters:
        body: The body (its resolved photometry, name, shape model, and surge are read).
        cos_incidence: The cosine of each point's incidence angle.
        cos_emission: The cosine of each point's emission angle.
        phase_angle: The points' phase angle, in radians.

    Returns:
        The I/F of each point, 0 on the night side and off the visible hemisphere.
    """
    law = _shading_law(body, None)
    surge = body.opposition_surge
    shaded = shade_surface(
        cos_incidence,
        cos_emission,
        law=law,
        phase_angle=phase_angle,
        minnaert_k=body.photometry.minnaert_k,
        surge_amplitude=0.0 if surge is None else value_or(surge.amplitude, 0.0),
        surge_width_deg=DEFAULT_SURGE_WIDTH_DEG
        if surge is None
        else value_or(surge.width_deg, DEFAULT_SURGE_WIDTH_DEG),
    )
    albedo = effective_normal_albedo(
        body, phase_angle=phase_angle, law=None if law == body.photometry.law else law
    )
    return np.asarray(shaded * albedo, dtype=np.float64)


def scale_by_normal_albedo(
    intensity: NDArrayFloatType,
    body: LitBody,
    *,
    phase_angle: float,
    law: str | None = None,
    disc_mean: Callable[[], float] | None = None,
) -> NDArrayFloatType:
    """A body's shaded surface scaled by its normal albedo.

    The normal albedo is :func:`effective_normal_albedo`'s.

    Parameters:
        intensity: The surface as the photometric law shades it, 1 where the surface
            is lit and viewed head-on at zero phase.  It is only read.
        body: The body (its ``normal_albedo`` is read).
        phase_angle: The scene's phase angle, in radians.
        law: The law that shaded the surface, or None for the body's own.
        disc_mean: A function that gives the mean over the body's projected disc of the
            surface as shaded, or None for the mean over a sphere's disc (see
            :func:`table_phase_curve_albedo`).

    Returns:
        ``intensity`` itself when the normal albedo is 1, so a body that leaves the key
        out and is not a row of the table renders bit for bit as an unscaled one; otherwise
        a new array.
    """
    normal_albedo = effective_normal_albedo(
        body, phase_angle=phase_angle, law=law, disc_mean=disc_mean
    )
    if normal_albedo == 1.0:
        return intensity
    return np.asarray(intensity * normal_albedo, dtype=np.float64)
