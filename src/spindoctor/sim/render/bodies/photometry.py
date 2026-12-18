"""Photometric surface-scattering laws for the image-side body renderer.

The renderer shades body discs with a scene-selected law --
Lambert, Lommel-Seeliger, Minnaert(k), or a lunar-Lambert blend -- plus an
optional opposition-surge factor.  A body that leaves the law out shades with
:data:`~spindoctor.sim.scene.truth_body.DEFAULT_PHOTOMETRIC_LAW`, lunar-Lambert with
McEwen's blend.  Real Cassini frames of Saturn's icy moons follow that law: over 27
discs at phases from 1.5 to 136 degrees, the blend fitted to each real disc differs from
McEwen's curve by an rms of 0.15 and a mean under 0.001, and the law reproduces both the
brightness across the disc and the position of the limb's brightness gradient peak.  A
Lambert disc is too dark toward the sunlit limb at low phase: on discs under 100 px
across below 60 degrees, its gradient peak sits 0.53 px inside the silhouette, where the
real limbs' sits 0.06 px inside and the default law's 0.01 px.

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
hemisphere renders black, as does the far hemisphere.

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

A row of the table may instead carry a measured Minnaert curve: one exponent and a
coefficient for each phase bin.  A body whose row does leaves its law out and draws with
that Minnaert law (:func:`body_law`), and a body that also leaves ``normal_albedo`` out
takes the curve's coefficient at the scene's phase as its normal albedo
(:func:`table_minnaert_albedo`).  The measurement covers a range of phase.  A disc drawn at
a phase outside it is refused, with a message that names the phase and the measured range.

:func:`body_surface` gives a body's surface as the light it sends in any direction, with which
a ring system's planet lights its rings: the body's own law and exponent, and the normal
albedo and surge factor that the functions above give it at each phase of a table.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import cast

import numpy as np

from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.fields import body_albedo_row, value_or
from spindoctor.sim.scene.truth_body import (
    DEFAULT_MINNAERT_K,
    DEFAULT_NORMAL_ALBEDO,
    DEFAULT_PHOTOMETRIC_LAW,
    DEFAULT_SURGE_WIDTH_DEG,
    PHOTOMETRIC_LAWS,
    Body,
)
from spindoctor.sim.shared.albedo import (
    MINNAERT_CEILING,
    UnmeasuredPhaseError,
    derive_normal_albedo,
    disc_nodes,
    minnaert_curve_albedo,
    phase_curve_disc_reflectance,
)
from spindoctor.sim.shared.inplace import result_array, ufunc_result
from spindoctor.sim.shared.lighting import illumination_vector
from spindoctor.support.types import NDArrayFloatType

__all__ = [
    'SURFACE_PHASE_STEP_DEG',
    'SurfaceReflectance',
    'body_law',
    'body_surface',
    'effective_normal_albedo',
    'incidence_cosines',
    'lunar_lambert_blend',
    'scale_by_normal_albedo',
    'shade_surface',
    'surge_factor',
    'table_minnaert_albedo',
    'table_normal_albedo',
    'table_phase_curve_albedo',
]

# McEwen (1991) lunar-Lambert blend coefficients (phase in degrees).
_LL_A = -0.019
_LL_B = 2.42e-4
_LL_C = -1.46e-6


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
        return cast(NDArrayFloatType, normal_v * illum_v + normal_u * illum_u + normal_z * illum_z)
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
    return cast(NDArrayFloatType, np.nan_to_num(value, copy=False, nan=0.0))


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


def body_law(body: Body) -> tuple[str, float]:
    """The photometric law and Minnaert exponent a body is drawn with.

    A key the body states is used.  A key it leaves out is taken from the body's row of the
    albedo table when the row carries a measured Minnaert curve (the law is ``minnaert`` and the
    exponent is the curve's), else from the declared defaults.

    Parameters:
        body: The body (its ``name``, ``photometric_law``, and ``minnaert_k`` are read).

    Returns:
        The law's name and the Minnaert exponent, which only the Minnaert law reads.
    """
    entry = body_albedo_row(body.name)
    curve = None if entry is None else entry.minnaert_curve
    if curve is None:
        return (
            value_or(body.photometric_law, DEFAULT_PHOTOMETRIC_LAW),
            value_or(body.minnaert_k, DEFAULT_MINNAERT_K),
        )
    return (
        value_or(body.photometric_law, 'minnaert'),
        value_or(body.minnaert_k, curve.minnaert_k),
    )


def table_normal_albedo(body: Body) -> float | None:
    """The normal albedo the albedo table gives a body, or None when it is not a row of the table.

    Parameters:
        body: The body (its ``name``, ``shape_model``, ``photometric_law``, and
            ``minnaert_k`` are read).

    Returns:
        The derived normal albedo, or None when the body is unnamed or not in the table.
        A mesh body is drawn with Lambert shading and takes the value derived under that law.
    """
    entry = body_albedo_row(body.name)
    if entry is None:
        return None
    law, minnaert_k = body_law(body)
    return derive_normal_albedo(
        entry.quantity,
        entry.value,
        law='lambert' if body.effective_shape_model() == 'polyhedral_mesh' else law,
        minnaert_k=minnaert_k,
    )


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
    body: Body,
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
    body_law_name, minnaert_k = body_law(body)
    mean = (
        _disc_mean_of_law(
            body_law_name if law is None else law,
            phase_angle,
            minnaert_k,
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


def table_minnaert_albedo(
    body: Body, *, phase_angle: float, law: str | None = None
) -> float | None:
    """The normal albedo that a measured Minnaert curve gives a body at the scene's phase.

    The body's row of the albedo table carries the curve.  It applies to a body drawn with the
    curve's own law, the Minnaert law with the curve's exponent, because the coefficients were
    fitted with that exponent held fixed.

    Parameters:
        body: The body (its name, law, and exponent are read).
        phase_angle: The scene's phase angle, in radians.
        law: The law that shades the body, or None for the body's own.

    Returns:
        The coefficient of the curve at the phase, or None when the body is not a row of the
        table, its row has no Minnaert curve, or the body is drawn with another law or exponent.

    Raises:
        SimSceneValidationError: If the phase is outside the range that the curve's frames
            cover.
    """
    entry = body_albedo_row(body.name)
    curve = None if entry is None else entry.minnaert_curve
    if entry is None or curve is None:
        return None
    body_law_name, minnaert_k = body_law(body)
    if (body_law_name if law is None else law) != 'minnaert' or minnaert_k != curve.minnaert_k:
        return None
    try:
        return minnaert_curve_albedo(curve, phase_angle, name=body.name or '')
    except UnmeasuredPhaseError as error:
        raise SimSceneValidationError(str(error)) from error


def effective_normal_albedo(
    body: Body,
    *,
    phase_angle: float,
    law: str | None = None,
    disc_mean: Callable[[], float] | None = None,
) -> float:
    """The normal albedo a body renders with.

    This is the body's own ``normal_albedo``.  When the body leaves it out, it is the value
    :func:`table_phase_curve_albedo` gives a body whose row has a phase curve, the value
    :func:`table_minnaert_albedo` gives a body whose row has a measured Minnaert curve, else
    the value :func:`table_normal_albedo` derives from the albedo table, or 1 for a body that is
    not a row of the table.

    Parameters:
        body: The body (its ``normal_albedo`` is read).
        phase_angle: The scene's phase angle, in radians.
        law: The law that shades the body, or None for the body's own.
        disc_mean: A function that gives the mean over the body's projected disc of the
            surface as shaded, or None for the mean over a sphere's disc (see
            :func:`table_phase_curve_albedo`).

    Returns:
        The normal albedo.

    Raises:
        SimSceneValidationError: If the body's row has a measured Minnaert curve that does
            not cover the scene's phase.
    """
    if body.normal_albedo is not None:
        return body.normal_albedo
    table_albedo = table_phase_curve_albedo(
        body, phase_angle=phase_angle, law=law, disc_mean=disc_mean
    )
    if table_albedo is None:
        table_albedo = table_minnaert_albedo(body, phase_angle=phase_angle, law=law)
    if table_albedo is None:
        table_albedo = table_normal_albedo(body)
    return DEFAULT_NORMAL_ALBEDO if table_albedo is None else table_albedo


def scale_by_normal_albedo(
    intensity: NDArrayFloatType,
    body: Body,
    *,
    phase_angle: float,
    law: str | None = None,
    disc_mean: Callable[[], float] | None = None,
) -> NDArrayFloatType:
    """A body's shaded surface scaled by its normal albedo.

    The normal albedo is the body's own ``normal_albedo``.  When the body leaves it out, it
    is the value :func:`table_phase_curve_albedo` gives a body whose row has a phase curve, the
    value :func:`table_minnaert_albedo` gives a body whose row has a measured Minnaert curve,
    else the value :func:`table_normal_albedo` derives from the albedo table, or 1 for a body
    that is not a row of the table (see :func:`effective_normal_albedo`).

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


#: The spacing, in degrees of phase, of the table in which :func:`body_surface` gives a
#: body's coefficient.  A measured Minnaert curve is linear between its bins' centers, which lie on
#: quarter degrees, and the table is linear between its own nodes, so between those of its
#: nodes that a bin's center does not fall on it departs from the curve by at most an eighth of
#: a degree times the change of slope there: under 0.003 in the coefficient on Saturn's curve.
SURFACE_PHASE_STEP_DEG = 0.5


@dataclass(frozen=True)
class SurfaceReflectance:
    """A body's surface I/F toward any direction: its law, and its coefficient at each phase.

    The I/F at a surface point is the coefficient at the point's own phase times the law's
    value, :func:`shade_surface` without its surge, at the point's incidence and emission
    cosines.  The coefficient is the body's normal albedo times its opposition-surge factor.
    The lunar-Lambert law's blend is read at the point's phase too.

    Parameters:
        law: One of :data:`~spindoctor.sim.scene.truth_body.PHOTOMETRIC_LAWS`.
        minnaert_k: The Minnaert exponent, read by ``law='minnaert'`` only.
        phase_deg: The phases of the table, in degrees, increasing from 0 to 180.
        coefficient: The coefficient at each phase of the table.
        blend: The lunar-Lambert blend at each phase of the table, read by
            ``law='lunar_lambert'`` only.
    """

    law: str
    minnaert_k: float
    phase_deg: tuple[float, ...]
    coefficient: tuple[float, ...]
    blend: tuple[float, ...]

    @classmethod
    def uniform(
        cls, albedo: float, *, law: str = 'lambert', minnaert_k: float = DEFAULT_MINNAERT_K
    ) -> 'SurfaceReflectance':
        """A surface of one normal albedo at every phase, without a surge.

        Parameters:
            albedo: The normal albedo.
            law: The law, any but ``lunar_lambert``, whose blend depends on the phase.
            minnaert_k: The Minnaert exponent, read by ``law='minnaert'`` only.

        Returns:
            The surface.

        Raises:
            ValueError: If the law is ``lunar_lambert``.
        """
        if law == 'lunar_lambert':
            raise ValueError('a lunar-Lambert surface has a blend that depends on the phase')
        return cls(
            law=law,
            minnaert_k=minnaert_k,
            phase_deg=(0.0, 180.0),
            coefficient=(albedo, albedo),
            blend=(0.0, 0.0),
        )

    @property
    def reflects(self) -> bool:
        """Whether the surface reflects any light at some phase."""
        return max(self.coefficient) > 0.0

    def reflectance(
        self,
        cos_incidence: NDArrayFloatType,
        cos_emission: NDArrayFloatType,
        phase_angle: NDArrayFloatType,
    ) -> NDArrayFloatType:
        """The surface's I/F at points of given incidence, emission, and phase.

        Parameters:
            cos_incidence: ``mu0`` at each point (negative values are night side).
            cos_emission: ``mu`` at each point; > 0 marks a point that faces the direction.
            phase_angle: The phase angle at each point, in radians.

        Returns:
            The I/F at each point, 0 on the night side and where the surface faces away.
        """
        phase_deg = np.degrees(np.abs(phase_angle))
        coefficient = np.interp(phase_deg, self.phase_deg, self.coefficient)
        if self.law != 'lunar_lambert':
            shaded = shade_surface(
                cos_incidence, cos_emission, law=self.law, minnaert_k=self.minnaert_k
            )
            return cast(NDArrayFloatType, coefficient * shaded)
        blend = np.interp(phase_deg, self.phase_deg, self.blend)
        seeliger = shade_surface(cos_incidence, cos_emission, law='lommel_seeliger')
        lambert = shade_surface(cos_incidence, cos_emission, law='lambert')
        return cast(NDArrayFloatType, coefficient * (blend * seeliger + (1.0 - blend) * lambert))


def body_surface(body: Body) -> SurfaceReflectance:
    """A body's surface as the light it sends in any direction, as its disc is drawn.

    The law and exponent are :func:`body_law`'s, Lambert for a mesh body as the mesh renderer
    draws it.  The coefficient at each phase of the table is
    :func:`effective_normal_albedo`'s at that phase, with the mean over a sphere's disc for a
    row with a phase curve, times :func:`surge_factor`'s.  A scene that states the body's
    ``normal_albedo``, law, or exponent therefore has them here.

    A measured Minnaert curve has no coefficient outside its measured range.  There the
    table holds the coefficient at the nearest phase it has, since a point from which the
    planet lights its rings at such a phase lies within 20 degrees of grazing both to the
    Sun and to the ring point (the phase is at most the sum of the incidence and the
    emission).  Such points send 0.13% of the planetshine of the scene
    ``saturn_rings_wac``, all of it to the 1.2% of its ring pixels beside the planet's
    shadow, and none of the planetshine of ``keeler_gap_unlit_ansa``.

    Parameters:
        body: The body.

    Returns:
        The body's surface.
    """
    law, minnaert_k = body_law(body)
    if body.effective_shape_model() == 'polyhedral_mesh':
        law = 'lambert'
    surge = body.opposition_surge
    amplitude = 0.0 if surge is None else value_or(surge.amplitude, 0.0)
    width_deg = (
        DEFAULT_SURGE_WIDTH_DEG
        if surge is None
        else value_or(surge.width_deg, DEFAULT_SURGE_WIDTH_DEG)
    )
    phase_deg = np.linspace(0.0, 180.0, round(180.0 / SURFACE_PHASE_STEP_DEG) + 1)
    coefficient = np.full(phase_deg.shape, np.nan)
    for index, degrees in enumerate(phase_deg):
        phase = math.radians(degrees)
        try:
            albedo = effective_normal_albedo(body, phase_angle=phase, law=law)
        except SimSceneValidationError:
            continue
        coefficient[index] = albedo * surge_factor(phase, amplitude=amplitude, width_deg=width_deg)
    measured = np.isfinite(coefficient)
    coefficient = np.interp(phase_deg, phase_deg[measured], coefficient[measured])
    return SurfaceReflectance(
        law=law,
        minnaert_k=minnaert_k,
        phase_deg=tuple(float(value) for value in phase_deg),
        coefficient=tuple(float(value) for value in coefficient),
        blend=tuple(lunar_lambert_blend(math.radians(degrees)) for degrees in phase_deg),
    )
