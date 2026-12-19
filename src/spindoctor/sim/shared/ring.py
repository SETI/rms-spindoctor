"""Shared ring-edge geometry for the simulator's two sides.

The image-side ring-system renderer (``spindoctor.sim.render.rings.render``)
and the production ring model, which reads the scene's catalog through the
observation, must place a feature
edge at the same positions: the same true-anomaly convention,
the same pericenter precession, the same m-mode form, and
the same pixel-center rasterization.  With shared conventions the planted
scene error is the only error in a recovery measurement.  The one exception is an edge
wave.  The scene's catalog leaves it out and the production model predicts the sharp
edge, while the renderer draws the wave.

The projection between the ring plane and the image lives in
:mod:`spindoctor.sim.shared.ring_projection`, which also defines the ring-plane frame:
``lam`` is ring-plane longitude measured from the ascending node, in the ring plane,
increasing counterclockwise viewed from the north, and every orbital angle (pericenter
longitudes and the like) lives in this frame.

Radial lengths are unit-agnostic: every function works in whatever radial
unit its caller uses, consistently.  Scene values are ring-plane pixels (the
``_px`` keys: a distance in the ring plane in detector pixels, radial or along
the orbit, which projects to that many image pixels along the line of nodes
and is foreshortened by ``sin(B)`` across it).  The one ``_px`` exception, a
moonlet's ``radius_px``, is a radius on the sky in image pixels, and nothing
here reads it.  A length that the scene gives in km (a ``_km`` key) is divided by the
ring system's ``km_per_pixel`` as the orbit is built (:func:`ring_orbit`), so it
reaches the functions here in ring-plane pixels too.  The renderer scales the
ring-plane values by its oversampling factor onto the render grid
(:meth:`RingOrbit.scaled`) and the navigator-side model uses them unscaled.
Angles are degrees, except the radian longitudes ``lam`` and the edge wave's
damping.

Every function takes explicit geometry arguments; the only part of a scene
read here is a feature's typed ``orbit`` block (via :func:`ring_orbit`), which is
an idealized block both sides are entitled to, so no truth-side information can
cross the information boundary here (see ``spindoctor.sim.scene``).  The renderer
applies its planted ``orbit_error`` truth values on its own side, before calling in.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, cast

import numpy as np

from spindoctor.sim.scene.fields import value_or
from spindoctor.sim.shared.inplace import result_array, ufunc_result
from spindoctor.support.types import NDArrayFloatType

if TYPE_CHECKING:  # pragma: no cover - typing-only import
    from spindoctor.sim.scene.idealized_ring_orbit import RingFeatureOrbit

__all__ = [
    'RingEdgeWave',
    'RingInclinationMode',
    'RingKink',
    'RingOrbit',
    'RingOrbitMode',
    'compute_antialiasing_shade',
    'compute_edge_radii_array',
    'compute_edge_radius_at_angle',
    'compute_edge_wave_dr',
    'compute_orbit_heights',
    'compute_orbit_radii',
    'longitude_sigma',
    'orbit_radial_bounds',
    'ring_length_px',
    'ring_orbit',
]

# The full width at half maximum of a Gaussian, in standard deviations.
_FWHM_PER_SIGMA = 2.0 * math.sqrt(2.0 * math.log(2.0))


def longitude_sigma(fwhm_deg: float) -> float:
    """The standard deviation, in radians, of a longitude Gaussian of a given FWHM.

    Parameters:
        fwhm_deg: The full width at half maximum, in degrees.

    Returns:
        The standard deviation in radians; 0 when the width is so small that it underflows.
    """
    return math.radians(float(fwhm_deg)) / _FWHM_PER_SIGMA


def _edge_eccentricity(*, a: float, ae: float) -> float:
    """Eccentricity of a mode 1 ring edge, validated against the ellipse limit.

    Parameters:
        a: Semimajor axis, in the caller's radial unit.
        ae: Eccentricity times semimajor axis, in the same unit.

    Returns:
        The eccentricity ``ae / a`` (0.0 when ``a`` is not positive).

    Raises:
        ValueError: If the eccentricity is 1 or more, which does not describe
            a closed elliptical edge.
    """
    e = ae / a if a > 0 else 0.0
    if e >= 1.0:
        raise ValueError(
            f'Ring edge eccentricity e = ae/a = {ae}/{a} = {e} is physically '
            f'impossible; a closed elliptical edge requires e < 1'
        )
    return e


def compute_edge_radius_at_angle(
    angle: float,
    *,
    a: float,
    ae: float,
    long_peri: float,
    rate_peri: float,
    epoch: float,
    time: float,
) -> float:
    """Compute edge radius at a specific angle using mode 1 parameters.

    Parameters:
        angle: Ring-plane longitude from the ascending node, in radians.
        a: Semimajor axis, in the caller's radial unit.
        ae: Eccentricity times semimajor axis, in the same unit.
        long_peri: Longitude of pericenter in degrees.
        rate_peri: Rate of precession in degrees/day.
        epoch: Epoch time (TDB seconds).
        time: Current time (TDB seconds).

    Returns:
        Edge radius at the given angle, in the unit of ``a``.

    Raises:
        ValueError: If ``ae / a`` is an eccentricity of 1 or more, which does
            not describe a closed elliptical edge.
    """
    # Compute current longitude of pericenter
    days_since_epoch = (time - epoch) / 86400.0
    current_long_peri = math.radians(long_peri + rate_peri * days_since_epoch)

    # Compute true anomaly (angle relative to pericenter)
    true_anomaly = angle - current_long_peri

    # Compute radius using elliptical orbit equation
    e = _edge_eccentricity(a=a, ae=ae)
    r = a * (1.0 - e * e) / (1.0 + e * math.cos(true_anomaly))

    return r


def compute_edge_radii_array(
    angles: NDArrayFloatType,
    *,
    a: float,
    ae: float,
    long_peri: float,
    rate_peri: float,
    epoch: float,
    time: float,
) -> NDArrayFloatType:
    """Compute edge radii array for all angles using mode 1 parameters.

    Parameters:
        angles: Ring-plane longitudes from the ascending node, in radians.
        a: Semimajor axis, in the caller's radial unit.
        ae: Eccentricity times semimajor axis, in the same unit.
        long_peri: Longitude of pericenter in degrees.
        rate_peri: Rate of precession in degrees/day.
        epoch: Epoch time (TDB seconds).
        time: Current time (TDB seconds).

    Returns:
        Array of edge radii at the given angles, in the unit of ``a``.

    Raises:
        ValueError: If ``ae / a`` is an eccentricity of 1 or more, which does
            not describe a closed elliptical edge.
    """
    return ufunc_result(
        _edge_radii(
            angles, a=a, ae=ae, long_peri=long_peri, rate_peri=rate_peri, epoch=epoch, time=time
        )
    )


def _edge_radii(
    angles: NDArrayFloatType,
    *,
    a: float,
    ae: float,
    long_peri: float,
    rate_peri: float,
    epoch: float,
    time: float,
) -> NDArrayFloatType:
    """:func:`compute_edge_radii_array`'s radii as an array, a 0-d one for a scalar.

    Parameters:
        angles: Ring-plane longitudes from the ascending node, in radians.
        a: Semimajor axis, in the caller's radial unit.
        ae: Eccentricity times semimajor axis, in the same unit.
        long_peri: Longitude of pericenter in degrees.
        rate_peri: Rate of precession in degrees/day.
        epoch: Epoch time (TDB seconds).
        time: Current time (TDB seconds).

    Returns:
        The edge radii, in an array this call allocated.

    Raises:
        ValueError: If ``ae / a`` is an eccentricity of 1 or more.
    """
    # Compute current longitude of pericenter
    days_since_epoch = (time - epoch) / 86400.0
    current_long_peri = math.radians(long_peri + rate_peri * days_since_epoch)

    # Compute radius using elliptical orbit equation: r = a(1 - e^2) / (1 + e*cos(v))
    # where e = ae / a and v is the true anomaly (angle relative to pericenter).
    e = _edge_eccentricity(a=a, ae=ae)
    # One array carries every step in place: the renderer evaluates this over most of
    # an oversampled frame, where each fresh temporary costs more than its arithmetic.
    # Each step is the same IEEE operation the closed form names, so the radii are
    # unchanged to the last bit.
    r = np.subtract(angles, current_long_peri, out=result_array(angles))
    np.cos(r, out=r)
    r *= e
    r += 1.0
    np.divide(a * (1.0 - e * e), r, out=r)
    return r


@dataclass(frozen=True)
class RingOrbitMode:
    """One radial mode of a ring-feature orbit, on top of the base ellipse.

    The mode perturbs the edge radius by ``-amp * cos(m * (lam - peri(t)))``
    with ``lam`` the ring-plane longitude from the ascending node, so for a
    pure m-mode on a circular base orbit ``r(lam) = a - amp * cos(m * (lam -
    peri))`` exactly (the normative closed form).  A breathing mode (``m = 0``)
    perturbs it by ``-amp * cos(peri(t))`` at every longitude.  ``peri(t)`` is
    ``peri + speed * days``, the days counted from the ring epoch, so the
    pattern turns at ``speed``.  These are the forms of the production ring
    model's radial modes, where the pericenter is the radial minimum.  ``amp``
    is in the same radial units as the semimajor axis; ``peri`` is the
    longitude of one of the mode's ``abs(m)`` pericenters in degrees, in the
    ring-plane frame (the sky node angle never enters the orbit model).  The
    scene keys are ``amp_px`` or ``amp_km``, ``peri_deg``, and
    ``pattern_speed_deg_per_day``.

    Parameters:
        m: Mode number: any integer, 0 for a breathing mode.
        amp: Radial amplitude in the orbit's radial units.
        peri: Pericenter longitude at the ring epoch, in degrees (ring-plane frame).
        speed: Pattern speed, in degrees per day.
    """

    m: int
    amp: float
    peri: float
    speed: float = 0.0


@dataclass(frozen=True)
class RingInclinationMode:
    """One inclination mode of a ring-feature orbit: a vertical warp of the edge.

    The edge's height above the ring plane is ``amp * sin(m * (lam - node(t)))``
    with ``node(t) = node + speed * days``; at ``m = 1`` the edge is tilted as a
    whole.  The scene keys are ``amp_px`` or ``amp_km``, ``node_deg``, and
    ``pattern_speed_deg_per_day``.

    Parameters:
        m: Mode number, 1 or greater.
        amp: Vertical amplitude in the orbit's radial units.
        node: Ascending node longitude at the ring epoch, in degrees (ring-plane frame).
        speed: Pattern speed, in degrees per day.
    """

    m: int
    amp: float
    node: float
    speed: float = 0.0


@dataclass(frozen=True)
class RingEdgeWave:
    """A satellite edge wave (Daphnis/Pan-style) on a ring-feature orbit.

    The radial perturbation is
    ``dr(lam) = amp * exp(-(lam - lam0) / damp) *
    sin(2 * pi * (lam - lam0) * a / wavelength)``
    evaluated ONLY downstream of ``lam0``: the longitude difference is taken
    modulo 2*pi into [0, 2*pi), so the exponential argument is never
    negative.  The clamp is load-bearing, not cosmetic -- the exponential
    grows without bound if evaluated for ``lam < lam0`` -- and the modular
    form is chosen because rings are periodic and the wave physically wraps
    the full turn: immediately upstream of ``lam0`` it carries a wrap-seam
    residual of ``amp * exp(-2*pi/damp)`` of its launch amplitude.  The
    scene keys are ``amp_px``, ``wavelength_px``, ``edge_wave_damping_deg``,
    and ``lam0_deg``; the scene gives the damping in degrees, the renderer
    holds it in radians, and the validator caps ``edge_wave_damping_deg`` at
    ``360 / pi`` (about 114.59 degrees, 2 radians), bounding that residual at
    ``exp(-pi)``, about 4.3% of ``amp``.

    Parameters:
        amp: Radial amplitude in the orbit's radial units.
        wavelength: Azimuthal wavelength as an arc length, in the orbit's
            radial units (the sine argument is arc length over wavelength).
        damp: Azimuthal damping constant in RADIANS of downstream longitude
            (converted from the scene's ``edge_wave_damping_deg``).
        lam0: Launch longitude in degrees (ring-plane frame; the perturbing
            moon's longitude).
    """

    amp: float
    wavelength: float
    damp: float
    lam0: float


@dataclass(frozen=True)
class RingKink:
    """A Gaussian radial displacement of an orbit's edge at one longitude.

    The edge moves by ``amp * exp(-0.5 * (dlam / sigma) ** 2)``, where ``dlam`` is the
    longitude difference from ``lam``, wrapped into [-pi, pi).  Only the image side sets
    kinks, as with the inclination modes; the navigator side never does.

    Parameters:
        lam: The longitude of the center, in radians (ring-plane frame).
        sigma: The Gaussian's standard deviation in longitude, in radians.
        amp: The radial displacement at the center, in the orbit's radial units.
    """

    lam: float
    sigma: float
    amp: float


@dataclass(frozen=True)
class RingOrbit:
    """A ring feature's full orbit model: mode-1 ellipse plus perturbations.

    This is the shared parsed form of the idealized per-feature ``orbit``
    scene mapping: the image-side renderer draws through it (after applying
    its planted orbit error on its own side) and the navigator-side model
    predicts through the scene's catalog.  The catalog carries the base orbit and the
    radial and inclination modes of the same block but not its ``edge_wave``.  Both sides
    place an edge at the same position except for an edge wave. Only the renderer
    draws it.  The radial fields hold the scene's
    ring-plane pixels (``a_px``, ``ae_px``), or render-grid pixels after
    :meth:`scaled`.

    Parameters:
        a: Semimajor axis, in the orbit's radial unit.
        ae: Eccentricity times semimajor axis, same unit.
        long_peri: Mode-1 pericenter longitude in degrees (ring-plane frame).
        rate_peri: Mode-1 pericenter precession rate in degrees/day.
        modes: The radial modes.
        edge_wave: The satellite edge wave, or None.
        inclination_modes: The inclination modes, which give the edge a height.
        height_to_radius: The in-plane radial shift that one unit of height shows as,
            per unit of ``sin(lam)``, or 0 to leave out that term.  Each of this and
            ``height_per_radius`` disables only its own term, so both must be 0 to
            leave the heights out of the radii.  The image side sets it and
            ``height_per_radius`` from the view
            (:meth:`~spindoctor.sim.shared.ring_projection.RingProjection.height_shift`);
            the navigator side leaves both 0, as the production ring model leaves
            inclination modes out.
        height_per_radius: The further radial shift per unit of height and of the
            edge's radius, which a perspective view adds, in inverse radial units.
        kinks: Localized radial displacements of the edge.  The image side sets them from
            the feature's planted structure, and the navigator side leaves them empty.
    """

    a: float
    ae: float
    long_peri: float
    rate_peri: float
    modes: tuple[RingOrbitMode, ...] = ()
    edge_wave: RingEdgeWave | None = None
    inclination_modes: tuple[RingInclinationMode, ...] = ()
    height_to_radius: float = 0.0
    height_per_radius: float = field(default=0.0, kw_only=True)
    kinks: tuple[RingKink, ...] = field(default=(), kw_only=True)

    def widened(self, dr: float) -> RingOrbit:
        """The same orbit shape displaced outward by ``dr`` radial units.

        A feature's outer edge is its inner-edge orbit widened by the radial
        width: the ellipse grows by ``dr`` while every perturbation keeps its
        amplitude and phase, so the band has constant radial width.

        Parameters:
            dr: Radial displacement in the orbit's radial units.

        Returns:
            The widened orbit.
        """
        return replace(self, a=self.a + dr)

    def scaled(self, factor: float) -> RingOrbit:
        """The orbit with every radial quantity scaled by ``factor``.

        Used to move a detector-pixel scene orbit onto a render grid finer than the
        detector: radii and radial amplitudes scale; angles, rates, and the
        (angular) edge-wave damping do not, and the shift per unit of height and of
        radius scales inversely.

        Parameters:
            factor: The radial scale factor, the render grid's factor.

        Returns:
            The scaled orbit.
        """
        return replace(
            self,
            a=self.a * factor,
            ae=self.ae * factor,
            modes=tuple(replace(m, amp=m.amp * factor) for m in self.modes),
            inclination_modes=tuple(replace(m, amp=m.amp * factor) for m in self.inclination_modes),
            kinks=tuple(replace(k, amp=k.amp * factor) for k in self.kinks),
            height_per_radius=self.height_per_radius / factor,
            edge_wave=(
                None
                if self.edge_wave is None
                else replace(
                    self.edge_wave,
                    amp=self.edge_wave.amp * factor,
                    wavelength=self.edge_wave.wavelength * factor,
                )
            ),
        )


def ring_length_px(px: float | None, km: float | None, *, km_per_pixel: float) -> float | None:
    """A ring-plane length in ring-plane pixels, from whichever of its two keys is set.

    A ring-plane length key has a pixel form and, for the keys that a catalog supplies, a km
    form; a block sets at most one of the two.  A km value is turned into ring-plane
    pixels by the ring system's scale.

    Parameters:
        px: The length's ``_px`` key, or None.
        km: The length's ``_km`` key, or None.
        km_per_pixel: The ring system's scale, in km per ring-plane pixel.

    Returns:
        ``px`` when it is set, else ``km / km_per_pixel`` when ``km`` is set, else None.
    """
    if px is not None:
        return float(px)
    if km is not None:
        return float(km) / km_per_pixel
    return None


def ring_orbit(orbit: RingFeatureOrbit, *, km_per_pixel: float) -> RingOrbit:
    """Build a RingOrbit from a feature's typed ``orbit`` block.

    This is the single interpretation of the idealized orbit block, shared by
    the image-side renderer and the scene's catalog writer so both sides apply
    the same defaults to the same catalog values.  The catalog writer publishes the
    orbit and its modes and leaves out the block's ``edge_wave``.  An optional key that the block
    leaves out takes its default, and a length given in km is turned into
    ring-plane pixels by the ring system's scale.

    Parameters:
        orbit: The ``ring_system.features[].orbit`` block.
        km_per_pixel: The ring system's scale, in km per ring-plane pixel.

    Returns:
        The orbit, its radial fields in ring-plane pixels.
    """

    def length(px: float | None, km: float | None) -> float:
        """A length of the block in ring-plane pixels; 0 when both keys are unset."""
        return value_or(ring_length_px(px, km, km_per_pixel=km_per_pixel), 0.0)

    modes = tuple(
        RingOrbitMode(
            m=int(mode.m),
            amp=length(mode.amp_px, mode.amp_km),
            peri=float(value_or(mode.peri_deg, 0.0)),
            speed=float(value_or(mode.pattern_speed_deg_per_day, 0.0)),
        )
        for mode in orbit.modes or ()
    )
    inclination_modes = tuple(
        RingInclinationMode(
            m=int(value_or(mode.m, 1)),
            amp=length(mode.amp_px, mode.amp_km),
            node=float(value_or(mode.node_deg, 0.0)),
            speed=float(value_or(mode.pattern_speed_deg_per_day, 0.0)),
        )
        for mode in orbit.inclination_modes or ()
    )
    wave = orbit.edge_wave
    edge_wave = (
        None
        if wave is None
        else RingEdgeWave(
            amp=float(value_or(wave.amp_px, 0.0)),
            wavelength=float(wave.wavelength_px),
            damp=math.radians(float(wave.edge_wave_damping_deg)),
            lam0=float(value_or(wave.lam0_deg, 0.0)),
        )
    )
    return RingOrbit(
        a=length(orbit.a_px, orbit.a_km),
        ae=length(orbit.ae_px, orbit.ae_km),
        long_peri=float(value_or(orbit.long_peri_deg, 0.0)),
        rate_peri=float(value_or(orbit.rate_peri_deg_per_day, 0.0)),
        modes=modes,
        edge_wave=edge_wave,
        inclination_modes=inclination_modes,
    )


def _turned(angle_deg: float, speed: float, *, epoch: float, time: float) -> float:
    """A pattern's longitude, in radians, after turning at ``speed`` from the epoch.

    Parameters:
        angle_deg: The longitude at the epoch, in degrees.
        speed: The pattern speed, in degrees per day.
        epoch: Ring epoch (TDB seconds).
        time: Scene time (TDB seconds).

    Returns:
        The longitude at ``time``; ``angle_deg`` in radians when ``speed`` is 0.
    """
    if speed == 0.0:
        return math.radians(angle_deg)
    return math.radians(angle_deg + speed * (time - epoch) / 86400.0)


def compute_orbit_heights(
    lam: NDArrayFloatType,
    orbit: RingOrbit,
    *,
    epoch: float,
    time: float,
) -> NDArrayFloatType:
    """Heights of an orbit's edge above the ring plane at longitudes ``lam``.

    The sum over the inclination modes of ``amp * sin(m * (lam - node(t)))``.

    Parameters:
        lam: Ring-plane longitudes from the ascending node, in radians.
        orbit: The parsed orbit model.
        epoch: Ring epoch (TDB seconds).
        time: Scene time (TDB seconds).

    Returns:
        Heights at each longitude, in the orbit's radial units, positive north.
    """
    z = np.zeros(np.shape(lam), dtype=np.float64)
    for mode in orbit.inclination_modes:
        node = _turned(mode.node, mode.speed, epoch=epoch, time=time)
        z += mode.amp * np.sin(mode.m * (lam - node))
    return z


def compute_orbit_radii(
    lam: NDArrayFloatType,
    orbit: RingOrbit,
    *,
    epoch: float,
    time: float,
) -> NDArrayFloatType:
    """Edge radii of a full orbit model at ring-plane longitudes ``lam``.

    The mode-1 precessing ellipse (exact conic form) minus each radial
    mode's ``amp * cos(m * (lam - peri(t)))`` (``amp * cos(peri(t))`` for a
    breathing mode), plus the edge wave's downstream perturbation when the
    orbit carries one, plus each kink's Gaussian displacement, plus
    ``z * (height_to_radius * sin(lam) +
    height_per_radius * r)`` for the edge's height ``z`` and the radius ``r`` before
    that term, when either coefficient is not 0.  All longitudes
    -- ``lam``, the pericenters, the nodes, the wave's launch longitude --
    live in the ring-plane frame measured from the ascending node; the sky
    node angle enters only the final projection, never here.

    Parameters:
        lam: Ring-plane longitudes from the ascending node, in radians.
        orbit: The parsed orbit model.
        epoch: Ring epoch (TDB seconds) for mode-1 precession.
        time: Scene time (TDB seconds).

    Returns:
        Edge radii at each longitude, in the orbit's radial units.

    Raises:
        ValueError: If ``ae / a`` is an eccentricity of 1 or more.
    """
    r = _edge_radii(
        lam,
        a=orbit.a,
        ae=orbit.ae,
        long_peri=orbit.long_peri,
        rate_peri=orbit.rate_peri,
        epoch=epoch,
        time=time,
    )
    # In place, as in _edge_radii: r is this call's own array, and each term below has
    # its shape and type, since every other operand is a Python number.
    for mode in orbit.modes:
        peri = _turned(mode.peri, mode.speed, epoch=epoch, time=time)
        if mode.m == 0:
            r -= mode.amp * math.cos(peri)
            continue
        term = np.subtract(lam, peri, out=np.empty_like(r))
        term *= mode.m
        np.cos(term, out=term)
        term *= mode.amp
        r -= term
    if orbit.edge_wave is not None:
        r += compute_edge_wave_dr(lam, orbit.edge_wave, a=orbit.a)
    for kink in orbit.kinks:
        dlam = np.mod(lam - kink.lam + math.pi, 2.0 * math.pi) - math.pi
        r += kink.amp * np.exp(-0.5 * (dlam / kink.sigma) ** 2)
    shifted = orbit.height_to_radius != 0.0 or orbit.height_per_radius != 0.0
    if orbit.inclination_modes and shifted:
        heights = compute_orbit_heights(lam, orbit, epoch=epoch, time=time)
        shift = heights * np.sin(lam)
        shift *= orbit.height_to_radius
        if orbit.height_per_radius != 0.0:
            shift += heights * r * orbit.height_per_radius
        r += shift
    return ufunc_result(r)


def compute_edge_wave_dr(
    lam: NDArrayFloatType,
    wave: RingEdgeWave,
    *,
    a: float,
) -> NDArrayFloatType:
    """The satellite edge wave's radial perturbation at longitudes ``lam``.

    ``dr = amp * exp(-dlam / damp) * sin(2 * pi * dlam * a / wavelength)``
    with ``dlam = (lam - lam0) mod 2*pi`` in [0, 2*pi): the wave exists only
    DOWNSTREAM of the launch longitude, so the exponential argument is never
    negative (evaluating the raw form for ``lam < lam0`` would grow without
    bound -- the clamp is load-bearing).  The wrapped wave carries an
    upstream residual of ``amp * exp(-2*pi/damp)`` just before ``lam0``;
    the validator's cap of ``edge_wave_damping_deg <= 360 / pi`` (2 radians)
    bounds it at ``exp(-pi)``, about 4.3% of ``amp``.  ``a`` is the feature's semimajor axis, making
    the sine argument arc length over wavelength (dimensionless).

    Parameters:
        lam: Ring-plane longitudes from the ascending node, in radians.
        wave: The edge-wave parameters (``damp`` in radians).
        a: The feature's semimajor axis, in the wave's radial units.

    Returns:
        Radial perturbations at each longitude, in the wave's radial units.
    """
    dlam = np.mod(lam - math.radians(wave.lam0), 2.0 * math.pi)
    dr = wave.amp * np.exp(-dlam / wave.damp) * np.sin(2.0 * math.pi * dlam * a / wave.wavelength)
    return cast(NDArrayFloatType, dr)


def compute_antialiasing_shade(edge_dist: NDArrayFloatType, resolution: float) -> NDArrayFloatType:
    """Compute anti-aliasing shade from signed edge distance.

    Callers pass the signed distance with the covered side positive: a ring
    feature passes ``r - r_edge`` (or ``r_outer - r``) so a pixel inside the
    band shades toward 1, and a moonlet disc passes ``radius - dist`` so a
    pixel inside the disc shades toward 1.

    Parameters:
        edge_dist: Signed distance from pixel center to the edge (positive =
            inside the covered feature, negative = outside).
        resolution: Pixel resolution for anti-aliasing (the shade ramps over
            one such window centered on the edge).

    Returns:
        Anti-aliasing shade value [0, 1]; 0.5 means the pixel center sits
        exactly on the edge, 1 fully covered, 0 fully outside.
    """
    shade = 0.5 + edge_dist / resolution
    shade[shade < 0.0] = 0.0
    shade[shade > 1.0] = 1.0
    return shade


def orbit_radial_bounds(orbit: RingOrbit) -> tuple[float, float]:
    """Global bounds of :func:`compute_orbit_radii` over all longitudes.

    The mode-1 conic ranges over ``[a - ae, a + ae]`` exactly (pericenter to apocenter),
    and every m >= 2 mode and the edge wave perturb the radius by at most their amplitude
    in each direction, as does a kink.  The bounds hold at every epoch.  An edge's height
    ``z`` is at most the sum of the inclination amplitudes.  It shifts the radius by
    ``z * height_to_radius * sin(lam)`` and by ``z * height_per_radius`` times the radius
    before that shift.  That radius is at most ``a`` plus the reach of the other terms.

    Parameters:
        orbit: The parsed orbit model (any consistent radial units).

    Returns:
        ``(lo, hi)`` bounds on the orbit's edge radius, same units.
    """
    reach = orbit.ae + sum(abs(mode.amp) for mode in orbit.modes)
    reach += sum(abs(kink.amp) for kink in orbit.kinks)
    if orbit.edge_wave is not None:
        reach += abs(orbit.edge_wave.amp)
    heights = sum(abs(mode.amp) for mode in orbit.inclination_modes)
    height_reach = 0.0
    if orbit.height_to_radius != 0.0:
        height_reach += heights * abs(orbit.height_to_radius)
    if orbit.height_per_radius != 0.0:
        height_reach += heights * abs(orbit.height_per_radius) * (orbit.a + reach)
    reach += height_reach
    return orbit.a - reach, orbit.a + reach
