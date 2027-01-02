"""The idealized scene types: what a real pipeline could know about a frame.

The typed scene is split along the information boundary by its structure.  Each
idealized type here holds the keys a real pipeline could know from catalogs, SPICE,
labels, or configuration.  The truth-bearing type of the same thing extends it with
the keys only the test knows: :class:`~spindoctor.sim.scene.truth.Scene` extends
:class:`IdealizedScene`.  A truth block that has no idealized part, such as the
``noise`` block, has no idealized type.

The scene's types land block by block.  Every type, its module, and the block it
types:

=========================  =========================  ==================================
Idealized type             Truth type                 Block
=========================  =========================  ==================================
``IdealizedScene``         ``Scene``                  the top level
(none)                     ``Optics`` and its parts   ``optics``
(none)                     ``DetectorOverride``       ``detector``
(none)                     ``Noise``                  ``noise``
(none)                     ``SpkError``               ``spk_error``
``IdealizedStar``          ``Star``                   ``stars``
(none)                     ``SkyCounts``              ``sky_counts``
``IdealizedBody``          ``Body``                   ``bodies``
(none)                     ``BodyAtmosphere``         ``bodies[].atmosphere``
``IdealizedBody``          (none)                     ``bodies[].nav_override``
``IdealizedRingSystem``    ``RingSystem``             ``ring_system``
``IdealizedRingFeature``   ``RingFeature``            ``ring_system.features``
(none)                     ``Artifacts``              ``artifacts``
``InstrumentConfig``       (none)                     ``instrument_config``
(none)                     ``Expected``               ``expected``
=========================  =========================  ==================================

The idealized types live in this module, except the ``instrument_config`` block's,
which live in :mod:`spindoctor.sim.scene.idealized_camera`, and the ``ring_system``
block's, which live in :mod:`spindoctor.sim.scene.idealized_ring`.  The truth types
live in the ``truth`` modules (:mod:`spindoctor.sim.scene.truth`,
:mod:`spindoctor.sim.scene.truth_optics`, :mod:`spindoctor.sim.scene.truth_detector`,
:mod:`spindoctor.sim.scene.truth_body`, :mod:`spindoctor.sim.scene.truth_atmosphere`,
:mod:`spindoctor.sim.scene.truth_ring`, and :mod:`spindoctor.sim.scene.truth_artifacts`).

The navigator's view of a scene is :class:`NavigatorScene`, which extends
:class:`IdealizedScene` with the readout state and the filter that a real frame's label
states: the readout binning, the gain state, and the filter.  A scene sets all three in
the truth ``detector`` block, beside the detector values they select, so they are fields
of the view and never keys of a scene.
:func:`spindoctor.sim.scene.boundary.build_nav_params` builds the view from the typed
scene, and the navigator's simulated models take only the types in this module and in
:mod:`spindoctor.sim.scene.idealized_ring` and
:mod:`spindoctor.sim.scene.idealized_camera`.  A truth field is not a name those types
have, so mypy checks the information boundary.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import AfterValidator

from spindoctor.config import DEFAULT_CONFIG, Config
from spindoctor.schema import (
    SCHEMA_CONFIG,
    Bool,
    Float,
    Int,
    NonNeg,
    Positive,
    PositiveInt,
    RuleError,
    Str,
    Unit,
)
from spindoctor.schema.errors import RangeError
from spindoctor.sim.instruments.resolvers import resolve_frame_rad_per_px
from spindoctor.sim.scene.declare import (
    EditorHint,
    EditorTextHint,
    FloatWithin,
    IntWithin,
    NonEmptyStr,
    optional,
    required,
)
from spindoctor.sim.scene.fields import default_body_name, default_star_name, value_or
from spindoctor.sim.scene.idealized_camera import InstrumentConfig
from spindoctor.sim.scene.idealized_ring import (
    IdealizedRingSystem,
    PhaseAngle,
)
from spindoctor.sim.shared.body_view import CameraProjection
from spindoctor.sim.shared.lighting import FramePlace, body_light
from spindoctor.sim.shared.stars import DEFAULT_SPECTRAL_CLASS, DEFAULT_VMAG
from spindoctor.support.time import utc_to_et

__all__ = [
    'BODY_SHAPE_KEYS',
    'CURRENT_SCHEMA_VERSION',
    'DEFAULT_EXPOSURE_SEC',
    'MIN_FRAME_SIZE_PX',
    'FrameReadout',
    'IdealizedBody',
    'IdealizedScene',
    'IdealizedStar',
    'NavigatorScene',
    'ObservationTime',
    'SceneSun',
    'ShapeClass',
    'body_km_per_pixel',
    'frame_rad_per_px',
    'ring_km_per_pixel',
    'table_semi_axes_km',
]

#: The scene format version every scene is written in.
CURRENT_SCHEMA_VERSION: int = 2

#: The exposure time, in seconds, of a scene that leaves ``exposure_sec`` out.
DEFAULT_EXPOSURE_SEC = 1.0

#: The smallest frame, in pixels on a side.  The margin the lens distortion needs around
#: the frame grows steeply as the frame shrinks, so a smaller frame cannot be rendered.
#: The scene editor's size controls stop at the same number.
MIN_FRAME_SIZE_PX = 10

#: A frame side: an integer of at least ``MIN_FRAME_SIZE_PX``.
FrameSide = Annotated[Int, AfterValidator(IntWithin(MIN_FRAME_SIZE_PX))]

# The navigator's own type is in spindoctor.config.sections_models, which this module
# cannot import without a cycle through the observation; a test holds the two equal.
ShapeClass = Literal['regular', 'irregular', 'highly_irregular', 'unknown']

BODY_SHAPE_KEYS: tuple[str, ...] = (
    'ellipsoid_rms_residual_km',
    'crater_scale_km',
    'albedo_variation',
    'shape_class_hint',
)
"""The body keys that become an entry of the navigator's body definitions for the run."""
#: A sub-observer latitude, in degrees.
Latitude = Annotated[Float, AfterValidator(FloatWithin(-90.0, 90.0))]


@dataclass(frozen=True, kw_only=True)
class IdealizedStar:
    """The keys of a ``stars`` entry that a real pipeline could know from its catalog.

    Parameters:
        name: The star's name.
        v: The star's catalog position along v, in pixels.
        u: The star's catalog position along u, in pixels.
        vmag: The star's cataloged visual magnitude.
        spectral_class: The star's spectral class.
        navigable: Whether the navigator is told about the star.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    name: Str | None = optional(
        'idealized',
        "The star's name in the render's star records and in the navigator's catalog.",
        when_absent="``SIM-<n>``, where n is the entry's position counting from 1",
    )
    v: Float | None = optional(
        'idealized',
        "The star's catalog position along v, in pixels, as a pixel corner. A planted "
        'catalog error moves the drawn star off it.',
        when_absent='the frame center',
        editor=EditorHint(minimum=-10000.0, maximum=20000.0, decimals=1),
        label='V (px, pixel corner)',
    )
    u: Float | None = optional(
        'idealized',
        "The star's catalog position along u, in pixels, as a pixel corner.",
        when_absent='the frame center',
        editor=EditorHint(minimum=-10000.0, maximum=20000.0, decimals=1),
        label='U (px, pixel corner)',
    )
    vmag: Float | None = optional(
        'idealized',
        "The star's cataloged visual magnitude; a lower magnitude is brighter.",
        default=DEFAULT_VMAG,
        editor=EditorHint(minimum=-10.0, maximum=30.0, decimals=2),
        label='Magnitude (V)',
    )
    spectral_class: Str | None = optional(
        'idealized',
        "The star's spectral class, such as ``G2``, which sets the color and temperature "
        'its catalog record gives.',
        default=DEFAULT_SPECTRAL_CLASS,
    )
    navigable: Bool | None = optional(
        'idealized',
        'Whether the navigator is told about the star. A star set false is drawn but '
        "left out of the navigator's view, so every star the navigator sees has it true.",
        default=True,
    )

    def name_at(self, index: int) -> str:
        """The star's name, or the name an unnamed star takes from its position.

        Parameters:
            index: The entry's zero-based position in the scene's ``stars`` list.

        Returns:
            ``name``, or ``SIM-<index + 1>`` when the entry leaves it out.
        """
        return default_star_name(index) if self.name is None else self.name

    def position_vu(self, frame_shape_vu: tuple[int, int]) -> tuple[float, float]:
        """The star's catalog position, as a pixel corner, at the frame center when unset.

        Parameters:
            frame_shape_vu: The frame's ``(v, u)`` size, in pixels.

        Returns:
            ``(v, u)``; an axis left out of the entry is half the frame's size on that
            axis.
        """
        return (
            float(frame_shape_vu[0] / 2.0 if self.v is None else self.v),
            float(frame_shape_vu[1] / 2.0 if self.u is None else self.u),
        )


@dataclass(frozen=True, kw_only=True)
class IdealizedBody:
    """The keys of a ``bodies`` entry that a real pipeline could know.

    These are the body's geometry, pose, lighting, and scale, which a real pipeline knows
    from SPICE and shape catalogs.  The navigator predicts every body as an ellipsoid, so
    the shape of a mesh body and its relief are not here, but its pose is: a real pipeline
    takes a body's orientation from SPICE.  A body's
    ``nav_override`` is this type too: it holds the values the navigator is given in place
    of the body's, and each key left out keeps the body's value, so no key is required
    there.

    Parameters:
        name: The body's name.
        center_v: The body center's v, in pixels.
        center_u: The body center's u, in pixels.
        semi_a_km: Semi-axis a, in km.
        semi_b_km: Semi-axis b, in km.
        semi_c_km: Semi-axis c, in km.
        rotation_z: An ellipsoid body's in-plane rotation, in degrees.
        sub_observer_lat_deg: The sub-observer latitude, in degrees.
        sub_observer_lon_deg: An ellipsoid body's turn about its pole, as the sub-observer
            longitude, in degrees.
        pose_euler_deg: A mesh body's orientation, in degrees.
        range_km: The body's distance from the observer, in km.
        ellipsoid_rms_residual_km: The RMS deviation of the body's limb from its
            best-fit ellipsoid, in km, as the navigator's body definitions state it.
        crater_scale_km: The characteristic limb relief from craters and topography, in km.
        albedo_variation: The fractional brightness variation across the disc.
        shape_class_hint: The body's coarse shape class.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    name: Str | None = optional(
        'idealized',
        "The body's name, which keys its render records and its navigator model. Two "
        'bodies may not share a name, compared without regard to case.',
        when_absent="``SIM-BODY-<n>``, where n is the entry's position counting from 1",
    )
    center_v: Float | None = optional(
        'idealized',
        "The body center's v, in pixels, as a pixel corner.",
        when_absent='the frame center',
        editor=EditorHint(minimum=-10000.0, maximum=20000.0, decimals=1),
        label='Center v (pixel corner)',
    )
    center_u: Float | None = optional(
        'idealized',
        "The body center's u, in pixels, as a pixel corner.",
        when_absent='the frame center',
        editor=EditorHint(minimum=-10000.0, maximum=20000.0, decimals=1),
        label='Center u (pixel corner)',
    )
    semi_a_km: Positive | None = optional(
        'idealized',
        "Semi-axis a, in km: half the body's extent along v before ``rotation_z`` "
        "turns it. The body's pole lies along it.",
        when_absent=(
            "the body's value, or for a body named in the body-shape table the table's third radius"
        ),
        editor=EditorHint(minimum=0.001, maximum=1e9, decimals=3),
        label='Semi-axis a (km)',
    )
    semi_b_km: Positive | None = optional(
        'idealized',
        "Semi-axis b, in km: half the body's extent along u before ``rotation_z`` turns it.",
        when_absent=(
            "the body's value, or for a body named in the body-shape table the table's first radius"
        ),
        editor=EditorHint(minimum=0.001, maximum=1e9, decimals=3),
        label='Semi-axis b (km)',
    )
    semi_c_km: Positive | None = optional(
        'idealized',
        "Semi-axis c, in km: half the body's depth along the line of sight.",
        when_absent=(
            "the body's value, or for a body named in the body-shape table the table's "
            'second radius, or the smaller of semi_a_km and semi_b_km'
        ),
        editor=EditorHint(minimum=0.001, maximum=1e9, decimals=3),
        label='Semi-axis c (km)',
    )
    rotation_z: Float | None = optional(
        'idealized',
        "An ellipsoid body's in-plane rotation, in degrees. A mesh body is turned by "
        '``pose_euler_deg`` instead.',
        default=0.0,
        editor=EditorHint(minimum=0.0, maximum=360.0, decimals=1),
        label='Rotation (deg)',
    )
    sub_observer_lat_deg: Latitude | None = optional(
        'idealized',
        'The latitude of the point on an ellipsoid body directly below the observer, in '
        'degrees. A positive latitude tips the north pole, the end of semi-axis a on +v '
        'before ``rotation_z`` turns it, toward the observer.',
        default=0.0,
        editor=EditorHint(minimum=-90.0, maximum=90.0, decimals=1),
        label='Sub-observer latitude (deg)',
    )
    sub_observer_lon_deg: Float | None = optional(
        'idealized',
        'The longitude of the point on an ellipsoid body directly below the observer, in '
        'degrees, which turns the body about its pole. At 0 the end of semi-axis c faces '
        'the observer when the body is seen equator-on; a longitude moves the point below '
        'the observer from the end of semi-axis c toward the end of semi-axis b. '
        '``sub_observer_lat_deg`` then tips the pole. A mesh body is turned by '
        '``pose_euler_deg`` instead.',
        default=0.0,
        editor=EditorHint(minimum=-360.0, maximum=360.0, decimals=1),
        label='Sub-observer longitude (deg)',
    )
    pose_euler_deg: tuple[Float, Float, Float] | None = optional(
        'idealized',
        "A mesh body's orientation, as intrinsic X, Y, and Z Euler angles in degrees. The "
        "navigator orients the body's ellipsoid by it, with semi-axis b along the mesh's x "
        'axis, semi-axis a along its y axis, and semi-axis c along its z axis.',
        when_absent='``[0, 0, 0]``',
        editor=EditorHint(minimum=0.0, maximum=360.0, decimals=1),
        label='Pose Euler angles (deg)',
    )
    range_km: Positive | None = optional(
        'idealized',
        "The body's distance from the observer, in km. A nearer body is drawn in front of "
        "a farther one, and a scene's ``spk_error`` moves each body in inverse proportion "
        "to it. The range times the frame's angular pixel scale is the body's km per pixel, "
        'which sets its size in pixels. A body entry states it.',
        when_absent="the body's value",
        editor=EditorHint(minimum=0.001, maximum=1e9, decimals=3),
    )
    ellipsoid_rms_residual_km: NonNeg | None = optional(
        'idealized',
        "The RMS deviation of the body's limb from its best-fit ellipsoid, in km, as the "
        "navigator's body definitions state it for a cataloged body. A scene sets it to "
        'give a body of its own the navigator-side roughness the catalog gives a real '
        'body; the body needs a ``name``.',
        when_absent="the body definitions' value for the name, or the navigator's default",
        editor=EditorHint(minimum=0.0, maximum=10000.0, decimals=2),
        label='Ellipsoid RMS residual (km)',
    )
    crater_scale_km: NonNeg | None = optional(
        'idealized',
        'The characteristic limb relief from craters and topography, in km, beyond the '
        'ellipsoid residual. The body needs a ``name``.',
        when_absent="the body definitions' value for the name, or the navigator's default",
        editor=EditorHint(minimum=0.0, maximum=10000.0, decimals=2),
    )
    albedo_variation: Unit | None = optional(
        'idealized',
        'The fractional brightness variation across the disc, from 0 to 1. The body needs '
        'a ``name``.',
        when_absent="the body definitions' value for the name, or the navigator's default",
        editor=EditorHint(minimum=0.0, maximum=1.0, decimals=2, step=0.05),
    )
    shape_class_hint: ShapeClass | None = optional(
        'idealized',
        "The body's coarse shape class: ``regular``, ``irregular``, ``highly_irregular``, "
        'or ``unknown``. The body needs a ``name``.',
        when_absent="the body definitions' value for the name, or the navigator's default",
    )

    def name_at(self, index: int) -> str:
        """The body's name, or the name an unnamed body takes from its position.

        Parameters:
            index: The entry's zero-based position in the scene's ``bodies`` list.

        Returns:
            ``name``, or ``SIM-BODY-<index + 1>`` when the entry leaves it out.
        """
        return default_body_name(index) if self.name is None else self.name

    def center_vu(self, frame_shape_vu: tuple[int, int]) -> tuple[float, float]:
        """The body center, in pixel corner coordinates, at the frame center when unset.

        Parameters:
            frame_shape_vu: The frame's ``(v, u)`` size, in pixels.

        Returns:
            ``(center_v, center_u)``; an axis left out of the entry is half the frame's
            size on that axis.
        """
        return (
            float(frame_shape_vu[0] / 2.0 if self.center_v is None else self.center_v),
            float(frame_shape_vu[1] / 2.0 if self.center_u is None else self.center_u),
        )

    def frame_place(self, frame_shape_vu: tuple[int, int]) -> FramePlace:
        """Where the body's center stands relative to the camera.

        Parameters:
            frame_shape_vu: The frame's ``(v, u)`` size, in pixels.

        Returns:
            The center's offset from the frame center, in pixels, and its range.
        """
        center_v, center_u = self.center_vu(frame_shape_vu)
        return FramePlace(
            offset_v_px=center_v - frame_shape_vu[0] / 2.0,
            offset_u_px=center_u - frame_shape_vu[1] / 2.0,
            range_km=self.required_range_km(),
        )

    def light_angles(
        self, sun: SceneSun | None, frame_shape_vu: tuple[int, int], rad_per_px: float
    ) -> tuple[float, float]:
        """The illumination and phase angles of the scene's Sun on this body.

        The Sun's angles are those of a body at the center of the frame.  The body's
        distance from the frame center, in pixels, times the angle one pixel spans shifts
        its phase angle and the in-plane direction of its light away
        from the Sun's values, by at most the half field of view.

        Parameters:
            sun: The scene's Sun, or None for the Sun behind the observer.
            frame_shape_vu: The frame's ``(v, u)`` size, in pixels.
            rad_per_px: The angle one frame pixel spans, in radians.

        Returns:
            The in-plane direction of the light and the phase angle, both in degrees.
        """
        illumination = 0.0 if sun is None else float(value_or(sun.illumination_angle, 0.0))
        phase = 0.0 if sun is None else float(value_or(sun.phase_angle, 0.0))
        center_v, center_u = self.center_vu(frame_shape_vu)
        return body_light(
            illumination,
            phase,
            offset_v_px=center_v - frame_shape_vu[0] / 2.0,
            offset_u_px=center_u - frame_shape_vu[1] / 2.0,
            rad_per_px=rad_per_px,
        )

    def semi_axes_km(self, config: Config | None = None) -> tuple[float, float, float]:
        """The body's three semi-axes, in km.

        A key stated by the entry is used.  A key left out of it comes from the body-shape
        table when the body's name is listed there with radii (see :func:`table_semi_axes_km`),
        and semi-axis c otherwise defaults to the smaller of a and b.

        Parameters:
            config: The configuration whose body-shape table is read; the default one when
                None.

        Returns:
            Semi-axes a, b, and c.

        Raises:
            ValueError: If semi-axis a or b is not stated and the table does not list the body.
                A body entry requires both unless the table gives them, so only a
                ``nav_override`` read on its own lacks them.
        """
        table = table_semi_axes_km(self.name, config)
        semi_a = self.semi_a_km if self.semi_a_km is not None or table is None else table[0]
        semi_b = self.semi_b_km if self.semi_b_km is not None or table is None else table[1]
        if semi_a is None or semi_b is None:
            raise ValueError('a body needs semi_a_km and semi_b_km to give its semi-axes')
        if self.semi_c_km is not None:
            semi_c = self.semi_c_km
        elif table is not None:
            semi_c = table[2]
        else:
            semi_c = min(semi_a, semi_b)
        return float(semi_a), float(semi_b), float(semi_c)

    def semi_axes_px(
        self, km_per_pixel: float, config: Config | None = None
    ) -> tuple[float, float, float]:
        """The body's three semi-axes, in pixels, at a scale: the one km to pixel conversion.

        Parameters:
            km_per_pixel: The km spanned by one pixel at the body.
            config: The configuration whose body-shape table is read; the default one when
                None.

        Returns:
            Semi-axes a, b, and c, in km divided by ``km_per_pixel``.
        """
        semi_a, semi_b, semi_c = self.semi_axes_km(config)
        return semi_a / km_per_pixel, semi_b / km_per_pixel, semi_c / km_per_pixel

    def required_range_km(self) -> float:
        """The body's range, in km.

        Returns:
            ``range_km``.

        Raises:
            ValueError: If the entry leaves the range out.  A body entry requires it, so
                only a ``nav_override`` read on its own lacks it.
        """
        if self.range_km is None:
            raise ValueError('a body needs range_km to give its scale')
        return float(self.range_km)


def _to_tdb_seconds(value: float | str) -> float:
    """Return an observation time as TDB seconds, parsing an ISO date-time string.

    Parameters:
        value: TDB seconds, or a UTC date-time such as ``2008-01-01T12:00:00``.

    Returns:
        The time in TDB seconds.

    Raises:
        RangeError: If a string is not an ISO date-time.
    """
    if isinstance(value, str):
        try:
            return utc_to_et(value)
        except (ValueError, OverflowError) as error:
            raise RangeError(
                f'TDB seconds or an ISO date-time such as 2008-01-01T12:00:00 ({error})'
            ) from error
    return value


#: An observation time, written as TDB seconds or as a UTC ISO date-time string, and
#: read as TDB seconds.
ObservationTime = Annotated[Float | Str, AfterValidator(_to_tdb_seconds)]


@dataclass(frozen=True, kw_only=True)
class SceneSun:
    """The direction of the scene's Sun.

    The Sun lights the ring system and every body.

    The angles are those of a body at the center of the frame.  A body's distance from
    the center shifts its light a little (see :meth:`IdealizedBody.light_angles`).

    The ring system's elevation of the Sun above its plane, and the Sun's longitude in
    that plane, follow from this direction and the ring plane's orientation, so the
    planet's shadow on the rings and the rings' shadow on the planet fall where this one
    Sun puts them.

    The Sun's distance scales the radiance of a camera whose filter table states a
    reference Sun distance, as the inverse square of the distance.  A scene states the
    distance with ``distance_au``, or selects the body whose heliocentric distance it takes
    with ``distance_body`` (SPICE at the scene's ``time`` when that is stated and oops
    has the body, else a table of means).

    Parameters:
        illumination_angle: The image-plane direction of the sunlight, in degrees.
        phase_angle: The phase angle, in degrees.
        distance_au: The Sun's distance from the scene, in AU.
        distance_body: The SPICE name of the body whose distance from the Sun the scene
            takes.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    illumination_angle: Float | None = optional(
        'idealized',
        'The direction the sunlight comes from in the image plane, in degrees; 0 is from '
        'the top of the frame, and 90 from the right.',
        default=0.0,
        editor=EditorHint(minimum=0.0, maximum=360.0, decimals=2),
        label='Illumination angle (deg)',
    )
    phase_angle: PhaseAngle | None = optional(
        'idealized',
        'The angle between the directions to the Sun and to the observer, in degrees: 0 '
        'lights the scene from behind the observer, and 180 from behind the scene.',
        default=0.0,
        editor=EditorHint(minimum=0.0, maximum=180.0, decimals=2),
        label='Phase angle (deg)',
    )
    distance_au: Positive | None = optional(
        'idealized',
        "The Sun's distance from the scene, in AU. It scales the radiance of a camera "
        'whose filter table states a reference Sun distance, and a camera without one '
        'refuses it. Set it or ``distance_body``, not both.',
        when_absent="the distance of the camera's primary target",
        editor=EditorHint(minimum=0.001, maximum=100.0, decimals=3),
        label='Sun distance (AU)',
    )
    distance_body: Str | None = optional(
        'idealized',
        'The SPICE name of the body whose distance from the Sun the scene takes: its '
        "distance from SPICE at the scene's ``time`` when the scene states one and oops has "
        'the body, else the mean of the committed table. A camera without a reference Sun '
        'distance refuses it. Set it or ``distance_au``, not both.',
        when_absent="the camera's primary target",
        label='Sun distance body',
    )

    def __post_init__(self) -> None:
        """Refuse a scene that states its Sun distance twice."""
        if self.distance_au is not None and self.distance_body is not None:
            raise RuleError(
                'distance_au and distance_body both state the Sun distance. Set one of them.',
                at='distance_body',
                reads=('distance_au', 'distance_body'),
            )


@dataclass(frozen=True, kw_only=True)
class IdealizedScene:
    """The top-level keys of a scene that a real pipeline could know.

    Parameters:
        schema_version: The scene format version.
        scene_name: The scene's name.
        instrument: The simulated camera.
        size_v: The frame's height, in pixels.
        size_u: The frame's width, in pixels.
        exposure_sec: The commanded exposure time, in seconds.
        closest_planet: The planet the frame reports as closest.
        time: The observation time, as TDB seconds or an ISO date-time string.
        ring_epoch: The epoch of the ring orbits, in the same forms.
        fit_camera_rotation: Whether the navigator fits the camera's rotation.
        instrument_config: The keys the scene changes in its camera's navigator block.
        bodies: The bodies in the frame.
        stars: The catalog stars in the frame.
        star_smear: How far the camera's attitude carries the stars across the frame over
            the exposure, in pixels.
        ring_system: The optical-depth ring system in the frame.
        sun: The direction of the Sun.
        camera_projection: Whether bodies and the ring system are drawn in perspective.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    schema_version: Int | None = optional(
        'idealized',
        'The scene format version. Only the current version, 2, is accepted, and a scene '
        'file must set it.',
        when_absent='the current version',
    )
    scene_name: NonEmptyStr | None = optional(
        'idealized',
        "The scene's name. A scene file must set it to the file's name without the extension.",
        when_absent='no name',
    )
    instrument: NonEmptyStr = required(
        'idealized',
        'The simulated camera, by its name or one of its aliases in the instrument '
        "catalog. The camera's catalog entry supplies the detector values, the navigator "
        'block, and the defaults that ``artifacts.instrument_defaults`` turns on.',
    )
    size_v: FrameSide = required(
        'idealized',
        "The frame's height, in pixels, at least 10.  A smaller frame is refused because the "
        'margin the lens distortion needs grows steeply as the frame shrinks.',
        editor=EditorHint(minimum=MIN_FRAME_SIZE_PX, maximum=9999),
        label='Height (px)',
    )
    size_u: FrameSide = required(
        'idealized',
        "The frame's width, in pixels, at least 10.  A smaller frame is refused because the "
        'margin the lens distortion needs grows steeply as the frame shrinks.',
        editor=EditorHint(minimum=MIN_FRAME_SIZE_PX, maximum=9999),
        label='Width (px)',
    )
    exposure_sec: Positive | None = optional(
        'idealized',
        'The commanded exposure time, in seconds, which a calibrated frame divides by. '
        "On the CCD chain the frame collects light for this time plus the camera's "
        'extra integration time, and on the vidicon chain for this time alone. That '
        "integration time scales each star's flux and the counts of cosmic rays, "
        'radiation transients, and bright-dark pairs. On the CCD chain it also scales '
        'the charge from extended sources, as a ratio to the reference exposure, and '
        'the charge from the dark current.',
        default=DEFAULT_EXPOSURE_SEC,
        editor=EditorHint(minimum=0.001, maximum=100000.0, decimals=3),
    )
    closest_planet: Str | None = optional(
        'idealized',
        'The planet the frame reports as closest.',
        when_absent='no planet',
    )
    time: ObservationTime | None = optional(
        'idealized',
        'The observation time, as TDB seconds or a UTC ISO date-time string such as '
        '``2008-01-01T12:00:00``. A ring edge precesses over the time since ``ring_epoch``, '
        'and SPICE gives the Sun distance at it.',
        when_absent='no time, and a ring edge reads 0 TDB seconds',
        editor=EditorTextHint(example='2008-06-15T12:00:00'),
        label='Time',
    )
    ring_epoch: ObservationTime | None = optional(
        'idealized',
        'The epoch of the ring orbits, as TDB seconds or a UTC ISO date-time string: catalog '
        'knowledge both sides read.',
        default=0.0,
        editor=EditorTextHint(example='2008-06-15T12:00:00'),
        label='Ring epoch',
    )
    fit_camera_rotation: Bool | None = optional(
        'idealized',
        "Whether the navigator fits the camera's rotation, overriding the setting of the "
        "instrument's navigator block.",
        when_absent="the navigator block's setting",
    )
    instrument_config: InstrumentConfig | None = optional(
        'idealized',
        "The keys the scene changes in its camera's navigator block, which is what the "
        'navigator knows about the camera. Each key a scene leaves out keeps the '
        "block's value. A scene can't set ``data_units``: the frame's units come from the "
        'instrument entry.',
        when_absent="the navigator block's values",
    )
    bodies: tuple[IdealizedBody, ...] | None = optional(
        'idealized',
        'The bodies in the frame, each a mapping of its geometry and appearance.',
        when_absent='no bodies',
    )
    stars: tuple[IdealizedStar, ...] | None = optional(
        'idealized',
        'The catalog stars in the frame, each a mapping of its catalog entry and of the '
        'errors the render plants on it.',
        when_absent='no catalog stars',
    )
    star_smear: tuple[Float, Float] | None = optional(
        'idealized',
        "How far the camera's attitude carries every star across the frame over the "
        'exposure, in pixels along v and u: the streak a real pipeline predicts from the '
        "spacecraft's attitude. It moves the stars alone, never a body or a ring.",
        when_absent='no smear',
        label='Star smear (px, v and u)',
    )
    ring_system: IdealizedRingSystem | None = optional(
        'idealized',
        'The optical-depth ring system: its projection, its catalog features, and the '
        'clutter the render plants on it.',
        when_absent='no ring system',
    )
    sun: SceneSun | None = optional(
        'idealized',
        'The direction of the Sun. It lights the ring system and every body.',
        when_absent='the Sun behind the observer, at phase angle 0',
    )
    camera_projection: CameraProjection | None = optional(
        'idealized',
        'The projection setting of the pinhole camera: ``perspective`` draws every body and the '
        'ring system through the line of sight of each pixel, ``orthographic`` draws each '
        'about its own center as a camera infinitely far away does. ``auto`` draws an '
        'object in perspective when the perspective drawing moves it from the orthographic '
        'one by more than a subpixel of its drawing. A ring system with a navigable feature '
        'is drawn in perspective when the move reaches 0.01 pixel, because the navigator '
        'predicts its edges from the pinhole camera. The camera stands one focal length '
        "(the reciprocal of the frame's plate scale) from each object's center.",
        default='auto',
    )

    @property
    def time_tdb(self) -> float | None:
        """The observation time in TDB seconds, or None when the scene states none."""
        if isinstance(self.time, str):
            raise TypeError('a validated scene holds its time as TDB seconds')
        return self.time

    def __post_init__(self) -> None:
        """Refuse a scene written in another format version."""
        version = self.schema_version
        if version is not None and version != CURRENT_SCHEMA_VERSION:
            raise RuleError(
                f'expected {CURRENT_SCHEMA_VERSION}, the current scene format, got {version}',
                at='schema_version',
            )


@dataclass(frozen=True)
class FrameReadout:
    """What a frame states about its readout: the binning and the plate scale override."""

    binning: int
    """The readout binning."""

    plate_scale_arcsec: float | None = None
    """The scene's plate scale in arcsec per native pixel, or None for the camera's."""


def frame_rad_per_px(scene: IdealizedScene, readout: FrameReadout) -> float:
    """The angle one pixel of the frame spans, in radians.

    Every reader of the frame's angular scale calls this: the star renderer, the oops
    field of view, and each object's km per pixel.

    Parameters:
        scene: A scene or the navigator's view of it.
        readout: The frame's readout binning and plate scale override.

    Returns:
        The plate scale times the binning.
    """
    return resolve_frame_rad_per_px(scene.instrument, readout.binning, readout.plate_scale_arcsec)


def table_semi_axes_km(
    name: str | None, config: Config | None = None
) -> tuple[float, float, float] | None:
    """The scene's semi-axes, in km, of a body listed with radii in the body-shape table.

    The table's radii are ``[a, b, c]`` along its own axes, with c the pole.  The scene's
    semi-axis a is the pole, b is the half extent along u, and c is the depth, so table a
    is the scene's semi-axis b, table b is c, and table c is a.

    Parameters:
        name: The body's ``name`` key, or None when the entry leaves it out.
        config: The configuration whose body-shape table is read; the default one when None.

    Returns:
        ``(a, b, c)`` for the scene, or None when the name is not in the table or its entry
        has no radii.
    """
    if name is None:
        return None
    entry = (DEFAULT_CONFIG if config is None else config).sky.bodies.shape.get(name.upper())
    if entry is None or entry.radii_km is None:
        return None
    table_a, table_b, table_c = (float(radius) for radius in entry.radii_km)
    return table_c, table_a, table_b


def body_km_per_pixel(scene: IdealizedScene, index: int, readout: FrameReadout) -> float:
    """The km spanned by one pixel at the scene's body at ``index``: its range times the scale.

    Parameters:
        scene: A scene or the navigator's view of it.
        index: The body's position in the scene's ``bodies`` list.
        readout: The frame's readout binning and plate scale override.

    Returns:
        The scale in km per pixel.
    """
    body = (scene.bodies or ())[index]
    return body.required_range_km() * frame_rad_per_px(scene, readout)


def ring_km_per_pixel(scene: IdealizedScene, readout: FrameReadout) -> float:
    """The km spanned by one ring-plane pixel: the system's range times the frame's scale.

    Parameters:
        scene: A scene or the navigator's view of it, with a ring system.
        readout: The frame's readout binning and plate scale override.

    Returns:
        The scale in km per ring-plane pixel.
    """
    ring = scene.ring_system
    assert ring is not None
    return float(ring.range_km) * frame_rad_per_px(scene, readout)


@dataclass(frozen=True, kw_only=True)
class NavigatorScene(IdealizedScene):
    """The navigator's view of a scene.

    The view holds the scene's idealized keys, with each body's ``nav_override``
    applied and each object that is not navigable left out (see
    :func:`spindoctor.sim.scene.boundary.build_nav_params`).  It adds the readout
    state and the filter that a real frame's label states, which a scene sets in its
    truth ``detector`` block.

    Parameters:
        binning: The readout binning.
        sky_pixel_scale_arcsec: The scene's plate scale per native pixel, or None.
        gain_state: The commanded gain state, or None for the camera's default state.
        filter: The filter combination, or None when the scene leaves it out.
    """

    binning: PositiveInt = required(
        'idealized', "The readout binning, from the scene's ``detector.binning``."
    )
    sky_pixel_scale_arcsec: Positive | None = optional(
        'idealized',
        "The plate scale, in arcsec per native pixel, from the scene's "
        '``detector.sky_pixel_scale_arcsec``.',
        when_absent="the camera's plate scale",
    )
    gain_state: Int | None = optional(
        'idealized',
        "The commanded gain state, from the scene's ``detector.gain_state``.",
        when_absent="the camera's default gain state",
    )
    filter: Str | None = optional(
        'idealized',
        "The filter combination, from the scene's ``detector.filter``.",
        when_absent="none; the star limit takes the clear filter's offset of 0",
    )

    def readout(self) -> FrameReadout:
        """The frame's binning and plate scale override."""
        return FrameReadout(self.binning, self.sky_pixel_scale_arcsec)

    def rad_per_px(self) -> float:
        """The angle one frame pixel spans, in radians (see :func:`frame_rad_per_px`)."""
        return frame_rad_per_px(self, self.readout())

    def body_range_km(self, index: int) -> float:
        """The range of the body at ``index``, in km."""
        return (self.bodies or ())[index].required_range_km()

    def body_km_per_pixel(self, index: int) -> float:
        """The km per pixel at the body at ``index`` (see :func:`body_km_per_pixel`)."""
        return body_km_per_pixel(self, index, self.readout())

    def ring_km_per_pixel(self) -> float:
        """The km per ring-plane pixel of the ring system (see :func:`ring_km_per_pixel`)."""
        return ring_km_per_pixel(self, self.readout())
