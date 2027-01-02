"""A scene's ``bodies`` entry as the renderer reads it: :class:`Body` and its blocks.

:class:`Body` extends :class:`~spindoctor.sim.scene.idealized.IdealizedBody`, the keys
a real pipeline could know, with the keys only the test knows: the body's craters,
relief, scattering law, textures, transits, haze
(:mod:`spindoctor.sim.scene.truth_atmosphere`), the rendered mesh's shading and pose
scatter, the limb supersampling, the ``nav_override`` that gives the navigator other
values for the idealized keys, and the ``navigable`` flag that withholds the body from the
navigator.  The navigator's predicted body is the smooth template
the idealized keys describe, so every truth key is a planted difference between the
frame and the prediction.

The ellipsoid renderer reads the crater, scattering, texture, and transit keys, and a
mesh body refuses them (:data:`~spindoctor.sim.scene.fields.MESH_UNSUPPORTED_KEYS`).
The mesh renderer reads ``shading``, ``pose_scatter``, and ``pose_euler_deg``, and an
ellipsoid body refuses them
(:data:`~spindoctor.sim.scene.fields.ELLIPSOID_UNSUPPORTED_KEYS`).  Both read the relief keys.

The constants here are the defaults and limits the renderer and the scene editor read
too, so each is written once.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Annotated, Literal, Self, get_args

from pydantic import AfterValidator

from spindoctor.schema import (
    SCHEMA_CONFIG,
    Bool,
    Float,
    Int,
    NonNeg,
    Positive,
    RuleError,
    Unit,
)
from spindoctor.sim.scene.declare import EditorHint, FloatWithin, IntWithin, optional, required
from spindoctor.sim.scene.fields import (
    ELLIPSOID_UNSUPPORTED_KEYS,
    MAX_LIMB_ROUGHNESS_RMS,
    MESH_UNSUPPORTED_KEYS,
    default_limb_roughness_rms,
    ellipsoid_override_unsupported_message,
    ellipsoid_unsupported_message,
    mesh_override_unsupported_message,
    mesh_unsupported_message,
    value_or,
)
from spindoctor.sim.scene.idealized import IdealizedBody, table_semi_axes_km
from spindoctor.sim.scene.truth_atmosphere import BodyAtmosphere
from spindoctor.sim.shared.albedo import MinnaertPhaseProfile, WeightedMinnaertCurves
from spindoctor.sim.shared.body_view import BodyView
from spindoctor.sim.shared.lighting import IrradianceTable, PlanetLight
from spindoctor.sim.shared.mesh import (
    DEFAULT_MESH_LUMPINESS,
    DEFAULT_MESH_N_LAT,
    DEFAULT_MESH_N_LON,
    MeshBodySpec,
)

__all__ = [
    'DEFAULT_ANTI_ALIASING',
    'DEFAULT_BAND_WAVENUMBER',
    'DEFAULT_CRATER_MAX_RADIUS',
    'DEFAULT_CRATER_MIN_RADIUS',
    'DEFAULT_CRATER_POWER_LAW_EXPONENT',
    'DEFAULT_CRATER_RELIEF_SCALE',
    'DEFAULT_LIMB_RELIEF_CORR_DEG',
    'DEFAULT_MINNAERT_K',
    'DEFAULT_MOON_ALBEDO_FACTOR',
    'DEFAULT_NORMAL_ALBEDO',
    'DEFAULT_PHOTOMETRIC_LAW',
    'DEFAULT_SHADING',
    'DEFAULT_SHADOW_DARKNESS',
    'DEFAULT_SHAPE_MODEL',
    'DEFAULT_SPOT_ALBEDO_FACTOR',
    'DEFAULT_SPOT_LON_DEG',
    'DEFAULT_SPOT_RADIUS_DEG',
    'DEFAULT_SURGE_WIDTH_DEG',
    'MAX_LIMB_RELIEF_RMS',
    'MAX_LIMB_ROUGHNESS_RMS',
    'MAX_MESH_LUMPINESS',
    'MAX_MESH_N_LAT',
    'MAX_MESH_N_LON',
    'MAX_MESH_SEED',
    'MAX_MINNAERT_K',
    'MIN_LIMB_RELIEF_CORR_DEG',
    'MIN_MESH_N_LAT',
    'MIN_MESH_N_LON',
    'PHOTOMETRIC_LAWS',
    'Body',
    'BodyAlbedoTexture',
    'BodyDiscTexture',
    'BodyOppositionSurge',
    'BodyPhotometry',
    'BodyPoseScatter',
    'BodySurfaceSpot',
    'BodyTransit',
    'BodyTransitMoon',
    'BodyTransitShadow',
    'LitBody',
    'MeshShading',
    'PhotometricLaw',
    'Planetshine',
    'ShapeModel',
]

#: The surface scattering laws an ellipsoid body can take.
PhotometricLaw = Literal['lambert', 'lommel_seeliger', 'minnaert', 'lunar_lambert']
#: Every surface scattering law.
PHOTOMETRIC_LAWS: frozenset[str] = frozenset(get_args(PhotometricLaw))
#: How a mesh body is shaded: per face, or smoothly between vertices.
MeshShading = Literal['flat', 'gouraud']
#: The two body shapes: a triaxial ellipsoid, or an irregular polyhedral mesh.
ShapeModel = Literal['ellipsoid', 'polyhedral_mesh']

#: The shape of a body that leaves ``shape_model`` out.
DEFAULT_SHAPE_MODEL: ShapeModel = 'ellipsoid'
#: The fewest latitude bands a mesh can have.
MIN_MESH_N_LAT = 2
#: The most latitude bands a mesh can have, the editor's limit.
MAX_MESH_N_LAT = 256
#: The fewest longitude divisions a mesh can have.
MIN_MESH_N_LON = 3
#: The most longitude divisions a mesh can have, the editor's limit.
MAX_MESH_N_LON = 512
#: The largest mesh seed, the editor's limit.
MAX_MESH_SEED = 2147483647
#: The most detail octaves a mesh can have. The relief's highest harmonic degree is 5
#: times 2 to the power of the octaves, and its coefficient array grows as the square of
#: the degree, so 8 octaves keep the largest array near 30 MB.
MAX_MESH_DETAIL_OCTAVES = 8
#: The largest mesh lumpiness, the editor's limit. The renderer sizes a small mesh body's
#: drawing box from its farthest vertex, so an unbounded lumpiness made that box, and its
#: memory, unbounded. At this value the lumpiness alone keeps every vertex within twice
#: the semi-axis (measured in the developer guide section "Mesh shading, detail, relief,
#: and pose scatter"); limb relief and the box's pixel padding add to that.
MAX_MESH_LUMPINESS = 1.0

#: The smallest crater radius a body draws when it leaves the key out, as a fraction of
#: semi-axis a.
DEFAULT_CRATER_MIN_RADIUS = 0.05
#: The largest crater radius a body draws when it leaves the key out, as a fraction of
#: semi-axis a.
DEFAULT_CRATER_MAX_RADIUS = 0.25
#: The exponent of the crater radii's power law when a body leaves it out.
DEFAULT_CRATER_POWER_LAW_EXPONENT = 3.0
#: The crater depth scale when a body leaves it out.
DEFAULT_CRATER_RELIEF_SCALE = 0.6
#: The limb supersampling of a body that leaves ``anti_aliasing`` out: the finest.
DEFAULT_ANTI_ALIASING = 1.0
#: The relief correlation length, in degrees of arc, when a body leaves it out.
DEFAULT_LIMB_RELIEF_CORR_DEG = 15.0
#: The scattering law of a body that leaves ``photometric_law`` out: lunar-Lambert,
#: which real frames of Saturn's icy moons follow.
DEFAULT_PHOTOMETRIC_LAW: PhotometricLaw = 'lunar_lambert'
#: The Minnaert exponent when a body leaves ``minnaert_k`` out.
DEFAULT_MINNAERT_K = 0.5
#: The largest Minnaert exponent a body may state.
MAX_MINNAERT_K = 2.0
#: The normal albedo of a body that leaves ``normal_albedo`` out and is not a row of the
#: albedo table: a white surface.
DEFAULT_NORMAL_ALBEDO = 1.0
#: The opposition surge's width, in degrees of phase, when the block leaves it out.
DEFAULT_SURGE_WIDTH_DEG = 6.0
#: The shading of a mesh body that leaves ``shading`` out.
DEFAULT_SHADING: MeshShading = 'flat'
#: The longitude, in degrees, of a spot or storm that leaves ``lon_deg`` out: the
#: sub-observer meridian of a body seen equator-on.
DEFAULT_SPOT_LON_DEG = 90.0
#: The angular radius, in degrees, of a spot or storm that leaves ``radius_deg`` out.
DEFAULT_SPOT_RADIUS_DEG = 10.0
#: The brightness factor of a spot or storm that leaves ``albedo_factor`` out.
DEFAULT_SPOT_ALBEDO_FACTOR = 0.7
#: The band pattern's cosine cycles per radian of latitude when the block leaves
#: ``band_wavenumber`` out.
DEFAULT_BAND_WAVENUMBER = 8.0
#: The brightness factor of a transiting moon that leaves ``albedo_factor`` out.
DEFAULT_MOON_ALBEDO_FACTOR = 1.0
#: The darkness of a transit shadow that leaves ``darkness`` out.
DEFAULT_SHADOW_DARKNESS = 0.8

# The largest limb-relief RMS (a fraction of the body radius) a scene may
# command, a limit of the scene format.  At 0.1 the surface stays about half the
# radius out from the center: over 16 seeds at each of 1, 2, 5, 15, and 30 degrees
# of correlation length, the deepest point lies 0.5004 of the radius below the
# smooth surface.  At 0.2 it reaches the center (h_min -1.0 over 8 seeds).  The
# ellipsoid renderer reads the terrain where each line of sight meets the relief
# surface; at 0.1 and 2 to 30 degrees, a brute-force search puts its point more
# than half a correlation length off on at most 0.025% of the disc.  Mesh bodies
# are held to the same bound.
MAX_LIMB_RELIEF_RMS = 0.1
# The shortest relief correlation length (degrees of arc) a scene may command.
# It bounds cost.  Synthesis costs about (1 / corr)**3: 0.5 s and 0.2 GB at
# 1 degree, 3.1 s and 0.5 GB at 0.5 degrees, and 26 s and 1.7 GB at
# 0.25 degrees.  A realization is cached by (corr, seed) and rescaled to the
# RMS, so a render, or the scene editor, pays that cost again only when the
# correlation length or the relief seed changes.  The outline envelope costs
# about 2 s more at 1 degree (0.5 s at 2 degrees) and is cached by (corr, seed,
# RMS).
MIN_LIMB_RELIEF_CORR_DEG = 1.0

#: A mesh's relief amplitude.
MeshLumpiness = Annotated[Float, AfterValidator(FloatWithin(0.0, MAX_MESH_LUMPINESS))]
#: A mesh's number of latitude bands.
MeshLatitudeBands = Annotated[Int, AfterValidator(IntWithin(MIN_MESH_N_LAT, MAX_MESH_N_LAT))]
#: A mesh's number of longitude divisions.
MeshLongitudeDivisions = Annotated[Int, AfterValidator(IntWithin(MIN_MESH_N_LON, MAX_MESH_N_LON))]
#: A mesh's seed.
MeshSeed = Annotated[Int, AfterValidator(IntWithin(0, MAX_MESH_SEED))]
#: A mesh's number of detail octaves.
MeshDetailOctaves = Annotated[Int, AfterValidator(IntWithin(0, MAX_MESH_DETAIL_OCTAVES))]
#: A limb-relief RMS, a fraction of the body radius.
LimbReliefRms = Annotated[Float, AfterValidator(FloatWithin(0.0, MAX_LIMB_RELIEF_RMS))]
#: A limb-roughness RMS, a fraction of the body radius.
LimbRoughnessRms = Annotated[Float, AfterValidator(FloatWithin(0.0, MAX_LIMB_ROUGHNESS_RMS))]
#: A Minnaert exponent: positive, and no larger than the physical range the editor offers,
#: so the zero-phase disc mean stays above floating-point underflow.
MinnaertK = Annotated[Float, AfterValidator(FloatWithin(0.0, MAX_MINNAERT_K, low_open=True))]
#: A limb-relief correlation length, in degrees of arc.
LimbReliefCorrDeg = Annotated[Float, AfterValidator(FloatWithin(MIN_LIMB_RELIEF_CORR_DEG))]
#: The exponent of the crater radii's power law, which normalizes only above 1.
CraterExponent = Annotated[Float, AfterValidator(FloatWithin(1.0, low_open=True))]


@dataclass(frozen=True, kw_only=True)
class BodyOppositionSurge:
    """The brightening of an ellipsoid body near zero phase.

    The surface brightness is multiplied by ``(1 + amplitude * exp(-phase / width))
    / (1 + amplitude)``: 1 at zero phase, and ``1 / (1 + amplitude)`` far from it.

    Parameters:
        amplitude: The surge's amplitude.
        width_deg: The surge's angular width, in degrees of phase.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    amplitude: NonNeg | None = optional(
        'truth',
        'The surge amplitude: the surface far from zero phase is dimmed by '
        '``1 / (1 + amplitude)`` relative to zero phase. Zero turns the surge off.',
        default=0.0,
        editor=EditorHint(minimum=0.0, maximum=10.0, decimals=3, step=0.05),
    )
    width_deg: Positive | None = optional(
        'truth',
        "The surge's angular e-folding width, in degrees of phase.",
        default=DEFAULT_SURGE_WIDTH_DEG,
        editor=EditorHint(minimum=0.1, maximum=90.0, decimals=2, step=0.5),
    )


@dataclass(frozen=True, kw_only=True)
class BodyPoseScatter:
    """A per-frame error in a mesh body's pose, which the navigator cannot model.

    Parameters:
        sigma_deg: The sigma of the scatter on each Euler angle, in degrees.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    sigma_deg: NonNeg | None = optional(
        'truth',
        "The sigma, in degrees, of a seeded Gaussian added to each of the rendered mesh's "
        'three Euler angles. The navigator orients its ellipsoid by the pose without the '
        'scatter. Zero turns the scatter off.',
        default=0.0,
        editor=EditorHint(minimum=0.0, maximum=45.0, decimals=3, step=0.5),
    )


@dataclass(frozen=True, kw_only=True)
class BodySurfaceSpot:
    """One circular albedo spot or storm on an ellipsoid body's surface.

    The spot lies in the body-polar frame: the pole is the direction of semi-axis a, and
    longitude runs from the +b direction toward +c.

    Parameters:
        lat_deg: The spot center's latitude, in degrees.
        lon_deg: The spot center's longitude, in degrees.
        radius_deg: The spot's angular radius, in degrees.
        albedo_factor: The factor the spot multiplies the surface brightness by.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    lat_deg: Float | None = optional(
        'truth',
        "The spot center's latitude, in degrees, with the pole along semi-axis a.",
        default=0.0,
        editor=EditorHint(minimum=-90.0, maximum=90.0, decimals=1, step=1.0),
    )
    lon_deg: Float | None = optional(
        'truth',
        "The spot center's longitude, in degrees from the +b direction toward +c. For a "
        'body seen equator-on, 90 is the meridian facing the observer.',
        default=DEFAULT_SPOT_LON_DEG,
        editor=EditorHint(minimum=0.0, maximum=360.0, decimals=1, step=1.0),
    )
    radius_deg: Positive | None = optional(
        'truth',
        "The spot's angular radius, in degrees.",
        default=DEFAULT_SPOT_RADIUS_DEG,
        editor=EditorHint(minimum=0.1, maximum=180.0, decimals=1, step=1.0),
    )
    albedo_factor: NonNeg | None = optional(
        'truth',
        'The factor the spot multiplies the surface brightness by.',
        default=DEFAULT_SPOT_ALBEDO_FACTOR,
        editor=EditorHint(minimum=0.0, maximum=5.0, decimals=3, step=0.05),
    )


@dataclass(frozen=True, kw_only=True)
class BodyAlbedoTexture:
    """An ellipsoid body's albedo texture: a noise field and circular spots.

    Both multiply the body's shading and leave its outline alone.

    Parameters:
        rms: The standard deviation of the multiplicative noise field.
        corr_km: The noise field's correlation length, in km on the surface.
        spots: The circular albedo spots.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    rms: NonNeg | None = optional(
        'truth',
        'The standard deviation of the band-limited multiplicative noise field. Zero '
        'turns the field off, and the spots still apply.',
        default=0.0,
        editor=EditorHint(minimum=0.0, maximum=2.0, decimals=4, step=0.01),
    )
    corr_km: Positive = required(
        'truth',
        "The noise field's correlation length, in km on the surface, exact where the "
        'surface faces the observer and foreshortened toward the limb.',
        editor=EditorHint(minimum=0.01, maximum=100000.0, decimals=2, step=10.0),
    )
    spots: tuple[BodySurfaceSpot, ...] | None = optional(
        'truth',
        'Circular albedo spots on the surface.',
        when_absent='no spots',
    )


@dataclass(frozen=True, kw_only=True)
class BodyDiscTexture:
    """A giant planet's disc texture: latitude bands and storm ovals.

    The bands multiply the shading by ``1 + band_amplitude * cos(band_wavenumber *
    latitude + radians(band_phase_deg))``, with the body-polar latitude in radians.
    The bands repeat every ``2 * pi / band_wavenumber`` radians of latitude.

    Parameters:
        band_amplitude: The bands' contrast.
        band_wavenumber: The bands' cosine phase per radian of latitude, in radians.
        band_phase_deg: The bands' phase, in degrees.
        storms: The storm ovals.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    band_amplitude: NonNeg | None = optional(
        'truth',
        'The contrast of the latitude bands. Zero turns the bands off, and the storms still apply.',
        default=0.0,
        editor=EditorHint(minimum=0.0, maximum=2.0, decimals=4, step=0.01),
    )
    band_wavenumber: NonNeg | None = optional(
        'truth',
        "The bands' cosine phase per radian of body-polar latitude, so they repeat every "
        '2 pi divided by this many radians of latitude; a Saturn-like disc takes about 6 to 10.',
        default=DEFAULT_BAND_WAVENUMBER,
        editor=EditorHint(minimum=0.0, maximum=64.0, decimals=2, step=0.5),
    )
    band_phase_deg: Float | None = optional(
        'truth',
        "The bands' phase, in degrees, which slides the pattern in latitude.",
        default=0.0,
        editor=EditorHint(minimum=0.0, maximum=360.0, decimals=1, step=5.0),
    )
    storms: tuple[BodySurfaceSpot, ...] | None = optional(
        'truth',
        'Storm ovals on the disc.',
        when_absent='no storms',
    )


@dataclass(frozen=True, kw_only=True)
class BodyTransitMoon:
    """A moon's disc drawn in front of the body.

    Parameters:
        dv_px: The disc center's offset from the body center along v, in pixels.
        du_px: The disc center's offset from the body center along u, in pixels.
        radius_km: The disc's radius, in km.
        albedo_factor: The disc's brightness relative to the body's smooth shading.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    dv_px: Float | None = optional(
        'truth',
        "The disc center's offset from the body center along v, in detector pixels. A "
        'planted roll turns it with the body.',
        default=0.0,
        editor=EditorHint(minimum=-5000.0, maximum=5000.0, decimals=2, step=1.0),
    )
    du_px: Float | None = optional(
        'truth',
        "The disc center's offset from the body center along u, in detector pixels.",
        default=0.0,
        editor=EditorHint(minimum=-5000.0, maximum=5000.0, decimals=2, step=1.0),
    )
    radius_km: Positive = required(
        'truth',
        "The disc's radius, in km. It shows only where it overlaps the body.",
        editor=EditorHint(minimum=0.01, maximum=100000.0, decimals=2, step=10.0),
    )
    albedo_factor: NonNeg | None = optional(
        'truth',
        "The disc's brightness as a factor on the body's untextured shading beneath it.",
        default=DEFAULT_MOON_ALBEDO_FACTOR,
        editor=EditorHint(minimum=0.0, maximum=5.0, decimals=3, step=0.05),
    )


@dataclass(frozen=True, kw_only=True)
class BodyTransitShadow:
    """A moon's shadow cast on the body.

    Parameters:
        dv_px: The shadow center's offset from the body center along v, in pixels.
        du_px: The shadow center's offset from the body center along u, in pixels.
        radius_km: The shadow's radius, in km.
        darkness: The fraction of the surface brightness the shadow takes away.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    dv_px: Float | None = optional(
        'truth',
        "The shadow center's offset from the body center along v, in detector pixels. A "
        'planted roll turns it with the body.',
        default=0.0,
        editor=EditorHint(minimum=-5000.0, maximum=5000.0, decimals=2, step=1.0),
    )
    du_px: Float | None = optional(
        'truth',
        "The shadow center's offset from the body center along u, in detector pixels.",
        default=0.0,
        editor=EditorHint(minimum=-5000.0, maximum=5000.0, decimals=2, step=1.0),
    )
    radius_km: Positive = required(
        'truth',
        "The shadow's radius, in km.",
        editor=EditorHint(minimum=0.01, maximum=100000.0, decimals=2, step=10.0),
    )
    darkness: Unit | None = optional(
        'truth',
        'The fraction of the surface brightness the shadow takes away; 1 is a black umbra.',
        default=DEFAULT_SHADOW_DARKNESS,
    )


@dataclass(frozen=True, kw_only=True)
class BodyTransit:
    """One transit on an ellipsoid body: a moon's disc, its shadow, or both.

    Both are drawn on the body's disc.  The shadow is the sharp circular mark that disc
    correlation and blob techniques can lock onto.

    Parameters:
        moon: The moon's disc.
        shadow: The moon's shadow.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    moon: BodyTransitMoon | None = optional(
        'truth',
        "A moon's disc drawn in front of the body.",
        when_absent='no moon disc',
    )
    shadow: BodyTransitShadow | None = optional(
        'truth',
        "A moon's shadow cast on the body.",
        when_absent='no shadow',
    )

    def __post_init__(self) -> None:
        """Refuse a transit that has neither a moon nor a shadow."""
        if self.moon is None and self.shadow is None:
            raise RuleError('a transit needs a moon, a shadow, or both', at=())


#: The body keys whose drawing follows a pole that only the sub-observer latitude tips:
#: a body with a nonzero ``sub_observer_lon_deg`` refuses a value for each that draws
#: something.
UNTURNED_ONLY_KEYS: tuple[str, ...] = (
    'atmosphere',
    'limb_relief_rms',
    'crater_fill',
    'albedo_texture',
    'disc_texture',
    'transits',
)


@dataclass(frozen=True, kw_only=True)
class Body(IdealizedBody):
    """A whole ``bodies`` entry: the idealized keys and the keys only the test knows.

    Parameters:
        range_km: The body's distance from the observer, in km.
        shape_model: The body's shape.
        mesh_lumpiness: A mesh body's relief amplitude.
        mesh_n_lat: A mesh body's latitude bands.
        mesh_n_lon: A mesh body's longitude divisions.
        mesh_seed: The seed of a mesh body's shape.
        mesh_detail_octaves: The higher-degree relief bands of a mesh body.
        crater_fill: The fraction of the surface the craters cover.
        crater_min_radius: The smallest crater radius, a fraction of semi-axis a.
        crater_max_radius: The largest crater radius, a fraction of semi-axis a.
        crater_power_law_exponent: The exponent of the crater radii's power law.
        crater_relief_scale: The crater depth scale.
        anti_aliasing: The limb supersampling.
        limb_relief_rms: The relief's RMS, a fraction of the radius.
        limb_relief_corr_deg: The relief's correlation length, in degrees.
        limb_roughness_rms: The RMS of the terrain too fine to resolve along the limb,
            a fraction of the radius.
        photometric_law: The surface scattering law.
        minnaert_k: The Minnaert exponent.
        normal_albedo: The surface's normal albedo, which multiplies the law's value.
        opposition_surge: The brightening near zero phase.
        shading: A mesh body's shading.
        pose_scatter: A mesh body's per-frame pose error.
        albedo_texture: The albedo noise field and spots.
        disc_texture: The latitude bands and storms.
        transits: The moons and shadows drawn on the disc.
        atmosphere: The haze layer above the surface.
        nav_override: The values the navigator is given in place of the body's.
        navigable: Whether the navigator is told about the body.
    """

    range_km: Positive = required(
        'idealized',
        "The body's distance from the observer, in km. A nearer body is drawn in front of "
        "a farther one, and a scene's ``spk_error`` moves each body in inverse proportion "
        "to it. The range times the frame's angular pixel scale is the body's km per pixel, "
        'which sets its size in pixels.',
        editor=EditorHint(minimum=0.001, maximum=1e9, decimals=3),
    )
    shape_model: ShapeModel | None = optional(
        'truth',
        "The body's shape: ``ellipsoid`` draws a triaxial ellipsoid, and "
        '``polyhedral_mesh`` draws an irregular mesh built from the ``mesh_*`` keys and '
        'posed by ``pose_euler_deg``.',
        default=DEFAULT_SHAPE_MODEL,
    )
    mesh_lumpiness: MeshLumpiness | None = optional(
        'truth',
        "A mesh body's relief amplitude: the relief that departs from an ellipsoid has an "
        'RMS of one eighth of it, as a fraction of the radius. At most 1, at which this '
        "relief alone keeps every vertex within twice the body's semi-axes.",
        default=DEFAULT_MESH_LUMPINESS,
        editor=EditorHint(minimum=0.0, maximum=MAX_MESH_LUMPINESS, decimals=3, step=0.01),
    )
    mesh_n_lat: MeshLatitudeBands | None = optional(
        'truth',
        "A mesh body's latitude bands, at least 2.",
        default=DEFAULT_MESH_N_LAT,
        editor=EditorHint(minimum=MIN_MESH_N_LAT, maximum=MAX_MESH_N_LAT),
        label='Mesh latitude bands',
    )
    mesh_n_lon: MeshLongitudeDivisions | None = optional(
        'truth',
        "A mesh body's longitude divisions, at least 3.",
        default=DEFAULT_MESH_N_LON,
        editor=EditorHint(minimum=MIN_MESH_N_LON, maximum=MAX_MESH_N_LON),
        label='Mesh longitude divisions',
    )
    mesh_seed: MeshSeed | None = optional(
        'truth',
        "The seed that chooses a mesh body's irregular shape.",
        default=0,
        editor=EditorHint(minimum=0, maximum=MAX_MESH_SEED),
    )
    mesh_detail_octaves: MeshDetailOctaves | None = optional(
        'truth',
        "The bands of higher harmonic degrees added to a mesh body's relief. The mesh "
        'needs more longitude divisions to show each band it adds.',
        default=0,
    )
    crater_fill: NonNeg | None = optional(
        'truth',
        "Roughly the fraction of an ellipsoid body's surface the craters cover; 0 draws none.",
        default=0.0,
        editor=EditorHint(minimum=0.0, maximum=10.0, decimals=3, step=0.01),
    )
    crater_min_radius: Positive | None = optional(
        'truth',
        'The smallest crater radius, as a fraction of semi-axis a. It is less than '
        '``crater_max_radius``, and an omitted bound takes its default in that '
        'comparison.',
        default=DEFAULT_CRATER_MIN_RADIUS,
        editor=EditorHint(minimum=0.01, maximum=0.25, decimals=3, step=0.005),
    )
    crater_max_radius: Positive | None = optional(
        'truth',
        'The largest crater radius, as a fraction of semi-axis a.',
        default=DEFAULT_CRATER_MAX_RADIUS,
        editor=EditorHint(minimum=0.01, maximum=0.25, decimals=3, step=0.005),
    )
    crater_power_law_exponent: CraterExponent | None = optional(
        'truth',
        'The exponent alpha of the crater radii distribution, ``p(R) ~ R**-alpha``, '
        'above 1, where the distribution can be normalized.',
        default=DEFAULT_CRATER_POWER_LAW_EXPONENT,
        editor=EditorHint(minimum=1.1, maximum=5.0, decimals=2, step=0.05),
        label='Crater power-law exponent',
    )
    crater_relief_scale: Float | None = optional(
        'truth',
        "The craters' depth scale.",
        default=DEFAULT_CRATER_RELIEF_SCALE,
        editor=EditorHint(minimum=0.0, maximum=3.0, decimals=3, step=0.01),
    )
    anti_aliasing: Unit | None = optional(
        'truth',
        "How finely the body's limb is supersampled: up to 4 times along each axis at 1, "
        'and not at all at 0. When the render oversamples, each render pixel on the limb of '
        'an ellipsoid body is sampled this finely. A mesh body is then not supersampled. '
        "The navigator's template is always drawn at full anti-aliasing.",
        default=DEFAULT_ANTI_ALIASING,
        editor=EditorHint(minimum=0.0, maximum=1.0, decimals=3, step=0.01),
        label='Anti-aliasing',
    )
    limb_relief_rms: LimbReliefRms | None = optional(
        'truth',
        "The RMS of the body's relief along the limb, as a fraction of the radius, at "
        'most 0.1, where the deepest point lies about half the radius below the smooth '
        'surface. An ellipsoid shows the relief in its outline, its slope shading, and '
        'its cast shadows, and a mesh in its vertices. Zero turns the relief off.',
        default=0.0,
        editor=EditorHint(minimum=0.0, maximum=MAX_LIMB_RELIEF_RMS, decimals=4, step=0.005),
        label='Limb relief RMS (of radius)',
    )
    limb_relief_corr_deg: LimbReliefCorrDeg | None = optional(
        'truth',
        "The relief's correlation length, in degrees of arc on the surface, at least 1. "
        'The cost of drawing the relief grows as the inverse cube of it.',
        default=DEFAULT_LIMB_RELIEF_CORR_DEG,
        editor=EditorHint(minimum=MIN_LIMB_RELIEF_CORR_DEG, maximum=180.0, decimals=1, step=1.0),
        label='Limb relief correlation (deg)',
    )
    limb_roughness_rms: LimbRoughnessRms | None = optional(
        'truth',
        "The RMS height of an ellipsoid body's terrain too fine to resolve along the "
        'limb, as a fraction of the radius, at most 0.01. The outline rises and falls '
        'by it over distances shorter than the blur, so the limb softens by it without '
        'a visible wobble. Zero leaves the outline sharp.',
        when_absent=(
            "the published limb roughness of the body the entry's ``name`` names, from "
            "the navigator's body-shape table, for a body with a published limb fit, "
            'or 0 for a body with none'
        ),
        editor=EditorHint(minimum=0.0, maximum=MAX_LIMB_ROUGHNESS_RMS, decimals=5, step=0.0005),
        label='Limb roughness RMS (of radius)',
    )
    photometric_law: PhotometricLaw | None = optional(
        'truth',
        "An ellipsoid body's surface scattering law. A body named in a row of the albedo "
        'table that carries Minnaert curves takes the Minnaert law when this key is left '
        "out. The navigator's template is always shaded with the Lambert law.",
        default=DEFAULT_PHOTOMETRIC_LAW,
    )
    minnaert_k: MinnaertK | None = optional(
        'truth',
        'The Minnaert exponent, which only the ``minnaert`` law reads. A body whose row of '
        'the albedo table carries Minnaert curves takes the exponent interpolated in '
        "wavelength between the curves that bracket the scene's wavelength when this key is "
        'left out.',
        default=DEFAULT_MINNAERT_K,
        editor=EditorHint(minimum=0.001, maximum=MAX_MINNAERT_K, decimals=3, step=0.05),
        label='Minnaert k',
    )
    normal_albedo: Positive | None = optional(
        'truth',
        "The surface's normal albedo: its I/F when lit and viewed head-on at zero phase, "
        "where every scattering law is 1, so it multiplies the law's value. The "
        "navigator's template is always shaded at unit brightness.",
        when_absent='the value derived from the albedo table for a body named in it, else 1',
        editor=EditorHint(minimum=0.001, maximum=4.0, decimals=3, step=0.01),
        label='Normal albedo',
    )
    opposition_surge: BodyOppositionSurge | None = optional(
        'truth',
        "The brightening of an ellipsoid body's surface near zero phase.",
        when_absent='no surge',
    )
    shading: MeshShading | None = optional(
        'truth',
        'How a mesh body is shaded: ``flat`` per face, or ``gouraud``, smoothly between vertices.',
        default=DEFAULT_SHADING,
    )
    pose_scatter: BodyPoseScatter | None = optional(
        'truth',
        "A per-frame error added to a mesh body's rendered pose.",
        when_absent='no scatter',
    )
    albedo_texture: BodyAlbedoTexture | None = optional(
        'truth',
        "An ellipsoid body's albedo texture: a multiplicative noise field and circular spots.",
        when_absent='no albedo texture',
    )
    disc_texture: BodyDiscTexture | None = optional(
        'truth',
        "An ellipsoid body's latitude bands and storm ovals, as on a giant planet.",
        when_absent='no disc texture',
    )
    transits: tuple[BodyTransit, ...] | None = optional(
        'truth',
        "Moons and their shadows drawn on an ellipsoid body's disc.",
        when_absent='no transits',
    )
    atmosphere: BodyAtmosphere | None = optional(
        'truth',
        "An ellipsoid body's haze layer, which softens its limb and adds a halo above it.",
        when_absent='a hard limb',
    )
    nav_override: IdealizedBody | None = optional(
        'truth',
        "The values the navigator is given in place of the body's own, for idealized "
        'keys only. The renderer ignores it and draws the true geometry, and each key it '
        "leaves out keeps the body's value.",
        when_absent="the body's own values",
        label="Navigator's override",
    )
    navigable: Bool | None = optional(
        'truth',
        'Whether the navigator is told about the body. A body set false is drawn, and it '
        "hides what lies behind it, but the navigator's view leaves it out entirely, so "
        'the navigator cannot model it.',
        default=True,
        label='Known to the navigator',
    )

    def effective_shape_model(self) -> ShapeModel:
        """The body's shape, with the declared default when the entry leaves it out.

        Returns:
            ``shape_model``, or :data:`DEFAULT_SHAPE_MODEL`.
        """
        return value_or(self.shape_model, DEFAULT_SHAPE_MODEL)

    def mesh_spec(self) -> MeshBodySpec:
        """The body's mesh shape and pose, with each key left out of the entry at its default.

        Returns:
            The spec built from the ``mesh_*`` keys and ``pose_euler_deg``.
        """
        return MeshBodySpec(
            lumpiness=value_or(self.mesh_lumpiness, DEFAULT_MESH_LUMPINESS),
            n_lat=value_or(self.mesh_n_lat, DEFAULT_MESH_N_LAT),
            n_lon=value_or(self.mesh_n_lon, DEFAULT_MESH_N_LON),
            seed=value_or(self.mesh_seed, 0),
            pose_euler_deg=value_or(self.pose_euler_deg, (0.0, 0.0, 0.0)),
            detail_octaves=value_or(self.mesh_detail_octaves, 0),
        )

    def __post_init__(self) -> None:
        """Refuse keys the body's shape ignores, a body of unknown size, and an empty crater band.

        Raises:
            RuleError: If the body sets a key not drawn by its shape model, sets a key
                not drawn for a body turned about its pole, leaves out ``semi_a_km`` or
                ``semi_b_km`` while missing from the body-shape table, or has an empty
                crater radius band.
        """
        if table_semi_axes_km(self.name) is None:
            for key in ('semi_a_km', 'semi_b_km'):
                if getattr(self, key) is None:
                    raise RuleError(
                        'is required unless the body-shape table lists the body by its name '
                        'with radii',
                        at=(key,),
                        reads=('name', key),
                    )
        if self.shape_model == 'polyhedral_mesh':
            refused = [key for key in MESH_UNSUPPORTED_KEYS if getattr(self, key) is not None]
            if refused:
                raise RuleError(mesh_unsupported_message(refused), at=(), reads=refused)
            override = self.nav_override
            if override is not None:
                ignored = [
                    key for key in MESH_UNSUPPORTED_KEYS if getattr(override, key, None) is not None
                ]
                if ignored:
                    raise RuleError(
                        mesh_override_unsupported_message(ignored),
                        at=('nav_override',),
                        reads=[('nav_override', key) for key in ignored],
                    )
        else:
            refused = [key for key in ELLIPSOID_UNSUPPORTED_KEYS if getattr(self, key) is not None]
            if refused:
                raise RuleError(ellipsoid_unsupported_message(refused), at=(), reads=refused)
            override = self.nav_override
            if override is not None:
                ignored = [
                    key
                    for key in ELLIPSOID_UNSUPPORTED_KEYS
                    if getattr(override, key, None) is not None
                ]
                if ignored:
                    raise RuleError(
                        ellipsoid_override_unsupported_message(ignored),
                        at=('nav_override',),
                        reads=[('nav_override', key) for key in ignored],
                    )
            if value_or(self.sub_observer_lon_deg, 0.0) != 0.0:
                turned = [key for key in UNTURNED_ONLY_KEYS if getattr(self, key)]
                if turned:
                    raise RuleError(
                        f'a body turned about its pole by sub_observer_lon_deg does not draw '
                        f'{", ".join(turned)}; set sub_observer_lon_deg to 0 or leave '
                        f'{"it" if len(turned) == 1 else "them"} out',
                        at=('sub_observer_lon_deg',),
                        reads=('sub_observer_lon_deg', *turned),
                    )
        if self.crater_min_radius is None and self.crater_max_radius is None:
            return
        low = (
            DEFAULT_CRATER_MIN_RADIUS if self.crater_min_radius is None else self.crater_min_radius
        )
        high = (
            DEFAULT_CRATER_MAX_RADIUS if self.crater_max_radius is None else self.crater_max_radius
        )
        if low >= high:
            raise RuleError(
                f'crater_min_radius must be less than crater_max_radius; got {low!r} >= '
                f'{high!r} (an omitted bound takes its default, {DEFAULT_CRATER_MIN_RADIUS} '
                f'or {DEFAULT_CRATER_MAX_RADIUS})',
                at=(),
                reads=('crater_min_radius', 'crater_max_radius'),
            )

    def navigator_name(self, index: int) -> str | None:
        """The body's name as given to the navigator.

        Parameters:
            index: The body's position in the scene's list.

        Returns:
            None for a body withheld from the navigator.  For any other body, the name
            given by its ``nav_override`` when it sets one, or else its name in the scene.
        """
        if self.navigable is False:
            return None
        override = self.nav_override
        if override is not None and override.name is not None:
            return override.name
        return self.name_at(index)

    def limb_roughness(self) -> float:
        """The body's limb roughness, a fraction of the radius, with the published default.

        Returns:
            ``limb_roughness_rms`` when the entry sets it, otherwise the published
            roughness of the body its ``name`` names, or 0.0 for a body with none.
        """
        return value_or(self.limb_roughness_rms, default_limb_roughness_rms(self.name))


@dataclass(frozen=True)
class BodyPhotometry:
    """How a body is shaded and how bright it is, as the scene's renderer resolves it.

    Parameters:
        law: The photometric law, one of :data:`PHOTOMETRIC_LAWS`.
        minnaert_k: The Minnaert exponent, which only the Minnaert law reads.
        normal_albedo: The normal albedo the body states, or None when it states none.
        curves: The measured Minnaert curves of the body's row that give its normal albedo
            at the scene's phase, each with its weight, or None when the body states a
            normal albedo or is not drawn with the curves' law and weighted exponent.
        phase_profile: The phase profile followed by ``curves`` outside their measured
            ranges, or None when ``curves`` is None.
    """

    law: str
    minnaert_k: float
    normal_albedo: float | None
    curves: WeightedMinnaertCurves | None
    phase_profile: MinnaertPhaseProfile | None


@dataclass(frozen=True)
class Planetshine:
    """The sunlight reflected by a scene's planet onto a body, as the renderer adds it.

    Parameters:
        light: The planet's direction and phase seen from the body.
        irradiance: The largest irradiance given by the planet to a surface element of
            any orientation, over the Sun's on a surface facing the Sun.
        table: The irradiance on a surface of each orientation over ``irradiance``, in the
            body's observer frame.
    """

    light: PlanetLight
    irradiance: float
    table: IrradianceTable

    @property
    def facing_irradiance(self) -> float:
        """The planet's irradiance on a surface facing the planet's center."""
        return self.irradiance * float(self.table.values[0, 0])


@dataclass(frozen=True, kw_only=True)
class LitBody(Body):
    """A scene body with the light of the scene's Sun on it, as the renderer draws it.

    A scene never states these two angles of a body: the Sun gives them (see
    :meth:`~spindoctor.sim.scene.idealized.IdealizedBody.light_angles`), and a roll
    turns the first.

    Parameters:
        illumination_angle: The image-plane direction of the light, in degrees.
        phase_angle: The phase angle, in degrees.
        photometry: The body's resolved law, exponent, and albedo.
        view: The pinhole camera that sees the body, on the render grid, or None for the
            orthographic view.
        km_per_pixel: The km spanned by one pixel of the render grid at the body, which turns
            the body's km semi-axes into its drawn size in pixels.
        planetshine: The light of the scene's planet on the body, or None for the planet
            itself and for a scene that does not state one.
    """

    illumination_angle: float = 0.0
    phase_angle: float = 0.0
    photometry: BodyPhotometry
    view: BodyView | None = None
    km_per_pixel: float
    planetshine: Planetshine | None = None

    @classmethod
    def lit(
        cls,
        body: Body,
        *,
        illumination_angle: float,
        phase_angle: float,
        photometry: BodyPhotometry,
        km_per_pixel: float,
    ) -> Self:
        """The body with the light on it.

        Parameters:
            body: The scene body.
            illumination_angle: The image-plane direction of the light, in degrees.
            phase_angle: The phase angle, in degrees.
            photometry: The body's resolved law, exponent, and albedo.
            km_per_pixel: The km spanned by one pixel of the render grid at the body.

        Returns:
            The body, with every key of ``body``, the two angles, the photometry, and the
            scale, and with the view and the planetshine left out.
        """
        keys = {field.name: getattr(body, field.name) for field in fields(Body)}
        return cls(
            **keys,
            illumination_angle=illumination_angle,
            phase_angle=phase_angle,
            photometry=photometry,
            km_per_pixel=km_per_pixel,
        )

    def drawn_semi_axes_px(self) -> tuple[float, float, float]:
        """The body's three semi-axes, in pixels of the render grid.

        Returns:
            Semi-axes a, b, and c in km divided by ``km_per_pixel``.
        """
        return self.semi_axes_px(self.km_per_pixel)
