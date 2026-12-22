"""Field helpers every reader of a sim scene shares.

The renderer, the validator, the scene editor, the shared helpers, and the idealized
scene types all read scene keys through these helpers, so they agree on what a key
means.  :func:`value_or` reads a field of a typed block, or its default when the scene
leaves the key out.  :func:`default_body_name`, :func:`default_star_name`, and
:func:`default_ring_feature_name` give the name that an unnamed body, star, or ring
feature takes from its position in its list.  :func:`default_limb_roughness_rms` gives the
limb roughness a body takes when its entry leaves it out.  The roughness comes from the
navigator's body-shape table, for a body with a published limb fit.
The tables here say which side an edge or ramp fills by default
(:data:`RING_SIDE_DEFAULTS`), which body keys only one shape model consumes
(:data:`MESH_UNSUPPORTED_KEYS`, :data:`ELLIPSOID_UNSUPPORTED_KEYS`) with the sentences
that refuse them, and what each ring-plane length and angle key holds
(:data:`RING_KEY_DESCRIPTIONS`).

The module imports only the configuration from the rest of SpinDoctor, so the idealized
scene types and the shared helpers may import it; :mod:`spindoctor.sim` explains the
rule.
"""

from collections.abc import Iterable
from typing import TYPE_CHECKING, TypeVar

from spindoctor.config import DEFAULT_CONFIG, Config

if TYPE_CHECKING:
    from spindoctor.config.sections_models import AlbedoMinnaertCurve, BodyAlbedoEntry

T = TypeVar('T')

#: The readout binning of a scene that leaves ``detector.binning`` out: the native
#: readout, one native pixel per frame pixel.
DEFAULT_BINNING = 1

# The largest limb-roughness RMS (a fraction of the body radius) a scene may
# command.  The roughness is terrain too fine to resolve along the limb, so it
# belongs well below the resolved relief's range: the Saturnian moons' limbs
# measure 0.0009 to 0.0026 of their radii.
MAX_LIMB_ROUGHNESS_RMS = 0.01

# Body keys the polyhedral-mesh render path does not consume: the ellipsoid
# renderer's crater carving, photometric laws, limb roughness, and
# surface texture, the ellipsoid-frame atmosphere halo (whose geometry is
# built from rotation_z / sub_observer_lat_deg around the ellipse, which a mesh's
# arbitrary Euler pose and lumpy limb do not follow), and the ellipsoid's
# sub-observer latitude (a mesh body is turned by its Euler pose instead).  A mesh body giving one
# of these a value would silently render without it, so the validator refuses
# all of them on a mesh body.  A mesh body's appearance vocabulary is shading,
# limb_relief_*, mesh_detail_octaves, and pose_scatter.  The sim editor reads this
# table too:
# a mesh body disables every control that writes one of these keys.
MESH_UNSUPPORTED_KEYS: tuple[str, ...] = (
    'atmosphere',
    'photometric_law',
    'minnaert_k',
    'opposition_surge',
    'albedo_texture',
    'disc_texture',
    'transits',
    'crater_fill',
    'crater_min_radius',
    'crater_max_radius',
    'crater_power_law_exponent',
    'crater_relief_scale',
    'limb_roughness_rms',
    'sub_observer_lat_deg',
)


def mesh_unsupported_message(keys: Iterable[str]) -> str:
    """The sentence that refuses ellipsoid-only appearance keys on a mesh body.

    The scene validator raises it, prefixed with the scene source and the body's
    label, when a ``polyhedral_mesh`` body gives keys from
    :data:`MESH_UNSUPPORTED_KEYS` a value.

    Parameters:
        keys: The refused keys to name; the sentence lists them sorted.

    Returns:
        The sentence, such as ``"['minnaert_k', 'photometric_law'] are not
        supported on polyhedral_mesh bodies (...)"``.
    """
    return (
        f'{sorted(keys)} are not supported on polyhedral_mesh bodies (the mesh '
        f'renderer would silently ignore them); a mesh body carries the shading, '
        f'limb_relief_*, mesh_detail_octaves, and pose_scatter appearance keys'
    )


# Body keys only the polyhedral-mesh render path consumes: the rasterizer's
# smooth-shading mode, the higher-degree relief bands added to the mesh, and the
# per-frame pose error.  The ellipsoid renderer never reads them, so the
# validator refuses all of them on an ellipsoid body (a body without a
# shape_model is one).  The navigator's own mesh, when a nav_override
# makes it one, takes its geometry from that override.  The sim editor reads
# this table too: switching a body to an ellipsoid moves these keys out of the
# scene.
ELLIPSOID_UNSUPPORTED_KEYS: tuple[str, ...] = (
    'shading',
    'mesh_detail_octaves',
    'pose_scatter',
)


def ellipsoid_unsupported_message(keys: Iterable[str]) -> str:
    """The sentence that refuses mesh-only keys on an ellipsoid body.

    The scene validator raises it, prefixed with the scene source and the body's
    label, when an ellipsoid body gives keys from
    :data:`ELLIPSOID_UNSUPPORTED_KEYS` a value.

    Parameters:
        keys: The refused keys to name; the sentence lists them sorted.

    Returns:
        The sentence, such as ``"['shading'] are not supported on ellipsoid
        bodies (...)"``.
    """
    return (
        f'{sorted(keys)} are not supported on ellipsoid bodies (the ellipsoid '
        f'renderer would silently ignore them); set shape_model: polyhedral_mesh '
        f'to use them'
    )


# The 'side' an edge or ramp takes when the key is absent.  An edge's default
# 'in' fills every radius inward of its orbit (the sheet bounded by its outer
# edge); a ramp's default 'out' rises outward from zero at its orbit.
RING_SIDE_DEFAULTS: dict[str, str] = {'edge': 'in', 'ramp': 'out'}


def value_or(value: T | None, default: T) -> T:
    """Read a field of a typed scene block, or its default when the scene leaves it out.

    A typed block holds None for a key the scene leaves out, and the renderer reads such
    a field here with the default its declaration gives.

    Parameters:
        value: The field's value, or None.
        default: The value an absent key takes.

    Returns:
        ``value``, or ``default`` when it is None.
    """
    return default if value is None else value


def default_body_name(index: int) -> str:
    """The name a scene body takes when its entry leaves ``name`` out.

    The renderer keys a body's truth records by this name, the validator refuses two
    bodies that share one, and the scene editor finds a body's truth records by it.

    Parameters:
        index: The entry's zero-based position in the scene's ``bodies`` list.

    Returns:
        ``SIM-BODY-<index + 1>``, such as ``SIM-BODY-1`` for the first entry.
    """
    return f'SIM-BODY-{index + 1}'


def default_star_name(index: int) -> str:
    """The name a scene star takes when its entry leaves ``name`` out.

    The star's catalog record carries this name on both sides of the information
    boundary, and the scene editor titles the star's tab with it.

    Parameters:
        index: The entry's zero-based position in the scene's ``stars`` list.

    Returns:
        ``SIM-<index + 1>``, such as ``SIM-1`` for the first entry.
    """
    return f'SIM-{index + 1}'


def default_ring_feature_name(index: int) -> str:
    """The name a ring feature takes when its entry leaves ``name`` out.

    The validator refuses two features that share a name, and the scene editor titles
    the feature's tab with it.

    Parameters:
        index: The entry's zero-based position in the ring system's ``features`` list.

    Returns:
        ``RING-FEATURE-<index + 1>``, such as ``RING-FEATURE-1`` for the first entry.
    """
    return f'RING-FEATURE-{index + 1}'


def default_limb_roughness_rms(name: str | None, config: Config | None = None) -> float:
    """The limb roughness an ellipsoid body takes when its entry leaves the key out.

    A body named after an entry of the navigator's body-shape table, compared without
    regard to case, takes that entry's ``ellipsoid_rms_residual_km`` divided by the mean
    of its ``radii_km``, when the entry's residual basis is ``limb_fit`` and its shape
    class is not irregular (an irregular body is drawn as a mesh, which refuses the key).
    A residual over :data:`MAX_LIMB_ROUGHNESS_RMS` is capped there, the most the scene
    key accepts.  Any other body is smooth: the table's other bases (an IAU table column
    and a stated estimate) are not measured limb fits.  The table's entry is read as it
    stands, never the navigator's built-in fallbacks.  The renderer and the scene editor
    both read the default here.

    Parameters:
        name: The body's ``name`` key, or None when the entry leaves it out.
        config: The navigator configuration to read; defaults to ``DEFAULT_CONFIG``.

    Returns:
        The roughness as a fraction of the mean radius, or 0.0.
    """
    if name is None:
        return 0.0
    table = (DEFAULT_CONFIG if config is None else config).sky.bodies.shape
    entry = table.get(name.upper())
    if (
        entry is None
        or entry.ellipsoid_rms_residual_basis != 'limb_fit'
        or entry.ellipsoid_rms_residual_km is None
        or entry.radii_km is None
        or entry.shape_class_hint in ('irregular', 'highly_irregular')
    ):
        return 0.0
    rough = float(entry.ellipsoid_rms_residual_km) / (sum(entry.radii_km) / 3.0)
    return min(rough, MAX_LIMB_ROUGHNESS_RMS)


#: The configuration that the digest was taken from, and the digest.  The configuration
#: is kept so that a later configuration cannot take the same identity.
_DIGEST_OF: tuple[object, str] | None = None


def configuration_digest() -> str:
    """The digest of the resolved configuration, taken once for each configuration installed.

    The render cache keys on it, because a render reads the albedo table and other
    configured values that a scene does not state.  The renderer imports no configuration,
    so it reads the digest here.

    Returns:
        The sha256 digest that :meth:`~spindoctor.config.Config.resolved_config_hash` gives.
    """
    global _DIGEST_OF
    nav_config = DEFAULT_CONFIG.nav_config
    if _DIGEST_OF is None or _DIGEST_OF[0] is not nav_config:
        _DIGEST_OF = (nav_config, DEFAULT_CONFIG.resolved_config_hash())
    return _DIGEST_OF[1]


def body_albedo_row(name: str | None, config: Config | None = None) -> 'BodyAlbedoEntry | None':
    """The albedo table's row for a body, or None when the body has none.

    The row is looked up by the body's ``name`` key, compared without regard to case.
    The renderer and the scene editor both read the table here, since the renderer
    imports no configuration.

    Parameters:
        name: The body's ``name`` key, or None when the entry leaves it out.
        config: The configuration to read; defaults to ``DEFAULT_CONFIG``.

    Returns:
        The published row of the ``sky.bodies.albedo`` table, or None.
    """
    if name is None:
        return None
    return (DEFAULT_CONFIG if config is None else config).sky.bodies.albedo.get(name.upper())


def body_minnaert_curve(
    name: str | None, filter_name: str | None, config: Config | None = None
) -> 'AlbedoMinnaertCurve | None':
    """The measured Minnaert curve a body's albedo row carries for a filter.

    Parameters:
        name: The body's ``name`` key, or None when the entry leaves it out.
        filter_name: The scene's filter combination, or None for a camera without a filter
            table.
        config: The configuration to read; defaults to ``DEFAULT_CONFIG``.

    Returns:
        The curve, or None when the body is not a row of the table, its row carries no
        Minnaert curves, or none is for the filter.
    """
    entry = body_albedo_row(name, config)
    curves = None if entry is None else entry.minnaert_curves
    return None if curves is None or filter_name is None else curves.get(filter_name)


# What each ring-plane length and angle key the sim editor's tooltips describe
# holds, per block.  Each of these keys names its unit.  A ring-plane pixel is
# a distance in the ring plane in detector pixels: it projects to that many
# image pixels along the line of nodes, and is foreshortened by sin(B) across
# it.  A length given in km is that many ring-plane pixels times the ring
# system's km per ring-plane pixel.  Block paths drop list indices ('ring_system.features'
# covers every feature entry).
RING_KEY_DESCRIPTIONS: dict[str, dict[str, str]] = {
    'ring_system.features': {
        'width_px': 'the radial width, in ring-plane pixels',
        'width_km': 'the radial width, in km',
        'fwhm_px': "the 'envelope' Gaussian's full width at half maximum, in ring-plane pixels",
        'fwhm_km': "the 'envelope' Gaussian's full width at half maximum, in km",
        'profile': "the 'envelope' tabulated shape, a list of samples",
        'wavelength_px': "the 'wave' train's radial wavelength, in ring-plane pixels",
        'density_wave_damping_px': (
            "the 'wave' train's radial e-folding length, in ring-plane pixels"
        ),
    },
    'ring_system.features.profile': {
        'offset_px': "the sample's radius, in ring-plane pixels outward of the orbit",
        'offset_km': "the sample's radius, in km outward of the orbit",
        'level': "the sample's relative optical depth",
    },
    'ring_system.features.orbit': {
        'a_px': 'the semimajor axis, in ring-plane pixels',
        'a_km': 'the semimajor axis, in km',
        'ae_px': 'the eccentricity times the semimajor axis, in ring-plane pixels',
        'ae_km': 'the eccentricity times the semimajor axis, in km',
        'long_peri_deg': 'the pericenter longitude, in degrees from the ascending node',
        'rate_peri_deg_per_day': 'the pericenter precession rate, in degrees per day',
    },
    'ring_system.features.orbit.modes': {
        'amp_px': 'the radial amplitude, in ring-plane pixels',
        'amp_km': 'the radial amplitude, in km',
        'peri_deg': (
            "the longitude of one of the mode's abs(m) pericenters at the ring epoch, in degrees "
            'from the ascending node; for m = 0 it is the phase of the breathing, and at 0 '
            'the edge is at its smallest radius'
        ),
        'pattern_speed_deg_per_day': (
            "the rate at which the mode's pericenter longitude turns, or for m = 0 the rate "
            'at which the breathing phase advances, in degrees per day'
        ),
    },
    'ring_system.features.orbit.inclination_modes': {
        'amp_px': 'the vertical amplitude, in ring-plane pixels',
        'amp_km': 'the vertical amplitude, in km',
        'node_deg': (
            "the longitude of one of the mode's m ascending nodes at the ring epoch, in "
            'degrees from the ascending node of the ring plane'
        ),
        'pattern_speed_deg_per_day': (
            "the rate at which the mode's node longitude turns, in degrees per day"
        ),
    },
    'ring_system.features.orbit.edge_wave': {
        'amp_px': 'the radial amplitude at the launch longitude, in ring-plane pixels',
        'wavelength_px': (
            'the azimuthal wavelength as an arc length along the orbit, in ring-plane pixels'
        ),
        'edge_wave_damping_deg': (
            'the azimuthal e-folding length, in degrees of downstream longitude'
        ),
        'lam0_deg': 'the launch longitude, in degrees from the ascending node',
    },
    'ring_system.features.orbit_error.extra_modes': {
        'amp_px': 'the planted radial amplitude, in ring-plane pixels',
        'amp_km': 'the planted radial amplitude, in km',
        'peri_deg': (
            "the longitude of one of the mode's abs(m) pericenters at the ring epoch, in degrees "
            'from the ascending node; for m = 0 it is the phase of the breathing, and at 0 '
            'the edge is at its smallest radius'
        ),
        'pattern_speed_deg_per_day': (
            "the rate at which the mode's pericenter longitude turns, or for m = 0 the rate "
            'at which the breathing phase advances, in degrees per day'
        ),
    },
    'ring_system.features.orbit_error.edge_wave': {
        'amp_px': 'the planted radial amplitude at the launch longitude, in ring-plane pixels',
        'wavelength_px': (
            'the azimuthal wavelength as an arc length along the orbit, in ring-plane pixels'
        ),
        'edge_wave_damping_deg': (
            'the azimuthal e-folding length, in degrees of downstream longitude'
        ),
        'lam0_deg': 'the launch longitude, in degrees from the ascending node',
    },
    'ring_system.features.shape_error': {
        'delta_width_px': "the error in the band's radial width, in ring-plane pixels",
        'delta_width_km': "the error in the band's radial width, in km",
        'delta_fwhm_px': (
            "the error in the Gaussian envelope's full width at half maximum, in ring-plane pixels"
        ),
        'delta_fwhm_km': "the error in the Gaussian envelope's full width at half maximum, in km",
    },
    'ring_system.features.shape_error.profile_errors': {
        'delta_offset_px': "the error in the sample's radius, in ring-plane pixels",
        'delta_offset_km': "the error in the sample's radius, in km",
    },
    'ring_system.azimuthal.modulation': {
        'brightness_peak_longitude_deg': (
            'the longitude of a brightness peak, in degrees from the ascending node'
        ),
    },
    'ring_system.azimuthal.spokes': {
        'r_inner_px': 'the inner radius of the spoke band, in ring-plane pixels',
        'r_outer_px': 'the outer radius of the spoke band, in ring-plane pixels',
    },
    'ring_system.moonlets': {
        'a_px': "the moonlet's orbit radius, in ring-plane pixels",
    },
}


def ring_key_description(block: str, key: str) -> str:
    """What a ring key holds, read from :data:`RING_KEY_DESCRIPTIONS`.

    Parameters:
        block: A block path that is a key of :data:`RING_KEY_DESCRIPTIONS`, such
            as ``'ring_system.features.orbit'``.
        key: A key the table describes in that block, such as ``'a_px'``.

    Returns:
        The key's description, such as ``'the semimajor axis, in ring-plane
        pixels'``.

    Raises:
        KeyError: If the table doesn't describe ``key`` in ``block``.
    """
    descriptions = RING_KEY_DESCRIPTIONS[block]
    if key not in descriptions:
        raise KeyError(f'{block}.{key} is not in RING_KEY_DESCRIPTIONS')
    return descriptions[key]


def ring_key_sentence(block: str, key: str, *, more: str = '') -> str:
    """What a ring key holds, as a sentence, followed by more sentences if given.

    The typed ring blocks declare these keys with this sentence, so the scene schema
    reference and the editor's tooltip say the same thing.

    Parameters:
        block: A block path that is a key of :data:`RING_KEY_DESCRIPTIONS`.
        key: A key the table describes in that block.
        more: Sentences to follow the description, or an empty string.

    Returns:
        The description with its first letter capitalized and a period added, such as
        ``'The semimajor axis, in ring-plane pixels.'``, then ``more``.

    Raises:
        KeyError: If the table doesn't describe ``key`` in ``block``.
    """
    text = ring_key_description(block, key)
    sentence = f'{text[0].upper()}{text[1:]}.'
    return f'{sentence} {more}' if more else sentence
