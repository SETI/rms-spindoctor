"""The navigator configuration as one typed object, and its sections.

:func:`~spindoctor.config.config.load_nav_config` parses the whole merged configuration
into a :class:`NavConfig` through the schema core (:func:`spindoctor.schema.parse`).
Each top-level group or section is a field of it, and each section of a group is a field
of the group.  A group or section here is a frozen dataclass, and each of its fields
gives a key's type and range.  A key that has no default is required, and its value
lives in the packaged YAML files only.

The five groups are ``deployment``, ``sky``, ``instruments``, ``navigation``, and
``products``.  The ``navigation`` group's ``techniques`` section has its fields from the
technique registry (:mod:`spindoctor.nav_technique.confidence_config`), the ``products``
group's ``pds4`` section from the dataset registry
(:func:`spindoctor.dataset.pds4_config_keys`), and the ``instruments`` group a section
for each camera section the files hold
(:func:`~spindoctor.config.sections_camera.camera_sections`), so the type to parse is
:func:`nav_config_type`, which adds them.

The module imports the types of the sections it holds, and those import the
configuration package, so :mod:`spindoctor.config.config` imports this module only
when it loads a configuration.
"""

import dataclasses
import functools
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, ClassVar

from spindoctor.config.logging_keys import LoggingSection
from spindoctor.config.sections_camera import CameraBlock, camera_sections
from spindoctor.config.sections_models import (
    BodiesSection,
    BodyAlbedoEntry,
    BodyShapeEntry,
    FeatureEmissionSection,
    StarsSection,
    TitanSection,
)
from spindoctor.config.sections_products import BackplanesSection, Pds4Section, pds4_section_type
from spindoctor.config.sections_rings import RingsSection
from spindoctor.dataset import pds4_config_keys
from spindoctor.feature.reliability import FeatureReliabilityGate
from spindoctor.nav_orchestrator.ensemble import EnsembleConfig
from spindoctor.nav_records.tuning import TreeTuning
from spindoctor.nav_technique.confidence_config import (
    TechniquesSection,
    shipped_techniques,
    techniques_section_type,
)
from spindoctor.nav_technique.nav_technique import NavTechnique
from spindoctor.schema import SCHEMA_CONFIG, RuleError, Str

__all__ = [
    'DeploymentGroup',
    'EnvironmentSection',
    'InstrumentsGroup',
    'NavConfig',
    'NavigationGroup',
    'OrchestratorSection',
    'ProductsGroup',
    'SkyGroup',
    'nav_config_type',
]


@dataclass(frozen=True)
class EnvironmentSection:
    """The ``environment`` section: where a deployment keeps its files.

    Every key is optional, and a key left out reads as None; the packaged file leaves
    them all unset.  A reader resolves each location from its command line, from here, and from
    an environment variable.  Each reader applies its own order, and the helpers in
    :mod:`spindoctor.config.config_helper` define the usual one: command line, then this
    section, then the environment variable.

    Parameters:
        pds3_holdings_root: The root directory or URL of the PDS3 holdings that images
            are read from.
        nav_results_root: The root directory or URL navigation results are written to.
        backplane_results_root: The root directory or URL backplanes are written to.
        bundle_results_root: The root directory or URL PDS4 bundles are written to.
        log_root: The root directory or URL logs are written to.
        results_index_db: The connection URL of the results index, or ``none`` for no
            results index.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    pds3_holdings_root: Str | None = None
    nav_results_root: Str | None = None
    backplane_results_root: Str | None = None
    bundle_results_root: Str | None = None
    log_root: Str | None = None
    results_index_db: Str | None = None


@dataclass(frozen=True)
class DeploymentGroup:
    """The ``deployment`` group: where a deployment keeps its files, how it logs, and how
    it reads a results tree.

    Nothing here changes what the pipeline computes, so
    :meth:`~spindoctor.config.config.Config.resolved_config_hash` leaves the whole group
    out.

    Parameters:
        environment: The ``environment`` section.  The packaged file leaves its
            locations unset.
        logging: The ``logging`` section.
        results_tree: The ``results_tree`` section.
        truetype_font_dir: The directory searched for the TrueType fonts that annotation
            text is drawn in.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    environment: EnvironmentSection
    logging: LoggingSection
    results_tree: TreeTuning
    truetype_font_dir: Str


@dataclass(frozen=True)
class SkyGroup:
    """The ``sky`` group: what the navigator knows about the bodies, rings, and stars it
    looks for.

    Parameters:
        planets: The SPICE names of the planets the navigator knows.
        satellites: Each planet's satellites, keyed by the planet's SPICE name.
        bodies: The ``bodies`` section.
        body_shape: The body-shape table, keyed by each body's SPICE name.
        body_albedo: The albedo table, keyed by each body's SPICE name.
        rings: The ``rings`` section, with each planet's ring catalog.
        titan: The ``titan`` section.
        stars: The ``stars`` section.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    planets: tuple[Str, ...]
    satellites: dict[Str, tuple[Str, ...]]
    bodies: BodiesSection
    body_shape: dict[Str, BodyShapeEntry]
    body_albedo: dict[Str, BodyAlbedoEntry]
    rings: RingsSection
    titan: TitanSection
    stars: StarsSection


@dataclass(frozen=True)
class ProductsGroup:
    """The ``products`` group: the backplanes and the PDS4 bundles made from the results.

    The ``pds4`` field is declared here by its base type, which has no fields, so this
    class is never parsed itself: :func:`nav_config_type` builds a subclass whose
    ``pds4`` field has the section type for the registered datasets' bundles.

    Parameters:
        backplanes: The ``backplanes`` section.
        pds4: The ``pds4`` section: each bundle's entry, keyed by its dataset class's
            ``PDS4_CONFIG_KEY``.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    backplanes: BackplanesSection
    pds4: Pds4Section


@dataclass(frozen=True)
class InstrumentsGroup:
    """The ``instruments`` group: the per-camera settings of each instrument.

    Every section of the group holds camera blocks: one
    :class:`~spindoctor.config.sections_camera.CameraBlock` for a section that is one
    camera's block, or a mapping of camera name to block for a section that holds several
    cameras.  The sections are found in the configuration rather than declared, so this
    class has no fields and is never parsed itself: :func:`nav_config_type` builds a
    subclass with a field for each section, and lists their names in
    :attr:`CAMERA_SECTIONS`.  :meth:`camera_block` gives one camera's block.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    CAMERA_SECTIONS: ClassVar[tuple[str, ...]] = ()
    """The names of the sections of the group, each a field of the type."""

    def camera_block(self, section: str, camera: str | None = None) -> CameraBlock:
        """Return one camera's block.

        Parameters:
            section: The camera section, one of :attr:`CAMERA_SECTIONS`.
            camera: The camera's name inside a section that holds several cameras; None
                for a section that is one camera's block.

        Returns:
            The camera's block.

        Raises:
            KeyError: If ``section`` is not a camera section, does not hold a camera
                named ``camera``, or is one camera's block and ``camera`` is given.
        """
        if section not in self.CAMERA_SECTIONS:
            raise KeyError(f'{section!r} is not a camera section of the configuration')
        value: CameraBlock | dict[str, CameraBlock] = getattr(self, section)
        if isinstance(value, CameraBlock):
            if camera is not None:
                raise KeyError(f"{section} is one camera's block; it has no camera {camera!r}")
            return value
        if camera not in value:
            raise KeyError(f'{section} has no camera {camera!r}; it has {sorted(value)}')
        return value[camera]


@dataclass(frozen=True)
class OrchestratorSection:
    """The ``orchestrator`` section: the settings the orchestrator applies to every image.

    Parameters:
        ensemble: The ensemble combine's tunables and confidence tiers.
        reliability_gate: The least reliability each feature type needs to reach a
            technique.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    ensemble: EnsembleConfig
    reliability_gate: FeatureReliabilityGate


@dataclass(frozen=True)
class NavigationGroup:
    """The ``navigation`` group: how features are emitted, matched, and combined.

    The ``techniques`` field is declared here by its base type, which leaves out the
    block of each shipped technique, so this class is never parsed itself:
    :func:`nav_config_type` builds a subclass whose ``techniques`` field has the section
    type for the shipped techniques.

    Parameters:
        techniques: The ``techniques`` section: each technique's confidence formula and
            tuning, and the correlation's upsample factor.
        feature_emission: The ``feature_emission`` section.
        orchestrator: The ``orchestrator`` section.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    techniques: TechniquesSection
    feature_emission: FeatureEmissionSection
    orchestrator: OrchestratorSection


@dataclass(frozen=True)
class NavConfig:
    """The navigator configuration, parsed: one field for each top-level group or section.

    Each field is named as the files write it, so the key path of a problem found while
    parsing starts at the group's name, as in ``sky.bodies.geometric_albedo``.  The whole
    merged configuration is parsed into it, so a top-level key that is not a field is
    refused as an unknown key.

    A mapping keyed by planet must name only planets of ``sky.planets``, as SPICE spells
    them, so a key in lower case or misspelled is refused rather than left unread.  A
    mapping keyed by body, ``sky.bodies.geometric_albedo``, ``sky.body_shape``, or
    ``sky.body_albedo``, must
    spell each body in upper case, for the same reason.

    The ``instruments``, ``navigation``, and ``products`` groups are declared here by base
    types, which leave out what the registries and the camera files add, so this class is
    never parsed itself: :func:`nav_config_type` returns the type to parse.  That type is
    a subclass, so it inherits the key rules above.  :meth:`camera_block` gives one
    camera's block from the ``instruments`` group.

    Parameters:
        sky: The ``sky`` group.
        deployment: The ``deployment`` group.
        instruments: The ``instruments`` group.
        navigation: The ``navigation`` group.
        products: The ``products`` group.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    sky: SkyGroup
    deployment: DeploymentGroup
    instruments: InstrumentsGroup
    navigation: NavigationGroup
    products: ProductsGroup

    def __post_init__(self) -> None:
        """Refuse a planet, satellite, or body key not in upper case, and a planet key
        that is not a planet of ``sky.planets``.

        Every reader looks a planet or body up by its upper-case SPICE name, so a
        lower-case name would be accepted and never read, even where ``sky.planets`` lists
        it the same way.
        """
        sky = self.sky
        keyed_by_body: tuple[tuple[tuple[str, ...], Iterable[str]], ...] = (
            (('sky', 'bodies', 'geometric_albedo'), sky.bodies.geometric_albedo),
            (('sky', 'body_shape'), sky.body_shape),
            (('sky', 'body_albedo'), sky.body_albedo),
        )
        for at, bodies in keyed_by_body:
            for body in bodies:
                if body != body.upper():
                    raise RuleError(
                        f'{body!r} is not in upper case; a body is written in upper case, as '
                        'SPICE spells it',
                        at=(*at, body),
                    )
        for index, name in enumerate(sky.planets):
            if name != name.upper():
                raise RuleError(
                    f'{name!r} is not in upper case; a planet is written in upper case, as '
                    'SPICE spells it',
                    at=('sky', 'planets', index),
                )
        keyed_by_planet: tuple[tuple[tuple[str, ...], Iterable[str]], ...] = (
            (('sky', 'satellites'), sky.satellites),
            (('sky', 'stars', 'ring_occlusion_radii_km'), sky.stars.ring_occlusion_radii_km),
            (
                ('navigation', 'feature_emission', 'ring_annulus', 'planets'),
                self.navigation.feature_emission.ring_annulus.planets,
            ),
            (('sky', 'rings', 'ring_features'), sky.rings.ring_features),
        )
        for at, planets in keyed_by_planet:
            for planet in planets:
                if planet not in sky.planets:
                    raise RuleError(
                        f'{planet!r} is not a planet of sky.planets; a planet is '
                        'written in upper case, as SPICE spells it',
                        at=(*at, planet),
                        reads=((*at, planet), ('sky', 'planets')),
                    )
        for planet, moons in sky.satellites.items():
            for index, moon in enumerate(moons):
                if moon != moon.upper():
                    raise RuleError(
                        f'{moon!r} is not in upper case; a body is written in upper case, as '
                        'SPICE spells it',
                        at=('sky', 'satellites', planet, index),
                    )

    def camera_block(self, section: str, camera: str | None = None) -> CameraBlock:
        """Return one camera's block.

        Parameters:
            section: The camera section of the ``instruments`` group, as the files write it.
            camera: The camera's name inside a section that holds several cameras; None
                for a section that is one camera's block.

        Returns:
            The camera's block.

        Raises:
            KeyError: If ``section`` is not a camera section, does not hold a camera
                named ``camera``, or is one camera's block and ``camera`` is given.
        """
        return self.instruments.camera_block(section, camera)


@functools.cache
def _nav_config_type(
    techniques: tuple[type[NavTechnique], ...],
    pds4_bundles: tuple[str, ...],
    cameras: tuple[tuple[str, bool], ...],
) -> type[NavConfig]:
    """Return the type to parse for a set of shipped techniques, bundles, and cameras.

    The result is cached, so one set of techniques, bundles, and camera sections always
    gets the same type.

    Parameters:
        techniques: The shipped technique classes, in registry order.
        pds4_bundles: The ``PDS4_CONFIG_KEY`` of each dataset class that makes bundles.
        cameras: ``(name, holds_several)`` for each camera section, as
            :func:`~spindoctor.config.sections_camera.camera_sections` gives them.

    Returns:
        A subclass of :class:`NavConfig` whose ``navigation`` group's ``techniques``
        field has the section type for ``techniques``, whose ``products`` group's ``pds4``
        field has the section type for ``pds4_bundles``, and whose ``instruments`` group has
        a field for each camera section: a
        :class:`~spindoctor.config.sections_camera.CameraBlock`, or a mapping of camera
        name to one for a section that holds several cameras.
    """
    camera_fields: list[tuple[str, Any]] = [
        (name, dict[Str, CameraBlock] if holds_several else CameraBlock)
        for name, holds_several in cameras
    ]
    instruments_type: type[InstrumentsGroup] = dataclasses.make_dataclass(
        'InstrumentsGroup',
        camera_fields,
        bases=(InstrumentsGroup,),
        frozen=True,
        namespace={
            '__pydantic_config__': SCHEMA_CONFIG,
            'CAMERA_SECTIONS': tuple(name for name, _ in cameras),
        },
    )
    navigation_type: type[NavigationGroup] = dataclasses.make_dataclass(
        'NavigationGroup',
        [('techniques', techniques_section_type(techniques))],
        bases=(NavigationGroup,),
        frozen=True,
        namespace={'__pydantic_config__': SCHEMA_CONFIG},
    )
    products_type: type[ProductsGroup] = dataclasses.make_dataclass(
        'ProductsGroup',
        [('pds4', pds4_section_type(pds4_bundles))],
        bases=(ProductsGroup,),
        frozen=True,
        namespace={'__pydantic_config__': SCHEMA_CONFIG},
    )
    sections_type: type[NavConfig] = dataclasses.make_dataclass(
        'NavConfig',
        [
            ('instruments', instruments_type),
            ('navigation', navigation_type),
            ('products', products_type),
        ],
        bases=(NavConfig,),
        frozen=True,
        namespace={'__pydantic_config__': SCHEMA_CONFIG},
    )
    return sections_type


def nav_config_type(
    config: Mapping[str, Any], *, known_cameras: frozenset[str] = frozenset()
) -> type[NavConfig]:
    """Return the type a merged configuration is parsed into.

    It is :class:`NavConfig` with the ``navigation`` group's ``techniques`` field typed by
    the section type of the shipped techniques
    (:func:`~spindoctor.nav_technique.confidence_config.techniques_section_type`), the
    ``products`` group's ``pds4`` field by the section type of the registered datasets'
    bundles (:func:`~spindoctor.config.sections_products.pds4_section_type`), and the
    ``instruments`` group with a field for each of its sections
    (:func:`~spindoctor.config.sections_camera.camera_sections`).

    Parameters:
        config: The merged configuration.
        known_cameras: The camera sections of the configuration an override is merged
            over, which stay camera sections whatever the override puts in them.

    Returns:
        A subclass of :class:`NavConfig`.
    """
    instruments = config.get('instruments', {})
    cameras = camera_sections(instruments, known=known_cameras)
    return _nav_config_type(shipped_techniques(), pds4_config_keys(), cameras)
