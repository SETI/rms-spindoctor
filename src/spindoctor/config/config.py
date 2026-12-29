"""YAML-backed configuration for SpinDoctor.

:func:`load_nav_config` reads the packaged configuration files in filename order, then
any user override files, then any overrides held in memory, and merges them with
:func:`spindoctor.schema.layers.merge` under
:attr:`~spindoctor.schema.layers.NullPolicy.REFUSE`: mappings merge key by key, any
other value replaces the earlier one whole, and a null in any layer is refused.  It then
parses the whole merged configuration into one
:class:`~spindoctor.config.sections.NavConfig`, so an unknown key in any section, and a
top-level key that is not one of the five groups, are refused when the
configuration loads.

:class:`Config` holds the current :class:`~spindoctor.config.sections.NavConfig` and the
overrides it was built from.  Each of its properties returns one of the five groups
of that object.  :data:`DEFAULT_CONFIG` is the configuration the programs share.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import types
import typing
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from spindoctor.config.sections_camera import CameraBlock, camera_sections
from spindoctor.schema import (
    Issue,
    Layer,
    NullPolicy,
    SchemaError,
    describe_value,
    merge,
    parse,
    read_layer,
)

if TYPE_CHECKING:  # pragma: no cover - typing-only import
    from spindoctor.config.sections import (
        DeploymentGroup,
        InstrumentsGroup,
        NavConfig,
        NavigationGroup,
        ProductsGroup,
        SkyGroup,
    )

_PACKAGED_CONFIG_DIR = Path(__file__).resolve().parent.parent / 'config_files'
"""The directory of the packaged configuration files, merged in filename order."""

_PACKAGED_LABEL = 'the packaged configuration'
"""The source a message gives for a packaged value when no file is recorded for it."""

CONFIG_GROUPS = ('deployment', 'sky', 'instruments', 'navigation', 'products')
"""The top-level groups of the configuration, each holding the sections of one concern."""


def _nav_config_type(
    config_dict: Mapping[str, Any], known_cameras: frozenset[str]
) -> type[NavConfig]:
    """Return the type a merged configuration is parsed into.

    The section types import modules that import this package, so the import waits
    until a configuration is loaded, by which time this package has loaded.

    Parameters:
        config_dict: The merged configuration.
        known_cameras: The camera sections of the packaged configuration.

    Returns:
        The type :func:`~spindoctor.config.sections.nav_config_type` returns.
    """
    from spindoctor.config.sections import nav_config_type

    return nav_config_type(config_dict, known_cameras=known_cameras)


def _configure_techniques(nav_config: NavConfig) -> None:
    """Assign each shipped technique class its confidence formula and tuning.

    Parameters:
        nav_config: The configuration being installed.
    """
    from spindoctor.nav_technique.confidence_config import shipped_techniques

    for technique in shipped_techniques():
        block = nav_config.navigation.techniques.block(technique)
        technique.confidence_spec = block.confidence_spec()
        technique.tuning = block.technique_tuning()


_MAPPING_ORIGINS = (dict, Mapping)


def _child_type(node: Any, key: str) -> Any:
    """Return the schema type that a mapping of type ``node`` gives to ``key``, or ``None``.

    A node that is a dataclass gives the type of its field named ``key``.  A node that is
    a ``dict`` type gives its value type.  Any other node, such as a union or a sequence,
    gives ``None``.

    Parameters:
        node: A schema type.
        key: A key of the configuration at that node.

    Returns:
        The type of the value at ``key``, or ``None`` if the schema does not say.
    """
    node = _bare_type(node)
    if dataclasses.is_dataclass(node) and isinstance(node, type):
        hints = typing.get_type_hints(node, include_extras=True)
        return hints.get(key)
    if typing.get_origin(node) in _MAPPING_ORIGINS:
        return typing.get_args(node)[1]
    return None


def _bare_type(node: Any) -> Any:
    """Return ``node`` without its ``Annotated`` wrapper or an optional null.

    Parameters:
        node: A schema type.

    Returns:
        The type that ``node`` annotates, with ``None`` dropped from a union that has one
        other member, or ``node`` itself.
    """
    while True:
        origin = typing.get_origin(node)
        if origin is typing.Annotated:
            node = typing.get_args(node)[0]
        elif origin is typing.Union or origin is types.UnionType:
            members = [arg for arg in typing.get_args(node) if arg is not type(None)]
            if len(members) != 1:
                return node
            node = members[0]
        else:
            return node


def _requires_mapping(node: Any) -> bool:
    """Tell whether the schema type ``node`` requires a mapping.

    Parameters:
        node: A schema type.

    Returns:
        True for a dataclass, a ``dict`` type, or a ``Mapping`` type, optionally with a
        null, or a union all of whose alternatives require a mapping.  False for a union with
        a scalar or sequence alternative, a sequence, a scalar, or ``None``.
    """
    node = _bare_type(node)
    origin = typing.get_origin(node)
    if origin is typing.Union or origin is types.UnionType:
        members = [arg for arg in typing.get_args(node) if arg is not type(None)]
        return all(_requires_mapping(member) for member in members)
    is_dataclass = dataclasses.is_dataclass(node) and isinstance(node, type)
    return is_dataclass or origin in _MAPPING_ORIGINS


def _replaced_sections(
    packaged: Mapping[Any, Any], override: Mapping[Any, Any], schema: Any, label: str, prefix: str
) -> list[Issue]:
    """Return an issue for each key of an override that replaces a mapping with a non-mapping.

    The search descends into each key that both give as a mapping.  Only a node whose
    schema type requires a mapping is protected: a field typed as a union
    with a scalar or a sequence, such as a margin given as a pair or as a table, accepts
    the non-mapping and is left to the parse.

    Parameters:
        packaged: The packaged mapping at this level, merged.
        override: The override's mapping at the same level.
        schema: The schema type of this level.
        label: The override's label.
        prefix: The dotted key path of this level, ending in a dot; empty at the top.

    Returns:
        One issue for each key that the packaged mapping gives as a mapping, that the
        schema requires as a mapping, and that the override gives as anything else but a
        null.
    """
    issues: list[Issue] = []
    for key, value in override.items():
        packaged_value = packaged.get(key)
        child = _child_type(schema, key)
        if value is None or not isinstance(packaged_value, dict) or not _requires_mapping(child):
            continue
        if isinstance(value, Mapping):
            issues += _replaced_sections(packaged_value, value, child, label, f'{prefix}{key}.')
        else:
            issues.append(
                Issue(
                    label,
                    f'{prefix}{key}',
                    f'expected a mapping, since {prefix}{key} is a section of the '
                    f'configuration; got {describe_value(value)}',
                )
            )
    return issues


def _refuse_replaced_sections(packaged: Mapping[Any, Any], layer: Layer, schema: Any) -> None:
    """Refuse an override that gives a mapping of the packaged configuration as anything else.

    A group, a section of a group, and any nested mapping that the schema requires all
    count, at any depth.  The merge would let a scalar or a list replace one whole, which
    would leave a camera section to be refused as an unknown key rather than as a value of
    the wrong type, and would let a later layer merge over the replacement and drop the
    packaged entries.  A key that the schema allows as a scalar or a sequence as well is
    not checked here.  A null is left to the merge, which refuses every null.

    Parameters:
        packaged: The packaged configuration, merged.
        layer: An override to be merged over it.
        schema: The type that the configuration is parsed into.

    Raises:
        SchemaError: If the override gives a mapping as something else, with one line for
            each, which gives the override's label and the key path.
    """
    issues = _replaced_sections(packaged, layer.data, schema, layer.label, '')
    if issues:
        raise SchemaError(issues)


def load_nav_config(
    paths: Iterable[str | Path] = (), *, overrides: Iterable[Layer] = ()
) -> NavConfig:
    """Read, merge, and parse the navigator configuration.

    The packaged files merge first, in filename order, then each file of ``paths``, then
    each layer of ``overrides``, each over the ones before it.  Every key beginning with
    an underscore is dropped as its file is read, so a file can carry notes, such as
    ``_sources`` citations, beside its values.  The whole merged configuration is then
    parsed.  Each call reads the files again and builds a new object, and nothing else
    changes: the technique classes take their settings only when a :class:`Config`
    installs the result.

    Parameters:
        paths: User override files, in the order they merge.  A message gives each one
            as written here.
        overrides: Overrides held in memory, merged after the files; a message gives
            each one by its label.

    Returns:
        The parsed configuration.

    Raises:
        FileNotFoundError: If a file of ``paths`` does not exist.
        SchemaError: If a file is not a YAML mapping, a layer holds a null or gives a
            section as anything but a mapping, or the merged configuration breaks its
            schema, as with an unknown key or section, a value of the wrong type or out
            of range, or a technique block that refers to a diagnostic attribute its
            technique does not declare.  Each line of the message gives the file that set
            the value, and the key path.
    """
    packaged = [read_layer(path) for path in sorted(_PACKAGED_CONFIG_DIR.glob('*.yaml'))]
    layers = [*(read_layer(Path(path), label=str(path)) for path in paths), *overrides]
    base = merge(packaged, nulls=NullPolicy.REFUSE)
    known_cameras = frozenset(
        name for name, _ in camera_sections(base.data.get('instruments', {}), known=frozenset())
    )
    base_type = _nav_config_type(base.data, known_cameras)
    for layer in layers:
        _refuse_replaced_sections(base.data, layer, base_type)
    merged = merge([*packaged, *layers], nulls=NullPolicy.REFUSE)
    nav_config_type = _nav_config_type(merged.data, known_cameras)
    source = layers[-1].label if layers else _PACKAGED_LABEL
    return parse(nav_config_type, merged.data, source=source, origins=merged.origins)


HASH_EXCLUDED_GROUPS = frozenset({'deployment'})
"""Top-level groups left out of :meth:`Config.resolved_config_hash`.

A group belongs here when nothing in it can change what the pipeline computes.  The
``deployment`` group's ``logging`` section decides what is written down about a run, never
what the run concludes.  Its ``environment`` section holds deployment locations -- where
the holdings are read from, where results are written, which database indexes them -- and
moving a directory does not change a single number the pipeline produces.  Its
``results_tree`` section says how many requests a pass over a results tree makes at once,
which decides how long the pass takes and nothing about what any document in it says.  Its
font directory decides how annotation text looks.  Two results that differ only in this
group were produced by the same configuration and compare as such.

Named explicitly rather than inferred, so that a group added later has to be a deliberate
choice.  Adding one here changes every future digest, and results either side of that
change compare as differently configured.
"""


def _stringify_keys(value: Any) -> Any:
    """Recursively coerce every mapping key to ``str``.

    Used by :meth:`Config.resolved_config_hash` so the deterministic JSON
    serialization never hits the mixed-key-type comparison error that
    ``json.dumps(..., sort_keys=True)`` raises (per-instrument blocks use
    integer keys such as image sizes and PSF-size thresholds).

    Parameters:
        value: A mapping, list, tuple, or scalar.

    Returns:
        ``value`` with every mapping key converted to its ``str`` form; lists and tuples
        are walked element-wise and scalars pass through unchanged.
    """

    if isinstance(value, dict):
        return {str(k): _stringify_keys(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_stringify_keys(v) for v in value]
    return value


class Config:
    """The navigator configuration a program reads, and the overrides it was built from.

    It holds the current :class:`~spindoctor.config.sections.NavConfig`, which
    :func:`load_nav_config` builds, and reads the packaged files the first time a section
    is asked for.  Installing a configuration also assigns each shipped technique class
    its confidence formula and tuning.

    Parameters:
        overrides: Overrides held in memory, merged over the packaged files each time
            the configuration is read, and before any file :meth:`update_config` merges.
        override_paths: The user override files that ``overrides`` came from, in order,
            reported by :attr:`override_paths`.
    """

    def __init__(
        self, *, overrides: Iterable[Layer] = (), override_paths: Iterable[str] = ()
    ) -> None:
        """Make a configuration that reads nothing until a section is asked for."""

        self._base_overrides: tuple[Layer, ...] = tuple(overrides)
        self._overrides: tuple[Layer, ...] = self._base_overrides
        self._base_override_paths: tuple[str, ...] = tuple(override_paths)
        self._override_paths: tuple[str, ...] = self._base_override_paths
        self._nav_config: NavConfig | None = None

    @property
    def is_loaded(self) -> bool:
        """Whether a configuration is installed (after ``read_config`` / ``update_config``)."""

        return self._nav_config is not None

    def ensure_loaded(self) -> None:
        """Load bundled default YAML if not already loaded.

        Safe to call repeatedly; delegates to :meth:`read_config` with no path
        (same early-return behavior when data is already present).
        """

        self.read_config()

    def _install(self, overrides: tuple[Layer, ...], override_paths: tuple[str, ...]) -> NavConfig:
        """Load a configuration from a set of overrides, and keep it only if it passes.

        A refused configuration leaves the configuration, the techniques' settings, and
        :attr:`override_paths` as they were.

        Parameters:
            overrides: The overrides to merge over the packaged files, in order.
            override_paths: The override files among them, in order.

        Returns:
            The configuration installed.

        Raises:
            SchemaError: As :func:`load_nav_config` raises it.
        """
        nav_config = load_nav_config(overrides=overrides)
        self._nav_config = nav_config
        self._overrides = overrides
        self._override_paths = override_paths
        _configure_techniques(nav_config)
        return nav_config

    def read_config(self, *, reread: bool = False) -> None:
        """Read the packaged configuration files, unless they have been read already.

        A reread starts again from the packaged files and the overrides given when the
        configuration was made, so it drops every file merged since.

        Parameters:
            reread: Whether to read the files again if the configuration is loaded.

        Raises:
            SchemaError: As :func:`load_nav_config` raises it.
        """

        if reread or self._nav_config is None:
            self._install(self._base_overrides, self._base_override_paths)

    def update_config(self, config_path: str | Path) -> None:
        """Merge a user override file over the configuration.

        The file is read once and kept, and the configuration is loaded again from the
        packaged files and every override merged so far, then this one.  Each shipped
        technique is assigned the confidence formula and tuning the result sets, so
        per-technique overrides take effect.  A refused override, whatever the reason,
        leaves the configuration, the techniques' settings, and :attr:`override_paths` as
        they were.

        Parameters:
            config_path: The override file.  Error messages and :attr:`override_paths`
                give it as written here.

        Raises:
            FileNotFoundError: If the file does not exist.
            SchemaError: As :func:`load_nav_config` raises it.
        """

        self.read_config()
        layer = read_layer(Path(config_path), label=str(config_path))
        self._install((*self._overrides, layer), (*self._override_paths, str(config_path)))

    def with_layer(self, layer: Layer) -> Config:
        """Return a configuration holding every layer of this one plus one more.

        The new configuration merges the packaged files, then every override that this one
        holds in the order it merges them, including each file that :meth:`update_config`
        merged, then ``layer``.  This configuration is left as it is.  The result is read
        when a section is first asked for, as for any configuration, so a bad key in
        ``layer`` is refused then, with the label of ``layer`` in the message, and
        :meth:`resolved_config_hash` of the result covers ``layer``.  A reread of the
        result keeps all of its layers.  :attr:`override_paths` of the result is that of
        this configuration, since ``layer`` came from no file.

        Reading the result assigns the shipped techniques their confidence formula and
        tuning from it, as reading any configuration does.

        Parameters:
            layer: The override to merge last, with a label for messages.

        Returns:
            The new configuration.

        Raises:
            TypeError: If ``layer`` is not a :class:`Layer`.
        """

        if not isinstance(layer, Layer):
            raise TypeError(f'with_layer takes a Layer, not {type(layer).__name__}')
        return Config(overrides=(*self._overrides, layer), override_paths=self._override_paths)

    @property
    def override_paths(self) -> tuple[str, ...]:
        """The user override files applied by :meth:`update_config`, in order.

        The packaged files are not overrides and never appear here, and neither do the
        overrides held in memory.  Each path is given as it was passed to
        :meth:`update_config`.
        """

        return self._override_paths

    @property
    def nav_config(self) -> NavConfig:
        """Returns the current configuration, reading the packaged files first if need be."""

        nav_config = self._nav_config
        if nav_config is None:
            nav_config = self._install(self._base_overrides, self._base_override_paths)
        return nav_config

    def resolved_config_hash(self) -> str:
        """Return a stable sha256 hex digest of the fully-resolved config.

        The parsed configuration (bundled defaults plus every applied override) is
        serialized deterministically -- mapping keys are stringified and sorted, list
        order is preserved -- and hashed, so two configs with identical resolved
        content produce identical digests regardless of load order or
        comment/whitespace changes in the source YAML files.

        The groups in :data:`HASH_EXCLUDED_GROUPS` are left out, because this
        digest answers "was this result produced by the same configuration",
        and a setting that cannot change a result would answer it wrongly.
        Raising one component's log level to look into a technique would
        otherwise re-stamp every result in that run as differently
        configured, and it compares against an archive.

        Returns:
            64-character sha256 hex digest of the resolved config content.
        """

        hashed = {
            key: value
            for key, value in dataclasses.asdict(self.nav_config).items()
            if key not in HASH_EXCLUDED_GROUPS
        }
        canonical = json.dumps(
            _stringify_keys(hashed),
            sort_keys=True,
            separators=(',', ':'),
            default=str,
        )
        return hashlib.sha256(canonical.encode('utf-8')).hexdigest()

    @property
    def deployment(self) -> DeploymentGroup:
        """Returns the deployment group: locations, logging, results-tree tuning, and fonts.

        Its ``environment`` section says where a deployment keeps its files.  The packaged
        file leaves every location unset, so a location is None unless an override sets
        it.  The helpers in :mod:`spindoctor.config.config_helper` define the usual order
        for a location: the command line, then here, then an environment variable.
        """

        return self.nav_config.deployment

    @property
    def instruments(self) -> InstrumentsGroup:
        """Returns the instruments group: one section for each camera section of the files.

        Read a camera's block with :meth:`camera_block`.
        """

        return self.nav_config.instruments

    @property
    def products(self) -> ProductsGroup:
        """Returns the products group: the backplanes and the PDS4 bundles.

        Its ``pds4`` section's
        :meth:`~spindoctor.config.sections_products.Pds4Section.bundle` method gives one
        bundle's entry.
        """

        return self.nav_config.products

    @property
    def sky(self) -> SkyGroup:
        """Returns the sky group: the planets, satellites, bodies, rings, Titan, and stars."""

        return self.nav_config.sky

    @property
    def planets(self) -> list[str]:
        """Returns the SPICE names of the configured planets."""

        return list(self.nav_config.sky.planets)

    def satellites(self, planet: str) -> list[str]:
        """Returns the list of satellites for the specified planet.

        Parameters:
            planet: The name of the planet to get satellites for, in any case.

        Returns:
            A list of satellite names for the specified planet; empty for a planet
            ``sky.satellites`` leaves out.
        """

        return list(self.nav_config.sky.satellites.get(planet.upper(), ()))

    def camera_block(self, section: str, camera: str | None = None) -> CameraBlock:
        """Returns one camera's block.

        Parameters:
            section: The section that holds the camera's block, as the files name it.
            camera: The camera's name inside a section that holds several cameras; None
                for a section that is one camera's block.

        Returns:
            The camera's block.

        Raises:
            KeyError: If ``section`` is not a camera section of the configuration, does
                not hold a camera named ``camera``, or is one camera's block and
                ``camera`` is given.
        """

        return self.nav_config.camera_block(section, camera)

    def camera_names(self, section: str) -> tuple[str | None, ...]:
        """Returns the names of the cameras a camera section holds.

        Parameters:
            section: The camera section, as the files name it.

        Returns:
            Each camera's name, in the files' order, for a section that holds several
            cameras; ``(None,)`` for a section that is one camera's block.  Each name is
            what :meth:`camera_block` takes as ``camera``.

        Raises:
            KeyError: If ``section`` is not a camera section of the configuration.
        """

        instruments = self.nav_config.instruments
        if section not in instruments.CAMERA_SECTIONS:
            raise KeyError(f'{section!r} is not a camera section of the configuration')
        value: CameraBlock | dict[str, CameraBlock] = getattr(instruments, section)
        if isinstance(value, CameraBlock):
            return (None,)
        return tuple(value)

    @property
    def navigation(self) -> NavigationGroup:
        """Returns the navigation group: the techniques, feature emission, and orchestrator.

        The ``techniques`` section is parsed when the configuration loads.  Its
        :meth:`~spindoctor.nav_technique.confidence_config.TechniquesSection.block`
        method gives one technique's block.  The ``orchestrator`` section holds the
        ensemble and the reliability gate, and the ``feature_emission`` section says
        which features the ring model emits.
        """

        return self.nav_config.navigation


DEFAULT_CONFIG = Config()
