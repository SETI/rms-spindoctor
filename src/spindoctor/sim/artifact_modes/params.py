"""How an artifact mode and its parameters are declared, and the types they take.

:class:`ModeParam` declares one parameter of a mode: its key, its type, its default,
and what it means.  :class:`ArtifactMode` declares a mode, and builds from its
parameters the frozen dataclass that checks the mode's map,
:attr:`ArtifactMode.params_type`.  Each field of that class carries the scene
declaration of its key (:class:`~spindoctor.sim.scene.declare.FieldDeclaration`), which
the generated scene schema reference reads.  The registry itself is
:data:`spindoctor.sim.artifact_modes.ARTIFACT_MODES`, whose entries
:mod:`spindoctor.sim.artifact_modes.telemetry` and
:mod:`spindoctor.sim.artifact_modes.detector` declare with :func:`telemetry_mode` and
:func:`detector_mode`.

The module also holds the parameter types the entries use (:func:`int_choice`,
:func:`int_list`, :func:`unit_list`, :func:`positive_list`, and :data:`AT_LEAST_ONE`),
the four activation keys, and the detector models and quantization modes that the
scene, the instrument schema, and the sim editor accept.
"""

from __future__ import annotations

import copy
import dataclasses
import itertools
import keyword
from collections.abc import Callable
from dataclasses import KW_ONLY, dataclass
from typing import Annotated, Any, Literal, get_args, get_origin

from annotated_types import Len
from pydantic import AfterValidator, Field

from spindoctor.schema import (
    SCHEMA_CONFIG,
    Float,
    Int,
    NonNeg,
    NonNegInt,
    Positive,
    RuleError,
    Unit,
)
from spindoctor.sim.scene.declare import (
    DECLARATION,
    SCENE_KEY,
    EditorHint,
    FieldDeclaration,
    FloatWithin,
)

__all__ = [
    'ACTIVATION_KEYS',
    'AT_LEAST_ONE',
    'COUNT_PARAM',
    'DETECTOR_MODELS',
    'EXPECTED_EVENTS',
    'EXPECTED_EVENTS_PER_SEC',
    'PERCENTILE_POINTS',
    'PIXEL_FRACTION',
    'PROBABILITY',
    'QUANTIZATION_MODES',
    'ArtifactMode',
    'DetectorModel',
    'IntChoice',
    'ModeParam',
    'QuantizationMode',
    'detector_mode',
    'int_choice',
    'int_list',
    'mode_scene_map',
    'nondecreasing',
    'positive_list',
    'telemetry_mode',
    'unit_list',
]


@dataclass(frozen=True)
class ModeParam:
    """One parameter of an artifact mode.

    Parameters:
        name: The parameter key inside the mode's scene map.
        annotation: The value's type, written with the schema core's aliases:
            ``Bool``, ``NonNeg``, ``Unit``, ``NonNegInt``, ``PositiveInt``, ``Str``,
            :data:`AT_LEAST_ONE`, a ``Literal`` of strings, :func:`int_choice`,
            :func:`int_list`, :func:`unit_list`, or :func:`positive_list`.
        default: The value used when the key is absent.  ``None`` marks an
            optional parameter with no default shape (the renderer supplies its
            own fallback, e.g. a centered window).
        description: What the key means, in a sentence, for the scene schema
            reference.  An activation key leaves it empty: its meaning depends on the
            mode, and each mode states it as its ``activation_semantics``.
        absent: What a map that leaves the key out gets, in words, for a key whose
            default is None or a list.  A key with any other default leaves it None.
        editor: The scene editor's control for the key, for a number whose control needs
            more decimal places than the editor's default; None for the default control.
    """

    name: str
    annotation: Any
    default: Any = None
    _: KW_ONLY
    description: str = ''
    absent: str | None = None
    editor: EditorHint | None = None

    @property
    def choices(self) -> tuple[Any, ...] | None:
        """The values a choice parameter takes, in order; None for any other parameter."""
        if get_origin(self.annotation) is Literal:
            return get_args(self.annotation)
        for marker in getattr(self.annotation, '__metadata__', ()):
            if isinstance(marker, AfterValidator) and isinstance(marker.func, IntChoice):
                return marker.func.choices
        return None

    @property
    def length(self) -> int | None:
        """The number of items of a list parameter; None for any other parameter."""
        for marker in getattr(self.annotation, '__metadata__', ()):
            if isinstance(marker, Len):
                return int(marker.min_length)
        return None

    @property
    def item_annotation(self) -> Any:
        """The type of each item of a list parameter; None for any other parameter."""
        if self.length is None:
            return None
        list_type = get_args(self.annotation)[0]
        return get_args(list_type)[0]


@dataclass(frozen=True)
class IntChoice:
    """The check of an integer parameter that takes one of a few values.

    A ``Literal`` holds only strings in a schema, so an integer choice is an ``Int``
    checked by this callable.  The sim editor reads :attr:`choices` for its menu.

    Parameters:
        choices: The permitted values, in the order the sim editor lists them.
    """

    choices: tuple[int, ...]

    def __call__(self, value: int) -> int:
        """Return ``value`` if it is one of the choices.

        Raises:
            ValueError: If it is not.
        """
        if value not in self.choices:
            raise ValueError(f'{value!r} is not one of {list(self.choices)}')
        return value


def int_choice(*choices: int) -> Any:
    """The type of an integer parameter that takes one of ``choices``.

    Parameters:
        *choices: The permitted values.

    Returns:
        ``Annotated[Int, AfterValidator(IntChoice(choices))]``.
    """
    return Annotated[Int, AfterValidator(IntChoice(choices))]


def int_list(length: int) -> Any:
    """The type of a parameter that is a list of exactly ``length`` integers.

    Parameters:
        length: The number of items.

    Returns:
        ``Annotated[list[Int], Len(length, length)]``.
    """
    return Annotated[list[Int], Len(length, length)]


def nondecreasing(values: list[float]) -> list[float]:
    """Return ``values`` if no item is smaller than the one before it.

    The check of :func:`unit_list` and :func:`positive_list`, for an ``AfterValidator``.

    Parameters:
        values: The list.

    Returns:
        ``values``.

    Raises:
        ValueError: If an item is smaller than the one before it.
    """
    if any(later < earlier for earlier, later in itertools.pairwise(values)):
        raise ValueError(f'{values!r} decreases; each value must be at least the one before it')
    return values


def unit_list(length: int) -> Any:
    """The type of a nondecreasing list parameter of ``length`` numbers in [0, 1].

    A percentile table of shares takes this type: its values rise with the percentile.

    Parameters:
        length: The number of items.

    Returns:
        ``Annotated[list[Unit], Len(length, length), AfterValidator(nondecreasing)]``,
        which refuses a list whose values decrease.
    """
    return Annotated[list[Unit], Len(length, length), AfterValidator(nondecreasing)]


def positive_list(length: int) -> Any:
    """The type of a nondecreasing list parameter of ``length`` positive numbers.

    A percentile table of sizes takes this type: its values rise with the percentile.

    Parameters:
        length: The number of items.

    Returns:
        ``Annotated[list[Positive], Len(length, length), AfterValidator(nondecreasing)]``,
        which refuses a list whose values decrease.
    """
    return Annotated[list[Positive], Len(length, length), AfterValidator(nondecreasing)]


# The type of a mean count that includes one certain event, such as the groups of lines
# a frame loses once it loses any.
AT_LEAST_ONE: Any = Annotated[Float, AfterValidator(FloatWithin(1.0))]

# The cumulative probabilities of a percentile table: a mode parameter that gives a
# distribution by its values at the 0th, 5th, 10th, 25th, 50th, 75th, 90th, 95th, 99th,
# and 100th percentiles.  A renderer draws from it by interpolating between the points.
PERCENTILE_POINTS: tuple[float, ...] = (0.0, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 1.0)

# The detector models, each a chain the detector stage implements: the CCD
# electron chain and the vidicon DN chain.  The order is the order the sim editor
# lists them in.
DetectorModel = Literal['ccd', 'vidicon']
DETECTOR_MODELS: tuple[str, ...] = get_args(DetectorModel)

# Quantization sub-modes: 'exact' rounds to integer DN (uniform bins); the ADC modes
# reproduce a coarse or uneven ADC's histogram structure, and 'sqrt_lut' companding
# decodes through a camera's downlink table.  The order is the order the sim editor
# lists them in.
QuantizationMode = Literal['exact', '8bit', 'uneven_12bit', 'sqrt_lut', 'ls8b', 'contour_8bit']
QUANTIZATION_MODES: tuple[str, ...] = get_args(QuantizationMode)

# The models a mode renders under when its entry names none: every model.
_EVERY_MODEL: frozenset[str] = frozenset(DETECTOR_MODELS)


# The four activation keys.  Each mode carries exactly one of them as its first
# parameter; which one is part of the mode's registry entry.
EXPECTED_EVENTS = 'expected_events'
EXPECTED_EVENTS_PER_SEC = 'expected_events_per_sec'
PROBABILITY = 'probability'
PIXEL_FRACTION = 'pixel_fraction'

# Every activation key.  ``expected_events`` and ``expected_events_per_sec`` hold
# a Poisson expected event count, ``probability`` a per-frame activation
# probability in [0, 1], and ``pixel_fraction`` the fraction of detector pixels
# affected, in [0, 1].  A mode's own activation_semantics says what its events
# are and how its count scales with the exposure.
ACTIVATION_KEYS: frozenset[str] = frozenset(
    {EXPECTED_EVENTS, EXPECTED_EVENTS_PER_SEC, PROBABILITY, PIXEL_FRACTION}
)

# The schema of each activation key, disabled at its default of 0.
_ACTIVATION_PARAMS: dict[str, ModeParam] = {
    EXPECTED_EVENTS: ModeParam(EXPECTED_EVENTS, NonNeg, 0.0),
    EXPECTED_EVENTS_PER_SEC: ModeParam(EXPECTED_EVENTS_PER_SEC, NonNeg, 0.0),
    PROBABILITY: ModeParam(PROBABILITY, Unit, 0.0),
    # A hot-pixel fraction is a small density, such as 1.6e-5 on the calibrated Cassini
    # cameras, so its control holds eight decimal places.
    PIXEL_FRACTION: ModeParam(
        PIXEL_FRACTION, Unit, 0.0, editor=EditorHint(0.0, 1.0, decimals=8, step=1.0e-5)
    ),
}

# The fixed-count alternative to ``expected_events`` on the dead-pixel and
# dead-column modes (a static detector defect has a definite count).
COUNT_PARAM = ModeParam(
    'count',
    NonNegInt,
    None,
    description='A fixed number of events to plant, in place of the Poisson draw of '
    'expected_events.',
    absent='unset, so expected_events draws the count',
)


@dataclass(frozen=True)
class ArtifactMode:
    """A registered artifact mode.

    Parameters:
        name: The registry key (also the ``artifacts`` block key).
        label: The mode's name in words, shown by the sim editor in place of the key.
            Left empty, it is derived from the name: the underscores become spaces and
            the first letter is capitalized.
        stage: The rendering stage that applies it, ``telemetry`` or
            ``detector``.
        slot: The mode's position in its stage's application order, unique within the
            stage.  The stage applies its active modes in slot order, so a lower slot
            acts on the frame first; a detector-stage mode acts at its point in its
            detector chain, and the slots order the modes that share a point.
        implemented: Whether the renderer implements it yet.  An unimplemented
            mode is a reserved registry entry: it fixes the name and stage so
            the eventual implementation drops in without a
            schema change, and it fails validation with a clear message until
            its rendering code lands.
        params: The mode's parameters (the activation key first, then
            mode-specific).
        activation: The mode's activation key, one of :data:`ACTIVATION_KEYS`.
        activation_semantics: Human-readable meaning of the activation key for
            the mode, for the sim editor's tooltip, the developer guide, and the scene
            schema reference.
        summary: What the mode plants in the frame, in a sentence, for the scene schema
            reference.
        detector_models: The detector models whose chain applies the mode.  A
            telemetry-stage mode acts on the frame whatever its detector, and a
            detector-stage mode only where its chain has a stage for it, so a
            camera or scene whose model is not listed never renders it.

    The mode builds ``params_type``, the frozen schema dataclass of its map, from
    ``params`` when it is created.  The class has one field per parameter, each
    optional with a default of None.  A field whose key is a Python keyword, such as
    ``from``, takes the key followed by an underscore as its name and reads the key
    itself from a map.
    """

    name: str
    stage: str
    slot: int
    implemented: bool
    params: tuple[ModeParam, ...]
    activation: str
    activation_semantics: str
    summary: str
    detector_models: frozenset[str] = _EVERY_MODEL
    label: str = ''
    params_type: type[Any] = dataclasses.field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """Derive :attr:`label` when it is empty and build :attr:`params_type`."""
        if not self.label:
            object.__setattr__(self, 'label', self.name.replace('_', ' ').capitalize())
        object.__setattr__(self, 'params_type', _build_params_type(self))

    @property
    def param_map(self) -> dict[str, ModeParam]:
        """The mode's parameters keyed by name."""
        return {param.name: param for param in self.params}

    @property
    def count_alternative(self) -> str | None:
        """The fixed-count key that replaces ``expected_events``, or None.

        Only ``dead_pixels`` and ``dead_columns`` carry one (``count``); the mode's
        :attr:`params_type` refuses a map that sets both keys.
        """
        return COUNT_PARAM.name if COUNT_PARAM.name in self.param_map else None


def _value_text(value: float | str | bool) -> str:
    """A default value as a scene file writes it."""
    if isinstance(value, bool):
        return '``true``' if value else '``false``'
    if isinstance(value, str):
        return f'``{value}``'
    return f'{value:g}'


def _declaration(mode: ArtifactMode, param: ModeParam) -> FieldDeclaration:
    """The scene declaration of one parameter of a mode.

    A parameter other than the activation key and ``count`` takes the camera's value
    when the map leaves it out, from the instrument entry's shape defaults or, under
    the ``detector_artifacts`` group of ``instrument_defaults``, its map for the mode,
    and the registry default otherwise.

    Parameters:
        mode: The mode.
        param: One of its parameters.

    Returns:
        The declaration, on the truth side of the boundary.
    """
    if param.name == mode.activation:
        semantics = mode.activation_semantics
        # Only a detector-stage mode can be one that detector_artifacts turns on.
        absent = '0'
        if mode.stage == 'detector':
            absent = "0, or the camera's value if the detector_artifacts group turns it on"
        return FieldDeclaration(
            'truth',
            f'{semantics[0].upper()}{semantics[1:]}.',
            when_absent=absent,
            editor=param.editor,
        )
    if param.name == mode.count_alternative:
        return FieldDeclaration(
            'truth', param.description, when_absent=param.absent, editor=param.editor
        )
    fallback = param.absent if param.absent is not None else _value_text(param.default)
    return FieldDeclaration(
        'truth',
        param.description,
        when_absent=f"the camera's value, else {fallback}",
        editor=param.editor,
    )


def _exclusive_count_rule(activation: str) -> Callable[[Any], None]:
    """The rule of a map with a fixed count: it sets the count or the activation key.

    Parameters:
        activation: The mode's activation key.

    Returns:
        The ``__post_init__`` of the mode's parameter type.
    """

    def check(self: Any) -> None:
        """Refuse a map that sets both the fixed count and the activation key.

        Raises:
            RuleError: If it does.
        """
        if self.count is not None and getattr(self, activation) is not None:
            raise RuleError(
                f"'count' (a fixed event count) and {activation!r} (a Poisson expected "
                'event count) are mutually exclusive; give one',
                at=COUNT_PARAM.name,
                reads=(COUNT_PARAM.name, activation),
            )

    return check


def _build_params_type(mode: ArtifactMode) -> type[Any]:
    """Build the schema dataclass of one mode's map.

    Parameters:
        mode: The mode, whose name gives the class name.

    Returns:
        A frozen dataclass with one optional field per parameter, defaulting to None,
        each carrying its key's scene declaration.  It is named for the mode, in the
        registry's package, which holds it by that name.
    """
    fields: list[tuple[str, Any, Any]] = []
    for param in mode.params:
        annotation: Any = param.annotation | None
        attribute = param.name
        if keyword.iskeyword(param.name):
            attribute = f'{param.name}_'
            annotation = Annotated[annotation, Field(alias=param.name)]
        metadata = {SCENE_KEY: param.name, DECLARATION: _declaration(mode, param)}
        fields.append((attribute, annotation, dataclasses.field(default=None, metadata=metadata)))
    namespace: dict[str, Any] = {
        '__pydantic_config__': SCHEMA_CONFIG,
        '__doc__': f'The parameters of the {mode.name!r} artifact mode.',
    }
    if mode.count_alternative is not None:
        namespace['__post_init__'] = _exclusive_count_rule(mode.activation)
    class_name = ''.join(part.title() for part in mode.name.split('_')) + 'Params'
    params_type = dataclasses.make_dataclass(class_name, fields, frozen=True, namespace=namespace)
    # Pickle finds the class by name in the registry's package, which puts it there.
    params_type.__module__ = __name__.rpartition('.')[0]
    return params_type


def mode_scene_map(values: object) -> dict[str, Any]:
    """The keys a mode's parsed map sets, as a scene writes them.

    Parameters:
        values: An instance of a mode's :attr:`ArtifactMode.params_type`.

    Returns:
        A fresh dict of each parameter the map sets, keyed as in the scene, such as
        ``from``.  A list in it is fresh too.  A parameter left unset is absent.
    """
    assert dataclasses.is_dataclass(values)
    scene_map: dict[str, Any] = {}
    for item in dataclasses.fields(values):
        value = getattr(values, item.name)
        if value is not None:
            scene_map[item.metadata[SCENE_KEY]] = copy.copy(value)
    return scene_map


def telemetry_mode(
    name: str,
    *extra_params: ModeParam,
    slot: int,
    summary: str,
    activation: str,
    activation_semantics: str,
    label: str = '',
) -> ArtifactMode:
    """Build an implemented telemetry-stage mode led by its activation key.

    Parameters:
        name: The mode's registry name.
        *extra_params: The mode's parameters after its activation key.
        slot: The mode's position in the telemetry stage's application order.
        summary: What the mode plants in the frame.
        activation: The mode's activation key.
        activation_semantics: What the activation key means for the mode.
        label: The mode's name in words, or empty to derive it from the name.

    Returns:
        The mode.
    """
    return ArtifactMode(
        name=name,
        stage='telemetry',
        slot=slot,
        implemented=True,
        params=(_ACTIVATION_PARAMS[activation], *extra_params),
        activation=activation,
        activation_semantics=activation_semantics,
        summary=summary,
        label=label,
    )


def detector_mode(
    name: str,
    *extra_params: ModeParam,
    slot: int,
    summary: str,
    activation: str,
    activation_semantics: str,
    detector_models: frozenset[str] = _EVERY_MODEL,
    label: str = '',
) -> ArtifactMode:
    """Build an implemented detector-stage electronics mode led by its activation key.

    Parameters:
        name: The mode's registry name.
        *extra_params: The mode's parameters after its activation key.
        slot: The mode's position in the detector stage's application order.
        summary: What the mode plants in the frame.
        activation: The mode's activation key.
        activation_semantics: What the activation key means for the mode.
        detector_models: The detector models whose chain applies the mode.
        label: The mode's name in words, or empty to derive it from the name.

    Returns:
        The mode.
    """
    return ArtifactMode(
        name=name,
        stage='detector',
        slot=slot,
        implemented=True,
        params=(_ACTIVATION_PARAMS[activation], *extra_params),
        activation=activation,
        activation_semantics=activation_semantics,
        summary=summary,
        detector_models=detector_models,
        label=label,
    )
