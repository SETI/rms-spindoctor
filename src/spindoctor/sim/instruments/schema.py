"""The schema of an instrument entry, as typed frozen dataclasses.

Every simulated camera is one top-level entry of a YAML file in
``spindoctor/sim/instruments/configs/`` (see :mod:`spindoctor.sim.instruments.catalog`).
This module states what such an entry may hold.  An entry, after its base is merged
in, is parsed into an :class:`InstrumentEntry` by the schema core
(:func:`spindoctor.schema.parse`).  Each field's annotation gives the key's type and
range, and a field without a default is a key every entry must carry.  The detector
block and the readout modes are in :mod:`spindoctor.sim.instruments.schema_detector`.

The rules that tie one part of an entry to another are ``__post_init__`` methods of
the type that holds both parts, and a rule about one value is a check on that value's
annotation.  So a typo, a value written as a string, a negative gain, a missing
table, a setting the renderer could not honor, or a setting that would do nothing
fails when the catalog loads, and the message gives the file, the entry, and the key
path.  A rule that compares keys raises :class:`~spindoctor.schema.errors.RuleError`
with the key at fault and the keys it reads, so its line gives the entry that set one
of them last.

The two kinds of artifact-mode table an entry may state, ``shape_defaults`` and
``instrument_defaults``, have one optional field per registered mode, typed as that
mode's parameters (:attr:`spindoctor.sim.artifact_modes.params.ArtifactMode.params_type`).
Both are built from the mode registry when this module is imported, so each
parameter is declared once, in the registry.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Annotated, Any, Literal, TypeAlias

import numpy as np
from annotated_types import Gt, Le
from pydantic import AfterValidator

from spindoctor.schema import (
    SCHEMA_CONFIG,
    Bool,
    Float,
    KeyPath,
    NonNeg,
    NonNegInt,
    Positive,
    PositiveInt,
    RuleError,
    Str,
    Unit,
    tagged,
)
from spindoctor.sim.artifact_modes import ARTIFACT_MODES, DETECTOR_MODE_ORDER
from spindoctor.sim.artifact_modes.params import mode_scene_map
from spindoctor.sim.instruments.schema_detector import (
    VIDICON_CLEAR_FILTER,
    Detector,
    FilterCombination,
    ReadoutModes,
    canonical_filter_elements,
)

__all__ = [
    'GENERIC_INSTRUMENT',
    'NON_INHERITED_KEYS',
    'OFFER_EVERY_MODE',
    'ArtifactModes',
    'CohortCamera',
    'DataUnits',
    'DistortionResidual',
    'DownlinkTable',
    'DownlinkTables',
    'Filters',
    'InstrumentDefaultModes',
    'InstrumentEntry',
    'MoffatWing',
    'NavigatorLink',
    'PowerLawWing',
    'Psf',
    'PsfKernel',
    'PsfWing',
    'ShapeDefaults',
    'StarFlux',
    'StarPhotometryState',
    'mode_table_maps',
    'parametric_decoded_dn',
]

# The name of the instrument-agnostic entry, which a scene renders through when it
# sets no instrument.  It is an entry like any other, in ``generic.yaml``.
GENERIC_INSTRUMENT = 'generic'

# The units a rendered frame is written in: detector counts, or calibrated I/F.
DataUnits = Literal['raw_dn', 'calibrated_if']

# The value of ``artifact_modes.offered`` that offers every registered mode.
OFFER_EVERY_MODE = 'all'

# Keys an entry does not pass on to an entry that sets it as its ``base``: the
# alternative names, and the real cameras the realism match pairs with the entry,
# each of which belongs to one entry only.
NON_INHERITED_KEYS: frozenset[str] = frozenset({'aliases', 'realism_cohort'})

# The key path of an entry's detector model, which several of its rules read.
_MODEL_PATH: KeyPath = ('detector', 'detector_model')

# The fewest codes a downlink table may send.
_MIN_TABLE_CODES = 2


def _registered_mode(name: str) -> str:
    """Return ``name`` if it is a registered artifact mode.

    Raises:
        ValueError: If it is not.
    """
    if name not in ARTIFACT_MODES:
        raise ValueError(f'{name!r} is not a registered artifact mode')
    return name


def _at_least_two_codes(codes: int) -> int:
    """Return a downlink table's code count if it is at least two.

    Raises:
        ValueError: If it is fewer.
    """
    if codes < _MIN_TABLE_CODES:
        raise ValueError(f'a downlink table sends at least {_MIN_TABLE_CODES} codes, got {codes}')
    return codes


def _check_decoded_levels(decoded: np.ndarray[Any, np.dtype[np.float64]]) -> None:
    """Refuse a downlink table with fewer than two decoded levels or a negative one.

    Codes that decode to one value are one quantization level, so a table needs as
    many distinct values as a working table needs codes; and the encoder snaps each
    DN, never negative, to the nearest level, so a negative level is DN no frame
    could hold.

    Raises:
        ValueError: If the table has fewer than two distinct levels or a negative one.
    """
    distinct = len(np.unique(decoded))
    if distinct < _MIN_TABLE_CODES:
        raise ValueError(
            f'a downlink table decodes to at least {_MIN_TABLE_CODES} distinct values, '
            f'got {distinct}'
        )
    lowest = float(decoded.min())
    if lowest < 0.0:
        raise ValueError(f'a downlink table decodes to no negative DN, got {lowest:g}')


def _decoded_levels(decoded: list[float]) -> list[float]:
    """Return a tabulated downlink table's levels if they pass the level check."""
    _check_decoded_levels(np.asarray(decoded, dtype=np.float64))
    return decoded


ModeName = Annotated[Str, AfterValidator(_registered_mode)]
TableCodes = Annotated[PositiveInt, AfterValidator(_at_least_two_codes)]
DecodedLevels = Annotated[list[NonNeg], AfterValidator(_decoded_levels)]


@dataclass(frozen=True)
class StarPhotometryState:
    """How the navigator's star photometry spells the readout state of one binning.

    The navigator block's ``star_photometry`` tables are keyed the way the camera's
    labels spell a frame's readout mode and gain state.  A simulated frame of this
    binning reads them under these keys, as a real frame does under its label's.

    Parameters:
        mode: The readout mode, as the ``min_detectable_dn`` table spells it.
        gain_states: The key of the ``gain`` table for each gain state of the entry,
            keyed by the entry's gain state.  A camera without gain states lists its
            one state as ``0``.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    mode: Str
    gain_states: dict[NonNegInt, Str]


@dataclass(frozen=True)
class NavigatorLink:
    """The navigator block an instrument emulates.

    Parameters:
        section: The navigator configuration section, such as ``cassini_iss``.
        detector: The detector block inside the section, such as ``nac``, or None
            when the section itself is the block.
        star_photometry_states: The readout state of each binning, spelled as the
            block's ``star_photometry`` spells it, keyed by binning.  An entry whose
            block has ``star_photometry`` sets one for every binning that it offers.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    section: Str
    detector: Str | None = None
    star_photometry_states: dict[PositiveInt, StarPhotometryState] | None = None


@dataclass(frozen=True)
class StarFlux:
    """The star photometric zero point, in the detector model's unit.

    Exactly one of the two fields is set.

    Parameters:
        e_per_s_vmag0: Electrons per second from a magnitude-0 star (a CCD).
        dn_per_s_vmag0: DN per second from a magnitude-0 star (a vidicon).
    """

    __pydantic_config__ = SCHEMA_CONFIG

    e_per_s_vmag0: Positive | None = None
    dn_per_s_vmag0: Positive | None = None

    def __post_init__(self) -> None:
        """Refuse a zero point stated in both units or in neither."""
        if (self.e_per_s_vmag0 is None) == (self.dn_per_s_vmag0 is None):
            raise ValueError('state exactly one of e_per_s_vmag0 and dn_per_s_vmag0')


@dataclass(frozen=True)
class MoffatWing:
    """A Moffat wing, ``(1 + (r / r0)**2) ** (-n / 2)`` out to the truncation window.

    Parameters:
        form: ``moffat``.
        r0: The wing's radius, in native pixels.
        n: The wing's index.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    form: Literal['moffat']
    r0: Positive
    n: Float


@dataclass(frozen=True)
class PowerLawWing:
    """A power-law wing that falls as ``r**-index`` between two radii.

    The wing is flat inside ``r_inner``, at its value there, and zero beyond ``r_outer``.
    The outer radius is part of the measured form: it is where the camera's stars stop
    showing a wing, and it also keeps the light finite for an index of 2 or less, where a
    wing running on without end would hold unbounded light.

    Parameters:
        form: ``power_law``.
        index: The power-law index.
        r_inner: The radius inside which the wing is flat, in native pixels.
        r_outer: The radius beyond which the wing is zero, in native pixels.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    form: Literal['power_law']
    index: Positive
    r_inner: Positive
    r_outer: Positive

    def __post_init__(self) -> None:
        """Refuse an outer radius that does not lie beyond the inner one."""
        if self.r_outer <= self.r_inner:
            raise RuleError(
                f'r_outer ({self.r_outer}) must be greater than r_inner ({self.r_inner})',
                at=('r_outer',),
                reads=(('r_outer',), ('r_inner',)),
            )


#: A kernel's wing, chosen by its ``form``.
PsfWing = Annotated[MoffatWing | PowerLawWing, tagged('form')]


@dataclass(frozen=True)
class PsfKernel:
    """The native whole-scene PSF kernel: a Gaussian core with a wing of a stated form.

    The core is elliptical when ``sigma_v`` differs from ``sigma_u``.  Its two principal
    axes lie along v and u when ``angle_deg`` is 0, and turn together by ``angle_deg``
    otherwise; the wing is isotropic.

    Parameters:
        sigma_v: The core's sigma along its second principal axis (along v when the angle
            is 0), in native pixels.
        sigma_u: The core's sigma along its first principal axis (along u when the angle is
            0), in native pixels.
        w: The wing's share of the energy.
        wing: The wing's form and its parameters.
        angle_deg: The angle of the first principal axis from the u axis toward the v axis,
            in degrees, above -90 and at most 90.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    sigma_v: Positive
    sigma_u: Positive
    w: Unit
    wing: PsfWing
    angle_deg: Annotated[Float, Gt(-90.0), Le(90.0)] = 0.0


@dataclass(frozen=True)
class FilterLaw:
    """How a camera's PSF core widens with a filter's effective wavelength.

    The core sigmas and the wing's inner radius are multiplied by ``s``, where
    ``s**2 = (1 - f) + f * (wavelength / anchor) ** 2``: a fixed share of the core's
    variance, and a share that grows as the wavelength squared (diffraction).  The
    anchor is the effective wavelength of the camera's clear combination, and the
    wavelengths come from the solar-weighted passbands.

    Parameters:
        diffraction_fraction: ``f``, the share of the clear combination's core variance
            that scales as the wavelength squared.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    diffraction_fraction: Unit


@dataclass(frozen=True)
class Psf:
    """The PSF block.

    Parameters:
        truncation_px: The radius, in detector pixels, past which a kernel is cut
            and renormalized.
        kernel: The instrument's own kernel, or None for a camera that blurs only
            through a scene's ``optics.psf``.  It is the kernel of the clear combination.
        filter_kernels: The kernel of each filter combination whose kernel was measured,
            keyed in canonical spelling; None for a camera whose PSF does not depend on
            the filter or has only the law.
        filter_law: The width law of every combination not in ``filter_kernels``; None
            for a camera that gives those the clear combination's kernel.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    truncation_px: NonNegInt
    kernel: PsfKernel | None = None
    filter_kernels: dict[FilterCombination, PsfKernel] | None = None
    filter_law: FilterLaw | None = None

    def __post_init__(self) -> None:
        """Refuse a wing past the truncation window, and filter PSFs without a kernel."""
        kernel = self.kernel
        if kernel is None:
            for name in ('filter_kernels', 'filter_law'):
                if getattr(self, name) is not None:
                    raise RuleError(
                        f'{name} needs a kernel to start from',
                        at=(name,),
                        reads=((name,), ('kernel',)),
                    )
            return
        if self.filter_law is not None and not isinstance(kernel.wing, PowerLawWing):
            raise RuleError(
                'filter_law scales the inner radius of a power-law wing, and the kernel has '
                'another form',
                at=('filter_law',),
                reads=(('filter_law',), ('kernel', 'wing', 'form')),
            )
        stated: list[tuple[tuple[str, ...], PsfKernel]] = [(('kernel',), kernel)]
        stated.extend(
            (('filter_kernels', name), k) for name, k in (self.filter_kernels or {}).items()
        )
        for path, each in stated:
            wing = each.wing
            if isinstance(wing, PowerLawWing) and wing.r_outer > self.truncation_px:
                raise RuleError(
                    f'r_outer ({wing.r_outer}) must not exceed truncation_px '
                    f'({self.truncation_px})',
                    at=(*path, 'wing', 'r_outer'),
                    reads=((*path, 'wing', 'r_outer'), ('truncation_px',)),
                )


@dataclass(frozen=True)
class DistortionResidual:
    """The geometric distortion left after the navigator's own distortion model.

    Parameters:
        k1: The radial coefficient on rho^2, rho the field radius normalized to the
            frame.
        k2: The radial coefficient on rho^4.
        nonradial_rms_px: The RMS of the non-radial wander, in native pixels.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    k1: Float
    k2: Float
    nonradial_rms_px: NonNeg


@dataclass(frozen=True)
class DownlinkTable:
    """One downlink table, in its parametric or its tabulated form.

    A parametric table sets ``codes``, ``linear_dn``, ``quadratic_dn``, and
    ``whole_dn``: code ``c`` decodes to ``linear_dn * c + quadratic_dn * c**2``,
    rounded to whole DN when ``whole_dn`` is set.  A tabulated table sets
    ``decoded_dn`` alone, the DN of each code in code order.  Either way the table
    decodes to at least two distinct levels, none negative.

    Parameters:
        codes: The number of codes a parametric table sends, at least 2.
        linear_dn: The linear coefficient of a parametric table.
        quadratic_dn: The quadratic coefficient of a parametric table.
        whole_dn: Whether a parametric table rounds to whole DN.
        decoded_dn: The levels of a tabulated table.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    codes: TableCodes | None = None
    linear_dn: Float | None = None
    quadratic_dn: Float | None = None
    whole_dn: Bool | None = None
    decoded_dn: DecodedLevels | None = None

    def __post_init__(self) -> None:
        """Refuse a table that mixes the two forms, or a parametric table's levels."""
        parametric = {
            'codes': self.codes,
            'linear_dn': self.linear_dn,
            'quadratic_dn': self.quadratic_dn,
            'whole_dn': self.whole_dn,
        }
        stated = sorted(
            name
            for name, value in (*parametric.items(), ('decoded_dn', self.decoded_dn))
            if value is not None
        )
        if stated == ['decoded_dn']:
            return
        if stated != sorted(parametric):
            raise ValueError(
                f'state either decoded_dn alone or all of {sorted(parametric)}; got {stated}'
            )
        _check_decoded_levels(parametric_decoded_dn(self))

    def top_decoded_dn(self) -> float:
        """The largest DN any code of the table decodes to.

        Returns:
            The table's top level, in DN.
        """
        if self.decoded_dn is not None:
            return float(max(self.decoded_dn))
        return float(parametric_decoded_dn(self).max())

    def check_ceiling(self, saturation_dn: float) -> None:
        """Refuse a table whose top decoded value lies above the ADC ceiling.

        The quantizer snaps each DN, already clipped at the ceiling, to the nearest
        decoded value, so a value above the ceiling would put DN in the frame that the
        ADC can never produce.  The scene validator and the detector stage both apply
        this rule.

        Parameters:
            saturation_dn: The ADC ceiling the frame's DN is clipped at.

        Raises:
            ValueError: If the table's top decoded value exceeds ``saturation_dn``.
        """
        top_dn = self.top_decoded_dn()
        if top_dn > saturation_dn:
            raise ValueError(
                f'the downlink table decodes up to {top_dn:g} DN, above the ADC ceiling '
                f'(saturation_dn) of {saturation_dn:g} DN'
            )


def parametric_decoded_dn(table: DownlinkTable) -> np.ndarray[Any, np.dtype[np.float64]]:
    """The DN each code of a parametric table decodes to, in code order.

    This is the curve :class:`~spindoctor.sim.render.detector.sqrt_lut.LUTSqrt`
    decodes through: ``linear_dn * c + quadratic_dn * c**2`` for code ``c``, rounded
    to whole DN when ``whole_dn`` is set.

    Parameters:
        table: A parametric table: all four of its parametric fields are set.

    Returns:
        The decoded DN of each code.
    """
    assert table.codes is not None
    assert table.linear_dn is not None
    assert table.quadratic_dn is not None
    codes = np.arange(table.codes, dtype=np.float64)
    decoded = table.linear_dn * codes + table.quadratic_dn * codes**2
    return np.round(decoded) if table.whole_dn else decoded


@dataclass(frozen=True)
class DownlinkTables:
    """The downlink tables a camera lists.

    Parameters:
        default: The table a frame decodes through when its scene selects none.
        tables: Each table, keyed by name.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    default: Str
    tables: dict[Str, DownlinkTable]

    def __post_init__(self) -> None:
        """Refuse a default that is not one of the tables."""
        if self.default not in self.tables:
            raise RuleError(
                f'{self.default!r} is not one of the tables {sorted(self.tables)}',
                at='default',
                reads=('default', ('tables', self.default)),
            )


@dataclass(frozen=True)
class Filters:
    """The filter combinations a CCD camera catalogs.

    Parameters:
        throughput_e_per_s_per_if: Each combination's electrons per second per native
            pixel at I/F 1.0, keyed by the combination in canonical spelling, such as
            ``CL1+GRN``.
        clear: The clear combination the star zero point refers to.
        passbands: The name of the camera's passband table in
            ``spindoctor/sim/instruments/passbands/`` (see
            :mod:`spindoctor.sim.instruments.passbands`), or None for a camera whose
            passbands are not cataloged.
        polarizer_clear: For a camera whose calibration divides a polarizer frame by
            the clear combination's efficiency, each polarizer element mapped to the
            clear element that takes its place in that combination (``P60`` to
            ``CL1``); None for a camera whose calibration divides every frame by its
            own combination's efficiency.
        reference_sun_distance_au: The Sun distance, in AU, that the throughput table
            holds at.  A surface at distance ``d`` collects the throughput times
            ``(reference_sun_distance_au / d) ** 2``.  None for a camera whose surface
            scale is its detector's unitless pair.
        default_sun_distance_body: The body whose heliocentric distance a scene that
            does not state a Sun distance takes, the camera's primary target, in its SPICE
            name.  None for a camera without one.
        optics_cover_factor: For a camera whose protective optics cover was closed on
            some frames, each combination's rate with the cover on over its rate with the
            cover off, keyed as ``throughput_e_per_s_per_if`` is.  A scene that sets
            ``detector.optics_cover`` multiplies the surface rate by it.  None for a
            camera without a cover.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    throughput_e_per_s_per_if: dict[FilterCombination, Positive]
    clear: Str
    passbands: Str | None = None
    polarizer_clear: dict[Str, Str] | None = None
    reference_sun_distance_au: Positive | None = None
    default_sun_distance_body: Str | None = None
    optics_cover_factor: dict[FilterCombination, Positive] | None = None

    def __post_init__(self) -> None:
        """Refuse a table without a default Sun-distance body, a cover factor without a
        reference Sun distance, or a clear or polarizer error."""
        if self.reference_sun_distance_au is not None and self.default_sun_distance_body is None:
            raise RuleError(
                'a table with a reference Sun distance needs the default Sun-distance body',
                at='default_sun_distance_body',
                reads=('reference_sun_distance_au', 'default_sun_distance_body'),
            )
        if self.optics_cover_factor is not None and self.reference_sun_distance_au is None:
            raise RuleError(
                'a table with optics_cover_factor needs a reference Sun distance, which sets '
                'the surface scale scaled by the cover',
                at='optics_cover_factor',
                reads=('optics_cover_factor', 'reference_sun_distance_au'),
            )
        table = 'throughput_e_per_s_per_if'
        if self.clear not in self.throughput_e_per_s_per_if:
            raise RuleError(
                f'{self.clear!r} is not in {table}',
                at='clear',
                reads=('clear', (table, self.clear)),
            )
        for name in [*(self.polarizer_clear or {}), *(self.polarizer_clear or {}).values()]:
            if canonical_filter_elements(name) != [name]:
                raise RuleError(
                    f'{name!r} is not a single filter element in canonical spelling',
                    at='polarizer_clear',
                    reads=('polarizer_clear',),
                )
        if self.optics_cover_factor is not None and set(self.optics_cover_factor) != set(
            self.throughput_e_per_s_per_if
        ):
            raise RuleError(
                f'optics_cover_factor states every combination of {table}, and no other',
                at='optics_cover_factor',
                reads=('optics_cover_factor', table),
            )
        for combination in self.throughput_e_per_s_per_if:
            counterpart = self.clear_counterpart(combination)
            if counterpart not in self.throughput_e_per_s_per_if:
                raise RuleError(
                    f'{combination!r} has clear counterpart {counterpart!r}, which is not in '
                    f'{table}',
                    at='polarizer_clear',
                    reads=('polarizer_clear', (table, counterpart)),
                )

    def clear_counterpart(self, combination: str) -> str:
        """The combination with each polarizer element replaced by its clear element.

        Parameters:
            combination: A filter combination in canonical spelling.

        Returns:
            The counterpart, which is ``combination`` itself when it lacks a polarizer
            or the camera maps none.
        """
        mapping = self.polarizer_clear or {}
        elements = canonical_filter_elements(combination)
        return '+'.join(mapping.get(element, element) for element in elements)


@dataclass(frozen=True)
class CohortCamera:
    """A real camera whose products an entry emulates in the realism match.

    Parameters:
        mission: The real cohort's mission, such as ``COISS``.
        camera: The camera within the mission, such as ``NAC``.
        spacecraft: The spacecraft that carries the camera, such as ``VG1``, for a
            mission whose cameras differ from one spacecraft to the next; omitted
            for a mission whose cameras are matched by mission and camera alone.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    mission: Str
    camera: Str
    spacecraft: Str | None = None


def _shape_default_rule(mode_name: str) -> AfterValidator:
    """The check of one mode's shape defaults.

    A shape default never turns a mode on, so it may carry neither the mode's
    activation key nor its fixed count.
    """
    mode = ARTIFACT_MODES[mode_name]

    def check(values: object) -> object:
        """Return the shape defaults if they could take effect."""
        for key in (mode.activation, mode.count_alternative):
            if key is not None and key in mode_scene_map(values):
                raise RuleError(
                    f'{key!r} turns the mode on, and a shape default never does; a scene '
                    'sets it, or the mode goes in artifact_modes.instrument_defaults',
                    at=key,
                )
        return values

    return AfterValidator(check)


def _instrument_default_rule(mode_name: str) -> AfterValidator:
    """The check of one mode's ``instrument_defaults`` map.

    The detector chain consults ``instrument_defaults`` for its own stages only, and
    an entry there turns the mode on, so it sets a positive activation key.
    """
    activation = ARTIFACT_MODES[mode_name].activation

    def check(values: object) -> object:
        """Return the map if it turns a detector-stage mode on."""
        if mode_name not in DETECTOR_MODE_ORDER:
            raise ValueError(
                f'{mode_name!r} is not a detector-stage mode the detector chain consults'
            )
        if not mode_scene_map(values).get(activation):
            raise ValueError(
                f'an instrument_defaults entry turns the mode on, so it sets a positive '
                f'{activation!r}'
            )
        return values

    return AfterValidator(check)


def _mode_table(class_name: str, doc: str, rule: Any) -> type[Any]:
    """Build a table with one optional field per registered mode.

    Parameters:
        class_name: The class name.
        doc: The class docstring.
        rule: Called with a mode name, it returns the check of that mode's field.

    Returns:
        The frozen schema dataclass.
    """
    fields = [
        (
            name,
            Annotated[mode.params_type, rule(name)] | None,
            dataclasses.field(default=None),
        )
        for name, mode in ARTIFACT_MODES.items()
    ]
    return dataclasses.make_dataclass(
        class_name,
        fields,
        frozen=True,
        namespace={'__pydantic_config__': SCHEMA_CONFIG, '__doc__': doc, '__module__': __name__},
    )


# Each table is a dataclass built from the registry, which a type checker cannot see
# through, so it reads the two names as object: a table's values are read through
# mode_table_maps, and a misspelled attribute is a type error.
if TYPE_CHECKING:
    ShapeDefaults: TypeAlias = object
    InstrumentDefaultModes: TypeAlias = object
else:
    ShapeDefaults = _mode_table(
        'ShapeDefaults',
        'The shape parameters a scene inherits for each mode it sets without them.',
        _shape_default_rule,
    )
    InstrumentDefaultModes = _mode_table(
        'InstrumentDefaultModes',
        "Each detector-stage mode a scene's instrument_defaults turns on, with its map.",
        _instrument_default_rule,
    )


def mode_table_maps(table: object) -> dict[str, dict[str, Any]]:
    """The map of each mode a :data:`ShapeDefaults` or similar table sets.

    Parameters:
        table: A :data:`ShapeDefaults` or :data:`InstrumentDefaultModes` instance.

    Returns:
        Each mode the table sets, keyed by name, with its map as a scene writes it.
        The dicts, and the lists in them, are fresh.
    """
    return {
        name: mode_scene_map(getattr(table, name))
        for name in ARTIFACT_MODES
        if getattr(table, name) is not None
    }


@dataclass(frozen=True)
class ArtifactModes:
    """The artifact modes an instrument offers, with their defaults.

    Parameters:
        offered: ``'all'``, or the registered modes the instrument offers.
        unavailable_reasons: Why the instrument does not offer a mode, keyed by the
            mode, for a scene that asks for it.
        instrument_defaults: The detector-stage modes a scene's
            ``instrument_defaults`` turns on, each with its map.
        shape_defaults: The shape parameters a scene inherits for each mode it sets
            without them.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    offered: Literal['all'] | list[ModeName]
    unavailable_reasons: dict[ModeName, Str] = field(default_factory=dict)
    instrument_defaults: InstrumentDefaultModes = field(default_factory=InstrumentDefaultModes)
    shape_defaults: ShapeDefaults = field(default_factory=ShapeDefaults)

    def __post_init__(self) -> None:
        """Refuse defaults for a mode that is not offered, or a reason for one that is."""
        for section, table in (
            ('shape_defaults', self.shape_defaults),
            ('instrument_defaults', self.instrument_defaults),
        ):
            for name in mode_table_maps(table):
                if not self.offers(name):
                    raise RuleError(
                        f'{name!r} is not in artifact_modes.offered',
                        at=(section, name),
                        reads=((section, name), 'offered'),
                    )
        for name in self.unavailable_reasons:
            if self.offers(name):
                raise RuleError(
                    f'{name!r} is offered, so it has no unavailability reason',
                    at=('unavailable_reasons', name),
                    reads=(('unavailable_reasons', name), 'offered'),
                )

    def offers(self, mode_name: str) -> bool:
        """Whether the instrument offers ``mode_name``.

        Parameters:
            mode_name: A registered mode name.

        Returns:
            True if ``offered`` is ``'all'`` or lists the mode.
        """
        return self.offered == OFFER_EVERY_MODE or mode_name in self.offered


@dataclass(frozen=True)
class InstrumentEntry:
    """One simulated camera's entry, after its base is merged in.

    Parameters:
        data_units: The units its frames are written in.
        navigator: The navigator block it emulates.
        detector: The detector chain's values.
        readout_modes: The detector values each binning changes, keyed by the
            binning factor; binning 1 is always present.
        star_flux: The star zero point.
        sky_pixel_scale_arcsec: The plate scale, in arcsec per native pixel.
        psf: The PSF block.
        artifact_modes: The artifact modes it offers, with their defaults.
        aliases: Other names a scene may give it.
        detector_id: The physical detector its frames come from, when it shares one
            with another entry; None for its own.
        native_frame_size_px: The native full frame's size, in pixels on a side.  An
            entry whose detector states a shutter offset states it too.
        distortion_residual: The residual distortion, or None for none.
        downlink_tables: Its downlink tables, or None for none.
        filters: Its filter table, or None for none.
        effective_wavelength_nm: The wavelength, in nm, of each filter whose published
            wavelength the simulator chooses a body's measured photometry by, keyed by
            the filter name of the frame labels.  The Cassini entries leave it out, because
            their passband tables give the wavelength.  A camera without a filter table
            has one passband, keyed ``CLEAR``.  A filter left out takes the camera's
            default curve.  None when no filter has a published wavelength.
        methane_band_filters: The filter elements whose passband lies in a methane
            absorption band, in canonical spelling.  A frame through a combination with one
            of them takes a body's methane-band photometry.  Empty by default, when no
            filter of the camera passes a methane band.
        realism_cohort: The real cameras whose products it emulates.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    data_units: DataUnits
    navigator: NavigatorLink
    detector: Detector
    readout_modes: ReadoutModes
    star_flux: StarFlux
    sky_pixel_scale_arcsec: Positive
    psf: Psf
    artifact_modes: ArtifactModes
    aliases: list[Str] = field(default_factory=list)
    detector_id: Str | None = None
    native_frame_size_px: PositiveInt | None = None
    distortion_residual: DistortionResidual | None = None
    downlink_tables: DownlinkTables | None = None
    filters: Filters | None = None
    effective_wavelength_nm: dict[Str, Positive] | None = None
    methane_band_filters: list[Str] = field(default_factory=list)
    realism_cohort: list[CohortCamera] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Refuse a combination of parts the renderer could not honor."""
        model = self.detector.detector_model
        ceiling = ('detector', 'dark_sky_ceiling_if')
        if self.data_units != 'calibrated_if' and self.detector.dark_sky_ceiling_if is not None:
            raise RuleError(
                'the dark-sky ceiling applies only to calibrated_if products, and this '
                f"entry's data_units is {self.data_units}",
                at=ceiling,
                reads=(ceiling, 'data_units'),
            )
        self._check_readout_modes()
        zero_point = 'dn_per_s_vmag0' if model == 'vidicon' else 'e_per_s_vmag0'
        if getattr(self.star_flux, zero_point) is None:
            raise RuleError(
                f'a {model} detector states {zero_point}',
                at='star_flux',
                reads=('star_flux', _MODEL_PATH),
            )
        if self.filters is not None and model == 'vidicon':
            raise RuleError(
                'a filter sets the CCD signal scale; the vidicon DN chain has no reference '
                'exposure for it to set',
                at='filters',
                reads=('filters', _MODEL_PATH),
            )
        self._check_surface_scale_keys(model)
        self._check_effective_wavelengths()
        self._check_methane_band_filters()
        offset = ('detector', 'shutter_offset_sec')
        if self.detector.shutter_offset_sec is not None and self.native_frame_size_px is None:
            raise RuleError(
                'a shutter offset varies across the native frame, so the entry states '
                'native_frame_size_px',
                at=offset,
                reads=(offset, 'native_frame_size_px'),
            )
        self._check_filter_psf()
        self._check_mode_chains()

    def _filter_names(self) -> set[str]:
        """The camera's filters.

        Returns:
            Its filter table's combinations, its vidicon's filters, or ``CLEAR`` for a
            camera that has no filter table and no vidicon.
        """
        if self.filters is not None:
            return set(self.filters.throughput_e_per_s_per_if)
        if self.detector.vidicon is not None:
            return set(self.detector.vidicon.dn_per_s_per_if)
        return {VIDICON_CLEAR_FILTER}

    def _check_effective_wavelengths(self) -> None:
        """Check that each wavelength belongs to a filter of the entry."""
        stated = self.effective_wavelength_nm
        if stated is None:
            return
        at = 'effective_wavelength_nm'
        if self.filters is not None and self.filters.passbands is not None:
            raise RuleError(
                'a passband table gives the effective wavelength, so the entry states no '
                'effective_wavelength_nm',
                at=at,
                reads=(at, ('filters', 'passbands')),
            )
        table = self._filter_names()
        for name in stated:
            if name not in table:
                raise RuleError(
                    f'{name!r} is not a filter of the camera: {sorted(table)}',
                    at=(at, name),
                    reads=((at, name), 'filters', ('detector', 'vidicon')),
                )

    def _check_methane_band_filters(self) -> None:
        """Check that each methane-band filter is an element of one of the camera's filters."""
        elements = {
            item for name in self._filter_names() for item in canonical_filter_elements(name)
        }
        for index, name in enumerate(self.methane_band_filters):
            if name not in elements:
                raise RuleError(
                    f'{name!r} is not a filter element of the camera: {sorted(elements)}',
                    at=('methane_band_filters', index),
                    reads=(('methane_band_filters', index), 'filters', ('detector', 'vidicon')),
                )

    def _check_surface_scale_keys(self, model: str) -> None:
        """Check the detector and readout modes for the surface-scale keys the table sets.

        Parameters:
            model: The detector model, ``ccd`` or ``vidicon``.
        """
        scaled = self.filters is not None and self.filters.reference_sun_distance_au is not None
        keys = ('exposure_ref_sec', 'signal_full_scale_e')
        for key in keys:
            stated = getattr(self.detector, key) is not None
            if scaled and stated:
                raise RuleError(
                    f'the filter table and the Sun distance set the surface scale. The '
                    f'detector leaves out {key}.',
                    at=('detector', key),
                    reads=(('detector', key), ('filters', 'reference_sun_distance_au')),
                )
            if scaled:
                for binning, mode in self.readout_modes.items():
                    if getattr(mode, key) is not None:
                        path = ('readout_modes', binning, key)
                        raise RuleError(
                            f'the filter table and the Sun distance set the surface scale. '
                            f'The readout mode leaves out {key}.',
                            at=path,
                            reads=(path, ('filters', 'reference_sun_distance_au')),
                        )
            needed = key == 'exposure_ref_sec' or model == 'ccd'
            if not scaled and needed and not stated:
                raise RuleError(
                    f'a detector without a reference Sun distance states {key}',
                    at='detector',
                    reads=(
                        ('detector', key),
                        ('filters', 'reference_sun_distance_au'),
                        _MODEL_PATH,
                    ),
                )

    def _check_filter_psf(self) -> None:
        """Check the PSF's per-filter kernels and law against the filter table."""
        psf = self.psf
        if psf.filter_kernels is None and psf.filter_law is None:
            return
        if self.filters is None:
            raise RuleError(
                'a PSF per filter needs the entry to catalog its filters',
                at='psf',
                reads=('psf', 'filters'),
            )
        table = 'throughput_e_per_s_per_if'
        for name in psf.filter_kernels or {}:
            if name not in self.filters.throughput_e_per_s_per_if:
                raise RuleError(
                    f'{name!r} is not in {table}',
                    at=('psf', 'filter_kernels', name),
                    reads=(('psf', 'filter_kernels', name), ('filters', table, name)),
                )
        clear = self.filters.clear
        stated_clear = (psf.filter_kernels or {}).get(clear)
        if stated_clear is not None and stated_clear != psf.kernel:
            raise RuleError(
                f'the clear combination {clear!r} takes the camera kernel, so a '
                'filter_kernels entry for it must equal psf.kernel',
                at=('psf', 'filter_kernels', clear),
                reads=(('psf', 'filter_kernels', clear), ('psf', 'kernel'), ('filters', 'clear')),
            )
        if psf.filter_law is not None and self.filters.passbands is None:
            raise RuleError(
                "filter_law reads each combination's effective wavelength, so the entry "
                'states filters.passbands',
                at=('psf', 'filter_law'),
                reads=(('psf', 'filter_law'), ('filters', 'passbands')),
            )

    def _check_readout_modes(self) -> None:
        """Check the readout modes against the unbinned detector and the native size.

        A scene's gain state is checked against the unbinned table, so a readout mode
        may restate each state's gain but not add or drop a state, and its default
        state, if it sets one, must be in the table.
        """
        base_table = self.detector.gain_e_per_dn_by_state or {}
        native = self.native_frame_size_px
        for binning, mode in self.readout_modes.items():
            path = ('readout_modes', binning)
            if self.detector.detector_model == 'vidicon' and binning != 1:
                raise RuleError(
                    'the vidicon DN chain has no binned readout',
                    at=path,
                    reads=(path, _MODEL_PATH),
                )
            if self.detector.vidicon is not None:
                for key, why in (
                    ('signal_full_scale_frac', 'takes its signal scale from the DN scale'),
                    ('calibrated_sky_if', 'takes its sky level from calibrated_sky_dn'),
                ):
                    if getattr(mode, key) is not None:
                        path_key = (*path, key)
                        raise RuleError(
                            f'a detector with a vidicon chain {why} of its chain, so a '
                            f'readout mode cannot state {key}',
                            at=path_key,
                            reads=(path_key, ('detector', 'vidicon')),
                        )
            table = mode.gain_e_per_dn_by_state
            if table is None:
                table = base_table
            gains = 'gain_e_per_dn_by_state'
            if sorted(table) != sorted(base_table):
                raise RuleError(
                    f'the states {sorted(table)} differ from detector.{gains} {sorted(base_table)}',
                    at=(*path, gains),
                    reads=((*path, gains), ('detector', gains)),
                )
            # A camera without a gain table offers the one implicit state of its chain.
            bias_states = set(table) if table else set(self.detector.gain_table)
            for key in ('bias_dn', 'bias_ls8b_dn'):
                bias = getattr(mode, key)
                if isinstance(bias, dict) and not set(bias) <= bias_states:
                    path_bias = (*path, key)
                    raise RuleError(
                        f'the bias states {sorted(bias)} are not all among the gain states '
                        f'{sorted(bias_states)}',
                        at=path_bias,
                        reads=(path_bias, ('detector', gains)),
                    )
            if (
                mode.bias_dn is not None
                and mode.bias_ls8b_dn is None
                and self.detector.bias_ls8b_dn is not None
            ):
                path_ls8b = (*path, 'bias_ls8b_dn')
                raise RuleError(
                    'the mode states its own bias_dn, so it must state its own bias_ls8b_dn '
                    'too: the detector-level ls8b table holds the unbinned levels',
                    at=path_ls8b,
                    reads=((*path, 'bias_dn'), ('detector', 'bias_ls8b_dn')),
                )
            state = mode.default_gain_state
            if state is not None and state not in table:
                default = (*path, 'default_gain_state')
                raise RuleError(
                    f'state {state} is not in {gains} {sorted(table)}',
                    at=default,
                    reads=(default, (*path, gains, state), ('detector', gains, state)),
                )
            if native is not None and native % binning != 0:
                raise RuleError(
                    f'binning {binning} does not divide native_frame_size_px {native}',
                    at=path,
                    reads=(path, 'native_frame_size_px'),
                )

    def _check_mode_chains(self) -> None:
        """Refuse a mode the entry lists that its detector model's chain never applies.

        If the entry offers a mode, gives it shape defaults, or turns it on, a scene
        that enables it would otherwise render nothing.
        """
        model = self.detector.detector_model
        modes = self.artifact_modes
        listed: list[tuple[KeyPath, str]] = []
        if modes.offered != OFFER_EVERY_MODE:
            listed.extend((('offered',), name) for name in modes.offered)
        for section, table in (
            ('shape_defaults', modes.shape_defaults),
            ('instrument_defaults', modes.instrument_defaults),
        ):
            listed.extend(((section, name), name) for name in mode_table_maps(table))
        for keys, name in listed:
            chains = ARTIFACT_MODES[name].detector_models
            if model not in chains:
                path = ('artifact_modes', *keys)
                raise RuleError(
                    f'{name!r} renders only in the {" and ".join(sorted(chains))} detector '
                    f'chain; a {model} detector never applies it',
                    at=path,
                    reads=(path, _MODEL_PATH),
                )

    def shape_default_map(self, mode_name: str) -> Mapping[str, Any]:
        """The shape defaults the entry states for one mode, as a scene writes them.

        Parameters:
            mode_name: A registered mode name.

        Returns:
            A fresh dict; empty when the entry states none for the mode.
        """
        values = getattr(self.artifact_modes.shape_defaults, mode_name)
        return {} if values is None else mode_scene_map(values)
