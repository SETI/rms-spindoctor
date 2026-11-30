"""The ``artifacts`` block: the scene's defects, one map per artifact mode.

:data:`Artifacts` holds the block's two switches and one optional field per mode of
the artifact-mode registry (:data:`spindoctor.sim.artifact_modes.ARTIFACT_MODES`).  A
mode's field holds an instance of the mode's parameter type, which the registry builds
from the mode's declared parameters, so each parameter's type, range, default, and
meaning are declared once, in the registry, and the scene and the instrument catalog
check a mode's map alike.  The whole block is truth: it plants defects the navigator
is never told about.

The rules that read the scene's camera, that the camera offers each mode the block
sets and that the frame's detector chain renders it, are in
:mod:`spindoctor.sim.scene.rules_detector`.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, get_args

from spindoctor.schema import SCHEMA_CONFIG, Bool, RuleError
from spindoctor.sim.artifact_modes import ARTIFACT_MODES
from spindoctor.sim.artifact_modes.params import ArtifactMode
from spindoctor.sim.scene.declare import optional

__all__ = [
    'INSTRUMENT_DEFAULT_GROUPS',
    'Artifacts',
    'InstrumentDefaultGroup',
    'artifacts_mode_maps',
    'instrument_default_groups',
]

#: A group of the emulated camera's cataloged defaults that ``instrument_defaults`` can
#: turn on by name: ``optics`` (the PSF kernel and distortion residual), ``noise`` (shot
#: noise, read noise, dark current, the calibration residuals, and the vidicon read
#: noise), ``cosmic_rays`` (the cosmic-ray rate, readout dwell, deposit, and spread), and
#: ``detector_artifacts`` (the detector artifact modes the camera's entry turns on).
InstrumentDefaultGroup = Literal['optics', 'noise', 'cosmic_rays', 'detector_artifacts']

#: Every group name, in the order the documentation and the scene editor list them.
INSTRUMENT_DEFAULT_GROUPS: tuple[str, ...] = get_args(InstrumentDefaultGroup)


def instrument_default_groups(value: bool | Sequence[str] | None) -> frozenset[str]:
    """The groups of camera defaults an ``instrument_defaults`` value turns on.

    Parameters:
        value: The switch as a scene writes it: true for every group, false or absent
            (None) for none, or a sequence of group names.

    Returns:
        The group names it turns on.
    """
    if value is True:
        return frozenset(INSTRUMENT_DEFAULT_GROUPS)
    if value is None or value is False:
        return frozenset()
    return frozenset(value)


def _mode_field(mode: ArtifactMode) -> tuple[str, Any, Any]:
    """The block's field for one mode.

    Parameters:
        mode: The mode.

    Returns:
        The field's name, annotation, and declared field.
    """
    if mode.stage == 'detector':
        absent = 'off, unless the detector_artifacts group of instrument_defaults turns it on'
    else:
        absent = 'off'
    description = (
        f"{mode.summary} The {mode.stage} stage renders it from this mapping of the mode's "
        'parameters.'
    )
    return (
        mode.name,
        mode.params_type | None,
        optional('truth', description, when_absent=absent),
    )


def _check_block(self: Any) -> None:
    """Refuse an empty or repeating group list, and a mode not implemented yet.

    Raises:
        RuleError: If ``instrument_defaults`` is an empty list or names a group twice,
            or the block sets a mode the registry reserves but the renderer does not
            implement yet.
    """
    groups = self.instrument_defaults
    if isinstance(groups, tuple):
        if not groups:
            raise RuleError(
                'an empty list turns on no camera defaults; write false',
                at='instrument_defaults',
            )
        repeated = sorted({name for name in groups if groups.count(name) > 1})
        if repeated:
            raise RuleError(f'names {", ".join(repeated)} more than once', at='instrument_defaults')
    for name, mode in ARTIFACT_MODES.items():
        if getattr(self, name) is not None and not mode.implemented:
            raise RuleError(f'artifact mode {name!r} is not yet implemented', at=name)


def _build_artifacts() -> type[Any]:
    """Build the block's type: its two switches and one field per registered mode.

    Returns:
        The frozen schema dataclass.
    """
    fields: list[tuple[str, Any, Any]] = [
        (
            'instrument_defaults',
            Bool | tuple[InstrumentDefaultGroup, ...] | None,
            optional(
                'truth',
                "Which of the emulated camera's cataloged defaults render: true for all, "
                'or a list of groups. optics is its PSF kernel and distortion residual; '
                'noise is its shot noise, read noise, dark current, calibration '
                'residuals, and vidicon read noise; cosmic_rays is its cosmic-ray rate, '
                'readout dwell, deposit, and spread; detector_artifacts is the detector '
                'artifact modes its entry turns on. A key the scene sets wins over its group.',
                default=False,
            ),
        ),
        (
            'adversarial',
            Bool | None,
            optional(
                'truth',
                'Whether the stochastic modes place their events on the navigation '
                'features, such as a limb arc, a ring edge, or a star, instead of '
                'uniformly.',
                default=False,
            ),
        ),
        *(_mode_field(mode) for mode in ARTIFACT_MODES.values()),
    ]
    return dataclasses.make_dataclass(
        'Artifacts',
        fields,
        frozen=True,
        kw_only=True,
        namespace={
            '__pydantic_config__': SCHEMA_CONFIG,
            '__doc__': 'The artifacts block: its two switches and one map per artifact mode.',
            '__module__': __name__,
            '__post_init__': _check_block,
        },
    )


# The block's type is built from the registry, which a type checker cannot see
# through, so it reads the name as object; artifacts_mode_maps reads the modes it sets.
if TYPE_CHECKING:
    Artifacts: TypeAlias = object
else:
    Artifacts = _build_artifacts()


def artifacts_mode_maps(artifacts: object) -> dict[str, object]:
    """The parameter instance of each mode an ``artifacts`` block sets.

    Parameters:
        artifacts: An :data:`Artifacts` instance.

    Returns:
        Each mode the block sets, keyed by name, with its parameter instance.
    """
    return {
        name: getattr(artifacts, name)
        for name in ARTIFACT_MODES
        if getattr(artifacts, name) is not None
    }
