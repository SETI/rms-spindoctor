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
from typing import TYPE_CHECKING, Any, TypeAlias

from spindoctor.schema import SCHEMA_CONFIG, Bool, RuleError
from spindoctor.sim.artifact_modes import ARTIFACT_MODES
from spindoctor.sim.artifact_modes.params import ArtifactMode
from spindoctor.sim.scene.declare import optional

__all__ = ['Artifacts', 'artifacts_mode_maps']


def _mode_field(mode: ArtifactMode) -> tuple[str, Any, Any]:
    """The block's field for one mode.

    Parameters:
        mode: The mode.

    Returns:
        The field's name, annotation, and declared field.
    """
    if mode.stage == 'detector':
        absent = 'off, unless instrument_defaults turns it on'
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


def _refuse_unimplemented(self: Any) -> None:
    """Refuse a mode the registry reserves but the renderer does not implement yet.

    Raises:
        RuleError: If the block sets such a mode.
    """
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
            Bool | None,
            optional(
                'truth',
                "Whether the emulated camera's own physics render: its cataloged PSF, "
                'distortion residual, and detector noise, and the artifact modes its '
                'entry turns on.',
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
            '__post_init__': _refuse_unimplemented,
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
