"""The rules of the scene's ``instrument_config`` block that read the scene's camera.

The block's type (:class:`~spindoctor.sim.scene.idealized_camera.InstrumentConfig`)
checks each value a scene sets against the camera block's own field type.  The rules
here need more than the block: the navigator block the scene's instrument points at.

- Only a navigator block without ``star_photometry`` reads noise values for its
  faint-star limit: the generic simulated camera's.  Every other camera's limit reads
  its block's ``star_photometry``, as a real frame's does, so a scene for one leaves out
  the read noise and the zero point.
- The navigator block with the scene's block merged over it parses as a camera block,
  so every rule of that type holds for it.

:func:`spindoctor.sim.scene.validate.parse_scene` calls
:func:`check_instrument_config` once per scene, after the typed scene is parsed.
"""

from __future__ import annotations

from spindoctor.config import DEFAULT_CONFIG
from spindoctor.config.sections_camera import CameraBlock
from spindoctor.schema import Issue, SchemaError
from spindoctor.sim.instruments.navigator_link import resolve_sim_inst_config
from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.idealized_camera import InstrumentConfig, InstrumentConfigNoise

__all__ = [
    'STAR_LIMIT_NOISE_KEYS',
    'check_instrument_config',
    'star_limit_noise_unread',
    'star_limit_unread_reason',
]

STAR_LIMIT_NOISE_KEYS = ('read_noise_dn', 'star_flux_dn_per_s_vmag0')
"""The noise values the faint-star limit reads on a block without star photometry."""

_NOISE_PATH = 'instrument_config.noise'
"""The key path of the noise block these checks cover, for error messages."""


def star_limit_noise_unread(block: CameraBlock) -> bool:
    """Whether the faint-star limit of a camera ignores the noise values of its block.

    Parameters:
        block: The instrument's navigator block.

    Returns:
        True for a block with ``star_photometry`` or calibrated frames, whose limit comes
        from that photometry.
    """
    return not (block.star_photometry is None and block.data_units == 'raw_dn')


def star_limit_unread_reason(instrument: str) -> str:
    """The sentence that says why an instrument ignores the star-limit noise values.

    Parameters:
        instrument: The scene's instrument name.

    Returns:
        The sentence.
    """
    return (
        f'Instrument {instrument!r} takes its star limit from the star_photometry of its '
        'navigator block.'
    )


def _check_noise_is_read(
    noise: InstrumentConfigNoise, block: CameraBlock, *, instrument: str, source: str
) -> None:
    """Refuse a star-limit noise value that no frame of the instrument reads.

    The star limit reads ``read_noise_dn`` and ``star_flux_dn_per_s_vmag0`` only on a
    raw-DN block without ``star_photometry``.  A block with ``star_photometry`` gives the
    limit from it, so both keys are refused there.

    Parameters:
        noise: The scene's ``instrument_config.noise``.
        block: The instrument's navigator block, before the scene's block is merged over
            it.  A scene can't change its ``data_units`` or ``star_photometry``.
        instrument: The scene's (already validated) instrument name.
        source: Label used in error messages.

    Raises:
        SimSceneValidationError: If either star-limit value is set on a block with
            ``star_photometry``.
    """
    if not star_limit_noise_unread(block):
        return
    for key in STAR_LIMIT_NOISE_KEYS:
        if getattr(noise, key) is not None:
            raise SimSceneValidationError.for_key(
                source,
                f'{_NOISE_PATH}.{key} is never read. {star_limit_unread_reason(instrument)} '
                'Leave the key out.',
                at=f'{_NOISE_PATH}.{key}',
                reads=[f'{_NOISE_PATH}.{key}', 'instrument'],
            )


def _in_block(path: str) -> str:
    """The scene path of a key path inside the merged block."""
    return f'instrument_config.{path}' if path else 'instrument_config'


def check_instrument_config(
    overlay: InstrumentConfig | None, *, instrument: str, source: str
) -> None:
    """Check a scene's ``instrument_config`` against its camera.

    Parameters:
        overlay: The scene's typed ``instrument_config``, or None when the scene leaves
            the block out.
        instrument: The scene's (already validated) instrument name.
        source: Label used in error messages.

    Raises:
        SimSceneValidationError: If the block sets a noise value that no frame of the
            instrument reads, or the merged navigator block breaks the camera block's
            schema.
    """
    if overlay is None:
        return
    noise = overlay.noise or InstrumentConfigNoise()
    block = resolve_sim_inst_config(DEFAULT_CONFIG, instrument)
    _check_noise_is_read(noise, block, instrument=instrument, source=source)
    try:
        resolve_sim_inst_config(DEFAULT_CONFIG, instrument, overlay)
    except SchemaError as exc:
        issues = [
            Issue(
                issue.source,
                _in_block(issue.path),
                issue.message,
                tuple(_in_block(path) for path in issue.reads),
            )
            for issue in exc.issues
        ]
        lines = '\n'.join(f'{source}: {line}' for line in str(exc).splitlines())
        raise SimSceneValidationError(lines, issues=issues) from exc
