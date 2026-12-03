"""The rules of the scene's ``instrument_config`` block that read the scene's camera.

The block's type (:class:`~spindoctor.sim.scene.idealized_camera.InstrumentConfig`)
checks each value a scene sets against the camera block's own field type.  The rules
here need more than the block: the navigator block the scene's instrument points at,
and the readout modes the instrument offers.

- Only a navigator block without ``star_photometry`` reads noise values for its
  faint-star limit: the generic simulated camera's.  Every other camera's limit reads
  its block's ``star_photometry``, as a real frame's does, so a scene for one leaves out
  the read noise, the zero point, and the binned-mode table.
- A binned-mode entry is for a binning the instrument offers, since no frame reads any
  other.
- The navigator block with the scene's block merged over it parses as a camera block,
  so every rule of that type holds for it.

:func:`spindoctor.sim.scene.validate.parse_scene` calls
:func:`check_instrument_config` once per scene, after the typed scene is parsed.
"""

from __future__ import annotations

from spindoctor.config import DEFAULT_CONFIG
from spindoctor.config.sections_camera import CameraBlock
from spindoctor.schema import SchemaError
from spindoctor.sim.instruments.navigator_link import resolve_sim_inst_config
from spindoctor.sim.instruments.resolvers import cataloged_binnings
from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.idealized_camera import InstrumentConfig, InstrumentConfigNoise

__all__ = ['STAR_LIMIT_NOISE_KEYS', 'check_instrument_config']

STAR_LIMIT_NOISE_KEYS = ('read_noise_dn', 'star_flux_dn_per_s_vmag0')
"""The noise values the faint-star limit reads, unbinned or from a binned-mode entry."""

_NOISE_PATH = 'instrument_config.noise'
"""The key path of the noise block these checks cover, for error messages."""

_TABLE_PATH = f'{_NOISE_PATH}.by_binning'
"""The key path of the binned-mode table, for error messages."""


def _check_noise_is_read(
    noise: InstrumentConfigNoise, block: CameraBlock, *, instrument: str, source: str
) -> None:
    """Refuse a star-limit noise value that no frame of the instrument reads.

    The star limit reads noise values only on a raw-DN block without
    ``star_photometry``, and there only the binned-mode entry for the frame's binning.
    A block with ``star_photometry`` gives the limit from it, so a binned-mode table and
    an unbinned ``read_noise_dn`` or ``star_flux_dn_per_s_vmag0`` are refused there, and
    on a block that reads them an entry for a binning missing from the instrument's
    readout modes is refused.

    Parameters:
        noise: The scene's ``instrument_config.noise``.
        block: The instrument's navigator block, before the scene's block is merged over
            it.  A scene can't change its ``data_units`` or ``star_photometry``.
        instrument: The scene's (already validated) instrument name.
        source: Label used in error messages.

    Raises:
        SimSceneValidationError: If the table or an unbinned star-limit value is set on
            a block with ``star_photometry``, or the table holds an entry for a binning
            the instrument doesn't offer.
    """
    if block.star_photometry is not None or block.data_units != 'raw_dn':
        unread = 'has a star limit that reads the star_photometry of its navigator block'
        if noise.by_binning is not None:
            raise SimSceneValidationError(
                f'{source}: {_TABLE_PATH} is never read: instrument {instrument!r} '
                f'{unread}. Leave the table out.'
            )
        for key in STAR_LIMIT_NOISE_KEYS:
            if getattr(noise, key) is not None:
                raise SimSceneValidationError(
                    f'{source}: {_NOISE_PATH}.{key} is never read: instrument '
                    f'{instrument!r} {unread}. Leave the key out.'
                )
        return
    offered = cataloged_binnings(instrument)
    for binning in noise.by_binning or {}:
        if binning not in offered:
            listed = ', '.join(str(mode) for mode in offered)
            raise SimSceneValidationError(
                f'{source}: {_TABLE_PATH}.{binning} is never read: instrument '
                f'{instrument!r} offers binnings {listed}. Leave the entry out.'
            )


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
        lines = '\n'.join(f'{source}: {line}' for line in str(exc).splitlines())
        raise SimSceneValidationError(lines) from exc
