"""Shared construction of catalog star records from typed scene stars.

The image-side renderer (``spindoctor.sim.render.radiance.stars``) builds a
:class:`~spindoctor.support.types.MutableStar` record from each of a scene's typed stars,
to know what to draw and to report in its output metadata.  The navigator's catalog of
the scene's stars (``spindoctor.obs.sim_star_catalog``) takes the same defaults from this
module (position, magnitude, spectral class, color), so a scene that omits a field cannot
silently give the renderer and the navigator different catalogs.

Only the fields of the idealized type are read here.

A scene states every position as a pixel corner -- integer ``N`` is the
boundary between pixel ``N - 1`` and pixel ``N``, so the center of pixel
``N`` is ``N + 0.5`` -- which is the pixel corner coordinate a star record declares.  The
scene value therefore IS the record value and this builder copies it
through.  The half pixel that separates it from a pixel-centric position comes off
only where something indexes an array: the renderer's deposit and the star
model's extended-FOV position.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from starcat import Star

from spindoctor.support.types import MutableStar

if TYPE_CHECKING:  # pragma: no cover - typing-only import
    # The idealized module imports this module's defaults, so it is imported here for
    # the annotations only.
    from spindoctor.sim.scene.idealized import IdealizedStar

__all__ = [
    'DEFAULT_BMV',
    'DEFAULT_CATALOG_NAME',
    'DEFAULT_SPECTRAL_CLASS',
    'DEFAULT_VMAG',
    'star_b_minus_v',
    'star_record',
]

# The spectral class of a star entry that omits one.  G2 is the Sun's class.
DEFAULT_SPECTRAL_CLASS = 'G2'

# The catalog a star entry's record gives when the entry omits one.
DEFAULT_CATALOG_NAME = 'SIM'

# The visual magnitude of a star entry that omits one.
DEFAULT_VMAG = 8.0

# The Sun's Johnson B-V color index.  A star gets this color when the star
# catalog cannot map its spectral class to a color.
DEFAULT_BMV = 0.63


def star_b_minus_v(spectral_class: str | None) -> float:
    """Return a star's Johnson B - V color from its spectral class.

    The lookup returns None for a class it cannot map, and only then does the star take
    the default color.  A0 maps to exactly 0.0, so a truthiness test would give every A0
    star the solar color.

    Parameters:
        spectral_class: The star's spectral class, or None.

    Returns:
        The color index, in magnitudes.
    """
    bmv = Star.bmv_from_sclass(spectral_class or DEFAULT_SPECTRAL_CLASS)
    return DEFAULT_BMV if bmv is None else float(bmv)


def star_record(
    star: IdealizedStar,
    *,
    index: int,
    frame_shape_vu: tuple[int, int],
) -> MutableStar:
    """Build one catalog star record from a typed scene star.

    The star's position (:meth:`~spindoctor.sim.scene.idealized.IdealizedStar.position_vu`)
    is the pixel corner coordinate that :class:`~spindoctor.support.types.MutableStar`
    declares, on whatever grid the caller's frame shape describes, so it is copied
    through unchanged.

    Parameters:
        star: One scene ``stars`` entry (only its idealized fields are read).
        index: Zero-based position in the scene's star list; drives the
            record's unique number and default name.
        frame_shape_vu: The frame's ``(v, u)`` size, in pixels, whose center is the
            position of a star whose entry leaves ``v`` or ``u`` out.

    Returns:
        A star record at the unshifted catalog position, in pixel corner coordinates,
        holding what the renderer draws a star from: its name, magnitude, spectral class,
        temperature, and Johnson magnitudes.
    """
    record = cast(MutableStar, Star())
    record.unique_number = index + 1
    record.catalog_name = DEFAULT_CATALOG_NAME if star.catalog_name is None else star.catalog_name
    record.pretty_name = star.name_at(index)
    record.name = record.pretty_name
    record.v, record.u = star.position_vu(frame_shape_vu)
    record.vmag = float(DEFAULT_VMAG if star.vmag is None else star.vmag)
    record.spectral_class = (
        DEFAULT_SPECTRAL_CLASS if star.spectral_class is None else star.spectral_class
    )
    record.temperature = Star.temperature_from_sclass(record.spectral_class)
    if record.temperature is None:
        record.temperature = 5780.0
    record.johnson_mag_v = record.vmag
    record.johnson_mag_b = record.johnson_mag_v + star_b_minus_v(record.spectral_class)
    return record
