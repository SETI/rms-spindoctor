"""Shared construction of catalog star records from typed scene stars.

Both simulator sides build :class:`~spindoctor.support.types.MutableStar`
records from a scene's typed stars: the image-side renderer
(``spindoctor.sim.render.radiance.stars``) to know what to draw and to report in its
output metadata, and the navigator-side star model
(``spindoctor.nav_model.simulated.stars``) to build its
catalog from the navigator view (``obs.nav_params``).  Each side passes its own
type: the navigator a :class:`~spindoctor.sim.scene.idealized.IdealizedStar`, and the
renderer the truth-bearing star, which extends it.  Sharing one
builder keeps the two sides' defaults (position, magnitude, spectral class,
PSF window) identical, so a scene that omits a field cannot silently give
the renderer and the navigator different catalogs.

Only the fields of the idealized type are read here.  The record's ``dn`` field is the
catalog-derived relative flux ``2.512 ** -(vmag - 4)`` -- a pure function of
the catalog magnitude, matching the real catalog reduction
(``spindoctor.nav_model.stars.catalog``) -- not a rendered pixel value.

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
    'DEFAULT_PSF_SIZE',
    'DEFAULT_SPECTRAL_CLASS',
    'DEFAULT_VMAG',
    'star_record',
]

# The PSF fitting-window size a star entry gets when the scene omits one,
# in detector pixels.  Renderer-side scaling to an oversampled grid must
# materialize this default so the downsample's rescale returns it intact.
DEFAULT_PSF_SIZE: tuple[int, int] = (11, 11)

# The spectral class of a star entry that omits one.  G2 is the Sun's class.
DEFAULT_SPECTRAL_CLASS = 'G2'

# The catalog a star entry's record gives when the entry omits one.
DEFAULT_CATALOG_NAME = 'SIM'

# The visual magnitude of a star entry that omits one.
DEFAULT_VMAG = 8.0

# The Sun's Johnson B-V color index.  A star gets this color when the star
# catalog cannot map its spectral class to a color.
DEFAULT_BMV = 0.63


def star_record(
    star: IdealizedStar,
    *,
    index: int,
    default_v: float,
    default_u: float,
) -> MutableStar:
    """Build one catalog star record from a typed scene star.

    The scene's ``v`` / ``u`` (and the defaults standing in for them) are
    already the pixel corner coordinate :class:`~spindoctor.support.types.MutableStar`
    declares, on whatever grid the caller's scene values describe, so they
    are copied through unchanged.  ``move_v`` / ``move_u`` are displacements
    and so need no conversion either.

    Parameters:
        star: One scene ``stars`` entry (only its idealized fields are read).
        index: Zero-based position in the scene's star list; drives the
            record's unique number and default name.
        default_v: V position in pixel corner coordinates used when the entry has no ``v``
            (frame center).
        default_u: U position in pixel corner coordinates used when the entry has no ``u``
            (frame center).

    Returns:
        A fully populated star record at the unshifted catalog position, in
        pixel corner coordinates.
    """
    record = cast(MutableStar, Star())
    record.unique_number = index + 1
    record.catalog_name = DEFAULT_CATALOG_NAME if star.catalog_name is None else star.catalog_name
    record.pretty_name = f'SIM-{index + 1}' if star.name is None else star.name
    record.name = record.pretty_name
    record.v = float(default_v if star.v is None else star.v)
    record.u = float(default_u if star.u is None else star.u)
    record.move_v = float(0.0 if star.move_v is None else star.move_v)
    record.move_u = float(0.0 if star.move_u is None else star.move_u)
    record.vmag = float(DEFAULT_VMAG if star.vmag is None else star.vmag)
    record.spectral_class = (
        DEFAULT_SPECTRAL_CLASS if star.spectral_class is None else star.spectral_class
    )
    record.temperature = Star.temperature_from_sclass(record.spectral_class)
    record.temperature_faked = record.temperature is None
    if record.temperature is None:
        record.temperature = 5780.0
    record.johnson_mag_v = record.vmag
    # The lookup returns None for a class it cannot map, and only then does the
    # star take the default color.  A0 maps to exactly 0.0, so a truthiness test
    # would give every A0 star the solar color.
    bmv = Star.bmv_from_sclass(record.spectral_class or DEFAULT_SPECTRAL_CLASS)
    if bmv is None:
        bmv = DEFAULT_BMV
    record.johnson_mag_b = record.johnson_mag_v + bmv
    record.johnson_mag_faked = False
    # Simulated photometry is authoritative by construction, so it is never
    # saturated nor corrected (see nav_model/stars/saturation.py).
    record.photometry_corrected = False
    record.photometry_saturated = False
    record.ra_pm = 0.0
    record.dec_pm = 0.0
    record.conflicts = ''
    psf_size = DEFAULT_PSF_SIZE if star.psf_size is None else star.psf_size
    record.psf_size = (int(psf_size[0]), int(psf_size[1]))
    # Catalog-relative flux in the navigator's DN convention (see
    # nav_model/stars/catalog/catalog_query.py); derived from vmag, never from the render.
    record.dn = 2.512 ** -(record.vmag - 4.0)
    return record
