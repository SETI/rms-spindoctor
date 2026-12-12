"""The catalog of a simulated scene's stars, as the star model reads a catalog.

A real frame's stars come from catalogs the navigator reads (UCAC4, Tycho-2, and the Yale
Bright Star Catalog).  A simulated frame's come from the scene's published stars, which are
the idealized part of each ``stars`` entry: the catalog position, the magnitude, and the
spectral class.  :class:`SimStarCatalog` holds them as star records at the sky positions
those pixel positions have in the simulated camera, and answers the same box query a
catalog reader does, so the production reduction runs on them unchanged.

The catalog is built from the scene's navigator view alone.  A rendered star's
position, its planted catalog error, its companion, and its brightness change are truth
that the navigator is never given, so none of them can reach a record here.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from typing import Any, cast

from starcat import Star, StarCatalog

from spindoctor.sim.scene.idealized import IdealizedStar
from spindoctor.sim.shared.stars import (
    DEFAULT_SPECTRAL_CLASS,
    DEFAULT_VMAG,
    star_b_minus_v,
)
from spindoctor.support.types import MutableStar

__all__ = ['SimStarCatalog', 'build_sim_star_catalog']

_DEFAULT_TEMPERATURE_K = 5780.0
"""The temperature of a star whose spectral class the catalog cannot map."""


class SimStarCatalog(StarCatalog):
    """The stars of a simulated scene, answering a catalog reader's box query.

    Parameters:
        stars: The catalog's star records, each with a sky position.
    """

    def __init__(self, stars: Sequence[Star]) -> None:
        super().__init__()
        self._stars = tuple(stars)

    @property
    def stars(self) -> tuple[Star, ...]:
        """The catalog's records, in the scene's star order."""
        return self._stars

    def _find_stars(
        self,
        ra_min: float,
        ra_max: float,
        dec_min: float,
        dec_max: float,
        vmag_min: float | None = None,
        vmag_max: float | None = None,
        full_result: bool = True,
        **kwargs: Any,
    ) -> Iterator[Star]:
        """Yield the stars inside one box of sky and of magnitude that does not wrap.

        The base class splits a box that wraps past right ascension zero or across a pole
        before it calls this method.

        Parameters:
            ra_min: Lower right ascension of the box, in radians.
            ra_max: Upper right ascension of the box, in radians.
            dec_min: Lower declination of the box, in radians.
            dec_max: Upper declination of the box, in radians.
            vmag_min: Brightest magnitude, inclusive, or None for no limit.
            vmag_max: Faintest magnitude, inclusive, or None for no limit.
            full_result: Accepted for the catalog interface; every record is complete.
            kwargs: Further criteria of a real catalog, such as ``allow_double``; no scene
                star is double or a galaxy, so none changes the result.

        Yields:
            The stars in the box, in the scene's star order.
        """
        for star in self._stars:
            ra, dec, vmag = star.ra, star.dec, star.vmag
            if ra is None or dec is None or vmag is None:
                continue
            if not (ra_min <= ra <= ra_max and dec_min <= dec <= dec_max):
                continue
            if vmag_min is not None and vmag < vmag_min:
                continue
            if vmag_max is not None and vmag > vmag_max:
                continue
            yield star


def build_sim_star_catalog(
    stars: Sequence[IdealizedStar],
    *,
    frame_shape_vu: tuple[int, int],
    ra_dec_from_vu: Callable[[float, float], tuple[float, float]],
) -> SimStarCatalog:
    """Build the catalog of a scene's navigator-visible stars.

    A star's catalog position is a pixel corner, which ``ra_dec_from_vu`` turns into the
    sky position of that pixel in the simulated camera.  A star has no proper motion, and
    its color follows from its spectral class as the renderer's does.

    Parameters:
        stars: The scene's stars, in the navigator's view.
        frame_shape_vu: The frame's ``(v, u)`` size, in pixels, whose center is the
            position of a star whose entry leaves ``v`` or ``u`` out.
        ra_dec_from_vu: The camera's sky position ``(ra, dec)``, in radians, of a pixel
            corner position ``(v, u)``.

    Returns:
        The catalog.
    """
    records: list[Star] = []
    for index, entry in enumerate(stars):
        record = cast(MutableStar, Star())
        record.unique_number = index + 1
        v, u = entry.position_vu(frame_shape_vu)
        record.ra, record.dec = ra_dec_from_vu(v, u)
        record.vmag = float(DEFAULT_VMAG if entry.vmag is None else entry.vmag)
        record.spectral_class = (
            DEFAULT_SPECTRAL_CLASS if entry.spectral_class is None else entry.spectral_class
        )
        temperature = Star.temperature_from_sclass(record.spectral_class)
        record.temperature = _DEFAULT_TEMPERATURE_K if temperature is None else temperature
        record.name = entry.name_at(index)
        record.b_v = star_b_minus_v(record.spectral_class)
        records.append(cast(Star, record))
    return SimStarCatalog(records)
