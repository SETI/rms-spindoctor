"""Scene star entries for the realism match's star twins.

The matched simulated frame of a real star frame (its twin) holds the catalog stars in
the real frame's field of view.  Which stars it holds is the simulator's shared choice
(:func:`spindoctor.sim.twin_stars.select_twin_stars`).  Each star sits where it appears
in the real frame: its predicted position at the real frame's pointing, moved by the
frame's operator-verified offset.  Each keeps its catalog magnitude.  The twin also holds
the ``sky_counts`` block of the stars fainter than the catalog's limit
(:func:`spindoctor.sim.twin_stars.twin_sky_counts`).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, cast

from spindoctor.obs import ObsSnapshotInst
from spindoctor.sim.twin_stars import CatalogStar, select_twin_stars, twin_star_name

__all__ = [
    'catalog_twin_stars',
    'twin_star_entries',
]


def twin_star_entries(
    stars: Iterable[CatalogStar],
    *,
    offset_vu: tuple[float, float],
    size_vu: tuple[int, int],
) -> list[dict[str, Any]]:
    """Turn the selected catalog stars into a star twin's scene star entries.

    Each star moves from its predicted position by the real frame's verified offset:
    a star predicted at ``(v, u)`` appears at ``(v + dv, u + du)``.  A star is left out
    when its moved position is outside the frame.  Positions and magnitudes are rounded
    to 0.01, and the entries are sorted by magnitude and then by position, so the same
    stars in any order give the same list.

    Parameters:
        stars: The stars of a twin's selection
            (:class:`~spindoctor.sim.twin_stars.TwinStarSelection`).
        offset_vu: The real frame's operator-verified ``(dv, du)`` offset.
        size_vu: The frame's ``(v, u)`` size.  A star is in the frame when its moved
            pixel corner position lies in ``[0, size_v)`` by ``[0, size_u)``.

    Returns:
        One scene star entry per kept star, with the keys ``name``, ``v``, ``u``, and
        ``vmag``.
    """
    dv, du = float(offset_vu[0]), float(offset_vu[1])
    size_v, size_u = float(size_vu[0]), float(size_vu[1])
    entries: list[dict[str, Any]] = []
    for star in stars:
        v = float(star.v) + dv
        u = float(star.u) + du
        if not (0.0 <= v < size_v and 0.0 <= u < size_u):
            continue
        entries.append(
            {
                'name': twin_star_name(star),
                'v': round(v, 2),
                'u': round(u, 2),
                'vmag': round(float(cast(float, star.vmag)), 2),
            }
        )
    entries.sort(key=lambda entry: (entry['vmag'], entry['v'], entry['u'], entry['name']))
    return entries


def catalog_twin_stars(
    obs: ObsSnapshotInst,
    *,
    instrument: str,
    exposure_sec: float,
    offset_vu: tuple[float, float],
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """The scene star entries and background sky for one real star frame's twin.

    Parameters:
        obs: The real observation.
        instrument: The sim instrument the frame is matched against.
        exposure_sec: The real frame's exposure in seconds.
        offset_vu: The real frame's operator-verified ``(dv, du)`` offset.

    Returns:
        The twin's scene star entries, which are empty when no catalog star qualifies, and
        its ``sky_counts`` block, which is None when the twin's faint cutoff does not
        reach past the catalog's limit.
    """
    selection = select_twin_stars(obs, instrument=instrument, exposure_sec=exposure_sec)
    size_vu = (int(obs.data_shape_vu[0]), int(obs.data_shape_vu[1]))
    entries = twin_star_entries(selection.stars, offset_vu=offset_vu, size_vu=size_vu)
    return entries, selection.sky_counts
