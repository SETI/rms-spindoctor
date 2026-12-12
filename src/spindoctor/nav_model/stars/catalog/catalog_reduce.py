"""Star catalog reduction: bin-by-bin search, duplicate merge, and overlap marking."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np

from spindoctor.nav_model.stars.catalog.catalog_helpers import (
    CATALOG_MAGNITUDE_BINS,
    REFERENCE_QUERY_BRIGHT_LIMIT_MAG,
    UCAC4_HALF_MILLIMAG,
    catalog_query_margin,
)
from spindoctor.nav_model.stars.catalog.catalog_query import psf_window_fits_extfov, stars_in_extfov
from spindoctor.nav_model.stars.predicted_snr import star_camera_mag
from spindoctor.nav_model.stars.saturation import (
    REFERENCE_CATALOGS as _PHOTOMETRY_REFERENCE_CATALOGS,
)
from spindoctor.nav_model.stars.saturation import (
    UCAC4_SATURATION_VMAG_LIMIT,
    correct_star_photometry,
)

if TYPE_CHECKING:  # pragma: no cover - typing-only import
    from starcat import Star

    from spindoctor.config import Config
    from spindoctor.obs import ObsSnapshotInst
    from spindoctor.support.types import MutableStar


@dataclass(frozen=True)
class CatalogSearch:
    """The merged star list, and whether the search stopped at the star budget.

    Parameters:
        stars: The list :func:`reduce_catalogs` returns.
        budget_reached: Whether a catalog's search stopped on a full budget of usable stars,
            or the merged list was cut to the budget; such a list can miss usable stars.
    """

    stars: list[MutableStar]
    budget_reached: bool


def reduce_catalogs(
    obs: ObsSnapshotInst,
    config: Config,
    *,
    radec_movement: tuple[float, float] | None = None,
) -> list[MutableStar]:
    """Walk every configured catalog, deduplicate, and return the merged list.

    Catalogs are walked in the order the observation names them
    (:meth:`~spindoctor.obs.obs_snapshot_inst.ObsSnapshotInst.star_catalog_names`): the order
    configured in ``config.sky.stars.catalogs`` for a real frame, and the scene's own
    catalog for a simulated one.
    Within each catalog the search proceeds bin-by-bin against
    ``CATALOG_MAGNITUDE_BINS`` until the configured ``max_stars`` budget
    is hit.  The bins split the magnitude the catalog lists (UCAC4's
    aperture magnitude, Johnson V for the others), and every star a bin
    pulls is kept whose camera magnitude (see
    :func:`~spindoctor.nav_model.stars.predicted_snr.star_camera_mag`) lies
    within the observation's usable range (a UCAC4 star brighter than the
    saturation limit is judged after the bright-end correction instead); the
    first and last bins reach
    :func:`~spindoctor.nav_model.stars.catalog.catalog_helpers.catalog_query_margin`
    past that range.  Across
    catalogs, stars whose RA/DEC and magnitude match a star already kept
    from an earlier (more precise) catalog are dropped; the kept entry
    inherits any nicer ``name`` field the later catalog supplies.

    Parameters:
        obs: Observation snapshot supplying extfov RA/DEC limits.
        config: Project config carrying the catalog ordering and
            duplicate thresholds.
        radec_movement: Optional half-exposure ``(dra, ddec)`` shift.

    Returns:
        Merged star list with image-space fields populated, sorted by
        descending DN, capped at ``config.sky.stars.max_stars``.
    """
    return search_catalogs(obs, config, radec_movement=radec_movement).stars


def search_catalogs(
    obs: ObsSnapshotInst,
    config: Config,
    *,
    radec_movement: tuple[float, float] | None = None,
) -> CatalogSearch:
    """Reduce the catalogs as :func:`reduce_catalogs` does, and report the star budget.

    Parameters:
        obs: As for :func:`reduce_catalogs`.
        config: As for :func:`reduce_catalogs`.
        radec_movement: As for :func:`reduce_catalogs`.

    Returns:
        The star list and whether the search stopped at the budget.
    """
    stars_config = config.sky.stars
    max_stars = stars_config.max_stars
    mag_min_cap = obs.star_min_usable_vmag()
    mag_max_cap = obs.star_max_usable_vmag()
    color_term = obs.star_color_term()

    duplicate_radec = float(np.radians(stars_config.duplicate_ra_dec_threshold_arcsec / 3600.0))
    duplicate_vmag = stars_config.duplicate_vmag_threshold
    overlap_vmag = stars_config.overlapping_vmag_threshold

    kept: list[MutableStar] = []
    photometry_reference: list[MutableStar] = []
    budget_reached = False

    catalog_names = obs.star_catalog_names(config)
    for catalog_name in catalog_names:
        next_per_catalog: list[MutableStar] = []
        margin = catalog_query_margin(catalog_name, color_term)
        first_bin = True
        seen_numbers: set[int | None] = set()
        for mag_min, mag_max in itertools.pairwise(CATALOG_MAGNITUDE_BINS):
            if mag_min > mag_max_cap:
                break
            if mag_max < mag_min_cap:
                continue
            last_bin = mag_max >= mag_max_cap or mag_max == CATALOG_MAGNITUDE_BINS[-1]
            # A star's camera magnitude can sit in a different bin from the
            # magnitude its catalog lists, so the bins split the catalog's
            # magnitude and every star is kept by its camera magnitude over the
            # whole usable range.  Only the outermost bins reach past that range.
            # UCAC4 lists whole millimagnitudes and its query is inclusive, so an
            # interior bin stops half a millimagnitude short of its upper edge and
            # a star on the edge belongs to the next bin alone.
            low = mag_min_cap - margin if first_bin else mag_min
            if first_bin and catalog_name in _PHOTOMETRY_REFERENCE_CATALOGS:
                # A reference brighter than the usable range corrects its saturated
                # twin, so the reference query reads on to the brightest stars.
                low = min(low, REFERENCE_QUERY_BRIGHT_LIMIT_MAG)
            high = mag_max_cap + margin if last_bin else mag_max
            if catalog_name == 'ucac4' and not last_bin:
                high -= UCAC4_HALF_MILLIMAG
            chunk = stars_in_extfov(
                obs,
                config,
                catalog_name=catalog_name,
                mag_min=mag_min_cap,
                mag_max=mag_max_cap,
                catalog_window=(low, high),
                radec_movement=radec_movement,
            )
            # A star on a bin edge comes back from both bins when the catalog reader
            # includes both ends of a bin, so a star the catalog has already given is
            # skipped by its identifier, whatever the reader does at an edge.
            for star in chunk:
                if star.unique_number not in seen_numbers:
                    seen_numbers.add(star.unique_number)
                    next_per_catalog.append(star)
            first_bin = False
            # A bright UCAC4 star kept past the usable range for the correction does not
            # count against the budget, since the correction may yet drop it.
            n_usable = sum(
                1
                for star in next_per_catalog
                if mag_min_cap <= star_camera_mag(star, color_term) <= mag_max_cap
            )
            budget_reached = budget_reached or n_usable >= max_stars
            if n_usable >= max_stars or last_bin:
                break

        if catalog_name in _PHOTOMETRY_REFERENCE_CATALOGS:
            # Keep the full in-field YBSC and Tycho-2 sets as the photometric
            # reference even where the merge later drops individual entries as
            # duplicates; the bright-end correction reads from them below.
            photometry_reference += next_per_catalog
            # A reference outside the camera's range is a reference only: left in the
            # merge it would shadow an in-range duplicate of the same star from a later
            # catalog and then be cut, taking the star out of the list altogether.
            next_per_catalog = [
                star
                for star in next_per_catalog
                if mag_min_cap <= star_camera_mag(star, color_term) <= mag_max_cap
            ]

        kept = _merge_catalogs(
            kept,
            next_per_catalog,
            duplicate_radec=duplicate_radec,
            duplicate_vmag=duplicate_vmag,
        )

    # UCAC4 aperture photometry saturates at the bright end, and so does the
    # APASS V that replaces it, so a merged UCAC4 star can carry a magnitude
    # several magnitudes too faint.  YBSC and Tycho-2 are authoritative through
    # the saturated regime (Tycho-2 reaches the V6.5 to V10 stars YBSC misses);
    # correct the merged list against them before overlaps and DN ordering are
    # computed so both depend on the true brightness.  Run the correction
    # whenever a reference catalog is configured, even when its in-field query
    # returned nothing: a bright UCAC4 record with no reference in either catalog
    # must still be flagged saturated rather than silently trusted.
    reference_configured = any(name in _PHOTOMETRY_REFERENCE_CATALOGS for name in catalog_names)
    if reference_configured:
        kept = correct_star_photometry(
            kept,
            photometry_reference,
            match_radius_rad=duplicate_radec,
            duplicate_vmag=duplicate_vmag,
            catalog_order=catalog_names,
            color_term=color_term,
            saturation_limit=UCAC4_SATURATION_VMAG_LIMIT,
        )
        kept = _refit_corrected_windows(obs, kept)
    # The bright UCAC4 stars kept past the usable range for the correction are judged
    # now, on their corrected camera magnitudes, like every other star.  A star flagged
    # saturated that the correction leaves outside the range is dropped too.
    kept = [
        star for star in kept if mag_min_cap <= star_camera_mag(star, color_term) <= mag_max_cap
    ]

    _mark_visual_overlaps(kept, overlap_vmag=overlap_vmag, color_term=color_term)

    kept.sort(key=lambda s: s.dn, reverse=True)
    return CatalogSearch(kept[:max_stars], budget_reached or len(kept) > max_stars)


def _refit_corrected_windows(obs: ObsSnapshotInst, stars: list[MutableStar]) -> list[MutableStar]:
    """Give each star corrected by a reference the PSF window of its corrected magnitude.

    The query chose a UCAC4 star's window from the magnitude UCAC4 lists, which a
    saturated star reads too faint.  Once a reference has replaced that magnitude the
    window follows it, and a star whose larger window no longer fits the extended frame
    is dropped, as the query's edge cut would have dropped it.  The start and end
    positions of the exposure are not kept on the record, so they are taken as the
    star's position less and plus half its movement.

    Parameters:
        obs: Observation snapshot, which supplies the PSF size and the extended frame.
        stars: The star list after the photometry correction.

    Returns:
        The stars whose corrected window fits, in their original order.
    """
    fitted: list[MutableStar] = []
    for star in stars:
        if star.photometry_corrected:
            # The catalog's records are starcat stars, whatever protocol they are handled by.
            psf_size = obs.star_psf_size(cast('Star', star))
            if psf_size != star.psf_size:
                star.psf_size = psf_size
                half_u = star.move_u / 2.0
                half_v = star.move_v / 2.0
                positions = (
                    (star.u, star.v),
                    (star.u - half_u, star.v - half_v),
                    (star.u + half_u, star.v + half_v),
                )
                if not psf_window_fits_extfov(obs, psf_size, positions):
                    continue
        fitted.append(star)
    return fitted


def _merge_catalogs(
    earlier: list[MutableStar],
    later: list[MutableStar],
    *,
    duplicate_radec: float,
    duplicate_vmag: float,
) -> list[MutableStar]:
    """Merge ``later`` into ``earlier``, dropping duplicates.

    ``earlier`` wins on conflict; ``later`` only contributes a star
    whose proper-motion RA/DEC and V-magnitude are not within
    ``duplicate_radec`` (radians) and ``duplicate_vmag`` (mag) of any
    ``earlier`` entry.  When a duplicate is found and the earlier
    entry has no name but the later one does, the earlier entry's
    ``pretty_name`` is upgraded to the later catalog's name string.

    Parameters:
        earlier: Stars from a higher-precedence catalog (already
            reduced).  Modified in place to upgrade names.
        later: Stars from a lower-precedence catalog.
        duplicate_radec: Threshold in radians for matching RA and DEC.  The RA difference
            is the shortest one around the circle, so a pair across RA zero matches, and
            it is scaled by the cosine of the declination into an angle on the sky.
        duplicate_vmag: Threshold in V-magnitude for matching brightness.

    Returns:
        Combined list (``earlier`` followed by the kept additions).
    """
    if not earlier:
        return list(later)
    earlier.sort(key=lambda s: s.dec_pm)
    later.sort(key=lambda s: s.dec_pm)
    additions: list[MutableStar] = []
    for star in later:
        is_dup = False
        for prev in earlier:
            if prev.dec_pm - star.dec_pm > duplicate_radec:
                # Sorted-prefix early-out.
                break
            if (
                abs(prev.dec_pm - star.dec_pm) < duplicate_radec
                and abs(
                    ((prev.ra_pm - star.ra_pm + math.pi) % (2.0 * math.pi) - math.pi)
                    * math.cos(star.dec_pm)
                )
                < duplicate_radec
                and abs(cast(float, prev.vmag) - cast(float, star.vmag)) < duplicate_vmag
            ):
                if (not prev.name) and star.name:
                    # The kept star has no catalog name but this duplicate does:
                    # adopt both ``name`` and ``pretty_name`` so the merged star
                    # carries the real identity (previously only ``pretty_name``
                    # was copied, leaving ``name`` empty and inconsistent with
                    # this very guard).
                    prev.name = star.name
                    prev.pretty_name = star.pretty_name
                is_dup = True
                break
        if not is_dup:
            additions.append(star)
    return earlier + additions


def _mark_visual_overlaps(
    stars: list[MutableStar], *, overlap_vmag: float, color_term: float
) -> None:
    """Mark stars whose PSF supports overlap.

    Two-star overlap policy, on the stars' camera magnitudes (see
    :func:`~spindoctor.nav_model.stars.predicted_snr.star_camera_mag`):

    * If both stars have similar magnitudes (``|delta_mag| <
      overlap_vmag``), tag both with conflict ``'STAR'``: each one
      blinds the centroid fit for the other.
    * Otherwise, tag only the fainter one -- the brighter star's PSF
      will dominate.

    Parameters:
        stars: All catalog stars after reduction.
        overlap_vmag: Magnitude delta below which both stars are tagged.
        color_term: The camera's color term.
    """
    n = len(stars)
    if n < 2:
        return
    # Sort by V (vertical pixel) so the inner loop can early-out once
    # consecutive entries are far enough apart in V to clear the overlap.
    stars.sort(key=lambda s: s.v, reverse=False)
    # The v gap of a pair depends on both PSF sizes, so a later star can have a larger gap
    # than the pair that is being tested.  The scan stops only when even the largest PSF
    # among the remaining stars could not reach, which ``tail_max_v[j]`` holds.
    tail_max_v = [0] * (n + 1)
    for k in range(n - 1, -1, -1):
        tail_max_v[k] = max(stars[k].psf_size[0], tail_max_v[k + 1])
    for i in range(n):
        for j in range(i + 1, n):
            si = stars[i]
            sj = stars[j]
            dv = sj.v - si.v
            if dv >= (si.psf_size[0] + tail_max_v[j]) / 2:
                # Stars are sorted by v ascending, so every later star only moves
                # further away, and none of them has a PSF large enough to close it.
                break
            v_gap = (si.psf_size[0] + sj.psf_size[0]) / 2
            u_gap = (si.psf_size[1] + sj.psf_size[1]) / 2
            if abs(dv) < v_gap and abs(si.u - sj.u) < u_gap:
                delta_mag = star_camera_mag(sj, color_term) - star_camera_mag(si, color_term)
                if abs(delta_mag) < overlap_vmag:
                    si.conflicts = 'STAR'
                    sj.conflicts = 'STAR'
                elif delta_mag > 0:
                    sj.conflicts = 'STAR'
                else:
                    si.conflicts = 'STAR'
