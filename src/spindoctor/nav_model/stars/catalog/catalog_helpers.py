"""Shared star-catalog helpers: bins, margins, UCAC4 photometry, getters, aberration."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, cast

import polymath
from oops import Event
from starcat import (
    SpiceStarCatalog,
    Star,
    UCAC4Star,
    UCAC4StarCatalog,
    YBSCStarCatalog,
)

if TYPE_CHECKING:  # pragma: no cover - typing-only import
    from spindoctor.obs import ObsSnapshotInst
    from spindoctor.support.types import MutableStar


# Public so tests can pin against the same coarse magnitude grid the
# pipeline uses.  Stars are pulled bin by bin until the configured
# ``max_stars`` budget is hit; this avoids the worst case of pulling
# every dim star in a degree-square chunk of UCAC4.
CATALOG_MAGNITUDE_BINS: tuple[float, ...] = (
    0.0,
    8.0,
    9.0,
    10.0,
    10.5,
    11.0,
    11.5,
    12.0,
    12.5,
    13.0,
    14.0,
    15.0,
    16.0,
    17.0,
)
"""Magnitude bin edges used to walk catalogs incrementally.

The bins are tighter near the threshold (10.0-13.0) where most catalog
stars in a typical Cassini-WAC FOV live, and looser at the bright and
faint ends.  They split the magnitude each catalog lists.  The walk stops
when the configured ``max_stars`` budget is reached or the next bin's
lower edge exceeds the obs's ``star_max_usable_vmag()`` plus the catalog's
query margin (see :func:`catalog_query_margin`).
"""


# The UCAC4 photometry constants below convert the catalog's own magnitude, the UCAC
# aperture magnitude (a single wide band, 579-642 nm), to Johnson V.  They were measured
# on the 47,087 UCAC4 stars to aperture magnitude 16 in the fields of the 98 Galileo and
# 341 LORRI star-field frames the star-limit measurement accepted (#1257), fitted on the
# 4,404 of them with APASS V 10-14, APASS V and B both measured, and 2MASS J and K both
# of grade A-D.  Each fit is a least-squares line with 3-sigma clipping.

UCAC4_APASS_MAX_SIGMA: float = 0.90
"""Largest APASS magnitude error, in magnitudes, that marks a measured APASS magnitude.

UCAC4 documents the valid range of an APASS error as -0.90 to +0.90 mag (a negative error
marks a single observation).  An error of exactly zero marks a Tycho-2 magnitude that
UCAC4 substituted for a missing APASS one, and an error outside the range is not a valid
error.  Neither is treated as an APASS measurement.
"""

# V - aperture = -0.0707 + 0.4893 (J - K), scatter 0.083 mag after clipping (4,102 stars
# kept); without a color the scatter is 0.156.  The residual stays within 0.025 mag of zero
# across J - K 0.0-1.5 and APASS V 10-14.
UCAC4_TWOMASS_V_ZERO_POINT: float = -0.0707
"""Johnson V minus the UCAC4 aperture magnitude of a star with 2MASS J - K of zero."""

UCAC4_TWOMASS_V_PER_J_MINUS_K: float = 0.4893
"""Change of Johnson V minus the UCAC4 aperture magnitude per magnitude of 2MASS J - K."""

# B - V = 0.0980 + 1.5294 (J - K), scatter 0.084 mag after clipping (4,162 stars kept).
UCAC4_TWOMASS_B_MINUS_V_ZERO_POINT: float = 0.0980
"""Johnson B - V of a star with 2MASS J - K of zero."""

UCAC4_TWOMASS_B_MINUS_V_PER_J_MINUS_K: float = 1.5294
"""Change of Johnson B - V per magnitude of 2MASS J - K."""

# The median of V - aperture over the same 4,404 stars is +0.161 mag; the robust spread
# about it is 0.156 mag, set by the color term the fallback cannot see.
UCAC4_UNCORRECTED_V_OFFSET: float = 0.161
"""Johnson V minus the UCAC4 aperture magnitude for a star with no usable color.

This is the uncorrected fallback, used only when a star has neither an APASS V magnitude
nor 2MASS J and K of grade A-D.  It removes the mean offset of the aperture magnitude
from Johnson V, but not the part that depends on the star's color.
"""

REFERENCE_QUERY_BRIGHT_LIMIT_MAG: float = -2.0
"""Magnitude from which a YBSC or Tycho-2 query reads, at its bright end.

A reference star brighter than the camera's usable range still corrects its saturated
UCAC4 twin, so the reference queries reach past the bright end of that range as far as
any star goes: Sirius, the brightest, is V -1.46.
"""

UCAC4_HALF_MILLIMAG: float = 0.0005
"""Half the step of UCAC4's magnitudes, which it lists in whole millimagnitudes."""

# Over the same fields, a star's APASS V is brighter than its aperture magnitude by more
# than 0.2 mag for 5% of the APASS stars fainter than aperture magnitude 10 (by more than
# 1 mag for 0.7%), and the 2MASS conversion brightens a star by at most 0.055 mag (99.9% of
# stars).  For the APASS stars more than 0.5 mag brighter, the 2MASS color puts V a median
# 0.28 mag fainter than the aperture magnitude, so most of that tail is APASS error.  At
# each frame's own limit and color term, the 439 frames' queries leave out 28 of their
# 69,636 stars in range; with no color term, 0.08% to 1% for limits from 11 to 14.5 (#1257).
UCAC4_QUERY_MARGIN_MAG: float = 0.2
"""Magnitudes by which a UCAC4 query reaches past the ends of the range it serves.

UCAC4 cuts a query on its aperture magnitude, and a star's Johnson V can be brighter or
fainter than that.  A UCAC4 query is widened by this margin, plus the color-term margin of
:func:`catalog_query_margin`, at both ends of the range, and the stars are then kept by
their camera magnitude.  A star is read only when its aperture magnitude lies inside the
widened bounds, so a star whose camera magnitude is in range is missed when its aperture
magnitude lies past them.  That can happen only near the faint limit, to a star whose
camera magnitude is brighter than its aperture magnitude by more than the whole margin,
which in practice means one with an APASS V.
"""

# Of the star records the star-limit measurement made on the star-field frames (#1257),
# 99.9% of those with a measured color have B - V from -0.18 to 3.15 in the LORRI fields,
# which lie near the galactic center where reddening is strong, and below 2.0 and 2.8 in
# the Galileo and Voyager fields.
STAR_QUERY_MAX_B_MINUS_V: float = 3.5
"""The largest ``|B - V|`` a catalog query allows for in a camera's color term.

A catalog cuts a query on the magnitude it lists, and a star's camera magnitude differs
from its Johnson V by the color term times its ``B - V``.  A query is widened by the
color term's size times this at both ends, and the stars are then kept by their camera
magnitude.
"""


def catalog_query_margin(catalog_name: str, color_term: float) -> float:
    """Return how far a catalog query reaches past the ends of the camera magnitudes it serves.

    Parameters:
        catalog_name: One of ``'ucac4'``, ``'tycho2'``, ``'ybsc'``, ``'sim'``.
        color_term: The camera's color term.

    Returns:
        :data:`STAR_QUERY_MAX_B_MINUS_V` times the size of the color term, plus
        :data:`UCAC4_QUERY_MARGIN_MAG` for UCAC4, which lists an aperture magnitude rather
        than Johnson V.
    """
    margin = abs(color_term) * STAR_QUERY_MAX_B_MINUS_V
    if catalog_name == 'ucac4':
        margin += UCAC4_QUERY_MARGIN_MAG
    return margin


def ucac4_johnson_photometry(star: UCAC4Star) -> tuple[float, float | None]:
    """Return a UCAC4 star's Johnson V magnitude and its B - V color.

    UCAC4 lists each star's UCAC aperture magnitude (``star.vmag``), measured in one wide
    band, which is not Johnson V.  Johnson V comes from the first of these sources that the
    star's record carries:

    1. APASS V, where APASS measured it: an error that is nonzero and within
       :data:`UCAC4_APASS_MAX_SIGMA`.
    2. The aperture magnitude converted with the 2MASS J - K color, where 2MASS J and K are
       both of grade A-D: ``V = aperture + UCAC4_TWOMASS_V_ZERO_POINT +
       UCAC4_TWOMASS_V_PER_J_MINUS_K * (J - K)``.
    3. The aperture magnitude plus :data:`UCAC4_UNCORRECTED_V_OFFSET`.

    The color is APASS B - V where APASS measured both V and B, else the 2MASS J - K color
    converted to B - V where J and K are both of grade A-D, else unknown.

    Parameters:
        star: A UCAC4 record that has an aperture magnitude.

    Returns:
        ``(v, b_minus_v)``: the Johnson V magnitude, and the B - V color or ``None`` when
        the record does not carry a color.

    Raises:
        ValueError: If the record has no aperture magnitude.
    """
    if star.vmag is None:
        raise ValueError(f'UCAC4 star {star.unique_number} has no aperture magnitude')
    apass_v = _measured_apass_mag(star.apass_mag_v, star.apass_mag_v_sigma)
    apass_b = _measured_apass_mag(star.apass_mag_b, star.apass_mag_b_sigma)
    j_minus_k = _twomass_j_minus_k(star)
    if apass_v is not None:
        v = apass_v
    elif j_minus_k is not None:
        v = star.vmag + UCAC4_TWOMASS_V_ZERO_POINT + UCAC4_TWOMASS_V_PER_J_MINUS_K * j_minus_k
    else:
        v = star.vmag + UCAC4_UNCORRECTED_V_OFFSET
    if apass_v is not None and apass_b is not None:
        return v, apass_b - apass_v
    if j_minus_k is not None:
        return v, (
            UCAC4_TWOMASS_B_MINUS_V_ZERO_POINT + UCAC4_TWOMASS_B_MINUS_V_PER_J_MINUS_K * j_minus_k
        )
    return v, None


def _measured_apass_mag(mag: float | None, sigma: float | None) -> float | None:
    """Return an APASS magnitude when APASS measured it, else ``None``.

    Parameters:
        mag: The magnitude UCAC4 lists in an APASS column.
        sigma: Its error.  Zero marks a substituted Tycho-2 magnitude.

    Returns:
        ``mag`` when its error is nonzero and within :data:`UCAC4_APASS_MAX_SIGMA`.
    """
    if mag is None or sigma is None or sigma == 0.0 or abs(sigma) > UCAC4_APASS_MAX_SIGMA:
        return None
    return mag


def _twomass_j_minus_k(star: UCAC4Star) -> float | None:
    """Return a UCAC4 star's 2MASS J - K color when both magnitudes are of grade A-D.

    Parameters:
        star: The UCAC4 record.

    Returns:
        J - K, or ``None`` when J or K is missing or of a grade below D.
    """
    if (
        star.twomass_mag_j is None
        or star.twomass_mag_k is None
        or star.twomass_ph_qual_j is None
        or star.twomass_ph_qual_k is None
        or star.twomass_ph_qual_j < UCAC4Star.UCAC4_2MASS_PH_QUAL_A
        or star.twomass_ph_qual_k < UCAC4Star.UCAC4_2MASS_PH_QUAL_A
    ):
        return None
    return star.twomass_mag_j - star.twomass_mag_k


def set_ucac4_johnson_photometry(star: MutableStar, record: UCAC4Star) -> None:
    """Replace a UCAC4 star's aperture magnitude with its Johnson V and color.

    ``catalog_vmag`` keeps the aperture magnitude, ``vmag`` and ``johnson_mag_v`` take
    the Johnson V of :func:`ucac4_johnson_photometry`, and ``johnson_mag_b`` follows the
    color.  The spectral class and temperature are derived from that same color, so every
    color the star model reads has one source.  A star with no color is left with no
    Johnson B, spectral class, or temperature, which the catalog reduction then fills in
    from the default star class.

    Parameters:
        star: The record as the catalog reduction handles it, mutated in place.
        record: The same record as UCAC4 read it.
    """
    v, b_minus_v = ucac4_johnson_photometry(record)
    star.catalog_vmag = record.vmag
    star.vmag = v
    star.johnson_mag_v = v
    if b_minus_v is None:
        star.johnson_mag_b = None
        star.spectral_class = None
        star.temperature = None
        return
    star.johnson_mag_b = v + b_minus_v
    star.spectral_class = Star.sclass_from_bv(star.johnson_mag_b, v)
    star.temperature = Star.temperature_from_sclass(star.spectral_class)


@functools.lru_cache(maxsize=1)
def get_ucac4_catalog() -> UCAC4StarCatalog:
    """Return the UCAC4 catalog, lazily constructing on first call."""
    return UCAC4StarCatalog()


@functools.lru_cache(maxsize=1)
def get_tycho2_catalog() -> SpiceStarCatalog:
    """Return the Tycho-2 catalog, lazily constructing on first call."""
    return SpiceStarCatalog('tycho2')


@functools.lru_cache(maxsize=1)
def get_ybsc_catalog() -> YBSCStarCatalog:
    """Return the YBSC catalog, lazily constructing on first call."""
    return YBSCStarCatalog()


def aberrate_star(obs: ObsSnapshotInst, star: MutableStar) -> None:
    """Apply stellar aberration to a star in place.

    Builds an ``oops.Event`` at ``obs.midtime`` in the spacecraft frame,
    points its inverse-arrival vector at the catalog RA/DEC, and reads
    back the aberration-corrected RA/DEC from
    ``neg_arr_ap_j2000``.  ``star.ra`` and ``star.dec`` are overwritten.

    Parameters:
        obs: Observation snapshot supplying ``midtime``, ``path``, and
            ``frame``.
        star: Star record to mutate.  Both ``ra`` and ``dec`` are
            required; the catalog reduction drops records without them
            before it gets here.

    Raises:
        ValueError: If the record carries no RA or no DEC.
    """
    if star.ra is None or star.dec is None:
        raise ValueError(
            f'aberrate_star requires a star with RA and DEC, got ra={star.ra!r}, dec={star.dec!r}'
        )
    event = Event(
        obs.midtime,
        (polymath.Vector3.ZERO, polymath.Vector3.ZERO),
        obs.path,
        obs.frame,
    )
    event.neg_arr_j2000 = polymath.Vector3.from_ra_dec_length(
        star.ra, star.dec, 1.0, recursive=False
    )
    # The event's arrival direction was set just above, so its apparent form exists.
    aberrated = cast(polymath.Vector3, event.neg_arr_ap_j2000)
    abb_ra, abb_dec, _ = aberrated.to_ra_dec_length(recursive=False)
    star.ra = float(abb_ra.vals)
    star.dec = float(abb_dec.vals)


def select_radec_list(
    stars: list[MutableStar],
    *,
    use_proper_motion: bool,
    midtime: float,
) -> list[tuple[float, float]]:
    """Return the per-star RA/DEC list, with optional proper-motion update.

    Parameters:
        stars: List of star records.
        use_proper_motion: When True, evaluate
            ``star.ra_dec_with_pm(midtime)`` for each entry; otherwise
            return the catalog ``(star.ra, star.dec)`` pair.
        midtime: Observation midtime in TDB seconds; ignored when
            ``use_proper_motion`` is False.

    Returns:
        Parallel ``[(ra, dec), ...]`` list in radians.
    """
    if use_proper_motion:
        return [cast(tuple[float, float], s.ra_dec_with_pm(midtime)) for s in stars]
    return [(cast(float, s.ra), cast(float, s.dec)) for s in stars]
