"""Star catalog query: one catalog's stars in the extfov, projected and culled."""

from __future__ import annotations

import copy
import math
from typing import TYPE_CHECKING, cast

import numpy as np
import polymath
from starcat import (
    SCLASS_TO_SURFACE_TEMP,
    Star,
    UCAC4Star,
)

from spindoctor.nav_model.stars.catalog.catalog_helpers import (
    aberrate_star,
    catalog_query_margin,
    set_ucac4_johnson_photometry,
)
from spindoctor.nav_model.stars.predicted_snr import SCLASS_TO_B_MINUS_V, star_camera_mag
from spindoctor.nav_model.stars.saturation import (
    REFERENCE_CATALOGS,
    UCAC4_SATURATION_VMAG_LIMIT,
)
from spindoctor.support.flux import clean_sclass

if TYPE_CHECKING:  # pragma: no cover - typing-only import
    from collections.abc import Iterable

    from spindoctor.config import Config
    from spindoctor.obs import ObsSnapshotInst
    from spindoctor.obs.obs_snapshot_inst import StarCatalogName
    from spindoctor.support.types import MutableStar


def _find_stars_in_one_catalog(
    *,
    obs: ObsSnapshotInst,
    config: Config,
    catalog_name: StarCatalogName,
    ra_min: float,
    ra_max: float,
    dec_min: float,
    dec_max: float,
    mag_min: float,
    mag_max: float,
    catalog_mag_min: float,
    catalog_mag_max: float,
    radec_movement: tuple[float, float] | None,
    position_only: bool = False,
) -> list[MutableStar]:
    """Pull stars from a single catalog inside the (ra, dec, mag) box.

    Wraps the catalog-specific call signatures and patches up the per-star
    fields (``catalog_name``, ``pretty_name``, ``temperature``,
    ``johnson_mag_*``, ``conflicts`` flag, etc.) to match the reduced
    record shape used everywhere downstream.

    Parameters:
        obs: Observation snapshot (provides ``star_psf_size`` and
            extfov bounds).
        config: Project ``Config`` (provides
            ``sky.stars.default_star_class`` and stellar-aberration toggle).
        catalog_name: One of ``'ucac4'``, ``'tycho2'``, ``'ybsc'``, ``'sim'``.
        ra_min, ra_max, dec_min, dec_max: Search box in radians.
        mag_min, mag_max: Camera magnitude bounds, inclusive (see
            :func:`~spindoctor.nav_model.stars.predicted_snr.star_camera_mag`).  A UCAC4
            star's camera magnitude starts from the Johnson V of
            :func:`~spindoctor.nav_model.stars.catalog.catalog_helpers.ucac4_johnson_photometry`,
            not from its aperture magnitude.  A star of any catalog whose listed
            magnitude is brighter than
            :data:`~spindoctor.nav_model.stars.saturation.UCAC4_SATURATION_VMAG_LIMIT` is
            kept whatever its camera magnitude, for the bright-end correction: a UCAC4
            star may need it, and a YBSC or Tycho-2 star may be the reference for one.
        catalog_mag_min, catalog_mag_max: Bounds, inclusive, on the magnitude the
            catalog lists, which the catalog query cuts on: Johnson V for Tycho-2 and
            YBSC, the aperture magnitude for UCAC4.
        radec_movement: Optional ``(dra, ddec)`` vector representing half
            the per-exposure pointing motion in radians; passed through
            to the FOV projection so smear-affected stars near the edge
            are correctly culled.
        position_only: True when the caller needs only where each star lies, so that no
            star is dropped for a PSF window that spills off the extfov.

    Returns:
        List of mutable star records with all derived fields set.
    """
    raw: list[MutableStar]
    # Every catalog is reached through the observation, which answers for a real frame with
    # the catalogs' own readers and for a simulated frame with its scene's.
    catalog = obs.star_catalog(catalog_name)
    if catalog_name == 'ucac4':
        raw = []
        for record in catalog.find_stars(
            allow_double=True,
            allow_galaxy=False,
            ra_min=ra_min,
            ra_max=ra_max,
            dec_min=dec_min,
            dec_max=dec_max,
            vmag_min=catalog_mag_min,
            vmag_max=catalog_mag_max,
        ):
            if record.vmag is None:
                continue
            star = cast('MutableStar', copy.deepcopy(record))
            set_ucac4_johnson_photometry(star, cast(UCAC4Star, star))
            raw.append(star)
    elif catalog_name == 'tycho2':
        raw = [
            cast('MutableStar', copy.deepcopy(record))
            for record in catalog.find_stars(
                allow_double=True,
                ra_min=ra_min,
                ra_max=ra_max,
                dec_min=dec_min,
                dec_max=dec_max,
                vmag_min=catalog_mag_min,
                vmag_max=catalog_mag_max,
            )
        ]
        for star in raw:
            star.catalog_vmag = star.vmag
            star.johnson_mag_v = None
            star.johnson_mag_b = None
    elif catalog_name in ('ybsc', 'sim'):
        # The simulated frame's catalog takes this arm because its records have YBSC's
        # fields (Johnson V as ``vmag``, ``b_v``, and a spectral class) and the same need
        # to be copied before any field is written, as the YBSC reader yields its own
        # stored records.  A change to this arm must keep the sim records working.
        raw = [
            cast('MutableStar', copy.deepcopy(record))
            for record in catalog.find_stars(
                allow_double=True,
                ra_min=ra_min,
                ra_max=ra_max,
                dec_min=dec_min,
                dec_max=dec_max,
                vmag_min=catalog_mag_min,
                vmag_max=catalog_mag_max,
            )
        ]
        for star in raw:
            star.catalog_vmag = star.vmag
            if star.vmag is None:
                continue
            star.johnson_mag_v = star.vmag
            if star.b_v is None:
                star.johnson_mag_b = star.johnson_mag_v
            else:
                star.johnson_mag_b = star.vmag + star.b_v
    else:
        raise ValueError(f'Invalid star catalog: {catalog_name!r}')

    # Every record above is a copy, so the heavy mutation below never reaches the
    # catalog's own records and a second navigation gets fresh ones.
    typed_raw: list[MutableStar] = raw
    stars_config = config.sky.stars
    default_star_class = stars_config.default_star_class
    color_term = obs.star_color_term()

    fixed: list[MutableStar] = []
    reference_only: list[bool] = []
    for star in typed_raw:
        if star.ra is None or star.dec is None or star.vmag is None:
            continue
        star.temperature_faked = False
        star.johnson_mag_faked = False
        if star.temperature is None:
            star.temperature_faked = True
            star.temperature = SCLASS_TO_SURFACE_TEMP[default_star_class]
            star.spectral_class = default_star_class
        if star.johnson_mag_v is None or star.johnson_mag_b is None:
            star.johnson_mag_v = star.vmag
            star.johnson_mag_b = star.vmag + SCLASS_TO_B_MINUS_V[clean_sclass(star.spectral_class)]
            star.johnson_mag_faked = True
        # The star is kept by its magnitude in the camera's band, which needs its color.
        # A UCAC4 star brighter than the saturation limit has a magnitude that may read
        # too faint until the bright-end correction replaces it, and a YBSC or Tycho-2 star
        # brighter than that limit may be the reference that does so.  Each is kept whatever
        # its camera magnitude, and ``reduce_catalogs`` judges it after the correction.
        camera_mag = star_camera_mag(star, color_term)
        saturation_candidate = cast(float, star.catalog_vmag) < UCAC4_SATURATION_VMAG_LIMIT
        in_range = mag_min <= camera_mag <= mag_max
        if not (in_range or saturation_candidate):
            continue
        star.catalog_name = catalog_name
        star.pretty_name = str(star.unique_number)
        # A YBSC star has a name that may be None; a UCAC4 star has no name
        # attribute.  Both hold it as a plain field, never as a property, so a
        # getattr with a default answers both and has no fault to hide.
        name = getattr(star, 'name', None)
        if name is None:
            star.name = ''
        elif name.strip():
            star.pretty_name = ' '.join(name.split())
        star.conflicts = ''
        star.photometry_corrected = False
        star.photometry_saturated = False
        # The catalog's records are starcat stars, whatever protocol they are handled by.
        star.psf_size = obs.star_psf_size(cast(Star, star))
        if stars_config.stellar_aberration:
            aberrate_star(obs, star)
        # Standard flux-to-DN scaling of the camera magnitude.  The 4.0 anchor is
        # conventional; the downstream SNR formula consumes ``star.dn`` as a relative
        # DN value.
        star.dn = float(2.512 ** -(camera_mag - 4.0))
        fixed.append(star)
        # A YBSC or Tycho-2 star outside the camera's range is never drawn, so it is a
        # reference only, and a reference needs only its position.
        reference_only.append(
            position_only or (catalog_name in REFERENCE_CATALOGS and not in_range)
        )

    return _project_stars_to_fov(
        obs=obs,
        config=config,
        stars=fixed,
        reference_only=reference_only,
        radec_movement=radec_movement,
    )


def psf_window_fits_extfov(
    obs: ObsSnapshotInst,
    psf_size: tuple[int, int],
    positions: Iterable[tuple[float, float]],
) -> bool:
    """Tell whether a star's PSF window fits the extended frame at every position.

    The image side draws a star's window centered on the pixel that contains the star,
    which for a pixel corner coordinate is its floor, so the window fits when that pixel
    less the half-size is no earlier than the first pixel of the extended frame and that
    pixel plus the half-size is no later than the last.  The extended frame's bounds are
    whole-numbered pixels, so no half-pixel conversion enters.

    Parameters:
        obs: Observation snapshot, which supplies the extended frame's bounds.
        psf_size: The star's PSF window size ``(v, u)`` in pixels.
        positions: The ``(u, v)`` pixel corner coordinates to test, such as the star's
            positions at the start, middle, and end of the exposure.

    Returns:
        True when the window fits at every position.
    """
    half_v = psf_size[0] // 2
    half_u = psf_size[1] // 2
    for u, v in positions:
        pixel_u = math.floor(u)
        pixel_v = math.floor(v)
        if (
            pixel_u - half_u < obs.extfov_u_min
            or pixel_u + half_u > obs.extfov_u_max
            or pixel_v - half_v < obs.extfov_v_min
            or pixel_v + half_v > obs.extfov_v_max
        ):
            return False
    return True


def _project_stars_to_fov(
    *,
    obs: ObsSnapshotInst,
    config: Config,
    stars: list[MutableStar],
    reference_only: list[bool],
    radec_movement: tuple[float, float] | None,
) -> list[MutableStar]:
    """Project stars into pixel corner coordinates and drop edge-clipped entries.

    Mutates each surviving star to populate ``u``, ``v``, ``move_u``,
    ``move_v``, ``ra_pm``, ``dec_pm``.  ``u`` and ``v`` are whatever
    ``ObsSnapshotInst.uv_from_ra_and_dec`` returns, which is a pixel corner coordinate -- the
    convention :class:`~spindoctor.support.types.MutableStar` declares, half
    a pixel above the index of the pixel the star lands on.  Stars whose PSF
    support would spill off the extfov are excluded; so are stars whose
    smear motion would push them off the extfov mid-exposure.  The test is
    :func:`psf_window_fits_extfov`, applied to the start, middle, and end positions.  A
    star that serves only as a photometric reference is never drawn, so neither cut
    applies to it.

    Parameters:
        obs: Observation snapshot (provides FOV math + extfov bounds).
        config: Project ``Config`` (drives ``proper_motion`` toggle).
        stars: Stars after catalog-specific reduction.
        reference_only: One flag per star, true for a star that is a photometric
            reference only and so is exempt from the edge cut.
        radec_movement: Optional half-exposure ``(dra, ddec)`` shift to
            evaluate edge-margin against.

    Returns:
        Filtered list with image-space fields populated.
    """
    if not stars:
        return []
    stars_config = config.sky.stars

    ra_dec_pm_list = [cast(tuple[float, float], s.ra_dec_with_pm(obs.midtime)) for s in stars]
    if stars_config.proper_motion:
        ra_dec_list = ra_dec_pm_list
    else:
        ra_dec_list = [(cast(float, s.ra), cast(float, s.dec)) for s in stars]

    ra_arr = polymath.Scalar([entry[0] for entry in ra_dec_list])
    dec_arr = polymath.Scalar([entry[1] for entry in ra_dec_list])

    uv_mid = obs.uv_from_ra_and_dec(ra_arr, dec_arr, apparent=True)
    u_list, v_list = uv_mid.to_scalars()
    u_arr = np.asarray(u_list.vals, dtype=np.float64)
    v_arr = np.asarray(v_list.vals, dtype=np.float64)

    if radec_movement is not None:
        uv_start = obs.uv_from_ra_and_dec(
            ra_arr - radec_movement[0],
            dec_arr - radec_movement[1],
            apparent=True,
        )
        uv_end = obs.uv_from_ra_and_dec(
            ra_arr + radec_movement[0],
            dec_arr + radec_movement[1],
            apparent=True,
        )
    else:
        uv_start = obs.uv_from_ra_and_dec(ra_arr, dec_arr, tfrac=0.0, apparent=True)
        uv_end = obs.uv_from_ra_and_dec(ra_arr, dec_arr, tfrac=1.0, apparent=True)

    u_start_arr = np.asarray(uv_start.to_scalars()[0].vals, dtype=np.float64)
    v_start_arr = np.asarray(uv_start.to_scalars()[1].vals, dtype=np.float64)
    u_end_arr = np.asarray(uv_end.to_scalars()[0].vals, dtype=np.float64)
    v_end_arr = np.asarray(uv_end.to_scalars()[1].vals, dtype=np.float64)

    out: list[MutableStar] = []
    iter_args = zip(
        stars,
        ra_dec_pm_list,
        u_arr,
        v_arr,
        u_start_arr,
        v_start_arr,
        u_end_arr,
        v_end_arr,
        reference_only,
        strict=True,
    )
    for star, (ra_pm, dec_pm), u, v, u_s, v_s, u_e, v_e, is_reference in iter_args:
        if not is_reference and not psf_window_fits_extfov(
            obs, star.psf_size, ((u, v), (u_s, v_s), (u_e, v_e))
        ):
            continue
        # Straight from ``uv_from_ra_and_dec``: the record's declared
        # values are pixel-corner coordinates, so nothing is converted here.
        star.u = float(u)
        star.v = float(v)
        star.move_u = float(u_e - u_s)
        star.move_v = float(v_e - v_s)
        star.ra_pm = float(ra_pm)
        star.dec_pm = float(dec_pm)
        out.append(star)
    return out


def stars_in_extfov(
    obs: ObsSnapshotInst,
    config: Config,
    *,
    catalog_name: StarCatalogName,
    mag_min: float,
    mag_max: float,
    catalog_window: tuple[float, float] | None = None,
    radec_movement: tuple[float, float] | None = None,
    position_only: bool = False,
) -> list[MutableStar]:
    """Return all stars from one catalog that lie inside the extfov.

    Thin wrapper around ``_find_stars_in_one_catalog`` that pulls the
    extfov RA/DEC limits from ``obs`` so callers do not need to compute
    them.

    Parameters:
        obs: Observation snapshot.
        config: Project config.
        catalog_name: One of ``'ucac4'``, ``'tycho2'``, ``'ybsc'``, ``'sim'``.
        mag_min, mag_max: Camera magnitude window, inclusive (see
            :func:`~spindoctor.nav_model.stars.predicted_snr.star_camera_mag`; for
            UCAC4 it starts from the Johnson V of
            :func:`~spindoctor.nav_model.stars.catalog.catalog_helpers.ucac4_johnson_photometry`).
        catalog_window: The ``(min, max)`` magnitudes, inclusive, that the catalog lists
            to query (the aperture magnitude for UCAC4, Johnson V for Tycho-2 and
            YBSC); the stars it returns are then kept by their camera magnitude, but for
            the bright UCAC4 stars the bright-end correction may change (see
            :func:`_find_stars_in_one_catalog`).  By
            default it is the camera magnitude window widened at both ends by
            :func:`catalog_query_margin`.
        radec_movement: Optional half-exposure ``(dra, ddec)`` shift.
        position_only: True for a caller that needs only where each star lies, such as a
            mask of the stars.  A star is then kept whatever its PSF window does at the
            frame's edge.

    Returns:
        Stars inside the extfov.  Each star fits its PSF window inside the extfov, except
        a YBSC or Tycho-2 star outside the camera magnitude range: it is never drawn, so
        it is returned whatever its window does at the frame's edge.
    """
    ra_min, ra_max, dec_min, dec_max = obs.ra_dec_limits_ext()
    if catalog_window is None:
        margin = catalog_query_margin(catalog_name, obs.star_color_term())
        catalog_window = (mag_min - margin, mag_max + margin)
    catalog_mag_min, catalog_mag_max = catalog_window
    return _find_stars_in_one_catalog(
        obs=obs,
        config=config,
        catalog_name=catalog_name,
        ra_min=ra_min,
        ra_max=ra_max,
        dec_min=dec_min,
        dec_max=dec_max,
        mag_min=mag_min,
        mag_max=mag_max,
        catalog_mag_min=catalog_mag_min,
        catalog_mag_max=catalog_mag_max,
        radec_movement=radec_movement,
        position_only=position_only,
    )
