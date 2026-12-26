"""The catalog stars a simulated twin of a real star frame holds.

A twin of a real frame draws the catalog stars in the frame's field of view.  This module
chooses which stars: the same selection serves the realism match's star twins and the
scene files written by ``sd_create_sim_twin``, so the two cannot disagree about what a
twin holds.  Each caller places the stars in its own twins.

The list comes from the navigator's own catalog reduction on the real observation, so
the twin is reproducible from the real frame: the catalogs and the SPICE kernels are
deterministic.  The reduction runs deeper than the navigator's: it goes down to the
twin's own faint cutoff, and it keeps every star in the frame down to that cutoff, where
the navigator keeps only the brightest ``stars.max_stars``.  Each star keeps its catalog
magnitude and spectral class.  The renderer dims every star by the twin's filter, as the
real filter does, so the filter decides how many of the stars can be seen, in the twin as
in the real frame.

A star that lies behind a body or an opaque ring in the real frame is left out, because
the real frame can't show it and a twin draws no ring to hide it.  The test is
the navigator's (``mark_body_and_ring_conflicts``), with the same bodies, the same window
of ``stars.body_conflict_margin`` pixels around the star, the same opaque annuli, and the
same opaque fraction.  The navigator skips a star that carries a conflict, such
as ``'STAR'`` for a star that overlaps another, because any conflict keeps the star out
of navigation.  In a dense field most stars carry ``'STAR'``, so the twin tests every
star itself.  The navigator builds one small backplane per star.  The twin puts the
windows of up to ``_STARS_PER_BACKPLANE`` stars into one backplane, which takes about
half a minute on the cohort's densest field, where one backplane per star would take
about ten minutes.

The catalogs stop short of the twin's cutoff: they are complete to
:data:`TWIN_CATALOG_FAINT_LIMIT_VMAG`, and the cutoff is fainter.  The real frame holds the
stars between the two as well, and they raise its noise floor and widen its signal spread.  So a
selection also holds the ``sky_counts`` block (see
:class:`~spindoctor.sim.scene.truth_sky.SkyCounts`) that draws only those stars, at the
frame's galactic latitude.  The two sources do not overlap: when a selection holds a
``sky_counts`` block, its catalog stars are the ones no fainter than
:data:`TWIN_CATALOG_FAINT_LIMIT_VMAG`, and the block draws every star fainter than that,
down to the cutoff.  A selection without the block keeps catalog stars down to the cutoff.
"""

from __future__ import annotations

import dataclasses
import sys
from collections.abc import Sequence
from typing import Any, Protocol, cast

import numpy as np
from astropy import units
from astropy.coordinates import SkyCoord
from oops import Meshgrid
from oops.backplane import Backplane

from spindoctor.config import DEFAULT_CONFIG, Config
from spindoctor.config.sections import SkyGroup
from spindoctor.nav_model.stars.catalog import reduce_catalogs
from spindoctor.nav_model.stars.conflicts import _conflict_body_list, _ring_opaque_fraction
from spindoctor.obs import ObsSnapshotInst
from spindoctor.sim.instruments.resolvers import binning_for_frame_size
from spindoctor.sim.render.radiance.compose import sky_star_faint_cutoff_mag
from spindoctor.sim.render.settings import resolve_render_settings
from spindoctor.sim.scene.validate import parse_scene

__all__ = [
    'TWIN_CATALOG_FAINT_LIMIT_VMAG',
    'CatalogStar',
    'TwinStarSelection',
    'select_twin_stars',
    'stars_behind_a_body_or_ring',
    'twin_faint_cutoff_vmag',
    'twin_sky_counts',
    'twin_star_name',
]

# The magnitude to which the catalogs list every star, in Johnson V.  UCAC4, the faintest
# catalog read by the navigator, is complete to aperture magnitude 16, which is the faint end
# of the range where the background-sky count law is fitted to its star counts
# (``FIT_MAX_V`` of ``util/sim_realism/sim_realism_sky_counts.py``).  The catalog stars of a
# twin reach fainter than this in places, to V 16.98 on the two LORRI star frames, but
# thinly, so the count law supplies the stars fainter than this one.
TWIN_CATALOG_FAINT_LIMIT_VMAG = 16.0

# The number of stars whose body and ring windows share one backplane.  A star's window
# holds about 121 samples, so a backplane holds at most about 250,000, which bounds the
# memory a dense field's check takes.
_STARS_PER_BACKPLANE = 2000


class CatalogStar(Protocol):
    """The fields of a navigator star record that are read by a twin's star list.

    ``v`` and ``u`` are the predicted position in pixel corner coordinates in the
    nominal frame, ``vmag`` is the catalog magnitude, and ``spectral_class`` is the
    catalog's class for the star, or None when the catalog does not give one.
    """

    unique_number: int | None
    catalog_name: str
    v: float
    u: float
    vmag: float | None
    spectral_class: str | None


@dataclasses.dataclass(frozen=True)
class TwinStarSelection:
    """The catalog stars a twin holds, and the faintest magnitude it holds.

    Parameters:
        stars: The stars, each listed once, none fainter than the cutoff, none hidden
            behind a body or an opaque ring, and, when ``sky_counts`` is set, none fainter
            than :data:`TWIN_CATALOG_FAINT_LIMIT_VMAG`, because the count law draws those.
            They are at the real frame's pointing, with the catalog's predicted positions.
        faint_cutoff_vmag: The faintest magnitude kept.
        sky_counts: The scene's ``sky_counts`` block for the stars fainter than the
            catalog's limit and brighter than the cutoff, or None when the cutoff does not
            reach past the limit.
    """

    stars: list[CatalogStar]
    faint_cutoff_vmag: float
    sky_counts: dict[str, Any] | None = None


def twin_star_name(star: CatalogStar) -> str:
    """The scene name of a catalog star, from its catalog and catalog number.

    Parameters:
        star: A catalog star.

    Returns:
        The catalog name in upper case, a hyphen, and the catalog number.
    """
    return f'{star.catalog_name.upper()}-{star.unique_number}'


def twin_faint_cutoff_vmag(instrument: str, exposure_sec: float, size_vu: tuple[int, int]) -> float:
    """The faintest catalog magnitude a star twin holds.

    The cutoff is the renderer's cutoff for its background sky stars
    (:func:`~spindoctor.sim.render.radiance.compose.sky_star_faint_cutoff_mag`), for the
    twin's camera, exposure, readout binning, and instrument signal chain, through the
    clear filter.  A star at the cutoff deposits a total flux equal to the camera's
    nominal read noise, taken as at least 1, over the core of the twin's PSF, which
    covers at least one pixel.  That is a signal-to-noise ratio of 1 even with every
    electron in the core and a dark sky, while a star technique needs several times
    that to find a star.  So the cutoff includes every star that the simulated camera could
    show through the clear filter.  A filter only dims stars, so a filter cannot show a
    star that the clear filter can't, and the cutoff doesn't depend on the frame's filter.

    Parameters:
        instrument: The sim instrument the frame is matched against.
        exposure_sec: The real frame's exposure in seconds.
        size_vu: The real frame's ``(v, u)`` size, which sets its readout binning.

    Returns:
        The cutoff magnitude.
    """
    # The scene keys that set the cutoff, as the twin's scene states them, without a
    # filter.  The resolver also reads the frame size and the seed; the cutoff does
    # not depend on the seed, so any fixed one serves.
    clear_scene = parse_scene(
        {
            'instrument': instrument,
            'size_v': int(size_vu[0]),
            'size_u': int(size_vu[1]),
            'random_seed': 0,
            'exposure_sec': float(exposure_sec),
            'artifacts': {'instrument_defaults': True},
            'detector': {'binning': binning_for_frame_size(instrument, size_vu)},
        }
    )
    return sky_star_faint_cutoff_mag(
        clear_scene, psf_sigma=resolve_render_settings(clear_scene).psf_sigma
    )


def twin_sky_counts(obs: ObsSnapshotInst, faint_cutoff_vmag: float) -> dict[str, Any] | None:
    """The ``sky_counts`` block for the stars missing from a twin's catalog stars.

    The block sets the count law of the frame's galactic latitude and a bright limit of
    :data:`TWIN_CATALOG_FAINT_LIMIT_VMAG`, so the renderer draws only stars fainter than the
    catalog's limit, down to its own faint cutoff, and none of the stars listed by the twin:
    the boundary is the limit itself, which :func:`select_twin_stars` keeps on the catalog
    side, so no star is drawn by both the catalog and the law.

    Parameters:
        obs: The real observation, whose pointing gives the galactic latitude.
        faint_cutoff_vmag: The twin's faint cutoff in magnitudes.

    Returns:
        The block, or None when the cutoff is not fainter than the catalog's limit.
    """
    if faint_cutoff_vmag <= TWIN_CATALOG_FAINT_LIMIT_VMAG:
        return None
    ra, dec = obs.center_ra_dec(apparent=False)
    center = SkyCoord(ra=ra * units.rad, dec=dec * units.rad, frame='icrs')
    return {
        'galactic_latitude_deg': round(abs(float(center.galactic.b.deg)), 2),
        'bright_limit_vmag': TWIN_CATALOG_FAINT_LIMIT_VMAG,
    }


def stars_behind_a_body_or_ring(
    obs: ObsSnapshotInst, config: Config, stars: Sequence[CatalogStar]
) -> list[bool]:
    """Which stars lie behind a body or an opaque ring in the real frame.

    The rule is the navigator's body and ring check, applied to every star whatever
    conflict it carries.  A star's window is the grid of samples one pixel
    apart from ``stars.body_conflict_margin`` pixels before the star to the same
    distance past it, along each axis, as the navigator builds it.  The star is hidden
    when any window sample intercepts the closest planet or one of its satellites.
    When ``stars.ring_occlusion_enabled`` is true and the closest planet has opaque
    annuli, the star is also hidden when the window has a sample on the ring plane and
    at least ``stars.ring_occlusion_min_opaque_fraction`` of those samples fall inside
    an opaque annulus.

    Parameters:
        obs: The real observation.
        config: The project config that sets the bodies, the window, and the ring rule.
        stars: The catalog stars at the real frame's pointing.

    Returns:
        One flag per star, in the order of ``stars``: True when the star is hidden.
    """
    stars_config = config.sky.stars
    margin = stars_config.body_conflict_margin
    body_list = _conflict_body_list(obs, config)
    planet = obs.closest_planet
    annuli: Sequence[tuple[float, float]] = ()
    if stars_config.ring_occlusion_enabled and planet is not None:
        annuli = stars_config.ring_occlusion_radii_km.get(planet.upper(), ())
    min_opaque_fraction = stars_config.ring_occlusion_min_opaque_fraction
    hidden: list[bool] = []
    for start in range(0, len(stars), _STARS_PER_BACKPLANE):
        hidden += _stars_hidden_in_one_backplane(
            obs,
            stars[start : start + _STARS_PER_BACKPLANE],
            margin=margin,
            body_list=body_list,
            annuli=annuli,
            min_opaque_fraction=min_opaque_fraction,
        )
    return hidden


def _stars_hidden_in_one_backplane(
    obs: ObsSnapshotInst,
    stars: Sequence[CatalogStar],
    *,
    margin: float,
    body_list: list[str],
    annuli: Sequence[tuple[float, float]],
    min_opaque_fraction: float,
) -> list[bool]:
    """Apply the body and ring rule to a batch of stars through one backplane.

    Every star's window samples go into one meshgrid, end to end, and each star reads
    its own run of samples back out of the backplane.

    Parameters:
        obs: The real observation.
        stars: The stars of this batch.
        margin: The window's half-width in pixels.
        body_list: The bodies that a window sample must not intercept.
        annuli: The closest planet's opaque ``(inner_km, outer_km)`` annuli; empty when
            rings don't hide stars.
        min_opaque_fraction: The fraction of a window's ring-plane samples that must be
            opaque for the ring to hide the star.

    Returns:
        One flag per star, in the order of ``stars``: True when the star is hidden.
    """
    if not stars:
        return []
    # Meshgrid.for_fov builds the window exactly as the navigator's check does, so the
    # twin samples the same points.
    windows = [
        np.asarray(
            Meshgrid.for_fov(
                obs.fov,
                origin=(star.u - margin, star.v - margin),
                limit=(star.u + margin, star.v + margin),
            ).uv.vals,
            dtype=np.float64,
        ).reshape(-1, 2)
        for star in stars
    ]
    bounds = np.cumsum([0] + [len(window) for window in windows])
    n_samples = int(bounds[-1])
    backplane = Backplane(obs, Meshgrid(obs.fov, np.concatenate(windows)))
    hidden = np.zeros(len(stars), dtype=bool)
    for body_name in body_list:
        intercepted = np.broadcast_to(
            np.asarray(backplane.where_intercepted(body_name).vals, dtype=bool), (n_samples,)
        )
        hidden |= np.logical_or.reduceat(intercepted, bounds[:-1])
    if annuli and obs.closest_planet is not None:
        radii = backplane.ring_radius(f'{obs.closest_planet.lower()}:ring')
        radii_km = np.broadcast_to(np.asarray(radii.vals, dtype=np.float64), (n_samples,))
        on_ring = ~np.broadcast_to(np.asarray(radii.mask, dtype=bool), (n_samples,))
        for index in np.flatnonzero(~hidden):
            window = slice(int(bounds[index]), int(bounds[index + 1]))
            if not on_ring[window].any():
                continue
            fraction = _ring_opaque_fraction(radii_km[window], on_ring[window], annuli)
            if fraction >= min_opaque_fraction:
                hidden[index] = True
    return [bool(flag) for flag in hidden]


# A bright bound that no star reaches: the Sun is magnitude -26.7.  It is finite because the
# catalog reduction adds a margin to it and hands it to the catalog query.
_NO_BRIGHT_BOUND_VMAG = -30.0


class _DeepCatalogObs:
    """A real observation whose usable star magnitude range is set for a twin.

    The navigator's catalog reduction stops at the observation's own faint limit.  That
    limit is the faintest star worth navigating on, and the clear filter can show stars
    fainter than it, so the twin's list asks for its own cutoff.  The reduction also
    drops stars brighter than the observation's bright bound, which the navigator sets
    to leave out stars that it cannot use.  A twin draws every star in the sky, so the
    twin's list has no bright bound.  Every other attribute is the real observation's.
    """

    def __init__(self, obs: ObsSnapshotInst, faint_vmag: float) -> None:
        self._obs = obs
        self._faint_vmag = faint_vmag

    def star_max_usable_vmag(self) -> float:
        """The caller's faint cutoff."""
        return self._faint_vmag

    def star_min_usable_vmag(self) -> float:
        """No bright bound: the twin keeps the brightest stars."""
        return _NO_BRIGHT_BOUND_VMAG

    def __getattr__(self, name: str) -> Any:
        """Every other attribute of the real observation."""
        return getattr(self._obs, name)


class _UncappedConfig:
    """A project config whose catalog reduction keeps every star it finds.

    The navigator's reduction keeps only the brightest ``stars.max_stars`` stars over
    the extended field of view, which is enough to navigate on.  A dense field holds
    far more stars than that down to the twin's cutoff, so the twin's reduction lifts
    the cap.  Every other setting is the wrapped config's.
    """

    def __init__(self, config: Config) -> None:
        self._config = config

    @property
    def sky(self) -> SkyGroup:
        """The sky group, whose star settings have no cap on the number of stars kept."""
        sky = self._config.sky
        return dataclasses.replace(sky, stars=dataclasses.replace(sky.stars, max_stars=sys.maxsize))

    def __getattr__(self, name: str) -> Any:
        """Every other setting of the wrapped config."""
        return getattr(self._config, name)


def select_twin_stars(
    obs: ObsSnapshotInst, *, instrument: str, exposure_sec: float, config: Config = DEFAULT_CONFIG
) -> TwinStarSelection:
    """The catalog stars for one real star frame's twin.

    The navigator's catalog reduction runs on the real observation down to
    :func:`twin_faint_cutoff_vmag`, without a cap on the number of stars, and
    :func:`stars_behind_a_body_or_ring` leaves out the stars hidden behind a body or a
    ring.  A star listed more than once under the same catalog and catalog number is kept
    once, and a star fainter than the cutoff is left out.  When the cutoff is fainter than
    :data:`TWIN_CATALOG_FAINT_LIMIT_VMAG`, the selection's ``sky_counts`` block draws the
    stars fainter than that limit, so a catalog star fainter than the limit is also left
    out, and no star is drawn twice.  The caller places the stars.

    Parameters:
        obs: The real observation.
        instrument: The sim instrument the frame is matched against.
        exposure_sec: The real frame's exposure in seconds.
        config: The navigation configuration, read by the catalog reduction and the
            hidden-star test.

    Returns:
        The selection; its star list is empty when no catalog star qualifies, and its
        ``sky_counts`` block is that of :func:`twin_sky_counts`.
    """
    size_vu = (int(obs.data_shape_vu[0]), int(obs.data_shape_vu[1]))
    cutoff = twin_faint_cutoff_vmag(instrument, exposure_sec, size_vu)
    deep_obs = cast(ObsSnapshotInst, _DeepCatalogObs(obs, cutoff))
    stars = reduce_catalogs(deep_obs, cast(Config, _UncappedConfig(config)))
    sky_counts = twin_sky_counts(obs, cutoff)
    # The count law draws every star fainter than the catalog's limit, so the catalog side
    # stops at the limit when the block is present.  The hidden-star test runs only on the
    # stars that can be kept.
    catalog_limit = cutoff if sky_counts is None else TWIN_CATALOG_FAINT_LIMIT_VMAG
    # The catalog reduction drops every record that has no magnitude.
    within = [s for s in stars if float(cast(float, s.vmag)) <= catalog_limit]
    hidden = stars_behind_a_body_or_ring(obs, config, within)
    kept: list[CatalogStar] = []
    seen: set[tuple[str, int]] = set()
    for star, is_hidden in zip(within, hidden, strict=True):
        if is_hidden:
            continue
        # The catalog reduction can list a star whose magnitude sits on one of its
        # magnitude-bin edges twice, and a second copy would double the star's flux
        # (issue 994).
        if star.unique_number is not None:
            key = (star.catalog_name.lower(), int(star.unique_number))
            if key in seen:
                continue
            seen.add(key)
        kept.append(star)
    return TwinStarSelection(stars=kept, faint_cutoff_vmag=cutoff, sky_counts=sky_counts)
