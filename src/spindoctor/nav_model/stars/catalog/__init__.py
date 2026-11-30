"""Star catalog reduction for the star NavModel.

The star pipeline pulls catalog records, then reduces them through:

1. **Stellar aberration.**  ``aberrate_star`` shifts a catalog RA/DEC into
   the spacecraft frame so the comparison against the image is fair.
2. **Proper motion.**  The projection step evaluates each star's
   proper-motion vector at ``obs.midtime`` and, when
   ``config.sky.stars.proper_motion`` is enabled, projects those
   coordinates so the predicted pixel reflects the star's position at the
   observation epoch.  With the option disabled it projects the catalog
   coordinates.
3. **Multi-catalog precedence.**  ``reduce_catalogs`` walks the
   configured catalog order (``ucac4`` -> ``tycho2`` -> ``ybsc`` by
   default), pulls stars in incremental magnitude bins, and dedupes
   matching entries so the most precise catalog wins per star.  A UCAC4
   star's own magnitude is UCAC's aperture magnitude, so each UCAC4 star
   is given a Johnson V magnitude and color first (see
   ``ucac4_johnson_photometry``).  Every star is then kept by its camera
   magnitude, its Johnson V corrected by the camera's color term (see
   ``star_camera_mag``), which is also what its predicted brightness
   (``dn``) follows.
4. **FOV projection + edge culling.**  Stars too close to the extfov
   edge for their PSF support to fit, or whose smear motion would push
   them off the edge mid-exposure, are dropped.

The reduction is exposed as small free functions so ``NavModelStars``
composes them without subclassing.

Three module-level cached catalog instances avoid the expense of
re-loading UCAC4 / Tycho-2 / YBSC on every navigation; the getters
construct each catalog lazily on first call.

The package splits along those steps:

- ``catalog_helpers`` -- the magnitude bins and query margins, UCAC4 Johnson photometry,
  the cached catalog getters, stellar aberration, and proper motion.
- ``catalog_query`` -- the stars of one catalog in the extfov, projected and culled for
  PSF support.
- ``catalog_reduce`` -- the bin-by-bin search over the catalogs, duplicate merging, overlap
  marking, and ``reduce_catalogs``.
"""

from spindoctor.nav_model.stars.catalog.catalog_helpers import (
    CATALOG_MAGNITUDE_BINS,
    aberrate_star,
    catalog_query_margin,
    get_tycho2_catalog,
    get_ucac4_catalog,
    get_ybsc_catalog,
    select_radec_list,
    ucac4_johnson_photometry,
)
from spindoctor.nav_model.stars.catalog.catalog_query import stars_in_extfov
from spindoctor.nav_model.stars.catalog.catalog_reduce import (
    CatalogSearch,
    reduce_catalogs,
    search_catalogs,
)

__all__ = [
    'CATALOG_MAGNITUDE_BINS',
    'CatalogSearch',
    'aberrate_star',
    'catalog_query_margin',
    'get_tycho2_catalog',
    'get_ucac4_catalog',
    'get_ybsc_catalog',
    'reduce_catalogs',
    'search_catalogs',
    'select_radec_list',
    'stars_in_extfov',
    'ucac4_johnson_photometry',
]
