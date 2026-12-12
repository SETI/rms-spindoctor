"""The shared readers of the real star catalogs: UCAC4, Tycho-2, and YBSC.

Each reader is built on first use and shared afterward, because loading a catalog is
expensive.  The observation layer and the navigation models both read through these, so
they sit here, below both.
"""

from __future__ import annotations

import functools

from starcat import SpiceStarCatalog, UCAC4StarCatalog, YBSCStarCatalog

__all__ = ['get_tycho2_catalog', 'get_ucac4_catalog', 'get_ybsc_catalog']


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
