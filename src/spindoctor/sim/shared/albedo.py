"""Conversions between a published albedo and the normal albedo of a photometric law.

A geometric albedo is the disc-integrated brightness at zero phase relative to a Lambert
disc of the same cross section.  A normal albedo is the surface's I/F when lit and viewed
head-on at zero phase, where every law is 1.  A law's mean value over a sphere's projected
disc at zero phase is the ratio between the two: the geometric albedo is the normal albedo
times that mean.

The image-side renderer draws a body with the normal albedo, and the navigator's body model
scales its brightness by the geometric albedo.  Both read one published table, so both
convert through the functions here.  The module imports nothing from the simulator, so
either side of the information boundary may import it.
"""

from functools import lru_cache

import numpy as np

from spindoctor.support.types import NDArrayFloatType

__all__ = [
    'DEFAULT_MINNAERT_K',
    'DEFAULT_PHOTOMETRIC_LAW',
    'MINNAERT_CEILING',
    'derive_geometric_albedo',
    'derive_normal_albedo',
    'zero_phase_disc_mean',
]

#: The scattering law of a body that leaves the law out: lunar-Lambert.  A test checks that it
#: equals ``spindoctor.sim.scene.truth_body.DEFAULT_PHOTOMETRIC_LAW``.
DEFAULT_PHOTOMETRIC_LAW = 'lunar_lambert'
#: The Minnaert exponent of a body that leaves it out.  A test checks that it equals
#: ``spindoctor.sim.scene.truth_body.DEFAULT_MINNAERT_K``.
DEFAULT_MINNAERT_K = 0.5
#: The largest value the Minnaert law takes: the Lommel-Seeliger law's limb value.
MINNAERT_CEILING = 2.0

_LAWS = ('lambert', 'lommel_seeliger', 'minnaert', 'lunar_lambert')
_QUANTITIES = ('geometric_albedo', 'normal_albedo')


def _zero_phase_law(mu: NDArrayFloatType, law: str, minnaert_k: float) -> NDArrayFloatType:
    """A law's value at zero phase, where the incidence and emission cosines are both ``mu``.

    Parameters:
        mu: The cosine of the incidence and of the emission angle, in (0, 1].
        law: One of ``lambert``, ``lommel_seeliger``, ``minnaert``, or ``lunar_lambert``.
        minnaert_k: The Minnaert exponent, read by ``law='minnaert'`` only.

    Returns:
        The law's value at each ``mu``.  The lunar-Lambert blend is the Lommel-Seeliger law
        at zero phase.

    Raises:
        ValueError: On an unknown law name.
    """
    if law == 'lambert':
        return mu
    if law in ('lommel_seeliger', 'lunar_lambert'):
        return np.ones_like(mu)
    if law == 'minnaert':
        return np.asarray(np.minimum(mu ** (2.0 * minnaert_k - 1.0), MINNAERT_CEILING))
    raise ValueError(f'unknown photometric law {law!r}; expected one of {sorted(_LAWS)}')


def zero_phase_disc_mean(law: str, *, minnaert_k: float = DEFAULT_MINNAERT_K) -> float:
    """The law's mean value over a sphere's projected disc at zero phase.

    The mean is taken over the disc's area, where ``mu0 = mu`` at zero phase.

    Parameters:
        law: One of ``lambert``, ``lommel_seeliger``, ``minnaert``, or ``lunar_lambert``.
        minnaert_k: The Minnaert exponent, read by ``law='minnaert'`` only.

    Returns:
        The mean law value: 1 for Lommel-Seeliger and lunar-Lambert, 2/3 for Lambert.  The
        two laws with a mean of 1 return it directly.  Another lookup reuses a cached
        quadrature rule.

    Raises:
        ValueError: On an unknown law name.
    """
    if law in ('lommel_seeliger', 'lunar_lambert'):
        return 1.0
    return _quadrature_disc_mean(law, minnaert_k)


@lru_cache(maxsize=1)
def _disc_quadrature() -> tuple[NDArrayFloatType, NDArrayFloatType]:
    """The 256-point Gauss-Legendre cosines on (0, 1) and their weights over the disc."""
    nodes, weights = np.polynomial.legendre.leggauss(256)
    return 0.5 * (nodes + 1.0), 0.5 * weights


@lru_cache(maxsize=64)
def _quadrature_disc_mean(law: str, minnaert_k: float) -> float:
    """The disc mean of a law that has no closed form here, by quadrature.

    Parameters:
        law: One of ``lambert``, ``lommel_seeliger``, ``minnaert``, or ``lunar_lambert``.
        minnaert_k: The Minnaert exponent, read by ``law='minnaert'`` only.

    Returns:
        The mean law value over the disc's area.

    Raises:
        ValueError: On an unknown law name.
    """
    mu, weights = _disc_quadrature()
    shaded = _zero_phase_law(mu, law, minnaert_k)
    return float(np.sum(weights * 2.0 * mu * shaded))


def _check_quantity(quantity: str) -> None:
    """Refuse a quantity that is not a geometric or a normal albedo.

    Parameters:
        quantity: The quantity a published albedo gives.

    Raises:
        ValueError: On a quantity that is not one of the two.
    """
    if quantity not in _QUANTITIES:
        raise ValueError(
            f'unknown albedo quantity {quantity!r}; expected geometric_albedo or normal_albedo'
        )


def derive_normal_albedo(
    quantity: str,
    value: float,
    *,
    law: str = DEFAULT_PHOTOMETRIC_LAW,
    minnaert_k: float = DEFAULT_MINNAERT_K,
) -> float:
    """The normal albedo a published albedo gives under a photometric law.

    A normal albedo is returned as published.  A geometric albedo is divided by
    :func:`zero_phase_disc_mean`.

    Parameters:
        quantity: ``geometric_albedo`` or ``normal_albedo``, as a row of the albedo table
            gives it.
        value: The published value.
        law: The body's photometric law.
        minnaert_k: The body's Minnaert exponent, read by ``law='minnaert'`` only.

    Returns:
        The normal albedo that renders the published brightness at zero phase.

    Raises:
        ValueError: On a quantity that is not one of the two.
    """
    _check_quantity(quantity)
    if quantity == 'normal_albedo':
        return float(value)
    return float(value / zero_phase_disc_mean(law, minnaert_k=minnaert_k))


def derive_geometric_albedo(
    quantity: str,
    value: float,
    *,
    law: str = DEFAULT_PHOTOMETRIC_LAW,
    minnaert_k: float = DEFAULT_MINNAERT_K,
) -> float:
    """The geometric albedo a published albedo gives under a photometric law.

    A geometric albedo is returned as published.  A normal albedo is multiplied by
    :func:`zero_phase_disc_mean`.

    Parameters:
        quantity: ``geometric_albedo`` or ``normal_albedo``, as a row of the albedo table
            gives it.
        value: The published value.
        law: The body's photometric law.
        minnaert_k: The body's Minnaert exponent, read by ``law='minnaert'`` only.

    Returns:
        The disc-integrated brightness at zero phase, relative to a Lambert disc of the
        same cross section.

    Raises:
        ValueError: On a quantity that is not one of the two.
    """
    _check_quantity(quantity)
    if quantity == 'geometric_albedo':
        return float(value)
    return float(value * zero_phase_disc_mean(law, minnaert_k=minnaert_k))
