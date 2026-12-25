"""The scene's ``sky_counts`` block: the background sky the renderer draws faint stars from.

The block is truth.  It sets the count law of the faint stars (the cumulative count of
stars brighter than a magnitude, per square degree), either directly or from a galactic
latitude through the latitude law fitted here, and a flat diffuse-sky floor.
:class:`~spindoctor.sim.scene.truth.Scene` holds it as its ``sky_counts`` key.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Annotated

from pydantic import AfterValidator

from spindoctor.schema import SCHEMA_CONFIG, Float, NonNeg, RuleError
from spindoctor.sim.scene.declare import EditorHint, FloatWithin, declared_value, optional

__all__ = [
    'SKY_COUNTS_DEFAULTS',
    'SKY_COUNTS_LATITUDE_LAW',
    'SKY_COUNTS_REFERENCE_LATITUDE_DEG',
    'SkyCounts',
    'SkyCountsLatitudeLaw',
    'sky_counts_law',
]


@dataclass(frozen=True, kw_only=True)
class SkyCountsLatitudeLaw:
    """The background-sky count law's dependence on galactic latitude.

    The cumulative count of stars brighter than Johnson V magnitude m, per square
    degree, is ``10 ** (a + b * m)``.  Both ``a`` and ``b`` grow linearly with
    ``g = log10(1 / sin(max(|latitude|, cap_deg)))``, which is 0 at the galactic poles
    and largest within ``cap_deg`` of the galactic plane.

    Parameters:
        a_pole: The intercept ``a`` at the galactic poles.
        a_per_dex: How much ``a`` grows per unit of ``g``.
        b_pole: The slope ``b`` at the galactic poles.
        b_per_dex: How much ``b`` grows per unit of ``g``.
        cap_deg: The latitude, in degrees, within which the law stops changing.
    """

    a_pole: float
    a_per_dex: float
    b_pole: float
    b_per_dex: float
    cap_deg: float


#: The count law fitted to UCAC4 star counts over V 10 to 16, the range where UCAC4 is
#: complete, on 1500 random one-degree patches.  The fit's RMS residual is 0.04 dex.
#: Brighter than V 10 the law overestimates the Tycho-2 counts, by a factor of 1.4 to 2.3
#: at V 8.  On the 12 image-library Cassini ISS and LORRI star frames whose stars could
#: be measured, the law's count to each frame's depth over the detected count has a
#: median of 0.99, and 8 of the 12 lie within a factor of 2.  The criterion, fixed before
#: the comparison, was a median within a factor of 1.5 and two thirds of the frames
#: within a factor of 2.  The study is ``util/sim_realism/sim_realism_sky_counts.py``.
SKY_COUNTS_LATITUDE_LAW = SkyCountsLatitudeLaw(
    a_pole=-2.249,
    a_per_dex=-0.769,
    b_pole=0.2960,
    b_per_dex=0.1461,
    cap_deg=9.47,
)

#: The galactic latitude of the default count law, in degrees.  Half the sky lies
#: farther than this from the galactic plane, and half nearer.
SKY_COUNTS_REFERENCE_LATITUDE_DEG = 30.0


def sky_counts_law(
    galactic_latitude_deg: float, *, law: SkyCountsLatitudeLaw = SKY_COUNTS_LATITUDE_LAW
) -> tuple[float, float]:
    """Return the count law's ``a`` and ``b`` at a galactic latitude.

    Parameters:
        galactic_latitude_deg: The galactic latitude in degrees, either sign.
        law: The latitude law.

    Returns:
        ``(a, b)``: the cumulative count of stars brighter than magnitude m is
        ``10 ** (a + b * m)`` per square degree.
    """
    latitude = max(abs(galactic_latitude_deg), law.cap_deg)
    g = -math.log10(math.sin(math.radians(latitude)))
    return law.a_pole + law.a_per_dex * g, law.b_pole + law.b_per_dex * g


_REFERENCE_A, _REFERENCE_B = sky_counts_law(SKY_COUNTS_REFERENCE_LATITUDE_DEG)

#: The value each ``sky_counts`` key takes when a scene leaves it out.  ``a`` and ``b``
#: give the count law at :data:`SKY_COUNTS_REFERENCE_LATITUDE_DEG`.  A density factor of 1
#: leaves the counts unscaled, and the diffuse floor is 0.
SKY_COUNTS_DEFAULTS: Mapping[str, float] = MappingProxyType(
    {
        'a': _REFERENCE_A,
        'b': _REFERENCE_B,
        'density_factor': 1.0,
        'diffuse_e_per_px': 0.0,
    }
)


@dataclass(frozen=True, kw_only=True)
class SkyCounts:
    """The background sky: faint stars drawn from a count law, and a diffuse floor.

    The cumulative count of stars brighter than magnitude m, per square degree, is
    ``10 ** (a + b * m)``, scaled by ``density_factor``.  A scene sets ``a`` and ``b``
    itself, or sets ``galactic_latitude_deg`` and gets the pair of
    :func:`sky_counts_law` at that latitude.  The law draws every star fainter than
    ``bright_limit_vmag``, or the stars of every brightness when the scene leaves it out.

    Parameters:
        a: The count law's intercept.
        b: The count law's slope per magnitude.
        galactic_latitude_deg: The absolute galactic latitude of the field, in degrees.
        density_factor: The factor that scales the counts for the local star density.
        diffuse_e_per_px: The flat diffuse-sky floor per detector pixel.
        bright_limit_vmag: The magnitude of the brightest star drawn, or None to draw the
            law's stars from the bright end.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    a: Float | None = optional(
        'truth',
        'The intercept of the cumulative count law: log10 of the stars per square '
        'degree brighter than magnitude 0.',
        default=SKY_COUNTS_DEFAULTS['a'],
        label='Count law intercept a',
    )
    b: Float | None = optional(
        'truth',
        "The count law's slope: how much log10 of the cumulative count grows per magnitude.",
        default=SKY_COUNTS_DEFAULTS['b'],
        label='Count law slope b',
    )
    density_factor: NonNeg | None = optional(
        'truth',
        'The factor that scales the counts for the local star density; 0 draws no stars.',
        default=SKY_COUNTS_DEFAULTS['density_factor'],
    )
    diffuse_e_per_px: NonNeg | None = optional(
        'truth',
        "A flat diffuse-sky floor per detector pixel, in the detector's own units: "
        'electrons on a CCD, and DN on a vidicon, which has no electron domain.',
        default=SKY_COUNTS_DEFAULTS['diffuse_e_per_px'],
        label='Diffuse sky per pixel',
    )
    galactic_latitude_deg: Annotated[Float, AfterValidator(FloatWithin(0.0, 90.0))] | None = (
        optional(
            'truth',
            'The absolute galactic latitude of the field, in degrees. The count law '
            'comes from it, so a scene that sets it leaves out ``a`` and ``b``.',
            when_absent='the count law of ``a`` and ``b``, which is the law at 30 degrees '
            'when they are left out too',
            editor=EditorHint(minimum=0.0, maximum=90.0, decimals=1),
            label='Galactic latitude (deg)',
        )
    )

    bright_limit_vmag: Float | None = optional(
        'truth',
        'The magnitude of the brightest star drawn by the count law: the field holds the '
        "law's stars fainter than it, and none brighter. A frame that lists its catalog "
        "stars sets it to the catalog's faint limit, so the law adds only the stars missing "
        'from the catalog.',
        when_absent='the law draws its stars from the bright end, with no limit',
        editor=EditorHint(minimum=-2.0, maximum=30.0, decimals=2),
        label='Bright limit (V mag)',
    )

    def __post_init__(self) -> None:
        """Refuse a scene that sets both a galactic latitude and a count law.

        Raises:
            RuleError: If ``galactic_latitude_deg`` is set together with ``a`` or ``b``.
        """
        if self.galactic_latitude_deg is None:
            return
        for key in ('a', 'b'):
            if getattr(self, key) is not None:
                raise RuleError(
                    f'galactic_latitude_deg gives the count law, so a scene sets it or {key}, '
                    'not both: keep galactic_latitude_deg to follow the law, or remove it '
                    'and set both a and b',
                    at=('galactic_latitude_deg',),
                    reads=('galactic_latitude_deg', key),
                )

    def count_law(self) -> tuple[float, float]:
        """Return the count law's ``a`` and ``b`` that the render draws from.

        Returns:
            The law at ``galactic_latitude_deg`` when it is set, else ``a`` and ``b``
            with the declared defaults filling the keys left out.
        """
        if self.galactic_latitude_deg is not None:
            return sky_counts_law(self.galactic_latitude_deg)
        return float(declared_value(self, 'a')), float(declared_value(self, 'b'))
