"""The typed scene: :class:`Scene`, the whole scene as the renderer reads it.

:class:`Scene` extends :class:`~spindoctor.sim.scene.idealized.IdealizedScene`, the
keys a real pipeline could know, with the keys only the test knows: the planted
pointing error, the seeds, the render settings, the blocks that plant the optics, the
detector, its noise, and the defects (:data:`~spindoctor.sim.scene.truth_artifacts.Artifacts`),
and the background sky.  Its bodies, stars, and ring system are
the truth types of those blocks (:class:`~spindoctor.sim.scene.truth_body.Body`,
:class:`Star`, and :class:`~spindoctor.sim.scene.truth_ring.RingSystem`), which add the
errors and clutter the render plants to each block's idealized keys.  It also holds the
test-only keys, which neither the renderer nor the navigator reads: the ``expected``
outcome the integration tests check and ``published_equals_truth``.
:func:`~spindoctor.sim.scene.validate.parse_scene` builds a :class:`Scene` from a
scene's mapping, which stays the scene's saved form.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Annotated, Literal

from pydantic import AfterValidator

from spindoctor.schema import (
    SCHEMA_CONFIG,
    Float,
    Int,
    NonNeg,
    Positive,
    PositiveInt,
    RuleError,
    Str,
)
from spindoctor.sim.scene.declare import (
    EditorHint,
    FloatWithin,
    IntWithin,
    declared_value,
    optional,
    required,
)
from spindoctor.sim.scene.fields import value_or
from spindoctor.sim.scene.idealized import IdealizedScene, IdealizedStar
from spindoctor.sim.scene.ring_drawn import check_drawn_orbits
from spindoctor.sim.scene.truth_artifacts import Artifacts
from spindoctor.sim.scene.truth_body import Body
from spindoctor.sim.scene.truth_detector import DetectorOverride, Noise
from spindoctor.sim.scene.truth_optics import Optics
from spindoctor.sim.scene.truth_ring import RingSystem, drawn_ring_system
from spindoctor.support.status_reason import NavStatusReason

__all__ = [
    'DEFAULT_COMPANION_DELTA_MAG',
    'NOISE_SEED_MAX',
    'SKY_COUNTS_DEFAULTS',
    'SKY_COUNTS_LATITUDE_LAW',
    'SKY_COUNTS_REFERENCE_LATITUDE_DEG',
    'Expected',
    'ExpectedBand',
    'ExpectedOutlier',
    'ExpectedStatus',
    'ExpectedTechnique',
    'ExpectedTier',
    'ExpectedTolerance',
    'NoiseSeed',
    'Scene',
    'SkyCounts',
    'SkyCountsLatitudeLaw',
    'SpkError',
    'Star',
    'StarCompanion',
    'sky_counts_law',
]

#: The largest ``noise_seed``: the scene editor's control stops at the 32-bit limit.
NOISE_SEED_MAX = 2**31 - 1

#: A seed for the detector's per-frame noise.  The scene editor shows -1 for a scene
#: that leaves the key out, so a seed is never negative.
NoiseSeed = Annotated[Int, AfterValidator(IntWithin(0, NOISE_SEED_MAX))]


#: How much fainter a companion is than its star when the scene leaves it out, in magnitudes.
DEFAULT_COMPANION_DELTA_MAG = 0.0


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

#: The navigation statuses a scene may expect.
ExpectedStatus = Literal['success', 'failed', 'conflicted']
#: The confidence tiers a scene may expect, which are the five navigation ranks.
ExpectedTier = Literal['high', 'medium', 'low', 'failed', 'conflicted']


@dataclass(frozen=True, kw_only=True)
class StarCompanion:
    """An unresolved companion of a star: a second point source beside it.

    Its light pulls the blended photocenter off the catalog position by an amount the
    magnitudes weigh, a physical catalog error the navigator cannot know.

    Parameters:
        sep_px: The companion's separation from the star, in pixels.
        delta_mag: How much fainter the companion is than the star, in magnitudes.
        angle_deg: The direction of the companion from the star, in degrees.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    sep_px: NonNeg | None = optional(
        'truth',
        "The companion's separation from the star, in detector pixels. Zero leaves the "
        'companion out of the render.',
        default=0.0,
        editor=EditorHint(minimum=0.0, maximum=200.0, decimals=3),
        label='Separation (px)',
    )
    delta_mag: Float | None = optional(
        'truth',
        'How much fainter the companion is than the star as drawn, in magnitudes.',
        default=DEFAULT_COMPANION_DELTA_MAG,
        label='Magnitude change (drawn)',
    )
    angle_deg: Float | None = optional(
        'truth',
        'The direction of the companion from the star, in degrees from +v toward +u.',
        default=0.0,
    )


@dataclass(frozen=True, kw_only=True)
class Star(IdealizedStar):
    """A whole ``stars`` entry: the catalog keys and the errors the render plants.

    Parameters:
        catalog_error_v: The drawn star's offset from its catalog position along v.
        catalog_error_u: The drawn star's offset from its catalog position along u.
        companion: An unresolved companion.
        delta_mag: The drawn star's brightness offset from its catalog magnitude.
    """

    catalog_error_v: Float | None = optional(
        'truth',
        "The drawn star's offset from the catalog position the navigator predicts from, "
        'along v, in pixels, added to the scene-wide ``star_catalog_scatter_px`` draw.',
        default=0.0,
        editor=EditorHint(minimum=-200.0, maximum=200.0, decimals=3),
        label='Catalog error v (px)',
    )
    catalog_error_u: Float | None = optional(
        'truth',
        "The drawn star's offset from its catalog position along u, in pixels.",
        default=0.0,
        editor=EditorHint(minimum=-200.0, maximum=200.0, decimals=3),
        label='Catalog error u (px)',
    )
    companion: StarCompanion | None = optional(
        'truth',
        'An unresolved companion, a second point source beside the star.',
        when_absent='no companion',
    )
    delta_mag: Float | None = optional(
        'truth',
        'How much fainter the star is drawn than its catalog ``vmag``, in magnitudes, as '
        "for a variable star; the navigator's catalog keeps ``vmag``.",
        default=0.0,
        editor=EditorHint(minimum=-10.0, maximum=10.0, decimals=2),
    )


@dataclass(frozen=True, kw_only=True)
class SpkError:
    """A planted spacecraft-ephemeris error, which moves each object by parallax.

    The displacement at an object scales as ``reference_range_km / range_km``, so a
    scene that sets this block gives every body and the ring system a ``range_km``.

    Parameters:
        dv_px: The displacement along v at the reference range, in pixels.
        du_px: The displacement along u at the reference range, in pixels.
        reference_range_km: The range the displacement is stated at, in km.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    dv_px: Float | None = optional(
        'truth',
        'The displacement along v at the reference range, in pixels.',
        default=0.0,
        editor=EditorHint(minimum=-500.0, maximum=500.0, decimals=3, step=0.5),
        label='Displacement v (px)',
    )
    du_px: Float | None = optional(
        'truth',
        'The displacement along u at the reference range, in pixels.',
        default=0.0,
        editor=EditorHint(minimum=-500.0, maximum=500.0, decimals=3, step=0.5),
        label='Displacement u (px)',
    )
    reference_range_km: Positive | None = optional(
        'truth',
        'The range the displacement is stated at, in km.',
        when_absent='no displacement',
        editor=EditorHint(minimum=0.0, maximum=1.0e9, decimals=2, step=100.0),
    )


@dataclass(frozen=True, kw_only=True)
class SkyCounts:
    """The background sky: faint stars drawn from a count law, and a diffuse floor.

    The cumulative count of stars brighter than magnitude m, per square degree, is
    ``10 ** (a + b * m)``, scaled by ``density_factor``.  A scene sets ``a`` and ``b``
    itself, or sets ``galactic_latitude_deg`` and gets the pair of
    :func:`sky_counts_law` at that latitude.

    Parameters:
        a: The count law's intercept.
        b: The count law's slope per magnitude.
        galactic_latitude_deg: The absolute galactic latitude of the field, in degrees.
        density_factor: The factor that scales the counts for the local star density.
        diffuse_e_per_px: The flat diffuse-sky floor per detector pixel.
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


@dataclass(frozen=True, kw_only=True)
class ExpectedTolerance:
    """The error measured on a scene's draws and the tolerance derived from it.

    Parameters:
        error_px: The error on the scene's committed seed, in pixels.
        worst_px: The largest error over the draws measured, in pixels.
        spread_px: The largest minus the smallest error over the draws, in pixels.
        margin_px: The margin added to ``worst_px``, in pixels.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    error_px: NonNeg = required('test', "The error on the scene's committed seed, in pixels.")
    worst_px: NonNeg = required('test', 'The largest error over the draws measured, in pixels.')
    spread_px: NonNeg = required(
        'test', 'The largest minus the smallest error over the draws, in pixels.'
    )
    margin_px: NonNeg = required('test', 'The margin added to ``worst_px``, in pixels.')


@dataclass(frozen=True, kw_only=True)
class ExpectedBand:
    """A known error's measured range over the draws and the band that holds it.

    The values are in pixels for an offset error, and in sigmas for a band on the error
    measured in units of the reported covariance.

    Parameters:
        smallest: The smallest value measured over the draws.
        largest: The largest value measured over the draws.
        margin: The margin outside the measured range on each side.
        low: The band's lower end.
        high: The band's upper end.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    smallest: NonNeg = required('test', 'The smallest value measured over the draws.')
    largest: NonNeg = required('test', 'The largest value measured over the draws.')
    margin: NonNeg = required('test', 'The margin outside the measured range on each side.')
    low: NonNeg = required('test', "The band's lower end.")
    high: NonNeg = required('test', "The band's upper end.")


@dataclass(frozen=True, kw_only=True)
class ExpectedOutlier:
    """One measured draw whose error lies far from the others, held to a band of its own.

    The draw is the scene with one seed replaced: ``random_seed`` for a draw that
    redraws the scene's random content, or ``noise_seed`` for a draw of the detector
    noise alone.

    Parameters:
        random_seed: The draw's ``random_seed``.
        noise_seed: The draw's ``noise_seed``.
        known_error: The band around the draw's error, in pixels.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    random_seed: Int | None = optional(
        'test',
        "The draw's ``random_seed``. Exactly one of ``random_seed`` and ``noise_seed`` "
        'identifies the draw.',
        when_absent='the draw is named by ``noise_seed``',
    )
    noise_seed: NoiseSeed | None = optional(
        'test',
        "The draw's ``noise_seed``. Exactly one of ``random_seed`` and ``noise_seed`` "
        'identifies the draw.',
        when_absent='the draw is named by ``random_seed``',
    )
    known_error: ExpectedBand = required(
        'test',
        "The band, in pixels, around the draw's error, with the measurement it came from.",
    )

    def __post_init__(self) -> None:
        """Refuse a draw named by both seeds or by neither.

        Raises:
            RuleError: If both ``random_seed`` and ``noise_seed`` are set, or neither is.
        """
        if (self.random_seed is None) == (self.noise_seed is None):
            raise RuleError(
                'an outlier draw is named by exactly one of random_seed and noise_seed',
                at=('random_seed',),
                reads=('random_seed', 'noise_seed'),
            )


@dataclass(frozen=True, kw_only=True)
class ExpectedTechnique:
    """The bands that check one technique's answer, or the fused answer.

    Parameters:
        tolerance: The tolerance on an accurate answer's error.
        known_error: The band around a known wrong answer's error.
        sigma_band: The band on the fused error in sigmas, for a scene above the limit
            for a known reason.
        outliers: The measured draws left out of ``tolerance`` or ``known_error``, each
            held to a band of its own.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    tolerance: ExpectedTolerance | None = optional(
        'test',
        "The tolerance on an accurate answer's error, in pixels, with the measurement it "
        'came from.',
        when_absent='no tolerance check',
    )
    known_error: ExpectedBand | None = optional(
        'test',
        "The band, in pixels, around a known wrong answer's error, with the measurement "
        'it came from.',
        when_absent='no known-error band',
    )
    sigma_band: ExpectedBand | None = optional(
        'test',
        'The band, in sigmas, on the fused error measured in units of the reported '
        'covariance, for a scene that sits above the usual limit for a known reason. It '
        'applies to the ``fused`` entry.',
        when_absent='the usual limit',
    )
    outliers: tuple[ExpectedOutlier, ...] | None = optional(
        'test',
        'The measured draws whose error lies far from the rest for a known reason. The '
        '``tolerance`` or ``known_error`` beside them is measured over the other draws, '
        'and each outlier draw is held to its own band, so a fix shows as a change. It '
        'needs a ``tolerance`` or a ``known_error``.',
        when_absent='every measured draw sets the band',
    )


@dataclass(frozen=True, kw_only=True)
class Expected:
    """The navigation outcome a scene expects, which the integration tests check.

    Neither the renderer nor the navigator reads it.  A ``failed`` or ``conflicted``
    status pins the matching tier, and those tiers need the matching status, when the
    block sets a tier.

    Parameters:
        status: The expected navigation status.
        status_reason: The expected reason for the status.
        confidence_tier: The expected confidence tier.
        known_offset_error_px: The offset error the scene pins as a known hazard, in
            pixels.
        known_offset_error_tol_px: The tolerance on the pinned offset error, in pixels.
        max_success_error_px: For a scene that sits on a threshold, the largest offset
            error a success may have, in pixels.
        accurate_from_tier: For such a scene, the lowest tier whose success must meet
            ``max_success_error_px``.
        techniques: The bands that check each technique's answer, keyed by technique
            name, and ``fused`` for the fused answer.
        rank1_normal_error: The band on the error along the observable axis of a rank-1
            result.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    status: ExpectedStatus | None = optional(
        'test',
        'The navigation status the scene expects. It is required unless the block is a '
        'threshold-adjacent one, which sets ``max_success_error_px`` instead.',
        when_absent='a threshold-adjacent block, which accepts any status',
    )
    status_reason: NavStatusReason | None = optional(
        'test',
        'The reason for the status the scene expects, from the navigation status reasons.',
        when_absent='any reason',
    )
    confidence_tier: ExpectedTier | None = optional(
        'test',
        'The confidence tier the scene expects. A ``failed`` or ``conflicted`` status '
        'needs the tier of the same name, and that tier needs that status.',
        when_absent='the status alone is checked',
    )
    known_offset_error_px: Positive | None = optional(
        'test',
        'The fused offset error, in pixels, that the scene pins as a known hazard: a '
        'confidently wrong result the ensemble cannot detect. It needs ``status: '
        'success`` and ``known_offset_error_tol_px``, so a change for better or worse '
        'both fail.',
        when_absent='no known-error check',
    )
    known_offset_error_tol_px: Positive | None = optional(
        'test',
        'The tolerance on ``known_offset_error_px``, in pixels, which needs it.',
        when_absent='no known-error check',
    )
    techniques: dict[Str, ExpectedTechnique] | None = optional(
        'test',
        "The bands that check each technique's answer, keyed by the technique's name, "
        'and by ``fused`` for the fused answer.',
        when_absent='no per-technique checks',
    )
    rank1_normal_error: ExpectedBand | None = optional(
        'test',
        "The band, in pixels, on the magnitude of the error along a rank-1 result's one "
        'observable axis.',
        when_absent='no check along that axis',
    )

    max_success_error_px: Positive | None = optional(
        'test',
        'Marks a scene that sits on a threshold, where unrelated changes move the '
        'outcome between a success, a conflict, and a failure. The scene holds the '
        'property that the navigator is never confidently wrong: a failed, conflicted, '
        'or lower-tier result passes, and a success at or above ``accurate_from_tier`` '
        'must have an offset error of at most this many pixels. It excludes ``status``, '
        '``status_reason``, ``confidence_tier``, and the known-error check.',
        when_absent='the scene pins its outcome',
    )
    accurate_from_tier: Literal['high', 'medium', 'low'] | None = optional(
        'test',
        'The lowest tier whose success must meet ``max_success_error_px``, which needs it.',
        when_absent='every success must meet it',
    )

    def __post_init__(self) -> None:
        """Refuse a tier that disagrees with the status, and half of a check.

        Raises:
            RuleError: If a ``failed`` or ``conflicted`` status or tier lacks its
                partner, the known-error check lacks its error, its tolerance, or a
                ``success`` status, a technique declares both a ``tolerance`` and a
                ``known_error``, a ``sigma_band`` sits under a key other than
                ``fused``, a technique lists outlier draws without a ``tolerance`` or a
                ``known_error``, or the block mixes a threshold-adjacent check with a
                pinned outcome or lacks both.
        """
        for technique, entry in (self.techniques or {}).items():
            if entry.outliers and entry.tolerance is None and entry.known_error is None:
                raise RuleError(
                    f'technique {technique!r} lists outlier draws without a tolerance or '
                    'known_error measured over the other draws',
                    at=('techniques', technique, 'outliers'),
                    reads=('techniques',),
                )
            if entry.tolerance is not None and entry.known_error is not None:
                raise RuleError(
                    f'technique {technique!r} declares both tolerance and known_error '
                    '(one rule sets each check, so keep one)',
                    at=('techniques', technique),
                    reads=('techniques',),
                )
            if entry.sigma_band is not None and technique != 'fused':
                raise RuleError(
                    f'technique {technique!r} declares a sigma_band, which belongs to the '
                    'fused entry alone',
                    at=('techniques', technique, 'sigma_band'),
                    reads=('techniques',),
                )
        limit = self.max_success_error_px
        if self.accurate_from_tier is not None and limit is None:
            raise RuleError(
                'required with accurate_from_tier',
                at=('max_success_error_px',),
                reads=('max_success_error_px', 'accurate_from_tier'),
            )
        if limit is None and self.status is None:
            raise RuleError(
                'required unless max_success_error_px marks a threshold-adjacent scene',
                at=('status',),
                reads=('status', 'max_success_error_px'),
            )
        if limit is not None:
            for key in (
                'status',
                'status_reason',
                'confidence_tier',
                'known_offset_error_px',
                'known_offset_error_tol_px',
            ):
                if getattr(self, key) is not None:
                    raise RuleError(
                        f'a threshold-adjacent block accepts any status, so it cannot pin {key}',
                        at=(key,),
                        reads=(key, 'max_success_error_px'),
                    )
        tier = self.confidence_tier
        if tier is not None:
            for pinned in ('failed', 'conflicted'):
                if (self.status == pinned) != (tier == pinned):
                    raise RuleError(
                        f'status {self.status!r} and confidence_tier {tier!r} disagree: '
                        f'status={pinned} requires confidence_tier={pinned}, and '
                        f'confidence_tier={pinned} requires status={pinned}',
                        at=('confidence_tier',),
                        reads=('status', 'confidence_tier'),
                    )
        error = self.known_offset_error_px
        tolerance = self.known_offset_error_tol_px
        if error is not None and self.status != 'success':
            raise RuleError(
                'requires status=success (a failed result has no offset to be wrong)',
                at=('known_offset_error_px',),
                reads=('status', 'known_offset_error_px'),
            )
        if error is not None and tolerance is None:
            raise RuleError(
                'required with known_offset_error_px (the known-error check is a band)',
                at=('known_offset_error_tol_px',),
                reads=('known_offset_error_px', 'known_offset_error_tol_px'),
            )
        if tolerance is not None and error is None:
            raise RuleError(
                'required with known_offset_error_tol_px',
                at=('known_offset_error_px',),
                reads=('known_offset_error_px', 'known_offset_error_tol_px'),
            )


@dataclass(frozen=True, kw_only=True)
class Scene(IdealizedScene):
    """A whole scene: the idealized keys and the keys only the test knows.

    Parameters:
        random_seed: The scene's seed.
        noise_seed: The seed of the detector's per-frame noise.
        offset_v: The planted pointing offset along v, in pixels.
        offset_u: The planted pointing offset along u, in pixels.
        offset_rotation_deg: The planted roll about the boresight, in degrees.
        oversample: The render's oversampling factor.
        star_catalog_scatter_px: The sigma of each star's scatter off its catalog
            position, in pixels.
        optics: The optical path.
        detector: The detector values the scene replaces.
        noise: The detector noise.
        spk_error: The planted spacecraft-ephemeris error.
        artifacts: The defects the scene plants, one map per artifact mode.
        bodies: The bodies in the frame, with their truth keys.
        stars: The catalog stars in the frame, with their truth keys.
        ring_system: The optical-depth ring system, with its truth keys.
        sky_counts: The background sky.
        expected: The navigation outcome the scene expects.
        published_equals_truth: The truth paths the navigator block repeats on purpose.
    """

    random_seed: Int = required(
        'truth',
        "The scene's seed. Every stage's and effect's seed derives from it, except the "
        "detector noise's when the scene sets ``noise_seed``.",
        editor=EditorHint(minimum=0, maximum=2147483647),
    )
    noise_seed: NoiseSeed | None = optional(
        'truth',
        "The seed of the detector's per-frame noise alone. The scene, the telemetry "
        'losses, the fixed pattern, and the artifact activations stay on random_seed.',
        when_absent='random_seed',
        editor=EditorHint(minimum=-1, maximum=2147483647),
    )
    offset_v: Float | None = optional(
        'truth',
        'The planted pointing offset along v, in pixels, which moves every body, ring, and star.',
        default=0.0,
        editor=EditorHint(minimum=-10000.0, maximum=10000.0, decimals=3),
        label='Offset v (px)',
    )
    offset_u: Float | None = optional(
        'truth',
        'The planted pointing offset along u, in pixels, which moves every body, ring, and star.',
        default=0.0,
        editor=EditorHint(minimum=-10000.0, maximum=10000.0, decimals=3),
        label='Offset u (px)',
    )
    offset_rotation_deg: Float | None = optional(
        'truth',
        'The planted roll, in degrees from +v toward +u, which turns everything in the '
        "field of view about the boresight. The camera's own PSF, distortion, ghosts, "
        'and radial stray light do not turn.',
        default=0.0,
        editor=EditorHint(minimum=-180.0, maximum=180.0, decimals=3),
    )
    oversample: PositiveInt | None = optional(
        'truth',
        "The render's oversampling factor.",
        when_absent='4 with an active PSF, else 1',
        editor=EditorHint(minimum=1, maximum=8),
        label='Oversampling factor',
    )
    star_catalog_scatter_px: NonNeg | None = optional(
        'truth',
        'The sigma, in pixels, of a seeded Gaussian scatter of every star off its '
        "catalog position, added to the star's own catalog error.",
        default=0.0,
    )
    optics: Optics | None = optional(
        'truth',
        'The optical path: the PSF, smear, distortion, ghosts, and stray light.',
        when_absent="the camera's optics under the optics group, else none",
    )
    detector: DetectorOverride | None = optional(
        'truth',
        "The camera's detector values the scene replaces.",
        when_absent="the camera's values",
    )
    noise: Noise | None = optional(
        'truth',
        'The detector noise the scene plants.',
        when_absent="the camera's noise under the noise and cosmic_rays groups, else none",
    )
    spk_error: SpkError | None = optional(
        'truth',
        'A planted spacecraft-ephemeris error, which moves each object by parallax.',
        when_absent='no parallax error',
    )
    artifacts: Artifacts | None = optional(
        'truth',
        'The defects the scene plants: telemetry losses, detector electronics effects, '
        'and archive scars, one map per artifact mode, and the switch that turns on '
        "groups of the camera's own defaults.",
        when_absent='no artifact modes, and instrument_defaults off',
    )
    bodies: tuple[Body, ...] | None = optional(
        'idealized',
        'The bodies in the frame, each a mapping of its geometry and appearance.',
        when_absent='no bodies',
    )
    stars: tuple[Star, ...] | None = optional(
        'idealized',
        'The catalog stars in the frame, each a mapping of its catalog entry and of the '
        'errors the render plants on it.',
        when_absent='no catalog stars',
    )
    ring_system: RingSystem | None = optional(
        'idealized',
        'The optical-depth ring system: its projection, its catalog features, and the '
        'clutter the render plants on it.',
        when_absent='no ring system',
    )
    sky_counts: SkyCounts | None = optional(
        'truth',
        'The background sky: faint stars drawn from a count law beyond the catalog '
        'stars, which the navigator is never told about, and a diffuse floor.',
        when_absent='no background sky',
    )
    expected: Expected | None = optional(
        'test',
        'The navigation outcome the scene expects, which the integration tests check.',
        when_absent='no expected outcome',
    )
    published_equals_truth: tuple[Str, ...] | None = optional(
        'test',
        "The truth paths, such as ``noise.read_noise_dn``, whose value the scene's "
        '``instrument_config`` repeats on purpose. The validator checks it, and neither '
        'the renderer nor the navigator reads it.',
        when_absent='none',
    )

    def __post_init__(self) -> None:
        """Refuse another format version, a missing range, an outlier draw, a stray planet.

        The parallax a planted ``spk_error`` gives an object scales as
        ``reference_range_km / range_km``, so every body and the ring system need a
        ``range_km`` when the scene sets ``spk_error``.  The scene's own draw is checked
        against the band that leaves its outliers out, so it cannot be one of them.

        Raises:
            RuleError: If the scene is in another format version, an outlier draw uses
                the scene's own ``random_seed`` or the seed used by its detector noise, or
                ``spk_error`` is set and a body or the ring system has no ``range_km``, or
                the ring planet breaks a rule of :func:`_check_ring_planet`.
        """
        super().__post_init__()
        self._refuse_own_draw_as_outlier()
        _check_ring_planet(self)
        self._check_drawn_populations()
        if self.spk_error is None:
            return
        for index, body in enumerate(self.bodies or ()):
            if body.range_km is None:
                raise RuleError(
                    'required when spk_error is set',
                    at=('bodies', index, 'range_km'),
                    reads=('spk_error', ('bodies', index, 'range_km')),
                )
        if self.ring_system is not None and self.ring_system.range_km is None:
            raise RuleError(
                'required when spk_error is set',
                at=('ring_system', 'range_km'),
                reads=('spk_error', ('ring_system', 'range_km')),
            )

    def _check_drawn_populations(self) -> None:
        """Refuse a population whose drawn clumps or kinks break a rule of the feature.

        The draw needs the scene's ``random_seed``, so the scene checks it.

        Raises:
            RuleError: If drawn kinks, with the orbit's modes and edge wave, push a feature's
                orbit to a radius of zero or less at the scene's time.
        """
        if self.ring_system is None:
            return
        try:
            drawn = drawn_ring_system(self.ring_system, random_seed=self.random_seed)
            check_drawn_orbits(
                drawn,
                listed=self.ring_system,
                epoch=float(declared_value(self, 'ring_epoch')),
                time=float(declared_value(self, 'time')),
            )
        except RuleError as error:
            raise RuleError(
                str(error),
                at=('ring_system', *error.at),
                reads=tuple(('ring_system', *keys) for keys in error.reads),
            ) from error

    def _refuse_own_draw_as_outlier(self) -> None:
        """Refuse an outlier draw that renders the same frame as the scene's own draw.

        Raises:
            RuleError: If an outlier's ``random_seed`` is the scene's, or its ``noise_seed``
                is the seed the scene's detector noise uses.
        """
        if self.expected is None:
            return
        own_noise = self.random_seed if self.noise_seed is None else self.noise_seed
        for technique, entry in (self.expected.techniques or {}).items():
            for index, outlier in enumerate(entry.outliers or ()):
                for key, own in (('random_seed', self.random_seed), ('noise_seed', own_noise)):
                    if getattr(outlier, key) == own:
                        at = ('expected', 'techniques', technique, 'outliers', index, key)
                        raise RuleError(
                            f"outlier {key} {own} is the scene's own draw, which is "
                            'checked by the band beside the outliers',
                            at=at,
                            reads=(at, 'random_seed', 'noise_seed'),
                        )


#: How far, in degrees or pixels, a ring planet's stated pose, center, or lighting may
#: stray from the value supplied by the ring system.
_PLANET_TOLERANCE = 1.0e-6


def _angle_gap_deg(a_deg: float, b_deg: float) -> float:
    """Return the smallest angle between two directions given in degrees."""
    return abs((a_deg - b_deg + 180.0) % 360.0 - 180.0)


def _check_ring_planet(scene: Scene) -> None:
    """Refuse a ring planet that does not sit where the ring system puts it.

    The planet's shadow on the rings and the rings' shadow on the planet are cast in the
    ring frame, around the ring system's center, so the ring system's planet is
    an ellipsoid body at that center and range, with its pole on the ring pole (its
    sub-observer latitude the opening angle toward the observer, and its in-plane
    rotation 180 degrees minus the node angle), an equator that is a circle
    (``semi_c_px`` equal to ``semi_b_px``).

    Parameters:
        scene: The scene.

    Raises:
        RuleError: If the ring system's planet is not one of the scene's
            bodies or breaks one of these conditions.
    """
    ring_system = scene.ring_system
    if ring_system is None or ring_system.planet is None:
        return
    name = ring_system.planet.upper()
    named = [
        index
        for index, body in enumerate(scene.bodies or ())
        if body.name_at(index).upper() == name
    ]
    if not named:
        raise RuleError(
            f'{ring_system.planet!r} is not one of the bodies',
            at=('ring_system', 'planet'),
        )
    index = named[0]
    body = (scene.bodies or ())[index]
    geometry = ring_system.geometry
    at_planet = ('ring_system', 'planet')

    def refuse(key: str, message: str, *reads: tuple[str | int, ...]) -> None:
        raise RuleError(
            f'the ring planet {message}',
            at=('bodies', index, key),
            reads=(at_planet, ('bodies', index, key), *reads),
        )

    if value_or(body.shape_model, 'ellipsoid') != 'ellipsoid':
        refuse('shape_model', 'is drawn as an ellipsoid')
    if float(value_or(body.limb_relief_rms, 0.0)) > 0.0:
        refuse(
            'limb_relief_rms',
            'is drawn without limb relief, so limb_relief_rms is 0: the rings shadow the '
            "planet's smooth surface",
        )
    frame_shape = (scene.size_v, scene.size_u)
    ring_center = geometry.center_vu(frame_shape)
    planet_center = body.center_vu(frame_shape)
    for axis, key in enumerate(('center_v', 'center_u')):
        center = planet_center[axis]
        if abs(center - ring_center[axis]) > _PLANET_TOLERANCE:
            refuse(
                key,
                f'is centered on the ring system, at {ring_center[axis]!r}; got {center!r}',
                ('ring_system', 'geometry', key),
            )
    if ring_system.range_km is None:
        raise RuleError(
            'is required when the ring system has a planet, which stands at its range',
            at=('ring_system', 'range_km'),
            reads=(at_planet, ('ring_system', 'range_km')),
        )
    if body.range_km != ring_system.range_km:
        refuse(
            'range_km',
            f'stands at the ring system range_km, {ring_system.range_km!r}; got {body.range_km!r}',
            ('ring_system', 'range_km'),
        )
    _, semi_b, semi_c = body.semi_axes_px()
    if abs(semi_c - semi_b) > _PLANET_TOLERANCE * semi_b:
        refuse(
            'semi_c_px',
            f'has a circular equator, so semi_c_px equals semi_b_px ({semi_b!r}); got {semi_c!r}',
            ('bodies', index, 'semi_b_px'),
        )
    opening = float(geometry.opening_deg_obs)
    latitude = float(value_or(body.sub_observer_lat_deg, 0.0))
    if abs(latitude - opening) > _PLANET_TOLERANCE:
        refuse(
            'sub_observer_lat_deg',
            f'has its pole on the ring pole, so sub_observer_lat_deg equals the opening '
            f'angle toward the observer, {opening!r}; got {latitude!r}',
            ('ring_system', 'geometry', 'opening_deg_obs'),
        )
    rotation = float(value_or(body.rotation_z, 0.0))
    wanted = (180.0 - float(value_or(geometry.node_deg, 0.0))) % 360.0
    if _angle_gap_deg(rotation, wanted) > _PLANET_TOLERANCE:
        refuse(
            'rotation_z',
            f'has its pole on the ring pole, so rotation_z is 180 minus the node angle, '
            f'{wanted!r} (modulo 360); got {rotation!r}',
            ('ring_system', 'geometry', 'node_deg'),
        )
