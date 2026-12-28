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

from dataclasses import dataclass
from typing import Annotated, Literal, cast

from pydantic import AfterValidator

from spindoctor.dataset import dataset_names
from spindoctor.schema import (
    SCHEMA_CONFIG,
    Bool,
    Float,
    Int,
    NonNeg,
    Positive,
    PositiveInt,
    RuleError,
    Str,
)
from spindoctor.schema.errors import RangeError
from spindoctor.sim.scene.declare import (
    EditorHint,
    IntWithin,
    declared_value,
    optional,
    required,
)
from spindoctor.sim.scene.fields import DEFAULT_BINNING, value_or
from spindoctor.sim.scene.idealized import (
    FrameReadout,
    IdealizedScene,
    IdealizedStar,
    frame_rad_per_px,
    ring_km_per_pixel,
)
from spindoctor.sim.scene.ring_drawn import check_drawn_orbits
from spindoctor.sim.scene.truth_artifacts import Artifacts
from spindoctor.sim.scene.truth_body import Body
from spindoctor.sim.scene.truth_detector import DetectorOverride, Noise
from spindoctor.sim.scene.truth_optics import Optics
from spindoctor.sim.scene.truth_ring import RingSystem, drawn_ring_system
from spindoctor.sim.scene.truth_sky import SkyCounts
from spindoctor.sim.shared.ring_projection import RingProjection, ring_planet_rotation_z_deg
from spindoctor.support.status_reason import NavStatusReason

__all__ = [
    'DEFAULT_COMPANION_DELTA_MAG',
    'FUSED_TECHNIQUE',
    'NOISE_SEED_MAX',
    'Expected',
    'ExpectedBand',
    'ExpectedOutlier',
    'ExpectedStatus',
    'ExpectedTechnique',
    'ExpectedTier',
    'ExpectedTolerance',
    'NoiseSeed',
    'RealDataset',
    'RealFrame',
    'Scene',
    'SpkError',
    'Star',
    'StarCompanion',
    'moved_ring_planet_rotation_z_deg',
    'scene_binning',
    'scene_readout',
]

#: The largest ``noise_seed``: the scene editor's control stops at the 32-bit limit.
NOISE_SEED_MAX = 2**31 - 1

#: A seed for the detector's per-frame noise.  The scene editor shows -1 for a scene
#: that leaves the key out, so a seed is never negative.
NoiseSeed = Annotated[Int, AfterValidator(IntWithin(0, NOISE_SEED_MAX))]


#: How much fainter a companion is than its star when the scene leaves it out, in magnitudes.
DEFAULT_COMPANION_DELTA_MAG = 0.0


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


def _real_dataset(value: str) -> str:
    """Return a dataset name that holds real frames, else raise the range error."""
    names = [name for name in dataset_names() if name != 'sim']
    if value not in names:
        raise RangeError(f'one of {", ".join(names)}')
    return value


#: The name of a dataset that holds real frames, which is any registered dataset but ``sim``.
RealDataset = Annotated[Str, AfterValidator(_real_dataset)]


@dataclass(frozen=True, kw_only=True)
class RealFrame:
    """The real frame of which a scene is the simulated twin.

    The two values are the ones taken by ``sd_offset``: the dataset's name and the image's
    name.  The loader reads the frame through the dataset's own observation class and
    replaces its pixels with the scene's drawing, and the navigator is given that frame.

    Parameters:
        dataset: The name of the dataset that holds the frame, such as ``coiss_saturn``.
        image: The frame's image name, such as ``N1497129020``.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    dataset: RealDataset = required(
        'truth', 'The name of the dataset that holds the real frame, such as ``coiss_saturn``.'
    )
    image: Str = required('truth', "The real frame's image name, such as ``N1497129020``.")

    def __post_init__(self) -> None:
        """Refuse an empty image name.

        Raises:
            RuleError: If the image name is empty.
        """
        if not self.image:
            raise RuleError('expected a non-empty string', at='image')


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

    The values are in pixels for an offset error, in sigmas for a band on the error
    measured in units of the reported covariance, and in degrees for a band on the
    camera-rotation error.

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


#: The key of ``expected.techniques`` that holds the fused answer's bands, beside the
#: entries named for the registered techniques.
FUSED_TECHNIQUE = 'fused'


@dataclass(frozen=True, kw_only=True)
class ExpectedTechnique:
    """The bands that check one technique's answer, or the fused answer.

    Parameters:
        tolerance: The tolerance on an accurate answer's error.
        known_error: The band around a known wrong answer's error.
        sigma_band: The band on the fused error in sigmas, for a scene above the limit
            for a known reason.
        rotation_band: The band on the fused camera-rotation error in degrees, for a
            scene that plants a roll the fit recovers only in part.
        outliers: The measured draws left out of ``tolerance`` or ``known_error``, each
            held to a band of its own.
        spurious: Whether the technique flags its known wrong answer spurious.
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
    rotation_band: ExpectedBand | None = optional(
        'test',
        'The band, in degrees, on the fused camera-rotation error, which is the absolute '
        'difference between the fitted rotation and the planted ``offset_rotation_deg``, '
        'for a scene whose fit recovers only part of its planted roll. It applies to the '
        '``fused`` entry.',
        when_absent='no rotation check',
    )
    outliers: tuple[ExpectedOutlier, ...] | None = optional(
        'test',
        'The measured draws whose error lies far from the rest for a known reason. The '
        '``tolerance`` or ``known_error`` beside them is measured over the other draws, '
        'and each outlier draw is held to its own band, so a fix shows as a change. It '
        'needs a ``tolerance`` or a ``known_error``.',
        when_absent='every measured draw sets the band',
    )
    spurious: Bool | None = optional(
        'test',
        'Whether the technique flags its answer spurious, for a technique whose known wrong '
        'answer the navigator refuses. It needs a ``known_error``, and the check then '
        'asserts the flag where it otherwise asserts that the answer is unflagged.',
        when_absent='the answer is unflagged',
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
        'threshold-adjacent one, which sets ``max_success_error_px`` instead. A '
        'threshold-adjacent block may set it to ``success`` to require a success at any tier.',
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
        'must have an offset error of at most this many pixels. It excludes ``status_reason``, '
        '``confidence_tier``, the known-error check, and any ``status`` other than '
        '``success``.',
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
                ``known_error``, a technique sets ``spurious`` without a ``known_error``,
                the ``fused`` entry sets ``spurious``,
                a ``sigma_band`` sits under a key other than
                ``fused``, a ``rotation_band`` sits under a key other than ``fused`` or beside a
                ``failed`` or ``conflicted`` status, a technique lists outlier draws without a
                ``tolerance`` or a ``known_error``, or the block mixes a threshold-adjacent
                check with a pinned outcome or lacks both.
        """
        for technique, entry in (self.techniques or {}).items():
            if entry.outliers and entry.tolerance is None and entry.known_error is None:
                raise RuleError(
                    f'technique {technique!r} lists outlier draws without a tolerance or '
                    'known_error measured over the other draws',
                    at=('techniques', technique, 'outliers'),
                    reads=('techniques',),
                )
            if entry.spurious is not None and entry.known_error is None:
                raise RuleError(
                    f'technique {technique!r} sets spurious without a known_error',
                    at=('techniques', technique, 'spurious'),
                    reads=('techniques',),
                )
            if entry.spurious is not None and technique == FUSED_TECHNIQUE:
                raise RuleError(
                    'the fused entry cannot set spurious because a fused result has no such '
                    'flag (set it on a technique)',
                    at=('techniques', technique, 'spurious'),
                    reads=('techniques',),
                )
            if entry.tolerance is not None and entry.known_error is not None:
                raise RuleError(
                    f'technique {technique!r} declares both tolerance and known_error '
                    '(one rule sets each check, so keep one)',
                    at=('techniques', technique),
                    reads=('techniques',),
                )
            if entry.sigma_band is not None and technique != FUSED_TECHNIQUE:
                raise RuleError(
                    f'technique {technique!r} declares a sigma_band, which belongs to the '
                    'fused entry alone',
                    at=('techniques', technique, 'sigma_band'),
                    reads=('techniques',),
                )
            if entry.rotation_band is not None and technique != 'fused':
                raise RuleError(
                    f'technique {technique!r} declares a rotation_band, a band of the '
                    'fused entry alone',
                    at=('techniques', technique, 'rotation_band'),
                    reads=('techniques',),
                )
        fused = (self.techniques or {}).get('fused')
        if (
            fused is not None
            and fused.rotation_band is not None
            and self.status in ('failed', 'conflicted')
        ):
            raise RuleError(
                f'status {self.status!r} yields no camera rotation, so the fused entry '
                'cannot hold a rotation_band (drop the band, or expect success)',
                at=('techniques', 'fused', 'rotation_band'),
                reads=('status', 'techniques'),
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
                if key == 'status' and self.status == 'success':
                    continue
                if getattr(self, key) is not None:
                    raise RuleError(
                        f'a threshold-adjacent block cannot pin {key}',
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
        real_frame: The real frame of which the scene is the simulated twin.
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
    real_frame: RealFrame | None = optional(
        'truth',
        'The real frame of which the scene is the simulated twin. The navigator reads that frame '
        "through its own observation class and is given the scene's drawing in place of its "
        'pixels.',
        when_absent='an ordinary simulated frame',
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
        """Refuse another format version, an outlier draw, a stray planet.

        The scene's own draw is checked against the band that leaves its outliers out.  It
        cannot be one of them.

        Raises:
            RuleError: If the scene is in another format version, an outlier draw uses
                the scene's own ``random_seed`` or the seed used by its detector noise,
                the ring planet breaks a rule of :func:`_check_ring_planet`, a scene that forces
                the orthographic projection has a navigable ring feature, or a body named
                TITAN is a polyhedral mesh.
        """
        super().__post_init__()
        self._refuse_own_draw_as_outlier()
        _check_ring_planet(self)
        _check_ring_projection(self)
        _check_titan_shape(self)
        self._check_drawn_populations()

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
                km_per_pixel=ring_km_per_pixel(self, scene_readout(self)),
                epoch=float(declared_value(self, 'ring_epoch')),
                time=value_or(self.time_tdb, 0.0),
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


def _check_titan_shape(scene: Scene) -> None:
    """Refuse a navigable body named TITAN that is drawn as a polyhedral mesh.

    The navigator's haze model takes Titan's radius, its center, and its sunward axis from
    oops, where every body is an ellipsoid. A mesh has no haze layer, so a mesh drawn
    as Titan would be navigated for a haze it lacks. The check reads each body's name as
    the navigator is given it, so a ``nav_override`` that renames a body to TITAN counts.

    Parameters:
        scene: The scene.

    Raises:
        RuleError: If a navigable body named TITAN, after its ``nav_override``, has
            ``shape_model`` ``polyhedral_mesh``.
    """
    for index, body in enumerate(scene.bodies or ()):
        name = _navigator_name(index, body)
        if name is None:
            continue
        if name.upper() == 'TITAN' and body.shape_model == 'polyhedral_mesh':
            raise RuleError(
                'is named TITAN, whose haze envelope extends from one radius. Titan is an '
                'ellipsoid. A polyhedral mesh has no haze',
                at=('bodies', index, 'shape_model'),
                reads=(
                    ('bodies', index, 'name'),
                    ('bodies', index, 'shape_model'),
                    ('bodies', index, 'nav_override', 'name'),
                ),
            )


def _navigator_name(index: int, body: Body) -> str | None:
    """A body's name as the navigator is given it.

    Parameters:
        index: The body's position in the scene's list.
        body: The body.

    Returns:
        None for a body withheld from the navigator, else its name after its
        ``nav_override``.
    """
    if body.navigable is False:
        return None
    override = body.nav_override
    if override is not None and override.name is not None:
        return override.name
    return body.name_at(index)


def _check_navigator_planet(index: int, body: Body, planet: str) -> None:
    """Refuse a ring planet withheld from the navigator under that name.

    The navigator's ring plane belongs to the planet it is given.  A planet that is withheld
    or renamed by its ``nav_override`` leaves a navigable ring feature without a model.

    Parameters:
        index: The planet's position in the scene's list.
        body: The planet, as the scene draws it.
        planet: The ring system's planet name.

    Raises:
        RuleError: If the planet is withheld from the navigator, or its name after its
            ``nav_override`` is not the ring planet's name.
    """
    at_planet = ('ring_system', 'planet')
    name = _navigator_name(index, body)
    if name is None:
        raise RuleError(
            'the ring planet is given to the navigator, so navigable is not false: a navigable '
            'ring feature has no ring model without it',
            at=('bodies', index, 'navigable'),
            reads=(at_planet, ('ring_system', 'features'), ('bodies', index, 'navigable')),
        )
    if name.upper() != planet.upper():
        raise RuleError(
            f'the ring planet is named {planet!r} for the navigator too, so nav_override.name '
            f'does not rename it; got {name!r}',
            at=('bodies', index, 'nav_override', 'name'),
            reads=(at_planet, ('bodies', index, 'name')),
        )


def _check_ring_projection(scene: Scene) -> None:
    """Refuse navigable ring features in a scene that forces the orthographic projection.

    The navigator's ring plane is the one of a pinhole camera.  A scene that forces
    ``camera_projection`` to ``orthographic`` draws its rings in ring-plane pixels, which that
    plane cannot reproduce.  The automatic rule picks orthographic only where the two differ
    negligibly, so it needs no such refusal.

    Parameters:
        scene: The scene.

    Raises:
        RuleError: If ``camera_projection`` is ``orthographic`` and a ring feature is navigable.
    """
    ring_system = scene.ring_system
    if ring_system is None or scene.camera_projection != 'orthographic':
        return
    if any(feature.navigable is True for feature in ring_system.features or ()):
        raise RuleError(
            'must not be orthographic while a ring feature is navigable: the navigator predicts '
            "the rings in a pinhole camera's perspective, which an orthographic drawing does "
            'not match. Leave it automatic or set perspective',
            at=('camera_projection',),
            reads=(('ring_system', 'features'),),
        )


def _check_ring_planet(scene: Scene) -> None:
    """Refuse a ring system without a planet, and a planet that does not sit where it puts it.

    The planet's shadow on the rings and the rings' shadow on the planet are cast in the
    ring frame, around the ring system's center.  The ring system's planet is therefore an
    ellipsoid body at that center and range, with a circular equator (``semi_c_km`` equal
    to ``semi_b_km``) and its pole on the ring pole.  Two keys put the pole there.  The
    sub-observer latitude equals the opening angle toward the observer.  The in-plane
    rotation ``rotation_z`` is 180 degrees minus the node angle in an orthographic drawing
    and for a center on the optical axis.  A perspective drawing of a center off the axis
    takes the rotation given by
    :func:`~spindoctor.sim.shared.ring_projection.ring_planet_rotation_z_deg`.

    Parameters:
        scene: The scene.

    Raises:
        RuleError: If a ring system leaves out its planet, or its planet is not
            one of the scene's bodies, breaks one of these conditions, differs from
            ``closest_planet``, or, with a navigable ring feature, is not given to the
            navigator under that name.
    """
    ring_system = scene.ring_system
    if ring_system is None:
        return
    if ring_system.planet is None:
        raise RuleError(
            'is required: a ring system circles a planet, and the production ring model reads '
            'the planet and the range through the observation',
            at=('ring_system', 'planet'),
            reads=(('ring_system', 'features'),),
        )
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
    at_planet = ('ring_system', 'planet')
    if scene.closest_planet is not None and scene.closest_planet.upper() != name:
        raise RuleError(
            f'must be the ring planet, {ring_system.planet!r}, or be left out; got '
            f'{scene.closest_planet!r}',
            at=('closest_planet',),
            reads=(at_planet, ('closest_planet',)),
        )
    index = named[0]
    body = (scene.bodies or ())[index]
    geometry = ring_system.geometry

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
    if any(feature.navigable is True for feature in ring_system.features or ()):
        _check_navigator_planet(index, body, ring_system.planet)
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
    if body.range_km != ring_system.range_km:
        refuse(
            'range_km',
            f'stands at the ring system range_km, {ring_system.range_km!r}; got {body.range_km!r}',
            ('ring_system', 'range_km'),
        )
    _, semi_b, semi_c = body.semi_axes_km()
    if abs(semi_c - semi_b) > _PLANET_TOLERANCE * semi_b:
        refuse(
            'semi_c_km',
            f'has a circular equator, so semi_c_km equals semi_b_km ({semi_b!r}); got {semi_c!r}',
            ('bodies', index, 'semi_b_km'),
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
    if float(value_or(body.sub_observer_lon_deg, 0.0)) != 0.0:
        refuse(
            'sub_observer_lon_deg',
            'has a circular equator whose frame the ring plane sets, so sub_observer_lon_deg '
            f'is 0; got {body.sub_observer_lon_deg!r}',
            ('bodies', index, 'semi_b_km'),
        )
    rotation = float(value_or(body.rotation_z, 0.0))
    orthographic, perspective = _ring_planet_rotations_deg(scene, ring_center)
    mode = value_or(scene.camera_projection, 'auto')
    # Off the optical axis, the two drawings turn the pole differently.  A scene whose
    # camera projection is automatic may be drawn either way, so it accepts either
    # rotation.
    accepted = {'orthographic': [orthographic], 'perspective': [perspective]}.get(
        mode, [orthographic, perspective]
    )
    if all(_angle_gap_deg(rotation, wanted) > _PLANET_TOLERANCE for wanted in accepted):
        if _angle_gap_deg(orthographic, perspective) <= _PLANET_TOLERANCE or mode == 'orthographic':
            wanted_text = f'180 minus the node angle, {orthographic!r}'
        elif mode == 'perspective':
            wanted_text = f'{perspective!r}, the turn that puts the pole on the ring pole'
        else:
            wanted_text = (
                f'180 minus the node angle, {orthographic!r}, in an orthographic drawing, or '
                f'{perspective!r} in a perspective one'
            )
        refuse(
            'rotation_z',
            f'has its pole on the ring pole, so rotation_z is {wanted_text} (modulo 360); '
            f'got {rotation!r}',
            ('ring_system', 'geometry', 'node_deg'),
        )


def _ring_planet_rotations_deg(scene: Scene, center_vu: tuple[float, float]) -> tuple[float, float]:
    """The ``rotation_z`` that puts the ring planet's pole on the ring pole, in each drawing.

    Parameters:
        scene: The scene, which has a ring system.
        center_vu: The ring system's center, in pixels.

    Returns:
        The rotation in an orthographic drawing, 180 degrees minus the node angle, and in a
        perspective one, from
        :func:`~spindoctor.sim.shared.ring_projection.ring_planet_rotation_z_deg`.
    """
    geometry = cast(RingSystem, scene.ring_system).geometry
    node = float(value_or(geometry.node_deg, 0.0))
    projection = RingProjection(
        float(geometry.opening_deg_obs),
        node,
        distance=1.0 / frame_rad_per_px(scene, scene_readout(scene)),
        axis_dv=center_vu[0] - scene.size_v / 2.0,
        axis_du=center_vu[1] - scene.size_u / 2.0,
    )
    return (180.0 - node) % 360.0, ring_planet_rotation_z_deg(projection)


def moved_ring_planet_rotation_z_deg(
    scene: Scene, planet: int, center_vu: tuple[float, float]
) -> float:
    """The ring planet's ``rotation_z`` once its ring system is moved to another center.

    The orthographic rotation does not depend on the center.  The perspective one does,
    and is taken at the moved center.  A perspective scene takes it.  An automatic scene
    takes it when the planet held the perspective rotation and not the orthographic one
    before the move.  Otherwise the planet keeps its rotation, which the scene accepts at
    any center.

    Parameters:
        scene: The valid scene before the move.
        planet: The index of the ring planet among the bodies.
        center_vu: The ring system's center after the move, in pixels.

    Returns:
        The rotation, in degrees.
    """
    rotation = float(value_or((scene.bodies or ())[planet].rotation_z, 0.0))
    frame_shape = (scene.size_v, scene.size_u)
    old_center = cast(RingSystem, scene.ring_system).geometry.center_vu(frame_shape)
    orthographic, perspective = _ring_planet_rotations_deg(scene, old_center)
    mode = value_or(scene.camera_projection, 'auto')
    held_perspective = (
        _angle_gap_deg(rotation, perspective) <= _PLANET_TOLERANCE
        and _angle_gap_deg(rotation, orthographic) > _PLANET_TOLERANCE
    )
    if mode == 'perspective' or (mode == 'auto' and held_perspective):
        return _ring_planet_rotations_deg(scene, center_vu)[1]
    return rotation


def scene_binning(scene: Scene) -> int:
    """The scene's readout binning.

    Parameters:
        scene: The typed scene.

    Returns:
        The stated ``detector.binning``, else the unbinned readout.
    """
    if scene.detector is None or scene.detector.binning is None:
        return DEFAULT_BINNING
    return int(scene.detector.binning)


def scene_readout(scene: Scene) -> FrameReadout:
    """The scene's readout binning and plate scale override.

    Parameters:
        scene: The typed scene.

    Returns:
        The stated ``detector.binning`` and ``detector.sky_pixel_scale_arcsec``, each
        left at its default when the scene leaves it out.
    """
    detector = scene.detector
    return FrameReadout(
        scene_binning(scene), None if detector is None else detector.sky_pixel_scale_arcsec
    )
