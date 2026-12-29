"""The FOM 1 sky pairing of the realism match.

A frame's sky patches are the darkest quarter of its uniform patches whose noise sigma
is positive.  :func:`pair_sky` keeps, for each frame pair, the patches that lie on dark
sky in both the real and the matched frame, so that the pooled sky statistics compare
sky noise with sky noise.  The runner (:mod:`util.sim_realism.sim_realism`) calls it
once per pair before it pools the frames.

A frame downlinked through a companding table has code steps of several DN at the sky's
level, which can exceed its noise.  The estimator reads the noise before rounding, but a
calibrated, flat-fielded frame no longer sits on the table's levels, so a tile that
straddles two codes reads the step's own spread.  :class:`CodeStepModel` keeps a sky
tile only where the step at the tile's level is small against the noise the estimator is
meant to measure.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any

import numpy as np
from util.sim_realism.noise import SkyPatch, dark_sky_patches, noisy_patches
from util.sim_realism.sim_realism_support import (
    FrameSamples,
    add_sky_samples,
    median_patch_sigma,
    reported_sky_level,
)

from spindoctor.sim.instruments.resolvers import (
    resolve_calibrated_sky_if,
    resolve_dark_sky_ceiling_if,
    resolve_data_units,
)
from spindoctor.sim.render.detector.exposure import readout_dark_profile
from spindoctor.sim.render.detector.params import CalibrationMap, calibration_map
from spindoctor.sim.render.settings import resolve_render_settings
from spindoctor.sim.scene.validate import parse_scene
from spindoctor.support.types import NDArrayFloatType

if TYPE_CHECKING:
    from util.sim_realism.sim_realism import FrameRecord

__all__ = [
    'MAX_ROUNDING_INFLATION',
    'CodeStepModel',
    'SkyPair',
    'SkyPairStatus',
    'code_step_model',
    'pair_sky',
    'twins_have_sky',
]


class SkyPairStatus(StrEnum):
    """What became of one frame pair's FOM 1 sky patches.

    A frame's sky patches are the darkest quarter of its uniform patches whose noise
    sigma is positive.  The statuses are:

    - ``COMPARED``: both frames kept dark-sky patches, and those patches entered the
      pooled sky statistics.
    - ``DROPPED``: neither frame added any patches.  Either a frame didn't keep any
      dark-sky patch, or the matched frame has no sky patches while other matched
      frames of the instrument have some.
    - ``NOT_JUDGED``: the instrument doesn't have a dark-sky ceiling, so every patch
      of both frames entered the pools.  Its products are raw DN, or its entry
      doesn't set a ceiling.
    - ``LOSSY_COMPRESSION``: the real frame was downlinked with lossy compression, which
      leaves block artifacts in its sky that the simulator does not draw, so neither
      frame added any patches.
    - ``NO_REAL_SKY``: the real frame has no sky patches, so neither frame added
      any.
    - ``NO_SIM_SKY``: no matched frame of the instrument has sky patches.  The real
      frame's dark-sky patches entered the real pool alone.  On an instrument
      that doesn't set a ceiling, all of its sky patches did.
    - ``QUANTIZATION_LIMITED``: the frame went through a companding table, and one of
      the two frames has sky patches but none on a level where the table's code step is
      small against the noise (:class:`CodeStepModel`).  Neither frame added any
      patches.  The pair records the median step and noise.
    """

    COMPARED = 'compared'
    DROPPED = 'dropped'
    NOT_JUDGED = 'not_judged'
    LOSSY_COMPRESSION = 'lossy_compression'
    NO_REAL_SKY = 'no_real_sky'
    NO_SIM_SKY = 'no_sim_sky'
    QUANTIZATION_LIMITED = 'quantization_limited'


TABLE_LEVEL_EXCLUDED_REASON = (
    'The level of a table frame comes only from patches that survive the uniformity '
    'test.  On a frame downlinked through the 12-to-8-bit table those patches lie where '
    'the sky spans a code boundary, that is, in content-bright fields carrying scattered '
    "light that the simulated twins do not draw.  The frame's sky noise is compared."
)


@dataclass(frozen=True)
class SkyPair:
    """How one real frame's FOM 1 sky patches compared with its matched frame's.

    Parameters:
        image_id: The real frame's image_id.
        quantization: The real frame's downlink quantization (``'sqrt_lut'`` for a
            frame downlinked through a companding table), else None.
        status: What became of the pair's sky patches.
        real_level: The median of the means of the real frame's kept patches, in
            native units.  If the frame didn't keep any, it is the median over all
            its sky patches.  It is NaN if the frame has no sky patches.
        sim_level: The same for the matched frame.
        n_real_patches: The number of the real frame's sky patches.
        n_sim_patches: The number of the matched frame's sky patches.
        n_real_kept: The number of real sky patches kept: those at or below the
            dark-sky ceiling, or all of them if the instrument doesn't set one.  It
            is 0 when the pair is dropped because its matched frame has no sky
            patches.
        n_sim_kept: The number of the matched frame's sky patches kept, counted the
            same way.  It is 0 when either frame has no sky patches.
        real_sigma: The median noise sigma of the real patches that entered the
            pool, NaN when none did.
        sim_sigma: The same for the matched frame.
        real_step_dn: The median decoded code step, in DN, at the levels of the real
            frame's sky patches.  NaN unless the frame went through a companding table.
        sim_step_dn: The same for the matched frame.
        noise_dn: The median noise before rounding, in DN, that the matched scene's
            detector gives at the levels of the real frame's sky patches.  NaN unless
            the frame went through a companding table.
        level_excluded_reason: Why the pair's sky levels are left out of the comparison
            (:data:`TABLE_LEVEL_EXCLUDED_REASON` for a table frame), else None.  Both
            levels are then NaN and the patches' levels stay out of the pooled sky
            level.
        bias_dn: The bias stated by the matched scene, in raw DN, or None when it takes
            its camera's bias.  A vidicon frame's bias is its raw dark level.
        calibrated_sky_dn: The calibrated sky level stated by the matched scene, in raw DN,
            or None when the scene leaves the level to the camera's draw.  It is the real
            frame's far-sky level.
    """

    image_id: str
    quantization: str | None
    status: SkyPairStatus
    real_level: float
    sim_level: float
    n_real_patches: int
    n_sim_patches: int
    n_real_kept: int
    n_sim_kept: int
    real_sigma: float
    sim_sigma: float
    real_step_dn: float = float('nan')
    sim_step_dn: float = float('nan')
    noise_dn: float = float('nan')
    level_excluded_reason: str | None = None
    bias_dn: float | None = None
    calibrated_sky_dn: float | None = None

    @property
    def compared(self) -> bool:
        """Whether both frames kept dark-sky patches."""
        return self.status is SkyPairStatus.COMPARED

    @property
    def real_added(self) -> bool:
        """Whether the real frame added sky samples to the pool."""
        return self.status in (
            SkyPairStatus.COMPARED,
            SkyPairStatus.NOT_JUDGED,
            SkyPairStatus.NO_SIM_SKY,
        )

    @property
    def sim_added(self) -> bool:
        """Whether the matched frame added sky samples to the pool."""
        return self.status in (SkyPairStatus.COMPARED, SkyPairStatus.NOT_JUDGED)

    @property
    def sigma_ratio(self) -> float:
        """The sim-to-real ratio of median sky sigma, NaN unless both added samples."""
        if not (np.isfinite(self.sim_sigma) and np.isfinite(self.real_sigma)):
            return float('nan')
        if self.real_sigma <= 0.0:
            return float('nan')
        return self.sim_sigma / self.real_sigma


#: The largest rise, as a fraction, in a tile's read sigma that the code step may cause.
#: This is a modeling heuristic, not a bound on the noise estimator, which reads a
#: horizontal-difference median absolute deviation, or a lattice fit for a quantized
#: patch of low noise or clipping, and not a variance.  The model takes
#: a tile whose level sits on a code boundary, with pixels split between two codes one
#: step apart, to spread by step / 2.  Against the pre-rounding noise ``sigma`` that
#: reads ``sqrt(sigma**2 + step**2 / 4)``.  A rise of at most this fraction ``f`` allows
#: a step of ``2 * sigma * sqrt((1 + f)**2 - 1)``, which is 1.5 sigma at 0.25, or
#: step / sqrt(12) of 0.43 sigma.  The estimator's own rise can exceed ``f`` at that
#: step, so the rule screens out tiles the step dominates and does not guarantee the
#: noise ratio from the tiles it keeps.
MAX_ROUNDING_INFLATION = 0.25


@dataclass(frozen=True)
class CodeStepModel:
    """The code step and the pre-rounding noise at a calibrated frame's levels.

    The model comes from the matched scene's detector, so it holds for the real frame
    and its twin alike: both are calibrated with the same exposure, gain, and filter.
    A patch's I/F level maps back to DN, where the downlink table's decoded levels give
    the step that brackets it, and the read noise plus the shot noise of the level give
    the noise before rounding.  The calibration residual is left out, since the chain
    adds it after the rounding.

    Parameters:
        calibration: The scene's map between DN and I/F.
        levels: The table's decoded DN levels, in increasing order.
        bias_dn: The scene's bias pedestal, in DN.
        gain_e_per_dn: The scene's gain, in electrons per DN.
        read_noise_e: The scene's read noise, in electrons.
        poisson: Whether the scene applies shot noise.
        readout_dark_dn: The readout dark of each frame line, in DN, or None when the
            scene's calibration leaves no readout dark to remove.  The chain rounds
            the frame with this pedestal in it and the calibration removes it line by
            line, so a patch's level at the rounding is its calibrated level plus the
            pedestal of its lines.
    """

    calibration: CalibrationMap
    levels: NDArrayFloatType
    bias_dn: float
    gain_e_per_dn: float
    read_noise_e: float
    poisson: bool
    readout_dark_dn: NDArrayFloatType | None = None

    def level_dn(self, patch: SkyPatch) -> float:
        """The patch's mean level in DN at the rounding, over its lines and columns."""
        columns = slice(patch.u0, patch.u0 + patch.size)
        dn = self.calibration.to_dn(np.full(patch.size, patch.mean), columns=columns)
        level = float(np.mean(dn))
        if self.readout_dark_dn is not None:
            level += float(np.mean(self.readout_dark_dn[patch.v0 : patch.v0 + patch.size]))
        return level

    def step_dn(self, patch: SkyPatch) -> float:
        """The gap between the two decoded levels that bracket the patch's level."""
        level = self.level_dn(patch)
        upper = int(np.clip(np.searchsorted(self.levels, level), 1, self.levels.size - 1))
        return float(self.levels[upper] - self.levels[upper - 1])

    def noise_dn(self, patch: SkyPatch) -> float:
        """The noise before rounding, in DN, at the patch's level."""
        signal_e = max(self.level_dn(patch) - self.bias_dn, 0.0) * self.gain_e_per_dn
        variance_e = self.read_noise_e**2 + (signal_e if self.poisson else 0.0)
        return math.sqrt(variance_e) / self.gain_e_per_dn

    def allows(self, patch: SkyPatch) -> bool:
        """Whether the step at the patch's level is small against its noise."""
        limit = 2.0 * math.sqrt((1.0 + MAX_ROUNDING_INFLATION) ** 2 - 1.0)
        return self.step_dn(patch) <= limit * self.noise_dn(patch)

    def median_step_dn(self, patches: list[SkyPatch]) -> float:
        """The median step over ``patches``, NaN for none."""
        return float(np.median([self.step_dn(p) for p in patches])) if patches else float('nan')

    def median_noise_dn(self, patches: list[SkyPatch]) -> float:
        """The median pre-rounding noise over ``patches``, NaN for none."""
        return float(np.median([self.noise_dn(p) for p in patches])) if patches else float('nan')


def code_step_model(scene: dict[str, Any]) -> CodeStepModel | None:
    """The code step model of a matched scene, or None when its frame has no table.

    Parameters:
        scene: The matched scene's parameters.

    Returns:
        The model, or None when the scene's quantization is not ``sqrt_lut`` or its
        frame stays in DN.
    """
    dp = resolve_render_settings(parse_scene(scene)).detector
    calibration = calibration_map(dp, size_u=int(scene['size_u']))
    if dp.quantization != 'sqrt_lut' or calibration is None or dp.sqrt_lut is None:
        return None
    # The calibration removes the readout dark of a CCD frame line by line (see
    # _apply_calibration_inverse in the detector chain), after the rounding.
    readout_dark = dp.detector_modes.get('readout_dark')
    readout_dark_dn = None
    if dp.detector_model == 'ccd' and readout_dark is not None:
        readout_dark_dn = (
            readout_dark_profile(
                int(scene['size_v']),
                amplitude=float(readout_dark['amplitude'] or 0.0),
                nonlinear=float(readout_dark['nonlinear']),
                binning=dp.binning,
            )
            / dp.gain_e_per_dn
        )
    return CodeStepModel(
        calibration=calibration,
        levels=dp.sqrt_lut.levels(),
        bias_dn=dp.bias_dn,
        gain_e_per_dn=dp.gain_e_per_dn,
        read_noise_e=dp.read_noise_e,
        poisson=dp.poisson,
        readout_dark_dn=readout_dark_dn,
    )


def _sky_patches(frame: FrameSamples) -> list[SkyPatch]:
    """A frame's sky patches whose noise sigma is positive."""
    return noisy_patches(frame.sky.patches) if frame.sky is not None else []


def twins_have_sky(sims: list[FrameSamples]) -> bool:
    """Whether any of an instrument's matched frames has sky patches.

    Parameters:
        sims: The instrument's matched frames' samples.

    Returns:
        True when at least one matched frame has a sky patch whose noise sigma is
        positive.
    """
    return any(_sky_patches(sim) for sim in sims)


def _dark_sky_ceiling_level(instrument: str) -> float | None:
    """The highest mean a dark-sky patch may have on ``instrument``, or None.

    The level is the calibrated sky residual plus the instrument's dark-sky ceiling.
    It is None on a raw-DN instrument, and on a calibrated one whose entry doesn't set
    a ceiling.
    """
    if resolve_data_units(instrument) != 'calibrated_if':
        return None
    ceiling = resolve_dark_sky_ceiling_if(instrument)
    if ceiling is None:
        return None
    return resolve_calibrated_sky_if(instrument) + ceiling


def pair_sky(
    record: FrameRecord,
    real: FrameSamples,
    sim: FrameSamples,
    *,
    twins_with_sky: bool,
    code_steps: CodeStepModel | None = None,
) -> SkyPair:
    """Add one frame pair's FOM 1 sky samples from the patches that lie on dark sky.

    A lossy-compressed real frame is left out: its sky carries block artifacts that the
    simulator does not draw, so neither frame adds samples.  A frame's sky patches are
    the darkest quarter of its uniform patches whose noise sigma is positive.  The sigma
    of a constant tile, such as zero-filled missing data, can't be measured, so such a
    tile never becomes a patch.  On a frame
    filled with rings or a body, the sky patches lie on that content.  Comparing
    them with the other frame's dark sky would set signal-dependent noise against
    sky noise.  So on an instrument that sets a dark-sky ceiling, a patch of either
    frame counts only when its mean is at most the calibrated sky residual plus that
    ceiling.  The pair adds sky samples only when both frames keep at least one
    patch.  On an instrument without a ceiling, every patch is added.

    On a frame downlinked through a companding table, a patch also has to lie where the
    table's code step is small against the noise (:class:`CodeStepModel`).  The test
    runs on the patches of both frames.  If either frame has sky patches and none of
    them passes, the pair is quantization-limited and neither frame adds samples.
    The levels of a table frame's patches stay out of the pooled sky level and out of
    the pair's reported levels, for the reason in :data:`TABLE_LEVEL_EXCLUDED_REASON`.
    Its noise and spectrum are compared.

    Parameters:
        record: The real frame's record.
        real: The real frame's samples.  The sky samples that enter the pool are
            added to it.
        sim: The matched frame's samples, which are handled the same way.
        twins_with_sky: Whether any matched frame of the instrument has sky
            patches.  If none has, the real frame's dark-sky patches are added
            alone, or all its sky patches if the instrument doesn't set a ceiling.
            If some have, a pair whose matched frame has no sky patches is dropped.
        code_steps: The code step model of the matched scene when the frame went
            through a companding table, else None.

    Returns:
        The pair's sky comparison.
    """
    all_real = _sky_patches(real)
    all_sim = _sky_patches(sim)
    real_patches = all_real
    sim_patches = all_sim
    limited = False
    if code_steps is not None:
        real_patches = [p for p in all_real if code_steps.allows(p)]
        sim_patches = [p for p in all_sim if code_steps.allows(p)]
        limited = bool((all_real and not real_patches) or (all_sim and not sim_patches))
    ceiling_level = _dark_sky_ceiling_level(record.instrument)
    real_kept: list[SkyPatch] = []
    sim_kept: list[SkyPatch] = []
    added_real: list[SkyPatch] = []
    added_sim: list[SkyPatch] = []
    if record.lossy_compression:
        status = SkyPairStatus.LOSSY_COMPRESSION
    elif limited:
        status = SkyPairStatus.QUANTIZATION_LIMITED
    elif not real_patches:
        status = SkyPairStatus.NO_REAL_SKY
    elif not sim_patches and not twins_with_sky:
        # No matched frame of the instrument has sky, so the real frame's sky is
        # recorded alone.  Where a ceiling is set, it still has to lie on dark sky.
        real_kept = (
            real_patches if ceiling_level is None else dark_sky_patches(real_patches, ceiling_level)
        )
        if real_kept:
            status = SkyPairStatus.NO_SIM_SKY
            added_real = real_kept
        else:
            status = SkyPairStatus.DROPPED
    elif not sim_patches:
        status = SkyPairStatus.DROPPED
    elif ceiling_level is None:
        # A raw-DN frame's zero point is its bias pedestal.  The real product may
        # have had the pedestal removed, while the matched frame keeps the
        # simulator's, so the two levels can't be compared.  A calibrated camera
        # whose entry doesn't set a ceiling is handled the same way.
        status = SkyPairStatus.NOT_JUDGED
        real_kept = added_real = real_patches
        sim_kept = added_sim = sim_patches
    else:
        # Both frames are tested by level alone.  The reference is the calibrated
        # sky residual, the level at which the simulator draws empty sky.  A noise
        # sigma in the test would make the selection depend on the quantity being
        # compared.  A tolerance scaled by the matched frame's sigma shrinks when
        # the matched frame is too quiet, and one scaled by the real frame's sigma
        # grows on content.  The instrument config holds the ceiling and the
        # measurements behind it.
        real_kept = dark_sky_patches(real_patches, ceiling_level)
        sim_kept = dark_sky_patches(sim_patches, ceiling_level)
        if real_kept and sim_kept:
            status = SkyPairStatus.COMPARED
            added_real = real_kept
            added_sim = sim_kept
        else:
            status = SkyPairStatus.DROPPED
    level_excluded = code_steps is not None

    def on_dark_sky(patch: SkyPatch) -> bool:
        """Whether a tile's cell passes the ceiling and the code step test of this pair."""
        return (ceiling_level is None or patch.mean <= ceiling_level) and (
            code_steps is None or code_steps.allows(patch)
        )

    add_sky_samples(real, added_real, with_level=not level_excluded, eligible=on_dark_sky)
    add_sky_samples(sim, added_sim, with_level=not level_excluded, eligible=on_dark_sky)
    nan = float('nan')
    return SkyPair(
        image_id=record.image_id,
        quantization=record.quantization,
        status=status,
        real_level=nan if level_excluded else reported_sky_level(real_kept, all_real),
        sim_level=nan if level_excluded else reported_sky_level(sim_kept, all_sim),
        n_real_patches=len(all_real),
        n_sim_patches=len(all_sim),
        n_real_kept=len(real_kept),
        n_sim_kept=len(sim_kept),
        real_sigma=median_patch_sigma(added_real),
        sim_sigma=median_patch_sigma(added_sim),
        real_step_dn=nan if code_steps is None else code_steps.median_step_dn(all_real),
        sim_step_dn=nan if code_steps is None else code_steps.median_step_dn(all_sim),
        noise_dn=nan if code_steps is None else code_steps.median_noise_dn(all_real),
        level_excluded_reason=TABLE_LEVEL_EXCLUDED_REASON if level_excluded else None,
        bias_dn=record.bias_dn,
        calibrated_sky_dn=record.calibrated_sky_dn,
    )
