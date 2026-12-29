"""Tests of the realism-match runner's scenes, twin stars, sky pairing, and summary.

The tests render simulated frames and need no holdings, SPICE, or catalogs.  CI does
not run the file.
"""

from __future__ import annotations

import math
import runpy
import sys
import warnings
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from tests.spindoctor.inst.conftest import VicarLabelStandIn
from util.sim_realism import sim_realism, sim_realism_report
from util.sim_realism.noise import SkyPatch
from util.sim_realism.sim_realism import (
    INSTRUMENT_FOR,
    FrameRecord,
    InstrumentComparison,
    _aggregate,
    _border_marker,
    _frame_samples_real,
    discover_cohort,
    pool_frame_pairs,
    twin_saturation_level,
)
from util.sim_realism.sim_realism_frames_cassini import cassini_frame_settings
from util.sim_realism.sim_realism_limb_peak import (
    LIMB_PEAK_KIND_PREFIX,
    LimbSelection,
    matched_orientation,
    matched_silhouette_offsets,
)
from util.sim_realism.sim_realism_scenes import matched_scene
from util.sim_realism.sim_realism_sky import (
    TABLE_LEVEL_EXCLUDED_REASON,
    CodeStepModel,
    SkyPairStatus,
    _dark_sky_ceiling_level,
    code_step_model,
    pair_sky,
)
from util.sim_realism.sim_realism_support import (
    FrameSamples,
    FrameSky,
    add_sky_samples,
    diagnostic_rows,
    extract_feature_samples,
    extract_pixel_samples,
    prepare_frame_features,
    twin_body_model,
)
from util.sim_realism.sim_realism_twin_stars import twin_star_entries

from spindoctor.config import DEFAULT_CONFIG
from spindoctor.obs.obs_inst_sim import ObsSim
from spindoctor.sim.instruments.resolvers import (
    resolve_calibrated_sky_if,
    resolve_native_frame_size_px,
)
from spindoctor.sim.render.detector.params import CalibrationMap
from spindoctor.sim.scene.fields import MESH_UNSUPPORTED_KEYS, default_limb_roughness_rms
from spindoctor.sim.scene.idealized import frame_rad_per_px
from spindoctor.sim.scene.truth import scene_readout
from spindoctor.sim.scene.validate import parse_scene, validate_sim_params

_ALL_CLASSES = (
    'star_dominated',
    'one_bright_star_no_body',
    'two_bright_stars_no_body',
    'body_full_fov',
    'high_phase_terminator',
    'ring_only_flat',
    'ring_only_curved',
    'ring_plus_body',
    'negative_cases',
    'scattered_light',
)


_NAC_FULL = (1024, 1024)

# A star twin's catalog stars, as the real side builds them.
_STARS: list[dict[str, Any]] = [
    {'name': 'UCAC4-1', 'v': 300.0, 'u': 400.0, 'vmag': 6.5},
    {'name': 'UCAC4-2', 'v': 650.0, 'u': 120.0, 'vmag': 7.2},
    {'name': 'UCAC4-3', 'v': 820.0, 'u': 700.0, 'vmag': 8.0},
]


def _full_frame(instrument: str) -> tuple[int, int]:
    """A full unbinned frame's shape for ``instrument``: its native size on a side."""
    size = resolve_native_frame_size_px(instrument)
    assert size is not None, f'{instrument} states no native_frame_size_px'
    return (size, size)


def test_the_cohort_holds_every_voyager_camera_and_no_titan_frame() -> None:
    """Each Voyager camera has a cohort, and the Voyager 1 Titan frame is not in any of them."""
    cohort = discover_cohort()
    assert {'vgiss_1_nac', 'vgiss_1_wac', 'vgiss_2_nac', 'vgiss_2_wac'} <= set(cohort)
    assert 'C3487016_GEOMED' not in {s.image_id for group in cohort.values() for s in group}


@pytest.mark.parametrize('instrument', sorted(set(INSTRUMENT_FOR.values())))
def test_matched_scenes_validate_per_instrument(instrument: str) -> None:
    """Every scene class builds a schema-valid scene for every instrument."""
    for scene_class in _ALL_CLASSES:
        scene = matched_scene(
            f'TEST_{scene_class}',
            scene_class,
            instrument,
            0.68,
            size_vu=_full_frame(instrument),
            stars=_STARS,
        )
        validate_sim_params(scene)


def test_a_measured_moon_gets_its_limb_roughness() -> None:
    """A matched Enceladus limb takes Enceladus's published roughness."""
    scene = matched_scene(
        'N1', 'body_full_fov', 'coiss_calib_nac', 0.1, size_vu=(1024, 1024), body_name='ENCELADUS'
    )
    assert scene['bodies'][0]['limb_roughness_rms'] == default_limb_roughness_rms('ENCELADUS')


def test_an_irregular_moon_keeps_a_sharp_limb_and_a_valid_scene() -> None:
    """Phoebe is an irregular body, drawn as a mesh, so its matched scene leaves the key out."""
    scene = matched_scene(
        'N1', 'body_full_fov', 'coiss_calib_nac', 0.1, size_vu=(1024, 1024), body_name='PHOEBE'
    )
    validate_sim_params(scene)
    assert 'limb_roughness_rms' not in scene['bodies'][0]


def test_an_unmeasured_moon_keeps_a_sharp_limb() -> None:
    """A matched body without a measured roughness leaves the key out."""
    scene = matched_scene(
        'N1', 'body_full_fov', 'coiss_calib_nac', 0.1, size_vu=(1024, 1024), body_name='HYPERION'
    )
    assert 'limb_roughness_rms' not in scene['bodies'][0]


def test_a_binned_cohort_frame_renders_through_its_readout_mode() -> None:
    """A 256 px LORRI frame is a 4x4 full frame: the scene selects that mode at that size."""
    scene = matched_scene('L1', 'star_dominated', 'nhlorri', 1.0, size_vu=(256, 256), stars=[])
    assert scene['detector']['binning'] == 4
    assert (scene['size_v'], scene['size_u']) == (256, 256)


@dataclass
class _FakeStar:
    """A navigator catalog star record carrying the fields a twin's star list reads."""

    v: float
    u: float
    vmag: float | None = 9.0
    conflicts: str = ''
    unique_number: int | None = 7
    catalog_name: str = 'ucac4'
    spectral_class: str | None = 'G2'


def _entries(stars: list[_FakeStar], offset_vu: tuple[float, float] = (0.0, 0.0)) -> list[Any]:
    """The twin entries of ``stars`` in a 1024-pixel frame."""
    return twin_star_entries(stars, offset_vu=offset_vu, size_vu=_NAC_FULL)


def test_a_twin_star_sits_at_its_prediction_moved_by_the_verified_offset() -> None:
    """A star predicted at (v, u) appears at (v + dv, u + du)."""
    (entry,) = _entries([_FakeStar(v=100.0, u=200.0)], offset_vu=(3.5, -33.75))
    assert (entry['v'], entry['u']) == (103.5, 166.25)


@pytest.mark.parametrize('image_id', [f'W{number}' for number in range(24)])
def test_a_binned_wide_angle_ring_frame_keeps_its_camera_outside_saturn(image_id: str) -> None:
    """A SUM4 wide-angle ring frame draws a scale that puts the camera beyond 1.5 Saturn radii."""
    scene = matched_scene(
        image_id, 'ring_only_curved', 'coiss_calib_wac', 0.68, size_vu=(256, 256), stars=_STARS
    )
    radii_km = DEFAULT_CONFIG.sky.bodies.shape['SATURN'].radii_km
    assert radii_km is not None
    assert scene['ring_system']['range_km'] >= 1.5 * max(radii_km)


def test_a_star_twin_holds_the_background_stars_of_its_sky_block() -> None:
    """The twin's scene carries the sky block, as a valid scene, and a copy of it."""
    block = {'galactic_latitude_deg': 40.0, 'bright_limit_vmag': 16.0}
    scene = matched_scene(
        'N123',
        'star_dominated',
        'coiss_calib_nac',
        1.2,
        size_vu=_NAC_FULL,
        stars=_STARS,
        sky_counts=block,
    )
    validate_sim_params(scene)
    assert scene['sky_counts'] == block
    assert scene['sky_counts'] is not block


def test_a_star_twin_without_a_sky_block_holds_no_background_stars() -> None:
    """A twin whose cutoff does not pass the catalog's limit leaves the block out."""
    scene = matched_scene(
        'N123', 'star_dominated', 'coiss_calib_nac', 1.2, size_vu=_NAC_FULL, stars=_STARS
    )
    assert 'sky_counts' not in scene


def test_matched_scene_is_deterministic() -> None:
    """The same image_id yields byte-identical scene dicts."""
    a = matched_scene(
        'N123', 'star_dominated', 'coiss_calib_nac', 1.2, size_vu=_NAC_FULL, stars=_STARS
    )
    b = matched_scene(
        'N123', 'star_dominated', 'coiss_calib_nac', 1.2, size_vu=_NAC_FULL, stars=_STARS
    )
    assert a == b


def test_a_matched_frame_is_lit_from_its_real_bodys_direction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The matched body takes the light direction measured on the real body."""
    monkeypatch.setattr(ObsSim, 'from_file', staticmethod(lambda _path, sim_params: sim_params))
    record = FrameRecord(
        image_id='N1',
        scene_class='body_full_fov',
        instrument='coiss_calib_nac',
        exposure_sec=0.5,
        stratum='0.5s_to_5s',
        offset_vu=(0.0, 0.0),
        frame_shape_vu=(256, 256),
        light_deg=123.0,
    )
    _obs, scene = sim_realism._sim_obs_for_record(record)
    assert scene['sun']['illumination_angle'] == pytest.approx(123.0, abs=1e-9)


@pytest.mark.parametrize('scene_class', ['body_partial_overflow', 'ring_plus_body'])
def test_a_matched_body_sits_where_its_real_body_does(
    scene_class: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The matched body of a limb or ring-plus-body frame sits at the real body's center."""
    monkeypatch.setattr(ObsSim, 'from_file', staticmethod(lambda _path, sim_params: sim_params))
    record = FrameRecord(
        image_id='N1',
        scene_class=scene_class,
        instrument='coiss_calib_nac',
        exposure_sec=0.5,
        stratum='0.5s_to_5s',
        offset_vu=(0.0, 0.0),
        frame_shape_vu=(256, 256),
        body_center_vu=(90.5, 210.25),
    )
    _obs, scene = sim_realism._sim_obs_for_record(record)
    body = scene['bodies'][0]
    assert (body['center_v'], body['center_u']) == (90.5, 210.25)


@pytest.mark.parametrize('scene_class', ['body_full_fov', 'ring_plus_body'])
def test_an_off_axis_matched_body_is_lit_at_its_real_bodys_angles(scene_class: str) -> None:
    """The renderer lights a body 300 px right of center at the real body's angles."""
    scene = parse_scene(
        matched_scene(
            'W1',
            scene_class,
            'coiss_calib_wac',
            0.5,
            size_vu=(1024, 1024),
            diameter_px=400.0,
            phase_angle_deg=59.5,
            illumination_deg=90.0,
            body_center_vu=(512.0, 812.0),
        )
    )
    light = (scene.bodies or ())[0].light_angles(
        scene.sun, (scene.size_v, scene.size_u), frame_rad_per_px(scene, scene_readout(scene))
    )
    assert light == pytest.approx((90.0, 59.5), abs=1e-9)


def _ring_record(image_id: str) -> FrameRecord:
    """A curved ring frame record on a 256 px wide-angle frame."""
    return FrameRecord(
        image_id=image_id,
        scene_class='ring_only_curved',
        instrument='coiss_calib_wac',
        exposure_sec=0.68,
        stratum='0.5s_to_5s',
        offset_vu=(0.0, 0.0),
        frame_shape_vu=(256, 256),
    )


def test_a_ring_twin_with_no_ring_feature_gives_no_samples() -> None:
    """The twin of W1, whose rings the production ring model drops, gives no samples."""
    assert sim_realism._frame_samples_sim(_ring_record('W1')) is None


def _sample_twins_without(monkeypatch: pytest.MonkeyPatch, image_id: str) -> Any:
    """Sample two records' twins, the one named ``image_id`` giving no ring feature."""
    records = [_ring_record('W0'), _ring_record('W1')]
    twin = (FrameSamples(), SimpleNamespace())
    monkeypatch.setattr(
        sim_realism,
        '_frame_samples_sim',
        lambda record: None if record.image_id == image_id else twin,
    )
    comparison = sim_realism.InstrumentComparison(instrument='coiss_calib_wac', records=records)
    comparison.real_rates = [SimpleNamespace(), SimpleNamespace()]
    real_frames, sim_frames = sim_realism.sample_twins(comparison, [FrameSamples(), FrameSamples()])
    return comparison, real_frames, sim_frames


def test_a_twin_with_no_ring_feature_leaves_both_sides(monkeypatch: pytest.MonkeyPatch) -> None:
    """A pair whose twin shows no rings leaves the records and both sides' samples."""
    comparison, real_frames, sim_frames = _sample_twins_without(monkeypatch, 'W1')
    assert [r.image_id for r in comparison.records] == ['W0']
    assert len(real_frames) == 1
    assert len(sim_frames) == 1


def test_a_twin_with_no_ring_feature_is_listed(monkeypatch: pytest.MonkeyPatch) -> None:
    """A pair whose twin shows no rings is listed by its image_id."""
    comparison, _real, _sim = _sample_twins_without(monkeypatch, 'W1')
    assert comparison.twins_without_rings == ['W1']


def test_a_ring_twin_with_no_placement_leaves_the_match() -> None:
    """A 150 px body on a 256 px wide-angle frame has no placement, and its pair is listed."""
    record = replace(_ring_record('W0'), scene_class='ring_plus_body', diameter_px=150.0)
    comparison = sim_realism.InstrumentComparison(instrument='coiss_calib_wac', records=[record])
    comparison.real_rates = [SimpleNamespace()]
    sim_realism.sample_twins(comparison, [FrameSamples()])
    assert comparison.twins_without_rings == ['W0']


def _limb_twin_samples(shape_model: str) -> tuple[str, FrameSamples]:
    """Return the twin's body model name and its limb samples, with the limb peak measured."""
    scene = matched_scene(
        'N1',
        'body_full_fov',
        'coiss_calib_nac',
        0.5,
        size_vu=(256, 256),
        stars=[],
        diameter_px=100.0,
        phase_angle_deg=60.0,
        normal_albedo=0.5,
    )
    body = scene['bodies'][0]
    if shape_model == 'polyhedral_mesh':
        for key in MESH_UNSUPPORTED_KEYS:
            body.pop(key, None)
        body['shape_model'] = shape_model
    obs = ObsSim.from_file('/tmp/sim_realism_limb_twin.yaml', sim_params=scene)
    image, features, metadata = prepare_frame_features(obs, only_models=['body:*'])
    model = twin_body_model(metadata, body['name'])
    samples = extract_feature_samples(
        image,
        features,
        metadata,
        offset_vu=(0.0, 0.0),
        extfov_margin_vu=obs.extfov_margin_vu,
        saturation_level=np.nan,
        matched_model=model,
        silhouette_offsets=matched_silhouette_offsets(scene, obs),
        limb_peak_model=model,
        limb_selection=LimbSelection(matched_orientation(scene)),
    )
    return model, samples


@pytest.mark.parametrize(
    ('shape_model', 'model_name'),
    [('ellipsoid', 'body:REALISM_BODY'), ('polyhedral_mesh', 'body:REALISM_BODY')],
)
def test_a_twin_of_either_body_kind_gives_limb_samples(shape_model: str, model_name: str) -> None:
    """An ellipsoid twin and a mesh twin both have the limb model body:NAME."""
    model, samples = _limb_twin_samples(shape_model)
    limb_kinds = [kind for kind in samples.samples if kind.startswith('limb_width_')]
    assert model == model_name
    assert len(limb_kinds) == 1
    assert len(samples.samples[limb_kinds[0]]) > 0


def test_an_ellipsoid_twin_gives_a_limb_peak_in_the_width_bin() -> None:
    """The ellipsoid twin's limb peak is a finite offset, binned like its limb width."""
    _, samples = _limb_twin_samples('ellipsoid')
    limb_label = next(k for k in samples.samples if k.startswith('limb_width_'))
    assert samples.limb_peak is not None
    assert samples.limb_peak.offset_px is not None
    assert np.isfinite(samples.limb_peak.offset_px)
    assert list(samples.samples) == [
        limb_label,
        LIMB_PEAK_KIND_PREFIX + limb_label[len('limb_width_') :],
    ]


def test_a_twin_without_a_body_model_is_refused() -> None:
    """The twin's body model name comes from the frame, which must hold one."""
    with pytest.raises(ValueError, match='no body model for'):
        twin_body_model({'stars': {}}, 'MOON')


def test_aggregate_emits_density_w1_for_curve_kinds() -> None:
    """Curve kinds present on both sides get a density-W1 scalar."""
    comparison = InstrumentComparison(instrument='coiss_calib_nac')
    x = np.linspace(0.0, 8.0, 17)
    real_y = np.exp(-0.5 * (x / 1.0) ** 2)
    sim_y = np.exp(-0.5 * (x / 1.5) ** 2)
    comparison.real.curves['star_profile'] = [(x, real_y)]
    comparison.sim.curves['star_profile'] = [(x, sim_y)]
    comparison.real.curves['sky_psd'] = [(x, real_y)]  # real-only: no scalar
    _aggregate(comparison)
    assert set(comparison.curve_divergences) == {'star_profile'}
    result = comparison.curve_divergences['star_profile']
    assert result.w1 > 0.0
    assert np.isfinite(result.w1_normalized)


# The calibrated Cassini NAC's sky residual, from its config.
_REF = resolve_calibrated_sky_if('coiss_calib_nac')


def _sky_frame_of(patches: list[tuple[float, float]]) -> FrameSamples:
    """A frame's samples holding one sky patch per ``(mean, sigma)``."""
    sky_patches = [
        SkyPatch(v0=0, u0=32 * i, size=32, mean=mean, sigma=sigma)
        for i, (mean, sigma) in enumerate(patches)
    ]
    sky = FrameSky(patches=sky_patches, floor=0.0, psd_freq=np.zeros(16), psd_tiles=[])
    return FrameSamples(sky=sky)


def _sky_frame(mean: float, sigma: float = 1e-4) -> FrameSamples:
    """A frame's samples holding one sky patch at ``mean`` with noise ``sigma``."""
    return _sky_frame_of([(mean, sigma)])


def _sky_record(instrument: str = 'coiss_calib_nac') -> FrameRecord:
    """A frame record on ``instrument`` for the sky-pairing tests."""
    return FrameRecord(
        image_id='N1',
        scene_class='ring_only_flat',
        instrument=instrument,
        exposure_sec=0.68,
        stratum='0.5s_to_5s',
        offset_vu=(0.0, 0.0),
    )


def test_a_dark_sky_pair_adds_sky_noise_on_both_sides() -> None:
    """A pair whose patches both lie on dark sky adds its sky noise to both pools."""
    real = _sky_frame(1e-4)
    sim = _sky_frame(4e-5)
    pair_sky(_sky_record(), real, sim, twins_with_sky=True)
    assert 'sky_sigma' in real.samples
    assert 'sky_sigma' in sim.samples


def test_a_lossy_compressed_frame_adds_no_sky_to_either_pool() -> None:
    """A lossy frame's dark sky stays out of both pools and the pair says why."""
    real = _sky_frame(1e-4)
    sim = _sky_frame(4e-5)
    record = _sky_record()
    record.lossy_compression = True
    pair = pair_sky(record, real, sim, twins_with_sky=True)
    assert pair.status is SkyPairStatus.LOSSY_COMPRESSION
    assert 'sky_sigma' not in real.samples
    assert 'sky_sigma' not in sim.samples


def test_a_noisy_content_frame_leaves_both_sky_pools() -> None:
    """A real frame on content is dropped however noisy its patches are.

    The patches sit 5e-3 I/F above the residual with a sigma of 3e-3, like the halo
    sky around a bright moon, so a tolerance scaled by the real frame's sigma would
    keep them.
    """
    real = _sky_frame(_REF + 5e-3, sigma=3e-3)
    sim = _sky_frame(_REF)
    pair_sky(_sky_record(), real, sim, twins_with_sky=True)
    assert 'sky_sigma' not in real.samples
    assert 'sky_sigma' not in sim.samples


def _step_model(step_dn: float) -> CodeStepModel:
    """A code step model whose table has levels ``step_dn`` apart, 4 DN above the bias.

    The scene has a 20 DN bias, 30 e- per DN, and 24 e- of read noise, so the noise
    before rounding at 24 DN is 0.88 DN and the allowed step is 1.32 DN.
    """
    return CodeStepModel(
        calibration=CalibrationMap(dn_per_if=1e4, bias_dn=20.0, dark_dn=0.0, sky_if=_REF),
        levels=np.arange(0.0, 100.0, step_dn),
        bias_dn=20.0,
        gain_e_per_dn=30.0,
        read_noise_e=24.0,
        poisson=True,
    )


# A sky patch 4 DN above the bias, on a boundary between the table's levels 22 and 26.
_BOUNDARY_PATCH = SkyPatch(v0=0, u0=0, size=32, mean=_REF + 4e-4, sigma=1e-4)


def test_a_boundary_tile_at_a_4_dn_step_is_dropped() -> None:
    """A tile whose level sits between table levels 4 DN apart fails the step test."""
    model = _step_model(4.0)
    assert model.step_dn(_BOUNDARY_PATCH) == pytest.approx(4.0)
    assert not model.allows(_BOUNDARY_PATCH)


def test_a_tile_at_a_1_dn_step_is_kept() -> None:
    """A tile at the same level passes the step test when the table steps by 1 DN."""
    assert _step_model(1.0).allows(_BOUNDARY_PATCH)


def test_a_table_frame_without_a_tile_at_a_small_step_is_quantization_limited() -> None:
    """A pair with no tile at a small step records the step and adds no sky noise."""
    real = _sky_frame_of([(_BOUNDARY_PATCH.mean, 3e-4)])
    sim = _sky_frame_of([(_BOUNDARY_PATCH.mean, 5e-5)])
    pair = pair_sky(_sky_record(), real, sim, twins_with_sky=True, code_steps=_step_model(4.0))
    assert pair.status is SkyPairStatus.QUANTIZATION_LIMITED
    assert pair.real_step_dn == pytest.approx(4.0)
    assert pair.noise_dn == pytest.approx(0.88, abs=0.01)
    assert 'sky_sigma' not in real.samples
    assert 'sky_sigma' not in sim.samples


def test_a_table_frame_with_a_tile_at_a_small_step_is_compared() -> None:
    """The same pair is compared when the table steps by 1 DN."""
    real = _sky_frame_of([(_BOUNDARY_PATCH.mean, 3e-4)])
    sim = _sky_frame_of([(_BOUNDARY_PATCH.mean, 5e-5)])
    pair = pair_sky(_sky_record(), real, sim, twins_with_sky=True, code_steps=_step_model(1.0))
    assert pair.status is SkyPairStatus.COMPARED
    assert 'sky_sigma' in real.samples


def test_a_compared_table_frame_leaves_its_level_out_with_the_reason() -> None:
    """A compared table frame leaves its sky level out of the report and pool, with the reason."""
    real = _sky_frame_of([(_BOUNDARY_PATCH.mean, 3e-4)])
    sim = _sky_frame_of([(_BOUNDARY_PATCH.mean, 5e-5)])
    pair = pair_sky(_sky_record(), real, sim, twins_with_sky=True, code_steps=_step_model(1.0))
    assert pair.status is SkyPairStatus.COMPARED
    assert math.isnan(pair.real_level)
    assert math.isnan(pair.sim_level)
    assert pair.level_excluded_reason == TABLE_LEVEL_EXCLUDED_REASON
    assert 'sky_mean_minus_floor' not in real.samples
    assert 'sky_sigma' in real.samples


def test_a_12_bit_frame_keeps_its_sky_level() -> None:
    """A frame outside the table keeps its reported and pooled sky level."""
    real = _sky_frame(1e-4)
    sim = _sky_frame(4e-5)
    pair = pair_sky(_sky_record(), real, sim, twins_with_sky=True)
    assert pair.real_level == pytest.approx(1e-4)
    assert pair.level_excluded_reason is None
    assert 'sky_mean_minus_floor' in real.samples


def test_a_pair_records_its_matched_scenes_bias_and_sky_level() -> None:
    """A pair carries the bias and sky level stated by its matched scene."""
    record = replace(_sky_record('vgiss_1_wac'), bias_dn=24.0, calibrated_sky_dn=-0.4)
    pair = pair_sky(record, _sky_frame(1e-4), _sky_frame(4e-5), twins_with_sky=True)
    assert (pair.bias_dn, pair.calibrated_sky_dn) == (24.0, -0.4)


def _grid_patch(v0: int, u0: int, mean: float = _REF) -> SkyPatch:
    """A 32-px sky patch at ``(v0, u0)`` with mean ``mean``."""
    return SkyPatch(v0=v0, u0=u0, size=32, mean=mean, sigma=1e-4)


def test_a_tile_enters_the_sky_spectrum_within_the_patch_scatter_of_the_kept_level() -> None:
    """A tile within the patch scatter above the brightest kept patch enters.

    A tile whose brightest patch is farther above the brightest kept patch does not.
    """
    # Kept means 1.0, 1.1, 1.2, 1.3, 1.4: the maximum is 1.4 and 1.4826 x MAD is 0.148,
    # so the ceiling is 1.548.
    kept = [_grid_patch(64, 32 * i, mean=1.0 + 0.1 * i) for i in range(5)]
    inside = tuple(_grid_patch(v, u, mean=1.0) for v in (0, 32) for u in (0, 32))
    inside = (*inside[:3], _grid_patch(32, 32, mean=1.5))
    beyond = tuple(_grid_patch(v, u, mean=1.0) for v in (0, 32) for u in (64, 96))
    beyond = (*beyond[:3], _grid_patch(32, 96, mean=1.8))
    inside_power, beyond_power = np.linspace(1.0, 0.0, 16), np.ones(16)
    sky = FrameSky(
        patches=[*kept, *inside, *beyond],
        floor=0.0,
        psd_freq=np.linspace(0.0, 0.5, 16),
        psd_tiles=[(inside, inside_power), (beyond, beyond_power)],
    )
    frame = FrameSamples(sky=sky)
    add_sky_samples(frame, kept)
    assert len(frame.curves['sky_psd']) == 1
    assert np.array_equal(frame.curves['sky_psd'][0][1], inside_power)


def _tiled_sky_frame(kept_means: list[float], bad_mean: float) -> tuple[FrameSamples, np.ndarray]:
    """A frame with kept sky patches and two tiles, one whose brightest cell is at ``bad_mean``.

    Returns:
        The frame and the power of its good tile.
    """
    kept = [_grid_patch(64, 32 * i, mean=m) for i, m in enumerate(kept_means)]
    good = tuple(_grid_patch(v, u, mean=kept_means[0]) for v in (0, 32) for u in (0, 32))
    bad = (*good[:3], _grid_patch(32, 32, mean=bad_mean))
    good_power = np.linspace(1.0, 0.0, 16)
    sky = FrameSky(
        patches=kept,
        floor=0.0,
        psd_freq=np.linspace(0.0, 0.5, 16),
        psd_tiles=[(good, good_power), (bad, np.ones(16))],
    )
    return FrameSamples(sky=sky), good_power


@pytest.mark.parametrize('limit', ['dark_sky_ceiling', 'code_step'])
def test_a_tile_cell_beyond_the_ceiling_or_code_step_stays_out_of_the_sky_spectrum(
    limit: str,
) -> None:
    """A tile cell within the kept scatter but beyond the ceiling or the code step is refused."""
    ceiling = _dark_sky_ceiling_level('coiss_calib_nac')
    assert ceiling is not None
    if limit == 'dark_sky_ceiling':
        # Kept means end at the ceiling.  Their band (1.4826 times the median absolute
        # deviation of the kept means) reaches 3.0e-5 past it.  A cell at 2e-5 past the
        # ceiling lies in that band and has no code step model to fail, so only the
        # ceiling refuses it.
        kept_means = [ceiling + 2e-5 * (i - 4) for i in range(5)]
        bad_mean = ceiling + 2e-5
        code_steps = None
        band = 1.4826 * float(np.median(np.abs(np.array(kept_means) - np.median(kept_means))))
        assert bad_mean <= max(kept_means) + band
    else:
        # Kept means are at levels of 21 to 25 DN.  Their band (1.4826 times the median
        # absolute deviation of the kept means) reaches 6.5e-4 past the bias.  A cell at
        # 26.2 DN lies in that band, but it fails the code step test, because the table's
        # steps are 5 DN apart above 25 DN.
        kept_means = [_REF + 1e-4 * (i + 1) for i in range(5)]
        bad_mean = _REF + 6.2e-4
        code_steps = replace(
            _step_model(1.0),
            levels=np.concatenate([np.arange(0.0, 26.0), np.arange(30.0, 100.0, 5.0)]),
        )
        assert not code_steps.allows(_grid_patch(0, 0, mean=bad_mean))
    real, good_power = _tiled_sky_frame(kept_means, bad_mean)
    sim, _ = _tiled_sky_frame(kept_means, bad_mean)
    pair_sky(_sky_record(), real, sim, twins_with_sky=True, code_steps=code_steps)
    assert len(real.curves['sky_psd']) == 1
    assert np.array_equal(real.curves['sky_psd'][0][1], good_power)


def test_a_calibrated_frame_that_is_not_resampled_has_no_border_marker() -> None:
    """A Cassini calibrated frame has no resample border, so its lost lines stay covered."""
    assert _border_marker(None, 'coiss_calib_nac') is None  # type: ignore[arg-type]


def _scattered_sky_frame() -> np.ndarray:
    """A flat noisy 128-px frame whose four darkest patches do not form an aligned square.

    The patch grid is 4 x 4.  The four darkest patches sit at the even rows and columns,
    so no two of them are neighbors.
    """
    image = np.random.default_rng(3).normal(100.0, 1.0, (128, 128))
    for v in (0, 64):
        for u in (0, 64):
            image[v : v + 32, u : u + 32] -= 0.5
    return image


def test_a_flat_sky_frame_whose_darkest_patches_are_scattered_still_yields_tiles() -> None:
    """The tiles come from all near-uniform patches, the signal stratum included."""
    samples, _rates = extract_pixel_samples(
        _scattered_sky_frame(),
        exposure_stratum='s',
        saturation_level=float('nan'),
        marker_value=float('nan'),
    )
    assert samples.sky is not None
    assert len(samples.sky.psd_tiles) == 4


def test_the_frame_floor_takes_the_interior_when_a_zero_border_reaches_the_edge() -> None:
    """A zero border is not the floor of a frame with a noisy interior."""
    image = np.zeros((128, 128))
    image[16:112, 16:112] = np.random.default_rng(4).normal(100.0, 1.0, (96, 96))
    samples, _rates = extract_pixel_samples(
        image, exposure_stratum='s', saturation_level=float('nan'), marker_value=0.0
    )
    assert samples.sky is not None
    assert samples.sky.floor == pytest.approx(np.percentile(image[16:112, 16:112], 1.0))


def test_a_raw_count_frame_keeps_its_zero_border() -> None:
    """With no marker, zeros at the edge are valid readings and stay in the floor."""
    image = np.zeros((128, 128))
    image[16:112, 16:112] = np.random.default_rng(4).normal(100.0, 1.0, (96, 96))
    samples, _rates = extract_pixel_samples(
        image, exposure_stratum='s', saturation_level=float('nan'), marker_value=None
    )
    assert samples.sky is not None
    assert samples.sky.floor == 0.0


def test_the_frame_floor_keeps_interior_zeros() -> None:
    """Zeros that do not touch the edge stay in the floor."""
    image = np.random.default_rng(4).normal(100.0, 1.0, (128, 128))
    image[50:70, 50:70] = 0.0
    samples, _rates = extract_pixel_samples(
        image, exposure_stratum='s', saturation_level=float('nan'), marker_value=0.0
    )
    assert samples.sky is not None
    assert samples.sky.floor == 0.0


def _pooled_star_comparison(n_real: int, n_sim: int) -> InstrumentComparison:
    """An aggregated comparison of three frame pairs.

    The first ``n_real`` real frames and the first ``n_sim`` matched frames add EE50
    samples.
    """
    comparison = InstrumentComparison(instrument='coiss_calib_nac')
    reals = [FrameSamples(samples={'star_ee50': [1.0] * 4} if i < n_real else {}) for i in range(3)]
    sims = [FrameSamples(samples={'star_ee50': [1.2] * 4} if i < n_sim else {}) for i in range(3)]
    comparison.records.extend(_sky_record() for _ in range(3))
    pool_frame_pairs(comparison, reals, sims)
    _aggregate(comparison)
    return comparison


def test_a_statistic_without_simulated_frames_is_unsupported() -> None:
    """Real frames alone don't support a statistic: support counts both sides."""
    comparison = _pooled_star_comparison(3, 0)
    assert comparison.fom_support['fom2_psf'] == 'unsupported'


def test_the_command_line_runs_the_package_copy_of_the_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Run as a script, the module calls the main of its copy imported by package name.

    The report module counts frame pairs by their status class, which it imports by
    package name, so a run that built them from the ``__main__`` copy counted none.
    """

    def refuse_to_run() -> None:
        raise AssertionError('the __main__ copy of the module started a realism match')

    calls: list[str] = []
    monkeypatch.setattr(sim_realism, 'main', lambda: calls.append('package'))
    # Should the script run its own copy's main instead, that main must stop before it
    # renders anything or writes the tracked figures and summary.  Its first step after
    # parsing the command line is to read the code provenance.
    monkeypatch.setattr(sim_realism_report, 'require_code_provenance', refuse_to_run)
    monkeypatch.setattr(sys, 'argv', ['sim_realism'])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        runpy.run_module('util.sim_realism.sim_realism', run_name='__main__')
    assert calls == ['package']


@pytest.mark.parametrize(
    ('label_items', 'quantization'),
    [
        ({'DATA_CONVERSION_TYPE': 'TABLE'}, 'sqrt_lut'),
        ({'DATA_CONVERSION_TYPE': '12BIT'}, None),
        ({}, None),
    ],
    ids=['table', '12-bit', 'without-the-item'],
)
def test_a_calibrated_frame_reads_its_downlink_table_from_its_vicar_label(
    monkeypatch: pytest.MonkeyPatch, label_items: dict[str, str], quantization: str | None
) -> None:
    """Only a TABLE frame asks for sqrt_lut, and a label without the item reads as 12-bit.

    The real observation is a stand-in whose label refuses a lookup without a default, as
    rms-vicar's does, and feature extraction is skipped, so no holdings are read.
    """
    sidecar = discover_cohort()['coiss_calib_nac'][0]
    frame = SimpleNamespace(
        dict=VicarLabelStandIn(label_items),
        filter1='CL1',
        filter2='CL2',
        gain_mode=2,
        data=np.zeros((64, 64)),
        data_shape_vu=(64, 64),
        texp=1.0,
        inst_config=DEFAULT_CONFIG.camera_block('cassini_iss_calib', 'nac'),
    )
    monkeypatch.setattr('util.sim_realism.sim_realism._load_real_obs', lambda _sidecar: frame)
    monkeypatch.setattr('util.sim_realism.sim_realism.MODELS_FOR_CLASS', {})
    monkeypatch.setattr(
        'util.sim_realism.sim_realism_frames_cassini.cassini_clipped_pixels', lambda *_args: None
    )
    # The frame's archive path feeds only the clipped-pixel read stubbed above, so no
    # holdings root is needed.
    monkeypatch.setattr('util.sim_realism.sim_realism._resolve_image_url', lambda url: url)
    _, record, _ = _frame_samples_real(sidecar, 'coiss_calib_nac')
    assert record.quantization == quantization


@dataclass
class _Diagnostics:
    """A diagnostics record with an infinite margin."""

    brightness_margin_mag: float = float('inf')
    n_stars: int = 3


def test_an_infinite_diagnostic_is_recorded_as_null() -> None:
    """A diagnostic row holds None for an infinity, which JSON cannot hold."""
    technique = SimpleNamespace(technique_name='t', confidence=0.5, diagnostics=_Diagnostics())
    rows = diagnostic_rows(
        'coiss_calib_wac', 'N1', 'real', SimpleNamespace(per_technique=[technique])
    )
    assert rows[0]['brightness_margin_mag'] is None
    assert rows[0]['n_stars'] == 3


def _step_model_with_readout_dark() -> CodeStepModel:
    """A model with a table of 1 DN steps up to 25 DN and 5 DN steps above it.

    The readout dark rises from 0 DN on the first line to 9.9 DN on line 99.
    """
    base = _step_model(1.0)
    return replace(
        base,
        levels=np.concatenate([np.arange(0.0, 26.0), np.arange(30.0, 100.0, 5.0)]),
        readout_dark_dn=np.linspace(0.0, 9.9, 100),
    )


def test_a_patch_on_the_first_lines_rounds_at_its_calibrated_level() -> None:
    """The first lines carry no readout dark, so the patch is rounded in the fine steps."""
    model = _step_model_with_readout_dark()
    patch = replace(_BOUNDARY_PATCH, v0=0, size=2)
    assert model.step_dn(patch) == pytest.approx(1.0)


def test_a_patch_on_the_last_lines_rounds_with_its_readout_dark_added() -> None:
    """The last lines carry the readout dark, which lifts the patch into the coarse steps."""
    model = _step_model_with_readout_dark()
    patch = replace(_BOUNDARY_PATCH, v0=96, size=2)
    assert model.level_dn(patch) == pytest.approx(24.0 + 9.65)
    assert model.step_dn(patch) == pytest.approx(5.0)


def _scene_for_code_step(instrument: str, quantization: str | None) -> dict[str, Any]:
    """A 256 px star field matched to an instrument, with the given quantization."""
    return matched_scene(
        'N1',
        'star_dominated',
        instrument,
        0.68,
        size_vu=(256, 256),
        stars=[],
        quantization=quantization,
    )


def test_a_calibrated_sqrt_lut_scene_builds_a_line_dependent_step_model() -> None:
    """The factory reads the CCD's readout dark, so the level rises down the frame."""
    model = code_step_model(_scene_for_code_step('coiss_calib_nac', 'sqrt_lut'))
    assert model is not None
    first = replace(_BOUNDARY_PATCH, v0=0, size=2)
    last = replace(_BOUNDARY_PATCH, v0=254, size=2)
    assert model.level_dn(last) - model.level_dn(first) == pytest.approx(29.0, abs=1.0)
    assert model.step_dn(last) >= model.step_dn(first)


def test_a_calibrated_scene_without_a_companded_table_has_no_step_model() -> None:
    """An 8-bit calibrated scene has no table, so pooling applies no step filter."""
    assert code_step_model(_scene_for_code_step('coiss_calib_nac', '8bit')) is None


def test_a_raw_dn_scene_has_no_step_model() -> None:
    """A frame in raw DN has no calibration, so its steps need no model."""
    assert code_step_model(_scene_for_code_step('coiss_nac', 'sqrt_lut')) is None


@pytest.mark.parametrize(
    ('label_items', 'lossy'),
    [
        ({'INST_CMPRS_TYPE': 'LOSSY'}, True),
        ({'INST_CMPRS_TYPE': 'LOSSLESS'}, False),
    ],
    ids=['lossy', 'lossless'],
)
def test_a_cassini_frame_is_lossy_only_when_its_label_says_so(
    monkeypatch: pytest.MonkeyPatch, label_items: dict[str, str], lossy: bool
) -> None:
    """The label's INST_CMPRS_TYPE of LOSSY, and no other value, marks lossy compression."""
    frame = SimpleNamespace(
        dict=VicarLabelStandIn(label_items), filter1='CL1', filter2='CL2', gain_mode=2
    )
    monkeypatch.setattr(
        'util.sim_realism.sim_realism_frames_cassini.cassini_clipped_pixels', lambda *_args: None
    )
    settings = cassini_frame_settings(
        frame, image_id='N0000000000', instrument='coiss_calib_nac', image_path='unused'
    )
    assert settings.lossy_compression is lossy


def test_the_twin_is_read_at_the_full_scale_when_the_real_frame_is() -> None:
    """A real frame with a measured saturated fraction has a twin read at the camera's level."""
    record = FrameRecord('N1', 'limb', 'nhlorri', 0.1, 's', (0.0, 0.0))
    assert twin_saturation_level(record) == 4095.0


def test_the_twin_saturated_fraction_is_left_out_with_the_real_one() -> None:
    """A real frame whose bias level is unknown has a twin whose saturation level is unknown too."""
    record = FrameRecord('N1', 'limb', 'nhlorri', 0.1, 's', (0.0, 0.0), saturation_measured=False)
    assert np.isnan(twin_saturation_level(record))
