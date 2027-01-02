"""Tests of what the realism match takes from the largest body of a real frame.

The real frame here is a stand-in: its offset backplane is a sphere's analytic angles at
the image's pixels, so the test reads from the image alone, and CI runs the file.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import scipy.ndimage
from util.ring_frame import (
    RING_EPOCH_SUN_DISTANCE_AU,
    anchor_crosses_frame,
    edge_scale_limit_km_per_px,
    frame_rad_per_px,
    planet_covers_point,
    ring_clearance_px,
)
from util.sim_realism.albedo import disc_normal_albedo
from util.sim_realism.sim_realism_body import (
    EDGE_CLEARANCE_PX,
    disc_is_clipped,
    real_body,
    saturation_level,
)
from util.sim_realism.sim_realism_laws import _sphere_cosines
from util.sim_realism.sim_realism_scenes import (
    MATCHED_BODY_LAW,
    RingPlacementError,
    matched_scene,
    matched_subject_bodies,
)

from spindoctor.feature.feature_type import NavFeatureType
from spindoctor.feature.geometry import LimbPolyline
from spindoctor.nav_model.nav_model import build_models_for_obs
from spindoctor.nav_orchestrator.orchestrator import NavOrchestrator
from spindoctor.obs.obs_inst_sim import ObsSim
from spindoctor.sim.instruments.resolvers import (
    resolve_calibration_polarizer_factor,
    resolve_frame_rad_per_px,
)
from spindoctor.sim.render.bodies.photometry import shade_surface
from spindoctor.sim.render.driver import render_scene

_SIZE = 100
_CENTER = 50.0
_RADIUS = 25.0
_PHASE_DEG = 30.0
_METADATA = {'body:MOON': {'predicted_diameter_px': 50.0, 'phase_angle_deg': _PHASE_DEG}}


def _sphere_angles() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The sphere's mask and its incidence and emission angles at the image's pixels.

    The Sun lies toward -v and +u, so the disc is not symmetric across either axis.
    """
    vv, uu = np.mgrid[0:_SIZE, 0:_SIZE].astype(np.float64)
    dv = (vv - _CENTER) / _RADIUS
    du = (uu - _CENTER) / _RADIUS
    on_body = dv**2 + du**2 < 1.0
    nz = np.sqrt(np.clip(1.0 - dv**2 - du**2, 0.0, 1.0))
    phase = math.radians(_PHASE_DEG)
    toward_sun = (-dv + du) / math.sqrt(2.0)
    mu0 = np.clip(toward_sun * math.sin(phase) + nz * math.cos(phase), -1.0, 1.0)
    return on_body, np.arccos(mu0), np.arccos(nz)


class _Backplane:
    """The three backplanes of one body that the measurement reads, offset applied."""

    def __init__(self) -> None:
        self.on_body, self.incidence, self.emission = _sphere_angles()

    def where_intercepted(self, _body: str) -> Any:
        return SimpleNamespace(vals=self.on_body)

    def incidence_angle(self, _body: str) -> Any:
        return SimpleNamespace(mvals=np.ma.array(self.incidence, mask=~self.on_body))

    def emission_angle(self, _body: str) -> Any:
        return SimpleNamespace(mvals=np.ma.array(self.emission, mask=~self.on_body))


def _real_frame(albedo: float, *, rim_if: float | None = None) -> Any:
    """A frame of one body and its offset backplane.

    Parameters:
        albedo: The normal albedo the disc is drawn at.
        rim_if: When given, the I/F of every body pixel that one step less of erosion
            than the measurement takes would keep out.
    """
    backplane = _Backplane()
    shaded = shade_surface(
        np.cos(backplane.incidence),
        np.cos(backplane.emission),
        law=MATCHED_BODY_LAW,
        phase_angle=math.radians(_PHASE_DEG),
    )
    surface = albedo * np.where(backplane.on_body, shaded, 0.0)
    if rim_if is not None:
        kept = scipy.ndimage.binary_erosion(backplane.on_body, iterations=EDGE_CLEARANCE_PX - 1)
        surface[backplane.on_body & ~kept] = rim_if
    return SimpleNamespace(bp=backplane, data=surface)


def _interior_in_image() -> np.ndarray:
    """The disc pixels the measurement reads."""
    on_body, _, _ = _sphere_angles()
    return np.asarray(
        scipy.ndimage.binary_erosion(on_body, iterations=EDGE_CLEARANCE_PX), dtype=bool
    )


def _clipped_mask(n_clipped: int) -> np.ndarray:
    """A mask that clips the first ``n_clipped`` disc pixels the measurement reads."""
    rows, cols = np.nonzero(_interior_in_image())
    mask = np.zeros((_SIZE, _SIZE), dtype=bool)
    mask[rows[:n_clipped], cols[:n_clipped]] = True
    return mask


def _limb_feature(model: str) -> Any:
    """A feature carrying a limb polyline from ``model``."""
    geometry = LimbPolyline(
        vertices_vu=np.zeros((2, 2)),
        normals_vu=np.ones((2, 2)),
        sigma_normal_per_vertex_px=np.full(2, 0.5),
        sigma_tangent_per_vertex_px=np.full(2, 0.5),
        bbox_extfov_vu=(0, 0, 1, 1),
    )
    return SimpleNamespace(source_model=model, geometry=geometry)


def test_the_albedo_leaves_out_the_pixels_something_hides() -> None:
    """Disc pixels a ring covers, drawn twice as bright, leave the albedo at 0.6.

    The covered rows hold more than half of the disc, so they would set the median.
    """
    frame = _real_frame(0.6)
    under_ring = np.zeros((_SIZE, _SIZE), dtype=bool)
    under_ring[:52, :] = True
    frame.data[under_ring] *= 2.0
    body = real_body(
        frame,
        [],
        _METADATA,
        backplane=frame.bp,
        calibrated=True,
        clipped=None,
        hidden=lambda _name: under_ring,
    )
    assert body is not None
    assert body.normal_albedo == pytest.approx(0.6, rel=1e-12)


def test_a_polarizer_frames_albedo_is_the_surfaces() -> None:
    """A disc drawn at 0.3 and read with a calibration factor of 0.5 measures 0.6.

    A factor of 0.5 means the frame holds half of its surface's I/F.
    """
    frame = _real_frame(0.3)
    body = real_body(
        frame,
        [],
        _METADATA,
        backplane=frame.bp,
        calibrated=True,
        clipped=None,
        calibration_factor=0.5,
    )
    assert body is not None
    assert body.normal_albedo == pytest.approx(0.6, rel=1e-12)


def test_a_calibrated_polarizer_twin_gives_back_the_albedo_it_was_given() -> None:
    """A P0+MT2 twin drawn at 0.30 measures 0.30 once its calibration factor comes off.

    Its calibration leaves 0.43 of the surface's I/F on the frame, so the same measurement
    without the factor gives 0.13.
    """
    phase_deg = 30.0
    scene = matched_scene(
        'N1',
        'body_full_fov',
        'coiss_calib_nac',
        1.0,
        size_vu=(256, 256),
        diameter_px=160.0,
        phase_angle_deg=phase_deg,
        normal_albedo=0.30,
        body_center_vu=(128.0, 128.0),
        filter_name='P0+MT2',
    )
    scene['stars'] = []
    image, _meta = render_scene(scene)
    on_body, mu0, mu = _sphere_cosines(
        (256, 256), (128.0, 128.0), 80.0, illumination_deg=0.0, phase_deg=phase_deg
    )
    interior = scipy.ndimage.binary_erosion(on_body, iterations=EDGE_CLEARANCE_PX)
    albedo = disc_normal_albedo(
        np.asarray(image)[interior],
        mu0[interior],
        mu[interior],
        law=MATCHED_BODY_LAW,
        phase_angle=math.radians(phase_deg),
        calibration_factor=resolve_calibration_polarizer_factor('coiss_calib_nac', 'P0+MT2'),
    )
    assert albedo == pytest.approx(0.30, rel=0.01)


def test_a_disc_with_one_percent_of_its_pixels_at_full_scale_is_clipped() -> None:
    """1% of the disc's pixels at full scale makes the disc clipped."""
    n_disc = int(np.count_nonzero(_interior_in_image()))
    clipped = _clipped_mask(math.ceil(0.01 * n_disc))
    assert disc_is_clipped(_real_frame(0.6).bp, 'MOON', clipped=clipped) is True


def _clipped_real_body() -> Any:
    """The largest body of a frame whose whole disc reads the full scale."""
    frame = _real_frame(0.6)
    return real_body(
        frame,
        [_limb_feature('body:MOON')],
        _METADATA,
        backplane=frame.bp,
        calibrated=True,
        clipped=_interior_in_image(),
    )


def test_a_clipped_disc_gives_no_albedo() -> None:
    """A clipped disc's I/F is the clip level, so it measures no albedo."""
    body = _clipped_real_body()
    assert body is not None
    assert body.normal_albedo is None


def test_a_clipped_disc_is_left_out_of_the_limb_statistics() -> None:
    """A clipped disc's limb rises to the clip level, so the body has no limb model."""
    body = _clipped_real_body()
    assert body is not None
    assert body.limb_model is None


@pytest.mark.parametrize('scene_class', ['body_full_fov', 'ring_plus_body'])
def test_a_matched_body_takes_the_measured_normal_albedo(scene_class: str) -> None:
    """A matched limb or ring scene gives its body the normal albedo it is handed."""
    scene = matched_scene(
        'N1', scene_class, 'coiss_calib_nac', 0.5, size_vu=(256, 256), normal_albedo=0.37
    )
    assert scene['bodies'][0]['normal_albedo'] == 0.37


@pytest.mark.parametrize('scene_class', ['ring_only_flat', 'ring_only_curved', 'ring_plus_body'])
def test_a_matched_ring_scene_circles_saturn_inside_the_edge_regime(scene_class: str) -> None:
    """A matched ring scene's planet is Saturn, at a range whose scale is below the edge limit."""
    scene = matched_scene('N1', scene_class, 'coiss_calib_nac', 0.5, size_vu=(256, 256))
    ring = scene['ring_system']
    binning = scene.get('detector', {}).get('binning', 1)
    km_per_px = ring['range_km'] * resolve_frame_rad_per_px(scene['instrument'], binning)
    assert ring['planet'] == 'SATURN'
    assert km_per_px < edge_scale_limit_km_per_px()
    assert scene['bodies'][-1]['name'] == 'SATURN'


def test_the_subject_of_a_matched_ring_scene_leaves_out_the_ring_planet() -> None:
    """A ring-plus-body scene's subject is its one body and not the planet the rings circle."""
    scene = matched_scene('N1', 'ring_plus_body', 'coiss_calib_nac', 0.5, size_vu=(256, 256))
    names = [body['name'] for body in matched_subject_bodies(scene)]
    assert 'SATURN' in [body['name'] for body in scene['bodies']]
    assert 'SATURN' not in names
    assert len(names) == 1


def test_a_large_matched_body_renders_with_the_rings_clear_of_it() -> None:
    """A 240 px body in a 512 px ring-plus-body frame renders because the rings stay clear of it."""
    scene = matched_scene(
        'N1', 'ring_plus_body', 'coiss_calib_nac', 0.5, size_vu=(512, 512), diameter_px=240
    )
    image, _meta = render_scene(scene)
    assert image.shape == (512, 512)


def _ring_pixels(scene: dict[str, Any]) -> int:
    """The pixels of a ring scene's render that its ring system changes."""
    image, _meta = render_scene(scene)
    without_rings = copy.deepcopy(scene)
    del without_rings['ring_system']
    bare, _bare_meta = render_scene(without_rings)
    return int(np.count_nonzero(image != bare))


def _emitted_ringlets(scene: dict[str, Any], path: Path) -> set[str]:
    """The upper-cased names of the ringlets whose edges the production ring model emits.

    The scene is rendered and the navigator's own ring model runs on it, so the result is the
    reference for :func:`util.ring_frame.anchor_edges_resolved`.

    Parameters:
        scene: A complete scene mapping with a ring system that sets its planet and range.
        path: A path that labels the observation.  The scene supplies its contents.

    Returns:
        The names of the ringlets that carry an edge feature.
    """
    obs = ObsSim.from_file(str(path), sim_params=scene)
    prep = NavOrchestrator(build_models_for_obs(obs), only_models='rings:*').prepare(
        obs, apply_gate=False
    )
    return {
        feature.feature_id.split(':')[2].upper()
        for feature in prep.features
        if feature.feature_type == NavFeatureType.RING_EDGE
    }


def test_the_rings_of_a_large_matched_body_frame_stay_in_view() -> None:
    """The rings beside a 240 px body in a 512 px frame change the render."""
    scene = matched_scene(
        'N1', 'ring_plus_body', 'coiss_calib_nac', 0.5, size_vu=(512, 512), diameter_px=240
    )
    assert _ring_pixels(scene) > 0


def test_a_flat_ring_frame_with_saturn_covering_the_far_side_still_shows_its_rings() -> None:
    """A flat wide-angle frame whose far side Saturn hides takes its rings from the near side."""
    scene = matched_scene('W0', 'ring_only_flat', 'coiss_calib_wac', 0.68, size_vu=(256, 256))
    assert _ring_pixels(scene) > 0


def test_a_wide_angle_ring_plus_body_frame_renders_with_the_rings_clear_in_perspective() -> None:
    """The clearance is measured in the perspective view that draws the scene.

    The orthographic offset left the rings over a 40 px body in this frame, and the renderer
    refused the scene.
    """
    scene = matched_scene(
        'W2', 'ring_plus_body', 'coiss_calib_wac', 0.68, size_vu=(256, 256), diameter_px=40
    )
    image, _meta = render_scene(scene)
    assert image.shape == (256, 256)


def test_saturn_stays_out_of_a_ring_plus_body_frame_at_the_ansa() -> None:
    """The curved geometry, whose ring point lies at longitude zero, keeps Saturn's disc out."""
    scene = matched_scene(
        'W0', 'ring_plus_body', 'coiss_calib_wac', 0.68, size_vu=(256, 256), diameter_px=40
    )
    saturn = scene['bodies'][-1]
    rad_per_px = frame_rad_per_px(scene)
    assert not planet_covers_point(
        (128.0, 128.0),
        (saturn['center_v'], saturn['center_u']),
        frame_center_vu=(128.0, 128.0),
        rad_per_px=rad_per_px,
        km_per_px=scene['ring_system']['range_km'] * rad_per_px,
        opening_deg_obs=scene['ring_system']['geometry']['opening_deg_obs'],
        node_deg=0.0,
        margin_px=0.5 * math.hypot(256.0, 256.0),
    )


@pytest.mark.parametrize(
    ('image_id', 'size', 'diameter_px', 'body_center_vu', 'anchor'),
    [
        ('N1', 1024, 60.0, (512.0, 812.0), 'FEATURE_27_41_RINGLET'),
        ('N53', 256, 230.0, (110.0, 165.0), 'MAXWELL_RINGLET'),
    ],
    ids=['small_body_far_right', 'large_body_beside_the_maxwell_ringlet'],
)
def test_the_rings_of_an_off_center_matched_body_clear_its_limb(
    image_id: str,
    size: int,
    diameter_px: float,
    body_center_vu: tuple[float, float],
    anchor: str,
) -> None:
    """The drawn ring edges beside an off-center body lie at least 10 px off its limb.

    The gap is measured from the body's center to the edges drawn by the renderer, with
    their eccentricity and modes, in the perspective view of the scene.  The Maxwell
    ringlet is eccentric.  Beside the 230 px body, a circle at its inner edge's catalog
    radius lies about 0.7 px farther from the limb than the drawn inner edge.
    """
    scene = matched_scene(
        image_id,
        'ring_plus_body',
        'coiss_calib_nac',
        0.5,
        size_vu=(size, size),
        diameter_px=diameter_px,
        body_center_vu=body_center_vu,
    )
    ring = scene['ring_system']
    rad_per_px = frame_rad_per_px(scene)
    distance = ring_clearance_px(
        body_center_vu,
        (ring['geometry']['center_v'], ring['geometry']['center_u']),
        frame_center_vu=(size / 2.0, size / 2.0),
        ringlets=ring['features'],
        km_per_px=ring['range_km'] * rad_per_px,
        rad_per_px=rad_per_px,
        opening_deg_obs=ring['geometry']['opening_deg_obs'],
        node_deg=0.0,
    )
    assert ring['features'][0]['name'] == anchor
    assert distance - diameter_px / 2.0 >= 10.0


def test_the_rings_beside_a_large_off_center_body_cross_the_frame() -> None:
    """Beside a 300 px body right of center on a 256 px frame, the anchor ringlet is in view.

    Both edges of the anchor ringlet cross the frame.  The scene tries the opposite ansa
    when the rings at the first ansa tried miss the detector.
    """
    scene = matched_scene(
        'N1',
        'ring_plus_body',
        'coiss_calib_nac',
        0.5,
        size_vu=(256, 256),
        diameter_px=300.0,
        body_center_vu=(128.0, 200.0),
    )
    anchor = scene['ring_system']['features'][0]['name']
    assert anchor_crosses_frame(scene, anchor)


def test_a_curved_ring_frame_keeps_its_class_opening() -> None:
    """A curved ring frame keeps the 12 degree opening that shows hairpin edges."""
    scene = matched_scene('N1', 'ring_only_curved', 'coiss_calib_nac', 0.5, size_vu=(512, 512))
    assert scene['ring_system']['geometry']['opening_deg_obs'] == 12.0


@pytest.mark.parametrize('scene_class', ['ring_only_flat', 'ring_only_curved', 'ring_plus_body'])
def test_the_ring_model_emits_an_edge_of_each_matched_ring_scene(
    scene_class: str, tmp_path: Path
) -> None:
    """The production ring model emits an edge of a ringlet of each matched ring scene.

    The generator accepts a frame once its geometric check finds that the model emits an edge
    of the anchor ringlet, so the model's edges name one of the scene's ringlets.
    """
    scene = matched_scene('N1', scene_class, 'coiss_calib_nac', 0.5, size_vu=(256, 256))
    names = {feature['name'] for feature in scene['ring_system']['features']}
    assert names & _emitted_ringlets(scene, tmp_path / 'ring_edges.yaml')


def test_a_wide_angle_ring_plus_body_frame_takes_a_scale_above_the_edge_limit() -> None:
    """No scale below the edge limit keeps Saturn out and the rings clear of the body.

    The frame's floor scale is 21.7 km per pixel, which puts the camera 1.5 Saturn radii from
    the planet.  The frame takes the first coarser scale of the fallback sequence.
    """
    scene = matched_scene(
        'REP_coiss_calib_wac_256',
        'ring_plus_body',
        'coiss_calib_wac',
        0.5,
        size_vu=(256, 256),
        diameter_px=60.0,
    )
    km_per_px = scene['ring_system']['range_km'] * frame_rad_per_px(scene)
    assert km_per_px > edge_scale_limit_km_per_px()


def test_a_wide_angle_ring_plus_body_frame_with_no_placement_is_refused_by_name() -> None:
    """A frame whose every scale lacks a placement raises the generator's own error.

    The 256 px wide-angle frame with the default 150 px body has no placement at any scale of
    the sequence, and the widest ringlet is narrower than the minimum width at its coarse
    end, where the draw once chose from an empty list.
    """
    with pytest.raises(RingPlacementError, match='keeps the rings clear'):
        matched_scene('W0', 'ring_plus_body', 'coiss_calib_wac', 0.5, size_vu=(256, 256))


def test_a_ring_plus_body_frame_whose_rings_miss_the_detector_is_not_kept() -> None:
    """A scene whose anchor ringlet lies off the detector is not a fallback frame.

    The 350 px body pushes the nearest ring edge to 84,752 km on a 256 px frame that reaches
    about 84,625 km, so the matched frame would show no rings.
    """
    with pytest.raises(RingPlacementError, match='keeps the rings clear'):
        matched_scene(
            'W0', 'ring_plus_body', 'coiss_calib_nac', 0.5, size_vu=(256, 256), diameter_px=350.0
        )


@pytest.mark.parametrize('scene_class', ['ring_only_flat', 'ring_only_curved', 'ring_plus_body'])
def test_a_matched_ring_scene_states_saturns_sun_distance_at_the_catalog_epoch(
    scene_class: str,
) -> None:
    """A matched ring scene pins its Sun distance, so the radiometry ignores the kernels."""
    scene = matched_scene('N1', scene_class, 'coiss_calib_nac', 0.5, size_vu=(256, 256))
    assert scene['sun']['distance_au'] == RING_EPOCH_SUN_DISTANCE_AU


def test_a_matched_voyager_scene_carries_the_archive_despike() -> None:
    """A Voyager GEOMED twin is despiked as the archive product is."""
    scene = matched_scene('C1', 'sky', 'vgiss_2_nac', 0.48, size_vu=(1000, 1000))
    assert scene['artifacts']['despike'] == {'probability': 1.0}


def test_matched_voyager_scenes_do_not_share_their_despike_settings() -> None:
    """Changing one scene's despike probability leaves other scenes and later ones alone."""
    first = matched_scene('C1', 'sky', 'vgiss_2_nac', 0.48, size_vu=(1000, 1000))
    first['artifacts']['despike']['probability'] = 0.0
    second = matched_scene('C2', 'sky', 'vgiss_2_nac', 0.48, size_vu=(1000, 1000))
    assert second['artifacts']['despike'] == {'probability': 1.0}


def test_a_matched_cassini_scene_carries_no_voyager_archive_processing() -> None:
    """The archive processing is the Voyager product's, so another camera's twin lacks it."""
    scene = matched_scene('N1', 'sky', 'coiss_calib_nac', 0.5, size_vu=(256, 256))
    assert 'despike' not in scene['artifacts']


def test_a_bias_subtracted_product_clips_at_the_full_scale_less_its_bias() -> None:
    """The level of a product with 542 DN subtracted is the 12-bit full scale less 542."""
    assert saturation_level('nhlorri', bias_subtracted_dn=542.0) == 4095.0 - 542.0


def test_a_product_that_carries_its_bias_clips_at_the_full_scale() -> None:
    """A product that carries its bias clips at the camera's own full scale."""
    assert saturation_level('nhlorri') == 4095.0


def test_a_bias_subtracted_product_with_an_unrecorded_bias_has_no_level() -> None:
    """The saturated fraction is left unmeasured when the subtracted bias is NaN."""
    assert math.isnan(saturation_level('nhlorri', bias_subtracted_dn=math.nan))
