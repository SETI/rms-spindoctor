"""Motion smear: whole-scene and differential per-object-class blur.

These tests cover the line-segment smear kernel (a point becomes a streak of
the right length and direction), the zero-length no-op, and differential smear
(a stars-only entry trails the star field while a body stays sharp).
"""

from typing import Any

import numpy as np
import pytest
from tests.spindoctor.sim.scenes import frame_scene, quiet_noise, stage_frame, star_entry, zero_bias

from spindoctor.sim.render.driver import render_scene
from spindoctor.sim.render.optics.smear import apply_smear, smear_kernel
from spindoctor.sim.render.radiance.compose import compose_scene_radiance
from spindoctor.sim.scene.truth_optics import OpticsSmear


def test_zero_length_kernel_is_none() -> None:
    """A negligible drift produces no kernel (a no-op smear)."""
    assert smear_kernel(0.0, 0.0) is None


def test_kernel_streaks_along_the_motion_direction() -> None:
    """A horizontal drift spreads a point along u, not v."""
    kernel = smear_kernel(0.0, 8.0)
    assert kernel is not None
    v_extent = int(np.count_nonzero(kernel.sum(axis=1) > 1e-6))
    u_extent = int(np.count_nonzero(kernel.sum(axis=0) > 1e-6))
    assert u_extent > v_extent
    assert abs(float(kernel.sum()) - 1.0) < 1e-9


def test_whole_scene_smear_streaks_a_point() -> None:
    """A single point smears into a streak of about the commanded length."""
    frame = stage_frame({'random_seed': 1}, shape=(40, 40))
    frame.signal[20, 20] = 1.0
    apply_smear(frame, smear=[OpticsSmear(dv_px=0.0, du_px=8.0, object_class='all')])
    lit_u = np.where(frame.signal[20, :] > 1e-3)[0]
    assert int(lit_u.max() - lit_u.min()) >= 6
    # The streak stays on its row (no spread along v).
    assert float(frame.signal[18, 20]) < 1e-6


def test_whole_scene_smear_conserves_signal() -> None:
    """Averaging over the drift conserves the interior signal."""
    frame = stage_frame({'random_seed': 1}, shape=(40, 40))
    frame.signal[20, 20] = 1.0
    apply_smear(frame, smear=[OpticsSmear(dv_px=4.0, du_px=0.0, object_class='all')])
    assert abs(float(frame.signal.sum()) - 1.0) < 1e-6


def test_differential_smear_without_layers_raises() -> None:
    """A smear of one class refuses a frame that lacks its per-class layers."""
    frame = stage_frame({'random_seed': 1}, shape=(40, 40))
    with pytest.raises(ValueError, match='per-class layers are unset'):
        apply_smear(frame, smear=[OpticsSmear(dv_px=4.0, du_px=0.0, object_class='stars')])


def test_differential_smear_drops_the_layers() -> None:
    """The smear takes the per-class layers off the frame once it has used them."""
    smear = {'smear': [{'dv_px': 2.0, 'du_px': 0.0, 'object_class': 'stars'}]}
    frame = stage_frame(frame_scene(seed=3, stars=[star_entry(20.0, 20.0, 5.0)], optics=smear))
    compose_scene_radiance(frame)
    apply_smear(frame, smear=frame.settings.smear)
    assert frame.layers is None


def test_whole_scene_smear_draws_no_layers() -> None:
    """A smear of the whole scene leaves the radiance stage's per-class layers unset."""
    smear = {'smear': [{'dv_px': 2.0, 'du_px': 0.0, 'object_class': 'all'}]}
    frame = stage_frame(frame_scene(seed=3, stars=[star_entry(20.0, 20.0, 5.0)], optics=smear))
    compose_scene_radiance(frame)
    assert frame.layers is None


def _star_and_body_scene(*, smear: list[dict[str, Any]] | None) -> dict[str, Any]:
    """A scene with a centered body and an off-center star, optional smear.

    Parameters:
        smear: Smear entries to place in the scene's ``optics`` block, or None
            to leave the block out entirely.

    Returns:
        The scene mapping, ready to render.
    """
    scene = frame_scene(
        size=60,
        seed=5,
        noise=quiet_noise(),
        detector=zero_bias(),
        bodies=[
            {'name': 'B', 'center_v': 40.0, 'center_u': 40.0, 'semi_a_px': 8.0, 'semi_b_px': 8.0}
        ],
        # A faint star (unsaturated at the coiss_nac zero point) so its trail
        # lowers the peak rather than clipping it flat.
        stars=[star_entry(14.0, 14.0, 9.0)],
    )
    if smear is not None:
        scene['optics'] = {'smear': smear}
    return scene


def test_star_layer_render_matches_primary_deposit() -> None:
    """The per-class star layer is pixel-identical to the primary star deposit.

    Differential smear composites the point-source plane from the captured star
    layer, so the layer render must receive every argument the primary deposit
    does (scatter sigma and seed, sky field, roll, flux terms).  Any pass-through
    omission would silently undo that effect for smeared-star scenes; asserting
    exact equality guards the whole argument family at once.
    """
    params = frame_scene(
        seed=11,
        exposure_sec=2.0,
        offset_v=1.5,
        offset_u=-0.5,
        offset_rotation_deg=2.0,
        star_catalog_scatter_px=2.0,
        sky_counts={'a': -0.5, 'b': 0.34, 'density_factor': 30.0},
        stars=[
            star_entry(20.0, 24.0, 4.0, name='A'),
            star_entry(44.0, 40.0, 5.0, name='B', catalog_error_v=1.0),
        ],
        optics={'smear': [{'dv_px': 2.0, 'du_px': 0.0, 'object_class': 'stars'}]},
    )
    frame = stage_frame(params)
    compose_scene_radiance(frame)
    layers = frame.layers
    assert layers is not None
    assert np.array_equal(layers.stars, frame.point_e)


def test_differential_smear_trails_stars_but_not_bodies() -> None:
    """A stars-only smear spreads the star while the body stays sharp."""
    plain, _ = render_scene(_star_and_body_scene(smear=None))
    trailed, _ = render_scene(
        _star_and_body_scene(smear=[{'dv_px': 8.0, 'du_px': 0.0, 'object_class': 'stars'}])
    )
    # The body region is untouched by a stars-only smear.
    body_plain = plain[32:48, 32:48]
    body_trailed = trailed[32:48, 32:48]
    assert np.allclose(body_plain, body_trailed, atol=1e-9)
    # The star peak drops as its flux spreads into a trail.
    assert float(trailed[14, 14]) < float(plain[14, 14])
    trail = int(np.count_nonzero(trailed[:, 14] > 1e-3))
    assert trail >= 6
