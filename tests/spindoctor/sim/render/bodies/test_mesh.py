"""The mesh renderer's shape cache.

Each body's drawing is cached at the reference center until the cache is cleared.
"""

from dataclasses import replace

import numpy as np
from tests.spindoctor.sim.scenes import lit_body

from spindoctor.sim.render.bodies import mesh as body_mesh
from spindoctor.sim.render.bodies import render as body_render
from spindoctor.sim.render.stages import RenderGrid
from spindoctor.sim.scene.validate import parse_body
from spindoctor.sim.shared.body_view import BodyView


def _render_mesh_body() -> None:
    """Render one mesh body with relief, index 3, onto a 64 x 64 frame."""
    params = {
        'name': 'lump',
        'shape_model': 'polyhedral_mesh',
        'semi_a_px': 20.0,
        'semi_b_px': 18.0,
        'semi_c_px': 16.0,
        'limb_relief_rms': 0.02,
    }
    body_mesh.render_single_mesh_body(
        np.zeros((64, 64)),
        parse_body(params),
        center_v=32.0,
        center_u=32.0,
        semi_a_px=20.0,
        semi_b_px=18.0,
        semi_c_px=16.0,
        illumination_angle=0.0,
        phase_angle=0.5,
        anti_aliasing=0.0,
        body_streams_seed=7,
        body_index=3,
        grid=RenderGrid((64, 64)),
    )


def test_clear_mesh_shape_caches_empties_the_shape_cache() -> None:
    """After a mesh body is drawn, clearing leaves the mesh shape cache empty."""
    _render_mesh_body()
    assert body_mesh._render_mesh_shape_cached.cache_info().currsize > 0
    body_mesh.clear_mesh_shape_caches()
    assert body_mesh._render_mesh_shape_cached.cache_info().currsize == 0


def test_a_thin_mesh_seen_in_perspective_is_drawn_on_its_fine_grid() -> None:
    """A needle-shaped mesh whose bounding sphere reaches the camera is drawn on its fine grid."""
    img = np.zeros((32, 32))
    body = replace(
        lit_body(
            {
                'name': 'needle',
                'shape_model': 'polyhedral_mesh',
                'center_v': 16.0,
                'center_u': 16.0,
                'semi_a_px': 0.05,
                'semi_b_px': 6.0,
                'semi_c_px': 0.05,
                'mesh_lumpiness': 0.0,
            }
        ),
        view=BodyView(5.0),
    )
    mask, _ = body_render.render_single_body(
        img, body, 0.0, shift_u=0.0, body_streams_seed=7, grid=RenderGrid(img.shape)
    )
    assert int(np.sum(mask)) > 0


def test_a_perspective_mesh_inventory_holds_its_projected_extent() -> None:
    """A smooth radius-40 mesh at focal length 55 has inventory bounds that hold its mask."""
    size = 192
    params = {
        'name': 'ball',
        'shape_model': 'polyhedral_mesh',
        'semi_a_px': 40.0,
        'semi_b_px': 40.0,
        'semi_c_px': 40.0,
        'mesh_lumpiness': 0.0,
    }
    mask, info = body_mesh.render_single_mesh_body(
        np.zeros((size, size)),
        parse_body(params),
        center_v=size / 2.0,
        center_u=size / 2.0,
        semi_a_px=40.0,
        semi_b_px=40.0,
        semi_c_px=40.0,
        illumination_angle=0.0,
        phase_angle=0.5,
        anti_aliasing=0.0,
        body_streams_seed=7,
        body_index=0,
        grid=RenderGrid((size, size)),
        view=BodyView(55.0),
    )
    rows = np.flatnonzero(mask.any(axis=1))
    inventory = info['inventory']
    assert inventory['v_min_unclipped'] <= rows[0]
    assert inventory['v_max_unclipped'] >= rows[-1] + 1


def test_a_perspective_mesh_inventory_holds_the_scattered_pose_it_draws() -> None:
    """A mesh drawn at a scattered pose has inventory bounds that hold its mask.

    A smooth 15 x 65 x 15 mesh with a 30 degree pose scatter is not the mesh its scene
    states.  The inventory takes the vertices of the mesh that is drawn.
    """
    size = 192
    params = {
        'name': 'slab',
        'shape_model': 'polyhedral_mesh',
        'semi_a_px': 15.0,
        'semi_b_px': 65.0,
        'semi_c_px': 15.0,
        'mesh_lumpiness': 0.0,
        'pose_scatter': {'sigma_deg': 30.0},
    }
    mask, info = body_mesh.render_single_mesh_body(
        np.zeros((size, size)),
        parse_body(params),
        center_v=size / 2.0,
        center_u=size / 2.0,
        semi_a_px=15.0,
        semi_b_px=65.0,
        semi_c_px=15.0,
        illumination_angle=0.0,
        phase_angle=0.5,
        anti_aliasing=0.0,
        body_streams_seed=7,
        body_index=0,
        grid=RenderGrid((size, size)),
        view=BodyView(200.0),
    )
    rows = np.flatnonzero(mask.any(axis=1))
    inventory = info['inventory']
    # The bounds are the vertices' own, so each lies within the mask's outermost pixel.
    assert inventory['v_min_unclipped'] < rows[0] + 1
    assert inventory['v_max_unclipped'] > rows[-1]
