"""Clearing the star stage's cache.

The star field is cached on its parameters, and
:func:`~spindoctor.sim.render.radiance.stars.clear_star_caches` drops it, so a
determinism test can render it again from scratch.
"""

import numpy as np

from spindoctor.sim.render.radiance import stars
from spindoctor.sim.render.radiance.stars import clear_star_caches, render_stars
from spindoctor.sim.render.stages import RenderGrid
from spindoctor.sim.scene.truth import Star


def test_clear_star_caches_empties_the_star_cache() -> None:
    """After a render fills it, clearing leaves the star cache empty."""
    render_stars(
        np.zeros((32, 32)),
        [Star(v=16.0, u=16.0, vmag=8.0)],
        0.0,
        shift_u=0.0,
        zero_point=1.0e7,
        exposure_sec=1.0,
        psf_sigma=1.0,
        grid=RenderGrid((32, 32)),
    )
    assert stars._render_stars_cached.cache_info().currsize > 0
    clear_star_caches()
    assert stars._render_stars_cached.cache_info().currsize == 0
