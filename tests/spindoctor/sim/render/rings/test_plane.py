"""The ring plane's pixel coordinates, bounding boxes, and flat indices."""

import numpy as np

from spindoctor.sim.render.rings.plane import (
    BoxIndex,
    RadialReach,
    RingDrawing,
    exact_radius_of,
    pixel_floor_radius,
)
from spindoctor.sim.render.stages import RenderGrid
from spindoctor.sim.shared.ring_projection import RingProjection


def _drawing(projection: RingProjection) -> RingDrawing:
    """A 5 by 5 drawing centered on pixel (2, 2)."""
    return RingDrawing(
        shape=(5, 5),
        center_v=2.5,
        center_u=2.5,
        projection=projection,
        grid=RenderGrid((5, 5)),
        km_per_pixel=1.0,
        epoch=0.0,
        time=0.0,
    )


def test_an_orthographic_view_needs_no_exact_radius() -> None:
    """The neighbor model is exact for an orthographic view, so the drawing carries None."""
    assert exact_radius_of(_drawing(RingProjection(30.0, 0.0))) is None


def test_a_perspective_view_gives_the_radius_at_the_ring_center() -> None:
    """The true radius at the ring's center pixel is the center's own, 0."""
    radius_at = exact_radius_of(_drawing(RingProjection(30.0, 0.0, distance=40.0)))
    assert radius_at is not None
    assert float(radius_at(np.array([2.0]), np.array([2.0]))[0]) == 0.0


def test_the_floor_radius_of_the_central_pixel_is_zero() -> None:
    """A pixel whose footprint holds the ring center has no distance to it."""
    floor = pixel_floor_radius(slice(0, 5), slice(0, 5), 2.5, 2.5)
    assert floor[2, 2] == 0.0


def test_the_floor_radius_of_a_pixel_along_a_row_is_its_offset_less_the_half_footprint() -> None:
    """Two pixels out along u, the nearest point is 1.5 pixels from the center."""
    floor = pixel_floor_radius(slice(2, 3), slice(4, 5), 2.5, 2.5)
    assert floor[0, 0] == 1.5


def test_the_reach_box_bounds_the_pixels_within_a_radius() -> None:
    """The box of radii at most 1 holds the rows and columns that reach that low."""
    r = np.hypot(*np.meshgrid(np.arange(5.0) - 2.0, np.arange(5.0) - 2.0, indexing='ij'))
    assert RadialReach.of(r).box(1.0) == (slice(1, 4), slice(1, 4))


def test_the_reach_box_is_none_when_every_radius_is_larger() -> None:
    """A feature lying inside every pixel's radius is off the grid."""
    assert RadialReach.of(np.full((4, 4), 5.0)).box(1.0) is None


def test_a_box_index_gives_flat_grid_indices_of_selected_pixels() -> None:
    """A selection inside a box maps to the flat index of its pixel on the whole grid."""
    sel = np.array([[True, False], [False, True]])
    index = BoxIndex(sel=sel, sub_v=slice(1, 3), sub_u=slice(2, 4), size_u=6)
    flat = index.flat(np.array([False, True]))
    assert flat.tolist() == [2 * 6 + 3]
