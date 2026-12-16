"""Small bodies keep their light, and a body under a pixel across is drawn like a star.

A Lambert sphere of radius R lit at phase angle alpha carries the disc-integrated light
``(2/3) pi R**2 Phi(alpha)`` in units of its normal albedo, with the Lambert phase
function ``Phi(alpha) = (sin(alpha) + (pi - alpha) cos(alpha)) / pi``.  The tests hold a
small body's drawn light to that value, check that the light does not jump where the
point mass takes over, and check that a body far under a pixel across makes the same
image as a star at the same place.
"""

import math
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from tests.spindoctor.sim.scenes import (
    body_scene,
    disc_body,
    lit_body,
    star_entry,
    typed_scene,
)

from spindoctor.sim.instruments.resolvers import resolve_frame_rad_per_px
from spindoctor.sim.render.bodies import mesh as body_mesh
from spindoctor.sim.render.bodies import render as render_module
from spindoctor.sim.render.bodies.atmosphere import HaloScreen
from spindoctor.sim.render.bodies.ellipsoid import render_ellipsoid_body
from spindoctor.sim.render.bodies.placement import (
    LARGE_DRAWINGS_KEPT,
    BodyCanvas,
    BodyCoverage,
    PlacedBody,
    body_canvas,
)
from spindoctor.sim.render.bodies.render import (
    clear_ellipsoid_shape_caches,
    render_single_body,
)
from spindoctor.sim.render.bodies.supersample import (
    FINE_GRID_MAX_PIXELS,
    POINT_MASS_FLOOR_SEMI_AXIS_PX,
    _fine_layout,
    _open_halo_means,
    fits_fine_grid,
    place_supersampled,
)
from spindoctor.sim.render.optics.stage import apply_optics
from spindoctor.sim.render.radiance.compose import compose_scene_radiance
from spindoctor.sim.render.settings import resolve_render_settings
from spindoctor.sim.render.stages import RenderGrid, SimFrame, new_sim_frame
from spindoctor.sim.shared.body_view import BodyView
from spindoctor.sim.shared.ellipsoid import supersampling_scale

_SIZE = 32
# A center off the pixel grid, so the drawing's sub-pixel placement is exercised.
_CENTER_V = 15.37
_CENTER_U = 16.81


def _frame(scene: dict[str, Any], *, optics: bool = False) -> SimFrame:
    """The frame after the radiance stage, and after the optics when asked."""
    typed = typed_scene(scene)
    frame = new_sim_frame(settings=resolve_render_settings(typed), scene=typed)
    compose_scene_radiance(frame)
    if optics:
        apply_optics(frame)
    return frame


def _sphere(radius: float, phase_deg: float, **body: Any) -> dict[str, Any]:
    """A NAC frame holding one Lambert sphere off the pixel grid."""
    return body_scene(
        radius,
        size=_SIZE,
        body={
            'center_v': _CENTER_V,
            'center_u': _CENTER_U,
            'photometric_law': 'lambert',
            **body,
        },
        sun={'illumination_angle': 30.0, 'phase_angle': phase_deg},
    )


def _light(radius: float, phase_deg: float, **body: Any) -> float:
    """A sphere's drawn light, in units of normal albedo times detector pixels."""
    frame = _frame(_sphere(radius, phase_deg, **body))
    return float(np.sum(frame.signal)) / frame.grid.factor**2


def _disc_integrated(radius: float, phase_deg: float) -> float:
    """The disc-integrated light of a Lambert sphere of unit normal albedo."""
    alpha = math.radians(phase_deg)
    phase_function = (math.sin(alpha) + (math.pi - alpha) * math.cos(alpha)) / math.pi
    return 2.0 / 3.0 * math.pi * radius**2 * phase_function


@pytest.mark.parametrize(
    ('radius', 'rel'),
    [(0.05, 3e-3), (0.15, 3e-3), (0.3, 5e-4), (0.5, 5e-4), (0.75, 5e-4), (1.0, 5e-4), (1.5, 5e-4)],
)
def test_a_small_sphere_carries_its_disc_integrated_light(radius: float, rel: float) -> None:
    """A sphere 0.1 to 3 px across carries its disc-integrated light.

    A sphere whose fine grid meets the pixel budget, under about 0.25 px in radius, is
    held to 0.3 percent, and a larger one to 0.05 percent.
    """
    expected = _disc_integrated(radius, 60.0)
    assert _light(radius, 60.0) == pytest.approx(expected, rel=rel)


def test_a_body_far_under_a_pixel_across_is_drawn_once() -> None:
    """A sphere 0.02 px across, whose fine drawing stays small, carries its light."""
    assert _light(0.01, 60.0) == pytest.approx(_disc_integrated(0.01, 60.0), rel=0.05)


@pytest.mark.parametrize('phase_deg', [0.0, 60.0, 120.0])
def test_a_point_like_sphere_carries_its_disc_integrated_light(phase_deg: float) -> None:
    """A sphere 0.3 px across carries its disc-integrated light to 0.3% at each phase."""
    expected = _disc_integrated(0.15, phase_deg)
    assert _light(0.15, phase_deg) == pytest.approx(expected, rel=3e-3)


@pytest.mark.parametrize(
    ('radius', 'psf_sigma'), [(0.1, 0.8), (0.4, 0.8)], ids=['under_a_third_pixel', 'under_a_pixel']
)
def test_a_body_under_a_pixel_across_makes_nearly_the_image_of_a_star(
    radius: float, psf_sigma: float
) -> None:
    """A body under a pixel across, blurred by a PSF, matches a star at its place.

    The body is drawn on a fine grid and averaged to the render grid, which is 4 times
    finer than the detector, so its image differs from a star's by the quantization of
    its position to a render pixel: under 5 percent of the peak.
    """
    frame_keys: dict[str, Any] = {'optics': {'psf': {'sigma_v': psf_sigma, 'sigma_u': psf_sigma}}}
    body_entry = _sphere(radius, 0.0)
    body_entry.update(frame_keys)
    body = _frame(body_entry, optics=True).signal
    star_scene = body_scene(size=_SIZE, **frame_keys)
    star_scene['bodies'] = []
    star_scene['stars'] = [star_entry(_CENTER_V, _CENTER_U, 5.0)]
    star = _frame(star_scene, optics=True).point_e
    peak = float(np.max(star / star.sum()))
    np.testing.assert_allclose(body / body.sum(), star / star.sum(), rtol=0.0, atol=0.05 * peak)


def test_a_body_too_small_for_the_capped_fine_grid_is_a_point_mass_at_its_center_of_light() -> None:
    """A body 0.1 px across in a 600 px frame deposits its light at one point.

    The box holds the whole frame, so the pixel budget holds the factor to a few, and the
    body's shortest semi-axis spans under one fine pixel.  The drawing, a single fine
    pixel of light, goes to the center of that pixel as a point deposit, which spreads
    over at most four render pixels.
    """
    factors: list[int] = []

    def place(
        _body: Any,
        *,
        image_shape: tuple[int, int],
        center_v: float,
        center_u: float,
        grid: RenderGrid,
    ) -> PlacedBody:
        """Draw 4 units of light in the fine pixel holding the body's center."""
        factors.append(grid.factor)
        light = np.zeros(image_shape)
        light[int(center_v), int(center_u)] = 4.0
        box = (slice(0, image_shape[0]), slice(0, image_shape[1]))
        return PlacedBody(light=light, coverage=BodyCoverage(box[0], box[1], np.zeros(image_shape)))

    placed = place_supersampled(
        lit_body(disc_body(_CENTER_V, _CENTER_U, 0.05)),
        center_v=_CENTER_V,
        center_u=_CENTER_U,
        reach_px=11_500.0,
        body_reach_px=600.0,
        place=place,
        grid=RenderGrid((600, 600)),
        image_shape=(600, 600),
        margin=0,
        psf_sigma=0.8,
    )
    factor = factors[0]
    light = placed.light
    rows = np.arange(light.shape[0]) + placed.coverage.box_v.start + 0.5
    centroid_v = float(np.sum(light.sum(axis=1) * rows) / light.sum())
    fraction = (_CENTER_V * factor) % 1.0
    assert factor * 0.05 < POINT_MASS_FLOOR_SEMI_AXIS_PX
    assert int(np.count_nonzero(light)) <= 4
    assert float(light.sum()) == pytest.approx(4.0 / factor**2, rel=1e-12)
    assert centroid_v == pytest.approx(_CENTER_V + (0.5 - fraction) / factor, abs=1e-9)


def test_a_small_body_covers_its_projected_area() -> None:
    """The coverage of a body 1.5 px across sums to its projected area."""
    image = np.zeros((_SIZE, _SIZE))
    body = lit_body(disc_body(_CENTER_V, _CENTER_U, 0.75))
    _mask, info = render_single_body(
        image, body, 0.0, shift_u=0.0, body_streams_seed=7, grid=RenderGrid(image.shape)
    )
    covered = float(np.sum(info['coverage'].coverage))
    assert covered == pytest.approx(math.pi * 0.75**2, rel=0.01)


def test_a_small_hazy_body_keeps_the_light_of_its_haze() -> None:
    """A hazy body 1 px across gives the light of the same body drawn 10 px across.

    The haze's scale height shrinks with the body, so the two differ only in size, and
    the light scales with the area.
    """
    small = _light(0.5, 30.0, atmosphere={'scale_height_px': 0.1, 'tau_ref': 0.5})
    large = _light(5.0, 30.0, atmosphere={'scale_height_px': 1.0, 'tau_ref': 0.5})
    assert small * 100.0 == pytest.approx(large, rel=0.01)


def test_a_clear_tall_atmosphere_does_not_unsample_a_tiny_body() -> None:
    """A 0.1 px body under a clear 1000 px atmosphere keeps its light in an 800 px frame.

    The tall atmosphere enlarges the drawing box, so the box cap lowers the factor to
    2, which misses every raster sample of the body; the body is drawn on its own box.
    """
    size = 800
    body = {
        'center_v': 400.0,
        'center_u': 400.0,
        'photometric_law': 'lambert',
    }
    clear = {'scale_height_px': 1000.0, 'tau_ref': 0.0}
    sun = {'illumination_angle': 30.0, 'phase_angle': 60.0}
    frames = [
        _frame(body_scene(0.05, size=size, body={**body, **extra}, sun=sun))
        for extra in ({}, {'atmosphere': clear})
    ]
    plain, hazy = (float(np.sum(f.signal)) / f.grid.factor**2 for f in frames)
    assert hazy == pytest.approx(plain, rel=3e-3)
    assert hazy == pytest.approx(_disc_integrated(0.05, 60.0), rel=3e-3)


def test_the_halo_means_carry_the_open_weighted_light_of_a_partly_covered_pixel() -> None:
    """Covering a render pixel by its mean coverage gives the mean of the open halo light."""
    open_fraction = np.array([[1.0, 0.0], [1.0, 1.0]])
    emission = np.array([[4.0, 9.0], [2.0, 2.0]])
    halo = HaloScreen(
        emission=emission,
        transmission=np.ones_like(emission),
        box_v=slice(0, 2),
        box_u=slice(0, 2),
        mask=np.ones(emission.shape, dtype=bool),
    )
    mean_emission, _transmission = _open_halo_means(halo, open_fraction, 2)
    assert 0.75 * mean_emission[0, 0] == pytest.approx(2.0)


def test_a_halo_reaching_far_past_the_frame_keeps_the_fine_grid_within_its_budget() -> None:
    """A halo reaching 11,500 px from a body in a 32 px frame is drawn on at most the budget."""
    rows, cols, factor = _fine_layout(
        _CENTER_V,
        _CENTER_U,
        reach_px=11_500.0,
        body_reach_px=1.0,
        semi_axis_px=1.0,
        image_shape=(_SIZE, _SIZE),
        margin=0,
        step=1,
    )
    fine_pixels = (rows.stop - rows.start) * (cols.stop - cols.start) * factor**2
    assert fine_pixels <= FINE_GRID_MAX_PIXELS


def _hazy_frame(size_u: int, center_u: float) -> SimFrame:
    """A frame ``size_u`` columns wide holding a hazy body 2 px across at ``center_u``."""
    return _frame(
        body_scene(
            1.0,
            size=(_SIZE, size_u),
            body={
                'center_v': _CENTER_V,
                'center_u': center_u,
                'photometric_law': 'lambert',
                'atmosphere': {'scale_height_px': 2.0, 'tau_ref': 1.0},
            },
            sun={'illumination_angle': 30.0, 'phase_angle': 30.0},
        )
    )


@pytest.mark.parametrize('off_frame_px', [0.5, 6.0])
def test_a_halo_reaching_into_the_frame_matches_the_same_part_of_a_wider_frame(
    off_frame_px: float,
) -> None:
    """A hazy body at the frame's edge lights the frame as a wider frame shows it.

    The body, 1 px in radius, sits ``off_frame_px`` before the first column, so its halo
    is cut to the frame; at 0.5 px part of the body falls on the frame and at 6 px none
    of it does.  The wider frame holds the whole halo, and its last 32 columns are the
    narrow frame.  The two frames draw the body at different fine factors, so its own
    pixels agree to 0.5 percent.
    """
    narrow = _hazy_frame(_SIZE, -off_frame_px).signal
    wide = _hazy_frame(3 * _SIZE, 2 * _SIZE - off_frame_px).signal
    assert float(np.sum(narrow)) > 0.0
    np.testing.assert_allclose(narrow, wide[:, 2 * _SIZE :], rtol=5e-3, atol=1e-6)


def test_a_halo_cut_to_the_frame_is_drawn_on_a_canvas_within_the_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The canvas a cut halo is drawn on holds at most the fine-pixel budget."""
    sizes: list[int] = []

    def recording_canvas(*args: Any, **kwargs: Any) -> BodyCanvas:
        """The canvas ``body_canvas`` gives, its size recorded."""
        canvas = body_canvas(*args, **kwargs)
        sizes.append(
            (canvas.rows.stop - canvas.rows.start) * (canvas.cols.stop - canvas.cols.start)
        )
        return canvas

    monkeypatch.setattr(render_module, 'body_canvas', recording_canvas)
    _hazy_frame(_SIZE, -6.0)
    assert max(sizes) <= FINE_GRID_MAX_PIXELS


def test_a_small_cratered_body_keeps_its_surface_when_it_moves() -> None:
    """A cratered body 2.4 px across carries the same light a fifth of a pixel away.

    Lambert shading at a 60 degree phase makes the craters change the body's light, so
    the comparison sees where the craters are.

    The body takes the range at which its table radius spans 1.2 px, so a move of the
    center is a move of the ray to it. The view ray turns by up to the move times the
    frame's angle per pixel, here 0.2 px in each axis, and the Lambert light changes by
    at most ``tan(i)`` times that turn, with ``i`` the 30 degree illumination angle.
    That bound, about 1e-6, is the comparison's tolerance beside the 1e-9 of rounding.
    """

    def light(center: float, *, crater_fill: float) -> float:
        """The light of the body centered at ``center`` on both axes."""
        scene = body_scene(
            1.2,
            size=_SIZE,
            body={
                'center_v': center,
                'center_u': center,
                'photometric_law': 'lambert',
                'crater_fill': crater_fill,
                'crater_max_radius': 0.25,
            },
            sun={'illumination_angle': 30.0, 'phase_angle': 60.0},
        )
        return float(np.sum(_frame(scene).signal))

    cratered = light(15.7, crater_fill=0.5)
    assert cratered != pytest.approx(light(15.7, crater_fill=0.0), rel=1e-3)
    turn = math.hypot(0.2, 0.2) * resolve_frame_rad_per_px('coiss_nac', 1)
    tolerance = math.tan(math.radians(30.0)) * turn + 1e-9
    assert light(15.9, crater_fill=0.5) == pytest.approx(cratered, rel=tolerance)


def test_an_ellipsoid_long_along_the_line_of_sight_is_drawn_by_its_outline() -> None:
    """An ellipsoid 0.1 px across and 16 px deep gives the light of one 400 times larger.

    Its outline is a disc 0.1 px across, so it is drawn as a small body, and its light
    scales with the outline's area.
    """

    def light(scale: float, size: int) -> float:
        """The light of the ellipsoid scaled by ``scale`` in a frame ``size`` px square."""
        scene = body_scene(
            0.05 * scale,
            size=size,
            body={
                'center_v': size / 2.0 - 0.63,
                'center_u': size / 2.0 + 0.81,
                'photometric_law': 'lambert',
                'semi_c_px': 8.0 * scale,
            },
        )
        # The large body is 3,200 px deep.  A perspective camera would foreshorten it.
        scene['camera_projection'] = 'orthographic'
        return float(np.sum(_frame(scene).signal))

    assert light(1.0, _SIZE) == pytest.approx(light(400.0, 2 * _SIZE) / 400.0**2, rel=0.02)


def test_small_body_drawings_stay_out_of_the_cache_of_frame_shapes() -> None:
    """Small bodies drawn at three phases leave the cache of shapes drawn on the frame empty."""
    clear_ellipsoid_shape_caches()
    for phase_deg in (10.0, 20.0, 30.0):
        _frame(_sphere(0.3, phase_deg))
    assert render_module._render_ellipsoid_shape_cached.cache_info().currsize == 0


def test_small_body_drawings_fill_the_large_cache_only_to_its_bound() -> None:
    """Small bodies drawn at three phases keep as many drawings as the large cache holds."""
    clear_ellipsoid_shape_caches()
    for phase_deg in (10.0, 20.0, 30.0):
        _frame(_sphere(0.3, phase_deg))
    assert render_module._render_large_ellipsoid_cached.cache_info().currsize == (
        LARGE_DRAWINGS_KEPT
    )


def test_small_mesh_drawings_stay_out_of_the_cache_of_frame_shapes() -> None:
    """Small mesh bodies drawn at three phases leave the mesh cache of frame shapes empty."""
    body_mesh.clear_mesh_shape_caches()
    for phase_deg in (10.0, 20.0, 30.0):
        scene = body_scene(
            0.3,
            size=_SIZE,
            body={'shape_model': 'polyhedral_mesh'},
            sun={'illumination_angle': 0.0, 'phase_angle': phase_deg},
        )
        _frame(scene)
    assert body_mesh._render_mesh_shape_cached.cache_info().currsize == 0


def test_a_thin_small_body_covers_its_projected_area() -> None:
    """The coverage of an outline 15.8 px long and 0.1 px wide sums to its area to 2%."""
    image = np.zeros((_SIZE, _SIZE))
    entry = disc_body(_CENTER_V, _CENTER_U, 0.05)
    entry['semi_a_px'] = 7.9
    _mask, info = render_single_body(
        image,
        lit_body(entry),
        0.0,
        shift_u=0.0,
        body_streams_seed=7,
        grid=RenderGrid(image.shape),
    )
    covered = float(np.sum(info['coverage'].coverage))
    assert covered == pytest.approx(math.pi * 7.9 * 0.05, rel=0.02)


def test_a_lumpy_small_mesh_body_is_drawn_whole() -> None:
    """A mesh body at the largest lumpiness gives the light of one 10 times larger.

    The fine box is sized by the mesh's farthest vertex, so none of the body is cut off.
    """

    def light(scale: float, size: int) -> float:
        """The light of the body scaled by ``scale`` in a frame ``size`` px square."""
        scene = body_scene(
            scale,
            size=size,
            body={
                'center_v': size / 2.0 - 0.63,
                'center_u': size / 2.0 + 0.81,
                'shape_model': 'polyhedral_mesh',
                'mesh_lumpiness': 1.0,
                'mesh_seed': 303,
            },
        )
        return float(np.sum(_frame(scene).signal))

    assert light(1.0, _SIZE) == pytest.approx(light(10.0, 5 * _SIZE) / 100.0, rel=5e-3)


def test_a_small_mesh_in_perspective_sizes_its_box_by_the_projected_reach() -> None:
    """A smooth mesh sphere of radius 7 at focal length 8337 and offset 4168 reaches 9.75 px.

    The box that holds the drawing is sized from this reach, the farthest projected vertex
    plus the margin of its extents, which is larger than the radius the orthographic drawing
    reaches.
    """
    raw = disc_body(64.0, 64.0, 7.0, shape_model='polyhedral_mesh', mesh_lumpiness=0.0)
    body = replace(lit_body(raw), view=BodyView(8337.0, 4168.0, 0.0))
    reach, body_reach = render_module._small_body_reach(
        body, body_streams_seed=1, body_index=0, grid=RenderGrid((128, 128), 1)
    )
    flat, _ = render_module._small_body_reach(
        lit_body(raw), body_streams_seed=1, body_index=0, grid=RenderGrid((128, 128), 1)
    )
    assert reach == pytest.approx(9.753254, abs=1e-5)
    assert body_reach == pytest.approx(reach)
    assert reach > flat + 1.0


def test_a_perspective_mesh_canvas_is_sized_by_its_projected_reach(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A smooth mesh needle of semi-axes 0.05, 0.05, and 7 at focal length 8 reaches 1.1 px.

    The needle's bounding sphere reaches 7 px of the 8 px focal length.  Its image
    reaches 14.5 px.  Its projected vertices stay within 1.1 px of its center.  The canvas
    is sized by the vertices, as the fine grid's budget of a small body is.
    """
    reaches: list[float] = []

    def recording_canvas(*args: Any, **kwargs: Any) -> BodyCanvas:
        """The canvas ``body_canvas`` gives, its reach recorded."""
        reaches.append(kwargs['reach_v'])
        return body_canvas(*args, **kwargs)

    monkeypatch.setattr(body_mesh, 'body_canvas', recording_canvas)
    raw = {
        'name': 'B',
        'center_v': 64.0,
        'center_u': 64.0,
        'semi_a_px': 0.05,
        'semi_b_px': 0.05,
        'semi_c_px': 7.0,
        'shape_model': 'polyhedral_mesh',
        'mesh_lumpiness': 0.0,
    }
    body_mesh.place_mesh_body(
        (128, 128),
        lit_body(raw),
        center_v=64.0,
        center_u=64.0,
        semi_a_px=0.05,
        semi_b_px=0.05,
        semi_c_px=7.0,
        illumination_angle=0.0,
        phase_angle=0.0,
        anti_aliasing=1.0,
        body_streams_seed=1,
        grid=RenderGrid((128, 128), 1),
        body_index=0,
        margin=0,
        box_drawing=False,
        view=BodyView(8.0),
    )
    assert max(reaches) == pytest.approx(1.10195, abs=1e-4)


def test_a_flat_perspective_ellipsoid_wider_than_the_camera_distance_has_a_finite_reach() -> None:
    """A disc of semi-axes 10000, 10000, and 100 at focal length 8337 reaches about 10000 px.

    Its crater plane is sized from this reach, so a sentinel reach would enumerate a plane
    of two billion columns.
    """
    raw = {
        'name': 'B',
        'center_v': 64.0,
        'center_u': 64.0,
        'semi_a_px': 10000.0,
        'semi_b_px': 10000.0,
        'semi_c_px': 100.0,
    }
    body = replace(lit_body(raw), view=BodyView(8337.0))
    reach_v, reach_u = render_module._ellipsoid_reach(body, None, relief_seed=0)
    assert reach_v == reach_u
    assert 10000.0 < reach_v < 10100.0


def test_a_needle_ellipsoid_near_the_camera_reaches_by_its_own_cone() -> None:
    """A needle of semi-axes 2, 2, and 999.99 at focal length 1000 reaches a few pixels.

    Its bounding sphere nearly touches the camera and reaches 223,605 px.  A fine box
    drawn to that reach would be hundreds of thousands of pixels wide.  The body's own cone
    is far narrower.
    """
    raw = {
        'name': 'B',
        'center_v': 64.0,
        'center_u': 64.0,
        'semi_a_px': 2.0,
        'semi_b_px': 2.0,
        'semi_c_px': 999.99,
    }
    body = replace(lit_body(raw), view=BodyView(1000.0))
    reach_v, reach_u = render_module._ellipsoid_reach(body, None, relief_seed=0)
    assert reach_v == reach_u
    assert reach_v < 1000.0


def test_a_small_body_whose_perspective_image_is_unbounded_is_drawn_on_the_frame() -> None:
    """A radius-7 ellipsoid 10 px from the camera and 20 px off the axis has an unbounded image.

    Its cone of sight crosses the horizon, so its reach is the whole-grid marker.  The body
    is drawn as a large one is, on the part of its image held by the frame.  A fine box of
    the marker's size is not allocated.
    """
    image = np.zeros((128, 128))
    body = replace(lit_body(disc_body(64.0, 64.0, 7.0)), view=BodyView(10.0, 20.0, 0.0))
    mask, _info = render_single_body(
        image,
        body,
        0.0,
        shift_u=0.0,
        body_streams_seed=1,
        grid=RenderGrid(image.shape),
        psf_sigma=0.0,
    )
    assert mask.any()
    assert float(image.sum()) > 0.0


@pytest.mark.parametrize(
    'keys',
    [
        pytest.param({'rotation_z': 90.0}, id='rotated_ellipsoid'),
        pytest.param({'shape_model': 'polyhedral_mesh', 'mesh_lumpiness': 0.0}, id='mesh'),
    ],
)
def test_a_thin_perspective_body_magnified_to_a_disc_is_lit_where_it_is_covered(
    keys: dict[str, Any],
) -> None:
    """A needle of semi-axes 6, 0.05, and 0.1 at focal length 5 and offset 50 is not a point.

    Its image is wide, so it is drawn as the resolved body it is.  Its outline is measured
    in perspective at the body's own rotation, and a mesh's is measured from its projected
    vertices, so every covered pixel is lit.

    Parameters:
        keys: The body keys that pose it.
    """
    image = np.zeros((128, 128))
    raw = disc_body(64.0, 64.0, 1.0, **keys)
    raw.update(semi_a_px=6.0, semi_b_px=0.05, semi_c_px=0.1)
    body = replace(lit_body(raw), view=BodyView(5.0, 0.0, 50.0))
    mask, _info = render_single_body(
        image,
        body,
        0.0,
        shift_u=0.0,
        body_streams_seed=1,
        grid=RenderGrid(image.shape),
        psf_sigma=0.0,
    )
    assert int(np.count_nonzero(image)) == int(mask.sum())
    assert int(mask.sum()) > 100


def test_a_small_mesh_across_the_camera_plane_is_refused() -> None:
    """A radius-7 mesh 10 px from the camera and 20 px off the axis reaches behind the camera."""
    image = np.zeros((128, 128))
    keys: dict[str, Any] = {'shape_model': 'polyhedral_mesh', 'mesh_lumpiness': 0.0}
    body = replace(lit_body(disc_body(64.0, 64.0, 7.0, **keys)), view=BodyView(10.0, 20.0, 0.0))
    with pytest.raises(ValueError, match='mesh crosses the camera plane'):
        render_single_body(
            image,
            body,
            0.0,
            shift_u=0.0,
            body_streams_seed=1,
            grid=RenderGrid(image.shape),
            psf_sigma=0.0,
        )


@pytest.mark.parametrize('keys', [{}, {'shape_model': 'polyhedral_mesh', 'mesh_lumpiness': 0.0}])
def test_a_small_body_whose_perspective_image_is_finite_but_huge_is_drawn_on_the_frame(
    keys: dict[str, Any],
) -> None:
    """A radius-7 body 10 px from the camera and 10.2 px off the axis reaches thousands of px.

    Its image is bounded, but a fine box that holds it would be too large to draw.
    The body is drawn on the part of its image held by the frame instead.

    Parameters:
        keys: The body keys that choose an ellipsoid or a mesh.
    """
    image = np.zeros((128, 128))
    grid = RenderGrid(image.shape)
    body = replace(lit_body(disc_body(64.0, 64.0, 7.0, **keys)), view=BodyView(10.0, 10.2, 0.0))
    reach = render_module._small_body_reach(body, body_streams_seed=1, body_index=0, grid=grid)
    assert not fits_fine_grid(max(reach))
    mask, _info = render_single_body(
        image, body, 0.0, shift_u=0.0, body_streams_seed=1, grid=grid, psf_sigma=0.0
    )
    assert mask.any()


def test_a_haze_the_camera_does_not_bound_keeps_the_solid_bodys_coverage() -> None:
    """A 0.05 px sphere under a haze reaching the camera keeps the coverage a far camera gives.

    The camera stands 20 px from the body, so the haze's bounding sphere reaches it.  The
    haze is not bounded in the image.  The sphere itself is bounded and is drawn on its own
    fine grid.  Its coverage is that of the same body seen from 100,000 px, where the haze is
    bounded.
    """

    def coverage(focal: float) -> float:
        """The summed coverage of the hazy sphere seen from ``focal`` px."""
        image = np.zeros((_SIZE, _SIZE))
        haze = {'scale_height_px': 2.0, 'tau_ref': 1.0}
        body = replace(lit_body(disc_body(16.0, 16.0, 0.05, atmosphere=haze)), view=BodyView(focal))
        _mask, info = render_single_body(
            image, body, 0.0, shift_u=0.0, body_streams_seed=1, grid=RenderGrid(image.shape)
        )
        return float(np.sum(info['coverage'].coverage))

    assert coverage(20.0) > 0.0
    assert coverage(20.0) == pytest.approx(coverage(100_000.0), rel=1e-6)


def test_an_unbounded_small_body_with_craters_lays_them_out_on_the_frame() -> None:
    """A radius-7 body 10 px from the camera with craters is drawn without a huge plane.

    Its reach is the whole-grid marker.  The craters are laid out on the frame, since a
    plane of the marker's size would need billions of rows.
    """
    image = np.zeros((128, 128))
    body = replace(
        lit_body(disc_body(64.0, 64.0, 7.0, crater_fill=0.5, crater_scale_km=1.0)),
        view=BodyView(10.0, 20.0, 0.0),
    )
    mask, _info = render_single_body(
        image,
        body,
        0.0,
        shift_u=0.0,
        body_streams_seed=1,
        grid=RenderGrid(image.shape),
        psf_sigma=0.0,
    )
    assert mask.any()


def test_a_thin_mesh_seen_face_on_spreads_its_light_over_its_outline() -> None:
    """A mesh 6 px across and 0.001 px deep is not a point mass: its light fills its disc."""
    image = np.zeros((_SIZE, _SIZE))
    params = {
        'name': 'm',
        'center_v': 16.5,
        'center_u': 16.5,
        'semi_a_px': 3.0,
        'semi_b_px': 3.0,
        'semi_c_px': 0.001,
        'shape_model': 'polyhedral_mesh',
    }
    _mask, info = render_single_body(
        image,
        lit_body(params),
        0.0,
        shift_u=0.0,
        body_streams_seed=1,
        grid=RenderGrid(image.shape),
        psf_sigma=1.0,
    )
    lit = int(np.count_nonzero(image))
    covered = int(np.count_nonzero(info['coverage'].coverage))
    assert lit == covered
    assert float(image.max()) < 2.0


def test_a_fine_box_at_factor_one_keeps_the_rasterizers_working_grid_within_the_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A wide halo's box at fine factor 1 is rasterized on at most the fine-pixel budget."""
    work: list[int] = []
    drawn = render_ellipsoid_body

    def recording_draw(shape: tuple[int, int], *args: Any, **kwargs: Any) -> Any:
        """The ellipsoid drawing, its working grid's size recorded."""
        spec = args[1]
        scale = supersampling_scale(spec.anti_aliasing)
        work.append(shape[0] * shape[1] * scale**2)
        return drawn(shape, *args, **kwargs)

    monkeypatch.setattr(render_module, 'render_ellipsoid_body', recording_draw)
    _frame(
        body_scene(
            1.0,
            size=1024,
            body={
                'center_v': 512.37,
                'center_u': 512.81,
                'photometric_law': 'lambert',
                'atmosphere': {'scale_height_px': 100.0, 'tau_ref': 1.0},
            },
            sun={'illumination_angle': 30.0, 'phase_angle': 30.0},
        )
    )
    assert work
    assert max(work) <= FINE_GRID_MAX_PIXELS


class _HalfShadow:
    """A stand-in for the rings' shadow: half the light 2 px below the center, none above."""

    def transmission(self, dv: np.ndarray, du: np.ndarray, *, width: float = 1.0) -> np.ndarray:
        """Return 0.2 for pixels 2 render pixels or more below the center, else 1."""
        return np.where(dv >= 2.0, 0.2, 1.0) + 0.0 * du


def _ring_shadowed_flux_ratio(monkeypatch: pytest.MonkeyPatch, *, supersampled: bool) -> float:
    """Return the light a body keeps inside the stand-in shadow, as a share of its light."""
    monkeypatch.setattr(render_module, 'is_small_body', lambda body: supersampled)
    fluxes = []
    for caster in (None, _HalfShadow()):
        image = np.zeros((_SIZE, _SIZE))
        body = lit_body(disc_body(_SIZE / 2, _SIZE / 2, 6.0))
        render_single_body(
            image,
            body,
            0.0,
            shift_u=0.0,
            body_streams_seed=7,
            grid=RenderGrid(image.shape),
            ring_shadow=caster,  # type: ignore[arg-type]
        )
        fluxes.append(float(image.sum()))
    return fluxes[1] / fluxes[0]


def test_a_small_body_in_the_ring_shadow_is_dimmed_as_a_large_one_is(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The same body, drawn on a fine grid or on the render grid, keeps the same light.

    The shadow's step is 2 render pixels below the center.  On the fine grid the step
    falls at the same place on the planet only if the drawing's pixels are converted to
    render pixels first.
    """
    on_render_grid = _ring_shadowed_flux_ratio(monkeypatch, supersampled=False)
    on_fine_grid = _ring_shadowed_flux_ratio(monkeypatch, supersampled=True)
    assert on_render_grid < 0.9
    assert on_fine_grid == pytest.approx(on_render_grid, abs=0.02)


def test_a_needle_pointing_at_the_camera_is_drawn_by_its_projected_outline() -> None:
    """A needle 0.05 px across and 99.9999875 px deep at focal length 100 fills the frame.

    Its orthographic outline is a point, but the camera looks down its length from a hair
    off its tip, so its image covers every pixel.  The light lands on the whole image, not on the
    four pixels around the center a point deposit gives.
    """
    raw = {
        'name': 'B',
        'center_v': 64.0,
        'center_u': 64.0,
        'semi_a_px': 0.05,
        'semi_b_px': 0.05,
        'semi_c_px': 99.9999875,
    }
    body = replace(lit_body(raw), view=BodyView(100.0))
    image = np.zeros((128, 128))
    mask, _info = render_single_body(
        image,
        body,
        0.0,
        shift_u=0.0,
        body_streams_seed=1,
        grid=RenderGrid(image.shape),
        psf_sigma=0.0,
    )
    assert int(np.count_nonzero(mask)) == mask.size
    assert int(np.count_nonzero(image)) > 0.9 * image.size


def test_a_perspective_mesh_far_under_a_pixel_across_keeps_its_light() -> None:
    """A smooth mesh of radius 0.005 px at focal length 10000 draws light, as it does flat.

    The fine grid is sized by the outline's narrowest width, without the margin that pads
    the bounds, so the body is sampled finely enough to land on its pixels.
    """
    raw = disc_body(16.0, 16.0, 0.005, shape_model='polyhedral_mesh', mesh_lumpiness=0.0)
    image = np.zeros((32, 32))
    render_single_body(
        image,
        replace(lit_body(raw), view=BodyView(10000.0)),
        0.0,
        shift_u=0.0,
        body_streams_seed=7,
        grid=RenderGrid(image.shape),
    )
    assert float(np.sum(image)) > 0.0


def test_a_tilted_thin_perspective_ellipsoid_is_drawn_with_its_orthographic_light() -> None:
    """A 7.9 by 0.01 needle turned 45 degrees draws about the light of its flat drawing.

    Sampling by the narrowest bounding-box dimension covers nearly twice the area.
    """
    raw = disc_body(16.0, 16.0, 0.01)
    raw.update(semi_a_px=7.9, semi_b_px=0.01, semi_c_px=0.01, rotation_z=45.0)

    def light(view: BodyView | None) -> float:
        """The light of the body in a view, flat when None."""
        image = np.zeros((32, 32))
        render_single_body(
            image,
            replace(lit_body(raw), view=view),
            0.0,
            shift_u=0.0,
            body_streams_seed=7,
            grid=RenderGrid(image.shape),
        )
        return float(np.sum(image))

    assert light(BodyView(300.0)) == pytest.approx(light(None), rel=0.25)
