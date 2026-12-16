"""Unit tests for the navigator's predicted silhouette of a simulated body.

The silhouette on the extended frame is held against a render at the stated center
plus the margin, and its bounding box against the silhouette the same body has on
the frame and against the extent of a circle far larger than the frame.
"""

import math
from typing import Any

import numpy as np
import pytest
from tests.spindoctor.sim.scenes import disc_body, frame_scene, stage_frame

from spindoctor.nav_model.simulated.predicted_body import (
    BODY_PEDESTAL,
    UNLIT_BODY_BRIGHTNESS,
    predicted_canvas_px,
    predicted_coverage,
    predicted_reach_px,
    predicted_silhouette,
    predicted_silhouette_bbox,
    render_predicted_body,
)
from spindoctor.sim.render.bodies import render as body_render
from spindoctor.sim.render.radiance import compose
from spindoctor.sim.render.roll import scene_pointing
from spindoctor.sim.scene import idealized
from spindoctor.sim.scene.boundary import build_nav_params
from spindoctor.sim.scene.idealized import IdealizedBody, NavigatorScene
from spindoctor.sim.shared.body_view import BodyView
from spindoctor.sim.shared.ellipsoid import ellipsoid_coverage, project_ellipsoid
from spindoctor.sim.shared.mesh import render_mesh_body_image

_SHAPE_VU = (200, 240)
_MARGIN_VU = (30, 20)


# Direction of the light in the image plane, in radians, for every body below.
_LIGHT_RAD = math.radians(30.0)


def _mesh_body(**overrides: Any) -> IdealizedBody:
    """A lumpy mesh body off the frame center, at a fractional center."""
    params: dict[str, Any] = {
        'name': 'MOON',
        'shape_model': 'polyhedral_mesh',
        'mesh_lumpiness': 0.45,
        'mesh_seed': 2,
        'center_v': 90.7,
        'center_u': 130.3,
        'semi_a_px': 30.0,
        'semi_b_px': 18.0,
        'semi_c_px': 18.0,
        **overrides,
    }
    return IdealizedBody(**params)


def test_ellipsoid_reach_ignores_the_mesh_keys() -> None:
    """An ellipsoid reaches half again its longest semi-axis, whatever mesh keys it carries."""
    body = _mesh_body(shape_model='ellipsoid', mesh_lumpiness=3.0, mesh_seed=5)
    assert predicted_reach_px(body) == pytest.approx(1.5 * 30.0)


def test_extended_silhouette_keeps_the_sub_pixel_center() -> None:
    """The extended-frame silhouette is the body at its stated center plus the margin.

    The center sits half a pixel past a whole number, where moving it to a whole
    pixel changes which edge pixels the body touches.
    """
    body = _mesh_body(center_v=90.5, center_u=130.5)
    expected = render_predicted_body(
        body,
        _LIGHT_RAD,
        math.radians(45.0),
        shape_vu=(_SHAPE_VU[0] + 2 * _MARGIN_VU[0], _SHAPE_VU[1] + 2 * _MARGIN_VU[1]),
        center_vu=(90.5 + _MARGIN_VU[0], 130.5 + _MARGIN_VU[1]),
    ).silhouette
    got = predicted_silhouette(body, _SHAPE_VU, margin_vu=_MARGIN_VU)
    assert np.array_equal(got, expected)


def test_mesh_coverage_is_the_mesh_renderers_coverage() -> None:
    """A mesh body's predicted coverage is the fraction drawn by the mesh renderer."""
    body = _mesh_body()
    expected = render_mesh_body_image(
        size=_SHAPE_VU,
        center=body.center_vu(_SHAPE_VU),
        semi_axes_px=body.semi_axes_px(),
        spec=body.mesh_spec(),
        illumination_angle=_LIGHT_RAD,
        phase_angle=math.radians(45.0),
        anti_aliasing=1.0,
    ).coverage
    assert np.array_equal(predicted_coverage(body, _SHAPE_VU), expected)


def test_ellipsoid_coverage_is_the_projected_outline() -> None:
    """An ellipsoid occluder's predicted coverage is the coverage of its projection."""
    body = _mesh_body(shape_model='ellipsoid', rotation_z=20.0, sub_observer_lat_deg=15.0)
    semi_a, semi_b, semi_c = body.semi_axes_px()
    expected = ellipsoid_coverage(
        project_ellipsoid(
            _SHAPE_VU,
            body.center_vu(_SHAPE_VU),
            semi_a,
            semi_b_px=semi_b,
            semi_c_px=semi_c,
            rotation_z=math.radians(20.0),
            sub_observer_lat=math.radians(15.0),
            anti_aliasing=1.0,
        )
    )
    assert np.array_equal(predicted_coverage(body, _SHAPE_VU), expected)


def test_bbox_bounds_the_silhouette_on_the_frame() -> None:
    """For a body inside the frame the box is exactly its frame silhouette's bounds."""
    body = _mesh_body()
    vs, us = np.nonzero(predicted_silhouette(body, _SHAPE_VU))
    expected = (int(vs.min()), int(vs.max()), int(us.min()), int(us.max()))
    assert predicted_silhouette_bbox(body, _SHAPE_VU, margin_vu=_MARGIN_VU) == expected


def test_bbox_reaches_past_the_frame_edge() -> None:
    """A body over the top-left corner gets a box that starts before row and column 0."""
    body = _mesh_body(center_v=5.0, center_u=5.0)
    bbox = predicted_silhouette_bbox(body, _SHAPE_VU, margin_vu=_MARGIN_VU)
    assert bbox is not None
    assert bbox[0] < 0
    assert bbox[2] < 0


def test_bbox_of_a_planet_beside_the_frame_stops_at_the_extended_frame() -> None:
    """A circle far larger than the frame is boxed where it covers the extended frame.

    The circle of radius 1500 px is centered left of the frame with its right edge
    at column 99.5, so it covers every row of the extended frame and every column
    from the start of the margin to column 99.
    """
    planet = IdealizedBody(
        name='PLANET',
        center_v=100.0,
        center_u=-1400.5,
        semi_a_px=1500.0,
        semi_b_px=1500.0,
        semi_c_px=1500.0,
    )
    bbox = predicted_silhouette_bbox(planet, _SHAPE_VU, margin_vu=_MARGIN_VU)
    assert bbox == (-_MARGIN_VU[0], _SHAPE_VU[0] + _MARGIN_VU[0] - 1, -_MARGIN_VU[1], 99)


def test_silhouette_covers_the_night_side() -> None:
    """At 150 deg phase the predicted silhouette is the outline a face-on light shows.

    The night side carries only the pedestal, so the silhouette must come from the
    outline and not from the brightness.
    """
    body = _mesh_body()
    center_vu = (90.7, 130.3)
    crescent = render_predicted_body(
        body, _LIGHT_RAD, math.radians(150.0), shape_vu=_SHAPE_VU, center_vu=center_vu
    )
    face_on = render_predicted_body(body, _LIGHT_RAD, 0.0, shape_vu=_SHAPE_VU, center_vu=center_vu)
    assert np.array_equal(crescent.silhouette, face_on.image > 0.0)


def test_night_side_carries_the_pedestal() -> None:
    """The night side is the 0.05 pedestal, under a lit maximum of 1.05 and above 0 sky."""
    body = _mesh_body()
    crescent = render_predicted_body(
        body, _LIGHT_RAD, math.radians(150.0), shape_vu=_SHAPE_VU, center_vu=(90.7, 130.3)
    )
    night = crescent.silhouette & ~crescent.lit
    assert night.any()
    assert float(crescent.image[night].min()) == pytest.approx(BODY_PEDESTAL)
    assert float(np.median(crescent.image[night])) == pytest.approx(BODY_PEDESTAL)
    assert float(crescent.image.max()) <= 1.0 + BODY_PEDESTAL
    assert float(crescent.image[~crescent.silhouette].max()) == 0.0


def test_body_with_no_lit_pixel_is_flat() -> None:
    """A body entirely on its night side is a flat 0.01 on the silhouette, as in production."""
    body = _mesh_body()
    dark = render_predicted_body(
        body, _LIGHT_RAD, math.radians(179.9), shape_vu=_SHAPE_VU, center_vu=(90.7, 130.3)
    )
    assert not dark.lit.any()
    assert np.all(dark.image[dark.silhouette] == UNLIT_BODY_BRIGHTNESS)


# A coarse plate scale gives a short focal length.  A body well off the frame's center is seen
# at a large angle off the axis, and its limb stands pixels from the orthographic outline.
_NEAR_CAMERA = {'sky_pixel_scale_arcsec': 500.0}


def _perspective_scene(shape_model: str, **keys: Any) -> tuple[Any, NavigatorScene]:
    """A near-camera frame with one off-axis body, staged, and the navigator's view of it."""
    body = disc_body(250.0, 150.0, 50.0, range_km=1.0e6)
    if shape_model == 'polyhedral_mesh':
        body.update({'shape_model': shape_model, 'mesh_lumpiness': 0.3, 'mesh_seed': 3})
    scene = frame_scene(
        instrument='coiss_wac', size=300, detector=_NEAR_CAMERA, bodies=[body], **keys
    )
    frame = stage_frame(scene)
    return frame, build_nav_params(frame.scene)


def _drawn_body_and_mask(frame: Any) -> tuple[Any, Any]:
    """The renderer's body, with its view, and the mask that it draws."""
    placed = compose._place_bodies(frame, scene_pointing(frame.scene, frame.grid))
    body = placed[0].body
    mask, _ = body_render.render_single_body(
        np.zeros((300, 300)), body, 0.0, shift_u=0.0, body_streams_seed=7, grid=frame.grid
    )
    return body, mask


@pytest.mark.parametrize('shape_model', ['ellipsoid', 'polyhedral_mesh'])
def test_the_predicted_view_is_the_view_the_renderer_draws_through(shape_model: str) -> None:
    """The navigator's view of a body has the focal length and offset the renderer uses."""
    frame, nav = _perspective_scene(shape_model, camera_projection='perspective')
    body, _ = _drawn_body_and_mask(frame)
    assert nav.bodies is not None
    view = nav.bodies[0].perspective_view(nav.camera_projection, (300, 300), nav.rad_per_px())
    assert view == body.view


@pytest.mark.parametrize('mode', ['perspective', 'orthographic'])
def test_an_explicit_projection_builds_no_mesh_to_choose_the_view(
    mode: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An explicit camera projection decides the view without measuring the mesh's reach."""
    frame, nav = _perspective_scene('polyhedral_mesh', camera_projection=mode)
    body, _ = _drawn_body_and_mask(frame)
    assert nav.bodies is not None

    def refuse(*args: Any, **kwargs: Any) -> float:
        raise AssertionError('the mesh reach was measured')

    monkeypatch.setattr(idealized, 'mesh_projected_reach_px', refuse)
    monkeypatch.setattr(body_render, 'mesh_projected_reach_px', refuse)
    view = nav.bodies[0].perspective_view(nav.camera_projection, (300, 300), nav.rad_per_px())
    assert (view is None) == (mode == 'orthographic')
    drawn = body_render.perspective_view(
        body,
        mode=mode,  # type: ignore[arg-type]
        focal_px=1.0 / nav.rad_per_px(),
        axis_dv=0.0,
        axis_du=0.0,
        grid=frame.grid,
    )
    assert (drawn is None) == (mode == 'orthographic')


@pytest.mark.parametrize('shape_model', ['ellipsoid', 'polyhedral_mesh'])
def test_a_perspective_body_is_predicted_where_the_renderer_draws_its_limb(
    shape_model: str,
) -> None:
    """The predicted silhouette of a body drawn in perspective is the drawn silhouette."""
    frame, nav = _perspective_scene(shape_model, camera_projection='perspective')
    _, drawn = _drawn_body_and_mask(frame)
    assert nav.bodies is not None
    body = nav.bodies[0]
    view = body.perspective_view(nav.camera_projection, (300, 300), nav.rad_per_px())
    assert np.array_equal(predicted_silhouette(body, (300, 300), view=view), drawn)


@pytest.mark.parametrize('shape_model', ['ellipsoid', 'polyhedral_mesh'])
def test_the_orthographic_prediction_misses_the_perspective_limb(shape_model: str) -> None:
    """Leaving the view out moves the predicted limb off the drawn one by many pixels."""
    frame, nav = _perspective_scene(shape_model, camera_projection='perspective')
    _, drawn = _drawn_body_and_mask(frame)
    assert nav.bodies is not None
    ortho = predicted_silhouette(nav.bodies[0], (300, 300))
    assert int(np.count_nonzero(ortho != drawn)) > 100


def test_a_body_occluded_in_perspective_hides_the_pixels_it_covers() -> None:
    """The coverage that hides a farther body is the perspective one, not the orthographic one."""
    frame, nav = _perspective_scene('polyhedral_mesh', camera_projection='perspective')
    _, drawn = _drawn_body_and_mask(frame)
    assert nav.bodies is not None
    body = nav.bodies[0]
    view = body.perspective_view(nav.camera_projection, (300, 300), nav.rad_per_px())
    coverage = predicted_coverage(body, (300, 300), view=view)
    assert np.array_equal(coverage > 0.0, drawn)


def test_an_orthographic_scene_gives_no_view() -> None:
    """A scene that asks for the orthographic drawing predicts the orthographic outline."""
    _, nav = _perspective_scene('ellipsoid', camera_projection='orthographic')
    assert nav.bodies is not None
    assert (
        nav.bodies[0].perspective_view(nav.camera_projection, (300, 300), nav.rad_per_px()) is None
    )


def test_auto_gives_a_view_to_a_body_the_renderer_draws_in_perspective() -> None:
    """The scene's default ``auto`` applies the renderer's rule to the navigator's body."""
    frame, nav = _perspective_scene('ellipsoid')
    body, _ = _drawn_body_and_mask(frame)
    assert nav.bodies is not None
    view = nav.bodies[0].perspective_view(nav.camera_projection, (300, 300), nav.rad_per_px())
    assert view == body.view
    assert view is not None


def test_an_unknown_pixel_scale_gives_no_view() -> None:
    """A body without a pixel scale is predicted orthographically, whatever the scene asks."""
    body = _mesh_body()
    assert body.perspective_view('perspective', _SHAPE_VU, 0.0) is None


def test_the_canvas_of_a_perspective_body_is_larger() -> None:
    """A body seen far off the optical axis needs a larger canvas than the orthographic one.

    The mesh's farthest projected vertex, 80 px off the optical axis at focal length 100,
    lies 68.5 px from the center's image.  The canvas is twice that, rounded up, plus 16 px.
    The orthographic canvas is 2 * 45 + 16 px.
    """
    body = _mesh_body()
    assert predicted_canvas_px(body) == 106
    assert predicted_canvas_px(body, BodyView(100.0, 80.0, 0.0)) == 153


def test_a_bounded_mesh_near_the_camera_has_a_finite_reach() -> None:
    """A mesh of radius 70 at focal length 100 reaches 105 px, not the whole grid.

    The sphere of radius 70 is bounded in the image.  Half again its radius reaches the
    camera, so the perspective bound leaves the safety multiplier out.
    """
    body = _mesh_body(mesh_lumpiness=0.0, semi_a_px=70.0, semi_b_px=70.0, semi_c_px=70.0)
    assert predicted_reach_px(body, BodyView(100.0)) == pytest.approx(105.0)


def test_a_mesh_body_that_is_long_along_the_line_of_sight_is_drawn_in_perspective() -> None:
    """The auto rule counts a mesh's depth.  A needle 900 px deep at focal 1000 is perspective."""
    body = _mesh_body(
        mesh_lumpiness=0.0,
        center_v=150.0,
        center_u=150.0,
        semi_a_px=1.0,
        semi_b_px=1.0,
        semi_c_px=900.0,
    )
    assert body.perspective_view('auto', (300, 300), 1.0e-3) is not None


def test_the_reach_of_a_mesh_near_the_camera_holds_every_projected_vertex() -> None:
    """A smooth mesh sphere of radius 99 at focal length 100 projects out to 701.24 px."""
    body = _mesh_body(
        mesh_lumpiness=0.0, mesh_n_lat=128, semi_a_px=99.0, semi_b_px=99.0, semi_c_px=99.0
    )
    assert predicted_reach_px(body, BodyView(100.0)) >= 701.2377


def test_a_flat_mesh_wider_than_the_camera_distance_has_a_finite_reach() -> None:
    """A smooth mesh of semi-axes (65, 65, 10) at focal length 55 reaches 100 px, not the grid.

    The bounding sphere holds the camera, but every vertex is at least 45 px ahead of it.
    """
    body = _mesh_body(
        mesh_lumpiness=0.0, mesh_n_lat=64, semi_a_px=65.0, semi_b_px=65.0, semi_c_px=10.0
    )
    assert predicted_reach_px(body, BodyView(55.0)) < 200.0
