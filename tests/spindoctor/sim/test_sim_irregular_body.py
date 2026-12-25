"""Polyhedral irregular-body renderer and navigation-geometry override.

Covers the standalone mesh renderer (shape, pose, shading, determinism), its
hook into the scene render path, and the ``nav_override`` channel that builds
the predicted body from a divergent geometry (the render-vs-navigation
separation the shape-mismatch and pose-disagreement scenarios rely on).
"""

import math
from typing import Any

import numpy as np
import pytest
from scipy import ndimage
from tests.spindoctor.sim.scenes import frame_scene, one_km_pixel_range, quiet_noise, zero_bias

from spindoctor.nav_model import build_models_for_obs
from spindoctor.nav_model.simulated.body import NavModelBodySimulated
from spindoctor.obs.obs_inst_sim import ObsSim
from spindoctor.sim.render.driver import render_scene
from spindoctor.sim.scene.boundary import build_nav_params
from spindoctor.sim.scene.idealized import IdealizedBody
from spindoctor.sim.scene.validate import parse_scene
from spindoctor.sim.shared.mesh import MeshBodyRender, make_irregular_mesh, render_polyhedral_body


def _boundary_radial_cv(mask: np.ndarray) -> float:
    """Coefficient of variation of boundary radius about the silhouette centroid.

    A round body has near-constant boundary radius (cv ~ 0); surface relief
    raises it.
    """
    boundary = mask & ~ndimage.binary_erosion(mask)
    ys, xs = np.nonzero(boundary)
    cv_ = float(ys.mean())
    cu_ = float(xs.mean())
    radii = np.hypot(ys - cv_, xs - cu_)
    return float(radii.std() / radii.mean())


def _render(
    lumpiness: float,
    *,
    pose: tuple[float, float, float] = (0.0, 0.0, 0.0),
    illumination_angle: float = 0.0,
) -> MeshBodyRender:
    """Render a single equal-axis mesh body (a sphere when lumpiness is 0)."""
    mesh = make_irregular_mesh(lumpiness=lumpiness, seed=4)
    return render_polyhedral_body(
        size=(96, 96),
        center=(48.0, 48.0),
        mesh=mesh,
        semi_axes_px=(34.0, 34.0, 34.0),
        pose_euler_deg=pose,
        illumination_angle=illumination_angle,
        phase_angle=np.radians(90.0),
        anti_aliasing=1.0,
    )


def test_mesh_is_outward_wound() -> None:
    """Every face normal points away from the body center."""
    mesh = make_irregular_mesh(lumpiness=0.3, seed=1)
    p0 = mesh.vertices[mesh.faces[:, 0]]
    p1 = mesh.vertices[mesh.faces[:, 1]]
    p2 = mesh.vertices[mesh.faces[:, 2]]
    normals = np.cross(p1 - p0, p2 - p0)
    centroids = (p0 + p1 + p2) / 3.0
    assert np.all(np.sum(normals * centroids, axis=1) > 0.0)


def test_zero_lumpiness_is_nearly_round() -> None:
    """A zero-relief mesh projects to a nearly circular silhouette."""
    cv = _boundary_radial_cv(_render(0.0).coverage > 0)
    assert cv < 0.05


def test_relief_increases_roughness() -> None:
    """Surface relief makes the silhouette less round than a sphere."""
    smooth = _boundary_radial_cv(_render(0.0).coverage > 0)
    lumpy = _boundary_radial_cv(_render(0.45).coverage > 0)
    assert lumpy > smooth * 2.0


def test_pose_changes_silhouette() -> None:
    """Rotating the body changes its projected silhouette."""
    a = _render(0.45, pose=(0.0, 0.0, 0.0)).coverage > 0
    b = _render(0.45, pose=(0.0, 90.0, 30.0)).coverage > 0
    assert int((a != b).sum()) > 50


def test_coverage_does_not_change_with_the_light() -> None:
    """At 150 deg phase the coverage is still the outline a face-on light shows."""
    mesh = make_irregular_mesh(lumpiness=0.45, seed=4)
    kwargs: dict[str, Any] = {
        'size': (96, 96),
        'center': (48.0, 48.0),
        'mesh': mesh,
        'semi_axes_px': (34.0, 34.0, 34.0),
    }
    face_on = render_polyhedral_body(**kwargs, phase_angle=0.0)
    crescent = render_polyhedral_body(**kwargs, phase_angle=np.radians(150.0))
    assert np.array_equal(crescent.coverage > 0.0, face_on.intensity > 0.0)


def test_night_side_is_black() -> None:
    """Lit from the top at 120 deg phase, the covered lower half of a sphere renders 0."""
    render = render_polyhedral_body(
        size=(96, 96),
        center=(48.0, 48.0),
        mesh=make_irregular_mesh(lumpiness=0.0, seed=4),
        semi_axes_px=(34.0, 34.0, 34.0),
        phase_angle=np.radians(120.0),
    )
    night = render.coverage[50:, :] > 0.0
    assert float(render.intensity[50:, :][night].max()) == 0.0


def test_render_is_deterministic() -> None:
    """The same mesh and pose render byte-identically."""
    assert np.array_equal(_render(0.4).intensity, _render(0.4).intensity)


def test_shading_follows_illumination() -> None:
    """With light from the top, the lit (upper) half is brighter."""
    img = _render(0.2).intensity
    half = img.shape[0] // 2
    assert float(img[:half, :].mean()) > float(img[half:, :].mean())


def test_shading_follows_illumination_from_the_right() -> None:
    """With light from the right at phase 90 deg, only the right half is lit.

    A swap of the light direction's in-plane axes would light the lower half
    instead, leaving the two side halves equally bright.
    """
    img = _render(0.0, illumination_angle=math.pi / 2).intensity
    half = img.shape[1] // 2
    assert float(img[:, half:].mean()) > 5.0 * float(img[:, :half].mean())


def _mesh_scene(**body: Any) -> dict[str, Any]:
    """A noiseless coiss scene with one mesh body."""
    base = {
        'name': 'B',
        'center_v': 48.0,
        'center_u': 48.0,
        'semi_a_km': 30.0,
        'semi_b_km': 23.0,
        'semi_c_km': 23.0,
        'shape_model': 'polyhedral_mesh',
        'mesh_lumpiness': 0.4,
        'mesh_seed': 2,
    }
    base.update(body)
    return frame_scene(
        size=96,
        noise=quiet_noise(),
        detector=zero_bias(),
        bodies=[base],
        sun={'illumination_angle': 30.0, 'phase_angle': 45.0},
    )


def test_scene_render_mesh_differs_from_ellipsoid() -> None:
    """A mesh body and an ellipsoid body of equal axes render different shapes."""
    mesh_img, _ = render_scene(_mesh_scene())
    ell_img, _ = render_scene(_mesh_scene(shape_model='ellipsoid'))
    assert int(((mesh_img > 0) != (ell_img > 0)).sum()) > 50


def test_scene_render_mesh_pose_changes_shape() -> None:
    """The body pose drives the rendered mesh silhouette in a scene render."""
    a, _ = render_scene(_mesh_scene())
    b, _ = render_scene(_mesh_scene(pose_euler_deg=[0.0, 90.0, 30.0]))
    assert int(((a > 0) != (b > 0)).sum()) > 50


def test_scene_render_mesh_is_deterministic() -> None:
    """Re-rendering the same mesh scene is byte-identical."""
    a, _ = render_scene(_mesh_scene())
    b, _ = render_scene(_mesh_scene())
    assert np.array_equal(a, b)


def test_nav_params_overlays_override() -> None:
    """nav_override keys win over the body params and the key itself is dropped."""
    body = {
        'semi_a_km': 20.0,
        'semi_b_km': 20.0,
        'mesh_lumpiness': 0.4,
        'pose_euler_deg': [1.0, 2.0, 3.0],
        'nav_override': {'mesh_lumpiness': 0.0, 'shape_model': 'ellipsoid'},
    }
    scene = frame_scene(size=96, bodies=[body])
    nav = build_nav_params(parse_scene(scene))
    assert nav.bodies == (
        IdealizedBody(
            semi_a_km=20.0,
            semi_b_km=20.0,
            semi_c_km=20.0,
            range_km=one_km_pixel_range(scene),
            mesh_lumpiness=0.0,
            pose_euler_deg=(1.0, 2.0, 3.0),
            shape_model='ellipsoid',
        ),
    )


def test_nav_params_passthrough_without_override() -> None:
    """Absent an override the predicted params equal the rendered params, with c stated."""
    body: dict[str, Any] = {
        'semi_a_km': 20.0,
        'semi_b_km': 20.0,
        'mesh_lumpiness': 0.4,
        'mesh_seed': 2,
    }
    scene = frame_scene(size=96, bodies=[body])
    nav = build_nav_params(parse_scene(scene))
    assert nav.bodies == (
        IdealizedBody(**body, semi_c_km=20.0, range_km=one_km_pixel_range(scene)),
    )


def _body_sim_model(body: dict[str, Any]) -> NavModelBodySimulated:
    """Build and render the simulated body NavModel for a one-body scene."""
    obs = ObsSim.from_file('/tmp/override.json', sim_params=_mesh_scene(**body))
    model = next(m for m in build_models_for_obs(obs) if isinstance(m, NavModelBodySimulated))
    model.create_model()
    return model


def test_nav_override_predicts_the_overridden_shape() -> None:
    """The predicted silhouette follows nav_override, not the rendered shape.

    A body rendered lumpy but predicted smooth (the channel the shape-mismatch
    fixture uses) yields the same predicted silhouette as a body that is smooth on
    both sides, and a different one from a body predicted lumpy.
    """
    overridden = _body_sim_model(
        {'mesh_lumpiness': 0.4, 'nav_override': {'mesh_lumpiness': 0.0}}
    )._body_mask
    smooth = _body_sim_model({'mesh_lumpiness': 0.0})._body_mask
    lumpy = _body_sim_model({'mesh_lumpiness': 0.4})._body_mask
    assert overridden is not None
    assert smooth is not None
    assert lumpy is not None
    assert np.array_equal(overridden, smooth)
    assert not np.array_equal(overridden, lumpy)


@pytest.mark.parametrize('yaw_deg', [30.0, -30.0])
def test_a_posed_mesh_turns_its_long_axis_by_the_stated_yaw(yaw_deg: float) -> None:
    """A rotation about the view axis turns the silhouette's long axis by that angle.

    The body x axis, stretched to 30 px, projects onto +u, and a Z rotation
    turns it toward +v, so the long axis lies at ``yaw_deg`` from +u toward +v.
    A transposed pose rotation would turn it the other way.
    """
    image = render_polyhedral_body(
        size=(128, 128),
        center=(64.0, 64.0),
        mesh=make_irregular_mesh(n_lat=32, n_lon=64, lumpiness=0.0),
        semi_axes_px=(10.0, 30.0, 10.0),
        pose_euler_deg=(0.0, 0.0, yaw_deg),
    )
    v, u = np.nonzero(image.coverage > 0.0)
    dv = v - v.mean()
    du = u - u.mean()
    angle = 0.5 * math.atan2(2.0 * float(np.mean(du * dv)), float(np.mean(du * du - dv * dv)))
    assert math.degrees(angle) == pytest.approx(yaw_deg, abs=0.5)
