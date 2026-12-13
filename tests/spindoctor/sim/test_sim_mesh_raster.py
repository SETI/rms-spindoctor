"""Rasterization rules of the shared mesh renderer.

The ray cast that the navigator side uses,
:func:`~spindoctor.sim.shared.mesh_raycast.raycast_mesh_body_image`, is held
here against the rasterizer on a committed mesh scene, and against analytic bodies.

Most meshes here are built directly in pixel units (unit semi-axes, zero pose, no
supersampling, light from the observer), so a vertex sits exactly where its
coordinates say and a flat face's shade is the depth component of its unit normal.
"""

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from spindoctor.sim.scene.idealized import IdealizedBody
from spindoctor.sim.scene.io import load_sim_scene
from spindoctor.sim.shared import mesh as shared_mesh
from spindoctor.sim.shared import mesh_raycast
from spindoctor.sim.shared.mesh import (
    Mesh,
    MeshBodyRender,
    MeshBodySpec,
    render_mesh_body_image,
    render_polyhedral_body,
)
from spindoctor.sim.shared.mesh_raycast import (
    RAYCAST_LATTICE,
    RAYCAST_LATTICE_MAX,
    lattice_size,
    raycast_mesh_body_image,
)
from spindoctor.support.types import NDArrayFloatType, NDArrayIntType

# A fold: two faces sharing a vertical ridge through the pixel centers of column 10
# at depth 0, sloping away to feet at different depths, so both faces cover the
# ridge pixels at exactly the same depth but shade differently.  The right face
# (unit normal depth component sqrt(1/2)) is listed before the left one (2/sqrt(5)).
_FOLD_VERTICES = np.array(
    [
        [10.5, 2.5, 0.0],  # ridge top
        [10.5, 18.5, 0.0],  # ridge bottom
        [2.5, 10.5, -4.0],  # left foot
        [18.5, 10.5, -8.0],  # right foot
    ]
)
_FOLD = Mesh(vertices=_FOLD_VERTICES, faces=np.array([[0, 3, 1], [0, 1, 2]]))
_RIGHT_FACE_SHADE = math.sqrt(0.5)

# A triangle reaching past the top and left edges of a 16 x 16 frame; its long edge
# is the line u + v = 20 in pixel-corner coordinates.
_OVERHANG = np.array([[-10.0, -10.0, 0.0], [30.0, -10.0, 0.0], [-10.0, 30.0, 0.0]])


def _render_full(mesh: Mesh, *, size: int = 21, shading: str = 'flat') -> MeshBodyRender:
    """Render ``mesh`` in pixel units with the light along the line of sight."""
    return render_polyhedral_body(
        size=(size, size),
        center=(0.0, 0.0),
        mesh=mesh,
        semi_axes_px=(1.0, 1.0, 1.0),
        phase_angle=0.0,
        anti_aliasing=0.0,
        shading=shading,
    )


def _render(mesh: Mesh, *, size: int = 21, shading: str = 'flat') -> NDArrayFloatType:
    """The brightness of :func:`_render_full`."""
    return _render_full(mesh, size=size, shading=shading).intensity


def test_shared_edge_tie_goes_to_the_face_listed_first() -> None:
    """A ridge pixel both faces cover at equal depth takes the first face's shade."""
    image = _render(_FOLD)
    assert image[10, 10] == pytest.approx(_RIGHT_FACE_SHADE)


def test_shared_edge_tie_holds_across_batches(monkeypatch: pytest.MonkeyPatch) -> None:
    """With one box row per batch, the later face still cannot take a tied pixel."""
    monkeypatch.setattr(shared_mesh, '_RASTER_BATCH_PIXELS', 1)
    image = _render(_FOLD)
    assert image[10, 10] == pytest.approx(_RIGHT_FACE_SHADE)


# A far face square to the line of sight (shade 1) and a smaller tilted face wholly
# in front of it (shade 2/sqrt(5)), overlapping at pixel (4, 4).
_FAR_AND_NEAR = np.array(
    [
        [0.0, 0.0, -10.0],
        [20.0, 0.0, -10.0],
        [0.0, 20.0, -10.0],
        [2.0, 2.0, 0.0],
        [10.0, 2.0, -4.0],
        [2.0, 10.0, 0.0],
    ]
)
_FAR_FACE = [0, 1, 2]
_NEAR_FACE = [3, 4, 5]


@pytest.mark.parametrize(
    ('faces', 'batch_pixels'),
    [
        ([_NEAR_FACE, _FAR_FACE], None),
        ([_FAR_FACE, _NEAR_FACE], None),
        ([_FAR_FACE, _NEAR_FACE], 1),
    ],
    ids=['near-listed-first', 'near-listed-second', 'near-second-one-row-per-batch'],
)
def test_nearer_face_wins_whatever_its_order(
    monkeypatch: pytest.MonkeyPatch, faces: list[list[int]], batch_pixels: int | None
) -> None:
    """The nearer face shows over the farther one in either order and batching."""
    if batch_pixels is not None:
        monkeypatch.setattr(shared_mesh, '_RASTER_BATCH_PIXELS', batch_pixels)
    image = _render(Mesh(vertices=_FAR_AND_NEAR, faces=np.array(faces)))
    assert image[4, 4] == pytest.approx(2.0 / math.sqrt(5.0))


def test_triangle_crossing_the_frame_edge_covers_its_in_frame_pixels() -> None:
    """Exactly the in-frame pixel centers on or inside the triangle are covered."""
    render = _render_full(Mesh(vertices=_OVERHANG, faces=np.array([[0, 1, 2]])), size=16)
    v, u = np.mgrid[0:16, 0:16]
    assert np.array_equal(render.coverage > 0.0, (u + 0.5) + (v + 0.5) <= 20.0)


def test_coverage_is_the_covered_fraction_of_each_pixel_however_dark() -> None:
    """The coverage counts the supersample centers a face covers, lit or not.

    Lit from behind, the triangle renders black, but its coverage is still 1 inside
    and the covered fraction of each pixel along its long edge.  A coverage read
    from its shading would be empty.
    """
    render = render_polyhedral_body(
        size=(16, 16),
        center=(0.0, 0.0),
        mesh=Mesh(vertices=_OVERHANG, faces=np.array([[0, 1, 2]])),
        semi_axes_px=(1.0, 1.0, 1.0),
        phase_angle=math.pi,
        anti_aliasing=1.0,
    )
    samples = (np.arange(64) + 0.5) / 4.0
    covered = (samples[:, None] + samples[None, :] <= 20.0).astype(np.float64)
    expected = covered.reshape(16, 4, 16, 4).mean(axis=(1, 3))
    assert np.array_equal(render.coverage, expected)


@pytest.mark.parametrize(('phase_deg', 'lit'), [(80.0, True), (100.0, False)])
def test_face_is_lit_by_its_mean_angle_of_incidence(phase_deg: float, lit: bool) -> None:
    """A face square to the line of sight is lit at 80 deg phase and unlit at 100 deg."""
    render = render_polyhedral_body(
        size=(16, 16),
        center=(0.0, 0.0),
        mesh=Mesh(vertices=_OVERHANG, faces=np.array([[0, 1, 2]])),
        semi_axes_px=(1.0, 1.0, 1.0),
        phase_angle=math.radians(phase_deg),
        anti_aliasing=0.0,
        with_lit=True,
    )
    assert render.lit is not None
    assert np.array_equal(render.lit, np.full((16, 16), lit) & (render.coverage > 0.0))


def test_body_draws_the_same_pixels_on_frames_of_any_size() -> None:
    """A lumpy mesh at the default pose draws the same window on a 64 and a 192 px frame.

    At the default pose, with the body centered on a whole pixel, many supersample
    centers lie exactly on the edges between faces, so which face covers them depends
    on the last bit of each edge test.
    """
    mesh = shared_mesh.make_irregular_mesh(lumpiness=0.3)
    small, large = (
        render_polyhedral_body(
            size=(size, size),
            center=(size / 2.0, size / 2.0),
            mesh=mesh,
            semi_axes_px=(20.0, 20.0, 20.0),
            anti_aliasing=1.0,
        ).intensity
        for size in (64, 192)
    )
    assert np.array_equal(small, large[64:128, 64:128])


def test_back_facing_triangle_is_culled() -> None:
    """The same triangle wound away from the observer covers nothing."""
    render = _render_full(Mesh(vertices=_OVERHANG, faces=np.array([[0, 2, 1]])), size=16)
    assert not render.coverage.any()


def test_non_finite_center_is_rejected() -> None:
    """A NaN center raises rather than rendering a blank body."""
    with pytest.raises(ValueError, match=r'center must be finite; got \(nan, 0\.0\)'):
        render_polyhedral_body(
            size=(16, 16),
            center=(math.nan, 0.0),
            mesh=Mesh(vertices=_OVERHANG, faces=np.array([[0, 1, 2]])),
            semi_axes_px=(1.0, 1.0, 1.0),
        )


def test_gouraud_shades_a_shared_vertex_with_the_averaged_normal() -> None:
    """The ridge-top vertex pixel takes the area-weighted mean normal of both faces.

    The raw face normals are (-64, 0, 128) and (128, 0, 128), so the vertex normal
    is along (64, 0, 256); flat shading would give that pixel the first face's
    sqrt(1/2) instead.
    """
    image = _render(_FOLD, shading='gouraud')
    assert image[2, 10] == pytest.approx(256.0 / math.hypot(64.0, 256.0))


def test_gouraud_blends_three_vertices_inside_a_face() -> None:
    """An interior pixel takes the barycentric blend of its face's vertex intensities.

    Pixel (10, 7) has its center at u = 7.5, v = 10.5 on the left face, with weight
    0.375 on the left foot and 0.3125 on each ridge vertex.  The ridge vertices carry
    the averaged normal's intensity and the foot carries the left face's own, 2/sqrt(5).
    """
    image = _render(_FOLD, shading='gouraud')
    ridge = 256.0 / math.hypot(64.0, 256.0)
    expected = 0.625 * ridge + 0.375 * 2.0 / math.sqrt(5.0)
    assert image[10, 7] == pytest.approx(expected)


_COMMITTED_SCENE = (
    Path(__file__).parents[2]
    / 'integration'
    / 'sim_scenes'
    / 'algorithmic_invariants'
    / 'planted_offset_irregular.yaml'
)


def _committed_mesh_args() -> dict[str, Any]:
    """The render arguments of the committed irregular mesh scene's one body."""
    scene = load_sim_scene(_COMMITTED_SCENE)
    size = (scene['size_v'], scene['size_u'])
    body = IdealizedBody(**scene['bodies'][0])
    return {
        'size': size,
        'center': body.center_vu(size),
        'semi_axes_px': body.semi_axes_px(),
        'spec': body.mesh_spec(),
        'illumination_angle': math.radians(scene['sun']['illumination_angle']),
        'phase_angle': math.radians(scene['sun']['phase_angle']),
    }


@pytest.fixture(scope='module')
def committed_cast() -> MeshBodyRender:
    """The ray cast of the committed scene's body."""
    return raycast_mesh_body_image(**_committed_mesh_args(), with_lit=True)


@pytest.fixture(scope='module')
def committed_raster() -> MeshBodyRender:
    """The rasterizer's drawing of the committed scene's body, at the navigator's 4 x 4."""
    return render_mesh_body_image(**_committed_mesh_args(), anti_aliasing=1.0, with_lit=True)


def _centroid_vu(coverage: NDArrayFloatType) -> NDArrayFloatType:
    """The coverage-weighted centroid in pixel-corner coordinates."""
    rows, cols = np.indices(coverage.shape)
    total = coverage.sum()
    return np.array([(rows * coverage).sum(), (cols * coverage).sum()]) / total + 0.5


def test_raycast_silhouette_differs_from_the_rasterizer_on_few_pixels(
    committed_cast: MeshBodyRender, committed_raster: MeshBodyRender
) -> None:
    """The two silhouettes disagree on limb slivers only: 10 of 4618 pixels measured."""
    differing = (committed_cast.coverage > 0) != (committed_raster.coverage > 0)
    assert differing.sum() < 20


def test_raycast_centroid_matches_the_rasterizer(
    committed_cast: MeshBodyRender, committed_raster: MeshBodyRender
) -> None:
    """The coverage centroids agree to 0.01 px on each axis; 0.0032 px measured."""
    diff = _centroid_vu(committed_cast.coverage) - _centroid_vu(committed_raster.coverage)
    assert np.abs(diff).max() < 0.01


def test_raycast_intensity_matches_the_rasterizer_on_average(
    committed_cast: MeshBodyRender, committed_raster: MeshBodyRender
) -> None:
    """The mean brightness difference over the silhouette is under 0.01; 0.006 measured."""
    body = (committed_cast.coverage > 0) | (committed_raster.coverage > 0)
    diff = np.abs(committed_cast.intensity - committed_raster.intensity)
    assert diff[body].mean() < 0.01


def test_raycast_lit_pixels_match_the_rasterizer(
    committed_cast: MeshBodyRender, committed_raster: MeshBodyRender
) -> None:
    """The lit regions differ on under 25 pixels, all on edges; 11 measured."""
    assert committed_cast.lit is not None
    assert committed_raster.lit is not None
    assert (committed_cast.lit != committed_raster.lit).sum() < 25


def _mixed_pixels(state: NDArrayIntType) -> set[tuple[int, int]]:
    """Pixels whose 3 x 3 neighborhood holds more than one state, found pixel by pixel."""
    rows, cols = state.shape
    found = set()
    for v in range(rows):
        for u in range(cols):
            block = state[max(v - 1, 0) : v + 2, max(u - 1, 0) : u + 2]
            if (block != state[v, u]).any():
                found.add((v, u))
    return found


@pytest.fixture
def cast_calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, ...]]:
    """Record every ray batch the caster is given, with the faces that it returns."""
    calls: list[tuple[Any, ...]] = []
    original = mesh_raycast._TriangleCaster.cast

    def spy(self: Any, x: NDArrayFloatType, y: NDArrayFloatType) -> NDArrayIntType:
        seen = original(self, x, y)
        calls.append((self.face_cos, x, y, seen))
        return seen

    monkeypatch.setattr(mesh_raycast._TriangleCaster, 'cast', spy)
    return calls


def test_raycast_refines_the_mixed_pixels_and_missed_box_pixels(
    cast_calls: list[tuple[Any, ...]],
) -> None:
    """The lattice rays fall on every pixel whose center-ray state differs from a neighbor.

    Any other refined pixel is one that the center ray missed.
    """
    args = _committed_mesh_args()
    raycast_mesh_body_image(**args)
    face_cos, _, _, seen = cast_calls[0]
    state = np.where(seen >= 0, np.where(face_cos[np.maximum(seen, 0)] > 0, 2, 1), 0)
    rows, cols = args['size']
    # The center rays cover a one-pixel ring outside the frame as well.
    padded = state.reshape(rows + 2, cols + 2)
    expected = {(v - 1, u - 1) for v, u in _mixed_pixels(padded) if 0 < v <= rows and 0 < u <= cols}
    refined: set[tuple[int, int]] = set()
    for _, x, y, _ in cast_calls[1:]:
        refined.update(
            zip(
                np.floor(y + args['center'][0]).astype(int).tolist(),
                np.floor(x + args['center'][1]).astype(int).tolist(),
                strict=True,
            )
        )
    missed = {(row, col) for row, col in refined if padded[row + 1, col + 1] == 0}
    assert expected <= refined
    assert refined - expected <= missed


def test_raycast_casts_a_lattice_only_on_the_refined_pixels(
    cast_calls: list[tuple[Any, ...]],
) -> None:
    """A frame costs one ray per pixel plus a 5 x 5 lattice on the limb and terminator."""
    args = _committed_mesh_args()
    raycast_mesh_body_image(**args)
    pixels = args['size'][0] * args['size'][1]
    lattice_rays = sum(len(call[1]) for call in cast_calls[1:])
    assert lattice_rays < 0.2 * pixels * RAYCAST_LATTICE**2


def test_raycast_sphere_area_is_the_ellipse_area() -> None:
    """A smooth body's coverage adds up to the area of its outline ellipse, to 0.5%."""
    render = raycast_mesh_body_image(
        size=(120, 140),
        center=(60.0, 70.0),
        semi_axes_px=(40.0, 30.0, 20.0),
        spec=MeshBodySpec(lumpiness=0.0, n_lat=64, n_lon=128),
    )
    assert render.coverage.sum() == pytest.approx(math.pi * 40.0 * 30.0, rel=0.005)


def test_raycast_centroid_is_the_stated_center() -> None:
    """A symmetric body's centroid sits at the stated center, in pixel-corner coordinates."""
    render = raycast_mesh_body_image(
        size=(80, 90),
        center=(30.3, 40.7),
        semi_axes_px=(20.0, 20.0, 20.0),
        spec=MeshBodySpec(lumpiness=0.0, n_lat=64, n_lon=128),
    )
    assert _centroid_vu(render.coverage) == pytest.approx([30.3, 40.7], abs=0.01)


def test_raycast_back_lit_body_has_no_lit_pixel() -> None:
    """With the Sun behind the body, every visible face is turned away and none is lit."""
    render = raycast_mesh_body_image(
        size=(80, 90),
        center=(40.0, 45.0),
        semi_axes_px=(20.0, 20.0, 20.0),
        spec=MeshBodySpec(lumpiness=0.3),
        phase_angle=math.pi,
        with_lit=True,
    )
    assert render.lit is not None
    assert not render.lit.any()


def test_raycast_hash_covers_only_the_canvas() -> None:
    """A body far larger than the canvas hashes only the canvas's cells, a few per face."""
    caster = mesh_raycast._TriangleCaster(
        MeshBodySpec(lumpiness=0.0, n_lat=64, n_lon=128),
        (10000.0, 10000.0, 10000.0),
        0.0,
        0.0,
        (-100.0, 100.0, -100.0, 100.0),
    )
    assert caster.pair_count < 2_000_000


def test_raycast_huge_body_matches_the_wider_canvas() -> None:
    """A body of half-size 10000 px renders over a 200 x 200 canvas as over a wider one."""
    args: dict[str, Any] = {
        'semi_axes_px': (10000.0, 10000.0, 10000.0),
        'spec': MeshBodySpec(lumpiness=0.0, n_lat=64, n_lon=128),
    }
    small = raycast_mesh_body_image(size=(200, 200), center=(100.0, 100.0), **args)
    wide = raycast_mesh_body_image(size=(400, 400), center=(200.0, 200.0), **args)
    assert small.intensity == pytest.approx(wide.intensity[100:300, 100:300])


def test_raycast_subpixel_body_keeps_its_light() -> None:
    """A body of half-size 0.4 px on a pixel corner, which every center ray misses, still shows.

    The lattice sums to 0.48 against the area 0.503 of the outline: the 5 x 5 lattice
    steps coverage by 0.04, and the inscribed mesh is slightly smaller than its sphere.
    """
    render = raycast_mesh_body_image(
        size=(5, 5),
        center=(2.0, 2.0),
        semi_axes_px=(0.4, 0.4, 0.4),
        spec=MeshBodySpec(lumpiness=0.0, n_lat=64, n_lon=128),
    )
    assert render.coverage.sum() == pytest.approx(math.pi * 0.4**2, abs=0.04)


def test_raycast_coincident_faces_show_the_observer_facing_one() -> None:
    """A zero-depth body seen from behind has coincident caps; the lit cap decides the pixel."""
    render = raycast_mesh_body_image(
        size=(9, 9),
        center=(4.5, 4.5),
        semi_axes_px=(2.0, 2.0, 0.0),
        spec=MeshBodySpec(lumpiness=0.0, n_lat=2, n_lon=4, pose_euler_deg=(180.0, 0.0, 0.0)),
    )
    assert render.intensity[4, 4] > 0.0


def test_raycast_border_pixel_does_not_depend_on_the_canvas_size() -> None:
    """The same pixel of a smooth body has the same coverage on a 1 x 1 and a 3 x 3 canvas."""
    args: dict[str, Any] = {
        'semi_axes_px': (0.51, 0.51, 0.51),
        'spec': MeshBodySpec(lumpiness=0.0, n_lat=64, n_lon=128),
    }
    small = raycast_mesh_body_image(size=(1, 1), center=(0.5, 0.5), **args)
    large = raycast_mesh_body_image(size=(3, 3), center=(1.5, 1.5), **args)
    assert small.coverage[0, 0] == pytest.approx(large.coverage[1, 1], abs=1e-12)
    assert small.coverage[0, 0] < 1.0


_SMALL_BODY: dict[str, Any] = {
    'semi_axes_px': (0.05, 0.05, 0.05),
    'spec': MeshBodySpec(lumpiness=0.0, n_lat=64, n_lon=128),
}


def test_raycast_tiny_body_between_the_coarse_rays_keeps_its_light() -> None:
    """A body of half-size 0.05 px that falls between every 5 x 5 ray still adds up.

    The measured sum is 0.00769 against the outline area of 0.00785, 2% below it; the mesh is
    inscribed and the fine lattice steps coverage by a few thousandths of a pixel, so 5% is
    the tolerance.
    """
    render = raycast_mesh_body_image(size=(5, 5), center=(2.375, 2.375), **_SMALL_BODY)
    assert render.coverage.sum() == pytest.approx(math.pi * 0.05**2, rel=0.05)


def test_raycast_tiny_body_coverage_does_not_depend_on_the_canvas_size() -> None:
    """The same tiny body has the same total coverage on a 5 x 5 and a 9 x 11 canvas."""
    small = raycast_mesh_body_image(size=(5, 5), center=(2.375, 2.375), **_SMALL_BODY)
    large = raycast_mesh_body_image(size=(9, 11), center=(4.375, 6.375), **_SMALL_BODY)
    assert small.coverage.sum() == pytest.approx(large.coverage.sum(), abs=1e-12)


def test_raycast_body_a_pixel_across_uses_the_fixed_lattice(
    cast_calls: list[tuple[Any, ...]],
) -> None:
    """A body just over 1 px across casts RAYCAST_LATTICE squared rays on each refined pixel.

    The mesh is inscribed in its sphere, so its smallest width is slightly under the diameter;
    the half-size 0.51 keeps that width above 1 px.
    """
    raycast_mesh_body_image(
        size=(5, 5),
        center=(2.5, 2.5),
        semi_axes_px=(0.51, 0.51, 0.51),
        spec=MeshBodySpec(lumpiness=0.0, n_lat=64, n_lon=128),
    )
    refined = {
        (int(np.floor(v)), int(np.floor(u)))
        for _, x, y, _ in cast_calls[1:]
        for v, u in zip(y + 2.5, x + 2.5, strict=True)
    }
    lattice_rays = sum(len(call[1]) for call in cast_calls[1:])
    assert lattice_rays == len(refined) * RAYCAST_LATTICE**2


def test_raycast_tiny_body_uses_a_finer_lattice(cast_calls: list[tuple[Any, ...]]) -> None:
    """A body 0.1 px across casts about 5 rays across itself: 51 per side on each pixel."""
    raycast_mesh_body_image(size=(5, 5), center=(2.375, 2.375), **_SMALL_BODY)
    refined = len(
        {
            (int(np.floor(v)), int(np.floor(u)))
            for _, x, y, _ in cast_calls[1:]
            for v, u in zip(y + 2.375, x + 2.375, strict=True)
        }
    )
    lattice_rays = sum(len(call[1]) for call in cast_calls[1:])
    assert lattice_rays == refined * lattice_size(0.1) ** 2
    assert lattice_size(0.1) == 51


def test_raycast_zero_extent_body_has_no_coverage_and_a_bounded_lattice() -> None:
    """A body whose projected extent is 0 covers zero area, and its lattice is capped."""
    render = raycast_mesh_body_image(
        size=(5, 5),
        center=(2.375, 2.375),
        semi_axes_px=(0.0, 0.0, 0.0),
        spec=MeshBodySpec(lumpiness=0.0, n_lat=8, n_lon=16),
    )
    assert render.coverage.sum() == 0.0
    assert lattice_size(0.0) == RAYCAST_LATTICE_MAX


def test_raycast_thin_body_rotated_off_the_axes_keeps_its_area() -> None:
    """A 0.04 px wide, 10 px long body rotated 45 deg is sized by its width, not its extents.

    Both axis-aligned extents are about 7 px, so a size taken from them would pick the 5 x 5
    lattice and every ray would miss.  The coverage sums to 0.3147 against the outline area
    pi * 0.02 * 5 = 0.3142.
    """
    render = raycast_mesh_body_image(
        size=(20, 20),
        center=(10.0, 10.25),
        semi_axes_px=(0.02, 5.0, 0.02),
        spec=MeshBodySpec(lumpiness=0.0, n_lat=16, n_lon=32, pose_euler_deg=(0.0, 0.0, 45.0)),
    )
    assert render.coverage.sum() == pytest.approx(math.pi * 0.02 * 5.0, rel=0.05)


def test_raycast_footprint_of_a_thin_rotated_rod_follows_the_rod() -> None:
    """A 1000 px long, 0.04 px wide rod at 45 deg marks the pixels along it.

    The rod spans Lx = L / sqrt(2) columns and meets at least one pixel in each.  A line of
    slope 1 meets at most 3 closed pixel squares in each column (the one it crosses and the
    two that it touches at a corner), and the two end columns add at most 2 more columns,
    so the count is below 3 * (Lx + 2).  The bounding boxes of the rod's triangles cover
    about 250,000 pixels.
    """
    length = 1000
    caster = mesh_raycast._TriangleCaster(
        MeshBodySpec(lumpiness=0.0, n_lat=2, n_lon=4, pose_euler_deg=(0.0, 0.0, 45.0)),
        (0.02, 500.0, 0.02),
        0.0,
        0.0,
        (-512.0, 512.0, -512.0, 512.0),
    )
    mask = caster.footprint((1024, 1024), (512.0, 512.0))
    assert mask.sum() > length / math.sqrt(2)
    assert mask.sum() < 3 * (length / math.sqrt(2) + 2)


def test_raycast_footprint_is_the_same_when_a_triangle_spans_many_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A chunk smaller than one triangle's box gives the same footprint, by bands of rows."""
    caster = mesh_raycast._TriangleCaster(
        MeshBodySpec(lumpiness=0.0, n_lat=2, n_lon=4, pose_euler_deg=(0.0, 0.0, 45.0)),
        (20.0, 30.0, 20.0),
        0.0,
        0.0,
        (-64.0, 64.0, -64.0, 64.0),
    )
    whole = caster.footprint((128, 128), (64.0, 64.0))
    monkeypatch.setattr(mesh_raycast, '_FOOTPRINT_CHUNK', 7)
    banded = caster.footprint((128, 128), (64.0, 64.0))
    np.testing.assert_array_equal(banded, whole)
