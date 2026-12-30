"""Accuracy of the ellipsoid renderer's shading on its working grid.

A setting at an effectively zero value renders the smooth body.  A small body at
oversample 4 matches an 8 times finer render of the same body.  A relief body has
its light where the same body shaded wholly on its working grid has it, although
its relief is laid out on the detector grid, and so does a body smaller than a
pixel.  Relief too fine for the detector grid is shaded on the working grid.  An
albedo spot's edge is drawn on the working grid.  A sample exactly on a smooth
body's limb lies outside the body, and a cratered body renders in a frame one
detector pixel tall or wide.  On an oversampled grid, a limb running along a grid axis
covers each detector pixel by the fraction of its area inside the body, and each render
pixel crossed by the outline takes the coverage of a grid supersampled 4 times.  A crossed
render pixel whose center lies inside a transit's umbra renders dark.  A body that runs off
the frame renders the frame's edge pixels as a larger frame holding the body does.
"""

import dataclasses
import math
from typing import Any

import numpy as np
import pytest
from tests.spindoctor.sim.scenes import disc_body, frame_scene, lit_body

from spindoctor.sim.render.bodies import ellipsoid, ellipsoid_relief
from spindoctor.sim.render.bodies.ellipsoid import (
    EllipsoidBodySpec,
    create_ellipsoid_body,
    render_ellipsoid_body,
)
from spindoctor.sim.render.bodies.ellipsoid_grid import (
    coverage_mask,
    limb_band,
    silhouette_coverage,
    silhouette_mask,
)
from spindoctor.sim.render.bodies.relief import synthesize_relief_field
from spindoctor.sim.render.bodies.render import render_single_body
from spindoctor.sim.render.bodies.texture import AlbedoTextureSpec, TransitSpec
from spindoctor.sim.render.driver import render_scene
from spindoctor.sim.render.stages import RenderGrid
from spindoctor.sim.shared.body_view import BodyView
from spindoctor.sim.shared.ellipsoid import ellipsoid_image_normals, project_ellipsoid
from spindoctor.support.types import NDArrayFloatType


def _centroid(img: NDArrayFloatType) -> NDArrayFloatType:
    """The intensity-weighted center of an image, in array rows and columns."""
    vv, uu = np.mgrid[0 : img.shape[0], 0 : img.shape[1]]
    total = float(img.sum())
    return np.array([float((img * vv).sum()) / total, float((img * uu).sum()) / total])


def _detector(img: NDArrayFloatType, factor: int) -> NDArrayFloatType:
    """Average an image down by ``factor`` onto the detector grid."""
    rows, cols = img.shape
    detector: NDArrayFloatType = img.reshape(rows // factor, factor, cols // factor, factor).mean(
        axis=(1, 3)
    )
    return detector


# ----------------------------------------------------------------------------
# Settings at an effectively zero value
# ----------------------------------------------------------------------------

# The body states the Lambert law, which Minnaert at k = 1 reproduces.
_ZERO_BODY: dict[str, Any] = {
    'name': 'B',
    'photometric_law': 'lambert',
    'center_v': 64.3,
    'center_u': 63.6,
    'semi_a_km': 40.0,
    'semi_b_km': 35.0,
    'semi_c_km': 35.0,
}

_ZERO_SETTINGS: dict[str, dict[str, Any]] = {
    'relief': {'limb_relief_rms': 1e-9},
    'surge': {'opposition_surge': {'amplitude': 1e-12}},
    'minnaert': {'photometric_law': 'minnaert', 'minnaert_k': 1.0},
    'texture': {'albedo_texture': {'rms': 0.0, 'corr_km': 20.0}},
}


def _render_body(extra: dict[str, Any]) -> NDArrayFloatType:
    """The zero-test body, plus ``extra`` keys, drawn by the render path at oversample 1."""
    img = np.zeros((128, 128))
    spec = lit_body({**_ZERO_BODY, **extra}, illumination_angle=30.0, phase_angle=40.0)
    render_single_body(img, spec, 0.0, shift_u=0.0, body_streams_seed=7, grid=RenderGrid(img.shape))
    return img


@pytest.mark.parametrize('setting', sorted(_ZERO_SETTINGS))
def test_effectively_zero_setting_renders_the_smooth_body(setting: str) -> None:
    """A setting at an effectively zero value renders the smooth body.

    The relief of 1e-9 of the radius changes the shading by about 1e-8; the bound
    of 1e-7 sits above that and far below the 1% step a body showed when such a
    setting switched it onto another shading path.

    Parameters:
        setting: The key into ``_ZERO_SETTINGS``.
    """
    smooth = _render_body({})
    np.testing.assert_allclose(_render_body(_ZERO_SETTINGS[setting]), smooth, rtol=0.0, atol=1e-7)


# ----------------------------------------------------------------------------
# Small bodies against an 8 times finer render
# ----------------------------------------------------------------------------

_SMALL_SIZE = 32
_SMALL_CENTER = (16.3, 15.7)
_SMALL_ILLUMINATION = 0.7

# Bounds per diameter: (relative brightness error, center-of-light error in px).
# A smooth body drawn at 4 times supersampling on this geometry, as the renderer
# draws it at oversample 4 and as the retired smooth Lambert renderer drew it at
# full anti-aliasing, misses the 32 times truth by at most 0.41% and 0.016 px at
# 4 px, 1.6% and 0.022 px at 8 px, and 0.19% and 0.0016 px at 16 px, all at
# 90 deg phase.  Shading a body with relief at detector resolution instead missed
# by 6% and 0.094 px at 4 px, 2.6% at 8 px, and 0.021 px at 16 px.  The bounds hold
# Lambert bodies, so the bodies state that law.
_SMALL_BOUNDS = {4.0: (0.02, 0.04), 8.0: (0.02, 0.025), 16.0: (0.005, 0.012)}


def _small_body(diameter: float, oversample: int, *, relief: float) -> NDArrayFloatType:
    """A small body at 90 deg phase, averaged onto the detector grid."""
    semi = diameter / 2.0 * oversample
    grid = RenderGrid((_SMALL_SIZE, _SMALL_SIZE), oversample)
    spec = EllipsoidBodySpec(
        semi_a_px=semi,
        semi_b_px=semi,
        semi_c_px=semi,
        illumination_angle=_SMALL_ILLUMINATION,
        phase_angle=math.radians(90.0),
        limb_relief_rms=relief,
        relief_seed=3,
        photometric_law='lambert',
    )
    size = _SMALL_SIZE * oversample
    center = (_SMALL_CENTER[0] * oversample, _SMALL_CENTER[1] * oversample)
    return _detector(create_ellipsoid_body((size, size), center, spec, grid), oversample)


@pytest.mark.parametrize('diameter', sorted(_SMALL_BOUNDS))
def test_small_body_at_oversample_4_matches_a_finer_render(diameter: float) -> None:
    """A small half-lit body at oversample 4 matches the smooth body rendered 8 times finer.

    The body carries a relief of 1e-9 of its radius, so its relief is laid out on the
    detector grid while it should render as the smooth body.

    Parameters:
        diameter: The body's diameter in detector pixels.
    """
    brightness_bound, centroid_bound = _SMALL_BOUNDS[diameter]
    truth = _small_body(diameter, 32, relief=0.0)
    rendered = _small_body(diameter, 4, relief=1e-9)
    assert abs(float(rendered.sum()) / float(truth.sum()) - 1.0) < brightness_bound
    assert float(np.hypot(*(_centroid(rendered) - _centroid(truth)))) < centroid_bound


# ----------------------------------------------------------------------------
# Relief against shading wholly on the working grid
# ----------------------------------------------------------------------------

# Relief bodies, each placing its error where one part of the renderer handles it.
# The crescent's light depends on the tilt interpolated over its disc and terminator,
# the small body's on the band along its limb, and the rough body at low sun on its
# long cast shadows.  Each runs at oversample 4; the crescent also runs at
# oversample 1 with full anti-aliasing, the other working grid four times the
# detector's.
_RELIEF_CASES: dict[str, dict[str, Any]] = {
    'crescent': {
        'size': 128,
        'radius': 36.0,
        'sun': 90.0,
        'phase': 120.0,
        'rms': 0.02,
        'corr': 12.0,
        'seed': 5,
    },
    'crescent_anti_aliased': {
        'size': 128,
        'radius': 36.0,
        'sun': 90.0,
        'phase': 120.0,
        'rms': 0.02,
        'corr': 12.0,
        'seed': 5,
        'aa': True,
    },
    'small': {
        'size': 32,
        'radius': 8.0,
        'sun': 70.0,
        'phase': 60.0,
        'rms': 0.02,
        'corr': 40.0,
        'seed': 6,
    },
    'rough_low_sun': {
        'size': 200,
        'radius': 80.0,
        'sun': 57.0,
        'phase': 80.0,
        'rms': 0.05,
        'corr': 5.0,
        'seed': 3,
    },
}

# The light's center may sit this far, along each axis, from where shading wholly on
# the working grid puts it.  Measured: crescent 0.00012 px, small body 0.00002 px,
# rough body 0.00022 px.  The crescent reaches 0.0007 px when the cells where the
# point seen jumps or stretches are interpolated, and 0.0037 px with the tilt
# interpolated bilinearly.  The rough body reaches 0.21 px when its cast shadows are
# interpolated, and 0.0050 px when the cells around them are left out, where a
# shadow edge crosses a cell without reaching its center.
_RELIEF_CENTROID_BOUND_PX = 0.0005

# Relief about a detector pixel across, which the spline cannot follow, and relief
# just coarse enough to be interpolated, on either side of the renderer's cutover.
# 1% relief at a phase of 80 degrees on a 30 px body: 2 degrees spans 1.05 detector
# pixels and 9.6 degrees 5.03.
_CUTOVER_CASES: dict[str, dict[str, Any]] = {
    'below_cutover': {
        'size': 80,
        'radius': 30.0,
        'sun': 57.0,
        'phase': 80.0,
        'rms': 0.01,
        'corr': 2.0,
        'seed': 3,
    },
    'above_cutover': {
        'size': 80,
        'radius': 30.0,
        'sun': 57.0,
        'phase': 80.0,
        'rms': 0.01,
        'corr': 9.6,
        'seed': 3,
    },
}

# The light's center may sit this far from where shading wholly on the working grid
# puts it, at any correlation length.  Measured: 0 below the cutover, where the body
# is shaded wholly on its working grid, and 0.0004 px above it.  With its tilt
# interpolated, the body below the cutover puts the light 0.010 px off.
_CUTOVER_CENTROID_BOUND_PX = 0.002


def _relief_body(case: dict[str, Any]) -> NDArrayFloatType:
    """A relief case's body, averaged onto the detector grid."""
    oversample, anti_aliasing = (1, 1.0) if case.get('aa') else (4, 0.0)
    scale = oversample
    grid = RenderGrid((case['size'], case['size']), oversample)
    spec = EllipsoidBodySpec(
        semi_a_px=case['radius'] * scale,
        semi_b_px=case['radius'] * scale,
        semi_c_px=case['radius'] * scale,
        illumination_angle=math.radians(case['sun']),
        phase_angle=math.radians(case['phase']),
        anti_aliasing=anti_aliasing,
        limb_relief_rms=case['rms'],
        limb_relief_corr_deg=case['corr'],
        relief_seed=case['seed'],
    )
    size = case['size'] * scale
    center = (size / 2.0 + 0.3 * scale, size / 2.0 - 0.65 * scale)
    img = create_ellipsoid_body((size, size), center, spec, grid)
    return _detector(img, scale)


def _render_counting_interpolations(
    case: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> tuple[NDArrayFloatType, int]:
    """A relief case's body, and how many times its relief tilt was interpolated."""
    calls: list[int] = []
    interpolate = ellipsoid_relief.add_detector_relief

    def counting(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return interpolate(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(ellipsoid, 'add_detector_relief', counting)
        rendered = _relief_body(case)
    return rendered, len(calls)


def _light_error_against_working_grid(
    case: dict[str, Any], rendered: NDArrayFloatType, monkeypatch: pytest.MonkeyPatch
) -> float:
    """How far a render's light sits from the case shaded wholly on its working grid."""
    monkeypatch.setattr(ellipsoid, '_lays_detail_on_detector_grid', lambda spec, field: False)
    reference = _relief_body(case)
    return float(np.abs(_centroid(rendered) - _centroid(reference)).max())


@pytest.mark.parametrize('case', sorted(_RELIEF_CASES))
def test_relief_body_light_matches_working_grid_shading(
    case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A relief body's light sits where shading wholly on its working grid puts it.

    The body's relief tilt is interpolated from the detector grid, so the comparison
    tests the interpolation.

    Parameters:
        case: The key into ``_RELIEF_CASES``.
        monkeypatch: Counts the interpolations, and switches the reference render
            to shade everything on the working grid.
    """
    rendered, interpolations = _render_counting_interpolations(_RELIEF_CASES[case], monkeypatch)
    assert interpolations == 1
    error = _light_error_against_working_grid(_RELIEF_CASES[case], rendered, monkeypatch)
    assert error < _RELIEF_CENTROID_BOUND_PX


@pytest.mark.parametrize(('case', 'interpolated'), [('below_cutover', 0), ('above_cutover', 1)])
def test_fine_relief_light_matches_working_grid_shading(
    case: str, interpolated: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fine relief is shaded on the working grid, and coarser relief lands close to it.

    Parameters:
        case: The key into ``_CUTOVER_CASES``.
        interpolated: How many times the body's relief tilt is interpolated.
        monkeypatch: Counts the interpolations, and switches the reference render
            to shade everything on the working grid.
    """
    rendered, interpolations = _render_counting_interpolations(_CUTOVER_CASES[case], monkeypatch)
    assert interpolations == interpolated
    error = _light_error_against_working_grid(_CUTOVER_CASES[case], rendered, monkeypatch)
    assert error < _CUTOVER_CENTROID_BOUND_PX


# ----------------------------------------------------------------------------
# Surface textures on the working grid
# ----------------------------------------------------------------------------


def test_albedo_spot_edge_is_sharp_on_the_working_grid() -> None:
    """At oversample 4 an albedo spot darkens whole working-grid pixels.

    The textured render divided by the smooth one is the spot's factor or 1 at every
    pixel, so no pixel of the working grid blends the two across the spot's edge.
    """
    size, oversample = 64, 4
    grid = RenderGrid((size, size), oversample)
    smooth = EllipsoidBodySpec(
        semi_a_px=24.0 * oversample,
        semi_b_px=24.0 * oversample,
        semi_c_px=24.0 * oversample,
        illumination_angle=0.6,
        phase_angle=0.4,
    )
    spotted = dataclasses.replace(
        smooth, albedo_texture=AlbedoTextureSpec(rms=0.0, spots=((20.0, 80.0, 25.0, 0.5),))
    )
    frame = (size * oversample, size * oversample)
    center = (size * oversample / 2.0 + 1.0, size * oversample / 2.0 - 3.0)
    plain = create_ellipsoid_body(frame, center, smooth, grid)
    textured = create_ellipsoid_body(frame, center, spotted, grid)
    lit = plain > 0.0
    ratio = np.round(textured[lit] / plain[lit], 12)
    assert set(np.unique(ratio).tolist()) == {0.5, 1.0}


# ----------------------------------------------------------------------------
# A body smaller than a pixel
# ----------------------------------------------------------------------------


def test_relief_body_smaller_than_a_pixel_renders_its_light(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A relief body 0.4 px across, centered on a pixel corner, renders its light.

    Its silhouette covers parts of four detector pixels, none of whose centers it
    reaches; its light must land there as it does when shaded wholly on the working
    grid.
    """
    oversample = 4
    grid = RenderGrid((16, 16), oversample)
    spec = EllipsoidBodySpec(
        semi_a_px=0.2 * oversample,
        semi_b_px=0.2 * oversample,
        semi_c_px=0.2 * oversample,
        phase_angle=0.3,
        limb_relief_rms=0.02,
        relief_seed=4,
    )
    size = 16 * oversample
    center = (size / 2.0, size / 2.0)
    rendered = render_ellipsoid_body((size, size), center, spec, grid).intensity
    monkeypatch.setattr(ellipsoid, '_lays_detail_on_detector_grid', lambda spec, field: False)
    reference = render_ellipsoid_body((size, size), center, spec, grid).intensity
    assert float(reference.sum()) > 0.0
    assert float(rendered.sum()) == pytest.approx(float(reference.sum()), rel=1e-9)


def test_limbs_touching_at_one_sample_need_no_ranges() -> None:
    """Two smooth bodies whose limbs meet at one sample do not overlap.

    The sample both limbs pass through lies outside both bodies, so neither claims
    it and the scene renders without the ranges that order overlapping bodies.  The
    bodies are large enough for the rasterizer to draw them on the detector grid; a
    smaller body is drawn on a fine grid of its own, which covers part of the pixel
    holding that sample.
    """
    scene = frame_scene(
        size=69,
        oversample=1,
        bodies=[
            disc_body(34.5, 34.5, 8.0, name='A', anti_aliasing=0.0),
            disc_body(34.5, 50.5, 8.0, name='C', anti_aliasing=0.0),
        ],
    )
    _, meta = render_scene(scene)
    assert not np.any(meta['body_masks'][0] & meta['body_masks'][1])


def test_limb_band_reaching_the_center_includes_it() -> None:
    """A limb band whose inner edge reaches the body center includes the center sample."""
    grid = project_ellipsoid((9, 9), (4.5, 4.5), 2.0, semi_b_px=2.0, semi_c_px=2.0)
    band = limb_band(grid, synthesize_relief_field(0.02, 15.0, 4), width_px=3.0)
    assert bool(band[4, 4])


# ----------------------------------------------------------------------------
# A frame one detector pixel tall or wide
# ----------------------------------------------------------------------------


@pytest.mark.parametrize(('size', 'center'), [((1, 8), (0.5, 4.0)), ((8, 1), (4.0, 0.5))])
def test_cratered_body_renders_on_a_one_pixel_axis(
    size: tuple[int, int], center: tuple[float, float]
) -> None:
    """A cratered body in a frame one detector pixel tall or wide renders its light.

    Parameters:
        size: The frame dimensions (rows, columns).
        center: The body center (v, u).
    """
    grid = RenderGrid(size)
    spec = EllipsoidBodySpec(
        2.0,
        2.0,
        2.0,
        crater_fill=0.25,
        anti_aliasing=1.0,
        crater_seed=3,
        phase_angle=0.3,
    )
    assert float(create_ellipsoid_body(size, center, spec, grid).sum()) > 0.0


def test_the_emission_cosine_follows_each_pixels_ray_in_perspective() -> None:
    """The emission cosine is the normal's component toward the camera along the pixel's ray.

    A sphere of radius 30 seen from 90 px has the normal component ``z`` of 0.6 where the
    line of sight 30.5 px from the axis meets it.  That line makes a shallower angle with
    the normal.  The cosine is the dot product with the direction back to the camera.
    """
    radius, focal, size = 30.0, 90.0, 128
    grid = project_ellipsoid(
        (size, size),
        (size / 2.0, size / 2.0),
        radius,
        semi_b_px=radius,
        semi_c_px=radius,
        view=BodyView(focal),
    )
    normals = ellipsoid_image_normals(grid)
    emission = ellipsoid._emission_cosines(grid, normals)
    row, col = size // 2, size // 2 + 30
    offset_v, offset_u = 0.5, 30.5
    camera = np.array([0.0, 0.0, focal])
    ray = np.array([offset_v, offset_u, -focal])
    ray /= np.linalg.norm(ray)
    along = float(camera @ ray)
    near = -along - math.sqrt(along**2 - (camera @ camera - radius**2))
    point = camera + near * ray
    expected = float((point / radius) @ -ray)
    assert emission[row, col] == pytest.approx(expected, abs=1e-6)
    assert emission[row, col] < normals[2][row, col]


def _perspective_crater_count(turn: float, *, offset_vu: tuple[float, float]) -> int:
    """The crater count of a sphere of radius 30 at focal length 90 turned by a roll.

    The body sits ``offset_vu`` off the optical axis before the roll.  The roll turns that
    offset about the boresight as it turns the body.

    Parameters:
        turn: The planted roll, in radians.
        offset_vu: The unrolled body's offset from the optical axis, in pixels.

    Returns:
        The number of crater sites.
    """
    size, radius = 128, 30.0
    cos_turn, sin_turn = math.cos(turn), math.sin(turn)
    view = BodyView(
        90.0,
        cos_turn * offset_vu[0] - sin_turn * offset_vu[1],
        sin_turn * offset_vu[0] + cos_turn * offset_vu[1],
    )
    spec = EllipsoidBodySpec(
        semi_a_px=radius,
        semi_b_px=radius,
        semi_c_px=radius,
        crater_fill=1.0,
        crater_max_radius=0.25,
        crater_seed=1,
        view=view,
        rotation_z=-turn,
        crater_turn=turn,
    )
    grid = project_ellipsoid(
        (size, size),
        (size / 2.0, size / 2.0),
        radius,
        semi_b_px=radius,
        semi_c_px=radius,
        rotation_z=-turn,
        view=view,
    )
    return ellipsoid._crater_layout(grid, spec, None).count


def test_a_rolled_perspective_body_keeps_its_crater_count() -> None:
    """A roll rotates the same crater realization.  The perspective outline sets the count.

    The sphere of radius 30 at focal length 90 has 56 crater sites without a roll.  Only 50 sit
    inside the orthographic outline.  The same sphere turned by a roll draws among the
    sites of the unrolled body.
    """
    assert _perspective_crater_count(0.0, offset_vu=(0.0, 0.0)) == 56
    assert _perspective_crater_count(math.radians(30.0), offset_vu=(0.0, 0.0)) == 56


def test_an_off_axis_rolled_perspective_body_counts_in_the_unrolled_view() -> None:
    """The roll turns the camera offset with the body, so the unrolled layout turns it back.

    The sphere stands 40 px off the optical axis, where the perspective outline is not
    circular.  The count of the rolled body is the count of the unrolled one.
    """
    offset = (40.0, 15.0)
    unrolled = _perspective_crater_count(0.0, offset_vu=offset)
    assert _perspective_crater_count(math.radians(30.0), offset_vu=offset) == unrolled
    assert _perspective_crater_count(math.radians(-110.0), offset_vu=offset) == unrolled


# ----------------------------------------------------------------------------
# The coverage of the pixels crossed by the outline on an oversampled grid
# ----------------------------------------------------------------------------


def _true_disc_coverage(
    center: tuple[float, float], radius: float, pixel: tuple[int, int]
) -> float:
    """The fraction of a pixel's area inside a disc, integrated over 10000 columns.

    Parameters:
        center: The disc center (v, u) in pixel corner coordinates.
        radius: The disc radius in pixels.
        pixel: The pixel's row and column.

    Returns:
        The covered fraction.
    """
    row, col = pixel
    u = col + (np.arange(10000) + 0.5) / 10000.0
    half_chord = np.sqrt(np.maximum(radius**2 - (u - center[1]) ** 2, 0.0))
    top = np.clip(center[0] - half_chord, row, row + 1.0)
    bottom = np.clip(center[0] + half_chord, row, row + 1.0)
    return float(np.mean(bottom - top))


def test_a_limb_along_a_grid_axis_covers_each_pixel_by_its_area() -> None:
    """At oversampling 4 a limb along a grid axis covers each pixel by its true area.

    The top of a disc of radius 40 px crosses the central column, 50, 0.37 px below the
    top edge of its pixel in row 10, so that pixel is covered by 0.63, and the 4 x 4
    render pixels' centers give it 0.75.  The disc's curve lowers the true coverage to
    0.62 in columns 49 and 51 and 0.58 in columns 48 and 52.  Each render pixel crossed
    by the outline is sampled on 4 x 4 points, so each detector pixel's coverage comes
    from 16 rows of points and lies within half a row, 1/32, of its true coverage.
    """
    radius, oversample = 40.0, 4
    center = (50.37, 50.5)
    spec = EllipsoidBodySpec(radius * oversample, radius * oversample, radius * oversample)
    size = 100 * oversample
    drawn = render_ellipsoid_body(
        (size, size),
        (center[0] * oversample, center[1] * oversample),
        dataclasses.replace(spec, anti_aliasing=1.0),
        RenderGrid((100, 100), oversample),
    )
    coverage = _detector(drawn.silhouette, oversample)
    for col in range(48, 53):
        truth = _true_disc_coverage(center, radius, (10, col))
        assert coverage[10, col] == pytest.approx(truth, abs=1.0 / 32.0)


def test_a_crossed_pixel_takes_the_coverage_of_a_supersampled_grid() -> None:
    """A pixel crossed by the outline is covered as on a grid supersampled 4 times.

    The body has limb relief and is seen in perspective, so the relief outline and the
    camera's lines of sight both place each sample.  Each pixel's coverage is the
    fraction of the supersampled grid's 4 x 4 samples inside the body.
    """
    size, radius = (40, 44), 15.0
    arguments: dict[str, Any] = {
        'semi_b_px': radius * 0.9,
        'semi_c_px': radius,
        'rotation_z': 0.4,
        'sub_observer_lat': 0.3,
        'view': BodyView(120.0, 6.0, -4.0),
    }
    field = synthesize_relief_field(0.03, 15.0, 4)
    grid = project_ellipsoid(size, (20.3, 21.8), radius, **arguments)
    fine = project_ellipsoid(size, (20.3, 21.8), radius, anti_aliasing=1.0, **arguments)
    expected = _detector(silhouette_mask(fine, field).astype(np.float64), 4)
    coverage = coverage_mask(*silhouette_coverage(grid, field, subsamples=4))
    np.testing.assert_array_equal(coverage, expected)


def test_a_crossed_pixel_inside_a_transit_umbra_renders_dark() -> None:
    """A crossed render pixel takes a transit's shadow at its own center.

    At oversample 4 the top of a sphere of radius 96.25 render pixels crosses render pixel
    (31, 128) three quarters of the way down from its top edge, so the body covers a
    quarter of the pixel and the pixel's center lies outside the body.  The center lies
    inside a fully dark shadow 2.05 detector pixels in radius, whose edge passes between
    it and the centers of the pixels below it.
    """
    radius = 96.25
    spec = EllipsoidBodySpec(
        radius,
        radius,
        radius,
        anti_aliasing=1.0,
        photometric_law='lommel_seeliger',
        transits=(TransitSpec(shadow=(-26.0, 0.0, 2.05, 1.0)),),
    )
    drawn = render_ellipsoid_body((256, 256), (128.0, 128.0), spec, RenderGrid((64, 64), 4))
    assert drawn.silhouette[31, 128] == pytest.approx(0.25)
    assert drawn.intensity[31, 128] == 0.0


def test_a_body_running_off_the_frame_renders_its_edge_pixels_as_a_larger_frame() -> None:
    """Where a body runs off the frame, the frame's edge pixels match a larger frame's.

    At oversample 4 the top of a sphere of radius 120 render pixels crosses the frame's
    first row 0.3 render pixels below the frame's top edge, above the sphere's center.
    The first-row pixels near the center have their centers inside the body and are
    crossed by the outline.  The frame is drawn whole and as the middle of a frame 16
    render pixels larger on every side.
    """
    radius, oversample, pad = 120.0, 4, 16
    spec = EllipsoidBodySpec(radius, radius, radius, anti_aliasing=1.0)
    center = (0.3 + radius, 16.0)
    frame = render_ellipsoid_body((32, 32), center, spec, RenderGrid((8, 8), oversample))
    larger = render_ellipsoid_body(
        (32 + 2 * pad, 32 + 2 * pad),
        (center[0] + pad, center[1] + pad),
        spec,
        RenderGrid((16, 16), oversample),
    )
    middle = (slice(pad, pad + 32), slice(pad, pad + 32))
    np.testing.assert_array_equal(frame.silhouette, larger.silhouette[middle])
    np.testing.assert_array_equal(frame.intensity, larger.intensity[middle])
