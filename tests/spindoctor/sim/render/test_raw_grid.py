"""Tests of the raw vidicon grid: the map to the GEOMED grid, and the frame's trip there."""

from __future__ import annotations

# The package applies its NumPy SIMD pin on import, so it comes before NumPy.
import tests  # noqa: F401  # isort: skip

import numpy as np
import pytest
from scipy.spatial import Delaunay
from tests.spindoctor.sim.scenes import settings_for, typed_scene

from spindoctor.sim.instruments.resolvers import RESEAU_DIR
from spindoctor.sim.render.optics.stage import apply_optics, apply_stray_light
from spindoctor.sim.render.raw_grid import (
    RawGridMap,
    integrate_to_raw,
    raw_grid_map,
    resample_to_geomed,
)
from spindoctor.sim.render.stages import RenderGrid, SimFrame, downsample_to_detector
from spindoctor.sim.render.telemetry.stage import apply_telemetry


@pytest.fixture(scope='module')
def rmap() -> RawGridMap:
    """The Voyager 2 narrow angle camera's map."""
    return raw_grid_map('vgiss_2_nac', 800, 1000)


def test_the_map_stretches_the_raw_grid_as_the_tiepoints_do(rmap: RawGridMap) -> None:
    """The median GEOMED pixels per raw pixel match the tiepoint measurement, 1.175."""
    assert float(np.median(rmap.stretch)) == pytest.approx(1.175, abs=0.012)


def test_the_raw_frame_covers_most_of_the_geomed_frame(rmap: RawGridMap) -> None:
    """The product's resample border is about a tenth of the frame."""
    assert float(rmap.covered.mean()) == pytest.approx(0.89, abs=0.03)


def test_the_covered_area_reaches_beyond_the_marks_hull(rmap: RawGridMap) -> None:
    """The archive fills GEOMED pixels outside the marks' hull, so the map covers some."""
    table = np.loadtxt(RESEAU_DIR / 'vgiss_2_nac.csv', delimiter=',', skiprows=1)
    gv, gu = np.mgrid[0:1000, 0:1000]
    in_hull = Delaunay(table[:, 1:3]).find_simplex(np.column_stack([gv.ravel(), gu.ravel()])) >= 0
    assert int(np.count_nonzero(rmap.covered.ravel() & ~in_hull)) > 4000


@pytest.mark.parametrize(
    ('edge', 'measured_px'), [('top', 10), ('bottom', 8), ('left', 10), ('right', 8)]
)
def test_the_uncovered_border_follows_the_archive_fill(
    rmap: RawGridMap, edge: str, measured_px: int
) -> None:
    """Each edge's uncovered width is within 2 px of the measured median fill of the camera."""
    covered = rmap.covered
    lines = {
        'top': covered,
        'bottom': covered[::-1],
        'left': covered.T,
        'right': covered.T[::-1],
    }[edge]
    width = int(np.argmax(lines.any(axis=1)))
    assert abs(width - measured_px) <= 2


def test_a_raw_pixel_beyond_the_marks_hull_maps_past_the_marks(rmap: RawGridMap) -> None:
    """The raw frame corner lands past the nearest mark (at 24.4 on the GEOMED line)."""
    assert float(rmap.raw_to_geo[0, 0, 0]) < 14.0


def test_a_raw_pixel_maps_to_its_marks_geomed_place(rmap: RawGridMap) -> None:
    """A mark's raw position maps to its GEOMED position, through the nearest raw pixel."""
    table = np.loadtxt(RESEAU_DIR / 'vgiss_2_nac.csv', delimiter=',', skiprows=1)
    mark = table[100]
    iv, iu = round(mark[3]), round(mark[4])
    assert np.hypot(*(rmap.raw_to_geo[:, iv, iu] - mark[1:3])) < 3.0


CAMERAS = ('vgiss_1_nac', 'vgiss_1_wac', 'vgiss_2_nac', 'vgiss_2_wac')


def _orientations(rmap: RawGridMap) -> tuple[np.ndarray, np.ndarray]:
    """The signed area of each mesh triangle on the GEOMED grid and on the raw grid."""

    def area(nodes: np.ndarray) -> np.ndarray:
        a, b, c = (nodes[rmap.triangles[:, k]] for k in range(3))
        signed: np.ndarray = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (
            c[:, 0] - a[:, 0]
        )
        return signed

    return area(rmap.nodes_geo), area(rmap.nodes_raw)


@pytest.mark.parametrize('camera', CAMERAS)
def test_no_triangle_of_the_mesh_folds(camera: str) -> None:
    """Every triangle keeps its orientation from the GEOMED grid to the raw grid."""
    geo, raw = _orientations(raw_grid_map(camera, 800, 1000))
    assert int(np.count_nonzero(np.sign(geo) != np.sign(raw))) == 0


@pytest.mark.parametrize('camera', CAMERAS)
def test_the_mesh_spans_the_whole_raw_grid(camera: str) -> None:
    """No raw pixel center lies beyond the mesh, so every raw pixel has a GEOMED place."""
    assert bool(np.isfinite(raw_grid_map(camera, 800, 1000).raw_to_geo).all())


@pytest.mark.parametrize('camera', CAMERAS)
def test_a_point_returns_to_its_place_through_the_raw_grid(camera: str) -> None:
    """A GEOMED point carried to the raw grid and back moves under a millionth of a pixel.

    The two directions share one set of triangles, so the round trip is exact to round-off
    over the frame, interior and edges alike (measured maximum 6e-13 px).
    """
    rmap = raw_grid_map(camera, 800, 1000)
    axis = np.arange(0.0, 1000.0, 7.5)
    points = np.array([(v, u) for v in axis for u in axis], dtype=np.float64)
    raw = rmap.geo_to_raw_at(points)
    inside = np.isfinite(raw[:, 0]) & (raw.min(axis=1) >= 0.0) & (raw.max(axis=1) <= 799.0)
    back = rmap.raw_to_geo_at(raw[inside])
    assert float(np.abs(back - points[inside]).max()) < 1e-6


@pytest.mark.parametrize('camera', CAMERAS)
def test_a_source_near_a_frame_edge_keeps_its_flux(camera: str) -> None:
    """A Gaussian near each frame edge keeps its flux through the raw grid and back, to 3%.

    The sources sit just inside the covered border at three places along each edge.  The
    measured range of the flux ratio is 0.979 to 1.019, from the bilinear resample of a
    1.5 px Gaussian.
    """
    rmap = raw_grid_map(camera, 800, 1000)
    covered = rmap.covered
    gv, gu = np.mgrid[0:1000, 0:1000].astype(np.float64)
    sources = []
    for along in (200, 500, 800):
        for line, at in ((covered[:, along], 'v'), (covered[along, :], 'u')):
            rows = np.flatnonzero(line)
            for index in (rows[0] + 8, rows[-1] - 8):
                sources.append((index, along) if at == 'v' else (along, index))
    image = np.zeros((1000, 1000))
    for v, u in sources:
        image += np.exp(-((gv - v) ** 2 + (gu - u) ** 2) / (2.0 * 1.5**2))
    signal, _ = integrate_to_raw(image, image * 0.0, rmap, factor=1)
    back = resample_to_geomed(signal, rmap, fill=0.0)
    worst = max(
        abs(
            back[v - 10 : v + 11, u - 10 : u + 11].sum()
            / image[v - 10 : v + 11, u - 10 : u + 11].sum()
            - 1.0
        )
        for v, u in sources
    )
    assert worst < 0.03


def test_integrating_a_constant_plane_keeps_the_constant(rmap: RawGridMap) -> None:
    """A raw pixel keeps the DN of a uniform frame, as the archive's resample does."""
    plane = np.full((4000, 4000), 7.0)
    signal, _ = integrate_to_raw(plane, plane * 0.0, rmap, factor=4)
    assert float(signal[400, 400]) == pytest.approx(7.0)


@pytest.mark.parametrize('camera', CAMERAS)
def test_a_constant_plane_with_the_footprints_margin_integrates_to_one(camera: str) -> None:
    """Every raw pixel of a constant-one plane that holds the footprints' reach is 1 to 1e-8."""
    rmap = raw_grid_map(camera, 800, 1000)
    side = 1000 + 2 * rmap.reach_px
    plane = np.ones((side, side))
    signal, _ = integrate_to_raw(plane, plane, rmap, factor=1, origin=rmap.reach_px)
    assert float(np.abs(signal - 1.0).max()) < 1e-8


@pytest.mark.parametrize('camera', CAMERAS)
def test_a_constant_plane_with_the_footprints_margin_resamples_to_one(camera: str) -> None:
    """Every covered GEOMED pixel of a constant-one plane resamples to 1."""
    rmap = raw_grid_map(camera, 800, 1000)
    side = 1000 + 2 * rmap.reach_px
    plane = np.ones((side, side))
    signal, _ = integrate_to_raw(plane, plane, rmap, factor=1, origin=rmap.reach_px)
    back = resample_to_geomed(signal, rmap, fill=0.0)
    assert float(np.abs(back[rmap.covered] - 1.0).max()) < 1e-8


def test_a_plane_cut_to_the_frame_loses_the_light_past_it() -> None:
    """Without the margin, the wide angle camera's edge raw pixels fall outside the planes."""
    rmap = raw_grid_map('vgiss_2_wac', 800, 1000)
    plane = np.ones((1000, 1000))
    signal, _ = integrate_to_raw(plane, plane, rmap, factor=1)
    assert float(signal.min()) == 0.0


def test_the_footprints_reach_is_the_distance_the_edge_pixels_map_past_the_frame() -> None:
    """The reach of the four cameras' footprints, in whole GEOMED pixels."""
    reach = {camera: raw_grid_map(camera, 800, 1000).reach_px for camera in CAMERAS}
    assert reach == {'vgiss_1_nac': 0, 'vgiss_1_wac': 0, 'vgiss_2_nac': 0, 'vgiss_2_wac': 7}


def test_integrating_a_point_plane_keeps_its_density(rmap: RawGridMap) -> None:
    """The point-source plane keeps its per-pixel value over a raw pixel too."""
    plane = np.full((1000, 1000), 3.0)
    _, point = integrate_to_raw(plane * 0.0, plane, rmap, factor=1)
    assert float(point[400, 400]) == pytest.approx(3.0)


def test_resampling_a_constant_raw_frame_fills_the_covered_pixels(rmap: RawGridMap) -> None:
    """A uniform raw frame resamples to the same value over the covered GEOMED pixels."""
    out = resample_to_geomed(np.full((800, 800), 5.0), rmap, fill=0.0)
    assert float(out[rmap.covered].min()) == pytest.approx(5.0)


def test_resampling_leaves_the_border_at_the_fill(rmap: RawGridMap) -> None:
    """A GEOMED pixel not covered by the raw frame takes the fill value."""
    out = resample_to_geomed(np.full((800, 800), 5.0), rmap, fill=-1.0)
    assert float(out[0, 0]) == -1.0


def test_resampling_interpolates_bilinearly(rmap: RawGridMap) -> None:
    """A ramp along the line axis resamples to the raw position of each GEOMED pixel."""
    ramp = np.tile(np.arange(800, dtype=np.float64)[:, None], (1, 800))
    out = resample_to_geomed(ramp, rmap, fill=0.0)
    assert float(out[500, 500]) == pytest.approx(float(rmap.geo_to_raw[0, 500, 500]))


def _full_frame(instrument: str, size: int) -> SimFrame:
    """An all-ones frame of a full-size scene on a detector grid of factor 1."""
    params = {'instrument': instrument, 'random_seed': 7, 'size_v': size, 'size_u': size}
    return SimFrame(
        signal=np.ones((size, size), dtype=np.float64),
        point_e=np.zeros((size, size), dtype=np.float64),
        settings=settings_for(params),
        scene=typed_scene(params),
        grid=RenderGrid((size, size)),
    )


def test_the_downsample_carries_a_full_voyager_frame_to_its_raw_grid() -> None:
    """A full GEOMED frame of a camera with a raw grid leaves the downsample 800 by 800."""
    frame = _full_frame('vgiss_2_nac', 1000)
    downsample_to_detector(frame)
    assert frame.signal.shape == (800, 800)


def test_the_downsample_integrates_the_planes_margin_into_the_raw_frame() -> None:
    """A wide angle frame that carries its footprints' margin leaves every raw pixel lit."""
    params = {'instrument': 'vgiss_2_wac', 'random_seed': 7, 'size_v': 1000, 'size_u': 1000}
    settings = settings_for(params)
    margin = settings.grid.to_render_count(settings.margin_px)
    side = 1000 + 2 * margin
    frame = SimFrame(
        signal=np.ones((side, side), dtype=np.float64),
        point_e=np.zeros((side, side), dtype=np.float64),
        settings=settings,
        scene=typed_scene(params),
        grid=RenderGrid((1000, 1000)),
        margin=margin,
    )
    downsample_to_detector(frame)
    assert float(np.abs(frame.signal - 1.0).max()) < 1e-8


def test_the_downsample_records_the_map_of_a_raw_frame() -> None:
    """The frame carries the camera's map for the telemetry stage to resample with."""
    frame = _full_frame('vgiss_2_nac', 1000)
    downsample_to_detector(frame)
    assert frame.raw_grid is raw_grid_map('vgiss_2_nac', 800, 1000)


def test_the_downsample_leaves_a_subframe_on_its_own_grid() -> None:
    """A frame smaller than the camera's product frame has no place on the raw grid."""
    frame = _full_frame('vgiss_2_nac', 64)
    downsample_to_detector(frame)
    assert frame.signal.shape == (64, 64)


def test_the_downsample_leaves_a_camera_without_a_raw_grid_alone() -> None:
    """A camera without a raw grid keeps its detector grid."""
    frame = _full_frame('generic', 64)
    downsample_to_detector(frame)
    assert frame.raw_grid is None


def _telemetry_frame(artifacts: dict[str, object]) -> SimFrame:
    """A full Voyager frame, carried to its raw grid, with the telemetry artifacts set."""
    params = {
        'instrument': 'vgiss_2_nac',
        'random_seed': 7,
        'size_v': 1000,
        'size_u': 1000,
        'artifacts': artifacts,
    }
    frame = SimFrame(
        signal=np.full((1000, 1000), 0.5, dtype=np.float64),
        point_e=np.zeros((1000, 1000), dtype=np.float64),
        settings=settings_for(params),
        scene=typed_scene(params),
        grid=RenderGrid((1000, 1000)),
    )
    downsample_to_detector(frame)
    return frame


def test_the_telemetry_stage_resamples_a_raw_frame_to_the_product_grid() -> None:
    """A raw frame leaves the telemetry stage on the 1000 by 1000 product grid."""
    frame = _telemetry_frame({})
    apply_telemetry(frame)
    assert frame.signal.shape == (1000, 1000)


def test_the_telemetry_stage_leaves_the_resample_border_at_the_marker() -> None:
    """A product pixel not covered by the raw frame is the missing-data marker, 0."""
    frame = _telemetry_frame({})
    apply_telemetry(frame)
    assert float(frame.signal[0, 0]) == 0.0


def test_the_telemetry_stage_keeps_the_level_of_a_covered_pixel() -> None:
    """The resample keeps the DN of a uniform frame where the raw frame covers the product."""
    frame = _telemetry_frame({})
    apply_telemetry(frame)
    assert float(frame.signal[500, 500]) == pytest.approx(0.5)


def test_the_reseau_scars_of_a_raw_frame_sit_at_its_raw_marks() -> None:
    """The scars act on the raw grid, where the table's raw positions are the marks'."""
    frame = _telemetry_frame({'reseau_scars': {'probability': 1.0}})
    apply_telemetry(frame)
    assert frame.truth['artifacts']['reseau_scars']['marks'] > 150


def _border_pixels_are_the_marker(frame: SimFrame, rmap: RawGridMap) -> bool:
    """Whether every product pixel not covered by the raw frame holds the marker, 0."""
    return bool((frame.signal[~rmap.covered] == 0.0).all())


def test_line_garble_leaves_the_uncovered_border_at_the_marker() -> None:
    """Garbled lines write only covered pixels, and the record starts each at a covered one."""
    frame = _telemetry_frame({'line_garble': {'expected_events': 400.0}})
    rmap = frame.raw_grid
    assert rmap is not None
    apply_telemetry(frame)
    lines = frame.truth['artifacts']['line_garble']['lines']
    assert _border_pixels_are_the_marker(frame, rmap)
    assert all(rmap.covered[line['row'], line['garble_from']] for line in lines)


def test_pixel_spikes_leave_the_uncovered_border_at_the_marker() -> None:
    """Spiked pixels are covered, and the record lists only pixels the mode changed."""
    frame = _telemetry_frame({'pixel_spikes': {'expected_events': 4000.0}})
    rmap = frame.raw_grid
    assert rmap is not None
    apply_telemetry(frame)
    pixels = frame.truth['artifacts']['pixel_spikes']['pixels']
    assert _border_pixels_are_the_marker(frame, rmap)
    assert all(rmap.covered[v, u] for v, u in pixels)


def _stray_frame() -> SimFrame:
    """A dark full Voyager 2 wide angle frame, with its footprint margin, and a linear stray field.

    The ramp rises toward the top edge, so the margin past it is brighter than the frame.
    """
    params = {
        'instrument': 'vgiss_2_wac',
        'random_seed': 7,
        'size_v': 1000,
        'size_u': 1000,
        'optics': {'stray_light': {'amplitude': 0.2, 'direction_deg': 180.0, 'model': 'linear'}},
    }
    settings = settings_for(params)
    margin = settings.grid.to_render_count(settings.margin_px)
    side = 1000 + 2 * margin
    return SimFrame(
        signal=np.zeros((side, side), dtype=np.float64),
        point_e=np.zeros((side, side), dtype=np.float64),
        settings=settings,
        scene=typed_scene(params),
        grid=RenderGrid((1000, 1000)),
        margin=margin,
    )


def test_stray_light_covers_the_raw_footprints_past_the_frame() -> None:
    """The covered pixels at the top edge match the field and are not dark.

    A raw pixel at the edge averages the planes over a footprint that reaches 7 px past
    the frame, so a field that stopped at the frame would leave it half dark.  Measured
    over the covered pixels of the whole frame, the largest difference is 1.6e-5 of an
    amplitude of 0.2.
    """
    frame = _stray_frame()
    apply_optics(frame)
    downsample_to_detector(frame)
    assert frame.raw_grid is not None
    covered = frame.raw_grid.covered
    apply_telemetry(frame)
    direct = 0.2 * (999 - np.arange(1000.0))[:, None] / 999.0 * np.ones((1, 1000))
    top = covered[:8]
    assert float(np.abs(frame.signal[:8] - direct[:8])[top].max()) < 1e-4


def test_stray_light_leaves_the_frame_interior_as_the_frame_alone_has_it() -> None:
    """The field inside the frame is the field of a frame that has no margin."""
    frame = _stray_frame()
    apply_optics(frame)
    expected = np.zeros((1000, 1000), dtype=np.float64)
    apply_stray_light(expected, amplitude=0.2, direction_deg=180.0, model='linear')
    assert np.array_equal(frame.signal[frame.frame_box], expected)
