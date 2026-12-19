"""Tests for the shadows between a ring system and its planet, and for a Sun in the ring plane."""

import math
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from tests.spindoctor.sim.scenes import (
    render_ring_mapping,
    ring_system_block,
)

from spindoctor.sim.render.bodies.photometry import SurfaceReflectance
from spindoctor.sim.render.rings import render as render_module
from spindoctor.sim.render.rings import shadows as shadows_module
from spindoctor.sim.render.rings import sliver as sliver_module
from spindoctor.sim.render.rings.shadows import (
    RingPlanet,
    RingShadowCaster,
    RingSun,
    Spheroid,
    footprint_sun_transmission,
    planet_shadow_function,
    planet_shadow_lit_fraction,
    planet_view_projection,
    ring_frame,
    ring_lit_share,
    ring_plane_crossing,
    ring_sun,
    spheroid_sky_points,
    sun_direction,
    sun_for_ring_elevation,
)
from spindoctor.sim.render.rings.sliver import sliver_candidates, sliver_half_width
from spindoctor.sim.render.stages import RenderGrid
from spindoctor.sim.shared.body_view import BodyView
from spindoctor.sim.shared.ellipsoid import project_ellipsoid
from spindoctor.sim.shared.ring_projection import (
    RingProjection,
    ring_camera_axes,
    ring_plane_from_sky,
    ring_sight_rays,
    ring_sky_from_plane,
)
from spindoctor.support.types import NDArrayFloatType

# Saturn's equatorial and polar radii, in km.
# A planet that does not reflect light, and one that reflects all of it as a Lambert surface.
_DARK = SurfaceReflectance.uniform(0.0)
_WHITE = SurfaceReflectance.uniform(1.0)
_SATURN_RE = 60268.0
_SATURN_RP = 54364.0
_SPHERE = Spheroid(equatorial_radius=_SATURN_RE, polar_radius=_SATURN_RE)
_OBLATE = Spheroid(equatorial_radius=_SATURN_RE, polar_radius=_SATURN_RP)
_SHADOW_PLANET = RingPlanet(
    name='SATURN', shape=Spheroid(equatorial_radius=12.0, polar_radius=11.0), surface=_DARK
)
# A ramp whose optical depth rises from 0 at radius 10 to 2 at radius 40, where it
# steps back to 0.
_GRAZING_RAMP: dict[str, Any] = {
    'kind': 'ramp',
    'tau': 2.0,
    'width_px': 30.0,
    'side': 'out',
    'orbit': {'a_px': 10.0, 'ae_px': 0.0, 'long_peri_deg': 0.0, 'rate_peri_deg_per_day': 0.0},
}


def _in_plane_sun(longitude: float) -> RingSun:
    """A Sun in the ring plane at a ring longitude, in radians."""
    return RingSun(x=math.cos(longitude), y=math.sin(longitude), z=0.0)


@pytest.mark.parametrize('radius_km', [74500.0, 137000.0])
def test_shadow_edge_lies_asin_r_over_r_from_the_anti_sun_direction(radius_km: float) -> None:
    """With the Sun in the ring plane, a sphere's shadow edge is asin(R/r) from anti-Sun."""
    sun_longitude = 1.0
    edge = sun_longitude + math.pi + math.asin(_SATURN_RE / radius_km)
    value = planet_shadow_function(
        np.array([radius_km]), np.array([edge]), sun=_in_plane_sun(sun_longitude), planet=_SPHERE
    )
    assert abs(float(value[0])) < 1.0e-9 * _SATURN_RE**2


def test_oblate_shadow_matches_a_ray_trace_to_the_spheroid() -> None:
    """A ring-plane point is in the oblate planet's shadow exactly when its Sun ray hits it."""
    elevation = math.radians(20.0)
    sun = RingSun(x=math.cos(elevation), y=0.0, z=math.sin(elevation))
    rng = np.random.default_rng(1)
    r = rng.uniform(61000.0, 200000.0, 20000)
    lam = rng.uniform(0.0, 2.0 * math.pi, 20000)
    shadowed = planet_shadow_function(r, lam, sun=sun, planet=_OBLATE) < 0.0
    scale = np.array([1.0 / _SATURN_RE, 1.0 / _SATURN_RE, 1.0 / _SATURN_RP])
    ray = np.array([sun.x, sun.y, sun.z]) * scale
    start = np.stack([r * np.cos(lam) * scale[0], r * np.sin(lam) * scale[1], 0.0 * r])
    leading = float(ray @ ray)
    half = (start * ray[:, np.newaxis]).sum(axis=0)
    discriminant = half * half - leading * ((start * start).sum(axis=0) - 1.0)
    far_root = (-half + np.sqrt(np.maximum(discriminant, 0.0))) / leading
    hits = (discriminant > 0.0) & (far_root > 0.0)
    assert int(np.count_nonzero(shadowed != hits)) == 0


def test_oblate_shadow_tip_lies_beyond_the_spheres() -> None:
    """The oblate planet's shadow reaches its tip at Re / sqrt(1 - k) along anti-Sun."""
    elevation = math.radians(10.0)
    sun = RingSun(x=math.cos(elevation), y=0.0, z=math.sin(elevation))
    stretched = math.sin(elevation) ** 2 * (_SATURN_RE / _SATURN_RP) ** 2
    tip = _SATURN_RE / math.sqrt(stretched / (math.cos(elevation) ** 2 + stretched))
    value = planet_shadow_function(np.array([tip]), np.array([math.pi]), sun=sun, planet=_OBLATE)
    assert abs(float(value[0])) < 1.0e-9 * _SATURN_RE**2


def test_sun_behind_the_observer_stands_at_the_opening_angle() -> None:
    """At phase angle 0 the Sun's elevation above the rings is the observer's opening angle."""
    frame = ring_frame(RingProjection(23.0, 40.0))
    sun = ring_sun(sun_direction(illumination_angle_deg=77.0, phase_angle_deg=0.0), frame)
    assert sun.elevation_deg == pytest.approx(23.0, abs=1e-12)


def test_scene_sun_for_an_elevation_reaches_it() -> None:
    """The scene Sun solved for an elevation and phase angle stands at that elevation."""
    illumination, phase = sun_for_ring_elevation(
        opening_deg_obs=18.0, opening_deg_sun=-10.5, node_deg=-6.0, phase_angle_deg=35.0
    )
    frame = ring_frame(RingProjection(18.0, -6.0))
    sun = ring_sun(sun_direction(illumination_angle_deg=illumination, phase_angle_deg=phase), frame)
    assert sun.elevation_deg == pytest.approx(-10.5, abs=1e-9)


def test_scene_sun_beyond_the_largest_phase_keeps_the_elevation() -> None:
    """A phase angle past 180 less both opening angles drops to it, at the elevation.

    Seen from a ring plane opened 30 deg toward the observer, a Sun 60 deg above it
    stands at most 90 deg from the observer's direction, so phase 120 deg is out of reach.
    """
    illumination, phase = sun_for_ring_elevation(
        opening_deg_obs=30.0, opening_deg_sun=60.0, phase_angle_deg=120.0
    )
    frame = ring_frame(RingProjection(30.0, 0.0))
    sun = ring_sun(sun_direction(illumination_angle_deg=illumination, phase_angle_deg=phase), frame)
    assert phase == pytest.approx(90.0, abs=1e-12)
    assert sun.elevation_deg == pytest.approx(60.0, abs=1e-9)


def test_turning_the_scene_sun_turns_the_shadow() -> None:
    """A scene Sun turned in the image plane moves the planet's shadow to another longitude."""
    frame = ring_frame(RingProjection(20.0, 0.0))
    before = ring_sun(sun_direction(illumination_angle_deg=60.0, phase_angle_deg=40.0), frame)
    after = ring_sun(sun_direction(illumination_angle_deg=240.0, phase_angle_deg=40.0), frame)
    point = (np.array([100000.0]), np.array([before.longitude + math.pi]))
    shadowed_before = float(planet_shadow_function(*point, sun=before, planet=_SPHERE)[0]) < 0.0
    shadowed_after = float(planet_shadow_function(*point, sun=after, planet=_SPHERE)[0]) < 0.0
    assert shadowed_before != shadowed_after


def test_pixel_straddling_the_shadow_edge_is_lit_by_its_uncovered_fraction() -> None:
    """A pixel whose center lies 0.2 px inside the straight shadow edge keeps 30% of its light."""
    # The Sun in the ring plane along longitude 0, a sphere of radius 10 px, and a face-on
    # grid whose rows run along the shadow's edge at y = -10.
    sun = _in_plane_sun(0.0)
    planet = Spheroid(equatorial_radius=10.0, polar_radius=10.0)
    x = -np.arange(30.0, 36.0)[np.newaxis, :]
    y = (np.arange(5.0) - 9.8 - 2.0)[:, np.newaxis] * np.ones_like(x)
    x = x * np.ones_like(y)
    lit = planet_shadow_lit_fraction(np.hypot(x, y), np.arctan2(y, x), sun=sun, planet=planet)
    assert float(lit[2, 3]) == pytest.approx(0.3, abs=1e-6)


def test_surface_point_lies_on_the_spheroid() -> None:
    """The surface point under a line of sight lies on the oblate planet."""
    x, y, z, hit = spheroid_sky_points(
        np.array([30000.0]),
        np.array([10000.0]),
        projection=RingProjection(20.0, 30.0),
        planet=_OBLATE,
    )
    radius = (x / _SATURN_RE) ** 2 + (y / _SATURN_RE) ** 2 + (z / _SATURN_RP) ** 2
    assert bool(hit[0])
    assert float(radius[0]) == pytest.approx(1.0, abs=1e-12)


def test_an_orthographic_planet_view_finds_the_surface_along_parallel_lines() -> None:
    """A planet drawn orthographically meets a pixel exactly where the drawn disc covers it."""
    planet = Spheroid(equatorial_radius=40.0, polar_radius=40.0)
    dv, du = np.meshgrid(np.arange(-50.0, 51.0), np.arange(-50.0, 51.0), indexing='ij')
    _, _, _, hit = spheroid_sky_points(dv, du, projection=RingProjection(25.0, 30.0), planet=planet)
    np.testing.assert_array_equal(hit, dv * dv + du * du <= 40.0 * 40.0)


def test_a_perspective_planet_view_meets_the_surface_where_the_drawn_body_is() -> None:
    """The planet's surface under a pixel is on the silhouette the body renderer draws.

    The camera is 90 px from the planet and its center is well off the optical axis.  The
    lines of sight over the planet then differ plainly from parallel ones.  The body
    renderer draws the same sphere through the same camera.
    """
    planet = Spheroid(equatorial_radius=40.0, polar_radius=40.0)
    view = RingProjection(25.0, 30.0, distance=90.0, axis_dv=40.0, axis_du=-10.0)
    dv, du = np.meshgrid(np.arange(-50.0, 51.0), np.arange(-50.0, 51.0), indexing='ij')
    _, _, _, hit = spheroid_sky_points(dv, du, projection=view, planet=planet)
    drawn = project_ellipsoid(
        (101, 101),
        (50.5, 50.5),
        40.0,
        semi_b_px=40.0,
        semi_c_px=40.0,
        view=BodyView(90.0, 40.0, -10.0),
    )
    np.testing.assert_array_equal(hit, drawn.ellipse_dist_sq < 1.0)


def test_the_caster_looks_at_the_planet_through_the_planets_own_view() -> None:
    """The caster's planet view is perspective when the planet is drawn in perspective."""
    caster, _, _ = _perspective_band()
    assert caster.planet_projection.perspective


def test_the_caster_meets_an_oblate_planet_off_axis_where_the_body_renderer_draws_it() -> None:
    """An oblate planet far off the optical axis has the silhouette the body renderer draws.

    The body renderer lifts the planet's pole onto the plane across its line of sight, and
    a ring view lifts the line of nodes.  With the planet 224 px off the axis of a 1000 px
    camera, a pole tilted 20 degrees toward the observer and a 45 degree node, the two
    differ off the axis.  The planet's view must follow the body's orientation.
    """
    size = 801
    view = BodyView(1000.0, 100.0, 200.0)
    planet = RingPlanet(
        name='P',
        shape=Spheroid(equatorial_radius=300.0, polar_radius=200.0),
        surface=SurfaceReflectance.uniform(0.5),
        view=view,
        rotation_z_deg=135.0,
        sub_observer_lat_deg=20.0,
    )
    drawn = project_ellipsoid(
        (size, size),
        (size / 2, size / 2),
        200.0,
        semi_b_px=300.0,
        semi_c_px=300.0,
        rotation_z=math.radians(135.0),
        sub_observer_lat=math.radians(20.0),
        view=view,
    )
    dv, du = np.meshgrid(
        np.arange(size) + 0.5 - size / 2, np.arange(size) + 0.5 - size / 2, indexing='ij'
    )
    projection = planet_view_projection(planet, rings=RingProjection(20.0, 45.0))
    _, _, _, hit = spheroid_sky_points(dv, du, projection=projection, planet=planet.shape)
    assert int(np.count_nonzero(hit != (drawn.ellipse_dist_sq < 1.0))) == 0


def test_the_caster_looks_at_an_orthographic_planet_along_parallel_lines() -> None:
    """A planet drawn orthographically is seen along parallel lines, whatever the rings' view."""
    caster, _ = _band_caster(opening_deg_obs=30.0, illumination=0.0, phase=40.0)
    assert not caster.planet_projection.perspective


def test_sun_behind_the_observer_stands_at_the_opening_angle_off_the_optical_axis() -> None:
    """A ring center off the optical axis leaves the Sun's phase angle measured at the center.

    With the Sun at phase angle 0 it stands at the observer's opening angle, as it does in
    the orthographic view, whatever the ring center's offset from the optical axis.
    """
    view = RingProjection(30.0, 20.0, distance=100.0, axis_dv=15.0, axis_du=-40.0)
    sun = ring_sun(
        sun_direction(illumination_angle_deg=77.0, phase_angle_deg=0.0), ring_frame(view)
    )
    assert sun.elevation_deg == pytest.approx(30.0, abs=1e-12)


def _band_planet() -> tuple[RingPlanet, dict[str, float]]:
    """A ringlet from 30 to 34 px of optical depth 0.5 around a 20 px sphere."""
    return RingPlanet(
        name='P', shape=Spheroid(equatorial_radius=20.0, polar_radius=20.0), surface=_DARK
    ), {
        'inner': 30.0,
        'outer': 34.0,
        'tau': 0.5,
    }


def _band_caster(
    *, opening_deg_obs: float, illumination: float, phase: float, **keys: Any
) -> tuple[RingShadowCaster, dict[str, float]]:
    """Render the band around its planet and return the shadow caster and the band.

    Further ``ring_system`` keys, such as ``moonlets``, go into the block.
    """
    planet, band = _band_planet()
    feature = {
        'kind': 'ringlet',
        'tau': band['tau'],
        'width_px': band['outer'] - band['inner'],
        'orbit': {'a_px': band['inner']},
    }
    maps = render_ring_mapping(
        (128, 128),
        ring_system_block(64.0, 64.0, [feature], opening_deg_obs=opening_deg_obs, **keys),
        center_v=64.0,
        center_u=64.0,
        node_deg=0.0,
        illumination_angle_deg=illumination,
        phase_angle_deg=phase,
        planet=planet,
    )
    assert maps.shadow_caster is not None
    return maps.shadow_caster, band


def _perspective_band(
    *, planet_in_perspective: bool = True, **keys: Any
) -> tuple[RingShadowCaster, RingProjection, dict[str, float]]:
    """Render a wide band around the planet in a perspective view and return its caster.

    The camera is 90 px from the ring center, which sits 12 px right of and 6 px below the
    optical axis, so that the lines of sight over the planet differ plainly from parallel
    ones.
    """
    planet, _ = _band_planet()
    planet = replace(
        planet,
        view=BodyView(90.0, 6.0, -12.0) if planet_in_perspective else None,
        rotation_z_deg=160.0,
        sub_observer_lat_deg=35.0,
    )
    band = {'inner': 28.0, 'outer': 46.0, 'tau': 0.5}
    view = RingProjection(35.0, 20.0, distance=90.0, axis_dv=6.0, axis_du=-12.0)
    feature = {
        'kind': 'ringlet',
        'tau': band['tau'],
        'width_px': band['outer'] - band['inner'],
        'orbit': {'a_px': band['inner']},
    }
    maps = render_ring_mapping(
        (128, 128),
        ring_system_block(64.0, 64.0, [feature], opening_deg_obs=35.0, **keys),
        center_v=64.0,
        center_u=64.0,
        projection=view,
        opening_deg_sun=-20.0,
        planet=planet,
    )
    assert maps.shadow_caster is not None
    return maps.shadow_caster, view, band


def test_rings_shadow_on_the_planet_follows_the_drawn_surface() -> None:
    """Each planet pixel's sunlight is that of the ring-plane point its Sun ray crosses.

    The surface point is the one drawn under the pixel, and the Sun's ray
    from it crosses the ring plane at a radius that is inside the band or outside it;
    the pixels clear of the band's edges are dimmed to ``exp(-tau / mu0)`` or not at all.
    """
    caster, view, band = _perspective_band()
    dv, du = np.meshgrid(np.arange(-30.0, 30.0), np.arange(-30.0, 30.0), indexing='ij')
    transmission = caster.transmission(dv, du)
    x, y, z, hit = spheroid_sky_points(dv, du, projection=view, planet=caster.planet)
    sun = caster.sun
    t = -z / sun.z
    crossing = np.hypot(x + t * sun.x, y + t * sun.y)
    # Near the limb a pixel's footprint is long and reaches the band's edges; keep the
    # pixels that face the camera.
    _, ahead = ring_sight_rays(dv, du, projection=RingProjection(35.0, 20.0))
    facing = -(x * ahead[0] + y * ahead[1] + z * ahead[2]) / (
        20.0 * np.sqrt(sum(c * c for c in ahead))
    )
    crosses = hit & (z * sun.z < 0.0)
    shaded = crosses & (facing > 0.6)
    inside = shaded & (crossing > band['inner'] + 3.0) & (crossing < band['outer'] - 3.0)
    clear = ~crosses | (
        (facing > 0.6) & ((crossing < band['inner'] - 3.0) | (crossing > band['outer'] + 3.0))
    )
    assert inside.sum() > 20
    assert (clear & hit).sum() > 20
    np.testing.assert_allclose(transmission[inside], math.exp(-band['tau'] / sun.mu0), rtol=1e-9)
    np.testing.assert_array_equal(transmission[clear], 1.0)


def test_a_fine_pixel_takes_the_shadow_edge_over_its_own_width() -> None:
    """Pixels a quarter of a render pixel wide blend the band's edge over a quarter of the width.

    The quarter-pixel centers lie on the render grid's half-integer offsets divided by four.
    A pixel is blended when its footprint reaches an edge of the band, so the quarter-width
    footprint blends about a quarter as many pixels as the full one.  Measured here as 573
    against 2,317 pixels of the 57,600 on the grid.
    """
    caster, _view, _band = _perspective_band()
    fine = (np.arange(-30.0 * 4, 30.0 * 4) + 0.5) / 4.0
    dv, du = np.meshgrid(fine, fine, indexing='ij')
    full = caster.transmission(dv, du)
    quarter = caster.transmission(dv, du, width=0.25)
    dark = math.exp(-0.5 / caster.sun.mu0)

    def blended(shadow: np.ndarray) -> int:
        return int(np.sum((shadow > dark + 1e-9) & (shadow < 1.0 - 1e-9)))

    assert blended(quarter) * 3 < blended(full)


def _crossing_radius_in_camera_space(
    caster: RingShadowCaster, dv: np.ndarray, du: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The radius where each planet pixel's Sun ray crosses the ring plane, in camera space.

    The surface point, the Sun, and the ring plane's pole are each turned into camera space
    through the axes of the frame they are stated in.  The crossing is
    then found there, with no change of frame between the planet's and the rings'.

    Parameters:
        caster: The shadow caster.
        dv: Pixel offsets from the planet's center along ``v``.
        du: The same pixels' offsets along ``u``.

    Returns:
        The crossing radius and whether the pixel's ray crosses the plane toward the Sun.
    """
    x, y, z, _hit = spheroid_sky_points(
        dv, du, projection=caster.planet_projection, planet=caster.planet
    )
    planet_axes = np.array(ring_camera_axes(caster.planet_projection))
    ring_axes = np.array(ring_camera_axes(caster.projection))
    point = np.stack([x, y, z], axis=-1) @ planet_axes
    sun = np.array([caster.sun.x, caster.sun.y, caster.sun.z]) @ ring_axes
    pole = ring_axes[2]
    height = point @ pole
    toward = sun @ pole
    crosses = height * toward < 0.0
    cross = point + (-height / toward)[..., np.newaxis] * sun
    in_plane = cross - (cross @ pole)[..., np.newaxis] * pole
    return np.linalg.norm(in_plane, axis=-1), crosses


def _far_off_axis_caster() -> tuple[RingShadowCaster, dict[str, float]]:
    """The caster of a planet 30 px below and 45 px left of the optical axis at focal length 90.

    The planet's node angle there is 56.7 degrees.  The rings' is 20.
    """
    caster, _view, band = _perspective_band()
    planet, _ = _band_planet()
    planet = replace(
        planet,
        view=BodyView(90.0, 30.0, -45.0),
        rotation_z_deg=120.0,
        sub_observer_lat_deg=35.0,
    )
    rings = RingProjection(35.0, 20.0, distance=90.0, axis_dv=30.0, axis_du=-45.0)
    return (
        replace(
            caster, projection=rings, planet_projection=planet_view_projection(planet, rings=rings)
        ),
        band,
    )


def test_rings_shadow_lands_on_the_drawn_planet_in_perspective() -> None:
    """The shadow on an off-axis planet is the one cast on the surface the renderer draws.

    The planet's surface points are in its own view's frame, whose node angle differs from
    the rings' off the optical axis.  The radius where each pixel's Sun ray crosses the
    ring plane, found in camera space with no change of frame, decides whether the pixel is
    dimmed.  Pixels clear of the band's edges are dimmed to ``exp(-tau / mu0)`` or not at all.
    """
    caster, band = _far_off_axis_caster()
    dv, du = np.meshgrid(np.arange(-30.0, 30.0), np.arange(-30.0, 30.0), indexing='ij')
    shadow = caster.transmission(dv, du)
    # A pixel counts when its center and the middles of its four sides cross on one side of
    # the band's edges and its footprint is short, so that the pixel does not blend them.
    radii, crossings = zip(
        *(
            _crossing_radius_in_camera_space(caster, dv + step_v, du + step_u)
            for step_v, step_u in ((0, 0), (0.5, 0), (-0.5, 0), (0, 0.5), (0, -0.5))
        ),
        strict=True,
    )
    low, high = np.min(radii, axis=0), np.max(radii, axis=0)
    crosses = np.all(crossings, axis=0) & (high - low < 2.0)
    hit = spheroid_sky_points(dv, du, projection=caster.planet_projection, planet=caster.planet)[3]
    inside = hit & crosses & (low > band['inner'] + 1.0) & (high < band['outer'] - 1.0)
    outside = hit & crosses & ((high < band['inner'] - 1.0) | (low > band['outer'] + 1.0))
    assert inside.sum() > 20
    assert outside.sum() > 20
    # Without the change of frame, some of these pixels would cross the plane at the other
    # side of an edge.
    x, y, z, _ = spheroid_sky_points(
        dv, du, projection=caster.planet_projection, planet=caster.planet
    )
    unturned, _, _ = ring_plane_crossing(x, y, z, sun=caster.sun)
    moved = hit & crosses & (radii[0] > band['inner'] + 0.5) & (radii[0] < band['outer'] - 0.5)
    moved &= (unturned < band['inner']) | (unturned > band['outer'])
    assert moved.sum() > 10
    assert float(np.mean(shadow[moved] < 0.9)) > 0.9
    np.testing.assert_allclose(shadow[inside], math.exp(-band['tau'] / caster.sun.mu0), rtol=1e-6)
    np.testing.assert_array_equal(shadow[outside], 1.0)


def test_the_planet_frame_is_turned_into_the_rings_frame_off_axis() -> None:
    """Off the optical axis the planet's node angle differs, and a point keeps its position."""
    caster, _view, _band = _perspective_band()
    point = (np.array([10.0]), np.array([-4.0]), np.array([7.0]))
    turned = np.stack(caster.to_ring_frame(*point), axis=-1)[0]
    camera = np.array([10.0, -4.0, 7.0]) @ np.array(ring_camera_axes(caster.planet_projection))
    assert caster.planet_projection.node_deg != caster.projection.node_deg
    assert np.array(ring_camera_axes(caster.projection)) @ camera == pytest.approx(turned)


def test_the_planet_frame_is_the_rings_frame_when_the_planet_has_the_rings_view() -> None:
    """A planet drawn in the rings' own view needs no change of frame."""
    caster, _view, _band = _perspective_band()
    same = replace(caster, planet_projection=caster.projection)
    x = np.array([1.0])
    assert same.to_ring_frame(x, x, x)[0] is x


def test_the_frame_of_an_orthographic_planet_is_turned_into_that_of_off_axis_rings() -> None:
    """Off the optical axis, perspective rings lift the node, so an orthographic planet turns."""
    caster, _view, _band = _perspective_band(planet_in_perspective=False)
    x = np.array([1.0])
    turned = np.stack(caster.to_ring_frame(x, 0.0 * x, 0.0 * x), axis=-1)[0]
    assert turned[0] < 1.0
    assert float(np.linalg.norm(turned)) == pytest.approx(1.0)


def test_planet_shadow_on_the_rings_in_perspective_leaves_every_pixel_finite() -> None:
    """A perspective view whose frame reaches the plane's horizon still renders the shadow.

    Pixels above the horizon map to an infinite radius, which the shadow's gradient must
    not turn into a missing value.
    """
    planet, band = _band_planet()
    feature = {
        'kind': 'ringlet',
        'tau': band['tau'],
        'width_px': band['outer'] - band['inner'],
        'orbit': {'a_px': band['inner']},
    }
    maps = render_ring_mapping(
        (96, 96),
        ring_system_block(48.0, 48.0, [feature], opening_deg_obs=30.0),
        center_v=48.0,
        center_u=48.0,
        projection=RingProjection(30.0, 0.0, distance=60.0),
        illumination_angle_deg=0.0,
        phase_angle_deg=40.0,
        planet=planet,
    )
    assert np.isfinite(maps.intensity).all()
    assert np.isfinite(maps.transmission).all()


def test_band_shadow_darkens_by_the_slant_transmission() -> None:
    """Sunlight crossing a ringlet of optical depth tau keeps exp(-tau / mu0) of itself."""
    caster, band = _band_caster(opening_deg_obs=30.0, illumination=180.0, phase=60.0)
    middle = 0.5 * (band['inner'] + band['outer'])
    transmission = footprint_sun_transmission(
        caster.field, np.array([middle]), np.array([1.0]), length=np.array([0.01]), mu0=0.4
    )
    assert float(transmission[0]) == pytest.approx(math.exp(-band['tau'] / 0.4), rel=1e-12)


def test_band_shadow_takes_the_propeller_optical_depth() -> None:
    """A propeller lobe that thins the ringlet thins its shadow on the planet too.

    The leading lobe sits 0.5 px outward of the moonlet at radius 32 and 5 deg ahead of
    it.  At the lobe's center the contrast of -0.8 leaves 0.2 of the ringlet's optical
    depth of 0.5; the other lobe adds a disturbance of 5e-5 there.
    """
    moonlet = {
        'a_px': 32.0,
        'lam_deg': 40.0,
        'amplitude': 0.0,
        'propeller': {'length_deg': 10.0, 'width_px': 0.5, 'contrast': -0.8},
    }
    caster, _ = _band_caster(
        opening_deg_obs=30.0, illumination=180.0, phase=60.0, moonlets=[moonlet]
    )
    tau = caster.field.tau(np.array([32.5]), np.array([math.radians(45.0)]))
    assert float(tau[0]) == pytest.approx(0.1, abs=1e-4)


def _meridian_transmission() -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """The sunlight reaching the visible face along the meridian toward the Sun.

    The ring pole faces the observer and the Sun stands 30 deg below the plane, so along
    the meridian toward the Sun a surface point at latitude phi sends its ray to radius
    R (cos phi + sin phi cot 30 deg) in the plane.

    Returns:
        The transmission at each sampled point, the radius predicted for its ray, and
        the band.
    """
    caster, band = _band_caster(opening_deg_obs=90.0, illumination=180.0, phase=120.0)
    latitude = np.radians(np.linspace(1.0, 55.0, 541))
    across = 20.0 * np.cos(latitude)
    dp = across * math.cos(caster.sun.longitude)
    dq = across * math.sin(caster.sun.longitude)
    transmission = caster.transmission(-dq[:, np.newaxis], dp[:, np.newaxis])[:, 0]
    predicted = 20.0 * (np.cos(latitude) + np.sin(latitude) / math.tan(math.radians(30.0)))
    return transmission, predicted, band


def test_band_shadow_covers_the_latitudes_whose_rays_cross_the_band() -> None:
    """Every surface point whose Sun ray crosses the ringlet is dimmed."""
    transmission, predicted, band = _meridian_transmission()
    inside = (predicted > band['inner'] + 0.5) & (predicted < band['outer'] - 0.5)
    assert bool(np.all(transmission[inside] < 0.999))


def test_band_shadow_spares_the_latitudes_whose_rays_miss_the_band() -> None:
    """Every surface point whose Sun ray passes outside the ringlet keeps all its sunlight.

    Inside the ringlet the points lie near the limb, where one pixel spans several
    pixels of ring radius, so their footprints reach the ringlet; outside it they do not.
    """
    transmission, predicted, band = _meridian_transmission()
    outside = predicted > band['outer'] + 1.0
    assert bool(np.all(transmission[outside] == 1.0))


def test_footprints_split_in_batches_give_the_same_transmission(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Splitting the shaded footprints seven at a time changes no pixel's sunlight."""
    whole, _, _ = _meridian_transmission()
    monkeypatch.setattr(shadows_module, '_FOOTPRINT_BATCH', 7)
    batched, _, _ = _meridian_transmission()
    np.testing.assert_array_equal(batched, whole)


def test_sun_in_the_ring_plane_has_exactly_zero_elevation() -> None:
    """A Sun along the node comes out of the trigonometry in the plane, not a few ulp off."""
    frame = ring_frame(RingProjection(30.0, 0.0))
    sun = ring_sun(sun_direction(illumination_angle_deg=90.0, phase_angle_deg=90.0), frame)
    assert sun.z == 0.0
    assert sun.mu0 == 0.0


def test_sun_barely_above_the_ring_plane_keeps_its_elevation() -> None:
    """A real elevation far above roundoff is not snapped to the plane."""
    frame = ring_frame(RingProjection(1e-11, 0.0))
    sun = ring_sun(sun_direction(illumination_angle_deg=0.0, phase_angle_deg=0.0), frame)
    assert sun.z == pytest.approx(math.sin(math.radians(1e-11)), rel=1e-6, abs=0.0)


@pytest.mark.parametrize('opening', [30.0, 90.0])
def test_sun_in_the_plane_is_exact_for_face_on_and_tilted_rings(opening: float) -> None:
    """Coplanar Suns snap to zero at both a tilted and a face-on opening."""
    frame = ring_frame(RingProjection(opening, 0.0))
    sun = ring_sun(sun_direction(illumination_angle_deg=90.0, phase_angle_deg=90.0), frame)
    assert sun.z == 0.0


class _StepField:
    """A ring whose optical depth is 1 where the plane coordinate y is at least ``edge``."""

    def __init__(self, edge: float, *, dark_below: float = -np.inf) -> None:
        self.edge = edge
        self.dark_below = dark_below

    def tau(self, r: NDArrayFloatType, lam: NDArrayFloatType) -> NDArrayFloatType:
        """Return the optical depth at ring-plane points."""
        return np.where(r * np.sin(lam) >= self.edge, 1.0, 0.0)

    def mean_ap(
        self, r: NDArrayFloatType, lam: NDArrayFloatType, *, phase_angle: float
    ) -> NDArrayFloatType:
        """Return the mean ``A/4 * P``, 0 where the plane coordinate y is below ``dark_below``."""
        return np.where(r * np.sin(lam) >= self.dark_below, 1.0, 0.0)


def test_ring_lit_share_keeps_all_the_ring_light_when_the_ring_lies_in_the_lit_half() -> None:
    """A pixel whose ring material all lies outside the shadow is not dimmed again.

    The Sun is in the ring plane along the node, so the shadow behind the planet ends at
    y = 6.  The ring begins at that same line.  The pixel that the line crosses is half in
    shadow, but its ring material is all lit.  The product of the two coverages (one half
    again) would dim it wrongly.
    """
    view = RingProjection(90.0, 0.0)
    sun = RingSun(x=1.0, y=0.0, z=0.0)
    planet = Spheroid(equatorial_radius=6.0, polar_radius=6.0)
    dv, du = np.mgrid[-12:13, -12:13].astype(np.float64)
    r, lam, _x, _y = ring_plane_from_sky(dv, du, projection=view)
    lit = planet_shadow_lit_fraction(r, lam, sun=sun, planet=planet)
    share = ring_lit_share(
        lit,
        np.ones(lit.shape, dtype=np.bool_),
        field=_StepField(6.0),  # type: ignore[arg-type]
        center_v=12.5,
        center_u=12.5,
        projection=view,
        sun=sun,
        planet=planet,
        mu=1.0,
        mu0=0.5,
        face_lit=True,
        phase_angle=0.0,
    )
    behind_planet = r * np.cos(lam) < -2.0
    crossing = np.argmin(np.abs(r * np.sin(lam) - 6.0) + 10.0 * ~behind_planet)
    assert 0.0 < lit.flat[crossing] < 0.9
    assert share.flat[crossing] == pytest.approx(1.0, abs=1e-12)


def test_ring_lit_share_weighs_a_pixel_by_the_light_each_feature_emits() -> None:
    """A black feature in the shadow does not dim a bright feature outside it.

    The optical depth is 1 everywhere.  Below the line y = 6 the feature is black.  Above it
    the feature is bright, and the shadow of the planet ends at the same line.  The pixel
    that the line crosses holds bright material only in the lit part.  It keeps all its light.
    """
    view = RingProjection(90.0, 0.0)
    sun = RingSun(x=1.0, y=0.0, z=0.0)
    planet = Spheroid(equatorial_radius=6.0, polar_radius=6.0)
    dv, du = np.mgrid[-12:13, -12:13].astype(np.float64)
    r, lam, _x, _y = ring_plane_from_sky(dv, du, projection=view)
    lit = planet_shadow_lit_fraction(r, lam, sun=sun, planet=planet)
    share = ring_lit_share(
        lit,
        np.ones(lit.shape, dtype=np.bool_),
        field=_StepField(-100.0, dark_below=6.0),  # type: ignore[arg-type]
        center_v=12.5,
        center_u=12.5,
        projection=view,
        sun=sun,
        planet=planet,
        mu=1.0,
        mu0=0.5,
        face_lit=True,
        phase_angle=0.0,
    )
    behind_planet = r * np.cos(lam) < -2.0
    crossing = np.argmin(np.abs(r * np.sin(lam) - 6.0) + 10.0 * ~behind_planet)
    assert 0.0 < lit.flat[crossing] < 0.9
    assert share.flat[crossing] == pytest.approx(1.0, abs=1e-12)


def test_ring_lit_share_leaves_a_uniform_pixel_at_its_lit_fraction() -> None:
    """A pixel that ring material covers evenly keeps the shadow's own lit fraction."""
    view = RingProjection(90.0, 0.0)
    sun = RingSun(x=1.0, y=0.0, z=0.0)
    planet = Spheroid(equatorial_radius=6.0, polar_radius=6.0)
    dv, du = np.mgrid[-12:13, -12:13].astype(np.float64)
    r, lam, _x, _y = ring_plane_from_sky(dv, du, projection=view)
    lit = planet_shadow_lit_fraction(r, lam, sun=sun, planet=planet)
    share = ring_lit_share(
        lit,
        np.ones(lit.shape, dtype=np.bool_),
        field=_StepField(-100.0),  # type: ignore[arg-type]
        center_v=12.5,
        center_u=12.5,
        projection=view,
        sun=sun,
        planet=planet,
        mu=1.0,
        mu0=0.5,
        face_lit=True,
        phase_angle=0.0,
    )
    assert share.tolist() == lit.tolist()


def _grazing_maps(opening_deg_sun: float = 0.0) -> render_module.RingSystemMaps:
    """A ringlet of optical depth 2 and thickness 0.1 at B = 45, the Sun in the plane by default."""
    return render_ring_mapping(
        (64, 64),
        _system([_ringlet(20.0, 8.0, 2.0)], b_obs=45.0, thickness_km=0.1),
        opening_deg_sun=opening_deg_sun,
        center_v=32.0,
        center_u=32.0,
        node_deg=0.0,
        grid=RenderGrid((64, 64)),
    )


def test_sun_in_the_ring_plane_draws_a_nearly_invisible_plane() -> None:
    """With the Sun in the ring plane, the rings emit under 1/100 of what they do at 20 degrees."""
    in_plane = float(np.max(_grazing_maps().intensity))
    lit = float(np.max(_grazing_maps(20.0).intensity))
    assert in_plane < 1.0e-2 * lit


def test_sun_in_the_ring_plane_still_draws_the_rings() -> None:
    """With the Sun in the ring plane, the rings are lit by their rim, not erased."""
    assert float(np.max(_grazing_maps().intensity)) > 0.0


def test_sun_in_the_ring_plane_leaves_the_rings_dimming_the_background() -> None:
    """With the Sun in the ring plane, a star behind the ringlet keeps exp(-2 / sin 45)."""
    transmission = _grazing_maps().transmission
    expected = math.exp(-2.0 / math.sin(math.radians(45.0)))
    assert float(np.min(transmission)) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize('distance', [None, 60.0], ids=['orthographic', 'perspective'])
@pytest.mark.parametrize('kind', ['ringlet', 'ramp'])
def test_sun_in_the_ring_plane_around_a_planet_renders_finite_dark_rings(
    kind: str, distance: float | None
) -> None:
    """A planet's rings lit edge-on emit very little light, stay finite, and dim the background.

    The Sun at illumination 180 and phase 30 lies in the plane of rings seen from 30
    degrees, and the perspective view's horizon pixels have an infinite radius.
    """
    feature = _ringlet(20.0, 8.0, 2.0) if kind == 'ringlet' else _GRAZING_RAMP
    projection = RingProjection(30.0, 0.0, distance=distance)
    maps = render_ring_mapping(
        (96, 96),
        _system([feature]),
        center_v=48.0,
        center_u=48.0,
        projection=projection,
        illumination_angle_deg=180.0,
        phase_angle_deg=30.0,
        planet=_SHADOW_PLANET,
    )
    assert bool(np.all(np.isfinite(maps.intensity)))
    assert bool(np.all(np.isfinite(maps.transmission)))
    assert float(np.max(maps.intensity)) < 1.0e-2
    assert float(np.min(maps.transmission)) < 0.1


def _edge_on_planet_maps() -> render_module.RingSystemMaps:
    """A ringlet from 30 to 34 px seen edge-on around a 20 px sphere, the Sun 30 deg
    above the ring plane."""
    return render_ring_mapping(
        (96, 96),
        _system([_ringlet(30.0, 4.0, 1.0)], b_obs=0.0),
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        illumination_angle_deg=0.0,
        phase_angle_deg=30.0,
        planet=RingPlanet(
            name='P', shape=Spheroid(equatorial_radius=20.0, polar_radius=20.0), surface=_DARK
        ),
    )


def test_edge_on_rings_still_shadow_their_planet() -> None:
    """Rings seen exactly edge-on take sunlight from part of the planet's face.

    The Sun stands above the ring plane, toward the top of the frame, so a point on the
    southern face sends its ray up through the ringlet.
    """
    caster = _edge_on_planet_maps().shadow_caster
    assert caster is not None
    dv, du = np.mgrid[-20:21, -20:21].astype(np.float64)
    assert float(np.min(caster.transmission(dv, du))) < 0.5


def _shadow_maps(planet: RingPlanet | None) -> render_module.RingSystemMaps:
    """A ringlet from radius 20 to 36 at B = 30, lit from +u at phase 60 degrees.

    The Sun stands 14.5 degrees above the ring plane, at ring longitude -26.6 degrees,
    so the anti-Sun direction is ring longitude 153.4 degrees.
    """
    return render_ring_mapping(
        (96, 96),
        _system([_ringlet(20.0, 16.0, 1.0)], b_obs=30.0),
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        illumination_angle_deg=90.0,
        phase_angle_deg=60.0,
        planet=planet,
    )


def test_the_planet_shadow_darkens_the_rings_on_the_anti_sun_side() -> None:
    """A ring pixel on the anti-Sun line, well inside the shadow, does not receive sunlight.

    At radius 28 and ring longitude 153.4 degrees the pixel lies at (dv, du) = (-6.3, -25.0)
    from the center, 12 px from the shadow's edges on either side.
    """
    lit = _shadow_maps(None)
    shadowed = _shadow_maps(_SHADOW_PLANET)
    assert float(lit.intensity[41, 22]) > 0.0
    assert float(shadowed.intensity[41, 22]) == 0.0


def test_the_planet_shadow_leaves_the_sunward_side_lit() -> None:
    """A ring pixel on the Sun line, on the side of the planet facing the Sun, keeps its
    brightness."""
    lit = _shadow_maps(None)
    shadowed = _shadow_maps(_SHADOW_PLANET)
    assert float(shadowed.intensity[54, 73]) == float(lit.intensity[54, 73])


def test_the_planet_shadow_leaves_the_transmission_alone() -> None:
    """The shadow takes sunlight and leaves the optical depth as it is, so the rings hide
    the scene behind them as much inside the shadow as outside it."""
    lit = _shadow_maps(None)
    shadowed = _shadow_maps(_SHADOW_PLANET)
    np.testing.assert_array_equal(shadowed.transmission, lit.transmission)


def _moonlet_maps(planet: RingPlanet | None) -> render_module.RingSystemMaps:
    """A moonlet and no ring features, on the anti-Sun line of :func:`_shadow_maps`."""
    moonlet = {'a_px': 28.0, 'lam_deg': 153.4, 'amplitude': 1.0}
    return render_ring_mapping(
        (96, 96),
        _system([], b_obs=30.0, moonlets=[moonlet]),
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        illumination_angle_deg=90.0,
        phase_angle_deg=60.0,
        planet=planet,
    )


def test_a_moonlet_only_system_casts_no_shadow_on_its_planet() -> None:
    """A planet that has moonlets and no ring features does not get a shadow from its rings."""
    assert _moonlet_maps(_SHADOW_PLANET).shadow_caster is None


def test_the_planet_shadow_darkens_a_moonlet_in_it() -> None:
    """A moonlet in the planet's shadow, in a system without features, does not receive sunlight."""
    assert float(np.max(_moonlet_maps(None).intensity)) > 0.0
    assert float(np.max(_moonlet_maps(_SHADOW_PLANET).intensity)) == 0.0


def _system(
    features: list[dict[str, Any]],
    *,
    b_obs: float = 30.0,
    node: float = 0.0,
    **extra: Any,
) -> dict[str, Any]:
    """A ring_system mapping centered for a 96x96 frame."""
    return ring_system_block(48.0, 48.0, features, opening_deg_obs=b_obs, node_deg=node, **extra)


def _ringlet(a: float, width: float, tau: float, **extra: Any) -> dict[str, Any]:
    feature: dict[str, Any] = {
        'kind': 'ringlet',
        'tau': tau,
        'width_px': width,
        'orbit': {'a_px': a, 'ae_px': 0.0, 'long_peri_deg': 0.0, 'rate_peri_deg_per_day': 0.0},
    }
    feature.update(extra)
    return feature


def _sliver_flux(node_deg: float, planet: RingPlanet | None) -> float:
    """Return the summed light of two ringlets seen at 0.4 degrees, the line at ``node_deg``.

    The view is a perspective one, and the ring center lies off the pixel grid's corners.
    """
    maps = render_ring_mapping(
        (96, 96),
        _system([_ringlet(30.0, 8.0, 1.0), _ringlet(38.0, 6.0, 0.5)], b_obs=0.4),
        center_v=48.37,
        center_u=48.23,
        projection=RingProjection(0.4, node_deg, distance=4000.0),
        illumination_angle_deg=0.0,
        phase_angle_deg=30.0,
        planet=planet,
    )
    return float(np.sum(maps.intensity))


@pytest.mark.parametrize(
    'planet',
    [
        None,
        RingPlanet(
            name='P', shape=Spheroid(equatorial_radius=20.0, polar_radius=20.0), surface=_DARK
        ),
    ],
    ids=['unshadowed', 'shadowed'],
)
def test_a_sliver_ring_keeps_its_light_under_a_sub_pixel_tilt(planet: RingPlanet | None) -> None:
    """The light of rings seen at 0.4 degrees moves by under 1% as the line tilts by a fraction
    of a pixel across the frame."""
    fluxes = [_sliver_flux(node, planet) for node in (0.0, 0.2, 0.4, 0.6, 0.8)]
    assert max(fluxes) / min(fluxes) - 1.0 < 0.01


def test_a_ring_that_is_not_a_sliver_keeps_the_radial_footprint() -> None:
    """A ring seen at 30 degrees is not a sliver, so the radial footprint integrates it."""
    assert sliver_half_width(30.0, RingProjection(30.0, 0.0)) == 0.0


def test_a_sliver_ring_has_a_band_one_and_a_half_times_its_minor_axis() -> None:
    """A ring whose half minor axis is a quarter pixel has a band of 0.375 px either side."""
    projection = RingProjection(math.degrees(math.asin(0.25 / 100.0)), 0.0)
    assert sliver_half_width(100.0, projection) == pytest.approx(0.375)


def test_a_perspective_sliver_band_holds_the_near_arm() -> None:
    """Seen from a distance of 16800 px at 0.003 degrees, a ring of radius 8400 px reaches
    0.88 px past the line of nodes on its near side, where the orthographic minor axis is 0.44."""
    projection = RingProjection(0.003, 0.0, distance=_WAC_DISTANCE_PX)
    band = sliver_half_width(8400.0, projection)
    assert band == pytest.approx(1.5 * 0.88, rel=0.05)


def test_a_close_perspective_sliver_has_candidates_out_to_its_projected_horizon() -> None:
    """A ring of radius 30 px seen from 33 px at 0.1 degrees projects to 72 px along the line
    of nodes, where a bound of 1.5 times the radius stopped at 47.5 px."""
    projection = RingProjection(0.1, 0.0, distance=33.0)
    mask = sliver_candidates(
        (96, 256),
        half_width=sliver_half_width(30.0, projection),
        outer_radius=30.0,
        center_v=48.0,
        center_u=128.0,
        projection=projection,
    )
    assert bool(mask[48, 128 + 70])


def _sliver_maps(
    *,
    b_obs: float,
    features: list[dict[str, Any]],
    center: tuple[float, float] = (48.5, 48.0),
    node_deg: float = 0.0,
    distance: float | None = None,
    planet: RingPlanet | None = None,
    illumination_angle_deg: float = 0.0,
    phase_angle_deg: float = 30.0,
) -> render_module.RingSystemMaps:
    """Render ringlets seen at ``b_obs`` degrees in a 96 px frame."""
    return render_ring_mapping(
        (96, 96),
        _system(features, b_obs=b_obs),
        center_v=center[0],
        center_u=center[1],
        projection=RingProjection(b_obs, node_deg, distance=distance),
        illumination_angle_deg=illumination_angle_deg,
        phase_angle_deg=phase_angle_deg,
        planet=planet,
    )


def test_a_sliver_ring_in_perspective_is_integrated_along_its_whole_length() -> None:
    """A ringlet from 30 to 38 px at 0.4 degrees covers every pixel of the band.

    The summed opacity of the full ring line is 12.06; the footprint's own pixels held 5.00.
    """
    maps = _sliver_maps(b_obs=0.4, features=[_ringlet(34.0, 8.0, 1.0)], distance=4000.0)
    assert float(np.sum(1.0 - maps.transmission)) > 11.5


def test_a_sliver_ring_in_perspective_keeps_the_coverage_of_its_near_arm() -> None:
    """An opaque ring from 6300 to 8400 px, seen at 0.003 degrees from 16800 px, covers 0.405
    of the two pixels of column 48 that its near arm crosses by direct inverse projection.

    The orthographic minor axis put the near arm outside the sampled band, and the pixels
    held 0.326.
    """
    maps = _sliver_maps(
        b_obs=0.003,
        features=[_ringlet(6300.0, 2100.0, 50.0)],
        center=(47.31583, 48.0),
        distance=_WAC_DISTANCE_PX,
    )
    assert float(np.sum(1.0 - maps.transmission[47:49, 48])) == pytest.approx(0.405, abs=0.015)


def test_a_perspective_sliver_ring_keeps_its_coverage_near_the_ansae() -> None:
    """An opaque ring from 37 to 38 px, seen at 0.3 degrees from 76 px, covers 0.1153 of the
    pixel at row 48, column 90 by direct inverse projection.

    The arms split at longitudes 0 and pi interleaved two branches of the near arm, and the
    pixel held 0.0738.
    """
    maps = _sliver_maps(
        b_obs=0.3, features=[_ringlet(37.0, 1.0, 50.0)], center=(48.0, 48.0), distance=76.0
    )
    assert float(1.0 - maps.transmission[48, 90]) == pytest.approx(0.1153, abs=0.01)


def test_a_sliver_ringlet_near_a_perspective_horizon_is_not_erased() -> None:
    """A ringlet from 20 to 22 px seen from 200000 px at an opening whose tangent is
    0.5000001 over the distance keeps its light.

    The band's outer radius was the ringlet's padded span less a margin that is enormous
    near the horizon, which gave 0 and erased the ringlet.
    """
    opening = math.degrees(math.atan(0.5000001 / 200000.0))
    maps = _sliver_maps(
        b_obs=opening,
        features=[_ringlet(21.0, 2.0, 1.0)],
        center=(48.0, 48.0),
        distance=200000.0,
    )
    assert float(np.sum(1.0 - maps.transmission)) > 0.0


def test_a_sliver_ring_thinner_than_the_sample_interval_is_not_erased() -> None:
    """A tau 1 ringlet at 0.0004 degrees keeps the summed opacity of 0.01333 that its radial
    footprint gives."""
    maps = _sliver_maps(b_obs=0.0004, features=[_ringlet(34.0, 8.0, 1.0)])
    assert float(np.sum(1.0 - maps.transmission)) == pytest.approx(0.01333, rel=0.02)


def test_a_sliver_ring_has_transmission_between_0_and_1_in_a_turned_frame() -> None:
    """An opaque ringlet at 4 degrees with the line at 10 degrees never has a negative
    transmission."""
    maps = _sliver_maps(b_obs=4.0, features=[_ringlet(26.0, 32.0, 50.0)], node_deg=10.0)
    assert float(np.min(maps.transmission)) >= 0.0


def _planetshine_sum(center_v: float) -> float:
    """Return the planet's light on a sliver ringlet, with the Sun 20 degrees below the plane."""
    kwargs: dict[str, Any] = {
        'b_obs': 0.4,
        'features': [_ringlet(34.0, 8.0, 1.0)],
        'center': (center_v, 48.0),
        'illumination_angle_deg': 0.0,
        'phase_angle_deg': 20.0,
    }
    lit = _sliver_maps(
        planet=RingPlanet(
            name='P', shape=Spheroid(equatorial_radius=20.0, polar_radius=20.0), surface=_WHITE
        ),
        **kwargs,
    )
    dark = _sliver_maps(
        planet=RingPlanet(
            name='P', shape=Spheroid(equatorial_radius=20.0, polar_radius=20.0), surface=_DARK
        ),
        **kwargs,
    )
    return float(np.sum(lit.intensity - dark.intensity))


def test_planetshine_on_a_sliver_ring_follows_the_ring_and_not_the_pixel_center() -> None:
    """Moving the ring center by a third of a pixel moves the planet's light by under 10%."""
    first, second = _planetshine_sum(48.4), _planetshine_sum(48.7)
    assert first > 0.0
    assert abs(second / first - 1.0) < 0.1


def _banded_planetshine() -> NDArrayFloatType:
    """Return the planet's light on a bright 0.5 px band between two opaque bands at 5 degrees."""
    lit = RingPlanet(
        name='P', shape=Spheroid(equatorial_radius=10.0, polar_radius=10.0), surface=_WHITE
    )
    features = [_ringlet(14.0, 8.0, 50.0), _ringlet(20.0, 0.5, 1.0), _ringlet(26.0, 8.0, 50.0)]
    kwargs: dict[str, Any] = {
        'center_v': 48.0,
        'center_u': 48.0,
        'opening_deg_sun': -20.0,
    }
    maps = [
        render_ring_mapping((96, 96), _system(features, b_obs=5.0), planet=planet, **kwargs)
        for planet in (lit, replace(lit, surface=_DARK))
    ]
    return maps[0].intensity - maps[1].intensity


def test_planetshine_on_a_sliver_ring_takes_points_along_the_whole_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Choosing one point in eight gives each pixel the planet's light of all its points to 2%.

    A bright pixel's light was 8% off when every chosen point lay at the same position along
    the line.
    """
    sampled = _banded_planetshine()
    monkeypatch.setattr(sliver_module, '_SHINE_STRIDE', 1)
    every = _banded_planetshine()
    bright = every > 0.2 * np.max(every)
    assert float(np.max(np.abs(sampled[bright] / every[bright] - 1.0))) < 0.02


_WAC_DISTANCE_PX = 16800.0
_LIT_PLANET = RingPlanet(
    name='P', shape=Spheroid(equatorial_radius=20.0, polar_radius=20.0), surface=_WHITE
)
_DARK_PLANET = replace(_LIT_PLANET, surface=_DARK)


def _planet_light(
    features: list[dict[str, Any]], *, b_obs: float = 0.4, center_v: float = 48.5
) -> float:
    """Return the planet's light on sliver ringlets seen from a wide-angle camera's distance."""
    kwargs: dict[str, Any] = {
        'b_obs': b_obs,
        'features': features,
        'center': (center_v, 48.0),
        'distance': _WAC_DISTANCE_PX,
        'phase_angle_deg': 20.0,
    }
    lit = _sliver_maps(planet=_LIT_PLANET, **kwargs)
    dark = _sliver_maps(planet=_DARK_PLANET, **kwargs)
    return float(np.sum(lit.intensity - dark.intensity))


def test_a_sliver_ringlet_narrower_than_a_cell_is_not_lost_between_samples() -> None:
    """A tau 1 ringlet 0.3 px wide at 0.4 degrees covers every column of its length."""
    maps = _sliver_maps(b_obs=0.4, features=[_ringlet(34.0, 0.3, 1.0)], distance=_WAC_DISTANCE_PX)
    empty = np.sum(np.sum(1.0 - maps.transmission, axis=0)[30:66] == 0.0)
    assert int(empty) == 0


@pytest.mark.parametrize('distance', [None, _WAC_DISTANCE_PX], ids=['orthographic', 'perspective'])
def test_a_sliver_ringlet_far_narrower_than_the_lattice_cap_is_not_lost(
    distance: float | None,
) -> None:
    """A tau 1 ringlet 0.3 px wide at radius 3000 px and 0.002 degrees covers every column.

    Its band across the line of nodes is 1e-5 px, under a thousandth of the spacing of the
    4096 rows that a pixel's band holds, and the whole of the frame's coverage is 2.0e-3 from the
    two arms.
    """
    projection = RingProjection(0.002, 0.0, distance=distance)
    arm_dv, _ = ring_sky_from_plane(
        np.array([3000.15]), np.array([-math.pi / 2.0]), projection=projection
    )
    maps = _sliver_maps(
        b_obs=0.002,
        features=[_ringlet(3000.0, 0.3, 1.0)],
        center=(48.3 - float(arm_dv[0]), 48.0),
        distance=distance,
    )
    opacity = 1.0 - maps.transmission
    assert int(np.sum(np.sum(opacity, axis=0)[30:66] == 0.0)) == 0
    assert float(np.sum(opacity)) == pytest.approx(2.0e-3, rel=0.2)


def test_a_sliver_ringlet_given_by_its_outer_orbit_covers_the_pixels_of_its_width_twin() -> None:
    """A tau 1 ringlet from 34 to 34.3 px at 0.4 degrees covers the same pixels whether it is
    given by its width or by its outer orbit."""
    by_orbit = _ringlet(34.0, 0.3, 1.0)
    del by_orbit['width_px']
    by_orbit['outer_orbit'] = {
        'a_px': 34.3,
        'ae_px': 0.0,
        'long_peri_deg': 0.0,
        'rate_peri_deg_per_day': 0.0,
    }
    twin = _sliver_maps(b_obs=0.4, features=[_ringlet(34.0, 0.3, 1.0)], distance=_WAC_DISTANCE_PX)
    maps = _sliver_maps(b_obs=0.4, features=[by_orbit], distance=_WAC_DISTANCE_PX)
    assert np.count_nonzero(maps.transmission < 1.0) == np.count_nonzero(twin.transmission < 1.0)


def test_a_sliver_pixel_keeps_its_near_arm_depth_beside_a_much_finer_ringlet() -> None:
    """An 8 px ringlet at 30 px keeps the depth of its near arm in the central pixel when a
    0.1 px ringlet at 43 px adds many samples of similar opacity."""
    depths = []
    for features in (
        [_ringlet(30.0, 8.0, 1.0)],
        [_ringlet(30.0, 8.0, 1.0), _ringlet(43.0, 0.1, 1.0)],
    ):
        maps = render_ring_mapping(
            (96, 96),
            _system(features, b_obs=0.4, range_km=1.0e6),
            center_v=48.6,
            center_u=48.0,
            projection=RingProjection(0.4, 0.0, distance=_WAC_DISTANCE_PX),
            illumination_angle_deg=0.0,
            phase_angle_deg=30.0,
            km_per_pixel=1.0,
            planet=None,
        )
        assert maps.depth_km is not None
        depths.append(float(maps.depth_km[48, 48]) - 1.0e6)
    assert depths[1] < -30.0
    assert depths[1] == pytest.approx(depths[0], abs=10.0)


def test_a_sliver_ring_is_as_deep_as_its_material_and_not_its_pixel_center() -> None:
    """The depth of a pixel that holds only a ring's near arm is that arm's, not the center
    ray's, which meets the ring plane inside the ring."""
    maps = render_ring_mapping(
        (96, 96),
        _system([_ringlet(38.0, 8.0, 1.0)], b_obs=0.4, range_km=1.0e6),
        center_v=48.6,
        center_u=48.0,
        projection=RingProjection(0.4, 0.0, distance=_WAC_DISTANCE_PX),
        illumination_angle_deg=0.0,
        phase_angle_deg=30.0,
        km_per_pixel=1.0,
        planet=None,
    )
    assert maps.depth_km is not None
    assert float(maps.depth_km[48, 48]) - 1.0e6 < -30.0


def test_planetshine_on_a_ringlet_survives_the_pixel_center_missing_it() -> None:
    """A ringlet at 0.0004 degrees keeps its planetshine when the center moves by half a
    pixel, although every pixel center then misses the ringlet."""
    first = _planet_light([_ringlet(34.0, 8.0, 1.0)], b_obs=0.0004, center_v=48.5)
    second = _planet_light([_ringlet(34.0, 8.0, 1.0)], b_obs=0.0004, center_v=48.0)
    assert first > 0.0
    assert second == pytest.approx(first, rel=0.1)


def test_a_gap_in_a_sliver_ringlet_does_not_dim_its_planetshine_twice() -> None:
    """A tau 1 ringlet with a tau 0.5 gap over it has the planetshine of a tau 0.5 ringlet."""
    gap = {
        'kind': 'gap',
        'tau': 0.5,
        'width_px': 8.0,
        'orbit': {'a_px': 34.0, 'ae_px': 0.0, 'long_peri_deg': 0.0, 'rate_peri_deg_per_day': 0.0},
    }
    thin = _planet_light([_ringlet(34.0, 8.0, 0.5)])
    gapped = _planet_light([_ringlet(34.0, 8.0, 1.0), gap])
    assert gapped == pytest.approx(thin, rel=0.02)


def test_azimuthal_modulation_on_a_sliver_ringlet_follows_the_ringlet() -> None:
    """The m=2 modulation scales the light at the ringlet's own longitudes, so moving the center
    by a tenth of a pixel moves the central column's light by under 20%."""
    modulation = {'modulation': {'m': 2, 'amplitude': 0.8, 'brightness_peak_longitude_deg': 0.0}}
    columns = []
    for center_v in (48.5, 48.4):
        maps = render_ring_mapping(
            (96, 96),
            _system([_ringlet(34.0, 8.0, 1.0)], b_obs=0.4, azimuthal=modulation),
            center_v=center_v,
            center_u=48.0,
            projection=RingProjection(0.4, 0.0, distance=_WAC_DISTANCE_PX),
            illumination_angle_deg=0.0,
            phase_angle_deg=30.0,
            planet=None,
        )
        columns.append(float(np.sum(maps.intensity[:, 48])))
    assert columns[1] == pytest.approx(columns[0], rel=0.2)


def test_an_orthographic_planet_under_perspective_rings_is_seen_along_parallel_lines() -> None:
    """The planet's lines of sight follow the planet's own view, not the rings' view.

    The rings are drawn in perspective and the planet orthographically.  Every pixel's line
    over the planet has one direction, and the rings shade the planet.
    """
    caster, _view, _band = _perspective_band(planet_in_perspective=False)
    dv, du = np.meshgrid(np.arange(-30.0, 30.0), np.arange(-30.0, 30.0), indexing='ij')
    assert caster.projection.perspective
    assert not caster.planet_projection.perspective
    _origin, direction = ring_sight_rays(dv, du, projection=caster.planet_projection)
    for component in direction:
        assert float(np.ptp(component)) == 0.0
    assert float(caster.transmission(dv, du).min()) < 0.9
