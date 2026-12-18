"""The optical-depth ring system: plane rendering and compositing.

Pins the edge-on planes and their thickness, the gaps and the merging of planes, the
propeller planes, the per-pixel depth compositing (near arm in front of a body at the ring
center's range, far arm behind), the transmission-screen behavior (a gap
reveals the background; a star behind a tau = 2 ring at B = 30 attenuates
by exp(-4)), and opaque-body star extinction.
"""

import gc
import math
import weakref
from typing import Any

import numpy as np
import pytest
from tests.spindoctor.sim.scenes import (
    disc_body,
    frame_scene,
    render_ring_mapping,
    ring_system_block,
    ring_view_mu,
    stage_frame,
    star_entry,
    typed_ring_feature,
    typed_ring_system,
)

from spindoctor.sim.render.driver import render_scene
from spindoctor.sim.render.radiance.compose import compose_scene_radiance
from spindoctor.sim.render.rings import render as render_module
from spindoctor.sim.render.rings import ribbon as ribbon_module
from spindoctor.sim.render.rings import system as system_module
from spindoctor.sim.render.rings.placement import place_feature, plane_depth_shares
from spindoctor.sim.render.rings.planes import (
    PlaneGroup,
    PlaneInclinations,
    plane_groups,
    ring_thickness_inclinations,
)
from spindoctor.sim.render.rings.render import RingSystemMaps
from spindoctor.sim.render.rings.shadows import sun_for_ring_elevation
from spindoctor.sim.render.stages import RenderGrid
from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.truth_ring import DEFAULT_RING_ALBEDO, DEFAULT_RING_PHASE_POWER_INDEX
from spindoctor.sim.scene.validate import validate_sim_params
from spindoctor.sim.shared.lighting import (
    power_law_phase,
)
from spindoctor.support.types import NDArrayFloatType

# ---------------------------------------------------------------------------
# Photometry closed forms
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Rendered maps
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Pipeline compositing
# ---------------------------------------------------------------------------


def _scene(**extra: Any) -> dict[str, Any]:
    """A minimal noiseless 96x96 scene."""
    keys: dict[str, Any] = {'camera_projection': 'perspective', **extra}
    return validate_sim_params(frame_scene(size=96, seed=3, exposure_sec=1.0, **keys))


def _body_at_center(range_km: float) -> dict[str, Any]:
    return disc_body(48.0, 48.0, 15.0, name='DISC', range_km=range_km)


def _signal_after_radiance(scene: dict[str, Any]) -> NDArrayFloatType:
    """Run only the radiance stage and return its signal plane."""
    frame = stage_frame(scene)
    compose_scene_radiance(frame)
    return frame.signal


@pytest.mark.usefixtures('single_scattering')
def test_near_arm_composites_in_front_far_arm_behind() -> None:
    """The pinned depth configuration composites against a co-ranged body.

    B = 30, node = 0: the near arm (positive dv) crosses in front of a body
    at the ring center's range, the far arm (negative dv) passes behind it.
    """
    ring_system = _system([_ringlet(18.0, 10.0, 1.0)], b_obs=30.0, range_km=1.0e6)
    img = _signal_after_radiance(_scene(bodies=[_body_at_center(1.0e6)], ring_system=ring_system))
    body_img = _signal_after_radiance(_scene(bodies=[_body_at_center(1.0e6)]))
    # At du ~ 0 the band spans ring-plane radii 18-28, which project to
    # |dv| in 9-14 at B = 30; probe one full-coverage pixel inside each arm
    # (pixel row 59 sits at dv = +11.5, ring radius ~23, mid-band).
    near_v, far_v = 59, 37
    # The ring is drawn in perspective: the Sun's cosine is sin B, the viewing cosine is
    # that of the pixel's ray.
    mu0 = math.sin(math.radians(30.0))
    mu = ring_view_mu(near_v + 0.5, 48.5, center_v=48.0, center_u=48.0, opening_deg_obs=30.0)
    factor = mu0 / (mu0 + mu) * (1.0 - math.exp(-1.0 * (1.0 / mu0 + 1.0 / mu)))
    intensity = (
        DEFAULT_RING_ALBEDO / 4.0 * power_law_phase(DEFAULT_RING_PHASE_POWER_INDEX, 0.0) * factor
    )
    transmission = math.exp(-1.0 / mu)
    expected_near = intensity + transmission * body_img[near_v, 48]
    assert img[near_v, 48] == pytest.approx(expected_near, rel=1e-9)
    assert img[far_v, 48] == pytest.approx(body_img[far_v, 48], rel=1e-12)
    assert body_img[far_v, 48] > 0.0


def _point_e_after_radiance(scene: dict[str, Any]) -> NDArrayFloatType:
    """Run only the radiance stage and return its point-source plane."""
    frame = stage_frame(scene)
    compose_scene_radiance(frame)
    return frame.point_e


def test_star_behind_tau2_ring_attenuates_by_exp_minus_4() -> None:
    """A star behind the B ring (tau = 2) at B = 30 loses > 98% of its flux."""
    star = star_entry(59.5, 48.5, 6.0)
    ring_system = _system([_ringlet(15.0, 14.0, 2.0)], b_obs=30.0)
    with_ring = _point_e_after_radiance(_scene(stars=[star], ring_system=ring_system))
    without = _point_e_after_radiance(_scene(stars=[star]))
    region = np.s_[56:64, 45:53]
    ratio = float(with_ring[region].sum() / without[region].sum())
    assert ratio == pytest.approx(math.exp(-2.0 / math.sin(math.radians(30.0))), rel=1e-9)
    assert ratio < 0.02


def test_gap_reveals_the_background_star() -> None:
    """A gap carved into a sheet lets the background through unattenuated."""
    star = star_entry(59.5, 48.5, 6.0)
    sheet = _ringlet(5.0, 35.0, 2.0)
    gap = dict(_ringlet(18.0, 10.0, 2.0), kind='gap')
    with_gap = _point_e_after_radiance(
        _scene(stars=[star], ring_system=_system([sheet, gap], b_obs=30.0))
    )
    without_ring = _point_e_after_radiance(_scene(stars=[star]))
    region = np.s_[56:64, 45:53]
    # The star deposit sits behind the gap interior (ring radii ~23-25,
    # inside 18-28), where the sheet's tau is fully suppressed.
    assert float(with_gap[region].sum()) == pytest.approx(
        float(without_ring[region].sum()), rel=1e-9
    )


def test_gap_reveals_the_body_behind_the_sheet() -> None:
    """The signal path too: a gap over a body shows the body through it."""
    ring_system = _system(
        [_ringlet(5.0, 35.0, 2.0), dict(_ringlet(18.0, 10.0, 2.0), kind='gap')],
        b_obs=30.0,
        range_km=9.0e5,
    )
    img = _signal_after_radiance(_scene(bodies=[_body_at_center(1.0e6)], ring_system=ring_system))
    body_img = _signal_after_radiance(_scene(bodies=[_body_at_center(1.0e6)]))
    # dv = +11.5, du ~ 0 (ring radius ~23) sits mid-gap: full transmission,
    # zero emission, so the body shows through exactly.
    assert img[59, 48] == pytest.approx(body_img[59, 48], rel=1e-12)
    assert body_img[59, 48] > 0.0
    # dv = +6.5 (ring radius ~13) sits on the sheet in front of the body.
    assert img[54, 48] != pytest.approx(body_img[54, 48])


def test_star_behind_an_opaque_body_vanishes() -> None:
    """A lit body silhouette extinguishes the point sources behind it."""
    star = star_entry(48.5, 48.5, 6.0)
    with_body = _point_e_after_radiance(_scene(stars=[star], bodies=[_body_at_center(1.0e6)]))
    without = _point_e_after_radiance(_scene(stars=[star]))
    region = np.s_[45:53, 45:53]
    assert float(without[region].sum()) > 0.0
    assert float(with_body[region].sum()) == 0.0


def test_star_clear_of_the_body_is_untouched() -> None:
    """Extinction is per pixel: a star off the silhouette keeps its flux."""
    star = star_entry(10.5, 10.5, 6.0)
    with_body = _point_e_after_radiance(_scene(stars=[star], bodies=[_body_at_center(1.0e6)]))
    without = _point_e_after_radiance(_scene(stars=[star]))
    region = np.s_[7:15, 7:15]
    assert float(with_body[region].sum()) == pytest.approx(float(without[region].sum()), rel=1e-12)


def test_ring_system_over_body_requires_both_ranges() -> None:
    """Depth ordering against a body needs range_km on both sides."""
    ring_system = _system([_ringlet(20.0, 4.0, 1.0)], b_obs=30.0)
    scene = _scene(bodies=[_body_at_center(1.0e6)], ring_system=ring_system)
    with pytest.raises(SimSceneValidationError, match=r"ring_system and body 'DISC' overlap"):
        render_scene(scene)


def test_planted_offset_translates_the_ring_system() -> None:
    """The planted pointing offset shifts the projected system rigidly."""
    ring_system = _system([_ringlet(15.0, 5.0, 1.0)], b_obs=40.0, node=25.0)
    base, _m0 = render_scene(_scene(ring_system=ring_system))
    shifted, _m1 = render_scene(_scene(ring_system=ring_system, offset_v=5.0, offset_u=-3.0))
    np.testing.assert_allclose(shifted[5:, :-3], base[: 96 - 5, 3:], atol=1e-12)


def test_a_ranged_ring_system_forced_orthographic_is_drawn_as_one_without_a_range() -> None:
    """An orthographic scene draws a ranged ring system as a system without a range is drawn.

    A ranged system is drawn in perspective whenever the scene does not ask for the
    orthographic view, so forcing that view moves it.  The camera is near enough that the
    two views differ.
    """
    near = {'sky_pixel_scale_arcsec': 2000.0}
    ranged = _system([_ringlet(18.0, 10.0, 1.0)], b_obs=35.0, node=10.0, range_km=1.0e6)
    plain = _system([_ringlet(18.0, 10.0, 1.0)], b_obs=35.0, node=10.0)
    orthographic, _ = render_scene(
        _scene(ring_system=ranged, detector=near, camera_projection='orthographic')
    )
    perspective, _ = render_scene(_scene(ring_system=ranged, detector=near))
    without_range, _ = render_scene(_scene(ring_system=plain, detector=near))
    np.testing.assert_array_equal(orthographic, without_range)
    assert not np.array_equal(orthographic, perspective)


def test_a_moonlet_and_an_unnavigable_feature_do_not_move_the_auto_projection() -> None:
    """The automatic choice reads the navigable features alone, as the navigator's view does.

    A small navigable ringlet leaves the system orthographic.  A moonlet at radius 40 and
    an unnavigable ringlet at radius 36 would each reach far enough to be drawn in
    perspective, which the navigator could not see, so they leave the choice alone.
    """
    near = {'sky_pixel_scale_arcsec': 2000.0}
    moonlet = {'a_px': 40.0, 'lam_deg': 90.0, 'amplitude': 1.0}
    system = _system(
        [_ringlet(1.0, 1.0, 1.0, navigable=True), _ringlet(36.0, 2.0, 1.0)],
        b_obs=30.0,
        moonlets=[moonlet],
        range_km=1.0e6,
    )

    def drawn(mode: str) -> NDArrayFloatType:
        return render_scene(_scene(ring_system=system, detector=near, camera_projection=mode))[0]

    np.testing.assert_array_equal(drawn('auto'), drawn('orthographic'))
    assert not np.array_equal(drawn('auto'), drawn('perspective'))


def test_the_auto_projection_of_a_navigable_ring_follows_the_navigator_not_the_render_grid() -> (
    None
):
    """The automatic choice uses the navigator's fixed supersampling at any render grid.

    The navigable ringlet's edge lies about 32 px out and the camera stands 10000 px away.
    The gap between the two views is under the cutoff at the navigator's supersampling of 4,
    so the system is orthographic at oversample 4 and at oversample 8.
    """
    near = {'sky_pixel_scale_arcsec': 20.6265}
    system = _system(
        [_ringlet(30.0, 4.0, 1.0, navigable=True)], b_obs=35.0, node=10.0, range_km=1.0e6
    )

    def drawn(mode: str, oversample: int) -> NDArrayFloatType:
        scene = _scene(
            ring_system=system, detector=near, camera_projection=mode, oversample=oversample
        )
        return render_scene(scene)[0]

    np.testing.assert_array_equal(drawn('auto', 4), drawn('orthographic', 4))
    np.testing.assert_array_equal(drawn('auto', 8), drawn('orthographic', 8))


def test_oversampled_interior_matches_detector_grid_render() -> None:
    """The band interior is grid-independent; only the AA edges differ."""
    ring_system = _system([_ringlet(16.0, 10.0, 1.0)], b_obs=35.0, node=10.0)
    at_1, _m1 = render_scene(_scene(ring_system=ring_system))
    at_4, _m4 = render_scene(_scene(ring_system=ring_system, oversample=4))
    both_on = (at_1 > 0.0) & (at_4 > 0.0)
    interior = both_on & (np.abs(at_1 - at_4) < 1e-3)
    # The overwhelming majority of lit pixels agree to 1e-3; the disagreeing
    # remainder is the one-detector-pixel anti-aliased edge band.
    assert float(np.count_nonzero(interior)) / float(np.count_nonzero(both_on)) > 0.8


def test_differential_smear_layers_recompose_the_ring_system_exactly() -> None:
    """Zero-vector per-class smear reproduces the composite (exact layers)."""
    ring_system = _system([_ringlet(20.0, 4.0, 1.0)], b_obs=30.0, range_km=1.666639e08)
    common: dict[str, Any] = {
        'bodies': [_body_at_center(1.0e6)],
        'stars': [star_entry(10.5, 80.5, 6.0)],
        'ring_system': ring_system,
    }
    plain, _m0 = render_scene(_scene(**common))
    layered, _m1 = render_scene(
        _scene(**common, optics={'smear': [{'dv_px': 0.0, 'du_px': 0.0, 'object_class': 'rings'}]})
    )
    np.testing.assert_allclose(layered, plain, atol=1e-9)


def _ring_planet_scene(*, planet: bool, smear: bool) -> dict[str, Any]:
    """A planet of radius 15 px inside a ringlet at 20 to 26 px, seen from 30 degrees
    above the rings and lit from 20 degrees below them, so the rings shadow the planet's
    visible face when the ring system gives the planet."""
    illumination, phase = sun_for_ring_elevation(opening_deg_obs=30.0, opening_deg_sun=-20.0)
    body = disc_body(
        48.0,
        48.0,
        15.0,
        name='SATURN',
        range_km=1.0e6,
        sub_observer_lat_deg=30.0,
        rotation_z=180.0,
    )
    keys: dict[str, Any] = {'range_km': 1.0e6}
    if planet:
        keys['planet'] = 'SATURN'
    scene: dict[str, Any] = {
        'sun': {'illumination_angle': illumination, 'phase_angle': phase},
        'bodies': [body],
        'ring_system': _system([_ringlet(20.0, 6.0, 1.0)], b_obs=30.0, **keys),
    }
    if smear:
        scene['optics'] = {'smear': [{'dv_px': 0.0, 'du_px': 0.0, 'object_class': 'rings'}]}
    return _scene(**scene)


def test_the_ring_planet_scene_carries_the_rings_shadow() -> None:
    """Giving the ring system its planet changes the render: the rings shadow the planet."""
    shadowed, _ = render_scene(_ring_planet_scene(planet=True, smear=False))
    unshadowed, _ = render_scene(_ring_planet_scene(planet=False, smear=False))
    assert float(np.max(np.abs(shadowed - unshadowed))) > 0.0


def test_differential_smear_layers_keep_the_rings_shadow_on_the_planet() -> None:
    """A zero-vector rings smear reproduces the composite of a planet in its rings' shadow."""
    plain, _ = render_scene(_ring_planet_scene(planet=True, smear=False))
    layered, _ = render_scene(_ring_planet_scene(planet=True, smear=True))
    np.testing.assert_allclose(layered, plain, atol=1e-9)


def _gap(a: float, width: float, tau: float, **extra: Any) -> dict[str, Any]:
    """A gap that takes ``tau`` from the material that it crosses."""
    feature = _ringlet(a, width, tau, **extra)
    feature['kind'] = 'gap'
    return feature


def _gap_scene(
    sheet: dict[str, Any], gap: dict[str, Any], *, b_obs: float, **system: Any
) -> RingSystemMaps:
    """A sheet 20 to 40 px from the center with a gap across its middle, seen at ``b_obs``."""
    return render_ring_mapping(
        (96, 96),
        _system([sheet, gap], b_obs=b_obs, range_km=1.0e6, **system),
        km_per_pixel=1.0,
        opening_deg_sun=b_obs,
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
    )


def test_a_gap_clears_the_sheet_it_crosses_in_one_plane() -> None:
    """At an opening above the ribbon limit, a gap of equal depth leaves its pixels clear.

    The sheet and the gap share the system's thickness.  They are one plane, and the gap's
    depth comes off the sheet's.  The pixels outside the gap keep the sheet's depth.
    """
    maps = _gap_scene(_ringlet(30.0, 20.0, 1.0), _gap(30.0, 8.0, 1.0), b_obs=30.0, thickness_km=2.0)
    assert float(maps.transmission[48, 78]) == pytest.approx(1.0, abs=1e-9)
    assert float(maps.transmission[48, 86]) == pytest.approx(math.exp(-2.0), rel=1e-6)


def test_a_gap_of_another_thickness_clears_the_sheet_it_crosses() -> None:
    """A gap without thickness clears a sheet that has one, face-on.

    The two are drawn in different planes.  The gap takes its depth from the sheet's material
    all the same.
    """
    maps = _gap_scene(
        _ringlet(30.0, 20.0, 1.0, thickness_km=2.0),
        _gap(30.0, 8.0, 1.0, thickness_km=0.0),
        b_obs=90.0,
    )
    assert float(maps.transmission[48, 78]) == pytest.approx(1.0, abs=1e-9)
    assert float(maps.transmission[48, 86]) == pytest.approx(math.exp(-1.0), rel=1e-6)


def _wave(a: float, tau: float, wavelength: float, damping: float) -> dict[str, Any]:
    """A zero-thickness density wave launched at radius ``a``."""
    return {
        'kind': 'wave',
        'tau': tau,
        'wavelength_px': wavelength,
        'density_wave_damping_px': damping,
        'orbit': {'a_px': a, 'ae_px': 0.0, 'long_peri_deg': 0.0, 'rate_peri_deg_per_day': 0.0},
    }


def test_a_wave_trough_clears_a_sheet_drawn_in_another_plane() -> None:
    """A wave's negative lobe takes optical depth from a thick sheet, as a gap does.

    A tau 0.8 sheet 16 km thick seen at 5 degrees is a plane of its own, apart from a wave
    of no thickness launched at 20 px with an amplitude of 1.  The trough at 27.5 px is 0.93
    deep and clears the sheet.  The crest at 22.5 px adds to it and the sheet stays opaque.
    """
    maps = _gap_scene(
        _ringlet(10.0, 50.0, 0.8, thickness_km=16.0), _wave(20.0, 1.0, 10.0, 100.0), b_obs=5.0
    )
    assert float(maps.transmission[48, 75]) > 0.99
    assert float(maps.transmission[48, 70]) < 0.01


def test_a_wave_trough_is_shared_by_the_material_that_the_planes_carry() -> None:
    """A trough is apportioned by the positive material of each plane, troughs left out.

    One plane carries a tau 1 sheet and a wave whose trough at 27.5 px is 0.93 deep, and
    another carries a tau 0.2 sheet.  The first plane's share is 1 / 1.2.  Weighing it by its
    own optical depth after the trough, 0.07, gave 0.26 and took more than the other sheet had.
    """
    grid = RenderGrid((96, 96))
    planes = [
        [
            place_feature(
                typed_ring_feature(feature),
                grid=grid,
                km_per_pixel=1.0,
                height_to_radius=0.0,
                height_per_radius=0.0,
                margin=0.0,
            )
            for feature in features
        ]
        for features in (
            [_ringlet(10.0, 50.0, 1.0), _wave(20.0, 1.0, 10.0, 100.0)],
            [_ringlet(10.0, 50.0, 0.2)],
        )
    ]
    shares = plane_depth_shares(planes, epoch=0.0, time=0.0)
    share = shares[0](r=np.array([27.5]), lam=np.array([0.0]))
    assert float(share[0]) == pytest.approx(1.0 / 1.2, rel=1e-3)


def test_a_gap_outside_all_material_does_not_turn_the_sliver_off() -> None:
    """A ringlet seen at 0.5 degrees renders alike with a gap of tau 1 at 600 px as with a gap of
    no depth at 40 px.

    The gap lies outside all material.  Counted in the ring system's extent, it put the
    minor axis at 5.4 px, over the limit of 4, and the ringlet took the footprint's pixels.
    """
    ringlet = _ringlet(30.0, 8.0, 1.0)
    alone = _gap_scene(ringlet, _gap(40.0, 4.0, 0.0), b_obs=0.5)
    gapped = _gap_scene(ringlet, _gap(600.0, 20.0, 1.0), b_obs=0.5)
    assert np.array_equal(gapped.transmission, alone.transmission)


def _edge_on_ribbon_light(*extra: dict[str, Any]) -> float:
    """The summed intensity of a ringlet 30 to 34 px, 2 km thick, seen edge-on with ``extra``."""
    maps = render_ring_mapping(
        (96, 96),
        _system([_ringlet(30.0, 4.0, 1.0, thickness_km=2.0), *extra], b_obs=0.0, range_km=1.0e6),
        km_per_pixel=1.0,
        opening_deg_sun=30.0,
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
    )
    return float(np.sum(maps.intensity))


def test_a_gap_of_no_depth_leaves_a_ribbon_a_ribbon() -> None:
    """A gap of optical depth 0 leaves the render of a thick edge-on ringlet as it is."""
    assert _edge_on_ribbon_light(_gap(31.0, 1.0, 0.0)) == pytest.approx(
        _edge_on_ribbon_light(), rel=1e-12
    )


def test_plane_groups_give_the_moonlets_to_the_thickest_plane() -> None:
    """Features group by inclination, thickest first.  The first group draws the moonlets."""
    groups = plane_groups(
        PlaneInclinations(features=(0.1, 0.3, 0.1), system=0.0),
        has_moonlets=True,
        view_sine=0.0,
        sun_sine=0.0,
    )
    assert groups == [PlaneGroup(0.3, (1,), True), PlaneGroup(0.1, (0, 2), False)]


def test_plane_groups_merge_where_the_view_and_the_sun_clear_every_floor() -> None:
    """Features of different thicknesses share a plane that is drawn above all their floors."""
    groups = plane_groups(
        PlaneInclinations(features=(0.1, 0.3, 0.1), system=0.0),
        has_moonlets=True,
        view_sine=0.9,
        sun_sine=0.9,
    )
    assert groups == [PlaneGroup(0.3, (0, 1, 2), True)]


def test_plane_groups_merge_a_zero_and_a_positive_thickness_that_draw_alike() -> None:
    """A thin feature and a zero-thickness one draw alike where the view and Sun are high."""
    groups = plane_groups(
        PlaneInclinations(features=(0.0, 1.0 / 68.0), system=0.0),
        has_moonlets=False,
        view_sine=math.sin(math.radians(60.0)),
        sun_sine=math.sin(math.radians(30.0)),
    )
    assert groups == [PlaneGroup(1.0 / 68.0, (0, 1), False)]


def test_plane_groups_keep_a_zero_thickness_feature_apart_at_the_edge_on_view() -> None:
    """Seen exactly edge-on, a positive thickness is a visible rim and zero thickness is not."""
    groups = plane_groups(
        PlaneInclinations(features=(0.0, 1.0 / 68.0), system=0.0),
        has_moonlets=False,
        view_sine=0.0,
        sun_sine=0.5,
    )
    assert len(groups) == 2


def test_a_gap_beside_an_invisible_edge_on_plane_does_not_stop_the_render() -> None:
    """A zero-thickness ringlet seen edge-on is invisible, and a thicker one is drawn."""
    maps = render_ring_mapping(
        (96, 96),
        _system(
            [
                _ringlet(20.0, 6.0, 1.0, thickness_km=0.0),
                _ringlet(34.0, 6.0, 1.0, thickness_km=2.0),
                _gap(34.0, 2.0, 0.5),
            ],
            b_obs=0.0,
            range_km=1.0e6,
        ),
        km_per_pixel=1.0,
        opening_deg_sun=30.0,
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
    )
    assert float(np.max(maps.intensity)) > 0.0


def test_a_gap_is_taken_once_from_bands_of_different_thicknesses() -> None:
    """A gap crossing two coincident bands, face-on, takes its depth from their sum once."""
    maps = render_ring_mapping(
        (96, 96),
        _system(
            [
                _ringlet(30.0, 20.0, 1.0, thickness_km=4.0),
                _ringlet(30.0, 20.0, 1.0, thickness_km=2.0),
                _gap(30.0, 8.0, 1.0, thickness_km=2.0),
            ],
            b_obs=90.0,
            range_km=1.0e6,
        ),
        km_per_pixel=1.0,
        opening_deg_sun=90.0,
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
    )
    assert float(maps.transmission[48, 78]) == pytest.approx(math.exp(-1.0), rel=1e-6)


def test_a_gap_is_shared_among_planes_of_different_effective_geometry() -> None:
    """A gap crossing two coincident bands in separate planes takes its depth once between them.

    Seen at 2 degrees, the bands of 8 km and 4 km are drawn at the elevations 0.08 and 0.04,
    which makes them two planes.  Each plane carries half the optical depth under the gap and
    gives up half of the gap's depth.
    """
    maps = render_ring_mapping(
        (96, 96),
        _system(
            [
                _ringlet(30.0, 20.0, 0.1, thickness_km=8.0),
                _ringlet(30.0, 20.0, 0.1, thickness_km=4.0),
                _gap(30.0, 8.0, 0.1),
            ],
            b_obs=2.0,
            range_km=1.0e6,
        ),
        km_per_pixel=1.0,
        opening_deg_sun=2.0,
        center_v=48.5,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
    )
    expected = math.exp(-0.05 / 0.08 - 0.05 / 0.04)
    assert float(maps.transmission[48, 82]) == pytest.approx(expected, rel=1e-6)


def test_plane_groups_of_a_system_without_features_is_one_plane() -> None:
    """A system without features is one plane at its own inclination, with its moonlets."""
    groups = plane_groups(
        PlaneInclinations(features=(), system=0.2), has_moonlets=True, view_sine=0.0, sun_sine=0.0
    )
    assert groups == [PlaneGroup(0.2, (), True)]


def test_plane_groups_of_a_system_without_features_or_moonlets_draws_none() -> None:
    """A system without features and without moonlets has one plane that does not draw a moonlet."""
    groups = plane_groups(
        PlaneInclinations(features=(), system=0.2), has_moonlets=False, view_sine=0.0, sun_sine=0.0
    )
    assert groups == [PlaneGroup(0.2, (), False)]


def _plane_maps(intensity: float, transmission: float, depth: float) -> RingSystemMaps:
    """A 1x1 plane's maps."""
    return RingSystemMaps(
        intensity=np.full((1, 1), intensity),
        transmission=np.full((1, 1), transmission),
        mask=np.full((1, 1), transmission < 1.0),
        depth_km=np.full((1, 1), depth),
    )


def test_merging_with_an_empty_plane_keeps_the_other_plane() -> None:
    """A plane with a transmission of 1 leaves the other plane's intensity and depth as they are."""
    merged = system_module._merge_planes([_plane_maps(0.2, 0.5, 7.0), _plane_maps(0.0, 1.0, 9.0)])
    assert float(merged.intensity[0, 0]) == pytest.approx(0.2)
    assert float(merged.transmission[0, 0]) == pytest.approx(0.5)
    assert merged.depth_km is not None
    assert float(merged.depth_km[0, 0]) == 7.0


def test_merging_two_planes_multiplies_transmission_and_stays_under_the_sum() -> None:
    """Two covering planes multiply their transmissions and emit less than the sum."""
    merged = system_module._merge_planes([_plane_maps(0.2, 0.5, 7.0), _plane_maps(0.1, 0.5, 9.0)])
    assert float(merged.transmission[0, 0]) == pytest.approx(0.25)
    assert float(merged.intensity[0, 0]) == pytest.approx(0.3 * 0.75 / 1.0)


@pytest.mark.parametrize('bright_first', [True, False], ids=['bright-first', 'bright-last'])
def test_merging_three_planes_does_not_depend_on_their_order(bright_first: bool) -> None:
    """Three planes of transmission 0.5, one emitting 0.6, give 0.6 * (1 - 0.125) / 1.5."""
    planes = [_plane_maps(0.6, 0.5, 1.0), _plane_maps(0.0, 0.5, 2.0), _plane_maps(0.0, 0.5, 3.0)]
    merged = system_module._merge_planes(planes if bright_first else planes[::-1])
    assert float(merged.intensity[0, 0]) == pytest.approx(0.35)


def test_merged_depth_is_that_of_the_most_opaque_single_plane() -> None:
    """Of transmissions 0.6, 0.6, and 0.5, the third is the most opaque plane."""
    merged = system_module._merge_planes(
        [_plane_maps(0.1, 0.6, 1.0), _plane_maps(0.1, 0.6, 2.0), _plane_maps(0.1, 0.5, 3.0)]
    )
    assert merged.depth_km is not None
    assert float(merged.depth_km[0, 0]) == 3.0


def _propeller_scene(*, propeller: dict[str, float] | None) -> RingSystemMaps:
    """A thin ringlet under a moonlet, with a thick ringlet inside it, seen at 60 degrees.

    The Sun is 2 degrees above the plane, below the floor of the thicker ringlet and above
    that of the thinner, so the two ringlets are drawn as two planes.
    """
    moonlet: dict[str, Any] = {
        'a_px': 34.0,
        'lam_deg': 0.0,
        'amplitude': 0.0,
        'radius_px': 0.5,
    }
    if propeller is not None:
        moonlet['propeller'] = propeller
    return render_ring_mapping(
        (96, 96),
        _system(
            [
                _ringlet(20.0, 4.0, 1.0, thickness_km=8.0),
                _ringlet(34.0, 8.0, 1.0, thickness_km=2.0),
            ],
            b_obs=60.0,
            range_km=1.0e6,
            moonlets=[moonlet],
        ),
        km_per_pixel=1.0,
        opening_deg_sun=2.0,
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
    )


def _adjacent_thickness_bands(sun_deg: float) -> RingSystemMaps:
    """Two touching tau 1 bands of thickness 8 and 2 km, seen at 60 degrees, in a given Sun."""
    return render_ring_mapping(
        (96, 96),
        _system(
            [
                _ringlet(25.0, 10.0, 1.0, thickness_km=8.0),
                _ringlet(34.0, 8.0, 1.0, thickness_km=2.0),
            ],
            b_obs=60.0,
            range_km=1.0e6,
        ),
        km_per_pixel=1.0,
        opening_deg_sun=sun_deg,
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
    )


def test_the_transmission_of_touching_bands_does_not_depend_on_the_sun() -> None:
    """Planes seen alike share a footprint, so their seam is the same under any Sun.

    A Sun of 2 degrees is below the floor of the thicker band and 10 degrees is above both.
    Both keep the view of the bands the same, so the transmission is the same.
    """
    low = _adjacent_thickness_bands(2.0)
    high = _adjacent_thickness_bands(10.0)
    np.testing.assert_allclose(low.transmission, high.transmission, rtol=1e-9, atol=1e-12)


def test_an_opaque_moonlet_hides_the_light_of_every_plane_under_it() -> None:
    """Where a dark moonlet covers a pixel, the light of the ring planes under it is hidden.

    The moonlet is drawn with the thicker plane, and the thinner ringlet in which it sits is another
    plane.  Each pixel fully covered by the moonlet has zero transmission and zero light.
    """
    moonlet = {'a_px': 34.0, 'lam_deg': 0.0, 'amplitude': 0.0, 'radius_px': 2.0}
    maps = render_ring_mapping(
        (96, 96),
        _system(
            [
                _ringlet(20.0, 4.0, 1.0, thickness_km=8.0),
                _ringlet(34.0, 8.0, 1.0, thickness_km=2.0),
            ],
            b_obs=60.0,
            range_km=1.0e6,
            moonlets=[moonlet],
        ),
        km_per_pixel=1.0,
        opening_deg_sun=2.0,
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
    )
    covered = maps.transmission < 1e-9
    assert bool(covered.any())
    assert float(np.max(maps.intensity[covered])) == 0.0


def test_a_propeller_changes_the_optical_depth_of_a_thinner_plane() -> None:
    """A moonlet orbiting in a thin ringlet stirs it though a thicker plane draws the moonlet."""
    groups = plane_groups(
        PlaneInclinations(features=(8.0 / 76.0, 2.0 / 76.0), system=0.0),
        has_moonlets=True,
        view_sine=math.sin(math.radians(60.0)),
        sun_sine=math.sin(math.radians(2.0)),
    )
    assert len(groups) == 2
    stirred = _propeller_scene(propeller={'length_deg': 40.0, 'width_px': 3.0, 'contrast': -0.9})
    bare = _propeller_scene(propeller=None)
    assert float(np.max(np.abs(stirred.transmission - bare.transmission))) > 0.1


def test_each_plane_is_released_before_the_next_is_rendered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The planes of a system are merged as they are drawn, not held until all are drawn.

    The two planes seen alike are followed by the combined draw of their shared footprint.
    """
    real = render_module.render_plane
    refs: list[weakref.ref[RingSystemMaps]] = []
    held_at_call: list[int] = []

    def spy(*args: Any, **kwargs: Any) -> RingSystemMaps:
        """Count the earlier planes that are alive, then draw this one."""
        gc.collect()
        held_at_call.append(sum(ref() is not None for ref in refs))
        maps = real(*args, **kwargs)
        refs.append(weakref.ref(maps))
        return maps

    monkeypatch.setattr(system_module, 'render_plane', spy)
    _propeller_scene(propeller=None)
    assert len(held_at_call) == 3
    assert held_at_call[1:] == [0, 0]


def _edge_on_propeller_ringlet(*, propeller: dict[str, float] | None) -> RingSystemMaps:
    """A thick ringlet seen edge-on, which is a ribbon, with a moonlet inside its band."""
    moonlet: dict[str, Any] = {'a_px': 34.0, 'lam_deg': 0.0, 'amplitude': 0.0, 'radius_px': 0.5}
    if propeller is not None:
        moonlet['propeller'] = propeller
    return render_ring_mapping(
        (96, 96),
        _system(
            [_ringlet(34.0, 8.0, 1.0, thickness_km=4.0)],
            b_obs=0.0,
            range_km=1.0e6,
            moonlets=[moonlet],
        ),
        km_per_pixel=1.0,
        opening_deg_sun=30.0,
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
    )


def test_a_ringlet_crossed_by_a_propeller_is_drawn_as_a_plane_that_shows_it() -> None:
    """A propeller in a thick ringlet's band changes its optical depth, which a ribbon cannot."""
    stirred = _edge_on_propeller_ringlet(
        propeller={'length_deg': 40.0, 'width_px': 3.0, 'contrast': -0.9}
    )
    bare = _edge_on_propeller_ringlet(propeller=None)
    assert float(np.max(np.abs(stirred.transmission - bare.transmission))) > 0.05


def test_opening_angle_inside_the_thickness_limit_draws_the_edge_on_line() -> None:
    """An opening angle of 0.001 degrees, below the 6 px thick plane's limit, matches B = 0."""
    edge_on = _edge_on_maps(6.0)
    tilted = render_ring_mapping(
        (96, 96),
        _system([_ringlet(30.0, 12.0, 1.0)], b_obs=0.001, thickness_km=6.0),
        opening_deg_sun=30.0,
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
    )
    assert float(np.max(np.abs(tilted.intensity - edge_on.intensity))) < 1e-3


def _thickness_limit(structure: dict[str, Any] | None) -> float:
    """The edge-on thickness limit of a 20 to 24 px ringlet carrying ``structure``."""
    feature = _ringlet(20.0, 4.0, 1.0)
    if structure is not None:
        feature['structure'] = structure
    system = typed_ring_system(_system([feature], b_obs=0.0, thickness_km=6.0))
    return ring_thickness_inclinations(system, km_per_pixel=1.0).features[0]


def test_an_outward_kink_raises_the_edge_on_radius_the_thickness_limit_reads() -> None:
    """A 10 px outward kink reaches 34 px, so the limit is the plain one times 24 / 34."""
    kink = {'lam_deg': 90.0, 'fwhm_deg': 30.0, 'amp_px': 10.0}
    plain = _thickness_limit(None)
    kinked = _thickness_limit({'kinks': [kink]})
    assert kinked == pytest.approx(plain * 24.0 / 34.0, rel=1e-12)


def test_an_inward_kink_leaves_the_edge_on_thickness_limit_unchanged() -> None:
    """A kink that moves the edges inward leaves the outermost reach at 24 px."""
    kink = {'lam_deg': 90.0, 'fwhm_deg': 30.0, 'amp_px': -3.0}
    assert _thickness_limit({'kinks': [kink]}) == _thickness_limit(None)


def test_two_narrow_kinks_at_opposite_longitudes_read_the_largest_radius_not_the_sum() -> None:
    """Kinks of 10 px at 0 and 180 degrees reach 34 px, not the sum of 44 px."""
    kinks = [
        {'lam_deg': 0.0, 'fwhm_deg': 5.0, 'amp_px': 10.0},
        {'lam_deg': 180.0, 'fwhm_deg': 5.0, 'amp_px': 10.0},
    ]
    plain = _thickness_limit(None)
    kinked = _thickness_limit({'kinks': kinks})
    assert kinked == pytest.approx(plain * 24.0 / 34.0, rel=1e-12)


def _edge_on_ringlet_maps(
    feature: dict[str, Any], *, height_km: float, node: float = 0.0
) -> RingSystemMaps:
    """A ringlet seen exactly edge-on with the Sun 30 degrees above it, on a 96 px frame."""
    return render_ring_mapping(
        (96, 96),
        _system([feature], b_obs=0.0, thickness_km=height_km),
        opening_deg_sun=30.0,
        center_v=48.0,
        center_u=48.0,
        node_deg=node,
        grid=RenderGrid((96, 96)),
    )


def test_a_narrow_outward_kink_draws_a_ribbon_without_clear_columns() -> None:
    """A kink 2 degrees wide that reaches 10 px out keeps every column along its reach covered.

    The kink is narrower than the nine samples that once searched each line of sight for the
    boundary.  Lines between the samples passed the kink unseen.
    """
    feature = _ringlet(20.0, 4.0, 1.0)
    feature['structure'] = {'kinks': [{'lam_deg': 20.0, 'fwhm_deg': 2.0, 'amp_px': 10.0}]}
    maps = _edge_on_ringlet_maps(feature, height_km=6.0)
    opacity = 1.0 - maps.transmission[:, 68:80]
    assert float(opacity.sum(axis=0).min()) > 0.1


def test_a_perturbed_outer_orbit_sets_the_ribbons_sampling_scale() -> None:
    """A ribbon whose outer orbit is perturbed is sampled finely however its inner orbit reads.

    An orbit with a mode of zero amplitude draws the same ringlet as one without modes.  Its
    mode sets the narrowest angular scale that the sampling resolves, so adding it to the
    inner orbit must leave the ribbon as it is.
    """

    def maps_of(inner_modes: list[dict[str, float]]) -> RingSystemMaps:
        feature = _ringlet(20.0, 4.0, 1.0)
        feature['orbit']['modes'] = inner_modes
        feature['outer_orbit'] = {
            'a_px': 24.0,
            'ae_px': 0.0,
            'long_peri_deg': 0.0,
            'rate_peri_deg_per_day': 0.0,
            'modes': [{'m': 40, 'amp_px': 3.0, 'peri_deg': 0.0}],
        }
        del feature['width_px']
        return _edge_on_ringlet_maps(feature, height_km=6.0)

    plain = maps_of([])
    resolved = maps_of([{'m': 40, 'amp_px': 0.0, 'peri_deg': 0.0}])
    np.testing.assert_allclose(plain.transmission, resolved.transmission, atol=1e-12)


def test_a_ray_that_meets_two_kinks_has_a_span_in_each() -> None:
    """A boundary with two narrow spikes cuts a line of sight into two spans, not one."""
    centers = (math.atan2(14.0, 8.0), math.atan2(14.0, -8.0))

    def radius_at(lam: NDArrayFloatType) -> NDArrayFloatType:
        radius = np.full_like(lam, 10.0)
        for center in centers:
            radius += 8.0 * np.exp(-0.5 * ((lam - center) / 0.05) ** 2)
        return radius

    origin = (np.array([-30.0]), np.array([14.0]), np.array([0.0]))
    direction = (np.array([1.0]), np.array([0.0]), np.array([0.0]))
    starts, ends = ribbon_module._circle_span(
        origin,
        direction,
        radius_at=radius_at,
        radius_range=(10.0, 18.0),
        angular_scale=0.05,
    )
    finite = starts[:, 0] < ends[:, 0]
    assert int(finite.sum()) == 2
    assert float(ends[0, 0]) < float(starts[1, 0])


def test_the_cell_distribution_is_monotone_for_a_cell_far_longer_on_one_side() -> None:
    """The distribution of heights over a cell keeps its digits when one extent is tiny."""
    heights = np.linspace(-1.0, 1.0, 2001)
    share = ribbon_module._cell_cdf(heights, 1.0, 1.0e-9)
    assert bool(np.all(np.diff(share) >= 0.0))
    np.testing.assert_allclose(share, np.clip(heights + 0.5, 0.0, 1.0), atol=2e-9)


def test_a_thick_edge_on_ringlet_near_axis_aligned_has_no_negative_light() -> None:
    """A node angle of 1e-8 degrees gives light of zero or more and transmission of at most 1."""
    maps = _edge_on_ringlet_maps(_ringlet(26.0, 12.0, 50.0), height_km=4.0, node=1.0e-8)
    assert float(maps.intensity.min()) >= 0.0
    assert float(maps.transmission.max()) <= 1.0


def test_an_edge_on_ribbon_marks_only_the_rows_it_covers() -> None:
    """A ribbon 2 px tall centered between two rows covers exactly those two rows."""
    maps = _edge_on_ringlet_maps(_ringlet(26.0, 12.0, 1.0), height_km=2.0)
    assert np.flatnonzero(maps.mask.any(axis=1)).tolist() == [47, 48]


def test_a_gap_is_split_where_another_planes_material_ends() -> None:
    """A pixel at the edge of one plane takes the gap's share on each side of the edge.

    The sheet at 30.7 px is in a thinner plane than the one at 40 px.  Both lie under the
    gap.  Drawn as a single gap, the thick plane's share at the pixel would be one value.
    Splitting the gap at 30.7 px explicitly gives the same maps.
    """

    def edge(a: float, thickness_km: float) -> dict[str, Any]:
        return {
            'kind': 'edge',
            'tau': 0.1,
            'side': 'in',
            'thickness_km': thickness_km,
            'orbit': {'a_px': a, 'ae_px': 0.0, 'long_peri_deg': 0.0, 'rate_peri_deg_per_day': 0.0},
        }

    def maps_of(features: list[dict[str, Any]]) -> RingSystemMaps:
        return render_ring_mapping(
            (96, 96),
            _system(features, b_obs=4.0, range_km=1.0e6),
            km_per_pixel=1.0,
            opening_deg_sun=4.0,
            center_v=48.0,
            center_u=48.0,
            node_deg=0.0,
            grid=RenderGrid((96, 96)),
        )

    whole = maps_of([edge(40.0, 8.0), edge(30.7, 4.0), _gap(15.0, 25.0, 0.1)])
    split = maps_of([edge(40.0, 8.0), edge(30.7, 4.0), _gap(15.0, 15.7, 0.1), _gap(30.7, 9.3, 0.1)])
    np.testing.assert_allclose(whole.transmission, split.transmission, atol=1e-9)


def _two_thickness_maps(inner_km: float, outer_km: float) -> RingSystemMaps:
    """Two ringlets seen edge-on, 20 to 24 px and 34 to 42 px, of the given thicknesses."""
    return render_ring_mapping(
        (96, 96),
        _system(
            [
                _ringlet(20.0, 4.0, 1.0, thickness_km=inner_km),
                _ringlet(34.0, 8.0, 1.0, thickness_km=outer_km),
            ],
            b_obs=0.0,
            range_km=1.0e6,
        ),
        km_per_pixel=1.0,
        opening_deg_sun=30.0,
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
    )


def test_a_thick_feature_does_not_widen_a_thin_one() -> None:
    """Beyond the reach of an 8 km inner ringlet, a 2 km outer one is a band 2 px high."""
    assert _band_height(_two_thickness_maps(8.0, 2.0), 86) == pytest.approx(2.0, rel=5e-2)


def test_a_thick_feature_draws_its_own_thickness() -> None:
    """Over an 8 km inner ringlet the bands are taller than over a 2 km one."""
    thick = _band_height(_two_thickness_maps(8.0, 2.0), 70)
    thin = _band_height(_two_thickness_maps(2.0, 2.0), 70)
    assert thick > thin


def test_a_ringlet_without_a_thickness_inherits_the_systems() -> None:
    """Two ringlets of one thickness render as they do with that thickness on the system."""
    own = _two_thickness_maps(2.0, 2.0)
    shared = render_ring_mapping(
        (96, 96),
        _system(
            [_ringlet(20.0, 4.0, 1.0), _ringlet(34.0, 8.0, 1.0)],
            b_obs=0.0,
            thickness_km=2.0,
            range_km=1.0e6,
        ),
        km_per_pixel=1.0,
        opening_deg_sun=30.0,
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
    )
    assert bool(np.array_equal(own.intensity, shared.intensity))
    assert bool(np.array_equal(own.transmission, shared.transmission))


def _edge_on_maps(thickness_km: float | None) -> render_module.RingSystemMaps:
    """A ringlet from 30 to 42 px seen exactly edge-on, with the Sun 30 degrees above it.

    A thickness of None leaves ``thickness_km`` out of the scene.
    """
    extra = {} if thickness_km is None else {'thickness_km': thickness_km}
    return render_ring_mapping(
        (96, 96),
        _system([_ringlet(30.0, 12.0, 1.0)], b_obs=0.0, **extra),
        opening_deg_sun=30.0,
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
    )


def _band_height(maps: render_module.RingSystemMaps, column: int) -> float:
    """The opacity of a column summed over its rows: the height of the band that it crosses."""
    return float(np.sum(1.0 - maps.transmission[:, column]))


def test_edge_on_band_follows_the_planted_orbit_error() -> None:
    """The band of a 6 px tall ringlet ends at its displaced outer edge.

    The orbit error moves the 30 to 42 px ringlet in by 20 px. The band reaches 22 px from the
    ring center. Column 60 is inside it and column 80 is outside it.
    """
    maps = render_ring_mapping(
        (96, 96),
        _system(
            [_ringlet(30.0, 12.0, 1.0, orbit_error={'delta_a_px': -20.0})],
            b_obs=0.0,
            thickness_km=6.0,
        ),
        opening_deg_sun=30.0,
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
    )
    assert _band_height(maps, 60) == pytest.approx(6.0, rel=2e-2)
    assert _band_height(maps, 80) == 0.0


def test_edge_on_band_follows_the_planted_width_error() -> None:
    """The band of a 6 px tall ringlet ends at its drawn outer edge, not its catalog one.

    The width error narrows the 30 to 42 px ringlet to 30 to 34 px. Column 84 is 36 px from
    the ring center. The band does not reach it. Column 78 is 30 px from the ring center. The
    band reaches it.
    """
    maps = render_ring_mapping(
        (96, 96),
        _system(
            [_ringlet(30.0, 12.0, 1.0, shape_error={'delta_width_px': -8.0})],
            b_obs=0.0,
            thickness_km=6.0,
        ),
        opening_deg_sun=30.0,
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
    )
    assert _band_height(maps, 84) == 0.0
    assert _band_height(maps, 79) > 0.0


def test_plane_elevation_follows_the_planted_mode() -> None:
    """A planted mode that widens the drawn orbit lowers the sine of the plane's elevation."""
    plain = _system([_ringlet(30.0, 12.0, 1.0)], b_obs=0.0, thickness_km=6.0)
    hidden = _system(
        [
            _ringlet(
                30.0,
                12.0,
                1.0,
                orbit_error={'extra_modes': [{'m': 7, 'amp_px': 6.0, 'peri_deg': 0.0}]},
            )
        ],
        b_obs=0.0,
        thickness_km=6.0,
    )
    sines = [
        ring_thickness_inclinations(typed_ring_system(block), km_per_pixel=1.0).system
        for block in (plain, hidden)
    ]
    assert sines[1] < sines[0]


def test_edge_on_plane_is_lit_whichever_side_the_sun_is_on() -> None:
    """A plane seen exactly edge-on takes the lit form with the Sun below it too."""
    above = _edge_on_maps(6.0)
    below = render_ring_mapping(
        (96, 96),
        _system([_ringlet(30.0, 12.0, 1.0)], b_obs=0.0, thickness_km=6.0),
        opening_deg_sun=-30.0,
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
    )
    assert float(np.max(np.abs(below.intensity - above.intensity))) < 1e-9


def test_edge_on_line_is_centered_on_the_ring_center() -> None:
    """The edge-on band is symmetric about the ring center's row."""
    rows = np.flatnonzero(_edge_on_maps(6.0).mask.any(axis=1))
    assert float(rows[0] + rows[-1] + 1) == 96.0


@pytest.mark.parametrize('height_px', [0.1, 1.0, 6.0])
def test_edge_on_band_height_is_the_height_at_any_size(height_px: float) -> None:
    """A band's opacity, summed across it, is its height whether it is thinner than a pixel or not.

    Column 84 is 36 px from the ring center, inside the ringlet's 30 to 42 px band, where the
    line of sight runs 43 px through it and the optical depth along it is 7. The band is
    opaque there. Its summed opacity is its height.
    """
    assert _band_height(_edge_on_maps(height_px), 84) == pytest.approx(height_px, rel=2e-2)


def test_a_ringlet_with_zero_thickness_renders_as_one_without() -> None:
    """A thickness of 0 is the thin plane: it is not drawn as a band."""
    zero = _edge_on_maps(0.0)
    absent = _edge_on_maps(None)
    assert bool(np.array_equal(zero.intensity, absent.intensity))
    assert bool(np.array_equal(zero.transmission, absent.transmission))


def test_a_tilted_view_far_above_the_band_draws_the_plane() -> None:
    """At 30 degrees a 6 px tall ringlet is the plane and not a band: the plane's ellipse shows."""
    maps = render_ring_mapping(
        (96, 96),
        _system([_ringlet(30.0, 12.0, 1.0)], b_obs=30.0, thickness_km=6.0),
        opening_deg_sun=30.0,
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
    )
    assert int(np.flatnonzero(maps.mask.any(axis=1)).size) > 30


def test_orthographic_ribbon_sums_to_the_totals_of_its_lines_of_sight() -> None:
    """An eccentric ringlet 6 px tall, seen edge-on at 25 degrees of node, sums to fixed totals.

    The totals are those of the band, in which a chord shorter than the ribbon's height is
    translucent in proportion to its length.
    """
    maps = render_ring_mapping(
        (96, 96),
        _system(
            [
                _ringlet(
                    30.0,
                    12.0,
                    1.0,
                    orbit={
                        'a_px': 30.0,
                        'ae_px': 1.0,
                        'long_peri_deg': 20.0,
                        'rate_peri_deg_per_day': 0.0,
                    },
                )
            ],
            b_obs=0.0,
            thickness_km=6.0,
        ),
        opening_deg_sun=30.0,
        center_v=48.0,
        center_u=48.0,
        node_deg=25.0,
        grid=RenderGrid((96, 96)),
    )
    assert float(np.sum(maps.intensity)) == pytest.approx(100.86979213302352, rel=1e-12)
    assert float(np.sum(maps.transmission)) == pytest.approx(8718.573351468694, rel=1e-12)
    assert int(np.sum(maps.mask)) == 621


def test_edge_on_line_thinner_than_a_pixel_ends_at_the_outer_edge() -> None:
    """A band 0.1 px high covers its columns inside the outer edge and none beyond it.

    The ringlet ends 42 px from the center, which lies between columns 47 and 48, so columns
    91 and above lie outside it, and so do columns 4 and below.
    """
    opacity = 1.0 - _edge_on_maps(0.1).transmission
    assert float(np.max(opacity[:, 7:90])) > 0.0
    assert float(np.max(opacity[:, 91:])) == 0.0
    assert float(np.max(opacity[:, :4])) == 0.0


def test_edge_on_system_with_no_thickness_draws_nothing() -> None:
    """A plane of thickness 0 seen exactly edge-on has zero width and does not cover a pixel."""
    maps = _edge_on_maps(0.0)
    assert bool(np.all(np.isfinite(maps.intensity)))
    assert bool(np.all(np.isfinite(maps.transmission)))
    assert not bool(maps.mask.any())


def test_edge_on_system_that_leaves_thickness_out_is_a_thin_plane() -> None:
    """A scene without ``thickness_km`` has thickness 0, and its rings are invisible edge-on."""
    maps = _edge_on_maps(None)
    assert not bool(maps.mask.any())
    assert float(np.sum(1.0 - maps.transmission)) == 0.0


def test_moonlet_only_system_lit_edge_on_stays_finite() -> None:
    """A system with only moonlets, with the Sun in the ring plane, does not emit ring light."""
    moonlet = {'a_px': 28.0, 'lam_deg': 153.4, 'amplitude': 1.0}
    maps = render_ring_mapping(
        (96, 96),
        _system([], b_obs=30.0, moonlets=[moonlet]),
        opening_deg_sun=0.0,
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        grid=RenderGrid((96, 96)),
    )
    assert bool(np.all(np.isfinite(maps.intensity)))
    assert bool(np.all(np.isfinite(maps.transmission)))
