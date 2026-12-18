"""The light that the planet reflects onto its rings."""

from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from tests.spindoctor.sim.scenes import render_ring_mapping, ring_system_block, typed_ring_system

from spindoctor.sim.render.bodies.photometry import SurfaceReflectance, _disc_mean_of_law
from spindoctor.sim.render.rings import planetshine as planetshine_module
from spindoctor.sim.render.rings import render as render_module
from spindoctor.sim.render.rings.footprint import DepthShare
from spindoctor.sim.render.rings.photometry import feature_phase
from spindoctor.sim.render.rings.planetshine import FeatureResponse, planetshine_intensity
from spindoctor.sim.render.rings.shadows import (
    RingFrame,
    RingPlanet,
    RingSun,
    Spheroid,
)
from spindoctor.sim.scene.truth_ring import RingFeatureEntry
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType

_RADIUS = 1.0
_FRAME = RingFrame(node_axis=(1.0, 0.0, 0.0), plane_axis=(0.0, 1.0, 0.0), pole=(0.0, 0.0, 1.0))
_PLANET = RingPlanet(
    name='P',
    shape=Spheroid(equatorial_radius=_RADIUS, polar_radius=_RADIUS),
    surface=SurfaceReflectance.uniform(0.6),
)
_RING_ALBEDO = 0.5


def _feature(phase_g: float = 0.0) -> RingFeatureEntry:
    """A ringlet with the ring albedo that scatters isotropically unless ``phase_g`` is set."""
    block = ring_system_block(
        0.0,
        0.0,
        [
            {
                'kind': 'ringlet',
                'tau': 1.0,
                'width_px': 4.0,
                'albedo': _RING_ALBEDO,
                'phase_g': phase_g,
                'orbit': {
                    'a_px': 30.0,
                    'ae_px': 0.0,
                    'long_peri_deg': 0.0,
                    'rate_peri_deg_per_day': 0.0,
                },
            }
        ],
    )
    features = typed_ring_system(block).features
    assert features is not None
    return features[0]


def _intensity(
    radius: float,
    sun: RingSun,
    *,
    tau: float = 50.0,
    inclination: float = 0.3,
    phase_g: float = 0.0,
    camera: tuple[float, float, float] | None = None,
    planet: RingPlanet = _PLANET,
) -> float:
    """The planetshine on one thick ring point at ``radius`` along the node, seen face-on."""
    return float(
        planetshine_intensity(
            np.array([[tau]]),
            np.array([[np.exp(-tau)]]),
            r=np.array([[radius]]),
            lam=np.array([[0.0]]),
            mu=1.0,
            sun=sun,
            frame=_FRAME,
            planet=planet,
            responses=[
                FeatureResponse(_feature(phase_g), inclination, np.array([0]), np.array([1.0]))
            ],
            observer_elevation_sign=1.0,
            camera=camera,
        )[0, 0]
    )


def test_a_distant_planet_lights_a_thick_ring_by_its_solid_angle() -> None:
    """A planet far off is a small disc whose mean I/F is 2/3 of its normal albedo.

    A Lambert sphere seen at zero phase averages 2/3 of its normal albedo over its disc.

    The ring is thick.  Only the lit face emits.  The plane is drawn at the elevation
    0.3, above every element's elevation.  The factor is therefore ``0.3 / (0.3 + 1)``.  The
    intensity is the ring's ``A / 4`` times the disc's solid angle over pi, times the disc's
    mean I/F, times that factor.
    """
    radius = 50.0
    expected = _RING_ALBEDO / 4.0 * (_RADIUS / radius) ** 2 * 0.6 * (2.0 / 3.0) * 0.3 / 1.3
    assert _intensity(radius, RingSun(x=1.0, y=0.0, z=0.0)) == pytest.approx(expected, rel=0.03)


def _distant_ratio(surface: SurfaceReflectance, sun: RingSun) -> float:
    """The light of a distant planet of ``surface`` over that of a Lambert one of albedo 0.6."""
    planet = RingPlanet(
        name='P', shape=Spheroid(equatorial_radius=_RADIUS, polar_radius=_RADIUS), surface=surface
    )
    return _intensity(50.0, sun, planet=planet) / _intensity(50.0, sun)


def test_a_distant_minnaert_planet_outshines_a_lambert_one_by_its_disc_mean() -> None:
    """At zero phase a Minnaert disc averages ``2 / (2k + 1)`` of its albedo, Lambert's 2/3.

    The Minnaert law ``mu**(2k - 1)`` at zero phase, over the projected disc, averages
    ``2 / (2k + 1)``.  With k = 0.85 the planet sends ``3 / 2.7`` of a Lambert planet's light.
    """
    surface = SurfaceReflectance.uniform(0.6, law='minnaert', minnaert_k=0.85)
    ratio = _distant_ratio(surface, RingSun(x=1.0, y=0.0, z=0.0))
    assert ratio == pytest.approx(3.0 / 2.7, rel=0.01)


def test_a_distant_minnaert_planet_at_quadrature_follows_its_disc_mean_there() -> None:
    """At 90 degrees of phase the ratio is that of the laws' means over the half-lit disc."""
    surface = SurfaceReflectance.uniform(0.6, law='minnaert', minnaert_k=0.85)
    ratio = _distant_ratio(surface, RingSun(x=0.0, y=1.0, z=0.0))
    quadrature = np.pi / 2.0
    expected = _disc_mean_of_law('minnaert', quadrature, 0.85, 0.0, 6.0) / _disc_mean_of_law(
        'lambert', quadrature, 0.85, 0.0, 6.0
    )
    assert ratio == pytest.approx(expected, rel=0.02)


def test_the_planets_coefficient_is_read_at_the_phase_the_ring_point_sees() -> None:
    """A coefficient falling from 1.2 at 0 degrees to 0 at 180 is 0.6 at quadrature.

    The distant ring point sees the planet at the phase between the Sun and the ring point,
    which is 90 degrees for a Sun along the plane axis.
    """
    surface = SurfaceReflectance(
        law='lambert',
        minnaert_k=0.5,
        phase_deg=(0.0, 180.0),
        coefficient=(1.2, 0.0),
        blend=(0.0, 0.0),
    )
    ratio = _distant_ratio(surface, RingSun(x=0.0, y=1.0, z=0.0))
    assert ratio == pytest.approx(1.0, rel=0.01)


def test_a_camera_above_the_point_gives_the_orthographic_light() -> None:
    """A camera straight above a ring point sees it along the pole, as an orthographic view does."""
    sun = RingSun(x=1.0, y=0.0, z=0.0)
    ortho = _intensity(6.0, sun, phase_g=0.8)
    above = _intensity(6.0, sun, phase_g=0.8, camera=(6.0, 0.0, 1.0e6))
    assert above == pytest.approx(ortho, rel=1e-9)


def test_a_camera_beside_the_point_takes_the_phase_law_at_the_local_direction() -> None:
    """A near camera over the ring center sees a point off center along a tilted line.

    A forward-scattering ring is brightest toward the planet's light.  The tilted direction
    changes the phase angle of every element.  The light then differs from the orthographic one.
    """
    sun = RingSun(x=1.0, y=0.0, z=0.0)
    ortho = _intensity(6.0, sun, phase_g=0.8)
    tilted = _intensity(6.0, sun, phase_g=0.8, camera=(0.0, 0.0, 8.0))
    assert abs(tilted - ortho) > 0.05 * ortho


def test_a_planet_with_a_dark_visible_face_gives_zero() -> None:
    """The ring point sees the planet's night side when the Sun is behind the planet."""
    assert _intensity(50.0, RingSun(x=-1.0, y=0.0, z=0.0)) == 0.0


def test_a_ring_point_inside_the_planet_gets_zero() -> None:
    """A point inside the planet's radius is not drawn."""
    assert _intensity(0.5, RingSun(x=1.0, y=0.0, z=0.0)) == 0.0


def test_an_empty_point_gets_zero() -> None:
    """A point without ring material has zero intensity."""
    assert _intensity(50.0, RingSun(x=1.0, y=0.0, z=0.0), tau=0.0) == 0.0


def _scene(albedo: float, *, sun_elevation_deg: float) -> tuple[NDArrayFloatType, NDArrayBoolType]:
    """Render a thick ring seen from above at B = 60 around a planet.

    Parameters:
        albedo: The planet's normal albedo.
        sun_elevation_deg: The Sun's elevation above the ring plane.

    Returns:
        The intensity and the ring mask.
    """
    block = ring_system_block(
        48.0,
        48.0,
        [
            {
                'kind': 'ringlet',
                'tau': 40.0,
                'width_px': 16.0,
                'orbit': {
                    'a_px': 20.0,
                    'ae_px': 0.0,
                    'long_peri_deg': 0.0,
                    'rate_peri_deg_per_day': 0.0,
                },
            }
        ],
        opening_deg_obs=60.0,
    )
    planet = RingPlanet(
        name='P',
        shape=Spheroid(equatorial_radius=14.0, polar_radius=14.0),
        surface=SurfaceReflectance.uniform(albedo),
    )
    maps = render_ring_mapping(
        (96, 96),
        block,
        opening_deg_sun=sun_elevation_deg,
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        illumination_angle_deg=90.0,
        phase_angle_deg=60.0,
        planet=planet,
    )
    return maps.intensity, maps.mask


def test_a_planet_lights_the_face_that_the_sun_leaves_dark() -> None:
    """A thick ring seen from the face that the Sun does not light is dark without the planet."""
    dark, mask = _scene(0.0, sun_elevation_deg=-20.0)
    lit, _mask = _scene(0.6, sun_elevation_deg=-20.0)
    assert float(dark[mask].max()) < 1e-12
    assert float(lit[mask].max()) > 1e-4


def test_the_planets_shadow_stays_dark_in_its_own_light() -> None:
    """A point in the shadow sees only the planet's night side.  That side is dark.

    The shadow is the set of points from which no sunlit part of the planet is in view, so
    the planet's light cannot reach a point in it.
    """
    dark, mask = _scene(0.0, sun_elevation_deg=20.0)
    lit, _mask = _scene(0.6, sun_elevation_deg=20.0)
    shadowed = mask & (dark < 1e-12)
    assert int(shadowed.sum()) > 0
    assert float(lit[shadowed].max()) < 1e-9


def test_a_planet_lights_the_rings_beside_its_shadow() -> None:
    """Rings outside the shadow, where the planet's sunlit side is in view, gain its light."""
    dark, mask = _scene(0.0, sun_elevation_deg=20.0)
    lit, _mask = _scene(0.6, sun_elevation_deg=20.0)
    assert float((lit - dark)[mask].max()) > 1e-4


def _band(a_px: float, albedo: float) -> dict[str, object]:
    """A thick ringlet of one albedo, 8 px wide, at ``a_px``."""
    return {
        'kind': 'ringlet',
        'tau': 40.0,
        'width_px': 8.0,
        'albedo': albedo,
        'phase_g': 0.0,
        'orbit': {'a_px': a_px, 'ae_px': 0.0, 'long_peri_deg': 0.0, 'rate_peri_deg_per_day': 0.0},
    }


def _dark_face_maps(bands: list[dict[str, object]], **keys: Any) -> NDArrayFloatType:
    """Render ``bands`` on the face that the Sun leaves dark, lit by a planet of albedo 0.6."""
    block = ring_system_block(48.0, 48.0, bands, opening_deg_obs=60.0, **keys)
    planet = RingPlanet(
        name='P',
        shape=Spheroid(equatorial_radius=14.0, polar_radius=14.0),
        surface=SurfaceReflectance.uniform(0.6),
    )
    return render_ring_mapping(
        (96, 96),
        block,
        opening_deg_sun=-20.0,
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        illumination_angle_deg=90.0,
        phase_angle_deg=60.0,
        planet=planet,
    ).intensity


def test_the_planets_light_follows_the_albedo_of_each_band_not_the_first() -> None:
    """Two bands of one plane take the planet's light by their own albedos, in any order."""
    dark_first = _dark_face_maps([_band(20.0, 0.0), _band(34.0, 0.5)])
    dark_last = _dark_face_maps([_band(34.0, 0.5), _band(20.0, 0.0)])
    assert float(dark_first.max()) > 1e-4
    assert bool(np.array_equal(dark_first, dark_last))
    assert float(dark_first[48, 68]) == 0.0
    assert float(dark_first[48, 82]) > 1e-5


def test_a_features_brightness_modulation_scales_the_light_of_the_planet() -> None:
    """A lone ringlet's planetshine follows its brightness modulation, as the Sun's light does."""
    flat = dict(_band(30.0, 0.5), structure={'azimuthal': {'modulation': {'amplitude': 0.0}}})
    modulated = dict(_band(30.0, 0.5), structure={'azimuthal': {'modulation': {'amplitude': 0.5}}})
    steady = _dark_face_maps([flat])
    varied = _dark_face_maps([modulated])
    assert float(np.abs(varied - steady).max()) > 0.1 * float(steady.max())
    assert float(varied.max()) > float(steady.max())


def test_an_opaque_moonlet_covers_the_planets_light_on_the_ring_under_it() -> None:
    """A moonlet of amplitude 0 darkens the ring under it, planetshine included."""
    bands = [_band(20.0, 0.5)]
    moonlet = {'a_px': 20.0, 'lam_deg': 270.0, 'amplitude': 0.0, 'radius_px': 3.0}
    bare = _dark_face_maps(bands)
    covered = _dark_face_maps(bands, moonlets=[moonlet])
    v, u = np.unravel_index(int(np.argmax(bare - covered)), bare.shape)
    assert float(bare[v, u]) > 1e-4
    assert float(covered[v, u]) < 1e-12


def test_the_planets_light_reaches_a_pixel_that_a_ring_edge_covers_beside_its_center() -> None:
    """A pixel whose center is outside the ring but whose footprint is partly inside is lit."""
    maps = _dark_face_maps([_band(34.25, 0.5)])
    assert float(maps[48, 90]) > 1e-5


def test_a_zero_optical_depth_band_beside_a_ring_does_not_share_its_edge_planetshine() -> None:
    """A band of another albedo at optical depth 0 does not share the edge of a bright band."""
    bright = _band(34.25, 0.5)
    black = dict(_band(42.25, 0.1), tau=0.0)
    alone = _dark_face_maps([bright])
    beside = _dark_face_maps([bright, black])
    assert float(alone[48, 90]) > 1e-5
    assert float(beside[48, 90]) == pytest.approx(float(alone[48, 90]), rel=1e-9)


def test_a_gap_that_starts_at_a_bands_edge_leaves_the_light_beside_the_band() -> None:
    """A gap on the far side of a band's outer edge takes none of the band's light.

    The pixel at the band's outer edge has its center beyond the band, and its footprint
    reaches back into it.  The gap lies entirely beyond the footprint's covered part.
    """
    band = _band(34.25, 0.5)
    gap = dict(_band(42.25, 0.5), kind='gap')
    alone = _dark_face_maps([band])
    beside = _dark_face_maps([band, gap])
    assert float(alone[48, 90]) > 1e-5
    assert float(beside[48, 90]) == pytest.approx(float(alone[48, 90]), rel=1e-9)


def test_a_band_removed_by_a_gap_takes_no_share_of_the_planetshine_beside_it() -> None:
    """A dark band beside a bright band that a gap removes stays dark.

    The gap has the bright band's radius and width, so no material of the bright band is left.
    The pixels at the dark band's inner edge hold only the dark band's material.
    """
    bright = _band(34.25, 0.5)
    gap = dict(_band(34.25, 0.5), kind='gap')
    dark = _band(42.25, 0.0)
    alone = _dark_face_maps([dark])
    beside = _dark_face_maps([bright, gap, dark])
    assert float(np.abs(beside - alone).max()) == 0.0


def test_a_gap_that_clears_a_pixels_center_leaves_the_light_of_the_rest_of_its_footprint() -> None:
    """A pixel whose center a gap clears is lit by the band that the rest of the footprint covers.

    The band reaches from 34.25 px to 50.25 px and a gap of equal depth clears everything
    from 42.25 px out.  The pixel at 42 px has the gap at its center and the band in the
    footprint beyond.
    """
    band = dict(_band(34.25, 0.5), width_px=16.0)
    gap = dict(_band(42.25, 0.5), kind='gap')
    assert float(_dark_face_maps([band, gap])[48, 90]) > 1e-5


def test_a_narrow_bright_band_that_a_gap_removes_leaves_no_light_beside_a_dark_band() -> None:
    """A band 0.15 px wide inside a pixel's footprint weighs only its own width.

    The gap has the narrow band's radius and width.  The dark band starts at 42.25 px, so
    the pixels at its inner edge hold only its material.
    """
    narrow = dict(_band(42.1, 0.5), width_px=0.15)
    gap = dict(narrow, kind='gap')
    dark = _band(42.25, 0.0)
    alone = _dark_face_maps([dark])
    beside = _dark_face_maps([narrow, gap, dark])
    assert float(np.abs(beside - alone).max()) == 0.0


def test_a_planet_that_emits_no_light_skips_the_footprint_bookkeeping(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A render without planetshine skips building the covered footprints and the gap spans."""
    built: list[str] = []
    real_span = planetshine_module.GapSpan
    real_cover = planetshine_module.covered_part

    def span(*args: Any) -> Any:
        """Record a gap's span, then build it."""
        built.append('span')
        return real_span(*args)

    def cover(*args: Any) -> Any:
        """Record a covered part, then compute it."""
        built.append('cover')
        return real_cover(*args)

    monkeypatch.setattr(render_module, 'GapSpan', span)
    monkeypatch.setattr(render_module, 'covered_part', cover)
    bands = [_band(34.25, 0.5), dict(_band(38.0, 0.5), kind='gap')]
    block = ring_system_block(48.0, 48.0, bands, opening_deg_obs=60.0)
    render_ring_mapping(
        (96, 96),
        block,
        opening_deg_sun=-20.0,
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        illumination_angle_deg=90.0,
        phase_angle_deg=60.0,
    )
    assert built == []
    _dark_face_maps(bands)
    assert 'span' in built
    assert 'cover' in built


def test_a_band_away_from_its_arc_does_not_share_the_edge_planetshine() -> None:
    """A black band whose arc lies at other longitudes gets none of the bright band's edge."""
    bright = _band(34.25, 0.5)
    black = dict(_band(42.25, 0.1), structure={'lon_start_deg': 120.0, 'lon_end_deg': 180.0})
    alone = _dark_face_maps([bright])
    beside = _dark_face_maps([bright, black])
    assert float(alone[48, 90]) > 1e-5
    assert float(beside[48, 90]) == pytest.approx(float(alone[48, 90]), rel=1e-9)


def test_a_nearly_transparent_band_at_the_center_does_not_take_the_edge_planetshine() -> None:
    """A band of optical depth 1e-9 holds the pixel's center and almost none of its material.

    The bright band's edge covers part of the pixel's footprint with optical depth 0.5.  Its
    law takes nearly all of the planet's light there, as it does without the faint band.
    """
    bright = _band(34.25, 0.5)
    faint = dict(_band(42.25, 0.1), tau=1e-9)
    alone = _dark_face_maps([bright])
    beside = _dark_face_maps([bright, faint])
    assert float(beside[48, 90]) == pytest.approx(float(alone[48, 90]), rel=1e-3)


def test_a_thick_band_does_not_change_the_planetshine_of_a_thin_band_beside_it() -> None:
    """A thin band takes the planet's light at its own inclination, whatever shares its plane.

    A band 10 km thick has an inclination that the thin band lacks.  At this view and Sun the
    two are drawn as one plane that holds the larger inclination.  The thin band's light
    is the same as when it is drawn alone.
    """
    thin = _band(34.0, 0.5)
    thick = dict(_band(20.0, 0.5), thickness_km=10.0)
    alone = _dark_face_maps([thin], range_km=1.0e5)
    beside = _dark_face_maps([thick, thin], range_km=1.0e5)
    assert float(alone[48, 82]) > 1e-5
    np.testing.assert_allclose(beside[48, 78:87], alone[48, 78:87], rtol=1e-9)


def test_planetshine_stores_each_law_only_where_it_has_weight(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Many bands of distinct albedos keep arrays on their own pixels, not on the grid."""
    seen: list[list[FeatureResponse]] = []
    original = planetshine_intensity

    def spy(*args: Any, **kwargs: Any) -> Any:
        """Record the responses, then compute the planet's light."""
        seen.append(kwargs['responses'])
        return original(*args, **kwargs)

    monkeypatch.setattr(render_module, 'planetshine_intensity', spy)
    bands = [_band(14.0 + 4.0 * i, 0.1 + 0.05 * i) for i in range(6)]
    _dark_face_maps(bands)
    responses = seen[0]
    assert len(responses) == 6
    assert max(r.pixels.size for r in responses) < 96 * 96 // 2
    assert all(r.pixels.size == r.weight.size for r in responses)


def test_a_moonlet_at_the_planets_shadow_edge_takes_the_pixels_lit_fraction() -> None:
    """A moonlet's light is dimmed by the shadow's share of the pixel, not by the ring's.

    The ring is faint and lies on both sides of the shadow's edge.  Weighing the moonlet
    by the ring's optical depth along the edge leaves 39.854 in total.  The lit fraction
    of the pixels leaves 39.675.
    """
    band = {
        'kind': 'ringlet',
        'tau': 0.3,
        'width_px': 6.0,
        'orbit': {'a_px': 20.0, 'ae_px': 0.0, 'long_peri_deg': 0.0, 'rate_peri_deg_per_day': 0.0},
    }
    moonlet = {'a_px': 20.0, 'lam_deg': 52.0, 'amplitude': 1.0, 'radius_px': 2.5}
    block = ring_system_block(48.0, 48.0, [band], opening_deg_obs=60.0, moonlets=[moonlet])
    planet = RingPlanet(
        name='P',
        shape=Spheroid(equatorial_radius=14.0, polar_radius=14.0),
        surface=SurfaceReflectance.uniform(0.0),
    )
    maps = render_ring_mapping(
        (96, 96),
        block,
        opening_deg_sun=20.0,
        center_v=48.0,
        center_u=48.0,
        node_deg=0.0,
        illumination_angle_deg=90.0,
        phase_angle_deg=60.0,
        planet=planet,
    )
    assert float(maps.intensity.sum()) == pytest.approx(39.675, abs=5e-3)


def test_a_gap_takes_its_depth_once_from_the_material_of_coincident_features() -> None:
    """Two tau 0.5 ringlets under a tau 0.75 gap light an edge pixel as one tau 0.25 ringlet.

    The ringlets and the gap cover the same radii.  The pixel's center lies outside them, and
    its footprint covers half of the ringlets' width.  The gap takes 0.75 once from their
    total depth of 1, so the pixel keeps what tau 0.25 gives.  It does not take 0.75 from each
    ringlet's 0.5 and leave the pixel dark.
    """
    ringlet = dict(_band(34.25, 0.5), tau=0.5)
    gap = dict(ringlet, kind='gap', tau=0.75)
    thin = dict(ringlet, tau=0.25)
    under_gap = _dark_face_maps([ringlet, dict(ringlet), gap])
    alone = _dark_face_maps([thin])
    assert float(alone[48, 90]) > 1e-5
    assert float(under_gap[48, 90]) == pytest.approx(float(alone[48, 90]), rel=1e-6)


def _left(
    covered: list[tuple[float, float, float]], gap: tuple[float, float, float]
) -> list[float]:
    """The share that a unit-footprint gap leaves of each (start, stop, tau) covered part."""
    count = len(covered)
    span = planetshine_module.GapSpan(
        np.array([7]),
        np.array([gap[0]]),
        np.array([gap[1]]),
        np.array([gap[2]]),
        np.array([0.0]),
    )
    return list(
        planetshine_module.left_by_gaps(
            np.full(count, 7),
            np.array([c[0] for c in covered]),
            np.array([c[1] for c in covered]),
            np.array([c[2] * (c[1] - c[0]) for c in covered]),
            np.ones(count),
            [span],
        )
    )


def test_a_gap_over_part_of_two_partly_overlapping_features_takes_it_from_the_material_there() -> (
    None
):
    """Features over [0.05, 0.45] and [0.05, 0.25] keep equal weight under a gap over [0.25, 0.45].

    The gap lies where only the wider feature is, so it takes from that feature alone.  The
    wider one keeps half of its length and the narrower one all of its own, which are the
    same weight.
    """
    wide, narrow = _left([(0.05, 0.45, 1.0), (0.05, 0.25, 1.0)], (0.25, 0.45, 1.0))
    assert wide * 0.4 == pytest.approx(narrow * 0.2, rel=1e-12)
    assert wide == pytest.approx(0.5, rel=1e-12)


def test_a_gap_over_half_of_a_feature_shares_the_part_that_the_other_covers() -> None:
    """A tau 0.5 gap over [0, 0.5] leaves 0.75 of a feature over [0, 1] beside one over [0.5, 1]."""
    whole, half = _left([(0.0, 1.0, 1.0), (0.5, 1.0, 1.0)], (0.0, 0.5, 0.5))
    assert whole == pytest.approx(0.75, rel=1e-12)
    assert half == pytest.approx(1.0, rel=1e-12)


def test_a_plane_gives_up_its_share_of_a_gap_over_each_piece() -> None:
    """A plane that holds half of the depth under a tau 1 gap over [0.2, 0.4] loses half of it.

    The plane carries a tau 1 feature over [0, 0.4] and a tau 2 feature over [0, 0.2].  Another
    plane carries tau 1 over [0.2, 0.4], so the plane's share of the gap is 0.5 there.  The
    wider feature keeps its whole weight over [0, 0.2] and half over [0.2, 0.4], which is 0.75.
    """

    def share(*, r: NDArrayFloatType, lam: NDArrayFloatType) -> NDArrayFloatType:
        """The plane's share: half between the other plane's boundaries, else all."""
        return np.where((r >= 0.2) & (r < 0.4), 0.5, 1.0)

    def edges(lam: NDArrayFloatType) -> list[NDArrayFloatType]:
        """The other plane's boundaries."""
        return [np.full(lam.shape, 0.2), np.full(lam.shape, 0.4)]

    def depth(*, r: NDArrayFloatType, lam: NDArrayFloatType) -> NDArrayFloatType:
        """The plane's optical depth: 3 over [0, 0.2], 1 over [0.2, 0.4]."""
        return np.where(r < 0.2, 3.0, 1.0)

    span = planetshine_module.GapSpan(
        np.array([7]), np.array([0.2]), np.array([0.4]), np.array([1.0]), np.array([0.3])
    )
    left = planetshine_module.left_by_gaps(
        np.full(2, 7),
        np.zeros(2),
        np.array([0.4, 0.2]),
        np.array([0.4, 0.4]),
        np.ones(2),
        [span],
        share=DepthShare(share, edges, depth),
    )
    assert left[0] == pytest.approx(0.75, rel=1e-12)
    assert left[1] == pytest.approx(1.0, rel=1e-12)


def test_a_gap_removes_a_ramp_from_the_depth_that_the_ramp_holds_over_each_piece() -> None:
    """A tau 2 gap removes a ramp that rises from 0 to 1 beside a plane of tau 1.

    At the ramp's midpoint the plane holds 0.5 of the 1.5 under the gap, which is a third, so
    the gap takes 2/3 from a material of 0.5 there, which is all of it.  The ramp's nominal
    material of 1 would leave a third.
    """

    def depth(*, r: NDArrayFloatType, lam: NDArrayFloatType) -> NDArrayFloatType:
        """The ramp's optical depth."""
        return r

    def share(*, r: NDArrayFloatType, lam: NDArrayFloatType) -> NDArrayFloatType:
        """The ramp's share of the depth under the gap."""
        return r / (r + 1.0)

    def edges(lam: NDArrayFloatType) -> list[NDArrayFloatType]:
        """The ramp has no boundary inside the footprint."""
        return []

    span = planetshine_module.GapSpan(
        np.array([7]), np.array([0.0]), np.array([1.0]), np.array([2.0]), np.array([0.3])
    )
    left = planetshine_module.left_by_gaps(
        np.array([7]),
        np.array([0.0]),
        np.array([1.0]),
        np.array([1.0]),
        np.ones(1),
        [span],
        share=DepthShare(share, edges, depth),
    )
    assert left[0] == pytest.approx(0.0, abs=1e-12)


def test_the_share_left_does_not_depend_on_which_entries_share_a_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Entries that overlap one gap and entries that overlap two leave the same shares in any block.

    The share of the gap's depth is 1/(1 + 4 r), so it changes with radius and an extra cut
    would change the answer.  The first pixel is overlapped by one gap and the others by two,
    so a block that holds the first with another pads the first's gaps.
    """

    def depth(*, r: NDArrayFloatType, lam: NDArrayFloatType) -> NDArrayFloatType:
        """A plane of tau 1 everywhere."""
        return np.ones_like(r)

    def share(*, r: NDArrayFloatType, lam: NDArrayFloatType) -> NDArrayFloatType:
        """The plane's share, which falls with radius."""
        return 1.0 / (1.0 + 4.0 * r)

    def edges(lam: NDArrayFloatType) -> list[NDArrayFloatType]:
        """The plane's features have no boundary inside the footprints."""
        return []

    count = 5
    pixels = np.arange(count)
    first = planetshine_module.GapSpan(
        pixels, np.zeros(count), np.full(count, 0.9), np.full(count, 1.0), np.zeros(count)
    )
    second = planetshine_module.GapSpan(
        pixels[1:],
        np.full(count - 1, 0.5),
        np.full(count - 1, 0.8),
        np.full(count - 1, 1.0),
        np.zeros(count - 1),
    )
    arguments = (pixels, np.zeros(count), np.ones(count), np.ones(count), np.ones(count))
    gaps = [first, second]
    whole = planetshine_module.left_by_gaps(*arguments, gaps, share=DepthShare(share, edges, depth))
    real_split = np.array_split
    for size in (1, 2, 3):

        def spy(points: Any, parts: int, size: int = size) -> list[Any]:
            """Split into blocks of the given size."""
            blocks: list[Any] = real_split(points, range(size, len(points), size))
            return blocks

        monkeypatch.setattr(np, 'array_split', spy)
        split = planetshine_module.left_by_gaps(
            *arguments, gaps, share=DepthShare(share, edges, depth)
        )
        assert split.tolist() == whole.tolist()
    monkeypatch.undo()
    alone = planetshine_module.left_by_gaps(
        pixels[:1],
        np.zeros(1),
        np.ones(1),
        np.ones(1),
        np.ones(1),
        [first],
        share=DepthShare(share, edges, depth),
    )
    assert whole[0] == pytest.approx(alone[0], rel=1e-14)


def test_the_blocks_of_entries_are_sized_by_the_gaps_they_compare_with(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Entries that 40 gaps overlap are worked in blocks of at most 5, at the same result.

    The block holds an array of its entries by pieces by gaps, so the 40 gaps and not the one
    material of each pixel bound the block.
    """
    count, gap_count = 12, 40
    pixels = np.arange(count)
    rng = np.random.default_rng(3)
    spans = [
        planetshine_module.GapSpan(
            pixels,
            rng.uniform(0.0, 0.5, count),
            rng.uniform(0.5, 1.0, count),
            rng.uniform(0.1, 0.5, count),
            np.zeros(count),
        )
        for _ in range(gap_count)
    ]
    arguments = (pixels, np.zeros(count), np.ones(count), np.ones(count), np.ones(count), spans)
    whole = planetshine_module.left_by_gaps(*arguments)
    sizes: list[int] = []
    real_split = np.array_split

    def spy(points: Any, parts: int) -> list[Any]:
        """Record the size of each block, then split."""
        blocks: list[Any] = real_split(points, parts)
        sizes.extend(len(block) for block in blocks)
        return blocks

    monkeypatch.setattr(planetshine_module, '_PIECE_WORK', 20_000)
    monkeypatch.setattr(np, 'array_split', spy)
    split = planetshine_module.left_by_gaps(*arguments)
    assert max(sizes) <= 5
    assert split.tolist() == whole.tolist()


def test_gaps_that_reach_no_pixel_leave_every_share_whole() -> None:
    """Pixels that no gap overlaps keep all of their weight, and so do planes without gaps."""
    covered = [(0.0, 1.0, 1.0)]
    assert _left(covered, (2.0, 3.0, 1.0)) == [1.0]
    none = planetshine_module.left_by_gaps(
        np.array([7]), np.array([0.0]), np.array([1.0]), np.array([1.0]), np.ones(1), []
    )
    assert none.tolist() == [1.0]


def test_the_phase_weight_of_a_sharp_law_is_its_closed_form_at_the_elements_angle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A law of g = 0.995 viewed from behind the planet is not interpolated from a table.

    The camera lies on the far side of the ring point from the planet, so the elements' phase
    angles are within 0.6 degrees of 180 degrees, where the law's forward peak is 0.3 degrees
    wide.  The weight at every element equals the closed form.
    """
    g = 0.995
    seen: list[tuple[NDArray[np.float64], NDArray[np.float64]]] = []

    def spy(feature: RingFeatureEntry, angle: NDArray[np.float64]) -> NDArray[np.float64]:
        """Record the angles and the weights, then return the weights."""
        weight = feature_phase(feature, angle)
        seen.append((angle, weight))
        return weight

    monkeypatch.setattr('spindoctor.sim.render.rings.planetshine.feature_phase', spy)
    assert (
        _intensity(100.0, RingSun(x=1.0, y=0.0, z=0.0), phase_g=g, camera=(1.0e6, 0.0, 0.0)) > 0.0
    )
    angle, weight = seen[0]
    near = np.abs(np.pi - angle) < np.radians(0.1)
    assert bool(np.any(near))
    closed = (1.0 - g * g) / (1.0 + g * g + 2.0 * g * np.cos(angle)) ** 1.5
    assert np.allclose(weight[near], closed[near], rtol=1e-9, atol=0.0)
