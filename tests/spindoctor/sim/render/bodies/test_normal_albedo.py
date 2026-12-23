"""A body's normal albedo: how bright its surface is, and how the validator reads it.

The surface renders as the normal albedo times the photometric law, which is 1 where
the surface is lit and viewed head-on at zero phase.  The key scales an ellipsoid and
a mesh body alike, leaves a haze layer's glow alone, and refuses a value that is not
positive and one that is not finite.  A body named in the albedo table that leaves the key
out takes the value derived from its published row, and a stated value overrides the row.
"""

import pickle
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tests.packaged_sections import NavConfigWith
from tests.spindoctor.sim.scenes import disc_body, frame_scene, lit_body

from spindoctor.config import DEFAULT_CONFIG
from spindoctor.config.sections_models import AlbedoMinnaertCurve, AlbedoPhaseCurve
from spindoctor.sim.render.bodies import render as render_module
from spindoctor.sim.render.bodies.ellipsoid import EllipsoidBodySpec
from spindoctor.sim.render.bodies.mesh import _mesh_disc_mean
from spindoctor.sim.render.bodies.photometry import (
    SCALED_DISC_MEAN_ANTI_ALIASING,
    body_law,
    effective_normal_albedo,
    shade_surface,
    table_normal_albedo,
)
from spindoctor.sim.render.bodies.render import (
    _smooth_disc_mean,
    clear_ellipsoid_shape_caches,
    ellipsoid_body_disc_mean,
    ellipsoid_disc_mean,
    render_single_body,
)
from spindoctor.sim.render.driver import clear_render_caches, render_scene
from spindoctor.sim.render.stages import RenderGrid
from spindoctor.sim.scene import rules_body
from spindoctor.sim.scene.errors import SimSceneValidationError, UnmeasuredDiscError
from spindoctor.sim.scene.fields import body_albedo_row, body_minnaert_curve
from spindoctor.sim.scene.io import save_sim_scene
from spindoctor.sim.scene.truth_body import (
    DEFAULT_MINNAERT_K,
    DEFAULT_PHOTOMETRIC_LAW,
    PHOTOMETRIC_LAWS,
)
from spindoctor.sim.scene.validate import validate_scene, validate_sim_params
from spindoctor.sim.shared import albedo
from spindoctor.sim.shared.albedo import (
    UnmeasuredPhaseError,
    derive_geometric_albedo,
    derive_normal_albedo,
    minnaert_curve_albedo,
    phase_curve_disc_reflectance,
    zero_phase_disc_mean,
)
from spindoctor.sim.shared.body_view import BodyView
from spindoctor.support.types import NDArrayFloatType

_SIZE = 64


def _ellipsoid(**keys: Any) -> dict[str, Any]:
    """The geometry of a sphere 40 px across, centered in the frame."""
    return disc_body(32.0, 32.0, 20.0, **keys)


def _mesh(**keys: Any) -> dict[str, Any]:
    """The geometry of a lumpy mesh body 40 px across."""
    return _ellipsoid(shape_model='polyhedral_mesh', mesh_lumpiness=0.3, **keys)


def _hazy(**keys: Any) -> dict[str, Any]:
    """A sphere with a haze layer whose glow reaches past the limb."""
    return _ellipsoid(atmosphere={'scale_height_px': 2.0, 'tau_ref': 0.5}, **keys)


def _drawn(
    body: dict[str, Any],
    *,
    illumination: float = 40.0,
    phase: float = 30.0,
    filter_name: str | None = None,
) -> tuple[NDArrayFloatType, dict[str, Any]]:
    """The body drawn alone into a black frame, with the body's render info.

    The light defaults to 40 deg illumination angle and 30 deg phase angle, and the scene
    has no filter table.
    """
    clear_ellipsoid_shape_caches()
    image = np.zeros((_SIZE, _SIZE))
    _mask, info = render_single_body(
        image,
        lit_body(
            body,
            illumination_angle=illumination,
            phase_angle=phase,
            filter_name=filter_name,
        ),
        0.0,
        shift_u=0.0,
        body_streams_seed=7,
        grid=RenderGrid(image.shape),
    )
    return image, info


def _drawn_in(
    body: dict[str, Any], *, size: int, illumination: float, phase: float
) -> NDArrayFloatType:
    """The body drawn alone into a black square frame of a given size."""
    clear_ellipsoid_shape_caches()
    image = np.zeros((size, size))
    render_single_body(
        image,
        lit_body(body, illumination_angle=illumination, phase_angle=phase),
        0.0,
        shift_u=0.0,
        body_streams_seed=7,
        grid=RenderGrid(image.shape),
    )
    return image


def _refusal(value: Any) -> str:
    """The validator's message for a body whose normal albedo is ``value``."""
    scene = frame_scene(size=_SIZE, bodies=[_ellipsoid(normal_albedo=value)])
    with pytest.raises(SimSceneValidationError) as caught:
        validate_sim_params(scene, source='albedo')
    return str(caught.value)


@pytest.mark.parametrize(
    ('value', 'message'),
    [(0.0, 'expected a positive number'), (float('inf'), 'expected a finite number')],
    ids=['zero', 'infinite'],
)
def test_a_normal_albedo_that_is_not_a_positive_finite_number_is_refused(
    value: float, message: str
) -> None:
    """Zero and infinity are refused, each with its own reason."""
    assert f'bodies[0].normal_albedo: {message}' in _refusal(value)


def test_leaving_the_key_out_draws_the_law_itself() -> None:
    """A body without the key draws the law's own value, 1 at zero phase, at its center.

    At zero phase the default lunar-Lambert law is Lommel-Seeliger's, 1 everywhere on
    the disc, so the center pixel reads exactly the law.
    """
    body = disc_body(32.5, 32.5, 20.0)
    image, _ = _drawn(body, illumination=0.0, phase=0.0)
    assert image[32, 32] == pytest.approx(1.0, rel=1e-12)


def test_leaving_the_key_out_draws_a_white_surface() -> None:
    """A body without the key draws exactly as one whose normal albedo is 1."""
    absent, _ = _drawn(_ellipsoid())
    white, _ = _drawn(_ellipsoid(normal_albedo=1.0))
    np.testing.assert_array_equal(absent, white)


@pytest.mark.parametrize('body', [_ellipsoid, _mesh], ids=['ellipsoid', 'mesh'])
def test_the_normal_albedo_scales_the_surface(body: Any) -> None:
    """A normal albedo of 0.4 draws every pixel at 0.4 times its white brightness."""
    white, _ = _drawn(body())
    dark, _ = _drawn(body(normal_albedo=0.4))
    np.testing.assert_allclose(dark, 0.4 * white, rtol=1e-12, atol=0.0)


def test_the_haze_glow_keeps_its_brightness() -> None:
    """A darker surface leaves the glow of the haze above the limb as it was."""
    _, white = _drawn(_hazy())
    _, dark = _drawn(_hazy(normal_albedo=0.4))
    np.testing.assert_array_equal(dark['halo'].emission, white['halo'].emission)


def test_a_normal_albedo_above_one_brightens_the_surface() -> None:
    """A normal albedo of 1.5 draws every pixel at 1.5 times its white brightness."""
    white, _ = _drawn(_ellipsoid())
    bright, _ = _drawn(_ellipsoid(normal_albedo=1.5))
    np.testing.assert_allclose(bright, 1.5 * white, rtol=1e-12, atol=0.0)


def test_a_lambert_disc_has_a_zero_phase_mean_of_two_thirds() -> None:
    """The mean of mu over the projected disc is 2/3, the hand value of 2 * integral(mu^2)."""
    assert zero_phase_disc_mean('lambert') == pytest.approx(2.0 / 3.0, rel=1e-12)


def test_a_lommel_seeliger_disc_has_a_zero_phase_mean_of_one() -> None:
    """The Lommel-Seeliger law is 1 everywhere at zero phase, which gives a mean of 1."""
    assert zero_phase_disc_mean('lommel_seeliger') == pytest.approx(1.0, rel=1e-12)


def test_a_geometric_albedo_under_lambert_derives_one_and_a_half_times_larger() -> None:
    """A geometric albedo of 0.4 under Lambert derives to a normal albedo of 0.6."""
    assert derive_normal_albedo('geometric_albedo', 0.4, law='lambert') == pytest.approx(
        0.6, rel=1e-12
    )


def test_a_geometric_albedo_under_the_default_law_derives_unchanged() -> None:
    """The default lunar-Lambert law is Lommel-Seeliger at zero phase, which has a mean of 1."""
    assert derive_normal_albedo('geometric_albedo', 0.95) == pytest.approx(0.95, rel=1e-12)


def test_a_normal_albedo_derives_as_published() -> None:
    """A published normal albedo is returned as it is, whatever the law."""
    assert derive_normal_albedo('normal_albedo', 0.3, law='lambert') == 0.3


def test_a_lambert_disc_drawn_with_the_derived_albedo_has_the_published_geometric_albedo() -> None:
    """The drawn disc's mean at zero phase over a Lambert disc of the same size is the row."""
    derived = derive_normal_albedo('geometric_albedo', 0.4, law='lambert')
    image, _ = _drawn(
        _ellipsoid(photometric_law='lambert', normal_albedo=derived), illumination=0.0, phase=0.0
    )
    assert image.sum() / (np.pi * 20.0**2) == pytest.approx(0.4, rel=0.02)


def test_a_body_named_in_the_albedo_table_takes_its_derived_albedo() -> None:
    """A body named PHOEBE, a row without a phase curve, draws as one stating the derived albedo."""
    named, _ = _drawn(_ellipsoid(name='PHOEBE'))
    stated, _ = _drawn(_ellipsoid(normal_albedo=0.0856))
    np.testing.assert_allclose(named, stated, rtol=1e-12, atol=0.0)


def test_a_smooth_mesh_named_in_the_albedo_table_has_the_published_zero_phase_mean() -> None:
    """A smooth mesh named PHOEBE, a row without a phase curve, draws at the table's 0.0856."""
    image, _ = _drawn(
        _ellipsoid(name='PHOEBE', shape_model='polyhedral_mesh', mesh_lumpiness=0.0),
        illumination=0.0,
        phase=0.0,
    )
    assert image.sum() / (np.pi * 20.0**2) == pytest.approx(0.0856, rel=0.03)


def test_the_table_name_is_read_without_regard_to_case() -> None:
    """A body named rhea takes the same row as one named RHEA, phase curve included."""
    lower, _ = _drawn(_ellipsoid(name='rhea'))
    upper, _ = _drawn(_ellipsoid(name='RHEA'))
    np.testing.assert_array_equal(lower, upper)


def test_a_stated_normal_albedo_of_one_overrides_the_table() -> None:
    """A body named RHEA that states 1.0 draws white."""
    stated, _ = _drawn(_ellipsoid(name='RHEA', normal_albedo=1.0))
    white, _ = _drawn(_ellipsoid())
    np.testing.assert_array_equal(stated, white)


def test_a_body_with_no_row_draws_white() -> None:
    """A body named DAPHNIS is not a row of the table and draws as an unnamed one."""
    named, _ = _drawn(_ellipsoid(name='DAPHNIS'))
    white, _ = _drawn(_ellipsoid())
    np.testing.assert_array_equal(named, white)


#: The small moons added by issue 1683, with the published geometric albedo of each row.
_SMALL_MOON_ROWS = {
    'EPIMETHEUS': 0.73,
    'PAN': 0.86,
    'ATLAS': 0.82,
    'PROMETHEUS': 1.05,
    'CALYPSO': 1.34,
    'CALLIRRHOE': 0.052,
}


@pytest.mark.parametrize('name', list(_SMALL_MOON_ROWS))
def test_a_small_moon_row_is_a_geometric_albedo(name: str) -> None:
    """Each small-moon row is a geometric albedo."""
    row = body_albedo_row(name)
    assert row is not None
    assert row.quantity == 'geometric_albedo'


@pytest.mark.parametrize(('name', 'value'), list(_SMALL_MOON_ROWS.items()))
def test_a_small_moon_row_holds_the_published_value(name: str, value: float) -> None:
    """Each small-moon row holds the value its source gives."""
    row = body_albedo_row(name)
    assert row is not None
    assert row.value == value


@pytest.mark.parametrize('name', list(_SMALL_MOON_ROWS))
def test_a_small_moon_row_has_one_albedo_at_every_phase(name: str) -> None:
    """Each small-moon row carries no phase curve and no Minnaert curve."""
    row = body_albedo_row(name)
    assert row is not None
    assert row.phase_curve is None
    assert row.minnaert_curves is None


@pytest.mark.parametrize('name', list(_SMALL_MOON_ROWS))
def test_a_small_moon_row_names_its_source(name: str) -> None:
    """Each small-moon row cites a source document."""
    row = body_albedo_row(name)
    assert row is not None
    assert row.source


@pytest.mark.parametrize('name', ['PAN', 'ATLAS', 'PROMETHEUS', 'CALYPSO', 'EPIMETHEUS'])
def test_a_quoted_small_moon_row_says_its_primary_source_was_not_read(name: str) -> None:
    """A row that a secondary source quotes states that its primary source was not read."""
    row = body_albedo_row(name)
    assert row is not None
    assert 'not read' in row.source


@pytest.mark.parametrize(('name', 'value'), list(_SMALL_MOON_ROWS.items()))
def test_a_small_moon_named_in_the_table_draws_its_derived_albedo(name: str, value: float) -> None:
    """A body named for a small-moon row draws as one stating the derived albedo."""
    named, _ = _drawn(_ellipsoid(name=name))
    stated, _ = _drawn(_ellipsoid(normal_albedo=derive_normal_albedo('geometric_albedo', value)))
    np.testing.assert_allclose(named, stated, rtol=1e-12, atol=0.0)


def test_iapetus_is_not_a_row() -> None:
    """Iapetus has no row, since no source read gives a value for either hemisphere."""
    assert body_albedo_row('IAPETUS') is None


def _rhea_curve() -> AlbedoPhaseCurve:
    """The albedo table's phase curve for RHEA."""
    row = body_albedo_row('RHEA')
    assert row is not None
    assert row.phase_curve is not None
    return row.phase_curve


def _disc_reflectance(body: dict[str, Any], *, phase: float) -> float:
    """The mean I/F of the drawn body over its projected disc."""
    image, _ = _drawn(body, illumination=0.0, phase=phase)
    return float(image.sum() / (np.pi * 20.0**2))


@pytest.mark.parametrize('phase', [10.0, 30.0, 90.0], ids=['10deg', '30deg', '90deg'])
def test_a_moon_with_a_phase_curve_draws_the_curve_disc_reflectance(phase: float) -> None:
    """The drawn RHEA disc has the curve's disc-integrated reflectance at the scene's phase."""
    curve = _rhea_curve()
    expected = phase_curve_disc_reflectance(curve, np.radians(phase))
    assert _disc_reflectance(_ellipsoid(name='RHEA'), phase=phase) == pytest.approx(
        expected, rel=0.02
    )


def test_a_phase_below_the_fitted_range_holds_the_value_at_its_lower_end() -> None:
    """A scene at 3 degrees draws RHEA at the curve's value at 10 degrees, the range's end."""
    low = _disc_reflectance(_ellipsoid(name='RHEA'), phase=3.0)
    edge = _disc_reflectance(_ellipsoid(name='RHEA'), phase=10.0)
    assert low == pytest.approx(edge, rel=0.02)


def test_a_phase_above_the_fitted_range_holds_the_value_at_its_upper_end() -> None:
    """The curve's disc reflectance at 150 degrees is its value at 120 degrees, the range's end."""
    curve = _rhea_curve()
    held = phase_curve_disc_reflectance(curve, np.radians(150.0))
    assert held == pytest.approx(phase_curve_disc_reflectance(curve, np.radians(120.0)), rel=1e-12)


def test_a_flat_phase_curve_gives_its_constant_at_zero_phase() -> None:
    """A curve of 0.5 at every phase has a disc reflectance of 0.5 at zero phase.

    The Akimov disk function is 1 everywhere on the disc at zero phase, so the disc mean is
    the phase function alone.
    """
    curve = replace(_rhea_curve(), a0=0.5, a1=0.0, a2=0.0, phase_min_deg=0.0)
    assert phase_curve_disc_reflectance(curve, 0.0) == pytest.approx(0.5, rel=1e-12)


@pytest.mark.parametrize('phase', [179.999, 180.0], ids=['179.999deg', '180deg'])
def test_a_moon_with_a_phase_curve_drawn_fully_backlit_is_dark(phase: float) -> None:
    """RHEA at a phase of 180 degrees draws a dark disc and does not divide by zero."""
    image, _ = _drawn(_ellipsoid(name='RHEA'), illumination=0.0, phase=phase)
    assert not image.any()


def test_a_phase_curve_ending_at_180_degrees_has_no_disc_reflectance_there() -> None:
    """The Akimov disc mean at a phase of 180 degrees is 0, not a division by zero."""
    curve = replace(_rhea_curve(), a0=0.5, a1=0.0, a2=0.0, phase_max_deg=180.0)
    assert phase_curve_disc_reflectance(curve, np.pi) == 0.0


def test_a_triaxial_moon_draws_the_curve_disc_reflectance() -> None:
    """A 20 by 10 by 20 RHEA at 120 degrees of phase and 90 of illumination has the curve's mean."""
    body = _ellipsoid(name='RHEA', semi_b_px=10.0)
    image, _ = _drawn(body, illumination=90.0, phase=120.0)
    expected = phase_curve_disc_reflectance(_rhea_curve(), np.radians(120.0))
    assert float(image.sum() / (np.pi * 20.0 * 10.0)) == pytest.approx(expected, rel=0.02)


def test_a_mesh_moon_draws_the_curve_disc_reflectance() -> None:
    """A lumpy mesh RHEA has the curve's mean I/F over its own covered area."""
    image, info = _drawn(_mesh(name='RHEA'), illumination=0.0, phase=30.0)
    expected = phase_curve_disc_reflectance(_rhea_curve(), np.radians(30.0))
    area = float(info['coverage'].coverage.sum())
    assert float(image.sum() / area) == pytest.approx(expected, rel=0.05)


def test_a_mesh_moon_seen_face_on_draws_the_curve_disc_reflectance() -> None:
    """A mesh RHEA 20 by 20 by 1 px, point sampled, at 120 degrees has the curve's mean.

    The normalizing drawing is sized from the outline the pose casts, which is as wide as
    the other two axes, so it is sampled as the render samples the body.
    """
    body = _mesh(name='RHEA', semi_c_px=1.0, anti_aliasing=0.0)
    image, info = _drawn(body, illumination=0.0, phase=120.0)
    expected = phase_curve_disc_reflectance(_rhea_curve(), np.radians(120.0))
    area = float(info['coverage'].coverage.sum())
    assert float(image.sum() / area) == pytest.approx(expected, rel=0.05)


def test_a_moon_with_limb_relief_draws_the_curve_disc_reflectance() -> None:
    """A 20 px RHEA with limb relief at 120 degrees has the curve's mean over its coverage."""
    body = _ellipsoid(name='RHEA', limb_relief_rms=0.03, limb_relief_corr_deg=5.0)
    image, info = _drawn(body, illumination=0.0, phase=120.0)
    expected = phase_curve_disc_reflectance(_rhea_curve(), np.radians(120.0))
    area = float(info['coverage'].coverage.sum())
    assert float(image.sum() / area) == pytest.approx(expected, rel=0.05)


def test_clearing_the_render_caches_drops_the_disc_means() -> None:
    """A phase-curve ellipsoid and mesh each cache a disc mean, and the clearing drops both."""
    _drawn(_mesh(name='RHEA'), illumination=0.0, phase=30.0)
    _drawn(_ellipsoid(name='RHEA'), illumination=0.0, phase=30.0)
    assert _smooth_disc_mean.cache_info().currsize > 0
    assert _mesh_disc_mean.cache_info().currsize > 0
    clear_render_caches()
    assert _smooth_disc_mean.cache_info().currsize == 0
    assert _mesh_disc_mean.cache_info().currsize == 0


def test_a_mesh_moon_has_the_same_brightness_in_a_frame_that_crops_it() -> None:
    """A 90 px mesh RHEA at 60 degrees of phase has one center brightness in two frames."""
    centers = []
    for size in (64, 256):
        body = disc_body(
            size / 2.0,
            size / 2.0,
            90.0,
            name='RHEA',
            shape_model='polyhedral_mesh',
            mesh_lumpiness=0.3,
        )
        image = _drawn_in(body, size=size, illumination=0.0, phase=60.0)
        centers.append(image[size // 2, size // 2])
    assert centers[0] == pytest.approx(centers[1], rel=1e-3)


@pytest.mark.parametrize('shading', ['flat', 'gouraud'])
def test_a_mesh_moon_drawn_fully_backlit_is_not_amplified(shading: str) -> None:
    """RHEA at 180 degrees of phase draws at most the faint leak of the shading itself."""
    image, _ = _drawn(_mesh(name='RHEA', shading=shading), illumination=0.0, phase=180.0)
    assert float(image.max()) < 0.05


def test_a_thin_crescent_on_a_finer_render_grid_draws_the_curve_disc_reflectance() -> None:
    """A 20 px RHEA crescent at 175 degrees of phase on a factor-2 grid has the curve's mean."""
    clear_ellipsoid_shape_caches()
    image = np.zeros((2 * _SIZE, 2 * _SIZE))
    body = disc_body(64.0, 64.0, 20.0, name='RHEA', semi_b_px=19.8)
    render_single_body(
        image,
        lit_body(body, illumination_angle=0.0, phase_angle=175.0),
        0.0,
        shift_u=0.0,
        body_streams_seed=7,
        grid=RenderGrid((_SIZE, _SIZE), factor=2),
    )
    expected = phase_curve_disc_reflectance(_rhea_curve(), np.radians(175.0))
    assert float(image.sum() / (np.pi * 20.0 * 19.8)) == pytest.approx(expected, rel=0.05)


def _drawn_on_finer_grid(body: dict[str, Any], *, size: int, factor: int, phase: float) -> float:
    """The mean I/F of a sphere's disc drawn alone on a grid ``factor`` times finer.

    The body's lengths and center are in detector pixels, in a square frame of ``size``.
    """
    clear_ellipsoid_shape_caches()
    image = np.zeros((size * factor, size * factor))
    on_grid = {
        key: value * factor if key.startswith(('center_', 'semi_')) else value
        for key, value in body.items()
    }
    render_single_body(
        image,
        lit_body(on_grid, illumination_angle=0.0, phase_angle=phase),
        0.0,
        shift_u=0.0,
        body_streams_seed=7,
        grid=RenderGrid((size, size), factor=factor),
    )
    return float(image.sum() / factor**2 / (np.pi * body['semi_a_px'] ** 2))


def test_a_small_moon_with_a_phase_curve_renders_on_its_fine_grid() -> None:
    """A 4 px ENCELADUS with a phase curve renders through a whole scene.

    A smoke test of the scene path for a body small enough to take a fine grid of its own.
    The disc mean the curve gives is checked by the tests that draw the body directly.
    """
    scene = frame_scene(
        size=128,
        bodies=[disc_body(64.0, 64.0, 4.0, name='ENCELADUS', range_km=1.05e7)],
        sun={'illumination_angle': 20.0, 'phase_angle': 35.0},
    )
    image, _ = render_scene(scene)
    assert float(image.max()) > 0.0


def test_a_thin_crescent_on_an_odd_frame_draws_the_curve_disc_reflectance() -> None:
    """An unsmoothed RHEA crescent in a 65 px frame samples its limb as the mean does."""
    body = disc_body(32.5, 32.5, 20.0, name='RHEA', anti_aliasing=0.0)
    image = _drawn_in(body, size=65, illumination=0.0, phase=170.0)
    expected = phase_curve_disc_reflectance(_rhea_curve(), np.radians(170.0))
    assert float(image.sum() / (np.pi * 20.0**2)) == pytest.approx(expected, rel=0.05)


def test_a_stated_normal_albedo_overrides_the_phase_curve() -> None:
    """A body named RHEA that states 0.5 draws as an unnamed body stating 0.5."""
    stated, _ = _drawn(_ellipsoid(name='RHEA', normal_albedo=0.5))
    unnamed, _ = _drawn(_ellipsoid(normal_albedo=0.5))
    np.testing.assert_array_equal(stated, unnamed)


def test_a_moon_with_a_phase_curve_darkens_with_phase() -> None:
    """The disc reflectance of RHEA falls from 20 to 60 degrees, as the curve does."""
    near = _disc_reflectance(_ellipsoid(name='RHEA'), phase=20.0)
    far = _disc_reflectance(_ellipsoid(name='RHEA'), phase=60.0)
    assert far < near


def test_janus_curve_is_the_mimas_curve_scaled_to_the_janus_albedo() -> None:
    """JANUS's curve at 30 degrees is MIMAS's times the ratio of the two geometric albedos."""
    janus = body_albedo_row('JANUS')
    mimas = body_albedo_row('MIMAS')
    assert janus is not None
    assert mimas is not None
    assert janus.phase_curve is not None
    assert mimas.phase_curve is not None
    phase = np.radians(30.0)
    ratio = phase_curve_disc_reflectance(janus.phase_curve, phase) / phase_curve_disc_reflectance(
        mimas.phase_curve, phase
    )
    assert ratio == pytest.approx(janus.value / mimas.value, rel=1e-4)


def test_hyperion_curve_is_the_rhea_curve_scaled_to_the_hyperion_albedo() -> None:
    """HYPERION's curve at 118 degrees is RHEA's times the ratio of the two geometric albedos."""
    hyperion = body_albedo_row('HYPERION')
    rhea = body_albedo_row('RHEA')
    assert hyperion is not None
    assert rhea is not None
    assert hyperion.phase_curve is not None
    assert rhea.phase_curve is not None
    phase = np.radians(118.0)
    ratio = phase_curve_disc_reflectance(
        hyperion.phase_curve, phase
    ) / phase_curve_disc_reflectance(rhea.phase_curve, phase)
    assert ratio == pytest.approx(hyperion.value / rhea.value, rel=1e-4)


def test_an_unknown_albedo_quantity_is_refused() -> None:
    """A quantity other than the geometric and normal albedo raises with its name."""
    with pytest.raises(ValueError, match="unknown albedo quantity 'bond_albedo'"):
        derive_normal_albedo('bond_albedo', 0.3)


def test_a_normal_albedo_under_lambert_derives_two_thirds_as_large_a_geometric_albedo() -> None:
    """A normal albedo of 0.9 under Lambert derives to a geometric albedo of 0.6."""
    assert derive_geometric_albedo('normal_albedo', 0.9, law='lambert') == pytest.approx(
        0.6, rel=1e-12
    )


def test_a_geometric_albedo_derives_as_published_for_the_geometric_albedo() -> None:
    """A published geometric albedo is returned as it is, whatever the law."""
    assert derive_geometric_albedo('geometric_albedo', 0.3, law='lambert') == 0.3


def test_an_unknown_quantity_is_refused_for_the_geometric_albedo() -> None:
    """A quantity other than the geometric and normal albedo raises with its name."""
    with pytest.raises(ValueError, match="unknown albedo quantity 'bond_albedo'"):
        derive_geometric_albedo('bond_albedo', 0.3)


def test_an_unknown_law_is_refused_by_the_disc_mean() -> None:
    """A law that is not one of the four raises with its name."""
    with pytest.raises(ValueError, match="unknown photometric law 'hapke'"):
        zero_phase_disc_mean('hapke')


@pytest.mark.parametrize('law', sorted(PHOTOMETRIC_LAWS))
def test_the_disc_mean_matches_the_renderers_law_at_zero_phase(law: str) -> None:
    """The mean over the disc equals the quadrature of the renderer's own shading."""
    nodes, weights = np.polynomial.legendre.leggauss(256)
    mu = 0.5 * (nodes + 1.0)
    shaded = shade_surface(mu, mu, law=law, minnaert_k=0.3)
    expected = float(np.sum(0.5 * weights * 2.0 * mu * shaded))
    assert zero_phase_disc_mean(law, minnaert_k=0.3) == pytest.approx(expected, rel=1e-12)


def test_repeated_disc_means_build_the_quadrature_once() -> None:
    """Many lookups, across Minnaert exponents, build the Gauss-Legendre rule once."""
    albedo._disc_quadrature.cache_clear()
    for k in (0.3, 0.4, 0.3, 0.5):
        zero_phase_disc_mean('minnaert', minnaert_k=k)
        zero_phase_disc_mean('lambert')
    assert albedo._disc_quadrature.cache_info().misses == 1


def test_repeated_phase_curve_means_integrate_the_disc_once() -> None:
    """The same phase asked for again takes its Akimov disc mean from the cache."""
    albedo._akimov_disc_mean.cache_clear()
    curve = _rhea_curve()
    for _ in range(3):
        phase_curve_disc_reflectance(curve, np.radians(60.0))
    assert albedo._akimov_disc_mean.cache_info().misses == 1


def test_the_default_law_disc_mean_skips_the_quadrature() -> None:
    """The lunar-Lambert mean is exactly 1 and needs no quadrature rule."""
    albedo._disc_quadrature.cache_clear()
    assert zero_phase_disc_mean('lunar_lambert') == 1.0
    assert albedo._disc_quadrature.cache_info().misses == 0


def test_the_shared_defaults_equal_the_scene_defaults() -> None:
    """The law and the Minnaert exponent a conversion defaults to are the scene's."""
    assert albedo.DEFAULT_PHOTOMETRIC_LAW == DEFAULT_PHOTOMETRIC_LAW
    assert albedo.DEFAULT_MINNAERT_K == DEFAULT_MINNAERT_K


def test_a_large_sphere_is_normalized_from_a_smaller_drawing() -> None:
    """A 300 px RHEA is drawn at 256 px for its mean and has the closed form of a sphere."""
    lit = lit_body(
        disc_body(320.0, 320.0, 300.0, name='RHEA', limb_roughness_rms=0.0),
        illumination_angle=0.0,
        phase_angle=60.0,
    )
    drawn = effective_normal_albedo(
        lit,
        phase_angle=np.radians(60.0),
        filter_name=None,
        disc_mean=lambda: ellipsoid_body_disc_mean(lit, grid=RenderGrid((640, 640))),
    )
    assert drawn == pytest.approx(
        effective_normal_albedo(lit, phase_angle=np.radians(60.0), filter_name=None), rel=0.01
    )


def test_an_interactive_disc_mean_matches_the_full_drawing() -> None:
    """An interactive caller gets the full drawing's mean of a 180 px RHEA."""
    lit = lit_body(
        disc_body(320.0, 320.0, 180.0, name='RHEA', limb_roughness_rms=0.0),
        illumination_angle=0.0,
        phase_angle=60.0,
    )
    grid = RenderGrid((640, 640))
    assert ellipsoid_body_disc_mean(lit, grid=grid, interactive=True) == pytest.approx(
        ellipsoid_body_disc_mean(lit, grid=grid), rel=0.01
    )


def test_a_body_reaching_exactly_the_reduced_size_is_drawn_with_the_reduced_sampling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 256 px body with the default supersampling exceeds the budget and is drawn coarser."""
    seen: list[float] = []

    def record(spec: Any, roughness_rms: float, center_offset: Any, grid_factor: int) -> float:
        seen.append(spec.anti_aliasing)
        return 0.5

    monkeypatch.setattr(render_module, '_smooth_disc_mean', record)
    lit = lit_body(
        disc_body(320.0, 320.0, 256.0, name='RHEA', limb_roughness_rms=0.0),
        illumination_angle=0.0,
        phase_angle=60.0,
    )
    ellipsoid_body_disc_mean(lit, grid=RenderGrid((640, 640)))
    assert seen == [SCALED_DISC_MEAN_ANTI_ALIASING]


def test_a_disc_drawn_with_no_light_falls_back_to_the_table_albedo() -> None:
    """A 20 px RHEA whose crescent is thinner than a pixel draws with the table's albedo."""
    keys = {'name': 'RHEA', 'anti_aliasing': 0.0, 'limb_roughness_rms': 0.0}
    lit = lit_body(_ellipsoid(**keys), illumination_angle=0.0, phase_angle=179.0)
    grid = RenderGrid((_SIZE, _SIZE))
    assert ellipsoid_body_disc_mean(lit, grid=grid) == 0.0
    table_albedo = table_normal_albedo(lit, filter_name=None)
    assert table_albedo is not None
    drawn, _ = _drawn(_ellipsoid(**keys), illumination=0.0, phase=179.0)
    stated, _ = _drawn(
        _ellipsoid(normal_albedo=table_albedo, **keys), illumination=0.0, phase=179.0
    )
    assert np.array_equal(drawn, stated)


def test_the_disc_mean_is_that_of_a_distant_observer() -> None:
    """A camera four radii from the body gives the disc mean of a distant observer."""
    spec = EllipsoidBodySpec(
        40.0, 40.0, 40.0, phase_angle=np.radians(60.0), photometric_law='lambert'
    )
    assert ellipsoid_disc_mean(replace(spec, view=BodyView(160.0))) == ellipsoid_disc_mean(spec)


_GREEN = 'CL1+GRN'
_MEASURED_FILTERS = ['CL1+GRN', 'CL1+CL2', 'CL1+BL1']


def _saturn_curve(filter_name: str = _GREEN) -> AlbedoMinnaertCurve:
    """The albedo table's measured Minnaert curve for SATURN in a filter."""
    row = body_albedo_row('SATURN')
    assert row is not None
    assert row.minnaert_curves is not None
    return row.minnaert_curves[filter_name]


def _curve_albedo(phase: float, filter_name: str = _GREEN) -> float:
    """Saturn's curve coefficient at a phase in degrees."""
    return minnaert_curve_albedo(_saturn_curve(filter_name), np.radians(phase), name='SATURN')


def test_a_curve_gives_a_bin_value_at_the_bin_center() -> None:
    """Each bin's coefficient is the curve's value at the bin's center."""
    for item in _saturn_curve().bins:
        center = 0.5 * (item.phase_min_deg + item.phase_max_deg)
        assert _curve_albedo(center) == pytest.approx(item.normal_albedo, rel=1e-12)


def test_a_curve_interpolates_linearly_between_bin_centers() -> None:
    """Midway between two centers the coefficient is the mean of the two bins' values."""
    first, second = _saturn_curve().bins[3:5]
    centers = [0.5 * (item.phase_min_deg + item.phase_max_deg) for item in (first, second)]
    midway = 0.5 * sum(centers)
    expected = 0.5 * (first.normal_albedo + second.normal_albedo)
    assert _curve_albedo(midway) == pytest.approx(expected, rel=1e-12)


def test_a_curve_holds_the_first_bin_value_between_the_measured_start_and_its_center() -> None:
    """The frames of the first bin begin at its measured minimum, so its value holds there."""
    curve = _saturn_curve()
    assert _curve_albedo(curve.measured_phase_min_deg) == curve.bins[0].normal_albedo


def test_a_curve_holds_the_last_bin_value_between_its_center_and_the_measured_end() -> None:
    """The frames of the last bin end at the measured maximum, so its value holds there."""
    curve = _saturn_curve()
    assert _curve_albedo(curve.measured_phase_max_deg) == curve.bins[-1].normal_albedo


@pytest.mark.parametrize('phase', [0.0, 2.0, 170.0, 180.0], ids=['zero', 'two', 'high', 'back'])
def test_a_phase_outside_the_measured_range_is_refused_with_the_range(phase: float) -> None:
    """The refusal names the phase and the measured range, and no value is held."""
    curve = _saturn_curve()
    low, high = curve.measured_phase_min_deg, curve.measured_phase_max_deg
    with pytest.raises(UnmeasuredPhaseError) as caught:
        _curve_albedo(phase)
    assert f'phase of {phase:g} degrees' in str(caught.value)
    assert f'cover {low:g} to {high:g} degrees' in str(caught.value)


def test_a_measured_end_is_inside_the_range_after_the_trip_through_radians() -> None:
    """A curve whose range starts at 7.5 deg gives a value at 7.5 deg, which radians round below."""
    curve = replace(_saturn_curve(), measured_phase_min_deg=7.5)
    albedo = minnaert_curve_albedo(curve, float(np.radians(7.5)), name='SATURN')
    assert albedo == pytest.approx(curve.bins[0].normal_albedo)


def test_a_body_named_saturn_draws_the_measured_minnaert_law() -> None:
    """A body named SATURN draws as one stating the law, the exponent, and the coefficient."""
    curve = _saturn_curve()
    named, _ = _drawn(_ellipsoid(name='SATURN'), phase=40.0, filter_name=_GREEN)
    stated, _ = _drawn(
        _ellipsoid(
            photometric_law='minnaert',
            minnaert_k=curve.minnaert_k,
            normal_albedo=_curve_albedo(40.0),
        ),
        phase=40.0,
    )
    np.testing.assert_allclose(named, stated, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize('filter_name', _MEASURED_FILTERS)
def test_a_body_named_saturn_draws_the_curve_of_the_scenes_filter(filter_name: str) -> None:
    """In each measured filter, SATURN draws with that filter's exponent and coefficient."""
    curve = _saturn_curve(filter_name)
    named, _ = _drawn(_ellipsoid(name='SATURN'), phase=40.0, filter_name=filter_name)
    stated, _ = _drawn(
        _ellipsoid(
            photometric_law='minnaert',
            minnaert_k=curve.minnaert_k,
            normal_albedo=_curve_albedo(40.0, filter_name),
        ),
        phase=40.0,
    )
    np.testing.assert_allclose(named, stated, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize('filter_name', ['CL1+CL2', 'CL1+BL1'])
def test_saturn_is_drawn_differently_in_another_measured_filter(filter_name: str) -> None:
    """The other filters' curves are not the green curve."""
    green, _ = _drawn(_ellipsoid(name='SATURN'), phase=40.0, filter_name=_GREEN)
    other, _ = _drawn(_ellipsoid(name='SATURN'), phase=40.0, filter_name=filter_name)
    assert not np.allclose(green, other, rtol=1e-3, atol=0.0)


@pytest.mark.parametrize('filter_name', _MEASURED_FILTERS)
def test_body_law_reads_the_exponent_of_the_scenes_filter(filter_name: str) -> None:
    """The law of a body that states no law and no exponent is Minnaert at the filter curve's."""
    body = lit_body(
        _ellipsoid(name='SATURN'),
        illumination_angle=0.0,
        phase_angle=30.0,
        filter_name=filter_name,
    )
    assert body_law(body, filter_name=filter_name) == (
        'minnaert',
        _saturn_curve(filter_name).minnaert_k,
    )


def test_a_body_named_saturn_is_refused_at_an_unmeasured_phase() -> None:
    """The render of a Saturn disc at 175 degrees names the phase and the measured range."""
    with pytest.raises(SimSceneValidationError, match=r'phase of 175 degrees'):
        _drawn(_ellipsoid(name='SATURN'), phase=175.0, filter_name=_GREEN)


def test_a_body_named_saturn_is_refused_in_an_unmeasured_filter() -> None:
    """The refusal names the filter and the filters that have a curve."""
    with pytest.raises(
        SimSceneValidationError,
        match=r'SATURN has no measured disc photometry in filter P0\+GRN: the measured '
        r'filters are CL1\+BL1, CL1\+CL2, CL1\+GRN\.',
    ):
        _drawn(_ellipsoid(name='SATURN'), filter_name='P0+GRN')


def test_a_body_named_saturn_is_refused_by_a_camera_without_a_filter_table() -> None:
    """A camera without a filter table has no curve to take, and the refusal names that cause."""
    with pytest.raises(SimSceneValidationError, match='in a camera without a filter table'):
        _drawn(_ellipsoid(name='SATURN'))


def test_a_stated_normal_albedo_is_not_refused_at_an_unmeasured_phase() -> None:
    """A Saturn disc that states its albedo draws at any phase."""
    image, _ = _drawn(_ellipsoid(name='SATURN', normal_albedo=0.5), phase=175.0, filter_name=_GREEN)
    assert np.isfinite(image).all()


def test_a_stated_law_exponent_and_albedo_are_not_refused_in_an_unmeasured_filter() -> None:
    """A Saturn disc that states all three draws in any filter, as stated."""
    keys = {'photometric_law': 'minnaert', 'minnaert_k': 0.7, 'normal_albedo': 0.5}
    named, _ = _drawn(_ellipsoid(name='SATURN', **keys), filter_name='P0+GRN')
    stated, _ = _drawn(_ellipsoid(**keys))
    np.testing.assert_allclose(named, stated, rtol=1e-12, atol=0.0)


def test_a_stated_law_and_exponent_take_the_published_albedo_in_an_unmeasured_filter() -> None:
    """A Saturn that states the law and exponent but not the albedo takes the published 0.499."""
    named, _ = _drawn(
        _ellipsoid(name='SATURN', photometric_law='minnaert', minnaert_k=0.5),
        filter_name='P0+GRN',
    )
    stated, _ = _drawn(
        _ellipsoid(
            photometric_law='minnaert',
            minnaert_k=0.5,
            normal_albedo=derive_normal_albedo(
                'geometric_albedo', 0.499, law='minnaert', minnaert_k=0.5
            ),
        )
    )
    np.testing.assert_allclose(named, stated, rtol=1e-12, atol=0.0)


def test_a_stated_other_law_is_not_refused_in_an_unmeasured_filter() -> None:
    """A Saturn that states Lambert's law has no exponent to take, so no curve is needed."""
    image, _ = _drawn(_ellipsoid(name='SATURN', photometric_law='lambert'), filter_name='P0+GRN')
    assert np.isfinite(image).all()


def test_a_stated_exponent_alone_draws_the_minnaert_law_in_an_unmeasured_filter() -> None:
    """The row's law is Minnaert in every filter, so a stated exponent needs no curve."""
    body = lit_body(
        _ellipsoid(name='SATURN', minnaert_k=0.5),
        illumination_angle=0.0,
        phase_angle=30.0,
        filter_name='P0+GRN',
    )
    assert body_law(body, filter_name='P0+GRN') == ('minnaert', 0.5)


def test_a_stated_normal_albedo_alone_draws_the_default_exponent_in_an_unmeasured_filter() -> None:
    """A Saturn that states only its albedo takes the declared exponent, and is not refused."""
    body = lit_body(
        _ellipsoid(name='SATURN', normal_albedo=0.5),
        illumination_angle=0.0,
        phase_angle=30.0,
        filter_name='P0+GRN',
    )
    assert body_law(body, filter_name='P0+GRN') == ('minnaert', DEFAULT_MINNAERT_K)


def test_saturn_drawn_with_another_law_takes_the_published_albedo() -> None:
    """A Saturn that states the default law takes the 0.499 geometric albedo."""
    named, _ = _drawn(
        _ellipsoid(name='SATURN', photometric_law='lunar_lambert'),
        phase=175.0,
        filter_name=_GREEN,
    )
    stated, _ = _drawn(
        _ellipsoid(photometric_law='lunar_lambert', normal_albedo=0.499), phase=175.0
    )
    np.testing.assert_allclose(named, stated, rtol=1e-12, atol=0.0)


def test_a_row_without_a_curve_gives_the_default_law() -> None:
    """A body named RHEA, whose row has a phase curve and no Minnaert curve, keeps the default."""
    body = lit_body(_ellipsoid(name='RHEA'), illumination_angle=0.0, phase_angle=30.0)
    assert body_law(body, filter_name=None) == (DEFAULT_PHOTOMETRIC_LAW, DEFAULT_MINNAERT_K)


def test_a_stated_law_and_exponent_override_the_row_of_the_curve() -> None:
    """A Saturn that states its law and exponent keeps them."""
    body = lit_body(
        _ellipsoid(name='SATURN', photometric_law='minnaert', minnaert_k=0.5),
        illumination_angle=0.0,
        phase_angle=30.0,
    )
    assert body_law(body, filter_name=_GREEN) == ('minnaert', 0.5)


def test_a_saturn_with_another_exponent_takes_the_published_albedo() -> None:
    """The curve's coefficients were fitted at its exponent, so another exponent skips them."""
    named, _ = _drawn(_ellipsoid(name='SATURN', minnaert_k=0.5), phase=30.0, filter_name=_GREEN)
    stated, _ = _drawn(
        _ellipsoid(
            photometric_law='minnaert',
            minnaert_k=0.5,
            normal_albedo=derive_normal_albedo(
                'geometric_albedo', 0.499, law='minnaert', minnaert_k=0.5
            ),
        ),
        phase=30.0,
    )
    np.testing.assert_allclose(named, stated, rtol=1e-12, atol=0.0)


def _saturn_scene(*, instrument: str = 'coiss_nac', **detector: Any) -> dict[str, Any]:
    """A frame of a 30 px Saturn at 40 degrees of phase, with a detector block."""
    return frame_scene(
        instrument=instrument,
        size=128,
        bodies=[disc_body(64.0, 64.0, 30.0, name='SATURN', range_km=5.6e6)],
        sun={'illumination_angle': 20.0, 'phase_angle': 40.0},
        detector=detector,
    )


def test_a_scene_without_a_filter_draws_saturn_through_the_clear_combination() -> None:
    """A narrow-angle scene that names no filter takes the curve of CL1+CL2."""
    clear, _ = render_scene(_saturn_scene())
    named, _ = render_scene(_saturn_scene(filter='CL1+CL2'))
    np.testing.assert_array_equal(clear, named)


def test_a_scene_through_another_measured_filter_draws_saturn_with_its_own_curve() -> None:
    """The scene's filter picks the curve, so a blue frame differs from a clear one in I/F."""
    clear, _ = render_scene(_saturn_scene(instrument='coiss_wac', filter='CL1+CL2'))
    blue, _ = render_scene(_saturn_scene(instrument='coiss_wac', filter='CL1+BL1'))
    assert not np.allclose(clear / clear.max(), blue / blue.max(), rtol=1e-3, atol=0.0)


def test_a_scene_through_an_unmeasured_filter_refuses_a_saturn_disc() -> None:
    """The refusal names the scene's filter and the filters that have a curve."""
    with pytest.raises(SimSceneValidationError, match=r'in filter P0\+GRN'):
        render_scene(_saturn_scene(filter='P0+GRN'))


@pytest.mark.parametrize(
    'keys',
    [{'minnaert_k': 0.88}, {'photometric_law': 'minnaert'}],
    ids=['exponent', 'law'],
)
def test_a_stated_curve_law_at_an_unmeasured_phase_takes_the_published_albedo(
    keys: dict[str, Any],
) -> None:
    """A Saturn that states the curve's own law or exponent falls back at an unmeasured phase."""
    named, _ = _drawn(_ellipsoid(name='SATURN', **keys), phase=10.0, filter_name='CL1+CL2')
    stated, _ = _drawn(
        _ellipsoid(
            photometric_law='minnaert',
            minnaert_k=0.88,
            normal_albedo=derive_normal_albedo(
                'geometric_albedo', 0.499, law='minnaert', minnaert_k=0.88
            ),
        ),
        phase=10.0,
    )
    np.testing.assert_allclose(named, stated, rtol=1e-12, atol=0.0)


def test_a_mesh_saturn_refusal_recommends_only_the_normal_albedo() -> None:
    """A mesh body cannot state a law or exponent, so the refusal does not offer them."""
    with pytest.raises(SimSceneValidationError) as caught:
        _drawn(_mesh(name='SATURN'), filter_name='P0+GRN')
    assert 'State a normal_albedo of its own' in str(caught.value)
    assert 'photometric_law' not in str(caught.value)


def _saturn_keys(**keys: Any) -> dict[str, Any]:
    """The Saturn body of a scene, with further keys."""
    return disc_body(64.0, 64.0, 30.0, name='SATURN', range_km=5.6e6, **keys)


def test_the_scene_check_refuses_saturn_in_an_unmeasured_filter() -> None:
    """The scene check names the filter, before anything is drawn."""
    with pytest.raises(UnmeasuredDiscError, match=r'in filter P0\+GRN'):
        validate_scene(_saturn_scene(filter='P0+GRN'))


def test_the_scene_check_refuses_saturn_at_an_unmeasured_phase() -> None:
    """The scene check names the phase, from the Sun keys the renderer reads."""
    scene = _saturn_scene(filter='CL1+CL2')
    scene['sun']['phase_angle'] = 10.0
    with pytest.raises(UnmeasuredDiscError, match='phase of 10 degrees'):
        validate_scene(scene)


def test_the_scene_check_refuses_a_saturn_outside_the_frame() -> None:
    """The refusal does not depend on whether the disc reaches the frame."""
    scene = _saturn_scene(filter='P0+GRN')
    scene['bodies'][0].update({'center_v': 3000.0, 'semi_a_px': 200.0, 'semi_b_px': 200.0})
    with pytest.raises(UnmeasuredDiscError, match=r'in filter P0\+GRN'):
        render_scene(scene)


def test_the_scene_check_refuses_a_mesh_saturn_with_the_albedo_alone_offered() -> None:
    """A mesh body is offered only a normal albedo."""
    scene = _saturn_scene(filter='P0+GRN')
    scene['bodies'] = [_saturn_keys(shape_model='polyhedral_mesh', mesh_lumpiness=0.3)]
    with pytest.raises(UnmeasuredDiscError) as caught:
        validate_scene(scene)
    assert 'State a normal_albedo of its own' in str(caught.value)


def test_the_scene_check_takes_a_stated_law_at_an_unmeasured_phase() -> None:
    """A Saturn that states its law takes the geometric-albedo derivation there."""
    scene = _saturn_scene(filter='CL1+CL2')
    scene['sun']['phase_angle'] = 10.0
    scene['bodies'] = [_saturn_keys(photometric_law='minnaert')]
    image, _ = render_scene(scene)
    assert np.isfinite(image).all()


@pytest.mark.parametrize('keys', [{'photometric_law': 'minnaert'}, {'normal_albedo': 0.5}])
def test_the_scene_check_takes_a_stated_key_in_an_unmeasured_filter(keys: dict[str, Any]) -> None:
    """A Saturn that states its law or albedo draws in a filter with no curve."""
    scene = _saturn_scene(filter='P0+GRN')
    scene['bodies'] = [_saturn_keys(**keys)]
    image, _ = render_scene(scene)
    assert np.isfinite(image).all()


def test_the_refusal_of_an_unmeasured_disc_survives_a_pickle_round_trip() -> None:
    """A worker process sends the refusal back by pickle, and it keeps the body's name."""
    refusal = UnmeasuredDiscError('SATURN has no measured disc photometry', body_name='SATURN')
    copy = pickle.loads(pickle.dumps(refusal))
    assert str(copy) == str(refusal)
    assert copy.body_name == 'SATURN'


def test_saving_a_scene_that_the_scene_check_refuses_raises(tmp_path: Path) -> None:
    """A scene that load would refuse is not written."""
    with pytest.raises(UnmeasuredDiscError, match=r'in filter P0\+GRN'):
        save_sim_scene(_saturn_scene(filter='P0+GRN'), tmp_path / 'refused.yaml')
    assert not (tmp_path / 'refused.yaml').exists()


def test_validating_sim_params_applies_the_scene_check() -> None:
    """The validation core that scene authors call refuses the disc as the renderer does."""
    with pytest.raises(UnmeasuredDiscError, match=r'in filter P0\+GRN'):
        validate_sim_params(_saturn_scene(filter='P0+GRN'))


def test_the_scene_check_reads_the_installed_albedo_table(
    nav_config_with: NavConfigWith, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A scene that passed is checked again once the table's measured range narrows."""
    scene = _saturn_scene(filter='CL1+CL2')
    scene['sun']['phase_angle'] = 13.0
    validate_scene(scene)
    narrow = nav_config_with(
        {
            'sky': {
                'bodies': {
                    'albedo': {
                        'SATURN': {'minnaert_curves': {'CL1+CL2': {'measured_phase_min_deg': 14.0}}}
                    }
                }
            }
        }
    )
    monkeypatch.setattr(DEFAULT_CONFIG, '_nav_config', narrow.nav_config)
    with pytest.raises(UnmeasuredDiscError, match='phase of 13 degrees'):
        validate_scene(scene)


@pytest.mark.parametrize(
    ('scene', 'path', 'read'),
    [
        (_saturn_scene(filter='P0+GRN'), 'bodies[0].photometric_law', 'detector.filter'),
        (
            {**_saturn_scene(filter='CL1+CL2'), 'sun': {'phase_angle': 10.0}},
            'bodies[0].photometric_law',
            'sun.phase_angle',
        ),
    ],
    ids=['filter', 'phase'],
)
def test_the_refusal_names_the_source_the_body_and_the_keys_that_clear_it(
    scene: dict[str, Any], path: str, read: str
) -> None:
    """The refusal carries the file, the body's key at fault, and the keys it reads."""
    with pytest.raises(UnmeasuredDiscError) as caught:
        validate_scene(scene, source='scene.yaml')
    issue = caught.value.issues[0]
    assert str(caught.value).startswith(f'scene.yaml: {path}: ')
    assert issue.source == 'scene.yaml'
    assert issue.path == path
    assert read in issue.reads
    assert 'bodies[0].normal_albedo' in issue.reads


def test_the_scene_check_looks_up_an_unnamed_body_by_its_positional_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unnamed body whose positional name is a row with curves is checked as it is drawn."""

    def saturn_for_first(lookup: Any) -> Any:
        return lambda name, *rest: lookup('SATURN' if name == 'SIM-BODY-1' else name, *rest)

    monkeypatch.setattr(rules_body, 'body_albedo_row', saturn_for_first(body_albedo_row))
    monkeypatch.setattr(rules_body, 'body_minnaert_curve', saturn_for_first(body_minnaert_curve))
    scene = _saturn_scene(filter='P0+GRN')
    del scene['bodies'][0]['name']
    with pytest.raises(UnmeasuredDiscError) as caught:
        validate_scene(scene, source='scene.yaml')
    assert caught.value.body_name == 'SIM-BODY-1'


def test_a_mesh_body_refusal_names_only_its_albedo_key() -> None:
    """A mesh body's refusal points at normal_albedo, the one key a mesh can state."""
    scene = _saturn_scene(filter='P0+GRN')
    scene['bodies'] = [{**scene['bodies'][0], 'shape_model': 'polyhedral_mesh'}]
    with pytest.raises(UnmeasuredDiscError) as caught:
        validate_scene(scene, source='scene.yaml')
    issue = caught.value.issues[0]
    assert issue.path == 'bodies[0].normal_albedo'
    assert 'bodies[0].minnaert_k' not in issue.reads


def test_the_refusal_keeps_its_issues_through_a_pickle_round_trip() -> None:
    """A worker process sends the refusal back with its structure."""
    with pytest.raises(UnmeasuredDiscError) as caught:
        validate_scene(_saturn_scene(filter='P0+GRN'), source='scene.yaml')
    copy = pickle.loads(pickle.dumps(caught.value))
    assert copy.issues == caught.value.issues
    assert copy.body_name == 'SATURN'
