"""A body's normal albedo: how bright its surface is, and how the validator reads it.

The surface renders as the normal albedo times the photometric law, which is 1 where
the surface is lit and viewed head-on at zero phase.  The key scales an ellipsoid and
a mesh body alike, leaves a haze layer's glow alone, and refuses a value that is not
positive and one that is not finite.  A body named in the albedo table that leaves the key
out takes the value derived from its published row, and a stated value overrides the row.
"""

from typing import Any

import numpy as np
import pytest
from tests.spindoctor.sim.scenes import disc_body, frame_scene, lit_body

from spindoctor.sim.render.bodies.photometry import shade_surface
from spindoctor.sim.render.bodies.render import clear_ellipsoid_shape_caches, render_single_body
from spindoctor.sim.render.stages import RenderGrid
from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.truth_body import (
    DEFAULT_MINNAERT_K,
    DEFAULT_PHOTOMETRIC_LAW,
    PHOTOMETRIC_LAWS,
)
from spindoctor.sim.scene.validate import validate_sim_params
from spindoctor.sim.shared import albedo
from spindoctor.sim.shared.albedo import (
    derive_geometric_albedo,
    derive_normal_albedo,
    zero_phase_disc_mean,
)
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
    body: dict[str, Any], *, illumination: float = 40.0, phase: float = 30.0
) -> tuple[NDArrayFloatType, dict[str, Any]]:
    """The body drawn alone into a black frame, with the body's render info.

    The light defaults to 40 deg illumination angle and 30 deg phase angle.
    """
    clear_ellipsoid_shape_caches()
    image = np.zeros((_SIZE, _SIZE))
    _mask, info = render_single_body(
        image,
        lit_body(body, illumination_angle=illumination, phase_angle=phase),
        0.0,
        shift_u=0.0,
        body_streams_seed=7,
        grid=RenderGrid(image.shape),
    )
    return image, info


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
    """A body named RHEA that leaves the key out draws as one stating the table's 0.95."""
    named, _ = _drawn(_ellipsoid(name='RHEA'))
    stated, _ = _drawn(_ellipsoid(normal_albedo=0.95))
    np.testing.assert_allclose(named, stated, rtol=1e-12, atol=0.0)


def test_a_smooth_mesh_named_in_the_albedo_table_has_the_published_zero_phase_mean() -> None:
    """A smooth mesh named RHEA draws its lit disc at the table's 0.95 under Lambert shading."""
    image, _ = _drawn(
        _ellipsoid(name='RHEA', shape_model='polyhedral_mesh', mesh_lumpiness=0.0),
        illumination=0.0,
        phase=0.0,
    )
    assert image.sum() / (np.pi * 20.0**2) == pytest.approx(0.95, rel=0.03)


def test_the_table_name_is_read_without_regard_to_case() -> None:
    """A body named rhea takes the same row as one named RHEA."""
    lower, _ = _drawn(_ellipsoid(name='rhea'))
    upper, _ = _drawn(_ellipsoid(name='RHEA'))
    np.testing.assert_array_equal(lower, upper)


def test_a_stated_normal_albedo_of_one_overrides_the_table() -> None:
    """A body named RHEA that states 1.0 draws white."""
    stated, _ = _drawn(_ellipsoid(name='RHEA', normal_albedo=1.0))
    white, _ = _drawn(_ellipsoid())
    np.testing.assert_array_equal(stated, white)


def test_a_body_with_no_row_draws_white() -> None:
    """A body named JANUS is not a row of the table and draws as an unnamed one."""
    named, _ = _drawn(_ellipsoid(name='JANUS'))
    white, _ = _drawn(_ellipsoid())
    np.testing.assert_array_equal(named, white)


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


def test_the_default_law_disc_mean_skips_the_quadrature() -> None:
    """The lunar-Lambert mean is exactly 1 and needs no quadrature rule."""
    albedo._disc_quadrature.cache_clear()
    assert zero_phase_disc_mean('lunar_lambert') == 1.0
    assert albedo._disc_quadrature.cache_info().misses == 0


def test_the_shared_defaults_equal_the_scene_defaults() -> None:
    """The law and the Minnaert exponent a conversion defaults to are the scene's."""
    assert albedo.DEFAULT_PHOTOMETRIC_LAW == DEFAULT_PHOTOMETRIC_LAW
    assert albedo.DEFAULT_MINNAERT_K == DEFAULT_MINNAERT_K
