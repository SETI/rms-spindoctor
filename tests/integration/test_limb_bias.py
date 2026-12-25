"""Tests for the limb-navigation bias harness.

The renderer-validation tests run the simulator body renderer directly (no
navigation, no holdings), so they execute in the plain unit suite and guard
the assumption the sim-based diagnosis rests on: the simulator plants a body
at its requested sub-pixel center without embedding a positional bias.  The
navigation smoke test is marked ``integration`` because it drives the full
model / technique stack.
"""

from __future__ import annotations

import pytest

from tests.integration.limb_bias import (
    build_body_scene,
    compare_model_to_render,
    measure_sim_limb_bias,
    renderer_centroid_offset,
    ridge_inset_phase_zero,
)


@pytest.mark.parametrize('center_v', [100.0, 100.25, 100.5, 100.75])
@pytest.mark.parametrize('center_u', [100.0, 100.4])
def test_renderer_centroid_is_unbiased(center_v: float, center_u: float) -> None:
    """A phase-0 sphere's brightness centroid lands on its geometric center."""
    check = renderer_centroid_offset(center_vu=(center_v, center_u), diameter_px=140.0)
    assert check.centroid_error_mag_px < 0.02


def test_renderer_gradient_ridge_sits_inside_limb() -> None:
    """A Lambert sphere's brightness gradient ridge is inset from the geometric limb.

    A positive inset is the photometric roll-off signature: the steepest-slope
    point that the edge distance transform localizes lies inside the true
    silhouette boundary, so a limb fit that assumes the edge is at the geometry
    is pulled inward on the lit side.  The roll-off is the Lambert law's, so the
    sphere states that law.
    """
    inset = ridge_inset_phase_zero(diameter_px=160.0, photometric_law='lambert')
    assert inset > 0.1


def test_zero_offset_scene_has_finite_bias() -> None:
    """A noise-free integer-offset scene yields a finite error under half a pixel.

    Rendered at a whole-pixel offset there is no interpolation of the observed
    image, so any error is the pure edge-model component.  The scene states the
    Lambert law, the one the production body model assumes, so the error is the limb
    technique's own and carries no photometric mismatch.
    """
    scene = build_body_scene(
        diameter_px=160.0,
        phase_deg=30.0,
        illumination_deg=25.0,
        offset_vu=(0.0, 0.0),
    )
    scene['bodies'][0]['photometric_law'] = 'lambert'
    sample = measure_sim_limb_bias(scene)
    assert sample.error_vu is not None
    assert sample.error_mag_px is not None
    assert sample.error_mag_px < 0.5


def test_photometric_law_mismatch_pulls_the_limb_fit() -> None:
    """A body drawn with a law the production model does not assume is fit worse.

    The production body model predicts the brightness with the Lambert law.  The
    default simulated law brightens the lit limb, so the steepest slope moves from
    where the model puts it and the fit moves by a fraction of a pixel.
    """
    errors = []
    for law in ('lambert', 'lommel_seeliger'):
        scene = build_body_scene(
            diameter_px=120.0, phase_deg=30.0, illumination_deg=0.0, offset_vu=(0.0, 0.0)
        )
        scene['bodies'][0]['photometric_law'] = law
        sample = measure_sim_limb_bias(scene)
        assert sample.error_mag_px is not None
        errors.append(sample.error_mag_px)
    assert errors[1] > errors[0] + 0.3


def test_harness_refuses_a_scene_with_the_simulated_body_model() -> None:
    """A mesh body builds only the simulated body model, so the measurement is refused."""
    scene = build_body_scene(
        diameter_px=120.0, phase_deg=30.0, illumination_deg=0.0, offset_vu=(0.0, 0.0)
    )
    scene['bodies'][0]['shape_model'] = 'polyhedral_mesh'
    with pytest.raises(ValueError, match='production NavModelBody'):
        measure_sim_limb_bias(scene)


def test_silhouette_comparison_refuses_the_simulated_body_model() -> None:
    """The silhouette comparison refuses a scene whose body model is the simulated one."""
    scene = build_body_scene(
        diameter_px=120.0, phase_deg=0.0, illumination_deg=0.0, offset_vu=(0.0, 0.0)
    )
    scene['bodies'][0]['shape_model'] = 'polyhedral_mesh'
    with pytest.raises(ValueError, match='production NavModelBody'):
        compare_model_to_render(scene, 'RHEA')


# Measured over 24 draws of each phase (the scene seed, random_seed 101 to 1515 in steps of
# 101, and noise_seed 2101 to 2808 in steps of 101) for a 160 px sphere lit from 25 degrees
# and planted at (0.3, 0.3): the limb fit's signed (dv, du) error range plus a margin of
# max(0.05 px, spread / 5).  These bands hold for that one planted offset only; at 90 degrees
# the error changes by up to 0.6 px with the planted sub-pixel offset (see the second table
# in the simulator guide and the test below).
_HIGH_PHASE_BANDS_PX = {
    60.0: ((-0.371, -0.265), (-0.075, 0.051)),
    90.0: ((-0.376, -0.269), (-0.073, 0.064)),
    120.0: ((-0.383, -0.254), (0.014, 0.198)),
    135.0: ((-0.375, -0.265), (0.110, 0.244)),
}


@pytest.mark.integration
@pytest.mark.parametrize('phase_deg', sorted(_HIGH_PHASE_BANDS_PX))
def test_limb_bias_at_high_phase_stays_in_its_measured_band(phase_deg: float) -> None:
    """The limb fit's signed error at phase 60 to 135 degrees stays in its measured band."""
    scene = build_body_scene(
        diameter_px=160.0, phase_deg=phase_deg, illumination_deg=25.0, offset_vu=(0.3, 0.3)
    )
    sample = measure_sim_limb_bias(scene)
    assert sample.error_vu is not None
    (v_lo, v_hi), (u_lo, u_hi) = _HIGH_PHASE_BANDS_PX[phase_deg]
    assert v_lo < sample.error_vu[0] < v_hi
    assert u_lo < sample.error_vu[1] < u_hi


# The same rule at 90 degrees for other planted offsets: the measured range over the same 24
# draws plus a margin of max(0.05 px, spread / 5), keyed by the planted (dv, du).
_OFFSET_BANDS_90_PX = {
    (0.0, 0.0): ((-0.071, 0.040), (0.050, 0.166)),
    (-0.3, 0.0): ((-0.645, -0.537), (-0.016, 0.089)),
    (0.0, 0.3): ((-0.100, 0.004), (0.452, 0.583)),
}


@pytest.mark.integration
@pytest.mark.parametrize('offset_vu', sorted(_OFFSET_BANDS_90_PX))
def test_limb_bias_at_90_degrees_depends_on_the_planted_offset(
    offset_vu: tuple[float, float],
) -> None:
    """The limb fit's signed error at 90 degrees phase stays in the band for its offset."""
    scene = build_body_scene(
        diameter_px=160.0, phase_deg=90.0, illumination_deg=25.0, offset_vu=offset_vu
    )
    sample = measure_sim_limb_bias(scene)
    assert sample.error_vu is not None
    (v_lo, v_hi), (u_lo, u_hi) = _OFFSET_BANDS_90_PX[offset_vu]
    assert v_lo < sample.error_vu[0] < v_hi
    assert u_lo < sample.error_vu[1] < u_hi


@pytest.mark.integration
def test_sim_limb_navigation_recovers_offset() -> None:
    """The limb technique recovers a planted offset to better than one pixel."""
    scene = build_body_scene(
        diameter_px=160.0,
        phase_deg=30.0,
        illumination_deg=25.0,
        offset_vu=(1.3, -0.7),
    )
    sample = measure_sim_limb_bias(scene)
    assert sample.recovered_offset_vu is not None
    assert sample.error_mag_px is not None
    assert sample.error_mag_px < 1.0


# The renderer's mask counts every pixel the body touches, so it holds the partial pixels
# of the rim that the model's coverage weighs by their share: the model's area is 2-3%
# below the mask's for a body 120 px across, and a rim 0.7 px thick accounts for it.
_RIM_AREA_RATIO_RANGE = (0.96, 1.0)
_CENTROID_TOLERANCE_PX = 0.05
# A reflected or rotated outline keeps the area and the centroid of a centered body and
# loses its shared area; the rim accounts for the 3% the model's weighted edge leaves.
_MIN_OVERLAP_FRACTION = 0.96


@pytest.mark.parametrize(
    'body',
    [
        {},
        {'rotation_z': 30.0, 'sub_observer_lat_deg': 25.0, 'semi_b_km': 450.0},
        {'center_v': 140.0, 'center_u': 110.0},
    ],
    ids=['sphere', 'tilted_ellipsoid', 'off_center'],
)
def test_production_model_limb_matches_rendered_limb(body: dict[str, float]) -> None:
    """The production body model's silhouette matches the rendered one.

    The model is built from the body's published geometry through oops, with no code
    shared with the renderer, so this is a measurement of the two against each other.
    """
    scene = build_body_scene(
        diameter_px=120.0, phase_deg=0.0, illumination_deg=0.0, offset_vu=(0.0, 0.0)
    )
    scene['bodies'][0].update(body)
    comparison = compare_model_to_render(scene, 'RHEA')
    assert _RIM_AREA_RATIO_RANGE[0] < comparison.area_ratio < _RIM_AREA_RATIO_RANGE[1]
    assert max(abs(x) for x in comparison.centroid_error_vu) < _CENTROID_TOLERANCE_PX
    assert comparison.overlap_fraction > _MIN_OVERLAP_FRACTION


def test_planted_renderer_outline_error_shows_in_the_comparison() -> None:
    """A radius 0.3 px larger than published, drawn on the image side only, shows.

    The scene draws the body 0.3 px larger than the radius it publishes.  The
    prediction comes from the published geometry alone, so its area stays at the
    published disc's while the rendered body grows by the ring the error adds.
    """
    published = build_body_scene(
        diameter_px=120.0, phase_deg=0.0, illumination_deg=0.0, offset_vu=(0.0, 0.0)
    )
    drawn = build_body_scene(
        diameter_px=120.6, phase_deg=0.0, illumination_deg=0.0, offset_vu=(0.0, 0.0)
    )
    drawn['bodies'][0]['nav_override'] = {
        'semi_a_km': 600.0,
        'semi_b_km': 600.0,
        'semi_c_km': 600.0,
    }
    honest = compare_model_to_render(published, 'RHEA')
    planted = compare_model_to_render(drawn, 'RHEA')
    assert planted.model_area_px == pytest.approx(honest.model_area_px)
    # A ring 0.3 px thick around a circle of radius 60 px adds about 113 px.
    assert planted.render_area_px - honest.render_area_px > 80.0
