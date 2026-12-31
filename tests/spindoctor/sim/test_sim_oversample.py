"""Oversampled radiance rendering and the no-optics identity property.

A scene with an active whole-scene PSF renders its radiance on an oversampled
grid and downsamples back to the detector grid; a scene with no PSF renders at
oversample 1, and an explicit ``oversample`` key sets the factor either way.  These
tests cover the oversample resolution, the determinism of the no-optics path, that
the oversampled render preserves body flux and position after the downsample, that
a smooth body on an oversampled or anti-aliased grid renders as the navigator
predicts it (on the render grid, and on the detector grid after the scene scaling and the
downsample, away from its limb), that a surface setting without effect leaves a body
smooth, and that the classifying truth arrays come back describing the pixels the
image put the body on.
"""

import dataclasses
from typing import Any

import numpy as np
import pytest
from tests.spindoctor.sim.scenes import (
    apparent_body,
    disc_body,
    frame_scene,
    quiet_noise,
    settings_for,
    stage_frame,
    star_entry,
    zero_bias,
)

from spindoctor.sim.render.bodies.ellipsoid import EllipsoidBodySpec, create_ellipsoid_body
from spindoctor.sim.render.bodies.texture import AlbedoTextureSpec, DiscTextureSpec, TransitSpec
from spindoctor.sim.render.driver import render_scene
from spindoctor.sim.render.pipeline import STAGES
from spindoctor.sim.render.stages import RenderGrid, downsample_to_detector
from spindoctor.sim.shared.ellipsoid import (
    ellipsoid_image_normals,
    lambert_from_normals,
    project_ellipsoid,
)
from spindoctor.support.constants import PIXEL_CENTER_TO_CORNER_PX
from spindoctor.support.types import NDArrayFloatType


def _predicted_sphere(
    size: tuple[int, int],
    center: tuple[float, float],
    radius_px: float,
    *,
    illumination_angle: float,
    phase_angle: float,
    anti_aliasing: float = 0.0,
) -> NDArrayFloatType:
    """The reference image of a smooth Lambert sphere, shaded from the shared normals.

    Parameters:
        size: ``(rows, columns)`` of the image.
        center: ``(v, u)`` of the sphere's center in pixels.
        radius_px: The sphere's radius in pixels.
        illumination_angle: Direction of illumination in the image plane, in radians.
        phase_angle: Phase angle in radians.
        anti_aliasing: Anti-aliasing amount between 0 and 1.

    Returns:
        The reference image.
    """
    projection = project_ellipsoid(
        size,
        center,
        radius_px,
        semi_b_px=radius_px,
        semi_c_px=radius_px,
        anti_aliasing=anti_aliasing,
    )
    intensity = lambert_from_normals(
        *ellipsoid_image_normals(projection),
        illumination_angle=illumination_angle,
        phase_angle=phase_angle,
    )
    scale = projection.aa_scale
    rows, cols = intensity.shape
    blocks: NDArrayFloatType = intensity.reshape(rows // scale, scale, cols // scale, scale).mean(
        axis=(1, 3)
    )
    return np.clip(blocks, 0.0, 1.0)


def _body_scene(*, oversample: int | None) -> dict[str, Any]:
    """A single centered coiss body, optionally forcing an oversample factor."""
    scene = frame_scene(
        size=60,
        seed=3,
        noise=quiet_noise(),
        detector=zero_bias(),
        bodies=[disc_body(30.0, 30.0, 12.0)],
    )
    if oversample is not None:
        scene['oversample'] = oversample
    return scene


def _centroid(image: np.ndarray) -> tuple[float, float]:
    """Intensity-weighted centroid of an image."""
    vv, uu = np.mgrid[0 : image.shape[0], 0 : image.shape[1]]
    total = float(image.sum())
    return float((image * vv).sum()) / total, float((image * uu).sum()) / total


def test_render_oversample_defaults_to_one_without_a_psf() -> None:
    """A scene with no PSF renders on the detector grid."""
    assert settings_for({'random_seed': 1, 'size_v': 16, 'size_u': 16}).grid.factor == 1


def test_render_oversample_is_four_with_a_psf() -> None:
    """An explicit PSF block turns on 4x oversampling by default."""
    scene = {
        'random_seed': 1,
        'size_v': 16,
        'size_u': 16,
        'optics': {'psf': {'sigma_v': 0.6, 'sigma_u': 0.6}},
    }
    assert settings_for(scene).grid.factor == 4


def test_render_oversample_is_four_for_instrument_defaults_with_a_kernel() -> None:
    """instrument_defaults on a camera whose catalog states a PSF kernel oversamples."""
    scene = {
        'random_seed': 1,
        'size_v': 16,
        'size_u': 16,
        'instrument': 'coiss_nac',
        'artifacts': {'instrument_defaults': True},
    }
    assert settings_for(scene).grid.factor == 4


def test_render_oversample_is_one_for_instrument_defaults_without_a_kernel() -> None:
    """instrument_defaults on the generic camera, which states no kernel, does not."""
    scene = {
        'random_seed': 1,
        'size_v': 16,
        'size_u': 16,
        'instrument': 'generic',
        'artifacts': {'instrument_defaults': True},
    }
    assert settings_for(scene).grid.factor == 1


def _nac_with_default_groups(groups: list[str]) -> dict[str, Any]:
    """A small coiss_nac scene whose instrument_defaults lists ``groups``."""
    return {
        'random_seed': 1,
        'size_v': 16,
        'size_u': 16,
        'instrument': 'coiss_nac',
        'artifacts': {'instrument_defaults': groups},
    }


def test_the_optics_group_applies_the_cataloged_kernel() -> None:
    """The optics group alone gives the camera's PSF kernel."""
    assert settings_for(_nac_with_default_groups(['optics'])).psf is not None


def test_the_optics_group_applies_the_cataloged_residual() -> None:
    """The optics group alone gives the camera's distortion residual."""
    settings = settings_for(_nac_with_default_groups(['optics']))
    assert settings.distortion is not None


def test_the_noise_group_leaves_the_optics_off() -> None:
    """A group list without optics renders with no PSF and on the detector grid."""
    assert settings_for(_nac_with_default_groups(['noise'])).grid.factor == 1


def test_render_oversample_explicit_key_wins() -> None:
    """An explicit oversample key overrides the PSF-active default."""
    scene = {'random_seed': 1, 'oversample': 2, 'optics': {'psf': {'sigma_v': 0.6, 'sigma_u': 0.6}}}
    assert settings_for(scene).grid.factor == 2


def test_no_optics_render_is_deterministic() -> None:
    """Two renders of the same no-optics scene are bit-identical."""
    first, _ = render_scene(_body_scene(oversample=None))
    second, _ = render_scene(_body_scene(oversample=None))
    assert np.array_equal(first, second)


def test_oversampled_render_returns_detector_grid() -> None:
    """The downsample returns the image to the detector grid."""
    img, _ = render_scene(_body_scene(oversample=4))
    assert img.shape == (60, 60)


def test_oversample_conserves_body_flux() -> None:
    """Oversampling then averaging preserves the body's total signal."""
    plain, _ = render_scene(_body_scene(oversample=None))
    fine, _ = render_scene(_body_scene(oversample=4))
    assert abs(float(fine.sum()) - float(plain.sum())) < 0.02 * float(plain.sum())


def test_oversample_keeps_body_centered() -> None:
    """The oversampled body lands at the same detector centroid as os 1."""
    plain, _ = render_scene(_body_scene(oversample=None))
    fine, _ = render_scene(_body_scene(oversample=4))
    cv_plain, cu_plain = _centroid(plain)
    cv_fine, cu_fine = _centroid(fine)
    assert abs(cv_fine - cv_plain) < 0.2
    assert abs(cu_fine - cu_plain) < 0.2


def test_oversampled_smooth_body_matches_the_navigator_model() -> None:
    """A smooth Lambert sphere on a 4x grid renders exactly as the navigator predicts it.

    The body is about four-fifths lit (phase 0.9 rad), off the pixel grid, and lit from
    an oblique direction, so a shading grid coarser than the render grid would shift its
    light toward the terminator and the two renders would differ.
    """
    size = (160, 160)
    center = (81.3, 78.9)
    grid = RenderGrid((40, 40), 4)
    rendered = create_ellipsoid_body(
        size,
        center,
        EllipsoidBodySpec(
            semi_a_px=48.0,
            semi_b_px=48.0,
            semi_c_px=48.0,
            illumination_angle=0.7,
            phase_angle=0.9,
            photometric_law='lambert',
        ),
        grid,
    )
    predicted = _predicted_sphere(size, center, 48.0, illumination_angle=0.7, phase_angle=0.9)
    np.testing.assert_allclose(rendered, predicted, rtol=0.0, atol=1e-12)


def test_anti_aliased_smooth_body_matches_the_navigator_model() -> None:
    """A smooth Lambert sphere anti-aliased at oversample 1 renders as predicted.

    Full anti-aliasing supersamples the body 4x, as the navigator's model does, so the
    shading must be computed on that supersample grid for the two renders to agree.
    """
    size = (160, 160)
    center = (81.3, 78.9)
    grid = RenderGrid(size)
    rendered = create_ellipsoid_body(
        size,
        center,
        EllipsoidBodySpec(
            semi_a_px=48.0,
            semi_b_px=48.0,
            semi_c_px=48.0,
            illumination_angle=0.7,
            phase_angle=0.9,
            anti_aliasing=1.0,
            photometric_law='lambert',
        ),
        grid,
    )
    predicted = _predicted_sphere(
        size, center, 48.0, illumination_angle=0.7, phase_angle=0.9, anti_aliasing=1.0
    )
    np.testing.assert_allclose(rendered, predicted, rtol=0.0, atol=1e-12)


def test_oversampled_smooth_body_matches_the_navigator_model_on_the_detector_grid() -> None:
    """Away from its limb, a smooth Lambert sphere at oversample 4 matches the navigator.

    The scene goes through the pipeline's own stages up to and including the downsample,
    so the scaling of its center and semi-axes onto the 4x grid and the box downsample back
    to the detector grid both act on it.  The navigator's model is the detector-size
    template at full anti-aliasing, which shades on the same 4x grid; a shift of a
    thousandth of a pixel in either stage changes the image by about 2e-4.  The body's
    center sits a whole number of detector pixels from the frame center, so the
    renderer's translation from its reference center moves no light between pixels.
    The pixels within 1.5 px of the limb are left out.  The render takes each one's
    coverage from 16 x 16 points, and the navigator's model from 4 x 4.

    The renderer turns the Sun's angles by the body's offset from the frame center times the
    frame's angle per pixel. The navigator's model here takes the stated angles, so the
    plate scale is set to 1e-9 arcsec: the offset of at most 3 px then turns them by under
    1e-13 radian, inside the 1e-12 tolerance.
    """
    size = 40
    center = (23.0, 17.0)
    scene: dict[str, Any] = {
        'size_v': size,
        'size_u': size,
        'random_seed': 3,
        'detector': {'sky_pixel_scale_arcsec': 1e-9},
        'oversample': 4,
        'bodies': [
            {
                'name': 'B',
                'center_v': center[0],
                'center_u': center[1],
                **apparent_body(
                    12.0, range_km=1.0e12, sky_pixel_scale_arcsec=1e-9, photometric_law='lambert'
                ),
            }
        ],
        'sun': {'illumination_angle': 40.0, 'phase_angle': 51.6},
    }
    frame = stage_frame(scene, oversample=4)
    for stage in STAGES:
        stage(frame)
        if stage is downsample_to_detector:
            break
    predicted = _predicted_sphere(
        (size, size),
        center,
        12.0,
        illumination_angle=np.radians(40.0),
        phase_angle=np.radians(51.6),
        anti_aliasing=1.0,
    )
    rows, cols = np.mgrid[0:size, 0:size]
    off_limb = np.abs(np.hypot(rows + 0.5 - center[0], cols + 0.5 - center[1]) - 12.0) > 1.5
    np.testing.assert_allclose(frame.signal[off_limb], predicted[off_limb], rtol=0.0, atol=1e-12)


# Surface settings that change nothing: a crater fill too small to place a crater on the
# 40 px detector grid (0.01 x 454 px of disc / 9 px per crater rounds down to none), an
# albedo texture with no noise field and no spots, banding of zero amplitude with no
# storms, and a transit with neither a moon nor a shadow.
_INERT_SURFACES: dict[str, dict[str, Any]] = {
    'crater_fill': {'crater_fill': 0.01},
    'albedo_texture': {'albedo_texture': AlbedoTextureSpec(rms=0.0)},
    'disc_texture': {'disc_texture': DiscTextureSpec(band_amplitude=0.0)},
    'transits': {'transits': (TransitSpec(),)},
}


@pytest.mark.parametrize('setting', sorted(_INERT_SURFACES))
def test_inert_surface_setting_keeps_the_smooth_shading(setting: str) -> None:
    """A surface setting that changes nothing renders exactly as the smooth body.

    Parameters:
        setting: The key into ``_INERT_SURFACES`` naming the inert setting.
    """
    grid = RenderGrid((40, 40), 4)
    smooth = EllipsoidBodySpec(
        semi_a_px=48.0,
        semi_b_px=48.0,
        semi_c_px=48.0,
        illumination_angle=0.7,
        phase_angle=0.9,
    )
    inert = dataclasses.replace(smooth, **_INERT_SURFACES[setting])
    size = (160, 160)
    center = (81.3, 78.9)
    np.testing.assert_array_equal(
        create_ellipsoid_body(size, center, inert, grid),
        create_ellipsoid_body(size, center, smooth, grid),
    )


# Surface settings next to the inert ones that do change the shading: a crater fill that
# places one crater on the 40 px detector grid (0.03 x 454 / 9 rounds down to 1), an albedo
# spot with no noise field, and a storm with no banding.
_ACTIVE_SURFACES: dict[str, dict[str, Any]] = {
    'crater_fill': {'crater_fill': 0.03, 'crater_seed': 1},
    'albedo_spot': {'albedo_texture': AlbedoTextureSpec(rms=0.0, spots=((0.0, 0.0, 20.0, 0.5),))},
    'storm': {'disc_texture': DiscTextureSpec(band_amplitude=0.0, storms=((0.0, 0.0, 20.0, 0.5),))},
}


@pytest.mark.parametrize('setting', sorted(_ACTIVE_SURFACES))
def test_active_surface_setting_changes_the_shading(setting: str) -> None:
    """A surface setting that changes the shading is not dropped as inert.

    Parameters:
        setting: The key into ``_ACTIVE_SURFACES`` naming the active setting.
    """
    grid = RenderGrid((40, 40), 4)
    smooth = EllipsoidBodySpec(
        semi_a_px=48.0,
        semi_b_px=48.0,
        semi_c_px=48.0,
        illumination_angle=0.7,
        phase_angle=0.9,
    )
    active = dataclasses.replace(smooth, **_ACTIVE_SURFACES[setting])
    size = (160, 160)
    center = (81.3, 78.9)
    assert not np.array_equal(
        create_ellipsoid_body(size, center, active, grid),
        create_ellipsoid_body(size, center, smooth, grid),
    )


def test_oversample_inventory_is_detector_scale() -> None:
    """The body inventory bbox is reported in detector pixels, not os pixels."""
    _, meta = render_scene(_body_scene(oversample=4))
    inv = meta['inventory']['B']
    assert abs(inv['v_pixel_size'] - 24.0) < 1.0


def test_oversample_star_smear_streak_is_detector_scale() -> None:
    """A star's smear streak has the same length at oversample 4 as at oversample 1."""
    widths = []
    for oversample in (1, 4):
        scene = frame_scene(
            size=60,
            seed=3,
            oversample=oversample,
            noise=quiet_noise(),
            detector=zero_bias(),
            stars=[star_entry(30.5, 30.5, 5.0)],
            star_smear=[0.0, 12.0],
        )
        image, _ = render_scene(scene)
        weight = np.clip(image - np.median(image), 0.0, None)
        u_index = np.indices(weight.shape)[1]
        mean_u = (weight * u_index).sum() / weight.sum()
        widths.append(float(np.sqrt((weight * (u_index - mean_u) ** 2).sum() / weight.sum())))
    assert widths[1] == pytest.approx(widths[0], rel=0.02)


def test_oversample_star_records_are_detector_scale() -> None:
    """The truth star records return to detector units alongside star_info.

    At oversample 4 the radiance stage builds the records from os-scaled scene
    entries, so the downsample must rescale their position or they disagree with the
    detector-unit ``star_info`` entries by a factor of the oversample.  A record's
    position is the scene's own pixel corner coordinates, so it comes back the number the
    scene stated.
    """
    scene = frame_scene(
        size=60,
        seed=3,
        oversample=4,
        offset_v=2.0,
        offset_u=-1.0,
        noise=quiet_noise(),
        detector=zero_bias(),
        stars=[star_entry(20.5, 24.5, 5.0)],
    )
    _, meta = render_scene(scene)
    star = meta['stars'][0]
    assert star.v == 20.5
    assert star.u == 24.5
    # The records agree with the detector-unit hit-test entries: the rendered
    # center is the pixel the record's catalog position lands on, plus the
    # planted offset.  The hit-test entry reports where in the array the star
    # was drawn, so it is read pixel centric and the record's half pixel comes
    # off before the two are compared.
    info = meta['star_info'][0]
    assert abs(info['center_v'] - (star.v - PIXEL_CENTER_TO_CORNER_PX + 2.0)) < 1e-9
    assert abs(info['center_u'] - (star.u - PIXEL_CENTER_TO_CORNER_PX - 1.0)) < 1e-9
    # The hit-test half-window never shrinks below one detector pixel: with
    # no PSF the oversampled record floors at ``oversample`` subsamples, so
    # the downsample's divide lands exactly at the editor's 1-px click floor.
    assert info['psf_half_v'] == 1.0
    assert info['psf_half_u'] == 1.0


def test_optics_scene_renders_deterministically() -> None:
    """A PSF scene (oversample 4) is bit-identical across renders."""
    scene = _body_scene(oversample=None)
    scene['optics'] = {'psf': {'sigma_v': 1.0, 'sigma_u': 1.0, 'w': 0.02}}
    first, _ = render_scene(scene)
    second, _ = render_scene(scene)
    assert np.array_equal(first, second)
    assert first.shape == (60, 60)


def test_oversample_body_mask_lands_where_the_body_rendered() -> None:
    """The downsampled body mask centroids where the rendered body does.

    The image is box-averaged over each detector pixel, which is symmetric
    about the pixel, so a mask reduced by a rule preferring one side of the
    block describes a body a fraction of a pixel away from the one in the
    image it is the truth for.  The scene is a fully lit sphere, whose image
    and silhouette are both symmetric about the same point, so the two
    centroids coincide and any preference shows up as a separation.
    """
    img, meta = render_scene(_body_scene(oversample=4))
    image_v, image_u = _centroid(img)
    mask_v, mask_u = _centroid(np.asarray(meta['body_masks'][0], dtype=np.float64))
    assert abs(mask_v - image_v) < 0.01
    assert abs(mask_u - image_u) < 0.01


def test_oversample_body_index_map_lands_where_the_body_rendered() -> None:
    """The downsampled body index map centroids where the rendered body does.

    The index map reduces through its own rule and reaches the simulated
    backplanes, so it gets the same check the boolean masks get.
    """
    img, meta = render_scene(_body_scene(oversample=4))
    image_v, image_u = _centroid(img)
    painted = (np.asarray(meta['body_index_map']) == 1).astype(np.float64)
    index_v, index_u = _centroid(painted)
    assert abs(index_v - image_v) < 0.01
    assert abs(index_u - image_u) < 0.01


def test_downsampled_mask_is_true_once_half_the_block_is() -> None:
    """A detector pixel is masked as soon as half its subsamples are.

    The threshold is counted in whole subsamples, so a block covered exactly
    half comes out true at every oversample factor and a block covered less
    than half comes out false.
    """
    mask = np.zeros((4, 8), dtype=bool)
    mask[0, 0:2] = True
    mask[0, 2] = True
    frame = stage_frame({'random_seed': 1}, shape=(2, 4), oversample=2)
    frame.truth['body_masks'] = [mask]
    downsample_to_detector(frame)
    reduced = frame.truth['body_masks'][0]
    assert bool(reduced[0, 0])
    assert not bool(reduced[0, 1])


def test_downsampled_index_map_gives_a_tied_block_to_the_nearer_body() -> None:
    """The index map ranks its labels by coverage, ties to the nearer body.

    The labels run from 1 upward in near-to-far order, so two bodies
    splitting a detector pixel evenly leave it to the nearer one; the
    no-body label takes a pixel only where it strictly covers more of it
    than any single body does.
    """
    index_map = np.zeros((2, 4), dtype=np.int32)
    index_map[0:2, 0] = 1
    index_map[0:2, 1] = 2
    index_map[0, 2] = 2
    frame = stage_frame({'random_seed': 1}, shape=(1, 2), oversample=2)
    frame.truth['body_index_map'] = index_map
    downsample_to_detector(frame)
    reduced = frame.truth['body_index_map']
    assert int(reduced[0, 0]) == 1
    assert int(reduced[0, 1]) == 0
