"""Shared behavior tests across the three star-accepting NavTechniques.

The per-technique test files cover technique-specific paths
(``StarUniqueMatchNav`` 1- vs 2-star, ``StarRefineNav`` outlier drop,
``StarFieldFromCatalogNav`` triplet matching).  Tests in this file
parameterize behavior that is identical across all three star
techniques — currently the "blank-image input yields a spurious
result with confidence zero" contract.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from tests.spindoctor.nav_technique.conftest import (
    DrawGaussianStarFactory,
    NavContextFactory,
    NavFeatureFactory,
)

from spindoctor.nav_orchestrator.nav_context import NavContext
from spindoctor.nav_technique.nav_technique import NavTechnique
from spindoctor.nav_technique.nav_technique_star_field import StarFieldFromCatalogNav
from spindoctor.nav_technique.nav_technique_star_refine import StarRefineNav
from spindoctor.nav_technique.nav_technique_star_unique_match import StarUniqueMatchNav


def _attach_zero_prior(context: NavContext) -> NavContext:
    """Return ``context`` with a (0, 0) pass-1 prior attached."""
    return context.with_prior(
        offset_px=(0.0, 0.0),
        covariance_px2=np.eye(2, dtype=np.float64),
    )


@pytest.mark.parametrize(
    ('technique_cls', 'feature_count', 'requires_prior'),
    [
        pytest.param(StarUniqueMatchNav, 1, False, id='StarUniqueMatchNav'),
        pytest.param(StarRefineNav, 1, True, id='StarRefineNav'),
        pytest.param(StarFieldFromCatalogNav, 3, False, id='StarFieldFromCatalogNav'),
    ],
)
def test_star_technique_blank_image_returns_spurious(
    technique_cls: type[NavTechnique],
    feature_count: int,
    requires_prior: bool,
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
) -> None:
    """Each star technique reports spurious + zero confidence on a blank image.

    StarUniqueMatchNav fires the 1-star path against one feature whose
    search window contains nothing but noise floor; StarRefineNav has a
    prior attached but no inliers to refine on; StarFieldFromCatalogNav
    needs ≥ 3 STAR features but cannot match any of them against an
    empty image.  All three return ``spurious=True`` and confidence
    ``0.0`` rather than raising.
    """
    image = np.zeros((220, 220), dtype=np.float64)
    features = [
        make_star_feature(
            f'star:UCAC4:{i}',
            predicted_vu=(60.0 + 30.0 * i, 80.0 + 25.0 * i),
            predicted_snr=30.0,
        )
        for i in range(feature_count)
    ]
    technique = technique_cls()
    context = make_nav_context(image)
    if requires_prior:
        context = _attach_zero_prior(context)
    result = technique.navigate(features, context)
    assert result.spurious is True
    assert result.confidence == pytest.approx(0.0)


_UNREAD_STAR_CENTERS = [
    (60.0, 80.0),
    (100.5, 150.2),
    (150.0, 60.0),
    (180.0, 170.0),
    (40.0, 8.0),
]
"""Stars of the unread-pixel scenes: one beside a lost line, one beside the sensor's edge."""


@pytest.mark.parametrize(
    ('technique_cls', 'requires_prior'),
    [
        pytest.param(StarUniqueMatchNav, False, id='StarUniqueMatchNav'),
        pytest.param(StarRefineNav, True, id='StarRefineNav'),
        pytest.param(StarFieldFromCatalogNav, False, id='StarFieldFromCatalogNav'),
    ],
)
def test_star_technique_result_does_not_depend_on_the_unread_pixels(
    technique_cls: type[NavTechnique],
    requires_prior: bool,
    make_nav_context: NavContextFactory,
    make_star_feature: NavFeatureFactory,
    draw_gaussian_star: DrawGaussianStarFactory,
) -> None:
    """Garbage in the unread pixels leaves every star technique's result bit for bit alone.

    The unread pixels are a line lost beside one star and the padding outside the sensor
    beside another.  The same scene, with those pixels set to zero, to normal noise of
    standard deviation 1e6, and to plus and minus 1e12, gives the same offset,
    covariance, confidence and diagnostics.
    """
    image = np.zeros((220, 220), dtype=np.float64)
    for center in _UNREAD_STAR_CENTERS:
        draw_gaussian_star(image, center, peak_dn=300.0, sigma=1.2)
    sensor = np.ones(image.shape, dtype=bool)
    sensor[:, :4] = False
    lost = np.zeros(image.shape, dtype=bool)
    lost[103, :] = True
    features = [
        make_star_feature(
            f'star:UCAC4:{i}', predicted_vu=(cv - 1.5, cu + 1.0), predicted_snr=40.0 - i
        )
        for i, (cv, cu) in enumerate(_UNREAD_STAR_CENTERS)
    ]
    unread = ~sensor | lost
    rng = np.random.default_rng(7)
    fills = [
        np.zeros(image.shape),
        rng.normal(0.0, 1.0e6, image.shape),
        np.full(image.shape, 1.0e12),
        np.full(image.shape, -1.0e12),
    ]
    results = []
    for fill in fills:
        context = replace(
            make_nav_context(np.where(unread, fill, image)),
            sensor_mask_ext=sensor,
            missing_data_mask_ext=lost,
        )
        if requires_prior:
            context = _attach_zero_prior(context).with_prior(
                offset_px=(1.5, -1.0), covariance_px2=np.eye(2, dtype=np.float64)
            )
        results.append(technique_cls().navigate(features, context))
    assert results[0].spurious is False
    for result in results[1:]:
        assert result.spurious == results[0].spurious
        assert result.offset_px == results[0].offset_px
        assert np.array_equal(result.covariance_px2, results[0].covariance_px2)
        assert result.confidence == results[0].confidence
        assert result.diagnostics == results[0].diagnostics
