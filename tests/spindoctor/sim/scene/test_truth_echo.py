"""A scene whose published instrument config repeats its planted truth warns.

``instrument_config`` crosses the information boundary unfiltered, so a planted
value copied into it reaches the navigator as published knowledge.  The validator
warns for each such coincidence, naming both sites, unless the scene lists the
truth path in ``published_equals_truth``.  On a binned frame the binned mode's entry
the frame reads counts as a published site too.
"""

import re
import warnings
from typing import Any

import pytest
from tests.spindoctor.sim.scenes import frame_scene

from spindoctor.sim.instruments.catalog import GENERIC_INSTRUMENT
from spindoctor.sim.scene.boundary import build_nav_params
from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.truth_echo import SimSceneTruthEchoWarning, truth_echoes
from spindoctor.sim.scene.validate import parse_scene, validate_sim_params


def _scene(**extra: Any) -> dict[str, Any]:
    """A minimal scene with a planted noise block and a Gaussian PSF.

    The generic camera's star limit reads the published read noise, so a scene may
    publish one.
    """
    return frame_scene(
        instrument=GENERIC_INSTRUMENT,
        seed=7,
        noise={'poisson': True, 'read_noise_dn': 4.0},
        optics={'psf': {'sigma_v': 1.3, 'sigma_u': 1.1}},
        **extra,
    )


def test_copying_the_planted_read_noise_warns_naming_both_sites() -> None:
    """The warning names the truth key and the published key that repeats it."""
    scene = _scene(instrument_config={'noise': {'read_noise_dn': 4.0}})
    with pytest.warns(
        SimSceneTruthEchoWarning,
        match=r'instrument_config\.noise\.read_noise_dn repeats the planted '
        r'noise\.read_noise_dn',
    ):
        validate_sim_params(scene, source='echo.yaml')


def test_each_repeated_value_is_listed() -> None:
    """Noise keys, detector keys, and the PSF sigma each count as an echo."""
    scene = _scene(
        detector={'saturation_dn': 2000.0},
        instrument_config={
            'star_psf_sigma': 1.3,
            'noise': {'read_noise_dn': 4.0, 'saturation_dn': 2000.0},
        },
    )
    assert truth_echoes(scene) == [
        ('noise.read_noise_dn', 'instrument_config.noise.read_noise_dn'),
        ('detector.saturation_dn', 'instrument_config.noise.saturation_dn'),
        ('optics.psf.sigma_v', 'instrument_config.star_psf_sigma'),
    ]


@pytest.mark.parametrize('written', [2, '2'], ids=['integer_key', 'digit_key'])
def test_a_binned_mode_that_repeats_the_planted_read_noise_is_listed(written: Any) -> None:
    """A binned frame's limit reads its mode's read noise, so a copy there is an echo.

    A scene read through JSON carries the mode's key as digits, so both spellings count.
    """
    scene = _scene(
        detector={'binning': 2},
        instrument_config={'noise': {'by_binning': {written: {'read_noise_dn': 4.0}}}},
    )
    assert truth_echoes(scene) == [
        ('noise.read_noise_dn', 'instrument_config.noise.by_binning.2.read_noise_dn')
    ]


def test_a_mode_other_than_the_frames_binning_is_not_compared() -> None:
    """A frame summed 2x2 never reads the 4x4 entry, so a copy there isn't an echo."""
    scene = _scene(
        detector={'binning': 2},
        instrument_config={'noise': {'by_binning': {4: {'read_noise_dn': 4.0}}}},
    )
    assert truth_echoes(scene) == []


@pytest.mark.parametrize(
    'instrument_config',
    [
        {'noise': {'read_noise_dn': 5.0}},
        {'noise': {'saturation_dn': 4095}},
        {'star_psf_sigma': 1.2},
    ],
    ids=['different-value', 'published-only-key', 'different-sigma'],
)
def test_published_values_that_differ_from_the_truth_validate_quietly(
    instrument_config: dict[str, Any],
) -> None:
    """A published value that doesn't repeat a planted one doesn't warn."""
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        validate_sim_params(_scene(instrument_config=instrument_config))


def test_a_declared_coincidence_validates_quietly() -> None:
    """Listing the truth path in published_equals_truth silences its warning."""
    scene = _scene(
        instrument_config={'noise': {'read_noise_dn': 4.0}},
        published_equals_truth=['noise.read_noise_dn'],
    )
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        validate_sim_params(scene)


def test_a_declaration_covers_only_the_paths_it_lists() -> None:
    """An undeclared coincidence still warns beside a declared one."""
    scene = _scene(
        detector={'saturation_dn': 2000.0},
        instrument_config={'noise': {'read_noise_dn': 4.0, 'saturation_dn': 2000.0}},
        published_equals_truth=['noise.read_noise_dn'],
    )
    with pytest.warns(
        SimSceneTruthEchoWarning, match=r'the planted detector\.saturation_dn'
    ) as caught:
        validate_sim_params(scene)
    assert len(caught) == 1


def test_a_stale_declaration_is_refused() -> None:
    """Declaring a path whose values differ fails, so an opt-out can't outlive its reason."""
    scene = _scene(
        instrument_config={'noise': {'read_noise_dn': 5.0}},
        published_equals_truth=['noise.read_noise_dn'],
    )
    with pytest.raises(
        SimSceneValidationError,
        match=r"lists \['noise\.read_noise_dn'\], but instrument_config doesn't repeat",
    ):
        validate_sim_params(scene)


def test_a_malformed_declaration_is_refused() -> None:
    """published_equals_truth must be a list of strings."""
    with pytest.raises(
        SimSceneValidationError,
        match=re.escape("published_equals_truth: expected a list, got str 'noise.read_noise_dn'"),
    ):
        validate_sim_params(_scene(published_equals_truth='noise.read_noise_dn'))


def test_the_declaration_stays_behind_the_boundary() -> None:
    """The navigator's view doesn't carry published_equals_truth."""
    scene = _scene(
        instrument_config={'noise': {'read_noise_dn': 4.0}},
        published_equals_truth=['noise.read_noise_dn'],
    )
    assert not hasattr(build_nav_params(parse_scene(scene)), 'published_equals_truth')
