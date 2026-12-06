"""Tests for what the provenance configuration digest covers.

The digest answers one question -- was this result produced by the same
configuration as that one -- so it has to cover everything that could change a
result and nothing that could not. A setting that cannot move an offset but
still changes the digest makes every result of a run compare as differently
configured against the archive it belongs to.
"""

from collections.abc import Mapping
from typing import Any

import pytest
from tests.packaged_sections import NavConfigWith

from spindoctor.config.config import HASH_EXCLUDED_GROUPS, Config


def _hash(nav_config_with: NavConfigWith, override: Mapping[str, Any] | None = None) -> str:
    """Return the resolved digest of the shipped configuration plus an override.

    Parameters:
        nav_config_with: Builds a configuration from an override.
        override: The override; ``None`` for the defaults alone.

    Returns:
        The digest.
    """
    config = Config() if override is None else nav_config_with(override)
    return str(config.resolved_config_hash())


@pytest.mark.parametrize(
    'override',
    [
        {'deployment': {'logging': {'techniques': {'titan_haze': 'DEBUG'}}}},
        {'deployment': {'environment': {'nav_results_root': '/somewhere/else'}}},
        {'deployment': {'results_tree': {'walk_threads': 8}}},
        {'deployment': {'truetype_font_dir': '/somewhere/fonts'}},
    ],
)
def test_a_deployment_setting_does_not_change_the_digest(
    nav_config_with: NavConfigWith, override: dict[str, Any]
) -> None:
    """How a deployment logs, where it keeps its files, how fast it walks a tree, and
    which fonts it draws with cannot move an offset by a pixel.

    A digest that shifted would report every result of that run as differently
    configured from the archive it belongs to.
    """
    assert _hash(nav_config_with, override) == _hash(nav_config_with)


def test_a_setting_that_can_change_a_result_does_change_the_digest(
    nav_config_with: NavConfigWith,
) -> None:
    """The exclusion is narrow: anything the pipeline reads still counts."""
    override = {'navigation': {'techniques': {'correlation_fft_upsample_factor': 256}}}
    assert _hash(nav_config_with, override) != _hash(nav_config_with)


def test_the_digest_is_stable_across_repeated_resolution(nav_config_with: NavConfigWith) -> None:
    """The same configuration resolves to the same digest every time."""
    assert _hash(nav_config_with) == _hash(nav_config_with)


def test_only_the_deployment_group_is_excluded() -> None:
    """The excluded set is exactly what was argued for, not a growing list.

    Every group added to it stops being able to distinguish two results, so growth
    wants the same argument made again rather than a quiet append.
    """
    assert sorted(HASH_EXCLUDED_GROUPS) == ['deployment']
