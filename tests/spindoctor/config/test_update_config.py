"""Tests for how :func:`load_nav_config` and :meth:`Config.update_config` load overrides.

A user override of one nested key must combine key-by-key with the packaged
defaults so sibling keys under the same sub-block survive (CODE-CFG-1).  The merge
itself is :func:`spindoctor.schema.layers.merge`, tested beside it; what is tested
here is what the loader adds to it.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from spindoctor.config import Config, load_nav_config
from spindoctor.nav_technique import RingEdgeNav
from spindoctor.nav_technique.confidence_config import shipped_techniques
from spindoctor.schema.layers import Layer


def test_update_config_preserves_sibling_defaults(tmp_path: Path) -> None:
    """A user override of one leaf keeps unrelated sibling defaults."""
    config = Config()
    config.read_config()
    agreement_sigma = config.navigation.orchestrator.ensemble.agreement_sigma

    user_path = tmp_path / 'user_config.yaml'
    user_path.write_text(
        'navigation:\n  orchestrator:\n    ensemble:\n      min_confidence: 0.1\n', encoding='utf-8'
    )
    config.update_config(user_path)

    assert config.navigation.orchestrator.ensemble.min_confidence == 0.1
    assert config.navigation.orchestrator.ensemble.agreement_sigma == agreement_sigma


def test_a_null_in_an_override_is_refused_naming_the_file_and_key(tmp_path: Path) -> None:
    """A null in a user override is refused at load, with its file and key path."""
    user_path = tmp_path / 'user_config.yaml'
    user_path.write_text(
        'navigation:\n  orchestrator:\n    ensemble:\n      min_confidence: null\n',
        encoding='utf-8',
    )
    config = Config()
    expected = f'{user_path}: navigation.orchestrator.ensemble.min_confidence: null is refused'
    with pytest.raises(ValueError, match=re.escape(expected)):
        config.update_config(user_path)


def test_a_section_given_as_a_scalar_is_refused(tmp_path: Path) -> None:
    """An override cannot replace a whole section with a value that is not a mapping."""
    user_path = tmp_path / 'user_config.yaml'
    user_path.write_text('navigation: 3\n', encoding='utf-8')
    config = Config()
    expected = f'{user_path}: navigation: expected a mapping'
    with pytest.raises(ValueError, match=re.escape(expected)):
        config.update_config(user_path)


def test_a_section_of_a_group_given_as_a_scalar_is_refused(tmp_path: Path) -> None:
    """An override cannot replace a section of a group with a value that is not a mapping."""
    user_path = tmp_path / 'user_config.yaml'
    user_path.write_text('deployment:\n  environment: 3\n', encoding='utf-8')
    expected = f'{user_path}: deployment.environment: expected a mapping'
    with pytest.raises(ValueError, match=re.escape(expected)):
        Config().update_config(user_path)


def test_a_nested_mapping_given_as_a_list_is_refused_before_a_later_layer_merges() -> None:
    """A list over the body-shape table is refused before a later layer can drop the catalog."""
    overrides = [
        Layer({'sky': {'bodies': {'shape': []}}}, label='first'),
        Layer({'sky': {'bodies': {'shape': {'MIMAS': {'crater_scale_km': 0.7}}}}}, label='second'),
    ]
    expected = 'first: sky.bodies.shape: expected a mapping'
    with pytest.raises(ValueError, match=re.escape(expected)):
        load_nav_config(overrides=overrides)


def test_an_optional_mapping_given_as_a_list_is_refused() -> None:
    """A list over the unreliable-column table is refused, since the table may only be null."""
    first: dict[str, object] = {'unreliable_edge_columns': []}
    second: dict[str, object] = {'unreliable_edge_columns': {'SUM2': 2}}
    overrides = [
        Layer({'instruments': {'cassini_iss': {'nac': first}}}, label='first'),
        Layer({'instruments': {'cassini_iss': {'nac': second}}}, label='second'),
    ]
    expected = 'first: instruments.cassini_iss.nac.unreliable_edge_columns: expected a mapping'
    with pytest.raises(ValueError, match=re.escape(expected)):
        load_nav_config(overrides=overrides)


def test_a_mapping_type_given_as_a_list_is_refused() -> None:
    """A list over the other-module level table is refused, since the table is a Mapping."""
    overrides = [
        Layer({'deployment': {'logging': {'other': []}}}, label='first'),
        Layer({'deployment': {'logging': {'other': {'default': 'INFO'}}}}, label='second'),
    ]
    expected = 'first: deployment.logging.other: expected a mapping'
    with pytest.raises(ValueError, match=re.escape(expected)):
        load_nav_config(overrides=overrides)


def test_a_union_of_mappings_given_as_a_list_is_refused() -> None:
    """A list over the source-image filter is refused, since both of its kinds are tables."""
    block = {'kind': 'ISOTROPIC_GAUSSIAN', 'enabled': True, 'sigma_px': 1.0}
    overrides = [
        Layer({'instruments': {'sim': {'source_image_filter': []}}}, label='first'),
        Layer({'instruments': {'sim': {'source_image_filter': block}}}, label='second'),
    ]
    expected = 'first: instruments.sim.source_image_filter: expected a mapping'
    with pytest.raises(ValueError, match=re.escape(expected)):
        load_nav_config(overrides=overrides)


def test_a_scalar_for_a_gain_table_that_allows_one_is_accepted() -> None:
    """A min_detectable_dn entry is one DN or a table by gain state, so a scalar parses."""
    nac: dict[str, object] = {'star_photometry': {'min_detectable_dn': {'FULL': 10.0}}}
    overrides = [Layer({'instruments': {'cassini_iss': {'nac': nac}}}, label='user')]
    config = load_nav_config(overrides=overrides)
    block = config.camera_block('cassini_iss', 'nac')
    assert block.star_photometry is not None
    assert block.star_photometry.min_detectable_dn['FULL'] == 10.0


def test_a_pair_for_a_margin_that_allows_one_is_accepted() -> None:
    """An extfov_margin_vu is a pair or a table by image height, so a pair parses."""
    nac: dict[str, object] = {'extfov_margin_vu': [100, 100]}
    overrides = [Layer({'instruments': {'cassini_iss': {'nac': nac}}}, label='user')]
    config = load_nav_config(overrides=overrides)
    block = config.camera_block('cassini_iss', 'nac')
    assert tuple(block.extfov_margin_vu) == (100, 100)


def test_a_section_at_its_ungrouped_path_is_refused(tmp_path: Path) -> None:
    """A section belongs under its group, so the same section at the top is unknown."""
    user_path = tmp_path / 'user_config.yaml'
    user_path.write_text('environment:\n  nav_results_root: /results\n', encoding='utf-8')
    expected = f"{user_path}: unknown keys: ['environment']"
    with pytest.raises(ValueError, match=re.escape(expected)):
        Config().update_config(user_path)


def test_sky_body_shape_is_refused_naming_the_file(tmp_path: Path) -> None:
    """Reject sky.body_shape and identify the override file in the error."""
    user_path = tmp_path / 'user_config.yaml'
    user_path.write_text(
        'sky:\n  body_shape:\n    MIMAS:\n      crater_scale_km: 0.7\n', encoding='utf-8'
    )
    expected = f"{user_path}: sky: unknown keys: ['body_shape']"
    with pytest.raises(ValueError, match=re.escape(expected)):
        Config().update_config(user_path)


def test_an_override_refused_by_a_typed_section_changes_nothing(tmp_path: Path) -> None:
    """A typed section refusing an override keeps the config, its overrides, and tuning."""
    config = Config()
    config.read_config()
    bodies = config.sky.bodies
    tuning = RingEdgeNav.tuning
    refused = tmp_path / 'refused.yaml'
    refused.write_text(
        'navigation:\n  techniques:\n    ring_edge:\n      tuning:\n'
        '        rotation_at_edge_fraction: 0.5\n'
        'sky:\n  bodies:\n    not_a_bodies_key: 1\n',
        encoding='utf-8',
    )
    with pytest.raises(ValueError, match='not_a_bodies_key'):
        config.update_config(refused)
    assert config.sky.bodies is bodies
    assert not config.override_paths
    assert RingEdgeNav.tuning is tuning


def test_an_unknown_section_is_refused_naming_the_file(tmp_path: Path) -> None:
    """A top-level section the navigator does not declare is refused at load."""
    user_path = tmp_path / 'user_config.yaml'
    user_path.write_text('fuzzy_satellites:\n  SATURN: [PAN]\n', encoding='utf-8')
    expected = f"{user_path}: unknown keys: ['fuzzy_satellites']"
    with pytest.raises(ValueError, match=re.escape(expected)):
        Config().update_config(user_path)


def test_a_reread_drops_the_files_merged_since(tmp_path: Path) -> None:
    """A reread starts again from the packaged files, so no override survives it."""
    config = Config()
    packaged = config.navigation.orchestrator.ensemble.min_confidence
    user_path = tmp_path / 'user_config.yaml'
    user_path.write_text(
        'navigation:\n  orchestrator:\n    ensemble:\n      min_confidence: 0.1\n', encoding='utf-8'
    )
    config.update_config(user_path)
    config.read_config(reread=True)
    assert config.navigation.orchestrator.ensemble.min_confidence == packaged
    assert config.override_paths == ()


def test_loading_a_configuration_leaves_the_techniques_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Loading builds a new object and changes nothing else, a technique's tuning included."""
    override = object()
    monkeypatch.setattr(RingEdgeNav, 'tuning', override)
    first = load_nav_config()
    assert load_nav_config() is not first
    assert RingEdgeNav.tuning is override


def _apply_technique_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, text: str) -> None:
    """Apply a ``techniques`` override, restoring every technique class afterwards.

    Parameters:
        tmp_path: A directory for the override file.
        monkeypatch: Restores the technique class attributes when the test ends.
        text: The override file's contents.
    """
    for technique in shipped_techniques():
        monkeypatch.setattr(technique, 'tuning', technique.tuning)
        monkeypatch.setattr(technique, 'confidence_spec', technique.confidence_spec)
    user_path = tmp_path / 'user_config.yaml'
    user_path.write_text(text, encoding='utf-8')
    Config().update_config(user_path)


def test_a_tuning_override_reaches_its_technique(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An accepted override of a technique's tuning is what the class then holds."""
    _apply_technique_override(
        tmp_path,
        monkeypatch,
        'navigation:\n  techniques:\n    ring_edge:\n      tuning:\n'
        '        gradient_ridge_refine: false\n',
    )
    assert RingEdgeNav.tuning.gradient_ridge_refine is False


def _min_confidence_layer(value: float, label: str) -> Layer:
    """Return a layer that sets the ensemble's minimum confidence."""
    return Layer(
        {'navigation': {'orchestrator': {'ensemble': {'min_confidence': value}}}}, label=label
    )


def test_with_layer_new_layer_wins() -> None:
    """The layer added by with_layer overrides the original's value."""
    original = Config(overrides=[_min_confidence_layer(0.1, 'first')])
    derived = original.with_layer(_min_confidence_layer(0.2, 'second'))
    assert derived.navigation.orchestrator.ensemble.min_confidence == 0.2


def test_with_layer_leaves_the_original_unchanged() -> None:
    """Deriving a configuration changes neither the original's values nor its hash."""
    original = Config(overrides=[_min_confidence_layer(0.1, 'first')])
    before = original.resolved_config_hash()
    original.with_layer(_min_confidence_layer(0.2, 'second')).ensure_loaded()
    assert original.navigation.orchestrator.ensemble.min_confidence == 0.1
    assert original.resolved_config_hash() == before


def test_with_layer_keeps_a_file_merged_into_the_original(tmp_path: Path) -> None:
    """A user file merged by update_config survives in the derived configuration."""
    user_path = tmp_path / 'user_config.yaml'
    user_path.write_text(
        'navigation:\n  orchestrator:\n    ensemble:\n      min_confidence: 0.1\n', encoding='utf-8'
    )
    original = Config()
    original.update_config(user_path)
    layer = Layer(
        {'navigation': {'orchestrator': {'ensemble': {'agreement_sigma': 3.5}}}}, label='x'
    )
    derived = original.with_layer(layer)
    assert derived.navigation.orchestrator.ensemble.min_confidence == 0.1
    assert derived.navigation.orchestrator.ensemble.agreement_sigma == 3.5
    assert derived.override_paths == (str(user_path),)
    derived.read_config(reread=True)
    assert derived.navigation.orchestrator.ensemble.min_confidence == 0.1
    assert derived.navigation.orchestrator.ensemble.agreement_sigma == 3.5
    assert derived.override_paths == (str(user_path),)


def test_with_layer_refuses_what_is_not_a_layer() -> None:
    """Anything but a Layer is refused at once, naming its type."""
    with pytest.raises(TypeError, match='not dict'):
        Config().with_layer({'navigation': {}})  # type: ignore[arg-type]


def test_with_layer_refuses_a_bad_key_naming_the_layer() -> None:
    """A bad key in the added layer is refused when the derived configuration is read."""
    derived = Config().with_layer(
        Layer({'navigation': {'orchestrator': {'ensemble': {'no_such_key': 1}}}}, label='my layer')
    )
    with pytest.raises(ValueError, match='my layer'):
        derived.ensure_loaded()


def test_with_layer_changes_the_hash() -> None:
    """The derived configuration's hash covers the added layer."""
    original = Config()
    derived = original.with_layer(_min_confidence_layer(0.2, 'second'))
    assert derived.resolved_config_hash() != original.resolved_config_hash()
