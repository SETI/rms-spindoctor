"""The typed scene: its declarations, its boundary classes, its ranges, and its reference.

Each test checks one seam the typed scene creates: that every field declares itself,
that a field's boundary class agrees with where the field sits in the types, that a
detector value has the catalog's range, that the rules the types carry refuse what
they should, that ``parse_scene`` returns the typed scene and leaves the mapping alone,
and that the generated reference lists every typed key under its block.
"""

import dataclasses
import math
import pickle
import re
import types
from typing import Annotated, Any, Union, get_args, get_origin, get_type_hints

import pytest
from pydantic.fields import FieldInfo
from tests.spindoctor.sim.scenes import body_scene, frame_scene, ring_system_block, star_entry

from spindoctor.config import DEFAULT_CONFIG
from spindoctor.config.sections_models import ShapeClass as NavigatorShapeClass
from spindoctor.sim.artifact_modes import ARTIFACT_MODES
from spindoctor.sim.instruments.resolvers import resolve_detector_defaults
from spindoctor.sim.instruments.schema_detector import BiasDn, Detector, VidiconChain
from spindoctor.sim.render.roll import roll_body
from spindoctor.sim.scene import boundary
from spindoctor.sim.scene import validate as validate_module
from spindoctor.sim.scene.declare import DECLARATION, declaration_of, optional, typed_blocks
from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.idealized import (
    BODY_SHAPE_KEYS,
    IdealizedBody,
    IdealizedStar,
    ShapeClass,
    body_km_per_pixel,
)
from spindoctor.sim.scene.reference import scene_reference
from spindoctor.sim.scene.truth import Scene, Star, scene_readout
from spindoctor.sim.scene.truth_atmosphere import HAZE_STRUCTURE_KEYS
from spindoctor.sim.scene.truth_body import Body
from spindoctor.sim.scene.truth_detector import DetectorOverride, Noise, NoiseVidicon
from spindoctor.sim.scene.validate import (
    clear_validation_cache,
    parse_body,
    parse_scene,
    validate_scene,
    validate_sim_params,
)

# A scene key the catalog declares under another name: the scene's key, then the
# catalog's.
_RENAMED_IN_CATALOG = {'gain_state': 'default_gain_state'}


def _without_none(annotation: Any) -> Any:
    """An optional annotation's other member, or the annotation itself."""
    if get_origin(annotation) not in (Union, types.UnionType):
        return annotation
    members = [member for member in get_args(annotation) if member is not type(None)]
    return members[0] if len(members) == 1 else annotation


def _typed_fields(cls: type, prefix: str = '') -> list[tuple[str, dataclasses.Field[Any]]]:
    """Every field of a typed block and of the blocks inside it, with its dotted path."""
    found: list[tuple[str, dataclasses.Field[Any]]] = []
    hints = get_type_hints(cls, include_extras=True)
    for item in dataclasses.fields(cls):
        path = f'{prefix}{item.name}'
        found.append((path, item))
        for record in typed_blocks(hints[item.name]).records:
            found += _typed_fields(record, f'{path}.')
    return found


def _idealized_field_names(cls: type) -> set[str]:
    """The fields a type takes from its idealized types, itself included."""
    return {
        item.name
        for base in cls.__mro__
        if base.__name__.startswith('Idealized') and dataclasses.is_dataclass(base)
        for item in dataclasses.fields(base)
    }


def _structural_classes(
    cls: type, holder: str, prefix: str = ''
) -> list[tuple[str, str, frozenset[str]]]:
    """Each field's path, its declared class, and the classes its place allows.

    A field of an idealized type is idealized.  A field a truth type adds to its
    idealized type is truth or test.  A field of a block with no idealized type takes
    the class of the field that holds the block.
    """
    idealized = _idealized_field_names(cls)
    has_idealized_type = bool(idealized)
    found: list[tuple[str, str, frozenset[str]]] = []
    hints = get_type_hints(cls, include_extras=True)
    for item in dataclasses.fields(cls):
        path = f'{prefix}{item.name}'
        declared = declaration_of(item).boundary
        if item.name in idealized:
            allowed = frozenset({'idealized'})
        elif has_idealized_type:
            allowed = frozenset({'truth', 'test'})
        else:
            allowed = frozenset({holder})
        found.append((path, declared, allowed))
        for record in typed_blocks(hints[item.name]).records:
            found += _structural_classes(record, declared, f'{path}.')
    return found


def test_every_typed_field_carries_a_declaration() -> None:
    """Every field of every typed block carries its declaration."""
    undeclared = [path for path, item in _typed_fields(Scene) if DECLARATION not in item.metadata]
    assert undeclared == []


def test_every_field_of_an_idealized_type_declares_itself_idealized() -> None:
    """A field an idealized type declares, at any depth, declares the idealized class."""
    wrong = [
        path
        for path, declared, allowed in _structural_classes(Scene, 'truth')
        if allowed == {'idealized'} and declared != 'idealized'
    ]
    assert wrong == []


def test_every_other_field_declares_the_class_its_place_gives() -> None:
    """A field a truth type adds, or a field of a truth block, declares truth or test."""
    wrong = [
        path
        for path, declared, allowed in _structural_classes(Scene, 'truth')
        if allowed != {'idealized'} and declared not in allowed
    ]
    assert wrong == []


def _catalog_pairs() -> list[tuple[type, str, type, str]]:
    """Each scene field the catalog's detector also declares: owner and key on each side."""
    catalog = get_type_hints(Detector, include_extras=True)
    vidicon = get_type_hints(VidiconChain, include_extras=True)
    pairs: list[tuple[type, str, type, str]] = []
    for owner in (DetectorOverride, Noise):
        for name in get_type_hints(owner):
            catalog_name = _RENAMED_IN_CATALOG.get(name, name)
            # The vidicon chain is a block of its own on both sides, compared key by key.
            if catalog_name in catalog and name != 'vidicon':
                pairs.append((owner, name, Detector, catalog_name))
    pairs += [(NoiseVidicon, name, VidiconChain, name) for name in vidicon]
    return pairs


def test_every_shared_detector_field_takes_the_catalog_type() -> None:
    """A scene field the catalog also declares is typed by the catalog's declaration."""
    differing = []
    for owner, name, catalog, catalog_name in _catalog_pairs():
        scene_type = _without_none(get_type_hints(owner, include_extras=True)[name])
        catalog_type = _without_none(get_type_hints(catalog, include_extras=True)[catalog_name])
        if name == 'bias_dn':
            # The catalog states a bias for each gain state, and a scene one value.
            catalog_type = BiasDn
        if scene_type != catalog_type:
            differing.append(f'{owner.__name__}.{name}')
    assert differing == []


def test_the_shared_fields_include_the_noise_block() -> None:
    """The pairs the type check walks include the noise block's catalog keys."""
    names = {name for owner, name, _, _ in _catalog_pairs() if owner is Noise}
    assert 'cosmic_ray_spread_px' in names


def test_the_shared_fields_include_the_renamed_gain_state() -> None:
    """The pairs the type check walks include the key the catalog calls by another name."""
    names = {name for owner, name, _, _ in _catalog_pairs() if owner is DetectorOverride}
    assert 'gain_state' in names


def test_a_psf_matched_to_the_navigator_refuses_a_kernel_key() -> None:
    """The navigator-matched PSF form is refused beside a key of the explicit kernel."""
    scene = frame_scene(optics={'psf': {'match_navigator': True, 'w': 0.1}})
    with pytest.raises(
        SimSceneValidationError, match=r"match_navigator is exclusive; drop \['w'\]"
    ):
        parse_scene(scene, source='probe')


def test_a_jitter_refuses_a_gaussian_and_a_discrete_track_together() -> None:
    """A jitter block carries a Gaussian track or discrete steps, not both."""
    jitter = {'sigma_px': 1.0, 'steps': [{'du_px': 1.0}]}
    scene = frame_scene(optics={'psf': {'match_navigator': True, 'jitter': jitter}})
    with pytest.raises(SimSceneValidationError, match='exclude each other'):
        parse_scene(scene, source='probe')


def test_a_psf_matched_to_the_navigator_accepts_a_jitter() -> None:
    """The navigator-matched PSF form may carry a jitter track."""
    scene = frame_scene(
        optics={'psf': {'match_navigator': True, 'jitter': {'sigma_px': 1.0, 'angle_deg': 90.0}}}
    )
    optics = parse_scene(scene, source='probe').optics
    assert optics is not None
    assert optics.psf is not None
    assert optics.psf.match_navigator is True
    assert optics.psf.jitter is not None
    assert optics.psf.jitter.sigma_px == 1.0
    assert optics.psf.jitter.angle_deg == 90.0
    assert optics.psf.jitter.angle_deg == 90.0


def test_a_smear_entry_refuses_an_unknown_object_class() -> None:
    """A smear entry's object class is one of the classes the renderer separates."""
    scene = frame_scene(optics={'smear': [{'dv_px': 1.0, 'object_class': 'moons'}]})
    with pytest.raises(
        SimSceneValidationError,
        match=r"optics\.smear\[0\]\.object_class: 'moons' is not one of "
        r"\['all', 'bodies', 'rings', 'stars'\]",
    ):
        parse_scene(scene, source='probe')


def test_a_ghost_refuses_a_negative_defocus_sigma() -> None:
    """A ghost's blur sigma is never negative."""
    scene = frame_scene(optics={'ghosts': [{'amplitude': 0.1, 'defocus_sigma': -1.0}]})
    with pytest.raises(
        SimSceneValidationError,
        match=r'optics\.ghosts\[0\]\.defocus_sigma: expected a non-negative number, got -1\.0',
    ):
        parse_scene(scene, source='probe')


def test_a_psf_wing_fraction_above_one_is_refused() -> None:
    """The Moffat wing's energy fraction lies in [0, 1]."""
    scene = frame_scene(optics={'psf': {'sigma_v': 1.0, 'w': 1.5}})
    with pytest.raises(
        SimSceneValidationError, match=r'optics\.psf\.w: expected a number in \[0, 1\], got 1\.5'
    ):
        parse_scene(scene, source='probe')


def test_a_set_of_published_truth_paths_is_refused() -> None:
    """``published_equals_truth`` takes a list, as a scene file writes it."""
    scene = frame_scene(published_equals_truth={'noise.read_noise_dn'})
    with pytest.raises(
        SimSceneValidationError, match=r'published_equals_truth: expected a list, got set'
    ):
        parse_scene(scene, source='probe')


def test_a_typed_block_instance_is_refused() -> None:
    """A block is a mapping, as a scene file writes it, never a typed instance."""
    scene = frame_scene()
    scene['detector'] = DetectorOverride(bias_dn=7.0)
    with pytest.raises(
        SimSceneValidationError,
        match=r'probe: detector: expected a mapping, a list, .*got Detector',
    ):
        validate_sim_params(scene, source='probe')


def test_a_generator_of_published_truth_paths_is_refused_unconsumed() -> None:
    """A generator is refused before the schema reads it, so it is not exhausted."""
    paths = (path for path in ['noise.read_noise_dn'])
    scene = frame_scene()
    scene['published_equals_truth'] = paths
    with pytest.raises(
        SimSceneValidationError, match=r'probe: published_equals_truth: expected a mapping'
    ):
        validate_sim_params(scene, source='probe')
    assert list(paths) == ['noise.read_noise_dn']


def test_an_empty_tuple_is_refused_after_the_empty_list_is_cached() -> None:
    """A warm cache for ``[]`` does not make ``()`` valid."""
    clear_validation_cache()
    validate_scene(frame_scene(published_equals_truth=[]), source='probe')
    with pytest.raises(
        SimSceneValidationError, match=r'probe: published_equals_truth: expected a list, got tuple'
    ):
        validate_scene(frame_scene(published_equals_truth=()), source='probe')


def test_a_changed_configuration_checks_a_cached_scene_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A scene validated under one configuration digest is validated again under another."""
    clear_validation_cache()
    calls: list[str] = []
    real_parse = validate_module.parse_scene

    def counting(raw: Any, *, source: str = 'sim_params') -> Any:
        calls.append(source)
        return real_parse(raw, source=source)

    monkeypatch.setattr(validate_module, 'parse_scene', counting)
    scene = frame_scene()
    monkeypatch.setattr(validate_module, 'configuration_digest', lambda: 'first')
    validate_scene(scene, source='probe')
    validate_scene(scene, source='probe')
    assert len(calls) == 1
    monkeypatch.setattr(validate_module, 'configuration_digest', lambda: 'second')
    validate_scene(scene, source='probe')
    assert len(calls) == 2


def test_parse_scene_returns_the_typed_scene() -> None:
    """The typed scene holds the values the mapping sets."""
    scene = parse_scene(frame_scene(noise={'read_noise_dn': 3.0}), source='probe')
    assert scene.noise == Noise(read_noise_dn=3.0)


def test_parse_scene_leaves_a_key_left_out_as_none() -> None:
    """A key the mapping leaves out is None in the typed scene, whatever its default."""
    scene = parse_scene(frame_scene(), source='probe')
    assert scene.offset_v is None


def test_parse_scene_leaves_the_mapping_unchanged() -> None:
    """Parsing reads the mapping and writes nothing into it."""
    raw = frame_scene(optics={'psf': {'match_navigator': True}})
    before = repr(raw)
    parse_scene(raw, source='probe')
    assert repr(raw) == before


def _page_sections(page: str) -> dict[str, str]:
    """The reference page's text under each heading, keyed by the heading."""
    lines = page.splitlines()
    sections: dict[str, list[str]] = {}
    current: list[str] | None = None
    for line, below in zip(lines, [*lines[1:], ''], strict=True):
        if line and below and set(below) == {'='} and len(below) == len(line):
            current = sections.setdefault(line, [])
        elif current is not None:
            current.append(line)
    return {heading: '\n'.join(text) for heading, text in sections.items()}


def _block_headings(
    cls: type, path: str = '', is_list: bool = False, tag: str | None = None
) -> list[tuple[str, type]]:
    """Each typed block's heading on the reference page, with the block's type."""
    if not path:
        heading = 'The top level'
    elif is_list:
        heading = f'Each entry of ``{path}``'
    else:
        heading = f'The ``{path}`` block'
    if tag is not None:
        heading += f' whose ``{tag}`` is ``{get_args(get_type_hints(cls)[tag])[0]}``'
    found = [(heading, cls)]
    hints = get_type_hints(cls, include_extras=True)
    for item in dataclasses.fields(cls):
        blocks = typed_blocks(hints[item.name])
        records, holds_list, member_tag = blocks.records, blocks.holds_entries, blocks.tag
        child = f'{path}.{item.name}' if path else item.name
        for record in records:
            found += _block_headings(record, child, holds_list, member_tag)
    return found


def _scene_key(cls: type, item: dataclasses.Field[Any]) -> str:
    """The key a scene writes for a field: its alias, such as ``from``, else its name."""
    hint = get_type_hints(cls, include_extras=True)[item.name]
    extras = get_args(hint)[1:] if get_origin(hint) is Annotated else ()
    aliases = [extra.alias for extra in extras if isinstance(extra, FieldInfo) and extra.alias]
    return aliases[0] if aliases else item.name


def test_the_reference_lists_every_typed_key_under_its_block() -> None:
    """The generated reference has a row for every key of a block, under that block."""
    sections = _page_sections(scene_reference())
    missing = [
        f'{heading}: {_scene_key(cls, item)}'
        for heading, cls in _block_headings(Scene)
        for item in dataclasses.fields(cls)
        if f'   * - ``{_scene_key(cls, item)}``' not in sections.get(heading, '')
    ]
    assert missing == []


def test_the_reference_gives_an_override_key_the_bodys_value_when_left_out() -> None:
    """A key of a body's ``nav_override`` keeps the body's value, even a required one."""
    section = _page_sections(scene_reference())['The ``bodies.nav_override`` block']
    assert 'required' not in section
    assert section.count("     - the body's value\n") == len(dataclasses.fields(IdealizedBody))


def test_an_optional_field_needs_a_default_or_its_absence_explained() -> None:
    """Declaring an optional key with neither a default nor a meaning for absence fails."""
    with pytest.raises(TypeError, match='gives default or when_absent'):
        optional('truth', 'A key.')


def test_a_field_without_a_declaration_is_refused() -> None:
    """Reading the declaration of a plain dataclass field fails."""

    @dataclasses.dataclass
    class Plain:
        """A dataclass whose field has no declaration."""

        key: int = 0

    with pytest.raises(TypeError, match='declared with required'):
        declaration_of(dataclasses.fields(Plain)[0])


def test_a_key_in_two_top_level_classes_fails_the_boundary_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A top-level key in two boundary classes fails the import-time check."""
    monkeypatch.setattr(
        boundary, 'TOP_LEVEL_TRUTH_KEYS', boundary.TOP_LEVEL_TRUTH_KEYS | {'expected'}
    )
    with pytest.raises(AssertionError, match=r"both truth and test: \['expected'\]"):
        boundary._assert_boundary_classification_complete()


def _binned_mode_with_own_gain_states(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give the Cassini NAC's 2x2 mode the gain states 4 and 5 alone."""

    def patched(instrument: str | None, binning: int) -> Detector:
        defaults = resolve_detector_defaults(instrument, binning)
        if binning == 2:
            return dataclasses.replace(
                defaults,
                gain_e_per_dn_by_state={4: 9.0, 5: 4.0},
                bias_dn={4: 17.0, 5: 17.0},
                bias_ls8b_dn={4: 12.0},
                default_gain_state=4,
            )
        return defaults

    monkeypatch.setattr('spindoctor.sim.scene.rules_detector.resolve_detector_defaults', patched)


def test_a_gain_state_only_the_selected_mode_catalogs_is_accepted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A gain state the binned mode offers passes, though the native table lacks it."""
    _binned_mode_with_own_gain_states(monkeypatch)
    scene = frame_scene(detector={'binning': 2, 'gain_state': 4})
    clear_validation_cache()
    assert validate_sim_params(scene) is scene


def test_a_gain_state_the_selected_mode_lacks_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A native gain state the binned mode does not offer is refused."""
    _binned_mode_with_own_gain_states(monkeypatch)
    scene = frame_scene(detector={'binning': 2, 'gain_state': 0})
    clear_validation_cache()
    with pytest.raises(SimSceneValidationError, match=r'Available states: \[4, 5\]\.'):
        validate_sim_params(scene)


@pytest.mark.parametrize(
    ('key', 'value', 'expected'),
    [
        ('semi_a_km', -3.0, 'a positive number'),
        ('semi_c_km', 0.0, 'a positive number'),
        ('range_km', 0.0, 'a positive number'),
        ('mesh_lumpiness', -0.1, 'a number in [0, 1]'),
        ('mesh_lumpiness', 1.5, 'a number in [0, 1]'),
        ('mesh_lumpiness', 4000.0, 'a number in [0, 1]'),
        ('mesh_n_lat', 0, 'an integer from 2 to 256'),
        ('mesh_n_lat', 257, 'an integer from 2 to 256'),
        ('mesh_n_lon', 2, 'an integer from 3 to 512'),
        ('mesh_n_lon', 513, 'an integer from 3 to 512'),
        ('mesh_seed', -1, 'an integer from 0 to 2147483647'),
        ('mesh_seed', 2147483648, 'an integer from 0 to 2147483647'),
        ('mesh_detail_octaves', -1, 'an integer from 0 to 8'),
        ('mesh_detail_octaves', 9, 'an integer from 0 to 8'),
        ('crater_fill', -0.1, 'a non-negative number'),
        ('anti_aliasing', 1.5, 'a number in [0, 1]'),
        ('ellipsoid_rms_residual_km', -1.0, 'a non-negative number'),
        ('crater_scale_km', -1.0, 'a non-negative number'),
        ('albedo_variation', 1.5, 'a number in [0, 1]'),
    ],
)
def test_a_body_key_outside_its_range_is_refused(key: str, value: float, expected: str) -> None:
    """A body key outside its range is refused with a message that states the range."""
    scene = body_scene(body={key: value})
    message = f'probe: bodies[0].{key}: expected {expected}, got {value!r}'
    with pytest.raises(SimSceneValidationError, match=re.escape(message)):
        parse_scene(scene, source='probe')


@pytest.mark.parametrize(
    ('key', 'expected'),
    [
        ('mesh_n_lat', 'an integer from 2 to 256'),
        ('mesh_n_lon', 'an integer from 3 to 512'),
        ('mesh_seed', 'an integer from 0 to 2147483647'),
        ('mesh_detail_octaves', 'an integer from 0 to 8'),
    ],
)
def test_a_400_digit_body_integer_is_refused_with_its_range(key: str, expected: str) -> None:
    """A 400-digit integer in an integer body key is refused with the key's range."""
    scene = body_scene(body={key: 10**400})
    with pytest.raises(
        SimSceneValidationError, match=re.escape(f'bodies[0].{key}: expected {expected}')
    ):
        parse_scene(scene, source='probe')


def test_a_star_refuses_a_psf_width_of_its_own() -> None:
    """A star has no PSF width of its own, so ``psf_sigma`` is an unknown key."""
    scene = frame_scene(stars=[star_entry(5.0, 5.0, 6.0, psf_sigma=1.0)])
    with pytest.raises(
        SimSceneValidationError, match=re.escape("stars[0]: unknown keys: ['psf_sigma']")
    ):
        parse_scene(scene, source='probe')


def test_a_transit_without_a_moon_or_a_shadow_is_refused() -> None:
    """A transit entry that sets neither a moon nor a shadow is refused."""
    scene = body_scene(body={'transits': [{}]})
    with pytest.raises(
        SimSceneValidationError,
        match=re.escape('bodies[0].transits[0]: a transit needs a moon, a shadow, or both'),
    ):
        parse_scene(scene, source='probe')


def test_an_atmosphere_without_a_haze_column_is_refused() -> None:
    """An atmosphere block with neither a haze model nor its scale height is refused."""
    scene = body_scene(body={'atmosphere': {'tau_ref': 1.0}})
    with pytest.raises(
        SimSceneValidationError,
        match=re.escape('bodies[0].atmosphere.scale_height_km: required unless haze_model is set'),
    ):
        parse_scene(scene, source='probe')


def test_a_star_refuses_a_smear_of_its_own() -> None:
    """A star has no smear of its own, so ``move_v`` is an unknown key."""
    scene = frame_scene(stars=[star_entry(5.0, 5.0, 6.0, move_v=1.0)])
    with pytest.raises(
        SimSceneValidationError, match=re.escape("stars[0]: unknown keys: ['move_v']")
    ):
        parse_scene(scene, source='probe')


@pytest.mark.parametrize(
    ('value', 'message'),
    [
        ([1.0], 'star_smear: expected a list of exactly 2 items'),
        ([1.0, 2.0, 3.0], 'star_smear: expected a list of exactly 2 items'),
        (['a', 1.0], 'star_smear[0]: expected a number'),
        ([float('nan'), 1.0], 'star_smear[0]: expected a finite number'),
    ],
)
def test_a_star_smear_that_is_not_two_finite_numbers_is_refused(
    value: list[Any], message: str
) -> None:
    """The scene's ``star_smear`` takes exactly two finite numbers."""
    with pytest.raises(SimSceneValidationError, match=re.escape(message)):
        parse_scene(frame_scene(star_smear=value), source='probe')


def test_an_integer_too_large_for_a_float_is_refused() -> None:
    """A 400-digit integer where a number belongs is refused, not raised as an overflow."""
    scene = body_scene(body={'semi_a_km': 10**400})
    with pytest.raises(SimSceneValidationError, match=r'bodies\[0\]\.semi_a_km: expected a number'):
        parse_scene(scene, source='probe')


def _ring_planet_scene() -> dict[str, Any]:
    """A scene whose ring system gives RHEA as its planet, meeting every rule."""
    scene = body_scene(
        body={
            'range_km': 1.0e6,
            'semi_a_km': 10.0,
            'semi_b_km': 10.0,
            'semi_c_km': 10.0,
            'sub_observer_lat_deg': 30.0,
            'rotation_z': 160.0,
        }
    )
    scene['sun'] = {'illumination_angle': 70.0, 'phase_angle': 40.0}
    ringlet = {'name': 'R', 'kind': 'ringlet', 'tau': 1.0, 'width_px': 4.0, 'orbit': {'a_px': 20.0}}
    scene['ring_system'] = ring_system_block(
        32.0,
        32.0,
        [ringlet],
        opening_deg_obs=30.0,
        node_deg=20.0,
        planet='RHEA',
        range_km=1.0e6,
    )
    return scene


def test_a_ring_planet_that_meets_every_rule_is_accepted() -> None:
    """The ring planet scene of the refusal tests below parses as it stands."""
    ring_system = parse_scene(_ring_planet_scene(), source='probe').ring_system
    assert ring_system is not None
    assert ring_system.planet == 'RHEA'


@pytest.mark.parametrize(
    ('path', 'value', 'expected'),
    [
        (
            ('ring_system', 'planet'),
            'DIONE',
            "ring_system.planet: 'DIONE' is not one of the bodies",
        ),
        (
            ('bodies', 0, 'center_v'),
            30.0,
            'bodies[0].center_v: the ring planet is centered on the ring system, at 32.0; got 30.0',
        ),
        (
            ('bodies', 0, 'center_u'),
            30.0,
            'bodies[0].center_u: the ring planet is centered on the ring system, at 32.0; got 30.0',
        ),
        (
            ('ring_system', 'range_km'),
            None,
            'ring_system.range_km: is required when the ring system has a planet',
        ),
        (
            ('bodies', 0, 'range_km'),
            2.0e6,
            'bodies[0].range_km: the ring planet stands at the ring system range_km, '
            '1000000.0; got 2000000.0',
        ),
        (
            ('bodies', 0, 'semi_c_km'),
            8.0,
            'bodies[0].semi_c_km: the ring planet has a circular equator, so semi_c_km '
            'equals semi_b_km (10.0); got 8.0',
        ),
        (
            ('bodies', 0, 'sub_observer_lat_deg'),
            20.0,
            'bodies[0].sub_observer_lat_deg: the ring planet has its pole on the ring pole, '
            'so sub_observer_lat_deg equals the opening angle toward the observer, 30.0; '
            'got 20.0',
        ),
        (
            ('bodies', 0, 'rotation_z'),
            180.0,
            'bodies[0].rotation_z: the ring planet has its pole on the ring pole, so '
            'rotation_z is 180 minus the node angle, 160.0 (modulo 360); got 180.0',
        ),
        (
            ('closest_planet',),
            'JUPITER',
            "closest_planet: must be the ring planet, 'RHEA', or be left out; got 'JUPITER'",
        ),
        (
            ('bodies', 0, 'limb_relief_rms'),
            0.02,
            'bodies[0].limb_relief_rms: the ring planet is drawn without limb relief, so '
            "limb_relief_rms is 0: the rings shadow the planet's smooth surface",
        ),
    ],
)
def test_a_ring_planet_that_breaks_a_rule_is_refused(
    path: tuple[str | int, ...], value: Any, expected: str
) -> None:
    """A ring planet that breaks one rule is refused, with a message that states the rule.

    Each case changes one key of a scene that meets every rule; ``None`` removes the key.
    """
    scene = _ring_planet_scene()
    block: Any = scene
    for step in path[:-1]:
        block = block[step]
    if value is None:
        del block[path[-1]]
    else:
        block[path[-1]] = value
    with pytest.raises(SimSceneValidationError, match=re.escape(f'probe: {expected}')):
        parse_scene(scene, source='probe')


def test_a_mesh_ring_planet_is_refused() -> None:
    """A ring planet drawn as a mesh is refused.

    A mesh body refuses ``sub_observer_lat_deg`` by itself, so the scene leaves the key
    out, and the shape rule is the first one broken by the planet.
    """
    scene = _ring_planet_scene()
    body = scene['bodies'][0]
    del body['sub_observer_lat_deg']
    body['shape_model'] = 'polyhedral_mesh'
    message = 'probe: bodies[0].shape_model: the ring planet is drawn as an ellipsoid'
    with pytest.raises(SimSceneValidationError, match=re.escape(message)):
        parse_scene(scene, source='probe')


def _navigable_ring_planet_scene(**body_keys: Any) -> dict[str, Any]:
    """The ring planet scene with a navigable ringlet and ``body_keys`` set on the planet."""
    scene = _ring_planet_scene()
    scene['ring_system']['features'][0]['navigable'] = True
    scene['bodies'][0].update(body_keys)
    return scene


def test_a_ring_planet_withheld_from_the_navigator_is_refused_with_a_navigable_feature() -> None:
    """A navigable ring feature needs the planet that carries the navigator's ring plane."""
    scene = _navigable_ring_planet_scene(navigable=False)
    message = 'probe: bodies[0].navigable: the ring planet is given to the navigator'
    with pytest.raises(SimSceneValidationError, match=re.escape(message)):
        parse_scene(scene, source='probe')


def test_a_ring_planet_renamed_by_its_nav_override_is_refused() -> None:
    """The navigator's name for the ring planet is the ring system's planet."""
    scene = _navigable_ring_planet_scene(nav_override={'name': 'TITAN'})
    message = "probe: bodies[0].nav_override.name: the ring planet is named 'RHEA'"
    with pytest.raises(SimSceneValidationError, match=re.escape(message)):
        parse_scene(scene, source='probe')


def test_a_ring_planet_made_a_mesh_by_its_nav_override_is_refused() -> None:
    """The navigator's ring planet is an ellipsoid."""
    scene = _navigable_ring_planet_scene(nav_override={'shape_model': 'polyhedral_mesh'})
    message = 'probe: bodies[0].nav_override.shape_model: the ring planet is an ellipsoid'
    with pytest.raises(SimSceneValidationError, match=re.escape(message)):
        parse_scene(scene, source='probe')


def test_a_withheld_ring_planet_is_accepted_without_a_navigable_feature() -> None:
    """With no navigable ring feature the navigator needs no ring plane, so no planet."""
    scene = _ring_planet_scene()
    scene['bodies'][0]['navigable'] = False
    assert parse_scene(scene, source='probe').ring_system is not None


def test_a_forced_orthographic_projection_is_refused_with_a_navigable_ring_feature() -> None:
    """The navigator's pinhole ring plane cannot predict rings drawn orthographically."""
    scene = _navigable_ring_planet_scene()
    scene['camera_projection'] = 'orthographic'
    message = 'probe: camera_projection: must not be orthographic while a ring feature'
    with pytest.raises(SimSceneValidationError, match=re.escape(message)):
        parse_scene(scene, source='probe')


def test_a_forced_orthographic_projection_is_accepted_without_a_navigable_ring_feature() -> None:
    """Rings that the navigator is not told about may be drawn orthographically."""
    scene = _ring_planet_scene()
    scene['camera_projection'] = 'orthographic'
    assert parse_scene(scene, source='probe').camera_projection == 'orthographic'


def test_a_closest_planet_that_is_the_ring_planet_is_accepted() -> None:
    """A scene that states ``closest_planet`` as its ring planet, in any case, parses."""
    scene = _ring_planet_scene()
    scene['closest_planet'] = 'rhea'
    assert parse_scene(scene, source='probe').closest_planet == 'rhea'


def test_an_unnamed_body_takes_the_name_its_position_gives() -> None:
    """A body that leaves its name out is named by its position in the list."""
    assert IdealizedBody().name_at(2) == 'SIM-BODY-3'


def test_an_unnamed_star_takes_the_name_its_position_gives() -> None:
    """A star that leaves its name out is named by its position in the list."""
    assert IdealizedStar().name_at(2) == 'SIM-3'


def test_a_star_axis_left_out_sits_at_the_frame_center() -> None:
    """A star that states only ``v`` sits at the center of the frame along u."""
    assert IdealizedStar(v=12.5).position_vu((100, 60)) == (12.5, 30.0)


def test_semi_axis_c_defaults_to_the_smaller_of_a_and_b() -> None:
    """A body that leaves semi-axis c out takes the smaller of semi-axes a and b."""
    assert Body(semi_a_km=20.0, semi_b_km=15.0, range_km=1.0).semi_axes_km() == (20.0, 15.0, 15.0)


@pytest.mark.parametrize('key', ['semi_a_px', 'semi_b_px', 'semi_c_px'])
def test_a_body_semi_axis_in_pixels_is_refused_as_unknown(key: str) -> None:
    """A body states its size in km, so a semi-axis key in pixels is refused as unknown."""
    raw = {'semi_a_km': 20.0, 'semi_b_km': 15.0, 'range_km': 1.0, key: 10.0}
    with pytest.raises(SimSceneValidationError, match=rf"probe: unknown keys: \['{key}'\]"):
        parse_body(raw, source='probe')


_OLD_FEATURE_KEYS: list[tuple[str, dict[str, Any]]] = [
    ('corr_px', {'albedo_texture': {'corr_px': 10.0}}),
    ('radius_px', {'transits': [{'moon': {'radius_px': 3.0}}]}),
    ('radius_px', {'transits': [{'shadow': {'radius_px': 3.0}}]}),
    ('scale_height_px', {'atmosphere': {'scale_height_px': 4.0, 'tau_ref': 1.0}}),
    (
        'ref_altitude_px',
        {'atmosphere': {'scale_height_km': 4.0, 'tau_ref': 1.0, 'ref_altitude_px': 1.0}},
    ),
    ('detached_px', {'atmosphere': {'scale_height_km': 4.0, 'tau_ref': 1.0, 'detached_px': 9.0}}),
    (
        'sigma_px',
        {
            'atmosphere': {
                'scale_height_km': 4.0,
                'tau_ref': 1.0,
                'cloud_blobs': [{'sigma_px': 2.0, 'sigma_km': 2.0, 'amplitude': 0.1}],
            }
        },
    ),
]


@pytest.mark.parametrize(('key', 'block'), _OLD_FEATURE_KEYS)
def test_a_body_feature_length_in_pixels_is_refused_as_unknown(
    key: str, block: dict[str, Any]
) -> None:
    """A body's feature lengths are in km, so a length spelled in pixels is refused as unknown."""
    raw = {'semi_a_km': 20.0, 'semi_b_km': 15.0, 'range_km': 1.0, **block}
    with pytest.raises(SimSceneValidationError, match=rf"unknown keys: \['{key}'\]"):
        parse_body(raw, source='probe')


@pytest.mark.parametrize(
    ('key', 'block'),
    [
        ('corr_km', {'albedo_texture': {'rms': 0.1}}),
        ('radius_km', {'transits': [{'moon': {'albedo_factor': 1.2}}]}),
        ('radius_km', {'transits': [{'shadow': {'darkness': 0.5}}]}),
    ],
)
def test_a_feature_block_without_its_km_length_is_refused(key: str, block: dict[str, Any]) -> None:
    """A feature length has no default, so a block or entry that is present states it."""
    raw = {'semi_a_km': 20.0, 'semi_b_km': 15.0, 'range_km': 1.0, **block}
    with pytest.raises(SimSceneValidationError, match=rf"missing required keys: \['{key}'\]"):
        parse_body(raw, source='probe')


def test_a_body_without_a_range_is_refused() -> None:
    """The range sets the body's size on the frame, so every body entry states it."""
    with pytest.raises(SimSceneValidationError, match=r"missing required keys: \['range_km'\]"):
        parse_body({'semi_a_km': 20.0, 'semi_b_km': 15.0}, source='probe')


def test_a_body_the_table_does_not_list_must_state_its_semi_axes() -> None:
    """A made-up body has no table radii, so it states semi-axes a and b."""
    with pytest.raises(SimSceneValidationError, match=r'probe: semi_b_km: is required unless'):
        parse_body({'name': 'MADEUP', 'semi_a_km': 20.0, 'range_km': 1.0}, source='probe')


def test_a_named_body_takes_the_table_radii_on_the_scene_axes() -> None:
    """Table radii a, b, c are the scene's semi-axes b, c, a: the pole is the table's c."""
    table = DEFAULT_CONFIG.sky.bodies.shape['HYPERION'].radii_km
    assert table is not None
    body = parse_body({'name': 'HYPERION', 'range_km': 1.0})
    assert body.semi_axes_km() == (table[2], table[0], table[1])


def test_a_stated_semi_axis_overrides_the_table() -> None:
    """A named body that states semi-axis a keeps the table's radii on the other axes."""
    table = DEFAULT_CONFIG.sky.bodies.shape['HYPERION'].radii_km
    assert table is not None
    body = parse_body({'name': 'HYPERION', 'range_km': 1.0, 'semi_a_km': 10.0})
    assert body.semi_axes_km() == (10.0, table[0], table[1])


def test_a_body_semi_axes_in_pixels_are_the_km_over_the_range_and_the_plate_scale() -> None:
    """A binned frame spans twice the angle per pixel, so a body spans half the pixels."""
    scene = parse_scene(
        frame_scene(
            bodies=[{'semi_a_km': 600.0, 'semi_b_km': 400.0, 'range_km': 2.0e6}],
            detector={'binning': 2},
        )
    )
    body = (scene.bodies or ())[0]
    km_per_pixel = body_km_per_pixel(scene, 0, scene_readout(scene))
    rad_per_px = 2.0 * math.radians(1.2376 / 3600.0)
    assert body.semi_axes_px(km_per_pixel)[0] == pytest.approx(
        600.0 / (2.0e6 * rad_per_px), rel=1e-4
    )


def test_a_plate_scale_override_sets_a_body_size_in_pixels() -> None:
    """The scene's plate scale, in arcsec per native pixel, replaces the camera's."""
    scene = parse_scene(
        frame_scene(
            bodies=[{'semi_a_km': 600.0, 'semi_b_km': 400.0, 'range_km': 2.0e6}],
            detector={'sky_pixel_scale_arcsec': 3.0},
        )
    )
    body = (scene.bodies or ())[0]
    km_per_pixel = body_km_per_pixel(scene, 0, scene_readout(scene))
    rad_per_px = math.radians(3.0 / 3600.0)
    assert body.semi_axes_px(km_per_pixel)[1] == pytest.approx(400.0 / (2.0e6 * rad_per_px))


def test_parse_body_returns_the_typed_body() -> None:
    """One body entry parses to the typed body that holds its values."""
    body = parse_body({'semi_a_km': 20.0, 'semi_b_km': 15.0, 'range_km': 1.0, 'crater_fill': 0.3})
    assert body == Body(semi_a_km=20.0, semi_b_km=15.0, range_km=1.0, crater_fill=0.3)


def test_parse_body_refuses_an_unknown_key() -> None:
    """A body entry with a key no body takes is refused with the scene's error."""
    with pytest.raises(SimSceneValidationError, match=r"probe: unknown keys: \['radius'\]"):
        parse_body(
            {'semi_a_km': 20.0, 'semi_b_km': 15.0, 'range_km': 1.0, 'radius': 4.0}, source='probe'
        )


def test_parse_body_refuses_an_explicit_null() -> None:
    """A body entry with a key set to null is refused, as it is inside a scene."""
    with pytest.raises(
        SimSceneValidationError,
        match=r'probe: atmosphere is null\. Leave the key out to take its default\.',
    ):
        parse_body(
            {'semi_a_km': 20.0, 'semi_b_km': 15.0, 'range_km': 1.0, 'atmosphere': None},
            source='probe',
        )


def test_parse_body_refuses_a_read_only_mapping_at_the_first_check() -> None:
    """A read-only body mapping is refused as not a dict, before its keys are read."""
    entry = types.MappingProxyType({'semi_a_km': 20.0, 'semi_b_km': 15.0, 'atmosphere': None})
    with pytest.raises(SimSceneValidationError, match=r'probe: expected a dict, got mappingproxy'):
        parse_body(entry, source='probe')  # type: ignore[arg-type]  # the refused type


def _mesh_entry(pose: Any) -> dict[str, Any]:
    """A mesh body entry posed by ``pose``."""
    return {
        'shape_model': 'polyhedral_mesh',
        'semi_a_km': 20.0,
        'semi_b_km': 15.0,
        'range_km': 1.0,
        'pose_euler_deg': pose,
    }


def test_parse_body_refuses_a_tuple_as_parse_scene_does() -> None:
    """A tuple pose, which ``parse_scene`` refuses, is refused by ``parse_body`` too."""
    with pytest.raises(
        SimSceneValidationError, match=r'probe: pose_euler_deg: expected a list, got tuple'
    ):
        parse_body(_mesh_entry((10.0, 20.0, 30.0)), source='probe')


def test_parse_body_refuses_a_key_that_is_not_a_string() -> None:
    """A body entry with a tuple key gets the key message, not an unknown-key one."""
    entry: Any = {'semi_a_km': 20.0, 'semi_b_km': 15.0, ('a', 'b'): 1.0}
    with pytest.raises(
        SimSceneValidationError, match=r'probe: expected a string or integer key, got tuple'
    ):
        parse_body(entry, source='probe')


def test_roll_body_turns_a_mesh_bodys_line_of_sight_angle() -> None:
    """The roll subtracts from the line-of-sight angle of a mesh body's pose."""
    turned = roll_body(parse_body(_mesh_entry([10.0, 20.0, 30.0])), roll_deg=15.0)
    assert turned.pose_euler_deg == (10.0, 20.0, 15.0)


def test_parse_scene_types_the_bodies_and_stars() -> None:
    """The typed scene holds each body and star as its typed entry."""
    scene = parse_scene(body_scene(stars=[star_entry(5.0, 5.0, 6.0)]), source='probe')
    assert scene.bodies is not None
    assert scene.stars is not None
    assert type(scene.bodies[0]) is Body
    assert type(scene.stars[0]) is Star


def test_the_haze_structure_keys_are_the_keys_the_column_lacks() -> None:
    """The structure keys are the atmosphere keys beyond the haze column's."""
    assert {
        'interior_ramp_amplitude',
        'ns_asymmetry_amplitude',
        'ns_falloff_ratio',
        'axis_tilt_deg',
        'sector_sharpness_gradient',
        'cloud_blobs',
    } == HAZE_STRUCTURE_KEYS


def test_a_tuple_in_an_artifact_mode_map_is_refused() -> None:
    """A mode's list parameter takes a list, as every typed block's list does."""
    scene = frame_scene(instrument='generic', artifacts={'cutout_window': {'rect': (0, 4, 0, 4)}})
    with pytest.raises(
        SimSceneValidationError,
        match=r'probe: artifacts\.cutout_window\.rect: expected a list, got tuple',
    ):
        parse_scene(scene, source='probe')


def test_an_unimplemented_artifact_mode_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """A mode the registry reserves without an implementation is refused by name."""
    reserved = dataclasses.replace(ARTIFACT_MODES['line_garble'], implemented=False)
    monkeypatch.setitem(ARTIFACT_MODES, 'line_garble', reserved)
    scene = frame_scene(instrument='generic', artifacts={'line_garble': {}})
    with pytest.raises(
        SimSceneValidationError,
        match=r"probe: artifacts\.line_garble: artifact mode 'line_garble' is not yet implemented",
    ):
        parse_scene(scene, source='probe')


def test_instrument_defaults_accepts_a_list_of_groups() -> None:
    """A list of group names is a valid instrument_defaults value."""
    scene = frame_scene(instrument='generic', artifacts={'instrument_defaults': ['noise']})
    artifacts = parse_scene(scene, source='probe').artifacts
    assert getattr(artifacts, 'instrument_defaults', None) == ('noise',)


def test_instrument_defaults_refuses_an_unknown_group() -> None:
    """A group name the switch does not know is refused with the names it knows."""
    scene = frame_scene(instrument='generic', artifacts={'instrument_defaults': ['dark']})
    with pytest.raises(
        SimSceneValidationError,
        match=r"probe: artifacts\.instrument_defaults\[0\]: 'dark' is not one of "
        r"\['cosmic_rays', 'detector_artifacts', 'noise', 'optics'\]",
    ):
        parse_scene(scene, source='probe')


def test_instrument_defaults_refuses_an_empty_list() -> None:
    """An empty group list is refused in favor of false."""
    scene = frame_scene(instrument='generic', artifacts={'instrument_defaults': []})
    with pytest.raises(
        SimSceneValidationError,
        match=r'probe: artifacts\.instrument_defaults: an empty list turns on no camera '
        r'defaults; write false',
    ):
        parse_scene(scene, source='probe')


def test_instrument_defaults_refuses_a_repeated_group() -> None:
    """A group named twice is refused."""
    scene = frame_scene(
        instrument='generic', artifacts={'instrument_defaults': ['noise', 'optics', 'noise']}
    )
    with pytest.raises(
        SimSceneValidationError,
        match=r'probe: artifacts\.instrument_defaults: names noise more than once',
    ):
        parse_scene(scene, source='probe')


def test_instrument_defaults_refuses_null() -> None:
    """A null instrument_defaults is refused, as every null scene value is."""
    scene = frame_scene(instrument='generic', artifacts={'instrument_defaults': None})
    with pytest.raises(
        SimSceneValidationError,
        match=r'probe: artifacts\.instrument_defaults is null\. '
        r'Leave the key out to take its default\.',
    ):
        parse_scene(scene, source='probe')


def test_the_scene_shape_class_matches_the_navigators() -> None:
    """The scene's shape classes are the navigator's, so a scene can name any of them."""
    assert get_args(ShapeClass) == get_args(NavigatorShapeClass)


@pytest.mark.parametrize('key', ['radii_km', 'spice_orbital_residual_km', 'min_blob_diameter_px'])
def test_a_body_definition_key_the_scene_never_passes_is_refused(key: str) -> None:
    """A key of the navigator's body definitions that a scene may not set is unknown."""
    scene = body_scene(body={key: 5.0})
    message = f'bodies[0]: unknown keys: [{key!r}]'
    with pytest.raises(SimSceneValidationError, match=re.escape(message)):
        parse_scene(scene, source='probe')


@pytest.mark.parametrize(
    ('block', 'message'),
    [
        ('body', "bodies[0]: unknown keys: ['km_per_pixel']"),
        ('ring_system', "ring_system: unknown keys: ['km_per_pixel']"),
        ('geometry', "ring_system.geometry: unknown keys: ['projection']"),
    ],
)
def test_a_removed_scale_or_projection_key_is_refused(block: str, message: str) -> None:
    """A body or ring system takes its km per pixel from its range, so the key is unknown."""
    feature = {'name': 'R', 'kind': 'ringlet', 'tau': 1.0, 'width_px': 4.0, 'orbit': {'a_px': 9.0}}
    if block == 'body':
        scene = body_scene(body={'km_per_pixel': 10.0})
    else:
        ring_system = ring_system_block(32.0, 32.0, [feature])
        if block == 'ring_system':
            ring_system['km_per_pixel'] = 10.0
        else:
            ring_system['geometry']['projection'] = 'perspective'
        scene = frame_scene(ring_system=ring_system)
    with pytest.raises(SimSceneValidationError, match=re.escape(message)):
        parse_scene(scene, source='probe')


def test_an_unknown_shape_class_hint_is_refused() -> None:
    """A shape class outside the four the navigator knows is refused."""
    scene = body_scene(body={'shape_class_hint': 'lumpy'})
    with pytest.raises(SimSceneValidationError, match=r'bodies\[0\]\.shape_class_hint'):
        parse_scene(scene, source='probe')


@pytest.mark.parametrize('key', BODY_SHAPE_KEYS)
def test_a_null_body_shape_attribute_is_refused(key: str) -> None:
    """A null body-shape attribute is refused, with the key to remove."""
    scene = body_scene(body={key: None})
    with pytest.raises(SimSceneValidationError, match=re.escape(f'bodies[0].{key} is null')):
        parse_scene(scene, source='probe')


def test_body_shape_attributes_on_an_unnamed_body_are_refused() -> None:
    """The navigator keys the attributes by name, so an unnamed body may not carry them."""
    scene = body_scene(body={'crater_scale_km': 2.0})
    del scene['bodies'][0]['name']
    with pytest.raises(SimSceneValidationError, match=r'bodies\[0\]\.crater_scale_km.*a name'):
        parse_scene(scene, source='probe')


def test_body_shape_attributes_in_a_nav_override_need_a_name_too() -> None:
    """An override's attributes are refused when neither the body nor the override has a name."""
    scene = body_scene(body={'nav_override': {'albedo_variation': 0.3}})
    del scene['bodies'][0]['name']
    with pytest.raises(SimSceneValidationError, match=r'bodies\[0\]\.albedo_variation.*a name'):
        parse_scene(scene, source='probe')


def test_a_refusal_by_a_dataclass_rule_carries_the_key_and_the_keys_it_reads() -> None:
    """A status that disagrees with the tier gives issues with the paths at fault and read."""
    scene = frame_scene(expected={'status': 'failed', 'confidence_tier': 'high'})
    with pytest.raises(SimSceneValidationError, match='disagree') as caught:
        parse_scene(scene, source='probe')
    issue = caught.value.issues[0]
    assert issue.path == 'expected.confidence_tier'
    assert set(issue.reads) == {'expected.status', 'expected.confidence_tier'}


def test_a_refusal_by_a_scene_rule_carries_the_key_and_the_keys_it_reads() -> None:
    """A binning the camera does not list gives the paths at fault and read."""
    scene = frame_scene(detector={'binning': 8})
    with pytest.raises(
        SimSceneValidationError, match='is not a readout mode listed for instrument'
    ) as caught:
        parse_scene(scene, source='probe')
    issue = caught.value.issues[0]
    assert issue.path == 'detector.binning'
    assert set(issue.reads) == {'detector.binning', 'instrument'}


def test_the_shutter_refusals_read_the_detector_model() -> None:
    """Both CCD shutter refusals depend on the detector model that selects the CCD chain."""
    for blocks in ({'exposure_sec': 1e-5}, {'size': (64, 2000)}):
        with pytest.raises(SimSceneValidationError, match='shutter offset') as caught:
            parse_scene(frame_scene(**blocks), source='probe')
        assert 'detector.detector_model' in caught.value.issues[0].reads


def test_a_refusal_keeps_its_text_and_issues_through_pickle() -> None:
    """A refusal sent between processes arrives with the same message and issues."""
    error = SimSceneValidationError.for_key('probe', 'broken', at='a.b', reads=['c'])
    copy = pickle.loads(pickle.dumps(error))
    assert str(copy) == 'probe: broken'
    assert copy.issues == error.issues
