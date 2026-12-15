"""Key inventory and information-boundary classification for sim scenes.

Every top-level and per-object key a scene may carry is inventoried here, and every
key is classified as idealized (information the production pipeline could know from
catalogs, SPICE, labels, or config: exposed to the navigator through
``obs.nav_params``), truth (nature's values, planted errors, variance knobs, and
contaminants: readable only by the image-side renderer), or test-only (read by the
integration tests and the validator, and by neither the renderer nor the navigator).

The top-level sets are derived from the typed scene: a key of
:class:`~spindoctor.sim.scene.idealized.IdealizedScene` is idealized, and a key that
:class:`~spindoctor.sim.scene.truth.Scene` adds is truth or test-only, as its field
declares.  The keys of a ``bodies`` or ``stars`` entry are derived the same way, from
the entry's idealized and truth types, and so are the keys of the ``ring_system`` block
and of each of its features.  The ``artifacts`` block is truth as a whole.  An
import-time assertion keeps the three top-level classes apart, and each block's two
classes apart.

:data:`TRUTH_KEYS` is the machine-readable truth set the ObsSim boundary filter strips
and the structural boundary test iterates; the test-only keys are likewise stripped
from the navigator view (default-deny), so they never reach the navigator either.
:func:`build_nav_params` builds the filtered navigator view from the classification.
"""

import copy
import dataclasses
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, TypeVar, cast, get_args, get_type_hints

from spindoctor.sim.instruments.schema import canonical_filter_elements
from spindoctor.sim.scene.declare import Boundary, declaration_of, typed_blocks
from spindoctor.sim.scene.fields import DEFAULT_BINNING, value_or
from spindoctor.sim.scene.idealized import (
    IdealizedBody,
    IdealizedScene,
    IdealizedStar,
    NavigatorScene,
    body_range_km,
    ring_km_per_pixel,
)
from spindoctor.sim.scene.idealized_ring import (
    IdealizedRingFeature,
    IdealizedRingFeatureEntry,
    IdealizedRingSystem,
)
from spindoctor.sim.scene.truth import Scene, Star, scene_readout
from spindoctor.sim.scene.truth_body import Body
from spindoctor.sim.scene.truth_ring import RingFeatureEntry, RingSystem
from spindoctor.sim.shared.ring_layout import ring_system_reach_px

if TYPE_CHECKING:  # pragma: no cover - typing-only import
    from _typeshed import DataclassInstance

_Idealized = TypeVar('_Idealized', bound='DataclassInstance')

__all__ = [
    'PLANTED_POINTING_KEYS',
    'TOP_LEVEL_IDEALIZED_KEYS',
    'TOP_LEVEL_KEYS',
    'TOP_LEVEL_TEST_ONLY_KEYS',
    'TOP_LEVEL_TRUTH_KEYS',
    'TRUTH_KEYS',
    'build_nav_params',
]


def _top_level_keys(boundary: Boundary) -> frozenset[str]:
    """The top-level keys of one boundary class.

    A field of :class:`~spindoctor.sim.scene.idealized.IdealizedScene` is idealized.
    A field :class:`~spindoctor.sim.scene.truth.Scene` adds belongs to the class its
    declaration gives, which is truth or test.

    Parameters:
        boundary: The boundary class.

    Returns:
        The keys of that class.
    """
    idealized = {item.name for item in dataclasses.fields(IdealizedScene)}
    if boundary == 'idealized':
        return frozenset(idealized)
    return frozenset(
        item.name
        for item in dataclasses.fields(Scene)
        if item.name not in idealized and declaration_of(item).boundary == boundary
    )


# Top-level idealized keys: frame identity, emulated-instrument configuration, and
# epoch and timing values the production pipeline reads from labels and published
# models.
TOP_LEVEL_IDEALIZED_KEYS: frozenset[str] = _top_level_keys('idealized')

# Top-level truth keys: the planted pointing error the navigator must recover, the RNG
# realizations, and the contaminant and noise blocks.  Three values inside the 'detector'
# block are published: build_nav_params echoes the readout binning, the gain state, and the
# filter, which a real frame's label states, as top-level 'binning', 'gain_state', and
# 'filter' keys of the navigator view.
TOP_LEVEL_TRUTH_KEYS: frozenset[str] = _top_level_keys('truth')

# Top-level test-only keys: the scene's expected navigation outcome, read only by the
# sim integration suite's assertion machinery, and the truth paths the author declares
# equal to the published instrument_config on purpose, read only by the validator's
# truth-echo check.  The boundary filter's default-deny keeps them out of 'nav_params'
# alongside the truth keys.
TOP_LEVEL_TEST_ONLY_KEYS: frozenset[str] = _top_level_keys('test')

# Every top-level key a scene may carry.
TOP_LEVEL_KEYS: frozenset[str] = (
    TOP_LEVEL_IDEALIZED_KEYS | TOP_LEVEL_TRUTH_KEYS | TOP_LEVEL_TEST_ONLY_KEYS
)

# The planted pointing keys: the navigated frame applies them, and an offset-free
# render zeroes them and leaves them out of its cache key.
PLANTED_POINTING_KEYS: tuple[str, ...] = ('offset_v', 'offset_u', 'offset_rotation_deg')


def _field_names(cls: type) -> frozenset[str]:
    """The keys a typed block declares."""
    return frozenset(item.name for item in dataclasses.fields(cls))


# The object blocks of the scene, each a list of entries: block name -> (allowed,
# idealized, truth).  An entry's idealized keys are the fields of its idealized type,
# and its truth keys are the fields its truth type adds.  A body's 'nav_override' is a
# truth key whose VALUES are what the navigator believes, so build_nav_params overlays
# them onto the body and drops the key; the overridden true values never cross.  A
# body's 'navigable' is a truth key too: build_nav_params drops a body set false, and
# the view of a body that crosses lacks the field.  Rings
# are not an object block: the optical-depth ring system is a single mapping (shared
# projection geometry plus a feature list) with its own two-level classification below.
_OBJECT_BLOCKS: dict[str, tuple[frozenset[str], frozenset[str], frozenset[str]]] = {
    block: (
        _field_names(truth),
        _field_names(idealized),
        _field_names(truth) - _field_names(idealized),
    )
    for block, idealized, truth in (
        ('bodies', IdealizedBody, Body),
        ('stars', IdealizedStar, Star),
    )
}


def _entry_field_names(entry: Any) -> frozenset[str]:
    """The keys of every member of a tagged union of entry types."""
    members = typed_blocks(entry).records
    return frozenset().union(*(_field_names(member) for member in members))


# The ring_system block.  Unlike the object blocks above it is a mapping (the shared
# projection geometry plus a feature list), so its keys are classified at two levels:
# the block's own keys, from its idealized and truth types, and each feature's keys,
# from the members of the feature unions.  A feature's 'navigable' flag drives the
# boundary filter: a feature that is not navigable is dropped from nav_params entirely,
# so the rendered system is full of structure the navigator was never told about.
_RING_SYSTEM_IDEALIZED_KEYS: frozenset[str] = _field_names(IdealizedRingSystem)
_RING_SYSTEM_KEYS: frozenset[str] = _field_names(RingSystem)
_RING_SYSTEM_TRUTH_KEYS: frozenset[str] = _RING_SYSTEM_KEYS - _RING_SYSTEM_IDEALIZED_KEYS
_RING_FEATURE_IDEALIZED_KEYS: frozenset[str] = _entry_field_names(IdealizedRingFeatureEntry)
_RING_FEATURE_KEYS: frozenset[str] = _entry_field_names(RingFeatureEntry)
_RING_FEATURE_TRUTH_KEYS: frozenset[str] = _RING_FEATURE_KEYS - _RING_FEATURE_IDEALIZED_KEYS

# Each feature kind's idealized type, which the kind's truth-bearing type extends.
_IDEALIZED_FEATURE_TYPES: dict[str, type[IdealizedRingFeature]] = {
    get_args(get_type_hints(member)['kind'])[0]: member
    for member in typed_blocks(IdealizedRingFeatureEntry).records
}


# The machine-readable truth-key set the ObsSim boundary filter strips and
# the structural boundary test iterates.  Per-object-block entries use dotted
# '<block>.<key>' paths ('ring_system.features.<key>' for the two-level
# feature entries); top-level entries are bare key names.
TRUTH_KEYS: frozenset[str] = (
    frozenset(TOP_LEVEL_TRUTH_KEYS)
    | frozenset(
        f'{block}.{key}'
        for block, (_allowed, _idealized, truth) in _OBJECT_BLOCKS.items()
        for key in truth
    )
    | frozenset(f'ring_system.{key}' for key in _RING_SYSTEM_TRUTH_KEYS)
    | frozenset(f'ring_system.features.{key}' for key in _RING_FEATURE_TRUTH_KEYS)
)


def _assert_boundary_classification_complete() -> None:
    """Every scene key must have exactly one boundary class.

    The three top-level classes share no key.  Every key of an object block, of the ring
    system, and of a ring feature is classified idealized or truth, and never both.  Runs
    at import so a schema change that adds a key without classifying it fails everything
    loudly, not just one test.
    """
    classes = {
        'idealized': TOP_LEVEL_IDEALIZED_KEYS,
        'truth': TOP_LEVEL_TRUTH_KEYS,
        'test': TOP_LEVEL_TEST_ONLY_KEYS,
    }
    for first, second in (('idealized', 'truth'), ('idealized', 'test'), ('truth', 'test')):
        shared = classes[first] & classes[second]
        assert not shared, f'top-level keys classified both {first} and {second}: {sorted(shared)}'
    blocks: dict[str, tuple[frozenset[str], frozenset[str], frozenset[str]]] = {
        **_OBJECT_BLOCKS,
        'ring_system': (_RING_SYSTEM_KEYS, _RING_SYSTEM_IDEALIZED_KEYS, _RING_SYSTEM_TRUTH_KEYS),
        'ring_system.features': (
            _RING_FEATURE_KEYS,
            _RING_FEATURE_IDEALIZED_KEYS,
            _RING_FEATURE_TRUTH_KEYS,
        ),
    }
    for block, (allowed, idealized, truth) in blocks.items():
        overlap = idealized & truth
        assert not overlap, f'{block} keys classified both idealized and truth: {sorted(overlap)}'
        unclassified = allowed - (idealized | truth)
        assert not unclassified, f'{block} keys with no boundary class: {sorted(unclassified)}'


_assert_boundary_classification_complete()


def build_nav_params(scene: Scene) -> NavigatorScene:
    """Build the navigator view of a scene.

    This is the information boundary (the independence guarantee of the
    simulator-realism program).  The view is a
    :class:`~spindoctor.sim.scene.idealized.NavigatorScene`, built from the fields of
    the idealized types alone, so a truth field cannot reach it: a field crosses only
    when its type is idealized.  For bodies, a ``nav_override`` is overlaid first, so
    the navigator sees the geometry it *believes* without learning the true values
    underneath.  A star flagged ``navigable: false`` is dropped entirely, so the flag
    of every star that crosses is true and tells the navigator only that the star
    crosses.  A body flagged ``navigable: false`` is dropped entirely too, and since a
    body's flag is a truth field, the view's bodies do not carry it.  A ring feature
    crosses only when flagged ``navigable: true``.  The view's types are
    frozen, and each top-level value is a deep copy, so navigator-side code cannot
    mutate the renderer's scene.

    Two values that the projection rule reads cross as well: the render's explicit
    oversampling factor, and the reach of the whole ring system.  The renderer picks a
    body's or the ring system's projection from them, and the navigator picks it by the same
    rule.

    Four values from the truth-side ``detector`` block cross: the readout binning (1
    when the scene sets none), the plate scale (None when the scene sets none), the gain
    state, and the filter.  A real frame's label
    states all three, so a real pipeline always knows them.  The filter crosses in the
    spelling of a label, its elements upper-cased and joined by ``+`` without spaces.
    The rest of the block stays behind.

    A key that ``nav_override`` leaves out keeps the body's own value.

    Parameters:
        scene: The typed scene (the renderer's input).

    Returns:
        The navigator view exposed as ``obs.nav_params``.
    """
    top_level = {
        name: copy.deepcopy(getattr(scene, name))
        for name in TOP_LEVEL_IDEALIZED_KEYS - {'bodies', 'stars', 'ring_system'}
    }
    detector = scene.detector
    # The readout binning, the gain state, and the filter are commanded settings that a
    # real frame's label states, so the navigator may know them; the rest of the detector
    # block stays behind (#993, #899).
    binning = DEFAULT_BINNING if detector is None else value_or(detector.binning, DEFAULT_BINNING)
    gain_state = None if detector is None else detector.gain_state
    plate_scale = None if detector is None else detector.sky_pixel_scale_arcsec
    # The scene accepts a filter combination in loose spellings; a real label states the
    # canonical form, so that is what the navigator receives.
    raw_filter = None if detector is None else detector.filter
    filter_name = None if raw_filter is None else '+'.join(canonical_filter_elements(raw_filter))
    # The renderer picks one projection for the whole ring system from the reach of its
    # farthest edge, the features that are not navigable included.  The navigator is told
    # that reach and not the features.
    whole_system_reach = (
        None
        if scene.ring_system is None
        else ring_system_reach_px(
            scene.ring_system.features or (),
            km_per_pixel=ring_km_per_pixel(scene, scene_readout(scene)),
        )
    )
    view = NavigatorScene(
        **top_level,
        bodies=_navigator_bodies(scene.bodies or ()),
        stars=tuple(
            _idealized_part(IdealizedStar, star)
            for star in scene.stars or ()
            if star.navigable is not False
        ),
        ring_system=None
        if scene.ring_system is None
        else _navigator_ring_system(scene.ring_system),
        binning=binning,
        sky_pixel_scale_arcsec=plate_scale,
        gain_state=gain_state,
        filter=filter_name,
        oversample=scene.oversample,
        ring_system_reach_px=whole_system_reach,
    )
    return _with_shifted_ranges(view, scene.bodies or ())


def _with_shifted_ranges(view: NavigatorScene, bodies: Sequence[Body]) -> NavigatorScene:
    """The view, with each shifted body's range stated when it leaves its range out.

    A body without a range sits where its position in the full ``bodies`` list puts it.
    A body that follows a withheld one has a different position in the view, so its
    range is stated here, from the position it has in the scene.

    Parameters:
        view: The navigator view, with each withheld body left out.
        bodies: The typed bodies, in scene order.

    Returns:
        ``view``, or a copy with the ranges of the shifted bodies stated.
    """
    kept = [index for index, body in enumerate(bodies) if body.navigable is not False]
    shifted = [
        (position, index)
        for position, index in enumerate(kept)
        if position != index and (view.bodies or ())[position].range_km is None
    ]
    if not shifted:
        return view
    listed = list(view.bodies or ())
    for position, index in shifted:
        listed[position] = dataclasses.replace(
            listed[position],
            range_km=body_range_km(view, position, view.readout(), order=index),
        )
    return dataclasses.replace(view, bodies=tuple(listed))


def _idealized_part(cls: type[_Idealized], value: _Idealized) -> _Idealized:
    """The fields of an idealized type, read from a value of it or of a type extending it.

    Parameters:
        cls: The idealized type.
        value: The value, whose truth-bearing type extends ``cls``.

    Returns:
        A ``cls`` holding only ``cls``'s fields, each a deep copy.
    """
    return cls(
        **{item.name: copy.deepcopy(getattr(value, item.name)) for item in dataclasses.fields(cls)}
    )


def _navigator_bodies(bodies: Sequence[Body]) -> tuple[IdealizedBody, ...]:
    """The navigator's view of the scene's bodies, each withheld body left out.

    An unnamed body takes its name from its position in the scene's list, so a body that
    follows a withheld one gets the name of its scene position here, which keeps its name
    equal to the one the renderer records.

    Parameters:
        bodies: The typed bodies, in scene order.

    Returns:
        The views of the bodies that are told to the navigator, in scene order.
    """
    views: list[IdealizedBody] = []
    for index, body in enumerate(bodies):
        if body.navigable is False:
            continue
        view = _navigator_body(body)
        if view.name is None and index != len(views):
            view = dataclasses.replace(view, name=view.name_at(index))
        views.append(view)
    return tuple(views)


def _navigator_body(body: Body) -> IdealizedBody:
    """A body as the navigator sees it, with its ``nav_override`` applied.

    Parameters:
        body: The typed body.

    Returns:
        The body's idealized fields, each one that the override sets replaced by the
        override's value.
    """
    idealized = _idealized_part(IdealizedBody, body)
    override = body.nav_override
    if override is None:
        return idealized
    return dataclasses.replace(
        idealized,
        **{
            item.name: copy.deepcopy(getattr(override, item.name))
            for item in dataclasses.fields(IdealizedBody)
            if getattr(override, item.name) is not None
        },
    )


def _navigator_ring_system(ring_system: RingSystem) -> IdealizedRingSystem:
    """The navigator view of the ``ring_system`` block.

    Block-level idealized keys (the shared projection geometry, range, pixel
    scale, phase angle) pass through.  Features cross only when flagged
    ``navigable: true`` (the default is false), so the rendered system is full of
    structure the navigator was never told about -- the distractor regime the ring
    system exists to produce.  A crossing feature keeps only the fields of its
    kind's idealized type (kind, shape, catalog orbit, tau, and the declared orbit
    uncertainty), never the photometric truth (albedo, phase_g) or the planted
    ``orbit_error`` -- the navigator knows the error bars, never the drawn error
    values.

    Parameters:
        ring_system: The typed ``ring_system`` block (renderer input).

    Returns:
        The block exposed as ``nav_params.ring_system``.
    """
    features = cast(
        tuple[IdealizedRingFeatureEntry, ...],
        tuple(
            _idealized_part(_IDEALIZED_FEATURE_TYPES[feature.kind], feature)
            for feature in ring_system.features or ()
            if feature.navigable is True
        ),
    )
    block = {
        item.name: copy.deepcopy(getattr(ring_system, item.name))
        for item in dataclasses.fields(IdealizedRingSystem)
        if item.name != 'features'
    }
    return IdealizedRingSystem(**block, features=features)
