"""The compositing step of the radiance stage: the bodies and the ring system, far to near.

The radiance stage (:mod:`spindoctor.sim.render.radiance.compose`) places the bodies
and the ring system on the render grid, and :func:`composite_stack` paints them into
the signal plane far to near.  Each body goes over the image by its coverage, after its
own translucent halo, and the optical-depth ring system goes in pixel by pixel at its
own depth between them.  :func:`ring_screen_op` builds the application of the ring
screen to a set of pixels, and :func:`apply_screen_op` applies it.  The ``check_*``
functions enforce the depth contract behind every ordering decision -- objects that
overlap inside the frame must ALL carry an explicit scene ``range_km``, or their stacking
would be a silent guess and the scene fails loudly.  An overlap confined to the render
margin around the frame is exempt, so widening the margin leaves the set of refused
scenes as it was.  :func:`occlude_point_sources` dims the stars
behind the stack, and :func:`bodies_and_rings_layers` replays the stack class by class
for differential smear.

Everything here operates on placed and rendered geometry handed in by the radiance
stage (placed bodies, painted masks, halo screens, ring maps); no scene mapping is read
directly.
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from spindoctor.sim.render.bodies.atmosphere import HaloScreen
from spindoctor.sim.render.bodies.placement import BodyCoverage, UncoveredFraction
from spindoctor.sim.render.bodies.render import render_single_body
from spindoctor.sim.render.rings.render import RingSystemMaps
from spindoctor.sim.render.rings.shadows import RingShadowCaster
from spindoctor.sim.render.roll import Pointing
from spindoctor.sim.render.stages import SimFrame
from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.truth_body import Body
from spindoctor.sim.shared.lighting import BodyLight
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType, NDArrayIntType

__all__ = [
    'Composite',
    'PlacedBody',
    'ScreenOp',
    'apply_screen_op',
    'bodies_and_rings_layers',
    'check_depth_ambiguity',
    'check_halo_ambiguity',
    'check_ring_system_ambiguity',
    'composite_stack',
    'occlude_point_sources',
    'ring_screen_op',
]

# Image rows a screen op composites at a time.
_SCREEN_STRIP_ROWS = 256


@dataclass(frozen=True)
class ScreenOp:
    """One application of the ring screen over the composed image.

    Applied to the ``(box_v, box_u)`` view of the frame as ``view[mask] =
    intensity[mask] + transmission[mask] * view[mask]`` (the screen is
    identity outside its box).

    Parameters:
        box_v: Frame rows the op is restricted to.
        box_u: Frame columns the op is restricted to.
        mask: Box-sized mask of the pixels the screen composites over.
        intensity: Box-sized emission map.
        transmission: Box-sized per-pixel background transmission.
    """

    box_v: slice
    box_u: slice
    mask: NDArrayBoolType
    intensity: NDArrayFloatType
    transmission: NDArrayFloatType


def ring_screen_op(ring_maps: RingSystemMaps, pixels: NDArrayBoolType) -> ScreenOp:
    """The application of the ring screen to some of the frame's pixels.

    Parameters:
        ring_maps: The rendered ring-system maps.
        pixels: The frame pixels the ring composites over.

    Returns:
        The screen op over the whole frame, restricted to ``pixels``.
    """
    full = slice(None)
    return ScreenOp(
        box_v=full,
        box_u=full,
        mask=pixels,
        intensity=ring_maps.intensity,
        transmission=ring_maps.transmission,
    )


def apply_screen_op(img: NDArrayFloatType, op: ScreenOp) -> None:
    """Composite a screen op over the image in place.

    Parameters:
        img: The image.
        op: The screen op.
    """
    view = img[op.box_v, op.box_u]
    # A strip of rows at a time, which keeps the gathered temporaries small when the
    # screen covers most of an oversampled frame.  Each pixel is composited on its
    # own, so the strips give the same bits as one pass.
    for start in range(0, view.shape[0], _SCREEN_STRIP_ROWS):
        rows = slice(start, start + _SCREEN_STRIP_ROWS)
        mask = op.mask[rows]
        strip = view[rows]
        strip[mask] = op.intensity[rows][mask] + op.transmission[rows][mask] * strip[mask]


def check_depth_ambiguity(
    painted_items: list[tuple[str, NDArrayBoolType, bool]],
    item_label: str,
    item_mask: NDArrayBoolType,
    explicit_depth: bool,
) -> None:
    """Fail when overlapping bodies are stacked without explicit depths.

    ``range_km`` is the compositing depth.  Two bodies whose painted pixels
    overlap must both carry an explicit scene ``range_km``, or their stacking
    order would be a silent guess; a scene that leaves it off an overlapping
    body is malformed and fails loudly here.  Non-overlapping bodies need
    no ranges: their paint order is unobservable.

    Parameters:
        painted_items: ``(label, painted mask, explicit range_km?)`` for
            every body already painted, in render order.
        item_label: Name of the body just painted.
        item_mask: Pixels the body just painted.
        explicit_depth: Whether the body carries an explicit ``range_km``.

    Raises:
        spindoctor.sim.scene.errors.SimSceneValidationError: If the new
            object overlaps a painted one and either of the pair lacks an
            explicit ``range_km``.
    """
    if not item_mask.any():
        return
    for other_label, other_mask, other_explicit in painted_items:
        if explicit_depth and other_explicit:
            continue
        if np.any(item_mask & other_mask):
            raise SimSceneValidationError(
                f'objects {other_label!r} and {item_label!r} overlap but do not both '
                f'carry an explicit range_km; set range_km on both to order them'
            )


def _halo_screens_overlap(screen_a: HaloScreen, screen_b: HaloScreen) -> bool:
    """Whether two halo screens carry haze on any common pixel.

    Each screen's mask is box-sized, so the test intersects the two bounding
    boxes and compares the corresponding mask windows.

    Parameters:
        screen_a: One halo screen.
        screen_b: The other halo screen.

    Returns:
        True when the screens' masked pixels intersect.
    """
    v_lo = max(screen_a.box_v.start, screen_b.box_v.start)
    v_hi = min(screen_a.box_v.stop, screen_b.box_v.stop)
    u_lo = max(screen_a.box_u.start, screen_b.box_u.start)
    u_hi = min(screen_a.box_u.stop, screen_b.box_u.stop)
    if v_lo >= v_hi or u_lo >= u_hi:
        return False
    window_a = screen_a.mask[
        v_lo - screen_a.box_v.start : v_hi - screen_a.box_v.start,
        u_lo - screen_a.box_u.start : u_hi - screen_a.box_u.start,
    ]
    window_b = screen_b.mask[
        v_lo - screen_b.box_v.start : v_hi - screen_b.box_v.start,
        u_lo - screen_b.box_u.start : u_hi - screen_b.box_u.start,
    ]
    return bool(np.any(window_a & window_b))


def check_halo_ambiguity(
    painted_items: list[tuple[str, NDArrayBoolType, bool]],
    halo_check_items: list[tuple[str, bool, HaloScreen]],
) -> None:
    """Fail when a halo overlaps another body or halo without explicit depths.

    A halo composites against everything it covers by its body's
    ``range_km``, so an overlap ordered only by the positional default
    ranges would be a silent guess exactly like an opaque overlap: a halo
    that reaches another body's painted silhouette, or another body's halo,
    requires an explicit scene ``range_km`` on both bodies.  A halo over
    only the empty sky needs no range: its order is unobservable.

    Parameters:
        painted_items: ``(label, painted mask, explicit range_km?)`` for
            every painted body.
        halo_check_items: ``(body label, explicit range_km?, halo screen)``
            for every atmospheric body, in render order.

    Raises:
        spindoctor.sim.scene.errors.SimSceneValidationError: If a halo
            overlaps another body's paint or halo and either body lacks an
            explicit ``range_km``.
    """
    for halo_label, halo_explicit, screen in halo_check_items:
        if not screen.mask.any():
            continue
        box = (screen.box_v, screen.box_u)
        for other_label, other_mask, other_explicit in painted_items:
            if other_label == halo_label:
                continue
            if halo_explicit and other_explicit:
                continue
            if np.any(other_mask[box] & screen.mask):
                raise SimSceneValidationError(
                    f'the halo of body {halo_label!r} overlaps body {other_label!r} '
                    f'but they do not both carry an explicit range_km; set range_km '
                    f'on both to order them'
                )
    for index, (label_a, explicit_a, screen_a) in enumerate(halo_check_items):
        for label_b, explicit_b, screen_b in halo_check_items[index + 1 :]:
            if explicit_a and explicit_b:
                continue
            if _halo_screens_overlap(screen_a, screen_b):
                raise SimSceneValidationError(
                    f'the halos of bodies {label_a!r} and {label_b!r} overlap but '
                    f'they do not both carry an explicit range_km; set range_km on '
                    f'both to order them'
                )


def check_ring_system_ambiguity(
    painted_items: list[tuple[str, NDArrayBoolType, bool]],
    halo_check_items: list[tuple[str, bool, HaloScreen]],
    ring_mask: NDArrayBoolType,
    *,
    ring_explicit: bool,
) -> None:
    """Fail when the ring system overlaps bodies or halos without depths.

    Per-pixel depth ordering against a body needs an explicit ``range_km`` on
    both the ring system and the body.  A body's translucent halo takes the
    same rule: the ring interleaves with a halo by the two ranges, so a ring
    over a halo ordered only by positional defaults (or a depth-less ring
    that would silently screen the halo) is the same ambiguity.

    Parameters:
        painted_items: ``(label, painted mask, explicit range_km?)`` for
            every painted body.
        halo_check_items: ``(body label, explicit range_km?, halo screen)``
            for every atmospheric body, in render order.
        ring_mask: Pixels where the ring system carries optical depth.
        ring_explicit: Whether the ring system carries an explicit
            ``range_km``.

    Raises:
        spindoctor.sim.scene.errors.SimSceneValidationError: On any overlap
            without a defined depth relation.
    """
    if not ring_mask.any():
        return
    for label, mask, explicit in painted_items:
        if not np.any(mask & ring_mask):
            continue
        if not (ring_explicit and explicit):
            raise SimSceneValidationError(
                f'ring_system and body {label!r} overlap but do not both carry an '
                f'explicit range_km; set range_km on both to order them'
            )
    for halo_label, halo_explicit, screen in halo_check_items:
        if ring_explicit and halo_explicit:
            continue
        if not screen.mask.any():
            continue
        if np.any(ring_mask[screen.box_v, screen.box_u] & screen.mask):
            raise SimSceneValidationError(
                f'ring_system and the halo of body {halo_label!r} overlap but do '
                f'not both carry an explicit range_km; set range_km on both to '
                f'order them'
            )


@dataclass(frozen=True)
class PlacedBody:
    """A scene body placed on the render grid, ready to paint.

    Parameters:
        index: The body's position in the scene's body list.
        body: The body as drawn: its center placed by the pointing error, before the
            boresight shift, its lengths on the render grid, and its range set.
        truth: The values the body is drawn with, for the truth metadata, its center
            moved by the boresight shift.
        explicit_range: Whether the scene states the body's range.
        light: The light on the body, from the scene's Sun, with the roll taken off the
            illumination angle.
    """

    index: int
    body: Body
    truth: dict[str, Any]
    explicit_range: bool
    light: BodyLight

    @property
    def range_km(self) -> float:
        """The body's range in km, the scene's or the positional default."""
        assert self.body.range_km is not None
        return self.body.range_km


@dataclass
class Composite:
    """What painting the bodies and the ring system leaves for the later sub-steps.

    Parameters:
        render_order: The bodies far to near, the order they are painted in.
        order_near_to_far: The bodies' names near to far, ties in scene order.
        ring_maps: The ring system's maps, or None for a scene without one.
        index_map: Each pixel's nearest body, as its 1-based place in
            ``order_near_to_far``, 0 where no body is.
        masks: Each body's silhouette mask, keyed by the body's scene index.
        body_truth: Each body's drawn values, keyed by name.
        inventory: Each body's inventory entry, keyed by name.
        rendered: Each body's name and silhouette mask, in render order.
        halo_screens: The halo screens of the atmospheric bodies, in render order.
        uncovered: The fraction of each pixel left open by the bodies.
        ring_apply: The ring pixels in front of the nearest body touching each pixel,
            or None for a scene without a ring system.
        steps: The compositing steps in order, kept only when the settings call for
            per-class layers: a ring screen, or a body's index in ``render_order``.
    """

    render_order: list[PlacedBody]
    order_near_to_far: list[str]
    ring_maps: RingSystemMaps | None
    index_map: NDArrayIntType
    masks: dict[int, NDArrayBoolType] = field(default_factory=dict)
    body_truth: dict[str, dict[str, Any]] = field(default_factory=dict)
    inventory: dict[str, dict[str, float]] = field(default_factory=dict)
    rendered: list[tuple[str, NDArrayBoolType]] = field(default_factory=list)
    halo_screens: list[HaloScreen] = field(default_factory=list)
    uncovered: UncoveredFraction = field(default_factory=UncoveredFraction)
    ring_apply: NDArrayBoolType | None = None
    steps: list[ScreenOp | int] = field(default_factory=list)


class _Stack:
    """The paint of one frame's bodies and ring system, far to near, in progress.

    Parameters:
        frame: The frame whose signal plane is painted.
        composite: The record the paint fills.
        pointing: The render's pointing error, for each body's shift and roll.
        body_streams_seed: The scene's seed for every body's random streams.
        keep_steps: Whether to keep the steps for the per-class layers.
    """

    def __init__(
        self,
        frame: SimFrame,
        composite: Composite,
        *,
        pointing: Pointing,
        body_streams_seed: int,
        keep_steps: bool,
    ) -> None:
        """Start the paint over an empty stack."""
        self.frame = frame
        self.composite = composite
        self.pointing = pointing
        self.body_streams_seed = body_streams_seed
        self.keep_steps = keep_steps
        maps = composite.ring_maps
        # Per-pixel observer distance of the nearest body touching each pixel, for
        # the ring-mask truth; built only when the scene has a ring system.
        self.depth_map: NDArrayFloatType | None = (
            None if maps is None else np.full(frame.signal.shape, np.inf, dtype=np.float64)
        )
        # The ring pixels not yet composited.  A ring system with a range goes into
        # the stack pixel by pixel at its own depth: its pixels at or beyond a
        # body's range go in before that body, so the body covers them by its
        # coverage.  A ring system without one stands at an unknown depth against
        # the bodies and goes in last, over everything.
        self.ring_pending: NDArrayBoolType | None = None if maps is None else maps.mask.copy()
        # Painted-so-far tracking for the depth-ambiguity check: overlapping
        # bodies must ALL carry an explicit scene range_km, or their stacking
        # would be a silent guess.  Halos take the same treatment after the
        # paint: a halo composites against its neighbors by range_km, so a halo
        # that reaches another body, another halo, or the ring system without
        # explicit ranges on both sides is the same silent guess.  Each halo's
        # check entry carries its body's name and whether that body's range_km is
        # explicit.
        self.painted: list[tuple[str, NDArrayBoolType, bool]] = []
        self.halo_checks: list[tuple[str, bool, HaloScreen]] = []

    def paint_ring(self, pixels: NDArrayBoolType) -> None:
        """Composite the ring screen over some pixels.

        Parameters:
            pixels: The pixels the ring screen goes over.
        """
        maps = self.composite.ring_maps
        assert maps is not None
        ring_op = ring_screen_op(maps, pixels)
        apply_screen_op(self.frame.signal, ring_op)
        if self.keep_steps:
            self.composite.steps.append(ring_op)

    def paint_ring_behind(self, range_km: float) -> None:
        """Composite the pending ring pixels at or beyond a range.

        Parameters:
            range_km: The range of the body about to be painted.
        """
        maps = self.composite.ring_maps
        if maps is None or maps.depth_km is None:
            return
        assert self.ring_pending is not None
        behind = self.ring_pending & (maps.depth_km >= range_km)
        if behind.any():
            self.paint_ring(behind)
            self.ring_pending &= ~behind

    def paint_body(self, step_index: int, placed: PlacedBody) -> None:
        """Paint one body, after its halo, and record what it covers.

        Parameters:
            step_index: The body's index in the render order.
            placed: The body.
        """
        frame = self.frame
        composite = self.composite
        pointing = self.pointing
        body_mask, body_info = render_single_body(
            frame.signal,
            placed.body,
            pointing.shift_v,
            shift_u=pointing.shift_u,
            body_streams_seed=self.body_streams_seed,
            body_index=placed.index,
            grid=frame.grid,
            margin=frame.margin,
            roll_deg=pointing.roll_deg,
            light=placed.light,
            ring_shadow=_ring_shadow_on(composite, placed),
            psf_sigma=frame.settings.psf_sigma,
        )
        if self.keep_steps:
            composite.steps.append(step_index)
        name = body_info['name']
        composite.masks[placed.index] = body_mask
        # A mesh body's drawn pose scatter joins its render truth.
        drawn = body_info.get('pose_scatter_drawn_deg')
        composite.body_truth[name] = (
            placed.truth if drawn is None else {**placed.truth, 'pose_scatter_drawn_deg': drawn}
        )
        composite.inventory[name] = body_info['inventory']
        composite.rendered.append((name, body_mask))
        # Index into near-to-far order is 1-based
        composite.index_map[body_mask] = composite.order_near_to_far.index(name) + 1
        if self.depth_map is not None:
            # Painting runs far to near, so the last writer per pixel is the
            # nearest body.
            self.depth_map[body_mask] = placed.range_km
        composite.uncovered.multiply(body_info['coverage'])
        halo = body_info.get('halo')
        frame_box = frame.frame_box
        # The depth checks look at the frame alone, so whether a scene is valid
        # does not depend on how far its optics carry light.
        if halo is not None:
            composite.halo_screens.append(halo)
            self.halo_checks.append((name, placed.explicit_range, _halo_in_frame(halo, frame_box)))
        frame_mask = body_mask[frame_box]
        check_depth_ambiguity(self.painted, name, frame_mask, placed.explicit_range)
        self.painted.append((name, frame_mask, placed.explicit_range))

    def finish(self, *, ring_explicit: bool) -> None:
        """Check the halos, then composite the ring pixels nearer than every body.

        The ring pixels nearer than every body, or all of a ring system without a
        range, composite last.  The ring-mask truth is the ring pixels in front of
        the nearest body touching each pixel.

        Parameters:
            ring_explicit: Whether the scene states the ring system's range.
        """
        # A halo composites against everything it covers by range_km, so its
        # overlaps demand the same explicit depths the opaque overlaps do.
        check_halo_ambiguity(self.painted, self.halo_checks)
        maps = self.composite.ring_maps
        if maps is None:
            return
        assert self.ring_pending is not None
        check_ring_system_ambiguity(
            self.painted,
            self.halo_checks,
            maps.mask[self.frame.frame_box],
            ring_explicit=ring_explicit,
        )
        if self.ring_pending.any():
            self.paint_ring(self.ring_pending)
        if maps.depth_km is None:
            # The system stands at an unknown depth; the ambiguity check above
            # proved that it overlaps only unpainted pixels, so it screens only the
            # sky.
            self.composite.ring_apply = maps.mask
        else:
            assert self.depth_map is not None
            self.composite.ring_apply = maps.mask & (maps.depth_km < self.depth_map)


def composite_stack(
    frame: SimFrame,
    bodies: list[PlacedBody],
    ring_maps: RingSystemMaps | None,
    *,
    pointing: Pointing,
    body_streams_seed: int,
    keep_steps: bool,
) -> Composite:
    """Paint the placed bodies and the ring system into the signal plane, far to near.

    The bodies go far to near by range.  A body without a scene range keeps the
    positional default range, which is only a deterministic placement, never a depth
    claim: overlapping bodies must all carry a scene range, or the paint raises.
    Bodies at equal ranges paint in reverse scene order, so the earlier-listed body is
    the nearer one, as in the near-to-far order.  A ring system with a range goes into
    the stack pixel by pixel at its own depth, and one without goes in last.

    Parameters:
        frame: The frame whose signal plane is painted in place.
        bodies: The placed bodies, in scene order.
        ring_maps: The ring system's maps, or None for a scene without one.
        pointing: The render's pointing error.
        body_streams_seed: The scene's seed for every body's random streams.
        keep_steps: Whether to keep the steps for the per-class layers.

    Returns:
        The composite's record for the truth and the per-class layers.

    Raises:
        spindoctor.sim.scene.errors.SimSceneValidationError: If overlapping objects do
            not all carry a scene range.
    """
    by_range = sorted(bodies, key=lambda placed: placed.truth['range_km'])
    composite = Composite(
        render_order=sorted(
            bodies, key=lambda placed: (placed.range_km, placed.index), reverse=True
        ),
        order_near_to_far=[str(placed.truth['name']).upper() for placed in by_range],
        ring_maps=ring_maps,
        index_map=np.zeros(frame.signal.shape, dtype=np.int32),
    )
    stack = _Stack(
        frame,
        composite,
        pointing=pointing,
        body_streams_seed=body_streams_seed,
        keep_steps=keep_steps,
    )
    for step_index, placed in enumerate(composite.render_order):
        stack.paint_ring_behind(placed.range_km)
        stack.paint_body(step_index, placed)
    ring_system = frame.scene.ring_system
    stack.finish(ring_explicit=ring_system is not None and ring_system.range_km is not None)
    return composite


def occlude_point_sources(plane: NDArrayFloatType, composite: Composite) -> None:
    """Dim a point-source plane by everything painted in front of it, in place.

    Point sources sit at infinity, behind everything: every translucent screen (ring,
    halo) attenuates them wherever it carries optical depth, and each body scales them
    by the fraction of each pixel left open by the body.

    Parameters:
        plane: The point-source plane.
        composite: The composite's record.
    """
    maps = composite.ring_maps
    if maps is not None and maps.mask.any():
        plane *= maps.transmission
    for halo_screen in composite.halo_screens:
        box = (halo_screen.box_v, halo_screen.box_u)
        plane[box] *= halo_screen.transmission[box]
    plane[composite.uncovered.box] *= composite.uncovered.fraction


def bodies_and_rings_layers(
    frame: SimFrame,
    composite: Composite,
    *,
    pointing: Pointing,
    body_streams_seed: int,
) -> tuple[NDArrayFloatType, NDArrayFloatType]:
    """Replay the composite's stack class by class into a bodies and a rings layer.

    The steps replay in the composite's order.  Ring emission belongs to the rings
    layer and each body's light and halo glow to the bodies layer, while what each
    step lets through from behind it dims both layers, so the two layers sum to the
    composite.

    Parameters:
        frame: The frame, whose planes give the layers' grid and margin.
        composite: The composite's record, with its steps kept.
        pointing: The render's pointing error.
        body_streams_seed: The scene's seed for every body's random streams.

    Returns:
        The bodies layer and the rings layer.
    """
    shape = frame.signal.shape
    bodies_layer = np.zeros(shape, dtype=np.float64)
    rings_layer = np.zeros(shape, dtype=np.float64)
    for step in composite.steps:
        if isinstance(step, ScreenOp):
            bodies_view = bodies_layer[step.box_v, step.box_u]
            rings_view = rings_layer[step.box_v, step.box_u]
            bodies_view[step.mask] *= step.transmission[step.mask]
            rings_view[step.mask] = (
                step.intensity[step.mask] + step.transmission[step.mask] * rings_view[step.mask]
            )
            continue
        placed = composite.render_order[step]
        _mask, body_info = render_single_body(
            bodies_layer,
            placed.body,
            pointing.shift_v,
            shift_u=pointing.shift_u,
            body_streams_seed=body_streams_seed,
            body_index=placed.index,
            grid=frame.grid,
            margin=frame.margin,
            roll_deg=pointing.roll_deg,
            light=placed.light,
            ring_shadow=_ring_shadow_on(composite, placed),
            psf_sigma=frame.settings.psf_sigma,
        )
        halo: HaloScreen | None = body_info.get('halo')
        if halo is not None:
            rings_view = rings_layer[halo.box_v, halo.box_u]
            rings_view[halo.mask] *= halo.transmission[halo.box_v, halo.box_u][halo.mask]
        coverage: BodyCoverage = body_info['coverage']
        rings_layer[coverage.box_v, coverage.box_u] *= coverage.transmission
    return bodies_layer, rings_layer


def _ring_shadow_on(composite: Composite, placed: PlacedBody) -> RingShadowCaster | None:
    """Return the rings' shadow caster when a body is the planet the rings circle.

    Parameters:
        composite: The composite, which holds the ring maps.
        placed: The body.

    Returns:
        The caster, or None when the body is another one or the rings cast no shadow.
    """
    maps = composite.ring_maps
    caster = None if maps is None else maps.shadow_caster
    if caster is None or placed.body.name_at(placed.index).upper() != caster.planet_name:
        return None
    return caster


def _halo_in_frame(halo: HaloScreen, frame_box: tuple[slice, slice]) -> HaloScreen:
    """The frame's part of a halo screen drawn over the frame and its margin.

    Parameters:
        halo: The halo screen over the frame and its margin.
        frame_box: The rows and columns of the screen's planes that hold the frame.

    Returns:
        The screen over the frame alone, its box clipped to the frame.
    """
    rows, cols = frame_box
    box_v = slice(
        min(max(halo.box_v.start, rows.start), rows.stop),
        max(min(halo.box_v.stop, rows.stop), rows.start),
    )
    box_u = slice(
        min(max(halo.box_u.start, cols.start), cols.stop),
        max(min(halo.box_u.stop, cols.stop), cols.start),
    )
    mask = halo.mask[
        box_v.start - halo.box_v.start : box_v.stop - halo.box_v.start,
        box_u.start - halo.box_u.start : box_u.stop - halo.box_u.start,
    ]
    return HaloScreen(
        emission=halo.emission[frame_box],
        transmission=halo.transmission[frame_box],
        box_v=slice(box_v.start - rows.start, box_v.stop - rows.start),
        box_u=slice(box_u.start - cols.start, box_u.stop - cols.start),
        mask=mask,
    )
