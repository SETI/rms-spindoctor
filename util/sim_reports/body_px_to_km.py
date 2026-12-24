"""Rewrite a scene's body pixel lengths as km, keeping every apparent size the same.

A scene states each body's size in km and the body's range, and the renderer divides by the
body's km per pixel, ``range_km`` times the frame's radians per pixel.  A scene written
when body sizes were stated in pixels converts by that one factor, so that
``<stem>_km = <stem>_px * km_per_pixel`` and ``km / km_per_pixel`` gives the same pixel
length back to floating-point rounding.  The rewrite edits keys and numbers in place and
leaves every comment and every other byte of the file alone, so it can run again after
other work lands on the scenes.  A body with no pixel key to convert is left as it is, so
a second run leaves every file as the first left it.

The frame's radians per pixel is :func:`resolve_frame_rad_per_px` of the scene's
instrument, ``detector.binning``, and ``detector.sky_pixel_scale_arcsec``, which is what
the simulator calls.  A body's range is its ``range_km``; a body that states none gets
the range the pixel sizes implied, which the converter writes so that the scene states it:

* a body named as the scene's ring planet sits at ``ring_system.range_km``;
* a body named in the body-shape table (``sky.bodies.shape``) with radii sits where the
  mean of those radii spans the mean of its three semi-axes in pixels (semi-axis c at
  its default, the smaller of a and b);
* any other body sits where one pixel spans ``DEFAULT_KM_PER_PIXEL`` km, times
  ``1 + 0.001 * n`` for the body's position n in the scene's ``bodies`` list, which keeps
  the list order as the order of distance.

This is a copy of the rule the simulator used to apply, kept here because the simulator
no longer derives a range.

Keys that convert to km, at the paths below a ``bodies`` entry:

* ``semi_a_px``, ``semi_b_px``, ``semi_c_px`` to ``semi_a_km``, ``semi_b_km``,
  ``semi_c_km``, also inside ``nav_override``, which uses its own ``range_km`` when it
  has one and the body's range otherwise;
* ``albedo_texture.corr_px`` to ``corr_km``;
* ``transits[].moon.radius_px`` and ``transits[].shadow.radius_px`` to ``radius_km``;
* ``atmosphere.scale_height_px``, ``atmosphere.ref_altitude_px``, and
  ``atmosphere.detached_px`` to the same stems in km;
* ``atmosphere.cloud_blobs[].sigma_px`` to ``sigma_km``.

Keys that stay in pixels because they are positions or detector properties: ``center_v``,
``center_u``, every ``dv_px`` and ``du_px``, ``cloud_blobs[].center_vu``, and every PSF,
noise, and artifact length outside ``bodies``.  Semi-axis c is not written: its default,
the smaller of a and b, holds in km as it did in pixels.

A body named in the body-shape table drops its ``semi_*`` keys, and takes the table's
radii by name, when its converted mean radius is within 1% of the table's mean and each
axis's share of the mean agrees with the table's within 1%.  The table's ``[a, b, c]``
maps to the scene's axes as table a to ``semi_b``, table b to ``semi_c``, and table c to
``semi_a``.  A named body whose converted mean radius differs from the table's by more
than 2% (a scene that draws two bodies at different scales) is reported with a warning
and keeps its explicit radii; so is one whose axis shares differ by more than 2%.

Usage::

    python util/sim_reports/body_px_to_km.py [--check] [PATH ...]

Each PATH is a scene file or a directory searched for ``*.yaml``; with none, the committed
scenes under ``tests/integration/sim_scenes`` are converted.  ``--check`` reports and
writes no file.  A sweep file whose parameters vary a body pixel length is refused: it
needs a hand rewrite as a sweep of ``range_km``.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from ruamel.yaml import YAML

from spindoctor.config import DEFAULT_CONFIG, Config
from spindoctor.sim.instruments.resolvers import resolve_frame_rad_per_px

__all__ = ['BodyReport', 'convert_mapping', 'convert_text', 'main', 'semi_axes_to_km']

#: The km one pixel spans at a body that the scene gives no better range for.
DEFAULT_KM_PER_PIXEL = 10.0

_ORDER_STEP = 1.0e-3
_DROP_TOLERANCE = 0.01
_WARN_TOLERANCE = 0.02
_SEMI = {'semi_a_px': 'semi_a_km', 'semi_b_px': 'semi_b_km', 'semi_c_px': 'semi_c_km'}

#: The pixel keys that become km, by the string keys above them within a ``bodies`` entry.
_TARGETS: dict[tuple[str, ...], dict[str, str]] = {
    (): _SEMI,
    ('nav_override',): _SEMI,
    ('albedo_texture',): {'corr_px': 'corr_km'},
    ('transits', 'moon'): {'radius_px': 'radius_km'},
    ('transits', 'shadow'): {'radius_px': 'radius_km'},
    ('atmosphere',): {
        'scale_height_px': 'scale_height_km',
        'ref_altitude_px': 'ref_altitude_km',
        'detached_px': 'detached_km',
    },
    ('atmosphere', 'cloud_blobs'): {'sigma_px': 'sigma_km'},
}
_ALL_PX_KEYS = frozenset(key for table in _TARGETS.values() for key in table)

_DEFAULT_ROOT = Path(__file__).resolve().parents[2] / 'tests' / 'integration' / 'sim_scenes'


@dataclass(frozen=True)
class BodyReport:
    """What the conversion did to one ``bodies`` entry."""

    index: int
    """The entry's position in ``bodies``."""

    name: str
    """The body's name, or ``SIM-BODY-<n>`` for an unnamed entry."""

    keys: int
    """The number of pixel keys rewritten as km or dropped."""

    range_km: float
    """The range the body's km values were scaled by."""

    range_source: str
    """``stated``, ``ring planet``, ``table``, or ``order``."""

    radii: str
    """``dropped`` (the table's radii by name), ``written``, or ``none`` (no semi-axis)."""

    mean_ratio: float | None
    """The converted mean radius over the table's, for a named body with table radii."""

    axis_spread: float | None
    """The largest relative difference of an axis's share of the mean from the table's."""

    warnings: tuple[str, ...]
    """What a person should look at, one sentence each."""

    def line(self) -> str:
        """The body's report line.

        Returns:
            One line: the name, the range and where it came from, and the radii.
        """
        origin = 'stated' if self.range_source == 'stated' else f'derived ({self.range_source})'
        text = (
            f'body {self.index} {self.name}: range {self.range_km!r} km {origin}, '
            f'radii {self.radii}, {self.keys} key{"s" if self.keys != 1 else ""}'
        )
        for warning in self.warnings:
            text += f'\n  WARNING: {warning}'
        return text


@dataclass(frozen=True)
class _Plan:
    """The scale and the radii decision for one body."""

    factor: float
    nav_factor: float
    range_km: float
    stated: bool
    drop: bool
    report: BodyReport


def _is_number(value: object) -> bool:
    """Whether ``value`` is an int or float that is not a bool."""
    return isinstance(value, int | float) and not isinstance(value, bool)


def _number(value: float) -> str:
    """A float as a YAML number: its shortest round-trip form, with a dot before any exponent."""
    text = repr(float(value))
    if 'e' in text and '.' not in text.split('e')[0]:
        mantissa, exponent = text.split('e')
        text = f'{mantissa}.0e{exponent}'
    return text


def _rad_per_px(scene: dict[str, Any]) -> float:
    """The frame's radians per pixel for a scene mapping, as the simulator resolves it."""
    detector = scene.get('detector') or {}
    return resolve_frame_rad_per_px(
        scene.get('instrument'),
        int(detector.get('binning') or 1),
        detector.get('sky_pixel_scale_arcsec'),
    )


def _count_px_keys(node: Any, parents: tuple[str, ...] = ()) -> int:
    """The number of pixel keys that convert in a body mapping, at the paths of the table."""
    if isinstance(node, dict):
        return sum(
            (1 if key in _TARGETS.get(parents, {}) else 0)
            + (_count_px_keys(value, (*parents, str(key))) if isinstance(value, dict | list) else 0)
            for key, value in node.items()
        )
    if isinstance(node, list):
        return sum(_count_px_keys(item, parents) for item in node)
    return 0


def _old_range(
    scene: dict[str, Any], index: int, body: dict[str, Any], rad_per_px: float, config: Config
) -> tuple[float, str]:
    """The range a body had when the scene stated none, and which rule gave it.

    Parameters:
        scene: The scene mapping.
        index: The body's position in ``bodies``.
        body: The body's mapping.
        rad_per_px: The frame's radians per pixel.
        config: The configuration whose body-shape table is read.

    Returns:
        ``(range_km, source)``.
    """
    name = body.get('name') or f'SIM-BODY-{index + 1}'
    ring = scene.get('ring_system') or {}
    planet = ring.get('planet')
    if ring.get('range_km') is not None and planet is not None and name.upper() == planet.upper():
        return float(ring['range_km']), 'ring planet'
    entry = None if body.get('name') is None else config.sky.bodies.shape.get(name.upper())
    semi_a, semi_b = body.get('semi_a_px'), body.get('semi_b_px')
    if (
        entry is not None
        and entry.radii_km is not None
        and semi_a is not None
        and semi_b is not None
    ):
        semi_c = body.get('semi_c_px')
        mean_px = (semi_a + semi_b + (min(semi_a, semi_b) if semi_c is None else semi_c)) / 3.0
        if mean_px > 0.0:
            return sum(float(r) for r in entry.radii_km) / 3.0 / (mean_px * rad_per_px), 'table'
    return DEFAULT_KM_PER_PIXEL / rad_per_px * (1.0 + _ORDER_STEP * index), 'order'


def _plan_body(
    scene: dict[str, Any], index: int, body: dict[str, Any], config: Config
) -> _Plan | None:
    """The conversion of one body, or None when it has no pixel key to convert.

    Parameters:
        scene: The scene mapping.
        index: The body's position in ``bodies``.
        body: The body's mapping.
        config: The configuration whose body-shape table is read.

    Returns:
        The factors, the range, the radii decision, and the report; None for a body with
        nothing to convert.

    Raises:
        ValueError: If a body has a semi-axis in pixels and the same semi-axis in km.
    """
    keys = _count_px_keys(body)
    if keys == 0:
        return None
    for px, km_key in _SEMI.items():
        if px in body and km_key in body:
            raise ValueError(f'body {index} has both {px} and {km_key}')
    rad_per_px = _rad_per_px(scene)
    stated = body.get('range_km') is not None
    if stated:
        range_km, source = float(body['range_km']), 'stated'
    else:
        range_km, source = _old_range(scene, index, body, rad_per_px, config)
    factor = range_km * rad_per_px
    nav = body.get('nav_override') or {}
    nav_factor = float(nav['range_km']) * rad_per_px if nav.get('range_km') is not None else factor
    name = body.get('name') or f'SIM-BODY-{index + 1}'
    semi_a, semi_b = body.get('semi_a_px'), body.get('semi_b_px')
    radii = 'none'
    drop = False
    mean_ratio: float | None = None
    axis_spread: float | None = None
    warnings: list[str] = []
    if semi_a is not None and semi_b is not None:
        semi_c = body.get('semi_c_px')
        km = (
            semi_a * factor,
            semi_b * factor,
            (min(semi_a, semi_b) if semi_c is None else semi_c) * factor,
        )
        entry = None if body.get('name') is None else config.sky.bodies.shape.get(name.upper())
        if entry is not None and entry.radii_km is not None:
            table = entry.radii_km
            expected = (table[2], table[0], table[1])
            mean_km, mean_table = sum(km) / 3.0, sum(table) / 3.0
            mean_ratio = mean_km / mean_table
            axis_spread = max(
                abs((km[i] / mean_km) / (expected[i] / mean_table) - 1.0) for i in range(3)
            )
            drop = abs(mean_ratio - 1.0) <= _DROP_TOLERANCE and axis_spread <= _DROP_TOLERANCE
            if abs(mean_ratio - 1.0) > _WARN_TOLERANCE:
                warnings.append(
                    f'mixed scale: the converted mean radius is {mean_ratio:.4g} of the '
                    f"body-shape table's for {name.upper()}"
                )
            if axis_spread > _WARN_TOLERANCE:
                warnings.append(
                    f"the axis shares differ from the body-shape table's for {name.upper()} "
                    f'by up to {axis_spread:.2%}'
                )
        radii = 'dropped' if drop else 'written'
    report = BodyReport(
        index, name, keys, range_km, source, radii, mean_ratio, axis_spread, tuple(warnings)
    )
    return _Plan(factor, nav_factor, range_km, stated, drop, report)


def _scaled(value: Any, factor: float) -> float:
    """A pixel length times a km per pixel; refuses anything that is not a number."""
    if not _is_number(value):
        raise ValueError(f'a body pixel key holds a non-number: {value!r}')
    return float(value) * factor


def _convert_body_mapping(body: dict[str, Any], plan: _Plan) -> dict[str, Any]:
    """A body mapping with its pixel keys rewritten as km and its ``range_km`` stated.

    Parameters:
        body: The body's mapping; it is not changed.
        plan: The body's plan.

    Returns:
        The converted mapping.
    """

    def walk(node: Any, parents: tuple[str, ...], factor: float) -> Any:
        if isinstance(node, list):
            return [walk(item, parents, factor) for item in node]
        if not isinstance(node, dict):
            return node
        result: dict[str, Any] = {}
        for key, value in node.items():
            target = _TARGETS.get(parents, {}).get(key)
            if parents == () and key in _SEMI:
                if not plan.drop:
                    result[_SEMI[key]] = _scaled(value, factor)
            elif target is not None:
                result[target] = _scaled(value, factor)
            elif parents == () and key == 'nav_override':
                result[key] = walk(value, ('nav_override',), plan.nav_factor)
            else:
                result[key] = walk(value, (*parents, str(key)), factor)
        return result

    converted: dict[str, Any] = walk(body, (), plan.factor)
    if not plan.stated:
        converted = {'range_km': plan.range_km, **converted}
    return converted


def convert_mapping(scene: dict[str, Any], config: Config | None = None) -> dict[str, Any]:
    """A scene mapping with its body pixel lengths rewritten as km.

    Parameters:
        scene: The scene mapping; it is not changed.
        config: The configuration whose body-shape table is read; the default one when None.

    Returns:
        A copy whose every body with a pixel key is converted as the module describes: its
        ``range_km`` stated, its semi-axes in km or left to the table, and its other
        lengths in km.
    """
    table = DEFAULT_CONFIG if config is None else config
    converted = dict(scene)
    if 'bodies' in scene:
        bodies = []
        for index, body in enumerate(scene['bodies'] or []):
            plan = _plan_body(scene, index, body, table)
            bodies.append(body if plan is None else _convert_body_mapping(body, plan))
        converted['bodies'] = bodies
    return converted


def semi_axes_to_km(scene: dict[str, Any]) -> dict[str, Any]:
    """A scene mapping whose bodies' pixel lengths are stated in km, for a scene generator.

    A generator that plans its bodies by their size on the frame calls this on the scene it
    returns.  Each body keeps the ``range_km`` it states, or takes one at
    :data:`DEFAULT_KM_PER_PIXEL` (stepped a little per body so that the list order is the
    drawing order), and each of the body's pixel semi-axes and feature lengths (the keys in
    the module docstring) becomes km at that range.  A body with none of those keys is left
    as it is.

    Parameters:
        scene: The scene mapping; it is not changed.

    Returns:
        A copy whose bodies carry km lengths and ``range_km``.
    """
    km_per_rad = DEFAULT_KM_PER_PIXEL / _rad_per_px(scene)
    converted = dict(scene)
    bodies = []
    for index, body in enumerate(scene.get('bodies') or []):
        if not _count_px_keys(body):
            bodies.append(body)
            continue
        range_km = body.get('range_km', km_per_rad * (1.0 + _ORDER_STEP * index))
        km_per_px = range_km * _rad_per_px(scene)

        def walk(node: Any, parents: tuple[str, ...], factor: float = km_per_px) -> Any:
            if isinstance(node, list):
                return [walk(item, parents) for item in node]
            if not isinstance(node, dict):
                return node
            result: dict[str, Any] = {}
            for key, value in node.items():
                target = _TARGETS.get(parents, {}).get(key)
                if target is not None:
                    result[target] = _scaled(value, factor)
                else:
                    result[key] = walk(value, (*parents, str(key)))
            return result

        entry = walk(body, ())
        entry['range_km'] = range_km
        bodies.append(entry)
    converted['bodies'] = bodies
    return converted


def _own_line(text: str, start: int) -> bool:
    """Whether only blanks precede ``start`` on its line."""
    return not text[text.rfind('\n', 0, start) + 1 : start].strip()


def _deletions(
    text: str, entries: list[tuple[yaml.Node, yaml.Node, bool]], *, flow: bool
) -> list[tuple[int, int]]:
    """The text spans that remove the entries of a mapping marked gone, leaving the rest alone.

    A block entry alone on its lines takes its lines; one with a comment after it leaves
    the comment.  A run of other gone entries (those in a flow mapping, or the first of a
    block mapping when it shares a line with a ``-``) takes the separator that joins it
    to the entry after it, or to the entry before it when none follows.

    Parameters:
        text: The file's text.
        entries: The mapping's ``(key, value, gone)`` entries, in file order.
        flow: Whether the mapping is in flow style.

    Returns:
        The ``(start, end)`` spans.

    Raises:
        ValueError: If an entry cannot be removed without losing a comment.
    """
    spans: list[tuple[int, int]] = []
    index = 0
    while index < len(entries):
        key, value, gone = entries[index]
        start, end = key.start_mark.index, value.end_mark.index
        if not gone:
            index += 1
            continue
        if not flow and _own_line(text, start):
            newline = text.find('\n', end)
            newline = len(text) if newline < 0 else newline
            if text[end:newline].strip():
                spans.append((start, end))
            else:
                spans.append((text.rfind('\n', 0, start) + 1, min(newline + 1, len(text))))
            index += 1
            continue
        last = index
        while last + 1 < len(entries) and entries[last + 1][2]:
            last += 1
        end = entries[last][1].end_mark.index
        if last + 1 < len(entries):
            stop = entries[last + 1][0].start_mark.index
            if not re.fullmatch(r'[\s,]*', text[end:stop]):
                raise ValueError(f'a body pixel entry cannot be removed in place: {key.start_mark}')
            spans.append((start, stop))
        else:
            previous = entries[index - 1][1].end_mark.index if index > 0 else None
            if previous is None or not re.fullmatch(r'[\s,]*', text[previous:start]):
                raise ValueError(f'a body pixel entry cannot be removed in place: {key.start_mark}')
            spans.append((previous, end))
        index = last + 1
    return spans


def _apply(text: str, edits: list[tuple[int, int, str]]) -> str:
    """The text with each ``(start, end, new)`` edit applied; an edit inside another is dropped.

    Parameters:
        text: The file's text.
        edits: The edits, which may be listed in any order.

    Returns:
        The edited text.

    Raises:
        ValueError: If two edits overlap without one containing the other.
    """
    kept: list[tuple[int, int, str]] = []
    for edit in sorted(set(edits), key=lambda e: (e[0], -e[1])):
        if kept and edit[0] < kept[-1][1]:
            if edit[1] > kept[-1][1]:
                raise ValueError('two body edits overlap')
            continue
        kept.append(edit)
    result = text
    for start, end, new in reversed(kept):
        result = result[:start] + new + result[end:]
    return result


def convert_text(text: str, config: Config | None = None) -> tuple[str, list[BodyReport]]:
    """A scene file's text with its body pixel lengths rewritten as km, in place.

    Only keys and numbers are replaced, so comments, key order, and layout stay.  Each
    number is converted from the value the scene loader reads (YAML 1.2), so ``1.0e3`` is
    1000, ``010`` is 10, and ``0x10`` is 16.  A renamed key keeps its quoting.  A stated
    ``range_km`` goes in front of the first semi-axis entry, or takes its place when the
    semi-axes are dropped.

    Parameters:
        text: The file's text.
        config: The configuration whose body-shape table is read; the default one when None.

    Returns:
        ``(new_text, reports)``, one report for each body converted; the text itself and
        no reports when nothing converts.

    Raises:
        ValueError: If the file uses an anchor or an alias, whose shared node a text edit
            cannot rewrite once per use; if a key is written with an escape; or if a pixel
            key holds a non-number.
    """
    if any(
        isinstance(event, yaml.AliasEvent) or getattr(event, 'anchor', None) is not None
        for event in yaml.parse(text)
    ):
        raise ValueError('a scene that uses YAML anchors or aliases is not converted')
    table = DEFAULT_CONFIG if config is None else config
    newline = '\r\n' if '\r\n' in text else '\n'
    edits: list[tuple[int, int, str]] = []
    reports: list[BodyReport] = []

    def rename(key_node: yaml.Node, new: str) -> None:
        if not isinstance(key_node, yaml.ScalarNode):
            raise ValueError(f'a body pixel key is not a plain key: {key_node.start_mark}')
        start, end = key_node.start_mark.index, key_node.end_mark.index
        if key_node.value not in text[start:end]:
            raise ValueError(f'a body pixel key is written with an escape: {key_node.start_mark}')
        edits.append((start, end, text[start:end].replace(key_node.value, new, 1)))

    def number(node: yaml.Node, value: Any, factor: float) -> None:
        if not isinstance(node, yaml.ScalarNode) or not _is_number(value):
            raise ValueError(f'a body pixel key holds a non-number: {node.start_mark}')
        edits.append((node.start_mark.index, node.end_mark.index, _number(value * factor)))

    loader = yaml.SafeLoader(text)
    try:
        root = loader.get_single_node()
        if not isinstance(root, yaml.MappingNode):
            return text, []
        scene = YAML(typ='safe', pure=True).load(text)
        bodies_node = next(
            (
                value
                for key, value in root.value
                if isinstance(key, yaml.ScalarNode) and key.value == 'bodies'
            ),
            None,
        )
        if not isinstance(bodies_node, yaml.SequenceNode):
            return text, []
        for index, body_node in enumerate(bodies_node.value):
            body = scene['bodies'][index]
            if not isinstance(body_node, yaml.MappingNode) or not isinstance(body, dict):
                continue
            plan = _plan_body(scene, index, body, table)
            if plan is None:
                continue
            semi: list[tuple[yaml.Node, yaml.Node, Any]] = []

            def walk(
                node: yaml.Node,
                data: Any,
                parents: tuple[str, ...],
                factor: float,
                *,
                top: bool = False,
                semi: list[tuple[yaml.Node, yaml.Node, Any]] = semi,
                plan: _Plan = plan,
            ) -> None:
                if isinstance(node, yaml.SequenceNode):
                    items = data if isinstance(data, list) else [None] * len(node.value)
                    for item_node, item in zip(node.value, items, strict=True):
                        walk(item_node, item, parents, factor)
                elif isinstance(node, yaml.MappingNode):
                    for key_node, value_node in node.value:
                        key = key_node.value if isinstance(key_node, yaml.ScalarNode) else None
                        value = data.get(key) if isinstance(data, dict) else None
                        target = _TARGETS.get(parents, {}).get(key) if key else None
                        if top and key in _SEMI:
                            semi.append((key_node, value_node, value))
                        elif target is not None:
                            rename(key_node, target)
                            number(value_node, value, factor)
                        elif top and key == 'nav_override':
                            walk(value_node, value, ('nav_override',), plan.nav_factor)
                        else:
                            walk(value_node, value, (*parents, str(key)), factor)

            walk(body_node, body, (), plan.factor, top=True)
            if plan.drop:
                replaced = semi[0] if not plan.stated else None
                semi_keys = [entry[0] for entry in semi]
                entries = [
                    (
                        key,
                        value,
                        any(key is gone for gone in semi_keys)
                        and (replaced is None or key is not replaced[0]),
                    )
                    for key, value in body_node.value
                ]
                edits.extend(
                    (*span, '')
                    for span in _deletions(text, entries, flow=bool(body_node.flow_style))
                )
                if replaced is not None:
                    edits.append(
                        (
                            replaced[0].start_mark.index,
                            replaced[1].end_mark.index,
                            f'range_km: {_number(plan.range_km)}',
                        )
                    )
            else:
                for key_node, value_node, value in semi:
                    assert isinstance(key_node, yaml.ScalarNode)
                    rename(key_node, _SEMI[key_node.value])
                    number(value_node, value, plan.factor)
                if not plan.stated:
                    first = semi[0][0] if semi else body_node.value[0][0]
                    sep = (
                        ', '
                        if body_node.flow_style
                        else f'{newline}{" " * first.start_mark.column}'
                    )
                    prefix = f'range_km: {_number(plan.range_km)}{sep}'
                    start = first.start_mark.index
                    for position, edit in enumerate(edits):
                        if edit[0] == start:
                            edits[position] = (start, edit[1], prefix + edit[2])
                            break
                    else:
                        edits.append((start, start, prefix))
            reports.append(plan.report)
    finally:
        loader.dispose()
    if not reports:
        return text, []
    return _apply(text, edits), reports


def _check_sweep(text: str) -> None:
    """Refuse a sweep file whose parameters vary a body pixel length.

    Parameters:
        text: The file's text.

    Raises:
        ValueError: If a parameter path under ``bodies`` ends in a pixel key that converts.
    """
    loaded = YAML(typ='safe', pure=True).load(text)
    if not isinstance(loaded, dict):
        return
    for parameter in loaded.get('parameters') or []:
        path = str(parameter).split('.')
        if path[0] == 'bodies' and path[-1] in _ALL_PX_KEYS:
            raise ValueError(
                f'the sweep varies {parameter}, a body pixel length: rewrite it by hand '
                'as a sweep of range_km'
            )


def _files(paths: Sequence[Path]) -> list[Path]:
    """The scene files under each path: a file itself, or a directory's ``*.yaml``, sorted."""
    found: list[Path] = []
    for path in paths:
        found.extend(sorted(path.rglob('*.yaml')) if path.is_dir() else [path])
    return found


def main(argv: Sequence[str] | None = None) -> int:
    """Convert the body pixel lengths of the named scene files, and report each body.

    Parameters:
        argv: The command-line arguments; ``sys.argv[1:]`` when None.

    Returns:
        0 on success; 1 when ``--check`` finds a file that would change, or a file cannot
        be converted.
    """
    parser = argparse.ArgumentParser(description=(__doc__ or '').split('\n\n')[0])
    parser.add_argument('paths', nargs='*', type=Path, help='scene files or directories')
    parser.add_argument('--check', action='store_true', help='report only; write no file')
    args = parser.parse_args(argv)
    status = 0
    changed = 0
    for path in _files(args.paths or [_DEFAULT_ROOT]):
        try:
            source = path.read_bytes().decode()
            _check_sweep(source)
            new, reports = convert_text(source)
        except ValueError as error:
            print(f'{path}: {error}', file=sys.stderr)
            status = 1
            continue
        if not reports:
            continue
        changed += 1
        print(f'{path}:')
        for report in reports:
            print(f'  {report.line()}')
        if args.check:
            status = 1
        else:
            path.write_text(new, newline='')
    print(f'{changed} file{"s" if changed != 1 else ""} to convert')
    return status


if __name__ == '__main__':
    sys.exit(main())
