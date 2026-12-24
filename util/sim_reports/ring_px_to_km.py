"""Rewrite a scene's ring-plane pixel keys as km, keeping every pixel length the same.

A scene states every ring length in km.  A scene written when ring lengths were also
stated in ring-plane pixels (a ``_px`` key) converts by one factor: the ring plane's km per
pixel, which is ``ring_system.range_km`` times the frame's radians per pixel, so that
``<stem>_km = <stem>_px * km_per_pixel`` and the renderer's ``km / km_per_pixel`` gives the
same pixel length back to floating-point rounding.  The rewrite edits the key and the
number in place and leaves every comment and every other byte of the file alone, so it can
run again after other work lands on the scenes.  A file with no ring pixel key is left
as it is, so a second run leaves every file as the first left it.

Usage::

    python util/sim_reports/ring_px_to_km.py [PATH ...]

Each PATH is a scene file or a directory searched for ``*.yaml``; with none, the committed
scenes under ``tests/integration/sim_scenes`` are converted.  ``--check`` reports the files
that would change and writes no file.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml
from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError

from spindoctor.sim.instruments.resolvers import resolve_frame_rad_per_px

__all__ = ['RING_LENGTH_STEMS', 'convert_mapping', 'convert_text', 'main']

#: The stem of every ring-plane length key that had a ``_px`` form, below ``ring_system``.
RING_LENGTH_STEMS: frozenset[str] = frozenset(
    {
        'a',
        'ae',
        'amp',
        'delta_a',
        'delta_ae',
        'delta_fwhm',
        'delta_offset',
        'delta_width',
        'density_wave_damping',
        'fwhm',
        'offset',
        'r_inner',
        'r_outer',
        'radius',
        'sigma_a',
        'sigma_ae',
        'wavelength',
        'width',
    }
)

_DEFAULT_ROOT = Path(__file__).resolve().parents[2] / 'tests' / 'integration' / 'sim_scenes'
_PX_KEY = re.compile(r'^(?P<stem>[a-z_]+)_px$')


def _stem(key: object) -> str | None:
    """The stem of a ring-plane pixel key, or None when ``key`` is not one."""
    match = _PX_KEY.match(key) if isinstance(key, str) else None
    if match is None or match.group('stem') not in RING_LENGTH_STEMS:
        return None
    return match.group('stem')


def _km_per_pixel(scene: dict[str, Any]) -> float:
    """The ring plane's km per pixel in a scene: the range times the frame's radians per pixel.

    Parameters:
        scene: The scene mapping.

    Returns:
        ``ring_system.range_km`` times ``resolve_frame_rad_per_px`` of the scene's instrument,
        binning, and plate-scale override.

    Raises:
        ValueError: If the scene has no ``ring_system.range_km``.
    """
    ring = scene.get('ring_system') or {}
    if ring.get('range_km') is None:
        raise ValueError('a ring pixel key needs ring_system.range_km to convert to km')
    detector = scene.get('detector') or {}
    rad_per_px = resolve_frame_rad_per_px(
        scene.get('instrument'),
        int(detector.get('binning') or 1),
        detector.get('sky_pixel_scale_arcsec'),
    )
    return float(ring['range_km']) * rad_per_px


def _number(value: float) -> str:
    """A float as a YAML number: its shortest round-trip form, with a dot before any exponent."""
    text = repr(float(value))
    if 'e' in text and '.' not in text.split('e')[0]:
        mantissa, exponent = text.split('e')
        text = f'{mantissa}.0e{exponent}'
    return text


def convert_mapping(scene: dict[str, Any]) -> dict[str, Any]:
    """A scene mapping with its ring pixel keys rewritten as km.

    Parameters:
        scene: The scene mapping; it is not changed.

    Returns:
        A copy whose every ring-plane pixel key below ``ring_system`` is the same key in km,
        its number, or each number of a list, times the ring plane's km per pixel.
    """
    scale: list[float] = []

    def walk(node: Any, *, below_ring: bool) -> Any:
        if isinstance(node, dict):
            result: dict[str, Any] = {}
            for key, value in node.items():
                stem = _stem(key) if below_ring else None
                if stem is None:
                    result[key] = walk(value, below_ring=below_ring or key == 'ring_system')
                    continue
                if not scale:
                    scale.append(_km_per_pixel(scene))
                factor = scale[0]
                result[f'{stem}_km'] = (
                    [item * factor for item in value] if isinstance(value, list) else value * factor
                )
            return result
        if isinstance(node, list):
            return [walk(item, below_ring=below_ring) for item in node]
        return node

    converted: dict[str, Any] = walk(scene, below_ring=False)
    return converted


def convert_text(text: str) -> tuple[str, int]:
    """A scene file's text with its ring pixel keys rewritten as km, in place.

    Only the key and its number are replaced, so comments, key order, and layout stay.

    Parameters:
        text: The scene file's text.

    Returns:
        ``(new_text, count)``, ``count`` the number of keys rewritten; the text itself when
        the count is 0.

    Each number is converted from the value the scene loader reads (YAML 1.2), so ``1.0e3``
    is 1000, ``010`` is 10, and ``0x10`` is 16.  A renamed key keeps its quoting.

    Raises:
        ValueError: If a ring pixel key is present and the scene has no
            ``ring_system.range_km``, or if the file uses an anchor or an alias, whose shared
            node a text edit cannot rewrite once per use.
    """
    if any(
        isinstance(event, yaml.AliasEvent) or getattr(event, 'anchor', None) is not None
        for event in yaml.parse(text)
    ):
        raise ValueError('a scene that uses YAML anchors or aliases is not converted')
    loader = yaml.SafeLoader(text)
    try:
        root = loader.get_single_node()
        if not isinstance(root, yaml.MappingNode):
            return text, 0
        scene = YAML(typ='safe', pure=True).load(text)
        edits: list[tuple[int, int, str]] = []
        keys = [0]
        scale: list[float] = []

        def number(node: yaml.Node, value: Any) -> None:
            if (
                not isinstance(node, yaml.ScalarNode)
                or isinstance(value, bool)
                or not (isinstance(value, int | float))
            ):
                raise ValueError(f'a ring pixel key holds a non-number: {node.start_mark}')
            if not scale:
                scale.append(_km_per_pixel(scene))
            edits.append((node.start_mark.index, node.end_mark.index, _number(value * scale[0])))

        def walk(node: yaml.Node, data: Any, *, below_ring: bool) -> None:
            if isinstance(node, yaml.MappingNode):
                for key_node, value_node in node.value:
                    key = key_node.value if isinstance(key_node, yaml.ScalarNode) else None
                    value = data.get(key) if isinstance(data, dict) else None
                    stem = _stem(key) if below_ring else None
                    if stem is None:
                        walk(value_node, value, below_ring=below_ring or key == 'ring_system')
                        continue
                    keys[0] += 1
                    start, end = key_node.start_mark.index, key_node.end_mark.index
                    if key not in text[start:end]:
                        raise ValueError(
                            f'a ring pixel key is written with an escape: {key_node.start_mark}'
                        )
                    edits.append((start, end, text[start:end].replace(key, f'{stem}_km', 1)))
                    if isinstance(value_node, yaml.SequenceNode) and isinstance(value, list):
                        for item_node, item in zip(value_node.value, value, strict=True):
                            number(item_node, item)
                    else:
                        number(value_node, value)
            elif isinstance(node, yaml.SequenceNode):
                items = data if isinstance(data, list) else [None] * len(node.value)
                for item_node, item in zip(node.value, items, strict=True):
                    walk(item_node, item, below_ring=below_ring)

        walk(root, scene, below_ring=False)
    finally:
        loader.dispose()
    if not edits:
        return text, 0
    pieces = text
    for start, end, new in sorted(edits, reverse=True):
        pieces = pieces[:start] + new + pieces[end:]
    return pieces, keys[0]


def _files(paths: Sequence[Path]) -> list[Path]:
    """The scene files under each path: a file itself, or a directory's ``*.yaml``, sorted."""
    found: list[Path] = []
    for path in paths:
        found.extend(sorted(path.rglob('*.yaml')) if path.is_dir() else [path])
    return found


def main(argv: Sequence[str] | None = None) -> int:
    """Convert the ring pixel keys of the named scene files, and report each file changed.

    Parameters:
        argv: The command-line arguments; ``sys.argv[1:]`` when None.

    Returns:
        0 on success; 1 when ``--check`` finds a file that would change, or a file cannot
        be converted.
    """
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('paths', nargs='*', type=Path, help='scene files or directories')
    parser.add_argument('--check', action='store_true', help='report only; write no file')
    args = parser.parse_args(argv)
    status = 0
    for path in _files(args.paths or [_DEFAULT_ROOT]):
        try:
            new, count = convert_text(path.read_bytes().decode())
        except (ValueError, yaml.YAMLError, YAMLError) as error:
            print(f'{path}: {error}', file=sys.stderr)
            status = 1
            continue
        if count == 0:
            continue
        print(f'{path}: {count} key{"s" if count != 1 else ""} to km')
        if args.check:
            status = 1
        else:
            path.write_text(new, encoding='utf-8', newline='')
    return status


if __name__ == '__main__':
    sys.exit(main())
