"""Static guard: navigator-side code never references a truth attribute name.

The information boundary is structural on both sides: the observation carries only
the filtered navigator view (``obs.nav_params``), and the full scene and the
renderer's records are a separate ``SimTruth`` that only
``ObsSim.from_file_with_truth`` returns, never stored on the observation
(``tests/spindoctor/sim/test_information_boundary.py`` walks the observation and its
models to prove it).  This module is the mechanical guard that keeps it so: it walks
the AST of every module under ``spindoctor.nav_model``,
``spindoctor.nav_technique``, and ``spindoctor.nav_orchestrator`` and fails if any of
them references a denied name, either as an attribute access
(``ObsSim.from_file_with_truth``) or as a bare string literal (``getattr(obs,
'sim_params')``, ``vars(obs)['sim_params']``).

The deny-list is the truth loader's name and every ``sim_``-prefixed attribute the
observation once carried, the historical ``sim_star_list`` among them, so none can
return; a test parses ``obs_inst_sim.py`` so a ``sim_`` attribute stored there again
fails here, not silently.

A second scan makes the boundary follow the package layout.  A module of a
navigator-side package imports from ``spindoctor.sim`` only the shared conventions
(``spindoctor.sim.shared``) and the idealized scene types
(``spindoctor.sim.scene.idealized``, ``spindoctor.sim.scene.idealized_ring``, and
``spindoctor.sim.scene.idealized_camera``), and it imports from the scene editor
(``spindoctor.ui.sim_editor``) not at all.  The renderer, the truth-bearing scene types,
the scene rules, the simulated instrument catalog, and the artifact-mode registry are
all refused.  The navigator's models take the navigator view as those idealized types, so
a truth field is not a name they can reach, and mypy checks it; this scan keeps a
navigator-side module from importing a truth type to get around them.  That is why the
truth key names themselves are not scanned for.  A module of ``sim/shared/`` may also
import ``spindoctor.sim.scene.fields``, so the shared conventions never pull in the
renderer, the truth types, the scene rules, or the editor either.

A third scan covers the simulated observation (``obs/obs_inst_sim.py``), the bridge
that renders the image and builds ``nav_params``.  It may import the renderer, but its
star limit is navigator-side, so it imports neither ``spindoctor.sim.instruments`` nor
``spindoctor.sim.artifact_modes`` except as ``_ALLOWED_IMAGE_SIDE_IMPORTS`` sanctions.

A fourth scan covers the renderer (``sim/render/``), the image side.  It takes a camera's
physics from the instrument entries, so it doesn't import ``spindoctor.config``, and from
``navigator_link`` it imports only the matches of ``_NAVIGATOR_MATCHES``: the values a
frame has to share with the navigator.

A fifth scan covers the scene package (``sim/scene/``).  The scene's types own every
key, and the renderer reads them, so no scene module imports the renderer
(``spindoctor.sim.render``).

A sixth scan keeps the navigator from reading a ``navigable`` flag.  The boundary
filter drops a body or star set false, and the view's body type has no such field, so a
body withheld from the navigator looks the same to navigator code as a body that was
never planted.

Legitimate exceptions, should one ever exist, go in ``_ALLOWED_REFERENCES``:
a mapping from ``(module path relative to the spindoctor package, name)`` to a
one-line justification.  The allowlist is currently empty -- no navigator-side
module has a sanctioned reason to name a truth attribute.
"""

import ast
import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import spindoctor
from spindoctor.sim.scene.boundary import TRUTH_KEYS
from spindoctor.sim.scene.idealized import IdealizedBody

# The loader that returns a simulated frame's truth record
# (src/spindoctor/obs/obs_inst_sim.py), and the truth-bearing attributes the
# simulated observation once carried (sim_star_list first, the rest until #310
# moved them into the truth record), denied so a future change cannot quietly
# reintroduce a consumer.
TRUTH_ATTRIBUTE_DENYLIST: frozenset[str] = frozenset(
    {
        'from_file_with_truth',
        'sim_params',
        'sim_offset_v',
        'sim_offset_u',
        'sim_time',
        'sim_body_models',
        'sim_inventory',
        'sim_body_order_near_to_far',
        'sim_body_index_map',
        'sim_body_mask_map',
        'sim_star_list',
    }
)

# Navigator-side packages the guard scans, relative to the spindoctor package.
_NAVIGATOR_PACKAGES: tuple[str, ...] = ('nav_model', 'nav_technique', 'nav_orchestrator')

# Sanctioned references: (module path relative to the spindoctor package,
# denied name) -> one-line justification.  Empty by design; add an entry only
# with a justification a reviewer can check.
_ALLOWED_REFERENCES: dict[tuple[str, str], str] = {}

_PACKAGE_ROOT = Path(spindoctor.__file__).parent

# The image-side simulator modules the simulated observation may not import: the
# instrument catalog package, and the artifact-mode registry.
_IMAGE_SIDE_MODULES: tuple[str, ...] = (
    'spindoctor.sim.instruments',
    'spindoctor.sim.artifact_modes',
)

# The simulator's packages, the scene editor among them.
_SIMULATOR_PACKAGES: tuple[str, ...] = ('spindoctor.sim', 'spindoctor.ui.sim_editor')
# The simulator modules the navigator packages may import: the shared conventions and
# the idealized scene types.
_NAVIGATOR_SIM_MODULES: tuple[str, ...] = (
    'spindoctor.sim.shared',
    'spindoctor.sim.scene.idealized',
    'spindoctor.sim.scene.idealized_ring',
    'spindoctor.sim.scene.idealized_ring_orbit',
    'spindoctor.sim.scene.idealized_camera',
)
# The simulator modules the shared directory below (relative to the spindoctor package)
# may import: the navigator's, and the field helpers.
_SHARED_SIM_MODULES: tuple[str, ...] = (*_NAVIGATOR_SIM_MODULES, 'spindoctor.sim.scene.fields')
_SHARED_DIR = 'sim/shared'

# Navigator-side modules outside the navigator packages whose image-side imports the
# fourth scan covers, relative to the spindoctor package.
_NAVIGATOR_MODULES: tuple[str, ...] = ('obs/obs_inst_sim.py',)

# Sanctioned image-side imports: (module path relative to the spindoctor package,
# imported module) -> one-line justification.  An entry covers the names imported
# from that module too.
_ALLOWED_IMAGE_SIDE_IMPORTS: dict[tuple[str, str], str] = {
    ('obs/obs_inst_sim.py', 'spindoctor.sim.instruments.navigator_link'): (
        'it finds which navigator config section and detector to load for the instrument'
    ),
}

# What the renderer may import from navigator_link, with the module that reads the
# navigator's configuration on its behalf.
_NAVIGATOR_MATCHES: frozenset[str] = frozenset({'navigator_marker', 'navigator_matched_psf'})
_NAVIGATOR_LINK = 'spindoctor.sim.instruments.navigator_link'
_RENDER_DIR = 'sim/render'

# The scene package, relative to the spindoctor package.
_SCENE_DIR = 'sim/scene'


def _within(module: str, packages: tuple[str, ...]) -> bool:
    """Whether ``module`` is one of ``packages`` or lies inside one of them."""
    return any(module == package or module.startswith(f'{package}.') for package in packages)


def _module_package(path: Path) -> str:
    """The dotted package a module file under the spindoctor package belongs to."""
    parent = path.parent.relative_to(_PACKAGE_ROOT.parent)
    return '.'.join(parent.parts)


def _imported_module(node: ast.ImportFrom, *, package: str) -> str:
    """The absolute module a ``from ... import`` statement reads from.

    A relative import climbs ``level - 1`` packages above ``package`` before it
    appends the module it states.
    """
    if node.level == 0:
        return node.module or ''
    parts = package.split('.')
    base = parts[: len(parts) - (node.level - 1)]
    return '.'.join([*base, node.module] if node.module else base)


def _image_side_imports(source: str, *, package: str) -> list[tuple[int, str]]:
    """Return each import of an image-side simulator module in ``source``.

    Parameters:
        source: Python source text to scan.
        package: The dotted package the source's module belongs to, against which
            a relative import resolves.

    Returns:
        List of ``(line number, module)`` tuples, one per imported module.
    """
    imports: list[tuple[int, str]] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            module = _imported_module(node, package=package)
            # ``from spindoctor.sim import instruments`` imports the package itself.
            modules = [module, *(f'{module}.{alias.name}' for alias in node.names)]
        else:
            continue
        imports.extend(
            (node.lineno, module) for module in modules if _within(module, _IMAGE_SIDE_MODULES)
        )
    return imports


def _non_neutral_sim_imports(
    source: str, *, package: str, neutral: tuple[str, ...] = _NAVIGATOR_SIM_MODULES
) -> list[tuple[int, str]]:
    """Return each import of a simulator or editor module other than the neutral modules.

    A ``from`` import passes when the module it reads from is neutral, or when the name
    it imports is a neutral module, as in ``from spindoctor.sim.scene import idealized``.

    Parameters:
        source: Python source text to scan.
        package: The dotted package the source's module belongs to, against which
            a relative import resolves.
        neutral: The simulator modules the source may import.

    Returns:
        List of ``(line number, module)`` tuples, one per imported name; a name read
        from a module appears as ``<module>.<name>``.
    """
    imports: list[tuple[int, str]] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            targets = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            module = _imported_module(node, package=package)
            if _within(module, neutral):
                continue
            targets = [f'{module}.{alias.name}' for alias in node.names]
        else:
            continue
        imports.extend(
            (node.lineno, target)
            for target in targets
            if _within(target, _SIMULATOR_PACKAGES) and not _within(target, neutral)
        )
    return imports


def _truth_references(
    source: str, *, filename: str, denied: frozenset[str] = TRUTH_ATTRIBUTE_DENYLIST
) -> list[tuple[str, int, str]]:
    """Return every reference to a denied name in ``source``.

    A reference is an attribute access whose attribute name is denied, or a
    string literal exactly equal to a denied name (the ``getattr`` /
    ``vars()`` evasion, and the form a scene-dictionary lookup takes).  Bare
    identifiers (parameter names, local variables) are deliberately not
    flagged: the leak surface is the namespace a value is read out of, not
    the word itself.

    Parameters:
        source: Python source text to scan.
        filename: Label used in the returned reference records.
        denied: Names to flag; defaults to the observation-attribute
            deny-list.

    Returns:
        List of ``(filename, line number, denied name)`` tuples.
    """
    references: list[tuple[str, int, str]] = []
    for node in ast.walk(ast.parse(source, filename=filename)):
        if isinstance(node, ast.Attribute) and node.attr in denied:
            references.append((filename, node.lineno, node.attr))
        elif (
            isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in denied
        ):
            references.append((filename, node.lineno, node.value))
    return references


def _package_violations(
    package: str,
    *,
    denied: frozenset[str] = TRUTH_ATTRIBUTE_DENYLIST,
    label: str = 'truth attribute',
) -> list[str]:
    """Return formatted, non-allowlisted denied-name references in ``package``."""
    violations: list[str] = []
    for path in sorted((_PACKAGE_ROOT / package).rglob('*.py')):
        rel = path.relative_to(_PACKAGE_ROOT).as_posix()
        for filename, lineno, name in _truth_references(
            path.read_text(encoding='utf-8'), filename=rel, denied=denied
        ):
            if (rel, name) in _ALLOWED_REFERENCES:
                continue
            violations.append(f'{filename}:{lineno}: references {label} {name!r}')
    return violations


def test_obs_sim_stores_no_sim_attribute() -> None:
    """ObsSim never assigns a ``sim_`` attribute.

    Parses ``obs_inst_sim.py`` and collects the attribute names it assigns with the
    ``sim_`` prefix.  The scene's truth goes in the truth record, so a truth attribute
    stored on the observation again fails here.
    """
    source = (_PACKAGE_ROOT / 'obs' / 'obs_inst_sim.py').read_text(encoding='utf-8')
    stored: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        targets = (
            node.targets
            if isinstance(node, ast.Assign)
            else [node.target]
            if isinstance(node, ast.AnnAssign)
            else []
        )
        for target in targets:
            if isinstance(target, ast.Attribute) and target.attr.startswith('sim_'):
                stored.add(target.attr)
    assert not stored, (
        f"ObsSim stores attribute(s) {sorted(stored)}; a simulated frame's truth "
        f'belongs in its SimTruth record, never on the observation'
    )


@pytest.mark.parametrize('package', _NAVIGATOR_PACKAGES)
def test_navigator_package_references_no_truth_attribute(package: str) -> None:
    """No module in the navigator-side package references a truth attribute."""
    violations = _package_violations(package)
    assert not violations, (
        'navigator-side code references simulated-scene truth attributes '
        '(read obs.nav_params instead, or add an _ALLOWED_REFERENCES entry '
        'with a justification):\n' + '\n'.join(violations)
    )


@pytest.mark.parametrize('package', _NAVIGATOR_PACKAGES)
def test_navigator_package_never_reads_a_navigable_flag(package: str) -> None:
    """No module in the navigator-side package reads a ``navigable`` flag.

    The boundary filter acts on the flag: a body or star set false never reaches
    ``nav_params``, so a navigator module that read the flag could only see true, or
    would be reading it from something other than the navigator view.
    """
    violations = _package_violations(package, denied=frozenset({'navigable'}), label='flag')
    assert violations == []


def test_a_bodys_navigable_flag_is_a_truth_key() -> None:
    """A body's ``navigable`` flag is classified truth, so the boundary filter withholds it."""
    assert 'bodies.navigable' in TRUTH_KEYS


def test_the_navigator_body_type_has_no_navigable_field() -> None:
    """The navigator view's body type has no ``navigable`` field for navigator code to read.

    Navigator code takes the view's bodies as this type, and mypy refuses a name the
    type lacks, so a withheld body cannot be told apart from one never planted.
    """
    assert 'navigable' not in {item.name for item in dataclasses.fields(IdealizedBody)}


def _is_allowed_import(rel: str, module: str) -> bool:
    """Whether an allowlist entry sanctions ``module``, or the module a name comes from."""
    return any(
        rel == allowed_rel and (module == allowed or module.startswith(f'{allowed}.'))
        for allowed_rel, allowed in _ALLOWED_IMAGE_SIDE_IMPORTS
    )


def _image_side_import_violations(paths: list[Path]) -> list[str]:
    """Return each non-allowlisted image-side import in ``paths``, formatted."""
    violations: list[str] = []
    for path in paths:
        rel = path.relative_to(_PACKAGE_ROOT).as_posix()
        violations.extend(
            f'{rel}:{lineno}: imports {module}'
            for lineno, module in _image_side_imports(
                path.read_text(encoding='utf-8'), package=_module_package(path)
            )
            if not _is_allowed_import(rel, module)
        )
    return violations


@pytest.mark.parametrize('module', _NAVIGATOR_MODULES)
def test_navigator_module_imports_only_sanctioned_image_side_modules(module: str) -> None:
    """A navigator-side module outside the packages imports only allowlisted modules."""
    violations = _image_side_import_violations([_PACKAGE_ROOT / module])
    assert not violations, (
        'navigator-side code imports an image-side simulator module (add an '
        '_ALLOWED_IMAGE_SIDE_IMPORTS entry with a justification if it is sanctioned):\n'
        + '\n'.join(violations)
    )


def test_import_guard_flags_a_module_import() -> None:
    """The import scanner detects ``from spindoctor.sim import instruments``."""
    imports = _image_side_imports(
        'from spindoctor.sim import instruments\n', package='spindoctor.nav_model'
    )
    assert imports == [(1, 'spindoctor.sim.instruments')]


def test_import_guard_flags_a_relative_import() -> None:
    """The import scanner resolves ``from ..sim import artifact_modes`` in a navigator module."""
    imports = _image_side_imports(
        'from ..sim import artifact_modes\n', package='spindoctor.nav_model'
    )
    assert imports == [(1, 'spindoctor.sim.artifact_modes')]


def _non_neutral_violations(directory: str, *, neutral: tuple[str, ...]) -> list[str]:
    """Return each simulator import of the modules in ``directory`` outside ``neutral``."""
    violations: list[str] = []
    for path in sorted((_PACKAGE_ROOT / directory).rglob('*.py')):
        rel = path.relative_to(_PACKAGE_ROOT).as_posix()
        violations.extend(
            f'{rel}:{lineno}: imports {module}'
            for lineno, module in _non_neutral_sim_imports(
                path.read_text(encoding='utf-8'), package=_module_package(path), neutral=neutral
            )
        )
    return violations


@pytest.mark.parametrize('package', _NAVIGATOR_PACKAGES)
def test_navigator_package_imports_only_neutral_simulator_modules(package: str) -> None:
    """A navigator-side module imports only sim.shared and the idealized scene types."""
    violations = _non_neutral_violations(package, neutral=_NAVIGATOR_SIM_MODULES)
    assert not violations, (
        'navigator-side code imports a simulator or scene-editor module other than '
        'spindoctor.sim.shared and the idealized scene types:\n' + '\n'.join(violations)
    )


def test_shared_modules_import_only_neutral_simulator_modules() -> None:
    """A module of sim/shared imports only sim.shared, the idealized types, and fields."""
    violations = _non_neutral_violations(_SHARED_DIR, neutral=_SHARED_SIM_MODULES)
    assert not violations, (
        'a sim/shared module imports a simulator or scene-editor module other than '
        'spindoctor.sim.shared, the idealized scene types, and spindoctor.sim.scene.fields:\n'
        + '\n'.join(violations)
    )


def test_neutral_guard_flags_a_render_import_in_a_simulated_model() -> None:
    """The neutral-import scanner flags a simulated model importing the driver."""
    imports = _non_neutral_sim_imports(
        'from spindoctor.sim.render import driver\n', package='spindoctor.nav_model.simulated'
    )
    assert imports == [(1, 'spindoctor.sim.render.driver')]


def test_neutral_guard_flags_a_truth_type_import_in_a_simulated_model() -> None:
    """The neutral-import scanner flags a simulated model importing a truth scene type."""
    imports = _non_neutral_sim_imports(
        'from spindoctor.sim.scene.truth_body import Body\n',
        package='spindoctor.nav_model.simulated',
    )
    assert imports == [(1, 'spindoctor.sim.scene.truth_body.Body')]


def test_neutral_guard_flags_a_scene_rules_import_in_a_shared_module() -> None:
    """The neutral-import scanner flags a shared module importing scene rules."""
    imports = _non_neutral_sim_imports(
        'from ..scene.truth_atmosphere import ATMOSPHERE_KEYS\n',
        package='spindoctor.sim.shared',
        neutral=_SHARED_SIM_MODULES,
    )
    assert imports == [(1, 'spindoctor.sim.scene.truth_atmosphere.ATMOSPHERE_KEYS')]


def test_neutral_guard_flags_an_editor_import_in_a_shared_module() -> None:
    """The neutral-import scanner flags a shared module importing the scene editor."""
    imports = _non_neutral_sim_imports(
        'from spindoctor.ui import sim_editor\n',
        package='spindoctor.sim.shared',
        neutral=_SHARED_SIM_MODULES,
    )
    assert imports == [(1, 'spindoctor.ui.sim_editor')]


def test_guard_flags_an_attribute_access() -> None:
    """The scanner detects a direct truth-attribute access."""
    references = _truth_references('def f(obs):\n    return obs.sim_params\n', filename='probe.py')
    assert references == [('probe.py', 2, 'sim_params')]


def test_guard_flags_a_call_of_the_truth_loader() -> None:
    """The scanner detects a navigator-side call that would load a frame's truth."""
    references = _truth_references(
        'def f(obs):\n    return ObsSim.from_file_with_truth(obs.abspath)\n', filename='probe.py'
    )
    assert references == [('probe.py', 2, 'from_file_with_truth')]


def test_guard_flags_a_string_literal_evasion() -> None:
    """The scanner detects the getattr string-literal form."""
    references = _truth_references(
        "def f(obs):\n    return getattr(obs, 'sim_offset_v')\n", filename='probe.py'
    )
    assert references == [('probe.py', 2, 'sim_offset_v')]


def test_allowlist_entries_name_existing_modules() -> None:
    """Every allowlist entry points at a module that still exists."""
    for rel, _name in [*_ALLOWED_REFERENCES, *_ALLOWED_IMAGE_SIDE_IMPORTS]:
        assert (_PACKAGE_ROOT / rel).is_file(), f'stale allowlist entry: {rel}'


def _navigator_config_imports(source: str, *, package: str) -> list[tuple[int, str]]:
    """Return each import that lets a renderer module read the navigator's configuration.

    Parameters:
        source: Python source text to scan.
        package: The dotted package the source's module belongs to, against which
            a relative import resolves.

    Returns:
        List of ``(line number, module)`` tuples, one per imported name of
        ``spindoctor.config``, and of ``navigator_link`` other than the matches.
    """
    allowed = {f'{_NAVIGATOR_LINK}.{name}' for name in _NAVIGATOR_MATCHES}
    imports: list[tuple[int, str]] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            targets = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            module = _imported_module(node, package=package)
            targets = [f'{module}.{alias.name}' for alias in node.names]
        else:
            continue
        imports.extend(
            (node.lineno, target)
            for target in targets
            if _within(target, ('spindoctor.config', _NAVIGATOR_LINK)) and target not in allowed
        )
    return imports


def test_the_renderer_reads_the_navigator_config_only_through_the_matches() -> None:
    """No renderer module imports the navigator's config, except through the matches."""
    violations = [
        f'{path.relative_to(_PACKAGE_ROOT).as_posix()}:{lineno}: imports {module}'
        for path in sorted((_PACKAGE_ROOT / _RENDER_DIR).rglob('*.py'))
        for lineno, module in _navigator_config_imports(
            path.read_text(encoding='utf-8'), package=_module_package(path)
        )
    ]
    assert violations == []


def test_the_navigator_config_scan_flags_the_block_and_passes_a_match() -> None:
    """The scanner flags the block resolver and the config, and passes a match."""
    source = (
        f'from {_NAVIGATOR_LINK} import navigator_marker, resolve_sim_inst_config\n'
        'from spindoctor.config import DEFAULT_CONFIG\n'
    )
    assert _navigator_config_imports(source, package='spindoctor.sim.render') == [
        (1, f'{_NAVIGATOR_LINK}.resolve_sim_inst_config'),
        (2, 'spindoctor.config.DEFAULT_CONFIG'),
    ]


def _render_imports(source: str, *, package: str) -> list[tuple[int, str]]:
    """Return each import of a renderer module in ``source``.

    Parameters:
        source: Python source text to scan.
        package: The dotted package the source's module belongs to, against which
            a relative import resolves.

    Returns:
        List of ``(line number, module)`` tuples, one per imported renderer name.
    """
    imports: list[tuple[int, str]] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            targets = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            module = _imported_module(node, package=package)
            targets = [f'{module}.{alias.name}' for alias in node.names]
        else:
            continue
        imports.extend(
            (node.lineno, target)
            for target in targets
            if _within(target, ('spindoctor.sim.render',))
        )
    return imports


def test_no_scene_module_imports_the_renderer() -> None:
    """No module of the scene package imports the renderer."""
    importing = [
        path.relative_to(_PACKAGE_ROOT).as_posix()
        for path in sorted((_PACKAGE_ROOT / _SCENE_DIR).rglob('*.py'))
        if _render_imports(path.read_text(encoding='utf-8'), package=_module_package(path))
    ]
    assert importing == []


def test_the_renderer_import_scan_flags_a_relative_import() -> None:
    """The scanner flags a scene module reading the renderer through a relative import."""
    imports = _render_imports(
        'from ..render.detector import sqrt_lut\n', package='spindoctor.sim.scene'
    )
    assert imports == [(1, 'spindoctor.sim.render.detector.sqrt_lut')]


def _modules_loaded_by(module: str) -> list[str]:
    """Return the spindoctor modules that importing ``module`` loads, in a fresh process.

    Parameters:
        module: The dotted name of the module to import.

    Returns:
        The names of the loaded modules under ``spindoctor``.
    """
    program = (
        f'import json, sys, {module}\n'
        "print(json.dumps(sorted(m for m in sys.modules if m.startswith('spindoctor'))))\n"
    )
    env = dict(os.environ)
    src_dir = str(_PACKAGE_ROOT.parent)
    existing = env.get('PYTHONPATH')
    env['PYTHONPATH'] = f'{src_dir}{os.pathsep}{existing}' if existing else src_dir
    completed = subprocess.run(
        [sys.executable, '-c', program], capture_output=True, text=True, check=True, env=env
    )
    loaded: list[str] = json.loads(completed.stdout)
    return loaded


def test_the_idealized_types_load_no_renderer_module() -> None:
    """Importing the idealized scene types leaves every module of the renderer unloaded.

    The import guard reads import statements, so it cannot see a module that an import
    loads indirectly; this imports the types in a fresh process and reads what loaded.
    """
    loaded = _modules_loaded_by('spindoctor.sim.scene.idealized')
    rendering = [name for name in loaded if _within(name, ('spindoctor.sim.render',))]
    assert not rendering, f'importing the idealized types loads {rendering}'


def test_the_idealized_types_load_no_truth_type_module() -> None:
    """Importing the idealized scene types leaves every truth-type module unloaded."""
    loaded = _modules_loaded_by('spindoctor.sim.scene.idealized')
    truth = [name for name in loaded if name.startswith('spindoctor.sim.scene.truth')]
    assert not truth, f'importing the idealized types loads {truth}'
