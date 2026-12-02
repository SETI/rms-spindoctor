"""The test package's NumPy SIMD pin is in effect.

The committed renders and gallery images are compared exactly, and reproduce
reliably only when NumPy runs its x86-64-v2 code path, which
``tests/__init__.py`` selects before NumPy is first imported.  A plugin or
conftest that imported NumPy earlier would leave the pin without effect, and the
simulator checks would then depend on the CPU again; these tests catch that, and
check that a script importing the package after NumPy is refused.  An
explicit value in the environment overrides the pin on purpose, so the code-path
check skips then.
"""

from __future__ import annotations

import importlib
import os
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import pytest

from tests import NUMPY_SIMD_ABOVE_BASELINE

_X86 = platform.machine().lower() in {'x86_64', 'amd64'}
_NUMPY_PINNED = _X86 and tuple(int(part) for part in version('numpy').split('.')[:2]) >= (2, 4)

# NumPy publishes its dispatch state only on this private module, which has no stubs.
_UMATH = importlib.import_module('numpy._core._multiarray_umath')
_DISPATCH: list[str] = list(_UMATH.__cpu_dispatch__)
_FEATURES: dict[str, bool] = dict(_UMATH.__cpu_features__)


@pytest.mark.skipif(not _NUMPY_PINNED, reason='the NumPy pin applies to x86-64 on NumPy >= 2.4')
def test_the_numpy_pin_is_in_the_environment() -> None:
    """Importing the test package leaves the NumPy pin set."""
    assert 'NPY_DISABLE_CPU_FEATURES' in os.environ


@pytest.mark.skipif(not _NUMPY_PINNED, reason='the NumPy pin applies to x86-64 on NumPy >= 2.4')
def test_the_numpy_pin_names_every_dispatch_group() -> None:
    """The pin names exactly the groups this NumPy dispatches to above the baseline."""
    assert NUMPY_SIMD_ABOVE_BASELINE.split() == _DISPATCH


@pytest.mark.skipif(
    not _NUMPY_PINNED or os.environ.get('NPY_DISABLE_CPU_FEATURES') != NUMPY_SIMD_ABOVE_BASELINE,
    reason='the NumPy pin is off or overridden',
)
def test_numpy_runs_its_baseline_path() -> None:
    """No dispatch group above the baseline is enabled."""
    enabled = [group for group in _DISPATCH if _FEATURES[group]]
    assert enabled == []


def _import_after_numpy(env_pin: str | None) -> subprocess.CompletedProcess[str]:
    """Import NumPy, then the tests package, in a fresh interpreter from this checkout.

    Parameters:
        env_pin: The ``NPY_DISABLE_CPU_FEATURES`` value to run with, or None to run
            with the variable unset.

    Returns:
        The finished process, its output captured as text.
    """
    root = Path(__file__).resolve().parents[2]
    env = {key: value for key, value in os.environ.items() if key != 'NPY_DISABLE_CPU_FEATURES'}
    if env_pin is not None:
        env['NPY_DISABLE_CPU_FEATURES'] = env_pin
    env['PYTHONPATH'] = os.pathsep.join((str(root), str(root / 'src')))
    return subprocess.run(
        [sys.executable, '-c', 'import numpy; import tests'],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.skipif(not _NUMPY_PINNED, reason='the NumPy pin applies to x86-64 on NumPy >= 2.4')
def test_importing_the_package_after_numpy_is_refused() -> None:
    """With the variable unset, importing the package after NumPy raises."""
    result = _import_after_numpy(None)
    assert 'NumPy was imported before the tests package' in result.stderr


@pytest.mark.skipif(not _NUMPY_PINNED, reason='the NumPy pin applies to x86-64 on NumPy >= 2.4')
def test_importing_the_package_after_numpy_with_the_variable_set_succeeds() -> None:
    """A value already in the environment pins NumPy, so the late import is accepted."""
    result = _import_after_numpy(NUMPY_SIMD_ABOVE_BASELINE)
    assert result.returncode == 0, result.stderr
