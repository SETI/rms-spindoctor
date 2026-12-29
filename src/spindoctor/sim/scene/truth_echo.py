"""Warn when a scene's published instrument config repeats its planted truth.

The boundary filter keeps a scene's truth-side blocks out of the navigator's
view, but ``instrument_config`` is published knowledge and crosses unfiltered.
So an author who copies a planted value into it, such as the truth-side read
noise into ``instrument_config.noise.read_noise_dn``, hands the navigator the
scene's realization instead of the instrument's published parameters, and the
navigator's SNR model adapts to the planted noise.  No error follows, only an
optimistic recovery.

:func:`check_truth_echo` compares the two sides and warns with
:class:`SimSceneTruthEchoWarning`, naming both sites, for each truth value that
the published config repeats exactly:

- ``noise.<key>`` and ``detector.<key>`` against ``instrument_config.noise.<key>``,
  which share their key names (the read noise and the ADC ceiling).
- ``optics.psf.sigma_v`` and ``optics.psf.sigma_u`` against
  ``instrument_config.star_psf_sigma``, the navigator's PSF sigma.

A coincidence can be deliberate, as when a scene renders at the published
parameters on purpose.  The scene then lists the truth paths in its
``published_equals_truth`` key, and those paths don't warn.  Each listed path
must be one that coincides, so a stale opt-out fails validation.
"""

import dataclasses
import warnings
from collections.abc import Iterator, Mapping
from typing import Any

from spindoctor.sim.scene.declare import scene_key
from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.idealized_camera import InstrumentConfigNoise
from spindoctor.sim.scene.truth_detector import DetectorOverride, Noise

__all__ = [
    'SimSceneTruthEchoWarning',
    'check_truth_echo',
    'declarable_truth_paths',
    'echo_message',
    'stale_truth_declarations',
    'truth_echoes',
]

_PSF_KEYS = ('sigma_v', 'sigma_u')
"""The ``optics.psf`` keys compared with ``instrument_config.star_psf_sigma``."""


class SimSceneTruthEchoWarning(UserWarning):
    """A scene's published ``instrument_config`` repeats one of its truth values."""


def _block_echoes(
    block: str, truth: Any, published: Mapping[str, Any]
) -> Iterator[tuple[str, str]]:
    """Yield the ``(truth path, published path)`` pairs where a truth block repeats.

    Parameters:
        block: The truth block's key.
        truth: The scene's truth block, None when it has none.
        published: The scene's ``instrument_config.noise`` block.
    """
    if not isinstance(truth, Mapping):
        return
    for key, value in truth.items():
        if key in published and published[key] == value:
            yield f'{block}.{key}', f'instrument_config.noise.{key}'


def truth_echoes(sim_params: Mapping[str, Any]) -> list[tuple[str, str]]:
    """List each truth value that the scene's ``instrument_config`` repeats.

    Parameters:
        sim_params: A scene mapping whose block types have been validated.

    Returns:
        ``(truth path, published path)`` pairs, such as
        ``('noise.read_noise_dn', 'instrument_config.noise.read_noise_dn')``, in
        the order the noise block, the detector block, and then the PSF list them.  Empty
        when the scene doesn't carry an ``instrument_config``.
    """
    published = sim_params.get('instrument_config')
    if not isinstance(published, Mapping):
        return []
    echoes: list[tuple[str, str]] = []
    noise = sim_params.get('noise')
    published_noise = published.get('noise')
    if isinstance(published_noise, Mapping):
        echoes.extend(_block_echoes('noise', noise, published_noise))
        echoes.extend(_block_echoes('detector', sim_params.get('detector'), published_noise))
    optics = sim_params.get('optics')
    psf = optics.get('psf') if isinstance(optics, Mapping) else None
    sigma = published.get('star_psf_sigma')
    if isinstance(psf, Mapping) and sigma is not None:
        for key in _PSF_KEYS:
            if psf.get(key) is not None and psf[key] == sigma:
                echoes.append((f'optics.psf.{key}', 'instrument_config.star_psf_sigma'))
    return echoes


def declarable_truth_paths() -> list[str]:
    """List every truth path whose value :func:`truth_echoes` compares with a published one.

    A scene declares only these paths equal to their published values.

    Returns:
        The truth paths: the keys that the ``noise`` block and the ``detector`` block
        share with ``instrument_config.noise``, then the PSF sigmas.
    """
    published = {scene_key(item) for item in dataclasses.fields(InstrumentConfigNoise)}
    paths: list[str] = []
    for block, truth in (('noise', Noise), ('detector', DetectorOverride)):
        keys = {scene_key(item) for item in dataclasses.fields(truth)}
        paths.extend(f'{block}.{key}' for key in sorted(keys & published))
    paths.extend(f'optics.psf.{key}' for key in _PSF_KEYS)
    return paths


def echo_message(truth: str, published: str, *, source: str) -> str:
    """The warning for a truth value that ``instrument_config`` repeats unannounced.

    Parameters:
        truth: The truth path.
        published: The published path that repeats it.
        source: Label used in the message.

    Returns:
        The sentence, which names both paths and says how to declare the pair.
    """
    return (
        f'{source}: {published} repeats the planted {truth}, so the navigator reads the '
        f'scene truth as published knowledge; list {truth!r} in '
        f'published_equals_truth if they are equal on purpose'
    )


def _declared_paths(sim_params: Mapping[str, Any]) -> list[str]:
    """Return the scene's ``published_equals_truth`` list, empty when the key is unset."""
    return list(sim_params.get('published_equals_truth', []))


def stale_truth_declarations(sim_params: Mapping[str, Any]) -> list[str]:
    """List the ``published_equals_truth`` paths whose two values don't coincide.

    Parameters:
        sim_params: A scene mapping whose block types have been validated.

    Returns:
        The listed truth paths that ``instrument_config`` doesn't repeat, sorted.
        Empty when every listed path coincides or the key is unset.
    """
    declared = _declared_paths(sim_params)
    return sorted(set(declared) - {truth for truth, _ in truth_echoes(sim_params)})


def check_truth_echo(sim_params: Mapping[str, Any], *, source: str) -> None:
    """Warn for each truth value that ``instrument_config`` repeats unannounced.

    Parameters:
        sim_params: A scene mapping whose block types have been validated.
        source: Label used in the warning and error messages.

    Raises:
        spindoctor.sim.scene.errors.SimSceneValidationError: If
            ``published_equals_truth`` lists a path whose values don't coincide.
    """
    declared = _declared_paths(sim_params)
    stale = stale_truth_declarations(sim_params)
    if stale:
        raise SimSceneValidationError.for_key(
            source,
            f'published_equals_truth lists {stale}. The instrument_config block does not '
            f'repeat those truth values. Remove them from the list.',
            at='published_equals_truth',
            reads=['published_equals_truth', 'instrument_config', *stale],
        )
    for truth, published in truth_echoes(sim_params):
        if truth in declared:
            continue
        warnings.warn(
            echo_message(truth, published, source=source),
            SimSceneTruthEchoWarning,
            stacklevel=3,
        )
