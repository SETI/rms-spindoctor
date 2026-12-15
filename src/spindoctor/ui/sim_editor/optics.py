"""The scene panels of the Optics tab: the ``optics`` block and the render's oversampling.

Every key of the ``optics`` block gets a control generated from the field table (see
:mod:`spindoctor.ui.sim_editor.scene_panel`): the PSF, the residual distortion, and the
stray light as nested groups, and the motion-smear entries and ghost reflections as
entry lists.  A key left out of the scene shows the value used by the full render for
it and stays out of the saved scene.

The PSF, the residual distortion, and the oversampling factor come from the camera when
``artifacts.instrument_defaults`` turns on its ``optics`` group and the scene leaves
them out, and an unset row shows the camera's value.  An unset optical center or
stray-light center shows the frame center.  The navigator-matched PSF form is written
true or left out, so its row has the check box alone, and while it is set the explicit
kernel's keys are grayed out.  The stray light's direction is grayed out for the radial
model, and its center for the linear model.
"""

from collections.abc import Callable, Mapping
from typing import Any

from spindoctor.sim.instruments.schema import MoffatWing
from spindoctor.sim.render.settings import RenderSettings, resolve_render_settings
from spindoctor.sim.scene.declare import declared_value
from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.truth import Scene
from spindoctor.sim.scene.truth_optics import (
    DEFAULT_STRAY_LIGHT_MODEL,
    PSF_KERNEL_KEYS,
    Optics,
)
from spindoctor.sim.scene.validate import parse_scene
from spindoctor.ui.sim_editor.field_row import UNKNOWN
from spindoctor.ui.sim_editor.scene_panel import BlockPanel, TopLevelPanel

__all__ = [
    'build_optics_panel',
    'build_oversample_panel',
    'optics_effective_values',
    'optics_unused_keys',
    'oversample_effective_values',
]

# The distortion keys that take a declared default when the scene leaves them out.
_DISTORTION_DEFAULTED_KEYS = ('k1', 'k2', 'nonradial_rms_px')
# The keys of a center, which default to the frame center.
_CENTER_KEYS = ('center_v', 'center_u')


def _resolved(scene: Mapping[str, Any]) -> tuple[Scene, RenderSettings] | None:
    """The typed scene and the full render's settings, or None when refused."""
    try:
        typed = parse_scene(scene)
    except SimSceneValidationError:
        return None
    return typed, resolve_render_settings(typed)


def optics_effective_values(scene: Mapping[str, Any]) -> dict[str, Any]:
    """The value used by the full render for each key of a scene's ``optics`` block.

    The PSF and the distortion are the ones applied by the render: the scene's own,
    the navigator-matched PSF, or the camera's.  The PSF keys are
    :data:`~spindoctor.ui.sim_editor.field_row.UNKNOWN` while the render does not apply
    a PSF, and the wing's ``r0`` and ``n`` have a value only while that PSF's wing is a
    Moffat wing, the form of a scene's own kernel.  An unset center is the frame center,
    in pixel-corner coordinates.

    Parameters:
        scene: A scene mapping.

    Returns:
        A mapping for each nested block of the ``optics`` block; empty when validation
        refuses the scene.
    """
    resolved = _resolved(scene)
    if resolved is None:
        return {}
    typed, settings = resolved
    center = {'center_v': typed.size_v / 2.0, 'center_u': typed.size_u / 2.0}
    values: dict[str, Any] = {'distortion': dict(center), 'stray_light': dict(center)}
    psf = settings.psf
    values['psf'] = UNKNOWN
    if psf is not None:
        values['psf'] = {
            'sigma_v': float(psf.sigma_v),
            'sigma_u': float(psf.sigma_u),
            'w': float(psf.w),
        }
        if isinstance(psf.wing, MoffatWing):
            values['psf'] |= {'r0': float(psf.wing.r0), 'n': float(psf.wing.n)}
    distortion = settings.distortion
    if distortion is not None:
        for key in _DISTORTION_DEFAULTED_KEYS:
            values['distortion'][key] = float(declared_value(distortion, key))
        for key in _CENTER_KEYS:
            if getattr(distortion, key) is not None:
                values['distortion'][key] = float(getattr(distortion, key))
    return values


def optics_unused_keys(scene: Mapping[str, Any]) -> dict[str, str] | None:
    """The ``optics`` keys that the scene's other keys leave unread, each with the reason.

    Parameters:
        scene: A scene mapping.

    Returns:
        The reason for each key path, or None when the ``optics`` block cannot be read.
        Another rule's refusal of the scene does not matter.
    """
    optics = scene.get('optics')
    if optics is None:
        optics = {}
    if not isinstance(optics, Mapping):
        return None
    psf = optics.get('psf')
    if psf is None:
        psf = {}
    stray = optics.get('stray_light')
    if stray is None:
        stray = {}
    if not isinstance(psf, Mapping) or not isinstance(stray, Mapping):
        return None
    model = stray.get('model', DEFAULT_STRAY_LIGHT_MODEL)
    if model not in ('linear', 'radial'):
        return None
    reasons: dict[str, str] = {}
    if psf.get('match_navigator') is True:
        for key in PSF_KERNEL_KEYS:
            reasons[f'psf.{key}'] = "The scene uses the navigator's PSF in place of this kernel."
    if model == 'linear':
        for key in _CENTER_KEYS:
            reasons[f'stray_light.{key}'] = (
                'Only the radial model reads this key. This stray light is linear.'
            )
    else:
        reasons['stray_light.direction_deg'] = (
            'Only the linear model reads this key. This stray light is radial.'
        )
    return reasons


def oversample_effective_values(scene: Mapping[str, Any]) -> dict[str, Any]:
    """The oversampling factor used by the full render.

    The editor's fast preview always renders without oversampling.

    Parameters:
        scene: A scene mapping.

    Returns:
        The factor under ``oversample``; empty when validation refuses the scene.
    """
    resolved = _resolved(scene)
    if resolved is None:
        return {}
    return {'oversample': resolved[1].grid.factor}


def build_optics_panel(
    scene: Callable[[], dict[str, Any]], on_edit: Callable[[BlockPanel], None]
) -> BlockPanel:
    """Build the ``optics`` block's panel.

    Parameters:
        scene: Returns the scene being edited.
        on_edit: Called with the panel after each edit of its controls.

    Returns:
        The panel.
    """
    return BlockPanel(
        'optics',
        Optics,
        effective=optics_effective_values,
        scene=scene,
        on_edit=on_edit,
        title='Optics',
        unavailable=optics_unused_keys,
        flags=('psf.match_navigator',),
    )


def build_oversample_panel(
    scene: Callable[[], dict[str, Any]], on_edit: Callable[[BlockPanel], None]
) -> TopLevelPanel:
    """Build the panel of the scene's ``oversample`` key.

    Parameters:
        scene: Returns the scene being edited.
        on_edit: Called with the panel after each edit of its control.

    Returns:
        The panel.
    """
    return TopLevelPanel(
        ('oversample',),
        effective=oversample_effective_values,
        scene=scene,
        on_edit=on_edit,
        title='Render sampling',
    )
