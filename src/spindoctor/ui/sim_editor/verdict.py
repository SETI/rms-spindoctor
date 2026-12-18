"""The navigated frame's verdict, rendered off the UI thread.

The editor's picture is offset-free, but the status bar reports the navigator's
verdict on the frame read by the navigator, with the planted offset applied.  That
frame needs a full render of its own, so :class:`VerdictRunner` runs it on a worker
thread, as a :class:`~spindoctor.ui.sim_editor.worker.LatestRequestRunner`.  The
editor asks for it at the same moment as the full render of the picture, once the
user has stopped editing, and the verdict line fills in when it finishes.

The render also hands back the frame itself.  With the real frame showing behind the
picture (:mod:`spindoctor.ui.sim_editor.real_background`), the editor blends the real
frame with this frame, which carries the planted pointing error and, for a twin, the
real camera's warp, and so lines up with it.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from PyQt6.QtCore import QObject

from spindoctor.config import DEFAULT_CONFIG
from spindoctor.obs.obs_snapshot_inst import ObsSnapshotInst
from spindoctor.obs.sim_real_frame import render_navigated_frame
from spindoctor.sim.instruments.navigator_link import scene_camera_block
from spindoctor.support.types import NDArrayFloatType
from spindoctor.ui.sim_editor.frame_status import frame_units_summary
from spindoctor.ui.sim_editor.worker import LatestRequestRunner

__all__ = ['NavigatedFrame', 'VerdictRunner', 'navigated_frame']


@dataclass(frozen=True)
class NavigatedFrame:
    """The frame read by the navigator, and its status line.

    Parameters:
        summary: The status bar's line for the frame: its units, value range, marker
            share, and the navigator's verdict when it would not call the frame clean.
        image: The rendered frame.
    """

    summary: str
    image: NDArrayFloatType


def navigated_frame(sim_params: dict[str, Any], real_obs: ObsSnapshotInst | None) -> NavigatedFrame:
    """Render the frame read by the navigator and describe it for the status bar.

    The frame carries the planted offset and roll.  An ordinary scene applies them in
    its render.  With ``real_obs``, the scene is a twin: it renders as the twin loader
    renders it, warped through the real camera model turned by the planted error
    (:func:`~spindoctor.obs.sim_real_frame.render_navigated_frame`).  The scene is
    validated before it renders, as it is for every render, so this function raises for
    a scene that fails validation.  The text is
    :func:`~spindoctor.ui.sim_editor.frame_status.frame_units_summary` of that frame
    under the scene's resolved instrument block, or under the real observation's own
    block for a twin, as the navigator classifies the frame.

    Parameters:
        sim_params: The scene mapping.  The caller owns it; it is only read.
        real_obs: The real observation the scene's ``real_frame`` identifies, which has
            been checked against the scene, or None to render the scene without the
            real camera.

    Returns:
        The frame and its one line of text.

    Raises:
        SimSceneValidationError: If the scene fails validation.
    """
    image, _ = render_navigated_frame(sim_params, real_obs)
    inst_config = (
        scene_camera_block(DEFAULT_CONFIG, sim_params) if real_obs is None else real_obs.inst_config
    )
    return NavigatedFrame(summary=frame_units_summary(image, inst_config), image=image)


class VerdictRunner(LatestRequestRunner):
    """Runs the navigated-frame verdict on a worker thread, latest request wins.

    ``ready`` carries the request's scene and its :class:`NavigatedFrame`.
    """

    def __init__(
        self,
        parent: QObject | None = None,
        *,
        work: Callable[[dict[str, Any]], NavigatedFrame],
    ) -> None:
        """Create an idle runner.

        Parameters:
            parent: The owning Qt object (the editor window).
            work: The function that renders the worker's copy of the scene as the
                navigator reads it and describes the frame.
        """
        super().__init__(parent, work=work, description='Navigated-frame verdict render')
