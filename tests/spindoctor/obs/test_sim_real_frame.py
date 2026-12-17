"""A simulated twin: the scene-to-frame check, and loading a real frame with the drawing.

The check is a pure function of plain values, so its tests need no real data.  The one
integration test reads a real Cassini frame, replaces its pixels with a scene's drawing,
and checks the observation is the real class.
"""

import numpy as np
import pytest
from tests.config import REQUIRES_EXTERNAL_DATA
from tests.spindoctor.sim.scenes import frame_scene

from spindoctor.config import DEFAULT_CONFIG
from spindoctor.obs.obs_inst_cassini_iss import ObsCassiniISS
from spindoctor.obs.obs_inst_sim import ObsSim
from spindoctor.obs.sim_real_frame import (
    check_scene_matches_frame,
    draw_twin_pixels,
    frame_differences,
    scene_camera,
)
from spindoctor.sim.render.driver import render_scene

_NAC = ('cassini_iss_calib', 'nac')


def _differences(**changes: object) -> list[str]:
    """The differences of a scene that matches its frame, with some values changed."""
    values: dict[str, object] = {
        'scene_camera': _NAC,
        'observation_camera': _NAC,
        'scene_shape_vu': (1024, 1024),
        'observation_shape_vu': (1024, 1024),
        'scene_binning': 1,
        'observation_binning': 1,
    }
    values.update(changes)
    return frame_differences(**values)  # type: ignore[arg-type]


def test_a_scene_that_describes_its_frame_has_no_differences() -> None:
    """A matching camera, size, and binning give no differences."""
    assert _differences() == []


def test_a_different_camera_is_named_on_both_sides() -> None:
    """A scene of another camera names the scene's camera and the frame's."""
    differences = _differences(scene_camera=('cassini_iss_calib', 'wac'))
    assert differences == [
        'the scene emulates camera cassini_iss_calib.wac, but the frame was taken by '
        'cassini_iss_calib.nac'
    ]


def test_an_unidentified_frame_camera_is_a_difference() -> None:
    """A frame whose camera block is no configured camera's is a difference."""
    assert 'an unidentified camera' in _differences(observation_camera=None)[0]


def test_a_different_frame_size_is_named() -> None:
    """A scene of another size names both sizes."""
    differences = _differences(scene_shape_vu=(512, 512))
    assert differences == ['the scene is 512 x 512 pixels (v x u), but the frame is 1024 x 1024']


def test_a_different_binning_is_named() -> None:
    """A scene binned differently from the frame names both binnings."""
    assert _differences(scene_binning=2) == ['the scene is binned 2, but the frame is binned 1']


def test_an_unknown_frame_binning_is_not_a_difference() -> None:
    """A frame whose binning cannot be derived is checked by its size alone."""
    assert _differences(observation_binning=None, scene_binning=2) == []


def test_every_difference_is_named_in_one_message() -> None:
    """A scene that differs in camera and size reports both."""
    differences = _differences(scene_camera=('cassini_iss_calib', 'wac'), scene_shape_vu=(1, 1))
    assert len(differences) == 2


def test_the_scene_camera_is_the_catalog_navigator_camera() -> None:
    """A Cassini calibrated narrow-angle scene emulates the calibrated block's nac camera."""
    camera, native_size = scene_camera('coiss_calib_nac')
    assert camera == _NAC
    assert native_size == 1024


def test_the_drawing_is_handed_over_as_drawn() -> None:
    """The drawing is not yet warped, so the pixels given are the rendered ones."""
    rendered = np.arange(6.0).reshape(2, 3)
    assert draw_twin_pixels(rendered, None) is rendered  # type: ignore[arg-type]


_FRAME = {'dataset': 'coiss_saturn', 'image': 'N1634226853'}


@pytest.mark.integration
@REQUIRES_EXTERNAL_DATA
def test_a_twin_is_the_real_frame_with_the_drawings_pixels() -> None:
    """A twin of a real Cassini frame is a real observation holding the drawing."""
    scene = frame_scene(instrument='coiss_calib_nac', size=1024, real_frame=_FRAME)
    obs, truth = ObsSim.from_file_with_truth('/tmp/twin.yaml', sim_params=scene)
    assert isinstance(obs, ObsCassiniISS)
    assert not isinstance(obs, ObsSim)
    assert obs.camera == 'NAC'
    assert obs.image_abspath is not None
    assert obs.image_abspath.name == 'N1634226853_1_CALIB.IMG'
    assert truth.scene['real_frame'] == _FRAME
    drawn, _meta = render_scene(scene)
    assert np.array_equal(obs.data, drawn)
    assert np.array_equal(
        obs.extdata[
            obs.extfov_margin_v : obs.extfov_margin_v + 1024,
            obs.extfov_margin_u : obs.extfov_margin_u + 1024,
        ],
        obs.data,
    )
    check_scene_matches_frame(scene, obs, DEFAULT_CONFIG)
