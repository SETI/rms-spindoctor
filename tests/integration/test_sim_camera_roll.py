"""Guard scenes that plant a camera roll and fit it, one scene per kind of content.

Each scene in ``sim_scenes/camera_roll/`` turns the camera about its boresight by a
tenth of a degree to a degree and asks the navigator to fit that roll.  The content sits
300 px or more from the boresight, so an offset stated about any other point misses by
several pixels.
One scene each covers a lit limb and a terminator, a ring with edges in two
directions, a body disc, a body with only a blob, a sparse star field, and stars with a
small body whose technique does not measure the roll.  Each technique's answer is
checked in the full run, where the shift of a technique that does not measure the roll
is converted with the roll agreed in the first pass.

A full-size frame costs far more to navigate than the small catalog scenes, so this
module navigates each scene once per run and applies every check of
:mod:`tests.integration.sim_scene_checks` to that one result: the truth tolerance or the
expected block, each single-technique band or tolerance, the sigma check, and the
regression baseline.  ``test_sim_truth_checks``, ``test_sim_expected``, and
``test_sim_baselines`` leave the class out of their navigation.

Navigation renders each scene and runs the full ensemble, so the module is
``@pytest.mark.integration``.  It runs without holdings or SPICE.
"""

import pytest

from tests.integration.sim_scene_checks import scene_class_tests

pytestmark = [pytest.mark.integration, pytest.mark.sim_integration]

TestCameraRoll = scene_class_tests(__file__)
