"""Guard scenes of single bodies hundreds of pixels across on full-size frames.

Each scene in ``sim_scenes/large_bodies/`` draws one moon on a full Cassini NAC frame at
the size, position, and lighting of an image library frame: a moon that fills most of
the frame with its whole limb inside, one that runs off the frame's edge, one of which
less than a third is in view, and a crescent whose terminator takes up most of its
outline.  The limb, the terminator, and the disc reach the frame's edges or come close
to them, which the small catalog scenes do not test.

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

TestLargeBodies = scene_class_tests(__file__)
