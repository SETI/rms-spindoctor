"""Guard scenes of the idealized ring system, on whole-feature and close-up frames.

Each scene in ``sim_scenes/ring_system/`` draws ring features at their catalog radii:
the planted edge wave, the radial modes, a moonlet propeller, an orbit error, and a
spoked sheet.  Several are large frames.  The three feature scenes show their whole
feature at an enlarged planted amplitude.  Two close-up scenes carry the same planted
features in the geometry where the navigator's edge fit runs.  A change in how it
handles scalloped edges and radial modes moves a navigated answer.

:func:`~tests.integration.sim_scene_checks.scene_class_tests` builds the tests: it
navigates each scene once per run and holds that one result to every check that
applies to the scene.  Navigation renders each scene and runs the full ensemble.  The
module is therefore ``@pytest.mark.integration``.  It needs no holdings or SPICE.
"""

import pytest

from tests.integration.sim_scene_checks import scene_class_tests

pytestmark = [pytest.mark.integration, pytest.mark.sim_integration]

TestRingSystem = scene_class_tests(__file__)
