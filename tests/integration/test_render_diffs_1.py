"""Render check of scene directories, part 1 (see ``render_diff_check``).

The scene directories of this part are in ``RENDER_DIFF_PARTS`` in
:mod:`tests.integration.render_diff_check`.  The module is one of several so that
``--dist=loadfile`` can run the parts of the render check on different workers.
"""

import pytest

from tests.integration.render_diff_check import render_check

pytestmark = [pytest.mark.integration, pytest.mark.sim_integration]

test_every_scene_has_a_current_render = render_check(__file__)
