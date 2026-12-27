"""Conventions the renderer and the navigator's simulated frames share.

Both sides of the information boundary import these modules, so the image the
renderer draws and the prediction the navigator makes follow the same conventions.  The
body geometry is not always shared: the renderer draws a mesh body as a polyhedral mesh and
the navigator predicts it as an ellipsoid, so a mesh scene's recovery error includes the
shape mismatch as well as the planted scene error:

- :mod:`spindoctor.sim.shared.albedo`: the conversion between a published geometric albedo
  and a normal albedo.  The renderer and the navigator's body model share it.
- :mod:`spindoctor.sim.shared.ellipsoid`: ellipsoid shading geometry.
- :mod:`spindoctor.sim.shared.inplace`: helpers that give an expression built in
  place the result its plain form returns.
- :mod:`spindoctor.sim.shared.lighting`: the light direction and the Henyey-Greenstein
  phase function.
- :mod:`spindoctor.sim.shared.mesh`: polyhedral-mesh geometry for irregular bodies.
- :mod:`spindoctor.sim.shared.ring`: ring-edge geometry.
- :mod:`spindoctor.sim.shared.ring_layout`: the radial layout of each ring feature
  kind.
- :mod:`spindoctor.sim.shared.stars`: catalog star records built from scene star
  parameters.
- :mod:`spindoctor.sim.shared.spherical_harmonics`: real spherical-harmonic
  synthesis.

A module here imports nothing from the simulator outside this package except
:mod:`spindoctor.sim.scene.fields`, so it never loads the renderer, the scene rules,
or the editor.  The package imports nothing (see :mod:`spindoctor.sim`).
"""
