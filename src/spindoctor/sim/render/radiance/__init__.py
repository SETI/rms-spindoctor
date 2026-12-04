"""The scene-radiance stage: the noise-free signal image.

- :mod:`spindoctor.sim.render.radiance.compose`: compose the bodies, rings, stars, and
  sky into the signal image.
- :mod:`spindoctor.sim.render.radiance.compositing`: the far-to-near compositing of
  the bodies and the ring system, and the depth-ambiguity checks.
- :mod:`spindoctor.sim.render.radiance.sky`: the background sky field.
- :mod:`spindoctor.sim.render.radiance.stars`: the catalog stars and the point-mass
  deposit.
"""
