# Validation scene measurements

This report holds the measurements behind the simulator guide's account of the
large-body scenes and of the Saturn limb scene
(`docs/dev_guide/dev_guide_simulator.rst`, the "Large-body scenes" section and
the `mixed_content` paragraphs). Each scene was navigated on the 24 draws of
`tests.integration.sim_sweep.SWEEP_DRAWS`. For each draw,
/seti/newnav/capped-run.sh `validation_accuracy.py record` writes the fused error in pixels and that error
in units of the reported sigma, and `--only NAME` restricts a run to one scene.
The reported sigmas in pixels below are the navigation results' own uncertainty
on each axis, on the same 24 draws. Each scene's YAML comment gives its
own measured outcome.

## Large-body scenes

The scenes are in `tests/integration/sim_scenes/large_bodies/`.

In view: 36% of the disc and 25% of the limb of `rhea_overflows_frame`, and 30%
of the disc and 27% of the limb of `tethys_mostly_offscreen`.

Over 24 draws each scene is a success at low tier every time. `BodyLimbNav`
takes part in every answer. It carries the answer alone on
`enceladus_crescent_high_phase` and `tethys_mostly_offscreen`, and
`BodyDiscCorrelateNav` joins it on `enceladus_full_fov` and
`rhea_overflows_frame`. The fused answers land 0.51 to 0.79 px off. Each
reported sigma is 2.3 to 2.6 px, more than three times the error, and it holds
the tier low.

When the scenes are rendered with the Lambert law instead of the lunar-Lambert
law, the fused error falls by 29% on `enceladus_full_fov` and by half on
`tethys_mostly_offscreen`, and it moves by 0.03 px or less on the other two.
The navigator's Lambert template causes that part of the error (#1110).

On `rhea_overflows_frame` and `tethys_mostly_offscreen`, `BodyDiscCorrelateNav`
lands on a half pixel on both axes on every draw, 0.97 and 1.22 px off, and it
is flagged spurious on Tethys (#482).

`BodyBlobNav` lands 2.6 to 3.2 px off on `enceladus_full_fov` and 92 px off on
`enceladus_crescent_high_phase`, at confidence 0.4 without a spurious flag
(#975).

## Saturn's limb beside its rings

The scene is
`tests/integration/sim_scenes/mixed_content/saturn_limb_rings_nac.yaml`.

The geometry comes from a real frame outside the image library, because no
library frame shows Saturn's limb and a ring edge together at this scale. The
scene's YAML comment gives the frame and how it was chosen.

Over 24 draws it is a success at medium tier every time. `BodyDiscCorrelateNav`
lands 0.063 to 0.068 px off, `BodyLimbNav` 0.671 to 0.678 px, and
`RingAnnulusNav` 0.574 px. All three join the consensus, and the fused answer
lands 0.582 to 0.591 px off, at 0.38 to 0.39 times its reported sigma of 1.5 px.
