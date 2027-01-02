# The dense ring study: results

This report holds the measurements of the dense ring study, made by
`util/sim_reports/dense_ring_study.py` on the `dense_rings` scenes in
`tests/integration/sim_scenes/dense_rings/`. The simulator guide describes the study's
method and its main findings, in the section "Choosing among competing edges". The
records behind every number here are in `util/sim_reports/results/dense_ring_study.jsonl`,
and `python -m util.sim_reports.dense_ring_study --tables` prints the tables built from
them.

## The scenes

The `dense_rings` scenes are full-size frames of Cassini's narrow angle camera. Each has a
pointing error of 21 to 34 px and the camera's measured twist of 0.0115 degrees, with
roll fitting off as the camera ships. Offsets and starts are given as (v, u) pairs in
pixels. Over the 24 draws of each scene:

- `keeler_gap_unlit_ansa` draws the Keeler gap on the unlit face, 28 degrees from the
  ansa, from 250,000 km, beside 453 one-kilometer bins of a radial profile measured on a
  library frame. The radial scale at the frame center is 1.46 km/px and the gap is 25 px
  wide. Its edges curve with a radius of about 7,000 px, bending 24 px across the frame.
  The ring albedo of 0.90 puts the brightest bin and the median bin at the frame's
  measured I/F. The detector settings are not the frame's. The scene is shot through
  CL1+CL2 for 0.56 s, the median exposure of real frames of the unlit face of the C to A
  rings at this ring opening, Sun elevation, and phase. The edge fit lands 1.614 to 1.619
  px off at 31.0 to 31.9 times its reported sigma, a success at medium confidence, 0.840,
  on every draw.
- `a_ring_edge_f_ring` draws the outer A ring at 10 km/px from its unlit face, with the
  observer 18 degrees from the ring plane, the Sun 26.7 degrees above it on the other
  side, and a phase of 156 degrees. The F ring lies 344 px outside the A ring's edge, and
  the Encke gap's central ringlet sits inside the gap. The F ring is the core, the two
  strands, and the three-Gaussian dust envelope of `f_ring_dusty_halo`, with a third
  strand 42 km inside the core's centroid. It is drawn on the image only, and the ring
  catalog and the navigator's view leave it out. Its optical depths were fitted on a
  render of `f_ring_dusty_halo` whose line of sight meets the F ring core 49.5 degrees
  below the ring plane. That render has the Sun 26.7 degrees above the ring plane, as this
  scene does, so the F ring's brightness here follows from those depths. Saturn's shadow
  ends about 123,700 km from the planet's center, short of the frame. The stacked profile
  peaks at I/F 0.162, 4.0 times the A ring bulk's I/F of 0.041, and the envelope peaks at
  0.97 times it. The scene is shot through CL1+CL2 for 0.82 s, the median exposure of the
  most common filter combination among real full-frame frames of the unlit face at this
  ring opening, Sun elevation, and phase. The F ring's core clips in 1,616 pixels. The
  core and each strand carry two kinks, whose amplitudes, widths, and longitudes are
  illustrative. The A ring's edge bows 100 px across the frame. The edge fit lands 0.585
  to 0.599 px off, mostly along the edges, at 15.77 to 16.11 times its reported sigma, a
  success at confidence 0.941, the high tier, on every draw. On the committed draw the
  answer lands at the same error and sigma with the F ring or its kinks left out.
- `a_ring_low_opening` draws the same cataloged edges, with an illustrative F ring and
  Encke ringlet of its own, at a ring opening of 2.5 degrees. The edges become nested
  hairpins about the ansa, and along their arms the rings' radial direction is squeezed by
  sin(B), 0.044, so the Keeler gap is narrower than a pixel over most of its arc. The
  frame succeeds at medium confidence, 0.915, on every draw, 0.091 to 0.093 px off at
  0.173 to 0.177 times its reported sigma. The annulus correlation is the only technique
  in the consensus.
- `maxwell_hidden_eccentricity` draws the Maxwell ringlet with its measured
  eccentricity, 4.04 to 5.86 px inward of the circular orbit given to the navigator.
  The edge fit follows the drawn ringlet and lands 5.669 to 5.670 px off. It flags the
  answer spurious on every draw, and the ensemble refuses the frame.
- In `b_ring_saturated_plateau` a 2 s exposure through CL1 and CL2 saturates the B ring
  into a flat plateau beside the Huygens gap, with the Herschel and Russell gaps in the
  Cassini Division beyond it. The exposure is the median exposure of the real frames of
  these edges whose B ring reads the saturation level. In the frame, 77% of the pixels
  read it. The saturated edge reads farther out than the same edge unsaturated, and the
  edge fit lands 3.514 to 3.530 px off at 76.0 to 77.7 times its reported sigma, a
  success at medium confidence, 0.840, on every draw.
- `huygens_gap_catalog` takes the Huygens gap region at 2 km/px straight from the ring
  catalog in km, with every radial and inclination mode of its edges, and draws it in
  perspective from 333,000 km. The coarse search scores two alignments almost equally, and
  the edge fit lands 4.536 to 4.539 px off on every draw, at 91.3 to 93.1 times its
  reported sigma, a success at medium confidence, 0.840.
- `f_ring_dusty_halo` draws the F ring alone at 2.0 km/px across and 2.6 km/px radially,
  its core, two strands, and dust envelope, over background stars. The navigator knows the
  stars and the core. The star techniques carry the answer, which lands 0.007 to 0.028 px
  off at 0.02 to 0.09 times its reported sigma, a success at high confidence, 0.95, on
  every draw.
- `keeler_gap_narrow_catalog` is `keeler_gap_unlit_ansa` with the navigator's Keeler
  gap 24 km wide, against about 34 km drawn by the profile. The edge fit lands each edge
  on a bin of the profile, 19.086 to 19.094 px off at 40.9 to 41.3 times its reported
  sigma, a success at medium confidence, 0.840, on every draw.
- `b_ring_uncataloged_gap` is `b_ring_saturated_plateau` with the Russell gap drawn
  but left out of the navigator's ring catalog, and with its planted offset reversed in v.
  The edge fit lands each predicted edge on a drawn edge farther out, 86.034 to 86.053 px
  off at 218.6 to 236.0 times its reported sigma, a success at medium confidence, 0.840,
  on every draw.

Turning a frame about the boresight slides a curved ring edge along itself by about the
twist angle times the edge's radius of curvature on the sky. The twist is not what puts
the error of `a_ring_edge_f_ring` above three times its reported sigma. With the twist
removed, its committed draw lands 0.853 px off, at 31.0 times its reported sigma. The
other scenes were not measured without the twist.

## The edges kept by the navigator

The navigator leaves out a feature whose two edges lie closer together than two pixels of
the finest radial resolution along it. On `huygens_gap_catalog` it leaves out the Strange
ringlet, 1.7 km wide against 6.1 km for two pixels there.

## The four parts

The study has four parts:

- Every scene is navigated on 24 draws of its detector noise and its random content.
- Every scene whose answer comes from a ring technique is navigated on its committed draw
  with its planted offset set to each of 16 points: 15 or 40 px either way in v and 45 or
  120 px either way in u, across the camera's search window.
- A narrow gap and a narrow ringlet are drawn at five widths each, on four draws, and the
  navigator is given the width drawn. The gap is the Keeler gap cut out of the uniform A
  ring sheet of `a_ring_edge_f_ring` at 10 km/px, 5 to 75 km wide. The ringlet is the
  Huygens ringlet of `b_ring_saturated_plateau` at 4 km/px, 2 to 40 km wide.
- The navigator is given a ring catalog that differs from the drawn rings. Each navigable
  feature of a scene that has several is drawn but left out of the catalog, one at a
  time. The Keeler gap beside the measured profile of `keeler_gap_unlit_ansa` is given to
  the navigator 6, 12, or 24 km wide, while the profile's own bins draw the gap about 34
  km wide.

## Draws, where the catalog matches the drawn rings

On the six scenes whose catalog matches the drawn rings, every accepted answer chooses the
right edges. Over their 24 draws, that is 144 of 144 fused successes, 96 of 96 edge-fit
answers, and 24 of 24 annulus answers. In the table below, the radial miss is the largest
over the kept edges of a frame, in pixels of the radial resolution where each edge lands.

Accepted answers where the catalog matches the drawn rings, over 24 draws:

| Scene | Technique | Error (px) | Radial miss (px) | Error over reported sigma | Confidence |
| --- | --- | --- | --- | --- | --- |
| `a_ring_edge_f_ring` | edge fit | 0.585 to 0.599 | 0.01 to 0.02 | 15.8 to 16.1 | 0.941 |
| `a_ring_low_opening` | annulus | 0.091 to 0.093 | 0.03 | 0.173 to 0.177 | 0.915 |
| `b_ring_saturated_plateau` | edge fit | 3.514 to 3.530 | 1.08 | 76.0 to 77.7 | 0.840 |
| `huygens_gap_catalog` | edge fit | 4.536 to 4.539 | 0.14 | 91.3 to 93.1 | 0.840 |
| `keeler_gap_unlit_ansa` | edge fit | 1.614 to 1.619 | 0.24 to 0.25 | 31.0 to 31.9 | 0.840 |

`f_ring_dusty_halo` is navigated by its stars, 0.007 to 0.028 px from the planted
offset.

The edge fit's error lies mostly along the edges. Its radial miss is a hundredth to a
quarter of a pixel, except on the saturated B ring, where the saturated edge reads about
one radial pixel outward. The reported sigma covers only a small part of the error: the
edge fit lands 16 to 93 times its reported sigma away, at confidence 0.840 to 0.941 and
the medium or high tier. The annulus correlation on the low-opening frame lands within its
sigma.

## Starts across the search window

Five of the six matching scenes take their answer from a ring technique. They are
navigated from 80 starts across the search window, 16 each. On the saturated B ring, 5
starts are refused as overexposed before any technique runs. The other 75 starts end in
successes, and each puts every kept edge on its own drawn edge. The start moves the answer
along the edges.

Outcomes from 16 starts across the search window:

| Scene | Outcome | Error (px) |
| --- | --- | --- |
| `a_ring_edge_f_ring` | 16 successes | 0.113 to 0.180 |
| `a_ring_low_opening` | 16 successes | 0.129 to 0.150 |
| `b_ring_saturated_plateau` | 11 successes and 5 refusals as overexposed | 1.475 to 1.547 |
| `huygens_gap_catalog` | 16 successes | 4.981 to 5.050 from 15 starts and 8.574 from 1 |
| `keeler_gap_unlit_ansa` | 16 successes | 2.046 to 2.137 from 12 starts and 4.456 to 4.470 from 4 |

On the Keeler gap the answer falls into one of two places along the edges, set by the
start: about 2.1 px or about 4.46 px off, against 1.6 px at the committed offset. The B
ring frames that are refused are the four whose start puts the u offset at +120 px, and
the one at (-40, +45) px.

The catalog of `maxwell_hidden_eccentricity` gives the Maxwell ringlet a circular orbit,
and the scene draws the ringlet eccentric. The edge fit follows the drawn ringlet on every
draw and from each of the 16 starts. Its answer is flagged spurious on every draw. From 15
of the 16 starts it is flagged spurious too, 4.0 px off. From the start at (+40, -120) px
it is accepted, 0.002 px off.

## Narrow widths

The navigator keeps the Keeler gap when it is at least 19.93 km wide, twice the
finest radial resolution of 9.963 km/px along it. It keeps the Huygens ringlet from
8.70 km wide, twice the ringlet's finest radial resolution of 4.350 km/px. At 20 km the
gap is only 0.07 km wider than its limit, and the navigator keeps it. Where the navigator
keeps the feature, the edge fit chooses the right edges. On the Keeler gap frames it lands
0.166 to 0.675 px off from 20 to 75 km wide, with the smallest error at 20 km. On the
Huygens ringlet frames it lands 3.511 to 3.532 px off at 19.6 and 40 km. The navigator
leaves out the Keeler gap at 5 and 10 km and the Huygens ringlet at 2, 4, and 8 km. When
the feature is left out, the edge fit chooses the right edges among the frame's other
edges. It lands 0.688 to 0.702 px off on the Keeler gap frames and 3.044 to 4.488 px off
on the Huygens ringlet frames.

## Catalogs that differ from the drawn rings

A catalog that differs from the drawn rings is where the edge fit chooses wrong edges and
reports them with confidence:

- Of the 22 navigations that leave one navigable feature out of the catalog, 2 land on
  wrong edges and 20 choose the right edges. The 2 leave the Herschel gap or the Russell
  gap out of the saturated B ring frame. The fit lands 87.2 px off, at 262 and 285 times
  its reported sigma, at confidence 0.840 and the medium tier. Every predicted edge lands
  on a drawn edge farther out. Among the 20, leaving the Encke gap out of the catalog
  turns the low-opening frame into a refusal. The answer lies 0.16 px off and is flagged
  spurious. With the Maxwell gap or the plateau's outer edge left out of the
  hidden-eccentricity frame, the fit's answer follows the eccentric ringlet 5.67 px off
  and is accepted at the medium tier.
- Given the Keeler gap 24 km wide beside the profile's 34 km gap, the fit lands 19.09 px
  off on every draw at the medium tier, each edge on a bin of the profile. Given 6 km, it
  lands 4.87 px off, each edge on a wrong edge. Given 12 km, it chooses the right edges,
  0.44 to 0.47 px off.

Two of the `dense_rings` scenes hold these confident wrong-edge answers.

`keeler_gap_narrow_catalog` is the Keeler gap frame with the navigator's gap 24 km wide,
its outer edge about 9 km inside the one drawn by the profile. The fit lands 19.086 to
19.094 px off on every draw, each edge on a bin of the profile, at the medium tier,
confidence 0.840, and 40.9 to 41.3 times its reported sigma. From the 16 starts it lands
on the same bins every time, 19.73 to 21.60 px off. The answer is accepted at the medium
tier from 12 starts and given zero confidence from the 4 whose u offset is -120 px.

`b_ring_uncataloged_gap` is the saturated B ring frame with the Russell gap left out of
the catalog, and with its planted offset reversed in v to (-13.71, +31.26) px. The fit
lands 86.034 to 86.053 px off on every draw, at the medium tier, confidence 0.840, and
218.6 to 236.0 times its reported sigma. Each predicted edge lands on a drawn edge farther
out. At the saturated B ring frame's own planted offset, (+13.71, +31.26) px, the detector
noise decides which edges the fit chooses, and it lands on these wrong edges on 11 of the
24 draws. From the 16 starts the fit chooses the right edges from 2, 1.52 px off, and
lands on the same wrong edges from 9. The frame is refused as overexposed from the other
5, before any technique runs.
