# SpinDoctor Engineering Plan (Tracks B-F)

*The implementation-detail companion to `plans/PROGRAM_PLAN.md` for
everything outside the validation and calibration science (Track A, which
has its own detail plan in `plans/VALIDATION_AND_CALIBRATION_PLAN.md`).
Each item below carries enough context — current behavior, files, fix
direction, constraints, acceptance — to be handed to a developer or an
implementing model with no other briefing beyond `/seti/newnav/CLAUDE.md`.
Issue numbers are the tracking source of truth; where this plan and an
issue disagree, update whichever is stale.*

Conventions that apply to every item here: project rules in
`CLAUDE.md` (line length, mypy strict, pdslogger-only logging, pytest
style, Conventional Commits); after any change that can move navigation
output, run the library cross-check
(`util/calibration/library_crosscheck.py`) and the sim integration suites
and account for every delta; never edit a library sidecar's `expected.*`
fields to match current behavior.

---

## Track B — Navigation correctness

Ordering within the track: the confidently-wrong defects (#346, #755, #350), because the agreement study consumes
ensemble output at scale and several curated library frames pin these as
standing red regressions. Then the coarse-lock remainder (#373), then the
investigation/design items (#25, #128/#150), with the smaller decision items
(#130, #239, #338) as fill. #558 records why the confidently-wrong family
comes first: confidence calibration (WS-5) anchors on the cross-technique
agreement study, and a technique that answers confidently wrong corrupts the
agreement statistic itself, so either the family closes before the study
collects or the study leaves out every frame such a technique contributed to.

### #949 — 427 Cassini cruise frames timed one exposure late (Priority 2, upstream)

**Done (PR #1083).** SpinDoctor reads Cassini ISS frames through rms-host-cassini
0.2.0 or later, which carries the fix for SETI/rms-host-cassini#3. Checked
2026-12-10 with 0.2.0: W1294561143_1 ends at `IMAGE_TIME`, a 46 s exposure.

Release 0.1.1, read since #952, started each exposure at the label's
`START_TIME`. On 427 COISS_1001 frames (1999 cruise) taken with the shutter
enabled, that time equals `IMAGE_TIME`, the shutter-close time, so the frame's
geometry was computed one whole exposure late (46 s late for W1294561143_1).
The issue first counted 2,812 frames; the other 2,385 have the shutter disabled,
and their labels define `START_TIME`, `STOP_TIME`, and `IMAGE_TIME` as all equal
to the start of the exposure window, so 0.1.1 already timed them correctly.
They are dark frames that record no scene. None of the 75 library frames is
affected, so no test shows it.

Any of the 427 frames navigated with 0.1.1 needs to be navigated again. Their
documents also fail the C-matrix reader's midtime check against documents
written before the move.

The rotation work sits outside that ordering and has its own sequence: one
convention about the image center first (#434), then wider distortion cohorts
(#561), and only then any decision to fit rotation again. A conflicted result
dropping its fitted rotation (#521) waits on the same convention and cannot
fire until fitting is enabled somewhere, and so does the star pair search's
fitted rotation, which `StarUniqueMatchNav` neither bounds by
`max_rotation_deg` nor compares between pairs (#863).

The ensemble-independence family (#222 seeded single-star refine, #317 two
ring techniques on one catalog, #339 scattered-light disc/limb) is closed by
`src/spindoctor/nav_orchestrator/ensemble_independence.py`
(`resolve_independent_estimators`), which resolves the winning consensus group
into mutually independent estimators before the merge: a seeded single-star
refine is dropped when a stronger non-single-star witness is present; two ring
techniques and (on a scattered-light frame) disc and limb are each collapsed to
a single representative. The scattered-light signal is a runtime
background-gradient score
(`src/spindoctor/support/background_gradient.py`, surfaced on
`NavImageClassifierResult`) ported from the cohort-curation prescan. See the
"resolve independent estimators" step in the ensemble dev guide. The collapse
uses the conservative rho=1 (fully-correlated) model; #380 tracks the
follow-up to fit an explicit per-family cross-covariance from the agreement
study and recover the partially-correlated precision, gated on real-frame rho
measurements (#225). A related ensemble question is open as #557: the
combined confidence caps at 0.99 (`COMBINED_CONFIDENCE_CAP`, with
`AGREEMENT_FACTOR_CAP`), and two significant results whose weighted mean
confidence reaches 0.66 already reach it, so a monotonic calibration map
cannot separate the frames the cap collapses onto one value.

The confident-wrong body-nav family (#328 high-phase haze crescent, #291
extreme-shape-mismatch disc/limb consensus) is closed by the cross-technique
body-witness veto: it declines the high-phase haze-crescent gate-passing ~30 px
success and reports the extreme-shape-mismatch disc/limb consensus conflicted
rather than a confident-wrong 10-17 px lock. The body-body occlusion pair (#326
BODY_DISC template, #327 `visible_arc_fraction` / `visible_lit_fraction` report)
is closed by making `NavModelBody` body-body-occlusion-aware: the correlation
template is trimmed against nearer-body occlusion and the visible-arc and
visible-lit fractions no longer over-credit an occluded limb. The star-matcher
robustness items are closed as well: triplet canonicalization is geometric
(opposite-side-length), deterministic and rotation-stable on equal-brightness
fields (#337); the widened saturation match prefers the brightest qualifying
reference rather than the nearest (#376); and a single-bright-star wide-offset
lock exists, gated behind two uniqueness margins and default-off pending an
image-library false-lock sweep (#367). The low-phase limb gate (#281) is closed:
a `BodyLimbNav` coarse-seed mis-lock below 15 deg phase is flagged spurious by an
unconverged-at-trust-boundary gate. The ring-annulus occlusion trim (#378) is
closed: the RING_ANNULUS correlation template is trimmed for planet occlusion,
the annulus-side analog of the ring-edge trim. The post-recalibration library
reds are closed in turn: a lone brightness-centroid blob that a corroborated
star consensus contradicts is now dropped from the ensemble math, so a correct
multi-star fix commits instead of conflicting on the blob outlier (#351); and
the star-navigation hardening (two-star unique-match assignment plus multi-star
refine) locks the small-offset WAC cruise field that previously self-flagged
all-techniques-spurious (#352). The Iapetus shape-lock veto misfire (#392) is
closed the same way on the geometric side: the shape-lock verdict is suppressed
when a trusted (non-spurious, non-single-star) star fix agrees with the
geometric consensus offset the blob disputes, so an albedo-dichotomy-biased
centroid no longer vetoes a star-confirmed limb fit. The residual that a wrong
trusted star fix could itself corroborate a wrong geometry -- downgrading a safe
`conflicted` to a confident-wrong `success` in that corner -- is tracked in #394.

### #521 — the fitted rotation a conflicted result drops (deferred)

`NavResult.conflicted` declares no `rotation_rad`, so a conflicted result on
a rotation-fitting instrument drops the twist its own ensemble measured, and
everything downstream reads it as 2-DoF: `rotation_fitted` computes `False`,
a corrected `cmatrix` is built from the translation alone, and the image is
eligible for a segment. The outcomes invert with respect to trust — a
*success* result is refused a segment as `rotation_unsupported` while a
*conflicted* one is written into the kernel with an attitude wrong by exactly
the twist thrown away. The document is internally inconsistent too: a 3x3
`covariance_px2` with no `rotation_deg`, where the metadata chapter documents
matrix shape as the signal for degrees of freedom.

**Unreachable, and deferred until it is not.** No instrument fits rotation,
so no result carries a rotation to drop. What re-opens it is any instrument
setting `fit_camera_rotation: true`, which
`test_no_shipped_instrument_fits_camera_rotation` fails on, naming this
precondition. It is not worth doing alone: fitting every technique about the
FOV center (#434) removes the per-technique pivot entirely and needs no pivot
field, so the conflicted path's rotation parameters should be designed with
that rather than bolted onto the present scheme. When it is picked up, 35
test sites already build a `NavContext` with `fit_camera_rotation=True`, so a
regression test needs no configuration change, and the missing case is the
conflicted counterpart of
`test_a_fitted_rotation_of_zero_is_still_a_fitted_rotation`.

### #434 — one rotation convention, about the image center

Rotation is fitted per technique, and each technique picks its own center: a
vertex centroid for the distance-transform family, a composite template
centroid for the disc, and for the star family the *image origin* -- pixel
(0, 0). `_star_helpers` records a `pivot_vu` of the weighted catalog centroid
but returns `translation = det_c - R * cat_c`, which is a rotation about the
origin, and `nav_technique_star_field` takes that value as the offset. The
recorded pivot is not the pivot the reported translation uses.

Because theta is pivot-invariant, this never shows in the angle. It shows in
the translation, which is what the ensemble fuses and what the metadata
reports. Measured on two Galileo star fields, turning fitting off moved the
reported offset by 5.90 and 5.65 px -- `(I - R) * cat_c` for a centroid some
780 px from the origin on an 800x800 frame. So **`offset` means a different
quantity depending on whether a rotation was fitted**, by several pixels, and
any expectation recorded under one convention cannot judge a result measured
under the other.

The design is in the issue: every technique reports its rotation about one
common center, the center of the field of view, converting at the technique
boundary. No pivot field is needed and no fit has to change. What has to be
decided is which point that center is -- the FOV center and the boresight
differ, and the distortion models make the difference real -- and then the
conversion has to be applied and tested per solver.

**This is upstream of the rest of the rotation work.** While the field-of-view
distortion study pivots at the optical center and navigation pivots at the
image origin, the two cannot be compared, so neither a wider distortion cohort
(#561) nor any decision to enable fitting again rests on solid ground. Do the
convention first.

Disc part done in the #126 PR: `BodyDiscCorrelateNav` still searches about the
body center and converts only its reported offset to the field-of-view center,
`d = R^T (s - (R - I)(P - C))`. The other techniques remain open.

### #561 — the distortion cohorts sample too little

Per-instrument twist verdicts come from cohorts that vary from 225 images over
10 sequences down to 18 images over one, and one instrument's is a single
frame. Running the same tool on a second Galileo sequence returns the opposite
sign, three times the magnitude, and the opposite recommendation. The verdicts
that recommend a static kernel correction versus per-frame fitting therefore
rest on samples too narrow to carry them. Widen the cohorts, and state each
verdict's sampling in the report so a mission-wide result is distinguishable
from a single-sequence one. Gated on #434 for the reason above.

### #447 — the round-trip residual (fixed on a held branch; lands with #128)

A technique re-measuring a frame whose pointing was corrected by its own
previous answer should measure zero, and the body techniques do not:
`BodyLimbNav` fell 0.14 px short on `W1637520502_1_CALIB` and
`BodyDiscCorrelateNav` 0.50 px short on `C3446143_GEOMED`. The fix measures
the non-equivariance across the whole library with a sweep harness
(`util/calibration/shift_equivariance.py`, baseline committed), then removes
both body-side causes: a sub-pixel silhouette probe
(`src/spindoctor/nav_model/silhouette_probe.py`) that stops the discrete
polyline extraction from re-rasterizing a ridge instead of translating it,
and a per-axis NCC-quadratic fallback in `evaluate_candidate` for the case
where the upsampled-DFT refinement argmax lands on the window boundary and
the old code reported a pinned +-0.5 px.

The fix is ported onto `main` as the branch `rf_shift_equivariance_v2` (head
519250b4) and held there, by operator ruling, as the base for #128; it is not
merged on its own. Over 66 library frames with six planted shifts each it
cuts `BodyLimbNav`'s median round-trip residual from 0.118 / 0.082 px to
0.051 / 0.047 px (v / u), and `BodyDiscCorrelateNav`'s reference offsets stop
landing on exact half pixels (13 of 21 on `main`, none on the branch). Ring,
star and blob techniques are bit-identical between the two trees. The cost is
absolute accuracy at the limb: on the five library frames that have both an
independent star-only answer and a limb result, the limb answer moves inward
along the lit-limb direction by 0.21 to 0.41 px (mean 0.27 px) and ends
farther from the stars on four of them. The probe moves the model's lit-limb
vertices outward by 0.11 to 0.18 px, onto the geometric limb, and the image
edge sits inside that limb (#150); `main`'s ridge-center vertices sat inside
it too and partly canceled the offset. Merged alone, the fix would put that
bias into every limb answer and product, so it lands with #128 (below). The
measurements are on #447, which stays open until then.

What the work filed
rather than fixed: RingEdgeNav's planted-shift round trip (#476, same
family as #346 and #373; measured across the edge normal the technique is at the DT
floor, the ensemble's error there was the rank-1 axis quantization fixed
below, and #476 closed on that across-edge criterion, leaving the along-edge
part to #755); `BodyDiscCorrelateNav` still misses by
up to ~1 px on a weakly-constrained axis (#482); and the library pins the fix
moves need re-ratcheting when it lands (#483, which cannot be done
meaningfully until #288 is reconciled).

### The ring routing decision, and #346 — the remaining confident-wrong ring-lock

Ring routing for Saturn is decided and shipped: every scene at or above
25 km/px radial resolution feeds the annulus composite
(`feature_emission.ring_annulus.planets.SATURN.kmpp_threshold`), and the
per-edge DT fit receives only sub-25 km/px scenes. The basis is a 131-frame
clean-truth head-to-head (operator-audited, bundle defect lists applied)
that measured the edge fit wrong-when-accepted at 5% / 13% / 56% / 100% in
the 300-1000 / 100-300 / 25-100 / 0-25 km/px bands while the annulus fit was
wrong on zero accepted answers at every band, so the annulus route covers the
regimes that comparison validates, everything at or above 25 km/px. The edge
fit degrades toward fine
resolution, where the ring alias lattice resolves into many distinct similar
concentric edges and the shape-only fit locks the wrong one -- which the
rendered-brightness template disambiguates. Below 25 km/px the trustworthy
evidence is three frames on which neither technique is validated (the edge
path re-locks catastrophically on all three; the annulus near-misses twice
and fails once), so the threshold stops where the evidence stops and the
sub-25 confident-wrong exposure stays open under #346/#755. The threshold is
Saturn-measured only. Two follow-ons are filed: recalibrating the annulus
gates so more of its correct answers are accepted (#566 -- today they veto
many right answers, which costs coverage, not correctness), and a hybrid in
which the correlation fit picks the basin and the edge fit polishes within
it (#567). Measured as a basin selector below 25 km/px, the annulus
correlation was right across the edge on F ring movie frames but 30 to 115 px
wrong on N1492091163, N1467344214, N1867602424 and the Keeler gap frames,
where the edge fit is right, so the hybrid as filed would regress them.

The 25 km/px cut is no longer the intended routing. On 2026-10-28 the
operator ruled, on #822, that a resolved catalog edge (the B ring outer
edge, the Cassini Division, the A ring edges, the Encke and Keeler gaps) is
to be navigated on at coarse scales too, including 90-130 km/px NAC and
coarse WAC frames: the full spokes run refused 601 of 936 NAC frames with
sharp catalog edges in view, because the rings model emits no edge at those
scales and the annulus correlation runs to the edge of its search window.
That work waits with the frozen stack below.

The lattice lock itself is addressed in the coarse seed. The mask-overlap
seed counts every detected edge pixel alike, so where a ring's interior
texture or a scattered-light glow's faint contours run parallel to the
cataloged edge it settles on an alias; the seed is now checked against the
strength of the edges under it, and the strongest alignment replaces it when
the overlap seed sits on edges below 0.8 of that strength. A converged fit
whose matched edges are under 0.005 of the frame's strongest is rejected as
spurious, which catches frames whose cataloged edges lie outside the sensor at
the true pointing. Measured against the published F ring bundle's per-frame
pointing on 1,041 held-out frames below 25 km/px: right answers (within 2 px)
went from 692 to 877, wrong answers from 283 to 129 (alias locks across the
edge from 188 to 4), refusals from 66 to 35, and the median error from 0.84
to 0.69 px. A same-code control, `main` rerun on 150 of those frames,
reproduced the earlier `main` run exactly (status, tier and every fused and
per-technique offset identical on all 150), so these counts carry no
run-to-run noise. No frame `main` answers right is
answered wrong; six frames `main` refuses are answered wrong, all of them
along the edge (2.0 to 19 px). On the 263-frame tuning sample the counts went
from 147 right and 94 wrong to 179 and 68. The axis fix below changes none of
those answers (no held-out frame has an all-straight edge set). On the
library the seed check alone leaves the ring frames' answers where they were
except N1492091163 (below); the axis fix is what moves seven of them.

What remains of the family:

- **The rank-1 axis (fixed).** The rings model signs edge normals radially
  but quantizes their direction to multiples of 45 degrees, and the rank-1
  axis was the dominant direction of those normals, off by up to 22.5 degrees
  for a straight edge at any other orientation. It now comes from the line's
  own vertices: the ensemble's planted-shift round trip across the edge fell
  from a median 0.39 px (worst 17 px) to 0.04 px (worst 0.31 px), and the two
  Encke gap frames of #346 navigate to their operator truth. Five
  `ring_only_flat` sidecars recorded the quantized angle as their constraint
  normal and went red; on 2026-10-27 the operator re-pinned them along the
  line's own normal (the values are recorded in the Operator Playbook), and
  re-pinned the two Encke gap frames' tier from `medium` to `low`, the ring
  orbit channel's. Their `primary_technique` pins, which named BodyBlobNav
  where RingEdgeNav now carries the answer, were moved to RingEdgeNav with
  #754's re-pins (commit 7617c81e), and both frames pass on `main`.
- **Along-edge error on nearly straight edges (open).** An edge that is not
  flagged straight but barely curves across the frame constrains the
  along-edge component only weakly, and the reported covariance does not show
  it. On the 1,041 held-out frames, 115 RingEdgeNav-carried answers are within
  1.4 px of the published pointing across the edge and more than 2 px off
  along it: median 3.0 px, 90th percentile 12 px, worst 36 px
  (N1851237981). 113 of them are reported at the medium tier and 107 with a
  sigma under 1 px. Two remedies were measured on the tuning sample and
  failed, so neither is shipped. Choosing, on a reseed, the member of the
  strength band nearest the prediction instead of the strongest cost
  RingEdgeNav right answers on the 60 reseeded frames (34 to 28; 11 right to
  wrong against 5 wrong to right). Inflating the along-edge variance by the
  vertex-scatter eigenvalue ratio in the covariance the ensemble fuses cut
  wrong answers at medium or high from 66 to 20, but demoted 75 answers that
  were right on both runs to low (right answers at medium or high fell from
  178 to 91), and turned 8 right answers wrong where a star or body-blob
  answer took over the along-edge component (5 went wrong to right).
  Together the sample went from 179 right and 68 wrong to 170 and 80. The
  untried design keeps the ensemble covariance as it is and lowers only
  RingEdgeNav's own confidence on a nearly straight edge, and is tracked
  as #755. #766 carries a fix (the edge's covariance taken from the arc's
  own geometry rather than the distance transform's staircase), frozen with
  the rest of the stack below; #755 stays open until a full F ring bundle
  run on merged code confirms it.
- **One strong step, two cataloged edges (open).** Where cataloged edges lie
  a few tens of pixels apart, the strongest alignment can lay the wrong one
  on the strong step: 5 of the 1,041 held-out frames, 7 to 49 px across the
  edge (N1851240381 at 49 px), all at the medium tier.
- **Alias locks across the edge (open, #373).** Answers displaced across the
  edge by a distance that matches no spacing between cataloged edges went
  from 188 to 4 on the 1,041 held-out frames: N1492091385 (45.0 px),
  N1851236541 (43.8 px), N1492064782 (34.4 px) and N1851226701 (3.8 px),
  all at the medium tier. With the 115 along-edge answers, the 5
  neighboring-edge locks and 5 answers carried by star techniques, they are
  all 129 wrong answers.
- **Few stars against a ring edge (for the sparse-star work).** Three F ring
  movie frames the published bundle navigated on stars (N1746561771,
  N1538201454, N1579830292, from a separate reviewer sample) are
  `conflicted` on `main`, where the one- or two-star answer is 0.04 to
  0.26 px from the published pointing. With the seed check RingEdgeNav
  returns an answer 2.6 to 4.6 px from the star answer instead of an alias,
  and the ensemble reports a success 2.7 to 4.7 px from the published
  pointing, N1746561771 at the high tier: one or two stars do not outweigh
  the ring-edge answer. This belongs with #621 and with the
  along-edge item above.

- **#346** — three library frames (N1492091163, N1867601758, N1867602424),
  none on a wrong lock. N1492091163's 94 px alias is gone:
  RingEdgeNav converges 1.1 px from operator truth, and a two-star
  StarRefineNav then moves the fused answer 0.7 px in du, to 1.70 px in du
  from truth at the medium tier (the sparse-star family's behavior); its
  `failed` pin wants a decision, and the issue stays open on it. The two
  Encke gap frames are the rank-1 axis above: their offsets now land on
  operator truth at the `low` tier, and on 2026-10-27 the operator re-pinned
  their tier from `medium` to `low`; #754's re-pins moved their
  `primary_technique` pins to RingEdgeNav, and both pass on `main`.
  Exposure is limited to the sub-25 km/px regime by the routing decision
  above.
- **#476** (closed) — its acceptance criterion read: "any fix should drive
  the RingEdgeNav rows of the shift-equivariance sweep toward the
  DT-technique floor (~0.06 px) on the `ring_only_*` and `ring_plus_body`
  library sets, using the committed baseline as the before-measurement". On
  2026-10-27 the operator restated it as the across-edge component, which is
  met: on those frames RingEdgeNav's round trip along the edge normal is a
  median 0.03 px (worst 0.31 px), and the ensemble's 0.04 px (worst
  0.31 px). The raw rows still carry the along-edge part: RingEdgeNav's
  median |residual| is 4.2 / 1.7 px (v/u), against 3.6 / 1.6 px on the
  earlier `main`. Every frame in those rows has a straight or nearly
  straight edge set, and the remainder lies along the edge, where a straight
  edge carries no information and a nearly straight one very little; that
  part is #755's.

### #350 — post-recalibration resolved-body red

- **#350** — the issue names two frames, and the measurement attributes one
  of them elsewhere: N1484593951 misses the offset tolerance by ~2 px after
  the recalibration, while N1686349893's disagreement is a stale
  `primary_technique` pin on #483. One debugging session against the first
  frame; its sidecar pins it red until resolved.

### #373 — DT coarse-prior search vs competing edge populations

The coarse NCC search over the distance-transform image can lock onto the
wrong edge population and hand the Levenberg-Marquardt refine an
unrecoverable prior (`src/spindoctor/nav_technique/dt_fitting/coarse.py`).
The polarity-weighted seed serves the techniques whose polarity is
predictable; RingEdgeNav stays polarity-blind. Its seed is checked
against edge strength (above): the mask-overlap seed is kept unless the edges
under it are below 0.8 of the strongest alignment in the window, and a fit
whose matched edges are under 0.005 of the frame's strongest is spurious.
That covers competing populations weaker than the cataloged edge -- a ring's
interior texture and a scattered-light glow's faint contours -- which were
most of the lattice locks (alias locks across the edge from 188 to 4 on the
1,041 held-out frames). What remains:

- a competing population stronger than the cataloged edge, such as a body
  limb in the search window: the check prefers the strongest step whatever
  produced it, so it does not separate them;
- the held-out frames still wrong across the edge: 5 neighboring-edge locks
  (7 to 49 px) and 4 alias locks (N1492091385, N1851236541, N1492064782,
  N1851226701; 3.8 to 45 px), all at the medium tier;
- the issue's own calibration datapoint, `N1467344214_2`, has not been
  re-measured against the issue's gate (the #179 no-net-new-failures gate
  over the `ring_only_*` library set);
- whole movies locked across the edge: all answered frames of the 2007
  spokes movie ISS_037RI_SPKMRHPDF002 (#778) and the two F ring radial
  locks N1601496278 and N1492071146. #779, in the frozen stack below,
  checks the seed against nearby edges and does not move #778's frames.

### #621 — the sparse star frames still refused

Status: the work below merged as #754 on 2026-11-03 and closed #622, #623,
#639, and #763; the measurements in this section are of that code. #621
stays open. The fixes for the refusals it left (cosmic-ray hits crowding
the star field's detections, #764, and faint stars against ring texture,
#769) are in the frozen stack below; on that stack's code the F ring movie
navigated 1006 of its 1030 frames.

Measured on all 1030 frames of the `ISS_006RI_LPHRLFMOV001_PRIME` F ring
movie, where stars are the only technique that can navigate at all (the ring
catalogs carry no F ring), against the published F ring bundle's per-frame
pointing. Star navigation navigates 771 frames (74.9%, from 424), every one
within 2 px of the bundle, against the bundle's 96.6%. The causes of refusal
fixed so far: the star field's detections were ring pixels until isolated
sources were required; the unique match tried only the brightest two
predictions inside a window smaller than the 43 px pointing error; and its
centroid took the brightest pixel of the window, so a ring, a neighbor, or a
cosmic ray won the star's window (#639, done). A one-star solution is marked
`single_star_only` and capped at the low tier, and a shared star counts as one
witness (#622, #623, both done).

The same code was measured on every star-navigated frame of the published F
ring bundle (305 observations), with one third of the observations held out
before any tuning. Every parameter was derived on the other two thirds; the
held-out numbers below are the last of four looks at the held-out third
during development, so they are not a single blind test. On the held-out Cassini NAC frames it navigates 2595 of
4205 within 2 px (from 1744 on `main`) and 16 more than 2 px wrong (from 64);
on the frames tuning was done on, 6945 of 10362 (from 4206) and 66 wrong (from
231); 49 of those 66 rest on one star and carry the low tier.
The refused held-out NAC frames divide by what the image holds at the
bundle's pointing:

- 590 have no catalog star brighter than the limiting magnitude at all. The
  limit (`star_max_usable_vmag`) is conservative for short exposures: a
  0.26 s NAC frame gets a limit of 9.0, where stars 3 mag fainter are visible
  (#130).
- 575 show one usable star as an isolated point source and 270 none. A single
  star cannot check its own identification, so the unique match refuses it
  unless it outshines every other predicted star by 1.5 mag and lies within
  30 px of its prediction. These frames need evidence beyond one frame: the
  fainter stars above, or a prior from neighboring frames.
- 156 show two or more stars, but a window's strongest detection is not one
  of them. The pair search now takes each window's three strongest isolated
  sources and the offset the most stars back (below).
- 19 show two or more stars that the windows do find, refused for reasons not
  yet examined.

Stars get no search window of their own: the unique match searches each
star over the instrument's offset window (`extfov_margin_vu`), axis by axis,
as every technique does, and believes a lone star only inside the ellipse
whose semi-axes are a fraction of that window that each camera sets
(`one_star_ellipse_fraction` in the instrument configuration, required of
every camera). The NAC's 0.6 is the 30 of 50 px radius measured on the tuning
frames, and on a full NAC frame, whose window is (50, 140) px, the ellipse is
(30, 84) px; the WAC's is 0.7, 9.1 px of its 13 px window. The NAC's window
already holds 98.7% of its tuning frames on each axis (50 full-frame px; its
error reaches 82). The WAC's did not, so its margins for 512 and 1024 px
images are widened from `[5, 10]` to `[7, 10]` and `[13, 13]`: 98.7% of its
frames lie within 12.4 full-frame px on each axis, and its error reaches 14.
Every margin is provisional; #830 sets one offset window per camera for
every technique from full runs.
Measured with per-camera star windows of 13 and 9 px, the WAC navigated 386
of its 794 tuning frames within 2 px (340 on `main`) and 13 of its 113
held-out frames (8 on `main`); 97 of those 113 have no usable catalog star,
the same limiting-magnitude cause as above.

Because the padding of the extended field of view is the offset window,
every star the catalog predicts has a window that reaches the image, and the
filter that set aside stars out of reach (#763) has nothing left to set
aside. On F ring frame `N1862698331` with the deeper photometric limit of
#755, the five brightest stars lay where the 50 px window of the time could
not reach the image; the NAC's 140 px margin across samples now reaches
them, so they take pair-search places again. Whether that frame and others
like it are refused again is for the full runs of #830.

Searching the whole offset window broke the pair search as it was: each
star's detection was its window's strongest matched-filter peak, and a
(50, 140) px window is often won by a ring's flank, a brighter star, or a
cosmic-ray hit, so frames whose stars were plainly visible were refused
(library frame `N1550270436` then fell back to a body centroid 15 px wrong).
The operator ruled that windows are not narrowed to hide that, so the
matching was made robust over the whole window instead. Each window yields
its three strongest isolated point sources; every two of them in two stars'
windows that agree within `max_residual_px` form a pair, backed by every
searched star with a source where the pair puts it; the best backed pair the
other stars do not refute is the answer, and of equally backed ones the
brightest for its stars' catalog magnitudes. An offset is refuted when
three other stars are each found elsewhere as the one source as bright as
they should be and none at it, or when brighter stars that the offset puts
on clear sky in the image show nothing there and outnumber those found.
Replayed on the star inputs of 1986 F ring and spokes frames (a 3186-frame
star set run on the branch's earlier head), the search answers 222 frames
that the strongest-detection rule refused, 215 within 2 px of the bundle
and the other 7 confirmed by stars over the bundle's pointing, and loses
none; one 36 px coincidence (`N1760833094`) is now refused. Rerun through
the whole pipeline (620 frames: the 470 the replay changed and 150
controls), 61 F ring frames whose answer was wrong become `conflicted`, 60
of them because the stars, right, disagree with a wrong ring answer; 21
refused frames navigate, all within 2 px of the bundle; no frame's answer
gets worse except spokes frame
`N1547003113`, whose spokes-bundle pointing two stars contradict.

The lone-star path then failed the same way over the whole window: the
window's strongest peak was often a ring's flank, a cosmic-ray hit, or a
field star, so it refused lone stars the per-camera windows had found and
accepted sources 30 to 100 px from the answer. It now treats each searched
star paired with each of its three candidates as a hypothesis: a source
sharper than a star with no noise allowance (`one_star_max_peak_sharpness`,
7) or brighter per unit of predicted SNR than the camera's bound
(`star_max_peak_per_predicted_snr`, 150 NAC and 40 WAC, measured from the
stars of the F ring and spokes star frames; #844 grounds it in photometry) is
not taken; an
offset one other star contradicts by being absent on clear sky
(`one_star_absent_stars`, 1) is refuted; the survivor brightest for its
star's predicted SNR wins unless another source of its window is within 1.5
of its peak, another star's survivor is within a factor of 4, or a star
within 1.5 mag could be the same source. The 1.5 mag margin no longer
refuses a lone star because a comparable star lies far in the padding.
Replayed on the 1986 star frames against the head before it: 222 F ring NAC
frames refused before answer within 1 px of the bundle and 12 within 2 px,
none loses an answer, and 5 wrong answers (4 of them lone sources 47 to
100 px off) are refused; 17 new F ring NAC answers lie 2 to 36 px from the
bundle, of which stars favor ours on 13, and N1579804085 (36 px),
N1739500982 (32 px), and N1741134965 (2.7 px) show no star at either offset
and `N1848843999` is undecided. Against the per-camera windows (13 to 50 px)
of the version before the ruling, 17 F ring NAC lone stars and 10 spokes WAC
ones are refused: on 15 of the 17 a source nearly as bright lies in the
whole window outside the smaller one, or the star's offset lies outside the
lone-star ellipse; the 10 WAC frames lie at 0.60 to 0.66 of their window,
just outside the ellipse. The operator then widened the WAC's ellipse to 0.7
(2026-11-01): of 12 spokes WAC lone stars refused at 0.60 to 0.72 of the
window, the 11 within 0.70 are taken, a star check finds the star at each
answer, and no other answer of the 1986 frames changes. The pair search stays
at 5 stars, a lone answer the other stars cannot confirm is accepted, capped
at the low confidence tier, and a wide-sigma one-star answer can merge
disagreeing witnesses in the ensemble (#841), to be fixed separately.

A pair the other searched stars contradict is still refused, but a star now
votes for the pair when an isolated point source about as bright as that star
should be sits where the pair's offset puts it, whatever brighter source its
window also holds. With every star represented by its window's brightest
source, cosmic-ray hits outvoted the stars of F ring frame `N1799563905` once
#763 let its pair search run, and the frame, right in the #755 rerun, was
refused; it now answers 0.08 px from the bundle. The brightness test (a peak
within a factor of 4 of the pair's peak per unit predicted SNR, which holds
98% of 492 stars measured on 93 two-star frames) keeps a faint field source or
a two-pixel hit at the moved prediction from canceling the contradiction. Of
287 F ring frames rerun with the pair path, no verdict changes, and the
library is unchanged. One source that overlapping windows return for several
stars now counts once against the pair; no pair was refused as contradicted in
the 2,570-frame #755 rerun, so none of those frames can change.

The Galileo SSI black-sky frames (507 star-calibration frames of `GO_0008`
and `GO_0009`) have no outside pointing, so each answer was tested directly:
at its offset, how many catalog stars sit on an isolated point source found
with a filter sized to the SSI point-spread function (sigma 3 px). `main`
navigates 265 of them, of which 49 are supported by two or more stars, 197 by
one and 19 by none; this code navigates 206, of which 51 are supported by two
or more and 155 by one (capped at the low tier), and the two agree within
0.64 px wherever both have a well-supported answer. Of the 71 frames `main`
navigates and this code does not, 65 rest on one star or none. The other six
are well-supported answers lost to detection scales measured on Cassini:
Galileo's stars are broad (sigma 3 px) and often saturated, so the 4-6 px
isolation annulus crosses the star's own light, the box-median threshold
finds no contrast inside a flat saturated core, and two techniques measuring
the same broad star land up to 1.8 px apart, beyond the 1.5 px the ensemble
allows (two of the six report conflicted rather than an answer). Eight
well-supported answers are gained that `main` misses. Sizing the detection
filter, centroid box, isolation annulus and shared-star agreement to each
instrument's point-spread function is the fix, and it needs Galileo frames
with an outside answer to set and check it (#753).

One residual is known, and is tracked as #862: a coincidental pair among few
stars. On the held-out frame `N1760833094` two of four predicted stars agree
to 0.75 px at an offset 35.7 px wrong, reported at the medium tier; the
brightest star is detected
elsewhere and the fourth not at all, so no rule that refuses a pair the other
stars contradict can see it without also refusing correct pairs. Requiring
every other searched star to be found and to disagree costs 8 correct
two-star answers on the tuning frames and catches none there; capping
two-star answers over a 0.7 px residual at the low tier lowers 43 correct
ones and catches one answer 2.7 px wrong. It is the only answer more than
3 px wrong among the 2338 two-star answers measured, tuning and held-out.

### The frozen ring, star, and ensemble PR stack (waits for a cross-mission benchmark)

The operator froze this stack on 2026-11-06. Its rules were tuned on F ring
and spokes bundle frames, about 5% of Cassini, yet apply to every mission;
its PRs' benchmarks cannot be compared with each other; and there is no
clean held-out test. No further work goes into these PRs until a
cross-mission benchmark exists; #1033 builds it. On revisit, the principled
pieces (star photometry, smear, ring-edge axes) are re-landed and measured
on that benchmark, each ensemble rule earns its place on it, and #822's
catalog-edge work is finished. #754, #756, and #758 merged before the
freeze and stay in `main`. Every issue the stack addresses stays open until
code that fixes it reaches `main`.

| PR | Based on | What it does | Closes |
|---|---|---|---|
| #766 | `main` | Along-edge ring covariance from the arc's geometry, the Cassini photometric star limit, ensemble compromise rules (refs #755, #130, #765, #566, #767, #844, #836) | #762, #764 |
| #779 | #766 | Checks the ring-edge seed against nearby edges (refs #373) | none |
| #773 | #766 | Centroids smeared stars at their streak centers | #765 |
| #774 | #773 | Predicts Cassini star smear from the as-flown C-kernels | #768 |
| #782 | #774 | Matches faint stars against ring texture within reach | #769 |
| #784 | #782 | Holds set joiners to the ensemble's sharper members | #767 |
| #789 | `main` | Fits Saturn's partial limb arcs to the visible haze edge (refs #321, #760); waits behind the rest, and the operator merges it only after their own review | none |

The open issues of the family, by what they concern. Each waits for the
benchmark; where a PR above addresses one, it is named.

Ring edges and the ring annulus:

- **#822** (Priority 2) — NAC spoke frames show sharp catalog ring edges and
  navigate on none of them; the operator's ruling is in the ring routing
  section above. Its local branch `rf_ring_edges_822` (last commit
  2026-10-28) is parked with the frozen stack.
- **#761** — the A ring outer edge sits up to 34 km (6 px) off the ring
  catalog in rev 087, enough for the edge fit to lock the wrong edge; with
  #779 three 2005 F ring frames get about 1 px worse until it is corrected.
- **#778** — RingEdgeNav aliases Cassini Division edges onto B ring texture
  on every answered frame of a 2007 spokes movie; #779 does not move them.
- **#831** — bound the ring-edge basin tolerance and make the basin-check
  test pin which offset it uses (from #779's review).
- **#770** — the 2009 NAC spoke movies sit a steady 2.5-3.6 px from the
  spokes bundle on ring annulus answers, and the image stars cannot say which
  side is right; decide it independently of both navigations.
- **#760** — the WAC spoke movies of revs 199-201 navigate barely better than
  SPICE against the F ring bundle; partly fixed on the stack's code, and
  ISS_201RI_SPOKEMOV009, a limb case, remains (#789 refers to it).
- **#1655** (Priority 2) — above 25 km/px of radial scale the Saturn ring
  model emits one annulus and no edge, so RingEdgeNav never runs. The
  limit rests on a 131-frame head-to-head whose wrong-when-accepted rates
  rise as the scale gets finer, which points at the edge fit's wrong-edge
  locks (#346, #373) rather than at the scale. Re-measure it after #822.
- **#1643** — on the simulated 20 km/px ring scene RingEdgeNav recovers a
  planted offset up to 24.2 px and fails beyond it, inside a search margin
  of about 50 px; the cause is not isolated. Check it after #373.
- **#1644** — the ring feature extent and the radius filter bound an edge
  by its mean radius and eccentricity, leaving out the radial modes, and
  test a point rather than the radial interval the edge sweeps.
- **#1605** — a ring catalog edge carries one uncertainty, the base
  orbit's `rms`; add optional uncertainties for `ae` and `long_peri` and
  let the ring model turn them into a radial sigma that varies with
  longitude.
- **#1617** — extend #1605 to every orbit element of every edge, with the
  published values and the source of each.

Stars:

- **#762** (#766) — a conflicted pass 1 keeps StarRefineNav from testing a
  star answer.
- **#764** (#766, #782) — cosmic-ray hits crowd stars out of
  StarFieldFromCatalogNav's detections.
- **#765** (#773) — star centroids land at random points along a smeared
  streak.
- **#768** (#774) — the predicted star smear is often wrong in length and
  direction, because the reconstructed C-kernels repeat attitudes.
- **#769** (#782) — the star techniques refuse WAC spoke frames whose faint
  stars are measurable.
- **#771** — pass-2 arbitration counts refined stars whatever their
  residual, so stars a wrong prior reaches (more of them through a streak
  box) can refuse a right answer.
- **#772** — split `_star_helpers.py` once the star PRs meet; combined they
  take it over the 1000-line cap.
- **#780** — StarUniqueMatchNav's near-rival rule refuses a faint
  ring-background star; left as it is by #782.
- **#781** — record the star field's set-aside source count in its
  diagnostics (a follow-up of #782).
- **#785** — WAC star answers near the extended-FOV margin are zeroed by the
  `at_edge` rule though the star windows reach farther, refusing whole
  observations the stars answer (one window per camera is #830).
- **#787** (#1244) — the star model emits no features when its noise estimate
  is 0; five of eleven such frames were navigable on stars.
- **#1269** (this PR's work: `rf_nav_1275_anchors_noise`) — the noise
  estimate left out an exactly constant background along with fill, so on a
  frame constant apart from a few cosmic rays it scaled with their
  brightness. Below a tenth of informative responses it is now the count
  floor (0.494 for whole-number data, 0 otherwise).
- **#852** — StarRefineNav gives a clipped star the largest weight although
  its centroid is the least reliable; #754 handles a flat clipped core in
  raw frames, not a calibrated one.
- **#862** — the coincidental two-star pair answered 35.7 px wrong at the
  medium tier (the residual above), with a simulator case of the same kind;
  re-navigate it once the stack merges.
- **#864** — a collapsed star set is represented by a looser fit than one of
  its members; a candidate fix survives as the archived ref
  `refs/archive/branch/rf_754_rep_f`.
- **#865** — three F ring frames stay refused on ring-versus-star conflicts;
  re-measure them once the stack merges.
- **#868** — measure the predicted star smear for Voyager, Galileo, and
  LORRI with #768's method (a follow-up of #774).
- **#880** — choose which stars judge a lone star's absent-star test: with
  #766's photometric limit the model predicts 20 to 99 stars per frame, and
  one faint absent star refutes right answers.

The ensemble:

- **#767** (#784) — the ensemble fuses single results that agree only
  through the pixel floor.
- **#783** — two single results inside the 5 px floor still fuse however far
  apart they are statistically, and two bridging cases remain (a follow-up
  of #784).
- **#786** — a geometry-seeded StarRefineNav on one or two stars counts as a
  second witness and raises the tier.
- **#869** — each ensemble leave-out rule should log its own reason (a
  follow-up of #784).

The visible limb (#789):

- **#858** (Effort 1) — make the visible-limb altitude a property of the
  body and the wavelength, shared by every mission (operator, 2026-11-03).
- **#878** (Effort 1) — calibrate the altitude from a full Cassini
  navigation, with a separate tool run afterward that measures the limb only
  on frames a star, ring, or moon technique answered on its own; #789's
  calibration is interim.
- **#857** — Saturn's Cassini ISS table ignores filter, latitude, season,
  and NAC scales below 123 km/px.
- **#855** — the summary overlay draws the silhouette while the limb fit
  uses the placed visible limb, so a right answer looks misplaced.
- **#859** — limb and terminator fits still use vertices beside
  missing-data edges, and the terminator fit still uses vertices in the
  frame margin.
- **#860** — Saturn limb answers on the rev 36-37 SPKMRHPDF observations sit
  4-9 px from every reference, with or without the visible-limb placement.
- **#861** — Tethys' image limb sits 2-3 km inside its PCK ellipsoid; decide
  whether it is a size or a shape error and where a correction belongs.
- **#1604** — the limb km-per-pixel scale averages off-silhouette samples
  in as zero, so a limb pixel reads the scale times its coverage (about
  0.63 on the simulator's camera-roll scenes). That inflates the limb
  uncertainty that decides whether a limb arc is emitted, the per-vertex
  sigmas, and the shape-error factor's residual fraction.

### #128 / #150 — Limb navigation redesign and the ~0.1 px systematic

The strategic pair behind several symptoms (the terminator
mis-convergence class, #187 chaotic rotators). #150 is the measured
~0.09-0.13 px limb bias: the model predicts the geometric silhouette while
the image's gradient ridge sits ~0.1 px inside it (PSF), so
`gradient_ridge_refine` is disabled for the limb technique
(`config_510_techniques.yaml`) while ring edges run with it on. The measured
diagnosis attributes the dominant term to the photometric roll-off, not DT
quantization, and ranks the fixes: (1) fit a photometric limb (predict the
limb-darkened-disc-convolved-with-PSF brightness profile and match it, #150);
(2) a matched-filter sub-pixel edge estimator to remove the interpolation
ripple (#282); (3) a pixel-center convention audit (#283, done: closed by
#840 after the repository-wide audit below). **Constraint:** do
not enable a fitter change until
the real-image measurement exists (Track A #225 provides it) — the current
partial cancellation is accidental and a well-meaning "fix" can make real
accuracy worse. On real frames the fitter contributes only ~0.1 px while
spacecraft-position / ephemeris error dominates (0.4-1.7 px), so the
higher-leverage pointing-kernel side (#50) was built first and is
delivered. #128 is the fuller redesign (all body types and illuminations)
and starts with a design document, not code. A real-frame measurement made
for #789 sharpens the case: on the library's moon frames BodyLimbNav's
answer sits a mean 0.7 px inward of the star answer, several times the
~0.1 px of the simulation and in the same direction, and #789 addresses
only Saturn's haze.

**#128 now carries landing the held #447 fix.** The redesign starts from
`rf_shift_equivariance_v2` rather than from `main`, and landing that branch
takes three things from it: the model-side correction for the image edge
offset (#150), so the limb answer's absolute position improves rather than
worsens; the simulated body model adopting the same sub-pixel vertex rule,
since `NavModelBodySimulated` still places limb and terminator vertices at
ridge-pixel centers and the limb-bias study, the calibration campaign, and the
limb and terminator sim scenes would otherwise stop describing the production
model (the probe's bracketing helpers are geometry-agnostic, and the simulated
model supplies the inside/outside classifier from its own predicted geometry,
never the planted truth); and the tier and primary-technique pins the fix
moves (`N1572105349_1`, `N1488823805_1`, `N1855878123_1`, `N1487595731_1`),
which are #483's.

**#646 gates the measurement.** The harness that exists to calibrate the limb
bias puts its simulated limb ridge in a different place from the catalog model
the real frames use, about half a pixel away, so it measures the harness rather
than the fitter. Fix it before reading any number it produces. Making the
simulated ridge match the catalog model's would tune the measurement, so the
work is filed as #843 (navigate simulated frames with `NavModelBody` itself,
independent of the renderer) and #842 (check the simulated limb's gradient
peak against star-navigated real frames and fix the simulator's photometry
where they differ).

### Smaller Track B items

- **#25** — high-resolution bodies: the model renders sharper than the
  PSF-blurred image; investigate blur-matching the model
  (`nav_model_body.py`) at high resolution. Investigation first: measure
  whether it actually moves offsets on library close-flyby frames.
- **#130** (done for Galileo SSI, Voyager ISS and New Horizons LORRI,
  2026-11-25; Cassini ISS in this PR, with #1257) — per-instrument star
  limiting magnitudes measured from real star fields. Each of the four
  instruments now computes a photometric limit from the generic
  `star_photometry` sub-block of each camera's typed camera block (#1029;
  `voyager_iss` split into one block per camera), measured with
  `util/star_photometry` on star fields whose pointing the stars alone fix.
- **#342** (done, 2026-11-25, with #130) — `star_psf_sigma` was a 3.0
  placeholder on Galileo, Voyager and LORRI. The measured sigmas live in
  each camera block's `star_photometry.psf_sigma`, per readout mode on
  Galileo and per binning mode on LORRI; Voyager 1's stays a marked placeholder (three measurable frames).
- **#1321** (this PR) — the archive's despike step cuts the cores of faint
  Voyager stars, which the navigator finds on GEOMED. Measured on 83
  Voyager 2 frames with the raw cores put back into GEOMED: the pointing
  error does not change overall (median 0.68 px over 49 frames, 6 better
  and 6 worse by more than 0.1 px), so the navigator is unchanged. A cut
  star reads up to 44% faint and fits 0.1-0.5 px wider, so
  `util/star_photometry` now flags such stars (`core_cleaned`) and leaves
  them out of the aperture correction, the zero point, and the PSF summary.
  #1263 and #1311 get this by rerunning the tools.
- **#1210** (this PR, with #1257) — UCAC4 stars at V 8-9 keep magnitudes
  0.5-0.9 mag too faint after the catalog reduction's correction, which
  stops at V 8.0; found by the #130 measurement on all three cameras. The
  correction now reaches UCAC4 aperture magnitude 10.0.
- **#1257** (this PR) — UCAC4 stars used the aperture magnitude as Johnson
  V. They now take APASS V, else V from 2MASS J - K, else the aperture
  magnitude plus the mean offset, and the #130 star photometry is refitted
  against the new magnitudes. Each camera's `star_photometry` gains a
  measured `color_term` (camera magnitude V + c (B - V)), which the star
  limit, the predicted DN, and the effective SNR read. Cassini ISS is
  measured here too (650 tour star fields), replacing its exposure-only
  limit, and `min_detectable_dn` may give a table by gain state, which
  Cassini and Galileo now use.
- **#1295** — APASS V and B-V carry most of LORRI's remaining star
  zero-point scatter; found by #1257.
- **#1296** — the star-limit fit leaves out UCAC4 stars brighter than V 9.5,
  which the reduction now corrects; found by #1257.
- **#1297** (this PR's work: `rf_nav_1310_star_list`) — star overlap
  marking compares magnitudes with a signed difference; found by the
  CodeRabbit CLI on #1257.
- **#1310** (this PR's work: `rf_nav_1310_star_list`) — saturation
  candidates past the star limit stay in the star list after the bright-end
  correction; found in #1304's review.
- **#1408** (this PR's work: `rf_nav_1408_obs_config`) — **Done in this PR.** The
  navigator's models read the observation's own configuration; found by the
  simulator session.
- **#1298** — LORRI 1X1 frames lose star answers with the joint color term;
  found by #1257's comparison.
- **#1299** — the Cassini star limit ignores the extra noise of long
  exposures; found by #1257's Cassini measurement.
- **#1300** — the star-limit fit reads narrow filters' offsets too bright;
  found by #1257's Cassini measurement.
- **#1302** (this PR) — **Done in this PR.** Cassini moon frames
  (N1669606966_1, N1597846115_2) disagreed with their library truths once
  #1257's Cassini limit predicted stars in them. The first reading was a
  false lone-star match; the stars refuted it. Both frames' stars sit on
  image sources at the star answer and on empty sky at the recorded truth.
  The operator approved moving both truths to the stars' offset, so neither
  frame is an expected failure, and N1597846115_2 left #867's list.
- **#1303** — the Cassini methane-filter star field N1461997416_1 loses its
  stars under the narrow-filter limit (library expected failure); found by
  #1257's Cassini limit.
- **#1312** (this PR) — **Done in this PR.** A lone-star match on Calypso's
  limb became the primary technique on N1644757096_1 (library expected
  failure); found by #1257's Cassini limit. A lone source must now stand on
  an even background (clear sky, or a background spread at most
  `one_star_max_background_spread` of its peak); the frame passes, and no
  other answer on 803 frames with independent star fixes moves.
- **#1270** (this PR) — the star-photometry tools' noise floor took its
  quantization step from the gap to an outlier the clipping had rejected.
- **#1271** (this PR) — the star-photometry pointing vote refined only its
  best-ranked tier and paired stars with peaks outside the search window.
- **#1272** (this PR) — the star-limit fit wrote undefined values as bare
  `NaN` tokens and reported an unconverged completeness fit as a value.
- **#1337** (this PR) — **Done in this PR.** A star whose core reaches the
  saturation level is centered, in all three star techniques, by an attempt
  at a Gaussian fit to its unclipped pixels that takes each clipped pixel as
  a lower bound and leaves missing pixels out, in place of the moment, which
  clipping biased by a few hundredths of a pixel. A flagged core keeps the
  moment when the clipped pixels run as long as the box, the nominal width is
  below the fit's floor, too few unclipped pixels remain, or the fit fails or
  leaves the box. Real Cassini frames clip at the 4095 DN converter ceiling
  at 12 and 29 e/DN, so the camera blocks' 4095 DN stands. With the
  simulator's full wells set from real frames (merged), the simulated narrow
  angle sweeps clip at 4095 DN and show the fit: the bright field recovers
  to a median 0.0012 px (0.075 px with the moment) and the dim field to
  0.0009 px (0.009 px). Nine simulator baselines and the planted-rotation
  scene's known-error bands move with it. The 95 e/DN flag levels are set in
  #1350.
- **#1350** (this PR) — **Done in this PR.** The Cassini saturation flag reads
  the frame's own level. A camera block's `noise.saturation_by_state` table,
  keyed by readout mode and gain state, lowers the 4095 DN ceiling where the
  full well comes first: 1500 DN for narrow angle and 1150 DN for wide angle
  full frames at 95 e/DN, set from 125 and 153 sampled real frames with the
  evidence beside the values. A camera's `unreliable_edge_columns` table takes
  the first and last column of a summed frame out of the sensor mask, since
  they read 1.4 to 1.8 times their neighbor.
- **#1232** (this PR) — a capped single-star answer lowered a shared star
  witness's confidence. A unique match now leaves the witness's confidence
  mean when a fit to more stars that it did not seed agrees within
  `unique_match_settled_sigma` (1.5); no offset moves, 130 of 803 answers
  rise to high (none more than 0.88 px from its fix), four library sidecars
  are re-pinned to high, and 14 simulator baselines and two scene tiers are
  regenerated in this PR, reviewed by the simulator session.
- **#1327** (this PR) — the Cassini star photometry depended on its own
  color term: the measurement kept each frame's catalog list by camera
  magnitude, and one NAC frame whose list reached the star budget carried
  the fitted color term. The lists are now kept by V, a frame at the budget
  is left out of the fit, the fit reports frame-resampled uncertainties,
  and the Cassini values are refitted.
- **#1334** (partly this PR: each measurement record holds its frame's
  galactic latitude, and the Cassini zero point leaves out frames within
  5 degrees of the galactic plane) — the star photometry fit takes crowded,
  dust-reddened galactic-plane frames at face value. Open: a crowding flag
  measured from the image, and the developer-guide note on reddened stars.
  New Horizons LORRI (198 of its 342 frames with a pointing fix lie within
  5 degrees of the plane) and Voyager would move under the same rule.
- **#1211** — the Galileo 1990 cruise star frames read 0.4-1.7 mag fainter
  than the 1992 frames at the same settings; the star limit uses the 1992
  scale until this is explained.
- **#239** — implement the sub-5 px body policy the operator settled on
  (expected-failure curation); the open work is the targeted diameter-
  filtered cohort scan for a qualifying single-body frame.
- **#591** (done: the pre-check reads the ring radius along the extended
  frame's boundary and projects the planet center, 2026-11-23) —
  `NavModelRings._render`'s cheap 16x16 visibility pre-check can
  skip the whole ring model on a frame whose rings fall between its samples,
  so a navigable ring frame silently offers no ring feature.
- **#577** — `compute_smear_vector_px` calls `obs.boresight_ra()` and
  `obs.boresight_dec()`, which exist on no observation class, so the star
  smear path raises wherever it is reached. Restore the accessor.
- **#579** — the logged star-smear summary projects one sky direction, the
  frame center, so it reads zero on a rolling frame where the smear is
  largest at the corners. A log line, not a navigation input.
- **#1207** (done: the context carries the missing-data mask, and the star
  refinement and the blob leave lost pixels out and drop a star or blob
  whose lost pixels would move a model of it by more than a fifth of the
  technique's model-error sigma, 2026-11-26) — `StarRefineNav` and
  `BodyBlobNav` centroided lost lines as zero-valued data. #1164, the disc
  correlation's form of the same fault, is still open and can read the same
  mask.
- **#1245** (this PR's work: `rf_nav_1245_unread_star_lines`) — the star
  unique match counted predicted stars that an offset puts in lines a
  truncated readout never read as absent, and let them vote against a pair.
  Such a star is now counted neither way unless found. #1249 (navigate
  truncated readouts whose read lines hold features) follows it.
- **#1275** (this PR's work: `rf_nav_1275_anchors_noise`) —
  `StarFieldFromCatalogNav`'s wide-offset fallback takes its anchors from
  the brightest catalog stars, which on a truncated readout can all fall in
  the unread lines (N1849746145); found by #1245. A star no offset puts on a
  read pixel now leaves the catalog, and the anchors prefer stars predicted
  on read pixels.
- **#1249** (this PR's work: `rf_nav_1249_truncated_readouts`) — the image
  classifier refused every frame with more than 30% of its pixels missing,
  so a truncated readout was refused however much the lines it read out
  held. The lines on which every pixel is missing now never refuse a frame
  by themselves (operator 2026-11-28: the techniques judge whether the lines
  read out hold a star pattern, a body, or a ring); only the other missing
  pixels count against `max_missing_frac_clean`.
- **#1279** — the classifier's background gradient score, the ring annulus
  correlation, the body model's detection SNR, the Titan haze fit, and the
  star field's source detection still read the filled unread lines as data;
  found by #1249.
- **#1280** (done: closed, because #1249 removed the read-out limit it was
  to measure, operator 2026-11-28) — Galileo SSI, Voyager ISS, and New
  Horizons LORRI set `min_read_line_frac` to 0.70 until a sample of their
  truncated frames measures it; found by #1249.
- **#1281** — on N1719311354, a truncated F ring frame, `RingEdgeNav`
  answers 1.5 px from a 19-star consensus at medium tier and outweighs the
  one star read out; found by #1249.
- **#1251** (this PR's work: `rf_nav_1251_missing_pixels`) — the noise
  estimate, the cosmic-ray mask, and the gradient and edge distance-transform
  images read the filled missing pixels as data, so a boundary between read
  and lost lines was an edge the DT techniques could fit. All three now leave
  the missing pixels out, and no edge lies on a missing pixel.
- **#1253** (this PR's work: `rf_nav_1251_missing_pixels`) — the star
  refinement's detection read each missing pixel near a star as the 25th
  percentile of the whole region, which beside a bright ring or limb is
  brighter than the star's own sky. Each missing pixel now reads as the 25th
  percentile of the present pixels in its own centroid box.
- **#1325** (this PR's work: `rf_nav_1251_missing_pixels`) — the image-quality
  check counted a marker at or above the saturation threshold as saturation,
  and with a blank limit of 0 let a frame with no pixel read pass as clean.
  The saturated share now counts read pixels only, and a frame with no pixel
  read is blank.
- **#1146** (this PR's work: `rf_nav_1146_star_field_raw_hits`) — on raw
  star fields `StarFieldFromCatalogNav` matched only its 30 brightest
  detections, and cosmic-ray hits and hot pixels, as wide as a star, filled
  them. With more detections than `max_sources`, those agreeing with the
  catalog at one offset beyond chance now enter first. Overlaps #764, whose
  fix in the frozen #766 sets aside peaks sharper than a star; #764 stays
  with that stack.
- **#836 / #994** — the star model sometimes emits one catalog star twice
  under one feature ID (#836, 23 of 1986 F ring and spokes frames). #994 is
  a likely cause: the catalog reduction queries magnitude bins whose ends
  are both inclusive, so a star exactly on a bin edge comes back twice, and
  the duplicate check compares only stars from different catalogs.
- **The correlation techniques** — the disc and ring annulus correlations
  share `support/correlate.py`, and five items on them are open.
  - **#791** (Priority 2; done by PR #1053, the rest moved to #1061, #1062,
    and #1050) — `BodyDiscCorrelateNav`'s sub-pixel refinement
    cannot leave a +-0.5 px window around the integer peak and reports the
    window edge unflagged, and the raw cross-power peak it climbs is itself
    biased by about a pixel on a scene with stray light and limb relief.
    #929 fixed the clamp for the ring annulus only (#1003, a quadratic fit
    of the NCC surface on the final pass); the disc stays as it is by
    decision, since on 29 real disc frames no candidate refinement beat the
    current one, and #929's disc criteria moved here. Done (PR #1053):
    the disc's final pass now refines on a high-pass cross-power
    surface, in a window centered on the NCC quadratic vertex. On 69 real
    NAC frames the median per-axis error fell from 0.29 / 0.30 to 0.23 /
    0.23 px; the median radial error stayed flat (0.467 to 0.470 px), the
    mean fell (0.747 to 0.634 px), and the maximum rose (5.21 to 6.20 px).
    On all 76 measured frames the answers that stop at the refinement
    window's edge with the surface still rising fell from 61% to 7%; on
    the 10 of them with bright unmodeled structure beside the limb the
    median radial error rose from 1.64 to 2.03 px. The at-edge flag now
    tests the integer peak as well, since the window can carry the answer
    1.5 px from it. Moved out (operator, 2026-11-18): flagging an answer
    that still stops at its window edge is #1061. Main's strict #790
    expectation reads mesh seed 10, a disc-carried success 12.8 px off on
    24 of 25 noise draws. With this change the shape-lock veto declines
    mesh seed 10 on all 25 draws, so that expectation no longer fails;
    mesh seed 9 instead ends a 0.92-confidence success 8.1 to 8.2 px off
    on 7 of 25 draws, one of them among the 5 the check reads. By
    operator decision (2026-11-23) the 10 px check is now a plain test,
    and a new strict #790 expectation holds that no success reaches 0.9
    confidence more than 5 px off, which mesh seed 9 breaks; a sturdier
    reproduction is #1062. The
    refinement's pull toward bright structure
    the template leaves out is #1050, which also carries the wide-angle
    regression on saturated frames, the haze-crescent scenes
    (`titan_crescent_horns` and its noiseless twin, 3.0 px off), and the
    remaining bias on the
    stray-light-and-relief scene #791 was opened on. On real irregular moons
    the disc is spurious on 46 of 47 frames with star truth, so that sim
    regime is barely testable; smeared and short-exposure frames improved
    (PR #1053 lists the numbers). An Iapetus disc lock found there is
    #1055.
  - **#1002** — when the annulus quadratic fit cannot be used, or its
    maximum lies more than a pixel away, the answer stays on the whole pixel
    with nothing marking it: no wider uncertainty, no spurious flag.
  - **#997** — a constant brightness offset can make the masked correlation
    reject every shift, because the variance floor takes its maximum over
    shifts the overlap floor already rejected.
  - **#585** — the PSR's background region is 20 times the search window;
    it also carries #941, the missing minimum background size that lets a
    small body's PSR rest on a few cells.
  - **#951** — RingAnnulusNav's answer on N1489603610_2_CALIB moves 32 px,
    and its raw-versus-gradient choice flips, under a 1e-8 s time change;
    find the comparison sitting on a tie. Its `ncc_peak` field holds the
    PSR, which the name does not say.
  - **#1044** (this PR's work: `rf_nav_1044_disc_auto_mode`) — in auto mode
    a pass that found no peak (quality -inf, offset (0, 0), not at the edge)
    beat a pass whose peak sat at the search window's edge, so the
    correlation reported no peak although one mode had found one. Finding a
    peak is now the first tier of the choice.
  - **#1050** (this PR's work: `rf_nav_1044_disc_auto_mode`) — bright
    structure the disc template leaves out (a far body's crescent, rings,
    saturation spill) pulls the disc refinement. Masking it out of the
    refinement made the answers worse on real and simulated frames, so the
    final pass now measures the pull instead: it refines the winner again with
    the light beyond 2 px of the template replaced by the sky level, and adds
    the move in quadrature to the disc's sigma (`outside_light_shift_px`).
    The answer itself is unchanged. The haze-crescent locks
    (`titan_crescent_horns`, 10.2 px) are whole-pixel locks the probe cannot
    reach.
- **#824** — a `calibrated_if` camera block that omits `noise.marker_value`
  defaults to NaN, but every real calibrated product the navigator reads
  (Cassini CALIB, Voyager GEOMED) marks missing pixels with 0; comments
  across the orchestrator state the NaN convention as fact.
- **#815** — `NavImageClassifier.classify` called without `missing_frac`
  reads the peak before the marker pixels are filled, so for a non-zero
  marker it disagrees with the orchestrator's verdict; have `classify` fill
  the marker itself.
- **#338** — decision: the highly-irregular exclusion discards a
  ground-truth terminator fit on N1853392805; implement whichever option the
  operator picks (accept the 2-px-class ground truth, keep TERMINATOR_ARC for
  SPICE-known synchronous rotators, or shape models per #23).
- **#635** (done, #643) — the star pixel datum: a star record carries oops uv
  (a pixel's corner) and every star technique measures array indices (a
  pixel's center), so every star-derived offset was short by half a pixel in
  both axes. Fixed by declaring the convention on `MutableStar` and converting
  at each point of use (`STAR_UV_DATUM_PX`). The library's star-derived ground
  truths carried the same bias and 17 of them were corrected by the datum,
  each one a pin the sidecar records as a star technique's own offset or as a
  run in which only star techniques emitted. Four were left: three fused pins
  whose correction is the datum times a star weight that can only be
  reconstructed, and N1633925572, whose sidecar then carried an operator
  ruling not to re-ratchet. That ruling ended on 2026-10-27, when the tier was
  re-pinned to `low`, but the truth (the one-star match's own offset) still
  carries the uncorrected datum, and correcting it is an open operator
  decision. W1444747627 was pinned by hand against an overlay the notes
  describe as star and body together, so which half the drag followed is not
  recorded. N1530185128 flipped to a different lock (18.2 px -> 1.2 px,
  confidence 0.72 -> 0.40) because `StarUniqueMatchNav`'s search window took
  the brightest pixel inside a slab whose integer bounds moved with the
  prediction, and a single-pixel cosmic ray on the row the datum added won it
  -- a fragility the datum change tipped rather than caused. The window is now
  centered and odd-width, its detection is the strongest matched-filter peak
  that is not sharper than a star, and the isolation test allows for a star's
  smear; the frame commits its two-star fix 0.1 px from truth again.
- **#641** (done; closed by #840 as a duplicate of #409) — a simulator scene
  states every position that places something in it as a pixel corner, which
  is the same oops uv a star record carries, so the record builder copies a
  scene position through. The shipped scenes moved by half a pixel in the
  files, and every one of the 64 renders byte-identical to what it rendered
  before.
- **#642** (done, #647) — the simulator turns a planted roll about one point:
  the frame's center in pixel corner coordinates, where the body and ring
  paths already pivoted. `render_stars` was reading `size / 2` as a pixel
  centric coordinate, half a detector pixel away, so a rolled scene planted a
  star truth its own bodies and rings disagreed with. Moving a pivot by `d`
  shifts every rendered position by `(I - R) d`, a rigid `2 |d| sin(theta /
  2)` the same near the center as far from it, so the one shipped scene with a
  roll moved its whole star field by 0.0169 px and the other 63 render
  byte-identical. That scene's baseline flipped from `conflicted` to
  `success`: `StarUniqueMatchNav` had been confidently answering it 11 px
  wrong and now declines, which is the brightest-pixel window fragility (#639)
  tipping on a 0.01 px render change in either direction, not a navigation
  improvement this earned. One finding from the same audit is filed and left
  out of that change: a roll rotates positions and poses but not a star's
  smear vector, a companion's position angle, or the background sky field
  (#644).
- **#640** (done, #643) — the star edge cull expresses the four extended-FOV
  bounds in uv before it tests six uv positions against them, so the gate no
  longer sits half a pixel inside the edge it names. Across the 75 library
  frames one star changes state, on `lor_0030713597_0x633_sci`; it lands ten
  rows into the zero-filled extfov margin, so no frame's navigation moves.
- **The pixel-convention audit** — every use of a pixel coordinate in the
  repository was read against the two systems the code names with
  `PIXEL_CENTER_TO_CORNER_PX`: pixel corner, which the `oops` geometry calls
  answer in and which everything a person writes or reads is stated in, and
  pixel centric, which anything addressing an array works in -- including every
  position a feature payload carries. Neither system is universal to a layer;
  each field declares its own, and `feature/geometry.py` states positions
  pixel-centric while its half-open bounding boxes are pixel-corner. Nav core, every GUI
  program, every command-line program, and the documentation were all in
  scope.

  The measured fixes: the Titan haze fit converts the inventory position it
  starts from, worth ~0.71 px on every real Titan frame, and its sub-solar
  direction no longer mixes the two systems, so its degeneracy gate can fire
  (#648, #649). The simulator reduces a truth mask by coverage rather than by
  its center subsample, taking the mask centroid error from 0.142 px to zero
  (#650). A zoomed ring mosaic puts a cell's sub-samples around that cell's own
  coordinate, so its radius and longitude metadata are no longer up to half a
  cell high (#651). The mosaic viewer's readouts and tick labels, the scene
  editor's markers and hit tests, and every position reported to an operator
  are stated where the operator supplies them (#652, #653, #654).

  Two structural changes stand behind those. Feature geometry payloads declare
  their coordinate system on the field, and `predicted_center_vu` means pixel
  centric on every payload that carries one rather than differing between them
  (#655). The sixteen conversions that were
  spelled as a bare `0.5` are named (#660).

  The rest is instrumentation and record. The documentation agrees with the
  code, and the observations guide says where each system is used and where
  the conversion happens (#657). The tests that looked like convention tests
  but passed under every candidate convention now fail on a wrong one (#659).
  The YAML records carry no issue numbers or history (#661). #656 records why
  none of the three instruments positioned to catch a half-pixel offset did:
  a navigated offset is a difference, so an error shared by prediction and
  measurement cancels everywhere except the absolute answer, and the library
  gate's tolerance carries the defect as its pad.

  Two findings of the same class are open. `draw_line` converts a fractional
  coordinate with `int()`, which truncates toward zero rather than rounding to
  the pixel that contains it, so an overlay line is drawn in the wrong pixel
  for negative coordinates and biased low elsewhere (#709). And
  `create_body_backplane` treats two simulator truth fields as interchangeable
  sources for one question when they are the silhouette and the visible extent,
  which are different quantities (#701).
- **Titan haze fit** — the haze solar-symmetry method ships and is validated;
  four measured refinements remain: the arc ray reach sized by the search
  window rather than by where the limb can be (#403), the flat arc-residual
  cap that behaves as a size-dependent gate (#404), the uncharacterized
  extreme-phase edge (#401), and opaque-ring masking that refuses frames
  visible through the C ring or the gaps (#402). Tests now pin the
  ensemble's merge, agreement test, and tier on the oblique covariance the
  fit reports (#400, in review); the merge keeps the ellipse's orientation
  and the Mahalanobis test respects it, and by the operator's decision of
  2026-11-26 the tier reads the fused ellipse's major semi-axis rather than
  the larger image-axis sigma, so it no longer depends on the ellipse's tilt
  (no library tier moves). Two
  extensions are filed: a haze-radius table accumulated from production
  fitted radii, which would pin the radius and remove the dominant
  along-track error (#397), and a correlation refinement stage on the
  methane surface-window (CB3) frames against a cartographic model (#398).
- **#747** — `lm_unconverged_with_polarity_rejection` hard-rejects a
  `BodyLimbNav` or `BodyTerminatorNav` fit when `LMRefineResult.converged` is
  False and the polarity rejection fraction is at least 0.10, and below 0.35
  rejection the convergence flag is the only discriminant. The flag is set
  only by an accepted LM step below 1e-3 px, so at a non-smooth minimum of the
  bilinear-sampled DT cost every trial is rejected, the 30-iteration cap is
  reached, and a stationary fit reads unconverged: on `main` 17 of 48 library
  DT fits report converged though 44 are stationary, and the flag flips in
  both directions with sub-pixel model details. Counting a rejected trial step
  below tolerance as convergence would disarm the gate on four fits it rejects
  today, so the discriminant has to be re-derived against labeled healthy and
  mis-locked fits; the healthy frames the gate cites (`N1702389073`,
  `N1702389662`, `N1702390017`) have to join the library first. #789 adds a
  second consumer of the same missing information (its mis-lock refit
  check); an LM that reports why it stopped would decide both.
- **#748** — decision: a body's witness blob serves the body-witness veto as
  well as standing as an answer, and the veto's 2-sigma tolerance survives
  more clipping than the answer's 0.05 R centroid-bias allowance. On a
  constructed case (R = 200 px, a limb locked 30 px wrong, 72 directions) a
  witness kept up to an overflow fraction of about 0.105 still catches the
  wrong limb, and above that its own bias raises false conflicts. Decide
  whether the witness role takes its own overflow limit, derived from the
  veto's tolerance, separate from `bodies.blob_max_overflow_fraction`. No
  library frame falls in the band with a running blob.
- **#749** — the ensemble's multi-body exclusion asks `_distinct_body_count`,
  which counts bodies that have results rather than bodies in the frame. A
  body that yields no result reads as absent, a two-body frame reads as
  single-body, and the shape-lock veto can fire on the companion although the
  other body still corrupts its centroid. Count the bodies the models placed
  in the field of view instead. No library frame is known to reach it.

## Track C — Statistics and QA

- **#240** (done, #833, 2026-11-02) — coverage-matrix invariant test:
  every scene class >= 2 sidecars, every autonomous technique the expected
  primary somewhere. It is in
  `tests/integration/test_image_library_coverage.py`, in the integration
  tier, with the known gaps (`body_mostly_offscreen`, `faint_stars`,
  `RingAnnulusNav` #871, `TitanHazeNav` #405) reported as expected failures
  until filled.
- **#533** — a file that could not be retrieved is counted by a tree-backed
  report and by no index-backed one. The ingest deliberately records no
  refusal for a retrieval that failed, because a retrieval that failed once
  is worth trying again; that is right for the ingest and it makes the two
  storages disagree about one of the six refusal kinds. Close it by deciding
  which count is the right one, not by making the ingest lie.
- **#535** — the statistics report retains more than it prints under
  `--top-n`. Small; the fix is to bound what the accumulator keeps.
- **#340** — `library_crosscheck` records only a yes/no primary-technique
  flag, not the winning technique, so a cross-check delta cannot say which
  technique took over. Cheap, and it makes the standing practice below
  actually diagnostic.
- **Standing practice** — after any calibration- or technique-affecting
  merge: `util/calibration/library_crosscheck.py` over the full library,
  every per-image delta accounted for; `sd_stats_report` over campaign
  outputs as the accuracy checkpoint. Note that the practice is currently
  degraded: with 6 of 75 library frames red on `main` (measured 2026-11-16
  beside PRs #999 and #1003; #288, #744, #350, #483, and #338), a
  cross-check can only be read as "no *new* deltas against `main`".

## Track D — Capability completion

### PDS4 output bundles (required for all four instruments)

PDS4 *output* (bundle generation) and PDS4 *input* (reading
PDS4-archived data as a dataset source) are different things. Output
bundles are mandatory for every instrument. Input is
availability-contingent: no PDS4 archive of these datasets exists yet,
producing one is external development outside this project's control,
and input support (#34, `dataset_pds4.py`) is not required for project
completion — when an archive appears, implementing its `DataSetPDS4`
replaces the PDS3 source for that instrument.

Output current state: the Cassini ISS Saturn path is finished and validated
as a prototype. The per-dataset hook pattern (template dir, LID/LIDVID
builders, template variables) lives on `DataSetPDS3CassiniISS`; the
collection machinery writes the data, browse, context, document, SPICE
kernel and miscellaneous collections with conforming inventories; the data
labels state real exposure times, name their targets, describe the backplane
FITS beside them and cite their source products; the global bodies and rings
index tables state each image's ring and body ranges; and `sd_create_bundle
check` holds a written bundle to the PDS4 schemas, the Schematron rules and
its own tables. All of it is gated by tests over a synthetic cohort of
navigation and backplane products. The design of record is
`plans/archive/PDS4_DRAFT_BUNDLE_PLAN_2026-09-08.md`, which finished as a
prototype over that cohort.

Two things remain. **#708** is the draft run over a real COISS volume and a
pass of the NASA `validate` tool over its output; it needs registered DOIs
for the bundle and its user guide, and a fresh navigation of the chosen
volume. And the other three instruments still hit `NotImplementedError` walls
in their `pds4_*` DataSet hooks, which is the second half of #53: per-mission
template trees plus hook implementations, mechanical but voluminous.

Work items, in dependency order:

1. **#708** — the real-volume run. What blocks it is external (DOIs) and
   operational (a fresh navigation), not code.
2. **The real-run gaps the prototype does not hit** — the synthetic cohort
   writes no holdings tree, so `sd_create_bundle` cannot enumerate it and an
   operator pointed at it gets an empty bundle at exit 0 (#609); and the
   `cassini:ISS_Specific_Attributes` mission area is empty, because every
   `cassini:*` variable is mapped from a PDS3 index row and fourteen of the
   names it asks for are not columns of one; the writer takes them from the
   observation block instead (#717). These are the items to clear
   before #708 is worth attempting.
3. **The decisions still open on the bundle's content** — what a bundle says
   about an image that did not navigate (#600) and about a navigated image
   whose backplanes hold nothing worth describing, which today is dropped
   with no record (#720); which SPICE kernels the metakernel lists (#677); and
   whether to add a global navigation index beside the bodies and rings
   indexes (#710).
4. **#595 through #599** — the backplanes user guides. Every bundle's document
   collection declares a `Product_Document` naming a PDF that does not exist;
   #595 is the shared LaTeX template and #596, #597, #598, and #599 are the
   per-instrument guides (Cassini ISS, Voyager ISS, Galileo SSI, and New
   Horizons LORRI).
5. **#30** — backplane label design (couples to the #55 backplane-set
   decision).
6. **#79** — scrape the PDS4 context products to maintain the targets
   table, `backplanes.target_lids`, which Phase 8 of the PDS4 plan filled by
   hand from the PDS registry.
7. **#67** — cloud-aware bundle generation (with the Track D cloud
   audit). #716 is the near half of it: the check pass walks the tree with
   `pathlib` and reads schemas with lxml, so it refuses a remote
   `--bundle-results-root` that the labels and summary passes accept.
8. **#614** — `sd_create_bundle labels` and `summary` end in a traceback
   rather than a clean refusal for five of the seven registered dataset
   families. Cheap, and it is what an operator meets first when the answer is
   "this dataset has no PDS4 support yet".
9. **#705** — the spelling gate would read the NASA PDS4 schema copies the
   package and the test suite ship, which are NASA's files byte for byte and
   carry NASA's own misspellings. Exclude them by path; do not edit them.
10. **#687** — cite each image's calibrated product by its PDS4 LID once a
    calibrated Cassini ISS bundle is registered; today the
    `Source_Product_External` names the PDS3 product by volume ID and label
    path, because no such bundle exists.
11. Schema-validate generated `.lblx` against the PDS4 schemas in CI for
    all four instruments (acceptance for the whole family). Cassini's is
    done: the test gating `sd_create_bundle check` over its cohort. Each
    other instrument's bundle is held to the same check over a cohort of its
    own.

### Backplane family (decision: #28 scope)

Issues #55 (final backplane set) and #57 (FITS HDU content) are
decisions that gate #54 (cropping), #77 (optional args), and #63 (bodies far from
planets). The generator machinery exists
(`src/spindoctor/cli/backplanes/`); tests are Track E #241. End-product
value correctness is Track A #232.

Product-correctness defects found by the #241 test suite, each pinned
by a strict xfail in `tests/spindoctor/cli/backplanes/`:

- **#251** (**done**, PR #1602) — ring-won pixels carry no BODY_ID_MAP entry, so a
  rings-only image ships no ID map at all and viewer masking treats
  ring pixels as invalid. Needs an ID-source decision first (the dev
  guide's `bodn2c('SATURN_RINGS')` suggestion raises).
- **#252** (**done**, PR #1602) — an occluding ring never takes ownership of body planes or
  the ID map, against the dev guide's nearest-source rule; plausibly
  intentional (translucent rings), so this is a code-or-doc decision.
- **#253** — the FITS sidecar lacks dev-guide-promised content
  (per-plane mean and valid-pixel count, per-body NAIF IDs and
  bounding boxes, an observation metadata block); couples to the
  #55/#57 decisions.

Two further items in this family, neither found by that suite:

- **#496** — `sd_backplanes_cloud_tasks` lets a per-image failure escape the
  task handler, so the worker's failure mode is the handler's rather than
  the pipeline's. Same family as #418: decide what a task's status owes a
  retrying queue.
- **#611** — `sd_backplane_viewer` decides whether a plane is angular with an
  exact string match on the FITS `BUNIT`, so a plane whose unit is a compound
  radian unit is displayed and read out in radians while every other angular
  plane is in degrees.
- **#618** — `create_ring_backplanes` builds the ring target name as
  `f'{closest_planet}_RING_SYSTEM'` with a hardcoded exception routing Saturn
  to `SATURN_MAIN_RINGS`. Each planet's ring target belongs in configuration.
- **#520** — move the pointing selection and application code
  (`src/spindoctor/cli/reproj/offsets.py`: metadata pointing selection and
  the C-matrix/offset application ladder) out of the reprojection CLI
  package. It already has two consumers, the reprojection and backplane
  stages, which is the condition the code's own comment names for promoting
  it into the library package proper.

### Reprojection and mosaics

The machinery ships (`src/spindoctor/reproj/`, `sd_mosaic`,
`sd_mosaic_display`). The open items are product correctness and
photometry:

- **#634** (**done**, PR #1600) — every body reprojection and body mosaic
  records `sub_solar_lon` and `sub_observer_lon` in west longitude while the
  grid they sit on is east, and the same file says `lon_direction: east`. Nothing in the product
  distinguishes the two, so a consumer reading them together is wrong by
  `360 - lon`.
- **#638** — three read paths in `reproj/_serialization.py` call
  `get_local_path()` where they need `retrieve()`, so reading a reprojection
  or mosaic product from remote storage never fetches it.
- **#616** — mosaics show brightness steps at image boundaries: the
  photometric models correct per pixel for incidence and emission and none of
  them models phase, and nothing levels the seams afterward.
- **#617** — `MinnaertModel.k` is fixed at 0.5 and nothing can change it,
  which is the wrong limb-darkening exponent for the icy satellites. Pairs
  with #616; a configurable exponent is the cheaper half.
- **#718** — `--zoom` names two different operations: the ring path averages
  sub-samples of the output grid, the body path interpolates the source
  image. Decide whether one flag should mean one thing.
- **#733** — `sd_mosaic` is written for an optional navigation results root
  (`str | None` annotations and two `is not None` guards in
  `src/spindoctor/cli/sd_mosaic.py`), but `get_nav_results_root` raises when
  no root is set and never returns `None`, so those branches are unreachable.
  Decide whether a mosaic on uncorrected pointing should be possible: if so,
  catch the refusal and leave the path `None`; if not, remove the `None`
  handling. Either way, move the call inside the
  `reporting_configuration_errors()` block, so an unset root prints the
  one-line message rather than a `ValueError` traceback.
- **#738** — `--resolution-threshold` takes any float
  (`src/spindoctor/cli/reproj/args.py`), and `BodyMosaic.add` applies it
  unchecked, although its contract says the value should be at least 1.0.
  Below 1.0 a coarser pixel can replace a finer one. Refuse the value where it
  is parsed, naming the option and the bound.
- **#493** — `sd_mosaic` reports a lost results index as N failed images
  rather than as one run-level condition (see the cloud items below).

### CK kernels: what remains after the deliverable (follow-ups)

The "updated pointing" deliverable is built, both halves. The navigator
records a corrected camera C-matrix beside the pixel offset in the metadata
of each eligible image (a fitted-rotation result records only the
uncorrected attitude, and a simulated image records neither), and a
cspyce-only `sd_create_ck` writes one type-3 segment
per eligible navigated exposure into files that mirror the originals they
correct -- an exposure whose baseline no candidate reproduces, or that
yields to its simultaneous partner, is reported omitted rather than
written --
with a meta-kernel and a per-mission CSV report beside them. The designs of
record are `plans/archive/CK_KERNEL_PLAN_2026-08-04.md` (the writing half) and
`plans/archive/CMATRIX_READERS_PLAN_2026-08-09.md` (the reading half: the backplane and
reprojection readers apply the recorded C-matrix by frame replacement, with
the offset as the documented fallback); the consumer-facing and
developer-facing documentation is `docs/user_guide/user_guide_ck_kernels.rst`
and `docs/dev_guide/dev_guide_ck_kernels.rst`. Validation is a closed loop:
navigate, generate a kernel, furnish it, re-navigate, and confirm the
second offset is approximately zero and the C-matrix matches, which the
round trip does on Cassini NAC, Cassini WAC, Voyager and LORRI; the reader
comparison (`tests/integration/test_cmatrix_readers.py`) holds the two
consumption paths together through the switched consumers themselves.

The round trip also measured something that belongs to Track B rather than
here: a technique re-measuring a corrected frame does not return exactly
the negative of the shift it was given, which costs up to 0.49 px on frames
carried by the correlation and distance-transform body techniques (#447).
The fix for both body-side causes is held on `rf_shift_equivariance_v2` to
land with the limb redesign (#128).

Two of the plan's follow-ups turned out to be navigator defects rather than
kernel work. Rotation fitting is now off for Galileo SSI, so no instrument
fits rotation, the fitted-rotation omission costs nothing, and Galileo gets
the corrected kernels it previously got none of. The conflicted result that
drops its fitted rotation (#521) is thereby unreachable and is deferred until
an instrument fits rotation again.

The rest of the plan's follow-ups are filed and none blocks use of the
kernels: the remaining half of the oops API swap (#433) -- the conversion
between the oops and SPICE conventions now goes through oops, and what is
left is the offset-to-rotation construction, waiting on SETI/rms-oops#213 --
fitted-twist support (#434) with the static-twist FK/IK question behind it
(#435, #436), SPICE database registration (#437), the interior-epoch
fidelity bound through an adaptive record cadence (#440, #444) with its
per-instrument characterization (#455), the kernel-input handling items
(#446, #448, #468), and a memory bound: `sd_create_ck` holds a whole mission
in memory where a time-ordered stream would not (#513, which is also the
consumer that would use a `Selection` order parameter).

Operationally, the program is still hard to run: locating the kernels it
needs takes several `--kernel-dir` flags and still misses some. That is the
practical face of #448 (locate C-kernel inputs through `spyceman` instead of
a kernel directory tree) and should be weighed when #448 is scheduled.

One input-side decision is open: whether Cassini navigation reads the
predicted C-kernels, which represent slew rates better and lack the
reconstructed set's glitches and ripples (#459, operator guidance). The
implementation is one config key and is on the pushed, unmerged branch
`rf_ck_cassini_predicted`; the issue records the measured consequences that
make it a decision rather than a change, and the pipeline reads the
reconstructed kernels until it is made.

### The results index: delivered, and what it left open

Delivered and merged to `main` on 2026-08-25 (#430, #487, #507). An optional,
rebuildable database index over the results tree, so that programs needing a
few fields per image stop reading one JSON document each -- one paid cloud
round trip per image per program otherwise, at order 400,000 images for a
Cassini-scale run. The JSON documents stay authoritative, **no program
requires the index**, and the file-reading paths remain the default: a run
that names no index reads the tree exactly as it always has.

What it changed beyond the index itself is the more important half. Every
program that reads a navigation record now reads it through one seam,
`spindoctor/nav_records/`, over both storages, with one row-to-record
rebuild, one opener, and one enumerated statement of where the two storages
answer differently. A program becomes index-backed by *declaring*
`--results-index-db`, never by inheriting an exported environment variable.
The design is archived at `plans/archive/RESULTS_INDEX_PLAN_2026-08-04.md`;
current behavior is `docs/user_guide/user_guide_results_index.rst` and
`docs/dev_guide/dev_guide_results_index.rst`.

Two of its acceptance criteria openly do not hold, which is stated rather
than papered over: no written product is compared between the two storages,
because the one integration frame that would do it no longer navigates
(#547, blocked behind the image-library regression #288), and suite coverage
is 79% against a stated floor of 90% with nothing enforcing it (#548, an
operator decision -- raise the number or ratify a lower floor).

The ingest is fast enough over a cloud root to be routine: a bucket of 52,101
documents ingests cold in 240 seconds and re-ingests, with nothing changed, in
13. Both halves of a pass are latency rather than bandwidth on such a root -- a
listing is one round trip and a document is another, and neither moves enough
bytes to matter -- so the walk lists directories in parallel, a bounded round at
a time, and retrieval passes a thread count with a batch large enough to keep
that pool full. How much of either runs at once is the `results_tree`
configuration section, resolved once per program and passed down; every
program that reads a tree honors it. What is left is the service's own round
trip: streaming the documents without storing them measures no faster than
retrieving them.

Its follow-ups, none blocking:

- **Capability extensions:** a document column so bundle generation stops
  reading one file per image (#464, likely a separate optional database
  since it roughly doubles the index size); a schema wide enough to serve
  the curation triage tool (#465, wanted only if triage's ten rglobs per
  frame remain a practical pain); a `--since` selector so a re-scan stops
  paying for the whole listing (#467); `sd_offset` writing each result into
  the index as it navigates (#486); and an index that can say whether a
  root's rows were pruned (#542); and a URL with no scheme taken to mean a
  local SQLite file, so that `--results-index-db nav_index.sqlite3` means what
  it looks like it means rather than being refused (#572); and
  `--results-index-db` declared by the three programs that take the results
  filters without it -- `sd_create_bundle`, `sd_consolidate_metadata`, and
  `sd_backplane_viewer` -- so their filters can read a results index rather
  than always walking the tree (#736). The fix is for each program to declare
  the option; the seam must not start reading `NAV_RESULTS_INDEX_DB` on their
  behalf.
- **Operational questions with a decision in them:** a documented workflow
  for getting the index to cloud workers (#466 -- publish the SQLite file to
  the results bucket, or run PostgreSQL); and the lockability probe that
  takes a SQLite write lock a consumer never needs (#462), which cloud-task
  ingest makes routine rather than occasional.
- **Correctness and hygiene:** a cloud-share ingest that can write another
  root's document into this root's rows (#515) with the test that cannot
  catch it (#516) -- the same threat model, to be answered together; queries
  bound to the search path rather than the resolved schema (#501); the
  document-to-column placement still written twice (#512); the ingest's own
  retrieve-and-parse loop beside the seam's (#514); the seam overstating what
  a missing row means (#536); documents recording where the image was cached
  rather than where it came from (#531); no format version on the metadata
  documents (#528); a mistyped `--nav-results-root` reading as a tree in
  which nothing was navigated (#538); a narrow selection still listing a
  whole volume (#540); signed zero not surviving SQLite (#534); roots taken
  as `str` rather than the `FCPath` union (#472); and the FileCache/FCPath
  construction audit (#541); a results tree reached through a symlink giving
  a document a different stub on each pass, because `_claim` keeps whichever
  path the walk met first (#578); and a stale index passing the version gate
  and failing on the first read, because `SCHEMA_VERSION` is a column-set
  version and does not move when the column contents change (#587).
- **Reported through other programs:** `sd_mosaic` reports a lost index as N
  failed images rather than one run-level condition (#493), and there is no
  integration-tier case for a document the ingest refused (#497).

One dependency rather than a follow-up: `FileCacheSourceS3.iterdir_metadata`
issues one `list_objects_v2` and reads that single response, so an S3 prefix
holding more than a thousand objects lists short and says nothing
(SETI/rms-filecache#65). The seam's completeness guarantee assumes a listing
is complete or raises, and there is deliberately no workaround here. GS
auto-paginates and is unaffected.

### Metadata document precision (#730, a decision)

`src/spindoctor/nav_orchestrator/curator.py` rounds as it assembles the
metadata document: `PIXEL_DECIMALS = 4` for offsets, sigmas, and covariance
entries, `CONFIDENCE_DECIMALS = 3` for confidences, reliability components, and
classifier scores, and `ET_DECIMALS = 6` for `provenance.image_et`. The
top-level `offset` and `confidence`, the C-matrices, and `times.start_et`,
`times.stop_et`, and `times.midtime_et` are written unrounded, so `navigation_result.offset_px` and the top-level `offset` can
disagree in the last place. The operator decides whether every stored value
is written at full precision with rounding left to reports and logs, or names
what makes a rounded value different. Whatever is decided, the two fields
holding one quantity agree, and the rounding table in
`docs/user_guide/user_guide_metadata.rst` changes with it.

### Command-line consistency

- **#734** — `--profile` is declared by three programs and works in one.
  `sd_mosaic` prints its profile; `sd_offset` starts a profiler and never
  stops or reports it, so a run pays the overhead for nothing; and
  `sd_backplanes` declares the flag and never reads it. One small context
  manager shared by all three, printing on exit or writing to a named file,
  keeps a fourth program from acquiring the flag without the report.
- **#735** — `sd_create_ck` selects only by `--start-time` / `--stop-time`,
  and `sd_stats_report` by its own `--instrument`, `--start-date`,
  `--min-image`, and `--max-image`; neither takes the volume, image-list, and
  image-number options the other six programs share through
  `add_selection_arguments`. For `sd_create_ck` adding them is additive; for
  `sd_stats_report` it carries a choice between aliasing and replacing its own
  spellings. Writing kernels or a report for one volume is the commonest
  request neither program can serve today.

### Capability matrix (#231)

Generated/test-verified matrix; see the issue for the two-axis design
(feature support x validation status). Implementation home:
`docs/user_guide/` page generated from the registries
(`spindoctor.dataset`, `spindoctor.obs`, technique registry) plus a
static validation-status table that the WS reports update; a test
asserts the generated half matches the registries.

### Cloud and scale

- **Navigation memory** -- a navigation's resident size is bounded
  by the extended frame, which is the detector plus twice the instrument's
  search margin, and `oops` sizes its intermediates by the meshgrid it is
  handed. The wide-margin instruments are therefore the expensive ones: a
  Voyager frame extends to 3.24 Mpx against a 1000x1000 image. Bounding
  Titan's two backplane boxes, striping the ring, body and Titan backplanes,
  and collecting each strip's transient memory and returning the freed arenas
  to the operating system where the C library can, brought Voyager Saturn
  frames from 16.7-26.0 GB to 7.47-7.72 GB; dropping the observation's
  backplanes where the model stage ends and correlating through half spectra
  then brought the six frames that still exceeded the 8 GB working target a
  cloud worker's instance size implies from 8.02-9.82 GB to 6.39-7.66 GB,
  with every offset and status unchanged and roughly half the runtime on the
  heaviest. Two of those findings cost more to reach than they should have.
  Striping alone bought nothing measurable until the release was added,
  because oops intermediates live in reference cycles and glibc retains freed
  arenas, so a striped pass grew by the sum of its strips rather than the
  largest. And the residue a ring render leaves was recorded as unreturnable
  fragmentation on a probe that cleared one cache on one of the three live
  backplanes; it is held, by the observation's own backplane caches, and
  dropping them takes settled resident size from 6.80 GB to 1.77 GB. The
  model stage now sets the peak, at 7.66 GB on the heaviest frame, 0.34 GB
  of headroom against a run-to-run spread of about 0.1 GB; #584 is the
  measured way to widen it and #585 is the question the padding raises. Each
  navigation records the peak it reached, in the metadata document and in the
  results index, and the statistics report summarizes it per instrument with
  a histogram and the hungriest images, so the next regression is read off a
  pass's own numbers rather than found by a cloud pool dying. The record is
  null where the kernel publishes no peak or will not let the mark be reset
  ahead of the image, `/proc` being Linux-only. The release placements
  measured to be worth nothing are recorded in
  `docs/dev_guide/dev_guide_memory.rst` so they are not tried again. The ring
  radius, radial resolution, `border_atop` and `radial_mode` backplanes
  remain whole-frame through the extended backplane and set the ring model's
  remaining floor until striping lands in oops: striping belongs in `oops`
  rather than in each consumer, which is SETI/rms-oops#222. A striped answer
  holds to the photon solver's convergence tolerance rather than to the last
  bit, because oops converges on the largest light-time change anywhere on
  the meshgrid; the measured agreement, now including the body quantities, is
  recorded in `docs/dev_guide/dev_guide_memory.rst`. Titan's envelope box is
  undersampled rather than striped because its work, not just its memory, is
  unbounded; #594 would remove that box altogether by projecting the
  sub-solar direction instead of searching a backplane for it.

- **#108** — audit every `sd_*` CLI for logging, cloud operation, and
  working `cloud_tasks` variants; fix what the audit finds. The logging
  third is done: every pipeline program takes the same flags with the same
  defaults, resolves per-module levels the same way, and writes a main log
  plus per-image logs to the same path scheme, with the statistics and GUI
  programs deliberately excluded and on `print()`. What the audit found and
  did not fix is now three issues — #418, #423, #424 below — and what
  remains under #108 itself is the cloud-operation half: whether each
  driver's cloud path actually works end to end, which is untested for
  several of them. The task files such a run needs, and the instance
  startup script it runs under, are scripted in `cloud_support/`.
- **#574** — `cloud_support/` is outside every check the repository runs:
  `ruff`, `ruff format --check` and `mypy` are invoked over `src tests` and
  `pytest` collects `tests/`, so the four task generators and their shared
  module are unlinted, untyped and untested. Sequence it with #108, which is
  the work that will exercise them.
- **#706** — the 24 files in `src/spindoctor/config_files/` reach a built
  wheel only through setuptools-scm's git file finder, so a wheel built from
  an unpacked sdist or a tarball ships no configuration at all. Name them in
  `[tool.setuptools.package-data]`.
- **#418** — a `sd_mosaic_cloud_tasks` task returns `status: success` no
  matter how many of its images failed. The counts are in the result now
  (`n_uncorrected`, `pointing_reasons`, `rejected_stubs`), so the
  information exists; the question the issue records is whether `status`
  should reflect it, given that a queue keys retry off `status` and
  "retry the whole task because one image had no offset file" is usually
  the wrong response. Decide the policy before coding it.
- **#423** — the mosaic and backplane GUI viewers import library code that
  logs, but construct no handlers, so pdslogger's handler-less fallback
  prints those records to stdout at every level. Pre-existing, and the fix
  is small (bind the null handler, or give the viewers a real logger); the
  cost is that about ten tests currently capture that fallback's output via
  `capsys` and would need their capture strategy changed first. Do that
  first, then the fix.
- **#424** — remove `sd_create_bundle_cloud_tasks` and its `pyproject.toml`
  entry point. Bundle assembly is a packaging step over an
  already-processed collection, not per-image work suited to a task queue;
  the module is unwired for logging and leaks to the worker terminal, and
  fixing it would be maintaining something that should not exist.
- **#731** — log file names are stamped in UTC (`run_timestamp()` in
  `src/spindoctor/config/logging_config.py`) while the records inside them
  are stamped in naive local time by pdslogger, and nothing in the file says
  which clock each half is on. Stamping the records in UTC as well, through a
  pdslogger change or a formatter installed here, is the option that makes a
  log comparable against other timestamped records.
- **#411** — migrate the technique config keys to snake_case, so the
  configuration spells component names the way `log_key_for` and the rest
  of the config system already do. The operator chose the rename on
  2026-11-23: each technique block is renamed to the technique's
  `logging.techniques` key, looked up with `log_key_for`, in the #1032 PR
  that types its family, so the keys are typed once under their final
  names. `NavTechnique.name` and every name in results and metadata stay
  as they are, and no rename shim is kept: an old block name in an
  override is refused as an unknown key. Applied for the DT family
  (`body_limb`, `body_terminator`, `ring_edge`), the correlation and
  centroid family (`body_disc_correlate`, `body_blob`, `ring_annulus`),
  and the star and haze family (`star_field_from_catalog`, `star_refine`,
  `star_unique_match`, `titan_haze`); every technique block is renamed,
  and #411 closes with the last family's PR.
- **#427** — the config top-level namespace mixes domain objects, pipeline
  stages, instruments, output products, and infrastructure on no stated
  axis, with `general` as the catch-all. Lifting `logging` out of `general`
  fixed the worst instance and left the pattern. The operator decided on
  2026-11-23 to type first and reorganize after: #1032 types each section
  under its current top-level name, no typing PR moves a section, and this
  reorganization comes after #1032 as its own change. Once the sections
  are typed, mypy finds every reader of a moved path and the loader
  refuses the old key in any override. Starting it needs operator rulings
  on the new layout. #712 (renumber the
  configuration files, so the `config_NN_*` merge order carries the same
  axis) is the filename half of the same question and moves with it.
  The shared schema core #118 builds on is #1021 (plain frozen dataclasses
  parsed by pydantic), in the simulator plan's Phase 2a; it serves the
  simulator only and changes no navigator config. Deferred by the
  operator on 2026-11-17 with #1029 (the navigator camera blocks) and
  #1032 (every other section, and deleting the packaged keys nothing
  reads); resumed on 2026-11-23, starting with #1032. The operator ruled on
  the layout on 2026-11-27: five groups (`deployment`, `sky`, `instruments`,
  `navigation`, `products`), `general` and `offset` dissolved, file prefixes by
  group, and old paths refused with no shims. Done (2026-11-29) in one PR on
  branch `rf_nav_427_config_groups`, which also does #712.
- **#141 / #142** — dedup the CLI driver preamble and cloud-task loop;
  fix the dropped `extra_params` and the ImageFiles cardinality
  disagreement.
- **#493** — `sd_mosaic` reports a lost results index as N failed images
  rather than as one run-level condition. Same shape of defect as #418
  and #496 and worth fixing with them: a run-level fault reported per image
  reads to an operator as N unrelated failures.
- **#515 / #516** — a cloud-share ingest can write another root's document
  into this root's rows, because `_share_from_task` reads the stub straight
  out of the task JSON and never builds one; the fix is to call
  `stub_refusal` in its existing per-entry loop. The test that should catch
  it asserts on the row a root-blind write would keep, so it cannot fail.
  Same threat model as a hand-written task file naming a stub outside its
  root; answer them together.
- **#466** — a documented workflow for getting the index to cloud workers:
  publish the SQLite file to the results bucket and have each worker
  download it once, or run PostgreSQL. This is a decision before it is
  work, and it is the item that decides whether #464's document column
  (which roughly doubles the index size) is affordable.
- **#495** — add raw-product dataset names for Cassini ISS (`coiss_raw` and
  family), so a run can name the raw products the way it names the
  calibrated ones.
- **#236** — profiling + supported batch-parallel path (issue has the
  breakdown; respects #103/#134 thread-safety constraints — per-thread
  `Backplane` objects, no shared `obs`).
- **#126** — rotation-pyramid cost (~10 min on 1024^2); only bites
  rotation-fitting instruments (Galileo, Voyager); coordinate with
  Track F instrument enablement. Cost part done: the full pyramid runs
  at zero rotation, each rotation sample is scored by one correlation,
  and the full pyramid runs again only at a nonzero winner
  (5.7-12x faster; the winning angle can differ from the old grid's,
  see PR #1042). Done with #1040 (rotation search): a scan of 11
  angles on quarter-size surfaces, then a joint refinement of rotation
  and shift to the NCC's maximum (at full resolution within one scan
  step of the quarter-size answer), then one single-mode pyramid at the
  refined angle;
  recovers planted 0.4 and 2.0 deg rolls to 0.02 deg. #1040 stays open
  for its 0.05 px offset criterion: the disc pyramid lands 0.21-0.24 px
  from the planted offset at the true roll and at zero roll alike, so the
  floor is the simulated disc against the predicted one, not rotation.
  Turning rotation on for Voyager and Galileo stays an operator
  decision (#744).
- **#118** — config validation system: schema per section, unknown-key
  rejection, type/range checks at load
  (`src/spindoctor/config/config.py`); pairs well with #176's
  constants-into-config completion, whose single source of truth #1032
  enforces (section types declare fields with no Python default, and the
  `DEFAULT_*` copies are deleted). Deferred on 2026-11-17 and resumed on
  2026-11-23 (see #427's entry above). The navigator config refuses null
  as the simulated scenes do (operator, 2026-11-23): a key that is not set
  is left out, so no null-as-value policy is built. Delivered on #1021
  (the shared schema core, which the simulator builds first) by two issues: #1029 (the
  camera blocks) and #1032 (every other section, then `AttrDict` retired
  from the config path). Meanwhile the typed scene (#1024) types the
  scene's `instrument_config` overlay itself, repeating the camera keys'
  ranges until #1029 lands. #1032 lands in about ten PRs in a stated
  order, typing each section under its current name (#427's
  reorganization comes after):
  - [x] delete the packaged keys nothing reads, at least 54 of them
    including the whole `bootstrap` section (needs nothing else; #1023
    deletes the camera blocks' dead keys) (done: 56 deleted, 27 of the
    28 `offset` keys, 13 `bodies` keys, 2 `stars` keys, and all 14
    `bootstrap` keys with the section)
  - [x] the loader on the core: delete the 62 packaged nulls and the
    one in `util/cohort_curation/rescue_config.yaml` (an absent key means
    not set; for a tier's `max_sigma_px`, no sigma bound) and move the
    merge onto `layers.merge` under REFUSE (done: 31 `albedo_mean`, 30
    ring-feature `name`/`inner_data`/`outer_data`, and the low tier's
    `max_sigma_px` left out; `_deep_merge` deleted, and a null in any
    file, a user override included, is refused with its file and key path)
  - [x] the orchestrator section (done: `ensemble` and
    `reliability_gate` parsed at load into `EnsembleConfig` and
    `FeatureReliabilityGate`, held by `OrchestratorSection`; both
    `from_mapping` methods and the 18 `DEFAULT_*` copies deleted, the 16
    ensemble scalars, `DEFAULT_TIER_THRESHOLDS`, and
    `DEFAULT_RELIABILITY_THRESHOLDS`)
  - [x] technique confidence and tuning, two or three PRs by family,
    each renaming its families' blocks to snake_case (#411; operator,
    2026-11-23)
    - [x] the shared machinery and the DT family (done: the `techniques`
      section is parsed at load, its type built from the technique
      registry; each block's confidence keys parse into `ConfidenceSpec`,
      and a block that refers to an attribute its technique does not
      declare is refused with file and key path; `BodyLimbNav`,
      `BodyTerminatorNav`, and `RingEdgeNav` declare `Tuning` types on a
      shared `DTTuning`, which holds `DTFitGateConfig`'s gate keys; their
      blocks are `body_limb`, `body_terminator`, and `ring_edge`;
      `DTFitGateConfig.from_tuning`, `load_confidence_spec`,
      `load_technique_tuning`, and `validate_registered_confidence_specs`
      deleted; the families not yet typed keep their class-named blocks
      and a mapping of numbers for their tuning)
    - [x] the correlation and centroid family (`BodyDiscCorrelateNav`,
      `BodyBlobNav`, `RingAnnulusNav`), with `load_ncc_covariance_tuning`
      (done: `NCCCovarianceTuning` is the schema type of the three
      covariance terms; `RingAnnulusNav`'s `Tuning` is that type,
      `BodyDiscTuning` extends it, and `BodyBlobTuning` declares the two
      terms it reads; their blocks are `body_disc_correlate`, `body_blob`,
      and `ring_annulus`; `load_ncc_covariance_tuning` and its three
      0.0 fallbacks deleted; `load_model_error_floor` stays for the star
      family and `TitanHazeNav`)
    - [x] the star family and `TitanHazeNav`; `load_model_error_floor`
      and the mapping form of a technique's tuning go with the last family
      (done: `StarUniqueMatchNav`, `StarRefineNav`, and
      `StarFieldFromCatalogNav` declare `Tuning` types on a shared
      `StarTuning` in `star_tuning.py`, and `TitanHazeNav` declares
      `TitanHazeTuning`; their blocks are `star_unique_match`,
      `star_refine`, `star_field_from_catalog`, and `titan_haze`; the
      range checks their constructors made by hand are field types, and
      the PSF-fit box's oddness is a rule; the three int flags are
      booleans; `load_model_error_floor` deleted, since every packaged
      floor is one scalar per technique; `UntypedTuning`, the class-name
      block key, and `NavTechnique`'s untyped `Tuning` and `tuning`
      defaults deleted)
  - [x] the logging section (done: parsed at load into `LoggingSection`,
    with each `programs` block a `ProgramLogging`; module keys checked
    against the technique and model registries and `OTHER_LOG_KEYS`,
    program keys against `PROGRAM_NAMES`; `validate_logging_config`,
    its helpers, and `LOGGER_KEYS` and `CONSOLE_KEYS` deleted)
  - [x] `bodies`, `stars`, `titan`, `satellites`, and `feature_emission`
    (done: step 6a; parsed at load into `BodiesSection`, `StarsSection`,
    `TitanSection`, a planet-to-satellites mapping, and
    `FeatureEmissionSection`; `Config._validate_bodies_block`,
    `parse_ring_occlusion_annuli`, the `titan.navigation` block readers,
    and `_ring_annulus_emission_params` deleted; the unread
    `fuzzy_satellites` and `ring_satellites` deleted; `planets` typed too,
    a planet key of `satellites`, `stars.ring_occlusion_radii_km`, or
    `feature_emission.ring_annulus.planets` that is not in `planets` is
    refused, and so is a `bodies.geometric_albedo` key not in upper case;
    it also made the FOV distortion tool's star cap take effect, #1176)
  - [x] `rings` with the ring catalogs (done: step 6b, split from
    `body_shape`; parsed at load into `RingsSection`, each planet's
    catalog a `RingCatalog` of `RingFeatureEntry` features whose edges
    are tuples of `RingModeEntry`; an entry that sets `a` is the base
    orbit and any other is a perturbation, since the Saturn catalog holds
    a mode-1 perturbation and `mode` alone cannot tag them;
    `RingFeature.from_config` (now `from_entry`), its parsing helpers,
    `validate_no_date_overlaps`, `_require_positive_finite_planet_scalar`,
    the render-time epoch checks, and the hand-written checks of
    `RingBaseOrbitMode`, `RingPerturbationMode`, `RingEdgeData`,
    `RingFeature`, `RingFeatureFilter`, and `RingsRenderContext` on catalog
    values deleted; a `rings.ring_features` planet not in `planets` is
    refused)
  - [x] `body_shape` (done: step 6b's second part; parsed at load into
    a mapping of `BodyShapeEntry`, every key `X | None = None` so an
    absent key still takes the next tier; `shape_class_hint` is a
    `Literal`; `load_body_shape` reads the typed entry, and its
    `_yaml_entry_for` and `_YAML_FIELDS` deleted; the upper-case body
    rule moved from `BodiesSection` into `TypedSections`, covering
    `bodies.geometric_albedo` and `body_shape` with one message; the
    unread `albedo_mean` is not a key; `spice_orbital_residual_km` and
    `min_blob_diameter_px` are keys, as the old loader read them, so #766's
    `spice_orbital_residual_km` entries load as they are)
  - [x] `general`, `environment`, `offset`, and `results_tree` (done:
    parsed at load into `GeneralSection`, `EnvironmentSection` (every key
    optional, a packaged file that sets none), `OffsetSection`, and `TreeTuning`;
    `get_results_tree_tuning`, its unknown-key check, `TreeTuning`'s five
    defaults, and the literal copies of the upsample factor 128 in three
    modules deleted; the tree readers take the tuning as a required
    argument; the flag, then config, then environment-variable order
    unchanged)
  - [x] #1029: the five real camera blocks (done: each camera block parses
    into one generic `CameraBlock` in `config/sections_camera.py`, with
    nested `Noise`, `BinnedNoise`, `QualityThresholds`, `MagOffset`, and a
    source-image filter tagged by `kind`; the camera sections are found by
    `data_units` and each becomes a `TypedSections` field, read through
    `Config.camera_block`; a key the camera's `data_units` does not read
    is refused, and Voyager ISS's three unread DN noise keys deleted;
    `partial_dropout_min_frac` became a key of each camera's
    `image_quality_thresholds`, and `noise.marker_value` a `FloatOrNan`,
    a finite-or-NaN float added to the schema core;
    `Config._validate_camera_blocks`, `Config._validate`, the literal
    fallbacks of `instrument_settings_from_obs`, `_resolve_mag_offset`,
    and the source-image filter, the threshold defaults of
    `ImageQualityThresholds`, `required_finite_float`, and the readers'
    own range checks deleted; the simulator's `sim` block stays untyped
    at load until the simulator types it with the same type, and is
    parsed through `as_camera_block` where the navigator reads it)
  - [x] `backplanes` and `pds4`, the second half of the step above (done:
    parsed at load into `BackplanesSection` and a `Pds4Section` whose
    fields come from each registered dataset class's `PDS4_CONFIG_KEY`, in
    `config/sections_products.py`; a lower-case `target_lids` key, a
    wrapped index range given one end, and a `pds4` entry under a key no
    dataset gives are refused at load; the read-site `method`/`units`
    checks, the getattr-with-default reads, the `str()`/`float()` casts,
    Cassini's `_dataset_name_for_pds4_config` and
    `_default_pds4_template_dir`, and the Voyager, Galileo, and LORRI
    `pds4_bundle_template_dir`/`pds4_bundle_name` fallbacks deleted)
  - [x] `load_nav_config`, `AttrDict` off the config path, and one test
    fixture for config overrides; #118 and #1001 close here (done:
    `load_nav_config(paths, *, overrides)` reads, merges, and parses the
    whole tree into one `NavConfig`, `TypedSections` renamed, so an
    unknown top-level section such as the deleted `fuzzy_satellites` is
    refused at load with its file; `Config` holds the current `NavConfig`
    and its override layers, and `category()`, the raw merged dictionary,
    and `AttrDict` itself deleted, nothing else having used it, so #552
    and #39 concern a deleted class; `resolved_config_hash` hashes the
    parsed configuration; the `nav_config_with` fixture layers an
    in-memory override over the packaged files, the test sites that wrote
    an override file moved onto it, and the six section helpers at the
    `tests/` root merged into `tests/packaged_sections.py` with one cached
    loader, #1267's test-helper part; #1267's source part merged `dt_tuning.py`,
    `correlation_tuning.py`, and `star_tuning.py` into `technique_tuning.py`, and
    `sections_body_shape.py` into `sections_models.py`)

## Track E — Test and documentation debt

- **#241 / #242** — unit tests for `spindoctor.cli.backplanes` and
  `spindoctor.cli.pds4`. The backend halves are covered (hermetic,
  spec-first); the remaining scope is the `sd_backplanes.py` /
  `sd_create_bundle.py` driver arg-parsing layer, which should fold into
  the broader sd_*-driver test effort. The backplane suite carries strict
  xfails for #251, #252, #253, ready to flip when each fix lands.
- **#288** — image-library regression reconciliation, and the piece of test
  debt with the widest blast radius. In the local integration environment 6
  of 75 sidecars disagree on `main` (measured 2026-11-16, when PRs #999 and
  #1003 each ran `tests/integration/test_autonomous_nav.py` on `main` beside
  their branches: 6 failed and 69 passed, the same frames and messages both
  times). Each one is attributed and owned, but the set is still wider than
  the deliberately-pinned one below, so the regression instrument cannot yet
  be read as clean. Two, the Galileo frames `C0059894800R` and
  `C0059899900R`, record the rotation-fitted answer that the change in #560
  retired; re-recording their truth from an outside measurement, or pinning
  them red under #434, is the operator decision in #744. `N1484593951_2` is
  #350's limb bias, `N1487595731_1` and `N1686349893_1` are stale
  `primary_technique` pins on #483, and `N1853392805_1` is #338's
  highly-irregular exclusion. The ten star-frame pins the sparse-star-field
  and star-centroid fixes moved were ratified by the operator on 2026-10-31
  and applied with #754 (commit 7617c81e), along with the `primary_technique`
  pins of #346's two Encke gap frames, which now pass. Two consequences to
  hold onto: a navigation-affecting branch can only be gated on *no new
  failures against `main`*, and #547 (the one place a built product is
  compared between the results tree and the results index) is blocked
  because the frame it needs no longer navigates. Reconciling this is
  prerequisite to #483's re-ratchet and to reading the Track A cohorts with
  confidence.

  The intended steady state, and what the pins mean when it is reached: the
  standing red set reduced to the deliberately-pinned frames, each owned by an
  open navigation issue (#338, #346, #350). W1444747627 (#352) is re-ratcheted
  to success/medium and green: the star-navigation hardening locks it.
  N1530185128 was re-ratcheted to success/medium under #351, once the ensemble
  blob-outlier drop let the multi-star fix commit; the star datum correction
  (#643) turned it red with a dv error of 17.472 px, and it is green again
  since the star centroid measures the star its window asks for (#639) and
  the isolation test allows for its 8.5 px smear. N1806609736 (#392) is green as well:
  the shape-lock veto no longer misfires when a star fix corroborates the
  limb. N1572105349's pin was owned by #222 (now closed by the independence
  resolution); its autonomous regression should flip green on the next
  integration run against real holdings (that suite does not run in PR CI).
  Keep the pins accurate as issues close and re-ratchet only what they
  authorize.
- **#243** — direct tests for `nav_model/stars/conflicts.py`
  (`_check_one_star`, `mark_body_and_ring_conflicts`) with synthetic
  geometry; the existing per-pixel occlusion tests cover only the
  occlusion-fraction path.
- **#174** — regression baselines beyond the single frame: seed
  baselines for the full library (`python -m
  tests.integration.update_baselines --all`, which requires
  `PDS3_HOLDINGS_DIR`) and commit them with the per-image diff
  accounted for.
- **#177** — unit tests for `spindoctor.support.summary_png`.
- **#129** — drive Sphinx nitpicky warnings to zero, then add `-n` to
  the CI docs build.
- **#122** — verify the albedo/terminator-sharpness rationale in the
  body-terminator dev guide against the shipped implementation.
- **#429** — give the `util/` tooling the logging surface the pipeline
  programs have. Several of these programs run for hours over hundreds of
  images and report through bare `print()`: no level control, no file
  record of a campaign, no way to raise one component's verbosity. Not all
  of them qualify — a script that prints four lines does not need a logger.
  Scope to settle when picked up: which programs qualify, whether they
  declare program names alongside the shipped drivers (they are not `sd_*`
  entry points, so `logging.programs` would gain non-shipped keys), and
  where their log files belong, since `util/` output does not live under a
  results root.
- **#1176** (Priority 4) — the FOV distortion tool's per-instrument star cap
  never applied. `util/fov_distortion` set `stars.max_stars` only while the
  models were built and restored it before they navigated, so every frame
  was measured with the packaged 100 stars, the published report included.
  #1032's typing of the `stars` section makes the cap take effect, so a
  rerun gives fewer stars per frame. Decide whether to rerun the report with
  the cap or drop the per-instrument `max_stars` keys.
- **#391** — pin the lint tools (`ruff`, `mypy`, `pymarkdownlnt`) in the
  `dev` group, or move linting to pinned `pre-commit` hooks, so a new
  release cannot turn `main` red without a deliberate code change. A ruff
  0.16 release promoting RUF036 did exactly that mid-batch; the offending
  lines were fixed, but the unpinned-linter exposure remains.
- **#548** — suite coverage measures 79%, two shipped plans' acceptance
  criteria assert 90%, and nothing enforces either figure. The shortfall is
  almost entirely PyQt6 widget code. This is an operator decision before it
  is an implementer's: raise coverage to the stated floor, or ratify a lower
  one and gate CI on that. Leaving the claim and the absent gate both in
  place is the one option that keeps asserting something untrue. Related
  cautionary note: `pytest --cov` was recorded as broken here for months and
  runs fine, which is how the figure went unmeasured for so long.
- **#547** — acceptance criterion 1 of the results-index work compares a
  written product between the two storages, and the one integration frame
  that would do it no longer navigates, so that half of the criterion runs
  against no frame. Either pick a frame that still navigates, or close it
  behind #288.
- **Tests that cannot fail.** This project has now hit the same failure
  three times, and it deserves a named place in the plan rather than a line
  in a PR body: a test whose docstring promises more than its body checks
  passes against the very defect it exists to catch. Open instances: #516
  (`test_a_share_only_writes_its_own_root` asserts on the row a root-blind
  write would keep). When writing a guard, verify it by breaking the source
  and confirming the test fails; a test that stays green against a
  deliberately broken implementation is a defect in the test and is reported
  as one.
- **#483** — re-ratchet the library pins the shift-equivariance fix (#447)
  moves. Those deltas arrive with `rf_shift_equivariance_v2` when #128 lands
  it. Gated on #288: pins cannot be re-ratcheted meaningfully against a
  baseline that is itself 6/75 red (measured 2026-11-16), two of the six
  being this issue's own stale `primary_technique` pins (`N1487595731_1` and
  `N1686349893_1`).

- **#524** — consolidate `test_record_source.py` onto the shared
  results-index fixtures, which already exist and are built by the writer
  that makes real results trees.
- **#525** — 29 test modules exceed the 1000-line module cap the rulebook
  sets for source (counted 2026-11-17).
- **#1336** — split `nav_model/stars/catalog.py`, which passed the 1000-line module cap,
  into the `catalog` package of helpers, query, and reduce modules. Done in this PR; no behavior change.
- **#473** — the test suite claims Windows support while using POSIX-only
  constructs. Decide which is true and make the suite match it.
- **#530** — Cassini fixture clock seconds do not follow from their epochs,
  so a fixture that looks self-consistent is not.
- **#438** — the Sphinx nitpicky gate is required by the project rules and
  is not run; pairs with #129, which is the work of getting to zero.
- **#545** — the README's Features entries carry no link to the user-guide
  chapter behind each. The program mentions and the Quick Start invocations
  the issue also asked for are in place. Cheap, and it is the first page
  anyone reads.
- **#549** — four technique guides name a `dt_fitting.py` that is a package.
- **#470 / #471** — config placeholder comments and config placeholders
  themselves still carry an internal phase codename; documentation and
  configuration should be self-contained.
- **#562** — 62 of 64 dev-guide chapters carry no class diagram, which the
  developer-guide rules require of every chapter. Decide whether the rule
  holds for every chapter or only where a class structure is the subject,
  then make the guides and the rule agree.
- **#1610** — critique and rewrite the developer guide near the end of the
  program. Chapters grew PR by PR and differ in detail, structure, and
  currency; the simulator chapter alone is about 8,000 lines. Split a
  chapter where its content divides; there is no line limit.
- **#714** — Python source carries 332 em dashes and 23 arrows that the
  docstring rule prohibits in `.py` files, and no check gates them. The gate
  is the point; the sweep without one only resets the count.
- **#715** — the Qt modules document 7% of their method arguments where the
  rest of `src/` documents 65%. Same exemption question as the mypy and
  coverage carve-outs those modules already have.
- **#576** — `mypy warn_unreachable` would have caught a `continue` left
  behind after a `raise`, at the cost of seven suppressions elsewhere.
  Decide whether the trade is worth taking.
- **#723** — the rules in `.cursor/rules/` came from the `rms-devenv`
  repository template, which has moved on. Some of the differences contradict
  this repository's own configuration or its other rules, some are checks the
  template runs and this repository does not, and the rest is improved rule
  text; the issue carries the checklist.
- **#725** — `spindoctor/nav_records/descriptors.py` raises the open-file
  limit and clamps `retrieve_threads` and `retrieve_batch_size` because
  `FileCache.retrieve()` holds a lock file for every path in a batch until the
  last download finishes. Remove the module once filecache bounds its own lock
  batches (SETI/rms-filecache#67).
- **#443** — decide whether `spindoctor.cli` subpackages belong in the API
  reference at all. It is what decides whether the C-kernel writer package
  gets an autodoc page rather than the nitpick-ignore every other
  `spindoctor.cli` subpackage has, so it sequences before #129/#438.

CI and test infrastructure:

- **#820** (Priority 2; done) — the PDS3 dataset unit tests download index
  files from the live archive on every CI run without the `integration`
  marker, so a slow server fails the unit suite on unrelated PRs. #829
  reduced it (CI caches the index files between runs, and the Voyager test
  scans two volumes rather than 91). Done: CI no longer sets
  `PDS3_HOLDINGS_DIR`, so the tests marked `REQUIRES_PDS3_HOLDINGS` skip
  there and run locally against a local holdings tree.
- **#832** (this PR's work: `rf_nav_832_ci_qt`) — CI test jobs have hung for six hours and segfaulted in a PyQt6
  editor test, on code that passes on every other Python version of the
  same commit. Check whether the Qt tests run headless, and whether a
  per-test timeout should make a hang fail in minutes and name the test.
- **#928** — Python 3.15 is neither declared nor tested: add it to the CI
  matrix, non-blocking until its dependencies are ready, then add the
  classifier and make the job blocking.
- **#814** — the simulator's ring render performance test measured 7.97 s
  against its 8 s limit on a loaded machine; set the limit from an idle
  measurement with headroom, or time it on a CPU-time clock.
- **#870** — no test exercises `DataSetPDS3`'s cross-volume early stop or
  Voyager's opt-out from it, so removing either passes the suite.
- **#953** — the shared-directory cleanup in `tests/conftest.py` calls
  `rmtree` on a directory symlink, which raises and leaves the link; check
  `is_symlink()` first. No test leaves one there today.
- **#1165** (Priority 5) — CI skips the 31 dataset tests marked
  `REQUIRES_PDS3_HOLDINGS`, because #820's fix stopped setting
  `PDS3_HOLDINGS_DIR` there and the live archive was their only source.
  Run them in CI again once a more reliable holdings source exists.
- **#1194** (this PR's work: `rf_nav_1194_qt_fixture`) — the Qt fixture
  test failed now and then in full parallel runs. The cause: a manual
  navigation pass built a `QApplication` when the process had none and
  dropped it on return, so the manual-navigation tests destroyed one, and
  the UI fixture later built a second in the same worker. The pass now
  keeps its application until the process exits. #144 (QApplication
  lifetime) still covers the dialog's and the backplane viewer's copies of
  the old pattern.
- **#1343** (this PR's work: `rf_nav_1343_shutter_offset_limit`) — the
  Cassini star limit used the commanded exposure, so on short frames it was
  too faint by 2.5 log10(t / (t - offset)), 0.84 mag at 5 ms on the NAC. The
  camera blocks' `star_photometry` now carries `shutter_offset_sec`, the mean
  over the detector of CISSCAL's total offset (2.6946 ms NAC, 2.0692 ms WAC),
  and the limit uses the exposure less it.
- **#1401** (this PR's work: `rf_nav_limb_residuals`) — the body-shape table's
  `ellipsoid_rms_residual_km` for Enceladus, Tethys, Dione, and Rhea were rounded
  readings of Thomas et al. 2007 Fig. 8, and Pluto's and Charon's were estimates.
  They now carry the sourced readings (0.44, 1.25, 0.59, 1.00, 1.57, and 1.70 km),
  each with its citation updated.

Documentation bugs:

- **#1035** — about 42 lines outside the simulator name phases of an
  archived plan ("PLACEHOLDER — calibrate in Phase 10" in the camera
  blocks, "Phase 10 §F" in a user-visible message); replace each with a
  plain description, leaving the lines #1023 deletes to it. The
  simulator's own labels are #923's.
- **#807** — `InstrumentSettings.marker_value` and the image classifier's
  docstrings say calibrated products use a NaN marker; Voyager ISS uses 0
  (and Cassini CALIB does too, per #824 above).
- **#939** — the LORRI filespec check's comment and `ValueError` message
  describe the directory as `ddddddd_ddddddd`; the real layout, which the
  check itself enforces, is `yyyymmdd_dddddd`.
- **#379** — four wording nits in the star-saturation write-up of the star
  model's developer guide, left from a review; one documentation commit.

## Track F — Instruments, features, hardening

### Instrument enablement (Phase-2 of the old roadmap)

Start after Track A's Cassini verdict; per instrument the pattern is:
fix ingest/navigation defects, add library frames (#235), extend the
calibration (#230), and update that instrument's two chapters under
`docs/user_guide/instruments/` and `docs/dev_guide/instruments/` in the
same change.

- **Voyager ISS:** #19 — star navigation broken; overlaps the per-camera
  Voyager distortion split (#355) and limiting-magnitude (#130) work, so
  schedule together. Rotation fitting is off: its cost is fixed (#126,
  done) and its accuracy mostly (#1040), and turning it on waits on an
  operator decision.
- **Galileo SSI:** #18 — star navigation broken (same cluster).
- **New Horizons LORRI:** #2 — PSF sigma calibration (done with #130 and
  #342, 2026-11-25: 0.9 px unbinned, 0.45 px binned); #138 — decide and
  enforce the `_eng` product policy; #33 (deferred) — new instrument
  kernel.
- **Ring models:** #82 Jupiter, #81 Uranus, #83 Neptune — extend the
  per-planet ring catalogs (`config_3N0_*_rings.yaml`) and the ring
  model's edge selection; Voyager/Galileo frames exist in the archive
  scan for all three.
- **#181** — image-degradation classifier classes; taxonomy design
  first, patterns are largely Voyager/Galileo-specific.

### Features

In rough priority order: #27 BOTSIM (NAC/WAC simultaneous), #22 star
streaks, #107 backplane-reader companion repo, #34 PDS4 input (when
external archives exist — replaces the PDS3 source per instrument; not
required for project completion), #184
cartographic/bootstrap navigation (crater-mapping correlation of
overlapping navigated frames — explicitly far off; design record in the
issue), #183 polarity-aware ring matching, #187 chaotic-rotator
(Hyperion) pose handling, #186 manual-nav dialog redesign, #185
gated-feature styling on summary PNGs, #182 stop-after-features
flag, #23 body shape models (topographic meshes; also feeds Track A's sim
realism), sim polish: #84 ring edges/gaps overwrite (probably fixed: the
ring system has composited by optical depth since #313, so confirm on a
ring-over-body scene and close it; scheduled in the simulator plan's Phase
2), #78 CraterMaker craters, #151 flux-correct star smear (scheduled in the
simulator plan's Phase 4d), #152 diffraction spikes, #157 line-based missing
data (done: closed 2026-11-04, already covered by the telemetry artifact
modes), #158 smooth-shaded meshes (done: closed 2026-11-01, landed in
#313).

### Simulator scene authoring

An audit of what a scene file can say, and what the renderer does with it,
found three keys that render garbage and six that document something other
than what they mean. None of them affected a shipped scene's navigation
baseline. All nine are done: #796 fixed the rendering (#625, #626, #627) and
#819 the naming, units, and tooling (#629 to #633), both merged 2026-10-28.

- **Renders wrong (done, #796):** `limb_relief_rms` carves radial wedges out
  of the disc at every value instead of roughening the limb (#625);
  `polyhedral_mesh` bodies render as banded shells, and the shipped Hyperion
  scene renders as a torus (#626); and the north and south haze terms seam the
  halo at the equator instead of blending across it (#627).
- **Says one thing and means another (done, #819):** the artifact key
  `incidence` names three different quantities and collides with the
  illumination angle (#629); `cosmic_ray_rate_per_sec` is a fluence per cm^2
  and two places document it per pixel (#630); a `vgiss` scene renders in I/F
  with a raw-DN marker and full well, matching neither documented unit class
  (#631); and the ring scene keys carry no units beside keys in the same block
  that do (#632).
- **Tooling (done, #819):** the scene editor authors mesh body scenes its own
  validator refuses to load (#633).
- **#644** — a planted roll turns the scene's positions and poses but not a
  star's smear vector, a companion's position angle, or the background sky
  field. Filed out of the pivot audit (#642) and deliberately left out of it.
  A fourth direction a roll does not turn, a body's illumination, is #825.

### Hardening / cleanup tail

Mostly small, any time, no ordering: #15 overlay occlusion of background
models, #21 metadata inventory cleanup, #38 filecache config, #39 AttrDict
(#1032 takes it off the config path), #65 exception class, #92 dependency
groups, #96 dead code, #97 oversized modules (23 `src/` modules over 1000
lines on 2026-11-04), #98 registry consolidation, #99 orphan report_profile,
#100 root-path getters, #101 ArgumentParser.error, #102 CLI globals, #103
thread-unsafe caches, #105 typed interop boundaries (the metadata TypedDicts
and the `obs` Protocol; its config part is #1032), #109 safe-path helpers,
#110 scalar validation helpers, #119 PNG creation location, #135 from_file
dedup, #137 dead validation helper, #140 geometry-union access, #143 viewer
cursor after pan, #144 QApplication lifetime, #147 confidence-context dedup,
#155 display-scaling consolidation, #388 body-occluder bbox pre-filter (skip
the full `where_in_front` depth test for siblings whose predicted bbox does
not overlap, avoiding the O(bodies^2) grid pass in busy frames), #212 xdist
worker nondeterminism (done, #834, 2026-11-02; software-only scope, the faulty
CPU cores permanently offlined), #428 the upstream `rms-pdslogger`
registry-eviction request (nothing in this repo depends on it; the constraint
is worth recording where the next person to reach for a logger-per-image
design will find it), #494 Cassini BOTSIM pairs defined two different ways
(one definition, before #27 builds on either), #518 state the encoding
wherever a document or text file is read or written, and #552 remove the
`AttrDict` `_IS_IMMUTABLE` marker once oops confines its mutability
bookkeeping to its own objects, #554 the 82 test call sites that wrap a `Path`
in `str()` to build an `FCPath`, #590 the remaining function-level imports
that do not qualify for the GUI exemption, #604 a second
`load_default_and_user_config` in one process silently keeping the first load,
#612 `library_entry` resolving the PDS3 holdings root in a different order
from `DataSetPDS3` while its docstring says the two agree, #711 hashing every
static-data configuration file into a navigation's provenance rather than the
instrument configuration it actually used, #628 choosing the source of the
observation block's spacecraft clock counts (on two of the four missions a
label's counts do not mark the exposure).

#552 is worth reading before touching `AttrDict` (#39), because it records
a live constraint rather than a wish: an `AttrDict` is its own instance
dictionary, so any attribute a library sets on one becomes a configuration
key. On the oops `mark-2026-02` branch, `oops.mutable._get_info` walks
everything reachable from an Observation — which reaches the shared `Config`
through the observation and so every section of it — and writes
`_MUTABLE_info` onto each. `validate_logging_config` then refused the
logging section and `sd_create_ck` and the `_cloud_tasks` drivers exited 1.
The marker is the opt-out that stops it; it is a workaround in another
package's private namespace, and #552 is the tracking issue for removing it.
