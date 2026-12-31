# Simulator Improvement Plan

*Navigator issues the simulator finds are tracked in the navigator's plan, not here.*

**Hold (operator, 2026-12-04).** Lifted by the operator on 2026-12-07.

**Audit of open issues (operator, 2026-12-13).** Six issues are closed: #806 (the Voyager entry split; per-camera values are tracked in their own issues), #956 (one default-name helper serves both sides, PR #1518), #1260 (the Cassini WAC PSF kernel is refitted on 120, 270, and 418 stars), #899 (done by PR #1480 and the 2026-12-12 realism record), #915 (its slices are closed), and #848 (closed into #1492). #967 is closed with 11 cases fixed, and #1611 holds the rest (the editor marks the row that holds a refused value). #907 is closed: its plate scale is done (PRs #1118 and #1561), and #1612 holds items 2 to 4 (beam bend, reseau scars, and the exposure-dependent DN scale). #1581 is closed after PR #1601, and #1613 holds the rest (withhold ring shapes past mode 1 and draw the F-ring distractor).

**Rulings (operator, 2026-12-13).** #1182 stays open to implement numba, on hold since 2026-12-10. #1592 closed into #1527 (PR #1632) after #1606 merged. #311 closed with PR #1731, after #1607 and #1598 merged. #227 closes on the operator's verdict after #903. No open row depends on a row that comes later in the plan: an open row waits only on rows in earlier phases or earlier in its own phase, and the Deferred section follows the same order. #1593 is closed because the navigator has no shape model: mesh bodies go to the production model as ellipsoids (#1607), and the ray caster moves to the image side with cast shadows (#1608). #1606 gives each frame one plate scale and takes kilometers per pixel from the range; it is part 1 of #1534. #1489 keeps the Moffat wing for every WAC filter; the wing form is chosen from the camera's clear-filter stars.

**Deferral (operator, 2026-12-01).** The operator deferred everything specific to Voyager, Galileo, or New Horizons LORRI, everything about Titan, the small detector artifact fixes, and the smaller realism refinements. Structure refactors and the editor, documentation, and naming cleanup are kept. Each deferred issue has a row of its own with its text carried over and updated as its status changes, and the rows are in the Deferred section at the end, grouped as Titan and haze, one group for each mission, and a last group for generic work; the end of each row's first cell names the phase it came from. The plan has no priority column.

**Reprioritization (operator, 2026-12-27).** The priorities follow the rule in the Goal section. Raised: #903 to 2 Essential and #1738 to 3 Important; #355 is undeferred at 3 Important in Phase 5, with #1739 beside it, because the verified Voyager 1 star fields of #1161 let each Voyager 1 camera be measured; #979, #1430, #1220, and #1397 are undeferred at 4 Useful and sit in Phase 4a, because Galileo twin noise, the Galileo gain default, the clear-filter Titan limb, and small-moon limbs in ring frames each affect many twins. Lowered: #904 to 3 Important; #914, #1654, #1684, and #1730 to 4 Useful; #1268, #1608, #1636, #1652, #1658, and #1682 to 5 Minor. Deferred: #1523, #1524, #1525, #1646, #1664, and #1734 (Cassini ring intensity terms and the ring optical-depth measurement that settles one of them), and #1182 and #1543 (Other). Within each phase table the done rows come first, and the open rows follow in the tracker's order.

*The order in which to work the simulator issues raised by
`critiques/SIMULATOR_REALISM_CRITIQUE_2026-11-06.md` and
`critiques/SIMULATOR_CODE_STRUCTURE_CRITIQUE_2026-11-16.md`, with the reason for each step and the
condition that ends it.*

---

## Goal

The simulator twins most real images, on every supported camera (Cassini ISS, Voyager ISS, Galileo SSI, and New Horizons LORRI), so that navigation accuracy can be measured on known truth and the navigator's thresholds set from it. A twin is a simulated frame built from a real frame's geometry and contents, with a planted offset that the navigator has to recover. #918 builds twins, and Phase 6 checks that simulated error predicts real error. The plan builds toward a utility that takes a real image and recreates it in the simulator from its oops-derived contents, for every supported camera, as realistic as the accuracy check requires.

**Priority rule.** Work that lets a class of frames be twinned, or that moves a navigation result on a twin, comes first. Small changes to rendered intensity, and support for features that few frames need, come after it or are deferred. Each open row carries its priority, and a row that leaves the active work moves to the Deferred section with its reason.

Sensitivity sweeps stay supported beside the twins. They measure how navigation responds along one configuration axis, such as noise, exposure, smear, cosmic-ray rate, or a defect mode, on scenes that stay simple on purpose.

The code that produces the frames should look designed rather than accreted:
- one declaration for each scene key
- one implementation of each effect
- one path for each body type
- modules split by concern, never at the line limit
- no special cases, compatibility layers, or tests of deleted behavior
- documentation that describes the code as it is

Phases 1b, 2 (#1011, #1012), 2a, 3b, and 8 carry that work. The other phases follow it as they go.

**Terms.**

- The *image library* is the curated set of real frames with operator-verified pointing that the
  library regression suite navigates. A *library class* is one of its groups by instrument and
  content (for example Cassini NAC star fields, or WAC ring frames).
- The *realism match* renders a simulated frame for each library frame, with the same instrument
  chain, exposure, and class of content, and compares image statistics between the two.
- A *twin* is a simulated frame built from a specific real frame's geometry (Phase 5), so that it
  shows the same bodies, rings, and stars where the real frame shows them.

A library class is retired from the regression suite when its class passes the transfer check
(Phase 6) and the validation catalog covers it (Phase 7).

**What must keep working.** Everything the simulator does for sensitivity sweeps and idealized scenes stays supported
throughout: idealized scenes in pixel units with no real image behind them, the
`NavModel*Simulated` models, the sweeps, and the scene generators in `util/calibration`,
`util/agreement`, and `util/titan_truth`. Where a change replaces an idealized mechanism, the
idealized form stays available beside the physical one: #909 keeps a pixel-unit ring mode beside
kilometer radii, and #896 keeps an authored shadow beside the geometric one.

## Principles

- **Fix what makes scenes wrong before writing scenes that depend on it.** A baseline committed on
  a broken renderer has to be rewritten when the renderer is fixed, and until then it certifies
  the wrong answer.
- **Make the tests robust before the churn.** Nearly every fix in this plan moves renders and
  baselines. The noise stream and the assertions are fixed first, so each later change moves only
  what it should, and every moved baseline is listed and explained in its PR.
- **Real frames decide.** No simulated number is called accuracy until the transfer check
  (Phase 6) shows that simulated error predicts real error for that class of frame.
- **Production values come from real frames where real frames exist.** The real-frame part of the
  confidence work runs in parallel with all of this (Track R).
- **One fact, one issue.** Each phase names the issues it closes; anything found along the way is
  filed, not folded silently into a PR.
- **Restructure where it is cheapest and safest.**
  - A refactor that should move no pixel lands while the baselines are still, so the baselines prove
    it.
  - A change to the scene format lands before scenes are written in it.
  - A change to the renderer's shape lands before the physics that would otherwise be written into
    the old shape.

## Phase 0: land the open stack (done)

| Issue or PR | Subject |
|---|---|
| #886 | **Done.** Calibrated Cassini noise floor: filter scale, readout dark, calibration residuals, and the measured Cassini 12-to-8-bit decode table |
| #887 | **Done.** Fitted cosmic-ray hits on the Cassini cameras and Galileo SSI |
| #888 | **Done.** Calibrated sweeps through the full instrument chain |
| #916 | **Done (PR #933).** Attribute the calibrated disc correlation's sub-pixel bias that #888 reports |
| #329 | **Done (PR #886, 2026-11-07).** Simulated calibrated products floor at 1 LSB, where real products dither below it |
| #330 | **Done (PR #887, 2026-11-07).** Every instrument chain renders cosmic-ray transients at zero despite measured rates |
| #234 | **Done (PR #888, 2026-11-08).** A detector-noise model for the calibrated (I/F) render path |

Merge #886, #887, and #888 in order and confirm that #329, #330, and #234 close. #916 follows
directly. The rest of the plan assumes this stack.

**Done:** the three PRs are on main, and #329, #330, and #234 are closed. #916's steady part came
from shading a smooth body at detector resolution and interpolating it onto the oversampled grid;
the simulator now shades a smooth body on the grid it renders it on. The larger error at three
offsets is the correlation refinement clamp, a navigator defect, the navigator's work as #929 for the ring annulus and #791 for the disc.
#929 changed only the ring annulus correlation; #791 (closed) addressed the disc correlation's clamp.

**Exit (met):** the three PRs are on main, and #916 names the source of the bias or the stage it
is confined to.

**Closed before the phases began.** These simulator issues closed before the two critiques set the
phases of this plan. The rest of the plan builds on them.

| Issue | Subject |
|---|---|
| #194 | **Done (PR #200, 2026-07-08).** All bodies in a combined scene share one crater seed and collide in the shape cache |
| #195 | **Done (PR #200, 2026-07-08).** The crater and smooth shaders use different illumination conventions |
| #196 | **Done (PR #200, 2026-07-08).** `render_stars` and `render_bodies` are unused public functions that leak cached mutable objects |
| #197 | **Done (PR #200, 2026-07-08).** The body inventory's bounding box uses the largest axis for both image axes |
| #198 | **Done (PR #200, 2026-07-08).** A physically impossible ring eccentricity is clamped to 0.99 without a message |
| #212 | **Done (PR #834, 2026-11-02).** `planted_rotation_star_field` is flaky only under pytest-xdist |
| #283 | **Done (PR #840, 2026-11-02).** Simulated disc metadata and the renderer use different pixel-center conventions |
| #290 | **Closed (2026-11-01): met by the body renderer's split-resolution shading, and a render-time test holds a large lit body with limb relief to the budget.** The body renderer exceeds the render-time budget on oversampled grids |
| #325 | **Done (PR #846, 2026-11-03).** Simulated stars shine through dark limbs |
| #326 | **Done (PRs #384 and #389, 2026-07-23).** The disc correlation template ignores body-body occlusion at deep mutual-event overlap |
| #331 | **Done (PR #846, 2026-11-03).** Simulated hot pixels are drawn per scene, where real ones belong to the detector |
| #332 | **Done (PR #849, 2026-11-06).** The PSF catalog has one kernel per instrument, so binned and summed readout modes cannot be expressed |
| #344 | **Done (PR #846, 2026-11-03).** Haze brightness is a module constant, so haze-contrast scenes and sweeps cannot be authored |
| #345 | **Done (PR #838, 2026-11-02).** A scene can echo truth-side noise into `instrument_config` without a validator warning |
| #409 | **Done (PR #840, 2026-11-02).** Scene coordinates follow the oops corner convention for every object, stars included |
| #426 | **Done (PR #680, 2026-09-17).** A committed render is stale, so the current-render test fails on main |
| #490 | **Done (PR #499, 2026-08-10).** An in-memory scene creates a directory beside the process |
| #625 | **Done (PR #796, 2026-10-28).** `limb_relief_rms` carves radial wedges out of the disc instead of roughening the limb |
| #626 | **Done (PR #796, 2026-10-28).** `polyhedral_mesh` bodies render as banded shells |
| #627 | **Done (PR #796, 2026-10-28).** The north and south haze terms seam the halo at the equator |
| #629 | **Done (PR #819, 2026-10-28).** The artifact key `incidence` stands for three different quantities |
| #630 | **Done (PR #819, 2026-10-28).** `cosmic_ray_rate_per_sec` is a fluence per square centimeter, documented per pixel in two places |
| #631 | **Done (PR #819, 2026-10-28).** A Voyager scene renders in I/F with a raw-DN marker and full well |
| #632 | **Done (PR #819, 2026-10-28).** Ring scene keys do not carry their units |
| #633 | **Done (PR #819, 2026-10-28).** The editor writes mesh body scenes that its own validator refuses |
| #641 | **Done (PR #840, 2026-11-02).** A scene places stars on pixel indices and bodies on pixel corners |
| #642 | **Done (PR #647, 2026-09-16).** Stars rotate about a different center from bodies and rings |
| #645 | **Done (PR #643, 2026-09-14).** The two frame-fixed optics centers scale onto the render grid differently |
| #650 | **Done (PR #665, 2026-09-16).** The detector reduction moves the truth masks off the image |
| #653 | **Done (PR #668, 2026-09-16).** The editor's markers, hit tests, and readout disagree with the render |
| #750 | **Done (PR #845, 2026-11-02).** The simulated body model has no silhouette overflow handling |
| #792 | **Done (PR #819, 2026-10-28).** Simulated Voyager dark sky sits at the 0 marker, so sky-dominated scenes are refused |
| #797 | **Done (PR #847, 2026-11-04).** The albedo texture is multivalued at its poles on the axis-1 limb |
| #798 | **Done (PR #847, 2026-11-04).** Limb-relief shadows drop real shadows outside the terminator band |
| #799 | **Done (PR #847, 2026-11-04).** The limb-relief silhouette is drawn from the equator slice instead of the relief surface's outline |
| #800 | **Done (PR #847, 2026-11-04).** Limb-relief shadows march a straight image-plane line and cast hard edges |
| #802 | **Done (PR #839, 2026-11-02).** `interior_ramp_amplitude` ramps along the Sun axis, where its documentation describes a north-south gradient |
| #803 | **Done (PR #839, 2026-11-02).** Pixel-defect artifacts can plant duplicate pixels and count them twice |
| #805 | **Done (PR #839, 2026-11-02).** `line_garble` and `pixel_spikes` write DN-scale values into calibrated Voyager frames |
| #809 | **Done (PR #838, 2026-11-02).** Null top-level scene numbers pass validation and then crash the renderer and the editor |
| #810 | **Done (PR #838, 2026-11-02).** Mesh-only body keys are accepted on ellipsoid bodies and ignored |
| #817 | **Done (PR #879, 2026-11-06).** The simulator uses `incidence` for artifact occurrence rates |
| #826 | **Closed as a duplicate of #644 (2026-10-28).** The simulated background star field does not move with the planted offset |

## Phase 1: foundations

These make every later phase cheaper or safer. Most are small.

**Status (2026-11-18):** every row below is done, decided, or moved, except #854 (done 2026-11-29). #960 is done (PR #1067). The realism-record regeneration with #961 is done (PR #1034), and #925's
star-count criterion moved to #899 and #895 in Phase 4a. #970 (in the Deferred section) waits on the upstream camera-model
fixes.

| Issue | Subject | Why now |
|---|---|---|
| #914, framing part | **Done (PR #932).** Docs present self-consistency as accuracy | Stop the overclaim immediately: simulated results are reproducibility and self-consistency on the Cassini NAC, and confidence values are provisional. Docs only. |
| #924 | **Done (PR #932).** The simulator developer guide mixes per-camera values into the mechanism descriptions | Move each camera's measured values to its instrument page so each is stated once, before Phases 3 and 4 re-measure them and every change has to edit two copies. Docs only. |
| #911, including per-pixel variates | **Done (PR #962).** One frame-wide Poisson stream | Every later fix would otherwise turn into a new noise field across the whole frame. |
| #954 | **Done (PR #998): each crater draws from its own stream, and its center from a search that does not depend on the body's exact shape.** A last-bit geometry change can reseed every crater on a simulated body | The same fragility as #911, in the crater field instead of the noise; fixing it moves every cratered render once, so it is cheapest alongside another regeneration. |
| #960 | **Done (PR #1067): the optional scene key `noise_seed` redraws only the detector's per-frame noise; the rate and band checks are measured over noise seeds, and every other single-draw check records its measured spread.** Simulator tripwires depend on a single noise draw | The #911 redraw moved three of them; until each rate or band is measured over several noise seeds, the next redraw can move them again. |
| #961 | **Done (PR #1034): the two sweep figures and the irregularity and pose-disagreement passages were regenerated from one run on 2026-11-17, the population claims included.** The simulator report quotes the sweeps' earlier noise draw | Regenerate the sweep figures and their prose together in the report's end-of-stack regeneration. |
| #905, truth-check part | **Done (PR #976).** Assertions are change detectors and 1 px bounds | Give validation scenes truth-based assertions before the renders start moving, so a move is judged against the planted truth. |
| #872 | **Done (PR #927).** The baseline regenerator imports whichever installed package it finds | Regenerated baselines must come from the checkout under test before the churn starts. |
| #900, #813 | **Done: #900 (PR #959); #813 (PR #927).** Validation skips the render path; null body keys crash; the navigator's simulated ring model reads nullable keys unsafely | Typed per-block specs on every entry point, with null meaning absent; the first slice of #915. |
| #940 | **Done (PR #959).** An in-memory scene reaches the renderer without validation | The one entry point that renders a scene validation would refuse; closing it with #900 makes every path validate. |
| #958 | **Done (PR #973).** The editor's tabs crash or misread a scene with null keys | The editor is the last entry point where a null key does not act as an absent one; the render path and the navigator side read nulls as absent since #900. |
| #913 | **Done (PR #992): the keys are now `semi_a_px`, `semi_b_px`, and `semi_c_px`, semi-axes in pixels.** `axis1`, `axis2`, and `axis3` are full widths named like semi-axes | Rename before more scenes are written in the old names. |
| #876 | **Done (PR #934).** Per-instrument tables in one validated YAML file | Adding a camera or a readout mode becomes a configuration entry; Phase 4's instrument work depends on it. Lands after #886, as its text asks. |
| #963, #964, #965, #966 | #964 **done (PR #968).** #965 and #966 **done (PR #971).** #963 **done (PR #991).** Mesh bodies are drawn one triangle at a time in Python; the distortion warp, the body placement shift, and the PSF blur each process the whole fine render grid | Mesh drawing is 40% of the catalog's render time. On a full-size calibrated frame the distortion warp was half the render; warping only the lit clusters took that frame from 3.2 s to 1.8 s, and shifting and blurring only the lit parts took it to 1.1 s. Drawing the mesh triangles in batches, with byte-identical output, took the six catalog mesh renders from about 1.3 s to 0.15 s and a full-frame mesh body from about 5.5 s to 3 s. The full-frame guard scenes and twins need renders that cost little. |
| #969 | **Done (PR #985).** The scene editor renders the whole pipeline on every edit, freezing for a second or more on a full-size frame | Editing should feel immediate: a fast approximate preview while the user edits, replaced by the full render once they pause. |
| #984 | **Decided: not implemented; documented (PR #985).** A simulated body moved by a fraction of a pixel has a softer limb than one drawn there | Measured: drawing at the exact sub-pixel position changes no technique's offset error by more than 0.025 px and no confidence by more than 0.003, at or below the noise scatter, so the cached drawing and interpolated move stay and the developer guide explains them. Original rationale: In scenes without a PSF the limb's sharpness changes with the planted fractional offset, which no real image does. Measure the effect on navigation first; then draw each body at its true sub-pixel position in every render that leaves the editor, keeping the cached drawing and interpolated move only for dragging in the editor (#969). Fixing the canvas also fixes #890. |
| #854 | **Done (operator lifted the hold on 2026-11-29). Phase 1 measured the full wells on real raw frames and set them; phase 2 regenerated the renders of `b_ring_saturated_plateau`, `stars_body_ephemeris_error`, and `saturated_star`, their baselines, and the bands that moved, after the shutter-offset PR (#1345) merged. When phase 2 landed, the dense star sweeps recovered the dim field to a median 0.009 px (0.001 to 0.013 px) and the bright field to 0.075 px (0.040 to 0.097 px); #1362 restates them after the navigator's saturated-star fit.** Simulated stars clip below the navigator's saturation level | Star brightness is wrong until it lands. **Phase 1:** real stars at 12 and 29 e-/DN clip at the 4095 DN ADC clip in every readout mode on both cameras, so the navigator's 4095 DN is right there and the simulator's wells were low. The well shows only on full frames at 95 e-/DN: the NAC's clipped star cores read 1,625 to 1,732 DN over an 80 DN bias (144,000 to 154,000 e- at the measured 93.1 e-/DN), and the WAC's 1,402 to 1,436 DN over 51 DN (129,000 to 132,000 e- at 95.24 e-/DN). `coiss_nac`'s `full_well_e` goes from 110,000 to 150,000 e- and `coiss_wac`'s from 95,000 to 131,000 e-, so a simulated gain-2 star now clips at 4095 DN and the navigator flags it. The no-filter surface scale, which every CCD entry derived from its well, is now declared on its own (`signal_full_scale_e`, at the value each camera had: 55,000 and 47,500 e- per second at I/F 1.0 for the Cassini cameras), so the well moves only where pixels clip and no scene gets brighter. How that scale relates to the clear-filter zero point the stars take is #1339. Summed frames clip at the ADC wherever a source saturates, so a summed pixel keeps its block's wells and the modes take no separate summing limit. The NAC's 2x2-summed frames at 215 e-/DN have no saturated source, so their "pile-up near 2,250 DN" was the summed frame's bright edge column, and the simulated 2x2 clip at gain state 0 (2,595 DN) is untested. A test holds each simulated raw Cassini camera, gain state, and readout mode to these real clip levels. The navigator's 4095 DN misses the real clip at 95 e-/DN on full frames, which is a navigator-side follow-up (#1350). |
| #1369 | **Done.** A simulated Cassini frame reads the navigator's saturation level and unreliable edge columns for its readout mode and gain state, so a simulated full frame at 95 e-/DN past its full well is flagged. Neither key is in a scene's `instrument_config`, so a scene cannot pin them. | Follows the navigator's per-state saturation table (#1368). The scene's binning and gain state cross the information boundary as a real label's do. |
| #955 | **Done (PR #972).** Simulated A0 stars get B-V 0.63 instead of 0.00 | Small; every A0 star has the wrong color until it lands. |
| #925 | **Done (PR #1034; operator, 2026-11-18). Content match and star ladder done (PR #978). Star twins built from catalog stars with #989. The realism record was regenerated at the end of the stack (PR #1034, 2026-11-17, commit ea3c5442). The star-count criterion moved to #899 and #895, with its target corrected to the real frames' 25 NAC star cutouts (the earlier 79 counted the made-up ladder).** The realism match compares mismatched content on content-filled and narrowband frames | **Done:** on a camera with a dark-sky ceiling, sky noise is compared only on patches that lie on dark sky in both frames. A patch lies on dark sky when its mean is at most a per-camera dark-sky ceiling above the calibrated sky residual, and the test uses the level alone. The ceiling is 2.5e-3 I/F on both Cassini CALIB cameras and is set in the instrument config. A camera without a ceiling compares every sky patch. On a filtered frame, the matched star ladder starts from brighter stars by the filter's throughput, so the renderer's filter dimming leaves them detectable (#989 replaces the ladder with catalog stars). With both changes, the statistics the regression check holds for the cameras with a ceiling measure only the simulator. **Moved to #899 and #895 (star count):** N1459552012's twin showed 25 stars against the real frame's 4, because its made-up ladder held 25 stars bright enough to see through the filter. With #989 a star twin holds the catalog stars of the real field: N1459552012's twin plants the field's 50 catalog stars down to its clear-filter cutoff, of which 3 are bright enough to show through HAL+CL2 (at least 5 times the noise over the star's core), and it gives 2 star cutouts against the real frame's 3. Two things kept the criterion open. On the twin, the navigator's star-field fit ranks 30 predicted stars (`n_catalog_predicted`, capped at the 30 it takes) against the real frame's 4, because the calibrated simulated frame's star limit is a placeholder (#899). Over the 13 NAC star frames the twins give 9 star cutouts against 25 real (73 with the ladder), because the simulated NAC stars are about 3.5 mag fainter than real ones at the same catalog magnitude (#895). The regenerated record (2026-11-17) confirms the pooled counts: 9 simulated NAC star cutouts from 6 frames against 25 real from 11, and on N1459552012's twin the star-field fit finds 2 inliers among its 30 and doesn't lock. The record also reports the sky comparison's frame counts for each Cassini camera, which a CLI run had written as zeros until this regeneration fixed it: on the NAC, 26 of 32 12-bit and 12 of 26 TABLE frames are compared; on the WAC, 3 of 4. The binned LORRI twins hold all 311 of their stars, and with #993 the navigator on a binned twin keeps the stars it shows: the LORRI twins give 16 star cutouts against the real frames' 16. The navigator's star prediction also ignores the filter (#899), so the star SNR and brightness-margin fields can't be compared on filtered frames until it is fixed. **Moved to #977:** whether the TABLE path is too quiet. On the 12 NAC TABLE frames compared, the simulated-to-real sky sigma ratio has a median of 0.37 (quartiles 0.25 to 0.59), against 0.88 on the 26 12-bit frames. The real TABLE skies also sit 4.5e-4 to 2.3e-3 I/F above the residual, which the twins don't reproduce. |
| #989 | **Done (PR #1004).** Realism star twins hold a made-up magnitude ladder, not the real frame's stars | Each star twin holds every catalog star in the real frame down to a clear-filter cutoff, at the real frame's pointing moved by its verified offset, and the ladder shift by filter is gone. The filter then decides how many of the twin's stars show, as it does in the real frame. The twins do not close #925's star-count criterion, which moved to #899 and #895. |
| #993 | **Done (PR #996).** The simulated frame's faint-star limit ignores readout binning | **Done:** the navigator's view of a simulated scene states its readout binning, which a real frame's label states, and no other detector key. On a binned frame the star limit reads the zero point and read noise from the navigator block's `noise.by_binning` entry for the mode, which each raw-DN camera's block carries for every binned mode the simulator offers, from the camera's published gain and read noise; a mode without an entry keeps the unbinned values. Scene validation checks every value of a scene's `instrument_config` that the limit reads, unbinned and binned: a read noise is a finite number of at least 0, a zero point and `star_psf_sigma` are finite and positive, none of them is null, and each `by_binning` entry sets nothing but the two values. On a calibrated-unit camera, whose limit reads no noise value, validation refuses both the table and the unbinned values as never read. The configuration loader doesn't check the packaged table, which tests hold to the simulator's tables. Validation also refuses a binned scene that pins an unbinned noise value without pinning the mode's value too. The limit divides `star_psf_sigma` by the binning and counts the core as at least one pixel. It reads none of the simulator's camera tables. A 4x4-binned LORRI frame's limit moves from 11.41 to 15.83 at 5 s; an unbinned frame's limit is unchanged. A scene's own `optics.psf`, `match_navigator` included, is not shrunk on a binned frame, so such a scene renders a wider core than the limit assumes; that, and the navigator's other star values on a binned frame, are #995 (Phase 4d). #989's LORRI smoke test needs it. |
| #903, regression part | **Changed (PR #1222; operator, 2026-11-28): the realism match runs on demand from `util/sim_realism/`, and no test or CI step reads the record or the band table any more, so the bands below describe a measuring tool and no longer a gate.** **Done (PR #980); its bands armed at the end-of-stack regeneration of the realism record (PR #1034, 2026-11-17), the first record to carry a code commit. The LORRI band table was remeasured on the regenerated code: all 19 statistics repeat exactly over 10 runs, so every band is still the 2% floor, and both checks run and pass.** The realism match cannot fail | **Done:** a fresh run of each instrument in the committed band table (LORRI) is compared with the committed summary. Each statistic is held to a two-sided band: the larger of 3 times its run-to-run spread over 10 runs and 2% of its value. So later physics changes are caught when they move realism either way. A second check requires that the band table describes the record. The summary records its code commit and whether the checkout was dirty; the run's own `realism_*.png` figures and summary don't count toward the dirty flag. Both are read before the match, which stops when git cannot tell the commit. On a record without a code commit, which predates the check, the record-versus-table check is a strict expected failure that counts only a failed comparison, and the fresh match skips. The end-of-stack regeneration writes a record with its commit, which arms both checks without editing the tests. Support counts frames on both sides, so a statistic that lacks simulated samples is unsupported. Quantized sky patches are measured by paired differences, read from their whole-step histogram, when that estimate is at least two steps and the patch is not clipped. Otherwise they are measured by a maximum-likelihood fit of the quantization: a quadratic sky surface plus rounded Gaussian noise, each pixel conditioned on an iterated window three fitted sigmas wide. Pixels beyond their windows, or cut off from the bulk of the levels by empty levels, count as censored. The fit gives NaN when censored pixels exceed 0.27% by more than 1% of the patch plus three pixels. It also gives NaN when the bulk's lowest or highest level holds more pixels than the fitted model predicts by more than four times the prediction's square root plus 0.27% of the patch and three pixels. An unclipped patch whose differences read below two steps and whose fit reads 2.5 steps or more gives NaN too. As a result, a camera whose simulated sky noise is below one DN step contributes sky samples, texture is not read as noise once the noise spans two steps, and zero-filled blocks cut off from the sky make a tile unmeasurable. Dropout rows that pile onto the floor level of a floored sky also make a tile unmeasurable (399 of 400 test patches under a sky at 9 DN of 1.5 to 3.5 DN, where a fit that followed them read 1.2 to 2 times the true sigma). So do the zero-filled border tiles of resampled Voyager frames (33 of the 37 fitted sky tiles on C3446143 and C3448723). The levels between the end levels are not checked, because real Galileo sky puts about 1.4 times the predicted pixels on its fullest level. Dropout rows inside the sky's levels, where the sky's noise reaches below zero, are measured by the differences and read low: about 8% for two rows and 21% for five, at 3 to 4 DN. On the 2026-11-11 frames, Galileo's matched frames give 435 simulated sky patches on 8 frames (0 before), and Voyager's give 730 on 3; the Cassini and LORRI figures are unchanged. Galileo: simulated 0.215 DN against real 0.960 DN (822 real patches, W1/IQR 8.2). Voyager: simulated 3.09e-3 against real 1.85e-3 I/F (611 real patches, W1/IQR 0.45). Per frame, real against simulated: C1205021 6.86e-3 against 3.16e-3 (202 against 241 patches), C3446143 1.69e-3 against 3.09e-3 (205 against 241), and C3448723 1.70e-3 against 2.98e-3 (204 against 248). The Voyager comparison is not like for like. The real frames are resampled (GEOMED), which correlates neighboring pixels, so paired differences read their noise about a third low (on C3446143's 205 sky patches, 1.68e-3 I/F against 2.55e-3 from the fit on the same patches). The matched scene does not turn on the simulator's resampling mode (`resample_texture`), which the Voyager config describes as correlating noise the way GEOMED does. And C1205021 is filled by a cloud deck, so its darkest quarter of tiles is cloud, not sky. The hold-out and transfer parts come in Phase 6. |

**Exit:** changing the signal in one region of a frame leaves the noise elsewhere in that frame
unchanged (met by #911); validation scenes assert against their planted truth (met by #905's
truth-check part); a null body key behaves exactly as an absent one on every entry point (met by
#900, #940, and #958); the realism match failed on a planted regression while it was a gate (armed by the
regeneration below, done by PR #1034; since 2026-11-28 the match runs on demand and no test or CI
step reads its record or bands); adding a camera's tables is a YAML edit (met by #876).

The last step of Phase 1 is the realism-record regeneration. **Done (PR #1034, record of
2026-11-17 on commit ea3c5442):** #989 landed first (PR #1004); the regenerated record arms the
regression bands of #903 and so met the "realism match fails on a planted regression" criterion
while the match was a gate (it is now an on-demand tool),
and #961's sweep figures were regenerated in the same pass.

Phase 1b starts now: the realism-record regeneration (with #961) and #989, its prerequisites,
are done. #960 is done (PR #1067). #854 is done; a later PR that moves renders follows the rebase rule in the
Risks section.

## Phase 1b: pixel-neutral restructuring

The code-structure critique (`critiques/SIMULATOR_CODE_STRUCTURE_CRITIQUE_2026-11-16.md`) found the
simulator's core well designed: the stage pipeline, the artifact-mode registry, the instrument
catalog, and the information boundary. It found much of the rest accreted. The restructuring that
changes no pixel lands now, while the committed baselines are still and can prove each change
neutral. From Phase 2 on, nearly every PR moves renders, and a refactor can no longer be told
apart from a physics change.

| Issue | Subject | Why now |
|---|---|---|
| #923 | **Done (PRs #1036, #1037, and #1038).** Duplicate image classifier, test-only `artifact_counts.py`, no shared scene fixtures, plan codenames, and the navigator-side `sim_params` name. **The classifier part is done (PR #1036):** the thresholds, their reading from a camera block, and the ordered decision are in `spindoctor.support.image_class`, which the navigator's classifier and the editor's verdict both call. **The test-only module, codename, and rename parts are done (PR #1037).** **The shared scene fixtures are done (PR #1038).** | Shared scene fixtures first, so every later schema change edits one place instead of 50 test files. |
| #1005 | **Done (PRs #1045, #1046, and #1047).** Lay out the simulator package by concern; the image side's `forward/` package becomes `render/`, with the `render.py` entry point inside it (operator, 2026-11-17). **The navigator-side part is done (PR #1045).** **The `sim` package part is done (PR #1046).** **The editor part is done (PR #1047).** | Every later issue creates its modules in their final places, and the boundary guard checks packages instead of file names. Lands right after Phase 1's realism-record regeneration, when no other simulator PR is open. |
| #1006 | **Done (PR #1051).** Exact copies and dead defaults | Each later change would otherwise have to find and edit every copy. |
| #1007 | **Done (PR #1054).** Names that describe history or one of several meanings | One glossary before the typed scene model fixes names into types. |
| #1008 | **Done (PR #1059).** The simulated body model is over 1,000 lines, and its limb and terminator arc code is two near-copies | The one module over the limit. |
| #1030 | **Done (PR #1064).** The simulated-or-real model choice is spread over eight guards; each model class declares the inputs it needs instead | One place to choose models, and the shape Phase 5 needs, where a twin provides both kinds of input. Gated also on the library regression tier, because it touches model selection on real frames. |
| #1009 | **Done (PR #1060).** Light direction and phase function derived twice | A shared convention with two copies can plant an unmeasured systematic. If a render moves, the move is that systematic and is explained. |
| #1010 | **Done (PR #1058).** The stage protocol says each stage is seeded by its generator; most stages discard it | Seeding by name is the rule every later stage must follow. |
| #1289 | **Done (PR #1301).** **Affects no scene.** The six report and characterization programs (`sim_doc_images`, `sim_sweep_runner`, `sim_sweep_plots`, the two SNR characterizations, and `limb_bias_runner`) move from `tests/integration/` to `util/sim_reports/`, with the two tests that only check their output; the limb-bias measurement that only the runner uses moves with it | None of them is a test, and the realism match leaves the test tree the same way. |

#923's fixtures and #1005 go first. The others can land in any order after them.

#923's three choices are decided (operator, 2026-11-18): the classifying decision moves to a
neutral module both sides import, as its own small PR first, because the navigator's classifier
is in a file the navigator work also edits; `artifact_counts.py` moves under `tests/`; and the
plan-phase labels outside the simulator are out of scope, tracked in #1035.

**Exit:** the issues above are closed. Every committed render and baseline reproduced unchanged
through them, or a move under #1009 is explained in its PR. No simulator module is over 1,000 lines.

## Phase 2: rendering correctness

These are defects that put pixels in the wrong place. They come before any new physics, because
new physics on a wrong canvas is wasted work. #901 goes first: until the classic body renderer is
retired, every body fix has to be made twice. #931 lands with #901, so the topographic baselines
regenerate once. #1011 follows, so the one body path also has one projection, built for both of the
topographic renderer's grids. #1012 follows #901, because #901 removes the classic renderer from the
module #1012 splits. The render grid that removes hand-threaded oversampling (#1015) waits for the
typed scene, in Phase 3b.

**Done (PR #1102).** Of the rows not yet started, #893 goes first (operator, 2026-11-21). Its limb
seam paints a dark one-pixel outline wherever a body's edge crosses a pixel, because a partly
covered limb pixel keeps the body's share and drops what lies behind it; that outline is visible
around the haze of the Titan scenes, sharpens every occluding limb a limb technique fits, and
loosened two mutual-event tolerances in the disc refinement work (#1053). It follows #890, whose
coverage of a body too large for the frame the seam fix shares.

**Done (PR #1222).** With #893 done and #892, #894, and #875 under way in their own PRs, the next
row not yet started was #842 with #646: no check compared where a simulated limb's brightness
gradient peaks with a real limb, and the limb-bias harness measured a simulated ridge half a pixel
from the deployed one. This phase's exit asks for that check, and the realism match now makes it.
The open row is #1398. #1606 and #1534 are done (PRs #1626, #1707, and #1715), #1504 and #1461 are done (PRs #1603 and #1515), and #1182, which holds the speed targets of #1127, is in the Deferred section (Other).
#1163, #1094, and #1115 are done. The two realism limb-comparison rows #1283 and #1284
and the row that affects no current scene (#1057) are deferred and are in the Deferred section.

| Issue | Subject |
|---|---|
| #901 | **Done (PR #1069).** One renderer, `bodies/ellipsoid.py`, now draws every ellipsoid; the classic path and the path choice are gone. A setting at an effectively zero value renders the smooth body: a relief of 1e-9 of the radius now changes no pixel by more than 1.2e-8 of peak, where it changed 628 pixels by up to 1%. A small body with relief at oversample 4 matches an 8x finer render as closely as a smooth one. Classic and topographic body renderers disagree; retire the classic path (part of #915) |
| #1011 | **Done (PR #1071).** The image-side renderer builds its working and detector grids with the shared `project_ellipsoid`, and the navigator's predicted body is the shared `render_lambert_ellipsoid`; the renderer's private grid copy is gone. The predicted body is bit-identical. An image-side render can move only when a coordinate of the body center, scaled to the grid (times the anti-aliasing factor on the working grid, divided by the oversample on the detector grid), is below 0.25 px. There the two copies rounded the centered coordinates differently by one unit in the last place. The largest move measured was 1.2e-14 of peak. The navigator-side predicted-body module is gone, since its one function only called the two shared helpers, and the predicted-ring module and function are now `predicted_ring` and `create_predicted_ring_feature`. The topographic body renderer projects through its own copy of the ellipsoid projection, while the navigator predicts through the shared one |
| #1012 | **Done (PR #1073).** Crater carving and body placement have their own modules, the body modules import one another only at the top of a file and never upward, and each render cache has a public clearer. One function, `body_identity_seed`, seeds every body, each caller hashing the key it hashed before, and no scene render moves. The body renderer modules import each other through hidden cycles, and the body identity seed is written out in several places |
| #931 | **Done (PR #1069).** Every ellipsoid is shaded on its working grid. The relief tilt is interpolated from the detector grid by a cubic spline, except in a limb band, along the relief's day-night edge, and wherever its cast shadows fall, and the crater slopes bilinearly; textures and transits are drawn on the working grid. Against working-grid shading the light of 14 test bodies with 2% relief at a 12-degree correlation length lands within 0.0015 px, and that of a 150 px body with 3% to 5% relief at 5 degrees within 0.0007 px. That holds while the relief's correlation length spans at least about 5 detector pixels; finer relief lands up to 0.011 px off at 1.5 to 4 pixels and 0.023 px at 1 pixel (#1068). Coarse shading had moved it up to 0.026 px on cratered and 0.008 px on textured bodies. Three regression baselines moved toward their planted offsets. Coarse-grid shading shifts relief, textured, and cratered bodies at oversample above 1 (smooth bodies fixed by #916); lands with #901 |
| #1013 | **Done (PR #1075).** The oversampling choice asks the optics stage whether the scene has a PSF, through `effective_psf`, the function the optics stage takes its kernel from, so a generic-camera scene with instrument defaults renders at oversample 1; no committed scene or render moves, since every committed scene with instrument defaults uses a camera with a kernel. A scene with instrument defaults oversamples 4x even when its camera has no PSF |
| #1014 | **Done (PR #1078).** One navigator-side module, `nav_model/simulated/predicted_body.py`, draws every predicted body for the body and haze models, so the haze model predicts a mesh occluder as its mesh, puts a body that states no center at the frame center, and boxes each sibling by its predicted silhouette on the extended frame, rotation included; no committed scene has a Titan beside another body, so no render or baseline moves. The simulated Titan model predicts a mesh occluder as an ellipsoid, and at pixel (0, 0) when no center is given |
| #890 | **Done (PR #1081).** A body, relief, or halo that reaches past the frame from the frame center is drawn on a canvas past the frame edge and moved into place as before (the interpolated move stays, per the #984 ruling), so it matches the unclipped body exactly at whole-pixel positions and in light and light center at fractional ones; only the three Titan halo scenes moved, gaining the halo light the move had left out of a one- to two-pixel strip at the frame edge. A body larger than half the frame and off center is clipped or vanishes |
| #825, #644 | **Done (PR #1086).** Per the 2026-11-20 ruling, a planted roll turns everything in view about the frame center in the sense the navigator's rotation fits report, where before the ellipsoid outline turned the wrong way and the mesh pose, lit side, craters, smear, companions, sky, and stray-light ramp not at all; the camera's PSF, distortion, ghosts, and radial stray light stay put. No committed scene or sweep step moved, since the only rolled ones are star fields that carry none of these. A planted roll turns ellipsoids the wrong way, mesh bodies and the lit side not at all, and leaves smear, companions, and sky unturned; #644 also asks for a ruling on what a roll turns |
| #1157 | **Done (PR #1159).** A planted roll now turns the scene about the boresight, the frame center after the planted offset, which moved every star of `planted_rotation_star_field` by 0.037 px and its fused error from 4.984 to 4.972 px, and every star of the six `star_rotation` sweep steps (the only other frames that plant both) by 2 * abs(d) * sin(theta / 2), about 0.014 to 0.054 px. Turn a planted roll about the boresight, after the offset |
| #891, #873 | **Done (PR #1093).** A pixel that a ring boundary crosses is split at the boundary and each piece is lit at its own optical depth; a lone edge lands within 0.002 px of its authored radius at every optical depth, pixel phase, oversampling, and view tested (it was off by up to 0.67 px). A pixel across a ramp is integrated in closed form. The rank-1 scene's remaining 0.46 px miss comes from the navigator's pixel-centered edge vertices along its grid-aligned edges. Ring-edge anti-aliasing on optical depth shifts lone edges up to 0.7 px; a rank-1 ring scene misses its planted shift by 0.52 px |
| #893 | **Done (PR #1102).** Each body now goes over what lies behind it by how much of each pixel it covers, and dims starlight by the same fraction, so the dark one-pixel outline at limbs over a farther body, a ring, a haze glow, or the sky is gone (seven scenes moved; `mutual_deep` and `titan_crescent_horns` now hold known errors from #1050); `rotation_tilt` is replaced by `sub_observer_lat_deg`, a true rotation of the ellipsoid that the image, the haze, and the navigator's predicted body share, so a sphere keeps its outline and bands curve, with no committed scene moving. Limb seam, coverage-blind star extinction, and `rotation_tilt` stretch |
| #84 | **Done (PR #1098).** Confirmed with no code change on a planet circled by an inclined ring, against the closed form: the near arm dims the disc by exp(-tau/mu) and adds its own light, a cleared gap and a faint ring show the disc through, and the far arm is hidden where the disc covers it and shows beside it; no committed scene puts a ring in front of a body. Simulated rings were copied in place, so ring edges overwrote brighter objects behind them and gaps erased what lay in them. The ring system has composited by optical depth since PR #313, so a gap or a faint ring shows what lies behind it; confirm on a ring-over-body scene and close |
| #892 | **Done (PR #1105).** PSF and smear zero-pad the frame: darkened edges, no light from outside it |
| #894 | **Done (PR #1104).** Night sides render black in the image and in the simulated template (the production template keeps a 0.05 pedestal there, tracked in #1106), the predicted silhouette comes from the outline, brightness above 1 reaches the detector uncapped (Minnaert capped at 2), and the simulated limb is the lit outline by production's mean-incidence rule, which also closes #1056; 40 scene renders and 40 baselines moved, the low-phase limb mis-lock vanished with the night glow, the Titan crescents' known error went from 5.74 to 1.84 px on a haze #1101 finds four times too bright, and the #790 lock persists (mesh seed 10 still ends 12.8 px off on 24 of 25 draws, now at 0.89 confidence). Current state after #1053 and #1101: the Titan crescents' known error is 10.19 px, the disc correlation locked on the ring of light at medium tier, and mesh seed 10 is conflicted (body_shape_lock_suspect) on 25 of 25 draws, 13.62-13.76 px off at confidence 0.27, so the veto declines it. Night-side 1% floor and clipped photometric laws |
| #875, #1068 | **Done (PR #1107).** Each pixel of a relief body reads the terrain where its line of sight first meets the relief surface, ridge tops a quarter-cell step could pass over included, so the share of the disc read more than half a correlation length from the point shown drops from 9% to none at 5% relief and 15 degrees and from 63% to 0.008% at 2 degrees, and no normal is mirrored; cells where the point seen jumps behind a ridge or stretches across an edge-on slope are shaded on the working grid, and relief finer than 5 detector pixels is shaded wholly there, so the light lands within 0.00142 px of whole-working-grid shading on the bodies measured. The relief regression scene's fused error moved from 0.840-0.847 px to 0.878 px, where the disc correlation stops at the edge of its window (#791), and its blob band from 2.35-2.64 px to 1.79-1.85 px; the RMS cap, a scene-format limit, rises from 0.05 to 0.1, where the surface stays about half the radius out from the center; the guide's outline accuracy is corrected to 7e-4 on 99.9% of the azimuths at 5% relief, 2e-3 at worst. A body seen from a sub-observer latitude is read the same way, about its turned line of sight. Current state after #1053: the relief scene's fused error is 0.882-0.900 px, and the disc correlation no longer stops at the edge of its window; its answer is the high-pass surface's own maximum, pulled by the relief the smooth template lacks. The blob band, 1.79-1.85 px, is unchanged. Relief reads disc terrain at the smooth sphere's direction; fine limb relief is interpolated from too coarse a grid |
| #842, #646 | **Done (PR #1222).** The realism match measures each limb's gradient peak against the silhouette, pairs each real limb with its matched twin, leaves out real discs clipped at the camera's full scale (3 NAC frames, found from their raw products), and judges every bin with at least 3 real limbs against its own scatter; the real silhouettes of the mid-sized moons take the IAU radii (pck00010/11, Thomas 2010; operator 2026-11-25; real navigation keeps the Cassini PCK's, #1216). A body key, `normal_albedo`, sets each body's brightness (the body half of #895), and each matched body takes its real disc's. The match also measures how the brightness falls across each disc (Minnaert's exponent) and, in a photometric-law study over every resolved moon of the cohort whatever the frame's class (27 discs on 23 Cassini frames, 1.5 to 136 deg; 93 moons in view left out with their reasons, including the irregular moons and those whose shape is not known, which a spherical twin cannot match), renders a twin of each disc under every law, every twin of a disc and the real disc fitted over the same pixels (the pixels all of its twins keep below the camera's ceiling, then the twins over the pixels the real disc's robust fit keeps, so a marking it drops leaves every twin's fit too; a disc without a normal albedo under every law is left out). McEwen's lunar-Lambert blend matches the real discs' fitted blends (rms 0.15, mean under 0.001), and the default's twins miss the real exponents by a median 0.031 below 60 deg and 0.054 at 60-120 deg, against 0.132/0.223 for Lommel-Seeliger and 0.332/0.119 for Lambert; Minnaert with the real discs' own exponent trend does not separate from it. So the scene default is lunar-Lambert (operator 2026-11-25), and the study records the default's disc profile in each judged bin against that bin's band (2 standard errors of the paired twin-less-real differences: -0.017 against 0.023 and +0.040 against 0.046, both within) and whether any law that separates from it agrees better. Iapetus is measured over a 40 deg cap inside each terrain: its dark terrain follows the default (exponent 0.85, the twin 0.04 off), and its bright terrain at 81 deg falls more steeply than every twin (1.10; Lambert 0.09 off, the default 0.21); the two discs above 120 deg fall more gently than the default (Lambert there; 0.85 and 0.81 over the pixels their twins count, against 0.98 and 0.97); each on too few frames for a verdict, and only Saturnian moons on Cassini frames back the study (#1231; which cameras' frames enter it is in each instrument's developer-guide chapter). Against main, 33 catalog scenes render differently, 31 of them through the default law and `crescent_stars` and `vgiss_1_wac_saturn` through their real-frame brightness alone (the Titan scenes, under the opaque haze of #1101, and the other scenes above about 104 deg, where the blend is 0, render as on main), and so do the 32 steps of the limb offset sweeps; the navigator's Lambert template biases its body techniques on lunar-Lambert bodies (#1110), and those truth checks are held to known-error bands: 7 new KNOWN_ERRORS rows and 13 scenes newly in expected blocks. Guard scenes take their brightness from real frames through `normal_albedo`, and none saturates on the disc; the lossy moon's compression step is 64 DN, whose block-edge contrast (1.12-1.27) sits at the three real lossy Rhea frames' mean of 1.22. The limb statistics read each vertex along its direction from the body's center (the navigator's normals step by 45 deg), light each matched body from its real body's direction, leave out every real limb vertex and rise-width track that touches another body (in front or behind, lit or not), the planet, the main rings in front of the body or beside it, or the shadow over the body, measure each matched limb over the directions whose peaks the real limb's fit kept and its widths over the real widths' directions, refuse a real limb whose kept arc ties the offset to the translation above 0.97 (about 135 deg of an evenly sampled arc) or whose offset sigma exceeds 0.2 px (the Dione limb in front of Rhea in N1487595731, left with 38 vertices on 41 deg, at 0.40 px), and take widths only from the body the matched frame renders; the albedo leaves out hidden pixels. The realism record is regenerated (made at a36bcdc0): in the 60-120 deg, 100-400 px limb bin the real median is +0.091 px and the matched +0.086 px, 0.005 px apart within the 0.10 px floor band, and every law's twins in the law study lie within that band (the default +0.098 px); the below-60 deg, over-400 px bin lies outside its 0.58 px band (real +0.83 px, matched +0.01 px), carried by two Enceladus limbs 0.83 and 1.17 px outside their shape model's silhouette,; both judged disc bins lie within their bands; the matched NAC limbs' rise width is 2.25 px against 2.62 real (W1/IQR 0.61) and the WAC's 2.97 against 3.24 (0.77). **The realism match now runs on demand (operator, 2026-11-28):** it and its helpers moved from the test tree and `src/` to `util/sim_realism/`, the tests that read its record and bands left CI, and the photometric-law study stays there to be run for other bodies. #646 was folded into #843 (operator 2026-11-22). Simulated limbs are not checked for where the brightness gradient peaks; the limb-bias harness measures a simulated ridge half a pixel from the deployed one |
| #1163 | **Done (PR #1380); the small-moon and high-phase NAC limbs moved to #1397 (operator 2026-11-30).** The whole move is #1104: the realism match at 87bd9d68 and at #1104's commit gives NAC 2.539 then 2.192 px and WAC 3.442 then 2.752 px, and nothing after it moves the widths. #1104 was right: at 87bd9d68 every NAC stratum measured 2.36 to 2.61 px simulated against 1.71 to 3.09 px real, so the pooled match came from the brightness cap and the night-side glow. What the twins lack is limb roughness: smooth twins of moons at 7 to 17 km per pixel match the real widths (2.06 to 2.20 against 2.04 to 2.12 px), so the PSF and the sampling are right, while moons at 0.6 to 1.8 km per pixel measure 0.3 to 0.9 px narrower, and Enceladus's three frames at 0.58 to 0.78 km per pixel each need one roughness of about 0.53 km. A new ellipsoid key, `limb_roughness_rms`, averages the body over its outline heights, and (operator 2026-11-30) every ellipsoid body named for a body with a published limb roughness takes it by default: Mimas, Enceladus, Tethys, Dione, Rhea, Iapetus (Thomas et al. 2007), Pluto and Charon (Nimmo et al. 2017), from the navigator's body-shape table (`config_140`, entries whose `ellipsoid_rms_residual_basis` is `limb_fit`, converted with each entry's mean radius; operator decision 2026-11-30, the simulator keeps no table of its own; Phoebe is a limb fit but a mesh and takes none); the twins read the same table. The values first fitted to the cohort's widths (Enceladus 0.0021, Mimas 0.0026, Tethys 0.0017, Dione 0.0009, Rhea 0.0011) are 0.70 to 1.20 times the published ones and stay only as a cross-check. Measured over the 22 NAC and 1 WAC body frames with the realism extraction, published values: NAC co-populated W1/IQR 0.63 to 0.31 (median 2.24 to 2.47 against 2.60 real), WAC 0.77 to 0.52 (2.97 to 3.33 against 3.24), every resolved-moon frame within 0.4 px. 25 catalog scenes naming those moons and 15 sweeps on them moved; their renders and baselines are regenerated, with no status or rank change. Still open: the NAC's 50-90 px moons at low phase in the ring frames (2.33 to 3.50 px real against 1.79 to 2.55) and the two limbs above 120 deg, which the roughness can't reach; the realism record is not yet regenerated. **Affects every calibrated Cassini realism row; found when the realism record was regenerated on current render code.** Simulated limbs now measure narrower than real on both calibrated cameras: NAC 2.19 px against 2.54 real (2.54 at 87bd9d68, W1/IQR 0.12 to 0.54), WAC 2.75 against 3.24 (W1/IQR 0.57 to 1.26). The bisect over the body render PRs merged since 87bd9d68 is done and found #1104, as the first sentences of this row record. |
| #1409 | **Done (PR #1424).** **#1408 (the navigator reading the observation's configuration) is closed.** A scene may define a brand-new body with body-shape attributes (for example a very rough test body). The simulator adds a `body_shape` entry under that body's upper-case name to the navigator's configuration for that run, passing only `ellipsoid_rms_residual_km`, `crater_scale_km`, `albedo_variation`, and `shape_class_hint`, with basis `estimate` and never `radii_km`, `spice_orbital_residual_km`, or `min_blob_diameter_px`, so the navigator's body-shape lookup sees it as it sees a cataloged entry. Needs typed scene keys that refuse null and unknown keys, and a test with a made-up very rough body |
| #1412 | **Done (PR #1421).** Simulated navigation results no longer depend on scenes run earlier in the same process; a late import of the tests now raises. Run order must not change a result |
| #1416 | **Done (PR #1420).** The baseline updater writes only the baselines that moved beyond their tolerance. A rewrite of files that moved only within tolerance hid the real changes in a diff |
| #1417 | **Done (PR #1420).** Each scene's `expected` block holds its per-technique bands. The truth bands live in the scene file beside the scene |
| #1418 | **Done (PR #1422).** Scenes that sit next to a threshold are held to "never confidently wrong" instead of to one draw's outcome. A scene near a threshold pinned the outcome of a single draw |
| #1414 | **Done (PR #1438).** A scene's truth row names its outlier draws and measures its band over the others, so one outlier no longer widens the band for every draw. One outlier draw widens a scene's known-error band for every draw. Find a band rule that one outlier cannot widen |
| #1437 | **Done (PR #1465).** The loss-adversarial tolerance is re-measured over the 24 standard draws and holds on every one. A simulator truth tolerance does not hold on 10 of its 24 draws: the fused tolerance of `star_field_structured_loss_adversarial`. Re-measure the tolerance over the draws |
| #1461 | **Done (PR #1515).** The simulated body model gives its disc feature a per-pixel coverage and trims its template only where nearer bodies cover the whole pixel, the simulator half of #1099 (overlapping templates combined by coverage). With the navigator half alone, overlapping simulated bodies paint a dark outline in the navigator's combined template; emulated, the mutual-occlusion scenes' u error falls to within 0.02 px. |
| #1100 | **Done (PR #1141).** The cast-shadow march starts where each pixel's line of sight crosses the surface and counts only terrain between that point and the Sun, ground right at the point that turns from the Sun is shadowed though the smoothed normal faces it, a pixel whose normal faces away is marked shadowed so craters cannot light it, and a normal leaning away is laid just in front of the sky plane; against a brute-force truth on 18 bodies at phases 0 to 150 the renderer darkens no pixel at phase 0 (main 48), lights none of the pixels whose ground turns from the Sun (main 364), shadows none the truth leaves lit (main 3), and misses 19 of the 24,245 cast-shadowed sunward pixels (main 21), and the line-of-sight reading of #1107 had already cut the black pixels of an 80 px disc at 2% relief from 344 to none; against main, `relief_psf_stray_light` darkens 12 pixels by one display level and none of its 16 blob answers moves by more than 0.00002 px, and the two relief gallery images darken where ground turns from the Sun (388 pixels by up to 10 levels and 124 by up to 2). Relief terrain hidden from both the Sun and the camera is drawn as black shadow inside the lit disc, because the cast-shadow march has no visibility test; at phase 0 a 2% relief body has 344 black pixels on an 80 px sphere |
| #1101 | **Done (PR #1137).** The haze source carries the factor of 1/4, the haze reflects as a finite column by Hapke's isotropic multiple-scattering approximation with the surface seen through the column's direct transmission, and Titan's haze is a body property (`haze_model: titan`) that depends on wavelength: the DISR optical-depth power law, the albedo above 144 km, and two-term Henyey-Greenstein fits to the DISR phase functions from 430 to 1078 nm, averaged over the scene filter's solar-weighted passband from the new Cassini passband tables. The haze hides the surface, and a line of sight past the limb sees the far half of the tangent column through the near half, so a haze thick along the grazing path hides the solid limb (a line-of-sight integration agrees to 0.4%); against seven real Cassini Titan frames in their own filters the disc is 16 to 44% darker and the forward ring 1.5 to 3.0 times fainter, and against Monte Carlo the multiple scattering runs about 22% low (#1191). The Titan scenes are exposed so the haze peak fills the 12-bit range as on real frames at similar phase (3.6 s at 155 deg, 7.3 and 7.5 s near 60 deg) and carry the camera's 12 e- read noise in place of 4 DN, which ends the draw-to-draw flips: on 16 distinct draws each, `titan_haze_limb` went from a medium success 0.03 px off to a medium success 7.35 to 7.55 px off at 6 to 7 sigma (#1190), the crescents from a low-tier 2.87 px to a medium-tier 10.19 px on every draw, the disc correlation locking on the ring of light (#1050), `titan_haze` from 0.04-0.06 to 0.49-0.54 px, and the generic-haze `haze_limb_base` from 0.030 to 1.0 px; the haze sweep checks were re-derived. The haze albedo sweep walks the haze's brightness on a body whose surface is black, so the navigator sees only the haze's own edge: up to albedo 0.3 no draw comes within 1 px (the frame fails or locks 41 to 59 px off), and at albedo 0.6 every draw lands 0.25 to 0.44 px off. Haze over a flattened body takes its emission angle from the surface normal. The simulated haze is about four times too bright: its single-scattering source lacks the factor of 1/4 |
| #1193 | **Done (PR #1410).** **Affects the `util/` Titan truth and calibration campaigns; no committed scene.** Their scene generators give Titan a generic thin haze through which the surface shows, in place of Titan's published haze; they now draw Titan's haze, as the Titan scenes do |
| #1196 | **Done (PR #1405).** **Affected the draw counts of every scene whose only random content is the detector noise.** The truth procedure's noise draws repeated its random draws there, so such a scene was measured on 16 distinct draws, not 24. The noise seeds are now 2101 to 2808, and 31 bands, tolerances, and expected blocks that the new draws extend were re-measured |
| #1201 | **Done.** **Affected the 59 scenes that carried it.** Simulator scenes overrode read noise to 4 DN, 4 to 6 times the 0.7 to 1.1 DN of sky noise on real 12-bit Cassini frames; the Titan scenes take the camera's own. `artifacts.instrument_defaults` now also takes a list of groups (`optics`, `noise`, `cosmic_rays`, `detector_artifacts`), and the 57 narrow angle scenes that render without the camera's whole chain turn on only `noise`, so they take the camera's 12 e- read noise (0.4 DN at 30 e-/DN), shot noise, and dark current from the catalog. `saturated_star`, which renders with the whole chain, drops the override, and the two `noise_sweep` steps keep 4 and 20 DN as the setting under study. Their skies now measure 0.48 to 0.57 DN. All 58 moved scenes were re-measured on 24 draws: the star scenes' errors fell to 0.001 to 0.024 px, `double_star`'s from 0.39 to 0.05 px, and `orbit_error_ringlet` now locks onto the other side of its annulus, 3.13 px off at 1.25 sigma; under a read noise alone the blob landed 3.64 px off on one draw of `planted_offset_blob_mesh_crescent` (#1365), which the noise group's draws no longer show |
| #1106 | **Done.** The simulated body template carries the production template's 0.05 pedestal on the silhouette, as the production model does, and 0.01 where no pixel is lit. 57 of the 94 baselines moved, none by more than 0.164 px. Two scenes (`planted_offset_blob_crescent` and `planted_offset_blob_crescent_displaced`) now fail, because the navigator's lit-weighted centroid reads the pedestal, which is #1382; they are held as known failures until #1382 lands. The two Titan crescent scenes (`titan_crescent_horns` and `titan_crescent_horns_noiseless`) still succeed, as the multiple-scattering haze lets the disc correlation carry them, though the pedestal still sets their blob's answer. The known-error bands that moved were re-measured |
| #1077 | **Done (PR #1129).** The overflow and visible-arc canvases now reach as far as the mesh's farthest projected vertex, and the overflow shortcut uses the same reach. **Affects no current scene.** The simulated body model's overflow and visible-arc fractions draw a mesh body on a canvas of half again its longest semi-axis, which a very lumpy mesh reaches past, and the overflow check can report 0 for it without drawing; the tilted-ellipsoid case is fixed by #893, whose true tilt keeps every ellipsoid inside that canvas |
| #1076 | **Done (PR #1128).** The simulated Titan model and the simulated body model now draw a nearer moon on the extended frame, so its part in the margins hides the envelope and the body as the rest of it does; no committed scene puts a moon at the frame edge, so no render moved. |
| #1080 | **Done (PR #1130).** The mesh renderer now measures faces and pixel centers from the body's own position on the pixel grid, so a mesh body draws the same pixels on a canvas of any size; no committed scene, sweep step, or population scene moved. A mesh body with the default pose draws up to 3% of peak differently near its outline on frames of different size |
| #1084 | **Done (PR #1140).** The sky field now turns about the boresight with every other object, moved after the roll by the planted offset turned by the roll, drawing the same stars and keeping each by where it lands. **Affects 10 current frames, but only which random clutter stars they show, not their statistics.** The sky field turns with a planted roll but does not move with the planted offset: in the 10 committed frames with a sky field, every sky star sits 1.55 px from where it belongs |
| #1504 | **Done (PR #1603).** **Affects the camera_roll scenes.** Under the production limb and disc rule (#1209) Hyperion in roll_disc gets no limb or disc, so the scene is blob-only and the twist goes unmeasured; keep that frame under a name that says so and recreate roll_disc on a body that gets a disc |
| #1068 | **Done (PR #1107), with #875.** **Affects no current scene.** Fine limb relief (a correlation length under about 5 detector pixels) is interpolated from too coarse a grid, moving the light up to 0.023 px; the fix is shading it wholly on the working grid |
| #1094 | **Done (PR #1392; operator approved the recommendation).** **A wave pixel takes only the cells its bend needs, which halves the issue's case (63 s to 29 s) and brings gentler waves to a few seconds; the 1e-5 tolerance stays, and reaching a few times the no-wave time on this steep wave would need a looser tolerance (about 14 s at 1e-4), which was not taken. No follow-up issue.** **Affects no current scene.** A ring ramp under a density wave renders about 35 times slower than without it (69 s against 1.9 s for a 300 px ramp at 1,024 px and oversample 4), because every band pixel takes the 32-cell curved path |
| #1115 | **Done.** **Affects no current scene.** The outline of a relief body seen at a latitude is rebuilt on every render (5.9 s at a 1-degree correlation length); cache it by view |
| #1127 | **Done (PR #1179); the 2 s and 20 s targets moved to #1182.** Relief bodies render bit for bit as before, 2.2 to 3.0 times faster on one core (the 150 px 5% body 18.8 s to 7.5 s, the 280 px fine-relief body 195 s to 66 s, the render-budget body 4.9 s to 3.7 s); the 2 s and 20 s targets wait on compiling the walk and the march with numba (#1182). **Affects the relief scene and every relief sweep by render time only.** A body with relief takes far too long to render (17 s for a 150 px rough body, over 3 minutes for fine relief) |
| #1056 | **Done (PR #1104).** Lit-only simulated limb |
| #1538 | **Closed (superseded by #1607).** Draw the visible-arc silhouette at the body's sub-pixel center |
| #1606 | **Done (PR #1626).** One plate scale per frame, and kilometers per pixel from the range; part 1 of #1534. |
| #1534 | **Done (PRs #1707 and #1715).** Bodies and rings in kilometers, with every pixel size derived from the camera; part 1 was #1606 (PR #1626), and part 2 stated sizes in kilometers and removed pixel sizes |
| #1398 | **Open, in progress (Priority 3 Important); started 2026-12-31 (the scene Sun is merged, PRs #1544 and #1550).** **Affects every simulated moon near a giant planet; the four crescent scenes cannot test a navigator that predicts night-side light until it lands (operator 2026-11-30).** Simulated night sides are black everywhere, where real ones facing a planet are lit by planetshine (a few percent of the dayside for the inner Saturnian moons). Draw it from the scene geometry for every system, zero on the far hemisphere and in shadow, with cited planet albedos |

**Exit:** a frame-filling planet renders at its true position with light from beyond the frame
edge; a rolled scene behaves as the ruling on #644 decides; a lone ring edge lands within 0.05 px
of its authored radius; the simulated limb's gradient peak is checked against real limbs; every
moved baseline is explained. One ellipsoid projection serves both sides, one function seeds every
body, and no body module imports another inside a function.

## Phase 2a: settle the scene format

Phase 2b writes realistic guard scenes, and Phase 3 repairs the calibration generator, which writes
scenes too. The changes that move or remove scene keys land first, so those scenes are written
once, in the format that stays. The same changes build the shared schema core that the typed scene
(Phase 3b) uses. Renders move here only where an issue says so, and each moved baseline is
explained.

The navigator config work resumed on 2026-11-23 (operator) and is tracked in
`PROGRAM_PLAN.md`: the camera blocks (#1029, closed), and every other section with the deletion of the
keys nothing reads (#1032, closed). The operator ruled on 2026-11-23 that the navigator config will
refuse null keys, as scenes do. No issue in this plan changes navigator code; #1023 edits the
navigator's config files only to delete the camera-block keys nothing reads.

| Issue | Subject | Why now |
|---|---|---|
| #988, #986, #987, #990 | **Done (PR #1116): the validator refuses a null anywhere in a scene with its key path, and each nav_override value passes the check of the body key it replaces.** Refuse null keys in simulated scenes (operator ruling, 2026-11-15); a null noise value crashes the renderer; values inside `nav_override` are not validated | The typed scene needs "unset" to mean absent, never null. A null inside `nav_override` is refused like any other. |
| #1021 | **Done (PR #1109).** The core is the `spindoctor/schema/` package: schemas are frozen dataclasses that pydantic parses, each problem is one line naming the file and key path, and a layer merge applies the REMOVE and REFUSE null policies. One typed schema core for configuration and scene files: plain frozen dataclasses parsed by pydantic (operator decision, 2026-11-16), and one layered YAML merge with a null policy per family | Every later typing step builds on it. Its first consumer is the instrument catalog (#1022). It changes nothing in the navigator config. |
| #1022 | **Done (PR #1114).** Catalog entries are typed frozen dataclasses parsed through the core, with their cross-checks as `__post_init__` rules, and each artifact mode's parameters are annotated types checked by one parse for scenes and catalog entries alike; every committed render reproduces unchanged. The instrument catalog and the artifact-mode parameters, parsed through the core | Typed detector fields, which the scene's noise and detector blocks reuse. One mode-parameter interpreter, not two. |
| #1017 | **Done (PR #1124).** Banding, hot pixels, and the readout dark are one effect each, set by one artifact mode; dark current stays a separate effect in the noise block, shutter shading becomes a mode of its own, bias structure, bloom, and quantization each keep one setting, and the detector modules are grouped by physics. No committed scene, sweep, or baseline moves. Under `instrument_defaults` Galileo's bands turn vertical and Voyager's take a new phase, and LORRI's banding is drawn as published (random row striping within 1 DN plus a damped amplifier ringing from the first column), which moves the realism match's Galileo, Voyager, and LORRI statistics; the realism record and LORRI's regression bands are regenerated. Detector effects modeled twice, once in the noise block and once as an artifact mode | Removes or merges scene keys. |
| #1023 | **Done (PR #1138, with #1139).** The instrument entries are the only image-side source of detector physics, a scene's `detector` block sets the ceiling, well, bias, signal scale, and loss rate, the `noise` block holds only noise, the renderer reads the navigator config only for the marker and a scene's matched PSF, and the camera-block keys nothing reads are deleted; no committed render moves. Image-side detector physics comes from two configuration trees, and the noise block holds keys that are not noise | Moves scene keys, and lets a scene plant a mismatch between the true and believed saturation ceilings. It also deletes the camera-block keys nothing reads, the image-side keys it stops reading among them. |
| #1029 | **Done (PR #1242, 2026-11-27); carried by the navigator config work in `PROGRAM_PLAN.md`.** Type the navigator camera blocks through the schema core | The simulated-camera block (#1237) and the scene's `instrument_config` overlay take their field types from these blocks. |
| #1072 | **Done (PR #1111).** The key, the control, and the fallback seeds are gone, the body renderers require the scene's seed, and the simulator integration tier passes with no committed render or baseline moved. **Affects no current scene.** A body's own `seed` key, and the editor's "Crater seed" control, never change a scene render; remove them and the fallback seeds behind them. A body renderer called directly without a scene seed, as some tests and tools do, then needs a seed passed in, and those direct renders change | Removes a scene key and an editor control before the typed scene declares every key. |

Order (all done): #988 and #1021 first, then #1022, #1017, and #1023, one at a time; #806's naming part (in the
Deferred section) and #1072 landed as they were ready.

Decisions needed before the work starts, asked one at a time: for #1017, whether each pair (banding,
dark signal, hot pixels) is one effect or two.

**Exit:** the issues above are closed. No
scene key is renamed or moved after this phase except by an issue that adds new physics. The
simulator's instrument catalog is typed. Image-side detector physics has one source.

## Phase 2b: realistic guard scenes

Once pixels land where they should and the scene format has settled (Phase 2a), write the
validation scenes that YAML can express today, so they guard the churn of Phases 3 and 4. These
are the authorable parts of #904 and the ring-only part of #377:

- every camera the simulator catalogs, at real frame sizes and real offsets, with twist;
  **Done (PR #1154; Voyager in PR #1218, after the four-camera split, #806, PR #1118):**
  the `full_frame_cameras` class holds ten full-frame scenes on the Cassini NAC and WAC (raw
  and calibrated), Galileo SSI (257 and 286 px offsets), and LORRI, each with its camera's
  measured twist unfit, navigated once per run by `test_sim_full_frame_cameras.py`; one of
  them is an expected failure, tied to #785. Four Voyager scenes, one per
  camera at the 1000 px GEOMED size and 32 to 49 px offsets, follow real frames: a
  Voyager 1 NAC moon (0.26 to 0.84 px off, toward the Sun under the default
  lunar-Lambert law, the navigator's #1110), a Voyager 1 WAC Saturn at the real frame's
  scale, ring radii, ring brightness, and limb profile with unmodeled rings, where the disc
  correlation carries the frame at medium tier as on the real frame (0.17 to 0.68 px off;
  the planet is too small for a simulated limb, #1209), a Voyager 2 NAC Pleiades field
  (0.03 to 0.26 px, the star-field fit locking normally as on the real frame), and a
  Voyager 2 WAC Scorpius field whose unfit +0.358 deg twist puts the answer 1.0 to 1.4 px
  off. The same PR sets the Voyager 2 NAC and WAC star zero points from their own star
  frames (8.7e4 and 4.6e3 raw DN/s for V = 0);
- star fields with a body, and rings with a body; **Done (PR #1155).** The `mixed_content` class
  holds stars with a body 1.81 px off its predicted position (fused 0.16-0.26 px off, pulled
  from the stars toward the body), stars with a crescent on a summed 512 px frame (fused
  0.01-0.18 px off, the disc 0.01 px), a moon over a ring sheet, which conflicts because
  RingEdgeNav slides 8.4-9.3 px along the arcs at a 0.1 px sigma (#755), and a distant Saturn
  with its rings on the WAC (fused 0.03-0.10 px off, within 2.6 reported sigmas); a nearer
  planet with rings waits on #896;
- dense ring profiles at real scale and low opening, with only catalog edges navigable and
  unmodeled structure beside them; **Done (PR #1156).** The `dense_rings` class holds five
  full-size NAC scenes (a navigated Keeler-gap profile, the F ring beside the A ring's edge,
  the same rings at an opening of 2.5 degrees, a hidden Maxwell-ringlet eccentricity, a
  saturated B ring), each held to a known-error band (#755 for the Keeler gap and the navigator's #1143 for the
  unfit twist, #1152 for the low opening, #1144 for the hidden eccentricity, where the frame
  conflicts, and #1145 for the saturated edge);
- interleaved defect modes on one frame. **Done (PR #1198).** The `mixed_defects` class holds a
  lossy table NAC moon, a NAC stars-and-moon frame with groups of lost lines down the frame, a
  truncated bottom, and 2 px of smear, a Galileo moon with compression and lost 8-line slices,
  and a raw LORRI moon with frame-transfer smear; their fused answers land 0.13 to 0.49 px off over
  24 distinct draws. The Galileo frame's lost
  slices leave its answer within 0.08 px.

Each scene asserts against its planted truth (#905). Scenes that expose a navigator failure are
committed as expected failures with the issue they reproduce.

The defect modes and camera timings that these guard scenes draw:

| Issue | Subject |
|---|---|
| #1204 | **Done (PR #1221).** `compression_truncated_lines` now models the Cassini lossless compressor (block-adaptive Rice coding of 16-sample blocks of first differences, one uncompressed line's bits per line pair), so the frame's content decides which second lines lose their ends; on the 62 real compression-truncated frames 14,038 cut pairs code to 0.970 to 1.009 of the budget, and simulated twins of ten of them cut the same sections. `downlink_gaps` draws one group plus a negative-binomial number more, sizes from per-camera full-frame and summed-frame tables, clusters placed at uniform positions so every drawn group shows, and partial lines above and below; over 20,000 simulated frames per camera every census statistic the Cassini page quotes lies inside its 90% frame-resampling interval (NAC span quartiles 0.17/0.57/0.84 against 0.14/0.56/0.84, tail rate 0.171 against 0.172); per readout mode the summed NAC frames miss five statistics, and they keep the pooled law because one 2008 sequence holds 145 of their 181 groups. Both modes are offered on the raw Cassini cameras and turned on only by a scene. `coiss_nac_stars_moon_lost_lines` draws its groups with `downlink_gaps` and was re-measured (fused 0.019 to 0.17 px over 24 draws). Before, the simulator could not draw Cassini's compression-truncated lines or lost-line groups of varying size at any start line, and the scene used fixed 7-line groups as the nearest form |
| #1205 | **Done (PR #1212): fitted on 14 raw LORRI frames of Io, Europa, Ganymede, and Callisto at 3 to 16 ms (residuals at most 0.09 ms, side ratios 1.090 to 1.093), the entry now gives the larger transfer time (12.17 ms) to the rows above a source and the smaller (11.15 ms) to the rows below, and states a 0.63 ms extra integration time (0.70 ms with four faint Charon frames added) that every charge the frame collects follows.** LORRI's catalog frame-transfer smear timings are about 10% long and on the wrong sides against lor_0034849319 and the instrument paper; `nhlorri_moon_raw` sets measured timings itself |

**Exit:** the guard set runs in the integration tier, and each scene's result is either a pass
against truth or an expected failure tied to an issue.

## Phase 3: repair what the simulated confidence values were fitted on

Several production confidence values were fitted on one simulated campaign, seed 20260718, whose
generator drew the bodies of four families at half size and fails on four others. Repair the
generator here, so the comparison in Track R has a correct simulated baseline and so Phase 5's
scenes are not built on the same slip.

| Issue | Subject |
|---|---|
| #837 | **Done (PR #1171): the regular moons render as ellipsoids carrying the photometric and surface keys, the irregular moons as meshes carrying only mesh keys, and all eight families generate and validate.** The calibration generator fails on four families |
| #898 | **Done (PR #1171): every catalog body is drawn with semi-axis a equal to its drawn radius, and its rendered width matches twice that radius.** The calibration generator draws catalog bodies at half size |
| #1174 | **Closed, not planned (operator 2026-12-01).** The navigator refits the confidence alphas and floors on real frames (#1361), and the simulator never tunes them. **Affects the refit of BodyTerminatorNav.** At full body size the disc correlation covers the crescent, so the terminator family runs BodyTerminatorNav (a fallback) in about 1 of 30 scenes against 12 of 30 at the old half size; decide before the refit whether the family measures the technique in isolation or changes its geometry |
| #309 | **Closed, not planned (operator 2026-11-30).** The navigator refits the confidence alphas and floors on real frames (#1361), and the simulator never tunes them. The calibration campaign does not run the realism-anchored configuration |
| #793 | **Closed, not planned (operator 2026-11-30), in favor of the navigator's real-frame refit (#1361).** The calibration campaign was fitted on the broken limb-relief and mesh renderers |
| #874 | **Closed, not planned (operator 2026-11-30), in favor of the navigator's real-frame refit (#1361).** Rerun the calibration limb scenes under the simulated overflow limits |
| #341 | **Closed, not planned (operator 2026-12-01).** The navigator refits the confidence alphas and floors on real frames (#1361), and the simulator never tunes them. The campaign's scene mixture is authored, with no data that it matches real frames |

Track R replaces simulation-fitted values with real-anchored ones wherever real anchors exist;
this phase keeps the remaining simulation-fitted values correct until then.

**Exit:** the campaign regenerates on main with bodies at their catalog size and the full
instrument chain on, the refit coefficients are refit by the navigator on real frames (#1361; #793 and #874 were closed as not planned in its favor), and each
move is recorded in `plans/VALIDATION_AND_CALIBRATION_PLAN.md`.

## Phase 3b: restructure the renderer before the physics

Phase 4 adds most of the simulator's remaining physics, and with it many new scene keys and stages.
Under the current structure, each new key is written in up to six places, each new artifact mode
needs its own dispatch, and every stage reads the scene dict with its own defaults. This phase
gives the renderer the shape Phase 4 builds on. It runs alongside Phases 2b and 3, and must be done
before Phase 4 starts. It changes no pixel, except where #1015 finds a hand-scaled key that was
scaled wrongly, and where #1074 stops a scene that asks for oversampling with no PSF from pulling
its stars toward pixel centers (no committed scene does); each such move is explained in its PR.

| Issue | Subject | Why now |
|---|---|---|
| #1024 | **Done (four PRs).** **First of its PRs (PR #1225): the top level and the `optics`, `detector`, `noise`, and `spk_error` blocks are typed, `parse_scene` checks them, the top-level boundary sets are derived from the types, and the documentation build generates the schema reference page for them; the detector and noise keys the catalog also declares take its types, each declared default is a constant the renderer imports or is tied to the renderer by a render test, and no render moved. Second (PR #1286): the `stars` and `bodies` entries are typed, a body's nested blocks and its `nav_override` with them; the typed body replaces the renderer's `BodySpec`, their hand-written checks and key inventories are gone, the body keys gain ranges, no scene module imports the renderer, and no render moved. Third (PR #1344): `parse_body` checks a body as `parse_scene` does (a dict only, and no tuple or other value a scene file cannot hold); the `ring_system` block is typed, its features a tagged union on `kind`, and `rules_ring.py` is gone, its rules on the types; the `sky_counts` and `expected` blocks are typed; the `spk_error` range rule is on the scene type; the per-kind shape-key table is read from the types; and no render moved. Fourth (PR #TBD): the `artifacts` block is typed, each mode's map holding an instance of the mode's parameter type, which the artifact-mode registry builds from the mode's declared parameters, now each with its meaning; the registry is a package of three modules; `rules_artifacts.py`, `UNTYPED_BLOCKS`, the reference page's untyped list, and `rules_common.py`'s artifacts helper are gone, the `count` rule is on the mode's type, and the rules that read the camera's offered modes are with the other camera rules; the schema reference lists every key of every block; and no render moved.** Parse every scene into typed scene dataclasses that are its field table, and make that parse the only validation (3 to 5 PRs, block by block) | Each Phase 4 key is then declared once: type, range, default, boundary class, and editor hint. The boundary is structural: truth types extend idealized types. The scene's `instrument_config` overlay is typed as an all-optional form of the navigator's camera type, importing its field types instead of repeating the camera keys' ranges (#1237), and replaces the simulator's 378-line overlay validator. |
| #1239 | **Done (PR #1225).** The scene validator checks a scene's `gain_state` against the selected readout mode's gain table, the one the renderer reads, not the native table | No cataloged camera was affected: only LORRI's 4x4 mode has its own table, with the same single state. |
| #1237 | **Done (PR #1261).** The simulated-camera block parses with the same camera type as every real camera, the scene's `instrument_config` block is typed from that type's field types and its merged result parses with it, and no render or navigation answer moved. Type the navigator's simulated-camera block (`config_440_sim.yaml`) with the generic camera type that #1029 (closed) defines for the real camera blocks, and build the scene's `instrument_config` overlay type from that type's fields | The navigator types only the real camera blocks; this block is the simulator's. With it typed, the overlay imports the camera keys' ranges instead of repeating them. |
| #1028 | **Done (PR #1381).** `resolve_render_settings` builds one frozen `RenderSettings` record per render, carried on the frame: the oversampling factor, the margin, the PSF, the distortion, the resolved detector parameters with the active detector modes, and the resolved telemetry modes. It is the renderer's only reader of `artifacts.instrument_defaults`; the detector parameters resolve once per render, in functions under 100 lines; the editor asks it for the values it shows; and no render moved. The mode rows' absent-key values still pass the switch to the catalog resolver, which #1020 replaces. Resolve each render's settings once into a `RenderSettings` record on the frame (after #1024) | One place interprets switches such as `instrument_defaults`; the detector parameters resolve once per render. |
| #1027 | **Done (PRs #1425, #1439, and #1467).** Every image-side render stage, down to the detector's vidicon read noise, reads the typed scene, with rendered pixels unchanged. Every render stage reads the typed scene (after #1024 and #1028; a few PRs, by stage) | Deletes about 200 raw scene reads in the image-side stages and the render-time validation backstops. |
| #1015 | **Done (PR #1481, with #1074).** One `RenderGrid` holds the detector size and the oversampling factor, and every renderer reads it in place of the bare factor. Render through a grid object that owns oversampling (after #1028) | Removes the factor from 14 modules before Phase 4 adds pixel-unit keys. |
| #1026 | **Done (PRs #1445 and #1516): the navigator's view of a simulated scene is a set of typed, frozen dataclasses, so a model cannot refer to a truth value, and PR #1516 deleted `scene_value` and the per-object parse functions.** A typed idealized view of the scene for the navigator side (after #1027) | The navigator's simulated models accept only idealized types, checked by mypy. The shared helpers take typed records, and `scene_value` and the per-object parse functions go. |
| #310 | **Done (PR #1434).** The truth attributes are off the observation entirely, so the navigator's view of a simulated image does not contain the planted answer. Move the truth attributes off `ObsSim` into a truth record (after #1026) | Completes the structural boundary. |
| #1025 | **Done (PR #1475).** One shared `ring_feature_layout` serves the image-side renderer and the navigator's predicted-ring renderer, with no pixel moved. One shared per-kind layout for ring features on both sides (after #1026) | #909 and #910 add ring kinds. |
| #1016 | **Done (PR #1440).** Each stage applies its artifact modes in one loop over an applier table in slot order, with every pixel and random stream unchanged. Every artifact mode applied through its registry entry, one loop per stage (after #1017 and #1028, which owns activation) | #906, #919, #935, and #850 add or change modes. |
| #1018 | **Done (PRs #1496 and #1736): the radiance stage is split into named steps over the typed scene and the frame (PR #1496), and the ring renderer into named steps (PR #1736, Phase 4b).** The radiance stage split into named sub-steps (after #1027 and #1028) | #895 and #896 change this stage. |
| #1019 | **Done (PR #1433).** Each render logs its `RenderSettings` (after #1028) | Phase 4's realism work needs to see which values a render used. |
| #1020 | **Done (PRs #1436, #1444, #1447, #1449, #1450, #1451, #1452, and #1454).** Every block of the editor is a panel generated from the typed scene's field table, and one test proves every scene key has an editor control. The simulated-image editor rebuilt from per-block panels generated from the typed scene's field metadata (after #1024 and #1028) | Each Phase 4 key then gets its editor control from its declaration, not from hand wiring that a later rewrite throws away. Closes #902, #947, and #967. |
| #1074 | **Done (PR #1481, with #1015).** A scene with oversampling and no PSF places its stars at their planted positions. **Affects no current scene.** A scene that asks for oversampling with no PSF pulls its stars up to 0.43 px toward pixel centers (with #1015) | #1015 owns how the oversampling factor is chosen. |
| #1453 | **Done (PR #1495).** The body renderer takes the render grid from the canvas and the body spec drops it. Pass the canvas grid to the body render calls, and take it off `EllipsoidBodySpec` (after #1015) | The body spec describes a body; the grid belongs to the frame, and the body code reads only its factor. |
| #1066 | **Done (PR #1217).** **Faster; the development machine's huge-page defrag setting is `defer`.** The renderer builds its large maps in place and in strips, translates bodies without `map_coordinates`, and projects and shades an oversampled body on its box, every render unchanged to the last bit. Medians of five cold renders on the development machine, alternating with main: with `NUMPY_MADVISE_HUGEPAGE=0`, which comes close to the kernel's `defer` huge-page setting, all seven checks pass (1,024-pixel ring 5.0 s against main's 7.2 s, body 5.5 s against 6.7 s, haze 5.4 s against 6.4 s); with huge pages and the host's memory fragmented, the 1,024-pixel haze (8.8 s) and ring (9.6 s) medians exceed their 8 s budgets and the body's sits at it (8.0 s), so those three checks pass on this host only while its memory is unfragmented, until the `defer` setting is applied. **Affects no scene; a test-budget fix.** Two render-time checks exceed their CPU budgets on main (the 1,024-pixel ring and haze body) | The restructuring in this phase must not slow rendering, and a budget check that always fails cannot show it. |
| #1214 | **Done (PR #1241).** **Affects no current scene.** A frame under 10 pixels on a side is refused at validation with a message that gives the key and the size, and the scene editor's size controls stop at the same 10: the distortion margin grows steeply as the frame shrinks (hundreds of thousands of pixels at 1 by 1), so the renderer asked for terabytes | |

Order: #1024, then #1028, then #1027, then #1026. #1015, #1016, #1018, #1019, and #1020 follow in
any order their own dependencies allow; #310 and #1025 follow #1026. #1066 goes first, so the
budgets can guard the rest; #1070 (in the Deferred section) waits on the operator's hold; #1015, which it was to go with, is done.

**Exit:** the issues above are closed. No render module reads the scene dict. The navigator's
simulated models accept only the idealized types, and `ObsSim` holds no truth attribute. Each stage
applies its artifact modes in one loop over the registry. No function in the radiance, atmosphere,
ring, body, or detector-parameter modules is longer than about 100 lines. Every scene key has an
editor control generated from its declaration, or a documented exception. Every committed render
reproduced unchanged through the phase, apart from #1015's and #1074's explained moves.

## Phase 4: physics, in order of how many real frames need it

Phase 4 starts once Phase 3b's exit is met, including the editor (#1020), so each new key gets its
type, validation, default, and editor control from one declaration, and once Phase 2b's guard
scenes are committed, so they guard Phase 4's changes. Its items are ordered by the
share of real frames each
gap affects, from the critique's population counts.

**4a. Radiometry and shadows (every frame with more than one object type):**

| Issue | Subject |
|---|---|
| #895 | **Done (PR #1531); the remaining scenes, the scale, ring albedo, and Voyager moved to #1554.** Stars, bodies, and rings share no radiometric scale. **Carries #925's star-count criterion (operator, 2026-11-18):** the matched NAC star twins should give a star cutout count comparable to the real frames' 25; the 2026-11-17 record gives 9, because simulated NAC stars are about 3.5 mag fainter than real ones at the same catalog magnitude. **The Cassini star part is done (#1294, PR #1314):** the NAC and WAC zero points are measured on real star frames, and simulated NAC stars are drawn 18 times (3.1 mag) brighter than before; the star-count criterion waits on a realism rerun. |
| #1153 | **Done (PR #1252).** Measured on the 1992 Pleiades full frames, the Galileo star zero point is 2.3e8 electrons per second at V 0 (2.07e8 within 4 px at 10K on 118 stars, 1.95e8 at 100K on 62, 0.16 to 0.18 mag rms), up from 4.0e6; the 1990 frames read 1.3 mag fainter (#1211) and summed frames read 1.33 times the DN of full frames, and the navigator's copy of the zero point for simulated frames follows (1.23e6 DN/s at 187 e-/DN), so `gossi_star_field` lands 0.09 to 0.10 px off over 24 draws and `gossi_star_field_short_exposure`, at the real frames' 0.1 s, navigates 0.01 to 0.02 px off, retiring its expected failure. Before, simulated Galileo stars were about 12 times fainter than real ones, so at the real Pleiades frames' 0.1 s the navigator predicted only the V 2.8 star of a simulated field and `gossi_star_field_short_exposure` was held as an expected failure |
| #1213 | **Done (PR #1252).** Measured on unbinned and 4x4 sci frames, the LORRI star zero point is 7.0e8 electrons per second at V 0 (6.8e8 unbinned on 173 stars, 7.2e8 binned on 444, 0.11 and 0.18 mag rms), up from 7.0e7; the navigator's copy follows (3.33e7 DN/s unbinned, 3.61e7 binned), so `nhlorri_star_field` measures all 18 stars and lands 0.41 to 0.42 px off over 24 draws, and `nhlorri_star_field_short_exposure` navigates 0.53 to 0.55 px off, retiring its expected failure. Before, simulated LORRI stars were about 11 times fainter than real ones, and the navigator's simulated-frame copy of the zero point was equally low |
| #1294 | **Done (PR #1314).** Measured on 12-bit clear-filter sky frames of the Saturn tour, the Cassini star zero points are 1.8e8 electrons per second at V 0 for the NAC (1.84e8 on 944 stars from 83 frames, good to 0.014 mag) and 1.9e7 for the WAC (1.90e7 on 1188 stars from 37 frames, good to 0.015 mag), up from 1.0e7 and 2.6e6; the navigator's copies for simulated frames follow (6.00e6 and 6.79e5 DN/s). The idealized NAC star scenes move their stars 3.14 mag fainter to keep the charge they had. `coiss_nac_star_field` and `coiss_nac_stars_moon_lost_lines` now render through their real frames' filters (CL1+IR3, and CL1+UV3 at the real 3.8 s), where the star-field technique returns spurious on every draw (#1146) and the fused answers land 0.008 to 0.26 px (one draw of 16 fails) and 0.025 to 0.29 px off. `stars_body_ephemeris_error` renders through its real frame's P60+GRN, where its default-albedo Dione saturates and the body techniques land 2.3 to 2.6 px off against the planted 1.81 px; the fused answer lands 0.10 to 0.13 px off. The star-field technique now navigates on `crescent_stars`. |
| #1305 | **Done (closed as a duplicate of #1230; fixed by PR #1345).** **Affects the Cassini scenes shorter than about 0.1 s, `coiss_wac_disc` (5 ms) and `coiss_nac_lossy_moon` (0.06 s), whose light renders too bright by the offset's share of the exposure.** The simulator renders Cassini exposures without CISSCAL's shutter offset (2.75 ms on the NAC), which the star zero points were measured net of |
| #1306 | **Done (PRs #1497 and #1498): the PSF kernel takes a wing form per camera, and the NAC takes a power-law wing fitted to 300 real stars with its star zero point raised 3.7%.** **Affected every Cassini NAC star scene slightly: the simulated star holds less of its light outside 4 px than a real one.** On real NAC stars the light within 8 px is 1.06 times the light within 4 px, and within 12 px 1.01 to 1.03 times the light within 8 px; the simulator's kernel gives 1.03 and 1.008 |
| #1489 | **Measurement done (PR #1503): the WAC wing falls as r^-3.59 from 4 to 16 px on 270 real stars. The full-kernel refit on 418 clear-filter stars keeps the Moffat wing for every WAC filter (operator 2026-12-13), because the power law has no interior best fit on those stars; the per-filter comparison is recorded in the Cassini chapter. Closed by PR #1616 (2026-12-13): the refit, the regenerated realism record, and the per-filter table.** **Affects every Cassini WAC star scene slightly, once measured.** Measure the WAC's PSF wing on real stars with #1306's tool and adopt the form supported by its stars (operator 2026-12-03: the wing form is chosen per camera; unmeasured cameras keep their Moffat wing); after the NAC adoption |
| #1316 | **Done (no simulator change).** `keeler_gap_unlit_ansa` renders through its real frame's CL1+IR3. The factor of 22 was not in the simulator: a scene without a filter draws surfaces at its camera's nominal scale (55,000 e-/s per I/F on the NAC), not at the clear throughput, so CL1+IR3 (65,300) draws the ring 1.19 times brighter, not 22 times dimmer. N1863267861's calibrated profile peaks at I/F 0.0995 (median bin 0.0733), and its raw/CALIB pairs give 63,600 e-/s per I/F, 2.6% under the catalog's CL1+IR3 entry, which stays. A ring albedo of 0.90 (was 0.95) draws the measured I/F, and the ring reads 625 DN at the median and 800 at the 95th percentile against the raw frame's 630 and 792. RingEdgeNav now lands 3.316 to 3.633 px off at 27.2 to 38.7 sigma over 16 draws (was 3.338 to 3.532 and 27.1 to 32.8), medium on every draw. Stars in a scene without a filter still take the clear zero point while its surfaces take the nominal scale, which is what made the scene look 22 times too bright through IR3 (#1339). |
| #1339 | **Merged into #895 (operator 2026-12-02).** **Affects every Cassini scene that names no filter and draws both stars and a surface.** Its stars take the clear zero point (1,450,000 e-/s per I/F on the NAC) while its surfaces take the nominal scale (55,000), so the star-to-surface ratio is about 26 times off any real filter; give both one scale, or require a filter on such scenes, and re-measure what moves |
| #1247 | **Done (PR #1514).** **Re-scoped (operator 2026-12-02) to the camera-independent mechanism: a scene color coefficient applied to each star's B-V.** Simulated stars have no color term in the clear filters; redder stars read brighter on real frames |
| #1315 | **Done (PR #1482).** Each Cassini polarizer combination has its own measured throughput, and the copied polarizer scene gets Dione's albedo. A Cassini polarizer folds onto CL1 at full transmission, so stars and unpolarized bodies drawn through one come out about twice too bright; copied bodies also need their albedo |
| #896 | **Done (PR #1519).** No ring-body shadows; the planet's shadow is a fixed wedge |
| #921 | **Done (PR #1446).** The background star-count law is fitted to UCAC4 and checked against real frames. Background star counts 3 to 10 times too sparse; the calibration-star-family step is gone, since the confidence refit is #1361 |
| #899 | **Closed (operator 2026-12-13): done by PR #1480 and the 2026-12-12 realism record.** **Star-limit part done (PR #1480): a simulated frame takes its faintest-usable-star limit from the camera's star photometry at its exposure, filter, readout mode, and gain state. The realism check at the end of the stack remains.** Navigator star limit: 30.0 on calibrated frames, filter ignored on raw ones (the Cassini part here; the Voyager part follows #907, and the Galileo, Voyager, and LORRI limits follow #342). **Carries #925's star-count criterion (operator, 2026-11-18):** the navigator on the NAC star twin N1459552012 should predict a number of stars comparable to the real frame's 4; in the 2026-11-17 record its star-field fit ranks 30, the most it will take. |
| #1559 | **Done (PR #1561).** Voyager wide-angle cameras use the narrow-angle plate scale |
| #1526 | **Done (PR #1551).** Ring thickness for edge-on views; catalog importer follow-ups |
| #1532 | **Done (PRs #1544 and #1550).** Light every body from the scene Sun |
| #1583 | **Done (PR #1585).** Remove the per-body lighting keys (rest of #1532) |
| #1594 | **Done (PR #1597).** Remove the per-body lighting keys |
| #1571 | **Done (PR #1579).** Ring inner edges in saturn_ring_shadow_wac |
| #1567 | **Done (PR #1587).** Integrate ring pixel footprints in two dimensions |
| #1568 | **Done (PR #1578).** Sweep ring thickness on edge-on scenes |
| #1248 | **Done (PR #1254).** Each Voyager entry links to its own camera block of the navigator's `voyager_iss` section (`vgiss_1_nac`, `vgiss_1_wac`, `vgiss_2_nac`, `vgiss_2_wac`), so the entries read each camera's measured values. Stacks on the navigator's split of that section |
| #1258 | **Done (PR #1288).** Fitted to 23 images of 15 bright, unsaturated stars on the 1992 Galileo Pleiades frames at 0.1 s or less (18 of the images at 100K), the Galileo PSF kernel is a 0.36 px core, well measured, with a quarter of the light in a wing at `r0` 2 and `n` 5, where it was the published 0.80 px core. The wing is not determined by these frames and the form misfits them (reduced chi-square 1.21, about 0.27 for a perfect model); drawn like the stars, with their 8-bit rounding, sky, and noise, the kernel measures EE50 0.54 and EE80 1.03 px against the stars' 0.585 and 1.22 px, and no `r0`, `n` in the grid reaches the stars' EE80. The 10K wing rests on 9 stars and is not confirmed, and stars on the sequence smear 0.7 to 2 px at 0.2 s and 1 to 10 px at 0.8 s (#1278). `gossi_star_field` lands 0.03 to 0.04 px off over 24 draws (was 0.09 to 0.10), `gossi_star_field_short_exposure` 0.03 to 0.04 px (was 0.01 to 0.02), and the two disc scenes move by less than 0.01 px. The Galileo PSF kernel was never checked against real stars |
| #1259 | **Done (PR #1323).** Fitted to each camera's own stars on the RAW frames, ahead of the archive's despike, and carried to GEOMED pixels with the archive's resample blur folded in, the Voyager 2 narrow angle kernel is a 0.946 px core with a 9% wing of r0 2.33 and n 3 (12 images of 6 Pleiades stars; the wing is detected, its form is not) and the wide angle kernel a 0.948 px core with a 65% wing of r0 2.34 and n 5 (215 images of 57 stars, the best wing form of a grid); drawn like the stars, they put EE50 within 0.06 px of the real GEOMED stars'. Real stars widen with brightness and are elongated, which the round kernel does not draw (#1319), and the Voyager 1 cameras keep the estimate because only one Voyager 1 star could be used. `vgiss_2_wac_star_field` lands 0.98 to 1.38 px off over 24 draws (was 1.01 to 1.36), and `vgiss_2_nac_star_field` 0.02 to 0.26 px (was 0.03 to 0.26). Each Voyager camera rendered with one unmeasured PSF kernel |
| #1329 | **Done (PRs #1335, #1349, and #1358).** **Affects one scene, `coiss_nac_stars_moon_lost_lines`, which now reads out at its real frame's gain state with its moon's albedo set from that frame; the rest is the star-measurement tools behind the PSF kernels and zero points.** The PSF and zero-point tools refuse an unconverged fit, a wholly masked cutout, and a core peak read through a reseau mask, write their archive and JSON summary safely, weight the rate's frame error by star counts, and read remote holdings. **The tool fixes are done (PR #1335);** **the Cassini zero-point refit (items 7 and 11) is done (branch `rf_sim_1329_zero_points`):** the 385 frames were measured again on the current tools at the navigator's 100,000-star catalog budget, frames that reach the budget or lie within 5 degrees of the galactic plane are left out, the color slope is held at the navigator's color terms (-0.44 NAC, -0.43 WAC), and each star's exposure is less the full shutter offset at its sample. The NAC rate moves from 1.84e8 to 1.90e8 (+0.030 mag, against its 0.029 mag uncertainty), so `coiss_nac` takes 1.9e8; the WAC rate moves from 1.90e7 to 1.92e7 (+0.012 mag, 0.012 mag), which stays 1.9e7 at the two digits the entry carries. The navigator's simulated-frame NAC copy (6.00e6 DN/s) is the navigator session's to update, to 6.33e6. **The `coiss_nac_stars_moon_lost_lines` disc figures are done (branch `rf_sim_1329_lost_lines`):** measured the same way on both frames (the 99th percentile of the raw DN over the disc pixels by the geometry, the real frame at its operator-verified pointing, lost and saturated pixels left out), the scene's disc read 2,759 DN with the default white albedo against 1,147 DN on the real N1686349893_1, about six times the real charge, and none of the old 1,570, 1,360, and 1,445 DN reproduced as the disc figure of either frame. The scene now reads out at the real frame's gain state (`gain_state: 3`, which the simulator catalogs at 13 e-/DN where the real label says 12, so the charge differs by 13/12), and the moon's `normal_albedo` is 0.178, set from the real frame's raw DN: the disc reads 1,148 DN. Over the 24 draws the fused answer lands 0.032 to 0.361 px off (0.141 px on the committed seed, within 1.12 sigmas), against 0.027 to 0.294 px before, so its truth tolerance becomes `_t(0.141, 0.361, 0.330, 0.08)`; the star refinement lands 0.031 to 0.366 px off, the unique-match star technique 0.024 to 0.228 px on 15 draws (spurious on 9), the disc correlation 0.074 to 0.170 px, and the blob 9.3 to 11.3 px on its 11 unflagged random seeds. The scene comment, the truth tolerance, the Cassini chapter, the baseline, and the render diffs follow |
| #1313 | **Done.** **Affects the report only.** The star-regime figure, its caption, and the star-field technique guide said the bright star field navigates to about 0.005 px; regenerated from a fresh run of `star_offset_fine` and `star_offset_fine_bright`, the dim field recovers to a median 0.016 px (0.005 to 0.019) and the bright field to 0.059 px (0.037 to 0.076). At the Cassini zero point every bright-field star saturates at the simulator's NAC full well (about 3,690 DN raw at gain state 2; real gain-2 stars clip at 4095 DN, so that well is low, #854) and the dim field's two brightest reach it, and both fields keep the moment centroid, which a flat-topped core biases by a few hundredths of a pixel: rendered without the full well and converter limit both fields recover to under 0.001 px, and the dim field one magnitude fainter to 0.002 px. The bright stars saturate on the real camera too, so the scenes keep their stars and their comments now say what they draw; the bias is navigator behavior, handed to the navigator session as #1337 |
| #1262 | **Closed, not planned: the 0.41 px is LORRI's real camera twist, drawn correctly by the simulator.** Both LORRI star-field scenes navigate with a steady 0.41 px error |
| #1554 | **Done (PR #1676, the merge to main; the scale, ring albedo, Voyager, and regeneration batches went through the integration branch in PRs #1633, #1657, #1661, #1662, and #1673).** One radiometric scale: the remaining scenes, the scale, ring albedo, and Voyager (rest of #895) |
| #1639 | **Done (PR #1642).** Move the body shape table under `sky.bodies` (the albedo table joins it as `sky.bodies.albedo` in #1554) |
| #1527 | **Done (PR #1632).** Draw ellipsoid bodies in perspective in scenes that state a range; ellipsoid bodies only |
| #1592 | **Done (PR #1632).** Draw scenes that state a range in perspective |
| #1647 | **Done (PRs #1648 and #1676).** Moon brightness at phase from published phase curves |
| #1649 | **Done (PR #1650).** Pull-request tests are sharded on one Python version |
| #1651 | **Done (PRs #1653 and #1676).** Ring and Hyperion brightness against real frames |
| #1659 | **Done (PR #1660).** The render-diff check is split across files |
| #1672 | **Done (PR #1678).** A banded planet renders about twice as bright as real Saturn on the radiometric scale of #1554 |
| #1679 | **Done (PR #1692).** Measure Saturn's photometry in the other filters, since the CL1+GRN curve of #1672 is used unchanged in every filter |
| #1521 | **Closed (not planned).** Ring shadow and ring emission over one pixel footprint |
| #1680 | **Done (PR #1733).** Measure the photometry of Jupiter, Uranus, and Neptune and add their rows to the albedo table |
| #1667 | **Done (PR #1789).** Draw an off-axis ring plane and its planet about one pole |
| #1220 | **Done (PR #1780); undeferred 2026-12-27: the clear filter is the commonest Titan filter, and its limb sat 32 km low on twins.** **Affects the limb height of every Titan scene in a broad filter (operator re-scope, 2026-11-30).** The simulator averages the haze optical depth over the whole passband, so the simulated clear-filter limb sits where a mid-passband wavelength would put it, while the real one is set by the passband's short end, where the haze is deepest: at 166 deg phase the real clear-filter limb sits 34 km above the RED one and the simulated one 2 km above. The original 67 and 66 km premise compared frames from different years; the seasonal offset of the real limb is a recorded known limit |
| #1397 | **Done (PR #1772), which leaves clipped discs out of the realism limb widths.** Undeferred 2026-12-27: small-moon limbs in ring frames are a common twin class. **Affects the NAC limb-width realism match (W1/IQR 0.34 against 0.12); no verdict changes.** After the roughness of #1163, small moons 50 to 90 px across at low phase in ring frames measure 2.33 to 3.50 px real against 1.79 to 2.55 px simulated, and the two limbs above 120 deg phase 1.71 and 1.75 px against 1.50 and 1.39 px. Roughness cannot reach either; find the cause in the real frames first (scattered light near rings, the PSF wing of #1306, high-phase limb photometry), measured outside the frames scored by the match |
| #1783 | **Open (Priority 4 Useful); starts when PR #1742 merges (twin disc on ring frames).** Saturn's disc limb-brightened near the limb in twins |
| #1782 | **Open (Priority 4 Useful); starts when PR #1742 merges (twin ring code).** Planet's shadow on twin rings sharper and smaller than real |
| #1666 | **Open (Priority 4 Useful); waits on the navigator's open PR #789, which fits Saturn's limb arcs to the visible haze edge.** Plant Saturn's limb haze for the visible-limb model |
| #979 | **Open (Priority 4 Useful); blocked on #1754, which waits on the operator's review of its candidate frames.** Undeferred 2026-12-27: Galileo twin noise drives star detection; check first whether twins built by sd_create_sim_twin carry the real gain. Simulated Galileo SSI skies are about a quarter as noisy as real ones (0.22 DN against 0.96 DN on 8 frames each), measured with #903's quantized-noise fit; the Voyager comparison waits on modeling the GEOMED resampling in the twins |
| #1430 | **Open (Priority 4 Useful); blocked on #1754, which waits on the operator's review of its candidate frames.** Undeferred 2026-12-27: the 40K gain default is a one-line fix, and ICT covers most Galileo frames. Galileo SSI's common gain state, Galileo ICT compression, and LORRI's readout modes (frame-transfer smear shape and a calibrated-product mode), split out of #920 |
| #1652 | **Open (Priority 5 Minor).** Read a primary source for Hyperion's albedo |
| #1658 | **Open (Priority 5 Minor).** Shade mesh bodies with the law their albedo row assumes |
| #1636 | **Open (Priority 5 Minor); not started.** Give bodies per-filter photometry from the filter survey |
| #1570 | **Open (Priority 5 Minor); not being worked (operator 2026-12-19: not important), and a simple edge-on bright line when taken up.** Edge-on ring brightness from real Cassini frames |
| #1687 | **Open (Priority 5 Minor); not started: the run4 survey it waited for is done, the ring-twin visual issues overlap it, and it follows the P3 and P4 work (the operator declined the terms listed below on 2026-12-26).** Decide on each ring photometry term by its cost; the planetshine, multiple-scattering, footprint, and phase terms are declined, and planetshine on the rings (#1524) is retested after #1734 measures the ring optical depths |
| #1767 | **Open, in progress (Priority 4 Useful); step 4 is done: the crescent gap was a measurement artifact, and the real limb carries resolved relief that the simulator draws as outline blur, with the softening on the disc side unexplained. Replacing the blur with relief alone moves the large-disc width error from the range +0.27..+0.51 px to the range -0.14..-0.39 px. It waits on the operator for one combined change (relief, an empirical theta_bar, the McEwen citation) and a separate look at the vertex offset.** Twins of large bodies on the NAC draw limbs wider than the real ones |
| #1784 | **Open (Priority 4 Useful); queued: after #377.** NAC column residual too large at short exposures |
| #1790 | **Open (Priority 4 Useful); queued: after #1784.** Polarizer plus methane-band twins render at 0.4 of their albedo |

**4b. Ring geometry and structure (the largest real population: 177,540 Cassini ring frames):**

| Issue | Subject |
|---|---|
| #909 | **Done (PRs #1494 and #1517): simulated rings are placed in kilometers from the ring catalog, and pixel scenes render the same; PR #1517 holds perspective, thickness, and the part 1 follow-ups.** Rings in pixels, orthographic, no thickness; add kilometer radii, perspective, and the catalog, keeping the pixel-unit mode |
| #910 | **Done (PR #1560).** Ring envelopes, arcs, per-feature azimuthal structure, and withheld shapes past mode 1 |
| #1581 | **Closed (PR #1601; operator 2026-12-13).** Ring arcs, clumps, kinks, and per-feature brightness; #1613 holds the rest |
| #1613 | **Done (PR #1621).** Withhold ring shapes past mode 1 |
| #1631 | **Done (PR #1729); split from #1613.** Draw the F-ring distractor beside the A ring edge |
| #1018 | **Done (PR #1736).** Split the ring renderer into named steps (the radiance stage split is done, PR #1496) |

Features the navigator does not model are rendered on the image side only; the navigator's ring
model does not gain them.

**4c. Objects the navigator does not know about:**

| Issue | Subject |
|---|---|
| #922 | **Done (PR #1518).** A body the navigator does not know about cannot be planted; no sub-pixel moons |
| #1522 | **Done (PR #1537).** Bound mesh_lumpiness to the fine-drawing pixel budget |

**4d. Detector, readout, and optics per camera:**

| Issue | Subject |
|---|---|
| #977 | **Done (PRs #1553 and #1562).** Simulated Cassini TABLE-downlink skies are about a third as noisy as real ones (NAC median ratio 0.37 against 0.88 at 12 bits) and lack the real skies' offset; split from #925 |
| #920 | **Done (PR #1549).** **Re-scoped (operator 2026-12-02): only the Cassini WAC's 12 and 95 e-/DN gain states remain here.** The Galileo and LORRI parts moved to #1430 |
| #1230 | **Done (PR #1345): each Cassini column collects light for the exposure less CISSCAL's shutter offset, the sample's value in `nacfm_so_p5.img` or `wacfm_so_p5.img` (COISS_0011/calib/offset) plus 2.75 or 2.67 ms, which runs from 2.89 to 2.56 ms across the NAC and from 2.14 to 2.03 ms across the WAC and is a cubic in `coiss.yaml`; a calibrated frame divides each column by its own open time, a scene whose exposure does not exceed the offset is refused, and the Cassini cameras no longer offer `shutter_shading`, whose line ramp does not describe this shutter. The twin of W1487193390 reads 1,416 raw DN per unit I/F against the real frame's 1,450 (2,411 before). No Cassini exposure under 2.7 ms collects light, so the calibrated exposure sweep `noise_exposure_calib` now steps through real Cassini exposures, from 1 s down to 5 ms, the camera's shortest, on a base disc a tenth as bright (`regular_sphere_calib_dim_base`) so that the walk still reaches the cliff: on 25 noise draws every step recovers down to 30 ms, 18 draws recover at 10 ms, and every draw fails at 5 ms.** Simulated Cassini frames leave out the shutter's exposure offset: a real frame integrates for the commanded exposure less a 1 to 3 ms offset that varies across the frame, so a simulated short exposure collects too much charge (about twice at 5 ms on the WAC, 10% at 30 ms) |
| #1369 | **Done (PR #1394).** **Affected every simulated Cassini frame at a gain state other than 2.** The simulated camera flagged saturation at 4095 DN at every gain state; it now flags each state at its own level, from the navigator's per-state saturation levels (PR #1368). |
| #1132 | **Done (PR #1168): the streak is flat on the rows read after the hot pixel, as raw Cassini and Galileo frames show: on Cassini the pixel's rate times its 0.0146 s per-row dwell, on Galileo a per-mode constant.** **Affects every frame drawn with the Cassini or Galileo camera defaults.** A hot pixel's warm streak sits on the side of the column read before it and is strongest at line 0, where the readout puts it on the other side; which process it models needs a ruling first |
| #1170 | **Done (PR #1539).** Simulated raw Cassini dark current, 5 e-/s, is about 20 times what real dark frames show (at most 0.1-0.26 e-/s) |
| #1178 | **Done (PR #1473; closed 2026-12-10): the realism match counts only isolated spikes as hot pixels.** The realism match counts a cluster shared by two calibrated NAC frames (192 of 957 stationary spikes, in rows and columns 512 to 767) as hot pixels, inflating the real-side target the simulated calibrated hot pixels are fitted on |
| #1472 | **Done (PR #1556).** **Affects calibrated Cassini NAC scenes with hot pixels.** The calibrated NAC hot-pixel population was fitted to a stationary-spike count that included scene content shared by two frames; refit it on the isolated-spike count from #1178 |
| #1235 | **Done (PR #1240).** **Affects no current scene.** The calibrated inverse now subtracts the dark pedestal collected over the integration time, so a calibrated CCD that states an extra integration time keeps no residual dark pedestal; only the raw LORRI entry states one |
| #343 | **Merged into #1306 (operator 2026-12-02).** The tuned NAC PSF wing may absorb operator registration error rather than optics |
| #333 | **Done (PR #1555): pointing jitter, image mid-time error, and body-on-body cast shadows (readout shear moved to #1432).** #1572 holds the image mid-time error and the body-on-body cast shadows. Physical error axes are unmodeled |
| #1541 | **Done (PR #1547).** Raw Cassini bias level per camera and gain state |
| #1540 | **Done (PR #1547).** Check the raw Cassini sky level on long exposures |
| #1575 | **Done (PR #1566).** Realism twins give no limb samples since the production body model |
| #1574 | **Done (PR #1595).** Real TABLE skies sit above the twins' sky level |
| #1236 | **Done.** **Affects no render.** The night-side haze tests also read halo pixels above the limb, `AtmosphereSpec`'s optional fields are positional, and three haze and passband modules have no API reference entry |
| #1572 | **Open (Priority 5 Minor).** Image mid-time error and body-on-body cast shadows |

**4e. Voyager:**

| Issue | Subject |
|---|---|
| #1320 | **Done (PR #1711).** The Voyager entries scale raw lengths to GEOMED by 1.25 where the GEOMA tiepoints give 1.165 to 1.172 at the center, rising toward the corners; set the reseau spacing and edited-frame band width from the measured stretch |
| #1317 | **Done (PR #1711).** The Voyager star zero points are raw-pixel aperture sums the simulator deposits over GEOMED pixels, where a real star holds about 1.36 times its raw sum, and the wide angle 6 px aperture misses part of the measured wing; restate them as totals on the GEOMED grid. The two Voyager 2 star scenes draw their stars about 0.3 to 0.5 mag faint |
| #1490 | **Done (PR #1711).** Measure each Voyager camera's PSF wing on real stars and adopt the form supported by its stars (per-camera wing form, operator 2026-12-03) |
| #1612 | **Done (PR #1711).** Voyager beam bend (both axes, a uniform interior at rest), reseau scars at each camera's measured mark positions, and a DN scale that follows the exposure time and the Sun distance (items 2 to 4 of #907) |
| #1319 | **Done (PR #1711).** Draw Voyager stars elongated and wider with brightness where the measurement shows the effect is real optics |
| #1161 | **Done (PR #1741, 2026-12-28).** Curate at least 3 library frames for each Voyager camera, star frames among them, with operator-verified pointing and a sidecar stating the spacecraft, so each camera's values can be measured and checked against its own frames. The Voyager realism rows compare two of the four cameras on one or two frames each |
| #1754 | **Open, in progress (Priority 3 Important); 164 candidate frames are drafted on branch `rf_sim_1754_realism_frames` and wait on the operator's review of their offsets; #1430 and #979 are blocked on it.** Add realism frames for Galileo, LORRI, the Cassini WAC, and Voyager |

**4f. Filters beyond Cassini throughput:**

| Issue | Subject |
|---|---|
| #883 | **Done (PR #1566).** PSF width by filter |
| #882 | **Done.** Star color in narrow filters (mechanism done by #1514; values moved to #1307) |
| #884 | **Done (PR #1620); adoption moved to #1636.** Body photometry by filter; the measurement PR (per-filter Minnaert k and band contrast) is in progress, and adoption follows #1554 |
| #881 | **Done (PR #1137).** The simulated haze changes its optical depth, albedo, and limb altitude with wavelength |
| #885 | **Done (PRs #1702 and #1711).** Galileo and Voyager filter throughput tables; the Galileo part is PR #1702, and the Voyager part, which followed the exposure-dependent vidicon DN scale (#1612), is PR #1711 |
| #1704 | **Done (PR #1726).** Effective filter wavelengths for Voyager, Galileo, and LORRI, so Saturn's measured curves are chosen by wavelength on every camera (#1679) |
| #1701 | **Done (PR #1726).** Unfiltered Galileo scenes at the camera's published scale |

4a and 4b come first because Phase 5 needs them. 4c through 4f can run in parallel with Phase 5
once 4a and 4b land; within them, work the camera whose library classes are next in line for
retirement.

**Exit:** for each item, the realism match moves toward the real frames, or the issue records why
it cannot be measured there.

The realism match runs once on main after the current batch of merges (operator ruling
2026-12-29), in a pull request of its own that restates every number cited from the realism record.

## Phase 5: render from real geometry and navigate with production models

| Issue | Subject |
|---|---|
| #1209 | **Done (PR #1487).** The simulated body model emits limbs and discs by the production body model's rule and constants, with parity tests beside it. **Affected `vgiss_1_wac_saturn` at its real scale: a Saturn of 94.6 px emits no simulated limb, where the production model fits it.** The simulated body model emits no limb for a body under 100 px across (`_MIN_LIMB_DIAMETER_PX` in `nav_model/simulated/body_arcs.py`), where the production model gates on the uncertainty of its ellipsoid fit. On the real frame C3446143 the production model emits the limb (BodyLimbNav, 168 vertices, visible-arc fraction 1.0, confidence 0.61, 0.33 px from the disc answer); on the simulated frame the limb fit does not run, and the disc correlation and the blob are the only body techniques |
| #843 | **Done (PR #1530).** Production body model on simulated frames |
| #897 | **Done (PR #1577; the rest in #1580, PR #1582).** Production ring, star, and Titan models on simulated frames |
| #1584 | **Done (PR #1586).** Body scale from the shape table divides unlike axes |
| #1569 | **Done (PR #1588).** Independent mesh-body prediction; limb-bias harness above 60 degrees |
| #1591 | **Done (PR #1596).** CI does not collect the tests under util/ |
| #1593 | **Closed (operator 2026-12-13; PR #1599 closed): the navigator has no shape model.** Mesh bodies go to the production model as ellipsoids (#1607), and the ray caster moves to the image side with cast shadows (#1608) |
| #1529 | **Closed (superseded by #1607).** Mesh occluders in the production model's prediction |
| #1598 | **Done (PRs #1637, #1645, and #1638): the production models merged with PRs #1637 and #1645, and PR #1638 deleted the ring stand-in so that every ring scene is physical.** Navigate simulated ring and Titan frames with the production models; the design is settled and the ring stand-in is deleted too |
| #1580 | **Done (PR #1582, 2026-12-12).** Production ring and Titan models on simulated frames (the rest of #897) |
| #1683 | **Done (PR #1690, 2026-12-23).** Albedo rows for seven library Saturn moons |
| #1693 | **Done (PR #1699, 2026-12-24).** Measure where the ring edge route belongs, in a study over image resolution |
| #1607 | **Done (PRs #1731 and #1732).** Navigate mesh bodies as ellipsoids with the production body model |
| #311 | **Done (PR #1731).** Characterization parity between the simulated models and the production models |
| #918 | **Open, in progress (Priority 2 Essential); stages 1 and 2 are done (PRs #1681 and #1703). Stage 3 (Saturn's main rings from stored profiles) is PR #1742, which the operator holds; the 27-frame survey rerun on its head 16c5d0b56 (run4, 2026-12-31) moves no figure by 0.01, and it waits on the operator's decision on the hold; the brightness of the ring window pieces is #1763.** Render simulated frames from a real frame's geometry and navigate them with production models |
| #355 | **Open (Priority 3 Important); ready in PR #1793, where Voyager 1 NAC carries the Voyager 2 NAC block (prose gate passed at c83bc7b8a); main (PRs #1770 and #1789) is merged in and the scenes both sides changed are re-measured, then CI and the operator's merge yes follow; undeferred 2026-12-27: the verified Voyager 1 star fields of #1161 let each Voyager 1 camera be measured.** Distortion and twist per camera once the split keys exist: distortion, twist (rotation), and every other analysis are measured per camera |
| #1739 | **Open (Priority 3 Important); queued: starts when PR #1793 merges, and takes its values from #355.** Plant the camera's residual distortion in twins |
| #1794 | **Open (Priority 4 Useful); queued: starts when PR #1793 merges (its measured twists).** Plant the measured camera twists in the scenes |
| #1763 | **Open (Priority 4 Useful); held for later by the operator.** Twin the ring window pieces against the real profile, after #918's stage 3 |
| #1795 | **Open (Priority 4 Useful); starts when PR #1793 merges (follow-up to its distortion search).** Reject outlying frames and choose the star cap in the distortion campaign |
| #1796 | **Open (Priority 4 Useful); starts when PR #1793 merges (follow-up to its distortion search).** Find why the Voyager 1 NAC distortion search keeps one star |
| #1797 | **Open (Priority 5 Minor); starts when PR #1793 merges (that PR moves the scene's chain).** Re-measure the `nhlorri_moon_raw` scene |
| #1686 | **Open (Priority 4 Useful); waits on two operator decisions: which shape models to carry, and Hyperion's pose.** Draw irregular moons in twins from published shape models |
| #1685 | **Open, in progress (Priority 4 Useful); started 2026-12-31: find what the Galileo and Voyager backgrounds are.** Model what the library's glare frames show |
| #1684 | **Done (PR #1770).** Anti-alias body outlines on oversampled grids |
| #1654 | **Open (Priority 4 Useful).** Generate the simulator report's numbers from its records |
| #1608 | **Open (Priority 5 Minor); unblocked, and comes after the P3 and P4 work; not yet released by the operator (the range and plate scale for the pinhole camera merged with #1606).** Draw mesh bodies with a ray caster that casts shadows |
| #1799 | **Open (Priority 4 Useful); waits on #908 (navigator narrow-ring feature type) for the catalog format.** Draw the rings of Uranus |
| #1801 | **Open (Priority 4 Useful); waits on PR #1742 merging and the `host_cassini` pixel call (SETI/rms-host-cassini#55, not started).** Read Cassini ISS raw pixels through the host |

This step prepares simulated results for the transfer check (Phase 6); accuracy claims wait for a
class to pass that check. #918 builds a twin from a library frame's real geometry, renders it with
the simulator, plants an offset, adds content the navigator does not model, and runs the production
pipeline as it is. The `NavModel*Simulated` models stay for idealized scenes and sweeps; #843 and #897 are done
(PRs #1530, #1577, and #1582), #1598 and #1607 put the production ring, Titan, and mesh-body models
on simulated frames (PRs #1637, #1645, #1638, #1731, and #1732), and #311 (PR #1731) guards whatever mirrors remain.

Prerequisites: #876 (Phase 1, done); #901, #890, #825, and #842 (Phase 2); #898 and #837 (Phase 3);
#895, #896, #909, and #910 (Phase 4a and 4b); and #1606 (Phase 2) with #1527 (Phase 4a).

**Exit:** every library class has a twin generator; twins navigate through production code in the
integration tier; idealized scenes and every existing baseline are unchanged.

## Phase 6: prove the simulation predicts real error

| Issue | Subject |
|---|---|
| #1614 | **Done (PR #1625).** Re-centroid each star cutout on both sides of the realism match |
| #903, hold-out and transfer parts | **Open (Priority 2 Essential); waits on #918. #903 keeps only these parts; its regression part is done (PR #980).** In-sample tuning, no hold-out, no transfer check (the censored noise comparison for Galileo and Voyager is done with the regression part) |
| #227 | **Open (Priority 2 Essential); closes on the operator's verdict after #903.** Umbrella: de-circularize the simulator |
| #153, real-versus-simulated diagnostics part | **Part 2 stays (operator, 2026-12-02), beside #903.** Per-technique comparison of simulated and real diagnostics, run beside the transfer check | |

The transfer check plants matched offsets on real frames and on their twins and compares simulated
error with real error per library class. A class passes only when both comparisons, with bands set
before the comparison, agree: the two error distributions, and the paired results frame by frame,
so that a twin fails where its real frame fails and its error tracks the real frame's. Matching
distributions alone never pass a class. Tuning uses frames held out from the comparison. #153's
sweep check (its Part 3; #153 is in the Deferred section) follows #1361, the navigator's real-frame refit of the confidence alphas and
model-error floors (which absorbed #230), in Track R.

**Exit:** a per-class table of simulated against real error, with the classes that pass named.
Those classes are eligible for retirement in Phase 7.

## Phase 7: the validation catalog, and retiring library classes

| Issue | Subject |
|---|---|
| #905 | **Done (PR #1628); the bands and asserts moved to #1635, the per-camera numbers to #903.** Per-instrument accuracy numbers (the rest, beyond Phase 1) |
| #1062 | **Done (PR #1528).** **Affects the test that holds #790.** Since the disc refinement work (#791, closed) landed, mesh seed 9 reproduces the shape-lock veto miss on 7 of 25 noise draws and on one of the five draws the population reads (comment of 2026-11-23); find a sturdier reproduction and hold it as a strict expected failure |
| #904 | **Open, in progress (Priority 3 Important); started 2026-12-31 on the scenes that need no twin; unblocked by PR #1699 (the #1693 study merged); the twins part follows #918.** Validation scenes cover only small, clean, single-family Cassini NAC frames (the rest, beyond Phase 2b) |
| #377 | **Open (Priority 3 Important); queued: next to start when a slot opens (the ring route study, PR #1699, merged).** Dense, realistic ring scenes (the rest, beyond Phase 2b) |
| #835 | **Open (Priority 3 Important); a navigator fix; the simulator reproduces the fault.** Star navigation reports success at 4.9 px error under 6 px catalog scatter |
| #1634 | **Open, held by the operator (Priority 4 Useful).** Test whether 24 draws set reliable bands |

Build the validation catalog from twins and from idealized scenes that the transfer check
supports: every camera, real frame sizes and offsets, twist, compound content, frame-filling
bodies, interleaved defects, and unmodeled ring structure and bodies.

The catalog reproduces the navigator failures already filed and guards them against regression:
#755 (along-edge ring lock), #346 (wrong-feature ring locks), and #434 (rotation about the field of
view's center). It also repeats two measurements on twins, where truth is known: #322 (correlated
limb errors across bodies) and #223 (the terminator's realism).

A library class is retired from the regression suite when it passed Phase 6 and the catalog covers
it. Library frames stay as the reference for classes that have not passed.

**Exit:** a published per-instrument accuracy number for each class that passed, and a list of
retired and retained library classes.

## Phase 8: code and docs

| Issue | Subject |
|---|---|
| #915 | **Closed (operator 2026-12-13).** **Tracked through its slices, each its own issue: #1005 to #1030, #901, #923, and #310, in Phases 1b, 2, 2a, and 3b, and the navigator camera blocks (#1029, closed), which the navigator config work in `PROGRAM_PLAN.md` carried.** It closes when its slices close. Restructure below the core: typed specs (begun in #900), one body path (begun in #901), and smaller stages |
| #1020 | **Done (PR #1454); moved to Phase 3b.** Build the simulated-image editor from per-block panels driven by the typed scene's field metadata (#1024) |
| #923 | **Done (PRs #1036, #1037, and #1038); moved to Phase 1b.** Duplicate classifier, test-only module, missing fixtures, and codenames |
| #902 | **Done (PR #1454, with #1020).** 26 scene keys without editor controls |
| #947 | **Done (PR #1449, with #1020).** The simulated-image editor shows 0 for parameters the renderer fills from the detector block or another key |
| #967 | **Closed (operator 2026-12-13): 11 cases fixed; the rest follow the 2026-12-02 editor rule, and #1611 holds the row marking.** The simulated-image editor's controls can build scenes that validation refuses: ranges wider than the rules, conflicting settings, settings left behind by a camera switch, and duplicate names |
| #1486 | **Done (PR #1552).** **Affects the scene editor only.** While validation refuses the scene, checking an unset row writes the value worked out by the renderer for an older, valid scene; the fix shows such a row blank and writes the key only when the operator types a value, with the blank-row framework of #1020 phase 8 |
| #1501 | **Done (PR #1536).** **Affects the scene editor only.** A stale published_equals_truth declaration is refused with no editor control to remove it, so the scene can only be fixed in the file; add a remove control beside its refusal, after #1020 phase 8 |
| #956 | **Closed (PR #1518): one default-name helper serves both sides.** Unnamed simulated bodies get different default names in the renderer and the navigator |
| #856 | **Done (PR #1123).** The simulated-image editor segfaults intermittently (reopened after the fix in PR #917); recheck it against #1020's structure. The cause was in the tests: each destroyed its own Qt application, after which PyQt no longer notices Qt deleting its own objects (the segfaults), and some left windows whose timers fired in later tests (the aborts), so the UI tests now share one application and delete their windows, and the editor's debounce timer is deleted with its window. |
| #1000 | **Done (PR #1123).** The editor's null-keys test can see body controls that are pending deletion, so it fails intermittently in CI; collect the controls only after pending deletions run. The cause was #856's: PyQt took a combo box's line edit for a deleted widget, so #856's fix removes it. |
| #1119 | **Merged into #1020 (operator 2026-12-02).** **Affects no current scene.** The editor never deletes replaced tab pages, so its memory grows with every rebuild |
| #1120 | **Done (PR #1436).** **Affected no current scene.** A scene refused only while it renders, such as overlapping bodies with no range, opens a modal dialog on each editor redraw |
| #957 | **Done (PR #1046).** The `sqrt_lut` detector module has no entry in the simulator API reference; after #1005 its path is under `render/` |
| #816 | **Done (PR #1138).** The developer guide's detector quantization list omits `ls8b` and `contour_8bit` |
| #1052 | **Done (PRs #1473 and #1563): the report describes the disc correlation's offset sweeps (PR #1473), and the mesh veto, crescent, mutual-event, and haze-sweep figures are re-measured (PR #1563).** **Affects the report only.** The simulator report describes the disc correlation's old half-pixel window and the bias a haze puts on it; rewrite it the next time the realism match runs, which is on demand now (operator, 2026-11-28), after the disc refinement work (#791, closed) |
| #310 | **Done (PR #1434); moved to Phase 3b.** Advanced by #1005 (package-level import guard) and #1026 (the navigator view as types); its own change moves the truth attributes off `ObsSim`. Structural information-boundary guard |
| #1184 | **Done (PR #1185).** Committed baselines and contact sheets drifted from main's own output by up to 0.008 px (below the 0.02 px check); regenerated |
| #1362 | **Done.** The star-regime figure, its caption, the report's table rows, summary bullet, and text, and the star-field guide restated from a fresh run of `star_offset_fine` and `star_offset_fine_bright` after the navigator's saturated-star fit (#1348) and the simulator's real full wells (#1354): medians 0.0009 px (dim) and 0.0012 px (bright). The navigator's #1361 holds the plan rows this issue named |
| #1477 | **Done (PR #1609).** A `galactic_latitude_deg` key in the `sky_counts` block, so a scene names its field's latitude and gets the fitted count law (#921) instead of copying `a` and `b` from the table by hand, with its editor control |
| #1611 | **Done (PR #1619).** Mark the editor row that holds a refused value |
| #1542 | **Done (PR #1689).** Editor controls for instrument_config, published_equals_truth, and expected techniques |
| #1122 | **Done (PR #1675).** **Affects no scene; test scheduling.** With one Qt application per test session, the tests may not need `--dist=loadfile`; check on CI before dropping the rule |
| #1342 | **Done (PR #1627).** An unnamed ring feature is named by its position in the scene's full feature list on the simulator side and in the navigable-only list on the navigator side, so a scene with unique names can give the navigator two ring models with one name |
| #1622 | **Done (PR #1676).** Read every time field as either TDB seconds or an ISO 8601 UTC string, converted once at load, and drop the unused scene key `midtime_utc` |
| #1671 | **Done (PR #1725).** Let the scene editor take ISO dates in its `time` and `ring_epoch` fields |
| #1268 | **Done (PR #1759, 2026-12-29).** Fold small single-importer modules and test files into their owners (the simulator's share of a survey that found about 20 of 140 new Python files that should not be separate) |
| #1573 | **Open (Priority 3 Important); starts after the merge batch (PRs #1793 and #1742), so the sweeps run once on the merged code; #1606, #1607, and #1598 have merged.** Rerun the report sweeps on current main |
| #1635 | **Open (Priority 3 Important); after #1573.** Assert the offset sweeps with measured bands |
| #914, the rest | **Open (Priority 4 Useful); unblocked: the user chapter, claims, and terms come first, and the guide split follows #918 stage 3 (PR #1742) merging; PR #1727 is merged.** User chapter around a complete scene, developer guide split, and one schema reference. The schema reference page is generated from the typed scene's field metadata by #1024. |
| #1682 | **Open (Priority 5 Minor).** Show the planted offset in the scene editor |
| #1688 | **Open (Priority 5 Minor); follows the realism match on main after the current merges.** Rewrite the developer guide's three dated realism findings passages from the current realism record, and remove their dates |

Each phase updates the docs for what it changes, with per-camera values on the instrument pages
after #924 (done). This phase finishes the guide split once the schema has settled. The
restructuring is placed earlier, where it is cheapest: Phase 1b while the baselines are still,
Phase 2 beside the body fixes, Phase 2a before scenes are written, and Phase 3b before the physics.

Code-structure critique items not taken, with the reason for each:

- **Making the validator's private primitives public (critique step 4, O8).** #1024 deletes the
  hand-written checkers, so publishing their primitives first would be work thrown away.
- **The two private `nav_model_stars` helpers used outside their module (O8).** #1026 replaces the
  navigator side's dict reads; recheck after it.
- **`realism/noise.py` at 984 lines (F2).** It is under the limit. The rule in `CLAUDE.md` splits it
  by concern when Phase 6's work would push it over; no issue is needed before then.
- **The parallel `full_render.py` and `verdict.py` modules (D6).** #1020 rebuilds the editor around
  them and decides whether one module serves both.
- **The critique's layout names `artifacts/registry.py`, `forward/frame.py`, and
  `schema/nodes.py`.**
  The artifact registry stays one module (`artifact_modes.py`), `stages.py` keeps `SimFrame`, and
  the schema core is the top-level `spindoctor/schema/` package (#1021), which the navigator config
  shares now that its typing (#1029 and #1032) has landed.

#856, #1000, #957, and #816 are done.

## Track R: real-frame confidence (parallel)

This track's #153 row (its bootstrap and calibration-validation parts) is in the Deferred section (Other); its Part 2 row sits in Phase 6 beside #903. Part 1 (the bootstrap) was dropped by the operator on 2026-12-02; the calibration-validation part stays deferred. The navigator's #1361 (the real-frame refit of confidence alphas and model-error floors, which
absorbed #230) comes first and is tracked in the navigator's plan; #153's Part 2 runs beside #903
and its Part 3 follows #1361 and the transfer check (Phase 6).

## Out of scope

The two items that were listed here, #152 (diffraction spikes) and #78 (craters drawn with the CraterMaker package), are in the Deferred section (Other).

## Dependencies at a glance

```text
Phase 0 -> Phase 1 -> Phase 1b -> Phase 2 -> Phase 2a -> Phase 2b
Phase 2a -> Phase 3 -> Phase 5
Phase 2a -> Phase 3b
Phase 2b and Phase 3b -> Phase 4a, 4b -> Phase 5 -> Phase 6 -> Phase 7
Phase 4a, 4b -> Phase 4c-4f (parallel with Phase 5)
Phase 3b runs alongside Phases 2b and 3; Phase 4 waits for both Phase 3b and Phase 2b.
Phase 1 (#876, done) -> Phase 4d-4f, Phase 5
Track R: the navigator's #1361 (which absorbed #230), then #153's Part 3, after Phase 6
#1606 (done, PR #1626) -> #1534, #1527, #1598, #1607, and #1018 (all done); #1608, #1573, and #914 (open)
Phase 8: alongside, finished last
```

## Risks

- **Baseline churn.** Phases 1 and 2 move most renders. Mitigation: #911 and #905 first, the
  guard scenes of Phase 2b before the physics, and one logical change per PR with its moved
  baselines listed.
- **Real-geometry cost.** #918 scenes need SPICE kernels and the holdings, so they run only in the
  integration tier. Mitigation: #912 (done) first, and a small per-class twin set in the
  integration tier with the full set run on demand.
- **The transfer check may fail for a class for reasons outside the simulator.** That is a result,
  not a setback: the class keeps its library frames and the gap is filed.
- **Scope.** Phases 4c through 4f are long. Work them by which library class is next in line, not
  in table order.
- **Restructuring delays the physics.** Phases 1b, 2a, and 3b add about 25 issues before Phase 4.
  Mitigation: each is pixel-neutral or moves only what it names, so each lands on the baselines'
  evidence alone. Phase 3b runs alongside Phases 2b and 3. Phase 4 then adds keys, modes, and
  ring kinds at one place each.
- **A refactor hides a physics change.** Mitigation: every pixel-neutral issue requires the
  integration tier to reproduce with nothing regenerated. The work that touches the most code
  lands in Phase 1b, before the baselines start moving. Phase 3b lands after Phase 2's moves and
  before Phase 4's, when renders are stable again. A pixel-neutral PR (Phase 3b, #1012) is rebased
  onto main after the last merge that regenerated baselines, and the integration tier is rerun on it
  with nothing regenerated, before it merges.

## Deferred

The rows below are deferred by the operator. Each moved here from its phase with its text carried over and updated as its status changed. They are grouped as Titan and haze, one group for each mission, and a last group for generic and multi-mission work. The end of each row's first cell names the phase the row came from.

### Titan and haze

| Issue | Subject | Why now |
|---|---|---|
| #1191 (was 2) | **Done (PR #1374; operator, 2026-12-01).** **The multiple-scattering part is done (PR #1374): multiple scattering replaced.** The light scattered more than once now comes from a doubling-and-adding solution with delta-M truncation and the exact single scattering (in the manner of Nakajima and Tanaka), which keeps the forward peak; it matches a plane-parallel Monte Carlo within 4% from overhead to grazing (whole I/F within 2%). Against the 16 real frames the BL1 disc is now 8% bright (was 19% dark), RED 19% dark and the clear filters 31 and 33% (was 37 to 44%, the deep-column albedo and methane remain, #1189), and the ring at 149 and 167 deg 1.27 and 1.11 times faint (was 3.0 and 1.5); a spherical Monte Carlo puts the renderer 25 to 30% below exact at the 149 deg ring and shows the anti-sunward light the tangent-column model lacks. Done in this phase: the table converges at a single-scattering albedo of 1, absolute Monte Carlo tests pin the Fourier-mode weights, reflection sign, and depth scaling, the four Titan scenes' exposures are re-derived by the same rule (7.3 to 5.68 s, 7.5 to 5.81 s, 3.6 to 1.67 s twice) with baselines, truth bands, render diffs, and galleries regenerated for the six scenes that moved. Criteria met: the multiple scattering within 4% of Monte Carlo, the BL1 disc within 10%. Criteria not met: the BL1 sunward peak (17% bright), the RED and clear-filter disc and peak (wait on #1189, the deep-column albedo and methane), and the ring of light at 149 and 167 deg (11 to 27% faint, waits on #1371, the tangent-column geometry). Before: **Affects the brightness of every Titan scene.** Simulated Titan haze is 16 to 44% too dark on the disc from 60 to 107 deg phase and its forward ring 1.5 to 3.0 times too faint at 149 to 167 deg; the isotropic multiple-scattering term runs about 22% low against Monte Carlo and carries no forward-scattered light along the limb | |
| #794 (was 3) | **Closed, not planned (operator 2026-12-01).** The navigator refits the confidence alphas and floors on real frames (#1361), and the simulator never tunes them. The Titan haze calibration (`cross_sigma_scale` and the `TitanHazeNav` confidence anchors) was fitted on the haze render with the equator seam that #627 (done) removed; rerun the Titan campaign on the shipping render and refit both; the fit also predates the haze's single-scattering factor of 1/4 (#1101), so the refit runs after that fix | |
| #1197 (was 2) | **Deferred (operator 2026-12-01).** **Affects the albedo of every Titan scene, by an amount not yet known.** The Titan haze albedo table is a transcription of Tomasko et al. 2008 Table 2 that has not been checked against the paper, and its notes disagree with its rows; parked, because Table 2 of the paper is closed access | |
| #1371 (was 2) | **Deferred (operator 2026-12-01).** Render Titan's limb haze through a spherical column | |
| #1189 (was 2) | **Deferred (operator 2026-12-01).** Titan's haze in methane-band and methane-window filters (MT1-MT3, CB1-CB3, and any passband overlapping a strong methane band): methane absorption with altitude and wavelength, surface through the windows; scenes naming those filters are refused until then | |
| #1219 (was 2) | **Deferred (operator 2026-12-01).** **Affects no current scene: a Titan scene in a violet or ultraviolet filter is refused.** The haze table starts at 430 nm, so a passband with more than a quarter of its light below it is refused; the real CL1+VIO frame W1552216646 puts the limb about 90 km higher than CL1+RED | |
| #1224 (was 2) | **Deferred (operator 2026-12-01).** **Affects `haze_limb_body` and the guide image of it, not Titan: under a moderate haze at low phase the night-side solid limb steps up about 10%.** The far half of the tangent column is lit as the near half for the light scattered more than once, so that light does not see the limb the way a line of sight does | |
| #1192 (was 2) | **Deferred (operator 2026-12-01).** **Affects no current scene.** Only the Cassini cameras have filter passbands, so a Titan haze on a Voyager, Galileo, or New Horizons camera is refused | |
| #1070 (was 3b) | **Deferred (operator 2026-12-01).** **Affects no current scene.** The haze layer places its body through the shared ellipsoid projection (it was to go with #1015, which is done) | The haze layer keeps its own copy of the projection and the normals; the grid object is where a projection of a box of the frame belongs. |
| #1190 (was 2) | **Navigator work, tracked in the program plan.** A body with an unmodeled thick haze navigates 8 to 10 px off at medium confidence. Titan work is deferred | |

### Cassini

| Issue | Subject |
|---|---|
| #1260 (was 4a) | **Closed (operator 2026-12-13): refitted on 120, 270, and 418 stars.** **Deferred (operator 2026-12-01).** Cassini WAC PSF kernel rests on two star frames |
| #1307 (was 4a) | **Deferred (operator 2026-12-01).** **Gained the twin V-magnitude conversion and the Cassini color-term items (operator 2026-12-02).** **Affects no current scene until a check moves the zero points.** The Cassini star photometry fits APASS V where the simulator draws catalog magnitudes, its NAC electron rate drifts -0.113 +- 0.015 mag per AU of the Sun's distance over the tour (7.5 sigma), summed NAC frames read 0.045 mag below full ones, and no usable star frame covers the 12 or 215 e-/DN gain states |
| #1341 (was 4d) | **Deferred (operator 2026-12-01).** **Narrowed to the WAC throughputs (operator 2026-12-02); the zero-point part is done (PR #1358).** **Affects Cassini WAC rates measured on short exposures, by about 1.3% at 50 ms.** The WAC filter throughputs and star zero point were fitted on the exposure less the label's 2.67 ms constant, without CISSCAL's per-sample file term (-0.53 to -0.64 ms), so the WAC's real offset of about 2.07 ms is missing from them; refit on the full offset, the zero point together with #1329's refit. **The zero-point part is done (branch `rf_sim_1329_zero_points`):** the star zero points are fitted on the exposure less the full offset at each star's sample; it moves the WAC rate by -0.0003 mag and the NAC rate by less, since the fitting frames are 1.2 s and longer on the WAC. The WAC filter throughput refit remains |
| #1488 | **Deferred (with #1341).** **Affects Cassini scenes in filter pairs whose throughput is modeled, not measured.** Check the modeled Cassini filter throughputs against stars measured through those pairs; for example BL1+GRN dims a star by 6.00 mag in the renderer's table and 5.88 mag in the navigator's photometry, and both are unmeasured |
| #1177 (was 4d) | **Deferred (operator 2026-12-01).** Simulated calibrated Cassini frames lack the dark pits calibration leaves at raw hot pixels (real calibrated frames sit 0.2 to 1.3 times the raw charge below their neighbors there) |
| #1133 (was 4d) | **Deferred (operator 2026-12-01).** **Affects no current scene.** Simulated bright and dark pixel pairs are placed independently, so two pairs can overlap and cancel while the truth record lists both |
| #1734 | **Deferred 2026-12-27: it only decides planetshine on rings (#1524); filed 2026-12-26 and not released by the operator.** Measure ring optical depths from occultation profiles |
| #1524 (was 4a) | **Deferred 2026-12-27: intensity only, in rare geometry; it only decides planetshine on rings.** Planetshine on the rings, unlit face and planet shadow; retest after #1734 measures the ring optical depths (held after #1687's measurement) |
| #1525 (was 4a) | **Deferred 2026-12-27: rare shadow-band intensity.** Ringshine on the planet, inside the ring shadow |
| #1523 (was 4a) | **Deferred 2026-12-27: rare shadow-band intensity.** Ring shadow on the planet per anti-aliasing sample at the limb |
| #1646 (was 4a) | **Deferred 2026-12-27: written against a closed PR, and its terms were decided in #1687.** Edge-on rings: the high-phase frames and the ribbon terms; needs a high-phase held-out frame and a published F ring albedo and phase function, and #1570 is not being worked |
| #1664 (was 4a) | **Deferred 2026-12-27: no scene has the structure.** Share a density wave's lobes across ring plane groups |

### Voyager

| Issue | Subject | Why now |
|---|---|---|
| #806, naming part (was 2a) | **Done (PR #1118).** `vgiss.yaml` holds `vgiss_1_nac`, `vgiss_1_wac`, `vgiss_2_nac`, and `vgiss_2_wac`, each stating every value itself with the same numbers, so nothing renders differently; `instrument: vgiss` now fails as unknown. Split the `vgiss` entry into four per-camera entries, renaming the scene's instrument value | Renames a scene value before Phase 2b writes Voyager scenes. The per-camera values stay in Phase 4e. |
| #1612 | **Done (PR #1711); moved to 4e (operator 2026-12-24).** Voyager beam bend, reseau scars, and exposure-dependent DN scale (items 2 to 4 of #907) | |
| #1319 (was 4d) | **Done (PR #1711); moved to 4e (operator 2026-12-24).** **Deferred (operator 2026-12-01).** **Affects the Voyager 2 star scenes, whose stars are drawn round and equally wide at every brightness.** Real Voyager 2 stars are 1.4 (narrow angle) and 1.2 to 1.7 (wide angle) times longer than wide, and their core sigma grows with brightness; decide what is optics and draw it | |
| #806, per-camera values (was 4e) | **Closed (operator 2026-12-13): per-camera values are tracked in their own issues.** **Deferred (operator 2026-12-01).** One `vgiss` key for four cameras; the split of the entry and the scene value is Phase 2a; this part gives each camera its own values. Operator ruling 2026-11-23: optical values (PSF, distortion, plate scale, star zero point, vidicon values) are per camera and never shared or inherited, because each vidicon and telescope is unique; PR #1118 states every value in each entry, with the same numbers until a camera is measured. Operator ruling, second part: every analysis (realism, field-of-view distortion, rotation) is per camera; the realism cohort of each entry holds only its own camera's frames, and a sidecar gives its spacecraft | |
| #907 (was 4e) | **Closed (operator 2026-12-13): the plate scale is done (PRs #1118 and #1561), and #1612 holds the rest.** **Deferred (operator 2026-12-01).** GEOMED plate scale, beam-bend sign, reseau lattice, and a fixed DN scale with no exposure term; each is measured and stated per camera | |
| #1709 | **Done (PR #1727, 2026-12-27).** Draw the Voyager vidicon's compression at high signal | |
| #1700 | **Done (PR #1727, 2026-12-27).** **Affects every Voyager scene.** The four Voyager entries share a vidicon read noise of 0.25 DN per component that the 2026-07-17 realism match chose, fitted to a paired-difference sky sigma that reads about a third low on resampled GEOMED frames; set each camera's value from a cited source or a measurement ahead of the resample, and rerun the comparison with the resample texture on | |
| #1318 (was 4d) | **Done (PR #1727, 2026-12-27).** **Affects every Voyager scene with stars, which are drawn with undamaged cores.** The archive despike step changes a pixel within 2.5 raw px of the center of 64% of the Voyager 2 stars that peak 15 to 60 DN above the sky and 45% at 60 to 100 DN, often the brightest; CALIB and GEOMED carry the damage and the simulator does not draw it | |
| #1125 (was 4d) | **Done (PR #1727, 2026-12-27).** **Affects no current scene.** The vidicon residual image is shifted with wraparound, so a source at one edge puts its ghost on the opposite edge | |
| #1728 | **Done (PR #1727, 2026-12-27).** Draw the Voyager vidicon on its raw grid, then resample | |
| #1738 | **Done (PR #1753, 2026-12-28).** Measure Voyager sky noise, sky level, and banding | |
| #1750 | **Done (PR #1764, 2026-12-29).** Voyager wide-angle noise rises with the raw level | |
| #1751 | **Done (PR #1764, 2026-12-29).** Voyager sky level per frame and its large-scale pattern | |
| #1752 | **Done (PR #1761, 2026-12-29).** Place a limb frame's body where the real one sits | |
| #1760 | **Done (PR #1771).** Place a ring-plus-body frame's body where the real one sits | |
| #1762 | **Done (PR #1773).** Voyager narrow-angle noise and the raw level | |
| #1766 | **Done (PR #1775).** Voyager sky pattern depth on GEOMED tiles | |
| #1777 | **Done (PR #1778): the mesh's best-fit ellipsoid is measured, and the degree-2 term is left out of the relief.** Leave the ellipsoidal degree out of mesh relief | |
| #1765 | **Done (PR #1792).** Read a real Voyager frame's saturated pixels in the realism match | |
| #1774 | **Open (Priority 4 Useful); not started.** Measure the Voyager sky pattern on star fields | |
| #1432 (was 4d) | **Deferred (operator 2026-12-01).** The simulator cannot draw Voyager vidicon readout shear (a vidicon reads out over 48 x n seconds, so a moving target is sheared row by row), split out of #333 | |
| #935 (was 4e) | **Deferred (operator 2026-12-01).** The vidicon chain renders no fixed-pattern structure, so `vgiss` does not offer `fixed_pattern`; measure the residual pattern on calibrated frames before adding a stage | |

### Galileo

| Issue | Subject |
|---|---|
| #1246 (was 4a) | **Deferred (operator 2026-12-01) and unreleased; summed frames are readable on main, so more of them can be measured when it is taken up.** Galileo summed frames read 1.33 times the DN of full frames |
| #1256 (was 4a) | **Deferred (operator 2026-12-01).** Galileo star zero point unchecked at 40K, 400K, summed, and filter modes |
| #1215 (was 4d) | **Deferred (operator 2026-12-01); follows #979's Galileo frame-settings reader.** Simulated Galileo SSI frames show no stationary spikes |
| #1121 (was 4d) | **Deferred (operator 2026-12-01).** **Affects no current scene.** Galileo's shutter shading scales the light at every exposure, where the shutter adds a fixed exposure time that differs across the frame |
| #1169 (was 4d) | **Deferred (operator 2026-12-01); follows #979's Galileo frame-settings reader (the realism-twin criterion).** Simulated Galileo hot pixels ignore the camera's frame mode and the date: real 10K darks hold about 8x more hot pixels in 1992 than 1990 in the same mode, and about 6x more in the 8 2/3 s mode than the 60 2/3 s mode |
| #1278 (was 4d) | **Deferred (operator 2026-12-01).** **Affects no current scene.** On one 1992 sequence, real Galileo star frames smear 0.7 to 2 px at 0.2 s and 1 to 10 px at 0.8 s, mostly along lines, in a direction that holds within a frame and changes between frames; the C-kernels do not predict it and the simulator does not draw it |
| #1491 | **Deferred (operator 2026-12-01).** Measure the Galileo SSI PSF wing on real stars and adopt the form supported by its stars (per-camera wing form, operator 2026-12-03) |

### New Horizons

| Issue | Subject |
|---|---|
| #1134 (was 4d) | **Done (PR #1722, 2026-12-26).** **Affects LORRI frames drawn with its defaults, which draw 7 tail pixels of 8.** The serial tail writes one pixel fewer than its length, so a one-pixel tail draws nothing yet reports itself active |
| #1492 | **Done (PR #1722, 2026-12-26).** Measure the LORRI PSF wing on real stars and adopt the form supported by its stars (per-camera wing form, operator 2026-12-03) |
| #1255 (was 4a) | **Done (PR #1722, 2026-12-26).** LORRI realism spike fraction overshoots and its sky spread stays short |
| #848 (was 4d) | **Closed (operator 2026-12-13): closed into #1492.** **Deferred (operator 2026-12-01).** The LORRI PSF wing is too weak for the 4x4 cohort frames |
| #1730 | **Open (Priority 4 Useful).** Compare real and simulated star shapes in 2D and 3D |

### Other

| Issue | Subject | Why now |
|---|---|---|
| #78 (was X) | Craters drawn with the CraterMaker package: closed, not planned (operator 2026-12-02); the simulator's own crater field serves navigation testing | |
| #970 (was 1) | **Deferred (operator 2026-12-01).** **Decided: fix the camera models instead (SETI/rms-host-galileo#3, SETI/rms-host-cassini#4, SETI/rms-host-new-horizons#1, SETI/rms-host-voyager#2).** Decide whether to keep the simulated residual distortion for cameras where it is tiny (Cassini NAC and WAC at most 0.05 px, LORRI 0.2 px, Galileo 0.8 px, in the corners) | Measured on full-frame scenes, the residual moves fused answers by 0.002 px (WAC) to 0.09 px (Galileo SSI), as its coefficients predict, and changes no status or tier. Each camera keeps its simulated residual until its updated model is in the host SpinDoctor uses; then the star-field campaign is rerun and that camera's residual is removed or replaced, regenerating the scenes that use camera defaults. |
| #1402 (was 2) | **Deferred (operator 2026-12-01).** Measure limb roughness of the Galilean, Uranian, and Neptunian moons from the archive | |
| #1283 (was 2) | **Deferred (operator 2026-12-01).** **Affects the realism record's low-phase limbs; no verdict changes.** At very low phase the real and matched limbs are compared over different arcs: the real limb counts every point where the Sun is above the horizon just inside the silhouette, and the matched twin's lit test takes an exact half circle, so on N1634226853 (Tethys, 1.5 deg phase, the below-60 deg, over-400 px limb-peak bin) the real limb spans 230 deg against the twin's 180 deg. Decide lit-ness on both sides with one rule and re-measure the low-phase limbs | |
| #1284 (was 2) | **Deferred (operator 2026-12-01).** **Affects the realism record's limb widths of bodies larger than the frame; no verdict changes.** A matched twin larger than the frame is drawn centered, so in the directions the real limb occupies its limb lies off the frame and it gives no widths: N1484593951 and N1816644691 give none, and the 60-120 deg, over-400 px limb-width bin loses 4 of its 195 simulated widths. Place the twin where the real body sits in the frame and re-measure the frames that move | |
| #1057 (was 2) | **Deferred (operator 2026-12-01).** **Affects no current scene.** A Henyey-Greenstein asymmetry within rounding of 1 or -1 divides by zero in the ring renderer; cap it in the ring and haze rules | |
| #1399 (was 2) | **Deferred (operator 2026-12-01).** **Affects inner Saturnian moons above the ring plane.** The rings send no light onto simulated moons. Treat the rings as a secondary source using the ring photometry the simulator already draws, alongside #1398 | |
| #1231 (was 4a) | **Deferred (operator 2026-12-01).** The realism cohort holds resolved moons only from Cassini: every resolved moon in it is a Saturnian moon seen by the NAC or WAC, so the body statistics (limb peak, rise width, disc profile and photometric law) of the Galileo, Voyager, and LORRI cameras are unchecked, and the default law is untested on surfaces unlike the Saturnian icy moons; the one dark surface measured is Iapetus's dark terrain, on one frame. The study reads calibrated frames only, so Galileo and LORRI moon frames, which are raw DN, would not enter it. Add resolved-moon frames for every camera (Galileo, each Voyager camera, LORRI), extend the study to raw-DN frames, and add more high-phase and Iapetus dark-terrain Cassini frames | |
| #1429 (was 4a) | **Deferred (operator 2026-12-01).** Galileo and LORRI default star color coefficients from the measured color terms (Galileo SSI 0.30 to 0.39 mag per magnitude of B-V, LORRI 0.10 to 0.23), once #1247 lands | |
| #906 (was 4d) | **Deferred (operator 2026-12-01).** **Open (reopened by the operator 2026-12-02; PR #1168 did only its hot-pixel part).** **Hot-pixel part done (PR #1168): raw Cassini hot pixels scale with exposure and follow the truncated power law of the 2008 dark frames, Galileo's are per-mode constants, and calibrated Cassini products carry their own residual population fitted to the cohort's stationary spikes; charge-conserving bloom, the Cassini per-frame anti-blooming state, and the LORRI bloom contradiction remain.** Hot pixels ignore exposure; bloom discards charge; LORRI bloom contradiction | |
| #995 (was 4d) | **Deferred (operator 2026-12-01).** On a binned simulated frame the navigator's star blur, star box sizes, and per-pixel thresholds stay in unbinned pixels, and a `match_navigator` PSF is not divided by the binning. #993 (done) fixed only the faint-star limit, so none of these is covered yet. No committed scene or sweep sets binning; the realism twins do, with the catalog kernel | |
| #919 (was 4d) | **Deferred (operator 2026-12-01).** Ghosts translate with the scene; dust donuts move between scenes | |
| #1126 (was 4d) | **Deferred (operator 2026-12-01).** **Affects no current scene; the truth record only.** The frame-transfer smear records the mean of both pedestals where each pixel receives one | |
| #1131 (was 4d) | **Deferred (operator 2026-12-01).** **Affects no current scene.** The banding mode skips its dark step whenever the band amplitudes are zero, so a scene asking for the step alone gets nothing | |
| #1186 (was 4d) | **Deferred (operator 2026-12-01).** **Affects no current scene.** The hot-pixel power-law sampler rounds to the minimum amplitude for an index far below 1e-15 (the instrument entries use 0.94 to 1.0); compute the inverse CDF in log form | |
| #1135 (was 4d) | **Deferred (operator 2026-12-01).** **Affects no current scene.** The 8-bit contour quantization rounds 252 to 255 DN up and clips them to 255, a level off its step grid | |
| #1136 (was 4d) | **Deferred (operator 2026-12-01).** **Affects no render; the code and its description disagree.** A cosmic-ray streak or splatter deposits the sampled charge on every pixel of its footprint, where the docstrings and the guide call it the charge per event, and the catalog amplitudes were fitted with the per-pixel behavior | |
| #850 (was 4d) | **Deferred (operator 2026-12-01).** The DCT codec rebuilds values outside the ADC word | |
| #359 (was 4d) | **Deferred (operator 2026-12-01).** PSF error forms the simulator cannot render, for the agreement estimator | |
| #877, simulator part (was 4d) | **Deferred (operator 2026-12-01).** **Now the simulator half only (the navigator half is #1431).** Windowed frames | |
| #151 (was 4d) | **Deferred (operator 2026-12-01).** **Narrowed (operator 2026-12-02) to the check of the simulated star trail against the reference smear model.** Flux-correct star smear and smear authoring (deferred until the upstream PSF model supports it) | |
| #804 (was 4e) | **Deferred (operator 2026-12-01).** Noise keys inert on the vidicon and on calibrated frames | |
| #153, bootstrap and calibration-validation parts (was R) | **Part 1 dropped (operator, 2026-12-02): the navigator refits its confidence alphas and floors on real frames (#1361), and the simulator never tunes them, so there is no simulated starting guess.** Parts 2 and 3 stay; Part 3, the sweep check of the fitted formulas, follows #1361 | |
| #152 (was X) | Diffraction spikes: the issue marks itself lowest priority, and no navigation result depends on it yet | |
| #1543 (was 5) | **Deferred 2026-12-27: twins take one plate scale per frame.** **Affects no committed scene.** The production body geometry takes one kilometers-per-pixel scale for every body in a frame | |
| #1182 (was 2) | **Deferred 2026-12-27: developer speed only, held (operator 2026-12-10; survey table posted 2026-12-10); kept open to implement numba (operator 2026-12-13).** Survey slow routines for compiling with numba; the 2 s and 20 s render targets of #1127 wait on compiling the relief walk and the march | |
