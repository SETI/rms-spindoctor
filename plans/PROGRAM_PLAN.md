# SpinDoctor Program Plan

*The order in which to work every open issue outside the simulator plan, grouped into phases, with
the condition that ends each phase. Last reconciled 2026-11-22 against the open issue list.*

---

## Goal

An end user can take raw archival images from Cassini ISS, Voyager ISS, Galileo SSI, or New Horizons
LORRI and produce, locally or in the cloud, precisely navigated pointing, reprojected mosaics,
per-pixel geometry backplanes, PDS4 bundles, preview images and metadata, and updated SPICE pointing
kernels. Every accuracy and confidence number is backed by published evidence, and every capability
is documented.

## How to read this plan

- Each open issue outside the simulator has one row, in the order it should be worked. `Exit` marks an issue the phase's
  exit condition needs. The other issues in a phase belong to its subject and can land later without
  holding the phase open.
- A finished row stays in place and is marked **Done**, with its pull request.
- Phases marked parallel can run beside the others. Otherwise a phase starts when its predecessors'
  exit conditions are met, except that any row that waits on nothing can start early.
- The priority is the issue's own GitHub label.
- Simulator work is tracked separately, in `plans/SIM_IMPROVEMENT_PLAN.md`, and has no row here.
  That covers changes to the simulator, its tests, and its report. 2 issues whose fix is
  navigator or calibration work have a row in both plans, because the simulator plan also names
  them. They are marked below.

| Document | Role |
|---|---|
| `plans/SIM_IMPROVEMENT_PLAN.md` | The simulator's issues, in phases |
| `plans/ENGINEERING_PLAN.md` | Implementation detail for the issues here |
| `plans/VALIDATION_AND_CALIBRATION_PLAN.md` | Methodology and acceptance criteria for Phases 7 to 9. Binding where it overlaps this plan |
| `plans/COHORT_CURATION_PLAN.md` | How the image library grows |
| `plans/OPERATOR_PLAYBOOK.md` | The operator's pending decisions and sessions |
| `plans/archive/PROGRAM_PLAN_2026-11-17.md` | The previous program plan, by track, with the history of each issue |

The detail plans name the tracks of the previous plan. Track A is Phases 2 and 7 to 9, Track B is
Phases 2b to 6, Track C is spread over Phases 2 and 14, Track D is Phases 11 to 15, Track E is Phases
1 and 16, Track F is Phases 10, 10b, and 17, and Track S is the simulator plan.

## Principles

- **A trustworthy test comes before the change it judges.** Phases 1 and 2 come before the navigator
  changes that move answers.
- **Confidently wrong answers come before the agreement study.** A technique that reports a wrong
  answer with high confidence moves the disagreement the study measures.
- **The navigator is tuned on real frames only.** The simulator characterizes it.
- **The frozen stack waits for the benchmark.** The seven pull requests frozen on 2026-11-06 are
  measured on it before any of them merges.
- **No new library failures.** A change that moves answers is compared with `main` on the 75 library
  frames on the same machine. Six fail on `main`, each under an issue in Phase 1, 3, or 5.

## Issue count

481 issues are open on 2026-12-29. 389 of them have a row here, and the other 92 are
simulator work tracked separately. 142 finished issues are kept as rows.

## Phase 0: read every frame at the right time, pointing, and brightness

The host session owns this phase.

| Issue | Priority | Exit | Status | Subject |
|---|---|---|---|---|
| #949 | 2 Essential | yes | **Done (PR #1083)** | Cassini frames timed one exposure late (fixed by the rms-host-cassini rebuild) |
| #1087 | 2 Essential | yes | **Done (PR #1083)** | Restore released version floors for rms-oops and the hosts (last, after the releases) |
| #1039 | 3 Important | yes | **Done (PR #1083)** | Voyager 1 SODIUM images 40 times too dim in I/F |
| #1565 | 4 Useful |  | **Done (PR #1576)** | Voyager 1 GEOMED frames use Voyager 2's plate scale (upstream fix SETI/rms-host-voyager#45; then raise the floor) |
| #1088 | 2 Essential | yes |  | Install the rms-oops type 1 inverse in CI and fresh environments; waiting on SETI/rms-oops#243 (type 1 C-kernel inverse) merged and released, then a floor raise; delayed for a while (operator 2026-12-11) |
| #1085 | 2 Essential | yes |  | Voyager corrected C-kernels not seen through the host package |
| #1089 | 3 Important |  |  | Galileo dataset drops GO_0022 GARBLED and REPAIRED images |
| #1090 | 4 Useful |  |  | Check the host packages' published values in CI |
| #1208 | 4 Useful |  |  | Record the host's C-kernel facts in the metadata document and drop spice_ids |
| #628 | 4 Useful |  |  | Choose the source of the observation block's clock counts |

**Exit:** every camera is read through a released host package, the Cassini frames of #949 carry the right time, and a corrected kernel moves the pointing of the image it corrects.

## Phase 1: make a test failure mean something

| Issue | Priority | Exit | Status | Subject |
|---|---|---|---|---|
| #240 | 4 Useful |  | **Done (PR #833)** | Library coverage-matrix invariant |
| #820 | 2 Essential | yes | **Done (PRs #829, #1117)** | Dataset unit tests download from the live archive |
| #1757 | 2 Essential |  | **Done (PR #1758)** | Lint: mypy fails under numpy 2.6.0 (found on the CI run of #1755) |
| #1768 | 3 Important |  | **Done (PR #1769)** | Packaging: the numpy floor is older than the code type-checks against (found while fixing #1757) |
| #832 | 3 Important | yes | **Done (PR #1363)** | CI jobs hang for six hours or segfault in Qt tests (the simulator's #1123 removed the segfault; the per-test timeout stays open) |
| #867 | 3 Important | yes | **Done (PR #1364)** | Re-verify three truths the image stars contradict (operator check) |
| #338 | 3 Important | yes | **Done** | Highly-irregular exclusion discards a good terminator fit (operator decision) |
| #516 | 4 Useful |  | **Done (PR #1435)** | A root-ownership test that cannot fail |
| #1043 | 4 Useful |  | **Done** | run-all-checks runs pytest at -n auto |
| #391 | 4 Useful |  | **Done** | Pin ruff and the lint tools |
| #1194 | 4 Useful |  | **Done (PR #1293)** | Qt fixture test fails once in a full parallel run |
| #1640 | 3 Important |  | **Done (PR #1641)** | Turn off CodeRabbit's automatic reviews (operator 2026-12-14; automatic re-reviews spent the hourly quota) |
| #744 | 3 Important | yes |  | Two Galileo truths record the rotation-fitted answer (operator decision); waiting on the operator re-derives the two truths about the FOV center (PR #1373 has merged; they were fitted about the pixel origin) |
| #1165 | 5 Minor |  |  | Run the dataset tests in CI again once a reliable holdings source exists (after #1117; needs a holdings source more reliable than the live archive); waiting on a holdings source more reliable than the live archive |
| #547 | 3 Important |  |  | Written-product comparison runs against no frame |
| #814 | 5 Minor |  |  | Ring performance test runs close to its limit |
| #324 | 4 Useful |  |  | Run the agreement-estimator tests in CI |

**Exit:** the unit suite needs no network, no CI job hangs or crashes, and each of the 6 red library frames is fixed, re-pinned, or pinned red under an issue that owns it.

## Phase 2: build the benchmark that judges navigator changes

| Issue | Priority | Exit | Status | Subject |
|---|---|---|---|---|
| #1033 | 3 Important | yes | PR #1372 open | Cross-mission navigation benchmark; waiting on PR #1372 (tools and split, review answered): operator approval, and answers to its seven design questions before any scoring run |
| #727 | 3 Important | yes |  | Land the ring-truth curation campaign (not started, by operator decision of 2026-11-23); waiting on an operator decision to start it |
| #340 | 4 Useful |  |  | Cross-check records only a yes/no primary technique |
| #612 | 4 Useful |  |  | library_entry resolves the holdings root in its own order |

**Exit:** one command scores any branch against main on a fixed frame set split into tuning and held-out frames, for all four cameras, and the plans name it.

## Phase 2b (parallel): fix the navigator defects that wait on nothing

| Issue | Priority | Exit | Status | Subject |
|---|---|---|---|---|
| #1377 | 4 Useful |  | **Done (PR #1441)** | Tycho-2 stars on a magnitude-bin boundary are returned twice (found by the CodeRabbit CLI on #1360) |
| #1378 | 4 Useful |  | **Done (PR #1441)** | Star overlap scan stops before stars with larger PSFs (found by the CodeRabbit CLI on #1360) |
| #1384 | 5 Minor |  | **Done (PR #1441)** | Star catalog queries write photometry fields onto the YBSC catalog's own records (found by the CodeRabbit CLI on #1368) |
| #1385 | 4 Useful |  | **Done (PR #1441)** | A corrected UCAC4 star keeps the PSF window of its uncorrected magnitude (found by the CodeRabbit CLI on #1368) |
| #1386 | 4 Useful |  | **Done (PR #1441)** | Bright YBSC and Tycho-2 references outside the camera range never reach the saturation correction (found by the CodeRabbit CLI on #1368) |
| #1387 | 4 Useful |  | **Done (PR #1441)** | Duplicate stars across right ascension zero survive the catalog merge (found by the CodeRabbit CLI on #1368) |
| #1388 | 5 Minor |  | **Done (PR #1441)** | The radec_movement catalog query test passes with zero movement (found by the CodeRabbit CLI on #1368) |
| #1389 | 4 Useful |  | **Done (PR #1441)** | Stars within half a pixel of the extended frame's edge are dropped though their PSF fits (found by the CodeRabbit CLI on #1368) |
| #1443 | 4 Useful |  | **Done (PR #1479)** | Reference stars past a frame edge are cut by their own larger PSF windows (found by PR #1441 (#1385/#1386)) |
| #1401 | 4 Useful |  | **Done (PR #1404)** | Body-shape limb residuals use rounded readings of their sources (filed from the simulator session on sim PR #1380) |
| #1408 | 3 Important |  | **Done (PR #1411)** | The navigator's models ignore the observation's configuration (filed by the simulator session (sim #1409 waits on it)) |
| #1426 | 4 Useful |  | **Done (PR #1696)** | Public way to derive a Config with one more override layer (asked for by the simulator session (sim PR #1424)) |
| #1395 | 5 Minor |  | **Done (PR #1396)** | Unicode punctuation and unqualified references in the catalog package (found by the CodeRabbit CLI on sim #1366 (code from #1360)) |
| #1146 | 2 Essential |  | **Done (PR #1383)** | StarFieldFromCatalogNav loses its sources to hot pixels and cosmic rays on raw star fields (found by the simulator; handed over 2026-11-29) |
| #1148 | 3 Important |  | **Done (PR #1479)** | A quantized 8-bit sky measures zero noise and the star model then draws no stars (found by the simulator; handed over 2026-11-29; check whether #1330's count floor (#1269) already fixes it) |
| #591 | 3 Important | yes | **Done (PR #1167)** | Sparse ring pre-check can skip a frame with rings (started 2026-11-23 at the operator's request) |
| #787 | 3 Important | yes | **Done (PR #1244)** | Star model emits nothing when its noise estimate is zero |
| #400 | 2 Essential | yes | **Done (PR #1243)** | Ensemble merge and tiers on anisotropic covariances |
| #994 | 4 Useful |  | **Done (PR #1441)** | Catalog lists a star on a magnitude-bin edge twice |
| #815 | 4 Useful |  | **Done (PR #1694)** | Classifier reads the peak before filling marker pixels |
| #824 | 4 Useful |  | **Done (PR #1694)** | Calibrated blocks default their marker to NaN, products use 0 |
| #1207 | 3 Important |  | **Done (PR #1250)** | Star refinement and blob centroids count lost lines as zero-valued data (found by the simulator; star and blob counterpart of #1164) |
| #1245 | 3 Important |  | **Done (PR #1276)** | Star techniques count predicted stars in unread lines as missing (found by #787's fix) |
| #1275 | 4 Useful |  | **Done (PR #1330)** | Star field's wide-offset fallback anchors on stars in unread lines (found by #1245's fix) |
| #1249 | 3 Important |  | **Done (PR #1282)** | Navigate truncated readouts whose read lines hold features (operator 2026-11-26, after #1245) |
| #1279 | 3 Important |  | **Done (PR #1694)** | Background gradient, ring annulus, body detection and Titan fit read unread lines as data (found by #1249's fix) |
| #1431 | 3 Important |  | **Done (PR #1694)** | Decline a windowed frame only on missing data inside its commanded window (navigator half of #877) |
| #1466 | 4 Useful |  | **Done (PR #1694)** | Star-field answer shifts by up to 0.44 px with where lost lines fall (found by the simulator session on sim PR #1437) |
| #1280 | 4 Useful |  | **Done** | Measure min_read_line_frac for Galileo SSI, Voyager ISS and New Horizons LORRI (found by #1249's fix) |
| #1251 | 3 Important |  | **Done (PR #1328)** | Noise, cosmic-ray and edge images count lost lines as data (found by #1207's fix) |
| #1253 | 4 Useful |  | **Done (PR #1328)** | Star detection can lock onto a filled missing pixel (found by #1250's review fixes) |
| #1355 | 4 Useful |  | **Done (PR #1479)** | Wide-offset star anchors skip bright stars predicted on missing rows (found by the CodeRabbit CLI on #1348's main merge (code from #1330)) |
| #1325 | 5 Minor |  | **Done (PR #1328)** | Image-quality check misreads missing pixels under some marker and blank settings (found by the CodeRabbit CLI on #1308's main merge (code from #1282)) |
| #1210 | 3 Important |  | **Done (PR #1304)** | UCAC4 stars at V 8-9 keep magnitudes 0.5-0.9 mag too faint (found by the #130 star-limit measurement) |
| #1257 | 3 Important |  | **Done (PR #1304)** | UCAC4 stars use the aperture magnitude as Johnson V (found by the simulator's #1252 zero-point measurement) |
| #1310 | 3 Important |  | **Done (PR #1331)** | Saturation candidates past the star limit stay in the star list (found by #1304's review) |
| #1337 | 3 Important |  | **Done (PR #1348)** | Nav: Star centroids are biased on saturated star cores (found by the simulator's star_offset_fine sweeps (sim #1338)) |
| #1350 | 3 Important |  | **Done (PR #1368)** | Nav: The Cassini saturation flag misses clipped pixels at the 95 e-/DN gain state (found by the simulator's #854 measurement; also summed-frame edge columns) |
| #1336 | 4 Useful |  | **Done (PR #1360)** | Split catalog.py, now over the 1,000-line module limit (found by #1333's review fixes) |
| #1324 | 5 Minor |  | **Done (PR #1479)** | Cassini star-limit measurement cannot read a remote holdings root (found by the CodeRabbit CLI on #1282's main merge (code from #1304)) |
| #1327 | 3 Important |  | **Done (PR #1333)** | Cassini star photometry depends on its own color term and one budget-capped frame (found by #1326's re-measure; NAC c -0.47 +- 0.07 without the capped frame) |
| #1343 | 4 Useful |  | **Done (PR #1356)** | Nav: The Cassini star limit ignores the shutter offset (found by the simulator's #1230 review; 0.85 mag at 5 ms on the NAC) |
| #1312 | 3 Important |  | **Done (PR #1332)** | A lone-star match on a moon's limb becomes the primary technique (found by the #1304 check; expected failure there) |
| #1302 | 2 Essential |  | **Done (PR #1308)** | Cassini moon frames answer confidently on a false lone-star match (found by #1257's Cassini limit; N1669606966 16.7 px off at 0.92) |
| #1296 | 5 Minor |  | **Done (PR #1479)** | Star-limit fit leaves out UCAC4 stars brighter than V 9.5 that the reduction now corrects (found by #1257) |
| #1297 | 5 Minor |  | **Done (PR #1331)** | Star overlap marking compares magnitudes with a signed difference (found by #1257's CLI review) |
| #1263 | 3 Important |  | **Done (PR #1698)** | Voyager 1 star width is still the 3.0 px placeholder (left by #1234; remaining navigator part of #342) |
| #1321 | 3 Important |  | **Done (PR #1415)** | Archive despike removes Voyager star cores the navigator detects and centroids (found by the simulator's #1259 PSF measurement (sim #1318)) |
| #1269 | 4 Useful |  | **Done (PR #1330)** | Noise estimate scales with a cosmic ray on a constant background (found by the CodeRabbit CLI on #1244's code; real frames clear of it) |
| #1270 | 5 Minor |  | **Done (PR #1326)** | Star-field noise floor uses the step to a clipped outlier (found by the CodeRabbit CLI on #1234's tools; before the #1263 rerun) |
| #1271 | 5 Minor |  | **Done (PR #1326)** | Star-field pointing refines one tier and ignores its window (found by the CodeRabbit CLI on #1234's tools; before the #1263 rerun) |
| #1272 | 4 Useful |  | **Done (PR #1326)** | Star-limit fit reports undefined and failed fits as values (found by the CodeRabbit CLI on #1234's tools; before the #1263 rerun) |
| #1264 | 3 Important | yes | **Done (PRs #1266, #1265, #1274)** | Prose check misses most verbs before "no" (found in #1234's prose pass) |
| #1353 | 4 Useful |  | **Done (PR #1359)** | Prose check misses "is no" plus a noun (operator flagged "is no lone star" on #1332, 2026-11-29) |
| #577 | 4 Useful |  | **Done** | Restore the observation center RA/Dec accessor (fixed on main by #580; closed 2026-12-23) |
| #579 | 5 Minor |  | **Done (PR #1708)** | Logged smear summary reads zero for a rolling frame |
| #1419 | 4 Useful |  |  | Find the limb-fit sources for the body-shape rows without one (filed at the operator's request on approving sim PR #1380) |
| #1423 | 3 Important |  |  | Technique tuning is shared by the whole process, not per observation (found by CodeRabbit on PR #1411) |
| #1150 | 4 Useful |  |  | StarUniqueMatchNav answers 114 px off at 0.70 confidence, unflagged, on a stars-plus-body frame (found by the simulator; handed over 2026-11-29) |
| #1712 | 4 Useful |  |  | Source-image filter: treat read pixels it cannot measure as unread (found by the CodeRabbit CLI on PR 1694) |
| #1713 | 4 Useful |  |  | BodyLimbNav moves about 0.1 px when lost lines run along the limb (filed at the operator's request from PR 1694's limb test) |
| #1714 | 4 Useful |  |  | Stars centered on a single lost row fail the isolation test (found by the CodeRabbit CLI on PR 1694) |
| #1723 | 4 Useful |  |  | Disc coverage and star pair budget count unread predictions (raised by the Codex review of PR 1694) |
| #1281 | 3 Important |  |  | RingEdgeNav answers 1.5 px off a 19-star consensus at medium tier on N1719311354 (found by #1249's sweep) |
| #1334 | 3 Important |  |  | Star photometry fit takes crowded, dust-reddened galactic-plane frames at face value (found by #1333's outlier check (N1864202428_1, M7 at b -4.5 deg)) |
| #1309 | 3 Important |  |  | Limb fit answers 2.6 px off at high phase with 0.81 confidence on N1597846115_2 (found by #1302's investigation) |
| #1303 | 3 Important |  |  | Cassini methane-filter star field loses its stars under the narrow-filter limit (found by #1257's Cassini limit) |
| #1295 | 4 Useful |  |  | APASS V and B-V carry most of LORRI's remaining star zero-point scatter (found by #1257) |
| #1298 | 3 Important |  |  | LORRI 1X1 frames lose star answers with the joint color term (found by #1257) |
| #1299 | 4 Useful |  |  | Cassini star limit ignores the extra noise of long exposures (found by #1257) |
| #1300 | 4 Useful |  |  | Star-limit fit reads narrow filters' offsets too bright (found by #1257) |
| #1311 | 3 Important |  |  | Voyager 1 star photometry is scaled from Voyager 2, not measured (the remaining Voyager 1 part of #130) |
| #1322 | 3 Important |  |  | Voyager stars are elongated but modeled round with one width (found by the simulator's #1259 PSF measurement (sim #1319)) |
| #749 | 4 Useful |  |  | Multi-body exclusion counts results, not bodies in frame |

**Exit (met):** the issues marked exit are closed, and each change is measured on the library with no new failure.

## Phase 3: make the disc and ring correlations right, or flagged when they are not

| Issue | Priority | Exit | Status | Subject |
|---|---|---|---|---|
| #912 | 3 Important |  | **Done (PR #946)** | Correlation FFTs run at slow sizes; fast-length padding is about 4.7x faster (from the simulator plan, 2026-11-29) |
| #930 | 3 Important |  | **Done (PR #946)** | Correlation peak suppression and PSR ignore FFT wrap-around (from the simulator plan, 2026-11-29) |
| #943 | 4 Useful |  | **Done (PR #974)** | A NaN correlation quality makes candidate selection order-dependent (from the simulator plan, 2026-11-29) |
| #944 | 4 Useful |  | **Done (PR #999)** | The NCC overlap floor flips a lag's validity on rounding ties (from the simulator plan, 2026-11-29) |
| #929 | 2 Essential |  | **Done (PR #1003)** | Correlation refinement clamps at 0.5 px from the integer peak (from the simulator plan, 2026-11-29) |
| #1147 | 3 Important |  | **Done (PR #1691)** | The disc correlation discards correct answers within 2 px of its search limit (found by the simulator; handed over 2026-11-29) |
| #791 | 2 Essential | yes | **Done (PR #1053)** | Disc refinement stops at its half-pixel window |
| #1044 | 3 Important | yes | **Done (PR #1379)** | Auto mode prefers a pass that found no peak |
| #1048 | 3 Important | yes | **Done (PR #1376)** | Gradient correlation reads the sensor margin |
| #1061 | 2 Essential | yes | **Done (PR #1691)** | Flag answers that stop at the refinement window edge |
| #1055 | 3 Important | yes | **Done (PR #1376)** | Disc locks 145 px off on an Iapetus frame |
| #1065 | 3 Important | yes | **Done (PR #1376)** | Noise lock reported as a success on a dark frame |
| #1050 | 3 Important | yes | **Done (PR #1379)** | Unmodeled bright structure pulls the disc correlation |
| #126 | 2 Essential |  | **Done (PR #1373)** | Rotation search cost (mostly done by #1042) |
| #1040 | 3 Important | yes | **Done (PR #1373)** | Rotation search misses a planted roll |
| #1164 | 3 Important |  | **Done** | Disc correlation lands up to half a pixel off when lost slices cross the disc (found by the simulator; fixed on main by #1694, closed 2026-12-26; the remaining 0.22 px is #1110) |
| #483 | 3 Important | yes |  | Re-pin the frames moved by the shift-equivariance fix (operator decision; after #791); waiting on an operator decision |
| #1720 | 4 Useful |  |  | Disc refinement low-pass treats read boundaries unevenly (raised by the GitHub CodeRabbit review of PR 1694; measure the bias first) |
| #1400 | 3 Important |  |  | Unmodeled bright structure still pulls the disc answer (operator 2026-11-30: #1379 keeps the wider sigma; this tracks the pull) |
| #482 | 3 Important |  |  | Disc misses by up to 1 px on a weak axis |
| #997 | 3 Important |  |  | A constant brightness offset can reject every shift |
| #1002 | 3 Important |  |  | Annulus whole-pixel answers left unmarked |
| #585 | 4 Useful |  |  | Quality metric's background is 20x the search window |
| #941 | 3 Important |  |  | Quality metric has no minimum background size (with #585) |
| #951 | 4 Useful |  |  | Annulus answer flips under a 1e-8 s time change |
| #1706 | 3 Important |  |  | RingAnnulusNav passes a flat-ridge result as non-spurious with a tight sigma (found by PR 1694's N1486991973_1 tier diagnosis) |
| #1182 | Defer |  |  | Survey slow routines for compiling with numba (covers #126; first candidate is the relief render (#1127 folded in); also in the simulator plan) |
| #945 | 3 Important |  |  | Refine candidates on a window at a fast length (after #791) |
| #1558 | 4 Useful |  |  | Peak scoring builds a full-frame distance array for a 5 px window (from the simulator speed survey) |
| #1049 | 5 Minor |  |  | Signed lag misreads the midpoint of an odd surface |
| #1200 | 3 Important |  |  | Disc correlation's spurious flag hinges on a near-tie at its coarsest level (found by the simulator) |

**Exit:** an answer that stops at its window edge is flagged, the known wrong locks (#1055, #1065) are refused, the rotation search finds a planted roll, and the frames of #483 are re-pinned.

## Phase 4a: navigate on every star the frame shows (frozen stack)

Phases 4a to 4c hold the seven PRs frozen on 2026-11-06 (#766, #773, #774, #779, #782, #784, #789). They wait for Phase 2.

| Issue | Priority | Exit | Status | Subject |
|---|---|---|---|---|
| #622 | 2 Essential | yes | **Done (PR #754)** | Sparse star field accepts a thin solution |
| #623 | 2 Essential | yes | **Done (PR #754)** | One star counted as two witnesses |
| #639 | 2 Essential | yes | **Done (PR #754)** | Star centroid measures a brighter neighbor |
| #621 | 2 Essential | yes |  | Star techniques refuse half the F ring frames |
| #764 | 3 Important | yes | PR #766 open | Cosmic-ray hits crowd out the stars; waiting on the Phase 2 benchmark (PR #766 frozen since 2026-11-06) |
| #836 | 3 Important | yes | PR #766 open | Catalog stars emitted twice under one feature ID; waiting on the Phase 2 benchmark (PR #766 frozen since 2026-11-06) |
| #768 | 3 Important | yes | PR #774 open | Predicted star smear wrong in length and direction; waiting on the Phase 2 benchmark (PR #774 frozen since 2026-11-06) |
| #765 | 3 Important | yes | PR #773 open | Centroids land at random points along a streak; waiting on the Phase 2 benchmark (PR #773 frozen since 2026-11-06) |
| #769 | 3 Important | yes | PR #782 open | WAC spoke frames refused with measurable faint stars; waiting on the Phase 2 benchmark (PR #782 frozen since 2026-11-06) |
| #785 | 3 Important |  |  | WAC answers near the search margin zeroed |
| #830 | 3 Important |  |  | One offset window per camera for every technique |
| #852 | 3 Important |  |  | One clipped star decides the StarRefineNav fit |
| #880 | 3 Important |  |  | Which stars judge the absent-star test (operator decision); waiting on an operator decision |
| #844 | 3 Important |  |  | Ground the lone-star brightness bound in photometry |
| #835 | 3 Important |  |  | Success at 4.9 px error under 6 px catalog scatter |
| #862 | 4 Useful |  |  | Coincidental two-star pair answered 35.7 px wrong |
| #780 | 4 Useful |  |  | Faint ring-background star refused with a near rival |
| #771 | 4 Useful |  |  | Pass 2 credits stars a streak box reaches from a wrong prior |
| #781 | 4 Useful |  |  | Record the star field's set-aside source count |
| #772 | 4 Useful |  |  | Split _star_helpers.py |
| #1663 | 4 Useful |  |  | Star query box misses stars along the field edges (found by the simulator session on sim PR 1637; no production frame affected at today's margins) |

**Exit:** each star change is measured on the benchmark, the frozen star PRs are merged or closed, and the F ring movie refusals of #621 are solved or shown unsolvable.

## Phase 4b: navigate resolved ring edges without confident wrong locks (frozen stack)

| Issue | Priority | Exit | Status | Subject |
|---|---|---|---|---|
| #1149 | 3 Important |  | **Done** | Ring edges on a whole-system WAC frame answer 3 to 5 sigma off, mostly from the simulated hot pixels (from the simulator plan; closed, its cause was the old simulated hot pixels) |
| #476 | 3 Important | yes | **Done (PR #756)** | Ring edges return the shift they are given |
| #755 | 2 Essential | yes | PR #766 open | Along-edge error reported at sub-pixel sigma; waiting on the Phase 2 benchmark (PR #766 frozen since 2026-11-06) |
| #373 | 3 Important | yes | PR #779 open | Coarse seed robust to competing edges; waiting on the Phase 2 benchmark (PR #779 frozen since 2026-11-06) |
| #346 | 2 Essential | yes |  | Wrong-ring-feature locks (closes when the family does) |
| #822 | 2 Essential | yes |  | NAC spoke frames navigate on no sharp edge |
| #778 | 3 Important | yes |  | Cassini Division edges aliased onto B ring texture |
| #566 | 2 Essential | yes |  | Recalibrate the annulus acceptance for 10-1000 km/px |
| #316 | 2 Essential | yes |  | Ring orbit uncertainty priced as fully correlated (operator decision); waiting on an operator decision |
| #1144 | 2 Essential |  |  | RingEdgeNav follows an eccentric ringlet the catalog holds circular, 7 px off at high tier (found by the simulator; handed over 2026-11-29) |
| #1152 | 3 Important |  |  | RingEdgeNav fits both edges of a narrow gap the image resolves only near the ansa (found by the simulator; handed over 2026-11-29) |
| #1145 | 4 Useful |  |  | A saturated ring edge is read about 0.06 px farther out than unsaturated, beyond the reported sigma (found by the simulator; handed over 2026-11-29) |
| #1643 | 3 Important |  |  | RingEdgeNav fails beyond 24 px of planted offset on the 20 km/px ring scene (filed by the simulator session from sim PR 1638's ring_offset_wide sweep; candidate cause 373) |
| #1656 | 3 Important |  |  | RingEdgeNav locks to the pixel grid on straight ring edges (sawtooth up to 0.42 px) (found by the simulator session on sim PR 1645) |
| #1655 | 2 Essential |  |  | Ring edge emission stops at 25 km/px for Saturn: re-measure the limit (filed by the simulator session at the operator's direction; separate scale from the re-lock failures (346, 373, 1643)) |
| #1705 | 4 Useful |  |  | RingEdgeNav weights each edge by its feature's worst orbit, and its coarse search ignores orbit uncertainty (found by the nav diagnosis of #1693's study; held) |
| #1710 | 3 Important |  |  | RingEdgeNav understates its along-edge sigma on weakly curved edges (found while re-measuring PR 1694's simulator tier) |
| #1718 | 4 Useful |  |  | RingEdgeNav and BodyLimbNav credit edge length that is not read (raised by CodeRabbit reviews of PR 1694; needs the length terms refitted) |
| #1605 | 4 Useful |  |  | Ring catalogs: carry an uncertainty for each orbit element (filed by the simulator session for sim #1598 at the operator's request) |
| #1617 | 4 Useful |  |  | Ring catalog: add the published uncertainty of every orbit element (filed by the simulator session at the operator's request; key names follow 1605; for sim #1598) |
| #1644 | 4 Useful |  |  | Ring feature extent and radius filter leave out radial modes and the edge's radial interval (filed by the simulator session from CodeRabbit on sim PR 1637; claims checked on main) |
| #1665 | 3 Important |  |  | Ring-edge features include pixels inside the planet's shadow (found by the simulator session on sim PR 1637; checked on main) |
| #1092 | 3 Important |  |  | Ring-edge vertices at border-pixel centers |
| #761 | 3 Important |  |  | A ring outer edge 34 km off the catalog |
| #770 | 3 Important |  |  | 2009 NAC spoke movies 2.5-3.6 px from the bundle |
| #760 | 4 Useful |  |  | WAC spoke movies barely better than SPICE |
| #567 | 3 Important |  |  | Correlation picks the basin, edge polishes |
| #831 | 4 Useful |  |  | Bound the ring-edge basin tolerance |

**Exit:** no held-out benchmark frame reports a confident wrong ring answer, and resolved catalog edges are navigated at coarse scales too.

## Phase 4c: fuse only answers that agree (frozen stack)

| Issue | Priority | Exit | Status | Subject |
|---|---|---|---|---|
| #767 | 3 Important | yes | **Done (PR #784)** | Results fused only through the pixel floor |
| #1232 | 3 Important |  | **Done (PR #1347)** | A capped single-star answer lowers a shared star witness's confidence (found by #130's measurement; settle with #767 and #784) |
| #762 | 3 Important | yes | PR #766 open | Conflicted pass 1 keeps StarRefineNav from testing; waiting on the Phase 2 benchmark (PR #766 frozen since 2026-11-06) |
| #783 | 3 Important | yes |  | Distant pairs still fused inside the pixel floor |
| #786 | 3 Important | yes |  | One- or two-star geometry-seeded refine counts as a witness |
| #841 | 3 Important | yes |  | Wide-sigma one-star answer merges disagreeing witnesses |
| #864 | 3 Important | yes |  | Collapsed star set represented by a looser fit |
| #866 | 3 Important | yes |  | Re-pin the sidecars the stack moves (last) |
| #865 | 4 Useful |  |  | Three F ring frames refused on ring-star conflicts |
| #394 | 4 Useful |  |  | Shape-lock veto trusts a star fix that may be wrong |
| #869 | 5 Minor |  |  | Leave-out log line does not say which rule acted |
| #1776 | 3 Important |  |  | Ensemble: fusion changes when the technique answers do not (found on the simulator scene vgiss_1_nac_disc (PR 1764)) |
| #1357 | 3 Important |  |  | Settlement counts star-field inliers the refit gave zero weight (found by the CodeRabbit CLI on #1347's last main merge) |

**Exit:** no benchmark frame fuses statistically distant answers or counts one witness twice, and the library pins match the merged code.

## Phase 5: remove the limb bias and the confident wrong body answers

| Issue | Priority | Exit | Status | Subject |
|---|---|---|---|---|
| #1099 | 3 Important | yes | **Done (PR #1459)** | Overlapping body templates leave a dark outline |
| #859 | 3 Important |  | **Done** | Vertices beside missing-data edges still fitted (fixed on main by #1694; closed 2026-12-26) |
| #861 | 4 Useful |  | **Done** | Tethys limb 2-3 km inside its ellipsoid |
| #1589 | 3 Important |  | **Done (PR #1743)** | BodyLimbNav reports an 11.6 px crescent miss as a success (found by the simulator session on sim #1585) |
| #1512 | 3 Important |  | **Done** | BodyLimbNav fits a limb on a Galileo frame Jupiter fills (fixed for its frame by #1724; straight limb arcs rank-1 in #1743; closed 2026-12-27; the sky check is #1744) |
| #1604 | 3 Important |  | PR #1755 open | Limb km-per-pixel scale counts off-silhouette samples as zero (found by the simulator session on sim #1603) |
| #790 | 2 Essential | yes | PR #1755 open | Shape-lock veto misses confident wrong answers (reproduced by the simulator's #1062 (closed 2026-12-09)) |
| #1110 | 2 Essential | yes |  | Lambert template biases body techniques on lunar-Lambert bodies |
| #321 | 2 Essential | yes | PR #789 open | Partial-arc limb fits biased inward by 2 px; waiting on the Phase 2 benchmark (PR #789 frozen since 2026-11-06) |
| #747 | 3 Important | yes |  | Polarity check keys on an unreliable convergence flag |
| #150 | 3 Important | yes |  | Limb fit's offset from the image edge |
| #128 | 3 Important | yes |  | Robust limb navigation redesign |
| #447 | 3 Important | yes |  | Body techniques do not return the shift they are given (held for #128); waiting on #128 |
| #223 | 2 Essential | yes |  | Terminator fit is degenerate and unvalidated |
| #1103 | 4 Useful | yes |  | Confident limb answer a pixel wrong under blur |
| #1382 | 3 Important |  |  | Nav: The body model's lit-weighted centroid counts the night-side pedestal (found by the simulator's #1106; handed over 2026-11-30); waiting on #1110 (template photometry); the fixed pedestal becomes predicted planetshine and ringshine (navigator decision 2026-11-30) |
| #1365 | 4 Useful |  |  | Nav: BodyBlobNav lands 3.6 px off unflagged on one crescent draw (found by the simulator's #1201; handed over 2026-11-29); waiting on re-measure after #1382; outlier masked by the pedestal bias |
| #1460 | 5 Minor |  |  | A nearer body with no disc leaves the farther body untrimmed at its limb (found by the CodeRabbit CLI on #1459) |
| #1500 | 4 Useful |  |  | Lambert floor on limb pixels ignores silhouette coverage (found by the CodeRabbit CLI on #1459) |
| #1756 | 4 Useful |  |  | BodyBlobNav: read the blob feature's shape covariance (found while fixing #790) |
| #860 | 3 Important |  |  | Saturn limbs 4-9 px off on rev 36-37 frames |
| #350 | 4 Useful |  |  | Resolved-body library frames 2 px off |
| #288 | 2 Essential |  |  | Library regression: 6 of 75 frames disagree (closes when the others do) |
| #858 | 3 Important |  |  | Visible-limb altitude by body and wavelength |
| #878 | 3 Important |  |  | Calibrate that altitude from a full Cassini run |
| #857 | 4 Useful |  |  | Saturn's visible-limb table misses filter, latitude, season |
| #855 | 4 Useful |  |  | Summary overlay draws the silhouette, not the placed limb |
| #1216 | 3 Important |  |  | Cassini navigation fits Tethys and Rhea against radii 1-3 km too large (found by the simulator; the likely cause of #861; operator 2026-12-01: nav and sim both take every body's radii from the body-shape table; #861 merged in) |
| #975 | 4 Useful |  |  | BodyBlobNav up to 36 px off, not flagged |
| #1190 | 4 Useful |  |  | A body with unmodeled thick haze navigates 8-10 px off at medium confidence (found by the simulator) |
| #25 | 3 Important |  |  | Blur the model for high-resolution bodies |
| #748 | 4 Useful |  |  | Separate overflow limit for a witness blob (operator decision); waiting on an operator decision |
| #282 | 5 Minor |  |  | Limb sub-pixel ripple |
| #1590 | 3 Important |  |  | Limb fit error depends on the sub-pixel offset above 30 deg phase (found by the simulator session on sim #1588) |
| #1670 | 3 Important |  |  | Limb-fit floor on simulated frames rose to 0.30 px and is not monotonic (found by the simulator session; since #1530) |
| #1744 | 4 Useful |  |  | BodyLimbNav: check for sky outside a fitted limb (follow-up to #1512) |

**Exit:** limb answers agree with strong star solutions without a systematic inward offset on the benchmark, and no body technique reports a confident wrong answer there.

## Phase 6 (parallel): finish Titan haze navigation

| Issue | Priority | Exit | Status | Subject |
|---|---|---|---|---|
| #1375 | 3 Important |  | **Done** | Check TitanHazeNav on real frames against the brighter, forward-peaked haze (raised by the simulator's #1374 characterization) |
| #407 | 2 Essential | yes |  | Ratify the Titan decisions and curation artifacts (operator decision); waiting on an operator decision |
| #403 | 3 Important | yes |  | Size the arc ray reach by where the limb can be |
| #404 | 3 Important | yes |  | Size-relative arc-residual limit |
| #399 | 3 Important | yes |  | Voyager Titan validation cohort |
| #405 | 3 Important | yes |  | Titan library growth |
| #1406 | 4 Useful |  |  | BodyLimbNav locks 10 to 42 px off on a haze limb over a black base (found by the simulator session on sim #1405) |
| #1407 | 3 Important |  |  | TitanHazeNav states a sigma 2 to 3 times smaller than its real-frame error (found by the #1375 measurement) |
| #1564 | 4 Useful |  |  | TitanHazeNav along-track fit 1 px off on a Titan-like haze (reported by the sim session; bias, beside #1407's sigma) |
| #1740 | 3 Important |  |  | Nav: A Voyager 1 Titan frame stopped navigating (found while curating the Voyager library frames for #1161 (C3487016_GEOMED)) |
| #401 | 4 Useful |  |  | Extreme phase above 150 degrees |
| #402 | 4 Useful |  |  | Ring-occlusion translucency |
| #594 | 4 Useful |  |  | Compute the sunward direction directly |
| #397 | 3 Important |  |  | Self-calibrated haze-radius table |
| #398 | 4 Useful |  |  | Methane surface-window refinement |

**Exit:** #407 is ratified, large well-framed Titans keep their rays, and the Voyager cohort and the library both cover Titan.

## Phase 7 (parallel): grow the image library and run real images in CI

| Issue | Priority | Exit | Status | Subject |
|---|---|---|---|---|
| #172 | 2 Essential | yes |  | First-stage curated library |
| #174 | 2 Essential | yes |  | Autonomous-nav integration tests and baselines |
| #229 | 3 Important | yes |  | Real-image CI tier per PR, full suite on a schedule |
| #235 | 2 Essential | yes |  | Library: 20 per camera, 120 in all |
| #1677 | 4 Useful |  |  | Identify library sidecar frames by dataset and image name (before #235, so new sidecars take the new form) |
| #871 | 4 Useful |  |  | No sidecar expects RingAnnulusNav as primary |
| #1721 | 4 Useful |  |  | Cohort Stage D publishes an offset not shown at the vote (raised by the GitHub CodeRabbit review of PR 1694; predates it) |
| #319 | 3 Important |  |  | Opposed-ansae ring geometry coverage |
| #239 | 3 Important |  |  | Curate sub-5 px bodies as expected failures |
| #494 | 4 Useful |  |  | Cassini BOTSIM pairs defined two ways |

**Exit:** at least 20 library images per camera and 120 in all, and a real-image tier runs on every PR.

## Phase 8: measure accuracy from independent methods that agree

| Issue | Priority | Exit | Status | Subject |
|---|---|---|---|---|
| #558 | 2 Essential | yes |  | Keep confidently wrong locks out of the anchor (needs Phase 4b) |
| #322 | 3 Important | yes |  | Cross-body limb errors correlate |
| #361 | 3 Important | yes |  | Disc resolution floors the limb-disc coupling |
| #358 | 3 Important | yes |  | Selection effect of the reliability checks |
| #360 | 4 Useful | yes |  | Decide on a survivorship correction |
| #225 | 2 Essential | yes |  | Cross-technique agreement study |
| #226 | 3 Important | yes |  | Reprojection-consistency check |
| #759 | 3 Important |  |  | WAC difference from the F ring bundle |
| #561 | 3 Important |  |  | FOV twist cohorts |

**Exit:** pairwise agreement statistics over real frames are published, with the confidently wrong families closed or their frames left out.

## Phase 9: anchor confidence and uncertainty in real frames

| Issue | Priority | Exit | Status | Subject |
|---|---|---|---|---|
| #793 | 3 Important |  | **Done** | Calibration campaign was fitted on the broken limb-relief and mesh renderers (superseded by #1361) |
| #874 | 4 Useful |  | **Done** | Re-run the calibration limb scenes under the simulated overflow limits (superseded by #1361) |
| #942 | 3 Important |  | **Done** | Disc and ring confidence was fitted on wrap-depressed runner-up ratios (superseded by #1361) |
| #309 | 2 Essential |  | **Done** | Calibration campaign does not run the realism-anchored configuration (superseded by #1361) |
| #230 | 2 Essential | yes | **Done** | Real-anchored recalibration (closed 2026-12-01, merged into #1361) |
| #334 | 2 Essential | yes |  | Arm the calibration's falsification criteria (start now; re-framed by the simulator session as the navigator's falsification criterion for #1361 (2026-12-01)) |
| #1361 | 2 Essential | yes |  | Refit technique confidence and model-error floors on real frames (operator 2026-11-29: the navigator's refit, on real frames; carries simulator issues #793, #874, #942, #309; operator 2026-12-01: #230 merged in (tiers, threshold, basis, provisional marker, drift test)); waiting on #334 (arm the calibration's falsification criteria) |
| #176 | 2 Essential | yes |  | Move every tuning constant into configuration |
| #557 | 3 Important | yes |  | Combined confidence saturates at 0.99 (operator decision); waiting on an operator decision |
| #751 | 3 Important | yes |  | Sigma ceiling on the low tier (operator decision); waiting on an operator decision |
| #788 | 3 Important | yes |  | Reported sigma wrong at the core and tail |
| #233 | 3 Important |  |  | Star SNR from measured photometry |
| #675 | 4 Useful |  |  | Two calibration recommendations from sidecar notes |
| #380 | 4 Useful |  |  | Explicit cross-covariance for correlated witnesses |

**Exit:** the confidence values are refitted on real agreement, the falsification criteria pass, and the provisional marker is gone.

## Phase 10: bring Voyager, Galileo, and New Horizons to Cassini's level

| Issue | Priority | Exit | Status | Subject |
|---|---|---|---|---|
| #130 | 2 Essential | yes | **Done (PRs #1234, #1304)** | Star limiting magnitudes per camera (Galileo, Voyager, and LORRI measured in #1234; Cassini in #1304 (its NAC values corrected under #1327)) |
| #18 | 4 Useful | yes | **Done (PR #1724)** | Galileo star navigation |
| #753 | 3 Important | yes | **Done (PR #1724)** | Galileo stars fail isolation |
| #1277 | 4 Useful |  | **Done (PR #1724)** | Galileo full-frame star width averages short and smeared exposures (from #1234's notes and the simulator's #1258 measurement) |
| #1285 | 3 Important |  | **Done (PR #1724)** | Single-star match gives up on sharp Galileo star cores (found by the simulator's #1258 kernel) |
| #2 | 4 Useful | yes | **Done (PR #1234)** | LORRI PSF sigma |
| #1211 | 4 Useful |  | **Done (PR #1724)** | Galileo 1990 star frames read 0.4-1.7 mag fainter than 1992 (found by the #130 star-limit measurement) |
| #1233 | 3 Important |  | **Done (PR #1724)** | Galileo summed-mode frames are refused as missing data (the Galileo host returned the 800x800 array for a 400x400 summed field of view; fixed in rms-host-galileo PR 66 (merged, released in 0.2.0, now the floor); left: score the 21 summed truth frames and check the summed star values) |
| #342 | 3 Important | yes | PR #1234 open | Placeholder star PSF on three cameras (measured in #1234, and for Voyager 1 in #1263); waiting on the simulator session's decision on its own Voyager star width (the navigator's values are all measured: PR #1234, and PR #1698 for Voyager 1) |
| #19 | 4 Useful | yes |  | Voyager star navigation |
| #1367 | 4 Useful |  |  | Camera read-noise placeholders set the simulated-frame star limit (raised by the simulator's #1201) |
| #868 | 4 Useful |  |  | Predicted smear for the other cameras |
| #1735 | 3 Important |  |  | Galileo star with a flat saturated core gives no detection (split from #753: C0164388939R, the one frame of #753's six that PR 1724 does not navigate); waiting on the operator to give the issue number |
| #181 | 4 Useful |  |  | Image-degradation classes |
| #138 | 4 Useful |  |  | LORRI ENG frames policy (operator decision); waiting on an operator decision |
| #22 | 4 Useful |  |  | Star streaks |
| #27 | 4 Useful |  |  | BOTSIM navigation |
| #495 | 3 Important |  |  | Cassini raw-product dataset names |

**Exit:** each camera navigates its star fields and bodies with a calibrated PSF and magnitude limit, and has its own confidence calibration.

## Phase 10b (parallel): navigate outer-planet rings

| Issue | Priority | Exit | Status | Subject |
|---|---|---|---|---|
| #908 | 4 Useful | yes |  | Ring feature narrower than a pixel |
| #82 | 4 Useful | yes |  | Uranus ring models |
| #81 | 4 Useful | yes |  | Jupiter ring models |
| #83 | 4 Useful | yes |  | Neptune ring models |

**Exit:** Uranus, Jupiter, and Neptune rings navigate on real Voyager frames.

## Phase 11: make corrected pointing kernels exact

| Issue | Priority | Exit | Status | Subject |
|---|---|---|---|---|
| #434 | 3 Important | yes | **Done (PR #1442)** | One rotation convention about the FOV center |
| #1455 | 3 Important |  | **Done (PRs #1463, #1442)** | Star field matching allows only a shift, so a twisted field fails (found by the planted-twist scenes on #1442) |
| #1456 | 3 Important |  | **Done (PRs #1464, #1442)** | DT fits seed at zero twist and the trust region pins them there (found by the planted-twist scenes on #1442) |
| #1458 | 3 Important |  | **Done (PRs #1483, #1442)** | Disc correlation's twist has no sigma, so no angle is agreed (found by the planted-twist scenes on #1442; floor size is an operator decision) |
| #1457 | 3 Important |  | **Done (PRs #1483, #1442)** | Limb twist is weakly constrained but reported with a small sigma (found by the planted-twist scenes on #1442; after #1458) |
| #1462 | 5 Minor |  | **Done (PR #1483)** | Split nav_technique_body_disc.py under the 1000-line limit (after the twist PRs that edit it) |
| #1505 | 3 Important |  | **Done (PR #1743)** | A round body's limb fits a twist it cannot measure (found by the sim re-measure of roll_limb_terminator for #1442) |
| #1484 | 5 Minor |  | **Done (PR #1493)** | Remove the camera noise keys left unread by PR 1480 (reported by the sim session; after sim PR #1480 merges) |
| #1545 | 2 Essential |  | **Done (PR #1546)** | COISS label tests fail with host-cassini 0.2.0 (reported by the sim session; blocks every PR at finish step 4) |
| #863 | 5 Minor |  | **Done (PRs #1463, #1442)** | Bound and compare a fitted star rotation (after #434) |
| #440 | 3 Important | yes |  | Interior-epoch attitude fidelity |
| #1143 | 3 Important |  |  | Unfit camera twist moves ring answers along curved edges beyond the reported sigma (found by the simulator; handed over 2026-11-29; with #434) |
| #1448 | 4 Useful |  |  | Rank-1 ring edge covariance drops the normal shift-angle correlation (found by CodeRabbit on #1442; touches ring_edge_geometry.py with the held #766) |
| #1468 | 3 Important |  |  | Disc correlation twist is 1-5 deg off on real frames (found by the real-frame floor run for #1458) |
| #1469 | 3 Important |  |  | Pair search uses a shift-only residual with twist on (found by PR A (#1463) on #863) |
| #1470 | 5 Minor |  |  | Split nav_technique_star_field.py under 1000 lines (after #1463; overlaps the held #766 #773 #782) |
| #1474 | 3 Important |  |  | Converted shifts leave out the agreed angle's sigma (found by the CodeRabbit CLI on #1442) |
| #1476 | 4 Useful |  |  | Disc twist from two or more separated discs (follow-up to the disc ruling on #1458) |
| #1745 | 4 Useful |  |  | Ensemble: combine converted shifts with their shared twist (known limit of #1743) |
| #1746 | 4 Useful |  |  | BodyLimbNav: a degenerate twist fit raises (found by CodeRabbit on #1743) |
| #1478 | 3 Important |  |  | Agreed twist ignores disagreeing angles (found by the CodeRabbit CLI on #1442; after #1458/#1457 merge) |
| #1506 | 3 Important |  |  | Star field at-edge test and seeds bound the window at different points (found by the CodeRabbit CLI on #1442) |
| #1507 | 4 Useful |  |  | Star field read-pixel filter ignores the allowed turn (found by the CodeRabbit CLI on #1442) |
| #1508 | 4 Useful |  |  | Star field never tries shift seeds with two trusted anchors under a turn (found by the CodeRabbit CLI on #1442) |
| #1509 | 4 Useful |  |  | Unique match: a refuted pair sets aside later pairs judged on different inputs (found by the CodeRabbit CLI on #1442) |
| #1511 | 4 Useful |  |  | Coarse seed rejects a turned outline before trying the shifts (found by the CodeRabbit CLI on #1442) |
| #1485 | 3 Important |  |  | A lone blob on a resolved irregular body has no witness (reported by the sim session from #1209; Hyperion crescents accepted 9.2 px off) |
| #1499 | 3 Important |  |  | Star confounder sweep succeeds 7 px off with the measured NAC wing (reported by the sim session from sim #1306) |
| #1502 | 3 Important |  |  | Dense ring-catalog answer is 3.9 px off at a 0.07 px sigma (reported by the sim session from sim #909) |
| #1520 | 4 Useful |  |  | Body template ignores coverage in pedestal and withheld occluder (reported by the sim session from sim #1461 (PR #1515)) |
| #1535 | 4 Useful |  |  | Saturated disc: blob witness 4 px off vetoes good geometric answer (reported by the sim session from sim #1531) |
| #1548 | 3 Important |  |  | Titan haze answer depends on a uniform 3 DN bias change (reported by the sim session from sim #1547) |
| #444 | 5 Minor |  |  | Adaptive record cadence |
| #455 | 4 Useful |  |  | Interior interpolation error per camera |
| #435 | 4 Useful |  |  | Static twist in an FK/IK correction |
| #436 | 4 Useful |  |  | CK writer with corrected instrument kernels |
| #433 | 4 Useful |  |  | C-matrix through an oops API |
| #513 | 4 Useful |  |  | Bound sd_create_ck's memory |
| #437 | 5 Minor |  |  | Register corrected kernels for oops |
| #459 | 3 Important |  |  | Cassini predicted kernels (operator decision); waiting on an operator decision |
| #468 | 4 Useful |  |  | New Horizons pointing family (operator decision); waiting on an operator decision |
| #446 | 4 Useful |  |  | Exercise the remote kernel-index path |

**Exit:** rotation is fitted about the FOV center everywhere, and a corrected segment reproduces the attitude at interior epochs.

## Phase 12: make backplanes and mosaics correct

| Issue | Priority | Exit | Status | Subject |
|---|---|---|---|---|
| #251 | 3 Important | yes | **Done (PR #1602)** | Ring-won pixels carry no body ID |
| #252 | 4 Useful | yes | **Done (PR #1602)** | Occluding ring does not own the body planes |
| #634 | 3 Important | yes | **Done (PR #1600)** | Sub-solar longitude recorded west on an east grid |
| #241 | 3 Important | yes |  | Backplane CLI tests (check what is left) |
| #55 | 4 Useful | yes |  | Final set of backplanes (operator decision); waiting on an operator decision |
| #57 | 4 Useful | yes |  | Contents of the FITS HDUs (operator decision); waiting on an operator decision |
| #253 | 4 Useful | yes |  | FITS sidecar missing promised content |
| #701 | 4 Useful | yes |  | Silhouette or visible extent depends on a truth field |
| #638 | 3 Important | yes |  | Remote products are never fetched |
| #28 | 3 Important | yes |  | Backplane generator |
| #733 | 3 Important |  |  | Missing results root handling unreachable |
| #616 | 3 Important |  |  | Brightness steps between mosaic images |
| #617 | 3 Important |  |  | Minnaert exponent fixed at 0.5 |
| #520 | 3 Important |  |  | Move pointing selection out of the CLI package |
| #418 | 4 Useful |  |  | Mosaic task reports success when all images failed |
| #496 | 4 Useful |  |  | Backplane task lets a per-image failure escape |
| #493 | 4 Useful |  |  | Report a lost index once |
| #738 | 4 Useful |  |  | Resolution threshold below its minimum |
| #611 | 4 Useful |  |  | Viewer shows rad/pixel in radians |
| #143 | 4 Useful |  |  | Backplane viewer read-out after pan |
| #54 | 4 Useful |  |  | Backplane cropping |
| #77 | 4 Useful |  |  | Optional backplane arguments |
| #618 | 5 Minor |  |  | Ring target from configuration |
| #63 | 5 Minor |  |  | Bodies far from planets |
| #718 | 5 Minor |  |  | Ring and body zoom differ |

**Exit:** the backplane set is decided, every plane and map names the right owner, and remote and local products read alike.

## Phase 13: deliver PDS4 bundles for all four cameras

| Issue | Priority | Exit | Status | Subject |
|---|---|---|---|---|
| #705 | 3 Important | yes |  | Spelling check reads the packaged schemas |
| #609 | 3 Important | yes |  | Holdings tree for the synthetic cohort |
| #242 | 3 Important | yes |  | PDS4 CLI tests (check what is left) |
| #717 | 2 Essential | yes |  | Fill cassini:ISS_Specific_Attributes |
| #600 | 3 Important | yes |  | Images that did not navigate (operator decision); waiting on an operator decision |
| #720 | 4 Useful | yes |  | Images with no backplanes (operator decision); waiting on an operator decision |
| #677 | 4 Useful | yes |  | Kernels the metakernel lists (operator decision); waiting on an operator decision |
| #53 | 2 Essential | yes |  | Bundle generator for every camera |
| #67 | 3 Important | yes |  | Cloud-aware bundle generation |
| #79 | 3 Important | yes |  | Context products for targets |
| #30 | 4 Useful | yes |  | PDS4 labels for backplane files |
| #595 | 3 Important | yes |  | LaTeX template for the user guides |
| #596 | 3 Important | yes |  | User guide: Cassini |
| #597 | 4 Useful | yes |  | User guide: Voyager |
| #598 | 4 Useful | yes |  | User guide: Galileo |
| #599 | 4 Useful | yes |  | User guide: New Horizons |
| #614 | 4 Useful |  |  | Dataset without PDS4 support ends in a traceback |
| #716 | 4 Useful |  |  | Check a bundle at a remote root |
| #687 | 4 Useful |  |  | Cite the calibrated PDS4 product |
| #424 | 3 Important |  |  | Remove sd_create_bundle_cloud_tasks |
| #107 | 5 Minor |  |  | Backplane reader repository |

**Exit:** sd_create_bundle builds and checks a bundle for each camera, with the user guides written. The real-volume run (#708) is deferred.

## Phase 14: run whole missions in the cloud

| Issue | Priority | Exit | Status | Subject |
|---|---|---|---|---|
| #108 | 2 Essential | yes |  | Audit CLI logging and cloud operation |
| #236 | 3 Important | yes |  | Per-frame cost and batch throughput |
| #466 | 3 Important | yes |  | Getting the index to cloud workers (operator decision); waiting on an operator decision |
| #538 | 3 Important | yes |  | Mistyped results root reads as nothing navigated |
| #587 | 3 Important | yes |  | Stale index passes the version check |
| #531 | 3 Important | yes |  | Documents record the cache path, not the source |
| #528 | 3 Important | yes |  | Format version in metadata documents |
| #541 | 3 Important | yes |  | One rule for which cache a file lands in |
| #574 | 3 Important | yes |  | Check cloud_support/ |
| #736 | 3 Important |  |  | Name an index in three programs |
| #515 | 4 Useful |  |  | Ingest can write another root's rows |
| #578 | 4 Useful |  |  | Symlinked root gets a different stub |
| #501 | 4 Useful |  |  | Bind queries to the resolved schema |
| #536 | 4 Useful |  |  | Seam overstates what a missing row means |
| #533 | 4 Useful |  |  | Unretrieved files counted by one backend only |
| #534 | 5 Minor |  |  | SQLite drops signed zero |
| #540 | 4 Useful |  |  | Narrow selection lists a whole volume |
| #462 | 4 Useful |  |  | Consumer open takes a write lock (operator decision); waiting on an operator decision |
| #464 | 4 Useful |  |  | Document column for bundle generation |
| #465 | 4 Useful |  |  | Schema for the curation tool |
| #486 | 4 Useful |  |  | sd_offset writes its own rows |
| #542 | 4 Useful |  |  | Record whether a root was pruned |
| #572 | 4 Useful |  |  | URL with no scheme means a local file |
| #512 | 4 Useful |  |  | Document-to-column placement written twice |
| #514 | 4 Useful |  |  | Ingest has its own parse loop |
| #141 | 4 Useful |  |  | Deduplicate the CLI preamble and task loop |
| #103 | 4 Useful |  |  | Thread-unsafe module caches |
| #584 | 4 Useful |  |  | Bound the model stage's backplane cache |
| #142 | 5 Minor |  |  | Task export disagrees on ImageFiles count |
| #467 | 5 Minor |  |  | --since selector |
| #472 | 5 Minor |  |  | Ingest roots as FCPath |
| #497 | 5 Minor |  |  | Integration case for a refused document |
| #725 | 5 Minor |  |  | Remove the open-file clamp |
| #535 | 5 Minor |  |  | Report retains more than it prints |

**Exit:** every program runs as cloud tasks and logs properly, per-frame cost and throughput are published, and the results index reaches cloud workers.

## Phase 15: validate configuration and give every program one interface

#427, #1029, #1032, and #1001 were deferred by the operator (2026-11-17); the operator resumed this phase on 2026-11-23, starting with #1032.

| Issue | Priority | Exit | Status | Subject |
|---|---|---|---|---|
| #427 | 4 Useful | yes | **Done (PR #1352)** | Reorganize the config namespace (after #1032, by operator decision of 2026-11-23 to type the sections first; layout approved 2026-11-27: deployment, sky, instruments, navigation, products) |
| #1029 | 3 Important | yes | **Done (PR #1242)** | Type the navigator camera blocks (started 2026-11-26 before #1024, agreed with the simulator session (its overlay PR will import these types); one generic camera type) |
| #1032 | 3 Important | yes | **Done (PRs #1142, #1151, #1158, #1172, #1173, #1180, #1181, #1187, #1188, #1195, #1226, #1229, #1242, #1273)** | Type every navigator config section (merged 2026-11-23/25: #1142 unread keys, #1151 null refused and loader on the schema core, #1158 orchestrator, #1172 logging, #1173 techniques section and the DT techniques' tuning, #1181 bodies, stars, titan, satellites, feature_emission, #1180 general, environment, offset, results_tree, #1187 correlation techniques' tuning, #1188 backplanes, pds4, #1195 rings, #1226 star and haze techniques, #1229 body_shape, #1242 camera blocks; remaining: step 8 (load_nav_config, AttrDict off the config path, one override fixture; closes #118 and #1001)) |
| #1227 | 3 Important |  | **Done (PR #1228)** | A ring base orbit can no longer leave out rms (found by the CodeRabbit CLI; a defect from #1195) |
| #1001 | 4 Useful | yes | **Done** | One rule for which keys the loader checks (closes with #1032) |
| #1267 | 4 Useful |  | **Done (PRs #1273, #1287)** | Merge the small modules and test files the config typing added (operator 2026-11-27, from the new-file survey; test helpers with #1032 step 8) |
| #118 | 3 Important | yes | **Done** | Config validation system |
| #411 | 4 Useful |  | **Done (PRs #1173, #1226)** | snake_case technique keys (operator chose the rename on 2026-11-23; DT blocks renamed in #1173; the other families follow in #1032's PRs 4b and 4c) |
| #552 | 4 Useful |  | **Done** | Remove the AttrDict workaround |
| #735 | 4 Useful | yes |  | sd_create_ck and sd_stats_report image selection |
| #1393 | 3 Important |  |  | Generate a configuration reference page listing every navigator key (operator question 2026-11-30; follows #427) |
| #1290 | 4 Useful |  |  | Library sidecar schema lives in tests/ but the package writes sidecars (operator 2026-11-28 question on code in tests/, raised by the simulator session) |
| #1291 | 4 Useful |  |  | A remote config override cannot be read (found by the CodeRabbit CLI on #1282's main merge; predates #1273) |
| #730 | 3 Important |  |  | Rounding in the metadata document (operator decision); waiting on an operator decision |
| #706 | 4 Useful |  |  | Wheel built outside git ships no config |
| #604 | 4 Useful |  |  | Second load keeps the first configuration |
| #711 | 4 Useful |  |  | Hash only the instrument configuration used |
| #731 | 4 Useful |  |  | Log names in UTC, records in local time |
| #734 | 4 Useful |  |  | --profile produces no profile |
| #100 | 4 Useful |  |  | One root-path getter |
| #101 | 4 Useful |  |  | ArgumentParser.error for CLI errors |
| #102 | 4 Useful |  |  | No module globals in CLI drivers |
| #38 | 5 Minor |  |  | Filecache location options |
| #471 | 5 Minor |  |  | Internal codename in config placeholders |

**Exit:** a bad configuration key is refused at startup in every section, and every program selects images the same way.

## Phase 16: publish the evidence, the docs, and the coverage floor

| Issue | Priority | Exit | Status | Subject |
|---|---|---|---|---|
| #1160 | 3 Important |  | **Done (PR #1162)** | Keep the documentation build under Read the Docs' time limit (merged as #1162 (the simulator session's, at the operator's request)) |
| #1199 | 3 Important |  | **Done (PR #1203)** | Write the operator's prose rulings into the prose rule |
| #232 | 3 Important | yes |  | End-product geometric accuracy (after Phases 12 and 13) |
| #231 | 3 Important | yes |  | Capability matrix (last) |
| #548 | 4 Useful | yes |  | Coverage floor (operator decision); waiting on an operator decision |
| #243 | 4 Useful | yes |  | Star-conflict tests |
| #177 | 4 Useful | yes |  | Summary-PNG tests |
| #1202 | 4 Useful |  |  | Reword the existing verb + "no" phrasing (after #1199) |
| #1223 | 4 Useful |  |  | Prose check's --diff mode skips untracked files (found by the CodeRabbit CLI) |
| #438 | 4 Useful |  |  | Run the nitpicky Sphinx check |
| #129 | 4 Useful |  |  | Zero nitpicky warnings |
| #122 | 4 Useful |  |  | Verify the terminator guide's rationale |
| #1610 | 3 Important |  |  | Critique and rewrite the developer guide (operator 2026-12-13; split chapters where the content divides, prose rules, references consistent with the code; after the code it describes settles) |
| #545 | 4 Useful |  |  | README links to the guides |
| #1176 | 4 Useful |  |  | The FOV distortion tool's star cap never applied (found by the review of #1032's step 6; rerun the report or drop the keys (operator decision)); waiting on an operator decision |
| #549 | 4 Useful |  |  | Guides name a module that is a package |
| #562 | 4 Useful |  |  | Class diagrams in dev-guide chapters (operator decision); waiting on an operator decision |
| #723 | 4 Useful |  |  | Catch up with the rms-devenv template |
| #928 | 3 Important |  |  | Declare and test Python 3.15 |
| #576 | 4 Useful |  |  | mypy warn_unreachable (operator decision); waiting on an operator decision |
| #530 | 4 Useful |  |  | Fixture clock seconds |
| #524 | 4 Useful |  |  | Share the record-source fixtures |
| #525 | 5 Minor |  |  | Test modules over 1000 lines |
| #473 | 5 Minor |  |  | Windows claim, POSIX constructs |
| #554 | 5 Minor |  |  | FCPath wraps Path in str() |
| #870 | 5 Minor |  |  | Cross-volume early-stop test |
| #953 | 5 Minor |  |  | Cleanup fails on a directory symlink |
| #714 | 5 Minor |  |  | Em dashes and arrows in source |
| #715 | 5 Minor |  |  | Qt method argument docs |
| #807 | 5 Minor |  |  | Voyager marker_value docstring |
| #939 | 5 Minor |  |  | LORRI filespec docstring |
| #443 | 5 Minor |  |  | API reference scope (operator decision); waiting on an operator decision |
| #470 | 5 Minor |  |  | Codename in config comments |
| #379 | 5 Minor |  |  | Star-saturation wording |
| #1035 | 5 Minor |  |  | Old plan-phase labels |

**Exit:** the capability matrix and end-product accuracy are published and test-verified, and a coverage floor is enforced.

## Phase 17 (parallel): add viewer features and clean up the code

| Issue | Priority | Exit | Status | Subject |
|---|---|---|---|---|
| #1674 | 5 Minor |  | **Done (PR #1696)** | Read the cohort-curation metadata tables with pdstable |
| #1695 | 5 Minor |  | **Done (PR #1708)** | Read the star tools' PDS3 index tables with pdstable |
| #1697 | 4 Useful |  | **Done (PR #1694)** | Star techniques conflict on LORRI lor_0368308338 |
| #39 | 4 Useful |  | **Done** | AttrDict missing attributes |
| #186 | 3 Important |  |  | Manual-nav dialog with a result panel |
| #185 | 3 Important |  |  | Style gated-out features on the PNG |
| #15 | 4 Useful |  |  | Overlay does not hide the background model |
| #119 | 4 Useful |  |  | Move PNG creation out of navigate_image_files |
| #182 | 5 Minor |  |  | Stop-after-features option |
| #183 | 5 Minor |  |  | Polarity-aware ring matching |
| #65 | 4 Useful |  |  | Exception hierarchy |
| #98 | 4 Useful |  |  | One instrument registry |
| #135 | 4 Useful |  |  | One from_file margin block |
| #97 | 4 Useful |  |  | Split modules over 1000 lines |
| #96 | 4 Useful |  |  | Prune dead code |
| #92 | 4 Useful |  |  | Optional dependency groups |
| #109 | 4 Useful |  |  | Safe-path helpers |
| #110 | 4 Useful |  |  | Scalar validation helpers |
| #423 | 4 Useful |  |  | Viewers print library logs to stdout |
| #429 | 4 Useful |  |  | Shared logging for util/ |
| #518 | 4 Useful |  |  | State file encodings |
| #21 | 4 Useful |  |  | Inventory in public metadata |
| #99 | 4 Useful |  |  | Orphan report_profile.py |
| #105 | 5 Minor |  |  | Typed interop boundaries |
| #147 | 5 Minor |  |  | Deduplicate confidence contexts |
| #140 | 5 Minor |  |  | Geometry union access |
| #137 | 5 Minor |  |  | Dead selection validation |
| #144 | 5 Minor |  |  | QApplication never released |
| #155 | 5 Minor |  |  | Duplicate display scaling |
| #388 | 5 Minor |  |  | Body occluder pre-filter |
| #590 | 5 Minor |  |  | Function-level imports |
| #709 | 5 Minor |  |  | draw_line truncates coordinates |
| #1082 | 5 Minor |  |  | Read index tables a few rows at a time |
| #428 | 5 Minor |  |  | Logger eviction API from rms-pdslogger |

**Exit:** none; each item lands when its fix is ready.

## Deferred

| Issue | Priority | Exit | Status | Subject |
|---|---|---|---|---|
| #637 | 3 Important |  |  | Add the B ring spokes bundle as a second answer (held by operator decision of 2026-11-30: no work that needs the B ring spokes bundle or the F ring bundle until the operator releases it) |
| #708 | Defer |  |  | PDS4 bundle over a real COISS volume |
| #710 | Defer |  |  | Global navigation index in the bundle |
| #521 | Defer |  |  | Conflicted result drops its fitted rotation |
| #134 | Defer |  |  | RingMosaic changes oops precision globally |
| #712 | Defer |  |  | Renumber the configuration files |
| #34 | Defer |  |  | PDS4 Cassini input |
| #448 | Defer |  |  | Kernel inputs through spyceman |
| #23 | Defer |  |  | Body shape models |
| #187 | Defer |  |  | Hyperion pose |
| #184 | Defer |  |  | Cartographic navigation |
| #33 | Defer |  |  | LORRI instrument kernel |

**Exit:** none; an item moves into a phase when its Defer priority is lifted.

## Dependencies at a glance

- Phase 0 (released hosts) comes before the Cassini re-navigation that #949 needs.
- #791 comes before #1061, #945, and the two disc pins of #483.
- Phase 2 (#1033) comes before Phases 4a, 4b, and 4c.
- The simulator's #1062 comes before #790. #128 carries #447.
- Phases 3 to 5 come before Phase 8, and #558 waits for Phase 4b.
- Phase 8 (#225) comes before Phase 9 (#230), and #334 comes before #230 and can start now.
- #434 comes before #435, #561, #863, and any decision to fit rotation again.
- The decisions on #55 and #57 come before the rest of Phase 12, and #241 and #242 before Phases 12
  and 13.
- Phases 12 and 13 come before #232, and #232 before #231.
- #427 and the simulator's #1023 and #1024 come before #1029, #1029 before the typing work of #1032,
  and #1032 before #1001.

## Operator decisions

| Issue | Decision | Phase |
|---|---|---|
| #744 | Truth of the two Galileo library frames | 1 |
| #867 | Three library truths the image stars contradict | 1 |
| #338 | Terminator fits on highly irregular bodies | 1 |
| #483 | The re-pins, after #791 | 3 |
| #880 | Which stars judge a lone star's absent-star test | 4a |
| #316 | Ring orbit uncertainty severity | 4b |
| #748 | Overflow limit for a witness blob | 5 |
| #407 | Titan haze ratification | 6 |
| #557, #751 | Where confidence saturates, and a sigma ceiling on the low tier | 9 |
| #138 | LORRI ENG frames | 10 |
| #459, #468 | Cassini predicted kernels, and the New Horizons pointing family | 11 |
| #55, #57 | Backplane set and HDU contents | 12 |
| #600, #677, #720 | What a bundle says about images it cannot describe, and which kernels it lists | 13 |
| #462, #466 | SQLite write lock, and getting the index to cloud workers | 14 |
| #730 | Rounding in the metadata document | 15 |
| #443, #548, #562, #576 | API reference scope, coverage floor, class diagrams, `warn_unreachable` | 16 |

Deferred by the operator on 2026-11-17: the navigator config (#427, #1029, #1032). #822 was decided
on 2026-10-28 (navigate resolved catalog edges at coarse scales) and waits with the frozen stack.
