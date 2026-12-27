==========================================================
Star Field Pattern Match (StarFieldFromCatalogNav)
==========================================================

Overview
========

:class:`~spindoctor.nav_technique.nav_technique_star_field.StarFieldFromCatalogNav` is the pass-1
multi-star pattern matcher. It hashes catalog and detection triplets into a translation- and
rotation-invariant feature space, finds correspondences by an exhaustive hash-distance scan
in that space, and runs a RANSAC fit to recover the translation (plus optional in-plane
rotation) that maps the predicted catalog cohort onto the observed detections. The technique
runs without a prior — it is the ensemble's primary star path on scenes where the SPICE
pointing error is too large for
:class:`~spindoctor.nav_technique.nav_technique_star_unique_match.StarUniqueMatchNav`'s search
window to contain the brightest predictable star.

Feasibility passes when the predictable-star cohort has at least three usable
:data:`~spindoctor.feature.feature_type.NavFeatureType.STAR` features (the matcher cannot form a
single triplet below that count); feasibility fails otherwise.

Theory
======

The technique solves the global star-pattern-matching problem from scratch — without a prior
offset — by reducing translation- and rotation-invariant pattern matching to a high-dimensional
nearest-neighbor search.

Triplet hashing
---------------

For every triplet of three predictable catalog stars the matcher computes a translation- and
rotation-invariant hash ``(d_AB / d_AC, d_BC / d_AC, angle BAC)``. The three vertices are put
in a canonical order by triangle geometry: ``A`` sits opposite the longest side, ``B`` opposite
the next-longest, and ``C`` opposite the shortest. Side lengths scale uniformly under a
similarity transform, so this order is the same physical vertex labeling for a triangle and any
translated, rotated, or uniformly scaled copy of it, and the detection triplet and its catalog
counterpart canonicalise identically. The same hash is computed for every triplet of three
detected sources in the image. Triplets with matching hashes (within a small tolerance) are
candidate correspondences.

The order is geometric rather than brightness-keyed on purpose. Ordering the vertices by
brightness ties on an equal-magnitude field, and the pipeline's predicted magnitudes carry error
that can manufacture ties that are not physically present, so a brightness-keyed apex would be
decided by an arbitrary tie-break that flips the labeling between the detection and catalog
sides from run to run and under image rotation. On a field near the inlier floor that flipped
labeling flips the navigation outcome, giving non-deterministic output on unchanged input. The
geometric order is total and rotation-stable: for the ordinary scalene triangle the side lengths
fix the vertex assignment outright, and only a near-isosceles triangle (two opposite sides of
equal length) falls through to the secondary tie-break of brightness rank and then original
index.

Source detection
----------------

Detections come from a matched-filter search over the extfov image: the image is
correlated with a Gaussian PSF kernel of the configured ``psf_sigma_px``, and local maxima
of the response above ``detection_sigma * image_noise_sigma`` are candidates. The
response reads only the pixels that were read. At each pixel the kernel is cut to the
read pixels under it and re-centered (its mean over them subtracted), and the response is
the least-squares amplitude of that kernel against them. It counts only where the read
pixels carry at least ``min_read_energy_fraction`` of the kernel's energy (the sum of the
squares of the kernel less its mean) and the kernel's core, the pixels within 1 px of its
center, is read in full; anywhere else it is invalid and can be neither a maximum nor a
neighbor that hides one. The pixels beyond the array count as unread, and no unread
pixel's value enters the sums. A star whose own core falls on a lost line is therefore
found from the response on either side of the line, which are one source (a detection
within 1 px of a brighter one is dropped). A candidate is kept only when it is isolated:
over an annulus of radii ``source_isolation_inner_px``
to ``source_isolation_outer_px`` around it, the brightest valid response exceeds the
annulus mean of the valid responses by less than ``source_isolation_max_ratio`` of the
candidate's own height above that mean, and at least
``source_isolation_min_valid_fraction`` of the annulus holds a valid response. A star's light falls to the background well inside the annulus, so its annulus is
flat; a ridge along a ring or a limb runs through the annulus at nearly the peak's height
and is refused. A saturated star's own bleed would refuse it the same way, so a saturated
peak that fails is judged again with its bleed left out of the annulus
(:func:`~spindoctor.nav_technique._star_isolation.isolated_beside_bleed`), and the valid
fraction is then counted over the pixels left in. The bleed is the unbroken run of rows
holding saturated pixels within the core's columns, grown by ``centroid_box_half_px``, the
matched filter's reach. It is the star's own bleed only when the run reaches at least 3
rows farther along the column than its widest row is wide, the peak sits at a core at least
as wide as every row of the run, and some row of the run is narrower than the widest. A
saturated row through a peak is a line of the image and is not a bleed; a peak on a bleed's
tail or on a saturated column of one width is not a star; and a round saturated core, or
one that tapers over a row on each side, leaves its neighbors in the annulus. Both radii
move out by half the frame's median expected star smear, rounded up to a whole pixel, so a
star streaked by the spacecraft's motion does not cross its own annulus. A
brightness-weighted moment around each kept peak gives the sub-pixel centroid, measured
against the median of the box's pixels that were read. A box that holds a lost pixel, or a pixel off the sensor (the extfov padding), is centered instead by the
fit described under Saturated stars, which reads only the pixels that were read: the light
a lost line took from a star would otherwise pull a moment off it by up to 0.44 px, and
every star so pulled moves the fitted offset. A star whose fit fails on such a box is left
out, unless the box also holds a saturated pixel; that box falls back to the moment, as
`Saturated stars`_ describes, and the sky the moment is measured against is then the median
of the box's pixels that were read, and the moment's weights are zero at the lost pixels,
so that the fill does not pull the sky down or the centroid toward the lost lines. Up to
``max_sources`` detections feed the hash-space search; the catalog side is capped at the
``max_sources`` brightest stars. Before the cap, the matcher leaves out every catalog star that no offset
within the extended-FOV margin would put on a sensor pixel that was read. Deep in the unread
lines of a truncated readout, such a star cannot be seen, so it does not count among the
``max_sources`` catalog stars, in the catalog count of the false-lock expectation, or in
the catalog count of the confidence.

With more detections than ``max_sources``, the matcher does not simply take the brightest.
Cosmic-ray hits and hot pixels can outnumber and outshine a raw frame's stars, and a hit
whose charge spreads over a star's width has a star's shape, so no brightness or sharpness
test separates them. What a hit lacks is agreement with the catalog.
:func:`~spindoctor.nav_technique.nav_technique_star_field._matcher_cohort` pairs every
detection with every catalog star in whose search window it lies, at the offset that would
put the star on it. A detection's agreement is the largest number of distinct catalog
stars with a pair within ``inlier_tolerance_px`` of one of its offsets, its own included.
At the true offset every detected catalog star agrees with every other; a hit agrees only
by chance. The chance level comes from a Poisson model of uniformly scattered offsets:
:func:`~spindoctor.nav_technique.nav_technique_star_field._chance_agreement_floor` returns
the fewest agreeing stars for which the expected number of pairs that reach it by chance
is at most ``agreement_false_lock_budget``. Detections at or above that floor are taken
first, most agreeing first, and the brightest other detections fill the remaining places.
When no detection reaches the floor, the matcher keeps the brightest ``max_sources``, as
it does whenever there are no more detections than that. The agreement test is a pure translation
with the inlier tolerance, the same model the triplet search scores its candidates with
(`When the camera's turn is fitted`_ describes a field that may also turn).
It treats each star as a point and applies only while the stars' expected smear length
is at most twice ``inlier_tolerance_px``. A longer trail breaks into several detections,
each agreeing with the other trails at its own offset, and the matcher then fits one end
of the trails: on a frame whose stars smear 14 px, it locked 8 px from the
reference pointing at confidence 0.95. With a longer smear the matcher keeps the
brightest ``max_sources``.

The simulated raw Cassini NAC star field shows the effect. Its 458 isolated detections
include 17 of its 18 stars, and only one of them is among the 30 brightest, so the matcher
found 1 inlier and refused every draw. Each of the 17 stars agrees with all 17, no hit
with more than 2, and the floor is 5, so the matcher now takes all 17 stars and answers
within 0.1 px of the planted offset.

The isolation test is what lets the matcher see the stars on a frame crossed by a bright
ring. On 16 F ring frames of ``ISS_006RI_LPHRLFMOV001_PRIME`` examined in detail, every
one of the 30 brightest local maxima lies on the ring or on the overexposed rings beside
it, and the real stars rank between about 300th and 500th of the 12,000-odd local maxima.
Among isolated sources the same stars rank in the first ten. Neither the wide-offset
fallback nor the triplet search can match a star that is not among its detections: the
technique ran on 777 of the observation's 1030 frames and answered on none of them without
the test, and on 479 with it, 420 of them through the wide-offset fallback. The outcome is
insensitive to the ratio: 0.3, 0.5, and 0.7 navigate 741, 744, and 743 of the 1030 frames,
every one within 2 px of the published bundle.


Hash-space match
----------------

Every detection triplet's hash is compared against every catalog triplet's hash by a
brute-force scan in ``(ratio, ratio, angle_radians)`` space, using a weighted Euclidean
distance (``hash_ratio_weight``, ``hash_angle_weight``). ALL pairs whose hash distance falls
within ``hash_match_tolerance`` survive as candidates, sorted by ``(hash_dist_sq, sorted
detection-source indices ascending, catalog-triplet index)`` so iteration is deterministic
across repeated invocations. Each candidate implies a per-star correspondence between three
catalog vertices and three detection vertices.

RANSAC inlier validation
------------------------

Each candidate correspondence proposes a translation, the shift between the centroids of its
two triangles. When the camera's turn is fitted it proposes a rotation as well
(`When the camera's turn is fitted`_). The matcher applies the proposed transform to every
catalog star and counts how many predicted positions land within ``inlier_tolerance_px`` of a
detection. The
detection-to-catalog inliers within the tolerance ball are the maximum-cardinality one-to-one
assignment (solved with :func:`scipy.optimize.linear_sum_assignment`), so the count is exact
and independent of detection ordering rather than a greedy nearest-available match that could
strand a detection when two compete for one catalog star. The transform with the most inliers
wins; below ``pattern_match_min_inliers`` the technique tries the wide-offset asterism
fallback described next before reporting spurious.

Wide-offset asterism fallback
-----------------------------

Sparse few-bright-star fields with a large unknown pointing offset (the Pleiades-cluster
regime) routinely leave the triplet RANSAC below its strong-tier floor: the faint remainder
is undetectable, so no triangle carries six inliers even when a handful of genuinely bright
stars are present and correctly placed. When the RANSAC misses ``pattern_match_min_inliers``
the technique attempts a wide-offset lock that trusts as few as ``wide_offset_min_inliers``
inliers.

The fallback does not lower the evidence bar; it lowers the trial count. It seeds a
translation only from bright-anchor pairings -- the brightest ``wide_offset_anchor_catalog``
photometry-trusted catalog stars against the brightest ``wide_offset_anchor_detections``
detections -- rather than from thousands of triplet hypotheses. On a truncated readout the
brightest predicted stars can all lie in the lines that were never read, and pairing them
with detections would seed only wrong offsets. So the anchors are the brightest
``wide_offset_anchor_catalog`` stars whose predicted pixel is not missing, followed by the
brightest ``wide_offset_anchor_catalog`` stars whose predicted pixel is missing. The second
group has its own cap because a bright star predicted on a missing pixel can still land on
a read pixel at the true offset, and fainter stars predicted on read pixels must not crowd
it out. The fallback always takes the
brightest ``max_sources`` detections, even when agreement with the catalog chose the
triplet matcher's: its false-lock expectation counts on sources chosen by brightness
alone, and sources chosen for their agreement would make a chance alignment look like
evidence. For each seed offset it
solves the same maximum-cardinality one-to-one assignment used by the RANSAC and keeps the
seed with the most inliers (ties broken by the tighter residual RMS). Because the anchor pair
coincides exactly at its own seed offset, it is always one inlier, so a candidate reaching
:math:`k` inliers carries the anchor plus :math:`k - 1` corroborating stars.

Why three inliers can be decisive here where the RANSAC needs six: the false-lock rate is set
by the trial count, not the inlier count alone. The RANSAC evaluates thousands of triplet
seeds, so a three-inlier coincidence (a seed triangle plus zero corroboration) is reachable
by chance; restricting to a handful of brightness-anchored seeds collapses the trial count so
the same three inliers become statistically decisive. The guard quantifies this with a
chance-alignment significance under a uniform-detection null. A single catalog star coincides
with some detection within ``inlier_tolerance_px`` of a fixed offset with probability
:math:`p = N_{\text{det}}\,\pi\,\tau^{2} / A`, where :math:`\tau` is the inlier tolerance and
:math:`A` the area of the pixels read by the sensor (the window of a windowed frame less the
pixels lost in it, not the padded extended frame), so a seed reaches :math:`k` inliers
with probability :math:`P(\mathrm{Binom}(N_{\text{cat}} - 1,\, p) \ge k - 1)`. Multiplying by the number of
distinct seed offsets evaluated gives the expected number of chance locks
:math:`E`; by the Markov bound the probability of any chance lock is at most :math:`E`. A
candidate is accepted only when :math:`E` falls at or below ``wide_offset_false_lock_budget``.

A candidate must also clear every remaining guard:

- An inlier floor of ``wide_offset_min_inliers`` (hard minimum 3): two stars cannot
  cross-check a rigid translation, since any single pair defines an exact offset, so at least
  one corroborating third star is required on top of the anchor pair.
- A residual-RMS cap (``wide_offset_max_residual_rms_px``): a lock whose corroborating inliers
  sit near the match-tolerance edge is a scattered near-chance alignment, not a rigid
  asterism, and is rejected; genuine locks cluster well inside the tolerance.
- At least one trusted bright anchor must survive as an inlier. A catalog star flagged
  ``photometry_saturated`` (its catalog magnitude is an untrusted lower bound, so its
  brightness ordering is uncertain) is never used as a seed anchor, though it can still be a
  corroborating inlier.

An accepted wide-offset lock is confidence-capped at ``wide_offset_confidence_cap`` (0.6),
below the high-tier floor: it rests on fewer corroborating stars than a strong-tier match, so
it cannot claim the high tier on its own and must still reach the ensemble's minimum
confidence to navigate. A
clean lock lands in the medium tier. The
:attr:`~spindoctor.nav_technique.diagnostics.StarFieldDiagnostics.wide_offset_lock` and
:attr:`~spindoctor.nav_technique.diagnostics.StarFieldDiagnostics.wide_offset_false_lock_expectation`
diagnostics record that the fallback fired and the significance it cleared.

Single-bright-star wide-offset acquisition
------------------------------------------

A sparse field can carry exactly one confidently-detectable catalog star at a large unknown
offset: on a glare-elevated frame the fainter members drop below the detection limit or fall
off-frame, leaving one bright anchor and no corroborating star. Neither the triplet RANSAC nor
the ``>= wide_offset_min_inliers`` asterism fallback can lock there, because a one-star lock has
no corroborating inlier and so cannot clear the chance-alignment budget (a single anchor pair
defines an exact offset, so a one-inlier lock is a chance alignment with probability one).

When both fallbacks miss, and only when ``wide_offset_one_star_enabled`` is set, the technique
attempts a one-star lock. With no corroboration to lean on, the anchor pairing itself must be
unambiguous, which is gated on two brightness-uniqueness margins:

- The brightest predictable catalog star must outshine the next by at least
  ``wide_offset_one_star_catalog_margin_mag``, so exactly one plausible bright anchor exists on
  the catalog side, and it must be photometry-trusted (a ``photometry_saturated`` anchor, whose
  brightness ordering is an untrusted lower bound, is refused).
- The brightest detection must outshine the next by a peak-DN factor of at least
  ``wide_offset_one_star_detection_margin_ratio``, so the dominant peak is uniquely the anchor.
  A glare field routinely raises peaks brighter than a real faint star, so a frame whose
  brightest detection is not uniquely dominant (two comparably bright peaks) fails this test and
  correctly stays unlocked: pairing the anchor with one of two rival peaks would be a guess.

The lock also requires the anchor offset to fall inside the search window. An accepted one-star
lock is confidence-capped at ``wide_offset_one_star_confidence_cap``, below even the
``>= 3``-inlier wide-offset cap, and must still reach the ensemble's minimum confidence
to navigate. The
capability is validated on planted-truth scenes but ``wide_offset_one_star_enabled`` defaults to
off, pending an image-library false-lock sweep against the SPICE holdings the unit suite does not
reach; enabling it is a per-instrument configuration choice once that sweep confirms the
whole-library false-lock rate stays flat.

When the camera's turn is fitted
--------------------------------

When the camera's ``fit_camera_rotation`` flag is on, the field may be turned about the
boresight as well as shifted. A turn of 1.5° moves a star 300 px from the boresight by
about 8 px, four times the 2 px inlier tolerance. Stars on opposite sides of the field
move in opposite directions, so no single shift brings them all within the tolerance.
Each stage of the search therefore allows a turn of up to ``max_rotation_deg``, and passes
over any candidate whose turn reaches it, as every other technique's fit does:

- The agreement count turns the catalog about the boresight by each angle of a scan
  across ``±max_rotation_deg`` and keeps each detection's best count over the angles. The
  step between angles is the inlier tolerance divided by twice the distance from the
  catalog's centroid to its farthest star, so a turn of half a step moves any star at most
  half the tolerance against another. Each angle is a separate chance to agree by
  coincidence, so the false-lock budget is shared among the angles when the chance floor
  is computed.
- Each triplet candidate proposes the rigid fit, a rotation and a translation, of its
  three catalog stars to its three detections. Inliers are counted against the whole
  catalog moved by that fit.
- A wide-offset seed rests on two anchor pairings: two catalog anchors paired with two
  detection anchors fix the turn as well as the shift. A seed is kept when both anchors
  fit within the inlier tolerance and its shift about the boresight lies inside the search
  window. Three catalog anchors and six detection anchors make 90 pairings to try: three
  pairs of catalog anchors, each against 30 ordered pairs of detections. A pairing that
  fails these checks never becomes a seed, so only the distinct seeds kept count as
  trials. Each seed then brings two anchor inliers, so a seed reaches :math:`k` inliers
  with probability :math:`P(\mathrm{Binom}(N_{\text{cat}} - 2,\, p) \ge k - 2)`, and the
  expected number of chance locks multiplies that by the number of distinct seeds kept.
  When only one catalog star is trusted as an anchor, no pair can be formed, and the seeds
  are shifts from that star as when the turn is not fitted. They still lock a field whose
  turn moves its stars less than the inlier tolerance.

With the turn not fitted, every stage works as the sections above describe.

PSF-fit inlier refinement
-------------------------

The detection centroid that pins each source is a brightness-weighted moment: unbiased on an
intact core (a saturated core biases it, as described below), but only noise-limited, so on
a faint field its per-star scatter dominates the field offset. Once the inlier
correspondences are fixed, each matched inlier is re-centroided to drive that scatter down.
Two estimators are available per star and they trade off with brightness:

- The **brightness-weighted moment** is unbiased on an unsaturated star; its error falls
  roughly as :math:`1/\mathrm{SNR}` as the star brightens.
- A **maximum-likelihood PSF fit** (``obs.star_psf().find_position`` against the instrument's
  modeled point-spread function) reaches the minimum variance and so wins decisively when
  the star is faint. An undersampled PSF, however, carries a fixed sub-pixel-phase bias floor
  (~0.08 px for the COISS NAC star PSF, sigma ~0.54 px) that does not improve with brightness.

The two error curves cross near an integrated SNR of ~30 at the field level (the per-star
crossover is a little higher, ~40, but the field fit averages the moment's noise down faster
than the PSF fit's partly-correlated bias). The technique therefore refines a matched inlier
with the PSF fit only while its box SNR is below the configurable ceiling
``psf_refine_snr_max`` (default 30), and keeps the moment above it. The box SNR is
:math:`\sum (\text{box} - \text{median}) / \sqrt{\text{signal} + n_{\text{pix}}\,\sigma^{2}}`
over the fit box. ``psfmodel`` measures its evaluation offset from a pixel's lower edge, so
the PSF fit reports a pixel-corner position; the technique subtracts the half pixel to reach
the pixel-centric coordinates it measures the array in (see :ref:`coordinate-systems`). Any inlier
whose fit fails (too close to the image edge, too few good pixels, no convergence) silently
falls back to its moment centroid. The whole step is gated by ``psf_refine_enabled`` and the
obs supplying a ``star_psf()``; without either it is a no-op and the moment centroids stand.

The payoff depends on brightness. On the simulated Cassini NAC star field of the dense
offset sweeps, with every star moved to a box SNR of 15 to 29 (vmag 9.14-10.14), the PSF
fit refines all six inliers and the recovered-offset median falls from 0.013 px
(moment-only) to 0.009 px; at a box SNR of 7 to 15 (vmag 10.14-11.14) it falls from
0.031 px to 0.022 px. The sweep's own dim field (vmag 6.14-7.14, box SNR 87 to 129) sits
above the ceiling, so its stars keep the moment, where forcing the PSF fit would *raise*
the error, except its two brightest, which reach the converter's limit. The dim field
recovers its offset to a median 0.0006 px (0.0001 to 0.0012 px) and the bright field
(vmag 3.14-3.94), every star of which reaches that limit, to 0.0013 px (0.0002 to
0.0023 px). `Saturated stars`_ below describes how the stars at the limit are measured.

.. _dev_guide_star_field_saturated_stars:

Saturated stars
---------------

A star bright enough to fill its pixels past the saturation level has its core cut flat.
The brightness-weighted moment of a flat core is pulled by which pixels happen to clip, by
a few hundredths of a pixel that change with where the star falls inside its pixel. On the
bright sweep field, whose six stars all clip, the moment misses the planted offset by a
median 0.059 px. The PSF fit does worse, 0.106 px, because it models an intact core.

So every star technique centers a star whose box holds a pixel of
:attr:`~spindoctor.nav_orchestrator.nav_context.NavContext.saturation_mask_ext` with
:func:`~spindoctor.nav_model.stars.detection.centroid_fit_masked`. It fits a Gaussian,
integrated over each pixel and with its own width along each axis, plus a constant
background, to the pixels of the box that did not clip, and leaves out the pixels the
missing-data mask marks, whatever values they hold. A clipped pixel bounds the fit
from below only, since the star there is at least as bright as the clip. The widths start
at the technique's ``psf_sigma_px`` and are free: with the width held at its nominal value,
a star 30% wider than that is missed by 0.03 to 0.06 px, and with the widths free by about
0.001 px. Here the box is the one the source was found in; ``StarUniqueMatchNav`` and
``StarRefineNav`` fit their re-centered box. The PSF refinement skips a star whose
refinement box holds a saturated pixel or a lost pixel, whatever its SNR, so it leaves the
fitted centroid in place.

The same fit centers an unsaturated star whose box holds a lost pixel. No pixel of such a
box is clipped, so the fit bounds none from below. The detector drops that star when the
fit does not return a center, and ``StarUniqueMatchNav`` and ``StarRefineNav`` drop the star of a
box whose fit fails in the same way.

A one-sided column bleed is fitted without its wake. When the clipped pixels are
elongated (at least 4 px long and 2.5 times as long as they are wide), their widest rows,
the core, are at least 2 px wide, and a run of two or more narrower rows lies past the core
on one side only, :func:`~spindoctor.nav_model.stars.detection._bleed_wake` marks those rows
and the row after them, the unclipped skirt of the bleed. The fit leaves them out and the
core's clipped pixels bound it, so the center is the point-spread function's, not the
bleed's.

A box without a saturated or lost pixel keeps the moment, so an unsaturated star with every
pixel read is measured as before. A box whose clipped pixels, with any wake left out, still
run as long as the box along either axis (``2 * centroid_box_half_px + 1``) is a column
bleed, where charge past the full well has moved along the column into the clipped pixels
and the unclipped ones beside them, or a streak, and no point-spread function describes the
pixels around it, so the fit does not return a center. A box with a clipped pixel also falls back
to the moment when the fit fails to return a center: when the
technique's ``psf_sigma_px`` is below the fit's width floor of 0.05 px, when the box has at
most six unclipped pixels left after its missing pixels are left out (the fit's six free
parameters), when those pixels lie in fewer than three rows or fewer than three columns (a
free-width axis read along fewer than three lines cannot tell its center, width, and flux
apart; a count of lines, not a rank test of the fit's Jacobian, which a fit started at a
poor width can pass), when the fit does not converge, and when the fitted center leaves the box.
The moment of such a box sits near the middle of its clipped pixels. Where those pixels
run as long as the box, the box keeps the moment only when the run past the core is as
long on one side as on the other, to within one row, so that the middle is the star; a run
longer on one side, or one of a single width all along with no wider core, would pull the
moment along it, and the star is left out
(:func:`~spindoctor.nav_model.stars.detection.moment_follows_bleed`). A box with a lost
pixel and no clipped one is dropped whenever the fit fails. ``StarUniqueMatchNav`` and
``StarRefineNav`` follow the same rules.

The mask holds the raw image's pixels at or above the camera's ``noise.saturation_dn``.
A calibrated (I/F) camera has none, so its saturated stars keep the moment. A plateau that
dips below the level, as noise added after the clip makes it, leaves pixels unflagged
that the fit then reads as measurements; the level must sit at or below the lowest
clipped value. Where the converter clips first, every clipped pixel reads its exact
ceiling. Where the full well clips first, below a level set at the converter's ceiling,
the clipped pixels go unflagged and the star keeps the moment; each instrument chapter
gives where its cameras clip.

The simulated narrow angle camera clips at the converter's 4,095 DN at gain state 2, the
level the navigator flags, so the sweeps above exercise the fit. With the moment alone the
bright field recovered to a median 0.075 px and the dim field to 0.009 px; the fit brings
them to 0.0013 px and 0.0006 px.

On 83 Cassini frames with an independent pointing fix from the star-photometry run
(``util/star_photometry``), each saturated star's centroid was compared with where the
frame's unsaturated, isolated stars put it. On 1,871 wide angle stars the median residual
fell from 0.055 px with the moment to 0.038 px with the fit, and 68% of the stars moved
closer. On 141 narrow angle stars, whose reference pointing scatters more (0.20 px per
star against 0.12 px), it fell from 0.096 px to 0.083 px.

Inlier refit
------------

Once the inlier set is known, the matcher refines the transform with a Tukey-biweight-
reweighted fit. With camera rotation off (the default) the refit is a reweighted mean
translation: an unweighted pass seeds the residual scale, then one biweight-reweighted pass
at the conventional 4.685 breakdown constant produces the final offset. When
:attr:`~spindoctor.nav_orchestrator.nav_context.NavContext.fit_camera_rotation` is on, the
same two-pass Tukey reweighting drives a Procrustes / Kabsch similarity fit instead. In both
branches the weights are Tukey biweight values seeded from the unweighted pass — never
per-star inverse-trace covariance weights. Without rotation the translation read off the fit
is the reported offset. With rotation the fit turns about pixel ``(0, 0)``, and its
translation is converted to the boresight before it is reported (see
:doc:`dev_guide_rotation`). The angle is the same about every pivot.

Per-axis covariance
-------------------

The reported translation covariance is derived from the Tukey-weighted inlier residual
scatter alone: the per-axis reduced chi-square divided by the total weight, floored by the
pure inverse-precision ``1 / sum(w)``, with the squared ``model_error_floor_px`` added to
the diagonal. When the per-instrument camera-rotation flag is on, a 3x3 covariance is
reported whose translation block follows the same algebra (with three fitted parameters)
and whose rotation diagonal is described next; the catalog-side centroid spread enters only
through that rotation term. Otherwise the 2x2 translation block is reported on its own.

The rotation variance is the inverse of the rotation Fisher information computed directly
from the per-vertex tangential lever-arm Jacobian ``(-du_i, dv_i)`` about the weighted
catalog centroid, weighted by the per-axis residual precision. This is exact for
anisotropic residuals — unlike a pooled isotropic form that averages the two per-axis
residual variances and mis-weights the lever arms when the inlier residuals are
anisotropic. (:class:`~spindoctor.nav_technique.nav_technique_star_refine.StarRefineNav`
keeps its own pooled rotation form; the two are not shared.)

Restrictions and assumptions
----------------------------

- The matcher needs at least three usable stars to form one triplet. Below that count the
  technique reports infeasible without running.
- The hash-space tolerance is empirically tuned to a typical centroid sigma of ~0.1 px;
  significantly noisier centroids may cause the hash match to miss correct
  correspondences.
- The matcher is translation- and rotation-invariant by construction but not scale-invariant;
  a Procrustes refit explicitly forces unit scale, which is correct for navigation but means
  the fit will not produce a useful result when the per-instrument plate scale is wrong.
- Triplet hashing scales as :math:`O(M^{3})` per side where :math:`M` is the per-side cap
  (``max_sources``). At the default ``max_sources = 30`` the cost is ~27,000 triplets per
  side.

Sources of uncertainty
----------------------

The reported covariance is the precision-weighted-mean form derived from inlier residual
scatter; it does not capture systematic biases (a per-star centroid offset that affects every
detection equally moves the global solution by the same offset and is invisible to the
inlier scatter), and it does not capture catalog-side errors (a star with a wrong predicted
position bumps the inlier count by zero or one and the bulk of the fit is unaffected). When
the converged offset sits within the at-edge tolerance of any axis bound, or when the
rotation parameter is at the configured fraction of its cap, the result is flagged
:attr:`~spindoctor.nav_technique.technique_result.NavTechniqueResult.at_edge` and the hard-zero
gate forces confidence to zero. When the inlier count falls below
``pattern_match_min_inliers`` the result is flagged
:attr:`~spindoctor.nav_technique.technique_result.NavTechniqueResult.spurious`.

Configuration
=============

The technique's ``tuning`` keys live in ``navigation.techniques.star_field_from_catalog.tuning`` in
``src/spindoctor/config_files/config_300_navigation_techniques.yaml``. When the configuration loads,
the schema core parses them into
:class:`~spindoctor.nav_technique.technique_tuning.StarFieldTuning` and refuses a value of the
wrong type or out of range. None of them has a default in the code, so the values below
are the ones in the packaged file.

- ``max_sources`` — int, packaged value ``30`` (count). Maximum number of
  detected sources / brightest catalog stars per side feeding the matcher. Triplet count
  is :math:`O(M^{3})`, so 30 keeps the candidate list bounded at ~27,000 triplets per
  side.
- ``agreement_false_lock_budget`` — float, packaged value ``0.01`` (expected count). The
  largest expected number of chance pairs of a detection and a catalog star that reach the
  agreement floor. A detection at or above the floor enters the matcher ahead of brighter
  ones; see Source detection.
- ``detection_sigma`` — float, packaged value ``4.0`` (dimensionless). Detection-threshold
  multiplier on the per-image noise sigma; matched-filter peaks above this threshold are
  candidate detections.
- ``psf_sigma_px`` — float, packaged value ``1.0`` px. Gaussian PSF sigma for the
  matched-filter kernel. Matches the typical ungroomed star PSF; per-instrument overrides
  may tighten or loosen this once the integration library exercises the full instrument
  set.
- ``centroid_box_half_px`` — int, packaged value ``3`` px. Half-width of the
  brightness-weighted moment box around each accepted peak.
- ``min_read_energy_fraction`` — float, packaged value ``0.75`` (dimensionless). Least
  fraction of the matched-filter kernel's energy that the read pixels under it must carry
  for the response there to count; the kernel's core must also be read in full. See
  Source detection.
- ``source_isolation_inner_px`` — int, packaged value ``4`` px. Inner radius of the
  annulus over which a candidate source's isolation is measured.
- ``source_isolation_outer_px`` — int, packaged value ``6`` px. Outer radius of that
  annulus; the inner radius may not exceed it.
- ``source_isolation_max_ratio`` — float, packaged value ``0.5`` (dimensionless). Largest
  allowed excess of the annulus maximum over the annulus mean, as a fraction of the
  candidate's own height above that mean. The matched-filter response to a star of sigma 1
  px is under 2 percent of its peak at 4 px, so a star's ratio is set by the noise; a
  ridge's is close to 1.
- ``source_isolation_min_valid_fraction`` — float, packaged value ``0.5``
  (dimensionless). Least fraction of the annulus that must hold a valid response for a
  candidate to be judged isolated; a peak beside a gap is not judged from the few pixels
  that remain.
- ``hash_match_tolerance`` — float, packaged value ``0.05`` (dimensionless). Match radius
  in the (ratio, ratio, angle_rad) hash space; weighted Euclidean. An empirical value for
  centroid sigma ~0.1 px against typical triplet scales.
- ``hash_ratio_weight`` — float, packaged value ``1.0`` (dimensionless). Per-axis weight
  on the ratio dimensions in the hash distance metric.
- ``hash_angle_weight`` — float, packaged value ``1.0`` (dimensionless). Per-axis weight
  on the angle dimension in the hash distance metric.
- ``inlier_tolerance_px`` — float, packaged value ``2.0`` px. Maximum residual for a
  detection-to-catalog correspondence to count as an inlier under a candidate similarity
  transform.
- ``pattern_match_min_inliers`` — int, packaged value ``6`` (count). Minimum inlier count
  for the strong-tier triplet RANSAC to accept a transform; below this the technique tries
  the wide-offset asterism fallback before returning spurious. The floor is 6 because the
  RANSAC evaluates thousands of triplet seeds, so a three-inlier coincidence is reachable
  by chance; six inliers is the level at which a lock over that many trials is
  statistically decisive. Must be at least 3 (the matcher needs at least one triplet per
  side).
- ``wide_offset_enabled`` — boolean, packaged value ``true``. Whether the wide-offset
  asterism fallback for sparse few-bright-star fields runs; ``false`` keeps the
  strong-tier RANSAC only.
- ``wide_offset_min_inliers`` — int, packaged value ``3`` (count). Minimum inlier count
  for a wide-offset lock. Validated to be at least 3 at load time: two stars cannot
  cross-check a rigid translation, so at least one corroborating star beyond the anchor
  pair is required.
- ``wide_offset_anchor_catalog`` — int, packaged value ``3`` (count). Number of brightest
  photometry-trusted catalog stars used as seed anchors. A ``photometry_saturated`` star
  is skipped as an anchor (its brightness ordering is uncertain) but can still be a
  corroborating inlier.
- ``wide_offset_anchor_detections`` — int, packaged value ``6`` (count). Number of
  brightest detections paired against the catalog anchors to form the seeds. Without a
  fitted turn, each catalog anchor paired with each of these detections is one seed
  offset, so the seed (trial) count entering the false-lock model is at most the product
  of the two anchor counts. With a fitted turn, each pair of catalog anchors is fitted to
  each ordered pair of these detections instead (`When the camera's turn is fitted`_).
- ``wide_offset_false_lock_budget`` — float, packaged value ``0.01`` (expected count).
  Maximum expected number of chance locks (of the achieved inlier count, over the
  evaluated bright-anchor seeds) under a uniform-random-detection null; a candidate is
  accepted only when its computed expectation falls at or below this. A genuine
  three-inlier anchor lock on a sparse field sits several orders of magnitude below it,
  while a two-inlier lock sits above it and is rejected.
- ``wide_offset_max_residual_rms_px`` — float, packaged value ``1.5`` px. Maximum inlier
  residual RMS for a wide-offset lock. A lock whose corroborating inliers sit near the
  match-tolerance edge is a scattered near-chance alignment, not a rigid asterism; genuine
  locks cluster well inside the tolerance.
- ``wide_offset_confidence_cap`` — float, packaged value ``0.6`` (dimensionless, in
  ``[0, 1]``). Post-formula confidence cap for a wide-offset lock. Fewer corroborating
  stars than a strong-tier match means the result cannot claim the high tier on its own;
  it must still reach the ensemble's minimum confidence to navigate. 0.6 lands a clean
  lock in the medium / low tier.
- ``wide_offset_one_star_enabled`` — boolean, packaged value ``false``. Whether the
  single-bright-star wide-offset acquisition (a one-inlier lock from a uniquely-bright
  anchor pair) runs. It is off in the packaged configuration until an image-library
  false-lock sweep has been run.
- ``wide_offset_one_star_catalog_margin_mag`` — float, packaged value ``1.0`` mag. Minimum
  predicted-brightness margin of the catalog anchor over the next predictable star for a
  one-star lock; a smaller margin leaves more than one plausible anchor, so the pairing is
  ambiguous and the lock is refused.
- ``wide_offset_one_star_detection_margin_ratio`` — float, packaged value ``3.0``
  (dimensionless). Minimum peak-DN ratio of the brightest detection to the next for a
  one-star lock; below this the dominant peak is not uniquely bright and the lock is
  refused.
- ``wide_offset_one_star_confidence_cap`` — float, packaged value ``0.4`` (dimensionless,
  in ``[0, 1]``). Post-formula confidence cap for a one-star lock. A single uncorroborated
  anchor pairing sits below even the ``>= 3``-inlier wide-offset cap; 0.4 lands a clean
  one-star lock in the low tier.
- ``at_edge_tolerance_px`` — float, packaged value ``1.0`` px. A converged offset whose
  absolute distance from any search-window axis bound falls within this tolerance is
  flagged :attr:`~spindoctor.nav_technique.technique_result.NavTechniqueResult.at_edge`.
- ``rotation_at_edge_fraction`` — float, packaged value ``0.95`` (dimensionless). When
  :attr:`~spindoctor.nav_orchestrator.nav_context.NavContext.fit_camera_rotation` is true,
  the converged rotation magnitude trips
  :attr:`~spindoctor.nav_technique.technique_result.NavTechniqueResult.at_edge` once it
  crosses this fraction of the per-image
  :attr:`~spindoctor.nav_orchestrator.nav_context.NavContext.max_rotation_deg` cap.
- ``rotation_separability_floor_deg`` — float, packaged value ``0.75`` deg.
  Roll/translation separability floor: the camera-roll analysis in the simulator
  performance report shows the matcher cannot separate a roll below ~0.75 deg from a pure
  translation, so a fitted rotation magnitude below this floor is reported with the
  rotation-unobservable sentinel variance and the
  :attr:`~spindoctor.nav_technique.diagnostics.StarFieldDiagnostics.rotation_below_separability_floor`
  diagnostics flag instead of a confident near-zero value.
- ``model_error_floor_px`` — float, packaged value ``0.0`` px. Uncalibrated model-error
  floor, added in quadrature to the reported covariance diagonal
  (``reported_cov = CRLB-form (+) model_error_floor_px**2``). Captures the SPICE pointing
  residual and body-shape error that the pattern-match residual scatter does not. The
  packaged 0.0 adds nothing until an integration-library calibration sweep sets it.
- ``psf_refine_enabled`` — boolean, packaged value ``true``. Whether matched inliers are
  re-centroided by a PSF fit; ``false`` keeps the brightness-weighted moment centroid
  everywhere.
- ``psf_refine_box_px`` — int, packaged value ``11`` px. Square box side for the PSF fit
  and the integrated-SNR estimate around each inlier. An even side, which lacks a center
  pixel, is refused at load.
- ``psf_refine_search_limit_px`` — float, packaged value ``2.0`` px. Maximum search
  distance from the moment centroid for the PSF fit; the moment is already within a pixel
  of truth.
- ``psf_refine_snr_max`` — float, packaged value ``30.0`` (dimensionless). Integrated-SNR
  ceiling for the moment/PSF crossover: an inlier whose box SNR exceeds this keeps its
  moment centroid (its noise has already fallen below the PSF fit's sub-pixel-phase bias
  floor); fainter inliers are refined with the PSF fit. The packaged value is tuned to the
  field-level crossover on a nominal background; elevated read noise or a stray-light
  gradient pulls the optimum down toward ~16-21 (see the simulator performance report).

Per-instrument overrides
------------------------

Per-instrument YAML files in ``src/spindoctor/config_files/config_2NN_instruments_*.yaml`` do not
override any of these knobs.

Confidence formula
------------------

The technique reports a calibrated confidence in :math:`[0, 1]` produced by the shared
sigmoid combination; see :doc:`dev_guide_techniques_confidence`. Spec is
``navigation.techniques.star_field_from_catalog``; consumes attributes off
:class:`~spindoctor.nav_technique.diagnostics.StarFieldDiagnostics` plus
:attr:`~spindoctor.nav_technique.technique_result.NavTechniqueResult.at_edge` and
:attr:`~spindoctor.nav_technique.technique_result.NavTechniqueResult.spurious`.

- :attr:`~spindoctor.nav_technique.diagnostics.StarFieldDiagnostics.n_inliers` — alpha = 0.803,
  offset = 6.0, divisor = 6.0, cap at 1.0. Number of detection-to-catalog inliers after
  RANSAC. Saturates at 12 inliers (offset = 6 plus full cap).
- :attr:`~spindoctor.nav_technique.diagnostics.StarFieldDiagnostics.median_residual_px` —
  alpha = 0.0, offset = 0.0, divisor = 1.0, no cap. Median position residual on inliers.
  Sign-constrained to zero by the calibration fit: with almost no failure class in the
  sim campaign the residual carried no signal. Kept wired for a future real-anchored
  calibration.
- :attr:`~spindoctor.nav_technique.diagnostics.StarFieldDiagnostics.n_detected_sources` —
  alpha = 0.0, offset = 0.0, divisor = 30.0, cap at 1.0. Number of bright sources detected
  in the image. Constant in the calibration campaign (the detector always fills its
  ``max_sources`` budget, noise peaks included), so it carries no information as wired;
  kept at zero weight.
- :attr:`~spindoctor.nav_technique.diagnostics.StarFieldDiagnostics.n_catalog_predicted` —
  alpha = 0.768, offset = 0.0, divisor = 30.0, cap at 1.0. Number of catalog stars in the
  extfov.

Hard-zero gate: :attr:`~spindoctor.nav_technique.technique_result.NavTechniqueResult.at_edge` and
:attr:`~spindoctor.nav_technique.technique_result.NavTechniqueResult.spurious` either firing forces
confidence to zero before the sigmoid evaluates. The constant baseline is
:math:`\alpha_{0} = 2.288`. A post-sigmoid ``hard_cap`` of 0.95 clamps the result: the sim
calibration campaign was near-single-class (91 of 92 non-spurious pattern matches recovered
planted truth), and near-single-class evidence cannot support confidence above ~0.95 on real
frames the sim cannot represent (distortion, smear, saturated bloom); the ceiling is
conservative pending a real-anchored calibration.

A wide-offset asterism lock (see the fallback section above) is additionally capped at
``wide_offset_confidence_cap`` (0.6) after the sigmoid evaluates, below the high-tier floor,
so it cannot claim the high tier on the strength of its fewer corroborating stars alone.

Implementation
==============

Source files:

- ``src/spindoctor/nav_technique/nav_technique_star_field.py`` —
  :class:`~spindoctor.nav_technique.nav_technique_star_field.StarFieldFromCatalogNav` and the
  hashing / RANSAC / fit helpers.
- ``src/spindoctor/nav_technique/_star_helpers.py`` — package-private helpers
  ``usable_stars`` (filter), ``gaussian_psf_kernel`` (the matched-filter kernel every star
  technique detects with), ``local_centroid`` (per-source centroid), and
  ``similarity_transform_fit`` (Kabsch / Procrustes solve).
- ``src/spindoctor/nav_technique/_star_isolation.py`` — package-private source isolation
  test (``isolation_radii``, ``isolated_response``).
- ``src/spindoctor/nav_technique/confidence.py`` — sigmoid-combination evaluator; documented at
  :doc:`dev_guide_techniques_confidence`.
- ``src/spindoctor/nav_technique/diagnostics.py`` —
  :class:`~spindoctor.nav_technique.diagnostics.StarFieldDiagnostics`; documented at
  :doc:`dev_guide_techniques_diagnostics`.

Public class
:class:`~spindoctor.nav_technique.nav_technique_star_field.StarFieldFromCatalogNav`, base
:class:`~spindoctor.nav_technique.nav_technique.NavTechnique`. Self-registers via
``__init_subclass__``.

Class attributes:

- :attr:`~spindoctor.nav_technique.nav_technique.NavTechnique.name` —
  ``'StarFieldFromCatalogNav'``.
- :attr:`~spindoctor.nav_technique.nav_technique.NavTechnique.accepts_feature_types` —
  ``frozenset({STAR})``.
- :attr:`~spindoctor.nav_technique.nav_technique.NavTechnique.requires_prior` — ``False``.
- :attr:`~spindoctor.nav_technique.nav_technique.NavTechnique.confidence_attributes` —
  ``{'at_edge', 'spurious', 'n_inliers', 'median_residual_px', 'n_detected_sources',
  'n_catalog_predicted'}``.

Public methods (autodocumented at :doc:`/api_reference/api_nav_technique`):
:meth:`~spindoctor.nav_technique.nav_technique_star_field.StarFieldFromCatalogNav.is_feasible` and
:meth:`~spindoctor.nav_technique.nav_technique_star_field.StarFieldFromCatalogNav.navigate`.

Diagnostics
-----------

:class:`~spindoctor.nav_technique.diagnostics.StarFieldDiagnostics`:

- :attr:`~spindoctor.nav_technique.diagnostics.StarFieldDiagnostics.n_inliers` — number of
  detection-to-catalog inliers. Consumed by the confidence formula and the spurious-
  detection gate.
- :attr:`~spindoctor.nav_technique.diagnostics.StarFieldDiagnostics.median_residual_px` — median
  position residual on inliers. Consumed by the confidence formula.
- :attr:`~spindoctor.nav_technique.diagnostics.StarFieldDiagnostics.n_detected_sources` — number
  of bright sources detected in the image.
- :attr:`~spindoctor.nav_technique.diagnostics.StarFieldDiagnostics.n_catalog_predicted` — number
  of catalog stars in the extfov.
- :attr:`~spindoctor.nav_technique.diagnostics.StarFieldDiagnostics.n_triplets_evaluated` —
  number of triplet candidates considered by RANSAC.
- :attr:`~spindoctor.nav_technique.diagnostics.StarFieldDiagnostics.rotation_below_separability_floor`
  — true when a co-fitted rotation's magnitude fell below the roll/translation
  separability floor (``rotation_separability_floor_deg``, default 0.75 deg per the
  camera-roll separability analysis in the simulator performance report) and the
  rotation was therefore reported with the rotation-unobservable sentinel variance
  instead of a confident near-zero value.
- :attr:`~spindoctor.nav_technique.diagnostics.StarFieldDiagnostics.wide_offset_lock` — true
  when the offset was recovered by the wide-offset asterism fallback (a few trusted
  bright-anchor seeds) rather than the strong-tier triplet RANSAC.
- :attr:`~spindoctor.nav_technique.diagnostics.StarFieldDiagnostics.wide_offset_false_lock_expectation`
  — expected number of chance locks of the achieved inlier count under the uniform-detection
  null; the false-lock significance the acceptance budget bounded. ``0.0`` for strong-tier
  matches, where the fallback did not run.

Call path
---------

Call path traced through
:meth:`~spindoctor.nav_technique.nav_technique_star_field.StarFieldFromCatalogNav.navigate`:

1. Open a logged section. Filter the offered features down to ``usable_stars``
   (predictable and not occluded by a body silhouette or ring annulus) and pull
   the predicted catalog positions / SNR off the per-feature
   :attr:`~spindoctor.feature.feature.NavFeature.geometry` and
   :attr:`~spindoctor.feature.feature.NavFeature.flags`.
2. Run the matched-filter detection over
   :attr:`~spindoctor.nav_orchestrator.nav_context.NavContext.image_ext` to find the brightest
   sources. Cap the catalog cohort at its ``max_sources`` brightest stars and the
   detection cohort at ``max_sources`` detections, those agreeing with the catalog beyond
   chance first.
3. Compute every catalog and detection triplet's (ratio, ratio, angle) hash. Scan every
   detection-triplet / catalog-triplet pair and keep all candidates whose weighted hash
   distance falls within ``hash_match_tolerance``, sorted for deterministic iteration.
4. RANSAC: for each candidate correspondence triplet, propose a similarity transform and
   count inlier matches across the full catalog cohort using ``inlier_tolerance_px``.
   Keep the transform with the most inliers.

   - **Below min_inliers.**  Try the wide-offset asterism fallback: seed a translation from
     the brightest photometry-trusted catalog stars against the brightest detections and
     accept a lock of as few as ``wide_offset_min_inliers`` inliers only when it clears the
     residual-RMS cap, retains a trusted bright anchor, and carries a chance-alignment
     expectation at or below ``wide_offset_false_lock_budget``. A wide-offset lock is
     confidence-capped at ``wide_offset_confidence_cap``. If no candidate clears the guards,
     return a spurious zero-confidence result with the diagnostic fields populated for the
     JSON sidecar.

5. Refine the inlier detection positions: for each matched inlier below the
   ``psf_refine_snr_max`` integrated-SNR ceiling, replace its moment centroid with a
   maximum-likelihood PSF fit (``obs.star_psf().find_position``, half-pixel-corrected);
   brighter inliers and failed fits keep the moment. Skipped entirely when
   ``psf_refine_enabled`` is ``false`` or the obs exposes no ``star_psf()``.
6. Refit on the (refined) inlier correspondences: with ``fit_camera_rotation`` false a
   Tukey-biweight-reweighted mean translation (an unweighted pass seeds the residual scale,
   then one biweight-reweighted pass); with it true, the same two-pass Tukey reweighting
   drives a Procrustes / Kabsch fit via ``similarity_transform_fit``. Without rotation the
   translation is the reported offset. With rotation the translation is restated about
   the weighted catalog centroid, the search-window test reads it there, and it is
   converted to the boresight before it is reported (see :doc:`dev_guide_rotation`).
7. Result-shape branches on
   :attr:`~spindoctor.nav_orchestrator.nav_context.NavContext.fit_camera_rotation`:

   - **Translation only** (``fit_camera_rotation`` false). The (2, 2) covariance comes
     from the Tukey-weighted inlier residual scatter (per-axis reduced chi-square over
     the total weight, floored at the pure inverse-precision, plus the squared
     ``model_error_floor_px``).
     :attr:`~spindoctor.nav_technique.technique_result.NavTechniqueResult.rotation_rad` and
     :attr:`~spindoctor.nav_technique.technique_result.NavTechniqueResult.sigma_rotation_rad` are
     ``None``.
   - **Rotation fit.**  The (3, 3) covariance has the per-axis translation variances
     (same algebra as above with three fitted parameters) and the rotation variance from
     the inverse rotation Fisher information built on the per-vertex lever arms about the
     weighted catalog centroid. When the fitted rotation magnitude falls below the
     ``rotation_separability_floor_deg`` floor,
     :attr:`~spindoctor.nav_technique.technique_result.NavTechniqueResult.rotation_rad` keeps
     the fitted value but the rotation variance is replaced by the rotation-unobservable
     sentinel. (A one-inlier rotation fit cannot occur: ``pattern_match_min_inliers`` is
     validated to be at least 3 at load time.)

8. Apply the at-edge tests against the search-window axis bounds and the rotation cap.
9. Build a :class:`~spindoctor.nav_technique.diagnostics.StarFieldDiagnostics`, evaluate the
   confidence spec via :func:`~spindoctor.nav_technique.confidence.evaluate_sigmoid_combination`,
   log the breakdown via
   :func:`~spindoctor.nav_technique.nav_technique.log_confidence_breakdown`, and assemble the
   :class:`~spindoctor.nav_technique.technique_result.NavTechniqueResult`.

The :attr:`~spindoctor.nav_technique.technique_result.NavTechniqueResult.feature_ids` field
preserves every consumed
:attr:`~spindoctor.feature.feature.NavFeature.feature_id` so the orchestrator's curator can
attribute each per-star contribution at audit time.

Examples
========

``star_dominated`` (Cassini ISS WAC, image ``W1580760393_1``)
    Dense star field with no body in FOV. The stars model emits one ``STAR`` feature per
    predictable catalog star;
    :class:`~spindoctor.nav_technique.nav_technique_star_field.StarFieldFromCatalogNav` runs the
    triplet hash against the detected sources, lands on a similarity transform with several
    inliers, and reports a translation against the operator-verified offset
    :math:`(\Delta v, \Delta u) = (-2.68, -3.68)` px. The pass-2
    :class:`~spindoctor.nav_technique.nav_technique_star_refine.StarRefineNav` consumes this prior
    and polishes the offset using the full predictable cohort; see
    :doc:`dev_guide_techniques_star_refine` for that walk-through.

``stars_plus_body`` (Cassini long-exposure background-stars scene class)
    One body and at least three usable catalog stars in the same FOV. The stars model emits
    one ``STAR`` feature per predictable catalog star whose predicted position lies outside
    the body silhouette and any ring annulus; the body model emits
    a ``LIMB_ARC`` (or ``BODY_BLOB``) for the body. On pass 1, the
    :class:`~spindoctor.nav_technique.nav_technique_body_limb.BodyLimbNav` consumes the body's
    feature first and the orchestrator's ensemble combine populates the per-image prior
    from the limb-derived offset.
    :class:`~spindoctor.nav_technique.nav_technique_star_field.StarFieldFromCatalogNav` runs in
    parallel on the star cohort: the triplet hash matches the predicted catalog stars
    against detected sources, the RANSAC inlier set lands on the same translation as the
    body fit, and the ensemble combine tightens the per-image covariance. On pass 2 the
    :class:`~spindoctor.nav_technique.nav_technique_star_refine.StarRefineNav` consumes the
    cohort and polishes the offset further.

``faint_stars`` (Galileo SSI / Voyager outer-leg scene class)
    Every catalog star in the FOV is fainter than the per-observation limiting magnitude
    ``obs.star_max_usable_vmag()``. The stars model emits no ``STAR`` features that clear
    the magnitude gate. The technique's
    :meth:`~spindoctor.nav_technique.nav_technique_star_field.StarFieldFromCatalogNav.is_feasible`
    fails with reason ``fewer_than_3_predicted_stars (got 0)`` and the technique skips its
    navigate pass entirely. The orchestrator falls back to whichever body- or ring-derived technique is
    feasible on the scene and surfaces the per-technique infeasibility on the per-image
    :class:`~spindoctor.nav_orchestrator.nav_result.NavResult` so the curator records which gate
    fired.
