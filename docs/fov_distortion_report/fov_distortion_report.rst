=========================================
FOV Distortion and Camera-Twist Report
=========================================

This chapter reports how much residual camera-pointing error survives, per
instrument, after the SpinDoctor navigation pipeline applies the geometry it
already knows. It measures two quantities directly from star fields: the
rotational error of the field of view (the camera twist) and the lateral
distortion that remains after the known distortion model is removed. It is a
standalone chapter, separate from the user and developer guides, and is
regenerable on demand from the star-frame cohorts and the analysis driver.

The star field is the one scene with per-pixel ground truth good to a fraction
of a pixel across the whole frame, so it is the natural instrument for both
measurements: every catalog star is a point whose true image position is known
independently of the spacecraft pointing.

.. contents::
   :local:
   :depth: 2

Purpose and scope
=================

The oops geometry library implements the per-instrument distortion model for
every supported camera and applies it wherever pixel coordinates and look
vectors are interconverted. Navigation therefore already corrects the *known*
distortion. What remains unmeasured is the **residual**: the field-position
dependent error left after that model is applied, and the frame-to-frame
rotation of the field that a translation-only pointing solution never removes.
This report quantifies both, per instrument, and states what each result means
for two consumers.

**Camera twist.** A single rigid rotation of the field about the optical center.
Its value on one frame is one measurement; the property that matters is whether,
across many frames of an instrument, the twist is a single common value or
scatters:

* A common value is a static camera-frame alignment error. It can be folded into
  a corrected pointing kernel once and removed for every image, after which
  per-frame rotation fitting during navigation buys nothing.
* A scatter that is large in its own right is genuine per-frame attitude error.
  No static kernel can remove it, so navigation must fit the rotation per frame
  where accuracy at the field edge matters.

The pipeline can fit a per-frame camera rotation, but the fit is slow, so it is
enabled per instrument only where it earns its cost. This report produces a
per-instrument recommendation for that setting grounded in the measured twist
scatter.

**Lateral residual distortion.** The displacement of each star that remains after
the pointing translation and the twist are removed. Its radial part is fitted
with the same low-order polynomial the simulator distortion stage plants, so the
measured coefficients feed the simulator's per-instrument defaults directly; its
non-radial part is reported as a scalar amplitude.

Methodology
===========

Per-frame measurement
---------------------

For one image the analysis:

1. Loads the observation and runs star-only navigation to recover the
   translation prior -- the residual spacecraft pointing offset ``(dv, du)``.
2. Predicts every catalog star the star model would use and, shifting each
   prediction by the pointing offset, fits a sub-pixel Gaussian centroid to the
   image at that location.
3. Rejects stars with no detectable peak, a centroid that ran to the search
   limit, or a post-fit residual far larger than the rest.

The surviving predicted / detected pairs are the per-star residual field. The
navigation offset is used only to place the centroid search windows; the twist
and distortion are fitted from the pairs themselves, so the measurement does not
depend on navigation having fitted a rotation. The rotation fit is forced on for
the measurement regardless of the instrument's shipped rotation-fitting setting,
because that setting is an output of this study rather than an input.

Decomposition
-------------

The total predicted-to-detected displacement is separated into three physically
distinct parts:

* A **global translation** -- the residual pointing offset that plain navigation
  already removes. It is not a camera defect and is discarded.
* A **rigid rotation about the optical center** -- the twist -- fitted by a
  weighted orthogonal-Procrustes (Kabsch) solution for the proper rotation and
  translation that best map the catalog cloud onto the detected cloud.
* The **residual after translation and rotation are removed** -- the lateral
  distortion. Its radial component (the projection onto the outward line from the
  optical center) is fitted against a low-order polynomial in the normalized
  field radius; its tangential component's RMS is reported as the non-radial
  wander.

A radial distortion field and a rigid rotation are not quite orthogonal -- a
strong radial term biases a single-pass rotation fit and vice versa -- so the
two fits are alternated until they converge, which takes a couple of iterations.

The radial model is matched to the simulator distortion warp
``source = center + (p - center) * (1 + k1 * rho_n**2 + k2 * rho_n**4)``, where
``rho_n`` is the field radius normalized by half the image diagonal. Under that
warp the radial displacement in pixels is
``rho_ref * (k1 * rho_n**3 + k2 * rho_n**5)``, so fitting the radial residual on
the ``rho_n**3`` and ``rho_n**5`` basis recovers ``k1`` and ``k2`` directly.

The distortion stage works in pixel-centric coordinates on the render grid, and
``center`` and ``p`` are positions there, while a scene states its optical
center as ``optics.distortion.center_v`` / ``center_u`` in pixel-corner
coordinates on the detector grid and the stage converts it. See
:ref:`coordinate-systems`.

Per-instrument aggregation
--------------------------

The per-frame twists are combined into an inverse-variance-weighted mean and a
frame-to-frame scatter. The verdict keys on the scatter expressed as its
displacement at the field corner in pixels -- the quantity navigation actually
cares about -- rather than on the formal chi-square. A very precise per-frame
twist fit drives the reduced chi-square large on a scatter that is operationally
negligible, so the chi-square is reported as a diagnostic but does not decide the
verdict. When the corner-displacement scatter is below a small fraction of a
pixel the twist counts as a single common value; otherwise it is called
frame-varying. The per-star radial residuals of every frame are pooled and fitted
once to give the instrument's aggregate radial distortion model.

The recommendation follows from the verdict: a frame-varying twist recommends
per-frame rotation fitting; a consistent twist large enough to displace the field
corner meaningfully recommends a fixed kernel correction with rotation fitting
left off; a consistent and negligible twist recommends neither.

Separating distortion from centroiding noise
--------------------------------------------

Two effects both grow with field radius and must not be conflated. Star-catalog
astrometric error is field-position-independent and averages down across a frame.
Point-spread-function centroiding error, in contrast, grows toward the corners,
exactly where the distortion is largest, because a star's image there is sampled
by fewer well-behaved pixels. The report presents the post-fit residual RMS
against field radius so the centroiding floor is visible as a separate curve; the
centroiding contribution is modeled explicitly and not assumed separable from the
distortion.

Per-instrument results
======================

.. note::

   The tables and figures in this section are regenerated by the analysis
   driver over the committed star-frame cohorts. See :ref:`fov-running` for the
   command. The measurements carry sub-millipixel numerical jitter across runs;
   treat the twist and distortion values as the stable quantity and the final
   digit as indicative.

Camera twist
------------

The twist is expressed both as an angle and as the displacement it produces at
the field corner (half the image diagonal), which is the quantity navigation
sees. "Frames kept" counts the cohort frames on which star navigation locked and
enough stars survived the centroid and residual tests.

.. list-table:: Per-instrument camera twist
   :header-rows: 1
   :widths: 26 12 20 12 12 18

   * - Instrument
     - Frames kept
     - Mean twist (deg)
     - Corner (px)
     - Scatter (px)
     - Verdict
   * - Cassini ISS NAC
     - 50 / 50
     - +0.0115 +/- 0.0002
     - +0.15
     - 0.039
     - consistent
   * - Cassini ISS WAC
     - 46 / 50
     - -0.0115 +/- 0.0002
     - -0.15
     - 0.037
     - consistent
   * - Galileo SSI
     - 18 / 18
     - -0.0567 +/- 0.0016
     - -0.56
     - 0.076
     - consistent
   * - New Horizons LORRI (pre-KE)
     - 48 / 48
     - +0.1907 +/- 0.0004
     - +2.41
     - 0.052
     - consistent
   * - New Horizons LORRI (post-KE)
     - 80 / 81
     - +0.1825 +/- 0.0011
     - +2.31
     - 0.420
     - frame-varying
   * - Voyager 1 ISS NAC
     - 0 / 4
     - unmeasured
     - --
     - --
     - too few stars
   * - Voyager 1 ISS WAC
     - 4 / 4
     - +0.4473 +/- 0.0071
     - +5.52
     - 0.288
     - frame-varying
   * - Voyager 2 ISS NAC
     - 19 / 27
     - +0.0383 +/- 0.0030
     - +0.47
     - 0.612
     - frame-varying
   * - Voyager 2 ISS WAC
     - 20 / 45
     - +0.2111 +/- 0.0040
     - +2.61
     - 0.840
     - frame-varying

The three regimes appear directly in the sample figures. A well-aligned camera
(Cassini ISS NAC) shows a residual field with no coherent rotation once the
translation is removed:

.. figure:: _figures/coiss_nac_sample.png
   :width: 100%
   :alt: Cassini ISS NAC residual field, twist removed, and radial profile.

   Cassini ISS NAC. Left: the per-star residual field with the mean translation
   removed, arrows magnified. Middle: the residual after the fitted twist is
   removed. Right: the radial residual against field radius with the fitted
   model. The twist is negligible and the distortion is a few hundredths of a
   pixel.

.. figure:: _figures/coiss_nac_twist.png
   :width: 100%
   :alt: Cassini ISS NAC per-frame twist across the cohort.

   Cassini ISS NAC per-frame twist. The frame-to-frame scatter (0.039 px at the
   corner) is far below the threshold, so the small mean twist is one common
   value.

A camera with a real static twist (New Horizons LORRI, pre-KE) shows a coherent
rotation in the residual field that the same value removes on every frame:

.. figure:: _figures/nhlorri_pre_ke_sample.png
   :width: 100%
   :alt: New Horizons LORRI residual field, twist removed, and radial profile.

   New Horizons LORRI (pre-KE). The residual field carries a coherent rotation
   (a +0.19 deg twist, +2.4 px at the corner) that the fit removes cleanly,
   leaving a small distortion residual.

.. figure:: _figures/nhlorri_pre_ke_twist.png
   :width: 100%
   :alt: New Horizons LORRI per-frame twist across the cohort.

   New Horizons LORRI (pre-KE) per-frame twist. The twist sits tightly on a
   single non-zero value (corner scatter 0.052 px over 48 frames): a static
   camera-frame alignment error.

A camera whose twist varies frame to frame (Voyager 2 ISS WAC) shows a large
rotation whose value changes from image to image:

.. figure:: _figures/vg2iss_wac_sample.png
   :width: 100%
   :alt: Voyager 2 ISS WAC residual field, twist removed, and radial profile.

   Voyager 2 ISS WAC. The residual field carries a large rotation, and a large
   distortion residual, reflecting the resampled vidicon geometry.

.. figure:: _figures/vg2iss_wac_twist.png
   :width: 100%
   :alt: Voyager 2 ISS WAC per-frame twist across the cohort.

   Voyager 2 ISS WAC per-frame twist. The 14 frames numbered C1205015 to
   C1205312 sit between +0.16 and +0.24 deg, and five frames (C1204825 to
   C1204858, and C2036713) sit between +0.27 and +0.35 deg. The scatter, 0.84 px at the corner, is well above
   the threshold: per-frame attitude error that a static kernel cannot remove.
   The frame at +0.06 deg is the one whose star-only lock lies 450 px from the
   others (see the distortion results below).

The post-KE LORRI scatter, 0.42 px at the corner, is the size of the per-frame
twist uncertainty on those frames (a median of 0.029 deg against a scatter of
0.033 deg, reduced chi-square 1.9). The scatter is above the corner threshold,
which makes the verdict frame-varying, but the measurements do not resolve a
variation beyond their own noise. The post-KE mean twist is 0.008 deg below the
pre-KE value.

The Voyager 1 wide-angle twist rests on four frames of one Taurus sequence,
taken within an hour of each other, which span +0.424 to +0.474 deg.

The remaining kept instruments are shown below for completeness.

.. figure:: _figures/coiss_wac_sample.png
   :width: 100%
   :alt: Cassini ISS WAC residual field, twist removed, and radial profile.

   Cassini ISS WAC. A negligible common twist, opposite in sign to the NAC, and
   a small distortion.

.. figure:: _figures/gossi_sample.png
   :width: 100%
   :alt: Galileo SSI residual field, twist removed, and radial profile.

   Galileo SSI. A consistent -0.057 deg twist across all 18 frames.

.. figure:: _figures/vg2iss_nac_sample.png
   :width: 100%
   :alt: Voyager 2 ISS NAC residual field, twist removed, and radial profile.

   Voyager 2 ISS NAC. A frame-varying twist and a radial distortion below the
   residual floor.

.. figure:: _figures/vg1iss_wac_sample.png
   :width: 100%
   :alt: Voyager 1 ISS WAC residual field, twist removed, and radial profile.

   Voyager 1 ISS WAC. A large rotation (+0.45 deg, 5.5 px at the corner) and a
   radial distortion of several tenths of a pixel.

Lateral residual distortion
---------------------------

The radial distortion coefficients are reported in the simulator distortion
stage's convention (``k1`` on ``rho_n**2``, ``k2`` on ``rho_n**4``, with
``rho_n`` the field radius over half the image diagonal). The radial and
non-radial RMS are the amplitudes of the distortion signal; the residual floor
is the median per-frame RMS after the radial model is removed, set by centroid
and star-catalog noise.

.. list-table:: Per-instrument residual distortion
   :header-rows: 1
   :widths: 26 14 14 16 16 14

   * - Instrument
     - k1
     - k2
     - Radial RMS (px)
     - Non-radial RMS (px)
     - Floor (px)
   * - Cassini ISS NAC
     - +3.2e-04
     - -3.5e-04
     - 0.048
     - 0.068
     - 0.081
   * - Cassini ISS WAC
     - +9.0e-06
     - +5.5e-05
     - 0.086
     - 0.073
     - 0.053
   * - Galileo SSI
     - -2.2e-03
     - +2.0e-03
     - 0.224
     - 0.154
     - 0.181
   * - New Horizons LORRI (pre-KE)
     - +4.1e-04
     - -5.5e-04
     - 0.104
     - 0.098
     - 0.126
   * - New Horizons LORRI (post-KE)
     - -2.5e-06
     - +1.1e-07
     - 0.244
     - 0.186
     - 0.310
   * - Voyager 1 ISS WAC
     - -9.9e-03
     - +1.8e-02
     - 0.305
     - 0.239
     - 0.244
   * - Voyager 2 ISS NAC
     - -6.0e-04
     - +1.4e-03
     - 0.350
     - 0.382
     - 0.333
   * - Voyager 2 ISS WAC (20 frames)
     - +1.4e-03
     - -1.3e-03
     - 0.521
     - 0.436
     - 0.333
   * - Voyager 2 ISS WAC (16 frames)
     - -6.7e-03
     - +1.6e-02
     - 0.341
     - 0.203
     - 0.318

The two Voyager 2 wide-angle rows differ by five frames. One kept frame, C2000214,
locks 450 px from the other frames, and its stars leave residuals of about 2 px
after the radial fit. Pooled with the rest, that frame and its stars set the
fit. The 16-frame row leaves it out, together with the three frames whose
residual floor exceeds twice the cohort median (0.69 to 0.98 px). The analysis
driver pools every kept frame, so its summary gives the 20-frame row; the
16-frame row is the same pooled fit over the subset.

``k1`` and ``k2`` are fitted to the cohort's stars, and the polynomial outside
them is an extrapolation. The farthest stars sit at 0.79 of the half
diagonal on the Voyager 1 wide-angle frames, at 0.74 on the 16 Voyager 2
wide-angle frames, and at 0.95 on the Voyager 2 narrow-angle frames. The
Voyager 1 wide-angle fit moves a star by -0.5 px at 0.57 and by +0.56 px at 0.79,
and gives 6 px at the corner. Four stars beyond 0.65 set its outer rise.

The pooled radial profile and the residual-floor curve are shown for a
well-behaved camera and for the Voyager cameras:

.. figure:: _figures/coiss_nac_radial.png
   :width: 100%
   :alt: Cassini ISS NAC pooled radial distortion and residual floor.

   Cassini ISS NAC. Left: the pooled per-star radial residual against field
   radius with the aggregate model. Right: the post-fit residual RMS against
   radius, the centroid-plus-astrometric floor. The distortion is a few
   hundredths of a pixel and the floor rises modestly toward the edge.

Galileo SSI carries a barrel distortion. The pooled radial residual falls
steadily toward the edge and reaches about -0.26 px at 0.8 of the half
diagonal, above the 0.18 px floor: a real distortion the navigator does not
remove.

.. figure:: _figures/gossi_radial.png
   :width: 100%
   :alt: Galileo SSI pooled radial distortion and residual floor.

   Galileo SSI. The radial residual falls to about -0.26 px at 0.8 of the half
   diagonal (``k1`` -2.2e-03, ``k2`` +2.0e-03), pooled over 177 stars on 18
   frames.

New Horizons LORRI carries only a small radial distortion: at most 0.06 px
inside 0.95 of the half diagonal, below its own centroid-plus-astrometric floor
of 0.13 px, so the radial term is barely above the noise. LORRI's significant
signature is the twist. The post-KE frames give a radial term of zero to the
digits reported, against a floor of 0.31 px.

.. figure:: _figures/nhlorri_pre_ke_radial.png
   :width: 100%
   :alt: New Horizons LORRI pooled radial distortion and residual floor.

   New Horizons LORRI (pre-KE). The radial residual is a hump of a few
   hundredths of a pixel (``k1`` +4.1e-04, ``k2`` -5.5e-04) sitting below the
   floor.

.. figure:: _figures/vg1iss_wac_radial.png
   :width: 100%
   :alt: Voyager 1 ISS WAC pooled radial distortion and residual floor.

   Voyager 1 ISS WAC. The radial residual dips to about -0.5 px at mid-field
   and rises past 0.65 of the half diagonal, pooled over 35 stars on four frames.

.. figure:: _figures/vg2iss_wac_radial.png
   :width: 100%
   :alt: Voyager 2 ISS WAC pooled radial distortion and residual floor.

   Voyager 2 ISS WAC, all 20 kept frames. The stars of C2000214 scatter by
   2 px or more and flatten the aggregate model; the floor is high, a
   consequence of the resampled vidicon geometry.

Non-rotational distortion field
-------------------------------

The radial model captures only the rotationally symmetric part of the
distortion. The full non-rotational distortion -- everything left after the
translation and the twist are removed -- also carries a non-radial part:
tangential distortion and optical decentering, which a radial polynomial cannot
represent. Pooling every star's post-twist residual and averaging it into a grid
over the field of view maps that structure directly. The left panel of each
figure is the full non-rotational field; the right panel is the non-radial
component alone, with each residual's radial projection removed.

.. figure:: _figures/coiss_nac_distortion_map.png
   :width: 100%
   :alt: Cassini ISS NAC non-rotational distortion field and non-radial component.

   Cassini ISS NAC. The full field (left) is a few hundredths of a pixel with
   little coherent structure, and the non-radial component (right) is at the
   noise floor: the residual distortion is small and close to radially
   symmetric.

.. figure:: _figures/vg2iss_wac_distortion_map.png
   :width: 100%
   :alt: Voyager 2 ISS WAC non-rotational distortion field and non-radial component.

   Voyager 2 ISS WAC, all 20 kept frames. The full field (left) reaches several
   tenths of a pixel, and the non-radial component (right) is a substantial
   fraction of it.

Interpretation and recommendations
==================================

Rotation fitting during navigation
----------------------------------

* **Cassini ISS NAC and WAC.** The twist is one common value near +/-0.01 deg,
  which displaces the field corner by ~0.15 px, and its frame-to-frame scatter
  is below 0.04 px. Per-frame rotation fitting is unnecessary and no kernel
  correction is warranted; the shipped setting with rotation fitting off is
  correct. The residual distortion is a few hundredths of a pixel, and the
  star-technique accuracy floor is 0.05 to 0.08 px.
* **New Horizons LORRI.** The pre-KE twist is a clean, common +0.191 deg
  (+2.4 px at the corner) with a corner scatter of 0.052 px over 48 frames: a
  static camera-frame alignment error. The post-KE frames give +0.183 deg, with a
  scatter the size of their per-frame uncertainty. It is a strong candidate for a
  fixed pointing kernel correction, after which per-frame rotation fitting is not
  needed.
* **Galileo SSI.** The twist is a common -0.057 deg (-0.56 px at the corner)
  across all 18 frames, with a corner scatter of 0.076 px. The fixed twist holds
  on the full cohort, which points to a static kernel correction rather than
  per-frame fitting.
* **Voyager ISS.** The twist is frame-varying on the three cameras that keep
  frames: the corner scatter is 0.29 px on the Voyager 1 wide-angle camera, 0.61
  px on the Voyager 2 narrow-angle camera, and 0.84 px on the Voyager 2
  wide-angle camera, each above the threshold. The mean twist is large on the two
  wide-angle cameras (+0.45 deg, 5.5 px at the corner, and +0.21 deg, 2.6 px). No
  static kernel removes a frame-varying twist, so navigation must fit the
  rotation per frame for these cameras where accuracy at the field edge matters.
  This is the measured basis for per-frame rotation fitting on Voyager. The
  navigator's Voyager settings keep rotation fitting off on the grounds that the
  fit is too slow, and the timing below shows that on star fields the fit adds
  negligible time. On star fields the measurement supports turning it on; frames
  that navigate on the body and ring techniques need their own timing. The
  residual floor is high (0.24 to 0.33 px), so the Voyager distortion numbers
  carry lower confidence than the twist verdicts.

Feeding the simulator and the pointing kernels
----------------------------------------------

The per-instrument radial coefficients ``k1`` and ``k2`` are reported in the
simulator distortion stage's convention and populate that stage's per-instrument
residual-distortion defaults. Each simulator camera takes its own cohort's
pooled values where the cohort keeps enough frames for a stable fit: Galileo SSI
(18 frames), New Horizons LORRI from the pre-KE cohort (48 frames), the Voyager 2
narrow-angle camera (19 frames), and the Voyager 1 wide-angle camera (4 frames,
the verified library star frames). The Voyager 2 wide-angle camera keeps the
block measured on its 14 earlier locked frames (``k1`` -6.88e-03, ``k2``
1.46e-02), because the 20-frame pooled fit is set by one wrong lock and the
16-frame fit reproduces that block within 10%. The Voyager 1 narrow-angle camera
keeps the same Voyager 2 wide-angle block, because none of its frames keeps
enough stars.

The simulator's non-radial wander amplitude is set separately: it is 0.0 px for
Cassini ISS NAC, Cassini ISS WAC, Galileo SSI, and New Horizons LORRI, whose
measured non-radial RMS is at or below the floor, and 0.2 px for the four
Voyager cameras, whose measured non-radial RMS (0.20 to 0.38 px) does not
separate from their floor. The confidence calibration and the operator-curated
image library do not use the instrument-default distortion, so updating it
leaves them untouched. The consistent twists (New Horizons LORRI, Galileo SSI)
are the static corrections a future instrument or frame kernel would absorb;
they are recorded here with their uncertainties so a kernel build can adopt
them. The frame-varying Voyager twists are not kernel-correctable and are
recorded instead as the justification for per-frame rotation fitting.

Cost of per-frame rotation fitting
----------------------------------

Because the Voyager twist is frame-varying, navigation must fit the rotation per
frame -- but only if that fit is affordable. Running the main navigation pipeline
over 19 locked Voyager 2 frames twice, with rotation fitting off and on,
measures that cost directly. On these star fields the fit is essentially free:

.. list-table:: Main-pipeline navigation time on locked Voyager 2 frames
   :header-rows: 1
   :widths: 30 22 22 22

   * - Cohort
     - Rotation off (s/frame)
     - Rotation on (s/frame)
     - Added by rotation
   * - Voyager 2 ISS WAC + NAC (19 frames)
     - 4.61
     - 4.61
     - -0.02 (x0.99)

The star-technique rotation fit is a small similarity refit on the matched
stars, not a search, so it adds a negligible fraction of the per-frame time
(median 4.61 s either way), which is dominated by image loading and the shared
per-image derivatives. All nineteen locked frames navigate successfully with
rotation fitting on and recover a per-frame twist of 0.02 to 0.51 deg. The cost
objection to rotation fitting does not hold for star-field navigation; it
would need separate measurement on frames whose navigation rests on the
distance-transform body and ring techniques, where the rotation enters a
higher-dimensional fit.

Confidence and yield
--------------------

The Cassini, Galileo, and New Horizons LORRI cohorts keep nearly every frame
and give the most trustworthy numbers. The Voyager 2 cohorts keep 19 of 27 and
20 of 45 frames, and the Voyager 1 wide-angle cohort keeps all four of its
frames, so its values are provisional. Where an instrument's residual floor
approaches its measured distortion amplitude (Voyager), the distortion is an
upper bound rather than a precise value; the twist verdict remains robust
because the frame-to-frame scatter exceeds the per-frame twist uncertainty by
several fold.

The Voyager fits also depend on how many catalog stars each frame offers to the
centroid search, which the cohort file caps at 15. With a cap of 50, the four
Voyager 1 wide-angle frames keep 59 stars, and the pooled fit becomes ``k1``
-2.9e-03 and ``k2`` +8.4e-03: -0.07 px at half the half diagonal and +0.56 px at
0.75, against -0.47 px and +0.14 px at a cap of 15. The 20 Voyager 2 wide-angle
frames keep 479 stars at a cap of 50. C2000214 then fails to lock, another frame
takes its place, and the pooled fit gives ``k1`` -3.8e-03 and ``k2`` +1.0e-02.
The twists of C1204836, C1204847, and C1204858 fall from +0.32 to +0.35 deg to
+0.20 to +0.23 deg, and the corner scatter falls from 0.84 px to 0.55 px, which is
above the threshold. The Galileo fit moves by less than 0.02 px inside its
farthest star between the two caps.

Frames that do not lock
=======================

A frame contributes a measurement only if star-only navigation locks and enough
stars survive the centroid and residual tests. The per-frame CSV records the
status of every attempted frame, and the kept count per instrument appears in
the tables above. These cohorts lose frames:

* **Voyager 1 ISS NAC.** All four frames lock: the three verified library star
  frames (C1737332, C1737336, and C1737348) and C3479608. The centroid search
  keeps one star on each library frame and none on C3479608, short of the
  minimum of four per frame, with the star cap at 15 or at 50.
* **Voyager 2 ISS NAC.** 23 of 27 frames lock and 19 keep enough stars.
* **Voyager 2 ISS WAC.** 21 of 45 frames lock, 20 keep enough stars, and 3
  fail to load.
* **New Horizons LORRI (post-KE).** 80 of 81 frames lock and are kept; one fails
  to load.

Each Voyager camera also carries a larger candidate frame list. On the
candidate lists the Voyager 1 NAC keeps 2 of 234 frames (50 lock), the Voyager 1
WAC 17 of 57 (30 lock), the Voyager 2 NAC 25 of 255 (45 lock), and the Voyager
2 WAC 25 of 575 (40 lock). Most of the misses fail navigation on sparse, faint
fields or fail to load. The candidate frames' locks are not verified, and the
lists extend the Voyager 1 wide-angle measurement to 17 frames: +0.434 deg mean
twist with a corner scatter of 1.48 px, and ``k1`` -4.1e-03, ``k2`` +8.3e-03.
The four verified frames are among them.

The Voyager entries also under-represent the instrument spread: Voyager 1 and
Voyager 2 flew separate cameras, and each mission's narrow- and wide-angle
cameras have distinct optics. Each is a separate cohort here. Three of the four
cameras keep frames, and their twists and distortions differ from each other. A
full Voyager characterization needs a kept set for the Voyager 1 narrow-angle
camera as well.

.. _fov-running:

Regenerating this report
========================

The analysis lives in ``util/fov_distortion/``. After configuring the navigation
environment, from the repository root:

.. code-block:: bash

   python util/fov_distortion/run.py util/fov_distortion/configs/coiss_nac.yaml --report-figures

Each cohort YAML in ``util/fov_distortion/configs/`` lists the star frames of one
instrument and camera. The driver writes a per-frame CSV, a JSON summary, and the
figures embedded above; ``--report-figures`` writes the figures into this chapter's
``_figures`` directory.
