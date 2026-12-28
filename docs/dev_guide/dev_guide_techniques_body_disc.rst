==========================================================
Body Disc Correlate (BodyDiscCorrelateNav)
==========================================================

Overview
========

:class:`~spindoctor.nav_technique.nav_technique_body_disc.BodyDiscCorrelateNav` recovers a single
translation by full-disc normalized cross-correlation against a composite template fused
from every offered ``BODY_DISC`` feature. Per-body templates are painted into a single
postage stamp (where two bodies overlap, the closer body hides as much of each pixel as it
covers), the result is run through the shared pyramid-NCC machinery in :mod:`spindoctor.support.correlate`, and the chosen
peak is returned with a Cramer-Rao-lower-bound covariance derived from the local correlation
curvature. Multi-body composites improve the peak's signal-to-noise as roughly
:math:`\sqrt{N}` for ``N`` bodies and remove the "swap moon assignments" mode-failure that
plagues per-body solo correlation.

Feasibility passes when at least one offered ``BODY_DISC`` feature carries a template payload;
feasibility fails when no offered feature has one (a body model that emitted only
``LIMB_ARC`` / ``BODY_BLOB`` without an accompanying disc).

Theory
======

The technique fits a per-image translation by maximizing the normalized cross-correlation
between the composite template and the observed image. It does not measure the camera's
roll (see "Camera roll").

.. _body-disc-composite:

Composite template construction
-------------------------------

When more than one body emits a ``BODY_DISC`` feature, the per-body templates are fused into a
single composite, painted from the farthest body to the closest. Each template pixel holds the
body's light averaged over the pixel's area, and the feature's ``template_coverage`` gives the
fraction :math:`c` of the pixel that lies inside the body's outline. Painting a body with
template value :math:`t` over the composite :math:`T` built so far sets each of its pixels to

.. math::

   T \leftarrow t + (1 - c)\,T.

A pixel the closer body covers whole holds only its light. A limb pixel it half covers holds
its template plus half of the farther body's light. A pixel the closer body does not touch
keeps the farther body's value. The rule treats the farther body's light as spread evenly over
the pixel, which matches the camera wherever the farther body fills the pixel. Where both
bodies' edges cross the same pixel, the coverages cannot say which parts of the pixel each body
covers, so the blend there is an approximation. A feature without a coverage covers its
masked pixels whole and overwrites them. The fused mask is the union of the per-body masks.
The fused template carries one combined bounding box, one fused brightness image, and one
fused mask; the
:func:`~spindoctor.feature.composition.compose_template_features` helper does the work.

Cost function
-------------

Let :math:`T` be the composite template image and :math:`M` the composite template mask.
Let :math:`I` be the observed image (or a mode-selected gradient of it; see below). The
technique maximizes the normalized cross-correlation

.. math::

    \mathrm{NCC}(\Delta v, \Delta u) =
        \frac{\langle T, I_{\Delta v, \Delta u} \rangle_{M}}
             {\sqrt{\langle T, T \rangle_{M} \cdot \langle I_{\Delta v, \Delta u},
                                          I_{\Delta v, \Delta u} \rangle_{M}}}

over the integer offsets :math:`(\Delta v, \Delta u)` in the per-instrument search window,
where :math:`\langle \cdot, \cdot \rangle_{M}` denotes the masked inner product (only pixels
where :math:`M = \mathrm{True}` contribute). Sub-pixel refinement comes from a localized
upsampled-DFT (Guizar-Sicairos) of the cross-power spectrum, reaching a resolution of
``1 / correlation_fft_upsample_factor`` px (1/128 px by default). The coarser pyramid
levels search within half a pixel of the integer peak; the final full-resolution pass
refines on a high-pass surface around the NCC's own sub-pixel estimate (see "High-pass
refinement on the final pass"). The refinement is evaluated on the **raw-intensity**
surfaces even when the integer peak was chosen on the gradient
surfaces, so a gradient-mode peak does not carry the gradient-magnitude rectification bias
(the magnitude rectifies the signal, making the cross-power peak non-smooth at its apex)
into the reported offset; the template gradient structure provides the matched-filter
statistical covariance term (see "Sources of uncertainty"). The ring annulus technique
refines its final pass on the NCC surface instead; see
:doc:`dev_guide_techniques_ring_annulus`.

Sub-pixel refinement band-limit (``refine_lowpass_sigma_px``)
-------------------------------------------------------------

Before the cross-power spectrum is formed, the full-resolution refinement low-passes both
surfaces -- the image and the (already mask-multiplied) template -- with a Gaussian of
``refine_lowpass_sigma_px`` (default 1.0 px).

**Why.** The template is an oversampled but otherwise *sharp* Lambert silhouette, and a real
or simulated body has an equally sharp (PSF-aside) limb whose edge profile does not match the
template's. Cross-correlating two sharp surfaces with differing edge profiles aliases the
cross-power peak: the high-frequency edge content beats against the sampling grid and shifts
the peak by an amount that depends on the sub-pixel phase. The result is an odd S-curve in the
recovered offset -- zero at integer and half-pixel offsets, growing to a peak near the
quarter-pixel -- which is *per-axis separable* (a pure-``v`` offset biases ``v`` only). The
matched low-pass removes the high-frequency mismatch that drives the aliasing, so the peak
lands on the true shift. The localized upsampled DFT still resolves the smoothed peak to
1/128 px, so the band-limit costs no usable resolution.

**What happens if you don't (set it to 0).** The disc carries a sub-pixel-phase-dependent
residual of roughly ``±0.03`` px on a single axis, rising to ``~0.1`` px at the worst
two-axis phase, *independent of SNR* (it is a deterministic correlation artifact, not noise).
Because the simulator's body and the navigator's template are both sharp, a round-number
planted offset (``0``, ``0.5``) lands on the bias null and hides it entirely -- which is why
the per-technique characterization plants an off-grid offset. With the default 1.0 px
low-pass the residual drops to ``~0.01`` px across every sub-pixel phase. The band-limit is
applied **only** to the final full-resolution refine; the coarse pyramid levels keep their
sharp surfaces so integer-peak selection is unaffected. It must low-pass the *mask-multiplied*
template, not the bare template -- low-passing before the mask multiply lets the hard mask
edge re-sharpen the model and makes the bias worse, not better.

**Alternative considered and rejected: a render-time PSF.** Since the bias comes from sharp
edges, an obvious idea is to convolve the simulated body (and, to match, the template) with
the instrument point-spread function so the edges are realistically soft. This does not work
as a fix. Blurring only the rendered image at the camera's own ~0.54 px sigma leaves it
mismatched against the still-sharp template -- a soft image against a sharp template is a
worse mismatch than two matched sharp surfaces -- and it destabilizes the integer-peak choice
at some phases; a larger blur is monotonically worse. It is also the wrong layer: the bias is
in the navigator's correlation, which applies to real PSF-blurred images too, so it must be
fixed in the correlator (the band-limit above) rather than in the simulator. The band-limit
removes the bias for both simulated and real images and changes neither the rendered image nor
the template.

High-pass refinement on the final pass
--------------------------------------

The final full-resolution pass runs
:func:`~spindoctor.support.correlate.navigate_with_pyramid_kpeaks` with
``final_refinement='highpass_cross_power'``. Two things differ from the coarser levels.

- **The surface.** After the low-pass above, each of the two surfaces has its own Gaussian
  blur subtracted, with a sigma of
  :data:`~spindoctor.support.correlate_subpixel.HIGHPASS_SIGMA_PX` (3 px). What remains is
  the limb, the terminator, and surface detail. Light that changes slowly across the body,
  such as stray light, a sloped background, or a broad photometric mismatch with the
  Lambert template, is weakened and pulls the maximum much less, though it can still
  move it.
- **The window.** The search covers half a pixel around the maximum of a quadratic fitted to
  the 3x3 block of NCC values at the integer peak, rounded to the refinement grid of
  ``1 / correlation_fft_upsample_factor`` px
  (:func:`~spindoctor.support.correlate_subpixel.ncc_vertex_window_steps`). When that fit
  has no maximum, the window stays on the integer peak. The fit moves at most one pixel
  along each axis, so the answer can lie up to 1.5 px from the integer peak.

**Why.** The integer peak comes from the NCC, which in gradient mode is computed on
gradient magnitudes. The cross-power maximum can then sit more than half a pixel from it,
and a window confined to half a pixel around the integer peak stops at its edge. With
such a window, 61% of the disc answers on 76 real frames with strong star solutions stop
there with the surface still rising past the edge. A typical case is a body whose true
offset is 1.43 px: the gradient NCC peaks at 2, the window spans 1.5 to 2.5, and the
answer is 1.5. Centering the window on the NCC's sub-pixel estimate usually puts the true
maximum inside it.

On those 76 frames, the high-pass refinement gives a median per-axis error of
0.24 / 0.24 px against the stars, where the half-pixel window around the integer peak gives
0.32 / 0.31 px. The median distance from the star solution hardly changes, from 0.507 to
0.509 px. The mean distance falls from 0.923 to 0.851 px, and 43 frames improve by more
than 0.05 px while 19 get worse by as much. 7% of the high-pass answers still stop at the
window edge with the surface still rising. The refinement records each axis on which it
stopped at its window's border, as
:attr:`~spindoctor.nav_technique.diagnostics.BodyDiscDiagnostics.window_stopped_v` and
:attr:`~spindoctor.nav_technique.diagnostics.BodyDiscDiagnostics.window_stopped_u`, and
the translation covariance on that axis gains the window's half-width squared (0.25 px²).
The stop does not flag the answer spurious and does not enter the confidence formula,
though the wider sigma can lower the confidence tier.

That half-pixel window is unrelated to the result's ``at_edge`` flag, which marks an
answer that may be only the best cell inside the whole translation search window. The
correlation surface is computed beyond that window, but peaks are drawn only from inside
it. Either of two conditions sets the flag: a cell next to the integer peak and beyond the
window holds a higher correlation, which happens when the surface's true maximum lies
beyond the window, or the refined answer reaches the window's bound on an axis. A higher
cell inside the window does not count, since it belongs to another candidate's peak. An
integer peak that is the local maximum of the surface is kept even one pixel inside the
window's edge.

**Known weakness.** Bright structure that the template leaves out, lying against a modeled
limb, pulls the high-pass maximum about 2.7 times further than the raw one. Examples are a
far body hidden behind a near one except for a crescent (a body below 40% visible lit
fraction emits no ``BODY_DISC`` template), rings or Saturn behind a moon, and saturation
spill around an overexposed body. On the 10 real frames with such structure, the
high-pass refinement is better on 5 and worse on 3, but the median distance from the star
solution rises from 1.64 to 2.03 px. The three that get worse are all saturated and more
than 1.7 px off with either refinement. On the other 66 frames the median distance moves
from 0.47 to 0.49 px.

**Outside-light probe.** The technique does not remove that pull from its answer. Masking
the light out of the refinement was tried three ways, and none brought the answers closer
to the truth overall. Replacing the image beyond 2 px of the template with the sky level
moved the mutual event N1487595731 from 0.50 to 0.81 px off and a simulated mutual event
from 0.51 to 0.74 px off. Windowing the filtered image around the template pulled answers
toward the whole-pixel peak, by up to 0.46 px on simulated frames with nothing beside the
limb. Leaving out only the bright pixels beside the limb helped some simulated frames and
hurt five of the real ones. The technique measures the pull instead and
widens its uncertainty by it. After the final pass picks its winner, it refines that
winner once more on a copy of the image in which every pixel farther than
``outside_light_margin_px`` (2 px) from the shifted template takes the sky level, the
median of the read pixels in the next ``outside_light_sky_band_px`` (5 px). The distance
the answer moves is recorded as ``outside_light_shift_px`` and added in quadrature to the
sigma on each axis (see "Sources of uncertainty"). A pixel that was not read is zero in the
copy, whatever its value. When no read pixel lies in the sky band, the sky level is 0.0. The light within
the margin stays in the copy, so the move is a sensitivity measurement: it shows how much
the answer depends on the light far from the template, and it is not a bound on the error.
On 43 real disc frames with star or operator
truth, it was 0.016 to 0.11 px on 33 and 0.20 to 1.41 px on the other 10. Those 10 hold
the mutual event N1487595731 (0.76 px), a distant Cassini view of Saturn and its rings
(0.39 px), two Voyager frames of Saturn in scattered light (0.20 px), and six answers the
technique already flags as spurious. On the simulated
scenes whose only light is the modeled bodies it was 0.000 to 0.035 px. The probe costs
one more high-pass spectrum per final pass.

**Cost.** The high-pass spectrum replaces the raw one on the final pass, so the added work
per correlation is two Gaussian filters of the padded surfaces and one 3x3 quadratic fit
per candidate peak: about 0.14 s per final pass on a 1100 px extended frame, where the
whole correlation takes about 8.5 s. In ``auto`` mode both the raw and the gradient
pyramids run a final pass, so the estimate is about 0.27 s per image.

Mode selection (auto / raw / gradient)
--------------------------------------

The shared NCC pyramid evaluates the correlation in two modes — raw image vs. raw template,
and gradient image vs. gradient template. In ``auto`` mode it runs both and keeps the
better result, deciding in this order:

1. A mode that found a peak beats a mode that found none. A mode with no peak reports a
   zero offset away from the window's edge, so without this rule its empty answer would
   beat a real peak at the edge.
2. A non-spurious result beats a spurious one.
3. A peak inside the search window beats a peak at its edge.
4. The higher quality wins. Raw mode wins a tie.

A quality that cannot be computed loses to any quality that can. If neither mode's quality
can be computed, gradient mode is kept.

The disc technique asks the pyramid to count a result whose prior was overruled as spurious
in step 1 (the ``prior_overruled_is_spurious`` option; see "Search strategy"). It discards
such a result, so a mode whose answer it would discard loses to a mode whose answer it keeps,
even when the discarded one has the higher quality. The result's own ``spurious`` value is
not changed, and a caller that does not ask, such as the ring annulus technique, ranks the
modes as before.

Raw mode wins on a smooth, Lambert-shaded disc that fills the FOV, because the brightness
of each pixel helps fix the alignment. Gradient mode wins when only the limb edge carries
useful signal: a bright disc on a bright background, or an overexposed or saturated body.

Search strategy
---------------

The technique runs the shared pyramid-NCC entry point
(:func:`~spindoctor.support.correlate.navigate_with_pyramid_kpeaks`). At each pyramid level the
NCC is evaluated coarse-to-fine, the top ``k`` peaks are kept, and consistency is measured
between levels — a peak that drifts more than a documented threshold across levels is
flagged spurious. The per-image quality metric is the peak-to-side-lobe ratio (PSR) at the
finest level; the per-image consistency metric is the maximum Euclidean drift of the
chosen peak across pyramid levels.

The PSR compares the peak with the correlation values farther than a guard radius from it.
On a very small body, every valid shift can lie inside that radius, and then the PSR
cannot be computed. Such a peak is flagged spurious. The technique compares peaks
and the raw and gradient results by quality. In each of these
comparisons, a peak whose PSR cannot be computed ranks below every peak whose PSR can.

Unread pixels, which are the missing pixels and everything off the sensor (the
extended-FOV padding, the outside of a commanded window, and unreliable edge columns), were not
measured, and no value of one reaches the result. The coarse levels blur the image as
a normalized convolution: a coarse pixel is the Gaussian-weighted mean of the read pixels
around it, and it is read where at least half of the Gaussian's weight fell on read pixels.
The sub-pixel refinement's low-pass and high-pass are normalized the same way, and a pixel
with less than a quarter of its Gaussian's weight on read pixels is dropped from the
cross-power. The residual that the covariance is measured from is normalized, and its
noise, correlation area, and template gradients are summed, over read pixels only. The
correlation area is the autocorrelation of the read pairs divided by their count, so a gap
in the image does not shorten it. The two weight fractions are module constants of the
correlation module, which has no configuration section of its own.

Each level after the coarsest takes the coarser level's answer as a prior and subtracts a
penalty from each candidate's quality in proportion to its distance from that answer. The
penalty keeps a stray full-resolution peak from taking over, but it can also hold the
final pass on a wrong coarse answer while the full-resolution surface peaks somewhere
else. So the final pass compares its candidates' qualities before the penalty as well.
When a candidate farther from the winner than the consistency tolerance has the higher
quality before the penalty, the full-resolution surface and the coarse levels prefer
different answers, and the disc technique flags its answer spurious. A long exposure of
Iapetus shows the case: the coarse levels laid the template's limb on the saturated
boundary between the moon's bright and dark terrain, 145 px from the body. The
full-resolution gradient surface peaked on the body, with a PSR of 12.2 against the
winner's 7.4, but the penalty for the 145 px distance kept the winner.

Gradient mode reads the image's Sobel gradient only where the 3x3 kernel lies wholly on the
sensor. At the sensor's boundary the kernel reads the zero-filled margin, so the gradient
there measures the step from the sensor's background down to zero, which is not an edge in the
scene. On a frame whose background sits above zero, that step draws a bright frame around
the sensor, and on a frame with almost no signal it is the strongest structure left, so a
template's limb locks onto it at the shift that lays the limb along the sensor's edge. The
gradient is set to zero wherever the kernel reaches past the sensor, and the correlation
leaves those pixels out.

Leaving out cosmic-ray hits
---------------------------

The correlation reads every sensor pixel, cosmic-ray hits included. On a dark frame a hit
is far brighter than the body, and its gradient is brighter than any limb, so a template
laid across one or two hits can make a peak that passes the quality test while the body's
light is somewhere else. After the pyramid, the technique measures the correlation at the
winning whole-pixel shift twice, in the mode that won: once over every sensor pixel, and
once with the pixels the navigator flags as cosmic-ray hits left out. A peak that keeps
less than ``min_peak_kept_without_hits`` of its correlation rests on the hits and is
flagged spurious.

The flags cover less of a track than the track occupies. The detector flags a pixel that
exceeds its 3x3 median, so on a track two or more pixels wide the median is as bright as
the track and only its ends are flagged: of a track three pixels and 30 long, four pixels.
So before the second measurement, the flagged pixels are grown along the track they belong
to (:func:`~spindoctor.support.image_quality.grow_cosmic_ray_hits`). A bright region is
the connected read pixels that exceed the background by ``hit_growth_floor_sigma`` noise
sigmas, with the background taken as the median of the read pixels. An unread pixel never
joins a region, so a region does not reach across a lost line. In a region that holds a flagged pixel, every connected pixel at least
``hit_growth_fraction`` as far above the background as the region's brightest flagged
pixel is added. This is the hysteresis growth that LACosmic uses for the same purpose. A
region larger than ``hit_growth_max_region_px`` pixels is a body and is not grown. The
growth follows a track, which is far brighter than its surroundings, and stops at body
pixels below the fraction of the track's peak. Body pixels that touch a track and reach
that fraction are grown with it, and only the region-size limit bounds that growth. The
simulator's tracks are mostly one pixel wide, and the detector flags nearly all of their
pixels, which is why the check already refused them before the growth existed.

The hits are not simply left out of the correlation itself, because the flags mark more
than hits. They mark any pixel that stands above the median of its 3x3 neighborhood by
five times the frame's noise, and the frame's noise is measured mostly on dark sky. On a
bright body that rule marks the body's own texture: on one Iapetus frame it marks about
7,900 of the body's 39,000 pixels. Leaving those out of the search would change answers on
bright frames for no gain. Measured at one shift, the flags are harmless there: on that
frame the correlation at the body rises from 0.45 to 0.58 without them. On simulated dark
frames, a peak on hits keeps 6% to 20% of its correlation.

Camera roll
-----------

The technique measures a shift and never an angle. When the per-instrument
camera-rotation flag is on, it runs the same correlation it runs with the flag off, and
its result carries an angle of 0 with the
:data:`~spindoctor.nav_technique.nav_technique.ROTATION_UNOBSERVABLE_VARIANCE` sentinel.
Under a roll, the correlation's shift is the motion of the template as a whole, which is
the motion of the mean of the bodies' predicted centers. A body takes part in the
correlation only where it shows in the composite template and the measured offset moves
it onto a read pixel. A body hidden whole behind nearer bodies, or moved wholly onto
unread pixels, is left out of the mean; a body that shows only in the partly covered
pixels at a nearer body's limb stays in. When no body shows on a read pixel, every center
is kept. The result records that point as
:attr:`~spindoctor.nav_technique.technique_result.NavTechniqueResult.abstained_pivot_vu`,
and the orchestrator turns the shift into an offset about the boresight with the angle the
other techniques agree on (see :doc:`dev_guide_rotation`).

A single disc carries almost no information about the roll. A round body looks nearly
the same at every angle, and what does change as it turns (the terminator and the
shading) is what the template predicts least well. When the angle was fitted to the
disc, it came within 0.1 degrees of the roll measured from stars on only 5 of 20 real
Cassini frames. Discs about half lit did better than full or gibbous ones, 4 of 8 against
1 of 12, and the angle's own uncertainty did not tell the good frames from the bad. Two or
more discs well apart do fix the roll: on the two frames with two discs, the fitted angle
was 0.017 and 0.040 degrees off. The technique leaves the angle out for them as well.

Restrictions and assumptions
----------------------------

- The orchestrator must populate
  :attr:`~spindoctor.nav_orchestrator.nav_context.NavContext.image_ext` and
  :attr:`~spindoctor.nav_orchestrator.nav_context.NavContext.unread_mask_ext` on the per-image
  context; in their absence the technique cannot evaluate the NCC.
- The composite template must have non-empty support inside the search window. An empty
  template (every body off-frame) collapses the NCC to a constant; the spurious gate flags
  the result.
- Multi-body composites assume the per-body templates are coherent — the per-body
  ``BODY_DISC`` emission gates upstream
  (:doc:`dev_guide_navigation_models_body`) ensure each contributing body has a sharp,
  high-contrast template.

Sources of uncertainty
----------------------

The reported covariance is a matched-filter (peak-curvature) statistical term plus five
model-error terms added in quadrature on the translation diagonal.

The statistical term is ``sigma_n**2 * inv(sum grad M grad M^T)``, evaluated on the aligned
template ``M``. Both the residual noise ``sigma_n`` and the template gradients are measured
on the **same** zero-mean, unit-std normalized surfaces, so the covariance is independent of
the (arbitrary) template amplitude -- measuring the noise on a normalized residual while
taking gradients on the raw template would shrink the covariance by the template variance and
under-report the sigma by one to two orders of magnitude. A residual-correlation-area factor
inflates this white-noise bound so spatially correlated residuals (camera PSF, anti-alias and
sub-pixel-refine low-pass, coherent model error) are not counted as thousands of independent
samples.

On a well-matched template that statistical term is far smaller than the true registration
error, which is dominated by silhouette / photometric model error rather than photon noise.
The model-error terms below restore calibration so the reported sigma **tracks** the error
across body size and resolution instead of pinning to a constant floor:

- a **localization-spread** term ``(localization_uncertainty_scale * consistency)**2``, where
  ``consistency`` is the inter-pyramid-level peak migration in pixels -- a peak that walks
  between levels is empirically the less well-localized one;
- a **silhouette** term ``(model_error_size_frac * body_diameter_px)**2`` -- a coherent shape
  mismatch displaces the peak by a roughly fixed fraction of the body's extent, so a large
  body's uncertainty is larger in absolute pixels than a small body's;
- a **body-shape** term, the position covariance attached to the disc feature by the body
  model: the square of the body's ellipsoid residual in pixels, scaled by the blob's phase
  factor (see :doc:`dev_guide_navigation_models_body`). A body that departs from its
  ellipsoid moves the correlation peak as it moves the centroid. The silhouette term is
  the same for a smooth body and a lumpy one, so it does not cover this. With several
  bodies in the template, the largest term among the discs read at the measured offset
  is added;
- an absolute ``model_error_floor_px`` floor for the size-independent residual (pointing,
  camera distortion, sub-pixel interpolation);
- a **window-stop** term, 0.25 px² (the half-width of the refinement's window squared) on
  each axis along which the refinement stopped at its window's border, since the sampled
  maximum sits on that border and the true one may lie beyond it;
- an **outside-light** term ``outside_light_shift_px**2``, the distance the answer moves
  when the light far from the template is replaced by the sky level (see "Outside-light
  probe" above). Light the template leaves out pulls the refinement, and this move is a
  sensitivity measurement of that pull, not a bound on it.

The covariance still does not model the compositing bias when bodies are
near-occluding. When the chosen peak is on the slope of a higher peak beyond the search
window, or the refined offset reaches an axis bound, the result is flagged
:attr:`~spindoctor.nav_technique.technique_result.NavTechniqueResult.at_edge` and the
hard-zero gate forces confidence to zero. The pyramid-consistency check flags peaks that
drift across levels as
:attr:`~spindoctor.nav_technique.technique_result.NavTechniqueResult.spurious`.

Configuration
=============

All tunables for this technique live in ``navigation.techniques.body_disc_correlate.tuning`` in
``src/spindoctor/config_files/config_300_navigation_techniques.yaml``. When the configuration loads,
the schema core parses them into
:class:`~spindoctor.nav_technique.technique_tuning.BodyDiscTuning`, which checks each
value's type and range. The technique reads them as ``self.tuning.<key>``. The last three
keys below are the covariance terms this technique shares with the ring-annulus technique
(:class:`~spindoctor.nav_technique.technique_tuning.NCCCovarianceTuning`). None of them
has a default in the code, so the values below are the ones in the packaged file.

- ``consistency_max_fraction_of_diameter`` / ``consistency_max_px`` — floats, packaged
  values ``0.025`` / ``4.0`` px. Diameter-scaled and absolute floors on the accepted
  pyramid-level peak migration; the applied spurious cap is the larger of the two.
- ``refine_lowpass_sigma_px`` — float, packaged value ``1.0`` px. Gaussian low-pass applied
  to both surfaces in the full-resolution sub-pixel refine (see "Sub-pixel refinement
  band-limit"). Removes the sharp-edge cross-power aliasing that otherwise leaves a
  ~0.03 px (up to ~0.1 px at the worst two-axis phase) sub-pixel-phase S-curve in the
  recovered offset; ``0.0`` disables it and restores that bias.
- ``outside_light_margin_px`` / ``outside_light_sky_band_px`` — floats, packaged values
  ``2.0`` / ``5.0`` px. The outside-light probe replaces every pixel farther than the
  margin from the shifted template with the median of the band beyond it (see
  "Outside-light probe").
- ``min_peak_kept_without_hits`` — float, packaged value ``0.5`` (dimensionless). The
  smallest fraction of the winning peak's correlation that must remain when the pixels
  flagged as cosmic-ray hits are left out (see "Leaving out cosmic-ray hits").
- ``hit_growth_floor_sigma`` — float, packaged value ``5.0`` (noise sigmas). The smallest
  excess over the background of a pixel that a flagged hit can be grown into.
- ``hit_growth_fraction`` — float, packaged value ``0.5`` (dimensionless). The fraction of the
  brightest flagged excess in a bright region that a pixel needs to be grown into.
- ``hit_growth_max_region_px`` — integer, packaged value ``400`` (pixels). The largest bright
  region whose flags are grown; a larger region is a body.
- ``localization_uncertainty_scale`` — float, packaged value ``1.0`` (dimensionless).
  Multiplies the inter-pyramid-level peak migration (``consistency``, px) into an added
  translation sigma (see "Sources of uncertainty"). ``0.0`` disables it.
- ``model_error_size_frac`` — float, packaged value ``0.005`` (fraction of the body
  diameter). The silhouette model error as a fraction of the body's ext-FOV extent.
  ``0.0`` disables it.
- ``model_error_floor_px`` — float, packaged value ``0.05`` px. Absolute size-independent
  floor added in quadrature. ``0.0`` disables it.

The remaining numeric thresholds (NCC peak quality, consistency tolerance, top-k count) are
shared across every pyramid-NCC technique and live as module-level constants in
:mod:`spindoctor.support.correlate`; consuming techniques pass overrides at call time when needed.

Per-instrument overrides
------------------------

The per-instrument YAML files in ``src/spindoctor/config_files/config_2NN_instruments_*.yaml`` do not
override this technique's tuning. The search-window margin used by the
at-edge test comes from the per-instrument
:class:`~spindoctor.nav_orchestrator.instrument_config.InstrumentSettings`.

Confidence formula
------------------

The technique reports a calibrated confidence in :math:`[0, 1]` produced by the shared
sigmoid combination; see :doc:`dev_guide_techniques_confidence`. The formula spec is
``navigation.techniques.body_disc_correlate`` and consumes attributes off
:class:`~spindoctor.nav_technique.diagnostics.BodyDiscDiagnostics` plus
:attr:`~spindoctor.nav_technique.technique_result.NavTechniqueResult.at_edge` and
:attr:`~spindoctor.nav_technique.technique_result.NavTechniqueResult.spurious`.

- :attr:`~spindoctor.nav_technique.diagnostics.BodyDiscDiagnostics.ncc_peak` — alpha = 0.051,
  offset = 6.0, divisor = 14.0, cap at 1.0. PSR-style quality measure of the chosen NCC
  peak. The calibration campaign's raw p5/p50/p95 is 6.2/9.9/20.5, so the offset-6
  divisor-14 transform spans that range in [0, 1]. The fitted weight is small: with
  textured and banded discs in the cohort a sharp peak no longer separates success from
  failure — the peak-to-runner-up ratio and consistency carry the discrimination.
- :attr:`~spindoctor.nav_technique.diagnostics.BodyDiscDiagnostics.consistency_ratio` —
  alpha = -1.365, offset = 0.0, divisor = 1.0, no cap. Pyramid-level consistency
  normalized by the per-image diameter-scaled spurious threshold: a ratio below 1.0 means
  the result is within budget, and a ratio of exactly 1.0 sits at the spurious edge, where
  the term contributes its full negative alpha to the sigmoid argument. Using the ratio
  rather than the raw pixel value lets the divisor stay at 1.0 while the underlying budget
  tracks body diameter.
- :attr:`~spindoctor.nav_technique.diagnostics.BodyDiscDiagnostics.body_count` — alpha = 0.4,
  offset = 0.0, divisor = 3.0, cap at 1.0. Number of ``BODY_DISC`` features fused into the
  composite. More bodies sharpen the joint geometric constraint up to a 3-body saturation.
  Not identifiable in the single-body sim campaign; retained at the design prior.
- :attr:`~spindoctor.nav_technique.diagnostics.BodyDiscDiagnostics.peak_to_runner_up_ratio` —
  alpha = 1.121, offset = 0.0, divisor = 2.0, cap at 1.0. Ratio of the winning peak's
  quality to the next-best peak outside the exclusion radius.

Hard-zero gate: :attr:`~spindoctor.nav_technique.technique_result.NavTechniqueResult.at_edge` and
:attr:`~spindoctor.nav_technique.technique_result.NavTechniqueResult.spurious` either firing forces
confidence to zero before the sigmoid evaluates. The constant baseline is
:math:`\alpha_{0} = 0.429`. No post-sigmoid ``hard_cap`` is applied.

Implementation
==============

Source files:

- ``src/spindoctor/nav_technique/nav_technique_body_disc.py`` —
  :class:`~spindoctor.nav_technique.nav_technique_body_disc.BodyDiscCorrelateNav` and the rotation
  / template-rotate / composite helpers.
- ``src/spindoctor/feature/composition.py`` —
  :func:`~spindoctor.feature.composition.compose_template_features`, the paint helper
  that fuses per-body templates into a single composite.
- ``src/spindoctor/support/correlate.py`` —
  :func:`~spindoctor.support.correlate.navigate_with_pyramid_kpeaks`, the shared pyramid-NCC entry
  point.
- ``src/spindoctor/nav_technique/confidence.py`` — shared sigmoid-combination evaluator;
  documented at :doc:`dev_guide_techniques_confidence`.
- ``src/spindoctor/nav_technique/diagnostics.py`` —
  :class:`~spindoctor.nav_technique.diagnostics.BodyDiscDiagnostics`; documented at
  :doc:`dev_guide_techniques_diagnostics`.

Public class :class:`~spindoctor.nav_technique.nav_technique_body_disc.BodyDiscCorrelateNav`, base
:class:`~spindoctor.nav_technique.nav_technique.NavTechnique`. Self-registers via
``__init_subclass__`` so ``NavTechnique._registry`` discovers it.

Class attributes:

- :attr:`~spindoctor.nav_technique.nav_technique_body_disc.BodyDiscCorrelateNav.name` —
  ``'BodyDiscCorrelateNav'``.
- :attr:`~spindoctor.nav_technique.nav_technique_body_disc.BodyDiscCorrelateNav.accepts_feature_types`
  — ``frozenset({BODY_DISC})``.
- :attr:`~spindoctor.nav_technique.nav_technique_body_disc.BodyDiscCorrelateNav.requires_prior` —
  ``False``. Runs in pass 1 of the orchestrator's two-pass pipeline.
- :attr:`~spindoctor.nav_technique.nav_technique_body_disc.BodyDiscCorrelateNav.confidence_attributes`
  — ``{'at_edge', 'spurious', 'ncc_peak', 'peak_to_runner_up_ratio', 'consistency_px',
  'consistency_ratio', 'used_gradient', 'body_count'}``.

Public methods (autodocumented at :doc:`/api_reference/api_nav_technique`):
:meth:`~spindoctor.nav_technique.nav_technique_body_disc.BodyDiscCorrelateNav.is_feasible` and
:meth:`~spindoctor.nav_technique.nav_technique_body_disc.BodyDiscCorrelateNav.navigate`.

Diagnostics
-----------

:class:`~spindoctor.nav_technique.diagnostics.BodyDiscDiagnostics`:

- :attr:`~spindoctor.nav_technique.diagnostics.BodyDiscDiagnostics.ncc_peak` — peak NCC quality at
  the finest pyramid level. Consumed by the confidence formula.
- :attr:`~spindoctor.nav_technique.diagnostics.BodyDiscDiagnostics.peak_to_runner_up_ratio` —
  ratio of the winning peak's quality to the next-best peak's outside the exclusion radius.
- :attr:`~spindoctor.nav_technique.diagnostics.BodyDiscDiagnostics.consistency_px` — maximum
  Euclidean drift across pyramid levels. Consumed by the spurious-detection gate.
- :attr:`~spindoctor.nav_technique.diagnostics.BodyDiscDiagnostics.consistency_ratio` —
  ``consistency_px`` normalized by the per-image diameter-scaled spurious threshold, so a
  healthy fit on a large body is not penalized by the same divisor that suits a small
  body. Consumed by the confidence formula.
- :attr:`~spindoctor.nav_technique.diagnostics.BodyDiscDiagnostics.used_gradient` — True when
  ``auto`` mode picked the gradient pass. Diagnostic only; not in the confidence formula.
- :attr:`~spindoctor.nav_technique.diagnostics.BodyDiscDiagnostics.body_count` — number of
  ``BODY_DISC`` features fused.
- :attr:`~spindoctor.nav_technique.diagnostics.BodyDiscDiagnostics.outside_light_shift_px` —
  how far the answer moved when the light far from the template was replaced by the sky
  level. Added in quadrature to the translation sigma; not in the confidence formula.
  When the final pass finds a peak, this is the measured move. When it finds none, the
  technique records 0.0, so a recorded 0.0 does not tell a measured zero from a missing
  measurement.
- :attr:`~spindoctor.nav_technique.diagnostics.BodyDiscDiagnostics.window_stopped_v` and
  :attr:`~spindoctor.nav_technique.diagnostics.BodyDiscDiagnostics.window_stopped_u` — True
  when the sub-pixel refinement stopped at the border of its window along that axis. The
  window's half-width squared is added to that axis's variance; not in the confidence
  formula.

Call path
---------

Call path traced through
:meth:`~spindoctor.nav_technique.nav_technique_body_disc.BodyDiscCorrelateNav.navigate`:

1. Open a logged section. Filter the offered features down to ``BODY_DISC`` entries that carry
   a template payload via the private filter helper.
2. Fuse the per-body templates into a single composite via
   :func:`~spindoctor.feature.composition.compose_template_features`. The composite carries a
   single bounding box, brightness image, and mask.
3. Read the search-window margin off the observation via
   :func:`~spindoctor.nav_technique.nav_technique.search_window_for_obs`.
4. Run :func:`~spindoctor.support.correlate.navigate_with_pyramid_kpeaks` once on the
   composite. The pyramid returns the chosen peak's ``(dv, du)``, the 2x2 CRLB covariance,
   ``quality``, ``consistency``, ``spurious``, ``at_edge``, ``used_gradient``, and the
   top-``k`` peak telemetry. The technique adds the model-error terms to that covariance.
   The result's shape depends on
   :attr:`~spindoctor.nav_orchestrator.nav_context.NavContext.fit_camera_rotation`:

   - **No rotation fit.**
     :attr:`~spindoctor.nav_technique.technique_result.NavTechniqueResult.rotation_rad` and
     :attr:`~spindoctor.nav_technique.technique_result.NavTechniqueResult.sigma_rotation_rad` are
     ``None``; the (2, 2) covariance is reported.
   - **Rotation fit.** The angle is left out (see "Camera roll"):
     :attr:`~spindoctor.nav_technique.technique_result.NavTechniqueResult.rotation_rad` is
     ``0.0``, the (3, 3) covariance carries the rotation-unobservable sentinel, and
     :attr:`~spindoctor.nav_technique.technique_result.NavTechniqueResult.abstained_pivot_vu`
     is the mean of the predicted centers of the bodies that show in the composite on read
     pixels.

5. Apply the at-edge tests against the search-window axis bounds, and
   the spurious tests using the pyramid wrapper's ``spurious`` and ``consistency``
   readouts, and the cosmic-ray test at the pyramid's winning whole-pixel peak
   (``peak_vu``).
6. Build a :class:`~spindoctor.nav_technique.diagnostics.BodyDiscDiagnostics` from the pyramid
   wrapper's quality / consistency / used-gradient / runner-up-ratio readouts plus the
   composite body count, evaluate the confidence spec via
   :func:`~spindoctor.nav_technique.confidence.evaluate_sigmoid_combination`, log the per-term
   breakdown via :func:`~spindoctor.nav_technique.nav_technique.log_confidence_breakdown`, and
   assemble the :class:`~spindoctor.nav_technique.technique_result.NavTechniqueResult`.

The :attr:`~spindoctor.nav_technique.technique_result.NavTechniqueResult.feature_ids` field
preserves every consumed
:attr:`~spindoctor.feature.feature.NavFeature.feature_id` so the orchestrator's curator can
attribute each contribution at audit time.

Examples
========

``stars_plus_body`` (Cassini ISS NAC, image ``N1572105349_1``)
    Dione, at predicted disc diameter approximately 155 px, among field stars. The body model
    emits a ``BODY_DISC`` feature; the technique converges to (9.17, -17.01) px against the
    operator-verified ground truth :math:`(\Delta v, \Delta u) = (8.68, -17.37)` px (within
    0.5 px of true). The pyramid wrapper's ``consistency`` reports 2.78 px disagreement
    between coarse and fine pyramid levels in the auto-gradient pass, exceeding the
    consistency tolerance and tripping the spurious gate; the result is therefore reported
    with confidence zero even though the offset is geometrically correct.

``body_partial_overflow`` (Cassini ISS NAC, image ``N1484593951_2``)
    Rhea visible in the upper right with about 22 % of the disc off-frame. The body model
    emits a ``BODY_DISC`` feature; the disc-template NCC peak collapses against the
    heavily-cropped silhouette and the technique correctly flags itself spurious.
    :class:`~spindoctor.nav_technique.nav_technique_body_limb.BodyLimbNav` carries the navigation
    on this image; the operator-verified offset is
    :math:`(\Delta v, \Delta u) = (11.0, 29.5)` px.

``multi_body`` (Cassini ISS NAC, image ``N1487595731_1``)
    Dione and Rhea both visible and overlapping at phase angle approximately 90 degrees.
    The body model emits two ``BODY_DISC`` features;
    :class:`~spindoctor.nav_technique.nav_technique_body_disc.BodyDiscCorrelateNav` paints
    them into a composite (the closer body covering the farther one) and the
    pyramid NCC converges to (6.76, -17.71) px against the operator-verified ground truth
    :math:`(\Delta v, \Delta u) = (7.03, -18.42)` px. The composite's joint geometric
    constraint sharpens the peak relative to a per-body solo correlation; the multi-body
    body_count term contributes a positive offset to the confidence sum.
