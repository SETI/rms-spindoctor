==========================
Camera-rotation correction
==========================

This page documents how the autonomous-navigation pipeline fits an
in-plane camera rotation alongside the per-image translation when the
mission's reconstructed attitude carries a rotation residual large
enough to be observable per-image.

Why per-instrument
==================

An instrument whose reconstructed attitude is essentially free of
rotation residual is navigated in 2 degrees of freedom (``dv``, ``du``),
and one whose attitude carries an image-to-image residual too
inconsistent to be calibrated out mission-wide needs a small rotation
fitted as part of each image's solution, which is what
``fit_camera_rotation`` enables.

Three things decide the setting for a given instrument, and only the
first is about the measurement: whether the residual is frame-varying
rather than one common value a fixed frame-kernel correction would
remove; what the per-frame fit costs, since it turns every technique's
2x2 covariance into a 3x3 one; and whether the instrument's corrected
pointing is wanted as a C-kernel. The corrected C-matrix does not yet
compose a shift with a twist, so an instrument with the flag on writes
no corrected C-kernels.

The boresight convention
------------------------

Rotation is fitted per technique, and each fit turns about whatever center
suits it. A rigid rotation by theta about pivot P and the same rotation
about pivot Q differ by the pure translation ``(I - R(theta))(P - Q)``, so
two techniques describing one physical twist find *different translations*.
For a fraction of a degree across a couple of hundred pixels of pivot
separation the difference is of order a pixel, the size of the offsets
being measured.

Every technique therefore reports its offset about one point, the
**boresight**: the image position of the camera's optical axis.
:attr:`~spindoctor.obs.obs_snapshot.ObsSnapshot.boresight_vu` defines it as
``fov.uv_from_los(+Z)``, the position the field of view maps camera +Z to,
so a field of view that models distortion places it with the distortion
included. The offset comes first and the turn after it: a feature predicted
at ``x`` is found at ``B + R (x - B + d)``. That is how the simulator plants
a roll, so a simulated frame's planted offset is the offset a technique
should report.

Each technique keeps fitting about its own pivot and converts on the way
out. A fit that turns about ``P`` and then shifts by ``s`` places ``x`` at
``R (x - P) + P + s``. Equating that with the convention gives
``d = R^T (s - (R - I)(P - B))``, which
:func:`~spindoctor.nav_technique.nav_technique.offset_about_boresight`
computes, carrying the covariance of ``(s, theta)`` through the same
relation. An angle whose variance is the unobservable sentinel has no
measured uncertainty to carry, so then only the shift block is turned by
``R^T``. Because the convention is fixed, no result needs a pivot field, and
the ensemble fuses offsets that mean the same thing.

The search-window test that sets ``at_edge`` reads the shift about the fit's
own pivot, which is how far the matched features moved, and the conversion
comes after it. Under a large roll, an offset about a distant boresight can
exceed the search margin while the features themselves moved only a little.

The measured per-instrument twist and its frame-to-frame scatter are in
:doc:`/fov_distortion_report/fov_distortion_report`. What each
instrument's flag is actually set to, and why, is stated in its chapter
under :doc:`instruments/instruments` -- one chapter, one setting, one
reason -- rather than enumerated here, where it would drift out of step
with the configuration files.

The flag
========

Each per-camera config block under ``config_2NN_instruments_*.yaml`` carries:

.. code-block:: yaml

    fit_camera_rotation: false       # on for exactly one instrument
    max_rotation_deg: 5.0            # bound on the rotation magnitude

The orchestrator reads both fields from
:class:`~spindoctor.nav_orchestrator.instrument_config.InstrumentSettings` and
plumbs them onto :class:`~spindoctor.nav_orchestrator.nav_context.NavContext`
as ``fit_camera_rotation`` and ``max_rotation_deg``. Every technique
reads from the context — never from the obs directly — so the flag is
an image-side property that travels with the navigation, not a
technique-side opt-in.

Parameter vector
================

When ``fit_camera_rotation`` is True, every technique works in a 3-DoF
parameter space. The parameter vector is ``(dv, du, theta)`` with
``theta`` in radians, bounded by ``±deg_to_rad(max_rotation_deg)``.
Each technique's covariance grows from 2x2 to 3x3; the
:class:`~spindoctor.nav_orchestrator.ensemble._CombinedEstimate` wrapping the
ensemble's combined output carries an optional ``rotation_rad`` field
that is populated only on 3-DoF runs.

Each technique that fits a rotation turns about its own pivot and converts its offset
to the boresight (see `The boresight convention`_) before it reports:

* :class:`~spindoctor.nav_technique.nav_technique_body_limb.BodyLimbNav`,
  :class:`~spindoctor.nav_technique.nav_technique_body_terminator.BodyTerminatorNav`,
  :class:`~spindoctor.nav_technique.nav_technique_ring_edge.RingEdgeNav`: the
  centroid of the polyline vertices, the pivot handed to the Levenberg-Marquardt fit.
  ``RingEdgeNav`` converts before it projects a rank-deficient covariance, and judges
  rank deficiency on the fit's own covariance.
* :class:`~spindoctor.nav_technique.nav_technique_star_field.StarFieldFromCatalogNav`,
  :class:`~spindoctor.nav_technique.nav_technique_star_refine.StarRefineNav`, and
  :class:`~spindoctor.nav_technique.nav_technique_star_unique_match.StarUniqueMatchNav`
  in 2-star mode: the Procrustes translation ``det_centroid - R @ cat_centroid``
  turns about pixel ``(0, 0)`` of the extended frame. Its covariance is stated about
  the weighted catalog centroid, where the shift and the angle are uncorrelated, so
  the translation is first restated about that centroid with
  :func:`~spindoctor.nav_technique.nav_technique.shift_about_pivot` and converted
  from there.

A technique that cannot measure a roll (``BodyDiscCorrelateNav``, ``BodyBlobNav``,
``RingAnnulusNav``, ``TitanHazeNav``, the one-star paths of ``StarFieldFromCatalogNav``,
``StarUniqueMatchNav``, and ``StarRefineNav``, and ``BodyLimbNav`` and
``BodyTerminatorNav`` when the angle's sigma reaches ``max_rotation_deg``)
reports ``rotation_rad = 0.0`` with the unobservable sentinel. Its shift is how far its
own feature moved, which under a roll is the offset about the boresight only when the
feature is at the boresight. Each such result therefore records the point it measured
its shift at,
:attr:`~spindoctor.nav_technique.technique_result.NavTechniqueResult.abstained_pivot_vu`:
the mean of the predicted centers of the discs that show on read pixels, the weighted
mean of the blobs' predicted centers, the centroid of the annulus template's pixels that
land on read pixels, Titan's predicted center, the star's predicted position, the fitted
center of the limb's outline, or the centroid of the terminator's vertices.
As soon as pass 1 has run, the orchestrator combines the angles of the techniques that
fitted one, the solvers, each weighted by the inverse of its angle variance. Like the
ensemble, it sets an at-edge result aside while any result is inside the search window,
so the angle comes from the evidence the ensemble keeps. When the combined angle's 1-sigma uncertainty is smaller than the camera's ``max_rotation_deg``,
that angle is the agreed one, and the orchestrator converts every pass-1 result that
could not measure a roll with it
(:func:`~spindoctor.nav_technique.nav_technique.convert_abstained_shift`). This happens
before the pass-1 ensemble checks which results agree. Unconverted, a shift measured
500 px from the boresight differs from the offset by about 9 px under a 1 degree roll,
and the ensemble would report a conflict that is not there. The agreed angle's
uncertainty moves the converted offset by the measured point's distance from the
boresight times the angle, so the conversion carries the angle's variance into the
shift's covariance. The variance used is the weighted mean of the solvers' sigmas,
squared, with the weights used for the combined angle. This bounds the combined angle's
variance however the solvers' errors are correlated. Solvers often read the same
features, as the star techniques read the same stars, and combining their variances as
independent would count one measurement as several. A converted result keeps its own
angle, ``0.0``, and its unobservable angle variance; only its shift and the shift's
covariance change. A pass-2 result that could
not measure a roll is converted with the same angle before the final ensemble.

When rotation fitting is on and no solver measured an angle, the roll is unknown, and a
shift measured away from the boresight is not the offset. The orchestrator
then converts each such result with an angle of 0 and the camera's ``max_rotation_deg``
as its 1-sigma uncertainty, the same bound under which a combined angle counts as
measured. A shift measured 500 px from the boresight then carries about 44 px of
uncertainty along its arc under a 5 degree limit, which is what the frame can say
about the offset there.

The agreed angle also goes to pass 2, on the pass-2 context
(:attr:`~spindoctor.nav_orchestrator.nav_context.NavContext.prior_rotation_rad`).
``StarRefineNav`` looks for each star where pass 1 places it, at
:math:`B + R (x - B + d)` with :math:`d` the prior offset, rather than at
:math:`x + d`. Its refinement window is a few pixels across, and away from the boresight
even a small roll moves a star out of it. With two or more stars it fits the angle
again and reports the total angle.

A fitted angle at or past the camera's ``max_rotation_deg`` is a failed fit. The
orchestrator reports such a result as spurious, with zero confidence
(:func:`~spindoctor.nav_technique.nav_technique.refuse_rotation_at_limit`), so it never
reaches the ensemble, whose small-angle check then guards only against a defect in the
code.

Per-technique strategy
======================

DT-based techniques (limb, terminator, ring edge) fit rotation as the
third Levenberg-Marquardt parameter. The shared
:func:`~spindoctor.nav_technique.dt_fitting.lm_subpixel_refine` helper accepts
``fit_rotation=True`` plus a ``pivot_vu`` and ``pivot_distance_px``
(used to convert rotation steps into pixel-equivalent magnitudes for
the convergence test). The Jacobian against ``theta`` is computed by
central differences on the rotated-vertex DT samples; the M-estimator
information matrix at convergence is inverted via ``pinvh`` to produce
the 3x3 covariance. The fit starts from a seed that carries an angle: each
technique runs its integer search on the model turned to each angle of a grid
within ``±max_rotation_deg``, one pixel of turn at the farthest vertex per
step, and seeds the fit with the best angle and its shift (see the rotation
seed in :doc:`dev_guide_techniques_dt_fitting`).
``BodyLimbNav`` and ``BodyTerminatorNav`` also measure the coherent
offset between the predicted outline and the image edge, as the fit's unweighted RMS edge
residual. That residual squared, times the outline's angle-to-shift variance ratio, is the
variance of the turn that moves the outline as far as the offset does, and it is added to
the angle's variance
(:func:`~spindoctor.nav_technique.nav_technique.edge_offset_angle_variance`). They leave
the angle out when the angle's sigma reaches ``max_rotation_deg`` (see
:doc:`dev_guide_techniques_body_limb`).

The disc correlation
(:class:`~spindoctor.nav_technique.nav_technique_body_disc.BodyDiscCorrelateNav`) does
not fit an angle. A single disc looks nearly the same at every angle, and what does
change as it turns (the terminator and the shading) is what its template predicts least
well. On real frames, an angle fitted to one disc was rarely within 0.1 degrees of the
roll the stars measured, and its uncertainty did not tell the good frames from the bad.
The disc correlation therefore measures a shift only and leaves the angle to the other
techniques (see :doc:`dev_guide_techniques_body_disc`).

Star techniques fit a 2-D similarity transform (rotation + translation,
no scale).
:class:`~spindoctor.nav_technique.nav_technique_star_unique_match.StarUniqueMatchNav`
in 2-star mode rotates the catalog pair onto the detected pair via
``atan2(cross, dot)`` of the centroid-relative vectors. It refuses a pair
whose rotation reaches ``max_rotation_deg``, and it compares two pairs by
where they put the searched stars, since two solutions can share a
translation and still turn the field apart.
:class:`~spindoctor.nav_technique.nav_technique_star_field.StarFieldFromCatalogNav`
runs the orthogonal-Procrustes (Kabsch) SVD on the inlier set; the
``det(U @ Vt)`` correction column keeps the result a proper rotation
(no reflection). Its search for the inliers allows the same rotation: a
turn of 1.5° moves a star 300 px from the boresight by about 8 px, four
times its inlier tolerance, so a search by translation alone would miss
it (:doc:`dev_guide_techniques_star_field`).
:class:`~spindoctor.nav_technique.nav_technique_star_refine.StarRefineNav`
runs the same Procrustes on the per-star residuals when at least two
inliers survive. The 1-star path always reports rotation as
unobservable.

Rank-deficient rotation
=======================

A few technique / scene combinations carry no rotation evidence. The
canonical example is
:class:`~spindoctor.nav_technique.nav_technique_body_blob.BodyBlobNav`: the
brightness-weighted centroid is rotation-invariant about itself, so a
rotation parameter is unobservable from a blob alone. The same
applies to :class:`~spindoctor.nav_technique.nav_technique_star_unique_match.StarUniqueMatchNav`
in 1-star mode, to flat-ring-only scenes from
:class:`~spindoctor.nav_technique.nav_technique_ring_edge.RingEdgeNav`, and to
:class:`~spindoctor.nav_technique.nav_technique_titan_haze.TitanHazeNav`, whose
single quasi-circular haze envelope is rotation-invariant about its own center.

To honor the parameter-vector contract (every technique on the same
image emits the same DoF) without inventing rotation evidence, those
techniques call
:func:`~spindoctor.nav_technique.nav_technique.embed_rotation_unobservable`
to promote the 2x2 translation covariance to a 3x3 with the rotation
diagonal carrying
:data:`~spindoctor.nav_technique.nav_technique.ROTATION_UNOBSERVABLE_VARIANCE`
(``1.0e15`` px², the finite-sentinel substitute for ``+inf`` that
``np.linalg.eigvalsh`` cannot represent). The ensemble's
``pinvh``-based combine sees the rotation eigenvalue as null and
gracefully drops the technique's rotation contribution while still
fusing its translation constraint.

Ensemble combine in 3-D
=======================

:func:`~spindoctor.nav_orchestrator.ensemble.ensemble` operates uniformly on
2-DoF and 3-DoF inputs; it just picks the parameter-vector dimension
that matches the inputs' covariance shape. Mixed-DoF inputs (one 2x2
covariance and one 3x3 covariance in the same image) raise
``ValueError`` — the orchestrator pins the DoF per image via
``context.fit_camera_rotation`` so this assertion should never fire in
production but catches programmer errors in technique implementations.

Single-link clustering by Mahalanobis distance, the precision-weighted
information-form merge, and the rank-deficiency check all extend
naturally to 3-D — see
:doc:`dev_guide_orchestrator` for the underlying math.

The fused angle is a circular mean of the members' angles, each weighted by the
inverse of the angle variance its technique reports. Once a result is stated about
the boresight, its shift and its angle are correlated through the lever arm from the
technique's own pivot to the boresight, so the angle's information conditional on the
shift grows with that lever arm. Weighting by it would favor a feature far from the
boresight over one near it that measured the angle just as well. The fused covariance
still comes from the full information-form merge, cross terms included (see
:doc:`dev_guide_uncertainty`).

JSON output
===========

The metadata curator converts ``rotation_rad`` to ``rotation_deg`` and
``sigma_rotation_rad`` to ``sigma_rotation_deg`` for JSON output
(:func:`~spindoctor.nav_orchestrator.curator.build_metadata_dict`); both
fields are omitted entirely when ``fit_camera_rotation`` is False, so
2-DoF runs do not litter the JSON with null fields. The ``rank``
derivation only consults the translation sigma — ``max_sigma_px``
compares the major semi-axis of the translation error ellipse — so a
low rotation sigma can never inflate a tier above what the translation
accuracy supports.

at_edge for rotation
====================

The ``at_edge`` flag fires when the converged rotation magnitude
crosses ``rotation_at_edge_fraction * max_rotation_deg``, where
``rotation_at_edge_fraction`` is read from each technique's tuning
block in ``config_300_navigation_techniques.yaml`` (``0.95`` for every technique in the
packaged file). This is a separate
condition from translation ``at_edge`` (which checks proximity to
the search-window margin); both are OR-ed together onto the
:class:`~spindoctor.nav_technique.technique_result.NavTechniqueResult.at_edge`
field. A separate INFO log line surfaces the rotation magnitude and
its sigma whenever ``fit_camera_rotation`` is on, with an explicit
``AT_EDGE`` annotation when the rotation cap is the trigger.
