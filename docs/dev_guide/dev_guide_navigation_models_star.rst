==========================================================
Star Navigation Model
==========================================================

Overview
========

:class:`~spindoctor.nav_model.stars.nav_model_stars.NavModelStars` is the catalog-driven star
navigation model. For each observation the model reduces the configured catalog set into a
deduplicated star list, screens each star by its camera magnitude against the per-observation
limiting magnitude :meth:`obs.star_max_usable_vmag() <spindoctor.obs.obs_inst.ObsInst.star_max_usable_vmag>`,
flags stars whose predicted positions overlap a body silhouette or
ring annulus, and emits one
:data:`~spindoctor.feature.feature_type.NavFeatureType.STAR` :class:`~spindoctor.feature.feature.NavFeature`
per star that is at least as bright as the limiting magnitude and whose conflict flags
allow it.

The orchestrator builds one instance of this model for each observation that names at
least one star catalog, which is every real frame and every simulated frame whose scene
holds navigator-visible stars; star navigation is the universal fallback when other
navigation paths fail.

Theory
======

The star model orchestrates four cooperating steps: catalog reduction, conflict marking,
the magnitude detectability gate, and per-star feature emission.

Catalog reduction
-----------------

Multiple catalogs are merged into a single deduplicated star list, processed in priority
order (most-precise first). When two stars from different catalogs match within a
configurable angular tolerance (the shortest right-ascension difference, which crosses RA
zero, scaled by the cosine of the declination) and visual-magnitude tolerance, the higher-priority catalog's
entry survives. Each catalog is read in magnitude bins whose edges a catalog reader may
include from both sides, so a star on an edge is kept once, by its catalog identifier.
Pairs of stars whose magnitudes are too close together to disambiguate
visually are dropped from both catalogs (the autonomous match would be unable to attribute a
detection to one or the other).

Coordinates a star record carries
---------------------------------

Both coordinate systems a frame can be written in, and the half pixel between
them, are described once in :ref:`coordinate-systems`. Two things are specific
to stars.

A star record stores the catalog projection as the geometry layer returns it,
in pixel-corner coordinates, and the record then travels to the techniques. It
outlives the model that produced it, so it keeps those coordinates and each
point of use converts: ``NavModelStars._extfov_position_vu`` before a predicted
position reaches a feature and before the rectangle drawer marks a star, and
the Titan contaminant mask before a star disc is painted. Three consumers take
the record unconverted because they want pixel-corner coordinates: the
conflict-check meshgrid, which is laid out in them; the smeared-PSF stamp,
whose ``eval_rect`` offset is measured from a pixel's lower edge; and the log
line and metadata entry, which state the nominal-frame position the record
already holds.

The extended-FOV edge cull works from the pixel that contains each position. It drops a
star whose PSF window would spill off the padded array, and tests six freshly projected
pixel-corner positions: the middle, start, and end of the exposure on each axis. The
smeared-PSF drawing centers a star's window on ``floor`` of its pixel-corner coordinate,
and ``obs.extfov_u_min`` / ``_max`` and ``extfov_v_min`` / ``_max`` are whole numbers that
give the first and last pixel of the padded frame -- ``-margin`` and
``shape + margin - 1`` -- so the window fits when ``floor(position) - half`` is at least the
first pixel and ``floor(position) + half`` is at most the last. A star in the outer half
pixel of the allowed range is kept, because its window still fits.

A YBSC or Tycho-2 star outside the camera's magnitude range is exempt from the edge cull.
Such a star is never drawn and serves only as a reference, so a window that spills off the
padded array does not remove it before the correction reads it.

Johnson V for UCAC4 stars
-------------------------

Every catalog magnitude the star model reads is Johnson V or starts from it. The
magnitude tolerances of the catalog merge read V. The faint limit, the margin that sets a
star's effective signal-to-noise ratio, and the predicted DN read the star's camera
magnitude, its V corrected for the camera's band (see `Camera magnitudes`_ below). YBSC
lists Johnson V, and Tycho-2's magnitudes agree with it. UCAC4
does not. The magnitude it lists for a star (starcat's ``vmag``) is UCAC's own aperture
magnitude, measured in a single wide band from 579 to 642 nm, and it differs from Johnson
V by an amount that depends on the star's color. In the fields of the 439 star-field
frames the star-limit measurement accepted, it reads 0.16 mag brighter than APASS V on
average, 0.04 mag fainter for a star bluer than :math:`B-V` 0.3, and 0.43 mag brighter for
one of :math:`B-V` 1.6 to 2.0.

So :func:`~spindoctor.nav_model.stars.catalog.catalog_helpers.ucac4_johnson_photometry` gives each UCAC4
star a Johnson V and a :math:`B-V` from the first of these sources that its record
carries:

1. APASS V, where APASS measured it. UCAC4 also carries a Tycho-2 magnitude in the APASS
   column for some bright stars; it marks those with an error of zero, and they are not
   used. Neither is a magnitude whose error lies outside the documented :math:`\pm 0.90`
   mag (:data:`~spindoctor.nav_model.stars.catalog.catalog_helpers.UCAC4_APASS_MAX_SIGMA`).
2. The aperture magnitude converted with the 2MASS :math:`J-K` color, where 2MASS J and K
   are both of photometric grade A to D:
   :math:`V = m_\mathrm{aper} - 0.0707 + 0.4893\,(J-K)`, which matches APASS V with a
   scatter of 0.083 mag.
3. The aperture magnitude plus 0.161 mag, the median offset. This is the uncorrected
   fallback: it removes the mean offset but not the part that depends on color, and leaves
   a scatter of 0.156 mag.

The color is APASS :math:`B-V` where APASS measured both V and B, else
:math:`B-V = 0.0980 + 1.5294\,(J-K)` where the 2MASS color is usable (scatter 0.084 mag),
else unknown, in which case the star takes the default star class's color and
``johnson_mag_faked`` is set.
The spectral class and temperature come from the same color. The coefficients were fitted
on 4,404 of the 47,087 UCAC4 stars in the same fields: those that have APASS V between 10
and 14, both APASS magnitudes measured, and 2MASS J and K of grade A to D.

How far APASS reaches depends on the part of the sky. In some of those fields it supplies
95% or more of the stars down to aperture magnitude 15; in others its share falls from 81%
at 10 to 11 to 21% at 15 to 16. The 2MASS color covers most of the rest, and up to 10% of
the stars fainter than 14 take the uncorrected fallback.

The record keeps its aperture magnitude as ``catalog_vmag``, which the bright-end
correction below reads. UCAC4 cuts a query on the aperture magnitude, and a star's Johnson
V can fall in a different magnitude bin from its aperture magnitude. So the reduction walks
UCAC4 in bins of aperture magnitude, keeps each star it reads whose camera magnitude lies
in the observation's usable range, and lets the first and last bins reach past that range
by :data:`~spindoctor.nav_model.stars.catalog.catalog_helpers.UCAC4_QUERY_MARGIN_MAG` (0.2 mag) plus the
camera's color-term margin (see `Camera magnitudes`_). A single query for a range of
camera magnitudes, as other callers make, reaches the same margin past both ends.

A star whose aperture magnitude lies beyond that reach is not read, even when its camera
magnitude is in range. The 2MASS conversion brightens 99.9% of the stars by less than
0.06 mag, and the fallback makes every star fainter, so the stars left out are ones whose
APASS V is brighter than their aperture magnitude. Of the APASS stars fainter than
aperture magnitude 10 in the measurement's fields, 5% read brighter in V by more than
0.2 mag, 0.7% by more than 1 mag, and 0.06% by more than 2 mag. With no color term, the
reach is 0.2 mag, and for limits from 11 to 14.5 the stars left out are 0.08% to 1% of
the stars in range. The measured color terms widen the reach to 1.6 to 2.3 mag, and at each
frame's own limit the measurement's frames leave out under 0.05% of their stars in range.
Most of the large offsets are APASS errors rather than real colors: for the stars whose
APASS V reads more than 0.5 mag brighter than their aperture magnitude, the 2MASS color
puts V a median 0.28 mag fainter than the aperture magnitude, and two thirds of their
APASS magnitudes come from a single observation.

A UCAC4 star brighter than the bright-end correction's limit (below) is kept whatever its
camera magnitude, because both its aperture magnitude and its APASS V may read too faint.
Once the correction has run, such a star is judged like every other star: it is kept only
if its corrected camera magnitude lies in the usable range, whether or not the correction
flagged it saturated.

Camera magnitudes
-----------------

No camera sees exactly the V band, so two stars of the same V but different color put
different amounts of light on its detector. A camera whose star photometry gives a color
term :math:`c` (:meth:`~spindoctor.obs.obs_inst.ObsInst.star_color_term`) sees a star of
Johnson V and color :math:`B-V` at the camera magnitude

.. math::

    m = V + c\,(B-V),

computed by :func:`~spindoctor.nav_model.stars.predicted_snr.star_camera_mag`. The star's
:math:`B-V` is ``johnson_mag_b - johnson_mag_v``, measured or faked from its star class
(see above). A negative :math:`c` makes a red star brighter in the camera than its V says.

The star limits, :meth:`~spindoctor.obs.obs_inst.ObsInst.star_max_usable_vmag` and
:meth:`~spindoctor.obs.obs_inst.ObsInst.star_min_usable_vmag`, are camera magnitudes. The
catalog reduction keeps a star, and the star model emits it, by its camera magnitude, and
the camera magnitude also sets the star's effective signal-to-noise ratio, its predicted
DN (``dn``, which orders the reduced list and scales the model stamp), and which of two
overlapping stars outshines the other. A camera without a color term sees V. That holds
for every camera whose star limit is not photometric, the simulated cameras among them.

A catalog cuts its query on the magnitude it lists, and a star's camera magnitude can sit
:math:`|c|\,(B-V)` from its V. So every query reaches
:data:`~spindoctor.nav_model.stars.catalog.catalog_helpers.STAR_QUERY_MAX_B_MINUS_V` (3.5) times
:math:`|c|` past the camera-magnitude range at both ends
(:func:`~spindoctor.nav_model.stars.catalog.catalog_helpers.catalog_query_margin`), and UCAC4 adds its own
0.2 mag. Of the measured colors of the stars in the star-limit measurement's fields, 99.9%
are below 3.15. The reddest are in the LORRI fields, which lie near the galactic center.

Each camera's color term and how it was measured are given in its chapter under
:doc:`/dev_guide/instruments/instruments`.

Bright-end saturation correction
--------------------------------

UCAC4 aperture magnitudes saturate at the bright end: for a bright star the listed
magnitude reads systematically too faint. Against Tycho-2 it reads 0.34 mag too faint at
:math:`V` 9 to 9.5, 0.63 mag at 8.5 to 9, about 1 mag at 7 to 8, and several magnitudes by
:math:`V \approx 3`. The APASS V magnitudes that replace it saturate too, by 0.30 mag at
:math:`V` 8.5 to 9 and 0.12 mag at 9 to 9.5. Because the detectability gate and the
navigable-content screen both read the catalog magnitude, an uncorrected field of two
genuinely bright anchor stars plus a faint remainder is mistaken for a scatter of
comparably faint sources: the two dominant anchors are dragged down into the faint
population and the pipeline cannot tell they are there. In the Pleiades, UCAC4 reports Eta
Tau (true :math:`V \approx 2.9`) and 27 Tau (true :math:`V \approx 3.6`) near
:math:`V \approx 6.7`.

After the catalog merge, :func:`~spindoctor.nav_model.stars.saturation.correct_star_photometry`
cross-references the merged list against a trusted-photometry reference built from the full
in-field YBSC and Tycho-2 sets. YBSC (the Yale Bright Star Catalog) carries real Johnson V
and B photometry but is complete only to about :math:`V \approx 6.5`. Tycho-2's star-mapper
photometry does not saturate at the bright end and is complete to about :math:`V \approx 11`,
so it reaches the :math:`V \approx 6.5` to :math:`8` stars YBSC misses. The reference is the
in-field union of the two, with YBSC preferred wherever it covers a star (it supplies a
self-consistent Johnson pair) and Tycho-2 supplying the rest. Only UCAC4 saturates: records
whose catalog appears in
:data:`~spindoctor.nav_model.stars.saturation.REFERENCE_CATALOGS` (``ybsc``, ``tycho2``)
are the reference and are never correction candidates, so a reference is never corrected
against itself. A reference whose listed magnitude is brighter than the saturation limit
below is read whatever its camera magnitude, so a star too bright for the camera still
corrects its saturated UCAC4 twin. The reference queries reach past the bright end of the
camera's range to the brightest stars, so no reference is missed for being too bright. The
camera-range cut falls on the corrected list, which drops both.

A candidate is a record whose aperture magnitude, ``catalog_vmag``, is brighter than
:data:`~spindoctor.nav_model.stars.saturation.UCAC4_SATURATION_VMAG_LIMIT` (10.0). The limit
comes from the 886 UCAC4 stars with a Tycho-2 star within 3 arcsec in the fields of the
star-limit measurement: by aperture magnitude, the share of stars more than 0.3 mag too
faint is 87% at 8.5 to 9, 54% at 9 to 9.5, and 42% at 9.5 to 10, and it drops to 3% at 10
to 10.5.

- If a candidate positionally matches a reference star, it adopts the reference magnitude
  and a recomputed ``dn`` while keeping its own astrometry, and is flagged
  ``photometry_corrected``. It does so even when the two magnitudes already agree, because
  neither the aperture magnitude nor APASS can be trusted at this brightness. A match
  against YBSC propagates YBSC's Johnson pair. A match against Tycho-2 adopts Tycho-2's V
  and keeps the candidate's own :math:`B-V` when it has a measured one; otherwise it fakes
  the color from the candidate's spectral class (this pipeline discards Tycho-2's own
  color) and sets ``johnson_mag_faked``. Because Tycho-2 is a reference, a genuine
  :math:`V \approx 7` to :math:`10` star beyond YBSC completeness matches it and is not
  mistaken for saturation.
- If it has no reference in either catalog, it is flagged ``photometry_saturated``, so
  downstream consumers treat its magnitude as an untrusted lower bound on brightness rather
  than a trustworthy reading.

Empirically, Tycho-2 agrees with YBSC to a few hundredths of a magnitude through the bright
regime (over the Pleiades and Hyades: Eta Tau :math:`V = 2.84` vs YBSC :math:`2.87`,
Theta-2 Tau :math:`3.39` vs :math:`3.40`, Theta-1 Tau :math:`3.84` vs :math:`3.84`) where
UCAC4 reads the same stars near :math:`V \approx 6.7`, so extending the reference to Tycho-2
leaves the accurate bright end untouched while filling in the stars YBSC cannot reach.

A corrected star also takes the PSF window of its corrected magnitude. The query chose the
window from the magnitude UCAC4 lists, which a saturated star reads too faint, so the
corrected star usually needs a larger one. When the window changes, the reduction tests it
against the extended frame as the query's edge cut does, and drops a star whose larger
window spills off it. The overlap marking then reads the corrected windows.

Correcting a saturated magnitude then exposes a duplicate the merge missed. The merge only
deduplicates two catalogs' records of one physical star when their magnitudes agree, so a
star that UCAC4 saturated by more than the duplicate-magnitude tolerance survived alongside
its accurate Tycho-2 or YBSC twin. Once corrected the two magnitudes agree, and a final pass
collapses the revealed duplicate, keeping the twin that never needed correcting: the same
saturation that corrupts UCAC4's photometry also displaces its astrometry, so the catalog
that read the star at its true magnitude also placed it most accurately.

**Magnitude-aware position match.** That astrometric displacement is what a fixed-radius
match misses: a badly saturated UCAC4 record can sit farther from its true-magnitude twin
than the base match radius, so both the reference match and the duplicate collapse widen the
radius in proportion to how much fainter the record reads --
:data:`~spindoctor.nav_model.stars.saturation.SATURATION_MATCH_WIDEN_PER_MAG` base radii per
magnitude of gap, capped at
:data:`~spindoctor.nav_model.stars.saturation.SATURATION_MATCH_MAX_WIDEN_RADII` base radii so
the widened match stays inside the arc-minute spacing of bright stars. A larger saturation
error implies a larger displacement, so the widening scales with the gap. Each reference star
is consumed by at most one corrected record, so one true-magnitude star cannot correct or
absorb two distinct saturated records.

Among the references that fall inside their own widened reach the match takes the brightest,
not the merely nearest, breaking a brightness tie on separation. A bright unrelated reference
earns a wide reach of its own from its large magnitude gap to the saturated candidate, so a
pure nearest-neighbor rule could let it capture the candidate when it happens to sit closer
than the true twin. Preferring the brightest qualifying reference blocks that: UCAC4
saturation drives a bright star's reading systematically faint, so a faint reading is best
explained by the brightest reference that can account for it. The failure mode this guards
needs two bright stars within the widened reach, which the sparse fields the pipeline
navigates do not present, so in practice the two rules agree; the brightness preference only
diverges on a crowded bright field.

**Detectability consumes the flag.** The detectability model exempts a ``photometry_saturated``
star from the faint-magnitude gate -- its recorded magnitude is a too-faint saturated
reading, so it must not be rejected on that reading -- and treats the star as at least as
bright as the limiting magnitude when computing its effective SNR, without fabricating a
specific brighter value. The flag is carried onto the emitted
:class:`~spindoctor.feature.flags.StarFlags` so downstream techniques and the star metadata
summary see it.

Conflict marking
----------------

Each predicted star is checked against:

- Body silhouettes — when a star's predicted position lies inside any body's predicted
  silhouette mask, the star is flagged ``in_body_silhouette``.
- Ring annuli — when a star's predicted position lies inside any planet's ring system
  (defined by the per-planet radial bounds in the YAML config), the star is flagged
  ``in_body_silhouette`` as well (a ring conflict occludes the star the same way).

The model does **not** reject a star on the saturation or cosmic-ray mask at its predicted
position: once a pointing offset is present the predicted position carries no special
significance, and a sharp stellar peak self-triggers the cosmic-ray detector, so consulting
the mask there would suppress good stars. The ``saturated`` and
``in_saturation_or_cosmic_mask`` flags therefore stay clear. So among the predictable
stars -- those the model emits a STAR feature for, after the magnitude and smear cuts
below have removed the rest -- occlusion is the only thing that makes one unusable.

Conflict-flagged stars stay in the model's list, so the conflict entries the model
records in ``model_metadata`` and the per-image log's star list still name them, but
they are excluded from the autonomous matching path by the upstream ``usable_stars``
filter consulted by every star technique.

Magnitude detectability gate
----------------------------

A star is detectable when its camera magnitude :math:`m` (see `Camera magnitudes`_) is at
least as bright as the per-observation limiting magnitude :meth:`obs.star_max_usable_vmag()
<spindoctor.obs.obs_inst.ObsInst.star_max_usable_vmag>`. The gate is purely
magnitude-based: a star with no catalog magnitude, or with
:math:`m > m_{\mathrm{limit}}`, is skipped, and no per-pixel DN photometry
or DN-to-image-unit scaling enters the decision. The catalog reduction applies the same
magnitude cap, so the gate in the model is mostly a self-contained re-check that also
handles the missing-magnitude case.

Each instrument's :meth:`star_max_usable_vmag()
<spindoctor.obs.obs_inst.ObsInst.star_max_usable_vmag>` is photometric: it predicts the
DN a star puts in the image from the camera's measured photometry,

.. math::

    \mathrm{DN}(m) = R \cdot 10^{-0.4\,(m + f)} \cdot t_{\mathrm{exp}} \cdot k,

where :math:`m` is the star's camera magnitude, :math:`R` is the DN rate of a star of
camera magnitude 0 through the camera's reference filter in its reference gain state and
readout mode, :math:`f` is the frame's filter's magnitude
offset from the reference filter, and :math:`k` is the factor by which the frame's gain
state or readout mode multiplies the DN. The dimmest visible star is the magnitude
:math:`m_{\mathrm{dim}}` whose DN equals the camera's measured minimum detectable DN
for the frame's readout mode, and for its gain state too on a camera whose noise in DN
changes with the gain state, and the limit searches a fixed depth past it:

.. math::

    m_{\mathrm{limit}} = m_{\mathrm{dim}} + \Delta m_{\mathrm{search}}.

Each factor of ten in exposure moves the limit 2.5 magnitudes deeper, and a filter
moves it by the filter's offset. A frame whose exposure is not positive gets a limit
of :math:`-\infty`. The values come from the ``star_photometry`` block of the camera's
own block (see :ref:`config-camera-blocks`), and each camera's values are described in
its chapter under :doc:`/dev_guide/instruments/instruments`. A frame is refused when the
block's tables leave out its filter, gain state, or readout mode.

Magnitude-margin effective SNR
------------------------------

The CRLB covariance and the reliability sigmoid still want an SNR-like quantity, so the
model synthesizes one from how far below the limiting magnitude the star sits rather than
from any photometric DN measurement:

.. math::

    \mathrm{SNR}_{\mathrm{eff}} =
        \mathrm{SNR}_{\mathrm{REF}} \cdot 2.512^{\,(m_{\mathrm{limit}} - m)},

where :math:`m` is the star's camera magnitude, floored at the module constant ``SNR_FLOOR`` so it stays strictly positive. A star exactly
at the limit gets ``SNR_REF`` (``8.0``, just below the reliability sigmoid center); each
magnitude of headroom multiplies the effective SNR by one Pogson ratio (``2.512``),
matching the flux ratio per magnitude. ``SNR_FLOOR`` (``0.1``) keeps the covariance away
from the zero-SNR huge-variance branch.

When a star's own smear length exceeds the anisotropic-smear threshold its PSF is
replaced by a smear-aware kernel built from that star's smear vector; the kernel has elongated
support, and the smear vector also rotates the CRLB covariance along the smear direction.
Stars whose smear length exceeds the per-instrument ``max_smear`` cap are dropped from the
emission set, as are stars fainter than the limiting magnitude.

The pointing kernels can miss image motion during an exposure. On many Galileo full frames
of 0.8 s and longer every star is a streak 8 to 10 px long where the pointing predicts zero
smear. When the median predicted smear of the frame's stars is under 1.5 px
(``_NEGLIGIBLE_PREDICTED_SMEAR_PX``),
:func:`~spindoctor.nav_model.stars.smeared_psf.measure_image_smear` measures the smear from
the frame's own bright sources, and that one vector replaces every star's predicted smear.
It is carried where a predicted smear is read: the ``max_smear`` cut, the CRLB covariance,
and the smear length of the emitted features, from which the star techniques set their
isolation radii and their matcher's cohort. A predicted smear of 1.5 px or more stays authoritative.

The measurement takes the local maxima (over an 11 x 11 window) of the image less the
median of its read pixels that rise above 15 noise sigma, brightest first; a run of equal
peak pixels, as integer DN make common, is one peak, taken at the run's middle. Each peak's
29 x 29 stamp must lie inside the image, and every pixel of it must be read and unsaturated. A row or column raised across the whole stamp
is a readout line, not starlight, and is removed first. The source is the pixels connected
to the peak, eight-connected so that a diagonal streak touching only at corners is one
source, above 15% of the peak or 4 noise sigma, whichever is higher. A source cut by the
stamp's edge claims nothing and is left to a later peak whose stamp holds all of it; a
source of fewer than 5 or more than 120 pixels is skipped. The population second moments
of the source's flux give its axis and its length, :math:`\sqrt{12(\lambda_1 -
\lambda_2)}` from the two eigenvalues, which is the length of a uniform streak. A source
is measured only when it has width across its axis (a flux-weighted cross-axis sigma of at
least 0.15 px) and faint wings on both sides of its flux-weighted axis, which a star
narrower than a pixel has and a readout line lacks. Up to 30 sources are measured.

The frame's smear is the median length of the largest set of sources whose axes lie within
25 degrees of one source's axis, along the mean axis of that set. It is measured only when
at least 4 sources, and at least half of those measured, are in the set, when their
lengths agree to within 12% of the median (by their median absolute deviation), and when
the median is at least 4 px (``MIN_MEASURED_SMEAR_PX``). A real smear is one vector for
every star, while a charge tail or a stray line gives each source its own length; with no
smear measured, the predicted smear stands.

:mod:`spindoctor.nav_model.stars.predicted_snr` retains a separate raw-DN ``predicted_snr``
photometry helper for diagnostics; it is not the gate consulted by the navigator's star
path.

Per-feature uncertainty
-----------------------

Each emitted ``STAR`` feature carries a Cramer-Rao lower bound covariance derived from the
magnitude-margin effective SNR and the per-instrument PSF. For a 2-D Gaussian PSF the CRLB
on each position component reduces to

.. math::

    \sigma_{\mathrm{pos}} = \frac{\sigma_{\mathrm{PSF}}}{\mathrm{SNR}},

so stars well above the limiting magnitude have sub-pixel position sigma and stars near
the limit have several-pixel sigma. The per-axis variances populate the diagonal of the
:attr:`~spindoctor.feature.feature.NavFeature.position_cov_px` covariance; the off-diagonal is
zero except when the smear-aware kernel is anisotropic, in which case the cross-axis
correlation reflects the smear orientation.

Restrictions and assumptions
----------------------------

- The detectability gate depends on the per-instrument limiting-magnitude model. When
  :meth:`star_max_usable_vmag() <spindoctor.obs.obs_inst.ObsInst.star_max_usable_vmag>`
  is miscalibrated for an instrument or exposure, the emission gate may include or exclude
  the wrong stars.
- Catalog reduction assumes the per-catalog sky-coverage epoch is recent enough that proper
  motion brings the star to within the duplicate-detection tolerance of its true epoch
  position. Stars with very high proper motion may move out of catalog match between
  catalogs.
- Ring-occlusion checks consult the per-planet radial bounds in the YAML; non-listed
  planets contribute no ring-occlusion flag.

Sources of uncertainty
----------------------

The per-star CRLB covariance reflects the magnitude-margin centroid uncertainty. It
does not capture systematic biases from a misaligned camera distortion model, from
unmodelled background flux, or from PSF smear that exceeds the per-instrument
``max_smear`` cap (stars above that cap are dropped from the emission set rather than
emitted with unreliable predictions). Among the predictable stars, body and ring
occlusion is the only thing that makes one unusable; the saturation and cosmic-ray
masks are not consulted at the predicted position, so the
:class:`~spindoctor.feature.flags.StarFlags` saturation flags stay clear.

.. _star-simulated-frames:

Simulated frames
================

A simulated frame runs this model, not a copy of it. Every catalog is reached through
:meth:`~spindoctor.obs.obs_snapshot_inst.ObsSnapshotInst.star_catalog`, and the
catalogs a frame queries come from
:meth:`~spindoctor.obs.obs_snapshot_inst.ObsSnapshotInst.star_catalog_names`. A real
frame answers with the UCAC4, Tycho-2, and YBSC readers and the configured list. A
simulated frame (:class:`~spindoctor.obs.obs_inst_sim.ObsSim`) answers with the catalog
``sim`` alone, so it never falls back to a real catalog, and no packaged configuration
names ``sim``. A scene without navigator-visible stars answers with no catalog, and
:meth:`~spindoctor.nav_model.stars.nav_model_stars.NavModelStars.applies_to` then gives
that frame no star model.

The ``sim`` catalog (:class:`~spindoctor.obs.sim_star_catalog.SimStarCatalog`) holds the
scene's navigator-visible stars, which are the idealized keys of each ``stars`` entry: the
catalog position, the magnitude, and the spectral class. The renderer draws a star at its
catalog position plus a planted catalog error, and the catalog never holds that error, so
the prediction and the image differ as a real catalog differs from the sky. A star's pixel
position becomes a sky position through the synthetic camera, which is aimed at right
ascension 180 degrees and declination +10 degrees, off the celestial pole, so that right
ascension is defined across the frame. The catalog is treated like Tycho-2 and the Yale
catalog: a simulated frame queries only its own catalog, so there is no other catalog to
correct it against, and no bright-end correction touches it.
The catalog is a subclass of the star catalog base class the real readers use, so a box
that wraps past right ascension 0 or across a celestial pole is split by the base class, as
it is for a real catalog.

Everything after the query is production code: the magnitude cuts, the duplicate merge, the
edge culling by PSF window, and the body conflict check, which marks a star behind one of
the scene's ellipsoid bodies with ``BODY:`` as it marks one behind a moon. A simulated
frame registers a ring plane in oops only when its ring system sets its planet and
its range, and the conflict check skips the ring branch of a frame that has none
(:meth:`~spindoctor.obs.obs_snapshot_inst.ObsSnapshotInst.oops_ring_key` answers None).
The ring branch also skips a simulated frame whose ring plane is registered, because the
configured annuli describe the real planet's rings and not the scene's
(:meth:`~spindoctor.obs.obs_snapshot_inst.ObsSnapshotInst.ring_occlusion_annuli` answers none
for it).

The scene's ``star_smear`` is the attitude change over the exposure. The observation
projects a sky position at the start, middle, and end of the exposure through
:meth:`~spindoctor.obs.obs_inst_sim.ObsSim.uv_from_ra_and_dec`, which moves a star by the
smear and leaves a body or ring where it is, so
:func:`~spindoctor.nav_model.stars.smeared_psf.compute_smear_vector_px` predicts the
smear as it does on a real frame. The smear the image shows is never published
by any other key.

Configuration
=============

The model's runtime knobs live in ``stars`` in
``src/spindoctor/config_files/config_100_sky_stars.yaml``. The section is parsed at load into
:class:`~spindoctor.config.sections_models.StarsSection`. Its fields give each key's type and
range, and a key it does not declare is refused.

- ``catalogs`` — list of ``ucac4``, ``tycho2``, and ``ybsc``, default
  ``[ucac4, tycho2, ybsc]``. Catalog priority order (most-precise first). Catalog files are
  loaded from the configured catalog roots. YBSC and Tycho-2 also serve as the photometric
  reference for the bright-end saturation correction regardless of their list position;
  dropping both from the list disables that correction.
- ``body_conflict_margin`` — float, default ``5`` px. Margin around body silhouettes for
  the body-conflict flag.
- ``default_star_class`` — str, default ``'G0'``. Spectral class assigned to catalog stars
  with no per-entry class.
- ``stellar_aberration`` — bool, default ``true``. Apply stellar aberration to predicted
  positions.
- ``proper_motion`` — bool, default ``true``. Apply proper motion to predicted positions.
- ``max_stars`` — int, default ``100``. Maximum number of predicted stars retained per
  observation.
- ``label_font`` — str. Font used for star labels in the summary PNG.
- ``label_font_size`` — int, default ``18`` px. Label font size.
- ``label_font_color`` — list[int], default ``[255, 0, 0]`` (RGB). Label font color.
- ``label_star_color`` — list[int], default ``[255, 0, 0]`` (RGB). Color of the star marker
  drawn on the summary PNG.
- ``duplicate_ra_dec_threshold_arcsec`` — float, default ``5`` arcsec. Tolerance for the
  per-catalog duplicate detection step.
- ``duplicate_vmag_threshold`` — float, default ``3`` mag. Magnitude tolerance for the
  duplicate detection step.
- ``overlapping_vmag_threshold`` — float, default ``2`` mag. Below this magnitude
  difference, two visually-overlapping stars are dropped from both catalogs.
- ``max_smear`` — float, default ``100`` px. Maximum smear length above which a star is
  dropped from the emission set.
- ``min_predicted_snr`` — float, default ``0.0`` (dimensionless). Effective SNR at which
  the ``predicted_snr`` entry of a star's reported reliability breakdown reaches 1.0;
  below it the entry is ``snr / min_predicted_snr``. It is a reporting value only: the
  scalar reliability that the per-type threshold compares comes from
  ``_reliability_from_snr``, which never receives this setting, so changing it cannot drop
  a star or alter which features a run uses. ``0.0`` uses the default scale, where an SNR
  of 50 saturates the entry.
- ``ring_occlusion_enabled`` — bool, default ``true``. Whether to flag stars whose
  predicted positions lie inside a planet's ring system.
- ``ring_occlusion_min_opaque_fraction`` — float, default ``0.25``. Fraction of the
  star's conflict-window pixels that must fall inside an opaque annulus before the
  star is flagged ring-occluded. Membership is tested per pixel, so a star whose
  window straddles a ringlet edge or a gap boundary is judged by how much of the
  window is actually over opaque material.
- ``ring_occlusion_radii_km`` — dict[str, list[list[float]]]. Per-planet ring annular
  bounds (km) used by the occlusion check, each written as ``[inner_km, outer_km]``.
  A key is the planet's SPICE name in upper case and must name a planet of the
  ``planets`` section; any other key is refused at load. An annulus whose inner radius is
  not below its outer radius is refused at load too. Saturn entry covers C, B, and A rings; Uranus covers the main ring
  system; Neptune covers Galle through Adams rings.

Module-level emission constants
-------------------------------

The detection-side thresholds and the catalog magnitude-bin grid are Python module-level
constants in the :mod:`spindoctor.nav_model.stars` subpackage and are not exposed as YAML knobs.
Tests and downstream tools read the canonical values via these symbols.

- :data:`~spindoctor.nav_model.stars.detection.DAOPHOT_DEFAULT_DETECTION_SIGMA` — float,
  ``4.0`` (in ``image_noise_sigma``). Threshold for matched-filter peaks. Below 4 sigma
  the cosmic-ray-driven false-positive rate dominates real detections; the autonomous
  detector rejects peaks below this level.
- :data:`~spindoctor.nav_model.stars.detection.DAOPHOT_DEFAULT_SHARPNESS_MIN` — float, ``0.2``
  (dimensionless). Minimum DAOPHOT sharpness for a real star. Sharpness below 0.2 is
  dominated by single-pixel hot spikes whose wing contribution is too small to be a
  star.
- :data:`~spindoctor.nav_model.stars.detection.DAOPHOT_DEFAULT_SHARPNESS_MAX` — float, ``1.0``
  (dimensionless). Maximum DAOPHOT sharpness for a real star. Sharpness above 1.0
  indicates an extended source (galaxy / blended pair) whose central pixel does not
  dominate.
- :data:`~spindoctor.nav_model.stars.detection.DAOPHOT_DEFAULT_ROUNDNESS_BOUND` — float,
  ``1.0`` (dimensionless). Maximum :math:`|\mathrm{roundness}|` for a real star,
  computed as the per-axis Gaussian-marginal asymmetry; values outside
  :math:`[-1, 1]` point at a CCD bloom or one-axis trail rather than a smear-oriented
  PSF.
- :data:`~spindoctor.nav_model.stars.catalog.catalog_helpers.CATALOG_MAGNITUDE_BINS` — tuple[float, ...]. The
  coarse magnitude grid the catalog reducer pulls stars by. Stars are pulled bin by bin
  until the configured ``max_stars`` budget is hit, which avoids the worst case of
  pulling every dim star in a degree-square chunk of UCAC4.
- :data:`~spindoctor.nav_model.stars.catalog.catalog_helpers.UCAC4_APASS_MAX_SIGMA` — float, ``0.90``. The
  largest APASS error UCAC4 documents as valid; a magnitude with an error of zero or outside
  this range is not an APASS measurement.
- :data:`~spindoctor.nav_model.stars.catalog.catalog_helpers.UCAC4_TWOMASS_V_ZERO_POINT` and
  :data:`~spindoctor.nav_model.stars.catalog.catalog_helpers.UCAC4_TWOMASS_V_PER_J_MINUS_K` — floats,
  ``-0.0707`` and ``0.4893``. Johnson V minus the aperture magnitude as a line in 2MASS
  :math:`J-K`.
- :data:`~spindoctor.nav_model.stars.catalog.catalog_helpers.UCAC4_TWOMASS_B_MINUS_V_ZERO_POINT` and
  :data:`~spindoctor.nav_model.stars.catalog.catalog_helpers.UCAC4_TWOMASS_B_MINUS_V_PER_J_MINUS_K` —
  floats, ``0.0980`` and ``1.5294``. Johnson :math:`B-V` as a line in 2MASS :math:`J-K`.
- :data:`~spindoctor.nav_model.stars.catalog.catalog_helpers.UCAC4_UNCORRECTED_V_OFFSET` — float,
  ``0.161``. Johnson V minus the aperture magnitude for a star with no usable color.
- :data:`~spindoctor.nav_model.stars.catalog.catalog_helpers.UCAC4_QUERY_MARGIN_MAG` — float, ``0.2``. How
  far a UCAC4 query reaches past the range it serves, at both ends, for the difference
  between a star's aperture magnitude and its Johnson V.
- :data:`~spindoctor.nav_model.stars.catalog.catalog_helpers.STAR_QUERY_MAX_B_MINUS_V` — float, ``3.5``.
  The largest :math:`|B-V|` a catalog query allows for: every query reaches this times the
  size of the camera's color term past the range it serves, at both ends.
- :data:`~spindoctor.nav_model.stars.saturation.UCAC4_SATURATION_VMAG_LIMIT` — float,
  ``10.0``. UCAC4 aperture magnitude brighter than which a UCAC4 record is a
  saturation-correction candidate and takes its magnitude from YBSC or Tycho-2.
- :data:`~spindoctor.nav_model.stars.saturation.SATURATION_MATCH_WIDEN_PER_MAG` — float,
  ``0.5``. Base radii of extra position-match reach per magnitude of saturation gap, so a
  displaced saturated record still matches its true-magnitude reference.
- :data:`~spindoctor.nav_model.stars.saturation.SATURATION_MATCH_MAX_WIDEN_RADII` — float,
  ``3.0``. Cap on the widened match radius, in base radii, so the match never reaches an
  unrelated field star.

Per-instrument overrides
------------------------

Per-instrument YAML files in ``src/spindoctor/config_files/config_2NN_instruments_*.yaml`` may override
catalog selection or photometric parameters; see the per-instrument source for the full
list.

Implementation
==============

Source files:

- ``src/spindoctor/nav_model/stars/nav_model_stars.py`` —
  :class:`~spindoctor.nav_model.stars.nav_model_stars.NavModelStars` plus the per-star
  CRLB-covariance helper, the smear-resolver, and the per-summary-PNG annotation
  builder.
- ``src/spindoctor/nav_model/stars/catalog/catalog_helpers.py`` —
  :mod:`spindoctor.nav_model.stars.catalog.catalog_helpers`, the shared pieces: the query
  margins, UCAC4 Johnson photometry, stellar aberration,
  proper motion, and
  :data:`~spindoctor.nav_model.stars.catalog.catalog_helpers.CATALOG_MAGNITUDE_BINS`.
- ``src/spindoctor/support/star_catalogs.py`` —
  :mod:`spindoctor.support.star_catalogs`, the shared, lazily built readers of the UCAC4,
  Tycho-2, and YBSC catalogs, which a real frame returns from
  :meth:`~spindoctor.obs.obs_snapshot_inst.ObsSnapshotInst.star_catalog`.
- ``src/spindoctor/nav_model/stars/catalog/catalog_query.py`` —
  :mod:`spindoctor.nav_model.stars.catalog.catalog_query`, the stars of one catalog in the
  extfov, projected and culled for PSF support.
- ``src/spindoctor/nav_model/stars/catalog/catalog_reduce.py`` —
  :mod:`spindoctor.nav_model.stars.catalog.catalog_reduce`, the bin-by-bin search over the
  catalogs, duplicate merging, overlap marking, and
  :func:`~spindoctor.nav_model.stars.catalog.catalog_reduce.reduce_catalogs`.
- ``src/spindoctor/nav_model/stars/saturation.py`` —
  :mod:`spindoctor.nav_model.stars.saturation` UCAC4 bright-end saturation correction against
  a YBSC and Tycho-2 reference, exposed as
  :func:`~spindoctor.nav_model.stars.saturation.correct_star_photometry`
  (the in-place record pass used by the reduction) and
  :func:`~spindoctor.nav_model.stars.saturation.correct_saturated_vmags` (the plain-magnitude
  helper the navigable-content screen shares).
- ``src/spindoctor/nav_model/stars/conflicts.py`` —
  :mod:`spindoctor.nav_model.stars.conflicts` body / ring conflict marking.
- ``src/spindoctor/nav_model/stars/predicted_snr.py`` —
  :func:`~spindoctor.nav_model.stars.predicted_snr.psf_sigma_px` (used by the model and the
  detection helpers) and the ``SCLASS_TO_B_MINUS_V`` spectral-class-to-color table.
  :func:`~spindoctor.nav_model.stars.predicted_snr.predicted_snr` is a raw-DN photometry
  diagnostic and is not the model's detectability gate.
- ``src/spindoctor/nav_model/stars/smeared_psf.py`` —
  :func:`~spindoctor.nav_model.stars.smeared_psf.compute_smear_vector_px` and
  :func:`~spindoctor.nav_model.stars.smeared_psf.smear_length_px`.
- ``src/spindoctor/nav_model/stars/detection.py`` —
  :mod:`spindoctor.nav_model.stars.detection` matched-filter source detection plus the four
  :data:`~spindoctor.nav_model.stars.detection.DAOPHOT_DEFAULT_DETECTION_SIGMA`,
  :data:`~spindoctor.nav_model.stars.detection.DAOPHOT_DEFAULT_SHARPNESS_MIN`,
  :data:`~spindoctor.nav_model.stars.detection.DAOPHOT_DEFAULT_SHARPNESS_MAX`, and
  :data:`~spindoctor.nav_model.stars.detection.DAOPHOT_DEFAULT_ROUNDNESS_BOUND` constants
  documented above. Consumed by the star techniques
  rather than by the model itself; documented here because its constants set the
  detection floor every star technique applies.

Public class :class:`~spindoctor.nav_model.stars.nav_model_stars.NavModelStars`, base
:class:`~spindoctor.nav_model.nav_model.NavModel`. Self-registers via ``__init_subclass__``.

Public methods (autodocumented at :doc:`/api_reference/api_nav_model`):

- :meth:`~spindoctor.nav_model.stars.nav_model_stars.NavModelStars.instances_for_obs` — always
  returns ``[NavModelStars('stars', obs)]`` (one instance per observation).
- :meth:`~spindoctor.nav_model.stars.nav_model_stars.NavModelStars.create_model` — runs catalog
  reduction, computes the frame-center smear vector, marks conflicts, logs that vector and
  the per-star smear statistics, applies the magnitude detectability gate, and populates the per-star CRLB covariance.
- :meth:`~spindoctor.nav_model.stars.nav_model_stars.NavModelStars.to_features` — emits one
  :data:`~spindoctor.feature.feature_type.NavFeatureType.STAR` feature per surviving catalog star.
- :meth:`~spindoctor.nav_model.stars.nav_model_stars.NavModelStars.to_annotations` — emits
  per-star markers and labels for the summary PNG.

Inherited read-only properties on :class:`~spindoctor.nav_model.nav_model.NavModel`:
:attr:`~spindoctor.nav_model.nav_model.NavModel.name`,
:attr:`~spindoctor.nav_model.nav_model.NavModel.obs`,
:attr:`~spindoctor.nav_model.nav_model.NavModel.metadata`.

Annotation helpers
------------------

:class:`~spindoctor.nav_model.stars.nav_model_stars.NavModelStars` derives directly from
:class:`~spindoctor.nav_model.nav_model.NavModel` and carries its own annotation helpers
(unlike the body and ring families, which share helpers via an abstract base).

- ``_build_annotations`` — builds the per-star
  :class:`~spindoctor.annotation.annotations.Annotations` collection: a rectangle outline at
  every predicted star position sized by the star's ``psf_size`` (assigned
  from :meth:`~spindoctor.obs.obs_inst.ObsInst.star_psf_size`), plus per-star labels
  carrying the
  catalog name and visual magnitude. Stars flagged with a body / ring conflict are
  skipped (they are surfaced in the per-image metadata for reviewer awareness but not
  drawn). Consumes the ``label_*`` and ``label_star_color`` keys documented above.
- ``_extfov_position_vu`` — converts a star's recorded pixel-corner position to an
  extfov-frame pixel-centric position (see :ref:`coordinate-systems`), for the
  rectangle drawer and for the emitted feature.
- The per-star label string is built by the module-level ``_star_label`` helper, which
  picks one of the four arrow directions
  (:data:`~spindoctor.annotation.annotation_text_info.TEXTINFO_TOP_ARROW` /
  :data:`~spindoctor.annotation.annotation_text_info.TEXTINFO_BOTTOM_ARROW` /
  :data:`~spindoctor.annotation.annotation_text_info.TEXTINFO_LEFT_ARROW` /
  :data:`~spindoctor.annotation.annotation_text_info.TEXTINFO_RIGHT_ARROW`) based on the
  star's distance from the frame edge.

Per-image metadata
------------------

:meth:`~spindoctor.nav_model.stars.nav_model_stars.NavModelStars.create_model` populates
:attr:`~spindoctor.nav_model.nav_model.NavModel.metadata` with the following entries.
They ride on the navigation result as ``model_metadata``, which the
manual-navigation path carries through; the form a person reads them in is the
per-image log, whose final star list prints one line per surviving star:

- ``start_time`` / ``end_time`` / ``elapsed_time_sec`` — wall-clock timing for the model
  build.
- ``star_count`` — int, number of stars that survived catalog reduction, conflict
  marking, and the magnitude detectability gate.
- ``stars`` — list[dict], one entry per surviving star. Each entry carries
  ``catalog_name``, ``unique_number``, ``pretty_name``, ``ra_deg``, ``dec_deg``,
  ``vmag``, ``photometry_corrected``, ``photometry_saturated``, ``u``, ``v``, ``move_u``,
  ``move_v``, ``spectral_class``, and ``conflicts`` (the comma-separated body- /
  ring-occlusion flag string built from the per-star conflict marking step). ``u`` and
  ``v`` are pixel-corner coordinates in the nominal (unpadded) frame, straight off the
  record (see :ref:`coordinate-systems`); the matching STAR feature's
  :attr:`~spindoctor.feature.geometry.StarGeometry.predicted_vu` is the same point
  converted to pixel-centric and shifted by the
  extended-FOV margin, for the techniques that measure the array.
  The two
  ``photometry_*`` booleans are the bright-end saturation provenance:
  ``photometry_corrected`` marks a record whose magnitude was replaced by a YBSC or Tycho-2
  reference value, and ``photometry_saturated`` marks a bright record with no reference in
  either catalog whose magnitude is an untrusted lower bound.

Conflict-flagged stars stay in the metadata so a reviewer can see which stars were
predicted but excluded; the upstream ``usable_stars`` filter consulted by every star
technique drops them from the autonomous matching path.

Call path
---------

Call path traced through
:meth:`~spindoctor.nav_model.stars.nav_model_stars.NavModelStars.create_model`:

1. Open a logged section. Read the per-image observation epoch and configured catalog
   list.
2. Reduce the configured catalogs into a deduplicated star list via
   :func:`~spindoctor.nav_model.stars.catalog.catalog_reduce.reduce_catalogs`. The function returns a list of
   mutable star records carrying RA/Dec, magnitude, spectral class, parallax, proper
   motion, and per-catalog provenance.
3. Compute the frame-center motion smear vector via
   :func:`~spindoctor.nav_model.stars.smeared_psf.compute_smear_vector_px`, which is logged
   and used for nothing else; a roll about the boresight leaves it at zero. The log also
   gives the median and maximum of the per-star smear lengths of the reduced star list,
   which do show a roll. Stars
   whose smear length exceeds ``max_smear`` are dropped from the emission set at
   feature-build time.
4. Mark body / ring conflicts on each star via
   :func:`~spindoctor.nav_model.stars.conflicts.mark_body_and_ring_conflicts`. The function
   consults the per-image inventory and the YAML's ``ring_occlusion_radii_km`` and
   records each star's conflict; at feature-emission time both body and ring conflicts
   set the ``in_body_silhouette`` flag (a ring conflict occludes the star the same way).
5. Resolve the per-observation limiting magnitude from :meth:`obs.star_max_usable_vmag()
   <spindoctor.obs.obs_inst.ObsInst.star_max_usable_vmag>` and synthesize the
   magnitude-margin effective SNR for each star (used by the CRLB covariance and the
   reliability sigmoid).
6. Drop stars whose camera magnitude is fainter than the limiting magnitude (or with no
   catalog magnitude) and
   stars whose smear length exceeds the per-instrument cap; record the survivors on
   ``self._stars``.

Call path traced through
:meth:`~spindoctor.nav_model.stars.nav_model_stars.NavModelStars.to_features`:

1. For each surviving star, build a :class:`~spindoctor.feature.geometry.StarGeometry` from the
   predicted position and the per-feature CRLB covariance.
2. Build a :class:`~spindoctor.feature.flags.StarFlags` carrying the magnitude-margin effective
   SNR, the catalog magnitude, and the body / ring conflict flags. The saturation /
   cosmic-ray-mask flags are left clear -- among the predictable stars, occlusion is the
   only thing that makes one unusable.
3. Construct one :data:`~spindoctor.feature.feature_type.NavFeatureType.STAR`
   :class:`~spindoctor.feature.feature.NavFeature` per star and return the list.

Examples
========

``star_dominated`` (Cassini ISS WAC, image ``W1449079117_1``)
    Vega and two fainter stars in an otherwise empty FOV. The star model emits three STAR
    features: Vega, far brighter than the limiting magnitude, and two stars near it. None
    carries a body or ring conflict flag. The
    pass-1 :class:`~spindoctor.nav_technique.nav_technique_star_unique_match.StarUniqueMatchNav`
    takes its 2-star path, the pass-2
    :class:`~spindoctor.nav_technique.nav_technique_star_refine.StarRefineNav` matches all
    three, and the answer lies within 0.25 px of the operator-verified offset
    :math:`(\Delta v, \Delta u) = (3.56, 0.48)` px. The other catalog stars in the WAC's
    extended FOV are fainter than the magnitude floor and produce no STAR feature.

``star_dominated`` (Cassini ISS WAC, image ``W1580760393_1``)
    Dense star field with no body in FOV. The star model emits dozens of STAR features
    above the magnitude floor. The pass-1
    :class:`~spindoctor.nav_technique.nav_technique_star_field.StarFieldFromCatalogNav` consumes
    the cohort and reports the operator-verified offset
    :math:`(\Delta v, \Delta u) = (-2.68, -3.68)` px via the triplet-hash matcher.

``stars_plus_body`` (Cassini ISS NAC, image ``N1777325846_1``)
    Mimas in the lower left at ~20 px diameter at phase 72 degrees. The star model emits
    STAR features for catalog stars in the FOV; stars whose predicted positions fall
    inside the predicted Mimas silhouette are flagged ``in_body_silhouette`` and the
    upstream ``usable_stars`` filter drops them so
    the star techniques do not consume them.
