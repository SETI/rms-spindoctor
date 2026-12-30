"""The typed configuration sections the navigation models read.

Five sections of the navigator configuration are parsed here:

- ``bodies`` (:class:`BodiesSection`): how a body is rendered, when it emits a blob,
  and how its label is placed.  Its ``albedo`` table (:class:`BodyAlbedoEntry`) holds the
  published surface albedo of each body, keyed by the body's SPICE name in upper case.
  Each entry holds the published value with its quantity, wavelength, and citation.  The
  simulator and the navigator's body model read the one table.  Its ``shape`` table
  (:class:`BodyShapeEntry`) has one entry per body,
  keyed by the body's SPICE name in upper case.  Its values are static data taken from
  published shape fits, and each one carries a citation in the entry's ``_sources``
  mapping, which the loader drops before the section is parsed.  Every key of an entry
  is optional; a key left out is read as None, and
  :func:`~spindoctor.nav_model.body_shape.load_body_shape` takes that value from the
  next tier, the body's built-in profile or the generic profile.
- ``stars`` (:class:`StarsSection`): which catalogs the star model reads, how it
  reduces them, and which stars it marks as hidden by a body or a ring.
- ``titan`` (:class:`TitanSection`): the haze envelope of a body whose atmosphere hides
  its surface, the reliability its feature reports, and the haze fit's tunables.
- ``satellites``: each planet's satellites, keyed by the planet's SPICE name.
- ``feature_emission`` (:class:`FeatureEmissionSection`): when the ring model emits one
  annulus in place of the edges it would trace.

A mapping keyed by planet must name only planets of the ``planets`` section.  That rule
reads two sections, so :class:`~spindoctor.config.sections.NavConfig` checks it.  It
also checks that each key of ``sky.bodies.albedo`` is in upper case, under the
rule it applies to each key of ``sky.bodies.shape``.

Every field without a default is a key whose value lives in the packaged YAML only.
"""

from dataclasses import dataclass
from typing import Annotated, Literal

from annotated_types import Ge, Le

from spindoctor.nav_technique.titan_fitting import ArcFitParams, SymmetryFitParams
from spindoctor.schema import (
    SCHEMA_CONFIG,
    Bool,
    Float,
    Int,
    NonNeg,
    NonNegInt,
    Positive,
    PositiveInt,
    RuleError,
    Str,
    Unit,
)

__all__ = [
    'AlbedoMinnaertBin',
    'AlbedoMinnaertCurve',
    'AlbedoPhaseCurve',
    'AlbedoPhaseCurveForm',
    'AlbedoQuantity',
    'BodiesSection',
    'BodyAlbedoEntry',
    'BodyShapeEntry',
    'FeatureEmissionSection',
    'ResidualBasis',
    'RingAnnulusEmission',
    'RingAnnulusEmissionOverride',
    'RingAnnulusEmissionTable',
    'ShapeClass',
    'StarsSection',
    'TitanAnnotation',
    'TitanNavigation',
    'TitanSection',
]

#: One channel of an RGB color, from 0 through 255.
Channel = Annotated[Int, Ge(0), Le(255)]
#: An RGB color, written as ``[red, green, blue]``.
Rgb = tuple[Channel, Channel, Channel]
#: An annulus of the ring plane, written as ``[inner_km, outer_km]``.
AnnulusKm = tuple[NonNeg, NonNeg]
#: A star catalog a configuration can list.
StarCatalog = Literal['ucac4', 'tycho2', 'ybsc']


#: A body's coarse shape class, from a regular ellipsoid to a highly irregular body.
ShapeClass = Literal['regular', 'irregular', 'highly_irregular', 'unknown']

#: How a body's ellipsoid residual was obtained: a published limb fit, the IAU table, or an
#: estimate.
ResidualBasis = Literal['limb_fit', 'iau_table', 'estimate']


#: The kind of albedo a published value is: the geometric albedo at zero phase, or the
#: normal albedo of the surface.
AlbedoQuantity = Literal['geometric_albedo', 'normal_albedo']

#: The form of a published phase curve.  ``quadratic_akimov`` is the form of Filacchione et
#: al. 2022: pixel I/F is the Akimov disk function times ``a0 + a1 g + a2 g**2``, with the
#: phase ``g`` in degrees.
AlbedoPhaseCurveForm = Literal['quadratic_akimov']


@dataclass(frozen=True)
class AlbedoPhaseCurve:
    """A published phase curve: how a body's brightness falls with phase angle.

    Parameters:
        form: The curve's functional form (see :data:`AlbedoPhaseCurveForm`).
        a0: The constant term, the equigonal albedo at zero phase.
        a1: The linear term, per degree of phase.
        a2: The quadratic term, per square degree of phase.
        sigma_a0: The source's uncertainty of ``a0``.
        sigma_a1: The source's uncertainty of ``a1``.
        sigma_a2: The source's uncertainty of ``a2``.
        band: The filter or band the curve was fitted in, as the source calls it.
        wavelength_nm: The wavelength of that band, in nm.
        phase_min_deg: The smallest phase, in degrees, that the fit covers.
        phase_max_deg: The largest phase, in degrees, that the fit covers.
        source: The citation: authors, year, journal, and the table the values were read
            from.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    form: AlbedoPhaseCurveForm
    a0: Positive
    a1: Float
    a2: Float
    sigma_a0: NonNeg
    sigma_a1: NonNeg
    sigma_a2: NonNeg
    band: Str
    wavelength_nm: Positive
    phase_min_deg: Annotated[Float, Ge(0.0), Le(180.0)]
    phase_max_deg: Annotated[Float, Ge(0.0), Le(180.0)]
    source: Str

    def __post_init__(self) -> None:
        """Refuse a phase range that is empty or a polynomial that is not positive across it."""
        if self.phase_min_deg >= self.phase_max_deg:
            raise RuleError(
                f'the smallest phase ({self.phase_min_deg} deg) must be below the largest '
                f'({self.phase_max_deg} deg)',
                at=('phase_min_deg',),
                reads=(('phase_min_deg',), ('phase_max_deg',)),
            )
        phases = [self.phase_min_deg, self.phase_max_deg]
        if self.a2 > 0.0:
            # The vertex of an upward parabola is the one interior minimum.
            vertex = -self.a1 / (2.0 * self.a2)
            if self.phase_min_deg < vertex < self.phase_max_deg:
                phases.append(vertex)
        lowest_deg = min(phases, key=lambda g: self.a0 + self.a1 * g + self.a2 * g * g)
        lowest = self.a0 + self.a1 * lowest_deg + self.a2 * lowest_deg**2
        if lowest <= 0.0:
            raise RuleError(
                f'the phase function a0 + a1 g + a2 g**2 must stay above 0 across '
                f'{self.phase_min_deg} to {self.phase_max_deg} deg but reaches {lowest:g} '
                f'at {lowest_deg:g} deg',
                at=('a0',),
                reads=(('a0',), ('a1',), ('a2',), ('phase_min_deg',), ('phase_max_deg',)),
            )


@dataclass(frozen=True)
class AlbedoMinnaertBin:
    """One phase bin of a measured Minnaert curve.

    Parameters:
        phase_min_deg: The bin's lower edge, in degrees of phase.
        phase_max_deg: The bin's upper edge, in degrees of phase.
        normal_albedo: The Minnaert coefficient ``K`` that the frames of the bin give with
            the curve's exponent held fixed: the surface's I/F where the Sun and the
            observer are both overhead.
        frames: How many frames the value comes from.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    phase_min_deg: Annotated[Float, Ge(0.0), Le(180.0)]
    phase_max_deg: Annotated[Float, Ge(0.0), Le(180.0)]
    normal_albedo: Positive
    frames: PositiveInt


@dataclass(frozen=True)
class AlbedoMinnaertCurve:
    """A body's measured Minnaert law: one exponent and a coefficient for each phase bin.

    The coefficient at a phase is read from the bins by linear interpolation between the
    bins' centers, and between the measured range's end and the nearest center it is that
    bin's value.  Outside the measured range the coefficient follows the phase profile of
    the body's curves of the same kind, scaled to the curve's value at the nearer end of
    the range (see :func:`~spindoctor.sim.shared.albedo.minnaert_curve_albedo`).

    Parameters:
        minnaert_k: The Minnaert exponent that every bin's coefficient was fitted with.
        bins: The phase bins, in increasing phase, each with its coefficient and the number
            of frames behind it.
        measured_phase_min_deg: The smallest phase of any frame that the bins use.
        measured_phase_max_deg: The largest phase of any frame that the bins use.
        band: The filter and camera the frames were taken in, as the source calls them.
        cameras: The simulator's names of the cameras that took the curve's frames.  The
            first is the camera whose passband places the curve in wavelength.  When the
            cameras' passbands differ, the first is the camera that took most of the frames.
            A curve that states ``filter`` lists at least one camera.
        source: Where the values come from: the measurement, its frame set, and its masking.
        filter: The filter combination through which the frames were taken, spelled as the
            simulator's camera entry spells it.  The curve's wavelength is the effective
            wavelength of this filter on the first camera
            (:func:`~spindoctor.sim.instruments.passbands.minnaert_curve_wavelength_nm`).  A
            scene through that filter on any camera listed by the curve takes the curve
            alone.  None for a curve that states ``wavelength_nm``.
        wavelength_nm: The wavelength of the passband through which the frames were taken,
            in nm, for frames taken through a filter not modeled by the simulator.
            None for a curve that states ``filter``.  A curve states exactly one of the two.
            A scene takes the curves of its filter's kind whose wavelengths bracket its
            filter's, interpolated linearly in wavelength.
        default: Whether a scene whose camera or filter has no effective wavelength takes
            this curve.  One curve of a row sets it, and that curve is a continuum curve.
        methane_band: Whether the frames were taken through a filter that passes a methane
            absorption band.  A scene through a methane-band filter takes the body's
            methane-band curves, or its continuum curves when it has none, and any other
            scene takes continuum curves.  False by default, for a continuum curve.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    minnaert_k: Positive
    bins: tuple[AlbedoMinnaertBin, ...]
    measured_phase_min_deg: Annotated[Float, Ge(0.0), Le(180.0)]
    measured_phase_max_deg: Annotated[Float, Ge(0.0), Le(180.0)]
    band: Str
    cameras: tuple[Str, ...]
    source: Str
    filter: Str | None = None
    wavelength_nm: Positive | None = None
    default: Bool = False
    methane_band: Bool = False

    def __post_init__(self) -> None:
        """Refuse a curve without exactly one of filter and wavelength_nm, and bad bins.

        A curve that states its filter and whose camera list is empty is refused too.  Bins
        are bad when they are empty, overlap, or leave the measured range outside them.
        """
        if self.filter is not None and self.wavelength_nm is not None:
            raise RuleError(
                'a Minnaert curve states either its filter or its wavelength_nm, and this one '
                'states both',
                at=('wavelength_nm',),
                reads=(('filter',), ('wavelength_nm',)),
            )
        if self.filter is None and self.wavelength_nm is None:
            raise RuleError(
                'a Minnaert curve states its filter, or its wavelength_nm for a filter that '
                'the simulator does not model',
                at=('filter',),
                reads=(('filter',), ('wavelength_nm',)),
            )
        if self.filter is not None and len(self.cameras) == 0:
            raise RuleError(
                'a Minnaert curve that states its filter lists at least one camera, whose '
                'passband places the curve in wavelength',
                at=('cameras',),
                reads=(('filter',), ('cameras',)),
            )
        if not self.bins:
            raise RuleError('the curve needs at least one phase bin', at=('bins',))
        for index, item in enumerate(self.bins):
            if item.phase_min_deg >= item.phase_max_deg:
                raise RuleError(
                    f"the bin's lower edge ({item.phase_min_deg} deg) must be below its upper "
                    f'edge ({item.phase_max_deg} deg)',
                    at=('bins', index),
                )
            if index > 0 and item.phase_min_deg < self.bins[index - 1].phase_max_deg:
                raise RuleError(
                    f'the bin starting at {item.phase_min_deg} deg overlaps the bin before it',
                    at=('bins', index),
                )
        if self.measured_phase_min_deg > self.measured_phase_max_deg:
            raise RuleError(
                f'the smallest measured phase ({self.measured_phase_min_deg} deg) must not exceed '
                f'the largest ({self.measured_phase_max_deg} deg)',
                at=('measured_phase_min_deg',),
                reads=(('measured_phase_min_deg',), ('measured_phase_max_deg',)),
            )
        first, last = self.bins[0], self.bins[-1]
        if not first.phase_min_deg <= self.measured_phase_min_deg < first.phase_max_deg:
            raise RuleError(
                f'the smallest measured phase ({self.measured_phase_min_deg} deg) must lie in '
                'the first bin',
                at=('measured_phase_min_deg',),
                reads=(('measured_phase_min_deg',), ('bins',)),
            )
        if not last.phase_min_deg < self.measured_phase_max_deg <= last.phase_max_deg:
            raise RuleError(
                f'the largest measured phase ({self.measured_phase_max_deg} deg) must lie in '
                'the last bin',
                at=('measured_phase_max_deg',),
                reads=(('measured_phase_max_deg',), ('bins',)),
            )


@dataclass(frozen=True)
class BodyAlbedoEntry:
    """One body's entry in the albedo table: a published value and where it came from.

    Parameters:
        quantity: What the published value is, ``geometric_albedo`` (the disc-integrated
            brightness at zero phase relative to a Lambert disc of the same cross section)
            or ``normal_albedo`` (the surface's I/F lit and viewed head-on at zero phase).
        value: The published value.
        band: The filter or band the value was measured in, as the source calls it.
        source: The citation: authors, year, journal, and the table or passage the value
            was read from.
        wavelength_nm: The wavelength the source gives for the band, in nm.  A key left out
            is read as None, for a source that does not state a wavelength.
        phase_curve: The body's published phase curve, or None for a body that has none.
            A simulated body with a curve takes its disc-integrated brightness at the
            scene's phase from it.
        minnaert_curves: The body's measured Minnaert laws, one for each passband, or None
            for a body that has none.  A simulated body takes the curves of its filter's kind
            (continuum or methane band) whose wavelengths bracket the scene's,
            interpolated linearly in wavelength.  A body that leaves its law out takes the
            Minnaert law, and one that leaves its exponent out takes the interpolated
            exponent.  A body that leaves its normal albedo out takes the interpolated
            coefficient at the scene's phase.
            A row carries a phase curve or Minnaert curves, not both.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    quantity: AlbedoQuantity
    value: Positive
    band: Str
    source: Str
    wavelength_nm: Positive | None = None
    phase_curve: AlbedoPhaseCurve | None = None
    minnaert_curves: tuple[AlbedoMinnaertCurve, ...] | None = None

    def __post_init__(self) -> None:
        """Refuse a row that carries both curve kinds or whose Minnaert curves are ill-formed."""
        curves = self.minnaert_curves
        if curves is None:
            return
        if self.phase_curve is not None:
            raise RuleError(
                'a row carries a phase curve or Minnaert curves, not both',
                at=('minnaert_curves',),
                reads=(('phase_curve',), ('minnaert_curves',)),
            )
        if sum(curve.default for curve in curves) != 1:
            raise RuleError(
                'exactly one Minnaert curve of a row sets default: true',
                at=('minnaert_curves',),
            )
        if any(curve.default and curve.methane_band for curve in curves):
            raise RuleError(
                'the default Minnaert curve of a row is a continuum curve',
                at=('minnaert_curves',),
            )
        # A scene through a curve's filter on a camera listed by the curve takes that curve
        # alone, so no two curves of a row may list the same camera and filter.
        passbands = [
            passband
            for curve in curves
            for passband in (
                [curve.wavelength_nm]
                if curve.filter is None
                else [(camera, curve.filter) for camera in curve.cameras]
            )
        ]
        if len(set(passbands)) != len(passbands):
            raise RuleError(
                'two Minnaert curves of a row list the same camera and filter, or state the '
                'same wavelength_nm',
                at=('minnaert_curves',),
            )


@dataclass(frozen=True)
class BodyShapeEntry:
    """One body's entry in the body-shape table; a key left out uses the next tier.

    Parameters:
        radii_km: The body's triaxial ellipsoid, ``[a, b, c]`` in km.  The navigator
            takes its radii from SPICE; the calibration tooling reads these.
        ellipsoid_rms_residual_km: The RMS deviation, in km, of the body's limb from the
            best-fit ellipsoid.
        ellipsoid_rms_residual_basis: How ``ellipsoid_rms_residual_km`` was obtained, read
            by the simulator; no navigator code reads it.  ``limb_fit`` is a published
            limb-fit residual whose method is stated.  ``iau_table`` is the "RMS deviation
            from ellipsoid" column of the IAU WGCCRE report, which does not say how each
            value was measured.  ``estimate`` is a stated order-of-magnitude estimate.
        crater_scale_km: The characteristic limb relief, in km, from craters and
            topography beyond the ellipsoid.
        albedo_variation: The fractional brightness variation across the disc.
        spice_orbital_residual_km: The SPK ephemeris uncertainty, in km, projected to the
            limb plane.
        min_blob_diameter_px: The predicted disc diameter, in pixels, below which a blob
            is preferred over an unresolved limb.
        shape_class_hint: The body's coarse shape class.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    radii_km: tuple[Positive, Positive, Positive] | None = None
    ellipsoid_rms_residual_km: NonNeg | None = None
    ellipsoid_rms_residual_basis: ResidualBasis | None = None
    crater_scale_km: NonNeg | None = None
    albedo_variation: Unit | None = None
    spice_orbital_residual_km: NonNeg | None = None
    min_blob_diameter_px: Positive | None = None
    shape_class_hint: ShapeClass | None = None


def _check_annulus(annulus: AnnulusKm, *, at: tuple[str | int, ...]) -> None:
    """Refuse an annulus whose inner radius is not below its outer radius.

    Parameters:
        annulus: The annulus, ``(inner_km, outer_km)``.
        at: The annulus's key path, relative to the type that checks it.

    Raises:
        RuleError: If the inner radius is at or above the outer radius.
    """
    inner_km, outer_km = annulus
    if inner_km >= outer_km:
        raise RuleError(
            f'the inner radius ({inner_km} km) must be below the outer radius ({outer_km} km)',
            at=at,
        )


@dataclass(frozen=True)
class BodiesSection:
    """The ``bodies`` section: how a body is rendered, gated, and labeled.

    Parameters:
        min_bounding_box_area: The least area, in pixels, of a body's bounding box for
            the body to be resolved; its square root is the least resolved diameter.
        oversample_edge_limit: The rendered size, in pixels, that the oversampled body
            model may reach along each axis.
        oversample_maximum: The largest oversampling factor along each axis.
        blob_max_overflow_fraction: The largest share of a body's silhouette that may
            fall outside the sensor for the body to emit a blob.
        albedo: The published albedo of each body, keyed by SPICE name in upper case.
            The body model of a body left out is not scaled.
        use_lambert: Whether the body model is shaded by Lambert's law.
        use_albedo: Whether the body model is scaled by the body's geometric albedo, taken
            from ``albedo``.
        label_mask_enlarge: The distance, in pixels, around a body that a label of
            another feature avoids.
        label_limb_color: The color of the body outline in the overlay.
        label_font: The font file of a body's label.
        label_font_size: The size of a body's label, in points.
        label_font_color: The color of a body's label.
        label_horiz_gap: The gap, in pixels, between the limb and a label to its left
            or right.
        label_vert_gap: The gap, in pixels, between the limb and a label above or
            below it.
        label_scan_v: The least number of rows the label placement scans from the
            body's center.
        label_grid_v: The row spacing, in pixels, of the grid a label falls back to.
        label_grid_u: The column spacing, in pixels, of the same grid.
        outline_thicken: The half-width, in pixels, the body outline is thickened by.
        shape: The body-shape table, one entry per body, keyed by SPICE name in upper
            case.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    min_bounding_box_area: NonNegInt
    oversample_edge_limit: PositiveInt
    oversample_maximum: PositiveInt
    blob_max_overflow_fraction: Unit
    albedo: dict[Str, BodyAlbedoEntry]
    use_lambert: Bool
    use_albedo: Bool
    label_mask_enlarge: PositiveInt
    label_limb_color: Rgb
    label_font: Str
    label_font_size: PositiveInt
    label_font_color: Rgb
    label_horiz_gap: NonNegInt
    label_vert_gap: NonNegInt
    label_scan_v: PositiveInt
    label_grid_v: PositiveInt
    label_grid_u: PositiveInt
    outline_thicken: NonNegInt
    shape: dict[Str, BodyShapeEntry]


@dataclass(frozen=True)
class StarsSection:
    """The ``stars`` section: the catalogs, their reduction, and the conflict rules.

    Parameters:
        catalogs: The catalogs read, most precise first.
        body_conflict_margin: The slop, in pixels, around a star when testing it
            against a body.
        default_star_class: The spectral class given to a star whose catalog entry has
            none.
        stellar_aberration: Whether star positions are corrected for stellar
            aberration.
        proper_motion: Whether star positions are moved by their proper motion.
        max_stars: The most stars the reduction keeps.
        label_font: The font file of a star's label.
        label_font_size: The size of a star's label, in points.
        label_font_color: The color of a star's label.
        label_star_color: The color of the box drawn around a star.
        duplicate_ra_dec_threshold_arcsec: The separation, in arcseconds, below which
            two catalog entries are one star.
        duplicate_vmag_threshold: The magnitude difference below which two entries
            that close are one star.
        overlapping_vmag_threshold: The magnitude difference below which two stars
            that overlap in the image are both dropped.
        max_smear: The smear length, in pixels, above which a star is dropped.
        min_predicted_snr: The effective SNR at which the ``predicted_snr`` entry of a
            star's reliability breakdown reaches 1.0; 0 uses the built-in scale.  The
            entry is reported only and changes no reliability.
        ring_occlusion_enabled: Whether a star behind an opaque ring is marked hidden.
        ring_occlusion_min_opaque_fraction: The least share of a star's conflict
            window over opaque ring for the star to be hidden.
        ring_occlusion_radii_km: Each planet's opaque annuli, keyed by the planet's SPICE
            name, which must be in the ``planets`` section.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    catalogs: tuple[StarCatalog, ...]
    body_conflict_margin: NonNeg
    default_star_class: Str
    stellar_aberration: Bool
    proper_motion: Bool
    max_stars: PositiveInt
    label_font: Str
    label_font_size: PositiveInt
    label_font_color: Rgb
    label_star_color: Rgb
    duplicate_ra_dec_threshold_arcsec: NonNeg
    duplicate_vmag_threshold: NonNeg
    overlapping_vmag_threshold: NonNeg
    max_smear: Positive
    min_predicted_snr: NonNeg
    ring_occlusion_enabled: Bool
    ring_occlusion_min_opaque_fraction: Unit
    ring_occlusion_radii_km: dict[Str, tuple[AnnulusKm, ...]]

    def __post_init__(self) -> None:
        """Refuse an opaque annulus whose inner radius is not below its outer one."""
        for planet, annuli in self.ring_occlusion_radii_km.items():
            for index, annulus in enumerate(annuli):
                _check_annulus(annulus, at=('ring_occlusion_radii_km', planet, index))


@dataclass(frozen=True)
class TitanNavigation:
    """The ``sky.titan.navigation`` block: the haze feature's gates and the fit's tunables.

    Parameters:
        min_envelope_diameter_px: The envelope diameter, in pixels, below which the
            feature's reliability is 0.
        max_occluded_fraction: The share of the envelope disc hidden by other bodies or
            rings above which the feature's reliability is 0.
        ring_occlusion_radii_km: The annulus of opaque ring that hides the haze,
            ``[inner_km, outer_km]``.
        axis_min_offset_px: The least distance, in pixels, between the disc center and
            the sub-solar point for the symmetry axis to be defined.
        backplane_max_samples: The most samples the symmetry axis's backplane is
            evaluated over; a larger box is strided.  Zero or below sets no bound.
        recenter_threshold_px: The offset, in pixels, above which the fit is run again
            about the moved center.
        star_mask_vmag_limit: The magnitude below which a star is masked out of the
            fit.
        star_mask_radius_px: The radius, in pixels, of a masked star.
        reliability_diameter_midpoint_px: The envelope diameter, in pixels, at which
            the reliability sigmoid is half way.
        reliability_diameter_scale_px: The sigmoid's width, in pixels.
        surface_window_filters: The filters that see through the haze to the surface.
        high_phase_deg: The phase angle, in degrees, at or above which the feature is
            marked high phase.
        symmetry: The cross-track symmetry fit's tunables.
        arc: The along-track limb arc fit's tunables.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    min_envelope_diameter_px: NonNeg
    max_occluded_fraction: Unit
    ring_occlusion_radii_km: AnnulusKm
    axis_min_offset_px: NonNeg
    backplane_max_samples: Int
    recenter_threshold_px: NonNeg
    star_mask_vmag_limit: Float
    star_mask_radius_px: NonNeg
    reliability_diameter_midpoint_px: NonNeg
    reliability_diameter_scale_px: Positive
    surface_window_filters: tuple[Str, ...]
    high_phase_deg: Annotated[NonNeg, Le(180)]
    symmetry: SymmetryFitParams
    arc: ArcFitParams

    def __post_init__(self) -> None:
        """Refuse an opaque annulus whose inner radius is not below its outer one."""
        _check_annulus(self.ring_occlusion_radii_km, at=('ring_occlusion_radii_km',))


@dataclass(frozen=True)
class TitanAnnotation:
    """The ``sky.titan.annotation`` block: how the haze feature is drawn in the overlay.

    Parameters:
        gated_dot_spacing: The sample spacing that dots the curves of a feature below
            its reliability gate.
        center_marker_half_px: The half-length, in pixels, of the cross at the disc
            center.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    gated_dot_spacing: PositiveInt
    center_marker_half_px: Positive


@dataclass(frozen=True)
class TitanSection:
    """The ``titan`` section: the haze envelope and how it is navigated and drawn.

    Parameters:
        atmosphere_height: The height, in km, of the haze envelope above the solid
            radius.
        navigation: The feature's gates and the fit's tunables.
        annotation: How the feature is drawn.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    atmosphere_height: Positive
    navigation: TitanNavigation
    annotation: TitanAnnotation


@dataclass(frozen=True)
class RingAnnulusEmission:
    """When the ring model emits one annulus in place of the edges it would trace.

    Parameters:
        max_radial_px: The radial extent, in pixels, below which an edge is too narrow
            to trace and the annulus is emitted.
        kmpp_threshold: The radial resolution, in km per pixel, at or above which the
            whole ring system is emitted as the annulus.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    max_radial_px: Positive
    kmpp_threshold: Positive


@dataclass(frozen=True)
class RingAnnulusEmissionOverride:
    """One planet's settings in place of the default; a key left out keeps the default.

    Parameters:
        max_radial_px: The planet's ``max_radial_px``, or None for the default's.
        kmpp_threshold: The planet's ``kmpp_threshold``, or None for the default's.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    max_radial_px: Positive | None = None
    kmpp_threshold: Positive | None = None


@dataclass(frozen=True)
class RingAnnulusEmissionTable:
    """The ``navigation.feature_emission.ring_annulus`` block: the default and each planet's.

    Parameters:
        default: The settings of a planet with no entry, and of each key an entry
            leaves out.
        planets: Each planet's settings, keyed by the planet's SPICE name, which must be
            in the ``planets`` section.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    default: RingAnnulusEmission
    planets: dict[Str, RingAnnulusEmissionOverride]

    def for_planet(self, planet: str) -> RingAnnulusEmission:
        """Return the settings that apply to one planet.

        Parameters:
            planet: The planet's SPICE name, such as ``'SATURN'``.

        Returns:
            The planet's entry, with each key it leaves out taken from the default.
        """
        entry = self.planets.get(planet)
        if entry is None:
            return self.default
        return RingAnnulusEmission(
            max_radial_px=(
                self.default.max_radial_px if entry.max_radial_px is None else entry.max_radial_px
            ),
            kmpp_threshold=(
                self.default.kmpp_threshold
                if entry.kmpp_threshold is None
                else entry.kmpp_threshold
            ),
        )


@dataclass(frozen=True)
class FeatureEmissionSection:
    """The ``feature_emission`` section: which features the ring model emits.

    Parameters:
        ring_annulus: When the ring model emits one annulus in place of edges.
    """

    __pydantic_config__ = SCHEMA_CONFIG

    ring_annulus: RingAnnulusEmissionTable
