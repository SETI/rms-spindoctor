Simulator scene catalog
=======================

Each YAML here is a synthetic frame the navigator can be run against, laid out
as:

    sim_scenes/<scene_class>/<scene_name>.yaml

The directory is the registry: <scene_class> is the immediate parent directory
and must be one of the declared classes; <scene_name> must equal the filename
stem.  The schema is defined and validated by src/spindoctor/sim/scene/; the
structural invariants are enforced by tests/integration/test_sim_scenes.py.

The fields are the flat runtime sim_params names the renderer consumes, so a
validated scene file is the sim_params dict directly (load_sim_scene returns it
unchanged; schema_version and scene_name are metadata the renderer ignores).
Every render validates its scene, the scene editor's live preview included, so
a scene built as a Python dict or in the editor meets the same rules as a file.

This mirrors the operator-curated image library (images/README.txt) but the
scenes are generated on demand by the simulator, so they augment -- never
replace -- the real-data calibration target.

Scene classes
-------------

  phase_sweep_regular_body    - an ellipsoid body at varying phase angle
  phase_sweep_irregular_body  - a mesh (irregular) body at varying phase angle
  noise_sweep                 - a fixed scene at varying read-noise level
  smear_sweep                 - varying star smear
  range_sweep                 - a body at varying apparent size / distance
  multi_body_geometry         - controlled multi-body arrangements, among
                                them a predicted moon beside a bright moon
                                the navigator is not told about
  algorithmic_invariants      - clean planted-offset scenes for unit recovery
  regression                  - pinned scenes reproducing fixed defects
  artifact_sweep              - planted-offset scenes under modest structured
                                telemetry loss (missing / truncated lines), in
                                uniform and adversarial placement variants; the
                                navigator must still recover the offset
  star_confounder             - one/two/three navigable stars in fields of
                                non-navigable confounders (the 1/2/3-star lock
                                regimes), plus a saturated-star and a double-star
                                scene, and a star field beside a moon under
                                a pixel across that the navigator is not told
                                about; the navigator recovers the offset within a
                                tolerance that absorbs any centroid bias
  ring_system                 - optical-depth ring systems exercising the
                                perturbed-orbit and clutter machinery: a
                                satellite edge wave, an m = 2 forced ringlet,
                                seeded spokes, an embedded moonlet/propeller
                                with a non-navigable gap, and a planted
                                per-feature orbit error; each carries an
                                ``expected`` block pinned to its measured
                                outcome
  expected_fail               - scenes whose correct outcome is failure / low
                                confidence, never a confident wrong offset (every
                                star scattered off catalog, or a lone star drowned
                                in clutter); each carries an ``expected`` block
                                asserted by the sim expected-outcome machinery
  full_frame_cameras          - realistic frames from every cataloged flight
                                camera, each at the camera's real frame size,
                                with its detector chain on, a realistic
                                exposure, a pointing error the size real frames
                                carry, and the camera's measured twist (or,
                                where none is measured, a placeholder its
                                instrument chapter states) with roll fitting
                                off as the cameras ship;
                                its own test module navigates each scene once
                                and applies all of its checks
  mixed_content               - two kinds of navigable content on one realistic
                                frame, whose answers the navigator has to
                                reconcile.  The scenes show stars with a body
                                whose predicted position is wrong, stars with a
                                crescent, a moon in front of a ring sheet, a
                                distant Saturn with its rings, Saturn's shadow
                                across its rings, and Saturn's sunlit limb
                                beside its rings at close range.
                                Each uses its camera's real frame size
                                or a real binned readout, its detector chain, a
                                pointing error as large as those of real
                                frames, and the camera's measured twist with
                                roll fitting off.  test_sim_mixed_content.py
                                navigates each scene once and applies all of
                                its checks
  dense_rings                 - Saturn's main rings at real scale on full-size
                                narrow-angle frames: the cataloged edges at
                                their measured radii, the navigator told only
                                about those, and structure it doesn't know
                                about drawn beside them (a radial profile
                                measured on a navigated frame, the F ring and
                                the Encke gap ringlet, a ringlet drawn
                                eccentric while the navigator's orbit is
                                circular, a ring sheet that saturates the
                                detector), one scene at a ring opening of 2.5
                                degrees; each scene's comments say where its
                                radii come from; its own test module
                                navigates each scene once and applies all of
                                its checks
  mixed_defects               - realistic full-size frames, each carrying its
                                camera's detector chain together with several
                                downlink and readout defects at once, in a
                                combination real frames of that camera carry;
                                its own test module navigates each scene once
                                and applies all of its checks
  camera_roll                 - full-size frames that plant a camera roll of
                                a degree or so with roll fitting on, the
                                content 300 px or more from the boresight so
                                that an offset stated about the wrong point
                                misses by several pixels: a lit limb and a
                                terminator, a ring with edges in two
                                directions, a body disc, a sparse star field,
                                and stars with a small body whose technique
                                does not measure the roll; its own test module
                                navigates each scene once and checks each
                                technique's answer in that full run
  large_bodies                - one moon hundreds of pixels across on a
                                full-size NAC frame, drawn at the size,
                                position, and lighting of an image library
                                frame.  The four scenes show a moon that
                                fills most of the frame with its lit limb
                                inside, one that runs off the frame's edge,
                                one with less than a third of its disc in
                                view, and a crescent whose terminator takes up
                                most of its outline.  Its own test module
                                navigates each scene once and applies all of
                                its checks

Image library coverage
----------------------

The image library (tests/integration/image_library/images/) groups its real
frames, each with operator-verified pointing, into classes by content.  Each
class below lists the validation scenes that show the same kind of content,
and the content of the class missing from every scene.  A scene can replace a
library frame only after two more pieces of work.  The first is twins (#918).
The large_bodies scenes and saturn_limb_rings_nac copy a few numbers from a
real frame: a body's center, range, and lighting.  A twin is rendered from the
real observation itself, its label and SPICE geometry, with the frame's pole
orientations, ring plane, and star field, and is navigated through the
camera's own observation class as a real frame is.  The second is a measurement showing that a scene's error predicts
the matching real frame's error (#903).  Every class waits on both.

  star_dominated (22 frames: Cassini NAC and WAC, LORRI, Voyager NA and WA)
      the full_frame_cameras star field of every camera, each at the
      magnitudes and exposure of a library frame; the star_confounder
      scenes; roll_sparse_stars
  stars_plus_body (10: Cassini NAC and WAC, Voyager WA)
      stars_body_ephemeris_error, crescent_stars, roll_stars_blob,
      coiss_nac_stars_moon_lost_lines, and unresolved_moon_in_star_field;
      lacking a Voyager scene of stars beside a body
  two_bright_stars_no_body (2: Cassini NAC)
      lock_pair
  body_full_fov (4: Cassini NAC and WAC)
      enceladus_full_fov; coiss_calib_nac_disc and coiss_wac_disc draw
      smaller discs; lacking a WAC moon as wide as most of the frame
  body_partial_overflow (12: Cassini NAC, Voyager NA and WA)
      rhea_overflows_frame; lacking a Voyager scene of a body that runs off
      the frame
  body_mostly_offscreen (1: Cassini NAC)
      tethys_mostly_offscreen.  The real frame fails because the limb fit
      locks onto crater rims inside the limb.  The simulated moon has a
      smooth surface, so the navigator succeeds on the scene.
  high_phase_terminator (3: Cassini NAC)
      enceladus_crescent_high_phase and crescent_stars
  body_irregular (8: Cassini NAC)
      planted_offset_irregular, planted_offset_limb_mesh, and
      planted_offset_blob_mesh_crescent, on small frames without the
      detector chain; lacking a full-size frame of an irregular moon
  multi_body (3: Cassini NAC)
      two_moons, unknown_moon_beside_body, the mutual_event scenes, and
      roll_limb_terminator
  ring_only_curved (2) and ring_only_flat (3), all Cassini NAC
      the ring_system and dense_rings scenes, roll_ring_edges,
      planted_offset_ring, and planted_rank1_ring_flat
  ring_plus_body (11: Cassini NAC; ten moons beside ring edges, one Saturn)
      moon_over_ring_sheet, saturn_rings_wac, saturn_ring_shadow_wac,
      saturn_limb_rings_nac, and vgiss_1_wac_saturn
  scattered_light (4: Galileo, Voyager WA)
      gossi_star_field and gossi_disc, at pointing errors as large as these
      frames' errors; lacking a scene that draws their stray-light gradient
  negative_cases (7: Galileo, Cassini NAC)
      overwhelming_clutter and wrong_catalog, on small Cassini NAC frames;
      lacking a Galileo scene
  faint_stars, one_bright_star_no_body, and below_resolution_body
      the library has no frames in these classes

Pixel convention
----------------

Every position that places something in a scene is a PIXEL CORNER: a star's
v / u, a body's center_v / center_u, and the ring system's geometry center_v /
center_u.  Integer N is the boundary between pixel N-1 and pixel N, so the
center of pixel N is N + 0.5 and the center of a size_v by size_u frame is
(size_v / 2, size_u / 2).  This is the oops uv convention, the one the FOV,
backplane, and star-record code underneath already use, so a position written
here is the same number those read.

Displacements carry no origin convention and need no such care: offset_v /
offset_u, star_smear, catalog_error_v / catalog_error_u, and a
companion's sep_px are differences between two positions.

The planted offset_rotation_deg is a roll of the camera about its boresight.
A scene describes what the camera would see unrolled, and the roll turns
EVERYTHING in the field of view by the same angle, in the same direction,
about ONE point: the boresight, which is the frame's center
(size_v / 2, size_u / 2) in that same convention after the planted offset has
moved the camera.  A positive roll turns from +v toward +u, carrying a point
at (dv, du) from the center to (cos * dv - sin * du, sin * dv + cos * du).
That is the rotation the navigator's star fit reports, so the rotation it
recovers equals the planted roll.  The planted offset_v / offset_u is the
boresight's pointing error d, so a star, body, ring system, or sky_counts
background star the scene puts at x from the frame center lands at R (x + d),
R being the roll, and the offset stays the truth for the navigator's
translation.  The offset decides which sky stars land in the frame, never
which stars are drawn.

So the roll turns star positions and body centers about the boresight, and
turns each body about its own center by the same angle: its outline
(rotation_z, or a mesh body's pose_euler_deg), the side its light comes from
(the Sun's illumination_angle), and everything drawn on it -- craters, relief, albedo
texture, bands and storms, transiting moons and their shadows, and the haze
with its clouds.  It adds to the ring system's node_deg, which turns every
ring feature with it.  It turns the stars' smear track (star_smear),
its companion's offset, and its catalog error.  It turns the motion smear in
the optics block, which is the scene drifting across the detector, and a
linear stray-light ramp, which rises toward a bright source beyond the field
of view: the rolled ramp is the unrolled one turned about the frame center,
continued along the same line where the turned frame reaches past the
unrolled one and clipped at zero there.  It turns the sky_counts background
field, which also fills the corners the turn brings into view.

Two of a body's angles run against the roll, so the roll subtracts from
them: rotation_z turns the grid the ellipsoid is sampled on, so the drawn
outline turns by minus rotation_z, and the Sun's illumination_angle is measured
from the top of the image toward +u.  A mesh body's line-of-sight pose angle, the third
entry of pose_euler_deg, runs against it too.  The roll leaves an
ellipsoid's sub_observer_lat_deg alone: turning the camera about its line of
sight never changes the point on the body below the observer.  A scene author
writes every angle for the unrolled camera and never adjusts it for the roll.

The camera's own optics stay put: the PSF, the distortion, the ghosts' shifts,
and the radial stray-light bump are optical properties of the camera.  The
two centers inside the optics block -- distortion.center_v / center_u and
stray_light.center_v / center_u -- are pixel corners too.  Each sets where a
whole-frame field is centered rather than where an object sits, and the same
number written in either block means one point.  They render where the scene
wrote them whatever the roll.

Fields
------

A scene either sets a key or leaves it out to take its default.  A key set to
null fails validation anywhere in a scene: at the top level, inside a block or
a mapping in a list, and as a list entry.  The message gives the key's full
path, such as bodies[1].nav_override.semi_a_km, and says to leave the key
out.

  schema_version   (int, required)   must be 2
  scene_name       (str, required)   must equal the filename stem
  instrument       (str, required)   a sim instrument (coiss_nac, coiss_wac,
                                     coiss_calib_nac, coiss_calib_wac, gossi,
                                     nhlorri, vgiss_1_nac, vgiss_1_wac,
                                     vgiss_2_nac, vgiss_2_wac) or 'generic'
  size_v, size_u   (int, required)   image height/width in pixels
  random_seed      (int, required)   scene seed (drives all sim randomness)
  exposure_sec     (float, opt)      exposure seconds (default 1.0)
  offset_v, offset_u (float, opt)    planted pointing offset (px) the navigator
                                     must recover (default 0.0)
  offset_rotation_deg (float, opt)   planted boresight roll (deg, default 0.0)
  closest_planet   (str, optional)   ring-model planet (default SATURN)
  time, ring_epoch (float|str, opt)  TDB seconds, or a UTC ISO date-time string, for ring
                                     calculations and the Sun distance
  bodies           (list, optional)  per-body params (see below)
  sun              (mapping, opt)    the Sun's direction (illumination_angle,
                                     phase_angle), which lights every body
                                     and the ring system, and its distance
                                     (distance_au, or distance_body), which scales
                                     the surface radiance of a camera whose filter
                                     table states a reference Sun distance
  ring_system      (mapping, opt)    the optical-depth ring system: a shared
                                     geometry block (center_v/u, opening_deg_obs,
                                     node_deg), range_km (required: the
                                     distance that turns every ring length in
                                     km into pixels, and the per-pixel depth
                                     ordering against bodies; the system is
                                     drawn in perspective from that distance)
                                     and planet (the body
                                     the rings circle, which casts and receives
                                     shadows),
                                     a features list, and truth-side azimuthal
                                     (modulation / spokes) and moonlets
                                     blocks.  Each feature carries kind (ringlet
                                     | gap | edge | ramp | wave | envelope), tau, the
                                     kind-specific shape keys (width_km, side,
                                     wavelength_km, density_wave_damping_km,
                                     fwhm_km, profile),
                                     navigable (false by default: non-navigable
                                     features render as
                                     confounders the navigator never learns; an
                                     envelope renders but never gives the
                                     navigator a prediction, navigable or not), a
                                     catalog orbit (a_km, ae_km, long_peri_deg,
                                     rate_peri_deg_per_day, radial modes,
                                     inclination modes, edge_wave), an
                                     outer_orbit for a band, an idealized
                                     declared_orbit_sigma, and truth-side
                                     orbit_error / albedo / phase_g -- the
                                     planted ephemeris error displaces only the
                                     RENDERED feature; the navigator predicts
                                     from the catalog orbit.  See "Ring system
                                     keys" below for every key's unit
  stars            (list, optional)  explicit star dicts (name, v, u, vmag,
                                     navigable, catalog_error_v/u, companion,
                                     delta_mag, ...).  navigable=false renders the
                                     star as a confounder the navigator never
                                     learns (dropped from nav_params); the
                                     catalog_error, companion (sep_px/delta_mag/
                                     angle_deg), and delta_mag keys displace or
                                     rebrighten the RENDERED star off its catalog
                                     values -- image-side truth the navigator does
                                     not see
  star_catalog_scatter_px (float, opt) scene-level per-star position-scatter sigma
                                     (px): every rendered star is displaced by a
                                     seeded Gaussian draw of this sigma, added to
                                     any explicit per-star catalog_error
  sky_counts       (mapping, opt)    background-sky star field: a (intercept),
                                     b (slope) of log10 N(<m) = a + b*m per
                                     square degree, density_factor multiplier,
                                     diffuse_e_per_px flat floor,
                                     galactic_latitude_deg (0-90) in place of
                                     a and b (it cannot be combined with
                                     either a or b)
  expected         (mapping, opt)    the scene's expected navigation outcome
                                     (status success|failed|conflicted,
                                     optional confidence_tier, left out to
                                     check the status alone, optional
                                     status_reason); read only by the sim
                                     expected-outcome test machinery -- fed to
                                     neither the renderer nor the navigator
  noise            (mapping, opt)    poisson, read_noise_dn,
                                     cosmic_ray_events_per_pixel_per_sec (expected
                                     events per pixel per second of exposure),
                                     cosmic_ray_readout_dwell_sec,
                                     cosmic_ray_amplitude_e, cosmic_ray_spread_px,
                                     dark_current_e_per_sec,
                                     calibration_column_residual_e,
                                     calibration_pixel_residual_e,
                                     vidicon {read_noise_line_dn,
                                     read_noise_pixel_dn}; unknown keys fail
                                     validation.  Detector defects (banding, hot
                                     pixels, readout dark, bias structure, bloom, ...)
                                     are artifact modes, below
  oversample       (int, opt)        radiance oversampling factor (default 4 when a PSF
                                     is active, else 1)
  optics           (mapping, opt)    whole-scene optical effects: psf (sigma_v, sigma_u,
                                     w, r0, n; or match_navigator, preserved as authored
                                     and resolved by the renderer), smear (list of
                                     dv_px/du_px/object_class), distortion (k1, k2,
                                     center_v, center_u, nonradial_rms_px), ghosts (list
                                     of dv_px/du_px/amplitude/defocus_sigma), stray_light
                                     (amplitude, direction_deg, center_v, center_u,
                                     model linear|radial)
  detector         (mapping, opt)    detector-chain override: gain_state (must be
                                     cataloged for the instrument), binning (a
                                     cataloged readout mode; each frame pixel sums
                                     a b-by-b native block), detector_model
                                     (ccd | vidicon), bias_dn, saturation_dn (the
                                     image's ADC ceiling; the navigator keeps its own),
                                     full_well_dn (the well of a native pixel, in DN),
                                     signal_full_scale_frac (the fraction of the well
                                     a signal of 1.0 fills; a Voyager or
                                     Galileo camera refuses it), exposure_ref_sec
                                     (refused by a Voyager or Galileo camera),
                                     missing_data_rate (the fraction of pixels lost in
                                     the downlink), star_color_mag_per_bv (the
                                     magnitudes brighter each star renders per
                                     magnitude of B-V above 0.65; default 0),
                                     quantization
                                     (exact | 8bit | uneven_12bit | sqrt_lut | ls8b |
                                     contour_8bit), downlink_table (the table, by
                                     name, sqrt_lut decodes through; one the
                                     instrument's config lists), contour_step (the DN
                                     step contour_8bit posterizes to, 1 to 255,
                                     default 8); omitted keys track the instrument
                                     catalog
  artifacts        (mapping, opt)    instrument_defaults (bool): opt into the emulated
                                     camera's physical signal chain at catalog values
                                     (PSF, distortion residual, shot, read, and dark
                                     noise, cosmic rays) and to the artifact modes every
                                     frame of the camera shows (on a raw Cassini camera
                                     hot_pixels, banding, readout_dark, bias_structure,
                                     and bloom); the other artifact modes stay off.  A
                                     key a scene sets in one of those modes replaces
                                     the camera's value for that key alone, and an
                                     activation key of 0 turns the mode off.
                                     adversarial (bool): bias each mode's placement onto
                                     the navigation features.  Every other key is an
                                     artifact mode (missing_lines, hot_pixels, ...)
                                     whose map carries one activation key (see
                                     "Artifact activation keys" below) plus the mode's
                                     own shape parameters
  spk_error        (mapping, opt)    planted spacecraft-ephemeris parallax: dv_px, du_px,
                                     reference_range_km (needs range_km on the
                                     ring_system)
  instrument_config (mapping, opt)   per-instrument config overrides merged over
                                     the named instrument's block (star_psf_sigma,
                                     noise.*, extfov_margin_vu, ...).  Omit to inherit
                                     everything; override individual keys to pin them
                                     to the scene; choose 'generic' and override every
                                     key except data_units to fully self-specify so a
                                     later camera-config change cannot shift the
                                     scene.  The block is what the navigator believes
                                     about the camera; the detector and noise blocks
                                     set the image.  Each mapping merges key by key and
                                     any other value replaces the block's.  A
                                     source_image_filter whose kind differs from the
                                     block's replaces the whole filter, so it must set
                                     every key that kind needs; the same kind, or no
                                     kind, changes keys of the block's filter.  Each
                                     key takes the camera block's own type and range.
                                     noise takes only the keys the navigator reads
                                     (saturation_dn, marker_value, read_noise_dn,
                                     star_flux_dn_per_s_vmag0).  Only the
                                     generic camera reads the last two; a
                                     scene for any other camera leaves them
                                     out.  A scene can't set data_units here;
                                     the instrument's entry
                                     decides the frame's units.
  published_equals_truth (list, opt) truth paths (noise.read_noise_dn,
                                     optics.psf.sigma_v, ...) that instrument_config
                                     repeats on purpose.  Without it, a planted
                                     noise, detector, or PSF value that instrument_config
                                     repeats warns, because instrument_config
                                     reaches the navigator as published knowledge;
                                     a listed path whose values differ fails
                                     validation
  fit_camera_rotation (bool, opt)    force whether navigation solves a camera roll

The instrument fixes the frame's units, in one of two classes; both mark a
lost pixel with 0, as the real products do:

  coiss_nac, coiss_wac, gossi,      raw DN; the bias pedestal keeps the dark sky
  nhlorri, generic                  above the marker
  coiss_calib_nac,                  calibrated I/F, like the Cassini CALIB and
  coiss_calib_wac, vgiss_1_nac,     Voyager GEOMED products; the vgiss cameras
  vgiss_1_wac, vgiss_2_nac,         also keep a 255 DN full well
  vgiss_2_wac

An I/F frame spans roughly 0 to 1 (a vgiss_1_nac frame tops out at 1.85, a
coiss_calib_nac frame near 2.0), so a display or threshold scaled for DN shows it
as black.  The calibration inverse adds a calibrated sky residual, so no
noise-free dark sky reads exactly 0: each vgiss camera sits at 1.5 DN on the frame's own scale
(0.0035 I/F for vgiss_1_nac through CLEAR at 1 s at the 9.5 AU reference distance), above 0
as the GEOMED sky does, and a calibrated Cassini frame at 4.0e-5 I/F, the median
real CALIB sky.  Under instrument_defaults a coiss_calib_nac sky scatters around
0, more than a quarter of a disc scene's pixels slightly below it, and a vgiss
camera's sky stays above 0 on all but about 7 pixels in 100,000.  A pixel that still lands exactly on the marker moves to the
next float above it, so only planted loss puts a pixel at the marker.  The scene
editor's status bar shows each render's units, range, and marker share, counted
on the frame the navigator reads (planted offset applied), and the navigator's
verdict when it is blank, overexposed, or mostly missing data.

Every body key but range_km is optional, and a body missing from the body-shape
table also states semi_a_km and semi_b_km.  The geometry keys are what the navigator knows:

  name                 the body's label (default SIM-BODY-1 for the first
                       body, SIM-BODY-2 for the second, and so on)
  shape_model          ellipsoid (the default) or polyhedral_mesh
  center_v, center_u   the body center in image pixels, a pixel corner
                       (default the frame center)
  semi_a_km            semi-axis a in km, along the body's pole: half the
                       body's extent along v before rotation_z turns it, like
                       a radius, when sub_observer_lat_deg is 0.  A body named
                       in the body-shape table takes the table's third radius
                       when this is left out.
  semi_b_km            semi-axis b in km: half the body's extent along u
                       before rotation_z turns it (the table's first radius)
  semi_c_km            semi-axis c in km: half the body's depth toward the
                       observer when sub_observer_lat_deg is 0 (the table's
                       second radius, or else the smaller of semi_a_km and
                       semi_b_km)
  rotation_z           (ellipsoid) the in-plane rotation, in degrees
  sub_observer_lat_deg (ellipsoid) the latitude of the point on the body
                       directly below the observer, in degrees, from -90 to
                       90 (default 0, the body seen equator-on).  The north
                       pole is the end of semi-axis a that points along +v
                       before rotation_z turns it; latitudes are positive
                       toward it.  A positive value tips the north pole
                       toward the observer, who then sees the northern
                       hemisphere, as for a real Saturn frame whose
                       sub-observer latitude is positive.  The outline
                       foreshortens along the pole to
                       sqrt((a cos lat)^2 + (c sin lat)^2), and latitude
                       bands curve across the disc.
  range_km             the distance from the observer, in km; required.  A
                       nearer body is drawn in front.  The range times the
                       frame's angular pixel scale is the body's km per
                       pixel, so a body's apparent radius in pixels is
                       radius_km / (range_km * rad_per_px), and the range
                       for a wanted radius in pixels is
                       radius_km / (radius_px * rad_per_px), where rad_per_px
                       is the camera's angle per pixel times the binning, in
                       radians (1.2376 arcsec on the Cassini narrow-angle
                       camera).  A scene that wants a body at several
                       apparent sizes sweeps range_km and keeps the radii.
  mesh_lumpiness       (polyhedral_mesh) the relief amplitude, a number: the
                       non-ellipsoidal relief's RMS is mesh_lumpiness / 8 of
                       the radius (0 to 1, default 0.3).  The relief does not
                       stretch or turn the body, so the semi-axes are the
                       drawn body's best-fit ellipsoid.
  mesh_seed            (polyhedral_mesh) which irregular shape, an integer
                       (default 0)
  mesh_n_lat,          (polyhedral_mesh) the tessellation, in latitude and
  mesh_n_lon           longitude steps (default 16 / 32; the catalog's mesh
                       scenes use 64 / 128 so no facets show)
  mesh_detail_octaves  (polyhedral_mesh) the number of bands of higher
                       harmonic degrees, an integer (default 0)
  pose_euler_deg       (polyhedral_mesh) three intrinsic X, Y, Z Euler angles,
                       in degrees (default [0, 0, 0]); the navigator orients
                       the body's ellipsoid by it

The appearance keys are truth, which the navigator never sees:

  crater_fill          roughly the fraction of the disc covered by craters
                       (default 0)
  crater_min_radius,   the smallest and largest crater radius, as fractions of
  crater_max_radius    semi_a_km (default 0.05 and 0.25)
  crater_power_law_exponent
                       the exponent of the crater-radius distribution, above 1
                       (default 3)
  crater_relief_scale  the crater depth scale, a number (default 0.6)
  anti_aliasing        the limb supersampling, from 0 to 1 (default 1)
  limb_relief_rms      the limb relief's RMS as a fraction of the radius, at
                       most 0.1 (default 0, no relief)
  limb_relief_corr_deg the relief's correlation length, in degrees of surface
                       arc (default 15)
  photometric_law      lunar_lambert (the default), lambert, lommel_seeliger,
                       or minnaert.  The default blends Lommel-Seeliger and
                       Lambert by McEwen's curve in the phase angle, so above
                       about 104 deg it is Lambert.  A body takes another law
                       by stating it.  The navigator's template is Lambert, so
                       a scene that must match it states lambert, as the
                       model-mismatch floors and the sphere scenes the
                       phase, range, disc, blob, noise, and missing-lines
                       sweeps start from do (the limb sweep's base keeps the
                       default); at zero phase craters and relief slopes
                       show only under lambert
  minnaert_k           the Minnaert exponent, a number (default 0.5)
  normal_albedo        the surface's I/F when lit and viewed head-on at zero
                       phase, a positive number that multiplies the law
                       (default 1, a white surface; a haze layer's glow does
                       not take it)
  shading             (polyhedral_mesh) flat (the default) or gouraud
  opposition_surge, albedo_texture, disc_texture, transits, atmosphere, and
  pose_scatter are blocks; the developer guide's simulator chapter describes
  each of their keys.  The lengths of a body's features are in km, so they keep
  their size on the body at any range: albedo_texture.corr_km;
  transits[].moon.radius_km and transits[].shadow.radius_km;
  atmosphere.scale_height_km, atmosphere.ref_altitude_km, and
  atmosphere.detached_km; and atmosphere.cloud_blobs[].sigma_km.  A block that
  is present must state albedo_texture.corr_km, and each transit moon and shadow
  must state radius_km; a scene that leaves one out is refused.  The offsets
  and centers of those features (dv_px, du_px, center_vu) are pixels on the
  detector.

A body that is not in the body-shape table states semi_a_km and semi_b_km.  A body
that is in the table and states none of its semi-axes takes the table's radii.  A
scene that draws two bodies at scales that disagree with the table, such as two_moons
and unknown_moon_beside_body, gives each moon a name absent from the table.

A polyhedral_mesh body refuses each of sixteen keys, which the mesh renderer
would silently ignore: the ellipsoid-only appearance keys atmosphere,
photometric_law, minnaert_k, opposition_surge, albedo_texture, disc_texture,
transits, crater_fill, crater_min_radius, crater_max_radius,
crater_power_law_exponent, crater_relief_scale, and limb_roughness_rms, and
rotation_z, sub_observer_lat_deg, and sub_observer_lon_deg,
since a mesh body is turned by its pose_euler_deg instead. The same keys are refused in
a mesh body's nav_override, where a planted orientation error is stated through
nav_override.pose_euler_deg. A mesh body's
appearance keys are shading, normal_albedo, limb_relief_rms,
limb_relief_corr_deg, mesh_detail_octaves, and pose_scatter. The scene editor disables the controls
for the refused keys on a mesh body. Switching a body to polyhedral_mesh in the
editor leaves a value set for a refused key in the scene, and validation
then refuses the scene until the operator clears that value with the key's set
checkbox, in nav_override as well as on the body.

The reverse holds too: an ellipsoid body, stated or by default, refuses
shading, mesh_detail_octaves, pose_euler_deg, and pose_scatter, which the
ellipsoid renderer would silently ignore.  Switching a mesh body to ellipsoid in the
editor leaves a value set for pose_euler_deg, in nav_override as well as on the body,
in the scene in the same way, so the operator clears it with the set checkbox.

A body may also carry an optional nav_override mapping. The renderer ignores it
(it always draws the true geometry), but the navigator builds its predicted
body from the body params with nav_override overlaid -- the channel that makes
the navigation geometry diverge from the render geometry. It may set only the
idealized body keys, and each value it sets must pass the check the same key
passes on the body, so a center that isn't finite fails validation there too.
The mesh keys are not idealized: the navigator has no mesh, and predicts a
polyhedral_mesh body as the ellipsoid of its semi-axes.  pose_euler_deg is
idealized, because the navigator orients that ellipsoid by it.
The override never changes the center, so the predicted body stays at the
unshifted position the planted offset is measured from.

A body set navigable: false is drawn, and it hides what lies behind it, but
the boundary filter leaves it out of nav_params, so the navigator never
models it, like a moon missing from the navigator's body list.  The render's
truth records the flag for every body.  A body may be smaller than a pixel:
it carries the light its whole disc reflects, and below a pixel across that
light is spread by the PSF as a star's is.

The planted offset_v/offset_u is applied as the rendered offset, so a navigator
predicting the unshifted geometry must recover it.

Artifact activation keys
------------------------

Each artifact mode in the artifacts block turns on through exactly one key, and
the key's name says what the number means:

  expected_events  (float >= 0)      count modes: the expected number of events
                                     per frame, drawn Poisson.  missing_lines,
                                     partial_lines, missing_blocks, line_garble,
                                     pixel_spikes, dead_pixels, dead_columns
                                     (each capped at the lines, blocks, columns,
                                     or pixels its events land on)
  expected_events_per_sec (float >= 0)
                                     rate modes: the expected number of events
                                     per second, drawn Poisson and uncapped.
                                     bright_dark_pairs expects this times
                                     the integration time (exposure_sec plus
                                     the camera's extra integration time).
                                     radiation_transients expects this times
                                     environment_factor * (integration time
                                     + readout_dwell_sec): it collects hits
                                     during the readout dwell too
  probability      (float in [0, 1]) every other mode except hot_pixels: the
                                     per-frame probability the mode fires at
                                     all (1.0 = always).  alternating_lines,
                                     edited_frame, truncated_frame, cutout_window,
                                     truth_window, embedded_header,
                                     compression_dct, reseau_scars,
                                     despike, and the detector modes
                                     (banding, bias_structure, readout_dark,
                                     shutter_shading, bloom, frame_transfer_smear,
                                     serial_tail, beam_bend, residual_image,
                                     fixed_pattern)
  pixel_fraction   (float in [0, 1]) hot_pixels only: the fraction of detector
                                     pixels that are hot

dead_pixels and dead_columns also take count (int >= 0), a fixed number of dead
pixels or columns in place of the Poisson draw; a map may set count or
expected_events, never both. Every key defaults to 0, and a mode whose key is 0
(or whose count is 0) renders as a no-op. For example:

    artifacts:
      missing_lines: {expected_events: 3.0}
      truncated_frame: {probability: 1.0, fraction: 0.25}
      dead_pixels: {count: 10}
      hot_pixels: {pixel_fraction: 0.002}

A mode's map accepts only that mode's keys, so an unknown key fails validation.

Ring system keys
----------------

Each length and angle key in the ring_system block names its unit, apart from
geometry.center_v and center_u, which are image-pixel positions (pixel
corners).  A length ending in _km is a physical length in the ring plane, in km.  It
may run radially (a_km, width_km) or along the orbit (the edge wave's wavelength_km).
The ring system's range_km times the frame's angular pixel scale gives the km one
ring-plane pixel spans, and the renderer divides every length by it, so the same scene
at another range draws the same ring at another size in the frame.  In an orthographic
view a length projects to that many pixels along the line of nodes and is foreshortened by
sin(B) across it, so on a face-on ring (opening angle 90) it is a plain image
distance.  A perspective view scales it by the camera's distance to that point, so
the lengths vary across the frame.  A moonlet's radius_km is the radius of its disc:
the disc is drawn on the sky, so it isn't foreshortened.  A moonlet that leaves it out
draws a disc one image pixel in radius.  Every angle is in degrees and carries _deg in
its name.  Every longitude is measured in the ring plane from the ascending node.

  sun                   illumination_angle, phase_angle
  ring_system           planet, range_km (required)
  geometry              center_v, center_u (pixel corners), opening_deg_obs,
                        node_deg
  features[]            width_km, side, wavelength_km,
                        density_wave_damping_km, fwhm_km, profile
                        (the shape keys; see the
                        table below), tau, albedo, phase_g
  features[].orbit      a_km (the semimajor axis; required),
                        ae_km (the eccentricity times a_km), long_peri_deg,
                        rate_peri_deg_per_day
  orbit.modes[]         m (an integer from -90 to 90; 0 is a breathing mode),
                        amp_km, peri_deg (the longitude of one of the mode's
                        m pericenters at the ring epoch),
                        pattern_speed_deg_per_day (the rate peri_deg turns);
                        each mode takes amp_km * cos(m * (lam - peri))
                        off the ellipse's radius, or amp_km * cos(peri)
                        for m = 0, and the modes' terms add
  orbit.inclination_modes[]
                        m (an integer from 1 to 90), amp_km, node_deg,
                        pattern_speed_deg_per_day; the edge's height above
                        the plane is amp_km * sin(m * (lam - node)), drawn
                        on the image side only
  orbit.edge_wave       amp_km, wavelength_km (an arc length along the orbit),
                        edge_wave_damping_deg (at most 360/pi, about
                        114.59), lam0_deg (the launch longitude)
  orbit_error           delta_a_km, delta_ae_km, delta_long_peri_deg,
                        extra_modes, edge_wave
  orbit_error.extra_modes[]
                        m, amp_km, peri_deg,
                        pattern_speed_deg_per_day; modes drawn in addition to
                        the orbit's own, on every edge of a band
  orbit_error.edge_wave amp_km, wavelength_km, edge_wave_damping_deg (at most
                        360/pi), lam0_deg; the edge wave drawn in place of the
                        orbit's own, on every edge of a band
  shape_error           delta_tau, delta_width_km, delta_fwhm_km,
                        profile_errors; a ringlet, gap, or ramp
                        that sets a width takes delta_width (a band with an
                        outer_orbit moves that orbit), a Gaussian envelope
                        takes delta_fwhm, and a tabulated envelope takes
                        profile_errors; delta_tau is for every kind
  shape_error.profile_errors[]
                        delta_offset_km, delta_level; one
                        entry per sample of the envelope's profile, in order
  declared_orbit_sigma  sigma_a_km, sigma_ae_km, sigma_long_peri_deg
  azimuthal.modulation  amplitude, m (an integer of at least 1, default 1),
                        brightness_peak_longitude_deg (the longitude of a
                        brightness peak)
  azimuthal.spokes      count, r_inner_km, r_outer_km (radii from the planet's
                        center), contrast, width_deg
  structure             lon_start_deg, lon_end_deg (an arc, prograde from the
                        start to the end, spanning more than 0 and fewer
                        than 360 degrees), lon_taper_deg (a raised-cosine ramp at each
                        end), and the lists below; a ringlet, envelope,
                        or ramp takes all of it, a gap takes all but azimuthal,
                        and an edge or a wave takes only kinks, kink_population, and azimuthal
  structure.clumps[]    lam_deg, fwhm_deg, tau_gain (at least -1; the feature's
                        optical depth is multiplied by one plus the gain times
                        the clump's Gaussian)
  structure.kinks[]     lam_deg, fwhm_deg, amp_km; a
                        Gaussian radial displacement of the feature's edges
  structure.clump_population
                        count, fwhm_deg [low, high], tau_gain [low, high] (each
                        at least -1), lon_range_deg [start, end] (optional,
                        default the whole ring; [0, 360] is the whole ring);
                        count clumps drawn uniformly from the ranges, seeded
                        by random_seed and the feature's position, and added
                        after the listed clumps; the same feature kinds as
                        clumps
  structure.kink_population
                        count, fwhm_deg [low, high], amp_km [low, high],
                        lon_range_deg (optional); drawn
                        like clump_population and added after the listed kinks
  structure.azimuthal   the azimuthal.modulation and azimuthal.spokes blocks
                        above, applied to this feature's light alone
  moonlets[]            a_km, lam_deg, radius_km (the disc's radius), amplitude,
                        and a propeller {length_deg, width_km, contrast}

A mode's peri_deg is its own longitude, apart from mode 1's long_peri_deg.  It
turns only at its own pattern speed (rate_peri_deg_per_day precesses mode 1 only),
orbit_error.delta_long_peri_deg doesn't shift it, and
declared_orbit_sigma.sigma_long_peri_deg doesn't describe it.

A wave feature's density_wave_damping_km and an edge wave's
edge_wave_damping_deg are both the e-folding length of a damped wave's
envelope.  A wave feature's envelope decays radially, in km
outward of its launch radius.  An edge wave's envelope decays in longitude,
over degrees downstream of its launch longitude.

A scene states a ring length only in km.  A key ending in _px is not a ring key, and
the validator refuses it as an unknown key.  A band's outer_orbit takes every key of
orbit, with a larger semimajor axis.

Each kind of feature takes its own radial shape keys.  Every kind requires kind,
tau, and an orbit with orbit.a_km.  The validator rejects a shape key on a kind
that does not take it, so a stray key cannot silently author a different
feature.  A one-of key places a band's outer edge: a ringlet and a gap set
exactly one of width_km and outer_orbit, and a ramp requires width_km.  An envelope's
one-of keys choose its shape instead,
and they are not edge positions: exactly one of fwhm_km (a Gaussian's full
width at half maximum, in km) and profile.  A
profile is a list of at least two samples, each a level (zero or more; the
largest must be above zero and is scaled to tau) and one offset from the orbit,
outward positive, in offset_km.  The offsets increase from one sample to the next.
The profile is zero outside its first and last offsets:

  profile: [{offset_km: -30, level: 0}, {offset_km: 0, level: 1}, {offset_km: 30, level: 0}]

  key                      ringlet   gap       edge      ramp      wave      envelope
  width_km                 one-of    one-of    rejected  required  rejected  rejected
  outer_orbit              one-of    one-of    rejected  rejected  rejected  rejected
  side                     rejected  rejected  optional  optional  rejected  rejected
  wavelength_km            rejected  rejected  rejected  rejected  required  rejected
  density_wave_damping_km  rejected  rejected  rejected  rejected  required  rejected
  fwhm_km                  rejected  rejected  rejected  rejected  rejected  one-of
  profile                  rejected  rejected  rejected  rejected  rejected  one-of
  default side             n/a       n/a       in        out       n/a       n/a

An edge is a half-plane, not a line.  The features compose into one shared
optical-depth map, and an edge fills every radius on one side of its orbit:
side in (the default) carries its tau everywhere inward of a_km, and side out
everywhere outward.  Two edges therefore cannot bound an annulus.  An edge with
side out at 60 km and one with side in at 95 km overlap, and the would-be
annulus is only the band where tau doubles.  Author a band as a ringlet (a_km 60,
width_km 35), or carve it into a sheet with a gap.

Every mapping in the ring_system block accepts only its own keys, so an unknown
key anywhere in it fails validation.

Adding a scene
--------------

Drop a new <scene_name>.yaml under the appropriate class directory.  Run
``pytest tests/integration/test_sim_scenes.py`` to confirm it validates and
renders.
