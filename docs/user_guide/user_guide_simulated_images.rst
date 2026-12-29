================
Simulated Images
================

SpinDoctor includes an image simulator that synthesizes spacecraft frames -- stars,
planetary bodies, and rings, with a realistic detector model -- for arbitrary geometry. It
exists to **test and validate the navigation pipeline**: because a simulated frame's true
pointing offset is known by construction, it is the only kind of frame whose navigation
answer can be checked exactly. The simulator backs the algorithmic-invariant tests, the
regression baselines, and the single-variable sensitivity sweeps that verify the navigator
behaves as expected.

You do not need the simulator to navigate real spacecraft images. The simulator checks
that the navigation techniques behave as designed; it doesn't measure how accurately they
navigate real frames, and the confidence values a navigation reports are provisional,
fitted on simulated frames. A simulated frame is navigated by the same
program that navigates a real one, as described below, and a simulated scene cannot be
assembled into a PDS4 bundle.

What a simulated check measures
===============================

Recovering a simulated frame's known offset measures **reproducibility** -- how tightly
the navigation techniques converge -- rather than accuracy on real frames. On a simulated
frame the navigator predicts each body as a smooth ellipsoid, as it does on a real frame,
and predicts the stars and rings from the scene's catalog values. A scene that matches
those predictions is the navigator's own picture plus a shift and noise, and its recovery
error is a **self-consistency floor**. A body drawn as an irregular mesh is the exception,
because the navigator has no model of the mesh and predicts it as the ellipsoid of its
radii, turned to the nominal pose of the mesh. A positive pose scatter perturbs only the
drawn mesh, so the drawn pose can differ from the predicted one, and a mesh scene measures
that orientation mismatch along with the shape mismatch.
Sensitivity is reported through **model-mismatch sweeps**: recovery error measured as a
function of how far the rendered image departs from the navigator's model. Each
instrument's **realism match** compares simulated frames with real ones; a close match is
a precondition for reading any simulated number as a statement about real frames, but it
isn't enough on its own, and today simulated results stand for reproducibility, measured
mostly on the Cassini NAC.

Navigating a simulated frame
============================

A simulated scene is described by a YAML file. The frame it describes is navigated by the
same pipeline that navigates real images: pass ``sim`` as the dataset name to
``sd_offset`` (:doc:`/user_guide/user_guide_navigation_running`), and give the path to the
scene file in place of an image name.

.. code-block:: bash

   sd_offset sim /path/to/scene.yaml

More than one scene file may be named on one command line, and every other ``sd_offset``
option behaves as it does for a real dataset. The ``sim`` dataset takes scene-file paths
directly, so it has none of the holdings-based selection options -- there is no
``--volumes`` and no image-number filtering -- and it does not support PDS4 bundle
generation.

Most scene settings are optional. To use a setting's default, leave the setting out of
the file.

The twin of a real image
========================

``sd_create_sim_twin`` writes the scene file of a simulated twin for each real image you
select. It takes a dataset name and that dataset's selection arguments, as ``sd_offset``
does, and writes one file per selected image, named for the image, into the output
directory.

.. code-block:: bash

   sd_create_sim_twin coiss_saturn W1580760393 --output-dir twins

The ``real_frame`` setting of a twin's scene gives the real image that the twin copies.
The scene also states the real frame's camera, size, exposure, time, filter, and gain
state, the catalog stars in its field of view, each body on the detector, and the Sun.
When a twin is navigated, SpinDoctor
reads the real frame's camera model and pointing as it does for the real image, and
replaces the frame's pixels with the simulated picture. The navigated offset can then be
compared with the pointing error planted by the scene, which is known exactly.

``--output-dir`` sets the directory for the scene files and is required; it is created if
it does not exist. A file that exists there is replaced. ``--nav-results-root`` sets the
root of the results tree that holds the images' navigation records. With it, each image's
navigated offset becomes its twin's planted pointing error, so the twin looks like the
real image. If an image's record has no usable offset, because the image was never
navigated or its navigation failed, its twin plants a zero offset, and the run log says
why. Without the option, every twin plants a zero offset. The planted roll is always
zero. ``--config-file`` and the logging options behave as they do for ``sd_offset``.

Each star and each body is placed where its line of sight falls in the real camera, as
an ideal camera without distortion would show it, and the twin is then warped through the
real camera model when it is loaded. A star hidden behind a body or an opaque ring in the
real image is left out. Each body has the size the navigator gives it on the real image,
and it is turned and lit as it is in the real image: its pole, the face it shows, and the
direction and phase angle of the sunlight all come from the real geometry. Each body is
named, so it takes its brightness and photometric law from the albedo table, and Saturn
takes its disc law. The run log names a body that the albedo table does not list, which is
drawn with the default brightness, and an irregular moon, which is drawn as the ellipsoid
of its radii. The navigator also predicts an irregular moon as an ellipsoid, so the twin of
such a moon leaves out the error that the moon's real shape causes in navigation.

The twin of a frame that shows Saturn's main rings draws them. Their gaps, ringlets, and
edges come from the navigator's ring catalog. The optical depth and brightness of the
rings between those features come from a table derived from Voyager images of the rings'
lit and unlit sides. Each region of the main rings (the C ring, the B ring, the Cassini
Division, and the A ring) is drawn at the table's brightness times a brightness factor
measured for it on the real frame. The measurement reads only the region's pixels that
hold data and are clear of the planet, the moons, the stars, cosmic-ray hits, the
catalog's gaps and ringlets, and the region's edges. It also leaves out each pixel
saturated by the camera, and the region's faintest parts, such as the planet's shadow on
the rings. A region goes unmeasured when too few of its pixels are left, or when its
measured factor is not positive. A ring seen only in front of the planet is therefore
unmeasured. Every region goes unmeasured when the camera kept only the low bits of each
pixel's value, because a bright pixel then cannot be told from a dim one. An unmeasured
region takes the median of the factors measured for the frame's other regions, and the run
log gives the reason. When the frame has no measured region, every region takes the
table's brightness.

The twin of a close-up of Saturn draws the rings' shadow on the planet when no ring is in
view. The rings themselves lie outside the frame. They are drawn at the table's brightness
only to cast that shadow.

The twin leaves out Saturn's rings inside 74,000 km, where the table starts, and outside
the A ring. These hold most of the D ring and all of the F, G, and E rings. The twin also
leaves out the rings of Jupiter, Uranus, and Neptune. The run log has a line when the view
includes radii outside the main rings, between the inner edge of the D ring and the outer
limit of the F ring. It has another line for the rings of another planet in view.

The sunlight on each body comes from one direction for the whole frame. The twin therefore
leaves out a shadow cast by one body on another, the shadow of the planet on a moon, and
the planet's light on a moon's night side.

The scene editor
================

``sd_create_simulated_image`` is an interactive editor for scene files. It opens a window
in which a scene is assembled and rendered.

.. code-block:: bash

   sd_create_simulated_image

Give it the path of an existing scene file to open that scene on launch instead of
starting from an empty one.

.. code-block:: bash

   sd_create_simulated_image /path/to/scene.yaml

While you edit, the editor shows a fast preview. It draws the scene in a fraction of a
second, even on a full-size frame, so dragging a body or changing a value feels
immediate. It is fast because it leaves out three things that are hard to see on
screen. It draws on the detector's own pixels instead of a finer grid, it draws each
body's edge without smoothing, and it leaves out the camera's residual lens distortion.
Everything you place is still there at its own brightness: bodies, rings, and stars,
blurred by the camera's point-spread function, with the scene's noise.

About a second after your last change, the editor draws the full render in the
background. This is the same image a test or a saved frame gets. When it finishes, it
replaces the preview. If you change something while the full render is being drawn,
the editor discards that render and goes back to fast previews. The status bar says
which image is on screen: "Fast preview", "Fast preview (full render running)", or
"Full render". Judge noise, blur, and exact positions on the full render only.

A saved PNG image always comes from the full render. If you save an image while the
preview is on screen, the editor draws the full render first, which can take a few
seconds on a full-size frame, and then shows it in place of the preview.

On a Linux machine that has run heavy jobs for weeks, a full render can take much
longer than it should, because the kernel spends the time rearranging memory. If renders
are slow, ask whoever administers the machine to set the kernel's huge-page ``defrag``
setting to ``defer``, or start the program with the environment variable
``NUMPY_MADVISE_HUGEPAGE=0`` set, which needs no administrator:

.. code-block:: bash

   NUMPY_MADVISE_HUGEPAGE=0 sd_create_simulated_image /path/to/scene.yaml

The developer guide's :ref:`thp-defrag` section gives the details.

On screen, the status bar's units and verdict wait for the full render too, and so does
the saturation overlay. Until it arrives, the status bar says the verdict is pending,
and the saturation overlay says it is waiting for the full render. If the full render
fails, the preview stays on screen and the status bar says the full render failed, with
the start of the error message. Hold the pointer over that message to read all of it.
The saturation overlay then says the full render failed, and so does the verdict. A
scene that plants an offset is the exception: its verdict comes from a render of its
own.

``--full-render-delay SECONDS`` sets how long the editor waits after your last change
before it starts the full render. The default is 1 second.

.. code-block:: bash

   sd_create_simulated_image --full-render-delay 2.5 /path/to/scene.yaml

If a scene has a ``real_frame`` setting, as the twin of a real image does, the "Real
frame" box beside the display options shows the real image together with the simulated
one. The slider next to the box sets the mix, from all simulated to all real. Each image is
stretched on its own, since the two need not be in the same units.

The first time you turn the box on, the editor reads the real image, which can take
several seconds. It keeps the image until you close the editor. If the image cannot be
read, or if the scene's camera, frame size, or binning differs from the real image's, the
status bar says why and the real image is not shown.

The editor normally draws each object at its position in the scene and leaves out the
scene's planted pointing error. With the box on, it draws the simulated image the way the
navigator sees it instead: shifted and turned by the planted pointing error and drawn
through the real camera's distortion, so its stars and features fall where the real camera
put them. The two images then line up, but every object moves away from where the editor
normally draws it. The editor therefore hides the marks for bodies, stars, and the ring
center, and objects cannot be selected or dragged while the box is on. Turn the box off to
edit the scene.

The real image is only for comparison. It does not change any setting, and it is not
saved with the scene or in a saved PNG image.

A twin has simulated pixels under the real image's name, so the manual navigation dialog
does not save a library entry for it: an offset picked on those pixels is not a verified
result for the real image.

Each body has a tab of its own, with a page for each part of the body: Shape, Mesh,
Surface, Textures, Atmosphere, and Navigator. Each setting has a checkbox that says
whether the scene sets it. While the box is clear, the setting is left out of the scene,
and its control shows, grayed out, the value used by the simulator. Checking the box
writes that value, and clearing it removes the setting again. When the editor cannot
tell which value the simulator will use, such as a haze's second asymmetry term, the control is blank while the box is clear, and its
tooltip says that the simulator works the value out. A control is blank as well when
the simulator's value lies outside the values that the control can write, such as the
zero length that turns a bloom off, and its tooltip gives the simulator's value. This
holds in every tab. Checking the box of a blank row writes the setting's default, or else
the control's smallest value. While the scene is refused, the simulator cannot work out
any value, so every clear box whose setting has no default of its own is blank. Checking
such a box enables the blank control, and the setting joins the scene once you type a value. A body's range is always set, and so are its semi-axes unless its name is in the table of body radii. A new body sets its name, its range, and its two semi-axes in kilometers, and leaves every
other setting out.

The Frame panel has a field of view row below the frame size. It shows the camera's field
of view across the frame's width, in degrees, until you type one. A typed value sets the
angle that one pixel spans for the whole scene. A line below the row gives the field of
view across the width and across the height. A body's range and the ring system's range
each have a line beside them. It gives the kilometers per pixel at that range. For a body,
it also gives the body's apparent radius in pixels, from the mean of its three semi-axes. For a ring system, it also gives the radius of the outermost feature, in pixels
and in kilometers. These lines change as you edit the range, the size, the binning, or the
field of view.

Each control shows the value used by the simulator to draw the frame. If the scene does not
set a body's name, the editor shows the name given to it by the simulator, such as
``SIM-BODY-1`` for the first body in the list. If the scene does not set a body's
center, the editor shows the center of the frame. A semi-axis left out of the scene
shows the table radius of the body's name, and semi-axis c of a body missing from the
table shows the smaller of the other two. If the
scene does not set a body's limb roughness, the editor shows the roughness given by that
body's name. On the Navigator page, each setting left out of the
navigator's override shows the body's own value, which the navigator uses in its place.

A setting that the body does not use is grayed out, and its tooltip says why. On a
``polyhedral_mesh`` body, these are the settings that a mesh does not draw: the atmosphere,
the scattering law, the opposition surge, the textures, the transits, and the craters.
On an ellipsoid body, they are the mesh settings. The Minnaert exponent is grayed out
under any other scattering law, and the haze's own settings are grayed out while the
atmosphere asks for a published haze. A setting that the scene sets stays set when you
switch the body between an ellipsoid and a mesh, and the tab shows why the scene is
refused until you clear it.

Spots, storms, transits, and clouds are lists, with a button that adds an entry and a
button on each entry that removes it. A transit needs a moon disc or a shadow, so a new
transit starts with a shadow of the default size. While both crater radii are set,
the editor keeps the smallest below the largest to the precision it shows, so two radii
that round to the same shown value can still cross, and the scene is then refused.
Clearing the smallest radius makes the scene use its default, and if that default is
not below the largest radius, the scene is refused until you change one of them. When you finish typing a body's name, the editor
puts the old name back if another body has the new name, compared without regard to case,
and says so in the status bar.

A real moon's limb is lined with hills and crater rims too small for the camera to
resolve, which soften the edge of its disc. An ellipsoid body named after a moon or
dwarf planet whose limb roughness has been published takes that roughness: Mimas,
Enceladus, Tethys, Dione, Rhea, Iapetus, Pluto, and Charon. Any other body has a sharp
limb unless the scene sets ``limb_roughness_rms``, and a scene that sets it keeps its
own value. The values come from the body definitions the navigator also uses, and the
developer guide says how.

The key gives the root-mean-square (RMS) height of that unresolved terrain as a fraction
of the body's radius. It runs from 0 to 0.01, and 0 turns the softening off. For example,
this body's hills have an RMS height of 0.2 percent of its radius:

.. code-block:: yaml

   bodies:
     - name: Mimas
       semi_a_km: 200
       semi_b_km: 200
       range_km: 1000000.0
       limb_roughness_rms: 0.002

Only ellipsoid bodies use the key. A body whose shape model is a polyhedral mesh
refuses it, because the mesh already carries its own relief.

Each ring feature has a tab of its own, with four pages:

- Feature: the feature's kind, name, optical depth, brightness, and thickness, and the
  settings of its radial profile.
- Orbit: its semimajor axis, eccentricity, and modes.
- Errors: the errors planted in the feature and the orbit uncertainty given to the
  navigator. The rows of the orbit error shift the orbit and add extra modes and an edge
  wave to it. The rows of the shape error change the optical depth, the width of a band
  or a Gaussian envelope, and each sample of a tabulated envelope. The navigator is not
  told about any of them.
- Structure: how it varies around the ring, with an arc, clumps, kinks, and its own
  brightness variation and spokes. The navigator is not told about any of it.

The first feature's tab has a fifth page, Ring system, for the settings shared by every
feature: the ring plane's geometry, its range and scale, its planet, the azimuthal
structure, and the moonlets. The planet row offers the scene's bodies. Dragging the rings
or their planet on the picture moves both together. When the rings are drawn as a camera
at the scene's range sees them (see :ref:`user-sim-rings-in-a-scene`), the planet is
always drawn with its pole on the ring pole, wherever the drag leaves it.

The Feature page lists the radial profile settings of
every kind of feature. The ones that the feature's kind does not take are grayed out,
and the tooltip lists the kinds that take them. A setting stays set when you change the
kind, and the tab shows why the scene is refused until you clear it. If the new kind needs a
setting that the scene leaves out, such as a wave train's wavelength, the tab shows that
too until you set it. A new feature is a ringlet with its name, optical depth, width,
and semimajor axis, and a new ring system sets its observer opening angle and a range at
which one ring-plane pixel spans about 1 km. The last
feature cannot be deleted while the ring system has azimuthal structure or moonlets,
because their page is on that feature's tab.

If the scene does not set a feature's name, the editor shows the name given to it by the
simulator, such as ``RING-FEATURE-1`` for the first feature. An edge or a ramp shows the
side that it fills by default, and the ring system's center shows the center of the
frame. The orbit's modes and the moonlets are lists, with a button that adds an entry
and a button on each entry that removes it. A group for an optional block, such as the
brightness modulation or the edge wave, has a Remove block button that leaves the whole
block out of the scene. The eccentricity term always stays below
the semimajor axis. A planted orbit error always leaves the drawn orbit with a positive
semimajor axis and an eccentricity term below it. The spokes' inner radius always stays
below their outer radius. A feature's name is checked against
the other features when you finish typing it, as a body's is.

A ring system needs a range. A loaded scene whose ring system leaves it out keeps it
unset for you to set: until you check its box on the Ring system page, that page shows why
the scene is refused.

Each star has a tab of its own. If the scene does not set a star's name, the editor
shows the name given to it by the simulator, such as ``SIM-1`` for the first star, and a
star without a position shows the center of the frame. A new star sets only its name.

The star smear is one setting of the whole frame, in the frame group of the General tab,
and not a setting of a star. It is how far the camera's pointing carries every catalog star
across the frame during the exposure, in pixels along v and then u, and each star renders
as a streak of that length. A positive value moves the stars toward larger v or u over the
exposure, and the default is ``[0.0, 0.0]``, which draws every star as a point. The scene
file sets it with the ``star_smear`` key:

.. code-block:: yaml

   star_smear: [1.5, -0.8]

The navigator is told the smear, as it would be told the spacecraft's pointing motion, and
predicts each star as a streak too. The stars of the background sky are not smeared.

The background sky
==================

A scene's ``sky_counts`` section adds background stars that the navigator is not told about.
The number of stars depends on the galactic latitude of the field: a field near the plane of
the Milky Way holds about 790 stars per square degree brighter than magnitude 14, a field
at latitude 30 degrees holds about 190, and a field at the galactic pole holds about 80.
The ``galactic_latitude_deg`` key gives the latitude of the field, from 0 to 90 degrees,
and the simulator draws the stars at the count that the latitude gives. The count is the
same north and south of the plane, so a field at latitude -30 degrees takes the value 30:

.. code-block:: yaml

   sky_counts:
     galactic_latitude_deg: 15.0

A scene that leaves the key out gets the count at latitude 30 degrees. Instead of the
latitude, a scene may set the two constants of the count law, ``a`` and ``b``. A scene
that sets the latitude together with ``a`` or ``b`` is refused. Keep the latitude to
follow the fitted law, or remove it and set both constants. The ``density_factor`` key
scales whichever count applies. The editor's background sky group has a row for the
latitude.

The camera's own defaults
=========================

Each camera in the simulator's instrument catalog carries measured values for its
optics, its detector noise, the cosmic rays that strike it, and the detector defects
every one of its frames shows. A scene leaves all of them off unless its ``artifacts``
section turns them on with ``instrument_defaults``, so a scene that sets nothing renders
a clean frame.

``instrument_defaults: true`` turns on every group, and a list turns on only the groups
in it:

``optics``
   The camera's point-spread function and its residual lens distortion.

``noise``
   Shot noise, read noise, and dark current, plus the calibration's residual patterns
   and the vidicon's read noise on the cameras that have them.

``cosmic_rays``
   Cosmic-ray hits at the camera's rate, with the camera's charge and spread per hit.

``detector_artifacts``
   The detector defects every frame of the camera shows, such as hot pixels and column
   bloom. Planting defects in a scene, below, says how they combine with the defects a
   scene plants itself.

.. code-block:: yaml

   artifacts:
     instrument_defaults: [noise]

A value the scene sets itself always replaces the camera's. A scene with
``instrument_defaults: [noise]`` and ``noise: {read_noise_dn: 4.0}`` gets the camera's
shot noise and dark current, with a read noise of 4 DN. A group name the simulator
doesn't know, an empty list, or a group named twice is refused when the scene is loaded.
In the editor, the Artifacts tab has one checkbox per group, and checking all four
writes ``true``.

Units of a simulated frame
==========================

A scene file's ``instrument`` selects the camera a frame imitates, and the camera
decides the frame's units. There are two kinds of frame, and in both a lost pixel
reads 0, as it does in the real products.

* ``coiss_nac``, ``coiss_wac``, ``gossi``, ``nhlorri``, and ``generic`` frames are in
  raw counts (DN). The dark sky sits a little above 0.
* ``coiss_calib_nac``, ``coiss_calib_wac``, and the four ``vgiss`` cameras' frames
  are in I/F, like the calibrated Cassini products and the geometrically corrected
  Voyager products. On a Voyager frame the noise-free dark sky sits at the camera's
  measured sky level, under half a DN on the frame's own DN scale. That scale follows
  the filter, the exposure, and the Sun's distance. Where the level is 0, the sky is
  set just above 0 so that it does not read as lost. The developer guide's Voyager ISS
  page (:doc:`/dev_guide/instruments/voyager_iss`) gives each camera's level.

An I/F frame spans roughly 0 to 1, where a DN frame of the same scene can reach 4095, so a
display or threshold scaled for counts shows an I/F frame as black. With the camera's
noise turned on, read noise moves the dark sky about. On a calibrated Cassini frame it
scatters around 0, and more than a quarter of the pixels of a disc scene sit slightly
below 0, as on the real frames. On a Voyager frame it also scatters around its level near
0, and part of the sky sits below 0, as on the real frames. With its noise turned on, a
camera can also draw each frame's own sky level and a smooth change of the sky across the
frame. On such a camera, a scene can set the frame's sky level in DN with
``detector.calibrated_sky_dn``. Each instrument chapter
(:doc:`/user_guide/instruments/instruments`) says whether its cameras draw these and how
large the change is. The editor's status bar shows the units and value range of each
render.

The status bar also warns when the navigator would refuse a render: when more than 30%
of its pixels are lost on the lines that were read out, or when the frame would read as
blank, as an empty calibrated Cassini frame does. A line that lost every one of its
pixels does not count toward the 30%. The status bar reads the frame the navigator
sees, with the scene's planted offset applied, so its verdict can differ from what the
picture shows. When the scene plants an offset, the editor draws that frame in the
background too, at the same time as the full render. Each preview sets the status bar
to the units followed by "verdict pending", and the verdict fills in once the
background renders finish. The preview redraws a moment after you stop changing a
value. Until then, the status bar still describes the scene as it was before the
change.

Before each redraw the editor checks the scene by the same rules it uses to load a
scene file. An edit can leave the scene unfinished for a moment, such as when two
bodies share a name while you retype one, or when a value is out of range. A few rules
are checked only while the scene is drawn, such as two bodies that overlap without a
range to say which is in front. If the scene would be refused, the last valid picture
stays on screen. The status bar shows the reason in place of a verdict, whether or not
the scene plants an offset. Until then you cannot drag an object on the picture,
because it shows the earlier scene; the object's tab still edits it. Once an edit
makes the scene valid again, the preview redraws as usual.

An edit can make one of your values invalid. For example, a newly chosen camera may not
offer the scene's binning. The editor then keeps your value and marks the setting. Its
label turns red. Its tooltip begins with "The scene is refused." and the reason. A refusal
comparing two settings marks both of them. A refused list entry or group, such as a
transit lacking both a moon and a shadow, has its title marked the same way. A marked
setting stays editable. Change or clear its value to fix the scene. The mark goes away
when the scene is accepted again.

The Artifacts tab's detector group and detector noise group have a row for each
detector and noise setting. Each row's label gives the setting in words with its unit,
and its tooltip gives the name the scene file uses. A row's check box says whether the
scene sets the value. While the box is unchecked, the setting is left out of the scene,
and the row shows, grayed, the value used by the simulator, such as the camera's own
gain state, or its read noise when the camera's noise is turned on. Checking the box
puts that value in the scene, and unchecking it takes the setting out again. A new
scene leaves every detector and noise setting out, as a scene file without those
sections does. Numbers drop their trailing zeros, and a very small rate reads in
scientific notation, such as ``2e-5``, which you can also type.

The gain state, binning, downlink table, and filter rows list the camera's own choices:
its gain states in the chosen readout mode, its readout modes, its downlink tables, and
its filters. A row whose setting the scene's camera does not use is grayed out, and its
tooltip says why. A noise setting that the camera's detector ignores is grayed out, such
as shot noise on a vidicon camera. The reference exposure is grayed out on a Voyager
camera too, whose signal follows its exposure and the Sun distance instead. The same
holds for a filter or downlink table on a camera that has none, and for a downlink
table or contour step not read by the scene's quantization.
The binning menu grays each binning unavailable with the camera's detector model. A
vidicon camera, for example, reads out only unbinned frames. The tooltip of a grayed
binning gives the reason. If the scene sets a binning missing from the camera's list, the
menu shows it, grayed.
If an edit breaks a rule that ties two settings together, such as a filter and a
reference exposure set at once, the group shows the reason below its rows. The rows
holding the refused values are marked too.

The Optics tab works the same way. Its optics group has a row for each setting of the
point-spread function, the residual distortion, and the stray light, and a list each
for the motion smear and the ghost reflections. Add entry adds an entry whose settings
are all left out, and Remove entry takes an entry out. An unchecked row shows the value
used by the full render: the camera's point-spread function and distortion when the
camera's optics are turned on, and the frame center for an optical center or a
stray-light center. The row that matches the navigator's point-spread function has a
check box alone, and while it is checked the rows of the explicit point-spread function
are grayed out. The stray light's direction is grayed out when the stray light is a
radial bump, and its center when it is a linear ramp. The render sampling group sets
the full render's oversampling factor; the fast preview is always drawn without
oversampling.

The General tab works the same way. Its frame group has a row for each setting of the
whole frame: the camera, the frame size, the exposure, the planted pointing offset and
roll, the seeds, the star catalog scatter, the star smear, the camera-rotation fit, the
midtime, the closest planet, and the two times used by the rings. The time and the ring epoch
are text boxes that take TDB seconds or an ISO date such as ``2008-06-15T12:00:00``. The scene
keeps each as typed, so a date stays a date and seconds stay seconds, and a date refused by
the scene is marked with the reason. Seven or eight digits, such as ``20080615``, read as a
compact date in a box holding a date and as seconds in any other box, and a signed number is
always seconds. A scene must set the camera, the
frame size, and the random seed, so their check boxes stay checked. While the noise seed
is unchecked, its row shows the random seed, which the detector noise then follows. A
random seed above 2147483647, the largest noise seed, leaves both rows blank, and the
scene keeps it as written. The Sun group, the background sky group, and the expected
outcome group work the same way. The expected
outcome is read only by the tests, and its group shows the reason when the status and
the confidence tier disagree. Its techniques list takes one entry for the fused answer
and one for each navigation technique, chosen by name, with the bands that the test
checks for that answer; a name that another entry uses is grayed out. A new scene sets
only the camera, the frame size, and the
random seed. Loading a scene file keeps the scene as it is: a setting left out of the
file stays out until you check its row. The published camera values group has a row for
each value that a scene may override, with the range that the scene file allows, and
shows the camera's own value while the row is unchecked. The camera's own tables are
listed above their entries, and adding an entry copies the whole table into the scene. A
value that the scene sets stays set, and the group shows the reason when the scene is
refused. A scene may declare
that a planted value equals its published value on purpose. The General tab lists the
declared values, each with a Remove button, and has a list of the values that a scene may
declare, with a button that declares the chosen one. While the published camera values
repeat a planted value that the scene has not declared, the tab shows the warning for it
and a Declare button. A declaration whose values do not match makes the scene refused until
you remove it, and the Remove button does that without opening the file.

The General tab's spacecraft ephemeris error group plants an error in the spacecraft's
position, which moves each body and the ring system by parallax. Its displacement rows
are grayed out until the reference range is set, because the displacement is zero
without it. The error needs a range for every body and for the ring system, and the
group shows the reason when one is missing.

The Artifacts tab also has a group for each defect (see the next section), under the
telemetry and detector stages that draw them. Each group is titled with the defect's name in
words, such as "Hot pixels", and its tooltip begins with the scene key. A defect's check box says whether the
scene adds the defect's configuration. Checking the box adds the configuration with all of its settings left out,
and each setting then has a row that works like the detector group's. The defect appears in
the image only when its activation setting (an expected count, a rate, a probability, or a pixel
fraction) is positive, unless the camera's detector artifacts turn the defect on, so set that
row after you check the box. For dead pixels and dead columns, a positive fixed count also
activates the defect, without an expected count. An unchecked row
shows the value used by the simulator: the camera's own value, such as its hot-pixel
charge, or the value that follows from another setting, such as the number of lines cut
by a truncated frame's fraction, or a window centered in the frame. Dead pixels and dead
columns take either a fixed count or an expected count, and checking one of the two rows
clears the other. A defect that the scene's camera or detector cannot draw is grayed
out, and its tooltip says why. While the scene plants such a defect, its check box stays
available, so you can take it out. When the camera's detector artifacts are turned on,
each defect that the camera turns on says so in its title, and the camera's detector
artifacts check box is grayed out when the camera would turn on a defect that the
scene's detector cannot draw. The tab scrolls up and down only, and its groups fit the
width of the window.

The random pixel loss (the missing-data rate, in the detector group) and the cosmic-ray
rate (in the detector noise group) work on every camera. The detector group also sets
the image's saturation level. On a camera that delivers raw counts the
navigator keeps using the camera's own level, so a scene can show how navigation copes
with a detector that saturates early. A calibrated frame has no saturation level for the
navigator to use.

The detector group also has a star color row, which sets the scene file's
``detector.star_color_mag_per_bv``: the number of magnitudes brighter that each star
renders per magnitude of its color above the Sun's. A star's color is its B-V, the
difference between its Johnson B and V magnitudes, and the Sun's is about 0.65. Stars
are cataloged by their visual magnitude (V), but a camera that reaches into the red
records a red star brighter than a blue star of the same visual magnitude. A star's
color comes from its spectral class, and a star whose class the scene leaves out is
treated as class G2, whose B-V is 0.63. The adjustment is measured from 0.65, so at a
positive coefficient such a star renders slightly fainter than a star of exactly the
Sun's color, and at a negative coefficient slightly brighter. At the default of 0 every star renders by its visual magnitude alone. At 0.3, a
star whose B-V is 1 above the Sun's renders 0.3 magnitudes brighter:

.. code-block:: yaml

   detector:
     star_color_mag_per_bv: 0.3

The navigator is not told this value, so the scene shows how navigation copes with stars
whose brightness differs from the catalog's.

Planting defects in a scene
===========================

A scene file's ``artifacts`` section plants the defects a real downlink or detector
leaves in a frame: lost lines, truncated frames, hot pixels, compression blockiness, and
many more. Each defect has its own entry, named after the defect, and each entry turns
on through exactly one key. The key's name says what its number means.

``expected_events``
   The expected number of events per frame, such as lost lines, lost compression
   blocks, or spiked pixels. The simulator draws the actual number at random around this
   value, so ``missing_lines: {expected_events: 3.0}`` loses about three lines. Any
   non-negative number is valid.

``expected_events_per_sec``
   The expected number of events per second, for Cassini's bright and dark pixel pairs
   (``bright_dark_pairs``) and for radiation hits (``radiation_transients``). A frame
   exposed for 0.5 seconds with ``bright_dark_pairs: {expected_events_per_sec: 10}``
   carries about five pairs. Radiation hits also land while the frame waits for readout,
   so their count is the rate times the entry's ``environment_factor`` times the
   exposure plus the ``readout_dwell_sec``. A 0.5 second frame that waits 1.5 seconds,
   with ``radiation_transients: {expected_events_per_sec: 10, readout_dwell_sec: 1.5}``,
   carries about 20 hits.

``probability``
   The chance, from 0 to 1, that a defect affecting the whole frame happens at all, such
   as a truncated frame or a coherent banding pattern. ``1.0`` means every frame carries
   it.

``pixel_fraction``
   For hot pixels only: the fraction of the detector's pixels that are hot, from 0 to 1.

Dead pixels and dead columns can also be given as a fixed ``count`` in place of
``expected_events``. An entry sets one of the two keys, never both. Every key defaults
to 0, and an entry whose key, or whose ``count``, is 0 doesn't plant anything.

With the ``detector_artifacts`` group turned on, the defects that every frame of the
camera shows are turned on for you: hot pixels, banding, the readout dark, the bias
structure, and column bloom on a raw Cassini camera, for example. An entry such as
``hot_pixels: {}`` then plants the camera's own hot pixels, and a value you set in the
entry replaces the camera's value for that key alone. Setting the entry's key to 0, as in
``banding: {probability: 0}``, turns that defect off.

.. code-block:: yaml

   artifacts:
     missing_lines: {expected_events: 3.0}
     truncated_frame: {probability: 1.0, fraction: 0.25}
     dead_pixels: {count: 10}
     hot_pixels: {pixel_fraction: 0.002}

A key that a defect doesn't take is refused when the scene is loaded. The developer
guide's :doc:`/dev_guide/dev_guide_simulator` chapter lists every defect, the cameras
each one is available on, and the key each one takes.

Some defects arise in one kind of detector only. Hot pixels, column bloom, and
radiation hits, among others, are CCD defects, and the limb bend and the prior-frame
ghost are vidicon defects. If a scene asks for a defect its detector can't produce, the
scene is refused when it is loaded. It is also refused if the ``detector_artifacts``
group would turn on one of its camera's defects that the scene's chosen
``detector_model`` can't produce. In the editor, if the scene's camera doesn't offer a
defect or its detector can't produce it, the defect's entry is disabled, and its tooltip
says why. If the scene already includes that defect, its entry stays enabled so that you
can turn it off. The editor won't save the scene until you do.

The size of a body
==================

A body states its size in kilometers and its distance in kilometers, and the frame's
pixel scale turns them into the body's size in the picture. The body's apparent radius
in pixels is its radius over the kilometers spanned by one pixel at the body:

.. code-block:: text

   apparent radius in pixels = radius_km / (range_km * radians per pixel)

The radians per pixel are the camera's angle per pixel, times the binning when the frame
is summed. A scene can set the camera's angle per pixel with
``detector.sky_pixel_scale_arcsec``. The same body at twice the range therefore appears half
as large, on any camera.

Every body sets ``range_km``, the distance from the observer. A nearer body is drawn in
front of a farther one. A body sets its three radii with ``semi_a_km``, ``semi_b_km``, and
``semi_c_km``: ``semi_a_km`` is half the extent along the body's pole, which points up the
frame when the body is not turned; ``semi_b_km`` is half the extent across the frame; and
``semi_c_km`` is the radius toward the camera. If the table of body radii lists the body's
``name``, each radius left out by the body comes from the table. A body whose name is not
in the table and that leaves out ``semi_c_km`` takes the smaller of the other two. The
table lists the radii of a moon along three axes, and the scene reads the table's first
radius as ``semi_b_km``, its second as ``semi_c_km``, and its third as ``semi_a_km``. A
body whose name is not in the table states ``semi_a_km`` and ``semi_b_km`` itself, and a
body that states its radii keeps them, whatever its name.

To choose the range for a size you want, solve the same relation for the range:

.. code-block:: text

   range_km = radius_km / (apparent radius in pixels * radians per pixel)

For example, on a Cassini narrow-angle frame a pixel spans 1.2376 arcsec, or 6.0e-6 radians,
so a body of radius 250 km that should span 40 pixels in radius sits at
250 / (40 * 6.0e-6), about 1.04 million km. A scene that states a body of one size
at two ranges draws it at two sizes, so a test of how the navigator does as a body
shrinks changes the range and leaves the radii alone.

The sizes of the features on a body are kilometers too, so they keep their size on the
body when the range changes. These are the correlation length of the albedo texture
(``corr_km``), the radius of a transiting moon and of its shadow (``radius_km``), and, in
the atmosphere, the haze's scale height (``scale_height_km``), the reference altitude
(``ref_altitude_km``), the altitude of a detached shell (``detached_km``), and the width of
a cloud (``sigma_km``). An albedo texture block must give ``corr_km``, and each moon and
each shadow of a transit must give ``radius_km``; a scene that leaves one out is refused. A
feature's offset from the body's center stays in pixels, as the body's own center does.

A body's ``range_km`` also sets how far a spacecraft-position error moves it. The scene
states the error's displacement at a reference range, and the displacement of a body is that
value times the reference range over the body's range.

A body of your own
==================

A scene can define a body that no catalog knows, such as a made-up, very rough test
body. The navigator keeps a table of what it knows about each cataloged body's shape,
and a scene gives its own body an entry in that table by setting up to four keys on the
body. The body needs a ``name``, because the table is looked up by name.
The navigator looks the entry up under the body's own name, or under the name set in
the body's ``nav_override`` when that changes it.

``ellipsoid_rms_residual_km``
   How far the body's limb strays from a smooth ellipsoid, in kilometers, as an RMS
   value. A larger value makes the navigator trust the limb less.

``crater_scale_km``
   The size of the craters and other relief on the limb, in kilometers.

``albedo_variation``
   How much the brightness varies across the disc, as a fraction from 0 to 1.

``shape_class_hint``
   The body's coarse shape: ``regular``, ``irregular``, ``highly_irregular``, or
   ``unknown``.

A key you leave out takes the navigator's usual value for that body. The keys change what
the navigator believes about the body, and the drawn body stays as the rest of the scene
describes it, so give the body the roughness you want to see with the mesh keys. The
entry holds for that one run and nothing else. A body's ``nav_override`` can set these
keys too, to give the navigator values that differ from the body's own.

.. code-block:: yaml

   bodies:
     - name: ROUGHY
       shape_model: polyhedral_mesh
       mesh_lumpiness: 0.5
       semi_a_km: 40
       semi_b_km: 40
       range_km: 1000000.0
       ellipsoid_rms_residual_km: 12.0
       crater_scale_km: 3.0
       albedo_variation: 0.4
       shape_class_hint: highly_irregular

A body the navigator doesn't know about
=======================================

Real frames often hold a body the navigator cannot model: a small moon missing from
its list, or one too small to resolve. Set ``navigable: false`` on a body to draw it in
the image while keeping it from the navigator. The body still hides whatever lies behind
it, and the render's truth records it, but the navigator is never told about it, so the
scene shows whether the body pulls the answer away from the truth.

A body may be smaller than a pixel. Its total brightness is the light its whole disc
reflects at its size, albedo, and phase, and below a pixel across it is spread by the
camera's blur like a star. Its brightness changes smoothly as its size changes.

.. code-block:: yaml

   bodies:
     - name: SMALLMOON
       center_v: 104.5
       center_u: 64.5
       semi_a_km: 4.0
       semi_b_km: 4.0
       range_km: 1000000.0
       navigable: false

.. _user-sim-rings-in-a-scene:

Rings in a scene
================

A scene file's ``ring_system`` section draws a ring system: a list of features, each a
ringlet, a gap, a one-sided edge, a ramp, or a density wave (``wave``), placed on an
orbit. Each length and angle in the section carries its unit in its name, apart from
the ring center ``center_v`` and ``center_u``, which are positions on the image in
pixels.

* A name ending in ``_km`` is a distance in the ring plane, in kilometers. The scene's
  ``range_km`` and the camera turn it into pixels, so the same scene seen from another
  range draws the same ring at another size. On a face-on ring the distance measured on the
  image is the length divided by the kilometers one pixel spans. On a tilted ring it
  shrinks across the line of nodes, as the ring does. A moonlet's ``radius_km`` is the
  exception: the moonlet is drawn as a disc on the image, so its radius doesn't
  shrink. A moonlet that leaves it out is drawn as a disc one image pixel in radius.
* Every angle is in degrees, and its name carries ``_deg``. Every longitude is measured
  in the ring plane from the ascending node. An edge wave's damping length
  ``edge_wave_damping_deg`` is in degrees of longitude, at most ``360 / pi``, about
  114.59.

The ``geometry`` part of the section places the ring plane on the image: the ring
center, the opening angle toward the camera (``opening_deg_obs``), the direction of the
line of nodes (``node_deg``). Every ring system states its planet and its ``range_km``, and a
scene that leaves either out is refused. A ring length has no size on the image without the
range. The system is drawn as a camera at that range sees
it: the near side of the rings looks larger than the far side, and circular orbits of
different radii are drawn as ellipses with different centers when the view is inclined and
the whole orbit lies in front of the camera. Points of an orbit at or behind the camera's
plane are not drawn, and a face-on view centered on the rings draws concentric circles.
One pixel of the ring plane spans the range times the angle that one pixel of the frame
spans, so the range also sets the size of the rings in kilometers per pixel. Perspective matters most in a close view of a whole ring system,
where an edge lies tens of pixels from where a view with parallel lines of sight would put it.

The vertical thickness of the rings is a scene setting, ``thickness_km`` in the
``ring_system`` section. A single feature can set its own. A scene that leaves it out has
rings of zero thickness, a thin plane. The thickness shows only when the ring plane is
seen, or lit, nearly edge-on. Seen exactly edge-on, with
``opening_deg_obs`` of 0, the rings draw a line as wide as the thickness, and a line
thinner than a pixel still brightens the pixels it crosses, in proportion to the part of
each pixel it covers. With the Sun exactly in the ring plane and the observer above it,
the rings are drawn nearly invisible; when the observer is in the plane too, the line
stays bright. The thickest feature sets the thickness of the whole line. Real edge-on rings are brighter
than the simulator draws them.

.. code-block:: yaml

   # The planet sits at the frame center with its pole on the ring pole.
   bodies:
     - name: SATURN
       semi_a_km: 180.0
       semi_b_km: 200.0
       semi_c_km: 200.0
       sub_observer_lat_deg: 50.0
       rotation_z: 150.0
       range_km: 1666650.0
       normal_albedo: 0.5
   ring_system:
     planet: SATURN
     # On a Cassini narrow-angle frame this range gives 10 km per pixel.
     range_km: 1666650.0
     geometry: {opening_deg_obs: 50.0, node_deg: 30.0}
     features:
       - name: SHEET
         kind: edge
         tau: 1.2
         orbit: {a_km: 950.0}
       - name: WAVYGAP
         kind: gap
         tau: 1.2
         width_km: 60.0
         navigable: true
         orbit:
           a_km: 600.0
           edge_wave:
             amp_km: 20.0
             wavelength_km: 100.0
             edge_wave_damping_deg: 34.4
             lam0_deg: 45.0

Every feature needs a ``kind``, an optical depth ``tau``, and an orbit with its radius
``a_km``. Each kind then takes its own keys. A ringlet, a gap, and a ramp need a
radial width ``width_km``. An edge and a ramp may name the ``side`` of the orbit that
carries the optical depth, ``in`` or ``out``. A wave needs a radial wavelength
``wavelength_km`` and a radial damping length ``density_wave_damping_km``. An envelope is
a smooth halo drawn about the orbit: it needs exactly one of two keys. A Gaussian
takes ``fwhm_km`` (its full width at half maximum, with ``tau`` its peak),
and is centered on the orbit. A tabulated envelope takes a ``profile`` list of at least two
samples, each with a ``level`` and an offset from the orbit in ``offset_km``. The offsets increase from one sample to the next, no level is
negative, and at least one level is above 0. The largest level in a profile is scaled to
``tau``, and the orbit is the zero of the offsets, so a table may peak anywhere relative to it. An
envelope that states both keys or omits both is refused, as is a key on a kind
that doesn't take it, because it would draw a different feature than the one intended.

This example draws a dusty halo
of peak optical depth 0.03 whose profile rises linearly from zero 400 km inside the orbit
to a peak at the orbit and falls linearly back to zero 400 km outside it. The offsets
increase from one sample to the next, and the largest level is scaled to ``tau``. The
halo leaves the navigator without an edge to fit, whether or not it is marked
``navigable``. The halo shows as a faint elliptical glow about the center of the frame.

.. code-block:: yaml

   bodies:
     - name: SATURN
       semi_a_km: 180.0
       semi_b_km: 200.0
       semi_c_km: 200.0
       sub_observer_lat_deg: 18.0
       rotation_z: 186.0
       range_km: 1666650.0
       normal_albedo: 0.5
   ring_system:
     planet: SATURN
     # On a Cassini narrow-angle frame this range gives 10 km per pixel.
     range_km: 1666650.0
     geometry: {opening_deg_obs: 18.0, node_deg: -6.0}
     features:
       - name: HALO
         kind: envelope
         tau: 0.03
         orbit: {a_km: 1400.0}
         profile:
           - {offset_km: -400.0, level: 0.0}
           - {offset_km: 0.0, level: 1.0}
           - {offset_km: 400.0, level: 0.0}

An edge fills every radius on one side of its orbit, by default everything inward of
``a_km``. Two edges therefore can't bound a band. They overlap, and the band shows up only
as the stretch where the optical depth doubles. Draw a band as a ringlet, or cut it into a
sheet as a gap.

The scene's ``sun`` section sets where the sunlight comes from. The rings and every body
take their lighting from it, so all the bodies in a scene share one Sun. A body away from
the center of the frame can see that Sun from a slightly different direction (see below).
The section's ``illumination_angle`` is the direction of the light on the image, in
degrees: 0 is from the top of the frame and 90 from the right. Its ``phase_angle`` is the
angle between the Sun and the camera, seen from the scene. Both default to 0, the Sun
behind the camera.

The ``sun`` angles are those of a body at the center of the frame. A body that sets
``range_km`` is lit as seen from where it stands, because the angle one pixel spans is
the frame's angle per pixel. A body away from the center then has a different phase angle and a rotated light direction. For example, with
``phase_angle`` 0 in the ``sun`` section, a body near the edge of the frame has a small
nonzero phase angle, at most the half field of view.

Every ring system sets ``planet`` to the planet's body name. The planet casts its shadow
across the rings, and the rings cast theirs on the planet. The planet must sit where the
rings put it, and a scene that breaks one of these rules is refused with a message that
states the rule:

* The planet is drawn as an ellipsoid with no limb relief, centered on the ring system,
  at the ring system's ``range_km``.
* Its pole is the ring pole: ``sub_observer_lat_deg`` equals ``opening_deg_obs``, and
  ``rotation_z`` is 180 minus ``node_deg``.
* Its equator is round: ``semi_c_km`` equals ``semi_b_km``, and ``semi_a_km`` is the
  polar radius.

.. code-block:: yaml

   sun: {illumination_angle: 80.0, phase_angle: 50.0}
   # A frame pixel spans 24.9 arcsec, which gives 677 km per pixel at 5.6 million km.
   detector: {sky_pixel_scale_arcsec: 24.9}
   bodies:
     - name: SATURN
       semi_a_km: 54364.0
       semi_b_km: 60268.0
       semi_c_km: 60268.0
       sub_observer_lat_deg: 20.0
       rotation_z: 180.0
       range_km: 5600000.0
   ring_system:
     planet: SATURN
     range_km: 5600000.0
     geometry: {opening_deg_obs: 20.0, node_deg: 0.0}
     # The features follow here, as in the example above.

Leaving out the centers puts both the planet and the rings at the frame center.

An unknown ring key is refused when the scene is loaded.
The developer guide's :doc:`/dev_guide/dev_guide_simulator` chapter lists every ring key
and tabulates which kind takes which key.

Further reading
===============

For the scene file format, the editor in detail, and how simulated frames are rendered and
then navigated as part of validation, see the developer guide's
:doc:`/dev_guide/dev_guide_simulator` chapter and the
:doc:`/simulator_report/simulator_report`.
