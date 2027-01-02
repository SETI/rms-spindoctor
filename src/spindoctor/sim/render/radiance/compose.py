"""Scene-radiance stage: compose the noise-free signal image.

Composes the ring/body stack (far to near, each object going over what lies behind
it) into the frame's normalized signal plane and the star field (catalog stars plus the
background sky) into the frame's point-source plane, applying the scene's
planted pointing offset and camera roll.  Feature truth (rendered star records,
body masks, inventory, z-order maps) is accumulated into ``frame.truth`` for the
renderer's output metadata.

Stars are point sources: each deposits its total flux
(``zero_point * 10**(-0.4 * vmag)`` times the integration time: the exposure plus
the camera's extra integration time, from
:func:`~spindoctor.sim.instruments.resolvers.resolve_integration_sec`) as a sub-pixel
point mass in the detector-native point-source plane (electrons for a CCD, DN for the
vidicon), so the whole-scene optics PSF is the star's only convolution.  The
background sky draws its counts from a cumulative star-count law and renders them
through the same flux/point-mass path.

Occlusion: bodies composite far to near by ``range_km``.  Each body goes over what lies
behind it by its coverage: a pixel covered by a fraction ``c`` of its solid outline becomes the
body's coverage-weighted light plus ``1 - c`` times what was there, so a wholly
covered pixel hides what lies behind it and a limb pixel lets the rest show.  An
atmospheric body's above-limb halo is a translucent screen (emission plus
``exp(-tau)`` transmission) that goes over the stack just before its own body, so
it does not erase the background or enter the body masks or the depth map.  Its
compositing order against whatever it covers is set by ``range_km``.  The optical-depth
``ring_system`` is a transmission screen too (``img = I_ring + exp(-tau/mu) * img_behind``), and it
goes into the stack pixel by pixel at its own depth: its pixels at or beyond a
body's range go in before that body, the rest after every body.  Point sources
sit at infinity: every translucent screen (ring, halo) attenuates them, and each
body scales them by the fraction of each pixel it leaves open, so a wholly
covered pixel extinguishes them, its unlit side and any pixel it renders black
included.  On the detector grid a star's light is shared among the four pixels
nearest it, so a star just outside a limb loses the share that falls on a pixel
the limb covers; an oversampled render resolves the limb, and the star, on a finer
grid.

The compositing step, with the ring-screen machinery and the depth-ambiguity checks
behind every stacking decision, lives in the sibling
:mod:`spindoctor.sim.render.radiance.compositing`.
"""

import dataclasses
import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from scipy import ndimage

from spindoctor.sim.instruments.catalog import instrument_entry
from spindoctor.sim.instruments.passbands import effective_wavelength_nm, is_methane_band
from spindoctor.sim.instruments.resolvers import (
    filter_star_flux_scale,
    resolve_detector_defaults,
    resolve_integration_sec,
    resolve_star_flux_zero_point,
)
from spindoctor.sim.render.bodies.photometry import resolve_body_photometry
from spindoctor.sim.render.bodies.planetshine import scene_planetshine
from spindoctor.sim.render.bodies.render import perspective_view, resolve_scene_body, scaled_body
from spindoctor.sim.render.radiance.compositing import (
    Composite,
    PlacedBody,
    bodies_and_rings_layers,
    composite_stack,
    occlude_point_sources,
    point_source_transmission,
)
from spindoctor.sim.render.radiance.sky import (
    SKY_BRIGHT_CUTOFF_MAG,
    faint_sky_cutoff_mag,
    render_sky_counts,
)
from spindoctor.sim.render.radiance.stars import (
    CoreBroadening,
    LateDeposit,
    broadening_reach,
    deposit_late,
    render_stars,
    total_flux_for_vmag,
)
from spindoctor.sim.render.rings.render import RingSystemMaps, render_ring_system
from spindoctor.sim.render.rings.shadows import RingPlanet, Spheroid
from spindoctor.sim.render.roll import Pointing, roll_body, scene_pointing
from spindoctor.sim.render.stages import RadianceLayers, RenderGrid, SimFrame
from spindoctor.sim.scene.declare import declared_value, set_mapping
from spindoctor.sim.scene.fields import value_or
from spindoctor.sim.scene.idealized import (
    body_km_per_pixel,
    frame_rad_per_px,
    ring_km_per_pixel,
)
from spindoctor.sim.scene.truth import Scene, scene_binning, scene_readout
from spindoctor.sim.scene.truth_body import LitBody
from spindoctor.sim.scene.truth_detector import DetectorOverride
from spindoctor.sim.scene.truth_ring import drawn_ring_system
from spindoctor.sim.seeds import derive_effect_seed
from spindoctor.sim.shared.body_view import RING_EDGE_TOLERANCE_PX, BodyView, uses_perspective
from spindoctor.sim.shared.ellipsoid import supersampling_scale
from spindoctor.sim.shared.ring_layout import ring_height_shift, ring_system_reach_px
from spindoctor.sim.shared.ring_projection import RingProjection, ring_view_twist_deg
from spindoctor.support.stable_math import stable_hypot
from spindoctor.support.types import MutableStar, NDArrayBoolType, NDArrayFloatType

__all__ = [
    'compose_scene_radiance',
    'place_scene_body',
    'sky_star_faint_cutoff_mag',
    'star_broadening_margin_px',
]


@dataclass(frozen=True)
class _RadianceStreams:
    """The seeds of the radiance stage's random streams.

    Parameters:
        background_stars: The background sky's realization.
        bodies: Every body's streams.
        catalog_scatter: The per-star catalog position scatter.
        ring_spokes: The ring system's spoke field.
    """

    background_stars: int
    bodies: int
    catalog_scatter: int
    ring_spokes: int


def _radiance_streams(scene: Scene) -> _RadianceStreams:
    """Derive the radiance stage's stream seeds from the scene seed.

    Parameters:
        scene: The typed scene.

    Returns:
        The seeds.
    """
    random_seed = int(scene.random_seed)
    # Sub-effect stream names follow the established 'scene_radiance/<effect>'
    # convention and are frozen once committed scenes draw from them: renaming
    # one (including 'scene_radiance/background_stars') would reseed its stream
    # and change every scene that uses it.  Ring-system randomized effects
    # derive 'scene_radiance/ring_system/<effect>' streams; the spoke field is
    # the only one today.  The bodies' streams keep the 'scene_radiance/craters'
    # name although they also seed each body's relief, albedo noise, and mesh
    # pose scatter.
    return _RadianceStreams(
        background_stars=derive_effect_seed(random_seed, 'scene_radiance/background_stars'),
        bodies=derive_effect_seed(random_seed, 'scene_radiance/craters'),
        catalog_scatter=derive_effect_seed(random_seed, 'scene_radiance/catalog_scatter'),
        ring_spokes=derive_effect_seed(random_seed, 'scene_radiance/ring_system/spokes'),
    )


def _scene_filter(scene: Scene) -> str | None:
    """The scene's ``detector.filter``, or None for the clear filter.

    Parameters:
        scene: The typed scene.

    Returns:
        The filter name.
    """
    if scene.detector is None or scene.detector.filter is None:
        return None
    return str(scene.detector.filter)


def _star_zero_point(scene: Scene) -> tuple[float, str]:
    """The scene's star photometric zero point and its unit domain.

    The camera's zero point refers to its clear filter; a scene
    ``detector.filter`` scales it by that filter's throughput over the clear
    throughput, so stars dim with the extended signal.

    Parameters:
        scene: The typed scene.

    Returns:
        A ``(zero_point, domain)`` pair, as
        :func:`~spindoctor.sim.instruments.resolvers.resolve_star_flux_zero_point`.
    """
    instrument = scene.instrument
    zero_point, domain = resolve_star_flux_zero_point(instrument)
    scale = filter_star_flux_scale(
        instrument,
        _scene_filter(scene),
        optics_cover=scene.detector is not None and bool(scene.detector.optics_cover),
    )
    return zero_point * scale, domain


def _star_broadening(scene: Scene) -> CoreBroadening | None:
    """The broadening of a bright star's core drawn by the scene's camera.

    Parameters:
        scene: The typed scene.

    Returns:
        The broadening, or None for a camera that does not state one (a CCD, or a vidicon
        whose response is not measured).
    """
    vidicon = instrument_entry(scene.instrument).detector.vidicon
    if vidicon is None or vidicon.star_broadening is None:
        return None
    broadening = vidicon.star_broadening
    clear_zero_point, _domain = resolve_star_flux_zero_point(scene.instrument)
    return CoreBroadening(
        peak_dn_per_flux=broadening.linear_peak_dn_per_s_vmag0 / clear_zero_point,
        onset_peak_dn=broadening.onset_peak_dn,
        slope_px2_per_dn=broadening.slope_px2_per_dn,
    )


def star_broadening_margin_px(scene: Scene, grid: RenderGrid, psf_sigma: float) -> int:
    """How far past the frame a bright star's broadening carries its light, in detector pixels.

    The foreground dims a star's light before the camera spreads it.  A plane holding the
    foreground in front of a star must therefore reach as far past the frame as the spread
    does.  The reach is that of a star as bright as any in the scene's sky or star catalog
    (magnitude :data:`~spindoctor.sim.render.radiance.sky.SKY_BRIGHT_CUTOFF_MAG`), at the
    scene's exposure and filter, plus the one cell of its bilinear deposit.  A scene that
    has neither a body nor a ring system has no foreground to dim a star, so its reach is
    0.

    Parameters:
        scene: The typed scene.
        grid: The render grid of the planes.
        psf_sigma: The scene PSF core sigma in detector pixels, 0 for no PSF.

    Returns:
        The reach, 0 for a camera that does not broaden a star or a scene that has neither
        a body nor a ring system.
    """
    broadening = _star_broadening(scene)
    if broadening is None or (not scene.bodies and scene.ring_system is None):
        return 0
    zero_point, _domain = _star_zero_point(scene)
    flux = total_flux_for_vmag(
        SKY_BRIGHT_CUTOFF_MAG, zero_point=zero_point, exposure_sec=resolve_integration_sec(scene)
    )
    reach = broadening_reach(grid, psf_sigma, broadening, flux)
    return 0 if reach <= 0.0 else math.ceil(grid.to_detector(reach)) + 1


def _nominal_read_noise(instrument: str | None, domain: str, *, binning: int) -> float:
    """The camera's nominal per-pixel read noise for the faint-sky cutoff.

    Read from the instrument's detector defaults regardless of whether the scene enables
    read noise -- the cutoff asks whether a star could ever clear the camera's
    noise floor, a physical property of the detector.  A binned readout mode's
    published read noise replaces the native one.

    Parameters:
        instrument: The sim instrument name.
        domain: The zero point's unit domain ('electrons' or 'dn').
        binning: The scene's readout-mode binning factor.

    Returns:
        The nominal read noise in the zero point's unit domain.
    """
    detector_defaults = resolve_detector_defaults(instrument, binning)
    if domain == 'dn':
        vidicon = detector_defaults.vidicon
        # A DN zero point is a vidicon's, and the catalog requires a vidicon's chain.
        assert vidicon is not None
        return float(stable_hypot(vidicon.read_noise_line_dn, vidicon.read_noise_pixel_dn))
    # An electron zero point is a CCD's, and the catalog requires a CCD's read noise.
    assert detector_defaults.read_noise_e is not None
    return detector_defaults.read_noise_e


def compose_scene_radiance(frame: SimFrame) -> None:
    """Compose the scene's noise-free radiance into the frame in place.

    The stage runs its sub-steps in order: the pointing error, the placement of the bodies
    and the ring system, the compositing of both far to near, the point sources (the
    background sky and the catalog stars) as the bodies and rings leave them, the per-class
    layers when the settings call for differential smear, and the truth.

    Parameters:
        frame: The frame whose signal plane is composed in place; its
            ``truth`` dict receives the renderer output metadata (``stars``,
            ``bodies``, ``ring_features``, ``inventory``, ``star_info``,
            ``body_masks``, ``ring_masks``, ``order_near_to_far``,
            ``body_index_map``, ``body_mask_map``, ``body_occlusion``), and its
            ``layers`` receive the per-class radiance when the frame's settings call
            for differential smear.  On the scene editor's fast preview (the frame's
            ``settings.preview``), each body's limb is drawn without anti-aliasing
            supersampling.  The scene is drawn across the frame's margin as well as
            the frame; the truth describes the frame alone, its per-pixel arrays cut
            to the frame.
    """
    streams = _radiance_streams(frame.scene)
    # The planes are on the frame's render grid and extend ``margin`` pixels past
    # the frame on each side.  Every scene length (offsets, centers, radii, PSF
    # sigmas, anti-aliasing widths) converts to render pixels through the grid, and
    # the box downsample after optics returns the image to the detector grid.
    # Positions stay frame positions, and each renderer is told the margin and
    # paints into it too.
    pointing = scene_pointing(frame.scene, frame.grid)
    bodies = _place_bodies(frame, pointing)
    # The ring system is rendered before the bodies are painted so that its pixels
    # can go into the stack at their own depth, between the bodies.
    ring_maps = _place_ring_system(frame, pointing, spokes_seed=streams.ring_spokes, bodies=bodies)
    differential = frame.settings.differential_smear
    composite = composite_stack(
        frame,
        bodies,
        ring_maps,
        pointing=pointing,
        body_streams_seed=streams.bodies,
        keep_steps=differential,
    )
    star_list, star_info = _occluded_point_sources(
        frame.point_e, frame, composite, pointing=pointing, streams=streams
    )
    if differential:
        frame.layers = _radiance_layers(frame, composite, pointing=pointing, streams=streams)
    _record_truth(frame, bodies, composite, star_list=star_list, star_info=star_info)


def _occluded_point_sources(
    plane: NDArrayFloatType,
    frame: SimFrame,
    composite: Composite,
    *,
    pointing: Pointing,
    streams: _RadianceStreams,
) -> tuple[list[MutableStar], list[dict[str, Any]]]:
    """Render the point sources into a plane as the foreground leaves them.

    The foreground dims the point sources: each opaque body scales them by the part of the
    pixel left open, and each translucent ring or halo by its transmission.  The
    camera's broadening of a bright star is a detector response, so it spreads the light
    delivered by a star.  The plane is therefore rendered without the broadened stars,
    and the foreground dims it.  The held stars are deposited spread afterward, each with
    the flux left by its bare deposit.  A star behind a body then leaves the sky past the
    body's limb dark, and a star beside it keeps all its delivered flux.

    Parameters:
        plane: The point-source plane on the frame's grid, deposited into in place.
        frame: The frame, which carries the scene, the settings, and the margin.
        composite: The composite's record.
        pointing: The render's pointing error.
        streams: The stage's stream seeds.

    Returns:
        The rendered star records and the star hit-test entries.
    """
    held: list[LateDeposit] = []
    star_list, star_info = _render_point_sources(
        plane, frame, pointing=pointing, streams=streams, late=held
    )
    occlude_point_sources(plane, composite)
    if held:
        deposit_late(
            plane,
            held,
            point_source_transmission(composite, plane.shape),
            grid=frame.grid,
            psf_sigma=frame.settings.psf_sigma,
            broadening=_star_broadening(frame.scene),
            margin=frame.margin,
        )
    return star_list, star_info


def _render_point_sources(
    plane: NDArrayFloatType,
    frame: SimFrame,
    *,
    pointing: Pointing,
    streams: _RadianceStreams,
    late: list[LateDeposit],
) -> tuple[list[MutableStar], list[dict[str, Any]]]:
    """Deposit the background sky and the catalog stars into a point-source plane.

    Stars are point sources; the render's PSF (an explicit optics.psf block, the
    navigator-matched form, or the instrument-defaults kernel) is their only
    convolution.  Without a PSF a star is its bilinear deposit, at most 2 x 2 pixels at
    oversample 1 (the undersampled limit), and the recorded sigma is then 0.0, the
    rendered extent of an unconvolved deposit.  Recording the navigator's configured
    sigma instead would falsely mark the scene as PSF-matched in the truth metadata,
    hiding a real render-versus-navigate mismatch from any floor-integrity check that
    reads it.  The photometric zero point and its unit domain (electrons for a CCD, DN
    for the vidicon) set the flux each star deposits.

    Parameters:
        plane: The point-source plane on the frame's grid, deposited into in place.
        frame: The frame, which carries the scene, the settings, and the margin.
        pointing: The render's pointing error; the roll turns every star about the
            frame center and the boresight shift moves it.
        streams: The stage's stream seeds.
        late: The list that takes the deposits of the broadened stars, held back.

    Returns:
        The rendered star records and the star hit-test entries.
    """
    scene = frame.scene
    psf_sigma = frame.settings.psf_sigma
    _render_sky(
        plane,
        scene,
        psf_sigma=psf_sigma,
        grid=frame.grid,
        seed=streams.background_stars,
        margin=frame.margin,
        shift=(pointing.shift_v, pointing.shift_u),
        late=late,
    )
    zero_point, _domain = _star_zero_point(scene)
    _plane, star_list, star_info = render_stars(
        plane,
        scene.stars or (),
        pointing.shift_v,
        shift_u=pointing.shift_u,
        zero_point=zero_point,
        exposure_sec=resolve_integration_sec(scene),
        psf_sigma=psf_sigma,
        grid=frame.grid,
        color_mag_per_bv=float(
            declared_value(scene.detector or DetectorOverride(), 'star_color_mag_per_bv')
        ),
        rotation_deg=pointing.roll_deg,
        # The scene's per-star position-scatter sigma, in detector pixels; the star
        # renderer converts it to the render grid with the other star lengths.
        catalog_scatter_px=float(declared_value(scene, 'star_catalog_scatter_px')),
        catalog_scatter_seed=streams.catalog_scatter,
        margin=frame.margin,
        smear_vu=(0.0, 0.0) if scene.star_smear is None else scene.star_smear,
        broadening=_star_broadening(scene),
        late=late,
    )
    return star_list, star_info


def _place_bodies(frame: SimFrame, pointing: Pointing) -> list[PlacedBody]:
    """Place every scene body on the render grid.

    Each body is placed by :func:`place_scene_body`.

    Parameters:
        frame: The frame, which carries the scene, the grid, and the settings.
        pointing: The render's pointing error.

    Returns:
        The placed bodies, in scene order.
    """
    return [
        place_scene_body(
            frame.scene,
            body_number,
            grid=frame.grid,
            preview=frame.settings.preview,
            pointing=pointing,
        )
        for body_number in range(len(frame.scene.bodies or ()))
    ]


def place_scene_body(
    scene: Scene, body_number: int, *, grid: RenderGrid, preview: bool, pointing: Pointing
) -> PlacedBody:
    """Place one scene body on the render grid.

    The body is resolved into its typed form with its default range, and the pointing error
    places its center (see :meth:`~spindoctor.sim.render.roll.Pointing.place`).  The roll
    also turns the body about its own center by the same angle (its orientation, the
    direction its light comes from, and everything placed on it), so the rolled body is the
    unrolled one turned with the frame, as the stars are; the body NavModel predicts the
    unrolled geometry.  The ring system's planet drawn in perspective has its rotation
    increased by the turn into the rings' view (:func:`_ring_planet_twist_deg`).  The body
    also keeps a scene mapping with its drawn values for the truth.

    Parameters:
        scene: The typed scene.
        body_number: The body's position in the scene's ``bodies`` list.
        grid: The render grid.
        preview: Whether this is the editor's fast preview.
        pointing: The render's pointing error.

    Returns:
        The placed body.
    """
    scene_body = (scene.bodies or ())[body_number]
    readout = scene_readout(scene)
    km_per_pixel = body_km_per_pixel(scene, body_number, readout)
    body = resolve_scene_body(
        scene_body
        if pointing.roll_deg == 0.0
        else roll_body(scene_body, roll_deg=pointing.roll_deg),
        index=body_number,
        instrument=scene.instrument,
        filter_name=_scene_filter(scene),
    )
    truth_params = set_mapping(body)
    range_km = body.range_km
    # Whether the navigator was told about the body, so a test sees what was planted.
    truth_params['navigable'] = bool(declared_value(body, 'navigable'))
    render_cv, render_cu = pointing.place(
        pointing.center_v if body.center_v is None else body.center_v,
        pointing.center_u if body.center_u is None else body.center_u,
        range_km=range_km,
    )
    # The recorded center is where the body is drawn: its stated center turned
    # about the frame center, then moved by the planted offset turned by the roll.
    truth_params['center_v'] = render_cv + pointing.shift_v
    truth_params['center_u'] = render_cu + pointing.shift_u
    # The Sun lights the body; the roll turns its in-plane direction with the frame.
    sun_illumination, lit_phase = scene_body.light_angles(
        scene.sun, (scene.size_v, scene.size_u), frame_rad_per_px(scene, readout)
    )
    lit_illumination = sun_illumination - pointing.roll_deg
    truth_params['illumination_angle'] = lit_illumination
    truth_params['phase_angle'] = lit_phase
    semi_a_km, semi_b_km, semi_c_km = body.semi_axes_km()
    truth_params['semi_a_km'] = semi_a_km
    truth_params['semi_b_km'] = semi_b_km
    truth_params['semi_c_km'] = semi_c_km
    render_body = scaled_body(body, center_v=render_cv, center_u=render_cu, preview=preview)
    render_body = LitBody.lit(
        render_body,
        illumination_angle=lit_illumination,
        phase_angle=lit_phase,
        photometry=resolve_body_photometry(
            render_body,
            wavelength_nm=effective_wavelength_nm(scene.instrument, _scene_filter(scene)),
            methane_band=is_methane_band(scene.instrument, _scene_filter(scene)),
            instrument=scene.instrument,
            filter_name=_scene_filter(scene),
        ),
        km_per_pixel=km_per_pixel / grid.factor,
    )
    render_body = replace(
        render_body,
        planetshine=scene_planetshine(
            scene,
            body_number,
            grid=grid,
            rad_per_px=frame_rad_per_px(scene, readout),
            roll_deg=pointing.roll_deg,
            filter_name=_scene_filter(scene),
        ),
    )
    # The camera stands one focal length from the body's center, along the line of
    # sight through the stated center turned by the roll.  The planted offset and the
    # parallax move the drawn body and not the camera's view of it.
    turned_v, turned_u = pointing.place(
        pointing.center_v if body.center_v is None else body.center_v,
        pointing.center_u if body.center_u is None else body.center_u,
        range_km=None,
    )
    render_body = replace(
        render_body,
        view=perspective_view(
            render_body,
            mode=declared_value(scene, 'camera_projection'),
            focal_px=grid.to_render(1.0 / frame_rad_per_px(scene, readout)),
            axis_dv=turned_v - grid.to_render(pointing.center_v),
            axis_du=turned_u - grid.to_render(pointing.center_u),
            grid=grid,
        ),
    )
    twist = _ring_planet_twist_deg(scene, body_number, render_body.view, roll_deg=pointing.roll_deg)
    if twist != 0.0:
        render_body = replace(
            render_body, rotation_z=float(declared_value(render_body, 'rotation_z')) + twist
        )
        truth_params['rotation_z'] = render_body.rotation_z
    return PlacedBody(
        index=body_number,
        body=render_body,
        truth=truth_params,
    )


def _ring_planet_twist_deg(
    scene: Scene, body_number: int, view: BodyView | None, *, roll_deg: float
) -> float:
    """The turn that gives the ring system's planet the frame of the ring system's view.

    The planet stands at the ring center, so the rings' pinhole view is the view from the
    planet's camera.  The planet's observer frame and the frame of that view differ by a
    turn about the line of sight
    (:func:`~spindoctor.sim.shared.ring_projection.ring_view_twist_deg`).  Adding the turn
    to the planet's in-plane rotation puts its pole on the ring pole.  A planet drawn
    orthographically needs only its stated rotation.

    Parameters:
        scene: The typed scene.
        body_number: The body's position in the scene's ``bodies`` list.
        view: The pinhole camera used to draw the body, or None for an orthographic
            drawing.
        roll_deg: The render's roll, in degrees, added to the rings' node angle.

    Returns:
        The angle in degrees to add to the body's ``rotation_z``: 0 for every body other
        than the ring system's planet, and for that planet drawn orthographically.
    """
    ring_system = scene.ring_system
    if view is None or ring_system is None or ring_system.planet is None:
        return 0.0
    body = (scene.bodies or ())[body_number]
    if body.name_at(body_number).upper() != ring_system.planet.upper():
        return 0.0
    geometry = ring_system.geometry
    return ring_view_twist_deg(
        RingProjection(
            float(geometry.opening_deg_obs),
            float(declared_value(geometry, 'node_deg')) + roll_deg,
            distance=view.focal,
            axis_dv=view.axis_dv,
            axis_du=view.axis_du,
        )
    )


def _place_ring_system(
    frame: SimFrame, pointing: Pointing, *, spokes_seed: int, bodies: list[PlacedBody]
) -> RingSystemMaps | None:
    """Place the ring system on the render grid and render its per-pixel maps.

    The pointing error places the system's center as it places a body's, the
    parallax taken at the system's range (see
    :meth:`~spindoctor.sim.render.roll.Pointing.place`), and the roll adds to the node
    angle, which turns the whole projected pattern.  A perspective view looks at the
    ring center along the line of sight through its stated position turned by the
    roll, which turns the frame about the optical axis; the planted offset and the
    parallax move the drawn system as they move every other object, so the system
    predicted by the navigator and the one drawn differ by the planted pointing alone.
    The scene's Sun lights the system, turned by the roll as a body's light is, and the
    system's planet casts its shadow on it, along the lines of sight the view draws.

    Parameters:
        frame: The frame, which carries the scene, the grid, and the margin.
        pointing: The render's pointing error.
        spokes_seed: The spoke field's realization sub-seed.
        bodies: The placed bodies, whose view the ring system's planet takes.

    Returns:
        The rendered maps, or None for a scene without a ring system.
    """
    scene = frame.scene
    if scene.ring_system is None:
        return None
    ring_system = drawn_ring_system(scene.ring_system, random_seed=int(scene.random_seed))
    geometry = ring_system.geometry
    node_deg = float(declared_value(geometry, 'node_deg'))
    if pointing.roll_deg != 0.0:
        node_deg += pointing.roll_deg
    range_km = ring_system.range_km
    stated_v = float(value_or(geometry.center_v, pointing.center_v))
    stated_u = float(value_or(geometry.center_u, pointing.center_u))
    render_center_v, render_center_u = pointing.place(stated_v, stated_u, range_km=float(range_km))
    sun = scene.sun
    illumination_deg = 0.0 if sun is None else float(declared_value(sun, 'illumination_angle'))
    phase_deg = 0.0 if sun is None else float(declared_value(sun, 'phase_angle'))
    projection = RingProjection(float(geometry.opening_deg_obs), node_deg)
    readout = scene_readout(scene)
    grid = frame.grid
    turned_v, turned_u = pointing.place(stated_v, stated_u, range_km=None)
    axis_dv = turned_v - grid.to_render(pointing.center_v)
    axis_du = turned_u - grid.to_render(pointing.center_u)
    focal_det = 1.0 / frame_rad_per_px(scene, readout)
    mode = declared_value(scene, 'camera_projection')
    # The system takes the rule of the bodies.  The rule reads what the navigator's view
    # of the system carries, the reach of its navigable features and a fixed supersampling,
    # so the drawing and the prediction pick the same projection.  A moonlet or a feature
    # that the navigator is not told about does not change it.
    navigable = tuple(f for f in ring_system.features or () if f.navigable is True)
    in_perspective = uses_perspective(
        mode,
        reach_px=ring_system_reach_px(
            navigable,
            km_per_pixel=ring_km_per_pixel(scene, readout),
            height_shift=ring_height_shift(float(geometry.opening_deg_obs), focal_det),
        ),
        offset_px=grid.to_detector(math.hypot(axis_dv, axis_du)),
        focal_px=focal_det,
        supersampling=supersampling_scale(1.0),
        tolerance_px=RING_EDGE_TOLERANCE_PX if navigable else None,
    )
    if in_perspective:
        projection = RingProjection(
            float(geometry.opening_deg_obs),
            node_deg,
            distance=grid.to_render(focal_det),
            axis_dv=axis_dv,
            axis_du=axis_du,
        )
    # The margin moves the frame's first pixel into the planes.
    margin = frame.margin
    return render_ring_system(
        frame.signal.shape,
        ring_system,
        center_v=render_center_v + (pointing.shift_v + margin),
        center_u=render_center_u + (pointing.shift_u + margin),
        projection=projection,
        illumination_angle_deg=illumination_deg - pointing.roll_deg,
        phase_angle_deg=phase_deg,
        planet=_ring_planet(scene, frame.grid, bodies),
        km_per_pixel=ring_km_per_pixel(scene, readout),
        time=value_or(scene.time_tdb, 0.0),
        epoch=float(declared_value(scene, 'ring_epoch')),
        grid=frame.grid,
        spokes_seed=spokes_seed,
    )


def _ring_planet(scene: Scene, grid: RenderGrid, bodies: list[PlacedBody]) -> RingPlanet | None:
    """Return the ring system's planet, in render-grid units.

    The scene's rules put the planet at the ring system's center, with its pole on the
    ring pole and a circular equator, so its polar semi-axis ``semi_a_km`` and its
    equatorial semi-axis ``semi_b_km`` give it whole.  The planet is drawn in the frame of
    the rings' view (:func:`place_scene_body`), so the only other value needed for its
    shadow is its pinhole camera.

    Parameters:
        scene: The scene.
        grid: The render grid.
        bodies: The placed bodies, whose view the planet takes.

    Returns:
        The planet, or None unless the ring system gives one.
    """
    ring_system = scene.ring_system
    if ring_system is None or ring_system.planet is None:
        return None
    name = ring_system.planet.upper()
    for index, body in enumerate(scene.bodies or ()):
        if body.name_at(index).upper() == name:
            semi_a, semi_b, _ = body.semi_axes_px(
                body_km_per_pixel(scene, index, scene_readout(scene))
            )
            shape = Spheroid(
                equatorial_radius=grid.to_render(semi_b), polar_radius=grid.to_render(semi_a)
            )
            placed = next(item for item in bodies if item.index == index)
            return RingPlanet(name=name, shape=shape, view=placed.body.view)
    raise AssertionError(f'the scene rules require the ring planet {name!r} as a body')


def _radiance_layers(
    frame: SimFrame,
    composite: Composite,
    *,
    pointing: Pointing,
    streams: _RadianceStreams,
) -> RadianceLayers:
    """Draw the radiance of each class of object by itself, for differential smear.

    Each layer is drawn with the composite's geometry and depth order, so its
    occlusion matches the composite.  The star layer must be pixel-identical to the
    point-source plane (same scatter sigma and seed included): differential smear
    replaces the point-source plane with this layer, so a difference here would undo
    the matching effect for smeared-star scenes.

    Parameters:
        frame: The frame, whose planes give the layers' grid and margin.
        composite: The composite's record, with its steps kept.
        pointing: The render's pointing error.
        streams: The stage's stream seeds.

    Returns:
        The per-class layers.
    """
    stars_layer = np.zeros(frame.signal.shape, dtype=np.float64)
    _occluded_point_sources(stars_layer, frame, composite, pointing=pointing, streams=streams)
    bodies_layer, rings_layer = bodies_and_rings_layers(
        frame, composite, pointing=pointing, body_streams_seed=streams.bodies
    )
    return RadianceLayers(stars=stars_layer, bodies=bodies_layer, rings=rings_layer)


def _record_truth(
    frame: SimFrame,
    bodies: list[PlacedBody],
    composite: Composite,
    *,
    star_list: list[MutableStar],
    star_info: list[dict[str, Any]],
) -> None:
    """Record the frame's truth metadata, its per-pixel arrays cut to the frame.

    Parameters:
        frame: The frame whose truth is updated in place.
        bodies: The placed bodies, in scene order.
        composite: The composite's record.
        star_list: The rendered star records.
        star_info: The star hit-test entries.
    """
    frame_box = frame.frame_box
    # The ring system's visibly composited pixels, as the single entry of
    # the ring-mask truth list (the adversarial feature loci and the GUI's
    # click mapping consume it).
    ring_masks: list[NDArrayBoolType] = []
    ring_apply = composite.ring_apply
    if ring_apply is not None and ring_apply[frame_box].any():
        ring_masks.append(_in_frame(ring_apply, frame_box))
    frame.truth.update(
        {
            'stars': star_list,
            'bodies': composite.body_truth,
            'ring_features': _ring_feature_truth(frame.scene),
            'inventory': composite.inventory,
            'star_info': star_info,
            'body_masks': [_in_frame(composite.masks[body.index], frame_box) for body in bodies],
            'ring_masks': ring_masks,
            'order_near_to_far': composite.order_near_to_far,
            'body_index_map': _in_frame(composite.index_map, frame_box),
            'body_mask_map': {
                name: _in_frame(mask, frame_box) for name, mask in composite.rendered
            },
            'body_occlusion': _body_occlusion_truth(
                [(name, mask[frame_box]) for name, mask in composite.rendered]
            ),
        }
    )


def _orbit_error_truth(error: Any) -> dict[str, Any]:
    """A feature's planted orbit error as a plain mapping that serializes to JSON.

    Parameters:
        error: The feature's orbit error block.

    Returns:
        Each field that is set, with the extra modes and the edge wave as mappings.
    """
    plain = {
        item.name: getattr(error, item.name)
        for item in dataclasses.fields(error)
        if getattr(error, item.name) is not None
    }
    for key in ('extra_modes', 'edge_wave'):
        if key in plain:
            plain[key] = set_mapping(error)[key]
    return plain


def _ring_feature_truth(scene: Scene) -> list[dict[str, Any]]:
    """The ring-system feature truth: each feature's identity, navigability, and error.

    The per-feature applied orbit error is the planted ephemeris misplacement the
    navigator must absorb, recorded for the recovery harnesses.  The structure is the
    feature's planted arc, clumps, kinks, and brightness variation.  The clumps and kinks
    include every one drawn from a population.  The orbit error's extra modes and edge wave
    and the shape error are recorded as plain mappings.

    Parameters:
        scene: The typed scene.

    Returns:
        One entry per ring feature; empty for a scene without a ring system.
    """
    if scene.ring_system is None:
        return []
    truth: list[dict[str, Any]] = []
    ring_system = drawn_ring_system(scene.ring_system, random_seed=int(scene.random_seed))
    for feature in ring_system.features or ():
        error = feature.orbit_error
        truth.append(
            {
                'name': feature.name,
                'kind': feature.kind,
                'navigable': bool(declared_value(feature, 'navigable')),
                'orbit_error': {} if error is None else _orbit_error_truth(error),
                'shape_error': (
                    {} if feature.shape_error is None else set_mapping(feature.shape_error)
                ),
                'structure': {} if feature.structure is None else set_mapping(feature.structure),
            }
        )
    return truth


def _body_occlusion_truth(
    rendered_bodies: list[tuple[str, NDArrayBoolType]],
) -> dict[str, dict[str, float]]:
    """Per-body mutual-event truth measured from the rendered silhouettes.

    For each body, against the union of every NEARER body's silhouette
    (bodies rendered after it in the far-to-near compositing order):

    - ``visible_fraction``: visible pixels / unoccluded silhouette pixels.
    - ``occluded_limb_arc_deg``: the arc of the body's limb hidden by the
      occluders, measured as the occluded fraction of its silhouette-boundary
      pixels times 360.  Boundary pixels of a rasterized silhouette are
      uniform per unit arc length, so for the (near-)circular discs the
      mutual-event scenes plant this is the hidden limb arc; strongly
      elongated silhouettes weight it by arc length rather than angle.

    Ring occlusion is not counted: mutual events are body-body geometry, and
    a body's silhouette clipped by the frame edge counts its on-frame
    boundary only.

    Parameters:
        rendered_bodies: ``(name, unoccluded silhouette mask)`` per body in
            render (far-to-near) order.

    Returns:
        ``{body_name: {'visible_fraction': ..., 'occluded_limb_arc_deg': ...}}``.
    """
    occlusion: dict[str, dict[str, float]] = {}
    if not rendered_bodies:
        return occlusion
    # Suffix unions: nearer_union[i] = union of masks rendered after body i.
    nearer_union = np.zeros_like(rendered_bodies[0][1])
    nearer_by_body: list[NDArrayBoolType] = []
    for _name, mask in reversed(rendered_bodies):
        nearer_by_body.append(nearer_union.copy())
        nearer_union = nearer_union | mask
    nearer_by_body.reverse()

    for (name, mask), nearer in zip(rendered_bodies, nearer_by_body, strict=True):
        unoccluded = int(np.count_nonzero(mask))
        if unoccluded == 0:
            occlusion[name] = {'visible_fraction': 1.0, 'occluded_limb_arc_deg': 0.0}
            continue
        visible = int(np.count_nonzero(mask & ~nearer))
        boundary = mask & ~ndimage.binary_erosion(mask)
        boundary_total = int(np.count_nonzero(boundary))
        boundary_occluded = int(np.count_nonzero(boundary & nearer))
        arc_deg = 360.0 * boundary_occluded / boundary_total if boundary_total else 0.0
        occlusion[name] = {
            'visible_fraction': visible / unoccluded,
            'occluded_limb_arc_deg': arc_deg,
        }
    return occlusion


def sky_star_faint_cutoff_mag(scene: Scene, *, psf_sigma: float) -> float:
    """The faint magnitude at which a scene's background sky stars stop.

    The cutoff is where a star's total flux equals the camera's nominal read noise over
    the star's PSF core
    (:func:`~spindoctor.sim.render.radiance.sky.faint_sky_cutoff_mag`).  The flux
    comes from the camera's star zero point, scaled by the scene filter's throughput,
    and the frame's integration time.  The core's sigma is the render's PSF sigma, zero
    for an unblurred frame, which gives the one-pixel core.  The core covers
    ``2 pi sigma**2`` pixels, and at least one.  The read noise is the camera's
    published value for the scene's readout mode, whether or not the scene enables read
    noise, and at least 1 (electron, or DN on the vidicon).

    Parameters:
        scene: The typed scene.
        psf_sigma: The render's PSF sigma
            (:attr:`~spindoctor.sim.render.settings.RenderSettings.psf_sigma`).

    Returns:
        The faint cutoff magnitude.
    """
    instrument = scene.instrument
    zero_point, domain = _star_zero_point(scene)
    binning = scene_binning(scene)
    return faint_sky_cutoff_mag(
        zero_point=zero_point,
        exposure_sec=resolve_integration_sec(scene),
        read_noise=_nominal_read_noise(instrument, domain, binning=binning),
        psf_sigma=psf_sigma,
    )


def _render_sky(
    plane: NDArrayFloatType,
    scene: Scene,
    *,
    psf_sigma: float,
    grid: RenderGrid,
    seed: int,
    margin: int,
    shift: tuple[float, float],
    late: list[LateDeposit],
) -> None:
    """Render the background-sky star field into a point-source plane in place.

    Reads the scene ``sky_counts`` block (absent = no sky).  The faint cutoff
    (:func:`sky_star_faint_cutoff_mag`) is derived from the camera's nominal read noise
    and the scene PSF core, so the count integral stops where a star drops below the
    sky background.  The planted roll turns the field about the frame center and the
    shift then moves it, as for every other object.

    Parameters:
        plane: The render grid's point-source plane to deposit into.
        scene: The typed scene.
        psf_sigma: The render's PSF sigma in detector pixels.
        grid: The render grid of ``plane``.
        seed: The sky realization sub-seed.
        margin: How many pixels the plane extends past the frame on each side.
        shift: The planted offset turned by the roll, ``(v, u)`` on the render grid
            (see :func:`~spindoctor.sim.render.roll.boresight_shift`), so the roll
            turns the field about the boresight.
        late: The list that takes the deposits of the broadened stars, held back.
    """
    sky = scene.sky_counts
    if sky is None:
        return
    zero_point, _ = _star_zero_point(scene)
    integration_sec = resolve_integration_sec(scene)
    cutoff = sky_star_faint_cutoff_mag(scene, psf_sigma=psf_sigma)
    law_a, law_b = sky.count_law()
    render_sky_counts(
        plane,
        seed=seed,
        a=law_a,
        b=law_b,
        density_factor=float(declared_value(sky, 'density_factor')),
        # A binned frame pixel spans binning native pixels on a side.
        pixel_scale_arcsec=math.degrees(frame_rad_per_px(scene, scene_readout(scene))) * 3600.0,
        faint_cutoff_mag=cutoff,
        zero_point=zero_point,
        exposure_sec=integration_sec,
        diffuse_flux_per_px=float(declared_value(sky, 'diffuse_e_per_px')),
        grid=grid,
        psf_sigma=psf_sigma,
        bright_limit_mag=sky.bright_limit_vmag,
        rotation_deg=float(declared_value(scene, 'offset_rotation_deg')),
        margin=margin,
        shift_v=shift[0],
        shift_u=shift[1],
        broadening=_star_broadening(scene),
        late=late,
    )


def _in_frame(array: Any, frame_box: tuple[slice, slice]) -> Any:
    """A contiguous copy of the frame's part of a per-pixel array.

    Parameters:
        array: A per-pixel array over the frame and its margin.
        frame_box: The array's rows and columns that hold the frame.

    Returns:
        The frame's pixels, as an array of their own.
    """
    return np.ascontiguousarray(array[frame_box])
