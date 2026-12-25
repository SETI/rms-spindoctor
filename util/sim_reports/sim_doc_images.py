"""Render the documentation example images for the simulator chapters.

Run as ``python -m util.sim_reports.sim_doc_images`` (no holdings or SPICE
needed -- everything is rendered in-process).  It writes two galleries of
viewable PNGs:

* ``docs/dev_guide/_sim_images/`` -- illustrative scenes for the simulator
  developer-guide chapter (one per scene ingredient: ellipsoid vs mesh body,
  craters, crescent, rings, stars, multi-body, detector noise, stray light, and
  a composite frame).  These are ``sim_params`` dicts chosen to show one feature each.
  Most are built in this module.  The ring panels ``ring_edge_wave_gap``, ``ring_mmode``,
  ``ring_spokes``, and ``ring_moonlet_propeller`` take their geometry from the catalog
  scenes in ``tests/integration/sim_scenes/ring_system/``.  Edit those YAMLs to change the
  geometry and ``_GUI_GALLERY`` to change a panel's export settings.

* ``docs/simulator_report/_scene_images/`` -- the *actual* catalog scenes the
  sensitivity report discusses (rendered from their YAML), so a reader sees the
  frames behind each measurement.

Each gallery also gets a ``NOTES.md`` describing how to regenerate it, so the
images can be rebuilt if the renderer changes.  The PNGs are committed assets
(Sphinx embeds them directly); rerun this module and review the diff after any
change that alters rendering.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
from tests.integration.checkout_guard import require_checkout_package
from util.ring_frame import PLANET_NORMAL_ALBEDO

from spindoctor.sim.instruments.resolvers import resolve_frame_rad_per_px
from spindoctor.sim.png_export import render_scene_png
from spindoctor.sim.scene.io import load_sim_scene
from spindoctor.sim.scene.validate import validate_sim_params

_DOCS = Path(__file__).parent.parent.parent / 'docs'
_GUI_DIR = _DOCS / 'dev_guide' / '_sim_images'
_SCENES_ROOT = Path(__file__).parents[2] / 'tests' / 'integration' / 'sim_scenes'
_REPORT_DIR = _DOCS / 'simulator_report' / '_scene_images'

_COISS = 'coiss_nac'
_NAC_RAD_PER_PX = resolve_frame_rad_per_px(_COISS, 1)

# The scale at a gallery body that leaves out its range (km/px).  A later body of the same scene
# sits a fraction farther, so that the list order is the order of distance.
_KM_PER_PX = 10.0
_ORDER_STEP = 1.0e-3

# No gallery image is larger than this on either axis, in pixels.
_MAX_IMAGE_PX = 1024


def _gallery_upscale(params: dict[str, Any]) -> int:
    """The integer magnification of a gallery image: 2, or 1 when 2 would pass the size cap.

    Parameters:
        params: The scene's ``sim_params``, with ``size_v`` and ``size_u``.

    Returns:
        The magnification passed to ``render_scene_png``.
    """
    return 2 if 2 * max(int(params['size_v']), int(params['size_u'])) <= _MAX_IMAGE_PX else 1


# The scale at the planet of the WAC ring-shadow panel, read out summed 2 by 2, at 5,600,000 km.
_WAC_BINNED_KM_PER_PX = 5600000.0 * resolve_frame_rad_per_px('coiss_wac', 2)

# Saturn face-on at 1,300 km/px, the scale of the developer guide's ring and composite
# panels (the report's ring panel is the 20 km/px planted_offset_ring scene): the radii come
# from the body-shape table (polar 54,364 km, equatorial 60,268 km) and the range from the
# NAC plate scale.
_SATURN_FACE_ON_RANGE_KM = 216666667.0
_SATURN_FACE_ON_KM_PER_PX = _SATURN_FACE_ON_RANGE_KM * _NAC_RAD_PER_PX
_SATURN_FACE_ON: dict[str, Any] = {
    'name': 'SATURN',
    'center_v': 110.0,
    'center_u': 110.0,
    'semi_a_km': 41.818 * _SATURN_FACE_ON_KM_PER_PX,
    'semi_b_km': 46.36 * _SATURN_FACE_ON_KM_PER_PX,
    'semi_c_km': 46.36 * _SATURN_FACE_ON_KM_PER_PX,
    'sub_observer_lat_deg': 90.0,
    'rotation_z': 180.0,
    'range_km': _SATURN_FACE_ON_RANGE_KM,
    'normal_albedo': PLANET_NORMAL_ALBEDO,
}


def _catalog_scene(rel_path: str) -> dict[str, Any]:
    """Return a catalog scene's sim_params for the gallery.

    Parameters:
        rel_path: The scene file's path below the integration scene root.

    Returns:
        The scene as loaded, with its planted offset set to zero and its ``expected``
        block dropped.
    """
    params = dict(load_sim_scene(_SCENES_ROOT / rel_path))
    params.pop('expected', None)
    params.update({'offset_v': 0.0, 'offset_u': 0.0, 'offset_rotation_deg': 0.0})
    return params


def _scene(bodies: list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
    """Build a minimal coiss_nac sim_params scene around a body list."""
    params: dict[str, Any] = {
        'size_v': 220,
        'size_u': 220,
        'instrument': _COISS,
        'random_seed': 7,
        'offset_v': 0.0,
        'offset_u': 0.0,
        'noise': {'poisson': True, 'read_noise_dn': 3.0},
        # CL1+GRN for 0.26 s: the filter and median exposure of the real NAC frames of Rhea
        # behind artifact_sweep/disc_structured_loss.yaml.
        'detector': {'filter': 'CL1+GRN'},
        'exposure_sec': 0.26,
        'bodies': bodies,
        'sun': {'illumination_angle': 25.0, 'phase_angle': 35.0},
    }
    params.update(extra)
    return params


def _ellipsoid(
    *,
    index: int = 0,
    semi_a_px: float = 80.0,
    semi_b_px: float = 60.0,
    semi_c_px: float = 55.0,
    range_km: float | None = None,
    **over: Any,
) -> dict[str, Any]:
    """A body entry drawn at the given size on the frame, stating its size and range in km.

    Parameters:
        index: The body's position in the scene's ``bodies`` list, which steps the scale of
            a body that leaves out its range.
        semi_a_px: Semi-axis a as drawn on the frame, in pixels.
        semi_b_px: Semi-axis b as drawn on the frame, in pixels.
        semi_c_px: Semi-axis c as drawn on the frame, in pixels.
        range_km: The body's range, in km; a body without one sits where a pixel spans
            ``_KM_PER_PX`` km, stepped by its list position.
        over: Further body keys, which replace the defaults.

    Returns:
        The entry.
    """
    if range_km is None:
        km_per_px = _KM_PER_PX * (1.0 + _ORDER_STEP * index)
        range_km = km_per_px / _NAC_RAD_PER_PX
    else:
        km_per_px = range_km * _NAC_RAD_PER_PX
    body = {
        'name': 'BODY',
        'center_v': 110.0,
        'center_u': 110.0,
        'semi_a_km': semi_a_px * km_per_px,
        'semi_b_km': semi_b_px * km_per_px,
        'semi_c_km': semi_c_px * km_per_px,
        'range_km': range_km,
        # Rhea's albedo at 30 degrees of phase, as in mutual_event/mutual_half.yaml; the
        # exposure above is that of the Rhea disc scene, which takes the same albedo by name.
        'normal_albedo': 0.514093,
    }
    body.update(over)
    return body


def _mesh(**over: Any) -> dict[str, Any]:
    """A polyhedral-mesh body entry; ``over`` takes the keys of :func:`_ellipsoid`."""
    sizes = ('index', 'semi_a_px', 'semi_b_px', 'semi_c_px', 'range_km')
    body = _ellipsoid(**{key: over.pop(key) for key in sizes if key in over})
    body.update(
        {
            'shape_model': 'polyhedral_mesh',
            'mesh_lumpiness': 0.4,
            'mesh_seed': 3,
            # Fine enough that flat-shaded facets do not show at gallery size.
            'mesh_n_lat': 64,
            'mesh_n_lon': 128,
            'pose_euler_deg': [10.0, 35.0, 0.0],
        }
    )
    body.update(over)
    return body


def _scatter_stars(
    count: int,
    seed: int,
    *,
    size: int = 220,
    vmag_lo: float = 6.14,
    vmag_hi: float = 9.14,
    margin: float = 8.0,
) -> list[dict[str, Any]]:
    """Return a deterministic spread of explicit bright catalog stars.

    Under the flux-normalized star model a faint sky-count field sits at the
    read-noise floor, so a legible star-field panel is built from explicit
    bright stars (a few hundred DN each) scattered across the frame rather than
    a dense faint sky.  The draw is seeded, so the panel is reproducible.

    Parameters:
        count: Number of stars to scatter.
        seed: Seed for the reproducible position / magnitude draw.
        size: Frame edge length in pixels (stars land inside a margin of it).
        vmag_lo: Bright end of the magnitude draw.
        vmag_hi: Faint end of the magnitude draw.
        margin: Keep-out border in pixels so no star clips the frame edge.

    Returns:
        A list of ``{name, v, u, vmag}`` star dicts.
    """
    rng = np.random.default_rng(seed)
    stars: list[dict[str, Any]] = []
    for i in range(count):
        stars.append(
            {
                'name': f'S{i}',
                'v': round(float(rng.uniform(margin, size - margin)), 1),
                'u': round(float(rng.uniform(margin, size - margin)), 1),
                'vmag': round(float(rng.uniform(vmag_lo, vmag_hi)), 2),
            }
        )
    return stars


# (filename, sim_params, render kwargs) for the developer-guide gallery.
_GUI_GALLERY: list[tuple[str, dict[str, Any], dict[str, Any]]] = [
    ('ellipsoid_body', _scene([_ellipsoid()]), {'gamma': 1.1}),
    ('mesh_body', _scene([_mesh()]), {'gamma': 1.1}),
    # Gouraud shading on the coarse default tessellation: it smooths the facets
    # inside the silhouette, while the silhouette itself stays a polygon.
    (
        'mesh_body_gouraud',
        _scene([_mesh(shading='gouraud', mesh_n_lat=16, mesh_n_lon=32)]),
        {'gamma': 1.1},
    ),
    (
        'body_craters',
        _scene([_ellipsoid(semi_b_px=75.0, crater_fill=0.5, crater_max_radius=0.3)]),
        {'gamma': 1.1},
    ),
    (
        'crescent_body',
        _scene(
            [_mesh()],
            sun={'illumination_angle': 25.0, 'phase_angle': 130.0},
            # CL1+CL2 for 0.68 s, from algorithmic_invariants/planted_offset_blob_mesh_crescent.
            exposure_sec=0.68,
            detector={'filter': 'CL1+CL2'},
        ),
        {'gamma': 1.4},
    ),
    (
        'topographic_limb',
        _scene([_ellipsoid(limb_relief_rms=0.03, limb_relief_corr_deg=12.0)]),
        {'gamma': 1.1},
    ),
    (
        'ragged_terminator',
        _scene(
            [_ellipsoid(limb_relief_rms=0.035, limb_relief_corr_deg=10.0)],
            sun={'illumination_angle': 25.0, 'phase_angle': 125.0},
            # CL1+CL2 for 0.68 s, from algorithmic_invariants/planted_offset_blob_mesh_crescent.
            exposure_sec=0.68,
            detector={'filter': 'CL1+CL2'},
        ),
        {'gamma': 1.4},
    ),
    (
        'haze_limb_body',
        _scene(
            [
                _ellipsoid(
                    semi_a_px=85.0,
                    semi_b_px=85.0,
                    semi_c_px=85.0,
                    atmosphere={'scale_height_km': 8.0 * _KM_PER_PX, 'tau_ref': 3.0, 'g': 0.6},
                )
            ],
            sun={'illumination_angle': 90.0, 'phase_angle': 40.0},
            # The exposure of atmosphere/titan_haze_limb.yaml, which states no filter.
            exposure_sec=0.25,
            detector={},
        ),
        {'gamma': 1.2},
    ),
    (
        'haze_crescent_horns',
        _scene(
            [
                _ellipsoid(
                    semi_a_px=85.0,
                    semi_b_px=85.0,
                    semi_c_px=85.0,
                    atmosphere={'scale_height_km': 8.0 * _KM_PER_PX, 'tau_ref': 3.0, 'g': 0.75},
                )
            ],
            sun={'illumination_angle': 90.0, 'phase_angle': 150.0},
            # The exposure of atmosphere/titan_crescent_horns.yaml, which states no filter.
            exposure_sec=0.0735,
            detector={},
        ),
        {'gamma': 1.5},
    ),
    (
        'banded_transit',
        _scene(
            [
                _ellipsoid(
                    # Saturn's law, as regression/banded_planet_transit.yaml: Minnaert with k 0.85
                    # and the coefficient measured at this phase, 0.5408 at 25 degrees (linear
                    # between the 15 to 30 degree bin's 0.549 at 22.5 and the 30 to 45 degree
                    # bin's 0.500 at 37.5).
                    photometric_law='minnaert',
                    minnaert_k=0.85,
                    normal_albedo=0.5408,
                    semi_a_px=90.0,
                    semi_b_px=90.0,
                    semi_c_px=90.0,
                    disc_texture={
                        'band_amplitude': 0.22,
                        'band_wavenumber': 8.0,
                        'storms': [
                            {
                                'lat_deg': -25.0,
                                'lon_deg': 90.0,
                                'radius_deg': 8.0,
                                'albedo_factor': 1.35,
                            }
                        ],
                    },
                    transits=[
                        {
                            'moon': {
                                'dv_px': -28.0,
                                'du_px': 36.0,
                                'radius_km': 11.0 * _KM_PER_PX,
                                'albedo_factor': 1.3,
                            }
                        },
                        {
                            'shadow': {
                                'dv_px': 10.0,
                                'du_px': -32.0,
                                'radius_km': 9.0 * _KM_PER_PX,
                                'darkness': 0.85,
                            }
                        },
                    ],
                )
            ],
            sun={'illumination_angle': 20.0, 'phase_angle': 25.0},
        ),
        {'gamma': 1.1},
    ),
    (
        'mutual_event',
        _scene(
            [
                _ellipsoid(
                    name='FAR',
                    center_v=110.0,
                    center_u=95.0,
                    semi_a_px=55.0,
                    semi_b_px=55.0,
                    semi_c_px=55.0,
                    range_km=700000.0,
                ),
                _ellipsoid(
                    name='NEAR',
                    center_v=110.0,
                    center_u=125.0,
                    semi_a_px=60.0,
                    semi_b_px=60.0,
                    semi_c_px=60.0,
                    range_km=500000.0,
                ),
            ],
            sun={'illumination_angle': 20.0, 'phase_angle': 30.0},
            # CL1+CL2 for 0.08 s, from mutual_event/mutual_half.yaml.
            exposure_sec=0.08,
            detector={'filter': 'CL1+CL2'},
        ),
        {'gamma': 1.1},
    ),
    # Saturn face-on at 1,300 km/px (range 216,666,667 km) with two of its rings at their
    # catalog radii: the dense B ring (70.8 to 90.4 px) and, outside the Cassini Division,
    # the fainter A ring (93.9 to 105.2 px).  The ring catalog gives the edges of both.
    (
        'rings',
        _scene(
            [_SATURN_FACE_ON],
            # CL1+CL2 for 0.38 s, the filter and exposure of ring_system/orbit_error_ringlet.yaml.
            exposure_sec=0.38,
            detector={'filter': 'CL1+CL2'},
            ring_system={
                'planet': 'SATURN',
                'range_km': _SATURN_FACE_ON_RANGE_KM,
                'geometry': {
                    'center_v': 110.0,
                    'center_u': 110.0,
                    'opening_deg_obs': 90.0,
                    'node_deg': 0.0,
                },
                'features': [
                    {
                        'name': 'B_RING',
                        'kind': 'ringlet',
                        'tau': 2.0,
                        'width_km': 25589.41,
                        'orbit': {'a_km': 91980.0},
                    },
                    {
                        'name': 'A_RING',
                        'kind': 'ringlet',
                        'tau': 0.7,
                        'width_km': 14720.013,
                        'orbit': {'a_km': 122050.077},
                    },
                ],
            },
        ),
        {'gamma': 1.2},
    ),
    # The four panels below are the ring_system catalog scenes of the same names
    # (tests/integration/sim_scenes/ring_system/) without their planted offsets and
    # expected blocks.  The gallery does not exercise either one.
    ('ring_edge_wave_gap', _catalog_scene('ring_system/edge_wave_gap.yaml'), {'gamma': 1.2}),
    ('ring_mmode', _catalog_scene('ring_system/mmode_ringlet.yaml'), {'gamma': 1.2}),
    ('ring_spokes', _catalog_scene('ring_system/spoked_sheet.yaml'), {'gamma': 1.2}),
    (
        'ring_moonlet_propeller',
        _catalog_scene('ring_system/moonlet_propeller.yaml'),
        {'gamma': 1.2},
    ),
    # Saturn and its rings on a Cassini WAC frame read out summed 2 by 2, as in the
    # saturn_ring_shadow_wac scene: 20 degrees above the ring plane, one Sun at 50
    # degrees of phase and 20.2 degrees above the rings' lit face (illumination angle 80).
    (
        'ring_planet_shadows',
        _scene(
            [
                # Saturn takes its albedo from the body table by name.
                {
                    'name': 'SATURN',
                    'center_v': 270.0,
                    'center_u': 250.0,
                    'semi_a_km': 80.3 * _WAC_BINNED_KM_PER_PX,
                    'semi_b_km': 89.0 * _WAC_BINNED_KM_PER_PX,
                    'semi_c_km': 89.0 * _WAC_BINNED_KM_PER_PX,
                    'range_km': 5600000.0,
                    'sub_observer_lat_deg': 20.0,
                    'rotation_z': 180.0,
                }
            ],
            instrument='coiss_wac',
            size_v=512,
            size_u=512,
            # CL1+BL1 for 0.06 s, binned 2 by 2, from mixed_content/saturn_ring_shadow_wac.yaml.
            exposure_sec=0.06,
            artifacts={'instrument_defaults': True},
            detector={'filter': 'CL1+BL1', 'binning': 2},
            sun={'illumination_angle': 80.0, 'phase_angle': 50.0},
            ring_system={
                'planet': 'SATURN',
                'range_km': 5600000.0,
                'geometry': {
                    'center_v': 270.0,
                    'center_u': 250.0,
                    'opening_deg_obs': 20.0,
                    'node_deg': 0.0,
                },
                'features': [
                    {
                        'name': 'C_RING',
                        'kind': 'ringlet',
                        'tau': 0.1,
                        'width_km': 16934.55,
                        'orbit': {'a_km': 82992.75},
                    },
                    {
                        'name': 'B_RING',
                        'kind': 'ringlet',
                        'tau': 1.5,
                        'width_km': 25334.63,
                        'orbit': {'a_km': 104026.54},
                    },
                    {
                        'name': 'A_RING',
                        'kind': 'ringlet',
                        'tau': 0.6,
                        'width_km': 14649.73,
                        'orbit': {'a_km': 128420.36},
                    },
                ],
            },
        ),
        {'gamma': 1.2, 'high_percentile': 100.0},
    ),
    (
        'star_field',
        _scene(
            [],
            optics={'psf': {'match_navigator': True}},
            stars=_scatter_stars(45, 11, vmag_hi=9.64),
            sky_counts={'a': -2.566982, 'b': 0.34, 'density_factor': 1.0},
            noise={'poisson': True, 'read_noise_dn': 1.5},
        ),
        {'gamma': 1.6, 'high_percentile': 99.9},
    ),
    (
        'body_and_stars',
        _scene(
            [_ellipsoid(semi_a_px=60.0, semi_b_px=47.5, semi_c_px=42.5)],
            optics={'psf': {'match_navigator': True}},
            stars=_scatter_stars(28, 5),
            sky_counts={'a': -2.866982, 'b': 0.34, 'density_factor': 1.0},
            noise={'poisson': True, 'read_noise_dn': 2.0},
        ),
        {'gamma': 1.6, 'high_percentile': 99.9},
    ),
    (
        'multi_body',
        _scene(
            [
                _ellipsoid(
                    index=0,
                    name='A',
                    center_v=70.0,
                    center_u=70.0,
                    semi_a_px=45.0,
                    semi_b_px=40.0,
                    semi_c_px=37.5,
                ),
                _mesh(
                    index=1,
                    name='B',
                    center_v=150.0,
                    center_u=150.0,
                    semi_a_px=35.0,
                    semi_b_px=27.5,
                    semi_c_px=25.0,
                ),
                _ellipsoid(
                    index=2,
                    name='C',
                    center_v=60.0,
                    center_u=160.0,
                    semi_a_px=20.0,
                    semi_b_px=18.0,
                    semi_c_px=17.0,
                ),
            ]
        ),
        {'gamma': 1.2},
    ),
    (
        'detector_noise',
        _scene(
            [_ellipsoid(semi_a_px=60.0, semi_b_px=47.5, semi_c_px=42.5)],
            noise={
                'poisson': True,
                'read_noise_dn': 8.0,
                'cosmic_ray_events_per_pixel_per_sec': 0.0006,
            },
            # CL1+GRN for 0.38 s, from noise_sweep/clean_disc_readnoise_04.yaml.
            detector={'filter': 'CL1+GRN', 'missing_data_rate': 0.01},
            exposure_sec=0.38,
        ),
        {'gamma': 1.3, 'high_percentile': 99.7},
    ),
    (
        'telemetry_loss',
        _scene(
            [
                _ellipsoid(
                    semi_a_px=75.0,
                    semi_b_px=75.0,
                    semi_c_px=75.0,
                )
            ],
            sun={'illumination_angle': 25.0, 'phase_angle': 30.0},
            artifacts={
                'missing_lines': {'expected_events': 10.0},
                'partial_lines': {'expected_events': 10.0},
            },
        ),
        {'gamma': 1.15},
    ),
    (
        'stray_light_gradient',
        _scene(
            [_ellipsoid(semi_a_px=60.0, semi_b_px=47.5, semi_c_px=42.5)],
            optics={'stray_light': {'amplitude': 0.5, 'direction_deg': 35.0, 'model': 'linear'}},
        ),
        {'gamma': 1.2},
    ),
    (
        'composite_scene',
        _scene(
            [
                _mesh(
                    name='MOON',
                    center_v=140.0,
                    center_u=95.0,
                    semi_a_px=45.0,
                    semi_b_px=36.0,
                    semi_c_px=33.0,
                    range_km=500000.0,
                ),
                _SATURN_FACE_ON,
            ],
            optics={'psf': {'match_navigator': True}},
            stars=_scatter_stars(22, 3),
            sky_counts={'a': -2.866982, 'b': 0.34, 'density_factor': 1.0},
            ring_system={
                'planet': 'SATURN',
                'geometry': {
                    'center_v': 110.0,
                    'center_u': 110.0,
                    'opening_deg_obs': 90.0,
                    'node_deg': 0.0,
                },
                # The moon, at 500,000 km, sits in front of the ring and its planet.
                'range_km': _SATURN_FACE_ON_RANGE_KM,
                'features': [
                    {
                        'name': 'B_RING',
                        'kind': 'ringlet',
                        'tau': 1.2,
                        'width_km': 25589.41,
                        'orbit': {'a_km': 91980.0},
                    },
                ],
            },
            noise={'poisson': True, 'read_noise_dn': 4.0},
        ),
        {'gamma': 1.5, 'high_percentile': 99.9},
    ),
]

# (filename, scene-relative path) for the report scene gallery: the actual
# catalog scenes the report measures, rendered from their YAML.
_REPORT_SCENES: list[tuple[str, str, dict[str, Any]]] = [
    ('regular_sphere_base', 'phase_sweep_regular_body/regular_sphere_base.yaml', {'gamma': 1.1}),
    ('disc', 'algorithmic_invariants/planted_offset_disc.yaml', {'gamma': 1.1}),
    ('blob_crescent', 'algorithmic_invariants/planted_offset_blob_crescent.yaml', {'gamma': 1.4}),
    ('mesh_disc', 'algorithmic_invariants/planted_offset_irregular.yaml', {'gamma': 1.1}),
    ('limb_mesh', 'algorithmic_invariants/planted_offset_limb_mesh.yaml', {'gamma': 1.1}),
    ('shape_mismatch', 'algorithmic_invariants/planted_offset_shapemismatch.yaml', {'gamma': 1.1}),
    (
        'mesh_crescent',
        'algorithmic_invariants/planted_offset_blob_mesh_crescent.yaml',
        {'gamma': 1.4},
    ),
    ('pose_disagree', 'phase_sweep_irregular_body/janus_pose_disagree.yaml', {'gamma': 1.1}),
    ('ring', 'algorithmic_invariants/planted_offset_ring.yaml', {'gamma': 1.3}),
    (
        'star_field',
        'algorithmic_invariants/planted_offset_star_field.yaml',
        {'gamma': 1.9, 'high_percentile': 99.9},
    ),
]

_GUI_NOTES = """\
# Developer-guide simulator gallery

These PNGs illustrate the simulator's scene ingredients for
`dev_guide_simulator.rst`. They are rendered in-process by
`util/sim_reports/sim_doc_images.py` and committed as Sphinx assets. Most are
hand-built `sim_params` dicts with one feature per image. The four ring panels
`ring_edge_wave_gap`, `ring_mmode`, `ring_spokes`, and `ring_moonlet_propeller` take
their scene geometry from the catalog scenes in
`tests/integration/sim_scenes/ring_system/`.

Regenerate (and review the diff) after any change that alters rendering:

    python -m util.sim_reports.sim_doc_images

Each image uses `spindoctor.sim.png_export.render_scene_png`, which stretches detector
counts to visible grayscale with a percentile clip plus a per-image gamma (dim
features such as a crescent or a faint star field use a higher gamma). The scene
definitions live in `_GUI_GALLERY` in the generator. Edit there to change a
panel's export settings or a hand-built scene. Edit the catalog scene YAML to change
the geometry of a ring panel.
"""

_REPORT_NOTES = """\
# Simulator-report scene gallery

These PNGs are the actual catalog scenes the sensitivity report measures,
rendered from their YAML so a reader sees the frame behind each result. They are
produced in-process by `util/sim_reports/sim_doc_images.py` and committed as
Sphinx assets.

Regenerate (and review the diff) after a scene's geometry changes:

    python -m util.sim_reports.sim_doc_images

The mapping from PNG to scene file is `_REPORT_SCENES` in the generator. Each
image is rendered with `spindoctor.sim.png_export.render_scene_png` (percentile stretch
plus a per-image gamma).
"""


def generate(*, gui_dir: Path | None = None, report_dir: Path | None = None) -> list[Path]:
    """Render both galleries and write their NOTES files; return all paths.

    Parameters:
        gui_dir: Output directory for the developer-guide gallery; the
            committed ``docs/dev_guide/_sim_images/`` when None.  The
            staleness test points this at a temporary directory to compare
            a fresh render against the committed PNGs.
        report_dir: Output directory for the report scene gallery; the
            committed ``docs/simulator_report/_scene_images/`` when None.

    Returns:
        The written paths (the gallery PNGs; the NOTES files are written
        alongside but not returned).
    """
    gui_dir = _GUI_DIR if gui_dir is None else gui_dir
    report_dir = _REPORT_DIR if report_dir is None else report_dir
    written: list[Path] = []
    gui_dir.mkdir(parents=True, exist_ok=True)
    for name, params, kwargs in _GUI_GALLERY:
        validate_sim_params(params, source=f'_GUI_GALLERY[{name}]')
        written.append(
            render_scene_png(
                params, gui_dir / f'{name}.png', upscale=_gallery_upscale(params), **kwargs
            )
        )
    (gui_dir / 'NOTES.md').write_text(_GUI_NOTES)

    report_dir.mkdir(parents=True, exist_ok=True)
    for name, rel_path, kwargs in _REPORT_SCENES:
        scene_path = _SCENES_ROOT / rel_path
        if not scene_path.is_file():
            print(f'skip {name}: {scene_path} not found', file=sys.stderr)
            continue
        params = load_sim_scene(scene_path)
        written.append(
            render_scene_png(
                params,
                report_dir / f'{name}.png',
                ignore_offset=False,
                upscale=_gallery_upscale(params),
                **kwargs,
            )
        )
    (report_dir / 'NOTES.md').write_text(_REPORT_NOTES)
    return written


def main() -> int:
    """Entry point: render every documentation image."""
    paths = generate()
    print(f'Wrote {len(paths)} documentation image(s):')
    for path in paths:
        print(f'  {path.relative_to(_DOCS.parent)}')
    return 0


if __name__ == '__main__':
    require_checkout_package(__file__)
    raise SystemExit(main())
