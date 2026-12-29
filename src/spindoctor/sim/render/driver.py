"""Entry point for rendering a simulated scene: params in, image + meta out.

``render_scene`` is a thin, cached driver over the render pipeline
(:mod:`spindoctor.sim.render.pipeline`): it encodes the scene as
deterministic sorted-key JSON, validates the scene, runs the pipeline on a fresh
:class:`~spindoctor.sim.render.stages.SimFrame` (cached on a key built from
that JSON), and returns the rendered image with the renderer's output metadata.

Every render validates its scene with
:func:`~spindoctor.sim.scene.validate.validate_sim_params`, so a scene built in memory
is held to the same rules as one read from a file.  The scene editor's fast
preview is one such render: it validates its scene like every other caller.

Validation goes through :func:`~spindoctor.sim.scene.validate.validate_scene`, whose cache
loading a scene file shares, so a scene that is loaded and then rendered, or
rendered many times, is validated once.  Its key is not quite the render cache
key: an offset-free render leaves the planted pointing out of its key, and
validation never does.

A simulated twin of a real frame is rendered with a camera map, which warps the
drawing through the real camera model at the optics stage (see
:mod:`~spindoctor.sim.render.optics.distortion`).  The map is not part of the scene's
JSON, so a render with a map is not cached; a twin is rendered once when it loads.

Callers are ``ObsSim``, the scene-editor GUI, and ``sim/png_export.py``
(which the doc-gallery and sweep runners drive).  The params-JSON caching
contract: scene parameters are JSON-serializable scalars/lists/maps, no
wall-clock or global RNG state is consulted, and two renders of the same
scene are bit-identical on one machine.

The scene editor renders on up to three threads at once (its fast preview on the
UI thread, and its full render and the frame read by the navigator on two workers),
which relies on three properties of the render path: every render builds its own
frame, parameter dict, and RNG streams; the ``lru_cache`` tables stay coherent
under concurrent calls; and no caller writes into a cached value (this function
hands out copies, and the stage caches' callers only read theirs).  A change that
breaks one of them breaks the editor.
"""

import copy
import json
from functools import lru_cache
from typing import Any

from spindoctor.schema import parse
from spindoctor.sim.instruments.sun_distance import render_cache_distance_au
from spindoctor.sim.render.bodies.mesh import clear_mesh_shape_caches
from spindoctor.sim.render.bodies.relief import clear_relief_caches
from spindoctor.sim.render.bodies.render import clear_ellipsoid_shape_caches
from spindoctor.sim.render.optics.distortion import CameraMap, clear_distortion_caches
from spindoctor.sim.render.optics.psf import clear_psf_caches
from spindoctor.sim.render.pipeline import run_pipeline
from spindoctor.sim.render.radiance.sky import clear_sky_caches
from spindoctor.sim.render.radiance.stars import clear_star_caches
from spindoctor.sim.render.raw_grid import clear_raw_grid_caches
from spindoctor.sim.render.settings import resolve_render_settings
from spindoctor.sim.render.stages import new_sim_frame
from spindoctor.sim.scene.boundary import PLANTED_POINTING_KEYS
from spindoctor.sim.scene.fields import configuration_digest
from spindoctor.sim.scene.truth import Scene
from spindoctor.sim.scene.validate import clear_validation_cache, validate_scene
from spindoctor.support.types import NDArrayFloatType


def clear_render_caches() -> None:
    """Drop every render-path lru_cache so RNG and shape paths re-run.

    Test and tooling helper: the render caches are parameter-keyed and never
    stale in production, but determinism tests must re-execute the cached
    paths to prove reproducibility.
    """
    _render_scene_cached.cache_clear()
    clear_validation_cache()
    clear_star_caches()
    clear_sky_caches()
    clear_ellipsoid_shape_caches()
    clear_mesh_shape_caches()
    clear_relief_caches()
    clear_psf_caches()
    clear_distortion_caches()
    clear_raw_grid_caches()


# Three entries: the scene editor renders a scene's fast preview, its full
# offset-free render, and the frame the navigator reads (planted offset applied).
# An offset-only edit then re-renders only the last.  The preview flag is part of
# the key, so a preview is never handed out for a full render.
@lru_cache(maxsize=3)
def _render_scene_cached(
    sim_params_json: str,
    *,
    ignore_offset: bool,
    preview: bool,
    spice_sun_distance_au: float | None,
    config_digest: str,
) -> tuple[NDArrayFloatType, dict[str, Any]]:
    """Render a scene from its sorted-key JSON through the pipeline, cached.

    The argument ``spice_sun_distance_au`` keys the cache on the Sun distance that SPICE
    gives when the scene renders, because the render resolves it from the loaded kernels.
    The argument ``config_digest`` keys it on the resolved configuration, because the
    render reads the albedo table, the instrument blocks, and the other configured values
    when it runs.  The body does not read the two arguments.
    """
    return _render_scene_json(sim_params_json, ignore_offset=ignore_offset, preview=preview)


def _render_scene_json(
    sim_params_json: str,
    *,
    ignore_offset: bool,
    preview: bool,
    camera_map: CameraMap | None = None,
) -> tuple[NDArrayFloatType, dict[str, Any]]:
    """Render a scene from its sorted-key JSON through the pipeline.

    Parameters:
        sim_params_json: The scene as sorted-key JSON.
        ignore_offset: Whether to zero the planted offset and roll.
        preview: Whether to render the scene editor's fast preview.
        camera_map: A simulated twin's camera map, or None.

    Returns:
        The rendered image and the renderer's output metadata.
    """
    sim_params = json.loads(sim_params_json)
    if ignore_offset:
        # The editor's display: render the unshifted, unrolled geometry.
        for key in PLANTED_POINTING_KEYS:
            sim_params[key] = 0.0
    # The settings are resolved once, here, and every stage reads them from the frame.
    # The editor's fast preview always renders at oversample 1: drawing on a grid 4
    # times finer in each direction costs 16 times the pixels, for detail its display
    # can't show.  The radiance is drawn past the frame edge as far as the optics carry
    # light into the frame; the downsample stage cuts the frame back out.
    # The scene was validated before it reached here, so only its typed form is built.
    scene = parse(Scene, sim_params, source='sim_params')
    settings = resolve_render_settings(scene, preview=preview, camera_map=camera_map)
    frame = new_sim_frame(settings=settings, scene=scene)
    run_pipeline(frame)
    return frame.signal, frame.truth


def render_scene(
    sim_params: dict[str, Any],
    *,
    ignore_offset: bool = False,
    preview: bool = False,
    source: str = 'sim_params',
    camera_map: CameraMap | None = None,
) -> tuple[NDArrayFloatType, dict[str, Any]]:
    """Validate a scene, then render it. Returns (img, meta).

    The scene is checked with :func:`~spindoctor.sim.scene.validate.validate_sim_params`
    before anything renders, so an invalid scene raises the same error a scene
    file would raise when loaded.  Validation is cached on the scene's full JSON
    and ``source``, so rendering one scene repeatedly validates it once.

    Parameters:
        sim_params: The scene.
        ignore_offset: Render the unshifted, unrolled geometry, ignoring the
            planted offset and roll.  The frame the navigator reads always
            carries them; a display of the scene's geometry may not want them.
        preview: Render the scene editor's fast preview, which simplifies the full
            render in three ways: the radiance is drawn on the detector grid, with no
            oversampling; each body's limb is drawn without anti-aliasing; and the
            optics stage skips the distortion warp.  The PSF and every other stage
            still run.  The result is deterministic and has the full render's image
            shape, but it is an approximation.  Only the scene editor's on-screen
            preview may ask for it: every image that leaves the editor, and every
            test, sweep, and baseline, uses the full render.
        source: The label that begins each validation error message, such as
            the path of the scene file the parameters came from.
        camera_map: The camera map through which a simulated twin is warped at the optics
            stage, or None.  A twin is rendered with ``ignore_offset``, because the
            map carries the planted offset and roll as a turn of the camera.  The fast
            preview does not apply a map, and a render with a map is not cached.

    Returns:
        A tuple containing the image and metadata.  For a render with a camera map,
        the metadata describes the drawing before the warp.  Metadata keys: ``stars``
        (rendered star records), ``bodies``, ``rings``, ``inventory``,
        ``star_info``, ``body_masks``, ``ring_masks``, ``order_near_to_far``,
        ``body_index_map``, ``body_mask_map``, and ``body_occlusion``
        (per-body mutual-event truth: ``visible_fraction`` and
        ``occluded_limb_arc_deg`` against every nearer body).

    Raises:
        ~spindoctor.sim.scene.errors.SimSceneValidationError: If the scene fails
            validation.
    """
    validate_scene(sim_params, source=source)
    if camera_map is not None and not preview:
        img, meta = _render_scene_json(
            json.dumps(sim_params, sort_keys=True),
            ignore_offset=ignore_offset,
            preview=preview,
            camera_map=camera_map,
        )
        return img, meta
    return _render(
        sim_params,
        json.dumps(sim_params, sort_keys=True),
        ignore_offset=ignore_offset,
        preview=preview,
    )


def _render(
    sim_params: dict[str, Any], scene_json: str, *, ignore_offset: bool, preview: bool
) -> tuple[NDArrayFloatType, dict[str, Any]]:
    """Render a scene through the cache and hand back private copies.

    Parameters:
        sim_params: The scene mapping.
        scene_json: ``sim_params`` as sorted-key JSON.
        ignore_offset: Whether to zero the planted offset and roll.
        preview: Whether to render the scene editor's fast preview.

    Returns:
        Copies of the cached image and metadata.
    """
    render_key = scene_json
    if ignore_offset:
        # The cached function zeroes the planted offset and roll, so all three
        # keys stay out of the cache key.
        render_key = json.dumps(
            {k: v for k, v in sim_params.items() if k not in PLANTED_POINTING_KEYS},
            sort_keys=True,
        )
    cached_img, cached_meta = _render_scene_cached(
        render_key,
        ignore_offset=ignore_offset,
        preview=preview,
        spice_sun_distance_au=render_cache_distance_au(sim_params),
        config_digest=configuration_digest(),
    )
    # Return copies to avoid cache modification
    # Use deepcopy for meta to fully isolate nested mutable structures
    return cached_img.copy(), copy.deepcopy(cached_meta)
