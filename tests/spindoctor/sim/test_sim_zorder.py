"""Ring/body depth ordering: range_km is the only compositing key.

A ring_system that carries ``range_km`` orders per pixel against the
bodies' physical ``range_km``, so mixed scenes composite physically.
There is no fallback ordering: objects whose painted pixels overlap must
all carry an explicit ``range_km``, and a scene that stacks them without
one fails loudly instead of being ordered by a guess.  Non-overlapping
objects need no ranges.

The ring-over-body tests check the composed radiance of an inclined ring
around a planet against the transmission-screen closed form: the near arm
dims the disc by ``exp(-tau/mu)`` and adds its own light, a gap and a faint
ring let the disc show through, and the far arm hides behind the disc.
"""

import math
from typing import Any

import numpy as np
import pytest
from scipy import ndimage
from tests.spindoctor.sim.scenes import (
    apparent_body,
    disc_body,
    frame_scene,
    quiet_noise,
    ring_frame_scene,
    ring_system_block,
    ring_view_mu,
    stage_frame,
    with_ring_planet,
    zero_bias,
)

from spindoctor.sim.instruments.resolvers import resolve_frame_rad_per_px
from spindoctor.sim.render.driver import render_scene
from spindoctor.sim.render.radiance.compose import compose_scene_radiance
from spindoctor.sim.scene.errors import SimSceneValidationError
from spindoctor.sim.scene.validate import validate_sim_params
from spindoctor.support.types import NDArrayFloatType


def _scene(ring_range_km: float) -> dict[str, Any]:
    """A body at 1e6 km overlapped by a face-on ring band at the given range.

    Face-on (B = 90) the line-of-sight depth is uniform across the ring
    plane, so the whole band sits exactly at ``ring_range_km`` and the
    depth ordering against the body is unambiguous everywhere.
    """
    # The band is 8 pixels wide and starts 8 pixels from the ring center at any range.
    pixel = ring_range_km * resolve_frame_rad_per_px('coiss_nac', 1)
    feature = {
        'name': 'R',
        'kind': 'ringlet',
        'tau': 1.5,
        'width_km': 8.0 * pixel,
        'orbit': {
            'a_km': 8.0 * pixel,
            'ae_km': 0.0,
            'long_peri_deg': 0.0,
            'rate_peri_deg_per_day': 0.0,
        },
    }
    ring_system = ring_system_block(30.0, 30.0, [feature])
    ring_system['range_km'] = ring_range_km
    return ring_frame_scene(
        size=60,
        seed=5,
        noise=quiet_noise(),
        detector=zero_bias(),
        bodies=[disc_body(30.0, 30.0, 10.0, range_km=1.0e6)],
        ring_system=ring_system,
    )


def test_ring_with_larger_range_km_renders_behind_the_body() -> None:
    """A ring at range_km 2e6 sorts behind a body at 1e6: the body occludes it.

    The pixels compared are those whose eight neighbors also belong to the body, so
    the outline covers them wholly; a limb pixel lets the ring through by the
    fraction it leaves open.
    """
    body_only = {k: v for k, v in _scene(2.0e6).items() if k != 'ring_system'}
    body_img, _body_meta = render_scene(body_only)
    behind_img, behind_meta = render_scene(_scene(2.0e6))
    covered = ndimage.binary_erosion(behind_meta['body_masks'][0], np.ones((3, 3), dtype=bool))
    assert bool(covered.any())
    assert np.array_equal(behind_img[covered], body_img[covered])


def test_ring_with_smaller_range_km_renders_in_front_of_the_body() -> None:
    """A ring at range_km 5e5 screens the same body and changes its pixels."""
    body_only = {k: v for k, v in _scene(5.0e5).items() if k != 'ring_system'}
    body_img, _ = render_scene(body_only)
    front_img, front_meta = render_scene(_scene(5.0e5))
    mask = front_meta['body_masks'][0]
    assert not np.array_equal(front_img[mask], body_img[mask])


def test_bodies_composite_by_their_range_whatever_their_list_order() -> None:
    """Two overlapping bodies of equal size on the frame stack by range, not list position.

    Both span 12 px across, so their sizes on the frame do not show which is nearer.  The
    farther body is listed first in one scene and last in the other.  The two renders agree,
    and the pixels wholly inside the nearer body are the nearer body's alone.
    """
    near = {
        'name': 'NEAR',
        'center_v': 30.0,
        'center_u': 30.0,
        **apparent_body(12.0, range_km=1.0e6),
    }
    far = {'name': 'FAR', 'center_v': 30.0, 'center_u': 36.0, **apparent_body(12.0, range_km=3.0e6)}

    def render(bodies: list[dict[str, Any]]) -> tuple[Any, Any]:
        return render_scene(
            frame_scene(size=60, seed=5, noise=quiet_noise(), detector=zero_bias(), bodies=bodies)
        )

    forward, meta = render([near, far])
    reverse, _ = render([far, near])
    near_only, _ = render([near])
    covered = ndimage.binary_erosion(meta['body_masks'][0], np.ones((3, 3), dtype=bool))
    assert bool(covered.any())
    assert np.array_equal(forward, reverse)
    assert np.array_equal(forward[covered], near_only[covered])


def test_a_ring_system_without_range_km_is_refused() -> None:
    """A ring system states its range.  The range sets its depth against the bodies."""
    scene = _scene(2.0e6)
    del scene['ring_system']['range_km']
    with pytest.raises(SimSceneValidationError, match=r'missing required keys.*range_km'):
        render_scene(scene)


# ---------------------------------------------------------------------------
# Ring over body: an inclined ring around a planet, composited by depth.
# ---------------------------------------------------------------------------

# A planet of radius 40 px at the center of a 128 px frame, with a ring around
# it opened 30 degrees toward the observer and the Sun.  Planet and ring share
# one range, so the ring's near arm (below the center, larger v) lies in front
# of the planet and its far arm behind.  The sheet spans ring-plane radii 50 to
# 90 px with a cleared gap from 65 to 75 px; the 30-degree opening halves the
# radii along v, so both arms cross the disc.
_RB_SIZE = 128
_RB_CENTER = 64.0
_RB_RADIUS = 40.0
_RB_OPENING_DEG = 30.0
_RB_TAU = 0.5
_RB_FAINT_TAU = 0.02
_RB_ALBEDO = 0.6

# Probe pixels, each at least 4 px from the limb (wholly on or wholly off the
# disc) and at least 6 ring-plane px from every ring edge, where the sheet's
# optical depth is exactly its tau.  Ring-plane radius is
# hypot(du, dv / sin(30 deg)) about the ring center, at the pixel center; the perspective
# view moves it by under 0.1 px, inside the 6 px margin.
# Near arm, ring-plane radius 57, inside the sheet, 28.5 px inside the limb:
_RB_FRONT = (92, 64)
# Near arm, ring-plane radius 71, inside the gap, 4.5 px inside the limb:
_RB_GAP = (99, 64)
# Far arm, ring-plane radius 57, inside the sheet, 28.5 px inside the limb:
_RB_BEHIND = (35, 64)
# Far arm, ring-plane radius 58.4, inside the sheet, 7.7 px outside the limb:
_RB_BESIDE = (44, 107)
# Near arm, straddling the sheet's inner gap edge at ring-plane radius 65 (the pixel
# spans radii 64 to 66 down its column), 7.5 px inside the limb:
_RB_EDGE = (96, 64)


# The km one ring-plane pixel spans at the ring system's range of 1e6 km through the NAC.
_RB_KM_PER_PX = 1.0e6 * resolve_frame_rad_per_px('coiss_nac', 1)


def _rb_orbit(a_px: float) -> dict[str, float]:
    """A circular, non-precessing ring orbit of semimajor axis ``a_px`` ring-plane pixels."""
    return {
        'a_km': a_px * _RB_KM_PER_PX,
        'ae_km': 0.0,
        'long_peri_deg': 0.0,
        'rate_peri_deg_per_day': 0.0,
    }


def _rb_radiance(*, body: bool, ring: bool, tau: float = _RB_TAU) -> NDArrayFloatType:
    """Compose the ring-over-body scene's noise-free radiance.

    Parameters:
        body: Whether the scene holds the disc.  The ring system always circles the one-pixel
            planet that :func:`with_ring_planet` adds at its center.  The disc covers it.
        ring: Whether the scene holds the ring system.
        tau: The optical depth of the sheet; the gap clears exactly this much.

    Returns:
        The composed signal plane at oversample 1.
    """
    blocks: dict[str, Any] = {}
    if body:
        blocks['bodies'] = [
            disc_body(
                _RB_CENTER,
                _RB_CENTER,
                _RB_RADIUS,
                range_km=1.0e6,
            )
        ]
    if ring:
        features = [
            {
                'name': 'SHEET',
                'kind': 'ringlet',
                'tau': tau,
                'width_km': 40.0 * _RB_KM_PER_PX,
                'albedo': _RB_ALBEDO,
                'phase_g': 0.0,
                'orbit': _rb_orbit(50.0),
            },
            {
                'name': 'GAP',
                'kind': 'gap',
                'tau': tau,
                'width_km': 10.0 * _RB_KM_PER_PX,
                'orbit': _rb_orbit(65.0),
            },
        ]
        blocks['ring_system'] = ring_system_block(
            _RB_CENTER,
            _RB_CENTER,
            features,
            opening_deg_obs=_RB_OPENING_DEG,
            range_km=1.0e6,
        )
    scene = validate_sim_params(
        with_ring_planet(
            frame_scene(
                size=_RB_SIZE, seed=3, exposure_sec=1.0, camera_projection='perspective', **blocks
            )
        )
    )
    frame = stage_frame(scene)
    compose_scene_radiance(frame)
    return frame.signal


def _rb_mu(v: float, u: float) -> float:
    """The cosine of the viewing angle from the ring normal at frame position ``(v, u)``."""
    return ring_view_mu(
        v, u, center_v=_RB_CENTER, center_u=_RB_CENTER, opening_deg_obs=_RB_OPENING_DEG
    )


def _rb_sheet_light(tau: float, pixel: tuple[int, int]) -> float:
    """The sheet's own light at ``pixel`` of optical depth ``tau``, in closed form.

    Lit single scattering with an isotropic phase function:
    ``A/4 * mu0/(mu0 + mu) * (1 - exp(-tau * (1/mu0 + 1/mu)))``. The Sun is at the ring
    opening, so ``mu0 = sin B``; ``mu`` is that of the pixel's ray.
    """
    mu = _rb_mu(pixel[0] + 0.5, pixel[1] + 0.5)
    mu0 = math.sin(math.radians(_RB_OPENING_DEG))
    return _RB_ALBEDO / 4.0 * mu0 / (mu0 + mu) * (1.0 - math.exp(-tau * (1.0 / mu0 + 1.0 / mu)))


def _rb_transmission(tau: float, pixel: tuple[int, int]) -> float:
    """The fraction ``exp(-tau/mu)`` of the light behind the sheet that passes it."""
    return math.exp(-tau / _rb_mu(pixel[0] + 0.5, pixel[1] + 0.5))


def test_a_ring_in_front_of_a_body_dims_it_and_adds_its_own_light() -> None:
    """The near arm shows its own light plus the disc dimmed by exp(-tau/mu)."""
    planet = _rb_radiance(body=True, ring=False)
    both = _rb_radiance(body=True, ring=True)
    expected = (
        _rb_sheet_light(_RB_TAU, _RB_FRONT)
        + _rb_transmission(_RB_TAU, _RB_FRONT) * planet[_RB_FRONT]
    )
    assert float(planet[_RB_FRONT]) > 0.0
    assert float(both[_RB_FRONT]) == pytest.approx(expected, rel=1e-12)


def test_a_gap_in_front_of_a_body_shows_it_undimmed() -> None:
    """Through a cleared gap in the near arm the disc keeps its full light."""
    planet = _rb_radiance(body=True, ring=False)
    both = _rb_radiance(body=True, ring=True)
    assert float(planet[_RB_GAP]) > 0.0
    assert float(both[_RB_GAP]) == pytest.approx(float(planet[_RB_GAP]), rel=1e-12)


def test_a_ring_behind_a_body_is_hidden_by_it() -> None:
    """Where the disc wholly covers the far arm, only the disc's light shows."""
    planet = _rb_radiance(body=True, ring=False)
    both = _rb_radiance(body=True, ring=True)
    assert float(both[_RB_BEHIND]) == pytest.approx(float(planet[_RB_BEHIND]), rel=1e-12)


def test_a_ring_behind_a_body_shows_beside_it() -> None:
    """Off the disc the far arm shows its own light over the empty sky."""
    both = _rb_radiance(body=True, ring=True)
    assert float(both[_RB_BESIDE]) == pytest.approx(_rb_sheet_light(_RB_TAU, _RB_BESIDE), rel=1e-12)


def test_a_faint_ring_in_front_of_a_body_shows_it_through() -> None:
    """A faint near arm passes nearly all of the disc's light and adds a little."""
    planet = _rb_radiance(body=True, ring=False)
    both = _rb_radiance(body=True, ring=True, tau=_RB_FAINT_TAU)
    expected = (
        _rb_sheet_light(_RB_FAINT_TAU, _RB_FRONT)
        + _rb_transmission(_RB_FAINT_TAU, _RB_FRONT) * planet[_RB_FRONT]
    )
    assert float(both[_RB_FRONT]) == pytest.approx(expected, rel=1e-12)


def _rb_sheet_share(pixel: tuple[int, int], *, samples: int = 1000) -> float:
    """The share of ``pixel`` on the sheet side of the gap edge, by dense sampling.

    Counts the sample points whose ring-plane radius is below the gap's inner edge at
    65 px, on a ``samples`` by ``samples`` grid across the pixel. A ray ``(du, dv, f)``
    meets the ring plane through ``(0, 0, f)`` at ``t * ray`` with
    ``t = f sin B / (dv cos B + f sin B)``. The in-plane axes are ``(1, 0, 0)`` and
    ``(0, sin B, -cos B)``, so the radius is
    ``hypot(t du, t dv sin B - (t f - f) cos B)``, which tends to
    ``hypot(du, dv / sin B)`` as ``f`` grows.
    """
    offsets = (np.arange(samples) + 0.5) / samples
    dv = pixel[0] + offsets[:, None] - _RB_CENTER
    du = pixel[1] + offsets[None, :] - _RB_CENTER
    focal = 1.0 / resolve_frame_rad_per_px('coiss_nac', 1)
    opening = math.radians(_RB_OPENING_DEG)
    scale = focal * math.sin(opening) / (dv * math.cos(opening) + focal * math.sin(opening))
    in_plane_v = scale * dv * math.sin(opening) - (scale * focal - focal) * math.cos(opening)
    radius = np.hypot(scale * du, in_plane_v)
    return float(np.mean(radius < 65.0))


def test_a_ring_edge_in_front_of_a_body_screens_only_its_share() -> None:
    """A pixel the sheet's edge crosses screens the disc only on the sheet's side.

    The sheet covers a share ``f`` of the pixel, so the pixel shows
    ``f * (L + T * planet) + (1 - f) * planet``. The disc darkens by about 6% across
    the pixel, which this pixel-mean form ignores, so it holds to about 2e-4; an edge
    that screened or hid the whole pixel would miss by more than 30%.
    """
    share = _rb_sheet_share(_RB_EDGE)
    planet = _rb_radiance(body=True, ring=False)
    both = _rb_radiance(body=True, ring=True)
    behind = float(planet[_RB_EDGE])
    expected = (
        share * (_rb_sheet_light(_RB_TAU, _RB_EDGE) + _rb_transmission(_RB_TAU, _RB_EDGE) * behind)
        + (1.0 - share) * behind
    )
    assert 0.2 < share < 0.8
    assert float(both[_RB_EDGE]) == pytest.approx(expected, rel=1e-3)
