"""Statistics of the body relief field and the terminator shadow march.

The relief-field contract pins the spectrum and the limb-slice statistics:
the field is an isotropic random field on the sphere (single-valued at its
poles, with the same statistics near the disc center as at the limb), the
limb slice's standard deviation equals the commanded RMS per-realization,
it has no content in spherical-harmonic degrees below 3 (degree 1 is a body
translation, degree 2 aliases ellipsoid shape error) or above the band
limit, and distinct seeds are distinct terrains.  The outline envelope, the
slope bound, and the surface gradient are pinned against brute-force
evaluations of the same field, and the cast-shadow ray march against the
exact geometry of a ray grazing a ridge; the ground a point lies in casts it no
shadow, and ground that slopes away from a low sun turns from it where the camera
sees it.  A line of sight that misses the surface reads the outline point beside
it, and the point a line of sight sees moves onto that line of sight and along it
onto the surface.
"""

import functools
import math

import numpy as np
import pytest
from scipy import special

from spindoctor.sim.render.bodies import relief, relief_sight
from spindoctor.sim.render.bodies.ellipsoid_grid import silhouette_mask
from spindoctor.sim.render.bodies.relief import (
    ReliefField,
    cast_shadows,
    clear_relief_caches,
    synthesize_relief_field,
    turned_from_sun,
)
from spindoctor.sim.render.bodies.relief_sight import visible_surface_directions
from spindoctor.sim.shared.ellipsoid import project_ellipsoid
from spindoctor.support.types import NDArrayComplexType

_RMS = 0.01
_CORR_DEG = 15.0


def test_limb_slice_rms_matches_commanded_over_100_seeds() -> None:
    """Every realization's limb-slice standard deviation equals the commanded RMS.

    The field is rescaled per-realization after the low-degree zeroing, so
    each seed's limb slice carries the commanded RMS; 100 seeds bound the
    worst case well inside the 10% acceptance band.
    """
    worst = 0.0
    for seed in range(100):
        field = synthesize_relief_field(_RMS, _CORR_DEG, seed)
        n = field.grid.shape[0]
        limb_std = float(np.std(field.grid[n // 2]))
        worst = max(worst, abs(limb_std - _RMS) / _RMS)
    assert worst < 0.10
    # The per-realization normalization makes the match essentially exact.
    assert worst < 1e-9


_PROJECTION_LAT = np.arcsin(np.polynomial.legendre.leggauss(96)[0])
_PROJECTION_LON = np.arange(192) * (2.0 * np.pi / 192)
_PROJECTION_WEIGHT = np.polynomial.legendre.leggauss(96)[1][:, np.newaxis] * (2.0 * np.pi / 192)


@functools.cache
def _projection_harmonic(ell: int, m: int) -> NDArrayComplexType:
    """``Y_lm`` on the projection grid (Gauss-Legendre latitudes, uniform longitudes)."""
    lat2, lon2 = np.meshgrid(_PROJECTION_LAT, _PROJECTION_LON, indexing='ij')
    return np.asarray(special.sph_harm_y(ell, m, np.pi / 2.0 - lat2, lon2), dtype=np.complex128)


def _harmonic_coefficient_power(rms: float, seed: int, degrees: list[int]) -> dict[int, float]:
    """Mean squared real spherical-harmonic coefficient per degree of one realization.

    The field is sampled at Gauss-Legendre latitudes and uniform longitudes, so the
    projection is exact up to the field's own bilinear sampling error.  Orders
    ``m >= 1`` are projected on ``sqrt(2)`` times the real and imaginary parts of
    ``Y_lm``, the orthonormal real basis, so each coefficient's expected square is
    the degree's variance.
    """
    field = synthesize_relief_field(rms, _CORR_DEG, seed)
    lat2, lon2 = np.meshgrid(_PROJECTION_LAT, _PROJECTION_LON, indexing='ij')
    weighted = field.sample(lat2, lon2) * _PROJECTION_WEIGHT
    result: dict[int, float] = {}
    for ell in degrees:
        coeffs: list[float] = []
        for m in range(ell + 1):
            projection = complex(np.sum(weighted * _projection_harmonic(ell, m)))
            if m == 0:
                coeffs.append(projection.real)
            else:
                coeffs.extend([math.sqrt(2.0) * projection.real, math.sqrt(2.0) * projection.imag])
        result[ell] = float(np.mean(np.square(coeffs)))
    return result


@pytest.mark.parametrize('seed', [0, 1, 2])
def test_low_degree_content_is_zero(seed: int) -> None:
    """Degrees 0, 1, and 2 carry no relief: no mean, no translation, no shape error.

    Each low-degree coefficient is compared with the typical coefficient of degrees
    3-6, which the field does carry; the residual is the bilinear sampling error.
    """
    power = _harmonic_coefficient_power(1.0, seed, list(range(7)))
    band = float(np.sqrt(np.mean([power[ell] for ell in range(3, 7)])))
    assert band > 0.0
    for ell in range(3):
        assert math.sqrt(power[ell]) < 0.02 * band, f'degree {ell}'


def test_degree_power_follows_the_gaussian_spectrum() -> None:
    """Each degree's power falls as ``exp(-(l * corr_rad / 2)**2)`` across the band.

    The mean squared real-harmonic coefficient of degrees 3 to 12, averaged over 16
    realizations, is fit by ``log(power) = a + b * l**2``; the slope ``b`` must be
    ``-(corr_rad / 2)**2`` within 10%.  A spectrum twice as steep, or flat, misses by
    100%.
    """
    degrees = list(range(3, 13))
    power = np.mean(
        [list(_harmonic_coefficient_power(1.0, seed, degrees).values()) for seed in range(16)],
        axis=0,
    )
    slope = float(np.polyfit(np.square(degrees), np.log(power), 1)[0])
    assert slope == pytest.approx(-((math.radians(_CORR_DEG) / 2.0) ** 2), rel=0.1)


def test_limb_slice_has_no_power_beyond_band_limit() -> None:
    """The limb slice carries no longitude wavenumber above lmax = ceil(8 / corr_rad).

    On the equator every harmonic of degree l is a sinusoid of order m <= l, so the
    band limit in degree is exactly a band limit of the limb slice.
    """
    field = synthesize_relief_field(_RMS, _CORR_DEG, 7)
    n = field.grid.shape[0]
    lmax = math.ceil(8.0 / math.radians(_CORR_DEG))
    spectrum = np.abs(np.fft.rfft(field.grid[n // 2]))
    assert lmax + 1 < spectrum.size
    assert float(spectrum[lmax + 1 :].max()) == pytest.approx(0.0, abs=1e-9 * float(spectrum.max()))


@pytest.mark.parametrize('seed', [0, 1, 2, 3])
def test_field_is_single_valued_at_its_poles(seed: int) -> None:
    """Every longitude reaches the same height at a pole.

    The ellipsoid renderer puts a pole at the disc center: a field that depended on
    longitude there would cut radial cliffs through the middle of the disc.
    """
    field = synthesize_relief_field(_RMS, _CORR_DEG, seed)
    lon = np.arange(64) * (2.0 * np.pi / 64)
    for pole in (np.pi / 2.0, -np.pi / 2.0):
        ring = field.sample(np.full(64, pole - math.copysign(1e-4, pole)), lon)
        assert float(np.ptp(ring)) < 0.01 * _RMS


def _structure_function(field_seed: int, lat_band: tuple[float, float], lag: float) -> float:
    """Mean squared height difference of point pairs ``lag`` radians apart.

    The first point of each pair is uniform over the latitude band (uniform in area);
    the second lies ``lag`` away along a random direction on the sphere.
    """
    field = synthesize_relief_field(_RMS, _CORR_DEG, field_seed)
    rng = np.random.default_rng(1000 + field_seed)
    count = 4000
    z = rng.uniform(math.sin(lat_band[0]), math.sin(lat_band[1]), count)
    lon = rng.uniform(0.0, 2.0 * np.pi, count)
    ring = np.sqrt(1.0 - z * z)
    start = np.stack([ring * np.cos(lon), ring * np.sin(lon), z], axis=1)
    tangent = rng.standard_normal((count, 3))
    tangent -= np.sum(tangent * start, axis=1)[:, np.newaxis] * start
    tangent /= np.linalg.norm(tangent, axis=1)[:, np.newaxis]
    end = start * math.cos(lag) + tangent * math.sin(lag)

    def height(points: np.ndarray) -> np.ndarray:
        lat = np.arcsin(np.clip(points[:, 2], -1.0, 1.0))
        return field.sample(lat, np.mod(np.arctan2(points[:, 1], points[:, 0]), 2.0 * np.pi))

    return float(np.mean((height(start) - height(end)) ** 2))


def test_field_is_as_rough_at_the_disc_center_as_at_the_limb() -> None:
    """Height differences at a fixed arc match near the poles and near the equator.

    The renderer's disc center is the field's pole and its limb the equator.  A
    field built on a (lat, lon) map stretches its longitude wavelengths by
    ``1 / cos(lat)`` toward the pole, so the disc center would be far rougher than
    the limb (about 4x).  A 20-degree cap holds only a few correlation lengths, so
    one realization's cap estimate is noisy: the check reads both caps and averages
    48 realizations, over which the caps and the limb band agree within 25%.
    """
    lag = math.radians(_CORR_DEG) / 2.0
    caps = [
        _structure_function(seed, band, lag)
        for seed in range(48)
        for band in (
            (math.radians(70.0), math.radians(89.99)),
            (math.radians(-89.99), math.radians(-70.0)),
        )
    ]
    limb = [
        _structure_function(seed, (math.radians(-20.0), math.radians(20.0)), lag)
        for seed in range(48)
    ]
    ratio = float(np.mean(caps)) / float(np.mean(limb))
    assert 0.8 < ratio < 1.25


def test_band_power_is_present() -> None:
    """The surviving degrees [3, lmax] actually carry the field's power."""
    field = synthesize_relief_field(_RMS, _CORR_DEG, 7)
    assert float(np.std(field.grid)) > 0.0
    assert field.h_max > 0.0
    assert field.h_min < 0.0


def test_limb_correlation_length_tracks_the_knob() -> None:
    """A longer correlation length yields a limb slice with fewer zero crossings."""

    def crossings(corr_deg: float) -> int:
        field = synthesize_relief_field(_RMS, corr_deg, 11)
        _phi, values = field.limb_slice()
        signs = np.sign(values[:-1])
        return int(np.sum(signs[1:] != signs[:-1]))

    assert crossings(30.0) < crossings(5.0)


def test_distinct_seeds_are_distinct_terrains() -> None:
    """Fresh coefficient draws per seed: two seeds never share a realization."""
    first = synthesize_relief_field(_RMS, _CORR_DEG, 1)
    second = synthesize_relief_field(_RMS, _CORR_DEG, 2)
    assert not np.array_equal(first.grid, second.grid)


def test_same_seed_is_deterministic() -> None:
    """The same (rms, corr, seed) triple reproduces the same field exactly."""
    first = synthesize_relief_field(_RMS, _CORR_DEG, 3)
    second = synthesize_relief_field(_RMS, _CORR_DEG, 3)
    assert np.array_equal(first.grid, second.grid)


def test_rms_zero_is_the_zero_field() -> None:
    """RMS 0 (the default) is exactly the flat, relief-free surface."""
    field = synthesize_relief_field(0.0, _CORR_DEG, 5)
    assert float(np.abs(field.grid).max()) == 0.0


@pytest.mark.parametrize('rms', [0.02, 0.05])
def test_the_outline_reaches_at_least_the_equator_slice(rms: float) -> None:
    """At every node longitude the outline is at or beyond the equator slice."""
    field = synthesize_relief_field(rms, _CORR_DEG, 9)
    n = field.grid.shape[0]
    phi = np.arange(n) * (2.0 * np.pi / n)
    assert bool(np.all(field.outline_delta(phi) >= field.grid[n // 2] - 1e-12))


def test_the_outline_is_the_envelope_over_latitude() -> None:
    """The outline matches a brute-force maximum of (1 + h) cos(lat) over latitude."""
    field = synthesize_relief_field(0.05, _CORR_DEG, 9)
    phi = np.linspace(0.0, 2.0 * np.pi, 97)[:-1]
    lats = np.linspace(-0.8, 0.8, 4001)
    lat_grid, phi_grid = np.meshgrid(lats, phi, indexing='ij')
    brute = ((1.0 + field.sample(lat_grid, phi_grid)) * np.cos(lat_grid)).max(axis=0) - 1.0
    np.testing.assert_allclose(field.outline_delta(phi), brute, atol=5e-4)


def _view_tilted(tilt: float) -> tuple[float, float]:
    """The direction toward the observer, leaning ``tilt`` radians from z toward x."""
    return math.sin(tilt), math.cos(tilt)


@pytest.mark.parametrize('tilt_deg', [0.0, 50.0])
def test_a_line_of_sight_just_outside_the_outline_reads_the_outline_point(
    tilt_deg: float,
) -> None:
    """A line of sight that just misses the surface reads the outline point beside it.

    A surface point projects to the radius ``(1 + h) cos(lat)``, and a line of sight
    1e-3 beyond the outline reads a point that projects within 1e-3 of the outline:
    the search samples the meridian a quarter of a field cell apart near its closest
    approach, and the outline envelope is good to 5e-4.

    Parameters:
        tilt_deg: The angle the view leans from the field's pole, degrees.
    """
    field = synthesize_relief_field(0.05, _CORR_DEG, 9)
    view = _view_tilted(math.radians(tilt_deg))
    phi = np.linspace(0.0, 2.0 * np.pi, 97)[:-1]
    outline = 1.0 + field.outline_delta(phi, view=view)
    rho = outline + 1e-3
    seen = visible_surface_directions(rho * np.cos(phi), rho * np.sin(phi), field, view=view)
    sin_lat = seen @ np.array([view[0], 0.0, view[1]])
    projected = (1.0 + field.sample_points(seen)) * np.sqrt(1.0 - sin_lat**2)
    np.testing.assert_allclose(projected, outline, rtol=0.0, atol=1e-3)


def test_a_line_of_sight_beyond_all_terrain_reads_the_turned_limb() -> None:
    """Beyond the highest terrain a line of sight reads the turned limb at its azimuth."""
    field = synthesize_relief_field(0.05, _CORR_DEG, 9)
    view = _view_tilted(math.radians(50.0))
    phi = np.linspace(0.0, 2.0 * np.pi, 13)[:-1]
    rho = 1.0 + field.h_max + 1e-6
    seen = visible_surface_directions(rho * np.cos(phi), rho * np.sin(phi), field, view=view)
    limb = np.stack([np.cos(phi) * view[1], np.sin(phi), -np.cos(phi) * view[0]], axis=-1)
    np.testing.assert_allclose(seen, limb, rtol=0.0, atol=1e-12)


def test_a_point_seen_moves_onto_its_own_line_of_sight() -> None:
    """A point beside its line of sight moves across the view onto it.

    It keeps its distance toward the observer, so it lands where the line of sight
    lies at that distance.
    """
    view_x, view_z = _view_tilted(math.radians(50.0))
    toward = np.array([view_x, 0.0, view_z])
    x = np.array([0.3, -0.6])
    y = np.array([-0.4, 0.1])
    on_line = np.stack([x * view_z, y, -x * view_x], axis=-1) + 0.7 * toward
    beside = on_line + np.array([0.01 * view_z, 0.02, -0.01 * view_x])
    moved = relief_sight.points_on_sight_lines(x, y, beside, view=(view_x, view_z))
    np.testing.assert_allclose(moved, on_line, rtol=0.0, atol=1e-15)


def test_the_slope_bound_holds_along_a_turned_line_of_sight() -> None:
    """The terrain along a turned line of sight is nowhere steeper than its bound.

    The bound decides which steps the search for ridge tops may pass over.  Each
    stretch here is the search's step, a quarter of a field cell.
    """
    field = synthesize_relief_field(0.05, _CORR_DEG, 9)
    rng = np.random.default_rng(2)
    phi = rng.uniform(0.0, 2.0 * np.pi, 5000)
    lines = relief_sight._SightLines(
        np.cos(phi), np.sin(phi), field, view=_view_tilted(math.radians(50.0))
    )
    index = np.arange(phi.size)
    width = np.pi / 2.0 / field.grid.shape[0]
    upper = rng.uniform(-np.pi / 2.0 + width, np.pi / 2.0, phi.size)
    lower = upper - width
    rise = np.abs(
        field.sample_points(lines.directions(upper, index))
        - field.sample_points(lines.directions(lower, index))
    )
    excess = rise / width - lines.slope_bound((upper, lower), index)
    assert float(excess.max()) <= 1e-9


def test_a_line_of_sight_passes_over_no_sliver_of_a_ridge() -> None:
    """A line of sight reads no terrain behind a ridge whose top pokes into it.

    At 5% relief and a 1-degree correlation length, a step a quarter of a field cell
    long passes over such a ridge top on 12 of these 4,000 lines of sight.  Sampled
    every 1/32 of a cell from the top of the relief shell down to the point the
    search reads, every line of sight stays outside the surface.  Points within a
    quarter of a cell above that point are left out, since the crossing is narrowed
    by interpolation within a step that long.
    """
    field = synthesize_relief_field(0.05, 1.0, 1)
    rng = np.random.default_rng(1)
    radius = np.sqrt(rng.random(4000))
    angle = rng.uniform(0.0, 2.0 * np.pi, 4000)
    x, y = radius * np.cos(angle), radius * np.sin(angle)
    seen_lat = np.arcsin(visible_surface_directions(x, y, field)[:, 2])
    cell = 2.0 * np.pi / field.grid.shape[0]
    lat_top = np.arccos(np.minimum(radius / (1.0 + field.h_max), 1.0))
    phi = np.mod(angle, 2.0 * np.pi)
    passed_over = 0
    for start in range(0, radius.size, 200):
        part = slice(start, start + 200)
        steps = int(np.ceil(float((lat_top[part] - seen_lat[part]).max()) / (cell / 32.0)))
        lats = lat_top[part, None] - (cell / 32.0) * np.arange(steps + 1)
        above = lats > (seen_lat[part] + cell / 4.0)[:, None]
        gap = (1.0 + field.sample(lats, np.broadcast_to(phi[part, None], lats.shape))) * np.cos(
            lats
        ) - radius[part, None]
        passed_over += int(np.any(above & (gap > 1e-12), axis=1).sum())
    assert passed_over == 0


def test_the_outline_departs_from_the_equator_slice_at_high_rms() -> None:
    """At 5% relief the outline differs from the equator slice by a sizable share of the RMS."""
    field = synthesize_relief_field(0.05, _CORR_DEG, 9)
    n = field.grid.shape[0]
    phi = np.arange(n) * (2.0 * np.pi / n)
    gap = field.outline_delta(phi) - field.grid[n // 2]
    assert float(np.sqrt(np.mean(gap**2))) > 0.3 * field.rms


def test_a_turned_outline_is_built_once_per_view() -> None:
    """A second request for the same field and view reads the cached outline."""
    clear_relief_caches()
    phi = np.linspace(0.0, 6.0, 50)
    view = (0.5, math.sqrt(0.75))
    first = synthesize_relief_field(0.014, 15.0, 3).outline_delta(phi, view=view)
    misses = relief._cached_turned_outline.cache_info().misses
    second = synthesize_relief_field(0.014, 15.0, 3).outline_delta(phi, view=view)
    assert relief._cached_turned_outline.cache_info().misses == misses
    np.testing.assert_array_equal(first, second)


def test_a_turned_outline_is_rebuilt_for_another_view() -> None:
    """A different view is a different outline."""
    clear_relief_caches()
    field = synthesize_relief_field(0.014, 15.0, 3)
    field.outline_delta(np.zeros(1), view=(0.5, math.sqrt(0.75)))
    field.outline_delta(np.zeros(1), view=(0.6, 0.8))
    assert relief._cached_turned_outline.cache_info().misses == 2


def test_an_albedo_field_draws_no_outline() -> None:
    """Asking a field without an outline for one fails loudly."""
    field = ReliefField(grid=np.zeros((64, 64)), rms=0.0, corr_deg=15.0, h_min=0.0, h_max=0.0)
    with pytest.raises(ValueError, match='no outline envelope'):
        field.outline_delta(np.zeros(3))


def _random_directions(count: int, seed: int) -> np.ndarray:
    """Uniform random unit vectors."""
    points = np.random.default_rng(seed).normal(size=(count, 3))
    directions: np.ndarray = points / np.linalg.norm(points, axis=1, keepdims=True)
    return directions


def test_the_slope_bound_covers_every_measured_gradient() -> None:
    """No surface gradient anywhere on the sphere exceeds the field's slope bound."""
    field = synthesize_relief_field(0.05, _CORR_DEG, 9)
    gradient = field.surface_gradient(_random_directions(20000, 1))
    assert float(np.linalg.norm(gradient, axis=1).max()) <= field.slope_max


def test_the_slope_bound_scales_with_the_rms() -> None:
    """Doubling the RMS doubles the slope bound."""
    single = synthesize_relief_field(0.02, _CORR_DEG, 9).slope_max
    double = synthesize_relief_field(0.04, _CORR_DEG, 9).slope_max
    assert double == pytest.approx(2.0 * single, rel=1e-12)


def test_the_surface_gradient_matches_finite_differences_in_latitude_and_longitude() -> None:
    """Away from the poles the gradient's components are the field's lat and lon slopes."""
    field = synthesize_relief_field(0.05, _CORR_DEG, 9)
    rng = np.random.default_rng(2)
    lat = rng.uniform(-1.0, 1.0, 200)
    lon = rng.uniform(0.0, 2.0 * np.pi, 200)
    points = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=1)
    east = np.stack([-np.sin(lon), np.cos(lon), np.zeros_like(lon)], axis=1)
    north = np.stack([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)], axis=1)
    gradient = field.surface_gradient(points)
    delta = 1e-4
    d_lat = (field.sample(lat + delta, lon) - field.sample(lat - delta, lon)) / (2.0 * delta)
    d_lon = (field.sample(lat, lon + delta) - field.sample(lat, lon - delta)) / (
        2.0 * delta * np.cos(lat)
    )
    scale = field.slope_max
    np.testing.assert_allclose(np.sum(gradient * north, axis=1), d_lat, atol=0.15 * scale)
    np.testing.assert_allclose(np.sum(gradient * east, axis=1), d_lon, atol=0.15 * scale)


def test_sample_wraps_periodically() -> None:
    """Sampling wraps in both coordinates (the field lives on a torus)."""
    field = synthesize_relief_field(_RMS, _CORR_DEG, 9)
    lat = np.array([0.3])
    lon = np.array([1.1])
    np.testing.assert_allclose(
        field.sample(lat, lon), field.sample(lat + 2.0 * np.pi, lon + 2.0 * np.pi), atol=1e-12
    )


def test_sample_reads_one_surface_point_by_either_name() -> None:
    """(lat, lon) and (pi - lat, lon + pi) name one point and sample one height.

    The torus covers the sphere twice; past a pole the grid must continue onto the
    far side of the same surface.
    """
    field = synthesize_relief_field(_RMS, _CORR_DEG, 9)
    rng = np.random.default_rng(4)
    lat = rng.uniform(-np.pi / 2.0, np.pi / 2.0, 200)
    lon = rng.uniform(0.0, 2.0 * np.pi, 200)
    np.testing.assert_allclose(
        field.sample(np.pi - lat, lon + np.pi), field.sample(lat, lon), atol=1e-12
    )


# ---------------------------------------------------------------------------
# Cast shadows: the exact ray march.
# ---------------------------------------------------------------------------

_RIDGE_GRID = 512


def _ridge_field(height: float, *, lon_deg: tuple[float, float] = (9.0, 11.0)) -> ReliefField:
    """Flat terrain with a ``height`` ridge between two longitudes, 9 and 11 degrees."""
    grid = np.zeros((_RIDGE_GRID, _RIDGE_GRID), dtype=np.float64)
    lon = np.arange(_RIDGE_GRID) * (360.0 / _RIDGE_GRID)
    grid[:, (lon >= lon_deg[0]) & (lon <= lon_deg[1])] = height
    return ReliefField(
        grid=grid, rms=height, corr_deg=1.0, h_min=0.0, h_max=height, slope_max=100.0
    )


def _equator_point_shadowed(
    height: float,
    elevation_deg: float,
    *,
    radius: float = 1.0,
    lon_deg: tuple[float, float] = (9.0, 11.0),
    step: float = 2.0 * np.pi / 8192,
) -> bool:
    """Whether the ridge shadows the equator point at longitude 0, sun toward +lon.

    The point sits on flat ground, so its ray toward the sun is the line through
    ``(1, 0)`` at ``elevation_deg`` above the tangent; in polar form it lies at
    radius ``cos(e) / cos(lon + e)``, 1.0267 at the ridge's near edge for
    ``e`` = 5 degrees.

    Parameters:
        height: The ridge's height.
        elevation_deg: The sun's elevation above the flat ground, degrees.
        radius: The point's distance from the center; below 1 it lies inside the
            ground.
        lon_deg: The ridge's longitudes, degrees.
        step: The march's step.
    """
    e = math.radians(elevation_deg)
    sun = np.array([math.sin(e), math.cos(e), 0.0])
    shadowed = cast_shadows(
        np.array([[radius, 0.0, 0.0]]), sun, _ridge_field(height, lon_deg=lon_deg), step=step
    )
    return bool(shadowed[0])


def test_a_ridge_above_the_ray_casts_a_shadow() -> None:
    """A 4% ridge rises above the 5 degree ray's 2.67% at its near edge."""
    assert _equator_point_shadowed(0.04, 5.0)


def test_a_ridge_below_the_ray_casts_none() -> None:
    """A 2% ridge stays under the same ray."""
    assert not _equator_point_shadowed(0.02, 5.0)


def test_a_higher_sun_clears_the_ridge() -> None:
    """At 15 degrees the ray stands at 6.3% over the ridge, clearing the 4% one."""
    assert not _equator_point_shadowed(0.04, 15.0)


def test_the_ground_a_point_lies_in_casts_no_shadow() -> None:
    """A ray that starts inside the ground under the point is not shadowed by it.

    A point found by a search lies on the surface only to the search's precision.
    This one lies 1e-4 inside flat ground, and its ray rises above the ground only
    after more than one sample; the ridge beyond stays under a 15-degree ray.
    """
    assert not _equator_point_shadowed(0.04, 15.0, radius=1.0 - 1e-4)


def test_a_wall_within_one_step_casts_a_shadow() -> None:
    """A wall nearer than one step still shows sky between itself and the point.

    The step here is three field cells, and the wall begins one cell from the point,
    so a sample a whole step out already lies inside the wall.  The first step's
    finer samples see the ray rise off the ground before it meets the wall.
    """
    cell = 2.0 * np.pi / _RIDGE_GRID
    assert _equator_point_shadowed(0.04, 5.0, lon_deg=(1.0, 6.0), step=3.0 * cell)


def test_a_wall_nearer_than_the_finer_spacing_casts_a_shadow() -> None:
    """A wall nearer than the first step's finer spacing still casts a shadow.

    The step here is 16 field cells, so the first step's even samples lie 2 cells
    apart, and the wall rises from flat ground between 1 and 2 cells from the point.
    The samples nearer the point see the ray rise off the ground before it meets the
    wall.
    """
    cell = 2.0 * np.pi / _RIDGE_GRID
    assert _equator_point_shadowed(0.04, 5.0, lon_deg=(1.0, 6.0), step=16.0 * cell)


def test_flat_terrain_casts_no_shadow() -> None:
    """A field with no height range shadows nothing."""
    flat = ReliefField(grid=np.full((64, 64), 0.01), rms=0.0, corr_deg=15.0, h_min=0.01, h_max=0.01)
    sun = np.array([0.1, 0.995, 0.0])
    assert not cast_shadows(1.01 * _random_directions(50, 3), sun, flat, step=0.01).any()


@pytest.mark.parametrize(
    ('sun_deg', 'view_deg', 'turned'),
    [(0.5, 90.0, True), (3.0, 90.0, False), (0.5, 0.5, False)],
    ids=['low-sun', 'higher-sun', 'unseen-slope'],
)
def test_ground_turned_from_the_sun(sun_deg: float, view_deg: float, turned: bool) -> None:
    """Ground that slopes away from a low sun, seen by the camera, turns from the sun.

    The terrain rises along the equator toward the sun at a slope of 0.02, about 1.15
    degrees, so a sun 0.5 degrees above the smooth ground lies below the slope and one
    at 3 degrees lies above it.  Seen from 0.5 degrees above the ground on the sun's
    side, the slope faces away from the camera too, and there the camera cannot see
    it, so it is not counted.

    Parameters:
        sun_deg: The sun's elevation above the smooth ground toward the rise, degrees.
        view_deg: The camera's elevation above the smooth ground on the same side.
        turned: Whether the ground counts as turned from the sun.
    """
    lon = np.arange(_RIDGE_GRID) * (2.0 * np.pi / _RIDGE_GRID)
    grid = np.broadcast_to(0.02 * np.sin(lon), (_RIDGE_GRID, _RIDGE_GRID)).copy()
    field = ReliefField(grid=grid, rms=0.014, corr_deg=1.0, h_min=-0.02, h_max=0.02)

    def toward(elevation_deg: float) -> np.ndarray:
        e = math.radians(elevation_deg)
        return np.array([math.sin(e), math.cos(e), 0.0])

    result = turned_from_sun(np.array([[1.0, 0.0, 0.0]]), toward(sun_deg), toward(view_deg), field)
    assert bool(result[0]) is turned


def test_a_point_on_its_line_of_sight_settles_onto_the_surface() -> None:
    """A point inside or outside the terrain moves along its line of sight to the surface.

    Points a third of a field cell off the surface on their lines of sight, both ways,
    end just outside it, their depth below it within 1/4096 of a cell of 0.
    """
    field = synthesize_relief_field(0.05, _CORR_DEG, 9)
    view = _view_tilted(math.radians(50.0))
    toward = np.array([view[0], 0.0, view[1]])
    rng = np.random.default_rng(5)
    rho = np.sqrt(rng.uniform(0.0, 0.9, 400))
    phi = rng.uniform(0.0, 2.0 * np.pi, 400)
    x, y = rho * np.cos(phi), rho * np.sin(phi)
    seen = visible_surface_directions(x, y, field, view=view)
    surface = seen * (1.0 + field.sample_points(seen))[:, np.newaxis]
    on_line = relief_sight.points_on_sight_lines(x, y, surface, view=view)
    cell = 2.0 * np.pi / field.grid.shape[0]
    offset = np.where(np.arange(400) % 2 == 0, cell / 3.0, -cell / 3.0)
    settled = relief_sight.settle_on_surface(
        on_line + offset[:, np.newaxis] * toward, field, view=view
    )
    depth = field.depth_below(settled)
    assert float(depth.max()) <= 0.0
    assert float(depth.min()) > -cell / 4096.0


@pytest.mark.parametrize(
    'step', [0.0, -0.01, math.nan, math.inf], ids=['zero', 'negative', 'nan', 'inf']
)
def test_cast_shadows_refuses_a_step_that_never_leaves_the_shell(step: float) -> None:
    """A step that isn't finite and positive raises instead of marching forever."""
    field = synthesize_relief_field(0.035, 12.0, 2)
    sun = np.array([0.1, 0.995, 0.0])
    with pytest.raises(ValueError, match='step must be finite and positive'):
        cast_shadows(_random_directions(5, 3), sun, field, step=step)


def test_a_finer_step_changes_few_shadow_decisions() -> None:
    """Halving an eighth-cell step flips under 3% of a realization's cast shadows."""
    field = synthesize_relief_field(0.035, 12.0, 2)
    directions = _random_directions(20000, 4)
    directions[:, 2] = np.abs(directions[:, 2])
    points = directions * (1.0 + field.sample_points(directions))[:, np.newaxis]
    sun = np.array([0.5, 0.2, 0.84])
    sun /= np.linalg.norm(sun)
    cell = 2.0 * np.pi / field.grid.shape[0]
    coarse = cast_shadows(points, sun, field, step=cell / 8.0)
    fine = cast_shadows(points, sun, field, step=cell / 16.0)
    assert int(fine.sum()) > 200
    assert int((coarse != fine).sum()) < 0.03 * int(fine.sum())


def _brute_force_turned_envelope(
    field: ReliefField, phi: float, *, tilt: float, lats: int = 4001
) -> float:
    """The outline envelope at one azimuth for a view tipped by ``tilt`` toward x.

    The field's own limb circle and pole, sampled densely in latitude, are turned
    about y so the pole points along the view, and the envelope is the largest
    projected radius along the azimuth.

    Parameters:
        field: The relief realization.
        phi: The azimuth around the turned limb, radians.
        tilt: The angle the view leans from z toward x, radians.
        lats: The number of latitude samples.

    Returns:
        The envelope less 1.
    """
    lat = np.linspace(-np.pi / 2, np.pi / 2, lats)
    untilted = np.stack(
        [np.cos(lat) * math.cos(phi), np.cos(lat) * math.sin(phi), np.sin(lat)], axis=-1
    )
    turn = np.array(
        [
            [math.cos(tilt), 0.0, math.sin(tilt)],
            [0.0, 1.0, 0.0],
            [-math.sin(tilt), 0.0, math.cos(tilt)],
        ]
    )
    points = untilted @ turn.T
    return float(np.max((1.0 + field.sample_points(points)) * np.cos(lat))) - 1.0


@pytest.mark.parametrize('phi', [0.3, 1.9, 4.4])
def test_the_outline_envelope_follows_a_turned_view(phi: float) -> None:
    """Seen 50 degrees from the pole, the envelope is the turned limb circle's.

    Parameters:
        phi: The azimuth around the turned limb, radians.
    """
    field = synthesize_relief_field(0.05, 15.0, 3)
    tilt = math.radians(50.0)
    expected = _brute_force_turned_envelope(field, phi, tilt=tilt)
    got = float(field.outline_delta(np.array([phi]), view=_view_tilted(tilt))[0])
    assert got == pytest.approx(expected, abs=5e-4)


def test_a_turned_relief_spheres_outline_follows_the_turned_limb() -> None:
    """A relief sphere seen 50 degrees from its pole draws the turned limb's outline.

    Each pixel in the limb band is inside exactly when its normalized distance lies
    below 1 plus the brute-force envelope at its azimuth; pixels within 1e-3 of that
    edge are left out, where the stored envelope's sampling decides.
    """
    tilt = math.radians(50.0)
    field = synthesize_relief_field(0.05, 15.0, 3)
    grid = project_ellipsoid(
        (72, 72), (36.0, 36.0), 30.0, semi_b_px=30.0, semi_c_px=30.0, sub_observer_lat=tilt
    )
    mask = silhouette_mask(grid, field) > 0.0
    e = np.sqrt(grid.ellipse_dist_sq)
    band = (e > 0.85) & (e < 1.15)
    phi = np.arctan2(grid.u_rot, grid.v_rot)
    envelope = np.array(
        [_brute_force_turned_envelope(field, p, tilt=tilt, lats=1001) for p in phi[band]]
    )
    decided = np.abs(e[band] - (1.0 + envelope)) > 1e-3
    np.testing.assert_array_equal(mask[band][decided], (e[band] < 1.0 + envelope)[decided])
