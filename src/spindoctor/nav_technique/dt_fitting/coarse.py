"""Coarse acquisition: polyline rasterization, integer search, polarity.

The first stage of the shared DT pipeline -- render the model polyline to a
binary mask, find the best integer shift against the image edge mask, and
classify each vertex by gradient polarity.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import cast

import numpy as np

from spindoctor.nav_technique.dt_fitting.constants import (
    DEFAULT_COARSE_MIN_SUPPORT_FRACTION,
)
from spindoctor.nav_technique.dt_fitting.transforms import (
    _rotate_directions,
    _rotate_vertices,
)
from spindoctor.support.types import NDArrayBoolType, NDArrayFloatType

__all__ = [
    'CoarseSearchResult',
    'build_polyline_mask',
    'coarse_edge_strength_search_scored',
    'coarse_ncc_search',
    'coarse_ncc_search_scored',
    'coarse_polarity_search_scored',
    'coarse_search_over_rotation',
    'edge_strength_score',
    'polarity_filter',
    'rotation_seed_angles_rad',
]

_COARSE_SHIFT_SPACING_PX = 1.0
"""Spacing of the integer coarse search's shift grid, in pixels.

The rotation seed's angle grid is sized against it; see
:func:`rotation_seed_angles_rad`.
"""

_READ_SHARE_ROUNDING = 1.0e-12
"""Slack given to a read share compared against a floor taken from another share.

A share is a ratio of counts, so one equal to the floor can land a rounding step
below it; see :func:`coarse_search_over_rotation`.
"""


def _validate_search_window(search_window_vu: tuple[int, int]) -> tuple[int, int]:
    """Validate a ``(margin_v, margin_u)`` search window and return it as ints.

    Shared by the coarse search entry points so the mask-overlap and the
    polarity-weighted variants reject malformed windows with identical
    messages.  Booleans are rejected because ``bool`` is an ``int`` subclass
    and a ``True`` margin is far more likely a caller mistake than an
    intended one-pixel window.

    Parameters:
        search_window_vu: ``(margin_v, margin_u)`` non-negative integers
            bounding the search range in v and u.

    Returns:
        ``(margin_v, margin_u)`` as plain ints.

    Raises:
        TypeError: if either entry is not an int.
        ValueError: if the argument is not a length-2 sequence or an entry
            is negative.
    """
    if not isinstance(search_window_vu, tuple | list) or len(search_window_vu) != 2:
        raise ValueError(
            f'search_window_vu must be a length-2 sequence of ints; got {search_window_vu!r}'
        )
    margin_v_raw, margin_u_raw = search_window_vu[0], search_window_vu[1]
    if not isinstance(margin_v_raw, int) or isinstance(margin_v_raw, bool):
        raise TypeError(f'search_window_vu[0] must be int; got {type(margin_v_raw).__name__}')
    if not isinstance(margin_u_raw, int) or isinstance(margin_u_raw, bool):
        raise TypeError(f'search_window_vu[1] must be int; got {type(margin_u_raw).__name__}')
    if margin_v_raw < 0 or margin_u_raw < 0:
        raise ValueError(f'search_window_vu must be non-negative; got {search_window_vu!r}')
    return margin_v_raw, margin_u_raw


@dataclass(frozen=True)
class CoarseSearchResult:
    """Structured output of :func:`coarse_ncc_search_scored`.

    Parameters:
        offset_vu: ``(dv, du)`` integer offset pair at the peak.
        score: The winning shift's match fraction -- the fraction of its
            in-bounds RASTERIZED POLYLINE PIXELS landing on edge pixels, in
            ``[0, 1]``.  Note the denominator counts mask pixels, not model
            vertices: :func:`build_polyline_mask` collapses vertices that
            round to the same pixel, so this is not directly comparable to
            a per-vertex count such as a technique's Tukey inlier count.
            ``0.0`` when the polyline is empty or no candidate shift was
            eligible.  A low score means the coarse acquisition never had a
            lock: even at its best shift, most of the model found no
            detected edge underneath it.
        rotation_rad: The model rotation, in radians about the search's pivot,
            at which ``offset_vu`` was found.  ``0.0`` from every plain search;
            :func:`coarse_search_over_rotation` sets it to the winning angle.
        read_share: With a read mask, the share of the model that counts at
            ``offset_vu``: the vertices that count over all the vertices or, for a
            search over the rasterized model, the pixels that count over all its
            pixels; ``0.0`` from a search without one.
        max_read_share: With a read mask, the largest such share at any shift the
            search scored; ``0.0`` from a search without one.
    """

    offset_vu: tuple[int, int]
    score: float
    rotation_rad: float = 0.0
    read_share: float = 0.0
    max_read_share: float = 0.0


def _best_supported_shift(
    shifts: list[tuple[int, float, int, int]],
    min_support_fraction: float,
    n_points: int,
    *,
    min_read_share: float = 0.0,
) -> tuple[int, int, float, float, float]:
    """Pick the winning shift among those with enough counted vertices.

    With a read mask the minimum support is a fraction of the largest number of vertices
    that count at any shift of the window, which is known only after every shift is seen,
    so a search records ``(count, score, dv, du)`` for each shift it scores and this
    picks the winner afterward.  A shift is eligible if its count is at least
    ``min_support_fraction`` times the largest count and at least ``min_read_share``
    of the model's points; the highest score wins, ties going to the smaller
    ``(|dv| + |du|, |dv|, dv, du)``.

    Parameters:
        shifts: ``(count, score, dv, du)`` for every shift with a counted vertex.
        min_support_fraction: The fraction of the largest count a shift needs.
        n_points: The number of points in the model the counts are taken over.
        min_read_share: The smallest share of the ``n_points`` that must count at a
            shift for it to be eligible.

    Returns:
        ``(dv, du, score, read_share, max_read_share)``: the winner, the share of the
        model that counts at it, and the largest share at any shift;
        ``(0, 0, -1.0, 0.0, 0.0)`` when ``shifts`` is empty.
    """
    best_dv = 0
    best_du = 0
    best_score = -1.0
    best_count = 0
    best_key = (math.inf, math.inf, math.inf, math.inf)
    if not shifts:
        return best_dv, best_du, best_score, 0.0, 0.0
    max_count = max(count for count, _, _, _ in shifts)
    min_support = max(min_support_fraction * float(max_count), min_read_share * float(n_points))
    for count, score, dv, du in shifts:
        if float(count) < min_support:
            continue
        key = (abs(dv) + abs(du), abs(dv), dv, du)
        if score > best_score or (score == best_score and key < best_key):
            best_score = score
            best_key = key
            best_dv = dv
            best_du = du
            best_count = count
    return (
        best_dv,
        best_du,
        best_score,
        float(best_count) / float(n_points),
        float(max_count) / float(n_points),
    )


def coarse_ncc_search(
    edge_mask: NDArrayBoolType,
    polyline_mask: NDArrayBoolType,
    search_window_vu: tuple[int, int],
    *,
    read_mask: NDArrayBoolType | None = None,
    min_support_fraction: float = DEFAULT_COARSE_MIN_SUPPORT_FRACTION,
) -> tuple[int, int]:
    """Return the integer offset that maximizes the normalized overlap of two masks.

    For each integer shift ``(dv, du)`` in
    ``[-margin_v, +margin_v] x [-margin_u, +margin_u]`` the score is the
    fraction of in-bounds polyline vertices that land on an edge pixel,
    ``f(dv, du) = (sum_{v, u} polyline_mask[v, u] * edge_mask[v + dv, u + du])
    / N_in_bounds(dv, du)``, where ``N_in_bounds`` is the number of polyline
    vertices that remain inside the image after the shift.  Dividing the raw
    overlap count by the in-bounds vertex count removes the bias of a raw
    overlap count toward shifts that simply keep more vertices in bounds.
    Note this per-vertex match fraction is NOT the binary normalized
    cross-correlation (a binary NCC normalizes by ``sqrt(N_in_bounds)``, not
    ``N_in_bounds``, so its argmax can differ); the plain fraction is used
    because it fully cancels the in-bounds-count advantage, at the cost of
    over-rewarding shifts with very few surviving vertices.  That failure
    mode is closed by the minimum-support guard: a shift whose in-bounds
    vertex fraction falls below ``min_support_fraction`` is ineligible (with a read
    mask, the fraction is of the most vertices that count at any shift), so a
    perfect score on a handful of edge-pixel stragglers cannot beat a dense
    well-supported match (see :data:`DEFAULT_COARSE_MIN_SUPPORT_FRACTION`).

    Ties are broken by the smaller ``(|dv| + |du|, |dv|, dv, du)`` tuple,
    so the nearest-to-origin shift (by Manhattan distance) wins on
    perfectly flat inputs.

    Parameters:
        edge_mask: ``(H, W)`` boolean image edge map.
        polyline_mask: ``(H, W)`` boolean model polyline mask aligned to
            ``edge_mask``.  Must have the same shape as ``edge_mask``.
        search_window_vu: ``(margin_v, margin_u)`` non-negative integers
            bounding the search range in v and u.
        read_mask: Optional ``(H, W)`` mask of valid pixels (see
            :func:`read_gradient_mask`).  A vertex counts at a shift only if it lands on
            a valid pixel there; the score is taken over the counted vertices and the
            minimum support applies to their number.  ``None`` counts every vertex
            inside the array.
        min_support_fraction: Minimum fraction of the polyline's vertices
            that must count after a candidate shift for that shift to be
            eligible.  Without ``read_mask`` the fraction is of every vertex, and the
            zero shift keeps every mask vertex in bounds, so with any value at most
            1.0 at least one candidate is always eligible when the window includes the
            origin.  With ``read_mask`` it is of the largest number of vertices that
            count at any shift of the window, so a polyline lying mostly on unread
            pixels still has eligible shifts.

    Returns:
        ``(dv, du)`` integer offset pair at the peak.

    Raises:
        TypeError: if either entry of ``search_window_vu`` is not an int.
        ValueError: if shapes disagree, masks are not 2-D,
            ``search_window_vu`` is not a length-2 sequence of
            non-negative ints, or ``min_support_fraction`` is outside
            ``[0, 1]``.
    """
    return coarse_ncc_search_scored(
        edge_mask,
        polyline_mask,
        search_window_vu,
        read_mask=read_mask,
        min_support_fraction=min_support_fraction,
    ).offset_vu


def coarse_ncc_search_scored(
    edge_mask: NDArrayBoolType,
    polyline_mask: NDArrayBoolType,
    search_window_vu: tuple[int, int],
    *,
    read_mask: NDArrayBoolType | None = None,
    min_support_fraction: float = DEFAULT_COARSE_MIN_SUPPORT_FRACTION,
    min_read_share: float = 0.0,
) -> CoarseSearchResult:
    """Run :func:`coarse_ncc_search` and also report the winning peak's score.

    Identical search to :func:`coarse_ncc_search` (same arguments, same
    validation, same tie-breaking); additionally returns the winning shift's
    per-vertex match fraction so callers can gate on coarse-acquisition
    quality.  The DT techniques call this form; the offset-only form is the
    convenience wrapper.

    Parameters:
        edge_mask: See :func:`coarse_ncc_search`.
        polyline_mask: See :func:`coarse_ncc_search`.
        search_window_vu: See :func:`coarse_ncc_search`.
        read_mask: See :func:`coarse_ncc_search`.
        min_support_fraction: See :func:`coarse_ncc_search`.
        min_read_share: With ``read_mask``, the smallest share of the model's pixels
            that must count at a shift for it to be eligible, on top of
            ``min_support_fraction``; :func:`coarse_search_over_rotation` passes the
            floor it holds every angle to.

    Returns:
        :class:`CoarseSearchResult` with the peak offset and its match
        fraction.

    Raises:
        TypeError: if either entry of ``search_window_vu`` is not an int.
        ValueError: same conditions as :func:`coarse_ncc_search`.
    """
    if edge_mask.ndim != 2 or polyline_mask.ndim != 2:
        raise ValueError(
            'edge_mask and polyline_mask must be 2-D; got '
            f'ndims {edge_mask.ndim}, {polyline_mask.ndim}'
        )
    if edge_mask.shape != polyline_mask.shape:
        raise ValueError(
            f'shape mismatch: edge_mask {edge_mask.shape} vs polyline_mask {polyline_mask.shape}'
        )
    # Validate explicitly rather than relying on int() coercion, which would
    # silently truncate floats and raise an unhelpful IndexError on
    # wrong-length sequences.
    margin_v, margin_u = _validate_search_window(search_window_vu)
    if not 0.0 <= min_support_fraction <= 1.0:
        raise ValueError(f'min_support_fraction must be in [0, 1]; got {min_support_fraction!r}')
    height, width = edge_mask.shape
    edge_f = edge_mask.astype(np.float64, copy=False)
    # Scan the bounded window directly: brute-force over O(margin_v * margin_u)
    # offsets is faster than FFT for the typical (50, 50) margins on a
    # 1024 x 1024 image because the cross-correlation involves only the
    # sparse polyline support.  Pre-fetching the polyline indices avoids
    # repeat numpy re-broadcasts.
    poly_vs, poly_us = np.where(polyline_mask)
    if poly_vs.size == 0:
        return CoarseSearchResult(offset_vu=(0, 0), score=0.0)
    # Minimum in-bounds vertex count for a candidate shift to be eligible.
    # The per-vertex match fraction below is a ratio over the surviving
    # vertices, so a shift that clips nearly the whole polyline off-frame
    # can score a perfect 1.0 from a few edge-pixel stragglers; requiring
    # at least this many survivors keeps such shifts out of the running.
    min_support = min_support_fraction * float(poly_vs.size)
    shifts: list[tuple[int, float, int, int]] = []
    best_dv = 0
    best_du = 0
    best_score = -1.0
    best_key = (math.inf, math.inf, math.inf, math.inf)
    for dv in range(-margin_v, margin_v + 1):
        shifted_v = poly_vs + dv
        valid_v = (shifted_v >= 0) & (shifted_v < height)
        if not valid_v.any():
            continue
        for du in range(-margin_u, margin_u + 1):
            shifted_u = poly_us + du
            valid = valid_v & (shifted_u >= 0) & (shifted_u < width)
            if read_mask is not None:
                valid &= read_mask[
                    np.clip(shifted_v, 0, height - 1), np.clip(shifted_u, 0, width - 1)
                ]
            if not valid.any():
                continue
            sv = shifted_v[valid]
            su = shifted_u[valid]
            if read_mask is None and float(sv.size) < min_support:
                # Too few vertices survive this shift for the match
                # fraction to be trustworthy; the candidate is ineligible.
                continue
            # Score is the fraction of in-bounds polyline points (after the
            # shift) that fall on edge pixels: the raw overlap count divided
            # by the in-bounds vertex count.  Normalizing by ``sv.size``
            # (== valid.sum(), guaranteed >= 1 by the ``valid.any()`` check
            # above) removes the raw count's bias toward shifts that keep
            # more vertices in bounds.  This is not the binary NCC (which
            # would divide by ``sqrt(sv.size)``); see the docstring.
            score = float(edge_f[sv, su].sum()) / float(sv.size)
            if read_mask is not None:
                shifts.append((int(sv.size), score, dv, du))
                continue
            key = (abs(dv) + abs(du), abs(dv), dv, du)
            if score > best_score or (score == best_score and key < best_key):
                best_score = score
                best_key = key
                best_dv = dv
                best_du = du
    read_share = max_read_share = 0.0
    if read_mask is not None:
        best_dv, best_du, best_score, read_share, max_read_share = _best_supported_shift(
            shifts, min_support_fraction, poly_vs.size, min_read_share=min_read_share
        )
    return CoarseSearchResult(
        offset_vu=(best_dv, best_du),
        score=max(best_score, 0.0),
        read_share=read_share,
        max_read_share=max_read_share,
    )


def coarse_polarity_search_scored(
    edge_mask: NDArrayBoolType,
    image_gradient_vu: NDArrayFloatType,
    vertices_vu: NDArrayFloatType,
    normals_vu: NDArrayFloatType,
    search_window_vu: tuple[int, int],
    *,
    read_mask: NDArrayBoolType | None = None,
    min_support_fraction: float = DEFAULT_COARSE_MIN_SUPPORT_FRACTION,
    min_read_share: float = 0.0,
) -> CoarseSearchResult:
    """Integer coarse search scored by polarity-weighted edge overlap.

    A polarity-blind mask-overlap search (:func:`coarse_ncc_search_scored`)
    counts a model vertex as a match whenever it lands on any detected edge
    pixel, regardless of that edge's orientation.  In a cluttered scene --
    a ring ansa behind a limb, the terminator on a lit disc, a second moon
    in the field -- a dense population of unrelated edges can outscore the
    short true-limb arc, seeding the Levenberg-Marquardt stage in the wrong
    basin where it converges to a confident-but-wrong offset.

    This search adds the discriminator the mask-overlap count discards: the
    *direction* of the image gradient under each vertex.  A vertex still has
    to land on a detected edge pixel (the same density-neutral binary signal
    the overlap search uses), but its contribution is then weighted by
    ``max(0, cos theta)``, where ``theta`` is the angle between the model's
    per-vertex outward normal and the image gradient vector sampled at the
    shifted vertex.  A vertex whose local edge runs the wrong way (gradient
    anti-parallel to the model normal -- a terminator, a far-side ring edge,
    a crater rim) contributes nothing; an unrelated clutter edge at a random
    orientation contributes on average only ``1 / pi ~ 0.32`` of its overlap.
    The true limb, whose edges run along the predicted normals by
    construction, keeps nearly full weight.  Only the gradient *direction*
    enters (both vectors are unit-normalized before the dot product), so a
    faint-but-correctly-oriented true edge is never out-weighted by a bright
    high-contrast clutter edge -- decoupling the score from edge magnitude is
    what keeps a high-contrast distractor from dominating.

    Where the model normals are perfectly aligned with the image gradient
    (``cos theta = 1`` at every vertex) each match reverts to a hard 0/1 and
    the score becomes the plain per-vertex edge-overlap fraction, so the seed
    is unchanged on clean, uncluttered frames; the search only diverges from
    the overlap argmax where polarity actually discriminates.  (The absolute
    score is not identical to :func:`coarse_ncc_search_scored`'s even at
    ``cos theta = 1``: this search divides the match sum by the raw in-bounds
    vertex count, whereas the mask-overlap search divides by the count of
    distinct rasterized pixels, which collapses vertices that round together.
    Only the argmax matters for seeding, and it coincides in the aligned case.)

    The score is defined and validated identically to
    :func:`coarse_ncc_search_scored` -- the per-vertex weighted match summed
    over the in-bounds vertices and divided by their count, with the same
    minimum-support guard against near-fully-clipped shifts and the same
    ``(|dv| + |du|, |dv|, dv, du)`` tie-break -- except that each match is
    the polarity weight in ``[0, 1]`` rather than a hard 0/1.  The reported
    :attr:`CoarseSearchResult.score` is therefore the winning shift's mean
    polarity-weighted match fraction, a stricter acquisition-quality signal
    than the polarity-blind fraction for the shared coarse-peak spurious
    gate to consume.

    Parameters:
        edge_mask: ``(H, W)`` boolean image edge map.
        image_gradient_vu: ``(H, W, 2)`` per-pixel gradient vector as
            produced by
            :func:`spindoctor.nav_orchestrator.image_derivatives.compute_image_gradient_vu`,
            aligned to ``edge_mask``.
        vertices_vu: ``(N, 2)`` model polyline vertex positions in ``(v, u)``.
        normals_vu: ``(N, 2)`` model outward normal at each vertex, in the
            same polarity convention as :func:`polarity_filter` (the
            direction the image gradient is expected to point at a matching
            edge).  Need not be unit length; each normal is normalized
            internally.
        search_window_vu: ``(margin_v, margin_u)`` non-negative integers
            bounding the search range in v and u.
        read_mask: Optional ``(H, W)`` mask of valid pixels (see
            :func:`read_gradient_mask`).  A vertex counts at a shift only if it lands on
            a valid pixel there; the score is taken over the counted vertices and the
            minimum support applies to their number.  ``None`` counts every vertex
            inside the array.
        min_support_fraction: Minimum fraction of the vertices that must count after a
            candidate shift for that shift to be eligible, taken of the largest number
            that count at any shift of the window when ``read_mask`` is given.  See
            :func:`coarse_ncc_search`.
        min_read_share: With ``read_mask``, the smallest share of the vertices that must
            count at a shift for it to be eligible, on top of ``min_support_fraction``;
            :func:`coarse_search_over_rotation` passes the floor it holds every angle
            to.

    Returns:
        :class:`CoarseSearchResult` with the peak integer offset and its
        mean polarity-weighted match fraction.

    Raises:
        TypeError: if either entry of ``search_window_vu`` is not an int.
        ValueError: if array shapes disagree, ``search_window_vu`` is not a
            length-2 sequence of non-negative ints, or ``min_support_fraction``
            is outside ``[0, 1]``.
    """
    if edge_mask.ndim != 2:
        raise ValueError(f'edge_mask must be 2-D; got ndim={edge_mask.ndim}')
    if image_gradient_vu.ndim != 3 or image_gradient_vu.shape[2] != 2:
        raise ValueError(
            f'image_gradient_vu must have shape (H, W, 2); got {image_gradient_vu.shape}'
        )
    if image_gradient_vu.shape[:2] != edge_mask.shape:
        raise ValueError(
            f'shape mismatch: edge_mask {edge_mask.shape} vs '
            f'image_gradient_vu {image_gradient_vu.shape[:2]}'
        )
    verts = np.asarray(vertices_vu, np.float64)
    norms = np.asarray(normals_vu, np.float64)
    if verts.ndim != 2 or verts.shape[1] != 2:
        raise ValueError(f'vertices_vu must have shape (N, 2); got {verts.shape}')
    if norms.shape != verts.shape:
        raise ValueError(f'normals_vu must match vertices_vu shape; got {norms.shape}')
    margin_v, margin_u = _validate_search_window(search_window_vu)
    if not 0.0 <= min_support_fraction <= 1.0:
        raise ValueError(f'min_support_fraction must be in [0, 1]; got {min_support_fraction!r}')
    height, width = edge_mask.shape
    n_vertices = int(verts.shape[0])
    if n_vertices == 0:
        return CoarseSearchResult(offset_vu=(0, 0), score=0.0)
    # Round the vertices once; an integer shift commutes with rounding, so the
    # sampled pixel for shift (dv, du) is (round(v) + dv, round(u) + du).
    base_v = np.rint(verts[:, 0]).astype(np.int64)
    base_u = np.rint(verts[:, 1]).astype(np.int64)
    # Unit-normalize the model normals up front; a degenerate zero normal
    # gets a zero unit vector so it can never contribute a match.
    norm_len = np.hypot(norms[:, 0], norms[:, 1])
    safe_len = np.where(norm_len > 0.0, norm_len, 1.0)
    unit_n_v = norms[:, 0] / safe_len
    unit_n_u = norms[:, 1] / safe_len
    grad_v_img = image_gradient_vu[:, :, 0]
    grad_u_img = image_gradient_vu[:, :, 1]
    min_support = min_support_fraction * float(base_v.size)
    shifts: list[tuple[int, float, int, int]] = []
    best_dv = 0
    best_du = 0
    best_score = -1.0
    best_key = (math.inf, math.inf, math.inf, math.inf)
    for dv in range(-margin_v, margin_v + 1):
        shifted_v = base_v + dv
        valid_v = (shifted_v >= 0) & (shifted_v < height)
        if not valid_v.any():
            continue
        for du in range(-margin_u, margin_u + 1):
            shifted_u = base_u + du
            valid = valid_v & (shifted_u >= 0) & (shifted_u < width)
            if read_mask is not None:
                valid &= read_mask[
                    np.clip(shifted_v, 0, height - 1), np.clip(shifted_u, 0, width - 1)
                ]
            if not valid.any():
                continue
            sv = shifted_v[valid]
            su = shifted_u[valid]
            if read_mask is None and float(sv.size) < min_support:
                continue
            on_edge = edge_mask[sv, su]
            gv = grad_v_img[sv, su]
            gu = grad_u_img[sv, su]
            grad_len = np.hypot(gv, gu)
            safe_grad = np.where(grad_len > 0.0, grad_len, 1.0)
            # Cosine of the angle between the (unit) model normal and the
            # (unit) image gradient; ``max(0, .)`` drops wrong-polarity edges.
            cos_theta = (unit_n_v[valid] * gv + unit_n_u[valid] * gu) / safe_grad
            weight = np.where(on_edge, np.maximum(cos_theta, 0.0), 0.0)
            score = float(weight.sum()) / float(sv.size)
            if read_mask is not None:
                shifts.append((int(sv.size), score, dv, du))
                continue
            key = (abs(dv) + abs(du), abs(dv), dv, du)
            if score > best_score or (score == best_score and key < best_key):
                best_score = score
                best_key = key
                best_dv = dv
                best_du = du
    read_share = max_read_share = 0.0
    if read_mask is not None:
        best_dv, best_du, best_score, read_share, max_read_share = _best_supported_shift(
            shifts, min_support_fraction, base_v.size, min_read_share=min_read_share
        )
    return CoarseSearchResult(
        offset_vu=(best_dv, best_du),
        score=max(best_score, 0.0),
        read_share=read_share,
        max_read_share=max_read_share,
    )


@dataclass(frozen=True)
class _EdgeStrengthTerms:
    """Validated, precomputed inputs shared by the edge-strength scorers.

    Parameters:
        base_v: ``(N,)`` rounded vertex rows.
        base_u: ``(N,)`` rounded vertex columns.
        unit_n_v: ``(N,)`` unit-normal row components (zero for a zero normal).
        unit_n_u: ``(N,)`` unit-normal column components.
        strength_v: ``(H, W)`` gradient row component at counted edge pixels, zero
            elsewhere.
        strength_u: ``(H, W)`` gradient column component at counted edge pixels,
            zero elsewhere.
    """

    base_v: np.ndarray
    base_u: np.ndarray
    unit_n_v: NDArrayFloatType
    unit_n_u: NDArrayFloatType
    strength_v: NDArrayFloatType
    strength_u: NDArrayFloatType


def _edge_strength_terms(
    edge_mask: NDArrayBoolType,
    image_gradient_vu: NDArrayFloatType,
    vertices_vu: NDArrayFloatType,
    normals_vu: NDArrayFloatType,
    *,
    valid_mask: NDArrayBoolType | None,
) -> _EdgeStrengthTerms:
    """Validate the edge-strength inputs and precompute what every shift reuses.

    Parameters:
        edge_mask: ``(H, W)`` boolean image edge map.
        image_gradient_vu: ``(H, W, 2)`` per-pixel gradient vector.
        vertices_vu: ``(N, 2)`` model vertex positions.
        normals_vu: ``(N, 2)`` model normals, either sign, any length.
        valid_mask: Optional ``(H, W)`` mask of pixels whose edges may count.

    Returns:
        The precomputed terms.

    Raises:
        ValueError: if any array has the wrong dimensions or disagrees with
            ``edge_mask``.
    """
    if edge_mask.ndim != 2:
        raise ValueError(f'edge_mask must be 2-D; got ndim={edge_mask.ndim}')
    if image_gradient_vu.ndim != 3 or image_gradient_vu.shape[2] != 2:
        raise ValueError(
            f'image_gradient_vu must have shape (H, W, 2); got {image_gradient_vu.shape}'
        )
    if image_gradient_vu.shape[:2] != edge_mask.shape:
        raise ValueError(
            f'shape mismatch: edge_mask {edge_mask.shape} vs '
            f'image_gradient_vu {image_gradient_vu.shape[:2]}'
        )
    if valid_mask is not None and valid_mask.shape != edge_mask.shape:
        raise ValueError(
            f'shape mismatch: edge_mask {edge_mask.shape} vs valid_mask {valid_mask.shape}'
        )
    verts = np.asarray(vertices_vu, np.float64)
    norms = np.asarray(normals_vu, np.float64)
    if verts.ndim != 2 or verts.shape[1] != 2:
        raise ValueError(f'vertices_vu must have shape (N, 2); got {verts.shape}')
    if norms.shape != verts.shape:
        raise ValueError(f'normals_vu must match vertices_vu shape; got {norms.shape}')
    norm_len = np.hypot(norms[:, 0], norms[:, 1])
    safe_len = np.where(norm_len > 0.0, norm_len, 1.0)
    # Fold the edge mask and the valid mask into the gradient once, so each
    # shift costs two gathers: a pixel that is not a counted edge carries a
    # zero gradient and contributes nothing.
    counted = edge_mask if valid_mask is None else edge_mask & valid_mask
    return _EdgeStrengthTerms(
        base_v=np.rint(verts[:, 0]).astype(np.int64),
        base_u=np.rint(verts[:, 1]).astype(np.int64),
        unit_n_v=norms[:, 0] / safe_len,
        unit_n_u=norms[:, 1] / safe_len,
        strength_v=np.where(counted, image_gradient_vu[:, :, 0], 0.0),
        strength_u=np.where(counted, image_gradient_vu[:, :, 1], 0.0),
    )


def edge_strength_score(
    edge_mask: NDArrayBoolType,
    image_gradient_vu: NDArrayFloatType,
    vertices_vu: NDArrayFloatType,
    normals_vu: NDArrayFloatType,
    offset_vu: tuple[int, int],
    *,
    valid_mask: NDArrayBoolType | None = None,
    read_mask: NDArrayBoolType | None = None,
) -> float:
    """Return the edge-strength score of one integer shift.

    The same quantity :func:`coarse_edge_strength_search_scored` maximizes: the
    sum over model vertices landing on a counted edge pixel of ``|g . n|``,
    divided by the number of vertices that count at the shift.  A caller uses it to ask
    how strong the edges under a seed chosen some other way are, against the strongest the
    search window offers.

    Parameters:
        edge_mask: ``(H, W)`` boolean image edge map.
        image_gradient_vu: ``(H, W, 2)`` per-pixel gradient vector.
        vertices_vu: ``(N, 2)`` model vertex positions.
        normals_vu: ``(N, 2)`` model normals, either sign, any length.
        offset_vu: ``(dv, du)`` integer shift to score.
        valid_mask: Optional ``(H, W)`` mask of pixels whose edges may count.
        read_mask: Optional ``(H, W)`` mask of valid pixels; the score is taken over the
            vertices that land on one at the shift.

    Returns:
        The score, ``0.0`` for an empty polyline.

    Raises:
        ValueError: under the same conditions as
            :func:`coarse_edge_strength_search_scored`.
    """
    terms = _edge_strength_terms(
        edge_mask, image_gradient_vu, vertices_vu, normals_vu, valid_mask=valid_mask
    )
    n_vertices = int(terms.base_v.size)
    if n_vertices == 0:
        return 0.0
    height, width = edge_mask.shape
    shifted_v = terms.base_v + int(offset_vu[0])
    shifted_u = terms.base_u + int(offset_vu[1])
    valid = (shifted_v >= 0) & (shifted_v < height) & (shifted_u >= 0) & (shifted_u < width)
    if read_mask is not None:
        valid &= read_mask[np.clip(shifted_v, 0, height - 1), np.clip(shifted_u, 0, width - 1)]
    if not valid.any():
        return 0.0
    sv = shifted_v[valid]
    su = shifted_u[valid]
    projected = (
        terms.unit_n_v[valid] * terms.strength_v[sv, su]
        + terms.unit_n_u[valid] * terms.strength_u[sv, su]
    )
    return float(np.abs(projected).sum()) / float(sv.size)


def coarse_edge_strength_search_scored(
    edge_mask: NDArrayBoolType,
    image_gradient_vu: NDArrayFloatType,
    vertices_vu: NDArrayFloatType,
    normals_vu: NDArrayFloatType,
    search_window_vu: tuple[int, int],
    *,
    valid_mask: NDArrayBoolType | None = None,
    read_mask: NDArrayBoolType | None = None,
    min_support_fraction: float = DEFAULT_COARSE_MIN_SUPPORT_FRACTION,
    min_read_share: float = 0.0,
) -> CoarseSearchResult:
    """Integer coarse search scored by the strength of the edges the model lands on.

    The binary overlap search (:func:`coarse_ncc_search_scored`) counts every
    detected edge pixel alike, so where the image holds many weak edges -- the
    density-wave and ringlet texture of a ring's interior, or the faint
    contours a thresholded smooth brightness gradient leaves behind -- a shift
    that lays the model across that population scores as well as, or better
    than, the shift that lays it on the one strong brightness step the catalog
    actually describes.  Orientation does not separate them: ring texture is
    concentric, so it runs parallel to the modeled edge everywhere.  What does
    separate them is how strong each step is.

    This search therefore weights each model vertex that lands on a detected
    edge pixel by ``|g . n|``, the image gradient sampled there projected onto
    the vertex's unit normal.  The absolute value keeps the search
    polarity-blind (a ring edge can be brighter on either side), the projection
    discounts an edge crossing the model at an angle, and the magnitude lets
    the cataloged step outweigh any number of faint texture edges.  The score
    of a shift is the sum of those weights divided by the number of vertices that count,
    so a shift that pushes model vertices off the image or off ``read_mask`` simply
    leaves them out of the count.

    ``valid_mask`` excludes pixels whose gradient is not a property of the
    scene: the boundary between the sensor and the zero-padded margin of the
    extended frame is the strongest step in most frames, and a model edge
    parallel to it would otherwise lock onto the frame border.

    Eligibility and tie-breaking follow :func:`coarse_ncc_search`: a shift that
    counts fewer than ``min_support_fraction`` of the vertices
    (of the most that count at any shift, with a read mask) is skipped, and ties go to
    the smaller ``(|dv| + |du|, |dv|, dv, du)``.
    The reported :attr:`CoarseSearchResult.score` is the winning shift's
    plain per-vertex match fraction (the fraction of its in-bounds vertices
    on a detected edge pixel that ``valid_mask`` admits; a vertex on an
    excluded pixel stays in the denominator but never counts as a match).  It
    is not strength-weighted, so it measures
    the same thing as :func:`coarse_ncc_search_scored`'s score, but over
    vertices rather than distinct rasterized pixels: the two differ where
    several vertices round to one pixel, so the shared coarse-peak gate reads
    a related quantity, not an identical one, depending on which search chose
    the shift.

    Parameters:
        edge_mask: ``(H, W)`` boolean image edge map.
        image_gradient_vu: ``(H, W, 2)`` per-pixel gradient vector aligned to
            ``edge_mask``.
        vertices_vu: ``(N, 2)`` model polyline vertex positions in ``(v, u)``.
        normals_vu: ``(N, 2)`` model normal at each vertex; either sign, need
            not be unit length.  A zero normal never contributes.
        search_window_vu: ``(margin_v, margin_u)`` non-negative integers
            bounding the search range in v and u.
        valid_mask: Optional ``(H, W)`` boolean mask of pixels whose edges may
            contribute; ``None`` admits every pixel.
        read_mask: Optional ``(H, W)`` mask of valid pixels (see
            :func:`read_gradient_mask`).  A vertex counts at a shift only if it lands on
            a valid pixel there; the score is taken over the counted vertices and the
            minimum support applies to their number.  ``None`` counts every vertex
            inside the array.
        min_support_fraction: Minimum fraction of the vertices that must count for a
            shift to be eligible, taken of the largest number that count at any shift of
            the window when ``read_mask`` is given.  See :func:`coarse_ncc_search`.
        min_read_share: With ``read_mask``, the smallest share of the vertices that must
            count at a shift for it to be eligible, on top of ``min_support_fraction``;
            :func:`coarse_search_over_rotation` passes the floor it holds every angle
            to.

    Returns:
        :class:`CoarseSearchResult` with the peak integer offset and its plain
        match fraction.

    Raises:
        TypeError: if either entry of ``search_window_vu`` is not an int.
        ValueError: if array shapes disagree, ``search_window_vu`` is not a
            length-2 sequence of non-negative ints, or ``min_support_fraction``
            is outside ``[0, 1]``.
    """
    terms = _edge_strength_terms(
        edge_mask, image_gradient_vu, vertices_vu, normals_vu, valid_mask=valid_mask
    )
    margin_v, margin_u = _validate_search_window(search_window_vu)
    if not 0.0 <= min_support_fraction <= 1.0:
        raise ValueError(f'min_support_fraction must be in [0, 1]; got {min_support_fraction!r}')
    height, width = edge_mask.shape
    n_vertices = int(terms.base_v.size)
    if n_vertices == 0:
        return CoarseSearchResult(offset_vu=(0, 0), score=0.0)
    base_v, base_u = terms.base_v, terms.base_u
    unit_n_v, unit_n_u = terms.unit_n_v, terms.unit_n_u
    strength_v, strength_u = terms.strength_v, terms.strength_u
    min_support = min_support_fraction * float(base_v.size)
    shifts: list[tuple[int, float, int, int]] = []
    best_dv = 0
    best_du = 0
    best_score = -1.0
    best_key = (math.inf, math.inf, math.inf, math.inf)
    for dv in range(-margin_v, margin_v + 1):
        shifted_v = base_v + dv
        valid_v = (shifted_v >= 0) & (shifted_v < height)
        if not valid_v.any():
            continue
        for du in range(-margin_u, margin_u + 1):
            shifted_u = base_u + du
            valid = valid_v & (shifted_u >= 0) & (shifted_u < width)
            if read_mask is not None:
                valid &= read_mask[
                    np.clip(shifted_v, 0, height - 1), np.clip(shifted_u, 0, width - 1)
                ]
            if not valid.any():
                continue
            sv = shifted_v[valid]
            su = shifted_u[valid]
            if read_mask is None and float(sv.size) < min_support:
                continue
            projected = unit_n_v[valid] * strength_v[sv, su] + unit_n_u[valid] * strength_u[sv, su]
            score = float(np.abs(projected).sum()) / float(sv.size)
            if read_mask is not None:
                shifts.append((int(sv.size), score, dv, du))
                continue
            key = (abs(dv) + abs(du), abs(dv), dv, du)
            if score > best_score or (score == best_score and key < best_key):
                best_score = score
                best_key = key
                best_dv = dv
                best_du = du
    read_share = max_read_share = 0.0
    if read_mask is not None:
        best_dv, best_du, best_score, read_share, max_read_share = _best_supported_shift(
            shifts, min_support_fraction, base_v.size, min_read_share=min_read_share
        )
    if best_score < 0.0:
        return CoarseSearchResult(offset_vu=(0, 0), score=0.0, max_read_share=max_read_share)
    win_v = base_v + best_dv
    win_u = base_u + best_du
    in_bounds = (win_v >= 0) & (win_v < height) & (win_u >= 0) & (win_u < width)
    if read_mask is not None:
        in_bounds &= read_mask[np.clip(win_v, 0, height - 1), np.clip(win_u, 0, width - 1)]
    counted = edge_mask if valid_mask is None else edge_mask & valid_mask
    match_fraction = float(counted[win_v[in_bounds], win_u[in_bounds]].mean())
    return CoarseSearchResult(
        offset_vu=(best_dv, best_du),
        score=match_fraction,
        read_share=read_share,
        max_read_share=max_read_share,
    )


def rotation_seed_angles_rad(
    vertices_vu: NDArrayFloatType,
    pivot_vu: tuple[float, float],
    max_rotation_rad: float,
) -> tuple[float, ...]:
    """Return the model rotations the rotation-aware coarse search tries.

    The integer search places the model on a grid of whole pixels, so its seed
    already carries up to half a pixel of rounding.  Turning the model by an angle
    ``a`` about the pivot moves a vertex at distance ``r`` from it by ``r * a``.
    The angle step is therefore one pixel of turn at the farthest vertex, ``1 /
    r_max`` radians: the grid angle nearest the true rotation is then within half
    a step of it, which moves the farthest vertex by at most half a pixel and
    every other vertex by less.  The angle grid's error is then no larger than the
    shift grid's.  A coarser step would let the angle grid, not the shift
    grid, set the seed's error; a finer one would cost more searches for a seed
    the shift grid still rounds to a pixel.

    The grid spans ``[-max_rotation_rad, +max_rotation_rad]`` in ``2 n + 1``
    equal steps, with ``n = ceil(max_rotation_rad * r_max / 1 px)``, so the step
    is at most one pixel of turn and both limits are tried.  The angles come back
    ordered by size, zero first and each negative angle before its positive
    twin, which is the order the search breaks ties in.

    Parameters:
        vertices_vu: ``(N, 2)`` model vertex positions.
        pivot_vu: ``(v, u)`` point the model turns about.
        max_rotation_rad: Largest rotation the fit may report, in radians.

    Returns:
        The angles in radians, starting with ``0.0``.  Only ``(0.0,)`` when the
        limit is zero or every vertex sits on the pivot.

    Raises:
        ValueError: if ``vertices_vu`` is not ``(N, 2)`` or ``max_rotation_rad``
            is negative or not finite.
    """
    verts = np.asarray(vertices_vu, np.float64)
    if verts.ndim != 2 or verts.shape[1] != 2:
        raise ValueError(f'vertices_vu must have shape (N, 2); got {verts.shape}')
    if not (math.isfinite(max_rotation_rad) and max_rotation_rad >= 0.0):
        raise ValueError(f'max_rotation_rad must be finite and >= 0; got {max_rotation_rad!r}')
    if verts.shape[0] == 0:
        return (0.0,)
    lever_arm_px = float(np.hypot(verts[:, 0] - pivot_vu[0], verts[:, 1] - pivot_vu[1]).max())
    n_steps = math.ceil(max_rotation_rad * lever_arm_px / _COARSE_SHIFT_SPACING_PX)
    angles = [0.0]
    for k in range(1, n_steps + 1):
        angle = max_rotation_rad * k / n_steps
        angles.extend((-angle, angle))
    return tuple(angles)


def coarse_search_over_rotation(
    vertices_vu: NDArrayFloatType,
    normals_vu: NDArrayFloatType,
    pivot_vu: tuple[float, float],
    *,
    max_rotation_rad: float,
    shape_vu: tuple[int, int],
    min_support_fraction: float = DEFAULT_COARSE_MIN_SUPPORT_FRACTION,
    search: Callable[[NDArrayFloatType, NDArrayFloatType, float], CoarseSearchResult],
) -> CoarseSearchResult:
    """Run a coarse search at each angle of the rotation grid and keep the best.

    With rotation fitting on, a twisted frame moves the angle-0 coarse peak away
    from the true shift, and the Levenberg-Marquardt trust region then holds the
    fit near that wrong seed.  This search turns the model (vertices about
    ``pivot_vu``, normals with them) to each angle of
    :func:`rotation_seed_angles_rad`, runs ``search`` on the turned model, and
    keeps the smallest angle whose score ties the best one.  The angle-0 search
    receives the arrays unchanged, so its result is exactly the plain search's.

    The scores are comparable across angles because each is a match fraction over
    the same model vertices.  A match fraction ``s`` counted over the ``n``
    distinct pixels the model covers (with a read mask, the winner's read share of
    them, since only the part read is counted) carries a binomial counting noise of
    ``sqrt(s (1 - s) / n)``: turning the model changes which pixels the rounding
    hits, and that alone moves the score by about this much.  A score within one
    such standard error of the best is therefore a tie.  The margin is never less
    than ``1 / n``, one pixel's worth of score, because the binomial term vanishes at
    a perfect score while one pixel can still flip.  On a model whose angle is
    unobservable, such as a circle about its center, every angle ties and the
    angle-0 seed is kept; on a frame with no rotation the angle-0 seed is kept
    unless another angle beats it by more than the noise.

    A turned model can lose vertices off the frame, and a search that counts only
    the survivors can score a small fragment of the model perfectly.  A turned angle
    is therefore a candidate only if at least ``min_support_fraction`` of the
    ORIGINAL model's vertices still round to a pixel inside ``shape_vu``; angle 0
    is always a candidate.  A search with a read mask reports the share of the model
    that counts at its answer, and a turn can move most of the model off the read
    pixels of a narrow window while the part still read matches perfectly.  Its
    support floor is therefore one for every angle: a result is kept only if its share
    is at least ``min_support_fraction`` of the largest share that counts at any shift
    of any angle.  Shares are compared, not counts, because a search over the
    rasterized model counts pixels where one over the vertices counts vertices.  Each
    search has already chosen its winner against its own angle's largest share, so an
    angle whose winner falls below the shared floor is searched again with it, and a
    shift of that angle that clears it can still win.

    Parameters:
        vertices_vu: ``(N, 2)`` model vertex positions.
        normals_vu: ``(N, 2)`` model normals.
        pivot_vu: ``(v, u)`` point the model turns about; the refinement must turn
            the model about the same point.
        max_rotation_rad: Largest rotation the fit may report, in radians.
        shape_vu: ``(H, W)`` of the image the search runs on.
        min_support_fraction: Smallest fraction of the original vertices a turned
            model must keep inside ``shape_vu`` to be a candidate, in ``[0, 1]``.
        search: The technique's own integer search, called with the turned
            vertices, the turned normals, and the smallest read share a shift needs
            (``0.0`` on the first search of each angle).

    Returns:
        The winning :class:`CoarseSearchResult`, with ``rotation_rad`` set to the
        angle it was found at.
    """
    angles = rotation_seed_angles_rad(vertices_vu, pivot_vu, max_rotation_rad)
    # The grid starts at angle 0, searched on the arrays as given.
    first = search(vertices_vu, normals_vu, 0.0)
    if len(angles) == 1:
        return first
    candidates = [(vertices_vu, normals_vu, 0.0, first)]
    n_vertices = float(len(vertices_vu))
    for angle in angles[1:]:
        turned = _rotate_vertices(vertices_vu, pivot_vu, angle)
        rows = np.rint(turned[:, 0])
        cols = np.rint(turned[:, 1])
        n_kept = np.count_nonzero(
            (rows >= 0) & (rows < shape_vu[0]) & (cols >= 0) & (cols < shape_vu[1])
        )
        if n_kept < min_support_fraction * n_vertices:
            continue
        turned_normals = _rotate_directions(normals_vu, angle)
        candidates.append((turned, turned_normals, angle, search(turned, turned_normals, 0.0)))
    floor = min_support_fraction * max(result.max_read_share for *_, result in candidates)
    floor_cut = floor - _READ_SHARE_ROUNDING
    results: list[CoarseSearchResult] = []
    for cand_vertices, cand_normals, angle, result in candidates:
        if result.read_share < floor_cut <= result.max_read_share:
            result = search(cand_vertices, cand_normals, floor_cut)
        if result.read_share >= floor_cut:
            results.append(replace(result, rotation_rad=angle))
    # The angle whose search saw the largest share has a shift at the floor, so one is
    # kept.
    best = max(results, key=lambda result: result.score)
    best_score = best.score
    n_pixels = len(np.unique(np.rint(np.asarray(vertices_vu, np.float64)), axis=0))
    # The score is a fraction of the part of the model that was read, so the counting
    # noise is that of the read part: the winner's read share of the model's pixels.
    n_counted = max(n_pixels * best.read_share, 1.0) if best.read_share > 0.0 else n_pixels
    # A mean of unit-bounded terms can round a hair above 1.0; the binomial needs [0, 1].
    margin_score = min(best_score, 1.0)
    tie_margin = max(math.sqrt(margin_score * (1.0 - margin_score) / n_counted), 1.0 / n_counted)
    # The grid is ordered by angle size, so the first tie is the smallest angle.
    return next(result for result in results if result.score >= best_score - tie_margin)


def build_polyline_mask(
    vertices_vu: NDArrayFloatType, shape_vu: tuple[int, int]
) -> NDArrayBoolType:
    """Render polyline vertices into a boolean image mask aligned to ``shape_vu``.

    Each vertex is rounded to the nearest integer pixel; vertices that fall
    outside ``shape_vu`` are silently dropped.  The integer rasterization is
    deliberate -- the mask feeds :func:`coarse_ncc_search`, which scores
    integer-pixel shifts of the binary mask against the edge DT.

    Shared by the limb / terminator / ring-edge techniques (previously a
    verbatim per-module copy).

    Parameters:
        vertices_vu: ``(N, 2)`` polyline vertex positions in ``(v, u)``.
        shape_vu: ``(H, W)`` target mask shape.

    Returns:
        ``(H, W)`` boolean mask, True at each in-bounds rounded vertex.
    """
    vs = np.rint(vertices_vu[:, 0]).astype(np.int64)
    us = np.rint(vertices_vu[:, 1]).astype(np.int64)
    valid = (vs >= 0) & (vs < shape_vu[0]) & (us >= 0) & (us < shape_vu[1])
    mask = np.zeros(shape_vu, dtype=bool)
    if valid.any():
        mask[vs[valid], us[valid]] = True
    return mask


def polarity_filter(
    vertices_vu: NDArrayFloatType,
    normals_vu: NDArrayFloatType,
    image_gradient_vu: NDArrayFloatType,
    *,
    offset_vu: tuple[float, float] = (0.0, 0.0),
) -> NDArrayBoolType:
    """Return per-vertex polarity acceptance against an image gradient.

    For each vertex the helper samples the image gradient vector at the
    vertex's current shifted position and compares the gradient to the
    model's outward normal.  The polarity test is *strictly* greater than
    zero: orthogonal hits (dot product exactly zero, vanishingly rare in
    floating-point arithmetic) are rejected, never silently kept.

    Out-of-bounds vertices are rejected explicitly: a vertex whose
    rounded shifted position falls outside the image is never accepted,
    regardless of the gradient at the clamped boundary pixel.  (Sampling
    the clamped pixel and "letting it reject on its own merits" is unsafe
    because a strong frame-edge gradient -- common after zero-padding into
    the extended FOV -- can align with an outward normal and spuriously
    accept an off-image vertex.)  The clamp below only keeps the gather
    indices valid; the gathered value is discarded for such vertices.

    Parameters:
        vertices_vu: ``(N, 2)`` model vertex positions.
        normals_vu: ``(N, 2)`` model outward normal at each vertex.
        image_gradient_vu: ``(H, W, 2)`` per-pixel gradient image as
            produced by
            :func:`spindoctor.nav_orchestrator.image_derivatives.compute_image_gradient_vu`.
        offset_vu: ``(dv, du)`` shift applied to each vertex before
            sampling.  Defaults to no shift.

    Returns:
        ``(N,)`` boolean mask True where the vertex's polarity agrees
        with the image's local edge direction.

    Raises:
        ValueError: if shape requirements are violated.
    """
    verts = np.asarray(vertices_vu, np.float64)
    norms = np.asarray(normals_vu, np.float64)
    if verts.ndim != 2 or verts.shape[1] != 2:
        raise ValueError(f'vertices_vu must have shape (N, 2); got {verts.shape}')
    if norms.shape != verts.shape:
        raise ValueError(f'normals_vu must match vertices_vu shape; got {norms.shape}')
    if image_gradient_vu.ndim != 3 or image_gradient_vu.shape[2] != 2:
        raise ValueError(
            f'image_gradient_vu must have shape (H, W, 2); got {image_gradient_vu.shape}'
        )
    height, width, _ = image_gradient_vu.shape
    dv, du = float(offset_vu[0]), float(offset_vu[1])
    rint_v = np.rint(verts[:, 0] + dv).astype(np.int64)
    rint_u = np.rint(verts[:, 1] + du).astype(np.int64)
    in_bounds = (rint_v >= 0) & (rint_v < height) & (rint_u >= 0) & (rint_u < width)
    sample_v = np.clip(rint_v, 0, height - 1)
    sample_u = np.clip(rint_u, 0, width - 1)
    gv = image_gradient_vu[sample_v, sample_u, 0]
    gu = image_gradient_vu[sample_v, sample_u, 1]
    dot = norms[:, 0] * gv + norms[:, 1] * gu
    return cast(NDArrayBoolType, in_bounds & (dot > 0.0))
