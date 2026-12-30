"""End-to-end per-image regression test against the operator-curated library.

For each sidecar discovered under ``tests/integration/image_library/images/``
this test runs ``navigate_image_files`` against the real PDS3 holdings
(via ``PDS3_HOLDINGS_DIR``) and asserts:

(a) ``NavResult.status`` exact-match against ``expected.status``.
(b) For ``ok`` results, ``offset_px`` is within
    ``offset_uncertainty_px + 0.5 px`` slack of the operator-supplied
    ground-truth on each axis.  Checked before the tier, so a frame whose
    offset is wrong is reported as wrong rather than as a tier change.
(c) ``NavResult.confidence_rank`` exact-match against ``expected.confidence_tier``.
(d) ``expected.primary_technique`` is the highest-confidence per-technique
    result with ties broken by ``(-confidence, technique_name)`` ascending
    (Part 0 §14; deterministic, registration-order-independent).
(e) Every name in ``techniques_must_run`` appears in ``per_technique``;
    no name in ``techniques_must_skip`` does.

The whole module is gated by ``pytestmark = pytest.mark.integration`` and
skipped automatically when ``PDS3_HOLDINGS_DIR`` is not set.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import pytest
from filecache import FCPath

pytestmark = pytest.mark.integration

if 'PDS3_HOLDINGS_DIR' not in os.environ:
    pytest.skip(
        'PDS3_HOLDINGS_DIR is not set; skipping autonomous-nav integration tests',
        allow_module_level=True,
    )

from spindoctor.dataset.dataset import ImageFile, ImageFiles  # noqa: E402  (guarded import)
from spindoctor.navigate_image_files import navigate_image_files  # noqa: E402
from spindoctor.obs import (  # noqa: E402
    ObsCassiniISS,
    ObsGalileoSSI,
    ObsNewHorizonsLORRI,
    ObsSnapshotInst,
    ObsVoyagerISS,
)
from tests.integration.sidecar import (  # noqa: E402
    LibraryRoot,
    Sidecar,
    load_sidecar,
)

# Mission-string -> Obs class.  Keys match the sidecar schema's ``mission`` enum
# (upper-cased dataset names from :mod:`spindoctor.dataset`).
_MISSION_TO_OBS_CLASS: dict[str, type[ObsSnapshotInst]] = {
    'COISS': ObsCassiniISS,
    'VGISS': ObsVoyagerISS,
    'GOSSI': ObsGalileoSSI,
    'NHLORRI': ObsNewHorizonsLORRI,
}


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------


def pytest_generate_tests(metafunc: Any) -> None:
    """Parametrize ``test_one_library_image`` — one case per discovered sidecar."""
    if 'sidecar' not in metafunc.fixturenames:
        return
    paths = LibraryRoot().discover_sidecar_paths()
    sidecars = [load_sidecar(p) for p in paths]
    params = [pytest.param(sidecar, id=sidecar.image_id) for sidecar in sidecars]
    metafunc.parametrize('sidecar', params)


# ---------------------------------------------------------------------------
# Per-image regression
# ---------------------------------------------------------------------------


def test_one_library_image(sidecar: Sidecar, tmp_path: Path) -> None:
    """Run the orchestrator end-to-end and check the four assertion blocks.

    Every check is evaluated and its failure collected.  A frame without a
    ``known_failure`` block fails when any check fails.  A frame with one is reported as
    xfailed only when exactly the declared checks fail; it fails when it passes (the block
    is stale), when any other set of checks fails, or when navigation raised or broke a
    contract.
    """
    obs_class = _MISSION_TO_OBS_CLASS[sidecar.mission]
    image_url = _resolve_pds3_url(sidecar.image_url)
    image_files = ImageFiles(
        image_files=[
            ImageFile(
                image_file_url=image_url,
                label_file_url=image_url,
                results_path_stub=sidecar.image_id,
            )
        ]
    )
    success, metadata = navigate_image_files(
        obs_class,
        image_files,
        FCPath(str(tmp_path)),
        write_output_files=False,
    )
    nav_meta = metadata.get('navigation_result') or {}
    failures = _collect_failures(sidecar, success, metadata, nav_meta)

    known = sidecar.known_failure
    if known is None:
        if failures:
            pytest.fail('\n'.join(message for _name, message in failures))
        return
    error = _navigation_error(metadata, nav_meta)
    if error is not None:
        pytest.fail(f'{sidecar.image_id}: {error}; a known_failure block does not cover this')
    failed_checks = {name for name, _message in failures}
    if failed_checks == set(known.checks):
        pytest.xfail(f'#{known.issue}: {known.reason}')
    if not failures:
        pytest.fail(
            f'{sidecar.image_id}: the frame passes every check, so remove its known_failure '
            f'block and update #{known.issue}'
        )
    messages = '\n'.join(message for _name, message in failures)
    pytest.fail(
        f'{sidecar.image_id}: failed checks {sorted(failed_checks)} differ from the '
        f'declared known_failure.checks {sorted(known.checks)} (#{known.issue}):\n{messages}'
    )


def _navigation_error(metadata: dict[str, Any], nav_meta: dict[str, Any]) -> str | None:
    """Describe a navigation that raised or broke a contract, or return None.

    A navigation that raised has status ``error``, recorded by the navigation driver. A
    component failure has status_reason ``internal_error`` or ``contract_violation``, recorded
    by the orchestrator.
    """
    if metadata.get('status') == 'error':
        return (
            f'navigation raised ({metadata.get("status_error")}: '
            f'{metadata.get("status_exception")})'
        )
    reason = nav_meta.get('status_reason')
    if reason in ('internal_error', 'contract_violation'):
        return f'navigation failed with status_reason={reason} ({nav_meta.get("internal_error")})'
    return None


def _collect_failures(
    sidecar: Sidecar, success: bool, metadata: dict[str, Any], nav_meta: dict[str, Any]
) -> list[tuple[str, str]]:
    """Evaluate every expected-outcome check and return the failures as (name, message).

    A failed status check is returned alone: the other checks assume the expected status.
    """
    failures: list[tuple[str, str]] = []

    # (a) status
    actual_status = nav_meta.get('status') or metadata.get('status')
    expected_success = sidecar.expected.status == 'success'
    if actual_status != sidecar.expected.status:
        failures.append(
            (
                'status',
                f'{sidecar.image_id}: expected status={sidecar.expected.status}, '
                f'got {actual_status}',
            )
        )
    elif success != expected_success:
        failures.append(
            (
                'status',
                f'{sidecar.image_id}: success={success!r} disagrees with '
                f'status={actual_status!r} (expected success={expected_success!r} for '
                f'expected.status={sidecar.expected.status!r})',
            )
        )
    if failures:
        return failures

    # (b) offset within slack (only for ``ok`` outcomes), before the tier so a
    # wrong offset is not reported as a tier change.  A rank-1
    # constrained ground truth compares only the component along the
    # constraint normal -- the along-edge component is physically
    # unobservable, so per-axis comparison would score noise.
    if sidecar.expected.status == 'success':
        offset = metadata.get('offset')
        if offset is None:
            failures.append(('dv', f'{sidecar.image_id}: status=ok but metadata carries no offset'))
        else:
            failures.extend(_offset_failures(sidecar, offset))

    # (c) confidence_rank (no slack, exact match), plus the optional
    # status_reason pin (e.g. ``rank_1_only`` for a flat-ring frame).
    actual_rank = nav_meta.get('confidence_rank')
    if actual_rank != sidecar.expected.confidence_tier:
        failures.append(
            (
                'confidence_tier',
                f'{sidecar.image_id}: expected confidence_tier='
                f'{sidecar.expected.confidence_tier}, got {actual_rank}',
            )
        )
    if sidecar.expected.status_reason is not None:
        actual_reason = nav_meta.get('status_reason')
        if actual_reason != sidecar.expected.status_reason:
            failures.append(
                (
                    'status_reason',
                    f'{sidecar.image_id}: expected status_reason='
                    f'{sidecar.expected.status_reason}, got {actual_reason}',
                )
            )

    per_technique = nav_meta.get('per_technique', [])
    technique_names = [entry.get('technique_name') for entry in per_technique]

    # (d) primary technique = highest confidence, tie-break by name ascending.
    if sidecar.expected.status == 'success' and per_technique:
        primary = _primary_technique(per_technique)
        if primary != sidecar.expected.primary_technique:
            failures.append(
                (
                    'primary_technique',
                    f'{sidecar.image_id}: expected primary_technique='
                    f'{sidecar.expected.primary_technique}, got {primary} '
                    f'(per_technique={technique_names})',
                )
            )

    # (e) must-run / must-skip set membership
    for name in sidecar.expected.techniques_must_run:
        if name not in technique_names:
            failures.append(
                (
                    'techniques_must_run',
                    f'{sidecar.image_id}: technique {name!r} did not produce a '
                    f'result (per_technique={technique_names})',
                )
            )
    for name in sidecar.expected.techniques_must_skip:
        if name in technique_names:
            failures.append(
                (
                    'techniques_must_skip',
                    f'{sidecar.image_id}: technique {name!r} unexpectedly produced '
                    f'a result (per_technique={technique_names})',
                )
            )
    return failures


def _offset_failures(sidecar: Sidecar, offset: Any) -> list[tuple[str, str]]:
    """Return the offset-check failures (``edge_normal``, or ``dv`` and ``du``)."""
    failures: list[tuple[str, str]] = []
    constraint = sidecar.ground_truth.constraint
    if constraint is not None:
        angle = math.radians(constraint.normal_angle_deg)
        actual_along_normal = float(offset[0]) * math.cos(angle) + float(offset[1]) * math.sin(
            angle
        )
        slack = constraint.uncertainty_px + 0.5
        normal_err = abs(actual_along_normal - constraint.offset_along_normal_px)
        if normal_err > slack:
            failures.append(
                (
                    'edge_normal',
                    f'{sidecar.image_id}: edge-normal offset error {normal_err:.3f} px '
                    f'exceeds tolerance {slack:.3f} px (constraint normal at '
                    f'{constraint.normal_angle_deg:.2f} deg)',
                )
            )
        return failures
    slack = sidecar.ground_truth.offset_uncertainty_px + 0.5
    dv_err = abs(float(offset[0]) - sidecar.ground_truth.offset_dv_px)
    du_err = abs(float(offset[1]) - sidecar.ground_truth.offset_du_px)
    if dv_err > slack:
        failures.append(
            (
                'dv',
                f'{sidecar.image_id}: dv error {dv_err:.3f} px exceeds tolerance {slack:.3f} px',
            )
        )
    if du_err > slack:
        failures.append(
            (
                'du',
                f'{sidecar.image_id}: du error {du_err:.3f} px exceeds tolerance {slack:.3f} px',
            )
        )
    return failures


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _resolve_pds3_url(url: str) -> FCPath:
    """Resolve a sidecar's ``pds3://...`` opaque URL through ``PDS3_HOLDINGS_DIR``.

    The ``pds3://`` scheme is implicit relative to the holdings root; any
    other scheme is passed through to ``FCPath`` so direct ``https://`` or
    ``gs://`` URLs work too (useful for one-off debugging).
    """
    if url.startswith('pds3://'):
        rel = url[len('pds3://') :]
        holdings_root = os.environ['PDS3_HOLDINGS_DIR'].rstrip('/')
        return FCPath(f'{holdings_root}/{rel}')
    return FCPath(url)


def _primary_technique(per_technique: list[dict[str, Any]]) -> str:
    """Pick the highest-confidence technique with a deterministic tie-break.

    Tie-break is ``(-confidence, technique_name)`` ascending so the result
    is independent of registration order (Part 0 §14).
    """
    ordered = sorted(
        per_technique,
        key=lambda entry: (-float(entry.get('confidence', 0.0)), str(entry.get('technique_name'))),
    )
    return str(ordered[0].get('technique_name'))


# ---------------------------------------------------------------------------
# Windowed frames
# ---------------------------------------------------------------------------


def _navigate_holdings_frame(
    obs_class: type[ObsSnapshotInst], relative_path: str, tmp_path: Path
) -> dict[str, Any]:
    """Navigate one frame of the holdings and return its navigation result."""
    root = os.environ['PDS3_HOLDINGS_DIR'].rstrip('/')
    url = FCPath(f'{root}/volumes/{relative_path}')
    image_files = ImageFiles(
        image_files=[
            ImageFile(image_file_url=url, label_file_url=url, results_path_stub='windowed')
        ]
    )
    _success, metadata = navigate_image_files(
        obs_class, image_files, FCPath(str(tmp_path)), write_output_files=False
    )
    nav_meta: dict[str, Any] = metadata.get('navigation_result') or {}
    return nav_meta


_LORRI_WINDOWED = 'NHxxLO_xxxx/NHPELO_2001/data/20150510_029354/lor_0293546183_0x630_sci.fit'
"""A Pluto frame whose science window is columns 386 to 630 of every row; 76% of its array
is the marker."""


@pytest.fixture(scope='module')
def lorri_windowed_nav_meta(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """The navigation result of the windowed LORRI frame, navigated once for the module."""
    return _navigate_holdings_frame(
        ObsNewHorizonsLORRI, _LORRI_WINDOWED, tmp_path_factory.mktemp('lorri_windowed')
    )


def test_a_windowed_lorri_frame_is_not_declined_for_its_unsent_border(
    lorri_windowed_nav_meta: dict[str, Any],
) -> None:
    """The unsent area outside the commanded window does not decline the frame."""
    assert lorri_windowed_nav_meta['status_reason'] != 'missing_data_dominant'


def test_a_windowed_lorri_frame_counts_no_missing_data_inside_its_window(
    lorri_windowed_nav_meta: dict[str, Any],
) -> None:
    """The window of the frame has no marker pixel, so its missing share is 0."""
    assert lorri_windowed_nav_meta['image_classifier']['missing_frac'] == 0.0


def test_a_windowed_lorri_frame_runs_its_techniques(
    lorri_windowed_nav_meta: dict[str, Any],
) -> None:
    """Techniques run on the windowed frame, which the decline had prevented."""
    assert lorri_windowed_nav_meta['per_technique']
