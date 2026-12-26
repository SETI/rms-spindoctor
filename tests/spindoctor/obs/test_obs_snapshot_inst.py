"""Tests for choosing the file read by an instrument's host to load an image."""

from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest
from filecache import FCPath
from tests.shims import FakeObs, install_fake_catalogs

from spindoctor.config import DEFAULT_CONFIG
from spindoctor.obs.obs_snapshot_inst import ObsSnapshotInst


class _Camera(ObsSnapshotInst):
    """An instrument whose label may be beside the image, as ``.LBL`` or else ``.XML``."""

    model_source = 'spice'

    @classmethod
    def label_files(cls, image: FCPath) -> tuple[FCPath, ...]:
        """Return the two candidate labels, in the order to try them.

        Parameters:
            image: The image file.

        Returns:
            The file with the suffix ``.LBL``, then the file with the suffix ``.XML``.
        """
        return (image.with_suffix('.LBL'), image.with_suffix('.XML'))


class _CameraWithoutLabels(ObsSnapshotInst):
    """An instrument that does not say where its labels are."""

    model_source = 'spice'


class _Response:
    """The part of an HTTP response that a failed request carries: its status."""

    def __init__(self, status_code: int) -> None:
        self.status_code = status_code


class _RequestError(Exception):
    """A failed web request, carrying the server's response if there was one."""

    def __init__(self, response: _Response | None) -> None:
        super().__init__('request failed')
        self.response = response


class _S3ClientError(Exception):
    """An S3 client error, which carries its response as a mapping."""

    def __init__(self, status: int) -> None:
        super().__init__('An error occurred when calling the GetObject operation')
        self.response = {
            'Error': {'Code': str(status)},
            'ResponseMetadata': {'HTTPStatusCode': status},
        }


class _GSNotFoundError(Exception):
    """A Google Cloud Storage missing-object error, which carries its status as ``code``."""

    code = 404


def _retrieve_failing_inside(monkeypatch: pytest.MonkeyPatch, client_error: Exception) -> None:
    """Make every retrieval fail as filecache fails an S3 or Google Cloud Storage download.

    filecache raises FileNotFoundError inside the handler of the client's error, so the
    client's error is the context of the FileNotFoundError and not its cause.

    Parameters:
        monkeypatch: The test's monkeypatch fixture.
        client_error: The error raised by the storage client.
    """

    def retrieve(self: FCPath, *args: Any, **kwargs: Any) -> Path:
        try:
            raise client_error
        except Exception:
            # As filecache does, without "from", so the client's error is only the context
            raise FileNotFoundError(f'Failed to download file: {self}')  # noqa: B904

    monkeypatch.setattr(FCPath, 'retrieve', retrieve)


def _retrieve_failing_with(monkeypatch: pytest.MonkeyPatch, response: _Response | None) -> None:
    """Make every retrieval fail as filecache fails a web request.

    Parameters:
        monkeypatch: The test's monkeypatch fixture.
        response: The response the failed request carries, or None for an unanswered
            request.
    """

    def retrieve(self: FCPath, *args: Any, **kwargs: Any) -> Path:
        raise FileNotFoundError(f'Failed to download file: {self}') from _RequestError(response)

    monkeypatch.setattr(FCPath, 'retrieve', retrieve)


def test_an_image_with_a_label_beside_it_is_read_through_the_label(tmp_path: Path) -> None:
    """The first candidate label that exists is the file read by the host."""
    image = tmp_path / 'image.IMG'
    image.write_bytes(b'')
    (tmp_path / 'image.LBL').write_text('END\n')
    assert _Camera.host_file(str(image)) == FCPath(tmp_path / 'image.LBL')


def test_a_later_candidate_is_read_when_the_first_does_not_exist(tmp_path: Path) -> None:
    """With the first candidate absent, the next one that exists is read."""
    image = tmp_path / 'image.IMG'
    image.write_bytes(b'')
    (tmp_path / 'image.XML').write_text('<label/>\n')
    assert _Camera.host_file(FCPath(image)) == FCPath(tmp_path / 'image.XML')


def test_an_image_with_no_label_beside_it_is_read_alone(tmp_path: Path) -> None:
    """With no candidate label beside it, the host reads the image file itself."""
    image = tmp_path / 'image.IMG'
    image.write_bytes(b'')
    assert _Camera.host_file(image) == FCPath(image)


def test_a_given_label_is_read_without_looking_beside_the_image(tmp_path: Path) -> None:
    """A label given by the caller is read, whether or not one is beside the image."""
    image = tmp_path / 'image.IMG'
    given = tmp_path / 'elsewhere' / 'image.LBL'
    assert _Camera.host_file(image, label=given) == FCPath(given)


def test_an_instrument_must_say_where_its_labels_are(tmp_path: Path) -> None:
    """An instrument without its own label files cannot choose the file to read."""
    with pytest.raises(NotImplementedError, match='_CameraWithoutLabels does not say where'):
        _CameraWithoutLabels.host_file(tmp_path / 'image.IMG')


def test_a_label_the_server_reports_missing_leaves_the_image_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A label for which the web server answers 404 is absent; the image is read alone."""
    _retrieve_failing_with(monkeypatch, _Response(404))
    image = 'https://example.org/holdings/image.IMG'
    assert _Camera.host_file(image) == FCPath(image)


def test_a_label_the_server_cannot_serve_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """A server error leaves the label's existence unknown, so the load fails."""
    _retrieve_failing_with(monkeypatch, _Response(503))
    with pytest.raises(OSError, match=r'cannot tell whether .*image\.LBL exists'):
        _Camera.host_file('https://example.org/holdings/image.IMG')


def test_a_label_on_a_server_that_does_not_answer_is_an_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unanswered request, such as a timeout, is not the label's absence."""
    _retrieve_failing_with(monkeypatch, None)
    with pytest.raises(OSError, match=r'cannot tell whether .*image\.LBL exists'):
        _Camera.host_file('https://example.org/holdings/image.IMG')


def test_a_label_s3_denies_access_to_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """An S3 access denial is not the label's absence, so the load fails."""
    _retrieve_failing_inside(monkeypatch, _S3ClientError(403))
    with pytest.raises(OSError, match=r'cannot tell whether .*image\.LBL exists'):
        _Camera.host_file('s3://holdings/volume/image.IMG')


def test_a_label_s3_reports_missing_leaves_the_image_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A label for which S3 answers 404 does not exist, so the image is read alone."""
    _retrieve_failing_inside(monkeypatch, _S3ClientError(404))
    image = 's3://holdings/volume/image.IMG'
    assert _Camera.host_file(image) == FCPath(image)


def test_a_label_google_storage_reports_missing_leaves_the_image_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A label Google Cloud Storage reports missing does not exist; the image is read alone."""
    _retrieve_failing_inside(monkeypatch, _GSNotFoundError())
    image = 'gs://holdings/volume/image.IMG'
    assert _Camera.host_file(image) == FCPath(image)


def test_a_missing_label_inside_an_exception_handler_leaves_the_image_alone(
    tmp_path: Path,
) -> None:
    """An exception the caller is handling is not a cause of the label's absence."""
    image = tmp_path / 'image.IMG'
    image.write_bytes(b'')
    try:
        raise ValueError('handled by the caller')
    except ValueError:
        chosen = _Camera.host_file(image)
    assert chosen == FCPath(image)


class _ForbiddenError(Exception):
    """A storage client's own error, raised unchanged through the retrieval."""


def test_a_storage_clients_own_error_is_an_os_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """A storage client's own error leaves the label's existence unknown: an OSError."""

    def retrieve(self: FCPath, *args: Any, **kwargs: Any) -> Path:
        raise _ForbiddenError('403 GET: access denied')

    monkeypatch.setattr(FCPath, 'retrieve', retrieve)
    with pytest.raises(OSError, match=r'cannot tell whether .*image\.LBL exists: 403 GET'):
        _Camera.host_file('gs://holdings/volume/image.IMG')


def _real_frame() -> Any:
    """A stand-in for a real frame, which answers the star catalog seam as one does."""
    return FakeObs(data=np.zeros((4, 4)))


@pytest.mark.parametrize('name', ['ucac4', 'tycho2', 'ybsc'])
def test_a_real_frame_reads_each_catalog_from_the_shared_reader(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """A real frame's catalog is the one shared reader the catalog helpers hold."""
    readers = install_fake_catalogs(monkeypatch)
    catalog: object = ObsSnapshotInst.star_catalog(_real_frame(), cast(Any, name))
    assert catalog is readers[name]


def test_a_real_frame_has_no_catalog_of_a_simulated_scene() -> None:
    """The ``sim`` catalog belongs to a simulated frame, so a real frame refuses it."""
    with pytest.raises(ValueError, match="Invalid star catalog: 'sim'"):
        ObsSnapshotInst.star_catalog(_real_frame(), 'sim')


def test_a_real_frame_queries_the_configured_catalogs_in_order() -> None:
    """A real frame's catalogs are the configured list, unchanged."""
    names = ObsSnapshotInst.star_catalog_names(_real_frame(), DEFAULT_CONFIG)
    assert names == tuple(DEFAULT_CONFIG.sky.stars.catalogs)


def test_no_packaged_configuration_names_the_simulated_catalog() -> None:
    """The ``sim`` catalog is a simulated frame's own, so the packaged list leaves it out."""
    assert 'sim' not in DEFAULT_CONFIG.sky.stars.catalogs


def test_a_real_frame_names_a_body_surface_by_the_name_it_is_given() -> None:
    """A real frame's surface key is the body's own name, as the backplane takes it."""
    assert ObsSnapshotInst.oops_surface_key(_real_frame(), 'MIMAS') == 'MIMAS'


def test_a_real_frame_holds_every_body_in_oops() -> None:
    """A real frame's every body is in oops, so no candidate body is left out."""
    assert ObsSnapshotInst.is_in_oops(_real_frame(), 'MIMAS')


def test_a_real_frame_names_the_ring_plane_of_its_planet() -> None:
    """A real frame's ring plane is the planet's lower-case name and ``:ring``."""
    assert ObsSnapshotInst.oops_ring_key(_real_frame(), 'SATURN') == 'saturn:ring'


def test_a_real_frame_lights_its_ring_plane_with_the_sun() -> None:
    """A real frame's ring event is the ring plane's bare name, which oops lights with the Sun."""
    assert ObsSnapshotInst.oops_ring_event_key(_real_frame(), 'SATURN') == 'saturn:ring'


def test_a_real_frame_reads_its_ring_catalog_from_the_configuration() -> None:
    """A real frame's ring catalog is the configured one, the very object."""
    configured = DEFAULT_CONFIG.sky.rings.ring_features
    catalog = ObsSnapshotInst.ring_catalog(_real_frame(), 'SATURN', configured)
    assert catalog is configured['SATURN']


def test_a_real_frame_finds_the_ring_catalog_of_a_lower_case_planet() -> None:
    """The planet's name is read in any case, as the configuration keys it in upper case."""
    configured = DEFAULT_CONFIG.sky.rings.ring_features
    catalog = ObsSnapshotInst.ring_catalog(_real_frame(), 'saturn', configured)
    assert catalog is configured['SATURN']


def test_a_real_frame_has_no_ring_catalog_for_a_planet_the_configuration_lacks() -> None:
    """A planet that the configuration lacks a catalog for has none on a real frame either."""
    configured = DEFAULT_CONFIG.sky.rings.ring_features
    assert ObsSnapshotInst.ring_catalog(_real_frame(), 'MARS', configured) is None


def test_a_real_frame_is_navigated_by_the_production_ring_model() -> None:
    """A real frame holds its ring plane in oops. The production ring model applies."""
    assert ObsSnapshotInst.has_oops_rings.fget(_real_frame()) is True  # type: ignore[attr-defined]


def test_a_real_frame_reads_a_body_radius_from_the_oops_registry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A real frame's body radius is the radius oops registered under its SPICE name."""
    looked_up: list[str] = []

    class _Registered:
        radius = 2575.0

    def _lookup(name: str) -> _Registered:
        looked_up.append(name)
        return _Registered()

    monkeypatch.setattr('spindoctor.obs.obs_snapshot_inst.Body.lookup', _lookup)
    assert ObsSnapshotInst.oops_radius_km(_real_frame(), 'TITAN') == 2575.0
    assert looked_up == ['TITAN']
