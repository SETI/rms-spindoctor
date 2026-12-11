"""Tests for choosing the file read by an instrument's host to load an image."""

from pathlib import Path
from typing import Any

import pytest
from filecache import FCPath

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
