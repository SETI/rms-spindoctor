import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from filecache import FCPath
from oops.body import Body
from oops.frame import Frame
from oops.observation import Snapshot
from oops.path import Path
from starcat import StarCatalog

from spindoctor.config import Config
from spindoctor.sim.instruments.sun_distance import KM_PER_AU
from spindoctor.sim.scene.idealized import IdealizedBody
from spindoctor.sim.shared.body_view import BodyView
from spindoctor.support import star_catalogs
from spindoctor.support.types import PathLike

from .obs_inst import ObsInst
from .obs_snapshot import ObsSnapshot

if TYPE_CHECKING:  # pragma: no cover - typing-only import
    from spindoctor.config.sections_rings import RingCatalog

OopsBodyKey = str | tuple[str, str]
"""How a backplane names a body: its SPICE name, or its light source and body together."""


StarCatalogName = Literal['ucac4', 'tycho2', 'ybsc', 'sim']
"""A star catalog a frame can name: the three real catalogs, and ``sim``, the catalog of a
simulated scene's stars, which only a simulated frame names and no configuration lists."""


# HTTP statuses that say a file does not exist, as opposed to a server that could not
# answer
_ABSENT_HTTP_STATUSES = frozenset({404, 410})


def _http_status(cause: BaseException) -> int | None:
    """Return the HTTP status a failed remote request carries, if it carries one.

    A web request's error carries a response with a ``status_code``.  An S3 client
    error carries its response as a mapping, with the status under
    ``ResponseMetadata``.  A Google Cloud Storage error carries the status as its
    ``code``.

    Parameters:
        cause: The exception behind a failed retrieval.

    Returns:
        The HTTP status, or None if the exception carries none.
    """
    response = getattr(cause, 'response', None)
    if isinstance(response, Mapping):
        metadata = response.get('ResponseMetadata')
        status = metadata.get('HTTPStatusCode') if isinstance(metadata, Mapping) else None
    else:
        status = getattr(response, 'status_code', None)
    if status is None:
        status = getattr(cause, 'code', None)
    return status if isinstance(status, int) else None


def _is_absence(exc: FileNotFoundError, *, handled: BaseException | None = None) -> bool:
    """Whether a failure to retrieve a file means that the file does not exist.

    filecache raises FileNotFoundError for a missing file, but for a web server it also
    raises it for any failed request, such as a timeout, a refused connection or a
    server error, with the request's exception as the cause.  For S3 it raises it for
    any client error, such as a denied access, and for Google Cloud Storage for a
    missing object, in both cases inside the handler of the client's exception, which
    is then the error's context rather than its cause.  A failure says the file is not
    there only if nothing caused it, or if the exception behind it carries an HTTP status
    of 404 or 410.  An exception the caller was already handling when the retrieval
    began becomes the context of every error raised inside it, so it is not a cause.

    Parameters:
        exc: The error raised by retrieving the file.
        handled: The exception the caller was handling when the retrieval began, if any.

    Returns:
        True if the file does not exist, False if its existence is unknown.
    """
    cause = exc.__cause__ if exc.__cause__ is not None else exc.__context__
    if cause is None or cause is handled:
        return True
    return _http_status(cause) in _ABSENT_HTTP_STATUSES


def _exists(path: FCPath) -> bool:
    """Whether a file exists, found by retrieving it.

    Parameters:
        path: The file, local or remote.

    Returns:
        True if the file was retrieved, False if the storage confirms it does not exist.

    Raises:
        OSError: If the retrieval fails with an error that leaves the file's absence
            unconfirmed, including an error that the storage client raises as its own
            type, such as a denied access to a Google Cloud Storage bucket, which is
            chained to the OSError.
    """
    handled = sys.exception()
    try:
        path.retrieve()
    except FileNotFoundError as exc:
        if not _is_absence(exc, handled=handled):
            raise OSError(f'cannot tell whether {path.as_posix()} exists: {exc}') from exc
        return False
    except OSError:
        raise
    except Exception as exc:
        # A storage client's own error, such as a denied access to a Google Cloud
        # Storage bucket, leaves the file's existence unknown like any failed retrieval
        raise OSError(f'cannot tell whether {path.as_posix()} exists: {exc}') from exc
    return True


@dataclass(frozen=True)
class TwinFrameSettings:
    """The settings of a real frame that its simulated twin states beside the camera.

    Parameters:
        filter_name: The frame's filter combination as the simulator's instrument entry
            spells it, or None when the camera has no filter or the observation does not
            report it.
        gain_state: The frame's gain state as the instrument entry numbers it, or None
            when the camera has none or the observation does not report it.
    """

    filter_name: str | None = None
    gain_state: int | None = None


class HostLabel:
    """Mix-in for an observation whose host keeps the image's metadata on the snapshot.

    The metadata is declared here rather than on the instrument's class, whose methods
    annotate their own results as ``dict`` and would otherwise name this attribute.
    """

    dict: dict[Any, Any]
    """The image's metadata, merged from every label read by the host, keyed by keyword.

    A value that no label gives has no key.
    """


class ObsSnapshotInst(ObsSnapshot, ObsInst):
    """Mix-in of ObsSnapshot and ObsInst."""

    _abstract = True

    # True on a real frame whose pixels a simulated twin has replaced.  The twin loader
    # sets it; a manual-navigation library entry is operator truth for the real pixels,
    # which a twin does not hold.
    is_sim_twin: bool = False

    def twin_frame_settings(self) -> TwinFrameSettings:
        """The filter and gain state that a simulated twin of this frame states.

        Returns:
            The settings.  This default leaves both unset.  An instrument whose
            simulated entry has a filter table or several gain states overrides it, as
            Cassini ISS, Galileo SSI, and Voyager ISS do.  New Horizons LORRI does not,
            because its simulated instrument has no filter table and one gain state.
        """
        return TwinFrameSettings()

    def sun_distance_au(self) -> float:
        """The spacecraft's distance from the Sun at the frame's midtime, in AU.

        The distance is the frame's own, whether or not a body is in view.  A simulated
        twin of a frame whose camera scales its DN with the Sun distance states it, and
        the realism matcher states it for the same cameras.

        Returns:
            The distance from the Sun to the spacecraft, in AU.
        """
        sun = Path.as_path('SUN').wrt(self.path, Frame.J2000).event_at_time(self.midtime)
        return float(sun.pos.norm().vals) / KM_PER_AU

    @classmethod
    def label_files(cls, image: FCPath) -> tuple[FCPath, ...]:
        """Return the files that may hold an image file's label, in the order to try them.

        Each instrument knows how the products of its archives are named, so each
        instrument whose host reads a label defines this.

        Parameters:
            image: The image file.

        Returns:
            The candidate label files.

        Raises:
            NotImplementedError: If the instrument does not define it.
        """
        raise NotImplementedError(f'{cls.__name__} does not say where its labels are')

    @classmethod
    def host_file(cls, image: PathLike, *, label: PathLike | None = None) -> FCPath:
        """Return the file to give the instrument's host to read an image.

        A host given an image file reads that file alone, so it lacks every value that
        only the label gives.  Given the label, the host reads the label and the image
        file together.  The data are the same either way.

        A label given by the caller, as a dataset gives one from an index, is the file
        read.  Otherwise the first of :meth:`label_files` that exists is read, and the
        image file alone only if none exists.  A label whose existence cannot be
        determined, such as one on a web server that does not answer, is an error: reading
        the image alone would publish less than the label gives, without any record of it.

        Parameters:
            image: The image file, local or remote.
            label: The image's label, if the caller knows it.

        Returns:
            The label if one is given or exists, otherwise the image file.

        Raises:
            OSError: If a candidate label fails with an error that leaves its absence
                unconfirmed, including an error that the storage client raises as its
                own type.
        """
        if label is not None:
            return FCPath(label)
        image_path = FCPath(image)
        for candidate in cls.label_files(image_path):
            if _exists(candidate):
                return candidate
        return image_path

    def __init__(self, snapshot: Snapshot, **kwargs: Any) -> None:
        """Initializes a new ObsSnapshotInst instance.

        Parameters:
            snapshot: The Snapshot object to wrap.
            **kwargs: Additional keyword arguments used by subclasses.
        """
        super().__init__(snapshot, **kwargs)

    @property
    def has_oops_bodies(self) -> bool:
        """True when oops holds the frame's bodies, as it does for a real frame."""
        return True

    def oops_key(self, body_name: str) -> OopsBodyKey:
        """The oops event key that names a body in this observation's backplanes.

        A real frame's bodies are registered under their SPICE names, so the name is the
        key.  An observation that builds its own oops bodies gives the key of its
        light source and the body's registered name.

        Parameters:
            body_name: The body's name as the navigation models know it.

        Returns:
            The key to hand to a ``Backplane`` method.
        """
        return body_name

    def oops_ring_key(self, planet: str) -> str | None:
        """The backplane name of a planet's ring plane.

        Parameters:
            planet: The planet's name.

        Returns:
            The ring plane's name in oops, or None when the frame holds no ring plane.
        """
        return f'{planet.lower()}:ring'

    @property
    def has_oops_rings(self) -> bool:
        """True when the production ring model navigates this frame, as it does a real one."""
        return True

    def ring_catalog(
        self, planet: str, configured: 'Mapping[str, RingCatalog]'
    ) -> 'RingCatalog | None':
        """The ring catalog that the ring model predicts a planet's rings from.

        A real frame's rings are the planet's real ones. The configured catalog is the
        catalog.

        Parameters:
            planet: The planet's name.
            configured: Each planet's configured ring catalog, keyed by upper-cased SPICE
                name.

        Returns:
            The configured catalog of the planet, or None when the configuration has none.
        """
        return configured.get(planet.upper())

    def ring_occlusion_annuli(
        self, planet: str, configured: Mapping[str, Sequence[tuple[float, float]]]
    ) -> Sequence[tuple[float, float]]:
        """The opaque ring annuli of a planet that can hide a star, in km.

        A real frame's rings are the planet's real ones, so the configured table applies.

        Parameters:
            planet: The planet's name.
            configured: Each planet's opaque annuli, keyed by upper-cased SPICE name.

        Returns:
            The planet's ``(inner, outer)`` radii in km, empty when it has none.
        """
        return configured.get(planet.upper(), ())

    def oops_ring_event_key(self, planet: str) -> OopsBodyKey:
        """The backplane event key of a planet's ring plane, with its light source.

        A real frame lights its ring plane with the Sun, which oops assumes for a bare
        name, so the key is the ring plane's name.

        Parameters:
            planet: The planet's name.

        Returns:
            The key to hand to a ``Backplane`` method as the ring plane's event.
        """
        return f'{planet.lower()}:ring'

    def is_in_oops(self, body_name: str) -> bool:
        """True when oops holds this body, so the production body model draws it.

        Parameters:
            body_name: The body's name as the navigation models know it.

        Returns:
            True for every body of a real frame.
        """
        return True

    def body_range_km(self, body_name: str, oops_range_km: float) -> float:
        """The range of a body in the unit the models compare ranges in.

        Parameters:
            body_name: The body's name as the navigation models know it.
            oops_range_km: The range of the body in the oops inventory.

        Returns:
            The oops range, for a real frame.
        """
        return oops_range_km

    def unregistered_bodies(self) -> list[IdealizedBody]:
        """Every body that oops does not hold, whatever its range.

        Returns:
            An empty list, for a real frame, whose bodies are all in oops.
        """
        return []

    def nearer_unregistered_bodies(self, subject_range_km: float) -> list[IdealizedBody]:
        """The bodies that oops does not hold and that sit in front of a body.

        Parameters:
            subject_range_km: The range of the body they hide, in the unit of
                :meth:`body_range_km`.

        Returns:
            An empty list, for a real frame, whose bodies are all in oops.
        """
        return []

    def body_view(self, body: IdealizedBody) -> BodyView | None:
        """The pinhole camera that sees a body that oops does not hold.

        Parameters:
            body: One of the bodies that :meth:`nearer_unregistered_bodies` returns.

        Returns:
            None.  A real frame holds every body in oops.
        """
        return None

    def body_km_per_pixel(self, body: IdealizedBody) -> float:
        """The km spanned by one pixel at a body not held by oops.

        Parameters:
            body: One of the bodies that :meth:`nearer_unregistered_bodies` returns.

        Returns:
            0, a value never read for a real frame, whose oops holds every body.
        """
        return 0.0

    def oops_surface_key(self, body_name: str) -> str:
        """The key of a body's surface alone, without its light source.

        Parameters:
            body_name: The body's name as the navigation models know it.

        Returns:
            The key that names the body as the thing a ray hits.
        """
        return body_name

    def oops_radius_km(self, body_name: str) -> float:
        """The radius of a body that the navigation models treat as a sphere, in km.

        A real frame's body is registered in oops under its SPICE name, with its
        equatorial radius.

        Parameters:
            body_name: The body's name as the navigation models know it.

        Returns:
            The radius, in km.
        """
        return float(Body.lookup(body_name).radius)  # type: ignore[no-untyped-call]

    def star_catalog_names(self, config: Config) -> tuple[StarCatalogName, ...]:
        """The catalogs the star model queries for this frame, most precise first.

        Parameters:
            config: Configuration whose ``sky.stars.catalogs`` lists the catalogs of a
                real frame.

        Returns:
            The configured catalog names.
        """
        return tuple(config.sky.stars.catalogs)

    def star_catalog(self, name: StarCatalogName) -> StarCatalog:
        """The reader of one star catalog, by the name the configuration gives it.

        A real frame reads the catalogs' own files, one shared reader for each.  A
        simulated frame reads the catalog of its scene's stars instead.

        Parameters:
            name: One of ``'ucac4'``, ``'tycho2'``, ``'ybsc'``.

        Returns:
            The catalog's reader.

        Raises:
            ValueError: If ``name`` is not a catalog of a real frame.
        """
        if name == 'ucac4':
            return star_catalogs.get_ucac4_catalog()
        if name == 'tycho2':
            return star_catalogs.get_tycho2_catalog()
        if name == 'ybsc':
            return star_catalogs.get_ybsc_catalog()
        raise ValueError(f'Invalid star catalog: {name!r}')

    def candidate_bodies(self, config: Config) -> list[str]:
        """The names of the bodies a frame may contain, nearest planet first.

        Parameters:
            config: Configuration whose satellite catalog lists a planet's moons.

        Returns:
            The closest planet, in the upper case the configuration and oops use, and its
            configured satellites, or an empty list when the frame has no closest planet.
        """
        planet = self.closest_planet
        if planet is None:
            return []
        planet = planet.upper()
        return [planet, *config.satellites(planet)]
