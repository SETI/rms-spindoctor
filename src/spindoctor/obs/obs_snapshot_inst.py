from typing import Any

from oops.observation import Snapshot

from spindoctor.config import Config

from .obs_inst import ObsInst
from .obs_snapshot import ObsSnapshot

OopsBodyKey = str | tuple[str, str]
"""How a backplane names a body: its SPICE name, or its light source and body together."""


class HostLabel:
    """Mix-in for an observation whose host keeps the image's label on the snapshot.

    The label is declared here rather than on the instrument's class, whose methods
    annotate their own results as ``dict`` and would otherwise name this attribute.
    """

    dict: dict[Any, Any]
    """The image's label items, keyed by keyword, as the host read them."""


class ObsSnapshotInst(ObsSnapshot, ObsInst):
    """Mix-in of ObsSnapshot and ObsInst."""

    _abstract = True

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

    def is_in_oops(self, body_name: str) -> bool:
        """True when oops holds this body, so the production body model draws it.

        Parameters:
            body_name: The body's name as the navigation models know it.

        Returns:
            True for every body of a real frame.
        """
        del body_name
        return True

    def body_range_km(self, body_name: str, oops_range_km: float) -> float:
        """The range of a body in the unit the models compare ranges in.

        Parameters:
            body_name: The body's name as the navigation models know it.
            oops_range_km: The range of the body in the oops inventory.

        Returns:
            The oops range, for a real frame.
        """
        del body_name
        return oops_range_km

    def oops_surface_key(self, body_name: str) -> str:
        """The key of a body's surface alone, without its light source.

        Parameters:
            body_name: The body's name as the navigation models know it.

        Returns:
            The key that names the body as the thing a ray hits.
        """
        return body_name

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
