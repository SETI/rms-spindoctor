from abc import ABC
from typing import Any, ClassVar

from spindoctor.config import Config
from spindoctor.support.nav_base import NavBase


class Obs(ABC, NavBase):
    """Represents an observation in the navigation system.

    This abstract base class provides common functionality for all observation types,
    including configuration and logging capabilities.
    """

    log_key: ClassVar[str | None] = 'obs'
    """Every observation's own log sections use the key its load section already uses."""

    def __init__(self, *, config: Config | None = None, **kwargs: Any) -> None:
        """Initializes a new observation instance.

        Parameters:
            config: Configuration object to use. If None, uses DEFAULT_CONFIG.
            **kwargs: Additional keyword arguments used by subclasses.
        """
        super().__init__(config=config, **kwargs)
