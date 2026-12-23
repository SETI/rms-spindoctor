"""The error a sim scene that fails validation raises.

It has a module of its own so that code which only catches or raises it, the
renderer's compositing checks among them, loads neither the validation rules nor
the instrument catalog they read.  It carries the refusal as text and as structure: the
text is what every message and log shows, and each issue names the key at fault and the
keys that the refusal reads, which the scene editor uses to mark the rows that hold them.
"""

from __future__ import annotations

from collections.abc import Sequence

from spindoctor.schema.errors import Issue

__all__ = ['SimSceneValidationError', 'UnmeasuredDiscError']


class SimSceneValidationError(ValueError):
    """Raised when a sim scene YAML is missing or malformed.

    Parameters:
        message: The refusal as text, one line per problem.
        issues: The problems that the text describes, each with the dotted key path at
            fault and the dotted key paths that it reads; empty for a refusal that names
            no key.
    """

    def __init__(self, message: str, *, issues: Sequence[Issue] = ()) -> None:
        """Build the error from its text and the problems that the text describes.

        Parameters:
            message: The refusal as text, one line per problem.
            issues: The problems, stored as a tuple in :attr:`issues`.
        """
        self.issues: tuple[Issue, ...] = tuple(issues)
        super().__init__(message)

    @classmethod
    def for_key(
        cls, source: str, reason: str, *, at: str, reads: Sequence[str] = ()
    ) -> SimSceneValidationError:
        """A refusal by one rule of the scene, with the keys that it is about.

        Parameters:
            source: The label that begins the message, such as the path of the scene file.
            reason: What is wrong.
            at: The dotted key path of the key at fault, such as ``'detector.binning'``;
                a list entry is written ``'bodies[0].transits[1]'``.
            reads: The dotted key path of each key that the rule reads, including the
                one at fault when the operator can change it to clear the refusal.

        Returns:
            The error, whose message is ``source: reason``.
        """
        issue = Issue(source, at, reason, tuple(reads))
        return cls(f'{source}: {reason}', issues=(issue,))


class UnmeasuredDiscError(SimSceneValidationError):
    """The refusal of a disc that its row's measured curves do not cover, by filter or phase.

    Parameters:
        message: The refusal as text.
        body_name: The name of the body that is refused.
        issues: The problems that the text describes (see :class:`SimSceneValidationError`).
    """

    def __init__(
        self, message: str, *, body_name: str | None = None, issues: Sequence[Issue] = ()
    ) -> None:
        """Build the error from its text, the refused body's name, and its issues.

        The name and the issues are attributes, restored on unpickling after the message
        alone has rebuilt the error.
        """
        super().__init__(message, issues=issues)
        self.body_name = body_name
