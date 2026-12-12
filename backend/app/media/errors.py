from collections.abc import Callable

# Returns True when the current work should stop.
CancelCheck = Callable[[], bool]


class MediaError(Exception):
    """This video cannot be processed. The message is shown to its owner."""


class Cancelled(Exception):
    """The worker is stopping, or it no longer owns the job."""
