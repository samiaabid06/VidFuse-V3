"""Filesystem steps that Windows can refuse for a moment, done so that they hold.

Results are built in a hidden staging folder and only renamed into place once they are
complete, so a half-written run can never be mistaken for a finished one. Renaming a folder
is the only operation that keeps that guarantee: copying it would make a partial folder
appear under the final name while the copy is still running.

The same backoff serves the other two places where a finished file has to be moved or taken
away before the work around it can continue: an upload being renamed out of its partial name,
and a temporary file being removed from a folder that is about to be renamed.
"""

import logging
import os
import shutil
import time
import uuid
from contextlib import suppress
from pathlib import Path

logger = logging.getLogger("vidfuse.media")

# Windows refuses to rename a directory (WinError 5, "Access is denied") while any handle
# inside its tree is still open. Everything that writes these artifacts has already finished
# and closed its files by the time we get here, but the kernel can hold the tree a little
# longer than that: a child process that has just exited still owns its working directory
# until its last handle is reaped, a folder that was just deleted keeps its name until then,
# and a scanner or indexer may be reading a freshly written frame. Those waits are measured
# in milliseconds, so a short bounded backoff clears them. Anything that outlives the backoff
# is a real permission problem and is raised unchanged.
RETRY_DELAYS: tuple[float, ...] = (0.02, 0.05, 0.1, 0.2, 0.4, 0.8, 1.0, 1.0)


def replace_path(source: Path, target: Path) -> None:
    """Rename `source` to `target`, waiting out a transient lock on either.

    Raises the original PermissionError if the lock outlives the backoff."""
    for attempt, delay in enumerate((*RETRY_DELAYS, None)):
        try:
            os.replace(source, target)
            if attempt:
                logger.info(
                    "Renamed %s into place after %d retries (%.2fs waiting)",
                    target.name, attempt, sum(RETRY_DELAYS[:attempt]),
                )
            return
        except PermissionError as error:
            if delay is None:
                # Not swallowed: the caller reports the failure and the job is retried.
                logger.error(
                    "%s is still locked after %d attempts over %.2fs: %s",
                    source.name, attempt + 1, sum(RETRY_DELAYS), error.strerror or error,
                )
                raise
            logger.warning(
                "Renaming %s was blocked (%s); waiting %.2fs (attempt %d of %d)",
                source.name, error.strerror or error, delay, attempt + 1, len(RETRY_DELAYS) + 1,
            )
            time.sleep(delay)


def promote_directory(staging: Path, final: Path) -> None:
    """Make the finished folder `staging` the folder `final`.

    Any folder already at `final` is moved aside first and deleted only once the new one is in
    place, so `final` is never half-written and never briefly missing. Raises the original
    OSError if the move cannot be made, leaving the previous folder where it was.
    """
    previous = None
    if final.exists():
        previous = final.with_name(f"{final.name}.old-{uuid.uuid4().hex[:12]}")
        replace_path(final, previous)
    try:
        replace_path(staging, final)
    except OSError:
        if previous is not None:
            with suppress(OSError):
                replace_path(previous, final)  # put the previous results back
        raise
    if previous is not None:
        shutil.rmtree(previous, ignore_errors=True)


def remove_file(path: Path) -> bool:
    """Delete one file, waiting out a transient lock. True when the file is gone.

    False means it is still held after the whole backoff, which the caller is expected to
    treat as "try again later" rather than as a failure of the work it belongs to.
    """
    for attempt, delay in enumerate((*RETRY_DELAYS, None)):
        try:
            path.unlink(missing_ok=True)
            if attempt:
                logger.info("Deleted %s after %d retries", path.name, attempt)
            return True
        except PermissionError as error:
            if delay is None:
                logger.warning(
                    "%s is still in use after %d attempts over %.2fs: %s",
                    path.name, attempt + 1, sum(RETRY_DELAYS), error.strerror or error,
                )
                return False
            time.sleep(delay)
    return False
