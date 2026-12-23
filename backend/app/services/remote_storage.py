"""Optional mirror of DATA_DIR files in a Hugging Face dataset repository.

For hosts whose disk is wiped on restart (for example a free Hugging Face Space). When
REMOTE_STORAGE_REPO is set, the worker copies each upload and each finished result folder
to that (private) dataset repository, and any file the server needs but no longer has on
disk is downloaded from it again on first use. Deleting a video deletes its copies too.

Off by default: with REMOTE_STORAGE_REPO unset every function here does nothing. The
access token comes from the HF_TOKEN environment variable (read by huggingface_hub).
Failures are logged, never raised: the local files stay the working copy.
"""

import logging
from pathlib import Path

from app.core.config import Settings

logger = logging.getLogger("vidfuse.storage")

# Written inside a folder once all of its files are known to be on this disk.
COMPLETE_MARKER = ".complete"
_NEVER_UPLOAD = [COMPLETE_MARKER, ".tmp-*", ".analysis-tmp-*", "analysis.old-*", "**/.cache/**"]


def enabled(settings: Settings) -> bool:
    return bool(settings.remote_storage_repo)


def _api():
    from huggingface_hub import HfApi

    return HfApi()


def mark_complete(folder: Path) -> None:
    """Record that `folder` was produced here, so it is never downloaded over."""
    try:
        (folder / COMPLETE_MARKER).touch()
    except OSError:
        pass


def ensure_local(settings: Settings, key: str, is_dir: bool = False) -> None:
    """Make DATA_DIR/key present on this disk, downloading it from the mirror if needed."""
    if not enabled(settings):
        return
    path = settings.data_path / key
    if (path / COMPLETE_MARKER).is_file() if is_dir else path.is_file():
        return
    try:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=settings.remote_storage_repo, repo_type="dataset",
            allow_patterns=[f"{key}/**"] if is_dir else [key],
            local_dir=settings.data_path,
        )
        if is_dir and path.is_dir():
            mark_complete(path)
    except Exception:
        logger.exception("Could not restore %s from remote storage", key)


def push(settings: Settings, key: str) -> None:
    """Copy DATA_DIR/key (a file or a folder) to the mirror, replacing what was there."""
    if not enabled(settings):
        return
    path = settings.data_path / key
    try:
        api = _api()
        if path.is_dir():
            api.upload_folder(
                repo_id=settings.remote_storage_repo, repo_type="dataset", folder_path=path,
                path_in_repo=key, ignore_patterns=_NEVER_UPLOAD, delete_patterns=["*"],
                commit_message=f"Save {key}",
            )
        elif path.is_file():
            api.upload_file(
                repo_id=settings.remote_storage_repo, repo_type="dataset",
                path_or_fileobj=str(path), path_in_repo=key, commit_message=f"Save {key}",
            )
    except Exception:
        logger.exception("Could not copy %s to remote storage", key)


def push_if_missing(settings: Settings, key: str) -> None:
    """Copy a file to the mirror unless it is already there (uploads never change)."""
    if not enabled(settings):
        return
    try:
        if _api().file_exists(settings.remote_storage_repo, key, repo_type="dataset"):
            return
    except Exception:
        logger.exception("Could not check remote storage for %s", key)
    push(settings, key)


def delete(settings: Settings, keys: list[str]) -> None:
    """Remove files and folders from the mirror. Missing entries are ignored."""
    if not enabled(settings) or not keys:
        return
    patterns = [p for key in keys for p in (key, f"{key}/**")]
    try:
        _api().delete_files(
            repo_id=settings.remote_storage_repo, repo_type="dataset",
            delete_patterns=patterns, commit_message="Delete " + ", ".join(keys),
        )
    except Exception:
        logger.exception("Could not delete %s from remote storage", ", ".join(keys))
