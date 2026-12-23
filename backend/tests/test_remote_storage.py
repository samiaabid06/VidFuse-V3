"""Remote storage mirror: off by default, restores missing files, never raises."""

import sys
import types

import pytest

from app.core.config import Settings
from app.services import remote_storage


class FakeApi:
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    def __getattr__(self, name):
        def record(*args, **kwargs):
            self.calls.append((name, args, kwargs))
            if self.fail:
                raise RuntimeError("network down")
            return False
        return record


@pytest.fixture
def hub(monkeypatch):
    """A stand-in huggingface_hub module: snapshot_download writes the requested file."""
    state = {"api": FakeApi(), "downloads": []}

    def snapshot_download(repo_id, repo_type, allow_patterns, local_dir):
        state["downloads"].append(allow_patterns)
        for pattern in allow_patterns:
            target = local_dir / pattern.replace("/**", "/restored.json")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("{}")

    module = types.SimpleNamespace(HfApi=lambda: state["api"], snapshot_download=snapshot_download)
    monkeypatch.setitem(sys.modules, "huggingface_hub", module)
    return state


def settings(tmp_path, repo="someone/vidfuse-storage"):
    return Settings(_env_file=None, data_dir=str(tmp_path), remote_storage_repo=repo)


def test_disabled_by_default_does_nothing(tmp_path, hub):
    s = settings(tmp_path, repo=None)
    remote_storage.ensure_local(s, "uploads/1/a.mp4")
    remote_storage.push(s, "uploads/1/a.mp4")
    remote_storage.delete(s, ["uploads/1/a.mp4"])
    assert hub["downloads"] == [] and hub["api"].calls == []


def test_missing_file_is_restored_and_present_file_is_not_downloaded(tmp_path, hub):
    s = settings(tmp_path)
    remote_storage.ensure_local(s, "uploads/1/a.mp4")
    assert (tmp_path / "uploads/1/a.mp4").is_file()
    remote_storage.ensure_local(s, "uploads/1/a.mp4")
    assert hub["downloads"] == [["uploads/1/a.mp4"]]


def test_folder_is_restored_once_then_marked_complete(tmp_path, hub):
    s = settings(tmp_path)
    remote_storage.ensure_local(s, "processed/v/run-1", is_dir=True)
    remote_storage.ensure_local(s, "processed/v/run-1", is_dir=True)
    assert hub["downloads"] == [["processed/v/run-1/**"]]
    assert (tmp_path / "processed/v/run-1" / remote_storage.COMPLETE_MARKER).is_file()


def test_folder_made_here_is_never_downloaded(tmp_path, hub):
    s = settings(tmp_path)
    folder = tmp_path / "processed/v/run-1"
    folder.mkdir(parents=True)
    remote_storage.mark_complete(folder)
    remote_storage.ensure_local(s, "processed/v/run-1", is_dir=True)
    assert hub["downloads"] == []


def test_push_folder_replaces_remote_copy_without_markers(tmp_path, hub):
    s = settings(tmp_path)
    (tmp_path / "processed/v/run-1").mkdir(parents=True)
    remote_storage.push(s, "processed/v/run-1")
    name, _, kwargs = hub["api"].calls[0]
    assert name == "upload_folder" and kwargs["path_in_repo"] == "processed/v/run-1"
    assert remote_storage.COMPLETE_MARKER in kwargs["ignore_patterns"]
    assert kwargs["delete_patterns"] == ["*"]


def test_push_if_missing_uploads_a_new_file(tmp_path, hub):
    s = settings(tmp_path)
    (tmp_path / "uploads/1").mkdir(parents=True)
    (tmp_path / "uploads/1/a.mp4").write_bytes(b"x")
    remote_storage.push_if_missing(s, "uploads/1/a.mp4")
    assert [c[0] for c in hub["api"].calls] == ["file_exists", "upload_file"]


def test_network_failures_are_logged_not_raised(tmp_path, hub):
    hub["api"] = FakeApi(fail=True)
    s = settings(tmp_path)
    (tmp_path / "uploads/1").mkdir(parents=True)
    (tmp_path / "uploads/1/a.mp4").write_bytes(b"x")
    remote_storage.push(s, "uploads/1/a.mp4")
    remote_storage.push_if_missing(s, "uploads/1/a.mp4")
    remote_storage.delete(s, ["uploads/1/a.mp4", "processed/v"])
