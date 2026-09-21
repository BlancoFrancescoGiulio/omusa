"""Distribution integrity and anonymous archive boundaries."""

import hashlib
import json
from pathlib import Path
import sys
import tarfile

import pytest

import export_artifact
import verify_artifact


def test_export_excludes_unlisted_files_and_normalizes_ownership(tmp_path, monkeypatch):
    root = tmp_path / "artifact"
    root.mkdir()
    payload = b"public evidence\n"
    (root / "README.md").write_bytes(payload)
    (root / "private.txt").write_text("not part of the release")
    (root / ".git").mkdir()
    (root / ".git/config").write_text("private development metadata")
    manifest = {"files": {"README.md": hashlib.sha256(payload).hexdigest()}}
    (root / "MANIFEST.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(verify_artifact, "ROOT", root)
    monkeypatch.setattr(export_artifact, "ROOT", root)
    output = tmp_path / "review.tar.gz"
    monkeypatch.setattr(sys, "argv", ["export", "--out", str(output)])
    export_artifact.main()
    with tarfile.open(output) as archive:
        assert set(archive.getnames()) == {"OMUSA/README.md", "OMUSA/MANIFEST.json"}
        for member in archive.getmembers():
            assert member.uid == member.gid == member.mtime == 0
            assert member.uname == member.gname == ""
        assert archive.extractfile("OMUSA/README.md").read() == payload
    with pytest.raises(SystemExit):
        export_artifact.main()


def test_verifier_rejects_changed_or_escaping_payload(tmp_path, monkeypatch):
    monkeypatch.setattr(verify_artifact, "ROOT", tmp_path)
    manifest = tmp_path / "MANIFEST.json"
    (tmp_path / "model.pth").write_bytes(b"changed")
    manifest.write_text(
        json.dumps({"files": {"model.pth": hashlib.sha256(b"original").hexdigest()}})
    )
    with pytest.raises(SystemExit, match="Changed"):
        verify_artifact.verify()
    manifest.write_text(json.dumps({"files": {"../outside": "0" * 64}}))
    with pytest.raises(SystemExit, match="Unsafe path"):
        verify_artifact.verify()


def test_directory_export_is_standalone_and_preserves_existing_destination(
    tmp_path, monkeypatch
):
    root = tmp_path / "source"
    root.mkdir()
    (root / "code.py").write_text("print('OMUSA')\n")
    (root / "private.log").write_text("not distributed")
    manifest = {
        "files": {
            "code.py": hashlib.sha256((root / "code.py").read_bytes()).hexdigest()
        }
    }
    (root / "MANIFEST.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(verify_artifact, "ROOT", root)
    monkeypatch.setattr(export_artifact, "ROOT", root)
    destination = tmp_path / "review"
    monkeypatch.setattr(sys, "argv", ["export", "--directory", str(destination)])
    export_artifact.main()
    assert {p.name for p in destination.iterdir()} == {"code.py", "MANIFEST.json"}
    assert (destination / "code.py").read_bytes() == (root / "code.py").read_bytes()
    with pytest.raises(SystemExit):
        export_artifact.main()


def test_directory_export_checks_space_before_creating_destination(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    root = tmp_path / "source"
    root.mkdir()
    (root / "MANIFEST.json").write_text('{"files": {}}')
    monkeypatch.setattr(verify_artifact, "ROOT", root)
    monkeypatch.setattr(export_artifact, "ROOT", root)
    monkeypatch.setattr(
        export_artifact.shutil, "disk_usage", lambda _: SimpleNamespace(free=0)
    )
    destination = tmp_path / "review"
    monkeypatch.setattr(sys, "argv", ["export", "--directory", str(destination)])
    with pytest.raises(SystemExit, match="Not enough space"):
        export_artifact.main()
    assert not destination.exists()


def test_directory_export_removes_only_its_partial_copy_on_disk_failure(
    tmp_path, monkeypatch
):
    import errno

    root = tmp_path / "source"
    root.mkdir()
    payload = b"unchanged source"
    (root / "model.pth").write_bytes(payload)
    (root / "MANIFEST.json").write_text(
        json.dumps({"files": {"model.pth": hashlib.sha256(payload).hexdigest()}})
    )
    monkeypatch.setattr(verify_artifact, "ROOT", root)
    monkeypatch.setattr(export_artifact, "ROOT", root)

    def fail_after_partial_copy(source, destination):
        destination.write_bytes(b"partial")
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(export_artifact.shutil, "copyfile", fail_after_partial_copy)
    destination = tmp_path / "review"
    monkeypatch.setattr(sys, "argv", ["export", "--directory", str(destination)])
    with pytest.raises(OSError) as failure:
        export_artifact.main()
    assert failure.value.errno == errno.ENOSPC
    assert not destination.exists()
    assert (root / "model.pth").read_bytes() == payload
