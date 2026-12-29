"""Tests for the voice management web UI."""

import argparse
import io
import json
from pathlib import Path
from typing import Any, Dict, List

import pytest

pytest.importorskip("flask", reason="requires the 'web' optional dependencies")

from wyoming_piper.web_server import make_web_server  # noqa: E402


def _write_voice(data_dir: Path, name: str, dataset: str) -> None:
    (data_dir / f"{name}.onnx").write_bytes(b"x" * 1024)
    (data_dir / f"{name}.onnx.json").write_text(
        json.dumps(
            {
                "audio": {"sample_rate": 22050, "quality": "medium"},
                "language": {"code": "en_US"},
                "dataset": dataset,
            }
        ),
        encoding="utf-8",
    )


@pytest.fixture(name="dirs")
def dirs_fixture(tmp_path: Path) -> List[Path]:
    """Two data dirs plus a separate download dir."""
    dirs = [tmp_path / "data1", tmp_path / "data2", tmp_path / "downloads"]
    for path in dirs:
        path.mkdir()

    _write_voice(dirs[0], "in-data1", "in-data1")
    _write_voice(dirs[1], "in-data2", "in-data2")
    _write_voice(dirs[2], "in-downloads", "in-downloads")
    # Same name in two data dirs: the first should win, as in find_voice()
    _write_voice(dirs[0], "shadowed", "from-data1")
    _write_voice(dirs[1], "shadowed", "from-data2")
    return dirs


@pytest.fixture(name="client")
def client_fixture(dirs: List[Path]) -> Any:
    args = argparse.Namespace(
        backend="piper",
        data_dir=[str(dirs[0]), str(dirs[1])],
        download_dir=str(dirs[2]),
        omnivoice_ref_dir=None,
        omnivoice_language="English",
    )
    return make_web_server(args).test_client()


def _voices(client: Any) -> Dict[str, Dict[str, Any]]:
    return {v["name"]: v for v in client.get("/api/piper/voices").get_json()["voices"]}


def test_lists_voices_from_every_data_dir(client: Any) -> None:
    """Voices are advertised from every --data-dir, so all are managed."""
    names = _voices(client)
    assert {"in-data1", "in-data2", "in-downloads"} <= set(names)


def test_shadowed_voice_listed_once_from_first_data_dir(
    client: Any, dirs: List[Path]
) -> None:
    """A duplicated name resolves the way the Wyoming server resolves it."""
    voice = _voices(client)["shadowed"]
    assert voice["dir"] == str(dirs[0])
    assert voice["dataset"] == "from-data1"


def test_delete_removes_every_copy(client: Any, dirs: List[Path]) -> None:
    """Leaving a shadowed copy behind would keep the voice advertised."""
    response = client.post("/api/piper/delete", data={"name": "shadowed"})
    assert response.status_code == 200
    assert response.get_json()["ok"]

    for data_dir in dirs:
        assert not (data_dir / "shadowed.onnx").exists()
        assert not (data_dir / "shadowed.onnx.json").exists()


def test_delete_outside_download_dir(client: Any, dirs: List[Path]) -> None:
    """Deleting is not limited to --download-dir."""
    response = client.post("/api/piper/delete", data={"name": "in-data2"})
    assert response.status_code == 200
    assert not (dirs[1] / "in-data2.onnx").exists()


def test_delete_unknown_voice_is_404(client: Any) -> None:
    response = client.post("/api/piper/delete", data={"name": "nope"})
    assert response.status_code == 404


def test_delete_rejects_path_traversal(client: Any) -> None:
    for name in ("../escape", "..", "a/b"):
        response = client.post("/api/piper/delete", data={"name": name})
        assert response.status_code == 400, name


def test_status_reports_managed_dirs(client: Any, dirs: List[Path]) -> None:
    status = client.get("/api/status").get_json()
    assert status["voice_dirs"] == [str(d) for d in dirs]
    assert status["download_dir"] == str(dirs[2])


def _upload(client: Any, name: str) -> Any:
    config = json.dumps({"audio": {"sample_rate": 22050}}).encode("utf-8")
    return client.post(
        "/api/piper/upload",
        data={
            "name": name,
            "onnx": (io.BytesIO(b"x" * 1024), f"{name}.onnx"),
            "config": (io.BytesIO(config), f"{name}.onnx.json"),
        },
        content_type="multipart/form-data",
    )


def test_upload_defaults_to_download_dir(client: Any, dirs: List[Path]) -> None:
    """Without --upload-dir, uploads land where they always did."""
    response = _upload(client, "uploaded")
    assert response.status_code == 200, response.get_json()
    assert (dirs[2] / "uploaded.onnx").is_file()
    assert (dirs[2] / "uploaded.onnx.json").is_file()


def test_upload_dir_separate_from_download_dir(
    tmp_path: Path, dirs: List[Path]
) -> None:
    """Uploads go to --upload-dir, never --download-dir, and are listed."""
    upload_dir = tmp_path / "uploads"
    args = argparse.Namespace(
        backend="piper",
        data_dir=[str(upload_dir), str(dirs[2])],
        download_dir=str(dirs[2]),
        upload_dir=str(upload_dir),
        omnivoice_ref_dir=None,
        omnivoice_language="English",
    )
    client = make_web_server(args).test_client()

    status = client.get("/api/status").get_json()
    assert status["upload_dir"] == str(upload_dir)
    assert status["download_dir"] == str(dirs[2])

    response = _upload(client, "uploaded")
    assert response.status_code == 200, response.get_json()
    assert (upload_dir / "uploaded.onnx").is_file()
    assert (upload_dir / "uploaded.onnx.json").is_file()
    assert not (dirs[2] / "uploaded.onnx").exists()

    voice = _voices(client)["uploaded"]
    assert voice["dir"] == str(upload_dir)


def test_upload_rejects_config_that_is_not_an_object(
    client: Any, dirs: List[Path]
) -> None:
    """Valid JSON that is not an object is not a voice config."""
    response = client.post(
        "/api/piper/upload",
        data={
            "onnx": (io.BytesIO(b"x" * 1024), "not-object.onnx"),
            "config": (io.BytesIO(b"[]"), "not-object.onnx.json"),
        },
        content_type="multipart/form-data",
    )
    assert response.status_code == 400
    assert not (dirs[2] / "not-object.onnx").exists()
    assert not (dirs[2] / "not-object.onnx.json").exists()


def test_config_that_is_not_an_object_does_not_break_listing(
    client: Any, dirs: List[Path]
) -> None:
    """One bad config must not stop the other voices from being listed."""
    (dirs[0] / "not-object.onnx").write_bytes(b"x")
    (dirs[0] / "not-object.onnx.json").write_text("[]", encoding="utf-8")

    response = client.get("/api/piper/voices")
    assert response.status_code == 200
    voices = {v["name"]: v for v in response.get_json()["voices"]}
    assert "error" in voices["not-object"]
    assert "in-data1" in voices


def _leftovers(directory: Path) -> List[str]:
    return sorted(p.name for p in directory.iterdir() if p.name.startswith("."))


def test_upload_replaces_existing_voice(client: Any, dirs: List[Path]) -> None:
    """Uploading a voice again swaps in the new files and leaves no temp files."""
    _write_voice(dirs[2], "uploaded", "old")

    response = _upload(client, "uploaded")
    assert response.get_json()["ok"]

    assert (dirs[2] / "uploaded.onnx").read_bytes() == b"x" * 1024
    config = json.loads((dirs[2] / "uploaded.onnx.json").read_text("utf-8"))
    assert "dataset" not in config
    assert _leftovers(dirs[2]) == []


def test_interrupted_upload_leaves_old_voice(
    client: Any, dirs: List[Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A model upload that fails midway never replaces the voice on disk."""
    from werkzeug.datastructures import FileStorage

    _write_voice(dirs[2], "uploaded", "old")
    old_files = {
        name: (dirs[2] / name).read_bytes()
        for name in ("uploaded.onnx", "uploaded.onnx.json")
    }

    def save_partially(self: FileStorage, dst: Any, *args: Any) -> None:
        Path(dst).write_bytes(b"partial")
        raise ConnectionResetError("client went away")

    monkeypatch.setattr(FileStorage, "save", save_partially)
    client.application.config["PROPAGATE_EXCEPTIONS"] = False

    response = _upload(client, "uploaded")
    assert response.status_code == 500

    for name, data in old_files.items():
        assert (dirs[2] / name).read_bytes() == data
    assert _leftovers(dirs[2]) == []


def test_omnivoice_upload(tmp_path: Path, dirs: List[Path]) -> None:
    """A cloning voice appears complete, with no temp directory left over."""
    import wave

    ref_dir = tmp_path / "refs"
    args = argparse.Namespace(
        backend="omnivoice",
        data_dir=[str(dirs[0])],
        download_dir=str(dirs[2]),
        omnivoice_ref_dir=str(ref_dir),
        omnivoice_language="English",
    )
    client = make_web_server(args).test_client()

    wav_io = io.BytesIO()
    with wave.open(wav_io, "wb") as wav_file:
        wav_file.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav_file.writeframes(bytes(320))

    def upload() -> Any:
        return client.post(
            "/api/omnivoice/upload",
            data={
                "name": "me",
                "language": "en",
                "transcript": "Hello there.",
                "wav": (io.BytesIO(wav_io.getvalue()), "me.wav"),
            },
            content_type="multipart/form-data",
        )

    response = upload()
    assert response.get_json()["ok"]

    voice_dir = ref_dir / "en" / "me"
    assert (voice_dir / "ref.wav").read_bytes() == wav_io.getvalue()
    assert (voice_dir / "ref.txt").read_text("utf-8") == "Hello there."
    assert _leftovers(ref_dir / "en") == []

    # Uploading the same name again is refused without touching the voice.
    response = upload()
    assert response.status_code == 409
    assert _leftovers(ref_dir / "en") == []


def test_scan_skips_hidden_voice_dirs(tmp_path: Path) -> None:
    """An upload still being written is not picked up as a voice."""
    from wyoming_piper.omnivoice import scan_ref_dir

    for name in ("visible", ".hidden.abc.part"):
        voice_dir = tmp_path / "en" / name
        voice_dir.mkdir(parents=True)
        (voice_dir / "ref.wav").write_bytes(b"RIFF")
        (voice_dir / "ref.txt").write_text("Hi.", encoding="utf-8")

    assert [ref.name for ref in scan_ref_dir(tmp_path)] == ["visible"]
