"""Tests for custom voice discovery and naming."""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

import pytest

from wyoming_piper.__main__ import _setup_piper
from wyoming_piper.download import VoiceNotFoundError

_MISMATCHED = "en_GB-jarvis-medium"  # config says dataset="jarvis-medium"
_MATCHED = "en_US-custom-high"


def _write_voice(data_dir: Path, file_name: str, dataset: Optional[str]) -> None:
    config: Dict[str, Any] = {
        "audio": {"sample_rate": 22050, "quality": "medium"},
        "language": {"code": "en_GB"},
    }
    if dataset is not None:
        config["dataset"] = dataset

    (data_dir / f"{file_name}.onnx").touch()
    (data_dir / f"{file_name}.onnx.json").write_text(
        json.dumps(config), encoding="utf-8"
    )


@pytest.fixture(name="data_dir")
def data_dir_fixture(tmp_path: Path) -> Path:
    _write_voice(tmp_path, _MISMATCHED, dataset="jarvis-medium")
    _write_voice(tmp_path, _MATCHED, dataset=_MATCHED)
    return tmp_path


@pytest.fixture(name="setup_result")
def setup_result_fixture(data_dir: Path) -> "tuple[Any, Dict[str, Any]]":
    args = argparse.Namespace(
        backend="piper",
        voice=_MATCHED,
        data_dir=[str(data_dir)],
        download_dir=str(data_dir),
        update_voices=False,
        no_streaming=False,
    )
    info_factory, voices_info = _setup_piper(args)
    return info_factory(), voices_info


def _resolve(voices_info: Dict[str, Any], name: str) -> str:
    """Resolve a requested voice name the way the event handler does."""
    return voices_info.get(name, {}).get("key", name)


@pytest.mark.parametrize(
    ("file_name", "description"),
    [
        pytest.param(_MISMATCHED, "jarvis-medium (medium)", id="dataset_mismatch"),
        pytest.param(_MATCHED, f"{_MATCHED} (medium)", id="dataset_match"),
    ],
)
def test_custom_voice_advertised_by_file_name(
    setup_result: "tuple[Any, Dict[str, Any]]", file_name: str, description: str
) -> None:
    """Custom voices are advertised under their file name, not "dataset"."""
    wyoming_info, _voices_info = setup_result
    voice = next(
        (v for v in wyoming_info.tts[0].voices if v.name == file_name),
        None,
    )
    assert voice is not None
    assert voice.description == description


def test_advertised_custom_voice_names_are_resolvable(
    setup_result: "tuple[Any, Dict[str, Any]]", data_dir: Path
) -> None:
    """Every advertised custom voice name can be loaded again."""
    wyoming_info, voices_info = setup_result
    for name in (_MISMATCHED, _MATCHED):
        assert (data_dir / f"{_resolve(voices_info, name)}.onnx").exists()

    assert not any(v.name == "jarvis-medium" for v in wyoming_info.tts[0].voices)


def test_dataset_name_still_accepted(
    setup_result: "tuple[Any, Dict[str, Any]]", data_dir: Path
) -> None:
    """The previously advertised "dataset" name is kept as an alias."""
    _wyoming_info, voices_info = setup_result
    assert _resolve(voices_info, "jarvis-medium") == _MISMATCHED
    assert (data_dir / f"{_MISMATCHED}.onnx").exists()


def test_dataset_name_accepted_as_default_voice(data_dir: Path) -> None:
    """--voice may be the "dataset" name older versions advertised."""
    args = argparse.Namespace(
        backend="piper",
        voice="jarvis-medium",
        data_dir=[str(data_dir)],
        download_dir=str(data_dir),
        update_voices=False,
        no_streaming=False,
    )
    _info_factory, voices_info = _setup_piper(args)

    assert _resolve(voices_info, "jarvis-medium") == _MISMATCHED


def test_unusable_custom_voice_does_not_prevent_startup(data_dir: Path) -> None:
    """A broken custom voice is skipped, not fatal (e.g. interrupted upload)."""
    (data_dir / "orphan.onnx").touch()  # model with no config
    (data_dir / "corrupt.onnx").touch()
    (data_dir / "corrupt.onnx.json").write_text("{not json", encoding="utf-8")

    args = argparse.Namespace(
        backend="piper",
        voice=_MATCHED,
        data_dir=[str(data_dir)],
        download_dir=str(data_dir),
        update_voices=False,
        no_streaming=False,
    )
    info_factory, _voices_info = _setup_piper(args)
    wyoming_info = info_factory()

    names = {v.name for v in wyoming_info.tts[0].voices}
    assert "orphan" not in names
    assert "corrupt" not in names
    # The usable voices are still advertised
    assert {_MATCHED, _MISMATCHED} <= names


def test_missing_default_voice_still_raises(data_dir: Path) -> None:
    """Skipping broken voices must not hide a bad --voice."""
    args = argparse.Namespace(
        backend="piper",
        voice="does-not-exist",
        data_dir=[str(data_dir)],
        download_dir=str(data_dir),
        update_voices=False,
        no_streaming=False,
    )
    with pytest.raises(VoiceNotFoundError):
        _setup_piper(args)


def test_voice_added_while_running_is_advertised(data_dir: Path) -> None:
    """Describe reflects voices added after startup, without a restart."""
    args = argparse.Namespace(
        backend="piper",
        voice=_MATCHED,
        data_dir=[str(data_dir)],
        download_dir=str(data_dir),
        update_voices=False,
        no_streaming=False,
    )
    info_factory, _voices_info = _setup_piper(args)
    assert "added-later" not in {v.name for v in info_factory().tts[0].voices}

    _write_voice(data_dir, "added-later", dataset="added-later")

    assert "added-later" in {v.name for v in info_factory().tts[0].voices}


def test_dataset_alias_follows_voice_renamed_while_running(data_dir: Path) -> None:
    """A saved dataset name still resolves after the voice files are renamed."""
    args = argparse.Namespace(
        backend="piper",
        voice="jarvis-medium",
        data_dir=[str(data_dir)],
        download_dir=str(data_dir),
        update_voices=False,
        no_streaming=False,
    )
    info_factory, voices_info = _setup_piper(args)
    assert _resolve(voices_info, args.voice) == _MISMATCHED

    for suffix in (".onnx", ".onnx.json"):
        (data_dir / f"{_MISMATCHED}{suffix}").rename(data_dir / f"renamed{suffix}")

    names = {v.name for v in info_factory().tts[0].voices}
    assert "renamed" in names
    assert _MISMATCHED not in names
    assert _resolve(voices_info, args.voice) == "renamed"


def test_custom_voice_speakers_advertised(data_dir: Path) -> None:
    """A multi-speaker custom voice lists its speakers, like catalog voices."""
    (data_dir / "en_US-multi-medium.onnx").touch()
    (data_dir / "en_US-multi-medium.onnx.json").write_text(
        json.dumps(
            {
                "audio": {"quality": "medium"},
                "language": {"code": "en_US"},
                "speaker_id_map": {"alice": 0, "bob": 1},
            }
        ),
        encoding="utf-8",
    )
    args = argparse.Namespace(
        backend="piper",
        voice=_MATCHED,
        data_dir=[str(data_dir)],
        download_dir=str(data_dir),
        update_voices=False,
        no_streaming=False,
    )
    info_factory, _voices_info = _setup_piper(args)
    voices = {v.name: v for v in info_factory().tts[0].voices}

    speakers = voices["en_US-multi-medium"].speakers
    assert speakers is not None
    assert [s.name for s in speakers] == ["alice", "bob"]

    # Single-speaker custom voices still advertise no speakers
    assert voices[_MATCHED].speakers is None


def test_catalog_voice_not_shadowed_by_dataset_alias(data_dir: Path) -> None:
    """A "dataset" alias never overrides a real catalog voice."""
    _write_voice(data_dir, "my-copy-of-lessac", dataset="en_US-lessac-medium")
    args = argparse.Namespace(
        backend="piper",
        voice=_MATCHED,
        data_dir=[str(data_dir)],
        download_dir=str(data_dir),
        update_voices=False,
        no_streaming=False,
    )
    _info_factory, voices_info = _setup_piper(args)

    assert _resolve(voices_info, "en_US-lessac-medium") == "en_US-lessac-medium"


@pytest.mark.parametrize("alias_owner", ["a-copy", "z-copy"])
def test_custom_voice_not_shadowed_by_dataset_alias(
    data_dir: Path, alias_owner: str
) -> None:
    """Real custom file names win regardless of scan order."""
    _write_voice(data_dir, "my-voice", dataset="my-voice")
    _write_voice(data_dir, alias_owner, dataset="my-voice")
    args = argparse.Namespace(
        backend="piper",
        voice=_MATCHED,
        data_dir=[str(data_dir)],
        download_dir=str(data_dir),
        update_voices=False,
        no_streaming=False,
    )
    _info_factory, voices_info = _setup_piper(args)

    assert _resolve(voices_info, "my-voice") == "my-voice"
    assert _resolve(voices_info, alias_owner) == alias_owner
