"""Tests for pronunciation lexicons."""

import argparse
import os
from pathlib import Path
from typing import Any

import pytest

from wyoming_piper.lexicon import Lexicons, is_valid_language, parse_lexicon


def test_parse_entries_and_skipped_lines() -> None:
    entries, errors = parse_lexicon(
        "# comment\n"
        "\n"
        "Kastanien = kastˈaːnɪʲən\n"
        "HA > Home Assistant\n"
        "Phänomen = [[ fɛnomˈeːn ]]\n"
        "no separator\n"
        "empty =\n"
    )
    assert [(e.word, e.target, e.is_phonemes) for e in entries] == [
        ("Kastanien", "kastˈaːnɪʲən", True),
        ("HA", "Home Assistant", False),
        ("Phänomen", "fɛnomˈeːn", True),
    ]
    assert [e.line for e in entries] == [3, 4, 5]
    assert len(errors) == 2
    assert errors[0].startswith("Line 6:")
    assert errors[1].startswith("Line 7:")


def test_language_names() -> None:
    assert is_valid_language("de")
    assert is_valid_language("en-us")
    assert is_valid_language("en-gb-x-rp")
    assert not is_valid_language("")
    assert not is_valid_language("../de")
    assert not is_valid_language("de.txt")
    assert not is_valid_language("DE")


@pytest.fixture(name="lexicons")
def lexicons_fixture(tmp_path: Path) -> Lexicons:
    (tmp_path / "de.txt").write_text(
        "Kastanien = kastˈaːnɪʲən\nHA > Home Assistant\nHome Assistant > Hohm\n",
        encoding="utf-8",
    )
    (tmp_path / "en.txt").write_text("tomato = təmˈɑːtoʊ\n", encoding="utf-8")
    (tmp_path / "en-us.txt").write_text("tomato = təmˈeɪɾoʊ\n", encoding="utf-8")
    return Lexicons(tmp_path)


def test_whole_words_case_insensitive(lexicons: Lexicons) -> None:
    assert (
        lexicons.apply("Die kastanien und Kastanienbäume.", "de")
        == "Die [[ kastˈaːnɪʲən ]] und Kastanienbäume."
    )


def test_replacement_text_is_not_replaced_again(lexicons: Lexicons) -> None:
    # One pass: "HA" becomes "Home Assistant", which is not then turned into "Hohm"
    assert lexicons.apply("HA ist an.", "de") == "Home Assistant ist an."
    assert lexicons.apply("Home Assistant ist an.", "de") == "Hohm ist an."


def test_raw_phonemes_left_alone(lexicons: Lexicons) -> None:
    text = "Die [[ Kastanien ]] und Kastanien."
    assert lexicons.apply(text, "de") == "Die [[ Kastanien ]] und [[ kastˈaːnɪʲən ]]."


def test_specific_language_applies_first(lexicons: Lexicons) -> None:
    assert lexicons.languages_for("en-us") == ["en-us", "en"]
    assert lexicons.apply("tomato", "en-us") == "[[ təmˈeɪɾoʊ ]]"
    assert lexicons.apply("tomato", "en-gb") == "[[ təmˈɑːtoʊ ]]"
    assert lexicons.apply("tomato", "de") == "tomato"


def test_reloads_changed_file(lexicons: Lexicons, tmp_path: Path) -> None:
    assert lexicons.apply("HA", "de") == "Home Assistant"
    de_path = tmp_path / "de.txt"
    de_path.write_text("HA > Hausautomation\n", encoding="utf-8")
    # Make sure the change is visible even on file systems with coarse mtimes
    stat = de_path.stat()
    os.utime(de_path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    assert lexicons.apply("HA", "de") == "Hausautomation"


def test_write_list_delete(tmp_path: Path) -> None:
    lexicons = Lexicons(tmp_path / "lexicons")
    entries, errors = lexicons.write("fr", "chat = ʃa\r\nbroken")
    assert len(entries) == 1 and len(errors) == 1
    assert lexicons.read("fr") == "chat = ʃa\nbroken\n"
    assert lexicons.list() == [{"language": "fr", "entries": 1, "errors": 1}]
    assert lexicons.delete("fr")
    assert not lexicons.delete("fr")
    with pytest.raises(ValueError):
        lexicons.write("../fr", "")


# -----------------------------------------------------------------------------
# Web UI
# -----------------------------------------------------------------------------


@pytest.fixture(name="client")
def client_fixture(tmp_path: Path) -> Any:
    pytest.importorskip("flask", reason="requires the 'web' optional dependencies")
    from wyoming_piper.web_server import make_web_server

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "de_DE-test-medium.onnx").write_bytes(b"x")
    (data_dir / "de_DE-test-medium.onnx.json").write_text(
        '{"espeak": {"voice": "de"}, "language": {"code": "de_DE"}}', encoding="utf-8"
    )
    args = argparse.Namespace(
        backend="piper",
        data_dir=[str(data_dir)],
        download_dir=str(data_dir),
        lexicon_dir=str(tmp_path / "lexicons"),
        omnivoice_ref_dir=None,
        omnivoice_language="English",
    )
    return make_web_server(args).test_client()


def test_web_save_and_list(client: Any) -> None:
    listed = client.get("/api/lexicons").get_json()
    assert listed["enabled"]
    assert listed["lexicons"] == []
    assert listed["voice_languages"] == ["de"]

    saved = client.post("/api/lexicons/de", data={"text": "HA > Home Assistant\nx"})
    assert saved.status_code == 200
    assert saved.get_json()["entries"] == 1
    assert len(saved.get_json()["errors"]) == 1

    assert client.get("/api/lexicons/de").get_json()["text"] == (
        "HA > Home Assistant\nx\n"
    )
    assert client.get("/api/lexicons").get_json()["lexicons"] == [
        {"language": "de", "entries": 1, "errors": 1}
    ]

    assert client.post("/api/lexicons/de/delete").status_code == 200
    assert client.post("/api/lexicons/de/delete").status_code == 404


def test_web_rejects_bad_language(client: Any) -> None:
    assert client.post("/api/lexicons/..", data={"text": ""}).status_code in (400, 404)
    assert client.post("/api/lexicons/DE", data={"text": ""}).status_code == 400


def test_web_disabled_without_lexicon_dir(tmp_path: Path) -> None:
    pytest.importorskip("flask", reason="requires the 'web' optional dependencies")
    from wyoming_piper.web_server import make_web_server

    args = argparse.Namespace(
        backend="piper",
        data_dir=[str(tmp_path)],
        download_dir=str(tmp_path),
        omnivoice_ref_dir=None,
        omnivoice_language="English",
    )
    client = make_web_server(args).test_client()
    assert not client.get("/api/lexicons").get_json()["enabled"]
    assert client.post("/api/lexicons/de", data={"text": "x"}).status_code == 400


def test_web_phonemize(client: Any) -> None:
    client.post("/api/lexicons/de", data={"text": "Kastanien = kastˈaːnɪʲən"})
    result = client.post(
        "/api/phonemize", data={"language": "de", "text": "Kastanien"}
    ).get_json()
    assert result["ok"]
    assert result["phonemes"]
    assert result["with_lexicon"] == "[[ kastˈaːnɪʲən ]]"
