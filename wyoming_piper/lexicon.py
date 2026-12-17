"""User pronunciation lexicons, applied to the text before phonemization.

espeak-ng gets some words wrong -- loanwords, names, stress in compounds -- and
the only per-request fix so far is writing ``[[ raw phonemes ]]`` into every
text that might contain them. A lexicon does that once per language: each
``--lexicon-dir/<language>.txt`` lists words and what to say instead.

``<language>`` is an espeak-ng voice as found in a voice's config
(``espeak.voice``): ``en-us.txt`` applies to ``en-us`` voices only, ``en.txt``
to every ``en`` and ``en-*`` voice. When both exist, both apply, the more
specific one first.

One entry per line::

    # comment
    Kastanien = kastˈaːnɪʲən     -> spoken as [[ kastˈaːnɪʲən ]]
    HA > Home Assistant          -> spoken as the text "Home Assistant"

Words match whole and case-insensitively; an entry may span several words.
Text already inside ``[[ ]]`` is left alone. Files are re-read when they change,
so edits apply to the next sentence without a restart.
"""

import logging
import os
import re
import threading
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_LOGGER = logging.getLogger(__name__)

# espeak-ng keeps global state (the selected voice), so phonemizing from the web
# UI's thread while the Wyoming server synthesizes would race. Both hold this.
ESPEAK_LOCK = threading.Lock()

# espeak-ng voice names: "de", "en-us", "en-gb-x-rp", "cmn-latn-pinyin"
_LANGUAGE = re.compile(r"^[a-z]{2,3}(-[a-z0-9]+)*$")
_ENTRY = re.compile(r"^(?P<word>.+?)\s*(?P<kind>[=>])\s*(?P<target>.+)$")
_PHONEME_BLOCK = re.compile(r"(\[\[.*?\]\])")

LEXICON_SUFFIX = ".txt"


def is_valid_language(language: Optional[str]) -> bool:
    """True if ``language`` is safe to use as a lexicon file name."""
    return bool(language) and _LANGUAGE.match(language or "") is not None


@dataclass(frozen=True)
class LexiconEntry:
    """One line of a lexicon."""

    word: str
    target: str
    is_phonemes: bool
    line: int

    @property
    def replacement(self) -> str:
        if self.is_phonemes:
            return f"[[ {self.target} ]]"
        return self.target


def parse_lexicon(text: str) -> Tuple[List[LexiconEntry], List[str]]:
    """Parse lexicon text into entries plus one message per line skipped."""
    entries: List[LexiconEntry] = []
    errors: List[str] = []
    for line_num, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if (not line) or line.startswith("#"):
            continue

        match = _ENTRY.match(line)
        if match is None:
            errors.append(
                f"Line {line_num}: expected 'word = phonemes' or 'word > text'"
            )
            continue

        target = match.group("target").strip()
        is_phonemes = match.group("kind") == "="
        if is_phonemes:
            # Accept phonemes written with their brackets, too
            target = target.removeprefix("[[").removesuffix("]]").strip()

        if not target:
            errors.append(f"Line {line_num}: nothing to replace the word with")
            continue

        entries.append(
            LexiconEntry(
                word=match.group("word").strip(),
                target=target,
                is_phonemes=is_phonemes,
                line=line_num,
            )
        )

    return entries, errors


class _CompiledLexicon:
    """Entries of one file, matched in a single pass (longest word first)."""

    def __init__(self, entries: List[LexiconEntry]) -> None:
        self.replacements: Dict[str, str] = {}
        for entry in entries:
            # A later line overrides an earlier one for the same word
            self.replacements[entry.word.casefold()] = entry.replacement

        self.pattern: Optional[re.Pattern] = None
        if self.replacements:
            words = sorted(self.replacements, key=len, reverse=True)
            alternatives = "|".join(re.escape(word) for word in words)
            self.pattern = re.compile(
                rf"(?<!\w)(?:{alternatives})(?!\w)", re.IGNORECASE
            )

    def apply(self, text: str) -> str:
        if self.pattern is None:
            return text

        parts = _PHONEME_BLOCK.split(text)
        for i, part in enumerate(parts):
            if part.startswith("[["):
                continue
            parts[i] = self.pattern.sub(
                lambda m: self.replacements[m.group(0).casefold()], part
            )

        return "".join(parts)


class Lexicons:
    """Lexicon files in one directory, re-read when they change."""

    def __init__(self, lexicon_dir: Path) -> None:
        self.lexicon_dir = Path(lexicon_dir)
        self._cache: Dict[str, Tuple[int, _CompiledLexicon]] = {}
        self._lock = threading.Lock()

    def path(self, language: str) -> Path:
        if not is_valid_language(language):
            raise ValueError(f"Invalid lexicon language: {language!r}")

        return self.lexicon_dir / f"{language}{LEXICON_SUFFIX}"

    def languages_for(self, espeak_voice: str) -> List[str]:
        """Lexicon languages that apply to an espeak-ng voice, most specific first."""
        parts = (espeak_voice or "").lower().split("-")
        return ["-".join(parts[:n]) for n in range(len(parts), 0, -1) if parts[0]]

    def apply(self, text: str, espeak_voice: str) -> str:
        """Replace lexicon words in ``text`` for a voice's espeak-ng language."""
        for language in self.languages_for(espeak_voice):
            lexicon = self._load(language)
            if lexicon is not None:
                text = lexicon.apply(text)

        return text

    def _load(self, language: str) -> Optional[_CompiledLexicon]:
        if not is_valid_language(language):
            return None

        lexicon_path = self.lexicon_dir / f"{language}{LEXICON_SUFFIX}"
        try:
            mtime_ns = lexicon_path.stat().st_mtime_ns
        except OSError:
            return None

        with self._lock:
            cached = self._cache.get(language)
            if (cached is not None) and (cached[0] == mtime_ns):
                return cached[1]

            try:
                text = lexicon_path.read_text(encoding="utf-8-sig")
            except (OSError, UnicodeDecodeError) as err:
                _LOGGER.warning("Could not read lexicon %s: %s", lexicon_path, err)
                return None

            entries, errors = parse_lexicon(text)
            for error in errors:
                _LOGGER.warning("%s: %s", lexicon_path.name, error)

            compiled = _CompiledLexicon(entries)
            self._cache[language] = (mtime_ns, compiled)
            _LOGGER.debug("Loaded lexicon %s (%s entries)", language, len(entries))
            return compiled

    def list(self) -> List[Dict[str, object]]:
        """Every lexicon file with its number of entries and skipped lines."""
        lexicons: List[Dict[str, object]] = []
        if not self.lexicon_dir.is_dir():
            return lexicons

        for lexicon_path in sorted(self.lexicon_dir.glob(f"*{LEXICON_SUFFIX}")):
            language = lexicon_path.name[: -len(LEXICON_SUFFIX)]
            if not is_valid_language(language):
                continue

            try:
                entries, errors = parse_lexicon(
                    lexicon_path.read_text(encoding="utf-8-sig")
                )
            except (OSError, UnicodeDecodeError):
                continue

            lexicons.append(
                {"language": language, "entries": len(entries), "errors": len(errors)}
            )

        return lexicons

    def read(self, language: str) -> str:
        lexicon_path = self.path(language)
        if not lexicon_path.is_file():
            return ""

        return lexicon_path.read_text(encoding="utf-8-sig")

    def write(self, language: str, text: str) -> Tuple[List[LexiconEntry], List[str]]:
        """Save a lexicon atomically and return what it parses to."""
        lexicon_path = self.path(language)
        text = text.replace("\r\n", "\n")
        if text and (not text.endswith("\n")):
            text += "\n"

        self.lexicon_dir.mkdir(parents=True, exist_ok=True)
        part_path = lexicon_path.with_name(f".{lexicon_path.name}.part")
        part_path.write_text(text, encoding="utf-8")
        os.replace(part_path, lexicon_path)

        return parse_lexicon(text)

    def delete(self, language: str) -> bool:
        lexicon_path = self.path(language)
        if not lexicon_path.is_file():
            return False

        lexicon_path.unlink()
        return True


@lru_cache(maxsize=None)
def get_lexicons(lexicon_dir: str) -> Lexicons:
    """The shared instance for a directory, so the Wyoming server and the web UI
    see the same cache."""
    return Lexicons(Path(lexicon_dir))
