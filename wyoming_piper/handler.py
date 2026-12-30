"""Event handler for clients of the server."""

import argparse
import asyncio
import contextlib
import logging
import math
import tempfile
import wave
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

from piper_tts import PiperVoice, SynthesisConfig
from piper_tts.config import PhonemeType
from sentence_stream import SentenceBoundaryDetector
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.error import Error
from wyoming.event import Event
from wyoming.info import Describe, Info
from wyoming.server import AsyncEventHandler
from wyoming.tts import (
    Synthesize,
    SynthesizeChunk,
    SynthesizeStart,
    SynthesizeStop,
    SynthesizeStopped,
)

from .download import VoiceNotFoundError, ensure_voice_exists, find_voice
from .lexicon import ESPEAK_LOCK, get_lexicons

_LOGGER = logging.getLogger(__name__)

# Keep the most recently used voice loaded
_VOICE: Optional[PiperVoice] = None
_VOICE_NAME: Optional[str] = None
_VOICE_FILES: Optional[Tuple[Tuple[str, int, int], ...]] = None
_VOICE_LOCK = asyncio.Lock()

# OmniVoice backend model (loaded once, kept in memory) and its reference voices
_OMNIVOICE: Optional[Any] = None
_OMNIVOICE_VOICES: Dict[str, Any] = {}  # voice name -> OmniVoiceRef


def _preload_cuda_libraries() -> None:
    """Make PyTorch's bundled CUDA libraries available to ONNX Runtime."""
    try:
        __import__("torch")
    except ImportError:
        # Standalone ONNX Runtime installations may use system CUDA libraries.
        _LOGGER.debug("PyTorch is not installed; using system CUDA libraries")


def get_omnivoice_voices() -> Dict[str, Any]:
    """Return the loaded OmniVoice reference voices (name -> OmniVoiceRef)."""
    return _OMNIVOICE_VOICES


def reload_omnivoice_voices(cli_args: argparse.Namespace) -> Dict[str, Any]:
    """Rescan ``--omnivoice-ref-dir`` and return the voices now on disk.

    Voices are added and removed while the server runs -- by the web UI, or by
    hand -- so the reference directory is rescanned instead of being trusted
    from startup. Scanning only walks directories and reads small text files.
    """
    global _OMNIVOICE_VOICES

    if cli_args.omnivoice_ref_dir:
        from .omnivoice import scan_ref_dir

        _OMNIVOICE_VOICES = {
            v.name: v for v in scan_ref_dir(cli_args.omnivoice_ref_dir)
        }

    return _OMNIVOICE_VOICES


def load_omnivoice(cli_args: argparse.Namespace) -> None:
    """Load the shared OmniVoice model once (no-op if already loaded).

    Called at startup so the (heavy) model is ready before the first request;
    handlers share this single instance, serialized by ``_VOICE_LOCK``.
    """
    global _OMNIVOICE

    if _OMNIVOICE is not None:
        return

    if cli_args.use_cuda:
        _preload_cuda_libraries()

    from .omnivoice import OmniVoiceModel, ensure_omnivoice_downloaded

    reload_omnivoice_voices(cli_args)

    _LOGGER.info("Loading OmniVoice model")
    onnx_path = ensure_omnivoice_downloaded(
        local_files_only=cli_args.local_files_only,
        onnx_repo=cli_args.omnivoice_onnx_repo,
        data_dirs=cli_args.data_dir,
    )
    _OMNIVOICE = OmniVoiceModel(
        onnx_path,
        num_step=cli_args.omnivoice_steps,
        default_language=cli_args.omnivoice_language,
        local_files_only=cli_args.local_files_only,
        use_cuda=cli_args.use_cuda,
    )


def _voice_files(*paths: Path) -> Tuple[Tuple[str, int, int], ...]:
    """Path, size and mtime of a voice's files, to notice when they change."""
    files = []
    for path in paths:
        stat = path.stat()
        files.append((str(path.resolve()), stat.st_size, stat.st_mtime_ns))
    return tuple(files)


def _silence_bytes(wav_writer: wave.Wave_write, seconds: float) -> bytes:
    """Zero bytes for N seconds of silence matching the wav writer's format."""
    num_frames = int(wav_writer.getframerate() * seconds)
    bytes_per_frame = wav_writer.getsampwidth() * wav_writer.getnchannels()
    return bytes(num_frames * bytes_per_frame)


class PiperEventHandler(AsyncEventHandler):
    def __init__(
        self,
        info_factory: Callable[[], Info],
        cli_args: argparse.Namespace,
        voices_info: Dict[str, Any],
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)

        self.cli_args = cli_args
        # Called per Describe rather than captured once, so voices added while
        # the server runs are advertised without restarting the process.
        self.info_factory = info_factory
        self.voices_info = voices_info
        self.is_streaming: Optional[bool] = None
        self.sbd = SentenceBoundaryDetector()
        self._synthesize: Optional[Synthesize] = None

    async def handle_event(self, event: Event) -> bool:
        if Describe.is_type(event.type):
            await self.write_event(self.info_factory().event())
            _LOGGER.debug("Sent info")
            return True

        try:
            if Synthesize.is_type(event.type):
                if self.is_streaming:
                    # Ignore since this is only sent for compatibility reasons.
                    # For streaming, we expect:
                    # [synthesize-start] -> [synthesize-chunk]+ -> [synthesize]? -> [synthesize-stop]
                    return True

                # Sent outside a stream, so we must process it
                synthesize = Synthesize.from_event(event)
                self._synthesize = Synthesize(text="", voice=synthesize.voice)
                self.sbd = SentenceBoundaryDetector()
                start_sent = False
                for i, sentence in enumerate(self.sbd.add_chunk(synthesize.text)):
                    self._synthesize.text = sentence
                    await self._handle_synthesize(
                        self._synthesize,
                        send_start=(i == 0),
                        send_stop=False,
                        add_silence=True,
                    )
                    start_sent = True

                self._synthesize.text = self.sbd.finish()
                if self._synthesize.text:
                    # Last sentence
                    await self._handle_synthesize(
                        self._synthesize, send_start=(not start_sent), send_stop=True
                    )
                else:
                    # No final sentence
                    await self.write_event(AudioStop().event())

                return True

            if self.cli_args.no_streaming:
                # Streaming is not enabled
                return True

            if SynthesizeStart.is_type(event.type):
                # Start of a stream
                stream_start = SynthesizeStart.from_event(event)
                self.is_streaming = True
                self.sbd = SentenceBoundaryDetector()
                self._synthesize = Synthesize(text="", voice=stream_start.voice)
                _LOGGER.debug("Text stream started: voice=%s", stream_start.voice)
                return True

            if SynthesizeChunk.is_type(event.type):
                assert self._synthesize is not None
                stream_chunk = SynthesizeChunk.from_event(event)
                for sentence in self.sbd.add_chunk(stream_chunk.text):
                    _LOGGER.debug("Synthesizing stream sentence: %s", sentence)
                    self._synthesize.text = sentence
                    await self._handle_synthesize(self._synthesize, add_silence=True)

                return True

            if SynthesizeStop.is_type(event.type):
                assert self._synthesize is not None
                self._synthesize.text = self.sbd.finish()
                if self._synthesize.text:
                    # Final audio chunk(s)
                    await self._handle_synthesize(self._synthesize)

                # End of audio
                await self.write_event(SynthesizeStopped().event())
                self.is_streaming = False

                _LOGGER.debug("Text stream stopped")
                return True

            if not Synthesize.is_type(event.type):
                return True

            synthesize = Synthesize.from_event(event)
            return await self._handle_synthesize(synthesize)
        except Exception as err:
            await self.write_event(
                Error(text=str(err), code=err.__class__.__name__).event()
            )
            raise err

    async def _handle_synthesize(
        self,
        synthesize: Synthesize,
        send_start: bool = True,
        send_stop: bool = True,
        add_silence: bool = False,
    ) -> bool:
        _LOGGER.debug(synthesize)

        raw_text = synthesize.text

        # Join multiple lines
        text = " ".join(raw_text.strip().splitlines())

        if self.cli_args.auto_punctuation and text:
            # Add automatic punctuation (important for some voices)
            has_punctuation = False
            for punc_char in self.cli_args.auto_punctuation:
                if text[-1] == punc_char:
                    has_punctuation = True
                    break

            if not has_punctuation:
                text = text + self.cli_args.auto_punctuation[0]

        _LOGGER.debug("synthesize: raw_text=%s, text='%s'", raw_text, text)

        # Resolve voice (piper backend only)
        voice_name: Optional[str] = None
        voice_speaker: Optional[str] = None
        if self.cli_args.backend != "omnivoice":
            if synthesize.voice is not None:
                voice_name = synthesize.voice.name
                voice_speaker = synthesize.voice.speaker

            if voice_name is None:
                # Default voice
                voice_name = self.cli_args.voice

            if voice_name == self.cli_args.voice:
                # Default speaker
                voice_speaker = voice_speaker or self.cli_args.speaker

            assert voice_name is not None

            # Resolve alias
            voice_info = self.voices_info.get(voice_name, {})
            voice_name = voice_info.get("key", voice_name)
            assert voice_name is not None

        with tempfile.NamedTemporaryFile(mode="wb+", suffix=".wav") as output_file:
            async with _VOICE_LOCK:
                wav_writer: wave.Wave_write = wave.open(output_file, "wb")
                try:
                    if self.cli_args.backend == "omnivoice":
                        req_voice = req_language = None
                        if synthesize.voice is not None:
                            req_voice = synthesize.voice.name
                            req_language = synthesize.voice.language
                        self._synthesize_omnivoice(
                            text, wav_writer, req_voice, req_language
                        )
                    else:
                        assert voice_name is not None
                        self._synthesize_piper(
                            text, wav_writer, voice_name, voice_speaker
                        )

                    if add_silence and self.cli_args.sentence_silence:
                        wav_writer.writeframes(
                            _silence_bytes(wav_writer, self.cli_args.sentence_silence)
                        )
                except BaseException:
                    # Closing a writer that never got its parameters set raises
                    # "# channels not specified", which would replace whatever
                    # actually went wrong -- a missing phonemizer, say -- with a
                    # meaningless error. Let the real one through.
                    with contextlib.suppress(Exception):
                        wav_writer.close()
                    raise

                wav_writer.close()

            output_file.seek(0)

            wav_file: wave.Wave_read = wave.open(output_file, "rb")
            with wav_file:
                rate = wav_file.getframerate()
                width = wav_file.getsampwidth()
                channels = wav_file.getnchannels()

                if send_start:
                    await self.write_event(
                        AudioStart(
                            rate=rate,
                            width=width,
                            channels=channels,
                        ).event(),
                    )

                # Audio
                audio_bytes = wav_file.readframes(wav_file.getnframes())
                bytes_per_sample = width * channels
                bytes_per_chunk = bytes_per_sample * self.cli_args.samples_per_chunk
                num_chunks = int(math.ceil(len(audio_bytes) / bytes_per_chunk))

                # Split into chunks
                for i in range(num_chunks):
                    offset = i * bytes_per_chunk
                    chunk = audio_bytes[offset : offset + bytes_per_chunk]

                    await self.write_event(
                        AudioChunk(
                            audio=chunk,
                            rate=rate,
                            width=width,
                            channels=channels,
                        ).event(),
                    )

            if send_stop:
                await self.write_event(AudioStop().event())

        return True

    def _synthesize_piper(
        self,
        text: str,
        wav_writer: wave.Wave_write,
        voice_name: str,
        voice_speaker: Optional[str],
    ) -> None:
        """Synthesize with the piper backend into ``wav_writer``."""
        global _VOICE, _VOICE_NAME, _VOICE_FILES

        voice_changed = voice_name != _VOICE_NAME
        if not voice_changed:
            # The web UI can replace or delete the loaded voice's files while
            # the server runs; reload instead of speaking with the old model.
            try:
                voice_changed = _VOICE_FILES != _voice_files(
                    *find_voice(voice_name, self.cli_args.data_dir)
                )
            except (VoiceNotFoundError, OSError):
                voice_changed = True

        if voice_changed:
            # Load new voice
            _LOGGER.debug("Loading voice: %s", voice_name)
            if self.cli_args.use_cuda:
                _preload_cuda_libraries()

            ensure_voice_exists(
                voice_name,
                self.cli_args.data_dir,
                self.cli_args.download_dir,
                self.voices_info,
            )
            model_path, config_path = find_voice(voice_name, self.cli_args.data_dir)
            _VOICE = PiperVoice.load(
                model_path, config_path, use_cuda=self.cli_args.use_cuda
            )
            _VOICE_NAME = voice_name
            _VOICE_FILES = _voice_files(model_path, config_path)

        assert _VOICE is not None

        syn_config = SynthesisConfig()
        if voice_speaker is not None:
            syn_config.speaker_id = _VOICE.config.speaker_id_map.get(voice_speaker)
            if syn_config.speaker_id is None:
                try:
                    # Try to interpret as an id
                    syn_config.speaker_id = int(voice_speaker)
                except ValueError:
                    pass

            if syn_config.speaker_id is None:
                _LOGGER.warning(
                    "No speaker '%s' for voice '%s'", voice_speaker, voice_name
                )

        if self.cli_args.length_scale is not None:
            syn_config.length_scale = self.cli_args.length_scale

        if self.cli_args.noise_scale is not None:
            syn_config.noise_scale = self.cli_args.noise_scale

        if self.cli_args.noise_w_scale is not None:
            syn_config.noise_w_scale = self.cli_args.noise_w_scale

        # getattr for callers predating --lexicon-dir. Lexicon phonemes are
        # espeak-ng IPA, so they only fit voices phonemized by espeak-ng.
        lexicon_dir = getattr(self.cli_args, "lexicon_dir", None)
        if lexicon_dir and (_VOICE.config.phoneme_type == PhonemeType.ESPEAK):
            lexicon_text = get_lexicons(lexicon_dir).apply(
                text, _VOICE.config.espeak_voice
            )
            if lexicon_text != text:
                _LOGGER.debug("lexicon: '%s'", lexicon_text)
                text = lexicon_text

        with ESPEAK_LOCK:
            _VOICE.synthesize_wav(text, wav_writer, syn_config)

    def _synthesize_omnivoice(
        self,
        text: str,
        wav_writer: wave.Wave_write,
        voice_name: Optional[str] = None,
        language: Optional[str] = None,
    ) -> None:
        """Synthesize with the omnivoice (ONNX) backend into ``wav_writer``.

        Uses the shared model loaded at startup; access is serialized by the
        caller via ``_VOICE_LOCK``. A known ``voice_name`` selects a cloning
        reference voice or a voice-design (instruct) voice, using its own
        language; otherwise the built-in OmniVoice speaker is used with the
        request/default ``language``.
        """
        assert _OMNIVOICE is not None, "OmniVoice model was not loaded"

        from .omnivoice import DEFAULT_VOICE_NAME

        ref = None
        if voice_name and voice_name != DEFAULT_VOICE_NAME:
            ref = _OMNIVOICE_VOICES.get(voice_name)
            if ref is None:
                # Added since the last scan? Look again before giving up, so a
                # voice works as soon as it is created.
                ref = reload_omnivoice_voices(self.cli_args).get(voice_name)

            if ref is None:
                # Warn, not debug: falling back to a different speaker is not
                # something to discover only with debug logging on.
                _LOGGER.warning(
                    "Unknown OmniVoice voice %r; using the built-in speaker",
                    voice_name,
                )

        if ref is not None:
            _OMNIVOICE.synthesize_wav(
                text,
                wav_writer,
                ref_audio=ref.ref_audio,
                ref_text=ref.ref_text,
                instruct=ref.instruct,
                language=ref.language,
            )
        else:
            # Built-in speaker (voice "default", empty, or unknown).
            _OMNIVOICE.synthesize_wav(text, wav_writer, language=language)
