# Changelog

## 2.5.7

- Bump the `piper-tts` floor to 1.9.2. With `--cuda`, the GPU memory used
  for a long sentence is given back afterwards instead of staying allocated
  until the server stops, and Arabic voices no longer fail on a single
  sentence over 12000 characters
- Keep a renamed custom voice reachable by its dataset name. After a voice's
  files were renamed in the web UI, the voice list showed the new name but the
  dataset name still pointed at the old files, so requests that used it failed
  with "voice not found" (#83)
- Update `voices.json`: add `ml_IN-google-medium` and `te_IN-google-medium`
  and update the files of 6 re-released voices

## 2.5.6

- Bump the `piper-tts` floor to 1.9.1, which fixes a memory leak in the
  espeak-ng phonemizer. Every synthesized clause kept about 160 bytes alive,
  so a long-running server grew without bound. 1.9.1 also keeps words apart
  after a `…`, which was spoken as if the words on either side were one
- Update `voices.json`: add `uz_UZ-cv30fd02-medium` and update the files of
  9 re-released voices

## 2.5.5

- Bump the `piper-tts` floor to 1.9.0. The bundled `lt_LT-ingute-medium` and
  `lt_LT-reginute1-medium` voices use the `lithuanian` phoneme type, which
  piper-tts 1.8.0 does not know, so they failed to load
- Import from `piper_tts` instead of `piper`, which piper-tts 1.9.0 renamed and
  will remove in 2.0
- Update `voices.json`: 7 new voices (`af_ZA-google-medium`,
  `ar_JO-clartts-medium`, `gu_IN-google-medium`, `kn_IN-google-medium`,
  `si_LK-google-medium`, `ta_IN-google-medium` and `uk_UA-lada-medium`) and
  updated files for 68 voices
- Advertise the speakers of multi-speaker custom voices. Catalog voices listed
  the names from their `speaker_id_map`, but custom voices (uploaded in the web
  UI or found in a data directory) listed none, so clients could not offer
  their speakers even though a request naming one already worked

## 2.5.4

- Update `voices.json`: add `fa_IR-magnoliasis-medium` and update the files of
  10 re-released voices
- Reload a Piper voice whose files changed on disk. The loaded voice was
  cached by name only, so uploading a voice again under the same name in the
  web UI kept speaking with the old model, and a deleted voice kept being
  spoken, until another voice was used or the server restarted
- Make web UI voice uploads atomic. Piper uploads wrote the config and then
  streamed the model straight to their final paths, so a request during a large
  upload could load a half-written model, and an interrupted upload left a
  broken voice behind. Both files are now written under hidden temporary names
  and renamed into place once complete. OmniVoice uploads are filled in a
  hidden directory that is renamed into place, and hidden directories are
  skipped when scanning reference voices

## 2.5.3

- Update `voices.json`: 6 new voices, 36 updated. The Japanese voice is now
  `ja_JP-hi_fi_captain-medium`; the old `ja_JA-hi_fi_captain-medium` name is
  kept as an alias
- Add `--upload-dir`, where the web UI saves uploaded Piper voices (default:
  `--download-dir`, as before). Uploads and catalog downloads used to share
  `--download-dir`, so a backup could not include the irreplaceable uploads
  without also carrying every re-downloadable catalog voice (20-110 MB each).
  With separate directories, the download directory can be left out of backups
  whole. An upload directory that is not a `--data-dir` is searched before
  all of them, so uploads are always found and a custom voice wins over a
  catalog voice of the same name
- Answer a plain `synthesize` sent on the same connection after a text stream.
  The streaming flag set by `synthesize-start` was never cleared, so every later
  `synthesize` was skipped as a compatibility copy and the client waited for an
  `audio-stop` that never came

## 2.5.2

- Add `--web-server-allow`, which restricts the web UI to an IP address or CIDR
  range and rejects everything else with a 403 (repeatable, default unchanged:
  serve anything that can connect). The UI has no authentication, and it cannot
  simply bind loopback when it runs behind a proxy on another host -- Home
  Assistant ingress connects to the container's address, so the server has to
  accept from the network the proxy is on, which also exposes it to everything
  else there. Add-ons should pass `--web-server-allow 172.30.32.2`. The check
  uses the real peer address, never a forwarded header, and runs outside every
  other layer so a rejected peer never reaches routing or an upload

## 2.5.1

- Disable ONNX Runtime telemetry (`ORT_DISABLE_TELEMETRY=1`). 1.29.0 turned it
  on for Linux and macOS, so piper was uploading trace events to Microsoft.
  Set `ORT_DISABLE_TELEMETRY=0` to opt back in
- Add `script/check_voices`, which fails if the bundled `voices.json` differs
  from the upstream piper-voices copy, and run it on pull requests.
  `script/check_voices --update` refreshes the bundled file
- Update `voices.json`: 13 new voices, 11 updated
- Remove `ja` (OpenJTalk) from the Docker images for now. The extra is still
  available via `pip install '.[ja]'` or `script/setup --ja`
- Stop advertising voices whose phonemizer is not installed. Japanese and Thai
  need the `ja` and `th` extras, but the whole catalog was advertised
  regardless, so a client offered those voices and every request came back as
  an empty audio stream. Catalog voices are filtered by language; custom voices
  by the `phoneme_type` in their config, which also covers `pinyin`. Chinese
  cannot be filtered by language, since `zh_CN-huayan-*` are espeak voices that
  work without the `zh` extra. A `--voice` that cannot be phonemized is now an
  error at startup rather than silence on the first request
- Add `requests` to the `th` extra. tltk imports it from its package
  `__init__` without declaring it, so `pip install 'wyoming-piper[th]'`
  produced an install where every Thai synthesis failed with
  `ModuleNotFoundError: No module named 'requests'`
- Download voices and `voices.json` through a `.part` file and an atomic
  rename. An interrupted transfer used to leave a truncated file in place, and
  since a voice is only re-downloaded when its file is missing or empty (sizes
  and hashes are deliberately not checked), it was never retried -- the voice
  stayed broken, or the catalog stayed unparseable, until the file was deleted
  by hand
- Fix a failed synthesis reporting the wrong error. Closing the wave writer
  before any audio was written raises `# channels not specified`, which
  replaced the original exception -- and since that exception is what becomes
  the Wyoming `Error` event, clients were told the wrong thing. A missing
  phonemizer now reports itself

## 2.5.0
- Bump piper floor to 1.8.0 for the Japanese and Thai phonemizers
- Add `ja` (OpenJTalk) and `th` (TLTK) optional dependencies, with matching
  `script/setup --ja` and `--th` flags
- Add `ja` to the Docker images. `th` is left out: TLTK pulls in gensim,
  scikit-learn, scipy and pandas for ~500 MB, so install the extra by hand
- Bump wyoming floor to 1.10.2
- Bump the `sentence-stream` floor to 1.2.1 to match `piper-tts[zh]`
- Stop installing torch in the default Docker image. Piper has not needed it
  since 1.6.1 trimmed the `zh` extra; it is now installed only for omnivoice

## 2.4.3

- Add Docker health check (Describe/Info round trip over the Wyoming protocol)
- Add GPU Docker image

## 2.4.2

- Reduce unnecessary deps for `omnivoice`
- Bump Docker image to trixie

## 2.4.1

- Bump piper floor to 1.6.1 for reduced `zh` deps

## 2.4.0

- Add experimental `--backend omnivoice` for [OmniVoice](https://github.com/k2-fsa/OmniVoice) TTS via onnxruntime
    - `--omnivoice-steps` to configure MaskGIT decode steps (default: 32)
    - `--omnivoice-ref-dir` for custom voices: a directory of voices organized
      as `<language>/<voice_name>/`, loaded at startup and advertised as voices.
      Each voice directory is either a cloning voice (`ref.{wav,txt}`) or a
      voice-design voice (`instruct.txt`, whose text describes the desired voice
      style). A `default` voice is also advertised for every supported language;
      it (or an empty/unknown voice name) uses the built-in speaker.
    - `--omnivoice-language` to set the default synthesis language (default:
      English); per-request language codes (`en_US`, `en-US`) are also honored.
      The `default` voice is advertised for the ~128 languages with an ISO 639-1
      tag (plus Cantonese, Standard Arabic and Odia) rather than all 646 codes
      OmniVoice lists; the rest are still reachable, just not advertised
    - `--omnivoice-onnx-repo` to override the HuggingFace repo for the ONNX graph
    - block-wise int4 quantization is hardcoded for now (clean audio at low step
      counts, e.g. `--omnivoice-steps 10`); reproduce with
      `script/quantize_omnivoice.py`
    - the ONNX model is used from a `--data-dir` if present there, otherwise
      downloaded into `--download-dir` (used as the HuggingFace cache)
    - install with the `omnivoice` optional dependencies. For Docker, this is a
      separate `rhasspy/wyoming-piper:omnivoice` image (amd64 only) so the
      default image doesn't grow a torch/transformers dependency.
- Require Python 3.10 or later (the `omnivoice` dependencies need it)
- Add `--local-files-only` to run the HuggingFace loader in offline mode
- Add `--web-server` for a web UI (runs alongside the Wyoming server) to manage
  custom and cloned voices. Custom Piper voices are managed across every
  `--data-dir`, not just `--download-dir` (where uploads still land). Missing
  dependencies and an unavailable port are reported at startup, before the
  backend loads its model.
- Fix voices added or removed while the server runs being ignored until the
  process restarted. The voice list was built once at startup, so a voice added
  through the web UI was never advertised, and requesting it silently fell back
  to the OmniVoice built-in speaker. Voices are now rescanned per `Describe` and
  when an unknown voice is requested.
- Fix custom voices being advertised under their `dataset` name instead of their
  file name, which made them impossible to synthesize when the two disagreed.
  The `dataset` name is still accepted as an alias, including as `--voice`.
- Fix a custom voice with missing or unreadable files (a leftover `.onnx` with no
  `.onnx.json`, for example) stopping the server from starting. It is now skipped
  with a warning; a broken `--voice` is still an error.

## 2.3.1

- Fix publishing

## 2.3.0

- Add `--sentence-silence` (seconds of silence after each sentence)

## 2.2.2

- Bump `piper-tts` to 1.4.1 (wheel fix)

## 2.2.1

- Fix `zeroconf` dependency
- Don't download `g2pW` model into Docker container

## 2.2.0

- Bump `piper-tts` to 1.4.0
- Add `zh` optional dependencies for new Chinese voices
- Add `zeroconf` optional dependencies

## 2.1.2

- Add `--data-dir /data` to Docker run script

## 2.1.1

- Fix issue with streaming

## 2.1.0

- Add `--zeroconf` option for discovery

## 2.0.0

- Use [piper1-gpl](https://github.com/OHF-Voice/piper1-gpl/) library instead of piper binary
- Use [sentence-stream](https://github.com/OHF-Voice/sentence-stream) library instead of internal code
- Add `--use-cuda` to enable GPU acceleration (requires `onnxruntime-gpu`)
- Ignore file sizes and hashes when downloading voices
- Default streaming to be on (remove `--streaming`) and add `--no-streaming` to disable
- Remove `--piper` and `--max-piper-procs` (no longer needed)
- Add Docker build here
- Add publish workflow
- Add alias `--noise-w-scale` for `--noise-w` to align with piper1-gpl

## 1.6.3

- Bump wyoming to 1.7.2 to fix error with event data

## 1.6.2

- Remove asterisks at the start of a line (markdown list)

## 1.6.1

- Split sentences on numbered lists and remove asterisks surrounding words

## 1.6.0

- Add support for streaming audio on sentence boundaries (`--streaming`)

## 1.5.4

- Merge downloaded voices.json on top of embedded
- Use "main" instead of "v1.0.0" in HF URL

## 1.5.3

- Migrate to pyproject.toml
- Update voices.json

## 1.5.0

- Send speakers in `info` message
- Update voices.json with new voices
- Add tests to CI

## 1.4.0

- Fix use of UTF-8 characters in URLs
- Try harder to avoid re-downloading files
- Update voices.json

## 1.3.3

- Initial release
