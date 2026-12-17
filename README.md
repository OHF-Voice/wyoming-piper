# Wyoming Piper

[Wyoming protocol](https://github.com/OHF-Voice/wyoming) server for the [Piper](https://github.com/OHF-Voice/piper1-gpl) text to speech system.

## Home Assistant Add-on

[![Show add-on](https://my.home-assistant.io/badges/supervisor_addon.svg)](https://my.home-assistant.io/redirect/supervisor_addon/?addon=core_piper)

[Source](https://github.com/home-assistant/addons/tree/master/piper)

## Local Install

Requires Python 3.10 or later.

Clone the repository and set up Python virtual environment:

``` sh
git clone https://github.com/OHF-Voice/wyoming-piper.git
cd wyoming-piper
script/setup
```

Run a Wyoming server that Home Assistant can connect to:

``` sh
script/run --voice en_US-lessac-medium --uri 'tcp://0.0.0.0:10200' --data-dir /data --download-dir /data 
```

For a demo web server, make sure to install the `http` dependencies first:

``` sh
script/setup --http
```

Then run in a separate terminal:

``` sh
script/run_http --uri 'tcp://localhost:10200'
```

and visit http://localhost:5000 to test.

## Optional phonemizers

Most voices are phonemized with espeak-ng, which is built in. Three languages
need an extra:

| Language | Extra  | Provides                    |
| -------- | ------ | --------------------------- |
| Chinese  | `zh`   | g2pW (`pinyin` voices only) |
| Japanese | `ja`   | OpenJTalk                   |
| Thai     | `th`   | TLTK                        |

``` sh
script/setup --ja --th        # or: pip install '.[ja,th]'
```

Voices that need a missing extra are **not advertised**, since a client would
otherwise offer them and every request would answer with silence. They reappear
once the extra is installed — no restart is needed for the voice list itself,
which is rebuilt on each `Describe`, but the phonemizer has to be importable by
the running process. Passing one as `--voice` is an error at startup.

Chinese is the exception: `zh_CN-huayan-medium` and `zh_CN-huayan-x_low` are
espeak voices and work without the `zh` extra, so catalog voices for `zh` are
always advertised. A *custom* Chinese voice is filtered correctly, because its
config records `phoneme_type`.

## OmniVoice backend (experimental)

An alternative [OmniVoice](https://github.com/k2-fsa/OmniVoice) backend is
available, running a block-wise int4 ONNX export under `onnxruntime`. Install the
extra dependencies and select it with `--backend omnivoice`:

``` sh
script/setup --omnivoice
script/run --backend omnivoice \
    --uri 'tcp://0.0.0.0:10200' --data-dir /data --download-dir /data \
    --omnivoice-ref-dir /data/omnivoice_voices --omnivoice-steps 32
```

Installing with pip takes two steps, because the `omnivoice` package requires
gradio, librosa, webdataset and tensorboardx for its demo and training paths,
which this backend never imports. Skipping them drops 42 packages and ~600 MB:

``` sh
pip install 'wyoming-piper[omnivoice-deps]'
pip install --no-deps omnivoice
```

The `omnivoice` extra installs both in one step instead, at that extra ~600 MB.

**Voices.** Point `--omnivoice-ref-dir` at a directory of voices organized as
`<language>/<voice_name>/`, for example:

```
omnivoice_voices/
  en_US/
    lessac/{ref.wav, ref.txt}
    ryan/{ref.wav, ref.txt}
    narrator/{instruct.txt}
  de_DE/
    thorsten/{ref.wav, ref.txt}
```

Each voice directory is one of two kinds:

- **Cloning** — `ref.wav` + `ref.txt` (the transcript of the recording); the
  voice is cloned from the reference audio.
- **Voice design** — `instruct.txt`; its text is a style instruction (e.g.
  `male, deep, slow`) describing the voice to generate, with no reference audio.
  See [voice design](https://github.com/k2-fsa/OmniVoice/blob/master/docs/voice-design.md) for valid attributes.
  Only used when the directory has no `ref.wav`/`ref.txt`.

A `default` voice is also advertised; requesting it (or an empty/unknown voice
name) uses OmniVoice's built-in speaker for the requested language.

OmniVoice lists 646 language codes, most of them ISO 639-3 only. Advertising all
of them buries the usable ones in Home Assistant's language picker, so `default`
is advertised for the ~128 that have an ISO 639-1 (two-letter) tag, plus
Cantonese, Standard Arabic and Odia. This limits only what is *advertised* —
`--omnivoice-language` and a per-request language still accept any code
OmniVoice knows, so the rest stay reachable.

On first use, each reference is encoded and cached next to `ref.wav` as
`ref.rvq` (regenerated whenever `ref.wav` is newer), so the reference isn't
re-encoded on every request.

The model is a block-wise int4 ONNX graph (see `script/quantize_omnivoice.py` to
reproduce it). If `omnivoice.int4.onnx` (and its `.data`) are found in a
`--data-dir`, that copy is used; otherwise it is downloaded into `--download-dir`
(used as the HuggingFace cache) from the repo set by `--omnivoice-onnx-repo`. Use
`--local-files-only` to run fully offline once the model is cached, and
`--omnivoice-steps` to trade quality for speed — int4 stays clean down to ~10
steps. OmniVoice is compute-heavy and best suited to a desktop/server CPU rather
than low-power devices.

## Voice management web UI

A small Flask web UI can run alongside the Wyoming server to manage custom
voices. It is designed to work as a Home Assistant add-on behind ingress.
Install the extra dependency and enable it with `--web-server`:

``` sh
script/setup --web
script/run --voice en_US-lessac-medium \
    --uri 'tcp://0.0.0.0:10200' --data-dir /data --download-dir /data \
    --web-server --web-server-port 5000
```

Then visit http://localhost:5000. The page has three sections:

- **Piper** — upload and delete custom voices (a `<voice>.onnx` model plus its
  `<voice>.onnx.json` config). Uploads are saved to `--upload-dir`, which
  defaults to `--download-dir`. Some metadata (dataset, language, quality,
  sample rate) is read from each config file.
- **Pronunciation** — edit the lexicons in `--lexicon-dir` (see
  [Pronunciation lexicons](#pronunciation-lexicons)) and look up the phonemes
  espeak-ng produces for a word.
- **OmniVoice** — upload cloned voices (a reference WAV plus its required
  transcript) into `--omnivoice-ref-dir/<language>/<voice_name>/`, and delete a
  cloned voice's whole directory.

Each section shows a warning when its backend is not the one the server was
started with (via `--backend`), but the UI keeps working. The server picks up
added and removed voices on its own — no restart — but Home Assistant caches the
voice list, so **reload the Piper integration** for a new voice to appear in it.

`--web-server-host` / `--web-server-port` set the bind address (default
`127.0.0.1:5000`). The UI has no authentication and can upload and delete files
under `--upload-dir` / `--omnivoice-ref-dir` (and delete voices in any
`--data-dir`), so only bind it to an address reachable from a network you trust.

Uploaded voices exist nowhere else, while downloaded catalog voices can always
be fetched again. To back up only the former, give uploads a directory of their
own:

``` sh
script/run --voice en_US-lessac-medium \
    --uri 'tcp://0.0.0.0:10200' \
    --data-dir /data/downloads \
    --download-dir /data/downloads --upload-dir /data \
    --web-server
```

An upload directory that is not already a `--data-dir` is searched before all
of them, so a custom voice that reuses a catalog name wins over the downloaded
copy. List it with `--data-dir` yourself to put it somewhere else in the order.

`--download-dir` also holds `voices.json` and the HuggingFace cache (OmniVoice
weights), all of which can be downloaded again, so the whole directory can be
left out of backups.

When the bind address has to be routable — behind a proxy on another host, as
with Home Assistant ingress — `--web-server-allow` narrows it back down. It
takes an IP address or CIDR range, may be repeated, and answers everything else
with a 403:

``` sh
script/run --voice en_US-lessac-medium \
    --uri 'tcp://0.0.0.0:10200' --data-dir /data --download-dir /data \
    --web-server --web-server-host 0.0.0.0 \
    --web-server-allow 172.30.32.2   # the Home Assistant ingress proxy
```

The check uses the peer address of the connection, never `X-Forwarded-For` or a
similar header, since a client sets those itself. It runs outside every other
layer, so a rejected peer never reaches routing or an upload. Without the
option, any address that can connect is served, as before.

## Pronunciation lexicons

espeak-ng, which turns text into phonemes for most voices, gets some words
wrong: loanwords, names, the stress of a compound. `[[ raw phonemes ]]` in the
text fixes a single request. A lexicon fixes a word for good, for every voice
of a language:

``` sh
script/run --voice de_DE-thorsten-medium \
    --uri 'tcp://0.0.0.0:10200' --data-dir /data --download-dir /data \
    --lexicon-dir /data/lexicons
```

Each `--lexicon-dir/<language>.txt` is named after an espeak-ng voice, as found
under `espeak.voice` in a voice's config: `de.txt` applies to every `de` voice,
`en.txt` to `en-us` and `en-gb` voices alike, and `en-us.txt` to `en-us` voices
only (before `en.txt`, when both exist). One entry per line:

```
# comment
Kastanien = kastˈaːnɪʲən
HA > Home Assistant
```

- `word = phonemes` says the word as `[[ phonemes ]]`, in espeak-ng IPA. The
  web UI shows what espeak-ng makes of a word, which is usually close: fix the
  stress mark or the one wrong sound.
- `word > text` says other text instead, which is then phonemized as usual.

Words match whole and regardless of case, and an entry may span several words.
The longest entry wins, the text an entry puts in is not matched again, and text
already inside `[[ ]]` is left alone. Lexicons apply only to voices phonemized by
espeak-ng. Files are read again when they change, so an edit applies from the
next sentence on, without a restart.

## Docker Image

``` sh
docker run -it \
    -p 10200:10200 \
    -v /path/to/local/data:/data \
    rhasspy/wyoming-piper \
    --voice en_US-lessac-medium
```

OmniVoice ships as a separate `omnivoice` tag, because it pulls in torch and
transformers. It is built for `linux/amd64` only — OmniVoice needs a
desktop/server CPU:

``` sh
docker run -it \
    -p 10200:10200 \
    -v /path/to/local/data:/data \
    rhasspy/wyoming-piper:omnivoice \
    --backend omnivoice \
    --omnivoice-ref-dir /data/cloned-voices \
    --omnivoice-steps 10  # higher = better quality but slower
```

The voice management web UI is **off by default**. It has no authentication, so
only enable it on a network you trust, and add `--web-server-allow` to limit it
to the clients that should reach it:

``` sh
docker run -it \
    -p 10200:10200 -p 5000:5000 \
    -v /path/to/local/data:/data \
    rhasspy/wyoming-piper \
    --voice en_US-lessac-medium \
    --web-server --web-server-host 0.0.0.0
```

### NVIDIA GPU image

Build the local GPU image with:

``` sh
docker build -f Dockerfile.gpu -t wyoming-piper:gpu .
```

The image contains CUDA-enabled PyTorch and ONNX Runtime, includes OmniVoice,
and enables `--use-cuda` automatically. Run Piper with the NVIDIA Container
Toolkit and a persistent data directory:

``` sh
docker run --rm -it \
    --gpus all \
    -p 10200:10200 \
    -v /path/to/local/data:/data \
    wyoming-piper:gpu \
    --voice en_US-lessac-medium
```

Set `WYOMING_PIPER_ARGS` to a shell-style argument string when Docker Compose
environment variables are more convenient than `command`. For example:

``` yaml
services:
  piper:
    build:
      context: .
      dockerfile: Dockerfile.gpu
    gpus: all
    ports:
      - "10200:10200"
    volumes:
      - ./data:/data
    environment:
      WYOMING_PIPER_ARGS: >-
        --voice en_US-lessac-medium
```

To run OmniVoice instead, replace the environment value with:

``` yaml
      WYOMING_PIPER_ARGS: >-
        --backend omnivoice
        --omnivoice-ref-dir /data/cloned-voices
        --omnivoice-steps 10
```

The host must have an NVIDIA driver and the NVIDIA Container Toolkit. The GPU
image is currently `linux/amd64` only because its PyTorch base image is amd64.

### Container health check

The image has a health check that asks the server for its info over the Wyoming
protocol, so `docker ps` reports `unhealthy` if the server stops answering. It
assumes the default `tcp://0.0.0.0:10200`; if you override `--uri`, override the
check to match:

``` sh
docker run -it \
    -p 10300:10300 \
    -v /path/to/local/data:/data \
    --health-cmd '/usr/src/.venv/bin/python3 -m wyoming_piper.health_check --uri tcp://127.0.0.1:10300' \
    rhasspy/wyoming-piper \
    --uri tcp://0.0.0.0:10300 \
    --voice en_US-lessac-medium
```

Loading the backend can take minutes on first run, since the model has to be
downloaded before the server starts listening. The check's start period allows
for that, so the container reports `starting` rather than `unhealthy` until then.

[Source](https://github.com/rhasspy/wyoming-addons/tree/master/piper)
