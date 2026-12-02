# trascrivi

**Local transcription of long recordings with speaker recognition, timestamps and a
clean PDF.** Built for 1–2 hour meetings, interviews and lectures, Italian by default
but any language Whisper supports works.

Everything runs on your machine: the audio is never uploaded anywhere. The network is
used only once, to download the models.

```
recording.m4a ──ffmpeg──▶ faster-whisper (words + timestamps)
                     └──▶ pyannote (who speaks when) ──▶ alignment ──▶ PDF / TXT / SRT / JSON
```

- Any audio/video format ffmpeg can read, decoded in memory (no temporary files).
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper) with word-level
  timestamps and voice activity detection.
- [pyannote.audio](https://github.com/pyannote/pyannote-audio) speaker diarization
  (3.x and 4.x supported); every word gets the speaker with the largest overlap.
- Paragraphs split on speaker change, long pauses, or excessive length (only at the
  end of a sentence).
- A4 PDF: title, metadata, speaking time per speaker, colour-coded
  `[hh:mm:ss] Speaker` paragraphs, footer with file name and page number.
- Optional TXT, SRT subtitles and JSON (with word-level data).
- **Cache:** results are stored in `<name>.trascrivi.json` next to the outputs, so
  renaming speakers or changing the layout takes seconds instead of re-running the
  models. Changing a transcription option invalidates only the affected stage.

## Prerequisites

### 1. ffmpeg

`apt install ffmpeg`, `brew install ffmpeg`, `winget install ffmpeg`, … (already
included in the Docker images).

### 2. Hugging Face token and model conditions (for speaker diarization)

The pyannote models are free but *gated*: you must accept their conditions once.

1. Create an account on [huggingface.co](https://huggingface.co).
2. Open each of these model pages while logged in:
   - <https://huggingface.co/pyannote/speaker-diarization-3.1>
   - <https://huggingface.co/pyannote/segmentation-3.0>
   - <https://huggingface.co/pyannote/speaker-diarization-community-1> (needed with
     pyannote 4.x, which the Docker images use: it loads part of the model from this
     repository even when the 3.1 pipeline is selected)

   At the **top of the model page**, above the model card, there is a box saying
   *"You need to agree to share your contact information to access this model"*.
   Fill in the fields (organisation / website / use case; anything truthful) and click
   **"Agree and access repository"**. Access is granted immediately.
3. Create an access token at <https://huggingface.co/settings/tokens>. A *Read* token
   works; for a *fine-grained* token enable "Read access to contents of all public
   gated repos you can access".
4. Make it available as an environment variable (or pass `--hf-token`):

   ```bash
   export HF_TOKEN=hf_xxxxxxxxxxxxxxxxx
   ```

If you choose another pipeline with `--diarization-model`, accept its conditions too.
Without a token you can still transcribe with `--no-diarize`.

The token is needed on every run with diarization, even once the models are cached,
because pyannote checks access to the gated repositories.

The Whisper models are public and need no token.

## Installation

### Docker (recommended)

Images are published on GHCR (`latest` for CPU, `latest-gpu` for NVIDIA GPUs).

```bash
docker pull ghcr.io/<owner>/trascrivi:latest
```

Run it from the folder that contains your recordings; it is mounted as `/data` and the
outputs are written there. The `trascrivi-models` volume keeps the downloaded models
(several GB) between runs.

```bash
docker run --rm --user "$(id -u):$(id -g)" \
  -v "$PWD:/data" -v trascrivi-models:/models -e HF_TOKEN \
  ghcr.io/<owner>/trascrivi:latest meeting.m4a --model large-v3-turbo
```

GPU (requires the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)):

```bash
docker run --rm --gpus all --user "$(id -u):$(id -g)" \
  -v "$PWD:/data" -v trascrivi-models:/models -e HF_TOKEN \
  ghcr.io/<owner>/trascrivi:latest-gpu meeting.m4a
```

Build locally with `docker build -t trascrivi .` or
`docker build -f Dockerfile.gpu -t trascrivi:gpu .`.

### pipx / pip

Python ≥ 3.11.

```bash
pipx install git+https://github.com/<owner>/trascrivi
```

On a machine **without an NVIDIA GPU**, install the much smaller CPU build of PyTorch:

```bash
pipx install git+https://github.com/<owner>/trascrivi \
  --pip-args="--extra-index-url https://download.pytorch.org/whl/cpu"
```

For GPU use, faster-whisper needs the CUDA 12 and cuDNN 9 libraries (see the
[faster-whisper GPU notes](https://github.com/SYSTRAN/faster-whisper#gpu)).

Development install:

```bash
python -m venv .venv && . .venv/bin/activate
pip install --extra-index-url https://download.pytorch.org/whl/cpu -e ".[dev]"
ruff check . && ruff format --check . && pytest
```

## Usage

```bash
trascrivi meeting.m4a
```

produces `meeting.pdf` (and the cache `meeting.trascrivi.json`) next to the input.

```bash
# two known speakers, named in order of first appearance, more output formats
trascrivi interview.mp4 --speakers 2 --names "Anna Rossi,Marco" --formats pdf,txt,srt,json

# rename the speakers afterwards: no model runs again, takes seconds
trascrivi interview.mp4 --speakers 2 --names "Marco,Anna Rossi" --formats pdf,txt,srt,json

# several files, outputs in one folder, models loaded once
trascrivi lessons/*.mp3 -o transcripts/ --model large-v3-turbo

# English recording, no diarization
trascrivi talk.webm --language en --no-diarize
```

### Options

| Option | Default | Description |
|---|---|---|
| `FILE ...` | | One or more audio/video files. |
| `--model` | `large-v3` | Whisper model (name or local path). On CPU prefer `large-v3-turbo`. |
| `--language` | `it` | Language code, or `auto` to detect it. |
| `--device` | `auto` | `auto`, `cpu` or `cuda`. Uses float16 on CUDA, int8 on CPU. |
| `--beam-size` | `5` | Beam search width. |
| `--prompt` | | Context for Whisper (`initial_prompt`): topic, names, acronyms. |
| `--prompt-file` | | Read the prompt from a UTF-8 text file. |
| `--hotwords` | | Words/phrases to favour (faster-whisper `hotwords`). |
| `--clean` | off | Denoise and normalise the audio given to Whisper (`highpass=f=80,lowpass=f=8000,afftdn=nf=-25,loudnorm`). Diarization still uses the original audio. |
| `--context` | off | `condition_on_previous_text`: more consistent style, but risk of repetition loops on long audio. |
| `--no-diarize` | | Skip speaker recognition. |
| `--speakers N` | | Exact number of speakers (improves diarization when known). |
| `--min-speakers` / `--max-speakers` | | Bounds on the number of speakers. |
| `--hf-token` | `$HF_TOKEN` | Hugging Face token for the gated pyannote models. |
| `--diarization-model` | `pyannote/speaker-diarization-3.1` | pyannote pipeline to use. |
| `--names "A,B"` | `Speaker 1, Speaker 2, …` | Speaker names in order of first appearance. |
| `--max-gap` | `3` | Pause (seconds) that starts a new paragraph. |
| `--title` | file name | Document title. |
| `-o`, `--output-dir` | input's folder | Where outputs and cache are written. |
| `--formats` | `pdf` | Comma-separated: `pdf,txt,srt,json`. |
| `--force` | | Ignore the cache and run all models again. |
| `-v`, `--verbose` | | Debug logging and full tracebacks. |

### Cache

`<name>.trascrivi.json` stores the recognised words and the diarization turns, each with
a hash of the options that produced it and of the input file (size and modification
time):

| You change… | What runs again |
|---|---|
| `--names`, `--title`, `--max-gap`, `--formats`, `-o` pointing at the same folder | nothing (outputs re-rendered) |
| `--model`, `--language`, `--beam-size`, `--prompt*`, `--hotwords`, `--clean`, `--context` | Whisper only |
| `--speakers`, `--min/max-speakers`, `--diarization-model`, enabling diarization | pyannote only |
| the input file | both |

`--device` is not part of the hash. `--force` ignores the cache. The cache contains
the full text of the transcript: treat it as confidential as the recording.

## Accuracy tips

- **Give context with `--prompt`.** One or two sentences in the target language with
  the topic and the correctly spelled names/acronyms work best, e.g.
  `--prompt "Riunione del consiglio di ACME S.p.A. con Giulia Bianchi e Marco Ferri su NIS2 e SLA."`
  Keep it short and natural: it influences the first window most.
- **`--hotwords`** for a handful of rare terms that keep being misrecognised.
- **Tell pyannote how many people speak** (`--speakers 3`) when you know it; otherwise
  bound it with `--min-speakers`/`--max-speakers`. This is the single most effective
  fix for merged or split speakers.
- **`--clean`** helps with background noise, hum or very quiet speakers. On clean
  studio audio it brings nothing; try both on a short excerpt.
- **Keep `--context` off** for long recordings: conditioning on previous text can make
  Whisper loop on a phrase for minutes. Turn it on only if the style/punctuation is
  inconsistent on clean audio.
- **Use the largest model you can afford:** `large-v3` is the most accurate;
  `large-v3-turbo` is several times faster with a small loss, the best trade-off on CPU.
- **Test on an excerpt first** (see below) and iterate on the options: thanks to the
  cache, every option that does not touch the models is free.
- Overlapping speech is attributed to the dominant speaker of each word; very short
  interjections ("sì", "ok") may end up in the neighbouring speaker's paragraph.

## Indicative processing times

90 minutes of audio, `--beam-size 5`, diarization enabled. Real numbers depend
heavily on hardware, audio and number of speakers: treat these as orders of magnitude.

| Hardware | Model | Transcription | Diarization | Total |
|---|---|---|---|---|
| NVIDIA RTX 3060–4090 (CUDA, float16) | `large-v3` | 5–12 min | 1–3 min | ~6–15 min |
| NVIDIA RTX 3060–4090 (CUDA, float16) | `large-v3-turbo` | 2–5 min | 1–3 min | ~3–8 min |
| 8-core desktop CPU (int8) | `large-v3-turbo` | 25–50 min | 10–25 min | ~35–75 min |
| 8-core desktop CPU (int8) | `large-v3` | 70–150 min | 10–25 min | ~1.5–3 h |
| Apple Silicon (CPU, int8) | `large-v3-turbo` | 25–45 min | 10–20 min | ~35–65 min |

The first run also downloads the models (~3 GB for `large-v3`, ~1.6 GB for
`large-v3-turbo`, ~30 MB for pyannote).

## Trying it on an excerpt

```bash
ffmpeg -ss 00:10:00 -t 300 -i full-recording.m4a -vn -c:a aac excerpt.m4a
trascrivi excerpt.m4a --formats pdf,txt --model large-v3-turbo
```

## License

[MIT](LICENSE)
