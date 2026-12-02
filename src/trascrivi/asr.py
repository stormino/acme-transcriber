"""Speech recognition with faster-whisper (imported lazily)."""

from __future__ import annotations

import logging
import os
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

from trascrivi.audio import SAMPLE_RATE
from trascrivi.models import Word
from trascrivi.progress import ProgressLogger

if TYPE_CHECKING:
    import numpy as np

log = logging.getLogger(__name__)

DEFAULT_MODEL = "large-v3"
CPU_SUGGESTED_MODEL = "large-v3-turbo"


@dataclass(frozen=True, slots=True)
class AsrOptions:
    model: str = DEFAULT_MODEL
    language: str | None = "it"  # None = auto-detect
    beam_size: int = 5
    initial_prompt: str | None = None
    hotwords: str | None = None
    condition_on_previous_text: bool = False
    vad_filter: bool = True

    def cache_key(self) -> dict[str, Any]:
        return asdict(self)


def resolve_device(device: str) -> str:
    """``auto`` → ``cuda`` when CTranslate2 sees a GPU, else ``cpu``."""
    if device != "auto":
        return device
    try:
        import ctranslate2

        return "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
    except Exception:  # pragma: no cover - depends on the local CUDA setup
        return "cpu"


def compute_type_for(device: str) -> str:
    return "float16" if device == "cuda" else "int8"


def _cpu_threads() -> int:
    try:
        return len(os.sched_getaffinity(0))  # honours container CPU pinning
    except AttributeError:  # macOS / Windows
        return os.cpu_count() or 0


def load_model(name: str, device: str) -> Any:
    from faster_whisper import WhisperModel

    compute_type = compute_type_for(device)
    log.info("Loading Whisper model '%s' on %s (%s)", name, device, compute_type)
    return WhisperModel(
        name,
        device=device,
        compute_type=compute_type,
        cpu_threads=_cpu_threads() if device == "cpu" else 0,
    )


def transcribe(model: Any, audio: np.ndarray, opts: AsrOptions) -> tuple[list[Word], str]:
    """Run Whisper with word timestamps; returns the words and the language used."""
    segments, info = model.transcribe(
        audio,
        language=opts.language,
        beam_size=opts.beam_size,
        word_timestamps=True,
        vad_filter=opts.vad_filter,
        initial_prompt=opts.initial_prompt,
        hotwords=opts.hotwords,
        condition_on_previous_text=opts.condition_on_previous_text,
    )
    if opts.language is None:
        log.info("Detected language: %s (p=%.2f)", info.language, info.language_probability or 0.0)
    total = info.duration or len(audio) / SAMPLE_RATE
    progress = ProgressLogger("Transcription", total)
    words: list[Word] = []
    for segment in segments:  # lazy generator: decoding happens here
        for w in segment.words or ():
            words.append(Word(float(w.start), float(w.end), w.word))
        progress.update(segment.end)
    elapsed = progress.finish()
    log.info("Transcription done: %d words in %.0fs", len(words), elapsed)
    return words, info.language
