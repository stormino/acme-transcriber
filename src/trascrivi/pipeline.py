"""Per-file orchestration: decode → ASR → diarization → alignment → layout → export.

Model loading is delegated to an :class:`Engines` object so that tests can plug
in fakes and so models are loaded once and reused across input files.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from trascrivi.alignment import assign_speakers
from trascrivi.asr import CPU_SUGGESTED_MODEL, DEFAULT_MODEL, AsrOptions
from trascrivi.cache import (
    AsrResult,
    CacheEntry,
    DiarizationResult,
    cache_path_for,
    file_fingerprint,
    load_cache,
    options_hash,
    save_cache,
)
from trascrivi.diarization import DiarizationOptions
from trascrivi.layout import DEFAULT_MAX_GAP, build_paragraphs
from trascrivi.models import Document, Turn, Word, resolve_speaker_names

if TYPE_CHECKING:
    import numpy as np

log = logging.getLogger(__name__)


@dataclass(slots=True)
class Config:
    asr: AsrOptions = field(default_factory=AsrOptions)
    diarization: DiarizationOptions | None = field(default_factory=DiarizationOptions)
    clean: bool = False
    device: str = "auto"
    hf_token: str | None = None
    names: Sequence[str] = ()
    max_gap: float = DEFAULT_MAX_GAP
    title: str | None = None
    output_dir: Path | None = None
    formats: Sequence[str] = ("pdf",)
    force: bool = False


class Engines(Protocol):
    def transcribe(self, audio: np.ndarray) -> tuple[list[Word], str]: ...
    def diarize(self, audio: np.ndarray) -> list[Turn]: ...


class LocalEngines:
    """Real engines: faster-whisper and pyannote, loaded on first use."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self._device: str | None = None
        self._whisper: Any = None
        self._pipeline: Any = None

    @property
    def device(self) -> str:
        if self._device is None:
            from trascrivi.asr import resolve_device

            self._device = resolve_device(self.cfg.device)
            log.info("Device: %s", self._device)
            if self._device == "cpu" and self.cfg.asr.model == DEFAULT_MODEL:
                log.info(
                    "Tip: on CPU '--model %s' is several times faster than %s "
                    "with similar accuracy.",
                    CPU_SUGGESTED_MODEL,
                    DEFAULT_MODEL,
                )
        return self._device

    def transcribe(self, audio: np.ndarray) -> tuple[list[Word], str]:
        from trascrivi import asr

        if self._whisper is None:
            self._whisper = asr.load_model(self.cfg.asr.model, self.device)
        return asr.transcribe(self._whisper, audio, self.cfg.asr)

    def diarize(self, audio: np.ndarray) -> list[Turn]:
        from trascrivi import diarization

        assert self.cfg.diarization is not None
        if self._pipeline is None:
            self._pipeline = diarization.load_pipeline(
                self.cfg.diarization.model, self.cfg.hf_token, self.device
            )
        return diarization.diarize(self._pipeline, audio, self.cfg.diarization)


def _default_decode(path: Path, filters: str | None = None) -> np.ndarray:
    from trascrivi.audio import decode

    return decode(path, filters=filters)


def output_dir_for(path: Path, cfg: Config) -> Path:
    return cfg.output_dir if cfg.output_dir is not None else path.parent


def stage_hashes(path: Path, cfg: Config) -> tuple[str, str | None]:
    """Hash of everything that affects the ASR / diarization output for ``path``."""
    fingerprint = file_fingerprint(path)
    asr_hash = options_hash({"input": fingerprint, "asr": cfg.asr.cache_key(), "clean": cfg.clean})
    diar_hash = (
        options_hash({"input": fingerprint, "diarization": cfg.diarization.cache_key()})
        if cfg.diarization
        else None
    )
    return asr_hash, diar_hash


def process_file(
    path: Path,
    cfg: Config,
    engines: Engines,
    decode: Callable[..., np.ndarray] = _default_decode,
) -> list[Path]:
    from trascrivi.audio import CLEAN_FILTER, duration_of
    from trascrivi.exporters import get_writer

    out_dir = output_dir_for(path, cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_path_for(out_dir, path.stem)
    asr_hash, diar_hash = stage_hashes(path, cfg)
    entry = CacheEntry() if cfg.force else load_cache(cache_path)

    original: np.ndarray | None = None  # unfiltered audio, reused by diarization

    # --- speech recognition -------------------------------------------------
    if entry.asr is not None and entry.asr.hash == asr_hash:
        log.info("Using cached transcription (%d words)", len(entry.asr.words))
    else:
        log.info("Decoding audio%s", " (with --clean filters for Whisper)" if cfg.clean else "")
        audio = decode(path, filters=CLEAN_FILTER if cfg.clean else None)
        log.info("Audio duration: %.1f min", duration_of(audio) / 60)
        words, language = engines.transcribe(audio)
        entry.asr = AsrResult(asr_hash, language, duration_of(audio), words)
        if not cfg.clean:
            original = audio
        del audio
        save_cache(cache_path, entry, path.name)

    # --- diarization ----------------------------------------------------------
    turns: list[Turn] = []
    if cfg.diarization is not None:
        if entry.diarization is not None and entry.diarization.hash == diar_hash:
            log.info("Using cached diarization (%d turns)", len(entry.diarization.turns))
        else:
            if original is None:
                log.info("Decoding audio for diarization")
                original = decode(path, filters=None)
            assert diar_hash is not None
            entry.diarization = DiarizationResult(diar_hash, engines.diarize(original))
            save_cache(cache_path, entry, path.name)
        turns = entry.diarization.turns
    del original

    # --- alignment, layout, export -------------------------------------------
    words = assign_speakers(entry.asr.words, turns) if cfg.diarization else entry.asr.words
    speaker_count = 1 + max((w.speaker for w in words if w.speaker is not None), default=-1)
    if cfg.diarization and len(cfg.names) > speaker_count:
        log.warning(
            "%d names given but only %d speakers found: extra names ignored",
            len(cfg.names),
            speaker_count,
        )
    doc = Document(
        title=cfg.title or path.stem,
        source=path.name,
        duration=entry.asr.duration,
        language=entry.asr.language,
        model=cfg.asr.model,
        words=words,
        paragraphs=build_paragraphs(words, max_gap=cfg.max_gap),
        speaker_names=resolve_speaker_names(speaker_count, cfg.names),
        diarized=cfg.diarization is not None,
    )
    written = []
    for fmt in cfg.formats:
        target = out_dir / f"{path.stem}.{fmt}"
        get_writer(fmt)(doc, target)
        log.info("Wrote %s", target)
        written.append(target)
    return written
