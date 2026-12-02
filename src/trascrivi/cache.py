"""Transcription cache stored next to the outputs (``<stem>.trascrivi.json``).

ASR and diarization results are cached independently, each with a hash of the
options that produced it plus a fingerprint of the input file. Changing e.g.
``--prompt`` re-runs only Whisper, ``--speakers`` only pyannote, while
presentation options (``--names``, ``--max-gap``, ``--title``, ``--formats``)
reuse both and only re-render the outputs. Speaker ids per word are derived
deterministically from the cached turns.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from trascrivi.models import Turn, Word

log = logging.getLogger(__name__)

CACHE_VERSION = 1
CACHE_SUFFIX = ".trascrivi.json"


def cache_path_for(output_dir: Path, stem: str) -> Path:
    return output_dir / f"{stem}{CACHE_SUFFIX}"


def file_fingerprint(path: Path) -> dict[str, Any]:
    st = path.stat()
    return {"size": st.st_size, "mtime_ns": st.st_mtime_ns}


def options_hash(options: Mapping[str, Any]) -> str:
    payload = json.dumps(options, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


@dataclass(slots=True)
class AsrResult:
    hash: str
    language: str | None
    duration: float
    words: list[Word]


@dataclass(slots=True)
class DiarizationResult:
    hash: str
    turns: list[Turn]


@dataclass(slots=True)
class CacheEntry:
    asr: AsrResult | None = None
    diarization: DiarizationResult | None = None


def load_cache(path: Path) -> CacheEntry:
    """Read the cache; a missing, unreadable or outdated file yields an empty entry."""
    if not path.is_file():
        return CacheEntry()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("version") != CACHE_VERSION:
            log.info("Ignoring cache %s (format version %s)", path.name, data.get("version"))
            return CacheEntry()
        entry = CacheEntry()
        if asr := data.get("asr"):
            entry.asr = AsrResult(
                hash=asr["hash"],
                language=asr.get("language"),
                duration=float(asr["duration"]),
                words=[Word(float(s), float(e), str(t)) for s, e, t in asr["words"]],
            )
        if dia := data.get("diarization"):
            entry.diarization = DiarizationResult(
                hash=dia["hash"],
                turns=[Turn(float(s), float(e), str(lab)) for s, e, lab in dia["turns"]],
            )
        return entry
    except (OSError, ValueError, KeyError, TypeError) as exc:
        log.warning("Ignoring unreadable cache %s: %s", path, exc)
        return CacheEntry()


def save_cache(path: Path, entry: CacheEntry, source: str) -> None:
    data: dict[str, Any] = {"version": CACHE_VERSION, "source": source}
    if entry.asr:
        data["asr"] = {
            "hash": entry.asr.hash,
            "language": entry.asr.language,
            "duration": entry.asr.duration,
            "words": [[round(w.start, 3), round(w.end, 3), w.text] for w in entry.asr.words],
        }
    if entry.diarization:
        data["diarization"] = {
            "hash": entry.diarization.hash,
            "turns": [
                [round(t.start, 3), round(t.end, 3), t.speaker] for t in entry.diarization.turns
            ],
        }
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, path)  # atomic: never leave a half-written cache behind
