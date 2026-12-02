"""SubRip subtitles: short cues built from words, never spanning two speakers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from trascrivi.models import Document, Word, join_words
from trascrivi.timefmt import format_srt

MAX_CUE_CHARS = 84  # two lines of ~42 characters
MAX_CUE_SECONDS = 6.0
MAX_CUE_GAP = 1.5


@dataclass(slots=True)
class Cue:
    start: float
    end: float
    speaker: int | None
    text: str


def build_cues(
    words: Sequence[Word],
    max_chars: int = MAX_CUE_CHARS,
    max_seconds: float = MAX_CUE_SECONDS,
    max_gap: float = MAX_CUE_GAP,
) -> list[Cue]:
    cues: list[Cue] = []
    current: list[Word] = []

    def flush() -> None:
        if current:
            cues.append(
                Cue(current[0].start, current[-1].end, current[0].speaker, join_words(current))
            )
            current.clear()

    for w in words:
        if current:
            text_len = len(join_words([*current, w]))
            if (
                w.speaker != current[0].speaker
                or w.start - current[-1].end > max_gap
                or w.end - current[0].start > max_seconds
                or text_len > max_chars
            ):
                flush()
        current.append(w)
    flush()
    return cues


def render_srt(doc: Document) -> str:
    blocks = []
    for i, cue in enumerate(build_cues(doc.words), start=1):
        name = doc.speaker_label(cue.speaker)
        text = f"[{name}] {cue.text}" if name else cue.text
        blocks.append(f"{i}\n{format_srt(cue.start)} --> {format_srt(cue.end)}\n{text}\n")
    return "\n".join(blocks)


def write_srt(doc: Document, path: Path) -> None:
    path.write_text(render_srt(doc), encoding="utf-8")
