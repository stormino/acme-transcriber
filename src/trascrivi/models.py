"""Plain data types shared by every stage of the pipeline.

They have no heavy dependencies so that the pure logic (alignment, layout,
exporters) can be tested without torch, faster-whisper or pyannote.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime


@dataclass(slots=True)
class Word:
    """A recognised word.

    ``text`` keeps Whisper's raw spelling, including the leading space that marks
    the beginning of a new word: joining with ``""`` therefore restores the
    original spacing (e.g. Italian elisions such as ``l'acqua``).
    """

    start: float
    end: float
    text: str
    speaker: int | None = None


@dataclass(slots=True, frozen=True)
class Turn:
    """A speaker turn as produced by the diarization pipeline (raw label)."""

    start: float
    end: float
    speaker: str


@dataclass(slots=True)
class Paragraph:
    speaker: int | None
    words: list[Word]

    @property
    def start(self) -> float:
        return self.words[0].start

    @property
    def end(self) -> float:
        return self.words[-1].end

    @property
    def text(self) -> str:
        return join_words(self.words)


@dataclass(slots=True, frozen=True)
class SpeakerStat:
    speaker: int | None
    seconds: float
    words: int
    share: float  # 0..1 of the total speaking time


@dataclass(slots=True)
class Document:
    """Everything an exporter needs to render a transcript."""

    title: str
    source: str
    duration: float
    language: str | None
    model: str
    words: list[Word]
    paragraphs: list[Paragraph]
    speaker_names: Sequence[str] = ()
    diarized: bool = True
    created: datetime = field(default_factory=lambda: datetime.now().astimezone())

    def speaker_label(self, speaker: int | None) -> str | None:
        """Display name of a speaker id, ``None`` when diarization is off/unknown."""
        if speaker is None or not self.diarized:
            return None
        if 0 <= speaker < len(self.speaker_names):
            return self.speaker_names[speaker]
        return default_speaker_name(speaker)

    @property
    def speaker_ids(self) -> list[int]:
        return sorted({w.speaker for w in self.words if w.speaker is not None})


def default_speaker_name(speaker: int) -> str:
    return f"Speaker {speaker + 1}"


def resolve_speaker_names(count: int, names: Sequence[str] = ()) -> list[str]:
    """Names for ``count`` speakers: user-provided ones first, defaults for the rest."""
    return [
        names[i] if i < len(names) and names[i] else default_speaker_name(i) for i in range(count)
    ]


def join_words(words: Iterable[Word]) -> str:
    return " ".join("".join(w.text for w in words).split())
