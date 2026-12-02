"""Group words into readable paragraphs and compute per-speaker statistics."""

from __future__ import annotations

from collections.abc import Sequence

from trascrivi.models import Paragraph, SpeakerStat, Word

DEFAULT_MAX_GAP = 3.0
DEFAULT_MAX_CHARS = 1200

_SENTENCE_END = (".", "?", "!", "…")
_TRAILING_CLOSERS = "\"'»\u201d\u2019)]"


def ends_sentence(word: Word) -> bool:
    return word.text.strip().rstrip(_TRAILING_CLOSERS).endswith(_SENTENCE_END)


def build_paragraphs(
    words: Sequence[Word],
    max_gap: float = DEFAULT_MAX_GAP,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> list[Paragraph]:
    """Split ``words`` into paragraphs.

    A new paragraph starts when the speaker changes, when the silence between two
    words exceeds ``max_gap`` seconds, or when the current paragraph is longer than
    ``max_chars`` characters *and* the previous word closed a sentence (a long
    monologue is never cut mid-sentence).
    """
    paragraphs: list[Paragraph] = []
    current: list[Word] = []
    length = 0
    for word in words:
        if current:
            prev = current[-1]
            if (
                word.speaker != prev.speaker
                or word.start - prev.end > max_gap
                or (length >= max_chars and ends_sentence(prev))
            ):
                paragraphs.append(Paragraph(current[0].speaker, current))
                current, length = [], 0
        current.append(word)
        length += len(word.text)
    if current:
        paragraphs.append(Paragraph(current[0].speaker, current))
    return paragraphs


def speaker_stats(paragraphs: Sequence[Paragraph]) -> list[SpeakerStat]:
    """Speaking time (sum of paragraph spans) and word count per speaker.

    Sorted by speaking time, longest first.
    """
    seconds: dict[int | None, float] = {}
    counts: dict[int | None, int] = {}
    for p in paragraphs:
        seconds[p.speaker] = seconds.get(p.speaker, 0.0) + max(0.0, p.end - p.start)
        counts[p.speaker] = counts.get(p.speaker, 0) + len(p.words)
    total = sum(seconds.values())
    stats = [
        SpeakerStat(spk, secs, counts[spk], secs / total if total else 0.0)
        for spk, secs in seconds.items()
    ]
    stats.sort(key=lambda s: (-s.seconds, -1 if s.speaker is None else s.speaker))
    return stats
