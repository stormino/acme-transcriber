"""Assign a speaker to every word from the diarization turns.

For each word we pick the turn with the largest temporal overlap; when no turn
overlaps, the nearest one wins. Turns are indexed once (sorted starts plus a
running maximum of ends), so each lookup is ``O(log n + k)`` where ``k`` is the
number of turns actually overlapping the word, instead of ``O(n)``.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Sequence

from trascrivi.models import Turn, Word


class TurnIndex:
    def __init__(self, turns: Sequence[Turn]) -> None:
        self.turns = sorted(turns, key=lambda t: (t.start, t.end))
        self.starts = [t.start for t in self.turns]
        # prefix_max[i] = index of the turn with the latest end among turns[0..i]
        self.prefix_max: list[int] = []
        best = -1
        for i, t in enumerate(self.turns):
            if best < 0 or t.end > self.turns[best].end:
                best = i
            self.prefix_max.append(best)

    def _max_end(self, i: int) -> float:
        return self.turns[self.prefix_max[i]].end

    def best_label(self, start: float, end: float) -> str | None:
        if not self.turns:
            return None
        end = max(end, start)
        hi = bisect_left(self.starts, end)  # turns[:hi] start before the word ends

        best_label: str | None = None
        best_overlap = 0.0
        j = hi - 1
        # Walk back while some earlier turn may still reach into the word.
        while j >= 0 and self._max_end(j) > start:
            t = self.turns[j]
            overlap = min(end, t.end) - max(start, t.start)
            if overlap > best_overlap:
                best_overlap, best_label = overlap, t.speaker
            j -= 1
        if best_label is not None:
            return best_label

        # Zero-length word inside a turn (start == end).
        if hi < len(self.turns) and self.turns[hi].start <= start < self.turns[hi].end:
            return self.turns[hi].speaker
        if hi > 0:
            prev = self.turns[self.prefix_max[hi - 1]]
            if prev.start <= start < prev.end:
                return prev.speaker

        # No overlap: nearest turn, either ending before or starting after the word.
        candidates: list[tuple[float, str]] = []
        if hi > 0:
            prev = self.turns[self.prefix_max[hi - 1]]
            candidates.append((max(0.0, start - prev.end), prev.speaker))
        if hi < len(self.turns):
            nxt = self.turns[hi]
            candidates.append((max(0.0, nxt.start - end), nxt.speaker))
        return min(candidates, key=lambda c: c[0])[1]


def assign_speakers(words: Sequence[Word], turns: Sequence[Turn]) -> list[Word]:
    """Return copies of ``words`` with integer speaker ids.

    Ids are assigned in order of first appearance in the transcript (0, 1, …), so
    ``--names "A,B"`` maps to "whoever speaks first", "whoever speaks second", ….
    Without turns every word gets ``speaker=None``.
    """
    index = TurnIndex(turns)
    ids: dict[str, int] = {}
    out: list[Word] = []
    for w in words:
        label = index.best_label(w.start, w.end)
        speaker = None if label is None else ids.setdefault(label, len(ids))
        out.append(Word(w.start, w.end, w.text, speaker))
    return out
