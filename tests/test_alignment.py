import random

from trascrivi.alignment import TurnIndex, assign_speakers
from trascrivi.models import Turn, Word


def brute_force(start, end, turns):
    best, best_ov = None, 0.0
    for t in turns:
        ov = min(end, t.end) - max(start, t.start)
        if ov > best_ov:
            best, best_ov = t.speaker, ov
    return best


def test_max_overlap_wins():
    turns = [Turn(0, 5, "A"), Turn(4, 10, "B")]
    words = [Word(1, 2, " uno"), Word(3.5, 4.5, " due"), Word(4.6, 6, " tre")]
    assert [w.speaker for w in assign_speakers(words, turns)] == [0, 0, 1]


def test_ids_follow_first_appearance():
    turns = [Turn(0, 5, "SPEAKER_07"), Turn(5, 10, "SPEAKER_02")]
    words = [Word(1, 2, " a"), Word(6, 7, " b"), Word(2, 3, " c")]
    assert [w.speaker for w in assign_speakers(words, turns)] == [0, 1, 0]


def test_nearest_turn_when_no_overlap():
    turns = [Turn(0, 2, "A"), Turn(10, 12, "B")]
    words = [Word(2.5, 3, " vicino_A"), Word(8, 9.5, " vicino_B"), Word(20, 21, " dopo")]
    labels = [w.speaker for w in assign_speakers(words, turns)]
    assert labels == [0, 1, 1]


def test_long_turn_before_short_turns_is_found():
    # A long turn starting early must still be considered (prefix-max of ends).
    turns = [Turn(0, 100, "LONG"), Turn(10, 11, "S1"), Turn(20, 21, "S2")]
    index = TurnIndex(turns)
    assert index.best_label(50, 51) == "LONG"
    assert index.best_label(10, 11) in {"LONG", "S1"}


def test_zero_length_word_inside_turn():
    assert TurnIndex([Turn(0, 5, "A"), Turn(5, 9, "B")]).best_label(6, 6) == "B"


def test_no_turns_gives_none():
    assert assign_speakers([Word(0, 1, " x")], [])[0].speaker is None


def test_matches_brute_force_on_random_data():
    rng = random.Random(42)
    turns = []
    t = 0.0
    for _ in range(300):
        start = t + rng.uniform(-1.0, 1.5)  # allow overlaps
        end = start + rng.uniform(0.3, 8.0)
        turns.append(Turn(max(0.0, start), end, rng.choice("ABCD")))
        t = end
    index = TurnIndex(turns)
    for _ in range(2000):
        s = rng.uniform(0, t)
        e = s + rng.uniform(0.05, 1.0)
        overlaps = [(min(e, x.end) - max(s, x.start), x.speaker) for x in turns]
        best = max(ov for ov, _ in overlaps)
        if best > 0:
            got = index.best_label(s, e)
            assert any(ov == best and lab == got for ov, lab in overlaps)
            assert brute_force(s, e, turns) is not None
