from trascrivi.layout import build_paragraphs, ends_sentence, speaker_stats
from trascrivi.models import Word


def w(start, text, speaker=0, dur=0.4):
    return Word(start, start + dur, text, speaker)


def test_new_paragraph_on_speaker_change():
    words = [w(0, " Ciao", 0), w(0.5, " Marco.", 0), w(1, " Ciao", 1), w(1.5, " Anna.", 1)]
    paras = build_paragraphs(words)
    assert [(p.speaker, p.text) for p in paras] == [(0, "Ciao Marco."), (1, "Ciao Anna.")]


def test_new_paragraph_on_long_pause():
    words = [w(0, " Prima"), w(0.5, " parte."), w(10, " Seconda")]
    paras = build_paragraphs(words, max_gap=3)
    assert [p.text for p in paras] == ["Prima parte.", "Seconda"]
    assert len(build_paragraphs(words, max_gap=20)) == 1


def test_long_paragraph_split_only_at_sentence_end():
    words = [w(i * 0.5, " parola") for i in range(10)]
    words.append(w(5, " fine."))
    words += [w(5.5 + i * 0.5, " dopo") for i in range(3)]
    paras = build_paragraphs(words, max_chars=20)
    assert len(paras) == 2
    assert paras[0].text.endswith("fine.")
    assert paras[1].text == "dopo dopo dopo"


def test_no_split_without_sentence_end():
    words = [w(i * 0.5, " parola") for i in range(50)]
    assert len(build_paragraphs(words, max_chars=20)) == 1


def test_ends_sentence_handles_closing_quotes():
    assert ends_sentence(Word(0, 1, " detto.»"))
    assert ends_sentence(Word(0, 1, " davvero?"))
    assert not ends_sentence(Word(0, 1, " cioè,"))


def test_paragraph_timing_and_empty_input():
    paras = build_paragraphs([w(1, " a"), w(2, " b")])
    assert (paras[0].start, paras[0].end) == (1, 2.4)
    assert build_paragraphs([]) == []


def test_speaker_stats():
    words = [w(0, " a", 0, 3), w(3, " b", 1, 1), w(4, " c", 0, 2)]
    stats = speaker_stats(build_paragraphs(words))
    assert [(s.speaker, s.seconds, s.words) for s in stats] == [(0, 5, 2), (1, 1, 1)]
    assert abs(sum(s.share for s in stats) - 1) < 1e-9
