from trascrivi.models import Document, Paragraph, Word, join_words, resolve_speaker_names


def test_join_words_keeps_whisper_spacing():
    words = [Word(0, 1, " Bevo"), Word(1, 2, " l'"), Word(2, 3, "acqua"), Word(3, 4, ".")]
    assert join_words(words) == "Bevo l'acqua."


def test_resolve_speaker_names():
    assert resolve_speaker_names(3, ["Anna", ""]) == ["Anna", "Speaker 2", "Speaker 3"]
    assert resolve_speaker_names(1, ["Anna", "Bruno"]) == ["Anna"]


def test_document_speaker_label():
    words = [Word(0, 1, " ciao", 0)]
    doc = Document("t", "f.wav", 1, "it", "m", words, [Paragraph(0, words)], ["Anna"])
    assert doc.speaker_label(0) == "Anna"
    assert doc.speaker_label(4) == "Speaker 5"
    assert doc.speaker_label(None) is None
    doc.diarized = False
    assert doc.speaker_label(0) is None
