from datetime import UTC, datetime

import pytest

from trascrivi.layout import build_paragraphs
from trascrivi.models import Document, Word


@pytest.fixture
def sample_doc() -> Document:
    raw = [
        (0.0, 0.6, " Buongiorno", 0),
        (0.7, 1.2, " a", 0),
        (1.3, 2.0, " tutti.", 0),
        (2.1, 2.5, " Oggi", 0),
        (2.6, 3.4, " parliamo", 0),
        (3.5, 3.7, " dell'", 0),
        (3.7, 4.4, "IVA", 0),
        (4.5, 5.2, " <&>", 0),  # must be escaped in the PDF
        (6.0, 6.5, " Perfetto,", 1),
        (6.6, 7.0, " grazie", 1),
        (7.1, 7.6, " è", 1),
        (7.7, 8.4, " così.", 1),
        (3605.0, 3606.0, " Ultima", 0),
        (3606.1, 3606.9, " frase.", 0),
    ]
    words = [Word(s, e, t, spk) for s, e, t, spk in raw]
    return Document(
        title="Riunione di prova",
        source="riunione.m4a",
        duration=3610.0,
        language="it",
        model="large-v3",
        words=words,
        paragraphs=build_paragraphs(words),
        speaker_names=["Anna Rossi", "Bruno"],
        created=datetime(2026, 12, 1, 10, 30, tzinfo=UTC),
    )
