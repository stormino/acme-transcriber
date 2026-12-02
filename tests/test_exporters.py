import json
import re
from dataclasses import replace

import pytest

from trascrivi.exporters import FORMATS, get_writer
from trascrivi.exporters.srt import build_cues, render_srt
from trascrivi.exporters.txt import render_txt
from trascrivi.models import Word


def test_txt(sample_doc):
    out = render_txt(sample_doc)
    assert "[00:00:00] Anna Rossi\nBuongiorno a tutti. Oggi parliamo dell'IVA <&>" in out
    assert "[00:00:06] Bruno\nPerfetto, grazie è così." in out
    assert "[01:00:05] Anna Rossi\nUltima frase." in out


def test_txt_without_diarization(sample_doc):
    out = render_txt(replace(sample_doc, diarized=False))
    assert "Anna" not in out
    assert "[00:00:06]\n" in out


def test_srt_structure(sample_doc):
    out = render_srt(sample_doc)
    blocks = out.strip().split("\n\n")
    assert blocks[0].splitlines()[0] == "1"
    assert re.fullmatch(r"\d\d:\d\d:\d\d,\d{3} --> \d\d:\d\d:\d\d,\d{3}", blocks[0].splitlines()[1])
    assert "00:00:06,000 --> 00:00:08,400" in out
    assert "[Bruno] Perfetto, grazie è così." in out
    assert "01:00:05,000 --> 01:00:06,900" in out


def test_cues_respect_limits():
    words = [Word(i * 0.5, i * 0.5 + 0.4, " parola", 0) for i in range(40)]
    cues = build_cues(words, max_chars=30, max_seconds=100)
    assert all(len(c.text) <= 30 for c in cues)
    assert sum(len(c.text.split()) for c in cues) == 40
    cues = build_cues(words, max_chars=1000, max_seconds=2.0)
    assert all(c.end - c.start <= 2.0 for c in cues)


def test_json(sample_doc, tmp_path):
    path = tmp_path / "out.json"
    get_writer("json")(sample_doc, path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["speakers"][0]["name"] == "Anna Rossi"
    assert data["paragraphs"][1]["speaker_name"] == "Bruno"
    assert data["words"][6]["text"] == "IVA"
    assert len(data["words"]) == len(sample_doc.words)


@pytest.mark.parametrize("diarized", [True, False])
def test_pdf(sample_doc, tmp_path, diarized):
    pypdf = pytest.importorskip("pypdf", reason="pypdf is only used to inspect the output")
    path = tmp_path / "out.pdf"
    get_writer("pdf")(replace(sample_doc, diarized=diarized), path)
    reader = pypdf.PdfReader(str(path))
    text = "\n".join(page.extract_text() for page in reader.pages)
    assert "Riunione di prova" in text
    assert "<&>" in text
    assert "Page 1" in text and "riunione.m4a" in text
    assert ("Speaking time" in text) is diarized
    assert ("Anna Rossi" in text) is diarized


def test_pdf_smoke_without_pypdf(sample_doc, tmp_path):
    path = tmp_path / "out.pdf"
    get_writer("pdf")(sample_doc, path)
    assert path.read_bytes().startswith(b"%PDF")


def test_pdf_long_document(tmp_path):
    from trascrivi.layout import build_paragraphs
    from trascrivi.models import Document

    words = [
        Word(i * 0.4, i * 0.4 + 0.3, " parola." if i % 15 == 14 else " parola", (i // 300) % 3)
        for i in range(6000)
    ]
    doc = Document("Lungo", "lungo.wav", 2400, "it", "m", words, build_paragraphs(words), [])
    path = tmp_path / "long.pdf"
    get_writer("pdf")(doc, path)
    assert path.stat().st_size > 10_000


def test_all_formats_have_writers():
    for fmt in FORMATS:
        assert callable(get_writer(fmt))
    with pytest.raises(ValueError):
        get_writer("docx")
