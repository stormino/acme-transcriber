from __future__ import annotations

from pathlib import Path

from trascrivi.models import Document
from trascrivi.timefmt import format_hms


def render_txt(doc: Document) -> str:
    lines = [doc.title, "=" * len(doc.title), ""]
    lines.append(f"File: {doc.source}")
    lines.append(f"Duration: {format_hms(doc.duration)}")
    if doc.diarized:
        lines.append(f"Speakers: {len(doc.speaker_ids)}")
    lines.append("")
    for p in doc.paragraphs:
        name = doc.speaker_label(p.speaker)
        header = f"[{format_hms(p.start)}]" + (f" {name}" if name else "")
        lines += [header, p.text, ""]
    return "\n".join(lines)


def write_txt(doc: Document, path: Path) -> None:
    path.write_text(render_txt(doc), encoding="utf-8")
