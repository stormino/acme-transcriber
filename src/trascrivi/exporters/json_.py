from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from trascrivi import __version__
from trascrivi.layout import speaker_stats
from trascrivi.models import Document


def _r(x: float) -> float:
    return round(x, 3)


def to_dict(doc: Document) -> dict[str, Any]:
    return {
        "title": doc.title,
        "source": doc.source,
        "duration": _r(doc.duration),
        "language": doc.language,
        "model": doc.model,
        "created": doc.created.isoformat(timespec="seconds"),
        "generator": f"trascrivi {__version__}",
        "speakers": [
            {
                "id": s.speaker,
                "name": doc.speaker_label(s.speaker),
                "seconds": _r(s.seconds),
                "share": round(s.share, 4),
                "words": s.words,
            }
            for s in speaker_stats(doc.paragraphs)
        ]
        if doc.diarized
        else [],
        "paragraphs": [
            {
                "start": _r(p.start),
                "end": _r(p.end),
                "speaker": p.speaker if doc.diarized else None,
                "speaker_name": doc.speaker_label(p.speaker),
                "text": p.text,
            }
            for p in doc.paragraphs
        ],
        "words": [
            {
                "start": _r(w.start),
                "end": _r(w.end),
                "text": w.text.strip(),
                "speaker": w.speaker if doc.diarized else None,
            }
            for w in doc.words
        ],
    }


def write_json(doc: Document, path: Path) -> None:
    path.write_text(json.dumps(to_dict(doc), ensure_ascii=False, indent=2), encoding="utf-8")
