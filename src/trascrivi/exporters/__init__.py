"""Output writers. Each takes a :class:`~trascrivi.models.Document` and a path."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from trascrivi.models import Document

Writer = Callable[[Document, Path], None]

FORMATS: tuple[str, ...] = ("pdf", "txt", "srt", "json")


def get_writer(fmt: str) -> Writer:
    if fmt == "pdf":
        from trascrivi.exporters.pdf import write_pdf

        return write_pdf
    if fmt == "txt":
        from trascrivi.exporters.txt import write_txt

        return write_txt
    if fmt == "srt":
        from trascrivi.exporters.srt import write_srt

        return write_srt
    if fmt == "json":
        from trascrivi.exporters.json_ import write_json

        return write_json
    raise ValueError(f"unknown format: {fmt}")
