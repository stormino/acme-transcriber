"""A4 PDF report rendered with reportlab."""

from __future__ import annotations

import logging
from functools import cache
from pathlib import Path
from xml.sax.saxutils import escape

from trascrivi.layout import speaker_stats
from trascrivi.models import Document
from trascrivi.timefmt import format_hms

log = logging.getLogger(__name__)

#: Dark, mutually distinguishable colours, readable on white; cycled per speaker.
PALETTE = (
    "#1f5fa8",
    "#c0392b",
    "#1e8449",
    "#7d3c98",
    "#b9560b",
    "#11808f",
    "#a3276f",
    "#6e4b3a",
    "#4a5a1a",
    "#34495e",
)
NEUTRAL = "#555555"

# TrueType fonts with wide Unicode coverage, tried in order; Helvetica otherwise
# (Latin-1 only, but always available).
_FONT_CANDIDATES = (
    (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ),
    ("/usr/share/fonts/dejavu/DejaVuSans.ttf", "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf"),
    ("/usr/share/fonts/TTF/DejaVuSans.ttf", "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf"),
    (
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    ),
    ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf"),
)


def speaker_color(speaker: int | None) -> str:
    return NEUTRAL if speaker is None else PALETTE[speaker % len(PALETTE)]


@cache
def _fonts() -> tuple[str, str]:
    from reportlab.lib.fonts import addMapping
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    for regular, bold in _FONT_CANDIDATES:
        if Path(regular).is_file() and Path(bold).is_file():
            try:
                pdfmetrics.registerFont(TTFont("Trascrivi", regular))
                pdfmetrics.registerFont(TTFont("Trascrivi-Bold", bold))
            except Exception as exc:  # pragma: no cover - broken font file
                log.debug("cannot load font %s: %s", regular, exc)
                continue
            addMapping("Trascrivi", 0, 0, "Trascrivi")
            addMapping("Trascrivi", 1, 0, "Trascrivi-Bold")
            addMapping("Trascrivi", 0, 1, "Trascrivi")
            addMapping("Trascrivi", 1, 1, "Trascrivi-Bold")
            return "Trascrivi", "Trascrivi-Bold"
    return "Helvetica", "Helvetica-Bold"


def write_pdf(doc: Document, path: Path) -> None:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    regular, bold = _fonts()
    base = ParagraphStyle("base", fontName=regular, fontSize=10.5, leading=14.5)
    title_style = ParagraphStyle(
        "title", base, fontName=bold, fontSize=18, leading=22, spaceAfter=4 * mm
    )
    h2 = ParagraphStyle(
        "h2",
        base,
        fontName=bold,
        fontSize=12.5,
        leading=16,
        spaceBefore=5 * mm,
        spaceAfter=2.5 * mm,
    )
    meta_key = ParagraphStyle("meta_key", base, fontName=bold, fontSize=9.5, leading=12)
    meta_val = ParagraphStyle("meta_val", base, fontSize=9.5, leading=12)
    header = ParagraphStyle(
        "speaker",
        base,
        fontName=bold,
        fontSize=10,
        leading=13,
        spaceBefore=3 * mm,
        spaceAfter=0.8 * mm,
        keepWithNext=1,
    )
    body = ParagraphStyle("body", base, alignment=4)  # justified

    story: list = [Paragraph(escape(doc.title), title_style)]

    # --- metadata -----------------------------------------------------------
    stats = speaker_stats(doc.paragraphs) if doc.diarized else []
    meta = [
        ("File", doc.source),
        ("Duration", format_hms(doc.duration)),
        ("Language", doc.language or "auto"),
    ]
    if doc.diarized:
        meta.append(("Speakers", str(len(doc.speaker_ids))))
    meta += [("Model", doc.model), ("Date", doc.created.strftime("%Y-%m-%d %H:%M"))]
    meta_table = Table(
        [[Paragraph(escape(k), meta_key), Paragraph(escape(v), meta_val)] for k, v in meta],
        colWidths=[30 * mm, None],
        hAlign="LEFT",
    )
    meta_table.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
                ("TOPPADDING", (0, 0), (-1, -1), 1.5),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
            ]
        )
    )
    story.append(meta_table)

    # --- speaking time ------------------------------------------------------
    if stats:
        story.append(Paragraph("Speaking time", h2))
        rows: list[list] = [["Speaker", "Time", "Share", "Words"]]
        for s in stats:
            label = doc.speaker_label(s.speaker) or "—"
            rows.append(
                [
                    Paragraph(
                        f'<font color="{speaker_color(s.speaker)}">{escape(label)}</font>',
                        ParagraphStyle("cell", base, fontName=bold, fontSize=9.5),
                    ),
                    format_hms(s.seconds),
                    f"{s.share * 100:.1f}%",
                    str(s.words),
                ]
            )
        table = Table(
            rows, colWidths=[70 * mm, 28 * mm, 22 * mm, 22 * mm], hAlign="LEFT", repeatRows=1
        )
        table.setStyle(
            TableStyle(
                [
                    ("FONTNAME", (0, 0), (-1, 0), bold),
                    ("FONTNAME", (0, 1), (-1, -1), regular),
                    ("FONTSIZE", (0, 0), (-1, -1), 9.5),
                    ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("LINEBELOW", (0, 0), (-1, 0), 0.8, colors.HexColor("#333333")),
                    ("LINEBELOW", (0, 1), (-1, -1), 0.25, colors.HexColor("#cccccc")),
                    (
                        "ROWBACKGROUNDS",
                        (0, 1),
                        (-1, -1),
                        [colors.white, colors.HexColor("#f5f5f5")],
                    ),
                ]
            )
        )
        story.append(table)

    # --- transcript ---------------------------------------------------------
    story.append(Paragraph("Transcript", h2))
    if not doc.paragraphs:
        story.append(Paragraph("<i>No speech detected.</i>", body))
    for p in doc.paragraphs:
        name = doc.speaker_label(p.speaker)
        label = f"[{format_hms(p.start)}]" + (f" {escape(name)}" if name else "")
        color = speaker_color(p.speaker if name else None)
        story.append(Paragraph(f'<font color="{color}">{label}</font>', header))
        story.append(Paragraph(escape(p.text), body))
    story.append(Spacer(1, 2 * mm))

    footer_left = doc.source

    def on_page(canvas, document) -> None:  # type: ignore[no-untyped-def]
        canvas.saveState()
        canvas.setFont(regular, 8)
        canvas.setFillColor(colors.HexColor("#777777"))
        y = 10 * mm
        canvas.drawString(document.leftMargin, y, footer_left[:100])
        canvas.drawRightString(A4[0] - document.rightMargin, y, f"Page {document.page}")
        canvas.setStrokeColor(colors.HexColor("#cccccc"))
        canvas.setLineWidth(0.4)
        canvas.line(document.leftMargin, y + 4 * mm, A4[0] - document.rightMargin, y + 4 * mm)
        canvas.restoreState()

    pdf = SimpleDocTemplate(
        str(path),
        pagesize=A4,
        leftMargin=20 * mm,
        rightMargin=20 * mm,
        topMargin=18 * mm,
        bottomMargin=20 * mm,
        title=doc.title,
        author="trascrivi",
        subject=f"Transcript of {doc.source}",
        creator="trascrivi",
    )
    pdf.build(story, onFirstPage=on_page, onLaterPages=on_page)
