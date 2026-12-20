
# This exports Title, Summary, Action Items, Key Decisions, Open Questions,
# and Full Transcript (explicitly excluding chat messages) as 
# both .txt and .pdf. It automatically loads a 
# Windows Unicode TTF font (arial.ttf) for fpdf2 so curly quotes,
# en-dashes (–), and non-ASCII characters never cause encoding crashes.

import os
import re
from datetime import datetime
from fpdf import FPDF


def safe_filename(title: str, ext: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", title).strip("_")[:50] or "meeting_report"
    return f"{slug}.{ext.lstrip('.')}"


def build_text_report(result: dict) -> str:
    """Build a structured plain-text report of all meeting outputs (no chat history)."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    sections = [
        f"TITLE: {result['title']}",
        f"GENERATED: {timestamp}",
        "=" * 70,
        "\nSUMMARY\n" + "-" * 70,
        result["summary"],
        "\nACTION ITEMS\n" + "-" * 70,
        result["action_items"],
        "\nKEY DECISIONS\n" + "-" * 70,
        result["key_decisions"],
        "\nOPEN QUESTIONS\n" + "-" * 70,
        result["open_questions"],
        "\nFULL TRANSCRIPT\n" + "-" * 70,
        result["transcript"],
    ]
    return "\n".join(sections)


def _strip_markdown(text: str) -> str:
    """Remove basic Markdown markers so PDF paragraphs stay clean."""
    text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
    text = re.sub(r"__(.*?)__", r"\1", text)
    text = re.sub(r"^#{1,6}\s*", "", text, flags=re.MULTILINE)
    return text.strip()


def _sanitize_latin1(text: str) -> str:
    """Fallback sanitizer if no Unicode TTF font is found on the system."""
    replacements = {
        "\u2018": "'", "\u2019": "'",
        "\u201c": '"', "\u201d": '"',
        "\u2013": "-", "\u2014": "-",
        "\u2011": "-", "\u2022": "-",
        "\u202f": " ", "\u00a0": " ",
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    return text.encode("latin-1", "replace").decode("latin-1")


def build_pdf_report(result: dict) -> bytes:
    """Build a clean PDF report of all meeting outputs (no chat history)."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Prefer Windows Unicode TTF fonts so dashes/quotes/Unicode never fail
    font_family = "Helvetica"
    unicode_ready = False
    arial_regular = r"C:\Windows\Fonts\arial.ttf"
    arial_bold = r"C:\Windows\Fonts\arialbd.ttf"

    if os.path.exists(arial_regular) and os.path.exists(arial_bold):
        pdf.add_font("ArialUni", "", arial_regular)
        pdf.add_font("ArialUni", "B", arial_bold)
        font_family = "ArialUni"
        unicode_ready = True

    def clean(text: str) -> str:
        t = _strip_markdown(text or "")
        return t if unicode_ready else _sanitize_latin1(t)

    # Document Header
    pdf.set_font(font_family, "B", 16)
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(pdf.epw, 9, clean(result["title"]))

    pdf.set_font(font_family, "", 9)
    pdf.set_text_color(100, 100, 100)
    pdf.set_x(pdf.l_margin)
    pdf.cell(pdf.epw, 6, f"Generated on {datetime.now().strftime('%Y-%m-%d %H:%M')}", ln=True)
    pdf.set_text_color(0, 0, 0)
    pdf.ln(4)

    sections = [
        ("Summary", result["summary"]),
        ("Action Items", result["action_items"]),
        ("Key Decisions", result["key_decisions"]),
        ("Open Questions", result["open_questions"]),
        ("Full Transcript", result["transcript"]),
    ]

    for heading, body in sections:
        pdf.set_font(font_family, "B", 12)
        pdf.set_x(pdf.l_margin)
        pdf.cell(pdf.epw, 8, clean(heading), ln=True)
        pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
        pdf.ln(2)

        pdf.set_font(font_family, "", 10)
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(pdf.epw, 6, clean(body))
        pdf.ln(5)

    return bytes(pdf.output())