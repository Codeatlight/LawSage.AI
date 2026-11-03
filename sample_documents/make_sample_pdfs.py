"""
Builds the sample legal PDFs in this folder from the .txt files in ./source.

Uses only the Python standard library (no reportlab/fpdf needed), and writes
plain text-based PDFs with the built-in Helvetica fonts, so LawSage.AI's
pdf_extractor reads them with pdfminer/pdfplumber and never hits the OCR path.

Source format:
  "# Heading"          -> bold heading (the first one is the centred title)
  "SAMPLE DOCUMENT..." -> small italic disclaimer line
  blank line           -> paragraph break
  anything else        -> body text, word-wrapped

Usage (from anywhere):
  python sample_documents/make_sample_pdfs.py
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCE_DIR = os.path.join(HERE, "source")

PAGE_W, PAGE_H = 595, 842  # A4 in points
MARGIN_X, MARGIN_TOP, MARGIN_BOTTOM = 64, 72, 72
TEXT_W = PAGE_W - 2 * MARGIN_X

# Helvetica glyph widths (per 1000 em) for ASCII 32..126, from the standard AFM.
_HELV = [
    278, 278, 355, 556, 556, 889, 667, 222, 333, 333, 389, 584, 278, 333, 278, 278,
    556, 556, 556, 556, 556, 556, 556, 556, 556, 556, 278, 278, 584, 584, 584, 556,
    1015, 667, 667, 722, 722, 667, 611, 778, 722, 278, 500, 667, 556, 833, 722, 778,
    667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 278, 278, 278, 469, 556,
    222, 556, 556, 500, 556, 556, 278, 556, 556, 222, 222, 500, 222, 833, 556, 556,
    556, 556, 333, 500, 278, 556, 500, 722, 500, 500, 500, 334, 260, 334, 584,
]

# name -> (font resource, size, leading, width factor vs regular Helvetica)
STYLES = {
    "title": ("F2", 13, 18, 1.08),
    "heading": ("F2", 11, 16, 1.08),
    "disclaimer": ("F3", 8.5, 12, 1.0),
    "body": ("F1", 10.5, 14.5, 1.0),
}


def text_width(text, size, factor):
    return sum(_HELV[ord(c) - 32] for c in text) * size / 1000.0 * factor


def wrap(text, style):
    _, size, _, factor = STYLES[style]
    lines, current = [], ""
    for word in text.split():
        candidate = word if not current else current + " " + word
        if text_width(candidate, size, factor) <= TEXT_W:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def parse(path):
    """Returns a list of (style, paragraph_text) blocks."""
    with open(path, encoding="ascii") as f:  # ascii: the standard fonts have no glyphs for others
        raw = f.read()
    blocks, para, seen_title = [], [], False

    def flush():
        if para:
            blocks.append(("body", " ".join(para)))
            para.clear()

    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped:
            flush()
        elif stripped.startswith("# "):
            flush()
            blocks.append(("heading" if seen_title else "title", stripped[2:]))
            seen_title = True
        elif stripped.startswith("SAMPLE DOCUMENT"):
            flush()
            blocks.append(("disclaimer", stripped))
        else:
            # Short label-style lines (signatures, annexure rows, addresses) keep their own line.
            if para and (len(stripped) < 60 or len(para[-1]) < 60):
                flush()
            para.append(stripped)
    flush()
    return blocks


def layout(blocks):
    """Returns pages, each a list of (font, size, x, y, text)."""
    pages, ops = [], []
    y = PAGE_H - MARGIN_TOP
    for style, text in blocks:
        font, size, leading, factor = STYLES[style]
        gap_before = 10 if style == "heading" else 4
        for i, line in enumerate(wrap(text, style)):
            if i == 0:
                y -= gap_before
            if y - leading < MARGIN_BOTTOM:
                pages.append(ops)
                ops, y = [], PAGE_H - MARGIN_TOP
            y -= leading
            if style == "title":
                x = (PAGE_W - text_width(line, size, factor)) / 2
            else:
                x = MARGIN_X
            ops.append((font, size, x, y, line))
        if style == "title":
            y -= 6
    pages.append(ops)
    return pages


def escape(text):
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def build_pdf(pages, title):
    objects = []  # index i -> object number i + 1

    def add(body):
        objects.append(body)
        return len(objects)

    catalog = add(None)  # filled in once the page tree exists
    pages_obj = add(None)
    f1 = add("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
    f2 = add("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>")
    f3 = add("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Oblique /Encoding /WinAnsiEncoding >>")
    info = add("<< /Title (%s) /Producer (LawSage.AI sample generator) >>" % escape(title))

    page_ids = []
    total = len(pages)
    for n, ops in enumerate(pages, start=1):
        parts = ["BT"]
        for font, size, x, y, text in ops:
            parts.append("/%s %.1f Tf 1 0 0 1 %.2f %.2f Tm (%s) Tj" % (font, size, x, y, escape(text)))
        footer = "Page %d of %d" % (n, total)
        fx = (PAGE_W - text_width(footer, 8, 1.0)) / 2
        parts.append("/F1 8 Tf 1 0 0 1 %.2f %.2f Tm (%s) Tj" % (fx, 40, footer))
        parts.append("ET")
        stream = "\n".join(parts).encode("latin-1")
        content = add(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
        page_ids.append(add(
            "<< /Type /Page /Parent %d 0 R /MediaBox [0 0 %d %d] "
            "/Resources << /Font << /F1 %d 0 R /F2 %d 0 R /F3 %d 0 R >> >> /Contents %d 0 R >>"
            % (pages_obj, PAGE_W, PAGE_H, f1, f2, f3, content)
        ))

    objects[catalog - 1] = "<< /Type /Catalog /Pages %d 0 R >>" % pages_obj
    objects[pages_obj - 1] = "<< /Type /Pages /Kids [%s] /Count %d >>" % (
        " ".join("%d 0 R" % p for p in page_ids), len(page_ids))

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for i, body in enumerate(objects, start=1):
        offsets.append(len(out))
        if isinstance(body, str):
            body = body.encode("latin-1")
        out += b"%d 0 obj\n" % i + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += b"trailer\n<< /Size %d /Root %d 0 R /Info %d 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1, catalog, info, xref)
    return bytes(out)


def main():
    for name in sorted(os.listdir(SOURCE_DIR)):
        if not name.endswith(".txt"):
            continue
        blocks = parse(os.path.join(SOURCE_DIR, name))
        pages = layout(blocks)
        target = os.path.join(HERE, name[:-4] + ".pdf")
        with open(target, "wb") as f:
            f.write(build_pdf(pages, blocks[0][1]))
        print("%-40s %d page(s)" % (os.path.basename(target), len(pages)))


if __name__ == "__main__":
    main()
