#!/usr/bin/env python
"""Convert docs/paper/course_paper.md into docs/paper/course_paper.docx.

Supports the Markdown subset used by the paper:
  # / ## / ### / ####   headings (with special styling for 摘 要 / 参 考 文 献)
  {{COVER}}             cover page built from COVER_FIELDS below
  ![caption](path)      image (path relative to the md file) with caption
  | a | b |             GFM tables -> Word table
  **bold** / *italic*   inline emphasis
  - item                bullet list

Usage:
    python scripts/make_docx.py
    python scripts/make_docx.py --md docs/paper/course_paper.md --out docs/paper/course_paper.docx
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.config import configure_stdio  # noqa: E402

# Cover fields (fill in the blanks the user must supply before submission)
COVER_FIELDS = [
    ("学    院", "数学与信息学院（软件学院）"),
    ("专    业", ""),
    ("姓    名", ""),
    ("学    号", ""),
    ("指导教师", "王美华    职称    副教授"),
    ("Github网址", ""),
    ("拟投期刊", ""),
    ("提交日期", "        年          月          日"),
]

SONG = "宋体"
HEI = "黑体"
LATIN = "Times New Roman"
BODY_PT = 10.5
TABLE_PT = 8.0


# ------------------------------------------------------------------ low-level
def set_run_font(run, east=SONG, latin=LATIN, size=None, bold=None, italic=None, color=None):
    run.font.name = latin
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), latin)
    rfonts.set(qn("w:hAnsi"), latin)
    rfonts.set(qn("w:eastAsia"), east)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if color is not None:
        run.font.color.rgb = RGBColor.from_string(color)


def add_runs(paragraph, text, east=SONG, latin=LATIN, size=BODY_PT, bold=False, color=None,
             italic=False):
    """Add text to a paragraph, honouring **bold**, *italic* and `code` inline markup."""
    tokens = re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)", text)
    for tok in tokens:
        if not tok:
            continue
        is_code = tok.startswith("`") and tok.endswith("`") and len(tok) > 2
        is_bold = tok.startswith("**") and tok.endswith("**") and len(tok) > 4
        is_italic = (
            not is_bold and not is_code and tok.startswith("*") and tok.endswith("*")
            and len(tok) > 2
        )
        content = tok[2:-2] if is_bold else (tok[1:-1] if (is_italic or is_code) else tok)
        run = paragraph.add_run(content)
        set_run_font(
            run,
            east=east,
            latin="Consolas" if is_code else latin,
            size=(size - 0.5) if is_code else size,
            bold=True if (bold or is_bold) else None,
            italic=True if (italic or is_italic) else None,
            color=color,
        )


def set_cell_shading(cell, hex_fill: str):
    tc_pr = cell._element.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tc_pr.append(shd)


def set_paper_layout(doc: Document):
    for section in doc.sections:
        section.page_height = Cm(29.7)
        section.page_width = Cm(21.0)
        section.top_margin = Cm(2.4)
        section.bottom_margin = Cm(2.2)
        section.left_margin = Cm(2.4)
        section.right_margin = Cm(2.2)


def set_default_style(doc: Document):
    style = doc.styles["Normal"]
    style.font.name = LATIN
    style.font.size = Pt(BODY_PT)
    rpr = style.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:ascii"), LATIN)
    rfonts.set(qn("w:hAnsi"), LATIN)
    rfonts.set(qn("w:eastAsia"), SONG)
    pf = style.paragraph_format
    pf.space_before = Pt(0)
    pf.space_after = Pt(3)
    pf.line_spacing = 1.3


# ------------------------------------------------------------------ builders
def add_cover(doc: Document, title: str):
    for _ in range(3):
        doc.add_paragraph()
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_runs(p, "《人工智能》期末课程论文", east=HEI, size=26, bold=True)

    for _ in range(5):
        doc.add_paragraph()

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_runs(p, title, east=HEI, size=16, bold=True)

    for _ in range(8):
        doc.add_paragraph()

    table = doc.add_table(rows=len(COVER_FIELDS), cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    for i, (label, value) in enumerate(COVER_FIELDS):
        c0, c1 = table.rows[i].cells
        c0.width = Cm(4.2)
        c1.width = Cm(10.0)
        p0 = c0.paragraphs[0]
        p0.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        add_runs(p0, f"{label}：", east=HEI, size=12)
        p1 = c1.paragraphs[0]
        shown = value if value else "________________________"
        add_runs(p1, shown, east=SONG, size=12)
        # underline the value cell to look like a form
        for run in p1.runs:
            run.underline = True
        for cell in (c0, c1):
            tc_pr = cell._element.get_or_add_tcPr()
            borders = OxmlElement("w:tcBorders")
            for edge in ("top", "left", "bottom", "right"):
                el = OxmlElement(f"w:{edge}")
                el.set(qn("w:val"), "nil")
                borders.append(el)
            tc_pr.append(borders)

    p = doc.add_paragraph()
    p.add_run().add_break(WD_BREAK.PAGE)


def add_heading(doc: Document, text: str, level: int):
    p = doc.add_paragraph()
    p.paragraph_format.keep_with_next = True
    if text.replace(" ", "") in ("摘要", "参考文献"):
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.space_after = Pt(6)
        add_runs(p, text, east=HEI, size=13, bold=True)
        return
    if level == 1:
        p.paragraph_format.space_before = Pt(12)
        p.paragraph_format.space_after = Pt(6)
        add_runs(p, text, east=HEI, size=14, bold=True)
    elif level == 2:
        p.paragraph_format.space_before = Pt(9)
        p.paragraph_format.space_after = Pt(4)
        add_runs(p, text, east=HEI, size=12, bold=True)
    else:
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(3)
        add_runs(p, text, east=HEI, size=11, bold=True)


def add_body_paragraph(doc: Document, text: str):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.first_line_indent = Pt(BODY_PT * 2)
    add_runs(p, text)
    return p


def add_centered(doc: Document, text: str, size: float = 10.5, italic: bool = False):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    add_runs(p, text, size=size, italic=italic)
    return p


def add_bullet(doc: Document, text: str):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(2)
    add_runs(p, text)
    return p


def add_caption(doc: Document, text: str, before: bool = False):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER if not before else WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.keep_with_next = before
    p.paragraph_format.space_before = Pt(4 if before else 2)
    p.paragraph_format.space_after = Pt(2 if before else 6)
    # strip inline markup markers, caption is bold
    plain = text.replace("**", "")
    run = p.add_run(plain)
    set_run_font(run, east=HEI, size=9.5, bold=True)


def add_image(doc: Document, md_dir: Path, alt: str, rel: str):
    img = (md_dir / rel).resolve()
    if not img.exists():
        print(f"[warn] missing image: {img}")
        add_centered(doc, f"[missing image: {rel}]", size=9)
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_before = Pt(6)
    run = p.add_run()
    run.add_picture(str(img), width=Cm(16.0))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(8)
    r = cap.add_run(alt)
    set_run_font(r, east=HEI, size=9.5, bold=False)


def add_table(doc: Document, rows: list[list[str]]):
    header, body = rows[0], rows[1:]
    ncols = len(header)
    table = doc.add_table(rows=len(rows), cols=ncols)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    usable_cm = 16.4
    first_w = 3.9 if ncols >= 6 else 4.4
    other_w = (usable_cm - first_w) / max(ncols - 1, 1)
    col_widths = [first_w] + [other_w] * (ncols - 1)
    for ri, row in enumerate(rows):
        tr_pr = table.rows[ri]._tr.get_or_add_trPr()
        cant = OxmlElement("w:cantSplit")
        tr_pr.append(cant)
        if ri == 0:
            hdr = OxmlElement("w:tblHeader")
            tr_pr.append(hdr)
        for ci in range(ncols):
            cell = table.rows[ri].cells[ci]
            cell.width = Cm(col_widths[ci])
            text = row[ci] if ci < len(row) else ""
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.line_spacing = 1.05
            first_col = ci == 0 and ncols > 2
            if ri == 0 or first_col:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT if first_col else WD_ALIGN_PARAGRAPH.CENTER
            else:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_runs(
                p, text.replace("**", ""),
                east=HEI if (ri == 0 or first_col) else SONG,
                size=TABLE_PT if ncols > 6 else TABLE_PT + 0.5,
                bold=False,
            )
            if ri == 0:
                set_cell_shading(cell, "EDEDEA")
    # spacing after table
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.line_spacing = 0.8


# ------------------------------------------------------------------ parser
def split_table_row(line: str) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [c.strip() for c in s.split("|")]


def is_separator_row(cells: list[str]) -> bool:
    return all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c != "")


def convert(md_path: Path, out_path: Path):
    lines = md_path.read_text(encoding="utf-8").splitlines()
    md_dir = md_path.parent

    doc = Document()
    set_paper_layout(doc)
    set_default_style(doc)

    title = ""
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            i += 1
            continue
        if stripped == "{{COVER}}":
            # find title (first '# ' line after cover)
            j = i + 1
            while j < n and not lines[j].startswith("# "):
                j += 1
            title = lines[j][2:].strip() if j < n else ""
            add_cover(doc, title)
            i += 1
            continue
        if stripped.startswith("#### "):
            add_heading(doc, stripped[5:].strip(), 3)
            i += 1
            continue
        if stripped.startswith("### "):
            add_heading(doc, stripped[4:].strip(), 2)
            i += 1
            continue
        if stripped.startswith("## "):
            add_heading(doc, stripped[3:].strip(), 1)
            i += 1
            continue
        if stripped.startswith("# "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(8)
            add_runs(p, stripped[2:].strip(), east=HEI, size=16, bold=True)
            i += 1
            continue
        m = re.match(r"^!\[(.*)\]\((.*)\)$", stripped)
        if m:
            add_image(doc, md_dir, m.group(1), m.group(2))
            i += 1
            continue
        if stripped.startswith("|"):
            table_lines = []
            while i < n and lines[i].strip().startswith("|"):
                table_lines.append(lines[i])
                i += 1
            parsed = [split_table_row(t) for t in table_lines]
            parsed = [r for r in parsed if not is_separator_row(r)]
            if parsed:
                add_table(doc, parsed)
            continue
        if stripped.startswith("**表 "):
            add_caption(doc, stripped, before=True)
            i += 1
            continue
        if stripped.startswith("- "):
            add_bullet(doc, stripped[2:].strip())
            i += 1
            continue
        # author / affiliation lines right after the title
        if stripped.startswith("作者一"):
            add_centered(doc, stripped, size=11)
            i += 1
            continue
        if stripped.startswith("华南农业大学"):
            add_centered(doc, stripped, size=10)
            i += 1
            continue
        add_body_paragraph(doc, stripped)
        i += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    print(f"[written] {out_path}  ({out_path.stat().st_size} bytes)")


def main():
    configure_stdio()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--md", default="docs/paper/course_paper.md")
    parser.add_argument("--out", default="docs/paper/course_paper.docx")
    args = parser.parse_args()
    md_path = Path(args.md)
    if not md_path.is_absolute():
        md_path = (ROOT / md_path).resolve()
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = (ROOT / out_path).resolve()
    convert(md_path, out_path)


if __name__ == "__main__":
    main()
