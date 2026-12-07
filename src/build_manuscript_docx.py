#!/usr/bin/env python3
"""
NCG-Net Phase 2 — Manuscript DOCX Generator (`python-docx`).

Converts `manuscript/NCG_Net_NCS_Manuscript.md` into publication-formatted
Word documents (`NCG_Net_NCS_Manuscript.docx` at repository/manuscript and
workspace root), rendering inline formatting (`<sup>`, `<sub>`, `**bold**`,
`*italic*`, `` `code` ``), formatted academic tables, running headers/page numbers,
and embedding all 7 300-DPI figures (`Fig1`–`Fig5` and `Extended Data Figs 1–2`).

Copyright (c) 2026 Alvarado, Cardozo-Urdaneta, Lossada, Delgado, Quintero, González-Paz (CBM-IVIC).
Licensed under the Apache License, Version 2.0.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import shutil
from typing import List, Tuple

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
MD_PATH = ROOT.parent / "NCG_Net_NCS_Manuscript.md"
DOCX_OUT = ROOT.parent / "NCG_Net_NCS_Manuscript.docx"

INLINE_RE = re.compile(
    r"(<sup>.*?</sup>|<sub>.*?</sub>|\*\*.*?\*\*|\*[^*\n]+?\*|`[^`\n]+?`)",
    flags=re.DOTALL,
)


def add_page_number_field(run) -> None:
    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w"))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fldChar3 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)


def emit_formatted_runs(p, text: str, base_pt: float = 12.0, base_bold: bool = False, base_italic: bool = False, font_name: str = "Times New Roman") -> None:
    text = text.replace("&nbsp;", " ")
    pos = 0
    for m in INLINE_RE.finditer(text):
        if m.start() > pos:
            r = p.add_run(text[pos : m.start()])
            r.font.name = font_name
            r.font.size = Pt(base_pt)
            r.bold = base_bold
            r.italic = base_italic
        tok = m.group(0)
        if tok.startswith("<sup>") and tok.endswith("</sup>"):
            inner = tok[5:-6]
            r = p.add_run(inner)
            r.font.name = font_name
            r.font.size = Pt(base_pt)
            r.font.superscript = True
            r.bold = base_bold
            r.italic = base_italic
        elif tok.startswith("<sub>") and tok.endswith("</sub>"):
            inner = tok[5:-6]
            r = p.add_run(inner)
            r.font.name = font_name
            r.font.size = Pt(base_pt)
            r.font.subscript = True
            r.bold = base_bold
            r.italic = base_italic
        elif tok.startswith("**") and tok.endswith("**"):
            inner = tok[2:-2]
            emit_formatted_runs(p, inner, base_pt=base_pt, base_bold=True, base_italic=base_italic, font_name=font_name)
        elif tok.startswith("*") and tok.endswith("*"):
            inner = tok[1:-1]
            emit_formatted_runs(p, inner, base_pt=base_pt, base_bold=base_bold, base_italic=True, font_name=font_name)
        elif tok.startswith("`") and tok.endswith("`"):
            inner = tok[1:-1]
            r = p.add_run(inner)
            r.font.name = "Consolas"
            r.font.size = Pt(max(8.5, base_pt - 1.5))
            r.bold = base_bold
        pos = m.end()
    if pos < len(text):
        r = p.add_run(text[pos:])
        r.font.name = font_name
        r.font.size = Pt(base_pt)
        r.bold = base_bold
        r.italic = base_italic


def set_cell_shading(cell, fill_hex: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)


def set_table_borders(table) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="8" w:space="0" w:color="333333"/>'
        '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="333333"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/>'
        '<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)


def parse_md_lines(raw: str) -> Tuple[dict, List[str]]:
    lines = raw.splitlines()
    meta = {}
    body_start = 0
    if lines and lines[0].strip() == "---":
        for i in range(1, len(lines)):
            if lines[i].strip() == "---":
                body_start = i + 1
                break
            if ":" in lines[i]:
                k, v = lines[i].split(":", 1)
                meta[k.strip()] = v.strip().strip('"')
    return meta, lines[body_start:]


def build_docx(md_path: Path = MD_PATH, out_docx: Path = DOCX_OUT) -> None:
    raw = md_path.read_text(encoding="utf-8")
    meta, lines = parse_md_lines(raw)

    doc = Document()
    sec = doc.sections[0]
    margin_in = float(meta.get("margins", "1.0"))
    sec.top_margin = Inches(margin_in)
    sec.bottom_margin = Inches(margin_in)
    sec.left_margin = Inches(margin_in)
    sec.right_margin = Inches(margin_in)
    sec.different_first_page_header_footer = True

    hdr = sec.header.paragraphs[0]
    hdr.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r_h = hdr.add_run(meta.get("header_right", "Alvarado et al. | NCG-Net") + "   |   Page ")
    r_h.font.name = "Times New Roman"
    r_h.font.size = Pt(9.5)
    r_h.font.color.rgb = RGBColor(90, 90, 90)
    r_pg = hdr.add_run()
    r_pg.font.name = "Times New Roman"
    r_pg.font.size = Pt(9.5)
    r_pg.font.color.rgb = RGBColor(90, 90, 90)
    add_page_number_field(r_pg)

    normal_st = doc.styles["Normal"]
    normal_st.font.name = "Times New Roman"
    normal_st.font.size = Pt(12)

    # Title block
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_after = Pt(10)
    rt = p_title.add_run(meta.get("title", "Multiscale prediction of neuronal physiology from single-cell perturbations"))
    rt.font.name = "Times New Roman"
    rt.font.size = Pt(16)
    rt.bold = True

    in_references = False
    i = 0
    while i < len(lines):
        ln = lines[i].rstrip()
        st = ln.strip()
        if not st:
            i += 1
            continue

        # Centered metadata lines (<center>...</center>)
        if st.startswith("<center>") and st.endswith("</center>"):
            inner = st[8:-9].strip()
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.line_spacing = 1.25
            emit_formatted_runs(p, inner, base_pt=10.5)
            i += 1
            continue

        # Table Caption (**Table N. ...**)
        if re.match(r"^\*\*Table\s+\d+\.", st):
            p_tcap = doc.add_paragraph()
            p_tcap.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p_tcap.paragraph_format.space_before = Pt(10)
            p_tcap.paragraph_format.space_after = Pt(4)
            p_tcap.paragraph_format.line_spacing = 1.25
            p_tcap.paragraph_format.keep_with_next = True
            emit_formatted_runs(p_tcap, st, base_pt=10.5)
            i += 1
            continue

        # Markdown Table
        if st.startswith("|"):
            tbl_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            rows_data = []
            for tl in tbl_lines:
                cells = [c.strip() for c in tl.strip("|").split("|")]
                if all(re.fullmatch(r":?-+:?", c.replace(" ", "")) for c in cells):
                    continue
                rows_data.append(cells)
            if rows_data:
                tbl = doc.add_table(rows=len(rows_data), cols=len(rows_data[0]))
                tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
                set_table_borders(tbl)
                for r_idx, r_cells in enumerate(rows_data):
                    row_obj = tbl.rows[r_idx]
                    for c_idx, c_txt in enumerate(r_cells):
                        cell = row_obj.cells[c_idx]
                        if r_idx == 0:
                            set_cell_shading(cell, "EDF3F8")
                        p_c = cell.paragraphs[0]
                        p_c.paragraph_format.space_before = Pt(2)
                        p_c.paragraph_format.space_after = Pt(2)
                        p_c.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.CENTER
                        emit_formatted_runs(p_c, c_txt, base_pt=9.5, base_bold=(r_idx == 0))
                doc.add_paragraph().paragraph_format.space_after = Pt(4)
            continue

        # Embedded Figure ![caption](path){width=...}
        img_m = re.match(r"^!\[(.*?)\]\((.*?)\)(?:\{.*?\})?$", st)
        if img_m:
            caption, rel_path = img_m.group(1), img_m.group(2)
            img_abs = ROOT / rel_path
            if img_abs.exists():
                p_img = doc.add_paragraph()
                p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p_img.paragraph_format.space_before = Pt(6)
                p_img.paragraph_format.space_after = Pt(4)
                p_img.paragraph_format.keep_with_next = True
                p_img.add_run().add_picture(str(img_abs), width=Inches(6.2))
            p_cap = doc.add_paragraph()
            p_cap.paragraph_format.line_spacing = 1.25
            p_cap.paragraph_format.space_after = Pt(10)
            cap_m = re.match(r"^((?:Extended Data )?Figure\s+\d+\.)\s*(.*)$", caption)
            if cap_m:
                emit_formatted_runs(p_cap, f"**{cap_m.group(1)}** {cap_m.group(2)}", base_pt=10.0, base_italic=False)
            else:
                emit_formatted_runs(p_cap, caption, base_pt=10.0, base_italic=True)
            i += 1
            continue

        # Headings
        if st.startswith("# "):
            htext = st[2:].strip()
            in_references = htext.lower() == "references"
            p_h = doc.add_paragraph()
            p_h.paragraph_format.space_before = Pt(14)
            p_h.paragraph_format.space_after = Pt(6)
            p_h.paragraph_format.keep_with_next = True
            rh = p_h.add_run(htext)
            rh.font.name = "Times New Roman"
            rh.font.size = Pt(13.5)
            rh.bold = True
            i += 1
            continue

        if st.startswith("## "):
            htext = st[3:].strip()
            p_h2 = doc.add_paragraph()
            p_h2.paragraph_format.space_before = Pt(11)
            p_h2.paragraph_format.space_after = Pt(4)
            p_h2.paragraph_format.keep_with_next = True
            rh2 = p_h2.add_run(htext)
            rh2.font.name = "Times New Roman"
            rh2.font.size = Pt(12.0)
            rh2.bold = True
            i += 1
            continue

        # Numbered lists / References
        num_m = re.match(r"^(\d+)\.\s+(.*)$", st)
        if num_m:
            p_li = doc.add_paragraph()
            p_li.paragraph_format.left_indent = Inches(0.32 if in_references else 0.25)
            p_li.paragraph_format.first_line_indent = Inches(-0.22)
            p_li.paragraph_format.line_spacing = 1.35 if in_references else 1.5
            p_li.paragraph_format.space_after = Pt(4)
            emit_formatted_runs(p_li, f"{num_m.group(1)}. {num_m.group(2)}", base_pt=10.5 if in_references else 11.5)
            i += 1
            continue

        # Centered equation lines ending in (1) .. (9)
        if re.search(r"\(\d+\)\s*$", st):
            p_eq = doc.add_paragraph()
            p_eq.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_eq.paragraph_format.space_before = Pt(4)
            p_eq.paragraph_format.space_after = Pt(6)
            emit_formatted_runs(p_eq, st, base_pt=11.5)
            i += 1
            continue

        # Standard prose paragraph
        p_body = doc.add_paragraph()
        p_body.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p_body.paragraph_format.line_spacing = 2.0
        p_body.paragraph_format.space_after = Pt(6)
        emit_formatted_runs(p_body, st, base_pt=12.0)
        i += 1

    out_docx.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_docx))
    print(f"[build_manuscript_docx] Saved {out_docx} ({len(doc.paragraphs)} paragraphs, {len(doc.tables)} tables, {len(doc.inline_shapes)} embedded figures)", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Build NCG-Net Phase 2 Manuscript DOCX")
    parser.add_argument("--md", type=Path, default=MD_PATH, help="Input manuscript markdown path")
    parser.add_argument("--out", type=Path, default=DOCX_OUT, help="Output manuscript DOCX path")
    args = parser.parse_args()
    build_docx(md_path=args.md, out_docx=args.out)


if __name__ == "__main__":
    main()
