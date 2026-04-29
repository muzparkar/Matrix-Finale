"""
STEP 4 — Word Document Generator (Dynamic)
============================================
Converts each refined chunk into a formatted, standalone .docx file.

Each output document contains:
  - Title (H1)
  - Metadata banner (source pages, language, ID, date)
  - Dynamic sections — exactly what the LLM produced, no forced structure
  - Tables formatted professionally
  - Images embedded inline
  - Footer with document ID and page reference

Design principles:
  - Clean, professional government document style
  - RTL-aware (Arabic content gets RTL paragraph direction)
  - Self-contained (all images embedded, no external refs)
  - LLM-driven sections — no hardcoded 6-section template
"""

import os
import re
import json
from datetime import datetime
from docx import Document
from docx.shared import Pt, Inches, RGBColor, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

# ──────────────────────────────────────────────
# COLOUR PALETTE (Qatar Digital Factory style)
# ──────────────────────────────────────────────
COLOR_PRIMARY   = RGBColor(0x78, 0x00, 0x00)   # dark maroon
COLOR_SECONDARY = RGBColor(0x44, 0x44, 0x44)   # dark gray
COLOR_ACCENT    = RGBColor(0xB8, 0x00, 0x00)   # medium maroon
COLOR_WHITE     = RGBColor(0xFF, 0xFF, 0xFF)
COLOR_BORDER    = RGBColor(0xCC, 0xCC, 0xCC)
COLOR_BG_LIGHT  = "F5F0F0"
COLOR_BG_HEADER = "780000"
COLOR_BG_ALT    = "F9F0F0"


# ──────────────────────────────────────────────
# XML HELPERS
# ──────────────────────────────────────────────

def _set_cell_bg(cell, hex_color: str):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:val'), 'clear')
    shd.set(qn('w:color'), 'auto')
    shd.set(qn('w:fill'), hex_color)
    tcPr.append(shd)


def _set_para_rtl(para):
    """Set paragraph direction to RTL for Arabic text."""
    pPr = para._p.get_or_add_pPr()
    bidi = OxmlElement('w:bidi')
    pPr.append(bidi)


def _set_cell_borders(cell):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    tcBorders = OxmlElement('w:tcBorders')
    for edge in ('top', 'left', 'bottom', 'right'):
        el = OxmlElement(f'w:{edge}')
        el.set(qn('w:val'), 'single')
        el.set(qn('w:sz'), '4')
        el.set(qn('w:space'), '0')
        el.set(qn('w:color'), 'CCCCCC')
        tcBorders.append(el)
    tcPr.append(tcBorders)


# ──────────────────────────────────────────────
# DOCUMENT SETUP
# ──────────────────────────────────────────────

def _setup_document(doc: Document):
    section = doc.sections[0]
    section.page_width  = Cm(21.0)
    section.page_height = Cm(29.7)
    section.left_margin   = Cm(2.5)
    section.right_margin  = Cm(2.5)
    section.top_margin    = Cm(2.0)
    section.bottom_margin = Cm(2.0)

    style = doc.styles['Normal']
    font = style.font
    font.name = 'Arial'
    font.size = Pt(11)
    font.color.rgb = COLOR_SECONDARY
    style.paragraph_format.space_after = Pt(6)

    h1 = doc.styles['Heading 1']
    h1.font.name = 'Arial'
    h1.font.size = Pt(20)
    h1.font.bold = True
    h1.font.color.rgb = COLOR_PRIMARY
    h1.paragraph_format.space_after = Pt(8)

    h2 = doc.styles['Heading 2']
    h2.font.name = 'Arial'
    h2.font.size = Pt(14)
    h2.font.bold = True
    h2.font.color.rgb = COLOR_ACCENT
    h2.paragraph_format.space_before = Pt(16)
    h2.paragraph_format.space_after  = Pt(4)

    h3 = doc.styles['Heading 3']
    h3.font.name = 'Arial'
    h3.font.size = Pt(12)
    h3.font.bold = True
    h3.font.color.rgb = COLOR_SECONDARY
    h3.paragraph_format.space_before = Pt(10)
    h3.paragraph_format.space_after  = Pt(2)


# ──────────────────────────────────────────────
# LANGUAGE HELPERS
# ──────────────────────────────────────────────

def _is_arabic(text: str) -> bool:
    if not text:
        return False
    arabic_chars = sum(1 for c in text if '\u0600' <= c <= '\u06FF')
    return arabic_chars > len(text) * 0.3


def _is_rtl(text: str) -> bool:
    """Check if text is predominantly RTL (Arabic, etc)."""
    if not text:
        return False
    rtl_chars = sum(1 for c in text if '\u0600' <= c <= '\u06FF' or '\u0590' <= c <= '\u05FF')
    return rtl_chars > len(text) * 0.3


# ──────────────────────────────────────────────
# CONTENT RENDERERS
# ──────────────────────────────────────────────

def _add_paragraph(doc: Document, text: str, style: str = 'Normal', bold: bool = False, italic: bool = False):
    """Add a paragraph with automatic RTL/LTR detection."""
    if not text.strip():
        return
    para = doc.add_paragraph(style=style)
    run = para.add_run(text.strip())
    run.font.name = 'Arial'
    run.font.size = Pt(11)
    run.bold = bold
    run.italic = italic
    
    if _is_rtl(text):
        para.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        _set_para_rtl(para)
    
    return para


def _add_heading_section(doc: Document, title: str):
    """Add an H2 section heading with RTL awareness."""
    para = doc.add_heading(title.strip(), level=2)
    if _is_rtl(title):
        para.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    return para


def _add_content_block(doc: Document, text: str):
    """
    Smart content renderer — detects bold step headers (**Step N:**),
    numbered lists, bullets, and plain text. Handles RTL automatically.
    """
    if not text.strip():
        return

    lines = text.strip().split('\n')

    step_pattern = re.compile(r'^(\d+|[١-٩٠]+)[.\-\)]\s*(.*)')
    bullet_pattern = re.compile(r'^[-•\*]\s+(.*)')
    bold_header_pattern = re.compile(r'^\*\*.+\*\*')

    steps = []
    bullets = []
    plain_lines = []

    for line in lines:
        line_stripped = line.strip()
        if not line_stripped:
            _flush_steps(doc, steps); steps = []
            _flush_bullets(doc, bullets); bullets = []
            _flush_plain_text(doc, plain_lines); plain_lines = []
            continue

        if bold_header_pattern.match(line_stripped):
            _flush_steps(doc, steps); steps = []
            _flush_bullets(doc, bullets); bullets = []
            _flush_plain_text(doc, plain_lines); plain_lines = []
            # Render bold step title inline
            text_inner = re.sub(r'\*\*(.+?)\*\*', r'\1', line_stripped).strip()
            para = doc.add_paragraph()
            run = para.add_run(text_inner)
            run.bold = True
            run.font.name = 'Arial'
            run.font.size = Pt(11)
            run.font.color.rgb = COLOR_PRIMARY
            para.paragraph_format.space_before = Pt(8)
            para.paragraph_format.space_after = Pt(2)
            if _is_rtl(text_inner):
                para.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.RIGHT
                _set_para_rtl(para)
            continue

        step_match = step_pattern.match(line_stripped)
        bullet_match = bullet_pattern.match(line_stripped)

        if step_match:
            if bullets or plain_lines:
                _flush_blocks(doc, bullets, plain_lines)
                bullets, plain_lines = [], []
            steps.append(step_match.group(2).strip())
        elif bullet_match:
            if plain_lines:
                _flush_plain_text(doc, plain_lines)
                plain_lines = []
            bullets.append(bullet_match.group(1).strip())
        else:
            if steps:
                _flush_steps(doc, steps); steps = []
            if bullets:
                _flush_bullets(doc, bullets); bullets = []
            plain_lines.append(line_stripped)

    # Flush remaining
    _flush_steps(doc, steps)
    _flush_bullets(doc, bullets)
    _flush_plain_text(doc, plain_lines)




def _flush_steps(doc: Document, steps: list):
    if not steps:
        return
    for step in steps:
        para = doc.add_paragraph(style='List Number')
        run = para.add_run(step)
        run.font.name = 'Arial'
        run.font.size = Pt(11)
        if _is_rtl(step):
            para.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            _set_para_rtl(para)
        para.paragraph_format.space_after = Pt(4)


def _flush_bullets(doc: Document, bullets: list):
    if not bullets:
        return
    for bullet in bullets:
        para = doc.add_paragraph(style='List Bullet')
        run = para.add_run(bullet)
        run.font.name = 'Arial'
        run.font.size = Pt(11)
        if _is_rtl(bullet):
            para.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            _set_para_rtl(para)


def _flush_plain_text(doc: Document, lines: list):
    if not lines:
        return
    text = ' '.join(lines)
    _add_paragraph(doc, text)


def _parse_raw_markdown_sections(raw: str) -> dict:
    """
    Parse a markdown string with ## headings into sections dict.
    Falls back to {"content": raw} if no headings found.
    """
    parts = re.split(r'\n(?=##\s)', "\n" + raw.strip())
    sections = {}
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if part.startswith("## ") or part.startswith("##\t"):
            lines = part.split('\n', 1)
            heading = lines[0].lstrip('#').strip()
            body = lines[1].strip() if len(lines) > 1 else ""
            if heading and body:
                sections[heading] = body
        elif not sections:
            # preamble before first heading
            sections["Overview"] = part
    return sections if sections else {"content": raw}


def _add_bold_step_line(doc: Document, line: str):
    """Render a **Step N: Title** bold line as a heading-3-style paragraph."""
    # Strip surrounding ** markers
    text = re.sub(r'\*\*(.+?)\*\*', r'\1', line).strip()
    para = doc.add_paragraph()
    run = para.add_run(text)
    run.bold = True
    run.font.name = 'Arial'
    run.font.size = Pt(11)
    run.font.color.rgb = COLOR_PRIMARY
    para.paragraph_format.space_before = Pt(8)
    para.paragraph_format.space_after = Pt(2)
    if _is_rtl(text):
        para.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        _set_para_rtl(para)


# ──────────────────────────────────────────────
# TABLE RENDERER
# ──────────────────────────────────────────────

def _add_table(doc: Document, md_table: str):
    """Convert markdown table to a formatted Word table."""
    rows = [r.strip() for r in md_table.strip().split('\n')
            if r.strip() and not re.match(r'^[\|\-\s:]+$', r)]
    if not rows:
        return

    parsed = []
    for row in rows:
        cells = [c.strip() for c in row.strip('|').split('|')]
        parsed.append(cells)

    if not parsed or len(parsed) < 2:
        return

    num_cols = max(len(r) for r in parsed)
    tbl = doc.add_table(rows=len(parsed), cols=num_cols)
    tbl.style = 'Table Grid'
    tbl.alignment = WD_TABLE_ALIGNMENT.LEFT

    for r_idx, row_data in enumerate(parsed):
        for c_idx, cell_text in enumerate(row_data):
            if c_idx >= num_cols:
                break
            cell = tbl.cell(r_idx, c_idx)
            _set_cell_borders(cell)

            para = cell.paragraphs[0]
            run = para.add_run(cell_text if cell_text else "")
            run.font.size = Pt(10)

            if r_idx == 0:
                _set_cell_bg(cell, COLOR_BG_HEADER)
                run.font.bold = True
                run.font.color.rgb = COLOR_WHITE
            else:
                if r_idx % 2 == 0:
                    _set_cell_bg(cell, COLOR_BG_ALT)
                if _is_rtl(cell_text):
                    para.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.RIGHT

    doc.add_paragraph()


# ──────────────────────────────────────────────
# IMAGE RENDERER
# ──────────────────────────────────────────────

def _add_image(doc: Document, img_path: str, caption: str = ""):
    """Embed image with caption. Skips missing files."""
    if not os.path.exists(img_path):
        return
    try:
        para = doc.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = para.add_run()
        run.add_picture(img_path, width=Inches(5.0))

        if caption:
            cap_para = doc.add_paragraph(caption)
            cap_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            cap_run = cap_para.runs[0] if cap_para.runs else cap_para.add_run(caption)
            cap_run.font.size = Pt(9)
            cap_run.font.italic = True
            cap_run.font.color.rgb = COLOR_BORDER

        doc.add_paragraph()
    except Exception as e:
        print(f"  [DocxGen] Warning: could not embed image {img_path}: {e}")


# ──────────────────────────────────────────────
# METADATA BANNER
# ──────────────────────────────────────────────

def _add_metadata_banner(doc: Document, chunk: dict):
    """Add a small colored metadata box at top of document."""
    lang_map = {
        "ar": "Arabic / العربية",
        "en": "English",
        "mixed": "Bilingual / ثنائي اللغة"
    }
    lang_label = lang_map.get(chunk.get("language", "en"), "English")
    pages = chunk.get("source_pages", [])
    pages_str = f"{pages[0]}–{pages[-1]}" if len(pages) > 1 else str(pages[0]) if pages else "N/A"

    meta_left = [
        f"Source Pages: {pages_str}",
        f"Language: {lang_label}",
    ]
    meta_right = [
        f"Document ID: KB-{chunk.get('chunk_id', '?'):03d}",
        f"Generated: {datetime.now().strftime('%Y-%m-%d')}",
    ]

    tbl = doc.add_table(rows=1, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.LEFT
    tbl.style = 'Table Grid'

    left_cell = tbl.cell(0, 0)
    right_cell = tbl.cell(0, 1)
    _set_cell_bg(left_cell, COLOR_BG_LIGHT)
    _set_cell_bg(right_cell, COLOR_BG_LIGHT)
    _set_cell_borders(left_cell)
    _set_cell_borders(right_cell)

    for line in meta_left:
        p = left_cell.add_paragraph(line)
        run = p.runs[0] if p.runs else p.add_run(line)
        run.font.size = Pt(9)
        run.font.color.rgb = COLOR_SECONDARY

    for line in meta_right:
        p = right_cell.add_paragraph(line)
        run = p.runs[0] if p.runs else p.add_run(line)
        run.font.size = Pt(9)
        run.font.color.rgb = COLOR_SECONDARY

    # Remove empty first paragraph in cells
    for cell in [left_cell, right_cell]:
        if cell.paragraphs and not cell.paragraphs[0].text:
            el = cell.paragraphs[0]._element
            el.getparent().remove(el)

    doc.add_paragraph()


def _add_horizontal_rule(doc):
    """Add a thin maroon horizontal line."""
    para = doc.add_paragraph()
    pPr = para._p.get_or_add_pPr()
    pBdr = OxmlElement('w:pBdr')
    bottom = OxmlElement('w:bottom')
    bottom.set(qn('w:val'), 'single')
    bottom.set(qn('w:sz'), '4')
    bottom.set(qn('w:space'), '1')
    bottom.set(qn('w:color'), '780000')
    pBdr.append(bottom)
    pPr.append(pBdr)
    para.paragraph_format.space_after = Pt(6)
    return para


# ──────────────────────────────────────────────
# SECTION TITLE KEYWORDS FOR SMART PLACEMENT
# ──────────────────────────────────────────────

STEPS_KEYWORDS = ['steps', 'service steps', 'procedure', 'process', 'how to',
                  'خطوات', 'الخطوات', 'خدمة', 'إجراءات', 'كيفية']

DESCRIPTION_KEYWORDS = ['description', 'overview', 'about', 'introduction',
                        'وصف', 'نظرة', 'مقدمة', 'عن', 'تعريف']

ELIGIBILITY_KEYWORDS = ['eligibility', 'criteria', 'who can', 'eligible',
                        'شروط', 'استحقاق', 'مؤهل', 'المستحقين']

DOCUMENTS_KEYWORDS = ['documents', 'required', 'documents needed',
                      'مستندات', 'وثائق', 'مطلوب', 'الأوراق']

FEES_KEYWORDS = ['fees', 'cost', 'price', 'payment', 'charge',
                 'رسوم', 'تكلفة', 'سعر', 'دفع']

ADDITIONAL_KEYWORDS = ['additional', 'notes', 'error', 'warning', 'note',
                       'معلومات', 'إضافية', 'ملاحظات', 'تنبيه', 'خطأ']


def _is_section_type(title: str, keywords: list) -> bool:
    """Check if a section title matches a category based on keywords."""
    title_lower = title.lower()
    return any(kw.lower() in title_lower for kw in keywords)


# ──────────────────────────────────────────────
# MAIN GENERATOR
# ──────────────────────────────────────────────

def generate_docx(refined_chunk: dict, output_path: str):
    """
    Generate a single .docx file from a refined chunk.
    Sections are rendered dynamically based on what the LLM produced.
    """
    doc = Document()
    _setup_document(doc)

    lang  = refined_chunk.get("language", "en")
    title = refined_chunk.get("title", "Knowledge Article")
    sections = refined_chunk.get("sections", {})
    tables_md = refined_chunk.get("tables_md", [])
    image_paths = refined_chunk.get("image_paths", [])

    # If LLM returned a single 'content' blob or 'raw_refined' with ## headings,
    # parse it into proper sections for better rendering
    flat_keys = set(sections.keys()) <= {"content", "Introduction"}
    if flat_keys:
        raw = refined_chunk.get("raw_refined", sections.get("content", ""))
        if raw:
            parsed = _parse_raw_markdown_sections(raw)
            if len(parsed) > 1:
                sections = parsed

    # ── Document Title
    title_para = doc.add_heading(title, level=1)
    if _is_rtl(title):
        title_para.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.RIGHT

    _add_horizontal_rule(doc)

    # ── Metadata banner
    _add_metadata_banner(doc, refined_chunk)

    # ── Render sections dynamically
    tables_placed = False
    images_placed = False

    for sec_title, content in sections.items():
        content = content.strip()
        
        # Skip truly empty sections
        if not content:
            continue
        
        # Skip placeholder content
        if content.lower() in ("not applicable.", "غير منطبق.", "n/a", "none", "لا يوجد"):
            continue

        # Clean the section title
        clean_title = sec_title.strip().strip('#').strip()
        if not clean_title:
            clean_title = "Information"

        # Add section heading
        _add_heading_section(doc, clean_title)

        # Render the content
        _add_content_block(doc, content)

        # Smart table placement: in description, eligibility, documents, fees, or additional info sections
        if not tables_placed and tables_md:
            if _is_section_type(clean_title, DESCRIPTION_KEYWORDS + ELIGIBILITY_KEYWORDS + 
                                               DOCUMENTS_KEYWORDS + FEES_KEYWORDS + ADDITIONAL_KEYWORDS):
                doc.add_paragraph()
                for md_tbl in tables_md:
                    if md_tbl.strip():
                        _add_table(doc, md_tbl)
                tables_placed = True

        # Smart image placement: in steps/procedure sections
        if not images_placed and image_paths:
            if _is_section_type(clean_title, STEPS_KEYWORDS):
                doc.add_paragraph()
                p = doc.add_paragraph()
                run = p.add_run("Reference Images:")
                run.bold = True
                run.font.size = Pt(11)
                run.font.color.rgb = COLOR_SECONDARY
                for idx, img_path in enumerate(image_paths):
                    _add_image(doc, img_path, caption=f"Figure {idx+1}")
                images_placed = True

    # ── Place unplaced tables at the end
    if not tables_placed and tables_md:
        _add_heading_section(doc, "Reference Tables" if lang == "en" else "جداول مرجعية")
        for md_tbl in tables_md:
            if md_tbl.strip():
                _add_table(doc, md_tbl)

    # ── Place unplaced images at the end
    if not images_placed and image_paths:
        _add_heading_section(doc, "Reference Images" if lang == "en" else "صور مرجعية")
        for idx, img_path in enumerate(image_paths):
            _add_image(doc, img_path, caption=f"Figure {idx+1}")

    # ── Footer
    section = doc.sections[0]
    footer = section.footer
    fp = footer.paragraphs[0] if footer.paragraphs else footer.add_paragraph()
    fp.clear()
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = fp.add_run(
        f"Knowledge Base Article | ID: KB-{refined_chunk.get('chunk_id', '?'):03d} | "
        f"Pages: {refined_chunk.get('source_pages', [])} | "
        f"Generated: {datetime.now().strftime('%Y-%m-%d')}"
    )
    run.font.size = Pt(8)
    run.font.color.rgb = COLOR_BORDER

    # ── Save
    doc.save(output_path)
    print(f"  [DocxGen] Saved → {output_path}")


def generate_all_docx(refined_chunks: list[dict], output_dir: str) -> list[str]:
    """
    Generate one .docx per refined chunk. Returns list of output paths.
    """
    os.makedirs(output_dir, exist_ok=True)
    output_paths = []

    for chunk in refined_chunks:
        chunk_id = chunk.get("chunk_id", 0)
        raw_title = chunk.get("title", f"article_{chunk_id}")
        safe_title = re.sub(r'[^\w\s-]', '', raw_title)[:50].strip().replace(' ', '_')
        fname = f"KB_{chunk_id:03d}_{safe_title}.docx"
        fpath = os.path.join(output_dir, fname)

        print(f"\n[DocxGen] Article {chunk_id}: '{chunk.get('title','')[:60]}'")
        try:
            generate_docx(chunk, fpath)
            output_paths.append(fpath)
        except Exception as e:
            print(f"  [DocxGen] ERROR generating {fname}: {e}")
            import traceback
            traceback.print_exc()

    print(f"\n[DocxGen] Generated {len(output_paths)} document(s) in '{output_dir}'")
    return output_paths


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("Usage: python step4_generate_docx.py <refined.json> <output_dir>")
        sys.exit(1)
    refined = json.load(open(sys.argv[1], encoding="utf-8"))
    paths = generate_all_docx(refined, sys.argv[2])
    print("\nOutput files:")
    for p in paths:
        print(f"  {p}")