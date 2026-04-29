"""
STEP 1 — PDF Parsing & Extraction
===================================
Uses pdfplumber for native text + pytesseract OCR fallback for scanned/image pages.
Extracts images, detects tables, preserves page structure metadata.

Output: structured list of PageData dicts saved as JSON.
"""

import os
import io
import json
import re
import pdfplumber
import pytesseract
from PIL import Image

# ── optional: pdf2image for high-quality page renders (used for OCR fallback)
try:
    from pdf2image import convert_from_path
    PDF2IMAGE_AVAILABLE = True
except ImportError:
    PDF2IMAGE_AVAILABLE = False


# ──────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────

def _clean_text(text: str) -> str:
    """Normalise whitespace, fix common ligature artifacts."""
    if not text:
        return ""
    text = re.sub(r'\r\n|\r', '\n', text)
    text = re.sub(r'[ \t]{2,}', ' ', text)
    # remove form-feed characters
    text = text.replace('\x0c', '\n')
    # collapse 3+ blank lines to 2
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def _is_mostly_blank(text: str, threshold: float = 0.05) -> bool:
    """Return True if the extracted text is negligible (likely a scanned page)."""
    if not text:
        return True
    alpha_count = sum(c.isalpha() for c in text)
    return (alpha_count / max(len(text), 1)) < threshold


def _extract_image_bytes(img_obj, page_images_dir: str, page_num: int, img_idx: int) -> str | None:
    """Save a pdfplumber image object to disk; return relative path or None."""
    try:
        # pdfplumber exposes raw bytes via stream
        raw = img_obj.get("stream", None)
        if raw is None:
            return None
        data = raw.get_data()
        ext = "png"
        fname = f"page{page_num:03d}_img{img_idx:02d}.{ext}"
        fpath = os.path.join(page_images_dir, fname)
        with open(fpath, "wb") as f:
            f.write(data)
        return fpath
    except Exception:
        return None


def _table_to_markdown(table: list[list]) -> str:
    """Convert a pdfplumber table (list of rows) to Markdown table string."""
    if not table:
        return ""
    rows = []
    header = table[0]
    rows.append("| " + " | ".join(str(c or "").strip() for c in header) + " |")
    rows.append("| " + " | ".join("---" for _ in header) + " |")
    for row in table[1:]:
        rows.append("| " + " | ".join(str(c or "").strip() for c in row) + " |")
    return "\n".join(rows)


def _ocr_page_image(pdf_path: str, page_num: int, lang: str = "ara+eng") -> str:
    """Render page to image and run Tesseract OCR. page_num is 0-indexed."""
    if PDF2IMAGE_AVAILABLE:
        images = convert_from_path(pdf_path, first_page=page_num + 1,
                                   last_page=page_num + 1, dpi=300)
        if images:
            return pytesseract.image_to_string(images[0], lang=lang)
    # Fallback: open with pdfplumber rasterize if possible
    return ""


# ──────────────────────────────────────────────
# MAIN FUNCTION
# ──────────────────────────────────────────────

def parse_pdf(pdf_path: str,
              images_dir: str = "temp_images",
              ocr_lang: str = "ara+eng",
              ocr_threshold: float = 0.05) -> list[dict]:
    """
    Parse a PDF and return a list of PageData dicts, one per page.

    Each PageData contains:
      - page_num        (int, 1-indexed)
      - text            (str, cleaned native text OR OCR fallback)
      - text_source     ('native' | 'ocr')
      - tables          (list of markdown table strings)
      - image_paths     (list of file paths to extracted images)
      - bbox_words      (list of {text, x0, y0, x1, y1} for layout hints)
      - char_count      (int)
    """
    os.makedirs(images_dir, exist_ok=True)
    pages_data = []

    with pdfplumber.open(pdf_path) as pdf:
        total = len(pdf.pages)
        print(f"[Parser] PDF has {total} page(s): {pdf_path}")

        for i, page in enumerate(pdf.pages):
            page_num = i + 1
            print(f"  [Parser] Processing page {page_num}/{total} ...", end=" ")

            # ── 1. Extract native text
            native_text = page.extract_text(x_tolerance=3, y_tolerance=3) or ""
            cleaned = _clean_text(native_text)

            # ── 2. Decide if we need OCR
            if _is_mostly_blank(cleaned, threshold=ocr_threshold):
                print("(OCR fallback)", end=" ")
                ocr_text = _ocr_page_image(pdf_path, i, lang=ocr_lang)
                final_text = _clean_text(ocr_text) if ocr_text else cleaned
                text_source = "ocr"
            else:
                final_text = cleaned
                text_source = "native"

            # ── 3. Extract tables
            table_strings = []
            try:
                tables = page.extract_tables()
                for tbl in tables:
                    md = _table_to_markdown(tbl)
                    if md:
                        table_strings.append(md)
            except Exception:
                pass

            # ── 4. Extract images
            image_paths = []
            try:
                page_images = page.images
                for idx, img_obj in enumerate(page_images):
                    fpath = _extract_image_bytes(img_obj, images_dir, page_num, idx)
                    if fpath:
                        image_paths.append(fpath)
            except Exception:
                pass

            # ── 5. Word-level bounding boxes (for layout analysis)
            bbox_words = []
            try:
                words = page.extract_words()
                for w in words[:200]:  # cap to avoid huge JSON
                    bbox_words.append({
                        "text": w["text"],
                        "x0": round(w["x0"], 1),
                        "y0": round(w["top"], 1),
                        "x1": round(w["x1"], 1),
                        "y1": round(w["bottom"], 1),
                    })
            except Exception:
                pass

            page_data = {
                "page_num": page_num,
                "text": final_text,
                "text_source": text_source,
                "tables": table_strings,
                "image_paths": image_paths,
                "bbox_words": bbox_words,
                "char_count": len(final_text),
            }
            pages_data.append(page_data)
            print(f"chars={len(final_text)}, tables={len(table_strings)}, imgs={len(image_paths)}")

    print(f"[Parser] Done. Extracted {len(pages_data)} pages.")
    return pages_data


def save_parsed(pages_data: list[dict], out_path: str):
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(pages_data, f, ensure_ascii=False, indent=2)
    print(f"[Parser] Saved parsed data → {out_path}")


def load_parsed(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("Usage: python step1_parse_pdf.py <input.pdf> <output.json> [images_dir]")
        sys.exit(1)
    pdf_path = sys.argv[1]
    out_json = sys.argv[2]
    imgs_dir = sys.argv[3] if len(sys.argv) > 3 else "temp_images"
    data = parse_pdf(pdf_path, images_dir=imgs_dir)
    save_parsed(data, out_json)