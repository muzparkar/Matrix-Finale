"""
STEP 2 — Semantic Chunking
============================
Takes parsed page data and groups pages/sections into topic-coherent chunks.

Strategy (no GPU required, runs on M2 8GB):
  1. Detect headings from font-size heuristics & regex patterns (H1/H2/H3).
  2. Use heading boundaries as primary split points.
  3. Merge very short sections into their preceding chunk.
  4. If embedding model is available (nomic-embed-text via Ollama), do a
     semantic similarity pass to merge topically identical small chunks.
  5. Each chunk carries its source pages, raw text, tables, image paths.

Output: list of Chunk dicts saved as JSON.
"""

import json
import re
import os
import requests
from typing import Optional

# ──────────────────────────────────────────────
# HEADING DETECTION
# ──────────────────────────────────────────────

# ── HEADING DETECTION ──
HEADING_PATTERNS = [
    # Numbered sections e.g. "1.", "1.1", "2.3.4"
    re.compile(r'^\s*(\d{1,2})(\.\d{1,2}){0,2}\.?\s+\S'),
    # ALL-CAPS lines (English) – require at least 3 words
    re.compile(r'^[A-Z][A-Z\s\-]{4,}\s+[A-Z]'),
    # Keyword starters – keep only confident ones
    re.compile(r'^(Introduction|Overview|Background|Section|Chapter|Conclusion|Summary|'
               r'المقدمة|نظرة عامة|الخلاصة|الفصل|القسم|مقدمة)', re.IGNORECASE),
]
# Remove the Arabic generic pattern – it catches too many things.

MIN_HEADING_CHAR_THRESH = 5
MAX_HEADING_CHAR_THRESH = 120
MIN_CHUNK_CHARS = 1200   # increase from 800
MAX_CHUNK_CHARS = 6000  # no change needed


def _is_heading(line: str) -> bool:
    line = line.strip()
    if not (MIN_HEADING_CHAR_THRESH <= len(line) <= MAX_HEADING_CHAR_THRESH):
        return False
    for pat in HEADING_PATTERNS:
        if pat.match(line):
            return True
    return False


def _detect_headings_in_text(text: str) -> list[tuple[int, str]]:
    """Return list of (char_offset, heading_text) within `text`."""
    hits = []
    pos = 0
    for line in text.split('\n'):
        if _is_heading(line):
            hits.append((pos, line.strip()))
        pos += len(line) + 1  # +1 for '\n'
    return hits


# ──────────────────────────────────────────────
# EMBEDDING (optional, via Ollama)
# ──────────────────────────────────────────────

OLLAMA_BASE = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
EMBED_MODEL = "nomic-embed-text:latest"


def _get_embedding(text: str) -> Optional[list[float]]:
    """Call Ollama embed endpoint. Returns None if unavailable."""
    try:
        resp = requests.post(
            f"{OLLAMA_BASE}/api/embeddings",
            json={"model": EMBED_MODEL, "prompt": text[:2000]},
            timeout=30,
        )
        if resp.status_code == 200:
            return resp.json().get("embedding")
    except Exception:
        pass
    return None


def _cosine(a: list[float], b: list[float]) -> float:
    import math
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def _semantic_merge(chunks: list[dict], sim_threshold: float = 0.92) -> list[dict]:
    """
    Merge adjacent chunks that are semantically very similar.
    Only runs if Ollama embedding endpoint is available.
    """
    if len(chunks) <= 1:
        return chunks

    # Test if Ollama is available
    test_emb = _get_embedding("test")
    if test_emb is None:
        print("[Chunker] Ollama embedding not available — skipping semantic merge.")
        return chunks

    print(f"[Chunker] Running semantic merge with {EMBED_MODEL} ...")
    embeddings = []
    for ch in chunks:
        emb = _get_embedding(ch["text"][:2000])
        embeddings.append(emb)

    merged = [chunks[0]]
    merged_embs = [embeddings[0]]

    for i in range(1, len(chunks)):
        if merged_embs[-1] is not None and embeddings[i] is not None:
            sim = _cosine(merged_embs[-1], embeddings[i])
        else:
            sim = 0.0

        if sim >= sim_threshold and len(merged[-1]["text"]) < MAX_CHUNK_CHARS:
            # Merge into previous
            prev = merged[-1]
            curr = chunks[i]
            prev["text"] += "\n\n" + curr["text"]
            prev["tables"].extend(curr["tables"])
            prev["image_paths"].extend(curr["image_paths"])
            prev["source_pages"].extend(curr["source_pages"])
            prev["title"] = prev["title"] or curr["title"]
            # Re-embed merged
            new_emb = _get_embedding(prev["text"][:2000])
            merged_embs[-1] = new_emb
        else:
            merged.append(chunks[i])
            merged_embs.append(embeddings[i])

    print(f"[Chunker] After semantic merge: {len(chunks)} → {len(merged)} chunks.")
    return merged


# ──────────────────────────────────────────────
# CORE CHUNKING
# ──────────────────────────────────────────────

def _make_chunk(title: str, pages: list[int], text: str,
                tables: list, image_paths: list) -> dict:
    return {
        "title": title,
        "source_pages": pages,
        "text": text.strip(),
        "tables": tables,
        "image_paths": image_paths,
        "char_count": len(text),
    }


def chunk_pages(pages_data: list[dict],
                use_semantic_merge: bool = True,
                sim_threshold: float = 0.88) -> list[dict]:
    """
    Group parsed pages into coherent topic chunks.

    Returns list of Chunk dicts.
    """

    # ── Helper: extract top-level section number from a heading string.
    # "5.1 Something" → "5", "2.3.4 Something" → "2", "Introduction" → None
    def _parent_section(heading: str) -> Optional[str]:
        m = re.match(r'^\s*(\d{1,2})(\.\d{1,2})*', heading)
        return m.group(1) if m else None

    # ── Returns True when new_heading is a subsection of (or same section as)
    # the current chunk heading — meaning we should NOT split.
    def _same_parent(current_title: str, new_heading: str) -> bool:
        cp = _parent_section(current_title)
        np = _parent_section(new_heading)
        # If both are numbered and share the same top-level number → same group
        if cp is not None and np is not None:
            return cp == np
        return False

    chunks: list[dict] = []

    current_title = "Introduction"
    current_pages: list[int] = []
    current_text = ""
    current_tables: list = []
    current_images: list = []

    for page in pages_data:
        pnum = page["page_num"]
        text = page["text"]
        tables = page.get("tables", [])
        images = page.get("image_paths", [])

        # Detect a heading at the top of this page (first 5 lines)
        first_lines = text.strip().split('\n')[:5]
        detected_heading = None
        for line in first_lines:
            if _is_heading(line):
                detected_heading = line.strip()
                break

        # Scan mid-page for heading splits
        heading_hits = _detect_headings_in_text(text)

        if detected_heading and current_text.strip():
            # ── Only split if the new heading starts a genuinely new section.
            # Subsections of the current section are absorbed, not split.
            if _same_parent(current_title, detected_heading):
                # Same parent → accumulate; keep the higher-level title
                if current_text:
                    current_text += "\n\n" + text
                else:
                    current_text = text
                current_pages.append(pnum)
                current_tables.extend(tables)
                current_images.extend(images)
            else:
                # New top-level section → commit current chunk, start fresh
                chunks.append(_make_chunk(
                    current_title, current_pages,
                    current_text, current_tables, current_images
                ))
                current_title = detected_heading
                current_pages = [pnum]
                current_text = text
                current_tables = list(tables)
                current_images = list(images)

        elif len(heading_hits) > 1:
            # Multiple headings on this page — only split on parent-section changes.
            segments = []
            prev_offset = 0
            prev_heading = current_title

            for offset, heading in heading_hits:
                seg_text = text[prev_offset:offset].strip()
                segments.append((prev_heading, seg_text))
                prev_heading = heading
                prev_offset = offset
            segments.append((prev_heading, text[prev_offset:].strip()))

            for seg_title, seg_text in segments:
                if not seg_text:
                    continue

                if not current_text.strip():
                    # Starting fresh
                    current_text = seg_text
                    current_title = seg_title
                    continue

                if _same_parent(current_title, seg_title):
                    # Same section family → keep accumulating
                    current_text += "\n\n" + seg_text
                    # Preserve the more general title (shorter / fewer dots)
                    if current_title.count('.') > seg_title.count('.'):
                        current_title = seg_title
                else:
                    # New top-level section → commit and start fresh
                    chunks.append(_make_chunk(
                        current_title, current_pages + [pnum],
                        current_text, current_tables, current_images
                    ))
                    current_title = seg_title
                    current_pages = [pnum]
                    current_text = seg_text
                    current_tables = []
                    current_images = []

            current_pages.append(pnum)
            current_tables.extend(tables)
            current_images.extend(images)

        else:
            # No heading detected — continue accumulating into current chunk
            if current_text:
                current_text += "\n\n" + text
            else:
                current_text = text
            current_pages.append(pnum)
            current_tables.extend(tables)
            current_images.extend(images)

    # Flush last chunk
    if current_text.strip():
        chunks.append(_make_chunk(
            current_title, current_pages,
            current_text, current_tables, current_images
        ))

    # ── Merge tiny chunks upward – two backward passes
    def _merge_once(chunks_list):
        merged_list = []
        for ch in chunks_list:
            if merged_list and ch["char_count"] < MIN_CHUNK_CHARS:
                prev_ch = merged_list[-1]
                prev_ch["text"] += "\n\n" + ch["text"]
                prev_ch["tables"].extend(ch["tables"])
                prev_ch["image_paths"].extend(ch["image_paths"])
                prev_ch["source_pages"].extend(ch["source_pages"])
                prev_ch["char_count"] = len(prev_ch["text"])
            else:
                merged_list.append(ch)
        return merged_list

    merged = _merge_once(chunks)
    merged = _merge_once(merged)

    # ── Forward pass: absorb any remaining tiny chunks into the NEXT chunk
    # (catches orphaned trailing subsections that had no successor to merge into)
    forward_merged: list[dict] = []
    i = 0
    while i < len(merged):
        ch = merged[i]
        if ch["char_count"] < MIN_CHUNK_CHARS and i + 1 < len(merged):
            nxt = merged[i + 1]
            nxt["text"] = ch["text"] + "\n\n" + nxt["text"]
            nxt["tables"] = ch["tables"] + nxt["tables"]
            nxt["image_paths"] = ch["image_paths"] + nxt["image_paths"]
            nxt["source_pages"] = ch["source_pages"] + nxt["source_pages"]
            nxt["char_count"] = len(nxt["text"])
            # Keep the forward chunk's title (it's the more meaningful heading)
        else:
            forward_merged.append(ch)
        i += 1
    merged = forward_merged

    # Merge the very first chunk (cover page) if it's tiny
    if len(merged) > 1 and merged[0]["char_count"] < 500:
        merged[1]["text"] = merged[0]["text"] + "\n\n" + merged[1]["text"]
        merged[1]["tables"].extend(merged[0]["tables"])
        merged[1]["image_paths"].extend(merged[0]["image_paths"])
        merged[1]["source_pages"].extend(merged[0]["source_pages"])
        merged[1]["char_count"] = len(merged[1]["text"])
        merged.pop(0)

    print(f"[Chunker] After merging: {len(merged)} chunks.")

    # ── Optional semantic merge
    if use_semantic_merge:
        merged = _semantic_merge(merged, sim_threshold=sim_threshold)

    # ── Assign sequential IDs
    for idx, ch in enumerate(merged):
        ch["chunk_id"] = idx + 1
        ch["source_pages"] = sorted(set(ch["source_pages"]))

    return merged


def save_chunks(chunks: list[dict], out_path: str):
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    print(f"[Chunker] Saved {len(chunks)} chunks → {out_path}")


def load_chunks(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("Usage: python step2_chunk.py <parsed.json> <chunks.json>")
        sys.exit(1)
    pages = json.load(open(sys.argv[1], encoding="utf-8"))
    chunks = chunk_pages(pages)
    save_chunks(chunks, sys.argv[2])
    for ch in chunks:
        print(f"  Chunk {ch['chunk_id']:02d}: '{ch['title'][:60]}' "
              f"| pages={ch['source_pages']} | chars={ch['char_count']}")