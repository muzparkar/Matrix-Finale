"""
KB Agent — Main Pipeline Orchestrator
======================================
End-to-end pipeline:
  PDF → Parse → Chunk → Refine (LLM) → Generate Docx files

Usage:
  python run_pipeline.py --pdf <input.pdf> \
                         --output <output_dir> \
                         [--instructions "custom prompt text"] \
                         [--no-semantic-merge] \
                         [--no-llm]

Mac M2 8GB friendly:
  - Uses Qwen2.5:3b via local Ollama (must be running)
  - Embeddings via nomic-embed-text (optional)
  - All processing is sequential (no GPU needed)
  - Intermediate results are cached as JSON (safe resume)
"""

import argparse
import json
import os
import sys
import time

# Add src directory to path
#sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from step1_parse_pdf import parse_pdf, save_parsed, load_parsed
from step2_chunk import chunk_pages, save_chunks, load_chunks
from step3_refine import refine_chunks, save_refined, load_refined
from step4_generate_docx import generate_all_docx


def run_pipeline(
    pdf_path: str,
    output_dir: str,
    extra_instructions: str = "",
    use_semantic_merge: bool = True,
    use_llm: bool = True,
    force_reparse: bool = False,
    force_rechunk: bool = False,
    force_rerefine: bool = False,
):
    """Run the complete KB Agent pipeline."""
    start_time = time.time()

    # ── Validate input
    if not os.path.exists(pdf_path):
        print(f"[Pipeline] ERROR: PDF not found: {pdf_path}")
        sys.exit(1)

    # ── Setup directories
    os.makedirs(output_dir, exist_ok=True)
    temp_dir = os.path.join(output_dir, "_temp")
    images_dir = os.path.join(temp_dir, "images")
    os.makedirs(temp_dir, exist_ok=True)
    os.makedirs(images_dir, exist_ok=True)

    parsed_json = os.path.join(temp_dir, "parsed_pages.json")
    chunks_json = os.path.join(temp_dir, "chunks.json")
    refined_json = os.path.join(temp_dir, "refined_chunks.json")
    docx_dir     = os.path.join(output_dir, "articles")

    print("=" * 60)
    print("  KB Agent — PDF to Knowledge Articles")
    print("=" * 60)
    print(f"  Input:   {pdf_path}")
    print(f"  Output:  {output_dir}")
    print(f"  LLM:     {'Qwen2.5:3b (Ollama)' if use_llm else 'DISABLED (raw text)'}")
    print(f"  Embed:   {'nomic-embed-text (Ollama)' if use_semantic_merge else 'DISABLED'}")
    print("=" * 60)

    # ──────────────────────────────────────────────
    # STEP 1: PARSE
    # ──────────────────────────────────────────────
    print("\n[STEP 1] PDF Parsing & Extraction")
    print("-" * 40)

    if os.path.exists(parsed_json) and not force_reparse:
        print(f"  ✓ Using cached parse result: {parsed_json}")
        pages_data = load_parsed(parsed_json)
    else:
        pages_data = parse_pdf(pdf_path, images_dir=images_dir)
        save_parsed(pages_data, parsed_json)

    total_chars = sum(p["char_count"] for p in pages_data)
    print(f"  Pages: {len(pages_data)} | Total chars: {total_chars:,}")

    # ──────────────────────────────────────────────
    # STEP 2: CHUNK
    # ──────────────────────────────────────────────
    print("\n[STEP 2] Semantic Chunking")
    print("-" * 40)

    if os.path.exists(chunks_json) and not force_rechunk:
        print(f"  ✓ Using cached chunks: {chunks_json}")
        chunks = load_chunks(chunks_json)
    else:
        chunks = chunk_pages(pages_data, use_semantic_merge=use_semantic_merge)
        save_chunks(chunks, chunks_json)

    print(f"  Chunks produced: {len(chunks)}")
    for ch in chunks:
        print(f"    [{ch['chunk_id']:02d}] '{ch['title'][:55]}' "
              f"| pages={ch['source_pages']} | {ch['char_count']:,} chars")

    # ──────────────────────────────────────────────
    # STEP 3: REFINE
    # ──────────────────────────────────────────────
    print("\n[STEP 3] Content Refinement (LLM)")
    print("-" * 40)

    if os.path.exists(refined_json) and not force_rerefine:
        print(f"  ✓ Using cached refined chunks: {refined_json}")
        refined = load_refined(refined_json)
    else:
        if use_llm:
            refined = refine_chunks(chunks, extra_instructions=extra_instructions)
        else:
            # Passthrough: create minimal refined chunks without LLM
            print("  LLM disabled — creating passthrough refined chunks.")
            refined = []
            for ch in chunks:
                refined.append({
                    "chunk_id": ch["chunk_id"],
                    "title": ch["title"],
                    "language": "mixed",
                    "sections": {
                        "service_description": ch["text"],
                        "eligibility_criteria": "",
                        "required_documents": "",
                        "fees": "",
                        "service_steps": "",
                        "additional_info": "\n\n".join(ch.get("tables", [])),
                    },
                    "raw_refined": ch["text"],
                    "tables_md": ch.get("tables", []),
                    "image_paths": ch.get("image_paths", []),
                    "source_pages": ch.get("source_pages", []),
                    "char_count": ch["char_count"],
                })
        save_refined(refined, refined_json)

    print(f"  Refined chunks: {len(refined)}")

    # ──────────────────────────────────────────────
    # STEP 4: GENERATE DOCX
    # ──────────────────────────────────────────────
    print("\n[STEP 4] Generating Word Documents")
    print("-" * 40)

    output_paths = generate_all_docx(refined, docx_dir)

    # ──────────────────────────────────────────────
    # SUMMARY
    # ──────────────────────────────────────────────
    elapsed = time.time() - start_time
    print("\n" + "=" * 60)
    print("  PIPELINE COMPLETE")
    print("=" * 60)
    print(f"  ⏱  Time:          {elapsed:.1f}s")
    print(f"  📄 Input pages:   {len(pages_data)}")
    print(f"  🗂  Chunks:        {len(chunks)}")
    print(f"  📝 Word files:    {len(output_paths)}")
    print(f"  📁 Output dir:    {docx_dir}/")
    print()
    for p in output_paths:
        size_kb = os.path.getsize(p) // 1024
        print(f"     {os.path.basename(p)} ({size_kb} KB)")
    print("=" * 60)

    return output_paths


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="KB Agent — Convert PDF to Knowledge Articles (Word Docs)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Full pipeline with Ollama LLM:
  python run_pipeline.py --pdf doc.pdf --output ./output

  # With custom instructions:
  python run_pipeline.py --pdf doc.pdf --output ./output \\
      --instructions "Focus on step-by-step procedures. Emphasise eligibility."

  # Skip LLM (offline/fast mode):
  python run_pipeline.py --pdf doc.pdf --output ./output --no-llm

  # Force re-process all stages:
  python run_pipeline.py --pdf doc.pdf --output ./output \\
      --force-reparse --force-rechunk --force-rerefine

Prerequisites:
  pip install pdfplumber pytesseract pillow python-docx requests
  # Optional for OCR fallback:
  pip install pdf2image
  # Ollama with models pulled:
  ollama pull qwen2.5:3b
  ollama pull nomic-embed-text
  ollama serve
        """
    )

    parser.add_argument("--pdf", required=True, help="Path to input PDF file")
    parser.add_argument("--output", default="./kb_output",
                        help="Output directory (default: ./kb_output)")
    parser.add_argument("--instructions", default="",
                        help="Additional prompt instructions for the LLM")
    parser.add_argument("--no-semantic-merge", action="store_true",
                        help="Disable embedding-based semantic merging of chunks")
    parser.add_argument("--no-llm", action="store_true",
                        help="Skip LLM refinement (faster, less polished output)")
    parser.add_argument("--force-reparse",  action="store_true",
                        help="Re-parse PDF even if cached result exists")
    parser.add_argument("--force-rechunk",  action="store_true",
                        help="Re-chunk even if cached result exists")
    parser.add_argument("--force-rerefine", action="store_true",
                        help="Re-run LLM refinement even if cached result exists")
    parser.add_argument("--ollama-host", default="http://localhost:11434",
                        help="Ollama API base URL (default: http://localhost:11434)")

    args = parser.parse_args()

    # Set Ollama host globally
    os.environ["OLLAMA_HOST"] = args.ollama_host

    run_pipeline(
        pdf_path=args.pdf,
        output_dir=args.output,
        extra_instructions=args.instructions,
        use_semantic_merge=not args.no_semantic_merge,
        use_llm=not args.no_llm,
        force_reparse=args.force_reparse,
        force_rechunk=args.force_rechunk,
        force_rerefine=args.force_rerefine,
    )


if __name__ == "__main__":
    main()