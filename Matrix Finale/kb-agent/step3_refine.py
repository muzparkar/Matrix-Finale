"""
STEP 3 — Content Refinement & Normalisation
=============================================
Sends each chunk to Qwen2.5:3b (via Ollama) with the KB team's prompt instructions.
The LLM rewrites, clarifies, and structures each chunk into a self-contained article.

Output schema per refined chunk:
  {
    "chunk_id": int,
    "title": str,
    "language": "ar" | "en" | "mixed",
    "sections": {
        "service_description": str,
        "eligibility_criteria": str,
        "required_documents": str,
        "fees": str,
        "service_steps": str,
        "additional_info": str,
    },
    "raw_refined": str,     # full LLM output (fallback)
    "tables_md": [str],     # original markdown tables (preserved)
    "image_paths": [str],
    "source_pages": [int],
  }
"""

import json
import os
import re
import time
import requests
from typing import Optional

OLLAMA_BASE = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
LLM_MODEL = os.environ.get("KB_LLM_MODEL", "qwen2.5:3b")


# ──────────────────────────────────────────────
# CHUNK GROUPING BY SECTION NUMBERS
# ──────────────────────────────────────────────

def _major_section_number(title: str) -> str:
    """Return the top‑level section number as a string, e.g. '2' for '2. ELIGIBILITY'."""
    m = re.match(r'^(\d{1,2})\.', title.strip())
    return m.group(1) if m else '0'   # '0' for cover/intro

def _rule_based_grouping(chunks: list[dict]) -> list[list[dict]]:
    """
    Group chunks into articles based on the top‑level section number
    found in their titles. Chunks without a number are appended to the
    previous article (or first article).
    """
    articles = {}
    for ch in chunks:
        sec = _major_section_number(ch.get("title", ""))
        articles.setdefault(sec, []).append(ch)

    # Sort by section number
    sorted_articles = [articles[k] for k in sorted(articles.keys(), key=lambda x: int(x))]

    # Merge groups that are too small into the previous group
    final_groups = []
    for group in sorted_articles:
        total_chars = sum(c["char_count"] for c in group)
        if final_groups and total_chars < 800 and final_groups[-1]:
            # merge with previous group
            final_groups[-1].extend(group)
        else:
            final_groups.append(group)

    return final_groups

def _is_table_broken(md_table: str) -> bool:
    """Return True if the markdown table seems corrupted or empty."""
    rows = [r.strip() for r in md_table.strip().split('\n') if r.strip()]
    if len(rows) < 2:                # need header + at least one row
        return True
    # If the first row has many empty columns, it's probably broken
    first_cells = [c.strip() for c in rows[0].strip('|').split('|')]
    if sum(1 for c in first_cells if c) <= 1:
        return True
    return False


def _deduplicate_bilingual(text: str) -> str:
    """
    If the same paragraph appears in both English and Arabic,
    keep only the English version (or Arabic if mostly Arabic).
    This is a heuristic – we keep the shorter lang for now.
    """
    paragraphs = text.split('\n\n')
    seen = set()
    clean = []
    for p in paragraphs:
        sig = p[:100].strip()
        if sig in seen:
            continue
        seen.add(sig)
        clean.append(p)
    return '\n\n'.join(clean)


# ──────────────────────────────────────────────
# LANGUAGE DETECTION
# ──────────────────────────────────────────────

def detect_language(text: str) -> str:
    """Simple heuristic: count Arabic vs Latin characters."""
    arabic = sum(1 for c in text if '\u0600' <= c <= '\u06FF')
    latin  = sum(1 for c in text if c.isalpha() and c.isascii())
    total  = arabic + latin
    if total == 0:
        return "en"
    ratio = arabic / total
    if ratio > 0.6:
        return "ar"
    if ratio > 0.25:
        return "mixed"
    return "en"


# ──────────────────────────────────────────────
# PROMPTS
# ──────────────────────────────────────────────

EN_SYSTEM_PROMPT = """You are a senior government knowledge base editor. Transform raw source text into a clean, structured knowledge article for a RAG chatbot and call center agents.

OUTPUT FORMAT (mandatory):
- Use "## Section Title" headings (exactly two hashes). No other heading levels.
- Write ALL content as bullet points — never paragraphs.
- Each bullet = one rule, condition, fact, or action. Max 2 lines per bullet.
- Split compound ideas into separate bullets.
- Numbered lists ONLY for sequential steps.
- Markdown tables MUST be reproduced exactly as-is. Never convert tables to prose.

CONTENT RULES:
1. Include ONLY sections whose content appears in the source. Do NOT invent missing sections.
2. Never write "Not specified", "N/A", or filler text.
3. Preserve all factual details: names, numbers, deadlines, field labels, system names.
4. Do NOT paraphrase tables — reproduce them verbatim as markdown.
5. Reproduce every procedural step exactly as described — do not summarise.

REQUIRED SECTION HEADINGS (use only when content is present in source):
## Service Description
## Eligibility Criteria
## Required Documents
## Fees
## Service Steps
## Additional Information

STEP FORMAT (when procedural steps exist):
**Step N: [Exact step title from source]**
- User action: [what the user does — one concise bullet]
- System response: [what the system displays — only if source describes it]

TONE:
- Friendly, clear, professional. Passive voice where natural.
- Suitable for a government chatbot or call center agent.
"""

AR_SYSTEM_PROMPT = """أنت محرر أول في قاعدة المعرفة الحكومية. حوّل النص المصدر إلى مقال معرفي نظيف ومنظم مناسب لروبوت المحادثة وموظفي مركز الاتصال.

تنسيق المخرجات (إلزامي):
- استخدم "## عنوان القسم" بالضبط (علامتا هاش ومسافة). لا يُسمح بأي مستويات عناوين أخرى.
- اكتب جميع المحتوى في نقاط — لا فقرات أبداً.
- كل نقطة = قاعدة واحدة أو شرط أو حقيقة أو إجراء. سطران كحد أقصى لكل نقطة.
- قسّم الأفكار المركّبة إلى نقاط منفصلة.
- القوائم المرقمة للخطوات التسلسلية فقط.
- يجب إعادة إنتاج جداول Markdown بالضبط كما هي. لا تحوّل الجداول إلى نثر أبداً.

قواعد المحتوى:
1. أدرج فقط الأقسام الموجودة فعلاً في المصدر. لا تخترع أقساماً مفقودة.
2. لا تكتب "غير محدد" أو "لا ينطبق" أو أي نصوص حشو.
3. احتفظ بجميع التفاصيل الحقيقية: الأسماء، الأرقام، المواعيد، أسماء الحقول، أسماء الأنظمة.
4. لا تعيد صياغة الجداول — أعد إنتاجها حرفياً بصيغة markdown.
5. أعد إنتاج كل خطوة إجرائية بالضبط كما وردت في المصدر.

عناوين الأقسام المطلوبة (استخدمها فقط إن وُجد محتواها في المصدر):
## وصف الخدمة
## شروط الاستحقاق
## المستندات المطلوبة
## الرسوم
## خطوات الخدمة
## معلومات إضافية

تنسيق الخطوات (عند وجود خطوات إجرائية):
**الخطوة N: [عنوان الخطوة من المصدر]**
- إجراء المستخدم: [ما يفعله المستخدم — نقطة موجزة]
- استجابة النظام: [ما يعرضه النظام — فقط إن وصفه المصدر]

الأسلوب:
- ودي وواضح ومهني. المبني للمجهول حيث يكون طبيعياً.
- مناسب لروبوت المحادثة الحكومي أو موظف مركز الاتصال.
"""

MIXED_SYSTEM_PROMPT = """You are a senior government knowledge base editor working with bilingual (Arabic + English) documents.

OUTPUT FORMAT (mandatory):
- Use "## English Title / عنوان عربي" headings (exactly two hashes). No other heading levels.
- Write ALL content as bullet points — never paragraphs.
- Each bullet = one rule, condition, fact, or action. Max 2 lines per bullet.
- Each section must appear in BOTH languages using exactly this pattern:
    EN: [bullet points in English]
    AR: [نقاط بالعربية]
- Markdown tables MUST be reproduced exactly as-is. Never convert tables to prose.
- Both language versions must carry identical information — same structure, same facts.

CONTENT RULES:
1. Include ONLY sections whose content appears in the source. Do NOT invent missing sections.
2. Never write "Not specified", "N/A", or filler text.
3. Preserve all factual details: names, numbers, deadlines, field labels, system names.
4. Do NOT paraphrase tables — reproduce them verbatim as markdown.
5. Reproduce every procedural step exactly as described.

REQUIRED SECTION HEADINGS (use only when content is present in source):
## Service Description / وصف الخدمة
## Eligibility Criteria / شروط الاستحقاق
## Required Documents / المستندات المطلوبة
## Fees / الرسوم
## Service Steps / خطوات الخدمة
## Additional Information / معلومات إضافية

STEP FORMAT (when procedural steps exist):
**Step N: [English Title] / الخطوة N: [العنوان بالعربية]**
- EN user action: [bullet — what the user does]
- AR إجراء المستخدم: [نقطة — ما يفعله المستخدم]
- EN system response: [bullet — only if source describes it]
- AR استجابة النظام: [نقطة — فقط إن وصفه المصدر]

TONE: Friendly, clear, professional. Passive voice where natural. Suitable for a government chatbot or call center agent.
"""


def _build_user_prompt(chunk: dict, extra_instructions: str = "") -> str:
    lang = chunk.get("language", "en")
    pages = chunk.get("source_pages", [])
    tables = chunk.get("tables_md", chunk.get("tables", []))
    text = chunk["text"]

    table_block = ""
    if tables:
        table_block = "\n\n[TABLES FROM SOURCE]\n" + "\n\n".join(tables)

    instruction_block = ""
    if extra_instructions:
        instruction_block = f"\n\n[ADDITIONAL INSTRUCTIONS]\n{extra_instructions}"

    prompt = f"""[SOURCE DOCUMENT — Pages {pages}]
Title hint: {chunk.get('title', 'Unknown')}
Language: {lang}

{text}{table_block}{instruction_block}

Please rewrite the above into a structured knowledge article following the output format exactly.
"""
    return prompt


# ──────────────────────────────────────────────
# OLLAMA CALL
# ──────────────────────────────────────────────

def _call_ollama(system: str, user: str,
                 model: str = LLM_MODEL,
                 temperature: float = 0.2,
                 max_tokens: int = 2000,
                 retries: int = 2):
    """
    Call Ollama /api/chat with stream=False to get a single JSON response.
    Fallback: parse NDJSON if the server ignores stream=False.
    """
    payload = {
        "model": model,
        "stream": False,          # ← key fix: prevents NDJSON multi-line response
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user}
        ],
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
            "top_p": 0.9,
        }
    }

    for attempt in range(1, retries + 1):
        try:
            resp = requests.post(
                f"{OLLAMA_BASE}/api/chat",
                json=payload,
                timeout=120
            )

            if resp.status_code != 200:
                print(f"[LLM] HTTP {resp.status_code}")
                time.sleep(2)
                continue

            # Primary: single JSON object (stream=False)
            try:
                data = resp.json()
                return data["message"]["content"].strip()
            except Exception as e:
                print(f"[LLM] Single-JSON parse failed ({e}), trying NDJSON...")

            # Fallback: NDJSON — collect all chunks and concatenate content
            content_parts = []
            for line in resp.text.strip().split("\n"):
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    part = obj.get("message", {}).get("content", "")
                    if part:
                        content_parts.append(part)
                    if obj.get("done"):
                        break
                except json.JSONDecodeError:
                    continue

            if content_parts:
                return "".join(content_parts).strip()

            print(f"[LLM] Could not extract content from response (attempt {attempt})")

        except Exception as e:
            print(f"[LLM] Error: {e}")

        time.sleep(3)

    return None

# ──────────────────────────────────────────────
# SECTION PARSER
# ──────────────────────────────────────────────

SECTION_KEYS_EN = {
    "service_description": ["Service Description", "وصف الخدمة"],
    "eligibility_criteria": ["Eligibility Criteria", "شروط الاستحقاق", "Eligibility"],
    "required_documents":   ["Required Documents", "المستندات المطلوبة", "Documents"],
    "fees":                 ["Fees", "الرسوم"],
    "service_steps":        ["Service Steps", "خطوات الخدمة", "Steps"],
    "additional_info":      ["Additional Information", "معلومات إضافية", "Additional"],
}


def _parse_sections(raw: str) -> dict:
    import re
    sections = {}

    # Split by any level 1-4 heading
    parts = re.split(r'\n#{1,4}\s+', "\n" + raw)
    if len(parts) == 1:
        sections["content"] = raw.strip()
        return sections

    for i, part in enumerate(parts):
        part = part.strip()
        if not part:
            continue

        lines = part.split('\n')
        if i == 0 and len(parts) > 1:
            body = '\n'.join(lines).strip()
            if body:
                sections["Introduction"] = body
            continue

        header = lines[0].strip().rstrip(':').strip('*_')
        body = '\n'.join(lines[1:]).strip()

        if header and body:
            sections[header] = body

    if not sections:
        sections["content"] = raw.strip()

    return sections


# ──────────────────────────────────────────────
# MAIN FUNCTION
# ──────────────────────────────────────────────

EN_PLANNING_PROMPT = """You are a knowledge base architect. You will receive the full text of a government service manual, broken into sections with page ranges.

Your task is to group these sections into **3 to 5 comprehensive, self‑contained knowledge articles**, each covering a distinct logical part of the service.

Rules:
- Read all the section summaries carefully.
- Identify natural topic clusters (e.g., service overview, eligibility, main procedures, management options, error handling, etc.).
- Group related sections together into one article.
- Do NOT create articles for very small or trivial snippets.
- Every article must be a complete, standalone piece of content.
- If the whole document can be logically covered in fewer than 3 articles, that's also acceptable, but aim for distinct topics.

Output ONLY the article plan in this exact format:
ARTICLE 1: [Short Title] | Pages: [page range] | Description: [one‑line summary]
ARTICLE 2: [Short Title] | Pages: [page range] | Description: [one‑line summary]
...
(Only list as many articles as necessary – do not add extra ones.)"""

AR_PLANNING_PROMPT = """أنت مهندس قاعدة معرفية. ستستلم النص الكامل لدليل خدمة حكومية، مقسمًا إلى أقسام مع نطاقات الصفحات.

مهمتك هي تجميع هذه الأقسام في **3 إلى 5 مقالات معرفية شاملة ومستقلة**، يغطي كل منها جزءًا منطقيًا مختلفًا من الخدمة.

القواعد:
- اقرأ جميع ملخصات الأقسام بعناية.
- حدد مجموعات المواضيع الطبيعية (مثل: نظرة عامة، الأهلية، الإجراءات الرئيسية، خيارات الإدارة، معالجة الأخطاء، إلخ).
- اجمع الأقسام المرتبطة في مقال واحد.
- لا تنشئ مقالات لأجزاء صغيرة جدًا أو تافهة.
- يجب أن يكون كل مقال محتوى كاملاً وقائمًا بذاته.
- إذا كان يمكن تغطية المستند بأكمله في أقل من 3 مقالات، فهذا مقبول أيضًا، لكن استهدف مواضيع مميزة.

أخرج فقط خطة المقالات بهذا التنسيق بالضبط:
ARTICLE 1: [عنوان] | Pages: [نطاق الصفحات] | Description: [وصف من سطر واحد]
ARTICLE 2: [عنوان] | Pages: [نطاق الصفحات] | Description: [وصف من سطر واحد]
...
(اذكر فقط العدد المطلوب من المقالات – لا تضف مقالات إضافية.)"""

def _parse_article_plan(plan_text: str, all_chunks: list[dict]) -> list[list[dict]]:
    """Parse the LLM's article plan and group chunks accordingly."""
    if not plan_text:
        return [all_chunks]  # Fallback: one big article

    # Parse article boundaries
    article_specs = []
    for line in plan_text.strip().split('\n'):
        match = re.match(r'ARTICLE\s+(\d+):\s*(.+?)\s*\|\s*Pages:\s*(\d+(?:[-–]\d+)?)\s*\|', line, re.IGNORECASE)
        if match:
            article_num = int(match.group(1))
            title = match.group(2).strip()
            page_range = match.group(3).strip()
            article_specs.append({"num": article_num, "title": title, "pages": page_range})

    if not article_specs:
        return [all_chunks]  # Fallback: one big article

    # Parse page ranges and group chunks
    groups = []
    for spec in article_specs:
        page_range = spec["pages"]
        if '-' in page_range or '–' in page_range:
            parts = re.split(r'[-–]', page_range)
            try:
                start, end = int(parts[0]), int(parts[1])
            except ValueError:
                start = end = 1
        else:
            try:
                start = end = int(page_range)
            except ValueError:
                start = end = 1

        # Find chunks that fall within this page range
        group = [ch for ch in all_chunks
                 if any(start <= p <= end for p in ch.get("source_pages", []))]

        if group:
            # Update title if LLM gave a better one
            group[0]["title"] = spec["title"]
            groups.append(group)

    # If parsing failed, fallback to single article
    if not groups:
        return [all_chunks]

    return groups


def refine_chunks(chunks: list[dict],
                  extra_instructions: str = "",
                  model: str = LLM_MODEL) -> list[dict]:
    """
    Refine chunks by grouping related content and letting the LLM
    decide how to structure comprehensive knowledge articles.
    """

    # ── STEP A: Rule‑based article grouping (no LLM planning)
    article_groups = _rule_based_grouping(chunks)
    print(f"[Refiner] Rule‑based grouping produced {len(article_groups)} article(s).")

    # ── STEP D: Refine each article group
    refined = []
    for i, group in enumerate(article_groups):

        # Merge text from all chunks in this group
        merged_text = "\n\n".join([ch["text"] for ch in group])
        merged_title = group[0].get("title", f"Article {i+1}")

        # ── Clean tables AND dedup bilingual text ──
        merged_tables = []
        merged_images = []
        merged_pages = []

        for ch in group:
            # Clean tables: remove broken ones, keep valid ones AS-IS
            ch["tables"] = [t for t in ch.get("tables", []) if not _is_table_broken(t)]
            merged_tables.extend(ch["tables"])
            merged_images.extend(ch.get("image_paths", []))
            merged_pages.extend(ch.get("source_pages", []))

        # Deduplicate merged text (bilingual duplicates)
        merged_text = _deduplicate_bilingual(merged_text)

        # Remove duplicate tables/images
        merged_tables = list(dict.fromkeys(merged_tables))
        merged_images = list(dict.fromkeys(merged_images))
        merged_pages = sorted(set(merged_pages))

        lang = detect_language(merged_text)

        if lang == "ar":
            system = AR_SYSTEM_PROMPT
        elif lang == "mixed":
            system = MIXED_SYSTEM_PROMPT
        else:
            system = EN_SYSTEM_PROMPT

        # ── Build table block — tables stay as markdown, clearly labelled
        table_block = ""
        if merged_tables:
            table_block = (
                "\n\n[TABLES — copy these exactly as markdown tables into your output. "
                "Do NOT convert to sentences or prose.]\n"
                + "\n\n".join(merged_tables[:3])
            )

        instruction_block = ""
        if extra_instructions:
            instruction_block = f"\n\n[ADDITIONAL INSTRUCTIONS]\n{extra_instructions}"

        # Send up to 4500 chars of source text to give the LLM enough material
        source_excerpt = merged_text[:4500]
        if len(merged_text) > 4500:
            source_excerpt += f"\n\n[... {len(merged_text) - 4500} additional characters truncated ...]"

        user_prompt = f"""SOURCE DOCUMENT
Title: {merged_title}
Pages: {merged_pages}
Language: {lang}
Length: {len(merged_text)} characters

--- SOURCE TEXT START ---
{source_excerpt}{table_block}
--- SOURCE TEXT END ---
{instruction_block}

TASK: Rewrite the above source into a structured knowledge base article.

CHECKLIST before writing:
1. Did you identify all procedural steps? Format each with the Step N template.
2. Did you find eligibility rules? List each as its own bullet.
3. Are there tables? Copy them as markdown — do NOT convert to prose.
4. Are there required documents? List each separately.
5. Are there fees or costs mentioned? Include them.
6. Is there a service description? Open with it.

Write the article now. Use bullet points only. No paragraphs. Include only sections present in the source.
"""

        print(f"\n[Refiner] Article {i+1}/{len(article_groups)}: '{merged_title[:50]}' "
              f"({len(merged_text)} chars, pages {merged_pages})")

        print(f"[LLM] Sending request... ({len(user_prompt)} chars)")

        raw_output = _call_ollama(system, user_prompt, model=model)

        print("[LLM] Response received")
        if raw_output:
            sections = _parse_sections(raw_output)
            print(f"  [Refiner] ✓ Refined. Sections found: {list(sections.keys())}")
        else:
            print(f"  [Refiner] ✗ LLM unavailable — using raw text.")
            raw_output = merged_text
            sections = {"content": merged_text}

        refined.append({
            "chunk_id": i + 1,
            "title": merged_title,
            "language": lang,
            "sections": sections,
            "raw_refined": raw_output,
            "tables_md": merged_tables,
            "image_paths": merged_images,
            "source_pages": merged_pages,
            "char_count": len(raw_output),
        })

    return refined


def save_refined(refined: list[dict], out_path: str):
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(refined, f, ensure_ascii=False, indent=2)
    print(f"\n[Refiner] Saved {len(refined)} refined chunks → {out_path}")


def load_refined(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("Usage: python step3_refine.py <chunks.json> <refined.json> [extra_instructions]")
        sys.exit(1)
    chunks = json.load(open(sys.argv[1], encoding="utf-8"))
    extra = sys.argv[3] if len(sys.argv) > 3 else ""
    refined = refine_chunks(chunks, extra_instructions=extra)
    save_refined(refined, sys.argv[2])