# Matrix-Finale

# KB Agent — Intelligent Document Decomposer

Local, free, privacy-first AI pipeline designed for the QGCC Knowledge Base team.
This system converts unstructured PDF documents into structured, topic-wise Word documents suitable for Knowledge Base and RAG systems.

---

## Setup Instructions

Follow these steps to configure and run the pipeline from scratch:

### 1. Navigate to Project Directory

```powershell
cd "C:\Users\Lenovo\Pictures\Matrix Finale\kb-agent"
```

### 2. Create Virtual Environment

```powershell
py -m venv venv
```

### 3. Activate Virtual Environment

```powershell
venv\Scripts\activate
```

> If execution is blocked, run:

```powershell
Set-ExecutionPolicy RemoteSigned -Scope CurrentUser
venv\Scripts\activate
```

### 4. Install Python Dependencies

```powershell
pip install -r requirements.txt
```

---

### 5. Install System Dependencies (IMPORTANT)

The following tools are required for full pipeline functionality:

#### Tesseract OCR (Required for `pytesseract`)

* Download and install Tesseract OCR
* Add the installation path to your system environment variables (PATH)

Example path:

```
C:\Program Files\Tesseract-OCR\
```

---

#### Poppler (Required for `pdf2image`)

* Download Poppler for Windows
* Extract the folder
* Add the `bin` folder to PATH

Example path:

```
C:\poppler\Library\bin
```

---

### 6. Install and Run Ollama

Ensure Ollama is installed and running.

Pull required models:

```powershell
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
```

---

## Run Command

Execute the pipeline end-to-end:

```powershell
py app.py
```

Open the application:

```
http://127.0.0.1:8080/
```

---

### 7. OR run from terminal/powershell (outputs JSON files of chunks, parsed_page, refined_chunks)
 python3 run_pipeline.py \
    --pdf input/Strategic_Objective.pdf \
    --output output/kb_output \
    --instructions "Write clearly and concisely in a friendly, user-facing tone for a government chatbot. Use passive voice naturally. Keep the exact number of steps — do not add or remove any. Present steps in logical numbered order. Convert each table row into one clear sentence starting with the main category. Only include sections that have actual content from the source — skip empty sections entirely." \
    --force-reparse \
    --force-rechunk \
    --force-rerefine

---

## What the Pipeline Does

* Converts complex PDFs into multiple structured Word documents
* Handles Arabic, English, and mixed-language content
* Extracts text, tables, and image descriptions
* Performs semantic decomposition by topic 
* Refines content using Knowledge Base prompt guidelines
* Outputs RAG-ready `.docx` files

---

## Architecture Overview

```
PDF 
 → Ingestor 
 → Chunker 
 → Decomposer (LLM) 
 → Refiner (LLM) 
 → DOCX Writer

LLM: qwen2.5:3b (via Ollama)
```

---

## Notes

* Fully local pipeline (no external APIs required)
* Requires Python 3.10+
* Optimized for ~8GB RAM systems
* Ensure Tesseract and Poppler are correctly added to PATH before running

---
