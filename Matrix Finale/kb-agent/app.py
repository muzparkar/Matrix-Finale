"""
KB Agent - Simple Web Interface
================================
Single file Flask app that wraps the PDF to Knowledge Articles pipeline.
"""

import os
import json
import tempfile
import shutil
import subprocess
import sys
from pathlib import Path
from flask import Flask, render_template_string, request, jsonify, send_file
import zipfile
from io import BytesIO
import threading

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100MB limit

# ──────────────────────────────────────────────────────────────────
# HTML TEMPLATE (embedded for single-file simplicity)
# ──────────────────────────────────────────────────────────────────

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>KB Agent - PDF to Knowledge Articles</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
            background: linear-gradient(135deg, #f5f0eb 0%, #e8e0d8 100%);
            min-height: 100vh;
            padding: 20px;
        }
        .container {
            max-width: 800px;
            margin: 0 auto;
        }
        .card {
            background: white;
            border-radius: 16px;
            box-shadow: 0 20px 40px rgba(0,0,0,0.1);
            overflow: hidden;
            margin-bottom: 20px;
        }
        .header {
            background: linear-gradient(135deg, #780000 0%, #a01010 100%);
            color: white;
            padding: 30px;
            text-align: center;
        }
        .header h1 {
            font-size: 28px;
            margin-bottom: 8px;
        }
        .header p {
            opacity: 0.9;
            font-size: 14px;
        }
        .content {
            padding: 30px;
        }
        .form-group {
            margin-bottom: 20px;
        }
        label {
            display: block;
            font-weight: 600;
            margin-bottom: 8px;
            color: #333;
        }
        input[type="file"], input[type="text"], select, textarea {
            width: 100%;
            padding: 12px;
            border: 1px solid #ddd;
            border-radius: 8px;
            font-size: 14px;
            transition: border 0.2s;
        }
        input[type="file"]:focus, input[type="text"]:focus, select:focus, textarea:focus {
            outline: none;
            border-color: #780000;
        }
        .checkbox-group {
            display: flex;
            gap: 20px;
            margin-top: 8px;
        }
        .checkbox-group label {
            display: flex;
            align-items: center;
            gap: 8px;
            font-weight: normal;
            cursor: pointer;
        }
        button {
            background: linear-gradient(135deg, #780000 0%, #a01010 100%);
            color: white;
            border: none;
            padding: 14px 28px;
            font-size: 16px;
            font-weight: 600;
            border-radius: 8px;
            cursor: pointer;
            width: 100%;
            transition: transform 0.2s, box-shadow 0.2s;
        }
        button:hover {
            transform: translateY(-1px);
            box-shadow: 0 5px 15px rgba(120,0,0,0.3);
        }
        button:disabled {
            opacity: 0.6;
            cursor: not-allowed;
            transform: none;
        }
        .status {
            margin-top: 20px;
            padding: 15px;
            border-radius: 8px;
            display: none;
        }
        .status.running {
            display: block;
            background: #e3f2fd;
            border-left: 4px solid #2196f3;
            color: #1565c0;
        }
        .status.success {
            display: block;
            background: #e8f5e9;
            border-left: 4px solid #4caf50;
            color: #2e7d32;
        }
        .status.error {
            display: block;
            background: #ffebee;
            border-left: 4px solid #f44336;
            color: #c62828;
        }
        .progress-bar {
            width: 100%;
            height: 8px;
            background: #ddd;
            border-radius: 4px;
            overflow: hidden;
            margin-top: 10px;
        }
        .progress-fill {
            width: 0%;
            height: 100%;
            background: #4caf50;
            transition: width 0.3s;
        }
        .download-link {
            display: inline-block;
            margin-top: 15px;
            background: #4caf50;
            padding: 10px 20px;
            border-radius: 6px;
            color: white;
            text-decoration: none;
            font-weight: 500;
        }
        hr {
            margin: 20px 0;
            border: none;
            border-top: 1px solid #eee;
        }
        .help-text {
            font-size: 12px;
            color: #666;
            margin-top: 5px;
        }
        .ollama-status {
            background: #f5f5f5;
            padding: 10px;
            border-radius: 8px;
            font-size: 12px;
            margin-bottom: 20px;
        }
        .ollama-status.online {
            background: #e8f5e9;
            color: #2e7d32;
        }
        .ollama-status.offline {
            background: #ffebee;
            color: #c62828;
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="card">
            <div class="header">
                <h1>📄 KB Agent</h1>
                <p>Convert PDF Documents to Knowledge Articles (Word Format)</p>
            </div>
            <div class="content">
                <div id="ollamaStatus" class="ollama-status">🔍 Checking Ollama status...</div>
                
                <form id="pipelineForm">
                    <div class="form-group">
                        <label>📁 PDF Document</label>
                        <input type="file" id="pdfFile" accept=".pdf" required>
                    </div>
                    
                    <div class="form-group">
                        <label>✏️ Extra Instructions (optional)</label>
                        <textarea id="instructions" rows="2" placeholder="e.g., Focus on eligibility criteria, emphasize step-by-step procedures..."></textarea>
                    </div>
                    
                    <div class="form-group">
                        <label>⚙️ Processing Options</label>
                        <div class="checkbox-group">
                            <label>
                                <input type="checkbox" id="useLLM" checked>
                                Use LLM (Qwen2.5:3b)
                            </label>
                            <label>
                                <input type="checkbox" id="useSemanticMerge" checked>
                                Semantic Chunking
                            </label>
                        </div>
                    </div>
                    
                    <button type="submit" id="submitBtn">🚀 Start Processing</button>
                </form>
                
                <div id="status" class="status">
                    <div id="statusMessage"></div>
                    <div class="progress-bar">
                        <div class="progress-fill" id="progressFill"></div>
                    </div>
                    <div id="downloadArea"></div>
                </div>
                
                <hr>
                
                <details>
                    <summary style="cursor: pointer; color: #666; font-size: 13px;">📋 Requirements & Notes</summary>
                    <div style="margin-top: 10px; font-size: 13px; color: #666;">
                        <p><strong>Prerequisites:</strong></p>
                        <ul style="margin-left: 20px;">
                            <li>Ollama running locally with <code>qwen2.5:3b</code> pulled</li>
                            <li>For OCR: Tesseract installed (<code>brew install tesseract</code> on Mac)</li>
                        </ul>
                        <p><strong>Output:</strong> Word documents (.docx) in a zip file</p>
                    </div>
                </details>
            </div>
        </div>
    </div>
    
    <script>
        let pollInterval = null;
        
        async function checkOllama() {
            try {
                const res = await fetch('/api/ollama/status');
                const data = await res.json();
                const el = document.getElementById('ollamaStatus');
                if (data.status === 'online') {
                    el.innerHTML = '✅ Ollama is running (Qwen2.5:3b available)';
                    el.className = 'ollama-status online';
                } else {
                    el.innerHTML = '⚠️ Ollama not running. Please run: ollama serve && ollama pull qwen2.5:3b';
                    el.className = 'ollama-status offline';
                }
            } catch(e) {
                document.getElementById('ollamaStatus').innerHTML = '⚠️ Could not reach server';
            }
        }
        
        async function pollJobStatus(jobId) {
            if (pollInterval) clearInterval(pollInterval);
            
            pollInterval = setInterval(async () => {
                try {
                    const res = await fetch(`/api/job/${jobId}`);
                    const data = await res.json();
                    
                    document.getElementById('progressFill').style.width = data.progress + '%';
                    document.getElementById('statusMessage').innerHTML = data.message;
                    
                    if (data.status === 'success') {
                        clearInterval(pollInterval);
                        document.getElementById('status').className = 'status success';
                        document.getElementById('downloadArea').innerHTML = `
                            <a href="/api/download/${jobId}" class="download-link">📥 Download Results (ZIP)</a>
                        `;
                        document.getElementById('submitBtn').disabled = false;
                    } else if (data.status === 'error') {
                        clearInterval(pollInterval);
                        document.getElementById('status').className = 'status error';
                        document.getElementById('submitBtn').disabled = false;
                    }
                } catch(e) {
                    console.error('Poll error:', e);
                }
            }, 1000);
        }
        
        document.getElementById('pipelineForm').addEventListener('submit', async (e) => {
            e.preventDefault();
            
            const pdfFile = document.getElementById('pdfFile').files[0];
            if (!pdfFile) {
                alert('Please select a PDF file');
                return;
            }
            
            const formData = new FormData();
            formData.append('pdf', pdfFile);
            formData.append('instructions', document.getElementById('instructions').value);
            formData.append('use_llm', document.getElementById('useLLM').checked);
            formData.append('use_semantic_merge', document.getElementById('useSemanticMerge').checked);
            
            document.getElementById('submitBtn').disabled = true;
            document.getElementById('status').className = 'status running';
            document.getElementById('statusMessage').innerHTML = 'Uploading and starting pipeline...';
            document.getElementById('progressFill').style.width = '0%';
            document.getElementById('downloadArea').innerHTML = '';
            
            try {
                const res = await fetch('/api/process', {
                    method: 'POST',
                    body: formData
                });
                
                const data = await res.json();
                
                if (data.job_id) {
                    pollJobStatus(data.job_id);
                } else {
                    throw new Error(data.error || 'Unknown error');
                }
            } catch(err) {
                document.getElementById('status').className = 'status error';
                document.getElementById('statusMessage').innerHTML = 'Error: ' + err.message;
                document.getElementById('submitBtn').disabled = false;
            }
        });
        
        checkOllama();
        setInterval(checkOllama, 30000);
    </script>
</body>
</html>
"""

# ──────────────────────────────────────────────────────────────────
# PIPELINE WRAPPER
# ──────────────────────────────────────────────────────────────────

import sys
import os

# Add current directory to path so we can import the pipeline modules
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import your pipeline modules
from step1_parse_pdf import parse_pdf, save_parsed, load_parsed
from step2_chunk import chunk_pages, save_chunks, load_chunks
from step3_refine import refine_chunks, save_refined, load_refined
from step4_generate_docx import generate_all_docx

# Storage for active jobs
jobs = {}

# ──────────────────────────────────────────────────────────────────
# FLASK ROUTES
# ──────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route('/api/ollama/status')
def ollama_status():
    """Check if Ollama is running and has the required model."""
    import requests
    try:
        resp = requests.get('http://localhost:11434/api/tags', timeout=2)
        if resp.status_code == 200:
            models = resp.json().get('models', [])
            has_qwen = any('qwen' in m.get('name', '').lower() for m in models)
            return jsonify({'status': 'online', 'has_qwen': has_qwen})
    except:
        pass
    return jsonify({'status': 'offline', 'has_qwen': False})


@app.route('/api/process', methods=['POST'])
def process_pdf():
    """Process the uploaded PDF through the pipeline."""
    import tempfile
    import shutil
    import time
    from threading import Thread
    
    if 'pdf' not in request.files:
        return jsonify({'error': 'No PDF file provided'}), 400
    
    pdf_file = request.files['pdf']
    if pdf_file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    # Create job directory
    job_id = str(int(time.time()))
    job_dir = os.path.join(tempfile.gettempdir(), f'kb_agent_{job_id}')
    os.makedirs(job_dir, exist_ok=True)
    
    # Save uploaded PDF
    pdf_path = os.path.join(job_dir, pdf_file.filename)
    pdf_file.save(pdf_path)
    
    # Get options
    extra_instructions = request.form.get('instructions', '')
    use_llm = request.form.get('use_llm', 'true').lower() == 'true'
    use_semantic_merge = request.form.get('use_semantic_merge', 'true').lower() == 'true'
    
    # Store job info
    jobs[job_id] = {
        'status': 'pending',
        'progress': 0,
        'message': 'Pipeline initializing...',
        'job_dir': job_dir,
        'pdf_path': pdf_path
    }
    
    # Run pipeline in background
    def run_pipeline():
        try:
            output_dir = os.path.join(job_dir, 'output')
            os.makedirs(output_dir, exist_ok=True)
            temp_dir = os.path.join(output_dir, '_temp')
            images_dir = os.path.join(temp_dir, 'images')
            os.makedirs(temp_dir, exist_ok=True)
            os.makedirs(images_dir, exist_ok=True)
            
            # Step 1: Parse PDF
            jobs[job_id]['progress'] = 10
            jobs[job_id]['message'] = 'Parsing PDF (text extraction, OCR)...'
            pages_data = parse_pdf(pdf_path, images_dir=images_dir)
            
            # Step 2: Chunk
            jobs[job_id]['progress'] = 40
            jobs[job_id]['message'] = 'Chunking content into sections...'
            chunks = chunk_pages(pages_data, use_semantic_merge=use_semantic_merge)
            
            # Step 3: Refine with LLM
            jobs[job_id]['progress'] = 70
            jobs[job_id]['message'] = 'Refining content with LLM...' if use_llm else 'Preparing final output...'
            
            if use_llm:
                refined = refine_chunks(chunks, extra_instructions=extra_instructions)
            else:
                # Passthrough without LLM
                refined = []
                for ch in chunks:
                    refined.append({
                        "chunk_id": ch["chunk_id"],
                        "title": ch["title"],
                        "language": "mixed",
                        "sections": {"content": ch["text"]},
                        "raw_refined": ch["text"],
                        "tables_md": ch.get("tables", []),
                        "image_paths": ch.get("image_paths", []),
                        "source_pages": ch.get("source_pages", []),
                        "char_count": ch["char_count"],
                    })
            
            # Step 4: Generate DOCX
            jobs[job_id]['progress'] = 90
            jobs[job_id]['message'] = 'Generating Word documents...'
            docx_dir = os.path.join(output_dir, 'articles')
            output_paths = generate_all_docx(refined, docx_dir)
            
            # Create ZIP
            jobs[job_id]['progress'] = 95
            jobs[job_id]['message'] = 'Packaging results...'
            zip_path = os.path.join(job_dir, 'results.zip')
            import zipfile
            with zipfile.ZipFile(zip_path, 'w') as zipf:
                for root, dirs, files in os.walk(output_dir):
                    for file in files:
                        file_path = os.path.join(root, file)
                        arcname = os.path.relpath(file_path, output_dir)
                        zipf.write(file_path, arcname)
            
            jobs[job_id]['zip_path'] = zip_path
            jobs[job_id]['status'] = 'success'
            jobs[job_id]['progress'] = 100
            jobs[job_id]['message'] = f'✅ Complete! Generated {len(output_paths)} Word documents.'
            
        except Exception as e:
            import traceback
            jobs[job_id]['status'] = 'error'
            jobs[job_id]['message'] = f'Error: {str(e)}\n{traceback.format_exc()}'
            jobs[job_id]['progress'] = 0
    
    thread = Thread(target=run_pipeline)
    thread.start()
    
    return jsonify({'job_id': job_id, 'status': 'started'})


@app.route('/api/job/<job_id>')
def get_job_status(job_id):
    """Get the status of a processing job."""
    if job_id not in jobs:
        return jsonify({'error': 'Job not found'}), 404
    
    job = jobs[job_id]
    return jsonify({
        'status': job['status'],
        'progress': job.get('progress', 0),
        'message': job.get('message', '')
    })


@app.route('/api/download/<job_id>')
def download_results(job_id):
    """Download the results ZIP file."""
    if job_id not in jobs:
        return jsonify({'error': 'Job not found'}), 404
    
    job = jobs[job_id]
    if job.get('status') != 'success' or not job.get('zip_path'):
        return jsonify({'error': 'Results not ready'}), 400
    
    if not os.path.exists(job['zip_path']):
        return jsonify({'error': 'File not found'}), 404
    
    return send_file(
        job['zip_path'],
        as_attachment=True,
        download_name='kb_agent_results.zip',
        mimetype='application/zip'
    )


# ──────────────────────────────────────────────────────────────────
# CLEANUP OLD JOBS (simple)
# ──────────────────────────────────────────────────────────────────

@app.route('/api/cleanup', methods=['POST'])
def cleanup_old_jobs():
    """Remove old job directories."""
    import shutil
    import time
    count = 0
    current_time = time.time()
    for job_id, job in list(jobs.items()):
        if current_time - int(job_id) > 3600:  # older than 1 hour
            if os.path.exists(job.get('job_dir', '')):
                shutil.rmtree(job['job_dir'])
            del jobs[job_id]
            count += 1
    return jsonify({'cleaned': count})


# ──────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("""
    ╔══════════════════════════════════════════════════════════════╗
    ║                    KB Agent Web Interface                    ║
    ║                                                              ║
    ║  Starting server at http://localhost:8080                   ║
    ║                                                              ║
    ║  Make sure Ollama is running:                               ║
    ║    ollama serve &                                            ║
    ║    ollama pull qwen2.5:3b                                   ║
    ║                                                              ║
    ║  Press Ctrl+C to stop                                       ║
    ╚══════════════════════════════════════════════════════════════╝
    """)
    app.run(debug=False, host='127.0.0.1', port=8080)