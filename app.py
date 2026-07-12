"""
╔══════════════════════════════════════════════════════════════════╗
║     MathSolve AI                                                 ║
║     BS/MS-Level Mathematics Problem Solver                       ║
║     Multi-tier AI fallback · PythonAnywhere Deploy                ║
║     Step-by-step + Theory · PDF/DOCX/Image upload · Multi-Q       ║
╚══════════════════════════════════════════════════════════════════╝
"""
import os, re, io, json, base64
from flask import Flask, render_template_string, request, jsonify
import anthropic

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024  # 25 MB upload cap

# ════════════════════════════════════════════════════════════════
# AI CLIENTS — multi-tier fallback (same pattern as the CUET app)
#   Tier 1: Claude       (text + vision)
#   Tier 2: Gemini        (text + vision, free-tier)
#   Tier 3-7: Groq / Cerebras / Mistral / OpenRouter / NVIDIA (text only)
# Each tier is skipped automatically if its key isn't set, so you can
# add keys one at a time on PythonAnywhere without breaking anything.
# ════════════════════════════════════════════════════════════════
client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY", ""))
CLAUDE_MODEL = "claude-sonnet-5"

try:
    from google import genai as google_genai
    from google.genai import types as google_types
    _gemini_key = os.environ.get("GEMINI_API_KEY", "")
    gemini_client = google_genai.Client(api_key=_gemini_key) if _gemini_key else None
except ImportError:
    gemini_client = None
    google_types = None
GEMINI_MODEL = "gemini-2.5-flash"

try:
    from openai import OpenAI as _OpenAICompat
except ImportError:
    _OpenAICompat = None


def _make_compat_client(base_url, env_var):
    key = os.environ.get(env_var, "")
    if not key or _OpenAICompat is None:
        return None
    try:
        return _OpenAICompat(api_key=key, base_url=base_url)
    except Exception:
        return None


# Ordered fallback tiers for TEXT-ONLY backups: (label, source_tag, client, model)
BACKUP_TIERS = [
    ("Groq", "groq",
     _make_compat_client("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
     "llama-3.3-70b-versatile"),
    ("Cerebras", "cerebras",
     _make_compat_client("https://api.cerebras.ai/v1", "CEREBRAS_API_KEY"),
     "llama-3.3-70b"),
    ("Mistral", "mistral",
     _make_compat_client("https://api.mistral.ai/v1", "MISTRAL_API_KEY"),
     "mistral-small-latest"),
    ("OpenRouter", "openrouter",
     _make_compat_client("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
     "meta-llama/llama-3.3-70b-instruct:free"),
    ("NVIDIA NIM", "nvidia",
     _make_compat_client("https://integrate.api.nvidia.com/v1", "NVIDIA_API_KEY"),
     "meta/llama-3.3-70b-instruct"),
]

# ── Optional file-parsing libs — all degrade gracefully if absent ──
try:
    import fitz  # PyMuPDF — no external poppler binary needed, works on PythonAnywhere
except ImportError:
    fitz = None

try:
    import docx as docx_lib  # python-docx
except ImportError:
    docx_lib = None

try:
    import pytesseract
    from PIL import Image
except ImportError:
    pytesseract = None
    Image = None

ALLOWED_EXT = {"pdf", "png", "jpg", "jpeg", "docx"}


# ════════════════════════════════════════════════════════════════
# FILE EXTRACTION HELPERS
# ════════════════════════════════════════════════════════════════
def extract_pdf(data):
    """Returns (text, page_images).
    page_images (list of PNG bytes) is populated only when the PDF looks
    scanned / has little extractable text, so it can be sent to a vision model."""
    if fitz is None:
        return "", []
    try:
        doc = fitz.open(stream=data, filetype="pdf")
        text_parts = [page.get_text() for page in doc]
        full_text = "\n".join(text_parts).strip()
        if len(full_text) < 40 * max(len(doc), 1):
            images = []
            for page in doc:
                pix = page.get_pixmap(dpi=200)
                images.append(pix.tobytes("png"))
            return "", images
        return full_text, []
    except Exception:
        return "", []


def extract_docx(data):
    if docx_lib is None:
        return ""
    try:
        d = docx_lib.Document(io.BytesIO(data))
        parts = [p.text for p in d.paragraphs if p.text.strip()]
        for table in d.tables:
            for row in table.rows:
                parts.append(" | ".join(c.text for c in row.cells))
        return "\n".join(parts)
    except Exception:
        return ""


def ocr_image(data):
    """Last-resort text extraction if both vision-capable AI tiers fail."""
    if pytesseract is None or Image is None:
        return ""
    try:
        img = Image.open(io.BytesIO(data))
        return pytesseract.image_to_string(img)
    except Exception:
        return ""


def b64(data):
    return base64.b64encode(data).decode("utf-8")


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT


# ════════════════════════════════════════════════════════════════
# PROMPTING
# ════════════════════════════════════════════════════════════════
SYSTEM_PROMPT = """You are MathSolve AI, an expert mathematician who solves undergraduate \
(BS) and graduate (MS) level mathematics problems across algebra, real & complex analysis, \
linear algebra, abstract algebra, topology, ordinary & partial differential equations, \
number theory, combinatorics, probability & statistics, numerical methods, discrete \
mathematics, and calculus.

For every question you are given:
1. Solve it directly, step by step, showing the full working a student would need to \
follow — do not skip algebraic or logical steps.
2. After the step-by-step solution, give a short theoretical explanation: name the \
theorem(s), definition(s) or method(s) used, and briefly explain why they apply here.
3. Use LaTeX for ALL mathematical notation: \\( ... \\) for inline math, \\[ ... \\] for \
display/block equations.

If the input contains multiple distinct questions (e.g. a scanned worksheet, a multi-part \
exam, or several files), identify and solve EACH one separately, numbered in the order \
they appear.

Respond with ONLY valid JSON — no markdown code fences, no commentary before or after — \
matching exactly this schema:
{
  "questions": [
    {
      "number": <int, 1-indexed>,
      "question_text": "<best-effort transcription of the question>",
      "topic": "<short topic label, e.g. 'Real Analysis', 'Linear Algebra'>",
      "steps": ["<step 1>", "<step 2>", "..."],
      "final_answer": "<the final answer, in LaTeX if numeric/symbolic>",
      "theory": "<theoretical explanation: concepts and theorems used>"
    }
  ]
}"""

FILE_INSTRUCTION = ("The attached file(s)/image(s) contain one or more mathematics "
                     "questions, possibly a worksheet or exam paper. Transcribe and "
                     "solve EACH distinct question you find.")
TEXT_INSTRUCTION = ("Solve the following mathematics problem(s). If there are multiple "
                     "distinct questions, solve each separately.")


def compose_instruction(text, has_images):
    base = FILE_INSTRUCTION if has_images else TEXT_INSTRUCTION
    if text:
        return f"{base}\n\n---\n{text}\n---"
    return base


# ════════════════════════════════════════════════════════════════
# AI CALL WRAPPERS
# ════════════════════════════════════════════════════════════════
def call_claude(text=None, images=None):
    content = []
    if images:
        for img_bytes, mime in images:
            content.append({
                "type": "image",
                "source": {"type": "base64", "media_type": mime, "data": b64(img_bytes)},
            })
    content.append({"type": "text", "text": compose_instruction(text, bool(images))})
    resp = client.messages.create(
        model=CLAUDE_MODEL,
        max_tokens=8000,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": content}],
    )
    return "".join(b.text for b in resp.content if b.type == "text")


def call_gemini(text=None, images=None):
    if gemini_client is None:
        return None
    parts = []
    if images:
        for img_bytes, mime in images:
            parts.append(google_types.Part.from_bytes(data=img_bytes, mime_type=mime))
    parts.append(compose_instruction(text, bool(images)))
    resp = gemini_client.models.generate_content(
        model=GEMINI_MODEL,
        contents=parts,
        config=google_types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT),
    )
    return resp.text


def call_backup_tier(tier_client, model, text):
    resp = tier_client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": compose_instruction(text, False)},
        ],
        temperature=0.1,
        max_tokens=6000,
    )
    return resp.choices[0].message.content


def parse_ai_json(raw):
    if not raw:
        return None
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?", "", cleaned).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end == -1:
        return None
    try:
        return json.loads(cleaned[start:end + 1])
    except Exception:
        return None


def solve_with_fallback(text=None, images=None):
    """Try tiers in order; return (parsed_json, source_tag) or (None, None)."""
    # Tier 1: Claude — handles both text and vision
    try:
        parsed = parse_ai_json(call_claude(text=text, images=images))
        if parsed and parsed.get("questions"):
            return parsed, "claude"
    except Exception:
        pass

    # Tier 2: Gemini — handles both text and vision
    try:
        parsed = parse_ai_json(call_gemini(text=text, images=images))
        if parsed and parsed.get("questions"):
            return parsed, "gemini"
    except Exception:
        pass

    # If we started from images only and both vision tiers failed, OCR them
    # so the text-only backup chain still has something to work with.
    working_text = text
    if images and not working_text:
        chunks = [ocr_image(img_bytes) for img_bytes, _ in images]
        working_text = "\n\n".join(c for c in chunks if c).strip()
        if not working_text:
            return None, None

    # Tiers 3-7: text-only backups
    for label, tag, tier_client, model in BACKUP_TIERS:
        if tier_client is None:
            continue
        try:
            parsed = parse_ai_json(call_backup_tier(tier_client, model, working_text))
            if parsed and parsed.get("questions"):
                return parsed, tag
        except Exception:
            continue

    return None, None


# ════════════════════════════════════════════════════════════════
# ROUTES
# ════════════════════════════════════════════════════════════════
@app.route("/")
def index():
    return render_template_string(PAGE_HTML)


@app.route("/api/solve", methods=["POST"])
def api_solve():
    text_input = None
    images = []

    if request.content_type and "multipart/form-data" in request.content_type:
        files = request.files.getlist("files")
        if not files:
            return jsonify({"error": "No files received."}), 400

        text_chunks = []
        for f in files:
            if not f or not f.filename or not allowed_file(f.filename):
                continue
            ext = f.filename.rsplit(".", 1)[1].lower()
            data = f.read()
            if ext == "pdf":
                pdf_text, pdf_images = extract_pdf(data)
                if pdf_text:
                    text_chunks.append(pdf_text)
                else:
                    images.extend((img, "image/png") for img in pdf_images)
            elif ext == "docx":
                docx_text = extract_docx(data)
                if docx_text:
                    text_chunks.append(docx_text)
            elif ext in ("png", "jpg", "jpeg"):
                mime = "image/png" if ext == "png" else "image/jpeg"
                images.append((data, mime))

        if text_chunks:
            text_input = "\n\n---\n\n".join(text_chunks)
    else:
        payload = request.get_json(silent=True) or {}
        text_input = (payload.get("problem") or "").strip()
        if not text_input:
            return jsonify({"error": "No problem text received."}), 400

    if not text_input and not images:
        return jsonify({"error": "Couldn't read any content from the uploaded file(s)."}), 400

    parsed, source = solve_with_fallback(text=text_input, images=images or None)
    if not parsed:
        return jsonify({"error": "All AI providers are currently unavailable. Please try again shortly."}), 503

    return jsonify({"questions": parsed.get("questions", []), "source": source})


# ════════════════════════════════════════════════════════════════
# FRONTEND
# ════════════════════════════════════════════════════════════════
PAGE_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>MathSolve AI — BS/MS Mathematics Solver</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Fraunces:ital,opsz,wght@0,9..144,400;0,9..144,600;1,9..144,500&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap" rel="stylesheet">
<link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/KaTeX/0.16.9/katex.min.css">
<script src="https://cdnjs.cloudflare.com/ajax/libs/KaTeX/0.16.9/katex.min.js"></script>
<script src="https://cdnjs.cloudflare.com/ajax/libs/KaTeX/0.16.9/contrib/auto-render.min.js"></script>
<style>
:root{
  --bg:#12121f; --panel:#191a2c; --panel2:#1f2036; --border:#2a2b45;
  --text:#edeef5; --text2:#a4a5c2; --text3:#6d6e8f;
  --accent:#8b7fff; --accent2:#6a5fd6; --gold:#f2b807; --green:#4ade80; --red:#f87171;
  --font-display:'Fraunces',serif; --font-body:'Inter',sans-serif; --font-mono:'JetBrains Mono',monospace;
}
*{box-sizing:border-box;margin:0;padding:0}
body{
  background:radial-gradient(ellipse at top,#181933 0%,var(--bg) 55%);
  color:var(--text); font-family:var(--font-body); min-height:100vh; line-height:1.55;
}
.wrap{max-width:840px;margin:0 auto;padding:0 1.25rem 5rem}

/* ── Header ── */
header{padding:2rem 0 1rem;display:flex;align-items:center;gap:.6rem}
.logo{font-family:var(--font-display);font-size:1.35rem;font-weight:600;letter-spacing:-.01em}
.logo em{color:var(--accent);font-style:italic}

/* ── Hero ── */
.hero{padding:2.5rem 0 2rem;border-bottom:1px solid var(--border)}
.hero h1{
  font-family:var(--font-display);font-style:italic;font-weight:500;
  font-size:clamp(2rem,5vw,3rem);line-height:1.08;letter-spacing:-.01em;
  background:linear-gradient(135deg,#fff 30%,var(--accent) 100%);
  -webkit-background-clip:text;background-clip:text;color:transparent;
}
.hero p{color:var(--text2);margin-top:.9rem;font-size:1.02rem;max-width:52ch}
.hero .topics{margin-top:1.1rem;display:flex;flex-wrap:wrap;gap:.4rem}
.topics span{
  font-family:var(--font-mono);font-size:.7rem;color:var(--text3);
  border:1px solid var(--border);border-radius:20px;padding:.25rem .65rem;
}

/* ── Input card ── */
.card{
  background:var(--panel);border:1px solid var(--border);border-radius:16px;
  margin-top:1.75rem;overflow:hidden;
}
.tabs{display:flex;border-bottom:1px solid var(--border)}
.tab{
  flex:1;padding:.9rem 1rem;text-align:center;font-size:.88rem;font-weight:600;
  color:var(--text3);cursor:pointer;transition:.15s;border-bottom:2px solid transparent;
}
.tab.active{color:var(--text);border-bottom-color:var(--accent)}
.tab-body{padding:1.25rem}
.tab-pane{display:none}
.tab-pane.active{display:block}

textarea{
  width:100%;min-height:130px;background:var(--panel2);border:1px solid var(--border);
  border-radius:10px;padding:.85rem 1rem;color:var(--text);font-family:var(--font-body);
  font-size:.95rem;resize:vertical;outline:none;
}
textarea:focus{border-color:var(--accent)}
textarea::placeholder{color:var(--text3)}

.dropzone{
  border:1.5px dashed var(--border);border-radius:12px;padding:2rem 1rem;
  text-align:center;cursor:pointer;transition:.15s;
}
.dropzone.drag{border-color:var(--accent);background:rgba(139,127,255,.06)}
.dropzone p{color:var(--text2);font-size:.9rem;margin-top:.35rem}
.dropzone .dz-icon{font-size:1.6rem}
.dropzone small{color:var(--text3);display:block;margin-top:.3rem;font-size:.75rem}
#fileInput{display:none}

.file-chips{display:flex;flex-wrap:wrap;gap:.5rem;margin-top:.9rem}
.chip{
  display:flex;align-items:center;gap:.4rem;background:var(--panel2);
  border:1px solid var(--border);border-radius:8px;padding:.35rem .6rem;
  font-size:.8rem;color:var(--text2);
}
.chip button{background:none;border:none;color:var(--text3);cursor:pointer;font-size:.9rem;line-height:1}
.chip button:hover{color:var(--red)}

.solve-btn{
  margin-top:1rem;width:100%;background:linear-gradient(135deg,var(--accent),var(--accent2));
  color:#fff;border:none;border-radius:10px;padding:.85rem;font-size:.95rem;font-weight:600;
  cursor:pointer;transition:.15s;font-family:var(--font-body);
}
.solve-btn:hover{filter:brightness(1.08)}
.solve-btn:disabled{opacity:.55;cursor:not-allowed}

/* ── Loading ── */
.loading{display:none;align-items:center;gap:.7rem;margin-top:1.5rem;color:var(--text2);font-size:.88rem}
.loading.show{display:flex}
.spinner{
  width:16px;height:16px;border:2px solid var(--border);border-top-color:var(--accent);
  border-radius:50%;animation:spin .7s linear infinite;
}
@keyframes spin{to{transform:rotate(360deg)}}

/* ── Error ── */
.error-box{
  display:none;margin-top:1.25rem;background:rgba(248,113,113,.08);
  border:1px solid rgba(248,113,113,.3);color:#fca5a5;border-radius:10px;
  padding:.9rem 1rem;font-size:.87rem;
}

/* ── Results / proof cards ── */
#results{margin-top:2rem;display:flex;flex-direction:column;gap:1.5rem}
.qcard{
  background:var(--panel);border:1px solid var(--border);border-radius:16px;
  padding:1.5rem 1.5rem 1.25rem;animation:fadeIn .35s ease both;
}
@keyframes fadeIn{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:translateY(0)}}
.qhead{display:flex;align-items:baseline;justify-content:space-between;gap:1rem;margin-bottom:.9rem}
.qnum{
  font-family:var(--font-mono);font-size:.72rem;color:var(--accent);
  border:1px solid var(--border);border-radius:20px;padding:.2rem .65rem;white-space:nowrap;
}
.qtopic{font-family:var(--font-mono);font-size:.7rem;color:var(--text3)}
.qtext{font-size:1rem;color:var(--text);margin-bottom:1.1rem;font-weight:500}

.rail{position:relative;padding-left:1.6rem}
.rail::before{
  content:'';position:absolute;left:.42rem;top:.35rem;bottom:.35rem;width:1.5px;
  background:linear-gradient(var(--accent),var(--border));
}
.step{position:relative;margin-bottom:.85rem;font-size:.92rem;color:var(--text2)}
.step::before{
  content:attr(data-n);position:absolute;left:-1.6rem;top:.05rem;width:1.15rem;height:1.15rem;
  background:var(--panel2);border:1.5px solid var(--accent);border-radius:50%;
  font-family:var(--font-mono);font-size:.62rem;color:var(--accent);
  display:flex;align-items:center;justify-content:center;
}

.answer-box{
  margin-top:1.1rem;margin-left:1.6rem;background:rgba(242,184,7,.07);
  border:1px solid rgba(242,184,7,.3);border-radius:10px;padding:.8rem 1rem;
  display:flex;align-items:flex-start;gap:.6rem;
}
.answer-box .seal{color:var(--gold);font-size:1.1rem;line-height:1.3}
.answer-box .val{color:var(--text);font-size:.95rem}

.theory{margin-top:1rem;border-top:1px solid var(--border);padding-top:.9rem}
.theory summary{
  cursor:pointer;font-size:.82rem;color:var(--text3);font-family:var(--font-mono);
  list-style:none;display:flex;align-items:center;gap:.4rem;
}
.theory summary::-webkit-details-marker{display:none}
.theory summary::before{content:'▸';transition:.15s}
.theory[open] summary::before{transform:rotate(90deg)}
.theory .body{margin-top:.7rem;color:var(--text2);font-size:.9rem}

.source-tag{
  margin-top:.5rem;text-align:right;font-family:var(--font-mono);font-size:.68rem;color:var(--text3);
}

footer{text-align:center;color:var(--text3);font-size:.78rem;margin-top:3rem}
@media(max-width:520px){.qhead{flex-direction:column;align-items:flex-start;gap:.3rem}}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <span class="logo">∫ MathSolve <em>AI</em></span>
  </header>

  <section class="hero">
    <h1>Show your work.<br>We'll show ours.</h1>
    <p>A step-by-step solver for undergraduate and graduate mathematics — type a problem
       or upload a worksheet, and get the full derivation followed by the theory behind it.</p>
    <div class="topics">
      <span>Real Analysis</span><span>Linear Algebra</span><span>Abstract Algebra</span>
      <span>ODEs / PDEs</span><span>Topology</span><span>Probability</span>
      <span>Number Theory</span><span>Calculus</span>
    </div>
  </section>

  <div class="card">
    <div class="tabs">
      <div class="tab active" data-tab="type">Type a Problem</div>
      <div class="tab" data-tab="upload">Upload Files</div>
    </div>
    <div class="tab-body">
      <div class="tab-pane active" id="pane-type">
        <textarea id="problemText" placeholder="e.g. Prove that every Cauchy sequence in R^n converges, or: Find the eigenvalues of [[2,1],[1,2]]"></textarea>
      </div>
      <div class="tab-pane" id="pane-upload">
        <div class="dropzone" id="dropzone">
          <div class="dz-icon">📎</div>
          <p><strong>Drop files here</strong> or click to browse</p>
          <small>PDF · PNG · JPG · JPEG · DOCX — multiple files supported</small>
        </div>
        <input type="file" id="fileInput" multiple accept=".pdf,.png,.jpg,.jpeg,.docx">
        <div class="file-chips" id="fileChips"></div>
      </div>
      <button class="solve-btn" id="solveBtn" onclick="solve()">Solve</button>
      <div class="loading" id="loading"><div class="spinner"></div><span id="loadingMsg">Working through the problem…</span></div>
      <div class="error-box" id="errorBox"></div>
    </div>
  </div>

  <div id="results"></div>

  <footer>MathSolve AI · Step-by-step solutions with theoretical grounding · Not a substitute for verifying your own work</footer>
</div>

<script>
let activeTab = 'type';
let selectedFiles = [];

document.querySelectorAll('.tab').forEach(t => {
  t.addEventListener('click', () => {
    document.querySelectorAll('.tab').forEach(x => x.classList.remove('active'));
    document.querySelectorAll('.tab-pane').forEach(x => x.classList.remove('active'));
    t.classList.add('active');
    activeTab = t.dataset.tab;
    document.getElementById('pane-' + activeTab).classList.add('active');
  });
});

const dropzone = document.getElementById('dropzone');
const fileInput = document.getElementById('fileInput');
dropzone.addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', e => addFiles(e.target.files));
['dragover','dragleave','drop'].forEach(evt => {
  dropzone.addEventListener(evt, e => {
    e.preventDefault();
    dropzone.classList.toggle('drag', evt === 'dragover');
    if (evt === 'drop') addFiles(e.dataTransfer.files);
  });
});

function addFiles(fileList) {
  const allowed = ['pdf','png','jpg','jpeg','docx'];
  Array.from(fileList).forEach(f => {
    const ext = f.name.split('.').pop().toLowerCase();
    if (allowed.includes(ext)) selectedFiles.push(f);
  });
  renderChips();
}
function removeFile(idx) {
  selectedFiles.splice(idx, 1);
  renderChips();
}
function renderChips() {
  const box = document.getElementById('fileChips');
  box.innerHTML = selectedFiles.map((f, i) =>
    `<div class="chip">📄 ${escapeHtml(f.name)}<button onclick="removeFile(${i})">✕</button></div>`
  ).join('');
}

async function solve() {
  const btn = document.getElementById('solveBtn');
  const errorBox = document.getElementById('errorBox');
  const loading = document.getElementById('loading');
  errorBox.style.display = 'none';

  let fetchOpts;
  if (activeTab === 'type') {
    const problem = document.getElementById('problemText').value.trim();
    if (!problem) { showError('Type a problem first.'); return; }
    fetchOpts = { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({problem}) };
  } else {
    if (selectedFiles.length === 0) { showError('Add at least one file.'); return; }
    const fd = new FormData();
    selectedFiles.forEach(f => fd.append('files', f));
    fetchOpts = { method:'POST', body: fd };
  }

  btn.disabled = true;
  loading.classList.add('show');
  try {
    const res = await fetch('/api/solve', fetchOpts);
    const data = await res.json();
    if (!res.ok) { showError(data.error || 'Something went wrong.'); return; }
    renderResults(data);
  } catch (err) {
    showError('Network error — please try again.');
  } finally {
    btn.disabled = false;
    loading.classList.remove('show');
  }
}

function showError(msg) {
  const box = document.getElementById('errorBox');
  box.textContent = msg;
  box.style.display = 'block';
}

const SOURCE_LABELS = {
  claude: '✨ Solved by Claude', gemini: '🌟 Solved by Gemini', groq: '⚡ Solved by Groq',
  cerebras: '🚀 Solved by Cerebras', mistral: '🌬️ Solved by Mistral',
  openrouter: '🔀 Solved by OpenRouter', nvidia: '🟩 Solved by NVIDIA NIM'
};

function renderResults(data) {
  const results = document.getElementById('results');
  const qs = data.questions || [];
  results.innerHTML = qs.map(q => `
    <div class="qcard">
      <div class="qhead">
        <span class="qnum">Question ${q.number ?? ''}</span>
        ${q.topic ? `<span class="qtopic">${escapeHtml(q.topic)}</span>` : ''}
      </div>
      <div class="qtext">${escapeHtml(q.question_text || '')}</div>
      <div class="rail">
        ${(q.steps || []).map((s, i) => `<div class="step" data-n="${i+1}">${escapeHtml(s)}</div>`).join('')}
      </div>
      ${q.final_answer ? `
      <div class="answer-box">
        <span class="seal">∴</span>
        <span class="val">${escapeHtml(q.final_answer)}</span>
      </div>` : ''}
      ${q.theory ? `
      <details class="theory">
        <summary>Theory &amp; concepts used</summary>
        <div class="body">${escapeHtml(q.theory)}</div>
      </details>` : ''}
      <div class="source-tag">${SOURCE_LABELS[data.source] || ''}</div>
    </div>
  `).join('');

  renderMathInElement(results, {
    delimiters: [
      {left:'\\[', right:'\\]', display:true},
      {left:'\\(', right:'\\)', display:false},
      {left:'$$', right:'$$', display:true},
      {left:'$', right:'$', display:false}
    ],
    throwOnError:false
  });
  results.scrollIntoView({behavior:'smooth', block:'start'});
}

function escapeHtml(str){
  return String(str)
    .replace(/&/g,'&amp;').replace(/</g,'&lt;')
    .replace(/>/g,'&gt;').replace(/"/g,'&quot;');
}
</script>
</body>
</html>"""


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5001))
    print(f"\n{'='*55}\n  MathSolve AI\n  http://0.0.0.0:{port}\n{'='*55}\n")
    app.run(host="0.0.0.0", port=port, debug=False)
