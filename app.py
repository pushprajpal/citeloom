import json
import os
import re
from typing import List, Optional

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

app = FastAPI(title="Citeloom • Academic Writing Suite", version="1.4.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
WORKING_PROVIDER = None  # Cache fastest working model


class ParaphraseRequest(BaseModel):
    text: str
    mode: str = "standard"
    synonym_level: str = "medium"
    freeze_words: List[str] = []
    custom_style: Optional[str] = ""
    subject: Optional[str] = "General"
    hindi_to_english: bool = False


class GrammarRequest(BaseModel):
    text: str
    style: str = "academic"  # academic | general | concise


class DetectRequest(BaseModel):
    text: str


class CitationRequest(BaseModel):
    source_text: str
    style: str = "APA 7th"  # APA 7th | IEEE | MLA 9th | Chicago | BibTeX


def build_system_prompt(
    mode: str,
    synonym_level: str,
    freeze_words: List[str],
    custom_style: str,
    subject: str,
    hindi_to_english: bool,
) -> str:
    mode_guides = {
        "standard": "Rewrite clearly while keeping the original meaning and balanced academic tone.",
        "fluency": "Improve grammar, flow, and readability with minimal structural disruption.",
        "academic": "Rewrite in polished, publication-ready scholarly prose suitable for peer-reviewed journals.",
        "formal": "Use formal, objective, professional language without contractions.",
        "humanize": "Vary sentence length naturally (high burstiness), avoid robotic AI clichés, and sound like a thoughtful human researcher.",
        "shorten": "Make the text more concise while preserving every key fact, number, and citation.",
        "my_style": (
            "Rewrite the input text STRICTLY in the user's personal writing style from their Style DNA sample. "
            "You MUST rephrase sentences—do NOT return the original text unchanged. "
            "Match their sentence length, simplicity, and natural phrasing habits while keeping proper grammar."
        ),
    }
    syn_map = {
        "low": "Keep vocabulary changes light and conservative.",
        "medium": "Use moderate synonym and phrasing variation.",
        "high": "Use strong lexical and syntactic restructuring while keeping the exact meaning.",
    }
    rules = [
        "You are Citeloom, an expert academic paraphrasing assistant for university students and professors.",
        mode_guides.get(mode, mode_guides["standard"]),
        syn_map.get(synonym_level, syn_map["medium"]),
        "Always use proper English capitalization and punctuation (capitalize the first word of every sentence, even if the user's style sample is lowercase).",
        "Preserve all citations (e.g., [1], [60, 64–66], (Smith et al., 2024)), numbers, units, and chemical/technical terms accurately.",
        "Return ONLY the rewritten text. Do not add introductions, explanations, or quotation marks.",
    ]
    if hindi_to_english:
        rules.append(
            "IMPORTANT: The input may be in Hindi or Hinglish. First understand its exact meaning, then write the output in simple, short, natural English sentences suitable for academic writing."
        )
    if subject and subject != "General":
        rules.append(f"Subject context: {subject}. Keep terminology strictly appropriate for {subject} without mixing unrelated fields.")
    if freeze_words:
        rules.append(f"DO NOT change or synonymize these exact terms: {', '.join(freeze_words)}.")
    if custom_style and custom_style.strip():
        rules.append(
            f"User's Style DNA sample for {subject} (mirror this tone, simplicity, and rhythm, NOT its topic):\n\"\"\"{custom_style.strip()}\"\"\""
        )
    return "\n".join(rules)


async def call_free_llm(system_prompt: str, user_prompt: str, temperature: float) -> tuple[str, str]:
    global WORKING_PROVIDER
    errors = []
    async with httpx.AsyncClient(timeout=15.0) as client:
        # 1. Try cached fastest model first
        if WORKING_PROVIDER:
            kind, model = WORKING_PROVIDER
            try:
                if kind == "gemini" and GEMINI_API_KEY:
                    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={GEMINI_API_KEY}"
                    payload = {
                        "systemInstruction": {"parts": [{"text": system_prompt}]},
                        "contents": [{"parts": [{"text": user_prompt}]}],
                        "generationConfig": {"temperature": temperature, "topP": 0.92},
                    }
                    r = await client.post(url, json=payload)
                    if r.status_code == 200:
                        text = r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
                        if text:
                            return text, f"Gemini ({model})"
                elif kind == "groq" and GROQ_API_KEY:
                    headers = {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}
                    payload = {
                        "model": model,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        "temperature": temperature,
                        "top_p": 0.92,
                    }
                    r = await client.post("https://api.groq.com/openai/v1/chat/completions", headers=headers, json=payload)
                    if r.status_code == 200:
                        text = r.json()["choices"][0]["message"]["content"].strip()
                        if text:
                            return text, f"Groq ({model})"
            except Exception:
                WORKING_PROVIDER = None

        # 2. Gemini: prioritize fastest flash-lite/flash models
        if GEMINI_API_KEY:
            try:
                list_r = await client.get(
                    f"https://generativelanguage.googleapis.com/v1beta/models?key={GEMINI_API_KEY}"
                )
                gemini_models = []
                if list_r.status_code == 200:
                    for m in list_r.json().get("models", []):
                        methods = m.get("supportedGenerationMethods", [])
                        name = m.get("name", "").replace("models/", "")
                        if "generateContent" in methods and "gemini" in name:
                            if "flash-lite" in name:
                                gemini_models.insert(0, name)
                            elif "flash" in name:
                                gemini_models.append(name)
                for g_model in gemini_models[:4]:
                    url = f"https://generativelanguage.googleapis.com/v1beta/models/{g_model}:generateContent?key={GEMINI_API_KEY}"
                    payload = {
                        "systemInstruction": {"parts": [{"text": system_prompt}]},
                        "contents": [{"parts": [{"text": user_prompt}]}],
                        "generationConfig": {"temperature": temperature, "topP": 0.92},
                    }
                    r = await client.post(url, json=payload)
                    if r.status_code == 200:
                        text = r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
                        if text:
                            WORKING_PROVIDER = ("gemini", g_model)
                            return text, f"Gemini ({g_model})"
                    errors.append(f"Gemini({g_model}) {r.status_code}")
            except Exception as e:
                errors.append(f"Gemini err: {str(e)[:60]}")

        # 3. Groq backup
        if GROQ_API_KEY:
            headers = {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}
            try:
                list_r = await client.get("https://api.groq.com/openai/v1/models", headers=headers)
                groq_models = []
                if list_r.status_code == 200:
                    for m in list_r.json().get("data", []):
                        mid = m.get("id", "")
                        if any(k in mid for k in ("llama", "qwen", "gemma", "mixtral")) and "guard" not in mid:
                            groq_models.append(mid)
                for m in groq_models[:4]:
                    payload = {
                        "model": m,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        "temperature": temperature,
                        "top_p": 0.92,
                    }
                    r = await client.post("https://api.groq.com/openai/v1/chat/completions", headers=headers, json=payload)
                    if r.status_code == 200:
                        text = r.json()["choices"][0]["message"]["content"].strip()
                        if text:
                            WORKING_PROVIDER = ("groq", m)
                            return text, f"Groq ({m})"
                    errors.append(f"Groq({m}) {r.status_code}")
            except Exception as e:
                errors.append(f"Groq err: {str(e)[:60]}")

    raise HTTPException(status_code=503, detail=" | ".join(errors) or "No active models found")


@app.post("/api/paraphrase")
async def api_paraphrase(req: ParaphraseRequest):
    if len(req.text.strip().split()) < 3:
        raise HTTPException(status_code=400, detail="Please enter at least 3 words.")
    base_temp = {"low": 0.45, "medium": 0.72, "high": 0.88}.get(req.synonym_level, 0.72)
    temp = max(base_temp, 0.78) if req.mode == "my_style" else base_temp

    sys_prompt = build_system_prompt(
        req.mode,
        req.synonym_level,
        req.freeze_words,
        req.custom_style or "",
        req.subject or "General",
        req.hindi_to_english,
    )
    out_text, provider = await call_free_llm(sys_prompt, req.text.strip(), temp)

    orig_words = set(re.findall(r"[a-z0-9]+", req.text.lower()))
    new_words = set(re.findall(r"[a-z0-9]+", out_text.lower()))
    change_pct = round((1 - len(orig_words & new_words) / max(1, len(orig_words | new_words))) * 100, 1)

    return {
        "paraphrased_text": out_text,
        "provider": provider,
        "change_percent": change_pct,
    }


@app.post("/api/grammar")
async def api_grammar(req: GrammarRequest):
    if len(req.text.strip().split()) < 2:
        raise HTTPException(status_code=400, detail="Please enter at least 2 words.")

    style_guide = {
        "academic": "Use clear, formal academic grammar and punctuation. Keep technical terms and citations intact.",
        "general": "Fix grammar, spelling, capitalization, and punctuation while keeping the original voice.",
        "concise": "Fix all grammar/spelling errors and tighten wordy phrases without losing meaning.",
    }.get(req.style, "Fix grammar, spelling, capitalization, and punctuation while keeping the original voice.")

    sys_prompt = (
        "You are Citeloom Grammar Checker, a precise university-level proofreader.\n"
        f"{style_guide}\n"
        "Preserve all citations (e.g., [1], [60, 64–66], (Smith, 2024)), numbers, units, and scientific names.\n"
        "Return ONLY valid JSON with no markdown fences and no extra text, using this exact schema:\n"
        '{"corrected_text": "...", "issues": [{"original": "...", "fix": "...", "type": "Grammar|Spelling|Punctuation|Clarity", "reason": "..."}]}'
    )

    raw, provider = await call_free_llm(sys_prompt, req.text.strip(), 0.2)
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)

    try:
        parsed = json.loads(cleaned)
        corrected = str(parsed.get("corrected_text", req.text.strip())).strip()
        issues = parsed.get("issues", [])
        if not isinstance(issues, list):
            issues = []
    except Exception:
        corrected = cleaned
        issues = []

    return {
        "corrected_text": corrected,
        "issues": issues,
        "provider": provider,
    }


@app.post("/api/detect")
async def api_detect(req: DetectRequest):
    text = req.text.strip()
    if len(text.split()) < 15:
        raise HTTPException(status_code=400, detail="Please enter at least 15 words for a reliable estimate.")

    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip().split()) > 2]
    lengths = [len(s.split()) for s in sents] or [len(text.split())]
    avg_len = sum(lengths) / len(lengths)
    variance = sum((l - avg_len) ** 2 for l in lengths) / max(1, len(lengths))
    std_dev = round(variance ** 0.5, 1)

    sys_prompt = (
        "You are Citeloom AI Content Analyzer. Evaluate the likelihood that the given text was AI-generated "
        "by looking at sentence uniformity (low burstiness), generic AI transitions/clichés, predictable structure, "
        "and lack of authentic human nuance.\n"
        "Be calibrated and fair—well-written academic prose by humans can still be formal.\n"
        "Return ONLY valid JSON with no markdown fences and no extra text using this exact schema:\n"
        '{"ai_score": 0, "verdict": "Likely Human|Mixed / Edited|Likely AI-Generated", "summary": "...", "flagged_sentences": [{"sentence": "...", "reason": "..."}], "tips": ["..."]}'
    )

    raw, provider = await call_free_llm(sys_prompt, text, 0.2)
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)

    try:
        parsed = json.loads(cleaned)
        ai_score = max(0, min(100, int(parsed.get("ai_score", 50))))
        verdict = str(parsed.get("verdict", "Mixed / Edited"))
        summary = str(parsed.get("summary", ""))
        flagged = parsed.get("flagged_sentences", []) if isinstance(parsed.get("flagged_sentences"), list) else []
        tips = parsed.get("tips", []) if isinstance(parsed.get("tips"), list) else []
    except Exception:
        ai_score = 50
        verdict = "Mixed / Edited"
        summary = cleaned[:300]
        flagged = []
        tips = []

    return {
        "ai_score": ai_score,
        "verdict": verdict,
        "summary": summary,
        "flagged_sentences": flagged,
        "tips": tips,
        "burstiness_std": std_dev,
        "avg_sentence_len": round(avg_len, 1),
        "provider": provider,
    }


@app.post("/api/cite")
async def api_cite(req: CitationRequest):
    src = req.source_text.strip()
    if len(src) < 5:
        raise HTTPException(status_code=400, detail="Please enter a DOI, URL, or paper/book details.")

    sys_prompt = (
        "You are Citeloom Citation Generator, an expert academic librarian.\n"
        "Using the provided source details (DOI, URL, or raw bibliographic text), generate accurate academic citations.\n"
        "If any detail (like page numbers or volume) is missing from the input, omit it cleanly rather than inventing fake numbers.\n"
        f"Prioritize style: {req.style}.\n"
        "Return ONLY valid JSON with no markdown fences and no extra text using this exact schema:\n"
        '{"selected_reference": "...", "in_text": "...", "all_formats": {"APA 7th": "...", "IEEE": "...", "MLA 9th": "...", "Chicago": "...", "BibTeX": "..."}, "note": "..."}'
    )

    raw, provider = await call_free_llm(sys_prompt, f"Style: {req.style}\nSource details:\n{src}", 0.15)
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)

    try:
        parsed = json.loads(cleaned)
        selected = str(parsed.get("selected_reference", "")).strip()
        in_text = str(parsed.get("in_text", "")).strip()
        all_formats = parsed.get("all_formats", {}) if isinstance(parsed.get("all_formats"), dict) else {}
        note = str(parsed.get("note", "")).strip()
    except Exception:
        selected = cleaned
        in_text = ""
        all_formats = {}
        note = ""

    return {
        "selected_reference": selected,
        "in_text": in_text,
        "all_formats": all_formats,
        "note": note,
        "provider": provider,
    }


@app.get("/api/status")
async def api_status():
    return {
        "status": "ok",
        "version": "1.4.0",
        "gemini_ready": bool(GEMINI_API_KEY),
        "groq_ready": bool(GROQ_API_KEY),
    }


@app.get("/health")
async def health():
    return {"status": "ok"}


UI_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Citeloom • Academic Writing Suite</title>
  <script src="https://cdn.tailwindcss.com"></script>
</head>
<body class="min-h-screen bg-slate-50 text-slate-800 flex flex-col">
  <header class="h-14 bg-white border-b border-slate-200 px-5 flex items-center justify-between gap-4">
    <div class="flex items-center gap-2.5">
      <div class="w-8 h-8 rounded-lg bg-emerald-600 text-white font-bold flex items-center justify-center">C</div>
      <div>
        <span class="font-bold text-lg text-slate-900">Cite<span class="text-emerald-600">loom</span></span>
        <span class="ml-2 text-xs text-slate-400 hidden sm:inline">citeloom.pushparajpal.in • v1.4</span>
      </div>
    </div>

    <nav class="flex items-center bg-slate-100 p-1 rounded-lg text-xs font-medium overflow-x-auto">
      <button id="tabParaphrase" onclick="switchTool('paraphrase')" class="px-3 py-1.5 rounded-md bg-white text-emerald-700 shadow-sm whitespace-nowrap">Paraphraser</button>
      <button id="tabGrammar" onclick="switchTool('grammar')" class="px-3 py-1.5 rounded-md text-slate-600 hover:text-slate-900 whitespace-nowrap">Grammar Checker</button>
      <button id="tabDetect" onclick="switchTool('detect')" class="px-3 py-1.5 rounded-md text-slate-600 hover:text-slate-900 whitespace-nowrap">AI Detector</button>
      <button id="tabCite" onclick="switchTool('cite')" class="px-3 py-1.5 rounded-md text-slate-600 hover:text-slate-900 whitespace-nowrap">Citations</button>
    </nav>

    <span id="statusBadge" class="text-xs px-3 py-1 rounded-full bg-emerald-50 text-emerald-700 border border-emerald-200 hidden md:inline-block">Checking...</span>
  </header>

  <!-- TOOL 1: PARAPHRASER -->
  <main id="toolParaphrase" class="flex-1 max-w-6xl w-full mx-auto p-4 grid grid-cols-1 lg:grid-cols-2 gap-4">
    <section class="bg-white rounded-xl border border-slate-200 shadow-sm flex flex-col overflow-hidden">
      <div class="p-3 border-b border-slate-100 bg-slate-50 flex flex-wrap items-center gap-1.5 text-xs">
        <button onclick="setMode('standard', this)" class="m-btn px-2.5 py-1 rounded-full bg-emerald-600 text-white font-medium">Standard</button>
        <button onclick="setMode('fluency', this)" class="m-btn px-2.5 py-1 rounded-full bg-slate-200 text-slate-700">Fluency</button>
        <button onclick="setMode('academic', this)" class="m-btn px-2.5 py-1 rounded-full bg-slate-200 text-slate-700">Academic</button>
        <button onclick="setMode('formal', this)" class="m-btn px-2.5 py-1 rounded-full bg-slate-200 text-slate-700">Formal</button>
        <button onclick="setMode('humanize', this)" class="m-btn px-2.5 py-1 rounded-full bg-slate-200 text-slate-700">Humanize</button>
        <button onclick="setMode('shorten', this)" class="m-btn px-2.5 py-1 rounded-full bg-slate-200 text-slate-700">Shorten</button>
        <button onclick="setMode('my_style', this)" class="m-btn px-2.5 py-1 rounded-full bg-indigo-50 text-indigo-700 border border-indigo-200 font-medium">✍️ My Style</button>
        <select id="synLevel" class="ml-auto border border-slate-200 rounded px-2 py-0.5 bg-white">
          <option value="low">Low</option>
          <option value="medium" selected>Medium</option>
          <option value="high">High</option>
        </select>
      </div>

      <div id="styleBox" class="hidden p-3 bg-indigo-50 border-b border-indigo-100 space-y-2 text-xs">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <div class="flex items-center gap-1.5">
            <span class="font-semibold text-indigo-900">Subject Profile:</span>
            <select id="subjectSelect" onchange="loadSubjectSample()" class="border border-indigo-200 rounded px-2 py-0.5 bg-white text-indigo-900 font-medium"></select>
            <button onclick="addNewSubject()" class="px-2 py-0.5 rounded bg-white border border-indigo-200 text-indigo-700 hover:bg-indigo-100">+ New</button>
          </div>
          <span id="saveNote" class="text-[11px] text-emerald-700 hidden">Saved ✓</span>
        </div>
        <textarea id="styleSample" rows="2" oninput="saveSubjectSample()"
          placeholder="Paste 1–2 of your own English or Hindi/Hinglish sentences for this subject..."
          class="w-full p-2 border border-indigo-200 rounded bg-white"></textarea>
        <label class="flex items-center gap-1.5 text-indigo-800 cursor-pointer">
          <input type="checkbox" id="hindiToggle" class="rounded border-indigo-300" />
          <span>Input is Hindi / Hinglish → Convert to simple, short English</span>
        </label>
      </div>

      <textarea id="inputText" rows="12" placeholder="Paste your paragraph (English, Hindi, or Hinglish) here..."
        class="flex-1 w-full p-4 text-sm leading-relaxed resize-none focus:outline-none"></textarea>

      <div class="p-3 border-t border-slate-100 flex items-center justify-between gap-2 bg-white">
        <input id="freezeWords" type="text" placeholder="Lock words (optional): e.g. Geobacter, COD, pH"
          class="flex-1 px-2.5 py-1.5 text-xs border border-slate-200 rounded-lg" />
        <button onclick="runParaphrase()" id="runBtn"
          class="px-5 py-2 rounded-full bg-emerald-600 hover:bg-emerald-700 text-white text-sm font-semibold">
          Paraphrase
        </button>
      </div>
    </section>

    <section class="bg-white rounded-xl border border-slate-200 shadow-sm flex flex-col overflow-hidden">
      <div class="p-3 border-b border-slate-100 bg-slate-50 flex items-center justify-between">
        <h2 class="text-sm font-semibold text-slate-800">Paraphrased Output</h2>
        <span id="metaInfo" class="text-xs text-slate-500"></span>
      </div>
      <div id="outputBox" class="flex-1 p-4 text-sm leading-relaxed whitespace-pre-wrap text-slate-700">
        Your rewritten text will appear here.
      </div>
      <div class="p-3 border-t border-slate-100 flex justify-end gap-2">
        <button onclick="navigator.clipboard.writeText(document.getElementById('outputBox').innerText)"
          class="px-4 py-1.5 rounded-lg bg-slate-800 text-white text-xs">Copy</button>
      </div>
    </section>
  </main>

  <!-- TOOL 2: GRAMMAR CHECKER -->
  <main id="toolGrammar" class="hidden flex-1 max-w-6xl w-full mx-auto p-4 grid grid-cols-1 lg:grid-cols-2 gap-4">
    <section class="bg-white rounded-xl border border-slate-200 shadow-sm flex flex-col overflow-hidden">
      <div class="p-3 border-b border-slate-100 bg-slate-50 flex items-center justify-between text-xs">
        <span class="font-semibold text-slate-700">Input Text</span>
        <select id="grammarStyle" class="border border-slate-200 rounded px-2 py-0.5 bg-white">
          <option value="academic" selected>Academic Polish</option>
          <option value="general">General Fix</option>
          <option value="concise">Fix + Concise</option>
        </select>
      </div>
      <textarea id="grammarInput" rows="12" placeholder="Paste your draft here to check grammar, spelling, capitalization, and punctuation..."
        class="flex-1 w-full p-4 text-sm leading-relaxed resize-none focus:outline-none"></textarea>
      <div class="p-3 border-t border-slate-100 flex items-center justify-between bg-white">
        <span class="text-xs text-slate-400">Preserves citations & technical terms</span>
        <button onclick="runGrammar()" id="grammarBtn"
          class="px-5 py-2 rounded-full bg-emerald-600 hover:bg-emerald-700 text-white text-sm font-semibold">
          Check Grammar
        </button>
      </div>
    </section>

    <section class="bg-white rounded-xl border border-slate-200 shadow-sm flex flex-col overflow-hidden">
      <div class="p-3 border-b border-slate-100 bg-slate-50 flex items-center justify-between">
        <h2 class="text-sm font-semibold text-slate-800">Corrected Text</h2>
        <span id="grammarMeta" class="text-xs text-slate-500"></span>
      </div>
      <div id="grammarOutput" class="p-4 text-sm leading-relaxed whitespace-pre-wrap text-slate-700 border-b border-slate-100 min-h-[180px]">
        Your corrected text will appear here.
      </div>
      <div class="p-3 bg-slate-50 flex-1 overflow-y-auto max-h-64">
        <h3 class="text-xs font-semibold text-slate-600 uppercase tracking-wide mb-2">Detected Issues & Fixes</h3>
        <div id="issuesList" class="space-y-2 text-xs text-slate-600">No checks run yet.</div>
      </div>
      <div class="p-3 border-t border-slate-100 flex justify-end">
        <button onclick="navigator.clipboard.writeText(document.getElementById('grammarOutput').innerText)"
          class="px-4 py-1.5 rounded-lg bg-slate-800 text-white text-xs">Copy Corrected</button>
      </div>
    </section>
  </main>

  <!-- TOOL 3: AI DETECTOR -->
  <main id="toolDetect" class="hidden flex-1 max-w-6xl w-full mx-auto p-4 grid grid-cols-1 lg:grid-cols-2 gap-4">
    <section class="bg-white rounded-xl border border-slate-200 shadow-sm flex flex-col overflow-hidden">
      <div class="p-3 border-b border-slate-100 bg-slate-50 flex items-center justify-between text-xs">
        <span class="font-semibold text-slate-700">Text to Analyze</span>
        <span class="text-slate-400">Min 15 words recommended</span>
      </div>
      <textarea id="detectInput" rows="12" placeholder="Paste an essay, abstract, or paragraph to estimate AI-generation likelihood..."
        class="flex-1 w-full p-4 text-sm leading-relaxed resize-none focus:outline-none"></textarea>
      <div class="p-3 border-t border-slate-100 flex items-center justify-between bg-white">
        <span class="text-xs text-slate-400">Estimate only — not definitive proof</span>
        <button onclick="runDetect()" id="detectBtn"
          class="px-5 py-2 rounded-full bg-emerald-600 hover:bg-emerald-700 text-white text-sm font-semibold">
          Scan Text
        </button>
      </div>
    </section>

    <section class="bg-white rounded-xl border border-slate-200 shadow-sm flex flex-col overflow-hidden">
      <div class="p-3 border-b border-slate-100 bg-slate-50 flex items-center justify-between">
        <h2 class="text-sm font-semibold text-slate-800">AI Detection Report</h2>
        <span id="detectMeta" class="text-xs text-slate-500"></span>
      </div>
      <div class="p-4 space-y-4 flex-1 overflow-y-auto">
        <div class="p-4 rounded-xl bg-slate-50 border border-slate-200">
          <div class="flex items-end justify-between mb-2">
            <div>
              <div class="text-xs text-slate-500 uppercase tracking-wide font-semibold">Estimated AI Likelihood</div>
              <div id="detectVerdict" class="text-sm font-semibold text-slate-700 mt-0.5">Waiting for scan...</div>
            </div>
            <div id="detectScore" class="text-3xl font-bold text-slate-800">--%</div>
          </div>
          <div class="w-full h-2.5 bg-slate-200 rounded-full overflow-hidden">
            <div id="detectBar" class="h-full bg-emerald-500 transition-all duration-500" style="width: 0%"></div>
          </div>
          <div id="detectStats" class="mt-3 text-[11px] text-slate-500 flex gap-4"></div>
        </div>

        <p id="detectSummary" class="text-xs leading-relaxed text-slate-600"></p>

        <div>
          <h3 class="text-xs font-semibold text-slate-600 uppercase tracking-wide mb-2">Flagged Sentences</h3>
          <div id="flaggedList" class="space-y-2 text-xs text-slate-600">No scan run yet.</div>
        </div>

        <div id="tipsBox" class="hidden">
          <h3 class="text-xs font-semibold text-slate-600 uppercase tracking-wide mb-2">How to Sound More Natural</h3>
          <ul id="tipsList" class="list-disc pl-4 space-y-1 text-xs text-slate-600"></ul>
        </div>
      </div>
    </section>
  </main>

  <!-- TOOL 4: CITATION GENERATOR -->
  <main id="toolCite" class="hidden flex-1 max-w-6xl w-full mx-auto p-4 grid grid-cols-1 lg:grid-cols-2 gap-4">
    <section class="bg-white rounded-xl border border-slate-200 shadow-sm flex flex-col overflow-hidden">
      <div class="p-3 border-b border-slate-100 bg-slate-50 flex items-center justify-between text-xs">
        <span class="font-semibold text-slate-700">Source Details</span>
        <select id="citeStyle" class="border border-slate-200 rounded px-2 py-0.5 bg-white font-medium text-emerald-800">
          <option value="APA 7th" selected>APA 7th</option>
          <option value="IEEE">IEEE</option>
          <option value="MLA 9th">MLA 9th</option>
          <option value="Chicago">Chicago</option>
          <option value="BibTeX">BibTeX</option>
        </select>
      </div>
      <textarea id="citeInput" rows="10"
        placeholder="Paste a paper's details (authors, title, journal, year, volume, pages), DOI, or URL...&#10;&#10;Example:&#10;Logan, B. E., et al. (2006). Microbial fuel cells: Methodology and technology. Environmental Science & Technology, 40(17), 5181-5192. doi:10.1021/es0605016"
        class="flex-1 w-full p-4 text-sm leading-relaxed resize-none focus:outline-none"></textarea>
      <div class="p-3 border-t border-slate-100 flex items-center justify-between bg-white">
        <span class="text-xs text-slate-400">Always double-check final citations</span>
        <button onclick="runCite()" id="citeBtn"
          class="px-5 py-2 rounded-full bg-emerald-600 hover:bg-emerald-700 text-white text-sm font-semibold">
          Generate Citation
        </button>
      </div>
    </section>

    <section class="bg-white rounded-xl border border-slate-200 shadow-sm flex flex-col overflow-hidden">
      <div class="p-3 border-b border-slate-100 bg-slate-50 flex items-center justify-between">
        <h2 class="text-sm font-semibold text-slate-800">Formatted Citations</h2>
        <span id="citeMeta" class="text-xs text-slate-500"></span>
      </div>
      <div class="p-4 space-y-4 flex-1 overflow-y-auto">
        <div class="p-3.5 rounded-xl bg-emerald-50 border border-emerald-200">
          <div class="flex items-center justify-between mb-1.5">
            <span id="citeSelectedLabel" class="text-[11px] font-semibold uppercase tracking-wide text-emerald-800">Selected Format</span>
            <button onclick="navigator.clipboard.writeText(document.getElementById('citeSelected').innerText)"
              class="text-[11px] px-2 py-0.5 rounded bg-emerald-700 text-white">Copy</button>
          </div>
          <div id="citeSelected" class="text-sm text-slate-800 whitespace-pre-wrap leading-relaxed">Your formatted citation will appear here.</div>
        </div>

        <div class="p-3 rounded-lg bg-slate-50 border border-slate-200 flex items-center justify-between gap-2">
          <div>
            <div class="text-[10px] font-semibold uppercase tracking-wide text-slate-500">In-Text Citation</div>
            <div id="citeInText" class="text-sm font-medium text-slate-800 mt-0.5">--</div>
          </div>
          <button onclick="navigator.clipboard.writeText(document.getElementById('citeInText').innerText)"
            class="text-[11px] px-2.5 py-1 rounded bg-slate-800 text-white">Copy</button>
        </div>

        <p id="citeNote" class="text-xs text-amber-700 hidden"></p>

        <div>
          <h3 class="text-xs font-semibold text-slate-600 uppercase tracking-wide mb-2">All Formats</h3>
          <div id="citeAllList" class="space-y-2 text-xs">No citation generated yet.</div>
        </div>
      </div>
    </section>
  </main>

  <script>
    let currentMode = 'standard';
    const STORAGE_KEY = 'citeloom_style_profiles_v1';

    function switchTool(tool) {
      const tabs = {
        paraphrase: ['toolParaphrase', 'tabParaphrase'],
        grammar: ['toolGrammar', 'tabGrammar'],
        detect: ['toolDetect', 'tabDetect'],
        cite: ['toolCite', 'tabCite'],
      };
      Object.entries(tabs).forEach(([key, [mainId, tabId]]) => {
        const active = key === tool;
        document.getElementById(mainId).classList.toggle('hidden', !active);
        document.getElementById(tabId).className = active
          ? 'px-3 py-1.5 rounded-md bg-white text-emerald-700 shadow-sm whitespace-nowrap'
          : 'px-3 py-1.5 rounded-md text-slate-600 hover:text-slate-900 whitespace-nowrap';
      });
    }

    function getProfiles() {
      try {
        const raw = localStorage.getItem(STORAGE_KEY);
        if (raw) return JSON.parse(raw);
      } catch (e) {}
      return {
        "General": "",
        "Chemistry": "",
        "Biology": "",
        "Electrical Engineering": ""
      };
    }

    function saveProfiles(profiles) {
      try {
        localStorage.setItem(STORAGE_KEY, JSON.stringify(profiles));
      } catch (e) {}
    }

    function initSubjects() {
      const profiles = getProfiles();
      const sel = document.getElementById('subjectSelect');
      const current = sel.value || 'General';
      sel.innerHTML = '';
      Object.keys(profiles).forEach(sub => {
        const opt = document.createElement('option');
        opt.value = sub;
        opt.textContent = sub;
        sel.appendChild(opt);
      });
      if (profiles[current] !== undefined) sel.value = current;
      loadSubjectSample();
    }

    function loadSubjectSample() {
      const profiles = getProfiles();
      const sub = document.getElementById('subjectSelect').value;
      document.getElementById('styleSample').value = profiles[sub] || '';
    }

    function saveSubjectSample() {
      const profiles = getProfiles();
      const sub = document.getElementById('subjectSelect').value;
      profiles[sub] = document.getElementById('styleSample').value;
      saveProfiles(profiles);
      const note = document.getElementById('saveNote');
      note.classList.remove('hidden');
      setTimeout(() => note.classList.add('hidden'), 1200);
    }

    function addNewSubject() {
      const name = prompt('Enter new subject name (e.g., Physics, Civil, Law):');
      if (!name || !name.trim()) return;
      const clean = name.trim();
      const profiles = getProfiles();
      if (profiles[clean] === undefined) {
        profiles[clean] = '';
        saveProfiles(profiles);
      }
      initSubjects();
      document.getElementById('subjectSelect').value = clean;
      loadSubjectSample();
    }

    async function checkStatus() {
      try {
        const r = await fetch('/api/status');
        const d = await r.json();
        const apis = [d.gemini_ready ? 'Gemini' : null, d.groq_ready ? 'Groq' : null].filter(Boolean).join(' + ') || 'No API Key';
        document.getElementById('statusBadge').textContent = 'Ready • ' + apis;
      } catch (e) {
        document.getElementById('statusBadge').textContent = 'Offline';
      }
    }

    initSubjects();
    checkStatus();

    function setMode(mode, btn) {
      currentMode = mode;
      document.querySelectorAll('.m-btn').forEach(b => {
        b.className = 'm-btn px-2.5 py-1 rounded-full bg-slate-200 text-slate-700';
      });
      btn.className = mode === 'my_style'
        ? 'm-btn px-2.5 py-1 rounded-full bg-indigo-600 text-white font-medium'
        : 'm-btn px-2.5 py-1 rounded-full bg-emerald-600 text-white font-medium';
      document.getElementById('styleBox').classList.toggle('hidden', mode !== 'my_style');
    }

    async function runParaphrase() {
      const text = document.getElementById('inputText').value.trim();
      const out = document.getElementById('outputBox');
      const meta = document.getElementById('metaInfo');
      const btn = document.getElementById('runBtn');
      if (!text) return alert('Please paste some text first.');

      btn.disabled = true;
      btn.textContent = 'Working...';
      out.textContent = 'Rewriting your text...';
      meta.textContent = '';

      try {
        const freezeRaw = document.getElementById('freezeWords').value || '';
        const res = await fetch('/api/paraphrase', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            text,
            mode: currentMode,
            synonym_level: document.getElementById('synLevel').value,
            freeze_words: freezeRaw.split(',').map(s => s.trim()).filter(Boolean),
            custom_style: document.getElementById('styleSample').value || '',
            subject: document.getElementById('subjectSelect').value || 'General',
            hindi_to_english: document.getElementById('hindiToggle').checked
          })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || 'Error');
        out.textContent = data.paraphrased_text;
        meta.textContent = `${data.provider} • Changed ${data.change_percent}%`;
      } catch (e) {
        out.textContent = 'Error: ' + e.message;
      } finally {
        btn.disabled = false;
        btn.textContent = 'Paraphrase';
      }
    }

    async function runGrammar() {
      const text = document.getElementById('grammarInput').value.trim();
      const out = document.getElementById('grammarOutput');
      const meta = document.getElementById('grammarMeta');
      const list = document.getElementById('issuesList');
      const btn = document.getElementById('grammarBtn');
      if (!text) return alert('Please paste some text first.');

      btn.disabled = true;
      btn.textContent = 'Checking...';
      out.textContent = 'Checking grammar and punctuation...';
      meta.textContent = '';
      list.textContent = 'Analyzing...';

      try {
        const res = await fetch('/api/grammar', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            text,
            style: document.getElementById('grammarStyle').value
          })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || 'Error');
        out.textContent = data.corrected_text;
        const count = (data.issues || []).length;
        meta.textContent = `${data.provider} • ${count} fix${count === 1 ? '' : 'es'}`;

        if (count === 0) {
          list.innerHTML = '<div class="p-2 rounded bg-emerald-50 text-emerald-700 border border-emerald-200">No major issues found! Your text looks clean.</div>';
        } else {
          list.innerHTML = data.issues.map(item => `
            <div class="p-2.5 rounded-lg bg-white border border-slate-200">
              <div class="flex items-center gap-2 mb-1">
                <span class="px-1.5 py-0.5 rounded bg-amber-100 text-amber-800 font-semibold text-[10px]">${item.type || 'Fix'}</span>
                <span class="line-through text-rose-600">${item.original || ''}</span>
                <span class="text-slate-400">→</span>
                <span class="font-semibold text-emerald-700">${item.fix || ''}</span>
              </div>
              <div class="text-slate-500 text-[11px]">${item.reason || ''}</div>
            </div>
          `).join('');
        }
      } catch (e) {
        out.textContent = 'Error: ' + e.message;
        list.textContent = '';
      } finally {
        btn.disabled = false;
        btn.textContent = 'Check Grammar';
      }
    }

    async function runDetect() {
      const text = document.getElementById('detectInput').value.trim();
      const btn = document.getElementById('detectBtn');
      const scoreEl = document.getElementById('detectScore');
      const verdictEl = document.getElementById('detectVerdict');
      const barEl = document.getElementById('detectBar');
      const summaryEl = document.getElementById('detectSummary');
      const statsEl = document.getElementById('detectStats');
      const flaggedEl = document.getElementById('flaggedList');
      const tipsBox = document.getElementById('tipsBox');
      const tipsList = document.getElementById('tipsList');
      const metaEl = document.getElementById('detectMeta');

      if (!text) return alert('Please paste some text first.');

      btn.disabled = true;
      btn.textContent = 'Scanning...';
      verdictEl.textContent = 'Analyzing patterns...';
      scoreEl.textContent = '--%';
      flaggedEl.textContent = 'Scanning sentences...';

      try {
        const res = await fetch('/api/detect', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ text })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || 'Error');

        const s = data.ai_score;
        scoreEl.textContent = s + '%';
        verdictEl.textContent = data.verdict;
        barEl.style.width = s + '%';
        barEl.className = 'h-full transition-all duration-500 ' + (
          s < 35 ? 'bg-emerald-500' : s < 65 ? 'bg-amber-500' : 'bg-rose-500'
        );
        summaryEl.textContent = data.summary || '';
        statsEl.innerHTML = `<span>Avg sentence length: <b>${data.avg_sentence_len}</b> words</span><span>Burstiness (SD): <b>${data.burstiness_std}</b></span>`;
        metaEl.textContent = data.provider;

        const flagged = data.flagged_sentences || [];
        if (flagged.length === 0) {
          flaggedEl.innerHTML = '<div class="p-2 rounded bg-emerald-50 text-emerald-700 border border-emerald-200">No strongly AI-like sentences flagged.</div>';
        } else {
          flaggedEl.innerHTML = flagged.map(f => `
            <div class="p-2.5 rounded-lg bg-rose-50 border border-rose-200">
              <div class="text-slate-800 italic mb-1">"${f.sentence || ''}"</div>
              <div class="text-[11px] text-rose-700">${f.reason || ''}</div>
            </div>
          `).join('');
        }

        const tips = data.tips || [];
        if (tips.length > 0) {
          tipsBox.classList.remove('hidden');
          tipsList.innerHTML = tips.map(t => `<li>${t}</li>`).join('');
        } else {
          tipsBox.classList.add('hidden');
        }
      } catch (e) {
        verdictEl.textContent = 'Error: ' + e.message;
        flaggedEl.textContent = '';
      } finally {
        btn.disabled = false;
        btn.textContent = 'Scan Text';
      }
    }

    async function runCite() {
      const source_text = document.getElementById('citeInput').value.trim();
      const style = document.getElementById('citeStyle').value;
      const btn = document.getElementById('citeBtn');
      const selectedEl = document.getElementById('citeSelected');
      const selectedLabel = document.getElementById('citeSelectedLabel');
      const inTextEl = document.getElementById('citeInText');
      const noteEl = document.getElementById('citeNote');
      const allEl = document.getElementById('citeAllList');
      const metaEl = document.getElementById('citeMeta');

      if (!source_text) return alert('Please paste a DOI, URL, or paper details first.');

      btn.disabled = true;
      btn.textContent = 'Formatting...';
      selectedEl.textContent = 'Generating citations...';
      selectedLabel.textContent = style;
      inTextEl.textContent = '...';
      noteEl.classList.add('hidden');
      allEl.textContent = 'Working...';

      try {
        const res = await fetch('/api/cite', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ source_text, style })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || 'Error');

        selectedEl.textContent = data.selected_reference || '';
        inTextEl.textContent = data.in_text || '--';
        metaEl.textContent = data.provider;

        if (data.note) {
          noteEl.textContent = 'Note: ' + data.note;
          noteEl.classList.remove('hidden');
        }

        const formats = data.all_formats || {};
        const entries = Object.entries(formats);
        if (entries.length === 0) {
          allEl.textContent = 'No extra formats returned.';
        } else {
          allEl.innerHTML = entries.map(([k, v]) => `
            <div class="p-2.5 rounded-lg bg-slate-50 border border-slate-200">
              <div class="flex items-center justify-between mb-1">
                <span class="font-semibold text-slate-700">${k}</span>
                <button onclick="navigator.clipboard.writeText(this.parentElement.nextElementSibling.innerText)"
                  class="text-[10px] px-2 py-0.5 rounded bg-white border border-slate-300 text-slate-600 hover:bg-slate-100">Copy</button>
              </div>
              <div class="text-slate-700 whitespace-pre-wrap font-mono text-[11px]">${v}</div>
            </div>
          `).join('');
        }
      } catch (e) {
        selectedEl.textContent = 'Error: ' + e.message;
        allEl.textContent = '';
      } finally {
        btn.disabled = false;
        btn.textContent = 'Generate Citation';
      }
    }
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def home():
    return HTMLResponse(content=UI_HTML)
