import hashlib
import json
import os
import re
from typing import List, Optional

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

app = FastAPI(title="Citeloom • Academic Writing Suite", version="1.6.0")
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
    avoid_patterns: List[str] = []


class GrammarRequest(BaseModel):
    text: str
    style: str = "academic"


class DetectRequest(BaseModel):
    text: str


class CitationRequest(BaseModel):
    source_text: str
    style: str = "APA 7th"


class SimilarityRequest(BaseModel):
    draft: str
    source: Optional[str] = ""
    check_web: bool = True


class LearnRequest(BaseModel):
    flagged_text: str
    report_type: str = "both"  # similarity | ai | both


def _normalize_words(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def compute_ngram_overlap(draft: str, source: str, k: int = 5) -> dict:
    """Fast local k-gram similarity & exact phrase highlighter (Winnowing-style)."""
    d_tokens = list(re.finditer(r"[A-Za-z0-9]+", draft))
    d_words = [m.group(0).lower() for m in d_tokens]
    s_words = _normalize_words(source)

    if len(d_words) < k or len(s_words) < k:
        return {
            "similarity_percent": 0.0,
            "matched_words": 0,
            "total_words": len(d_words),
            "matched_phrases": [],
            "char_spans": [],
        }

    s_grams = set()
    for i in range(len(s_words) - k + 1):
        gram = " ".join(s_words[i : i + k])
        s_grams.add(hashlib.blake2b(gram.encode(), digest_size=8).digest())

    matched_word_idx = set()
    raw_spans = []
    for i in range(len(d_words) - k + 1):
        gram = " ".join(d_words[i : i + k])
        h = hashlib.blake2b(gram.encode(), digest_size=8).digest()
        if h in s_grams:
            for j in range(i, i + k):
                matched_word_idx.add(j)
            raw_spans.append((i, i + k))

    merged = []
    for start, end in raw_spans:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))

    phrases = []
    char_spans = []
    for s_idx, e_idx in merged:
        c_start = d_tokens[s_idx].start()
        c_end = d_tokens[e_idx - 1].end()
        char_spans.append([c_start, c_end])
        phrases.append({
            "phrase": draft[c_start:c_end],
            "words": e_idx - s_idx,
        })

    sim_pct = round((len(matched_word_idx) / max(1, len(d_words))) * 100, 1)
    return {
        "similarity_percent": sim_pct,
        "matched_words": len(matched_word_idx),
        "total_words": len(d_words),
        "matched_phrases": sorted(phrases, key=lambda x: x["words"], reverse=True)[:15],
        "char_spans": char_spans,
    }


def extract_query_sentences(text: str, max_queries: int = 2) -> List[str]:
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if len(s.split()) >= 7]
    if not sents:
        return [text.strip()[:180]] if len(text.split()) >= 4 else []

    def score(s: str) -> int:
        words = s.split()
        bonus = 3 if re.search(r"\d", s) else 0
        long_words = sum(1 for w in words if len(w) >= 8)
        return bonus + long_words + min(len(words), 25)

    ranked = sorted(sents, key=score, reverse=True)
    return [q[:220] for q in ranked[:max_queries]]


def reconstruct_openalex_abstract(inv_idx: dict) -> str:
    if not isinstance(inv_idx, dict):
        return ""
    pos_map = {}
    for word, positions in inv_idx.items():
        if isinstance(positions, list):
            for p in positions:
                pos_map[p] = word
    return " ".join(pos_map[k] for k in sorted(pos_map.keys()))


async def search_academic_corpus(draft: str) -> List[dict]:
    queries = extract_query_sentences(draft, max_queries=2)
    if not queries:
        return []

    seen_titles = set()
    matches = []

    async with httpx.AsyncClient(
        timeout=10.0,
        headers={"User-Agent": "Citeloom/1.6 (mailto:contact@citeloom.pushparajpal.in)"},
    ) as client:
        for q in queries:
            try:
                oa_r = await client.get(
                    "https://api.openalex.org/works",
                    params={"search": q, "per-page": 4},
                )
                if oa_r.status_code == 200:
                    for item in oa_r.json().get("results", []):
                        title = (item.get("title") or "").strip()
                        if not title or title.lower() in seen_titles:
                            continue
                        seen_titles.add(title.lower())
                        abstract = reconstruct_openalex_abstract(item.get("abstract_inverted_index") or {})
                        combined = f"{title}. {abstract}"
                        ov = compute_ngram_overlap(draft, combined, k=4)
                        if ov["similarity_percent"] >= 3.0 or ov["matched_words"] >= 6:
                            auths = [
                                a.get("author", {}).get("display_name", "")
                                for a in item.get("authorships", [])[:3]
                            ]
                            matches.append({
                                "source": "OpenAlex",
                                "title": title,
                                "authors": ", ".join([a for a in auths if a]) or "Unknown",
                                "year": item.get("publication_year") or "",
                                "url": item.get("doi") or item.get("id") or "",
                                "similarity_percent": ov["similarity_percent"],
                                "matched_words": ov["matched_words"],
                            })
            except Exception:
                pass

            try:
                cr_r = await client.get(
                    "https://api.crossref.org/works",
                    params={"query": q, "rows": 3},
                )
                if cr_r.status_code == 200:
                    for item in cr_r.json().get("message", {}).get("items", []):
                        title_list = item.get("title") or []
                        title = (title_list[0] if title_list else "").strip()
                        if not title or title.lower() in seen_titles:
                            continue
                        seen_titles.add(title.lower())
                        abstract = re.sub(r"<[^>]+>", "", item.get("abstract") or "")
                        combined = f"{title}. {abstract}"
                        ov = compute_ngram_overlap(draft, combined, k=4)
                        if ov["similarity_percent"] >= 3.0 or ov["matched_words"] >= 6:
                            auths = []
                            for a in item.get("author", [])[:3]:
                                name = f"{a.get('given', '')} {a.get('family', '')}".strip()
                                if name:
                                    auths.append(name)
                            doi = item.get("DOI") or ""
                            year = ""
                            dp = item.get("published", {}).get("date-parts", [[]])
                            if dp and dp[0]:
                                year = dp[0][0]
                            matches.append({
                                "source": "Crossref",
                                "title": title,
                                "authors": ", ".join(auths) or "Unknown",
                                "year": year,
                                "url": f"https://doi.org/{doi}" if doi else item.get("URL", ""),
                                "similarity_percent": ov["similarity_percent"],
                                "matched_words": ov["matched_words"],
                            })
            except Exception:
                pass

    matches.sort(key=lambda x: x["similarity_percent"], reverse=True)
    return matches[:6]


def build_system_prompt(
    mode: str,
    synonym_level: str,
    freeze_words: List[str],
    custom_style: str,
    subject: str,
    hindi_to_english: bool,
    avoid_patterns: List[str],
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
    if avoid_patterns:
        clean_rules = [p.strip() for p in avoid_patterns if p and p.strip()][:25]
        if clean_rules:
            rules.append(
                "LEARNED AVOIDANCE MEMORY (extracted from prior flagged/highlighted reports). "
                "Actively avoid reusing these exact phrases, transitions, or sentence habits, and restructure sentences naturally:\n- "
                + "\n- ".join(clean_rules)
            )
    return "\n".join(rules)


async def call_free_llm(system_prompt: str, user_prompt: str, temperature: float) -> tuple[str, str]:
    global WORKING_PROVIDER
    errors = []
    async with httpx.AsyncClient(timeout=15.0) as client:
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
    temp = max(base_temp, 0.78) if req.mode in ("my_style", "humanize") else base_temp

    sys_prompt = build_system_prompt(
        req.mode,
        req.synonym_level,
        req.freeze_words,
        req.custom_style or "",
        req.subject or "General",
        req.hindi_to_english,
        req.avoid_patterns,
    )
    out_text, provider = await call_free_llm(sys_prompt, req.text.strip(), temp)

    orig_words = set(re.findall(r"[a-z0-9]+", req.text.lower()))
    new_words = set(re.findall(r"[a-z0-9]+", out_text.lower()))
    change_pct = round((1 - len(orig_words & new_words) / max(1, len(orig_words | new_words))) * 100, 1)

    return {
        "paraphrased_text": out_text,
        "provider": provider,
        "change_percent": change_pct,
        "applied_rules": len(req.avoid_patterns),
    }


@app.post("/api/learn-patterns")
async def api_learn_patterns(req: LearnRequest):
    text = req.flagged_text.strip()
    if len(text.split()) < 4:
        raise HTTPException(status_code=400, detail="Please paste at least 4 words of highlighted/flagged text.")

    sys_prompt = (
        "You are Citeloom Pattern Learner. Analyze the provided highlighted/flagged text from a similarity or AI-detection report.\n"
        f"Report type: {req.report_type}.\n"
        "Extract concrete, reusable avoidance rules so a paraphraser can rewrite future drafts more naturally and originally.\n"
        "Return ONLY valid JSON with no markdown fences and no extra text using this exact schema:\n"
        '{"avoid_phrases": ["short phrase 1", "short phrase 2"], "structural_habits": ["habit 1"], "rewrite_rules": ["actionable rule 1"]}'
    )

    raw, provider = await call_free_llm(sys_prompt, text, 0.2)
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)

    try:
        parsed = json.loads(cleaned)
        avoid_phrases = parsed.get("avoid_phrases", []) if isinstance(parsed.get("avoid_phrases"), list) else []
        structural_habits = parsed.get("structural_habits", []) if isinstance(parsed.get("structural_habits"), list) else []
        rewrite_rules = parsed.get("rewrite_rules", []) if isinstance(parsed.get("rewrite_rules"), list) else []
    except Exception:
        avoid_phrases = []
        structural_habits = []
        rewrite_rules = [cleaned[:200]]

    return {
        "avoid_phrases": [str(x).strip() for x in avoid_phrases if str(x).strip()][:10],
        "structural_habits": [str(x).strip() for x in structural_habits if str(x).strip()][:6],
        "rewrite_rules": [str(x).strip() for x in rewrite_rules if str(x).strip()][:6],
        "provider": provider,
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


@app.post("/api/similarity")
async def api_similarity(req: SimilarityRequest):
    draft = req.draft.strip()
    if len(draft.split()) < 10:
        raise HTTPException(status_code=400, detail="Please enter at least 10 words in your draft.")

    source = (req.source or "").strip()
    local_result = None
    if len(source.split()) >= 5:
        local_result = compute_ngram_overlap(draft, source, k=5)

    academic_matches = []
    if req.check_web:
        academic_matches = await search_academic_corpus(draft)

    top_web_sim = academic_matches[0]["similarity_percent"] if academic_matches else 0.0
    overall_sim = local_result["similarity_percent"] if local_result else top_web_sim

    return {
        "overall_similarity": overall_sim,
        "local_comparison": local_result,
        "academic_matches": academic_matches,
        "verdict": (
            "Low Similarity" if overall_sim < 15 else
            "Moderate Similarity" if overall_sim < 30 else
            "High Similarity"
        ),
    }


@app.get("/api/status")
async def api_status():
    return {
        "status": "ok",
        "version": "1.6.0",
        "gemini_ready": bool(GEMINI_API_KEY),
        "groq_ready": bool(GROQ_API_KEY),
    }


@app.get("/health")
async def health():
    return {"status": "ok"}


UI_HTML = """<!DOCTYPE html>
<html lang="en" class="light">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Citeloom • Academic Writing Suite</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <script>tailwind.config = { darkMode: 'class' }</script>
  <style>
    .no-scrollbar::-webkit-scrollbar { display: none; }
    .no-scrollbar { -ms-overflow-style: none; scrollbar-width: none; }
  </style>
</head>
<body class="min-h-screen bg-gradient-to-br from-slate-50 via-white to-slate-100 dark:from-slate-950 dark:via-slate-900 dark:to-slate-950 text-slate-800 dark:text-slate-100 flex flex-col transition-colors duration-200">
  <header class="sticky top-0 z-20 bg-white/90 dark:bg-slate-900/90 backdrop-blur border-b border-slate-200 dark:border-slate-800">
    <div class="max-w-6xl mx-auto px-4 h-14 flex items-center justify-between gap-3">
      <div class="flex items-center gap-2.5 shrink-0">
        <div class="w-8 h-8 rounded-xl bg-gradient-to-br from-emerald-500 to-teal-600 text-white font-bold flex items-center justify-center shadow-sm">C</div>
        <div class="leading-tight">
          <span class="font-bold text-lg tracking-tight text-slate-900 dark:text-white">Cite<span class="text-emerald-600 dark:text-emerald-400">loom</span></span>
          <span class="ml-1.5 text-[10px] font-medium px-1.5 py-0.5 rounded bg-slate-100 dark:bg-slate-800 text-slate-500 dark:text-slate-400 hidden sm:inline">v1.6</span>
        </div>
      </div>

      <div class="flex items-center gap-2">
        <span id="memoryBadge" class="text-[11px] px-2.5 py-1 rounded-full bg-indigo-50 dark:bg-indigo-950/60 text-indigo-700 dark:text-indigo-300 border border-indigo-200 dark:border-indigo-800 hidden sm:inline-block">🧠 0 rules</span>
        <span id="statusBadge" class="text-[11px] px-2.5 py-1 rounded-full bg-emerald-50 dark:bg-emerald-950/60 text-emerald-700 dark:text-emerald-300 border border-emerald-200 dark:border-emerald-800 hidden md:inline-block">Checking...</span>
        <button onclick="toggleTheme()" id="themeBtn" title="Toggle Dark/Light mode"
          class="w-9 h-9 rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 hover:bg-slate-100 dark:hover:bg-slate-700 flex items-center justify-center text-base transition">
          🌙
        </button>
      </div>
    </div>

    <div class="max-w-6xl mx-auto px-4 pb-2.5">
      <nav class="flex items-center gap-2 overflow-x-auto no-scrollbar text-xs font-semibold">
        <button id="tabParaphrase" onclick="switchTool('paraphrase')"
          class="flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-emerald-600 text-white shadow-sm whitespace-nowrap transition">
          <span>✍️</span><span>Paraphraser</span>
        </button>
        <button id="tabGrammar" onclick="switchTool('grammar')"
          class="flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300 hover:bg-blue-50 dark:hover:bg-slate-700 whitespace-nowrap transition">
          <span>✅</span><span>Grammar</span>
        </button>
        <button id="tabDetect" onclick="switchTool('detect')"
          class="flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300 hover:bg-amber-50 dark:hover:bg-slate-700 whitespace-nowrap transition">
          <span>🔍</span><span>AI Detector</span>
        </button>
        <button id="tabCite" onclick="switchTool('cite')"
          class="flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300 hover:bg-purple-50 dark:hover:bg-slate-700 whitespace-nowrap transition">
          <span>📚</span><span>Citations</span>
        </button>
        <button id="tabSim" onclick="switchTool('sim')"
          class="flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300 hover:bg-rose-50 dark:hover:bg-slate-700 whitespace-nowrap transition">
          <span>🛡️</span><span>Similarity</span>
        </button>
      </nav>
    </div>
  </header>

  <!-- TOOL 1: PARAPHRASER -->
  <main id="toolParaphrase" class="flex-1 max-w-6xl w-full mx-auto p-3 sm:p-4 grid grid-cols-1 lg:grid-cols-2 gap-4">
    <section class="bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 shadow-sm flex flex-col overflow-hidden">
      <div class="p-3 border-b border-slate-100 dark:border-slate-800 bg-emerald-50/50 dark:bg-emerald-950/20 flex flex-wrap items-center gap-1.5 text-xs">
        <button onclick="setMode('standard', this)" class="m-btn px-2.5 py-1 rounded-full bg-emerald-600 text-white font-medium">Standard</button>
        <button onclick="setMode('fluency', this)" class="m-btn px-2.5 py-1 rounded-full bg-white dark:bg-slate-800 border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200">Fluency</button>
        <button onclick="setMode('academic', this)" class="m-btn px-2.5 py-1 rounded-full bg-white dark:bg-slate-800 border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200">Academic</button>
        <button onclick="setMode('formal', this)" class="m-btn px-2.5 py-1 rounded-full bg-white dark:bg-slate-800 border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200">Formal</button>
        <button onclick="setMode('humanize', this)" class="m-btn px-2.5 py-1 rounded-full bg-white dark:bg-slate-800 border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200">Humanize</button>
        <button onclick="setMode('shorten', this)" class="m-btn px-2.5 py-1 rounded-full bg-white dark:bg-slate-800 border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200">Shorten</button>
        <button onclick="setMode('my_style', this)" class="m-btn px-2.5 py-1 rounded-full bg-indigo-50 dark:bg-indigo-950/60 text-indigo-700 dark:text-indigo-300 border border-indigo-200 dark:border-indigo-800 font-medium">🧬 My Style</button>
        <select id="synLevel" class="ml-auto border border-slate-200 dark:border-slate-700 rounded-lg px-2 py-0.5 bg-white dark:bg-slate-800 text-slate-700 dark:text-slate-200">
          <option value="low">Low</option>
          <option value="medium" selected>Medium</option>
          <option value="high">High</option>
        </select>
      </div>

      <div id="styleBox" class="hidden p-3 bg-indigo-50 dark:bg-indigo-950/30 border-b border-indigo-100 dark:border-indigo-900 space-y-2 text-xs">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <div class="flex items-center gap-1.5">
            <span class="font-semibold text-indigo-900 dark:text-indigo-200">Subject Profile:</span>
            <select id="subjectSelect" onchange="loadSubjectSample()" class="border border-indigo-200 dark:border-indigo-700 rounded px-2 py-0.5 bg-white dark:bg-slate-800 text-indigo-900 dark:text-indigo-200 font-medium"></select>
            <button onclick="addNewSubject()" class="px-2 py-0.5 rounded bg-white dark:bg-slate-800 border border-indigo-200 dark:border-indigo-700 text-indigo-700 dark:text-indigo-300 hover:bg-indigo-100">+ New</button>
          </div>
          <span id="saveNote" class="text-[11px] text-emerald-700 dark:text-emerald-400 hidden">Saved ✓</span>
        </div>
        <textarea id="styleSample" rows="2" oninput="saveSubjectSample()"
          placeholder="Paste 1–2 of your own English or Hindi/Hinglish sentences for this subject..."
          class="w-full p-2 border border-indigo-200 dark:border-indigo-800 rounded-lg bg-white dark:bg-slate-900 text-slate-800 dark:text-slate-100"></textarea>
        <label class="flex items-center gap-1.5 text-indigo-800 dark:text-indigo-300 cursor-pointer">
          <input type="checkbox" id="hindiToggle" class="rounded border-indigo-300" />
          <span>Input is Hindi / Hinglish → Convert to simple, short English</span>
        </label>
      </div>

      <textarea id="inputText" rows="10" oninput="updateStats('inputText', 'paraStats')" placeholder="Paste your paragraph (English, Hindi, or Hinglish) here..."
        class="flex-1 w-full p-4 text-sm leading-relaxed resize-none bg-transparent focus:outline-none placeholder:text-slate-400"></textarea>

      <div class="px-4 py-1.5 border-t border-slate-100 dark:border-slate-800 text-[11px] text-slate-400 flex items-center justify-between bg-slate-50/50 dark:bg-slate-900/50">
        <span id="paraStats">0 words • 0 min read</span>
        <label class="flex items-center gap-1.5 text-indigo-600 dark:text-indigo-400 cursor-pointer">
          <input type="checkbox" id="useMemoryToggle" checked class="rounded border-indigo-300" />
          <span>Use Learned Patterns</span>
        </label>
      </div>

      <div class="p-3 border-t border-slate-100 dark:border-slate-800 flex flex-col sm:flex-row items-stretch sm:items-center justify-between gap-2 bg-white dark:bg-slate-900">
        <input id="freezeWords" type="text" placeholder="Lock words: e.g. Geobacter, COD, pH"
          class="flex-1 px-3 py-2 text-xs border border-slate-200 dark:border-slate-700 rounded-xl bg-slate-50 dark:bg-slate-800" />
        <button onclick="runParaphrase()" id="runBtn"
          class="px-5 py-2.5 rounded-xl bg-emerald-600 hover:bg-emerald-700 text-white text-sm font-semibold shadow-sm transition">
          Paraphrase
        </button>
      </div>
    </section>

    <section class="bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 shadow-sm flex flex-col overflow-hidden">
      <div class="p-3 border-b border-slate-100 dark:border-slate-800 bg-emerald-50/50 dark:bg-emerald-950/20 flex items-center justify-between">
        <h2 class="text-sm font-semibold text-emerald-900 dark:text-emerald-200">✍️ Paraphrased Output</h2>
        <span id="metaInfo" class="text-[11px] text-slate-500 dark:text-slate-400"></span>
      </div>
      <div id="outputBox" class="flex-1 p-4 text-sm leading-relaxed whitespace-pre-wrap text-slate-700 dark:text-slate-200 min-h-[220px]">
        Your rewritten text will appear here.
      </div>
      <div class="p-3 border-t border-slate-100 dark:border-slate-800 flex justify-end">
        <button onclick="copyText('outputBox', this)"
          class="px-4 py-1.5 rounded-xl bg-slate-800 dark:bg-slate-700 hover:bg-slate-900 text-white text-xs font-medium transition">Copy Output</button>
      </div>
    </section>
  </main>

  <!-- TOOL 2: GRAMMAR CHECKER -->
  <main id="toolGrammar" class="hidden flex-1 max-w-6xl w-full mx-auto p-3 sm:p-4 grid grid-cols-1 lg:grid-cols-2 gap-4">
    <section class="bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 shadow-sm flex flex-col overflow-hidden">
      <div class="p-3 border-b border-slate-100 dark:border-slate-800 bg-blue-50/60 dark:bg-blue-950/20 flex items-center justify-between text-xs">
        <span class="font-semibold text-blue-900 dark:text-blue-200">Input Text</span>
        <select id="grammarStyle" class="border border-blue-200 dark:border-blue-800 rounded-lg px-2 py-0.5 bg-white dark:bg-slate-800 text-slate-700 dark:text-slate-200">
          <option value="academic" selected>Academic Polish</option>
          <option value="general">General Fix</option>
          <option value="concise">Fix + Concise</option>
        </select>
      </div>
      <textarea id="grammarInput" rows="10" oninput="updateStats('grammarInput', 'grammarStats')" placeholder="Paste your draft here to check grammar, spelling, capitalization, and punctuation..."
        class="flex-1 w-full p-4 text-sm leading-relaxed resize-none bg-transparent focus:outline-none placeholder:text-slate-400"></textarea>
      <div class="px-4 py-1.5 border-t border-slate-100 dark:border-slate-800 text-[11px] text-slate-400 bg-slate-50/50 dark:bg-slate-900/50">
        <span id="grammarStats">0 words • 0 min read</span>
      </div>
      <div class="p-3 border-t border-slate-100 dark:border-slate-800 flex items-center justify-between bg-white dark:bg-slate-900">
        <span class="text-xs text-slate-400 hidden sm:inline">Preserves citations & technical terms</span>
        <button onclick="runGrammar()" id="grammarBtn"
          class="w-full sm:w-auto px-5 py-2.5 rounded-xl bg-blue-600 hover:bg-blue-700 text-white text-sm font-semibold shadow-sm transition">
          Check Grammar
        </button>
      </div>
    </section>

    <section class="bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 shadow-sm flex flex-col overflow-hidden">
      <div class="p-3 border-b border-slate-100 dark:border-slate-800 bg-blue-50/60 dark:bg-blue-950/20 flex items-center justify-between">
        <h2 class="text-sm font-semibold text-blue-900 dark:text-blue-200">✅ Corrected Text</h2>
        <span id="grammarMeta" class="text-[11px] text-slate-500 dark:text-slate-400"></span>
      </div>
      <div id="grammarOutput" class="p-4 text-sm leading-relaxed whitespace-pre-wrap text-slate-700 dark:text-slate-200 border-b border-slate-100 dark:border-slate-800 min-h-[160px]">
        Your corrected text will appear here.
      </div>
      <div class="p-3 bg-slate-50 dark:bg-slate-950/40 flex-1 overflow-y-auto max-h-64">
        <h3 class="text-[11px] font-semibold text-slate-500 uppercase tracking-wide mb-2">Detected Issues & Fixes</h3>
        <div id="issuesList" class="space-y-2 text-xs text-slate-600 dark:text-slate-300">No checks run yet.</div>
      </div>
      <div class="p-3 border-t border-slate-100 dark:border-slate-800 flex justify-end">
        <button onclick="copyText('grammarOutput', this)"
          class="px-4 py-1.5 rounded-xl bg-slate-800 dark:bg-slate-700 hover:bg-slate-900 text-white text-xs font-medium transition">Copy Corrected</button>
      </div>
    </section>
  </main>

  <!-- TOOL 3: AI DETECTOR -->
  <main id="toolDetect" class="hidden flex-1 max-w-6xl w-full mx-auto p-3 sm:p-4 grid grid-cols-1 lg:grid-cols-2 gap-4">
    <section class="bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 shadow-sm flex flex-col overflow-hidden">
      <div class="p-3 border-b border-slate-100 dark:border-slate-800 bg-amber-50/60 dark:bg-amber-950/20 flex items-center justify-between text-xs">
        <span class="font-semibold text-amber-900 dark:text-amber-200">Text to Analyze</span>
        <span class="text-amber-700/70 dark:text-amber-300/70">Min 15 words</span>
      </div>
      <textarea id="detectInput" rows="10" oninput="updateStats('detectInput', 'detectStatsInput')" placeholder="Paste an essay, abstract, or paragraph to estimate AI-generation likelihood..."
        class="flex-1 w-full p-4 text-sm leading-relaxed resize-none bg-transparent focus:outline-none placeholder:text-slate-400"></textarea>
      <div class="px-4 py-1.5 border-t border-slate-100 dark:border-slate-800 text-[11px] text-slate-400 bg-slate-50/50 dark:bg-slate-900/50">
        <span id="detectStatsInput">0 words • 0 min read</span>
      </div>
      <div class="p-3 border-t border-slate-100 dark:border-slate-800 flex items-center justify-between bg-white dark:bg-slate-900">
        <span class="text-xs text-slate-400 hidden sm:inline">Estimate only — not definitive proof</span>
        <button onclick="runDetect()" id="detectBtn"
          class="w-full sm:w-auto px-5 py-2.5 rounded-xl bg-amber-500 hover:bg-amber-600 text-white text-sm font-semibold shadow-sm transition">
          Scan Text
        </button>
      </div>
    </section>

    <section class="bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 shadow-sm flex flex-col overflow-hidden">
      <div class="p-3 border-b border-slate-100 dark:border-slate-800 bg-amber-50/60 dark:bg-amber-950/20 flex items-center justify-between">
        <h2 class="text-sm font-semibold text-amber-900 dark:text-amber-200">🔍 AI Detection Report</h2>
        <span id="detectMeta" class="text-[11px] text-slate-500 dark:text-slate-400"></span>
      </div>
      <div class="p-4 space-y-4 flex-1 overflow-y-auto">
        <div class="p-4 rounded-xl bg-slate-50 dark:bg-slate-800/60 border border-slate-200 dark:border-slate-700">
          <div class="flex items-end justify-between mb-2">
            <div>
              <div class="text-[10px] text-slate-500 dark:text-slate-400 uppercase tracking-wide font-semibold">Estimated AI Likelihood</div>
              <div id="detectVerdict" class="text-sm font-semibold text-slate-700 dark:text-slate-200 mt-0.5">Waiting for scan...</div>
            </div>
            <div id="detectScore" class="text-3xl font-bold text-slate-800 dark:text-white">--%</div>
          </div>
          <div class="w-full h-2.5 bg-slate-200 dark:bg-slate-700 rounded-full overflow-hidden">
            <div id="detectBar" class="h-full bg-emerald-500 transition-all duration-500" style="width: 0%"></div>
          </div>
          <div id="detectStats" class="mt-3 text-[11px] text-slate-500 dark:text-slate-400 flex flex-wrap gap-x-4 gap-y-1"></div>
        </div>
        <p id="detectSummary" class="text-xs leading-relaxed text-slate-600 dark:text-slate-300"></p>
        <div>
          <h3 class="text-[11px] font-semibold text-slate-500 uppercase tracking-wide mb-2">Flagged Sentences</h3>
          <div id="flaggedList" class="space-y-2 text-xs text-slate-600 dark:text-slate-300">No scan run yet.</div>
        </div>
        <div id="tipsBox" class="hidden">
          <h3 class="text-[11px] font-semibold text-slate-500 uppercase tracking-wide mb-2">How to Sound More Natural</h3>
          <ul id="tipsList" class="list-disc pl-4 space-y-1 text-xs text-slate-600 dark:text-slate-300"></ul>
        </div>
      </div>
    </section>
  </main>

  <!-- TOOL 4: CITATIONS -->
  <main id="toolCite" class="hidden flex-1 max-w-6xl w-full mx-auto p-3 sm:p-4 grid grid-cols-1 lg:grid-cols-2 gap-4">
    <section class="bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 shadow-sm flex flex-col overflow-hidden">
      <div class="p-3 border-b border-slate-100 dark:border-slate-800 bg-purple-50/60 dark:bg-purple-950/20 flex items-center justify-between text-xs">
        <span class="font-semibold text-purple-900 dark:text-purple-200">Source Details</span>
        <select id="citeStyle" class="border border-purple-200 dark:border-purple-800 rounded-lg px-2 py-0.5 bg-white dark:bg-slate-800 font-medium text-purple-800 dark:text-purple-200">
          <option value="APA 7th" selected>APA 7th</option>
          <option value="IEEE">IEEE</option>
          <option value="MLA 9th">MLA 9th</option>
          <option value="Chicago">Chicago</option>
          <option value="BibTeX">BibTeX</option>
        </select>
      </div>
      <textarea id="citeInput" rows="10"
        placeholder="Paste a paper's details (authors, title, journal, year, volume, pages), DOI, or URL..."
        class="flex-1 w-full p-4 text-sm leading-relaxed resize-none bg-transparent focus:outline-none placeholder:text-slate-400"></textarea>
      <div class="p-3 border-t border-slate-100 dark:border-slate-800 flex items-center justify-between bg-white dark:bg-slate-900">
        <span class="text-xs text-slate-400 hidden sm:inline">Always double-check final citations</span>
        <button onclick="runCite()" id="citeBtn"
          class="w-full sm:w-auto px-5 py-2.5 rounded-xl bg-purple-600 hover:bg-purple-700 text-white text-sm font-semibold shadow-sm transition">
          Generate Citation
        </button>
      </div>
    </section>

    <section class="bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 shadow-sm flex flex-col overflow-hidden">
      <div class="p-3 border-b border-slate-100 dark:border-slate-800 bg-purple-50/60 dark:bg-purple-950/20 flex items-center justify-between">
        <h2 class="text-sm font-semibold text-purple-900 dark:text-purple-200">📚 Formatted Citations</h2>
        <span id="citeMeta" class="text-[11px] text-slate-500 dark:text-slate-400"></span>
      </div>
      <div class="p-4 space-y-4 flex-1 overflow-y-auto">
        <div class="p-3.5 rounded-xl bg-purple-50 dark:bg-purple-950/30 border border-purple-200 dark:border-purple-800">
          <div class="flex items-center justify-between mb-1.5">
            <span id="citeSelectedLabel" class="text-[11px] font-semibold uppercase tracking-wide text-purple-800 dark:text-purple-300">Selected Format</span>
            <button onclick="copyText('citeSelected', this)"
              class="text-[11px] px-2.5 py-0.5 rounded-lg bg-purple-700 text-white">Copy</button>
          </div>
          <div id="citeSelected" class="text-sm text-slate-800 dark:text-slate-100 whitespace-pre-wrap leading-relaxed">Your formatted citation will appear here.</div>
        </div>
        <div class="p-3 rounded-xl bg-slate-50 dark:bg-slate-800/60 border border-slate-200 dark:border-slate-700 flex items-center justify-between gap-2">
          <div>
            <div class="text-[10px] font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400">In-Text Citation</div>
            <div id="citeInText" class="text-sm font-medium text-slate-800 dark:text-slate-100 mt-0.5">--</div>
          </div>
          <button onclick="copyText('citeInText', this)"
            class="text-[11px] px-2.5 py-1 rounded-lg bg-slate-800 dark:bg-slate-700 text-white shrink-0">Copy</button>
        </div>
        <p id="citeNote" class="text-xs text-amber-700 dark:text-amber-400 hidden"></p>
        <div>
          <h3 class="text-[11px] font-semibold text-slate-500 uppercase tracking-wide mb-2">All Formats</h3>
          <div id="citeAllList" class="space-y-2 text-xs text-slate-600 dark:text-slate-300">No citation generated yet.</div>
        </div>
      </div>
    </section>
  </main>

  <!-- TOOL 5: SIMILARITY + PATTERN LEARNER -->
  <main id="toolSim" class="hidden flex-1 max-w-6xl w-full mx-auto p-3 sm:p-4 grid grid-cols-1 lg:grid-cols-2 gap-4">
    <div class="flex flex-col gap-4">
      <section class="bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 shadow-sm flex flex-col overflow-hidden">
        <div class="p-3 border-b border-slate-100 dark:border-slate-800 bg-rose-50/60 dark:bg-rose-950/20 flex items-center justify-between text-xs">
          <span class="font-semibold text-rose-900 dark:text-rose-200">Your Draft</span>
          <label class="flex items-center gap-1.5 text-rose-800 dark:text-rose-300 cursor-pointer">
            <input type="checkbox" id="simCheckWeb" checked class="rounded border-rose-300" />
            <span>Search OpenAlex + Crossref</span>
          </label>
        </div>
        <textarea id="simDraft" rows="6" oninput="updateStats('simDraft', 'simStatsInput')"
          placeholder="Paste your draft paragraph or abstract to check similarity..."
          class="w-full p-4 text-sm leading-relaxed resize-none bg-transparent focus:outline-none placeholder:text-slate-400 border-b border-slate-100 dark:border-slate-800"></textarea>
        <div class="px-4 py-1.5 text-[11px] text-slate-400 bg-slate-50/50 dark:bg-slate-900/50 border-b border-slate-100 dark:border-slate-800 flex justify-between">
          <span id="simStatsInput">0 words • 0 min read</span>
          <span class="text-rose-600/80 dark:text-rose-400/80">Optional: Source text below</span>
        </div>
        <textarea id="simSource" rows="4"
          placeholder="(Optional) Paste a reference paper / source text here for exact word-for-word highlighting..."
          class="w-full p-4 text-xs leading-relaxed resize-none bg-slate-50/40 dark:bg-slate-950/30 focus:outline-none placeholder:text-slate-400"></textarea>
        <div class="p-3 border-t border-slate-100 dark:border-slate-800 flex flex-wrap items-center justify-between gap-2 bg-white dark:bg-slate-900">
          <button onclick="sendToParaphraser()"
            class="px-3.5 py-2 rounded-xl border border-emerald-300 dark:border-emerald-700 text-emerald-700 dark:text-emerald-300 text-xs font-semibold hover:bg-emerald-50 dark:hover:bg-emerald-950/40 transition">
            ✍️ Fix in Paraphraser
          </button>
          <button onclick="runSimilarity()" id="simBtn"
            class="px-5 py-2.5 rounded-xl bg-rose-600 hover:bg-rose-700 text-white text-sm font-semibold shadow-sm transition">
            Check Similarity
          </button>
        </div>
      </section>

      <!-- FEEDBACK LOOP: TRAIN FROM TURNITIN / FLAGGED TEXT -->
      <section class="bg-white dark:bg-slate-900 rounded-2xl border border-indigo-200 dark:border-indigo-900 shadow-sm flex flex-col overflow-hidden">
        <div class="p-3 border-b border-indigo-100 dark:border-indigo-900 bg-indigo-50/70 dark:bg-indigo-950/30 flex items-center justify-between text-xs">
          <span class="font-semibold text-indigo-900 dark:text-indigo-200">🧠 Train Citeloom (Avoidance Memory)</span>
          <button onclick="clearLearnedPatterns()" class="text-[11px] text-rose-600 dark:text-rose-400 hover:underline">Clear Rules</button>
        </div>
        <div class="p-3 space-y-2.5">
          <textarea id="learnInput" rows="3"
            placeholder="Paste highlighted/flagged sentences from a Turnitin similarity or AI report here..."
            class="w-full p-2.5 text-xs border border-indigo-200 dark:border-indigo-800 rounded-xl bg-slate-50 dark:bg-slate-950/50 focus:outline-none"></textarea>
          <div class="flex items-center justify-between gap-2">
            <select id="learnType" class="text-xs border border-indigo-200 dark:border-indigo-800 rounded-lg px-2 py-1 bg-white dark:bg-slate-800">
              <option value="both" selected>Similarity + AI Report</option>
              <option value="similarity">Similarity Only</option>
              <option value="ai">AI Detection Only</option>
            </select>
            <button onclick="runLearn()" id="learnBtn"
              class="px-4 py-1.5 rounded-xl bg-indigo-600 hover:bg-indigo-700 text-white text-xs font-semibold transition">
              Learn Patterns
            </button>
          </div>
          <div id="learnedList" class="text-[11px] text-slate-600 dark:text-slate-300 max-h-36 overflow-y-auto space-y-1"></div>
        </div>
      </section>
    </div>

    <section class="bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 shadow-sm flex flex-col overflow-hidden">
      <div class="p-3 border-b border-slate-100 dark:border-slate-800 bg-rose-50/60 dark:bg-rose-950/20 flex items-center justify-between">
        <h2 class="text-sm font-semibold text-rose-900 dark:text-rose-200">🛡️ Originality Report</h2>
        <span id="simMeta" class="text-[11px] text-slate-500 dark:text-slate-400"></span>
      </div>
      <div class="p-4 space-y-4 flex-1 overflow-y-auto">
        <div class="p-4 rounded-xl bg-slate-50 dark:bg-slate-800/60 border border-slate-200 dark:border-slate-700">
          <div class="flex items-end justify-between mb-2">
            <div>
              <div class="text-[10px] text-slate-500 dark:text-slate-400 uppercase tracking-wide font-semibold">Similarity Index</div>
              <div id="simVerdict" class="text-sm font-semibold text-slate-700 dark:text-slate-200 mt-0.5">Waiting for check...</div>
            </div>
            <div id="simScore" class="text-3xl font-bold text-slate-800 dark:text-white">--%</div>
          </div>
          <div class="w-full h-2.5 bg-slate-200 dark:bg-slate-700 rounded-full overflow-hidden">
            <div id="simBar" class="h-full bg-emerald-500 transition-all duration-500" style="width: 0%"></div>
          </div>
        </div>

        <div id="simHighlightBox" class="hidden">
          <h3 class="text-[11px] font-semibold text-slate-500 uppercase tracking-wide mb-1.5">Highlighted Draft (vs. Pasted Source)</h3>
          <div id="simHighlighted" class="p-3 rounded-xl bg-white dark:bg-slate-950 border border-slate-200 dark:border-slate-700 text-xs leading-relaxed whitespace-pre-wrap"></div>
        </div>

        <div>
          <h3 class="text-[11px] font-semibold text-slate-500 uppercase tracking-wide mb-2">Matched Academic Papers (OpenAlex + Crossref)</h3>
          <div id="simAcademicList" class="space-y-2 text-xs text-slate-600 dark:text-slate-300">No check run yet.</div>
        </div>
      </div>
    </section>
  </main>

  <script>
    let currentMode = 'standard';
    const STORAGE_KEY = 'citeloom_style_profiles_v1';
    const LEARN_KEY = 'citeloom_avoid_patterns_v1';
    const THEME_KEY = 'citeloom_theme';

    function applyTheme(dark) {
      document.documentElement.classList.toggle('dark', dark);
      document.getElementById('themeBtn').textContent = dark ? '☀️' : '🌙';
    }
    function toggleTheme() {
      const dark = !document.documentElement.classList.contains('dark');
      localStorage.setItem(THEME_KEY, dark ? 'dark' : 'light');
      applyTheme(dark);
    }
    applyTheme(localStorage.getItem(THEME_KEY) === 'dark');

    function getLearnedPatterns() {
      try {
        const raw = localStorage.getItem(LEARN_KEY);
        const arr = raw ? JSON.parse(raw) : [];
        return Array.isArray(arr) ? arr : [];
      } catch (e) { return []; }
    }
    function saveLearnedPatterns(arr) {
      const dedup = [...new Set(arr.map(x => String(x).trim()).filter(Boolean))].slice(-30);
      localStorage.setItem(LEARN_KEY, JSON.stringify(dedup));
      renderLearnedPatterns();
    }
    function clearLearnedPatterns() {
      if (!confirm('Clear all learned avoidance rules?')) return;
      localStorage.removeItem(LEARN_KEY);
      renderLearnedPatterns();
    }
    function renderLearnedPatterns() {
      const arr = getLearnedPatterns();
      document.getElementById('memoryBadge').textContent = `🧠 ${arr.length} rule${arr.length === 1 ? '' : 's'}`;
      const el = document.getElementById('learnedList');
      if (arr.length === 0) {
        el.innerHTML = '<span class="text-slate-400">No patterns learned yet. Paste highlighted report text above.</span>';
      } else {
        el.innerHTML = arr.map(r => `<div class="px-2 py-1 rounded-lg bg-indigo-50 dark:bg-indigo-950/50 border border-indigo-100 dark:border-indigo-900">• ${escapeHtml(r)}</div>`).join('');
      }
    }

    async function runLearn() {
      const flagged_text = document.getElementById('learnInput').value.trim();
      const report_type = document.getElementById('learnType').value;
      const btn = document.getElementById('learnBtn');
      if (!flagged_text) return alert('Paste some highlighted/flagged sentences first.');
      btn.disabled = true; btn.textContent = 'Learning...';
      try {
        const res = await fetch('/api/learn-patterns', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ flagged_text, report_type })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || 'Error');
        const newRules = [
          ...(data.avoid_phrases || []).map(p => `Avoid phrase: "${p}"`),
          ...(data.structural_habits || []).map(h => `Avoid habit: ${h}`),
          ...(data.rewrite_rules || [])
        ];
        saveLearnedPatterns([...getLearnedPatterns(), ...newRules]);
        document.getElementById('learnInput').value = '';
      } catch (e) {
        alert('Error: ' + e.message);
      } finally {
        btn.disabled = false; btn.textContent = 'Learn Patterns';
      }
    }

    function updateStats(inputId, statsId) {
      const txt = document.getElementById(inputId).value.trim();
      const words = txt ? txt.split(/\\s+/).length : 0;
      const mins = Math.max(0, Math.ceil(words / 200));
      document.getElementById(statsId).textContent = `${words} word${words === 1 ? '' : 's'} • ${words === 0 ? 0 : mins} min read`;
    }
    function copyText(elId, btn) {
      const text = document.getElementById(elId).innerText;
      navigator.clipboard.writeText(text);
      const old = btn.textContent;
      btn.textContent = 'Copied ✓';
      setTimeout(() => btn.textContent = old, 1200);
    }
    function escapeHtml(s) {
      return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
    }
    function formatMarkdownItalics(str) {
      return escapeHtml(str)
        .replace(/\\*\\*([^*]+)\\*\\*/g, '<strong>$1</strong>')
        .replace(/\\*([^*]+)\\*/g, '<em>$1</em>');
    }

    function switchTool(tool) {
      const tabs = {
        paraphrase: ['toolParaphrase', 'tabParaphrase', 'bg-emerald-600'],
        grammar: ['toolGrammar', 'tabGrammar', 'bg-blue-600'],
        detect: ['toolDetect', 'tabDetect', 'bg-amber-500'],
        cite: ['toolCite', 'tabCite', 'bg-purple-600'],
        sim: ['toolSim', 'tabSim', 'bg-rose-600'],
      };
      Object.entries(tabs).forEach(([key, [mainId, tabId, activeColor]]) => {
        const active = key === tool;
        document.getElementById(mainId).classList.toggle('hidden', !active);
        document.getElementById(tabId).className = active
          ? `flex items-center gap-1.5 px-3.5 py-2 rounded-xl ${activeColor} text-white shadow-sm whitespace-nowrap transition`
          : 'flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300 hover:bg-slate-200 dark:hover:bg-slate-700 whitespace-nowrap transition';
      });
    }

    function sendToParaphraser() {
      const draft = document.getElementById('simDraft').value.trim();
      if (!draft) return alert('Paste your draft first.');
      document.getElementById('inputText').value = draft;
      updateStats('inputText', 'paraStats');
      switchTool('paraphrase');
    }

    function getProfiles() {
      try {
        const raw = localStorage.getItem(STORAGE_KEY);
        if (raw) return JSON.parse(raw);
      } catch (e) {}
      return { "General": "", "Chemistry": "", "Biology": "", "Electrical Engineering": "" };
    }
    function saveProfiles(profiles) {
      try { localStorage.setItem(STORAGE_KEY, JSON.stringify(profiles)); } catch (e) {}
    }
    function initSubjects() {
      const profiles = getProfiles();
      const sel = document.getElementById('subjectSelect');
      const current = sel.value || 'General';
      sel.innerHTML = '';
      Object.keys(profiles).forEach(sub => {
        const opt = document.createElement('option');
        opt.value = sub; opt.textContent = sub; sel.appendChild(opt);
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
      if (profiles[clean] === undefined) { profiles[clean] = ''; saveProfiles(profiles); }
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
    renderLearnedPatterns();
    checkStatus();

    function setMode(mode, btn) {
      currentMode = mode;
      document.querySelectorAll('.m-btn').forEach(b => {
        b.className = 'm-btn px-2.5 py-1 rounded-full bg-white dark:bg-slate-800 border border-slate-200 dark:border-slate-700 text-slate-700 dark:text-slate-200';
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
      btn.disabled = true; btn.textContent = 'Working...'; out.textContent = 'Rewriting your text...'; meta.textContent = '';
      try {
        const freezeRaw = document.getElementById('freezeWords').value || '';
        const useMem = document.getElementById('useMemoryToggle').checked;
        const avoid_patterns = useMem ? getLearnedPatterns() : [];
        const res = await fetch('/api/paraphrase', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            text, mode: currentMode, synonym_level: document.getElementById('synLevel').value,
            freeze_words: freezeRaw.split(',').map(s => s.trim()).filter(Boolean),
            custom_style: document.getElementById('styleSample').value || '',
            subject: document.getElementById('subjectSelect').value || 'General',
            hindi_to_english: document.getElementById('hindiToggle').checked,
            avoid_patterns
          })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || 'Error');
        out.textContent = data.paraphrased_text;
        const ruleInfo = data.applied_rules ? ` • 🧠 ${data.applied_rules} rules` : '';
        meta.textContent = `${data.provider} • Changed ${data.change_percent}%${ruleInfo}`;
      } catch (e) { out.textContent = 'Error: ' + e.message; }
      finally { btn.disabled = false; btn.textContent = 'Paraphrase'; }
    }

    async function runGrammar() {
      const text = document.getElementById('grammarInput').value.trim();
      const out = document.getElementById('grammarOutput');
      const meta = document.getElementById('grammarMeta');
      const list = document.getElementById('issuesList');
      const btn = document.getElementById('grammarBtn');
      if (!text) return alert('Please paste some text first.');
      btn.disabled = true; btn.textContent = 'Checking...'; out.textContent = 'Checking grammar...'; meta.textContent = ''; list.textContent = 'Analyzing...';
      try {
        const res = await fetch('/api/grammar', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ text, style: document.getElementById('grammarStyle').value })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || 'Error');
        out.textContent = data.corrected_text;
        const count = (data.issues || []).length;
        meta.textContent = `${data.provider} • ${count} fix${count === 1 ? '' : 'es'}`;
        list.innerHTML = count === 0
          ? '<div class="p-2.5 rounded-lg bg-emerald-50 dark:bg-emerald-950/40 text-emerald-700 dark:text-emerald-300 border border-emerald-200 dark:border-emerald-800">No major issues found! Your text looks clean.</div>'
          : data.issues.map(item => `
            <div class="p-2.5 rounded-lg bg-white dark:bg-slate-900 border border-slate-200 dark:border-slate-700">
              <div class="flex flex-wrap items-center gap-1.5 mb-1">
                <span class="px-1.5 py-0.5 rounded bg-blue-100 dark:bg-blue-900/50 text-blue-800 dark:text-blue-200 font-semibold text-[10px]">${item.type || 'Fix'}</span>
                <span class="line-through text-rose-600 dark:text-rose-400">${item.original || ''}</span>
                <span class="text-slate-400">→</span>
                <span class="font-semibold text-emerald-700 dark:text-emerald-400">${item.fix || ''}</span>
              </div>
              <div class="text-slate-500 dark:text-slate-400 text-[11px]">${item.reason || ''}</div>
            </div>
          `).join('');
      } catch (e) { out.textContent = 'Error: ' + e.message; list.textContent = ''; }
      finally { btn.disabled = false; btn.textContent = 'Check Grammar'; }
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
      btn.disabled = true; btn.textContent = 'Scanning...'; verdictEl.textContent = 'Analyzing patterns...'; scoreEl.textContent = '--%'; flaggedEl.textContent = 'Scanning...';
      try {
        const res = await fetch('/api/detect', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ text })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || 'Error');
        const s = data.ai_score;
        scoreEl.textContent = s + '%';
        verdictEl.textContent = data.verdict;
        barEl.style.width = s + '%';
        barEl.className = 'h-full transition-all duration-500 ' + (s < 35 ? 'bg-emerald-500' : s < 65 ? 'bg-amber-500' : 'bg-rose-500');
        summaryEl.textContent = data.summary || '';
        statsEl.innerHTML = `<span>Avg sentence length: <b>${data.avg_sentence_len}</b> words</span><span>Burstiness (SD): <b>${data.burstiness_std}</b></span>`;
        metaEl.textContent = data.provider;
        const flagged = data.flagged_sentences || [];
        flaggedEl.innerHTML = flagged.length === 0
          ? '<div class="p-2.5 rounded-lg bg-emerald-50 dark:bg-emerald-950/40 text-emerald-700 dark:text-emerald-300 border border-emerald-200 dark:border-emerald-800">No strongly AI-like sentences flagged.</div>'
          : flagged.map(f => `<div class="p-2.5 rounded-lg bg-rose-50 dark:bg-rose-950/40 border border-rose-200 dark:border-rose-800"><div class="italic mb-1">"${f.sentence || ''}"</div><div class="text-[11px] text-rose-700 dark:text-rose-300">${f.reason || ''}</div></div>`).join('');
        const tips = data.tips || [];
        if (tips.length > 0) {
          tipsBox.classList.remove('hidden');
          tipsList.innerHTML = tips.map(t => `<li>${t}</li>`).join('');
        } else { tipsBox.classList.add('hidden'); }
      } catch (e) { verdictEl.textContent = 'Error: ' + e.message; flaggedEl.textContent = ''; }
      finally { btn.disabled = false; btn.textContent = 'Scan Text'; }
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
      btn.disabled = true; btn.textContent = 'Formatting...'; selectedEl.textContent = 'Generating citations...'; selectedLabel.textContent = style; inTextEl.textContent = '...'; noteEl.classList.add('hidden'); allEl.textContent = 'Working...';
      try {
        const res = await fetch('/api/cite', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ source_text, style })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || 'Error');
        selectedEl.innerHTML = formatMarkdownItalics(data.selected_reference || '');
        inTextEl.textContent = data.in_text || '--';
        metaEl.textContent = data.provider;
        if (data.note) { noteEl.textContent = 'Note: ' + data.note; noteEl.classList.remove('hidden'); }
        const entries = Object.entries(data.all_formats || {});
        allEl.innerHTML = entries.length === 0 ? 'No extra formats returned.' : entries.map(([k, v]) => `
          <div class="p-2.5 rounded-xl bg-slate-50 dark:bg-slate-800/60 border border-slate-200 dark:border-slate-700">
            <div class="flex items-center justify-between mb-1">
              <span class="font-semibold text-purple-700 dark:text-purple-300">${k}</span>
              <button onclick="navigator.clipboard.writeText(this.parentElement.nextElementSibling.innerText); const o=this.textContent; this.textContent='Copied ✓'; setTimeout(()=>this.textContent=o,1200)"
                class="text-[10px] px-2 py-0.5 rounded bg-white dark:bg-slate-700 border border-slate-300 dark:border-slate-600 text-slate-600 dark:text-slate-200">Copy</button>
            </div>
            <div class="text-slate-700 dark:text-slate-200 whitespace-pre-wrap text-[12px] leading-relaxed">${formatMarkdownItalics(v)}</div>
          </div>
        `).join('');
      } catch (e) { selectedEl.textContent = 'Error: ' + e.message; allEl.textContent = ''; }
      finally { btn.disabled = false; btn.textContent = 'Generate Citation'; }
    }

    function renderHighlightedDraft(draft, spans) {
      if (!spans || spans.length === 0) return escapeHtml(draft);
      let out = '', pos = 0;
      for (const [start, end] of spans) {
        out += escapeHtml(draft.slice(pos, start));
        out += `<mark class="bg-rose-200 dark:bg-rose-900/70 text-rose-950 dark:text-rose-100 px-0.5 rounded">${escapeHtml(draft.slice(start, end))}</mark>`;
        pos = end;
      }
      return out + escapeHtml(draft.slice(pos));
    }

    async function runSimilarity() {
      const draft = document.getElementById('simDraft').value.trim();
      const source = document.getElementById('simSource').value.trim();
      const check_web = document.getElementById('simCheckWeb').checked;
      const btn = document.getElementById('simBtn');
      const scoreEl = document.getElementById('simScore');
      const verdictEl = document.getElementById('simVerdict');
      const barEl = document.getElementById('simBar');
      const hlBox = document.getElementById('simHighlightBox');
      const hlEl = document.getElementById('simHighlighted');
      const acadEl = document.getElementById('simAcademicList');
      const metaEl = document.getElementById('simMeta');
      if (!draft) return alert('Please paste your draft first.');
      btn.disabled = true; btn.textContent = 'Checking...';
      verdictEl.textContent = 'Scanning academic sources & overlap...'; scoreEl.textContent = '--%'; acadEl.textContent = 'Searching OpenAlex & Crossref...';
      try {
        const res = await fetch('/api/similarity', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ draft, source, check_web })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || 'Error');
        const s = data.overall_similarity || 0;
        scoreEl.textContent = s + '%';
        verdictEl.textContent = data.verdict;
        barEl.style.width = Math.min(100, s) + '%';
        barEl.className = 'h-full transition-all duration-500 ' + (s < 15 ? 'bg-emerald-500' : s < 30 ? 'bg-amber-500' : 'bg-rose-500');
        metaEl.textContent = data.local_comparison ? `Local: ${data.local_comparison.matched_words}/${data.local_comparison.total_words} words` : 'Academic Corpus Scan';
        if (data.local_comparison) {
          hlBox.classList.remove('hidden');
          hlEl.innerHTML = renderHighlightedDraft(draft, data.local_comparison.char_spans || []);
        } else { hlBox.classList.add('hidden'); }
        const matches = data.academic_matches || [];
        if (!check_web) {
          acadEl.innerHTML = '<div class="text-slate-400">Online corpus search was turned off.</div>';
        } else if (matches.length === 0) {
          acadEl.innerHTML = '<div class="p-2.5 rounded-lg bg-emerald-50 dark:bg-emerald-950/40 text-emerald-700 dark:text-emerald-300 border border-emerald-200 dark:border-emerald-800">No strong phrase matches found in OpenAlex or Crossref.</div>';
        } else {
          acadEl.innerHTML = matches.map(m => `
            <div class="p-2.5 rounded-xl bg-rose-50/60 dark:bg-rose-950/30 border border-rose-200 dark:border-rose-900">
              <div class="flex items-start justify-between gap-2 mb-1">
                <a href="${m.url || '#'}" target="_blank" rel="noopener" class="font-semibold text-rose-800 dark:text-rose-200 hover:underline leading-snug">${escapeHtml(m.title)}</a>
                <span class="shrink-0 px-1.5 py-0.5 rounded bg-rose-600 text-white text-[10px] font-bold">${m.similarity_percent}%</span>
              </div>
              <div class="text-[11px] text-slate-500 dark:text-slate-400">${escapeHtml(m.authors)} ${m.year ? '(' + m.year + ')' : ''} • ${m.source}</div>
            </div>
          `).join('');
        }
      } catch (e) { verdictEl.textContent = 'Error: ' + e.message; acadEl.textContent = ''; }
      finally { btn.disabled = false; btn.textContent = 'Check Similarity'; }
    }
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def home():
    return HTMLResponse(content=UI_HTML)
