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

app = FastAPI(title="Citeloom • Academic Writing Suite", version="1.7.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
WORKING_PROVIDER = None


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
    report_type: str = "both"


class TranslateRequest(BaseModel):
    text: str
    source_lang: str = "Auto-Detect"
    target_lang: str = "Hindi"
    tone: str = "natural"


class DictionaryRequest(BaseModel):
    word: str
    target_lang: str = "Hindi"


def _normalize_words(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def compute_ngram_overlap(draft: str, source: str, k: int = 5) -> dict:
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
        phrases.append({"phrase": draft[c_start:c_end], "words": e_idx - s_idx})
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
    return [q[:220] for q in sorted(sents, key=score, reverse=True)[:max_queries]]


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
        headers={"User-Agent": "Citeloom/1.7 (mailto:contact@citeloom.pushparajpal.in)"},
    ) as client:
        for q in queries:
            try:
                oa_r = await client.get("https://api.openalex.org/works", params={"search": q, "per-page": 4})
                if oa_r.status_code == 200:
                    for item in oa_r.json().get("results", []):
                        title = (item.get("title") or "").strip()
                        if not title or title.lower() in seen_titles:
                            continue
                        seen_titles.add(title.lower())
                        abstract = reconstruct_openalex_abstract(item.get("abstract_inverted_index") or {})
                        ov = compute_ngram_overlap(draft, f"{title}. {abstract}", k=4)
                        if ov["similarity_percent"] >= 3.0 or ov["matched_words"] >= 6:
                            auths = [a.get("author", {}).get("display_name", "") for a in item.get("authorships", [])[:3]]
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
                cr_r = await client.get("https://api.crossref.org/works", params={"query": q, "rows": 3})
                if cr_r.status_code == 200:
                    for item in cr_r.json().get("message", {}).get("items", []):
                        title_list = item.get("title") or []
                        title = (title_list[0] if title_list else "").strip()
                        if not title or title.lower() in seen_titles:
                            continue
                        seen_titles.add(title.lower())
                        abstract = re.sub(r"<[^>]+>", "", item.get("abstract") or "")
                        ov = compute_ngram_overlap(draft, f"{title}. {abstract}", k=4)
                        if ov["similarity_percent"] >= 3.0 or ov["matched_words"] >= 6:
                            auths = [f"{a.get('given', '')} {a.get('family', '')}".strip() for a in item.get("author", [])[:3]]
                            doi = item.get("DOI") or ""
                            year = ""
                            dp = item.get("published", {}).get("date-parts", [[]])
                            if dp and dp[0]:
                                year = dp[0][0]
                            matches.append({
                                "source": "Crossref",
                                "title": title,
                                "authors": ", ".join([a for a in auths if a]) or "Unknown",
                                "year": year,
                                "url": f"https://doi.org/{doi}" if doi else item.get("URL", ""),
                                "similarity_percent": ov["similarity_percent"],
                                "matched_words": ov["matched_words"],
                            })
            except Exception:
                pass
    matches.sort(key=lambda x: x["similarity_percent"], reverse=True)
    return matches[:6]


def build_system_prompt(mode, synonym_level, freeze_words, custom_style, subject, hindi_to_english, avoid_patterns):
    mode_guides = {
        "standard": "Rewrite clearly while keeping the original meaning and balanced academic tone.",
        "fluency": "Improve grammar, flow, and readability with minimal structural disruption.",
        "academic": "Rewrite in polished, publication-ready scholarly prose suitable for peer-reviewed journals.",
        "formal": "Use formal, objective, professional language without contractions.",
        "humanize": "Vary sentence length naturally (high burstiness), avoid robotic AI clichés, and sound like a thoughtful human researcher.",
        "shorten": "Make the text more concise while preserving every key fact, number, and citation.",
        "my_style": "Rewrite the input text STRICTLY in the user's personal writing style from their Style DNA sample. Match their sentence length, simplicity, and natural phrasing habits while keeping proper grammar.",
    }
    syn_map = {
        "low": "Keep vocabulary changes light and conservative.",
        "medium": "Use moderate synonym and phrasing variation.",
        "high": "Use strong lexical and syntactic restructuring while keeping the exact meaning.",
    }
    rules = [
        "You are Citeloom, an expert academic paraphrasing assistant.",
        mode_guides.get(mode, mode_guides["standard"]),
        syn_map.get(synonym_level, syn_map["medium"]),
        "Always use proper English capitalization and punctuation.",
        "Preserve all citations, numbers, units, and chemical/technical terms accurately.",
        "Return ONLY the rewritten text. No intro, explanation, or quotes.",
    ]
    if hindi_to_english:
        rules.append("Input may be Hindi or Hinglish. Understand its exact meaning and write simple, short, natural English sentences.")
    if subject and subject != "General":
        rules.append(f"Subject context: {subject}.")
    if freeze_words:
        rules.append(f"DO NOT change these exact terms: {', '.join(freeze_words)}.")
    if custom_style and custom_style.strip():
        rules.append(f"User's Style DNA sample for {subject}:\n\"\"\"{custom_style.strip()}\"\"\"")
    if avoid_patterns:
        clean_rules = [p.strip() for p in avoid_patterns if p and p.strip()][:25]
        if clean_rules:
            rules.append("LEARNED AVOIDANCE MEMORY — avoid reusing these phrases/habits:\n- " + "\n- ".join(clean_rules))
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
                        "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
                        "temperature": temperature, "top_p": 0.92,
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
                list_r = await client.get(f"https://generativelanguage.googleapis.com/v1beta/models?key={GEMINI_API_KEY}")
                gemini_models = []
                if list_r.status_code == 200:
                    for m in list_r.json().get("models", []):
                        name = m.get("name", "").replace("models/", "")
                        if "generateContent" in m.get("supportedGenerationMethods", []) and "gemini" in name:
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
                        "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
                        "temperature": temperature, "top_p": 0.92,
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
    sys_prompt = build_system_prompt(req.mode, req.synonym_level, req.freeze_words, req.custom_style or "", req.subject or "General", req.hindi_to_english, req.avoid_patterns)
    out_text, provider = await call_free_llm(sys_prompt, req.text.strip(), temp)
    orig_words = set(re.findall(r"[a-z0-9]+", req.text.lower()))
    new_words = set(re.findall(r"[a-z0-9]+", out_text.lower()))
    change_pct = round((1 - len(orig_words & new_words) / max(1, len(orig_words | new_words))) * 100, 1)
    return {"paraphrased_text": out_text, "provider": provider, "change_percent": change_pct, "applied_rules": len(req.avoid_patterns)}


@app.post("/api/learn-patterns")
async def api_learn_patterns(req: LearnRequest):
    text = req.flagged_text.strip()
    if len(text.split()) < 4:
        raise HTTPException(status_code=400, detail="Please paste at least 4 words of highlighted/flagged text.")
    sys_prompt = (
        f"You are Citeloom Pattern Learner. Report type: {req.report_type}.\n"
        "Extract concrete avoidance rules for a paraphraser.\n"
        'Return ONLY valid JSON: {"avoid_phrases": ["..."], "structural_habits": ["..."], "rewrite_rules": ["..."]}'
    )
    raw, provider = await call_free_llm(sys_prompt, text, 0.2)
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)
    try:
        parsed = json.loads(cleaned)
        return {
            "avoid_phrases": [str(x).strip() for x in parsed.get("avoid_phrases", []) if str(x).strip()][:10],
            "structural_habits": [str(x).strip() for x in parsed.get("structural_habits", []) if str(x).strip()][:6],
            "rewrite_rules": [str(x).strip() for x in parsed.get("rewrite_rules", []) if str(x).strip()][:6],
            "provider": provider,
        }
    except Exception:
        return {"avoid_phrases": [], "structural_habits": [], "rewrite_rules": [cleaned[:200]], "provider": provider}


@app.post("/api/grammar")
async def api_grammar(req: GrammarRequest):
    if len(req.text.strip().split()) < 2:
        raise HTTPException(status_code=400, detail="Please enter at least 2 words.")
    sys_prompt = (
        f"You are Citeloom Grammar Checker. Style: {req.style}. Preserve citations and technical terms.\n"
        'Return ONLY valid JSON: {"corrected_text": "...", "issues": [{"original": "...", "fix": "...", "type": "Grammar|Spelling|Punctuation|Clarity", "reason": "..."}]}'
    )
    raw, provider = await call_free_llm(sys_prompt, req.text.strip(), 0.2)
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)
    try:
        parsed = json.loads(cleaned)
        return {"corrected_text": str(parsed.get("corrected_text", req.text.strip())).strip(), "issues": parsed.get("issues", []) if isinstance(parsed.get("issues"), list) else [], "provider": provider}
    except Exception:
        return {"corrected_text": cleaned, "issues": [], "provider": provider}


@app.post("/api/detect")
async def api_detect(req: DetectRequest):
    text = req.text.strip()
    if len(text.split()) < 15:
        raise HTTPException(status_code=400, detail="Please enter at least 15 words.")
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip().split()) > 2]
    lengths = [len(s.split()) for s in sents] or [len(text.split())]
    avg_len = sum(lengths) / len(lengths)
    std_dev = round((sum((l - avg_len) ** 2 for l in lengths) / max(1, len(lengths))) ** 0.5, 1)
    sys_prompt = (
        "You are Citeloom AI Content Analyzer. Evaluate AI-generation likelihood fairly.\n"
        'Return ONLY valid JSON: {"ai_score": 0, "verdict": "Likely Human|Mixed / Edited|Likely AI-Generated", "summary": "...", "flagged_sentences": [{"sentence": "...", "reason": "..."}], "tips": ["..."]}'
    )
    raw, provider = await call_free_llm(sys_prompt, text, 0.2)
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)
    try:
        parsed = json.loads(cleaned)
        return {
            "ai_score": max(0, min(100, int(parsed.get("ai_score", 50)))),
            "verdict": str(parsed.get("verdict", "Mixed / Edited")),
            "summary": str(parsed.get("summary", "")),
            "flagged_sentences": parsed.get("flagged_sentences", []) if isinstance(parsed.get("flagged_sentences"), list) else [],
            "tips": parsed.get("tips", []) if isinstance(parsed.get("tips"), list) else [],
            "burstiness_std": std_dev, "avg_sentence_len": round(avg_len, 1), "provider": provider,
        }
    except Exception:
        return {"ai_score": 50, "verdict": "Mixed / Edited", "summary": cleaned[:300], "flagged_sentences": [], "tips": [], "burstiness_std": std_dev, "avg_sentence_len": round(avg_len, 1), "provider": provider}


@app.post("/api/cite")
async def api_cite(req: CitationRequest):
    src = req.source_text.strip()
    if len(src) < 5:
        raise HTTPException(status_code=400, detail="Please enter a DOI, URL, or paper details.")
    sys_prompt = (
        f"You are Citeloom Citation Generator. Prioritize style: {req.style}. Never invent missing volume/pages.\n"
        'Return ONLY valid JSON: {"selected_reference": "...", "in_text": "...", "all_formats": {"APA 7th": "...", "IEEE": "...", "MLA 9th": "...", "Chicago": "...", "BibTeX": "..."}, "note": "..."}'
    )
    raw, provider = await call_free_llm(sys_prompt, f"Style: {req.style}\nSource:\n{src}", 0.15)
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)
    try:
        parsed = json.loads(cleaned)
        return {
            "selected_reference": str(parsed.get("selected_reference", "")).strip(),
            "in_text": str(parsed.get("in_text", "")).strip(),
            "all_formats": parsed.get("all_formats", {}) if isinstance(parsed.get("all_formats"), dict) else {},
            "note": str(parsed.get("note", "")).strip(), "provider": provider,
        }
    except Exception:
        return {"selected_reference": cleaned, "in_text": "", "all_formats": {}, "note": "", "provider": provider}


@app.post("/api/similarity")
async def api_similarity(req: SimilarityRequest):
    draft = req.draft.strip()
    if len(draft.split()) < 10:
        raise HTTPException(status_code=400, detail="Please enter at least 10 words.")
    local_result = compute_ngram_overlap(draft, req.source.strip(), k=5) if req.source and len(req.source.strip().split()) >= 5 else None
    academic_matches = await search_academic_corpus(draft) if req.check_web else []
    overall_sim = local_result["similarity_percent"] if local_result else (academic_matches[0]["similarity_percent"] if academic_matches else 0.0)
    return {
        "overall_similarity": overall_sim, "local_comparison": local_result, "academic_matches": academic_matches,
        "verdict": "Low Similarity" if overall_sim < 15 else "Moderate Similarity" if overall_sim < 30 else "High Similarity",
    }


@app.post("/api/translate")
async def api_translate(req: TranslateRequest):
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Please enter text to translate.")
    sys_prompt = (
        f"You are Citeloom Multilingual Translator.\n"
        f"Translate from {req.source_lang} to {req.target_lang} in a {req.tone} tone.\n"
        "Preserve formatting, citations, numbers, and technical terms accurately.\n"
        'Return ONLY valid JSON: {"detected_language": "...", "translated_text": "...", "transliteration": "..."}'
    )
    raw, provider = await call_free_llm(sys_prompt, text, 0.2)
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)
    try:
        parsed = json.loads(cleaned)
        return {
            "detected_language": str(parsed.get("detected_language", req.source_lang)),
            "translated_text": str(parsed.get("translated_text", "")).strip(),
            "transliteration": str(parsed.get("transliteration", "")).strip(),
            "provider": provider,
        }
    except Exception:
        return {"detected_language": req.source_lang, "translated_text": cleaned, "transliteration": "", "provider": provider}


@app.post("/api/dictionary")
async def api_dictionary(req: DictionaryRequest):
    word = req.word.strip()
    if not word:
        raise HTTPException(status_code=400, detail="Please enter a word or phrase.")
    sys_prompt = (
        f"You are Citeloom Multilingual Dictionary. Define the word/phrase clearly and translate it into {req.target_lang}.\n"
        'Return ONLY valid JSON: {"word": "...", "pronunciation": "...", "part_of_speech": "...", "translation": "...", "definitions": ["..."], "examples": ["..."], "synonyms": ["..."], "antonyms": ["..."]}'
    )
    raw, provider = await call_free_llm(sys_prompt, f"Word/Phrase: {word}\nTarget language: {req.target_lang}", 0.2)
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)
    try:
        parsed = json.loads(cleaned)
        return {
            "word": str(parsed.get("word", word)),
            "pronunciation": str(parsed.get("pronunciation", "")),
            "part_of_speech": str(parsed.get("part_of_speech", "")),
            "translation": str(parsed.get("translation", "")),
            "definitions": parsed.get("definitions", []) if isinstance(parsed.get("definitions"), list) else [],
            "examples": parsed.get("examples", []) if isinstance(parsed.get("examples"), list) else [],
            "synonyms": parsed.get("synonyms", []) if isinstance(parsed.get("synonyms"), list) else [],
            "antonyms": parsed.get("antonyms", []) if isinstance(parsed.get("antonyms"), list) else [],
            "provider": provider,
        }
    except Exception:
        return {"word": word, "pronunciation": "", "part_of_speech": "", "translation": cleaned[:150], "definitions": [], "examples": [], "synonyms": [], "antonyms": [], "provider": provider}


@app.get("/api/status")
async def api_status():
    return {"status": "ok", "version": "1.7.0", "gemini_ready": bool(GEMINI_API_KEY), "groq_ready": bool(GROQ_API_KEY)}


@app.get("/health")
async def health():
    return {"status": "ok"}


UI_HTML = """<!DOCTYPE html>
<html lang="en" class="light">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Citeloom • Academic Writing & Utility Suite</title>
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
          <span class="ml-1.5 text-[10px] font-medium px-1.5 py-0.5 rounded bg-slate-100 dark:bg-slate-800 text-slate-500 dark:text-slate-400 hidden sm:inline">v1.7</span>
        </div>
      </div>

      <div class="flex items-center gap-2">
        <span id="memoryBadge" class="text-[11px] px-2.5 py-1 rounded-full bg-indigo-50 dark:bg-indigo-950/60 text-indigo-700 dark:text-indigo-300 border border-indigo-200 dark:border-indigo-800 hidden sm:inline-block">🧠 0 rules</span>
        <span id="statusBadge" class="text-[11px] px-2.5 py-1 rounded-full bg-emerald-50 dark:bg-emerald-950/60 text-emerald-700 dark:text-emerald-300 border border-emerald-200 dark:border-emerald-800 hidden md:inline-block">Checking...</span>
        <button onclick="toggleTheme()" id="themeBtn" title="Toggle Dark/Light mode"
          class="w-9 h-9 rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800 hover:bg-slate-100 dark:hover:bg-slate-700 flex items-center justify-center text-base transition">🌙</button>
      </div>
    </div>

    <div class="max-w-6xl mx-auto px-4 pb-2.5">
      <nav class="flex items-center gap-1.5 overflow-x-auto no-scrollbar text-xs font-semibold">
        <button id="tabParaphrase" onclick="switchTool('paraphrase')" class="flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-emerald-600 text-white shadow-sm whitespace-nowrap transition"><span>✍️</span><span>Paraphraser</span></button>
        <button id="tabGrammar" onclick="switchTool('grammar')" class="flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300 whitespace-nowrap transition"><span>✅</span><span>Grammar</span></button>
        <button id="tabDetect" onclick="switchTool('detect')" class="flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300 whitespace-nowrap transition"><span>🔍</span><span>AI Detector</span></button>
        <button id="tabCite" onclick="switchTool('cite')" class="flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300 whitespace-nowrap transition"><span>📚</span><span>Citations</span></button>
        <button id="tabSim" onclick="switchTool('sim')" class="flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300 whitespace-nowrap transition"><span>🛡️</span><span>Similarity</span></button>
        <button id="tabTrans" onclick="switchTool('trans')" class="flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300 whitespace-nowrap transition"><span>🌐</span><span>Translator</span></button>
        <button id="tabCalc" onclick="switchTool('calc')" class="flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300 whitespace-nowrap transition"><span>🧮</span><span>Calculator</span></button>
        <button id="tabDict" onclick="switchTool('dict')" class="flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300 whitespace-nowrap transition"><span>📖</span><span>Dictionary</span></button>
      </nav>
    </div>
  </header>

  <!-- TOOL 1: PARAPHRASER -->
  <main id="toolParaphrase" class="flex-1 max-w-6xl w-full mx-auto p-3 sm:p-4 grid grid-cols-1 lg:grid-cols-2 gap-4">
    <section class="bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 shadow-sm flex flex-col overflow-hidden">
      <div class="p-3 border-b border-slate-100 dark:border-slate-800 bg-emerald-50/50 dark:bg-emerald-950/20 flex flex-wrap items-center gap-1.5 text-xs">
        <button onclick="setMode('standard', this)" class="m-btn px-2.5 py-1 rounded-full bg-emerald-600 text-white font-medium">Standard</button>
        <button onclick="setMode('fluency', this)" class="m-btn px-2.5 py-1 rounded-full bg-white dark:bg-slate-800 border border-slate-200 dark:border-slate-700">Fluency</button>
        <button onclick="setMode('academic', this)" class="m-btn px-2.5 py-1 rounded-full bg-white dark:bg-slate-800 border border-slate-200 dark:border-slate-700">Academic</button>
        <button onclick="setMode('formal', this)" class="m-btn px-2.5 py-1 rounded-full bg-white dark:bg-slate-800 border border-slate-200 dark:border-slate-700">Formal</button>
        <button onclick="setMode('humanize', this)" class="m-btn px-2.5 py-1 rounded-full bg-white dark:bg-slate-800 border border-slate-200 dark:border-slate-700">Humanize</button>
        <button onclick="setMode('shorten', this)" class="m-btn px-2.5 py-1 rounded-full bg-white dark:bg-slate-800 border border-slate-200 dark:border-slate-700">Shorten</button>
        <button onclick="setMode('my_style', this)" class="m-btn px-2.5 py-1 rounded-full bg-indigo-50 dark:bg-indigo-950/60 text-indigo-700 dark:text-indigo-300 border border-indigo-200 dark:border-indigo-800 font-medium">🧬 My Style</button>
        <select id="synLevel" class="ml-auto border border-slate-200 dark:border-slate-700 rounded-lg px-2 py-0.5 bg-white dark:bg-slate-800"><option value="low">Low</option><option value="medium" selected>Medium</option><option value="high">High</option></select>
      </div>
      <div id="styleBox" class="hidden p-3 bg-indigo-50 dark:bg-indigo-950/30 border-b border-indigo-100 dark:border-indigo-900 space-y-2 text-xs">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <div class="flex items-center gap-1.5">
            <span class="font-semibold text-indigo-900 dark:text-indigo-200">Subject:</span>
            <select id="subjectSelect" onchange="loadSubjectSample()" class="border border-indigo-200 dark:border-indigo-700 rounded px-2 py-0.5 bg-white dark:bg-slate-800 font-medium"></select>
            <button onclick="addNewSubject()" class="px-2 py-0.5 rounded bg-white dark:bg-slate-800 border border-indigo-200 dark:border-indigo-700 text-indigo-700 dark:text-indigo-300">+ New</button>
          </div>
          <span id="saveNote" class="text-[11px] text-emerald-700 hidden">Saved ✓</span>
        </div>
        <textarea id="styleSample" rows="2" oninput="saveSubjectSample()" placeholder="Paste 1–2 of your own sentences for this subject..." class="w-full p-2 border border-indigo-200 dark:border-indigo-800 rounded-lg bg-white dark:bg-slate-900"></textarea>
        <label class="flex items-center gap-1.5 cursor-pointer"><input type="checkbox" id="hindiToggle" /><span>Input is Hindi / Hinglish → Convert to simple English</span></label>
      </div>
      <textarea id="inputText" rows="10" oninput="updateStats('inputText', 'paraStats')" placeholder="Paste your paragraph here..." class="flex-1 w-full p-4 text-sm leading-relaxed resize-none bg-transparent focus:outline-none"></textarea>
      <div class="px-4 py-1.5 border-t border-slate-100 dark:border-slate-800 text-[11px] text-slate-400 flex items-center justify-between bg-slate-50/50 dark:bg-slate-900/50">
        <span id="paraStats">0 words • 0 min read</span>
        <label class="flex items-center gap-1.5 text-indigo-600 dark:text-indigo-400 cursor-pointer"><input type="checkbox" id="useMemoryToggle" checked /><span>Use Learned Patterns</span></label>
      </div>
      <div class="p-3 border-t border-slate-100 dark:border-slate-800 flex flex-col sm:flex-row gap-2">
        <input id="freezeWords" type="text" placeholder="Lock words: e.g. Geobacter, COD, pH" class="flex-1 px-3 py-2 text-xs border border-slate-200 dark:border-slate-700 rounded-xl bg-slate-50 dark:bg-slate-800" />
        <button onclick="runParaphrase()" id="runBtn" class="px-5 py-2.5 rounded-xl bg-emerald-600 hover:bg-emerald-700 text-white text-sm font-semibold">Paraphrase</button>
      </div>
    </section>
    <section class="bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 shadow-sm flex flex-col overflow-hidden">
      <div class="p-3 border-b border-slate-100 dark:border-slate-800 bg-emerald-50/50 dark:bg-emerald-950/20 flex items-center justify-between">
        <h2 class="text-sm font-semibold text-emerald-900 dark:text-emerald-200">✍️ Paraphrased Output</h2>
        <span id="metaInfo" class="text-[11px] text-slate-500"></span>
      </div>
      <div id="outputBox" class="flex-1 p-4 text-sm leading-relaxed whitespace-pre-wrap min-h-[220px]">Your rewritten text will appear here.</div>
      <div class="p-3 border-t border-slate-100 dark:border-slate-800 flex justify-end"><button onclick="copyText('outputBox', this)" class="px-4 py-1.5 rounded-xl bg-slate-800 text-white text-xs">Copy Output</button></div>
    </section>
  </main>

  <!-- TOOL 2: GRAMMAR -->
  <main id="toolGrammar" class="hidden flex-1 max-w-6xl w-full mx-auto p-3 sm:p-4 grid grid-cols-1 lg:grid-cols-2 gap-4">
    <section class="bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 shadow-sm flex flex-col overflow-hidden">
      <div class="p-3 border-b border-slate-100 dark:border-slate-800 bg-blue-50/60 dark:bg-blue-950/20 flex items-center justify-between text-xs">
        <span class="font-semibold text-blue-900 dark:text-blue-200">Input Text</span>
        <select id="grammarStyle" class="border border-blue-200 dark:border-blue-800 rounded-lg px-2 py-0.5 bg-white dark:bg-slate-800"><option value="academic" selected>Academic Polish</option><option value="general">General Fix</option><option value="concise">Fix + Concise</option></select>
      </div>
      <textarea id="grammarInput" rows="10" oninput="updateStats('grammarInput', 'grammarStats')" placeholder="Paste your draft here..." class="flex-1 w-full p-4 text-sm leading-relaxed resize-none bg-transparent focus:outline-none"></textarea>
      <div class="px-4 py-1.5 border-t border-slate-100 dark:border-slate-800 text-[11px] text-slate-400"><span id="grammarStats">0 words • 0 min read</span></div>
      <div class="p-3 border-t border-slate-100 dark:border-slate-800 flex justify-end"><button onclick="runGrammar()" id="grammarBtn" class="px-5 py-2.5 rounded-xl bg-blue-600 hover:bg-blue-700 text-white text-sm font-semibold">Check Grammar</button></div>
    </section>
    <section class="bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 shadow-sm flex flex-col overflow-hidden">
      <div class="p-3 border-b border-slate-100 dark:border-slate-800 bg-blue-50/60 dark:bg-blue-950/20 flex items-center justify-between"><h2 class="text-sm font-semibold text-blue-900 dark:text-blue-200">✅ Corrected Text</h2><span id="grammarMeta" class="text-[11px] text-slate-500"></span></div>
      <div id="grammarOutput" class="p-4 text-sm whitespace-pre-wrap border-b border-slate-100 dark:border-slate-800 min-h-[160px]">Your corrected text will appear here.</div>
      <div class="p-3 bg-slate-50 dark:bg-slate-950/40 flex-1 overflow-y-auto max-h-64"><div id="issuesList" class="space-y-2 text-xs">No checks run yet.</div></div>
      <div class="p-3 border-t border-slate-100 dark:border-slate-800 flex justify-end"><button onclick="copyText('grammarOutput', this)" class="px-4 py-1.5 rounded-xl bg-slate-800 text-white text-xs">Copy Corrected</button></div>
    </section>
  </main>

  <!-- TOOL 3: AI DETECTOR -->
  <main id="toolDetect" class="hidden flex-1 max-w-6xl w-full mx-auto p-3 sm:p-4 grid grid-cols-1 lg:grid-cols-2 gap-4">
    <section class="bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 shadow-sm flex flex-col overflow-hidden">
      <div class="p-3 border-b border-slate-100 dark:border-slate-800 bg-amber-50/60 dark:bg-amber-950/20 flex items-center justify-between text-xs"><span class="font-semibold text-amber-900 dark:text-amber-200">Text to Analyze</span><span>Min 15 words</span></div>
      <textarea id="detectInput" rows="10" oninput="updateStats('detectInput', 'detectStatsInput')" placeholder="Paste text to estimate AI-generation likelihood..." class="flex-1 w-full p-4 text-sm leading-relaxed resize-none bg-transparent focus:outline-none"></textarea>
      <div class="px-4 py-1.5 border-t border-slate-100 dark:border-slate-800 text-[11px] text-slate-400"><span id="detectStatsInput">0 words • 0 min read</span></div>
      <div class="p-3 border-t border-slate-100 dark:border-slate-800 flex justify-end"><button onclick="runDetect()" id="detectBtn" class="px-5 py-2.5 rounded-xl bg-amber-500 hover:bg-amber-600 text-white text-sm font-semibold">Scan Text</button></div>
    </section>
    <section class="bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 shadow-sm flex flex-col overflow-hidden">
      <div class="p-3 border-b border-slate-100 dark:border-slate-800 bg-amber-50/60 dark:bg-amber-950/20 flex items-center justify-between"><h2 class="text-sm font-semibold text-amber-900 dark:text-amber-200">🔍 AI Detection Report</h2><span id="detectMeta" class="text-[11px] text-slate-500"></span></div>
      <div class="p-4 space-y-4 flex-1 overflow-y-auto">
        <div class="p-4 rounded-xl bg-slate-50 dark:bg-slate-800/60 border border-slate-200 dark:border-slate-700">
          <div class="flex items-end justify-between mb-2"><div><div class="text-[10px] uppercase font-semibold text-slate-500">AI Likelihood</div><div id="detectVerdict" class="text-sm font-semibold">Waiting...</div></div><div id="detectScore" class="text-3xl font-bold">--%</div></div>
          <div class="w-full h-2.5 bg-slate-200 dark:bg-slate-700 rounded-full overflow-hidden"><div id="detectBar" class="h-full bg-emerald-500 transition-all duration-500" style="width: 0%"></div></div>
          <div id="detectStats" class="mt-3 text-[11px] text-slate-500 flex flex-wrap gap-4"></div>
        </div>
        <p id="detectSummary" class="text-xs leading-relaxed"></p>
        <div id="flaggedList" class="space-y-2 text-xs">No scan run yet.</div>
        <div id="tipsBox" class="hidden"><ul id="tipsList" class="list-disc pl-4 space-y-1 text-xs"></ul></div>
      </div>
    </section>
  </main>

  <!-- TOOL 4: CITATIONS -->
  <main id="toolCite" class="hidden flex-1 max-w-6xl w-full mx-auto p-3 sm:p-4 grid grid-cols-1 lg:grid-cols-2 gap-4">
    <section class="bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 shadow-sm flex flex-col overflow-hidden">
      <div class="p-3 border-b border-slate-100 dark:border-slate-800 bg-purple-50/60 dark:bg-purple-950/20 flex items-center justify-between text-xs">
        <span class="font-semibold text-purple-900 dark:text-purple-200">Source Details</span>
        <select id="citeStyle" class="border border-purple-200 dark:border-purple-800 rounded-lg px-2 py-0.5 bg-white dark:bg-slate-800 font-medium"><option value="APA 7th" selected>APA 7th</option><option value="IEEE">IEEE</option><option value="MLA 9th">MLA 9th</option><option value="Chicago">Chicago</option><option value="BibTeX">BibTeX</option></select>
      </div>
      <textarea id="citeInput" rows="10" placeholder="Paste a DOI, URL, or paper details..." class="flex-1 w-full p-4 text-sm resize-none bg-transparent focus:outline-none"></textarea>
      <div class="p-3 border-t border-slate-100 dark:border-slate-800 flex justify-end"><button onclick="runCite()" id="citeBtn" class="px-5 py-2.5 rounded-xl bg-purple-600 hover:bg-purple-700 text-white text-sm font-semibold">Generate Citation</button></div>
    </section>
    <section class="bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 shadow-sm flex flex-col overflow-hidden">
      <div class="p-3 border-b border-slate-100 dark:border-slate-800 bg-purple-50/60 dark:bg-purple-950/20 flex items-center justify-between"><h2 class="text-sm font-semibold text-purple-900 dark:text-purple-200">📚 Formatted Citations</h2><span id="citeMeta" class="text-[11px] text-slate-500"></span></div>
      <div class="p-4 space-y-4 flex-1 overflow-y-auto">
        <div class="p-3.5 rounded-xl bg-purple-50 dark:bg-purple-950/30 border border-purple-200 dark:border-purple-800">
          <div class="flex items-center justify-between mb-1.5"><span id="citeSelectedLabel" class="text-[11px] font-semibold uppercase text-purple-800 dark:text-purple-300">Selected Format</span><button onclick="copyText('citeSelected', this)" class="text-[11px] px-2.5 py-0.5 rounded-lg bg-purple-700 text-white">Copy</button></div>
          <div id="citeSelected" class="text-sm whitespace-pre-wrap">Your formatted citation will appear here.</div>
        </div>
        <div class="p-3 rounded-xl bg-slate-50 dark:bg-slate-800/60 border border-slate-200 dark:border-slate-700 flex items-center justify-between"><div><div class="text-[10px] uppercase font-semibold text-slate-500">In-Text</div><div id="citeInText" class="text-sm font-medium">--</div></div><button onclick="copyText('citeInText', this)" class="text-[11px] px-2.5 py-1 rounded-lg bg-slate-800 text-white">Copy</button></div>
        <p id="citeNote" class="text-xs text-amber-700 hidden"></p>
        <div id="citeAllList" class="space-y-2 text-xs">No citation generated yet.</div>
      </div>
    </section>
  </main>

  <!-- TOOL 5: SIMILARITY + LEARNER -->
  <main id="toolSim" class="hidden flex-1 max-w-6xl w-full mx-auto p-3 sm:p-4 grid grid-cols-1 lg:grid-cols-2 gap-4">
    <div class="flex flex-col gap-4">
      <section class="bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 shadow-sm flex flex-col overflow-hidden">
        <div class="p-3 border-b border-slate-100 dark:border-slate-800 bg-rose-50/60 dark:bg-rose-950/20 flex items-center justify-between text-xs"><span class="font-semibold text-rose-900 dark:text-rose-200">Your Draft</span><label class="flex items-center gap-1.5 cursor-pointer"><input type="checkbox" id="simCheckWeb" checked /><span>Search OpenAlex + Crossref</span></label></div>
        <textarea id="simDraft" rows="5" oninput="updateStats('simDraft', 'simStatsInput')" placeholder="Paste your draft..." class="w-full p-4 text-sm resize-none bg-transparent focus:outline-none border-b border-slate-100 dark:border-slate-800"></textarea>
        <div class="px-4 py-1 text-[11px] text-slate-400 border-b border-slate-100 dark:border-slate-800"><span id="simStatsInput">0 words • 0 min read</span></div>
        <textarea id="simSource" rows="3" placeholder="(Optional) Paste a source paper for exact highlighting..." class="w-full p-4 text-xs resize-none bg-slate-50/40 dark:bg-slate-950/30 focus:outline-none"></textarea>
        <div class="p-3 border-t border-slate-100 dark:border-slate-800 flex justify-between gap-2">
          <button onclick="sendToParaphraser('simDraft')" class="px-3.5 py-2 rounded-xl border border-emerald-300 text-emerald-700 dark:text-emerald-300 text-xs font-semibold">✍️ Fix in Paraphraser</button>
          <button onclick="runSimilarity()" id="simBtn" class="px-5 py-2.5 rounded-xl bg-rose-600 hover:bg-rose-700 text-white text-sm font-semibold">Check Similarity</button>
        </div>
      </section>
      <section class="bg-white dark:bg-slate-900 rounded-2xl border border-indigo-200 dark:border-indigo-900 shadow-sm flex flex-col overflow-hidden">
        <div class="p-3 border-b border-indigo-100 dark:border-indigo-900 bg-indigo-50/70 dark:bg-indigo-950/30 flex items-center justify-between text-xs"><span class="font-semibold text-indigo-900 dark:text-indigo-200">🧠 Train Citeloom (Avoidance Memory)</span><button onclick="clearLearnedPatterns()" class="text-[11px] text-rose-600 hover:underline">Clear</button></div>
        <div class="p-3 space-y-2">
          <textarea id="learnInput" rows="2" placeholder="Paste highlighted sentences from Turnitin/AI report..." class="w-full p-2 text-xs border border-indigo-200 dark:border-indigo-800 rounded-xl bg-slate-50 dark:bg-slate-950/50"></textarea>
          <div class="flex items-center justify-between gap-2">
            <select id="learnType" class="text-xs border border-indigo-200 dark:border-indigo-800 rounded-lg px-2 py-1 bg-white dark:bg-slate-800"><option value="both" selected>Similarity + AI</option><option value="similarity">Similarity Only</option><option value="ai">AI Only</option></select>
            <button onclick="runLearn()" id="learnBtn" class="px-4 py-1.5 rounded-xl bg-indigo-600 text-white text-xs font-semibold">Learn Patterns</button>
          </div>
          <div id="learnedList" class="text-[11px] max-h-28 overflow-y-auto space-y-1"></div>
        </div>
      </section>
    </div>
    <section class="bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 shadow-sm flex flex-col overflow-hidden">
      <div class="p-3 border-b border-slate-100 dark:border-slate-800 bg-rose-50/60 dark:bg-rose-950/20 flex items-center justify-between"><h2 class="text-sm font-semibold text-rose-900 dark:text-rose-200">🛡️ Originality Report</h2><span id="simMeta" class="text-[11px] text-slate-500"></span></div>
      <div class="p-4 space-y-4 flex-1 overflow-y-auto">
        <div class="p-4 rounded-xl bg-slate-50 dark:bg-slate-800/60 border border-slate-200 dark:border-slate-700">
          <div class="flex items-end justify-between mb-2"><div><div class="text-[10px] uppercase font-semibold text-slate-500">Similarity Index</div><div id="simVerdict" class="text-sm font-semibold">Waiting...</div></div><div id="simScore" class="text-3xl font-bold">--%</div></div>
          <div class="w-full h-2.5 bg-slate-200 dark:bg-slate-700 rounded-full overflow-hidden"><div id="simBar" class="h-full bg-emerald-500 transition-all duration-500" style="width: 0%"></div></div>
        </div>
        <div id="simHighlightBox" class="hidden"><div id="simHighlighted" class="p-3 rounded-xl bg-white dark:bg-slate-950 border border-slate-200 dark:border-slate-700 text-xs whitespace-pre-wrap"></div></div>
        <div id="simAcademicList" class="space-y-2 text-xs">No check run yet.</div>
      </div>
    </section>
  </main>

  <!-- TOOL 6: TRANSLATOR (CYAN/SKY) -->
  <main id="toolTrans" class="hidden flex-1 max-w-6xl w-full mx-auto p-3 sm:p-4 flex flex-col gap-4">
    <div class="bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 shadow-sm overflow-hidden">
      <div class="p-3 border-b border-slate-100 dark:border-slate-800 bg-sky-50/70 dark:bg-sky-950/20 flex flex-wrap items-center justify-between gap-2 text-xs">
        <div class="flex items-center gap-2 flex-1 min-w-[240px]">
          <select id="transSource" class="flex-1 border border-sky-200 dark:border-sky-800 rounded-lg px-2.5 py-1.5 bg-white dark:bg-slate-800 font-medium">
            <option value="Auto-Detect" selected>Auto-Detect</option><option>English</option><option>Hindi</option><option>Hinglish</option><option>Urdu</option><option>Sanskrit</option><option>Bengali</option><option>Tamil</option><option>Telugu</option><option>Marathi</option><option>Spanish</option><option>French</option><option>German</option><option>Arabic</option><option>Chinese</option><option>Japanese</option><option>Russian</option>
          </select>
          <button onclick="swapLangs()" title="Swap languages" class="px-2.5 py-1.5 rounded-lg bg-white dark:bg-slate-800 border border-sky-200 dark:border-sky-800 hover:bg-sky-100 font-bold">⇄</button>
          <select id="transTarget" class="flex-1 border border-sky-200 dark:border-sky-800 rounded-lg px-2.5 py-1.5 bg-white dark:bg-slate-800 font-medium">
            <option value="Hindi" selected>Hindi</option><option>English</option><option>Hinglish</option><option>Urdu</option><option>Sanskrit</option><option>Bengali</option><option>Tamil</option><option>Telugu</option><option>Marathi</option><option>Spanish</option><option>French</option><option>German</option><option>Arabic</option><option>Chinese</option><option>Japanese</option><option>Russian</option>
          </select>
        </div>
        <select id="transTone" class="border border-sky-200 dark:border-sky-800 rounded-lg px-2.5 py-1.5 bg-white dark:bg-slate-800">
          <option value="natural" selected>Natural</option><option value="formal academic">Formal / Academic</option><option value="simple">Simple & Easy</option>
        </select>
      </div>
      <div class="grid grid-cols-1 lg:grid-cols-2 divide-y lg:divide-y-0 lg:divide-x divide-slate-100 dark:divide-slate-800">
        <div class="flex flex-col">
          <textarea id="transInput" rows="9" oninput="updateStats('transInput', 'transStats')" placeholder="Enter text in any language..." class="flex-1 w-full p-4 text-sm leading-relaxed resize-none bg-transparent focus:outline-none"></textarea>
          <div class="px-4 py-2 border-t border-slate-100 dark:border-slate-800 flex items-center justify-between text-[11px] text-slate-400">
            <span id="transStats">0 words • 0 min read</span>
            <button onclick="runTranslate()" id="transBtn" class="px-5 py-2 rounded-xl bg-sky-600 hover:bg-sky-700 text-white text-xs font-semibold">Translate</button>
          </div>
        </div>
        <div class="flex flex-col bg-slate-50/40 dark:bg-slate-950/30">
          <div id="transOutput" class="flex-1 p-4 text-sm leading-relaxed whitespace-pre-wrap min-h-[200px]">Translation will appear here.</div>
          <div id="transTranslit" class="hidden px-4 pb-2 text-xs italic text-slate-500"></div>
          <div class="px-4 py-2 border-t border-slate-100 dark:border-slate-800 flex items-center justify-between text-[11px] text-slate-500">
            <span id="transMeta"></span>
            <div class="flex gap-2">
              <button onclick="sendToParaphraser('transOutput', true)" class="px-3 py-1 rounded-lg border border-emerald-300 text-emerald-700 dark:text-emerald-300">Paraphrase</button>
              <button onclick="copyText('transOutput', this)" class="px-3.5 py-1 rounded-lg bg-slate-800 text-white">Copy</button>
            </div>
          </div>
        </div>
      </div>
    </div>
  </main>

  <!-- TOOL 7: CALCULATOR (TEAL) -->
  <main id="toolCalc" class="hidden flex-1 max-w-3xl w-full mx-auto p-3 sm:p-4 flex flex-col gap-4">
    <div class="bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 shadow-sm overflow-hidden">
      <div class="p-3 border-b border-slate-100 dark:border-slate-800 bg-teal-50/70 dark:bg-teal-950/20 flex items-center gap-2 text-xs font-semibold">
        <button onclick="switchCalc('sci', this)" class="c-tab px-3 py-1.5 rounded-lg bg-teal-600 text-white">Scientific</button>
        <button onclick="switchCalc('age', this)" class="c-tab px-3 py-1.5 rounded-lg bg-white dark:bg-slate-800 text-slate-600 dark:text-slate-300">Age Calculator</button>
        <button onclick="switchCalc('pct', this)" class="c-tab px-3 py-1.5 rounded-lg bg-white dark:bg-slate-800 text-slate-600 dark:text-slate-300">% & CGPA</button>
      </div>

      <!-- Scientific -->
      <div id="calcSci" class="p-4 space-y-3">
        <input id="calcExpr" type="text" placeholder="0" onkeydown="if(event.key==='Enter') evalCalc()"
          class="w-full p-4 text-right text-2xl font-mono rounded-xl bg-slate-50 dark:bg-slate-950 border border-slate-200 dark:border-slate-700 focus:outline-none" />
        <div id="calcResult" class="text-right text-xs text-teal-600 dark:text-teal-400 font-mono min-h-[16px]"></div>
        <div class="grid grid-cols-5 gap-2 text-sm font-semibold">
          <button onclick="calcAdd('sin(')" class="p-3 rounded-xl bg-teal-50 dark:bg-teal-950/40 text-teal-700 dark:text-teal-300">sin</button>
          <button onclick="calcAdd('cos(')" class="p-3 rounded-xl bg-teal-50 dark:bg-teal-950/40 text-teal-700 dark:text-teal-300">cos</button>
          <button onclick="calcAdd('tan(')" class="p-3 rounded-xl bg-teal-50 dark:bg-teal-950/40 text-teal-700 dark:text-teal-300">tan</button>
          <button onclick="calcAdd('log(')" class="p-3 rounded-xl bg-teal-50 dark:bg-teal-950/40 text-teal-700 dark:text-teal-300">log</button>
          <button onclick="calcClear()" class="p-3 rounded-xl bg-rose-100 dark:bg-rose-950/60 text-rose-700 dark:text-rose-300">C</button>

          <button onclick="calcAdd('sqrt(')" class="p-3 rounded-xl bg-teal-50 dark:bg-teal-950/40 text-teal-700 dark:text-teal-300">√</button>
          <button onclick="calcAdd('(')" class="p-3 rounded-xl bg-slate-100 dark:bg-slate-800">(</button>
          <button onclick="calcAdd(')')" class="p-3 rounded-xl bg-slate-100 dark:bg-slate-800">)</button>
          <button onclick="calcAdd('^')" class="p-3 rounded-xl bg-slate-100 dark:bg-slate-800">xʸ</button>
          <button onclick="calcBack()" class="p-3 rounded-xl bg-slate-100 dark:bg-slate-800">⌫</button>

          <button onclick="calcAdd('7')" class="p-3 rounded-xl bg-slate-50 dark:bg-slate-800/70 border border-slate-200 dark:border-slate-700">7</button>
          <button onclick="calcAdd('8')" class="p-3 rounded-xl bg-slate-50 dark:bg-slate-800/70 border border-slate-200 dark:border-slate-700">8</button>
          <button onclick="calcAdd('9')" class="p-3 rounded-xl bg-slate-50 dark:bg-slate-800/70 border border-slate-200 dark:border-slate-700">9</button>
          <button onclick="calcAdd('/')" class="p-3 rounded-xl bg-amber-100 dark:bg-amber-950/50 text-amber-800 dark:text-amber-300">÷</button>
          <button onclick="calcAdd('pi')" class="p-3 rounded-xl bg-teal-50 dark:bg-teal-950/40 text-teal-700 dark:text-teal-300">π</button>

          <button onclick="calcAdd('4')" class="p-3 rounded-xl bg-slate-50 dark:bg-slate-800/70 border border-slate-200 dark:border-slate-700">4</button>
          <button onclick="calcAdd('5')" class="p-3 rounded-xl bg-slate-50 dark:bg-slate-800/70 border border-slate-200 dark:border-slate-700">5</button>
          <button onclick="calcAdd('6')" class="p-3 rounded-xl bg-slate-50 dark:bg-slate-800/70 border border-slate-200 dark:border-slate-700">6</button>
          <button onclick="calcAdd('*')" class="p-3 rounded-xl bg-amber-100 dark:bg-amber-950/50 text-amber-800 dark:text-amber-300">×</button>
          <button onclick="calcAdd('e')" class="p-3 rounded-xl bg-teal-50 dark:bg-teal-950/40 text-teal-700 dark:text-teal-300">e</button>

          <button onclick="calcAdd('1')" class="p-3 rounded-xl bg-slate-50 dark:bg-slate-800/70 border border-slate-200 dark:border-slate-700">1</button>
          <button onclick="calcAdd('2')" class="p-3 rounded-xl bg-slate-50 dark:bg-slate-800/70 border border-slate-200 dark:border-slate-700">2</button>
          <button onclick="calcAdd('3')" class="p-3 rounded-xl bg-slate-50 dark:bg-slate-800/70 border border-slate-200 dark:border-slate-700">3</button>
          <button onclick="calcAdd('-')" class="p-3 rounded-xl bg-amber-100 dark:bg-amber-950/50 text-amber-800 dark:text-amber-300">−</button>
          <button onclick="calcAdd('ln(')" class="p-3 rounded-xl bg-teal-50 dark:bg-teal-950/40 text-teal-700 dark:text-teal-300">ln</button>

          <button onclick="calcAdd('0')" class="col-span-2 p-3 rounded-xl bg-slate-50 dark:bg-slate-800/70 border border-slate-200 dark:border-slate-700">0</button>
          <button onclick="calcAdd('.')" class="p-3 rounded-xl bg-slate-50 dark:bg-slate-800/70 border border-slate-200 dark:border-slate-700">.</button>
          <button onclick="calcAdd('+')" class="p-3 rounded-xl bg-amber-100 dark:bg-amber-950/50 text-amber-800 dark:text-amber-300">+</button>
          <button onclick="evalCalc()" class="p-3 rounded-xl bg-teal-600 hover:bg-teal-700 text-white">=</button>
        </div>
      </div>

      <!-- Age Calculator -->
      <div id="calcAge" class="hidden p-5 space-y-4">
        <div class="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
          <div><label class="block font-semibold mb-1">Date of Birth</label><input id="dobInput" type="date" class="w-full p-2.5 rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800" /></div>
          <div><label class="block font-semibold mb-1">As of Date</label><input id="asOfInput" type="date" class="w-full p-2.5 rounded-xl border border-slate-200 dark:border-slate-700 bg-slate-50 dark:bg-slate-800" /></div>
        </div>
        <button onclick="runAgeCalc()" class="px-5 py-2.5 rounded-xl bg-teal-600 text-white text-sm font-semibold">Calculate Age</button>
        <div id="ageOutput" class="p-4 rounded-xl bg-teal-50/60 dark:bg-teal-950/20 border border-teal-200 dark:border-teal-800 text-sm hidden"></div>
      </div>

      <!-- Percentage & CGPA -->
      <div id="calcPct" class="hidden p-5 space-y-4 text-xs">
        <div class="p-4 rounded-xl bg-slate-50 dark:bg-slate-800/60 border border-slate-200 dark:border-slate-700 space-y-2">
          <div class="font-semibold text-sm">Percentage of Number</div>
          <div class="flex flex-wrap items-center gap-2">
            <span>What is</span><input id="pctVal" type="number" placeholder="15" class="w-20 p-2 rounded-lg border dark:bg-slate-900 dark:border-slate-700" /><span>% of</span>
            <input id="pctOf" type="number" placeholder="500" class="w-24 p-2 rounded-lg border dark:bg-slate-900 dark:border-slate-700" />
            <button onclick="runPct()" class="px-4 py-2 rounded-lg bg-teal-600 text-white font-semibold">=</button>
            <span id="pctOut" class="font-bold text-base text-teal-700 dark:text-teal-300"></span>
          </div>
        </div>
        <div class="p-4 rounded-xl bg-slate-50 dark:bg-slate-800/60 border border-slate-200 dark:border-slate-700 space-y-2">
          <div class="font-semibold text-sm">CGPA ↔ Percentage (9.5× formula)</div>
          <div class="flex flex-wrap items-center gap-2">
            <input id="cgpaVal" type="number" step="0.01" placeholder="e.g. 8.2" class="w-28 p-2 rounded-lg border dark:bg-slate-900 dark:border-slate-700" />
            <button onclick="cgpaToPct()" class="px-4 py-2 rounded-lg bg-teal-600 text-white font-semibold">CGPA → %</button>
            <button onclick="pctToCgpa()" class="px-4 py-2 rounded-lg bg-slate-700 text-white font-semibold">% → CGPA</button>
            <span id="cgpaOut" class="font-bold text-base text-teal-700 dark:text-teal-300"></span>
          </div>
        </div>
      </div>
    </div>
  </main>

  <!-- TOOL 8: DICTIONARY (ORANGE) -->
  <main id="toolDict" class="hidden flex-1 max-w-4xl w-full mx-auto p-3 sm:p-4 flex flex-col gap-4">
    <div class="bg-white dark:bg-slate-900 rounded-2xl border border-slate-200 dark:border-slate-800 shadow-sm overflow-hidden">
      <div class="p-3 border-b border-slate-100 dark:border-slate-800 bg-orange-50/70 dark:bg-orange-950/20 flex flex-col sm:flex-row gap-2">
        <input id="dictWord" type="text" onkeydown="if(event.key==='Enter') runDict()" placeholder="Type any word or phrase to define & translate..."
          class="flex-1 px-3.5 py-2 text-sm rounded-xl border border-orange-200 dark:border-orange-800 bg-white dark:bg-slate-800 focus:outline-none" />
        <select id="dictLang" class="px-3 py-2 text-xs rounded-xl border border-orange-200 dark:border-orange-800 bg-white dark:bg-slate-800 font-medium">
          <option value="Hindi" selected>Translate to Hindi</option><option>English</option><option>Urdu</option><option>Sanskrit</option><option>Bengali</option><option>Spanish</option><option>French</option><option>German</option><option>Arabic</option>
        </select>
        <button onclick="runDict()" id="dictBtn" class="px-5 py-2 rounded-xl bg-orange-500 hover:bg-orange-600 text-white text-sm font-semibold">Search</button>
      </div>
      <div id="dictOutput" class="p-5 text-sm space-y-3 min-h-[220px]">
        <div class="text-slate-400">Enter a word above to see its meaning, translation, pronunciation, examples, synonyms, and antonyms.</div>
      </div>
    </div>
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
      try { const r = JSON.parse(localStorage.getItem(LEARN_KEY) || '[]'); return Array.isArray(r) ? r : []; } catch (e) { return []; }
    }
    function saveLearnedPatterns(arr) {
      const dedup = [...new Set(arr.map(x => String(x).trim()).filter(Boolean))].slice(-30);
      localStorage.setItem(LEARN_KEY, JSON.stringify(dedup));
      renderLearnedPatterns();
    }
    function clearLearnedPatterns() { if (confirm('Clear all learned rules?')) { localStorage.removeItem(LEARN_KEY); renderLearnedPatterns(); } }
    function renderLearnedPatterns() {
      const arr = getLearnedPatterns();
      document.getElementById('memoryBadge').textContent = `🧠 ${arr.length} rule${arr.length === 1 ? '' : 's'}`;
      document.getElementById('learnedList').innerHTML = arr.length === 0
        ? '<span class="text-slate-400">No patterns learned yet.</span>'
        : arr.map(r => `<div class="px-2 py-1 rounded-lg bg-indigo-50 dark:bg-indigo-950/50 border border-indigo-100 dark:border-indigo-900">• ${escapeHtml(r)}</div>`).join('');
    }
    async function runLearn() {
      const flagged_text = document.getElementById('learnInput').value.trim();
      if (!flagged_text) return alert('Paste highlighted text first.');
      const btn = document.getElementById('learnBtn'); btn.disabled = true; btn.textContent = 'Learning...';
      try {
        const res = await fetch('/api/learn-patterns', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ flagged_text, report_type: document.getElementById('learnType').value }) });
        const d = await res.json();
        if (!res.ok) throw new Error(d.detail || 'Error');
        saveLearnedPatterns([...getLearnedPatterns(), ...(d.avoid_phrases || []).map(p => `Avoid: "${p}"`), ...(d.structural_habits || []).map(h => `Habit: ${h}`), ...(d.rewrite_rules || [])]);
        document.getElementById('learnInput').value = '';
      } catch (e) { alert('Error: ' + e.message); } finally { btn.disabled = false; btn.textContent = 'Learn Patterns'; }
    }

    function updateStats(inputId, statsId) {
      const txt = document.getElementById(inputId).value.trim();
      const words = txt ? txt.split(/\\s+/).length : 0;
      document.getElementById(statsId).textContent = `${words} word${words === 1 ? '' : 's'} • ${words === 0 ? 0 : Math.ceil(words / 200)} min read`;
    }
    function copyText(elId, btn) {
      navigator.clipboard.writeText(document.getElementById(elId).innerText);
      const o = btn.textContent; btn.textContent = 'Copied ✓'; setTimeout(() => btn.textContent = o, 1200);
    }
    function escapeHtml(s) { return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;'); }
    function formatMarkdownItalics(str) { return escapeHtml(str).replace(/\\*\\*([^*]+)\\*\\*/g, '<strong>$1</strong>').replace(/\\*([^*]+)\\*/g, '<em>$1</em>'); }

    function switchTool(tool) {
      const tabs = {
        paraphrase: ['toolParaphrase', 'tabParaphrase', 'bg-emerald-600'],
        grammar: ['toolGrammar', 'tabGrammar', 'bg-blue-600'],
        detect: ['toolDetect', 'tabDetect', 'bg-amber-500'],
        cite: ['toolCite', 'tabCite', 'bg-purple-600'],
        sim: ['toolSim', 'tabSim', 'bg-rose-600'],
        trans: ['toolTrans', 'tabTrans', 'bg-sky-600'],
        calc: ['toolCalc', 'tabCalc', 'bg-teal-600'],
        dict: ['toolDict', 'tabDict', 'bg-orange-500'],
      };
      Object.entries(tabs).forEach(([key, [mainId, tabId, activeColor]]) => {
        const active = key === tool;
        document.getElementById(mainId).classList.toggle('hidden', !active);
        document.getElementById(tabId).className = active
          ? `flex items-center gap-1.5 px-3 py-1.5 rounded-xl ${activeColor} text-white shadow-sm whitespace-nowrap transition`
          : 'flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-slate-100 dark:bg-slate-800 text-slate-600 dark:text-slate-300 hover:bg-slate-200 dark:hover:bg-slate-700 whitespace-nowrap transition';
      });
    }

    function sendToParaphraser(elId, isDiv = false) {
      const val = (isDiv ? document.getElementById(elId).innerText : document.getElementById(elId).value).trim();
      if (!val) return alert('Nothing to send yet.');
      document.getElementById('inputText').value = val;
      updateStats('inputText', 'paraStats');
      switchTool('paraphrase');
    }

    function getProfiles() { try { const r = localStorage.getItem(STORAGE_KEY); if (r) return JSON.parse(r); } catch (e) {} return { "General": "", "Chemistry": "", "Biology": "", "Electrical Engineering": "" }; }
    function saveProfiles(p) { try { localStorage.setItem(STORAGE_KEY, JSON.stringify(p)); } catch (e) {} }
    function initSubjects() {
      const p = getProfiles(); const sel = document.getElementById('subjectSelect'); const cur = sel.value || 'General'; sel.innerHTML = '';
      Object.keys(p).forEach(s => { const o = document.createElement('option'); o.value = s; o.textContent = s; sel.appendChild(o); });
      if (p[cur] !== undefined) sel.value = cur; loadSubjectSample();
    }
    function loadSubjectSample() { document.getElementById('styleSample').value = getProfiles()[document.getElementById('subjectSelect').value] || ''; }
    function saveSubjectSample() {
      const p = getProfiles(); p[document.getElementById('subjectSelect').value] = document.getElementById('styleSample').value; saveProfiles(p);
      const n = document.getElementById('saveNote'); n.classList.remove('hidden'); setTimeout(() => n.classList.add('hidden'), 1200);
    }
    function addNewSubject() {
      const name = prompt('Enter new subject name:'); if (!name || !name.trim()) return;
      const p = getProfiles(); p[name.trim()] = p[name.trim()] || ''; saveProfiles(p); initSubjects(); document.getElementById('subjectSelect').value = name.trim(); loadSubjectSample();
    }

    async function checkStatus() {
      try {
        const d = await (await fetch('/api/status')).json();
        document.getElementById('statusBadge').textContent = 'Ready • ' + ([d.gemini_ready ? 'Gemini' : null, d.groq_ready ? 'Groq' : null].filter(Boolean).join(' + ') || 'No Key');
      } catch (e) { document.getElementById('statusBadge').textContent = 'Offline'; }
    }

    // Set default As-Of date for Age calculator
    document.getElementById('asOfInput').valueAsDate = new Date();
    initSubjects(); renderLearnedPatterns(); checkStatus();

    function setMode(mode, btn) {
      currentMode = mode;
      document.querySelectorAll('.m-btn').forEach(b => b.className = 'm-btn px-2.5 py-1 rounded-full bg-white dark:bg-slate-800 border border-slate-200 dark:border-slate-700');
      btn.className = mode === 'my_style' ? 'm-btn px-2.5 py-1 rounded-full bg-indigo-600 text-white font-medium' : 'm-btn px-2.5 py-1 rounded-full bg-emerald-600 text-white font-medium';
      document.getElementById('styleBox').classList.toggle('hidden', mode !== 'my_style');
    }

    async function runParaphrase() {
      const text = document.getElementById('inputText').value.trim(); if (!text) return alert('Paste text first.');
      const btn = document.getElementById('runBtn'); const out = document.getElementById('outputBox'); btn.disabled = true; btn.textContent = 'Working...'; out.textContent = 'Rewriting...';
      try {
        const res = await fetch('/api/paraphrase', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({
          text, mode: currentMode, synonym_level: document.getElementById('synLevel').value,
          freeze_words: (document.getElementById('freezeWords').value || '').split(',').map(s => s.trim()).filter(Boolean),
          custom_style: document.getElementById('styleSample').value || '', subject: document.getElementById('subjectSelect').value || 'General',
          hindi_to_english: document.getElementById('hindiToggle').checked, avoid_patterns: document.getElementById('useMemoryToggle').checked ? getLearnedPatterns() : []
        })});
        const d = await res.json(); if (!res.ok) throw new Error(d.detail || 'Error');
        out.textContent = d.paraphrased_text;
        document.getElementById('metaInfo').textContent = `${d.provider} • Changed ${d.change_percent}%${d.applied_rules ? ' • 🧠 ' + d.applied_rules : ''}`;
      } catch (e) { out.textContent = 'Error: ' + e.message; } finally { btn.disabled = false; btn.textContent = 'Paraphrase'; }
    }

    async function runGrammar() {
      const text = document.getElementById('grammarInput').value.trim(); if (!text) return alert('Paste text first.');
      const btn = document.getElementById('grammarBtn'); btn.disabled = true; btn.textContent = 'Checking...';
      try {
        const res = await fetch('/api/grammar', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text, style: document.getElementById('grammarStyle').value }) });
        const d = await res.json(); if (!res.ok) throw new Error(d.detail || 'Error');
        document.getElementById('grammarOutput').textContent = d.corrected_text;
        document.getElementById('grammarMeta').textContent = `${d.provider} • ${(d.issues || []).length} fixes`;
        document.getElementById('issuesList').innerHTML = (d.issues || []).length === 0 ? '<div class="p-2 rounded bg-emerald-50 text-emerald-700">No major issues found!</div>' : d.issues.map(i => `<div class="p-2 rounded-lg bg-white dark:bg-slate-900 border dark:border-slate-700"><span class="px-1.5 py-0.5 rounded bg-blue-100 text-blue-800 text-[10px] font-semibold mr-1">${i.type || 'Fix'}</span><span class="line-through text-rose-600">${i.original || ''}</span> → <span class="font-semibold text-emerald-700">${i.fix || ''}</span><div class="text-[11px] text-slate-500 mt-0.5">${i.reason || ''}</div></div>`).join('');
      } catch (e) { document.getElementById('grammarOutput').textContent = 'Error: ' + e.message; } finally { btn.disabled = false; btn.textContent = 'Check Grammar'; }
    }

    async function runDetect() {
      const text = document.getElementById('detectInput').value.trim(); if (!text) return alert('Paste text first.');
      const btn = document.getElementById('detectBtn'); btn.disabled = true; btn.textContent = 'Scanning...';
      try {
        const res = await fetch('/api/detect', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text }) });
        const d = await res.json(); if (!res.ok) throw new Error(d.detail || 'Error');
        document.getElementById('detectScore').textContent = d.ai_score + '%';
        document.getElementById('detectVerdict').textContent = d.verdict;
        const bar = document.getElementById('detectBar'); bar.style.width = d.ai_score + '%';
        bar.className = 'h-full transition-all duration-500 ' + (d.ai_score < 35 ? 'bg-emerald-500' : d.ai_score < 65 ? 'bg-amber-500' : 'bg-rose-500');
        document.getElementById('detectSummary').textContent = d.summary || '';
        document.getElementById('detectStats').innerHTML = `<span>Avg len: <b>${d.avg_sentence_len}</b></span><span>Burstiness SD: <b>${d.burstiness_std}</b></span>`;
        document.getElementById('detectMeta').textContent = d.provider;
        document.getElementById('flaggedList').innerHTML = (d.flagged_sentences || []).length === 0 ? '<div class="p-2 rounded bg-emerald-50 text-emerald-700">No strongly AI-like sentences flagged.</div>' : d.flagged_sentences.map(f => `<div class="p-2 rounded-lg bg-rose-50 dark:bg-rose-950/40 border border-rose-200"><div class="italic">"${f.sentence || ''}"</div><div class="text-[11px] text-rose-700">${f.reason || ''}</div></div>`).join('');
        const tips = d.tips || []; document.getElementById('tipsBox').classList.toggle('hidden', tips.length === 0); document.getElementById('tipsList').innerHTML = tips.map(t => `<li>${t}</li>`).join('');
      } catch (e) { document.getElementById('detectVerdict').textContent = 'Error: ' + e.message; } finally { btn.disabled = false; btn.textContent = 'Scan Text'; }
    }

    async function runCite() {
      const source_text = document.getElementById('citeInput').value.trim(); if (!source_text) return alert('Paste paper details first.');
      const style = document.getElementById('citeStyle').value; const btn = document.getElementById('citeBtn'); btn.disabled = true; btn.textContent = 'Formatting...';
      try {
        const res = await fetch('/api/cite', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ source_text, style }) });
        const d = await res.json(); if (!res.ok) throw new Error(d.detail || 'Error');
        document.getElementById('citeSelectedLabel').textContent = style;
        document.getElementById('citeSelected').innerHTML = formatMarkdownItalics(d.selected_reference || '');
        document.getElementById('citeInText').textContent = d.in_text || '--';
        document.getElementById('citeMeta').textContent = d.provider;
        const note = document.getElementById('citeNote'); note.textContent = d.note ? 'Note: ' + d.note : ''; note.classList.toggle('hidden', !d.note);
        document.getElementById('citeAllList').innerHTML = Object.entries(d.all_formats || {}).map(([k, v]) => `<div class="p-2.5 rounded-xl bg-slate-50 dark:bg-slate-800/60 border dark:border-slate-700"><div class="flex justify-between mb-1"><span class="font-semibold text-purple-700 dark:text-purple-300">${k}</span><button onclick="navigator.clipboard.writeText(this.parentElement.nextElementSibling.innerText)" class="text-[10px] px-2 py-0.5 rounded bg-white dark:bg-slate-700 border">Copy</button></div><div class="whitespace-pre-wrap text-[12px]">${formatMarkdownItalics(v)}</div></div>`).join('');
      } catch (e) { document.getElementById('citeSelected').textContent = 'Error: ' + e.message; } finally { btn.disabled = false; btn.textContent = 'Generate Citation'; }
    }

    function renderHighlightedDraft(draft, spans) {
      if (!spans || !spans.length) return escapeHtml(draft);
      let out = '', pos = 0;
      for (const [s, e] of spans) { out += escapeHtml(draft.slice(pos, s)) + `<mark class="bg-rose-200 dark:bg-rose-900/70 px-0.5 rounded">${escapeHtml(draft.slice(s, e))}</mark>`; pos = e; }
      return out + escapeHtml(draft.slice(pos));
    }
    async function runSimilarity() {
      const draft = document.getElementById('simDraft').value.trim(); if (!draft) return alert('Paste draft first.');
      const btn = document.getElementById('simBtn'); btn.disabled = true; btn.textContent = 'Checking...';
      try {
        const res = await fetch('/api/similarity', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ draft, source: document.getElementById('simSource').value.trim(), check_web: document.getElementById('simCheckWeb').checked }) });
        const d = await res.json(); if (!res.ok) throw new Error(d.detail || 'Error');
        const s = d.overall_similarity || 0; document.getElementById('simScore').textContent = s + '%'; document.getElementById('simVerdict').textContent = d.verdict;
        const bar = document.getElementById('simBar'); bar.style.width = Math.min(100, s) + '%'; bar.className = 'h-full transition-all ' + (s < 15 ? 'bg-emerald-500' : s < 30 ? 'bg-amber-500' : 'bg-rose-500');
        document.getElementById('simHighlightBox').classList.toggle('hidden', !d.local_comparison);
        if (d.local_comparison) document.getElementById('simHighlighted').innerHTML = renderHighlightedDraft(draft, d.local_comparison.char_spans || []);
        const ms = d.academic_matches || [];
        document.getElementById('simAcademicList').innerHTML = ms.length === 0 ? '<div class="p-2 rounded bg-emerald-50 text-emerald-700">No strong matches found in OpenAlex or Crossref.</div>' : ms.map(m => `<div class="p-2.5 rounded-xl bg-rose-50/60 dark:bg-rose-950/30 border border-rose-200"><div class="flex justify-between gap-2"><a href="${m.url || '#'}" target="_blank" class="font-semibold text-rose-800 dark:text-rose-200 hover:underline">${escapeHtml(m.title)}</a><span class="px-1.5 py-0.5 rounded bg-rose-600 text-white text-[10px] font-bold">${m.similarity_percent}%</span></div><div class="text-[11px] text-slate-500">${escapeHtml(m.authors)} ${m.year ? '(' + m.year + ')' : ''} • ${m.source}</div></div>`).join('');
      } catch (e) { document.getElementById('simVerdict').textContent = 'Error: ' + e.message; } finally { btn.disabled = false; btn.textContent = 'Check Similarity'; }
    }

    // TRANSLATOR
    function swapLangs() {
      const s = document.getElementById('transSource'), t = document.getElementById('transTarget');
      if (s.value === 'Auto-Detect') return;
      const tmp = s.value; s.value = t.value; t.value = tmp;
    }
    async function runTranslate() {
      const text = document.getElementById('transInput').value.trim(); if (!text) return alert('Enter text to translate.');
      const btn = document.getElementById('transBtn'); btn.disabled = true; btn.textContent = 'Translating...';
      try {
        const res = await fetch('/api/translate', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ text, source_lang: document.getElementById('transSource').value, target_lang: document.getElementById('transTarget').value, tone: document.getElementById('transTone').value }) });
        const d = await res.json(); if (!res.ok) throw new Error(d.detail || 'Error');
        document.getElementById('transOutput').textContent = d.translated_text;
        const tl = document.getElementById('transTranslit'); tl.textContent = d.transliteration || ''; tl.classList.toggle('hidden', !d.transliteration);
        document.getElementById('transMeta').textContent = `${d.detected_language} • ${d.provider}`;
      } catch (e) { document.getElementById('transOutput').textContent = 'Error: ' + e.message; } finally { btn.disabled = false; btn.textContent = 'Translate'; }
    }

    // CALCULATOR
    function switchCalc(tab, btn) {
      ['sci', 'age', 'pct'].forEach(k => document.getElementById('calc' + k.charAt(0).toUpperCase() + k.slice(1)).classList.toggle('hidden', k !== tab));
      document.querySelectorAll('.c-tab').forEach(b => b.className = 'c-tab px-3 py-1.5 rounded-lg bg-white dark:bg-slate-800 text-slate-600 dark:text-slate-300');
      btn.className = 'c-tab px-3 py-1.5 rounded-lg bg-teal-600 text-white';
    }
    function calcAdd(v) { document.getElementById('calcExpr').value += v; }
    function calcClear() { document.getElementById('calcExpr').value = ''; document.getElementById('calcResult').textContent = ''; }
    function calcBack() { const el = document.getElementById('calcExpr'); el.value = el.value.slice(0, -1); }
    function evalCalc() {
      const raw = document.getElementById('calcExpr').value.trim(); if (!raw) return;
      try {
        const expr = raw
          .replace(/\\^/g, '**')
          .replace(/\\bpi\\b/gi, 'Math.PI')
          .replace(/\\be\\b/g, 'Math.E')
          .replace(/sin\\(/gi, 'Math.sin(')
          .replace(/cos\\(/gi, 'Math.cos(')
          .replace(/tan\\(/gi, 'Math.tan(')
          .replace(/log\\(/gi, 'Math.log10(')
          .replace(/ln\\(/gi, 'Math.log(')
          .replace(/sqrt\\(/gi, 'Math.sqrt(');
        if (!/^[0-9+\\-*/().,\\sMathPIEsincoaglrq*]+$/.test(expr)) throw new Error('Invalid characters');
        const val = Function('"use strict";return (' + expr + ')')();
        document.getElementById('calcResult').textContent = '= ' + Number(val.toPrecision(12));
        document.getElementById('calcExpr').value = String(Number(val.toPrecision(12)));
      } catch (e) { document.getElementById('calcResult').textContent = 'Error in expression'; }
    }
    function runAgeCalc() {
      const dobVal = document.getElementById('dobInput').value, asOfVal = document.getElementById('asOfInput').value;
      if (!dobVal || !asOfVal) return alert('Select both dates.');
      const dob = new Date(dobVal), now = new Date(asOfVal);
      if (dob > now) return alert('Date of birth must be before As-Of date.');
      let y = now.getFullYear() - dob.getFullYear(), m = now.getMonth() - dob.getMonth(), d = now.getDate() - dob.getDate();
      if (d < 0) { m--; d += new Date(now.getFullYear(), now.getMonth(), 0).getDate(); }
      if (m < 0) { y--; m += 12; }
      const totalDays = Math.floor((now - dob) / 86400000);
      const nextBday = new Date(now.getFullYear(), dob.getMonth(), dob.getDate());
      if (nextBday < now) nextBday.setFullYear(now.getFullYear() + 1);
      const daysToBday = Math.ceil((nextBday - now) / 86400000);
      const out = document.getElementById('ageOutput'); out.classList.remove('hidden');
      out.innerHTML = `<div class="text-lg font-bold text-teal-800 dark:text-teal-200">${y} Years, ${m} Months, ${d} Days</div><div class="text-xs text-slate-500 mt-1">Total days lived: <b>${totalDays.toLocaleString()}</b> • Next birthday in <b>${daysToBday}</b> days</div>`;
    }
    function runPct() {
      const p = parseFloat(document.getElementById('pctVal').value), of = parseFloat(document.getElementById('pctOf').value);
      if (isNaN(p) || isNaN(of)) return;
      document.getElementById('pctOut').textContent = (p / 100 * of).toFixed(2);
    }
    function cgpaToPct() { const c = parseFloat(document.getElementById('cgpaVal').value); if (!isNaN(c)) document.getElementById('cgpaOut').textContent = (c * 9.5).toFixed(2) + '%'; }
    function pctToCgpa() { const p = parseFloat(document.getElementById('cgpaVal').value); if (!isNaN(p)) document.getElementById('cgpaOut').textContent = (p / 9.5).toFixed(2) + ' CGPA'; }

    // DICTIONARY
    async function runDict() {
      const word = document.getElementById('dictWord').value.trim(); if (!word) return alert('Enter a word.');
      const btn = document.getElementById('dictBtn'), out = document.getElementById('dictOutput'); btn.disabled = true; btn.textContent = '...'; out.innerHTML = '<div class="text-slate-400">Looking up...</div>';
      try {
        const res = await fetch('/api/dictionary', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ word, target_lang: document.getElementById('dictLang').value }) });
        const d = await res.json(); if (!res.ok) throw new Error(d.detail || 'Error');
        out.innerHTML = `
          <div class="flex flex-wrap items-baseline gap-2">
            <h3 class="text-2xl font-bold text-slate-900 dark:text-white">${escapeHtml(d.word)}</h3>
            ${d.pronunciation ? `<span class="text-sm text-orange-600 dark:text-orange-400">/${escapeHtml(d.pronunciation)}/</span>` : ''}
            ${d.part_of_speech ? `<span class="text-xs px-2 py-0.5 rounded-full bg-orange-100 dark:bg-orange-950/60 text-orange-800 dark:text-orange-300">${escapeHtml(d.part_of_speech)}</span>` : ''}
          </div>
          ${d.translation ? `<div class="p-3 rounded-xl bg-orange-50 dark:bg-orange-950/30 border border-orange-200 dark:border-orange-800 text-base font-semibold text-orange-900 dark:text-orange-200">${escapeHtml(d.translation)}</div>` : ''}
          ${(d.definitions || []).length ? `<div><div class="text-xs font-semibold uppercase text-slate-500 mb-1">Definitions</div><ul class="list-disc pl-5 space-y-1">${d.definitions.map(x => `<li>${escapeHtml(x)}</li>`).join('')}</ul></div>` : ''}
          ${(d.examples || []).length ? `<div><div class="text-xs font-semibold uppercase text-slate-500 mb-1">Examples</div><ul class="list-disc pl-5 space-y-1 italic text-slate-600 dark:text-slate-300">${d.examples.map(x => `<li>"${escapeHtml(x)}"</li>`).join('')}</ul></div>` : ''}
          <div class="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-2">
            ${(d.synonyms || []).length ? `<div><div class="text-xs font-semibold uppercase text-slate-500 mb-1">Synonyms</div><div class="flex flex-wrap gap-1.5">${d.synonyms.map(x => `<span class="px-2 py-0.5 rounded-lg bg-emerald-50 dark:bg-emerald-950/40 text-emerald-700 dark:text-emerald-300 text-xs">${escapeHtml(x)}</span>`).join('')}</div></div>` : ''}
            ${(d.antonyms || []).length ? `<div><div class="text-xs font-semibold uppercase text-slate-500 mb-1">Antonyms</div><div class="flex flex-wrap gap-1.5">${d.antonyms.map(x => `<span class="px-2 py-0.5 rounded-lg bg-rose-50 dark:bg-rose-950/40 text-rose-700 dark:text-rose-300 text-xs">${escapeHtml(x)}</span>`).join('')}</div></div>` : ''}
          </div>
          <div class="text-[11px] text-slate-400 pt-2">${d.provider}</div>`;
      } catch (e) { out.innerHTML = `<div class="text-rose-600">Error: ${escapeHtml(e.message)}</div>`; } finally { btn.disabled = false; btn.textContent = 'Search'; }
    }
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
async def home():
    return HTMLResponse(content=UI_HTML)
