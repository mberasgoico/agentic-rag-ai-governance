"""Core of the live demo: documents -> chunks -> FAISS (metadata-filtered) -> Gemini agent.

Same pipeline as notebooks/agentic_rag_ai_governance.ipynb, packaged for a web app.
The notebook explains every step; comments here only cover what differs.
"""
import json
import logging
import os
import re
import time
from collections import Counter
from pathlib import Path

import faiss
import numpy as np
import openai
import pandas as pd
import requests
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

logging.getLogger("pypdf").setLevel(logging.ERROR)
log = logging.getLogger("rag")

# The notebook's evaluation found MiniLM retrieves at least as well as MPNet on this corpus
# (MRR 0.917 vs 0.833) while indexing ~10x faster on CPU, keeping the demo's cold start short.
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE, OVERLAP = 170, 30
DATA_DIR = Path(os.environ.get("KB_DIR", "kb_docs"))

CATALOG = [
    {"doc_id": "eu_ai_act", "title": "EU AI Act — Regulation (EU) 2024/1689",
     "source": "EU", "doc_type": "regulation", "date": "2024-07-12", "format": "pdf",
     "urls": ["https://eur-lex.europa.eu/legal-content/EN/TXT/PDF/?uri=OJ:L_202401689",
              "https://eur-lex.europa.eu/eli/reg/2024/1689/oj/eng/pdf",
              "https://data.consilium.europa.eu/doc/document/PE-24-2024-REV-1/en/pdf"]},
    {"doc_id": "eu_ai_omnibus", "title": "Digital Omnibus on AI — Regulation (EU) 2026/1744 (amends the AI Act)",
     "source": "EU", "doc_type": "regulation", "date": "2026-07-24", "format": "pdf",
     "urls": ["https://eur-lex.europa.eu/legal-content/EN/TXT/PDF/?uri=OJ:L_202601744",
              "https://eur-lex.europa.eu/eli/reg/2026/1744/oj/eng/pdf",
              "https://data.consilium.europa.eu/doc/document/PE-30-2026-INIT/en/pdf"]},
    {"doc_id": "nist_ai_rmf", "title": "NIST AI 100-1 — AI Risk Management Framework 1.0",
     "source": "NIST", "doc_type": "framework", "date": "2023-01-26", "format": "pdf",
     "urls": ["https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf"]},
    {"doc_id": "nist_genai_profile", "title": "NIST AI 600-1 — Generative AI Profile",
     "source": "NIST", "doc_type": "framework", "date": "2024-07-26", "format": "pdf",
     "urls": ["https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf"]},
    {"doc_id": "gpt4o_system_card", "title": "GPT-4o System Card",
     "source": "OpenAI", "doc_type": "model_card", "date": "2024-08-08", "format": "pdf",
     "urls": ["https://cdn.openai.com/gpt-4o-system-card.pdf"]},
    {"doc_id": "claude3_model_card", "title": "The Claude 3 Model Family — Model Card",
     "source": "Anthropic", "doc_type": "model_card", "date": "2024-03-04", "format": "pdf",
     "urls": ["https://assets.anthropic.com/m/61e7d27f8c8f5919/original/Claude-3-Model-Card.pdf",
              "https://www-cdn.anthropic.com/de8ba9b01c9ab7cbabf5c33b80b7bbc618857627/Model_Card_Claude_3.pdf"]},
    {"doc_id": "llama3_model_card", "title": "Meta Llama 3 Model Card",
     "source": "Meta", "doc_type": "model_card", "date": "2024-04-18", "format": "md",
     "urls": ["https://raw.githubusercontent.com/meta-llama/llama3/main/MODEL_CARD.md"]},
]

HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                         "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"}


# ---------------------------------------------------------------- documents -> chunks
def download(doc):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / f"{doc['doc_id']}.{doc['format']}"
    if path.exists() and path.stat().st_size > 1000:
        return path
    for url in doc["urls"]:
        try:
            r = requests.get(url, headers=HEADERS, timeout=120)
            r.raise_for_status()
            if doc["format"] == "pdf" and b"%PDF" not in r.content[:1024]:
                raise ValueError("response is not a PDF")
            path.write_bytes(r.content)
            return path
        except Exception as e:
            log.warning("%s: %s failed (%s)", doc["doc_id"], url, e)
    return None


def normalize_line(line):
    return re.sub(r"\d+", "#", line.strip())


def strip_repeated_lines(pages, min_pages=6, threshold=0.5):
    if len(pages) < min_pages:
        return pages
    counts = Counter()
    for _, text in pages:
        counts.update({normalize_line(l) for l in text.splitlines() if l.strip()})
    boiler = {l for l, c in counts.items() if c / len(pages) > threshold}
    return [(no, "\n".join(l for l in text.splitlines()
                           if l.strip() and normalize_line(l) not in boiler))
            for no, text in pages]


def clean_text(text):
    text = text.replace("­", "")
    text = re.sub(r"-\n(?=[a-z])", "", text)
    return re.sub(r"\s+", " ", text).strip()


def extract_pdf(path):
    reader = PdfReader(str(path))
    pages = [(i, page.extract_text() or "") for i, page in enumerate(reader.pages, start=1)]
    pages = strip_repeated_lines(pages)
    return [(no, clean_text(t)) for no, t in pages if len(t.split()) >= 20]


def extract_markdown(path):
    raw = path.read_text(encoding="utf-8", errors="ignore")
    raw = re.sub(r"<[^>]+>", " ", raw)
    raw = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", raw)
    raw = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", raw)
    out = []
    for i, sec in enumerate(re.split(r"\n(?=#{1,3} )", raw), start=1):
        sec = clean_text(re.sub(r"[#*`|>]+", " ", sec))
        if len(sec.split()) >= 20:
            out.append((i, sec))
    return out


def chunk_pages(pages, chunk_size=CHUNK_SIZE, overlap=OVERLAP):
    words, word_page = [], []
    for page_no, text in pages:
        w = text.split()
        words += w
        word_page += [page_no] * len(w)
    out, start = [], 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        out.append((" ".join(words[start:end]), word_page[start], word_page[end - 1]))
        if end == len(words):
            break
        start = end - overlap
    return out


# ---------------------------------------------------------------- index + filtered retrieval
class KnowledgeBase:
    def __init__(self, catalog=CATALOG, embed_model=EMBED_MODEL):
        records, self.documents = [], []
        for doc in catalog:
            path = download(doc)
            if path is None:
                log.warning("skipping %s (download failed)", doc["doc_id"])
                continue
            pages = extract_pdf(path) if doc["format"] == "pdf" else extract_markdown(path)
            unit = "p." if doc["format"] == "pdf" else "sec."
            self.documents.append({k: v for k, v in doc.items() if k != "urls"})
            for text, p0, p1 in chunk_pages(pages):
                records.append({"doc_id": doc["doc_id"], "title": doc["title"], "source": doc["source"],
                                "doc_type": doc["doc_type"], "date": doc["date"],
                                "loc": f"{unit} {p0}" if p0 == p1 else f"{unit} {p0}–{p1}", "text": text})
        if not records:
            raise RuntimeError("No documents could be downloaded.")
        self.chunks = pd.DataFrame(records)          # row position == FAISS vector id
        self.chunks["date"] = pd.to_datetime(self.chunks["date"])
        self.sources = sorted(self.chunks["source"].unique())
        self.doc_types = sorted(self.chunks["doc_type"].unique())

        self.model = SentenceTransformer(embed_model)
        emb = np.asarray(self.model.encode(self.chunks["text"].tolist(), batch_size=32,
                                           normalize_embeddings=True), dtype="float32")
        self.index = faiss.IndexFlatIP(emb.shape[1])  # inner product on unit vectors = cosine
        self.index.add(emb)
        log.info("indexed %d chunks from %d documents", len(self.chunks), len(self.documents))

    def allowed_ids(self, source=None, doc_type=None, doc_id=None, date_from=None, date_to=None):
        c = self.chunks
        mask = pd.Series(True, index=c.index)
        as_list = lambda v: [v] if isinstance(v, str) else list(v)
        if source:    mask &= c["source"].isin(as_list(source))
        if doc_type:  mask &= c["doc_type"].isin(as_list(doc_type))
        if doc_id:    mask &= c["doc_id"].isin(as_list(doc_id))
        if date_from: mask &= c["date"] >= pd.Timestamp(date_from)
        if date_to:   mask &= c["date"] <= pd.Timestamp(date_to)
        return None if mask.all() else c.index[mask].to_numpy(dtype="int64")

    def retrieve(self, query, k=5, **filters):
        qv = np.asarray(self.model.encode([query], normalize_embeddings=True), dtype="float32")
        ids = self.allowed_ids(**filters)
        if ids is None:
            scores, idx = self.index.search(qv, k)
        elif len(ids) == 0:
            return []
        else:  # filter BEFORE ranking: FAISS only scores the allowed vectors
            selector = faiss.IDSelectorBatch(ids)
            scores, idx = self.index.search(qv, min(k, len(ids)),
                                            params=faiss.SearchParameters(sel=selector))
        out = []
        for score, i in zip(scores[0], idx[0]):
            if i < 0:
                continue
            row = self.chunks.iloc[i]
            out.append({"chunk_id": int(i), "doc_id": row["doc_id"], "title": row["title"],
                        "source": row["source"], "doc_type": row["doc_type"],
                        "date": row["date"].strftime("%Y-%m-%d"), "loc": row["loc"],
                        "text": row["text"], "score": float(score)})
        return out


def ref(r):
    return f"{r['doc_id']} {r['loc']}"


# ---------------------------------------------------------------- LLM (Gemini, OpenAI-compatible API)
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
CANDIDATE_MODELS = ["gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]
MIN_INTERVAL = 4.5   # seconds between calls, to stay under free-tier requests-per-minute


class ModelUnavailable(Exception):
    pass   # a model kept failing (overloaded / server error / quota): try another one


class LLM:
    def __init__(self, api_key):
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set (add it as a secret).")
        self.client = openai.OpenAI(api_key=api_key, base_url=GEMINI_BASE_URL, max_retries=0)
        self._last_call = 0.0
        self.model = self.pick_model(CANDIDATE_MODELS)

    def call(self, max_attempts=6, **kwargs):
        server_errors = 0
        for attempt in range(1, max_attempts + 1):
            wait = MIN_INTERVAL - (time.time() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.time()
            try:
                return self.client.chat.completions.create(**kwargs)
            except openai.RateLimitError as e:
                msg = str(e)
                if "PerDay" in msg or "per day" in msg.lower():
                    raise ModelUnavailable(f"daily free-tier quota used up for {kwargs.get('model')}") from None
                hinted = re.search(r"retry in ([\d.]+)s|retryDelay\D+(\d+)s", msg)
                delay = float(next(g for g in hinted.groups() if g)) + 1 if hinted else min(60, 5 * 2 ** (attempt - 1))
                log.warning("rate-limited, waiting %.0fs (attempt %d/%d)", delay, attempt, max_attempts)
                time.sleep(delay)
            except (openai.APIConnectionError, openai.InternalServerError) as e:
                server_errors += 1
                log.warning("%s %s: %s", type(e).__name__, getattr(e, "status_code", ""), str(e)[:200])
                if server_errors >= 3:
                    raise ModelUnavailable(f"{kwargs.get('model')} keeps returning server errors") from None
                time.sleep(5 * server_errors)
        raise ModelUnavailable(f"{kwargs.get('model')} still rate-limited after {max_attempts} attempts")

    def pick_model(self, candidates):
        try:
            available = {m.id.split("/")[-1] for m in self.client.models.list()}
            ordered = [m for m in candidates if m in available] or list(candidates)
        except Exception as e:
            log.warning("could not list models (%s)", type(e).__name__)
            ordered = list(candidates)
        for m in ordered:
            try:
                self.call(model=m, messages=[{"role": "user", "content": "Reply with OK."}])
                log.info("using model %s", m)
                return m
            except (openai.NotFoundError, openai.BadRequestError, openai.PermissionDeniedError,
                    ModelUnavailable) as e:
                log.warning("skipping %s: %s", m, str(e)[:200])
        raise RuntimeError("No Gemini model answered; Google's servers may be busy, try again later.")

    def chat(self, messages, **kwargs):
        try:
            return self.call(model=self.model, messages=messages, **kwargs)
        except ModelUnavailable as e:   # overloaded mid-session: switch model and retry once
            log.warning("%s; switching model", e)
            self.model = self.pick_model([m for m in CANDIDATE_MODELS if m != self.model])
            return self.call(model=self.model, messages=messages, **kwargs)


# ---------------------------------------------------------------- agent
GEN_SYSTEM = (
    "You answer questions about AI regulation and AI model documentation. "
    "Use ONLY the context passages provided. Cite the passages you use in square brackets "
    "exactly as labelled, e.g. [eu_ai_act p. 51]. If the context does not contain the answer, "
    "say explicitly that the provided documents do not cover it; do not use outside knowledge."
)
MAX_STEPS = 4


def format_passages(results):
    return "\n\n".join(f"[{ref(r)}] (source: {r['source']}, date: {r['date']})\n{r['text']}"
                       for r in results)


def _valid_date(s):
    if not s:
        return None
    s = str(s).strip()
    if re.fullmatch(r"\d{4}", s):
        s += "-01-01"
    try:
        return pd.Timestamp(s).strftime("%Y-%m-%d")
    except Exception:
        return None


class Agent:
    def __init__(self, kb, llm):
        self.kb, self.llm = kb, llm
        catalog = "\n".join(f"- {d['doc_id']}: {d['title']} | source={d['source']} | "
                            f"type={d['doc_type']} | date={d['date']}" for d in kb.documents)
        self.system = f"""You are a research assistant with access to a private document collection about AI regulation and AI model documentation:
{catalog}

First decide whether the user's message actually needs this collection.
- Small talk, questions about yourself, arithmetic, or general knowledge unrelated to these documents: answer directly and briefly WITHOUT calling any tool.
- Anything about the content of these documents (AI regulation, risk frameworks, model/system cards, safety evaluations of these models): call `search_documents` before answering.

When searching:
- Rewrite the question into a focused search query using the terminology the documents likely use; do not just copy the user's wording.
- Use the metadata filters when the question names a publisher, a document type or a time period (e.g. "the EU" -> source="EU"; "model cards" -> doc_type="model_card"; "the 2026 amendment" -> date_from="2026-01-01").
- For comparisons across sources, search once per source.
- If results look off-topic, search again with a different query or filters.

When answering from search results: use ONLY the returned passages, cite them in square brackets exactly as labelled (e.g. [nist_ai_rmf p. 20]), and if the passages do not contain the answer, say the documents do not cover it."""
        self.tools = [{"type": "function", "function": {
            "name": "search_documents",
            "description": "Semantic search (FAISS + MiniLM embeddings) over the AI regulation and model-card "
                           "collection. Optional metadata filters restrict which chunks are ranked.",
            "parameters": {"type": "object", "properties": {
                "query": {"type": "string", "description": "Focused search query."},
                "source": {"type": "string", "enum": kb.sources, "description": "Only search this publisher."},
                "doc_type": {"type": "string", "enum": kb.doc_types, "description": "Only search this document type."},
                "date_from": {"type": "string", "description": "Only documents dated on/after YYYY-MM-DD."},
                "date_to": {"type": "string", "description": "Only documents dated on/before YYYY-MM-DD."},
                "k": {"type": "integer", "description": "Number of passages to return (1-8, default 5)."},
            }, "required": ["query"]}}}]

    def search(self, query, source=None, doc_type=None, date_from=None, date_to=None, k=5, **_ignored):
        # Validate the LLM's arguments: an unknown source/type returns nothing plus a note,
        # instead of silently searching everything.
        notes = []
        if source and source not in self.kb.sources:
            notes.append(f"Unknown source {source!r}; available sources: {self.kb.sources}.")
        if doc_type and doc_type not in self.kb.doc_types:
            notes.append(f"Unknown doc_type {doc_type!r}; available types: {self.kb.doc_types}.")
        filters = {"source": source, "doc_type": doc_type,
                   "date_from": _valid_date(date_from), "date_to": _valid_date(date_to)}
        for key, raw in (("date_from", date_from), ("date_to", date_to)):
            if raw and not filters[key]:
                notes.append(f"Ignored invalid {key} {raw!r} (use YYYY-MM-DD).")
        filters = {key: v for key, v in filters.items() if v}
        try:
            k = max(1, min(int(k), 8))
        except (TypeError, ValueError):
            k = 5
        if any(n.startswith("Unknown") for n in notes):
            return filters, [], notes
        return filters, self.kb.retrieve(str(query), k=k, **filters), notes

    def answer_from(self, question, evidence):
        if not evidence:
            return "I couldn't find relevant passages in the documents."
        msgs = [{"role": "system", "content": GEN_SYSTEM},
                {"role": "user", "content": f"Context:\n{format_passages(evidence)}\n\nQuestion: {question}"}]
        return (self.llm.chat(msgs).choices[0].message.content or "").strip()

    def run(self, question):
        messages = [{"role": "system", "content": self.system}, {"role": "user", "content": question}]
        trace, evidence, answer = [], {}, None
        for step in range(1, MAX_STEPS + 1):
            msg = self.llm.chat(messages, tools=self.tools, tool_choice="auto").choices[0].message
            if not msg.tool_calls:
                answer = (msg.content or "").strip()
                break
            # Gemini 3 attaches thought signatures to tool calls; send the turn back unchanged.
            messages.append(msg.model_dump(exclude_none=True))
            for tc in msg.tool_calls:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                if not isinstance(args, dict):
                    args = {}
                query = args.pop("query", question)
                filters, results, notes = self.search(query, **args)
                for r in results:
                    evidence[r["chunk_id"]] = r
                trace.append({"step": step, "query": query, "filters": filters,
                              "hits": [ref(r) for r in results], "notes": notes})
                content = "".join(f"NOTE: {n}\n" for n in notes) + (
                    format_passages(results) if results else "No passages matched this search.")
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": content})
        if answer is None:   # step budget used up: answer from what was retrieved
            answer = self.answer_from(question, list(evidence.values()))
        return {"question": question, "answer": answer, "trace": trace, "evidence": list(evidence.values())}
