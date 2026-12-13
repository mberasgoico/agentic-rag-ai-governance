"""Offline fakes so the whole pipeline can be tested without network, model downloads or API keys.

- requests.get serves small synthetic PDFs/markdown, including the failure modes seen in practice
  (EUR-Lex answering with an HTML bot-check page; one document failing to download entirely).
- SentenceTransformer is replaced by a deterministic bag-of-words hashing embedder.
- openai.OpenAI is replaced by a scripted "Gemini" that returns real openai response objects, attaches
  thought signatures to tool calls, and injects 503 overloads, a 429 rate limit, and unsupported options.
"""
import hashlib
import json
import os
import random
import re
import sys
import types

import httpx
import numpy as np
import openai
import pytest
from openai.types.chat import ChatCompletion
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")   # no telemetry / version checks: tests stay offline
os.environ.setdefault("HF_HUB_OFFLINE", "1")

# ---------------------------------------------------------------- synthetic documents
TOPICS = {
    "eu_ai_act": "prohibited practices social scoring subliminal manipulation fines penalties general-purpose AI models systemic risk obligations high-risk",
    "eu_ai_omnibus": "amendment simplification postpone application dates high-risk requirements digital omnibus",
    "nist_ai_rmf": "govern map measure manage trustworthy valid reliable safe secure resilient",
    "nist_genai_profile": "confabulation generative AI risk CBRN information actions",
    "gpt4o_system_card": "unauthorized voice generation speaker identification persuasion preparedness scorecard red teaming",
    "claude3_model_card": "Opus Sonnet Haiku AI Safety Level responsible scaling policy red teaming vision",
    "llama3_model_card": "GPU hours CO2 pretraining 8B 70B intended use out-of-scope",
}
URL_KEYS = {"eu_ai_act": "2024/1689", "eu_ai_omnibus": "202601744", "nist_ai_rmf": "100-1",
            "nist_genai_profile": "600-1", "claude3_model_card": "Claude-3-Model-Card",
            "llama3_model_card": "MODEL_CARD.md"}
FILLER = "the of and to in system model data shall provider document section".split()


def make_text(rng, doc, n):
    t = TOPICS[doc].split()
    return " ".join(rng.choice(t if rng.random() < .3 else FILLER) for _ in range(n))


def make_pdf(rng, path, doc, pages=8):
    c = canvas.Canvas(str(path), pagesize=A4)
    for i in range(1, pages + 1):
        c.drawString(40, 810, "EN OJ L, 12.7.2024")                                     # running header
        words = make_text(rng, doc, 260).split()
        for j, y in zip(range(0, len(words), 12), range(780, 0, -14)):
            c.drawString(40, y, " ".join(words[j:j + 12]))
        c.drawString(40, 30, f"ELI: http://data.europa.eu/eli/reg/2024/1689/oj {i}/{pages}")  # footer
        c.showPage()
    c.save()
    return path.read_bytes()


class Resp:
    def __init__(self, content, status=200):
        self.content, self.status_code = content, status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise Exception(f"HTTP {self.status_code}")


def make_fake_get(tmp_path):
    rng = random.Random(0)

    def fake_get(url, headers=None, timeout=None):
        if "legal-content" in url and "202401689" in url:
            return Resp(b"<html>bot check</html>")       # not a PDF -> next URL is tried
        if "gpt-4o-system-card" in url:
            return Resp(b"", 404)                          # this document fails entirely -> skipped
        for doc, key in URL_KEYS.items():
            if key in url:
                if doc == "llama3_model_card":
                    md = ("# Model Details\n" + make_text(rng, doc, 120)
                          + "\n<table><tr><td>7.7M GPU hours</td></tr></table>\n## Intended Use\n"
                          + make_text(rng, doc, 150) + "\n## Hardware\n![img](x.png) [link](http://a) "
                          + make_text(rng, doc, 100))
                    return Resp(md.encode())
                return Resp(make_pdf(rng, tmp_path / f"src_{doc}.pdf", doc))
        return Resp(b"", 404)
    return fake_get


# ---------------------------------------------------------------- fake embedder
class FakeST:
    def __init__(self, name):
        self.dim = 768 if "mpnet" in name else 384
        self.device = "cpu"

    def encode(self, texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False):
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for i, t in enumerate(texts):
            for w in re.findall(r"\w+", t.lower()):
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1
        return out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-9)


_st = types.ModuleType("sentence_transformers")
_st.SentenceTransformer = FakeST
sys.modules["sentence_transformers"] = _st     # installed before the code under test imports it

# ---------------------------------------------------------------- fake Gemini
API_KEY = "test-gemini-key"
SIG = {"google": {"thought_signature": "SIG123"}}
CALLS, STATE = [], {}


def err(cls, code, msg):
    return cls(msg, response=httpx.Response(code, request=httpx.Request("POST", "http://x")), body=None)


def mk(content=None, tool_calls=None):
    return ChatCompletion.model_validate({
        "id": "x", "object": "chat.completion", "created": 0, "model": "m",
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", "content": content, "tool_calls": tool_calls}}]})


def tc(i, arguments=None, **args):
    return {"id": f"call_{i}", "type": "function", "extra_content": SIG,
            "function": {"name": "search_documents", "arguments": arguments or json.dumps(args)}}


class Completions:
    def create(self, model, messages, **kw):
        CALLS.append((model, kw, messages))
        assert "temperature" not in kw, "temperature must not be set for Gemini"
        if model == "bogus-model":
            raise err(openai.NotFoundError, 404, "model not found")
        if model == "gemini-3.8-flash":
            raise err(openai.InternalServerError, 503, "This model is currently experiencing high demand.")
        if model == "gemini-3.6-flash" and STATE.get("fail36"):
            raise err(openai.InternalServerError, 503, "overloaded")
        if model == "gemini-3.6-flash" and not STATE.get("rate_limited"):
            STATE["rate_limited"] = True
            raise err(openai.RateLimitError, 429, "Resource exhausted. Please retry in 7.2s.")
        if kw.get("response_format"):
            raise err(openai.BadRequestError, 400, "response_format unsupported")
        if kw.get("tool_choice") == "none":
            raise err(openai.BadRequestError, 400, "tool_choice none unsupported")
        for m in messages:   # thought signatures must come back unchanged
            for t in (m.get("tool_calls") or []) if m.get("role") == "assistant" else []:
                assert t.get("extra_content") == SIG, f"thought signature dropped: {t}"
        if "Return JSON" in messages[0]["content"]:
            return mk('```json\n{"claims": [{"claim": "a", "supported": true}, '
                      '{"claim": "b", "supported": false}]}\n```')
        if "tools" not in kw:
            return mk("Grounded answer [eu_ai_act p. 1].")
        user_q = next(m["content"] for m in messages if m["role"] == "user")
        if messages[-1]["role"] == "tool":
            return mk(None, [tc(99, query="again")]) if "loop" in user_q else mk("Answer after tools.")
        if "Hi!" in user_q or "17%" in user_q:
            return mk("Direct answer.")
        if "Compare" in user_q:
            return mk(None, [tc(1, query="red teaming", source="OpenAI", doc_type="model_card"),
                             tc(2, query="red teaming", source="Anthropic", k=50)])
        if "2026" in user_q:
            return mk(None, [tc(3, query="application dates high-risk", source="EU", date_from="2026")])
        if "bad json" in user_q:
            return mk(None, [tc(6, arguments="{not json")])
        if "list args" in user_q:
            return mk(None, [tc(7, arguments="[1, 2]")])
        if "typo" in user_q:
            return mk(None, [tc(5, query="x", doc_type="nonsense")])
        return mk(None, [tc(4, query="confabulation", source="NIST", date_to="garbage")])


class FakeOpenAI:
    def __init__(self, api_key=None, base_url=None, max_retries=None):
        assert api_key == API_KEY and "generativelanguage" in base_url and max_retries == 0
        self.chat = types.SimpleNamespace(completions=Completions())
        self.models = types.SimpleNamespace(list=lambda: [types.SimpleNamespace(id=f"models/{m}") for m in (
            "gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-embedding-001", "gemini-3.8-live")])


@pytest.fixture
def offline(tmp_path, monkeypatch):
    """Run the code under test fully offline, in a temp dir, with instant sleeps."""
    import requests
    import time
    CALLS.clear()
    STATE.clear()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", API_KEY)
    monkeypatch.setenv("KB_DIR", str(tmp_path / "kb_docs"))
    monkeypatch.setattr(requests, "get", make_fake_get(tmp_path))
    monkeypatch.setattr(openai, "OpenAI", FakeOpenAI)
    monkeypatch.setattr(time, "sleep", lambda s: None)
    return types.SimpleNamespace(calls=CALLS, state=STATE)
