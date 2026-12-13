"""Smoke-test the demo app's core and UI handlers offline."""
import importlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "app"))


@pytest.fixture
def app(offline, tmp_path, monkeypatch):
    import rag_core
    monkeypatch.setattr(rag_core, "DATA_DIR", tmp_path / "kb")
    sys.modules.pop("app", None)            # rebuild the knowledge base inside this test's sandbox
    return importlib.import_module("app")


def test_knowledge_base(app):
    kb = app.kb
    assert len(kb.documents) == 6 and "OpenAI" not in kb.sources           # failed download skipped
    res = kb.retrieve("application dates", k=5, source="EU", date_from="2026-01-01")
    assert res and all(r["doc_id"] == "eu_ai_omnibus" for r in res)
    assert kb.retrieve("anything", k=5, doc_type="nope") == []


def test_ask_direct_and_retrieved(app):
    answer, trace, sources = app.ask("Hi! What can you do?")
    assert answer == "Direct answer." and "no retrieval" in trace and "No passages" in sources

    answer, trace, sources = app.ask("Compare red teaming across labs")
    assert answer == "Answer after tools."
    assert "Unknown source 'OpenAI'" in trace and "`source=Anthropic`" in trace
    assert "claude3_model_card" in sources


def test_agent_edge_cases(app):
    r = app.agent.run("bad json please")
    assert r["trace"][0]["query"] == "bad json please"
    r = app.agent.run("list args please")                  # arguments that parse to a non-dict
    assert r["trace"][0]["query"] == "list args please"
    r = app.agent.run("loop forever please")
    assert len(r["trace"]) == 4 and r["answer"].startswith("Grounded answer")


def test_input_validation_and_errors(app, monkeypatch):
    assert app.ask("   ")[0] == "Please type a question."
    assert "under 500 characters" in app.ask("x" * 501)[0]

    def boom(q):
        raise RuntimeError("all models down")
    monkeypatch.setattr(app.agent, "run", boom)
    assert "busy or unavailable" in app.ask("What is high-risk AI?")[0]


def test_model_fallback(app, offline):
    assert app.agent.llm.model == "gemini-3.6-flash"
    offline.state["fail36"] = True
    app.agent.llm.chat([{"role": "user", "content": "hi"}])
    assert app.agent.llm.model == "gemini-3.5-flash-lite"
