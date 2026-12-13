"""Execute every code cell of the notebook offline and check the behaviour that matters."""
import re
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
import pytest

NOTEBOOK = Path(__file__).parents[1] / "notebooks" / "agentic_rag_ai_governance.ipynb"


@pytest.fixture
def nb(offline):
    ns = {"display": lambda x: None}
    for i, cell in enumerate(nbformat.read(NOTEBOOK, as_version=4).cells):
        if cell.cell_type != "code":
            continue
        src = "\n".join(l for l in cell.source.splitlines() if not l.lstrip().startswith("!"))  # skip pip
        exec(compile(src, f"<cell {i}>", "exec"), ns)
    ns["offline"] = offline
    return ns


def test_extraction_and_chunking(nb):
    df = nb["chunks_df"]
    assert set(df["doc_id"]) == {"eu_ai_act", "eu_ai_omnibus", "nist_ai_rmf", "nist_genai_profile",
                                 "claude3_model_card", "llama3_model_card"}   # GPT-4o card failed to download
    assert not df["text"].str.contains("OJ L, 12.7.2024").any(), "running header not stripped"
    assert not df["text"].str.contains("ELI: http").any(), "running footer not stripped"
    assert not df["text"].str.contains("<td>").any(), "HTML left in markdown extraction"


def test_retrieval_metrics_count_misses(nb):
    # A question no document can answer must lower MRR (regression test: misses used to be skipped).
    nb["RETRIEVAL_TESTS"].append(("zzz qqq xxyy", ["llama3_model_card"]))
    s, d = nb["evaluate_retrieval"]("sentence-transformers/all-MiniLM-L6-v2", k=1)
    assert d["rank"].isna().any()
    expected = d["rank"].apply(lambda r: 1 / r if pd.notna(r) else 0).mean()
    assert s["MRR"] == pytest.approx(expected) and s["MRR"] < 1


def test_filters_apply_before_ranking(nb):
    q = "risk management"
    for f in [dict(source="NIST"), dict(source="EU", date_from="2026-01-01"),
              dict(doc_type="model_card", date_to="2024-06-01")]:
        res = nb["retrieve"](q, k=8, **f)
        assert res and all(r["chunk_id"] in set(nb["allowed_ids"](**f)) for r in res)
    assert nb["retrieve"](q, k=5, source="Nobody") == []
    assert all(r["doc_id"] == "eu_ai_omnibus" for r in nb["retrieve"](q, k=5, source="EU", date_from="2026-01-01"))


def test_agent_decisions(nb):
    runs = nb["agent_runs"]
    assert runs[0]["decision"].startswith("answered directly")            # small talk
    assert runs[1]["decision"].startswith("answered directly")            # arithmetic
    assert runs[2]["trace"][0]["filters"] == {"source": "NIST"}
    assert "Ignored invalid date_to" in runs[2]["trace"][0]["notes"][0]
    assert runs[3]["trace"][0]["filters"] == {"source": "EU", "date_from": "2026-01-01"}
    assert all(h.startswith("eu_ai_omnibus") for h in runs[3]["trace"][0]["hits"])
    compare = runs[4]["trace"]
    assert compare[0]["hits"] == [] and "Unknown source" in compare[0]["notes"][0]   # missing doc -> note
    assert len(compare[1]["hits"]) == 8 and all(h.startswith("claude3") for h in compare[1]["hits"])  # k clamped


def test_agent_robustness(nb):
    assert nb["run_agent"]("bad json please", verbose=False)["trace"][0]["query"] == "bad json please"
    r = nb["run_agent"]("typo in filter", verbose=False)
    assert r["trace"][0]["hits"] == [] and "Unknown doc_type" in r["trace"][0]["notes"][0]
    r = nb["run_agent"]("loop forever please", verbose=False)
    assert len(r["trace"]) == nb["MAX_STEPS"] and r["answer"].startswith("Grounded answer")


def test_llm_resilience(nb):
    calls = nb["offline"].calls
    assert nb["LLM_MODEL"] == "gemini-3.6-flash"                           # 3.8 overloaded -> skipped
    assert sum(m == "gemini-3.8-flash" for m, _, _ in calls) == 3          # retried 3x, then moved on
    assert nb["offline"].state["rate_limited"]                             # the 429 was retried
    assert nb["pick_model"](["bogus-model", "gemini-3.6-flash"]) == "gemini-3.6-flash"
    nb["offline"].state["fail36"] = True                                   # overload mid-run
    nb["chat"]([{"role": "user", "content": "hello"}])
    assert nb["LLM_MODEL"] == "gemini-3.5-flash-lite"


def test_faithfulness_judge_without_json_mode(nb):
    assert (nb["faith"]["faithfulness"] == 0.5).all()
