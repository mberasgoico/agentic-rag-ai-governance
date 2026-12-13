# Agentic RAG over AI Regulation & Model Cards

[![tests](https://github.com/mberasgoico/agentic-rag-ai-governance/actions/workflows/tests.yml/badge.svg)](https://github.com/mberasgoico/agentic-rag-ai-governance/actions/workflows/tests.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/mberasgoico/agentic-rag-ai-governance/blob/main/notebooks/agentic_rag_ai_governance.ipynb)
[![Live demo](https://img.shields.io/badge/%F0%9F%A4%97%20Live%20demo-Hugging%20Face-yellow)](https://huggingface.co/spaces/mberasgoico/agentic-rag-ai-governance)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A retrieval-augmented generation (RAG) system over **real AI-governance documents**: the EU AI Act and its 2026 amendment, the NIST AI Risk Management Framework, and the GPT-4o, Claude 3 and Llama 3 model cards. An **LLM agent** decides *whether* to search, *what* to search for and *which slice* of the corpus to search (by source, document type and date), then answers with page-level citations, and a second LLM call checks the answer's faithfulness.

```text
Q: What did the EU change in 2026 about when the AI Act's high-risk rules start to apply?

Agent decision: retrieved (2 searches)
  step 1: search_documents(query='high-risk AI systems application date timeline entry into application amendment',
                           filters={'source': 'EU', 'date_from': '2026-01-01'})
  step 2: search_documents(query='Article 113 is replaced by the following Chapter III high-risk',
                           filters={'source': 'EU', 'date_from': '2026-01-01'})

A: Through the Digital Omnibus on AI (Regulation (EU) 2026/1744), the EU postponed the high-risk rules
   beyond the initial date of 2 August 2026, with a staggered timeline in the amended Article 113:
   2 December 2027 for Annex III systems and 2 August 2028 for Annex I systems
   [eu_ai_omnibus p. 12, p. 35–36].   (answer abridged)
```

*The agent chose the date filter on its own, then searched again for the exact article; the user never mentioned the amendment's name.*

## Highlights

- **Real documents, real extraction.** 7 public PDFs/markdown files (186k words → 1,335 chunks) are downloaded and parsed page by page, with running headers/footers removed automatically, so every answer cites a page.
- **Metadata filtering *inside* FAISS.** Each chunk stores `source`, `doc_type` and `date`; filters become a `faiss.IDSelectorBatch`, so FAISS ranks **only** the allowed vectors. Naive post-filtering kept 1 of 5 results for the same query; pre-filtering returns 5 of 5.
- **An agent, not a fixed pipeline.** Retrieval is a function-calling tool. The model skips search for small talk, rewrites queries into document terminology, picks filters, and searches once per source for comparisons. Tool arguments are validated, so a hallucinated filter returns a corrective note instead of silently searching everything.
- **Measured, not assumed.** Embedding models compared on a labelled retrieval set; answers scored for faithfulness by an LLM judge (**0.96** mean).
- **Production habits.** Free-tier rate-limit pacing and back-off, automatic fallback across Gemini models when one is overloaded or out of quota, and an offline test suite that runs in CI without API keys.

## Architecture

```mermaid
flowchart LR
    D["7 public PDFs / markdown"] -->|"pypdf, header/footer removal"| C["Page-aware chunks<br/>+ source / type / date"]
    C -->|"sentence-transformers"| I[("FAISS IndexFlatIP<br/>cosine similarity")]
    Q["User question"] --> A{"Gemini agent"}
    A -->|"small talk / general knowledge"| R["Answer"]
    A -->|"search_documents(query, filters)"| F["Metadata filter →<br/>IDSelectorBatch"]
    F --> I
    I -->|"top-k passages"| A
    A -->|"answer with page citations"| R
    R --> J["LLM-as-judge<br/>faithfulness check"]
```

## Knowledge base

| doc_id | Document | Source | Type | Date |
|---|---|---|---|---|
| `eu_ai_act` | Regulation (EU) 2024/1689, the AI Act | EU | regulation | 2024-07-12 |
| `eu_ai_omnibus` | Regulation (EU) 2026/1744, Digital Omnibus on AI (amends the AI Act) | EU | regulation | 2026-07-24 |
| `nist_ai_rmf` | NIST AI 100-1, AI Risk Management Framework 1.0 | NIST | framework | 2023-01-26 |
| `nist_genai_profile` | NIST AI 600-1, Generative AI Profile | NIST | framework | 2024-07-26 |
| `gpt4o_system_card` | GPT-4o System Card | OpenAI | model_card | 2024-08-08 |
| `claude3_model_card` | The Claude 3 Model Family: Opus, Sonnet, Haiku | Anthropic | model_card | 2024-03-04 |
| `llama3_model_card` | Meta Llama 3 Model Card | Meta | model_card | 2024-04-18 |

Documents are downloaded at runtime and never stored in this repo.

## Results

### Embedding models: the bigger model did not win

12 hand-labelled questions, each mapped to the document that answers it (doc-level hit if any top-k chunk comes from that document):

| Model | Dim | Hit@1 | Hit@5 | MRR | Encode time, 1,335 chunks (T4 GPU) |
|---|---|---|---|---|---|
| `all-MiniLM-L6-v2` (default) | 384 | **0.917** | 0.917 | **0.917** | **6 s** |
| `all-mpnet-base-v2` | 768 | 0.750 | 0.917 | 0.833 | 29 s |

MPNet is usually the more accurate model, but on this corpus it was not: MiniLM ranked the right document first for 11 of 12 questions, MPNet for 9, and MPNet was ~5× slower to encode (~10× on CPU: 184 s vs 1,795 s in an earlier CPU run). Each model missed one question entirely. MiniLM's miss was the 2026 amendment, which reuses the original Act's vocabulary and competes with the much longer 2024 text. That is exactly the case **date filtering** fixes: given the same topic, the agent filtered `date_from=2026-01-01` on its own and went straight to the amendment. These results are why the live demo uses MiniLM.

### Agent behaviour

| Question | Agent decision | Filters it chose |
|---|---|---|
| "Hi! What kinds of questions can you help me with?" | answered directly | — |
| "What is 17% of 2,400, and what is the capital of France?" | answered directly | — |
| "According to NIST, what is confabulation and what actions are suggested to manage it?" | 4 searches, refining the query | `source=NIST` |
| "What did the EU change in 2026 about when the AI Act's high-risk rules start to apply?" | 2 searches | `source=EU`, `date_from=2026-01-01` |
| "Compare how OpenAI and Anthropic describe external red teaming in their model cards." | 4 searches: 1 for OpenAI, 3 for Anthropic | `source=OpenAI` / `source=Anthropic`, `doc_type=model_card` |
| "What fine did the EU impose on Meta for Llama 3 under the AI Act?" | 3 searches, then *"no record of any fine"* | none → `source=Meta` → `source=EU`, `doc_type=regulation` |

**Faithfulness** (claims supported by the retrieved passages, judged by a separate LLM call): **0.96** mean over the four retrieved answers (1.00, 0.83, 1.00, 1.00). The judge flagged one of six claims in the 2026 answer as not directly supported by the passages.

**Resilience in the real run:** Gemini returned a 503 overload, then `gemini-3.8-flash` hit its daily free-tier quota mid-run and the pipeline switched to `gemini-3.6-flash`, then a rate limit asked for a 46 s wait. The run finished without intervention.

## Run it yourself

**Colab (easiest):** click *Open in Colab* above, add a free [Gemini API key](https://aistudio.google.com) as a Colab secret named `GEMINI_API_KEY` (🔑 sidebar, enable notebook access), then *Runtime → Run all*. A T4 GPU runtime makes embedding much faster; on CPU a full run takes ~30 minutes. Switching to OpenAI is one line (`PROVIDER = "openai"`).

**Tests (no keys, no network):**

```bash
pip install -r requirements-dev.txt
pytest -q
```

The suite executes every notebook cell and the demo app against fakes (synthetic PDFs with running headers, a hashing embedder, and a scripted "Gemini" that injects 503 overloads, a 429 rate limit and unsupported options). It checks extraction, filter correctness, agent decisions, model fallback and the faithfulness judge.

**Live demo:** the [`app/`](app) folder is a Gradio app ready for a free Hugging Face Space. Create a Gradio Space, add `GEMINI_API_KEY` under *Settings → Variables and secrets*, and upload the four files in `app/`. The first start takes a few minutes while the documents are indexed.

## Design notes and limitations

- **Why filter before ranking:** post-filtering FAISS's top-k can leave nothing from the source you asked for, even when relevant chunks exist further down. `IDSelectorBatch` guarantees the true top-k *within* the slice.
- **Gemini thought signatures:** Gemini 3 attaches signatures to tool calls that must be sent back unchanged on the next turn, so the agent appends the assistant message verbatim instead of rebuilding it.
- **Download fallbacks:** EUR-Lex sometimes blocks scripted downloads (it did in an earlier run), so each EU text has fallback URLs, including the Council's signed PDFs of the same legal text. Page citations refer to whichever PDF was downloaded.
- **Small evaluation set:** 12 questions are enough to expose a clear failure mode, but not to rank embedding models conclusively.
- **Next steps:** hybrid BM25 + dense retrieval for exact legal references (article numbers), a cross-encoder re-ranker, and a larger evaluation set scored with RAGAs.

## Repository structure

```text
notebooks/agentic_rag_ai_governance.ipynb   full walkthrough with outputs
app/                                        Gradio demo (Hugging Face Space): app.py, rag_core.py
tests/                                      offline test suite (pytest), run in CI
```

## About

Built by [Máximo Beras-Goico Canalda](https://github.com/mberasgoico), starting from an assignment for the *AI Foundational Models* course (Machine Learning & AI) at IE University and extended into a standalone project. Not legal advice.

Licensed under the [MIT License](LICENSE).
