"""Gradio web demo for the agentic RAG pipeline (deployable as a Hugging Face Space)."""
import logging
import os

import gradio as gr

from rag_core import Agent, KnowledgeBase, LLM

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
MAX_QUESTION_CHARS = 500
REPO_URL = "https://github.com/mberasgoico/agentic-rag-ai-governance"

# Downloads, extracts and indexes the 7 documents once at startup (a few minutes on a free CPU Space).
kb = KnowledgeBase()
agent = Agent(kb, LLM(os.environ.get("GEMINI_API_KEY")))

EXAMPLES = [
    "Which AI practices does the EU AI Act prohibit?",
    "What did the EU change in 2026 about when the AI Act's high-risk rules start to apply?",
    "According to NIST, what is confabulation and how should it be managed?",
    "Compare how OpenAI and Anthropic describe external red teaming in their model cards.",
    "How much compute and CO2 did it take to pretrain Llama 3?",
    "Hi! What can you help me with?",
]


def format_trace(out):
    if not out["trace"]:
        return "**Decision:** answered directly, no retrieval needed."
    lines = [f"**Decision:** searched the documents ({len(out['trace'])} search"
             f"{'es' if len(out['trace']) != 1 else ''})."]
    for n, t in enumerate(out["trace"], start=1):
        filters = ", ".join(f"`{k}={v}`" for k, v in t["filters"].items()) or "none"
        lines.append(f"{n}. query: *{t['query']}* · filters: {filters} · {len(t['hits'])} passages")
        lines += [f"    - note: {n}" for n in t["notes"]]
    return "\n".join(lines)


def format_sources(out):
    if not out["evidence"]:
        return "_No passages retrieved._"
    return "\n\n".join(f"**[{r['doc_id']} {r['loc']}]** {r['title']} ({r['source']}, {r['date']})\n\n"
                       f"> {r['text'][:400]}…" for r in out["evidence"])


def ask(question):
    question = (question or "").strip()
    if not question:
        return "Please type a question.", "", ""
    if len(question) > MAX_QUESTION_CHARS:
        return f"Please keep questions under {MAX_QUESTION_CHARS} characters.", "", ""
    try:
        out = agent.run(question)
    except Exception:
        logging.exception("agent failed")
        return ("The language model is busy or unavailable right now (free tier). "
                "Please try again in a minute."), "", ""
    return out["answer"], format_trace(out), format_sources(out)


with gr.Blocks(title="Agentic RAG over AI Regulation") as demo:
    gr.Markdown(
        "# ⚖️ Agentic RAG over AI Regulation & Model Cards\n"
        "Ask questions about the **EU AI Act** (and its 2026 amendment), the **NIST AI Risk Management "
        "Framework**, and the **GPT-4o, Claude 3 and Llama 3** model cards. An LLM agent decides whether to "
        "search, writes its own query, picks metadata filters (source, type, date), and answers with "
        f"page citations. [Code and write-up on GitHub]({REPO_URL})."
    )
    question = gr.Textbox(label="Your question", placeholder="e.g. Which AI practices does the EU AI Act prohibit?",
                          max_lines=4)
    ask_btn = gr.Button("Ask", variant="primary")
    # Visible placeholder + container so the loading spinner has somewhere to show during the 10-30 s wait.
    answer = gr.Markdown("_The answer will appear here._", label="Answer", show_label=True,
                         container=True, min_height=80)
    with gr.Accordion("How the agent decided", open=True):
        trace = gr.Markdown()
    with gr.Accordion("Retrieved passages", open=False):
        sources = gr.Markdown()
    gr.Examples(EXAMPLES, inputs=question)
    gr.Markdown(
        "<sub>Answers come only from the 7 indexed documents and can still be wrong; check the cited pages. "
        "Runs on Gemini's free tier, so responses take 10–30 s and Google may use inputs to improve its "
        "products: don't enter personal information. Not legal advice.</sub>"
    )
    ask_btn.click(ask, inputs=question, outputs=[answer, trace, sources])
    question.submit(ask, inputs=question, outputs=[answer, trace, sources])

demo.queue(max_size=20)  # one question at a time (free-tier rate limits); others wait in line

if __name__ == "__main__":
    demo.launch()
