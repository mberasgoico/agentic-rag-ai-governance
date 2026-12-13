---
title: Agentic RAG over AI Regulation
emoji: ⚖️
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: 6.33.0
app_file: app.py
pinned: false
license: mit
short_description: Agentic RAG over the EU AI Act, NIST & model cards
---

# Agentic RAG over AI Regulation & Model Cards

Live demo of [agentic-rag-ai-governance](https://github.com/mberasgoico/agentic-rag-ai-governance).
Ask about the EU AI Act (and its 2026 Digital Omnibus amendment), the NIST AI RMF and Generative AI Profile,
or the GPT-4o, Claude 3 and Llama 3 model cards. An LLM agent decides whether to search, writes its own
query, picks metadata filters, and answers with page citations.

Requires a `GEMINI_API_KEY` secret (free key from [Google AI Studio](https://aistudio.google.com)).
On startup the Space downloads and indexes the documents, which takes a few minutes.
