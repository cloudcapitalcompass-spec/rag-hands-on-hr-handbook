# Hands-on RAG Lab: Asha, an HR Handbook Helper

Companion Python lab for **"How an AI Learns to Check the Handbook First: RAG, from Plain Search to Embeddings"**.

Rohan has just joined **Northstar Labs** (a made-up company). Because no AI has ever read this company's HR handbook, the only way to answer his questions accurately is to look up the right policy first — which is what **RAG (Retrieval-Augmented Generation)** does.

---

## Requirements

- **Python 3.8+** — nothing to install, no account, no API key.
- **Optional: [Ollama](https://ollama.com)** to run real AI models locally for free:

```bash
ollama pull nomic-embed-text   # real embeddings (768 dimensions)
ollama pull qwen3:4b           # chat model for Asha's answers
cp .env.example .env
```

---

## Run the steps in order

| Step | Command | Concept |
|---|---|---|
| 1 | `python3 01_load_handbook.py` | Load the 6 HR policy files into memory. |
| 2 | `python3 02_keyword_search.py` | Word-based keyword search (5 of 7 right, 2 wrong). |
| 3 | `python3 03_keyword_rag.py` | First RAG with keyword search, and why bad search breaks it. |
| 4 | `python3 04_embeddings_and_cosine.py` | HR topic fingerprints and cosine similarity worked out on screen (`0.999`). |
| 5 | `python3 05_semantic_search.py` | Meaning-based search using embeddings (7 of 7 right). |
| 6 | `python3 06_hr_rag_assistant.py` | Asha: the complete Retrieve → Augment → Generate assistant. |

You can pass your own question to most steps:

```bash
python3 02_keyword_search.py "meal limit"
python3 05_semantic_search.py "Can I add my mom and dad to medical cover?"
python3 06_hr_rag_assistant.py --ask "Can I work remotely on Fridays?"
python3 06_hr_rag_assistant.py --compare   # with vs without RAG (needs a chat model)
```

No chat model installed? See `sample_runs/` for real recorded outputs with `qwen3:4b`.

---

## Repository layout

```
.
├── handbook_data.py              master copy of the 6 HR policies
├── rag_engine.py                 shared search, embedding, and prompt helpers
├── 01_load_handbook.py           Step 1: load documents
├── 02_keyword_search.py          Step 2: keyword search
├── 03_keyword_rag.py             Step 3: first RAG with keywords
├── 04_embeddings_and_cosine.py   Step 4: embeddings & cosine similarity
├── 05_semantic_search.py         Step 5: meaning-based search
├── 06_hr_rag_assistant.py        Step 6: complete RAG assistant (Asha)
├── sample_runs/                  recorded qwen3:4b runs
└── .env.example                  optional Ollama / OpenAI-compatible settings
```

---

## Why is there an offline toy embedding model?

If Ollama is running with `nomic-embed-text`, Steps 5 and 6 automatically use real 768-dimension embeddings.

If Ollama is **not** installed or running, `rag_engine.py` falls back to `ToyConceptEmbedder` (14 hand-written HR topics) so anyone can clone this repo and run every step immediately with zero setup, no downloads, and no API key.
