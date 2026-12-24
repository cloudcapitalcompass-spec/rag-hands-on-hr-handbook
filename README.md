# Hands-on RAG Lab: Asha, an HR Handbook Helper

Companion Python lab for **"How an AI Learns to Check the Handbook First: RAG, from Plain Search to Embeddings"**.

Rohan has just joined **Northstar Labs** (a made-up company). No AI has ever read this company's HR handbook, so the only way to answer his questions accurately is to look up the right policy first. That is what **RAG (Retrieval-Augmented Generation)** does.

---

## Requirements

- **Python 3.8+** (no extra packages).
- **[Ollama](https://ollama.com)** running locally, with two free models:

```bash
ollama pull nomic-embed-text   # turns text into numbers (768-dimension embeddings)
ollama pull qwen3:4b           # the chat model that writes Asha's answers
```

Steps 1, 2 and 4 are plain Python. Steps 3, 5 and 6 call Ollama.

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

Ask your own questions:

```bash
python3 02_keyword_search.py "meal limit"
python3 05_semantic_search.py "Can I add my mom and dad to medical cover?"
python3 06_hr_rag_assistant.py --ask "Can I work remotely on Fridays?"
python3 06_hr_rag_assistant.py --show-prompt --ask "What is the meal limit for travel expenses?"
python3 06_hr_rag_assistant.py --compare --ask "Are my parents covered for hospital bills?"
```

`sample_runs/` has recorded outputs from `qwen3:4b`.

---

## Repository layout

```
.
├── knowledge/                    the 6 HR policies, one .txt file each
├── rag_engine.py                 shared search, embedding and prompt helpers
├── 01_load_handbook.py           Step 1: load documents
├── 02_keyword_search.py          Step 2: keyword search
├── 03_keyword_rag.py             Step 3: first RAG with keywords
├── 04_embeddings_and_cosine.py   Step 4: embeddings and cosine similarity
├── 05_semantic_search.py         Step 5: meaning-based search
├── 06_hr_rag_assistant.py        Step 6: complete RAG assistant (Asha)
└── sample_runs/                  recorded qwen3:4b runs
```
