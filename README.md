# Hands-on lab: build Asha, an HR Handbook RAG helper

It's Rohan's first week at **Northstar Labs** (a made-up company). His questions about leave, work from home, health insurance, expenses, shuttles and IT are all answered in the company's HR handbook. This lab builds **Asha**, a helper that looks them up before answering.

Because Northstar Labs is made up, no AI has ever read about it — the only way to get the right answer is to look it up.

---

## What you need

- **Python 3.8+.** Nothing to install, no account, no API key.
- **Optional: [Ollama](https://ollama.com)** to run real AI models on your laptop for free.

```bash
# optional real models
ollama pull nomic-embed-text   # helps find the right notes
ollama pull qwen3:4b           # writes Asha's answers
cp .env.example .env
```

---

## The steps

Open a terminal in `hands_on/` and run them in order:

| Step | Command | Idea |
|---|---|---|
| 0 | `python3 00_setup_and_verify.py` | Checks the lab and fixes common problems. |
| 1 | `python3 01_load_handbook.py` | Search starts with plain notes. |
| 2 | `python3 02_keyword_search.py` | Keyword search, and the 2 questions it misses. |
| 3 | `python3 03_keyword_rag.py` | First RAG with keyword search. |
| 4 | `python3 04_embeddings_and_cosine.py` | Embeddings and cosine similarity, with HR topic fingerprints. |
| 5 | `python3 05_semantic_search.py` | Meaning search: 7/7 instead of 5/7. |
| 6 | `python3 06_chunking_topk_and_floor.py` | Slicing, top-K, and saying "I don't know". |
| 7 | `python3 07_hr_rag_assistant.py` | Asha: the complete RAG loop. |

You can pass your own question to most steps:

```bash
python3 02_keyword_search.py "meal limit"
python3 05_semantic_search.py "Can I add my mom and dad to medical cover?"
python3 07_hr_rag_assistant.py --ask "Can I work remotely on Fridays?"
```

Asha's flags: `--ask "..."` (one question), `--compare` (with vs without RAG — needs a chat model), `--show-prompt` (see what the AI gets), `--top-k 5` (fetch 5 slices).

No chat model? Check `sample_runs/` for real recorded runs with `qwen3:4b`.

---

## Layout (modular)

```
hands_on/
├── handbook_data.py        master copy of the 6 handbook policies
├── rag_engine.py     shared code, in RAG order
├── knowledge/         notes the lab reads (created on first run; edit freely)
├── 00_... to 07_...    one idea each
├── .env.example       optional model settings
├── sample_runs/       real recorded runs
└── EXERCISES.md       practice tasks
```

Every step imports only from `rag_engine.py`. Any step can run on its own if copied into an empty folder with `rag_engine.py` and `handbook_data.py`.

---

## Self-repair

| Problem | What the lab does |
|---|---|
| `knowledge/` deleted or empty | Rebuilds it from `handbook_data.py`. |
| An original note deleted | Step 0 restores it; your own notes stay untouched. |
| A note is empty or unreadable | Skips it with a warning. |
| A note has no blank lines | Searches it as one slice instead of dropping it. |
| Want a fresh start | `python3 00_setup_and_verify.py --reset` |
| Embedding model missing or drops mid-chat | Switches to the offline toy model and rebuilds. |
| Chat model unreachable | Gives the offline answer instead of crashing. |
| `--top-k 0` or Ctrl+D | Fixes `--top-k` to 1; exits politely. |

---

## About the offline toy model

Without Ollama, search uses `ToyConceptEmbedder` in `rag_engine.py` — 14 hand-written topics (leave, WFH, insurance, expenses, shuttle, IT, etc.). You can read every one of them. It only knows words on its lists, whereas a real model learned from billions of sentences.

To force the toy model on (handy for teaching): `USE_TOY_EMBEDDINGS=1 python3 05_semantic_search.py`.
