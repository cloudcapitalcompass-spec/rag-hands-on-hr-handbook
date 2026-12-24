# Hands-on lab: build Asha, an HR Handbook RAG helper

This is the companion lab for the blog post **"How an AI Learns to Check the Handbook First: RAG, from Plain Search to Embeddings"**.

It's Rohan's first week at **Northstar Labs** (a made-up company). His questions about leave, work from home, health insurance, expenses, shuttles and IT are all answered in the company's HR handbook. This lab builds **Asha**, a helper that looks them up before answering.

Because Northstar Labs is made up, no AI has ever read about it. The only way to get the right answer is to look it up, which is exactly what RAG does.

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

Open a terminal in this folder and run them in order. Each step matches a section of the blog.

| Step | Command | Blog section | What you'll see |
|---|---|---|---|
| 0 | `python3 00_setup_and_verify.py` | - | Checks the lab and fixes common problems. |
| 1 | `python3 01_load_handbook.py` | Meet Rohan; It all starts with finding the right page | The 6 HR policies, loaded as plain text. |
| 2 | `python3 02_keyword_search.py` | The simple way: keyword search; Where keyword search goes wrong | Keyword search gets 5 of 7 test questions right. |
| 3 | `python3 03_keyword_rag.py` | The big idea: RAG; Our first RAG, and its weak spot | RAG with keyword search, and how a wrong page breaks it. |
| 4 | `python3 04_embeddings_and_cosine.py` | Embeddings; Cosine similarity | The 5-topic HR fingerprints from the blog, with the cosine maths worked out (0.999). |
| 5 | `python3 05_semantic_search.py` | Meaning search fixes the mistakes | Meaning search gets 7 of 7. |
| 6 | `python3 06_chunking_topk_and_floor.py` | Slicing; Top-K; The floor | 6 policies become 30 slices; top-K and the "I don't know" floor. |
| 7 | `python3 07_hr_rag_assistant.py` | Augment; Generate | Asha: the complete RAG loop. |

You can pass your own question to most steps:

```bash
python3 02_keyword_search.py "meal limit"
python3 05_semantic_search.py "Can I add my mom and dad to medical cover?"
python3 07_hr_rag_assistant.py --ask "Can I work remotely on Fridays?"
```

Asha's flags: `--ask "..."` (one question), `--compare` (with vs without RAG; needs a chat model), `--show-prompt` (see what the AI gets), `--top-k 5` (fetch 5 slices).

No chat model? The `sample_runs/` folder has real recorded runs with `qwen3:4b`. These are the answers quoted in the blog.

---

## Layout

```
.
├── handbook_data.py                 master copy of the 6 HR policies
├── rag_engine.py                    shared RAG code, in the same order as the blog
├── 00_setup_and_verify.py           check the lab and fix what's safe
├── 01_load_handbook.py              ... one idea per step ...
├── ...
├── 07_hr_rag_assistant.py           the complete assistant
├── knowledge/                       the notes the lab reads (created on first run; edit freely)
├── sample_runs/                     real recorded runs with qwen3:4b
├── EXERCISES.md                     practice tasks, from no-code to CS stretch
└── .env.example                     optional model settings (copy to .env)
```

Every step imports only from `rag_engine.py`. Any step runs on its own if you copy it into an empty folder together with `rag_engine.py` and `handbook_data.py`.

---

## Self-repair

| Problem | What the lab does |
|---|---|
| `knowledge/` deleted or empty | Rebuilds it from `handbook_data.py`. |
| An original note deleted | Step 0 restores it; your own notes stay untouched. |
| A note is empty or unreadable | Skips it with a warning. |
| A note has no blank lines | Searches it as one slice instead of dropping it. |
| Want a fresh start | `python3 00_setup_and_verify.py --reset` |
| Embedding model missing or drops mid-chat | Switches to the offline toy model and rebuilds the index. |
| Chat model unreachable | Gives the offline answer instead of crashing. |
| `--top-k 0` or Ctrl+D | Fixes `--top-k` to 1; exits politely. |

---

## About the offline toy model

The blog explains embeddings with **5 hand-scored HR topics** (time off, remote work, health & medical, money & claims, commute & office). Step 4 uses exactly those.

Without Ollama, Steps 5 to 7 use `ToyConceptEmbedder` in `rag_engine.py`. It's the same idea with **14 finer HR topics**, such as "leave & vacation", "wfh & remote", "health insurance", "family & dependants", "expenses & receipts", "shuttle & commute", "late cab & safety" and "security & stolen". Each topic is a list of words, and a text's fingerprint is how many of its words fall in each topic. You can read every one of them.

Its limit is the same one the blog describes for keyword search: it only knows the words on its lists. A real model like `nomic-embed-text` (768 numbers) learned meaning from billions of sentences.

To force the toy model on (handy for teaching): `USE_TOY_EMBEDDINGS=1 python3 05_semantic_search.py`.
