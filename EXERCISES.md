# Exercises

Try each one before opening the hint. If you break anything, `python3 00_setup_and_verify.py --reset` puts the original policies back.

The traps below work offline with the **toy** model so everyone gets the same results. Add `USE_TOY_EMBEDDINGS=1` before any command to force it on.

---

## Level 1: no code

### 1.1 Teach Asha something new
Create `knowledge/cafeteria.txt`:

```
Northstar Labs - Office Cafeteria

Timings: breakfast is served from 8:30 to 10:00 and lunch from 12:30 to 14:30 on Floor 2.

Cost: lunch is subsidised at 80 rupees per meal, and filter coffee is free all day.
```

Then run:
```bash
python3 06_chunking_topk_and_floor.py "How much is lunch in the office?"
```
Notice: you changed no code. Adding knowledge to RAG just means adding a document.

### 1.2 Change a fact
In `knowledge/expense_claims.txt`, change `1,200 rupees` to `1,500 rupees`, then run:
```bash
python3 07_hr_rag_assistant.py --ask "What is the meal limit for travel expenses?"
```
Nothing was retrained. Edit the policy, and the answer updates right away.

### 1.3 Fool the search
Try these with `USE_TOY_EMBEDDINGS=1`:
- *"Can I get free coffee at work?"* → Step 6 finds nothing (the toy model doesn't know "coffee").
- *"Is there a gym discount?"* → Step 6 picks the wrong slice or misses it, because "gym" isn't in `CONCEPTS`.

Write down your own misses with the right file. That's a test set.

### 1.4 Guess, then run
Guess which policy in Step 4 best matches *"Can I claim my cab fare home?"*: `[0, 0, 0, 8, 6]`. Change `question` in `04_embeddings_and_cosine.py` and check.

---

## Level 2: small code edits

### 2.1 Fix a blind spot
In `rag_engine.py`, find `CONCEPTS` and add `"coffee"`, `"cafeteria"`, `"breakfast"`, `"lunch"` to a new `"cafeteria & food"` topic. Re-run Exercise 1.1 and ask *"Can I get free coffee at work?"*.

### 2.2 Tune K and the floor
```bash
python3 07_hr_rag_assistant.py --top-k 1 --ask "If I work late on a Friday, can I take the shuttle or a cab?"
python3 07_hr_rag_assistant.py --top-k 3 --ask "If I work late on a Friday, can I take the shuttle or a cab?"
```
Which K gets both the evening shuttle timings *and* the late-night cab rule?

Now test the floor:
```bash
USE_TOY_EMBEDDINGS=1 python3 06_chunking_topk_and_floor.py "Who won the cricket World Cup in 2011?"
```
Then try raising `suggested_min_score` to `0.99` and see what breaks when the floor is too high.

---

## Level 3: CS stretch

- **3.1 Overlap:** add the last sentence of the previous paragraph to each slice in `slice_into_chunks()`.
- **3.2 Hybrid search:** blend `0.7 * cosine + 0.3 * (keyword_score / best_keyword_score)` and test on exact codes (like `extension 9900`) plus paraphrased questions.
- **3.3 Cache:** save `(slice, fingerprint)` to `index.json` and rebuild only when a note changes.
- **3.4 Measure:** grow `GOLDEN_QUESTIONS` to 20 and report hit rate at K = 1, 3, 5 for toy vs `nomic-embed-text`.
- **3.5 Follow-ups:** make *"What is the meal limit?"* followed by *"And what about alcohol?"* work by combining the last question with the new one.
