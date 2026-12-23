"""
Step 5 - Meaning search: embeddings fix keyword search's blind spots

Now every note gets a fingerprint, the question gets one, and the note with
the closest fingerprint wins.

Which embedding model is used?
    - If Ollama is running with `nomic-embed-text`, the REAL model is used
      (768 numbers per text).
    - If not, the lab switches to its offline TOY model (14 hand-written
      topics you can read in rag_engine.py).
    Either way, this step runs.

What this script does:
    1. Gives every whole note a fingerprint, once (that's the "index").
    2. Runs the same test questions as Step 2 and shows, side by side, what
       keyword search picked and what meaning search picked.
    3. Draws every note's score for the remote-work question, so you can
       see how clear the win is.

How to run:
    python3 05_semantic_search.py
    python3 05_semantic_search.py "your own question"
    USE_TOY_EMBEDDINGS=1 python3 05_semantic_search.py     # always use the toy
"""

# ---------------------------------------------------------------------------
# STEP 1: Import our tools
# ---------------------------------------------------------------------------
#   - `Retriever`          : builds the embedding index once, then scores any
#                            question against every document using cosine
#   - `ToyConceptEmbedder` : the offline 14-topic fallback when Ollama isn't up
#   - `GOLDEN_QUESTIONS`   : our 7-question test set (5/7 keyword vs 7/7 meaning)
import sys

from rag_engine import (CONCEPTS, GOLDEN_QUESTIONS, Retriever, ToyConceptEmbedder,
                         keyword_search, load_notes, score_bar, whole_note_chunks)


# ---------------------------------------------------------------------------
# STEP 2: Helper to print a readable fingerprint when using the toy model
# ---------------------------------------------------------------------------
def describe_toy_fingerprint(question, embedder):
    """Say in words which toy topics a question matches."""
    vector = embedder.embed(question)
    lit = [f"{name}={int(value)}" for name, value in zip(CONCEPTS, vector) if value]
    return ", ".join(lit) or "(nothing - all zeros)"


# ---------------------------------------------------------------------------
# STEP 3: Build the index once and compare keyword search vs meaning search
# ---------------------------------------------------------------------------
def main():
    notes = load_notes()
    # Indexing happens here: each whole policy is embedded once and stored.
    retriever = Retriever(whole_note_chunks(notes))

    print("=" * 72)
    print(" Step 5 - keyword search vs meaning search")
    print("=" * 72 + "\n")

    custom = len(sys.argv) > 1
    questions = [(" ".join(sys.argv[1:]), None)] if custom else GOLDEN_QUESTIONS

    keyword_right = meaning_right = 0
    for question, expected in questions:
        k_score, k_file, _ = keyword_search(question, notes)[0]
        k_file = k_file if k_score else "(nothing found)"
        m_score, m_chunk = retriever.score_all(question)[0]
        m_file = m_chunk["source"]

        print(f"Q: {question}")
        if isinstance(retriever.embedder, ToyConceptEmbedder):
            print(f"   fingerprint     : {describe_toy_fingerprint(question, retriever.embedder)}")
        print(f"   keyword search  : {k_file}")
        print(f"   meaning search  : {m_file}  (cosine {m_score:.3f})")
        if expected:
            keyword_right += k_file == expected
            meaning_right += m_file == expected
            print(f"   right answer    : {expected}   "
                  f"keyword {'right' if k_file == expected else 'WRONG'}, "
                  f"meaning {'right' if m_file == expected else 'WRONG'}")
        print()

    if not custom:
        print(f"Keyword search: {keyword_right}/{len(questions)} right.   "
              f"Meaning search: {meaning_right}/{len(questions)} right.\n")

    focus = questions[0][0] if custom else "Can I work remotely on Fridays?"
    print("-" * 72)
    print(f'Every note\'s score for: "{focus}"\n')
    for score, chunk in retriever.score_all(focus):
        print(f"   {chunk['source']:<22} {score:6.3f}  {score_bar(score)}")

    print("\nRead it like a race. A big gap between first and second place means")
    print("the search is sure. A close finish means the question is vague, or the")
    print("notes are too big and mix many topics. Step 6 cuts them into slices.")


if __name__ == "__main__":
    main()
