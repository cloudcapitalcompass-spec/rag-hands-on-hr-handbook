"""
Step 5 - Meaning search: embeddings fix keyword search's blind spots

Every policy gets a fingerprint (an embedding), the question gets one too,
and the policy with the closest fingerprint wins.

The fingerprints come from Ollama's `nomic-embed-text` model: 768 numbers per
text, learned by reading billions of sentences.

What this script does:
    1. Gives every policy a fingerprint, once (that's the "index").
    2. Runs the same 7 questions as Step 2 and shows, side by side, what
       keyword search picked and what meaning search picked.
    3. Draws every policy's score for the remote-work question, so you can
       see how clear the win is.

How to run (needs Ollama with nomic-embed-text):
    python3 05_semantic_search.py
    python3 05_semantic_search.py "your own question"
"""

# ---------------------------------------------------------------------------
# STEP 1: Import our tools
# ---------------------------------------------------------------------------
#   - `Retriever`        : builds the index once, then scores any question
#                          against every policy using cosine similarity
#   - `keyword_search`   : Step 2's word-based search, for comparison
#   - `GOLDEN_QUESTIONS` : 7 everyday questions (5/7 keyword vs 7/7 meaning)
import sys

from rag_engine import GOLDEN_QUESTIONS, Retriever, keyword_search, load_notes, score_bar


# ---------------------------------------------------------------------------
# STEP 2: Build the index once and compare keyword search vs meaning search
# ---------------------------------------------------------------------------
def main():
    notes = load_notes()
    print("Building the index (one embedding per policy)...")
    retriever = Retriever(notes)

    print("=" * 72)
    print(" Step 5 - keyword search vs meaning search")
    print("=" * 72 + "\n")

    custom = len(sys.argv) > 1
    questions = [(" ".join(sys.argv[1:]), None)] if custom else GOLDEN_QUESTIONS

    keyword_right = meaning_right = 0
    for question, expected in questions:
        k_score, k_file, _ = keyword_search(question, notes)[0]
        k_file = k_file if k_score else "(nothing found)"
        m_score, m_doc = retriever.search(question)
        m_file = m_doc["source"]

        print(f"Q: {question}")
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

    # -----------------------------------------------------------------------
    # STEP 3: Show every policy's score for one question, as a bar chart
    # -----------------------------------------------------------------------
    focus = questions[0][0] if custom else "Can I work remotely on Fridays?"
    print("-" * 72)
    print(f'Every policy\'s score for: "{focus}"\n')
    for score, doc in retriever.score_all(focus):
        print(f"   {doc['source']:<22} {score:6.3f}  {score_bar(score)}")

    print("\nRead it like a race: the policy in first place is the one we hand")
    print("to the AI. Step 6 does exactly that: the complete RAG assistant.")


if __name__ == "__main__":
    main()
