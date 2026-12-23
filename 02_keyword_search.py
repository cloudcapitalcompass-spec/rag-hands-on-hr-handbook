"""
Step 2 - Keyword search: the basic way to search, and where it slips

How keyword search works, in five small moves:

    1. Make the question lower-case   "Fridays" -> "fridays"
    2. Split it into words            ["can", "i", "work", "remotely", ...]
    3. Drop the tiny words            "can", "i", "on" go
    4. Count where the rest appear    "remotely" appears in laptop_and_it.txt!
    5. The note with most points wins

That's all. It's fast and easy to understand, and when you use the same words
as the handbook, it works well.

Its weak spot: it matches SPELLING, not MEANING. Watch for two misses below.

    "Can I work remotely on Fridays?"
        The WFH policy says "hybrid" and "from home", never "remotely".
        The IT policy says "wipe it remotely", so it wins on points. Wrong note.

    "Are my parents covered for hospital bills?"
        The insurance policy says "mother and father", "medical" and "clinic".
        The expense policy says "personal phone bills" and "not covered", so
        it wins on points. Wrong note.

How to run:
    python3 02_keyword_search.py
    python3 02_keyword_search.py "your own question"
"""

# ---------------------------------------------------------------------------
# STEP 1: Import our tools
# ---------------------------------------------------------------------------
#   - `sys`              : lets us read an optional question typed on the
#                          command line (`sys.argv`)
#   - `GOLDEN_QUESTIONS` : our 7-question test set with known right answers
#   - `important_words`  : lower-cases text and removes tiny stop words
#   - `keyword_search`   : counts matching words in each policy and ranks them
#   - `load_notes`       : reads the 6 HR policy files from `knowledge/`
import sys

from rag_engine import GOLDEN_QUESTIONS, important_words, keyword_search, load_notes


# ---------------------------------------------------------------------------
# STEP 2: Run keyword search for one question and print what matched
# ---------------------------------------------------------------------------
def show(question, notes, expected=None):
    """Search for one question and explain what happened."""
    # `keyword_search` returns all policies sorted best-first; `[0]` is the winner.
    score, filename, matched = keyword_search(question, notes)[0]

    print(f"Q: {question}")
    print(f"   words searched for : {important_words(question)}")

    if score == 0:
        print("   result             : no note has any of those words")
        picked = None
    else:
        print(f"   result             : {filename} (score {score}, matched {matched})")
        picked = filename

    if expected:
        verdict = "right note" if picked == expected else f"WRONG - the answer is in {expected}"
        print(f"   verdict            : {verdict}")
    print()
    return picked == expected


def main():
    notes = load_notes()

    print("=" * 72)
    print(" Step 2 - keyword search over the HR handbook")
    print("=" * 72 + "\n")

    if len(sys.argv) > 1:
        show(" ".join(sys.argv[1:]), notes)
        return

    right = sum(show(question, notes, expected) for question, expected in GOLDEN_QUESTIONS)

    print("-" * 72)
    print(f"Keyword search found the right note for {right} of {len(GOLDEN_QUESTIONS)} questions.\n")
    print("Look at the two misses: 'remotely' matched 'wipe it remotely' in the")
    print("IT policy, and 'bills' matched 'phone bills' in expense claims.")
    print("Smarter keyword search (like BM25) helps a bit, but no keyword search")
    print("knows that 'parents' means 'mother and father'. It matches spelling,")
    print("not meaning.\n")
    print("There's one more limit: even when it's right, keyword search gives you")
    print("a whole POLICY to read. Rohan wanted a short ANSWER.")
    print("Step 3 adds an AI to write that answer. Together, that's RAG.")


if __name__ == "__main__":
    main()
