"""
Step 6 - Slice, rank, and know when to stop (chunking, top-K, the floor)

Step 5 works, but three problems are waiting for us.

    1. Whole notes are too big.
       The insurance policy covers medical cover, parents, cashless care,
       dental AND counselling. Ask about dental and the AI gets the whole
       page, mostly useless.
       FIX - CHUNKING: cut every note into paragraph "slices".

    2. Some answers need more than one slice.
       "If I work late on a Friday, can I take the shuttle or a cab?" needs
       the evening shuttle timings AND the late-night cab rule. Those are in
       different paragraphs.
       FIX - TOP-K: return the K best slices, wherever they come from. Try
       this question with K = 1 and then K = 3 in Step 7 and see what changes.

    3. Something always wins, even when nothing fits.
       "Who won the cricket World Cup in 2011?" still has a "best" HR policy.
       FIX - A FLOOR: below a minimum score, return nothing, so the assistant
       can honestly say "I don't know".

How to run:
    python3 06_chunking_topk_and_floor.py
    python3 06_chunking_topk_and_floor.py "your own question"
"""

# ---------------------------------------------------------------------------
# STEP 1: Import our tools and pick 3 demo questions
# ---------------------------------------------------------------------------
#   - `slice_into_chunks` : cuts each policy into paragraph-sized slices
#                           (6 policies -> 30 slices), keeping the policy title
#   - `Retriever`         : embeds every slice once and applies top-K + floor
import sys

from rag_engine import Retriever, load_notes, score_bar, slice_into_chunks

# Three questions chosen to demonstrate all three ideas:
#   1. one exact slice, 2. two slices combined, 3. off-topic rejected by floor.
DEMO_QUESTIONS = [
    "Are my parents covered for hospital bills?",                   # one exact slice
    "If I work late on a Friday, can I take the shuttle or a cab?", # needs two slices
    "Who won the cricket World Cup in 2011?",                       # should find nothing
]


# ---------------------------------------------------------------------------
# STEP 2: Search the sliced index with top-K and the "I don't know" floor
# ---------------------------------------------------------------------------
def show(question, retriever, top_k=3):
    # `search` returns at most `top_k` slices that beat the minimum score floor.
    hits = retriever.search(question, top_k=top_k)
    print(f"Q: {question}")

    if not hits:
        print(f"   Nothing scored above the floor "
              f"({retriever.embedder.suggested_min_score}). Honest answer: 'I don't know'.\n")
        return

    for rank, (score, chunk) in enumerate(hits, start=1):
        preview = chunk["text"][:88] + ("..." if len(chunk["text"]) > 88 else "")
        print(f"   #{rank}  {score:.3f} {score_bar(score, 20)}  {chunk['source']}, slice {chunk['slice']}")
        print(f'        "{preview}"')
    print()


def main():
    notes = load_notes()
    chunks = slice_into_chunks(notes)
    retriever = Retriever(chunks)

    print("=" * 72)
    print(" Step 6 - slicing, top-K and the 'I don't know' floor")
    print("=" * 72 + "\n")
    print(f"{len(notes)} notes became {len(chunks)} slices:")
    for filename in notes:
        print(f"   {filename:<22} {sum(1 for c in chunks if c['source'] == filename)} slices")
    print()

    questions = [" ".join(sys.argv[1:])] if len(sys.argv) > 1 else DEMO_QUESTIONS
    for question in questions:
        show(question, retriever)

    print("-" * 72)
    print("How big should a slice be? There's no perfect size:")
    print("  - too small (one sentence) and it loses context.")
    print("  - too big (a whole page) and the one useful line gets lost.")
    print("Paragraphs are a good start. Real systems often use a few hundred")
    print("words, with a little overlap so no sentence gets cut in half.")
    print("Step 7 hands these slices to an AI: the complete assistant.")


if __name__ == "__main__":
    main()
