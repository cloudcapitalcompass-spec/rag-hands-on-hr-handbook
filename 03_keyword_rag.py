"""
Step 3 - Our first RAG: keyword search + an AI that writes the answer

Search finds the right page. An AI chat model writes a nice answer, but it
doesn't know this company. Put them together and you get RAG (Retrieval-
Augmented Generation). It's an open-book exam for the AI:

    R  Retrieve   find the most useful note (here, with keyword search)
    A  Augment    put that note in front of the AI, with some rules
    G  Generate   the AI writes the answer, using only that note

This step uses the simple keyword search from Step 2 on purpose, so you can
see both sides:

    - When keyword search finds the right note, the answer is good.
    - When it finds the WRONG note ("Can I work remotely on Fridays?"), the
      AI only has the IT policy to read. It can only be as right as its page.

That second case is why Steps 4 to 6 exist: we need to search by meaning.

How to run:
    python3 03_keyword_rag.py
    python3 03_keyword_rag.py "your own question"

No chat model? That's fine. You'll see the exact message the AI would get.
To see the AI answer, copy `.env.example` to `.env` (Ollama is free).
"""

# ---------------------------------------------------------------------------
# STEP 1: Import our tools
# ---------------------------------------------------------------------------
#   - `sys`      : reads an optional custom question from the command line
#   - `textwrap` : wraps long lines so the prompt prints neatly in a terminal
#   - `rag_engine` helpers:
#       * `keyword_search`          : the R (Retrieve) step in this script
#       * `build_grounded_messages` : the A (Augment) step — rules + notes + question
#       * `try_ask_llm`             : the G (Generate) step — calls the AI model
#       * `offline_answer`          : fallback when no chat model is configured
import sys
import textwrap

from rag_engine import (build_grounded_messages, keyword_search, llm_is_configured,
                         load_notes, offline_answer, say, try_ask_llm, whole_note_chunks)

# Two demo questions: one where keyword search succeeds, and one where it
# hands the AI the wrong policy (so you can see RAG's weak spot).
DEMO_QUESTIONS = [
    "How many days of annual leave do I get?",   # keyword search gets this right
    "Can I work remotely on Fridays?",           # ...and this one wrong
]


# ---------------------------------------------------------------------------
# STEP 2: Retrieve (R) — pick the single best policy using keyword search
# ---------------------------------------------------------------------------
def keyword_retrieve(question, notes):
    """R: return the single best note as a (score, chunk) pair, or nothing."""
    score, filename, _ = keyword_search(question, notes)[0]
    if score == 0:
        return []
    chunk = next(c for c in whole_note_chunks(notes) if c["source"] == filename)
    return [(score, chunk)]


# ---------------------------------------------------------------------------
# STEP 3: Run the full R -> A -> G loop for one question
# ---------------------------------------------------------------------------
def show_prompt(messages):
    print("   --- what the AI is sent ---")
    for message in messages:
        print(f"   [{message['role'].upper()}]")
        for line in message["content"].splitlines():
            print(textwrap.fill(line, 76, initial_indent="   ", subsequent_indent="   ") if line else "")
    print("   ---------------------------")


def run(question, notes, use_llm):
    hits = keyword_retrieve(question, notes)                 # R
    messages = build_grounded_messages(question, hits)       # A

    print(f"\nYou: {question}")
    found = hits[0][1]["source"] if hits else "nothing"
    print(f"   keyword search gave the AI: {found}")

    if not use_llm:
        show_prompt(messages)
        if hits:
            print(f"\nAsha (offline): I'd have to answer from {found}, the note shown above.")
        else:
            print(f"\nAsha (offline): {offline_answer(hits)}")
        return

    reply, problem = try_ask_llm(messages)                   # G
    if reply is None:
        say("heal", f"The chat model didn't answer ({problem}). Showing the offline answer.")
        reply = offline_answer(hits)
    print(f"\nAsha: {reply}")


def main():
    notes = load_notes()
    use_llm = llm_is_configured()

    print("=" * 72)
    print(" Step 3 - our first RAG, using keyword search")
    print("=" * 72)
    if not use_llm:
        say("info", "No chat model set up, so you'll see the prompt instead of an AI reply.")

    questions = [" ".join(sys.argv[1:])] if len(sys.argv) > 1 else DEMO_QUESTIONS
    for question in questions:
        run(question, notes, use_llm)

    print("\n" + "-" * 72)
    print("The second question was given the IT policy, which says nothing about")
    print("working from home on Fridays. A careful AI says it doesn't know. Either")
    print("way, the answer was lost in the SEARCH step, before the AI even saw it.")
    print("Takeaway: RAG is only as good as its search. Step 4 shows how to search")
    print("by meaning instead of spelling, using embeddings.")


if __name__ == "__main__":
    main()
