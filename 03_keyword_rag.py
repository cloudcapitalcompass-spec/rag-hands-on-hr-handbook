"""
Step 3 - Our first RAG: keyword search + an AI that writes the answer

Search finds the right page. An AI chat model writes a nice answer, but it
doesn't know this company. Put them together and you get RAG (Retrieval-
Augmented Generation). It's an open-book exam for the AI:

    R  Retrieve   find the most useful policy (here, with keyword search)
    A  Augment    put that policy in front of the AI, with some rules
    G  Generate   the AI writes the answer, using only that policy

This step uses the simple keyword search from Step 2 on purpose, so you can
see both sides:

    - When keyword search finds the right policy, the answer is good.
    - When it finds the WRONG policy ("Can I work remotely on Fridays?"), the
      AI only has the IT policy to read. It can only be as right as its page.

That second case is why Steps 4 and 5 exist: we need to search by meaning.

How to run (needs Ollama with qwen3:4b):
    python3 03_keyword_rag.py
    python3 03_keyword_rag.py "your own question"
"""

# ---------------------------------------------------------------------------
# STEP 1: Import our tools
# ---------------------------------------------------------------------------
#   - `sys`                     : reads an optional question from the command line
#   - `keyword_search`          : the R (Retrieve) step in this script
#   - `build_grounded_messages` : the A (Augment) step - rules + policy + question
#   - `ask_llm`                 : the G (Generate) step - the AI writes the answer
import sys

from rag_engine import ask_llm, build_grounded_messages, keyword_search, load_notes

# Two demo questions: one where keyword search succeeds, and one where it
# hands the AI the wrong policy (so you can see RAG's weak spot).
DEMO_QUESTIONS = [
    "How many days of annual leave do I get?",   # keyword search gets this right
    "Can I work remotely on Fridays?",           # ...and this one wrong
]


# ---------------------------------------------------------------------------
# STEP 2: Run Retrieve -> Augment -> Generate for one question
# ---------------------------------------------------------------------------
def run(question, notes):
    score, filename, _ = keyword_search(question, notes)[0]                # R
    document = {"source": filename, "text": notes[filename].strip()}
    messages = build_grounded_messages(question, document)                # A

    print(f"\nYou: {question}")
    print(f"   keyword search gave the AI: {filename}")
    print(f"\nAsha: {ask_llm(messages)}")                                   # G


# ---------------------------------------------------------------------------
# STEP 3: Load the handbook and run the demo questions
# ---------------------------------------------------------------------------
def main():
    notes = load_notes()

    print("=" * 72)
    print(" Step 3 - our first RAG, using keyword search")
    print("=" * 72)

    questions = [" ".join(sys.argv[1:])] if len(sys.argv) > 1 else DEMO_QUESTIONS
    for question in questions:
        run(question, notes)

    print("\n" + "-" * 72)
    print("The second question was given the IT policy, which says nothing about")
    print("working from home on Fridays. A careful AI says it doesn't know. Either")
    print("way, the answer was lost in the SEARCH step, before the AI even saw it.")
    print("Takeaway: RAG is only as good as its search. Step 4 shows how to search")
    print("by meaning instead of spelling, using embeddings.")


if __name__ == "__main__":
    main()
