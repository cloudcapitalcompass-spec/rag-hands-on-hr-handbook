"""
Step 6 - Asha, the HR handbook helper (the complete RAG loop)

Everything from Steps 1 to 5, joined together:

    SETUP (once, at startup)
        read the 6 HR policies -> turn each one into numbers -> keep them
        in memory (the "index")

    EVERY QUESTION
        R  Retrieve   turn the question into numbers and pick the single
                      closest policy (cosine similarity)
        A  Augment    put the HR rules + that policy + the question into
                      one message
        G  Generate   a chat model writes a short answer using ONLY that policy

Two ways to run it:

    OFFLINE (the default, nothing to set up): Asha shows which policy she
    found and the exact message she'd send to an AI, then quotes the policy.
    That's already the hard part of RAG. The AI only does the wording.

    WITH A CHAT MODEL: copy `.env.example` to `.env` and fill it in (free with
    Ollama on your laptop). If the model fails to answer, Asha says so and
    gives the offline answer instead of crashing.

How to run:
    python3 06_hr_rag_assistant.py            # chat; type quit to stop
    python3 06_hr_rag_assistant.py --ask "Can I work remotely on Fridays?"
    python3 06_hr_rag_assistant.py --compare  # answers with AND without RAG
    python3 06_hr_rag_assistant.py --show-prompt

Good questions to try:
    Can I work remotely on Fridays?
    Are my parents covered for hospital bills?
    What is the meal limit for travel expenses?
"""

# ---------------------------------------------------------------------------
# STEP 1: Import our tools
# ---------------------------------------------------------------------------
#   - `argparse` : reads options like --ask and --compare from the command line
#   - `textwrap` : wraps long lines so the prompt prints neatly
#   - `rag_engine` helpers:
#       * `Retriever`                 : the index + meaning search (the R)
#       * `build_grounded_messages`   : rules + policy + question (the A)
#       * `try_ask_llm`               : asks the chat model (the G)
#       * `build_ungrounded_messages` : the same question with no policy, to
#                                       show what happens WITHOUT RAG
import argparse
import textwrap

from rag_engine import (Retriever, build_grounded_messages, build_ungrounded_messages,
                         llm_is_configured, load_notes, offline_answer, say,
                         try_ask_llm, whole_notes)


# ---------------------------------------------------------------------------
# STEP 2: Small printing helpers
# ---------------------------------------------------------------------------
def print_prompt(messages):
    """Show exactly what the chat model receives (the Augment step)."""
    print("\n   ---------- message sent to the chat model ----------")
    for message in messages:
        print(f"   [{message['role'].upper()}]")
        for line in message["content"].splitlines():
            print(textwrap.fill(line, 76, initial_indent="   ", subsequent_indent="   ") if line else "")
    print("   -----------------------------------------------------")


def indent(text):
    return text.replace("\n", "\n      ")


# ---------------------------------------------------------------------------
# STEP 3: Answer one question with Retrieve -> Augment -> Generate
# ---------------------------------------------------------------------------
def answer(question, retriever, use_llm, compare, show_prompt):
    score, document = retriever.search(question)                          # R
    print(f"\n   Asha checked the HR handbook and picked: "
          f"{document['source']}  (cosine {score:.3f})")

    messages = build_grounded_messages(question, document)                # A
    if show_prompt or not use_llm:
        print_prompt(messages)

    if not use_llm:
        print(f"\nAsha (offline): {indent(offline_answer(document))}")
        return

    if compare:
        print("\nWITHOUT RAG (the AI guesses from what it already knows):")
        reply, problem = try_ask_llm(build_ungrounded_messages(question))
        print("   " + indent(reply) if reply else f"   (no reply: {problem})")
        print("\nWITH RAG (the AI reads the handbook policy first):")

    reply, problem = try_ask_llm(messages)                                # G
    if reply is None:
        say("heal", f"The chat model didn't answer ({problem}). Here's the offline answer instead.")
        reply = offline_answer(document)
    print(f"\nAsha: {indent(reply)}")


# ---------------------------------------------------------------------------
# STEP 4: Build the index once, then answer one question or chat
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Asha, the Northstar Labs HR handbook helper")
    parser.add_argument("--ask", help="ask one question and stop")
    parser.add_argument("--compare", action="store_true",
                        help="also show the answer WITHOUT RAG (needs a chat model)")
    parser.add_argument("--show-prompt", action="store_true",
                        help="print the full message sent to the chat model")
    options = parser.parse_args()

    # Setup, done once: read the handbook and fingerprint every policy.
    retriever = Retriever(whole_notes(load_notes()))

    use_llm = llm_is_configured()
    if not use_llm:
        say("info", "No chat model set up (see .env.example), so Asha works OFFLINE:")
        say("info", "she finds the right policy and builds the message, then quotes the policy.")
        if options.compare:
            say("info", "--compare needs a chat model, so I'll skip it.")
        print()

    print("=" * 60)
    print("   Asha - Northstar Labs HR handbook helper")
    print(f"   {len(retriever.documents)} HR policies indexed. Type 'quit' to leave.")
    print("=" * 60)

    if options.ask:
        print(f"\nYou: {options.ask}")
        answer(options.ask, retriever, use_llm, options.compare and use_llm, options.show_prompt)
        return

    while True:
        try:
            question = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            question = "quit"
        if not question:
            continue
        if question.lower() in {"quit", "exit", "bye"}:
            print("\nAsha: Welcome to Northstar Labs! Reach out anytime.")
            break
        answer(question, retriever, use_llm, options.compare and use_llm, options.show_prompt)


if __name__ == "__main__":
    main()
