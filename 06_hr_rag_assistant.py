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
        G  Generate   the chat model writes a short answer using ONLY that policy

How to run (needs Ollama with nomic-embed-text and qwen3:4b):
    python3 06_hr_rag_assistant.py            # chat; type quit to stop
    python3 06_hr_rag_assistant.py --ask "Can I work remotely on Fridays?"
    python3 06_hr_rag_assistant.py --compare --ask "Are my parents covered for hospital bills?"
    python3 06_hr_rag_assistant.py --show-prompt --ask "What is the meal limit for travel expenses?"
"""

# ---------------------------------------------------------------------------
# STEP 1: Import our tools
# ---------------------------------------------------------------------------
#   - `argparse` : reads options like --ask and --compare from the command line
#   - `rag_engine` helpers:
#       * `Retriever`                 : the index + meaning search (the R)
#       * `build_grounded_messages`   : rules + policy + question (the A)
#       * `ask_llm`                   : asks the chat model (the G)
#       * `build_ungrounded_messages` : the same question with no policy, to
#                                       show what happens WITHOUT RAG
import argparse

from rag_engine import (Retriever, ask_llm, build_grounded_messages,
                         build_ungrounded_messages, load_notes)


# ---------------------------------------------------------------------------
# STEP 2: Answer one question with Retrieve -> Augment -> Generate
# ---------------------------------------------------------------------------
def answer(question, retriever, compare, show_prompt):
    score, document = retriever.search(question)                          # R
    print(f"\n   Asha checked the HR handbook and picked: "
          f"{document['source']}  (cosine {score:.3f})")

    messages = build_grounded_messages(question, document)                # A
    if show_prompt:
        print("\n   ---------- message sent to the chat model ----------")
        for message in messages:
            print(f"   [{message['role'].upper()}]\n{message['content']}\n")
        print("   -----------------------------------------------------")

    if compare:
        print("\nWITHOUT RAG (the AI guesses from what it already knows):")
        print(ask_llm(build_ungrounded_messages(question)))
        print("\nWITH RAG (the AI reads the handbook policy first):")

    print(f"\nAsha: {ask_llm(messages)}")                                   # G


# ---------------------------------------------------------------------------
# STEP 3: Build the index once, then answer one question or chat
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Asha, the Northstar Labs HR handbook helper")
    parser.add_argument("--ask", help="ask one question and stop")
    parser.add_argument("--compare", action="store_true",
                        help="also show the answer WITHOUT RAG")
    parser.add_argument("--show-prompt", action="store_true",
                        help="print the full message sent to the chat model")
    options = parser.parse_args()

    # Setup, done once: read the handbook and fingerprint every policy.
    retriever = Retriever(load_notes())

    print("=" * 60)
    print("   Asha - Northstar Labs HR handbook helper")
    print(f"   {len(retriever.documents)} HR policies indexed. Type 'quit' to leave.")
    print("=" * 60)

    if options.ask:
        print(f"\nYou: {options.ask}")
        answer(options.ask, retriever, options.compare, options.show_prompt)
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
        answer(question, retriever, options.compare, options.show_prompt)


if __name__ == "__main__":
    main()
