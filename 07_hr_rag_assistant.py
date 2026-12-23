"""
Step 7 - Asha, the HR handbook helper (the complete RAG loop)

Everything from Steps 1 to 6, joined together:

            employee question
                   |
                   v
      make the question's         ----->  compare it with every slice
      fingerprint (embedding)             of the handbook (cosine)
                                                   |
                                     best 3 slices above the floor
                                                   v
      Asha writes a short,        <-----  message = HR rules
      friendly answer with sources        + numbered slices + question

    R  Retrieve   search by meaning, over slices (Steps 4-6)
    A  Augment    put the numbered slices and the HR rules in the message
    G  Generate   a chat model writes the answer and names its sources

Two ways to run it:

    OFFLINE (the default, nothing to set up): Asha shows the slices she found
    and the exact message she'd send to an AI, then quotes the best slice.
    That's already the hard part of RAG. The AI only does the wording.

    WITH A CHAT MODEL: copy `.env.example` to `.env` and fill it in (free with
    Ollama on your laptop). If the model fails to answer in the middle of a
    chat, Asha says so and gives the offline answer instead of crashing.

How to run:
    python3 07_hr_rag_assistant.py            # chat; type quit to stop
    python3 07_hr_rag_assistant.py --ask "Can I work remotely on Fridays?"
    python3 07_hr_rag_assistant.py --compare  # answers with AND without RAG
    python3 07_hr_rag_assistant.py --show-prompt
    python3 07_hr_rag_assistant.py --top-k 5

Good questions to try:
    Can I work remotely on Fridays?
    Are my parents covered for hospital bills?
    If I work late on a Friday, can I take the shuttle or a cab?
    Who won the cricket World Cup in 2011?     (Asha should say she doesn't know)
"""

import argparse
import textwrap

from rag_engine import (Retriever, build_grounded_messages, build_ungrounded_messages,
                         llm_is_configured, load_notes, offline_answer, say,
                         slice_into_chunks, try_ask_llm)


def print_prompt(messages):
    print("\n   ---------- message sent to the chat model ----------")
    for message in messages:
        print(f"   [{message['role'].upper()}]")
        for line in message["content"].splitlines():
            print(textwrap.fill(line, 76, initial_indent="   ", subsequent_indent="   ") if line else "")
    print("   -----------------------------------------------------")


def indent(text):
    return text.replace("\n", "\n      ")


def answer(question, retriever, use_llm, compare, show_prompt, top_k):
    hits = retriever.search(question, top_k=top_k)                       # R

    print("\n   Asha checked the HR handbook and found:")
    if hits:
        for number, (score, chunk) in enumerate(hits, start=1):
            print(f"     [{number}] {chunk['source']}, slice {chunk['slice']}  (score {score:.2f})")
    else:
        print("     nothing useful.")

    messages = build_grounded_messages(question, hits)                   # A
    if show_prompt or not use_llm:
        print_prompt(messages)

    if not use_llm:
        print(f"\nAsha (offline): {offline_answer(hits)}")
        return

    if compare:
        print("\nWITHOUT RAG (the AI guesses from what it already knows):")
        reply, problem = try_ask_llm(build_ungrounded_messages(question))
        print("   " + indent(reply) if reply else f"   (no reply: {problem})")
        print("\nWITH RAG (the AI reads the handbook first):")

    reply, problem = try_ask_llm(messages)                               # G
    if reply is None:
        say("heal", f"The chat model didn't answer ({problem}). Here's the offline answer instead.")
        reply = offline_answer(hits)
    print(f"\nAsha: {indent(reply)}")


def main():
    parser = argparse.ArgumentParser(description="Asha, the Northstar Labs HR handbook helper")
    parser.add_argument("--ask", help="ask one question and stop")
    parser.add_argument("--compare", action="store_true",
                        help="also show the answer WITHOUT RAG (needs a chat model)")
    parser.add_argument("--show-prompt", action="store_true",
                        help="print the full message sent to the chat model")
    parser.add_argument("--top-k", type=int, default=3,
                        help="how many slices to fetch (default 3)")
    options = parser.parse_args()

    if options.top_k < 1:
        say("heal", f"--top-k {options.top_k} doesn't make sense, so I'm using 1.")
        options.top_k = 1

    # Done once, before any question: read the handbook, slice it, fingerprint it.
    retriever = Retriever(slice_into_chunks(load_notes()))

    use_llm = llm_is_configured()
    if not use_llm:
        say("info", "No chat model set up (see .env.example), so Asha works OFFLINE:")
        say("info", "she finds the right slices and builds the message, then quotes the best one.")
        if options.compare:
            say("info", "--compare needs a chat model, so I'll skip it.")
        print()

    print("=" * 60)
    print("   Asha - Northstar Labs HR handbook helper")
    print(f"   {len(retriever.chunks)} slices of notes ready. Type 'quit' to leave.")
    print("=" * 60)

    if options.ask:
        print(f"\nYou: {options.ask}")
        answer(options.ask, retriever, use_llm, options.compare and use_llm,
               options.show_prompt, options.top_k)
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
        answer(question, retriever, use_llm, options.compare and use_llm,
               options.show_prompt, options.top_k)


if __name__ == "__main__":
    main()
