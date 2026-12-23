"""
Step 0 - Check the lab before starting (and fix what we can)

Before a new hire starts on Monday, IT checks that the laptop works and the
handbook links open. This script does the same for the lab. Run it first,
and again whenever something feels off.

What it checks, and what it fixes by itself:

    1. Python version              tells you if it's too old
    2. The toolbox files           tells you which one is missing
    3. The notes (knowledge/)      rebuilds it, or puts back missing notes
    4. Every note                  warns about empty notes, or notes with no
                                   blank lines between topics
    5. Your changes                lists notes you've edited (that's fine)
    6. Search quality              runs the 7 test questions; all should pass
    7. Optional AI models          checks if an embedding model and a chat
                                   model are reachable

How to run:
    python3 00_setup_and_verify.py            check, and fix what's safe
    python3 00_setup_and_verify.py --reset    also put every original note
                                               back as it was (undoes edits)

It ends with one line. "Ready" means every step will run.
"""

import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

results = {"PASS": 0, "FIXED": 0, "WARN": 0, "FAIL": 0}


def report(status, message):
    """Print one result line and count it."""
    results[status] += 1
    print(f"  {status:<5}  {message}")


def main():
    parser = argparse.ArgumentParser(description="Check the lab and fix what can be fixed.")
    parser.add_argument("--reset", action="store_true",
                        help="put every original note back, overwriting your edits")
    options = parser.parse_args()

    print("=" * 72)
    print(" Step 0 - checking the HR Handbook lab")
    print("=" * 72)

    # 1. Python -------------------------------------------------------------
    if sys.version_info >= (3, 8):
        report("PASS", f"Python {sys.version.split()[0]}")
    else:
        report("FAIL", f"Python {sys.version.split()[0]} is too old. Please install 3.8 or newer.")
        return finish()

    # 2. Toolbox files ------------------------------------------------------
    missing = [name for name in ("rag_engine.py", "handbook_data.py")
               if not (HERE / name).exists()]
    if missing:
        report("FAIL", f"Missing file(s): {', '.join(missing)}. "
                       "Copy them back from the original download.")
        return finish()
    report("PASS", "Toolbox files present (rag_engine.py, handbook_data.py)")

    from handbook_data import DEFAULT_NOTES
    from rag_engine import (GOLDEN_QUESTIONS, KNOWLEDGE_DIR, RealEmbedder, Retriever,
                             ToyConceptEmbedder, llm_is_configured, load_env_file,
                             load_notes, restore_default_notes, slice_into_chunks,
                             try_ask_llm)

    # 3. The notes ----------------------------------------------------------
    if options.reset:
        written = restore_default_notes(only_missing=False)
        report("FIXED", f"Reset {len(written)} original notes to how they were")
    else:
        written = restore_default_notes(only_missing=True)
        if written:
            report("FIXED", f"Put back missing original note(s): {', '.join(written)}")
        else:
            report("PASS", f"All {len(DEFAULT_NOTES)} original notes are there")

    # 4. Every note readable and in good shape ------------------------------
    notes = load_notes(quiet=True)
    for note in sorted(KNOWLEDGE_DIR.glob("*.txt")):
        if note.name not in notes:
            report("WARN", f"{note.name} is empty or unreadable, so it's skipped. "
                           "Fix it, delete it, or run with --reset.")

    chunks = slice_into_chunks(notes)
    for filename in notes:
        if sum(1 for chunk in chunks if chunk["source"] == filename) == 1:
            report("WARN", f"{filename} has no blank lines between topics, so it's "
                           "searched as one big slice. Add blank lines between topics.")
    report("PASS", f"{len(notes)} notes readable, cut into {len(chunks)} slices")

    # 5. Edited or extra notes (just so you know) ---------------------------
    edited = [name for name, text in DEFAULT_NOTES.items()
              if name in notes and notes[name] != text]
    extra = [name for name in notes if name not in DEFAULT_NOTES]
    if edited:
        report("WARN", f"You've edited: {', '.join(edited)} (fine for exercises; "
                       "--reset undoes it)")
    if extra:
        report("PASS", f"Your own extra notes: {', '.join(extra)}")

    # 6. Search quality, using the offline toy model ------------------------
    retriever = Retriever(chunks, embedder=ToyConceptEmbedder(), verbose=False)
    misses = []
    for question, expected in GOLDEN_QUESTIONS:
        sources = [chunk["source"] for _, chunk in retriever.search(question, top_k=3)]
        if expected not in sources:
            misses.append(f'"{question}" (should find {expected})')
    if misses:
        for miss in misses:
            report("WARN", f"Search missed {miss}. If you edited notes, that may be why.")
    else:
        report("PASS", f"Search finds the right note for all {len(GOLDEN_QUESTIONS)} "
                       "test questions (toy model, top 3)")

    if retriever.search("Who won the cricket World Cup in 2011?"):
        report("WARN", "An off-topic question got past the 'I don't know' floor.")
    else:
        report("PASS", "Off-topic questions correctly get 'I don't know'")

    # 7. Optional AI models -------------------------------------------------
    load_env_file()
    if os.getenv("USE_TOY_EMBEDDINGS") == "1":
        report("PASS", "Embeddings: toy model chosen with USE_TOY_EMBEDDINGS=1")
    else:
        real = RealEmbedder(os.getenv("EMBED_BASE_URL", "http://localhost:11434/v1"),
                            os.getenv("EMBED_MODEL", "nomic-embed-text"),
                            os.getenv("EMBED_API_KEY", "ollama"))
        try:
            size = len(real.embed("annual leave"))
            report("PASS", f"Real embedding model reachable: {real.name} ({size} numbers per text)")
        except Exception as problem:
            report("WARN", f"No real embedding model ({type(problem).__name__}). Steps 5-7 "
                           "will use the offline toy model. Optional: ollama pull nomic-embed-text")

    if llm_is_configured():
        reply, problem = try_ask_llm([{"role": "user", "content": "Reply with the single word: ready"}])
        if reply:
            report("PASS", f"Chat model reachable: {os.getenv('MODEL')}")
        else:
            report("WARN", f"Chat model is set in .env but not answering ({problem}). "
                           "Steps 3 and 7 will answer offline instead.")
    else:
        report("WARN", "No chat model set up (optional). Steps 3 and 7 will answer "
                       "offline. See .env.example to add one.")

    return finish()


def finish():
    print("-" * 72)
    summary = ", ".join(f"{count} {status}" for status, count in results.items() if count)
    if results["FAIL"]:
        print(f" Not ready: {summary}. Fix the FAIL lines above, then run me again.")
        return 1
    print(f" Ready: {summary}. WARN lines are optional extras, or just for your information.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
