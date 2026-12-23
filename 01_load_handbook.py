"""
Step 1 - Read the HR handbook (what search searches through)

It's Rohan's first week at Northstar Labs. He's great at his job, but he
doesn't know THIS company's rules yet: how many leave days he gets, whether
he can work from home on Fridays, or how to add his parents to medical cover.

All of those rules live in the company's HR handbook — six plain text files
in `knowledge/`. Every search starts by reading them.

What this script does:
    1. Reads every `.txt` file in `knowledge/` (and rebuilds the folder if
       it's missing).
    2. Prints a short table of contents.
    3. Shows one policy in full, so you can see it's just ordinary text.

How to run:
    python3 01_load_handbook.py
"""

# ---------------------------------------------------------------------------
# STEP 1: Import our handbook loader from `rag_engine.py`
# ---------------------------------------------------------------------------
# Think of `rag_engine.py` as our shared toolbox. `load_notes` reads every
# `.txt` file from `knowledge/` and returns a dictionary mapping each
# filename (e.g. "leave_policy.txt") to its full text.
from rag_engine import load_notes


# ---------------------------------------------------------------------------
# STEP 2: Load the handbook and print a simple table of contents
# ---------------------------------------------------------------------------
def main():
    # Read all 6 HR policy files into memory. If `knowledge/` is missing or
    # empty, `load_notes()` automatically rebuilds it from `handbook_data.py`.
    notes = load_notes()

    print("=" * 72)
    print(" Northstar Labs - what's in the HR handbook?")
    print("=" * 72)

    print(f"{'note (file)':<22}{'words':>6}   title")
    print("-" * 72)

    total_words = 0
    for filename, text in notes.items():
        words = len(text.split())
        total_words += words
        title = text.strip().splitlines()[0]
        print(f"{filename:<22}{words:>6}   {title[:42]}")

    print("-" * 72)
    print(f"{len(notes)} notes, {total_words} words in all.\n")

    example = "wfh_and_hours.txt" if "wfh_and_hours.txt" in notes else next(iter(notes))
    print(f"Here's {example}, exactly as HR wrote it:\n")
    print(notes[example])

    print("-" * 72)
    print("Could ChatGPT know Northstar Labs gives a 15,000 rupee home-desk")
    print("stipend? No — this company doesn't exist, and these policies were")
    print("never on the internet.")
    print("Finding the right policy for a new hire's question is a SEARCH")
    print("problem. Step 2 tries the simplest kind of search there is.")


if __name__ == "__main__":
    main()
