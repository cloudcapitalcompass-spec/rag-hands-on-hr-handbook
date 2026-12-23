"""
Step 4 - Topic fingerprints: what an EMBEDDING really is (no AI needed)

Keyword search failed because it compares spelling. To compare meaning, a
computer needs meaning written as numbers. That's what an embedding is.

Let's make one by hand, using our six HR policies. Score each policy from 0
to 10 on five topics, always in this order:

        [time off, remote work, health & medical, money & claims, commute & office]

    health_insurance.txt   [0, 0, 10, 4, 0]    mostly medical, a bit of money
    office_shuttle.txt     [0, 0, 0, 1, 10]    almost all commute

Those five numbers are the policy's TOPIC FINGERPRINT. Compare the numbers and
you can tell what a policy is about without reading it.

A real embedding is the same idea:
    - there are hundreds of numbers, not 5 (768 for nomic-embed-text),
    - and an AI learns them by reading billions of sentences.

What this script does:
    1. Gives the six policies a hand-made fingerprint.
    2. Turns Rohan's question ("Are my parents covered for hospital bills?")
       into a fingerprint too.
    3. Works out cosine similarity for one pair, step by step, on screen.
    4. Ranks every policy against the question. That ranking IS searching.
    5. Shows why cosine ignores length (a short question vs a long policy).

How to run:
    python3 04_embeddings_and_cosine.py
"""

# ---------------------------------------------------------------------------
# STEP 1: Import our tools and define the 5 HR topics + 6 policy fingerprints
# ---------------------------------------------------------------------------
#   - `math`              : gives us `sqrt` (square root) to measure list length
#   - `cosine_similarity` : compares two fingerprints (0 = unrelated, 1 = same mix)
#   - `score_bar`         : draws a simple visual bar like `#######...`
import math

from rag_engine import cosine_similarity, score_bar

# Every fingerprint MUST list these five topics in this exact order,
# otherwise we would compare "remote work" with "health & medical".
TOPICS = ["time off", "remote work", "health & medical", "money & claims", "commute & office"]

# Hand-scored 0..10 topic fingerprints for our 6 Northstar Labs HR policies.
POLICIES = {
    "health_insurance.txt": [0, 0, 10, 4, 0],
    "expense_claims.txt":   [0, 0, 0, 10, 3],
    "leave_policy.txt":     [10, 1, 2, 0, 0],
    "wfh_and_hours.txt":    [2, 10, 0, 3, 2],
    "office_shuttle.txt":   [0, 0, 0, 1, 10],
    "laptop_and_it.txt":    [0, 2, 0, 0, 1],
}


# ---------------------------------------------------------------------------
# STEP 2: The two building blocks of cosine similarity (dot product & length)
# ---------------------------------------------------------------------------
def dot_product(a, b):
    """Multiply the numbers in the same places, then add them up."""
    return sum(x * y for x, y in zip(a, b))


def length(a):
    """The list's "size": square each number, add, square root. [3, 4] -> 5."""
    return math.sqrt(sum(x * x for x in a))


def main():
    print("=" * 72)
    print(" Step 4 - topic fingerprints and cosine similarity")
    print("=" * 72 + "\n")

    # The question and the policies must use the same topics in the same
    # order, or we'd be comparing "remote work" with "health & medical".
    question_text = "Are my parents covered for hospital bills?"
    question = [0, 0, 9, 4, 0]
    print(f'Question: "{question_text}"')
    print(f"As a fingerprint {TOPICS}:\n  {question}\n")

    insurance = POLICIES["health_insurance.txt"]
    dot = dot_product(question, insurance)
    print("Worked example, the question vs health_insurance.txt:")
    print("  multiply and add   = " + " + ".join(f"{q}*{p}" for q, p in zip(question, insurance)) + f" = {dot}")
    print("  length of question = sqrt(" + " + ".join(f"{q}^2" for q in question) + f") = {length(question):.3f}")
    print("  length of policy   = sqrt(" + " + ".join(f"{p}^2" for p in insurance) + f") = {length(insurance):.3f}")
    print(f"  cosine             = {dot} / ({length(question):.3f} x {length(insurance):.3f}) = "
          f"{cosine_similarity(question, insurance):.3f}\n")

    ranking = sorted(((cosine_similarity(question, fingerprint), name)
                      for name, fingerprint in POLICIES.items()), reverse=True)
    print("Every policy, ranked by how well it matches the question:")
    for score, name in ranking:
        print(f"  {name:<22} {score:5.3f}  {score_bar(score)}")

    print("\nThe question never says 'medical' or 'insurance', yet the insurance")
    print("policy wins, and expense_claims.txt (keyword search's wrong pick)")
    print("falls far behind. We searched by topic, not by exact words.\n")

    # A long policy has "more of everything" than a one-line question, but
    # it can still be about exactly the same thing.
    long_policy = [value * 2 for value in question]
    distance = math.sqrt(sum((x - y) ** 2 for x, y in zip(question, long_policy)))
    print("The length test (same topics, twice as much text):")
    print(f"  one-line question  {question}")
    print(f"  two-page policy    {long_policy}")
    print(f"  plain distance     = {distance:.2f}    (looks like two different things)")
    print(f"  cosine similarity  = {cosine_similarity(question, long_policy):.3f}   (same topics, correctly)\n")

    print("-" * 72)
    print("Take-away: an embedding is a fingerprint of meaning, and cosine")
    print("similarity tells you how alike two fingerprints are. Step 5 uses a")
    print("real (or toy) embedding model on the handbook.")


if __name__ == "__main__":
    main()
