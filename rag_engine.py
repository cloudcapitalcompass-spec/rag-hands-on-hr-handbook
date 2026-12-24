"""
rag_engine.py - the shared toolbox for the Northstar Labs HR handbook lab

Every step imports its tools from this one file. The tools are in the same
order as the blog tells the story:

    1. Settings         OLLAMA_URL, CHAT_MODEL, EMBED_MODEL
    2. The handbook     load_notes()
    3. Keyword search   important_words(), keyword_search()
    4. Embeddings       create_embedding()
    5. Comparing        cosine_similarity(), score_bar()
    6. Finding          Retriever              (the index + meaning search)
    7. The prompt       SYSTEM_PROMPT, build_grounded_messages()
    8. Answering        ask_llm()
    9. Practice         GOLDEN_QUESTIONS

Needs only Python 3.8+ (nothing to pip install). Steps 3, 5 and 6 also need
Ollama running on your laptop with two free models:

    ollama pull nomic-embed-text     # turns text into 768 numbers
    ollama pull qwen3:4b             # writes Asha's answers
"""

# ---------------------------------------------------------------------------
# STEP 0: Import the tools we need (all built into Python)
# ---------------------------------------------------------------------------
#   - `json`           : turns Python data into the text Ollama expects, and back
#   - `math`           : gives us `sqrt` for cosine similarity
#   - `re`             : finds words in text, and removes a model's <think> notes
#   - `urllib.request` : sends web requests to Ollama (like a tiny browser)
#   - `Path`           : builds file paths that work on Mac, Windows and Linux
import json
import math
import re
import urllib.request
from pathlib import Path


# ===========================================================================
# 1. SETTINGS
# ===========================================================================
# Ollama runs AI models on your own laptop and listens at this address.
# Change the model names here if you want to try different ones.
OLLAMA_URL = "http://localhost:11434/v1"
CHAT_MODEL = "qwen3:4b"
EMBED_MODEL = "nomic-embed-text"

# All paths start from this file's folder, so the lab works no matter which
# folder your terminal is in.
KNOWLEDGE_DIR = Path(__file__).resolve().parent / "knowledge"


# ===========================================================================
# 2. THE HANDBOOK - reading the HR policy files
# ===========================================================================
def load_notes():
    """Return {filename: text} for every `.txt` policy in `knowledge/`.

    Example: {"leave_policy.txt": "Northstar Labs - Leave Policy ...", ...}
    """
    notes = {}
    for note in sorted(KNOWLEDGE_DIR.glob("*.txt")):
        notes[note.name] = note.read_text(encoding="utf-8")

    if not notes:
        raise SystemExit(f"No .txt files found in {KNOWLEDGE_DIR}. "
                         "Make sure the knowledge/ folder sits next to this file.")
    return notes


# ===========================================================================
# 3. KEYWORD SEARCH - the basic, word-based way to search
# ===========================================================================
# "Stop words" are tiny words that appear everywhere ("the", "is", "my").
# If we counted them, every policy would get points for nothing.
STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "do", "does", "did", "can", "could",
    "i", "me", "my", "you", "your", "we", "our", "it", "its", "to", "of",
    "on", "in", "at", "for", "and", "or", "if", "be", "there", "what",
    "how", "when", "where", "which", "who", "any", "get", "have", "has",
    "with", "this", "that", "will", "would", "should", "some", "something",
    "anything", "s", "t", "from",
}


def important_words(text):
    """Lower-case the text, split it into words, and drop the stop words.

    "Can I work remotely on Fridays?" -> ["work", "remotely", "fridays"]
    """
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [word for word in words if word not in STOP_WORDS]


def keyword_search(question, notes):
    """Score every policy by how often the question's words appear in it.

    Returns [(score, filename, {word: count}), ...] with the best first.
    """
    question_words = important_words(question)
    results = []

    for filename, text in notes.items():
        policy_words = important_words(text)
        matched = {word: policy_words.count(word)
                   for word in dict.fromkeys(question_words)   # each word once
                   if word in policy_words}
        results.append((sum(matched.values()), filename, matched))

    results.sort(key=lambda item: item[0], reverse=True)
    return results


# ===========================================================================
# 4. EMBEDDINGS - turning text into numbers that carry meaning
# ===========================================================================
def _post_to_ollama(path, payload):
    """Send a request to Ollama and return its JSON reply.

    If Ollama isn't running, stop with a clear message instead of a long error.
    """
    request = urllib.request.Request(
        f"{OLLAMA_URL}/{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            return json.loads(response.read())
    except Exception as problem:
        raise SystemExit(
            f"\nCouldn't reach Ollama at {OLLAMA_URL} ({type(problem).__name__}).\n"
            "Install it from https://ollama.com, start it, and run:\n"
            f"    ollama pull {EMBED_MODEL}\n"
            f"    ollama pull {CHAT_MODEL}")


def create_embedding(text):
    """Turn a piece of text into a list of 768 numbers (its meaning fingerprint)."""
    reply = _post_to_ollama("embeddings", {"model": EMBED_MODEL, "input": text})
    return reply["data"][0]["embedding"]


# ===========================================================================
# 5. COMPARING - cosine similarity, in plain Python
# ===========================================================================
def cosine_similarity(vector_a, vector_b):
    """How alike are two fingerprints? 1 = the same mix, 0 = nothing shared.

    1. Multiply the numbers in the same places, then add them up.
    2. Divide by each list's "length" (square each number, add, square root).

    Step 2 means only the MIX counts, not the amount, so a short question
    can still match a long policy about the same thing.
    """
    dot_product = sum(a * b for a, b in zip(vector_a, vector_b))
    length_a = math.sqrt(sum(a * a for a in vector_a))
    length_b = math.sqrt(sum(b * b for b in vector_b))
    if length_a == 0 or length_b == 0:
        return 0.0
    return dot_product / (length_a * length_b)


def score_bar(score, width=30):
    """Draw a score between 0 and 1 as a bar, like ##########..........."""
    filled = min(width, max(0, round(score * width)))
    return "#" * filled + "." * (width - filled)


# ===========================================================================
# 6. FINDING - the index plus meaning search
# ===========================================================================
class Retriever:
    """Keeps every policy with its fingerprint (together called the "index").

    Making fingerprints is the slow part, so we do it once, at startup.
    Searching is the quick part, done for every question.
    """

    def __init__(self, notes):
        # Setup, done once: one document per policy, plus its embedding.
        self.documents = [{"source": filename, "text": text.strip()}
                          for filename, text in notes.items()]
        self.index = [(doc, create_embedding(self._with_title(doc)))
                      for doc in self.documents]

    @staticmethod
    def _with_title(doc):
        """Repeat the policy's title (its first line) to strengthen its topic."""
        return f"{doc['text'].splitlines()[0]}\n{doc['text']}"

    def score_all(self, question):
        """Every policy with its cosine score for this question, best first."""
        question_vector = create_embedding(question)
        scored = [(cosine_similarity(question_vector, vector), doc)
                  for doc, vector in self.index]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return scored

    def search(self, question):
        """The single best-matching policy: (score, document)."""
        return self.score_all(question)[0]


# ===========================================================================
# 7. THE PROMPT - putting the policy we found in front of the AI (Augment)
# ===========================================================================
SYSTEM_PROMPT = (
    "You are Asha, the HR handbook helper at Northstar Labs. "
    "Answer ONLY from the handbook policy given with each question. "
    "If the policy doesn't have the answer, say you don't know and suggest "
    "emailing the HR team. "
    "Never make up amounts, days, deadlines, or policies. "
    "Keep it warm, clear and short."
)


def build_grounded_messages(question, document):
    """The RAG message: the HR rules, then the retrieved policy, then the question."""
    user_message = (f"Handbook policy ({document['source']}):\n{document['text']}\n\n"
                    f"Employee question: {question}\n"
                    "Answer using only the handbook policy above.")
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message}]


def build_ungrounded_messages(question):
    """The same question with no policy at all: life WITHOUT RAG."""
    return [{"role": "user",
             "content": f"A new hire at Northstar Labs asks: {question}"}]


# ===========================================================================
# 8. ANSWERING - asking the chat model (Generate)
# ===========================================================================
def ask_llm(messages):
    """Send the messages to the chat model and return its answer as text.

    temperature=0 asks for the same steady answer every time.
    """
    reply = _post_to_ollama("chat/completions",
                            {"model": CHAT_MODEL, "messages": messages, "temperature": 0})
    text = reply["choices"][0]["message"]["content"] or ""

    # Some models (like Qwen3) write their thinking inside <think>...</think>
    # before the answer. We keep only the answer.
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


# ===========================================================================
# 9. PRACTICE QUESTIONS
# ===========================================================================
# Seven everyday new-hire questions, each paired with the policy that answers
# it. Steps 2 and 5 use them (keyword search gets 5/7, meaning search 7/7).
GOLDEN_QUESTIONS = [
    ("How many days of annual leave do I get?",               "leave_policy.txt"),
    ("What is the meal limit for travel expenses?",           "expense_claims.txt"),
    ("What time is the morning office shuttle?",              "office_shuttle.txt"),
    ("Can I work remotely on Fridays?",                       "wfh_and_hours.txt"),
    ("What if my company laptop gets stolen?",                "laptop_and_it.txt"),
    ("Are my parents covered for hospital bills?",            "health_insurance.txt"),
    ("When can I book a free late-night cab?",                "office_shuttle.txt"),
]
