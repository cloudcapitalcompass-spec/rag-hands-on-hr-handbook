"""
rag_engine.py - the shared toolbox for the Northstar Labs HR Handbook lab

Every step in this folder takes its tools from this one file, and from
nowhere else. No step depends on another step. So you can:
    - run the steps in any order,
    - delete a step without breaking the others,
    - copy one step, plus this file and `handbook_data.py`, into a new folder
      and it will still work.

The tools are in the same order as the blog tells the story:

    1. Settings         load_env_file()
    2. The handbook     load_notes()            (fixes itself if empty)
    3. Keyword search   keyword_search()        (the basic way to search)
    4. Slicing          slice_into_chunks(), whole_note_chunks()
    5. Embeddings       ToyConceptEmbedder, RealEmbedder, choose_embedder()
    6. Comparing        cosine_similarity()
    7. Finding          Retriever               (switches model if one fails)
    8. The prompt       build_grounded_messages(), build_ungrounded_messages()
    9. Answering        llm_is_configured(), try_ask_llm(), offline_answer()
   10. Test questions   GOLDEN_QUESTIONS

Everything here comes with Python. Nothing to install.

If something goes wrong, the lab fixes it and tells you, instead of crashing:

    - notes folder missing or empty      -> rebuilt from handbook_data.py
    - a note that can't be read          -> skipped, with a warning
    - a note with no blank lines         -> treated as one single slice
    - embedding model missing or stops   -> switches to the offline toy model
    - chat model missing or fails        -> shows the offline answer instead

For a full check-up, run:  python3 00_setup_and_verify.py
"""

import json
import math
import os
import re
import urllib.request
from pathlib import Path

from handbook_data import DEFAULT_NOTES

# All paths start from this file's own folder, so the lab works no matter
# which folder your terminal is in.
HERE = Path(__file__).resolve().parent
KNOWLEDGE_DIR = HERE / "knowledge"


def say(tag, message):
    """Print a status line, like "[heal] I put the notes back".

    info = just so you know, heal = I fixed something, warn = worth a look.
    """
    print(f"[{tag}] {message}")


# ===========================================================================
# 1. SETTINGS
# ===========================================================================
def load_env_file(path=HERE / ".env"):
    """Read KEY=value lines from an optional `.env` file.

    It keeps secrets like API keys out of the code. Anything already set in
    your terminal wins over the file.
    """
    if not path.exists():
        return

    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


# ===========================================================================
# 2. THE HANDBOOK - reading the HR notes (and fixing the folder)
# ===========================================================================
def restore_default_notes(only_missing=True, folder=KNOWLEDGE_DIR):
    """Write the original notes from handbook_data.py back into the folder.

    only_missing=True   only put back originals that are missing
    only_missing=False  overwrite every original (a full reset)

    Extra notes you wrote yourself are never touched.
    Returns the names of the files it wrote.
    """
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    for filename, text in DEFAULT_NOTES.items():
        target = folder / filename
        if only_missing and target.exists():
            continue
        target.write_text(text, encoding="utf-8")
        written.append(filename)
    return written


def load_notes(folder=KNOWLEDGE_DIR, quiet=False):
    """Return {filename: text} for every readable `.txt` note in the folder.

    If there is nothing to read, the notes are put back first. Empty or
    unreadable files are skipped with a warning instead of stopping the lab.
    """
    if not folder.exists() or not any(folder.glob("*.txt")):
        restored = restore_default_notes(only_missing=True, folder=folder)
        if not quiet:
            say("heal", f"The notes folder was empty, so I put back "
                        f"{len(restored)} original notes.")

    notes = {}
    for note in sorted(folder.glob("*.txt")):
        try:
            # errors="replace" turns a strange character into "?" instead of
            # crashing.
            text = note.read_text(encoding="utf-8", errors="replace")
        except OSError as problem:
            if not quiet:
                say("warn", f"Skipping {note.name}: I couldn't read it ({problem}).")
            continue

        if not text.strip():
            if not quiet:
                say("warn", f"Skipping {note.name}: it's empty.")
            continue

        notes[note.name] = text

    return notes


# ===========================================================================
# 3. KEYWORD SEARCH - the basic way to search
# ===========================================================================
# "Stop words" are tiny words that appear everywhere ("the", "is", "my").
# If we counted them, every note would get points for nothing.
STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "do", "does", "did", "can", "could",
    "i", "me", "my", "you", "your", "we", "our", "it", "its", "to", "of",
    "on", "in", "at", "for", "and", "or", "if", "be", "there", "what",
    "how", "when", "where", "which", "who", "any", "get", "have", "has",
    "with", "this", "that", "will", "would", "should", "some", "something",
    "anything", "s", "t", "from",
}


def tokenize(text):
    """Make the text lower-case and split it into words (punctuation dropped).

    "Can I work remotely on Fridays?" -> ["can", "i", "work", "remotely", "on", "fridays"]
    """
    return re.findall(r"[a-z0-9₹]+", text.lower())


def important_words(text):
    """All the words except the stop words."""
    return [word for word in tokenize(text) if word not in STOP_WORDS]


def keyword_search(question, notes):
    """Give every note a score: how often do the question's words appear in it?

    Returns [(score, filename, {word: count}), ...] with the best first.
    Real search engines use a smarter version of this idea, called BM25.
    """
    question_words = important_words(question)
    results = []

    for filename, text in notes.items():
        note_words = important_words(text)
        matched = {word: note_words.count(word)
                   for word in dict.fromkeys(question_words)   # each word once
                   if word in note_words}
        results.append((sum(matched.values()), filename, matched))

    results.sort(key=lambda item: item[0], reverse=True)
    return results


# ===========================================================================
# 4. SLICING - cutting notes into small pieces ("chunks")
# ===========================================================================
def slice_into_chunks(notes):
    """Cut every note into paragraph-sized slices.

    Rule: a blank line ends a slice, and the first paragraph is the title.
    Every slice keeps its note's title, so a slice that only says "Payout
    cycle: paid with salary" still knows it belongs to expense claims.

    Self-fix: a note with no blank lines would give zero slices and vanish
    from search, so it becomes one big slice instead.
    """
    chunks = []

    for filename, text in notes.items():
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

        if len(paragraphs) == 1:
            title = paragraphs[0].splitlines()[0]
            chunks.append({"source": filename, "slice": 1, "title": title,
                           "text": paragraphs[0]})
            continue

        title = paragraphs[0]
        for number, paragraph in enumerate(paragraphs[1:], start=1):
            chunks.append({"source": filename, "slice": number, "title": title,
                           "text": paragraph})

    return chunks


def whole_note_chunks(notes):
    """Treat each WHOLE note as one chunk (before we learn to slice)."""
    return [{"source": filename, "slice": 0,
             "title": text.strip().splitlines()[0], "text": text.strip()}
            for filename, text in notes.items()]


# ===========================================================================
# 5. EMBEDDINGS - turning text into numbers that carry meaning
# ===========================================================================
# The toy model's 14 topics, and the words that belong to each one.
# A text's fingerprint is simply: how many of its words fall in each topic?
#
# A real embedding model has hundreds of topics like these. It learned them
# by reading billions of sentences, so nobody had to write them down.
#
# "northstar" and "company" are left out on purpose — every note has them.
CONCEPTS = {
    "leave & vacation": {"leave", "annual", "vacation", "holiday", "holidays",
                         "pto", "off", "carry", "forward", "unused", "expire",
                         "expires", "bereavement", "parental", "maternity",
                         "paternity", "notice", "approval"},
    "sick & doctor": {"sick", "ill", "fever", "doctor", "certificate",
                      "unwell", "rest", "counselling", "mental", "therapy"},
    "wfh & remote": {"wfh", "remote", "remotely", "hybrid", "home", "anchor",
                     "desk", "chair", "monitor", "stipend", "core"},
    "office hours": {"hours", "hour", "time", "timings", "early", "late",
                     "start", "finish", "close", "closes", "monday", "tuesday",
                     "wednesday", "thursday", "friday", "fridays", "weekend",
                     "weekends", "morning", "evening", "night"},
    "health insurance": {"health", "medical", "insurance", "cover", "covered",
                         "hospital", "clinic", "clinics", "cashless", "ecard",
                         "card", "medicare", "treatment", "discharge", "plan",
                         "premium", "dental", "vision", "glasses"},
    "family & dependants": {"family", "parent", "parents", "mother", "father",
                            "spouse", "wife", "husband", "child", "children",
                            "dependant", "dependants", "inlaws", "mom", "dad"},
    "expenses & receipts": {"expense", "expenses", "claim", "claims", "receipt",
                            "receipts", "invoice", "reimburse", "reimbursable",
                            "reimbursement", "payout", "salary", "bill", "bills",
                            "meal", "meals", "food", "dinner", "alcohol", "limit",
                            "limits", "cap", "rupee", "rupees", "lakh", "money"},
    "business travel": {"travel", "travelling", "trip", "flight", "flights",
                        "hotel", "hotels", "economy", "airport", "lounge",
                        "traveldesk"},
    "shuttle & commute": {"shuttle", "shuttles", "bus", "commute", "commuteapp",
                          "route", "routes", "pickup", "stop", "indiranagar",
                          "koramangala", "whitefield", "hebbal", "bellandur",
                          "parking", "car", "visitor"},
    "late cab & safety": {"cab", "cabs", "taxi", "uber", "saferide", "escort",
                          "women", "safe", "safety", "night"},
    "laptop & hardware": {"laptop", "laptops", "macbook", "thinkpad", "device",
                          "devices", "hardware", "charger", "phone", "badge",
                          "replace", "replaced", "fault", "repair", "repaired"},
    "it & software": {"it", "software", "app", "apps", "tool", "install",
                      "ticket", "tickets", "helpdesk", "portal", "outage"},
    "security & stolen": {"lost", "stolen", "missing", "theft", "security",
                          "lock", "wipe", "hotline", "report"},
    "joining & leaving": {"new", "joiner", "joiners", "hire", "hires", "joining",
                          "onboarding", "day", "leaving", "resign", "handover",
                          "return"},
}


class ToyConceptEmbedder:
    """An embedding model you can read in five minutes. No AI inside.

    For each topic in CONCEPTS, it counts how many of the text's words belong
    there. Those 14 counts are the text's fingerprint.

    The catch: it only knows the words on its lists. A real model learned
    far more words by itself.
    """

    name = "toy model (offline, 14 hand-written topics)"

    # Scores below this count as "not relevant". Each model needs its own
    # number, because each one scores a little differently.
    suggested_min_score = 0.30

    _ALL_WORDS = set().union(*CONCEPTS.values())

    def embed(self, text):
        words = [self._normalise(word) for word in tokenize(text)]
        return [float(sum(1 for word in words if word in vocabulary))
                for vocabulary in CONCEPTS.values()]

    def _normalise(self, word):
        """Turn a plural into a singular we know ("parents" -> "parent")."""
        if word not in self._ALL_WORDS and word.endswith("s") and word[:-1] in self._ALL_WORDS:
            return word[:-1]
        return word


class RealEmbedder:
    """A real embedding model, running in Ollama on your laptop (free and
    private) or on any online service that works the same way.

    `nomic-embed-text` gives 768 numbers for every text. Our toy gives 14.
    """

    suggested_min_score = 0.50

    def __init__(self, base_url, model, api_key):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.name = f"{model} at {self.base_url}"

    def embed(self, text):
        reply = _post_json(f"{self.base_url}/embeddings",
                           {"model": self.model, "input": text},
                           self.api_key, timeout=60)
        return reply["data"][0]["embedding"]


def choose_embedder(verbose=True):
    """Use a real embedding model if one answers. Otherwise use the toy.

    Optional settings (in your terminal or in `.env`):
        EMBED_BASE_URL      default http://localhost:11434/v1  (Ollama)
        EMBED_MODEL         default nomic-embed-text
        EMBED_API_KEY       default "ollama" (Ollama ignores it)
        USE_TOY_EMBEDDINGS  set to 1 to always use the toy model
    """
    load_env_file()

    if os.getenv("USE_TOY_EMBEDDINGS") == "1":
        embedder = ToyConceptEmbedder()
    else:
        real = RealEmbedder(
            base_url=os.getenv("EMBED_BASE_URL", "http://localhost:11434/v1"),
            model=os.getenv("EMBED_MODEL", "nomic-embed-text"),
            api_key=os.getenv("EMBED_API_KEY", "ollama"),
        )
        try:
            real.embed("hello")            # one tiny test
            embedder = real
        except Exception as problem:
            if verbose:
                say("info", f"No real embedding model answered ({type(problem).__name__}), "
                            "so I'm using the offline toy model.")
                say("info", "Want the real one? Install Ollama, then run: "
                            "ollama pull nomic-embed-text")
            embedder = ToyConceptEmbedder()

    if verbose:
        say("info", f"Embedding model: {embedder.name}")
        print()
    return embedder


# ===========================================================================
# 6. COMPARING - cosine similarity, in plain Python
# ===========================================================================
def cosine_similarity(vector_a, vector_b):
    """How alike are two fingerprints? 1 = the same mix, 0 = nothing shared.

    1. Multiply the numbers in the same places, then add them up.
    2. Divide by each list's "size" (square each number, add, square root).

    Step 2 means only the MIX counts, not the amount. So a short question
    can still match a long note about the same thing.
    """
    if len(vector_a) != len(vector_b):
        raise ValueError(
            f"Can't compare a list of {len(vector_a)} numbers with a list of "
            f"{len(vector_b)}. Both must come from the same embedding model.")

    dot_product = sum(a * b for a, b in zip(vector_a, vector_b))
    length_a = math.sqrt(sum(a * a for a in vector_a))
    length_b = math.sqrt(sum(b * b for b in vector_b))

    # A text with no known words is all zeros, so it matches nothing.
    if length_a == 0 or length_b == 0:
        return 0.0
    return dot_product / (length_a * length_b)


# ===========================================================================
# 7. FINDING - the saved fingerprints plus search, with a backup plan
# ===========================================================================
class Retriever:
    """Keeps every slice with its fingerprint (together called the "index").

    Making fingerprints is the slow part, so we do it once. Real systems store
    them in a "vector database". Searching is the quick part, done for every
    question.

    Backup plan: if the real model stops answering, we switch to the toy
    model and redo ALL the fingerprints, so the two kinds never get mixed.
    """

    def __init__(self, chunks, embedder=None, verbose=True):
        self.chunks = chunks
        self.verbose = verbose
        self.embedder = embedder or choose_embedder(verbose=verbose)
        self.index = self._build_safely()

    def _build_safely(self):
        try:
            return [(chunk, self.embedder.embed(f"{chunk['title']}\n{chunk['text']}"))
                    for chunk in self.chunks]
        except Exception as problem:
            return self._fall_back_to_toy(problem)

    def _fall_back_to_toy(self, problem):
        if isinstance(self.embedder, ToyConceptEmbedder):
            raise problem                      # nothing left to fall back to
        if self.verbose:
            say("heal", f"The embedding model stopped answering ({type(problem).__name__}). "
                        "Switching to the offline toy model and rebuilding.")
        self.embedder = ToyConceptEmbedder()
        return [(chunk, self.embedder.embed(f"{chunk['title']}\n{chunk['text']}"))
                for chunk in self.chunks]

    def score_all(self, question):
        """Every slice with its score for this question, best first."""
        try:
            question_vector = self.embedder.embed(question)
        except Exception as problem:
            self.index = self._fall_back_to_toy(problem)
            question_vector = self.embedder.embed(question)

        scored = [(cosine_similarity(question_vector, vector), chunk)
                  for chunk, vector in self.index]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return scored

    def search(self, question, top_k=3, min_score=None):
        """The top_k best slices that score above the floor.

        Without a floor, something always comes first, even for a cricket
        question. The floor lets the helper say "I don't know".
        """
        if min_score is None:
            min_score = self.embedder.suggested_min_score
        top_k = max(1, top_k)
        return [(score, chunk) for score, chunk in self.score_all(question)[:top_k]
                if score >= min_score]


def score_bar(score, width=30):
    """Draw a score between 0 and 1 as a bar of # marks."""
    filled = min(width, max(0, round(score * width)))
    return "#" * filled + "." * (width - filled)


# ===========================================================================
# 8. THE PROMPT - putting the notes we found in front of the AI
# ===========================================================================
SYSTEM_PROMPT = (
    "You are Asha, the HR handbook helper at Northstar Labs. "
    "Behaviour: answer ONLY from the numbered handbook notes given with each "
    "question, and say which notes you used, like [1] or [2]. If the notes "
    "don't have the answer, say you don't know and suggest emailing the HR "
    "team. Never make up amounts, days, deadlines, or policies. "
    "Tone: warm, clear and short, two to four sentences, like a helpful "
    "colleague. "
    "Avoid: legal or medical advice, and facts about other companies. "
    "Audience: new hires in their first week."
)


def build_grounded_messages(question, hits):
    """The RAG prompt: the HR rules, then numbered notes, then the question."""
    if hits:
        notes = "\n\n".join(f"[{number}] (from {chunk['source']}) {chunk['text']}"
                            for number, (score, chunk) in enumerate(hits, start=1))
    else:
        notes = "(No handbook notes matched this question.)"

    user_message = (f"Handbook notes:\n{notes}\n\n"
                    f"Employee question: {question}\n\n"
                    "Answer using only the handbook notes above.")

    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message}]


def build_ungrounded_messages(question):
    """The same question with no notes at all: life without RAG."""
    return [{"role": "user",
             "content": f"A new hire at Northstar Labs asks: {question}"}]


# ===========================================================================
# 9. ANSWERING - asking a chat model, or answering offline
# ===========================================================================
def llm_is_configured():
    """True when BASE_URL and MODEL are set (in `.env` or your terminal)."""
    load_env_file()
    return bool(os.getenv("BASE_URL") and os.getenv("MODEL"))


def _post_json(url, payload, api_key, timeout):
    """Send a JSON request and return the JSON reply."""
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {api_key}"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def try_ask_llm(messages):
    """Ask the chat model. Returns (reply, None) or (None, "what went wrong").

    It never crashes, so one failed call can't end a chat. temperature=0
    keeps answers steady instead of creative.
    """
    try:
        reply = _post_json(
            f"{os.getenv('BASE_URL', '').rstrip('/')}/chat/completions",
            {"model": os.getenv("MODEL"), "messages": messages, "temperature": 0},
            os.getenv("API_KEY", "ollama"),
            timeout=int(os.getenv("LLM_TIMEOUT", "300")),
        )
        text = reply["choices"][0]["message"]["content"] or ""
    except Exception as problem:
        return None, f"{type(problem).__name__}: {problem}"

    # Some models (like Qwen3) write their thinking inside <think>...</think>
    # before the answer. We keep only the answer.
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if not text:
        return None, "the model sent back an empty reply"
    return text, None


def offline_answer(hits):
    """What the assistant says without a chat model: the best note, word for word."""
    if not hits:
        return "Sorry, the handbook doesn't cover that. Please email the HR team!"
    return f'The most useful note says: "{hits[0][1]["text"]}"'


# ===========================================================================
# 10. TEST QUESTIONS
# ===========================================================================
# This is the lab's TEST SET: each question paired with the note that answers
# it. Re-run these after any change to see if search got better or worse.
# Steps 0, 2 and 5 use them (keyword search gets 5/7, meaning search 7/7).
GOLDEN_QUESTIONS = [
    ("How many days of annual leave do I get?",               "leave_policy.txt"),
    ("What is the meal limit for travel expenses?",           "expense_claims.txt"),
    ("What time is the morning office shuttle?",              "office_shuttle.txt"),
    ("Can I work remotely on Fridays?",                       "wfh_and_hours.txt"),
    ("What if my company laptop gets stolen?",                "laptop_and_it.txt"),
    ("Are my parents covered for hospital bills?",            "health_insurance.txt"),
    ("When can I book a free late-night cab?",                "office_shuttle.txt"),
]
