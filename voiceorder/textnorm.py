"""Normalize what the customer said (or what speech-to-text heard) into plain lowercase words."""
import re

NUM_WORDS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "twenty": 20, "couple": 2,
    "to": None, "too": None, "for": None,  # homophones: only numbers right before an item, handled by the parser
}
DIGIT_WORDS = {"1": "one", "2": "two", "3": "three", "4": "four", "5": "five", "6": "six",
               "7": "seven", "8": "eight", "9": "nine", "10": "ten", "20": "twenty"}
FILLERS = {"um", "uh", "uhh", "umm", "er", "like", "yeah", "okay", "ok", "hi", "hello", "hey", "please",
           "so", "just", "oh"}


def normalize(text):
    t = text.lower()
    t = t.replace("&", " and ").replace("-", " ")
    t = re.sub(r"(\d+)\s*(pc|pcs)\b", r"\1 piece", t)
    t = re.sub(r"[^a-z0-9' ]+", " ", t)
    t = t.replace("'", "")
    words = [DIGIT_WORDS.get(w, w) for w in t.split()]
    return " ".join(words)


def word_error_rate(ref, hyp):
    """Word error rate after normalization (substitutions + deletions + insertions) / reference words."""
    r, h = normalize(ref).split(), normalize(hyp).split()
    if not r:
        return 0.0 if not h else 1.0
    prev = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        cur = [i] + [0] * len(h)
        for j, hw in enumerate(h, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rw != hw))
        prev = cur
    return prev[-1] / len(r)
