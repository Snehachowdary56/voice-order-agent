"""Rule-based order parser: a fast, predictable baseline to compare the LLM against.

It scans the transcript for menu items (exact or close matches, to survive
speech-to-text mistakes), reads the quantity and size just before each item,
a size or modifiers just after it, and handles "actually, make the X large" and
"actually, no X" corrections.
"""
import difflib

from .menu import MENU, OFF_MENU
from .textnorm import normalize

QTY = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "couple": 2, "some": 1}
SIZES = {"small": "small", "medium": "medium", "regular": "medium", "large": "large", "big": "large"}
PIECE = {"six": "6 piece", "ten": "10 piece", "twenty": "20 piece"}
SKIP = {"uh", "um", "uhh", "umm", "er", "with", "and", "please", "a", "an", "order", "of", "the", "make", "it"}
ALL_MODS = sorted({m for spec in MENU.values() for m in spec["mods"]}, key=lambda m: -len(m.split()))

# (alias tokens, item), longest first so "double cheeseburger" wins over "cheeseburger"
_ALIASES = sorted(
    [(tuple(a.split()), item) for item, spec in MENU.items() for a in spec["aliases"]]
    + [(tuple(item.split()), item) for item in MENU],
    key=lambda x: -len(x[0]),
)
_PLURALS = {"sandwiches": "sandwich", "cheeseburgers": "cheeseburger", "hamburgers": "hamburger",
            "cokes": "coke", "sprites": "sprite", "coffees": "coffee", "shakes": "shake", "pies": "pie",
            "milkshakes": "milkshake", "burgers": "burger"}


def _singular(tokens):
    return [_PLURALS.get(t, t) for t in tokens]


def _match_item(tokens, i):
    """Return (item, length) for a menu item starting at token i, allowing small spelling errors."""
    sing = _singular(tokens)
    for alias, item in _ALIASES:
        n = len(alias)
        if tuple(sing[i:i + n]) == alias:
            return item, n
    for alias, item in _ALIASES:
        n = len(alias)
        window = sing[i:i + n]
        if len(window) < n:
            continue
        if any(w in QTY or w in SIZES or w in SKIP or w == "no" for w in window):
            continue
        joined, target = " ".join(window), " ".join(alias)
        if len(target) >= 6 and difflib.SequenceMatcher(None, joined, target).ratio() >= 0.86:
            return item, n
    return None, 0


def _find_items(tokens):
    found, i = [], 0
    while i < len(tokens):
        item, n = _match_item(tokens, i)
        if item:
            found.append((i, i + n, item))
            i += n
        else:
            i += 1
    return found


def _parse_main(tokens):
    mentions = _find_items(tokens)
    lines = []
    for k, (start, end, item) in enumerate(mentions):
        prev_end = mentions[k - 1][1] if k else 0
        next_start = mentions[k + 1][0] if k + 1 < len(mentions) else len(tokens)
        qty, size = 1, None
        # look back: "two large", "a ten piece"
        j = start - 1
        while j >= prev_end:
            w = tokens[j]
            if w == "piece" and j - 1 >= prev_end and tokens[j - 1] in PIECE:
                size = PIECE[tokens[j - 1]]
                j -= 2
                continue
            if w in SIZES and size is None:
                size = SIZES[w]
            elif w in QTY:
                qty = QTY[w]
                break
            elif w not in SKIP and w not in SIZES:
                break
            j -= 1
        # look ahead: ", large" and modifiers, up to where the next item's quantity starts
        after = tokens[end:next_start]
        stop = len(after)
        for idx, w in enumerate(after):
            if w in QTY and w not in ("a", "an", "some"):
                stop = idx
                break
            if w in ("a", "an") and idx + 1 < len(after) and after[idx + 1] not in ("large", "small", "medium"):
                stop = idx
                break
        after = after[:stop]
        if size is None and after:
            for w in after[:2]:
                if w in SIZES:
                    size = SIZES[w]
                    break
        text_after = " " + " ".join(after) + " "
        mods = [m for m in ALL_MODS if f" {m} " in text_after and m in MENU[item]["mods"]]
        lines.append({"item": item, "size": size, "qty": qty, "mods": mods})
    return lines


def _apply_correction(lines, tokens):
    mentions = _find_items(tokens)
    if not mentions:
        return lines
    _, end, item = mentions[0]
    if "no" in tokens[:mentions[0][0]] or "cancel" in tokens or "remove" in tokens:
        return [ln for ln in lines if ln["item"] != item]
    rest = tokens[end:]
    for w in rest:
        if w in SIZES:
            for ln in lines:
                if ln["item"] == item:
                    ln["size"] = SIZES[w]
            break
    return lines


def parse(text):
    """Return (raw_lines, unavailable) from a transcript. raw_lines go through guard.validate."""
    norm = normalize(text)
    parts = norm.split(" actually ")
    tokens = parts[0].split()
    lines = _parse_main(tokens)
    for corr in parts[1:]:
        lines = _apply_correction(lines, corr.split())
    padded = f" {norm} "
    unavailable = [o for o in OFF_MENU if f" {o} " in padded or f" {o}s " in padded]
    return lines, unavailable
