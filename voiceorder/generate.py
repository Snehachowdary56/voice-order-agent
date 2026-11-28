"""Generate synthetic drive-thru orders: what the customer says, plus the correct order.

The orders are generated, not real customers. They cover the things that make
drive-thru ordering hard: several items, quantities, sizes, modifiers, filler
words, items the restaurant does not sell, and mid-order corrections.
"""
import random

from .menu import MENU, OFF_MENU, default_size
from .order import Line, merge

QTY_WORDS = {1: "a", 2: "two", 3: "three"}
OPENERS = ["can I get", "hi, can I get", "can I have", "I'd like", "let me get", "yeah, um, I'll take",
           "could I get", "hi, I'll have", "uh, give me", "good evening, can I please get"]
JOINERS = [", ", " and ", ", and ", ", uh, ", ". Also ", ", plus "]
CLOSERS = ["", " please", ", that's it", ", and that'll be all", ". Thanks"]
SIZE_WORD = {"6 piece": "six piece", "10 piece": "ten piece", "20 piece": "twenty piece"}
PLURAL = {"cheeseburger": "cheeseburgers", "double cheeseburger": "double cheeseburgers",
          "hamburger": "hamburgers", "chicken sandwich": "chicken sandwiches",
          "spicy chicken sandwich": "spicy chicken sandwiches", "coke": "cokes", "diet coke": "diet cokes",
          "sprite": "sprites", "iced coffee": "iced coffees", "vanilla shake": "vanilla shakes",
          "chocolate shake": "chocolate shakes", "apple pie": "apple pies", "fries": "fries",
          "onion rings": "onion rings", "chicken nuggets": "chicken nuggets"}


def _say_line(rng, ln, size_spoken):
    name = PLURAL[ln.item] if ln.qty > 1 else ln.item
    q = QTY_WORDS[ln.qty]
    if ln.item == "chicken nuggets":
        size = SIZE_WORD[ln.size] if size_spoken else ""
        phrase = f"{q} {size} {name}".replace("  ", " ") if q != "a" or size else f"some {name}"
    elif size_spoken and ln.size:
        if rng.random() < 0.75:
            phrase = f"{q} {ln.size} {name}"
        else:
            phrase = f"{q} {name}, {ln.size}"
    else:
        phrase = f"{q} {name}"
    if ln.mods:
        mods = sorted(ln.mods)
        lead = rng.choice([" with ", ", ", " "])
        phrase += lead + " and ".join(mods)
    return phrase


def _article(text):
    """'a apple pie' -> 'an apple pie'."""
    import re
    return re.sub(r"\ba (?=[aeiou])", "an ", text)


def make_order(rng):
    """Return (utterance, gold_lines, unavailable_items)."""
    n_items = rng.choices([1, 2, 3, 4], weights=[2, 4, 3, 1])[0]
    items = rng.sample(list(MENU), n_items)
    lines, spoken = [], []
    for item in items:
        spec = MENU[item]
        qty = rng.choices([1, 2, 3], weights=[6, 3, 1])[0]
        size_spoken = bool(spec["sizes"]) and rng.random() < 0.8
        size = rng.choice(spec["sizes"]) if size_spoken else default_size(item)
        mods = frozenset()
        if spec["mods"] and rng.random() < 0.35:
            mods = frozenset(rng.sample(spec["mods"], rng.choice([1, 1, 2]) if len(spec["mods"]) > 1 else 1))
        ln = Line(item, size, qty, mods)
        lines.append(ln)
        spoken.append(_say_line(rng, ln, size_spoken))

    unavailable = []
    if rng.random() < 0.15:
        thing = rng.choice(OFF_MENU)
        unavailable.append(thing)
        spoken.insert(rng.randrange(len(spoken) + 1), f"a {thing}")

    text = rng.choice(OPENERS) + " " + spoken[0]
    for s in spoken[1:]:
        text += rng.choice(JOINERS) + s

    # Mid-order correction on about 1 in 8 orders: change a size, or drop an item.
    r = rng.random()
    sized = [i for i, ln in enumerate(lines) if MENU[ln.item]["sizes"] and ln.item != "chicken nuggets"]
    if r < 0.07 and sized:
        i = rng.choice(sized)
        old = lines[i]
        new_size = rng.choice([s for s in MENU[old.item]["sizes"] if s != old.size])
        lines[i] = Line(old.item, new_size, old.qty, old.mods)
        text += f". Actually, make the {old.item} {new_size}"
    elif r < 0.13 and len(lines) > 1:
        i = rng.randrange(len(lines))
        text += f". Actually, no {lines[i].item}"
        lines.pop(i)

    text += rng.choice(CLOSERS) + "."
    return _article(text), merge(lines), unavailable


def make_dataset(n, seed=0):
    rng = random.Random(seed)
    data = []
    for i in range(n):
        text, gold, unavailable = make_order(rng)
        data.append({"id": f"order_{i:04d}", "text": text, "gold": gold, "unavailable": unavailable})
    return data
