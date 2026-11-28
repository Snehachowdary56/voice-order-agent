"""Guardrails: every order is checked against the menu before it is confirmed.

Whatever a parser (rules or LLM) proposes, only menu items, valid sizes and
allowed modifiers survive. Anything else is either repaired (a near-miss name,
a missing size) or dropped and reported, so the agent never invents an item.
"""
import difflib

from .menu import MENU, default_size
from .order import Line, merge

_ALIASES = {alias: item for item, spec in MENU.items() for alias in spec["aliases"] + [item]}


def resolve_item(name, cutoff=0.82):
    """Map a free-text item name to a menu item, or None if nothing is close enough."""
    if not name:
        return None
    n = name.lower().strip()
    if n in _ALIASES:
        return _ALIASES[n]
    if n.endswith("s") and n[:-1] in _ALIASES:
        return _ALIASES[n[:-1]]
    if n.endswith("es") and n[:-2] in _ALIASES:
        return _ALIASES[n[:-2]]
    best = difflib.get_close_matches(n, list(_ALIASES), n=1, cutoff=cutoff)
    return _ALIASES[best[0]] if best else None


def resolve_size(item, size):
    sizes = MENU[item]["sizes"]
    if not sizes:
        return None, None
    if size is None:
        return default_size(item), None
    s = str(size).lower().strip().replace("-", " ").replace("pc", "piece")
    words = {"six": "6", "ten": "10", "twenty": "20"}
    for w, d in words.items():
        s = s.replace(w, d)
    for valid in sizes:
        if s == valid or s == valid.split()[0] or valid.startswith(s):
            return valid, None
    return default_size(item), f"size '{size}' not offered for {item}"


def validate(raw_lines):
    """raw_lines: iterable of dicts {item, size, qty, mods}. Returns (lines, issues, unavailable)."""
    lines, issues, unavailable = [], [], []
    for raw in raw_lines:
        item = resolve_item(raw.get("item"))
        if item is None:
            unavailable.append(str(raw.get("item")))
            continue
        size, problem = resolve_size(item, raw.get("size"))
        if problem:
            issues.append(problem)
        try:
            qty = int(raw.get("qty", 1) or 1)
        except (TypeError, ValueError):
            qty = 1
        if not 1 <= qty <= 20:
            issues.append(f"quantity {qty} for {item} out of range")
            qty = max(1, min(qty, 20))
        mods = set()
        for m in raw.get("mods") or []:
            m = str(m).lower().strip()
            if m in MENU[item]["mods"]:
                mods.add(m)
            else:
                close = difflib.get_close_matches(m, MENU[item]["mods"], n=1, cutoff=0.8)
                if close:
                    mods.add(close[0])
                else:
                    issues.append(f"modifier '{m}' not allowed on {item}")
        lines.append(Line(item, size, qty, frozenset(mods)))
    return merge(lines), issues, unavailable


def confirmation(lines, unavailable):
    """What the agent says back to the customer."""
    parts = []
    if unavailable:
        parts.append("Sorry, we don't have " + " or ".join(unavailable) + ".")
    if lines:
        parts.append("I have " + ", ".join(ln.describe() for ln in lines) + ". Anything else?")
    else:
        parts.append("Sorry, I didn't catch that. What can I get you?")
    return " ".join(parts)
