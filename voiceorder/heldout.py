"""Hand-written orders with phrasing the generator never produces ("hold the pickles",
"make that three", "scratch that"), to test how each parser handles new wording."""
import json
from pathlib import Path

from .order import Line, merge

PATH = Path(__file__).resolve().parent.parent / "data" / "heldout_orders.json"


def load():
    rows = json.loads(PATH.read_text())
    out = []
    for i, r in enumerate(rows):
        gold = merge(Line(it, size, qty, frozenset(mods)) for it, size, qty, mods in r["gold"])
        out.append({"id": f"heldout_{i:02d}", "text": r["text"], "gold": gold, "unavailable": r["unavailable"]})
    return out
