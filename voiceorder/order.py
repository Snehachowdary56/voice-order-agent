"""Order lines and the comparisons used to score them."""
from collections import Counter
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Line:
    item: str
    size: str | None = None
    qty: int = 1
    mods: frozenset = field(default_factory=frozenset)

    def key(self):
        return (self.item, self.size, tuple(sorted(self.mods)))

    def to_dict(self):
        return {"item": self.item, "size": self.size, "qty": self.qty, "mods": sorted(self.mods)}

    def describe(self):
        size = f"{self.size} " if self.size else ""
        mods = f" ({', '.join(sorted(self.mods))})" if self.mods else ""
        return f"{self.qty} x {size}{self.item}{mods}"


def merge(lines):
    """Combine identical lines (same item, size and mods) by adding quantities."""
    total = Counter()
    for ln in lines:
        total[ln.key()] += ln.qty
    out = [Line(item, size, qty, frozenset(mods)) for (item, size, mods), qty in total.items() if qty > 0]
    return sorted(out, key=lambda ln: (ln.item, ln.size or "", tuple(sorted(ln.mods))))


def units(lines):
    """Expand an order into a multiset of single units, for partial-credit scoring."""
    c = Counter()
    for ln in lines:
        c[ln.key()] += ln.qty
    return c


def exact_match(pred, gold):
    return units(pred) == units(gold)


def unit_scores(pred, gold):
    """Precision / recall / F1 over individual units (2 cheeseburgers = 2 units)."""
    p, g = units(pred), units(gold)
    tp = sum((p & g).values())
    np_, ng = sum(p.values()), sum(g.values())
    prec = tp / np_ if np_ else (1.0 if ng == 0 else 0.0)
    rec = tp / ng if ng else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return prec, rec, f1


def invented_items(pred, gold):
    """Units whose item was never asked for at all (the worst kind of error at a drive-thru)."""
    gold_items = {ln.item for ln in gold}
    return sum(ln.qty for ln in pred if ln.item not in gold_items)
