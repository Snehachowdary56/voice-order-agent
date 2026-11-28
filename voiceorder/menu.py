"""The drive-thru menu: items, the sizes each item comes in, and the modifiers it allows.

Everything the parsers produce is checked against this file, so an item that is
not here can never end up in an order.
"""

BURGER_MODS = ["no pickles", "no onions", "no tomato", "no mayo", "extra cheese"]
DRINK_MODS = ["no ice"]
CUP = ["small", "medium", "large"]
PIECES = ["6 piece", "10 piece", "20 piece"]

# item -> {"sizes": [...] or [], "default": size or None, "mods": [...], "aliases": [...]}
MENU = {
    "cheeseburger": {"sizes": [], "mods": BURGER_MODS, "aliases": ["cheeseburger", "cheese burger"]},
    "double cheeseburger": {"sizes": [], "mods": BURGER_MODS,
                            "aliases": ["double cheeseburger", "double cheese burger", "double"]},
    "hamburger": {"sizes": [], "mods": BURGER_MODS, "aliases": ["hamburger", "ham burger", "plain burger"]},
    "chicken sandwich": {"sizes": [], "mods": BURGER_MODS, "aliases": ["chicken sandwich"]},
    "spicy chicken sandwich": {"sizes": [], "mods": BURGER_MODS,
                               "aliases": ["spicy chicken sandwich", "spicy chicken"]},
    "chicken nuggets": {"sizes": PIECES, "default": "6 piece", "mods": [],
                        "aliases": ["chicken nuggets", "nuggets", "chicken nugget", "nugget"]},
    "fries": {"sizes": CUP, "default": "medium", "mods": [], "aliases": ["fries", "french fries", "fry"]},
    "onion rings": {"sizes": CUP, "default": "medium", "mods": [], "aliases": ["onion rings", "onion ring"]},
    "coke": {"sizes": CUP, "default": "medium", "mods": DRINK_MODS, "aliases": ["coke", "coca cola"]},
    "diet coke": {"sizes": CUP, "default": "medium", "mods": DRINK_MODS, "aliases": ["diet coke"]},
    "sprite": {"sizes": CUP, "default": "medium", "mods": DRINK_MODS, "aliases": ["sprite"]},
    "iced coffee": {"sizes": CUP, "default": "medium", "mods": DRINK_MODS, "aliases": ["iced coffee", "ice coffee"]},
    "vanilla shake": {"sizes": CUP, "default": "medium", "mods": [],
                      "aliases": ["vanilla shake", "vanilla milkshake"]},
    "chocolate shake": {"sizes": CUP, "default": "medium", "mods": [],
                        "aliases": ["chocolate shake", "chocolate milkshake"]},
    "apple pie": {"sizes": [], "mods": [], "aliases": ["apple pie"]},
}

# Things customers ask for that this restaurant does not sell.
OFF_MENU = ["pizza", "burrito", "hot dog", "salad", "taco", "fish sandwich"]


def default_size(item):
    return MENU[item].get("default")


def menu_text():
    """Compact menu description used in the LLM prompt."""
    lines = []
    for name, spec in MENU.items():
        parts = [name]
        if spec["sizes"]:
            parts.append("sizes: " + "/".join(spec["sizes"]))
        if spec["mods"]:
            parts.append("mods: " + ", ".join(spec["mods"]))
        lines.append("- " + "; ".join(parts))
    return "\n".join(lines)
