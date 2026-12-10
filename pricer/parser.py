"""
Turn one raw product dict into a clean Item, or None if it isn't good enough.

Every rule here is a curation decision. Change a constant and you change the dataset.
"""

import json
import re

from pricer.items import Item

MIN_PRICE = 0.5          # below this: junk, placeholders
MAX_PRICE = 999.49       # above this: rare outliers that dominate the error (Lab 1, ex. 3)
MIN_CHARS = 600          # too little text = nothing for a model to learn from
MAX_TEXT_EACH = 3000     # cap on description / features individually
MAX_TEXT_TOTAL = 4000    # cap on the whole text

# details keys that don't describe the product, or are unique IDs a model could memorize
REMOVALS = [
    "Part Number",
    "Best Sellers Rank",
    "Batteries Included?",
    "Batteries Required?",
    "Item model number",
    "Date First Available",              # in almost every item, says nothing about the product
    "Is Discontinued By Manufacturer",
    "Domestic Shipping",                 # shipping boilerplate
    "International Shipping",
]

# A "word" of 7+ chars, only A-Z/0-9, containing at least one letter AND one digit.
# Catches part/model codes like 1841N030 or W10918546, but leaves words like
# "STAINLESS" or numbers like "1200000" alone.
PRODUCT_CODE = re.compile(r"\b(?=[A-Z0-9]*[A-Z])(?=[A-Z0-9]*\d)[A-Z0-9]{7,}\b")

WEIGHT_UNITS_TO_POUNDS = {
    "pounds": 1,
    "ounces": 1 / 16,
    "grams": 1 / 453.592,
    "milligrams": 1 / 453592,
    "kilograms": 1 / 0.453592,
}


def simplify(text) -> str:
    """Flatten a list of strings into one line, tidy whitespace, cap the length."""
    if isinstance(text, list):
        text = " ".join(str(t) for t in text)
    text = re.sub(r"\s+", " ", str(text))  # newlines, tabs, repeated spaces -> one space
    return text.strip()[:MAX_TEXT_EACH]


def scrub(title, description, features, details) -> str:
    """Build the full text: title, description, features, details - minus the noise."""
    details = {k: v for k, v in details.items() if k not in REMOVALS}
    parts = [title, simplify(description), simplify(features), json.dumps(details) if details else ""]
    result = "\n".join(p for p in parts if p)
    result = PRODUCT_CODE.sub("", result)
    result = re.sub(r" {2,}", " ", result)  # tidy the gaps left by removed codes
    return result.strip()[:MAX_TEXT_TOTAL]


def weight_from_text(weight_str: str) -> float:
    """'3 ounces' / '1.2 Kilograms' / '50 Hundredths Pounds' -> pounds. 0 if unreadable."""
    parts = weight_str.lower().split()
    try:
        amount = float(parts[0].replace(",", ""))
    except (ValueError, IndexError):
        return 0
    if len(parts) >= 3 and parts[1] == "hundredths" and parts[2] == "pounds":
        return amount / 100
    unit = parts[1] if len(parts) > 1 else ""
    return amount * WEIGHT_UNITS_TO_POUNDS.get(unit, 0)


def get_weight(details) -> float:
    """Item weight in pounds. Try 'Item Weight' first, then the part after ';' in the dimensions."""
    if details.get("Item Weight"):
        weight = weight_from_text(details["Item Weight"])
        if weight:
            return weight
    for key in ("Package Dimensions", "Product Dimensions"):
        dims = details.get(key, "")
        if ";" in dims:                                   # "18 x 16 x 13.5 inches; 26.5 Pounds"
            weight = weight_from_text(dims.split(";")[-1])  # -> " 26.5 Pounds"
            if weight:
                return weight
    return 0


def parse(datapoint: dict, category: str) -> Item | None:
    """Return an Item if this product passes every filter, else None."""
    try:
        price = float(datapoint["price"])
    except (ValueError, TypeError):
        return None
    if not MIN_PRICE <= price <= MAX_PRICE:
        return None
    details = datapoint.get("details") or {}
    full = scrub(datapoint["title"], datapoint["description"], datapoint["features"], details)
    if len(full) < MIN_CHARS:
        return None
    return Item(
        title=datapoint["title"],
        category=category,
        price=price,
        full=full,
        weight=get_weight(details),
    )
