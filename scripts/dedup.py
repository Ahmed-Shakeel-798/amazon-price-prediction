"""
Lab 6: shuffle all Items, then remove duplicates by title and by full text.

Run from the repo root:  uv run python -m scripts.dedup

2.8M Items would need many GB of RAM as Python objects, so we never hold them all.
Pass 1 keeps only a small record per Item: where it is in its file, and an 8-byte
fingerprint (hash) of its title and its full text. Deduplication compares the
fingerprints. Pass 2 copies the surviving lines, in shuffled order, to one file.
"""

import hashlib
import json
import random
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from scripts.load_all import CATEGORIES

IN = Path("data/items")
OUT = Path("data/deduped.jsonl")
STATS = Path("data/dedup_stats.json")
SEED = 42


def fingerprint(text: str) -> bytes:
    """8-byte hash. Same text -> same bytes. Chance of two different texts colliding
    among a few million is about 1 in a million: good enough here."""
    return hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()


def scan(category_index: int) -> list[tuple]:
    """Runs in a worker: one small record per Item in this category's file."""
    records, offset = [], 0
    with open(IN / f"{CATEGORIES[category_index]}.jsonl", "rb") as f:
        for line in f:
            d = json.loads(line)
            records.append((category_index, offset, fingerprint(d["title"]),
                            fingerprint(d["full"]), d["price"], len(d["full"])))
            offset += len(line)
    return records


def keep_first(records, key):
    """Keep the first record for each key, drop later ones."""
    seen = set()
    kept = []
    for r in records:
        k = r[key]
        if k not in seen:
            seen.add(k)
            kept.append(r)
    return kept


def main():
    with ProcessPoolExecutor(max_workers=3) as pool:
        records = [r for recs in pool.map(scan, range(len(CATEGORIES))) for r in recs]
    print(f"Loaded {len(records):,} records")

    # Shuffle BEFORE deduplicating, so which copy survives is random. Without it,
    # the first file (Automotive) would always win every cross-category duplicate.
    random.seed(SEED)
    random.shuffle(records)

    # What do the duplicates look like? (title fingerprint = r[2], full = r[3])
    first = {}
    dup_titles = cross_category = price_differs = 0
    for cat, _, t, _, price, _ in records:
        if t in first:
            dup_titles += 1
            first_cat, first_price = first[t]
            cross_category += first_cat != cat
            price_differs += abs(price - first_price) > 0.01
        else:
            first[t] = (cat, price)
    del first

    by_title = keep_first(records, key=2)
    by_full = keep_first(by_title, key=3)
    print(f"After title dedup: {len(by_title):,}   After full-text dedup: {len(by_full):,}")

    # Pass 2: copy surviving lines in shuffled order
    files = [open(IN / f"{c}.jsonl", "rb") for c in CATEGORIES]
    with open(OUT, "wb") as out:
        for cat, offset, *_ in by_full:
            files[cat].seek(offset)
            out.write(files[cat].readline())
    for f in files:
        f.close()

    stats = {
        "before": len(records),
        "after_title": len(by_title),
        "after_full": len(by_full),
        "duplicate_titles": dup_titles,
        "duplicate_titles_cross_category": cross_category,
        "duplicate_titles_price_differs": price_differs,
        "per_category_before": {CATEGORIES[k]: v for k, v in Counter(r[0] for r in records).items()},
        "per_category_after": {CATEGORIES[k]: v for k, v in Counter(r[0] for r in by_full).items()},
        "prices_after": [r[4] for r in by_full],
        "lengths_after": [r[5] for r in by_full],
    }
    STATS.write_text(json.dumps(stats))
    print(json.dumps({k: v for k, v in stats.items() if not k.endswith("_after") or k.startswith("per")}, indent=2))


if __name__ == "__main__":
    main()
