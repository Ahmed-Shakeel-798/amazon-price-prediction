"""
Lab 7: pick 820,000 of the deduplicated items, weighted to rebalance prices and categories.

Run from the repo root:  uv run python -m scripts.sample
Reads data/deduped.jsonl, writes data/sample.jsonl and data/sample_stats.json.
The weighting is exactly the course's (day1.ipynb, instructor cell 27).
"""

import json
import random
from pathlib import Path

import numpy as np

IN = Path("data/deduped.jsonl")
OUT = Path("data/sample.jsonl")
STATS = Path("data/sample_stats.json")
SIZE = 820_000
SEED = 42


def main():
    # Pass 1: only what the weighting needs, plus where each line starts
    offsets, prices, categories, lengths, weights = [], [], [], [], []
    offset = 0
    with open(IN, "rb") as f:
        for line in f:
            d = json.loads(line)
            offsets.append(offset)
            prices.append(d["price"])
            categories.append(d["category"])
            lengths.append(len(d["full"]))
            weights.append(d["weight"])
            offset += len(line)
    prices = np.array(prices)
    categories = np.array(categories)
    print(f"Read {len(prices):,} items")

    # --- the course's weighting ---
    # 1. scale prices to 0..1 (cheapest -> 0, most expensive -> 1)
    p = (prices - prices.min()) / (prices.max() - prices.min() + 1e-9)
    # 2. square it: expensive items become MUCH more likely than cheap ones
    w = p ** 2
    # 3. down-weight the over-represented categories
    w[categories == "Tools_and_Home_Improvement"] *= 0.5
    w[categories == "Automotive"] *= 0.05
    # 4. probabilities must add up to 1
    w = w / w.sum()

    np.random.seed(SEED)
    idx = np.random.choice(len(prices), size=SIZE, replace=False, p=w)

    # shuffle the sample's order too (the course does this before splitting)
    idx = idx.tolist()
    random.seed(SEED)
    random.shuffle(idx)

    with open(IN, "rb") as f, open(OUT, "wb") as out:
        for i in idx:
            f.seek(offsets[i])
            out.write(f.readline())

    STATS.write_text(json.dumps({
        "before": {"prices": prices.tolist(), "categories": categories.tolist()},
        "after": {
            "prices": prices[idx].tolist(),
            "categories": categories[idx].tolist(),
            "lengths": [lengths[i] for i in idx],
            "weights": [weights[i] for i in idx],
        },
    }))
    print(f"Wrote {len(idx):,} items to {OUT}")


if __name__ == "__main__":
    main()
