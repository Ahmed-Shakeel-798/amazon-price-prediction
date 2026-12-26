"""
Lab 7: pick 820,000 of the deduplicated items, weighted to rebalance prices and categories.

Run from the repo root:  uv run python -m scripts.sample
Reads data/deduped.jsonl, writes data/sample.jsonl, data/test_real.jsonl and data/sample_stats.json.
The weighting is exactly the course's (day1.ipynb, instructor cell 27).

Before weighting, 10,000 random items are set aside as test_real: a test set with the natural
price and category mix. They're excluded from the sample, so they can never end up in training.
They must be picked BEFORE the weighted sampling: picking them from the leftovers afterwards
would give mostly cheap items, because the sample takes nearly every expensive one.
"""

import json
import random
from pathlib import Path

import numpy as np

IN = Path("data/deduped.jsonl")
OUT = Path("data/sample.jsonl")
TEST_REAL = Path("data/test_real.jsonl")
TEST_REAL_SIZE = 10_000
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

    # Set aside the real-price test set first: a plain random pick, no weights
    random.seed(SEED)
    holdout = random.sample(range(len(prices)), TEST_REAL_SIZE)

    # --- the course's weighting ---
    # 1. scale prices to 0..1 (cheapest -> 0, most expensive -> 1)
    p = (prices - prices.min()) / (prices.max() - prices.min() + 1e-9)
    # 2. square it: expensive items become MUCH more likely than cheap ones
    w = p ** 2
    # 3. down-weight the over-represented categories
    w[categories == "Tools_and_Home_Improvement"] *= 0.5
    w[categories == "Automotive"] *= 0.05
    # the held-out items can never be picked
    w[holdout] = 0
    # 4. probabilities must add up to 1
    w = w / w.sum()

    np.random.seed(SEED)
    idx = np.random.choice(len(prices), size=SIZE, replace=False, p=w)

    # shuffle the sample's order too (the course does this before splitting)
    idx = idx.tolist()
    random.seed(SEED)
    random.shuffle(idx)

    with open(IN, "rb") as f:
        for path, indices in [(OUT, idx), (TEST_REAL, holdout)]:
            with open(path, "wb") as out:
                for i in indices:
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
    print(f"Wrote {len(idx):,} items to {OUT} and {len(holdout):,} to {TEST_REAL}")


if __name__ == "__main__":
    main()
