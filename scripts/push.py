"""
Lab 8: split the 820k sample and push it to the Hugging Face Hub.

Run from the repo root:  uv run python -m scripts.push <hf-username>
Needs a Hugging Face write token (HF_TOKEN, or `huggingface-cli login`).

Splits (the course's, plus one of ours):
  train       800,000   sample[:800_000]
  validation   10,000   sample[800_000:810_000]
  test         10,000   sample[810_000:]
  test_real    10,000   random deduplicated items set aside BEFORE weighting: natural prices and categories
The lite version takes the first 20k / 1k / 1k / 1k of each.
"""

import sys
from pathlib import Path

from pricer.items import Item
from pricer.loaders import load_items

SAMPLE = Path("data/sample.jsonl")
TEST_REAL = Path("data/test_real.jsonl")  # set aside by scripts/sample.py, before weighting


def main(username: str) -> None:
    sample = load_items(SAMPLE)
    train, val, test = sample[:800_000], sample[800_000:810_000], sample[810_000:]
    test_real = load_items(TEST_REAL)
    print(f"train {len(train):,}  validation {len(val):,}  test {len(test):,}  test_real {len(test_real):,}")

    Item.push_to_hub(f"{username}/items_raw_lite", train[:20_000], val[:1_000], test[:1_000],
                     test_real=test_real[:1_000])
    print("Pushed lite")
    Item.push_to_hub(f"{username}/items_raw_full", train, val, test, test_real=test_real)
    print("Pushed full")


if __name__ == "__main__":
    main(sys.argv[1])
