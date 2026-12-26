"""
Lab 8: split the 820k sample and push it to the Hugging Face Hub.

Run from the repo root:  uv run python -m scripts.push <hf-username>
Needs a Hugging Face write token (HF_TOKEN, or `huggingface-cli login`).

Splits (the course's, plus one of ours):
  train       800,000   sample[:800_000]
  validation   10,000   sample[800_000:810_000]
  test         10,000   sample[810_000:]
  test_real    10,000   random deduplicated items NOT in the sample: real Amazon prices, no reweighting
The lite version takes the first 20k / 1k / 1k / 1k of each.
"""

import hashlib
import json
import random
import sys
from pathlib import Path

from pricer.items import Item
from pricer.loaders import load_items

SAMPLE = Path("data/sample.jsonl")
DEDUPED = Path("data/deduped.jsonl")
SEED = 42


def fingerprint(text: str) -> bytes:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()


def real_test_set(sample: list[Item], size: int) -> list[Item]:
    """Random items from the deduplicated data that are not in the sample.
    Dedup made every title and full text unique, so 'not in the sample' also means
    'no near-copy in training': no leakage."""
    in_sample = {fingerprint(it.full) for it in sample}
    candidates, offset = [], 0
    with open(DEDUPED, "rb") as f:
        for line in f:
            if fingerprint(json.loads(line)["full"]) not in in_sample:
                candidates.append(offset)
            offset += len(line)
    print(f"{len(candidates):,} deduplicated items are not in the sample")
    random.seed(SEED)
    chosen = random.sample(candidates, size)
    items = []
    with open(DEDUPED, "rb") as f:
        for off in chosen:
            f.seek(off)
            items.append(Item.model_validate_json(f.readline()))
    return items


def main(username: str) -> None:
    sample = load_items(SAMPLE)
    train, val, test = sample[:800_000], sample[800_000:810_000], sample[810_000:]
    test_real = real_test_set(sample, 10_000)
    print(f"train {len(train):,}  validation {len(val):,}  test {len(test):,}  test_real {len(test_real):,}")

    Item.push_to_hub(f"{username}/items_raw_lite", train[:20_000], val[:1_000], test[:1_000],
                     test_real=test_real[:1_000])
    print("Pushed lite")
    Item.push_to_hub(f"{username}/items_raw_full", train, val, test, test_real=test_real)
    print("Pushed full")


if __name__ == "__main__":
    main(sys.argv[1])
