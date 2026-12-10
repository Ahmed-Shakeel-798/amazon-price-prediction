"""
Lab 5: parse all 8 categories and save each one to data/items/<category>.jsonl.

Run from the repo root:  uv run python -m scripts.load_all [--delete-raw]
(-m runs it as a module, so Python can find the pricer package in the repo root)
--delete-raw removes each raw download after parsing, to save disk space.
"""

import json
import sys
from pathlib import Path

from pricer.loaders import ItemLoader, save_items
from pricer.raw import download

CATEGORIES = [
    "Automotive",
    "Electronics",
    "Office_Products",
    "Tools_and_Home_Improvement",
    "Cell_Phones_and_Accessories",
    "Toys_and_Games",
    "Appliances",
    "Musical_Instruments",
]
OUT = Path("data/items")


def main(delete_raw: bool) -> None:
    stats = {}
    for category in CATEGORIES:
        out = OUT / f"{category}.jsonl"
        if out.exists():
            print(f"Skipping {category}: {out} already exists")
            continue
        loader = ItemLoader(category)
        items = loader.load()
        save_items(items, out)
        stats[category] = {"raw": loader.total, "kept": len(items), "minutes": round(loader.minutes, 1)}
        if delete_raw:
            download(category).resolve().unlink()  # the cache entry is a symlink to the real file
        stats_path = OUT / "stats.json"
        old = json.loads(stats_path.read_text()) if stats_path.exists() else {}
        stats_path.write_text(json.dumps({**old, **stats}, indent=2))


if __name__ == "__main__":
    main(delete_raw="--delete-raw" in sys.argv)
