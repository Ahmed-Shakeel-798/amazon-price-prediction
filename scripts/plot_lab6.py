"""Lab 6 charts of the deduplicated dataset -> figures/. Run: uv run python -m scripts.plot_lab6"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw to files, no window
import matplotlib.pyplot as plt
import numpy as np

stats = json.loads(Path("data/dedup_stats.json").read_text())
prices = np.array(stats["prices_after"])
lengths = np.array(stats["lengths_after"])
FIG = Path("figures")

plt.figure(figsize=(15, 6))
plt.title(f"Text length: mean {lengths.mean():,.0f}, median {np.median(lengths):,.0f}, max {lengths.max():,}")
plt.xlabel("Length (characters)")
plt.ylabel("Count")
plt.hist(lengths, rwidth=0.7, color="skyblue", bins=range(0, 4050, 50))
plt.savefig(FIG / "lab6_lengths.png", dpi=80, bbox_inches="tight")

plt.figure(figsize=(15, 6))
plt.title(f"Prices: mean ${prices.mean():,.2f}, median ${np.median(prices):,.2f}, max ${prices.max():,.2f}")
plt.xlabel("Price ($)")
plt.ylabel("Count")
plt.hist(prices, rwidth=0.7, color="blueviolet", bins=range(0, 1000, 10))
plt.savefig(FIG / "lab6_prices.png", dpi=80, bbox_inches="tight")

counts = dict(sorted(stats["per_category_after"].items(), key=lambda kv: -kv[1]))
plt.figure(figsize=(15, 6))
plt.bar(counts.keys(), counts.values(), color="goldenrod")
plt.title("How many in each category")
plt.ylabel("Count")
plt.xticks(rotation=30, ha="right")
for i, v in enumerate(counts.values()):
    plt.text(i, v, f"{v:,}", ha="center", va="bottom")
plt.savefig(FIG / "lab6_categories.png", dpi=80, bbox_inches="tight")

for p in [25, 50, 75, 90, 99]:
    print(f"{p}% under ${np.percentile(prices, p):,.2f}")
print(f"length >= 4000: {(lengths >= 4000).sum():,}")
