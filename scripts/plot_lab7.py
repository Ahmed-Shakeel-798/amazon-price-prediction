"""Lab 7 charts: before vs after weighted sampling -> figures/. Run: uv run python -m scripts.plot_lab7"""

import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

stats = json.loads(Path("data/sample_stats.json").read_text())
before_p = np.array(stats["before"]["prices"])
after_p = np.array(stats["after"]["prices"])
FIG = Path("figures")

# Prices before vs after
fig, axes = plt.subplots(2, 1, figsize=(15, 9), sharex=True)
for ax, prices, title, color in [(axes[0], before_p, "Before (2.79M deduplicated)", "lightgray"),
                                 (axes[1], after_p, "After weighted sampling (820k)", "blueviolet")]:
    ax.hist(prices, rwidth=0.7, color=color, bins=range(0, 1000, 10))
    ax.set_title(f"{title}: mean \\${prices.mean():,.1f}, median \\${np.median(prices):,.1f}")
    ax.set_ylabel("Count")
axes[1].set_xlabel("Price ($)")
plt.savefig(FIG / "lab7_prices.png", dpi=80, bbox_inches="tight")

# Categories before vs after (share of the dataset)
cb, ca = Counter(stats["before"]["categories"]), Counter(stats["after"]["categories"])
cats = [c for c, _ in cb.most_common()]
x = np.arange(len(cats))
plt.figure(figsize=(15, 6))
plt.bar(x - 0.2, [cb[c] / sum(cb.values()) * 100 for c in cats], 0.4, label="before", color="lightgray")
plt.bar(x + 0.2, [ca[c] / sum(ca.values()) * 100 for c in cats], 0.4, label="after", color="goldenrod")
for i, c in enumerate(cats):
    plt.text(i + 0.2, ca[c] / sum(ca.values()) * 100, f"{ca[c]:,}", ha="center", va="bottom", fontsize=9)
plt.xticks(x, cats, rotation=30, ha="right")
plt.ylabel("% of dataset")
plt.title("Category share before vs after (labels: items in the sample)")
plt.legend()
plt.savefig(FIG / "lab7_categories.png", dpi=80, bbox_inches="tight")

# Is there a simple correlation? (course cells 33-34)
lengths = np.array(stats["after"]["lengths"])
weights = np.array(stats["after"]["weights"])
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
axes[0].scatter(lengths, after_p, s=0.2, alpha=0.2, color="red")
axes[0].set(title="Price vs text length", xlabel="Length (chars)", ylabel="Price ($)")
has_w = weights > 0
axes[1].scatter(weights[has_w], after_p[has_w], s=0.2, alpha=0.2, color="darkorange")
axes[1].set(title="Price vs weight", xlabel="Weight (lb)", ylabel="Price ($)", xlim=(0, 100))
plt.savefig(FIG / "lab7_scatter.png", dpi=80, bbox_inches="tight")

# Numbers for the notebook
print("percentiles before / after:")
for q in [10, 25, 50, 75, 90]:
    print(f"  {q}%: ${np.percentile(before_p, q):,.2f} / ${np.percentile(after_p, q):,.2f}")
print("price bands: items before -> after (share picked)")
for lo, hi in [(0, 10), (10, 25), (25, 50), (50, 100), (100, 200), (200, 500), (500, 1000)]:
    b = ((before_p >= lo) & (before_p < hi)).sum(); a = ((after_p >= lo) & (after_p < hi)).sum()
    print(f"  ${lo}-{hi}: {b:,} -> {a:,} ({a / b:.0%})")
print("categories: before -> after (share picked)")
for c in cats:
    print(f"  {c}: {cb[c]:,} ({cb[c]/sum(cb.values()):.0%}) -> {ca[c]:,} ({ca[c]/sum(ca.values()):.0%}), picked {ca[c]/cb[c]:.0%}")
print(f"corr length {np.corrcoef(lengths, after_p)[0,1]:.2f}, weight {np.corrcoef(weights[has_w], after_p[has_w])[0,1]:.2f}, items with weight {has_w.mean():.0%}")
