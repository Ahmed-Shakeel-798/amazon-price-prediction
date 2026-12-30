# Amazon Price Prediction

"The Price is Right" capstone from the LLM Engineering course (week 6):
predict a product's price from its text description.

## Setup

```bash
uv sync
cp .env.example .env   # add HF_TOKEN (only needed for your private datasets)
```

Open `day1.ipynb` and select the `.venv` kernel.

## Day 1: Data Curation (lab roadmap)

- [x] Lab 0: Project setup
- [x] Lab 1: Meet the raw data (`pricer/raw.py`)
- [x] Lab 2: `Item` data model
- [x] Lab 3: Parser: price filter, text scrubbing, weight
- [x] Lab 4: Explore distributions
- [x] Lab 5: Loading all categories in parallel
- [x] Lab 6: Deduplication
- [x] Lab 7: Weighted sampling to balance prices and categories
- [x] Lab 8: Train/val/test split and push to the HF Hub

## Day 2: Data Pre-processing

`day2.ipynb`: a local LLM (Ollama, `ollama pull gemma3:1b`) rewrites a few products into short,
consistent summaries. For later days, use the instructor's ready-made `ed-donner/items_lite`.

## Day 3: Evaluation and baselines

`day3.ipynb`: scores four simple models on the same 1,000 test products (average dollar error).

| Model | Off by |
|---|---|
| Always guess the average | $108.47 |
| Weight and text length | $94.14 |
| Words + linear regression | $86.10 |
| Words + random forest (5,000 training items) | $78.63 |

## The curated dataset

Private on the Hugging Face Hub (needs `HF_TOKEN` in `.env`):

| Dataset | train | validation | test | test_real |
|---|---|---|---|---|
| `Ahmed-Shakeel-798/items_raw_full` | 800,000 | 10,000 | 10,000 | 10,000 |
| `Ahmed-Shakeel-798/items_raw_lite` | 20,000 | 1,000 | 1,000 | 1,000 |

`test` comes from the price-rebalanced sample; `test_real` is a random set of real Amazon items
(natural prices), held out before sampling.

```python
from pricer.items import Item
train, val, test = Item.from_hub("Ahmed-Shakeel-798/items_raw_lite")
```

The `scripts/` re-create the dataset from scratch (25 GB download): `load_all` → `dedup` → `sample` → `push`.
