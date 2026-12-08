# Amazon Price Prediction

"The Price is Right" capstone from the LLM Engineering course (week 6):
predict a product's price from its text description.

## Setup

```bash
uv sync
cp .env.example .env   # add HF_TOKEN (only needed when pushing to the Hub)
```

Open `day1.ipynb` and select the `.venv` kernel.

## Day 1: Data Curation (lab roadmap)

- [x] Lab 0: Project setup
- [x] Lab 1: Meet the raw data (`pricer/raw.py`)
- [ ] Lab 2: `Item` data model
- [ ] Lab 3: Parser: price filter, text scrubbing, weight
- [ ] Lab 4: Explore distributions
- [ ] Lab 5: Loading all categories in parallel
- [ ] Lab 6: Deduplication
- [ ] Lab 7: Weighted sampling to balance prices and categories
- [ ] Lab 8: Train/val/test split and push to the HF Hub
