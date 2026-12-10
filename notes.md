# Data Cleaning: Amazon Price Prediction

**Task:** predict a product's price from its text.
**Data:** Amazon Reviews 2023 product metadata (McAuley Lab), starting with Appliances (94,327 products).
**Code:** `pricer/parser.py` (rules), `pricer/items.py` (data model).

---

## 1. Look before you clean

- I inspected raw records before writing any rules. Each product has 14 fields of mixed types.
- `price` is missing (`None`) in about half the records: 46,726 of 94,327 had a usable price.
- `description` and `features` are **lists of strings**, not strings.
- `details` is a nested dict of specs: weight, dimensions, brand, model numbers, sales rank.
- Fields with no text signal (`images`, `videos`, `average_rating`, `rating_number`, `store`, `parent_asin`) are dropped.

## 2. Fixed schema with validation (pydantic)

- Every kept product becomes an `Item` with guaranteed types: `title`, `category`, `price: float`, `full: str`, `weight: float`.
- Validation happens when the object is created: `None`, `"abc"` or a missing price raises an error. `"12.50"` is converted to `12.5`.
- `price` is required because it is the target. Text and weight are optional inputs.
- Why: every later step (plotting, training, uploading) can trust the shape without re-checking.
- `model_dump()` / `model_validate()` give a round trip to plain dicts for saving and loading.

## 3. Filtering rules

Every constant is a curation decision. Change it and you get a different dataset.

| Rule | Value | Reason |
|---|---|---|
| Price must parse as a number | `float()` | about 50% fail (missing price) |
| Price range | $0.50 to $999.49 | below: placeholders and junk. Above: rare outliers (the max was a $21,095 oven against an $86 mean) that dominate squared error |
| Minimum text length | 600 chars | too little text gives the model nothing to learn from |
| Text caps | 3,000 per field, 4,000 total | bounds token cost and keeps inputs comparable |

**Rejection counts, Appliances (MIN_CHARS = 300 run):** kept 43,659 (46%). Rejected: no price 47,601, text too short 2,434, price out of range 633.
- Counting *why* each item was rejected shows which rule costs the most data. Here it is missing prices, not my filters.

**300 vs 600 chars:** 300 keeps about 8.5k more items, but they are mostly a title plus a details dict: thin, repetitive text with little price signal. I chose quality over quantity: **600**.

## 4. Building the text (`scrub`)

1. Drop `details` keys that are noise or leakage (`REMOVALS`):
   - IDs a model could memorize: `Part Number`, `Item model number`
   - Leakage and popularity signals: `Best Sellers Rank`
   - Listing metadata, not product info: `Date First Available`, `Is Discontinued By Manufacturer`, `Domestic Shipping`, `International Shipping`, `Batteries Included?/Required?`
2. Flatten lists to one string and collapse whitespace (`\s+` to a single space).
3. Join title, description, features and details (as JSON) with newlines.
4. Remove product codes with a regex, then tidy the double spaces they leave.
5. Apply the length caps.

**Why remove codes:** strings like `W10918546` are nearly unique per product. A model can memorize code→price instead of learning general patterns, which looks good on train data and fails on new products.

## 5. The product-code regex

```python
PRODUCT_CODE = re.compile(r"\b(?=[A-Z0-9]*[A-Z])(?=[A-Z0-9]*\d)[A-Z0-9]{7,}\b")
```

- Matches a word of 7+ characters from A-Z/0-9 that contains at least one letter **and** one digit.
- `(?=...)` is a lookahead: it checks a condition without consuming characters.
- **Bug in the course version:** `(?=.*[A-Z])(?=.*\d)`. Here `.*` can look past the end of the word, so `STAINLESS` counted as "having a digit" because a digit appeared later in the sentence, and it got deleted. The same happened to `1200000`.
- **Fix:** `[A-Z0-9]*` cannot cross a space or comma, so the check stays inside the word.

```
input:  Whirlpool W10918546 Igniter fits 1841N030, HH0151, STAINLESS, 1200000 BTU, 2400W
course: Whirlpool _ Igniter fits _, HH0151, _, _ BTU, 2400W
fixed:  Whirlpool _ Igniter fits _, HH0151, STAINLESS, 1200000 BTU, 2400W
```

**Known gaps, accepted:** codes shorter than 7 (`HH0151`), all-digit part numbers (`241993701`), hyphenated codes (`DA67-02639A`), codes glued to a word (`PS3419067Fits`). No regex is perfect; a broader pattern risks deleting real words.

## 6. Feature extraction: weight

- Weights arrive as strings in mixed units: `"3 ounces"`, `"1.2 Kilograms"`, `"50 Hundredths Pounds"`, `"1,200 grams"`.
- `weight_from_text` normalizes them to pounds with a unit table, handles thousands separators and the "hundredths pounds" case, and returns `0` when unreadable (`"heavy"`, `None`).
- **Fallback:** many products have no `Item Weight`, but the weight hides after `;` in `Package Dimensions` / `Product Dimensions` (`"18 x 16 x 13.5 inches; 26.5 Pounds"`). `get_weight` tries `Item Weight` first, then those fields.
- In the MIN_CHARS = 300 run, 17% of kept items had no weight (7,327 of 43,659). Before/after counts for the fallback: run cell 3.5.
- `0` means "unknown", so I filter `weight > 0` before analyzing it.

## 7. Noise I left in on purpose

- Legal disclaimers and emojis. Removing them needs phrase lists or Unicode rules that could also delete good text.
- Trade-off: disclaimers can pad a thin product past the 600-char filter, so "600 characters" is not the same as "enough information".

## 8. Checking the cleaned data (distributions)

*Expected findings. Fill in the numbers from your Lab 4 run.*


- **Text length histogram:** a cliff at 600 (`MIN_CHARS`) and a possible pile-up at 4,000 (`MAX_TEXT_TOTAL`). Both are artifacts of my rules, not of the data. Truncation can cut off useful text at the end.
- **Price is right-skewed:** mean is well above median, with many cheap items and few expensive ones. A model trained on this will be good at cheap items and can score well by always guessing "cheap". Fix: resample to balance prices.
- **Common price points:** check whether prices cluster at a few values (for example ending in .99). If they do, the target is partly a set of typical price points, not a smooth number.
- **Correlations with length and weight are weak.** Price depends on what the product *is*, which is in the words. That is the case for using a language model.
- **Practical check:** assert the parser settings before plotting, so stale in-memory results from an old run are never analyzed.

---

## Interview talking points

- **"How did you clean the data?"** Inspect first. Fix the schema with validation. Filter on price validity, price range and text length. Scrub noise and leakage. Normalize weight. Then check the distributions to see what the rules did.
- **"How did you pick thresholds?"** I ran the pipeline with different values (MIN_CHARS 300 vs 600), counted the effect, read the extra items, and chose based on signal quality.
- **"What is data leakage here?"** Unique IDs and sales rank let a model memorize or shortcut instead of learning from product descriptions.
- **"Tell me about a bug you found."** The lookahead regex with `.*` deleted normal words like `STAINLESS`. I scoped the lookahead to the word with `[A-Z0-9]*` and showed it on a test string.
- **"What would you improve?"** Catch hyphenated and all-digit part numbers, remove boilerplate disclaimers safely, handle truncation better, and balance the price distribution.
- **"Why drop outliers?"** One $21k item against an $86 mean dominates squared-error loss and teaches the model about a range it will almost never see.
- **Principle:** every cleaning rule is a decision with a cost. Measure what each rule removes and keep a written record of why.
