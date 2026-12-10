# Data Cleaning: Amazon Price Prediction (Labs 1–4)

Goal: predict a product's price from its text description.
Data: Amazon Reviews 2023 product metadata, Appliances category (94,327 products).

---

## Raw data

Each product is a dict with 14 fields: title, description, features, price, details, images, ratings, store and others.

- `description` and `features` are lists of strings.
- `details` is a nested dict of specs: brand, weight, dimensions, model numbers, sales rank.
- `price` is missing in about half the products: 46,726 of 94,327 have a usable price.
- The most expensive item is $21,095.62, while the average price is $86.48.

Fields such as images, videos, ratings and store are not used. They don't describe the product in text.

## Data model

A data model gives every record the same shape with guaranteed types. We use pydantic for it.

`Item` fields: `title`, `category`, `price` (float, required), `full` (cleaned text), `weight` (pounds).

- Values are validated and converted when the object is created. `"12.50"` becomes `12.5`, while `None` or `"abc"` is rejected.
- `price` is required because it is the target. The other fields are inputs.
- `model_dump()` converts an Item to a dict, and `model_validate()` converts it back.

## Filtering rules

| Rule | Value | Purpose |
|---|---|---|
| Price is a number | — | the target must exist |
| Price range | $0.50 – $999.49 | removes placeholders and rare extreme prices |
| Minimum text length | 600 characters | ensures enough text to learn from |
| Text cap | 3,000 per field, 4,000 total | keeps inputs a bounded size |

**Result (Appliances):** kept 32,782 of 94,327 (35%).

| Reason rejected | Count |
|---|---|
| No price | 47,601 |
| Text too short | 13,311 |
| Price out of range | 633 |

A minimum of 300 characters keeps more items, but the extra items are mostly a title plus a details block, so they carry little information. 600 was chosen.

## Building the text

The `full` text is title + description + features + details, cleaned:

1. **Remove details keys** that don't describe the product or act as unique identifiers: Part Number, Item model number, Best Sellers Rank, Date First Available, Is Discontinued By Manufacturer, Domestic/International Shipping, Batteries Included/Required.
2. **Flatten** lists into one string and collapse whitespace.
3. **Remove product codes** such as `W10918546` or `1841N030`.
4. **Apply the length caps.**

**Why remove identifiers:** a code is nearly unique to one product. A model can memorize code → price instead of learning general patterns. That memorization does not carry over to new products.

## Product-code regex

```python
r"\b(?=[A-Z0-9]*[A-Z])(?=[A-Z0-9]*\d)[A-Z0-9]{7,}\b"
```

Matches a word of 7+ characters from A–Z/0–9 that contains at least one letter and at least one digit.

- `(?=...)` is a **lookahead**. It checks a condition at the current position without consuming characters.
- `[A-Z0-9]*` inside the lookahead keeps the check within the current word. `.*` would let it look further along the line.

```
input:  Whirlpool W10918546 Igniter fits 1841N030, HH0151, STAINLESS, 1200000 BTU
output: Whirlpool _ Igniter fits _, HH0151, STAINLESS, 1200000 BTU
```

Not matched: codes shorter than 7 characters (`HH0151`), all-digit numbers (`241993701`), hyphenated codes (`DA67-02639A`).

## Weight extraction

Weights are stored as text in mixed units: `"3 ounces"`, `"1.2 Kilograms"`, `"50 Hundredths Pounds"`, `"1,200 grams"`. They are converted to pounds with a unit table. Unreadable values become 0, meaning unknown.

When `Item Weight` is missing, the weight is often in the dimensions field, after the semicolon:
`"18 x 16 x 13.5 inches; 26.5 Pounds"`.

| Source | Items with no weight |
|---|---|
| Item Weight only | 7,643 (23%) |
| Item Weight + dimensions | 6,019 (18%) |

The dimensions field recovers weight for 1,624 items.

## Distributions

A **histogram** shows how many items fall in each value range. It shows the shape of the data: caps, cliffs, spikes and skew.

### Text length

- No items below 600 characters. This edge comes from the minimum-length rule.
- 284 items are at 4,000 characters, the total text cap. Their text is truncated at the end.

### Price

**Percentiles:** the value below which a given share of items falls.

| Percentile | Price |
|---|---|
| 10% | $9.49 |
| 25% | $13.99 |
| 50% (median) | $24.94 |
| 75% | $48.72 |
| 90% | $123.00 |
| 99% | $593.34 |

- Items over $500: 424 (1.3%).
- The mean is above the median, so the distribution is **right-skewed**: many low-priced items and a long tail of expensive ones.
- A model trained on skewed data sees cheap items far more often, so it learns those prices best. Resampling to balance the price range addresses this.

**Most common prices:** $9.99 (733 items), $19.99 (560), $12.99 (499), $11.99 (497), $21.99 (465), $10.99, $16.99, $7.99, $14.99, $8.99.
Prices cluster at retail price points ending in .99.

### Correlation

**Correlation** measures whether two values have a linear relationship. It ranges from -1 to 1, and values near 0 mean no linear relationship.

| Pair | Correlation |
|---|---|
| Text length and price | 0.14 |
| Weight and price | 0.69 |

Weight has a much stronger correlation with price than text length does: heavier products tend to cost more. Correlation is not causation. It shows the two values move together in this data.

Text length has almost no linear relationship with price. A cheap product can have a long description.
